//! Wave 1 Audio Utils NEON128 DSP hot-path kernels (`libaudioutils_hotpath_rs`, Edition 2024).
//!
//! Linked as `rust_ffi_static` into `libaudioutils` for FullLTO cross-language inlining.
//! Baseline AArch64 NEON128 only (zero SVE/SVE2), zero heap allocation on realtime audio threads.

use core::f32::consts::{FRAC_1_SQRT_2, SQRT_2};

/// Cubic polynomial soft-limiter matching `system/media/audio_utils/limiter.c`.
#[inline(always)]
fn limiter_scalar(x: f32) -> f32 {
    let a = x.abs();
    if a <= FRAC_1_SQRT_2 {
        return x;
    }
    let out = if a < SQRT_2 {
        const A: f32 = 0.343_145_76;
        const B: f32 = -1.798_989_9;
        const C: f32 = 3.029_437_3;
        const D: f32 = -0.656_854_3;
        ((A * a + B) * a + C) * a + D
    } else {
        1.0
    };
    if x < 0.0 { -out } else { out }
}

/// Vectorized 4-lane cubic soft-limiter matching `limiter.c`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn limiter_f32x4_neon(x: core::arch::aarch64::float32x4_t) -> core::arch::aarch64::float32x4_t {
    use core::arch::aarch64::{
        vabsq_f32, vandq_u32, vbslq_f32, vcleq_f32, vcltq_f32, vdupq_n_f32, vdupq_n_u32,
        vfmaq_f32, vorrq_u32, vreinterpretq_f32_u32, vreinterpretq_u32_f32,
    };
    // SAFETY: Baseline AArch64 NEON register-only instructions.
    unsafe {
        let abs_x = vabsq_f32(x);
        let sign_mask = vandq_u32(vreinterpretq_u32_f32(x), vdupq_n_u32(0x8000_0000));

        let va = vdupq_n_f32(0.343_145_76);
        let vb = vdupq_n_f32(-1.798_989_9);
        let vc = vdupq_n_f32(3.029_437_3);
        let vd = vdupq_n_f32(-0.656_854_3);

        let poly = vfmaq_f32(vd, abs_x, vfmaq_f32(vc, abs_x, vfmaq_f32(vb, abs_x, va)));
        let lt_sqrt2 = vcltq_f32(abs_x, vdupq_n_f32(SQRT_2));
        let mag = vbslq_f32(lt_sqrt2, poly, vdupq_n_f32(1.0));
        let signed_mag = vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(mag), sign_mask));

        let le_cross = vcleq_f32(abs_x, vdupq_n_f32(FRAC_1_SQRT_2));
        vbslq_f32(le_cross, x, signed_mag)
    }
}

/// Float [-1.0, 1.0) -> i16 matching `clamp16_from_float`:
/// `roundf(fmaxf(fminf(f * 32768.0f, 32767.0f), -32768.0f))`.
pub fn memcpy_to_i16_from_float(dst: &mut [i16], src: &[f32]) {
    let n = dst.len().min(src.len());
    let mut i = 0usize;

    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::{
            vcombine_s16, vcvtaq_s32_f32, vdupq_n_f32, vld1q_f32, vmaxq_f32, vminq_f32,
            vmulq_n_f32, vqmovn_s32, vst1q_s16,
        };
        // SAFETY: NEON baseline on AArch64; `i + 8 <= n`.
        unsafe {
            let v_max = vdupq_n_f32(32767.0);
            let v_min = vdupq_n_f32(-32768.0);
            while i + 8 <= n {
                let f0 = vld1q_f32(src.as_ptr().add(i));
                let f1 = vld1q_f32(src.as_ptr().add(i + 4));
                let c0 = vmaxq_f32(vminq_f32(vmulq_n_f32(f0, 32768.0), v_max), v_min);
                let c1 = vmaxq_f32(vminq_f32(vmulq_n_f32(f1, 32768.0), v_max), v_min);
                let q0 = vqmovn_s32(vcvtaq_s32_f32(c0));
                let q1 = vqmovn_s32(vcvtaq_s32_f32(c1));
                vst1q_s16(dst.as_mut_ptr().add(i), vcombine_s16(q0, q1));
                i += 8;
            }
        }
    }

    while i < n {
        let scaled = (src[i] * 32768.0f32).clamp(-32768.0f32, 32767.0f32);
        dst[i] = scaled.round() as i16;
        i += 1;
    }
}

/// i16 -> float [-1.0, 1.0) supporting in-place aliasing (`dst == src` starts at same address)
/// by walking backwards in 8-sample NEON128 blocks.
///
/// # Safety
/// `dst` points to `count` writable `f32`s, `src` points to `count` readable `i16`s.
/// Buffers must be disjoint OR start at the same base address.
pub unsafe fn memcpy_to_float_from_i16_raw(dst: *mut f32, src: *const i16, mut count: usize) {
    const SCALE: f32 = 1.0f32 / 32768.0f32;

    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::{
            vcvtq_f32_s32, vget_high_s16, vget_low_s16, vld1q_s16, vmovl_s16, vmulq_n_f32,
            vst1q_f32,
        };
        // SAFETY: walking backwards from `count` down to 0 preserves in-place aliasing.
        unsafe {
            while count >= 8 {
                count -= 8;
                let s = vld1q_s16(src.add(count));
                let lo = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s))), SCALE);
                let hi = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s))), SCALE);
                vst1q_f32(dst.add(count + 4), hi);
                vst1q_f32(dst.add(count), lo);
            }
        }
    }

    while count > 0 {
        count -= 1;
        // SAFETY: per caller contract.
        unsafe {
            *dst.add(count) = (*src.add(count) as f32) * SCALE;
        }
    }
}

/// Q4.27 i32 -> clamped i16 (`clamp16(x >> 12)`).
pub fn memcpy_to_i16_from_q4_27(dst: &mut [i16], src: &[i32]) {
    let n = dst.len().min(src.len());
    let mut i = 0usize;

    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::{vcombine_s16, vld1q_s32, vqshrn_n_s32, vst1q_s16};
        // SAFETY: NEON baseline on AArch64; `i + 8 <= n`.
        unsafe {
            while i + 8 <= n {
                let s0 = vld1q_s32(src.as_ptr().add(i));
                let s1 = vld1q_s32(src.as_ptr().add(i + 4));
                let q0 = vqshrn_n_s32::<12>(s0);
                let q1 = vqshrn_n_s32::<12>(s1);
                vst1q_s16(dst.as_mut_ptr().add(i), vcombine_s16(q0, q1));
                i += 8;
            }
        }
    }

    while i < n {
        dst[i] = (src[i] >> 12).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        i += 1;
    }
}

/// i32 -> i16 (`x >> 16`).
pub fn memcpy_to_i16_from_i32(dst: &mut [i16], src: &[i32]) {
    let n = dst.len().min(src.len());
    let mut i = 0usize;

    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::{vcombine_s16, vld1q_s32, vshrn_n_s32, vst1q_s16};
        // SAFETY: NEON baseline on AArch64; `i + 8 <= n`.
        unsafe {
            while i + 8 <= n {
                let s0 = vld1q_s32(src.as_ptr().add(i));
                let s1 = vld1q_s32(src.as_ptr().add(i + 4));
                let q0 = vshrn_n_s32::<16>(s0);
                let q1 = vshrn_n_s32::<16>(s1);
                vst1q_s16(dst.as_mut_ptr().add(i), vcombine_s16(q0, q1));
                i += 8;
            }
        }
    }

    while i < n {
        dst[i] = (src[i] >> 16) as i16;
        i += 1;
    }
}

/// Stereo `ditherAndClamp`: packs pairs of `clamp16(sum >> 12)` into `i32` `(r << 16) | (l & 0xFFFF)`.
pub fn dither_and_clamp(out: &mut [i32], sums: &[i32]) {
    let pairs = out.len().min(sums.len() / 2);
    let mut i = 0usize;

    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::{
            vcombine_s16, vld1q_s32, vqshrn_n_s32, vreinterpretq_s32_s16, vst1q_s32,
        };
        // SAFETY: little-endian AArch64 packs [l0, r0, l1, r1, l2, r2, l3, r3] as
        // 4 x i32 `(r << 16) | (l & 0xFFFF)`.
        unsafe {
            while i + 4 <= pairs {
                let s0 = vld1q_s32(sums.as_ptr().add(i * 2));
                let s1 = vld1q_s32(sums.as_ptr().add(i * 2 + 4));
                let q0 = vqshrn_n_s32::<12>(s0);
                let q1 = vqshrn_n_s32::<12>(s1);
                let packed = vreinterpretq_s32_s16(vcombine_s16(q0, q1));
                vst1q_s32(out.as_mut_ptr().add(i), packed);
                i += 4;
            }
        }
    }

    while i < pairs {
        let l = (sums[i * 2] >> 12).clamp(i16::MIN as i32, i16::MAX as i32);
        let r = (sums[i * 2 + 1] >> 12).clamp(i16::MIN as i32, i16::MAX as i32);
        out[i] = (r << 16) | (l & 0xffff);
        i += 1;
    }
}

/// Mono blend for `PCM_16_BIT` (matches round-toward-zero `(l + r) / 2` in `mono_blend.cpp`).
pub fn mono_blend_i16(buf: &mut [i16], channel_count: usize, frames: usize) {
    if channel_count < 2 || frames == 0 {
        return;
    }
    if channel_count == 2 {
        let mut i = 0usize;
        #[cfg(target_arch = "aarch64")]
        {
            use core::arch::aarch64::{
                int16x8x2_t, vaddq_s32, vcombine_s16, vget_high_s16, vget_low_s16, vld2q_s16,
                vmovl_s16, vmovn_s32, vshrq_n_s32, vshrq_n_u32, vst2q_s16, vreinterpretq_s32_u32,
                vreinterpretq_u32_s32,
            };
            // SAFETY: NEON baseline on AArch64; `(sum + ((sum as u32) >> 31) as i32) >> 1`
            // is exact round-toward-zero division by 2 matching C++ `accum / 2`.
            unsafe {
                while i + 8 <= frames {
                    let lr = vld2q_s16(buf.as_ptr().add(i * 2));
                    let sum_lo = vaddq_s32(vmovl_s16(vget_low_s16(lr.0)), vmovl_s16(vget_low_s16(lr.1)));
                    let sum_hi = vaddq_s32(vmovl_s16(vget_high_s16(lr.0)), vmovl_s16(vget_high_s16(lr.1)));
                    let bias_lo = vreinterpretq_s32_u32(vshrq_n_u32::<31>(vreinterpretq_u32_s32(sum_lo)));
                    let bias_hi = vreinterpretq_s32_u32(vshrq_n_u32::<31>(vreinterpretq_u32_s32(sum_hi)));
                    let avg_lo = vmovn_s32(vshrq_n_s32::<1>(vaddq_s32(sum_lo, bias_lo)));
                    let avg_hi = vmovn_s32(vshrq_n_s32::<1>(vaddq_s32(sum_hi, bias_hi)));
                    let avg = vcombine_s16(avg_lo, avg_hi);
                    vst2q_s16(buf.as_mut_ptr().add(i * 2), int16x8x2_t(avg, avg));
                    i += 8;
                }
            }
        }
        while i < frames {
            let avg = ((buf[i * 2] as i32 + buf[i * 2 + 1] as i32) / 2) as i16;
            buf[i * 2] = avg;
            buf[i * 2 + 1] = avg;
            i += 1;
        }
        return;
    }

    let ch = channel_count as i32;
    for f in 0..frames {
        let base = f * channel_count;
        let mut accum = 0i32;
        for c in 0..channel_count {
            accum += buf[base + c] as i32;
        }
        let avg = (accum / ch) as i16;
        for c in 0..channel_count {
            buf[base + c] = avg;
        }
    }
}

/// Mono blend for `PCM_FLOAT` with stereo NEON128 fast-path (including vectorized limiter).
pub fn mono_blend_f32(buf: &mut [f32], channel_count: usize, frames: usize, limit: bool) {
    if channel_count < 2 || frames == 0 {
        return;
    }
    if channel_count == 2 {
        let mut i = 0usize;
        #[cfg(target_arch = "aarch64")]
        {
            use core::arch::aarch64::{float32x4x2_t, vaddq_f32, vld2q_f32, vmulq_n_f32, vst2q_f32};
            // SAFETY: NEON baseline on AArch64; `i + 4 <= frames`.
            unsafe {
                while i + 4 <= frames {
                    let lr = vld2q_f32(buf.as_ptr().add(i * 2));
                    let sum = vaddq_f32(lr.0, lr.1);
                    let avg = if limit {
                        limiter_f32x4_neon(vmulq_n_f32(sum, FRAC_1_SQRT_2))
                    } else {
                        vmulq_n_f32(sum, 0.5)
                    };
                    vst2q_f32(buf.as_mut_ptr().add(i * 2), float32x4x2_t(avg, avg));
                    i += 4;
                }
            }
        }
        while i < frames {
            let sum = buf[i * 2] + buf[i * 2 + 1];
            let avg = if limit {
                limiter_scalar(sum * FRAC_1_SQRT_2)
            } else {
                sum * 0.5
            };
            buf[i * 2] = avg;
            buf[i * 2 + 1] = avg;
            i += 1;
        }
        return;
    }

    let recip = 1.0f32 / (channel_count as f32);
    for f in 0..frames {
        let base = f * channel_count;
        let mut accum = 0.0f32;
        for c in 0..channel_count {
            accum += buf[base + c];
        }
        let avg = accum * recip;
        for c in 0..channel_count {
            buf[base + c] = avg;
        }
    }
}

/// Non-ramped `Balance::process` in NEON128.
pub fn balance_process_f32(buffer: &mut [f32], frames: usize, volumes: &[f32]) {
    let ch = volumes.len();
    if ch < 2 || frames == 0 {
        return;
    }
    if ch == 2 {
        let vl = volumes[0];
        let vr = volumes[1];
        let mut i = 0usize;
        #[cfg(target_arch = "aarch64")]
        {
            use core::arch::aarch64::{vld1q_f32, vmulq_f32, vst1q_f32};
            let v_gain = [vl, vr, vl, vr];
            // SAFETY: NEON baseline on AArch64; processes 2 stereo frames (4 floats) per step.
            unsafe {
                let vg = vld1q_f32(v_gain.as_ptr());
                while i + 2 <= frames {
                    let p = buffer.as_mut_ptr().add(i * 2);
                    let x = vld1q_f32(p);
                    vst1q_f32(p, vmulq_f32(x, vg));
                    i += 2;
                }
            }
        }
        while i < frames {
            buffer[i * 2] *= vl;
            buffer[i * 2 + 1] *= vr;
            i += 1;
        }
        return;
    }

    for f in 0..frames {
        let base = f * ch;
        let mut c = 0usize;
        #[cfg(target_arch = "aarch64")]
        {
            use core::arch::aarch64::{vld1q_f32, vmulq_f32, vst1q_f32};
            // SAFETY: NEON baseline on AArch64; `c + 4 <= ch`.
            unsafe {
                while c + 4 <= ch {
                    let p = buffer.as_mut_ptr().add(base + c);
                    let x = vld1q_f32(p);
                    let g = vld1q_f32(volumes.as_ptr().add(c));
                    vst1q_f32(p, vmulq_f32(x, g));
                    c += 4;
                }
            }
        }
        while c < ch {
            buffer[base + c] *= volumes[c];
            c += 1;
        }
    }
}

/// Zero-allocation ramped `Balance::process` in NEON128.
pub fn balance_process_ramp_f32(
    buffer: &mut [f32],
    frames: usize,
    start_volumes: &[f32],
    target_volumes: &[f32],
) {
    let ch = start_volumes.len().min(target_volumes.len());
    if ch < 2 || frames == 0 {
        return;
    }
    let inv_frames = 1.0f32 / (frames as f32);

    if ch == 2 {
        let s0 = start_volumes[0];
        let s1 = start_volumes[1];
        let d0 = (target_volumes[0] - s0) * inv_frames;
        let d1 = (target_volumes[1] - s1) * inv_frames;
        let mut i = 0usize;

        #[cfg(target_arch = "aarch64")]
        {
            use core::arch::aarch64::{vaddq_f32, vfmaq_f32, vld1q_f32, vmulq_f32, vst1q_f32};
            let v_start = [s0, s1, s0, s1];
            let v_delta = [d0, d1, d0, d1];
            let v_idx0 = [0.0f32, 0.0, 1.0, 1.0];
            let v_step = [2.0f32, 2.0, 2.0, 2.0];
            // SAFETY: NEON baseline on AArch64; 2 stereo frames per iteration.
            unsafe {
                let vs = vld1q_f32(v_start.as_ptr());
                let vd = vld1q_f32(v_delta.as_ptr());
                let mut vidx = vld1q_f32(v_idx0.as_ptr());
                let vst = vld1q_f32(v_step.as_ptr());
                while i + 2 <= frames {
                    let p = buffer.as_mut_ptr().add(i * 2);
                    let x = vld1q_f32(p);
                    let gain = vfmaq_f32(vs, vd, vidx);
                    vst1q_f32(p, vmulq_f32(x, gain));
                    vidx = vaddq_f32(vidx, vst);
                    i += 2;
                }
            }
        }
        while i < frames {
            let fi = i as f32;
            buffer[i * 2] *= s0 + d0 * fi;
            buffer[i * 2 + 1] *= s1 + d1 * fi;
            i += 1;
        }
        return;
    }

    // Stack-backed deltas for up to 32 channels (no heap allocation on audio thread).
    if ch <= 32 {
        let mut deltas = [0.0f32; 32];
        for c in 0..ch {
            deltas[c] = (target_volumes[c] - start_volumes[c]) * inv_frames;
        }
        for f in 0..frames {
            let fi = f as f32;
            let base = f * ch;
            for c in 0..ch {
                buffer[base + c] *= start_volumes[c] + deltas[c] * fi;
            }
        }
    } else {
        for f in 0..frames {
            let fi = f as f32;
            let base = f * ch;
            for c in 0..ch {
                let d = (target_volumes[c] - start_volumes[c]) * inv_frames;
                buffer[base + c] *= start_volumes[c] + d * fi;
            }
        }
    }
}

// ── C FFI exports (Edition 2024) ──────────────────────────────────────────────

/// # Safety
/// `dst` and `src` point to `count` valid elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn au_rs_memcpy_to_i16_from_float(
    dst: *mut i16,
    src: *const f32,
    count: usize,
) {
    if dst.is_null() || src.is_null() || count == 0 {
        return;
    }
    // SAFETY: per caller contract.
    let (d, s) = unsafe {
        (
            core::slice::from_raw_parts_mut(dst, count),
            core::slice::from_raw_parts(src, count),
        )
    };
    memcpy_to_i16_from_float(d, s);
}

/// # Safety
/// `dst` and `src` point to `count` valid elements (disjoint or same base pointer).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn au_rs_memcpy_to_float_from_i16(
    dst: *mut f32,
    src: *const i16,
    count: usize,
) {
    if dst.is_null() || src.is_null() || count == 0 {
        return;
    }
    // SAFETY: per caller contract.
    unsafe { memcpy_to_float_from_i16_raw(dst, src, count) };
}

/// # Safety
/// `dst` and `src` point to `count` valid elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn au_rs_memcpy_to_i16_from_q4_27(
    dst: *mut i16,
    src: *const i32,
    count: usize,
) {
    if dst.is_null() || src.is_null() || count == 0 {
        return;
    }
    // SAFETY: per caller contract.
    let (d, s) = unsafe {
        (
            core::slice::from_raw_parts_mut(dst, count),
            core::slice::from_raw_parts(src, count),
        )
    };
    memcpy_to_i16_from_q4_27(d, s);
}

/// # Safety
/// `dst` and `src` point to `count` valid elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn au_rs_memcpy_to_i16_from_i32(
    dst: *mut i16,
    src: *const i32,
    count: usize,
) {
    if dst.is_null() || src.is_null() || count == 0 {
        return;
    }
    // SAFETY: per caller contract.
    let (d, s) = unsafe {
        (
            core::slice::from_raw_parts_mut(dst, count),
            core::slice::from_raw_parts(src, count),
        )
    };
    memcpy_to_i16_from_i32(d, s);
}

/// # Safety
/// `out` points to `pairs` i32s, `sums` points to `pairs * 2` i32s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn au_rs_dither_and_clamp(
    out: *mut i32,
    sums: *const i32,
    pairs: usize,
) {
    if out.is_null() || sums.is_null() || pairs == 0 {
        return;
    }
    // SAFETY: per caller contract.
    let (o, s) = unsafe {
        (
            core::slice::from_raw_parts_mut(out, pairs),
            core::slice::from_raw_parts(sums, pairs * 2),
        )
    };
    dither_and_clamp(o, s);
}

/// # Safety
/// `buf` points to `channel_count * frames` i16s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn au_rs_mono_blend_i16(
    buf: *mut i16,
    channel_count: usize,
    frames: usize,
) {
    if buf.is_null() || channel_count < 2 || frames == 0 {
        return;
    }
    let Some(total) = channel_count.checked_mul(frames) else { return };
    // SAFETY: per caller contract.
    let b = unsafe { core::slice::from_raw_parts_mut(buf, total) };
    mono_blend_i16(b, channel_count, frames);
}

/// # Safety
/// `buf` points to `channel_count * frames` f32s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn au_rs_mono_blend_f32(
    buf: *mut f32,
    channel_count: usize,
    frames: usize,
    limit: bool,
) {
    if buf.is_null() || channel_count < 2 || frames == 0 {
        return;
    }
    let Some(total) = channel_count.checked_mul(frames) else { return };
    // SAFETY: per caller contract.
    let b = unsafe { core::slice::from_raw_parts_mut(buf, total) };
    mono_blend_f32(b, channel_count, frames, limit);
}

/// # Safety
/// `buffer` points to `frames * channel_count` f32s; `volumes` points to `channel_count` f32s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn au_rs_balance_process_f32(
    buffer: *mut f32,
    frames: usize,
    volumes: *const f32,
    channel_count: usize,
) {
    if buffer.is_null() || volumes.is_null() || channel_count < 2 || frames == 0 {
        return;
    }
    let Some(total) = channel_count.checked_mul(frames) else { return };
    // SAFETY: per caller contract.
    let (b, v) = unsafe {
        (
            core::slice::from_raw_parts_mut(buffer, total),
            core::slice::from_raw_parts(volumes, channel_count),
        )
    };
    balance_process_f32(b, frames, v);
}

/// # Safety
/// `buffer` points to `frames * channel_count` f32s; `start_volumes` and `target_volumes`
/// point to `channel_count` f32s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn au_rs_balance_process_ramp_f32(
    buffer: *mut f32,
    frames: usize,
    start_volumes: *const f32,
    target_volumes: *const f32,
    channel_count: usize,
) {
    if buffer.is_null()
        || start_volumes.is_null()
        || target_volumes.is_null()
        || channel_count < 2
        || frames == 0
    {
        return;
    }
    let Some(total) = channel_count.checked_mul(frames) else { return };
    // SAFETY: per caller contract.
    let (b, sv, tv) = unsafe {
        (
            core::slice::from_raw_parts_mut(buffer, total),
            core::slice::from_raw_parts(start_volumes, channel_count),
            core::slice::from_raw_parts(target_volumes, channel_count),
        )
    };
    balance_process_ramp_f32(b, frames, sv, tv);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pcm_float_i16_roundtrip_and_clamp() {
        let src = [-1.5f32, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 0.25, -0.25];
        let mut i16_buf = [0i16; 9];
        memcpy_to_i16_from_float(&mut i16_buf, &src);
        assert_eq!(i16_buf[0], -32768);
        assert_eq!(i16_buf[1], -32768);
        assert_eq!(i16_buf[2], -16384);
        assert_eq!(i16_buf[3], 0);
        assert_eq!(i16_buf[4], 16384);
        assert_eq!(i16_buf[5], 32767);
        assert_eq!(i16_buf[6], 32767);

        let mut f_out = [0.0f32; 9];
        unsafe { memcpy_to_float_from_i16_raw(f_out.as_mut_ptr(), i16_buf.as_ptr(), 9) };
        assert_eq!(f_out[1], -1.0);
        assert_eq!(f_out[2], -0.5);
        assert_eq!(f_out[3], 0.0);
        assert_eq!(f_out[4], 0.5);
    }

    #[test]
    fn mono_blend_i16_and_f32_limiter() {
        let mut s = [100i16, -99, -3, -4];
        mono_blend_i16(&mut s, 2, 2);
        // (100 - 99) / 2 = 0; (-3 - 4) / 2 = -3 (round toward zero)
        assert_eq!(s, [0, 0, -3, -3]);

        let mut f = [1.0f32, 1.0, 0.2, 0.4];
        mono_blend_f32(&mut f, 2, 2, true);
        // (1.0 + 1.0) * FRAC_1_SQRT_2 = SQRT_2 -> limiter clamps to 1.0
        assert!((f[0] - 1.0).abs() < 1e-6);
        assert!((f[1] - 1.0).abs() < 1e-6);
        // (0.2 + 0.4) * FRAC_1_SQRT_2 = 0.424264 <= FRAC_1_SQRT_2 -> linear
        assert!((f[2] - 0.6 * FRAC_1_SQRT_2).abs() < 1e-6);
    }

    #[test]
    fn balance_non_ramped_and_ramped() {
        let mut buf = [1.0f32, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        balance_process_f32(&mut buf, 4, &[0.5, 1.0]);
        assert_eq!(buf, [0.5, 1.0, 0.5, 1.0, 0.5, 1.0, 0.5, 1.0]);

        let mut rbuf = [1.0f32; 8];
        balance_process_ramp_f32(&mut rbuf, 4, &[0.0, 1.0], &[1.0, 1.0]);
        assert_eq!(rbuf[0], 0.0);
        assert_eq!(rbuf[2], 0.25);
        assert_eq!(rbuf[4], 0.5);
        assert_eq!(rbuf[6], 0.75);
    }
}
