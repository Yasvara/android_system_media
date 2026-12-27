// SPDX-FileCopyrightText: The Yasvara Project
// SPDX-License-Identifier: Apache-2.0

#![cfg_attr(all(not(test), target_os = "android"), no_std)]

#[cfg(all(not(test), target_os = "android"))]
#[panic_handler]
fn panic(_info: &core::panic::PanicInfo<'_>) -> ! {
    loop {}
}

/// Binary-compatible layout of `camera_metadata_buffer_entry_t` (16 bytes, align 4).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CameraMetadataBufferEntry {
    tag: u32,
    count: u32,
    data_offset: u32,
    entry_type: u8,
    reserved: [u8; 3],
}

const _: () = assert!(core::mem::size_of::<CameraMetadataBufferEntry>() == 16);
const _: () = assert!(core::mem::align_of::<CameraMetadataBufferEntry>() == 4);

const TYPE_SIZE: [usize; 6] = [1, 4, 4, 8, 8, 8];

#[inline(always)]
fn has_out_of_line_data(entry_type: u8, count: u32) -> bool {
    let Some(&elem_sz) = TYPE_SIZE.get(entry_type as usize) else {
        return false;
    };
    (count as usize).saturating_mul(elem_sz) > 4
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn find_unsorted_neon(entries: *const CameraMetadataBufferEntry, count: usize, tag: u32) -> isize {
    use core::arch::aarch64::{vceqq_u32, vdupq_n_u32, vld4q_u32, vmaxvq_u32};

    let vtag = vdupq_n_u32(tag);
    let mut i = 0usize;

    while i + 4 <= count {
        // SAFETY: `i + 4 <= count` guarantees 4 `CameraMetadataBufferEntry` structs (64 bytes =
        // 16 `u32` words) are readable starting at `entries.add(i)`.
        // `vld4q_u32` deinterleaves stride-4 `u32` fields so `.0` holds `[e0.tag, e1.tag, e2.tag, e3.tag]`.
        let matched = unsafe {
            let chunk = vld4q_u32(entries.add(i).cast::<u32>());
            let eq = vceqq_u32(chunk.0, vtag);
            vmaxvq_u32(eq) != 0
        };
        if matched {
            for lane in 0..4 {
                // SAFETY: `i + lane < count` because `i + 4 <= count`.
                if unsafe { (*entries.add(i + lane)).tag } == tag {
                    return (i + lane) as isize;
                }
            }
        }
        i += 4;
    }

    while i < count {
        // SAFETY: `i < count` guarantees `entries.add(i)` is in bounds.
        if unsafe { (*entries.add(i)).tag } == tag {
            return i as isize;
        }
        i += 1;
    }

    -1
}

/// Finds `tag` in `entries[0..entry_count]`.
/// Returns matching index `>= 0`, or `-1` if not found.
///
/// # Safety
/// If `entry_count > 0`, `entries` must be 4-byte aligned and valid for reading
/// `entry_count` `camera_metadata_buffer_entry_t` elements.
#[no_mangle]
pub unsafe extern "C" fn yasvara_cam_meta_find_entry(
    entries: *const core::ffi::c_void,
    entry_count: usize,
    tag: u32,
    sorted: bool,
) -> isize {
    if entries.is_null() || entry_count == 0 {
        return -1;
    }

    let typed = entries.cast::<CameraMetadataBufferEntry>();

    if sorted {
        // SAFETY: `typed` is non-null, 4-byte aligned, and valid for `entry_count` elements.
        let slice = unsafe { core::slice::from_raw_parts(typed, entry_count) };
        return match slice.binary_search_by_key(&tag, |e| e.tag) {
            Ok(idx) => idx as isize,
            Err(_) => -1,
        };
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: `typed` is non-null and valid for `entry_count` elements.
        unsafe { find_unsorted_neon(typed, entry_count, tag) }
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        // SAFETY: `typed` is non-null and valid for `entry_count` elements.
        let slice = unsafe { core::slice::from_raw_parts(typed, entry_count) };
        match slice.iter().position(|e| e.tag == tag) {
            Some(idx) => idx as isize,
            None => -1,
        }
    }
}

/// Sorts `entries[0..entry_count]` in ascending order of `tag`.
///
/// # Safety
/// If `entry_count > 0`, `entries` must be 4-byte aligned and valid for reading
/// and writing `entry_count` `camera_metadata_buffer_entry_t` elements.
#[no_mangle]
pub unsafe extern "C" fn yasvara_cam_meta_sort_entries(
    entries: *mut core::ffi::c_void,
    entry_count: usize,
) {
    if entries.is_null() || entry_count <= 1 {
        return;
    }

    let typed = entries.cast::<CameraMetadataBufferEntry>();
    // SAFETY: `typed` is non-null, 4-byte aligned, and valid for `entry_count` mutable elements.
    let slice = unsafe { core::slice::from_raw_parts_mut(typed, entry_count) };
    slice.sort_unstable_by_key(|e| e.tag);
}

/// Adds `delta` to `data_offset` for every out-of-line entry in `entries[0..entry_count]`.
///
/// # Safety
/// If `entry_count > 0`, `entries` must be 4-byte aligned and valid for reading
/// and writing `entry_count` `camera_metadata_buffer_entry_t` elements.
#[no_mangle]
pub unsafe extern "C" fn yasvara_cam_meta_shift_offsets_add(
    entries: *mut core::ffi::c_void,
    entry_count: usize,
    delta: u32,
) {
    if entries.is_null() || entry_count == 0 || delta == 0 {
        return;
    }

    let typed = entries.cast::<CameraMetadataBufferEntry>();
    // SAFETY: `typed` is non-null, 4-byte aligned, and valid for `entry_count` mutable elements.
    let slice = unsafe { core::slice::from_raw_parts_mut(typed, entry_count) };
    for entry in slice {
        if has_out_of_line_data(entry.entry_type, entry.count) {
            entry.data_offset = entry.data_offset.wrapping_add(delta);
        }
    }
}

/// Subtracts `delta` from `data_offset` for every out-of-line entry with `data_offset > threshold`.
///
/// # Safety
/// If `entry_count > 0`, `entries` must be 4-byte aligned and valid for reading
/// and writing `entry_count` `camera_metadata_buffer_entry_t` elements.
#[no_mangle]
pub unsafe extern "C" fn yasvara_cam_meta_shift_offsets_sub(
    entries: *mut core::ffi::c_void,
    entry_count: usize,
    threshold: u32,
    delta: u32,
) {
    if entries.is_null() || entry_count == 0 || delta == 0 {
        return;
    }

    let typed = entries.cast::<CameraMetadataBufferEntry>();
    // SAFETY: `typed` is non-null, 4-byte aligned, and valid for `entry_count` mutable elements.
    let slice = unsafe { core::slice::from_raw_parts_mut(typed, entry_count) };
    for entry in slice {
        if has_out_of_line_data(entry.entry_type, entry.count) && entry.data_offset > threshold {
            entry.data_offset = entry.data_offset.wrapping_sub(delta);
        }
    }
}

/// Validates untrusted `camera_metadata_t` header counts, capacities, and offsets
/// with overflow-checked arithmetic. Returns `0` on success, `-1` on error.
#[no_mangle]
pub extern "C" fn yasvara_cam_meta_validate_header(
    size: u32,
    entry_count: u32,
    entry_capacity: u32,
    entries_start: u32,
    data_count: u32,
    data_capacity: u32,
    data_start: u32,
    expected_size: usize,
    has_expected_size: bool,
) -> i32 {
    if has_expected_size && (size as usize) > expected_size {
        return -1;
    }
    if entry_count > entry_capacity || data_count > data_capacity {
        return -1;
    }

    let Some(entries_capacity_bytes) = entry_capacity.checked_mul(16) else {
        return -1;
    };
    let Some(entries_end) = entries_start.checked_add(entries_capacity_bytes) else {
        return -1;
    };
    if entries_end > data_start {
        return -1;
    }

    let Some(data_end) = data_start.checked_add(data_capacity) else {
        return -1;
    };
    if data_end > size {
        return -1;
    }

    0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_entry(tag: u32, entry_type: u8, count: u32, data_offset: u32) -> CameraMetadataBufferEntry {
        CameraMetadataBufferEntry {
            tag,
            count,
            data_offset,
            entry_type,
            reserved: [0; 3],
        }
    }

    #[test]
    fn find_and_sort_work_for_sorted_and_unsorted() {
        let mut entries = vec![
            make_entry(0x0003_0001, 1, 2, 16),
            make_entry(0x0001_0005, 0, 1, 0),
            make_entry(0x0008_0002, 4, 1, 32),
            make_entry(0x0002_0000, 1, 1, 0),
            make_entry(0x0005_0009, 2, 4, 48),
            make_entry(0x0004_0003, 3, 1, 64),
        ];

        // Unsorted search hits across SIMD-width and tail.
        for (expected_idx, e) in entries.iter().enumerate() {
            // SAFETY: `entries` is valid for reading `entries.len()` elements.
            let found = unsafe {
                yasvara_cam_meta_find_entry(
                    entries.as_ptr().cast(),
                    entries.len(),
                    e.tag,
                    false,
                )
            };
            assert_eq!(found, expected_idx as isize);
        }
        // Missing tag returns -1.
        // SAFETY: `entries` is valid for reading `entries.len()` elements.
        let missing = unsafe {
            yasvara_cam_meta_find_entry(entries.as_ptr().cast(), entries.len(), 0xdead_beef, false)
        };
        assert_eq!(missing, -1);

        // Sort and verify sorted binary search.
        // SAFETY: `entries` is valid for mutable access.
        unsafe { yasvara_cam_meta_sort_entries(entries.as_mut_ptr().cast(), entries.len()) };
        assert!(entries.windows(2).all(|w| w[0].tag <= w[1].tag));

        for (expected_idx, e) in entries.iter().enumerate() {
            // SAFETY: `entries` is valid and sorted.
            let found = unsafe {
                yasvara_cam_meta_find_entry(entries.as_ptr().cast(), entries.len(), e.tag, true)
            };
            assert_eq!(found, expected_idx as isize);
        }
    }

    #[test]
    fn offset_shifts_skip_inline_entries() {
        let mut entries = vec![
            make_entry(1, 0, 4, 0x1122_3344), // inline (4 bytes <= 4)
            make_entry(2, 1, 1, 0x5566_7788), // inline (4 bytes <= 4)
            make_entry(3, 1, 2, 16),          // out-of-line (8 bytes)
            make_entry(4, 3, 1, 40),          // out-of-line (8 bytes)
        ];

        // SAFETY: `entries` is valid for mutable access.
        unsafe { yasvara_cam_meta_shift_offsets_add(entries.as_mut_ptr().cast(), entries.len(), 64) };
        assert_eq!(entries[0].data_offset, 0x1122_3344);
        assert_eq!(entries[1].data_offset, 0x5566_7788);
        assert_eq!(entries[2].data_offset, 80);
        assert_eq!(entries[3].data_offset, 104);

        // SAFETY: `entries` is valid for mutable access.
        unsafe {
            yasvara_cam_meta_shift_offsets_sub(entries.as_mut_ptr().cast(), entries.len(), 80, 16)
        };
        assert_eq!(entries[0].data_offset, 0x1122_3344);
        assert_eq!(entries[2].data_offset, 80);
        assert_eq!(entries[3].data_offset, 88);
    }

    #[test]
    fn header_validation_catches_overflows() {
        assert_eq!(
            yasvara_cam_meta_validate_header(512, 4, 8, 48, 64, 128, 176, 512, true),
            0
        );
        // entry_capacity * 16 overflow
        assert_eq!(
            yasvara_cam_meta_validate_header(512, 0, u32::MAX, 48, 0, 0, 48, 512, true),
            -1
        );
        // data_start + data_capacity overflow
        assert_eq!(
            yasvara_cam_meta_validate_header(u32::MAX, 0, 0, 48, 0, u32::MAX, 48, 0, false),
            -1
        );
        // size > expected_size
        assert_eq!(
            yasvara_cam_meta_validate_header(1024, 0, 0, 48, 0, 0, 48, 512, true),
            -1
        );
    }
}
