/*
 * SPDX-FileCopyrightText: The Yasvara Project
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// PCM format conversions (AArch64 NEON128, bit-exact with primitives.h)
void au_rs_memcpy_to_i16_from_float(int16_t* dst, const float* src, size_t count);
void au_rs_memcpy_to_float_from_i16(float* dst, const int16_t* src, size_t count);
void au_rs_memcpy_to_i16_from_q4_27(int16_t* dst, const int32_t* src, size_t count);
void au_rs_memcpy_to_i16_from_i32(int16_t* dst, const int32_t* src, size_t count);
void au_rs_dither_and_clamp(int32_t* out, const int32_t* sums, size_t pairs);

// Mono blend (stereo fast-path NEON128 + general multichannel)
void au_rs_mono_blend_i16(int16_t* buf, size_t channel_count, size_t frames);
void au_rs_mono_blend_f32(float* buf, size_t channel_count, size_t frames, bool limit);

// Balance gain processing (non-ramped and zero-alloc ramped)
void au_rs_balance_process_f32(float* buffer, size_t frames, const float* volumes,
                               size_t channel_count);
void au_rs_balance_process_ramp_f32(float* buffer, size_t frames, const float* start_volumes,
                                    const float* target_volumes, size_t channel_count);

#ifdef __cplusplus
}
#endif
