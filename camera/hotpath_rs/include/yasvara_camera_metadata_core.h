/*
 * SPDX-FileCopyrightText: The Yasvara Project
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Finds `tag` in `entries[0..entry_count]` (16-byte camera_metadata_buffer_entry_t).
 * Uses inlined binary search when `sorted == true`, or AArch64 NEON `vld4q_u32`
 * (4 entries / 64 bytes per iteration) when `sorted == false`.
 * Returns matching index >= 0, or -1 if not found.
 */
ssize_t yasvara_cam_meta_find_entry(
    const void* entries,
    size_t entry_count,
    uint32_t tag,
    bool sorted);

/**
 * Sorts `entries[0..entry_count]` by ascending `tag` using inlined Rust
 * unstable sort (zero heap allocation, zero indirect comparator calls).
 */
void yasvara_cam_meta_sort_entries(void* entries, size_t entry_count);

/**
 * Adds `delta` to `data.offset` for every out-of-line entry in `entries[0..entry_count]`.
 */
void yasvara_cam_meta_shift_offsets_add(
    void* entries,
    size_t entry_count,
    uint32_t delta);

/**
 * Subtracts `delta` from `data.offset` for every out-of-line entry in
 * `entries[0..entry_count]` whose `data.offset > threshold`.
 */
void yasvara_cam_meta_shift_offsets_sub(
    void* entries,
    size_t entry_count,
    uint32_t threshold,
    uint32_t delta);

/**
 * Validates untrusted camera_metadata_t header counts, capacities, and offsets
 * with overflow-checked arithmetic. Returns 0 if valid, -1 if invalid.
 */
int32_t yasvara_cam_meta_validate_header(
    uint32_t size,
    uint32_t entry_count,
    uint32_t entry_capacity,
    uint32_t entries_start,
    uint32_t data_count,
    uint32_t data_capacity,
    uint32_t data_start,
    size_t expected_size,
    bool has_expected_size);

#ifdef __cplusplus
}
#endif
