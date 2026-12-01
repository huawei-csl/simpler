/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */

/**
 * Host side of the AICore TraCR lanes: the device record region's whole
 * lifetime -- reserve it before a run, decode it into `.bts` lanes afterwards,
 * release it.
 *
 * Separate from `tracr_simpler_api.hpp`, which owns the AICPU lanes, because
 * the two halves have no data in common: the AICPU writes a `TraCR::Payload`
 * array through the Runtime, each AICore writes packed int64 words into its own
 * slice of a region the DeviceRunner holds. The AICPU half stands alone, so
 * keeping it that way is what lets the AICore lanes be added to a capture
 * without rewriting it.
 *
 * Every entry point is a no-op returning the "off" value unless ENABLE_TRACR is
 * defined, so the call sites carry no preprocessor.
 */

#pragma once

#include <cstdint>

#include "common/unified_log.h"

#include <tracr_simpler_markers.hpp>
#include "aicore/tracr_aicore_layout.h"
#include "common/platform_config.h"

#ifdef ENABLE_TRACR

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

/**
 * Number of channels the device lanes occupy, and therefore the id of the first
 * host lane. The AICore lanes index this table, so it must agree with the
 * channel_names array `tracr_write_metadata` builds.
 */
template <typename RuntimeT>
inline size_t tracr_device_channel_count(RuntimeT &runtime) {
    return static_cast<size_t>(runtime.get_aicpu_thread_num()) +      // AICPU_i
           static_cast<size_t>(runtime.get_worker_count() / 3) +      // AICube_i
           static_cast<size_t>(2 * runtime.get_worker_count() / 3) +  // AIVector_i
           1;                                                         // INVALID
}

/**
 * True when a built channel_names array has the length the lane numbering
 * assumes. A mismatch would silently shift every AICore lane onto a wrong
 * channel name, so the caller must fail the capture rather than publish it.
 */
template <typename RuntimeT>
inline bool tracr_check_channel_count(size_t built, RuntimeT &runtime) {
    const size_t counted = tracr_device_channel_count(runtime);
    if (built == counted) return true;
    LOG_ERROR("TraCR channel bookkeeping drift: %zu device channel names vs %zu counted", built, counted);
    return false;
}

/**
 * Serialize the AICore record slices as `.bts` lanes.
 *
 * One slice per core; a slice whose count word is 0 wrote nothing and is
 * skipped, which is why the region is zeroed at allocation. `first_thread_index`
 * continues the `thread.<n>` numbering after the AICPU threads, and each payload
 * is stamped with the channel the writer's identity word resolves to -- the
 * kernel cannot know that index, because the channel table is sized by the run's
 * core count.
 *
 * Returns the number of lanes written, or -1 on failure.
 */
template <typename DeviceRunnerT, typename RuntimeT>
int tracr_write_aicore_bts(
    DeviceRunnerT *device_runner, RuntimeT &runtime, size_t first_thread_index, const std::filesystem::path &proc_dir
) {
    const uint64_t base = device_runner->get_tracr_aicore_base();
    if (base == 0) return 0;

    const size_t words = static_cast<size_t>(PLATFORM_MAX_CORES) * kTracrAicoreWordsPerCore;
    std::vector<int64_t> host(words, 0);
    if (device_runner->copy_from_device(host.data(), reinterpret_cast<void *>(base), words * sizeof(int64_t)) != 0) {
        LOG_ERROR("TraCR AICore region: readback failed");
        return -1;
    }

    // Channel table layout, mirroring tracr_write_metadata: aicpu_thread_num
    // AICPU_i, then worker_count/3 AICube_i, then 2*worker_count/3 AIVector_i.
    const int aicpu = runtime.get_aicpu_thread_num();
    const int cube_count = static_cast<int>(runtime.get_worker_count() / 3);

    int lanes = 0;
    for (int core = 0; core < PLATFORM_MAX_CORES; ++core) {
        const int64_t *slice = host.data() + static_cast<size_t>(core) * kTracrAicoreWordsPerCore;
        const int64_t count = slice[0];
        if (count <= 0) continue;

        const int64_t dropped = slice[1];
        if (dropped > 0) {
            LOG_TIMING(
                "[TraCR] AICore slice %d dropped %lld record(s): buffer too small", core,
                static_cast<long long>(dropped)
            );
        }

        const int core_type = tracr_identity_core_type(slice[2]);
        const int block_idx = tracr_identity_block_idx(slice[2]);
        // CoreType::AIC == 0, AIV == 1.
        const int channel = (core_type == 0) ? (aicpu + block_idx) : (aicpu + cube_count + block_idx);

        const int64_t capacity = tracr_capacity_for_words(kTracrAicoreWordsPerCore);
        const int64_t usable = (count < capacity) ? count : capacity;

        std::vector<TraCR::Payload> payloads;
        payloads.reserve(static_cast<size_t>(usable));
        for (int64_t i = 0; i < usable; ++i) {
            const int64_t word0 = slice[kTracrHeaderWords + i * kTracrWordsPerPayload];
            const int64_t ts = slice[kTracrHeaderWords + i * kTracrWordsPerPayload + 1];
            TraCR::Payload payload;
            payload.channelId = static_cast<uint16_t>(channel);
            payload.eventId = static_cast<uint16_t>((static_cast<uint64_t>(word0) >> 16) & 0xFFFFu);
            payload.extraId = static_cast<uint32_t>(static_cast<uint64_t>(word0) >> 32);
            payload.timestamp = static_cast<uint64_t>(ts);
            payloads.push_back(payload);
        }

        std::filesystem::path thread_dir = proc_dir / ("thread." + std::to_string(first_thread_index + lanes + 1));
        std::filesystem::create_directories(thread_dir);
        std::ofstream out(thread_dir / "traces.bts", std::ios::binary);
        if (!out) {
            LOG_ERROR("Cannot open %s", (thread_dir / "traces.bts").c_str());
            return -1;
        }
        out.write(reinterpret_cast<const char *>(payloads.data()), payloads.size() * sizeof(TraCR::Payload));
        if (!out) {
            LOG_ERROR("Write failed for %s", (thread_dir / "traces.bts").c_str());
            return -1;
        }
        ++lanes;
    }
    return lanes;
}

/**
 * Write this run's AICore lanes beside the AICPU ones and release the record
 * region. `first_thread_index` is the AICPU lane count, so the cores appear
 * after the threads that dispatched them.
 *
 * The region is freed here because this is the last reader of it; a run that
 * recorded nothing still allocated one.
 *
 * Returns 0, or -1 when the lanes could not be written.
 */
template <typename DeviceRunnerT, typename RuntimeT>
int tracr_store_aicore_lanes(
    DeviceRunnerT *device_runner, RuntimeT &runtime, size_t first_thread_index, const std::filesystem::path &base_dir
) {
    const int lanes = tracr_write_aicore_bts(device_runner, runtime, first_thread_index, base_dir);
    if (lanes < 0) {
        LOG_ERROR("%s", "tracr_write_aicore_bts() failed");
        return -1;
    }
    if (lanes > 0) {
        LOG_TIMING("[TraCR] wrote %d AICore lane(s)", lanes);
    }

    if (device_runner->get_tracr_aicore_base() != 0) {
        device_runner->free_tensor(reinterpret_cast<void *>(device_runner->get_tracr_aicore_base()));
        device_runner->set_tracr_aicore_base(0);
    }
    return 0;
}

/**
 * Allocate the AICore TraCR record region and hand back its device address.
 *
 * One slice of `kTracrAicoreWordsPerCore` int64 words per core, indexed by the
 * kernel entry as `base + block_idx * kTracrAicoreWordsPerCore`. Cores never
 * share a slice, so the count word is a plain load/store and two concurrent
 * kernels cannot corrupt each other's records.
 *
 * **Zeroed here, and that is not optional.** The device writes a record count
 * into word 0 and the host decodes that many records back. A buffer the device
 * never touches -- TraCR compiled out of the kernel, or simply no comm on that
 * core -- would otherwise present stale GM as a count, and the host would decode
 * garbage rather than nothing. Zeroing makes "did not record" read as "no
 * records" instead of as a large number of nonsense ones.
 *
 * Returns 0 on failure, which the caller stores as the "off" value.
 */
template <typename DeviceRunnerT>
uint64_t tracr_alloc_aicore_region(DeviceRunnerT *device_runner) {
    const size_t bytes = static_cast<size_t>(PLATFORM_MAX_CORES) * kTracrAicoreWordsPerCore * sizeof(int64_t);
    void *dev_ptr = device_runner->allocate_tensor(bytes);
    if (dev_ptr == nullptr) {
        LOG_ERROR("TraCR AICore region: alloc %zu bytes failed", bytes);
        return 0;
    }
    if (device_runner->device_memset(dev_ptr, 0, bytes) != 0) {
        LOG_ERROR("TraCR AICore region: zeroing %zu bytes failed", bytes);
        device_runner->free_tensor(dev_ptr);
        return 0;
    }
    const uint64_t base = reinterpret_cast<uint64_t>(dev_ptr);
    device_runner->set_tracr_aicore_base(base);
    return base;
}

#else /* ENABLE_TRACR */

/**
 * 0 is the "off" value the kernel entry reads as "not recording", so a build
 * without TraCR needs no guard at the call site.
 */
template <typename DeviceRunnerT>
inline uint64_t tracr_alloc_aicore_region(DeviceRunnerT *) {
    return 0;
}

#endif /* ENABLE_TRACR */
