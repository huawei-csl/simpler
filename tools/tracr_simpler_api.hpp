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
 * Host side of the TraCR capture: allocate the device trace buffer before a
 * run, and retrieve it into ~/ascend/tracr_<sample>/ afterwards.
 *
 * Both entry points are no-ops returning 0 unless ENABLE_TRACR is defined, so
 * the call sites in each platform's device_runner carry no preprocessor.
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
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

/**
 * Resolve a leading ~ against HOME; other paths pass through unchanged.
 */
inline std::filesystem::path tracr_expand_user_path(const std::string &path) {
    if (!path.empty() && path[0] == '~') {
        const char *home = std::getenv("HOME");
        if (home == nullptr) throw std::runtime_error("HOME not set");

        std::string sub = path.substr(1);
        if (!sub.empty() && sub[0] == '/') sub = sub.substr(1);

        return std::filesystem::path(home) / sub;
    }
    return std::filesystem::path(path);
}

/**
 * Write one traces.bts per lane under base_dir, in the binary trace format the
 * tracr_process post-processor reads. Lanes that recorded nothing are skipped.
 */
inline int tracr_write_bts(
    const std::filesystem::path &base_dir, const TraCR::Payload *traces, const size_t *trace_counts, int num_threads
) {
    std::filesystem::create_directories(base_dir);

    for (int t = 0; t < num_threads; ++t) {
        const size_t num_traces = trace_counts[t];
        if (num_traces == 0) continue;

        if (num_traces > TraCR::CAPACITY) {
            LOG_ERROR("TraCR lane %d recorded %zu traces, past the %zu capacity", t, num_traces, TraCR::CAPACITY);
            return -1;
        }

        const std::filesystem::path thread_dir = base_dir / ("thread." + std::to_string(t + 1));
        std::filesystem::create_directories(thread_dir);

        const std::filesystem::path file_path = thread_dir / "traces.bts";
        std::ofstream out(file_path, std::ios::binary);
        if (!out) {
            LOG_ERROR("Cannot open %s", file_path.c_str());
            return -1;
        }

        out.write(
            reinterpret_cast<const char *>(traces + static_cast<size_t>(t) * TraCR::CAPACITY),
            static_cast<std::streamsize>(num_traces * sizeof(TraCR::Payload))
        );
        if (!out) {
            LOG_ERROR("Write failed for %s", file_path.c_str());
            return -1;
        }
    }
    return 0;
}

/**
 * Number of channels the device lanes occupy, and therefore the id of the first
 * host lane. MUST match the device half of the channel_names array built by
 * StoreTracrMetaData(), which checks the two agree.
 */
template <typename RuntimeT>
inline size_t DeviceChannelCount(RuntimeT &runtime) {
    return static_cast<size_t>(runtime.get_aicpu_thread_num()) +      // AICPU_i
           static_cast<size_t>(runtime.get_worker_count() / 3) +      // AICube_i
           static_cast<size_t>(2 * runtime.get_worker_count() / 3) +  // AIVector_i
           1;                                                         // INVALID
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
int TracrAicoreLanes2BTS(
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

    // Channel table layout, mirroring StoreTracrMetaData: aicpu_thread_num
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
 * Write the capture's metadata.json: one channel name per AICPU lane and per
 * AICore, plus the marker-id to marker-name table the lanes reference.
 */
template <typename RuntimeT>
int tracr_write_metadata(const std::filesystem::path &base_dir, RuntimeT &runtime) {
    nlohmann::json channel_names = nlohmann::json::array();
    for (int i = 0; i < runtime.get_aicpu_thread_num(); ++i) {
        channel_names.push_back("AICPU_" + std::to_string(i));
    }
    for (int i = 0; i < int(runtime.get_worker_count() / 3); ++i) {
        channel_names.push_back("AICube_" + std::to_string(i));
    }
    for (int i = 0; i < int(2 * runtime.get_worker_count() / 3); ++i) {
        channel_names.push_back("AIVector_" + std::to_string(i));
    }
    channel_names.push_back("INVALID");

    if (channel_names.size() != DeviceChannelCount(runtime)) {
        LOG_ERROR(
            "TraCR channel bookkeeping drift: %zu device channel names vs %zu counted", channel_names.size(),
            DeviceChannelCount(runtime)
        );
        return -1;
    }

    nlohmann::json metadata;
    metadata["channel_names"] = channel_names;
    metadata["num_channels"] = channel_names.size();
    metadata["markerTypes"] = nlohmann::json::object();
    for (int i = 0; i < MARKERTYPE_COUNT; ++i) {
        std::ostringstream oss;
        oss << std::setw(2) << std::setfill('0') << (i + 1);
        metadata["markerTypes"][oss.str()] = MarkerTypeNames[i];
    }
    metadata["pid"] = 1;
    metadata["tid"] = 0;

    std::ofstream file(base_dir / "metadata.json");
    if (!file.is_open()) {
        LOG_ERROR("%s", "Failed to open metadata.json for writing");
        return -1;
    }
    file << metadata.dump(4);
    return 0;
}

/**
 * Reserve the device trace buffer for this run: one TraCR::CAPACITY-entry lane
 * per AICPU thread, plus the per-lane fill counts the AICPU writes back.
 */
template <typename DeviceRunnerT, typename RuntimeT>
int tracr_alloc_device_buffers(DeviceRunnerT *device_runner, RuntimeT &runtime) {
    const size_t traces_bytes =
        sizeof(TraCR::Payload) * static_cast<size_t>(runtime.get_aicpu_thread_num()) * TraCR::CAPACITY;
    void *traces = device_runner->allocate_tensor(traces_bytes);
    if (traces == nullptr) {
        LOG_ERROR("TraCR trace buffer: alloc %zu bytes failed", traces_bytes);
        return -1;
    }

    const size_t counts_bytes = static_cast<size_t>(runtime.get_aicpu_thread_num()) * sizeof(size_t);
    void *counts = device_runner->allocate_tensor(counts_bytes);
    if (counts == nullptr) {
        LOG_ERROR("TraCR lane counts: alloc %zu bytes failed", counts_bytes);
        device_runner->free_tensor(traces);
        return -1;
    }

    runtime.set_tracr_data(reinterpret_cast<uint64_t>(traces));
    runtime.set_tracr_data_sizes(reinterpret_cast<uint64_t>(counts));
    return 0;
}

/**
 * Copy this run's traces back from the device, write them under
 * ~/ascend/tracr_<sample>/proc.<1000 + device id>/, and release the device
 * buffer. The caller must have synchronized the run's streams first, so the
 * AICPU has finished writing into the buffer.
 */
template <typename DeviceRunnerT, typename RuntimeT>
int tracr_store_traces_impl(DeviceRunnerT *device_runner, RuntimeT &runtime) {
    static_assert(
        std::is_trivially_copyable_v<TraCR::Payload>, "TraCR::Payload must be trivially copyable for raw binary dump"
    );

    // Reserved per prepare and released here, but a Runtime object is shared
    // across overlapping pipeline slots, so a predecessor's drain can already
    // have released the buffer a successor reserved. There is then nothing to
    // capture, which must not fail the successor's run.
    const int num_threads = runtime.get_aicpu_thread_num();
    if (runtime.get_tracr_data() == 0 || runtime.get_tracr_data_sizes() == 0 || num_threads <= 0) {
        LOG_WARN("No TraCR buffer is reserved for this run (aicpu_thread_num=%d); capturing nothing", num_threads);
        return 0;
    }

    std::vector<TraCR::Payload> traces(TraCR::CAPACITY * static_cast<size_t>(num_threads));
    int rc = device_runner->copy_from_device(
        traces.data(), reinterpret_cast<void *>(runtime.get_tracr_data()), traces.size() * sizeof(TraCR::Payload)
    );
    if (rc != 0) {
        LOG_ERROR("copy_from_device of the TraCR trace buffer failed rc=%d", rc);
        return rc;
    }

    std::vector<size_t> trace_counts(static_cast<size_t>(num_threads));
    rc = device_runner->copy_from_device(
        trace_counts.data(), reinterpret_cast<void *>(runtime.get_tracr_data_sizes()),
        trace_counts.size() * sizeof(size_t)
    );
    if (rc != 0) {
        LOG_ERROR("copy_from_device of the TraCR lane counts failed rc=%d", rc);
        return rc;
    }

    // One capture directory per run. PYPTO_RUN_SAMPLE_ID seeds the counter so a
    // benchmark's repeated runs land in sibling directories rather than
    // overwriting each other.
    static size_t sample_id = []() {
        const char *env = std::getenv("PYPTO_RUN_SAMPLE_ID");
        return env != nullptr ? std::stoul(env) : 0UL;
    }();
    const std::filesystem::path base_dir = tracr_expand_user_path(
        "~/ascend/tracr_" + std::to_string(sample_id++) + "/proc." + std::to_string(1000 + device_runner->device_id())
    );

    rc = tracr_write_bts(base_dir, traces.data(), trace_counts.data(), num_threads);
    if (rc != 0) return rc;

    // AICore lanes continue the thread numbering after the AICPU threads, so
    // the merged trace shows the cores beside the threads that dispatched them.
    const int aicore_lanes = TracrAicoreLanes2BTS(device_runner, runtime, static_cast<size_t>(num_threads), base_dir);
    if (aicore_lanes < 0) {
        LOG_ERROR("TracrAicoreLanes2BTS() failed");
        return -1;
    }
    if (aicore_lanes > 0) {
        LOG_TIMING("[TraCR] wrote %d AICore lane(s)", aicore_lanes);
    }

    device_runner->free_tensor(reinterpret_cast<void *>(runtime.get_tracr_data()));
    device_runner->free_tensor(reinterpret_cast<void *>(runtime.get_tracr_data_sizes()));
    runtime.set_tracr_data(0);
    runtime.set_tracr_data_sizes(0);
    if (device_runner->get_tracr_aicore_base() != 0) {
        device_runner->free_tensor(reinterpret_cast<void *>(device_runner->get_tracr_aicore_base()));
        device_runner->set_tracr_aicore_base(0);
    }

    return tracr_write_metadata(base_dir, runtime);
}

/**
 * The trace capture runs inside the device drain path, where an escaping
 * exception is caught blind and reported as an internal device error. A
 * filesystem that cannot take the traces must fail the capture, not the run's
 * diagnosis, so every throw is converted to a return code here.
 */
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
uint64_t DevAllocTracrAicore(DeviceRunnerT *device_runner) {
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

template <typename DeviceRunnerT, typename RuntimeT>
int tracr_store_traces(DeviceRunnerT *device_runner, RuntimeT &runtime) {
    try {
        return tracr_store_traces_impl(device_runner, runtime);
    } catch (const std::exception &e) {
        LOG_ERROR("TraCR capture threw: %s", e.what());
        return -1;
    } catch (...) {
        LOG_ERROR("%s", "TraCR capture threw a non-std exception");
        return -1;
    }
}

#else /* ENABLE_TRACR */

template <typename DeviceRunnerT, typename RuntimeT>
inline int tracr_alloc_device_buffers(DeviceRunnerT *, RuntimeT &) {
    return 0;
}

template <typename DeviceRunnerT, typename RuntimeT>
inline int tracr_store_traces(DeviceRunnerT *, RuntimeT &) {
    return 0;
}

/**
 * 0 is the "off" value the kernel entry reads as "not recording", so a build
 * without TraCR needs no guard at the call site.
 */
template <typename DeviceRunnerT>
inline uint64_t DevAllocTracrAicore(DeviceRunnerT *) {
    return 0;
}

#endif /* ENABLE_TRACR */
