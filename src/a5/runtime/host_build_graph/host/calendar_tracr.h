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

#pragma once

#include "calendar_image.h"
#include "common/host_api.h"
#include "host_build_graph/runtime.h"

#ifdef ENABLE_TRACR
#include <tracr_simpler_api.hpp>

namespace simpler::percounter {

struct CalendarTracrRow {
    uint32_t slot;
    uint32_t task_id;
    bool predicated;
};

// Bind gives each execution its own range cells, even when Graph invocations share the same immutable row template.
inline void
retain_calendar_tracr(Runtime &runtime, const HostApi &api, const RangeCalendarImage &image, uint64_t device_calendar) {
    if (image.tracr_bytes == 0) return;
    const auto header = image.load<CalendarRangeHeader>(0);
    std::vector<std::vector<CalendarTracrRow>> lanes(header.worker_count);
    for (uint32_t worker = 0; worker < header.worker_count; ++worker) {
        const auto begin = image.load<uint32_t>(header.worker_index_offset + worker * sizeof(uint32_t));
        const auto end = image.load<uint32_t>(header.worker_index_offset + (worker + 1) * sizeof(uint32_t));
        for (auto r = begin; r < end; ++r) {
            const auto range = image.load<CalendarRange>(header.range_offset + r * sizeof(CalendarRange));
            const auto first =
                static_cast<uint32_t>((range.tracr_offset - image.tracr_begin) / sizeof(CalendarTracrInterval));
            for (uint32_t i = 0; i < range.row_count; ++i) {
                const auto row = image.load<CalendarExecutionRow>(range.rows_offset + i * sizeof(CalendarExecutionRow));
                if ((row.flags & CALENDAR_EXEC_CONTROL) != 0) continue;
                const auto dispatch = image.load<CalendarDispatch>(range.binding_offset + row.dispatch_offset);
                const auto extra = image.load<CalendarExecutionExtra>(range.binding_offset + dispatch.extra_offset);
                lanes[worker].push_back({first + i, extra.task_id, (row.flags & CALENDAR_EXEC_PREDICATE) != 0});
            }
        }
    }

    runtime.set_tracr_lane_writer([api, lanes = std::move(lanes), base = device_calendar + image.tracr_begin,
                                   bytes = image.tracr_bytes](const char *dir, int aicpu_threads) {
        // The A5 device system counter is the same nanosecond timebase used by TraCR on the AICPU.
        static_assert(PLATFORM_PROF_SYS_CNT_FREQ == 1000000000);
        std::vector<CalendarTracrInterval> ticks(bytes / sizeof(CalendarTracrInterval));
        if (api.copy_from_device(ticks.data(), reinterpret_cast<const void *>(base), bytes) != 0) {
            LOG_ERROR("TraCR calendar readback failed (%u bytes)", bytes);
            return -1;
        }
        for (size_t worker = 0; worker < lanes.size(); ++worker) {
            const auto channel = static_cast<uint16_t>(aicpu_threads + worker);
            std::vector<TraCR::Payload> records;
            records.reserve(2 * lanes[worker].size());
            for (const auto &row : lanes[worker]) {
                const auto &tick = ticks[row.slot];
                if (row.predicated && tick.start == 0 && tick.end == 0) continue;
                if (tick.start == 0 || tick.end < tick.start ||
                    (!records.empty() && tick.start < records.back().timestamp)) {
                    LOG_ERROR("TraCR invalid interval on calendar worker %zu, task %u", worker, row.task_id);
                    return -1;
                }
                records.push_back({channel, Kernel_to_Output_Fence, row.task_id, tick.start});
                records.push_back({channel, TraCR::EVENTID_RESET, UINT32_MAX, tick.end});
            }
            if (tracr_write_lane(dir, channel, records.data(), records.size()) != 0) return -1;
        }
        return 0;
    });
}
}  // namespace simpler::percounter
#endif
