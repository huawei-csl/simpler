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

#include "host/calendar_image.h"
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

using namespace simpler::percounter;

static RangeCalendarImage make_image(int batch, int stride) {
  std::vector<CalendarPhase> phases;
  std::vector<RangeCalendarInput> inputs;
  CalendarPhase original;
  const auto add = [&](uint8_t mask, std::vector<int32_t> parents) -> int32_t {
    const uint32_t local = original.tasks.size();
    TaskInput item{};
    item.active_mask = mask;
    item.core_type_index = mask == 1 ? 0 : 1;
    item.block_num = item.subtask_count = 1;
    original.task_ids.push_back(local);
    original.fanins.push_back(std::move(parents));
    original.tasks.push_back(item);
    return local;
  };
  for (int b = 0; b < batch; ++b) {
    int32_t prev = -1;
    for (int k = 0; k < 64; ++k) {
      auto qk = add(1, {});
      auto sf = add(2, {qk});
      auto pv = add(1, {sf});
      std::vector<int32_t> parents{sf, pv};
      if (prev >= 0)
        parents.push_back(prev);
      prev = add(2, std::move(parents));
    }
  }
  calendar_phase_detail::bind_fanins(original);
  const uint32_t limit = stride == 0 ? 0 : stride * 256;
  if (!plan_calendar_phases(original.tasks, {}, &phases, limit))
    std::abort();
  if (phases.size() != (stride == 0 ? 1 : 9))
    std::abort();
  if (stride && (phases.front().tasks.size() != 7936 ||
                 phases.back().tasks.size() != 2048))
    std::abort();
  for (auto &phase : phases) {
    auto plan = std::make_shared<CalendarPlan>();
    if (!build_static_calendar(phase.tasks, 36, {}, plan.get()))
      std::abort();
    inputs.push_back({&phase, plan, false});
  }
  RangeCalendarImage image;
  if (!build_range_calendar(inputs, {}, batch * 256, 36, &image))
    std::abort();
  auto hdr = image.load<CalendarRangeHeader>(0);
  std::printf("batch=%d phases=%zu tasks=%zu ranges=%u completion=%u "
              "phase_words=%u fanin_words=%u lease=%u image_bytes=%zu\n",
              batch, phases.size(), image.completion.tasks.size(),
              hdr.range_count, image.completion.slot_count,
              image.phase_slot_count, image.fanin_slot_count,
              hdr.notify_slots_count + 1, image.bytes.size());
  if (hdr.notify_slots_count + 1 != (stride == 0 ? 16385 : 1993))
    std::abort();
  for (const auto &counter : image.completion.tasks)
    if ((counter.defer_bit == 0) != (stride != 0))
      std::abort();
  return image;
}
int main() {
  make_image(256, 0);
  make_image(256, 31);
}
