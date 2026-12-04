# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import json
import sys
from time import perf_counter_ns

import torch
import _task_interface
from simpler_setup import TensorArg
from simpler_setup.scene_test import _build_l2_ref_args
from simpler_setup.goldens.paged_attention import compute_golden
from test_paged_attention import TestPagedAttentionHostBuildGraphA5

case = TestPagedAttentionHostBuildGraphA5()
name = sys.argv[1]
definition = next(item for item in case.CASES if item["name"] == name)
params = definition["params"]
config = definition.get("config", {})
if name == "Case1":
    config = {**config, "runtime_env": {**config["runtime_env"], "ring_heap": 536870912}}
warmups, measured = (5, 20) if name == "Case1" else (0, 1)
assert _task_interface.__build_commit__.startswith(sys.argv[2])
torch.manual_seed(0)
worker = case._create_worker("a5", device_id=int(sys.argv[3]))
try:
    handle = worker.register(case.build_callable("a5"))
    signature = case.CALLABLE["orchestration"]["signature"]
    args = case.generate_args(params)
    reference = {arg.name: arg.value for arg in args.specs if isinstance(arg, TensorArg)}
    reference["out"] = torch.empty_like(args.out)
    compute_golden(reference, params)
    print(json.dumps(dict(case=name, revision=_task_interface.__build_commit__, calls=1, warmups=warmups,
                          measured=measured, elements=args.out.numel(), threads=torch.get_num_threads())))
    for iteration in range(warmups + measured):
        args.out.fill_(float("nan"))
        start = perf_counter_ns()
        chip_args, keepalive = _build_l2_ref_args(args, signature, worker)
        run_config = case._build_config(config)
        call_start = perf_counter_ns()
        worker.run(handle, chip_args, config=run_config)
        end = perf_counter_ns()
        close = torch.isclose(args.out, reference["out"], atol=case.ATOL, rtol=case.RTOL)
        mismatches = int((~close).sum())
        max_abs_error = float((args.out - reference["out"]).abs().max())
        print(json.dumps(dict(iteration=iteration, call_ns=end-call_start, total_ns=end-start,
                              mismatches=mismatches, max_abs_error=max_abs_error)), flush=True)
        if mismatches:
            raise ValueError(f"{name} pass {iteration} had {mismatches} mismatches")
        del chip_args, keepalive, run_config
finally:
    worker.close()
