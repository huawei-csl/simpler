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
from batch_slice import make_slice
from test_paged_attention import TestPagedAttentionHostBuildGraphA5 as Base

CASE1 = next(case for case in Base.CASES if case["name"] == "Case1")
NOTIFY_WORD_LIMIT = 2048

mode, revision, device, logical = sys.argv[1:]
assert _task_interface.__build_commit__.startswith(revision)
case = Base()
params = CASE1["params"]
config = CASE1["config"]
batch = params["batch"]
split = mode in ("faithful", "compact")
if mode in ("resident", "faithful", "compact"):
    config = {**config, "runtime_env": {**config["runtime_env"], "ring_heap": 536870912}}
if split:
    blocks = (params["context_len"] + params["block_size"] - 1) // params["block_size"]
    step = (NOTIFY_WORD_LIMIT - 1) // blocks
    assert step == 31
else:
    step = batch
slices = [(i, min(batch, i + step)) for i in range(0, batch, step)]
torch.manual_seed(0)
worker = case._create_worker("a5", device_id=int(logical))
try:
    handle = worker.register(case.build_callable("a5"))
    signature = case.CALLABLE["orchestration"]["signature"]
    full = case.generate_args(params)
    golden = {arg.name: arg.value for arg in full.specs if isinstance(arg, TensorArg)}
    golden["out"] = torch.empty_like(full.out)
    compute_golden(golden, params)
    print(json.dumps(dict(mode=mode, physical_device=int(device), revision=_task_interface.__build_commit__, calls=len(slices),
                          warmups=5, measured=20, elements=full.out.numel(), threads=torch.get_num_threads())))
    for iteration in range(25):
        full.out.fill_(float("nan"))
        call_ns = 0
        start = perf_counter_ns()
        for begin, end in slices:
            args = (make_slice(full, begin, end, compact_kv=(mode == "compact"), block_size=params["block_size"])
                    if split else full)
            chip_args, keepalive = _build_l2_ref_args(args, signature, worker)
            run_config = case._build_config(config)
            call_start = perf_counter_ns()
            worker.run(handle, chip_args, config=run_config)
            call_ns += perf_counter_ns() - call_start
            if split:
                full.out[begin:end].copy_(args.out)
        total_ns = perf_counter_ns() - start
        close = torch.isclose(full.out, golden["out"], atol=case.ATOL, rtol=case.RTOL)
        mismatches = int((~close).sum())
        print(json.dumps(dict(iteration=iteration, call_ns=call_ns, total_ns=total_ns,
                              mismatches=mismatches)), flush=True)
        if mismatches:
            raise RuntimeError(f"{mode}: {mismatches} outputs outside tolerance in pass {iteration}")
        del args, chip_args, keepalive, run_config
finally:
    worker.close()
