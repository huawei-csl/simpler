# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import torch
from simpler_setup import TaskArgsBuilder, TensorArg


def make_slice(full, b0, b1, compact_kv=False, block_size=128):
    """Build a fresh contiguous TaskArgsBuilder for batch rows [b0, b1).

    With compact_kv, gather only the KV blocks this slice references into a
    smaller cache and remap the block table, so the bind does not carry the
    full 512 MB Case1 KV cache for every sub-run.
    """
    by_name = {s.name: s for s in full.specs}

    def sliced(name):
        return by_name[name].value[b0:b1].contiguous().clone()

    query = sliced("query")
    block_table = sliced("block_table")
    context_lens = sliced("context_lens")
    out = sliced("out")
    host_cl = sliced("host_context_lens")
    host_bt = sliced("host_block_table")
    key_cache = by_name["key_cache"].value
    value_cache = by_name["value_cache"].value

    if compact_kv:
        total_blocks = key_cache.shape[0]
        bn_used = int((int(context_lens.max()) + block_size - 1) // block_size)
        used = torch.unique(block_table[:, :bn_used].reshape(-1).long())
        remap = torch.full((total_blocks,), -1, dtype=torch.int32)
        remap[used] = torch.arange(used.numel(), dtype=torch.int32)
        block_table = remap[block_table.long()].clamp_min(0).to(torch.int32)
        host_bt = remap[host_bt.long()].clamp_min(0).to(torch.int32)
        key_cache = key_cache[used].contiguous()
        value_cache = value_cache[used].contiguous()

    new_vals = {
        "query": query,
        "key_cache": key_cache,
        "value_cache": value_cache,
        "block_table": block_table,
        "context_lens": context_lens,
        "out": out,
        "host_context_lens": host_cl,
        "host_block_table": host_bt,
    }
    specs = []
    for spec in full.specs:
        if isinstance(spec, TensorArg) and spec.name in new_vals:
            specs.append(spec._replace(value=new_vals[spec.name]))
        else:
            specs.append(spec)
    return TaskArgsBuilder(*specs)
