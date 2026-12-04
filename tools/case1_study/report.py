# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Report medians in milliseconds, grouping all launches of each request."""
import argparse
import json
import re
from pathlib import Path
from statistics import median

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("log", type=Path)
kind = parser.add_mutually_exclusive_group(required=True)
kind.add_argument("--scene", action="store_true")
kind.add_argument("--passes", type=Path)
args = parser.parse_args()
log = args.log.read_text()
count, calls = 105, 1
values = {}
if args.passes:
    info, *passes = [json.loads(line) for line in args.passes.read_text().splitlines() if line.startswith("{")]
    count, calls = 25, info["calls"]
    assert info["elements"] == 524288 and info["warmups"] == 5 and info["measured"] == 20
    assert [p["iteration"] for p in passes] == list(range(count))
    assert all(p["mismatches"] == 0 for p in passes)
    if info["mode"] == "resident":
        plans = [line for line in log.splitlines() if "A5 synchronous calendar:" in line]
        assert len(plans) == count and all("phases=9 " in line and "leased_words=1993 " in line for line in plans)
    values.update(worker=[p["call_ns"] for p in passes], total=[p["total_ns"] for p in passes])
for key, span in [("device", "chip.run.runner_run.device_wall"), ("native_host", "chip.run")]:
    matches = re.findall(r"\binv=(\d+) [^\n]*?\bname=" + re.escape(span) + r" [^\n]*?\bdur=(\d+)", log)
    assert [int(i) for i, _ in matches] == list(range(1, count*calls + 1)), span
    durations = [int(ns) for _, ns in matches]
    values[key] = [sum(durations[i:i+calls]) for i in range(0, len(durations), calls)]
for label, sample in [("cold", slice(0, 1)), ("warm", slice(5, None))]:
    print(label, {k + "_ms": round(median(v[sample])/1e6, 6) for k, v in values.items()})
