#!/bin/bash
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# Execute inside one task-submit reservation.
set -eo pipefail
method=$(cd "$(dirname "$0")" && pwd)
repo=$(realpath "$1")
mode=$2
physical=$3
logical=$4
out=$(realpath -m "$5")
source "${6:?pass the CANN toolkit directory}/set_env.sh"
export ASCEND_HOME_PATH="$6"
export GIT_CONFIG_COUNT=2 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0="$repo"
export GIT_CONFIG_KEY_1=safe.directory GIT_CONFIG_VALUE_1="$repo/build/pto-isa"
export PYTHONPATH="$repo/tests/st/a5/host_build_graph/paged_attention${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$out"
cd "$out"
trap 'chmod -R a+rX "$out"' EXIT
mkdir ascend
export ASCEND_PROCESS_LOG_PATH="$out/ascend"
py="$repo/.venv/bin/python"
case "$mode" in
    resident|faithful|compact|validate) rev=$(git -C "$method" rev-parse HEAD) ;;
    aicore) rev=99e0e266d ;;
    base) rev=4dac6de98 ;;
    optimized) rev=0fd2c2f5f ;;
    *) echo "Unknown mode: $mode" >&2; exit 2 ;;
esac
[[ $(git -C "$repo" rev-parse HEAD) == "$rev"* ]]
if [[ $mode == validate ]]; then
    for name in Case1 SmallCase1; do
        "$py" -u "$method/validate.py" "$name" "$rev" "$logical" >"$name.jsonl" 2>"$name.log"
    done
elif [[ ${7:-request} == scene ]]; then
    test "$mode" = aicore || test "$mode" = base || test "$mode" = optimized
    args=("$repo/tests/st/a5/host_build_graph/paged_attention/test_paged_attention.py" -p a5 -d "$logical" --case Case1 --manual include)
    "$py" -u "${args[@]}" --rounds 3 >check.log 2>&1
    "$py" -u "${args[@]}" --rounds 105 --skip-golden >runtime.log 2>&1
    "$py" "$method/report.py" runtime.log --scene
else
    "$py" -u "$method/benchmark.py" "$mode" "$rev" "$physical" "$logical" >passes.jsonl 2>runtime.log
    "$py" "$method/report.py" runtime.log --passes passes.jsonl
fi
