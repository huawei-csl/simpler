#!/bin/bash
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

set -eo pipefail
root=$(realpath "$1")
physical=$2
logical=$3
out=$(realpath -m "$4")
toolkit=$(realpath "$5")
protocol=$6
case "$protocol" in dt|pr) ;; *) echo "Expected dt or pr" >&2; exit 2;; esac
run="$root/calendar/tools/case1_study/run.sh"
for mode in compact resident faithful; do
    bash "$run" "$root/calendar" "$mode" "$physical" "$logical" "$out/$mode" "$toolkit"
done
for mode in aicore base optimized; do
    sample=request
    if [[ $protocol == pr ]]; then sample=scene; fi
    bash "$run" "$root/$mode" "$mode" "$physical" "$logical" "$out/$mode" "$toolkit" "$sample"
done
