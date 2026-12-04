#!/bin/bash
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

set -euo pipefail
method=$(cd "$(dirname "$0")" && pwd)
repo=$(realpath "${1:?pass the patched Calendar checkout}")
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cd "$repo"
S=src/a5/runtime/host_build_graph
X=src
g++ -std=c++17 -O2 -I"$S" -I"$S/runtime" -I"$S/host" -I"$S/common" -Isrc/a5/runtime -Isrc/a5/platform/include -Isrc/common -I"$X/common" -I"$X/common/platform/include" -I"$X/common/log/include" -I"$X/common/task_interface" -Isrc/common/host_build_graph -Isrc/common/host_build_graph/shared -Isrc/common/host_build_graph/host "$method/host_probe.cpp" -o "$work/host_probe"
"$work/host_probe"
