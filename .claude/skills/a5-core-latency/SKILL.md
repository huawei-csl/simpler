---
name: a5-core-latency
description: Measure core-to-core hand-off latency on an Ascend a5 part — AICPU↔AICPU, AICPU↔AICore and AICore↔AICore — and recover the die/cluster topology from timing alone. Use when porting the ping-pong tools to a new box or SKU, when asked what a core-to-core handshake costs, or when a scheduling change depends on where two endpoints sit.
---

# a5 core-to-core latency

Two standalone CANN tools under `tools/cann-examples/` measure every hand-off
path on an a5 chip. This skill is the run order and the traps; the tools' own
docs are the reference:

| Doc | What it holds |
| --- | --- |
| [`aicpu-pingpong/README.md`](../../../tools/cann-examples/aicpu-pingpong/README.md) | AICPU↔AICPU protocol, modes, output format |
| [`aicpu-pingpong/PORTING.md`](../../../tools/cann-examples/aicpu-pingpong/PORTING.md) | moving to a new box: discovery, traps, reference matrices |
| [`aicpu-aicore-pingpong/README.md`](../../../tools/cann-examples/aicpu-aicore-pingpong/README.md) | the four modes, build, run recipes, env knobs |
| [`a5-latency-findings/README.md`](../../../tools/cann-examples/a5-latency-findings/README.md) | every measured number, with its scope and caveats |

## 0. Preconditions

```bash
command -v task-submit            # all device work goes through it
command -v ccec                   # else `pip install .` silently builds sim only
echo "$ASCEND_HOME_PATH"
```

The AICPU↔AICore path (mode 1) needs simpler's dispatcher `.so`. Build it with
`ccec` on `PATH`, or `detect_buildable_platforms()` sees no onboard toolchain
and produces nothing:

```bash
PATH=$ASCEND_HOME_PATH/bin:$PATH pip install --no-build-isolation .
# -> build/lib/a5/dispatcher/libsimpler_aicpu_dispatcher.so
```

A full a5 onboard build may fail *after* that point on an older CANN; the
dispatcher is produced first, so the ping-pong tools are not blocked by it.

## 1. Build

Three trees. The AICPU halves are always aarch64, so cross-compile them on an
x86 host and build natively on an aarch64 one.

```bash
REPO=$PWD
T=$REPO/tools/cann-examples
CC_AARCH64=$ASCEND_HOME_PATH/tools/hcc/bin/aarch64-target-linux-gnu

# AICPU <-> AICPU
cmake -B $T/aicpu-pingpong/device/build -S $T/aicpu-pingpong/device \
  -DCMAKE_C_COMPILER=$CC_AARCH64-gcc -DCMAKE_CXX_COMPILER=$CC_AARCH64-g++ \
  && cmake --build $T/aicpu-pingpong/device/build
cmake -B $T/aicpu-pingpong/host/build -S $T/aicpu-pingpong/host \
  && cmake --build $T/aicpu-pingpong/host/build

# AICPU <-> AICore and AICore <-> AICore
cmake -B $T/aicpu-aicore-pingpong/device-aicore/build -S $T/aicpu-aicore-pingpong/device-aicore \
  && cmake --build $T/aicpu-aicore-pingpong/device-aicore/build
cmake -B $T/aicpu-aicore-pingpong/device-aicpu/build -S $T/aicpu-aicore-pingpong/device-aicpu \
  -DCMAKE_C_COMPILER=$CC_AARCH64-gcc -DCMAKE_CXX_COMPILER=$CC_AARCH64-g++ \
  && cmake --build $T/aicpu-aicore-pingpong/device-aicpu/build
cmake -B $T/aicpu-aicore-pingpong/host/build -S $T/aicpu-aicore-pingpong/host \
  && cmake --build $T/aicpu-aicore-pingpong/host/build
```

Both host `CMakeLists.txt` default `ASCEND_DRIVER_LIB_DIR` to
`/usr/local/Ascend/driver/lib64/driver`, because `libascendcl` pulls
`libascend_dump.so`, which resolves `drvHdc*` against `libascend_hal.so` from
the **driver** package rather than the toolkit. Override it where the driver
lives elsewhere; a link failure naming `drvHdcClientCreate` is this.

## 2. Census first, always

**Never assume the core count or the slot set on an unfamiliar part.** The slot
space is 108 wide on every a5 SKU and is occupied *sparsely*: a part with fewer
clusters leaves holes that no arithmetic on the core count predicts (one
measured part is missing die 1 cluster 4 entirely). The census launch cannot
block — every block writes one line and returns.

```bash
mkdir -p "$OUT/ascend"; export ASCEND_PROCESS_LOG_PATH="$OUT/ascend"
export PP_PARTNER_O=$T/aicpu-aicore-pingpong/device-aicore/build/aicpu_aicore_pingpong_partner.o
task-submit --device "$DEV" --timeout 600 --max-time 300 --run \
  "$T/aicpu-aicore-pingpong/host/build/launch_pp_census $DEV 0"
```

Expect `[chip] N cube + M vector cores -> K slots; blockDim=N (queried)` and
`[census] K occupied slots: ...`. The launcher queries
`aclGetDeviceCapability(ACL_DEVICE_INFO_AI_CORE_NUM)` and hard-errors if an
explicit blockDim exceeds it — **do not defeat that by passing argv[3]
blindly.** Over-dispatching stalls the stream until the op-execute timeout with
*nothing in any device log*; the only symptom is a host plog line reading
`SynchronizeExecutedTask: report three minutes timeout`.

## 3. The three measurements

`<device_id> [launch_count] [iters] [reps] [warmup]` for the AICPU tool;
`<device_id> <mode> <blockDim> <slot_a> <slot_b> <cpu_a> <cpu_b> <iters> <warmup>`
for the other. `launch_count = 0` and `blockDim = 0` both mean "ask the device".

```bash
# AICPU <-> AICPU: pair matrix + per-address line sweep + ALU clock probe
export SIMPLER_DISPATCHER_SO=$REPO/build/lib/a5/dispatcher/libsimpler_aicpu_dispatcher.so
export SIMPLER_AICPU_PINGPONG_SO=$T/aicpu-pingpong/device/build/libaicpu_pingpong.so
task-submit --device "$DEV" --run \
  "$T/aicpu-pingpong/host/build/aicpu_pingpong $DEV 0 5000 8 1000"

# AICore <-> AICore: every unordered pair (mode 3)
PP_ARENAS=8 PP_REPS=1 task-submit --device "$DEV" --run \
  "$T/aicpu-aicore-pingpong/host/build/launch_pp_census $DEV 3 0 0 255 2 99 2000 1000"

# AICPU <-> AICore (mode 1) — needs the dispatcher SO
PP_ARENAS=8 task-submit --device "$DEV" --run \
  "$T/aicpu-aicore-pingpong/host/build/launch_pp_census $DEV 1 0 0 255 2 99 2000 1000"
```

Redirect with `stdbuf -o0 -e0 ... > file` — `| tee` block-buffers and an
interrupted run leaves an empty log.

## 4. Reading it — four traps, each cost a day

- **An AICPU cross-cluster number is a draw, not a cost.** It is set by the
  contended line's *physical* address, quantised at aligned 512 bytes, and
  redrawn every process: the same pair spans 1101–1627 ns on one measured part.
  Only the same-cluster diagonal (~192 ns) reproduces. Quote the **line sweep**
  (min/median/max), or a floor over 5–6 whole sweeps labelled as a floor. A
  single matrix's off-diagonal cells are one draw each.
- **Check the ALU probe before believing any movement.** Both roles time a
  dependent chain inside the measured launch; it has read 800.1 µs ± 0.3 on
  every part so far. A hand-off that moves while the probe does not is not the
  clock. A probe that moves with it is.
- **Floors are not portable between builds.** The same tool rebuilt with a
  larger arena moved one floor from 975 to 1114 ns. The *contrasts* held.
  Quote structure, never a constant, and record the compiler and `-march`.
- **Trust the status column.** `partner-absent`, `spin-budget`, `migrated`,
  `[role-missing]` and `lines N/64` each mean the number beside them is not a
  clean measurement. Say so rather than averaging it away.

The AICPU side of every tool here resolves **clusters, not dies** — verified on
a part whose die assignment is known. Do not label an AICPU's die from any of
these numbers. The AICore side does resolve dies, blindly: threshold the matrix
at its widest empty band and take connected components.

## 5. Reference numbers to compare against

| | `Ascend950DT_9592` | `Ascend950PR_957b` |
| --- | ---: | ---: |
| AICore pairs, same cluster / same die / across dies | 366.9 / 384.0 / 722.9 | 390.6 / 389.7 / 791.3 |
| empty band at the die split | 241.1 | 328.1 |
| blind bipartition | 54/54 exact | 42/42 exact |
| AICPU same cluster | 192 | 191 |
| AICPU cross cluster, over addresses | 1066–1627 (by cluster pair) | 1161–1564 |
| AICPU ALU probe | 800.1 µs | 800.1 µs |
| user-schedulable AICPUs (`present`) | 7 (`0-7`) | 3 (`0-3`) |

ns unless stated. Full provenance and caveats in the findings doc.

## 6. Hygiene

- Every device run through `task-submit`; `ASCEND_PROCESS_LOG_PATH` into the
  run's own directory so the device log is not fished out of a shared default.
- `npu-smi` queries may be retried through the queue; **never** retry a `set`,
  `clear` or `upgrade` that way.
- Report the discovery spread line verbatim, the `CSV,` and `LINE,` blocks from
  every sweep (not a merged matrix), the probe column, and the timer frequency.
  §6 of `PORTING.md` is the full hand-back list.
