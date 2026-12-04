# Reproducing paged-attention Case1 on Ascend 950DT and 950PR

The single-launch Calendar prototype runs the full 256-row Case1 in one host call. The AICPU starts execution and the AIC/AIV workers advance through nine preloaded phases. The fastest measured end-to-end Calendar variant was the compact host split on DT and the single launch on both PR cards. On PR card 2, unoptimized AICPU had the shortest **native host call** among the single-launch schedulers.

## Reference measurements

Warm medians in milliseconds. Device is the native device-wall span. Native host is the enclosing `chip.run` span. Total starts before Python argument preparation and includes all calls, slicing, KV compaction and output assembly. Input generation, worker registration, reference calculation and golden checking are outside that timer. The three Calendar modes used the same patched build. The split modes use the ordinary Calendar path. For nine calls, sum the spans within each request before taking the median.

### 950DT device 0

| Scheduler | Device | Native host | Total |
|---|---:|---:|---:|
| Calendar single launch | 7.04 | 293.04 | 293.44 |
| Calendar compact split | 9.19 | 118.82 | 179.31 |
| Calendar full-cache split | 9.21 | 334.66 | 353.61 |
| Unoptimized AICPU | 74.63 | 160.06 | 160.44 |
| Optimized AICPU | 50.88 | 135.61 | 135.98 |
| AICore | 180.20 | 364.77 | 365.16 |

### 950PR devices 1 and 2

| Card | Scheduler | Device | Native host | Total |
|---|---|---:|---:|---:|
| 1 | Calendar single launch | 6.38 | 183.71 | 184.13 |
| 1 | Calendar compact split | 8.35 | 169.01 | 265.25 |
| 1 | Calendar full-cache split | 8.37 | 1037.15 | 1045.85 |
| 2 | Calendar single launch | 6.38 | 182.97 | 183.35 |
| 2 | Calendar compact split | 8.33 | 198.56 | 296.67 |
| 2 | Calendar full-cache split | 8.35 | 830.11 | 839.12 |
| 2 | Unoptimized AICPU | 53.17 | 157.86 | — |
| 2 | Optimized AICPU | 39.39 | 210.84 | — |
| 2 | AICore | 167.85 | 368.62 | — |

The PR baseline scene tests recorded native host and device timings. Their Python end-to-end totals were unmeasured. The baseline comparison was on card 2. The per-card suite below also allows collecting those baselines on card 1. Calendar and baseline jobs were separate reservations. Use timings as reference measurements rather than fixed pass thresholds.

The [reference CSVs](tools/case1_study/reference) retain cold measurements and unrounded medians. The historical DT split controls in `dt-requests.csv` came from a separate reservation from the three-way Calendar comparison.

## Prepare the host

Use an Ascend host with a working device driver, CANN compiler and environment, C++17 compiler, Git, Python, CMake, Ninja, and access to the project's pinned PTO-ISA source. Use the site's approved package mirror or wheelhouse on offline hosts. The measured PR host used Python 3.10 and CANN 9.3.0-beta.1. The DT host used Python 3.11 and CANN 9.2.0. Use a fresh, writable directory visible inside the queue job.

```bash
mkdir case1-study && cd case1-study
root=$PWD
git clone -b study/case1-calendar-950 https://github.com/huawei-csl/simpler.git calendar
git -C calendar worktree add --detach "$root/aicore" 99e0e266de9f22722bb8c3da77a29da9aa393eb0
git -C calendar worktree add --detach "$root/base" 4dac6de98bcaaac23084ec7b3b4846471fe02a6e
git -C calendar worktree add --detach "$root/optimized" 0fd2c2f5f71e613ccef78a46d50685f42ea7f3d7
bash calendar/tools/case1_study/check_host.sh calendar
```

The CPU probe models 36 clusters. Expect the stock plan to require 16,385 words and the prototype to require 1,993. The Calendar parent is `e02b28c98c4a8d9aa0e8795696018b3717650819`. The baseline refs on the fork are `upstream-head-aicpu` (AICore), `study/aicpu-base-7a2d` and `aicpu-plus-optimizations`. Build each revision's own Python binding and runtime. The recorded runs used CPU Torch for inputs and the golden.

```bash
# PR
toolkit=/usr/local/Ascend/cann-9.3.0-beta.1
# On DT use these two lines instead:
# toolkit=/usr/local/Ascend/canns/9.2.0/ascend-toolkit/latest
# git -C calendar show 14731b3fd -- src/a5/platform/onboard/host/ccu_domain_registration_hcomm.cpp | git -C calendar apply -
source "$toolkit/set_env.sh"
export ASCEND_HOME_PATH="$toolkit"
for tree in calendar aicore base optimized; do (
    set -e
    cd "$root/$tree"
    python3 -m venv --system-site-packages .venv
    source .venv/bin/activate
    python -m pip install 'torch==2.12.0' --index-url https://download.pytorch.org/whl/cpu
    SKBUILD_BUILD_TARGETS=_task_interface python -m pip install -e '.[test]'
    python simpler_setup/build_runtimes.py --platforms a5 --runtime host_build_graph
); done
```

The build manages `build/pto-isa` at each worktree's `pto_isa.pin`; pre-populate it with a clean checkout at that pin for offline builds. The DT compatibility patch adapts the Calendar host code to the older SDK's CCU enum. The three pinned baselines already contain that adaptation.

## Run through the device queue

Set the physical card and the logical card exposed inside its reservation. On the measured PR queue, physical card 1 or 2 appears as logical 0 inside the job. On DT use physical and logical 0. Use a fresh output directory per job. Run the PR cards sequentially. Disable swimlane and diagnostic profiling for these timings.

```bash
# Run in the shell with root and toolkit set above. Use a path without spaces.
physical=2       # PR: repeat with 1. DT: use 0.
logical=0
protocol=pr      # DT: use dt
out="$root/results-$protocol-$physical-$(date +%Y%m%d-%H%M%S)"
task-submit --list
task-submit --device "$physical" --max-time 2400 \
    "bash $root/calendar/tools/case1_study/suite.sh $root $physical $logical $out $toolkit $protocol"
# Use the returned ID for task-submit --status and task-submit --log.
```

The suite runs compact, single launch (`resident` in the output directories), then full-cache split (`faithful`). All three use seed 0, five warmups and 20 measured requests. The runner fills the output with NaNs before each request and checks all 524,288 values against the stock full-input CPU golden with `atol=rtol=0.001`. All should pass. The DT baselines use the same request timer. PR baselines reproduce the original scene protocol with three golden-check rounds followed by 105 timing rounds, discarding five warmups. To collect the missing Python totals on PR, run an individual baseline with the same queue wrapper and omit the final `scene` argument, for example:

```bash
task-submit --device "$physical" --max-time 1200 \
    "bash $root/calendar/tools/case1_study/run.sh $root/base base $physical $logical $out/base-request $toolkit"
```

For the standalone correctness run, pass the Calendar checkout and mode `validate` to `run.sh` inside the same queue wrapper. This records maximum absolute error for all 25 Case1 passes and checks SmallCase1 once. The original DT validation found a maximum error of 6.21e-6 and zero mismatches.

Each benchmark mode prints cold and warm results to the queue log. Keep `runtime.log`, the per-request `passes.jsonl`, and the scene test's `check.log` for baseline correctness. To recalculate from saved logs:

```bash
report="$root/calendar/tools/case1_study/report.py"
python3 "$report" "$out/resident/runtime.log" --passes "$out/resident/passes.jsonl"
# PR baseline
python3 "$report" "$out/base/runtime.log" --scene
```

## Where to continue

Case1 has 64 KV blocks per row and four synchronous kernel tasks per block. The orchestration opts in only for the Case1 shape and context lengths. Its nine phases cover eight groups of 31 rows and a final group of eight. On the actual devices, check the `A5 synchronous calendar` lines for 1,984 completion words, eight phase-boundary words and one lifecycle word. Expect 972 ranges on DT and 756 on PR. The 65,792 descriptors include 256 allocation-only descriptors and 65,536 executable tasks.

The implementation starts in the paged-attention orchestration's `build_paged_attention_graph_synchronous_calendar_phase_size`. The host resolves the optional declaration in `runtime_maker.cpp`, partitions in `calendar_phases.h` and allocates completion bits in `calendar_completion.h`. Existing device range gates advance the workers. Extending the synchronous declaration to a workload requires checking every kernel for deferred completion.

The largest unexplained host timing difference is in `chip.run.runner_run` for the single launch. Its warm median was 188.68 ms on DT and 43.86–44.32 ms on PR. The measured span covers launch through retirement. Its internal cost and the effect of host and SDK differences are still open.
