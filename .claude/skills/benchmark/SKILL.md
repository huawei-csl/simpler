---
name: benchmark
description: Benchmark runtime performance on hardware. If the current branch has commits ahead of upstream/main or uncommitted changes, compares against the fork point (merge-base). Otherwise benchmarks current state only. Use when the user asks to benchmark, measure performance, or compare latency.
---

# Benchmark Workflow

Benchmark runtime performance on Ascend hardware. Automatically detects whether to run a single benchmark or a comparison.

## Modes

| Condition | Mode | What happens |
| --------- | ---- | ------------ |
| 0 commits ahead AND no uncommitted changes | **Single** | Benchmark current state and report its runtime-specific timing columns |
| >= 1 commits ahead OR uncommitted changes | **Compare** | Benchmark merge-base (worktree) AND current workspace, show comparison table |

## Input

Optional benchmark arguments forwarded to `tools/benchmark_rounds.sh`:

```text
/benchmark
/benchmark -d 4 -n 50
/benchmark --serial-orch-sched
```

Extra arguments (`-n`, `-r`, `--serial-orch-sched`, etc.) are forwarded to
`tools/benchmark_rounds.sh`.

### Device arguments (`-d`)

The `-d` flag specifies NPU device IDs.

On shared hosts, follow [the submission rules](../../rules/running-onboard.md#required-before-submission).
Run `task-submit --help` and `task-submit --skill` separately on each host.
Use one allocation per invocation of one case, including that case's warmup
and measured rounds. Compare the same case on the same physical device in
separate allocations. Never run two benchmarks on one device concurrently.

**Defaults** (when not specified): use `benchmark_rounds.sh` defaults (device 0, 100 rounds, a2a3, tensormap_and_ringbuffer).

## Runtime Selection

`tools/benchmark_rounds.sh` supports `-r <runtime>`:

- `tensormap_and_ringbuffer` (default)
- `host_build_graph`

Each architecture/runtime quadrant has its own list at the top of the script.
TMR reports Host / Device / Effective / Orch / Sched. HBG reports Host / Device
because its orchestration runs on the host and has no device-side Orch/Sched
windows. `--serial-orch-sched` is TMR-only and must be rejected for HBG.

## Evidence for a performance claim

Before measuring, identify the workload, the metric and its start and end
events, and the hypothesis the run can distinguish. For a comparison, record
both revisions, the configuration and what varies. Attribute a gain to one
change only when the comparison isolates it.

Report whether the target metric improved, including costs shifted to other
stages. Label exploratory runs that change the workload or execution semantics
and keep them separate from acceptance results. If only a phase was measured,
limit the claim to that phase.

## Preparation and execution

1. Fetch the target branch and identify the merge base. Record both revisions
   and their PTO-ISA pins. For each revision use a separate checkout and
   project-local venv. Build the binding and runtime with
   `python -m pip install --no-build-isolation -e .` in each checkout.
2. Use the architecture and runtime case list in `tools/benchmark_rounds.sh`.
   Prepare each selected case and its inputs before acquiring a device. The
   script loops over cases, so use its individual case command on shared hosts.
3. Inspect `task-submit --list` and use the installed help to select a device
   and timeouts. In each allocation activate the matching venv, confirm the
   working directory and run the [architecture precheck](../onboard-arch-precheck/SKILL.md)
   before the case. Use `$TASK_DEVICE` inside the job and isolate
   `ASCEND_PROCESS_LOG_PATH` for that invocation.
4. Submit each revision, runtime and case separately. Keep serial TMR and
   profiling passes separate too. Save the log and exit status for each job.
5. After device release, compare only complete, successful runs. Remove any
   temporary worktree created for the comparison after collecting the logs.

## Report results

Parse every `Avg <Metric>:` field present in the runtime's output. Missing
runtime-inapplicable columns are not zero measurements and must not be printed.

| Metric | Source | What it captures |
| ------ | ------ | ---------------- |
| Host | `[STRACE]` `chip.run` span | steady_clock around dispatch (Python overhead included); rendered from markers by `strace_timing --rounds-table` |
| Device | `[STRACE]` `chip.run.runner_run.device_wall` span | full on-NPU AICPU run wall (`AicpuPhase::RunWall`, `max(end) − min(start)` across threads); on TMR this whole run + teardown is strictly larger than the windows below |
| Effective | TMR orch/sched markers' device-domain `ts`+`dur` | TMR only: `max(orch_end,sched_end) − min(orch_start,sched_start)` — the orch∪sched merged window |
| Orch | `[STRACE]` `…device_wall.orch` span (`--rounds-table`) | TMR only: device orchestrator (graph-build) window |
| Sched | `[STRACE]` `…device_wall.sched` span (`--rounds-table`) | TMR only: scheduler dispatch/execution window |

The scene test only *emits* `[STRACE]` markers to stderr; `benchmark_rounds.sh`
tees the run and renders the Host/Device/Effective/Orch/Sched table with
`python -m simpler_setup.tools.strace_timing <log> --rounds-table`. All columns
come from the markers (onboard and sim) — no CANN device log is read.

Use Effective as the TMR headline metric. HBG has no equivalent phase window:
report Host and Device independently and do not synthesize an overall score
from one of them.

For a per-stage breakdown of `Host`/`Device` (host `bind`/`runner_run`/`validate`
plus TMR's AICPU `preamble`/`so_load`/`graph_build`
(`config_validate`/`arena_wire`/`sm_reset` prep sub-phases)/`post_orch`
subdivision), parse the `[STRACE]` markers with
`simpler_setup/tools/strace_timing.py` (add `--tree` for the nested view) — see
[docs/dfx/host-trace.md](../../../docs/dfx/host-trace.md). Same `SIMPLER_HOST_STRACE`
gate, no extra flag (set `SIMPLER_DEVICE_STRACE_ENABLE=0` to drop only the device
`clk=dev` markers).

### Single Mode

Use the runtime's actual column set; the five-column example below is TMR. An
HBG table contains only Host and Device.

```text
Benchmark at: <short SHA>
Args: -d 4 -n 100

Example                          Host (us)   Device (us)   Effective (us)    Orch (us)   Sched (us)
-------------------------------  ---------   -----------   --------------   ----------   ----------
alternating_matmul_add           480000.0        9050.0         1235.5          820.3       1235.4
benchmark_bgemm                  370000.0        7100.0          892.1          650.2        892.0
...
```

### Compare Mode

Show a comparison table per metric (one row per metric per example), **grouped
by runtime**. For TMR, `Effective` is the headline metric used in the overall
summary and the other four are context. HBG has no combined headline metric:
show Host and Device as independent rows and summarize regressions separately.

```text
Merge-base: <short SHA>  →  HEAD: <short SHA> (+ uncommitted)
Args: -d 4 -n 100
Device: baseline=4, current=4

### tensormap_and_ringbuffer

Example                      Base (us)   HEAD (us)   Delta (us)   Change (%)
---------------------------  ---------   ---------   ----------   ----------
alternating_matmul_add         1240.1      1235.5        -4.6       -0.37%
  (host)                     480000.0    470000.0    -10000.0       -2.08%
  (device)                     9000.0      8800.0       -200.0       -2.22%
  (orch)                        830.0       820.3        -9.7       -1.17%
  (sched)                      1240.0      1235.4        -4.6       -0.37%
benchmark_bgemm                 890.3       892.1        +1.8       +0.20%
  (host)                     370000.0    370500.0      +500.0       +0.14%
  (device)                     7100.0      7080.0       -20.0       -0.28%
  (orch)                        650.0       650.2        +0.2       +0.03%
  (sched)                       890.2       892.0        +1.8       +0.20%
...

Overall: X of Y examples improved, Z regressed   (based on Effective)
```

If baseline and current ran on **different devices**, add a note:

> Note: Baseline and current ran on different NPU devices (4 vs 6). Results within ±2% may reflect device-to-device variance rather than code changes. For definitive comparison, re-run on the same device with `/benchmark -d <single_device>`.

**Interpretation:**

| Change (%) | Assessment |
| ---------- | ---------- |
| < -2% | Notable improvement |
| -2% to +2% | Within noise margin |
| > +2% | Potential regression — flag for review |

If any example shows > 5% regression, highlight it explicitly.

## Error Handling

| Error | Action |
| ----- | ------ |
| `task-submit` cannot allocate the requested device count | Report the queue/allocation error; do not run outside the lock |
| Benchmark script fails | Report which examples failed; continue with remaining |
| No timing data | Warn: "No timing markers — ensure `SIMPLER_HOST_STRACE` is enabled" |
| All examples fail | Check: did you run `pip install -e .` in the worktree venv? |
| Worktree creation fails | Fall back to stash/checkout approach or report error |
| `Pre-built runtime binaries not found` | The venv `pip install -e .` should have built these; re-run it |
| `ModuleNotFoundError: _task_interface` | Venv not activated; add `source .venv/bin/activate &&` before the command |

## Checklist

- [ ] Mode detected (single vs compare)
- [ ] Architecture precheck passed in each case's own `task-submit` allocation
- [ ] PTO-ISA pinned to CI commit
- [ ] `PROJECT_ROOT` and `WORKTREE_ABS` absolute paths computed
- [ ] (Compare mode) Worktree created, venv built with `pip install -e .`
- [ ] (Compare mode) Baseline completed — venv activated, `pwd` confirmed worktree path before running
- [ ] Current completed in main workspace
- [ ] Worktree cleaned up (compare mode)
- [ ] Results table uses TMR's five columns or HBG's Host / Device columns
- [ ] (Compare mode) Device difference noted if applicable
- [ ] (Compare mode) Regressions > 2% flagged
