# A5 HBG AICPU subtask completion counters

**2026-12-23** · Retained cache-line isolation only after testing on Ascend 950PR

## Question

Could fewer shared atomic updates make AICPU scheduling faster? The old
A2/A3 completion-mark branches grouped updates to a watermark. A5 HBG
has no such watermark. The proposed target here was the counter that
determines when the last subtask can release dependent work.

## Experiment

The reference was `host_build_graph_aicpu` at `0822d8384`. The builds
changed only the AICPU scheduler. The host runtime, AICore executor and
workload kernel fingerprints matched. The three changes were tested
separately and together.

- In `scheduler.h`, use a release store instead of a read-modify-write
  when `total_required_subtasks == 1`.
- In `scheduler_completion.cpp`, count consecutive completions of one
  slot within one scheduler poll. Keep the register barriers and deferred
  checks per completion. Publish the count with one acquire-release add
  before changing slots, handling deferred work or ending the poll.
- In `scheduler_context.h`, place `completed_tasks_` on a 64-byte line
  separate from the polled stop flag.

The cases were Qwen3-14B decode `GraphExecutionBatch16Seq3500` and
DeepSeek V4 Pro CSA `B4S2Seed0`. Each ran twice in opposite build orders
on one physical 950PR with STrace, no Swimlane and golden validation.
The batching-only CSA run had an extra attempt after a failed check.
Every passing 60-round job contributed invocations 11–60. Failed jobs
contributed no timings. Qwen3 passed both jobs for every original build.

## Results

Times are mean **device / host** milliseconds, measured by
`chip.run.runner_run.device_wall` and `chip.run`. The latter includes
the wait for device work. The last column counts complete CSA jobs.

| AICPU build | Qwen3 | DeepSeek CSA | CSA passed |
|---|---:|---:|---:|
| Unchanged | 34.5194 / 34.9652 | 1.2655 / 25.4118 | 1/2 |
| Single-subtask store | 34.5582 / 34.9877 | 1.2705 / 36.5833 | 2/2 |
| Consecutive completions | 34.5635 / 35.0097 | 1.2486 / 45.4751 | 1/3 |
| Separate cache line | 34.5418 / 34.9934 | 1.2703 / 25.3690 | 1/2 |
| All three | 34.5955 / 35.0657 | 1.2510 / 69.2177 | 1/2 |

Host binding varied even on the same binary. With the single-subtask
store, CSA `chip.run.bind` went from 22.26 to 42.38 ms between passes,
while device time changed by less than 0.0001 ms. Binding precedes
execution of that invocation in
`src/common/platform/onboard/host/c_api_shared.cpp`. The host averages
do not isolate an effect of the AICPU scheduler.

A follow-up limited batching to situations where the next core owned
by the scheduler still had an uncounted block of the same slot. This
kept the potentially final update before the tracker transition. The
CSA order was unchanged, all three, lookahead, then the reverse.

| AICPU build | Follow-up CSA device / host ms | Passed |
|---|---:|---:|
| Unchanged | 1.2746 / 56.6378 | 1/2 |
| All three | 1.2573 / 39.2035 | 2/2 |
| Lookahead only | 1.2452 / 54.6826 | 1/2 |

Lookahead alone measured 34.6063 / 35.0559 ms on Qwen3.

Lookahead was 2.30% faster on device in this comparison, based on just
one passing job for each build. Four additional CSA jobs checked that
result in the order unchanged, lookahead, lookahead, unchanged.

| AICPU build | Repeated CSA device / host ms | Passed |
|---|---:|---:|
| Unchanged | 1.2668 / 60.9823 | 2/2 |
| Lookahead only | — | 0/2 |

Neither lookahead repeat passed. The 2.30% result remains unconfirmed.
The 300-round CSA validation jobs were excluded from the timing tables.

- Unchanged failed on invocation 29.
- Consecutive completions failed on invocation 37.
- Lookahead only failed on invocation 66.

## Decision

Keep the original completion path. The single-subtask store adds a second
completion path, and batching requires tracking when to publish held updates.
Retain only the two alignment annotations in `scheduler_context.h`. They
separate the shared counter from the polled stop flag at the cost of padding
in the static executor. Isolation alone showed no measurable speedup.

Qwen3 showed no measurable improvement.
The timing runs with all three changes shifted its device mean by +0.22%.
For CSA, the first comparison showed a 1.15% lower mean for the combined
build on the jobs that passed. The follow-up measured a 1.35% reduction.
All three differences fall within the repository's 2% benchmark margin.
The failed CSA checks also preclude a speedup claim.

The unmodified and combined versions each produced exactly the same 512
values in one captured projection block, with 511 outside tolerance for
`inner_compress_state`. The failure can occur without the optimization.
On invocation 66, the longer lookahead run reproduced that same block
and the block from the longer batching-only run. The current evidence
cannot determine whether batching affects failure frequency.

## When to revisit

First get repeatable golden checks. For the CSA case, compare the KV
and score outputs of kernel 32 before the mixed 34/35 consumer scatters
the data. Repeat the comparison under stable host binding and look for
consistent savings above the 2% margin across passing runs. A reduction
in the number of atomic increments alone does not establish a latency win.

## References

- `src/a5/runtime/host_build_graph_aicpu/runtime/scheduler/`
- `examples/a5/host_build_graph/deepseek_v4_pro_csa/kernels/vendor/orchestration/attention_csa_test.cpp`
- [Ordering of graph releases and draining](2026-09-hbg-graph-release-vs-drain-reorder.md)
