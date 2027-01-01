Claiming this issue. I have prepared an independent minimal fix (`state_index.py`, +3/-2, arithmetic unchanged) and will open a PR referencing this issue.

Provenance / claim timestamp: fork branch `perf/qwen4-gather-ssm-dynamic-blocksize` on `dtn-dtn/vllm-ascend`, DCO-signed commit, with local evidence archived under `experiments/2026-12-31_pr3_gather_ssm_states/`.

Validation summary: correctness gate 9/9 `4ef1b46d`, `test_mamba_state_index.py` 14 passed (on validation base `2c928ac5`, same as untouched base), cross-shape bitwise test 10/10 `torch.equal=True`, isolated replay 4298.1 -> 69.8 us (61.6x), profiler kernel device time 12.119 -> 0.035 s (-99.7%, 345x), total device time -31.47%, span -13.79%, `vllm bench serve` 100 prompts 94 -> 81 s. Per-token full-batch window deltas (c8 -0.31%, c32 +0.38%, c1 -0.01%) are inside the 3x A/A noise band; no steady-state decode throughput gain is claimed.

Note on base: measured on `vllm-ascend@2c928ac5` / `vllm@61a780da` with torch 2.13 / CANN 9.3.0.P257. Current `main` HEAD confirmed to still use fixed `STATE_IO_BLOCK_SIZE = 1024` with the same `gather_ssm_states` signature, so no collision and the +3/-2 diff applies cleanly.

Relation to other work: `_scatter_ssm_states_kernel` uses the same fixed `STATE_IO_BLOCK_SIZE = 1024` but is intentionally excluded here and tracked separately.
