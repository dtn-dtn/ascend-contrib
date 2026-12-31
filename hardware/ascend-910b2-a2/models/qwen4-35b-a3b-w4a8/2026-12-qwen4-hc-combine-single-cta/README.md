# Qwen4Exp HC combine final: single masked CTA

- Upstream issue: https://github.com/vllm-project/vllm-ascend/issues/29586 (claimed)
- Upstream PR: https://github.com/vllm-project/vllm-ascend/pull/29587 (open, under-review)
- Kind: `perf` (L3 local Triton kernel optimization, arithmetic unchanged)

## Mechanism

`_hc_combine_final_kernel` uses fixed `_HC_COMBINE_FINAL_BLOCK_SIZE = 1024` with grid `(rows, hc_count, cdiv(group_dim, 1024))`. For Qwen4Exp `group_dim = 2560`, `hc_count = 4`, that is 3 CTA tiles per stream and repeated `injection` loads. Replace with `BLOCK_SIZE = triton.next_power_of_2(group_dim) = 4096` and grid `(rows, hc_count, 1)`, keeping the existing `mask = inner_offsets < GROUP_DIM`.

## Evidence (measured, base f76408ca)

| Metric | Before | After |
| --- | ---: | ---: |
| Isolated replay (C=4, H=2560, rows=128) | 90.55 us | 81.46 us (-10.0%, `torch.equal=True`) |
| Kernel device time (profiler) | 1.461 s / 21,152 calls | 1.013 s / 21,062 calls (-30.7%) |
| span | 71.976 s | 69.396 s (-3.58%) |
| total host gap | 41.502 s | 39.345 s (-5.20%) |

Correctness gate: 32/32 `daf0f1e2` plus 20/20 in PR-1 + PR-2 combined cold-start. `test_qwen4_exp_hc_fused.py`: 18 passed. End-to-end ABBA across three workloads: all deltas inside A/A noise band; no cross-workload regression; **no end-to-end throughput improvement claimed**.

## Scope and validation-base note

- Applies only when `group_dim <= 4096` and one CTA fits registers/shared memory; configuration fingerprint `FULL_DECODE_ONLY + MBT4k + static kernel only + MTP-3`.
- Measurements were taken on base `f76408ca` (torch 2.10 / CANN 9.3.0). The PR is adapted to current `main` (`616e6124`, which added `block_rows`), and CI/maintainer verification on torch 2.13 is requested.
- Orthogonal to #27951 (MoE tail add fusion).
