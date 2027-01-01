# gather_ssm_states adaptive BLOCK_SIZE

- Upstream issue: https://github.com/vllm-project/vllm-ascend/issues/29705 (claimed)
- Upstream PR: https://github.com/vllm-project/vllm-ascend/pull/29706 (open, under-review)
- Kind: `perf` (L3 local Triton kernel tiling, arithmetic unchanged)

## Mechanism

`gather_ssm_states()` in `vllm_ascend/ops/triton/mamba/state_index.py` used fixed
`STATE_IO_BLOCK_SIZE = 1024`. For Qwen4Exp GDN state `[1015, 32, 128, 128]` bf16 with
`indices = [3]`, `row_size = 524288`, so `(512, 3) = 1536` CTAs each move only 2 KB
and CTA scheduling dominates (~0.55 GB/s effective bandwidth).
Use `block_size = min(32768, max(STATE_IO_BLOCK_SIZE, triton.next_power_of_2(row_size)))`
and derive `grid` from it. The kernel body, `num_warps = 8` and all offsets are unchanged,
so outputs are bitwise identical.

## Evidence (measured, base 2c928ac5)

| Metric | Before | After |
| --- | ---: | ---: |
| Isolated replay (`state [1015,32,128,128]`, indices=3, 50 iters, NPU sync) | 4298.1 us | 69.8 us (-98.4%, 61.6x; `torch.index` 66.8 us) |
| `_gather_ssm_states_kernel` device time (profiler) | 12.119 s / 2580 calls | 0.035 s / 2550 calls (-99.7%, 345x) |
| total device time | 38.899 s | 26.659 s (-31.47%) |
| kernel span | 94.082 s | 81.112 s (-13.79%) |
| `vllm bench serve` 100 prompts total time | 94 s | 81 s (-13.8%) |

Correctness gate: 9/9 consistent, cross-shape 10/10 ALL_EQUAL,
`test_mamba_state_index.py` 14 passed. Throughput/TPOT deltas in the full-window
bench are inside the A/A noise band (-0.31% / +0.38% / -0.01%); no end-to-end
throughput gain is claimed.

## Review fix (2027-01-01)

`row_size` in `_gather_ssm_states_kernel` changed from `tl.constexpr` to regular `int`
so Triton specializes only on `BLOCK_SIZE`. `state_index.py` is not in the warmup
registry. Replay unchanged: 4343.4 -> 71.0 us (61.2x), cross-shape 10/10 ALL_EQUAL,
pytest 14 passed.
