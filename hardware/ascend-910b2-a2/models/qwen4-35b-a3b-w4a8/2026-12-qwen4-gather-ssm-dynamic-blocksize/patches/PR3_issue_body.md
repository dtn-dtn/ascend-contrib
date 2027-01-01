### What this issue describes

`gather_ssm_states()` in `vllm_ascend/ops/triton/mamba/state_index.py` launches `_gather_ssm_states_kernel` with a fixed `STATE_IO_BLOCK_SIZE = 1024` and `grid = (cdiv(row_size, 1024), indices.numel())`. For the Qwen4Exp / GDN state shape `state [1015, 32, 128, 128]` bf16 with `indices [3]`, `row_size = 524288`, i.e. `(512, 3) = 1536` CTAs each moving only 1024 elements (2 KB bf16), so CTA scheduling and launch overhead dominate (~0.55 GB/s effective bandwidth vs ~1.2 TB/s HBM on Ascend 910B).

### Measured evidence

Environment: Ascend 910B, Qwen4-35B-A3B-w4a8, `vllm-ascend@2c928ac5` / `vllm@61a780da`, `torch 2.13.0+cpu` / `torch_npu 2.13.0.post1+dev20261216` / `triton_ascend 3.6.0.post4` / CANN 9.3.0.P257, `FULL_DECODE_ONLY + --max-num-batched-tokens 4096 + static kernel only + super_kernel_off + MTP-3 + engram_cpu_offload`.

- Profiler (`vllm bench serve --profile`, 100 prompts, random 2048/128): `_gather_ssm_states_kernel` 12.119 s / 2,580 calls (4697.4 us/call), the top device hotspot at 31.2% of total device time; associated gap `fused_gdn_gating_kernel -> _gather_ssm_states_kernel` 10.710 s / 2,580 calls (top gap).
- Isolated replay on the real shape (50 iters, NPU sync): `BLOCK_SIZE=1024` 4298.1 us -> `BLOCK_SIZE=8192` 411.7 us -> `BLOCK_SIZE=32768` 69.8 us (61.6x), `torch.index` lower bound 66.8 us, `torch.equal=True` for all variants.
- Cross-shape bitwise test: 10/10 `torch.equal=True` across row_size 1..524288, stride padding, dtypes, index dtypes, and `has_initial_state=False`.

### Proposed fix

`block_size = min(32768, max(STATE_IO_BLOCK_SIZE, triton.next_power_of_2(row_size)))`; derive `grid = (triton.cdiv(row_size, block_size), indices.numel())` and pass `BLOCK_SIZE=block_size`. Kernel body, `num_warps=8`, and `scatter_ssm_states_` stay unchanged (+3/-2).

### Scope and expectations

- Applies when a single CTA of up to 32768 elements fits registers / shared memory with `num_warps=8`.
- Local kernel optimization: profiler device time -99.7%, total device time -31.47%, span -13.79%, bench total time 94 -> 81 s; per-token full-batch window throughput deltas (c8 -0.31%, c32 +0.38%, c1 -0.01%) stay inside the 3x A/A noise band, so no steady-state decode throughput gain is claimed.

I would like to claim this issue and submit a PR for it.
