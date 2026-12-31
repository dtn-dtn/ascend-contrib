### What this issue describes

`_hc_combine_final_kernel` in `vllm_ascend/ops/triton/qwen4_exp/hc.py` uses a fixed `_HC_COMBINE_FINAL_BLOCK_SIZE = 1024` and launches grid `(rows, hc_count, cdiv(group_dim, 1024))`. For Qwen4Exp (`group_dim = 2560`, `hc_count = 4`), this launches 3 tiles per stream, i.e. 3x CTA launches and repeated `injection` loads, even though `group_dim` is known at compile time.

### Measured evidence

Environment: Ascend 910B, Qwen4-35B-A3B-w4a8, `FULL_DECODE_ONLY + --max-num-batched-tokens 4096 + static kernel only + MTP-3`, `random 2048/128`, 100 prompts, `c32`.

- Profiler: `_hc_combine_final_kernel` 1.461 s device time / 21,152 calls (4.79% of span).
- Isolated replay (`C=4, H=2560, rows=128`): 90.55 us -> 81.46 us (-10.0%) with a single masked CTA (`BLOCK_SIZE = triton.next_power_of_2(group_dim) = 4096`, grid `(rows, hc_count, 1)`), bitwise identical (`torch.equal=True`). A flattened 4-stream variant was rejected (~174 us due to div/mod overhead).

### Proposed fix

Replace fixed 1024-wide tiling with `BLOCK_SIZE = triton.next_power_of_2(group_dim)` and grid `(rows, hc_count, 1)`, keeping `mask = inner_offsets < GROUP_DIM` and all arithmetic unchanged.

### Scope and expectations

- Applies only when `group_dim <= 4096` and a single CTA fits registers / shared memory.
- This is a local kernel optimization. No end-to-end throughput improvement is claimed: in end-to-end ABBA across three workloads all throughput and TPOT deltas stayed within the A/A noise band, with no cross-workload regression.

I would like to claim this issue and submit a PR for it.
