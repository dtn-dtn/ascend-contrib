### What this PR does / why we need it?

`gather_ssm_states()` in `vllm_ascend/ops/triton/mamba/state_index.py` launches `_gather_ssm_states_kernel` with a fixed `STATE_IO_BLOCK_SIZE = 1024` and `grid = (cdiv(row_size, 1024), indices.numel())`. For the Qwen4Exp / GDN state shape `state [1015, 32, 128, 128]` bf16 with `indices [3]`, `row_size = 524288`, so this launches `(512, 3) = 1536` CTAs where each CTA moves only 1024 elements (2 KB bf16). CTA scheduling and launch overhead dominate: effective bandwidth is ~0.55 GB/s versus ~1.2 TB/s HBM on Ascend 910B.

Replace the fixed 1024-wide tile with a row-size-adaptive block size `min(32768, max(STATE_IO_BLOCK_SIZE, triton.next_power_of_2(row_size)))` and derive `grid` from it. The kernel body, `num_warps = 8`, and `scatter_ssm_states_` are untouched; every load/store offset and arithmetic order is unchanged, so outputs are bitwise identical.

### Diff

`vllm_ascend/ops/triton/mamba/state_index.py`, 1 file +3/-2 on `2c928ac5`:

```python
block_size = min(32768, max(STATE_IO_BLOCK_SIZE, triton.next_power_of_2(row_size)))
grid = (triton.cdiv(row_size, block_size), indices.numel())
```
and pass `BLOCK_SIZE=block_size` to `_gather_ssm_states_kernel`.

### Before / after (measured)

| Metric | Before | After |
| --- | ---: | ---: |
| Isolated replay (`state [1015,32,128,128]`, indices=3, 50 iters, NPU sync) | 4298.1 us | 69.8 us (-98.4%, 61.6x; `torch.index` lower bound 66.8 us) |
| `_gather_ssm_states_kernel` device time (profiler) | 12.119 s / 2,580 calls (4697.4 us/call) | 0.035 s / 2,550 calls (13.6 us/call, -99.7%, 345x) |
| gap `fused_gdn_gating_kernel -> _gather_ssm_states_kernel` | 10.710 s / 2,580 | 1.092 s / 2,550 (-89.8%) |
| total device time | 38.899 s | 26.659 s (-31.47%) |
| kernel span | 94.082 s | 81.112 s (-13.79%) |
| `vllm bench serve` 100 prompts total time | 94 s | 81 s (-13.8%) |

Input shapes (`state [1015,32,128,128]`, indices 1/2/3) and the uniform call distribution across 0-80 s match on both sides, so the gain comes from CTA granularity rather than a change in scheduled shapes.

### Correctness and tests

- Output hash gate: **9/9 `4ef1b46d`** (baseline 4/4, PR-3 4/4, profiler run 1/1).
- Cross-shape bitwise test (`cross_shape_gather_test.py`): **10/10 `torch.equal=True`**, covering `row_size` 1 / 999 / 4096 / 32768 / 65536 / 524288, `stride0` padding 0/3/8/16/3, bf16/fp16/fp32, int32/int64 indices, and `has_initial_state=False`.
- `tests/e2e/pull_request/ops/singlecard_ops/triton/test_mamba_state_index.py`: **14 passed** on the patched base (`2c928ac5`), same **14 passed** on the untouched base.
- Note: current `main` HEAD has moved/removed that test file (no `state_index` test under `tests/ut` or `tests/e2e`), hence the self-contained 10/10 cross-shape bitwise test above is included as additional evidence.

### End-to-end scope and honest disclosure

- Per-token full-batch window `(last request first token, first request completion]` with self-written SSE client, 4 rounds (R2-R4 mean, R1 cold start excluded): c8 `-0.31%`, c32 `+0.38%`, c1 `-0.01%`, **all inside the 3x A/A noise band** (thresholds 20.4% / 17.6% / 2.5%). No full-batch steady-state decode throughput gain is claimed.
- The profiler/bench improvement is in prefill/chunk and whole-round drain; the full-batch window only covers a short steady decode segment where device time is no longer the bottleneck and host dispatch gap dominates (54.457 s, 67.1% of PR-3 span). The single-run -13.8% bench total time does not clear the older 3x A/A threshold on aggregate throughput (old A/A range 14.7%), so it is reported as a measured direction, not a strict significance claim.
- host gap share rose from 58.66% to 67.14% as a natural consequence of lower device time; absolute host gap decreased -1.32%, so no new host bottleneck was introduced.
- TTFT median was 2777-2794 ms on PR-3 vs 4526-8673 ms on baseline across 4 rounds (same direction; baseline range 47.8% too wide for a hard claim, noted as supporting observation only).

### Validation base, scope, and CI note

- Measured on `vllm-ascend@2c928ac5` / `vllm@61a780da`, `torch 2.13.0+cpu` / `torch_npu 2.13.0.post1+dev20261216` / `triton_ascend 3.6.0.post4` / CANN 9.3.0.P257, Qwen4-35B-A3B-w4a8, `FULL_DECODE_ONLY + --max-num-batched-tokens 4096 + static kernel only + super_kernel_off + MTP-3 + engram_cpu_offload`. Confirmed on current `main` HEAD that `state_index.py` still uses fixed `STATE_IO_BLOCK_SIZE = 1024` and the same `gather_ssm_states` signature, so this +3/-2 diff applies cleanly with no upstream collision.
- Scope: `row_size` up to 32768 elements per CTA with `num_warps=8`; larger `BLOCK_SIZE` may increase register/shared-memory pressure. Other `cudagraph_mode`, quantization, and MTP configurations are untested. `_scatter_ssm_states_kernel` uses the same fixed `STATE_IO_BLOCK_SIZE = 1024` but is intentionally left out of this PR and tracked separately.
