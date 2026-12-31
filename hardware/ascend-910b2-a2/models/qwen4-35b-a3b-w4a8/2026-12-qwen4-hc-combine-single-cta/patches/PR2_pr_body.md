### What this PR does / why we need it?

Fixes #29586

`_hc_combine_final_kernel` uses a fixed `_HC_COMBINE_FINAL_BLOCK_SIZE = 1024` and launches grid `(rows, hc_count, cdiv(group_dim, 1024))`. For Qwen4Exp (`group_dim = 2560`, `hc_count = 4`), this launches 3 tiles per stream: 3x CTA launches and repeated `injection` loads. Since `group_dim` is known at compile time, replace it with a single masked CTA (`BLOCK_SIZE = triton.next_power_of_2(group_dim) = 4096`, grid `(rows, hc_count, 1)`), keeping `mask = inner_offsets < GROUP_DIM` and all arithmetic / rounding order unchanged.

### Diff

`vllm_ascend/ops/triton/qwen4_exp/hc.py`, 1 file +4/-6 on current `main` (the adaptation threads the newly added `block_rows` argument through the same launch). The equivalent change on the validation base `f76408ca` was also +4/-6.

### Before / after (measured)

| Metric | Before | After |
| --- | ---: | ---: |
| Isolated replay (`C=4, H=2560, rows=128`) | 90.55 us | 81.46 us (-10.0%, `torch.equal=True`) |
| `_hc_combine_final_kernel` device time (profiler) | 1.461 s / 21,152 calls | 1.013 s / 21,062 calls (-30.7%) |
| span | 71.976 s | 69.396 s (-3.58%) |
| total host gap | 41.502 s | 39.345 s (-5.20%) |

A flattened 4-stream variant was rejected in P0 (~174 us, div/mod overhead).

### Correctness and tests

- Output hash gate: **32/32 `daf0f1e2`** (20/20 P1+P5, 4/4 ABBA, 8/8 2x2x2 ABBA generalization). An additional PR-1 + PR-2 combined cold-start run passed **20/20 `daf0f1e2`** with both kernel targets independently reproduced (PR-1 files are not part of this PR).
- `test_qwen4_exp_hc_fused.py`: **18 passed** on the validation base.
- End-to-end ABBA across three workloads (`random 2048/128 c32`, `c8l1024`, `c32l2048`): all throughput and TPOT deltas stayed inside the A/A noise band (`T=7.588%` throughput, `T=6.994%` median TPOT, `T=2.847%` p99 TTFT). **No end-to-end throughput improvement is claimed; no cross-workload regression observed.**

### Negative / unconfirmed deltas (disclosed)

- `B_2` p99 TPOT vs `A_2`: `+10.560%` (above short-window band `T=5.197%`, within long-window band `T=19.105%`), recorded as an unconfirmed slight negative drift.
- `c8l1024` MTP acceptance mean: `-1.776%` relative (absolute 41.160% -> 40.430%, -0.73 pp; relative band `T=1.297%`, in-cell A/A `-0.838%`, B/B `-0.986%`). Arithmetic is bitwise identical; judged as scheduling / sampling jitter.

### Validation base, scope, and CI note

- Measurements above were taken on base `f76408ca` with `FULL_DECODE_ONLY + --max-num-batched-tokens 4096 + static kernel only + MTP-3`, Qwen4-35B-A3B-w4a8, torch 2.10 / CANN 9.3.0.
- Current `main` (`616e6124`) requires torch 2.13 / torch_npu 2.13.post1, which is unavailable in the validation environment. The adaptation to `main` only threads the newly added `block_rows` argument through the same launch (`py_compile` OK); verification on the newer toolchain is requested from CI / maintainers.
- Not applicable when `group_dim > 4096` or when a single CTA exceeds register / shared-memory limits; other `cudagraph_mode`, quantization, and MTP configurations are untested.
- Relation to #27951: orthogonal mechanism (that PR fuses the MoE tail add into HC combine; this PR removes redundant CTA tiling inside `_hc_combine_final_kernel`).
