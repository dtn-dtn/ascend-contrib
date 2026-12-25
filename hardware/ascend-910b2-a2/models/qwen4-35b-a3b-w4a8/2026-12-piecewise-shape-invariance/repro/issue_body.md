# 线 B：算子根因 issue 正文（草稿）

> 目标仓库：`vllm-project/vllm-ascend`（与 #27839 同仓）。
> 首发证据已公开：`https://github.com/dtn-dtn/ascend-contrib/tree/acb202ef9b30ff55d62c6d775fb123a9792cecb8/contributions/2026-12-qwen4-ascend910b2-piecewise-shape-invariance`（commit `acb202ef9b30ff55d62c6d775fb123a9792cecb8`，UTC 2026-12-25T02:40:10Z，DCO 签署）。
> 发送前按 `UPSTREAM_POSTING_CHECKLIST.md` 把附件上传即可。

---

**标题**：`[Bug]: Ascend unquantized_gemm is not shape-invariant when M is padded from 60 to 64 (Qwen4Exp piecewise prefill)`

```markdown
### Your current environment

Hardware: Ascend 910B2 (A2), 1 card
vllm: 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca
vllm-ascend: f76408ca5744871adfe43a15a31a458d973b45fd
torch_npu: 2.10.0.post7 / CANN 9.3.0.P257
Model: Qwen4-35B-A3B-w4a8 (40 layers: 30 GDN + 10 QSA, hidden_size=2048, hc_count=4)
Serve: --max-model-len 8192 --max-num-seqs 32 --gpu-memory-utilization 0.85
       --enable-prefix-caching --engram-config '{"cpu_offload":true}'
       --speculative-config '{"method":"mtp","num_speculative_tokens":3}'

### Describe the bug

`FULL_AND_PIECEWISE` pads prefill batches to a capture size (60 -> 64 tokens).
On Ascend, `torch.ops.vllm.unquantized_gemm` (registered in
`vllm_ascend/ops/linear.py` with `op_func = torch.nn.functional.linear`,
`dispatch_key="PrivateUse1"`) is **not shape-invariant under this padding**:
for the exact same first 60 rows of input and the exact same weight, changing M
from 60 to 64 changes the output of the first 60 rows.

This produces a silent numerical drift that propagates through the 40 layers and
flips sampled tokens in the decoding phase (g12 prompt: step-11 token 328 ->
1558; correctness gate 19/20 instead of 20/20). It also underlies the user-visible
symptoms reported in #27839 (NaN / QSA crashes on the default piecewise path).

### Minimal repro

Script: `repro_unquantized_gemm_m60_m64.py` (attached / at `https://github.com/dtn-dtn/ascend-contrib/tree/acb202ef9b30ff55d62c6d775fb123a9792cecb8/contributions/2026-12-qwen4-ascend910b2-piecewise-shape-invariance/repro/`).

```
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python3 repro_unquantized_gemm_m60_m64.py --device npu:0 --out result.json
```

It isolates layer0 `linear_attn.out_proj`: `x[M, 4096]` bf16,
`W[2048, 4096]` bf16, `x60 = x64[:60].contiguous()`, so the first 60 rows are
bit-identical. It compares `unquantized_gemm(x60, W)` against
`unquantized_gemm(x64, W)[:60]`, plus `F.linear` and `torch.matmul` references,
and checks determinism across repeats. Result JSON attached: `result_npu.json`
and `result_cpu.json`.

Expected: `ndiff = 0` for rows 0..59 (causal prefix must not depend on padding).
Actual on Ascend 910B2 (`torch.ops.vllm.unquantized_gemm`, seed 42, 3 repeats):
**`ndiff = 28 / 122880` across 22 rows, `max_abs_diff = 0.5`, `mean_abs_diff = 1.22e-5`**
-> `SHAPE_NON_INVARIANT`. Each shape is individually deterministic
(`ndiff=0` across 3 repeats), and all three GEMM entry points
(`unquantized_gemm`, `F.linear`, `torch.matmul`) show the same 28-element diff.
The 28/122880, 22-row statistics match the full-model layer0 `out_proj`
divergence. On CPU with the same script: `ndiff = 0` -> `SHAPE_INVARIANT`,
confirming this is Ascend-kernel-specific.

### Full-model evidence (already measured)

| Comparison | Result |
|---|---|
| `FULL_AND_PIECEWISE` (real 64-token prompt) vs `eager` (same 64 tokens), all 64 rows, 12 exposed piece boundaries | **ndiff=0** (>4M elements); 16 generated tokens identical |
| `FULL_AND_PIECEWISE` (60 -> pad64) vs `eager` (same 64 tokens), rows 0..59 | **ndiff=0** at every boundary; pad rows differ but do not affect rows 0..59 |
| `FULL_AND_PIECEWISE` (60 -> pad64) vs `eager` (60 tokens) | first non-zero boundary: `ndiff=10278/491520`, max abs diff 0.001953, rows `[13,16,35,41,44,46,49,54]` |
| Pure `eager`: 64-token vs 60-token (same prefix, 4 newline tokens appended) | **identical statistics** to the row above (same ndiff, max diff, affected rows) -> no graph/compile involved |
| Layer0 `linear_attn` inside eager60 vs eager64 | `in_proj_qkvz`, `in_proj_ba`, GDN core, gated norm: bit-identical; **`out_proj` (`unquantized_gemm`, W[2048,4096]): 28/122880 elements, 22 rows, max abs diff 0.0078125** = first real divergence |
| Propagation | MoE `mlp_out` 4860/122880 -> L01 `attn_out` 45% -> L02 70% -> L39 98.4% (max abs diff 14.375) |

Conclusion: graph capture / npugraph_ex / ACL graph replay and PLE/QSA splitting
boundaries are **not** the cause; the sole trigger is the GEMM/MoE numerical
dependence on the token dimension M (shape non-invariance).

### Related issues / PRs

- #27839: default `FULL_AND_PIECEWISE` NaN / MTP-QSA crashes; config-layer
  workaround (`FULL_DECODE_ONLY`) drafted separately.
- #26956: batch invariance across QSA prefill / GBSA / HC (opt-in
  `VLLM_BATCH_INVARIANT=1`) — same family of shape/batch non-invariance, but
  does not cover Ascend `unquantized_gemm` M-padding in the default path.
- #26331 (GDN state slots) and #27038 (PLE/QSA piecewise replay boundaries):
  ruled out by the bit-identical GDN core and same-shape graph/eager results.

### Suggested direction

Make the Ascend BF16 GEMM / MoE grouped GEMM numerically invariant to M
(fixed tiling and accumulation order for rows < M, or shape-independent
padding handling), so that valid rows of a padded prefill batch produce
bit-identical results to an unpadded run. Until then, `FULL_DECODE_ONLY`
avoids padded piecewise prefill entirely.

Full probe evidence, run metadata and response JSONs are archived at
https://github.com/dtn-dtn/ascend-contrib/tree/acb202ef9b30ff55d62c6d775fb123a9792cecb8/contributions/2026-12-qwen4-ascend910b2-piecewise-shape-invariance. I can provide the raw logs and submit a PR for the kernel-level fix
if the maintainers agree on the target layer (ops/linear.py vs CANN BLAS configuration).
```

---

## 状态与发送前检查

- [x] 云端 910B 已跑 `repro_unquantized_gemm_m60_m64.py`（`torch.ops.vllm.unquantized_gemm`），NPU/CPU 结果 JSON 已落在本目录（`result_npu.json` / `result_cpu.json`）。
- [ ] 上传本目录 `repro_unquantized_gemm_m60_m64.py`、`result_npu.json`、`result_cpu.json`
  与 `../evidence/evidence_pass8.txt` 作为附件。
- [ ] 正文里的哈希/版本与 `../evidence/run_meta/*.meta` 一致。
- [ ] 用本人 GitHub 账号发 issue，保留 URL 与时间戳；首发证据见 https://github.com/dtn-dtn/ascend-contrib/tree/acb202ef9b30ff55d62c6d775fb123a9792cecb8。
