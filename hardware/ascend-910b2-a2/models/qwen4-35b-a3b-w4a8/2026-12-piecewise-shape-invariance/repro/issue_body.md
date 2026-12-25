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
vllm-ascend: f76408ca5744871adfe43a15a31a458d973b45fd (repro / full-model gate)
             + 5459753164da28381050e257047609559cbe046f (latest main, patch apply + UT)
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
1558; correctness gate 19/20 instead of 20/20). This silent drift is consistent
with the user-visible symptoms reported in #27839 (NaN / MTP-QSA crashes on the
default piecewise path) and is a plausible contributor, but we have not isolated
the exact NaN path from this padding alone.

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
boundaries are **not** the cause; the observed divergence is driven by the
M-dependent numerical path of the Ascend BF16 GEMM (shape non-invariance).
MoE grouped-GEMM amplification is observed at full-model level but has not been
isolated at kernel level.

### Parameter scan (52 cases, 0 errors)

A 52-case sweep on the same 910B2 device (`cases.jsonl` / `REPORT.md` attached)
shows this is **not sporadic 1-ulp noise but a structured M-dependent numerical
behaviour of the Ascend BF16 GEMM path**; the internal CANN kernel/tiling
mechanism remains to be confirmed by the CANN side. `unquantized_gemm` is only
the entry point where we first observed it:

| Axis | Measured boundary |
|---|---|
| K | `K=1024/2048`: all 6 cases `ndiff=0`; `K=4096/8192`: consistently non-invariant |
| M | `M<=8`: 0; `15/16 -> 64`: 4 elements; `31/32/33 -> 64`: 13-14; `60..63 -> 64`: 28-31; `192 -> 196`: 87; `256 -> 260`: 128 |
| Pad alignment | `61->65`, `62->66`, `63->67` (non-4-aligned pad): 0; `96->128`: 0 but `100->128`: 48 -> depends on internal tiling branch, not padding row count |
| Dtype | bf16 / fp16 x 3 seeds: all 6 trigger; fp16 worse (205-220 elements / 59-60 rows, max abs diff 0.125) |
| Entry points | `unquantized_gemm`, `F.linear`, `torch.matmul` give **identical** statistics (28/122880, 22 rows, max abs diff 0.5) |
| Determinism | 2 repeats per shape: `ndiff=0`; each branch is individually deterministic |
| CPU fp32 reference | `small_vs_cpu_ref` and `padded_vs_cpu_ref` both max 0.60611 / mean 0.07178 -> reduction/tiling order difference, neither branch is simply "more accurate" |
| Chunking workaround | splitting M=60 into 32+28 matches direct M=60 bit-for-bit (`chunk_vs_small=0`) but still differs from the M=64 prefix by 28 elements -> chunking does not fix it |

Conclusion: the evidence points to an **Ascend BF16 GEMM shape-dependent
computation path** (likely K-tiling / reduction order, pending CANN-side
confirmation), not the Python wrapper in `vllm_ascend/ops/linear.py` — all three
entry points give identical statistics. Switching GEMM entry points or splitting
only one side of the comparison does not eliminate the divergence.

### Related issues / PRs

- #27839: default `FULL_AND_PIECEWISE` NaN / MTP-QSA crashes; config-layer
  workaround (`FULL_DECODE_ONLY`) drafted separately.
- #26956: batch invariance across QSA prefill / GBSA / HC (opt-in
  `VLLM_BATCH_INVARIANT=1`) — same family of shape/batch non-invariance, but
  does not cover Ascend `unquantized_gemm` M-padding in the default path.
- #26331 (GDN state slots) and #27038 (PLE/QSA piecewise replay boundaries):
  ruled out by the bit-identical GDN core and same-shape graph/eager results.
- #28388 (draft PR by `vogtsw`): proposes a narrower config-layer default for
  A2 BF16 TP2 QSA with LoRA/MTP; it explicitly defers the underlying kernel
  issue, which the scan above addresses.

### Verified positive fix (framework side)

Changing entry points or splitting only one side of the comparison does not
help, but **splitting BOTH M sides into fixed 32-row chunks with the tail
zero-padded to 32** does: every sub-GEMM executes exact shape `(32, K, N)`, so
CANN selects a single reduction order for all prefill shapes.

- Operator scan (52 cases): **0/52 non-invariant, 52/52 bit-identical to direct
  eager GEMM** (vs 28/52 non-invariant before).
- End-to-end 20-prompt gate on Ascend 910B2 with the patch applied: patched
  `FULL_AND_PIECEWISE` and patched `enforce-eager` produce the identical
  `aggregate_sha256=c5369cd9b273991da7a78ea6997c769c6a30b848911adef39201d745a53e9b22`
  (20/20 bit-identical; the g12 divergence disappears).
- Disclosed trade-offs: 4/20 prompts shift relative to the historical unpatched
  eager baseline (`daf0f1e2...`, same CPU fp32 reference error), and isolated
  prefill GEMM cost rises ~3.0x at M=60 / ~4.7x at M=128 (M<=8 decode bypasses
  unchanged). End-to-end ABBA performance is not yet measured.
- Patch, unit tests (18/18 NPU passed) and full evidence are in the public
  archive below: `patches/0001-ascend-shape-invariant-unquantized-gemm.patch`,
  `patches/test_linear_shape_invariance.py`, `evidence/fix_proto/REPORT.md`,
  `evidence/fix_proto/chunk32_summary.json`, `evidence/fix_proto/gate_comparison.json`.

### Suggested direction

Short term, the fixed-32-row chunking in `vllm_ascend/ops/linear.py` restores
eager/piecewise consistency without disabling graphs; the separate config-layer
fix (`FULL_DECODE_ONLY` default) remains the zero-cost option that preserves the
historical numerical baseline. Longer term, a CANN BLAS-side fix making BF16
GEMM reduction order independent of M would avoid both the prefill chunking
overhead and the numerical baseline shift. MoE grouped GEMM was not isolated at
kernel level and should be checked by the maintainer/CANN side.

Full probe evidence, run metadata, response JSONs, kernel scan and positive-fix
records are archived at the first-release snapshot (DCO signed):
https://github.com/dtn-dtn/ascend-contrib/tree/acb202ef9b30ff55d62c6d775fb123a9792cecb8/contributions/2026-12-qwen4-ascend910b2-piecewise-shape-invariance
(current layout: `hardware/ascend-910b2-a2/models/qwen4-35b-a3b-w4a8/2026-12-piecewise-shape-invariance`).
I can provide the raw logs and collaborate on either the framework-side patch
above or a CANN BLAS-side report, depending on the target layer the maintainers
prefer.
```

---

## 状态与发送前检查

- [x] 云端 910B 已跑 `repro_unquantized_gemm_m60_m64.py`（`torch.ops.vllm.unquantized_gemm`），NPU/CPU 结果 JSON 已落在本目录（`result_npu.json` / `result_cpu.json`）。
- [x] 公开前已收紧因果表述：不宣称 CANN 内部 tiling 已确认、不宣称 MoE grouped GEMM 已内核级隔离、不把有限 BF16 漂移等同于 #27839 的 NaN/地址错误唯一根因。
- [ ] 上传以下附件（路径相对首发快照贡献目录）：
  - `repro/repro_unquantized_gemm_m60_m64.py`、`repro/result_npu.json`、`repro/result_cpu.json`
  - `evidence/evidence_pass8.txt`
  - `evidence/kernel_scan/REPORT.md`、`evidence/kernel_scan/cases.jsonl`、`evidence/kernel_scan/summary.json`
  - `evidence/fix_proto/REPORT.md`、`evidence/fix_proto/chunk32_summary.json`、`evidence/fix_proto/gate_comparison.json`
- [ ] 正文里的哈希/版本与 `../evidence/run_meta/*.meta` 一致。
- [ ] 用本人 GitHub 账号发 issue，保留 URL 与时间戳；把 issue 号回填到 `UPSTREAM_POSTING_CHECKLIST.md` 与 `meta.yaml` 的 `upstream.issues`。
- [ ] 首发证据见 https://github.com/dtn-dtn/ascend-contrib/tree/acb202ef9b30ff55d62c6d775fb123a9792cecb8。
