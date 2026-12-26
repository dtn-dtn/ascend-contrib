# 线 B：算子根因 issue 正文（草稿）

> 2026-12-26 更新：根因补入算子侧实测（msprof kernel 二进制切换 + K 阈值 + fp32 对照，
> `../evidence/cann_mechanism/`）；可提 PR 的正面修复改为窄化版本 V1（仅 `K>=4096 and
> 8<M<=64`，23 NPU UT passed、gate 保持 `daf0f1e2`）；全量 chunk32 已实测吞吐
> −62%~−72% 判负，仅留作对照。
>
> 目标仓库：`vllm-project/vllm-ascend`（与 #27839 同仓）。
> 首发证据已公开：`https://github.com/dtn-dtn/ascend-contrib/tree/acb202ef9b30ff55d62c6d775fb123a9792cecb8/contributions/2026-12-qwen4-ascend910b2-piecewise-shape-invariance`（commit `acb202ef9b30ff55d62c6d775fb123a9792cecb8`，UTC 2026-12-25T02:40:10Z，DCO 签署）。
> 发布版正文链接指向当前贡献树 commit `6c61dad6053dfc6c91fdccca7e612b6ee93c3c1b`：
> https://github.com/dtn-dtn/ascend-contrib/tree/6c61dad6053dfc6c91fdccca7e612b6ee93c3c1b/hardware/ascend-910b2-a2/models/qwen4-35b-a3b-w4a8/2026-12-piecewise-shape-invariance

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

Script and result JSONs: [https://github.com/dtn-dtn/ascend-contrib/tree/6c61dad6053dfc6c91fdccca7e612b6ee93c3c1b/hardware/ascend-910b2-a2/models/qwen4-35b-a3b-w4a8/2026-12-piecewise-shape-invariance/repro/](https://github.com/dtn-dtn/ascend-contrib/tree/6c61dad6053dfc6c91fdccca7e612b6ee93c3c1b/hardware/ascend-910b2-a2/models/qwen4-35b-a3b-w4a8/2026-12-piecewise-shape-invariance/repro) (`repro_unquantized_gemm_m60_m64.py`, `result_npu.json`, `result_cpu.json`).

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
behaviour of the Ascend BF16 GEMM path**; we subsequently localised the
mechanism with msprof (see "Root-cause localisation" below). `unquantized_gemm`
is only the entry point where we first observed it:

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

### Root-cause localisation (operator-level, measured on 910B2)

`msprof --task-time=l0 --aicore-shape=on` on the isolated M=60 vs M=64 GEMM
shows `aclnnMatmul_MatMulCommon_MatMulV2` selects different AICore kernel
binaries at different M: M=60/61/62/63/65 -> `..._98513`, M=64/96/128/192/256
-> `..._99025`, M=16/32 -> `..._99011` (`Block Num=22` constant across M).
Cross-checking the 52 numeric cases against this kernel-binary map gives
sensitivity 27/28 = 96.4% and accuracy 75%: the 12 false positives are all
short K or M<=8, and one false negative (`127->131`) shares the binary but
still differs, so runtime tiling parameters inside the same kernel can also
vary with M.

K-length is a second necessary condition (dense K scan): K<=3072 all zero;
K=3584 first non-zero (39 elements); K=4096 -> 28; 6144 -> 18; 8192 -> 19.
Prefix accumulation: K<=256 zero, K=512 first 4 elements, growing to 29 at
K=3072. All-zero K blocks take a pruned path (all 64 single-64-K-segment
pulses are zero); with a 0.01 background each segment contributes 5-11
elements, so the difference accumulates along the K reduction chain rather
than in one special segment. The same shape differs for fp16 (205 elements,
60 rows, max 0.125) and fp32 (103279 elements, 60 rows, max 3.66e-4). All
repeats are individually deterministic and the CPU fp32 reference has zero
diff.

Boundary of this claim: CANN internal tiling field values (`baseK`, `stepKa`,
`splitK` merge tree) were not parsed from plog and the six kernel binary
suffixes were not disassembled; this localises the mechanism to "M-bucket
kernel-binary switch + long-K reduction order" without claiming the exact
tiling fields. Raw localisation data: `evidence/cann_mechanism/` in the
archive below.

### Related issues / PRs

- #27839: default `FULL_AND_PIECEWISE` NaN / MTP-QSA crashes; config-layer
  workaround (`FULL_DECODE_ONLY`) drafted separately.
- #26956: batch invariance across QSA prefill / GBSA / HC (opt-in
  `VLLM_BATCH_INVARIANT=1`) — same family of shape/batch non-invariance, but
  does not cover Ascend `unquantized_gemm` M-padding in the default path.
- #26331 (GDN state slots) and #27038 (PLE/QSA piecewise replay boundaries):
  ruled out by the bit-identical GDN core and same-shape graph/eager results.
- #28388 (PR by `vogtsw`, open, marked ready for review on 2026-12-26): proposes
  a narrower config-layer default for A2 BF16 TP2 QSA with LoRA/MTP; it
  explicitly defers the underlying kernel issue, which the localisation above
  addresses.

### Positive fix (framework side): narrow window proposed, full M rejected

Splitting both M sides into fixed 32-row chunks with the tail zero-padded to 32
makes every sub-GEMM execute exact shape `(32, K, N)`. Two scopes were tested:

**Full version (all M > 8) — NOT proposed as a default fix.** Operator scan:
0/52 non-invariant, 52/52 bit-identical to direct eager GEMM; 18/18 NPU unit
tests passed; end-to-end patched eager == patched `FULL_AND_PIECEWISE`
(`c5369cd9...`, 20/20, g12 divergence disappears). But the 2026-12-25 ABBA
matrix (2 concurrency x 2 lengths x 2 repeats, 16 rounds, same instance /
fingerprint, `FULL_AND_PIECEWISE`) measured patched throughput 224.87 -> 66.84
(c32_l1024, -70.3%), 125.37 -> 35.32 (c32_l2048, -71.8%), 169.29 -> 64.26
(c8_l1024, -62.0%), 105.95 -> 35.24 tok/s (c8_l2048, -66.7%), TPOT P50 3-4x
worse, and 4/20 prompts shifted from the historical eager baseline
(`daf0f1e2` -> `c5369cd9`; both branches have the same error against the CPU
fp32 reference, max 0.60611 / mean 0.07178). Full-M chunking is kept for
root-cause closure only: `patches/0001-ascend-shape-invariant-unquantized-gemm.patch`,
`patches/test_linear_shape_invariance.py`, `evidence/fix_proto/REPORT.md`.

**Narrow version V1 (proposed)** — chunk only when `K >= 4096 and 8 < M <= 64`
(`patches/0002-narrow-ascend-shape-invariant-gemm.patch`); decode (`M <= 8`),
short K and `M > 64` keep the original single-`F.linear` path unchanged.
- 23/23 NPU unit tests passed on Ascend 910B2 (`patches/test_linear_shape_invariance_narrow.py`,
  `pytest -q --noconftest -p no:cacheprovider`; run log in `evidence/v1_narrow/`).
- End-to-end 20-prompt gate: patched `FULL_AND_PIECEWISE` == patched eager ==
  historical eager `daf0f1e2864b2a689d480b63de1a9c95e3d9cd96484cdeb0c460fba00dc1f9ad`
  (20/20, zero baseline shift), reproduced across independent cold starts;
  unpatched piecewise stays `c605497c...` (19/20, only g12 differs).
- Same-instance 4x4 ABBA (4 cells x 2 concurrency(32/8) x 2 length(1024/2048),
  4 rounds orig vs 4 rounds V1, `FULL_AND_PIECEWISE`): throughput delta
  -0.61%..+1.11%, TPOT P50 delta -0.97%..+2.12%, all within pre-registered
  tolerance T (2.51% / 2.34%); measured A/A envelope 1.55% / 1.66%. No
  throughput claim and no proven regression; the C8/L2048 TPOT +2.12% is
  registered as an unconfirmed slight negative. An earlier cross-instance
  merge showed a -2%..-3% throughput offset, not reproduced in the same-instance
  ABBA and attributed to environment differences.
- Coverage boundary: shapes `M > 64` from the same scan remain non-invariant
  (`64->68`, `96->100`, `100->128`, `127->128`, `192->196`, `256->260`) and are
  deliberately out of scope for this narrow workaround.
- Evidence: `patches/PR_description_line_b_narrow_fix.md`,
  `evidence/v1_narrow/`.

### Suggested direction

Short term, the narrow 32-row chunking (`K>=4096 and 8<M<=64`) in
`vllm_ascend/ops/linear.py` restores eager/piecewise consistency for the
observed piecewise capture-bucket divergence without baseline shift or
measurable throughput cost; the separate config-layer fix (`FULL_DECODE_ONLY`
default) remains the option that avoids padded piecewise prefill entirely and
preserves the historical numerical baseline. Longer term, a CANN
(MatMulV2/auto-tiling) fix making GEMM reduction order independent of M would
cover all shapes (including M>64) and avoid any framework-side chunking. MoE
grouped GEMM was not isolated at kernel level and should be checked by the
maintainer/CANN side.

Full probe evidence, run metadata, kernel scan, CANN kernel-binary localisation and
both candidate fixes are archived in the public contribution tree (DCO signed commits):
https://github.com/dtn-dtn/ascend-contrib/tree/6c61dad6053dfc6c91fdccca7e612b6ee93c3c1b/hardware/ascend-910b2-a2/models/qwen4-35b-a3b-w4a8/2026-12-piecewise-shape-invariance
(first-release snapshot of the initial repro: https://github.com/dtn-dtn/ascend-contrib/tree/acb202ef9b30ff55d62c6d775fb123a9792cecb8/contributions/2026-12-qwen4-ascend910b2-piecewise-shape-invariance ;
key files: `repro/`, `evidence/evidence_pass8.txt`, `evidence/kernel_scan/`,
`evidence/cann_mechanism/`, `evidence/fix_proto/`, `evidence/v1_narrow/`,
`patches/`).
I can provide the raw logs and collaborate on either the framework-side patch
above or a CANN BLAS-side report, depending on the target layer the maintainers
prefer.
```

---

## 状态与发送前检查

- [x] 云端 910B 已跑 `repro_unquantized_gemm_m60_m64.py`（`torch.ops.vllm.unquantized_gemm`），NPU/CPU 结果 JSON 已落在本目录（`result_npu.json` / `result_cpu.json`）。
- [x] 公开前已收紧因果表述：不宣称 CANN 内部 tiling 字段已从 plog 解析、不宣称 MoE grouped GEMM 已内核级隔离、不把有限 BF16 漂移等同于 #27839 的 NaN/地址错误唯一根因。
- [x] 2026-12-26 补充：算子侧机制本地化（`evidence/cann_mechanism/`）与窄化 V1 正面修复（23 UT passed、gate `daf0f1e2`、4v4 同实例性能带内，`evidence/v1_narrow/`）；全量 chunk32 已实测吞吐 −62%~−72% 判负并保留对照。
- [ ] 上传以下附件（路径相对首发快照贡献目录）：
  - `repro/repro_unquantized_gemm_m60_m64.py`、`repro/result_npu.json`、`repro/result_cpu.json`
  - `evidence/evidence_pass8.txt`
  - `evidence/kernel_scan/REPORT.md`、`evidence/kernel_scan/cases.jsonl`、`evidence/kernel_scan/summary.json`
  - `evidence/fix_proto/REPORT.md`、`evidence/fix_proto/chunk32_summary.json`、`evidence/fix_proto/gate_comparison.json`
  - `evidence/cann_mechanism/README.md` 及同目录 json/jsonl/txt
  - `evidence/v1_narrow/v1_ut_result_20261226.txt`、`evidence/v1_narrow/abba_summary.json`、`evidence/v1_narrow/abba_analysis.txt`
- [ ] 正文里的哈希/版本与 `../evidence/run_meta/*.meta` 一致。
- [x] 已用本人 GitHub 账号 `dtn-dtn` 发布：https://github.com/vllm-project/vllm-ascend/issues/28681 （2026-12-26T08:21:48Z / 16:21:48 CST，标签由维护者分诊）；issue 号已回填 `UPSTREAM_POSTING_CHECKLIST.md` 与 `meta.yaml` 的 `upstream.issues`。
- [ ] 首发证据见 https://github.com/dtn-dtn/ascend-contrib/tree/acb202ef9b30ff55d62c6d775fb123a9792cecb8。
