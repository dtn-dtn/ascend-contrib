# 线 B：算子层正面 fix PR 文案（草稿）

> **2026-12-26 更新：本文件（全量 chunk32，M>8 全拆 32 行块）已实测判负，不要作为默认 PR 提交。**
> 52/52 算子形状不变属实，但端到端 ABBA 吞吐 **−62.0% ~ −71.8%**、相对历史 eager 基线
> 4/20 条 prompt 变值（`c5369cd9`），代价不可接受；仅作为根因 issue 的对照证据保留。
> 可提交的窄化版本（只覆盖 `K>=4096 and 8<M<=64`、gate 保持 `daf0f1e2`、同实例 4v4 性能在
> 噪声带内、23 NPU UT passed）见 `PR_description_line_b_narrow_fix.md` 与
> `0002-narrow-ascend-shape-invariant-gemm.patch`。
>
> 首发证据：`https://github.com/dtn-dtn/ascend-contrib/tree/acb202ef9b30ff55d62c6d775fb123a9792cecb8`
> 补丁：`0001-ascend-shape-invariant-unquantized-gemm.patch`
> 单测：`test_linear_shape_invariance.py`
> 验证报告：`../evidence/fix_proto/REPORT.md`

**标题**：`[BugFix][Ascend] Make unquantized_gemm shape-invariant to M padding`

**正文**：

```markdown
### What this PR does / why we need it?

Fixes the framework-side manifestation of the Ascend GEMM shape non-invariance
investigated under #27839 (and the isolated kernel issue reported separately):
on Ascend 910B, `torch.nn.functional.linear` /
`torch.ops.vllm.unquantized_gemm` selects a K-tiling / reduction branch that
depends on the concrete M shape. `FULL_AND_PIECEWISE` prefill pads M to a
capture size (e.g. 60 -> 64), so the same 60-token prefix produces different
outputs in eager vs graph execution (28/122880 elements, 22 rows at layer0
`linear_attn.out_proj`), which propagates through 40 layers and flips sampled
tokens (e.g. g12 step-11 token 328 -> 1558).

This PR makes `vllm_ascend/ops/linear.py::unquantized_gemm` shape-invariant by
splitting M into fixed 32-row chunks with the tail zero-padded to 32. Every
sub-GEMM executes exact shape `(32, K, N)` regardless of the original M, so
CANN selects one reduction order for all prefill shapes. M<=8 (decode) bypasses
unchanged, preserving decode numerics and latency. Output shape, dtype and
`unquantized_gemm_fake` are unchanged.

A 52-case operator scan (K=1024..8192, M=1..260, bf16/fp16 x 3 seeds, three
GEMM entry points) shows:
- before: 28/52 cases SHAPE_NON_INVARIANT;
- after: 0/52 SHAPE_NON_INVARIANT, and 52/52 bit-identical to direct eager GEMM.

End-to-end 20-prompt correctness gate (Qwen4-35B-A3B-w4a8, 910B2,
max_num_seqs=32, MTP-3, temperature=0):
- patched `FULL_AND_PIECEWISE` and patched `enforce-eager` produce the
  identical `aggregate_sha256=c5369cd9b273991da7a78ea6997c769c6a30b848911adef39201d745a53e9b22`
  (20/20 prompts bit-identical, zero divergence);
- the original g12 divergence (328 -> 1558) is eliminated.

### Known trade-offs (disclosed up front)

1. **Numerical baseline shift**: the patched gate differs from the historical
   unpatched eager baseline (`daf0f1e2...`) on 4 of 20 prompts (g05/g10/g17/g19).
   Both branches have identical error against the CPU fp32 reference
   (max 0.60611 / mean 0.07178), so neither is "more accurate"; this patch
   trades unchanged historical outputs for eager/graph consistency. Users who
   must keep the exact historical outputs can use `FULL_DECODE_ONLY` (see the
   separate config-layer fix).
2. **End-to-end throughput collapse (measured 2026-12-25)**: a 16-round ABBA
   matrix (2 concurrency x 2 input lengths x 2 repeats, patched vs orig, same
   instance/fingerprint, `FULL_AND_PIECEWISE`) measured patched throughput
   224.87 -> 66.84 tok/s (c32_l1024, -70.3%), 125.37 -> 35.32 (c32_l2048,
   -71.8%), 169.29 -> 64.26 (c8_l1024, -62.0%), 105.95 -> 35.24 (c8_l2048,
   -66.7%); TPOT P50 degrades 3-4x in the same cells. The isolated K=4096 /
   N=2048 / bf16 GEMM cost shows the direction: 0.159ms -> 0.476ms at M=60
   (3.0x) and 0.160ms -> 0.747ms at M=128 (4.7x); M<=8 is unchanged at
   0.057ms. This full-M chunking is therefore NOT proposed as a default PR; it
   is kept only for root-cause closure. A narrower variant limited to
   K>=4096 and 8<M<=64 is in `PR_description_line_b_narrow_fix.md`.

### Relation to other issues / PRs

- #27839: reports the user-visible Qwen4Exp Ascend default-path failures. This
  PR addresses the measured BF16 GEMM shape non-invariance behind the token
  divergence; it does not claim to isolate the exact NaN / address-error path.
- Separate root-cause issue (posted before this PR): minimal M=60->64 repro,
  52-case operator scan and full-model evidence.
- #28388: config-layer default (`FULL_DECODE_ONLY`) for a narrower A2 BF16 TP2
  QSA + LoRA/MTP scope; orthogonal to this operator fix and preserves the
  historical numerical baseline.
- #26956: batch-invariance family (`VLLM_BATCH_INVARIANT=1` opt-in), does not
  cover this default-path Ascend `unquantized_gemm` M-padding divergence.
- MoE grouped GEMM amplification is observed at full-model level but not
  isolated at kernel level; CANN BLAS-side invariance is the longer-term fix.

### Does this PR introduce _any_ user-facing change?

Yes — numerical outputs on Ascend BF16/FP16 unquantized prefill GEMM may shift
to the fixed-32-row reduction order, while becoming invariant to graph padding.
No CLI flag or config schema change.

### How was this patch tested?

- `git apply --check` clean on both `f76408ca` and latest `main` (`54597531`).
- `pytest -q --noconftest tests/ut/test_linear_shape_invariance.py`: **18 passed**
  on Ascend 910B2 with `--noconftest` (the host vllm version predates the
  latest main conftest's worker patches; full CI conftest expected on
  matched-stack runners).
- 52-case operator parameter scan: 0 non-invariant, 52/52 eager-identical.
- 20-prompt e2e gate: patched eager == patched piecewise (20/20).
- Full evidence archive (first-release snapshot, DCO signed):
  https://github.com/dtn-dtn/ascend-contrib/tree/acb202ef9b30ff55d62c6d775fb123a9792cecb8/contributions/2026-12-qwen4-ascend910b2-piecewise-shape-invariance
  (current layout: `hardware/ascend-910b2-a2/models/qwen4-35b-a3b-w4a8/2026-12-piecewise-shape-invariance`)

### Checklist

- [x] Isolation to the Ascend BF16 GEMM M-dependent reduction path (CPU control, 3 entry points, 52-case scan; CANN internal tiling unconfirmed)
- [x] NPU unit tests covering M=60->64 and boundary shapes
- [x] End-to-end correctness gate (patched eager == patched piecewise)
- [x] Trade-offs disclosed (numerical baseline shift, prefill GEMM cost)
- [x] End-to-end ABBA measured: throughput -62.0% ~ -71.8% on 4/4 cells -> not suitable as a default PR (keep as root-cause reference)
- [ ] Full matched-stack CI conftest (moot unless a narrower variant is merged)

## 提交前检查

- [ ] 先用本人账号发线 B 根因 issue（见 `../repro/issue_body.md`），记录 issue 号并回填 PR 正文
- [ ] 从 `vllm-project/vllm-ascend` 最新 `main` 建 fork 分支，应用本目录
      `0001-ascend-shape-invariant-unquantized-gemm.patch`，拷贝
      `test_linear_shape_invariance.py` 到 `tests/ut/`
- [ ] 在匹配版本的 CI 环境跑完整 `pytest`（含 conftest）
- [ ] 若端到端 ABBA（Gate 4）结果已产出，按以下口径把吞吐/TPOT/TTFT 判定回填到
      正文 "Known trade-offs" 第 2 条（未测时保持不宣称收益）：
  - 矩阵：2 并发(32/8) × 2 输入长度(1024/2048) × 2 重复，orig vs patched 回文
    ABBA 共 16 轮；唯一变量 `ops/linear.py`，`FULL_AND_PIECEWISE` 固定，
    256 prompts / output 128 / 每轮全新 `VLLM_CACHE_ROOT`；
  - 判定：沿用 12-22 A/A 复位噪声带（吞吐 T=2.51%、TPOT P50=2.34%、
    TTFT P50=8.12%、TTFT P99=24.11%；相对百分比本身即 3×N，不再乘 3），
    带内记「未证实」并诚实登记负收益，不把单负载调参升格为全矩阵结论。
- [ ] `git commit -s`（DCO 签署，不要手写 `Signed-off-by`）
- [ ] 开 PR 并关联线 B 根因 issue 与 #27839
