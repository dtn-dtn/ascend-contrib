# 线 B-V1：窄化形状不变性 fix PR 文案（可提交稿）

> 目标仓库：`vllm-project/vllm-ascend`；关联：线 B 根因 issue（`../repro/issue_body.md`）、#27839。
> 补丁：`0002-narrow-ascend-shape-invariant-gemm.patch`（仅改 `vllm_ascend/ops/linear.py`；应用后 SHA-256 `e2f23c3d3bb925dafa75709d1cd8136f1a496e1af4efdad114af5a4eed3be4e8`）。
> 单测：`test_linear_shape_invariance_narrow.py`（Ascend 910B2 NPU，**23 passed**）。
> 分类：`fix:`（数值一致性）；不宣称吞吐收益，perf 数据只作「未观察到恶化」的验证记录。
> 证据目录：`../evidence/v1_narrow/`。

**标题**：`[BugFix][Ascend] Restore unquantized_gemm shape invariance for the piecewise prefill window (K>=4096, 8<M<=64)`

**正文**：

```markdown
### What this PR does / why we need it?

On Ascend 910B2, `FULL_AND_PIECEWISE` pads prefill batches to a capture size
(e.g. 60 -> 64 tokens). `torch.ops.vllm.unquantized_gemm`
(`vllm_ascend/ops/linear.py`, which calls `torch.nn.functional.linear`) is not
numerically shape-invariant under that padding: for the same first 60 rows and
the same weight, M=60 and M=64 differ in 28/122880 elements across 22 rows at
layer0 `linear_attn.out_proj`; the 1-bf16-ulp drift propagates through 40
layers and flips the sampled token at decode step 11 (`g12`: 328 -> 1558;
correctness gate 19/20 instead of 20/20).

Root cause (measured with `msprof --task-time=l0 --aicore-shape=on`):
`aclnnMatmul_MatMulCommon_MatMulV2` auto-tiling selects different AICore
kernel binaries for different M buckets (M=60 -> `..._98513`, M=64 ->
`..._99025`), which changes the K-dimension partial-sum accumulation order.
The divergence requires long K (52-case scan: K<=3072 all zero, first non-zero
at K=3584) and non-zero K; fp16 and fp32 are affected as well. The internal
CANN tiling fields were not extracted from plog, so this PR does not claim to
fix the kernel.

This PR is a **narrow framework-side workaround**: in `unquantized_gemm`, only
when `K >= 4096 and 8 < M <= 64`, split M into fixed 32-row chunks with the
last chunk zero-padded to 32, so every sub-GEMM is exactly `(32, K, N)` and
eager and padded graph execution take the same reduction path. All other
shapes (`M <= 8` decode, `K < 4096`, `M > 64`) stay on the original single
`F.linear` path unchanged. Output shape, dtype and `unquantized_gemm_fake` are
unchanged.

Coverage and non-goals (please read before merging):
- Covered window: `K >= 4096 and 8 < M <= 64` (e.g. 15/31/60/61/62/63 -> 64
  at K=4096 or 8192). This is the piecewise capture-bucket boundary that
  produces the observed divergence.
- Not covered: shapes with M > 64 from the same 52-case scan remain
  non-invariant (`64->68`, `96->100`, `100->128`, `127->128`, `192->196`,
  `256->260`, ...). This PR does not fix those; a CANN kernel-side fix is the
  long-term solution and the full-shape workaround was rejected (see
  trade-offs below).
- Does not eliminate padding rows or padded-token compute; that is a separate
  perf / host-scheduling topic.

### Evidence

Correctness gate (20 fixed prompts, temperature=0, 128 output tokens;
Qwen4-35B-A3B-w4a8, Ascend 910B2, max_num_seqs=32, MTP-3):
- Unpatched `FULL_AND_PIECEWISE`: `aggregate_sha256=c605497c...` (19/20; only
  `g12` differs) vs unpatched `enforce-eager` `daf0f1e2...`.
- Patched `FULL_AND_PIECEWISE` == patched `enforce-eager` == unpatched eager:
  `daf0f1e2864b2a689d480b63de1a9c95e3d9cd96484cdeb0c460fba00dc1f9ad` (20/20),
  i.e. **zero baseline shift** relative to the historical correct baseline.
  Reproduced across every independent cold start to date: 14/14 gate runs
  (12-25 bidirectional gate; 12-26 multi-cell replay; 12-26 same-instance
  4x4 ABBA batch S2/S3).

Performance (4 cells = 2 concurrency(32/8) x 2 input length(1024/2048),
service-level ABBA with 4 rounds orig vs 4 rounds patched, same instance,
same fingerprint, `FULL_AND_PIECEWISE`):
- throughput delta: +0.61% / +1.11% / +0.47% / -0.61%
- TPOT P50 delta: -0.32% / -0.97% / +0.17% / +2.12%
- pre-registered tolerance T: 2.51% (throughput) / 2.34% (TPOT P50); measured
  A/A envelope in the same batch: 1.55% / 1.66%.
All cells are within T -> **no throughput claim, no proven regression**. TPOT
on C8/L2048 (+2.12%) exceeds the A/A envelope but stays under T; registered
as an unconfirmed slight negative. An earlier cross-instance merge suggested
a -2%..-3% throughput offset; it did not reproduce in the same-instance ABBA
above and is attributed to environment differences. TTFT P50 swung by
+13.03% / +1.75% / -14.92% / -23.79% across the four cells while TTFT P99
stayed within T; the patched window does not touch prefill shapes with
M > 64, so these swings are treated as timing/queueing noise and are not
used as a claim.

### Known trade-offs and rejected alternatives

1. **Full-M chunking (all M > 8) was measured and rejected**: 52/52 operator
   cases shape-invariant, but end-to-end throughput dropped -62.0% ~ -71.8%
   (patched vs orig per cell: c32_l1024 224.87 -> 66.84; c32_l2048 125.37 ->
   35.32; c8_l1024 169.29 -> 64.26; c8_l2048 105.95 -> 35.24) and 4/20
   prompts shifted baseline (`c5369cd9...`). This PR narrows the workaround to
   avoid that cost; the narrow version does not change the numerical baseline
   in our gate.
2. **Alternative config-layer fix**: defaulting Qwen4Exp to `FULL_DECODE_ONLY`
   on Ascend avoids padded piecewise prefill entirely, preserves the
   historical baseline, and showed 3/4 cell throughput gains in our 12-24
   matrix; it is filed as a separate config-layer PR. This PR is for users who
   keep `FULL_AND_PIECEWISE` enabled.
3. **Hard-coded window**: `4096 / 64 / 32` are derived from the measured
   Qwen4-35B-A3B-w4a8 910B2 scan and are not a general shape-invariance fix.
   If maintainers prefer, we can gate it behind an env/config knob; defaulting
   it here only affects shapes that are known divergent in our scan.

### Relation to other issues / PRs

- #27839: user-visible Qwen4Exp default-path failures; this PR only addresses
  the measured BF16 GEMM shape non-invariance behind the token divergence and
  does not claim to isolate the exact NaN / address-error path.
- Separate root-cause issue (posted before this PR): minimal M=60 -> 64 repro,
  52-case scan, msprof kernel-binary evidence, K threshold and fp32 check.
- #26956: batch-invariance family (`VLLM_BATCH_INVARIANT=1` opt-in) — same
  family of shape/batch non-invariance, does not cover this default-path
  `unquantized_gemm` padding divergence.
- #28388: narrower A2 BF16 TP2 QSA + LoRA/MTP config-layer default; orthogonal
  and preserves the numerical baseline.

### Does this PR introduce any user-facing change?

Yes — for Ascend `unquantized_gemm` with `K >= 4096` and `8 < M <= 64`, the
output uses a fixed 32-row chunk reduction order. The 20-prompt gate is
bit-identical to the historical eager baseline (`daf0f1e2...`), and the
32-row chunk scan was bit-identical to direct eager GEMM for covered shapes.
Other shapes are untouched. No CLI or config schema change.

### How was this patch tested?

- `git apply --check` clean against vllm-ascend `f76408ca` (repro) and latest
  `main` `54597531`.
- NPU unit tests: `pytest -q --noconftest -p no:cacheprovider
  tests/ut/test_linear_shape_invariance_narrow.py`: **23 passed** on Ascend
  910B2 (CANN 9.3.0.P257, torch_npu 2.10.0.post7). Covers the 60->64 prefix for
  bf16/fp16, covered boundary cases, decode bypass (`M<=8` equals `F.linear`),
  uncovered shapes keep the original path, and output shape/dtype.
  (`--noconftest` only because the cloud image has an older vllm than latest
  main's conftest; full conftest is expected on matched CI runners.)
- 20-prompt e2e gate and 4x4 ABBA numbers as above.
- Raw evidence archive: `evidence/v1_narrow/` in
  `dtn-dtn/ascend-contrib` contribution directory.

### Checklist

- [x] Narrow fix limited to the measured divergent window (K>=4096, 8<M<=64)
- [x] NPU unit tests (23 passed)
- [x] End-to-end correctness gate, zero baseline shift
- [x] Same-instance 4x4 ABBA performance check, no proven regression
- [x] Trade-offs and coverage boundary disclosed
- [ ] Full matched-stack CI with conftest (maintainer CI)
```

---

## 提交前检查

- [ ] 用本人账号先发线 B 根因 issue（`../repro/issue_body.md`），记录 issue 号并回填本 PR 正文的
      "Relation to other issues / PRs"；
- [ ] 从 `vllm-project/vllm-ascend` 最新 `main` 建 fork 分支，应用
      `0002-narrow-ascend-shape-invariant-gemm.patch`，把
      `test_linear_shape_invariance_narrow.py` 拷到 `tests/ut/`；
- [ ] 在匹配版本 CI 环境跑完整 `pytest`（含 conftest）；
- [ ] 实查 #28388 与 #27839 最新状态，按 `UPSTREAM_POSTING_CHECKLIST.md` 决策树执行；
- [ ] `git commit -s`（DCO 签署，不要手写 `Signed-off-by`）；
- [ ] 开 PR 后把 PR 号回填 `meta.yaml`、`UPSTREAM_POSTING_CHECKLIST.md` 并重更新 `SHA256SUMS.txt`。
