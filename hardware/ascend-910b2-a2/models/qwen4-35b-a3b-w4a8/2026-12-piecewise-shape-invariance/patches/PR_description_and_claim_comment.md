# 线 A：配置层 fix 提交包（草稿）

> 仓库：`vllm-project/vllm-ascend`；关联 issue：#27839（也相关 #26330、#27833）。
> 首发证据已公开：`https://github.com/dtn-dtn/ascend-contrib/tree/acb202ef9b30ff55d62c6d775fb123a9792cecb8`（commit `acb202ef9b30ff55d62c6d775fb123a9792cecb8`，UTC 2026-12-25T02:40:10Z，DCO 签署）。
> commit 模板的署名已填为本人账号；`<PR_NUMBER>` 待开 PR 后填写。

---

## 1. 先在 #27839 下发的认领评论（固定时间戳，防撞车）

```text
I am working on a config-layer fix for this: defaulting Qwen4Exp on Ascend to
FULL_DECODE_ONLY in `vllm_ascend/platform.py::_update_compilation_modes` (with an
explicit `additional_config.enable_qwen4_piecewise_cudagraph=true` opt-in), so the
runtime default matches the published recipes.

Additional evidence from our Qwen4-35B-A3B-w4a8 910B2 runs (max_num_seqs=32,
MTP-3):
- FULL_DECODE_ONLY / eager / compile_only: correctness gate 20/20 bit-identical.
- FULL_AND_PIECEWISE: gate 19/20; a 60-token prompt is padded to capture size 64,
  and Ascend `unquantized_gemm` (F.linear) is not shape-invariant between M=60 and
  M=64 (first seen at layer0 `linear_attn.out_proj`, 28/122880 elements, max abs
  diff 0.0078125), which propagates across 40 layers and flips the sampled token
  at decode step 11 (328 -> 1558).
- With an actual 64-token prompt, FULL_AND_PIECEWISE and eager are bit-identical
  at all exposed piece boundaries (>4M elements) and produce identical 16 tokens.

Full evidence, minimal repro and the config-layer patch are archived at
https://github.com/dtn-dtn/ascend-contrib/tree/acb202ef9b30ff55d62c6d775fb123a9792cecb8/contributions/2026-12-qwen4-ascend910b2-piecewise-shape-invariance (commit acb202ef9b30ff55d62c6d775fb123a9792cecb8, DCO signed).

I am sharing the patch and verification notes here; please let me know if you
are already working on the same approach so we can avoid duplicate work.
```

---

## 2. Commit message 模板（含 DCO 签署）

```text
[BugFix][Qwen4Exp] Default to FULL_DECODE_ONLY cudagraph mode on Ascend

Qwen4Exp's default FULL_AND_PIECEWISE mode pads prefill batches to a capture
size (e.g. 60 -> 64 tokens). On Ascend this padding is not numerically
shape-invariant for unquantized_gemm / MoE grouped GEMM, leading to silent
token divergence or NaN / QSA crashes (see #27839). The published Qwen4
recipes already require FULL_DECODE_ONLY, so align the runtime default with
them and provide an explicit opt-in for piecewise compilation.

Fixes #27839
```

提交时务必用 `git commit -s` 自动生成 `Signed-off-by` 行——**不要手动粘贴该行**，否则会出现两行重复签名；建议同时开启 GPG/SSH commit signing 以获得 `Verified` 标记。

---

## 3. PR 标题与正文

**标题**：`[BugFix][Qwen4Exp] Default to FULL_DECODE_ONLY cudagraph mode on Ascend`

**正文**：

```markdown
### What this PR does / why we need it?

Fixes #27839 (and aligns with the workaround in #26330 / #27833).

Qwen4Exp on Ascend resolves `cudagraph_mode=FULL_AND_PIECEWISE` by default
(`OPTIMIZATION_LEVEL_02/03` in vLLM), while the published Qwen4 recipes already
pin `FULL_DECODE_ONLY`. On the default path, prefill batches are padded to a
capture size (e.g. 60 -> 64 tokens) before entering piecewise ACL graphs.

We measured that this padding is not numerically shape-invariant on Ascend:
for the same 60-token prefix, running with M=60 vs M=64 produces a 1-bf16-ulp
difference at layer0 `linear_attn.out_proj` (`torch.ops.vllm.unquantized_gemm`,
weight [2048, 4096]: 28/122880 elements, max abs diff 0.0078125), which is
amplified by MoE and 40 attention/MLP layers and flips the sampled token at
decode step 11 (328 -> 1558). When the prompt is actually 64 tokens, graph and
eager are bit-identical at every exposed piece boundary (>4M elements), so the
issue is the padded prefill shape, not graph capture or PLE/QSA boundaries.

This PR makes `FULL_DECODE_ONLY` the runtime default for Qwen4Exp architectures
(`Qwen4ExpForCausalLM`, `Qwen4ExpForConditionalGeneration`) when no explicit
opt-in is set. Users who want piecewise compilation can set
`additional_config={"enable_qwen4_piecewise_cudagraph": true}`.

This is a config-layer workaround for correctness; the underlying Ascend GEMM /
MoE shape-invariance issue is tracked separately.

Full evidence archive (timestamped before opening this PR):
https://github.com/dtn-dtn/ascend-contrib/tree/acb202ef9b30ff55d62c6d775fb123a9792cecb8/contributions/2026-12-qwen4-ascend910b2-piecewise-shape-invariance

### Does this PR introduce any user-facing change?

Yes — release_notes/fragments/<PR_NUMBER>.yaml. The default cudagraph mode for
Qwen4Exp on Ascend changes from `FULL_AND_PIECEWISE` to `FULL_DECODE_ONLY`;
prefill runs eagerly without capture-size padding. Users can opt back into
piecewise mode via `additional_config.enable_qwen4_piecewise_cudagraph=true`.

### How was this patch tested?

- Unit tests (`tests/ut/test_platform_qwen4_cudagraph.py`): default override,
  explicit `FULL_DECODE_ONLY`, piecewise opt-in, `enforce_eager`, other models,
  and xlite graph decision untouched (7/7 passed locally with the patch applied).
- Isolated GEMM repro (same 910B2, seed=42, `torch.ops.vllm.unquantized_gemm`,
  x[M, 4096] / W[2048, 4096] bf16): M=60 vs M=64 gives 28/122880 differing
  elements across 22 rows even with bit-identical input prefixes (CPU control:
  0 diff).
- e2e gate on Qwen4-35B-A3B-w4a8 (Ascend 910B2, max_num_seqs=32, MTP-3):
  `FULL_DECODE_ONLY` / eager / compile_only pass 20/20 bit-identical;
  `FULL_AND_PIECEWISE` 19/20.
- Performance: no throughput regression outside the A/A noise band was
  observed in the 12-24 ABBA runs; detailed performance numbers are reported
  separately from this correctness fix.
- NPU CI for the new unit tests is requested.

### Checklist

- [x] Boundary and edge-case coverage (unit tests)
- [x] Regression tests (gate 20/20)
- [x] Release note fragment
- [x] No throughput regression outside noise band (details reported separately)
```

---

## 4. 验证清单（提交前）

- [ ] 从 `vllm-project/vllm-ascend` 最新 `main` 建本人 fork 分支，应用本目录 `0001-qwen4-default-full-decode-only.patch`；
- [ ] 放入本目录 `test_platform_qwen4_cudagraph.py` 与 `release_note_fragment.yaml`；
- [ ] 本地跑 `pytest -q tests/ut/test_platform_qwen4_cudagraph.py`；
- [ ] 云端 910B 跑一次 g12 gate 20/20 冒烟（可选 perf 复核，不与根因复现同时占 NPU）；
- [x] 确认 `Signed-off-by` 与 GitHub 账号邮箱一致，`git status` 干净；
- [ ] 再查一次 #27839 与 #28388 的当前状态（draft / review / linked PR），按差异化或协作策略决定是否开本 PR；
- [ ] push 到本人公开 fork（固定时间戳）→ 开 PR → `Fixes #27839`。
