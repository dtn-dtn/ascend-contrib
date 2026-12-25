# Upstream posting checklist

首发证据（已公开，DCO 签署）：`https://github.com/dtn-dtn/ascend-contrib/tree/acb202ef9b30ff55d62c6d775fb123a9792cecb8`
贡献证据目录：`https://github.com/dtn-dtn/ascend-contrib/tree/acb202ef9b30ff55d62c6d775fb123a9792cecb8/contributions/2026-12-qwen4-ascend910b2-piecewise-shape-invariance`

下文 `.../` 为当前贡献目录：
`hardware/ascend-910b2-a2/models/qwen4-35b-a3b-w4a8/2026-12-piecewise-shape-invariance`。

按顺序执行，全部由本人 GitHub 账号操作：

## Step 1 — #27839 认领评论（固定时间戳，防撞车）

- 目标：`https://github.com/vllm-project/vllm-ascend/issues/27839`
- 文本：`.../patches/PR_description_and_claim_comment.md` 第 1 节
- 当前状态：open / 0 评论 / 无 assignee / 无 linked PR（2026-12-25 12:23 CST 复核）

## Step 2 — 线 B 根因 issue（先发，固定发现权）

- 目标：New issue @ `vllm-project/vllm-ascend`
- 标题与正文：`.../repro/issue_body.md` 代码块内
- 附件：
  - `.../repro/repro_unquantized_gemm_m60_m64.py`
  - `.../repro/result_npu.json`, `.../repro/result_cpu.json`
  - `.../evidence/evidence_pass8.txt`
  - `.../evidence/kernel_scan/REPORT.md`, `.../evidence/kernel_scan/cases.jsonl`
- 发布后把 issue 号回填到本文件和 `meta.yaml` 的 `upstream.issues`

## Step 3 — 线 A 配置层 PR（止血）

- Fork `vllm-project/vllm-ascend` → `dtn-dtn/vllm-ascend`
- 应用补丁：`git apply .../patches/0001-qwen4-default-full-decode-only.patch`，
  拷贝 `test_platform_qwen4_cudagraph.py` 到 `tests/ut/`、
  `release_note_fragment.yaml` 到 `release_notes/fragments/<PR_NUMBER>.yaml`
- 本地执行 `pytest -q tests/ut/test_platform_qwen4_cudagraph.py`（已实测 7/7）
- `git commit -s`（署名 `dtn-dtn <1750063487@qq.com>`）
- 开 PR，正文见 `.../patches/PR_description_and_claim_comment.md` 第 3 节，写 `Fixes #27839`
- 关联 Step 2 的根因 issue

## 后续（线 B 内核层 fix）

52 组算子参数扫描已完成，报告与原始数据见
`.../evidence/kernel_scan/REPORT.md`（28/52 组触发；触发边界、CPU 参考误差、
分块规避结果均已归档）。视上游反馈决定是否起草 CANN BLAS 侧内核层 PR。

## 相关/重叠的上游 PR（非本人提交，注意区分）

- `https://github.com/vllm-project/vllm-ascend/pull/28388` — `[BugFix][Qwen4] Default A2 BF16 TP2 QSA LoRA and MTP to decode-only graphs`
  - 作者 `vogtsw`，open draft，创建 `2026-12-25T02:51:57Z`（10:51:57 CST，晚于本仓首发提交 `acb202e` 的 `02:40:10Z` 约 12 分钟）；`Refs #27839`（非 `Fixes`）。
  - 范围更窄：仅 A2 profile 下 BF16、非量化、TP2、Qwen4 QSA 且 LoRA/MTP 启用时把 O2 默认设为 decode-only graphs；改 `hardware_profile.py`、`platform.py`、UT、`release_notes/fragments/28388.yaml`。
  - 验证缺口：仅 CPU harness 6 子用例；matched-stack pytest 与 A2 TP2 NPU 复测均 Pending，无吞吐数据。
  - 策略：Step 1 认领评论固定本方首发时间戳与实测证据；Step 2 线 B 根因 issue 无重叠且正好补足其「investigating the underlying kernel issue」缺口；Step 3 线 A PR 先观察 #28388 review 走向，再决定差异化开 PR（更宽架构默认 + opt-in + NPU 实测）还是协作合并，避免 duplicate。
