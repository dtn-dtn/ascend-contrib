# Upstream posting checklist

首发证据（已公开，DCO 签署）：`https://github.com/dtn-dtn/ascend-contrib/tree/acb202ef9b30ff55d62c6d775fb123a9792cecb8`
贡献证据目录：`https://github.com/dtn-dtn/ascend-contrib/tree/acb202ef9b30ff55d62c6d775fb123a9792cecb8/contributions/2026-12-qwen4-ascend910b2-piecewise-shape-invariance`

按顺序执行，全部由本人 GitHub 账号操作：

## Step 1 — #27839 认领评论（固定时间戳，防撞车）

- 目标：`https://github.com/vllm-project/vllm-ascend/issues/27839`
- 文本：`contributions/2026-12-qwen4-ascend910b2-piecewise-shape-invariance/patches/PR_description_and_claim_comment.md` 第 1 节
- 当前状态：open / 0 评论 / 无 assignee / 无 linked PR（2026-12-25 10:40 CST 核对）

## Step 2 — 线 B 根因 issue（先发，固定发现权）

- 目标：New issue @ `vllm-project/vllm-ascend`
- 标题与正文：`.../repro/issue_body.md` 代码块内
- 附件：
  - `.../repro/repro_unquantized_gemm_m60_m64.py`
  - `.../repro/result_npu.json`, `.../repro/result_cpu.json`
  - `.../evidence/evidence_pass8.txt`
- 发布后把 issue 号回填到本文件和 `meta.yaml` 的 `upstream.issues`

## Step 3 — 线 A 配置层 PR（止血）

- Fork `vllm-project/vllm-ascend` → `dtn-dtn/vllm-ascend`
- 应用补丁：`bash scripts/apply_line_a_to_fork.sh <fork目录>`
  或手动：`git apply .../patches/0001-qwen4-default-full-decode-only.patch`，
  拷贝 `test_platform_qwen4_cudagraph.py` 到 `tests/ut/`、
  `release_note_fragment.yaml` 到 `release_notes/fragments/<PR_NUMBER>.yaml`
- 本地执行 `pytest -q tests/ut/test_platform_qwen4_cudagraph.py`（已实测 7/7）
- `git commit -s`（署名 `dtn-dtn <1750063487@qq.com>`）
- 开 PR，正文见 `.../patches/PR_description_and_claim_comment.md` 第 3 节，写 `Fixes #27839`
- 关联 Step 2 的根因 issue

## 后续（线 B 内核层 fix）

云端算子参数扫描（`/data/q4_kernel_scan/`）完成后，把触发边界、CPU 参考误差、
分块规避结果整理为独立报告，视上游反馈决定是否起草内核层 PR。
