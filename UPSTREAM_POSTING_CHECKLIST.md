# Upstream posting checklist

首发证据（已公开，DCO 签署）：`https://github.com/dtn-dtn/ascend-contrib/tree/acb202ef9b30ff55d62c6d775fb123a9792cecb8`
贡献证据目录：`https://github.com/dtn-dtn/ascend-contrib/tree/acb202ef9b30ff55d62c6d775fb123a9792cecb8/contributions/2026-12-qwen4-ascend910b2-piecewise-shape-invariance`

下文 `.../` 为当前贡献目录：
`hardware/ascend-910b2-a2/models/qwen4-35b-a3b-w4a8/2026-12-piecewise-shape-invariance`。

按顺序执行，全部由本人 GitHub 账号操作：

## Step 1 — #27839 认领评论（**已完成**，固定时间戳，防撞车）

- 已发布：https://github.com/vllm-project/vllm-ascend/issues/27839#issuecomment-8088813489
  （`dtn-dtn`，2026-12-26T08:36:52Z / 16:36:52 CST）
- 文本：`.../patches/PR_description_and_claim_comment.md` 第 1 节（已更新为发布版）
- 口径：指回 #28681；声明准备中的窄化框架侧 fix PR（仅 `K>=4096 and 8<M<=64`）；
  明确不与 #28388 重复，若维护者偏好配置层路线则贡献 910B2 证据

## Step 2 — 线 B 根因 issue（**已完成**，固定发现权）

- 已发布：https://github.com/vllm-project/vllm-ascend/issues/28681
  - 标题：`[Bug]: Ascend unquantized_gemm is not shape-invariant when M is padded from 60 to 64 (Qwen4Exp piecewise prefill)`
  - 作者 `dtn-dtn`，2026-12-26T08:21:48Z（16:21:48 CST），open；正文 13,470 字符，9 个小节，
    证据链接指向 commit `6c61dad6053dfc6c91fdccca7e612b6ee93c3c1b` 的当前贡献树（另注首个快照 `acb202e`）。
  - 创建时 API 未能附加 `bug` 标签（非 collaborator 无标签权限），待维护者分诊。

- 目标：New issue @ `vllm-project/vllm-ascend`
- 原始正文：`.../repro/issue_body.md` 代码块内（已发布版链接见上）
- 附件（与 `.../repro/issue_body.md` 清单一致）：
  - `.../repro/repro_unquantized_gemm_m60_m64.py`
  - `.../repro/result_npu.json`, `.../repro/result_cpu.json`
  - `.../evidence/evidence_pass8.txt`
  - `.../evidence/kernel_scan/REPORT.md`, `.../evidence/kernel_scan/cases.jsonl`,
    `.../evidence/kernel_scan/summary.json`
  - `.../evidence/fix_proto/REPORT.md`, `.../evidence/fix_proto/chunk32_summary.json`,
    `.../evidence/fix_proto/gate_comparison.json`（已验证正面 fix 摘要）
  - `.../evidence/cann_mechanism/`（机制本地化：终稿 + kernel map / 交叉核对 / K 脉冲，[测]）
  - `.../evidence/v1_narrow/`（V1 窄化修复：23 UT 日志、4v4 ABBA 摘要）
- 公开前口径：不宣称 CANN 内部 tiling 已确认、不宣称 MoE grouped GEMM 已内核级
  隔离、不把有限 BF16 漂移等同于 #27839 的 NaN/地址错误唯一根因。
- [x] 已回填 issue 号 #28681 到本文件和 `meta.yaml` 的 `upstream.issues`（并更新 `status: posted`）

## Step 2b — 线 B-V1 算子层窄化 fix PR（**已完成**；框架侧、保留图模式）

- 已发布：https://github.com/vllm-project/vllm-ascend/pull/28753
  （`dtn-dtn`，2026-12-26T12:54:12Z / 20:54:12 CST，open，非 draft；base `main@2442c419`，
  head `fix/qwen4-narrow-unquantized-gemm`；2 commits：补丁+23 UT、release note
  `release_notes/fragments/28753.yaml`；3 files +114/−1；正文为发布版，见
  `.../patches/PR_description_line_b_narrow_fix.md`）
- 补丁：`.../patches/0002-narrow-ascend-shape-invariant-gemm.patch`（仅 `K>=4096 and 8<M<=64`）
- 单测：`.../patches/test_linear_shape_invariance_narrow.py`（**23/23 NPU 通过**，910B2）
- 文案：`.../patches/PR_description_line_b_narrow_fix.md`
- 状态 [测]：`git apply --check` 干净（`f76408ca` / `54597531`）；gate 保持历史正确基线
  `daf0f1e2`（20/20，零基线偏移，跨独立冷启动复现）；同实例 4v4 ABBA 吞吐
  −0.61%..+1.11%、TPOT −0.97%..+2.12%（带内，T 2.51%/2.34%；实测 A/A 包络
  1.55%/1.66%），不宣称吞吐收益、无已证实恶化。
- 覆盖边界（PR 正文最显眼处必须保留）：只修 `K>=4096 and 8<M<=64`；52 例复扫修好
  21/28，残余 7 例全为 `m_small>=96`（96->100、100->128、127->128、127->131、128->132、
  192->196、256->260），diff 与补丁前一致；64->68 已顺带修复。direct 侧 4/52 例有
  1 bf16 ulp 基线漂移（M=64 或 K=8192），gate 不受影响。
- 补充实验（2026-12-26，`.../evidence/v1_narrow/supplement_20261226/`）：真实命中面
  只有 `(K=4096,N=2048)` 的 `linear_attn.out_proj`，占 unquantized_gemm 调用 5.88%，
  只在 capture 桶 M=10..64 命中；窗口内单算子 +160~267 µs（2.06~2.77×）；短负载
  3 cell ABBA 全部在 A/A 噪声内。
- 发布前检查：确认 `#28681` 已写入 PR 正文；关注维护者对硬编码窗口的接受度
  （必要时改为 env/config 开关）。
- 已关联 #28681 与 #27839（正文 Relation 节）；线 A 配置 PR 未单独开（#28388 已 ready for
  review 且方向重叠，按认领评论口径不重复提；如维护者要求再补）。

### 附：线 B 全量 chunk32（**已判负，不要作为默认 PR 提交**）

- 补丁 `0001-ascend-shape-invariant-unquantized-gemm.patch` / 单测
  `test_linear_shape_invariance.py`（18/18）仅保留作根因 issue 对照证据。
- 判负依据 [测]：2026-12-25 ABBA 矩阵 16 轮，patched 吞吐 224.87->66.84
  (c32_l1024, −70.3%)、125.37->35.32 (c32_l2048, −71.8%)、169.29->64.26
  (c8_l1024, −62.0%)、105.95->35.24 (c8_l2048, −66.7%)；TPOT P50 恶化 3–4×；
  且 4/20 prompt 相对历史 eager 基线变值（`c5369cd9`）。`PR_description_line_b_fix.md`
  已改为判负声明，勿再引用其中过时表述。

## Step 3 — 线 A 配置层 PR（止血，保持历史输出）

- Fork `vllm-project/vllm-ascend` → `dtn-dtn/vllm-ascend`
- 应用补丁：`git apply .../patches/0001-qwen4-default-full-decode-only.patch`，
  拷贝 `test_platform_qwen4_cudagraph.py` 到 `tests/ut/`、
  `release_note_fragment.yaml` 到 `release_notes/fragments/<PR_NUMBER>.yaml`
- 本地执行 `pytest -q tests/ut/test_platform_qwen4_cudagraph.py`：
  在最新上游 `main`（`54597531`）完整克隆上 `git apply --check` 干净、
  7/7 通过（云端 910B2 用 `--noconftest` 绕过旧 vllm 版本的 conftest，
  匹配版本 CI 应跑完整 conftest）
- 12-24 全矩阵 [测]：`FULL_DECODE_ONLY` 8/8 轮 gate 20/20（`daf0f1e2`）、
  `FULL_AND_PIECEWISE` 8/8 轮 19/20（`c605497c`，恒 g12）；性能 3/4 格吞吐
  +3.89%/+4.27%/+4.10%、TPOT P50 −5.55%/−4.93%/−5.03%，c8_l2048 带内
  （+0.75%/+0.22%）；c32_l1024 TTFT P50 +9.98% 单轮离群已如实登记
- `git commit -s`（署名 `dtn-dtn <1750063487@qq.com>`）
- 开 PR 前按 #28388 状态做决策（与 `.../patches/PR_description_and_claim_comment.md`
  第 4 节一致）：
  - #28388 已合入或维护者采纳 → 不重复开 PR，把本方 910B2 NPU gate 证据补到
    #27839 / #28388；
  - #28388 仍 draft 且未覆盖更宽场景 → 差异化开本 PR，正文保留
    "Relation to #28388" 小节；
  - 维护者邀请协作 → 转协作，保留首发快照时间戳作为归属证据。
- 开 PR，正文见 `.../patches/PR_description_and_claim_comment.md` 第 3 节，写 `Fixes #27839`
- 关联根因 issue #28681；发布后回填 `meta.yaml` 的 `upstream.prs` 并把状态
  从 `drafted` 更新为对应状态（重新生成 `SHA256SUMS.txt`）

## 后续（CANN BLAS 侧长期修复）

框架侧正面 fix 已由 Step 2b 完成并实测闭环；若上游希望消除 prefill 分块开销
与数值基线变化，仍需 CANN BLAS 侧让 BF16 GEMM 归约顺序不依赖 M。
MoE grouped GEMM 尚未做内核级独立隔离，建议由维护者/CANN 侧继续核查。

## 可选协作项（不占 PR 名额）：热缓存启动崩溃的 NPU 验证证据

- 问题：`FULL_AND_PIECEWISE` 热缓存重启抛 `ValueError: too many values to unpack
  (expected 13 / 23)`，与线 A/线 B 的数值漂移是**独立根因**，不在两条线的补丁范围内。
- 根因 [测]：`compiler_interface.py:179` 的 `cache_path = os.path.join(cache_dir, key)`
  中 `key` 为 `artifact_compile_range_{start}_{end}_subgraph_{graph_index}`，不含图身份
  与输入契约（arity/dtype）；`FULL_AND_PIECEWISE` 多图编译互相覆盖（实证：失败缓存根
  `subgraph_1 = graph_45` 为 13 入参，同套连续层图应为 16 入参），重启加载错配产物。
- 不另提 PR：上游已有同根因 open PR（2026-12-25 14:16 CST 复核，仍 open、非 draft）：
  - `#24842` `[BugFix][Compilation] Cache only the top-level npugraph_ex artifact`
    （`lcz479`）：只发布 top-level 产物 + `_artifact_signature(example_inputs)` 版本化路径，
    恰好覆盖本覆盖/错配场景。
  - `#24783` `Guard npugraph_ex cache replay against kernel signature mismatch`
    （`lcz479`）：读侧校验入参解包数量，不符则重编译。
- 可做的差异化贡献（无需再造轮子）：在两 PR 下补真实 NPU 复现素材——缓存根
  `qwen4_graph_abba_c32_cache` + 重启即 `expected 13` 的 `server.log`；两 PR 现有 UT
  均为 CPU stub，正文注明 "Verification with the original NPU artifacts is pending"。
  或在本地分支 cherry-pick `#24842` / `#24783` 做一次「热缓存重启 0 失败」验证并回报结果。
- 证据来源：本地实验归档 `experiments/2026-12-24_root_cause_gate_and_cache/根因核对报告.md`
  （未入本公开仓；如需对外提供，脱敏后补入本贡献目录 `evidence/`）。

## 相关/重叠的上游 PR（非本人提交，注意区分）

- `https://github.com/vllm-project/vllm-ascend/pull/28388` — `[BugFix][Qwen4] Default A2 BF16 TP2 QSA LoRA and MTP to decode-only graphs`
  - 2026-12-26 16:15 CST 复核：仍 open，作者已标 ready for review（非 draft）；A2 BF16 TP2 nightly-main 复测 ci-basic 绿、默认选到 FULL_DECODE_ONLY、LoRA/MTP1 各 3 次 0 报错；显式 FULL_AND_PIECEWISE 对照在 capture 阶段报 NPUGraph 507903 未完成；作者已 @ 维护者请求 review/ready-precise。
  - 作者 `vogtsw`，创建 `2026-12-25T02:51:57Z`（10:51:57 CST，晚于本仓首发提交 `acb202e` 的 `02:40:10Z` 约 12 分钟）；`Refs #27839`（非 `Fixes`）。
  - 范围更窄：仅 A2 profile 下 BF16、非量化、TP2、Qwen4 QSA 且 LoRA/MTP 启用时把 O2 默认设为 decode-only graphs；改 `hardware_profile.py`、`platform.py`、UT、`release_notes/fragments/28388.yaml`。
  - 验证缺口：仅 CPU harness 6 子用例；matched-stack pytest 与 A2 TP2 NPU 复测均 Pending，无吞吐数据。
  - 后续动态（12:35 CST 复核）：作者于 `12:09:13 CST` 推第 3 个 commit `3bdfb54`（修 `model_config` 缺失导致的 SP-threshold 测试报错并补 `hf_text_config` 覆盖）；此前 `ci-basic` 曾 failure；作者明确继续保持 draft，等待 A2 BF16 TP2 上 LoRA 与 MTP 分开验证，并请求维护者加 `ready-precise` 标签以跑 NPU 套件。
  - 策略：Step 1 认领评论固定本方首发时间戳与实测证据；Step 2 线 B 根因 issue 无重叠且正好补足其「investigating the underlying kernel issue」缺口；Step 3 线 A PR 先观察 #28388 review 走向，再决定差异化开 PR（更宽架构默认 + opt-in + NPU 实测）还是协作合并，避免 duplicate。
