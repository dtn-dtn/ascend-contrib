# Contribution Hub

A single repository for tracking **framework x model x hardware** contributions
(patches, unit tests, minimal reproductions and measured evidence) that target
upstream open-source repositories.

> 设计要点：主目录树按 **hardware → model → contributions** 三层组织，每条
> PR / issue 一个自包含目录；`framework` 与 `topic` 等维度由 `meta.yaml` 与
> `registry.yaml` 提供，不建四维笛卡尔积空目录。`README.md` 中的矩阵由
> `tools/build_matrix.py` 自动生成，不要手改标记之间的内容。

## 维度约定 (axes)

| 字段 | 含义 | 示例 |
|---|---|---|
| `framework` | 目标框架 / 上游仓库 | `vllm-ascend`, `vllm` |
| `model` | 模型与量化形态 | `Qwen4-35B-A3B-w4a8` |
| `hardware` | 硬件与平台 | `Ascend-910B2-A2`, `NVIDIA-H100` |
| `topic` | 主题标签 | `cudagraph`, `shape-invariance`, `moe` |

`kind` 区分 `fix`（正确性/稳定性）、`perf`（效率）、`feature`、`investigation`；
按项目纪律 **fix 与 perf 分开建条目、分开报告**，不混在同一条 PR 里。

## 贡献矩阵

<!-- MATRIX:START -->
| Framework | Model | Hardware | Topic | Kind | Status | Title | Path |
|---|---|---|---|---|---|---|---|
| vllm-ascend | qwen4-35b-a3b-w4a8 | ascend-910b2-a2 | cudagraph, shape-invariance, gemm | fix | under-review | Ascend unquantized_gemm shape non-invariance under FULL_AND_PIECEWISE prefill padding | `hardware/ascend-910b2-a2/models/qwen4-35b-a3b-w4a8/2026-12-piecewise-shape-invariance` |
| vllm-ascend | qwen4-35b-a3b-w4a8 | ascend-910b2-a2 | qwen4-exp, triton, kernel-tiling, hc-combine | perf | under-review | Avoid redundant CTA tiling in Qwen4Exp _hc_combine_final_kernel | `hardware/ascend-910b2-a2/models/qwen4-35b-a3b-w4a8/2026-12-qwen4-hc-combine-single-cta` |
| vllm-ascend | qwen4-35b-a3b-w4a8 | ascend-910b2-a2 | qwen4-exp, triton, kernel-tiling, mamba, gdn | perf | under-review | Adaptive BLOCK_SIZE for gather_ssm_states on Qwen4Exp GDN state | `hardware/ascend-910b2-a2/models/qwen4-35b-a3b-w4a8/2026-12-qwen4-gather-ssm-dynamic-blocksize` |
<!-- MATRIX:END -->

## 目录结构

```text
.
├── README.md                 # 本文件（矩阵自动生成）
├── SHA256SUMS.txt            # 全仓唯一文件哈希清单
├── registry.yaml             # 唯一索引：列出所有贡献 id 与路径
├── CONTRIBUTING.md           # 命名、meta.yaml 规范、脱敏与 DCO 要求
├── frameworks/               # 框架版本锚点与上游 issue/PR 映射
│   └── vllm-ascend/versions.yaml
├── environments/             # 硬件 + CANN/CUDA + 驱动指纹库（id 与 hardware/ 目录名一致）
│   └── ascend-910b2-a2.yaml
├── hardware/                 # 主目录树：hardware/<hw>/models/<model>/<YYYY-MM-topic-short-id>/
│   └── ascend-910b2-a2/      # 对应 environments/ascend-910b2-a2.yaml
│       └── models/
│           └── qwen4-35b-a3b-w4a8/
│               └── 2026-12-piecewise-shape-invariance/
│                   ├── meta.yaml   # 维度、状态、上游链接、证据等级
│                   ├── README.md   # 一页摘要
│                   ├── patches/    # 可公开 patch / UT / release note
│                   ├── repro/      # 最小复现脚本与结果
│                   └── evidence/   # 脱敏后的关键日志与分析文本
├── _templates/contribution/  # 新建贡献时复制的模板
└── tools/                    # validate.py / build_matrix.py
```

## 常用命令

```bash
python3 tools/validate.py                 # 校验索引、字段、脱敏、占位符、产物哈希
python3 tools/build_matrix.py             # 依据 meta.yaml 重建上方贡献矩阵
cp -r _templates/contribution contributions/<new-id>
```
