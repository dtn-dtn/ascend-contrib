# Contribution Hub

A single repository for tracking **framework x model x hardware** contributions
(patches, unit tests, minimal reproductions and measured evidence) that target
upstream open-source repositories.

> 设计要点：目录不按「模型 × 硬件」做笛卡尔积（会随组合数爆炸，且同一修复常跨
> 多个模型/硬件）；而是**一条 PR / issue 一个自包含目录**，由 `registry.yaml`
> 与每条的 `meta.yaml` 提供多维索引。`README.md` 中的矩阵由 `tools/build_matrix.py`
> 自动生成，不要手改标记之间的内容。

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
| vllm-ascend | Qwen4-35B-A3B-w4a8 | Ascend-910B2-A2 | cudagraph, shape-invariance, gemm | fix | drafted | Ascend unquantized_gemm shape non-invariance under FULL_AND_PIECEWISE prefill padding | `contributions/2026-12-qwen4-ascend910b2-piecewise-shape-invariance` |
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
├── environments/             # 硬件 + CANN/CUDA + 驱动指纹库（被 meta.yaml 引用）
│   └── ascend-910b2-a2.yaml
├── contributions/            # 每条贡献一个目录（自包含）
│   └── <YYYY-MM-model-hw-topic-short-id>/
│       ├── meta.yaml         # 维度、状态、上游链接、证据等级、产物清单
│       ├── README.md         # 一页摘要
│       ├── patches/          # 可公开 patch / UT / release note
│       ├── repro/            # 最小复现脚本与结果
│       └── evidence/         # 脱敏后的关键日志与分析文本
├── _templates/contribution/  # 新建贡献时复制的模板
└── tools/                    # validate.py / build_matrix.py
```

## 常用命令

```bash
python3 tools/validate.py                 # 校验索引、字段、脱敏、占位符、产物哈希
python3 tools/build_matrix.py             # 依据 meta.yaml 重建上方贡献矩阵
cp -r _templates/contribution contributions/<new-id>
```
