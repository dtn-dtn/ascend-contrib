# 线 B 正面修复：`unquantized_gemm` 固定 32 行块形状不变性（2026-12-25）

> 证据等级 [测]：Ascend 910B2，vllm-ascend `f76408ca`，vllm `62d4bc3c`，
> torch `2.10.0+cpu` / torch_npu `2.10.0.post7` / CANN `9.3.0.P257`。
> 补丁同时在最新上游 `main`（`54597531`）通过 `git apply --check` 与 18/18 NPU 单测。

## 方案

`vllm_ascend/ops/linear.py::unquantized_gemm` 改为固定 32 行块 + 尾块零填充到 32：

- 每个子 GEMM 都执行**完全相同的 shape `(32, K, N)`**，CANN 始终选中同一条
  K-tiling / 归约顺序分支，因此任意 M 的前缀输出与 padding 无关。
- `M <= 8`（decode 典型区间）直通原 `F.linear`，保持 decode 数值与延迟不变。
- 输出 shape / dtype 对外契约不变；`fake_impl` 不变；无新增环境变量。

补丁：`patches/0001-ascend-shape-invariant-unquantized-gemm.patch`
单测：`patches/test_linear_shape_invariance.py`（18/18 NPU 通过）

## 算子级验证（52 组边界扫描，0 错误）

| 方案 | 形状不变失败组数 | 与未修改 eager 逐位一致组数 |
|---|---:|---:|
| 原始 `unquantized_gemm` | 28 / 52 | — |
| bucket ceil（16/32/64/128） | 8 / 9 / 3 / 3 | 未测 |
| 全局固定 pad（64/128/256/512） | 3 / 3 / 1 / 2 | 未测 |
| 固定分块 8 / 16 / 32（尾块不补齐） | 0 / 1 / 1 | 11 / 50 / 50 |
| **固定 32 行块 + 尾块补齐（最终方案）** | **0 / 52** | **52 / 52** |

逐组原始统计见 `chunk32_cases.jsonl`；`chunk=16` 亦为 0/52，但子 GEMM 次数多一倍。

## 端到端正确性 gate（20 个固定 prompt，temperature=0，128 tokens）

| 运行 | aggregate_sha256 | 与原始 eager 差异 prompt |
|---|---|---|
| 原始 eager（参考基线） | `daf0f1e2...` | 0 |
| 原始 `FULL_AND_PIECEWISE` | `c605497c...` | 1（`g12`，117 token） |
| 固定 pad 256 + `FULL_AND_PIECEWISE` | `1bf8b2f9...` | 20 |
| 全局 chunk32 + `FULL_AND_PIECEWISE` | `2e44e4d0...` | 18 |
| **最终方案 + `FULL_AND_PIECEWISE`** | **`c5369cd9...`** | **4（`g05`/`g10`/`g17`/`g19`）** |
| **最终方案 + `enforce-eager`** | **`c5369cd9...`** | **4（同上）** |

关键结论 [测]：**最终方案下 eager 与 `FULL_AND_PIECEWISE` 的 20 个 prompt 输出逐位一致**
（同一 `aggregate_sha256=c5369cd9...`，零分叉），`g12` 的 `328→1558` 分叉消失。

## 必须如实披露的两个代价

1. **数值基线变化**：`c5369cd9...` 与原始 eager 基线 `daf0f1e2...` 在 4 个 prompt
   上不同（`g05` 41、`g10` 21、`g17` 122、`g19` 26 个 token）。原因是补丁把 M>8 的
   prefill 统一迁到 `(32, K, N)` 分支；52 组扫描已证两个分支对 CPU fp32 参考的误差
   相同（`max 0.60611 / mean 0.07178`），不能判定新基线更差，但**不能宣称输出逐位不变**。
   若要求保持历史输出，应使用线 A（`FULL_DECODE_ONLY` 默认，输出仍为 `daf0f1e2...`）。
2. **prefill 单算子开销**：`F.linear` 在 K=4096/N=2048/bf16 下，M=60 由 `0.159ms`
   增至 `0.476ms`（约 3.0×），M=128 由 `0.160ms` 增至 `0.747ms`（约 4.7×）；
   M≤8 直通保持 `0.057ms` 不变。端到端 ABBA 性能尚未测量，PR 不声称吞吐收益。

## 数据清单

| 文件 | 内容 |
|---|---|
| `chunk32_cases.jsonl` | 52 组逐组统计（原始 / fix16 / fix32 / 与 eager 对齐） |
| `chunk32_summary.json` | 汇总与耗时表 |
| `gate_comparison.json` | 6 组 gate 的 sha256 与逐 prompt diff 摘要 |
