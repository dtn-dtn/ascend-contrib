# 线 B 补充：Ascend `unquantized_gemm` 形状不变性扫描报告（2026-12-25）

> 证据等级 [测]：Ascend 910B2，vllm-ascend `f76408ca`，vllm `62d4bc3c`，
> torch `2.10.0+cpu` / torch_npu `2.10.0.post7` / CANN `9.3.0.P257`。
> 脚本 `kernel_scan.py`（52 组，0 错误，计算耗时 4.2s），原始结果 `kernel_scan_out/cases.jsonl`。

## 结论

形状非不变性**不是偶发 1 ulp 浮点噪声，而是结构化的 CANN GEMM tiling 分支差异**：

1. **触发与 K 强相关**：`K=1024/2048` 的 6 组全部 `ndiff=0`；`K=4096/8192` 稳定触发（K=4096,N=1024/2048/4096 与 K=8192,N=1024/2048/4096 均非零）。
2. **触发与 M 的 tile 边界相关**：`M≤8` 全零；`M=15/16 → pad64` 出现 4 元素；`M=31/32/33 → pad64` 13–14；`M=60..63 → pad64` 28–31；随 M 增大近似线性增长（`M=192→196` 87 元素，`M=256→260` 128 元素）。但 `M=61→65`、`62→66`、`63→67`（非 4 对齐 pad）为 0 diff，`M=96→128` 为 0 而 `M=100→128` 为 48 → 由内部 tiling 分支决定，不是简单「padding 行数越多越错」。
3. **dtype 无关，fp16 更严重**：bf16 / fp16 × 3 seed 共 6 组全部触发；bf16 为 24–34 元素 / 19–24 行 / maxd 0.5–1.0；fp16 为 205–220 元素 / 59–60 行 / maxd 0.125（受影响行更大面积）。
4. **所有 GEMM 入口一致**：M=60→64, K=4096, N=2048, bf16 下 `torch.ops.vllm.unquantized_gemm`、`F.linear`、`torch.matmul` 三者统计完全相同（**28/122880、22 行、maxd 0.5**）。→ 根因在 CANN BF16 GEMM 内核，**不是 vllm-ascend `ops/linear.py` 的 Python 封装**；换入口无效。
5. **确定性**：每个形状重复 2 次 `ndiff=0`，非随机。
6. **两个分支与 CPU fp32 参考误差相同**：`small_vs_cpu_ref` 与 `padded_vs_cpu_ref` 均为 `max_abs=0.60611`、`mean_abs=0.07178` → 属于归约/tiling 顺序差异，不能简单判定某一分支「更准」。
7. **分块规避不消除不一致**：把 M=60 拆成 32+28 两次 GEMM，结果与直接 M=60 逐位一致（`chunk_vs_small=0`），与 M=64 前缀仍差 28 元素 → 分块只是选择另一条 tiling 分支，不能作为 fix。

## 对上游 issue / PR 策略的影响

- 线 B issue 的定性应从「`unquantized_gemm` 单算子非不变」升级为「**CANN GEMM 在 K≥4096 且 M 跨特定 tile 边界时，同一前缀 output 依赖 batch/token 维度 M**」，并把本扫描表作为附件。
- 修复层判定：`ops/linear.py` 换入口无效，需 CANN BLAS 侧固定 tiling / 归约顺序，或在框架侧保证 prefill 不被 pad 到不一致的 M（即线 A `FULL_DECODE_ONLY` 仍是目前唯一可靠的规避）。
- 不影响线 A PR 的成立性，反而强化其必要性。

## 数据清单

| 文件 | 内容 |
|---|---|
| `kernel_scan_out/cases.jsonl` | 52 组逐组统计（M/K/N/dtype/入口/CPU 参考/分块/确定性） |
| `kernel_scan_out/summary.json` | `n_cases=52, non_invariant_cases=28, elapsed_s=4.2` |
| `kernel_scan_out/run.log` | 云端运行日志 |
