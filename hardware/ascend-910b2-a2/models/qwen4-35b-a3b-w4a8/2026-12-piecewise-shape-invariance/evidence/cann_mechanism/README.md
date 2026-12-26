# CANN 层面：padding 如何改变浮点累加顺序 —— 机制证据链终稿 [测]

- 分类：`mechanism:`；靶子来自本项目一手证据（52 组算子扫描 + CANN 知识库 + msprof 实测 + K 维脉冲探针），不改 `/vllm-workspace` 源码，不替代 V1 gate 修复或线 A 配置规避。
- 证据等级：除明确标 [推] 处外全部为 [测]（本机/云端实测原始输出已归档）。

## 1. 一句话结论

`M=60→64` padding 改变 GEMM（通用矩阵乘）输入行数 M；CANN 的 auto-tiling（自动分块）按 M 落点选中**不同的 MatMulV2 AICore（昇腾 AI 核心）kernel 二进制与 tiling 参数**，使 K 维分块的部分和累加顺序改变；当 K 足够长（实测阈值 K≈3072~3584）且全 K 非零时，浮点加法不满足结合律，前 60 行出现 1 bf16 ulp（bfloat16 最低精度单位）级差异（28 元素 / 22 行）。FP32 同样受影响，只是低精度粗 ulp 反而使多数元素落在同一舍入格。

## 2. 完整因果链（每一环均有实测对口）

| 环节 | 证据 | 量化结果 |
|---|---|---|
| ① 框架侧 pad | `prefill_cudagraph_capture_grid(8192)` 桶为 1,2,4,8,16,24,32,40,48,56,64,80,…；M=60 上取 64 桶并零填充 4 行 | `g12` 单请求 60 token，图模式 replay 64 行 |
| ② 算子层同输入对照 | `torch.ops.vllm.unquantized_gemm`，同一 x/W，仅改 M=60 vs 64，只比前 60 行 | `28 / 122880` 元素、22 行、maxd 0.5（随机输入）；整模 layer0 `out_proj` 独立测量同为 28/122880、22 行、maxd 0.0078125 |
| ③ CANN 选中不同 kernel | `msprof --task-time=l0 --aicore-shape=on`，读 `task_time_*.csv` 的 `KERNEL_AICORE` 行 | `aclnnMatmul_MatMulCommon_MatMulV2`，`Block Num=22` 相同，但二进制 M=60→`..._98513`、M=64→`..._99025`；M=61/62/63/65→`98513` |
| ④ 与 52 组数值扫描交叉 | `l1_crosscheck.py` 对比「kernel 二进制不同」与 `ndiff>0` | 敏感性 **27/28 = 96.4%**，特异性 12/24，准确率 75%；唯一假阴性 `127→131` 同二进制却 `ndiff=49`（同 kernel 内 tiling 参数仍随 M 变） |
| ⑤ K 长累加链是第二必要条件 | 12 个假阳性全为 K≤2048 或 M≤8；L2 dense K 扫描 | K≤3072 全部 0；**K=3584 起触发（39）**，4096=28，6144=18，8192=19；前缀累积段 K≤256 为 0，K=512 起 4 元素并随段数增至 29（K=3072） |
| ⑥ 数值差异沿 K 累加链累积而非特定段 | 64 个单 64-K 段脉冲（其余置零）全 0；加 0.01 背景后单段脉冲 5–11 元素；背景 alone 39 元素；隔段 stride 2/4/8/16 → 21/14/12/7 | 全零 K 块让 CANN 走裁剪路径；只要全 K 非零，差异随非零 K 量单调增长，无单一特殊 K 段 |
| ⑦ 非 bf16 专属 | 同形状 fp16 / fp32 对照 | fp16 205 元素（60 行，maxd 0.125）；**fp32 103279 元素（60 行，maxd 3.66e-4）** |
| ⑧ 确定性分支差异 | 同形状重复 2 次；`unquantized_gemm`/`F.linear`/`torch.matmul` 三入口；CPU 侧对照 | 重复 `ndiff=0`；三入口统计一致；CPU 无差异 → CANN 内核按形状确定性选分支 |
| ⑨ 端到端放大 | 12-25 结果报告 | layer0 1 ulp → MoE 8 行 4860 元素 → L01 45% → L39 98.4%；`g12` 第 11 步 top-2 logprob 间距 0.125（near-tie）→ token `328→1558` |

## 3. 推翻/修正的假设

| 原假设 | 结论 | 依据 |
|---|---|---|
| H1（KB 条目切换） | **否**：实际走 MatMulV2 auto-tiling，非 MatMulV3 runtime KB | L0 交叉不吻合（触发组 22/28、0-diff 组 11/24），L1 实测 kernel 名 `MatMulV2_ND_ND_FP16_FP16_false_true_all_*` 且 `Block Num=22` 恒定 |
| H2 的「FP32 应归零」 | **否**：FP32 也触发（103279 元素） | L2 `kpulse_probe.jsonl` baseline；改为「所有浮点精度均受累加顺序影响，低精度粗 ulp 降低可见元素数」 |
| 「kernel 不同 ⇒ 必分叉」 | **否**：kernel 切换是必要近似条件，还需 K≥3584 | `K=2048` 下 98513 vs 99011 但 ndiff=0；12 个假阳性全为短 K / 小 M |
| 「同 kernel ⇒ 数值一致」 | **否**：同二进制内运行时 tiling 参数仍可随 M 变 | `127→131` 同为 98513 却 ndiff=49 |

## 4. 为什么「60→64 触发、61→65 不触发」不再矛盾

`61→65` 中 65 不在捕获桶（桶为 64、80…），是人为构造的对照；实测 M=65 的 kernel 仍是 `98513`，与 M=61 相同 → 两侧同分支，ndiff=0。而 `60/61/62/63→64` 的右端落到 64（`99025`），左端落在 `98513` → 分支切换，28–31 元素差异。同理 `96→128` 两侧同为 `99025` 故 0，`100→128` 为 `98513→99025` 故 48。**决定因素是 M 落点命中的 tiling 分支，不是 padding 了几行，也不是「跨过 64」这条通用规则。**

## 5. 边界与不可断言之处 [推]

- CANN 内部 MatMulV2 的具体 tiling 字段（`baseK`、`stepKa`、`splitK` 部分和合并树深度）未从 plog 解析出数值表；6 个 kernel 二进制后缀（98499/98513/98514/98883/99011/99025）的具体差异需反汇编或 CANN 源码才能逐字段坐实。本报告止步于「二进制切换 + K 阈值 + 累加链单调性」三层实测，不臆断内部字段。
- 是否可把 `98513` 作为「安全落点」用于 host bucket-fitting [推]：52 组数据里 `98513` 侧确实较少触发，但 `127→131` 同为 `98513` 仍分叉，故不能把 kernel 名当保证，须按 `(M_unpadded, M_padded, K)` 实测 gate。
- 本机制证据支撑 #26956 形状不变性族的上游报告，不替代配置层 `FULL_DECODE_ONLY`（线 A）或 V1 框架 workaround。

## 6. 归档清单

- 设计稿：`实验设计_2026-12-26.md`（含 L0/L1/L2 全过程）
- L0：`kb_entries.csv`（2970 条）、`kb_crosscheck.json`
- L1：`l1_gemm.py`、`l1_batch_kernel.py`、`l1_specs.json`、`l1_kernel_map.json`、`l1_crosscheck.json`、`l1_kernel_matrix.txt`、`l1_crosscheck.py`（云端另存 `l1_prof_*` 完整 msprof 原始目录）
- L2：`l2_kpulse.py`、`l2_kpulse_b.py`、`kpulse_probe.jsonl`、`kpulse_probe_b.jsonl`
