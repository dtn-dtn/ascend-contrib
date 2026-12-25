# Qwen4Exp / Ascend 910B2: piecewise prefill padding shape non-invariance

[测] `FULL_AND_PIECEWISE` pads a 60-token prefill to capture size 64; Ascend
`torch.ops.vllm.unquantized_gemm` is not shape-invariant between M=60 and M=64
(layer0 `linear_attn.out_proj`: 28/122880 elements, 22 rows, max abs diff
0.0078125 in full-model probes; same 28/122880 in the isolated repro, CPU 0 diff).
Drift propagates through 40 layers and flips decode step-11 token `328 -> 1558`.

Two independent positive fixes (both verified on Ascend 910B2; both patches
apply cleanly to latest upstream `main` `54597531`):
- **Line A (config-layer default, preserves historical outputs)** —
  `patches/0001-qwen4-default-full-decode-only.patch`: default `FULL_DECODE_ONLY`
  for Qwen4Exp with `additional_config.enable_qwen4_piecewise_cudagraph=true`
  opt-in; 7/7 unit tests passed; e2e gate `daf0f1e2...` (20/20).
- **Line B (framework-side shape-invariance fix, keeps graphs enabled)** —
  `patches/0001-ascend-shape-invariant-unquantized-gemm.patch`: fixed 32-row
  chunks with tail zero-pad in `unquantized_gemm`, M<=8 decode bypass; 18/18
  NPU unit tests passed; 52/52 operator cases shape-invariant and eager-identical;
  patched eager == patched `FULL_AND_PIECEWISE` gate `c5369cd9...` (20/20).
  Trade-offs disclosed in `evidence/fix_proto/REPORT.md`.
  `repro/` + `evidence/kernel_scan/` hold the minimal repro, 52-case boundary
  scan and root-cause issue body.

Suggested upstream order: post Line B issue first (timestamped root-cause record),
then open Line B fix PR and Line A config PR separately. See
`UPSTREAM_POSTING_CHECKLIST.md` and `patches/PR_description_line_b_fix.md`.

Scope boundary: the observed divergence is attributed to the Ascend BF16 GEMM
M-dependent numerical path; internal CANN kernel/tiling details and MoE grouped
GEMM isolation remain unconfirmed. Neither line claims to isolate the exact
NaN / QSA crash path from #27839, and Line B makes no throughput claim until
end-to-end ABBA is measured. Upstream overlap (#28388) and the collaboration
decision are tracked in `UPSTREAM_POSTING_CHECKLIST.md`.
