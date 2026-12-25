# Qwen4Exp / Ascend 910B2: piecewise prefill padding shape non-invariance

[测] `FULL_AND_PIECEWISE` pads a 60-token prefill to capture size 64; Ascend
`torch.ops.vllm.unquantized_gemm` is not shape-invariant between M=60 and M=64
(layer0 `linear_attn.out_proj`: 28/122880 elements, 22 rows, max abs diff
0.0078125 in full-model probes; same 28/122880 in the isolated repro, CPU 0 diff).
Drift propagates through 40 layers and flips decode step-11 token `328 -> 1558`.

Two independent tracks (both ready to publish):
- **Line A (config-layer workaround)** — `patches/`: default `FULL_DECODE_ONLY`
  for Qwen4Exp, with explicit `additional_config.enable_qwen4_piecewise_cudagraph=true`
  opt-in; 7 unit tests passed with patch applied.
- **Line B (kernel root cause)** — `repro/` + `evidence/`: minimal GEMM repro,
  NPU/CPU result JSONs, upstream issue body, boundary/sub-op evidence and run metadata.

Suggested upstream order: post Line B issue first (timestamped root-cause record),
then open Line A PR referencing #27839. See `patches/PR_description_and_claim_comment.md`.
