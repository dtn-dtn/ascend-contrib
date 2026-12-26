# Qwen4Exp / Ascend 910B2: piecewise prefill padding shape non-invariance

[测] `FULL_AND_PIECEWISE` pads a 60-token prefill to capture size 64; Ascend
`torch.ops.vllm.unquantized_gemm` is not shape-invariant between M=60 and M=64
(layer0 `linear_attn.out_proj`: 28/122880 elements, 22 rows, max abs diff
0.0078125 in full-model probes; same 28/122880 in the isolated repro, CPU 0
diff). Drift propagates through 40 layers and flips decode step-11 token
`328 -> 1558`.

Operator-level localisation (910B2): `msprof --task-time=l0 --aicore-shape=on`
shows `aclnnMatmul_MatMulCommon_MatMulV2` picks different AICore kernel
binaries per M bucket (M=60 -> `..._98513`, M=64 -> `..._99025`), changing the
K reduction order; divergence needs long K (K<=3072 zero, first non-zero at
K=3584) and also occurs in fp16/fp32. See `evidence/cann_mechanism/`.

**Upstream PR (submitted):** https://github.com/vllm-project/vllm-ascend/pull/28753
(2026-12-26T12:54:12Z, open; base `main@2442c419`)
- `patches/0002-narrow-ascend-shape-invariant-gemm.patch` — only
  `K>=4096 and 8<M<=64` is split into fixed 32-row chunks (tail zero-padded to
  32); decode (`M<=8`), `K<4096`, `M>64` keep the original path.
- 23/23 NPU unit tests passed (`patches/test_linear_shape_invariance_narrow.py`);
  gate 20/20 `daf0f1e2` in every run so far (14/14 cumulative, gate-level zero
  baseline shift across independent cold starts; unpatched piecewise is 19/20
  `c605497c`, g12 only); same-instance 4x4 ABBA throughput -0.61%..+1.11%,
  TPOT P50 -0.97%..+2.12% -> within T (2.51%/2.34%), no throughput claim and
  no proven regression.
- Coverage boundary (2026-12-26 supplement): 52-case before/after scan
  28/52 -> 7/52 non-invariant (21 fixed); residual 7 all `m_small>=96`
  (96->100, 100->128, 127->128, 127->131, 128->132, 192->196, 256->260),
  diff unchanged; 64->68 is fixed. Direct-input baseline shift in 4/52 cases
  (M=64 or K=8192, 1 bf16 ulp); gate unaffected.
- Runtime hit inventory (`FULL_AND_PIECEWISE`, instrumented diagnostic):
  only `(K=4096,N=2048)` `linear_attn.out_proj` hits the window, 5.88% of
  `unquantized_gemm` calls, capture buckets M=10..64 only; op cost inside
  window +160~267 us (2.06~2.77x); short-window ABBA 3 cells within A/A noise.
- PR body: `patches/PR_description_line_b_narrow_fix.md`; evidence:
  `evidence/v1_narrow/` and `evidence/v1_narrow/supplement_20261226/`.

**Config-layer alternative (not filed separately; overlaps with #28388):**
- `patches/0001-qwen4-default-full-decode-only.patch` — default
  `FULL_DECODE_ONLY` for Qwen4Exp with explicit
  `additional_config.enable_qwen4_piecewise_cudagraph=true` opt-in; 7/7 UT
  passed; gate 20/20 `daf0f1e2` across the 12-24 matrix; 12-24 mode comparison
  3/4 cells throughput +3.89~4.27%, TPOT P50 -4.93~-5.55%, 4th cell in band.
  PR body: `patches/PR_description_and_claim_comment.md`.

**Rejected (kept for root-cause closure only):**
- `patches/0001-ascend-shape-invariant-unquantized-gemm.patch` — full-M
  (all M>8) chunk32: 52/52 operator invariant, 18/18 UT, gate 20/20
  (`c5369cd9...`), but end-to-end ABBA throughput -62.0%..-71.8% and 4/20
  prompt baseline shift -> not proposed as a default PR.

Root-cause issue body: `repro/issue_body.md`. Minimal M=60 vs 64 repro:
`repro/`. Posting order in `UPSTREAM_POSTING_CHECKLIST.md`.

Scope boundary: the observed divergence is attributed to the Ascend GEMM
M-dependent numerical path (kernel binary switch + long-K reduction order;
CANN internal tiling field values not parsed from plog); MoE grouped GEMM
isolation remains unconfirmed; neither line claims to isolate the exact
NaN / QSA crash path from #27839. Upstream overlap (#28388) and collaboration
decision are tracked in `UPSTREAM_POSTING_CHECKLIST.md`.
