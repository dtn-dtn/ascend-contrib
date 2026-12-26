#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""V1 supplement A: before/after 52-case shape scan with the narrow V1 patch.

Runs in a process where the narrow V1 patch is applied to
`vllm_ascend/ops/linear.py`:
  - patched path: `torch.ops.vllm.unquantized_gemm`
  - orig path:    `torch.nn.functional.linear` (same inputs, same device)

For each of the same 52 cases as the original kernel scan we record:
  - orig_diff:    F.linear(small) vs F.linear(pad)[:m_small]   (expected non-invariant)
  - patched_diff: patched(small)  vs patched(pad)[:m_small]
  - drift_small:  patched(small)  vs F.linear(small)           (baseline shift on direct M)
  - drift_pad:    patched(pad)    vs F.linear(pad)             (baseline shift on padded M)
"""
import argparse
import itertools
import json
import math
import os
import time

import torch
import torch.nn.functional as F


def diff_stats(a, b):
    assert a.shape == b.shape, (a.shape, b.shape)
    neq = a != b
    d = (a.float() - b.float()).abs()
    return {
        "numel": int(a.numel()),
        "ndiff": int(neq.sum().item()),
        "rows": int(neq.any(dim=-1).sum().item()),
        "max_abs": float(d.max().item()) if a.numel() else 0.0,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="npu:0")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    import vllm_ascend.ops.linear  # noqa: F401
    op = torch.ops.vllm.unquantized_gemm
    device = torch.device(args.device)

    cases = []
    # identical case construction to kernel_scan.py
    for m in (1, 2, 4, 8, 15, 16, 31, 32, 33, 60, 61, 62, 63, 64, 96, 100, 127, 128, 192, 256):
        pads = sorted({m + 4, int(math.ceil(m / 64.0) * 64)})
        for mp in pads:
            if mp <= m:
                continue
            cases.append(("M_boundary", dict(m_small=m, m_pad=mp, k=4096, n=2048, dtype=torch.bfloat16, seed=args.seed)))
    for k, n in itertools.product((1024, 2048, 4096, 8192), (1024, 2048, 4096)):
        if (k, n) == (4096, 2048):
            continue
        cases.append(("KN_scan", dict(m_small=60, m_pad=64, k=k, n=n, dtype=torch.bfloat16, seed=args.seed)))
    for dtype in (torch.float16, torch.bfloat16):
        for seed in (42, 123, 2026):
            cases.append(("dtype_seed", dict(m_small=60, m_pad=64, k=4096, n=2048, dtype=dtype, seed=seed)))

    logp = os.path.join(args.out, "cases_patched.jsonl")
    t0 = time.time()
    n_orig_noninv = 0
    n_patched_noninv = 0
    n_drift_small = 0
    n_drift_pad = 0
    residual = []
    with open(logp, "w", encoding="utf-8", newline="\n") as f:
        for idx, (phase, kw) in enumerate(cases, 1):
            seed = kw.pop("seed")
            m_small, m_pad, k, n, dtype = kw["m_small"], kw["m_pad"], kw["k"], kw["n"], kw["dtype"]
            torch.manual_seed(seed)
            x = torch.randn(m_pad, k, dtype=dtype, device=device)
            w = torch.randn(n, k, dtype=dtype, device=device)
            xs = x[:m_small].contiguous()
            with torch.no_grad():
                o_s = F.linear(xs, w, None)
                o_p = F.linear(x, w, None)
                p_s = op(xs, w, None)
                p_p = op(x, w, None)
            torch.npu.synchronize()
            r = {
                "case_idx": idx,
                "phase": phase,
                "m_small": m_small,
                "m_pad": m_pad,
                "k": k,
                "n": n,
                "dtype": str(dtype).replace("torch.", ""),
                "seed": seed,
                "orig_diff": diff_stats(o_s, o_p[:m_small]),
                "patched_diff": diff_stats(p_s, p_p[:m_small]),
                "drift_small": diff_stats(p_s, o_s),
                "drift_pad": diff_stats(p_p, o_p),
            }
            if r["orig_diff"]["ndiff"] > 0:
                n_orig_noninv += 1
            if r["patched_diff"]["ndiff"] > 0:
                n_patched_noninv += 1
                residual.append((m_small, m_pad, k, str(dtype), r["patched_diff"]["ndiff"]))
            if r["drift_small"]["ndiff"] > 0:
                n_drift_small += 1
            if r["drift_pad"]["ndiff"] > 0:
                n_drift_pad += 1
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            if idx % 10 == 0 or idx == len(cases):
                print("progress %d/%d (%.1fs) orig_noninv=%d patched_noninv=%d drift_small=%d drift_pad=%d" % (
                    idx, len(cases), time.time() - t0, n_orig_noninv, n_patched_noninv, n_drift_small, n_drift_pad), flush=True)

    summary = {
        "device": str(device),
        "torch": torch.__version__,
        "n_cases": len(cases),
        "orig_non_invariant": n_orig_noninv,
        "patched_non_invariant": n_patched_noninv,
        "drift_small_cases": n_drift_small,
        "drift_pad_cases": n_drift_pad,
        "residual": residual,
        "elapsed_s": round(time.time() - t0, 2),
    }
    with open(os.path.join(args.out, "summary_patched.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=2)
    print("DONE", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
