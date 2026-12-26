#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""V1 supplement B: isolated operator cost and direct-M baseline drift.

Run in a process where the narrow V1 patch is applied:
  - orig:    torch.nn.functional.linear
  - patched: torch.ops.vllm.unquantized_gemm  (V1 chunk32 inside window)
Measures NPU event time for each shape (bf16, K=4096, N=2048), median of
3 rounds x 30 iterations, plus patched-vs-orig output drift.
"""
import argparse
import json
import os
import statistics

import torch
import torch.nn.functional as F


def bench(fn, warmup=5, iters=30, rounds=3):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    round_medians = []
    for _ in range(rounds):
        starts = [torch.npu.Event(enable_timing=True) for _ in range(iters)]
        ends = [torch.npu.Event(enable_timing=True) for _ in range(iters)]
        for i in range(iters):
            starts[i].record()
            fn()
            ends[i].record()
        torch.npu.synchronize()
        ts = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
        round_medians.append(statistics.median(ts))
    return {
        "median_ms": statistics.median(round_medians),
        "min_ms": min(round_medians),
        "max_ms": max(round_medians),
        "rounds_ms": round_medians,
    }


def diff(a, b):
    neq = a != b
    return int(neq.sum().item()), float((a.float() - b.float()).abs().max().item())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--k", type=int, default=4096)
    p.add_argument("--n", type=int, default=2048)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    import vllm_ascend.ops.linear  # noqa: F401
    op = torch.ops.vllm.unquantized_gemm
    device = torch.device("npu:0")
    k, n = args.k, args.n
    ms = [1, 8, 9, 16, 31, 32, 33, 40, 48, 56, 60, 63, 64, 65, 96, 128]
    rows = []
    with torch.no_grad():
        for m in ms:
            torch.manual_seed(42)
            x = torch.randn(m, k, dtype=torch.bfloat16, device=device)
            w = torch.randn(n, k, dtype=torch.bfloat16, device=device)
            o_orig = F.linear(x, w, None)
            o_patch = op(x, w, None)
            torch.npu.synchronize()
            ndiff, max_abs = diff(o_orig, o_patch)
            t_orig = bench(lambda: F.linear(x, w, None))
            t_patch = bench(lambda: op(x, w, None))
            row = {
                "m": m, "k": k, "n": n, "dtype": "bfloat16",
                "orig_ms": t_orig, "patched_ms": t_patch,
                "ratio": t_patch["median_ms"] / t_orig["median_ms"],
                "delta_us": (t_patch["median_ms"] - t_orig["median_ms"]) * 1000.0,
                "drift_ndiff": ndiff, "drift_max_abs": max_abs,
            }
            rows.append(row)
            print("M=%-3d orig=%.4fms patched=%.4fms ratio=%.2fx delta=%.1fus drift_ndiff=%d" % (
                m, t_orig["median_ms"], t_patch["median_ms"], row["ratio"], row["delta_us"], ndiff), flush=True)
    with open(os.path.join(args.out, "timing_drift.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(rows, f, indent=2)
    print("DONE rows=%d" % len(rows), flush=True)


if __name__ == "__main__":
    main()
