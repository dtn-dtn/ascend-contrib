#!/usr/bin/env python3
"""Analyze the supplemental short-prompt ABBA batch (orig vs V1)."""
import json
import os
import statistics
import sys

base = sys.argv[1] if len(sys.argv) > 1 else "."
cells = ["c1_l60", "c8_l60", "c32_l1024"]
metrics = [
    ("output_throughput", "tok/s"),
    ("mean_ttft_ms", "TTFT mean ms"),
    ("median_ttft_ms", "TTFT P50 ms"),
    ("p99_ttft_ms", "TTFT P99 ms"),
    ("mean_tpot_ms", "TPOT mean ms"),
    ("median_tpot_ms", "TPOT P50 ms"),
    ("p99_tpot_ms", "TPOT P99 ms"),
]

vals = {}
for svc in ("s1", "s2", "s3", "s4"):
    for cell in cells:
        for rep in (1, 2):
            p = os.path.join(base, f"{svc}_{cell}_r{rep}", "result.json")
            if not os.path.exists(p):
                continue
            x = json.load(open(p, encoding="utf-8"))
            vals.setdefault(cell, {}).setdefault(svc, {})[rep] = x

for cell in cells:
    print(f"\n=== cell {cell} ===")
    d = vals.get(cell, {})
    if not all(s in d for s in ("s1", "s2", "s3", "s4")):
        print("  incomplete:", {s: list(d.get(s, {}).keys()) for s in ("s1", "s2", "s3", "s4")})
        continue
    for key, label in metrics:
        orig = [d["s1"][r][key] for r in (1, 2)] + [d["s4"][r][key] for r in (1, 2)]
        v1 = [d["s2"][r][key] for r in (1, 2)] + [d["s3"][r][key] for r in (1, 2)]
        om, vm = statistics.mean(orig), statistics.mean(v1)
        delta = (vm - om) / om * 100.0
        print(f"  {label:<14} orig={om:10.4f} V1={vm:10.4f} delta={delta:+7.2f}%  orig_runs={[round(x,3) for x in orig]} V1_runs={[round(x,3) for x in v1]}")
