#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Minimal repro: Ascend unquantized_gemm is not shape-invariant for M=60 vs M=64.

Background
----------
In vllm-ascend, `torch.ops.vllm.unquantized_gemm(x, weight, bias)` is registered
in `vllm_ascend/ops/linear.py` with `op_func = torch.nn.functional.linear` and
`dispatch_key="PrivateUse1"`. On Ascend 910B this dispatches to CANN's BF16
GEMM, whose tiling / accumulation order can depend on the M dimension.

In Qwen4-35B-A3B-w4a8 with FULL_AND_PIECEWISE, a 60-token prefill is padded to
the capture size 64 before entering the piecewise graph. The first measured
divergence in the full model is layer0 `linear_attn.out_proj`, with
x[M, 4096] and W[2048, 4096]. This script isolates that single GEMM: identical
first 60 rows of x and identical W, only M differs (60 vs 64).

Run on Ascend NPU (after sourcing CANN set_env.sh):
    python3 B_repro_unquantized_gemm_m60_m64.py --device npu:0 --out result.json

Sanity check on CPU (expected: bit-identical):
    python3 B_repro_unquantized_gemm_m60_m64.py --device cpu
"""

import argparse
import json

import torch
import torch.nn.functional as F


def get_gemm():
    """Prefer the registered vLLM custom op; fall back to its exact op_func."""
    try:
        import vllm_ascend.ops.linear  # noqa: F401  (registers torch.ops.vllm.unquantized_gemm)

        return torch.ops.vllm.unquantized_gemm, "torch.ops.vllm.unquantized_gemm"
    except Exception:
        return F.linear, "torch.nn.functional.linear"


def compare(a: torch.Tensor, b: torch.Tensor):
    assert a.shape == b.shape, (a.shape, b.shape)
    diff = (a.float() - b.float()).abs()
    n_diff = int((a != b).sum().item())
    rows = sorted({int(i) for i in (a != b).any(dim=-1).nonzero().flatten().tolist()})
    return {
        "numel": int(a.numel()),
        "ndiff": n_diff,
        "row_indices": rows,
        "max_abs_diff": float(diff.max().item()),
        "mean_abs_diff": float(diff.mean().item()),
        "bit_identical": n_diff == 0,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="npu:0", help="torch device, e.g. npu:0 or cpu")
    p.add_argument("--m-small", type=int, default=60, help="unpadded token count")
    p.add_argument("--m-padded", type=int, default=64, help="capture/padded token count")
    p.add_argument("--k", type=int, default=4096, help="input hidden size")
    p.add_argument("--n", type=int, default=2048, help="output size (layer0 out_proj)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--repeats", type=int, default=3, help="repeat each shape to check determinism")
    p.add_argument("--out", default=None, help="optional JSON result path")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    gemm, gemm_name = get_gemm()

    x_big = torch.randn(args.m_padded, args.k, dtype=torch.bfloat16, device=device)
    x_small = x_big[: args.m_small].contiguous()
    weight = torch.randn(args.n, args.k, dtype=torch.bfloat16, device=device)

    # Check that x_small is bit-identical to the first m_small rows of x_big.
    assert torch.equal(x_small, x_big[: args.m_small]), "input prefix mismatch"

    out_small, out_big = None, None
    for _ in range(args.repeats):
        out_small = gemm(x_small, weight, None)
        out_big = gemm(x_big, weight, None)
        if device.type == "npu":
            torch.npu.synchronize()

    res = {
        "device": str(device),
        "torch": torch.__version__,
        "gemm": gemm_name,
        "dtype": str(torch.bfloat16),
        "shape_small": [args.m_small, args.k],
        "shape_padded": [args.m_padded, args.k],
        "weight_shape": [args.n, args.k],
        "seed": args.seed,
        "repeats": args.repeats,
        "unquantized_gemm_prefix_60_vs_64": compare(out_small, out_big[: args.m_small]),
        "F_linear_prefix_60_vs_64": compare(
            F.linear(x_small, weight, None), F.linear(x_big, weight, None)[: args.m_small]
        ),
        "torch_matmul_prefix_60_vs_64": compare(
            torch.matmul(x_small, weight.t()), torch.matmul(x_big, weight.t())[: args.m_small]
        ),
        "small_shape_determinism": compare(out_small, gemm(x_small, weight, None)),
        "padded_shape_determinism": compare(out_big, gemm(x_big, weight, None)),
    }
    res["verdict"] = (
        "SHAPE_INVARIANT"
        if res["unquantized_gemm_prefix_60_vs_64"]["bit_identical"]
        else "SHAPE_NON_INVARIANT"
    )

    text = json.dumps(res, indent=2, ensure_ascii=False)
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
