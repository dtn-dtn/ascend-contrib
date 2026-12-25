# SPDX-License-Identifier: Apache-2.0
"""NPU unit tests for Ascend unquantized_gemm shape invariance.

Requires an Ascend NPU device; skipped on CPU hosts where the CANN GEMM kernel
is not exercised.
"""

import pytest
import torch
import torch.nn.functional as F

from vllm_ascend.ops.linear import unquantized_gemm

pytestmark = pytest.mark.skipif(
    not (hasattr(torch, "npu") and torch.npu.is_available()),
    reason="Ascend NPU required to exercise CANN GEMM shape invariance",
)


def _inputs(m_pad, k, n, dtype, seed=42):
    torch.manual_seed(seed)
    x = torch.randn(m_pad, k, dtype=dtype, device="npu:0")
    w = torch.randn(n, k, dtype=dtype, device="npu:0")
    return x, w


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_m60_m64_prefix_is_bit_identical(dtype):
    """The exact Qwen4 piecewise prefill padding boundary (60 -> 64)."""
    x, w = _inputs(64, 4096, 2048, dtype)
    y60 = unquantized_gemm(x[:60].contiguous(), w, None)
    y64 = unquantized_gemm(x, w, None)[:60]
    assert torch.equal(y60, y64)


@pytest.mark.parametrize(
    "m_small,m_pad,k,n",
    [
        (15, 64, 4096, 2048),
        (31, 64, 4096, 2048),
        (60, 64, 4096, 2048),
        (100, 128, 4096, 2048),
        (256, 260, 4096, 2048),
        (60, 64, 8192, 2048),
    ],
)
def test_shape_invariance_boundary_cases(m_small, m_pad, k, n):
    x, w = _inputs(m_pad, k, n, torch.bfloat16)
    y_small = unquantized_gemm(x[:m_small].contiguous(), w, None)
    y_pad = unquantized_gemm(x, w, None)[:m_small]
    assert torch.equal(y_small, y_pad)


@pytest.mark.parametrize("m", [1, 2, 4, 8])
def test_decode_bypass_matches_plain_linear(m):
    """Decode shapes keep their original kernel and numerics."""
    x, w = _inputs(m, 4096, 2048, torch.bfloat16)
    assert torch.equal(unquantized_gemm(x, w, None), F.linear(x, w, None))


@pytest.mark.parametrize("m", [1, 9, 32, 33, 60, 100])
def test_output_shape_and_dtype(m):
    x, w = _inputs(m, 4096, 2048, torch.bfloat16)
    y = unquantized_gemm(x, w, None)
    assert y.shape == (m, 2048)
    assert y.dtype == x.dtype
