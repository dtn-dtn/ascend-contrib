# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the Qwen4Exp default cudagraph mode on Ascend."""

from types import SimpleNamespace

import pytest
from vllm.config import CompilationMode
from vllm.config.compilation import CompilationConfig, CUDAGraphMode

from vllm_ascend.platform import _update_compilation_modes

QWEN4_ARCHITECTURES = ("Qwen4ExpForCausalLM", "Qwen4ExpForConditionalGeneration")


def _make_config(
    architecture: str,
    cudagraph_mode: CUDAGraphMode = CUDAGraphMode.FULL_AND_PIECEWISE,
    *,
    enforce_eager: bool = False,
    additional_config: dict | None = None,
    xlite_enabled: bool = False,
):
    return SimpleNamespace(
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE, cudagraph_mode=cudagraph_mode
        ),
        model_config=SimpleNamespace(
            architecture=architecture,
            enforce_eager=enforce_eager,
            is_encoder_decoder=False,
        ),
        additional_config=additional_config,
        speculative_config=None,
        ascend_config=SimpleNamespace(
            ascend_compilation_config=None,
            xlite_graph_config=SimpleNamespace(enabled=xlite_enabled, full_mode=False),
        ),
    )


@pytest.mark.parametrize("architecture", QWEN4_ARCHITECTURES)
def test_qwen4_exp_defaults_to_full_decode_only(architecture):
    cfg = _make_config(architecture)
    _update_compilation_modes(cfg, cfg.ascend_config)
    assert cfg.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY


def test_qwen4_exp_keeps_explicit_full_decode_only():
    cfg = _make_config(
        QWEN4_ARCHITECTURES[1], cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY
    )
    _update_compilation_modes(cfg, cfg.ascend_config)
    assert cfg.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY


def test_qwen4_exp_allows_piecewise_opt_in():
    cfg = _make_config(
        QWEN4_ARCHITECTURES[1],
        additional_config={"enable_qwen4_piecewise_cudagraph": True},
    )
    _update_compilation_modes(cfg, cfg.ascend_config)
    assert cfg.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_AND_PIECEWISE


def test_qwen4_exp_enforce_eager_is_untouched():
    cfg = _make_config(QWEN4_ARCHITECTURES[1], enforce_eager=True)
    _update_compilation_modes(cfg, cfg.ascend_config)
    assert cfg.compilation_config.mode.name == "NONE"


def test_other_models_keep_default_cudagraph_mode():
    cfg = _make_config("DeepseekV3ForCausalLM")
    _update_compilation_modes(cfg, cfg.ascend_config)
    assert cfg.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_AND_PIECEWISE


def test_xlite_graph_decision_is_not_overridden():
    cfg = _make_config(QWEN4_ARCHITECTURES[1], xlite_enabled=True)
    _update_compilation_modes(cfg, cfg.ascend_config)
    # xlite resolves mixed_mode() (PIECEWISE) into (NONE, PIECEWISE).
    assert cfg.compilation_config.cudagraph_mode == CUDAGraphMode.PIECEWISE
