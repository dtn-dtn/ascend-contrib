# Evidence summary (2027-01-01)

- Gate: 9/9 consistent; cross-shape 10/10 ALL_EQUAL; `test_mamba_state_index.py` 14 passed.
- Isolated replay: 4298.1 -> 69.8 us (61.6x, `torch.index` lower bound 66.8 us).
- Profiler: `_gather_ssm_states_kernel` 12.119 -> 0.035 s (-99.7%, 345x); total device -31.47%; span -13.79%.
- `vllm bench serve` 100 prompts: 94 -> 81 s (-13.8%).
- Full-window per-token bench: c8 -0.31% / c32 +0.38% / c1 -0.01%, all inside A/A noise band (6.79% / 5.87% / 0.82%); no end-to-end throughput gain claimed.
- Review fix v2 (`row_size` no longer `tl.constexpr`): cross-shape 10/10 ALL_EQUAL, replay 4343.4 -> 71.0 us (61.2x), pytest 14 passed.
- Validation base: 2c928ac5 (torch 2.13 / triton 3.6).
