# Evidence summary (2026-12-31)

- Gate: 20/20 P1+P5 + 4/4 ABBA + 8/8 P4 generalization = 32/32 `daf0f1e2`; PR-1+PR-2 combined cold-start 20/20 `daf0f1e2`.
- Unit tests: `test_qwen4_exp_hc_fused.py` 18 passed (validation base).
- P0 isolated replay: `masked_4096` 90.55 -> 81.46 us (-10.0%, `torch.equal=True`); `flat` variant rejected (~174 us).
- P1+P5 profiler: `_hc_combine_final_kernel` 1.461 -> 1.013 s (-30.7%); span -3.58%; gap -5.20%.
- End-to-end ABBA (3 workloads, A/A bands `T=7.588%` throughput / `6.994%` median TPOT / `2.847%` p99 TTFT): all in-band, unconfirmed end-to-end gain, no cross-workload regression.
- Negative/unconfirmed deltas: B_2 p99 TPOT +10.560% (above short-window T=5.197%, within long-window T=19.105%); c8l1024 MTP acceptance -1.776% relative (-0.73 pp absolute, arithmetic bitwise identical, judged scheduling jitter).
- Validation base: f76408ca (torch 2.10 / CANN 9.3.0); PR head 739ac1ef3dc6 adapted to main 616e6124 (torch 2.13 required, py_compile OK, CI verification requested).
