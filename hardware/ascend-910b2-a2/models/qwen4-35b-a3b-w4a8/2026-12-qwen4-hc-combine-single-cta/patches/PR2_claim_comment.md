Claiming this issue. I have prepared an independent minimal fix (`hc.py`, arithmetic unchanged) and will open a PR referencing this issue.

Provenance / claim timestamp: fork branch `perf/qwen4-hc-combine-single-cta` on `dtn-dtn/vllm-ascend`, DCO-signed commit (`Signed-off-by: dtn-dtn <1750063487@qq.com>`), with local evidence archived in `dtn-dtn/ascend-contrib`.

Validation summary: correctness gate 32/32 `daf0f1e2`, `test_qwen4_exp_hc_fused.py` 18 passed, isolated replay -10.0% (`torch.equal=True`), profiler kernel device time 1.461 -> 1.013 s (-30.7%), span -3.58%, gap -5.20%, plus a 2 concurrency x 2 length x 2 repeat ABBA showing no cross-workload regression. End-to-end throughput gains are within the A/A noise band and are not claimed.

Note on base: measurements were taken on base `f76408ca` (torch 2.10 / CANN 9.3.0). The adaptation to current `main` (`616e6124`) only threads the newly added `block_rows` argument through the same launch; verification on the newer toolchain (torch 2.13) is left to CI / maintainers.

Relation to #27951: that PR fuses the MoE tail add into HC combine; this issue/PR only removes redundant CTA tiling inside `_hc_combine_final_kernel`. The two mechanisms are orthogonal.
