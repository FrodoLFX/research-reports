# Research reports

Fangxin (Felix) Liu, Rensselaer Polytechnic Institute

## [Memory-Partition Resonance in LLM Decoding on GDDR GPUs: An Inferred Partition Map and a Low-Cost Mitigation](Memory_Partition_Resonance_Tech_Report.pdf)

Independent research project. Technical report, version 1.2 (December 2026).

On an RTX 5070, BF16 matrix multiplications slowed at row strides divisible by 24 KiB. Across 45 cuBLAS and Triton cases, the median ratio of runtime to the mean runtime at neighboring widths was 1.39 in one session and 1.40 in the other. A partition map inferred from synthetic reads suggests how concurrent requests can overload one of three partitions. Of the 21 GPUs tested, all 11 GDDR GPUs whose bus widths had an odd factor greater than one showed strong resonance. The other 10 did not.

In full-depth vLLM tests with 32-token inputs on the RTX PRO 4000, padding down-projection rows by 512 bytes increased estimated decode throughput by 9.0% for Qwen3-8B and 10.5% for Gemma-7B (geometric means over batch sizes 2, 4, 8, and 16). Gemma-7B's timed prompts lacked the beginning-of-sequence token and produced degenerate text in both layouts. The same padding increased Qwen3-4B's step time by 1.6–1.8% across those batch sizes. On the RTX PRO 4500, step times changed by less than 1%.

## [Custom GPU Operators: From CUDA Kernel Development to Operator Fusion in PyTorch](URP_Customized_GPU_Operations_Report.pdf)

Undergraduate Research Program semester report, Fall 2025 (version 3.1, revised December 2026). Advised by Prof. Liu Liu.

On an RTX 5070, fusing five eager PyTorch operations into one CUDA kernel left the latency of a standalone gate essentially unchanged. Applying the gate in the matrix multiplication epilogue eliminated a kernel launch and a 4 MiB intermediate tensor. In one run of 200 timed iterations per implementation, mean latency fell from 0.1123 ms to 0.1080 ms (3.8%). The timings alone cannot separate the contributions of the two changes.

[Source code for the URP experiments](https://github.com/FrodoLFX/RPI-UGRA-GPU-customized-operation/tree/22a3043cc2479509c8b7c053af23c5cd9ded44be).
