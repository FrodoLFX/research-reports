# Research reports

Fangxin (Felix) Liu, Rensselaer Polytechnic Institute

## [Memory-Partition Resonance in LLM Decoding on GDDR GPUs: An Inferred Partition Map and a Low-Cost Mitigation](Memory_Partition_Resonance_Tech_Report.pdf)

Independent research project. Technical report, version 1.1 (December 2026).

On the RTX 5070, BF16 GEMMs took 1.4–1.5 times as long as neighboring shapes when weight rows were spaced a multiple of 24 KiB apart. A partition map inferred from synthetic reads explains how concurrent requests can overload one of three memory partitions. Across 21 GPUs, strong resonance appeared on all 11 tested GDDR GPUs whose bus widths had a nontrivial odd factor and on none of the other 10.

In full-depth vLLM tests on the RTX PRO 4000, padding down-projection rows by 512 bytes increased estimated decode throughput by 9.0% for Qwen3-8B and 10.5% for Gemma-7B (geometric means over batch sizes 2, 4, 8, and 16). Gemma-7B's timed prompts lacked the beginning-of-sequence token and produced degenerate text in both layouts. The same padding increased Qwen3-4B's step time by 1.6–1.8%.

## [Custom GPU Operators: From CUDA Kernel Development to Operator Fusion in PyTorch](URP_Customized_GPU_Operations_Report.pdf)

Undergraduate Research Program semester report, Fall 2025 (revised November 2026). Advisor: Prof. Liu Liu.

On an RTX 5070, fusing five eager PyTorch operations into one CUDA kernel left the latency of a standalone gate essentially unchanged. Applying the gate in the matrix multiplication epilogue eliminated a 4 MiB intermediate tensor and reduced mean latency by 3.8% in one benchmark run. Code: [RPI-UGRA-GPU-customized-operation](https://github.com/FrodoLFX/RPI-UGRA-GPU-customized-operation).
