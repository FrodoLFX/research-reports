# Research reports

Fangxin (Felix) Liu, Rensselaer Polytechnic Institute

## [Memory-Partition Resonance in LLM Decoding on GDDR GPUs: A Measured Address Map and a Minimal-Cost Fix](Memory_Partition_Resonance_Tech_Report.pdf)

Independent research project, Oct.–Nov. 2026. Technical report, version 0.2 (draft).

On an NVIDIA RTX 5070, BF16 linear layers whose weight rows lie a multiple of 24 KiB apart run 1.4–1.5× slower than the bandwidth floor during LLM decoding. Per-partition counters trace this to an undocumented address map that stripes each 16 KiB block over two of the three memory partitions. Padding each row by 512 bytes removes the slowdown and makes vLLM decoding steps 8–12% faster for reduced-depth Gemma-7B and Qwen3-8B at batch sizes 2–16. Across 21 GPUs, the effect appears on all 11 GDDR GPUs whose bus width has an odd factor and on none of the other 10.

## [Customized GPU Operations: From CUDA Kernels to a Fused PyTorch Operator](URP_Customized_GPU_Operations_Report.pdf)

Undergraduate Research Program semester report, Fall 2025 (revised November 2026). Advisor: Prof. Liu Liu.

CUDA kernels on an RTX 5070, a PyTorch C++/CUDA extension that fuses five kernels, and a fused matmul–gate epilogue following CATS that avoids writing a 4 MiB intermediate tensor. Code: [RPI-UGRA-GPU-customized-operation](https://github.com/FrodoLFX/RPI-UGRA-GPU-customized-operation).
