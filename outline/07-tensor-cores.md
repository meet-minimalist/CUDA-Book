@ Part VII — Tensor Cores and Low Precision

# tensor-cores | Tensor Cores Across Generations
> From warp-level mma.sync to single-thread tcgen05.
## mma-sync | Warp-Level MMA: mma.sync
- Shapes, fragments, ldmatrix
- Throughput per dtype
## wgmma | Warpgroup MMA: wgmma
- Asynchronous issue and wait
- Shared memory descriptors
## tcgen05 | Blackwell MMA: tcgen05
- Single-thread issue
- TMEM accumulators
- 2-CTA MMA
## consumer | Consumer Blackwell (sm_120) [verify]
- Extended mma.sync, no TMEM
- Porting implications
## throughput-tables | Throughput Tables
- Peak per dtype per architecture
- Achieved vs peak in practice
## sparsity | 2:4 Structured Sparsity
- How it works
- When it really helps

# async-data | Feeding Tensor Cores: TMA, Barriers, Clusters
> The asynchronous data path that keeps tensor cores busy.
## tma | The Tensor Memory Accelerator
- Tensor maps and box sizes
- Swizzle modes
- TMA store and reduce, im2col mode
## multicast | TMA Multicast
- Sharing loads across a cluster
## mbarriers | mbarriers
- Arrive, expect-tx, wait
- Phase bits
## proxies | Async Proxy and Fences
- Generic vs async proxy
- fence.proxy.async
## clusters | Clusters and Distributed Shared Memory in Practice
- Patterns that win
- Patterns that do not

# numerics | Number Formats and Quantization
> Low-precision formats, scaling schemes and when each one pays off.
## formats | The Formats
- FP16, BF16, TF32
- FP8 E4M3/E5M2, FP6, FP4 E2M1
- INT8, INT4
## scaling | Scaling Strategies
- Per-tensor, per-channel, per-token
- Block-wise 1×128 and 128×128 (DeepSeek-V3 style)
## mx-nvfp4 | MX Formats vs NVFP4
- OCP MXFP8/6/4: E8M0 scale per 32 elements
- NVFP4: E4M3 scale per 16 elements + FP32 tensor scale
- Accuracy and hardware cost
## block-scaled-mma | Block-Scaled MMA on Blackwell
- Scale factor layouts
- Conversion instructions
## training | Low Precision in Training
- FP8 training recipes
- Stochastic rounding for FP4 training
## weight-only | Weight-Only vs Activation Quantization
- W4A16 (Marlin, Machete), W8A8, W4A4
- When FP4 helps (prefill, training) and when not (memory-bound decode)
## quantize-kernel | Writing a Fused Quantize-and-Pack Kernel
- Kernel design
- Testing tolerances per format

# blackwell | Blackwell Instructions: When to Use and When Not
> A decision guide for new instructions, with measured gains and costs.
## porting-hopper | Porting Hopper Kernels to Blackwell
- wgmma → tcgen05
- What carries over and what does not
## two-cta | 2-CTA MMA
- Bandwidth savings
- Scheduling constraints
## tmem-costs | TMEM Costs and Epilogue Design
- Allocation, load and store costs
- Epilogues through TMEM
## clc-vs-persistent | CLC vs Classic Persistent Kernels
- Measured comparison
## fp4-mma | Block-Scaled FP4/FP6/FP8 MMA
- Practical throughput
## portability | Portability: sm_100a vs sm_103a vs sm_120 [verify]
- Feature matrix
- Build strategy for several targets
## decision-table | Decision Table
- Feature → typical speedup → complexity → use or avoid
