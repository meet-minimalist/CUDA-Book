@ Part VIII — Modern Kernel Design

# warp-specialization | Asynchronous Pipelines and Warp Specialization
> The structure of modern high-performance kernels on Hopper and Blackwell.
## producer-consumer | Producer and Consumer Warps
- Roles and synchronization
- setmaxnreg register reallocation
## schedules | Cooperative vs Ping-Pong Schedules
- How each one overlaps work
- When to choose which
## pipeline-depth | Pipeline Depth vs Shared Memory Budget
- Choosing stage count
## epilogue | Epilogue Fusion
- Bias, activation, quantization, residual
- Overlapping epilogue with the next mainloop
## schedulers | Persistent Tile Schedulers
- Tile order, stream-K

# flash-attention | Case Study: FlashAttention 1 to 4
> The most important kernel of the decade, step by step.
## online-softmax | Online Softmax and the IO-Aware Argument
- The algorithm
- Measured HBM traffic: naive vs fused
## fa2 | FlashAttention-2: Work Partitioning
- Parallelism over sequence
- Reduced non-matmul FLOPs
## fa3 | FlashAttention-3 on Hopper
- Warp specialization
- Ping-pong softmax/GEMM overlap
- FP8 attention
## fa4 | FlashAttention-4 on Blackwell [verify]
- TMEM use
- Software exp2 emulation
- Conditional rescaling
## decode | Decode Attention
- FlashDecoding split-KV
- Paged KV cache
- GQA/MQA packing
## mla-sparse | MLA, Sliding Window and Sparse Attention
- FlashMLA
- Sliding window and sparse patterns
## three-ways | Built Three Ways: CUDA, Triton, CuTe DSL
- Simplified versions and a comparison

# kernels | Other Kernel Case Studies
> Kernels that matter in real models, each with a profile and an optimized version.
## norms | Fused Residual + RMSNorm (+ Quantize)
- Memory-bound design
- Fusion gains
## rope-softmax | RoPE and Softmax
- Vectorization and fusion
## sampling | Sampling Without a Full Sort
- Top-k, top-p
- The FlashInfer approach
## gemv | GEMV and Small-M GEMM for Decode
- Why GEMM kernels fail at M=1
- Split-K and weight-streaming designs
## moe | Mixture of Experts
- Routing and token permutation
- Grouped GEMM
- Fused MoE in vLLM, DeepGEMM
## allreduce-norm | All-Reduce + Norm Fusion
- Fusing communication with compute
## scans | Scans and Recurrences
- Mamba selective scan
- causal-conv1d
- Linear attention
