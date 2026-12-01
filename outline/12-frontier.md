@ Part XII — Frontier Topics

# megakernels | Megakernels
> One persistent kernel for a whole forward pass: why it helps and what it costs.
## what | What a Megakernel Is
- On-GPU instruction scheduler
- Task graph of operations
## why | Why It Helps
- No launch overhead or inter-kernel bubbles
- Overlap of layer n+1 loads with layer n compute
- Low-batch decode latency
## how | How It Is Built
- On-GPU interpreter
- Counters and semaphores for dependencies
- Paged shared memory allocation
## examples | Examples [verify]
- Hazy Research Llama megakernel
- Mirage Persistent Kernel
## problems | Problems
- One register/shared memory budget for all ops
- Per-op tuning, debugging and profiling are hard
- Model-specific; TP and batching interactions; compile time
## alternatives | Alternatives and Middle Ground
- CUDA graphs + PDL
- Compiler fusion
- Partial megakernels

# determinism | Determinism and Numerics in Production
> Getting the same answer twice, and finding out why you did not.
## sources | Sources of Non-Determinism
- Split-K, atomics, reduction order
- Batch-size-dependent kernel choice
## batch-invariance | Batch-Invariant Kernels
- Design
- Why they matter for RL and evals
## nan-hunting | NaN and Inf Hunting
- Overflow in low precision
- Tools and techniques

# portability | Portability and What Comes Next
> Beyond one vendor and one generation.
## hip | HIP and ROCm in Brief
- Mapping CUDA concepts to AMD GPUs
## portable-layers | Portable Layers
- Triton and TileLang across vendors
## staying-current | Staying Current
- PTX ISA release notes
- CUTLASS changelogs and other sources
