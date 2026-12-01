@ Part XI — CUDA Inside Inference Engines

# inference | Anatomy of an LLM Inference Step
> Where the time goes when a model serves tokens.
## regimes | Prefill vs Decode
- Compute-bound vs memory/launch-bound
- Arithmetic intensity vs batch size
## features | Batching and KV Cache
- Continuous batching
- Paged KV cache, prefix caching, chunked prefill
- Speculative decoding
## profile-step | Profiling One Decode Step End-to-End
- Where every microsecond goes

# vllm | vLLM for Kernel Engineers
> A map of the vLLM source for people who write kernels. Pin a commit. [verify paths]
## repo-map | Repository Map [verify]
- csrc/: attention, cache, quantization, MoE, custom all-reduce
- vllm/_custom_ops.py
- vllm/model_executor/layers/
- vllm/v1/attention/backends/
## registration | Op Registration and Dispatch
- TORCH_LIBRARY registration
- The CustomOp class
- Platform dispatch
## compile-graphs | torch.compile and CUDA Graphs in vLLM
- Fusion passes
- Graph capture modes
## libraries | Kernel Libraries vLLM Uses
- FlashInfer, FlashAttention, CUTLASS, DeepGEMM, Marlin

# sglang | SGLang for Kernel Engineers
> A map of the SGLang source and how it differs from vLLM. [verify paths]
## repo-map | Repository Map [verify]
- sgl-kernel/ (csrc/)
- python/sglang/srt/layers/
## attention-backends | Attention Backends
- FlashInfer, Triton, FA3, FlashMLA, TRT-LLM kernels
## runtime | Radix Cache and Overlap Scheduler
- What they need from kernels
## vs-vllm | Differences From vLLM
- Kernel integration style

# new-kernel | Adding a New Kernel End-to-End
> From a kernel file to a measured speedup in a serving engine.
## write | Write the Kernel
- CUDA, Triton or CuTe DSL
## bind | Bind as a PyTorch Custom Op
- torch.library registration
- Fake/meta implementation for torch.compile
- torch.library.opcheck
## build | Build
- CMake / setup.py
- TORCH_CUDA_ARCH_LIST and arch-specific targets
## test | Correctness Tests
- Reference comparison and tolerances per dtype
- Edge shapes and fuzzing
## bench | Microbenchmarks on Real Shapes
- Collecting the model's shape distribution
## integrate | Integrate Into vLLM or SGLang
- CustomOp or backend
- CUDA-graph safety
## e2e | End-to-End Validation
- Accuracy: lm-eval, GSM8K
- Serving benchmark
- nsys profile

# model-bringup | Bringing Up a New Model
> Making a new architecture run fast and correct in a serving engine.
## structure | Model File Structure
- Layers, weight loading, registry
- Out-of-tree plugins
## sharding | Weight Loading and Tensor Parallel Sharding
- Sharding rules
## kernel-mapping | Mapping Layers to Fused Ops
- Reusing existing kernels
- Finding the missing kernel
## validation | Validating Against HF Transformers
- Logit comparison
- Debugging numerics drift
## compatibility | CUDA Graph and torch.compile Compatibility
- Checklist

# hf-kernels | Hugging Face Kernels Hub
> Distributing and loading pre-built kernels. [verify API]
## library | The kernels Library [verify]
- get_kernel and versioning
## builder | kernel-builder [verify]
- Reproducible builds across torch/CUDA versions
## transformers | Layer Mapping in Transformers [verify]
- kernelize
## publish | Publishing Your Own Kernel
- Steps
## tradeoffs | Benefits and Limits
- No local build problems, shared kernels
- ABI matrix, trust, debugging
