@ Part II — The Toolchain

# compilation | The Compilation Stack
> From .cu source to SASS on the GPU, and how to read what the compiler made.
## pipeline | nvcc, PTX, ptxas and SASS
- Host and device compilation paths
- PTX as a virtual ISA, SASS as the real one
- fatbin and cubin contents
- nvcc -keep and --dryrun: see every step
## targets | Architecture Targets
- sm_XX vs compute_XX
- Arch-specific targets (sm_90a, sm_100a) and what they lock you into
- Family targets (sm_100f) [verify]
- JIT and forward compatibility
## reading-sass | Reading SASS
- cuobjdump, nvdisasm, Compiler Explorer
- Spotting vectorized loads (LDG.E.128), spills (STL/LDL), predication
- Tensor core instructions: HMMA, HGMMA, UTC* [verify]
- Control codes and stall counts
## inline-ptx | Inline PTX
- Syntax and constraints
- When inline PTX is justified
- Keeping it portable across architectures
## runtime-compilation | Runtime Compilation
- NVRTC and nvJitLink
- How Triton, CuTe DSL and JIT libraries load code
- Lazy module loading
## clang-cuda | clang as a CUDA Compiler
- Differences from nvcc
- When to use it

# compiler-options | Compiler Options and Code-Generation Control
> Each flag: what it changes in the SASS, a measured effect, and the risk.
## targets-flags | -arch, -gencode and -code
- PTX vs SASS in the fatbin
- Build time vs JIT time trade-off
- Typical flag sets for H100/B200/RTX 50
## optimization-levels | Optimization Levels and Debug Info
- Host -O3 vs device -Xptxas -O3
- -G and its large cost
- -lineinfo: free source correlation for profiling
## fast-math | Fast Math, Split Into Its Parts
- -ftz, -prec-div, -prec-sqrt, -fmad
- Effect on accuracy and on parity tests (Ch. 14)
- Intrinsics instead of global flags
## registers-occupancy | Registers and Occupancy Controls
- -maxrregcount
- __launch_bounds__(maxThreads, minBlocks, maxBlocksPerCluster)
- __maxnreg__ [verify]
- -Xptxas -v, --resource-usage, -warn-spills, -warn-lmem-usage
## caching-flags | Caching Flags
- -Xptxas -dlcm=ca|cg
- Per-load cache operators instead of global flags
## aliasing | Aliasing and __restrict__
- How __restrict__ enables read-only loads and reordering
- Measured effect on a memory-bound kernel
## separate-compilation | Separate Compilation and Device LTO
- -rdc=true and its runtime cost
- -dlto to recover performance
## build-speed | Build Speed
- --threads, --split-compile
- TORCH_CUDA_ARCH_LIST, ccache
- Keeping CUTLASS builds fast
## source-hints | Source-Level Hints
- #pragma unroll, __forceinline__, __noinline__
- __builtin_assume, __builtin_expect, __builtin_assume_aligned
- __ldg and cache-hint intrinsics
## other-frontends | Equivalent Knobs in Triton and PyTorch Extensions
- Triton: num_warps, num_stages, maxnreg, env flags
- PyTorch extensions: extra_cuda_cflags
## flag-sets | A Release Build and a Profiling Build
- The flag set used for this book's code
- How to verify a flag did what you expected
