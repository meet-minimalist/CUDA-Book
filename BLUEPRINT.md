# CUDA for Performance Engineers — Book Blueprint

**Audience:** intermediate to advanced engineers who already write CUDA or Triton. No "what is a thread" chapter.
**Format:** site layout from the Algorithmica / HPC book (https://en.algorithmica.org/hpc/); writing style from the *Hardware-Aware Performance Optimizations* draft chapter (*Systems for Machine Learning*): first-principles explanations, worked numeric examples, code walked through line by line, practice problems with solutions. Each claim is also measured on real hardware. See STYLE_GUIDE.md.
**Pinned stack (state it on the front page and update it per edition):** CUDA 13.x, Hopper `sm_90a`, Blackwell datacenter `sm_100a`/`sm_103a`, Blackwell consumer `sm_120`, PyTorch 2.9+, Triton 3.5+, CUTLASS 4.x, a pinned vLLM and SGLang commit.

> Items marked **[verify]** change fast (new instructions, repository paths, library APIs, flag names). Check each one against the current docs or source before you write that section.

---

## 0. Repository layout (mirrors `algorithmica/content/english/hpc`)

```
content/english/cuda/
  _index.md                 # front page: preface + full ToC (like hpc/_index.md)
  evolution/
    _index.md               # chapter intro, frontmatter: title, weight
    fermi-to-pascal.md
    ...
  architecture/
  hierarchy/
  ...
  appendix/
code/                       # separate repo or folder, like sslotin/scmm-code
  ch13-gemm/  ch15-port/  ch24-clinic/  ch30-flash-attention/ ...
bench/                      # one harness used by every chapter (see Ch. 20)
```

Each section uses the same shape: **problem → toy example → formula → naive code and its cost → better code walked through line by line → measurement → profiler evidence → practice problem.** Each chapter ends with a summary and references. Details: STYLE_GUIDE.md.
Use callout boxes for **Tip** (hidden tricks), **Arch note** (Hopper vs Blackwell vs consumer differences) and **Trap** (common wrong beliefs).

---

## Part I — The Machine

### 1. Fifteen Years of GPU Architecture (`evolution/`)
One section per generation. For each one: what changed, *why* it changed, and what it did to the way we write kernels.
- **Fermi (2010):** first real cache hierarchy (L1/L2), ECC, unified address space, IEEE FMA — "GPU computing" becomes serious
- **Kepler (2012):** warp shuffle, Hyper-Q (many hardware queues), dynamic parallelism, read-only data cache
- **Maxwell (2014):** shared memory split from L1, power efficiency, smaller SM partitions
- **Pascal (2016):** HBM2, NVLink 1, page-faulting Unified Memory, fast FP16 (P100)
- **Volta (2017):** tensor cores, independent thread scheduling, merged L1/shared memory, NVLink 2
- **Turing (2018):** INT8/INT4 tensor cores, uniform datapath, RT cores (consumer)
- **Ampere (2020):** TF32, BF16, 2:4 sparsity, `cp.async`, MIG, large L2
- **Ada (2022):** FP8 on consumer parts, very large L2
- **Hopper (2022):** TMA, `wgmma`, thread block clusters, distributed shared memory, FP8 Transformer Engine, NVLink 4 + NVSwitch
- **Blackwell (2024–25):** `tcgen05`, Tensor Memory, 2-CTA MMA, FP4/FP6, dual-die, NVL72, Cluster Launch Control
- **What is announced next (Rubin):** keep short, mark **[verify]**
- **The trends behind it all** (closing section): (1) work moves from threads to dedicated async engines (copy → TMA, MMA → async MMA); (2) tiles grow (warp → warpgroup → CTA pair); (3) precision falls (FP32 → FP16 → FP8 → FP4); (4) compute grows faster than bandwidth, so arithmetic intensity requirements rise every generation — plot FLOP/byte per generation
- Table: SM count, clocks, smem/L1, L2, register file, HBM BW, peak FLOP/s per dtype, NVLink BW per generation

### 2. GPU Architecture for Kernel Engineers (`architecture/`)
- SM anatomy: 4 sub-partitions, warp schedulers, dispatch, register file banks, LD/ST, SFU, tensor cores, uniform datapath (uniform registers, `UR*` in SASS)
- GPC/TPC/SM layout and why it matters (clusters are scheduled inside one GPC)
- Consumer vs datacenter: `sm_120` (RTX 50 / RTX PRO) is *not* `sm_100`. No tcgen05/TMEM. Different FP64 and smem budgets **[verify]**
- Clocks, power and thermals: boost vs base, power capping, why your benchmark number moves 15%
- Speed-of-light sheet: how to compute peak FLOP/s and bytes/s per dtype for H100/H200/B200/B300/RTX 5090

### 3. The GPU Memory Hierarchy (`hierarchy/`)
Every number in this chapter is measured with microbenchmarks in the book (pointer chasing for latency, streaming kernels for bandwidth).
- Registers: size, bank conflicts in the register file, reuse cache
- L1 / shared memory: unified storage, carveout, latency, bandwidth per SM
- Tensor Memory (Blackwell): what it is, who can access it, size
- Distributed shared memory: SM-to-SM traffic inside a cluster, latency vs L2
- L2: partitions, the "near" and "far" halves (and the second die on B200), L2 hit latency per partition, L2 bandwidth, compression **[verify]**
- HBM: channels, achieved vs theoretical bandwidth, why you never reach 100%
- Host memory and links: PCIe, NVLink-C2C (Grace), peer GPU memory over NVLink
- Constant, texture/read-only paths: when they still matter
- TLBs and page sizes: why random access over a large range is slower than expected
- Summary card: latency and bandwidth for each level, per architecture

### 4. The Execution Model, In Depth (`execution/`)
- Grid → cluster → block → warp → thread; what is real in hardware and what is only an abstraction
- Warp scheduling, issue slots, scoreboard, stall reasons (preview of Ch. 22)
- Independent thread scheduling, divergence and reconvergence; why `__syncwarp` exists
- Block scheduler: how CTAs map to SMs, launch order, **waves and wave quantization** (tail effect)
- Occupancy: register / smem / block-count limits; why high occupancy is not the goal (Volkov's "better performance at lower occupancy")
- Latency hiding with Little's law: how many bytes in flight you need to saturate HBM
- Instruction latency and throughput tables (micro-benchmarked, not copied from marketing)

---

## Part II — The Toolchain

### 5. The Compilation Stack (`compilation/`)
- nvcc → PTX → ptxas → SASS → fatbin/cubin; JIT and the PTX compatibility story
- Arch targets: `sm_90` vs `sm_90a` (arch-specific), the family `f` targets (e.g. `sm_100f`) **[verify]**; what "a" features lock you into
- Read SASS: `cuobjdump -sass`, `nvdisasm`, Compiler Explorer; how to spot `LDG.E.128`, spills (`STL/LDL`), predication, `HMMA`/`HGMMA`/`UTC*` instructions
- `nvcc -keep` / `--dryrun`: see every intermediate file and every sub-command
- Inline PTX and when it is justified
- NVRTC and runtime compilation (how Triton/CuTe DSL/JIT libraries load code); lazy module loading
- clang as a CUDA compiler: when and why

### 6. Compiler Options and Code-Generation Control (`compiler-options/`)
For each option: what it changes in the SASS, a measured effect, and the risk.
- **Targets:** `-arch`, `-gencode`, `-code`, PTX vs SASS in the fatbin, build-time vs JIT-time trade-off
- **Optimization levels:** host `-O3` vs device `-Xptxas -O3`; `-G` (device debug) and its huge cost; `-lineinfo` (free for profiling)
- **Math:** `--use_fast_math` split into its parts — `-ftz`, `-prec-div`, `-prec-sqrt`, `-fmad`; effect on accuracy and parity tests (link to Ch. 14)
- **Registers and occupancy:** `-maxrregcount`, `__launch_bounds__(maxThreads, minBlocks, maxBlocksPerCluster)`, `__maxnreg__` **[verify]**, `-Xptxas -v`, `--resource-usage`, `-Xptxas -warn-spills`
- **Caching:** `-Xptxas -dlcm=ca|cg` (global loads through L1 or not)
- **Aliasing:** `__restrict__`, `-restrict`; how it enables `LDG.CONSTANT` and reordering
- **Separate compilation:** `-rdc=true` and its runtime cost; device LTO (`-dlto`) to get it back
- **Build speed:** `--threads`, `--split-compile`, `TORCH_CUDA_ARCH_LIST`, ccache
- **Source-level hints:** `#pragma unroll`, `__builtin_assume`, `__builtin_expect`, `__forceinline__`, `__noinline__`, `__ldg`, `__builtin_assume_aligned`
- **Default stream:** `--default-stream per-thread`
- **Diagnostics:** `-Xptxas -warn-lmem-usage`, `#pragma nv_diag_*`
- Equivalents in Triton (`num_warps`, `num_stages`, `maxnreg`, env flags) and in PyTorch extensions (`extra_cuda_cflags`)
- A "release build" flag set and a "profiling build" flag set for the book's code

---

## Part III — Classic CUDA, Done Properly

### 7. Memory Access Patterns (`memory/`)
- Coalescing at the level of 32-byte sectors, not "cache lines"
- Vectorized access (128-bit; 256-bit loads on sm_100+ **[verify]**) and alignment
- Shared memory banks, conflicts, padding vs **swizzling** (XOR layouts — leads into CuTe)
- `cp.async` (Ampere) multistage pipelines
- Cache control: `ld.global.nc`, L1::no_allocate, evict_first/evict_last hints, L2 access policy window and persisting L2
- Data layout: AoS vs SoA vs AoSoA, padding and pitch
- Host memory: pageable vs pinned, zero-copy, Unified Memory + prefetch + advice, HMM/ATS on Grace-Hopper/Grace-Blackwell (coherent C2C)
- Stream-ordered allocator (`cudaMallocAsync`, mempools) and how PyTorch's caching allocator differs

### 8. The CUDA Memory Model (`memory-model/`)
The *consistency* model, not the hierarchy.
- Why a GPU memory model exists: weak ordering, caches that are not coherent at every level
- Scopes: thread, CTA, cluster, GPU, system — and what each one costs
- Relaxed, acquire, release, `volatile` (and why `volatile` is the wrong tool)
- Fences: `__threadfence_block`, `__threadfence`, `__threadfence_system`, `fence.proxy.async` for TMA/tensor-core proxies
- `cuda::atomic_ref`, `cuda::barrier`, `cuda::pipeline`, mbarriers
- Patterns: producer/consumer flags, inter-block communication, "last block" reductions, GPU↔CPU signalling
- Bugs you will see: missing fence, flag set before data visible, deadlocks from non-co-resident blocks

### 9. Warp-Level and Cooperative Programming (`cooperative/`)
- Shuffles, votes, `match`, `redux.sync`; warp reductions and scans
- Cooperative groups, grid sync and its costs
- Atomics: `red` vs `atom`, contention, hierarchical atomics, float atomics and non-determinism
- CUB block/warp primitives: use them instead of rewriting them

### 10. Compute Throughput (`compute/`)
- ILP vs TLP, FMA, dependent chains
- Fast-math intrinsics, denormals, `exp2` tricks, integer division by constants
- Unrolling, predication, register pressure trade-offs, spill analysis
- Mixed precision on CUDA cores: packed `half2`/`bf162` arithmetic

### 11. Parallel Patterns (`patterns/`)
The building blocks you need when you port serial code (Part IV).
- Map, reduce (tree, warp-shuffle, two-pass vs single-pass)
- Scan (Blelloch, decoupled look-back), stream compaction, filtering
- Histogram (privatization), scatter/gather, segmented operations
- Sort (radix, merge — use CUB), top-k
- Stencils and halo exchange in shared memory
- Sparse: SpMV formats (CSR, ELL, blocked), load balancing for irregular work
- Graph traversal: frontier-based BFS

### 12. Kernel Optimization Playbook: Utilization and Data Movement (`optimization/`)
A systematic method, with the metric that proves each problem.
- **Warp utilization**
  - Active vs eligible vs issued warps; issue-slot utilization
  - Warp execution efficiency: threads that are predicated off or diverged (`smsp__thread_inst_executed_per_inst_executed`)
  - Partial warps at block/tile edges; launch configuration that wastes lanes
  - Sub-partition imbalance (warps not divisible by 4 per SM)
- **SM utilization**
  - Load imbalance across SMs, tail waves, SMs idle while one long block finishes
  - Persistent kernels and dynamic work distribution as the fix
- **Data movement across SMs and the chip**
  - How much traffic goes SM ↔ L2 ↔ HBM: measure bytes per level (`lts__t_bytes`, `dram__bytes`) and compare to the minimum the algorithm needs
  - L2 reuse between SMs: tile rasterization and block order; why neighbouring CTAs should share inputs
  - Far-L2 / cross-die traffic on B200 and how block placement affects it **[verify]**
  - SM-to-SM transfer with distributed shared memory and TMA multicast instead of re-reading from L2
  - Atomics and reductions in L2: contention hot spots
- **Arithmetic intensity**: roofline position, and the moves that change it (fusion, tiling, recomputation, lower precision)
- **The order of work:** bound type (memory/compute/latency/launch) → biggest stall reason → fix → measure again
- Checklist page for the appendix

### 13. Case Study: GEMM From Scratch to Speed-of-Light (`gemm/`) — *running example*
Each step: code, measured TFLOP/s, % of cuBLAS, what ncu says changed.
1. Naive → smem tiling → register tiling → vectorized loads
2. Double/multi-buffering with `cp.async`
3. Tensor cores via `mma.sync` + `ldmatrix` + swizzled smem
4. Hopper: TMA + `wgmma` + mbarriers + warp specialization
5. Blackwell: `tcgen05.mma` + TMEM + 2-CTA MMA + CLC persistent scheduler
6. Tile rasterization / swizzled block order for L2 reuse; split-K and stream-K
7. Same GEMM in Triton and CuTe DSL — lines of code vs performance

---

## Part IV — From CPU Code to CUDA

### 14. A Porting Method: Parity First, Then Speed (`porting/`)
The method: **(1) numerical parity → (2) port part by part → (3) optimize the bottlenecks.**
- **Step 0 — Understand the CPU code**
  - Profile the CPU version (perf, VTune, py-spy) and find the hot loops
  - Find the parallelism: loop-carried dependencies, reductions, recurrences, irregular outputs
  - Decide what *not* to port (small, serial, control-heavy parts)
- **Step 1 — Build the parity harness before any CUDA**
  - Freeze the CPU version as the reference; save golden inputs/outputs from real data
  - Fixed seeds; make the CPU code deterministic first
  - Comparison rules: absolute/relative tolerance, ULP distance, per-dtype tolerances; why bit-exact parity is usually impossible (reassociation in reductions, FMA contraction, fast-math, different `exp`/`log` implementations)
  - Make parity *possible*: build CPU reference with `-ffp-contract=off` or compare against a high-precision (FP64) reference
- **Step 2 — Port part by part**
  - Port one function at a time; keep a CPU/GPU switch per function and compare at every boundary
  - Start with Unified Memory for simplicity, move to explicit memory later
  - First GPU version can be slow: one thread per output element, no shared memory
  - Restructure data: AoS → SoA, pointers-of-pointers → flat arrays, recursion → iteration/explicit stack, dynamic allocation → preallocated buffers
  - Replace serial idioms with parallel patterns (Ch. 11): accumulators → reductions, `push_back` → scan + compaction, sort → CUB
  - Use libraries first: Thrust, CUB, cuBLAS, cuFFT, cuSPARSE, cuRAND
  - Stepping stones: C++ standard parallelism (`nvc++ -stdpar`), OpenACC, CuPy/Numba for Python code
  - Run `compute-sanitizer` at every step (races, out-of-bounds, uninitialized memory)
- **Step 3 — Optimize bottlenecks**
  - Profile end-to-end with Nsight Systems: transfers and syncs usually dominate first
  - Keep data on the GPU across functions; fuse kernels; overlap with streams
  - Then per-kernel work with Nsight Compute (Part VI) and the playbook (Ch. 12)
  - Keep the parity harness in CI — every optimization must pass it
- Common traps: different float results that look like bugs, race conditions that pass small tests, timing without synchronization, porting the CPU algorithm when a different algorithm suits the GPU better

### 15. Worked Port: A Serial Program to a Fast CUDA Program (`porting-example/`)
Take one realistic serial program (for example an N-body / particle simulation, an image pipeline, or a tokenizer/BPE merge loop) through every step of Ch. 14, with the parity results and the speedup recorded at each step. Show the speedup curve: first port (often slower than CPU) → data kept on GPU → fused → optimized.

---

## Part V — Concurrency and the Runtime

### 16. Streams and Events (`streams/`)
- Legacy vs per-thread default stream, implicit synchronization traps
- Copy engines and copy/compute overlap; why pinned memory is required
- Stream priorities, events for timing and dependencies, host callbacks
- Hidden syncs in PyTorch (`.item()`, `.cpu()`, boolean masks); `torch.cuda.set_sync_debug_mode`

### 17. CUDA Graphs (`graphs/`)
- Capture vs explicit build, graph update, conditional nodes, device-side graph launch
- Memory in graphs, static shapes, padding to capture sizes
- CUDA graphs in PyTorch and in vLLM/SGLang (piecewise vs full graph capture)
- Pitfalls: captured RNG, allocator pools, debugging inside graphs (`nsys --cuda-graph-trace=node`)

### 18. Launch Overhead, Dependent Launch and Persistent Kernels (`launch/`)
- Real launch latency measurement; CPU-bound vs GPU-bound regimes
- **Programmatic Dependent Launch (PDL)**: `griddepcontrol.wait/launch_dependents` and the launch attribute
- Persistent kernels and tile schedulers; Blackwell **Cluster Launch Control** (work stealing) **[verify]**
- Dynamic parallelism: what it costs and why few people use it

### 19. Runtime Knobs and GPU Sharing (`knobs/`)
- Shared memory carveout, opt-in for >48 KB dynamic smem, `cudaFuncSetAttribute`
- Cluster size limits and non-portable cluster sizes
- Lazy loading (`CUDA_MODULE_LOADING`), `CUDA_DEVICE_MAX_CONNECTIONS` (why Megatron sets it to 1)
- GPU sharing: time-slicing vs MPS vs MIG vs **green contexts** (SM partitioning) — use cases in inference (e.g. separate prefill/decode SMs)
- Operational knobs: persistence mode, clock locking (`nvidia-smi -lgc`), power limits, ECC, application clocks
- Full env-var table → Appendix D

---

## Part VI — Measuring

### 20. Benchmarking Methodology (`benchmarking/`)
- Warm-up, L2 flush between runs, clock locking, reporting medians and spread
- CUDA events vs `nvbench` vs `triton.testing.do_bench` — what each one measures
- Empirical roofline: measure your own peaks, plot kernels on it
- The book's shared bench harness (used in every chapter)

### 21. Nsight Systems (`nsight-systems/`)
- Timeline reading: CPU threads, CUDA API, kernels, memcpy, NVTX ranges, GPU metrics sampling
- Diagnosing: launch-bound workloads, CPU gaps, hidden syncs, comm not overlapping compute
- Python/PyTorch: NVTX via `torch.cuda.nvtx`, Python backtrace sampling
- Multi-process and multi-node runs, NCCL tracing, profiling a vLLM server under load

### 22. Nsight Compute (`nsight-compute/`)
- Sections walk-through: SOL, Launch Stats, Occupancy, Memory Workload Analysis (chart), Scheduler Stats, **Warp State Stats (every stall reason explained with a kernel that causes it)**, Source view with SASS ↔ source correlation, Instruction Stats
- Replay modes (kernel/application/range), `--set full`, `--clock-control`, metric naming (`sm__`, `dram__`, `lts__`…)
- Baselines and diffing two kernels; built-in rules and when they are wrong
- Profiling Triton, PyTorch and kernels inside CUDA graphs (`-k`, `--launch-skip`, NVTX filters)

### 23. Other Tools (`tools/`)
- PyTorch Profiler + Holistic Trace Analysis + Perfetto
- Triton Proton profiler
- CUPTI (build your own lightweight profiler), DCGM profiling metrics for production fleets
- `compute-sanitizer` (memcheck, racecheck, initcheck, synccheck), `cuda-gdb`
- Quick comparison table: which question → which tool

### 24. The Bottleneck Clinic (`clinic/`) — *worked cases*
Each case: **symptom → tool → metric that proves it → root cause → fix → before/after numbers.**
1. Uncoalesced transpose
2. Bank conflicts in a smem tile
3. Low occupancy from register pressure / spills
4. Wave quantization on a "small" GEMM
5. Low warp execution efficiency from divergence at tile edges
6. Launch-bound decode loop → CUDA graphs / fusion / PDL
7. Hidden host sync in a PyTorch training step
8. Pageable `memcpy` serializing the pipeline
9. Atomic contention in a histogram / scatter-add
10. L2 thrashing fixed by tile rasterization
11. Excess L2 ↔ SM traffic fixed with TMA multicast / DSMEM
12. Tensor cores idle because of layout/alignment/dtype
13. wgmma/tcgen05 pipeline bubbles (too few stages, wrong barrier usage)
14. NCCL all-reduce not overlapped
15. Power/thermal throttling misread as a kernel regression
16. Python/scheduler overhead in an inference server

---

## Part VII — Tensor Cores and Low Precision

### 25. Tensor Cores Across Generations (`tensor-cores/`)
- `mma.sync` (warp), `wgmma` (warpgroup, async, smem descriptors), `tcgen05` (single-thread issue, TMEM accumulators, 2-CTA)
- Supported shapes, operand layouts, throughput per dtype per architecture
- `sm_120` differences (extended `mma.sync`, no TMEM) **[verify]**
- Sparse tensor cores (2:4): when they really help

### 26. Feeding Tensor Cores: TMA, Barriers, Clusters (`async-data/`)
- TMA tensor maps, box sizes, swizzle modes, multicast across a cluster, TMA reduce/store, im2col mode
- mbarriers, transaction counts, phase bits; async-proxy fences
- Thread block clusters and distributed shared memory: patterns that actually win

### 27. Number Formats and Quantization (`numerics/`)
- FP16/BF16/TF32, FP8 (E4M3/E5M2), FP6, FP4 (E2M1), INT8/INT4
- Scaling: per-tensor, per-channel, per-token, block-wise (1×128 / 128×128, DeepSeek-V3 style)
- **MX formats** (OCP MXFP8/6/4: E8M0 scale per 32 elements) vs **NVFP4** (E4M3 scale per 16 elements + FP32 tensor scale) — accuracy and hardware cost
- Block-scaled MMA on Blackwell, conversion instructions, stochastic rounding for FP4 training
- Weight-only (W4A16: Marlin, Machete) vs W8A8 vs W4A4 — **when FP4 helps (compute-bound prefill/training) and when it does not (memory-bound decode, small batch)**
- Writing a fused quantize-and-pack kernel; testing tolerances per format

### 28. Blackwell Instructions: When to Use and When Not (`blackwell/`)
- `tcgen05.mma` vs (absent) `wgmma` on sm_100 — porting Hopper kernels
- 2-CTA (pair) MMA: bandwidth savings vs scheduling constraints
- TMEM allocate/load/store costs; epilogue design through TMEM
- Cluster Launch Control vs classic persistent kernels
- Block-scaled FP4/FP6/FP8 MMA; new `cvt` formats
- Portability matrix: `sm_100a` vs `sm_103a` (B300) vs `sm_120` — **[verify]**
- Decision table: feature → speedup in practice → complexity cost → use / avoid

---

## Part VIII — Modern Kernel Design

### 29. Asynchronous Pipelines and Warp Specialization (`warp-specialization/`)
- Producer/consumer warps, register reallocation (`setmaxnreg`)
- Cooperative vs ping-pong schedules; pipeline depth vs smem budget
- Epilogue fusion (bias, activation, quantize, residual) and epilogue/mainloop overlap
- Persistent tile schedulers, stream-K

### 30. Case Study: FlashAttention 1 → 4 (`flash-attention/`)
- Online softmax and the IO-aware argument (with measured HBM traffic)
- FA2 work partitioning; FA3 on Hopper (warp specialization, ping-pong softmax/GEMM overlap, FP8); FA4 on Blackwell (TMEM, software `exp2` emulation, conditional rescaling) **[verify]**
- Decode attention: FlashDecoding split-KV, paged KV cache, GQA/MQA packing
- MLA kernels (FlashMLA), sliding-window and sparse attention
- Build it three ways: raw CUDA (simplified), Triton, CuTe DSL — compare

### 31. Other Kernel Case Studies (`kernels/`)
- Fused residual + RMSNorm (+ quantize); RoPE; softmax
- Sampling: top-k/top-p without full sort (FlashInfer approach)
- GEMV and small-M GEMM for decode
- MoE: routing, token permutation, grouped GEMM, fused MoE (vLLM Triton `fused_moe`), DeepGEMM
- All-reduce + norm fusion
- Scans and recurrences: Mamba selective scan, causal-conv1d, linear attention

---

## Part IX — Kernel Languages and Libraries

### 32. Triton (`triton/`)
- Block-level model; compiler pipeline TTIR → TTGIR → LLVM → PTX; layouts (blocked, MMA, shared)
- `num_warps`, `num_stages`, autotuning (and its cost at startup), TMA descriptors, persistent kernels, warp specialization support **[verify]**
- Debugging: `TRITON_INTERPRET=1`, IR dumps, Proton
- Where Triton loses and why; **Gluon** as the lower-level escape hatch
- torch.compile / Inductor: Triton code you did not write — how to read it and override it

### 33. CUTLASS and CuTe (`cutlass/`)
- CuTe layout algebra: shape/stride, composition, complement, logical divide, swizzles
- Atoms (MMA/Copy), TiledMMA/TiledCopy
- CUTLASS 3.x hierarchy: collective mainloop, epilogue, kernel, tile scheduler; Epilogue Visitor Trees
- **CuTe DSL (Python, CUTLASS 4)**: same power, fast iteration, JIT
- Compile-time cost and how to manage it

### 34. cuTile and the CUDA Tile IR (`cutile/`) **[verify]**
- Tile programming model inside CUDA (CUDA 13.1+): what the compiler handles (tensor cores, TMA, layouts)
- cuTile Python vs Triton: very similar model, different owner and backend
- Current maturity, supported architectures, and when to choose it

### 35. Choosing a Tool (`landscape/`)
- Comparison table: raw CUDA/PTX · CUTLASS C++ · CuTe DSL · Triton · Gluon · cuTile · ThunderKittens · TileLang
  - axes: peak performance, productivity, access to new arch features, portability (AMD), compile time, debuggability, ecosystem use (vLLM/SGLang/PyTorch)
- Vendor libraries first: cuBLAS/cuBLASLt (epilogues, FP8/FP4 scaling, heuristics), cuDNN frontend (SDPA), CUB/Thrust, `cuda.core` / CUDA Python, nvmath-python
- Rule of thumb: when to write a kernel at all

---

## Part X — Multi-GPU

### 36. Topology and Interconnect (`interconnect/`)
- PCIe, NVLink generations, NVSwitch, NVL72 rack domain, InfiniBand/RoCE, GPUDirect RDMA/Storage
- `nvidia-smi topo -m`, NUMA and CPU affinity, C2C on Grace systems

### 37. Programming Multiple GPUs (`multi-gpu/`)
- P2P, IPC handles, VMM APIs (`cuMemCreate`/`cuMemMap`), multicast objects
- NCCL: algorithms (ring/tree/NVLS), protocols (LL/LL128/Simple), key env vars, debugging hangs
- NVSHMEM and device-initiated communication
- PyTorch SymmetricMemory; custom all-reduce (one-shot / two-shot, vLLM's custom all-reduce)
- `multimem` PTX instructions (NVLink SHARP in-switch reduction)

### 38. Parallelism and Overlap (`parallelism/`)
- TP, PP, DP/FSDP, EP (all-to-all, DeepEP normal vs low-latency modes), context/sequence parallelism, ring attention
- Compute–communication overlap: async TP, fused GEMM + collective kernels
- Disaggregated prefill/decode and KV-cache transfer (NIXL)

---

## Part XI — CUDA Inside Inference Engines

### 39. Anatomy of an LLM Inference Step (`inference/`)
- Prefill (compute-bound) vs decode (memory/launch-bound); arithmetic intensity vs batch size
- Continuous batching, paged KV cache, prefix caching, chunked prefill, speculative decoding
- Profile one vLLM decode step end-to-end: where every microsecond goes

### 40. vLLM for Kernel Engineers (`vllm/`) — pin a commit **[verify paths]**
- Repo map: `csrc/` (attention, cache, quantization, MoE, custom all-reduce), `vllm/_custom_ops.py`, `vllm/model_executor/layers/` (linear, quantization, `fused_moe`), `vllm/v1/attention/backends/` (FlashAttention, FlashInfer, Triton, FlashMLA…)
- Op registration (`TORCH_LIBRARY`), the `CustomOp` dispatch class, platform dispatch
- torch.compile integration, fusion passes, CUDA graph capture modes
- Kernel libraries vLLM pulls in: FlashInfer, FlashAttention, CUTLASS, DeepGEMM, Marlin

### 41. SGLang for Kernel Engineers (`sglang/`) **[verify paths]**
- `sgl-kernel/` package (`csrc/`), `python/sglang/srt/layers/`, attention backends (FlashInfer, Triton, FA3, FlashMLA, TRT-LLM kernels)
- Radix cache, overlap scheduler; differences from vLLM in kernel integration

### 42. Adding a New Kernel End-to-End (`new-kernel/`)
1. Write the kernel (CUDA / Triton / CuTe DSL)
2. Bind as a PyTorch custom op; add fake/meta implementation for torch.compile; run `torch.library.opcheck`
3. Build: CMake/setup.py, `TORCH_CUDA_ARCH_LIST`, arch-specific targets, build time control
4. Correctness tests vs reference with tolerances per dtype; edge shapes; fuzzing (same parity ideas as Ch. 14)
5. Microbenchmarks over the real shape distribution of the model
6. Integrate into vLLM/SGLang (CustomOp or backend), CUDA-graph safe
7. End-to-end: accuracy (lm-eval, GSM8K) + serving benchmark (`vllm bench serve`) + nsys profile

### 43. Bringing Up a New Model (`model-bringup/`)
- Model file structure, weight loading and sharding (TP), registry and out-of-tree plugins
- Map layers to existing fused ops; find the missing kernel; add it (Ch. 42)
- Validate logits against HF Transformers; numerics drift debugging
- CUDA graph and torch.compile compatibility checklist

### 44. Hugging Face Kernels Hub (`hf-kernels/`) **[verify API]**
- The `kernels` library: `get_kernel(...)` loads pre-built, versioned kernels from the Hub
- `kernel-builder`: reproducible builds across torch/CUDA versions (Nix-based)
- Layer mapping / `kernelize` in Transformers; publishing your own kernel
- Benefits (no local build hell, shared optimized kernels) and limits (ABI matrix, trust, debug)

---

## Part XII — Frontier Topics

### 45. Megakernels (`megakernels/`)
- What: a whole forward pass (or large part) in one persistent kernel with an on-GPU instruction scheduler
- Why it helps: removes launch overhead and inter-kernel bubbles; overlaps loads of layer *n+1* with compute of layer *n*; best for low-batch decode latency
- How: task graph, on-GPU interpreter, counters/semaphores for dependencies, paged shared-memory allocation
- Examples: Hazy Research Llama megakernel ("No Bubbles"), Mirage Persistent Kernel **[verify]**
- Problems: one register/smem budget for all ops, per-op tuning becomes hard, debugging and profiling are hard, model-specific, interaction with TP/communication and batching, compile time
- Alternatives and middle ground: CUDA graphs + PDL, compiler fusion, partial megakernels

### 46. Determinism and Numerics in Production (`determinism/`)
- Sources of non-determinism: split-K, atomics, reduction order, batch-size-dependent kernel choice
- Batch-invariant kernels and why they matter for RL and evals
- NaN/Inf hunting, overflow in low precision

### 47. Portability and What Comes Next (`portability/`)
- HIP/ROCm in brief; Triton and TileLang as portable layers
- How to read PTX ISA release notes and CUTLASS changelogs to stay current

---

## Appendices (`appendix/`)
- **A.** Architecture feature matrix (Fermi → Blackwell, datacenter vs consumer)
- **B.** PTX/SASS cheat sheet (instructions you will see in this book)
- **C.** Nsight Compute metrics and stall-reason glossary
- **D.** Environment variables and runtime knobs (CUDA, NCCL, PyTorch, Triton, vLLM)
- **E.** nvcc / ptxas flag reference (summary of Ch. 6)
- **F.** Optimization checklist (summary of Ch. 12) and porting checklist (summary of Ch. 14)
- **G.** "Not in the manual" tips (collect all Tip boxes), e.g.:
  - flush L2 and lock clocks before any benchmark
  - `-Xptxas -v` and SASS check for `LDG.E.128` before you trust "vectorized"
  - tile rasterization for L2 reuse is often a free 5–15%
  - `CUBLASLT_LOG_LEVEL` shows which cuBLAS kernel was picked
  - `TORCH_CUDA_ARCH_LIST` to cut extension build time
  - `nsys --cuda-graph-trace=node` to see kernels inside graphs
  - `torch.cuda.set_sync_debug_mode("warn")` to find hidden syncs
  - `NCCL_DEBUG=INFO` + topology dump before you blame NCCL
- **H.** Reading list (Algorithmica, Performance Analysis and Tuning on Modern CPUs, How To Scale Your Model, CUDA Handbook, PTX ISA, CUTLASS docs, FlashAttention papers)
- **I.** Lab setup: which GPUs you need for which chapters (sm_90a and sm_100a access), cloud options, container images

---

## Suggested writing order
1. Ch. 20 (bench harness) and Ch. 22 (Nsight Compute) — every other chapter depends on them
2. Ch. 3 (memory hierarchy, measured) and Ch. 12 (optimization playbook) — the vocabulary for the rest of the book
3. Ch. 13 (GEMM) — the spine of Parts III, VII, VIII
4. Ch. 14–15 (porting) — write them while you still remember the lessons; add notes as they come back
5. Ch. 24 (clinic) — high reader value, grows as you write other chapters
6. Ch. 30 (FlashAttention) and Part XI — the most "nobody else covers this" content
7. Fast-moving chapters (28, 34, 40, 41, 44, 45) last, so they are current at release
