@ Part III — Classic CUDA, Done Properly

# memory | Memory Access Patterns
> How to move bytes efficiently between global memory, caches and shared memory.
## coalescing | Coalescing and Sectors
- 32-byte sectors, not cache lines
- Measuring sectors per request
- Strided and misaligned access
## vectorized | Vectorized Loads and Alignment
- 64/128-bit loads; 256-bit loads on sm_100+ [verify]
- Alignment requirements and how to guarantee them
- Checking SASS for vector loads
## bank-conflicts | Shared Memory Banks and Conflicts
- Bank mapping and conflict degree
- Padding
- Swizzling with XOR layouts (leads to CuTe)
## cp-async | Asynchronous Copies with cp.async
- Multistage pipelines on Ampere
- Commit groups and wait
## cache-control | Cache Control
- ld.global.nc and read-only data
- L1::no_allocate, evict_first, evict_last
- L2 access policy window and persisting L2
## data-layout | Data Layout: AoS, SoA, AoSoA
- Layout choice and coalescing
- Padding and pitched allocations
## host-memory | Host Memory
- Pageable vs pinned memory
- Zero-copy
- Unified Memory: prefetch and advice
- HMM / ATS on Grace systems
## allocators | Allocators
- cudaMallocAsync and memory pools
- PyTorch caching allocator and fragmentation

# memory-model | The CUDA Memory Model
> The consistency model: who sees which write, and when.
## why | Why a GPU Memory Model Exists
- Weak ordering and caches that are not coherent at every level
- Data races are undefined behaviour
## scopes | Scopes
- thread, CTA, cluster, GPU, system
- Cost of each scope
## orderings | Relaxed, Acquire, Release
- Memory orderings in PTX and libcu++
- Why volatile is the wrong tool
## fences | Fences
- __threadfence_block / __threadfence / __threadfence_system
- fence.proxy.async for TMA and tensor-core proxies
## primitives | Synchronization Primitives
- cuda::atomic_ref
- cuda::barrier and cuda::pipeline
- mbarriers
## patterns | Patterns
- Producer/consumer flags
- Last-block reductions
- GPU ↔ CPU signalling
## bugs | Bugs You Will See
- Flag visible before data
- Deadlock from blocks that are not co-resident
- Finding races with racecheck

# cooperative | Warp-Level and Cooperative Programming
> Programming at warp, block and grid level.
## shuffles | Shuffles and Votes
- __shfl_sync variants, __ballot_sync, __any/__all
- match and redux.sync
## warp-reduce-scan | Warp Reductions and Scans
- Shuffle reductions
- Warp-level inclusive/exclusive scan
## cooperative-groups | Cooperative Groups
- Tiled partitions
- Grid sync and its costs
## atomics | Atomics
- red vs atom
- Contention and hierarchical atomics
- Float atomics and non-determinism
## cub | CUB Block and Warp Primitives
- BlockReduce, BlockScan, BlockLoad
- When to use CUB instead of your own code

# compute | Compute Throughput
> Getting arithmetic done fast once the data is there.
## ilp | ILP vs TLP
- Dependent chains and independent accumulators
- Measured effect of ILP
## math | Math Functions and Intrinsics
- Fast intrinsics (__expf, exp2) and their accuracy
- Denormals
- Integer division by constants
## unrolling-predication | Unrolling and Predication
- #pragma unroll effects in SASS
- Branches vs predication
## register-pressure | Register Pressure and Spills
- Finding spills
- Trading registers for occupancy
## packed-math | Packed Half-Precision Math
- half2 / bf162 arithmetic
- When CUDA cores are enough

# patterns | Parallel Patterns
> The building blocks for porting serial code (Part IV).
## map-reduce | Map and Reduce
- Tree reduction, warp-shuffle reduction
- Two-pass vs single-pass reductions
## scan | Scan
- Blelloch scan
- Decoupled look-back single-pass scan
## compaction | Stream Compaction and Filtering
- Scan-based compaction
- Warp-aggregated atomics
## histogram | Histogram
- Privatization in shared memory
- Contention vs number of bins
## scatter-gather | Scatter, Gather and Segmented Operations
- Segmented reduce and scan
## sort | Sort and Top-k
- Radix sort and merge sort (use CUB)
- Top-k selection
## stencil | Stencils
- Shared memory tiles and halos
## sparse | Sparse Computations
- SpMV in CSR, ELL, blocked formats
- Load balancing irregular work
## graphs | Graph Traversal
- Frontier-based BFS

# optimization | Kernel Optimization Playbook: Utilization and Data Movement
> A systematic method, with the metric that proves each problem.
## method | The Method
- Classify: memory, compute, latency or launch bound
- Find the biggest stall reason
- Fix, measure, repeat
## warp-utilization | Warp Utilization
- Active vs eligible vs issued warps
- Issue-slot utilization
- Warp execution efficiency (predicated-off and diverged lanes)
- Partial warps at tile edges
- Sub-partition imbalance
## sm-utilization | SM Utilization and Load Balance
- Idle SMs, tail waves, long-running blocks
- Persistent kernels and dynamic work distribution
## data-movement | Data Movement Across the Chip
- Bytes per level: SM ↔ L2 ↔ HBM
- Compare to the minimum bytes the algorithm needs
- Measuring with lts__ and dram__ metrics
## l2-reuse | L2 Reuse Between SMs
- Tile rasterization and block order
- Neighbouring CTAs sharing inputs
## cross-die | Far L2 and Cross-Die Traffic [verify]
- How block placement affects cross-die traffic
- Measuring it
## sm-to-sm | SM-to-SM Transfers
- Distributed shared memory
- TMA multicast instead of repeated L2 reads
## atomics-l2 | Atomics and Reductions in L2
- Hot spots and how to spread them
## arithmetic-intensity | Changing Arithmetic Intensity
- Roofline position
- Fusion, tiling, recomputation, lower precision
## checklist | Checklist

# gemm | Case Study: GEMM From Scratch to Speed of Light
> The running example: each step with code, TFLOP/s, % of cuBLAS and what Nsight Compute shows.
## setup | Setup and Baseline
- Problem sizes, cuBLAS baseline, harness
## naive | Naive Kernel
- One thread per output
- Why it is slow: the numbers
## smem-tiling | Shared Memory Tiling
- Block tiles
## register-tiling | Register Tiling and Vectorized Loads
- Thread tiles and outer products
- 128-bit loads
## pipelining | Multistage Pipelining with cp.async
- Double and multi buffering
## mma-sync | Tensor Cores with mma.sync
- ldmatrix and swizzled shared memory
- Fragment layouts
## hopper | Hopper: TMA and wgmma
- TMA loads and mbarriers
- Warp specialization
## blackwell | Blackwell: tcgen05 and TMEM
- tcgen05.mma, TMEM accumulators
- 2-CTA MMA and CLC persistent scheduling
## rasterization-splitk | Rasterization, Split-K and Stream-K
- Block swizzling for L2 reuse
- Split-K and stream-K for small or odd shapes
## other-languages | The Same GEMM in Triton and CuTe DSL
- Lines of code vs performance
