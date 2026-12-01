% Outline format: see scripts/outline_parser.py
% "@ part", "# slug | chapter title", "> summary", "## slug | section title", "- subtopic"

@ Part I — The Machine

# evolution | Fifteen Years of GPU Architecture
> One section per generation: what changed, why, and what it did to the way we write kernels. Ends with the trends that explain all of it.
## fermi-kepler | Fermi and Kepler: GPU Computing Gets Serious
- Fermi: first L1/L2 cache hierarchy, ECC, unified address space, IEEE FMA
- Kepler: warp shuffle, read-only data cache, Hyper-Q hardware queues
- Kepler: dynamic parallelism and why it did not change much
- What kernels looked like in this era
## maxwell-pascal | Maxwell and Pascal: Efficiency, HBM and NVLink
- Maxwell: shared memory separated from L1, smaller SM partitions, perf/W
- Pascal P100: HBM2, NVLink 1, fast FP16
- Page-faulting Unified Memory and on-demand migration
- Compute preemption
## volta-turing | Volta and Turing: Tensor Cores Arrive
- Volta tensor cores (HMMA) and the first mixed-precision training wave
- Independent thread scheduling and the end of implicit warp-synchronous code
- Merged L1/shared memory, NVLink 2
- Turing: INT8/INT4 tensor cores, uniform datapath, consumer RT cores
## ampere-ada | Ampere and Ada: TF32, BF16 and Asynchronous Copies
- TF32 and BF16 tensor cores, 2:4 structured sparsity
- cp.async: the first asynchronous global → shared copy
- MIG, large L2, L2 residency controls
- Ada: FP8 on consumer GPUs, very large L2
## hopper | Hopper: TMA, Warpgroups and Clusters
- TMA as a dedicated copy engine
- wgmma: asynchronous warpgroup MMA
- Thread block clusters and distributed shared memory
- FP8 Transformer Engine, NVLink 4 and NVSwitch
## blackwell | Blackwell: Tensor Memory and FP4
- tcgen05 and Tensor Memory (TMEM)
- 2-CTA MMA and Cluster Launch Control
- FP4/FP6, micro-scaled formats, NVFP4
- Dual-die design, NVL72 rack-scale NVLink
- Datacenter (sm_100/sm_103) vs consumer (sm_120) split [verify]
## whats-next | What Is Announced Next [verify]
- Rubin and beyond: only confirmed facts
- What to watch in PTX ISA release notes
## trends | The Trends Behind It All
- Work moves from threads to dedicated async engines
- Tiles grow: warp → warpgroup → CTA pair
- Precision falls: FP32 → FP16 → FP8 → FP4
- Compute grows faster than bandwidth: FLOP/byte per generation plot
- Spec table: SMs, clocks, smem, L2, registers, HBM BW, peak FLOP/s, NVLink BW

# architecture | GPU Architecture for Kernel Engineers
> The parts of the chip that a kernel engineer must have in their head, with numbers.
## sm-anatomy | Anatomy of a Streaming Multiprocessor
- Four sub-partitions: scheduler, dispatch, register file slice
- Execution units: FP32/INT32, FP64, SFU, LD/ST, tensor cores
- Uniform datapath and uniform registers (UR in SASS)
- Per-SM limits: threads, blocks, registers, shared memory
## chip-layout | GPCs, TPCs and the Chip Layout
- GPC → TPC → SM hierarchy
- Why clusters are scheduled inside one GPC
- Crossbar / network-on-chip between SMs and L2
- Dual-die parts and the die-to-die link
## datacenter-vs-consumer | Datacenter vs Consumer GPUs
- sm_100 vs sm_120: what is missing on consumer parts [verify]
- FP64 rates, shared memory size, NVLink, ECC
- What to test on a laptop and what needs a datacenter GPU
## clocks-power | Clocks, Power and Thermals
- Base vs boost clocks, power capping
- Why the same kernel varies by 10–15%
- Reading clocks and throttle reasons with nvidia-smi / NVML
## speed-of-light | Speed of Light: Computing Peak Numbers
- Peak FLOP/s per dtype from SM count, clock and per-SM rate
- Peak bandwidth per memory level
- Speed-of-light sheet for H100, H200, B200, B300, RTX 5090
- Why vendor peak numbers are not reachable

# hierarchy | The GPU Memory Hierarchy
> Every level from registers to host memory, with latency and bandwidth measured by microbenchmarks in this book.
## measuring-memory | How to Measure a Memory Hierarchy
- Pointer chasing for latency
- Streaming kernels for bandwidth
- Avoiding the measurement traps (caching, clocks, compiler removal)
## registers | Registers
- Register file size and banks
- Register reuse cache and operand bank conflicts
- Register spills to local memory
## l1-shared | L1 Cache and Shared Memory
- One storage, two uses: the carveout
- Latency and bandwidth per SM
- Shared memory banks (preview of Ch. 7)
## tensor-memory | Tensor Memory (Blackwell)
- What TMEM is and who can access it
- Size, allocation, columns and lanes
- Why accumulators moved out of registers
## distributed-shared | Distributed Shared Memory
- SM-to-SM access inside a cluster
- Latency and bandwidth vs L2
- When DSMEM beats re-reading from L2
## l2 | The L2 Cache
- Partitions, near and far L2
- Cross-die L2 traffic on dual-die GPUs [verify]
- L2 hit latency and bandwidth
- L2 residency controls and compression [verify]
## hbm | HBM
- Channels, stacks and achievable bandwidth
- Why you never reach 100% of peak
- Access granularity and row effects
## host-links | Host Memory and Links
- PCIe generations and real throughput
- NVLink-C2C on Grace systems
- Peer GPU memory over NVLink
## special-paths | Constant, Texture and Read-Only Paths
- Constant cache and broadcast
- Texture / read-only path: when it still helps
## tlb | TLBs and Page Sizes
- GPU virtual memory and page sizes
- TLB reach and random access over large ranges
## summary-card | Summary Card
- Latency and bandwidth for each level, per architecture
- Rules of thumb for kernel design

# execution | The Execution Model, In Depth
> What happens between a kernel launch and the last warp retiring.
## hierarchy-of-threads | Grid, Cluster, Block, Warp, Thread
- What is real in hardware and what is an abstraction
- Cluster dimensions and limits
## warp-scheduling | Warp Scheduling and Issue
- Issue slots, scoreboard, dependency stalls
- Stall reasons (preview of Ch. 22)
## divergence | Divergence and Reconvergence
- Independent thread scheduling
- __syncwarp and warp-synchronous code after Volta
- Measuring the cost of divergence
## block-scheduler | The Block Scheduler
- How CTAs are assigned to SMs
- Launch order and its effect on L2 reuse
- Waves and wave quantization
## occupancy | Occupancy
- Register, shared memory and block-count limits
- Occupancy calculator and API
- Why high occupancy is not the goal
## latency-hiding | Latency Hiding and Little's Law
- Bytes in flight needed to saturate HBM
- ILP vs TLP as two ways to hide latency
## instruction-tables | Instruction Latency and Throughput
- Microbenchmarking instruction latency
- Throughput tables per architecture
