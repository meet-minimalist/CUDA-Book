@ Part VI — Measuring

# benchmarking | Benchmarking Methodology
> How to get numbers you can trust.
## noise | Sources of Noise
- Clocks, temperature, other processes
- First-run effects: JIT, lazy loading, allocator
## method | A Correct Benchmark
- Warm-up, L2 flush, clock locking
- Medians and spread, not single runs
## tools | CUDA Events, nvbench and do_bench
- What each one measures
- When they disagree
## roofline | Empirical Roofline
- Measuring your own peaks
- Plotting kernels on the roofline
## harness | The Book's Bench Harness
- Design and usage

# nsight-systems | Nsight Systems
> The whole-program timeline: where time goes between CPU, GPU, copies and communication.
## timeline | Reading the Timeline
- CPU threads, CUDA API, kernels, memcpy
- NVTX ranges
- GPU metrics sampling
## diagnoses | Common Diagnoses
- Launch-bound workloads
- CPU gaps and hidden syncs
- Communication not overlapping compute
## python | Profiling Python and PyTorch
- torch.cuda.nvtx
- Python backtrace sampling
## multi | Multi-Process and Multi-Node
- NCCL tracing
- Profiling a vLLM server under load
## cli | CLI Recipes
- nsys profile options that matter
- nsys stats and export

# nsight-compute | Nsight Compute
> One kernel, every counter: how to read each section and act on it.
## basics | Running ncu
- Replay modes, --set full, --clock-control
- Filtering kernels: -k, --launch-skip, NVTX
## sol | Speed of Light and Launch Statistics
- Compute vs memory throughput
- Launch statistics and occupancy
## memory-chart | Memory Workload Analysis
- The memory chart
- L1, L2, DRAM tables
## scheduler | Scheduler Statistics
- Active, eligible, issued warps
## stall-reasons | Warp State Statistics: Every Stall Reason
- One kernel that causes each stall reason
- What to do about each one
## source-view | Source View and SASS Correlation
- Hot instructions
- -lineinfo requirement
## metrics | Metric Names and Custom Metrics
- sm__, smsp__, l1tex__, lts__, dram__ prefixes
- Querying metrics from the CLI
## baselines | Baselines and Diffing Kernels
- Comparing two versions
- When built-in rules are wrong
## dsl-kernels | Profiling Triton, PyTorch and Graph Kernels
- Finding the right kernel
- Kernels inside CUDA graphs

# tools | Other Tools
> The rest of the toolbox, and which tool answers which question.
## pytorch-profiler | PyTorch Profiler, HTA and Perfetto
- Trace collection
- Holistic Trace Analysis
## proton | Triton Proton
- Kernel-level profiling for Triton
## cupti-dcgm | CUPTI and DCGM
- A lightweight custom profiler with CUPTI
- DCGM metrics in production fleets
## sanitizer-gdb | compute-sanitizer and cuda-gdb
- memcheck, racecheck, initcheck, synccheck
- Debugging a kernel with cuda-gdb
## which-tool | Which Tool for Which Question
- Comparison table

# clinic | The Bottleneck Clinic
> Worked cases. Each: symptom → tool → metric that proves it → root cause → fix → before/after numbers.
## transpose | Case 1: Uncoalesced Transpose
- Symptom
- Diagnosis: tool and metric
- Root cause
- Fix
- Before/after
## bank-conflicts | Case 2: Bank Conflicts in a Shared Memory Tile
- Symptom
- Diagnosis: tool and metric
- Root cause
- Fix
- Before/after
## register-spills | Case 3: Low Occupancy From Register Pressure
- Symptom
- Diagnosis: tool and metric
- Root cause
- Fix
- Before/after
## wave-quantization | Case 4: Wave Quantization on a Small GEMM
- Symptom
- Diagnosis: tool and metric
- Root cause
- Fix
- Before/after
## edge-divergence | Case 5: Divergence at Tile Edges
- Symptom
- Diagnosis: tool and metric
- Root cause
- Fix
- Before/after
## launch-bound | Case 6: Launch-Bound Decode Loop
- Symptom
- Diagnosis: tool and metric
- Root cause
- Fix
- Before/after
## host-sync | Case 7: Hidden Host Sync in a Training Step
- Symptom
- Diagnosis: tool and metric
- Root cause
- Fix
- Before/after
## pageable-copy | Case 8: Pageable Copies Serialize the Pipeline
- Symptom
- Diagnosis: tool and metric
- Root cause
- Fix
- Before/after
## atomic-contention | Case 9: Atomic Contention in a Histogram
- Symptom
- Diagnosis: tool and metric
- Root cause
- Fix
- Before/after
## l2-thrashing | Case 10: L2 Thrashing Fixed by Rasterization
- Symptom
- Diagnosis: tool and metric
- Root cause
- Fix
- Before/after
## l2-sm-traffic | Case 11: Excess L2 ↔ SM Traffic Fixed With Multicast
- Symptom
- Diagnosis: tool and metric
- Root cause
- Fix
- Before/after
## idle-tensor-cores | Case 12: Idle Tensor Cores From Layout or Alignment
- Symptom
- Diagnosis: tool and metric
- Root cause
- Fix
- Before/after
## pipeline-bubbles | Case 13: Bubbles in a wgmma/tcgen05 Pipeline
- Symptom
- Diagnosis: tool and metric
- Root cause
- Fix
- Before/after
## nccl-overlap | Case 14: All-Reduce Not Overlapped
- Symptom
- Diagnosis: tool and metric
- Root cause
- Fix
- Before/after
## throttling | Case 15: Power Throttling Misread as a Regression
- Symptom
- Diagnosis: tool and metric
- Root cause
- Fix
- Before/after
## server-overhead | Case 16: Scheduler Overhead in an Inference Server
- Symptom
- Diagnosis: tool and metric
- Root cause
- Fix
- Before/after
