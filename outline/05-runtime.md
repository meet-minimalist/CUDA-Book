@ Part V — Concurrency and the Runtime

# streams | Streams and Events
> Concurrency between kernels, copies and the host.
## default-stream | The Default Stream
- Legacy vs per-thread default stream
- Implicit synchronization traps
## overlap | Copy/Compute Overlap
- Copy engines
- Why pinned memory is required
- Measuring overlap in Nsight Systems
## priorities-events | Priorities, Events and Callbacks
- Stream priorities
- Events for timing and dependencies
- Host functions in streams
## hidden-syncs | Hidden Synchronizations in PyTorch
- .item(), .cpu(), boolean masks, nonzero
- torch.cuda.set_sync_debug_mode

# graphs | CUDA Graphs
> Removing launch overhead by recording work once and replaying it.
## basics | Capture and Explicit Construction
- Stream capture
- Explicit graph building
## update | Graph Update and Conditional Nodes
- Updating parameters without re-instantiation
- Conditional and while nodes
- Device-side graph launch
## memory | Memory and Static Shapes
- Memory nodes and pools
- Padding to capture sizes
## pytorch | CUDA Graphs in PyTorch, vLLM and SGLang
- torch.cuda.CUDAGraph
- Piecewise vs full graph capture
## pitfalls | Pitfalls and Debugging
- Captured RNG state
- nsys --cuda-graph-trace=node

# launch | Launch Overhead, Dependent Launch and Persistent Kernels
> What a launch costs and the techniques that hide or remove it.
## launch-latency | Measuring Launch Latency
- CPU-side vs GPU-side cost
- CPU-bound vs GPU-bound regimes
## pdl | Programmatic Dependent Launch
- griddepcontrol.wait and launch_dependents
- The launch attribute
- Measured gains on a chain of small kernels
## persistent | Persistent Kernels and Tile Schedulers
- Static vs dynamic scheduling
- Stream-K
## clc | Cluster Launch Control on Blackwell [verify]
- Work stealing with try_cancel
- When CLC beats a classic persistent kernel
## dynamic-parallelism | Dynamic Parallelism
- What it costs
- Why few people use it

# knobs | Runtime Knobs and GPU Sharing
> Settings outside the kernel code that change performance.
## smem-config | Shared Memory Configuration
- Carveout
- Opt-in above 48 KB, cudaFuncSetAttribute
## cluster-limits | Cluster Size Limits
- Portable and non-portable cluster sizes
## env-vars | Important Environment Variables
- CUDA_MODULE_LOADING
- CUDA_DEVICE_MAX_CONNECTIONS
- CUDA_LAUNCH_BLOCKING, CUDA_VISIBLE_DEVICES
## gpu-sharing | GPU Sharing
- Time-slicing, MPS, MIG
- Green contexts and SM partitioning
- Use cases in inference
## operations | Operational Settings
- Persistence mode, clock locking, power limits
- ECC and application clocks
