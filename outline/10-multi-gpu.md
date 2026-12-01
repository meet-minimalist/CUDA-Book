@ Part X — Multi-GPU

# interconnect | Topology and Interconnect
> The links between GPUs, CPUs and nodes, with real bandwidth numbers.
## links | PCIe, NVLink and NVSwitch
- Generations and bandwidth
- NVL72 rack-scale domain
## network | InfiniBand, RoCE and GPUDirect
- GPUDirect RDMA and Storage
## topology | Reading the Topology
- nvidia-smi topo -m
- NUMA and CPU affinity
- C2C on Grace systems

# multi-gpu | Programming Multiple GPUs
> From peer access to device-initiated communication.
## p2p-ipc | Peer Access and IPC
- P2P access and copies
- IPC memory handles
## vmm | Virtual Memory Management APIs
- cuMemCreate, cuMemMap
- Multicast objects
## nccl | NCCL
- Algorithms: ring, tree, NVLS
- Protocols: LL, LL128, Simple
- Key environment variables
- Debugging hangs
## nvshmem | NVSHMEM and Device-Initiated Communication
- Programming model
- Use cases
## symmetric-memory | Symmetric Memory and Custom All-Reduce
- PyTorch SymmetricMemory
- One-shot and two-shot all-reduce
- vLLM custom all-reduce
## multimem | NVLink SHARP and multimem Instructions
- In-switch reduction

# parallelism | Parallelism and Overlap
> Parallelism strategies and how to hide communication.
## strategies | TP, PP, DP and FSDP
- Communication pattern of each
## expert-parallel | Expert Parallelism
- All-to-all
- DeepEP normal and low-latency modes
## context-parallel | Context and Sequence Parallelism
- Ring attention
## overlap | Compute–Communication Overlap
- Async TP
- Fused GEMM + collective kernels
## disaggregation | Disaggregated Prefill and Decode
- KV-cache transfer (NIXL)
