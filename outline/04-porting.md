@ Part IV — From CPU Code to CUDA

# porting | A Porting Method: Parity First, Then Speed
> Numerical parity first, then port part by part, then optimize the bottlenecks.
## understand | Step 0: Understand the CPU Code
- Profile the CPU version (perf, VTune, py-spy)
- Find the parallelism: loop-carried dependencies, reductions, recurrences
- Decide what not to port
## parity-harness | Step 1: Build the Parity Harness
- Freeze the CPU reference; golden inputs and outputs from real data
- Fixed seeds and deterministic CPU code
- Absolute/relative tolerance, ULP distance, per-dtype tolerances
## why-not-bit-exact | Why Bit-Exact Parity Is Usually Impossible
- Reassociation in reductions
- FMA contraction and fast-math
- Different exp/log implementations
- CPU reference with -ffp-contract=off or an FP64 reference
## port-incrementally | Step 2: Port Part by Part
- One function at a time with a CPU/GPU switch
- Compare at every boundary
- Unified Memory first, explicit memory later
- First version: one thread per output, no shared memory
## restructure | Restructuring Data and Control Flow
- AoS → SoA, pointer-of-pointers → flat arrays
- Recursion → iteration or explicit stack
- Dynamic allocation → preallocated buffers
- Serial idioms → parallel patterns (Ch. 11)
## libraries-stepping-stones | Libraries and Stepping Stones
- Thrust, CUB, cuBLAS, cuFFT, cuSPARSE, cuRAND
- nvc++ -stdpar and OpenACC
- CuPy and Numba for Python code
## sanitizer | Correctness Tools at Every Step
- compute-sanitizer: memcheck, racecheck, initcheck
## optimize | Step 3: Optimize the Bottlenecks
- End-to-end Nsight Systems first: transfers and syncs
- Keep data on the GPU, fuse, overlap
- Per-kernel work with Nsight Compute and the playbook (Ch. 12)
- Parity harness in CI
## traps | Common Traps
- Float differences that look like bugs
- Races that pass small tests
- Timing without synchronization
- Porting the CPU algorithm when a different algorithm fits the GPU
## notes | Lessons Learned (Author's Notes)
- Add notes here as you remember them

# porting-example | Worked Port: A Serial Program to a Fast CUDA Program
> One realistic program through every step of Ch. 14, with parity and speedup at each step.
## program | The Program and Its CPU Profile
- Choice of program (N-body, image pipeline, or BPE merge loop)
- CPU hot spots
## harness | Parity Harness
- Golden data and tolerances
## first-port | First Port
- Naive kernels; often slower than CPU
## data-on-gpu | Keeping Data on the GPU
- Removing transfers and syncs
## fusion | Fusion and Overlap
- Fewer kernels, streams
## optimized | Optimized Kernels
- Applying the playbook
## results | Results
- Speedup curve across all steps
- What mattered most
