@ Part IX — Kernel Languages and Libraries

# triton | Triton
> Block-level programming: how it works, where it wins and where it loses.
## model | The Programming Model
- Programs, blocks, masks
- What the compiler decides for you
## compiler | The Compiler Pipeline
- TTIR → TTGIR → LLVM → PTX
- Layouts: blocked, MMA, shared
## tuning | Tuning
- num_warps, num_stages
- Autotuning and its startup cost
## modern-features | TMA, Persistent Kernels and Warp Specialization [verify]
- Tensor descriptors
- Persistent kernels
- Warp specialization support
## debugging | Debugging and Inspecting
- TRITON_INTERPRET=1
- IR dumps
- Proton
## limits | Where Triton Loses
- Typical gaps vs hand-written kernels
## gluon | Gluon: The Lower-Level Escape Hatch [verify]
- What Gluon exposes
- When to use it
## inductor | Triton From torch.compile
- Reading Inductor-generated kernels
- Overriding them

# cutlass | CUTLASS and CuTe
> Layout algebra and the template library behind most fast GEMMs.
## layouts | CuTe Layout Algebra
- Shape and stride
- Composition, complement, logical divide
- Swizzles
## atoms | MMA and Copy Atoms
- TiledMMA, TiledCopy
## hierarchy | The CUTLASS 3.x Hierarchy
- Collective mainloop, epilogue, kernel, tile scheduler
## evt | Epilogue Visitor Trees
- Composing fused epilogues
## cute-dsl | CuTe DSL in Python
- Same model, fast iteration, JIT
- Example kernel
## compile-time | Managing Compile Time
- Instantiation control

# cutile | cuTile and the CUDA Tile IR
> NVIDIA's tile-based programming model inside CUDA. [verify]
## model | The Tile Model [verify]
- What the compiler handles: tensor cores, TMA, layouts
## python | cuTile Python [verify]
- Example kernel
## vs-triton | cuTile vs Triton
- Similar model, different owner and backend
## maturity | Maturity and When to Choose It [verify]
- Supported architectures
- Current limitations

# landscape | Choosing a Tool
> Which language or library to use for which kernel.
## comparison | The Comparison Table
- Raw CUDA/PTX, CUTLASS C++, CuTe DSL, Triton, Gluon, cuTile, ThunderKittens, TileLang
- Peak performance, productivity, new-feature access, portability, compile time, debuggability
## vendor-libraries | Vendor Libraries First
- cuBLAS/cuBLASLt: epilogues, FP8/FP4 scaling, heuristics
- cuDNN frontend (SDPA)
- CUB, Thrust, cuda.core, nvmath-python
## when-to-write | When to Write a Kernel at All
- Rules of thumb
