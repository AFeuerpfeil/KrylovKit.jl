# Strided Preallocated Krylov Basis Benchmarks (`benchmark/basis/`)

Self-contained CPU and GPU benchmark suite comparing a prototype **preallocated strided Krylov basis** (`StridedBasisProto`, all $k$ basis vectors stored as columns of a single contiguous `Matrix` / `CuMatrix`) against `KrylovKit.OrthonormalBasis` (v0.10.5, `Vector{T}` of independently allocated vectors).

This suite is benchmark-local and does **not** modify `src/` of `KrylovKit.jl`.

## Files

- `Project.toml` — CPU benchmark environment (`KrylovKit` dev'd from `../..`, `TensorKit` fork, `BenchmarkTools`, `LinearAlgebra`, `SparseArrays`, `VectorInterface`).
- `gpu/Project.toml` — GPU benchmark environment adding `CUDA` (`5, 6`).
- `proto.jl` — `StridedBasisProto{T,M,W,S,B,H}` prototype, flat-storage / weight helpers (`flatstorage`, `build_flat_weights`), BLAS-2/3 kernels (`proto_project!`, `proto_unproject!`, `proto_orthogonalize_cgs2!`, `proto_orthogonalize_cgs2_dev!`, `proto_orthogonalize_mgs2!`, `proto_basistransform!`, `proto_rmul_givens!`, `push_scaled!`), TensorMap space builders (`Trivial`, `U1Irrep`, `SU2Irrep`), and the TensorMap column-wrapping verification helper.
- `bench_cpu.jl` — CPU sweep across `Vector`, `TM_Trivial`, `TM_U1`, `TM_SU2` × `{Float64, ComplexF64}` × `n ∈ {1e3, 1e4, 1e5, 1e6, 4e6}` × `k ∈ {10, 30, 100}`, plus end-to-end Arnoldi (`k=30`) and GMRES-like restart (`30 → 15`) microbenchmarks.
- `bench_gpu.jl` — GPU sweep across `CuVector`, `CuTM_Trivial`, `CuTM_U1`, `CuTM_SU2` × `{Float32, ComplexF32, Float64, ComplexF64}` × `n ∈ {1e3, 1e4, 1e5, 1e6}` × `k ∈ {10, 30, 100}`, plus cuBLAS FP32 accuracy checks against Float64 reference and end-to-end `CuSparseMatrixCSR` Arnoldi + GMRES restart.
- `RESULTS.md` — Full benchmark tables, host/GPU/thread/BLAS metadata, analysis, crossover points, and interface recommendations for generalizing `KrylovKit.Basis{T}`.

## Running

### CPU (multi-threaded & single-threaded)
```bash
# Instantiate once
julia --project=benchmark/basis -e 'using Pkg; Pkg.instantiate()'

# Multi-threaded (e.g. 12 Julia threads, 12 BLAS threads)
julia --project=benchmark/basis -t 12 benchmark/basis/bench_cpu.jl \
    --blas-threads=12 --kthreads=12 --out=/tmp/bench_cpu_t12.tsv

# Single-threaded (1 Julia thread, 1 BLAS thread)
julia --project=benchmark/basis -t 1 benchmark/basis/bench_cpu.jl \
    --blas-threads=1 --kthreads=1 --max-n=1000000 --out=/tmp/bench_cpu_t1.tsv
```

### GPU (NVIDIA CUDA)
```bash
julia --project=benchmark/basis/gpu -e 'using Pkg; Pkg.resolve(); Pkg.instantiate()'
julia --project=benchmark/basis/gpu benchmark/basis/bench_gpu.jl \
    --out=/tmp/bench_gpu_full.tsv
```

Pass `--quick` to either script for a fast smoke run.
