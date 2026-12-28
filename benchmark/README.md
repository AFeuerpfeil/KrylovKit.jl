# KrylovKit.jl Benchmarks & Baseline Snapshots (`benchmark/`)

This directory holds standalone benchmarks and bit-identity baseline snapshot tooling kept outside `src/` and `test/` so they are not part of the package source or default test suite.

## Contents

- `basis/` — CPU and GPU benchmarks comparing preallocated strided Krylov bases (`StridedBasisProto`) against `OrthonormalBasis` (`bench_cpu.jl`, `bench_gpu.jl`, `proto.jl`, `RESULTS.md`). See [`basis/README.md`](basis/README.md) for usage instructions.
- `snapshots/` — Deterministic bit-identity and allocation baseline snapshots against upstream commit `fdc8803`:
  - `gen_snapshots.jl` — Generator script that produces `snapshots_fdc8803.jl` from a clean `fdc8803` checkout (single-threaded, `JULIA_NUM_THREADS=1`).
  - `snapshots_fdc8803.jl` — Generated snapshot table loaded by `test/basis/bit_identity.jl` and `test/basis/allocations.jl`.

## Running

### Basis benchmarks
```bash
# CPU
julia --project=benchmark/basis -e 'using Pkg; Pkg.instantiate()'
julia --project=benchmark/basis -t 12 benchmark/basis/bench_cpu.jl --quick

# GPU (CUDA)
julia --project=benchmark/basis/gpu -e 'using Pkg; Pkg.resolve(); Pkg.instantiate()'
julia --project=benchmark/basis/gpu benchmark/basis/bench_gpu.jl --quick
```

### Regenerating `fdc8803` snapshots
Run against a clean checkout of commit `fdc8803` with `JULIA_NUM_THREADS=1`:
```bash
JULIA_NUM_THREADS=1 julia --startup-file=no --project=test benchmark/snapshots/gen_snapshots.jl
```
Redirect the section between `# BEGIN_SNAPSHOTS_FDC8803` and `# END_SNAPSHOTS_FDC8803` into `benchmark/snapshots/snapshots_fdc8803.jl`.
