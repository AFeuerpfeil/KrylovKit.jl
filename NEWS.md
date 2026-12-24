# KrylovKit.jl release notes

## 0.10.7

- `ArnoldiIterator{F,T,O}(operator, x₀, orth)` (partially parameterized compat constructor)
  converts its arguments like the implicit default constructor at `fdc8803`.
- `StridedBasis` `basistransform!` on device storage: device `U` with a different (promotable)
  eltype is converted by on-device broadcast (no scalar-indexing fallback); host `U` requiring
  conversion or densification (non-`Matrix{S}`) is staged through a lazily allocated, reused
  host buffer (`hUbuf`) instead of a per-call `Matrix` allocation. `hUbuf` is not allocated for
  a same-eltype host `Matrix{S}`, and is reset by `copy_basis`/`deepcopy` and
  `KrylovKitCUDAExt.release_scratch!`.
- `ArnoldiIterator` `expand!` now appends the normalized residual via `pushscaled!!` (as
  `LanczosIterator` already does), so the default `OrthonormalBasis` reuses the residual
  vector in place instead of allocating a scaled copy; `GMRES` restart/deflation paths use
  `pushscaled!!` instead of `push!(V, scale!!(…))` (identical on `OrthonormalBasis`, avoids
  mutating the residual on `StridedBasis`). No internal caller retains `residual(fact)` across
  `expand!`; external callers must not retain it (now scaled in place and aliased to `V[k]`
  on `OrthonormalBasis`, matching Lanczos/GKL).
- Documentation: `GKLIterator` capacity wording (`maxdim ≥ 1 + number of expand! steps`) and
  a 0.10.6 changelog section in `docs/src/man/basis_interface.md`.

## 0.10.6

### Pluggable Krylov bases

- New basis-spec hierarchy `AbstractBasisSpec` with `OrthonormalBasisSpec` (default,
  bit-identical to previous releases) and `StridedBasisSpec`.
- `allocate_basis(spec, v₀, maxdim)` contract for custom `Basis{T}` implementations.
- `basis` keyword (and trailing `basis` field) threaded through all algorithm structs,
  selectors, iterators, factorizations and `alg_rrule` propagation sites.
- `StridedBasis`: contiguous `(n, maxdim)` column storage with BLAS-2/3 kernels
  (`project!!`, `unproject!!`, `rank1update!`, `basistransform!`, Givens/Householder),
  lazy scratch buffers and optional metric weights.
- `KrylovKitCUDAExt` (weak dependency on `CUDA`): device-resident `StridedBasis` with host
  coefficient staging and `release_scratch!`.

### Bug fixes

- GKL: missing write-back for out-of-place / copy-in vectors.
- `prevpow` `DomainError` for `n > 4096`.
- Threading trait argument in kernel dispatch.
- Threaded `project!!` gate.
- BiArnoldi `eps` tolerance.
- LSMR early-exit ring buffer (`DimensionMismatch`/`BoundsError` after early `α`/`β ≤ tol`).
- GMRES capacity off-by-one (`maxdim = krylovdim + 1` for `expand!`).
- `linselector` propagation of `alg_rrule`.

### Behaviour notes

- Capacity overflow on `StridedBasis` throws `ArgumentError`.
- `StridedBasis` `basistransform!` with `promote_type(S, eltype(U)) !== S` (precision-lowering,
  e.g. `Float64` `U` on a `Float32`/`ComplexF32` basis) takes the generic fallback, which
  writes `promote_type`-typed vectors back via `setindex!` and throws `ArgumentError` when they
  are not `flatcompatible` with the basis prototype.
- Non-CUDA device backends must override both `_is_device_array` and
  `_is_device_matrix_type`.
- Recommended: `StridedBasisSpec()` with `ClassicalGramSchmidt2()`.
