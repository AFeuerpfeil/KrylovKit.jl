"""
    abstract type AbstractBasisSpec end

Supertype for lightweight, immutable specifications describing how to construct a
[`Basis`](@ref) container inside Krylov factorizations and solvers via
[`allocate_basis`](@ref).

Concrete subtypes must implement `allocate_basis(spec, v, maxdim::Int)`.
"""
abstract type AbstractBasisSpec end

"""
    OrthonormalBasisSpec() <: AbstractBasisSpec

Default basis specification that allocates a standard in-memory
[`OrthonormalBasis`](@ref) backed by `Vector{T}`.
"""
struct OrthonormalBasisSpec <: AbstractBasisSpec end

"""
    release!(x) -> nothing

Opt-in eager-release hook for KrylovKit-owned workspace vectors and buffers that are
provably dead (e.g. GPU tensors dropped on restart or overwritten temporaries).

Defaults to a zero-cost no-op (`nothing`). Custom vector packages or CUDA extensions
(e.g. `TensorKitKrylovKitExt`) may overload `KrylovKit.release!(x)` for their owned
storage types — for example:

```julia
KrylovKit.release!(t::TensorMap{T,S,N1,N2,<:CuArray}) = ...
```

Safety contract:
- KrylovKit calls `release!` **only** on objects that KrylovKit itself allocated (or
  received as a fresh output from `apply`, `scale`, `add`, `zerovector`, etc.) and that
  are provably dead at the call site.
- KrylovKit **never** calls `release!` on user inputs (`x₀`, `b`, `u`, `v₀`, `w₀`),
  returned solutions, vectors captured in `ConvergenceInfo`, or live basis slots.
- Overload implementations **must** guard against shared/offset views (e.g. `StridedBasis`
  column views or aliased slices) and must be idempotent or tolerate never being called.
- For releasing an entire [`Basis`](@ref) container (and any backend scratch/pinned host
  buffers), see [`release_basis!`](@ref).
"""
@inline release!(x) = nothing

"""
    _releases_storage(x) -> Bool

Internal trait returning `true` when `release!(x)` actually frees reusable storage
(e.g. device memory on `CuArray` or `GPUKrylovVec`). Defaults to `false` so CPU paths
avoid unnecessary reallocation overhead (such as freeing and reallocating the idle
outer residual vector `r` inside restarted `GMRES`).
"""
@inline _releases_storage(x) = false

"""
    release_basis!(b::Basis) -> nothing

Opt-in eager-release hook called by KrylovKit solvers inside `try ... finally` when a
solver-allocated [`Basis`](@ref) container is no longer needed (after all returned
vectors and residuals have been materialized independently of `b`).

Defaults:
- `release_basis!(b::Basis)`: no-op so custom bases choose exact ownership semantics
  explicitly.
- `release_basis!(b::OrthonormalBasis)`: calls `release!(v)` on each element in `b.basis`
  and empties `b.basis`.
- `release_basis!(b::StridedBasis)`: calls `release!` on `b.data` and scratch buffers
  (`wbuf`, `buf`, `dhbuf`, `dUbuf`), clears all buffer references and `colvecs`, and resets
  `b.k = 0` (`hUbuf` is cleared as well).

Custom basis types (such as out-of-core or host-staged GPU bases) may overload
`KrylovKit.release_basis!(b::MyBasis)` to free pinned host memory, mmap handles, or
device staging rings immediately on solver return.
"""
@inline release_basis!(b::Basis) = nothing

"""
    copies_on_push(::Type{<:Basis}) -> Bool

Trait indicating whether pushing or assigning a vector into a [`Basis`](@ref) of this type
**copies** the vector's numerical contents into basis-owned storage rather than storing an
alias to the caller's object.

Defaults to `false` (conservative: KrylovKit assumes the basis may alias pushed vectors and
will not eagerly `release!` them while the basis might still reference them).

Copy-in bases such as [`StridedBasis`](@ref) overload `KrylovKit.copies_on_push(::Type{<:MyBasis}) = true`.
Custom out-of-core or host-staged bases (e.g. `HostStagedBasis`, `MmapBasis`) may opt in so
KrylovKit can eagerly release dead temporary vectors immediately after `push!` / `pushscaled!!`
and safely call `release_basis!` without risking use-after-release on returned vectors.
"""
@inline copies_on_push(::Type{<:Basis}) = false
# Whether `allocate_basis(spec, v, n)` may keep `v` (e.g. as `proto`); `false` lets
# `initialize` release the dead seed after `push!` on copy-in bases.
@inline _retains_proto(::Type{<:Basis}) = true
