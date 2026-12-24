# Pluggable Krylov Basis Interface

`KrylovKit.jl` stores Krylov basis vectors inside subtypes of the abstract type `Basis{T}`.
By default, all basis-using solvers and iterators allocate an `OrthonormalBasis{T}` backed
by a standard `Vector{T}` of independently allocated vectors.

The pluggable basis interface lets downstream packages supply alternative `Basis{T}`
implementations — such as contiguous preallocated buffers, pinned host memory, memory-mapped
files, or disk-backed pools — without duplicating solver logic or breaking backward
compatibility.

## Design Overview & Rationale

- **Basis specifications (`AbstractBasisSpec`)**: Rather than passing a preallocated
  `Basis{T}` instance into an algorithm struct (which would break scalar/eltype promotion,
  `InnerProductVec` wrappers used by `realeigsolve`/`reallinsolve`/`reallssolve`, dual
  `(TU, TV)` bases in `GKL`, and augmented `Tuple` vectors in reverse-mode AD pullbacks),
  callers pass a lightweight, immutable factory specification `spec <: AbstractBasisSpec`.
  Bases are allocated via `KrylovKit.allocate_basis(spec, v, maxdim)` *after* the first
  operator application, when the promoted vector type `T` is already known.
- **Type stability**: `KrylovDefaults.basis` is a `const` singleton (`OrthonormalBasisSpec()`),
  mirroring `KrylovDefaults.orth`, so keyword constructors remain type-stable.
- **Default preservation**: With the default `basis = OrthonormalBasisSpec()`, `KrylovKit`
  retains the exact `OrthonormalBasis{T}` storage and single-threaded floating-point
  evaluation order.
- **Copy-in friendliness**: A custom `Basis{T}` may copy vectors into/out of internal storage
  on `getindex`, `setindex!`, and `push!`. Generic fallbacks write results back explicitly
  and default to single-threaded access unless the basis opts into concurrent reads via
  `is_threadsafe_basis`.
- **Unchanged short-recurrence solvers**: `CG`, `MINRES`, `BiCG`, `BiCGStab`, and
  `JacobiDavidson` do not store a `Basis{T}` and are unchanged. When calling `linsolve` with
  keyword arguments, `basis` is ignored if `CG` is selected and forwarded to `GMRES`
  otherwise.

## Basis Specifications & Selection

Two types are exported for selecting a basis backend:

- `AbstractBasisSpec`: supertype for lightweight, immutable basis specifications.
- `OrthonormalBasisSpec`: default specification allocating `OrthonormalBasis{T}`.

The `basis` keyword argument (defaulting to `KrylovDefaults.basis`) is accepted by all
basis-using algorithms (`Lanczos`, `BlockLanczos`, `GKL`, `Arnoldi`, `BiArnoldi`, `GolubYe`,
`GMRES`, `LSMR`), high-level solver selectors (`eigsolve`, `schursolve`, `realeigsolve`,
`bieigsolve`, `geneigsolve`, `svdsolve`, `linsolve`, `reallinsolve`, `lssolve`,
`reallssolve`, `exponentiate`, `expintegrator`), and factorization iterators
(`LanczosIterator`, `BlockLanczosIterator`, `ArnoldiIterator`, `GKLIterator`,
`BiArnoldiIterator`).

### Usage Example

```julia
# High-level solver with a custom basis specification
vals, vecs, info = eigsolve(A, x0, 3, :SR; basis = MyBasisSpec())

# Explicit algorithm construction
alg = Lanczos(; krylovdim = 40, tol = 1e-10, basis = MyBasisSpec())
vals, vecs, info = eigsolve(A, x0, 3, :SR, alg)

# Direct iterator construction (existing 3-argument form uses OrthonormalBasisSpec())
iter_default = LanczosIterator(A, x0, ModifiedGramSchmidt2())
iter_custom = LanczosIterator(A, x0, ModifiedGramSchmidt2(); basis = MyBasisSpec(), maxdim = 41)
```

### Backward Compatibility

On all eight algorithm structs, the `basis::B` field and `B <: AbstractBasisSpec` type
parameter are appended last:

- Existing positional constructors (without `basis`) and two-parameter `Alg{O,S}(...)`
  constructors (including both 5- and 6-argument `GMRES` constructors) remain supported and
  default `basis` to `KrylovDefaults.basis`.
- Full-arity positional constructors remain available so struct-rebuilding utilities
  (e.g. `ConstructionBase` / `Accessors`) preserve `alg.basis`.
- Existing iterator positional constructors (e.g. `LanczosIterator(f, x₀, orth)` and
  partially parameterized iterator constructors) and factorization field names (`V`, `U`,
  `αs`, `βs`, `H`, `r`, `k`) are preserved.
- `alg_rrule` defaults created inside `eigsolve`, `svdsolve`, and the `ChainRulesCore`
  extension inherit `basis = alg.basis`.

## `allocate_basis` Contract

```julia
KrylovKit.allocate_basis(spec::AbstractBasisSpec, v::T, maxdim::Int) -> Basis{T}
```

Allocate an **empty** (`length(b) == 0`) basis capable of storing up to `maxdim` vectors
of type `T` matching the shape/space/device of prototype `v`.

- `v` is a prototype only and must not be retained or pushed into `b`.
- `maxdim >= 1`.
- Because solvers and reverse-mode AD pullbacks may wrap vectors in `Tuple`,
  `InnerProductVec`, or custom `VectorInterface` types, a custom `AbstractBasisSpec` should
  fall back cleanly (and type-stably) to `allocate_basis(OrthonormalBasisSpec(), v, maxdim)`
  for unsupported vector types unless a strict mode was explicitly requested.

### Capacity Hints (`maxdim`)

| Algorithm / Call Site | `maxdim` passed to `allocate_basis` | Notes |
| :--- | :--- | :--- |
| `Lanczos` (`eigsolve`, `expintegrator`) | `krylovdim` | With `LanczosIterator(; keepvecs = false)`, allocates `2`. |
| `Arnoldi` (`eigsolve`, `schursolve`, `realeigsolve`, `expintegrator`) | `krylovdim` | |
| `BiArnoldi` (`bieigsolve`) | `krylovdim` | Separate `VH` and `WK` bases. |
| `GKL` (`svdsolve`) | `krylovdim` | Separate `U::Basis{TU}` and `V::Basis{TV}` bases. |
| `GMRES` / `GMRES-DR` (`linsolve`) | `krylovdim + 1` | Accounts for the final normalized residual pushed at `k == krylovdim`. |
| `GolubYe` (`geneigsolve`) | `krylovdim + 1` | Accounts for the appended LOPCG correction vector. |
| `LSMR` (`lssolve`) | `krylovdim` | Ring buffer of length `krylovdim`. |
| `BlockLanczos` (`eigsolve`) | `krylovdim + bs` | Matches the block-size-padded maximum dimension. |

When driving a standalone iterator directly (`LanczosIterator`, `ArnoldiIterator`,
`GKLIterator`, `BiArnoldiIterator`), pass `maxdim` explicitly if using a fixed-capacity
basis and expanding beyond `KrylovDefaults.krylovdim[]`.

## Implementing a Custom `Basis{T}`

`Basis`, `OrthonormalBasis`, `allocate_basis`, and the hooks below live in the `KrylovKit`
namespace (unexported, matching `Basis` and `OrthonormalBasis`).

### Required Primitives

A minimal concrete subtype `MyBasis{T} <: KrylovKit.Basis{T}` must implement:

| Method | Contract |
| :--- | :--- |
| `Base.length(b)` | Current number of stored vectors (`0 <= length(b) <= capacity`). |
| `Base.getindex(b, i::Integer)::T` | Return the vector at 1-based slot `i`. Must remain valid until slot `i` is mutated or shifted, and must support at least `2` simultaneously live slots (or `2 * bs_max` for `BlockLanczos`). |
| `Base.setindex!(b, v::T, i::Integer)` | Store `v` at slot `i` (`1 <= i <= length(b)`) and return `b`. Copy-in is allowed. |
| `Base.push!(b, v::T)` | Append `v` and return `b`. Copy-in is allowed. Fixed-capacity bases should throw `ArgumentError` or `BoundsError` on overflow. |
| `Base.pop!(b)::T` | Remove and return the last vector as an **owned** vector (must remain valid after subsequent mutations or slot reuse of `b`). |
| `Base.empty!(b)` | Remove all vectors (`length(b) == 0`), keeping reserved capacity if applicable, and return `b`. |
| `Base.resize!(b, k::Int)` | Shrink to `k <= length(b)` and return `b`. Fixed-capacity bases may throw `ArgumentError` for `k > length(b)`. |
| `Base.popfirst!(b)::T` | Remove and return the first vector as an owned vector. Only required for `LanczosIterator(; keepvecs = false)`. |

Custom bases do **not** need to implement range indexing (`b[i:j]`).

### Generic Fallbacks & Overridable Kernels

`KrylovKit` provides generic fallbacks on `Basis{T}` for iteration/indexing traits
(`IteratorSize`, `IteratorEltype`, `eltype(::Type{<:Basis{T}})`, `firstindex`, `lastindex`,
`first`, `last`, `iterate`, `sizehint!`, `push!(::Basis{T}, ::Block{T})`, `b * x`) as well
as all basis operations:

- `project!!(y, b, x, α = true, β = false, r = OneTo(length(b)))`
- `unproject!!(y, b, x, α = true, β = false, r = OneTo(length(b)))` (treats `β == 0` as hard zero)
- `rank1update!(b, y, x, α = true, β = true, r = OneTo(length(b)))`
- `basistransform!(b, U)` — must support rectangular `U` of size `(m, n)` with `m == length(b)` and `n <= m`, replacing `b[1:n]` while leaving `length(b)` unchanged at `m` (callers may overwrite `b[n+1]` before calling `shrink!`).
- `LinearAlgebra.rmul!(b, G::Givens)` and `LinearAlgebra.rmul!(b, H::Householder)`
- `orthogonalize!!`, `reorthogonalize!!`, `orthonormalize!!`
- `block_reorthogonalize!(R::Block{T}, b::Basis{T})`

Custom bases can override any of these for vectorized, BLAS-2/3, or batched I/O execution.

### Optional I/O-Avoidance & Copy Hooks

| Hook | Default on `Basis{T}` | Purpose |
| :--- | :--- | :--- |
| `truncate!(b, k)` | Repeated `pop!(b)` until `length(b) == k` | Discard trailing slots without materializing owned copies. |
| `setscaled!(b, i, x, α)` | `b[i] = scale!!(b[i], x, α); b` | Write `α * x` into slot `i` without a read-before-write. |
| `pushscaled!(b, r, α)` | `push!(b, scale(r, α)); b` | Append `α * r` without mutating `r`. |
| `pushscaled!!(b, r, α)` | `push!(b, scale!!(r, α)); b` | Append `α * r`, permitted to mutate `r`. |
| `_dropfirst!(b)` | `popfirst!(b); b` | Discard the first slot without returning an owned copy (used when `keepvecs = false`). |
| `copy_basis(b)` | `deepcopy(b)` | Used by `copy_factorization` inside `Base.iterate` on factorizations to isolate snapshots without copying internal scratch buffers. |

### Thread-Safety Trait

```julia
KrylovKit.is_threadsafe_basis(b::Basis) -> Bool
KrylovKit.is_threadsafe_basis(::Type{<:Basis}) -> Bool
```

Returns `true` if concurrent `getindex(b, i)` reads from multiple Julia threads are safe
(no shared staging buffer or unsynchronized mutation). Defaults to `false` for all `Basis`
subtypes and `true` for `OrthonormalBasis`. Generic `project!!` and `basistransform!`
fallbacks spawn Julia threads only when `is_threadsafe_basis(b) && get_num_threads() > 1`.

## API Reference

```@docs
AbstractBasisSpec
OrthonormalBasisSpec
KrylovKit.allocate_basis
KrylovKit.is_threadsafe_basis
KrylovKit.truncate!
KrylovKit.setscaled!
KrylovKit.pushscaled!
KrylovKit.pushscaled!!
KrylovKit.copy_basis
KrylovKit._dropfirst!
KrylovKit._use_multithreaded_array_kernel
```
