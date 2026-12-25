# Pluggable Krylov Basis Interface

Status: **FROZEN DESIGN SPECIFICATION** (baseline: `KrylovKit.jl` v0.10.5, commit `fdc8803`; target fork version `0.10.6`, Julia ≥ 1.10).

This document specifies the pluggable `Basis{T}` interface, algorithm threading, allocation hooks, performance kernels, the built-in contiguous `StridedBasis`, hazard fixes, test plan, parallel implementation shards, and downstream waves `T`/`M`/`W` for `KrylovKit.jl`.

All line citations below refer to commit `fdc8803`.

---

## 1. Goals, Non-Goals, and Compatibility Contract

### 1.1 Goals

1. **Pluggable storage for Krylov bases**: Any subtype of `Basis{T}` can back `Lanczos`, `BlockLanczos`, `GKL`, `Arnoldi`, `BiArnoldi`, `GolubYe`, `GMRES` (incl. GMRES-DR), and `LSMR` — without changing solver logic.
2. **Copy-in / out-of-core friendliness**: Bases backed by mmap files, disk pools, or pinned host memory can implement a small set of `Basis{T}` primitives and optionally override bulk kernels and I/O-avoidance hooks.
3. **Zero-allocation preallocated storage + BLAS-2/3 `StridedBasis`**: A built-in `StridedBasis` stores vectors as columns of one preallocated `AbstractMatrix` (CPU `Matrix` or GPU `CuMatrix` via the same generic code path) with opt-in traits (`flatstorage`, `wrapflat`, `innerweights`) so non-Euclidean inner products (e.g. `TensorKit` SU(2) quantum-dimension weights) work without type piracy.
4. **Fix existing copy-in / threading hazards** listed in §7 (`D4` items 1–10).
5. **Preserve all existing public and downstream APIs**: old positional algorithm constructors, `GMRES{O,S}(...)`, `LanczosIterator(f, x₀, orth)`, `fact.V` / `fact.αs` / `fact.βs` field names, and `Accessors.@set` / `ConstructionBase` compatibility.

### 1.2 Non-Goals

- Changing short-recurrence solvers (`CG`, `BiCGStab`, `MINRES`, `BiCG`), which do not store a Krylov basis.
- Adding `promote_basis` inside KrylovKit: allocation happens *after* the first operator application (§3), when the promoted vector type is already known.
- Removing `OrthonormalBasis` or changing the default basis to `StridedBasis` before benchmark gates (§5.8) pass.
- Introducing `ScopedValue` (unavailable on Julia 1.10 and not type-stable), `Symbol` basis selectors (type-unstable, cannot carry config), or passing preallocated `Basis` instances through algorithm structs (breaks scalar promotion, `RealVec`, GKL's dual `(TU, TV)` bases, and AD `Tuple` vectors).
- Eliminating `deepcopy(state)` from `Base.iterate` on factorizations (documented compatibility behavior; see §4.4 and §7 item 7).
- Replacing `R_new = OrthonormalBasis(fact.R.vec[1:bs_R])` in `src/eigsolve/blocklanczos.jl:95` (small temporary wrapper over the residual block; stays `OrthonormalBasis`).

### 1.3 Bit-Identity & Zero-Regression Contract (Default Path)

With the default `basis = KrylovDefaults.basis` (`OrthonormalBasisSpec()`):

1. **Bit-identical numerical output**: For every solver (`eigsolve`, `schursolve`, `realeigsolve`, `bieigsolve`, `geneigsolve`, `svdsolve`, `linsolve`, `reallinsolve`, `lssolve`, `reallssolve`, `exponentiate`, `expintegrator`) and every iterator (`LanczosIterator`, `BlockLanczosIterator`, `ArnoldiIterator`, `GKLIterator`, `BiArnoldiIterator`), results on `OrthonormalBasisSpec()` MUST match commit `fdc8803` bit-for-bit (`===` for scalars and `all(a .=== b)` for arrays, given the same RNG seed and `JULIA_NUM_THREADS=1`).
   - Rationale: `OrthonormalBasis` keeps the exact same `Vector{T}` backing and floating-point summation order in `project!!`, `unproject!!`, `rank1update!`, `basistransform!`, `orthogonalize!!`, and `rmul!`.
   - Permitted exception: **only** explicit bug fixes in §7 items 1 and 5 (`gkl.jl:228` missing write-back and `prevpow` `DomainError` for `n > 4096`), plus §7 item 8 (routing manual `add!!`/`inner` loops through `unproject!!`/`project!!`) **only** when `JULIA_NUM_THREADS > 1` (different summation order vs threaded kernels / BLAS `axpy`). `biarnoldi.jl:352` (`MM[L + 1, i] = inner(W[L + 1], V[i])`) is kept as an explicit manual loop (NOT converted to `conj!(project!!(...))`) so it remains bit-identical even against `zdotc` FMA pairing differences (R-NUM5). `gkl.jl:228` changes numerics only for out-of-place / copy-in vectors; `prevpow` changes behavior only for `n > 4096` (previously `DomainError`). `lsmr.jl:81,87` (`view(Vv, 1:length(V))` and `if length(V) < K`) is bit-identical on normal runs and prevents `DimensionMismatch`/`BoundsError` after early `α <= tol` or `β <= tol` (R-NUM4). `bit_identity.jl` runs at `JULIA_NUM_THREADS = 1`, where `OrthonormalBasis` MUST remain bit-identical. Note: `lanczos.jl:331-335,368-372` and `golubye.jl:235-239,274-278` are **NOT** exceptions — overwriting `s` is intentional and those MGS loops stay untouched (see §7 item 10, R-NUM1, and OQ-6).
2. **Zero allocation regression**: Warm-path `@allocated` for `LanczosIterator`/`ArnoldiIterator` `expand!`, `shrink!`, `initialize!`, and `eigsolve`/`linsolve`/`svdsolve` with `OrthonormalBasisSpec()` MUST be `<=` commit `fdc8803` on the same Julia version and thread count (measure after warm-up — R-INT11). Preallocating with `allocate_basis(OrthonormalBasisSpec(), v, maxdim)` calls `sizehint!(Vector{T}(), maxdim)` up front, which may strictly *reduce* allocations.
3. **Verification method**: Generate reference snapshots from a clean `fdc8803` worktree on `cloudtop-2` at **1 thread** (`JULIA_NUM_THREADS=1`, `JULIA_NO_SYSIMAGE=1`) as plain-text hex (`reinterpret(UInt64, x)`) plus `VERSION` and BLAS config metadata in `test/basis/snapshots_fdc8803.jl` (R-INT11). `bit_identity.jl` asserts are guarded by `get_num_threads() == 1` (or wrapped in `disable_threads()` with `try`/`finally`), checking `vals`, `vecs`, `info.normres`, `info.numiter`, `info.numops`, and warmed `@allocated` baselines. Multi-threaded runs (`JULIA_NUM_THREADS=4`, asserting `Threads.nthreads() == 4` at the start of the 4-thread gate — R-INT11 NB) test thread-safety and tolerance equivalence (not strict bit-identity for §7 item 8 manual loops).
4. **Type stability & ambiguities**: All new constructors, `allocate_basis`, and hot-path kernels remain `@inferred`-clean. `Aqua.test_all(KrylovKit; ambiguities = false)` and `Aqua.test_ambiguities([KrylovKit, Base, Core]; exclude = [Base.:(==)])` pass (`test/aqua.jl:2-4`), and downstream `Test.detect_ambiguities(MPSKit, KrylovKit)` MUST remain empty.

---

## 2. Selection, Algorithm Structs, Selectors & Iterators

### 2.1 Basis Spec Hierarchy

**Name decision**: We choose **`AbstractBasisSpec`** (concrete default **`OrthonormalBasisSpec()`**, built-in strided **`StridedBasisSpec(...)`**) — matching the discovery digest (`D1`) and distinguishing lightweight, immutable **factory specifications** ("how to allocate a basis") from `Basis{T}` instances ("the live storage container") and from `KrylovAlgorithm` ("the solver"). By contrast, `src/algorithms.jl` uses `Orthogonalizer` (`ClassicalGramSchmidt()`, `ModifiedGramSchmidt2()`, …) for orthogonalization strategies and `KrylovAlgorithm` (`LinearSolver`, `LeastSquaresSolver`, `EigenSolver`) for solver algorithms.

```julia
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
```

In `module KrylovDefaults` (`src/algorithms.jl:578-586`):

```julia
module KrylovDefaults
    using ..KrylovKit
    const orth = KrylovKit.ModifiedGramSchmidt2() # conservative choice
    const basis = KrylovKit.OrthonormalBasisSpec() # non-Ref for type stability
    const krylovdim = Ref(30)
    const maxiter = Ref(100)
    const blockkrylovdim = Ref(100)
    const tol = Ref(1.0e-12)
    const verbosity = Ref(KrylovKit.WARN_LEVEL)
end
```

`KrylovDefaults.basis` is a `const` singleton (mirroring `KrylovDefaults.orth`, **not** a `Ref`), keeping kwarg constructors type-stable.

**Load order (R-INT1)**: `AbstractBasisSpec` and `OrthonormalBasisSpec` MUST be defined in a new file **`src/basisspec.jl`** (owned by **S1**) included **before** `include("algorithms.jl")` (`src/KrylovKit.jl:163`), because `KrylovDefaults.basis = KrylovKit.OrthonormalBasisSpec()` and the 8 algorithm structs in `src/algorithms.jl` reference `AbstractBasisSpec`/`OrthonormalBasisSpec` at module load time. `allocate_basis(::OrthonormalBasisSpec, v, maxdim)` remains in `src/orthonormal.jl`.

Exports added to `src/KrylovKit.jl`:
- In **S1**: `AbstractBasisSpec`, `OrthonormalBasisSpec` only.
- In **S5** (when `StridedBasis` lands): `StridedBasisSpec`.

> **`src/deprecated.jl` untouched (R-NUM NB)**: Leave `src/deprecated.jl` unchanged.
> **Aqua arities (R-NUM NB)**: Keep all positional and kwarg constructor arities strictly distinct so `Aqua.test_ambiguities` remains clean.

To match `src/KrylovKit.jl:30-42` (where `Basis` and `OrthonormalBasis` are not exported), `Basis`, `OrthonormalBasis`, `StridedBasis`, `allocate_basis`, `flatstorage`, `flatcompatible`, `wrapflat`, `innerweights`, `flatalloc`, and `copy_factorization` stay qualified in the `KrylovKit` namespace. See Open Question OQ-1.

### 2.2 Algorithm Struct Changes (8 Algorithms)

Field `basis::B` is **appended last** and type parameter `B <: AbstractBasisSpec` is **appended last** on the 8 basis-using algorithms in `src/algorithms.jl`. Structural `==` is preserved automatically because all fields remain concrete immutable values.

Short-recurrence solvers (`CG`, `MINRES`, `BiCG`, `BiCGStab`) and `JacobiDavidson` are **unchanged**.

| Struct | Source Line | New Definition (Field Order & Type Params) |
| :--- | :--- | :--- |
| `Lanczos` | `src/algorithms.jl:108-115` | `struct Lanczos{O<:Orthogonalizer, S<:Real, B<:AbstractBasisSpec} <: KrylovAlgorithm`<br>`(orth::O, krylovdim::Int, maxiter::Int, tol::S, eager::Bool, verbosity::Int, basis::B)` |
| `BlockLanczos` | `src/algorithms.jl:150-158` | `struct BlockLanczos{O<:Orthogonalizer, S<:Real, B<:AbstractBasisSpec} <: KrylovAlgorithm`<br>`(orth::O, krylovdim::Int, maxiter::Int, tol::S, qr_tol::S, eager::Bool, verbosity::Int, basis::B)` |
| `GKL` | `src/algorithms.jl:190-197` | `struct GKL{O<:Orthogonalizer, S<:Real, B<:AbstractBasisSpec} <: KrylovAlgorithm`<br>`(orth::O, krylovdim::Int, maxiter::Int, tol::S, eager::Bool, verbosity::Int, basis::B)` |
| `Arnoldi` | `src/algorithms.jl:233-240` | `struct Arnoldi{O<:Orthogonalizer, S<:Real, B<:AbstractBasisSpec} <: KrylovAlgorithm`<br>`(orth::O, krylovdim::Int, maxiter::Int, tol::S, eager::Bool, verbosity::Int, basis::B)` |
| `BiArnoldi` | `src/algorithms.jl:272-279` | `struct BiArnoldi{O<:Orthogonalizer, S<:Real, B<:AbstractBasisSpec} <: KrylovAlgorithm`<br>`(orth::O, krylovdim::Int, maxiter::Int, tol::S, eager::Bool, verbosity::Int, basis::B)` |
| `GolubYe` | `src/algorithms.jl:306-312` | `struct GolubYe{O<:Orthogonalizer, S<:Real, B<:AbstractBasisSpec} <: KrylovAlgorithm`<br>`(orth::O, krylovdim::Int, maxiter::Int, tol::S, verbosity::Int, basis::B)` |
| `GMRES` | `src/algorithms.jl:392-399` | `struct GMRES{O<:Orthogonalizer, S<:Real, B<:AbstractBasisSpec} <: LinearSolver`<br>`(orth::O, maxiter::Int, krylovdim::Int, tol::S, verbosity::Int, deflationdim::Int, basis::B)` |
| `LSMR` | `src/algorithms.jl:530-536` | `struct LSMR{O<:Orthogonalizer, S<:Real, B<:AbstractBasisSpec} <: LeastSquaresSolver`<br>`(orth::O, maxiter::Int, krylovdim::Int, tol::S, verbosity::Int, basis::B)` |

### 2.3 Backward-Compatible & Full-Arity Constructors

Every struct above keeps:
1. Its **default full-arity positional constructor** (for `ConstructionBase.constructorof` / `Accessors.@set`, e.g. `MPSKit` `dynamictols.jl:113-126`, `integrators.jl:39`).
2. Its **old N-arg positional outer constructor(s)** defaulting `basis = KrylovDefaults.basis` (and `deflationdim = 0` for `GMRES`).
3. Its **old 2-param `Alg{O,S}(...)` constructor(s)** where needed — specifically `GMRES{O,S}` tested at `test/linsolve.jl:290,293`.
4. Its **kwarg constructor** adding `basis::AbstractBasisSpec = KrylovDefaults.basis`.

| Algorithm | Required Backward-Compat Outer Constructors | Kwarg Default Added |
| :--- | :--- | :--- |
| `Lanczos` | `Lanczos(orth, krylovdim, maxiter, tol, eager, verbosity)` -> `(..., KrylovDefaults.basis)`<br>`Lanczos{O,S}(orth, krylovdim, maxiter, tol, eager, verbosity) where {O,S}` -> `Lanczos{O,S,typeof(KrylovDefaults.basis)}(..., KrylovDefaults.basis)` | `basis::AbstractBasisSpec = KrylovDefaults.basis` |
| `BlockLanczos` | `BlockLanczos(orth, krylovdim, maxiter, tol, qr_tol, eager, verbosity)` -> `(..., KrylovDefaults.basis)`<br>`BlockLanczos{O,S}(orth, krylovdim, maxiter, tol, qr_tol, eager, verbosity) where {O,S}` | `basis::AbstractBasisSpec = KrylovDefaults.basis` |
| `GKL` | `GKL(orth, krylovdim, maxiter, tol, eager, verbosity)` -> `(..., KrylovDefaults.basis)`<br>`GKL{O,S}(orth, krylovdim, maxiter, tol, eager, verbosity) where {O,S}` | `basis::AbstractBasisSpec = KrylovDefaults.basis` |
| `Arnoldi` | `Arnoldi(orth, krylovdim, maxiter, tol, eager, verbosity)` -> `(..., KrylovDefaults.basis)`<br>`Arnoldi{O,S}(orth, krylovdim, maxiter, tol, eager, verbosity) where {O,S}` | `basis::AbstractBasisSpec = KrylovDefaults.basis` |
| `BiArnoldi` | `BiArnoldi(orth, krylovdim, maxiter, tol, eager, verbosity)` -> `(..., KrylovDefaults.basis)`<br>`BiArnoldi{O,S}(orth, krylovdim, maxiter, tol, eager, verbosity) where {O,S}` | `basis::AbstractBasisSpec = KrylovDefaults.basis` |
| `GolubYe` | `GolubYe(orth, krylovdim, maxiter, tol, verbosity)` -> `(..., KrylovDefaults.basis)`<br>`GolubYe{O,S}(orth, krylovdim, maxiter, tol, verbosity) where {O,S}` | `basis::AbstractBasisSpec = KrylovDefaults.basis` |
| `GMRES` | `GMRES(orth, maxiter, krylovdim, tol, verbosity)` -> `(..., 0, KrylovDefaults.basis)`<br>`GMRES(orth, maxiter, krylovdim, tol, verbosity, deflationdim)` -> `(..., KrylovDefaults.basis)`<br>`GMRES{O,S}(orth, maxiter, krylovdim, tol, verbosity) where {O,S}` -> `(..., 0, KrylovDefaults.basis)`<br>`GMRES{O,S}(orth, maxiter, krylovdim, tol, verbosity, deflationdim) where {O,S}` -> `(..., KrylovDefaults.basis)` | `basis::AbstractBasisSpec = KrylovDefaults.basis` |
| `LSMR` | `LSMR(orth, maxiter, krylovdim, tol, verbosity)` -> `(..., KrylovDefaults.basis)`<br>`LSMR{O,S}(orth, maxiter, krylovdim, tol, verbosity) where {O,S}` | `basis::AbstractBasisSpec = KrylovDefaults.basis` |

> **ConstructionBase / Accessors note**: No explicit `ConstructionBase` dependency is needed. Because `basis` is the last field in struct order and no inner constructor restricts arity, `Base.typename(T).wrapper(args...)` works with full arity for all 8 structs, preserving `alg.basis` across `Accessors.@set alg.tol = ...`.

> **GMRES check**: `GMRES(; ...)` keeps its `0 <= deflationdim < krylovdim` validation (`src/algorithms.jl:414-415`).

### 2.4 Selector Changes

| Selector / Wrapper | File:Lines | Change |
| :--- | :--- | :--- |
| `eigselector(f, T; ...)` | `src/eigsolve/eigsolve.jl:239-284` | Add kwarg `basis::AbstractBasisSpec = KrylovDefaults.basis`; forward `basis = basis` into `BlockLanczos`, `Lanczos`, `Arnoldi`. |
| `eigselector(A::AbstractMatrix, T; ...)` | `src/eigsolve/eigsolve.jl:285-330` | Same as above. |
| `linselector(f, b, T; ...)` | `src/linsolve/linsolve.jl:125-154` | Add kwarg `basis::AbstractBasisSpec = KrylovDefaults.basis` (and `alg_rrule = nothing` per §7 item 10); **ignore `basis` when returning `CG`**; forward `basis = basis` into `GMRES`. |
| `linselector(A::AbstractMatrix, b, T; ...)` | `src/linsolve/linsolve.jl:155-185` | Same as above. |
| `bieigsolve(f, v₀, w₀, howmany, which; ...)` | `src/eigsolve/biarnoldi.jl:119-133` | Add kwarg `basis::AbstractBasisSpec = KrylovDefaults.basis`; forward `basis` into `BiArnoldi(; orth, krylovdim, maxiter, tol, eager, verbosity, basis)`. |
| `geneigselector` | `src/eigsolve/geneigsolve.jl:199-224` | Already forwards `kwargs...` to `GolubYe(; kwargs...)` — no change needed. |
| `svdsolve` | `src/eigsolve/svdsolve.jl:138-143` | Already forwards `kwargs...` to `GKL(; kwargs...)` — no change needed. |
| `lssolve` | `src/lssolve/lssolve.jl:101-110` | Already forwards `kwargs...` to `LSMR(; tol = tol, kwargs...)` — no change needed. |
| `exponentiate` / `expintegrator` | `src/matrixfun/exponentiate.jl:83`, `expintegrator.jl:101-106` | Already forward `kwargs...` to `eigselector` — no change needed. |

### 2.5 `alg_rrule` Propagation Sites (All 6)

Each default `alg_rrule = Arnoldi(; ...)` construction MUST add `basis = alg.basis` (or `basis = alg_primal.basis`):

| File | Lines | Field Copy Source |
| :--- | :--- | :--- |
| `src/eigsolve/eigsolve.jl` | `228-234` | `basis = alg.basis` |
| `src/eigsolve/lanczos.jl` | `3-9` | `basis = alg.basis` |
| `src/eigsolve/blocklanczos.jl` | `3-9` | `basis = alg.basis` |
| `src/eigsolve/svdsolve.jl` | `147-154` | `basis = alg.basis` |
| `ext/KrylovKitChainRulesCoreExt/eigsolve.jl` | `9-16` | `basis = alg_primal.basis` |
| `ext/KrylovKitChainRulesCoreExt/svdsolve.jl` | `5-12` | `basis = alg_primal.basis` |

> **AD vector type safety**: Reverse-mode pullbacks construct augmented `Tuple` vectors (`(w, x)`, `(x, y, z)`) in `ext/KrylovKitChainRulesCoreExt/eigsolve.jl:156,281,395` and `svdsolve.jl:140,247`. Because `alg_rrule` inherits `basis`, `allocate_basis` MUST fall back to `OrthonormalBasis` for unsupported vector types (§3.2).

### 2.6 Iterator & Factorization Type Changes

**Factorizations** become parameterized on the basis type `VB <: Basis{T}` (keeping field names `V`, `U`, `αs`, `βs`, `H`, `r`, `k` unchanged for downstream consumers such as `MPSKitTaSK`):

| Factorization | Source Line | New Definition |
| :--- | :--- | :--- |
| `LanczosFactorization` | `src/factorizations/lanczos.jl:31-37` | `mutable struct LanczosFactorization{T, S<:Real, VB<:Basis{T}} <: KrylovFactorization{T, S}` (`V::VB`) |
| `ArnoldiFactorization` | `src/factorizations/arnoldi.jl:31-36` | `mutable struct ArnoldiFactorization{T, S, VB<:Basis{T}} <: KrylovFactorization{T, S}` (`V::VB`) |
| `BlockLanczosFactorization` | `src/factorizations/blocklanczos.jl:89-96` | `mutable struct BlockLanczosFactorization{T, S<:Number, SR<:Real, VB<:Basis{T}} <: KrylovFactorization{T, S}` (`V::VB`) |
| `GKLFactorization` | `src/factorizations/gkl.jl:31-38` | `mutable struct GKLFactorization{TU, TV, S<:Real, BU<:Basis{TU}, BV<:Basis{TV}}` (`U::BU`, `V::BV`) |
| `BiArnoldiFactorization` | `src/factorizations/biarnoldi.jl:1-4` | `mutable struct BiArnoldiFactorization{T, S, VB<:Basis{T}} <: KrylovFactorization{T, S}` (`VH::ArnoldiFactorization{T,S,VB}`, `WK::ArnoldiFactorization{T,S,VB}`) *(frozen to a single `VB` parameter; `v₀` and `w₀` share the same `basis` spec and vector type `T` in `BiArnoldiIterator`.)* |

*Note*: `GKLFactorization` keeps `Base.eltype(::Type{<:GKLFactorization{<:Any,<:Any,S}}) = S` and `BiArnoldiFactorization` keeps `Base.eltype(::Type{<:BiArnoldiFactorization{<:Any,S}}) = S` unchanged.

**Iterators** gain `basis::B` (default `KrylovDefaults.basis`) and `maxdim::Int` (default `KrylovDefaults.krylovdim[]` where not already present; `BlockLanczosIterator` already has `maxdim::Int`).

> **Inner constructor rule (NB-2)**: Adding a parameterized inner constructor suppresses Julia's default unparameterized outer constructor. S3 MUST explicitly define the **unparameterized** full-arity outer constructor alongside the compat default constructor for `LanczosIterator` (`lanczos.jl:134`), `GKLIterator` (`gkl.jl:151`), and `BlockLanczosIterator` (`blocklanczos.jl:140`).

| Iterator | Current Fields (Line) | New Fields & Compat Outer Constructors |
| :--- | :--- | :--- |
| `LanczosIterator` | `(operator, x₀, orth, keepvecs)` (`lanczos.jl:129-151`) | `(operator::F, x₀::T, orth::O, keepvecs::Bool, basis::B, maxdim::Int)`<br>Compat: `LanczosIterator(f, x₀, orth = KrylovDefaults.orth, keepvecs = true; basis = KrylovDefaults.basis, maxdim = KrylovDefaults.krylovdim[])` (keeps **3-arg positional** `LanczosIterator(f, x₀, orth)` used by `MPSKitTaSK` `algorithm.jl:179`!).<br>**Explicit unparameterized full-arity outer ctor (S3)**: `LanczosIterator(f::F, x₀::T, orth::O, keepvecs::Bool, basis::B, maxdim::Int) where {F, T, O<:Orthogonalizer, B<:AbstractBasisSpec} = LanczosIterator{F,T,O,B}(f, x₀, orth, keepvecs, basis, maxdim)` (do **not** add an ambiguous 5-arg positional overload). |
| `ArnoldiIterator` | `(operator, x₀, orth)` (`arnoldi.jl:111-116`) | `(operator::F, x₀::T, orth::O, basis::B, maxdim::Int)`<br>Compat: `ArnoldiIterator(f, x₀, orth = KrylovDefaults.orth; basis = KrylovDefaults.basis, maxdim = KrylovDefaults.krylovdim[])` + full 5-arg positional (no inner ctor, so Julia generates it automatically). |
| `BlockLanczosIterator` | `(operator, x₀, maxdim, orth, qr_tol)` (`blocklanczos.jl:135-158`) | `(operator::F, x₀::Block{T}, maxdim::Int, orth::O, qr_tol::S, basis::B)`<br>Compat: `BlockLanczosIterator(f, x₀, maxdim, orth = KrylovDefaults.orth, qr_tol = KrylovDefaults.tol[]; basis = KrylovDefaults.basis)`.<br>**Explicit unparameterized full-arity outer ctor (S3)**: `BlockLanczosIterator(f::F, x₀::Block{T}, maxdim::Int, orth::O, qr_tol::S, basis::B) where {F, T, O<:Orthogonalizer, S<:Real, B<:AbstractBasisSpec} = BlockLanczosIterator{F,T,O,S,B}(f, x₀, maxdim, orth, qr_tol, basis)`. |
| `GKLIterator` | `(operator, u₀, orth, keepvecs)` (`gkl.jl:146-164`) | `(operator::F, u₀::TU, orth::O, keepvecs::Bool, basis::B, maxdim::Int)`<br>Compat: `GKLIterator(f, u₀, orth = KrylovDefaults.orth, keepvecs = true; basis = KrylovDefaults.basis, maxdim = KrylovDefaults.krylovdim[])`.<br>**Explicit unparameterized full-arity outer ctor (S3)**: `GKLIterator(f::F, u₀::TU, orth::O, keepvecs::Bool, basis::B, maxdim::Int) where {F, TU, O<:Orthogonalizer, B<:AbstractBasisSpec} = GKLIterator{F,TU,O,B}(f, u₀, orth, keepvecs, basis, maxdim)`. |
| `BiArnoldiIterator` | `(iterVH, iterWK)` (`biarnoldi.jl:21-36`) | Unchanged fields (carries `basis` & `maxdim` inside `iterVH`, `iterWK`).<br>Compat: `BiArnoldiIterator(f, v₀, w₀ = v₀, orth = KrylovDefaults.orth; basis = KrylovDefaults.basis, maxdim = KrylovDefaults.krylovdim[])` and 5-arg positional `(f, v₀, w₀, orth1, orth2; basis = ..., maxdim = ...)` kept intact (R-NUM NB). |

> **Capacity hint on standalone iterators**: When a user iterates `LanczosIterator(A, x₀; basis = MyBasisSpec(), maxdim = 50)` directly, `maxdim` tells `allocate_basis` how many slots to preallocate. If `maxdim` is left at the default (`KrylovDefaults.krylovdim[]`) and the user exceeds it, a fixed-capacity basis throws an error (see §4.1), while `OrthonormalBasis` grows dynamically as before. For `expand!` inside `GMRES`, callers MUST pass `maxdim = krylovdim + 1` (not `krylovdim`).

### 2.7 Usage Example

```julia
# High-level solver with custom basis spec
vals, vecs, info = eigsolve(A, x0, 3, :SR; basis = MyBasisSpec())

# Explicit algorithm construction
alg = Lanczos(; krylovdim = 40, tol = 1e-10, basis = StridedBasisSpec())
vals, vecs, info = eigsolve(A, x0, 3, :SR, alg)

# Direct iterator construction (3-arg form still works with default OrthonormalBasisSpec())
iter_default = LanczosIterator(A, x0, ModifiedGramSchmidt2())
iter_custom  = LanczosIterator(A, x0, ModifiedGramSchmidt2(); basis = MyBasisSpec(), maxdim = 41)
```

---

## 3. `allocate_basis` Contract & Capacity Table

### 3.1 Signature & Semantics

```julia
"""
    allocate_basis(spec::AbstractBasisSpec, v::T, maxdim::Int) -> Basis{T}

Allocate an **empty** (`length(b) == 0`) basis capable of storing up to `maxdim` vectors
of type `T` (same space/shape/device as prototype vector `v`).

Called **after** the first operator application, so `v` already has its final promoted
vector type (e.g. complex promotion, `RealVec`, or GKL domain vector type `TV`).
"""
function allocate_basis(::OrthonormalBasisSpec, v::T, maxdim::Int) where {T}
    b = OrthonormalBasis{T}()
    sizehint!(b, maxdim)
    return b
end
```

Contract invariants:
- `allocate_basis` MUST return an **empty** basis (`length(b) == 0`) with reserved capacity for `maxdim` elements.
- `v` is a **prototype** only — `allocate_basis` MUST NOT retain a reference to `v` or push `v` into `b` (callers push `v` explicitly after allocation).
- `maxdim >= 1`.
- Because `allocate_basis` is called *after* the first operator application (`apply(operator, x₀)`), scalar/eltype promotion is already resolved (`v` has the final type `T`, e.g. `ComplexF64` even if `x₀` was `Float64` and `A` was complex). Therefore **KrylovKit does not define or need a `promote_basis` hook**.

### 3.2 Fallback Rules for Unsupported Vector Types

Solvers regularly wrap or combine vectors into types that custom bases may not support:
- `Tuple` vectors (created by `ChainRulesCore.rrule` in `eigsolve`/`svdsolve` pullbacks, and by `RecursiveVec(...)` which is deprecated to `tuple(...)` at `src/deprecated.jl:1`)
- `RealVec{V}` (`= InnerProductVec{typeof(_realinner), V}`, `src/KrylovKit.jl:254`)
- `InnerProductVec{F, V}` (`src/innerproductvec.jl:18`)
- Arbitrary `VectorInterface`-only types (e.g. `MinimalVec`)

Rules:
1. A custom `AbstractBasisSpec` MAY override `allocate_basis(spec, v::T, maxdim::Int)` to return `allocate_basis(OrthonormalBasisSpec(), v, maxdim)` whenever `T` is unsupported (e.g., `StridedBasisSpec` checks `flatstorage(v) === nothing` and degrades silently to `OrthonormalBasis{T}`).
2. Specs MUST NOT throw on `Tuple`, `RealVec`, or `InnerProductVec` unless the user explicitly requested a strict mode (e.g., optional `strict::Bool = false` on a downstream spec).
3. Fallback MUST be **type-stable** (decided purely from `typeof(v)` or traits dispatchable on `typeof(v)`, never runtime exceptions).

> Note on `RealVec` / `InnerProductVec`: If `flatstorage(v::InnerProductVec)` is not defined, it inherits `flatstorage(::Any) = nothing` and falls back to `OrthonormalBasis` automatically. This guarantees `realeigsolve`, `reallinsolve`, and `reallssolve` are always safe even when a custom spec is passed.

### 3.3 Capacity Table

| Algorithm / Call Site | Vector Type(s) | Required `maxdim` | Reason |
| :--- | :--- | :--- | :--- |
| `Lanczos` (`eigsolve`, `expintegrator`) | `T` | `krylovdim + 1` *(safe)* / `krylovdim` *(if push after shrink)* | **Important**: `src/eigsolve/lanczos.jl:106-112` writes `B[keep + 1] = ...` with `keep < krylovdim`, so `krylovdim` suffices; **verify** `keep + 1 <= krylovdim` always holds (true since `converged < howmany <= krylovdim` ⇒ `keep = div(3*krylovdim + 2*converged, 5) < krylovdim`). With `LanczosIterator` directly, `expand!` runs up to `krylovdim`. |
| `Arnoldi` (`eigsolve`, `schursolve`, `realeigsolve`, `expintegrator`) | `T` | `krylovdim` | `keep < krylovdim`, `B[keep + 1]` is in `1:krylovdim` (`src/eigsolve/arnoldi.jl:437-441`). |
| `BiArnoldi` (`bieigsolve`) | `T` (×2: `VH`, `WK`) | `krylovdim` | Same as `Arnoldi` (`src/eigsolve/biarnoldi.jl:424-439`). |
| `GKL` (`svdsolve`) | `TU`, `TV` (two bases) | `krylovdim` | `U[keep + 1]` with `keep < krylovdim` (`src/eigsolve/svdsolve.jl:247`). |
| `GMRES` & `GMRES-DR` (`linsolve`) | `T` | **`krylovdim + 1`** | `push!(V, scale!!(w, 1/normres(fact)))` at `src/linsolve/gmres.jl:113` and `gmres.jl:240` happens when `k == krylovdim`! **Fixes off-by-one bug at `src/linsolve/gmres.jl:44` (`sizehint!(fact, alg.krylovdim)` → `alg.krylovdim + 1`).** |
| `GolubYe` (`geneigsolve`) | `T` (plus `BV::Vector{T}`) | **`krylovdim + 1`** | Appends LOPCG correction `vold` at `K == krylovdim - converged` (`src/eigsolve/golubye.jl:33-34,58-73`), matching existing `sizehint!(V, krylovdim + 1)`. |
| `LSMR` (`lssolve`) | `T` | `krylovdim` | Ring buffer of length `K = alg.krylovdim`: `V[mod1(numiter + 1, K)] = v` (`src/lssolve/lsmr.jl:86-91`). **Fix (R-NUM4)**: guard `src/lssolve/lsmr.jl:81` to `orthogonalize!!(v, V, view(Vv, 1:length(V)), alg.orth)` and `lsmr.jl:87` to `if length(V) < K` (instead of `numiter < K`), fixing `DimensionMismatch`/`BoundsError` after an early `α <= tol` or `β <= tol` while remaining bit-identical on normal runs. |
| `BlockLanczos` (`eigsolve`) | `T` | **`krylovdim + bs`** | Already passed as `maxdim = krylovdim + bs` at `src/eigsolve/blocklanczos.jl:20`. (`R_new` at line 95 stays `OrthonormalBasis`.) |

### 3.4 Exact `allocate_basis` Call-Site List

| File | Line | Allocation Today | Replacement |
| :--- | :--- | :--- | :--- |
| `src/factorizations/arnoldi.jl` | `169` | `V = OrthonormalBasis([v])` | `V = allocate_basis(iter.basis, v, iter.maxdim); push!(V, v)` |
| `src/factorizations/lanczos.jl` | `215` | `V = OrthonormalBasis([v])` | `V = allocate_basis(iter.basis, v, iter.keepvecs ? iter.maxdim : 2); push!(V, v)` *(R-MEM NB: `keepvecs = false` allocates `maxdim = 2`)* |
| `src/factorizations/blocklanczos.jl` | `178` | `V = OrthonormalBasis(X₁.vec)` | `V = allocate_basis(iter.basis, first(X₁), iter.maxdim); push!(V, X₁)` |
| `src/factorizations/gkl.jl` | `206-207` | `U = OrthonormalBasis([u])`<br>`V = OrthonormalBasis([v])` | `U = allocate_basis(iter.basis, u, iter.keepvecs ? iter.maxdim : 2); push!(U, u)`<br>`V = allocate_basis(iter.basis, v, iter.keepvecs ? iter.maxdim : 2); push!(V, v)` *(R-MEM NB: `keepvecs = false` allocates `maxdim = 2`)* |
| `src/eigsolve/golubye.jl` | `31` | `V = OrthonormalBasis([v])` | `V = allocate_basis(alg.basis, v, krylovdim + 1); push!(V, v)` (`BV` stays `Vector{typeof(bv)}`) |
| `src/lssolve/lsmr.jl` | `33` | `V = OrthonormalBasis([v])` | `V = allocate_basis(alg.basis, v, alg.krylovdim); push!(V, v)` |
| `src/eigsolve/blocklanczos.jl` | `95` | `R_new = OrthonormalBasis(fact.R.vec[1:bs_R])` | **Unchanged** (temp residual block wrapper; D2). |

And solver iterator construction sites pass `basis = alg.basis, maxdim = ...`:
- `src/eigsolve/lanczos.jl:19` (`maxdim = krylovdim`)
- `src/eigsolve/arnoldi.jl:356` (`maxdim = krylovdim`)
- `src/eigsolve/blocklanczos.jl:20` (`maxdim = krylovdim + bs`)
- `src/eigsolve/biarnoldi.jl:207` (`maxdim = krylovdim`)
- `src/eigsolve/svdsolve.jl:164` (`maxdim = krylovdim`)
- `src/linsolve/gmres.jl:42,149` (`maxdim = krylovdim + 1`; **fix line 44** `sizehint!(fact, alg.krylovdim + 1)`)
- `src/matrixfun/expintegrator.jl:171,173,313,315` (`maxdim = krylovdim`)

---

## 4. The `Basis{T}` Method Contract

### 4.1 Required Primitives

Any concrete subtype `MyBasis{T} <: Basis{T}` MUST implement these methods:

| Method | Signature | Semantics & Aliasing Contract |
| :--- | :--- | :--- |
| `length` | `Base.length(b::MyBasis)::Int` | Current number of stored vectors (`0 <= length(b) <= capacity`). |
| `getindex` | `Base.getindex(b::MyBasis{T}, i::Integer)::T` | Return vector at 1-based slot `i`. **Copy-in / view-backed contract**: the returned object MUST remain valid until the next mutation of slot `i` (e.g., `setindex!(b, v, i)`, `pop!`, `popfirst!`, `resize!`, `empty!`). **MUST be safe with ≥ 2 slots live simultaneously** for single-vector algorithms (`lanczosrecurrence` holds `V[end]` and `V[end - 1]`; `rmul!(b, ::Givens)` holds `b[G.i1]` and `b[G.i2]`), and **≥ `2 * bs_max` slots live simultaneously** for `BlockLanczos` (R-MEM3: `block_lanczosrecurrence` at `src/factorizations/blocklanczos.jl:248-259` holds `bs` vectors of `X` plus `bs_prev` vectors of `Xprev` live simultaneously). Small-pool bases with fewer than `2 * bs_max` slots MUST return copies. |
| `setindex!` | `Base.setindex!(b::MyBasis{T}, v::T, i::Integer)` | Store `v` at slot `i` (`1 <= i <= length(b)`). **Copy-in allowed**: callers MUST NOT rely on subsequent mutation of `v` being reflected in `b[i]`, nor vice versa. Return `b` (matching `Base.setindex!`). *(Note: argument order is `(b, v, i)` — fixes swapped arg names at `src/orthonormal.jl:42`!)* |
| `push!` | `Base.push!(b::MyBasis{T}, v::T)` | Append `v` at slot `length(b) + 1`, mutating `b` in place. Copy-in allowed. Return `b` (callers ignore return value, but returning `b` matches `Base`). **Capacity overflow**: throw `ArgumentError` or `BoundsError` (for fixed-capacity bases) or grow (for dynamic bases like `OrthonormalBasis`). |
| `pop!` | `Base.pop!(b::MyBasis{T})::T` | Remove and return the last vector as an **OWNED** vector (MUST remain valid after subsequent mutations/slot reuse of `b`, because `shrink!` does `r = pop!(V); ...; state.r = scale!!(r, β)` at `lanczos.jl:281,289`, `arnoldi.jl:227,234`, `gkl.jl:281,289`). Must NOT alias internal reusable slot memory. |
| `empty!` | `Base.empty!(b::MyBasis)` | Remove all vectors (`length(b) == 0`), preserving allocated capacity if applicable. Return `b`. |
| `resize!` | `Base.resize!(b::MyBasis, k::Int)` | **Shrink-only** in KrylovKit (`k <= length(b)`). Throw `ArgumentError` if `k > length(b)` for fixed-capacity bases (or behave as `Vector` for `OrthonormalBasis`). Return `b`. |
| `popfirst!` | `Base.popfirst!(b::MyBasis{T})::T` | Remove and return the first vector as an owned vector. **Only called by `LanczosIterator(keepvecs = false)`** (`src/factorizations/lanczos.jl:264`). On `StridedBasis`, `popfirst!` **invalidates all outstanding views** (R-MEM4). When `keepvecs = false`, callers allocate `maxdim = 2` (R-MEM NB). Bases that do not support `popfirst!` may throw an informative error if `keepvecs = false` is used. |
| `sizehint!` | `Base.sizehint!(b::MyBasis, n::Int)` | Reserve capacity for at least `n` vectors; return `b`. Default fallback on `Basis` is a no-op returning `b`. |

> **`OrthonormalBasis` range indexing (NB-1)**: Keep the **untyped** `Base.getindex(b::OrthonormalBasis, i) = getindex(b.basis, i)` in `src/orthonormal.jl:41` — range indexing on `OrthonormalBasis` is used directly in `test/factorize.jl:388` (`V0 = fact.V[1:k]`). Only *custom* `Basis{T}` subtypes are exempt from implementing range `getindex`: in `src/factorizations/blocklanczos.jl:248,252`, replace `V[(k - bs + 1):k]` and `V[(k - bs_prev - bs + 1):(k - bs)]` with `[V[i] for i in ...]` (or `Block([V[i] for i in ...])`) so custom bases do **not** need range `getindex`.

> **All 19 recurrence helpers generalized from `::OrthonormalBasis` to `::Basis` (R-NUM1)**:
> - **S3** (13 helpers):
>   - `lanczosrecurrence` × 6 (`src/factorizations/lanczos.jl:295,304,313,325,339,357`)
>   - `arnoldirecurrence!!` × 1 (`src/factorizations/arnoldi.jl:239`)
>   - `block_lanczosrecurrence` × 1 (`src/factorizations/blocklanczos.jl:242`)
>   - `gklrecurrence` × 5 (`src/factorizations/gkl.jl:294,308,324,347,374`, both `U::Basis` and `V::Basis`)
> - **S4** (6 helpers):
>   - `golubyerecurrence` × 6 (`src/eigsolve/golubye.jl:194,205,215,228,243,262`)

> **`push!(V::Basis{T}, b::Block{T})`**: Provided as a generic fallback on `Basis{T}` looping `push!(V, b[i])` for `i in 1:length(b)`.

### 4.2 Generic Fallbacks Provided on `Basis{T}`

Moved from `OrthonormalBasis` (`src/orthonormal.jl`, `src/dense/givens.jl`, `src/dense/reflector.jl`, `src/factorizations/blocklanczos.jl`) to `Basis{T}` so a minimal basis only needs the §4.1 primitives:

| Method | Generic Implementation Strategy on `Basis{T}` |
| :--- | :--- |
| `Base.IteratorSize(::Type{<:Basis})` | `Base.HasLength()` |
| `Base.IteratorEltype(::Type{<:Basis})` | `Base.HasEltype()` |
| `Base.eltype(::Type{<:Basis{T}}) where {T}` | `T` *(fixes missing `eltype(::Type)` — §7 item 6)* |
| `Base.eltype(b::Basis)` | `eltype(typeof(b))` |
| `Base.firstindex(::Basis)` | `1` |
| `Base.lastindex(b::Basis)` | `length(b)` |
| `Base.first(b::Basis)` | `b[firstindex(b)]` |
| `Base.last(b::Basis)` | `b[lastindex(b)]` |
| `Base.iterate(b::Basis, i::Int = 1)` | `i > length(b) ? nothing : (b[i], i + 1)` |
| `Base.sizehint!(b::Basis, ::Int)` | `return b` (no-op) |
| `Base.push!(b::Basis{T}, blk::Block{T}) where {T}` | `for i in 1:length(blk); push!(b, blk[i]); end; return b` |
| `Base.:*(b::Basis, x::AbstractVector)` | `y = zerovector(first(b), promote_type(scalartype(x), scalartype(first(b)))); return unproject!!(y, b, x)` |
| `project!!` | Serial loop (or threaded iff `is_threadsafe_basis(b)`): `y[j] = (β == 0 ? α * inner(b[r[j]], x) : β * y[j] + α * inner(b[r[j]], x))` |
| `unproject!!` | VectorInterface loop: scale `y` by `β`, then `for (i, ri) in enumerate(r); y = add!!(y, b[ri], α * x[i]); end` |
| `rank1update!` | VectorInterface loop with explicit write-back `b[ri] = ...` (`add!!` / `scale!!`) |
| `basistransform!` | Allocate `b2 = [zerovector(b[1]) for _ in 1:n]`, accumulate `U[i,j] * b[i]` (threaded iff `is_threadsafe_basis(b)`), write back `b[j] = b2[j]` for `j in 1:n`. Accepts **rectangular `(m, n)`** where `m == length(b)` and `n <= m`. **Length invariant (B-2)**: MUST leave `length(b)` unchanged at `m`; slots `n+1:m` may hold stale data until overwritten by the caller (callers write `b[keep+1] = ...` then call `shrink!(fact, keep)` — `lanczos.jl:107-112`, `arnoldi.jl:438-441`, `biarnoldi.jl:424-439`, `svdsolve.jl:232-248`, `gmres.jl:240-246`). |
| `orthogonalize!!` / `reorthogonalize!!` / `orthonormalize!!` | All `ClassicalGramSchmidt`, `ClassicalGramSchmidt2`, `ClassicalGramSchmidtIR`, `ModifiedGramSchmidt`, `ModifiedGramSchmidt2`, `ModifiedGramSchmidtIR` variants generalized from `::OrthonormalBasis{T}` to `::Basis{T}` |
| `block_reorthogonalize!(R::Block{T}, V::Basis{T})` | Loop `for i in 1:length(R), q in V; R[i], _ = orthogonalize!!(R[i], q, ModifiedGramSchmidt()); end` |
| `LinearAlgebra.rmul!(b::Basis, G::Givens)` | `_rmul!(b, G)`: read `q1, q2 = b[G.i1], b[G.i2]`, compute `q1′ = add(q1, q2, -conj(G.s), G.c)`, `q2′ = add!!(q2, q1, G.s, G.c)`, **write back** `b[G.i1] = q1′; b[G.i2] = q2′` |
| `LinearAlgebra.rmul!(b::Basis, H::Householder)` | `w = zerovector(b[first(r)]); w = unproject!!(w, b, v, 1, 0, r); rank1update!(b, w, v, -β, 1, r)` |

> **Critical write-back rule in `_rmul!(b, G)`**: Note `q1′ = add(...)` (out-of-place!) is computed *before* `q2′ = add!!(q2, q1, ...)` so `q1` is never clobbered while reading it. Even if `q1` and `q2` are column views into a `StridedBasis`, `add` allocates a fresh `q1′` before `q2` is mutated. `StridedBasis` overrides `rmul!(::StridedBasis, ::Givens)` to do an in-place zero-alloc column loop (§5.4).

### 4.3 Overridable Performance Kernels

Custom bases (and `OrthonormalBasis` / `StridedBasis`) may override any of the following for BLAS-2/3, batched I/O, or SIMD speedups:

| Kernel | Exact Signature | Mathematical Semantics |
| :--- | :--- | :--- |
| `project!!` | `project!!(y::AbstractVector, b::Basis, x, α::Number = true, β::Number = false, r = Base.OneTo(length(b))) -> y` | `y[j] = β * y[j] + α * inner(b[r[j]], x)` for `j ∈ 1:length(r)` (`length(y) == length(r)`). |
| `unproject!!` | `unproject!!(y, b::Basis, x::AbstractVector, α::Number = true, β::Number = false, r = Base.OneTo(length(b))) -> y` | `y = β * y + α * ∑_i b[r[i]] * x[i]` (`length(x) == length(r)`). Note: if `β == 0`, must treat as hard zero (ignore `NaN`/`Inf` in `y`). |
| `rank1update!` | `rank1update!(b::Basis, y, x::AbstractVector, α::Number = true, β::Number = true, r = Base.OneTo(length(b))) -> b` | `b[r[i]] = β * b[r[i]] + α * y * conj(x[i])` for `i ∈ 1:length(r)`. |
| `basistransform!` | `basistransform!(b::Basis, U::AbstractMatrix) -> b` | Given `U` of size `(m, n)` with `m == length(b)` and `n <= m` (**rectangular `(m+1) × (k+1)` MUST be supported** for GMRES-DR at `src/linsolve/gmres.jl:241`), replace `b[1:n]` with `b[j] ← ∑_{i=1}^m b[i] * U[i, j]`. **Length invariant (B-2)**: `basistransform!` MUST leave `length(b)` unchanged at `m` (do NOT shrink `b` to `n`!). Columns `1:n` hold the transformed vectors; slots `n+1:m` may hold stale data until overwritten by the caller before `shrink!(fact, keep)` (verified at `eigsolve/lanczos.jl:107-112`, `eigsolve/arnoldi.jl:438-441`, `eigsolve/biarnoldi.jl:424-439`, `eigsolve/svdsolve.jl:232-248`, `linsolve/gmres.jl:240-246`). **Edge case for copy-in/mmap bases**: `b[1:n]` must not be partially overwritten while `b[1:m]` is still being read. |
| `rmul!` (Givens) | `LinearAlgebra.rmul!(b::Basis, G::Givens) -> b` | `[b[i1], b[i2]] ← [c*q1 - conj(s)*q2, s*q1 + c*q2]`. |
| `rmul!` (Householder) | `LinearAlgebra.rmul!(b::Basis, H::Householder) -> b` | Apply `I - β * v * v'` from the right on slice `H.r`. |
| `orthogonalize!!` | `orthogonalize!!(v::T, b::Basis{T}, [x::AbstractVector,] alg::Orthogonalizer) -> (v, x)` | Orthogonalize `v` against all vectors in `b`, writing coefficients into `x` (or newly allocated `Vector{S}`). |
| `reorthogonalize!!` | `reorthogonalize!!(v::T, b::Basis{T}, x::AbstractVector, alg::Orthogonalizer) -> (v, x)` | Perform one reorthogonalization pass, accumulating `x .+= s`. |
| `orthonormalize!!` | `orthonormalize!!(v, b::Basis, [x::AbstractVector,] alg::Orthogonalizer) -> (v, β, x)` | Orthogonalize then normalize; returns `(v/β, β, x)`. |
| `block_reorthogonalize!` | `block_reorthogonalize!(R::Block{T}, V::Basis{T}) -> R` | Orthogonalize every vector in block `R` against `V` (enables BLAS-3 GEMM on `StridedBasis` and batched reads on disk bases). |

> **Fast-path preservation**: `OrthonormalBasis` keeps its existing `unproject_linear_multithreaded!`, `rank1update_linear_multithreaded!`, `basistransform_linear_multithreaded!`, and `_rmul_linear!` specializations **restricted to `OrthonormalBasis{<:Array}`** (`unproject_linear_multithreaded!` / `basistransform_linear_multithreaded!` only mutate `y` / newly allocated `b2`, while `rank1update_linear_multithreaded!` and `_rmul_linear!` mutate `b[i]` in place without `setindex!`, so restricting to `OrthonormalBasis{<:Array}` keeps all fast paths strictly safe — §7 item 2).

### 4.4 Optional I/O-Avoidance & Copy Hooks

These optional hooks eliminate wasted read-before-write or temporary allocations on copy-in / out-of-core bases. Each has a default fallback on `Basis{T}` reproducing existing `OrthonormalBasis` behavior exactly:

| Hook | Signature | Default Fallback on `Basis{T}` | Call Sites |
| :--- | :--- | :--- | :--- |
| `truncate!` | `truncate!(b::Basis, k::Int) -> b` | `while length(b) > k; pop!(b); end; return b` *(Note: for `OrthonormalBasis`, `resize!(b.basis, k)` is even cheaper; check exact buffer reuse!)* | `lanczos.jl:229-231,278-281`, `arnoldi.jl:182-184,224-227`, `gkl.jl:221-223,276-281`, `eigsolve/blocklanczos.jl:100-103` |
| `setscaled!` | `setscaled!(b::Basis{T}, i::Int, x, α::Number) -> b` | `b[i] = scale!!(b[i], x, α); return b` | `lanczos.jl:235`, `arnoldi.jl:187`, `gkl.jl:228` *(fixes missing write-back!)* |
| `pushscaled!` | `pushscaled!(b::Basis{T}, r, α::Number) -> b` | `push!(b, scale!!(r, α)); return b` (for `lanczos`/`gkl`/`gmres`, and `arnoldi` since 0.10.7 via `pushscaled!!`) — or `push!(b, scale(r, α))` when `r` must not be aliased (`pushscaled!`; no remaining internal call site after 0.10.7). Add `outplace::Val{B}` or document `pushscaled!(b, r, α)` borrows `r` read-only and copies scaled result into a new slot; `pushscaled!!(b, r, α)` may mutate `r`. | `arnoldi.jl:209`, `gmres.jl:113,240`, `lanczos.jl:257`, `gkl.jl:254` |
| `copy_basis` | `copy_basis(b::Basis) -> Basis` | `deepcopy(b)` *(explicit override required for `StridedBasis` — R-MEM2: fresh `flatalloc`, copy cols `1:k`, rebuild `colvecs`, share `proto`/`weights`, set scratch buffers to `nothing`; same semantics in `Base.deepcopy_internal`)* | Called via `copy_factorization(state)` inside `Base.iterate` of `ArnoldiIterator` (`arnoldi.jl:130`), `LanczosIterator` (`lanczos.jl:167`), `GKLIterator` (`gkl.jl:178`), and `BiArnoldiIterator` (`biarnoldi.jl:50`). See **B-4** below and §7 item 7. |

> **`copy_factorization(state)` contract (B-4)**: S1 defines `copy_basis(b::Basis) = deepcopy(b)`. S3 adds `copy_factorization(state)` methods for all 4 iterator factorizations and changes `Base.iterate` in `ArnoldiIterator` (`arnoldi.jl:130`), `LanczosIterator` (`lanczos.jl:167`), `GKLIterator` (`gkl.jl:178`), and `BiArnoldiIterator` (`biarnoldi.jl:50`) from `expand!(iter, deepcopy(state))` to `expand!(iter, copy_factorization(state))`:
> - `copy_factorization(state::LanczosFactorization) = LanczosFactorization(state.k, copy_basis(state.V), copy(state.αs), copy(state.βs), scale(state.r, One()))`
> - `copy_factorization(state::ArnoldiFactorization) = ArnoldiFactorization(state.k, copy_basis(state.V), copy(state.H), scale(state.r, One()))`
> - `copy_factorization(state::GKLFactorization) = GKLFactorization(state.k, copy_basis(state.U), copy_basis(state.V), copy(state.αs), copy(state.βs), scale(state.r, One()))`
> - `copy_factorization(state::BiArnoldiFactorization) = BiArnoldiFactorization(copy_factorization(state.VH), copy_factorization(state.WK))`
>
> For `OrthonormalBasis`, `copy_basis(b) = deepcopy(b)` keeps `Base.iterate` behavior bit-identical (and `scale(state.r, One())` / `deepcopy(state.r)` must be verified to preserve exact vector type for `RealVec`/`Tuple`/`MinimalVec` — use `deepcopy(state.r)` if `scale(r, One())` ever drops aliasing or changes type). Note: `BlockLanczosIterator` has no `Base.iterate` method.

> **`pushscaled!` vs `pushscaled!!` distinction**:
> - `pushscaled!(b, r, α)` does **NOT** mutate `r` (originally used at `arnoldi.jl:209` with `scale(r, 1/β)`; since 0.10.7 Arnoldi `expand!` uses `pushscaled!!`, matching Lanczos/GKL).
> - `pushscaled!!(b, r, α)` **MAY** mutate `r` (used at `lanczos.jl:257`, `gkl.jl:254`, `arnoldi.jl` `expand!` (0.10.7), and `gmres.jl:113,240` where `scale!!(r, 1/β)` was used). On `OrthonormalBasis` the pushed vector is `r` itself, scaled in place and aliased to `V[k]`; callers must not retain `residual(fact)` across `expand!`.
> - On `StridedBasis` and `MmapBasis`, **both** avoid allocating a temporary vector by writing `α * r` straight into the next column/slot!

### 4.5 Thread-Safety & Kernel Dispatch Traits

Replaces the single-argument `_use_multithreaded_array_kernel(y)` (`src/orthonormal.jl:66-73`), which checked only `y` and crashed with `MethodError` on custom bases (§7 items 3–4).

```julia
"""
    is_threadsafe_basis(b::Basis) -> Bool
    is_threadsafe_basis(::Type{<:Basis}) -> Bool

Return `true` if concurrent `getindex` reads `b[i]` from multiple Julia threads are safe (no shared
staging buffer, no non-atomic refcount/LRU mutation). Defaults to `false` for safety.
Note (R-MEM7): `is_threadsafe_basis` means **concurrent `getindex` read-safe ONLY** (not concurrent
mutation). Returns `false` for device matrices (`_is_device_matrix(b.data) == true`), where GPU
`StridedBasis` runs single-task / single-stream.
"""
is_threadsafe_basis(b::Basis) = is_threadsafe_basis(typeof(b))
is_threadsafe_basis(::Type{<:Basis}) = false
is_threadsafe_basis(::Type{<:OrthonormalBasis}) = true

"""
    _use_multithreaded_array_kernel(b::Basis, y) -> Bool

Two-argument kernel gate checking BOTH the basis `b` and the target vector `y`.
"""
_use_multithreaded_array_kernel(b::Basis, y) = _use_multithreaded_array_kernel(typeof(b), typeof(y))
_use_multithreaded_array_kernel(::Type{<:Basis}, ::Type) = false
function _use_multithreaded_array_kernel(
        ::Type{<:OrthonormalBasis{T}}, ::Type{Y}
    ) where {T <: Array{<:Number}, Y <: Array{<:Number}}
    return isbitstype(eltype(T)) && isbitstype(eltype(Y)) && get_num_threads() > 1
end
```

Rules:
- `project!!` on `Basis` spawns threads **only** when `is_threadsafe_basis(b) && get_num_threads() > 1`.
- `basistransform!` generic fallback spawns threads **only** when `is_threadsafe_basis(b) && get_num_threads() > 1`.
- `unproject!!` and `rank1update!` call `_use_multithreaded_array_kernel(b, y)` (two-arg).
- `OrthonormalBasis` returns `is_threadsafe_basis(::Type{<:OrthonormalBasis}) = true` (preserves bit-identity and existing multithreading).
- Note on `OrthonormalBasis` `project!!`: keeps existing `get_num_threads() > 1` behavior (equivalent since `is_threadsafe_basis` is `true` for `OrthonormalBasis`).
- Note on `basistransform!` with `OrthonormalBasis{T}`: single-arg `_use_multithreaded_array_kernel(b)` becomes `_use_multithreaded_array_kernel(b, b[1])` (or a `1`-arg overload forwarding to `(typeof(b), eltype(b))`).

---

## 5. `StridedBasis` (Built-In Contiguous Column Storage)

### 5.1 Design Overview

`StridedBasis` stores all Krylov vectors as columns of a **single preallocated `AbstractMatrix` `data`** of size `(n, maxdim)`:
- On CPU: `data::Matrix{S}` → BLAS-2 `gemv` / BLAS-3 `gemm` via `LinearAlgebra.mul!`.
- On GPU: `data::CuMatrix{S}` (same code path, zero duplication!) → cuBLAS `gemv` / `gemm` via generic `mul!`.
- On mmap/pinned host memory (downstream): `data::MmapMatrix{S}` or `PinnedMatrix{S}` (see §6).

```julia
struct StridedBasisSpec <: AbstractBasisSpec end

mutable struct StridedBasis{
    T, S <: Number, M <: AbstractMatrix{S}, P,
    W <: Union{Nothing, AbstractVector{<:Real}},
    H <: AbstractVector{S},
    B <: AbstractVector{S},
} <: Basis{T}
    data::M                        # (n, maxdim) contiguous column storage
    k::Int                         # active column count: 0 <= k <= maxdim
    maxdim::Int                    # capacity == size(data, 2)
    proto::P                       # prototype metadata for `wrapflat(proto, colview)`
    colvecs::Vector{T}             # pre-cached length-`maxdim` wrapped column views (zero per-`getindex` alloc/finalizer — R-MEM1)
    weights::W                     # `nothing` (Euclidean) or dense length-`n` real metric weights `real(S)` on SAME device as `data` (R-MEM5, NB)
    hbuf::H                        # preallocated HOST length-`maxdim` vector for CPU-facing coefficients (R-MEM6)
    wbuf::Union{Nothing, B}        # lazy device-homogeneous length-`n` scratch for weighted projection `wx` (when `weights !== nothing`)
    buf::Union{Nothing, M}         # lazy device-homogeneous (n, maxdim) scratch for `basistransform!` via `_ensure_buf!(b)`
    dhbuf::Union{Nothing, B}       # lazy device-side length-`maxdim` staging buffer (CPU host `y`/`x` -> device `gemv`), or `nothing` on CPU
    dUbuf::Union{Nothing, M}       # lazy device-side `(maxdim, maxdim)` staging buffer (CPU host `U` -> device `gemm`), or `nothing` on CPU
    hUbuf::Union{Nothing, Matrix{S}} # (0.10.7) lazy HOST `(maxdim, maxdim)` staging matrix for converting/densifying non-`Matrix{S}` host `U` before upload
end
```

**Struct field, device-homogeneity & type-stability justification (B-3, R-MEM1, R-MEM5, R-MEM6)**:
- **`colvecs::Vector{T}` (R-MEM1)**: Pre-allocated **once** in `allocate_basis` (length `maxdim`), holding one wrapped vector per column (`wrapflat(proto, view(data, :, j))`). `getindex(b, i)` simply returns `b.colvecs[i]` — **zero per-call allocation and zero finalizer churn**! Rebuilt in `copy_basis` / `Base.deepcopy_internal`.
- **Device-homogeneous model (R-MEM6)**: `data`, `buf`, `wbuf`, `dhbuf`, and `dUbuf` ALL reside on the **same device**. Only `hbuf::H` (for CPU-facing coefficient vectors returned or passed by KrylovKit) and the lazy `hUbuf::Union{Nothing, Matrix{S}}` (0.10.7; host staging for non-`Matrix{S}` host `U` in `basistransform!`) live on the host. `dUbuf` is typed `Union{Nothing, M}` (same matrix type `M` as `data`).
- **`buf::Union{Nothing, M}` with `_ensure_buf!(b)::M`** (chosen over `#undef`): avoids uninitialized-field segfaults/checks and keeps `Union{Nothing, M}` small-union optimized in Julia (2-type union, zero boxing). Non-restarting solvers (`LanczosIterator`, `LSMR`) never allocate the second `(n, maxdim)` matrix.
- **`wbuf::Union{Nothing, B}`** (separate from `hbuf`): weighted projection computes `wx .= b.weights .* flatstorage(x)`, which has length `n` (vector dimension), **not** `maxdim`! `hbuf` remains strictly length `maxdim`. Lazily allocated via `_ensure_wbuf!(b)` only when `b.weights !== nothing`.
- **`weights::W` (R-MEM5, NB)**: Dense length-`n` real vector (`eltype <: Real`, typically `real(S)`); gap entries may be `0.0`. Kept as the normative `StridedBasis` contract (downstream `MPSKit` `HostStagedBasis`/`GPUKrylovVec` uses its own RLE `_KrylovBlockWeights` inside custom kernels). Zero-initialize padding in `data` when needed so `0.0 * NaN` cannot poison projections.
- **`block_reorthogonalize!` scratch (R-MEM6, R-NUM NB)**: Uses local scratch allocation `(n, p)` / `(maxdim, p)` (or a future optional scratch helper) rather than adding an extra permanent matrix field to `StridedBasis`.
- **Host ↔ device staging contract (B-3c, R-MEM7)**: KrylovKit callers always pass **CPU** `y` to `project!!`, **CPU** coefficient vector `x` to `unproject!!`/`rank1update!`, **CPU** `U` to `basistransform!`, and **CPU** `Givens` scalars to `rmul!`. When `data` is a device array (detected generically via a helper trait `_is_device_matrix(data)::Bool`, default `false` in core and overridden to `true` for `CuMatrix` in `ext/KrylovKitCUDAExt.jl` — unwrapping `SubArray`/`ReshapedArray`/`Adjoint`/`Transpose` via `parent` — R-MEM11; **no CUDA types in KrylovKit core!**):
  - `project!!`: runs device `gemv` into `dhbuf[1:length(r)]`, then `copyto!(y, view(dhbuf, 1:length(r)))` (device → host).
  - `unproject!!` / `rank1update!`: `copyto!(view(dhbuf, 1:length(r)), x)` (host → device), then runs device `gemv` / rank-1 update.
  - `basistransform!`: `m, n = size(U); dU = view(_ensure_dUbuf!(b), 1:m, 1:n); copyto!(dU, U)` (host → device), then runs device `gemm` into `_ensure_buf!(b)` and `copyto!` back into `data[:, 1:n]`.
  - `innerweights(x)` **MUST** return weights on the **same device** as `flatstorage(x)` (if a downstream implementation returns CPU weights for a device vector, `allocate_basis` copies them once onto the device via `copyto!(similar(fv, real(eltype(fv)), length(w)), w)`).
  - Note: actual `CuArray` / `cuBLAS` specifics live strictly in `ext/KrylovKitCUDAExt.jl`, using **only CUDA public API** (`CuMatrix`, `copyto!`, `mul!`, `view`) so `[compat] CUDA = "5, 6"` holds (R-MEM11). An optional buffer-release helper may live in `KrylovKitCUDAExt`.

`StridedBasis` has `is_threadsafe_basis(b::StridedBasis) = !_is_device_matrix(b.data)` (R-MEM7): `true` for CPU `Matrix` (meaning **concurrent `getindex` read-safe ONLY**), **`false` for device matrices** (`CuMatrix`), where GPU `StridedBasis` is strictly **single-task / single-stream**.
- **BLAS oversubscription policy (R-MEM9)**: `StridedBasis` kernels NEVER spawn Julia threads (they only call `mul!` / sequential column loops) and NEVER mutate `BLAS.set_num_threads` globally. Callers running threaded outer loops over Krylov solves should set `BLAS.set_num_threads(1)` themselves.
- **CUDA graph-capture note (R-MEM7)**: Downstream GPU callers (e.g. `MPSKit`) MUST NOT capture `project!!` or `_ensure_buf!` (lazy allocation / D2H sync) inside CUDA graph capture.

### 5.2 Opt-In Trait Interface (Zero Type Piracy)

Any vector type `T` opts into `StridedBasis` via a small trait set in `KrylovKit`:

```julia
"""
    flatstorage(x) -> Union{Nothing, AbstractVector}

Return a contiguous 1D view/alias of `x`'s numerical storage (same memory, no copy),
or `nothing` if `x` cannot be stored as a flat column of a matrix (e.g. `Tuple`,
`MinimalVec`, non-contiguous arrays, or heterogeneous blocks).

Default: `flatstorage(::Any) = nothing`.
"""
flatstorage(::Any) = nothing

"""
    flatcompatible(proto, x) -> Bool

Return `true` if `x` is layout-compatible with column storage allocated from `proto`
(matching flat length, **eltype**, device, and for `TensorMap` matching vector spaces /
sector structure). Used to guard `push!` / `setindex!` against mismatched inputs.

Default: checks `flatstorage(proto) !== nothing && flatstorage(x) !== nothing && length(fp) == length(fx) && eltype(fp) === eltype(fx)`.
"""
function flatcompatible(proto, x)
    fp = flatstorage(proto)
    fx = flatstorage(x)
    return fp !== nothing && fx !== nothing && length(fp) == length(fx) && eltype(fp) === eltype(fx)
end

"""
    wrapflat(prototype, col::AbstractVector)

Construct a vector of `prototype`'s type/metadata/space **aliasing** the column view `col`
(zero copy).

**CRITICAL CPU zero-offset rule, pre-cached `colvecs`, & GC rooting (B-5, R-MEM1)**: On CPU, `wrapflat` MUST NOT hand a
raw `SubArray` `view(M, :, j)` to `TensorKit` or generic user code! `TensorKit`'s
`StridedSubblocks` (`TensorKit.jl` `src/tensors/blockiterators.jl:203-211`) calls
`parent(StridedView(data))`, which discards the `SubArray` offset and **silently aliases
column 1**! Note also that `Base.wrap(Array, memoryref(mem, offset), (n,))` preserves
`memoryrefoffset(ref) == offset` (`base/array.jl:3217-3234`) and therefore **still aliases
column 1** under `StridedSubblocks`!

Normative **per-Julia-version recipe** (pre-cached once per column in `b.colvecs::Vector{T}` at
`allocate_basis` time — **zero per-`getindex` allocation or finalizer**):
- **Julia ≥ 1.11, heap `Matrix{S}`**:
  ```julia
  mem = unsafe_wrap(Memory{S}, pointer(data, (j - 1) * n + 1), n)  # memoryrefoffset == 1
  vec = Base.wrap(Array, mem, size(proto))  # preserves Array{S,N} shape (R-MEM NB)
  ```
  GC rooting is via the `StridedBasis` holding `data` (views are valid **only** while the basis
  is alive — §4.1 contract; `pop!` and returned solver vectors are always copied out).
  **Never** pin a finalizer-bearing object through a finalizer closure (causes GC cycles /
  same-cycle finalization).
- **Mmap-backed matrices (downstream `MPSKit`)**: use `MPSKit`'s refcounted
  `wrap_mapping(handle, ptr, n)` (`src/environments/storage.jl:195-200`, fixed from `125-146` — R-MEM NB).
- **Julia 1.10**: `unsafe_wrap(Array, pointer(data, (j - 1) * n + 1), size(proto); own = false)`,
  cached in `b.colvecs`, valid only while the basis is alive.
- **Tests MUST assert `Base.memoryrefoffset(vec.ref) == 1`** on Julia ≥ 1.11 CPU column views.
- **`TensorKit` guard**: `wrapflat(::TensorMap, col)` on CPU MUST reject `SubArray` or
  nonzero-offset `Array` (`ArgumentError`).
- **GPU**: `view(CuMatrix, :, j)` returns an offset `CuVector` (`GPUArrays.derive`),
  which `TensorKit` CUDA/GPUArrays extensions honor (runtime verification pending).
"""
function wrapflat end

"""
    innerweights(x) -> Union{Nothing, AbstractVector}

Return optional real positive per-element diagonal weights `w` such that the Krylov inner
product satisfies `inner(x, y) == dot(flatstorage(x), w .* flatstorage(y))` (e.g.
`TensorKit` SU(2) quantum-dimension weights `dim(c)` constant on contiguous block ranges,
`TensorKit.jl` `vectorinterface.jl:124-139`), or `nothing` for the standard Euclidean inner
product `dot(flatstorage(x), flatstorage(y))` (which holds exactly for Abelian sectors:
`Trivial`, `U1`, `Zn`, `FermionParity`).

Columns are ALWAYS stored **RAW** (unweighted) in `data`: `getindex`, `unproject!!`,
`rank1update!`, and `basistransform!` remain unweighted; `innerweights` is applied **only**
during projection / inner products (`project!!`).

Default: `innerweights(::Any) = nothing`.
"""
innerweights(::Any) = nothing

"""
    flatalloc(proto, maxdim::Int) -> AbstractMatrix

Optional allocator hook returning an `(n, maxdim)` matrix on the same device/memory pool
as `proto` (e.g. pinned host memory or mmap-backed matrix).

Default: `flatalloc(proto, maxdim) = (fv = flatstorage(proto); similar(fv, eltype(fv), (length(fv), maxdim)))`.
"""
function flatalloc(proto, maxdim::Int)
    fv = flatstorage(proto)
    return similar(fv, eltype(fv), (length(fv), maxdim))
end
```

**Trait ownership table (zero type piracy)**:

| Vector Type | Owning Location | Notes |
| :--- | :--- | :--- |
| `Array{S,N}` / `DenseVector{S}` (`S <: Number`) | **KrylovKit core** (`src/stridedbasis.jl`) | `flatstorage(x::Array{S,N}) = vec(x)` (reshape, zero-copy; `flatstorage(x::DenseVector{<:Number}) = x`). `wrapflat(proto::Array{S,N}, col)` wraps the zero-offset column with `size(proto)` (`Base.wrap(Array, mem, size(proto))` on Julia ≥ 1.11; `unsafe_wrap(Array, ptr, size(proto); own = false)` on 1.10 — R-MEM NB), matching `T = Array{S,N}`. Internally BLAS kernels use `view(M, :, 1:k)` directly; `innerweights(::DenseArray) = nothing`. |
| `CuArray{S}` / `CuVector{S}` | **KrylovKit weakdep ext** (`ext/KrylovKitCUDAExt.jl`) | New `[weakdeps]` / `[extensions]` entry in `Project.toml` (`CUDA = "5, 6"`, matching `QuantumSimulator/julia/Manifest.toml` CUDA `6.4.2`). Overrides `_is_device_matrix(::CuMatrix) = true`. `view(CuMatrix, :, j)` (`GPUArrays.derive`) preserves offsets — runtime verification required on `gpu-cloudtop`. |
| `TensorKit.TensorMap` | **Downstream `TensorKit/ext/TensorKitKrylovKitExt.jl`** *(NOT `MPSKit`, which would be type piracy!)* | Gate strictly on `InnerProductStyle(x) === EuclideanInnerProduct()`. `flatcompatible` checks space equality. Abelian sectors (`Trivial`, `U1`, `Zn`, `FermionParity`): `innerweights = nothing`. Non-Abelian (`SU2`, …): per-block constant weight `dim(c)` on contiguous ranges (`TensorKit` `vectorinterface.jl:124-139`). |
| `MPSKit.GPUKrylovVec{T,W}` | **Downstream `MPSKit` ext** | `MPSKit` owns `GPUKrylovVec` and defines its `flatstorage` / `wrapflat` / `innerweights` / metric policy (§5.6). |
| `BlockTensorMap`, `SparseBlockTensorMap`, `AdjointTensorMap`, `DiagonalTensorMap`, `BraidingTensor`, `Tuple`, `RealVec`, `InnerProductVec`, `MinimalVec` | *(none — inherit `nothing`)* | Automatically fall back to `OrthonormalBasis` in `allocate_basis(::StridedBasisSpec, v, maxdim)`. |

### 5.3 Allocation, Fallback & Ownership Rules

```julia
function allocate_basis(::StridedBasisSpec, v::T, maxdim::Int) where {T}
    fv = flatstorage(v)
    if fv === nothing
        return allocate_basis(OrthonormalBasisSpec(), v, maxdim)
    end
    data = flatalloc(v, maxdim)
    w = innerweights(v)
    ...
end
```

**Ownership, copying & lifetime invariants (R-MEM1, R-MEM2, R-MEM4)**:
1. **`getindex(b, i)`** returns the pre-cached `b.colvecs[i]` (built once in `allocate_basis` via `wrapflat(b.proto, view(b.data, :, j))`). On CPU this is a **zero-offset `Array{S,N}`** (or `Vector{S}`) aliasing column `j` (safe with `TensorKit`'s `StridedSubblocks`, zero per-`getindex` alloc/finalizer, valid while `b` is live and slot `j` is not mutated or shifted by `popfirst!`). On GPU this is an offset `CuVector` view (`GPUArrays.derive`).
2. **`pop!(b)` MUST copy out** into a freshly owned vector (`copy` of column `b.k` wrapped in a fresh independent buffer matching `b.proto`, **not** aliasing `b.data`).
3. **`copy_basis(::StridedBasis)` & `Base.deepcopy_internal(::StridedBasis, ::IdDict)` (R-MEM2)**: explicit implementations that allocate a fresh `flatalloc(b.proto, b.maxdim)`, `copyto!` columns `1:b.k`, rebuild `colvecs` against the fresh matrix, share immutable `proto`/`weights`, and reset scratch buffers (`buf`, `wbuf`, `dhbuf`, `dUbuf`, `hUbuf`) to `nothing`. Tests must assert zero aliasing between original and copy.
4. **Returned solver vectors MUST NOT pin `b.data`**: `eigsolve` / `schursolve` / `svdsolve` / `linsolve` build eigenvectors/solutions via `B * v` (which allocates fresh vectors via `zerovector(first(b), ...)`) or `scale(r, ...)` — never return raw `b[i]` aliases that would pin an `(n × maxdim)` matrix alive after the solve returns.
5. **`push!` / `setindex!` guard**: Check `flatcompatible(b.proto, v)` (under `@boundscheck` or always for `TensorMap` spaces) so mismatched vectors fail loudly with `DimensionMismatch`/`ArgumentError` instead of silently corrupting column memory.
6. **Strong GC lifetime**: Zero-offset views in `b.colvecs` are valid strictly while `b` (and thus `b.data`) remains live (never return a wrapped column from `pop!` or from a solver, and never pin a finalizer-bearing object through a finalizer closure). For mmap-backed matrices, use `MPSKit`'s refcounted `wrap_mapping` (`storage.jl:195-200`).

### 5.4 Kernels on `StridedBasis`

Let `Vk = view(b.data, :, 1:b.k)` and `Vr = view(b.data, :, r)`.

| Operation | Euclidean (`b.weights === nothing`) | Weighted (`b.weights !== nothing`) | Complexity |
| :--- | :--- | :--- | :--- |
| `push!(b, v)` | `copyto!(view(b.data, :, b.k + 1), flatstorage(v)); b.k += 1` | same | O(n), 0 B alloc |
| `setindex!(b, v, i)` | `copyto!(view(b.data, :, i), flatstorage(v))` | same | O(n), 0 B alloc |
| `pop!(b)` | `out = _copy_owned(b.proto, view(b.data, :, b.k)); b.k -= 1; return out` | same | O(n), 1 alloc (owned) |
| `popfirst!(b)` *(NB-4, R-MEM4)* | **O(n·k) column-by-column forward loop** (overlapping `copyto!` is **UB on CUDA**! Circular offset is **NOT** allowed because `getindex` returns contiguous column views): `out = _copy_owned(b.proto, view(b.data, :, 1)); for j in 1:(b.k - 1); copyto!(view(b.data, :, j), view(b.data, :, j + 1)); end; b.k -= 1; return out`. **Invalidates ALL outstanding views** (documented contract). *(Only called by `LanczosIterator(keepvecs = false)`, which allocates `maxdim = 2`; test `k = 5` CPU+GPU.)* | same | O(n·k), 1 alloc (owned) |
| `truncate!(b, k)` | `b.k = k` | same | O(1), 0 B alloc |
| `setscaled!(b, i, x, α)` | `view(b.data, :, i) .= α .* flatstorage(x)` (or `mul!`/`lmul!`) | same | O(n), 0 B alloc |
| `pushscaled!(b, r, α)` / `pushscaled!!` | `b.k += 1; view(b.data, :, b.k) .= α .* flatstorage(r)` | same | O(n), 0 B alloc |
| `project!!(y, b, x, α, β, r)` | Guard `length(r) == 0` (R-MEM NB). Fast path only when `eltype(y) == S && flatstorage(x) !== nothing && flatcompatible(b.proto, x)` (else mixed-eltype split/fallback — see below, R-NUM3). CPU: `mul!(y, Vr', flatstorage(x), α, iszero(β) ? false : β)` (single **BLAS-2 gemv**). Device (`_is_device_matrix(b.data)`): `dy = view(b.dhbuf, 1:length(r)); iszero(β) \|\| copyto!(dy, y); mul!(dy, Vr', flatstorage(x), α, iszero(β) ? false : β); copyto!(y, dy)`. | `wbuf = _ensure_wbuf!(b); wbuf .= b.weights .* flatstorage(x);` then same `mul!(..., Vr', wbuf, α, ...)` (uses length-`n` `wbuf`, NOT `hbuf`!) | O(n·k), 0 B alloc |
| `unproject!!(y, b, x, α, β, r)` | Guard `length(r) == 0` (R-MEM NB). Fast path only when `eltype(x) == S && flatstorage(y) !== nothing && flatcompatible(b.proto, y)` (else mixed-eltype split/fallback — R-NUM3). CPU: `mul!(flatstorage(y), Vr, x, α, iszero(β) ? false : β)` (hard zero on `β == 0`). Device: `dx = view(b.dhbuf, 1:length(r)); copyto!(dx, x); mul!(flatstorage(y), Vr, dx, α, iszero(β) ? false : β)`. | same (metric does not affect linear combination!) | O(n·k), 0 B alloc |
| `rank1update!(b, y, x, α, β, r)` | Guard `length(r) == 0` (R-MEM NB). **R-NUM2 formula**: `mul!(Vr, reshape(flatstorage(y), :, 1), x', α, iszero(β) ? false : β)` (`x'` conjugates; `false` hard-zeros `NaN`/`Inf` when `β == 0`; alternative: `ger!`/`gerc!` by `BlasReal`/`BlasComplex` with `fill!` on `β == 0` and generic loop fallback). Device: stage `x` into `dx = view(b.dhbuf, 1:length(r))` first. | same | O(n·k), 0 B alloc |
| `basistransform!(b, U)` | `m, n = size(U); m == b.k \|\| throw(DimensionMismatch()); buf = _ensure_buf!(b);` CPU: `mul!(view(buf, :, 1:n), view(b.data, :, 1:m), U); copyto!(view(b.data, :, 1:n), view(buf, :, 1:n))` (Device: stage `U` into `dU = view(_ensure_dUbuf!(b), 1:m, 1:n)` via `copyto!` first). **Leaves `b.k == m` unchanged** (§4.2, §4.3, B-2); **always `copyto!`, no pointer swap** (B-5). | same | O(n·m·k), 0 B alloc (warm) |
| `rmul!(b, G::Givens)` | **R-NUM NB**: KrylovKit convention is `q1′ = c*q1 - conj(s)*q2`, `q2′ = s*q1 + c*q2`. **Do NOT use `BLAS.rot!`** (opposite sign unless passing `-conj(s)`). Use an explicit `@simd` column loop (or broadcast) on `view(b.data, :, G.i1)` and `view(b.data, :, G.i2)`. | same | O(n), 0 B alloc |
| `orthogonalize!!` (MGS/MGS2/MGSIR) | Column-loop MGS over `view(b.data, :, j)` using `b.hbuf` (length `maxdim`) for projection scalars | **R-NUM NB — fused weighted MGS loop**: `s = Σ conj(q_i) * w_i * v_i` (single pass, **no `wbuf` traffic**) | O(n·k), 0 B alloc |
| `block_reorthogonalize!(R, b)` | **Falls back to generic `Basis` loop unless `all(r -> flatcompatible(b.proto, r), R)`** (NB-4). When compatible, use **local scratch** `(n, p)` matrix `Rm` and `(maxdim, p)` matrix `H` (R-MEM6, R-NUM NB — no permanent matrix field on `StridedBasis`): `mul!(H, Vr', Rm); mul!(Rm, Vr, H, -1, 1)` (2-pass for MGS2 equivalence if needed). | Local `(n, p)` weighted scratch `WRm .= b.weights .* Rm; mul!(H, Vr', WRm); mul!(Rm, Vr, H, -1, 1)`. | O(n·k·p), BLAS-3 |

> **Mixed-eltype handling — real basis × complex coefficients (R-NUM3)**: Real nonsymmetric `Arnoldi`/`BiArnoldi` can compute `B * v` with real basis vectors and complex eigenvector coefficients `v` (`src/eigsolve/arnoldi.jl:155-158`, `src/eigsolve/biarnoldi.jl:176-181`). `StridedBasis` kernels take the BLAS fast path **only** when `eltype(x) === S` / `eltype(y) === S` / `eltype(U) === S` and `flatstorage(y) !== nothing && flatcompatible(b.proto, y)`. For a real basis × complex coefficients, split into real and imaginary parts (two real `gemv` calls into `reinterpret` views) or fall back to the generic `Basis` loop (on device, a temporary promoted-eltype buffer is acceptable since this occurs only during rare final eigenvector extraction). Tests MUST cover real nonsymmetric `eigsolve` and `bieigsolve` with complex eigenvalues on `StridedBasis` (CPU + GPU).

### 5.5 Numerical Equivalence & Non-Default Status

- `StridedBasis` uses BLAS `gemv` / `gemm` (different summation order than `OrthonormalBasis` loop over `inner`/`add!!`).
- Therefore, `StridedBasis` agrees with `OrthonormalBasis` **to floating-point tolerance** (e.g. `rtol ~ 1e-10` for `Float64`, `~ 1e-4` for `Float32`), **NOT bit-identically**.
- `OrthonormalBasisSpec()` remains the bit-identical default until benchmark gates (§5.8) are evaluated and explicitly approved.

### 5.6 Pitfalls & Mitigations

| Pitfall | Description & Required Mitigation |
| :--- | :--- |
| **Aliasing of `getindex` views** | `b[i]` aliases column `i` of `b.data`. Safe as long as callers respect §4.1 (valid until slot `i` mutated, safe with `>= 2` live). `pop!` **MUST** copy to an owned vector before decrementing `b.k`. |
| **Scalar promotion** | Because `allocate_basis` runs *after* the first `apply`, `eltype(flatstorage(v))` is already promoted (e.g., real `x₀` + complex `A` → `ComplexF64` matrix). |
| **Complex vs real eltype / conjugation** | `Vr'` in `mul!(y, Vr', x)` computes `conj(Vr)ᵀ * x`, matching `inner(v_j, x) = dot(v_j, x)` (conjugate-linear in first arg). In `rank1update!`, `b[r[i]] = β*b[r[i]] + α*y*conj(x[i])` matches `y * x'`. For `Givens`, check `conj(G.s)` matches `src/dense/givens.jl:24`. |
| **Non-BlasFloat eltypes** | `Float16`, `BigFloat`, `Dual`, etc. still work through generic `mul!` (pure-Julia fallback) without crashing, though slower than BLAS. |
| **Memory alignment & cache** | Column-major `Matrix{S}` aligns columns naturally when `n` is a multiple of 64 B / `sizeof(S)`. For `data` with large `n`, `basistransform!` needs a second `(n, maxdim)` buffer `buf` (**2× memory**!). Allocate `buf` lazily via `_ensure_buf!(b)` only when `basistransform!` is called (and copy back into `data` via `copyto!`, **not** pointer-swap — see §5.7, B-5). |
| **GPU synchronization** | On `CuMatrix`, `mul!` dispatches asynchronously to cuBLAS on the current stream. Never call `Array(b.data)` or scalar-index `b.data[i, j]` inside kernels. `norm` / `inner` return scalars (device→host sync only once per projection/norm). |
| **Very large `n` memory-bound regime** | When `n * maxdim * sizeof(S)` exceeds L3 cache, CGS2 is bandwidth-bound: 2 gemvs per step beats 2k separate `inner`/`add!!` passes on CPU due to better cache reuse and reduced launch/dispatch overhead, especially for `k >= ~8–16`. |
| **MGS vs CGS2** | True Modified Gram-Schmidt (`ModifiedGramSchmidt` / `ModifiedGramSchmidt2`) is inherently sequential across columns (BLAS-1/2 column loop). Only `ClassicalGramSchmidt` / `ClassicalGramSchmidt2` / `ClassicalGramSchmidtIR` unlock single-`gemv` projection+unprojection! When `orth isa ModifiedGramSchmidt2` with `StridedBasis`, either run column-loop MGS2 (still fast on contiguous columns) or document explicitly that `StridedBasis` only accelerates CGS/CGS2 into full gemv (see OQ-5). |
| **`Float64` accumulation for GPU `Float32` metrics** | cuBLAS `gemv`/`gemm` in `Float32`/`ComplexF32` accumulate in `Float32`, whereas `MPSKit`'s `GPUKrylovVec{T,W}` accumulates `inner`/`norm` in `Float64`. **Policy**: the GPU `StridedBasis` cuBLAS path is **opt-in** for `Float32`/`ComplexF32` (documented as `Float32`-accumulated), **unless** the vector type overrides `project!!` (or a metric hook) to perform `Float64`-accumulated reductions (e.g. via `QSGpu`/custom kernel). Never silently change `GPUKrylovVec`'s `Float64` accumulation under the default `OrthonormalBasisSpec()`. |

### 5.7 `basistransform!` Copy-Back vs Pointer-Swap Rule (B-2, B-5)

**Normative choice: ALWAYS copy `buf[:, 1:n]` back into `data[:, 1:n]` (`copyto!`), do NOT pointer-swap `b.data` and `b.buf`.**

```julia
m, n = size(U)
m == b.k || throw(DimensionMismatch())
n <= m || throw(DimensionMismatch())
buf = _ensure_buf!(b)
mul!(view(buf, :, 1:n), view(b.data, :, 1:m), U)
copyto!(view(b.data, :, 1:n), view(buf, :, 1:n))
# NOTE: b.k remains equal to m (B-2)! Callers overwrite b[keep+1] then call shrink!(fact, keep).
```

Rationale:
1. **GC / view safety (B-5)**: On Julia 1.10 and for non-`Memory`-backed matrices (e.g. `mmap`), `unsafe_wrap(Array, pointer(col), (n,))` views do not root `b.data` independently. Swapping `b.data` and `b.buf` could silently orphan or overwrite any outstanding view of a column `> n` (and breaks any caller holding `b[j]` across `basistransform!` or GC pressure on the old `b.data`).
2. **Length invariant (B-2)**: `basistransform!` MUST keep `b.k == m` unchanged. In GMRES-DR (`src/linsolve/gmres.jl:240-246`), `U` is `(m + 1) × (k + 1)` with `length(b) == m + 1` (after pushing `residual(fact)/h`), so columns `1:(k + 1)` hold the transformed vectors and `shrink!(fact, k)` immediately trims back to `k`. In Lanczos/Arnoldi/BiArnoldi/GKL, `U` is `m × keep` with `length(b) == m`, and callers write `b[keep + 1] = ...` **before** calling `shrink!(fact, keep)`.
3. A future pointer-swap optimization may only be considered if `b.data` is strictly `Memory`-backed (`VERSION >= v"1.11"`) AND `b.k` stays `m` AND any columns `n+1:m` still needed by the caller are preserved — this is **out of scope** for S5.

### 5.8 Benchmark-Gated Decisions (Resolved via `benchmark/basis/RESULTS.md`)

Resolved from the CPU (`afeuerpfeil-2`, `-t 1` and `-t 12`) and GPU (`afeuerpfeil-gpu-1`, NVIDIA A100-SXM4-40GB) benchmarks in [`benchmark/basis/RESULTS.md`](../../../benchmark/basis/RESULTS.md) (branch `swarm-wt-fb5bf8-01-bench-strided-basis` @ `3335e11`):

| Decision | Status | Resolution & Evidence |
| :--- | :--- | :--- |
| Make `StridedBasisSpec()` the default for `DenseVector`? | **RESOLVED — NO (D-U2)** | Default stays **`OrthonormalBasisSpec()`** (preserves exact bit-identity and existing downstream behavior). |
| Recommended `StridedBasisSpec()` orthogonalizer | **RESOLVED** | Recommend **`StridedBasisSpec()` with `orth = ClassicalGramSchmidt2()`**. `MGS2` on strided storage gains only `~1x` (`1.05x` CPU t12, `1.07x` CPU t1, `1.02x` GPU median) and is **`0.52x` for `TM_SU2` on CPU t12**, whereas `CGS2` achieves `1.86x` CPU t12, `1.53x` CPU t1, and `17.60x` GPU median (`24.91x` with device `h`). |
| GPU `CuMatrix` `StridedBasis` speedup & `Float32` stability | **RESOLVED — F32 OPT-IN** | GPU gains **`5–86x`** on `project!`, `CGS2`, and `basistransform!` (`project!` `9.4–86.2x`, `CGS2` `6.7–52.5x`, `basistransform!` `35.5–43.7x`; `view(CuMatrix, :, j)` works with `TensorKitCUDAExt` at `0.0` rel. error). Plain FP32 cuBLAS `CGS2` drifts in orthogonality to **`~1.4e-4` (`Float32`) / `~3.8e-4` (`ComplexF32`) at `n = 10^5, k = 100`** → GPU `Float32`/`ComplexF32` `StridedBasis` stays **opt-in**, and downstream `HostStagedBasis` / `GPUKrylovVec` uses **`Float64` accumulation**. |
| `basistransform!` pointer-swap optimization | **RESOLVED — REJECTED** | Pointer swap between `b.data` and `b.buf` is **rejected** because it breaks pre-cached `colvecs` (and Julia 1.10 / non-`Memory` view rooting). Future revisit would require double wrapper sets (out of scope). |
| Eager vs lazy `buf` allocation for `basistransform!` | **RESOLVED — LAZY** | Keep lazy allocation of `buf`, `wbuf`, `dhbuf`, `dUbuf` (avoids 2× RAM for non-restarting `LanczosIterator`/`LSMR`). |
| `TensorMap` SU(2) `StridedBasis` support | **RESOLVED — CONFIRMED** | Contiguous flat storage + `dim(c)` weights validated on CPU (`TM_SU2` `project!` `1.34x` t12 / `4.21x` t1, `CGS2` `2.07x` t12 / `3.57x` t1) and GPU (`CuTM_SU2` `project!` `86.24x`, `CGS2` `52.53x`); `BlockTensorMap` and non-dense subtypes stay on `OrthonormalBasis`. |

---

## 6. Downstream Plug-In Sketches (Non-Normative)

### 6.1 `MPSKit.MmapBasis`

An out-of-core basis with a fixed pool of `maxdim` slots backed by an `mmap`'d file:
- **Option A (reuse `StridedBasis`)**: Implement `MmapMatrix{S} <: AbstractMatrix{S}` wrapping `Mmap.mmap(io, Matrix{S}, (n, maxdim))`, and return `StridedBasis(mmap_mat, 0, proto, weights, ...)` from `allocate_basis(::MmapBasisSpec, v, maxdim)`. All BLAS-2/3 kernels work automatically!
  - Caveat: OS page faults on `mmap` during `basistransform!` need a second temp file or chunked copy; `pop!` MUST copy out of mmap slot before reuse; `is_threadsafe_basis` is `true` for reads if pages are immutable during the kernel.
- **Option B (direct `Basis{T}` subtype)**: Store slot offsets in an mmap file with a small pinned read/write staging buffer, implementing the §4.1 primitives + optional `truncate!`, `setscaled!`, `pushscaled!`, `block_reorthogonalize!`, and `is_threadsafe_basis = false`.

### 6.2 `MPSKit.HostStagedBasis`

Stores Krylov vectors in pinned host RAM (`HostMatrix{S} <: AbstractMatrix{S}`, CUDA pinned memory) while operator applications run on GPU:
- Return `StridedBasis{GPUKrylovVec{T,W}, S, HostMatrix{S}, ...}` (or a custom `Basis{T}` wrapping `HostMatrix{S}` if streaming host→device in chunks).
- `flatstorage(v::GPUKrylovVec)` exposes device data; `innerweights(v::GPUKrylovVec)` exposes SU(2) quantum-dimension weights; `push!` does async D2H copy into pinned column `k+1`; `project!!` / `unproject!!` either run host-side BLAS or stream column blocks H2D onto a scratch GPU buffer with cuBLAS `gemm`.
- Note: `pop!` copies host→device to return an owned `GPUKrylovVec`.

---

## 7. Hazard Fix List (D4 Items 1–10) & Shard Mapping

| # | Hazard / Bug | Verified Location | Fix | Owner Shard |
| :--- | :--- | :--- | :--- | :--- |
| 1 | Missing write-back `u = scale!!(U[1], ...)` | `src/factorizations/gkl.jl:228` | Use `setscaled!(U, 1, iter.u₀, 1 / norm(iter.u₀))` (or `U[1] = scale!!(U[1], ...)`). | S3 |
| 2 | `rank1update_linear_multithreaded!` and `_rmul_linear!` mutate `b[i]` in place without `setindex!` | `src/orthonormal.jl:230-275`, `src/dense/givens.jl:20-28` | Restrict fast paths strictly to `OrthonormalBasis{<:Array}`; generic `Basis` uses `rank1update!` / `_rmul!` with explicit write-back. | S1 |
| 3 | `unproject!!` / `rank1update!` check `_use_multithreaded_array_kernel(y)` instead of basis `b` | `src/orthonormal.jl:136,214` | Replace with two-arg `_use_multithreaded_array_kernel(b, y)`. | S1 |
| 4 | `project!!` spawns threads unconditionally calling `b[i]` concurrently | `src/orthonormal.jl:95-105` | Gate threading on `is_threadsafe_basis(b) && get_num_threads() > 1`. | S1 |
| 5 | `prevpow(2, div(4096, n))` throws `DomainError` when `n > 4096` | `src/orthonormal.jl:165,244,330` | Use `blocksize = max(1, prevpow(2, max(1, div(BLOCKSIZE, n))))` (or `div(BLOCKSIZE, n) < 1 ? 1 : prevpow(2, div(BLOCKSIZE, n))`). | S1 |
| 6 | `setindex!(b, i, q)` arg names swapped; missing `eltype(::Type)` | `src/orthonormal.jl:42`, `src/orthonormal.jl:36` | Fix arg names to `Base.setindex!(b::OrthonormalBasis, q, i) = setindex!(b.basis, q, i)`; add `Base.eltype(::Type{<:Basis{T}}) where {T} = T`. | S1 |
| 7 | `deepcopy(state)` in `Base.iterate` copies entire basis per step | `src/factorizations/{arnoldi.jl:130, lanczos.jl:167, gkl.jl:178, biarnoldi.jl:50}` | Keep `deepcopy` default via `copy_basis(b) = deepcopy(b)` (S1) and route all 4 `Base.iterate` methods through frozen helper `copy_factorization(state)` (S3, see §4.4 & §9.2). Mmap/out-of-core specs override `copy_basis` (or advise users to use `initialize`/`expand!` loop). | S1, S3 |
| 8 | Manual `V[i]` loops bypassing kernels | `src/linsolve/gmres.jl:101-103` (→ `unproject!!`);<br>`src/eigsolve/biarnoldi.jl:281-284,292-295,350-351,405-408` (→ `project!!`/`unproject!!`; **R-NUM5**: **keep `src/eigsolve/biarnoldi.jl:352` (`MM[L + 1, i] = inner(W[L + 1], V[i])`) as an explicit manual loop** for exact bit-identity — only kernelize line `351` and the other listed sites);<br>`src/eigsolve/golubye.jl:66-69,81-84,285-292` (→ `project!!`/`unproject!!` / `orthogonalize!!`; **R-NUM1**: **remove `golubye.jl:235-239,274-278`** — keep those MGS loops untouched, consistent with §7 #10, avoiding per-step allocation) | Route the listed loops through `project!!` / `unproject!!` / `orthogonalize!!` so custom/strided bases execute bulk kernels. *(Bit-identity exception for `JULIA_NUM_THREADS > 1` only; at `JULIA_NUM_THREADS = 1` generic loops preserve exact summation order — see §1.3, B-6.)* *(Also note `gmres.jl:44` off-by-one `sizehint!(fact, krylovdim)` → `krylovdim + 1`.)* | S4 |
| 9 | Residual handoff `B[keep+1] = scale!!(residual(fact), 1/β)` then `shrink!` `pop!` aliases `fact.r` into basis | `src/eigsolve/lanczos.jl:106-112`, `arnoldi.jl:437-441`, `biarnoldi.jl:424-439`, `svdsolve.jl:247-273`, `gmres.jl:239-246` | Document as valid under copy-in contract provided `pop!` returns an owned vector (§4.1). Test explicitly with `CopyInBasis` poison-on-pop (§8). | S4, S6 |
| 10 | Incidental bugs & intentional MGS2/MGSIR note | • `src/factorizations/biarnoldi.jl:47`: `eps(typeof(nr))` on a 2-tuple → `eps(typeof(minimum(nr)))`<br>• `src/factorizations/lanczos.jl:331-335,368-372` & `src/eigsolve/golubye.jl:235-239,274-278` (**B-1**): **NOT a bug — do NOT change to `s += ds`!** `α` is the diagonal entry `H_kk` (already orthogonalized against `v === V[end]`); only the overlap with `q === V[end] === v` on the **last** iteration must be added, matching CGS2's `α += s[end]` at `lanczos.jl:320-321` / `golubye.jl:222-223` (and CGSIR at `lanczos.jl:352` / `golubye.jl:257`). Only the initializations `s = α` / `s = zero(α)` are dead. Preserve the exact semantics (optionally clarify with a comment or last-iteration assignment with zero numerical change).<br>• `src/linsolve/linsolve.jl:125-185`: `linselector` lacks `alg_rrule = nothing` kwarg (unlike `eigselector`)<br>• `src/algorithms.jl:508`: `LSMR` docstring says `krylovdim=1`, actual default at line `537` is `KrylovDefaults.krylovdim[]` | Fix `biarnoldi.jl:47`, `linsolve.jl`, and `algorithms.jl` in their owning shards. Leave `lanczos.jl:331-335,368-372` and `golubye.jl:235-239,274-278` numerically untouched. | S2 (`linsolve.jl`, `algorithms.jl`), S3 (`biarnoldi.jl`; note only in `lanczos.jl`), S4 (note only in `golubye.jl`) |

*Bonus verified bugs*:
- `src/factorizations/blocklanczos.jl:248,252` uses range `getindex` `V[(k - bs + 1):k]` — replace with comprehension in S3 (§4.1).
- `src/lssolve/lsmr.jl:81,87` (**R-NUM4**): early `α <= tol` or `β <= tol` leaves `length(V) < K`, causing `DimensionMismatch`/`BoundsError` on later iterations. Fix to `view(Vv, 1:length(V))` (line `81`) and `if length(V) < K` (line `87`) in S4 (bit-identical on normal runs).

---

## 8. Test Plan

| Test File (Shard S6) | What It Verifies |
| :--- | :--- |
| `test/basis/copyin_basis.jl` | Test-only `CopyInBasis{T} <: Basis{T}` implementing **ONLY** §4.1 required primitives (zero optional hooks, zero kernel overrides). Copies on every `getindex` and `setindex!`/`push!`, and **poisons** internal slot memory with `NaN` / sentinel on `pop!`, `popfirst!`, `resize!`, `empty!` to catch any aliasing bug (`D4` #2, #3, #4, #9). **Hardening (NB-8)**: (a) use a **different `u₀`** in GKL `initialize!` so a missing write-back at `gkl.jl:228` fails loudly; (b) instrument `getindex` with a `Threads.Atomic{Int}` in-flight counter asserting max concurrency `<= 1` under `JULIA_NUM_THREADS=4` (catches any unguarded concurrent read when `is_threadsafe_basis == false`); (c) explicitly test `LanczosIterator(...; keepvecs = false)`. Run across ALL solvers (`eigsolve` Lanczos/BlockLanczos/Arnoldi, `schursolve`, `realeigsolve`, `bieigsolve`, `geneigsolve`, `svdsolve`, `linsolve` GMRES/GMRES-DR, `reallinsolve`, `lssolve`, `reallssolve`, `exponentiate`, `expintegrator`) and ALL iterators (`LanczosIterator`, `BlockLanczosIterator`, `ArnoldiIterator`, `GKLIterator`, `BiArnoldiIterator`), across vector modes `:vector`, `:inplace`, `:outplace`, `:mixed`, `InnerProductVec`, `Tuple` (fallback), and `Float64`/`ComplexF64`. |
| `test/basis/strided_basis.jl` | `StridedBasis` unit tests: `flatstorage`/`wrapflat`/`innerweights` traits (incl. `Array{S,N}` reshape round-trip, `Base.memoryrefoffset(vec.ref) == 1` on Julia ≥ 1.11, `length(r) == 0` guard — R-MEM1, NB), fallback on `Tuple`/`InnerProductVec`/`MinimalVec`, capacity overflow error, `pop!` ownership (no aliasing), `copy_basis` & `deepcopy` zero-aliasing (R-MEM2), `popfirst!` forward column-loop shift at **`k = 5` CPU+GPU** (`keepvecs = false` allocates `maxdim = 2` — R-MEM4, NB), rectangular `basistransform!` (GMRES-DR `(m+1)×(k+1)` **preserving `length(b) == m + 1`**), weighted inner product (synthetic non-Euclidean positive weights matching `InnerProductVec`, incl. **fused weighted MGS** and `0.0` gap weights — R-MEM5, R-NUM NB), `rmul!` Givens (matching KrylovKit sign convention, NOT `BLAS.rot!`) & Householder, `block_reorthogonalize!` (incl. fallback when not `flatcompatible`), **mixed-eltype real nonsymmetric `eigsolve`/`bieigsolve` with complex eigenvalues on CPU+GPU** (R-NUM3), and solver tests vs `OrthonormalBasis` to floating-point tolerance (`tolerance(T)`). |
| `test/basis/bit_identity.jl` + `test/basis/snapshots_fdc8803.jl` | Plain-text hex snapshots (`reinterpret(UInt64, x)`) plus `VERSION` and BLAS config metadata generated from a clean `fdc8803` worktree on `cloudtop-2` at 1 thread (`JULIA_NUM_THREADS=1`, `JULIA_NO_SYSIMAGE=1` — R-INT11). Asserts are guarded by `get_num_threads() == 1` (or `disable_threads()` in `try`/`finally`), covering every solver & iterator (excluding explicitly documented §7 bug fixes #1 and #5; §7 #8 and `biarnoldi.jl:352` are bit-identical at 1 thread — R-NUM5; `lsmr.jl:81,87` is bit-identical on normal runs — R-NUM4). |
| `test/basis/allocations.jl` | `@allocated` regression checks (warmed up before measuring — R-INT11): warm-path `StridedBasis` `push!`, `setindex!`, `setscaled!`, `pushscaled!`, `project!!`, `unproject!!`, `rank1update!`, `basistransform!`, `rmul!(b, G)` == `0` B; `OrthonormalBasisSpec()` solver/iterator allocations `<=` `fdc8803` baseline. |
| `test/basis/constructors.jl` | All 8 algorithms: old N-arg positional ctors, `GMRES{O,S}(...)` (5-arg & 6-arg), full-arity positional ctor, `Accessors`/ConstructionBase-style rebuild preserving `basis`, structural `==`, `eigselector`/`linselector` (`CG` ignores `basis`, accepts `alg_rrule`)/`bieigsolve` kwarg threading, 3-arg `LanczosIterator(f, x₀, orth)`, 5-arg positional `BiArnoldiIterator`, all 6 `alg_rrule` propagation sites (incl. AD on `Tuple` vectors). |
| `test/basis/hazards.jl` | Targeted regression tests for §7 items 1–10 (incl. `n > 4096` for `prevpow` fix, `is_threadsafe_basis == false` basis under `JULIA_NUM_THREADS=4` with `Threads.nthreads() == 4` assertion, `GKL` `initialize!` write-back, `BiArnoldiIterator` `iterate` termination, `BlockLanczos` no range `getindex`, `LSMR` early `α <= tol` / `β <= tol` ring-buffer fix at `lsmr.jl:81,87`). |
| `test/gpu/*.jl` *(gated separate dir, no `CUDA` in CPU `test/Project.toml` — R-INT3)* | GPU `StridedBasis` tests (`CuMatrix`, `copyto!`, `popfirst!` `k = 5`, mixed-eltype real×complex, `view(CuMatrix, :, j)` offset handling, `KrylovKitCUDAExt` public-API checks) run only on `afeuerpfeil-gpu-1` via `gpu-test-run`. |
| Existing `test/aqua.jl` + `test/runtests.jl` + `docs/make.jl` | Full test suite run on `cloudtop-2` with `JULIA_NUM_THREADS=1` AND `JULIA_NUM_THREADS=4` (asserting `Threads.nthreads() == 4`), `JULIA_NO_SYSIMAGE=1`, plus `Aqua.test_all` / `Aqua.test_ambiguities` (distinct arities — R-NUM NB) and downstream `Test.detect_ambiguities(MPSKit, KrylovKit)`. `docs/make.jl` lists `man/basis_interface.md`. |

---

## 9. Implementation Wave Plan & Frozen Inter-Shard Contracts

### 9.1 Disjoint File-Ownership Shards

| Shard | Scope | Strictly Owned Files |
| :--- | :--- | :--- |
| **S1** | Core basis API, `AbstractBasisSpec`, `OrthonormalBasisSpec` in **`src/basisspec.jl`** included before `algorithms.jl` (R-INT1), generic `Basis{T}` fallbacks, traits (`is_threadsafe_basis` meaning concurrent `getindex` read-safe only, 2-arg `_use_multithreaded_array_kernel`), optional hooks (`truncate!`, `setscaled!`, `pushscaled!`, `pushscaled!!`, `copy_basis`), `OrthonormalBasis` fast paths (`allocate_basis(::OrthonormalBasisSpec, ...)` stays in `orthonormal.jl`), §7 #2–#6 | `src/basisspec.jl` *(new)*, `src/KrylovKit.jl`, `src/orthonormal.jl`, `src/dense/givens.jl`, `src/dense/reflector.jl` |
| **S2** | 8 algorithm structs + backward-compat & full-arity ctors, `KrylovDefaults.basis`, selectors (`eigselector`, `linselector` — NOT `bieigsolve`, which lives in S4, R-INT2), `alg_rrule` propagation (incl. `ChainRulesCoreExt`), `LSMR` docstring fix (`src/deprecated.jl` untouched) | `src/algorithms.jl`, `src/eigsolve/eigsolve.jl`, `src/linsolve/linsolve.jl`, `ext/KrylovKitChainRulesCoreExt/eigsolve.jl`, `ext/KrylovKitChainRulesCoreExt/svdsolve.jl` |
| **S3** | Parameterized factorizations & iterators (`basis`, `maxdim`, `keepvecs = false` → `maxdim = 2`), **13 recurrence helpers** generalized `::OrthonormalBasis` → `::Basis` (`lanczosrecurrence`×6, `arnoldirecurrence!!`×1, `block_lanczosrecurrence`×1, `gklrecurrence`×5 — R-NUM1), explicit unparameterized full-arity outer ctors (`LanczosIterator`, `GKLIterator`, `BlockLanczosIterator` — NB-2), `BiArnoldiIterator` 5-arg positional kept, `allocate_basis` calls in factorizations, `copy_factorization(state)` & `Base.iterate` updates (B-4), `block_reorthogonalize!` on `Basis`, §7 #1, #7, #10 (`biarnoldi.jl:47`; note-only on `lanczos.jl:331-335,368-372`), remove range `getindex` in `blocklanczos.jl` | `src/factorizations/lanczos.jl`, `src/factorizations/arnoldi.jl`, `src/factorizations/blocklanczos.jl`, `src/factorizations/gkl.jl`, `src/factorizations/biarnoldi.jl` |
| **S4** | Solvers: pass `basis`/`maxdim` to iterators, **`bieigsolve` `basis` kwarg** (`src/eigsolve/biarnoldi.jl:119-133` — R-INT2), **`golubyerecurrence`×6** generalized `::OrthonormalBasis` → `::Basis` (R-NUM1), `alg_rrule` in `lanczos.jl`/`blocklanczos.jl`/`svdsolve.jl`, `allocate_basis` in `golubye.jl`/`lsmr.jl`, `gmres.jl:44` off-by-one fix, **`lsmr.jl:81,87` early-termination ring-buffer fix** (R-NUM4), §7 #8 manual-loop kernelization (`gmres.jl`, `biarnoldi.jl` keeping line `352` as manual loop for exact bit-identity — R-NUM5, `golubye.jl` keeping lines `235-239,274-278` MGS loops untouched — R-NUM1) | `src/eigsolve/lanczos.jl`, `src/eigsolve/arnoldi.jl`, `src/eigsolve/blocklanczos.jl`, `src/eigsolve/biarnoldi.jl`, `src/eigsolve/golubye.jl`, `src/eigsolve/svdsolve.jl`, `src/linsolve/gmres.jl`, `src/lssolve/lsmr.jl`, `src/matrixfun/expintegrator.jl` |
| **S5** | `StridedBasisSpec` (+ export in `src/KrylovKit.jl` when S5 lands — NB-5), `StridedBasis` (`data`, `k`, `maxdim`, `proto`, pre-cached `colvecs::Vector{T}`, `weights`, host `hbuf`, lazy device-homogeneous `wbuf`/`buf`/`dhbuf`/`dUbuf` — R-MEM1/R-MEM6), `copy_basis` & `Base.deepcopy_internal` (R-MEM2), `flatstorage`, `flatcompatible`, `wrapflat` (per-Julia-version zero-offset CPU, `Base.memoryrefoffset == 1` — R-MEM1; `Array{S,N}` shape preserved — NB-6), `innerweights`, `flatalloc`, `_is_device_matrix` (unwrapping `SubArray`/`ReshapedArray`/`Adjoint`/`Transpose` — R-MEM11), BLAS-2/3 kernels (`rank1update!` R-NUM2, mixed-eltype R-NUM3, Givens explicit loop — R-NUM NB, fused weighted MGS — R-NUM NB, local scratch `block_reorthogonalize!`), copy-back `basistransform!` (no pointer-swap, keeps `k == m` — B-2/B-5), forward column-loop `popfirst!` (invalidates all views — R-MEM4), optional `KrylovKitCUDAExt.jl` (public CUDA API only, `CUDA = "5, 6"`, optional release helper — R-MEM7/R-MEM11), **`Project.toml` weakdeps/extensions/compat AND version bump `0.10.5 → 0.10.6`** (R-INT9) | `src/stridedbasis.jl` *(new)*, `ext/KrylovKitCUDAExt.jl` *(new)*, `Project.toml` (`[weakdeps]`/`[extensions]`/`[compat]` `CUDA = "5, 6"` + `version = "0.10.6"` — R-INT9; coordinate with S1 for `src/KrylovKit.jl` include & `StridedBasisSpec` export) |
| **S6** | All new tests (`CopyInBasis`, `StridedBasis`, bit-identity + `snapshots_fdc8803.jl`, allocations, constructors, hazards), separate gated GPU test dir (no `CUDA` in CPU `test/Project.toml` — R-INT3), `testsetup.jl`, `test/Project.toml`, `test/runtests.jl`, `docs/make.jl` (add `man/basis_interface.md` page — R-INT3) | `test/basis/*.jl` *(new)*, `test/gpu/*.jl` *(new, gated)*, `test/testsetup.jl`, `test/Project.toml`, `test/runtests.jl`, `docs/make.jl` |

*File overlap check*: Every file under `src/`, `ext/`, and `test/` belongs to **at most one** shard.

### 9.2 Frozen Inter-Shard Signatures

All shards may code in parallel against these exact names and signatures:

```julia
# Owned by S1 (src/basisspec.jl included before algorithms.jl, src/KrylovKit.jl, src/orthonormal.jl, src/dense/{givens,reflector}.jl)
abstract type AbstractBasisSpec end
struct OrthonormalBasisSpec <: AbstractBasisSpec end
allocate_basis(spec::AbstractBasisSpec, v::T, maxdim::Int) where {T}  # -> Basis{T} (empty, capacity maxdim)
is_threadsafe_basis(b::Basis)::Bool   # concurrent `getindex` read-safe ONLY; false for device matrices
copy_basis(b::Basis)                  # default: deepcopy(b); StridedBasis overrides explicitly
truncate!(b::Basis, k::Int)
setscaled!(b::Basis, i::Int, x, α::Number)
pushscaled!(b::Basis, r, α::Number)    # does NOT mutate r
pushscaled!!(b::Basis, r, α::Number)   # MAY mutate r
project!!(y::AbstractVector, b::Basis, x, α::Number = true, β::Number = false, r = Base.OneTo(length(b)))
unproject!!(y, b::Basis, x::AbstractVector, α::Number = true, β::Number = false, r = Base.OneTo(length(b)))
rank1update!(b::Basis, y, x::AbstractVector, α::Number = true, β::Number = true, r = Base.OneTo(length(b)))
basistransform!(b::Basis, U::AbstractMatrix)  # rectangular (m, n), m == length(b); MUST keep length(b) == m
orthogonalize!!(v::T, b::Basis{T}, [x::AbstractVector,] alg::Orthogonalizer) where {T}
reorthogonalize!!(v::T, b::Basis{T}, x::AbstractVector, alg::Orthogonalizer) where {T}
orthonormalize!!(v, b::Basis, [x::AbstractVector,] alg::Orthogonalizer)
LinearAlgebra.rmul!(b::Basis, G::Givens)
LinearAlgebra.rmul!(b::Basis, H::Householder)

# Owned by S2 (src/algorithms.jl)
KrylovDefaults.basis === OrthonormalBasisSpec()
# All 8 algs have trailing field `basis::B` (B <: AbstractBasisSpec)

# Owned by S3 (src/factorizations/*.jl)
LanczosIterator(f, x₀, orth = KrylovDefaults.orth, keepvecs = true; basis = KrylovDefaults.basis, maxdim = KrylovDefaults.krylovdim[])
LanczosIterator(f::F, x₀::T, orth::O, keepvecs::Bool, basis::B, maxdim::Int) where {F, T, O<:Orthogonalizer, B<:AbstractBasisSpec}
ArnoldiIterator(f, x₀, orth = KrylovDefaults.orth; basis = KrylovDefaults.basis, maxdim = KrylovDefaults.krylovdim[])
BlockLanczosIterator(f, x₀, maxdim, orth = KrylovDefaults.orth, qr_tol = KrylovDefaults.tol[]; basis = KrylovDefaults.basis)
BlockLanczosIterator(f::F, x₀::Block{T}, maxdim::Int, orth::O, qr_tol::S, basis::B) where {F, T, O<:Orthogonalizer, S<:Real, B<:AbstractBasisSpec}
GKLIterator(f, u₀, orth = KrylovDefaults.orth, keepvecs = true; basis = KrylovDefaults.basis, maxdim = KrylovDefaults.krylovdim[])
GKLIterator(f::F, u₀::TU, orth::O, keepvecs::Bool, basis::B, maxdim::Int) where {F, TU, O<:Orthogonalizer, B<:AbstractBasisSpec}
BiArnoldiIterator(f, v₀, w₀ = v₀, orth = KrylovDefaults.orth; basis = KrylovDefaults.basis, maxdim = KrylovDefaults.krylovdim[])
copy_factorization(state::LanczosFactorization)
copy_factorization(state::ArnoldiFactorization)
copy_factorization(state::GKLFactorization)
copy_factorization(state::BiArnoldiFactorization)
block_reorthogonalize!(R::Block{T}, V::Basis{T}) where {T}
# 13 recurrence helpers in S3 (+ 6 golubyerecurrence in S4) accept `::Basis` instead of `::OrthonormalBasis`

# Owned by S5 (src/stridedbasis.jl; exports `StridedBasisSpec` in S5 — NB-5; Project.toml version = "0.10.6")
struct StridedBasisSpec <: AbstractBasisSpec end
function StridedBasis(
    data::M, k::Int, proto::P,
    weights::W = nothing;
    hbuf::Union{Nothing, H} = nothing,
) where {S <: Number, M <: AbstractMatrix{S}, P, W <: Union{Nothing, AbstractVector{<:Real}}, H <: AbstractVector{S}}
    # Computes maxdim = size(data, 2), pre-caches colvecs::Vector{T} via wrapflat(proto, view(data, :, j)),
    # allocates host hbuf (length maxdim) if omitted, sets wbuf = buf = dhbuf = dUbuf = nothing.
    # Validates 0 <= k <= maxdim and (weights === nothing || length(weights) == size(data, 1)).
end
_is_device_matrix(data::AbstractMatrix)::Bool   # default false; unwraps SubArray/ReshapedArray/Adjoint/Transpose; true for CuMatrix in KrylovKitCUDAExt
_ensure_buf!(b::StridedBasis)                   # lazy device-homogeneous (n, maxdim) scratch for basistransform!
_ensure_wbuf!(b::StridedBasis)                  # lazy device-homogeneous length-n scratch for weighted projection
_ensure_dUbuf!(b::StridedBasis)                 # lazy device-homogeneous (maxdim, maxdim) staging buffer for U
flatstorage(x)              # -> Union{Nothing, AbstractVector} (Array{S,N} -> vec(x))
flatcompatible(proto, x)    # -> Bool (checks length, eltype, device/space)
wrapflat(prototype, col)    # -> zero-offset Array{S,N}/Vector{S} (CPU, memoryrefoffset == 1 on 1.11+) / offset CuVector (GPU) aliasing `col`
innerweights(x)             # -> Union{Nothing, AbstractVector{<:Real}} (same device as flatstorage(x); dense length-n, projection & fused MGS only)
flatalloc(proto, maxdim)    # -> (n, maxdim) AbstractMatrix
```

### 9.3 Merge & Verification Order

1. **Wave 1 (parallel)**: Merge **S1**, **S2**, **S3**, **S4** (S1 first for `src/basisspec.jl` + `src/KrylovKit.jl` exports/includes). S1 exports **only** `AbstractBasisSpec` and `OrthonormalBasisSpec` (NB-5).
2. **Wave 2**: Merge **S5** (`src/stridedbasis.jl`, `ext/KrylovKitCUDAExt.jl`, `Project.toml` weakdeps + version bump `0.10.6`, plus 2-line wire-up in `src/KrylovKit.jl` adding `include("stridedbasis.jl")` and `export StridedBasisSpec`).
3. **Wave 3**: Merge **S6** (`test/basis/*.jl`, `test/gpu/*.jl`, `test/testsetup.jl`, `test/Project.toml`, `test/runtests.jl`, `docs/make.jl`).
4. **Wave K gate** (see §12.4 for exact remote commands): `cloudtop-2` (`JULIA_NUM_THREADS=1` AND `JULIA_NUM_THREADS=4`, `JULIA_NO_SYSIMAGE=1`) full suite + `Aqua`, plus `afeuerpfeil-gpu-1` `test/gpu/*.jl`. Then **push `master`** before starting Wave T!

---

## 10. Open Questions & Verification Flags

| ID | Question | Impact / Owner |
| :--- | :--- | :--- |
| **OQ-1** | Should `AbstractBasisSpec`, `OrthonormalBasisSpec`, `StridedBasisSpec` be exported from `KrylovKit`, or kept qualified like `KrylovKit.Basis` / `KrylovKit.OrthonormalBasis`? | Public API surface (S1). Default recommendation: export the 3 `*Spec` symbols so users can write `eigsolve(...; basis = StridedBasisSpec())` without prefixing `KrylovKit.`. |
| **OQ-2** | **Resolved for CPU `Array` / `TensorMap` (R-MEM1, B-5)**: CPU `wrapflat` MUST return a zero-offset `Array{S,N}`/`Vector{S}` pre-cached in `b.colvecs` (`unsafe_wrap(Memory{S}, pointer(data, (j-1)*n+1), n)` + `Base.wrap(Array, mem, size(proto))` on Julia ≥ 1.11 so `memoryrefoffset == 1`; `unsafe_wrap(Array, ptr, size(proto); own = false)` on 1.10; `MPSKit.wrap_mapping(handle, ptr, n)` at `storage.jl:195-200` for mmap). No pointer-swap in `basistransform!` (§5.7). Remaining detail: verify Julia 1.10 CI behavior. | S5 (`src/stridedbasis.jl`). |
| **OQ-3** | **Resolved**: `CuArray` trait impls live in a new weakdep extension `KrylovKit/ext/KrylovKitCUDAExt.jl` (`[weakdeps]`/`[extensions]`/`[compat]` `CUDA = "5, 6"` in `Project.toml`); `TensorMap` trait impls live in `TensorKit/ext/TensorKitKrylovKitExt.jl` (NOT `MPSKit`, to avoid piracy); `GPUKrylovVec` lives in `MPSKit` ext. Remaining detail: verify `view(CuMatrix, :, j)` (`GPUArrays.derive`) offset handling with TensorKit CUDA exts at runtime on `gpu-cloudtop`. | S5 / Wave 2 (`KrylovKitCUDAExt.jl`) + downstream PRs. |
| **OQ-4** | **Resolved by `tk-flat-feasibility`**: `TensorMap` with `InnerProductStyle(x) === EuclideanInnerProduct()` has contiguous flat storage; Abelian sectors (`Trivial`, `U1`, `Zn`, `FermionParity`) have Euclidean `inner == dot(t.data, s.data)`; non-Abelian (`SU2`, …) have per-block constant weight `dim(c)` on contiguous ranges (`TensorKit` `vectorinterface.jl:124-139`). `BlockTensorMap`, `SparseBlockTensorMap`, `AdjointTensorMap`, `DiagonalTensorMap`, and `BraidingTensor` keep `flatstorage = nothing` → `OrthonormalBasis`. | Downstream `TensorKitKrylovKitExt.jl`. |
| **OQ-5** | When a user passes `StridedBasisSpec()` together with the default `orth = ModifiedGramSchmidt2()`, should `StridedBasis` run a contiguous column-loop MGS2 (preserving exact MGS2 orthogonality) or auto-switch/warn? | S5 & §5.8 benchmark gate. Recommendation: run contiguous column-loop MGS2 by default (still avoids `Vector{Vector}` pointer chasing), using `b.weights` when weighted (NB-4), and unlock single-`gemv` when `orth isa ClassicalGramSchmidt | ClassicalGramSchmidt2 | ClassicalGramSchmidtIR`. |
| **OQ-6** | **Resolved (B-1) — NOT a bug**: `lanczos.jl:331-335,368-372` and `golubye.jl:235-239,274-278` write `s = α` / `s = zero(α); for q in V; w, s = orthogonalize!!(w, q, ModifiedGramSchmidt()); end; α += s`. Overwriting `s` is **intentional**: `α` is the diagonal element `H_kk` (already orthogonalized against `v === V[end]`), so only the overlap with `q === V[end] === v` on the **last** iteration belongs in `α` — exactly matching CGS2's `α += s[end]` at `lanczos.jl:320-321` / `golubye.jl:222-223` (and CGSIR at `lanczos.jl:352` / `golubye.jl:257`). Only the `s = α` / `s = zero(α)` initializations are dead. Do **NOT** accumulate `s += ds`; preserve exact semantics and remove from `bit_identity.jl` exceptions. | S3, S4 (note-only). |
| **OQ-7** | `GMRES` `basistransform!` at `src/linsolve/gmres.jl:241` passes `hcat(vcat(U, zeros(T, 1, k)), w)` of size `(m + 1, k + 1)` — confirm whether `b.data` has `maxdim = krylovdim + 1` and `length(b) == m + 1` (after line `240` `push!(V, ...)`). | Confirmed true (`k < m <= krylovdim` ⇒ `k + 1 <= krylovdim < krylovdim + 1`; `basistransform!` uses `copyto!` and leaves `b.k == m + 1` until `shrink!(fact, k)` at line `246` — B-2, B-5). |
| **OQ-9** | **Resolved naming in S1/S2**: `src/algorithms.jl:537` sets `LSMR` default `krylovdim = KrylovDefaults.krylovdim[]` while docstring line `508` says `krylovdim=1`. Update docstring to match actual code in S2 (§7 item 10). | S2. |
| **OQ-10** | **StridedBasis `wrapflat` + `Base.wrap(Array, mem, (n,))` on Julia 1.10 vs 1.11+**: `Memory{T}` was introduced in Julia 1.11, whereas `Project.toml:27` declares `julia = "1.10"`. Guard with `@static if VERSION >= v"1.11"` (see §5.2 for `memoryref` / `Base.wrap` vs `unsafe_wrap(Memory{S}, ptr, n)` when `memoryrefoffset == 1` is required), and on Julia 1.10 use `unsafe_wrap(Array, ptr, (n,))` with **no pointer-swap** in `basistransform!` (§5.7, B-5). | S5. |

---

## 11. Audit Log (Goldfish Spec Audit Resolution)

Summary of findings from the Goldfish audit of commit `eb92d4b` and how each was resolved in this revision:

- **B-1 (math — MGS2/MGSIR `s` overwrite)**: Removed the erroneous `s += ds` "fix" from §1.3, §7 item 10, OQ-6, S3, and S4. Overwriting `s` is intentional (only the `q === V[end] === v` overlap belongs in diagonal `α`, matching CGS2 `α += s[end]` at `lanczos.jl:320-321` / `golubye.jl:222-223`); noted dead `s = α` / `s = zero(α)` initializations and removed from bit-identity exceptions.
- **B-2 (`basistransform!` length invariant)**: Stated in §4.2, §4.3, §5.4, §5.7, and §9.2 that `basistransform!(b, U)` (`m × n`, `m == length(b)`) MUST leave `length(b) == m` unchanged; slots `n+1:m` may hold stale data until overwritten before `shrink!`. Verified against `lanczos.jl:107-112`, `arnoldi.jl:438-441`, `biarnoldi.jl:424-439`, `svdsolve.jl:232-248`, and GMRES-DR `gmres.jl:240-246` (`(m+1)×(k+1)` with `length(b) == m+1`).
- **B-3 (`StridedBasis` struct & GPU staging)**: Typed `buf::Union{Nothing, M}` with `_ensure_buf!(b)` (justification vs `#undef`), added separate length-`n` `wbuf::Union{Nothing, B}` (keeping `hbuf` length `maxdim`), added device staging buffers `dhbuf`/`dUbuf` with `_is_device_matrix(data)` generic trait (no CUDA types in core) and `copyto!` staging contract for CPU `y`/`x`/`U`, and required `innerweights(x)` on the same device as `flatstorage(x)` (or one-time copy in `allocate_basis`).
- **B-4 (`copy_basis` / `copy_factorization`)**: Assigned `copy_basis(b) = deepcopy(b)` to S1 and froze `copy_factorization(state)` methods for `LanczosFactorization`, `ArnoldiFactorization`, `GKLFactorization`, and `BiArnoldiFactorization` in S3 (§4.4, §7 #7, §9.2), updating `Base.iterate` at `arnoldi.jl:130`, `lanczos.jl:167`, `gkl.jl:178`, and `biarnoldi.jl:50`.
- **B-5 (`wrapflat` GC rooting & no pointer-swap)**: Cited Julia Base 1.13.4 `base/array.jl:3217-3255` and `base/boot.jl:594-596` (`Base.wrap(Array, memoryref(parent(col).ref.mem, offset), (n,))` roots `Memory` while preserving `memoryrefoffset == offset`; for strict `memoryrefoffset == 1` as in `TensorKit`, use `unsafe_wrap(Memory{S}, pointer(col), n)` + `Base.wrap` with parent ref per `MPSKit` `storage.jl:125-146`). Made `copyto!` (no pointer-swap) normative in §5.7 for Julia 1.10 / mmap safety.
- **B-6 (bit-identity exception for §7 #8)**: Added §7 item 8 manual-loop kernelization to §1.3 exceptions for `JULIA_NUM_THREADS > 1` only; mandated `bit_identity.jl` run at `JULIA_NUM_THREADS = 1`, where generic loops stay bit-identical.
- **NB-1 (`OrthonormalBasis` range `getindex`)**: Kept untyped `Base.getindex(b::OrthonormalBasis, i)` in §4.1 (used at `test/factorize.jl:388`).
- **NB-2 (unparameterized outer ctors)**: Specified explicit unparameterized full-arity outer ctors for `LanczosIterator` (`lanczos.jl:134`), `GKLIterator` (`gkl.jl:151`), and `BlockLanczosIterator` (`blocklanczos.jl:140`) in §2.6 and §9.2 (assigned to S3).
- **NB-3 (`BiArnoldiFactorization` single `VB`)**: Froze `BiArnoldiFactorization{T, S, VB<:Basis{T}}` to a single `VB` parameter in §2.6.
- **NB-4 (`StridedBasis` `popfirst!`, weighted MGS, `block_reorthogonalize!`)**: Chose O(n·k) column shift for `popfirst!` (no circular offset), required weighted MGS to apply `b.weights`, and required `block_reorthogonalize!` to fall back to generic unless `flatcompatible` with explicit scratch specs (§5.4).
- **NB-5 (staged exports)**: Restricted S1 exports to `AbstractBasisSpec, OrthonormalBasisSpec`; deferred `StridedBasisSpec` export to S5 (§2.1, §9.1, §9.2, §9.3).
- **NB-6 (`flatcompatible` eltype & `Array{S,N}` reshape)**: Updated `flatcompatible` docstring to include eltype check and specified `flatstorage(x::Array{S,N}) = vec(x)` with `wrapflat` reshaping back to `size(proto)` (§5.2).
- **NB-7 (`biarnoldi.jl:352` conjugation)**: Noted that converting `MM[L+1, i] = inner(W[L+1], V[i])` to `project!!` over `V` requires `conj!` on the result (§7 #8, S4).
- **NB-8 (`CopyInBasis` test hardening)**: Added distinct `u₀` for GKL `initialize!`, `Threads.Atomic` in-flight concurrency counter in `getindex` under 4 threads, and `LanczosIterator(...; keepvecs = false)` to `test/basis/copyin_basis.jl` (§8).
- **NB-9 (`CUDA` compat & line citations)**: Set weakdep compat `CUDA = "5, 6"` (matching `QuantumSimulator/julia/Manifest.toml` CUDA `6.4.2`), fixed line citations (`arnoldi.jl:129→130`, `gkl.jl:179→178`, `blocklanczos.jl:100→100-103`, `lanczos.jl:332→331` / `369→368`, `golubye.jl:236→235` / `275→274`), and documented the `lsmr.jl:86-91` early-`α <= tol` ring-buffer edge case (§3.3).

### Plan Review Round 2 (R-INT / R-MEM / R-NUM Resolution)

| ID | Summary of Resolution | Spec Section(s) |
| :--- | :--- | :--- |
| **R-INT1** | Added `src/basisspec.jl` (S1) included before `algorithms.jl`; `allocate_basis(::OrthonormalBasisSpec)` stays in `orthonormal.jl`. | §2.1, §9.1, §9.2 |
| **R-INT2** | Moved `bieigsolve` `basis` kwarg (`src/eigsolve/biarnoldi.jl:119-133`) from S2 to S4. | §9.1 |
| **R-INT3** | Assigned `docs/make.jl`, `test/Project.toml`, `test/runtests.jl`, and gated `test/gpu/*.jl` (no `CUDA` in CPU test env) to S6. | §8, §9.1, §9.3 |
| **R-INT4** | Wave T `TensorKit`: `[weakdeps]`/`[extensions]`/`[compat] KrylovKit="0.10.6"`, `test/Project.toml` fork source, no `CUDA` import in ext (dispatch `SubArray{S,1,<:Matrix}` vs generic `AbstractVector`), test files `test/other/krylovkit.jl` & `test/cuda/krylovkit.jl`. | §12.1 |
| **R-INT5** | Wave M: attach storage-driven basis in `resolve_environment_solver(...; storage)` (not inside `_with_krylov_context`, which closes over outer `alg`). | §12.2 |
| **R-INT6** | Wave M: `resolve_environment_solver(...; storage)` preserves explicit user basis; route `infinite_envs.jl:54,99,108-119`, `qp_envs.jl:156,469` (after `_qp_benvs`), `left_qp_sweep`, `exci_transfer_system` defaults. | §12.2 |
| **R-INT7** | Wave M/TaSK: structural `==` resets `basis` to default in MPSKit `integrators.jl:35` and MPSKitTaSK `compat.jl:490`; TaSK `_retol` preserves `a.basis` (7-arg ctor when `hasproperty`). | §12.2 |
| **R-INT8** | Wave M: `AdaptiveKrylov` struct/inner/outer ctors/both `adapt_solver` sites (247,260)/`Defaults.alg_eigsolve`; `QuasiparticleAnsatz` env solves via `qp_envs`, outer QP eigsolve stays `OrthonormalBasis` fallback. | §12.2 |
| **R-INT9** | Fork version bumped `0.10.5 → 0.10.6` (S5 owns `Project.toml`); `[sources] KrylovKit` in `QuantumSimulator/julia/Project.toml` (root; `QSMPS` has no direct dep); test with `JULIA_NO_SYSIMAGE=1`. | header, §9.1, §9.2, §12.3, §12.4 |
| **R-INT10** | Push-before-downstream-test order `K → push master → T → push main → M → push main → W`, with exact `cloudtop2-test-run` / `gpu-test-run` `--root` commands. | §9.3, §12.4 |
| **R-INT11** | Bit-identity snapshots generated from `fdc8803` worktree on `cloudtop-2` at 1 thread as plain-text hex (`reinterpret(UInt64, x)`) + `VERSION`/BLAS metadata in `test/basis/snapshots_fdc8803.jl`; asserts guarded by `get_num_threads() == 1`; warm up before `@allocated`. | §1.3, §8 |
| **R-INT NB** | Frozen `StridedBasis` ctor (§9.2); MPSKitTaSK suite in M/W gate (§12.4); `ScratchOutputOperator` + `StridedBasis` test (§12.2); Aqua piracy rule (`GPUKrylovVec` only, §12.2); `Threads.nthreads() == 4` assertion in 4-thread gate (§1.3, §8). | §1.3, §8, §9.2, §12.2, §12.4 |
| **R-MEM1** | Pre-cached `colvecs::Vector{T}` (zero per-`getindex` alloc/finalizer); per-Julia-version zero-offset CPU recipe (`unsafe_wrap(Memory{S}, ...)` + `Base.wrap` on 1.11+, `unsafe_wrap(Array, ...)` on 1.10, `wrap_mapping` at `storage.jl:195-200` for mmap); assert `memoryrefoffset == 1`; `TensorKit` `wrapflat` rejects `SubArray`/nonzero-offset `Array`. | §5.1, §5.2, §5.3, §8, §12.1 |
| **R-MEM2** | Explicit `copy_basis(::StridedBasis)` and `Base.deepcopy_internal` (fresh `flatalloc`, copy `1:k`, rebuild `colvecs`, share `proto`/`weights`, scratch `nothing`); zero-aliasing tests. | §4.4, §5.3, §8, §9.1 |
| **R-MEM3** | `getindex` liveness contract raised to `≥ 2 * bs_max` live slots for `BlockLanczos` (`blocklanczos.jl:248-259`); small-pool bases must return copies. | §4.1 |
| **R-MEM4** | `StridedBasis` `popfirst!` uses forward column-by-column loop (no overlapping `copyto!`, UB on CUDA), invalidates all outstanding views; test `k = 5` CPU+GPU. | §4.1, §5.4, §8 |
| **R-MEM5** | Dense length-`n` `innerweights` stays `StridedBasis` contract (`0.0` gap weights OK, zero-init padding); `MPSKit` uses RLE `_KrylovBlockWeights` inside custom kernels. | §5.1, §8, §12.2 |
| **R-MEM6** | `StridedBasis` struct finalized: `dUbuf::Union{Nothing,M}`, device-homogeneous (`data`/`buf`/`wbuf`/`dhbuf`/`dUbuf` same device, `hbuf` on host), local scratch for `block_reorthogonalize!`, `HostStagedBasis` separate `Basis` subtype. | §5.1, §5.4, §12.2 |
| **R-MEM7** | GPU `StridedBasis` single-task/single-stream; `is_threadsafe_basis` means concurrent `getindex` read-safe only (`false` for device matrices); no graph-capture of `project!!`/`_ensure_buf!`; optional release helper in CUDA ext; `HostStagedBasis` uses `_PinnedHostBuf` + ctx checks + `GC.@preserve` + `CuEvent`. | §4.5, §5.1, §12.2 |
| **R-MEM8** | `MmapBasis`: `preallocate = true` always (incl. lazy `buf`), `wrap_mapping`, tmpfs warning, `pop!` copies out, not fork-safe, test ENOSPC + `live_mappings()` baseline after GC. | §12.2 |
| **R-MEM9** | `StridedBasis` kernels never spawn Julia threads and never set BLAS threads globally; callers using threaded outer loops set `BLAS.set_num_threads(1)`. | §5.1 |
| **R-MEM10** | Never `unsafe_free!`/`_free_temp_gpu_tensor!` a `TensorMap` wrapping a `StridedBasis` column (guard offset≠0 / `mightalias`); `HostStagedBasis` uses custom `Float64`-accumulated reduction kernel for `project!!`/`orthogonalize!!` (`unproject!!`/`basistransform!` stay in `S`). | §12.2 |
| **R-MEM11** | `KrylovKitCUDAExt` uses public CUDA API only (`CuMatrix`, `copyto!`, `mul!`, `view`) for `CUDA = "5, 6"`; `_is_device_matrix` unwraps `SubArray`/`ReshapedArray`/`Adjoint`/`Transpose` via `parent`. | §5.1, §9.1, §9.2 |
| **R-MEM NB** | `keepvecs = false` allocates `maxdim = 2`; `weights` eltype `real(S)`; `Array{S,N}` `wrapflat` keeps `size(proto)`; guard `length(r) == 0`; fixed `storage.jl` citation `125-146 → 195-200`. | §3.4, §4.1, §5.1, §5.2, §5.4 |
| **R-NUM1** | Generalized all 19 recurrence helpers `::OrthonormalBasis` → `::Basis` (13 in S3 + 6 `golubyerecurrence` in S4); removed `golubye.jl:235-239,274-278` from §7 #8; kept `66-69,81-84,285-292`. | §4.2, §7 #8, §9.1, §9.2 |
| **R-NUM2** | `StridedBasis` `rank1update!` formula: `mul!(Vr, reshape(flatstorage(y), :, 1), x', α, iszero(β) ? false : β)` (or `ger!`/`gerc!` + `fill!` on `β == 0`); stage `x` into `dhbuf` on device. | §5.4 |
| **R-NUM3** | Mixed-eltype handling (real basis × complex coeff): fast path only on matching eltype & `flatcompatible`, else real/imag split or generic fallback; test real nonsymmetric `eigsolve`/`bieigsolve` with complex eigenvalues CPU+GPU. | §5.4, §8 |
| **R-NUM4** | `LSMR` early-termination ring-buffer fix: `lsmr.jl:81` `view(Vv, 1:length(V))`, `lsmr.jl:87` `if length(V) < K`; added to D-U4 fixes + `hazards.jl`. | §1.3, §3.3, §7, §8, §9.1 |
| **R-NUM5** | Precise bit-identity exceptions: keep `biarnoldi.jl:352` as manual `inner(W[L+1], V[i])` loop (exact bit-identity); kernelize `351` & others; clarified GKL/`prevpow` scope. | §1.3, §7 #8, §8, §9.1 |
| **R-NUM NB** | Weighted MGS fused single-pass loop (`s = Σ conj(q_i) w_i v_i`, no `wbuf`); Givens explicit loop (do NOT use `BLAS.rot!`); local scratch for `block_reorthogonalize!`; 5-arg `BiArnoldiIterator` kept; `deprecated.jl` untouched; Aqua arities distinct. | §2.1, §2.6, §5.1, §5.4, §8 |

---

## 12. Downstream Waves T / M / W (Normative)

This section is **normative** for the downstream repos implementing Decision `D-U3` (`TensorKit.jl`, `MPSKit.jl`, `MPSKitTaSK.jl`, and `QuantumSimulator/julia`).

### 12.1 Wave T — `TensorKit.jl` (`ext/TensorKitKrylovKitExt.jl`)

- **`Project.toml` (`R-INT4`)**: Add `[weakdeps] KrylovKit = "0b1a1467-8014-51b9-945f-bf0ae24f4b77"`, `[extensions] TensorKitKrylovKitExt = "KrylovKit"`, `[compat] KrylovKit = "0.10.6"`.
- **`test/Project.toml` (`R-INT4`)**: Add `KrylovKit` dep and `[sources] KrylovKit = {url = "https://github.com/AFeuerpfeil/KrylovKit.jl", rev = "master"}` (available only after Wave K pushes `master` — §12.4).
- **No `CUDA` import (`R-INT4`)**: `TensorKitKrylovKitExt` MUST NOT import `CUDA`. Dispatch `wrapflat` on `col::SubArray{S,1,<:Matrix}` (CPU: rejected with `ArgumentError`!) vs `col::Array{S,1}` (CPU: MUST have `Base.memoryrefoffset(col.ref) == 1` on Julia ≥ 1.11, else `ArgumentError` — `R-MEM1`) vs generic `col::AbstractVector` (GPU offset `CuVector` passthrough via `GPUArrays.derive`).
- **Traits**: Define `flatstorage`, `flatcompatible`, `wrapflat`, `innerweights` for `TensorMap` gated strictly on `InnerProductStyle(x) === EuclideanInnerProduct()`. Abelian sectors (`Trivial`, `U1`, `Zn`, `FermionParity`) return `innerweights = nothing`; non-Abelian sectors (`SU2`, …) return dense real `dim(c)` weights per block (cached per space). `BlockTensorMap`, `SparseBlockTensorMap`, `AdjointTensorMap`, `DiagonalTensorMap`, `BraidingTensor` keep `flatstorage = nothing`.
- **Tests (`R-INT4`)**: `test/other/krylovkit.jl` (CPU: abelian/SU2/fermionic `inner` equality, `memoryrefoffset == 1`, `SubArray`/nonzero-offset rejection, permute/transpose on wrapped columns, `StridedBasis` `eigsolve`/`linsolve` vs `OrthonormalBasis`) and `test/cuda/krylovkit.jl` (GPU on `afeuerpfeil-gpu-1`).

### 12.2 Wave M — `MPSKit.jl` (+ `MPSKitTaSK.jl` compat)

- **Storage-driven basis selection (`R-INT5`, `R-INT6`)**:
  - Do **NOT** attach bases inside `_with_krylov_context` (`src/algorithms/krylov_dispatch.jl:182-227`): its callback closes over the outer `alg`, so replacing `alg` inside has no effect.
  - Add `storage` kwarg to `resolve_environment_solver(alg, below, operator, above; storage = MemoryStorage())` (`src/environments/abstract_envs.jl:158-164`).
  - Map `MemoryStorage` → default (`OrthonormalBasisSpec()`), `DiskStorage` → `MmapBasisSpec`, `HostEnvStorage` → `HostStagedBasisSpec`.
  - Attach the storage-driven basis **only** when `alg.basis isa OrthonormalBasisSpec` (default) — preserve any explicit user basis.
  - Route `infinite_envs.jl:54,99,108-119` through `resolve_environment_solver(...; storage)`.
  - In `qp_envs.jl:156,469`, call `resolve_environment_solver` **after** `_qp_benvs` with `storage = envs.storage`.
  - Pass storage from `left`/`lenvs` in `left_qp_sweep` (`qp_envs.jl:135-144`); keep `exci_transfer_system` defaults.
- **Structural `==` and `_retol` (`R-INT7`)**:
  - In `MPSKit` `src/algorithms/timestep/integrators.jl:35` and `MPSKitTaSK` `src/TaSK/compat.jl:490`, compare algorithms with `basis` reset to default (`KrylovKit.OrthonormalBasisSpec()`).
  - In `MPSKitTaSK` `src/TaSK/compat.jl:478-479` (`_retol`), preserve `a.basis` using the 7-arg positional constructor when `hasproperty(a, :basis)`.
- **`AdaptiveKrylov` and `QuasiparticleAnsatz` (`R-INT8`)**:
  - Add trailing `basis` field + type parameter to `AdaptiveKrylov` (`src/utility/dynamictols.jl`), updating the inner constructor (`:184-203`), outer/kwarg constructors, both `adapt_solver` return sites (`:247,260`), and `Defaults.alg_eigsolve`.
  - `QuasiparticleAnsatz`: environment solves pick storage-driven basis via `qp_envs`; outer eigsolve on QP vectors stays on the `OrthonormalBasis` fallback (no `flatstorage` for QP vectors).
- **`MmapBasis` (`R-MEM8`)**:
  - Backed by `MmapStorage` with **`preallocate = true` always** (sparse mappings can raise `SIGBUS`).
  - Lazy `buf` MUST go through the same preallocating helper (`similar(MmapStorage)` drops `preallocate`).
  - Reshape via refcounted `MPSKit.wrap_mapping(handle, ptr, n)` (`src/environments/storage.jl:195-200`).
  - Document tmpfs warning and non-fork-safety; `pop!` MUST copy out (otherwise a leaked view pins the entire unlinked file).
  - Tests: verify `ENOSPC` handling and that `live_mappings()` returns to baseline after GC.
- **`HostStagedBasis` (`R-MEM5`, `R-MEM6`, `R-MEM7`, `R-MEM10`)**:
  - Separate `Basis` subtype in `MPSKitCUDAExt` (NOT a `StridedBasis` alias).
  - Uses `_PinnedHostBuf` with CUDA context checks, `GC.@preserve`, and `CuEvent` waits.
  - Uses RLE `_KrylovBlockWeights` inside custom `Float64`-accumulated reduction kernels (`ext/mpskit_krylov_vec.jl`) for `project!!` / `orthogonalize!!` (cuBLAS cannot accumulate `Float32` in `Float64`); `unproject!!` / `basistransform!` stay in `S`.
  - **Aqua piracy rule (`R-INT NB`)**: `MPSKit` defines KrylovKit traits **only** on `GPUKrylovVec` (never on `TensorMap`, which belongs to `TensorKitKrylovKitExt`).
- **GPU freeing guard (`R-MEM10`)**: Never call `unsafe_free!` / `_free_temp_gpu_tensor!` on a `TensorMap` wrapping a `StridedBasis` column (shared `Managed` allocation would free the whole basis!). Guard `_free_temp_gpu_tensor!` to skip when `offset != 0` or `mightalias`.
- **Tests**: Environment solves with `MmapBasis`/`HostStagedBasis` match `MemoryStorage` to tolerance; peak-RSS / VRAM checks; **`ScratchOutputOperator` + `StridedBasis`** test (`R-INT NB`); `MPSKitTaSK` suite (`R-INT NB`).

### 12.3 Wave W — `QuantumSimulator/julia`

- **Root `[sources]` (`R-INT9`)**: Add `KrylovKit = {url = "https://github.com/AFeuerpfeil/KrylovKit.jl", rev = "master"}` in `QuantumSimulator/julia/Project.toml` (root workspace only — `QSMPS/Project.toml` has no direct `KrylovKit` dep; `QSEDOracle` and `LatticeSymmetries` inherit it from the root manifest). `TensorKit` and `MPSKit` already point to the forks on `rev = "main"`.
- **Sysimage note (`R-INT9`)**: `tools/sysimage_discovery.jl` includes `:KrylovKit` and `:TensorKit` in the Layer-1 base sysimage (`qs_base_sysimage.so`). During K/T/M/W validation before rebuilding the sysimage, always pass `JULIA_NO_SYSIMAGE=1`.
- **Verification**: Re-resolve `Manifest.toml`, run `QSEDOracle`, `QSMPS`, `MPSKitTaSK`, and `Test.detect_ambiguities(MPSKit, KrylovKit)` on `cloudtop-2`.

### 12.4 Push-Before-Downstream-Test Order & Remote Commands (`R-INT10`)

`cloudtop2-test-run --root ~/wt/<Repo>` and `gpu-test-run --root ~/wt/<Repo>` stage **only that single repo**, so downstream `[sources]` pull upstream from `origin`. Required sequence:

```text
Wave K (test) → push origin/master → Wave T (test) → push origin/main → Wave M (test) → push origin/main → Wave W (test)
```

Exact remote commands (verified against `cloudtop2-test-run --help` and `gpu-test-run --help`):

```bash
# 0. One-time fdc8803 bit-identity snapshot generation on cloudtop-2 (1 thread, plain-text hex)
cloudtop2-test-run --root ~/wt/kk-snap-fdc8803 --timeout 600 -- \
  env JULIA_NUM_THREADS=1 JULIA_NO_SYSIMAGE=1 \
  ~/bin/julia --startup-file=no --project=test test/gen_snapshots_fdc8803.jl

# 1. Wave K — KrylovKit.jl (1 thread + 4 threads on cloudtop-2, GPU on afeuerpfeil-gpu-1)
cloudtop2-test-run --root ~/wt/KrylovKit.jl --timeout 600 -- \
  env JULIA_NUM_THREADS=1 JULIA_NO_SYSIMAGE=1 \
  ~/bin/julia --startup-file=no --project=test test/runtests.jl
cloudtop2-test-run --root ~/wt/KrylovKit.jl --timeout 600 -- \
  env JULIA_NUM_THREADS=4 JULIA_NO_SYSIMAGE=1 \
  ~/bin/julia --startup-file=no --project=test test/runtests.jl
gpu-test-run --root ~/wt/KrylovKit.jl --timeout 600 -- \
  env JULIA_NUM_THREADS=1 JULIA_NO_SYSIMAGE=1 \
  ~/bin/julia --startup-file=no --project=test/gpu test/gpu/runtests.jl
# → git -C ~/wt/KrylovKit.jl push origin master

# 2. Wave T — TensorKit.jl (after KrylovKit master pushed)
cloudtop2-test-run --root ~/wt/TensorKit.jl --timeout 900 -- \
  env JULIA_NUM_THREADS=4 JULIA_NO_SYSIMAGE=1 \
  ~/bin/julia --startup-file=no --project=test test/runtests.jl other/krylovkit
gpu-test-run --root ~/wt/TensorKit.jl --timeout 900 -- \
  env JULIA_NUM_THREADS=1 JULIA_NO_SYSIMAGE=1 \
  ~/bin/julia --startup-file=no --project=test test/runtests.jl cuda/krylovkit
# → git -C ~/wt/TensorKit.jl push origin main

# 3. Wave M — MPSKit.jl (after KrylovKit master + TensorKit main pushed)
cloudtop2-test-run --root ~/wt/MPSKit.jl --timeout 900 -- \
  env JULIA_NUM_THREADS=4 JULIA_NO_SYSIMAGE=1 \
  ~/bin/julia --startup-file=no --project=test test/runtests.jl
gpu-test-run --root ~/wt/MPSKit.jl --timeout 900 -- \
  env JULIA_NUM_THREADS=1 JULIA_NO_SYSIMAGE=1 \
  ~/bin/julia --startup-file=no --project=test test/runtests.jl
# → git -C ~/wt/MPSKit.jl push origin main

# 4. Wave M/W — MPSKitTaSK.jl compat & QuantumSimulator workspace
cloudtop2-test-run --root ~/wt/MPSKitTaSK.jl --timeout 600 -- \
  env JULIA_NUM_THREADS=4 JULIA_NO_SYSIMAGE=1 \
  ~/bin/julia --startup-file=no --project=test test/runtests.jl
cloudtop2-test-run --root ~/projects/QuantumSimulator/julia --timeout 900 -- \
  env JULIA_NUM_THREADS=4 JULIA_NO_SYSIMAGE=1 \
  ~/bin/julia --startup-file=no --project=. QSEDOracle/test/runtests.jl
cloudtop2-test-run --root ~/projects/QuantumSimulator/julia --timeout 900 -- \
  env JULIA_NUM_THREADS=4 JULIA_NO_SYSIMAGE=1 \
  ~/bin/julia --startup-file=no --project=. QSMPS/test/runtests.jl --fast
```

## Changelog (0.10.6)

Behaviour notes for users and downstream basis implementers:

- **Capacity overflow on `StridedBasis` throws `ArgumentError`.** Pushing beyond `maxdim`
  (`push!`, `pushscaled!`, `pushscaled!!`) raises an `ArgumentError` with a
  "StridedBasis capacity overflow" message. Previously this situation did not arise
  (only the dynamically growing `OrthonormalBasis` existed); other fixed-capacity bases may
  still throw `BoundsError` per §4.1. Size `maxdim` per the capacity table in §3.3
  (e.g. `krylovdim + 1` for `GMRES`, `maxdim ≥ 1 + number of expand! steps` for `GKLIterator`).
- **Precision-lowering `U` eltypes take the generic fallback.** In
  `basistransform!(b::StridedBasis{<:Any,S}, U)`, a `U` with `promote_type(S, eltype(U)) !== S`
  (e.g. a `Float64` `U` on a `Float32`/`ComplexF32` basis) is routed through the generic
  fallback, which builds `promote_type`-typed vectors and writes them back via `setindex!`;
  this throws an `ArgumentError` whenever the promoted vector is not `flatcompatible` with the
  basis prototype (e.g. `Vector{Float64}` into a `Float32` `StridedBasis`). Promotable mixed
  eltypes (`promote_type(S, eltype(U)) === S`, e.g. real `U` on a complex basis) stay on the
  BLAS-3 fast path.
- **Non-CUDA device backends** must override **both** `_is_device_array` (instance trait)
  and `_is_device_matrix_type` (type-level trait used by `is_threadsafe_basis(::Type)`),
  otherwise device storage may be treated as host memory (threaded kernels, host staging).
- **Recommended spec**: use `StridedBasisSpec()` together with `ClassicalGramSchmidt2()`
  (BLAS-2 `gemv` projections on contiguous column storage) for large dense / GPU vectors.

### 0.10.7 follow-up fixes

- `ArnoldiIterator{F,T,O}(operator, x₀, orth)` converts its arguments to `F`/`T`/`O` again,
  matching the implicit default constructor at `fdc8803`.
- `basistransform!` on device `StridedBasis`: device `U` with a different (promotable) eltype
  is converted by broadcast on the device (no scalar-indexing `copyto!` fallback); host `U`
  that needs conversion or densification (non-`Matrix{S}`) is staged through a lazily
  allocated, reused host matrix `hUbuf` instead of a fresh `Matrix` per call (`hUbuf` is never
  allocated for a same-eltype host `Matrix{S}`; reset by `copy_basis`/`deepcopy` and by
  `KrylovKitCUDAExt.release_scratch!`).
- `ArnoldiIterator` `expand!` appends the normalized residual via `pushscaled!!` (matching
  `LanczosIterator`/`GKLIterator`); `GMRES` restart/deflation use `pushscaled!!` instead of
  `push!(V, scale!!(…))`. No internal caller retains `residual(fact)` across `expand!`;
  external callers must not retain it (now scaled in place and aliased to `V[k]` on
  `OrthonormalBasis`).
- `GKLIterator` docstring: `maxdim ≥ 1 + number of expand! steps`.

### Eager-release hooks (`KrylovKit.release!` and `KrylovKit.release_basis!`)

To reclaim dead Krylov workspace memory eagerly on GPU (without waiting for host-driven
Julia GC), `KrylovKit` defines two public, unexported hooks (matching `Basis`,
`OrthonormalBasis`, `StridedBasis`, `allocate_basis`, `flatstorage`, etc.):

- **`KrylovKit.release!(x) -> nothing`**: defaults to a zero-cost no-op. Called **only** on
  KrylovKit-allocated (or fresh `apply`/`scale`/`add`/`zerovector` output) vectors that are
  provably dead (e.g., dropped on `truncate!`/`pop!`/`_dropfirst!`/`basistransform!`
  replacement in `OrthonormalBasis`, overwritten temporaries in `GMRES`/`CG`/`BiCGStab`/
  `expintegrator`, and replaced residual vectors in `Arnoldi`/`Lanczos`/`GKL`).
  - **Never** called on user inputs (`x₀`, `b`, `u`, `v₀`, `w₀`), returned solutions, vectors
    captured in `ConvergenceInfo`, or live basis slots.
  - `KrylovKit.release!(v::InnerProductVec)` forwards to `release!(v.vec)`.
  - Overloads (e.g. in `TensorKitKrylovKitExt`) **must** guard against shared/offset views
    (such as `StridedBasis` column views or aliased slices).
- **`KrylovKit.release_basis!(b::Basis) -> nothing`**: defaults to a no-op on generic
  `Basis`, allowing custom basis types (e.g. `HostStagedBasis`, `MmapBasis`) to overload
  `KrylovKit.release_basis!(b::MyBasis)` to free pinned host buffers, mmap handles, or
  device staging rings immediately on solver return inside `try ... finally`.
  - `release_basis!(b::OrthonormalBasis)`: calls `release!` on each element and empties
    `b.basis`.
  - `release_basis!(b::StridedBasis)`: calls `release!` on `b.data` and lazy scratch
    buffers (`wbuf`, `buf`, `dhbuf`, `dUbuf`), clears all references (`hUbuf` included) and
    `colvecs`, and resets `b.k = 0`. Never releases `b.proto` or `b.weights`.
- **`KrylovKit.copies_on_push(::Type{<:Basis}) -> Bool`**: defaults to `false`
  (conservative: KrylovKit assumes the basis may alias pushed vectors and will not eagerly
  release them while the basis might still hold a reference). Copy-in bases such as
  `StridedBasis` overload `KrylovKit.copies_on_push(::Type{<:MyBasis}) = true` so dead
  temporaries can be released immediately after `push!` / `pushscaled!!`. Custom
  out-of-core or host-staged bases (e.g. `HostStagedBasis`, `MmapBasis`) should opt in.
- **Single-column Givens scratch on device `StridedBasis`**: `rmul!(b::StridedBasis, G::Givens)`
  reuses the length-`n` `wbuf` scratch vector instead of allocating the full `(n, maxdim)`
  `buf` matrix during `GMRES` restarts.
