"""
    mutable struct ArnoldiFactorization{T,S,VB<:Basis{T}} <: KrylovFactorization{T,S}

Structure to store an Arnoldi factorization of a linear map `A` of the form

```julia
A * V = V * B + r * b'
```

For a given Arnoldi factorization `fact` of length `k = length(fact)`, the basis `V` is
obtained via [`basis(fact)`](@ref basis) and is an instance of [`Basis{T}`](@ref Basis)
(by default [`OrthonormalBasis{T}`](@ref OrthonormalBasis)), with also `length(V) == k` and
where `T` denotes the type of vector like objects
used in the problem. The Rayleigh quotient `B` is obtained as
[`rayleighquotient(fact)`](@ref) and is of type [`B::PackedHessenberg{S<:Number}`](@ref
PackedHessenberg) with `size(B) == (k,k)`. The residual `r` is obtained as
[`residual(fact)`](@ref) and is of type `T`. One can also query [`normres(fact)`](@ref) to
obtain `norm(r)`, the norm of the residual. The vector `b` has no dedicated name but can be
obtained via [`rayleighextension(fact)`](@ref). It takes the default value ``e_k``, i.e. the
unit vector of all zeros and a one in the last entry, which is represented using
[`SimpleBasisVector`](@ref).

An Arnoldi factorization `fact` can be destructured as `V, B, r, nr, b = fact` with
`nr = norm(r)`.

`ArnoldiFactorization` is mutable because it can [`expand!`](@ref) or [`shrink!`](@ref).
See also [`ArnoldiIterator`](@ref) for an iterator that constructs a progressively expanding
Arnoldi factorizations of a given linear map and a starting vector. See
[`LanczosFactorization`](@ref) and [`LanczosIterator`](@ref) for a Krylov factorization that
is optimized for real symmetric or complex hermitian linear maps.
"""
mutable struct ArnoldiFactorization{T, S, VB <: Basis{T}} <: KrylovFactorization{T, S}
    k::Int # current Krylov dimension
    V::VB # basis of length k
    H::Vector{S} # stores the Hessenberg matrix in packed form
    r::T # residual
end

copy_factorization(state::ArnoldiFactorization) = ArnoldiFactorization(
    state.k, copy_basis(state.V), copy(state.H), deepcopy(state.r)
)

Base.length(F::ArnoldiFactorization) = F.k
Base.sizehint!(F::ArnoldiFactorization, n) = begin
    sizehint!(F.V, n)
    sizehint!(F.H, (n * n + 3 * n) >> 1)
    return F
end
Base.eltype(F::ArnoldiFactorization) = eltype(typeof(F))
Base.eltype(::Type{<:ArnoldiFactorization{<:Any, S}}) where {S} = S

basis(F::ArnoldiFactorization) = F.V
rayleighquotient(F::ArnoldiFactorization) = PackedHessenberg(F.H, F.k)
residual(F::ArnoldiFactorization) = F.r
@inbounds normres(F::ArnoldiFactorization) = abs(F.H[end])
rayleighextension(F::ArnoldiFactorization) = SimpleBasisVector(F.k, F.k)

# Arnoldi iteration for constructing the orthonormal basis of a Krylov subspace.
"""
    struct ArnoldiIterator{F,T,O<:Orthogonalizer,B<:AbstractBasisSpec} <: KrylovIterator{F,T}
    ArnoldiIterator(f, v₀, [orth::Orthogonalizer = KrylovDefaults.orth]; basis::AbstractBasisSpec = KrylovDefaults.basis, maxdim::Int = KrylovDefaults.krylovdim[])

Iterator that takes a general linear map `f::F` and an initial vector `v₀::T` and generates
an expanding `ArnoldiFactorization` thereof. In particular, `ArnoldiIterator` iterates over
progressively expanding Arnoldi factorizations using the
[Arnoldi iteration](https://en.wikipedia.org/wiki/Arnoldi_iteration).

The argument `f` can be a matrix, or a function accepting a single argument `v`, so that
`f(v)` implements the action of the linear map on the vector `v`.

The optional argument `orth` specifies which [`Orthogonalizer`](@ref) to be used. The
default value in [`KrylovDefaults`](@ref) is to use [`ModifiedGramSchmidtIR`](@ref), which
possibly uses reorthogonalization steps.

When iterating over an instance of `ArnoldiIterator`, the values being generated are
instances of [`ArnoldiFactorization`](@ref), which can be immediately destructured into a
[`basis`](@ref), [`rayleighquotient`](@ref), [`residual`](@ref), [`normres`](@ref) and
[`rayleighextension`](@ref), for example as

```julia
for (V, B, r, nr, b) in ArnoldiIterator(f, v₀)
    # do something
    nr < tol && break # a typical stopping criterion
end
```

Since the iterator does not know the dimension of the underlying vector space of
objects of type `T`, it keeps expanding the Krylov subspace until the residual norm `nr`
falls below machine precision `eps(typeof(nr))`.

The internal state of `ArnoldiIterator` is the same as the return value, i.e. the
corresponding `ArnoldiFactorization`. However, as Julia's Base iteration interface (using
`Base.iterate`) requires that the state is not mutated, a `deepcopy` is produced upon every
next iteration step.

Instead, you can also mutate the `ArnoldiFactorization` in place, using the following
interface, e.g. for the same example above

```julia
iterator = ArnoldiIterator(f, v₀)
factorization = initialize(iterator)
while normres(factorization) > tol
    expand!(iterator, factorization)
    V, B, r, nr, b = factorization
    # do something
end
```

Here, [`initialize(::KrylovIterator)`](@ref) produces the first Krylov factorization of
length 1, and `expand!(::KrylovIterator, ::KrylovFactorization)`(@ref) expands the
factorization in place. See also [`initialize!(::KrylovIterator,
::KrylovFactorization)`](@ref) to initialize in an already existing factorization (most
information will be discarded) and [`shrink!(::KrylovFactorization, k)`](@ref) to shrink an
existing factorization down to length `k`.

When using a preallocated basis such as [`StridedBasisSpec`](@ref), `maxdim` sets the fixed
basis capacity and must be at least the number of [`expand!`](@ref) steps plus `1` (the
maximum Krylov dimension reached).
"""
struct ArnoldiIterator{F, T, O <: Orthogonalizer, B <: AbstractBasisSpec} <: KrylovIterator{F, T}
    operator::F
    x₀::T
    orth::O
    basis::B
    maxdim::Int
end
function ArnoldiIterator{F, T, O}(
        operator, x₀, orth
    ) where {F, T, O <: Orthogonalizer}
    # Converts like the implicit default constructor at fdc8803.
    basis = KrylovDefaults.basis
    return ArnoldiIterator{F, T, O, typeof(basis)}(
        convert(F, operator), convert(T, x₀), convert(O, orth),
        basis, KrylovDefaults.krylovdim[]
    )
end
function ArnoldiIterator(
        A, x₀, orth = KrylovDefaults.orth;
        basis::AbstractBasisSpec = KrylovDefaults.basis,
        maxdim::Int = KrylovDefaults.krylovdim[]
    )
    return ArnoldiIterator(A, x₀, orth, basis, maxdim)
end

Base.IteratorSize(::Type{<:ArnoldiIterator}) = Base.SizeUnknown()
Base.IteratorEltype(::Type{<:ArnoldiIterator}) = Base.EltypeUnknown()

function Base.iterate(iter::ArnoldiIterator)
    state = initialize(iter)
    return state, state
end
function Base.iterate(iter::ArnoldiIterator, state)
    nr = normres(state)
    if nr < eps(typeof(nr))
        return nothing
    else
        state = expand!(iter, copy_factorization(state))
        return state, state
    end
end

# Unique scalar type of `X`, or `nothing` when undefined (e.g. heterogeneous tuples such as
# `Tuple{Vector{ComplexF64}, Vector{Float64}}`, where `scalartype` throws).
function _unique_scalartype(::Type{X}) where {X}
    S = try
        scalartype(X)
    catch
        nothing
    end
    return S isa Type && isconcretetype(S) ? S : nothing
end
_unique_scalartype(::Type{X}) where {X <: AbstractArray{<:Number}} = isconcretetype(eltype(X)) ? eltype(X) : nothing
function _unique_scalartype(::Type{X}) where {X <: Tuple}
    Ss = map(_unique_scalartype, fieldtypes(X))
    (isempty(Ss) || any(isnothing, Ss) || !allequal(Ss)) && return nothing
    return first(Ss)
end
_unique_scalartype(::Type{<:NamedTuple{<:Any, T}}) where {T} = _unique_scalartype(T)

# `true` iff `scale(x₀, 1 / β₀)` already has the Krylov vector type produced by
# `add!!(scale(Ax₀, zero(α)), x₀, 1 / β₀)` with `α::T`, so `initialize` may skip the dummy zero.
function _initialize_scale_fastpath(x₀, Ax₀, ::Type{T}) where {T}
    typeof(x₀) == typeof(Ax₀) || return false
    S = _unique_scalartype(typeof(x₀))
    return S !== nothing && S == promote_type(S, T)
end

function initialize(iter::ArnoldiIterator; verbosity::Int = KrylovDefaults.verbosity[])
    # initialize without using eltype
    x₀ = iter.x₀
    β₀ = norm(x₀)
    iszero(β₀) && throw(ArgumentError("initial vector should not have norm zero"))
    Ax₀ = apply(iter.operator, x₀)
    α = inner(x₀, Ax₀) / (β₀ * β₀)
    T = typeof(α) # scalar type of the Rayleigh quotient
    # this line determines the vector type that we will henceforth use
    # vector scalar type can be different from `T`, e.g. for real inner products
    if _initialize_scale_fastpath(x₀, Ax₀, T)
        v = scale(x₀, 1 / β₀)
    else
        v = add!!(scale(Ax₀, zero(α)), x₀, 1 / β₀)
    end
    if typeof(Ax₀) != typeof(v)
        r = add!!(zerovector(v), Ax₀, 1 / β₀)
        _release_if_unaliased!(Ax₀, (x₀, v, r))
    else
        r = scale!!(Ax₀, 1 / β₀)
        _release_if_unaliased!(Ax₀, (x₀, v, r))
    end
    βold = norm(r)
    r = add!!(r, v, -α)
    β = norm(r)
    # possibly reorthogonalize
    if iter.orth isa Union{ClassicalGramSchmidt2, ModifiedGramSchmidt2}
        dα = inner(v, r)
        α += dα
        r = add!!(r, v, -dα)
        β = norm(r)
    elseif iter.orth isa Union{ClassicalGramSchmidtIR, ModifiedGramSchmidtIR}
        while eps(one(β)) < β < iter.orth.η * βold
            βold = β
            dα = inner(v, r)
            α += dα
            r = add!!(r, v, -dα)
            β = norm(r)
        end
    end
    V = allocate_basis(iter.basis, v, iter.maxdim)
    push!(V, v)
    copies_on_push(typeof(V)) && !_retains_proto(typeof(V)) && _release_if_unaliased!(v, (x₀, r))
    H = T[α, β]
    if verbosity > EACHITERATION_LEVEL
        @info "Arnoldi initiation at dimension 1: subspace normres = $(normres2string(β))"
    end
    return state = ArnoldiFactorization(1, V, H, r)
end
function initialize!(
        iter::ArnoldiIterator, state::ArnoldiFactorization;
        verbosity::Int = KrylovDefaults.verbosity[],
        pool = nothing, pool_cap::Int = typemax(Int)
    )
    x₀ = iter.x₀
    V = state.V
    old_r = state.r
    r_aliased = _basis_contains_ref(V, old_r)
    _truncate!(V, 1, pool, pool_cap)
    r_aliased && !_basis_contains_ref(V, old_r) && (state.r = V[1]) # never leave `state.r` dangling
    H = empty!(state.H)

    setscaled!(V, 1, x₀, 1 / norm(x₀))
    r_aliased && !_basis_contains_ref(V, state.r) && (state.r = V[1])
    v₁ = V[1]
    old_r_eligible = !r_aliased && old_r !== x₀ && !_basis_contains_ref(V, old_r)
    old_r_recycled = false
    if old_r_eligible && pool isa Vector && length(pool) < pool_cap &&
            _supports_inplace_apply(iter.operator, v₁) && old_r isa eltype(pool) &&
            !_vec_contains_ref(pool, old_r)
        push!(pool, old_r)
        old_r_recycled = true
    end
    r, α, β = try
        w = _apply_with_pool(iter.operator, v₁, pool)
        r_, α_ = orthogonalize!!(w, v₁, iter.orth)
        r_, α_, norm(r_)
    catch
        if old_r_recycled
            idx = findfirst(x -> x === old_r, pool)
            idx !== nothing && deleteat!(pool, idx)
        end
        rethrow()
    end
    state.k = 1
    push!(H, α, β)
    state.r = r
    if !old_r_recycled && old_r_eligible && old_r !== r
        _pool_release!(pool, old_r, pool_cap)
    end
    if verbosity > EACHITERATION_LEVEL
        @info "Arnoldi initiation at dimension 1: subspace normres = $(normres2string(β))"
    end
    return state
end
function expand!(
        iter::ArnoldiIterator, state::ArnoldiFactorization;
        verbosity::Int = KrylovDefaults.verbosity[],
        pool = nothing, pool_cap::Int = typemax(Int)
    )
    state.k += 1
    k = state.k
    V = state.V
    H = state.H
    r = state.r
    β = normres(state)
    pushscaled!!(V, r, 1 / β)
    r_eligible = r !== iter.x₀ && !_basis_contains_ref(V, r)
    r_recycled = false
    if r_eligible && pool isa Vector && length(pool) < pool_cap &&
            _supports_inplace_apply(iter.operator, last(V)) && r isa eltype(pool) &&
            !_vec_contains_ref(pool, r)
        push!(pool, r)
        r_recycled = true
    end
    m = length(H)
    resize!(H, m + k + 1)
    r_new, β = try
        arnoldirecurrence!!(iter.operator, V, view(H, (m + 1):(m + k)), iter.orth, pool)
    catch
        if r_recycled
            idx = findfirst(x -> x === r, pool)
            idx !== nothing && deleteat!(pool, idx)
        end
        rethrow()
    end
    H[m + k + 1] = β
    state.r = r_new
    if !r_recycled && r_eligible && r !== r_new
        _pool_release!(pool, r, pool_cap)
    end
    if verbosity > EACHITERATION_LEVEL
        @info "Arnoldi expansion to dimension $k: subspace normres = $(normres2string(β))"
    end
    return state
end
function shrink!(
        state::ArnoldiFactorization, k;
        verbosity::Int = KrylovDefaults.verbosity[],
        pool = nothing, pool_cap::Int = typemax(Int)
    )
    length(state) <= k && return state
    V = state.V
    H = state.H
    old_r = state.r
    r_aliased = _basis_contains_ref(V, old_r)
    _truncate!(V, k + 1, pool, pool_cap)
    r = pop!(V)
    resize!(H, (k * k + 3 * k) >> 1)
    state.k = k
    β = normres(state)
    if verbosity > EACHITERATION_LEVEL
        @info "Arnoldi reduction to dimension $k: subspace normres = $(normres2string(β))"
    end
    r_new = scale!!(r, β)
    state.r = r_new
    r !== r_new && _pool_release!(pool, r, pool_cap)
    if !r_aliased && old_r !== r && old_r !== r_new && !_basis_contains_ref(V, old_r)
        _pool_release!(pool, old_r, pool_cap)
    end
    return state
end

# Arnoldi recurrence: simply use provided orthonormalization routines
function arnoldirecurrence!!(
        operator, V::Basis, h::AbstractVector, orth::Orthogonalizer, pool = nothing
    )
    w = _apply_with_pool(operator, last(V), pool)
    r, h = orthogonalize!!(w, V, h, orth)
    return r, norm(r)
end
