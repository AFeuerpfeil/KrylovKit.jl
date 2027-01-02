"""
    x₀ = Block{S}(vec)
    x₀ = Block(vec)

Structure for storing vectors in a block format. The type parameter `T` represents the type of vector elements,
while `S` represents the type of inner products between vectors. To create an instance of the `Block` type,
one can specify `S` explicitly and use `Block{S}(vec)`, or use `Block(vec)` directly, in which case an
inner product is performed to infer `S`.
"""
struct Block{T}
    vec::Vector{T}
    function Block{T}(vec::Vector{T}) where {T}
        length(vec) > 0 || throw(ArgumentError("blocklength must be >(0)"))
        return new{T}(vec)
    end
end
Block(vec::Vector{T}) where {T} = Block{T}(vec)

Base.length(b::Block) = length(b.vec)

Base.@propagate_inbounds Base.getindex(b::Block, i::Int) = b.vec[i]
Base.@propagate_inbounds function Base.getindex(b::Block, idxs::AbstractVector{<:Integer})
    return Block(b.vec[idxs])
end

Base.@propagate_inbounds function Base.setindex!(b::Block, v, i::Int)
    b.vec[i] = v
    return b
end
Base.@propagate_inbounds function Base.setindex!(
        b₁::Block, b₂::Block, idxs::AbstractVector{Int}
    )
    b₁.vec[idxs] = b₂.vec
    return b₁
end

LinearAlgebra.norm(b::Block) = norm(b.vec)

apply(f, block::Block) = Block(map(Base.Fix1(apply, f), block.vec))

apply_scalartype(f, x₀::Block, as::Number...) = apply_scalartype(f, first(x₀), as...)

function block_inner(B₁::Block{T}, B₂::Block{T}) where {T}
    m₁₁ = inner(B₁[1], B₂[1])
    M = Matrix{typeof(m₁₁)}(undef, length(B₁), length(B₂))
    @inbounds M[1, 1] = m₁₁
    @inbounds for j in axes(M, 2), i in axes(M, 1)
        i == j == 1 && continue
        M[i, j] = inner(B₁[i], B₂[j])
    end
    return M
end

function Base.push!(V::Basis{T}, b::Block{T}) where {T}
    for i in 1:length(b)
        push!(V, b[i])
    end
    return V
end

Base.copy(b::Block{T}) where {T} = Block{T}(scale.(b.vec, One()))

Base.iterate(b::Block) = iterate(b.vec)
Base.iterate(b::Block, state) = iterate(b.vec, state)

"""
    mutable struct BlockLanczosFactorization{T,S<:Number,SR<:Real,VB<:Basis{T}} <: KrylovFactorization{T,S}

Structure to store a BlockLanczos factorization of a real symmetric or complex hermitian linear
map `A` of the form

```julia
A * V = V * H + R * B'
```

For a given BlockLanczos factorization `fact`, length `k = length(fact)` and basis `V = basis(fact)` are
like [`LanczosFactorization`](@ref). The hermitian block tridiagonal matrix `H` is preallocated
in `BlockLanczosFactorization` and can reach a maximal size of `(krylovdim + bs₀, krylovdim + bs₀)`, where `bs₀` is the size of the initial block
and `krylovdim` is the maximum dimension of the Krylov subspace. A list of residual vectors is contained in `R` is of type `Vector{T}`.
One can also query [`normres(fact)`](@ref) to obtain `norm(R)`, which computes a total norm of all residual vectors combined. The matrix
`B` takes the default value ``[0; I]``, i.e. the matrix of size `(k,bs)` containing a unit matrix in the last
`bs` rows and all zeros in the other rows. `bs` is the size of the last block.

`BlockLanczosFactorization` is mutable because it can [`expand!`](@ref). But it does not support `shrink!`
because it is implemented in its `eigsolve`.
See also [`BlockLanczosIterator`](@ref) for an iterator that constructs a progressively expanding
BlockLanczos factorizations of a given linear map and a starting block.
"""
mutable struct BlockLanczosFactorization{T, S <: Number, SR <: Real, VB <: Basis{T}} <: KrylovFactorization{T, S}
    k::Int
    V::VB                       # BlockLanczos Basis
    H::Matrix{S}                # block tridiagonal matrix, and S is the matrix element type
    R::Block{T}                 # residual block
    R_size::Int                 # size of the residual block
    norm_R::SR                  # norm of the residual block
end
Base.length(fact::BlockLanczosFactorization) = fact.k
normres(fact::BlockLanczosFactorization) = fact.norm_R
basis(fact::BlockLanczosFactorization) = fact.V
residual(fact::BlockLanczosFactorization) = fact.R[1:(fact.R_size)]

"""
    struct BlockLanczosIterator{F,T,O<:Orthogonalizer,S<:Real,B<:AbstractBasisSpec} <: KrylovIterator{F,T}
    BlockLanczosIterator(f, x₀, maxdim, [orth::Orthogonalizer = KrylovDefaults.orth, qr_tol::Real = KrylovDefaults.tol[]]; basis::AbstractBasisSpec = KrylovDefaults.basis)

Iterator that takes a linear map `f::F` (supposed to be real symmetric or complex hermitian)
and an initial block `x₀::Block{T}` and generates an expanding `BlockLanczosFactorization` thereof. In
particular, `BlockLanczosIterator` uses the
BlockLanczos iteration(see: *Golub, G. H., & Van Loan, C. F. (2013). Matrix Computations* (4th ed., pp. 566–569))
scheme to build a successively expanding BlockLanczos factorization. While `f` cannot be tested to be symmetric or
hermitian directly when the linear map is encoded as a general callable object or function, with `block_inner(X, f.(X))`,
it is tested whether `norm(M-M')` is sufficiently small to be neglected.

The argument `f` can be a matrix, or a function accepting a single argument `v`, so that
`f(v)` implements the action of the linear map on the vector `v`.

The optional argument `orth` specifies which [`Orthogonalizer`](@ref) to be used. The
default value in [`KrylovDefaults`](@ref) is to use [`ModifiedGramSchmidt2`](@ref), which
uses reorthogonalization steps in every iteration.
Now our orthogonalizer is only ModifiedGramSchmidt2. So we don't need to provide "keepvecs" because we have to reverse all krylove vectors.
Dimension of Krylov subspace in BlockLanczosIterator is usually much bigger than lanczos and its Default value is 100.
`qr_tol` is the tolerance used in [`block_qr!`](@ref) to resolve the rank of a block of vectors.
The optional keyword argument `basis` specifies the [`AbstractBasisSpec`](@ref) used to
allocate the Krylov basis container.

When iterating over an instance of `BlockLanczosIterator`, the values being generated are
instances of [`BlockLanczosFactorization`](@ref). 

The internal state of `BlockLanczosIterator` is the same as the return value, i.e. the
corresponding `BlockLanczosFactorization`.

Here, [`initialize(::KrylovIterator)`](@ref) produces the first Krylov factorization,
and [`expand!(iter::KrylovIterator, fact::KrylovFactorization)`](@ref) expands the
factorization in place.

When using a preallocated basis such as [`StridedBasisSpec`](@ref), `maxdim` sets the fixed
basis capacity and must be at least the total number of basis vectors accumulated across
[`initialize`](@ref) and [`expand!`](@ref) steps.
"""
struct BlockLanczosIterator{F, T, O <: Orthogonalizer, S <: Real, B <: AbstractBasisSpec} <: KrylovIterator{F, T}
    operator::F
    x₀::Block{T}
    maxdim::Int
    orth::O
    qr_tol::S
    basis::B
    function BlockLanczosIterator{F, T, O, S, B}(
            operator::F, x₀::Block{T}, maxdim::Int, orth::O, qr_tol::S, basis::B
        ) where {F, T, O <: Orthogonalizer, S <: Real, B <: AbstractBasisSpec}
        return new{F, T, O, S, B}(operator, x₀, maxdim, orth, qr_tol, basis)
    end
end
function BlockLanczosIterator{F, T, O, S}(
        operator::F, x₀::Block{T}, maxdim::Int, orth::O, qr_tol::S
    ) where {F, T, O <: Orthogonalizer, S <: Real}
    basis = KrylovDefaults.basis
    return BlockLanczosIterator{F, T, O, S, typeof(basis)}(
        operator, x₀, maxdim, orth, qr_tol, basis
    )
end
function BlockLanczosIterator(
        operator::F, x₀::Block{T}, maxdim::Int, orth::O, qr_tol::S, basis::B
    ) where {F, T, O <: Orthogonalizer, S <: Real, B <: AbstractBasisSpec}
    return BlockLanczosIterator{F, T, O, S, B}(operator, x₀, maxdim, orth, qr_tol, basis)
end
function BlockLanczosIterator(
        operator::F, x₀::Block{T}, maxdim::Int,
        orth::O = KrylovDefaults.orth, qr_tol::Real = KrylovDefaults.tol[];
        basis::AbstractBasisSpec = KrylovDefaults.basis
    ) where {
        F, T,
        O <: Orthogonalizer,
    }
    norm(x₀) < qr_tol && @error "initial vector should not have norm zero"
    orth != ModifiedGramSchmidt2() &&
        @error "BlockLanczosIterator only supports ModifiedGramSchmidt2 orthogonalizer"
    return BlockLanczosIterator{F, T, O, typeof(qr_tol), typeof(basis)}(
        operator, x₀, maxdim, orth, qr_tol, basis
    )
end

function initialize(
        iter::BlockLanczosIterator;
        verbosity::Int = KrylovDefaults.verbosity[]
    )
    X₀ = iter.x₀
    maxdim = iter.maxdim
    A = iter.operator

    # Some overhead to determine the proper types for the rest of the computation
    β₀ = norm(X₀)
    iszero(β₀) && throw(ArgumentError("initial vector should not have norm zero"))
    x₀ = X₀[1]
    Ax₀ = apply(A, x₀) # one extra application of the operator: can be avoided but is it worth it?
    α = inner(x₀, Ax₀) / β₀ # this value has no meaning, we only care about its type
    X₁_all = Block(map(Base.Fix2(scale, one(α)), X₀.vec))
    _vec_contains_ref(X₀.vec, Ax₀) || _vec_contains_ref(X₁_all.vec, Ax₀) || release!(Ax₀)

    # Orthogonalization of the initial block
    _, good_idx, _ = block_qr!(X₁_all, iter.qr_tol)
    X₁ = X₁_all[good_idx]
    for i in eachindex(X₁_all.vec)
        xi = X₁_all.vec[i]
        if !_vec_contains_ref(X₁.vec, xi) && !_vec_contains_ref(X₀.vec, xi) &&
                !_vec_contains_ref_range(X₁_all.vec, i - 1, xi)
            release!(xi)
        end
    end
    V = allocate_basis(iter.basis, first(X₁), maxdim)
    push!(V, X₁)
    bs = length(X₁) # block size of the first block

    AX₁ = apply(A, X₁)
    M₁ = block_inner(X₁, AX₁)
    BTD = zeros(eltype(M₁), maxdim, maxdim)
    BTD[1:bs, 1:bs] = view(M₁, 1:bs, 1:bs)
    verbosity >= WARN_LEVEL && warn_nonhermitian(M₁)

    # Get the first residual
    for j in 1:length(X₁)
        for i in 1:length(X₁)
            AX₁[j] = add!!(AX₁[j], X₁[i], -M₁[i, j])
        end
    end
    if copies_on_push(typeof(V))
        # Skip index 1 when `V` retains `first(X₁)` as `V.proto` (e.g. `StridedBasis`).
        start_i = _retains_proto(typeof(V)) ? 2 : 1
        for i in start_i:length(X₁.vec)
            xi = X₁.vec[i]
            if !_vec_contains_ref(X₀.vec, xi) && !_vec_contains_ref(AX₁.vec, xi) &&
                    !_vec_contains_ref_range(X₁.vec, i - 1, xi)
                release!(xi)
            end
        end
    end
    norm_R = norm(AX₁)
    if verbosity > EACHITERATION_LEVEL
        @info "BlockLanczos initiation at dimension $bs: subspace normres = $(normres2string(norm_R))"
    end
    return BlockLanczosFactorization(bs, V, BTD, AX₁, bs, norm_R)
end

function expand!(
        iter::BlockLanczosIterator, state::BlockLanczosFactorization;
        verbosity::Int = KrylovDefaults.verbosity[]
    )
    k = state.k
    R = state.R[1:(state.R_size)]
    bs = length(R)
    V = state.V
    Rcopy = copy(R)

    # Calculate the new basis and B
    B, good_idx, is_drift = try
        B_local, good_idx_local, is_drift_local = block_qr!(R, iter.qr_tol)
        if is_drift_local # Prevent column subspace of R from drifting caused by an excessively small β in block_qr!
            block_reorthogonalize!(R, V)
            _, good_idx_local, is_drift_local = block_qr!(R, iter.qr_tol)
            B_local = block_inner(R[good_idx_local], Rcopy) # Make sure R = XB
        end
        (B_local, good_idx_local, is_drift_local)
    finally
        for i in eachindex(Rcopy.vec)
            rc = Rcopy.vec[i]
            if !_vec_contains_ref(R.vec, rc) && !_basis_contains_ref(V, rc) &&
                    !_vec_contains_ref(iter.x₀.vec, rc) && !_vec_contains_ref_range(Rcopy.vec, i - 1, rc) &&
                    !_vec_contains_ref_range(state.R.vec, bs, rc)
                release!(rc)
            end
        end
    end

    bs_next = length(good_idx)
    push!(V, R[good_idx])
    state.H[(k + 1):(k + bs_next), (k - bs + 1):k] = view(B, 1:bs_next, 1:bs)
    state.H[(k - bs + 1):k, (k + 1):(k + bs_next)] = view(B, 1:bs_next, 1:bs)'

    # Calculate the new residual and orthogonalize the new basis
    Rnext, Mnext = block_lanczosrecurrence(iter.operator, V, B, iter.orth)
    verbosity >= WARN_LEVEL && warn_nonhermitian(Mnext)

    state.H[(k + 1):(k + bs_next), (k + 1):(k + bs_next)] = view(
        Mnext, 1:bs_next,
        1:bs_next
    )
    state.R.vec[1:bs_next] = Rnext.vec
    resize!(state.R.vec, bs_next)
    state.norm_R = norm(Rnext)
    state.k += bs_next
    state.R_size = bs_next
    for i in eachindex(R.vec)
        ri = R.vec[i]
        if !_basis_contains_ref(V, ri) && !_vec_contains_ref(Rnext.vec, ri) &&
                !_vec_contains_ref(iter.x₀.vec, ri) && !_vec_contains_ref_range(R.vec, i - 1, ri)
            release!(ri)
        end
    end

    if verbosity > EACHITERATION_LEVEL
        @info "BlockLanczos expansion to dimension $(state.k): subspace normres = $(normres2string(state.norm_R))"
    end
    return state
end

function block_lanczosrecurrence(
        operator, V::Basis, B::AbstractMatrix, orth::ModifiedGramSchmidt2
    )
    # Apply the operator and calculate the M. Get Xnext and Mnext.
    bs, bs_prev = size(B)
    k = length(V)
    X = Block([V[i] for i in (k - bs + 1):k])
    AX = apply(operator, X)
    M = block_inner(X, AX)
    # Calculate the new residual in AX.
    Xprev = Block([V[i] for i in (k - bs_prev - bs + 1):(k - bs)])
    @inbounds for j in 1:length(X)
        for i in 1:length(X)
            AX[j] = add!!(AX[j], X[i], -M[i, j])
        end
        for i in 1:length(Xprev)
            AX[j] = add!!(AX[j], Xprev[i], -conj(B[j, i]))
        end
    end
    block_reorthogonalize!(AX, V)
    return AX, M
end

"""
    block_reorthogonalize!(R::Block{T}, V::Basis{T}) where {T}

This function orthogonalizes the vectors in `R` with respect to the previously orthonormalized set `V` by using the modified Gram-Schmidt process.
Specifically, it modifies each vector `R[i]` by projecting out its components along the directions spanned by `V`, i.e.,

```
    R[i] = R[i] - sum(j=1:length(V)) <R[i], V[j]> V[j]
```

Here,`⟨·,·⟩` denotes the inner product. The function assumes that `V` is already orthonormal.
"""
function block_reorthogonalize!(R::Block{T}, V::Basis{T}) where {T}
    for i in 1:length(R)
        for q in V
            R[i], _ = orthogonalize!!(R[i], q, ModifiedGramSchmidt())
        end
    end
    return R
end

function warn_nonhermitian(M::AbstractMatrix)
    return if !isapprox(M, M'; atol = eps(real(eltype(M)))^(2 / 5))
        @warn "ignoring the antihermitian part of the block triangular matrix: operator might not be hermitian?" M
    end
end

"""
    block_qr!(block::Block{T,S}, tol::Real) where {T,S}

This function performs a QR factorization of a block of abstract vectors using the modified Gram-Schmidt process
with column pivoting, i.e. the remaining vector with the largest norm is processed first.

```
    [v₁,..,vₚ] -> [u₁,..,uᵣ] * R
```

It takes as input a block of abstract vectors and a tolerance parameter, which is used to determine whether a vector is considered numerically zero.
The operation is performed in-place, transforming the input block into a block of orthonormal vectors.

The function returns a matrix of size `(r, p)`, a vector of indices `goodidx` and a boolean flag `is_drift`. Here, `p` denotes the number of input vectors,
and `r` is the numerical rank of the input block. The matrix represents the upper-triangular factor of the QR decomposition, up to a column permutation,
restricted to the `r` linearly independent components. The vector `goodidx` contains the indices of the non-zero
(i.e., numerically independent) vectors in the orthonormalized block, in pivot order.
If a small value of β (the norm of a vector after first orthogonalization) is detected, the function will carry out an additional
reorthogonalization step to further ensure the input block vectors are orthonormalized.
In such cases, is_drift is set to true to indicate potential numerical instability.
"""
function block_qr!(block::Block, tol::Real)
    n = length(block)
    is_drift = false
    r₁₁ = inner(block[1], block[1])
    R = zeros(typeof(r₁₁), n, n)
    remaining = collect(1:n)
    good_idx = Int[]
    while !isempty(remaining)
        best_pos = 1
        best_norm = norm(block[remaining[1]])
        @inbounds for pos in 2:length(remaining)
            nm = norm(block[remaining[pos]])
            if nm > best_norm
                best_norm = nm
                best_pos = pos
            end
        end
        j = popat!(remaining, best_pos)
        β = best_norm
        if tol < β < 100 * tol # DGKS reorthogonalization
            is_drift = true
            for (s, i) in enumerate(good_idx)
                δ = inner(block[i], block[j])
                R[s, j] += δ
                block[j] = add!!(block[j], block[i], -δ)
            end
            β = norm(block[j])
        end
        if β < tol
            block[j] = zerovector!!(block[j])
            continue
        end
        push!(good_idx, j)
        s = length(good_idx)
        R[s, j] = β
        block[j] = scale!!(block[j], 1 / β)
        for l in remaining # MGS
            R[s, l] = inner(block[j], block[l])
            block[l] = add!!(block[l], block[j], -R[s, l])
        end
    end
    return R[1:length(good_idx), :], good_idx, is_drift
end
