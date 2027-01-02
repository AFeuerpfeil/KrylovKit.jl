# Definition of an orthonormal basis
"""
    OrthonormalBasis{T} <: Basis{T}

A list of vector like objects of type `T` that are mutually orthogonal and normalized to
one, representing an orthonormal basis for some subspace (typically a Krylov subspace). See
also [`Basis`](@ref)

Orthonormality of the vectors contained in an instance `b` of `OrthonormalBasis`
(i.e. `all(inner(b[i],b[j]) == I[i,j] for i=1:length(b), j=1:length(b))`) is not checked when
elements are added; it is up to the algorithm that constructs `b` to guarantee
orthonormality.

One can easily orthogonalize or orthonormalize a given vector `v` with respect to a
`b::OrthonormalBasis` using the functions
[`w, = orthogonalize(v,b,...)`](@ref orthogonalize) or
[`w, = orthonormalize(v,b,...)`](@ref orthonormalize). The resulting vector `w` of the
latter can then be added to `b` using `push!(b, w)`. Note that in place versions
[`orthogonalize!!(v, b, ...)`](@ref orthogonalize) or
[`orthonormalize!!(v, b, ...)`](@ref orthonormalize) are also available.

Finally, a linear combination of the vectors in `b::OrthonormalBasis` can be obtained by
multiplying `b` with a `Vector{<:Number}` using `*` or `mul!` (if the output vector is
already allocated).
"""
struct OrthonormalBasis{T} <: Basis{T}
    basis::Vector{T}
end
OrthonormalBasis{T}() where {T} = OrthonormalBasis{T}(Vector{T}(undef, 0))

# Generic Basis{T} fallbacks
Base.IteratorSize(::Type{<:Basis}) = Base.HasLength()
Base.IteratorEltype(::Type{<:Basis}) = Base.HasEltype()

Base.eltype(::Type{<:Basis{T}}) where {T} = T
Base.eltype(b::Basis) = eltype(typeof(b))

Base.firstindex(::Basis) = 1
Base.lastindex(b::Basis) = length(b)
Base.first(b::Basis) = b[firstindex(b)]
Base.last(b::Basis) = b[lastindex(b)]

Base.iterate(b::Basis, i::Int = 1) = i > length(b) ? nothing : (b[i], i + 1)
Base.sizehint!(b::Basis, ::Int) = b

function Base.:*(b::Basis, x::AbstractVector)
    y = zerovector(first(b), promote_type(scalartype(x), scalartype(first(b))))
    res = unproject!!(y, b, x)
    res !== y && release!(y)
    return res
end

# Optional I/O-avoidance and copy hooks
"""
    truncate!(b::Basis, k::Int) -> b

Shrink basis `b` to its first `k` vectors (`length(b) == k` when `k <= length(b)`).
Default fallback pops elements from the end until `length(b) <= k`.
"""
function truncate!(b::Basis, k::Int)
    while length(b) > k
        release!(pop!(b))
    end
    return b
end

"""
    setscaled!(b::Basis, i::Int, x, α::Number) -> b

Store `α * x` into existing slot `i` of basis `b`, allowing copy-in / out-of-core bases to
avoid a wasted read-before-write. Default fallback writes back `scale!!(b[i], x, α)`.
"""
function setscaled!(b::OrthonormalBasis, i::Int, x, α::Number)
    old = b.basis[i]
    new = scale!!(old, x, α)
    b.basis[i] = new
    old !== new && old !== x && !_vec_contains_ref(b.basis, old) && release!(old)
    return b
end
function setscaled!(b::Basis, i::Int, x, α::Number)
    b[i] = scale!!(b[i], x, α)
    return b
end

"""
    pushscaled!(b::Basis, r, α::Number) -> b

Append `α * r` to basis `b` without mutating `r`. Default fallback calls
`push!(b, scale(r, α))`.
"""
function pushscaled!(b::Basis, r, α::Number)
    push!(b, scale(r, α))
    return b
end

"""
    pushscaled!!(b::Basis, r, α::Number) -> b

Append `α * r` to basis `b`, potentially mutating `r`. Default fallback calls
`push!(b, scale!!(r, α))`.
"""
function pushscaled!!(b::Basis, r, α::Number)
    push!(b, scale!!(r, α))
    return b
end

"""
    _dropfirst!(b::Basis) -> b

Remove the first vector from basis `b` without returning it, allowing preallocated bases
such as `StridedBasis` to shift columns in place without allocating an owned copy.
Default fallback discards the return value of `popfirst!(b)`.
"""
function _dropfirst!(b::Basis)
    release!(popfirst!(b))
    return b
end

"""
    copy_basis(b::Basis) -> Basis

Return an independent copy of basis `b` whose mutations do not affect `b` and vice versa.
Default fallback is `deepcopy(b)`.
"""
copy_basis(b::Basis) = deepcopy(b)

# Thread-safety and kernel-dispatch traits
"""
    is_threadsafe_basis(b::Basis) -> Bool
    is_threadsafe_basis(::Type{<:Basis}) -> Bool

Return `true` if concurrent `getindex` reads `b[i]` from multiple Julia threads are safe
(no shared staging buffer, no non-atomic refcount/LRU mutation). Defaults to `false`.

Guarantees **concurrent `getindex` read-safety ONLY** (not concurrent mutation).
"""
is_threadsafe_basis(b::Basis) = is_threadsafe_basis(typeof(b))
is_threadsafe_basis(::Type{<:Basis}) = false

"""
    _use_multithreaded_array_kernel(b::Basis, y) -> Bool

Two-argument kernel gate checking BOTH the basis `b` and the target vector `y`.
"""
function _use_multithreaded_array_kernel(b::Basis, y)
    return _use_multithreaded_array_kernel(typeof(b), typeof(y))
end
_use_multithreaded_array_kernel(::Type{<:Basis}, ::Type) = false

@inline _contains_id(x, ::Tuple{}) = false
@inline _contains_id(x, t::Tuple) = x === first(t) || _contains_id(x, Base.tail(t))

@inline function _vec_contains_ref(vs::AbstractVector, x)
    @inbounds for vi in vs
        vi === x && return true
    end
    return false
end

@inline function _vec_contains_ref_range(vs::AbstractVector, stop::Int, x)
    @inbounds for i in 1:stop
        vs[i] === x && return true
    end
    return false
end

@inline _basis_contains_ref(b::OrthonormalBasis, x) = _vec_contains_ref(b.basis, x)
@inline _basis_contains_ref(::B, _) where {B <: Basis} = !copies_on_push(B)

# Solve-local vector recycling pool helpers.
# Invariant: every element in `pool::Vector{T}` is KrylovKit-owned, not yet passed to
# `release!`, distinct from all other entries in `pool`, and disjoint from caller inputs,
# returned values, and live basis/residual slots.
@inline function _pool_release!(::Nothing, x, ::Int = typemax(Int))
    release!(x)
    return nothing
end
@inline function _pool_release!(
        pool::Vector{T}, x::T, maxsize::Int = typemax(Int)
    ) where {T}
    if _vec_contains_ref(pool, x)
        return nothing
    elseif length(pool) < maxsize
        push!(pool, x)
    else
        release!(x)
    end
    return nothing
end
@inline function _pool_release!(pool::Vector, x, maxsize::Int = typemax(Int))
    release!(x)
    return nothing
end

@inline _pool_drain!(::Nothing) = nothing
@inline function _pool_drain!(pool::Vector)
    @inbounds for i in eachindex(pool)
        release!(pool[i])
    end
    empty!(pool)
    return nothing
end

@inline function _replace_slot!(
        b::OrthonormalBasis, i::Int, v, pool = nothing, maxsize::Int = typemax(Int)
    )
    old = b.basis[i]
    b.basis[i] = v
    old !== v && _pool_release!(pool, old, maxsize)
    return b
end
@inline function _replace_slot!(
        b::Basis, i::Int, v, pool = nothing, maxsize::Int = typemax(Int)
    )
    b[i] = v
    return b
end

@inline _truncate!(b::Basis, k::Int, ::Any, ::Int) = truncate!(b, k)
@inline _truncate!(b::OrthonormalBasis, k::Int, ::Nothing, ::Int) = truncate!(b, k)
function _truncate!(b::OrthonormalBasis, k::Int, pool::Vector, maxsize::Int)
    len = length(b)
    if len > k
        @inbounds for i in (k + 1):len
            v = b.basis[i]
            if !_vec_contains_ref_range(b.basis, i - 1, v)
                _pool_release!(pool, v, maxsize)
            end
        end
        resize!(b.basis, k)
    end
    return b
end

@inline function _release_if_unaliased!(x, keeps::Tuple)
    _contains_id(x, keeps) || release!(x)
    return nothing
end

# Note: Base.push!(::Basis{T}, ::Block{T}) is defined in factorizations/blocklanczos.jl
# because `Block` is not yet defined at this include position.

# Iterator methods for OrthonormalBasis
Base.length(b::OrthonormalBasis) = length(b.basis)

Base.getindex(b::OrthonormalBasis, i) = getindex(b.basis, i)
Base.setindex!(b::OrthonormalBasis, q, i) = setindex!(b.basis, q, i)
Base.firstindex(b::OrthonormalBasis) = firstindex(b.basis)
Base.lastindex(b::OrthonormalBasis) = lastindex(b.basis)

Base.first(b::OrthonormalBasis) = first(b.basis)
Base.last(b::OrthonormalBasis) = last(b.basis)

Base.popfirst!(b::OrthonormalBasis) = popfirst!(b.basis)
Base.pop!(b::OrthonormalBasis) = pop!(b.basis)
Base.push!(b::OrthonormalBasis{T}, q::T) where {T} = (push!(b.basis, q); return b)
Base.empty!(b::OrthonormalBasis) = (empty!(b.basis); return b)
Base.sizehint!(b::OrthonormalBasis, k::Int) = (sizehint!(b.basis, k); return b)
Base.resize!(b::OrthonormalBasis, k::Int) = (resize!(b.basis, k); return b)

function truncate!(b::OrthonormalBasis, k::Int)
    len = length(b)
    if len > k
        @inbounds for i in (k + 1):len
            release!(b.basis[i])
        end
        resize!(b.basis, k)
    end
    return b
end

@inline function release_basis!(b::OrthonormalBasis)
    @inbounds for i in eachindex(b.basis)
        release!(b.basis[i])
    end
    empty!(b.basis)
    return nothing
end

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

const BLOCKSIZE = 4096

is_threadsafe_basis(::Type{<:OrthonormalBasis}) = true

function _use_multithreaded_array_kernel(
        ::Type{<:OrthonormalBasis{T}}, ::Type{Y}
    ) where {T <: Array{<:Number}, Y <: Array{<:Number}}
    return isbitstype(eltype(T)) && isbitstype(eltype(Y)) && get_num_threads() > 1
end

"""
    project!!(y::AbstractVector, b::Basis, x,
        [α::Number = 1, β::Number = 0, r = Base.OneTo(length(b))])

For a given orthonormal basis `b`, compute the expansion coefficients `y` resulting from
projecting the vector `x` onto the subspace spanned by `b`; more specifically this computes

```
    y[j] = β*y[j] + α * inner(b[r[j]], x)
```

for all ``j ∈ r``.
"""
function project!!(
        y::AbstractVector, b::Basis, x,
        α::Number = true, β::Number = false, r = Base.OneTo(length(b))
    )
    # no specialized routine for IndexLinear x because reduction dimension is large dimension
    length(y) == length(r) || throw(DimensionMismatch())
    if is_threadsafe_basis(b) && get_num_threads() > 1 && length(r) > 1
        @sync for J in splitrange(1:length(r), get_num_threads())
            Threads.@spawn for j in $J
                @inbounds begin
                    if β == 0
                        y[j] = α * inner(b[r[j]], x)
                    else
                        y[j] = β * y[j] + α * inner(b[r[j]], x)
                    end
                end
            end
        end
    else
        for j in 1:length(r)
            @inbounds begin
                if β == 0
                    y[j] = α * inner(b[r[j]], x)
                else
                    y[j] = β * y[j] + α * inner(b[r[j]], x)
                end
            end
        end
    end
    return y
end

"""
    unproject!!(y, b::Basis, x::AbstractVector,
        [α::Number = 1, β::Number = 0, r = Base.OneTo(length(b))])

For a given orthonormal basis `b`, reconstruct the vector-like object `y` that is defined by
expansion coefficients with respect to the basis vectors in `b` in `x`; more specifically
this computes

```
    y = β*y + α * sum(b[r[i]]*x[i] for i = 1:length(r))
```
"""
function unproject!!(
        y, b::Basis, x::AbstractVector,
        α::Number = true, β::Number = false, r = Base.OneTo(length(b))
    )
    if _use_multithreaded_array_kernel(b, y)
        return unproject_linear_multithreaded!(y, b, x, α, β, r)
    end
    # general case: using only vector operations, i.e. axpy! (similar to BLAS level 1)
    length(x) == length(r) || throw(DimensionMismatch())
    if β == 0
        y = scale!!(y, false) # should be hard zero
    elseif β != 1
        y = scale!!(y, β)
    end
    @inbounds for (i, ri) in enumerate(r)
        y = add!!(y, b[ri], α * x[i])
    end
    return y
end
function unproject_linear_multithreaded!(
        y::AbstractArray, b::OrthonormalBasis{<:Array}, x::AbstractVector,
        α::Number = true, β::Number = false, r = Base.OneTo(length(b))
    )
    # multi-threaded implementation, similar to BLAS level 2 matrix vector multiplication
    m = length(y)
    n = length(r)
    length(x) == n || throw(DimensionMismatch())
    for rj in r
        length(b[rj]) == m || throw(DimensionMismatch())
    end
    if n == 0
        return β == 1 ? y : β == 0 ? zerovector!(y) : scale!(y, β)
    end
    let m = m, n = n, y = y, x = x, b = b, blocksize = prevpow(2, max(1, div(BLOCKSIZE, n)))
        blocks = 1:blocksize:m
        if length(blocks) <= 1
            for I in blocks
                unproject_linear_kernel!(y, b, x, I:min(I + blocksize - 1, m), α, β, r)
            end
        else
            @sync for II in splitrange(blocks, get_num_threads())
                Threads.@spawn for I in $II
                    unproject_linear_kernel!(y, b, x, I:min(I + blocksize - 1, m), α, β, r)
                end
            end
        end
    end
    return y
end
function unproject_linear_kernel!(
        y::AbstractArray, b::OrthonormalBasis{<:Array}, x::AbstractVector,
        I, α::Number, β::Number, r
    )
    return @inbounds begin
        if β == 0
            @simd for i in I
                y[i] = zero(y[i])
            end
        elseif β != 1
            @simd for i in I
                y[i] *= β
            end
        end
        for (j, rj) in enumerate(r)
            xj = x[j] * α
            Vj = b[rj]
            @simd for i in I
                y[i] += Vj[i] * xj
            end
        end
    end
end

"""
    rank1update!(b::Basis, y, x::AbstractVector,
        [α::Number = 1, β::Number = 1, r = Base.OneTo(length(b))])

Perform a rank 1 update of a basis `b`, i.e. update the basis vectors as

```
    b[r[i]] = β*b[r[i]] + α * y * conj(x[i])
```

It is the user's responsibility to make sure that the result is still an orthonormal basis.
"""
@fastmath function rank1update!(
        b::Basis, y, x::AbstractVector,
        α::Number = true, β::Number = true, r = Base.OneTo(length(b))
    )
    if _use_multithreaded_array_kernel(b, y)
        return rank1update_linear_multithreaded!(b, y, x, α, β, r)
    end
    # general case: using only vector operations, i.e. axpy! (similar to BLAS level 1)
    length(x) == length(r) || throw(DimensionMismatch())
    @inbounds for (i, ri) in enumerate(r)
        old = b[ri]
        new = if β == 1
            add!!(old, y, α * conj(x[i]))
        elseif β == 0
            scale!!(old, y, α * conj(x[i]))
        else
            add!!(old, y, α * conj(x[i]), β)
        end
        b[ri] = new
        if b isa OrthonormalBasis && new !== old && old !== y && !_vec_contains_ref(b.basis, old)
            release!(old)
        end
    end
    return b
end
@fastmath function rank1update_linear_multithreaded!(
        b::OrthonormalBasis{<:Array}, y::AbstractArray, x::AbstractVector,
        α::Number, β::Number, r
    )
    # multi-threaded implementation, similar to BLAS level 2 matrix vector multiplication
    m = length(y)
    n = length(r)
    length(x) == n || throw(DimensionMismatch())
    for rj in r
        length(b[rj]) == m || throw(DimensionMismatch())
    end
    if n == 0
        return b
    end
    let m = m, n = n, y = y, x = x, b = b, blocksize = prevpow(2, max(1, div(BLOCKSIZE, n)))
        blocks = 1:blocksize:m
        if length(blocks) <= 1
            for I in blocks
                rank1update_linear_kernel!(b, y, x, I, blocksize, m, α, β, r)
            end
        else
            @sync for II in splitrange(blocks, get_num_threads())
                Threads.@spawn for I in $II
                    rank1update_linear_kernel!(b, y, x, I, blocksize, m, α, β, r)
                end
            end
        end
    end
    return b
end
@fastmath function rank1update_linear_kernel!(
        b::OrthonormalBasis{<:Array}, y::AbstractArray, x::AbstractVector,
        I::Int, blocksize::Int, m::Int, α::Number, β::Number, r
    )
    return @inbounds begin
        for (j, rj) in enumerate(r)
            xj = α * conj(x[j])
            Vj = b[rj]
            if β == 0
                @simd for i in I:min(I + blocksize - 1, m)
                    Vj[i] = zero(Vj[i])
                end
            elseif β != 1
                @simd for i in I:min(I + blocksize - 1, m)
                    Vj[i] *= β
                end
            end
            if I + blocksize - 1 <= m
                @simd for i in Base.OneTo(blocksize)
                    Vj[I - 1 + i] += y[I - 1 + i] * xj
                end
            else
                @simd for i in I:m
                    Vj[i] += y[i] * xj
                end
            end
        end
    end
end

"""
    basistransform!(b::Basis, U::AbstractMatrix)

Transform the orthonormal basis `b` by the matrix `U`. For `b` an orthonormal basis,
the matrix `U` should be real orthogonal or complex unitary; it is up to the user to ensure
this condition is satisfied. The new basis vectors are given by

```
    b[j] ← b[i] * U[i,j]
```

and are stored in `b`, so the old basis vectors are thrown away. Note that, by definition,
the subspace spanned by these basis vectors is exactly the same.

Supports rectangular `U` of size `(m, n)` with `m == length(b)` and `n <= m`, and leaves
`length(b) == m` unchanged (slots `n+1:m` may hold stale data until overwritten before
shrinking).
"""
basistransform!(b::Basis, U::AbstractMatrix) = _basistransform_generic!(b, U, nothing, 0)
@inline _basistransform!(b::Basis, U::AbstractMatrix, pool, pool_cap::Int) = basistransform!(b, U)
@inline function _basistransform!(b::OrthonormalBasis, U::AbstractMatrix, pool, pool_cap::Int)
    return _basistransform_generic!(b, U, pool, pool_cap)
end

@inline function _release_deferred!(deferred)
    deferred === nothing && return nothing
    for c in eachindex(deferred)
        dead = deferred[c]
        if dead !== nothing
            while !isempty(dead)
                release!(pop!(dead))
            end
            deferred[c] = nothing
        end
    end
    return nothing
end

function _basistransform_generic!(b::Basis{T}, U::AbstractMatrix, pool, pool_cap::Int) where {T} # U should be unitary or isometric
    m, n = size(U)
    m == length(b) || throw(DimensionMismatch())
    n == 0 && return b
    if _use_multithreaded_array_kernel(typeof(b), T)
        return _basistransform_linear_multithreaded!(b, U, pool, pool_cap)
    end

    use_pool = pool isa Vector && b isa OrthonormalBasis
    copies = !use_pool && copies_on_push(typeof(b))
    b2 = if use_pool
        buf = Vector{T}(undef, n)
        @inbounds for j in 1:n
            buf[j] = isempty(pool) ? zerovector(b[1]) : pop!(pool)
        end
        buf
    else
        [zerovector(b[1]) for j in 1:n]
    end
    let b2 = b2
        next_idx = 1
        orig = b2
        orig_released = true
        threaded_release_j = 1
        deferred_ref = Ref{Union{Nothing, Vector{Union{Nothing, Vector{T}}}}}(nothing)
        try
            if is_threadsafe_basis(b) && get_num_threads() > 1 && n > 1
                orig_ro = copy(b2)
                orig = orig_ro
                orig_released = false
                chunks = splitrange(1:n, get_num_threads())
                deferred = Vector{Union{Nothing, Vector{T}}}(undef, length(chunks))
                fill!(deferred, nothing)
                deferred_ref[] = deferred
                let orig_ro = orig_ro, deferred = deferred
                    @sync for (tidx, J) in enumerate(chunks)
                        Threads.@spawn begin
                            local_dead::Union{Nothing, Vector{T}} = nothing
                            for j in $J
                                v_cur = scale!!(b2[j], b[1], U[1, j])
                                b2[j] = v_cur
                                for i in 2:m
                                    v_prev = v_cur
                                    v_cur = add!!(v_prev, b[i], U[i, j])
                                    b2[j] = v_cur
                                    if v_cur !== v_prev && v_prev !== orig_ro[j]
                                        if local_dead === nothing
                                            local_dead = T[]
                                            deferred[$tidx] = local_dead
                                        end
                                        push!(local_dead, v_prev)
                                    end
                                end
                            end
                        end
                    end
                end
                _release_deferred!(deferred)
                deferred_ref[] = nothing
                for j in 1:n
                    threaded_release_j = j + 1
                    if b2[j] !== orig_ro[j]
                        use_pool ? _pool_release!(pool, orig_ro[j], pool_cap) : release!(orig_ro[j])
                    end
                end
                orig_released = true
            else
                for j in 1:n
                    v = b2[j]
                    v_cur = scale!!(v, b[1], U[1, j])
                    b2[j] = v_cur
                    v_released = v_cur !== v
                    if v_released
                        use_pool ? _pool_release!(pool, v, pool_cap) : release!(v)
                    end
                    for i in 2:m
                        v_prev = v_cur
                        v_cur = add!!(v_prev, b[i], U[i, j])
                        b2[j] = v_cur
                        if v_cur !== v_prev
                            if v_prev !== v
                                release!(v_prev)
                            elseif !v_released
                                v_released = true
                                use_pool ? _pool_release!(pool, v, pool_cap) : release!(v)
                            end
                        end
                    end
                end
            end
            for j in 1:n
                if use_pool
                    next_idx = j + 1
                    _replace_slot!(b, j, b2[j], pool, pool_cap)
                else
                    _replace_slot!(b, j, b2[j])
                    next_idx = j + 1
                    copies && release!(b2[j])
                end
            end
        catch
            _release_deferred!(deferred_ref[])
            if !orig_released
                for j in threaded_release_j:n
                    if b2[j] !== orig[j] && (copies || use_pool || !_basis_contains_ref(b, orig[j]))
                        use_pool ? _pool_release!(pool, orig[j], pool_cap) : release!(orig[j])
                    end
                end
            end
            for j in next_idx:n
                if copies || use_pool || !_basis_contains_ref(b, b2[j])
                    use_pool ? _pool_release!(pool, b2[j], pool_cap) : release!(b2[j])
                end
            end
            rethrow()
        end
    end
    return b
end

function basistransform_linear_multithreaded!(
        b::OrthonormalBasis{<:Array}, U::AbstractMatrix
    )
    return _basistransform_linear_multithreaded!(b, U, nothing, 0)
end

function _basistransform_linear_multithreaded!(
        b::OrthonormalBasis{<:Array}, U::AbstractMatrix, pool, pool_cap::Int
    ) # U should be unitary or isometric
    m, n = size(U)
    m == length(b) || throw(DimensionMismatch())
    K = length(b[1])

    use_pool = pool isa Vector
    blocksize = prevpow(2, max(1, div(BLOCKSIZE, m)))
    b2 = if use_pool
        [isempty(pool) ? similar(b[1]) : pop!(pool) for j in 1:n]
    else
        [similar(b[1]) for j in 1:n]
    end
    let b2 = b2, K = K, m = m, n = n
        blocks = 1:blocksize:K
        if length(blocks) <= 1
            for I in blocks
                _basistransform_linear_kernel!(b2, b, U, I, blocksize, K, m, n)
            end
        else
            @sync for II in splitrange(blocks, get_num_threads())
                Threads.@spawn for I in $II
                    _basistransform_linear_kernel!(b2, b, U, I, blocksize, K, m, n)
                end
            end
        end
        for j in 1:n
            if use_pool
                old = b.basis[j]
                b.basis[j] = b2[j]
                old !== b2[j] && _pool_release!(pool, old, pool_cap)
            else
                b[j] = b2[j]
            end
        end
    end
    return b
end
function _basistransform_linear_kernel!(
        b2, b::OrthonormalBasis{<:Array}, U::AbstractMatrix,
        I::Int, blocksize::Int, K::Int, m::Int, n::Int
    )
    return @inbounds for j in 1:n
        b2j = b2[j]
        @simd for i in I:min(I + blocksize - 1, K)
            b2j[i] = zero(b2j[i])
        end
        for k in 1:m
            bk = b[k]
            Ukj = U[k, j]
            @simd for i in I:min(I + blocksize - 1, K)
                b2j[i] += bk[i] * Ukj
            end
        end
    end
end

# function basistransform2!(b::OrthonormalBasis, U::AbstractMatrix) # U should be unitary or isometric
#     m, n = size(U)
#     m == length(b) || throw(DimensionMismatch())
#
#     # apply basis transform via householder reflections
#     for j = 1:size(U,2)
#         h, ν = householder(U, j:m, j)
#         lmul!(h, view(U, :, j+1:n))
#         rmul!(b, h')
#     end
#     return b
# end

# Orthogonalization of a vector against a given Basis
orthogonalize(v, args...) = orthogonalize!!(scale(v, true), args...)

function orthogonalize!!(v::T, b::Basis{T}, alg::Orthogonalizer) where {T}
    S = promote_type(scalartype(v), scalartype(T))
    c = Vector{S}(undef, length(b))
    return orthogonalize!!(v, b, c, alg)
end

function orthogonalize!!(
        v::T, b::Basis{T}, x::AbstractVector, ::ClassicalGramSchmidt
    ) where {T}
    x = project!!(x, b, v)
    v = unproject!!(v, b, x, -1, 1)
    return (v, x)
end
function reorthogonalize!!(
        v::T, b::Basis{T}, x::AbstractVector, ::ClassicalGramSchmidt
    ) where {T}
    s = similar(x) ## EXTRA ALLOCATION
    s = project!!(s, b, v)
    v = unproject!!(v, b, s, -1, 1)
    x .+= s
    return (v, x)
end
function orthogonalize!!(
        v::T, b::Basis{T}, x::AbstractVector, ::ClassicalGramSchmidt2
    ) where {T}
    (v, x) = orthogonalize!!(v, b, x, ClassicalGramSchmidt())
    return reorthogonalize!!(v, b, x, ClassicalGramSchmidt())
end
function orthogonalize!!(
        v::T, b::Basis{T}, x::AbstractVector, alg::ClassicalGramSchmidtIR
    ) where {T}
    nold = norm(v)
    (v, x) = orthogonalize!!(v, b, x, ClassicalGramSchmidt())
    nnew = norm(v)
    while eps(one(nnew)) < nnew < alg.η * nold
        nold = nnew
        (v, x) = reorthogonalize!!(v, b, x, ClassicalGramSchmidt())
        nnew = norm(v)
    end
    return (v, x)
end

function orthogonalize!!(
        v::T, b::Basis{T}, x::AbstractVector, ::ModifiedGramSchmidt
    ) where {T}
    for (i, q) in enumerate(b)
        s = inner(q, v)
        v = add!!(v, q, -s)
        x[i] = s
    end
    return (v, x)
end
function reorthogonalize!!(
        v::T, b::Basis{T}, x::AbstractVector, ::ModifiedGramSchmidt
    ) where {T}
    for (i, q) in enumerate(b)
        s = inner(q, v)
        v = add!!(v, q, -s)
        x[i] += s
    end
    return (v, x)
end
function orthogonalize!!(
        v::T, b::Basis{T}, x::AbstractVector, ::ModifiedGramSchmidt2
    ) where {T}
    (v, x) = orthogonalize!!(v, b, x, ModifiedGramSchmidt())
    return reorthogonalize!!(v, b, x, ModifiedGramSchmidt())
end
function orthogonalize!!(
        v::T, b::Basis{T}, x::AbstractVector, alg::ModifiedGramSchmidtIR
    ) where {T}
    nold = norm(v)
    (v, x) = orthogonalize!!(v, b, x, ModifiedGramSchmidt())
    nnew = norm(v)
    while eps(one(nnew)) < nnew < alg.η * nold
        nold = nnew
        (v, x) = reorthogonalize!!(v, b, x, ModifiedGramSchmidt())
        nnew = norm(v)
    end
    return (v, x)
end

# Orthogonalization of a vector against a given normalized vector
orthogonalize!!(v::T, q::T, alg::Orthogonalizer) where {T} = _orthogonalize!!(v, q, alg)
# avoid method ambiguity on Julia 1.0 according to Aqua.jl

function _orthogonalize!!(
        v::T, q::T, alg::Union{ClassicalGramSchmidt, ModifiedGramSchmidt}
    ) where {T}
    s = inner(q, v)
    v = add!!(v, q, -s)
    return (v, s)
end
function _orthogonalize!!(
        v::T, q::T, alg::Union{ClassicalGramSchmidt2, ModifiedGramSchmidt2}
    ) where {T}
    s = inner(q, v)
    v = add!!(v, q, -s)
    ds = inner(q, v)
    v = add!!(v, q, -ds)
    return (v, s + ds)
end
function _orthogonalize!!(
        v::T, q::T, alg::Union{ClassicalGramSchmidtIR, ModifiedGramSchmidtIR}
    ) where {T}
    nold = norm(v)
    s = inner(q, v)
    v = add!!(v, q, -s)
    nnew = norm(v)
    while eps(one(nnew)) < nnew < alg.η * nold
        nold = nnew
        ds = inner(q, v)
        v = add!!(v, q, -ds)
        s += ds
        nnew = norm(v)
    end
    return (v, s)
end

"""
    orthogonalize(v, b::Basis, [x::AbstractVector,] alg::Orthogonalizer) -> w, x
    orthogonalize!!(v, b::Basis, [x::AbstractVector,] alg::Orthogonalizer) -> w, x

    orthogonalize(v, q, algorithm::Orthogonalizer]) -> w, s
    orthogonalize!!(v, q, algorithm::Orthogonalizer]) -> w, s

Orthogonalize vector `v` against all the vectors in the orthonormal basis `b` using the
orthogonalization algorithm `alg` of type [`Orthogonalizer`](@ref), and return the resulting
vector `w` and the overlap coefficients `x` of `v` with the basis vectors in `b`.

In case of `orthogonalize!`, the vector `v` is mutated in place. In both functions, storage
for the overlap coefficients `x` can be provided as optional argument `x::AbstractVector`
with `length(x) >= length(b)`.

One can also orthogonalize `v` against a given vector `q` (assumed to be normalized), in
which case the orthogonal vector `w` and the inner product `s` between `v` and `q` are
returned.

Note that `w` is not normalized, see also [`orthonormalize`](@ref).

For more information on possible orthogonalization algorithms, see [`Orthogonalizer`](@ref)
and its concrete subtypes [`ClassicalGramSchmidt`](@ref), [`ModifiedGramSchmidt`](@ref),
[`ClassicalGramSchmidt2`](@ref), [`ModifiedGramSchmidt2`](@ref),
[`ClassicalGramSchmidtIR`](@ref) and [`ModifiedGramSchmidtIR`](@ref).
"""
orthogonalize, orthogonalize!!

# Orthonormalization: orthogonalization and normalization
orthonormalize(v, args...) = orthonormalize!!(scale(v, VectorInterface.One()), args...)

function orthonormalize!!(v, args...)
    out = orthogonalize!!(v, args...) # out[1] === v
    β = norm(v)
    v = scale!!(v, inv(β))
    return tuple(v, β, Base.tail(out)...)
end

"""
    orthonormalize(v, b::Basis, [x::AbstractVector,] alg::Orthogonalizer) -> w, β, x
    orthonormalize!!(v, b::Basis, [x::AbstractVector,] alg::Orthogonalizer) -> w, β, x

    orthonormalize(v, q, algorithm::Orthogonalizer]) -> w, β, s
    orthonormalize!!(v, q, algorithm::Orthogonalizer]) -> w, β, s

Orthonormalize vector `v` against all the vectors in the orthonormal basis `b` using the
orthogonalization algorithm `alg` of type [`Orthogonalizer`](@ref), and return the resulting
vector `w` (of norm 1), its norm `β` after orthogonalizing and the overlap coefficients `x`
of `v` with the basis vectors in `b`, such that `v = β * w + b * x`.

In case of `orthogonalize!`, the vector `v` is mutated in place. In both functions, storage
for the overlap coefficients `x` can be provided as optional argument `x::AbstractVector`
with `length(x) >= length(b)`.

One can also orthonormalize `v` against a given vector `q` (assumed to be normalized), in
which case the orthonormal vector `w`, its norm `β` before normalizing and the inner product
`s` between `v` and `q` are returned.

See [`orthogonalize`](@ref) if `w` does not need to be normalized.

For more information on possible orthogonalization algorithms, see [`Orthogonalizer`](@ref)
and its concrete subtypes [`ClassicalGramSchmidt`](@ref), [`ModifiedGramSchmidt`](@ref),
[`ClassicalGramSchmidt2`](@ref), [`ModifiedGramSchmidt2`](@ref),
[`ClassicalGramSchmidtIR`](@ref) and [`ModifiedGramSchmidtIR`](@ref).
"""
orthonormalize, orthonormalize!!
