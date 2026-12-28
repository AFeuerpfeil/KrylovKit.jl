# Preallocated contiguous-column Krylov basis (`StridedBasis`) and opt-in traits.

# ==============================================================================
# Device detection trait (extended in ext/KrylovKitCUDAExt.jl; no CUDA in core)
# ==============================================================================

"""
    _is_device_array(data::AbstractArray) -> Bool

Return `true` if `data` resides on a compute device (e.g. a GPU `CuArray`), unwrapping
`SubArray`, `ReshapedArray`, `Adjoint`, and `Transpose` via `parent`.
Defaults to `false` for all host arrays; `ext/KrylovKitCUDAExt.jl` overrides this to
`true` for `CuArray`.
"""
_is_device_array(::AbstractArray) = false
_is_device_array(data::SubArray) = _is_device_array(parent(data))
_is_device_array(data::Base.ReshapedArray) = _is_device_array(parent(data))
_is_device_array(data::Adjoint) = _is_device_array(parent(data))
_is_device_array(data::Transpose) = _is_device_array(parent(data))

"""
    _is_device_matrix_type(::Type{<:AbstractMatrix}) -> Bool

Type-level counterpart to [`_is_device_matrix`](@ref), returning `true` for device-resident
matrix types (e.g. `CuMatrix`, and wrappers such as `SubArray`, `Base.ReshapedArray`,
`Adjoint`, `Transpose` around one). Defaults to `false` for host matrix types;
`ext/KrylovKitCUDAExt.jl` overrides this to `true` for `CuMatrix`.
"""
_is_device_matrix_type(::Type{<:AbstractMatrix}) = false
_is_device_matrix_type(::Type{<:SubArray{<:Any, 2, P}}) where {P <: AbstractMatrix} =
    _is_device_matrix_type(P)
_is_device_matrix_type(::Type{<:Base.ReshapedArray{<:Any, 2, P}}) where {P <: AbstractMatrix} =
    _is_device_matrix_type(P)
_is_device_matrix_type(::Type{<:Adjoint{<:Any, P}}) where {P <: AbstractMatrix} =
    _is_device_matrix_type(P)
_is_device_matrix_type(::Type{<:Transpose{<:Any, P}}) where {P <: AbstractMatrix} =
    _is_device_matrix_type(P)

"""
    _is_device_matrix(data::AbstractMatrix) -> Bool

Return `true` if `data` resides on a compute device (e.g. a GPU `CuMatrix`), requiring
host ↔ device staging for CPU-side coefficient vectors and matrices.

Unwraps `SubArray`, `ReshapedArray`, `Adjoint`, and `Transpose` via `parent`.
Defaults to `false` for all host arrays; `ext/KrylovKitCUDAExt.jl` overrides this to
`true` for `CuMatrix`.
"""
_is_device_matrix(data::AbstractMatrix) = _is_device_array(data)

"""
    _is_device_vector(v::AbstractVector) -> Bool

Internal helper matching `_is_device_matrix` for 1D arrays (used to verify whether
`innerweights(x)` already resides on the same device as `flatstorage(x)`).
"""
_is_device_vector(v::AbstractVector) = _is_device_array(v)

# ==============================================================================
# Opt-in flat-storage traits (zero type piracy)
# ==============================================================================

"""
    flatstorage(x) -> Union{Nothing, AbstractVector}

Return a contiguous 1D view/alias of `x`'s numerical storage (same memory, no copy),
or `nothing` if `x` cannot be stored as a flat column of a matrix (e.g. `Tuple`,
`MinimalVec`, non-contiguous arrays, or heterogeneous blocks).

Default: `flatstorage(::Any) = nothing`.
"""
flatstorage(::Any) = nothing

flatstorage(x::Vector{<:Number}) = x
flatstorage(x::Array{<:Number}) = vec(x)
flatstorage(x::DenseVector{<:Number}) = x

"""
    flatcompatible(proto, x) -> Bool

Return `true` if `x` is layout-compatible with column storage allocated from `proto`
(matching flat length, eltype, device, and for `TensorMap` matching vector spaces /
sector structure). Used to guard `push!` / `setindex!` against mismatched inputs.

Default: checks `flatstorage(proto) !== nothing && flatstorage(x) !== nothing &&
length(fp) == length(fx) && eltype(fp) === eltype(fx) &&
_is_device_vector(fp) == _is_device_vector(fx)`.
"""
function flatcompatible(proto, x)
    fp = flatstorage(proto)
    fx = flatstorage(x)
    ok = fp !== nothing && fx !== nothing &&
        length(fp) == length(fx) &&
        eltype(fp) === eltype(fx) &&
        _is_device_vector(fp) == _is_device_vector(fx)
    _release_derived!(x, fx)
    _release_derived!(proto, fp)
    return ok
end

"""
    wrapflat(prototype, col::AbstractVector)

Construct a vector of `prototype`'s type/metadata/space **aliasing** the column view `col`
(zero copy).

On CPU, `Array{S,N}` / `Vector{S}` wrapping preserves `size(proto)` and guarantees a
zero-offset array (`Base.memoryrefoffset(vec.ref) == 1` on Julia ≥ 1.11):
- **Julia ≥ 1.11**: `mem = unsafe_wrap(Memory{S}, pointer(data, (j - 1) * n + 1), n)`
  followed by `Base.wrap(Array, mem, size(proto))`.
- **Julia 1.10**: `unsafe_wrap(Array, pointer(data, (j - 1) * n + 1), size(proto); own = false)`.

The returned view is valid **only** while the backing `StridedBasis` (and its `data`
buffer) remains alive and slot `j` is not shifted by `popfirst!`.
"""
function wrapflat end

function wrapflat(proto::Vector{S}, col::AbstractVector{S}) where {S <: Number}
    length(col) == length(proto) ||
        throw(DimensionMismatch("column length $(length(col)) != prototype length $(length(proto))"))
    @static if VERSION >= v"1.11"
        if col isa Array{S, 1} && Base.memoryrefoffset(col.ref) == 1
            return col
        end
        n = length(col)
        if col isa SubArray{S, 1, <:Matrix{S}} || col isa Array{S, 1}
            mem = unsafe_wrap(Memory{S}, pointer(col), n)
            return Base.wrap(Array, mem, (n,))
        end
        throw(ArgumentError("wrapflat(::Vector, col) requires contiguous Matrix/Array column storage, got $(typeof(col))"))
    else
        n = length(col)
        if col isa Array{S, 1}
            return col
        elseif col isa SubArray{S, 1, <:Matrix{S}}
            return unsafe_wrap(Array, pointer(col), (n,); own = false)
        end
        throw(ArgumentError("wrapflat(::Vector, col) requires contiguous Matrix/Array column storage, got $(typeof(col))"))
    end
end

function wrapflat(proto::Array{S, N}, col::AbstractVector{S}) where {S <: Number, N}
    length(col) == length(proto) ||
        throw(DimensionMismatch("column length $(length(col)) != prototype length $(length(proto))"))
    @static if VERSION >= v"1.11"
        if col isa Array{S, 1} && Base.memoryrefoffset(col.ref) == 1
            return N == 1 ? col : reshape(col, size(proto))
        end
        n = length(col)
        if col isa SubArray{S, 1, <:Matrix{S}} || col isa Array{S, 1}
            mem = unsafe_wrap(Memory{S}, pointer(col), n)
            return Base.wrap(Array, mem, size(proto))
        end
        throw(ArgumentError("wrapflat(::Array, col) requires contiguous Matrix/Array column storage, got $(typeof(col))"))
    else
        n = length(col)
        if col isa Array{S, 1}
            return N == 1 ? col : reshape(col, size(proto))
        elseif col isa SubArray{S, 1, <:Matrix{S}}
            return unsafe_wrap(Array, pointer(col), size(proto); own = false)
        end
        throw(ArgumentError("wrapflat(::Array, col) requires contiguous Matrix/Array column storage, got $(typeof(col))"))
    end
end

function wrapflat(proto::DenseVector{S}, col::AbstractVector{S}) where {S <: Number}
    length(col) == length(proto) || throw(DimensionMismatch("column length $(length(col)) != prototype length $(length(proto))"))
    return col
end

"""
    innerweights(x) -> Union{Nothing, AbstractVector{<:Real}}

Return optional real positive (or zero on padding) per-element diagonal weights `w` such
that the Krylov inner product satisfies `inner(x, y) == dot(flatstorage(x), w .* flatstorage(y))`
(e.g. `TensorKit` SU(2) quantum-dimension weights `dim(c)`), or `nothing` for the standard
Euclidean inner product.

Columns are ALWAYS stored **raw** (unweighted) in `data`: `getindex`, `unproject!!`,
`rank1update!`, and `basistransform!` remain unweighted; `innerweights` is applied **only**
during projection / orthogonalization (`project!!`, `orthogonalize!!`, `block_reorthogonalize!`).

Default: `innerweights(::Any) = nothing`.
"""
innerweights(::Any) = nothing
innerweights(::DenseArray) = nothing

"""
    flatalloc(proto, maxdim::Int) -> AbstractMatrix

Optional allocator hook returning an `(n, maxdim)` matrix on the same device/memory pool
as `proto` (e.g. pinned host memory or mmap-backed matrix).

Default: `fv = flatstorage(proto); similar(fv, eltype(fv), (length(fv), maxdim))`.
"""
function flatalloc(proto, maxdim::Int)
    fv = flatstorage(proto)
    out = similar(fv, eltype(fv), (length(fv), maxdim))
    _release_derived!(proto, fv)
    return out
end

# ==============================================================================
# Zero-offset column view builder (per Julia version; pre-cached in b.colvecs)
# ==============================================================================

@inline function _column_view(data::Matrix{S}, j::Int, n::Int) where {S <: Number}
    @static if VERSION >= v"1.11"
        mem = unsafe_wrap(Memory{S}, pointer(data, (j - 1) * n + 1), n)
        return Base.wrap(Array, mem, (n,))
    else
        return unsafe_wrap(Array, pointer(data, (j - 1) * n + 1), (n,); own = false)
    end
end

@inline function _column_view(data::AbstractMatrix, j::Int, ::Int)
    return view(data, :, j)
end

"""
    _release_colview!(cv) -> nothing

Internal hook called on cached column views in `StridedBasis.colvecs` before releasing
`b.data`. Defaults to a no-op; extended in `ext/KrylovKitCUDAExt.jl` (and downstream
extensions such as `TensorKitKrylovKitExt` for wrapped `CuTensorMap` views).
"""
@inline _release_colview!(cv) = nothing

"""
    _release_derived!(parent, child) -> nothing

Internal hook to release a genuinely derived temporary view `child` created from `parent`
(sharing `parent`'s underlying storage refcount). Defaults to a no-op so wrapper types whose
`flatstorage` returns an owned field (e.g. `TensorMap`, `WrapVec`) are never freed;
`ext/KrylovKitCUDAExt.jl` specializes on `(::CuArray, ::CuArray)` and checks
`child !== parent && sizeof(child) > 0 && child.data.rc === parent.data.rc`.
"""
@inline _release_derived!(parent, child) = nothing

function _build_colvecs(data::M, proto::P, maxdim::Int) where {S <: Number, M <: AbstractMatrix{S}, P}
    n = size(data, 1)
    T = typeof(proto)
    colvecs = Vector{T}(undef, maxdim)
    @inbounds for j in 1:maxdim
        col = _column_view(data, j, n)
        cv = wrapflat(proto, col)
        _release_derived!(cv, col)
        colvecs[j] = cv
    end
    return colvecs
end

# Build an owned independent vector matching `proto` with a copy of `col`.
function _copy_owned(proto::Array{S, N}, col::AbstractVector{S}) where {S <: Number, N}
    out = similar(proto)
    copyto!(vec(out), col)
    return out
end

function _copy_owned(proto::P, col::AbstractVector) where {P}
    colcopy = similar(col)
    copyto!(colcopy, col)
    out = wrapflat(proto, colcopy)
    _release_derived!(out, colcopy)
    return out
end

# ==============================================================================
# StridedBasisSpec & StridedBasis
# ==============================================================================

"""
    StridedBasisSpec(; chunk_cols::Integer = 0) <: AbstractBasisSpec

Basis specification that allocates a column-stored [`StridedBasis`](@ref) backed by
`AbstractMatrix` storage (`Matrix` on CPU, `CuMatrix` on GPU via `KrylovKitCUDAExt`).

When `chunk_cols == 0` (the default), a single contiguous `(n, maxdim)` matrix is
preallocated upfront. When `chunk_cols > 0`, columns are stored in a `Vector` of lazily
allocated chunks, each of size `(n, min(chunk_cols, remaining))`, reused across restarts
(shrinking logically via `truncate!` / `resize!` / `empty!`, not physically). This avoids
large single contiguous allocations in fragmented GPU memory pools while preserving
BLAS-2/3 efficiency per chunk.

For vector types where `flatstorage(v) === nothing` or `!isbitstype(eltype(flatstorage(v)))`
(such as `Tuple`, `RealVec`, `InnerProductVec`, `MinimalVec`, or `Vector{BigFloat}`),
`allocate_basis(::StridedBasisSpec, v, maxdim)` falls back in a type-stable manner to
`allocate_basis(OrthonormalBasisSpec(), v, maxdim)`.
"""
struct StridedBasisSpec <: AbstractBasisSpec
    chunk_cols::Int
    function StridedBasisSpec(chunk_cols::Integer)
        c = Int(chunk_cols)
        c >= 0 || throw(ArgumentError("StridedBasisSpec chunk_cols must be >= 0, got $c"))
        return new(c)
    end
end
StridedBasisSpec(; chunk_cols::Integer = 0) = StridedBasisSpec(chunk_cols)

"""
    _ChunkedTransformScratch{S <: Number}

Lazily allocated host workspace cached inside a chunked `StridedBasis` to avoid
per-call allocations in `_basistransform_chunked!` (`m > chunk_cols`).
"""
struct _ChunkedTransformScratch{S <: Number}
    Fmat::Matrix{S}
    tau::Vector{S}
    Vpanel::Matrix{S}
    Tpanel::Matrix{S}
    TVh::Matrix{S}
    Rmat::Matrix{S}
end

function _ChunkedTransformScratch{S}(maxdim::Int, chunk_cols::Int) where {S <: Number}
    pmax = min(chunk_cols, maxdim)
    return _ChunkedTransformScratch{S}(
        Matrix{S}(undef, maxdim, maxdim),
        Vector{S}(undef, maxdim),
        Matrix{S}(undef, maxdim, pmax),
        Matrix{S}(undef, pmax, pmax),
        Matrix{S}(undef, pmax, maxdim),
        Matrix{S}(undef, maxdim, maxdim),
    )
end

"""
    StridedBasis{T, S, M, P, W, H, B} <: Basis{T}

Preallocated Krylov basis storing up to `maxdim` vectors as columns of one contiguous
matrix `data` of size `(n, maxdim)`.

Fields:
- `data::M`: `(n, maxdim)` contiguous column storage (`Matrix{S}` on CPU, `CuMatrix{S}` on GPU).
- `k::Int`: active column count (`0 <= k <= maxdim`).
- `maxdim::Int`: capacity (`== size(data, 2)`).
- `proto::P`: prototype metadata passed to `wrapflat` and `flatcompatible`.
- `colvecs::Vector{T}`: pre-cached wrapped column views (`length == maxdim`); zero per-`getindex` allocation.
- `weights::W`: `nothing` (Euclidean) or dense length-`n` real metric weights on the **same device** as `data`.
- `hbuf::H`: preallocated **host** length-`maxdim` buffer for CPU-facing coefficients.
- `wbuf::Union{Nothing, B}`: lazy device-homogeneous length-`n` scratch for weighted `project!!`
  and device single-column Givens `rmul!(::StridedBasis, ::Givens)`.
- `buf::Union{Nothing, M}`: lazy device-homogeneous `(n, maxdim)` scratch for `basistransform!`.
- `dhbuf::Union{Nothing, B}`: lazy device-side length-`maxdim` staging buffer (CPU ↔ device), or `nothing` on CPU.
- `dUbuf::Union{Nothing, M}`: lazy device-side `(maxdim, maxdim)` staging buffer for `U` in `basistransform!`, or `nothing` on CPU.
- `hUbuf::Union{Nothing, Matrix{S}}`: lazy **host** `(maxdim, maxdim)` staging matrix used when a non-`Matrix{S}`
  host `U` must be converted/densified before upload to a device `data` in `basistransform!`.
"""
mutable struct StridedBasis{
    T, S <: Number, M <: AbstractMatrix{S}, P,
    W <: Union{Nothing, AbstractVector{<:Real}},
    H <: AbstractVector{S},
    B <: AbstractVector{S},
} <: Basis{T}
    data::M
    k::Int
    maxdim::Int
    proto::P
    colvecs::Vector{T}
    weights::W
    hbuf::H
    wbuf::Union{Nothing, B}
    buf::Union{Nothing, M}
    dhbuf::Union{Nothing, B}
    dUbuf::Union{Nothing, M}
    hUbuf::Union{Nothing, Matrix{S}}
    chunk_cols::Int
    chunks::Vector{M}
    cscratch::Union{Nothing, _ChunkedTransformScratch{S}}
end

function _normalize_weights(data::AbstractMatrix{S}, weights::Nothing) where {S <: Number}
    return nothing
end
function _normalize_weights(data::AbstractMatrix{S}, weights::AbstractVector{<:Real}) where {S <: Number}
    n = size(data, 1)
    length(weights) == n || throw(DimensionMismatch("length(weights) = $(length(weights)) != size(data, 1) = $n"))
    RT = real(S)
    if _is_device_matrix(data) && !_is_device_vector(weights)
        wdev = similar(data, RT, n)
        copyto!(wdev, eltype(weights) === RT ? weights : convert(Vector{RT}, weights))
        return wdev
    elseif !_is_device_matrix(data) && _is_device_vector(weights)
        whost = Vector{RT}(undef, n)
        copyto!(whost, weights)
        return whost
    elseif eltype(weights) !== RT
        wconv = similar(data, RT, n)
        copyto!(wconv, weights)
        return wconv
    else
        return weights
    end
end

"""
    StridedBasis(data, k, proto, weights = nothing; hbuf = nothing)

Construct a `StridedBasis` backed by preallocated matrix `data` of size `(n, maxdim)`
with `k` active columns (`0 <= k <= maxdim`) and prototype `proto`.
"""
function StridedBasis(
        data::M, k::Int, proto::P,
        weights::W = nothing;
        hbuf::Union{Nothing, AbstractVector{S}} = nothing,
    ) where {
        S <: Number, M <: AbstractMatrix{S}, P,
        W <: Union{Nothing, AbstractVector{<:Real}},
    }
    n, maxdim = size(data)
    0 <= k <= maxdim || throw(ArgumentError("active column count k = $k out of range 0:$maxdim"))
    w = _normalize_weights(data, weights)
    if hbuf === nothing
        hbuf_val = Vector{S}(undef, maxdim)
    else
        length(hbuf) == maxdim || throw(DimensionMismatch("length(hbuf) = $(length(hbuf)) != maxdim = $maxdim"))
        hbuf_val = hbuf
    end
    colvecs = _build_colvecs(data, proto, maxdim)
    T = eltype(colvecs)
    B = typeof(similar(data, S, 0))
    return StridedBasis{T, S, M, P, typeof(w), typeof(hbuf_val), B}(
        data, k, maxdim, proto, colvecs, w, hbuf_val, nothing, nothing, nothing, nothing, nothing,
        0, M[], nothing
    )
end

function _chunked_strided_basis(
        data0::M, maxdim::Int, proto::P,
        weights::W, chunk_cols::Int;
        hbuf::Union{Nothing, AbstractVector{S}} = nothing,
    ) where {
        S <: Number, M <: AbstractMatrix{S}, P,
        W <: Union{Nothing, AbstractVector{<:Real}},
    }
    maxdim >= 0 || throw(ArgumentError("maxdim = $maxdim must be >= 0"))
    chunk_cols > 0 || throw(ArgumentError("chunk_cols = $chunk_cols must be > 0"))
    w = _normalize_weights(data0, weights)
    if hbuf === nothing
        hbuf_val = Vector{S}(undef, maxdim)
    else
        length(hbuf) == maxdim || throw(DimensionMismatch("length(hbuf) = $(length(hbuf)) != maxdim = $maxdim"))
        hbuf_val = hbuf
    end
    T = typeof(proto)
    colvecs = Vector{T}(undef, 0)
    chunks = Vector{M}(undef, 0)
    if maxdim > 0
        sizehint!(colvecs, maxdim)
        sizehint!(chunks, cld(maxdim, chunk_cols))
    end
    B = typeof(similar(data0, S, 0))
    return StridedBasis{T, S, M, P, typeof(w), typeof(hbuf_val), B}(
        data0, 0, maxdim, proto, colvecs, w, hbuf_val, nothing, nothing, nothing, nothing, nothing,
        chunk_cols, chunks, nothing
    )
end

@inline _is_chunked(b::StridedBasis) = b.chunk_cols > 0

@inline function _col_chunk_and_loc(b::StridedBasis{<:Any, <:Any, M}, i::Int) where {M}
    if b.chunk_cols > 0
        q, r = divrem(i - 1, b.chunk_cols)
        return (@inbounds b.chunks[q + 1])::M, r + 1
    end
    return b.data, i
end

@noinline function _grow_chunks!(b::StridedBasis{T, S, M}, target_ci::Int) where {T, S, M}
    c = b.chunk_cols
    while length(b.chunks) < target_ci
        next_ci = length(b.chunks) + 1
        col_lo = (next_ci - 1) * c + 1
        c_len = min(c, b.maxdim - col_lo + 1)
        ch = flatalloc(b.proto, c_len)::M
        if b.weights !== nothing
            fill!(ch, zero(S))
        end
        push!(b.chunks, ch)
        n = size(ch, 1)
        @inbounds for j in 1:c_len
            col = _column_view(ch, j, n)
            cv = wrapflat(b.proto, col)
            _release_derived!(cv, col)
            push!(b.colvecs, cv)
        end
    end
    return nothing
end

@inline function _ensure_chunk!(b::StridedBasis{<:Any, <:Any, M}, ci::Int) where {M}
    ci > length(b.chunks) && _grow_chunks!(b, ci)
    return (@inbounds b.chunks[ci])::M
end

@inline function _ensure_col_chunk_and_loc!(b::StridedBasis{<:Any, <:Any, M}, i::Int) where {M}
    if b.chunk_cols > 0
        q, r = divrem(i - 1, b.chunk_cols)
        return _ensure_chunk!(b, q + 1), r + 1
    end
    return b.data, i
end

function allocate_basis(spec::StridedBasisSpec, v::T, maxdim::Int) where {T}
    fv = flatstorage(v)
    ok = fv !== nothing && isbitstype(eltype(fv))
    _release_derived!(v, fv)
    if !ok
        return allocate_basis(OrthonormalBasisSpec(), v, maxdim)
    end
    w = innerweights(v)
    if spec.chunk_cols > 0
        # Zero-column (n, 0) placeholder preserves type M, row count n, and device trait with 0 B storage.
        data0 = flatalloc(v, 0)
        return _chunked_strided_basis(data0, maxdim, v, w, spec.chunk_cols)
    end
    data = flatalloc(v, maxdim)
    if w !== nothing
        # Zero-init padding when weighted so 0.0 * NaN cannot poison projections (R-MEM5).
        fill!(data, zero(eltype(data)))
    end
    return StridedBasis(data, 0, v, w)
end

# ==============================================================================
# Lazy scratch buffer helpers (device-homogeneous with `b.data`)
# ==============================================================================

"""
    _ensure_buf!(b::StridedBasis) -> M

Return the lazily allocated `(n, maxdim)` device-homogeneous scratch matrix for `basistransform!`.
"""
@inline function _ensure_buf!(b::StridedBasis{<:Any, S, M}) where {S, M}
    buf = b.buf
    if buf === nothing
        ncols = b.chunk_cols > 0 ? min(b.chunk_cols, b.maxdim) : b.maxdim
        buf = flatalloc(b.proto, ncols)
        b.buf = buf
    end
    return buf::M
end

"""
    _ensure_wbuf!(b::StridedBasis) -> B

Return the lazily allocated length-`n` device-homogeneous scratch vector for weighted `project!!`.
"""
@inline function _ensure_wbuf!(b::StridedBasis{<:Any, S, <:Any, <:Any, <:Any, <:Any, B}) where {S, B}
    wbuf = b.wbuf
    if wbuf === nothing
        wbuf = similar(b.data, S, size(b.data, 1))
        b.wbuf = wbuf
    end
    return wbuf::B
end

"""
    _ensure_dhbuf!(b::StridedBasis) -> B

Return the lazily allocated length-`maxdim` device-side staging vector (host ↔ device transfers).
"""
@inline function _ensure_dhbuf!(b::StridedBasis{<:Any, S, <:Any, <:Any, <:Any, <:Any, B}) where {S, B}
    dhbuf = b.dhbuf
    if dhbuf === nothing
        dhbuf = similar(b.data, S, b.maxdim)
        b.dhbuf = dhbuf
    end
    return dhbuf::B
end

"""
    _ensure_dUbuf!(b::StridedBasis) -> M

Return the lazily allocated `(maxdim, maxdim)` device-homogeneous staging matrix for `U` in
`basistransform!`.
"""
@inline function _ensure_dUbuf!(b::StridedBasis{<:Any, S, M}) where {S, M}
    dUbuf = b.dUbuf
    if dUbuf === nothing
        dUbuf = similar(b.data, S, b.maxdim, b.maxdim)
        b.dUbuf = dUbuf
    end
    return dUbuf::M
end

"""
    _ensure_hUbuf!(b::StridedBasis) -> Matrix{S}

Return the lazily allocated host `(maxdim, maxdim)` staging matrix used to convert/densify
a host `U` before uploading it to a device `data` in `basistransform!`.
"""
@inline function _ensure_hUbuf!(b::StridedBasis{<:Any, S}) where {S}
    hUbuf = b.hUbuf
    if hUbuf === nothing
        hUbuf = Matrix{S}(undef, b.maxdim, b.maxdim)
        b.hUbuf = hUbuf
    end
    return hUbuf::Matrix{S}
end

# ==============================================================================
# Traits & Copying
# ==============================================================================

"""
    is_threadsafe_basis(b::StridedBasis) -> Bool
    is_threadsafe_basis(::Type{<:StridedBasis}) -> Bool

Returns `true` for CPU `StridedBasis` (concurrent `getindex` read-safe only), and `false`
for device-backed `StridedBasis` (`_is_device_matrix(b.data) == true`), where GPU execution
is single-task / single-stream.
"""
is_threadsafe_basis(::Type{<:StridedBasis{T, S, M}}) where {T, S, M} =
    !_is_device_matrix_type(M)
is_threadsafe_basis(b::StridedBasis) = !_is_device_matrix(b.data)

"""
    copy_basis(b::StridedBasis) -> StridedBasis

Allocate a fresh backing matrix via `flatalloc(b.proto, b.maxdim)`, copy active columns
`1:b.k`, rebuild pre-cached `colvecs`, share immutable `proto`/`weights`, and reset lazy
scratch buffers (`wbuf`, `buf`, `dhbuf`, `dUbuf`, `hUbuf`) to `nothing`.
"""
function _copy_strided_basis(b::StridedBasis{T, S, M, P, W, H, B}) where {T, S, M, P, W, H, B}
    newhbuf = similar(b.hbuf)
    if b.chunk_cols > 0
        newdata0 = flatalloc(b.proto, 0)::M
        newcolvecs = Vector{T}(undef, 0)
        newchunks = Vector{M}(undef, 0)
        if b.maxdim > 0
            sizehint!(newcolvecs, b.maxdim)
            sizehint!(newchunks, cld(b.maxdim, b.chunk_cols))
        end
        nb = StridedBasis{T, S, M, P, W, H, B}(
            newdata0, b.k, b.maxdim, b.proto, newcolvecs, b.weights,
            newhbuf, nothing, nothing, nothing, nothing, nothing,
            b.chunk_cols, newchunks, nothing
        )
        if b.k > 0
            c = b.chunk_cols
            nactive_chunks = fld(b.k - 1, c) + 1
            for ci in 1:nactive_chunks
                dch = _ensure_chunk!(nb, ci)
                sch = @inbounds b.chunks[ci]
                w_copy = min(size(sch, 2), b.k - (ci - 1) * c)
                dst = view(dch, :, 1:w_copy)
                src = view(sch, :, 1:w_copy)
                copyto!(dst, src)
                _release_derived!(sch, src)
                _release_derived!(dch, dst)
            end
        end
        return nb
    end
    newdata = flatalloc(b.proto, b.maxdim)
    if b.weights !== nothing
        fill!(newdata, zero(S))
    end
    if b.k > 0
        dst = view(newdata, :, 1:b.k)
        src = view(b.data, :, 1:b.k)
        copyto!(dst, src)
        _release_derived!(b.data, src)
        _release_derived!(newdata, dst)
    end
    newcolvecs = _build_colvecs(newdata, b.proto, b.maxdim)
    return StridedBasis{T, S, M, P, W, H, B}(
        newdata, b.k, b.maxdim, b.proto, newcolvecs, b.weights,
        newhbuf, nothing, nothing, nothing, nothing, nothing,
        0, M[], nothing
    )
end

copy_basis(b::StridedBasis) = _copy_strided_basis(b)

function Base.deepcopy_internal(b::StridedBasis{T, S, M, P, W, H, B}, stackdict::IdDict) where {T, S, M, P, W, H, B}
    haskey(stackdict, b) && return stackdict[b]::StridedBasis{T, S, M, P, W, H, B}
    c = _copy_strided_basis(b)
    stackdict[b] = c
    return c
end

# ==============================================================================
# Required Basis{T} Primitives (§4.1) & I/O-avoidance Hooks (§4.4)
# ==============================================================================

Base.length(b::StridedBasis) = b.k
function Base.sizehint!(b::StridedBasis, ::Int)
    return b
end

@inline function Base.getindex(b::StridedBasis, i::Integer)
    @boundscheck (1 <= i <= b.k) || throw(BoundsError(b, i))
    return @inbounds b.colvecs[i]
end

@inline function _check_compatible(b::StridedBasis, v)
    flatcompatible(b.proto, v) ||
        throw(ArgumentError("vector of type $(typeof(v)) is not flatcompatible with StridedBasis prototype $(typeof(b.proto))"))
    return nothing
end

function Base.setindex!(b::StridedBasis, v, i::Integer)
    @boundscheck (1 <= i <= b.k) || throw(BoundsError(b, i))
    _check_compatible(b, v)
    mat, loc = _col_chunk_and_loc(b, Int(i))
    dst = view(mat, :, loc)
    fv = flatstorage(v)
    copyto!(dst, fv)
    _release_derived!(v, fv)
    _release_derived!(mat, dst)
    return b
end

function Base.push!(b::StridedBasis, v)
    knew = b.k + 1
    knew <= b.maxdim || throw(ArgumentError(
        "StridedBasis capacity overflow: attempted to push column $knew into a basis with maxdim = $(b.maxdim). " *
        "Pass a larger `maxdim` keyword argument to the iterator (e.g. `maxdim >= number of expand! steps + 1`)."
    ))
    _check_compatible(b, v)
    mat, loc = _ensure_col_chunk_and_loc!(b, knew)
    dst = view(mat, :, loc)
    fv = flatstorage(v)
    copyto!(dst, fv)
    _release_derived!(v, fv)
    _release_derived!(mat, dst)
    b.k = knew
    return b
end

# Resolve Aqua ambiguity with Base.push!(::Basis{T}, ::Block{T}) in factorizations/blocklanczos.jl.
function Base.push!(b::StridedBasis{T}, blk::Block{T}) where {T}
    for i in 1:length(blk)
        push!(b, blk[i])
    end
    return b
end

function Base.pop!(b::StridedBasis)
    b.k >= 1 || throw(ArgumentError("cannot pop! from an empty StridedBasis"))
    mat, loc = _col_chunk_and_loc(b, b.k)
    col = view(mat, :, loc)
    out = _copy_owned(b.proto, col)
    _release_derived!(mat, col)
    b.k -= 1
    return out
end

"""
    popfirst!(b::StridedBasis)

Remove and return the first vector as an owned copy, shifting columns `2:k` into `1:(k-1)`
using a forward column-by-column loop (safe on CUDA where overlapping `copyto!` is UB).

**Invalidates all outstanding column views** obtained via `getindex`.
"""
function Base.popfirst!(b::StridedBasis)
    b.k >= 1 || throw(ArgumentError("cannot popfirst! from an empty StridedBasis"))
    mat1, loc1 = _col_chunk_and_loc(b, 1)
    col1 = view(mat1, :, loc1)
    out = _copy_owned(b.proto, col1)
    _release_derived!(mat1, col1)
    for j in 1:(b.k - 1)
        dmat, dloc = _col_chunk_and_loc(b, j)
        smat, sloc = _col_chunk_and_loc(b, j + 1)
        dst = view(dmat, :, dloc)
        src = view(smat, :, sloc)
        copyto!(dst, src)
        _release_derived!(smat, src)
        _release_derived!(dmat, dst)
    end
    b.k -= 1
    return out
end

function _dropfirst!(b::StridedBasis)
    b.k >= 1 || throw(ArgumentError("cannot _dropfirst! from an empty StridedBasis"))
    for j in 1:(b.k - 1)
        dmat, dloc = _col_chunk_and_loc(b, j)
        smat, sloc = _col_chunk_and_loc(b, j + 1)
        dst = view(dmat, :, dloc)
        src = view(smat, :, sloc)
        copyto!(dst, src)
        _release_derived!(smat, src)
        _release_derived!(dmat, dst)
    end
    b.k -= 1
    return b
end

Base.empty!(b::StridedBasis) = (b.k = 0; return b)

function Base.resize!(b::StridedBasis, k::Int)
    0 <= k <= b.k || throw(ArgumentError("StridedBasis resize! is shrink-only: requested $k with length $(b.k)"))
    b.k = k
    return b
end

function truncate!(b::StridedBasis, k::Int)
    0 <= k <= b.k || throw(ArgumentError("StridedBasis truncate! requires 0 <= $k <= $(b.k)"))
    b.k = k
    return b
end

function setscaled!(b::StridedBasis{<:Any, S}, i::Int, x, α::Number) where {S}
    @boundscheck (1 <= i <= b.k) || throw(BoundsError(b, i))
    _check_compatible(b, x)
    mat, loc = _col_chunk_and_loc(b, i)
    dst = view(mat, :, loc)
    if iszero(α)
        fill!(dst, zero(S))
    else
        src = flatstorage(x)
        a = convert(S, α)
        dst .= a .* src
        _release_derived!(x, src)
    end
    _release_derived!(mat, dst)
    return b
end

function pushscaled!(b::StridedBasis{<:Any, S}, r, α::Number) where {S}
    knew = b.k + 1
    knew <= b.maxdim || throw(ArgumentError(
        "StridedBasis capacity overflow: attempted to push column $knew into a basis with maxdim = $(b.maxdim). " *
        "Pass a larger `maxdim` keyword argument to the iterator (e.g. `maxdim >= number of expand! steps + 1`)."
    ))
    _check_compatible(b, r)
    mat, loc = _ensure_col_chunk_and_loc!(b, knew)
    dst = view(mat, :, loc)
    if iszero(α)
        fill!(dst, zero(S))
    else
        src = flatstorage(r)
        a = convert(S, α)
        dst .= a .* src
        _release_derived!(r, src)
    end
    _release_derived!(mat, dst)
    b.k = knew
    return b
end

pushscaled!!(b::StridedBasis, r, α::Number) = pushscaled!(b, r, α)

# ==============================================================================
# Helper: generic Basis fallback loops (used on mixed-eltype / incompatible inputs)
# ==============================================================================

function _generic_project!!(
        y::AbstractVector, b::StridedBasis, x,
        α::Number, β::Number, r
    )
    length(y) == length(r) || throw(DimensionMismatch())
    @inbounds for j in 1:length(r)
        if iszero(β)
            y[j] = α * inner(b[r[j]], x)
        else
            y[j] = β * y[j] + α * inner(b[r[j]], x)
        end
    end
    return y
end

function _generic_unproject!!(
        y, b::StridedBasis, x::AbstractVector,
        α::Number, β::Number, r
    )
    length(x) == length(r) || throw(DimensionMismatch())
    if iszero(β)
        y = scale!!(y, false)
    elseif β != 1
        y = scale!!(y, β)
    end
    @inbounds for (i, ri) in enumerate(r)
        y = add!!(y, b[ri], α * x[i])
    end
    return y
end

function _generic_rank1update!(
        b::StridedBasis, y, x::AbstractVector,
        α::Number, β::Number, r
    )
    length(x) == length(r) || throw(DimensionMismatch())
    @inbounds for (i, ri) in enumerate(r)
        if β == 1
            b[ri] = add!!(b[ri], y, α * conj(x[i]))
        elseif iszero(β)
            b[ri] = scale!!(b[ri], y, α * conj(x[i]))
        else
            b[ri] = add!!(b[ri], y, α * conj(x[i]), β)
        end
    end
    return b
end

function _generic_basistransform!(b::StridedBasis, U::AbstractMatrix)
    m, n = size(U)
    m == b.k || throw(DimensionMismatch())
    n <= m || throw(DimensionMismatch())
    b2 = [zerovector(b[1], promote_type(scalartype(b[1]), eltype(U))) for _ in 1:n]
    for j in 1:n
        b2[j] = scale!!(b2[j], b[1], U[1, j])
        for i in 2:m
            b2[j] = add!!(b2[j], b[i], U[i, j])
        end
    end
    for j in 1:n
        b[j] = b2[j]
        release!(b2[j])
    end
    return b
end

# Real-basis × complex-vector split helper for unproject!! (R-NUM3, host path).
function _unproject_real_complex_cpu!(
        yflat::AbstractVector{Complex{R}}, Vr::AbstractMatrix{R},
        x::AbstractVector{Complex{R}}, α::Number, β::Number
    ) where {R <: Real}
    # y = β * y + α * Vr * x; split into real and imag parts (handles complex α, β).
    if iszero(β)
        fill!(yflat, zero(Complex{R}))
    elseif β != 1
        yflat .*= convert(Complex{R}, β)
    end
    n = length(yflat)
    k = length(x)
    # Contiguous real/imag buffers are avoided via stride-2 views over reinterpret(R, ...);
    # note: if BLAS rejects strided vectors on a given matrix type, fall back to generic loop.
    yri = reinterpret(R, yflat)
    yre = view(yri, 1:2:(2n - 1))
    yim = view(yri, 2:2:(2n))
    xri = reinterpret(R, x)
    xre = view(xri, 1:2:(2k - 1))
    xim = view(xri, 2:2:(2k))
    a_re = convert(R, real(α))
    a_im = convert(R, imag(α))
    if iszero(a_im)
        mul!(yre, Vr, xre, a_re, one(R))
        mul!(yim, Vr, xim, a_re, one(R))
    else
        # α * (xr + i xi) = (ar xr - ai xi) + i (ar xi + ai xr)
        mul!(yre, Vr, xre, a_re, one(R))
        mul!(yre, Vr, xim, -a_im, one(R))
        mul!(yim, Vr, xim, a_re, one(R))
        mul!(yim, Vr, xre, a_im, one(R))
    end
    return yflat
end

# ==============================================================================
# BLAS-2 / BLAS-3 Kernels on StridedBasis (§5.4)
# ==============================================================================

function _weighted_flat!(b::StridedBasis{<:Any, S}, xflat::AbstractVector) where {S}
    if b.weights === nothing
        return xflat
    else
        wb = _ensure_wbuf!(b)
        wb .= b.weights .* xflat
        return wb
    end
end

# Host <-> device staging helpers (prevent scalar indexing on non-contiguous host views)
@inline function _hbuf_vec(hbuf::Vector{S}, n::Int) where {S}
    @static if VERSION >= v"1.11"
        mem = unsafe_wrap(Memory{S}, pointer(hbuf), n)
        return Base.wrap(Array, mem, (n,))
    else
        return unsafe_wrap(Array, pointer(hbuf), (n,); own = false)
    end
end

function _copy_host_to_dev!(
        dx::AbstractVector{S}, x::AbstractVector{S}, hbuf::AbstractVector{S}
    ) where {S}
    n = length(x)
    if x isa Array{S, 1}
        copyto!(dx, x)
    elseif hbuf isa Vector{S} && n <= length(hbuf)
        if x isa SubArray && parent(x) === hbuf && parentindices(x) == (1:n,)
            GC.@preserve hbuf copyto!(dx, _hbuf_vec(hbuf, n))
        elseif !Base.mightalias(hbuf, x)
            GC.@preserve hbuf begin
                hx = _hbuf_vec(hbuf, n)
                copyto!(hx, x)
                copyto!(dx, hx)
            end
        else
            tmp = Vector{S}(undef, n)
            copyto!(tmp, x)
            copyto!(dx, tmp)
        end
    else
        tmp = Vector{S}(undef, n)
        copyto!(tmp, x)
        copyto!(dx, tmp)
    end
    return dx
end

function _copy_dev_to_host!(
        y::AbstractVector{S}, dy::AbstractVector{S}, hbuf::AbstractVector{S}
    ) where {S}
    n = length(y)
    if y isa Array{S, 1}
        copyto!(y, dy)
    elseif hbuf isa Vector{S} && n <= length(hbuf)
        if y isa SubArray && parent(y) === hbuf && parentindices(y) == (1:n,)
            GC.@preserve hbuf copyto!(_hbuf_vec(hbuf, n), dy)
        elseif !Base.mightalias(hbuf, y)
            GC.@preserve hbuf begin
                hy = _hbuf_vec(hbuf, n)
                copyto!(hy, dy)
                copyto!(y, hy)
            end
        else
            tmp = Vector{S}(undef, n)
            copyto!(tmp, dy)
            copyto!(y, tmp)
        end
    else
        tmp = Vector{S}(undef, n)
        copyto!(tmp, dy)
        copyto!(y, tmp)
    end
    return y
end

# Upload host `U` into device `dU` (same shape). `Matrix{S}` sources are copied directly;
# anything else (wrappers, other eltypes) is converted into the reusable host staging
# matrix `hUbuf` first (precondition: `length(hUbuf) >= m * n`), so warm calls allocate no new `Matrix`.
function _copy_host_mat_to_dev!(
        dU::AbstractMatrix{S}, U::AbstractMatrix, hUbuf::Matrix{S}
    ) where {S}
    if U isa Matrix{S}
        copyto!(dU, U)
    else
        # Pack U column-major into the leading m*n entries of the dense host buffer and
        # upload with the linear-offset `copyto!` (dense Array source, no scalar fallback).
        m, n = size(U)
        @inbounds for j in 1:n, i in 1:m
            hUbuf[i + (j - 1) * m] = convert(S, U[i, j])
        end
        copyto!(dU, 1, hUbuf, 1, m * n)
    end
    return dU
end

@inline function _chunk_segment(c::Int, ci::Int, ch_cols::Int, r_lo::Int, r_hi::Int)
    g_lo = (ci - 1) * c + 1
    seg_lo = max(r_lo, g_lo)
    seg_hi = min(r_hi, g_lo + ch_cols - 1)
    return (seg_lo - g_lo + 1):(seg_hi - g_lo + 1), (seg_lo - r_lo + 1):(seg_hi - r_lo + 1)
end

function _project_chunked!(
        y_dev::AbstractVector{S}, b::StridedBasis{<:Any, S}, xw::AbstractVector,
        a::S, βs, r_lo::Int, r_hi::Int
    ) where {S}
    c = b.chunk_cols
    ci_lo = fld(r_lo - 1, c) + 1
    ci_hi = fld(r_hi - 1, c) + 1
    for ci in ci_lo:ci_hi
        ch = @inbounds b.chunks[ci]
        loc_r, out_r = _chunk_segment(c, ci, size(ch, 2), r_lo, r_hi)
        Vc = view(ch, :, loc_r)
        yc = view(y_dev, out_r)
        mul!(yc, Vc', xw, a, βs)
        _release_derived!(y_dev, yc)
        _release_derived!(ch, Vc)
    end
    return y_dev
end

function project!!(
        y::AbstractVector, b::StridedBasis{<:Any, S}, x,
        α::Number = true, β::Number = false, r = Base.OneTo(length(b))
    ) where {S}
    nr = length(r)
    length(y) == nr || throw(DimensionMismatch("length(y) = $(length(y)) != length(r) = $nr"))
    if nr == 0
        return y
    end
    fx = flatstorage(x)
    if eltype(y) === S && fx !== nothing && flatcompatible(b.proto, x) &&
            !(S <: Real && (α isa Complex || β isa Complex)) &&
            (!_is_chunked(b) || r isa AbstractUnitRange{<:Integer})
        xw = _weighted_flat!(b, fx)
        a = convert(S, α)
        βs = iszero(β) ? false : convert(S, β)
        if _is_chunked(b)
            r_lo, r_hi = Int(first(r)), Int(last(r))
            if _is_device_matrix(b.data) && !_is_device_vector(y)
                dh = _ensure_dhbuf!(b)
                dy = view(dh, 1:nr)
                iszero(β) || _copy_host_to_dev!(dy, y, b.hbuf)
                _project_chunked!(dy, b, xw, a, βs, r_lo, r_hi)
                _copy_dev_to_host!(y, dy, b.hbuf)
                _release_derived!(dh, dy)
            else
                _project_chunked!(y, b, xw, a, βs, r_lo, r_hi)
            end
        else
            Vr = view(b.data, :, r)
            if _is_device_matrix(b.data) && !_is_device_vector(y)
                dh = _ensure_dhbuf!(b)
                dy = view(dh, 1:nr)
                iszero(β) || _copy_host_to_dev!(dy, y, b.hbuf)
                mul!(dy, Vr', xw, a, βs)
                _copy_dev_to_host!(y, dy, b.hbuf)
                _release_derived!(dh, dy)
            else
                mul!(y, Vr', xw, a, βs)
            end
            _release_derived!(b.data, Vr)
        end
        _release_derived!(x, fx)
        return y
    end
    _release_derived!(x, fx)
    return _generic_project!!(y, b, x, α, β, r)
end

function _unproject_chunked!(
        fy::AbstractVector{S}, b::StridedBasis{<:Any, S}, x_dev::AbstractVector{S},
        a::S, βs, r_lo::Int, r_hi::Int
    ) where {S}
    c = b.chunk_cols
    ci_lo = fld(r_lo - 1, c) + 1
    ci_hi = fld(r_hi - 1, c) + 1
    for ci in ci_lo:ci_hi
        ch = @inbounds b.chunks[ci]
        loc_r, out_r = _chunk_segment(c, ci, size(ch, 2), r_lo, r_hi)
        Vc = view(ch, :, loc_r)
        xc = view(x_dev, out_r)
        β_cur = (ci == ci_lo) ? βs : one(S)
        mul!(fy, Vc, xc, a, β_cur)
        _release_derived!(x_dev, xc)
        _release_derived!(ch, Vc)
    end
    return fy
end

function unproject!!(
        y, b::StridedBasis{<:Any, S}, x::AbstractVector,
        α::Number = true, β::Number = false, r = Base.OneTo(length(b))
    ) where {S}
    nr = length(r)
    length(x) == nr || throw(DimensionMismatch("length(x) = $(length(x)) != length(r) = $nr"))
    if nr == 0
        return iszero(β) ? scale!!(y, false) : (β == 1 ? y : scale!!(y, β))
    end
    fy = flatstorage(y)
    if fy !== nothing && flatcompatible(b.proto, y) && eltype(x) === S &&
            !(S <: Real && (α isa Complex || β isa Complex)) &&
            (!_is_chunked(b) || r isa AbstractUnitRange{<:Integer})
        a = convert(S, α)
        βs = iszero(β) ? false : convert(S, β)
        if _is_chunked(b)
            r_lo, r_hi = Int(first(r)), Int(last(r))
            if _is_device_matrix(b.data) && !_is_device_vector(x)
                dh = _ensure_dhbuf!(b)
                dx = view(dh, 1:nr)
                _copy_host_to_dev!(dx, x, b.hbuf)
                _unproject_chunked!(fy, b, dx, a, βs, r_lo, r_hi)
                _release_derived!(dh, dx)
            else
                _unproject_chunked!(fy, b, x, a, βs, r_lo, r_hi)
            end
        else
            Vr = view(b.data, :, r)
            if _is_device_matrix(b.data) && !_is_device_vector(x)
                dh = _ensure_dhbuf!(b)
                dx = view(dh, 1:nr)
                _copy_host_to_dev!(dx, x, b.hbuf)
                mul!(fy, Vr, dx, a, βs)
                _release_derived!(dh, dx)
            else
                mul!(fy, Vr, x, a, βs)
            end
            _release_derived!(b.data, Vr)
        end
        _release_derived!(y, fy)
        return y
    elseif S <: Real && fy !== nothing && eltype(fy) === Complex{S} &&
           eltype(x) === Complex{S} && length(fy) == size(b.data, 1) &&
           !_is_device_matrix(b.data) && !_is_device_vector(x) &&
           fy isa StridedVector{Complex{S}} && x isa StridedVector{Complex{S}} &&
           (!_is_chunked(b) || r isa AbstractUnitRange{<:Integer})
        # Mixed-eltype real basis × complex coeffs (R-NUM3): split re/im via two real gemvs.
        if _is_chunked(b)
            c = b.chunk_cols
            r_lo, r_hi = Int(first(r)), Int(last(r))
            ci_lo = fld(r_lo - 1, c) + 1
            ci_hi = fld(r_hi - 1, c) + 1
            for ci in ci_lo:ci_hi
                ch = @inbounds b.chunks[ci]
                loc_r, out_r = _chunk_segment(c, ci, size(ch, 2), r_lo, r_hi)
                Vc = view(ch, :, loc_r)
                _unproject_real_complex_cpu!(fy, Vc, view(x, out_r), α, ci == ci_lo ? β : true)
                _release_derived!(ch, Vc)
            end
        else
            Vr = view(b.data, :, r)
            _unproject_real_complex_cpu!(fy, Vr, x, α, β)
            _release_derived!(b.data, Vr)
        end
        _release_derived!(y, fy)
        return y
    end
    _release_derived!(y, fy)
    return _generic_unproject!!(y, b, x, α, β, r)
end

@inline function _rank1update_cpu!(
        Vr::StridedMatrix{S}, fy::StridedVector{S}, x::StridedVector{S},
        a::S, β::Number
    ) where {S <: LinearAlgebra.BlasFloat}
    if iszero(β)
        fill!(Vr, zero(S))
    elseif β != 1
        rmul!(Vr, convert(S, β))
    end
    # LinearAlgebra.BLAS.ger!(a, fy, x, Vr) computes Vr += a * fy * x' for both BlasReal and BlasComplex.
    LinearAlgebra.BLAS.ger!(a, fy, x, Vr)
    return Vr
end

@fastmath function rank1update!(
        b::StridedBasis{<:Any, S}, y, x::AbstractVector,
        α::Number = true, β::Number = true, r = Base.OneTo(length(b))
    ) where {S}
    nr = length(r)
    length(x) == nr || throw(DimensionMismatch("length(x) = $(length(x)) != length(r) = $nr"))
    nr == 0 && return b
    fy = flatstorage(y)
    if fy !== nothing && flatcompatible(b.proto, y) && eltype(x) === S &&
            !(S <: Real && (α isa Complex || β isa Complex)) &&
            (!_is_chunked(b) || r isa AbstractUnitRange{<:Integer})
        a = convert(S, α)
        if _is_chunked(b)
            c = b.chunk_cols
            r_lo, r_hi = Int(first(r)), Int(last(r))
            ci_lo = fld(r_lo - 1, c) + 1
            ci_hi = fld(r_hi - 1, c) + 1
            if _is_device_matrix(b.data) && !_is_device_vector(x)
                βs = iszero(β) ? false : convert(S, β)
                dh = _ensure_dhbuf!(b)
                dx = view(dh, 1:nr)
                _copy_host_to_dev!(dx, x, b.hbuf)
                rfy = reshape(fy, :, 1)
                for ci in ci_lo:ci_hi
                    ch = @inbounds b.chunks[ci]
                    loc_r, out_r = _chunk_segment(c, ci, size(ch, 2), r_lo, r_hi)
                    Vc = view(ch, :, loc_r)
                    dxc = view(dx, out_r)
                    mul!(Vc, rfy, dxc', a, βs)
                    _release_derived!(dx, dxc)
                    _release_derived!(ch, Vc)
                end
                _release_derived!(fy, rfy)
                _release_derived!(dh, dx)
            else
                βs = iszero(β) ? false : convert(S, β)
                for ci in ci_lo:ci_hi
                    ch = @inbounds b.chunks[ci]
                    loc_r, out_r = _chunk_segment(c, ci, size(ch, 2), r_lo, r_hi)
                    Vc = view(ch, :, loc_r)
                    xc = view(x, out_r)
                    if S <: LinearAlgebra.BlasFloat && Vc isa StridedMatrix{S} &&
                            fy isa StridedVector{S} && xc isa StridedVector{S}
                        _rank1update_cpu!(Vc, fy, xc, a, β)
                    else
                        rfy = reshape(fy, :, 1)
                        mul!(Vc, rfy, xc', a, βs)
                        _release_derived!(fy, rfy)
                    end
                    _release_derived!(x, xc)
                    _release_derived!(ch, Vc)
                end
            end
        else
            Vr = view(b.data, :, r)
            if _is_device_matrix(b.data) && !_is_device_vector(x)
                βs = iszero(β) ? false : convert(S, β)
                dh = _ensure_dhbuf!(b)
                dx = view(dh, 1:nr)
                _copy_host_to_dev!(dx, x, b.hbuf)
                rfy = reshape(fy, :, 1)
                mul!(Vr, rfy, dx', a, βs)
                _release_derived!(fy, rfy)
                _release_derived!(dh, dx)
            elseif S <: LinearAlgebra.BlasFloat && Vr isa StridedMatrix{S} &&
                    fy isa StridedVector{S} && x isa StridedVector{S}
                _rank1update_cpu!(Vr, fy, x, a, β)
            else
                βs = iszero(β) ? false : convert(S, β)
                rfy = reshape(fy, :, 1)
                mul!(Vr, rfy, x', a, βs)
                _release_derived!(fy, rfy)
            end
            _release_derived!(b.data, Vr)
        end
        _release_derived!(y, fy)
        return b
    end
    _release_derived!(y, fy)
    return _generic_rank1update!(b, y, x, α, β, r)
end

"""
    basistransform!(b::StridedBasis, U::AbstractMatrix) -> b

Replace `b[1:n]` with `b[1:m] * U` where `(m, n) = size(U)`, `m == length(b)`, `n <= m`.
Uses lazily allocated `b.buf` and ALWAYS copies back into `b.data[:, 1:n]` (no pointer swap).
Leaves `length(b) == m` unchanged (callers overwrite `b[keep+1]` then call `shrink!`).
"""
@inline function _ensure_cscratch!(b::StridedBasis{<:Any, S}) where {S}
    cs = b.cscratch
    if cs === nothing
        cs = _ChunkedTransformScratch{S}(b.maxdim, b.chunk_cols)
        b.cscratch = cs
    end
    return cs::_ChunkedTransformScratch{S}
end

function _upload_small_mat!(dUbuf::AbstractMatrix{S}, H::AbstractMatrix{S}) where {S}
    r, c = size(H)
    vdU = vec(dUbuf)
    vdUv = view(vdU, 1:(r * c))
    dM = reshape(vdUv, r, c)
    copyto!(dM, H)
    return dM, vdU, vdUv
end

function _release_small_mat!(dUbuf, dM, vdU, vdUv)
    _release_derived!(vdUv, dM)
    _release_derived!(vdU, vdUv)
    _release_derived!(dUbuf, vdU)
    return nothing
end

# Bounded-scratch in-place `V[:, 1:n] <- V[:, 1:m] * U` (`n <= m == b.k`) for chunked
# `StridedBasis` using only one chunk-sized scratch buffer `b.buf` (`n_rows × c`).
# Factors `U = Q * [R; 0]` on host via `LAPACK.geqrf!`, applies `Q` via panel-blocked
# Householder (forward columnwise compact WY `Tpanel`, panel width `p <= c`) and then
# `R` (upper triangular) in reverse chunk order.
function _basistransform_chunked!(b::StridedBasis{<:Any, S, M}, U::AbstractMatrix) where {S, M}
    m, n = size(U)
    c = b.chunk_cols
    is_dev = _is_device_matrix(b.data)
    if m <= c
        # All active columns reside in chunk 1: single GEMM into the 1-chunk scratch `buf`.
        ch = @inbounds b.chunks[1]
        buf = _ensure_buf!(b)
        Vsrc = view(ch, :, 1:m)
        Bdst = view(buf, :, 1:n)
        if eltype(U) !== S || (is_dev && !_is_device_matrix(U))
            dUbuf = _ensure_dUbuf!(b)
            if is_dev
                vdU = vec(dUbuf)
                vdUv = view(vdU, 1:(m * n))
                Us = reshape(vdUv, m, n)
                if !_is_device_matrix(U)
                    _copy_host_mat_to_dev!(Us, U, _ensure_hUbuf!(b))
                else
                    Us .= U
                end
                mul!(Bdst, Vsrc, Us)
                _release_small_mat!(dUbuf, Us, vdU, vdUv)
            else
                Us = view(dUbuf, 1:m, 1:n)
                @inbounds for j in 1:n, i in 1:m
                    Us[i, j] = convert(S, U[i, j])
                end
                mul!(Bdst, Vsrc, Us)
                _release_derived!(dUbuf, Us)
            end
        else
            mul!(Bdst, Vsrc, U)
        end
        Vdst = view(ch, :, 1:n)
        copyto!(Vdst, Bdst)
        _release_derived!(ch, Vdst)
        _release_derived!(buf, Bdst)
        _release_derived!(ch, Vsrc)
        return b
    end
    if !(S <: LinearAlgebra.BlasFloat)
        return _generic_basistransform!(b, U)
    end
    cs = _ensure_cscratch!(b)
    Fmat = reshape(view(vec(cs.Fmat), 1:(m * n)), m, n)
    tau = view(cs.tau, 1:n)
    dUbuf = is_dev ? _ensure_dUbuf!(b) : nothing
    if _is_device_matrix(U)
        if eltype(U) === S
            copyto!(Fmat, U)
        elseif is_dev
            vdU = vec(dUbuf::M)
            vdUv = view(vdU, 1:(m * n))
            Us = reshape(vdUv, m, n)
            Us .= U
            copyto!(Fmat, Us)
            _release_small_mat!(dUbuf, Us, vdU, vdUv)
        else
            Uh = Array(U)
            @inbounds for j in 1:n, i in 1:m
                Fmat[i, j] = convert(S, Uh[i, j])
            end
        end
    else
        @inbounds for j in 1:n, i in 1:m
            Fmat[i, j] = convert(S, U[i, j])
        end
    end
    LinearAlgebra.LAPACK.geqrf!(Fmat, tau)
    buf = _ensure_buf!(b)

    # Step 1: apply Q = H_1 ... H_n on the right in panels of width p <= c.
    # For each panel j0:j1, H_{j0}...H_{j1} = I - Vpanel * Tpanel * Vpanel'.
    # Thus V[:, j0:m] <- V[:, j0:m] - (V[:, j0:m] * Vpanel) * (Tpanel * Vpanel').
    j0 = 1
    while j0 <= n
        j1 = min(j0 + c - 1, n)
        p = j1 - j0 + 1
        tau_sub = view(tau, j0:j1)
        if !all(iszero, tau_sub)
            len = m - j0 + 1
            Vpanel = reshape(view(vec(cs.Vpanel), 1:(len * p)), len, p)
            fill!(Vpanel, zero(S))
            @inbounds for jj in 1:p
                Vpanel[jj, jj] = one(S)
                for ii in (jj + 1):len
                    Vpanel[ii, jj] = Fmat[j0 + ii - 1, j0 + jj - 1]
                end
            end
            Tpanel = reshape(view(vec(cs.Tpanel), 1:(p * p)), p, p)
            fill!(Tpanel, zero(S))
            @inbounds for jj in 1:p
                tj = tau_sub[jj]
                Tpanel[jj, jj] = tj
                if !iszero(tj) && jj > 1
                    # Forward columnwise compact WY: T[1:jj-1, jj] = -tj * T[1:jj-1, 1:jj-1] * (V[:, 1:jj-1]' * V[:, jj])
                    for ii in 1:(jj - 1)
                        acc = zero(S)
                        for rr in jj:len
                            acc += conj(Vpanel[rr, ii]) * Vpanel[rr, jj]
                        end
                        Tpanel[ii, jj] = -tj * acc
                    end
                    for ii in 1:(jj - 1)
                        s_acc = Tpanel[ii, ii] * Tpanel[ii, jj]
                        for kk in (ii + 1):(jj - 1)
                            s_acc += Tpanel[ii, kk] * Tpanel[kk, jj]
                        end
                        Tpanel[ii, jj] = s_acc
                    end
                end
            end
            TVh = reshape(view(vec(cs.TVh), 1:(p * len)), p, len)
            mul!(TVh, LinearAlgebra.UpperTriangular(Tpanel), Vpanel')
            W = view(buf, :, 1:p)
            ci_lo = fld(j0 - 1, c) + 1
            ci_hi = fld(m - 1, c) + 1
            if is_dev
                dVp, vdU1, vdUv1 = _upload_small_mat!(dUbuf::M, Vpanel)
                for ci in ci_lo:ci_hi
                    ch = @inbounds b.chunks[ci]
                    loc_r, out_r = _chunk_segment(c, ci, size(ch, 2), j0, m)
                    Vc = view(ch, :, loc_r)
                    Vp_c = view(dVp, out_r, :)
                    mul!(W, Vc, Vp_c, one(S), ci == ci_lo ? false : one(S))
                    _release_derived!(ch, Vc)
                end
                _release_small_mat!(dUbuf, dVp, vdU1, vdUv1)
                dTVh, vdU2, vdUv2 = _upload_small_mat!(dUbuf::M, TVh)
                for ci in ci_lo:ci_hi
                    ch = @inbounds b.chunks[ci]
                    loc_r, out_r = _chunk_segment(c, ci, size(ch, 2), j0, m)
                    Vc = view(ch, :, loc_r)
                    TVh_c = view(dTVh, :, out_r)
                    mul!(Vc, W, TVh_c, -one(S), one(S))
                    _release_derived!(dTVh, TVh_c)
                    _release_derived!(ch, Vc)
                end
                _release_small_mat!(dUbuf, dTVh, vdU2, vdUv2)
            else
                for ci in ci_lo:ci_hi
                    ch = @inbounds b.chunks[ci]
                    loc_r, out_r = _chunk_segment(c, ci, size(ch, 2), j0, m)
                    Vc = view(ch, :, loc_r)
                    mul!(W, Vc, view(Vpanel, out_r, :), one(S), ci == ci_lo ? false : one(S))
                    _release_derived!(ch, Vc)
                end
                for ci in ci_lo:ci_hi
                    ch = @inbounds b.chunks[ci]
                    loc_r, out_r = _chunk_segment(c, ci, size(ch, 2), j0, m)
                    Vc = view(ch, :, loc_r)
                    mul!(Vc, W, view(TVh, :, out_r), -one(S), one(S))
                    _release_derived!(ch, Vc)
                end
            end
            _release_derived!(buf, W)
        end
        j0 = j1 + 1
    end

    # Step 2: apply upper-triangular R = triu(Fmat[1:n, 1:n]) in reverse chunk order.
    Rmat = reshape(view(vec(cs.Rmat), 1:(n * n)), n, n)
    @inbounds for j in 1:n
        for i in 1:j
            Rmat[i, j] = Fmat[i, j]
        end
        for i in (j + 1):n
            Rmat[i, j] = zero(S)
        end
    end
    ci_max = fld(n - 1, c) + 1
    if is_dev
        dR, vdUr, vdUvr = _upload_small_mat!(dUbuf::M, Rmat)
        for ci_out in ci_max:-1:1
            ch_out = @inbounds b.chunks[ci_out]
            out_glo = (ci_out - 1) * c + 1
            out_ghi = min(n, out_glo + size(ch_out, 2) - 1)
            w_out = out_ghi - out_glo + 1
            W = view(buf, :, 1:w_out)
            for ci_in in 1:ci_out
                ch_in = @inbounds b.chunks[ci_in]
                in_glo = (ci_in - 1) * c + 1
                in_ghi = min(out_ghi, in_glo + size(ch_in, 2) - 1)
                w_in = in_ghi - in_glo + 1
                Vin = view(ch_in, :, 1:w_in)
                Rblk = view(dR, in_glo:in_ghi, out_glo:out_ghi)
                mul!(W, Vin, Rblk, one(S), ci_in == 1 ? false : one(S))
                _release_derived!(ch_in, Vin)
            end
            Vout = view(ch_out, :, 1:w_out)
            copyto!(Vout, W)
            _release_derived!(ch_out, Vout)
            _release_derived!(buf, W)
        end
        _release_small_mat!(dUbuf, dR, vdUr, vdUvr)
    else
        for ci_out in ci_max:-1:1
            ch_out = @inbounds b.chunks[ci_out]
            out_glo = (ci_out - 1) * c + 1
            out_ghi = min(n, out_glo + size(ch_out, 2) - 1)
            w_out = out_ghi - out_glo + 1
            W = view(buf, :, 1:w_out)
            for ci_in in 1:ci_out
                ch_in = @inbounds b.chunks[ci_in]
                in_glo = (ci_in - 1) * c + 1
                in_ghi = min(out_ghi, in_glo + size(ch_in, 2) - 1)
                w_in = in_ghi - in_glo + 1
                Vin = view(ch_in, :, 1:w_in)
                Rblk = view(Rmat, in_glo:in_ghi, out_glo:out_ghi)
                mul!(W, Vin, Rblk, one(S), ci_in == 1 ? false : one(S))
                _release_derived!(ch_in, Vin)
            end
            Vout = view(ch_out, :, 1:w_out)
            copyto!(Vout, W)
            _release_derived!(ch_out, Vout)
            _release_derived!(buf, W)
        end
    end
    return b
end

function basistransform!(b::StridedBasis{<:Any, S}, U::AbstractMatrix) where {S}
    m, n = size(U)
    m == b.k || throw(DimensionMismatch("size(U, 1) = $m != length(b) = $(b.k)"))
    n <= m || throw(DimensionMismatch("size(U, 2) = $n > size(U, 1) = $m"))
    n == 0 && return b
    if eltype(U) !== S && promote_type(S, eltype(U)) !== S
        return _generic_basistransform!(b, U)
    end
    if _is_chunked(b)
        return _basistransform_chunked!(b, U)
    end
    if eltype(U) !== S
        # Real U on complex basis (e.g. Hermitian Lanczos restarts): convert U into lazy
        # S-typed (maxdim, maxdim) scratch and stay on the BLAS-3 mul! fast path.
        buf = _ensure_buf!(b)
        Vsrc = view(b.data, :, 1:m)
        Bdst = view(buf, :, 1:n)
        dUbuf = _ensure_dUbuf!(b)
        if _is_device_matrix(b.data)
            vdU = vec(dUbuf)
            vdUv = view(vdU, 1:(m * n))
            Us = reshape(vdUv, m, n)
            if !_is_device_matrix(U)
                _copy_host_mat_to_dev!(Us, U, _ensure_hUbuf!(b))
            else
                # Device U with different eltype: broadcast converts on device (no
                # scalar-indexing `copyto!` fallback).
                Us .= U
            end
            mul!(Bdst, Vsrc, Us)
            _release_derived!(vdUv, Us)
            _release_derived!(vdU, vdUv)
            _release_derived!(dUbuf, vdU)
        else
            Us = view(dUbuf, 1:m, 1:n)
            @inbounds for j in 1:n, i in 1:m
                Us[i, j] = convert(S, U[i, j])
            end
            mul!(Bdst, Vsrc, Us)
            _release_derived!(dUbuf, Us)
        end
        Vdst = view(b.data, :, 1:n)
        copyto!(Vdst, Bdst)
        _release_derived!(b.data, Vdst)
        _release_derived!(buf, Bdst)
        _release_derived!(b.data, Vsrc)
        return b
    end
    buf = _ensure_buf!(b)
    Vsrc = view(b.data, :, 1:m)
    Bdst = view(buf, :, 1:n)
    if _is_device_matrix(b.data) && !_is_device_matrix(U)
        dUbuf = _ensure_dUbuf!(b)
        vdU = vec(dUbuf)
        vdUv = view(vdU, 1:(m * n))
        dU = reshape(vdUv, m, n)
        if U isa Matrix{S}
            copyto!(dU, U)
        else
            _copy_host_mat_to_dev!(dU, U, _ensure_hUbuf!(b))
        end
        mul!(Bdst, Vsrc, dU)
        _release_derived!(vdUv, dU)
        _release_derived!(vdU, vdUv)
        _release_derived!(dUbuf, vdU)
    else
        mul!(Bdst, Vsrc, U)
    end
    Vdst = view(b.data, :, 1:n)
    copyto!(Vdst, Bdst)
    _release_derived!(b.data, Vdst)
    _release_derived!(buf, Bdst)
    _release_derived!(b.data, Vsrc)
    # b.k intentionally left equal to m (B-2).
    return b
end

# ==============================================================================
# Givens & Householder right-multiplication (§5.4, R-NUM NB)
# ==============================================================================

# Matches KrylovKit's convention in src/dense/givens.jl (NOT BLAS.rot!):
#   q1' = c * q1 - conj(s) * q2
#   q2' = s * q1 + c * q2
@fastmath function _givens_cols_simd!(q1::AbstractVector, q2::AbstractVector, c, s)
    cs = conj(s)
    @inbounds @simd for i in eachindex(q1, q2)
        a = q1[i]
        b = q2[i]
        q1[i] = c * a - cs * b
        q2[i] = s * a + c * b
    end
    return nothing
end

function LinearAlgebra.rmul!(b::StridedBasis, G::Givens)
    @boundscheck (1 <= G.i1 <= b.k && 1 <= G.i2 <= b.k) || throw(BoundsError(b, (G.i1, G.i2)))
    m1, l1 = _col_chunk_and_loc(b, Int(G.i1))
    m2, l2 = _col_chunk_and_loc(b, Int(G.i2))
    q1 = view(m1, :, l1)
    q2 = view(m2, :, l2)
    c = G.c
    s = G.s
    if !_is_device_matrix(b.data)
        _givens_cols_simd!(q1, q2, c, s)
    else
        # Device-safe out-of-place fused update using length-n scratch `wbuf` (never allocates
        # the full (n, maxdim) `buf` matrix just for a single column).
        tmp = _ensure_wbuf!(b)
        cs = conj(s)
        @. tmp = c * q1 - cs * q2
        @. q2 = s * q1 + c * q2
        copyto!(q1, tmp)
    end
    _release_derived!(m2, q2)
    _release_derived!(m1, q1)
    return b
end

@inline copies_on_push(::Type{<:StridedBasis}) = true

@inline function _release_basis_storage!(b::StridedBasis, data::AbstractMatrix)
    if b.chunk_cols > 0
        for ch in b.chunks
            release!(ch)
        end
        empty!(b.chunks)
    else
        release!(data)
    end
    return nothing
end

@inline function release_basis!(b::StridedBasis)
    # Release only solver-owned backing/scratch buffers, never `b.proto` or `b.weights`.
    b.wbuf !== nothing && release!(b.wbuf)
    b.buf !== nothing && release!(b.buf)
    b.dhbuf !== nothing && release!(b.dhbuf)
    b.dUbuf !== nothing && release!(b.dUbuf)
    _release_basis_storage!(b, b.data)
    b.wbuf = nothing
    b.buf = nothing
    b.dhbuf = nothing
    b.dUbuf = nothing
    b.hUbuf = nothing
    b.cscratch = nothing
    empty!(b.colvecs)
    b.k = 0
    return nothing
end

function LinearAlgebra.rmul!(b::StridedBasis, H::Householder)
    v = H.v
    r = H.r
    β = H.β
    iszero(β) && return b
    length(r) == 0 && return b
    w = zerovector(b[first(r)])
    w = unproject!!(w, b, v, true, false, r)
    rank1update!(b, w, v, -β, true, r)
    return b
end

# ==============================================================================
# Orthogonalization on StridedBasis (§5.4, fused weighted MGS)
# ==============================================================================

@fastmath function _weighted_dot(q::AbstractVector, w::AbstractVector{<:Real}, v::AbstractVector)
    s = zero(promote_type(eltype(q), eltype(w), eltype(v)))
    @inbounds @simd for i in eachindex(q, w, v)
        s += conj(q[i]) * w[i] * v[i]
    end
    return s
end

@fastmath function _axpy_col!(y::AbstractVector, a, x::AbstractVector)
    @inbounds @simd for i in eachindex(y, x)
        y[i] += a * x[i]
    end
    return y
end

function _mgs_pass!(
        vflat::AbstractVector, b::StridedBasis{<:Any, S}, x::AbstractVector,
        accumulate::Bool
    ) where {S}
    k = b.k
    k == 0 && return x
    w = b.weights
    if w === nothing
        @inbounds for j in 1:k
            mat, loc = _col_chunk_and_loc(b, j)
            qj = view(mat, :, loc)
            s = dot(qj, vflat)
            if !_is_device_matrix(b.data)
                _axpy_col!(vflat, -s, qj)
            else
                axpy!(-s, qj, vflat)
            end
            _release_derived!(mat, qj)
            x[j] = accumulate ? x[j] + s : s
        end
    elseif !_is_device_matrix(b.data)
        # Fused single-pass weighted MGS on CPU (no wbuf traffic — R-NUM NB).
        @inbounds for j in 1:k
            mat, loc = _col_chunk_and_loc(b, j)
            qj = view(mat, :, loc)
            s = _weighted_dot(qj, w, vflat)
            _axpy_col!(vflat, -s, qj)
            _release_derived!(mat, qj)
            x[j] = accumulate ? x[j] + s : s
        end
    else
        # Device weighted MGS using wbuf (no scalar indexing).
        wb = _ensure_wbuf!(b)
        @inbounds for j in 1:k
            mat, loc = _col_chunk_and_loc(b, j)
            qj = view(mat, :, loc)
            wb .= w .* vflat
            s = dot(qj, wb)
            axpy!(-s, qj, vflat)
            _release_derived!(mat, qj)
            x[j] = accumulate ? x[j] + s : s
        end
    end
    return x
end

function _cgs_pass!(
        v, b::StridedBasis{<:Any, S}, s::AbstractVector
    ) where {S}
    k = b.k
    k == 0 && return v, s
    s = project!!(s, b, v, true, false)
    v = unproject!!(v, b, s, -one(S), true)
    return v, s
end

function _weighted_norm(b::StridedBasis, v)
    fv = flatstorage(v)
    if b.weights === nothing
        nr = norm(fv)
    elseif !_is_device_matrix(b.data)
        nr = sqrt(max(zero(real(eltype(fv))), real(_weighted_dot(fv, b.weights, fv))))
    else
        wb = _ensure_wbuf!(b)
        wb .= b.weights .* fv
        nr = sqrt(max(zero(real(eltype(fv))), real(dot(fv, wb))))
    end
    _release_derived!(v, fv)
    return nr
end

function orthogonalize!!(v::T, b::StridedBasis{T}, alg::Orthogonalizer) where {T}
    S = promote_type(scalartype(v), scalartype(T))
    c = Vector{S}(undef, length(b))
    return orthogonalize!!(v, b, c, alg)
end

function orthogonalize!!(
        v::T, b::StridedBasis{T, S}, x::AbstractVector, ::ClassicalGramSchmidt
    ) where {T, S}
    k = b.k
    length(x) == k || throw(DimensionMismatch())
    k == 0 && return (v, x)
    v, x = _cgs_pass!(v, b, x)
    return (v, x)
end

function reorthogonalize!!(
        v::T, b::StridedBasis{T, S}, x::AbstractVector, ::ClassicalGramSchmidt
    ) where {T, S}
    k = b.k
    length(x) == k || throw(DimensionMismatch())
    k == 0 && return (v, x)
    fv = flatstorage(v)
    hasflat = fv !== nothing && flatcompatible(b.proto, v)
    _release_derived!(v, fv)
    if eltype(x) === S && !_is_device_vector(x) && hasflat
        s = view(b.hbuf, 1:k)
        v, s = _cgs_pass!(v, b, s)
        x .+= s
    elseif eltype(x) === S && _is_device_vector(x) && hasflat
        # Same-device coefficient vector (rare): avoid host hbuf mismatch.
        s = similar(x)
        v, s = _cgs_pass!(v, b, s)
        x .+= s
    else
        s = similar(x)
        s = project!!(s, b, v)
        v = unproject!!(v, b, s, -1, 1)
        x .+= s
    end
    return (v, x)
end

function orthogonalize!!(
        v::T, b::StridedBasis{T}, x::AbstractVector, ::ClassicalGramSchmidt2
    ) where {T}
    (v, x) = orthogonalize!!(v, b, x, ClassicalGramSchmidt())
    return reorthogonalize!!(v, b, x, ClassicalGramSchmidt())
end

function orthogonalize!!(
        v::T, b::StridedBasis{T}, x::AbstractVector, alg::ClassicalGramSchmidtIR
    ) where {T}
    fv = flatstorage(v)
    hasflat = fv !== nothing && flatcompatible(b.proto, v)
    _release_derived!(v, fv)
    nold = hasflat ? _weighted_norm(b, v) : norm(v)
    (v, x) = orthogonalize!!(v, b, x, ClassicalGramSchmidt())
    nnew = hasflat ? _weighted_norm(b, v) : norm(v)
    while eps(one(nnew)) < nnew < alg.η * nold
        nold = nnew
        (v, x) = reorthogonalize!!(v, b, x, ClassicalGramSchmidt())
        nnew = hasflat ? _weighted_norm(b, v) : norm(v)
    end
    return (v, x)
end

function orthogonalize!!(
        v::T, b::StridedBasis{T, S}, x::AbstractVector, ::ModifiedGramSchmidt
    ) where {T, S}
    k = b.k
    length(x) == k || throw(DimensionMismatch())
    k == 0 && return (v, x)
    fv = flatstorage(v)
    if eltype(x) === S && !_is_device_vector(x) && fv !== nothing && flatcompatible(b.proto, v)
        _mgs_pass!(fv, b, x, false)
        _release_derived!(v, fv)
        return (v, x)
    end
    _release_derived!(v, fv)
    for (i, q) in enumerate(b)
        s = inner(q, v)
        v = add!!(v, q, -s)
        x[i] = s
    end
    return (v, x)
end

function reorthogonalize!!(
        v::T, b::StridedBasis{T, S}, x::AbstractVector, ::ModifiedGramSchmidt
    ) where {T, S}
    k = b.k
    length(x) == k || throw(DimensionMismatch())
    k == 0 && return (v, x)
    fv = flatstorage(v)
    if eltype(x) === S && !_is_device_vector(x) && fv !== nothing && flatcompatible(b.proto, v)
        _mgs_pass!(fv, b, x, true)
        _release_derived!(v, fv)
        return (v, x)
    end
    _release_derived!(v, fv)
    for (i, q) in enumerate(b)
        s = inner(q, v)
        v = add!!(v, q, -s)
        x[i] += s
    end
    return (v, x)
end

function orthogonalize!!(
        v::T, b::StridedBasis{T}, x::AbstractVector, ::ModifiedGramSchmidt2
    ) where {T}
    (v, x) = orthogonalize!!(v, b, x, ModifiedGramSchmidt())
    return reorthogonalize!!(v, b, x, ModifiedGramSchmidt())
end

function orthogonalize!!(
        v::T, b::StridedBasis{T}, x::AbstractVector, alg::ModifiedGramSchmidtIR
    ) where {T}
    fv = flatstorage(v)
    hasflat = fv !== nothing && flatcompatible(b.proto, v)
    _release_derived!(v, fv)
    nold = hasflat ? _weighted_norm(b, v) : norm(v)
    (v, x) = orthogonalize!!(v, b, x, ModifiedGramSchmidt())
    nnew = hasflat ? _weighted_norm(b, v) : norm(v)
    while eps(one(nnew)) < nnew < alg.η * nold
        nold = nnew
        (v, x) = reorthogonalize!!(v, b, x, ModifiedGramSchmidt())
        nnew = hasflat ? _weighted_norm(b, v) : norm(v)
    end
    return (v, x)
end

# ==============================================================================
# Block reorthogonalization (local scratch — R-MEM6, R-NUM NB)
# ==============================================================================

"""
    block_reorthogonalize!(R::Block{T}, V::StridedBasis{T}) -> R

Orthogonalize every vector in block `R` against `V` using BLAS-3 GEMM with local scratch
matrices `(n, p)` and `(k, p)` when all vectors in `R` are `flatcompatible` with `V.proto`.
Falls back to the generic element-by-element MGS loop otherwise.
"""
function block_reorthogonalize!(R::Block{T}, V::StridedBasis{T, S}) where {T, S}
    k = V.k
    p = length(R)
    (k == 0 || p == 0) && return R
    if !all(r -> flatcompatible(V.proto, r), R.vec)
        for i in 1:p
            for q in V
                R[i], _ = orthogonalize!!(R[i], q, ModifiedGramSchmidt())
            end
        end
        return R
    end
    n = size(V.data, 1)
    Rm = similar(V.data, S, n, p)
    @inbounds for j in 1:p
        rj = R[j]
        frj = flatstorage(rj)
        dst = view(Rm, :, j)
        copyto!(dst, frj)
        _release_derived!(Rm, dst)
        _release_derived!(rj, frj)
    end
    H = similar(V.data, S, k, p)
    if _is_chunked(V)
        c = V.chunk_cols
        ci_hi = fld(k - 1, c) + 1
        target = if V.weights === nothing
            Rm
        else
            WRm = similar(V.data, S, n, p)
            WRm .= V.weights .* Rm
            WRm
        end
        for ci in 1:ci_hi
            ch = @inbounds V.chunks[ci]
            g_lo = (ci - 1) * c + 1
            g_hi = min(k, g_lo + size(ch, 2) - 1)
            w_c = g_hi - g_lo + 1
            Vc = view(ch, :, 1:w_c)
            Hc = view(H, g_lo:g_hi, :)
            mul!(Hc, Vc', target)
            _release_derived!(ch, Vc)
        end
        V.weights !== nothing && release!(target)
        for ci in 1:ci_hi
            ch = @inbounds V.chunks[ci]
            g_lo = (ci - 1) * c + 1
            g_hi = min(k, g_lo + size(ch, 2) - 1)
            w_c = g_hi - g_lo + 1
            Vc = view(ch, :, 1:w_c)
            Hc = view(H, g_lo:g_hi, :)
            mul!(Rm, Vc, Hc, -one(S), one(S))
            _release_derived!(ch, Vc)
        end
    else
        Vk = view(V.data, :, 1:k)
        if V.weights === nothing
            mul!(H, Vk', Rm)
            mul!(Rm, Vk, H, -one(S), one(S))
        else
            WRm = similar(V.data, S, n, p)
            WRm .= V.weights .* Rm
            mul!(H, Vk', WRm)
            mul!(Rm, Vk, H, -one(S), one(S))
            release!(WRm)
        end
        _release_derived!(V.data, Vk)
    end
    release!(H)
    @inbounds for j in 1:p
        rj = R[j]
        frj = flatstorage(rj)
        src = view(Rm, :, j)
        copyto!(frj, src)
        _release_derived!(Rm, src)
        _release_derived!(rj, frj)
    end
    release!(Rm)
    return R
end
