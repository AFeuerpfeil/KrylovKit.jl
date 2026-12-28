module KrylovKitCUDAExt

using CUDA: CUDA, CuArray, CuVector, CuMatrix
using KrylovKit: KrylovKit
using LinearAlgebra: LinearAlgebra, mul!

# -----------------------------------------------------------------------------
# CUDA / GPUArrays internal-layout compatibility shim
# -----------------------------------------------------------------------------
# Public `CUDA` / `GPUArrays` APIs do not expose refcount, byte offset, or
# backing-buffer capacity needed to safely distinguish an owned full-span
# `CuArray` from a derived/aliased view (`view(M, :, 1)`, `vec`, `reshape`).
# All private `CuArray` / `DataRef` field accesses are centralized here and
# validated loudly at test time (`test/gpu/strided_basis_cuda.jl`).
#
# Tested against CUDA 6.4.2–6.6.0 (GPUArrays 11.5–12.5).
# If a future CUDA/GPUArrays release renames or removes these fields, these
# helpers throw a descriptive `ErrorException` rather than silently mis-freeing
# or leaking VRAM.

function _check_cuarray_layout_error(msg::AbstractString)
    throw(
        ErrorException(
            "KrylovKitCUDAExt: incompatible CUDA/GPUArrays internal layout ($msg). " *
                "Installed CUDA=$(Base.pkgversion(CUDA)). Update the compat shim in ext/KrylovKitCUDAExt.jl."
        )
    )
end

@inline function _cu_storage(x::CuArray)
    hasfield(typeof(x), :data) || _check_cuarray_layout_error("CuArray missing :data field")
    return getfield(x, :data)
end

@inline function _cu_offset(x::CuArray)::Int
    hasfield(typeof(x), :offset) || _check_cuarray_layout_error("CuArray missing :offset field")
    return getfield(x, :offset)::Int
end

@inline function _cu_maxsize(x::CuArray)::Int
    hasfield(typeof(x), :maxsize) || _check_cuarray_layout_error("CuArray missing :maxsize field")
    return getfield(x, :maxsize)::Int
end

@inline function _cu_refcell(x::CuArray)
    d = _cu_storage(x)
    hasfield(typeof(d), :rc) || _check_cuarray_layout_error("DataRef missing :rc field")
    return getfield(d, :rc)
end

@inline function _cu_refcount(x::CuArray)::Int
    rc = _cu_refcell(x)
    hasfield(typeof(rc), :count) || _check_cuarray_layout_error("RefCounted missing :count field")
    return getfield(rc, :count)[]::Int
end

@inline function _cu_same_storage(a::CuArray, b::CuArray)::Bool
    return _cu_refcell(a) === _cu_refcell(b)
end

@inline function _cu_is_owned_fullspan(x::CuArray)::Bool
    return sizeof(x) > 0 &&
        _cu_offset(x) == 0 &&
        sizeof(x) == _cu_maxsize(x) &&
        _cu_refcount(x) == 1
end

# Device detection: strictly public CUDA API only (compat CUDA = "6"; 5.x untested/dropped).
KrylovKit._is_device_array(::CuArray) = true
KrylovKit._is_device_matrix(::CuMatrix) = true
KrylovKit._is_device_matrix_type(::Type{<:CuMatrix}) = true
KrylovKit._is_device_vector(::CuVector) = true

# Opt-in flat-storage traits for CuArray / CuVector.
KrylovKit.flatstorage(x::CuArray{<:Number}) = vec(x)
KrylovKit.flatstorage(x::CuVector{<:Number}) = x

function KrylovKit.wrapflat(proto::CuVector{S}, col::CuVector{S}) where {S <: Number}
    length(col) == length(proto) ||
        throw(DimensionMismatch("column length $(length(col)) != prototype length $(length(proto))"))
    return col
end

function KrylovKit.wrapflat(proto::CuArray{S, N}, col::CuVector{S}) where {S <: Number, N}
    length(col) == length(proto) ||
        throw(DimensionMismatch("column length $(length(col)) != prototype length $(length(proto))"))
    return N == 1 ? col : reshape(col, size(proto))
end

function KrylovKit.wrapflat(proto::CuVector{S}, col::SubArray{S, 1, <:CuMatrix{S}}) where {S <: Number}
    length(col) == length(proto) ||
        throw(DimensionMismatch("column length $(length(col)) != prototype length $(length(proto))"))
    return vec(view(parent(col), col.indices...))
end

function KrylovKit.wrapflat(proto::CuArray{S, N}, col::SubArray{S, 1, <:CuMatrix{S}}) where {S <: Number, N}
    length(col) == length(proto) ||
        throw(DimensionMismatch("column length $(length(col)) != prototype length $(length(proto))"))
    # view(CuMatrix, :, j) produces a CuVector (GPUArrays.derive), not typically a SubArray;
    # re-view if a SubArray is passed explicitly.
    v = vec(view(parent(col), col.indices...))
    return N == 1 ? v : reshape(v, size(proto))
end

KrylovKit.innerweights(::CuArray) = nothing

function KrylovKit.flatalloc(proto::CuArray{S}, maxdim::Int) where {S <: Number}
    return CuMatrix{S}(undef, length(proto), maxdim)
end

function _free_owned_cuarray!(x::CuArray)
    # Column 1 of a StridedBasis matrix, zero-length views, and full-span derived views
    # (vec/reshape/reinterpret) can also have `offset == 0` while sharing `DataRef`
    # with another live CuArray. Only free when `x` is non-empty, starts at offset 0,
    # spans the entire backing buffer, and is the sole owner (`rc == 1`).
    if _cu_is_owned_fullspan(x)
        CUDA.unsafe_free!(x)
    end
    return nothing
end

"""
    release_scratch!(b::KrylovKit.StridedBasis)

Clear lazily allocated device scratch buffers (`wbuf`, `buf`, `dhbuf`, `dUbuf`) and the host
`U` staging matrix (`hUbuf`) on a `StridedBasis` so memory can be reclaimed (GPU memory by the
CUDA allocator) without freeing `b.data`.

Access this extension helper via `Base.get_extension`:
```julia
ext = Base.get_extension(KrylovKit, :KrylovKitCUDAExt)
ext !== nothing && ext.release_scratch!(b)
```
"""
function release_scratch!(b::KrylovKit.StridedBasis)
    b.wbuf isa CuArray && _free_owned_cuarray!(b.wbuf)
    b.buf isa CuArray && _free_owned_cuarray!(b.buf)
    b.dhbuf isa CuArray && _free_owned_cuarray!(b.dhbuf)
    b.dUbuf isa CuArray && _free_owned_cuarray!(b.dUbuf)
    b.wbuf = nothing
    b.buf = nothing
    b.dhbuf = nothing
    b.dUbuf = nothing
    b.hUbuf = nothing
    b.cscratch = nothing
    return b
end

function KrylovKit.release!(x::CuArray)
    _free_owned_cuarray!(x)
    return nothing
end

KrylovKit._releases_storage(::CuArray) = true

"""
    KrylovKit._release_colview!(cv::CuArray)

Internal hook to release a derived `CuArray` column view via `CUDA.unsafe_free!(cv)` when
`sizeof(cv) > 0`.

Call ONLY from `_release_basis_storage!` after filtering `c.data.rc === d_rc` (so foreign
views are never freed). Do not call directly on borrowed, returned, or unverified `CuArray`
instances.
"""
function KrylovKit._release_colview!(cv::CuArray)
    sizeof(cv) > 0 && CUDA.unsafe_free!(cv)
    return nothing
end

"""
    KrylovKit._release_derived!(parent::CuArray, child::CuArray)

Release `child` only when it is a distinct, non-empty derived view sharing `parent`'s
`DataRef` (`child.data.rc === parent.data.rc`). Wrapper parents (non-`CuArray`, such as
`CuTensorMap` or structs owning a `CuVector` field) fall through to the core no-op so
owned storage is never freed.
"""
function KrylovKit._release_derived!(parent::CuArray, child::CuArray)
    if child !== parent && sizeof(child) > 0 && _cu_same_storage(child, parent)
        CUDA.unsafe_free!(child)
    end
    return nothing
end

function _release_matrix_colviews!(data::CuMatrix, colvecs, lo::Int, hi::Int)
    @inbounds for i in lo:hi
        c = colvecs[i]
        if c isa CuArray
            _cu_same_storage(c, data) && KrylovKit._release_colview!(c)
        else
            KrylovKit._release_colview!(c)
        end
    end
    _free_owned_cuarray!(data)
    return nothing
end

function KrylovKit._release_basis_storage!(b::KrylovKit.StridedBasis, data::CuMatrix)
    # `b.colvecs` holds derived views sharing each backing matrix's `DataRef`, keeping
    # `rc == 1 + ncols`. Freeing the matrix alone only decrements `rc` by 1 and leaks the
    # DeviceMemory until GC! Free each owned column view via `_release_colview!` first
    # (allowing wrapped types such as CuTensorMap to release their inner view), then free
    # the backing matrix itself once `rc` drops to 1. Dispatched on `data::CuMatrix` rather
    # than a UnionAll `StridedBasis` signature to avoid subtyping traps against core `release_basis!`.
    if b.chunk_cols > 0
        c = b.chunk_cols
        ncv = length(b.colvecs)
        for ci in eachindex(b.chunks)
            ch = @inbounds b.chunks[ci]
            lo = (ci - 1) * c + 1
            hi = min(ncv, lo + size(ch, 2) - 1)
            _release_matrix_colviews!(ch, b.colvecs, lo, hi)
        end
        empty!(b.chunks)
        _free_owned_cuarray!(data)
    else
        _release_matrix_colviews!(data, b.colvecs, 1, length(b.colvecs))
    end
    return nothing
end

end # module KrylovKitCUDAExt
