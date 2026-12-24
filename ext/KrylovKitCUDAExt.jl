module KrylovKitCUDAExt

using CUDA: CUDA, CuArray, CuVector, CuMatrix
using KrylovKit: KrylovKit
using LinearAlgebra: LinearAlgebra, mul!

# Device detection: strictly public CUDA API only (compat CUDA = "5, 6").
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
    b.wbuf = nothing
    b.buf = nothing
    b.dhbuf = nothing
    b.dUbuf = nothing
    b.hUbuf = nothing
    return b
end

end # module KrylovKitCUDAExt
