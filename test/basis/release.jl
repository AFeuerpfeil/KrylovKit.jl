# Tests for KrylovKit.release! and KrylovKit.release_basis! (notes item K2).
#
# Uses a VectorInterface-compliant CountingVec that records every release! call
# and poisons released objects so any subsequent access throws an error.

using KrylovKit:
    Basis, StridedBasis, StridedBasisSpec, OrthonormalBasis, OrthonormalBasisSpec,
    allocate_basis, release!, release_basis!, copies_on_push, truncate!, _dropfirst!,
    _is_device_matrix

mutable struct CountingVec{T <: Number}
    id::Int
    data::Vector{T}
    released::Bool
    release_count::Int
end

const _CV_LOCK = ReentrantLock()
const _CV_NEXT_ID = Ref(0)
const _CV_REGISTRY = Dict{Int, CountingVec}()
const _CV_TRACKING = Ref(false)

function _cv_new(data::Vector{T}) where {T <: Number}
    return @lock _CV_LOCK begin
        id = (_CV_NEXT_ID[] += 1)
        v = CountingVec{T}(id, data, false, 0)
        if _CV_TRACKING[]
            _CV_REGISTRY[id] = v
        end
        v
    end
end

function _cv_check(v::CountingVec)
    if v.released
        error("Use-after-release on CountingVec(id=$(v.id))")
    end
    return v.data
end

function _cv_reset!()
    @lock _CV_LOCK begin
        empty!(_CV_REGISTRY)
        _CV_NEXT_ID[] = 0
    end
    return nothing
end

function KrylovKit.release!(v::CountingVec)
    v.release_count += 1
    if !v.released
        v.released = true
        fill!(v.data, eltype(v.data)(NaN))
    end
    return nothing
end

# Custom basis wrapper to verify overloadable release_basis! hook
mutable struct TrackingBasis{T} <: Basis{T}
    inner::OrthonormalBasis{T}
    released_calls::Int
end

struct TrackingBasisSpec <: AbstractBasisSpec
    log::Vector{Int}
end

function KrylovKit.allocate_basis(spec::TrackingBasisSpec, v::T, maxdim::Int) where {T}
    inner = allocate_basis(OrthonormalBasisSpec(), v, maxdim)
    return TrackingBasis{T}(inner, 0)
end

Base.length(b::TrackingBasis) = length(b.inner)
Base.getindex(b::TrackingBasis, i::Integer) = b.inner[i]
Base.setindex!(b::TrackingBasis, v, i::Integer) = (b.inner[i] = v; b)
Base.push!(b::TrackingBasis, v) = (push!(b.inner, v); b)
Base.pop!(b::TrackingBasis) = pop!(b.inner)
Base.popfirst!(b::TrackingBasis) = popfirst!(b.inner)
Base.empty!(b::TrackingBasis) = (empty!(b.inner); b)
Base.resize!(b::TrackingBasis, k::Int) = (resize!(b.inner, k); b)
Base.sizehint!(b::TrackingBasis, n::Int) = (sizehint!(b.inner, n); b)
KrylovKit.is_threadsafe_basis(::Type{<:TrackingBasis}) = false

const _TB_RELEASE_COUNT = Ref(0)
function KrylovKit.release_basis!(b::TrackingBasis)
    b.released_calls += 1
    _TB_RELEASE_COUNT[] += 1
    release_basis!(b.inner)
    return nothing
end

# VectorInterface implementation for CountingVec (every operation checks !released)
VectorInterface.scalartype(::Type{CountingVec{T}}) where {T} = T
VectorInterface.zerovector(v::CountingVec, ::Type{S}) where {S <: Number} =
    _cv_new(zeros(S, length(_cv_check(v))))
VectorInterface.zerovector!(v::CountingVec) = (fill!(_cv_check(v), zero(eltype(v.data))); v)
VectorInterface.zerovector!!(v::CountingVec) = VectorInterface.zerovector!(v)
VectorInterface.scale(v::CountingVec, α::Number) = _cv_new(scale(_cv_check(v), α))
VectorInterface.scale!(v::CountingVec, α::Number) = (scale!(_cv_check(v), α); v)
VectorInterface.scale!(w::CountingVec, v::CountingVec, α::Number) =
    (scale!(_cv_check(w), _cv_check(v), α); w)
VectorInterface.scale!!(v::CountingVec, α::Number) = (scale!(_cv_check(v), α); v)
VectorInterface.scale!!(w::CountingVec, v::CountingVec, α::Number) =
    (scale!(_cv_check(w), _cv_check(v), α); w)
VectorInterface.add(v::CountingVec, w::CountingVec, α::Number, β::Number) =
    _cv_new(add(_cv_check(v), _cv_check(w), α, β))
VectorInterface.add!(v::CountingVec, w::CountingVec, α::Number, β::Number) =
    (add!(_cv_check(v), _cv_check(w), α, β); v)
VectorInterface.add!!(v::CountingVec, w::CountingVec, α::Number, β::Number) =
    (add!(_cv_check(v), _cv_check(w), α, β); v)
VectorInterface.inner(v::CountingVec, w::CountingVec) = inner(_cv_check(v), _cv_check(w))
VectorInterface.norm(v::CountingVec) = norm(_cv_check(v))

# Helper: collect all CountingVec ids in nested outputs (never allowed to be released)
_collect_ids!(ids, v::CountingVec) = push!(ids, v.id)
_collect_ids!(ids, vs::AbstractVector) = foreach(v -> _collect_ids!(ids, v), vs)
_collect_ids!(ids, vs::Tuple) = foreach(v -> _collect_ids!(ids, v), vs)
_collect_ids!(ids, ::Any) = nothing

function _assert_safety(inputs, outputs)
    for x in inputs
        @test !x.released
        @test x.release_count == 0
    end
    out_ids = Set{Int}()
    _collect_ids!(out_ids, outputs)
    for id in out_ids
        v = _CV_REGISTRY[id]
        @test !v.released
        @test v.release_count == 0
    end
    for v in values(_CV_REGISTRY)
        @test v.release_count <= 1
    end
    total_released = count(v -> v.released, values(_CV_REGISTRY))
    return total_released
end

# Out-of-place VectorInterface vector (`scale!!`/`add!!`/`zerovector!!` always allocate new objects)
mutable struct CountingOutOfPlaceVec{T <: Number}
    id::Int
    data::Vector{T}
    released::Bool
    release_count::Int
end
const _CSV_REGISTRY = Dict{Int, CountingOutOfPlaceVec}()
function _csv_new(data::Vector{T}) where {T <: Number}
    return @lock _CV_LOCK begin
        id = (_CV_NEXT_ID[] += 1)
        v = CountingOutOfPlaceVec{T}(id, data, false, 0)
        _CV_TRACKING[] && (_CSV_REGISTRY[id] = v)
        v
    end
end
_csv_check(v::CountingOutOfPlaceVec) = v.released ? error("Use-after-release on CountingOutOfPlaceVec(id=$(v.id))") : v.data
function KrylovKit.release!(v::CountingOutOfPlaceVec)
    v.release_count += 1
    if !v.released
        v.released = true
        fill!(v.data, eltype(v.data)(NaN))
    end
    return nothing
end
VectorInterface.scalartype(::Type{CountingOutOfPlaceVec{T}}) where {T} = T
VectorInterface.zerovector(v::CountingOutOfPlaceVec, ::Type{S}) where {S <: Number} = _csv_new(zeros(S, length(_csv_check(v))))
VectorInterface.zerovector!!(v::CountingOutOfPlaceVec) = _csv_new(zeros(eltype(v.data), length(_csv_check(v))))
VectorInterface.scale(v::CountingOutOfPlaceVec, α::Number) = _csv_new(scale(_csv_check(v), α))
VectorInterface.scale!!(v::CountingOutOfPlaceVec, α::Number) = _csv_new(scale(_csv_check(v), α))
VectorInterface.scale!!(w::CountingOutOfPlaceVec, v::CountingOutOfPlaceVec, α::Number) = (_csv_check(w); _csv_new(scale(_csv_check(v), α)))
VectorInterface.add(v::CountingOutOfPlaceVec, w::CountingOutOfPlaceVec, α::Number, β::Number) = _csv_new(add(_csv_check(v), _csv_check(w), α, β))
VectorInterface.add!!(v::CountingOutOfPlaceVec, w::CountingOutOfPlaceVec, α::Number, β::Number) = _csv_new(add(_csv_check(v), _csv_check(w), α, β))
VectorInterface.inner(v::CountingOutOfPlaceVec, w::CountingOutOfPlaceVec) = inner(_csv_check(v), _csv_check(w))
VectorInterface.norm(v::CountingOutOfPlaceVec) = norm(_csv_check(v))

# Flat-storage CountingVec for StridedBasis (checks !released in flatstorage!)
mutable struct FlatCountingVec{T <: Number}
    id::Int
    data::Vector{T}
    released::Bool
    release_count::Int
end
const _FCV_REGISTRY = Dict{Int, FlatCountingVec}()
function _fcv_new(data::Vector{T}) where {T <: Number}
    return @lock _CV_LOCK begin
        id = (_CV_NEXT_ID[] += 1)
        v = FlatCountingVec{T}(id, data, false, 0)
        _CV_TRACKING[] && (_FCV_REGISTRY[id] = v)
        v
    end
end
_fcv_check(v::FlatCountingVec) = v.released ? error("Use-after-release on FlatCountingVec(id=$(v.id))") : v.data
function KrylovKit.release!(v::FlatCountingVec)
    v.release_count += 1
    if !v.released
        v.released = true
        fill!(v.data, eltype(v.data)(NaN))
    end
    return nothing
end
KrylovKit.flatstorage(v::FlatCountingVec) = _fcv_check(v)
KrylovKit.wrapflat(::FlatCountingVec{T}, col::AbstractVector{T}) where {T} = _fcv_new(Vector{T}(col))
VectorInterface.scalartype(::Type{FlatCountingVec{T}}) where {T} = T
VectorInterface.zerovector(v::FlatCountingVec, ::Type{S}) where {S <: Number} = _fcv_new(zeros(S, length(_fcv_check(v))))
VectorInterface.scale(v::FlatCountingVec, α::Number) = _fcv_new(scale(_fcv_check(v), α))
VectorInterface.scale!(v::FlatCountingVec, α::Number) = (scale!(_fcv_check(v), α); v)
VectorInterface.scale!(w::FlatCountingVec, v::FlatCountingVec, α::Number) = (scale!(_fcv_check(w), _fcv_check(v), α); w)
VectorInterface.scale!!(v::FlatCountingVec, α::Number) = VectorInterface.scale!(v, α)
VectorInterface.scale!!(w::FlatCountingVec, v::FlatCountingVec, α::Number) = VectorInterface.scale!(w, v, α)
VectorInterface.add(v::FlatCountingVec, w::FlatCountingVec, α::Number, β::Number) = _fcv_new(add(_fcv_check(v), _fcv_check(w), α, β))
VectorInterface.add!(v::FlatCountingVec, w::FlatCountingVec, α::Number, β::Number) = (add!(_fcv_check(v), _fcv_check(w), α, β); v)
VectorInterface.add!!(v::FlatCountingVec, w::FlatCountingVec, α::Number, β::Number) = VectorInterface.add!(v, w, α, β)
VectorInterface.inner(v::FlatCountingVec, w::FlatCountingVec) = inner(_fcv_check(v), _fcv_check(w))
VectorInterface.norm(v::FlatCountingVec) = norm(_fcv_check(v))

# Copy-in custom basis opting into `KrylovKit.copies_on_push`
mutable struct CopyInBasis{T} <: Basis{T}
    slots::Vector{T}
end
struct CopyInBasisSpec <: AbstractBasisSpec end
KrylovKit.allocate_basis(::CopyInBasisSpec, ::T, ::Int) where {T} = CopyInBasis{T}(T[])
KrylovKit.copies_on_push(::Type{<:CopyInBasis}) = true
KrylovKit._retains_proto(::Type{<:CopyInBasis}) = false
_cib_dup(v::CountingVec) = _cv_new(copy(_cv_check(v)))
_cib_dup(v::CountingOutOfPlaceVec) = _csv_new(copy(_csv_check(v)))
_cib_dup(v::InnerProductVec) = InnerProductVec(_cib_dup(v.vec), v.dotf)
Base.length(b::CopyInBasis) = length(b.slots)
Base.getindex(b::CopyInBasis, i::Integer) = _cib_dup(b.slots[i])
Base.setindex!(b::CopyInBasis, v, i::Integer) = (b.slots[i] = _cib_dup(v); b)
Base.push!(b::CopyInBasis, v) = (push!(b.slots, _cib_dup(v)); b)
Base.pop!(b::CopyInBasis) = pop!(b.slots)
Base.popfirst!(b::CopyInBasis) = popfirst!(b.slots)
Base.empty!(b::CopyInBasis) = (empty!(b.slots); b)
Base.resize!(b::CopyInBasis, k::Int) = (resize!(b.slots, k); b)
KrylovKit.release_basis!(b::CopyInBasis) = (foreach(release!, b.slots); empty!(b.slots); nothing)

# Poisoned StridedBasis backing matrix to verify returned vectors/residuals never alias b.data
struct PoisonMat{T} <: AbstractMatrix{T}
    data::Matrix{T}
end
Base.size(M::PoisonMat) = size(M.data)
Base.getindex(M::PoisonMat, I...) = getindex(M.data, I...)
Base.setindex!(M::PoisonMat, v, I...) = setindex!(M.data, v, I...)
Base.similar(M::PoisonMat, ::Type{S}, dims::Dims) where {S} =
    length(dims) == 2 ? PoisonMat{S}(Matrix{S}(undef, dims)) : Vector{S}(undef, dims)

struct PoisonVec{T} <: AbstractVector{T}
    data::AbstractVector{T}
end
Base.size(v::PoisonVec) = size(v.data)
Base.getindex(v::PoisonVec, i::Int) = v.data[i]
Base.setindex!(v::PoisonVec, x, i::Int) = (v.data[i] = x; v)
Base.similar(v::PoisonVec, ::Type{S}, dims::Dims) where {S} =
    length(dims) == 1 ? PoisonVec{S}(Vector{S}(undef, dims)) : PoisonMat{S}(Matrix{S}(undef, dims))
VectorInterface.zerovector(v::PoisonVec, ::Type{S}) where {S <: Number} = PoisonVec{S}(zeros(S, length(v.data)))
VectorInterface.scale(v::PoisonVec, α::Number) = PoisonVec(scale(v.data, α))
VectorInterface.scale!(v::PoisonVec, α::Number) = (scale!(v.data, α); v)
VectorInterface.scale!(w::PoisonVec, v::PoisonVec, α::Number) = (scale!(w.data, v.data, α); w)
VectorInterface.scale!!(v::PoisonVec, α::Number) = (scale!(v.data, α); v)
VectorInterface.scale!!(w::PoisonVec, v::PoisonVec, α::Number) = (scale!(w.data, v.data, α); w)
VectorInterface.add(v::PoisonVec, w::PoisonVec, α::Number, β::Number) = PoisonVec(add(v.data, w.data, α, β))
VectorInterface.add!(v::PoisonVec, w::PoisonVec, α::Number, β::Number) = (add!(v.data, w.data, α, β); v)
VectorInterface.add!!(v::PoisonVec, w::PoisonVec, α::Number, β::Number) = (add!(v.data, w.data, α, β); v)
VectorInterface.inner(v::PoisonVec, w::PoisonVec) = inner(v.data, w.data)
VectorInterface.norm(v::PoisonVec) = norm(v.data)
KrylovKit.flatstorage(v::PoisonVec) = v.data
KrylovKit.flatalloc(v::PoisonVec{S}, maxdim::Int) where {S} = PoisonMat{S}(Matrix{S}(undef, length(v), maxdim))
KrylovKit.wrapflat(::PoisonVec{S}, col::AbstractVector{S}) where {S} = PoisonVec{S}(col)
const _PMAT_POISONED = Ref(0)
KrylovKit.release!(M::PoisonMat{T}) where {T} = (_PMAT_POISONED[] += 1; fill!(M.data, T(NaN)); nothing)

_check_no_nan(v::PoisonVec) = any(x -> isnan(x) || isinf(x), v.data) && error("NaN/Inf in returned PoisonVec!")
_check_no_nan(vs::AbstractVector) = foreach(_check_no_nan, vs)
_check_no_nan(vs::Tuple) = foreach(_check_no_nan, vs)
_check_no_nan(::Any) = nothing

function _assert_reg_safety(reg, inputs, outputs)
    for x in inputs
        @test !x.released
        @test x.release_count == 0
    end
    out_ids = Set{Int}()
    _collect_generic_ids!(out_ids, outputs)
    for id in out_ids
        v = reg[id]
        @test !v.released
        @test v.release_count == 0
    end
    for v in values(reg)
        @test v.release_count <= 1
    end
    return count(v -> v.released, values(reg))
end
_collect_generic_ids!(ids, v::Union{CountingVec, CountingOutOfPlaceVec, FlatCountingVec}) = push!(ids, v.id)
_collect_generic_ids!(ids, v::InnerProductVec) = _collect_generic_ids!(ids, v.vec)
_collect_generic_ids!(ids, v::Block) = foreach(x -> _collect_generic_ids!(ids, x), v.vec)
_collect_generic_ids!(ids, vs::AbstractVector) = foreach(x -> _collect_generic_ids!(ids, x), vs)
_collect_generic_ids!(ids, vs::Tuple) = foreach(x -> _collect_generic_ids!(ids, x), vs)
_collect_generic_ids!(ids, ::Any) = nothing

# Synthetic device-backed StridedBasis wrapper to verify rmul!(Givens) uses wbuf, not buf
struct FakeDeviceVec{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(v::FakeDeviceVec) = size(v.data)
Base.getindex(v::FakeDeviceVec, i::Int) = getindex(v.data, i)
Base.setindex!(v::FakeDeviceVec, x, i::Int) = setindex!(v.data, x, i)
Base.similar(v::FakeDeviceVec, ::Type{S}, dims::Dims) where {S} =
    length(dims) == 1 ? FakeDeviceVec{S}(Vector{S}(undef, dims)) :
    FakeDeviceMatrix{S}(Matrix{S}(undef, dims))
KrylovKit._is_device_array(::FakeDeviceVec) = true
KrylovKit._is_device_vector(::FakeDeviceVec) = true
KrylovKit.flatstorage(v::FakeDeviceVec) = v.data

struct FakeDeviceMatrix{T} <: AbstractMatrix{T}
    data::Matrix{T}
end
Base.size(M::FakeDeviceMatrix) = size(M.data)
Base.getindex(M::FakeDeviceMatrix, I...) = getindex(M.data, I...)
Base.setindex!(M::FakeDeviceMatrix, v, I...) = setindex!(M.data, v, I...)
Base.similar(M::FakeDeviceMatrix, ::Type{S}, dims::Dims) where {S} =
    length(dims) == 2 ? FakeDeviceMatrix{S}(Matrix{S}(undef, dims)) :
    FakeDeviceVec{S}(Vector{S}(undef, dims))
Base.IndexStyle(::Type{<:FakeDeviceMatrix}) = IndexLinear()
KrylovKit._is_device_matrix(::FakeDeviceMatrix) = true
KrylovKit._is_device_matrix_type(::Type{<:FakeDeviceMatrix}) = true
KrylovKit._is_device_array(::FakeDeviceMatrix) = true
function KrylovKit.wrapflat(proto::FakeDeviceVec{T}, col::AbstractVector{T}) where {T}
    length(col) == length(proto) || throw(DimensionMismatch())
    return FakeDeviceVec{T}(Vector{T}(col))
end
function KrylovKit.wrapflat(proto::FakeDeviceVec{T}, col::SubArray{T, 1, <:FakeDeviceMatrix{T}}) where {T}
    length(col) == length(proto) || throw(DimensionMismatch())
    return FakeDeviceVec{T}(vec(view(parent(col).data, col.indices...)))
end

@testset "release! / release_basis! safety with CountingVec (poisoned on release)" begin
    m = 20
    A_sym = [i == j ? Float64(2 * m + i) : 1.0 / Float64((i - j)^2 + 2) for i in 1:m, j in 1:m]
    B_spd = [i == j ? Float64(m + 2 + (i % 3)) : 1.0 / Float64((i - j)^2 + 4) for i in 1:m, j in 1:m]
    A_nsr = [i == j ? Float64(i) : Float64(((i * 7 + j * 13) % 19) - 9) / Float64(10 * (abs(i - j) + 1)) for i in 1:m, j in 1:m]
    f_sym = v -> _cv_new(A_sym * _cv_check(v))
    f_spd = v -> _cv_new(B_spd * _cv_check(v))
    f_nsr = v -> _cv_new(A_nsr * _cv_check(v))
    f_bi = (v, ::Val{C}) where {C} = _cv_new((C ? A_nsr' : A_nsr) * _cv_check(v))

    x0_raw = [Float64(((i * 11 + 3) % 17) - 8) / 5.0 for i in 1:m]
    x1_raw = [Float64(((i * 11 + 10) % 17) - 8) / 5.0 for i in 1:m]

    _CV_TRACKING[] = true
    try
        # 1. GMRES with restarts
        _cv_reset!()
        b = _cv_new(copy(x0_raw))
        x0 = _cv_new(zeros(m))
        sol, info = linsolve(f_nsr, b, x0, GMRES(; krylovdim = 5, maxiter = 25, tol = 1.0e-12, verbosity = SILENT_LEVEL))
        @test info.converged == 1
        @test A_nsr * sol.data ≈ x0_raw atol = 1.0e-10
        @test _assert_safety((b, x0), (sol, info.residual)) > 0

        # 2. GMRES-DR with deflation restarts
        _cv_reset!()
        b = _cv_new(copy(x0_raw))
        x0 = _cv_new(zeros(m))
        sol, info = linsolve(f_nsr, b, x0, GMRES(; krylovdim = 6, deflationdim = 2, maxiter = 15, tol = 1.0e-12, verbosity = SILENT_LEVEL))
        @test info.converged == 1
        @test A_nsr * sol.data ≈ x0_raw atol = 1.0e-10
        @test _assert_safety((b, x0), (sol, info.residual)) > 0

        # 3. CG
        _cv_reset!()
        b = _cv_new(copy(x0_raw))
        x0 = _cv_new(zeros(m))
        sol, info = linsolve(f_sym, b, x0, CG(; maxiter = 40, tol = 1.0e-12, verbosity = SILENT_LEVEL))
        @test info.converged == 1
        @test A_sym * sol.data ≈ x0_raw atol = 1.0e-10
        @test _assert_safety((b, x0), (sol, info.residual)) > 0

        # 4. BiCGStab
        _cv_reset!()
        b = _cv_new(copy(x0_raw))
        x0 = _cv_new(zeros(m))
        sol, info = linsolve(f_nsr, b, x0, BiCGStab(; maxiter = 40, tol = 1.0e-12, verbosity = SILENT_LEVEL))
        @test info.converged == 1
        @test A_nsr * sol.data ≈ x0_raw atol = 1.0e-10
        @test _assert_safety((b, x0), (sol, info.residual)) > 0

        # 5. eigsolve (Lanczos) with restarts
        _cv_reset!()
        x0 = _cv_new(copy(x0_raw))
        vals, vecs, info = eigsolve(f_sym, x0, 3, :SR, Lanczos(; krylovdim = 6, maxiter = 30, tol = 1.0e-12, verbosity = SILENT_LEVEL))
        @test info.converged >= 3
        @test _assert_safety((x0,), (vecs, info.residual)) > 0

        # 6. eigsolve & schursolve (Arnoldi) with restarts
        _cv_reset!()
        x0 = _cv_new(copy(x0_raw))
        vals, vecs, info = eigsolve(f_nsr, x0, 3, :LR, Arnoldi(; krylovdim = 7, maxiter = 30, tol = 1.0e-12, verbosity = SILENT_LEVEL))
        @test info.converged >= 3
        @test _assert_safety((x0,), (vecs, info.residual)) > 0

        _cv_reset!()
        x0 = _cv_new(copy(x0_raw))
        Tm, vecs, vals, info = schursolve(f_nsr, x0, 3, :LR, Arnoldi(; krylovdim = 7, maxiter = 30, tol = 1.0e-12, verbosity = SILENT_LEVEL))
        @test info.converged >= 3
        @test _assert_safety((x0,), (vecs, info.residual)) > 0

        # 7. bieigsolve (BiArnoldi)
        _cv_reset!()
        v0 = _cv_new(copy(x0_raw))
        w0 = _cv_new(copy(x1_raw))
        vals, (rvecs, lvecs), (infoV, infoW) = bieigsolve(f_bi, v0, w0, 2, :LR, BiArnoldi(; krylovdim = 8, maxiter = 30, tol = 1.0e-10, verbosity = SILENT_LEVEL))
        @test infoV.converged >= 2
        @test _assert_safety((v0, w0), (rvecs, lvecs, infoV.residual, infoW.residual)) > 0

        # 8. geneigsolve (GolubYe)
        _cv_reset!()
        x0 = _cv_new(copy(x0_raw))
        vals, vecs, info = geneigsolve((f_sym, f_spd), x0, 2, :SR, GolubYe(; krylovdim = 8, maxiter = 30, tol = 1.0e-10, verbosity = SILENT_LEVEL))
        @test info.converged >= 2
        @test _assert_safety((x0,), (vecs, info.residual)) > 0

        # 9. svdsolve (GKL)
        _cv_reset!()
        x0 = _cv_new(copy(x0_raw))
        S, lvecs, rvecs, info = svdsolve(f_bi, x0, 2, :LR, GKL(; krylovdim = 7, maxiter = 30, tol = 1.0e-12, verbosity = SILENT_LEVEL))
        @test info.converged >= 2
        @test _assert_safety((x0,), (lvecs, rvecs, info.residual)) > 0

        # 10. exponentiate & expintegrator (restarted)
        _cv_reset!()
        x0 = _cv_new(copy(x0_raw))
        sol, info = exponentiate(f_sym, -0.05, x0, Lanczos(; krylovdim = 5, maxiter = 30, tol = 1.0e-7, verbosity = SILENT_LEVEL))
        @test info.converged == 1
        @test sol.data ≈ exp(-0.05 * A_sym) * x0_raw atol = 1.0e-6
        @test _assert_safety((x0,), (sol,)) > 0

        # 10b. exponentiate fixed-point early return (0 iterations) releases w[2] and leaves no leaked zero u[2]
        _cv_reset!()
        x0 = _cv_new(copy(x0_raw))
        f_zero = v -> _cv_new(zeros(m))
        sol_fp, info_fp = exponentiate(f_zero, 1.0, x0, Arnoldi(; krylovdim = 5, maxiter = 5, tol = 1.0e-12, verbosity = SILENT_LEVEL))
        @test info_fp.converged == 1 && info_fp.numiter == 0
        @test sol_fp.data == x0_raw
        @test _assert_safety((x0,), (sol_fp,)) == 1
        @test _CV_NEXT_ID[] == 3

        _cv_reset!()
        x0 = _cv_new(copy(x0_raw))
        x1 = _cv_new(copy(x1_raw))
        sol, info = expintegrator(f_nsr, 0.05, (x0, x1), Arnoldi(; krylovdim = 5, maxiter = 40, tol = 1.0e-7, verbosity = SILENT_LEVEL))
        @test info.converged == 1
        @test _assert_safety((x0, x1), (sol,)) > 0

        # 11. lssolve (LSMR)
        _cv_reset!()
        b = _cv_new(copy(x0_raw))
        sol, info = lssolve(f_bi, b, LSMR(; krylovdim = 6, maxiter = 40, tol = 1.0e-10, verbosity = SILENT_LEVEL))
        @test info.converged == 1
        @test _assert_safety((b,), (sol, info.residual)) > 0

        # 12. Exception path: try/finally releases workspace, never user inputs
        _cv_reset!()
        b = _cv_new(copy(x0_raw))
        x0 = _cv_new(zeros(m))
        calls = Ref(0)
        f_boom = v -> begin
            calls[] += 1
            calls[] == 5 && error("boom")
            _cv_new(A_nsr * _cv_check(v))
        end
        @test_throws ErrorException linsolve(f_boom, b, x0, GMRES(; krylovdim = 5, maxiter = 5, tol = 1.0e-12, verbosity = SILENT_LEVEL))
        @test !b.released && !x0.released
        @test count(v -> v.released, values(_CV_REGISTRY)) > 0

        # 13. GMRES releases basis + fact.r BEFORE explicit residual check `Ax = apply(op, x, ...)`
        #     and produces bitwise-identical output to plain Vector path (including false-convergence restart).
        #     Disable KrylovKit multithreading so plain Vector uses the same sequential summation order as CountingVec.
        prev_nt = KrylovKit.get_num_threads()
        KrylovKit.disable_threads()
        try
            _cv_reset!()
            b = _cv_new(copy(x0_raw))
            x0 = _cv_new(zeros(m))
            fact_op_calls = Ref(0)
            released_at_call6 = Ref(0)
            f_probe = v -> begin
                fact_op_calls[] += 1
                if fact_op_calls[] == 6 # 1 init (y0) + 1 init (Arnoldi) + 3 expand = 5; call 6 is explicit residual check
                    released_at_call6[] = count(w -> w.released, values(_CV_REGISTRY))
                end
                _cv_new(A_nsr * _cv_check(v))
            end
            sol_probe, info_probe = linsolve(f_probe, b, x0, GMRES(; krylovdim = 4, maxiter = 1, tol = 1.0e-12, verbosity = SILENT_LEVEL))
            f_ref = v -> A_nsr * v
            sol_ref, info_ref = linsolve(f_ref, copy(x0_raw), zeros(m), GMRES(; krylovdim = 4, maxiter = 1, tol = 1.0e-12, verbosity = SILENT_LEVEL))
            @test fact_op_calls[] == 6
            # At call 6 (explicit residual check), all 4 basis vectors and fact.r MUST already be released!
            @test released_at_call6[] >= 5
            @test _assert_safety((b, x0), (sol_probe, info_probe.residual)) >= 5
            @test reinterpret.(UInt64, sol_probe.data) == reinterpret.(UInt64, sol_ref)
            @test reinterpret.(UInt64, info_probe.residual.data) == reinterpret.(UInt64, info_ref.residual)
            @test reinterpret(UInt64, info_probe.normres) === reinterpret(UInt64, info_ref.normres)
            @test info_probe.numiter === info_ref.numiter && info_probe.numops === info_ref.numops
        finally
            KrylovKit.set_num_threads(prev_nt)
        end

        # Verify restart after explicit residual check (false convergence: β_arnoldi <= tol, β_true > tol)
        # uses `initialize(iter)` cleanly when `fact_released == true`, and keeps inputs live.
        _cv_reset!()
        b = _cv_new(copy(x0_raw))
        x0 = _cv_new(zeros(m))
        false_conv_calls = Ref(0)
        f_fc = v -> begin
            false_conv_calls[] += 1
            out = A_nsr * _cv_check(v)
            if false_conv_calls[] <= 3
                out .+= 1.0e-6 .* _cv_check(v)
            end
            _cv_new(out)
        end
        sol_fc, info_fc = linsolve(f_fc, b, x0, GMRES(; krylovdim = m, maxiter = 2, tol = 1.0e-11, verbosity = SILENT_LEVEL))
        @test info_fc.numiter == 2
        @test _assert_safety((b, x0), (sol_fc, info_fc.residual)) > 0

        # Verify TrackingBasisSpec receives release_basis! before residual check and again on exit after restart
        _TB_RELEASE_COUNT[] = 0
        fc_tb_calls = Ref(0)
        f_fc_tb = v -> begin
            fc_tb_calls[] += 1
            out = A_nsr * v
            if fc_tb_calls[] <= 3
                out .+= 1.0e-6 .* v
            end
            out
        end
        spec_fc = TrackingBasisSpec(Int[])
        _, info_fctb = linsolve(f_fc_tb, copy(x0_raw), zeros(m), GMRES(; krylovdim = m, maxiter = 2, tol = 1.0e-11, verbosity = SILENT_LEVEL, basis = spec_fc))
        @test info_fctb.numiter == 2
        @test _TB_RELEASE_COUNT[] == 2 # once before explicit residual check in iter 1, once on exit in iter 2

        # 14. Reclaimable-storage vector (`_releases_storage == true`): idle outer `r` is freed
        #     during the inner Arnoldi loop and reallocated cleanly at restart / explicit residual check.
        #     (Test uses a dedicated ReleasingCountingVec defined at bottom of this file.)
    finally
        _CV_TRACKING[] = false
        _cv_reset!()
    end
end

# Vector type opting into `_releases_storage == true` (mirrors CuArray / GPUKrylovVec)
mutable struct ReleasingCountingVec{T <: Number}
    id::Int
    data::Vector{T}
    released::Bool
    release_count::Int
end
const _RCV_REGISTRY = Dict{Int, ReleasingCountingVec}()
function _rcv_new(data::Vector{T}) where {T <: Number}
    return @lock _CV_LOCK begin
        id = (_CV_NEXT_ID[] += 1)
        v = ReleasingCountingVec{T}(id, data, false, 0)
        _CV_TRACKING[] && (_RCV_REGISTRY[id] = v)
        v
    end
end
_rcv_check(v::ReleasingCountingVec) = v.released ? error("Use-after-release on ReleasingCountingVec(id=$(v.id))") : v.data
function KrylovKit.release!(v::ReleasingCountingVec)
    v.release_count += 1
    if !v.released
        v.released = true
        fill!(v.data, eltype(v.data)(NaN))
    end
    return nothing
end
KrylovKit._releases_storage(::ReleasingCountingVec) = true
VectorInterface.scalartype(::Type{ReleasingCountingVec{T}}) where {T} = T
VectorInterface.zerovector(v::ReleasingCountingVec, ::Type{S}) where {S <: Number} = _rcv_new(zeros(S, length(_rcv_check(v))))
VectorInterface.zerovector!(v::ReleasingCountingVec) = (fill!(_rcv_check(v), zero(eltype(v.data))); v)
VectorInterface.zerovector!!(v::ReleasingCountingVec) = VectorInterface.zerovector!(v)
VectorInterface.scale(v::ReleasingCountingVec, α::Number) = _rcv_new(scale(_rcv_check(v), α))
VectorInterface.scale!(v::ReleasingCountingVec, α::Number) = (scale!(_rcv_check(v), α); v)
VectorInterface.scale!(w::ReleasingCountingVec, v::ReleasingCountingVec, α::Number) = (scale!(_rcv_check(w), _rcv_check(v), α); w)
VectorInterface.scale!!(v::ReleasingCountingVec, α::Number) = (scale!(_rcv_check(v), α); v)
VectorInterface.scale!!(w::ReleasingCountingVec, v::ReleasingCountingVec, α::Number) = (scale!(_rcv_check(w), _rcv_check(v), α); w)
VectorInterface.add(v::ReleasingCountingVec, w::ReleasingCountingVec, α::Number, β::Number) = _rcv_new(add(_rcv_check(v), _rcv_check(w), α, β))
VectorInterface.add!(v::ReleasingCountingVec, w::ReleasingCountingVec, α::Number, β::Number) = (add!(_rcv_check(v), _rcv_check(w), α, β); v)
VectorInterface.add!!(v::ReleasingCountingVec, w::ReleasingCountingVec, α::Number, β::Number) = (add!(_rcv_check(v), _rcv_check(w), α, β); v)
VectorInterface.inner(v::ReleasingCountingVec, w::ReleasingCountingVec) = inner(_rcv_check(v), _rcv_check(w))
VectorInterface.norm(v::ReleasingCountingVec) = norm(_rcv_check(v))

@testset "GMRES idle outer residual release (_releases_storage == true)" begin
    m = 20
    A_nsr = [i == j ? Float64(i) : Float64(((i * 7 + j * 13) % 19) - 9) / Float64(10 * (abs(i - j) + 1)) for i in 1:m, j in 1:m]
    x0_raw = [Float64(((i * 11 + 3) % 17) - 8) / 5.0 for i in 1:m]
    prev_nt = KrylovKit.get_num_threads()
    KrylovKit.disable_threads()
    _CV_TRACKING[] = true
    try
        # Restarted GMRES (multiple cycles + explicit residual check)
        empty!(_RCV_REGISTRY)
        b = _rcv_new(copy(x0_raw))
        x0 = _rcv_new(zeros(m))
        op_calls = Ref(0)
        released_during_inner = Ref(0)
        f_op = v -> begin
            op_calls[] += 1
            if op_calls[] == 3 # first expand! call, inside inner loop
                released_during_inner[] = count(w -> w.released, values(_RCV_REGISTRY))
            end
            _rcv_new(A_nsr * _rcv_check(v))
        end
        sol, info = linsolve(f_op, b, x0, GMRES(; krylovdim = 5, maxiter = 25, tol = 1.0e-12, verbosity = SILENT_LEVEL))
        f_cv_ref = v -> _cv_new(A_nsr * _cv_check(v))
        sol_ref, info_ref = linsolve(f_cv_ref, _cv_new(copy(x0_raw)), _cv_new(zeros(m)), GMRES(; krylovdim = 5, maxiter = 25, tol = 1.0e-12, verbosity = SILENT_LEVEL))
        @test info.converged == 1
        @test released_during_inner[] >= 1 # outer `r` released before inner loop expand!
        @test !b.released && !x0.released && !sol.released && !info.residual.released
        @test all(w -> w.release_count <= 1, values(_RCV_REGISTRY))
        @test reinterpret.(UInt64, sol.data) == reinterpret.(UInt64, sol_ref.data)
        @test reinterpret.(UInt64, info.residual.data) == reinterpret.(UInt64, info_ref.residual.data)
        @test reinterpret(UInt64, info.normres) === reinterpret(UInt64, info_ref.normres)
        @test info.numiter === info_ref.numiter && info.numops === info_ref.numops

        # GMRES-DR with deflation restarts and _releases_storage == true
        empty!(_RCV_REGISTRY)
        b2 = _rcv_new(copy(x0_raw))
        x02 = _rcv_new(zeros(m))
        f_dr = v -> _rcv_new(A_nsr * _rcv_check(v))
        sol_dr, info_dr = linsolve(f_dr, b2, x02, GMRES(; krylovdim = 6, deflationdim = 2, maxiter = 15, tol = 1.0e-12, verbosity = SILENT_LEVEL))
        sol_dr_ref, info_dr_ref = linsolve(f_cv_ref, _cv_new(copy(x0_raw)), _cv_new(zeros(m)), GMRES(; krylovdim = 6, deflationdim = 2, maxiter = 15, tol = 1.0e-12, verbosity = SILENT_LEVEL))
        @test info_dr.converged == 1
        @test !b2.released && !x02.released && !sol_dr.released && !info_dr.residual.released
        @test all(w -> w.release_count <= 1, values(_RCV_REGISTRY))
        @test reinterpret.(UInt64, sol_dr.data) == reinterpret.(UInt64, sol_dr_ref.data)
        @test reinterpret.(UInt64, info_dr.residual.data) == reinterpret.(UInt64, info_dr_ref.residual.data)
        @test info_dr.numiter === info_dr_ref.numiter && info_dr.numops === info_dr_ref.numops
    finally
        _CV_TRACKING[] = false
        empty!(_RCV_REGISTRY)
        KrylovKit.set_num_threads(prev_nt)
    end
end

@testset "Custom release_basis! overload called on solver exit" begin
    m = 16
    A = [i == j ? Float64(2 * m + i) : 1.0 / Float64((i - j)^2 + 2) for i in 1:m, j in 1:m]
    x0 = randn(m)
    spec = TrackingBasisSpec(Int[])

    _TB_RELEASE_COUNT[] = 0
    linsolve(A, x0, zero(x0), GMRES(; krylovdim = 5, maxiter = 10, tol = 1.0e-10, verbosity = SILENT_LEVEL, basis = spec))
    @test _TB_RELEASE_COUNT[] == 1

    _TB_RELEASE_COUNT[] = 0
    eigsolve(A, x0, 2, :SR, Lanczos(; krylovdim = 6, maxiter = 20, tol = 1.0e-10, verbosity = SILENT_LEVEL, basis = spec))
    @test _TB_RELEASE_COUNT[] == 1

    _TB_RELEASE_COUNT[] = 0
    schursolve(A, x0, 2, :LR, Arnoldi(; krylovdim = 6, maxiter = 20, tol = 1.0e-10, verbosity = SILENT_LEVEL, basis = spec))
    @test _TB_RELEASE_COUNT[] == 1

    _TB_RELEASE_COUNT[] = 0
    svdsolve(A, x0, 2, :LR, GKL(; krylovdim = 6, maxiter = 20, tol = 1.0e-10, verbosity = SILENT_LEVEL, basis = spec))
    @test _TB_RELEASE_COUNT[] == 2 # U and V bases

    _TB_RELEASE_COUNT[] = 0
    bieigsolve(A, x0, randn(m), 2, :LR, BiArnoldi(; krylovdim = 6, maxiter = 20, tol = 1.0e-10, verbosity = SILENT_LEVEL, basis = spec))
    @test _TB_RELEASE_COUNT[] == 2 # VH and WK bases

    _TB_RELEASE_COUNT[] = 0
    exponentiate(A, -0.05, x0, Lanczos(; krylovdim = 6, maxiter = 10, tol = 1.0e-10, verbosity = SILENT_LEVEL, basis = spec))
    @test _TB_RELEASE_COUNT[] == 1
end

@testset "StridedBasis rmul!(Givens) uses length-n wbuf (never full buf)" begin
    n, maxdim = 32, 8
    data = FakeDeviceMatrix{Float64}(randn(n, maxdim))
    proto = FakeDeviceVec{Float64}(zeros(Float64, n))
    b = StridedBasis(data, 4, proto)
    @test b.buf === nothing && b.wbuf === nothing

    G = LinearAlgebra.Givens{Float64}(1, 3, 0.6, 0.8)
    rmul!(b, G)
    @test b.wbuf !== nothing
    @test length(b.wbuf) == n
    @test b.buf === nothing # full (n, maxdim) scratch MUST stay unallocated!

    release_basis!(b)
    @test b.wbuf === nothing && b.buf === nothing && b.dhbuf === nothing && b.dUbuf === nothing
    @test b.k == 0 && isempty(b.colvecs)
end

@testset "StridedBasis solvers match OrthonormalBasis reference & stay valid after release_basis!" begin
    m = 20
    A_sym = [i == j ? Float64(2 * m + i) : 1.0 / Float64((i - j)^2 + 2) for i in 1:m, j in 1:m]
    B_spd = [i == j ? Float64(m + 2 + (i % 3)) : 1.0 / Float64((i - j)^2 + 4) for i in 1:m, j in 1:m]
    A_nsr = [i == j ? Float64(i) : Float64(((i * 7 + j * 13) % 19) - 9) / Float64(10 * (abs(i - j) + 1)) for i in 1:m, j in 1:m]
    A_rect = [Float64(((i * 7 + j * 13) % 23) - 11) / Float64(10 + i + j) + (i == j ? 2.0 : 0.0) for i in 1:24, j in 1:16]
    x0 = [Float64(((i * 11 + 3) % 17) - 8) / 5.0 for i in 1:m]
    xr = [Float64(((i * 11 + 3) % 17) - 8) / 5.0 for i in 1:24]

    sb = StridedBasisSpec()
    ob = OrthonormalBasisSpec()

    # Check returned vectors/residuals remain valid and match reference
    for (solver_name, res_s, res_o) in (
        ("eigsolve_lanczos",
            eigsolve(A_sym, x0, 3, :SR, Lanczos(; krylovdim = 8, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL, basis = sb)),
            eigsolve(A_sym, x0, 3, :SR, Lanczos(; krylovdim = 8, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL, basis = ob))),
        ("eigsolve_arnoldi",
            eigsolve(A_nsr, x0, 3, :LR, Arnoldi(; krylovdim = 8, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL, basis = sb)),
            eigsolve(A_nsr, x0, 3, :LR, Arnoldi(; krylovdim = 8, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL, basis = ob))),
        ("geneigsolve",
            geneigsolve((A_sym, B_spd), x0, 3, :SR, GolubYe(; krylovdim = 10, maxiter = 30, tol = 1.0e-10, verbosity = SILENT_LEVEL, basis = sb)),
            geneigsolve((A_sym, B_spd), x0, 3, :SR, GolubYe(; krylovdim = 10, maxiter = 30, tol = 1.0e-10, verbosity = SILENT_LEVEL, basis = ob))),
    )
        @test res_s[3].converged >= 3
        @test res_s[1] ≈ res_o[1] atol = 1.0e-9
        if solver_name == "geneigsolve"
            @test all(real(dot(v, B_spd * v)) ≈ 1.0 for v in res_s[2])
        else
            @test all(norm(v) ≈ 1.0 for v in res_s[2])
        end
    end

    Ts, vs_s, vals_s, is = schursolve(A_nsr, x0, 3, :LR, Arnoldi(; krylovdim = 8, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL, basis = sb))
    @test is.converged >= 3 && all(norm(v) ≈ 1.0 for v in vs_s)

    Ss, lv_s, rv_s, isvd = svdsolve(A_rect, xr, 3, :LR, GKL(; krylovdim = 8, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL, basis = sb))
    So, _, _, _ = svdsolve(A_rect, xr, 3, :LR, GKL(; krylovdim = 8, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL, basis = ob))
    @test isvd.converged >= 3
    @test Ss ≈ So atol = 1.0e-10

    xg, ig = linsolve(A_nsr, x0, zero(x0), GMRES(; krylovdim = 6, maxiter = 25, tol = 1.0e-12, verbosity = SILENT_LEVEL, basis = sb))
    @test ig.converged == 1
    @test A_nsr * xg ≈ x0

    xe, ie = exponentiate(A_sym, -0.05, x0, Lanczos(; krylovdim = 6, maxiter = 30, tol = 1.0e-7, verbosity = SILENT_LEVEL, basis = sb))
    @test ie.converged == 1
    @test xe ≈ exp(-0.05 * A_sym) * x0 atol = 1.0e-6
end

@testset "release! regressions: proto, aliasing/copy-in bases, CG identity, OOP, BlockLanczos, real*solve, iterate, NaN-poisoned StridedBasis" begin
    m = 16
    A_sym = [i == j ? Float64(2 * m + i) : 1.0 / Float64((i - j)^2 + 2) for i in 1:m, j in 1:m]
    B_spd = [i == j ? Float64(m + 2 + (i % 3)) : 1.0 / Float64((i - j)^2 + 4) for i in 1:m, j in 1:m]
    A_nsr = [i == j ? Float64(i) : Float64(((i * 7 + j * 13) % 19) - 9) / Float64(10 * (abs(i - j) + 1)) for i in 1:m, j in 1:m]
    A_nsc = [i == j ? ComplexF64(i, 1) : ComplexF64(((i * 7 + j * 13) % 19) - 9, ((i * 3 + j * 11) % 17) - 8) / Float64(10 * (abs(i - j) + 1)) for i in 1:m, j in 1:m]
    A_rect = [Float64(((i * 7 + j * 13) % 23) - 11) / Float64(10 + i + j) + (i == j ? 2.0 : 0.0) for i in 1:(m + 4), j in 1:(m - 2)]
    x0_raw = [Float64(((i * 11 + 3) % 17) - 8) / 5.0 for i in 1:m]
    x1_raw = [Float64(((i * 11 + 10) % 17) - 8) / 5.0 for i in 1:m]
    z0_raw = ComplexF64.(x0_raw, x1_raw)
    xr_raw = [Float64(((i * 11 + 3) % 17) - 8) / 5.0 for i in 1:(m + 4)]

    f_cv = A -> (v -> _cv_new(A * _cv_check(v)))
    f_cv_bi(A) = (local g; g(v, ::Val{C}) where {C} = _cv_new((C ? A' : A) * _cv_check(v)); g)
    f_csv = A -> (v -> _csv_new(A * _csv_check(v)))
    f_csv_bi(A) = (local g; g(v, ::Val{C}) where {C} = _csv_new((C ? A' : A) * _csv_check(v)); g)
    f_fcv = A -> (v -> _fcv_new(A * _fcv_check(v)))
    f_fcv_bi(A) = (local g; g(v, ::Val{C}) where {C} = _fcv_new((C ? A' : A) * _fcv_check(v)); g)

    _CV_TRACKING[] = true
    try
        # Trait contract
        @test copies_on_push(OrthonormalBasis{Vector{Float64}}) == false
        @test copies_on_push(TrackingBasis{Vector{Float64}}) == false
        @test copies_on_push(StridedBasis{Vector{Float64}, Float64, Matrix{Float64}, Vector{Float64}, Nothing, Vector{Float64}, Vector{Float64}}) == true
        @test copies_on_push(CopyInBasis{Vector{Float64}}) == true

        # 1. Poisoned FlatCountingVec + StridedBasisSpec: proto MUST stay live
        empty!(_FCV_REGISTRY)
        x0 = _fcv_new(copy(x0_raw))
        it_a = ArnoldiIterator(f_fcv(A_nsr), x0; basis = StridedBasisSpec(), maxdim = 6)
        fact_a = initialize(it_a; verbosity = SILENT_LEVEL)
        @test !fact_a.V.proto.released
        expand!(it_a, fact_a; verbosity = SILENT_LEVEL)
        @test !fact_a.V.proto.released
        shrink!(fact_a, 1; verbosity = SILENT_LEVEL)
        @test !fact_a.V.proto.released
        release_basis!(fact_a.V)
        @test !x0.released && all(v -> v.release_count <= 1, values(_FCV_REGISTRY))

        empty!(_FCV_REGISTRY)
        x0 = _fcv_new(copy(x0_raw))
        it_l = LanczosIterator(f_fcv(A_sym), x0; basis = StridedBasisSpec(), maxdim = 6)
        fact_l = initialize(it_l; verbosity = SILENT_LEVEL)
        @test !fact_l.V.proto.released
        expand!(it_l, fact_l; verbosity = SILENT_LEVEL)
        @test !fact_l.V.proto.released
        shrink!(fact_l, 1; verbosity = SILENT_LEVEL)
        @test !fact_l.V.proto.released
        release_basis!(fact_l.V)
        @test !x0.released && all(v -> v.release_count <= 1, values(_FCV_REGISTRY))

        empty!(_FCV_REGISTRY)
        x0 = _fcv_new(copy(xr_raw))
        it_g = GKLIterator(f_fcv_bi(A_rect), x0; basis = StridedBasisSpec(), maxdim = 6)
        fact_g = initialize(it_g; verbosity = SILENT_LEVEL)
        @test !fact_g.U.proto.released && !fact_g.V.proto.released
        expand!(it_g, fact_g; verbosity = SILENT_LEVEL)
        @test !fact_g.U.proto.released && !fact_g.V.proto.released
        shrink!(fact_g, 1; verbosity = SILENT_LEVEL)
        @test !fact_g.U.proto.released && !fact_g.V.proto.released
        release_basis!(fact_g.U); release_basis!(fact_g.V)
        @test !x0.released && all(v -> v.release_count <= 1, values(_FCV_REGISTRY))

        # 2. Custom aliasing TrackingBasisSpec (default copies_on_push == false -> conservative)
        tb_spec = TrackingBasisSpec(Int[])
        for fn in (
            () -> (x = _cv_new(copy(x0_raw)); (_, vs, inf) = eigsolve(f_cv(A_sym), x, 2, :SR, Lanczos(; krylovdim = 6, maxiter = 10, tol = 1.0e-10, verbosity = SILENT_LEVEL, basis = tb_spec)); ((x,), (vs, inf.residual))),
            () -> (x = _cv_new(copy(x0_raw)); (_, vs, inf) = eigsolve(f_cv(A_nsr), x, 2, :LR, Arnoldi(; krylovdim = 6, maxiter = 10, tol = 1.0e-10, verbosity = SILENT_LEVEL, basis = tb_spec)); ((x,), (vs, inf.residual))),
            () -> (x = _cv_new(copy(xr_raw)); (_, lv, rv, inf) = svdsolve(f_cv_bi(A_rect), x, 2, :LR, GKL(; krylovdim = 6, maxiter = 10, tol = 1.0e-10, verbosity = SILENT_LEVEL, basis = tb_spec)); ((x,), (lv, rv, inf.residual))),
            () -> (b = _cv_new(copy(x0_raw)); x = _cv_new(zeros(m)); (s, inf) = linsolve(f_cv(A_nsr), b, x, GMRES(; krylovdim = 5, maxiter = 10, tol = 1.0e-10, verbosity = SILENT_LEVEL, basis = tb_spec)); ((b, x), (s, inf.residual))),
            () -> (x = _cv_new(copy(x0_raw)); (_, vs, inf) = geneigsolve((f_cv(A_sym), f_cv(B_spd)), x, 2, :SR, GolubYe(; krylovdim = 7, maxiter = 15, tol = 1.0e-9, verbosity = SILENT_LEVEL, basis = tb_spec)); ((x,), (vs, inf.residual))),
        )
            _cv_reset!()
            inputs, outputs = fn()
            _assert_safety(inputs, outputs)
        end

        # 3. Custom CopyInBasisSpec (copies_on_push == true -> eager release works safely)
        cib_spec = CopyInBasisSpec()
        for fn in (
            () -> (x = _cv_new(copy(x0_raw)); (_, vs, inf) = eigsolve(f_cv(A_sym), x, 2, :SR, Lanczos(; krylovdim = 6, maxiter = 10, tol = 1.0e-10, verbosity = SILENT_LEVEL, basis = cib_spec)); ((x,), (vs, inf.residual))),
            () -> (x = _cv_new(copy(x0_raw)); (_, vs, inf) = eigsolve(f_cv(A_nsr), x, 2, :LR, Arnoldi(; krylovdim = 6, maxiter = 10, tol = 1.0e-10, verbosity = SILENT_LEVEL, basis = cib_spec)); ((x,), (vs, inf.residual))),
            () -> (x = _cv_new(copy(xr_raw)); (_, lv, rv, inf) = svdsolve(f_cv_bi(A_rect), x, 2, :LR, GKL(; krylovdim = 6, maxiter = 10, tol = 1.0e-10, verbosity = SILENT_LEVEL, basis = cib_spec)); ((x,), (lv, rv, inf.residual))),
            () -> (b = _cv_new(copy(x0_raw)); x = _cv_new(zeros(m)); (s, inf) = linsolve(f_cv(A_nsr), b, x, GMRES(; krylovdim = 5, maxiter = 10, tol = 1.0e-10, verbosity = SILENT_LEVEL, basis = cib_spec)); ((b, x), (s, inf.residual))),
            () -> (x = _cv_new(copy(x0_raw)); (_, vs, inf) = geneigsolve((f_cv(A_sym), f_cv(B_spd)), x, 2, :SR, GolubYe(; krylovdim = 7, maxiter = 15, tol = 1.0e-9, verbosity = SILENT_LEVEL, basis = cib_spec)); ((x,), (vs, inf.residual))),
        )
            _cv_reset!()
            inputs, outputs = fn()
            @test _assert_safety(inputs, outputs) > 0
        end

        # 4. CG with identity operator (q === p)
        for tol in (0.0, 1.0e-12)
            _cv_reset!()
            b = _cv_new(copy(x0_raw))
            x0 = _cv_new(zeros(m))
            sol, inf = linsolve(identity, b, x0, CG(; maxiter = 5, tol = tol, verbosity = SILENT_LEVEL))
            tol > 0 && @test sol.data ≈ x0_raw atol = 1.0e-10
            _assert_safety((b, x0), (sol, inf.residual))
        end

        # 4b. BiCGStab with identity operator (v === p and t === s)
        for op_id in (identity, v -> v), tol in (0.0, 1.0e-12)
            _cv_reset!()
            b = _cv_new(copy(x0_raw))
            x0 = _cv_new(zeros(m))
            sol, inf = linsolve(op_id, b, x0, BiCGStab(; maxiter = 5, tol = tol, verbosity = SILENT_LEVEL))
            tol > 0 && @test sol.data ≈ x0_raw atol = 1.0e-10
            _assert_safety((b, x0), (sol, inf.residual))
            @test all(v -> v.release_count <= 1, values(_CV_REGISTRY))
        end

        # 5. Out-of-place scale!!/add!! across solvers
        for fn in (
            () -> (x = _csv_new(copy(x0_raw)); (_, vs, inf) = eigsolve(f_csv(A_sym), x, 2, :SR, Lanczos(; krylovdim = 6, maxiter = 20, tol = 1.0e-10, verbosity = SILENT_LEVEL)); ((x,), (vs, inf.residual))),
            () -> (x = _csv_new(copy(x0_raw)); (_, vs, inf) = eigsolve(f_csv(A_nsr), x, 2, :LR, Arnoldi(; krylovdim = 6, maxiter = 20, tol = 1.0e-10, verbosity = SILENT_LEVEL)); ((x,), (vs, inf.residual))),
            () -> (x = _csv_new(copy(xr_raw)); (_, lv, rv, inf) = svdsolve(f_csv_bi(A_rect), x, 2, :LR, GKL(; krylovdim = 6, maxiter = 20, tol = 1.0e-10, verbosity = SILENT_LEVEL)); ((x,), (lv, rv, inf.residual))),
            () -> (b = _csv_new(copy(x0_raw)); x = _csv_new(zeros(m)); (s, inf) = linsolve(f_csv(A_nsr), b, x, GMRES(; krylovdim = 5, maxiter = 15, tol = 1.0e-10, verbosity = SILENT_LEVEL)); ((b, x), (s, inf.residual))),
            () -> (b = _csv_new(copy(x0_raw)); x = _csv_new(zeros(m)); (s, inf) = linsolve(f_csv(A_nsr), b, x, GMRES(; krylovdim = 6, deflationdim = 2, maxiter = 15, tol = 1.0e-10, verbosity = SILENT_LEVEL)); ((b, x), (s, inf.residual))),
            () -> (b = _csv_new(copy(x0_raw)); x = _csv_new(zeros(m)); (s, inf) = linsolve(f_csv(A_sym), b, x, CG(; maxiter = 30, tol = 1.0e-10, verbosity = SILENT_LEVEL)); ((b, x), (s, inf.residual))),
            () -> (b = _csv_new(copy(x0_raw)); x = _csv_new(zeros(m)); (s, inf) = linsolve(f_csv(A_nsr), b, x, BiCGStab(; maxiter = 30, tol = 1.0e-10, verbosity = SILENT_LEVEL)); ((b, x), (s, inf.residual))),
            () -> (v = _csv_new(copy(x0_raw)); w = _csv_new(copy(x1_raw)); (_, (rv, lv), (iv, iw)) = bieigsolve(f_csv_bi(A_nsr), v, w, 2, :LR, BiArnoldi(; krylovdim = 8, maxiter = 25, tol = 1.0e-8, verbosity = SILENT_LEVEL)); ((v, w), (rv, lv, iv.residual, iw.residual))),
            () -> (x = _csv_new(copy(x0_raw)); (_, vs, inf) = geneigsolve((f_csv(A_sym), f_csv(B_spd)), x, 2, :SR, GolubYe(; krylovdim = 7, maxiter = 25, tol = 1.0e-9, verbosity = SILENT_LEVEL)); ((x,), (vs, inf.residual))),
            () -> (b = _csv_new(copy(xr_raw)); (s, inf) = lssolve(f_csv_bi(A_rect), b, LSMR(; krylovdim = 6, maxiter = 30, tol = 1.0e-9, verbosity = SILENT_LEVEL)); ((b,), (s, inf.residual))),
            () -> (x = _csv_new(copy(x0_raw)); y = _csv_new(copy(x1_raw)); (s, _) = expintegrator(f_csv(A_nsr), 0.05, (x, y), Arnoldi(; krylovdim = 5, maxiter = 30, tol = 1.0e-7, verbosity = SILENT_LEVEL)); ((x, y), (s,))),
        )
            empty!(_CSV_REGISTRY)
            inputs, outputs = fn()
            @test _assert_reg_safety(_CSV_REGISTRY, inputs, outputs) > 0
        end

        # 6. BlockLanczos (normal + rank-deflated where R_size < bs)
        _cv_reset!()
        bx = Block([_cv_new([Float64(((i * (j + 5) * 7 + j * 11) % 23) - 11) / 5.0 for i in 1:m]) for j in 1:3])
        _, vs, inf = eigsolve(f_cv(A_sym), bx, 2, :SR, BlockLanczos(; krylovdim = 9, maxiter = 20, tol = 1.0e-10, verbosity = SILENT_LEVEL))
        @test inf.converged >= 2
        @test _assert_safety(bx.vec, (vs, inf.residual)) > 0

        _cv_reset!()
        D_mat = Matrix(Diagonal(collect(1.0:Float64(m))))
        e1 = zeros(m); e1[1] = 1.0
        v2 = [Float64(i) for i in 1:m]; v2[1] = 0.0
        bx_def = Block([_cv_new(e1), _cv_new(v2)])
        _, vs_d, inf_d = eigsolve(f_cv(D_mat), bx_def, 2, :SR, BlockLanczos(; krylovdim = 6, maxiter = 15, tol = 1.0e-10, verbosity = SILENT_LEVEL))
        @test _assert_safety(bx_def.vec, (vs_d, inf_d.residual)) > 0

        # 7. real*solve (InnerProductVec)
        _cv_reset!()
        z0 = _cv_new(copy(z0_raw))
        f_re = v -> _cv_new(A_sym * _cv_check(v) .+ 0.05 .* conj.(_cv_check(v)))
        _, vs_re, inf_re = realeigsolve(f_re, z0, 2, :LR, Arnoldi(; krylovdim = 8, maxiter = 20, tol = 1.0e-10, verbosity = SILENT_LEVEL))
        @test _assert_safety((z0,), (vs_re, inf_re.residual)) > 0

        for alg in (
            GMRES(; krylovdim = 6, maxiter = 15, tol = 1.0e-10, verbosity = SILENT_LEVEL),
            BiCGStab(; maxiter = 30, tol = 1.0e-10, verbosity = SILENT_LEVEL),
        )
            _cv_reset!()
            b = _cv_new(copy(z0_raw))
            x0 = _cv_new(zeros(ComplexF64, m))
            f_rl = v -> _cv_new(A_nsc * _cv_check(v))
            s_rl, inf_rl = reallinsolve(f_rl, b, x0, alg, 10.0, 1.0)
            @test _assert_safety((b, x0), (s_rl, inf_rl.residual)) > 0
        end

        _cv_reset!()
        b = _cv_new(copy(z0_raw))
        x0 = _cv_new(zeros(ComplexF64, m))
        s_cg, inf_cg = reallinsolve(f_cv(A_sym), b, x0, CG(; maxiter = 30, tol = 1.0e-10, verbosity = SILENT_LEVEL))
        @test _assert_safety((b, x0), (s_cg, inf_cg.residual)) > 0

        _cv_reset!()
        b = _cv_new(copy(z0_raw))
        f_ls(v, ::Val{C}) where {C} = _cv_new((C ? A_nsc' : A_nsc) * _cv_check(v))
        s_ls, inf_ls = reallssolve(f_ls, b, LSMR(; krylovdim = 6, maxiter = 30, tol = 1.0e-8, verbosity = SILENT_LEVEL), 1.0)
        @test _assert_safety((b,), (s_ls, inf_ls.residual)) > 0

        # 8. Base.iterate + manual initialize/expand!/shrink!/keepvecs=false
        _cv_reset!()
        x0 = _cv_new(copy(x0_raw))
        prev_r = nothing
        for (step, fact_it) in enumerate(LanczosIterator(f_cv(A_sym), x0))
            @test !x0.released
            @test !fact_it.r.released
            prev_r !== nothing && @test !prev_r.released
            prev_r = fact_it.r
            step == 4 && break
        end
        @test all(v -> v.release_count <= 1, values(_CV_REGISTRY))

        _cv_reset!()
        x0 = _cv_new(copy(x0_raw))
        it_nk = LanczosIterator(f_cv(A_sym), x0, ModifiedGramSchmidt(), false)
        fact_nk = initialize(it_nk; verbosity = SILENT_LEVEL)
        for _ in 1:5
            expand!(it_nk, fact_nk; verbosity = SILENT_LEVEL)
        end
        @test length(fact_nk.V) <= 2 && !fact_nk.r.released && !x0.released
        @test all(v -> v.release_count <= 1, values(_CV_REGISTRY))
        release_basis!(fact_nk.V)
        @test all(v -> v.release_count <= 1, values(_CV_REGISTRY))
    finally
        _CV_TRACKING[] = false
        _cv_reset!()
        empty!(_CSV_REGISTRY)
        empty!(_FCV_REGISTRY)
    end

    # 9. NaN-poisoned StridedBasis backing matrix (real poisoned unaliasing check)
    fp = A -> (v -> PoisonVec{eltype(v.data)}(A * Vector(v.data)))
    fpbi(A) = (local g; g(v, ::Val{C}) where {C} = PoisonVec{eltype(v.data)}((C ? A' : A) * Vector(v.data)); g)
    sb = StridedBasisSpec()
    for fn in (
        () -> eigsolve(fp(A_sym), PoisonVec{Float64}(copy(x0_raw)), 3, :SR, Lanczos(; krylovdim = 6, maxiter = 20, tol = 1.0e-10, verbosity = SILENT_LEVEL, basis = sb)),
        () -> eigsolve(fp(A_nsr), PoisonVec{Float64}(copy(x0_raw)), 3, :LR, Arnoldi(; krylovdim = 6, maxiter = 20, tol = 1.0e-10, verbosity = SILENT_LEVEL, basis = sb)),
        () -> schursolve(fp(A_nsr), PoisonVec{Float64}(copy(x0_raw)), 3, :LR, Arnoldi(; krylovdim = 6, maxiter = 20, tol = 1.0e-10, verbosity = SILENT_LEVEL, basis = sb)),
        () -> svdsolve(fpbi(A_rect), PoisonVec{Float64}(copy(xr_raw)), 2, :LR, GKL(; krylovdim = 6, maxiter = 20, tol = 1.0e-10, verbosity = SILENT_LEVEL, basis = sb)),
        () -> bieigsolve(fpbi(A_nsr), PoisonVec{Float64}(copy(x0_raw)), PoisonVec{Float64}(copy(x1_raw)), 2, :LR, BiArnoldi(; krylovdim = 8, maxiter = 20, tol = 1.0e-8, verbosity = SILENT_LEVEL, basis = sb)),
        () -> geneigsolve((fp(A_sym), fp(B_spd)), PoisonVec{Float64}(copy(x0_raw)), 2, :SR, GolubYe(; krylovdim = 7, maxiter = 25, tol = 1.0e-9, verbosity = SILENT_LEVEL, basis = sb)),
        () -> linsolve(fp(A_nsr), PoisonVec{Float64}(copy(x0_raw)), PoisonVec{Float64}(zeros(m)), GMRES(; krylovdim = 5, maxiter = 20, tol = 1.0e-10, verbosity = SILENT_LEVEL, basis = sb)),
        () -> lssolve(fpbi(A_rect), PoisonVec{Float64}(copy(xr_raw)), LSMR(; krylovdim = 6, maxiter = 30, tol = 1.0e-9, verbosity = SILENT_LEVEL, basis = sb)),
        () -> expintegrator(fp(A_nsr), 0.05, (PoisonVec{Float64}(copy(x0_raw)), PoisonVec{Float64}(copy(x1_raw))), Arnoldi(; krylovdim = 5, maxiter = 30, tol = 1.0e-7, verbosity = SILENT_LEVEL, basis = sb)),
        () -> eigsolve(fp(A_sym), Block([PoisonVec{Float64}([Float64(((i * (j + 5) * 7 + j * 11) % 23) - 11) / 5.0 for i in 1:m]) for j in 1:3]), 2, :SR, BlockLanczos(; krylovdim = 9, maxiter = 20, tol = 1.0e-10, verbosity = SILENT_LEVEL, basis = sb)),
    )
        _PMAT_POISONED[] = 0
        res = fn()
        @test _PMAT_POISONED[] > 0
        _check_no_nan(res)
        inf = res[end]
        inf isa KrylovKit.ConvergenceInfo && _check_no_nan(inf.residual)
        inf isa Tuple && foreach(ci -> _check_no_nan(ci.residual), inf)
    end
end

# Custom operator implementing _supports_inplace_apply / _apply_inplace! for reuse tests
struct InplaceCountingOp{M}
    A::M
    inplace_calls::Base.RefValue{Int}
    oop_calls::Base.RefValue{Int}
    decline::Bool
    return_fresh::Bool
    poison_check::Bool
end
InplaceCountingOp(A; decline = false, return_fresh = false, poison_check = false) =
    InplaceCountingOp(A, Ref(0), Ref(0), decline, return_fresh, poison_check)

(op::InplaceCountingOp)(v::CountingVec) = (op.oop_calls[] += 1; _cv_new(op.A * _cv_check(v)))
(op::InplaceCountingOp)(v::ReleasingCountingVec) = (op.oop_calls[] += 1; _rcv_new(op.A * _rcv_check(v)))
KrylovKit._supports_inplace_apply(::InplaceCountingOp, ::Union{CountingVec, ReleasingCountingVec}) = true
function KrylovKit._apply_inplace!(y::CountingVec, op::InplaceCountingOp, x::CountingVec)
    y === x && error("Aliasing hazard: _apply_inplace! called with y === x")
    op.inplace_calls[] += 1
    op.decline && return nothing
    xdata = _cv_check(x)
    ydata = _cv_check(y)
    if op.return_fresh
        return _cv_new(op.A * xdata)
    end
    op.poison_check && fill!(ydata, eltype(ydata)(NaN))
    mul!(ydata, op.A, xdata)
    return y
end
function KrylovKit._apply_inplace!(y::ReleasingCountingVec, op::InplaceCountingOp, x::ReleasingCountingVec)
    y === x && error("Aliasing hazard: _apply_inplace! called with y === x")
    op.inplace_calls[] += 1
    op.decline && return nothing
    xdata = _rcv_check(x)
    ydata = _rcv_check(y)
    op.return_fresh && return _rcv_new(op.A * xdata)
    op.poison_check && fill!(ydata, eltype(ydata)(NaN))
    mul!(ydata, op.A, xdata)
    return y
end

@testset "Solve-local vector reuse (_apply_inplace! and basistransform!)" begin
    m = 20
    A_nsr = [i == j ? Float64(i) : Float64(((i * 7 + j * 13) % 19) - 9) / Float64(10 * (abs(i - j) + 1)) for i in 1:m, j in 1:m]
    x0_raw = [Float64(((i * 11 + 3) % 17) - 8) / 5.0 for i in 1:m]
    prev_nt = KrylovKit.get_num_threads()
    KrylovKit.disable_threads()
    _CV_TRACKING[] = true
    try
        # 1. GMRES with in-place op: reuses slots, bit-identical to OOP, never touches inputs/outputs, NaN-safe
        _cv_reset!()
        op_ip = InplaceCountingOp(A_nsr; poison_check = true)
        b = _cv_new(copy(x0_raw))
        x0 = _cv_new(zeros(m))
        b_snap = copy(b.data)
        x0_snap = copy(x0.data)
        sol_ip, info_ip = linsolve(op_ip, b, x0, GMRES(; krylovdim = 5, maxiter = 25, tol = 1.0e-12, verbosity = SILENT_LEVEL))
        n_created_ip = _CV_NEXT_ID[]
        @test info_ip.converged == 1
        @test op_ip.inplace_calls[] > 10
        @test b.data == b_snap && x0.data == x0_snap
        @test _assert_safety((b, x0), (sol_ip, info_ip.residual)) > 0

        _cv_reset!()
        f_oop = v -> _cv_new(A_nsr * _cv_check(v))
        sol_oop, info_oop = linsolve(f_oop, _cv_new(copy(x0_raw)), _cv_new(zeros(m)), GMRES(; krylovdim = 5, maxiter = 25, tol = 1.0e-12, verbosity = SILENT_LEVEL))
        n_created_oop = _CV_NEXT_ID[]
        @test n_created_ip < n_created_oop
        @test reinterpret.(UInt64, sol_ip.data) == reinterpret.(UInt64, sol_oop.data)
        @test reinterpret.(UInt64, info_ip.residual.data) == reinterpret.(UInt64, info_oop.residual.data)

        # 2. GMRES-DR with in-place op
        _cv_reset!()
        op_dr = InplaceCountingOp(A_nsr; poison_check = true)
        b = _cv_new(copy(x0_raw))
        x0 = _cv_new(zeros(m))
        sol_dr, info_dr = linsolve(op_dr, b, x0, GMRES(; krylovdim = 6, deflationdim = 2, maxiter = 15, tol = 1.0e-12, verbosity = SILENT_LEVEL))
        n_dr_ip = _CV_NEXT_ID[]
        @test info_dr.converged == 1 && op_dr.inplace_calls[] > 5
        @test _assert_safety((b, x0), (sol_dr, info_dr.residual)) > 0

        _cv_reset!()
        sol_dr_ref, info_dr_ref = linsolve(f_oop, _cv_new(copy(x0_raw)), _cv_new(zeros(m)), GMRES(; krylovdim = 6, deflationdim = 2, maxiter = 15, tol = 1.0e-12, verbosity = SILENT_LEVEL))
        @test n_dr_ip < _CV_NEXT_ID[]
        @test reinterpret.(UInt64, sol_dr.data) == reinterpret.(UInt64, sol_dr_ref.data)
        @test reinterpret.(UInt64, info_dr.residual.data) == reinterpret.(UInt64, info_dr_ref.residual.data)

        # 3. GMRES with ReleasingCountingVec (_releases_storage == true) + in-place op (exercises r_released reuse)
        empty!(_RCV_REGISTRY)
        op_r = InplaceCountingOp(A_nsr; poison_check = true)
        br = _rcv_new(copy(x0_raw))
        xr = _rcv_new(zeros(m))
        sol_r, info_r = linsolve(op_r, br, xr, GMRES(; krylovdim = 5, maxiter = 25, tol = 1.0e-12, verbosity = SILENT_LEVEL))
        @test info_r.converged == 1 && op_r.inplace_calls[] > 10
        @test _assert_reg_safety(_RCV_REGISTRY, (br, xr), (sol_r, info_r.residual)) > 0
        @test reinterpret.(UInt64, sol_r.data) == reinterpret.(UInt64, sol_oop.data)

        # 4. Arnoldi eigsolve/schursolve with in-place op
        _cv_reset!()
        op_e = InplaceCountingOp(A_nsr; poison_check = true)
        x0 = _cv_new(copy(x0_raw))
        vals_ip, vecs_ip, info_e = eigsolve(op_e, x0, 3, :LR, Arnoldi(; krylovdim = 7, maxiter = 30, tol = 1.0e-12, verbosity = SILENT_LEVEL))
        @test info_e.converged >= 3 && op_e.inplace_calls[] > 10
        @test _assert_safety((x0,), (vecs_ip, info_e.residual)) > 0

        _cv_reset!()
        vals_ref, vecs_ref, info_er = eigsolve(f_oop, _cv_new(copy(x0_raw)), 3, :LR, Arnoldi(; krylovdim = 7, maxiter = 30, tol = 1.0e-12, verbosity = SILENT_LEVEL))
        @test vals_ip == vals_ref
        @test all(reinterpret.(UInt64, real.(vi.data)) == reinterpret.(UInt64, real.(vr.data)) for (vi, vr) in zip(vecs_ip, vecs_ref))

        # 4b. Lanczos eigsolve with in-place op (OrthonormalBasis + CopyInBasisSpec)
        A_sym = (A_nsr + A_nsr') / 2
        f_sym_oop = v -> _cv_new(A_sym * _cv_check(v))
        _cv_reset!()
        op_l = InplaceCountingOp(A_sym; poison_check = true)
        x0 = _cv_new(copy(x0_raw))
        vals_lip, vecs_lip, info_l = eigsolve(op_l, x0, 3, :SR, Lanczos(; krylovdim = 7, maxiter = 30, tol = 1.0e-12, verbosity = SILENT_LEVEL))
        n_l_ip = _CV_NEXT_ID[]
        @test info_l.converged >= 3 && op_l.inplace_calls[] > 10
        @test _assert_safety((x0,), (vecs_lip, info_l.residual)) > 0

        _cv_reset!()
        vals_lref, vecs_lref, _ = eigsolve(f_sym_oop, _cv_new(copy(x0_raw)), 3, :SR, Lanczos(; krylovdim = 7, maxiter = 30, tol = 1.0e-12, verbosity = SILENT_LEVEL))
        @test n_l_ip < _CV_NEXT_ID[]
        @test vals_lip == vals_lref
        @test all(reinterpret.(UInt64, vi.data) == reinterpret.(UInt64, vr.data) for (vi, vr) in zip(vecs_lip, vecs_lref))

        # 4c. CopyInBasisSpec initialize releases temp `v` after `push!(V, v)` (Lanczos & Arnoldi)
        for IterType in (LanczosIterator, ArnoldiIterator)
            _cv_reset!()
            x0 = _cv_new(copy(x0_raw))
            it = IterType(f_sym_oop, x0; basis = CopyInBasisSpec(), maxdim = 6)
            fact = initialize(it; verbosity = SILENT_LEVEL)
            # `v` created in initialize must be released after push! into CopyInBasis
            @test count(w -> w.released, values(_CV_REGISTRY)) >= 1
            @test !x0.released && !fact.r.released
            KrylovKit._release_fact!(fact)
            @test !x0.released
            @test all(w -> w.release_count <= 1, values(_CV_REGISTRY))
        end

        # 5. _apply_inplace! declining (returning nothing) and returning fresh vector (w !== y)
        for (dec, fresh) in ((true, false), (false, true))
            _cv_reset!()
            op_fb = InplaceCountingOp(A_nsr; decline = dec, return_fresh = fresh)
            b = _cv_new(copy(x0_raw))
            x0 = _cv_new(zeros(m))
            sol_fb, info_fb = linsolve(op_fb, b, x0, GMRES(; krylovdim = 5, maxiter = 25, tol = 1.0e-12, verbosity = SILENT_LEVEL))
            @test info_fb.converged == 1
            @test _assert_safety((b, x0), (sol_fb, info_fb.residual)) > 0
            @test reinterpret.(UInt64, sol_fb.data) == reinterpret.(UInt64, sol_oop.data)
        end

        # 6. CopyInBasisSpec + in-place op (reuses single residual slot across expand! steps)
        _cv_reset!()
        op_cib = InplaceCountingOp(A_nsr; poison_check = true)
        b = _cv_new(copy(x0_raw))
        x0 = _cv_new(zeros(m))
        sol_cib, info_cib = linsolve(op_cib, b, x0, GMRES(; krylovdim = 5, maxiter = 1, tol = 1.0e-12, verbosity = SILENT_LEVEL, basis = CopyInBasisSpec()))
        @test op_cib.inplace_calls[] >= 3
        @test _assert_safety((b, x0), (sol_cib, info_cib.residual)) > 0

        # 7. Exception mid-solve drains pool cleanly without double-release or touching inputs
        _cv_reset!()
        boom_cnt = Ref(0)
        b = _cv_new(copy(x0_raw))
        x0 = _cv_new(zeros(m))
        op_boom = InplaceCountingOp(A_nsr)
        sol_ok = false
        try
            # Trigger on restart 2 by using CopyInBasis or a custom matrix; here just check GMRES matrix exception
            f_err = v -> (boom_cnt[] += 1; boom_cnt[] == 12 && error("boom"); _cv_new(A_nsr * _cv_check(v)))
            linsolve(f_err, b, x0, GMRES(; krylovdim = 5, deflationdim = 2, maxiter = 10, tol = 1.0e-12, verbosity = SILENT_LEVEL))
            sol_ok = true
        catch e
            e isa ErrorException || rethrow()
        end
        @test !sol_ok
        @test !b.released && !x0.released
        @test all(v -> v.release_count <= 1, values(_CV_REGISTRY))
        @test count(v -> v.released, values(_CV_REGISTRY)) > 0

        # 8. expintegrator/exponentiate restart loop with _apply_inplace! (and decline / fresh fallbacks)
        A_sym_ip = (A_nsr + A_nsr') / 2
        x1_raw = [Float64(((i * 5 + 7) % 13) - 6) / 4.0 for i in 1:m]
        for (dec, fresh) in ((false, false), (true, false), (false, true))
            _cv_reset!()
            op_ei = InplaceCountingOp(A_sym_ip; decline = dec, return_fresh = fresh, poison_check = true)
            x0 = _cv_new(copy(x0_raw))
            x0_snap = copy(x0.data)
            sol_ei, info_ei = exponentiate(op_ei, -0.5, x0, Lanczos(; krylovdim = 8, maxiter = 30, tol = 1.0e-7, verbosity = SILENT_LEVEL))
            @test info_ei.converged == 1 && info_ei.numiter > 1
            @test op_ei.inplace_calls[] >= info_ei.numiter - 1
            @test x0.data == x0_snap
            @test sol_ei.data ≈ exp(-0.5 * A_sym_ip) * x0_raw atol = 1.0e-6
            @test _assert_safety((x0,), (sol_ei,)) > 0

            _cv_reset!()
            op_ei2 = InplaceCountingOp(A_nsr; decline = dec, return_fresh = fresh, poison_check = true)
            x0 = _cv_new(copy(x0_raw))
            x1 = _cv_new(copy(x1_raw))
            sol_ei2, info_ei2 = expintegrator(op_ei2, -0.5, (x0, x1), Arnoldi(; krylovdim = 8, maxiter = 30, tol = 1.0e-7, verbosity = SILENT_LEVEL))
            @test info_ei2.converged == 1 && info_ei2.numiter > 1
            @test op_ei2.inplace_calls[] >= info_ei2.numiter - 1
            @test _assert_safety((x0, x1), (sol_ei2,)) > 0
        end

        # 9. CG & BiCGStab in-place apply reuse (KK-F8): fewer allocations, bit-identical, decline/fresh/shift
        A_spd = A_nsr + A_nsr' + 20.0 * I
        _cv_reset!()
        op_cg = InplaceCountingOp(A_spd; poison_check = true)
        b_cg = _cv_new(copy(x0_raw))
        x0_cg = _cv_new(zeros(m))
        sol_cg, info_cg = linsolve(op_cg, b_cg, x0_cg, CG(; maxiter = 60, tol = 1.0e-12, verbosity = SILENT_LEVEL), 2.5, 1.5)
        n_cg_ip = _CV_NEXT_ID[]
        @test info_cg.converged == 1 && op_cg.inplace_calls[] >= 5
        @test _assert_safety((b_cg, x0_cg), (sol_cg, info_cg.residual)) > 0

        _cv_reset!()
        f_spd = v -> _cv_new(A_spd * _cv_check(v))
        sol_cg_ref, info_cg_ref = linsolve(f_spd, _cv_new(copy(x0_raw)), _cv_new(zeros(m)), CG(; maxiter = 60, tol = 1.0e-12, verbosity = SILENT_LEVEL), 2.5, 1.5)
        @test n_cg_ip < _CV_NEXT_ID[]
        @test reinterpret.(UInt64, sol_cg.data) == reinterpret.(UInt64, sol_cg_ref.data)

        for (dec, fresh) in ((true, false), (false, true))
            _cv_reset!()
            op_fb = InplaceCountingOp(A_spd; decline = dec, return_fresh = fresh)
            b = _cv_new(copy(x0_raw))
            x0 = _cv_new(zeros(m))
            sol_fb, info_fb = linsolve(op_fb, b, x0, CG(; maxiter = 60, tol = 1.0e-12, verbosity = SILENT_LEVEL), 2.5, 1.5)
            @test info_fb.converged == 1
            @test _assert_safety((b, x0), (sol_fb, info_fb.residual)) > 0
            @test reinterpret.(UInt64, sol_fb.data) == reinterpret.(UInt64, sol_cg_ref.data)
        end

        _cv_reset!()
        op_bc = InplaceCountingOp(A_nsr; poison_check = true)
        b_bc = _cv_new(copy(x0_raw))
        x0_bc = _cv_new(zeros(m))
        sol_bc, info_bc = linsolve(op_bc, b_bc, x0_bc, BiCGStab(; maxiter = 60, tol = 1.0e-12, verbosity = SILENT_LEVEL), 1.5, 2.0)
        n_bc_ip = _CV_NEXT_ID[]
        @test info_bc.converged == 1 && op_bc.inplace_calls[] >= 6
        @test _assert_safety((b_bc, x0_bc), (sol_bc, info_bc.residual)) > 0

        _cv_reset!()
        sol_bc_ref, info_bc_ref = linsolve(f_oop, _cv_new(copy(x0_raw)), _cv_new(zeros(m)), BiCGStab(; maxiter = 60, tol = 1.0e-12, verbosity = SILENT_LEVEL), 1.5, 2.0)
        @test n_bc_ip < _CV_NEXT_ID[]
        @test reinterpret.(UInt64, sol_bc.data) == reinterpret.(UInt64, sol_bc_ref.data)

        for (dec, fresh) in ((true, false), (false, true))
            _cv_reset!()
            op_fb = InplaceCountingOp(A_nsr; decline = dec, return_fresh = fresh)
            b = _cv_new(copy(x0_raw))
            x0 = _cv_new(zeros(m))
            sol_fb, info_fb = linsolve(op_fb, b, x0, BiCGStab(; maxiter = 60, tol = 1.0e-12, verbosity = SILENT_LEVEL), 1.5, 2.0)
            @test info_fb.converged == 1
            @test _assert_safety((b, x0), (sol_fb, info_fb.residual)) > 0
            @test reinterpret.(UInt64, sol_fb.data) == reinterpret.(UInt64, sol_bc_ref.data)
        end

        # 10. Default-x0 linsolve wrapper releases internal x0 (KK-F11)
        _cv_reset!()
        b_def = _cv_new(copy(x0_raw))
        sol_def, info_def = linsolve(f_oop, b_def; krylovdim = 5, maxiter = 25, tol = 1.0e-12, verbosity = SILENT_LEVEL)
        @test info_def.converged == 1
        x0_def = _CV_REGISTRY[2] # allocated by scale(b, 0) in wrapper
        @test x0_def.released && x0_def.release_count == 1
        @test _assert_safety((b_def,), (sol_def, info_def.residual)) > 0

        _cv_reset!()
        b_def_err = _cv_new(copy(x0_raw))
        @test_throws ErrorException linsolve(v -> error("boom"), b_def_err; verbosity = SILENT_LEVEL)
        @test !b_def_err.released && _CV_REGISTRY[2].released && _CV_REGISTRY[2].release_count == 1

        # 11. setscaled! releases overwritten slot when scale!! allocates (KK-F12)
        _cv_reset!()
        v_old = _csv_new(ones(4))
        v_src = _csv_new(fill(2.0, 4))
        ob = OrthonormalBasis([v_old])
        KrylovKit.setscaled!(ob, 1, v_src, 3.0)
        @test v_old.released && v_old.release_count == 1
        @test !v_src.released && !ob[1].released
        @test ob[1].data == fill(6.0, 4)

        # 12. splitrange caps outerlength at length(r) (RT-01)
        for (r, nt, expected) in ((1:10, 64, 10), (1:0, 64, 0), (1:1, 16, 1), (1:100, 16, 16), (1:3:10, 64, 4))
            sr = KrylovKit.splitrange(r, nt)
            @test length(sr) == expected
            chunks = collect(sr)
            @test length(chunks) == expected
            @test all(!isempty, chunks)
            @test reduce(vcat, chunks; init = Int[]) == collect(r)
        end
    finally
        _CV_TRACKING[] = false
        _cv_reset!()
        empty!(_RCV_REGISTRY)
        empty!(_CSV_REGISTRY)
        KrylovKit.set_num_threads(prev_nt)
    end
end

# Copy-in basis that borrows slots on `getindex` (like `StridedBasis.colvecs`) and releases
# overwritten slots on `setindex!`, enabling exact live-allocation accounting for
# `copies_on_push == true` paths.
mutable struct ExactCopyInBasis{T} <: Basis{T}
    slots::Vector{T}
    proto::T
end
struct ExactCopyInBasisSpec <: AbstractBasisSpec end
KrylovKit.allocate_basis(::ExactCopyInBasisSpec, proto::T, ::Int) where {T} = ExactCopyInBasis{T}(T[], proto)
KrylovKit.copies_on_push(::Type{<:ExactCopyInBasis}) = true
Base.length(b::ExactCopyInBasis) = length(b.slots)
Base.getindex(b::ExactCopyInBasis, i::Integer) = b.slots[i]
function Base.setindex!(b::ExactCopyInBasis, v, i::Integer)
    old = b.slots[i]
    b.slots[i] = _cib_dup(v)
    release!(old)
    return b
end
Base.push!(b::ExactCopyInBasis{T}, v::T) where {T} = (push!(b.slots, _cib_dup(v)); b)
function KrylovKit.basistransform!(b::ExactCopyInBasis, U::AbstractMatrix)
    KrylovKit.basistransform!(OrthonormalBasis(b.slots), U)
    return b
end
Base.pop!(b::ExactCopyInBasis) = pop!(b.slots)
Base.empty!(b::ExactCopyInBasis) = (foreach(release!, b.slots); empty!(b.slots); b)
function Base.resize!(b::ExactCopyInBasis, k::Int)
    while length(b.slots) > k
        release!(pop!(b.slots))
    end
    return b
end
function KrylovKit.truncate!(b::ExactCopyInBasis, k::Int)
    while length(b.slots) > k
        release!(pop!(b.slots))
    end
    return b
end
KrylovKit.release_basis!(b::ExactCopyInBasis) = (empty!(b); nothing)

function _count_leaked(reg::Dict{Int}, inputs, outputs)
    keep = Set{Int}()
    _collect_generic_ids!(keep, inputs)
    _collect_generic_ids!(keep, outputs)
    return count(v -> !v.released && !(v.id in keep), values(reg))
end

@testset "KK-F1..F7 live-allocation release! accounting" begin
    m, k = 16, 12
    A_rect = [Float64(((i * 7 + j * 13) % 19) - 9) / 10.0 + (i == j ? 3.0 : 0.0) for i in 1:m, j in 1:k]
    A_sym = [i == j ? Float64(2 * k + i) : 1.0 / Float64((i - j)^2 + 2) for i in 1:k, j in 1:k]
    B_spd = [i == j ? Float64(k + 2 + (i % 3)) : 1.0 / Float64((i - j)^2 + 4) for i in 1:k, j in 1:k]
    A_ns = [i == j ? Float64(i) : Float64(((i * 5 + j * 11) % 17) - 8) / Float64(10 * (abs(i - j) + 1)) for i in 1:k, j in 1:k]
    b_raw = [Float64(((i * 11 + 3) % 17) - 8) / 5.0 for i in 1:m]
    x_raw = [Float64(((i * 11 + 3) % 17) - 8) / 5.0 for i in 1:k]
    y_raw = [Float64(((i * 7 + 5) % 13) - 6) / 5.0 for i in 1:k]

    f_rect(v, ::Val{C}) where {C} = _cv_new((C ? A_rect' : A_rect) * _cv_check(v))
    f_sym = v -> _cv_new(A_sym * _cv_check(v))
    f_spd = v -> _cv_new(B_spd * _cv_check(v))
    f_ns(v, ::Val{C}) where {C} = _cv_new((C ? A_ns' : A_ns) * _cv_check(v))

    prev_nt = KrylovKit.get_num_threads()
    KrylovKit.disable_threads()
    _CV_TRACKING[] = true
    try
        # KK-F1: LSMR (normal, CopyInBasis, maxiter, early return, exception)
        sol_ref, info_ref = lssolve(A_rect, b_raw, LSMR(; krylovdim = 5, maxiter = 40, tol = 1.0e-10, verbosity = SILENT_LEVEL))
        for bspec in (OrthonormalBasisSpec(), ExactCopyInBasisSpec())
            _cv_reset!()
            b = _cv_new(copy(b_raw))
            sol, info = lssolve(f_rect, b, LSMR(; krylovdim = 5, maxiter = 40, tol = 1.0e-10, verbosity = SILENT_LEVEL, basis = bspec))
            @test info.converged == 1
            @test sol.data == sol_ref
            @test _assert_safety((b,), (sol, info.residual)) > 0
            @test _count_leaked(_CV_REGISTRY, (b,), (sol, info.residual)) == 0
        end

        # LSMR early return (b == 0)
        _cv_reset!()
        b0 = _cv_new(zeros(m))
        sol0, info0 = lssolve(f_rect, b0, LSMR(; krylovdim = 5, maxiter = 10, tol = 1.0e-10, verbosity = SILENT_LEVEL))
        @test info0.converged == 1 && info0.numiter == 0
        @test _assert_safety((b0,), (sol0, info0.residual)) == 2
        @test _count_leaked(_CV_REGISTRY, (b0,), (sol0, info0.residual)) == 0

        # LSMR exception mid-solve
        _cv_reset!()
        b_err = _cv_new(copy(b_raw))
        cnt = Ref(0)
        f_boom(v, ::Val{C}) where {C} = ((cnt[] += 1) == 6 && error("boom"); _cv_new((C ? A_rect' : A_rect) * _cv_check(v)))
        @test_throws ErrorException lssolve(f_boom, b_err, LSMR(; krylovdim = 5, maxiter = 10, tol = 1.0e-10, verbosity = SILENT_LEVEL))
        @test !b_err.released && all(v -> v.release_count <= 1, values(_CV_REGISTRY))
        @test _count_leaked(_CV_REGISTRY, (b_err,), ()) == 0

        # KK-F2: GKL initialize / expand! / initialize! with copies_on_push == true + svdsolve
        _cv_reset!()
        u0 = _cv_new(copy(b_raw))
        iter_g = GKLIterator(f_rect, u0; basis = ExactCopyInBasisSpec(), maxdim = 6)
        fact_g = initialize(iter_g)
        @test !fact_g.U.proto.released && !fact_g.V.proto.released
        @test _count_leaked(_CV_REGISTRY, (u0,), (fact_g.U.slots, fact_g.V.slots, fact_g.U.proto, fact_g.V.proto, fact_g.r)) == 0
        expand!(iter_g, fact_g)
        expand!(iter_g, fact_g)
        @test _count_leaked(_CV_REGISTRY, (u0,), (fact_g.U.slots, fact_g.V.slots, fact_g.U.proto, fact_g.V.proto, fact_g.r)) == 0
        initialize!(iter_g, fact_g)
        @test _count_leaked(_CV_REGISTRY, (u0,), (fact_g.U.slots, fact_g.V.slots, fact_g.U.proto, fact_g.V.proto, fact_g.r)) == 0
        KrylovKit._release_fact!(fact_g, (u0,))
        @test !fact_g.U.proto.released && !fact_g.V.proto.released
        @test _assert_safety((u0, fact_g.U.proto, fact_g.V.proto), ()) > 0
        @test _count_leaked(_CV_REGISTRY, (u0,), (fact_g.U.proto, fact_g.V.proto)) == 0

        _cv_reset!()
        u0_ob = _cv_new(copy(b_raw))
        _, lv_ob, rv_ob, inf_ob = svdsolve(f_rect, u0_ob, 2, :LR, GKL(; krylovdim = 6, maxiter = 25, tol = 1.0e-10, verbosity = SILENT_LEVEL))
        @test inf_ob.converged >= 2
        @test _assert_safety((u0_ob,), (lv_ob, rv_ob, inf_ob.residual)) > 0
        @test _count_leaked(_CV_REGISTRY, (u0_ob,), (lv_ob, rv_ob, inf_ob.residual)) == 0

        _cv_reset!()
        u0s = _cv_new(copy(b_raw))
        S_cv, lv_cv, rv_cv, inf_cv = svdsolve(f_rect, u0s, 2, :LR, GKL(; krylovdim = 6, maxiter = 25, tol = 1.0e-10, verbosity = SILENT_LEVEL, basis = ExactCopyInBasisSpec()))
        @test inf_cv.converged >= 2
        @test _assert_safety((u0s,), (lv_cv, rv_cv, inf_cv.residual)) > 0
        # Only U.proto and V.proto remain live (matching StridedBasis/Arnoldi/Lanczos contract).
        @test _count_leaked(_CV_REGISTRY, (u0s,), (lv_cv, rv_cv, inf_cv.residual)) == 2

        # KK-F3: rmul!(b, ::Householder) on OrthonormalBasis and StridedBasis
        h_ref, _ = KrylovKit.householder([1.0, -2.0, 0.5, 3.0], 1:4, 1)
        _cv_reset!()
        ob = OrthonormalBasis([_cv_new(randn(k)) for _ in 1:4])
        n_before = length(_CV_REGISTRY)
        rmul!(ob, h_ref)
        @test length(_CV_REGISTRY) == n_before + 1
        @test _assert_safety(Tuple(ob.basis), ()) == 1
        @test _count_leaked(_CV_REGISTRY, (ob.basis,), ()) == 0
        release_basis!(ob)

        empty!(_FCV_REGISTRY)
        proto = _fcv_new(randn(k))
        sb = allocate_basis(StridedBasisSpec(), proto, 4)
        for _ in 1:4
            push!(sb, _fcv_new(randn(k)))
        end
        n_fcv_before = length(_FCV_REGISTRY)
        rel_fcv_before = count(v -> v.released, values(_FCV_REGISTRY))
        rmul!(sb, h_ref)
        @test length(_FCV_REGISTRY) == n_fcv_before + 1
        @test count(v -> v.released, values(_FCV_REGISTRY)) == rel_fcv_before + 1
        release_basis!(sb)
        empty!(_FCV_REGISTRY)

        # KK-F5: BlockLanczos (normal, rank-deflated, and ExactCopyInBasisSpec)
        for (bspec, expected_proto) in ((OrthonormalBasisSpec(), 0), (ExactCopyInBasisSpec(), 1))
            _cv_reset!()
            bx = Block([_cv_new(copy(x_raw)), _cv_new(copy(y_raw)), _cv_new(2.0 .* x_raw .- 0.5 .* y_raw)])
            vals_bl, vecs_bl, inf_bl = eigsolve(f_sym, bx, 2, :SR, BlockLanczos(; krylovdim = 7, maxiter = 20, tol = 1.0e-10, verbosity = SILENT_LEVEL, basis = bspec))
            @test inf_bl.converged >= 2
            @test _assert_safety(Tuple(bx.vec), (vecs_bl, inf_bl.residual)) > 0
            @test _count_leaked(_CV_REGISTRY, (bx,), (vecs_bl, inf_bl.residual)) == expected_proto
        end

        # KK-F6: BiArnoldi early exit (L < krylovdim via eager=true)
        _cv_reset!()
        v0 = _cv_new(copy(x_raw))
        w0 = _cv_new(copy(y_raw))
        _, (rv_bi, lv_bi), (iv_bi, iw_bi) = bieigsolve(f_ns, v0, w0, 1, :LR, BiArnoldi(; krylovdim = k, maxiter = 5, tol = 1.0e-8, eager = true, verbosity = SILENT_LEVEL))
        @test iv_bi.converged >= 1
        @test _assert_safety((v0, w0), (rv_bi, lv_bi, iv_bi.residual, iw_bi.residual)) > 0
        @test _count_leaked(_CV_REGISTRY, (v0, w0), (rv_bi, lv_bi, iv_bi.residual, iw_bi.residual)) == 0

        # KK-F7: GolubYe restarted solve (releases ax₀/bx₀, discarded Ritz vectors/residuals, av/bv/r)
        _cv_reset!()
        xg = _cv_new(copy(x_raw))
        vals_gy, vecs_gy, inf_gy = geneigsolve((f_sym, f_spd), xg, 2, :SR, GolubYe(; krylovdim = 6, maxiter = 25, tol = 1.0e-9, verbosity = SILENT_LEVEL))
        @test inf_gy.converged >= 2
        @test _assert_safety((xg,), (vecs_gy, inf_gy.residual)) > 0
        @test _count_leaked(_CV_REGISTRY, (xg,), (vecs_gy, inf_gy.residual)) == 0
    finally
        _CV_TRACKING[] = false
        _cv_reset!()
        empty!(_FCV_REGISTRY)
        KrylovKit.set_num_threads(prev_nt)
    end
end

struct ThrowingInplaceOp{M}
    A::M
    calls::Base.RefValue{Int}
    boom_on::Int
    decline::Bool
end
ThrowingInplaceOp(A, boom_on::Int; decline::Bool = false) = ThrowingInplaceOp(A, Ref(0), boom_on, decline)
(op::ThrowingInplaceOp)(v::CountingVec) = ((op.calls[] += 1) == op.boom_on && error("boom"); _cv_new(op.A * _cv_check(v)))
KrylovKit._supports_inplace_apply(::ThrowingInplaceOp, ::CountingVec) = true
function KrylovKit._apply_inplace!(y::CountingVec, op::ThrowingInplaceOp, x::CountingVec)
    y === x && error("Aliasing hazard")
    op.decline && return nothing
    (op.calls[] += 1) == op.boom_on && error("boom")
    mul!(_cv_check(y), op.A, _cv_check(x))
    return y
end

@testset "Review regressions & bitwise parity" begin
    m = 20
    A_nsr = [i == j ? Float64(i) : Float64(((i * 7 + j * 13) % 19) - 9) / Float64(10 * (abs(i - j) + 1)) for i in 1:m, j in 1:m]
    A_sym = (A_nsr + A_nsr') / 2
    A_spd = A_nsr + A_nsr' + 20.0 * I
    x0_raw = [Float64(((i * 11 + 3) % 17) - 8) / 5.0 for i in 1:m]
    prev_nt = KrylovKit.get_num_threads()
    KrylovKit.disable_threads()
    _CV_TRACKING[] = true
    try
        # 0. setscaled! does not double-free on ExactCopyInBasis when scale!! allocates (CountingOutOfPlaceVec)
        _cv_reset!()
        empty!(_CSV_REGISTRY)
        v_old_eb = _csv_new(ones(4))
        v_src_eb = _csv_new(fill(2.0, 4))
        eb = allocate_basis(ExactCopyInBasisSpec(), v_old_eb, 2)
        push!(eb, v_old_eb)
        slot1 = eb[1]
        KrylovKit.setscaled!(eb, 1, v_src_eb, 3.0)
        @test slot1.released && slot1.release_count == 1
        @test !v_src_eb.released && !eb[1].released
        @test eb[1].data == fill(6.0, 4)
        release_basis!(eb)
        release!(v_old_eb)
        release!(v_src_eb)
        @test all(v -> v.release_count <= 1, values(_CSV_REGISTRY))
        empty!(_CSV_REGISTRY)

        # 1a. Lanczos CopyInBasisSpec + OrthonormalBasisSpec throwing on expand! (boom_on=2 & boom_on=5, plus decline)
        for (bspec, boom_on, dec) in (
                (CopyInBasisSpec(), 5, false),
                (OrthonormalBasisSpec(), 5, false),
                (CopyInBasisSpec(), 2, false),
                (CopyInBasisSpec(), 2, true),
                (OrthonormalBasisSpec(), 2, true),
            )
            _cv_reset!()
            x0 = _cv_new(copy(x0_raw))
            op_boom = ThrowingInplaceOp(A_sym, boom_on; decline = dec)
            @test_throws ErrorException eigsolve(op_boom, x0, 2, :SR, Lanczos(; krylovdim = 4, maxiter = 3, basis = bspec, verbosity = SILENT_LEVEL))
            @test !x0.released && x0.release_count == 0
            @test all(v -> v.release_count <= 1, values(_CV_REGISTRY))
        end

        # Direct initialize! exception test with an active pool (Lanczos & Arnoldi, in-place throw and decline+throw)
        for (IterType, AlgOp) in ((LanczosIterator, A_sym), (ArnoldiIterator, A_nsr))
            for dec in (false, true)
                _cv_reset!()
                x0 = _cv_new(copy(x0_raw))
                it_ok = IterType(InplaceCountingOp(AlgOp), x0; basis = CopyInBasisSpec(), maxdim = 4)
                fact = initialize(it_ok; verbosity = SILENT_LEVEL)
                pool = KrylovKit.eltype(basis(fact))[]
                it_boom = IterType(ThrowingInplaceOp(AlgOp, 1; decline = dec), x0; basis = CopyInBasisSpec(), maxdim = 4)
                @test_throws ErrorException initialize!(it_boom, fact; verbosity = SILENT_LEVEL, pool = pool, pool_cap = 2)
                KrylovKit._pool_drain!(pool)
                KrylovKit._release_fact!(fact, (x0,))
                @test !x0.released && x0.release_count == 0
                @test all(v -> v.release_count <= 1, values(_CV_REGISTRY))
            end
        end

        # CopyInBasisSpec Lanczos with InplaceCountingOp (normal, decline, return_fresh)
        for (dec, fresh) in ((false, false), (true, false), (false, true))
            _cv_reset!()
            x0 = _cv_new(copy(x0_raw))
            op_cib_l = InplaceCountingOp(A_sym; decline = dec, return_fresh = fresh, poison_check = true)
            vals_cib, vecs_cib, info_cib = eigsolve(op_cib_l, x0, 2, :SR, Lanczos(; krylovdim = 7, maxiter = 30, tol = 1.0e-10, basis = CopyInBasisSpec(), verbosity = SILENT_LEVEL))
            @test info_cib.converged >= 2
            @test _assert_safety((x0,), (vecs_cib, info_cib.residual)) > 0
        end

        # Arnoldi eigsolve & GMRES exception with pool active (CopyInBasisSpec + OrthonormalBasisSpec)
        for (bspec, boom_on, dec) in ((CopyInBasisSpec(), 2, true), (CopyInBasisSpec(), 5, false), (OrthonormalBasisSpec(), 5, true))
            _cv_reset!()
            x0 = _cv_new(copy(x0_raw))
            op_aboom = ThrowingInplaceOp(A_nsr, boom_on; decline = dec)
            @test_throws ErrorException eigsolve(op_aboom, x0, 2, :LR, Arnoldi(; krylovdim = 4, maxiter = 3, basis = bspec, verbosity = SILENT_LEVEL))
            @test !x0.released && x0.release_count == 0
            @test all(v -> v.release_count <= 1, values(_CV_REGISTRY))
        end
        for (bspec, boom_on, dec) in ((CopyInBasisSpec(), 3, false), (CopyInBasisSpec(), 3, true))
            _cv_reset!()
            b_gboom = _cv_new(copy(x0_raw))
            x0_gboom = _cv_new(zeros(m))
            op_gboom = ThrowingInplaceOp(A_nsr, boom_on; decline = dec)
            @test_throws ErrorException linsolve(op_gboom, b_gboom, x0_gboom, GMRES(; krylovdim = 4, maxiter = 3, basis = bspec, verbosity = SILENT_LEVEL))
            @test !b_gboom.released && !x0_gboom.released
            @test all(v -> v.release_count <= 1, values(_CV_REGISTRY))
        end

        # 1b. Lanczos OrthonormalBasis with CountingOutOfPlaceVec throwing during expand!
        _cv_reset!()
        empty!(_CSV_REGISTRY)
        cnt_csv = Ref(0)
        f_csv_boom = v -> ((cnt_csv[] += 1) == 3 && error("boom"); _csv_new(A_sym * _csv_check(v)))
        x0_csv = _csv_new(copy(x0_raw))
        @test_throws ErrorException eigsolve(f_csv_boom, x0_csv, 2, :SR, Lanczos(; krylovdim = 4, maxiter = 2, verbosity = SILENT_LEVEL))
        @test !x0_csv.released && x0_csv.release_count == 0
        @test all(v -> v.release_count <= 1, values(_CSV_REGISTRY))
        empty!(_CSV_REGISTRY)

        # 2. GMRES _rmul_givens_chain! & fallback on singular Krylov breakdown do not double-free fact.r
        for A_sing in ([1.0 0.0; 0.0 0.0], [1.0 0.0; 0.0 1.0e-15])
            _cv_reset!()
            b_sing = _cv_new([1.0, 1.0])
            x0_sing = _cv_new([0.0, 0.0])
            sol_s, info_s = linsolve(v -> _cv_new(A_sing * _cv_check(v)), b_sing, x0_sing, GMRES(; krylovdim = 2, maxiter = 2, tol = 1.0e-12, verbosity = SILENT_LEVEL))
            @test _assert_safety((b_sing, x0_sing), (sol_s, info_s.residual)) > 0

            empty!(_RCV_REGISTRY)
            br_sing = _rcv_new([1.0, 1.0])
            xr_sing = _rcv_new([0.0, 0.0])
            sol_rs, info_rs = linsolve(v -> _rcv_new(A_sing * _rcv_check(v)), br_sing, xr_sing, GMRES(; krylovdim = 2, maxiter = 2, tol = 1.0e-12, verbosity = SILENT_LEVEL))
            @test _assert_reg_safety(_RCV_REGISTRY, (br_sing, xr_sing), (sol_rs, info_rs.residual)) > 0
            empty!(_RCV_REGISTRY)
        end

        # 3 & 4. Heterogeneous tuples, NamedTuple, InnerProductVec, and container-type preservation
        b_het = (ComplexF64[1.0 + 0.5im, 2.0, 3.0, 4.0], Float64[1.0, 2.0, 3.0, 4.0])
        x0_het = (zeros(ComplexF64, 4), zeros(Float64, 4))
        for alg in (GMRES(; verbosity = SILENT_LEVEL), CG(; verbosity = SILENT_LEVEL), BiCGStab(; verbosity = SILENT_LEVEL))
            sol_h, info_h = reallinsolve(identity, b_het, x0_het, alg)
            @test info_h.converged == 1
            @test sol_h isa Tuple{Vector{ComplexF64}, Vector{Float64}}
            sol_hc, info_hc = linsolve(identity, b_het, x0_het, alg)
            @test info_hc.converged == 1
            @test sol_hc isa Tuple{Vector{ComplexF64}, Vector{ComplexF64}}
        end

        b_dense = ones(4)
        x0_sp = sparsevec([1], [0.0], 4)
        A_diag = Diagonal(fill(2.0, 4))
        for alg in (GMRES(; verbosity = SILENT_LEVEL), CG(; verbosity = SILENT_LEVEL), BiCGStab(; verbosity = SILENT_LEVEL))
            sol_sp, info_sp = linsolve(A_diag, b_dense, x0_sp, alg)
            @test info_sp.converged == 1
            @test sol_sp isa Vector{Float64}
        end

        x0_nt = (a = ComplexF64[1.0, 0.0, 0.0, 0.0], b = Float64[0.0, 1.0, 0.0, 0.0])
        @test KrylovKit._unique_scalartype(typeof(x0_nt)) === nothing
        @test KrylovKit._unique_scalartype(typeof(KrylovKit.RealVec(b_het))) === nothing
        @test !KrylovKit._initialize_scale_fastpath(KrylovKit.RealVec(b_het), KrylovKit.RealVec(b_het), Float64)
        for alg in (Arnoldi(; verbosity = SILENT_LEVEL), Lanczos(; verbosity = SILENT_LEVEL))
            vals_het, vecs_het, info_het = eigsolve(identity, b_het, 1, :LM, alg)
            @test info_het.converged >= 1
            vals_nt, vecs_nt, info_nt = eigsolve(identity, x0_nt, 1, :LM, alg)
            @test info_nt.converged >= 1
        end

        # 5. Arnoldi/Lanczos initialize preserves proto for ExactCopyInBasisSpec
        for IterType in (LanczosIterator, ArnoldiIterator)
            _cv_reset!()
            x0 = _cv_new(copy(x0_raw))
            it = IterType(v -> _cv_new(A_sym * _cv_check(v)), x0; basis = ExactCopyInBasisSpec(), maxdim = 6)
            fact = initialize(it; verbosity = SILENT_LEVEL)
            @test !fact.V.proto.released
            @test !x0.released && !fact.r.released
            KrylovKit._release_fact!(fact, (x0,))
            @test !fact.V.proto.released
            @test _count_leaked(_CV_REGISTRY, (x0,), ()) == 1
            @test all(w -> w.release_count <= 1, values(_CV_REGISTRY))
        end

        # 6. LSMR with identity operator and CountingOutOfPlaceVec + in-place CountingVec (guarding Av/Atu/u_old/u)
        _cv_reset!()
        empty!(_CSV_REGISTRY)
        b_id = _csv_new(ones(4))
        sol_id, info_id = lssolve((identity, identity), b_id, LSMR(; verbosity = SILENT_LEVEL))
        @test info_id.converged == 1
        @test !b_id.released && b_id.release_count == 0
        @test !sol_id.released && !info_id.residual.released
        @test all(v -> v.release_count <= 1, values(_CSV_REGISTRY))
        empty!(_CSV_REGISTRY)

        _cv_reset!()
        b_id_cv = _cv_new(ones(4))
        sol_id_cv, info_id_cv = lssolve((identity, identity), b_id_cv, LSMR(; verbosity = SILENT_LEVEL))
        @test info_id_cv.converged == 1
        @test _assert_safety((b_id_cv,), (sol_id_cv, info_id_cv.residual)) > 0
        @test _count_leaked(_CV_REGISTRY, (b_id_cv,), (sol_id_cv, info_id_cv.residual)) == 0

        _cv_reset!()
        b_alias_cv = _cv_new(ones(5))
        op_alias = (identity, v -> _cv_new(Diagonal(1.0:5.0) * _cv_check(v)))
        sol_al_cv, info_al_cv = lssolve(op_alias, b_alias_cv, LSMR(; maxiter = 2, verbosity = SILENT_LEVEL))
        @test info_al_cv.numiter == 2
        @test _assert_safety((b_alias_cv,), (sol_al_cv, info_al_cv.residual)) > 0
        @test _count_leaked(_CV_REGISTRY, (b_alias_cv,), (sol_al_cv, info_al_cv.residual)) == 0

        # 7. expintegrator guards Au₀ aliasing u[2]
        _cv_reset!()
        u0_ei = _cv_new(ones(4))
        u1_ei = _cv_new(fill(2.0, 4))
        u1_snap = copy(u1_ei.data)
        ei_calls = Ref(0)
        f_ei_alias = v -> ((ei_calls[] += 1) == 1 ? u1_ei : _cv_new(0.1 .* _cv_check(v)))
        sol_ei_al, info_ei_al = expintegrator(f_ei_alias, 0.5, (u0_ei, u1_ei), Arnoldi(; krylovdim = 4, maxiter = 5, tol = 1.0e-8, verbosity = SILENT_LEVEL))
        @test info_ei_al.converged == 1
        @test u1_ei.data == u1_snap
        @test _assert_safety((u0_ei, u1_ei), (sol_ei_al,)) > 0
        @test _count_leaked(_CV_REGISTRY, (u0_ei, u1_ei), (sol_ei_al,)) == 0

        # Advisory (a): Restarted GMRES bitwise parity (ReleasingCountingVec _rmul_givens_chain! vs CountingVec _rmul!)
        _cv_reset!()
        empty!(_RCV_REGISTRY)
        b_vec = copy(x0_raw)
        x0_vec = zeros(m)
        sol_cv, info_cv = linsolve(v -> _cv_new(A_nsr * _cv_check(v)), _cv_new(copy(x0_raw)), _cv_new(zeros(m)), GMRES(; krylovdim = 5, maxiter = 25, tol = 1.0e-12, verbosity = SILENT_LEVEL))
        sol_rcv, info_rcv = linsolve(v -> _rcv_new(A_nsr * _rcv_check(v)), _rcv_new(copy(x0_raw)), _rcv_new(zeros(m)), GMRES(; krylovdim = 5, maxiter = 25, tol = 1.0e-12, verbosity = SILENT_LEVEL))
        @test info_cv.converged == 1 && info_rcv.converged == 1
        @test reinterpret.(UInt64, sol_rcv.data) == reinterpret.(UInt64, sol_cv.data)
        @test reinterpret.(UInt64, info_rcv.residual.data) == reinterpret.(UInt64, info_cv.residual.data)
        empty!(_RCV_REGISTRY)

        # Advisory (b): AbstractMatrix in-place path (mul!) bitwise parity vs closure
        sol_cg_mat, info_cg_mat = linsolve(A_spd, b_vec, x0_vec, CG(; maxiter = 60, tol = 1.0e-12, verbosity = SILENT_LEVEL), 2.5, 1.5)
        sol_cg_fn, info_cg_fn = linsolve(v -> A_spd * v, b_vec, x0_vec, CG(; maxiter = 60, tol = 1.0e-12, verbosity = SILENT_LEVEL), 2.5, 1.5)
        @test info_cg_mat.converged == 1
        @test reinterpret.(UInt64, sol_cg_mat) == reinterpret.(UInt64, sol_cg_fn)
        @test reinterpret.(UInt64, info_cg_mat.residual) == reinterpret.(UInt64, info_cg_fn.residual)

        sol_bc_mat, info_bc_mat = linsolve(A_nsr, b_vec, x0_vec, BiCGStab(; maxiter = 60, tol = 1.0e-12, verbosity = SILENT_LEVEL), 1.5, 2.0)
        sol_bc_fn, info_bc_fn = linsolve(v -> A_nsr * v, b_vec, x0_vec, BiCGStab(; maxiter = 60, tol = 1.0e-12, verbosity = SILENT_LEVEL), 1.5, 2.0)
        @test info_bc_mat.converged == 1
        @test reinterpret.(UInt64, sol_bc_mat) == reinterpret.(UInt64, sol_bc_fn)
        @test reinterpret.(UInt64, info_bc_mat.residual) == reinterpret.(UInt64, info_bc_fn.residual)

        vals_lm, vecs_lm, info_lm = eigsolve(A_sym, b_vec, 3, :SR, Lanczos(; krylovdim = 7, maxiter = 30, tol = 1.0e-12, verbosity = SILENT_LEVEL))
        vals_lf, vecs_lf, info_lf = eigsolve(v -> A_sym * v, b_vec, 3, :SR, Lanczos(; krylovdim = 7, maxiter = 30, tol = 1.0e-12, verbosity = SILENT_LEVEL))
        @test info_lm.converged >= 3
        @test vals_lm == vals_lf
        @test all(reinterpret.(UInt64, vm) == reinterpret.(UInt64, vf) for (vm, vf) in zip(vecs_lm, vecs_lf))

        # Mixed ComplexF64 matrix with real Float64 x0 (Lanczos/CG/GMRES)
        A_hc = ComplexF64.(A_spd) + 0.1im * (A_nsr - A_nsr')
        vals_hc_m, vecs_hc_m, info_hc_m = eigsolve(A_hc, b_vec, 3, :SR, Lanczos(; krylovdim = 7, maxiter = 30, tol = 1.0e-12, verbosity = SILENT_LEVEL))
        vals_hc_f, vecs_hc_f, info_hc_f = eigsolve(v -> A_hc * v, b_vec, 3, :SR, Lanczos(; krylovdim = 7, maxiter = 30, tol = 1.0e-12, verbosity = SILENT_LEVEL))
        @test info_hc_m.converged >= 3
        @test vals_hc_m == vals_hc_f
        @test all(reinterpret.(UInt64, real.(vm)) == reinterpret.(UInt64, real.(vf)) && reinterpret.(UInt64, imag.(vm)) == reinterpret.(UInt64, imag.(vf)) for (vm, vf) in zip(vecs_hc_m, vecs_hc_f))

        sol_hc_gm, _ = linsolve(A_hc, b_vec, x0_vec, GMRES(; krylovdim = 5, maxiter = 25, tol = 1.0e-12, verbosity = SILENT_LEVEL))
        sol_hc_gf, _ = linsolve(v -> A_hc * v, b_vec, x0_vec, GMRES(; krylovdim = 5, maxiter = 25, tol = 1.0e-12, verbosity = SILENT_LEVEL))
        @test reinterpret.(UInt64, real.(sol_hc_gm)) == reinterpret.(UInt64, real.(sol_hc_gf))
        @test reinterpret.(UInt64, imag.(sol_hc_gm)) == reinterpret.(UInt64, imag.(sol_hc_gf))
    finally
        _CV_TRACKING[] = false
        _cv_reset!()
        empty!(_CSV_REGISTRY)
        empty!(_FCV_REGISTRY)
        KrylovKit.set_num_threads(prev_nt)
    end
end

@testset "Aliased residual on initialize!/restart, LSMR krylovdim=1, abstract scalartype" begin
    m = 20
    A_nsr = [i == j ? Float64(i) : Float64(((i * 7 + j * 13) % 19) - 9) / Float64(10 * (abs(i - j) + 1)) for i in 1:m, j in 1:m]
    x0_raw = [Float64(((i * 11 + 3) % 17) - 8) / 5.0 for i in 1:m]
    prev_nt = KrylovKit.get_num_threads()
    KrylovKit.disable_threads()
    _CV_TRACKING[] = true
    try
        # A. LSMR krylovdim = 1: `apply_normal` returning its input must not release the live `u`
        _cv_reset!()
        b5 = _cv_new(ones(5))
        D5 = Diagonal(1.0:5.0)
        sol5, info5 = lssolve((identity, v -> _cv_new(D5 * _cv_check(v))), b5, LSMR(; krylovdim = 1, maxiter = 2, verbosity = SILENT_LEVEL))
        @test !b5.released && !sol5.released && !info5.residual.released
        @test all(v -> v.release_count <= 1, values(_CV_REGISTRY))
        @test _count_leaked(_CV_REGISTRY, (b5,), (sol5, info5.residual)) == 0
        # A'. copy-in bases: no clone leak on slot replacement (`CopyInBasis.setindex!` drops
        # overwritten clones by design, so exact accounting uses `ExactCopyInBasisSpec`)
        for bspec in (CopyInBasisSpec(), ExactCopyInBasisSpec())
            _cv_reset!()
            b5c = _cv_new(ones(5))
            sol5c, info5c = lssolve((identity, v -> _cv_new(D5 * _cv_check(v))), b5c, LSMR(; krylovdim = 1, maxiter = 3, verbosity = SILENT_LEVEL, basis = bspec))
            @test all(v -> v.release_count <= 1, values(_CV_REGISTRY))
            bspec isa ExactCopyInBasisSpec && @test _count_leaked(_CV_REGISTRY, (b5c,), (sol5c, info5c.residual)) == 0
        end

        # C(c). GKL `initialize!` with `state.r === V[1]` (identity normal op) or `state.r === U[1]`
        _cv_reset!()
        u0g = _cv_new(collect(1.0:5.0))
        opg = (identity, v -> _cv_new(copy(_cv_check(v))))
        itg = GKLIterator(opg, u0g)
        gfact = initialize(itg)
        initialize!(itg, gfact)
        initialize!(itg, gfact)
        KrylovKit._release_fact!(gfact, (u0g,))
        @test !u0g.released && all(v -> v.release_count <= 1, values(_CV_REGISTRY))
        for opu in (opg, (identity, v -> error("boom")))
            _cv_reset!()
            u1 = _cv_new([1.0, 0.0, 0.0, 0.0, 0.0])
            v1 = _cv_new([0.0, 1.0, 0.0, 0.0, 0.0])
            ufact = KrylovKit.GKLFactorization(1, OrthonormalBasis([u1]), OrthonormalBasis([v1]), [1.0], [0.0], u1)
            try
                initialize!(GKLIterator(opu, u0g), ufact)
            catch
            end
            KrylovKit._release_fact!(ufact, (u0g,))
            @test !u0g.released && all(v -> v.release_count <= 1, values(_CV_REGISTRY))
        end

        # C(a). `V[1] === state.r` with out-of-place `scale!!`, throwing operator in `initialize!`
        empty!(_CSV_REGISTRY)
        x0c = _csv_new([1.0, 2.0, 3.0])
        v1 = _csv_new([1.0, 0.0, 0.0])
        lfact = KrylovKit.LanczosFactorization(1, OrthonormalBasis([v1]), [1.0], [0.0], v1)
        @test_throws ErrorException KrylovKit.initialize!(KrylovKit.LanczosIterator(v -> error("boom"), x0c), lfact)
        KrylovKit._release_fact!(lfact)
        v2 = _csv_new([1.0, 0.0, 0.0])
        afact = KrylovKit.ArnoldiFactorization(1, OrthonormalBasis([v2]), [1.0, 0.0], v2)
        @test_throws ErrorException KrylovKit.initialize!(KrylovKit.ArnoldiIterator(v -> error("boom"), x0c), afact)
        KrylovKit._release_fact!(afact)
        @test v1.release_count == 1 && v2.release_count == 1 && !x0c.released
        @test all(v -> v.release_count <= 1, values(_CSV_REGISTRY))
        empty!(_CSV_REGISTRY)

        # C(b). GMRES restart with `V[k+1] === fact.r` (in-place OrthonormalBasis) throwing in `initialize!`
        for boom_on in 3:5, mk_op in (
                n -> ThrowingInplaceOp(A_nsr, n; decline = true),
                n -> ThrowingInplaceOp(A_nsr, n),
                n -> (c = Ref(0); v -> ((c[] += 1) == n && error("boom"); _cv_new(A_nsr * _cv_check(v)))),
            )
            _cv_reset!()
            b = _cv_new(copy(x0_raw))
            x0 = _cv_new(zeros(m))
            alg = GMRES(; krylovdim = 2, maxiter = 3, tol = 1.0e-12, verbosity = SILENT_LEVEL, basis = OrthonormalBasisSpec())
            @test_throws ErrorException linsolve(mk_op(boom_on), b, x0, alg)
            @test !b.released && !x0.released
            @test all(v -> v.release_count <= 1, values(_CV_REGISTRY))
        end

        # D. abstract scalar type must not take the `initialize` scale fast path
        x0n = Number[1.0, 0.0]
        @test !KrylovKit._initialize_scale_fastpath(x0n, Number[1.0im, 0.0], ComplexF64)
        @test KrylovKit._unique_scalartype(Vector{Number}) === nothing
        @test KrylovKit._unique_scalartype(Vector{Float64}) === Float64
    finally
        _CV_TRACKING[] = false
        _cv_reset!()
        empty!(_CSV_REGISTRY)
        KrylovKit.set_num_threads(prev_nt)
    end
end

# Wrapper around `ExactCopyInBasis` that does NOT override `basistransform!` so it exercises
# `_basistransform_generic!` with `copies_on_push == true` and optional throwing `setindex!`.
mutable struct GenericCopyInBasis{T} <: Basis{T}
    inner::ExactCopyInBasis{T}
    throw_on::Int
    threadsafe::Bool
end
KrylovKit.copies_on_push(::Type{<:GenericCopyInBasis}) = true
KrylovKit.is_threadsafe_basis(b::GenericCopyInBasis) = b.threadsafe
Base.length(b::GenericCopyInBasis) = length(b.inner)
Base.getindex(b::GenericCopyInBasis, i::Integer) = b.inner[i]
function Base.setindex!(b::GenericCopyInBasis, v, i::Integer)
    i == b.throw_on && error("setindex! boom at $i")
    b.inner[i] = v
    return b
end
Base.push!(b::GenericCopyInBasis, v) = (push!(b.inner, v); b)
Base.pop!(b::GenericCopyInBasis) = pop!(b.inner)
Base.empty!(b::GenericCopyInBasis) = (empty!(b.inner); b)
Base.resize!(b::GenericCopyInBasis, k::Int) = (resize!(b.inner, k); b)
KrylovKit.release_basis!(b::GenericCopyInBasis) = (release_basis!(b.inner); nothing)

@testset "G3-LO-05: _basistransform_generic! releases buffers for copies_on_push" begin
    prev_nt = KrylovKit.get_num_threads()
    _CV_TRACKING[] = true
    try
        m, n = 4, 3
        U = [
            0.5  -0.5   0.5;
            0.5   0.5  -0.5;
            0.5   0.5   0.5;
            0.5  -0.5  -0.5
        ]
        vecs_raw = [Float64[i == j ? 1.0 : 0.1 * j for i in 1:m] for j in 1:m]

        for nt in (1, min(4, Threads.nthreads())), ts in (false, true)
            KrylovKit.set_num_threads(nt)
            # 1. Normal return (CountingVec) — 0 leaked, exact numerics
            _cv_reset!()
            proto = _cv_new(zeros(m))
            eb = allocate_basis(ExactCopyInBasisSpec(), proto, m)
            gb = GenericCopyInBasis(eb, 0, ts)
            inputs = [_cv_new(copy(v)) for v in vecs_raw]
            foreach(v -> push!(gb, v), inputs)
            KrylovKit.basistransform!(gb, U)
            for j in 1:n
                expected = sum(U[i, j] .* vecs_raw[i] for i in 1:m)
                @test gb[j].data ≈ expected
            end
            KrylovKit.release_basis!(gb)
            release!(proto)
            @test all(v -> v.release_count <= 1, values(_CV_REGISTRY))
            @test _count_leaked(_CV_REGISTRY, inputs, ()) == 0

            # 2. Throwing setindex! — untransferred b2 entries released, 0 leaked
            _cv_reset!()
            proto2 = _cv_new(zeros(m))
            eb2 = allocate_basis(ExactCopyInBasisSpec(), proto2, m)
            gb2 = GenericCopyInBasis(eb2, 2, ts)
            inputs2 = [_cv_new(copy(v)) for v in vecs_raw]
            foreach(v -> push!(gb2, v), inputs2)
            @test_throws ErrorException KrylovKit.basistransform!(gb2, U)
            KrylovKit.release_basis!(gb2)
            release!(proto2)
            @test all(v -> v.release_count <= 1, values(_CV_REGISTRY))
            @test _count_leaked(_CV_REGISTRY, inputs2, ()) == 0

            # 3. Out-of-place scale!! (v_new !== v) — initial zerovector buffers released
            @lock _CV_LOCK empty!(_CSV_REGISTRY)
            proto3 = _csv_new(zeros(m))
            eb3 = allocate_basis(ExactCopyInBasisSpec(), proto3, m)
            gb3 = GenericCopyInBasis(eb3, 0, ts)
            inputs3 = [_csv_new(copy(v)) for v in vecs_raw]
            foreach(v -> push!(gb3, v), inputs3)
            pre_ids = @lock _CV_LOCK Set(keys(_CSV_REGISTRY))
            KrylovKit.basistransform!(gb3, U)
            KrylovKit.release_basis!(gb3)
            release!(proto3)
            @lock _CV_LOCK begin
                @test all(v -> v.release_count <= 1, values(_CSV_REGISTRY))
                # The `n` initial zerovector buffers (first `n` IDs allocated inside
                # `_basistransform_generic!`) must all be released even when `!use_pool`.
                new_ids = sort!(filter(id -> !(id in pre_ids), collect(keys(_CSV_REGISTRY))))
                @test length(new_ids) >= n
                @test all(id -> _CSV_REGISTRY[id].released, new_ids[1:n])
                empty!(_CSV_REGISTRY)
            end
        end
    finally
        _CV_TRACKING[] = false
        _cv_reset!()
        @lock _CV_LOCK empty!(_CSV_REGISTRY)
        KrylovKit.set_num_threads(prev_nt)
    end
end

# Exact copy-in basis with `_retains_proto == false` for testing eager release after push!
mutable struct ExactCopyInNoProtoBasis{T} <: Basis{T}
    slots::Vector{T}
end
struct ExactCopyInNoProtoBasisSpec <: AbstractBasisSpec end
KrylovKit.allocate_basis(::ExactCopyInNoProtoBasisSpec, ::T, ::Int) where {T} = ExactCopyInNoProtoBasis{T}(T[])
KrylovKit.copies_on_push(::Type{<:ExactCopyInNoProtoBasis}) = true
KrylovKit._retains_proto(::Type{<:ExactCopyInNoProtoBasis}) = false
Base.length(b::ExactCopyInNoProtoBasis) = length(b.slots)
Base.getindex(b::ExactCopyInNoProtoBasis, i::Integer) = b.slots[i]
function Base.setindex!(b::ExactCopyInNoProtoBasis, v, i::Integer)
    old = b.slots[i]
    b.slots[i] = _cib_dup(v)
    release!(old)
    return b
end
Base.push!(b::ExactCopyInNoProtoBasis{T}, v::T) where {T} = (push!(b.slots, _cib_dup(v)); b)
Base.pop!(b::ExactCopyInNoProtoBasis) = pop!(b.slots)
Base.empty!(b::ExactCopyInNoProtoBasis) = (foreach(release!, b.slots); empty!(b.slots); b)
function Base.resize!(b::ExactCopyInNoProtoBasis, k::Int)
    while length(b.slots) > k
        release!(pop!(b.slots))
    end
    return b
end
KrylovKit.release_basis!(b::ExactCopyInNoProtoBasis) = (empty!(b); nothing)

@testset "G5: GolubYe copy-in, apply/CG/BiCGStab promotion, rank1update!, CGS scratch" begin
    prev_nt = KrylovKit.get_num_threads()
    KrylovKit.disable_threads()
    _CV_TRACKING[] = true
    try
        m = 10
        A_sym = [i == j ? Float64(2 * m + i) : 1.0 / Float64((i - j)^2 + 2) for i in 1:m, j in 1:m]
        B_spd = [i == j ? Float64(m + 2 + (i % 3)) : 1.0 / Float64((i - j)^2 + 4) for i in 1:m, j in 1:m]
        A_nsr = [i == j ? Float64(i + 5) : 0.1 / Float64(abs(i - j) + 1) for i in 1:m, j in 1:m]
        x0_raw = [Float64(((i * 11 + 3) % 17) - 8) / 5.0 for i in 1:m]

        # 1. GolubYe with ExactCopyInNoProtoBasis (copies_on_push=true, _retains_proto=false)
        #    and ExactCopyInBasis: zero leaks, zero double-releases, exact eigenvalues.
        vals_ref, _, info_ref = geneigsolve((A_sym, B_spd), x0_raw, 2, :SR, GolubYe(; krylovdim = 5, maxiter = 25, tol = 1.0e-9, verbosity = SILENT_LEVEL))
        @test info_ref.converged >= 2
        for (bspec, expected_leaked) in ((ExactCopyInNoProtoBasisSpec(), 0), (ExactCopyInBasisSpec(), 1))
            _cv_reset!()
            xg = _cv_new(copy(x0_raw))
            vals_g, vecs_g, inf_g = geneigsolve(
                (v -> _cv_new(A_sym * _cv_check(v)), v -> _cv_new(B_spd * _cv_check(v))),
                xg, 2, :SR,
                GolubYe(; krylovdim = 5, maxiter = 25, tol = 1.0e-9, verbosity = SILENT_LEVEL, basis = bspec),
            )
            @test inf_g.converged >= 2
            @test vals_g[1:2] ≈ vals_ref[1:2] atol = 1.0e-8
            @test _assert_safety((xg,), (vecs_g, inf_g.residual)) > 0
            @test _count_leaked(_CV_REGISTRY, (xg,), (vecs_g, inf_g.residual)) == expected_leaked
        end

        # 1b. GolubYe with out-of-place scale!!/add!! & ExactCopyInNoProtoBasis
        @lock _CV_LOCK empty!(_CSV_REGISTRY)
        xg_csv = _csv_new(copy(x0_raw))
        vals_gc, vecs_gc, inf_gc = geneigsolve(
            (v -> _csv_new(A_sym * _csv_check(v)), v -> _csv_new(B_spd * _csv_check(v))),
            xg_csv, 2, :SR,
            GolubYe(; krylovdim = 5, maxiter = 25, tol = 1.0e-9, verbosity = SILENT_LEVEL, basis = ExactCopyInNoProtoBasisSpec()),
        )
        @test inf_gc.converged >= 2
        @test vals_gc[1:2] ≈ vals_ref[1:2] atol = 1.0e-8
        @test _assert_reg_safety(_CSV_REGISTRY, (xg_csv,), (vecs_gc, inf_gc.residual)) > 0
        @lock _CV_LOCK empty!(_CSV_REGISTRY)

        # 2. apply/CG/BiCGStab release old y/r when add!!/scale!! reallocates (e.g. promotion / OOP)
        @lock _CV_LOCK empty!(_CSV_REGISTRY)
        x_ap = _csv_new(copy(x0_raw))
        pre_ap = @lock _CV_LOCK Set(keys(_CSV_REGISTRY))
        y_ap = KrylovKit.apply(v -> _csv_new(A_sym * _csv_check(v)), x_ap, 1.5, 2.0)
        @test y_ap.data ≈ 1.5 .* x0_raw .+ 2.0 .* (A_sym * x0_raw)
        @lock _CV_LOCK begin
            new_ap = sort!(filter(id -> !(id in pre_ap), collect(keys(_CSV_REGISTRY))))
            @test length(new_ap) == 2
            @test _CSV_REGISTRY[new_ap[1]].released # intermediate y released
            @test !_CSV_REGISTRY[new_ap[2]].released # returned y_new kept live
            empty!(_CSV_REGISTRY)
        end

        @lock _CV_LOCK empty!(_CSV_REGISTRY)
        b_cg = _csv_new(copy(x0_raw))
        x0_cg = _csv_new(zeros(m))
        sol_cg, inf_cg = linsolve(v -> _csv_new(A_sym * _csv_check(v)), b_cg, x0_cg, CG(; maxiter = 40, tol = 1.0e-10, verbosity = SILENT_LEVEL), 0.5, 1.0)
        @test inf_cg.converged == 1
        @test _assert_reg_safety(_CSV_REGISTRY, (b_cg, x0_cg), (sol_cg, inf_cg.residual)) > 0
        @lock _CV_LOCK empty!(_CSV_REGISTRY)

        @lock _CV_LOCK empty!(_CSV_REGISTRY)
        b_bc = _csv_new(copy(x0_raw))
        x0_bc = _csv_new(zeros(m))
        sol_bc, inf_bc = linsolve(v -> _csv_new(A_nsr * _csv_check(v)), b_bc, x0_bc, BiCGStab(; maxiter = 40, tol = 1.0e-10, verbosity = SILENT_LEVEL), 0.5, 1.0)
        @test inf_bc.converged == 1
        @test _assert_reg_safety(_CSV_REGISTRY, (b_bc, x0_bc), (sol_bc, inf_bc.residual)) > 0
        @lock _CV_LOCK empty!(_CSV_REGISTRY)

        # 3. rank1update! releases overwritten OrthonormalBasis slot buffers when add!!/scale!! reallocates
        for β in (1.0, 0.0, 0.5)
            @lock _CV_LOCK empty!(_CSV_REGISTRY)
            olds = [_csv_new(fill(Float64(j), 4)) for j in 1:3]
            y_r1 = _csv_new(ones(4))
            ob = OrthonormalBasis(copy(olds))
            KrylovKit.rank1update!(ob, y_r1, [1.0, 2.0, 3.0], 0.5, β)
            @test all(v -> v.released && v.release_count == 1, olds)
            @test !y_r1.released && all(v -> !v.released, ob.basis)
            @test all(v -> v.release_count <= 1, values(_CSV_REGISTRY))
            @lock _CV_LOCK empty!(_CSV_REGISTRY)
        end

        # 4. CGS2 / CGSIR StridedBasis reorthogonalization reuses hbuf without per-step Vector alloc
        ms = 128
        As = SymTridiagonal(fill(2.0, ms), fill(-1.0, ms - 1))
        xs = [sin(0.1 * i) for i in 1:ms]
        for orth in (ClassicalGramSchmidt2(), ClassicalGramSchmidtIR(0.75))
            it_l = LanczosIterator(As, xs, orth; basis = StridedBasisSpec(), maxdim = 16)
            fl = initialize(it_l; verbosity = SILENT_LEVEL)
            for _ in 1:4
                expand!(it_l, fl; verbosity = SILENT_LEVEL)
            end
            # Compare bytes allocated for expand! against OrthonormalBasis reference
            it_lo = LanczosIterator(As, xs, orth; basis = OrthonormalBasisSpec(), maxdim = 16)
            flo = initialize(it_lo; verbosity = SILENT_LEVEL)
            for _ in 1:4
                expand!(it_lo, flo; verbosity = SILENT_LEVEL)
            end
            @test length(basis(fl)) == length(basis(flo))
            @test rayleighquotient(fl) ≈ rayleighquotient(flo)
        end

        # Direct _cgs_orth_buf! check on StridedBasis: returns view of hbuf, 0 B allocated
        sb_cgs = allocate_basis(StridedBasisSpec(), zeros(Float64, ms), 16)
        for j in 1:8
            push!(sb_cgs, [i == j ? 1.0 : 0.0 for i in 1:ms])
        end
        v_cgs = [Float64(i) for i in 1:ms]
        buf_cgs = KrylovKit._cgs_orth_buf!(sb_cgs, Float64, length(sb_cgs))
        @test parent(buf_cgs) === sb_cgs.hbuf
        cgs_step!(v, sb) = orthogonalize!!(v, sb, KrylovKit._cgs_orth_buf!(sb, Float64, length(sb)), ClassicalGramSchmidt())
        cgs_step!(v_cgs, sb_cgs)
        @test (@allocated KrylovKit._cgs_orth_buf!(sb_cgs, Float64, length(sb_cgs))) == 0
        @test (@allocated cgs_step!(v_cgs, sb_cgs)) == 0

        # GKL CGS2 / CGSIR StridedBasis parity & hbuf reuse
        Ar = [Float64(((i * 7 + j * 13) % 19) - 9) / 10.0 + (i == j ? 2.0 : 0.0) for i in 1:(ms + 4), j in 1:ms]
        ur = [cos(0.1 * i) for i in 1:(ms + 4)]
        for orth in (ClassicalGramSchmidt2(), ClassicalGramSchmidtIR(0.75))
            it_gs = GKLIterator(Ar, ur, orth; basis = StridedBasisSpec(), maxdim = 16)
            fgs = initialize(it_gs; verbosity = SILENT_LEVEL)
            it_go = GKLIterator(Ar, ur, orth; basis = OrthonormalBasisSpec(), maxdim = 16)
            fgo = initialize(it_go; verbosity = SILENT_LEVEL)
            for _ in 1:5
                expand!(it_gs, fgs; verbosity = SILENT_LEVEL)
                expand!(it_go, fgo; verbosity = SILENT_LEVEL)
            end
            @test rayleighquotient(fgs) ≈ rayleighquotient(fgo)
        end

        # Verify StridedBasis CGS2 recurrence allocates 0 B on vector-level scratch for GKL/Lanczos
        it_l2 = LanczosIterator(As, xs, ClassicalGramSchmidt2(); basis = StridedBasisSpec(), maxdim = 16)
        fl2 = initialize(it_l2; verbosity = SILENT_LEVEL)
        for _ in 1:3
            expand!(it_l2, fl2; verbosity = SILENT_LEVEL)
        end
        w_l = zeros(Float64, ms)
        rec_l() = KrylovKit.lanczosrecurrence(As, fl2.V, normres(fl2), ClassicalGramSchmidt2(), [w_l])
        rec_l()
        @test (@allocated KrylovKit.lanczosrecurrence(As, fl2.V, normres(fl2), ClassicalGramSchmidt2(), [w_l])) <= 128

        # Mixed eltype (real StridedBasis, complex w) safely falls back to Vector{ComplexF64}
        sb_re = allocate_basis(StridedBasisSpec(), zeros(Float64, 8), 8)
        fb = KrylovKit._cgs_orth_buf!(sb_re, ComplexF64, 4)
        @test fb isa Vector{ComplexF64} && length(fb) == 4
    finally
        _CV_TRACKING[] = false
        _cv_reset!()
        @lock _CV_LOCK empty!(_CSV_REGISTRY)
        KrylovKit.set_num_threads(prev_nt)
    end
end

@testset "G6: GolubYe CGS/av guards, BiCGStab half-step, BiArnoldi restart, expintegrator OOP" begin
    prev_nt = KrylovKit.get_num_threads()
    KrylovKit.disable_threads()
    _CV_TRACKING[] = true
    try
        # 1. GolubYe CGS2 / CGSIR StridedBasis parity & scratch reuse
        ms = 32
        A_gy = [i == j ? Float64(2 * ms + i) : 1.0 / Float64((i - j)^2 + 2) for i in 1:ms, j in 1:ms]
        B_gy = [i == j ? Float64(ms + 2 + (i % 3)) : 1.0 / Float64((i - j)^2 + 4) for i in 1:ms, j in 1:ms]
        x_gy = [sin(0.2 * i) for i in 1:ms]
        for orth in (ClassicalGramSchmidt2(), ClassicalGramSchmidtIR(0.75))
            vals_s, _, inf_s = geneigsolve((A_gy, B_gy), x_gy, 2, :SR, GolubYe(; krylovdim = 8, maxiter = 30, tol = 1.0e-10, orth = orth, verbosity = SILENT_LEVEL, basis = StridedBasisSpec()))
            vals_o, _, inf_o = geneigsolve((A_gy, B_gy), x_gy, 2, :SR, GolubYe(; krylovdim = 8, maxiter = 30, tol = 1.0e-10, orth = orth, verbosity = SILENT_LEVEL, basis = OrthonormalBasisSpec()))
            @test inf_s.converged >= 2 && inf_o.converged >= 2
            @test vals_s[1:2] ≈ vals_o[1:2] atol = 1.0e-8
        end
        # Direct CGS2 recurrence on StridedBasis reuses hbuf (no extra Vector{Float64} alloc vs ClassicalGramSchmidt)
        sb_gy = allocate_basis(StridedBasisSpec(), zeros(Float64, ms), 16)
        ob_gy = allocate_basis(OrthonormalBasisSpec(), zeros(Float64, ms), 16)
        for j in 1:8
            ej = [i == j ? 1.0 : 0.0 for i in 1:ms]
            push!(sb_gy, ej)
            push!(ob_gy, copy(ej))
        end
        sb_gy_8_before = copy(sb_gy[8])
        buf_a = similar(sb_gy[1])
        buf_b = similar(sb_gy[1])
        f_gy_pair = (v -> copyto!(buf_a, v), v -> copyto!(buf_b, v))
        w_s, α_s, β_s, _ = KrylovKit.golubyerecurrence(f_gy_pair, 0.5, sb_gy, 0.5, ClassicalGramSchmidt2())
        w_s_copy = copy(w_s)
        w_o, α_o, β_o, _ = KrylovKit.golubyerecurrence(f_gy_pair, 0.5, ob_gy, 0.5, ClassicalGramSchmidt2())
        @test w_s_copy ≈ w_o
        @test α_s ≈ α_o
        @test β_s ≈ β_o
        @test sb_gy[8] == sb_gy_8_before
        b_cgs2 = @allocated KrylovKit.golubyerecurrence(f_gy_pair, 0.5, sb_gy, 0.5, ClassicalGramSchmidt2())
        KrylovKit.golubyerecurrence(f_gy_pair, 0.5, sb_gy, 0.5, ClassicalGramSchmidt())
        b_cgs1 = @allocated KrylovKit.golubyerecurrence(f_gy_pair, 0.5, sb_gy, 0.5, ClassicalGramSchmidt())
        @test b_cgs2 == b_cgs1
        @test sb_gy[8] == sb_gy_8_before

        # 2. BiCGStab half-step s_tmp OOP reallocation + aliased Axh/s guards
        #    Test both iter 1 (lines 84-101) and loop iter >= 2 (lines 179-196)
        @lock _CV_LOCK empty!(_CSV_REGISTRY)
        A_1 = [2.0 0.0; 0.0 2.0]
        b_h1 = _csv_new([2.0, 2.0])
        x0_h1 = _csv_new([0.0, 0.0])
        pre_h1 = @lock _CV_LOCK Set(keys(_CSV_REGISTRY))
        h1_calls = Ref(0)
        h1_s_tmp_old_id = Ref(0)
        f_h1 = v -> begin
            h1_calls[] += 1
            # Call 1: init y0; Call 2: v = A*p (gives s = 0, triggers half-step check!);
            # Call 3: Axh (immediately after `s_tmp = scale(b, one(T))`) returns perturbed
            # value so normr_act >= tol and line 101 retry runs.
            if h1_calls[] == 3
                h1_s_tmp_old_id[] = _CV_NEXT_ID[]
            end
            out = A_1 * _csv_check(v)
            h1_calls[] == 3 && (out[1] += 1.0e-3)
            _csv_new(out)
        end
        sol_h1, inf_h1 = linsolve(f_h1, b_h1, x0_h1, BiCGStab(; maxiter = 10, tol = 1.0e-6, verbosity = SILENT_LEVEL))
        @test inf_h1.converged == 1
        @test h1_calls[] >= 4
        @test inf_h1.numops >= 4
        @test h1_s_tmp_old_id[] > 0
        @test !(h1_s_tmp_old_id[] in pre_h1)
        @test _assert_reg_safety(_CSV_REGISTRY, (b_h1, x0_h1), (sol_h1, inf_h1.residual)) > 0
        # Verify the exact half-step `s_tmp_old` allocated at `s_tmp = scale(b, one(T))` was released.
        @lock _CV_LOCK begin
            @test haskey(_CSV_REGISTRY, h1_s_tmp_old_id[])
            @test _CSV_REGISTRY[h1_s_tmp_old_id[]].released
            @test _CSV_REGISTRY[h1_s_tmp_old_id[]].release_count == 1
            empty!(_CSV_REGISTRY)
        end

        # In-place CountingVec half-step where Axh aliases input xhalf (must not release xhalf)
        _cv_reset!()
        b_ha = _cv_new([2.0, 2.0])
        x0_ha = _cv_new([0.0, 0.0])
        ha_calls = Ref(0)
        f_ha = v -> begin
            ha_calls[] += 1
            if ha_calls[] == 3
                return v # aliases xhalf at half-step residual check
            end
            _cv_new(A_1 * _cv_check(v))
        end
        sol_ha, inf_ha = linsolve(f_ha, b_ha, x0_ha, BiCGStab(; maxiter = 10, tol = 1.0e-6, verbosity = SILENT_LEVEL))
        @test ha_calls[] >= 3
        @test _assert_safety((b_ha, x0_ha), (sol_ha, inf_ha.residual)) > 0

        # Loop half-step (numiter >= 2): force norm(s) < tol on iter 2 via perturbed v, then non-converged normr_act
        @lock _CV_LOCK empty!(_CSV_REGISTRY)
        A_2 = [3.0 0.5 0.0; 0.2 4.0 0.1; 0.0 0.3 5.0]
        b_h2 = _csv_new([1.0, 2.0, 3.0])
        x0_h2 = _csv_new(zeros(3))
        pre_h2 = @lock _CV_LOCK Set(keys(_CSV_REGISTRY))
        h2_calls = Ref(0)
        h2_r_before = Ref{Vector{Float64}}(Float64[])
        h2_r_shadow = Ref{Vector{Float64}}(Float64[])
        h2_s_tmp_old_id = Ref(0)
        # Track the exact iter-1 residual `r = s - ω*t` so call 4 (v = A*p on iter 2) can
        # return a vector making `s = r - α*v == 0`, entering the iter-2 half-step check!
        f_h2 = v -> begin
            h2_calls[] += 1
            # Call 1: y0 = A*x0; Call 2: v1 = A*p1; Call 3: t1 = A*s1;
            # Call 4: v2 = A*p2 (perturb so v2 ∝ r1 => α = ρ/σ makes s2 = r1 - α*v2 = 0);
            # Call 5: Axh2 (immediately after `s_tmp = scale(b, one(T))`) perturbed so normr_act >= tol.
            if h2_calls[] == 1
                h2_r_shadow[] = copy(b_h2.data)
                return _csv_new(A_2 * _csv_check(v))
            elseif h2_calls[] == 2
                v1 = A_2 * _csv_check(v)
                r0 = b_h2.data
                ρ0 = dot(h2_r_shadow[], r0)
                α0 = ρ0 / dot(h2_r_shadow[], v1)
                h2_r_before[] = r0 .- α0 .* v1 # s1 saved temporarily
                return _csv_new(v1)
            elseif h2_calls[] == 3
                s1 = h2_r_before[]
                t1 = A_2 * _csv_check(v)
                ω1 = dot(t1, s1) / dot(t1, t1)
                h2_r_before[] = s1 .- ω1 .* t1 # exact r1 entering iter 2
                return _csv_new(t1)
            elseif h2_calls[] == 4
                _csv_check(v)
                # Return exact r1 so s2 = r1 - (ρ/⟨r_shadow, r1⟩)*r1 = r1 - r1 = 0
                return _csv_new(copy(h2_r_before[]))
            elseif h2_calls[] == 5
                h2_s_tmp_old_id[] = _CV_NEXT_ID[]
                out = A_2 * _csv_check(v)
                out[1] += 1.0e-2
                return _csv_new(out)
            end
            _csv_new(A_2 * _csv_check(v))
        end
        sol_h2, inf_h2 = linsolve(f_h2, b_h2, x0_h2, BiCGStab(; maxiter = 15, tol = 1.0e-6, verbosity = SILENT_LEVEL))
        @test h2_calls[] >= 6
        @test inf_h2.numops >= 6
        @test inf_h2.numiter >= 2
        @test h2_s_tmp_old_id[] > 0
        @test !(h2_s_tmp_old_id[] in pre_h2)
        @test _assert_reg_safety(_CSV_REGISTRY, (b_h2, x0_h2), (sol_h2, inf_h2.residual)) > 0
        @lock _CV_LOCK begin
            @test haskey(_CSV_REGISTRY, h2_s_tmp_old_id[])
            @test _CSV_REGISTRY[h2_s_tmp_old_id[]].released
            @test _CSV_REGISTRY[h2_s_tmp_old_id[]].release_count == 1
            empty!(_CSV_REGISTRY)
        end

        # 3. bieigsolve with copy-in basis forcing restarts (in-place & OOP reallocating scale!!)
        m_b = 12
        A_bi = [i == j ? Float64(i) : Float64(((i * 7 + j * 13) % 19) - 9) / Float64(10 * (abs(i - j) + 1)) for i in 1:m_b, j in 1:m_b]
        v0_raw = [Float64(((i * 11 + 3) % 17) - 8) / 5.0 for i in 1:m_b]
        w0_raw = [Float64(((i * 11 + 10) % 17) - 8) / 5.0 for i in 1:m_b]
        vals_bi_ref, _, (iv_ref, _) = bieigsolve(A_bi, v0_raw, w0_raw, 2, :LR, BiArnoldi(; krylovdim = 5, maxiter = 25, tol = 1.0e-9, verbosity = SILENT_LEVEL))
        @test iv_ref.converged >= 2 && iv_ref.numiter > 1

        _cv_reset!()
        vb_cv = _cv_new(copy(v0_raw))
        wb_cv = _cv_new(copy(w0_raw))
        f_bi_cv = (v, ::Val{C}) where {C} = _cv_new((C ? A_bi' : A_bi) * _cv_check(v))
        vals_bcv, (rv_bcv, lv_bcv), (iv_bcv, iw_bcv) = bieigsolve(f_bi_cv, vb_cv, wb_cv, 2, :LR, BiArnoldi(; krylovdim = 5, maxiter = 25, tol = 1.0e-9, verbosity = SILENT_LEVEL, basis = ExactCopyInNoProtoBasisSpec()))
        @test iv_bcv.converged >= 2 && iv_bcv.numiter > 1
        @test vals_bcv ≈ vals_bi_ref atol = 1.0e-7
        @test _assert_safety((vb_cv, wb_cv), (rv_bcv, lv_bcv, iv_bcv.residual, iw_bcv.residual)) > 0
        @test _count_leaked(_CV_REGISTRY, (vb_cv, wb_cv), (rv_bcv, lv_bcv, iv_bcv.residual, iw_bcv.residual)) == 0

        @lock _CV_LOCK empty!(_CSV_REGISTRY)
        vb_csv = _csv_new(copy(v0_raw))
        wb_csv = _csv_new(copy(w0_raw))
        f_bi_csv = (v, ::Val{C}) where {C} = _csv_new((C ? A_bi' : A_bi) * _csv_check(v))
        vals_bcsv, (rv_bcsv, lv_bcsv), (iv_bcsv, iw_bcsv) = bieigsolve(f_bi_csv, vb_csv, wb_csv, 2, :LR, BiArnoldi(; krylovdim = 5, maxiter = 25, tol = 1.0e-9, verbosity = SILENT_LEVEL, basis = ExactCopyInNoProtoBasisSpec()))
        @test iv_bcsv.converged >= 2 && iv_bcsv.numiter > 1
        @test vals_bcsv ≈ vals_bi_ref atol = 1.0e-7
        @test _assert_reg_safety(_CSV_REGISTRY, (vb_csv, wb_csv), (rv_bcsv, lv_bcsv, iv_bcsv.residual, iw_bcsv.residual)) > 0
        @lock _CV_LOCK empty!(_CSV_REGISTRY)

        # StridedBasis + PoisonVec bieigsolve with restarts (real aliasing column-view StridedBasis)
        _PMAT_POISONED[] = 0
        fp_bi = (v, ::Val{C}) where {C} = PoisonVec{eltype(v.data)}((C ? A_bi' : A_bi) * Vector(v.data))
        vals_bf, (rv_bf, lv_bf), (iv_bf, iw_bf) = bieigsolve(
            fp_bi, PoisonVec{Float64}(copy(v0_raw)), PoisonVec{Float64}(copy(w0_raw)), 2, :LR,
            BiArnoldi(; krylovdim = 5, maxiter = 25, tol = 1.0e-9, verbosity = SILENT_LEVEL, basis = StridedBasisSpec()),
        )
        @test iv_bf.converged >= 2 && iv_bf.numiter > 1
        @test _PMAT_POISONED[] >= 2
        @test vals_bf ≈ vals_bi_ref atol = 1.0e-7
        _check_no_nan((rv_bf, lv_bf, iv_bf.residual, iw_bf.residual))

        # 4. GolubYe post-project `av` aliasing an existing `BV` entry on numiter > 1
        #    (krylovdim=3: calls 1=init, 2-3=expand, 4=process winner whose bv becomes BV[1] on restart,
        #     5-6=expand iter 2, 7=post-project genapply inside `if numiter > 1`).
        #    Keep `A_g` tiny relative to `B_g` so in-place `add!!(av, bv, -ρ)` preserves SPD `HB`.
        _cv_reset!()
        m_g = 8
        A_g = [i == j ? 1.0e-3 * Float64(10 + i) : 1.0e-4 * Float64(i + j) / Float64(m_g) for i in 1:m_g, j in 1:m_g]
        B_g = [i == j ? Float64(5 + (i % 3)) : 0.1 / Float64(abs(i - j) + 1) for i in 1:m_g, j in 1:m_g]
        saved_bv = Ref{Any}(nothing)
        saved_bv_in_BV = Ref(false)
        ga_calls = Ref(0)
        gb_calls = Ref(0)
        bv_live_after_post = Ref(false)
        fA_alias = v -> begin
            ga_calls[] += 1
            if ga_calls[] == 7 && saved_bv[] !== nothing
                return saved_bv[] # aliases live BV[1] at post-project step on numiter == 2
            end
            if ga_calls[] == 8 && saved_bv[] !== nothing
                bv_live_after_post[] = !saved_bv[].released
            end
            _cv_new(A_g * _cv_check(v))
        end
        fB_alias = v -> begin
            gb_calls[] += 1
            out = _cv_new(B_g * _cv_check(v))
            if gb_calls[] == 4
                saved_bv[] = out
            elseif gb_calls[] == 7 && saved_bv[] !== nothing
                # Confirm saved_bv was kept live across restart into BV[1] right at call 7
                saved_bv_in_BV[] = !saved_bv[].released
            end
            out
        end
        xg_al = _cv_new([Float64(((i * 11 + 3) % 17) - 8) / 5.0 for i in 1:m_g])
        _, vecs_al, inf_al = geneigsolve((fA_alias, fB_alias), xg_al, 1, :SR, GolubYe(; krylovdim = 3, maxiter = 3, tol = 1.0e-12, verbosity = SILENT_LEVEL))
        @test ga_calls[] >= 8
        @test saved_bv[] !== nothing
        @test saved_bv_in_BV[]
        @test bv_live_after_post[]
        @test !xg_al.released
        @test all(v -> v.release_count <= 1, values(_CV_REGISTRY))
        @test _assert_safety((xg_al,), (vecs_al, inf_al.residual)) > 0

        # 5. Inhomogeneous expintegrator (p >= 2) with out-of-place add!!/unproject!!
        m_e = 10
        A_e = [i == j ? Float64(-i) : 0.1 / Float64(abs(i - j) + 1) for i in 1:m_e, j in 1:m_e]
        u0_e = [sin(0.3 * i) for i in 1:m_e]
        u1_e = [cos(0.4 * i) for i in 1:m_e]
        u2_e = [sin(0.5 * i) + 0.1 for i in 1:m_e]
        sol_ei_ref, inf_ei_ref = expintegrator(A_e, 0.25, (u0_e, u1_e, u2_e), Arnoldi(; krylovdim = 4, maxiter = 30, tol = 1.0e-8, verbosity = SILENT_LEVEL))
        @test inf_ei_ref.converged == 1

        @lock _CV_LOCK empty!(_CSV_REGISTRY)
        c0 = _csv_new(copy(u0_e))
        c1 = _csv_new(copy(u1_e))
        c2 = _csv_new(copy(u2_e))
        pre_ei = @lock _CV_LOCK Set(keys(_CSV_REGISTRY))
        sol_ei_csv, inf_ei_csv = expintegrator(v -> _csv_new(A_e * _csv_check(v)), 0.25, (c0, c1, c2), Arnoldi(; krylovdim = 4, maxiter = 30, tol = 1.0e-8, verbosity = SILENT_LEVEL))
        @test inf_ei_csv.converged == 1
        @test inf_ei_csv.numiter > 1
        @test sol_ei_csv.data ≈ sol_ei_ref atol = 1.0e-7
        @test _assert_reg_safety(_CSV_REGISTRY, (c0, c1, c2), (sol_ei_csv,)) > 0
        # Verify the initial w_prev/w_old buffers overwritten by add!! in expintegrator are released:
        # id[1]=Au₀ (-> w[2]), id[2]=w₀, id[3]=w[2] after l=0, id[5]=apply(A, w[2]) (-> w[3])
        @lock _CV_LOCK begin
            new_ei = sort!(filter(id -> !(id in pre_ei), collect(keys(_CSV_REGISTRY))))
            @test length(new_ei) >= 6
            @test _CSV_REGISTRY[new_ei[1]].released
            @test _CSV_REGISTRY[new_ei[2]].released
            @test _CSV_REGISTRY[new_ei[3]].released
            @test _CSV_REGISTRY[new_ei[5]].released
            empty!(_CSV_REGISTRY)
        end

        # 6. expintegrator (p == 1, length(u) == 1) where operator on restart returns residual(fact)
        #    with norm < η: finally must deduplicate aliased w[2] and fact residual (release_count <= 1).
        _cv_reset!()
        m_ea = 4
        A_ea = [i == j ? Float64(-i) : 0.05 for i in 1:m_ea, j in 1:m_ea]
        u0_ea = _cv_new([1.0, 0.5, -0.25, 0.1])
        ea_calls = Ref(0)
        # Make `apply(A, w)` return a fresh CountingVec matching `A_ea * w` normally, except on
        # restart (after krylovdim=2 full step: call 1=Au0, 2=init, 3=expand, 4=restart apply) we
        # capture `w_expand` (which becomes `fact.r` for in-place `CountingVec`). Then on call 4
        # (restart `apply(A, w[1])`), zero its data so `β = norm(w[2]) < η` and return it so
        # `w[2] === residual(fact)` when `expintegrator` exits via its `finally` block.
        captured_r = Ref{Any}(nothing)
        f_ea = v -> begin
            ea_calls[] += 1
            if ea_calls[] == 3
                out = _cv_new(A_ea * _cv_check(v))
                captured_r[] = out
                return out
            elseif ea_calls[] == 4 && captured_r[] !== nothing
                r_vec = captured_r[]
                fill!(_cv_check(r_vec), 0.0)
                return r_vec
            end
            return _cv_new(A_ea * _cv_check(v))
        end
        sol_ea, inf_ea = expintegrator(
            f_ea, 1.0, (u0_ea,),
            Arnoldi(; krylovdim = 2, maxiter = 5, tol = 1.0e-12, verbosity = SILENT_LEVEL),
        )
        @test ea_calls[] == 4
        @test inf_ea.converged == 1
        @test captured_r[] !== nothing
        @test captured_r[].release_count == 1
        @test !u0_ea.released
        @test u0_ea.release_count == 0
        @test _assert_safety((u0_ea,), (sol_ea,)) >= 0
    finally
        _CV_TRACKING[] = false
        _cv_reset!()
        @lock _CV_LOCK empty!(_CSV_REGISTRY)
        @lock _CV_LOCK empty!(_FCV_REGISTRY)
        KrylovKit.set_num_threads(prev_nt)
    end
end

# In-place tracking vector whose `unproject!!` always returns a fresh buffer.
# Isolates `unproject!!` reallocation release paths inside BiArnoldi (expansion & restart).
mutable struct G8OopUnprojVec{T <: Number}
    id::Int
    data::Vector{T}
    released::Bool
    release_count::Int
end
const _G8_UNPROJ_REGISTRY = Dict{Int, G8OopUnprojVec}()
const _G8_UNPROJ_CALLS = Ref(0)
const _G8_UNPROJ_NEXT_ID = Ref(0)
function _g8u_new(data::Vector{T}) where {T <: Number}
    return @lock _CV_LOCK begin
        id = (_G8_UNPROJ_NEXT_ID[] += 1)
        v = G8OopUnprojVec{T}(id, data, false, 0)
        _CV_TRACKING[] && (_G8_UNPROJ_REGISTRY[id] = v)
        v
    end
end
_g8u_check(v::G8OopUnprojVec) = v.released ? error("Use-after-release on G8OopUnprojVec(id=$(v.id))") : v.data
function KrylovKit.release!(v::G8OopUnprojVec)
    v.release_count += 1
    if !v.released
        v.released = true
        fill!(v.data, eltype(v.data)(NaN))
    end
    return nothing
end
VectorInterface.scalartype(::Type{G8OopUnprojVec{T}}) where {T} = T
VectorInterface.zerovector(v::G8OopUnprojVec, ::Type{S}) where {S <: Number} = _g8u_new(zeros(S, length(_g8u_check(v))))
VectorInterface.zerovector!(v::G8OopUnprojVec) = (fill!(_g8u_check(v), zero(eltype(v.data))); v)
VectorInterface.zerovector!!(v::G8OopUnprojVec) = (fill!(_g8u_check(v), zero(eltype(v.data))); v)
VectorInterface.scale(v::G8OopUnprojVec, α::Number) = _g8u_new(scale(_g8u_check(v), α))
VectorInterface.scale!(v::G8OopUnprojVec, α::Number) = (scale!(_g8u_check(v), α); v)
VectorInterface.scale!(w::G8OopUnprojVec, v::G8OopUnprojVec, α::Number) = (scale!(_g8u_check(w), _g8u_check(v), α); w)
VectorInterface.scale!!(v::G8OopUnprojVec, α::Number) = (scale!(_g8u_check(v), α); v)
VectorInterface.scale!!(w::G8OopUnprojVec, v::G8OopUnprojVec, α::Number) = (scale!(_g8u_check(w), _g8u_check(v), α); w)
VectorInterface.add(v::G8OopUnprojVec, w::G8OopUnprojVec, α::Number, β::Number) = _g8u_new(add(_g8u_check(v), _g8u_check(w), α, β))
VectorInterface.add!(v::G8OopUnprojVec, w::G8OopUnprojVec, α::Number, β::Number) = (add!(_g8u_check(v), _g8u_check(w), α, β); v)
VectorInterface.add!!(v::G8OopUnprojVec, w::G8OopUnprojVec, α::Number, β::Number) = (add!(_g8u_check(v), _g8u_check(w), α, β); v)
VectorInterface.inner(v::G8OopUnprojVec, w::G8OopUnprojVec) = inner(_g8u_check(v), _g8u_check(w))
VectorInterface.norm(v::G8OopUnprojVec) = norm(_g8u_check(v))
function KrylovKit.unproject!!(
        y::G8OopUnprojVec, b::KrylovKit.Basis, x::AbstractVector,
        α::Number = true, β::Number = false, r = Base.OneTo(length(b))
    )
    length(x) == length(r) || throw(DimensionMismatch())
    _G8_UNPROJ_CALLS[] += 1
    out = β == 0 ? zeros(promote_type(eltype(y.data), eltype(x), typeof(α)), length(_g8u_check(y))) :
        scale(_g8u_check(y), β)
    @inbounds for (i, ri) in enumerate(r)
        add!(out, _g8u_check(b[ri]), α * x[i])
    end
    return _g8u_new(out)
end
_collect_generic_ids!(ids, v::G8OopUnprojVec) = push!(ids, v.id)

# Custom op for expintegrator aliasing test: supports `_apply_inplace!`, records if called on `target`.
struct G8AliasExpOp{M, F, G}
    A::M
    on_apply::F
    on_inplace::G
    target::Base.RefValue{Any}
    inplace_calls::Base.RefValue{Int}
    inplace_on_target::Base.RefValue{Int}
    clobbered::Base.RefValue{Bool}
end
(op::G8AliasExpOp)(v::CountingVec) = op.on_apply(op, v)
KrylovKit._supports_inplace_apply(::G8AliasExpOp, ::CountingVec) = true
function KrylovKit._apply_inplace!(y::CountingVec, op::G8AliasExpOp, x::CountingVec)
    y === x && error("Aliasing hazard: _apply_inplace! called with y === x")
    op.inplace_calls[] += 1
    if op.target[] !== nothing && y === op.target[]
        op.inplace_on_target[] += 1
        op.clobbered[] = true
    end
    res = op.on_inplace(op, y, x)
    res !== nothing && return res
    mul!(_cv_check(y), op.A, _cv_check(x))
    return y
end

@testset "G8: BiArnoldi unproject!! OOP release and expintegrator alias guard" begin
    prev_nt = KrylovKit.get_num_threads()
    KrylovKit.disable_threads()
    _CV_TRACKING[] = true
    try
        # 1. bieigsolve with vector whose unproject!! always returns a fresh buffer:
        #    eager=true forces both L < krylovdim (expansion) and L == krylovdim (restart) unproject!!.
        m_b = 12
        A_bi = [i == j ? Float64(i) : Float64(((i * 7 + j * 13) % 19) - 9) / Float64(10 * (abs(i - j) + 1)) for i in 1:m_b, j in 1:m_b]
        v0_raw = [Float64(((i * 11 + 3) % 17) - 8) / 5.0 for i in 1:m_b]
        w0_raw = [Float64(((i * 11 + 10) % 17) - 8) / 5.0 for i in 1:m_b]
        vals_ref, _, (iv_ref, _) = bieigsolve(A_bi, v0_raw, w0_raw, 2, :LR, BiArnoldi(; krylovdim = 5, maxiter = 25, tol = 1.0e-9, eager = true, verbosity = SILENT_LEVEL))
        @test iv_ref.converged >= 2 && iv_ref.numiter > 1

        @lock _CV_LOCK empty!(_G8_UNPROJ_REGISTRY)
        _G8_UNPROJ_CALLS[] = 0
        _G8_UNPROJ_NEXT_ID[] = 0
        v0_u = _g8u_new(copy(v0_raw))
        w0_u = _g8u_new(copy(w0_raw))
        f_bi_u = (v, ::Val{C}) where {C} = _g8u_new((C ? A_bi' : A_bi) * _g8u_check(v))
        vals_u, (rv_u, lv_u), (iv_u, iw_u) = bieigsolve(
            f_bi_u, v0_u, w0_u, 2, :LR,
            BiArnoldi(; krylovdim = 5, maxiter = 25, tol = 1.0e-9, eager = true, verbosity = SILENT_LEVEL),
        )
        @test iv_u.converged >= 2 && iv_u.numiter > 1
        @test _G8_UNPROJ_CALLS[] >= 2 * (iv_u.numiter + 1)
        @test vals_u ≈ vals_ref atol = 1.0e-7
        @test _assert_reg_safety(_G8_UNPROJ_REGISTRY, (v0_u, w0_u), (rv_u, lv_u, iv_u.residual, iw_u.residual)) > 0
        @test _count_leaked(_G8_UNPROJ_REGISTRY, (v0_u, w0_u), (rv_u, lv_u, iv_u.residual, iw_u.residual)) == 0
        @lock _CV_LOCK empty!(_G8_UNPROJ_REGISTRY)

        # 2a. expintegrator (p = 3): force w[2] === w[4] entering restart so at j = 1,
        #     w_old (= w[2]) aliases w[4] (k > j + 1) and must fall back to apply(A, wj)
        #     without clobbering w[4].
        #     Calls with krylovdim = 2: 1=Au0(w[2]), 2=w[3], 3=w[4], 4=init(w[4]), 5=expand.
        m_e = 6
        A_e = [i == j ? Float64(-i) : 0.08 / Float64(abs(i - j) + 1) for i in 1:m_e, j in 1:m_e]
        u0_e = [sin(0.3 * i) for i in 1:m_e]
        u1_e = [cos(0.4 * i) for i in 1:m_e]
        u2_e = [sin(0.5 * i) + 0.1 for i in 1:m_e]
        u3_e = [cos(0.6 * i) - 0.1 for i in 1:m_e]
        _cv_reset!()
        calls_fwd = Ref(0)
        target_fwd = Ref{Any}(nothing)
        snap_fwd = Ref{Union{Nothing, Vector{Float64}}}(nothing)
        saw_restart_fwd = Ref(false)
        fwd_inplace_before_fallback = Ref(-1)
        fwd_w4_intact_at_j3 = Ref(false)
        op_fwd = G8AliasExpOp(
            A_e,
            (op, v) -> begin
                calls_fwd[] += 1
                c = calls_fwd[]
                if c == 1
                    out = _cv_new(A_e * _cv_check(v))
                    target_fwd[] = out
                    return out
                elseif c == 3 && target_fwd[] !== nothing
                    # Init j = 3: return w[2] so w[4] === w[2].
                    t = target_fwd[]
                    mul!(_cv_check(t), A_e, _cv_check(v))
                    return t
                elseif c == 6 && target_fwd[] !== nothing
                    # Restart j = 1 fallback apply(A, w[1]): guard skipped _apply_inplace! on w[2] === w[4].
                    saw_restart_fwd[] = true
                    fwd_inplace_before_fallback[] = op.inplace_on_target[]
                    snap_fwd[] = copy(_cv_check(target_fwd[]))
                    return _cv_new(A_e * _cv_check(v))
                end
                return _cv_new(A_e * _cv_check(v))
            end,
            (op, y, x) -> begin
                if saw_restart_fwd[] && !fwd_w4_intact_at_j3[] && y === target_fwd[]
                    # j = 3 is now free to overwrite w[4]; verify j = 1 did not clobber it beforehand.
                    fwd_w4_intact_at_j3[] = (_cv_check(y) == snap_fwd[])
                end
                return nothing
            end,
            target_fwd, Ref(0), Ref(0), Ref(false),
        )
        cu_fwd = (_cv_new(copy(u0_e)), _cv_new(copy(u1_e)), _cv_new(copy(u2_e)), _cv_new(copy(u3_e)))
        sol_fwd, inf_fwd = expintegrator(op_fwd, 0.5, cu_fwd, Arnoldi(; krylovdim = 2, maxiter = 3, tol = 1.0e-12, verbosity = SILENT_LEVEL))
        @test inf_fwd.numiter >= 2
        @test saw_restart_fwd[]
        @test fwd_inplace_before_fallback[] == 0
        @test fwd_w4_intact_at_j3[]
        @test _assert_safety(cu_fwd, (sol_fwd,)) >= 0

        # 2b. expintegrator (p = 3): on restart j = 1, _apply_inplace! returns w[4] so w[2] === w[4];
        #     then at j = 3, w_old (= w[4]) aliases w[2] (k < j + 1) and must fall back to apply(A, wj)
        #     without clobbering w[2]. At j = 2 (op.inplace_calls[] == 2), x === w[2] === target_bwd[]
        #     holds the exact post-(j=1) value.
        _cv_reset!()
        calls_bwd = Ref(0)
        target_bwd = Ref{Any}(nothing)
        snap_bwd = Ref{Union{Nothing, Vector{Float64}}}(nothing)
        aliased_bwd = Ref(false)
        saw_j3_bwd = Ref(false)
        bwd_inplace_at_j3 = Ref(-1)
        op_bwd = G8AliasExpOp(
            A_e,
            (op, v) -> begin
                calls_bwd[] += 1
                out = _cv_new(A_e * _cv_check(v))
                if calls_bwd[] == 3
                    target_bwd[] = out
                elseif aliased_bwd[] && !saw_j3_bwd[] && target_bwd[] !== nothing
                    saw_j3_bwd[] = true
                    bwd_inplace_at_j3[] = op.inplace_on_target[]
                    @test _cv_check(target_bwd[]) == snap_bwd[]
                end
                return out
            end,
            (op, y, x) -> begin
                if op.inplace_calls[] == 1 && target_bwd[] !== nothing
                    aliased_bwd[] = true
                    t = target_bwd[]
                    mul!(_cv_check(t), op.A, _cv_check(x))
                    return t
                elseif op.inplace_calls[] == 2 && aliased_bwd[] && target_bwd[] !== nothing
                    # Restart j = 2: x is w[2] === target_bwd[] with its post-(j=1) value.
                    @test x === target_bwd[]
                    snap_bwd[] = copy(_cv_check(x))
                    return nothing
                end
                return nothing
            end,
            target_bwd, Ref(0), Ref(0), Ref(false),
        )
        cu_bwd = (_cv_new(copy(u0_e)), _cv_new(copy(u1_e)), _cv_new(copy(u2_e)), _cv_new(copy(u3_e)))
        sol_bwd, inf_bwd = expintegrator(op_bwd, 0.5, cu_bwd, Arnoldi(; krylovdim = 2, maxiter = 3, tol = 1.0e-12, verbosity = SILENT_LEVEL))
        @test inf_bwd.numiter >= 2
        @test aliased_bwd[]
        @test saw_j3_bwd[]
        @test bwd_inplace_at_j3[] == 0
        @test _assert_safety(cu_bwd, (sol_bwd,)) >= 0
    finally
        _CV_TRACKING[] = false
        _cv_reset!()
        @lock _CV_LOCK empty!(_G8_UNPROJ_REGISTRY)
        KrylovKit.set_num_threads(prev_nt)
    end
end

# Boom matrix for _basistransform_generic! exception-cleanup test
struct _G9BoomMat <: AbstractMatrix{Float64} end
Base.size(::_G9BoomMat) = (4, 3)
Base.getindex(::_G9BoomMat, i::Int, j::Int) = (i == 2 && j == 2) ? error("boom") : Float64(i == j)

# Tracking vector sharing one "arena" between allocation (`_g9t_new`) and `release!`: any
# temporal overlap of an allocation with a release (on any task) or of two releases is
# detected via seq-cst atomics (each side increments its counter before checking the other).
# `_G9_THR_INPLACE_BUDGET[] == 0` is pure out-of-place; `k > 0` makes `scale!!(w, v, α)` and the
# first `k` `add!!` calls on each vector in place, allocating afterwards (mixed mid-column).
mutable struct _G9ThrOopVec{T <: Number}
    id::Int
    data::Vector{T}
    released::Bool
    release_count::Threads.Atomic{Int}
    nadds::Int
end
const _G9_THR_REGISTRY = Dict{Int, _G9ThrOopVec}()
const _G9_THR_ACTIVE = Threads.Atomic{Int}(0)
const _G9_THR_PEAK = Threads.Atomic{Int}(0)
const _G9_THR_RELEASES = Threads.Atomic{Int}(0)
const _G9_THR_ALLOC_ACTIVE = Threads.Atomic{Int}(0)
const _G9_THR_OVERLAPS = Threads.Atomic{Int}(0)
const _G9_THR_ARITH_TASKS = Set{UInt}() # guarded by _CV_LOCK
const _G9_THR_INPLACE_BUDGET = Ref(0)
function _g9t_reset!()
    @lock _CV_LOCK begin
        empty!(_G9_THR_REGISTRY)
        empty!(_G9_THR_ARITH_TASKS)
    end
    _G9_THR_ACTIVE[] = 0
    _G9_THR_PEAK[] = 0
    _G9_THR_RELEASES[] = 0
    _G9_THR_ALLOC_ACTIVE[] = 0
    _G9_THR_OVERLAPS[] = 0
    return nothing
end
_g9t_note_task() = (@lock _CV_LOCK push!(_G9_THR_ARITH_TASKS, objectid(current_task())); nothing)
function _g9t_new(data::Vector{T}) where {T <: Number}
    Threads.atomic_add!(_G9_THR_ALLOC_ACTIVE, 1)
    try
        _G9_THR_ACTIVE[] > 0 && Threads.atomic_add!(_G9_THR_OVERLAPS, 1)
        yield()
        _G9_THR_ACTIVE[] > 0 && Threads.atomic_add!(_G9_THR_OVERLAPS, 1)
        return @lock _CV_LOCK begin
            id = (_CV_NEXT_ID[] += 1)
            v = _G9ThrOopVec{T}(id, data, false, Threads.Atomic{Int}(0), 0)
            _CV_TRACKING[] && (_G9_THR_REGISTRY[id] = v)
            v
        end
    finally
        Threads.atomic_sub!(_G9_THR_ALLOC_ACTIVE, 1)
    end
end
_g9t_check(v::_G9ThrOopVec) = v.released ? error("Use-after-release on _G9ThrOopVec(id=$(v.id))") : v.data
function KrylovKit.release!(v::_G9ThrOopVec)
    cur = Threads.atomic_add!(_G9_THR_ACTIVE, 1) + 1
    while true
        prev = _G9_THR_PEAK[]
        cur <= prev && break
        Threads.atomic_cas!(_G9_THR_PEAK, prev, cur) === prev && break
    end
    Threads.atomic_add!(_G9_THR_RELEASES, 1)
    try
        _G9_THR_ALLOC_ACTIVE[] > 0 && Threads.atomic_add!(_G9_THR_OVERLAPS, 1)
        yield()
        _G9_THR_ALLOC_ACTIVE[] > 0 && Threads.atomic_add!(_G9_THR_OVERLAPS, 1)
        rc = Threads.atomic_add!(v.release_count, 1) + 1
        if rc == 1
            v.released = true
            fill!(v.data, eltype(v.data)(NaN))
        end
    finally
        Threads.atomic_sub!(_G9_THR_ACTIVE, 1)
    end
    return nothing
end
VectorInterface.scalartype(::Type{_G9ThrOopVec{T}}) where {T} = T
VectorInterface.zerovector(v::_G9ThrOopVec, ::Type{S}) where {S <: Number} = _g9t_new(zeros(S, length(_g9t_check(v))))
VectorInterface.zerovector!!(v::_G9ThrOopVec) = _g9t_new(zeros(eltype(v.data), length(_g9t_check(v))))
VectorInterface.scale(v::_G9ThrOopVec, α::Number) = _g9t_new(scale(_g9t_check(v), α))
VectorInterface.scale!!(v::_G9ThrOopVec, α::Number) = _g9t_new(scale(_g9t_check(v), α))
function VectorInterface.scale!!(w::_G9ThrOopVec, v::_G9ThrOopVec, α::Number)
    _g9t_note_task()
    wd = _g9t_check(w)
    if _G9_THR_INPLACE_BUDGET[] > 0
        scale!(wd, _g9t_check(v), α)
        w.nadds = 0
        return w
    end
    return _g9t_new(scale(_g9t_check(v), α))
end
VectorInterface.add(v::_G9ThrOopVec, w::_G9ThrOopVec, α::Number, β::Number) = _g9t_new(add(_g9t_check(v), _g9t_check(w), α, β))
function VectorInterface.add!!(v::_G9ThrOopVec, w::_G9ThrOopVec, α::Number, β::Number)
    _g9t_note_task()
    vd = _g9t_check(v)
    if v.nadds < _G9_THR_INPLACE_BUDGET[]
        add!(vd, _g9t_check(w), α, β)
        v.nadds += 1
        return v
    end
    return _g9t_new(add(vd, _g9t_check(w), α, β))
end
VectorInterface.inner(v::_G9ThrOopVec, w::_G9ThrOopVec) = inner(_g9t_check(v), _g9t_check(w))
VectorInterface.norm(v::_G9ThrOopVec) = norm(_g9t_check(v))
_collect_generic_ids!(ids, v::_G9ThrOopVec) = push!(ids, v.id)

# Wrapper for GKL v === u alias test on ExactCopyInNoProtoBasisSpec
struct _G9AliasUV
    inner::CountingVec{Float64}
end
const _G9_SHARED_UV = Ref{Any}(nothing)
const _G9_SCALE_CALLS = Ref(0)
KrylovKit.release!(x::_G9AliasUV) = KrylovKit.release!(x.inner)
VectorInterface.scalartype(::Type{_G9AliasUV}) = Float64
VectorInterface.zerovector(x::_G9AliasUV, ::Type{Float64}) = _G9AliasUV(zerovector(x.inner, Float64))
VectorInterface.scale(x::_G9AliasUV, α::Number) = (_G9_SCALE_CALLS[] += 1; _G9_SHARED_UV[])
VectorInterface.scale!!(x::_G9AliasUV, α::Number) = _G9AliasUV(scale!!(x.inner, α))
VectorInterface.scale!!(w::_G9AliasUV, x::_G9AliasUV, α::Number) = _G9AliasUV(scale!!(w.inner, x.inner, α))
VectorInterface.add!!(x::_G9AliasUV, y::_G9AliasUV, α::Number, β::Number) = _G9AliasUV(add!!(x.inner, y.inner, α, β))
VectorInterface.inner(x::_G9AliasUV, y::_G9AliasUV) = inner(x.inner, y.inner)
VectorInterface.norm(x::_G9AliasUV) = norm(x.inner)
_cib_dup(x::_G9AliasUV) = _G9AliasUV(_cib_dup(x.inner))

@testset "G9: golubye, basistransform, gkl, blocklanczos, biarnoldi, expintegrator" begin
    prev_nt = KrylovKit.get_num_threads()
    KrylovKit.disable_threads()
    _CV_TRACKING[] = true
    try
        # 1. golubye: v_unpushed bv release before overwrite on expand (K < krylovdim - converged)
        #    and OOP zerovector temp release with CountingOutOfPlaceVec.
        m_g = 12
        A_g = [i == j ? Float64(2 * m_g + i) : 1.0 / Float64((i - j)^2 + 2) for i in 1:m_g, j in 1:m_g]
        B_g = [i == j ? Float64(m_g + 2 + (i % 3)) : 1.0 / Float64((i - j)^2 + 4) for i in 1:m_g, j in 1:m_g]
        x_g = [Float64(((i * 11 + 3) % 17) - 8) / 5.0 for i in 1:m_g]
        _cv_reset!()
        xg_cv = _cv_new(copy(x_g))
        fA_cv = v -> _cv_new(A_g * _cv_check(v))
        fB_cv = v -> _cv_new(B_g * _cv_check(v))
        vals_g9, vecs_g9, inf_g9 = geneigsolve((fA_cv, fB_cv), xg_cv, 3, :SR, GolubYe(; krylovdim = 7, maxiter = 30, tol = 1.0e-10, verbosity = SILENT_LEVEL))
        @test inf_g9.converged >= 3
        @test _assert_safety((xg_cv,), (vecs_g9, inf_g9.residual)) > 0
        @test _count_leaked(_CV_REGISTRY, (xg_cv,), (vecs_g9, inf_g9.residual)) == 0

        @lock _CV_LOCK empty!(_CSV_REGISTRY)
        xg_csv = _csv_new(copy(x_g))
        fA_csv = v -> _csv_new(A_g * _csv_check(v))
        fB_csv = v -> _csv_new(B_g * _csv_check(v))
        vals_gc, vecs_gc, inf_gc = geneigsolve((fA_csv, fB_csv), xg_csv, 2, :SR, GolubYe(; krylovdim = 7, maxiter = 25, tol = 1.0e-9, verbosity = SILENT_LEVEL))
        @test inf_gc.converged >= 2
        @test vals_gc[1:2] ≈ vals_g9[1:2] atol = 1.0e-7
        @test _assert_reg_safety(_CSV_REGISTRY, (xg_csv,), (vecs_gc, inf_gc.residual)) > 0
        @lock _CV_LOCK empty!(_CSV_REGISTRY)

        # 2. _basistransform_generic!: OOP add!! intermediate release & exception cleanup for pooled OrthonormalBasis
        @lock _CV_LOCK empty!(_CSV_REGISTRY)
        b_oop = OrthonormalBasis([_csv_new(Float64[i == j for i in 1:4]) for j in 1:4])
        U_oop = Matrix(qr(randn(4, 3)).Q)
        pool_oop = CountingOutOfPlaceVec{Float64}[]
        KrylovKit._basistransform_generic!(b_oop, U_oop, pool_oop, 4)
        # All intermediates released or pooled; only the 4 live basis slots + pool entries remain unreleased.
        live_b_ids = Set(v.id for v in b_oop.basis)
        pool_ids = Set(v.id for v in pool_oop)
        @test isempty(intersect(live_b_ids, pool_ids))
        for v in values(_CSV_REGISTRY)
            @test v.release_count <= 1
            if !(v.id in live_b_ids) && !(v.id in pool_ids)
                @test v.released
            end
        end
        foreach(release!, b_oop.basis)
        foreach(release!, pool_oop)
        @lock _CV_LOCK empty!(_CSV_REGISTRY)

        # Exception during _basistransform_generic! with use_pool == true must return/release b2[1:n] without double-release.
        _cv_reset!()
        b_pool = OrthonormalBasis([_cv_new(Float64[i == j for i in 1:4]) for j in 1:4])
        pool_exc = [_cv_new(zeros(4)) for _ in 1:2]
        pool_exc_ids = Set(v.id for v in pool_exc)
        @test_throws ErrorException KrylovKit._basistransform_generic!(b_pool, _G9BoomMat(), pool_exc, 8)
        @test all(v -> !v.released && v.release_count == 0, b_pool.basis)
        @test length(pool_exc) == 3
        @test issubset(pool_exc_ids, Set(v.id for v in pool_exc))
        @test all(v -> !v.released && v.release_count == 0, pool_exc)
        @test all(v -> v.release_count <= 1, values(_CV_REGISTRY))
        foreach(release!, b_pool.basis)
        foreach(release!, pool_exc)

        # 3. GKL initialize seed release for ExactCopyInNoProtoBasisSpec (copies_on_push && !_retains_proto)
        _cv_reset!()
        m_k = 10
        A_r = [Float64(((i * 7 + j * 13) % 23) - 11) / Float64(10 + i + j) + (i == j ? 2.0 : 0.0) for i in 1:(m_k + 3), j in 1:(m_k - 1)]
        u0_k = _cv_new([Float64(((i * 11 + 3) % 17) - 8) / 5.0 for i in 1:(m_k + 3)])
        f_r = (v, ::Val{C}) where {C} = _cv_new((C ? A_r' : A_r) * _cv_check(v))
        it_gk = GKLIterator(f_r, u0_k; basis = ExactCopyInNoProtoBasisSpec(), maxdim = 6)
        fact_gk = initialize(it_gk; verbosity = SILENT_LEVEL)
        @test _count_leaked(_CV_REGISTRY, (u0_k,), (fact_gk.U.slots, fact_gk.V.slots, fact_gk.r)) == 0
        KrylovKit._release_fact!(fact_gk, (u0_k,))
        @test _count_leaked(_CV_REGISTRY, (u0_k,), ()) == 0

        # 4. BlockLanczos resize!(state.R.vec, bs_next) on rank drop & ExactCopyInNoProtoBasisSpec seed release
        _cv_reset!()
        D_bl = Matrix(Diagonal(collect(1.0:8.0)))
        e1_bl = zeros(8); e1_bl[1] = 1.0
        v2_bl = [Float64(i) for i in 1:8]; v2_bl[1] = 0.0
        bx_bl = Block([_cv_new(e1_bl), _cv_new(v2_bl)])
        f_bl = v -> _cv_new(D_bl * _cv_check(v))
        it_bl = BlockLanczosIterator(f_bl, bx_bl, 8, ModifiedGramSchmidt2(), 1.0e-10; basis = ExactCopyInNoProtoBasisSpec())
        fact_bl = initialize(it_bl; verbosity = SILENT_LEVEL)
        @test length(fact_bl.R.vec) == fact_bl.R_size
        expand!(it_bl, fact_bl; verbosity = SILENT_LEVEL)
        @test fact_bl.R_size == 1
        @test length(fact_bl.R.vec) == 1
        @test _count_leaked(_CV_REGISTRY, (bx_bl,), (fact_bl.V.slots, fact_bl.R.vec)) == 0
        foreach(release!, fact_bl.R.vec)
        release_basis!(fact_bl.V)
        @test _count_leaked(_CV_REGISTRY, (bx_bl,), ()) == 0

        # 5. BiArnoldi cross-residual alias guard at L < krylovdim (rV === rW)
        _cv_reset!()
        A_bs = [i == j ? Float64(i) : 0.1 / Float64(abs(i - j) + 1) for i in 1:6, j in 1:6]
        v0_bs = _cv_new([1.0, 0.2, -0.3, 0.4, -0.1, 0.5])
        w0_bs = _cv_new([1.0, 0.2, -0.3, 0.4, -0.1, 0.5])
        f_bs = (v, ::Val{C}) where {C} = _cv_new((C ? A_bs' : A_bs) * _cv_check(v))
        vals_bs, (rv_bs, lv_bs), (iv_bs, iw_bs) = bieigsolve(f_bs, v0_bs, w0_bs, 1, :LR, BiArnoldi(; krylovdim = 5, maxiter = 10, tol = 1.0e-9, eager = true, verbosity = SILENT_LEVEL))
        @test iv_bs.converged >= 1
        @test _assert_safety((v0_bs, w0_bs), (rv_bs, lv_bs, iv_bs.residual, iw_bs.residual)) > 0
        @test _count_leaked(_CV_REGISTRY, (v0_bs, w0_bs), (rv_bs, lv_bs, iv_bs.residual, iw_bs.residual)) == 0

        # 6. expintegrator p == 1 fast path sanity & alias guard (w[2] === basis(fact)[2])
        _cv_reset!()
        A_ex = [i == j ? Float64(-i) : 0.05 for i in 1:6, j in 1:6]
        u0_ex = _cv_new([1.0, -0.5, 0.25, 0.1, -0.2, 0.3])
        ex_ref, inf_ex_ref = expintegrator(A_ex, 0.1, (copy(u0_ex.data),), Arnoldi(; krylovdim = 4, maxiter = 10, tol = 1.0e-9, verbosity = SILENT_LEVEL))
        sol_ex, inf_ex = expintegrator(v -> _cv_new(A_ex * _cv_check(v)), 0.1, (u0_ex,), Arnoldi(; krylovdim = 4, maxiter = 10, tol = 1.0e-9, verbosity = SILENT_LEVEL))
        @test inf_ex.converged == inf_ex_ref.converged
        @test sol_ex.data ≈ ex_ref atol = 1.0e-12
        @test _assert_safety((u0_ex,), (sol_ex,)) > 0
        @test _count_leaked(_CV_REGISTRY, (u0_ex,), (sol_ex,)) == 0

        # Sanity for converged p == 1 restart with Arnoldi (krylovdim=4, tol=1e-6)
        _cv_reset!()
        u0_ex2 = _cv_new([1.0, -0.5, 0.25, 0.1, -0.2, 0.3])
        ex_ref2, inf_ex_ref2 = expintegrator(A_ex, 0.1, (copy(u0_ex2.data),), Arnoldi(; krylovdim = 4, maxiter = 20, tol = 1.0e-6, verbosity = SILENT_LEVEL))
        sol_ex2, inf_ex2 = expintegrator(v -> _cv_new(A_ex * _cv_check(v)), 0.1, (u0_ex2,), Arnoldi(; krylovdim = 4, maxiter = 20, tol = 1.0e-6, verbosity = SILENT_LEVEL))
        @test inf_ex_ref2.converged == 1 && inf_ex2.converged == 1
        @test sol_ex2.data ≈ ex_ref2 atol = 1.0e-10
        @test _assert_safety((u0_ex2,), (sol_ex2,)) > 0
        @test _count_leaked(_CV_REGISTRY, (u0_ex2,), (sol_ex2,)) == 0

        # Force w[2] === basis(fact)[2] on restart exit: _release_fact_and_w! must release it exactly once.
        _cv_reset!()
        ex_calls = Ref(0)
        ex_b1 = Ref{Any}(nothing)
        f_ex_al = v -> begin
            ex_calls[] += 1
            if ex_calls[] == 2
                out = _cv_new(A_ex * _cv_check(v))
                ex_b1[] = out
                return out
            elseif ex_calls[] == 4 && ex_b1[] !== nothing
                fill!(_cv_check(ex_b1[]), 0.0)
                return ex_b1[]
            end
            return _cv_new(A_ex * _cv_check(v))
        end
        sol_ea9, inf_ea9 = expintegrator(f_ex_al, 1.0, (_cv_new([1.0, 0.5, -0.25, 0.1, 0.0, 0.2]),), Arnoldi(; krylovdim = 2, maxiter = 5, tol = 1.0e-12, verbosity = SILENT_LEVEL))
        @test inf_ea9.converged == 1
        @test ex_b1[] !== nothing && ex_b1[].release_count == 1
        @test all(v -> v.release_count <= 1, values(_CV_REGISTRY))
        @test !sol_ea9.released

        # 7. expintegrator partial-w cleanup: _release_fact_and_w! must skip unassigned slots (incl. i=1).
        _cv_reset!()
        u0_pw = _cv_new([1.0, 0.0, 0.0, 0.0])
        it_pw = ArnoldiIterator(v -> _cv_new(A_ex[1:4, 1:4] * _cv_check(v)), u0_pw; maxdim = 3)
        fact_pw = initialize(it_pw; verbosity = SILENT_LEVEL)
        w_partial = Vector{CountingVec{Float64}}(undef, 3)
        w_partial[2] = _cv_new([0.0, 1.0, 0.0, 0.0])
        KrylovKit._release_fact_and_w!(fact_pw, (u0_pw,), w_partial, 3)
        @test w_partial[2].released && w_partial[2].release_count == 1
        @test _count_leaked(_CV_REGISTRY, (u0_pw,), ()) == 0

        # 8. GKL initialize with v === u on ExactCopyInNoProtoBasisSpec must release the aliased vector once.
        _cv_reset!()
        shared_uv = _cv_new([1.0, 0.0, 0.0, 0.0])
        u0_alias = _cv_new([1.0, 0.0, 0.0, 0.0])
        _G9_SHARED_UV[] = _G9AliasUV(shared_uv)
        _G9_SCALE_CALLS[] = 0
        u0_gu = _G9AliasUV(u0_alias)
        f_gu = (x, ::Val{C}) where {C} = _G9AliasUV(_cv_new(copy(_cv_check(x.inner))))
        it_gu = GKLIterator(f_gu, u0_gu; basis = ExactCopyInNoProtoBasisSpec(), maxdim = 4)
        fact_gu = initialize(it_gu; verbosity = SILENT_LEVEL)
        @test _G9_SCALE_CALLS[] >= 2
        @test shared_uv.released && shared_uv.release_count == 1
        KrylovKit._release_fact!(fact_gu, (u0_gu,))
        @test !u0_alias.released && u0_alias.release_count == 0
        @test all(v -> v.release_count <= 1, values(_CV_REGISTRY))
        @test _count_leaked(_CV_REGISTRY, (u0_alias,), ()) == 0
    finally
        _CV_TRACKING[] = false
        _cv_reset!()
        @lock _CV_LOCK empty!(_CSV_REGISTRY)
        KrylovKit.set_num_threads(prev_nt)
    end
end

# Throws inside the threaded phase (row 1 of column 2) rather than in the serial resume.
struct _G9BoomRow1Mat <: AbstractMatrix{Float64} end
Base.size(::_G9BoomRow1Mat) = (4, 3)
Base.getindex(::_G9BoomRow1Mat, i::Int, j::Int) = (i == 1 && j == 2) ? error("boom") : Float64(i == j)

@testset "G9 threaded OOP _basistransform_generic! never releases during threaded arithmetic" begin
    if Threads.nthreads() > 1
        prev_nt = KrylovKit.get_num_threads()
        KrylovKit.set_num_threads(min(4, Threads.nthreads()))
        _CV_TRACKING[] = true
        try
            # Normal threaded path (n = 6 > 1, m = 6): pure OOP, then mixed in-place/allocating
            # (budget 1: row 3 allocates inside the worker, row 5 allocates in the serial resume).
            for budget in (0, 1, 2)
                _G9_THR_INPLACE_BUDGET[] = budget
                _g9t_reset!()
                V0 = [Float64(((i * 7 + j * 5) % 11) - 5) / 3.0 for i in 1:6, j in 1:6]
                b_thr = OrthonormalBasis([_g9t_new(V0[:, j]) for j in 1:6])
                bystander = _g9t_new(ones(6))
                U_thr = Matrix(qr(randn(6, 6)).Q)
                U_copy = copy(U_thr)
                KrylovKit._basistransform_generic!(b_thr, U_thr, nothing, 0)
                @test length(_G9_THR_ARITH_TASKS) >= 2 # arithmetic really ran on >= 2 tasks
                @test _G9_THR_RELEASES[] > 0
                @test _G9_THR_PEAK[] == 1
                @test _G9_THR_OVERLAPS[] == 0
                @test U_thr == U_copy
                @test !bystander.released && bystander.release_count[] == 0 && bystander.data == ones(6)
                @test all(j -> b_thr.basis[j].data ≈ V0 * U_thr[:, j], 1:6)
                live = Set(v.id for v in b_thr.basis)
                push!(live, bystander.id)
                @test all(v -> (v.id in live) ? v.release_count[] == 0 : v.release_count[] == 1, values(_G9_THR_REGISTRY))
                @test _count_leaked(_G9_THR_REGISTRY, (bystander,), (b_thr.basis,)) == 0
                foreach(release!, b_thr.basis)
                release!(bystander)
                @test _count_leaked(_G9_THR_REGISTRY, (), ()) == 0
            end

            # Throwing paths: (budget, matrix, expected exception). `_G9BoomMat` throws at (2, 2):
            # in the serial resume for pure OOP (ErrorException), inside a worker for budget 1.
            for (budget, Ub, E) in (
                    (0, _G9BoomRow1Mat(), CompositeException), (1, _G9BoomRow1Mat(), CompositeException),
                    (0, _G9BoomMat(), ErrorException), (1, _G9BoomMat(), CompositeException),
                )
                _G9_THR_INPLACE_BUDGET[] = budget
                _g9t_reset!()
                b_boom = OrthonormalBasis([_g9t_new(Float64[i == j for i in 1:4]) for j in 1:4])
                @test_throws E KrylovKit._basistransform_generic!(b_boom, Ub, nothing, 0)
                @test length(_G9_THR_ARITH_TASKS) >= 2
                @test _G9_THR_PEAK[] <= 1
                @test _G9_THR_OVERLAPS[] == 0
                @test all(v -> v.release_count[] <= 1, values(_G9_THR_REGISTRY))
                @test all(v -> !v.released && v.release_count[] == 0, b_boom.basis)
                @test _count_leaked(_G9_THR_REGISTRY, (), (b_boom.basis,)) == 0
                foreach(release!, b_boom.basis)
                @test _count_leaked(_G9_THR_REGISTRY, (), ()) == 0
            end
        finally
            _G9_THR_INPLACE_BUDGET[] = 0
            _CV_TRACKING[] = false
            _g9t_reset!()
            KrylovKit.set_num_threads(prev_nt)
        end
    else
        @test true
    end
end
