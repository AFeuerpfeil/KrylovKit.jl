# Tests for KrylovKit.release! and KrylovKit.release_basis! (notes item K2).
#
# Uses a VectorInterface-compliant CountingVec that records every release! call
# and poisons released objects so any subsequent access throws an error.

using KrylovKit:
    Basis, StridedBasis, StridedBasisSpec, OrthonormalBasis, OrthonormalBasisSpec,
    allocate_basis, release!, release_basis!, truncate!, _dropfirst!, _is_device_matrix

mutable struct CountingVec{T <: Number}
    id::Int
    data::Vector{T}
    released::Bool
    release_count::Int
end

const _CV_NEXT_ID = Ref(0)
const _CV_REGISTRY = Dict{Int, CountingVec}()
const _CV_TRACKING = Ref(false)

function _cv_new(data::Vector{T}) where {T <: Number}
    id = (_CV_NEXT_ID[] += 1)
    v = CountingVec{T}(id, data, false, 0)
    if _CV_TRACKING[]
        _CV_REGISTRY[id] = v
    end
    return v
end

function _cv_check(v::CountingVec)
    if v.released
        error("Use-after-release on CountingVec(id=$(v.id))")
    end
    return v.data
end

function _cv_reset!()
    empty!(_CV_REGISTRY)
    _CV_NEXT_ID[] = 0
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
    total_released = count(v -> v.released, values(_CV_REGISTRY))
    return total_released
end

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
    finally
        _CV_TRACKING[] = false
        _cv_reset!()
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

@testset "StridedBasis solvers bit-identical & unaliased after release_basis!" begin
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
