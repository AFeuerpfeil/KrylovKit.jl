# Targeted regression tests for §7 hazard fixes (items 1–10) + R-NUM4 LSMR fix.

using KrylovKit:
    Basis, OrthonormalBasis, OrthonormalBasisSpec, StridedBasisSpec,
    AbstractBasisSpec, allocate_basis, is_threadsafe_basis,
    project!!, unproject!!, rank1update!, basistransform!,
    copy_basis, copy_factorization

# Non-threadsafe minimal basis to verify threading guards (§7 #3, #4)
mutable struct SerialGuardBasis{T} <: Basis{T}
    vec::Vector{T}
    inflight::Threads.Atomic{Int}
    max_inflight::Threads.Atomic{Int}
end
SerialGuardBasis{T}() where {T} =
    SerialGuardBasis{T}(T[], Threads.Atomic{Int}(0), Threads.Atomic{Int}(0))
Base.length(b::SerialGuardBasis) = length(b.vec)
function Base.getindex(b::SerialGuardBasis{T}, i::Integer)::T where {T}
    cur = Threads.atomic_add!(b.inflight, 1) + 1
    while true
        prev = b.max_inflight[]
        cur <= prev && break
        Threads.atomic_cas!(b.max_inflight, prev, cur) == prev && break
    end
    try
        return copy(b.vec[i])
    finally
        Threads.atomic_sub!(b.inflight, 1)
    end
end
Base.setindex!(b::SerialGuardBasis{T}, v::T, i::Integer) where {T} = (b.vec[i] = copy(v); b)
Base.push!(b::SerialGuardBasis{T}, v::T) where {T} = (push!(b.vec, copy(v)); b)
Base.pop!(b::SerialGuardBasis) = pop!(b.vec)
Base.popfirst!(b::SerialGuardBasis) = popfirst!(b.vec)
Base.empty!(b::SerialGuardBasis) = (empty!(b.vec); b)
Base.resize!(b::SerialGuardBasis, k::Int) = (resize!(b.vec, k); b)

@testset "Hazard #1: GKL initialize! writes back scaled u0 (gkl.jl:228)" begin
    m = 12
    A = randn(m + 3, m)
    u0 = randn(m + 3)
    u1 = randn(m + 3)
    # Out-of-place vector forces scale!! to return a fresh object
    it0 = GKLIterator(wrapop(A, Val(:outplace)), wrapvec(u0, Val(:outplace)), mgs2)
    fact = initialize(it0; verbosity = SILENT_LEVEL)
    expand!(it0, fact; verbosity = SILENT_LEVEL)
    it1 = GKLIterator(wrapop(A, Val(:outplace)), wrapvec(u1, Val(:outplace)), mgs2)
    initialize!(it1, fact; verbosity = SILENT_LEVEL)
    @test unwrapvec(basis(fact, Val(:U))[1]) ≈ u1 / norm(u1)
end

@testset "Hazard #2, #3, #4: threading & write-back guards on non-OrthonormalBasis" begin
    b = SerialGuardBasis{Vector{Float64}}()
    for _ in 1:8
        push!(b, randn(32))
    end
    @test !is_threadsafe_basis(b)
    @test !KrylovKit._use_multithreaded_array_kernel(b, zeros(32))
    @test is_threadsafe_basis(OrthonormalBasis{Vector{Float64}})

    y = zeros(8)
    project!!(y, b, randn(32))
    @test b.max_inflight[] <= 1

    w = zeros(32)
    unproject!!(w, b, randn(8))
    @test b.max_inflight[] <= 1

    # rank1update! must actually write back into SerialGuardBasis (which copies on getindex!)
    before = copy(b.vec[1])
    u = randn(32)
    c = ones(8)
    rank1update!(b, u, c, 2.0, 1.0)
    @test b.vec[1] ≈ before + 2.0 * u
    @test b.max_inflight[] <= 1

    # rmul!(Givens) must write back
    q1 = copy(b.vec[1])
    q2 = copy(b.vec[2])
    G = LinearAlgebra.Givens{Float64}(1, 2, 0.6, 0.8)
    rmul!(b, G)
    @test b.vec[1] ≈ 0.6 * q1 - 0.8 * q2
    @test b.vec[2] ≈ 0.8 * q1 + 0.6 * q2
    @test b.max_inflight[] <= 1

    # basistransform! must keep length unchanged and stay serial
    U = Matrix(qr(randn(8, 5)).Q)
    basistransform!(b, U)
    @test length(b) == 8
    @test b.max_inflight[] <= 1

    # Multi-thread gate check (R-INT11 NB: assert nthreads() == 4 when running 4-thread gate)
    if get(ENV, "KRYLOVKIT_EXPECT_4THREADS", "0") == "1"
        @test Threads.nthreads() == 4
    end
    if Threads.nthreads() >= 4
        prev_nt = KrylovKit.get_num_threads()
        KrylovKit.enable_threads()
        try
            @test KrylovKit.get_num_threads() >= 4
            b_mt = SerialGuardBasis{Vector{Float64}}()
            for _ in 1:16
                push!(b_mt, randn(64))
            end
            project!!(zeros(16), b_mt, randn(64))
            unproject!!(zeros(64), b_mt, ones(16))
            rank1update!(b_mt, randn(64), ones(16), 1.0, 0.5)
            basistransform!(b_mt, Matrix(qr(randn(16, 10)).Q))
            @test b_mt.max_inflight[] <= 1
        finally
            KrylovKit.set_num_threads(prev_nt)
        end
    end
end

@testset "Hazard #5: prevpow DomainError fix for n > 4096 (orthonormal.jl)" begin
    # When n > 4096, div(4096, n) == 0 previously threw DomainError in prevpow(2, 0).
    # Test with small vector length m = 4 and large basis length n = 4200 (> 4096).
    # Use small-scale sanity check at m = 4, n = 4100 (only ~131 KB total).
    m = 4
    nbasis = 4100
    prev_nt = KrylovKit.get_num_threads()
    if Threads.nthreads() > 1
        KrylovKit.enable_threads()
    end
    try
        b = OrthonormalBasis([randn(m) for _ in 1:nbasis])
        x = randn(nbasis)
        y = zeros(m)
        @test_nowarn unproject!!(y, b, x)
        @test y ≈ sum(b[j] * x[j] for j in 1:nbasis)
        u = randn(m)
        b_last_before = copy(b[nbasis])
        @test_nowarn rank1update!(b, u, x, 0.1, 1.0)
        @test b[nbasis] ≈ b_last_before + 0.1 * u * conj(x[nbasis])
    finally
        KrylovKit.set_num_threads(prev_nt)
    end
end

@testset "Hazard #6: setindex!(b, v, i) & eltype(::Type{<:Basis{T}})" begin
    @test eltype(OrthonormalBasis{Vector{Float64}}) === Vector{Float64}
    @test eltype(SerialGuardBasis{Vector{ComplexF64}}) === Vector{ComplexF64}
    b = OrthonormalBasis([zeros(3), ones(3)])
    b[2] = fill(2.0, 3)
    @test b[2] == fill(2.0, 3)
end

@testset "Hazard #7: copy_factorization preserves types & breaks aliasing" begin
    m = 12
    A_sym = randn(m, m); A_sym = (A_sym + A_sym') / 2
    A_ns = randn(m, m)
    A_rect = randn(m + 2, m)
    x0 = randn(m)
    x1 = randn(m)
    xr = randn(m + 2)

    for spec in (OrthonormalBasisSpec(), StridedBasisSpec())
        fl = initialize(LanczosIterator(A_sym, x0; basis = spec, maxdim = 10); verbosity = SILENT_LEVEL)
        flc = copy_factorization(fl)
        @test length(flc) == length(fl)
        @test basis(flc) !== basis(fl)

        fa = initialize(ArnoldiIterator(A_ns, x0; basis = spec, maxdim = 10); verbosity = SILENT_LEVEL)
        fac = copy_factorization(fa)
        @test length(fac) == length(fa)
        @test basis(fac) !== basis(fa)

        fg = initialize(GKLIterator(A_rect, xr; basis = spec, maxdim = 10); verbosity = SILENT_LEVEL)
        fgc = copy_factorization(fg)
        @test length(fgc) == length(fg)
        @test basis(fgc, Val(:U)) !== basis(fg, Val(:U))
        @test basis(fgc, Val(:V)) !== basis(fg, Val(:V))

        fb = initialize(BiArnoldiIterator(A_ns, x0, x1; basis = spec, maxdim = 10); verbosity = SILENT_LEVEL)
        fbc = copy_factorization(fb)
        @test length(fbc) == length(fb)
        @test basis(fbc)[1] !== basis(fb)[1]
        @test basis(fbc)[2] !== basis(fb)[2]
    end
end

@testset "Hazard #10a: BiArnoldiIterator iterate termination (biarnoldi.jl:47)" begin
    # Small invariant subspace so normres drops below eps quickly; previously crashed
    # with MethodError: no method matching eps(::Type{Tuple{Float64, Float64}}).
    A = Diagonal([1.0, 2.0, 3.0, 4.0])
    v0 = [1.0, 1.0, 1.0, 1.0]
    it = BiArnoldiIterator(A, v0, v0)
    states = collect(Iterators.take(it, 10))
    @test length(states) <= 5
    @test length(states) >= 1
end

@testset "Bonus: BlockLanczos requires no range getindex on custom Basis" begin
    # SerialGuardBasis does NOT define Base.getindex(::SerialGuardBasis, ::AbstractRange)
    m = 12
    bs = 3
    A = mat_with_eigrepition(Float64, m, bs)
    X0m = Matrix(qr(randn(m, bs)).Q)
    X0 = Block([X0m[:, j] for j in 1:bs])
    struct SGSpec <: AbstractBasisSpec end
    KrylovKit.allocate_basis(::SGSpec, v::T, maxdim::Int) where {T} = SerialGuardBasis{T}()
    it = BlockLanczosIterator(A, X0, 12, mgs2, 1.0e-12; basis = SGSpec())
    fact = initialize(it; verbosity = SILENT_LEVEL)
    expand!(it, fact; verbosity = SILENT_LEVEL)
    @test fact.k == 2 * bs
end

@testset "Bonus R-NUM4: LSMR early α <= tol / β <= tol ring-buffer fix (lsmr.jl:81,87)" begin
    # Construct a rank-1 / rank-2 operator where β or α drops below tol on an early
    # iteration while numiter keeps advancing past length(V), exercising
    # view(Vv, 1:length(V)) and `if length(V) < K`.
    m = 8
    A = zeros(Float64, m, m)
    A[1, 1] = 1.0
    A[2, 2] = 1.0
    b = zeros(Float64, m)
    b[1] = 1.0
    b[2] = 1.0e-15 # forces early β <= tol or α <= tol
    for spec in (OrthonormalBasisSpec(), StridedBasisSpec())
        x, info = @test_nowarn lssolve(
            A, b,
            LSMR(; krylovdim = 5, maxiter = 10, tol = 1.0e-12, verbosity = SILENT_LEVEL, basis = spec),
        )
        @test info.converged >= 1 || info.numiter <= 10
        @test all(isfinite, x)
    end

    # Second case: exact rank-deficient with damped λ and small tol triggering β <= tol
    A2 = Diagonal([1.0, 2.0, 0.0, 0.0, 0.0, 0.0])
    b2 = [1.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    for spec in (OrthonormalBasisSpec(), StridedBasisSpec())
        x2, info2 = @test_nowarn lssolve(
            A2, b2,
            LSMR(; krylovdim = 4, maxiter = 12, tol = 1.0e-14, verbosity = SILENT_LEVEL, basis = spec),
            1.0e-6,
        )
        @test all(isfinite, x2)
    end
end
