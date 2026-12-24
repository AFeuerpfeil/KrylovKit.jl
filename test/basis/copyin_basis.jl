# CopyInBasis: test-only Basis{T} implementing ONLY §4.1 required primitives
# (zero optional hooks, zero kernel overrides).
# - Copies on every getindex, setindex!, and push!
# - Poisons internal slot memory with NaN on pop!, popfirst!, resize!, empty!
# - Instruments getindex with a Threads.Atomic in-flight concurrency counter
#   asserting max_inflight <= 1 (validating is_threadsafe_basis == false)

using KrylovKit: Basis, AbstractBasisSpec, OrthonormalBasisSpec, allocate_basis, is_threadsafe_basis

struct CopyInBasisSpec <: AbstractBasisSpec
    strict::Bool
end
CopyInBasisSpec() = CopyInBasisSpec(false)

mutable struct CopyInBasis{T} <: Basis{T}
    slots::Vector{T}
    len::Int
    maxdim::Int
    inflight::Threads.Atomic{Int}
    max_inflight::Threads.Atomic{Int}
    get_count::Threads.Atomic{Int}
    set_count::Threads.Atomic{Int}
    pop_count::Threads.Atomic{Int}
    popfirst_count::Threads.Atomic{Int}
end

# Helper: deep copy that preserves VectorInterface wrapper types and breaks aliasing
_ci_copy(x::AbstractArray) = copy(x)
_ci_copy(x::Tuple) = map(_ci_copy, x)
_ci_copy(x::InnerProductVec) = InnerProductVec(_ci_copy(x.vec), x.dotf)
_ci_copy(x::VectorInterface.MinimalMVec) = VectorInterface.MinimalMVec(_ci_copy(x.vec))
_ci_copy(x::VectorInterface.MinimalSVec) = VectorInterface.MinimalSVec(_ci_copy(x.vec))
_ci_copy(x) = deepcopy(x)

# Helper: NaN-poison internal slot memory so any stale-view read fails loudly
function _ci_poison!(x::AbstractArray{T}) where {T <: AbstractFloat}
    fill!(x, T(NaN))
    return x
end
function _ci_poison!(x::AbstractArray{Complex{T}}) where {T <: AbstractFloat}
    fill!(x, Complex{T}(T(NaN), T(NaN)))
    return x
end
function _ci_poison!(x::AbstractArray)
    return x
end
function _ci_poison!(x::Tuple)
    foreach(_ci_poison!, x)
    return x
end
function _ci_poison!(x::InnerProductVec)
    _ci_poison!(x.vec)
    return x
end
function _ci_poison!(x::VectorInterface.MinimalMVec)
    _ci_poison!(x.vec)
    return x
end
function _ci_poison!(x::VectorInterface.MinimalSVec)
    _ci_poison!(x.vec)
    return x
end
_ci_poison!(x) = x

function _ci_poisoned(x::T) where {T}
    y = _ci_copy(x)
    _ci_poison!(y)
    return y
end

function _record_max!(atom::Threads.Atomic{Int}, val::Int)
    while true
        cur = atom[]
        val <= cur && return cur
        if Threads.atomic_cas!(atom, cur, val) == cur
            return val
        end
    end
end

function KrylovKit.allocate_basis(spec::CopyInBasisSpec, v::T, maxdim::Int) where {T}
    maxdim >= 1 || throw(ArgumentError("maxdim must be >= 1, got $maxdim"))
    if !spec.strict && v isa Tuple
        return allocate_basis(OrthonormalBasisSpec(), v, maxdim)
    end
    slots = Vector{T}(undef, maxdim)
    return CopyInBasis{T}(
        slots, 0, maxdim,
        Threads.Atomic{Int}(0),
        Threads.Atomic{Int}(0),
        Threads.Atomic{Int}(0),
        Threads.Atomic{Int}(0),
        Threads.Atomic{Int}(0),
        Threads.Atomic{Int}(0),
    )
end

# §4.1 Required primitives ONLY (no optional hooks, no kernel overrides)
Base.length(b::CopyInBasis) = b.len

function Base.getindex(b::CopyInBasis{T}, i::Integer)::T where {T}
    cur = Threads.atomic_add!(b.inflight, 1) + 1
    _record_max!(b.max_inflight, cur)
    Threads.atomic_add!(b.get_count, 1)
    try
        (1 <= i <= b.len) || throw(BoundsError(b, i))
        return _ci_copy(b.slots[i])
    finally
        Threads.atomic_sub!(b.inflight, 1)
    end
end

function Base.setindex!(b::CopyInBasis{T}, v::T, i::Integer) where {T}
    (1 <= i <= b.len) || throw(BoundsError(b, i))
    Threads.atomic_add!(b.set_count, 1)
    b.slots[i] = _ci_copy(v)
    return b
end

function Base.push!(b::CopyInBasis{T}, v::T) where {T}
    b.len < b.maxdim || throw(ArgumentError("CopyInBasis capacity overflow: maxdim=$(b.maxdim)"))
    Threads.atomic_add!(b.set_count, 1)
    b.len += 1
    b.slots[b.len] = _ci_copy(v)
    return b
end

function Base.pop!(b::CopyInBasis{T})::T where {T}
    b.len >= 1 || throw(ArgumentError("CopyInBasis is empty"))
    Threads.atomic_add!(b.pop_count, 1)
    out = _ci_copy(b.slots[b.len])
    b.slots[b.len] = _ci_poisoned(b.slots[b.len])
    b.len -= 1
    return out
end

function Base.popfirst!(b::CopyInBasis{T})::T where {T}
    b.len >= 1 || throw(ArgumentError("CopyInBasis is empty"))
    Threads.atomic_add!(b.popfirst_count, 1)
    out = _ci_copy(b.slots[1])
    for j in 1:(b.len - 1)
        b.slots[j] = b.slots[j + 1]
    end
    b.slots[b.len] = _ci_poisoned(b.slots[b.len])
    b.len -= 1
    return out
end

function Base.empty!(b::CopyInBasis)
    for j in 1:b.len
        b.slots[j] = _ci_poisoned(b.slots[j])
    end
    b.len = 0
    return b
end

function Base.resize!(b::CopyInBasis, k::Int)
    0 <= k <= b.len || throw(ArgumentError("CopyInBasis shrink-only resize!: k=$k, len=$(b.len)"))
    for j in (k + 1):b.len
        b.slots[j] = _ci_poisoned(b.slots[j])
    end
    b.len = k
    return b
end

function Base.sizehint!(b::CopyInBasis, n::Int)
    return b
end

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@testset "CopyInBasis unit contract & concurrency guard" begin
    @test !is_threadsafe_basis(CopyInBasis{Vector{Float64}})
    spec = CopyInBasisSpec()
    b = allocate_basis(spec, zeros(5), 4)
    @test b isa CopyInBasis{Vector{Float64}}
    @test length(b) == 0
    @test eltype(typeof(b)) === Vector{Float64}
    @test eltype(b) === Vector{Float64}

    v1 = [1.0, 2.0, 3.0, 4.0, 5.0]
    push!(b, v1)
    v1 .= -999.0 # mutating input must not affect basis
    @test b[1] == [1.0, 2.0, 3.0, 4.0, 5.0]
    g = b[1]
    g .= -888.0 # mutating returned copy must not affect basis
    @test b[1] == [1.0, 2.0, 3.0, 4.0, 5.0]

    v2 = [2.0, 3.0, 4.0, 5.0, 6.0]
    push!(b, v2)
    b[2] = [10.0, 20.0, 30.0, 40.0, 50.0]
    @test b[2] == [10.0, 20.0, 30.0, 40.0, 50.0]
    p = pop!(b)
    @test p == [10.0, 20.0, 30.0, 40.0, 50.0]
    @test all(isnan, b.slots[2]) # poisoned on pop!
    @test length(b) == 1
    push!(b, v2)
    push!(b, v2 .* 2)
    push!(b, v2 .* 3)
    @test length(b) == 4
    @test_throws ArgumentError push!(b, v2) # capacity overflow
    @test_throws ArgumentError resize!(b, 5) # grow disallowed
    resize!(b, 2)
    @test all(isnan, b.slots[3]) && all(isnan, b.slots[4])
    pf = popfirst!(b)
    @test pf == [1.0, 2.0, 3.0, 4.0, 5.0]
    @test all(isnan, b.slots[2])
    empty!(b)
    @test length(b) == 0
    @test all(isnan, b.slots[1])
    @test b.max_inflight[] <= 1

    # Tuple fallback
    bt = allocate_basis(spec, (zeros(3), zeros(3)), 4)
    @test bt isa KrylovKit.OrthonormalBasis{Tuple{Vector{Float64}, Vector{Float64}}}
    @test length(bt) == 0

    # Concurrency guard under project!! / basistransform! (must stay serial when !is_threadsafe_basis)
    b2 = allocate_basis(spec, zeros(64), 10)
    for j in 1:10
        push!(b2, randn(64))
    end
    y = zeros(10)
    KrylovKit.project!!(y, b2, randn(64))
    @test b2.max_inflight[] <= 1
    U = Matrix(qr(randn(10, 6)).Q)
    KrylovKit.basistransform!(b2, U)
    @test length(b2) == 10 # length invariant B-2
    @test b2.max_inflight[] <= 1
    # unproject!! / rank1update! / rmul!(Givens) / rmul!(Householder)
    w = zeros(64)
    KrylovKit.unproject!!(w, b2, ones(10))
    KrylovKit.rank1update!(b2, randn(64), randn(10), 0.5, 0.9)
    @test b2.max_inflight[] <= 1
    G, _ = givens(1.0, 2.0, 1, 2)
    rmul!(b2, G)
    H, _ = KrylovKit.householder(randn(6), 1:6)
    rmul!(b2, H)
    @test b2.max_inflight[] <= 1
end

@testset "CopyInBasis - all iterators" begin
    spec = CopyInBasisSpec()
    m = 20

    # 1. LanczosIterator (keepvecs=true & keepvecs=false)
    for T in (Float64, ComplexF64), mode in (:vector, :inplace, :outplace)
        A = randn(T, m, m)
        A = (A + A') / 2
        x0 = randn(T, m)
        for keepvecs in (true, false)
            orth = keepvecs ? mgs2 : mgs
            it = LanczosIterator(wrapop(A, Val(mode)), wrapvec(x0, Val(mode)), orth, keepvecs; basis = spec, maxdim = m)
            fact = initialize(it; verbosity = SILENT_LEVEL)
            @test fact.V isa CopyInBasis
            for _ in 1:6
                expand!(it, fact; verbosity = SILENT_LEVEL)
            end
            @test fact.V.max_inflight[] <= 1
            if keepvecs
                @test length(basis(fact)) == 7
                V = stack(unwrapvec, basis(fact))
                @test V' * V ≈ I
                @test A * V ≈ V * rayleighquotient(fact) + unwrapvec(residual(fact)) * rayleighextension(fact)'
                shrink!(fact, 4; verbosity = SILENT_LEVEL)
                @test length(basis(fact)) == 4
                initialize!(it, fact; verbosity = SILENT_LEVEL)
                @test length(basis(fact)) == 1
                # iterate (exercises copy_factorization)
                states = collect(Iterators.take(it, 4))
                @test length(states) == 4
                @test basis(last(states)).max_inflight[] <= 1
            else
                @test length(fact.V) == 1
                @test fact.V.maxdim == 2 # keepvecs=false allocates maxdim=2 (R-MEM NB)
                @test fact.V.popfirst_count[] == 6
            end
        end
    end

    # CopyInBasis with Threads.nthreads() >= 4: verify getindex concurrency guard
    if Threads.nthreads() >= 4
        prev_nt = KrylovKit.get_num_threads()
        KrylovKit.enable_threads()
        try
            A = randn(m, m); A = (A + A') / 2
            x0 = randn(m)
            it = LanczosIterator(A, x0, mgs2, true; basis = spec, maxdim = m)
            fact = initialize(it; verbosity = SILENT_LEVEL)
            for _ in 1:6
                expand!(it, fact; verbosity = SILENT_LEVEL)
            end
            @test basis(fact).max_inflight[] <= 1
            KrylovKit.project!!(zeros(length(basis(fact))), basis(fact), randn(m))
            KrylovKit.basistransform!(basis(fact), Matrix(qr(randn(length(basis(fact)), 4)).Q))
            @test basis(fact).max_inflight[] <= 1
        finally
            KrylovKit.set_num_threads(prev_nt)
        end
    end

    # 2. BlockLanczosIterator (bs = 3 >= 3)
    for T in (Float64, ComplexF64), mode in (:vector, :inplace, :outplace)
        A = mat_with_eigrepition(T, m, 3)
        bs = 3
        X0m = Matrix(qr(randn(T, m, bs)).Q)
        X0 = Block([wrapvec(X0m[:, j], Val(mode)) for j in 1:bs])
        it = BlockLanczosIterator(wrapop(A, Val(mode)), X0, 15, mgs2, tolerance(T); basis = spec)
        fact = initialize(it; verbosity = SILENT_LEVEL)
        @test basis(fact) isa CopyInBasis
        expand!(it, fact; verbosity = SILENT_LEVEL)
        expand!(it, fact; verbosity = SILENT_LEVEL)
        @test basis(fact).max_inflight[] <= 1
        V = stack(unwrapvec, basis(fact))
        @test V' * V ≈ I
        k = fact.k
        rs = fact.R_size
        H = fact.H[1:k, 1:k]
        R = stack(unwrapvec, fact.R[1:rs])
        e = hcat(zeros(T, rs, k - rs), I)
        @test A * V ≈ V * H + R * e
    end

    # 3. ArnoldiIterator
    for T in (Float64, ComplexF64), mode in (:vector, :inplace, :outplace)
        A = randn(T, m, m)
        x0 = randn(T, m)
        it = ArnoldiIterator(wrapop(A, Val(mode)), wrapvec(x0, Val(mode)), mgs2; basis = spec, maxdim = m)
        fact = initialize(it; verbosity = SILENT_LEVEL)
        @test basis(fact) isa CopyInBasis
        for _ in 1:6
            expand!(it, fact; verbosity = SILENT_LEVEL)
        end
        V = stack(unwrapvec, basis(fact))
        @test V' * V ≈ I
        @test A * V ≈ V * rayleighquotient(fact) + unwrapvec(residual(fact)) * rayleighextension(fact)'
        shrink!(fact, 3; verbosity = SILENT_LEVEL)
        @test length(basis(fact)) == 3
        @test basis(fact).max_inflight[] <= 1
    end

    # 4. GKLIterator — incl. initialize! with a DIFFERENT u0 (catches §7 #1 gkl.jl:228)
    for T in (Float64, ComplexF64), mode in (:vector, :inplace, :outplace, :mixed)
        A = randn(T, m + 4, m)
        u0 = randn(T, m + 4)
        u1 = randn(T, m + 4)
        it0 = GKLIterator(wrapop(A, Val(mode)), wrapvec(u0, Val(mode)), mgs2; basis = spec, maxdim = m)
        fact = initialize(it0; verbosity = SILENT_LEVEL)
        @test basis(fact, Val(:U)) isa CopyInBasis
        @test basis(fact, Val(:V)) isa CopyInBasis
        for _ in 1:4
            expand!(it0, fact; verbosity = SILENT_LEVEL)
        end
        it1 = GKLIterator(wrapop(A, Val(mode)), wrapvec(u1, Val(mode)), mgs2; basis = spec, maxdim = m)
        initialize!(it1, fact; verbosity = SILENT_LEVEL)
        @test unwrapvec(basis(fact, Val(:U))[1]) ≈ u1 / norm(u1)
        @test length(basis(fact, Val(:U))) == 1
        @test length(basis(fact, Val(:V))) == 1
        for _ in 1:3
            expand!(it1, fact; verbosity = SILENT_LEVEL)
        end
        U = stack(unwrapvec, basis(fact, Val(:U)))
        V = stack(unwrapvec, basis(fact, Val(:V)))
        @test U' * U ≈ I
        @test V' * V ≈ I
        @test A' * U ≈ V * rayleighquotient(fact)'
        @test basis(fact, Val(:U)).max_inflight[] <= 1
        @test basis(fact, Val(:V)).max_inflight[] <= 1

        # GKLIterator with keepvecs = false must not overflow CopyInBasis (B1)
        it_nokv = GKLIterator(wrapop(A, Val(mode)), wrapvec(u0, Val(mode)), mgs, false; basis = spec, maxdim = m)
        f_nokv = initialize(it_nokv; verbosity = SILENT_LEVEL)
        @test f_nokv.U isa CopyInBasis && f_nokv.U.maxdim == m
        @test f_nokv.V isa CopyInBasis && f_nokv.V.maxdim == m
        for _ in 1:4
            expand!(it_nokv, f_nokv; verbosity = SILENT_LEVEL)
        end
        @test length(f_nokv) == 5
        @test length(f_nokv.U) == 5 && length(f_nokv.V) == 5
    end

    # 5. BiArnoldiIterator
    for T in (Float64, ComplexF64), mode in (:vector, :inplace, :outplace)
        A = randn(T, m, m)
        v0 = randn(T, m)
        w0 = randn(T, m)
        it = BiArnoldiIterator(wrapop(A, Val(mode)), wrapvec(v0, Val(mode)), wrapvec(w0, Val(mode)), mgs2; basis = spec, maxdim = m)
        fact = initialize(it; verbosity = SILENT_LEVEL)
        @test basis(fact)[1] isa CopyInBasis
        @test basis(fact)[2] isa CopyInBasis
        for _ in 1:4
            expand!(it, fact; verbosity = SILENT_LEVEL)
        end
        shrink!(fact, 2; verbosity = SILENT_LEVEL)
        @test length(basis(fact)[1]) == 2
        @test length(basis(fact)[2]) == 2
        @test basis(fact)[1].max_inflight[] <= 1
        @test basis(fact)[2].max_inflight[] <= 1
    end
end

@testset "CopyInBasis - all solvers & vector modes" begin
    spec = CopyInBasisSpec()
    spec_def = OrthonormalBasisSpec()
    m = 24

    for T in (Float64, ComplexF64)
        A_sym = randn(T, m, m)
        A_sym = (A_sym + A_sym') / 2
        B_spd = randn(T, m, m)
        B_spd = B_spd' * B_spd + I
        A_ns = randn(T, m, m) .- one(T) / 2
        A_rect = randn(T, m + 4, m)
        x0 = randn(T, m)
        x1 = randn(T, m)
        xr = randn(T, m + 4)
        tol = tolerance(T)

        for mode in (:vector, :inplace, :outplace)
            wx0 = wrapvec(x0, Val(mode))
            wx1 = wrapvec(x1, Val(mode))

            # eigsolve - Lanczos
            d1, v1, info1 = eigsolve(wrapop(A_sym, Val(mode)), wx0, 3, :SR, Lanczos(; krylovdim = 10, maxiter = 30, tol, verbosity = SILENT_LEVEL, basis = spec))
            d0, _, _ = eigsolve(wrapop(A_sym, Val(mode)), wx0, 3, :SR, Lanczos(; krylovdim = 10, maxiter = 30, tol, verbosity = SILENT_LEVEL, basis = spec_def))
            @test info1.converged >= 3
            @test d1[1:3] ≈ d0[1:3]

            # eigsolve - BlockLanczos (bs = 3)
            bs = 3
            X0m = Matrix(qr(randn(T, m, bs)).Q)
            bX0 = Block([wrapvec(X0m[:, j], Val(mode)) for j in 1:bs])
            db1, _, infob1 = eigsolve(wrapop(A_sym, Val(mode)), bX0, 3, :SR, BlockLanczos(; krylovdim = 12, maxiter = 30, tol, verbosity = SILENT_LEVEL, basis = spec))
            @test infob1.converged >= 3
            @test db1[1:3] ≈ eigvals(A_sym)[1:3]

            # eigsolve - Arnoldi
            da1, _, infoa1 = eigsolve(wrapop(A_ns, Val(mode)), wx0, 3, :LR, Arnoldi(; krylovdim = 12, maxiter = 30, tol, verbosity = SILENT_LEVEL, basis = spec))
            da0, _, _ = eigsolve(wrapop(A_ns, Val(mode)), wx0, 3, :LR, Arnoldi(; krylovdim = 12, maxiter = 30, tol, verbosity = SILENT_LEVEL, basis = spec_def))
            @test infoa1.converged >= 3
            @test da1[1:3] ≊ da0[1:3]

            # schursolve
            Ts, Qs, ds, infos = schursolve(wrapop(A_ns, Val(mode)), wx0, 3, :LR, Arnoldi(; krylovdim = 12, maxiter = 30, tol, verbosity = SILENT_LEVEL, basis = spec))
            @test infos.converged >= 3
            @test ds[1:3] ≊ da0[1:3]

            # bieigsolve
            dbi, (vbi, wbi), (infov, infow) = bieigsolve(wrapop(A_ns, Val(mode)), wx0, wx1, 3, :LR, BiArnoldi(; krylovdim = 12, maxiter = 30, tol, verbosity = SILENT_LEVEL, basis = spec))
            @test infov.converged >= 3 && infow.converged >= 3
            @test dbi[1:3] ≊ da0[1:3]

            # geneigsolve - GolubYe
            dg, vg, infog = geneigsolve((wrapop(A_sym, Val(mode)), wrapop(B_spd, Val(mode))), wx0, 2, :SR, GolubYe(; krylovdim = 10, maxiter = 40, tol = relax_tol(T), verbosity = SILENT_LEVEL, basis = spec))
            @test infog.converged >= 2
            @test dg[1:2] ≈ sort(real.(eigvals(A_sym, B_spd)))[1:2] atol = relax_tol(T) * 10

            # linsolve - GMRES & GMRES-DR
            A_lin = A_ns + (maximum(abs, eigvals(A_ns)) + 1) * I
            xl, infol = linsolve(wrapop(A_lin, Val(mode)), wx0, zerovector(wx0), GMRES(; krylovdim = 8, maxiter = 20, tol = tol * norm(x0), verbosity = SILENT_LEVEL, basis = spec))
            @test infol.converged == 1
            @test A_lin * unwrapvec(xl) ≈ x0

            xld, infold = linsolve(wrapop(A_lin, Val(mode)), wx0, zerovector(wx0), GMRES(; krylovdim = 8, deflationdim = 3, maxiter = 20, tol = tol * norm(x0), verbosity = SILENT_LEVEL, basis = spec))
            @test infold.converged == 1
            @test A_lin * unwrapvec(xld) ≈ x0

            # exponentiate & expintegrator (Lanczos & Arnoldi)
            w_exl, info_exl = exponentiate(wrapop(A_sym, Val(mode)), -0.05, wx0, Lanczos(; krylovdim = 12, maxiter = 10, tol, verbosity = SILENT_LEVEL, basis = spec))
            @test info_exl.converged == 1
            @test unwrapvec(w_exl) ≈ exp(-0.05 * A_sym) * x0

            w_exa, info_exa = exponentiate(wrapop(A_ns, Val(mode)), 0.05, wx0, Arnoldi(; krylovdim = 12, maxiter = 10, tol, verbosity = SILENT_LEVEL, basis = spec))
            @test info_exa.converged == 1
            @test unwrapvec(w_exa) ≈ exp(0.05 * A_ns) * x0

            w_eil, info_eil = expintegrator(wrapop(A_sym, Val(mode)), -0.05, (wx0, wx1), Lanczos(; krylovdim = 12, maxiter = 10, tol, verbosity = SILENT_LEVEL, basis = spec))
            w_eil0, _ = expintegrator(wrapop(A_sym, Val(mode)), -0.05, (wx0, wx1), Lanczos(; krylovdim = 12, maxiter = 10, tol, verbosity = SILENT_LEVEL, basis = spec_def))
            @test info_eil.converged == 1
            @test unwrapvec(w_eil) ≈ unwrapvec(w_eil0)

            w_eia, info_eia = expintegrator(wrapop(A_ns, Val(mode)), 0.05, (wx0, wx1), Arnoldi(; krylovdim = 12, maxiter = 10, tol, verbosity = SILENT_LEVEL, basis = spec))
            w_eia0, _ = expintegrator(wrapop(A_ns, Val(mode)), 0.05, (wx0, wx1), Arnoldi(; krylovdim = 12, maxiter = 10, tol, verbosity = SILENT_LEVEL, basis = spec_def))
            @test info_eia.converged == 1
            @test unwrapvec(w_eia) ≈ unwrapvec(w_eia0)
        end

        # svdsolve, lssolve (including :mixed mode)
        for mode in (:vector, :inplace, :outplace, :mixed)
            wxr = wrapvec(xr, Val(mode))
            S, lvecs, rvecs, infosvd = svdsolve(wrapop(A_rect, Val(mode)), wxr, 3, :LR, GKL(; krylovdim = 12, maxiter = 30, tol, verbosity = SILENT_LEVEL, basis = spec))
            @test infosvd.converged >= 3
            @test S[1:3] ≈ svdvals(A_rect)[1:3]

            xls, infols = lssolve(wrapop(A_rect, Val(mode)), wxr, LSMR(; krylovdim = 10, maxiter = 40, tol = tol * 10, verbosity = SILENT_LEVEL, basis = spec))
            @test infols.converged == 1
            @test unwrapvec(xls) ≈ A_rect \ xr atol = relax_tol(T)
        end

        # realeigsolve, reallinsolve, reallssolve
        if T === ComplexF64
            B_ns = randn(T, m, m) / (4 * m)
            f_rm = buildrealmap(A_ns, B_ns)
            dr, _, infor = realeigsolve(f_rm, x0, 2, :LR, Arnoldi(; krylovdim = 14, maxiter = 30, tol, verbosity = SILENT_LEVEL, basis = spec))
            dr0, _, _ = realeigsolve(f_rm, x0, 2, :LR, Arnoldi(; krylovdim = 14, maxiter = 30, tol, verbosity = SILENT_LEVEL, basis = spec_def))
            @test infor.converged >= 2
            @test dr[1:2] ≊ dr0[1:2]

            α0 = maximum(abs, eigvals(A_ns)) + 2.0
            xrl, inforl = reallinsolve(f_rm, x0, zerovector(x0), GMRES(; krylovdim = 12, maxiter = 20, tol = tol * norm(x0), verbosity = SILENT_LEVEL, basis = spec), α0, 1.0)
            @test inforl.converged == 1
            @test x0 ≈ (α0 * xrl + f_rm(xrl))

            xrls, inforls = reallssolve(f_rm, x0, LSMR(; krylovdim = 12, maxiter = 80, tol = tol * 10, verbosity = SILENT_LEVEL, basis = spec), 1.0)
            @test inforls.converged == 1
            y_rls = A_ns * xrls + B_ns * conj(xrls)
            @test inforls.normres < relax_tol(T)
            @test A_ns' * x0 + transpose(B_ns) * conj(x0) ≈ A_ns' * y_rls + transpose(B_ns) * conj(y_rls) + xrls atol = relax_tol(T)
        end
    end

    # InnerProductVec & Tuple fallback
    m2 = 16
    W = Diagonal(1.0 .+ rand(m2))
    ip(x, y) = dot(x, W * y)
    A = randn(m2, m2)
    A = (A + A') / 2
    A_ip = x -> InnerProductVec(W \ (A * x.vec), ip)
    v_ip = InnerProductVec(randn(m2), ip)
    d_ip, _, info_ip = eigsolve(A_ip, v_ip, 2, :SR, Lanczos(; krylovdim = 10, maxiter = 20, tol = 1.0e-10, verbosity = SILENT_LEVEL, basis = spec))
    @test info_ip.converged >= 2

    A_t = (x -> (A * x[1], A * x[2]))
    v_t = (randn(m2), randn(m2))
    d_t, _, info_t = eigsolve(A_t, v_t, 2, :SR, Lanczos(; krylovdim = 10, maxiter = 20, tol = 1.0e-10, verbosity = SILENT_LEVEL, basis = spec))
    @test info_t.converged >= 2
end
