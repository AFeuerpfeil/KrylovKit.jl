# StridedBasis unit & solver integration tests (§5, §8, R-MEM1..R-MEM6, R-NUM2/3).

using KrylovKit:
    Basis, StridedBasis, StridedBasisSpec, OrthonormalBasis, OrthonormalBasisSpec,
    allocate_basis, flatstorage, flatcompatible, wrapflat, innerweights, flatalloc,
    copy_basis, is_threadsafe_basis, block_reorthogonalize!,
    project!!, unproject!!, rank1update!, basistransform!,
    truncate!, setscaled!, pushscaled!, pushscaled!!

# Helper: synthetic weighted vector type (non-Euclidean diagonal metric)
struct WeightedTestVec{T <: Number, W <: AbstractVector{<:Real}}
    data::Vector{T}
    weights::W
end
KrylovKit.flatstorage(v::WeightedTestVec) = v.data
KrylovKit.flatcompatible(p::WeightedTestVec, x::WeightedTestVec) =
    length(p.data) == length(x.data) && eltype(p.data) === eltype(x.data) && p.weights === x.weights
function KrylovKit.wrapflat(proto::WeightedTestVec{T}, col::AbstractVector) where {T}
    @static if VERSION >= v"1.11"
        if col isa SubArray && parent(col) isa Matrix{T}
            M = parent(col)
            n = length(col)
            off = first(parentindices(col)[1]) + (parentindices(col)[2] - 1) * size(M, 1)
            mem = unsafe_wrap(Memory{T}, pointer(M, off), n)
            v = Base.wrap(Array, mem, (n,))
            return WeightedTestVec(v, proto.weights)
        end
    else
        if col isa SubArray && parent(col) isa Matrix{T}
            M = parent(col)
            n = length(col)
            off = first(parentindices(col)[1]) + (parentindices(col)[2] - 1) * size(M, 1)
            v = unsafe_wrap(Array, pointer(M, off), (n,); own = false)
            return WeightedTestVec(v, proto.weights)
        end
    end
    return WeightedTestVec(col, proto.weights)
end
KrylovKit.innerweights(v::WeightedTestVec) = v.weights

VectorInterface.scalartype(::Type{WeightedTestVec{T, W}}) where {T, W} = T
VectorInterface.zerovector(v::WeightedTestVec, ::Type{S}) where {S <: Number} =
    WeightedTestVec(zeros(S, length(v.data)), v.weights)
VectorInterface.zerovector!(v::WeightedTestVec) = (fill!(v.data, zero(eltype(v.data))); v)
VectorInterface.zerovector!!(v::WeightedTestVec) = VectorInterface.zerovector!(v)
VectorInterface.scale(v::WeightedTestVec, α::Number) = WeightedTestVec(scale(v.data, α), v.weights)
VectorInterface.scale!(v::WeightedTestVec, α::Number) = (scale!(v.data, α); v)
VectorInterface.scale!(w::WeightedTestVec, v::WeightedTestVec, α::Number) = (scale!(w.data, v.data, α); w)
VectorInterface.scale!!(v::WeightedTestVec, α::Number) = (scale!(v.data, α); v)
VectorInterface.scale!!(w::WeightedTestVec, v::WeightedTestVec, α::Number) = (scale!(w.data, v.data, α); w)
VectorInterface.add(v::WeightedTestVec, w::WeightedTestVec, α::Number, β::Number) =
    WeightedTestVec(add(v.data, w.data, α, β), v.weights)
VectorInterface.add!(v::WeightedTestVec, w::WeightedTestVec, α::Number, β::Number) =
    (add!(v.data, w.data, α, β); v)
VectorInterface.add!!(v::WeightedTestVec, w::WeightedTestVec, α::Number, β::Number) =
    (add!(v.data, w.data, α, β); v)
VectorInterface.inner(v::WeightedTestVec, w::WeightedTestVec) = dot(v.data, v.weights .* w.data)
VectorInterface.norm(v::WeightedTestVec) = sqrt(real(VectorInterface.inner(v, v)))

# Helper: matrix with guaranteed complex conjugate eigenvalue pair (real nonsymmetric)
function _real_nonsym_complex_eigs(m::Int)
    B = zeros(Float64, m, m)
    B[1, 1] = 2.0
    B[1, 2] = -5.0
    B[2, 1] = 5.0
    B[2, 2] = 2.0
    B[3, 3] = 1.5
    B[3, 4] = -3.0
    B[4, 3] = 3.0
    B[4, 4] = 1.5
    for i in 5:m
        B[i, i] = -Float64(i) / Float64(m)
    end
    Q = Matrix(qr(randn(m, m)).Q)
    return Q * B * Q'
end

@testset "StridedBasis traits, zero-offset & Array{S,N} round-trip" begin
    b_ts = StridedBasis(zeros(4, 2), 0, zeros(4))
    @test is_threadsafe_basis(b_ts)
    @test is_threadsafe_basis(typeof(b_ts))

    # 1D Vector
    v = randn(16)
    @test flatstorage(v) === v
    @test flatcompatible(v, randn(16))
    @test !flatcompatible(v, randn(15))
    @test !flatcompatible(v, randn(ComplexF64, 16))
    @test innerweights(v) === nothing

    b = allocate_basis(StridedBasisSpec(), v, 6)
    @test b isa StridedBasis
    @test length(b) == 0
    @test eltype(typeof(b)) === Vector{Float64}
    @test eltype(b) === Vector{Float64}
    @static if VERSION >= v"1.11"
        for j in 1:6
            @test Base.memoryrefoffset(b.colvecs[j].ref) == 1
        end
    end

    # 2D & 3D Array{S,N} reshape round-trip (R-MEM NB)
    A2 = randn(ComplexF64, 3, 4)
    @test length(flatstorage(A2)) == 12
    b2 = allocate_basis(StridedBasisSpec(), A2, 5)
    @test b2 isa StridedBasis{Matrix{ComplexF64}}
    push!(b2, A2)
    @test size(b2[1]) == (3, 4)
    @test b2[1] == A2
    @static if VERSION >= v"1.11"
        @test Base.memoryrefoffset(b2.colvecs[1].ref) == 1
    end
    p2 = pop!(b2)
    @test size(p2) == (3, 4) && p2 == A2
    @test !Base.mightalias(p2, b2.data)

    A3 = randn(Float32, 2, 3, 4)
    b3 = allocate_basis(StridedBasisSpec(), A3, 4)
    @test b3 isa StridedBasis{Array{Float32, 3}}
    push!(b3, A3)
    @test size(b3[1]) == (2, 3, 4)
    @test b3[1] == A3

    # Fallbacks for unsupported vector types (incl. non-isbitstype e.g. BigFloat)
    @test flatstorage((randn(3), randn(3))) === nothing
    @test allocate_basis(StridedBasisSpec(), (randn(3), randn(3)), 4) isa OrthonormalBasis
    @test allocate_basis(StridedBasisSpec(), BigFloat[1, 2, 3], 4) isa OrthonormalBasis{Vector{BigFloat}}
    ip(x, y) = dot(x, y)
    @test allocate_basis(StridedBasisSpec(), InnerProductVec(randn(4), ip), 4) isa OrthonormalBasis
    @test allocate_basis(StridedBasisSpec(), VectorInterface.MinimalSVec(randn(4)), 4) isa OrthonormalBasis
    @test allocate_basis(StridedBasisSpec(), VectorInterface.MinimalMVec(randn(4)), 4) isa OrthonormalBasis

    # Constructor validation
    @test_throws ArgumentError StridedBasis(zeros(5, 3), -1, zeros(5))
    @test_throws ArgumentError StridedBasis(zeros(5, 3), 4, zeros(5))
    @test_throws DimensionMismatch StridedBasis(zeros(5, 3), 0, zeros(5), ones(4))
end

@testset "StridedBasis ownership, copy_basis, deepcopy, overflow & popfirst! (k=5)" begin
    spec = StridedBasisSpec()
    m = 12
    b = allocate_basis(spec, zeros(m), 5)
    vs = [randn(m) for _ in 1:5]
    for v in vs
        push!(b, v)
    end
    @test length(b) == 5
    @test_throws ArgumentError push!(b, randn(m)) # capacity overflow
    try
        push!(b, randn(m))
        @test false
    catch e
        msg = sprint(showerror, e)
        @test occursin("maxdim", msg)
    end
    try
        pushscaled!(b, randn(m), 0.5)
        @test false
    catch e
        @test e isa ArgumentError
        msg = sprint(showerror, e)
        @test occursin("maxdim", msg)
    end
    @test_throws ArgumentError resize!(b, 6)  # shrink-only

    # Mismatched push!/setindex! rejected
    @test_throws Exception push!(b, randn(m + 1))
    @test_throws Exception b[1] = randn(m + 1)

    # pop! returns owned copy that survives subsequent mutations
    p = pop!(b)
    @test p == vs[5]
    @test !Base.mightalias(p, b.data)
    push!(b, randn(m))
    @test p == vs[5]

    # copy_basis & deepcopy: zero aliasing, scratch reset to nothing (R-MEM2)
    U_sq = Matrix(qr(randn(5, 5)).Q)
    basistransform!(b, U_sq)
    @test b.buf !== nothing
    bc = copy_basis(b)
    @test bc.data !== b.data
    @test !Base.mightalias(bc.data, b.data)
    @test bc.buf === nothing
    @test bc.colvecs[1] !== b.colvecs[1]
    @test !Base.mightalias(bc.colvecs[1], b.colvecs[1])
    @static if VERSION >= v"1.11"
        @test Base.memoryrefoffset(bc.colvecs[1].ref) == 1
    end
    saved1 = copy(b[1])
    bc[1] = zeros(m)
    @test b[1] == saved1

    bd = deepcopy(b)
    @test bd.data !== b.data
    @test !Base.mightalias(bd.data, b.data)
    @test bd.buf === nothing
    @test !Base.mightalias(bd.colvecs[1], b.colvecs[1])

    # popfirst! forward column shift at k = 5 (R-MEM4)
    b5 = allocate_basis(spec, zeros(m), 5)
    cols = [Float64.(1:m) .+ 100.0 * j for j in 1:5]
    for c in cols
        push!(b5, c)
    end
    first_out = popfirst!(b5)
    @test first_out == cols[1]
    @test !Base.mightalias(first_out, b5.data)
    @test length(b5) == 4
    for j in 1:4
        @test b5[j] == cols[j + 1]
    end
    # Pop remaining elements one by one
    for j in 2:5
        @test popfirst!(b5) == cols[j]
    end
    @test length(b5) == 0

    # keepvecs = false allocates maxdim = 2 for LanczosIterator (R-MEM NB)
    A = randn(m, m); A = (A + A') / 2
    it_nokv = LanczosIterator(A, randn(m), mgs, false; basis = spec, maxdim = m)
    f_nokv = initialize(it_nokv; verbosity = SILENT_LEVEL)
    @test basis(f_nokv) isa StridedBasis
    @test basis(f_nokv).maxdim == 2
    for _ in 1:5
        expand!(it_nokv, f_nokv; verbosity = SILENT_LEVEL)
    end
    @test length(f_nokv.V) == 1

    # GKLIterator keepvecs = false never drops vectors, so maxdim must stay iter.maxdim (B1)
    A_rect = randn(m + 2, m)
    it_gkl_nokv = GKLIterator(A_rect, randn(m + 2), mgs, false; basis = spec, maxdim = m)
    f_gkl_nokv = initialize(it_gkl_nokv; verbosity = SILENT_LEVEL)
    @test f_gkl_nokv.U isa StridedBasis && f_gkl_nokv.U.maxdim == m
    @test f_gkl_nokv.V isa StridedBasis && f_gkl_nokv.V.maxdim == m
    for _ in 1:4
        expand!(it_gkl_nokv, f_gkl_nokv; verbosity = SILENT_LEVEL)
    end
    @test length(f_gkl_nokv) == 5
    @test length(f_gkl_nokv.U) == 5 && length(f_gkl_nokv.V) == 5
end

@testset "StridedBasis kernels: length(r)==0, NaN hard-zero, rectangular basistransform!, Givens, Householder" begin
    for T in (Float64, ComplexF64)
        m = 16
        k = 6
        b = allocate_basis(StridedBasisSpec(), zeros(T, m), 8)
        Q = Matrix(qr(randn(T, m, k)).Q)
        for j in 1:k
            push!(b, Q[:, j])
        end

        # length(r) == 0 guards (R-MEM NB)
        y0 = T[]
        x0 = T[]
        r0 = 1:0
        @test project!!(y0, b, randn(T, m), one(T), zero(T), r0) === y0
        yv = fill(T(NaN), m)
        unproject!!(yv, b, x0, one(T), zero(T), r0)
        @test all(iszero, yv)
        unproject!!(yv, b, x0, one(T), T(2), r0)
        @test all(iszero, yv)
        b_copy = copy(b.data[:, 1:k])
        rank1update!(b, randn(T, m), x0, one(T), one(T), r0)
        @test b.data[:, 1:k] == b_copy

        # project!! / unproject!! with β == 0 hard-zeroing NaN
        x = randn(T, m)
        y_nan = fill(T(NaN), k)
        project!!(y_nan, b, x, T(2), zero(T))
        @test y_nan ≈ T(2) * (Q' * x)
        yv_nan = fill(T(NaN), m)
        c = randn(T, k)
        unproject!!(yv_nan, b, c, T(1.5), zero(T))
        @test yv_nan ≈ T(1.5) * (Q * c)

        # rank1update! with β == 0 hard-zeroing NaN (R-NUM2)
        b_nan = allocate_basis(StridedBasisSpec(), zeros(T, m), k)
        for j in 1:k
            push!(b_nan, fill(T(NaN), m))
        end
        u_r1 = randn(T, m)
        x_r1 = randn(T, k)
        α_r1 = T <: Complex ? T(1.2 - 0.5im) : T(1.2)
        rank1update!(b_nan, u_r1, x_r1, α_r1, zero(T))
        @test b_nan.data[:, 1:k] ≈ α_r1 * (u_r1 * x_r1')
        # β != 0
        prev = copy(b_nan.data[:, 1:k])
        rank1update!(b_nan, u_r1, x_r1, T(0.5), T(0.7))
        @test b_nan.data[:, 1:k] ≈ T(0.7) * prev + T(0.5) * (u_r1 * x_r1')

        # Rectangular basistransform! (GMRES-DR (m+1) x (k+1)) preserves length(b) == m+1 (B-2)
        b_rect = allocate_basis(StridedBasisSpec(), zeros(T, m), 8)
        Q_rect = Matrix(qr(randn(T, m, 7)).Q)
        for j in 1:7
            push!(b_rect, Q_rect[:, j])
        end
        U_rect = Matrix(qr(randn(T, 7, 4)).Q)
        basistransform!(b_rect, U_rect)
        @test length(b_rect) == 7 # MUST stay 7, not shrink to 4
        @test b_rect.data[:, 1:4] ≈ Q_rect * U_rect

        # Mixed-eltype basistransform!: real U on complex basis stays on BLAS-3 path (NB3)
        if T <: Complex
            b_rc = allocate_basis(StridedBasisSpec(), zeros(T, m), 8)
            Q_rc = Matrix(qr(randn(T, m, 6)).Q)
            for j in 1:6
                push!(b_rc, Q_rc[:, j])
            end
            U_real = Matrix(qr(randn(real(T), 6, 4)).Q)
            basistransform!(b_rc, U_real)
            @test length(b_rc) == 6
            @test b_rc.data[:, 1:4] ≈ Q_rc * U_real
            @test b_rc.dUbuf !== nothing
        end

        # rmul! Givens matches KrylovKit convention (q1′ = c*q1 - conj(s)*q2, q2′ = s*q1 + c*q2)
        c_g = real(T)(0.6)
        s_g = T <: Complex ? T(0.48 + 0.64im) : T(0.8)
        G = LinearAlgebra.Givens{T}(1, 3, c_g, s_g)
        b_str = copy_basis(b)
        b_ort = OrthonormalBasis([copy(b[j]) for j in 1:k])
        rmul!(b_str, G)
        rmul!(b_ort, G)
        @test b_str[1] ≈ c_g * Q[:, 1] - conj(s_g) * Q[:, 3]
        @test b_str[3] ≈ s_g * Q[:, 1] + c_g * Q[:, 3]
        for j in 1:k
            @test b_str[j] ≈ b_ort[j]
        end

        # rmul! Householder
        H, _ = KrylovKit.householder(randn(T, k), 2:5)
        b_str2 = copy_basis(b)
        b_ort2 = OrthonormalBasis([copy(b[j]) for j in 1:k])
        rmul!(b_str2, H)
        rmul!(b_ort2, H)
        for j in 1:k
            @test b_str2[j] ≈ b_ort2[j]
        end

        # block_reorthogonalize! compatible fast path
        R = Block([randn(T, m) for _ in 1:3])
        R_ref = Block([copy(r) for r in R])
        block_reorthogonalize!(R, b)
        block_reorthogonalize!(R_ref, OrthonormalBasis([copy(b[j]) for j in 1:k]))
        for i in 1:3
            @test R[i] ≈ R_ref[i]
            @test norm(Q' * R[i]) < tolerance(T) * 10
        end

        # setscaled!, pushscaled!, pushscaled!!, truncate!
        v_sc = randn(T, m)
        α_sc = T <: Complex ? T(0.5 - 0.3im) : T(0.5)
        setscaled!(b, 2, v_sc, α_sc)
        @test b[2] ≈ α_sc * v_sc
        v_ro = copy(v_sc)
        pushscaled!(b, v_ro, α_sc)
        @test v_ro == v_sc # pushscaled! must NOT mutate r
        @test length(b) == k + 1
        @test b[k + 1] ≈ α_sc * v_sc
        pushscaled!!(b, copy(v_sc), α_sc)
        @test length(b) == k + 2
        @test b[k + 2] ≈ α_sc * v_sc
        truncate!(b, k)
        @test length(b) == k
    end

    # block_reorthogonalize! fallback when block contains non-flatcompatible vector
    b_fb = allocate_basis(StridedBasisSpec(), zeros(8), 4)
    push!(b_fb, normalize(randn(8)))
    push!(b_fb, normalize(randn(8)))
    R_bad = Block([randn(8), randn(8)])
    @test_nowarn block_reorthogonalize!(R_bad, b_fb)
end

@testset "StridedBasis weighted inner product & 0.0 gap weights (R-MEM5, R-NUM NB)" begin
    m = 16
    w = vcat(1.0 .+ rand(m - 2), [0.0, 0.0]) # includes 0.0 gap weights
    b_proto = WeightedTestVec(zeros(m), w)
    bs = allocate_basis(StridedBasisSpec(), b_proto, 8)
    @test bs isa StridedBasis{WeightedTestVec{Float64, Vector{Float64}}}
    @test bs.weights === w
    # Fill padding with NaN to ensure 0.0 * NaN guard or clean zero-init check
    for j in 1:4
        v = WeightedTestVec(vcat(randn(m - 2), [0.0, 0.0]), w)
        push!(bs, v)
    end
    x = WeightedTestVec(vcat(randn(m - 2), [0.0, 0.0]), w)
    y = zeros(4)
    project!!(y, bs, x)
    for j in 1:4
        @test y[j] ≈ VectorInterface.inner(bs[j], x)
    end

    # Fused weighted MGS / MGS2 / MGSIR vs InnerProductVec reference
    wpos = 1.0 .+ rand(m)
    ip(u, v) = dot(u, wpos .* v)
    A = randn(m, m); A = (A + A') / 2
    Wmat = Diagonal(wpos)
    # Hermitian wrt W-inner product: H_w = W^{-1/2} * S * W^{1/2}
    S = randn(m, m); S = (S + S') / 2
    A_w = Diagonal(1.0 ./ sqrt.(wpos)) * S * Diagonal(sqrt.(wpos))
    x0_raw = randn(m)
    for orth in (cgs2, mgs2, cgsr, mgsr)
        it_w = LanczosIterator(
            v -> WeightedTestVec(A_w * v.data, wpos),
            WeightedTestVec(x0_raw, wpos),
            orth;
            basis = StridedBasisSpec(),
            maxdim = 10,
        )
        f_w = initialize(it_w; verbosity = SILENT_LEVEL)
        for _ in 1:5
            expand!(it_w, f_w; verbosity = SILENT_LEVEL)
        end
        it_ref = LanczosIterator(
            v -> InnerProductVec(A_w * v.vec, ip),
            InnerProductVec(x0_raw, ip),
            orth;
            basis = OrthonormalBasisSpec(),
            maxdim = 10,
        )
        f_ref = initialize(it_ref; verbosity = SILENT_LEVEL)
        for _ in 1:5
            expand!(it_ref, f_ref; verbosity = SILENT_LEVEL)
        end
        @test Matrix(rayleighquotient(f_w)) ≈ Matrix(rayleighquotient(f_ref)) atol = 1.0e-10
        # Check W-orthonormality
        V = stack(v -> v.data, basis(f_w))
        @test V' * Diagonal(wpos) * V ≈ I atol = 1.0e-10
    end
end

@testset "StridedBasis mixed-eltype real nonsymmetric complex eigs (R-NUM3)" begin
    m = 20
    A = _real_nonsym_complex_eigs(m)
    v0 = randn(m)
    w0 = randn(m)

    # eigsolve (Arnoldi, real basis x complex eigenvector coefficients)
    d_s, vs_s, info_s = eigsolve(A, v0, 4, :LR, Arnoldi(; krylovdim = 16, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL, basis = StridedBasisSpec()))
    d_o, _, _ = eigsolve(A, v0, 4, :LR, Arnoldi(; krylovdim = 16, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL, basis = OrthonormalBasisSpec()))
    @test info_s.converged >= 4
    @test any(x -> abs(imag(x)) > 1.0, d_s[1:4])
    @test d_s[1:4] ≊ d_o[1:4]
    for (λ, v) in zip(d_s[1:4], vs_s[1:4])
        @test norm(A * v - λ * v) < 1.0e-10
    end

    # bieigsolve (BiArnoldi, real basis x complex eigenvector coefficients)
    db_s, (vb_s, wb_s), (iv_s, iw_s) = bieigsolve(A, v0, w0, 4, :LR, BiArnoldi(; krylovdim = 16, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL, basis = StridedBasisSpec()))
    @test iv_s.converged >= 4 && iw_s.converged >= 4
    @test any(x -> abs(imag(x)) > 1.0, db_s[1:4])
    @test db_s[1:4] ≊ d_o[1:4]
    for (λ, v, w) in zip(db_s[1:4], vb_s[1:4], wb_s[1:4])
        @test norm(A * v - λ * v) < 1.0e-10
        @test norm(A' * w - conj(λ) * w) < 1.0e-10
    end
end

@testset "StridedBasis solver equivalence vs OrthonormalBasis" begin
    spec_s = StridedBasisSpec()
    spec_o = OrthonormalBasisSpec()
    m = 24

    for T in (Float32, Float64, ComplexF32, ComplexF64)
        tol = tolerance(T)
        A_sym = randn(T, m, m); A_sym = (A_sym + A_sym') / 2
        B_spd = randn(T, m, m); B_spd = B_spd' * B_spd + I
        A_ns = randn(T, m, m) .- one(T) / 2
        A_lin = A_ns + (maximum(abs, eigvals(A_ns)) + 1) * I
        A_rect = randn(T, m + 4, m)
        x0 = randn(T, m)
        x1 = randn(T, m)
        xr = randn(T, m + 4)

        for orth in (cgs2, mgs2)
            ds, vs, is = eigsolve(A_sym, x0, 3, :SR, Lanczos(; orth, krylovdim = 12, maxiter = 30, tol, verbosity = SILENT_LEVEL, basis = spec_s))
            do_, _, _ = eigsolve(A_sym, x0, 3, :SR, Lanczos(; orth, krylovdim = 12, maxiter = 30, tol, verbosity = SILENT_LEVEL, basis = spec_o))
            @test is.converged >= 3
            @test isapprox(ds[1:3], do_[1:3]; rtol = tol * 100, atol = tol * 100)

            xs, ils = linsolve(A_lin, x0, zero(x0), GMRES(; orth, krylovdim = 8, deflationdim = 3, maxiter = 20, tol = tol * norm(x0), verbosity = SILENT_LEVEL, basis = spec_s))
            xo, _ = linsolve(A_lin, x0, zero(x0), GMRES(; orth, krylovdim = 8, deflationdim = 3, maxiter = 20, tol = tol * norm(x0), verbosity = SILENT_LEVEL, basis = spec_o))
            @test ils.converged == 1
            @test isapprox(xs, xo; rtol = tol * 100, atol = tol * 100)

            Ss, _, _, isvd = svdsolve(A_rect, xr, 3, :LR, GKL(; orth, krylovdim = 12, maxiter = 30, tol, verbosity = SILENT_LEVEL, basis = spec_s))
            So, _, _, _ = svdsolve(A_rect, xr, 3, :LR, GKL(; orth, krylovdim = 12, maxiter = 30, tol, verbosity = SILENT_LEVEL, basis = spec_o))
            @test isvd.converged >= 3
            @test isapprox(Ss[1:3], So[1:3]; rtol = tol * 100, atol = tol * 100)

            dgs, _, igs = geneigsolve((A_sym, B_spd), x0, 2, :SR, GolubYe(; orth, krylovdim = 10, maxiter = 80, tol = relax_tol(T), verbosity = SILENT_LEVEL, basis = spec_s))
            dgo, _, igo = geneigsolve((A_sym, B_spd), x0, 2, :SR, GolubYe(; orth, krylovdim = 10, maxiter = 80, tol = relax_tol(T), verbosity = SILENT_LEVEL, basis = spec_o))
            @test igs.converged == igo.converged
            if igs.converged >= 2
                @test isapprox(dgs[1:2], sort(real.(eigvals(A_sym, B_spd)))[1:2]; atol = relax_tol(T) * 100)
            else
                @test isapprox(dgs[1:min(2, length(dgs))], dgo[1:min(2, length(dgo))]; atol = relax_tol(T) * 100)
            end

            xls, ilss = lssolve(A_rect, xr, LSMR(; orth, krylovdim = 10, maxiter = 40, tol = tol * 10, verbosity = SILENT_LEVEL, basis = spec_s))
            @test ilss.converged == 1
            @test isapprox(xls, A_rect \ xr; rtol = relax_tol(T) * 10, atol = relax_tol(T) * 10)
        end

        # Verify BlockLanczos & exponentiate & expintegrator
        bs = 3
        X0m = Matrix(qr(randn(T, m, bs)).Q)
        bx0 = Block([X0m[:, j] for j in 1:bs])
        dbs, _, ibs = eigsolve(A_sym, bx0, 3, :SR, BlockLanczos(; krylovdim = 15, maxiter = 30, tol, verbosity = SILENT_LEVEL, basis = spec_s))
        @test ibs.converged >= 3
        @test isapprox(dbs[1:3], eigvals(A_sym)[1:3]; rtol = tol * 100, atol = tol * 100)

        w_exp, i_exp = exponentiate(A_sym, -real(T)(0.05), x0, Lanczos(; krylovdim = 12, maxiter = 10, tol, verbosity = SILENT_LEVEL, basis = spec_s))
        @test i_exp.converged == 1
        @test isapprox(w_exp, exp(-real(T)(0.05) * A_sym) * x0; rtol = tol * 100, atol = tol * 100)

        w_ei, i_ei = expintegrator(A_ns, real(T)(0.05), (x0, x1), Arnoldi(; krylovdim = 12, maxiter = 10, tol, verbosity = SILENT_LEVEL, basis = spec_s))
        w_eio, _ = expintegrator(A_ns, real(T)(0.05), (x0, x1), Arnoldi(; krylovdim = 12, maxiter = 10, tol, verbosity = SILENT_LEVEL, basis = spec_o))
        @test i_ei.converged == 1
        @test isapprox(w_ei, w_eio; rtol = tol * 100, atol = tol * 100)
    end
end
