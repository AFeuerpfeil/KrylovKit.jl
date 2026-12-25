# GPU StridedBasis tests (gated separate environment; run via gpu-test-run on afeuerpfeil-gpu-1).
# Covers §8, R-MEM4, R-MEM7, R-MEM11, R-NUM2, R-NUM3.

using KrylovKit:
    StridedBasis, StridedBasisSpec, OrthonormalBasis, OrthonormalBasisSpec,
    allocate_basis, flatstorage, flatcompatible, wrapflat, copy_basis,
    is_threadsafe_basis, _is_device_matrix,
    project!!, unproject!!, rank1update!, basistransform!,
    truncate!, setscaled!, pushscaled!, pushscaled!!

function _gpu_real_nonsym_complex_eigs(m::Int)
    B = zeros(Float32, m, m)
    B[1, 1] = 2.0f0
    B[1, 2] = -5.0f0
    B[2, 1] = 5.0f0
    B[2, 2] = 2.0f0
    B[3, 3] = 1.5f0
    B[3, 4] = -3.0f0
    B[4, 3] = 3.0f0
    B[4, 4] = 1.5f0
    for i in 5:m
        B[i, i] = -Float32(i) / Float32(m)
    end
    Q = Matrix(qr(randn(Float32, m, m)).Q)
    return Q * B * Q'
end

@testset "KrylovKitCUDAExt device traits & view offsets" begin
    dM = CUDA.zeros(Float32, 16, 4)
    @test _is_device_matrix(dM)
    @test _is_device_matrix(view(dM, 1:8, 1:2))
    @test _is_device_matrix(reshape(dM, 8, 8))
    @test _is_device_matrix(adjoint(dM))
    @test _is_device_matrix(transpose(dM))

    dv = CUDA.randn(Float32, 16)
    @test flatstorage(dv) === dv
    @test flatcompatible(dv, CUDA.randn(Float32, 16))
    @test !flatcompatible(dv, CUDA.randn(Float32, 15))

    b = allocate_basis(StridedBasisSpec(), dv, 6)
    @test b isa StridedBasis
    @test !is_threadsafe_basis(b) # R-MEM7: false for device matrices
    @test !is_threadsafe_basis(typeof(b)) # NB5: type-level matches instance method
    @test length(b) == 0

    # Verify view(CuMatrix, :, j) preserves column offsets on device (OQ-3)
    cols_h = [randn(Float32, 16) for _ in 1:4]
    for c in cols_h
        push!(b, CuArray(c))
    end
    for j in 1:4
        @test Array(b[j]) ≈ cols_h[j]
    end
    # Verify mutating column 2 does not alias column 1
    c2_new = randn(Float32, 16)
    b[2] = CuArray(c2_new)
    @test Array(b[1]) ≈ cols_h[1]
    @test Array(b[2]) ≈ c2_new
end

@testset "GPU StridedBasis popfirst! (k=5), copy_basis, kernels" begin
    m = 32
    cols = [Float32.(1:m) .+ 100.0f0 * j for j in 1:5]
    b5 = allocate_basis(StridedBasisSpec(), CUDA.zeros(Float32, m), 5)
    for c in cols
        push!(b5, CuArray(c))
    end
    # Forward column-by-column shift (no overlapping copyto! UB on CUDA — R-MEM4)
    out1 = popfirst!(b5)
    @test Array(out1) == cols[1]
    @test length(b5) == 4
    for j in 1:4
        @test Array(b5[j]) == cols[j + 1]
    end
    # Owned pop! copy survives mutation
    out_last = pop!(b5)
    @test Array(out_last) == cols[5]
    push!(b5, CUDA.zeros(Float32, m))
    @test Array(out_last) == cols[5]

    # copy_basis zero-aliasing on device
    bc = copy_basis(b5)
    @test bc.data !== b5.data
    @test bc.buf === nothing && bc.dhbuf === nothing && bc.dUbuf === nothing
    bc[1] = CUDA.zeros(Float32, m)
    @test Array(b5[1]) == cols[2]

    # Device kernels with host coefficient arrays (Float32 & ComplexF32)
    for T in (Float32, ComplexF32)
        k = 6
        b = allocate_basis(StridedBasisSpec(), CUDA.zeros(T, m), 8)
        Qh = Matrix(qr(randn(T, m, k)).Q)
        for j in 1:k
            push!(b, CuArray(Qh[:, j]))
        end
        xh = randn(T, m)
        xd = CuArray(xh)
        yh = fill(T(NaN), k)
        project!!(yh, b, xd, T(1.5), zero(T))
        @test yh ≈ T(1.5) * (Qh' * xh) atol = 1.0f-4

        ch = randn(T, k)
        yd = CuArray(fill(T(NaN), m))
        unproject!!(yd, b, ch, T(2.0), zero(T))
        @test Array(yd) ≈ T(2.0) * (Qh * ch) atol = 1.0f-4

        # rank1update! with β == 0 hard-zeroing NaN
        bn = allocate_basis(StridedBasisSpec(), CUDA.zeros(T, m), k)
        for _ in 1:k
            push!(bn, CuArray(fill(T(NaN), m)))
        end
        uh = randn(T, m)
        rank1update!(bn, CuArray(uh), ch, T(0.8), zero(T))
        @test Array(bn.data[:, 1:k]) ≈ T(0.8) * (uh * ch') atol = 1.0f-4

        # Rectangular basistransform! preserves length(b) == k (including SubArray/Adjoint host U)
        Uh = Matrix(qr(randn(T, k, 4)).Q)
        basistransform!(b, Uh)
        @test length(b) == k
        @test Array(b.data[:, 1:4]) ≈ Qh * Uh atol = 1.0f-4

        Uh_big = Matrix(qr(randn(T, k, k)).Q)
        U_sub = view(view(Uh_big, 1:k, 1:k), :, 1:4)
        b_prev = Array(b.data[:, 1:k])
        basistransform!(b, U_sub)
        @test Array(b.data[:, 1:4]) ≈ b_prev * U_sub atol = 1.0f-4

        U_adj = view(Uh_big', :, 1:4)
        b_prev2 = Array(b.data[:, 1:k])
        basistransform!(b, U_adj)
        @test Array(b.data[:, 1:4]) ≈ b_prev2 * U_adj atol = 1.0f-4

        # Mixed-eltype real U on complex GPU basis (NB3)
        if T <: Complex
            U_real_h = Matrix(qr(randn(real(T), k, 4)).Q)
            b_prev3 = Array(b.data[:, 1:k])
            basistransform!(b, U_real_h)
            @test Array(b.data[:, 1:4]) ≈ b_prev3 * U_real_h atol = 1.0f-4
        end

        # Non-contiguous host row views in project!! / unproject!!
        M_row = fill(T(NaN), 3, k)
        project!!(view(M_row, 2, :), b, xd, one(T), zero(T))
        @test view(M_row, 2, :) ≈ Array(b.data[:, 1:k])' * xh atol = 1.0f-4
        unproject!!(yd, b, view(M_row, 2, :), one(T), zero(T))
        @test Array(yd) ≈ Array(b.data[:, 1:k]) * view(M_row, 2, :) atol = 1.0f-4

        # Givens rmul! must use length-n wbuf and NOT allocate full (n, maxdim) buf
        cg = real(T)(0.6)
        sg = T <: Complex ? T(0.48 + 0.64im) : T(0.8)
        G = LinearAlgebra.Givens{T}(1, 3, cg, sg)
        b_ref = [Array(b[j]) for j in 1:4]
        bg = allocate_basis(StridedBasisSpec(), CUDA.zeros(T, m), 8)
        for j in 1:4
            push!(bg, CuArray(b_ref[j]))
        end
        @test bg.buf === nothing && bg.wbuf === nothing
        rmul!(bg, G)
        @test bg.wbuf !== nothing && bg.buf === nothing
        @test Array(bg[1]) ≈ cg * b_ref[1] - conj(sg) * b_ref[3] atol = 1.0f-4
        @test Array(bg[3]) ≈ sg * b_ref[1] + cg * b_ref[3] atol = 1.0f-4
        rmul!(b, G)
        @test Array(b[1]) ≈ cg * b_ref[1] - conj(sg) * b_ref[3] atol = 1.0f-4
        @test Array(b[3]) ≈ sg * b_ref[1] + cg * b_ref[3] atol = 1.0f-4
    end
end

@testset "GPU StridedBasis solvers & mixed-eltype real×complex (R-NUM3)" begin
    m = 24
    Ah_sym = randn(Float32, m, m); Ah_sym = (Ah_sym + Ah_sym') / 2
    Ad_sym = CuArray(Ah_sym)
    x0h = randn(Float32, m)
    x0d = CuArray(x0h)

    d_g, v_g, i_g = eigsolve(Ad_sym, x0d, 3, :SR, Lanczos(; krylovdim = 12, maxiter = 30, tol = 1.0f-5, verbosity = SILENT_LEVEL, basis = StridedBasisSpec()))
    d_c, _, _ = eigsolve(Ah_sym, x0h, 3, :SR, Lanczos(; krylovdim = 12, maxiter = 30, tol = 1.0f-5, verbosity = SILENT_LEVEL, basis = OrthonormalBasisSpec()))
    @test i_g.converged >= 3
    @test d_g[1:3] ≈ d_c[1:3] atol = 1.0f-3

    # Mixed-eltype real nonsymmetric eigsolve & bieigsolve with complex eigenvalues (R-NUM3)
    Ah_ns = _gpu_real_nonsym_complex_eigs(m)
    Ad_ns = CuArray(Ah_ns)
    w0h = randn(Float32, m)
    w0d = CuArray(w0h)

    de_g, ve_g, ie_g = eigsolve(Ad_ns, x0d, 4, :LR, Arnoldi(; krylovdim = 16, maxiter = 20, tol = 1.0f-4, verbosity = SILENT_LEVEL, basis = StridedBasisSpec()))
    @test ie_g.converged >= 4
    @test any(x -> abs(imag(x)) > 1.0f0, de_g[1:4])
    for (λ, v) in zip(de_g[1:4], ve_g[1:4])
        vh = Array(v)
        @test norm(Ah_ns * vh - λ * vh) < 1.0f-2
    end

    db_g, (vb_g, wb_g), (iv_g, iw_g) = bieigsolve(Ad_ns, x0d, w0d, 4, :LR, BiArnoldi(; krylovdim = 16, maxiter = 20, tol = 1.0f-4, verbosity = SILENT_LEVEL, basis = StridedBasisSpec()))
    @test iv_g.converged >= 4 && iw_g.converged >= 4
    @test any(x -> abs(imag(x)) > 1.0f0, db_g[1:4])
    for (λ, v, w) in zip(db_g[1:4], vb_g[1:4], wb_g[1:4])
        @test norm(Ah_ns * Array(v) - λ * Array(v)) < 1.0f-2
        @test norm(Ah_ns' * Array(w) - conj(λ) * Array(w)) < 1.0f-2
    end
end

@testset "GPU basistransform! mixed-eltype device U & reusable host staging (0.10.7)" begin
    m, k, nkeep = 32, 6, 4
    for T in (ComplexF32, Float64)
        Qh = Matrix(qr(randn(T, m, k)).Q)
        b = allocate_basis(StridedBasisSpec(), CUDA.zeros(T, m), 8)
        for j in 1:k
            push!(b, CuArray(Qh[:, j]))
        end
        # Device U with a different (promotable) eltype: broadcast-converted on device,
        # no scalar-indexing fallback.
        Uh32 = Matrix(qr(randn(Float32, k, k)).Q)[:, 1:nkeep]
        Ud32 = CuArray(Uh32)
        b_prev = Array(b.data[:, 1:k])
        # Scalar indexing is disallowed in non-interactive sessions, so a scalar fallback errors.
        basistransform!(b, Ud32)
        @test length(b) == k
        @test Array(b.data[:, 1:nkeep]) ≈ b_prev * T.(Uh32) atol = 1.0f-4
        # Device adjoint wrapper with different eltype (k × nkeep view of a CuMatrix)
        Ud32_adj = CuArray(Matrix(Uh32'))'
        b_prev2 = Array(b.data[:, 1:k])
        basistransform!(b, Ud32_adj)
        @test Array(b.data[:, 1:nkeep]) ≈ b_prev2 * T.(Uh32) atol = 1.0f-4

        # Host U path with different eltype: staged through lazily allocated host hUbuf,
        # reused across calls (no new Matrix per call).
        @test b.hUbuf === nothing
        # Same-eltype host Matrix{T} U uploads directly: hUbuf stays unallocated.
        Uhm = Matrix(qr(randn(T, k, k)).Q)[:, 1:nkeep]
        b_prev0 = Array(b.data[:, 1:k])
        basistransform!(b, Uhm)
        @test b.hUbuf === nothing
        @test Array(b.data[:, 1:nkeep]) ≈ b_prev0 * Uhm atol = 1.0f-4
        Uh = Matrix(qr(randn(Float32, k, k)).Q)[:, 1:nkeep]
        basistransform!(b, Uh)
        hu = b.hUbuf
        @test hu isa Matrix{T} && size(hu) == (b.maxdim, b.maxdim)
        b_prev3 = Array(b.data[:, 1:k])
        basistransform!(b, Uh)
        @test b.hUbuf === hu
        @test Array(b.data[:, 1:nkeep]) ≈ b_prev3 * T.(Uh) atol = 1.0f-4
        # Same-eltype non-Matrix host U (SubArray) also reuses hUbuf
        Uhs = Matrix(qr(randn(T, k, k)).Q)
        Usub = view(Uhs, :, 1:nkeep)
        b_prev4 = Array(b.data[:, 1:k])
        basistransform!(b, Usub)
        @test b.hUbuf === hu
        @test Array(b.data[:, 1:nkeep]) ≈ b_prev4 * Usub atol = 1.0f-4

        # Allocation stability: warm host-U calls allocate a constant amount, well below
        # one (K × NK) Matrix{T} (the old per-call `Utmp`). Use a larger basis so the
        # bound is not dominated by small fixed wrapper/launch allocations.
        K, NK = 48, 32
        bA = allocate_basis(StridedBasisSpec(), CUDA.zeros(T, 256), 64)
        QA = Matrix(qr(randn(T, 256, K)).Q)
        for j in 1:K
            push!(bA, CuArray(QA[:, j]))
        end
        UA32 = Matrix(qr(randn(Float32, K, K)).Q)[:, 1:NK]
        UAsub = view(Matrix(qr(randn(T, K, K)).Q), :, 1:NK)
        f!(bb, UU) = (basistransform!(bb, UU); nothing)
        f!(bA, UA32); f!(bA, UAsub)
        huA = bA.hUbuf
        a2 = @allocated f!(bA, UA32)
        a3 = @allocated f!(bA, UA32)
        @test a2 == a3
        @test a3 < sizeof(T) * K * NK
        s1 = @allocated f!(bA, UAsub)
        s2 = @allocated f!(bA, UAsub)
        @test s1 == s2
        @test s2 < sizeof(T) * K * NK
        @test bA.hUbuf === huA
        # copy_basis / deepcopy reset the populated hUbuf; release_scratch! clears it.
        @test copy_basis(bA).hUbuf === nothing
        @test deepcopy(bA).hUbuf === nothing
        ext = Base.get_extension(KrylovKit, :KrylovKitCUDAExt)
        ext.release_scratch!(bA)
        @test bA.hUbuf === nothing && bA.dUbuf === nothing
        CUDA.synchronize()
    end
end

@testset "GPU eager release! / release_basis! return CUDA memory without GC" begin
    # Verify StridedBasis rmul!(Givens) does NOT allocate the full (n, maxdim) buf
    n_g, maxdim_g = 1024, 16
    b_g = allocate_basis(StridedBasisSpec(), CUDA.zeros(Float32, n_g), maxdim_g)
    for j in 1:4
        push!(b_g, CUDA.randn(Float32, n_g))
    end
    @test b_g.buf === nothing && b_g.wbuf === nothing
    rmul!(b_g, LinearAlgebra.Givens{Float32}(1, 3, 0.6f0, 0.8f0))
    @test b_g.wbuf !== nothing && length(b_g.wbuf) == n_g
    @test b_g.buf === nothing
    KrylovKit.release_basis!(b_g)
    @test b_g.wbuf === nothing && b_g.buf === nothing && b_g.k == 0 && isempty(b_g.colvecs)

    # Verify release!(::CuArray) skips derived column views (including column 1, offset == 0),
    # maxdim == 1 column-1 views, zero-length views (n == 0), and full-span vec/reshape views.
    M_parent = CUDA.zeros(Float32, 64, 4)
    col1 = view(M_parent, :, 1)
    col2 = view(M_parent, :, 2)
    @test col1.offset == 0 && sizeof(col1) < col1.maxsize
    KrylovKit.release!(col1) # must be a no-op
    KrylovKit.release!(col2) # must be a no-op
    @test Array(M_parent) == zeros(Float32, 64, 4)
    KrylovKit.release!(M_parent)

    M_one = CUDA.zeros(Float32, 64, 1)
    col_one = view(M_one, :, 1)
    @test col_one.offset == 0 && sizeof(col_one) == col_one.maxsize && col_one.data.rc.count[] == 2
    KrylovKit.release!(col_one) # must be a no-op (rc == 2)
    @test col_one.data.rc.count[] == 2 && M_one.data.rc.count[] == 2
    @test Array(M_one) == zeros(Float32, 64, 1)
    KrylovKit.release!(col_one)
    CUDA.unsafe_free!(col_one)
    KrylovKit.release!(M_one)

    M_zero = CUDA.zeros(Float32, 0, 4)
    col_zero = view(M_zero, :, 1)
    @test sizeof(M_zero) == 0 && sizeof(col_zero) == 0
    KrylovKit.release!(col_zero) # must be a no-op (sizeof == 0)
    KrylovKit.release!(M_zero) # must be a no-op (sizeof == 0)

    M_vec = CUDA.zeros(Float32, 32, 8)
    v_full = vec(M_vec)
    r_full = reshape(M_vec, 16, 16)
    @test v_full.offset == 0 && sizeof(v_full) == v_full.maxsize && v_full.data.rc.count[] == 3
    KrylovKit.release!(v_full) # must be a no-op (rc == 3)
    KrylovKit.release!(r_full) # must be a no-op (rc == 3)
    @test M_vec.data.rc.count[] == 3
    @test Array(M_vec) == zeros(Float32, 32, 8)
    CUDA.unsafe_free!(v_full)
    CUDA.unsafe_free!(r_full)
    KrylovKit.release!(M_vec)

    # N >= 2 CuArray prototype: proto must stay live after initialize/expand!, intermediate
    # wrapflat `col` views must not leak refcounts, and release_basis! must free VRAM w/o GC.
    CUDA.synchronize()
    GC.gc()
    n_big = 2_000_000 # ~8 MiB per Float32 vector, ~96 MiB for krylovdim=12 basis
    proto_2d = CUDA.randn(Float32, 1000, 2000) # 2M elements (~8 MiB)
    op_2d = x -> 2.0f0 .* x
    it_2d = ArnoldiIterator(op_2d, proto_2d; basis = StridedBasisSpec(), maxdim = 12)
    CUDA.synchronize()
    mem_before_2d = CUDA.used_memory()
    fact_2d = initialize(it_2d; verbosity = SILENT_LEVEL)
    expand!(it_2d, fact_2d; verbosity = SILENT_LEVEL)
    @test fact_2d.V.data.data.rc.count[] == 1 + fact_2d.V.maxdim # no leaked intermediate `col`!
    @test Array(vec(fact_2d.V.proto)[1:4]) isa Vector{Float32} # proto still live!
    CUDA.synchronize()
    mem_with_2d = CUDA.used_memory()
    @test mem_with_2d - mem_before_2d >= 90 * 1024 * 1024
    KrylovKit.release_basis!(fact_2d.V)
    KrylovKit.release_basis!(fact_2d.V) # idempotent double release
    CUDA.synchronize()
    mem_after_2d = CUDA.used_memory()
    @test mem_with_2d - mem_after_2d >= 90 * 1024 * 1024
    KrylovKit.release!(fact_2d.r)
    KrylovKit.release!(proto_2d)

    # Measure CUDA.used_memory() drop WITHOUT GC for plain CuVector-backed GMRES & eigsolve
    # with StridedBasisSpec() and large vectors so pool/allocator tracking is unmistakable.
    CUDA.synchronize()
    GC.gc()
    diag_d = CUDA.fill(2.0f0, n_big)
    op = x -> diag_d .* x
    b_rhs = CUDA.randn(Float32, n_big)
    x0 = CUDA.zeros(Float32, n_big)

    # Warmup once so JIT & allocator caches settle
    linsolve(op, b_rhs, x0, GMRES(; krylovdim = 4, maxiter = 1, tol = 1.0f-3, verbosity = SILENT_LEVEL, basis = StridedBasisSpec()))
    eigsolve(op, b_rhs, 1, :SR, Lanczos(; krylovdim = 4, maxiter = 1, tol = 1.0f-3, verbosity = SILENT_LEVEL, basis = StridedBasisSpec()))
    CUDA.synchronize()
    GC.gc()

    mem_before_gmres = CUDA.used_memory()
    sol_g, info_g = linsolve(op, b_rhs, x0, GMRES(; krylovdim = 12, maxiter = 2, tol = 1.0f-4, verbosity = SILENT_LEVEL, basis = StridedBasisSpec()))
    CUDA.synchronize()
    mem_after_gmres = CUDA.used_memory()
    # Basis (~96 MiB) + scratch must be released on return without calling GC.gc()!
    @test info_g.converged == 1
    @test mem_after_gmres - mem_before_gmres < 40 * 1024 * 1024 # << 96 MiB basis

    mem_before_eig = CUDA.used_memory()
    vals_e, vecs_e, info_e = eigsolve(op, b_rhs, 1, :SR, Lanczos(; krylovdim = 12, maxiter = 2, tol = 1.0f-4, verbosity = SILENT_LEVEL, basis = StridedBasisSpec()))
    CUDA.synchronize()
    mem_after_eig = CUDA.used_memory()
    @test info_e.converged >= 1
    @test mem_after_eig - mem_before_eig < 40 * 1024 * 1024 # << 96 MiB basis

    # Direct release! / release_basis! drops CUDA.used_memory() immediately without GC
    b_drop = allocate_basis(StridedBasisSpec(), CUDA.zeros(Float32, n_big), 12)
    CUDA.synchronize()
    mem_with_basis = CUDA.used_memory()
    KrylovKit.release_basis!(b_drop)
    CUDA.synchronize()
    mem_after_drop = CUDA.used_memory()
    @test mem_with_basis - mem_after_drop >= 90 * 1024 * 1024 # ~96 MiB returned immediately!

    v_drop = CUDA.zeros(Float32, n_big)
    CUDA.synchronize()
    mem_with_vec = CUDA.used_memory()
    KrylovKit.release!(v_drop)
    CUDA.synchronize()
    mem_after_vec = CUDA.used_memory()
    @test mem_with_vec - mem_after_vec >= 7 * 1024 * 1024 # ~8 MiB returned immediately!

    # Keep live inputs untouched and free test scratch cleanly
    @test length(b_rhs) == n_big && length(sol_g) == n_big && length(vecs_e[1]) == n_big
end
