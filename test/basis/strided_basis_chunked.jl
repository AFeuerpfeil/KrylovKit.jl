# Chunked StridedBasis unit & solver parity tests (E4).

using KrylovKit:
    Basis, StridedBasis, StridedBasisSpec, OrthonormalBasis, OrthonormalBasisSpec,
    allocate_basis, copy_basis, release_basis!, truncate!,
    project!!, unproject!!, rank1update!, basistransform!,
    setscaled!, pushscaled!, pushscaled!!,
    orthogonalize!!, reorthogonalize!!, block_reorthogonalize!,
    Block

function _chunked_materialize(b::StridedBasis{<:Any, S}) where {S}
    n = size(b.data, 1)
    k = length(b)
    M = Matrix{S}(undef, n, k)
    for j in 1:k
        M[:, j] = vec(b[j])
    end
    return M
end

@testset "StridedBasisSpec chunk_cols contract & type stability" begin
    @test StridedBasisSpec() === StridedBasisSpec(0)
    @test StridedBasisSpec(; chunk_cols = 0) === StridedBasisSpec()
    @test StridedBasisSpec(; chunk_cols = 3).chunk_cols == 3
    @test StridedBasisSpec(4) === StridedBasisSpec(; chunk_cols = 4)
    @test isbits(StridedBasisSpec(; chunk_cols = 2))
    @test @inferred(StridedBasisSpec(; chunk_cols = 2)) === StridedBasisSpec(2)
    @test_throws ArgumentError StridedBasisSpec(-1)
    @test_throws ArgumentError StridedBasisSpec(; chunk_cols = -5)

    for T in (Float32, Float64, ComplexF64)
        v = zeros(T, 16)
        bc = allocate_basis(StridedBasisSpec(), v, 10)
        bk = allocate_basis(StridedBasisSpec(; chunk_cols = 3), v, 10)
        @test typeof(bk) === typeof(bc)
        @test bk.chunk_cols == 3
        @test bc.chunk_cols == 0
    end
end

@testset "StridedBasis chunked lazy allocation, reuse & zero-alloc warm path" begin
    for T in (Float64, ComplexF64)
        n = 32
        maxdim = 10
        c = 3
        b = allocate_basis(StridedBasisSpec(; chunk_cols = c), zeros(T, n), maxdim)
        @test length(b) == 0
        @test size(b.data) == (n, 0)
        @test isempty(b.chunks)
        @test isempty(b.colvecs)

        cols = [randn(T, n) for _ in 1:maxdim]
        push!(b, cols[1])
        @test length(b.chunks) == 1 && size(b.chunks[1]) == (n, 3)
        @test length(b.colvecs) == 3
        push!(b, cols[2])
        push!(b, cols[3])
        @test length(b.chunks) == 1
        push!(b, cols[4])
        @test length(b.chunks) == 2 && size(b.chunks[2]) == (n, 3)
        for j in 5:maxdim
            push!(b, cols[j])
        end
        @test length(b.chunks) == 4
        @test map(ch -> size(ch, 2), b.chunks) == [3, 3, 3, 1]
        @test length(b.colvecs) == maxdim
        @test_throws ArgumentError push!(b, cols[1])

        orig_chunks = copy(b.chunks)
        orig_colvecs = copy(b.colvecs)

        # Logical shrink retains chunks and colvecs
        truncate!(b, 4)
        @test length(b) == 4 && length(b.chunks) == 4
        resize!(b, 2)
        @test length(b) == 2 && length(b.chunks) == 4
        empty!(b)
        @test length(b) == 0 && length(b.chunks) == 4

        # Re-pushing reuses exact same chunk matrices
        for j in 1:8
            push!(b, cols[j])
        end
        @test all(i -> b.chunks[i] === orig_chunks[i], 1:4)
        @test all(i -> b.colvecs[i] === orig_colvecs[i], 1:maxdim)

        # Zero-alloc warm path on CPU
        v = randn(T, n)
        y = zeros(T, 8)
        x = randn(T, 8)
        G = LinearAlgebra.Givens{T}(2, 7, real(T)(0.6), T <: Complex ? T(0.48 + 0.64im) : T(0.8))

        truncate!(b, 8); push!(b, v); truncate!(b, 8)
        b[5] = v
        setscaled!(b, 5, v, T(0.5))
        truncate!(b, 8); pushscaled!(b, v, T(0.5)); truncate!(b, 8)
        truncate!(b, 8); pushscaled!!(b, v, T(0.5)); truncate!(b, 8)
        project!!(y, b, v)
        unproject!!(v, b, x)
        rank1update!(b, v, x, T(0.5), T(0.9))
        rmul!(b, G)
        KrylovKit._dropfirst!(b); push!(b, v)

        @test (@allocated (truncate!(b, 8); push!(b, v))) == 0
        @test (@allocated (b[5] = v)) == 0
        @test (@allocated setscaled!(b, 5, v, T(0.5))) == 0
        truncate!(b, 8)
        @test (@allocated pushscaled!(b, v, T(0.5))) == 0
        truncate!(b, 8)
        @test (@allocated pushscaled!!(b, v, T(0.5))) == 0
        truncate!(b, 8)
        @test (@allocated project!!(y, b, v)) == 0
        @test (@allocated unproject!!(v, b, x)) == 0
        @test (@allocated rank1update!(b, v, x, T(0.5), T(0.9))) == 0
        @test (@allocated rmul!(b, G)) == 0
        @test (@allocated KrylovKit._dropfirst!(b)) == 0
        push!(b, v)

        # copy_basis & deepcopy copy only active chunks and reset lazy scratch
        U = Matrix(qr(randn(T, 8, 5)).Q)
        basistransform!(b, U)
        @test b.buf !== nothing && size(b.buf) == (n, c)
        @test b.cscratch !== nothing
        cs0 = b.cscratch
        basistransform!(b, U)
        @test b.cscratch === cs0 # reused across calls
        truncate!(b, 4)
        bc = copy_basis(b)
        @test length(bc) == 4 && length(bc.chunks) == 2 && bc.buf === nothing && bc.cscratch === nothing
        @test all(i -> bc.chunks[i] !== b.chunks[i], 1:2)
        @test _chunked_materialize(bc) == _chunked_materialize(b)
        bd = deepcopy(b)
        @test length(bd) == 4 && length(bd.chunks) == 2 && bd.buf === nothing && bd.cscratch === nothing
        @test _chunked_materialize(bd) == _chunked_materialize(b)

        # pop!, popfirst!, _dropfirst! across chunk boundaries
        p_last = pop!(bc)
        @test p_last == b[4] && length(bc) == 3
        p_first = popfirst!(bc)
        @test p_first == b[1] && length(bc) == 2
        @test bc[1] == b[2] && bc[2] == b[3]
        KrylovKit._dropfirst!(bc)
        @test length(bc) == 1 && bc[1] == b[3]

        # release_basis! clears chunks & colvecs and is idempotent
        release_basis!(b)
        @test isempty(b.chunks) && isempty(b.colvecs) && length(b) == 0 && b.buf === nothing && b.cscratch === nothing
        release_basis!(b)
        @test isempty(b.chunks) && length(b) == 0
    end

    # maxdim == 0 edge case
    b0 = allocate_basis(StridedBasisSpec(; chunk_cols = 2), zeros(Float64, 8), 0)
    @test length(b0) == 0 && isempty(b0.chunks)
    release_basis!(b0)
end

@testset "StridedBasis chunked kernels & basistransform!" begin
    rng = MersenneTwister(42)
    for T in (Float32, Float64, ComplexF64)
        tol = T === Float32 ? 1.0f-4 : 1.0e-12
        n = 48
        k = 9
        for c in (1, 2, 3, 4, 12)
            Q = randn(rng, T, n, k)
            b = allocate_basis(StridedBasisSpec(; chunk_cols = c), zeros(T, n), 12)
            for j in 1:k
                push!(b, Q[:, j])
            end
            x = randn(rng, T, n)
            coeff = randn(rng, T, k)

            # project!! & unproject!! full range and subranges (unit & non-unit)
            for r in (Base.OneTo(k), 2:7, 3:4, 5:5, 1:2:k)
                nr = length(r)
                y_init = fill(T(NaN), nr)
                project!!(y_init, b, x, T(0.7), false, r)
                @test y_init ≈ T(0.7) * (Q[:, r]' * x) rtol = tol atol = tol

                y_acc = randn(rng, T, nr)
                y_ref = T(0.3) * y_acc + T(1.2) * (Q[:, r]' * x)
                project!!(y_acc, b, x, T(1.2), T(0.3), r)
                @test y_acc ≈ y_ref rtol = tol atol = tol

                u_nan = fill(T(NaN), n)
                unproject!!(u_nan, b, coeff[1:nr], T(0.8), false, r)
                @test u_nan ≈ T(0.8) * (Q[:, r] * coeff[1:nr]) rtol = tol atol = tol

                u_acc = randn(rng, T, n)
                u_ref = T(-0.4) * u_acc + T(0.9) * (Q[:, r] * coeff[1:nr])
                unproject!!(u_acc, b, coeff[1:nr], T(0.9), T(-0.4), r)
                @test u_acc ≈ u_ref rtol = tol atol = tol
            end

            # Real basis × complex coeffs unproject!!
            if T <: Real
                yc = randn(rng, Complex{T}, n)
                cc = randn(rng, Complex{T}, k)
                yc_ref = Complex{T}(0.2, -0.3) * yc + Complex{T}(0.5, 0.7) * (Q * cc)
                unproject!!(yc, b, cc, Complex{T}(0.5, 0.7), Complex{T}(0.2, -0.3))
                @test yc ≈ yc_ref rtol = tol atol = tol
            end

            # rank1update! with β = 0 (NaN hard-zero) and β != 0
            b_r = allocate_basis(StridedBasisSpec(; chunk_cols = c), zeros(T, n), k)
            for j in 1:k
                push!(b_r, fill(T(NaN), n))
            end
            rank1update!(b_r, x, coeff, T(0.6), false)
            @test _chunked_materialize(b_r) ≈ T(0.6) * (x * coeff') rtol = tol atol = tol
            rank1update!(b_r, x, coeff[1:6], T(-0.2), T(0.5), 2:7)
            ref_r = T(0.6) * (x * coeff')
            ref_r[:, 2:7] .= T(0.5) * ref_r[:, 2:7] .+ T(-0.2) * (x * coeff[1:6]')
            @test _chunked_materialize(b_r) ≈ ref_r rtol = tol atol = tol

            # basistransform!: square, rectangular, non-unitary, real U on complex basis
            for n_out in (k, 5, 1)
                U = randn(rng, T, k, n_out)
                bt = copy_basis(b)
                basistransform!(bt, U)
                @test length(bt) == k
                @test size(bt.buf, 2) == min(c, 12)
                @test _chunked_materialize(bt)[:, 1:n_out] ≈ Q * U rtol = tol atol = tol
            end
            if T <: Complex
                Ur = randn(rng, real(T), k, 4)
                bt = copy_basis(b)
                basistransform!(bt, Ur)
                @test _chunked_materialize(bt)[:, 1:4] ≈ Q * Ur rtol = tol atol = tol
            end

            # Givens rotation (same chunk & cross-chunk)
            bg = copy_basis(b)
            G = LinearAlgebra.Givens{T}(1, k, real(T)(0.6), T <: Complex ? T(0.48 + 0.64im) : T(0.8))
            rmul!(bg, G)
            @test bg[1] ≈ G.c * Q[:, 1] - conj(G.s) * Q[:, k] rtol = tol atol = tol
            @test bg[k] ≈ G.s * Q[:, 1] + G.c * Q[:, k] rtol = tol atol = tol

            # block_reorthogonalize!
            Qorth = Matrix(qr(randn(rng, T, n, k)).Q)
            bo = allocate_basis(StridedBasisSpec(; chunk_cols = c), zeros(T, n), k)
            for j in 1:k
                push!(bo, Qorth[:, j])
            end
            Rblk = Block([randn(rng, T, n) for _ in 1:3])
            Rref = hcat([copy(v) for v in Rblk]...)
            Rref .-= Qorth * (Qorth' * Rref)
            block_reorthogonalize!(Rblk, bo)
            @test hcat([v for v in Rblk]...) ≈ Rref rtol = tol atol = tol
        end
    end
end

@testset "StridedBasis chunked vs contiguous solver parity (restarts)" begin
    rng = MersenneTwister(123)
    m = 60
    for T in (Float32, Float64, ComplexF64)
        rtol = T === Float32 ? 1.0f-4 : 1.0e-12
        stol = T === Float32 ? 1.0f-6 : 1.0e-13
        B = randn(rng, T, m, m) / sqrt(T(m))
        A_sym = (B + B') / 2 + T(5.0) * I
        A_ns = B + T(4.0) * I
        v0 = randn(rng, T, m)
        w0 = randn(rng, T, m)
        rhs = randn(rng, T, m)

        spec0 = StridedBasisSpec()
        d_l0, _, info_l0 = eigsolve(A_sym, v0, 3, :SR, Lanczos(; krylovdim = 10, maxiter = 60, tol = stol, verbosity = SILENT_LEVEL, basis = spec0))
        d_a0, _, info_a0 = eigsolve(A_ns, v0, 3, :LR, Arnoldi(; krylovdim = 12, maxiter = 60, tol = stol, verbosity = SILENT_LEVEL, basis = spec0))
        x_g0, info_g0 = linsolve(A_ns, rhs, zero(rhs), GMRES(; krylovdim = 8, maxiter = 60, tol = stol, verbosity = SILENT_LEVEL, basis = spec0))
        @test info_l0.converged >= 3 && info_a0.converged >= 3 && info_g0.converged == 1

        for c in (1, 2, 3)
            sc = StridedBasisSpec(; chunk_cols = c)
            d_lc, _, info_lc = eigsolve(A_sym, v0, 3, :SR, Lanczos(; krylovdim = 10, maxiter = 60, tol = stol, verbosity = SILENT_LEVEL, basis = sc))
            @test info_lc.converged >= 3
            @test isapprox(d_lc[1:3], d_l0[1:3]; rtol, atol = rtol)

            d_ac, _, info_ac = eigsolve(A_ns, v0, 3, :LR, Arnoldi(; krylovdim = 12, maxiter = 60, tol = stol, verbosity = SILENT_LEVEL, basis = sc))
            @test info_ac.converged >= 3
            @test isapprox(d_ac[1:3], d_a0[1:3]; rtol, atol = rtol)

            x_gc, info_gc = linsolve(A_ns, rhs, zero(rhs), GMRES(; krylovdim = 8, maxiter = 60, tol = stol, verbosity = SILENT_LEVEL, basis = sc))
            @test info_gc.converged == 1
            @test isapprox(x_gc, x_g0; rtol, atol = rtol)
        end
    end
end
