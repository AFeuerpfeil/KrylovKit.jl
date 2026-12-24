# Portable bit-identity verification for the default basis path.
#
# Verifies that omitting `basis` (using `KrylovDefaults.basis`) produces
# bit-identical outputs (`===` for scalars and elements) to passing
# `basis = OrthonormalBasisSpec()` explicitly across all solvers and iterators
# when running single-threaded (`KrylovKit.get_num_threads() == 1`).
#
# Note: Hardcoded cross-commit raw IEEE-754 snapshots are intentionally omitted
# from CI because LAPACK/BLAS rounding can vary by 1 ULP across Julia versions,
# BLAS backends, and CPU architectures.

# Deterministic integer/rational fixtures (independent of RNG streams)
function _bi_sym_mat(m::Int)
    return [
        i == j ? Float64(2 * m + i) : Float64(1) / Float64((i - j)^2 + 2)
            for i in 1:m, j in 1:m
    ]
end
function _bi_herm_mat(m::Int)
    return [
        i == j ? ComplexF64(2 * m + i, 0) :
            ComplexF64(
                Float64(1) / Float64((i - j)^2 + 2),
                Float64(sign(i - j)) / Float64((i - j)^2 + 3),
            )
            for i in 1:m, j in 1:m
    ]
end
function _bi_spd_mat(m::Int)
    return [
        i == j ? Float64(m + 2 + (i % 3)) : Float64(1) / Float64((i - j)^2 + 4)
            for i in 1:m, j in 1:m
    ]
end
function _bi_nonsym_real(m::Int)
    return [
        i == j ? Float64(i) :
            Float64(((i * 7 + j * 13) % 19) - 9) / Float64(10 * (abs(i - j) + 1))
            for i in 1:m, j in 1:m
    ]
end
function _bi_nonsym_cplx(m::Int)
    return [
        i == j ? ComplexF64(i, ((i * 5) % 7) - 3) / 2.0 :
            ComplexF64(
                Float64(((i * 7 + j * 13) % 19) - 9),
                Float64(((i * 3 + j * 11) % 17) - 8),
            ) / Float64(10 * (abs(i - j) + 1))
            for i in 1:m, j in 1:m
    ]
end
function _bi_rect_real(m::Int, k::Int)
    return [
        Float64(((i * 7 + j * 13) % 23) - 11) / Float64(10 + i + j) +
            (i == j ? 2.0 : 0.0)
            for i in 1:m, j in 1:k
    ]
end
_bi_vec_real(m::Int, offset::Int = 0) =
    [Float64(((i * 11 + 3 + offset * 7) % 17) - 8) / 5.0 for i in 1:m]
_bi_vec_cplx(m::Int, offset::Int = 0) = [
    ComplexF64(
        Float64(((i * 11 + 3 + offset * 7) % 17) - 8),
        Float64(((i * 7 + 5 + offset * 5) % 13) - 6),
    ) / 5.0
        for i in 1:m
]
_bi_block_real(m::Int, bs::Int) = Block([
    [Float64(((i * (j + 5) * 7 + j * 11) % 23) - 11) / 5.0 for i in 1:m]
        for j in 1:bs
])
function _bi_realmap(m::Int)
    A = _bi_nonsym_cplx(m)
    B = [
        ComplexF64(
            Float64(((i * 5 + j * 9) % 13) - 6),
            Float64(((i * 11 + j * 3) % 11) - 5),
        ) / Float64(20 * (abs(i - j) + 1))
            for i in 1:m, j in 1:m
    ]
    f(x, ::Val{C}) where {C} = C ? adjoint(A) * x + transpose(B) * conj(x) : A * x + B * conj(x)
    f(x) = f(x, Val(false))
    return f
end

_bits_same(::Nothing, ::Nothing) = true
_bits_same(a::Number, b::Number) = a === b
_bits_same(a::AbstractArray, b::AbstractArray) =
    size(a) == size(b) && all(_bits_same(ai, bi) for (ai, bi) in zip(a, b))
_bits_same(a::Tuple, b::Tuple) =
    length(a) == length(b) && all(_bits_same(ai, bi) for (ai, bi) in zip(a, b))
function _bits_same(a::KrylovKit.ConvergenceInfo, b::KrylovKit.ConvergenceInfo)
    return _bits_same(a.converged, b.converged) &&
        _bits_same(a.residual, b.residual) &&
        _bits_same(a.normres, b.normres) &&
        _bits_same(a.numiter, b.numiter) &&
        _bits_same(a.numops, b.numops)
end

@testset "Bit-identity: default vs explicit OrthonormalBasisSpec (1 thread)" begin
    prev_nt = KrylovKit.get_num_threads()
    KrylovKit.disable_threads()
    try
        @test KrylovKit.get_num_threads() == 1
        spec = OrthonormalBasisSpec()
        m, mr, kr = 20, 24, 16
        A_sym = _bi_sym_mat(m)
        A_herm = _bi_herm_mat(m)
        B_spd = _bi_spd_mat(m)
        A_nsr = _bi_nonsym_real(m)
        A_nsc = _bi_nonsym_cplx(m)
        A_rect = _bi_rect_real(mr, kr)
        x0 = _bi_vec_real(m, 0)
        x1 = _bi_vec_real(m, 1)
        x0_rect = _bi_vec_real(mr, 0)
        z0 = _bi_vec_cplx(m, 0)
        z1 = _bi_vec_cplx(m, 1)
        bx0 = _bi_block_real(m, 3)
        f_rm = _bi_realmap(m)

        # eigsolve (Lanczos, BlockLanczos, Arnoldi)
        @test _bits_same(
            eigsolve(A_sym, x0, 3, :SR, Lanczos(; krylovdim = 10, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL)),
            eigsolve(A_sym, x0, 3, :SR, Lanczos(; krylovdim = 10, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL, basis = spec)),
        )
        @test _bits_same(
            eigsolve(A_herm, z0, 3, :SR, Lanczos(; krylovdim = 10, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL)),
            eigsolve(A_herm, z0, 3, :SR, Lanczos(; krylovdim = 10, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL, basis = spec)),
        )
        @test _bits_same(
            eigsolve(A_sym, bx0, 3, :SR, BlockLanczos(; krylovdim = 15, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL)),
            eigsolve(A_sym, bx0, 3, :SR, BlockLanczos(; krylovdim = 15, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL, basis = spec)),
        )
        @test _bits_same(
            eigsolve(A_nsr, x0, 3, :LR, Arnoldi(; krylovdim = 10, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL)),
            eigsolve(A_nsr, x0, 3, :LR, Arnoldi(; krylovdim = 10, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL, basis = spec)),
        )
        @test _bits_same(
            eigsolve(A_nsc, z0, 3, :LM, Arnoldi(; krylovdim = 10, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL)),
            eigsolve(A_nsc, z0, 3, :LM, Arnoldi(; krylovdim = 10, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL, basis = spec)),
        )

        # schursolve
        for (A, v, which) in ((A_nsr, x0, :LR), (A_nsc, z0, :LM))
            r1 = schursolve(A, v, 3, which, Arnoldi(; krylovdim = 10, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL))
            r2 = schursolve(A, v, 3, which, Arnoldi(; krylovdim = 10, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL, basis = spec))
            @test _bits_same((Matrix(r1[1]), r1[2], r1[3], r1[4]), (Matrix(r2[1]), r2[2], r2[3], r2[4]))
        end

        # realeigsolve, bieigsolve, geneigsolve, svdsolve
        @test _bits_same(
            realeigsolve(f_rm, z0, 3, :LR, Arnoldi(; krylovdim = 12, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL)),
            realeigsolve(f_rm, z0, 3, :LR, Arnoldi(; krylovdim = 12, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL, basis = spec)),
        )
        @test _bits_same(
            bieigsolve(A_nsr, x0, x1, 3, :LR, BiArnoldi(; krylovdim = 10, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL)),
            bieigsolve(A_nsr, x0, x1, 3, :LR, BiArnoldi(; krylovdim = 10, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL, basis = spec)),
        )
        @test _bits_same(
            bieigsolve(A_nsc, z0, z1, 3, :LM, BiArnoldi(; krylovdim = 10, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL)),
            bieigsolve(A_nsc, z0, z1, 3, :LM, BiArnoldi(; krylovdim = 10, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL, basis = spec)),
        )
        @test _bits_same(
            geneigsolve((A_sym, B_spd), x0, 3, :SR, GolubYe(; krylovdim = 10, maxiter = 30, tol = 1.0e-10, verbosity = SILENT_LEVEL)),
            geneigsolve((A_sym, B_spd), x0, 3, :SR, GolubYe(; krylovdim = 10, maxiter = 30, tol = 1.0e-10, verbosity = SILENT_LEVEL, basis = spec)),
        )
        @test _bits_same(
            svdsolve(A_rect, x0_rect, 3, :LR, GKL(; krylovdim = 10, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL)),
            svdsolve(A_rect, x0_rect, 3, :LR, GKL(; krylovdim = 10, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL, basis = spec)),
        )

        # linsolve (GMRES, GMRES-DR), reallinsolve, lssolve, reallssolve
        @test _bits_same(
            linsolve(A_nsr, x0, zero(x0), GMRES(; krylovdim = 8, maxiter = 10, tol = 1.0e-12, verbosity = SILENT_LEVEL)),
            linsolve(A_nsr, x0, zero(x0), GMRES(; krylovdim = 8, maxiter = 10, tol = 1.0e-12, verbosity = SILENT_LEVEL, basis = spec)),
        )
        @test _bits_same(
            linsolve(A_nsr, x0, zero(x0), GMRES(; krylovdim = 8, deflationdim = 3, maxiter = 10, tol = 1.0e-12, verbosity = SILENT_LEVEL)),
            linsolve(A_nsr, x0, zero(x0), GMRES(; krylovdim = 8, deflationdim = 3, maxiter = 10, tol = 1.0e-12, verbosity = SILENT_LEVEL, basis = spec)),
        )
        @test _bits_same(
            linsolve(A_nsc, z0, zero(z0), GMRES(; krylovdim = 8, maxiter = 10, tol = 1.0e-12, verbosity = SILENT_LEVEL)),
            linsolve(A_nsc, z0, zero(z0), GMRES(; krylovdim = 8, maxiter = 10, tol = 1.0e-12, verbosity = SILENT_LEVEL, basis = spec)),
        )
        @test _bits_same(
            reallinsolve(f_rm, z0, zero(z0), GMRES(; krylovdim = 12, maxiter = 10, tol = 1.0e-12, verbosity = SILENT_LEVEL), 10.0, 1.0),
            reallinsolve(f_rm, z0, zero(z0), GMRES(; krylovdim = 12, maxiter = 10, tol = 1.0e-12, verbosity = SILENT_LEVEL, basis = spec), 10.0, 1.0),
        )
        @test _bits_same(
            lssolve(A_rect, x0_rect, LSMR(; krylovdim = 10, maxiter = 30, tol = 1.0e-12, verbosity = SILENT_LEVEL)),
            lssolve(A_rect, x0_rect, LSMR(; krylovdim = 10, maxiter = 30, tol = 1.0e-12, verbosity = SILENT_LEVEL, basis = spec)),
        )
        @test _bits_same(
            reallssolve(f_rm, z0, LSMR(; krylovdim = 10, maxiter = 30, tol = 1.0e-12, verbosity = SILENT_LEVEL), 1.0),
            reallssolve(f_rm, z0, LSMR(; krylovdim = 10, maxiter = 30, tol = 1.0e-12, verbosity = SILENT_LEVEL, basis = spec), 1.0),
        )

        # exponentiate & expintegrator
        @test _bits_same(
            exponentiate(A_sym, -0.05, x0, Lanczos(; krylovdim = 12, maxiter = 10, tol = 1.0e-12, verbosity = SILENT_LEVEL)),
            exponentiate(A_sym, -0.05, x0, Lanczos(; krylovdim = 12, maxiter = 10, tol = 1.0e-12, verbosity = SILENT_LEVEL, basis = spec)),
        )
        @test _bits_same(
            exponentiate(A_nsr, 0.05, x0, Arnoldi(; krylovdim = 12, maxiter = 10, tol = 1.0e-12, verbosity = SILENT_LEVEL)),
            exponentiate(A_nsr, 0.05, x0, Arnoldi(; krylovdim = 12, maxiter = 10, tol = 1.0e-12, verbosity = SILENT_LEVEL, basis = spec)),
        )
        @test _bits_same(
            expintegrator(A_sym, -0.05, (x0, x1), Lanczos(; krylovdim = 12, maxiter = 10, tol = 1.0e-12, verbosity = SILENT_LEVEL)),
            expintegrator(A_sym, -0.05, (x0, x1), Lanczos(; krylovdim = 12, maxiter = 10, tol = 1.0e-12, verbosity = SILENT_LEVEL, basis = spec)),
        )
        @test _bits_same(
            expintegrator(A_nsr, 0.05, (x0, x1), Arnoldi(; krylovdim = 12, maxiter = 10, tol = 1.0e-12, verbosity = SILENT_LEVEL)),
            expintegrator(A_nsr, 0.05, (x0, x1), Arnoldi(; krylovdim = 12, maxiter = 10, tol = 1.0e-12, verbosity = SILENT_LEVEL, basis = spec)),
        )

        # Iterators
        function run_iter(it, nexp, nshr)
            fact = initialize(it; verbosity = SILENT_LEVEL)
            for _ in 1:nexp
                expand!(it, fact; verbosity = SILENT_LEVEL)
            end
            nshr !== nothing && shrink!(fact, nshr; verbosity = SILENT_LEVEL)
            return fact
        end

        fl1 = run_iter(LanczosIterator(A_sym, x0), 7, 5)
        fl2 = run_iter(LanczosIterator(A_sym, x0; basis = spec), 7, 5)
        @test _bits_same(collect(basis(fl1)), collect(basis(fl2)))
        @test _bits_same(Matrix(rayleighquotient(fl1)), Matrix(rayleighquotient(fl2)))
        @test _bits_same(residual(fl1), residual(fl2))
        @test _bits_same(normres(fl1), normres(fl2))

        fb1 = run_iter(BlockLanczosIterator(A_sym, bx0, 15, KrylovDefaults.orth, 1.0e-12), 2, nothing)
        fb2 = run_iter(BlockLanczosIterator(A_sym, bx0, 15, KrylovDefaults.orth, 1.0e-12; basis = spec), 2, nothing)
        @test _bits_same(collect(basis(fb1)), collect(basis(fb2)))
        @test _bits_same(Matrix(fb1.H[1:fb1.k, 1:fb1.k]), Matrix(fb2.H[1:fb2.k, 1:fb2.k]))
        @test _bits_same(normres(fb1), normres(fb2))

        fa1 = run_iter(ArnoldiIterator(A_nsr, x0), 7, 5)
        fa2 = run_iter(ArnoldiIterator(A_nsr, x0; basis = spec), 7, 5)
        @test _bits_same(collect(basis(fa1)), collect(basis(fa2)))
        @test _bits_same(Matrix(rayleighquotient(fa1)), Matrix(rayleighquotient(fa2)))
        @test _bits_same(residual(fa1), residual(fa2))
        @test _bits_same(normres(fa1), normres(fa2))

        fg1 = run_iter(GKLIterator(A_rect, x0_rect), 7, 5)
        fg2 = run_iter(GKLIterator(A_rect, x0_rect; basis = spec), 7, 5)
        @test _bits_same(collect(basis(fg1, Val(:U))), collect(basis(fg2, Val(:U))))
        @test _bits_same(collect(basis(fg1, Val(:V))), collect(basis(fg2, Val(:V))))
        @test _bits_same(Matrix(rayleighquotient(fg1)), Matrix(rayleighquotient(fg2)))
        @test _bits_same(residual(fg1), residual(fg2))
        @test _bits_same(normres(fg1), normres(fg2))

        fba1 = run_iter(BiArnoldiIterator(A_nsr, x0, x1), 7, 5)
        fba2 = run_iter(BiArnoldiIterator(A_nsr, x0, x1; basis = spec), 7, 5)
        @test _bits_same(collect(basis(fba1)[1]), collect(basis(fba2)[1]))
        @test _bits_same(collect(basis(fba1)[2]), collect(basis(fba2)[2]))
        @test _bits_same(Matrix(rayleighquotient(fba1)[1]), Matrix(rayleighquotient(fba2)[1]))
        @test _bits_same(Matrix(rayleighquotient(fba1)[2]), Matrix(rayleighquotient(fba2)[2]))
        @test _bits_same(normres(fba1), normres(fba2))
    finally
        KrylovKit.set_num_threads(prev_nt)
    end
end
