# Bit-identity verification against commit fdc8803 snapshots (§1.3, §8, R-INT11).
#
# Guarded by `KrylovKit.get_num_threads() == 1` (temporarily disables threading
# inside try/finally when running in a multi-threaded Julia session).
# Uses exact UInt64 bit comparison (`reinterpret(UInt64, a) === reinterpret(UInt64, b)`).

const _SNAP_FILE = joinpath(@__DIR__, "..", "..", "benchmark", "snapshots", "snapshots_fdc8803.jl")

# Deterministic fixtures (MUST stay identical to benchmark/snapshots/gen_snapshots.jl)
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

_bits_eq(a::Float64, b::UInt64) = reinterpret(UInt64, a) === b
_bits_eq(a::ComplexF64, b::Tuple{UInt64, UInt64}) =
    reinterpret(UInt64, real(a)) === b[1] && reinterpret(UInt64, imag(a)) === b[2]
_bits_eq(a::Int, b::Int) = a === b
_bits_eq(a::AbstractVector, b::AbstractVector) =
    length(a) == length(b) && all(_bits_eq(ai, bi) for (ai, bi) in zip(a, b))
_bits_eq(a::AbstractMatrix, b::AbstractMatrix) =
    size(a) == size(b) && all(_bits_eq(ai, bi) for (ai, bi) in zip(a, b))

isfile(_SNAP_FILE) || error("Missing required snapshot file: $_SNAP_FILE")

let snap_mod = Module(:SnapshotsFDC8803)
    Base.include(snap_mod, _SNAP_FILE)
    snaps = snap_mod.SNAPSHOTS_FDC8803
    snap_ver = snap_mod.SNAPSHOT_VERSION
    snap_blas = snap_mod.SNAPSHOT_BLAS_CONFIG

    @testset "Bit-identity vs fdc8803 (OrthonormalBasisSpec, 1 thread)" begin
        prev_nt = KrylovKit.get_num_threads()
        KrylovKit.disable_threads()
        try
            @test KrylovKit.get_num_threads() == 1
            if VERSION != snap_ver || string(BLAS.get_config()) != snap_blas
                @info "Snapshot environment differs (snapshot: Julia $snap_ver / $snap_blas; current: Julia $VERSION / $(BLAS.get_config()))"
            end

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

            function check_eig(key, vals, vecs, info)
                s = snaps[key]
                @test _bits_eq(vals, s["vals"])
                @test _bits_eq(vecs, s["vecs"])
                @test _bits_eq(info.normres, s["normres"])
                @test _bits_eq(info.numiter, s["numiter"])
                @test _bits_eq(info.numops, s["numops"])
                @test _bits_eq(info.converged, s["converged"])
            end
            function check_lin(key, sol, info)
                s = snaps[key]
                @test _bits_eq(sol, s["sol"])
                @test _bits_eq(info.residual, s["residual"])
                @test _bits_eq(info.normres, s["normres"])
                @test _bits_eq(info.numiter, s["numiter"])
                @test _bits_eq(info.numops, s["numops"])
                @test _bits_eq(info.converged, s["converged"])
            end
            function check_exp(key, sol, info)
                s = snaps[key]
                @test _bits_eq(sol, s["sol"])
                @test _bits_eq(info.normres, s["normres"])
                @test _bits_eq(info.numiter, s["numiter"])
                @test _bits_eq(info.numops, s["numops"])
                @test _bits_eq(info.converged, s["converged"])
            end

            # 1. eigsolve - Lanczos
            check_eig("eigsolve_lanczos_real", eigsolve(A_sym, x0, 3, :SR, Lanczos(; krylovdim = 10, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL))...)
            check_eig("eigsolve_lanczos_cplx", eigsolve(A_herm, z0, 3, :SR, Lanczos(; krylovdim = 10, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL))...)

            # 2. eigsolve - BlockLanczos
            check_eig("eigsolve_blocklanczos_real", eigsolve(A_sym, bx0, 3, :SR, BlockLanczos(; krylovdim = 15, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL))...)

            # 3. eigsolve - Arnoldi
            check_eig("eigsolve_arnoldi_real", eigsolve(A_nsr, x0, 3, :LR, Arnoldi(; krylovdim = 10, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL))...)
            check_eig("eigsolve_arnoldi_cplx", eigsolve(A_nsc, z0, 3, :LM, Arnoldi(; krylovdim = 10, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL))...)

            # 4. schursolve
            for (key, A, v, which) in (("schursolve_real", A_nsr, x0, :LR), ("schursolve_cplx", A_nsc, z0, :LM))
                Tm, sv, vl, inf = schursolve(A, v, 3, which, Arnoldi(; krylovdim = 10, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL))
                s = snaps[key]
                @test _bits_eq(Matrix(Tm), s["T"])
                @test _bits_eq(sv, s["vecs"])
                @test _bits_eq(vl, s["vals"])
                @test _bits_eq(inf.normres, s["normres"])
                @test _bits_eq(inf.numiter, s["numiter"])
                @test _bits_eq(inf.numops, s["numops"])
                @test _bits_eq(inf.converged, s["converged"])
            end

            # 5. realeigsolve
            check_eig("realeigsolve_cplx", realeigsolve(f_rm, z0, 3, :LR, Arnoldi(; krylovdim = 12, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL))...)

            # 6. bieigsolve
            for (key, A, v, w, which) in (("bieigsolve_real", A_nsr, x0, x1, :LR), ("bieigsolve_cplx", A_nsc, z0, z1, :LM))
                vl, (bvs, bws), (iv, iw) = bieigsolve(A, v, w, 3, which, BiArnoldi(; krylovdim = 10, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL))
                s = snaps[key]
                @test _bits_eq(vl, s["vals"])
                @test _bits_eq(bvs, s["rvecs"])
                @test _bits_eq(bws, s["lvecs"])
                @test _bits_eq(iv.normres, s["normresV"])
                @test _bits_eq(iw.normres, s["normresW"])
                @test _bits_eq(iv.numiter, s["numiter"])
                @test _bits_eq(iv.numops, s["numops"])
                @test _bits_eq(iv.converged, s["converged"])
            end

            # 7. geneigsolve
            check_eig("geneigsolve_real", geneigsolve((A_sym, B_spd), x0, 3, :SR, GolubYe(; krylovdim = 10, maxiter = 30, tol = 1.0e-10, verbosity = SILENT_LEVEL))...)

            # 8. svdsolve
            S, lv, rv, inf = svdsolve(A_rect, x0_rect, 3, :LR, GKL(; krylovdim = 10, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL))
            s = snaps["svdsolve_real"]
            @test _bits_eq(S, s["vals"])
            @test _bits_eq(lv, s["lvecs"])
            @test _bits_eq(rv, s["rvecs"])
            @test _bits_eq(inf.normres, s["normres"])
            @test _bits_eq(inf.numiter, s["numiter"])
            @test _bits_eq(inf.numops, s["numops"])
            @test _bits_eq(inf.converged, s["converged"])

            # 9. linsolve (GMRES & GMRES-DR)
            check_lin("linsolve_gmres_real", linsolve(A_nsr, x0, zero(x0), GMRES(; krylovdim = 8, maxiter = 10, tol = 1.0e-12, verbosity = SILENT_LEVEL))...)
            check_lin("linsolve_gmresdr_real", linsolve(A_nsr, x0, zero(x0), GMRES(; krylovdim = 8, deflationdim = 3, maxiter = 10, tol = 1.0e-12, verbosity = SILENT_LEVEL))...)
            check_lin("linsolve_gmres_cplx", linsolve(A_nsc, z0, zero(z0), GMRES(; krylovdim = 8, maxiter = 10, tol = 1.0e-12, verbosity = SILENT_LEVEL))...)

            # 10. reallinsolve
            check_lin("reallinsolve_cplx", reallinsolve(f_rm, z0, zero(z0), GMRES(; krylovdim = 12, maxiter = 10, tol = 1.0e-12, verbosity = SILENT_LEVEL), 10.0, 1.0)...)

            # 11–12. lssolve / reallssolve
            check_lin("lssolve_lsmr_real", lssolve(A_rect, x0_rect, LSMR(; krylovdim = 10, maxiter = 30, tol = 1.0e-12, verbosity = SILENT_LEVEL))...)
            check_lin("reallssolve_cplx", reallssolve(f_rm, z0, LSMR(; krylovdim = 10, maxiter = 30, tol = 1.0e-12, verbosity = SILENT_LEVEL), 1.0)...)

            # 13. exponentiate
            check_exp("exponentiate_lanczos_real", exponentiate(A_sym, -0.05, x0, Lanczos(; krylovdim = 12, maxiter = 10, tol = 1.0e-12, verbosity = SILENT_LEVEL))...)
            check_exp("exponentiate_arnoldi_real", exponentiate(A_nsr, 0.05, x0, Arnoldi(; krylovdim = 12, maxiter = 10, tol = 1.0e-12, verbosity = SILENT_LEVEL))...)

            # 14. expintegrator
            check_exp("expintegrator_lanczos_real", expintegrator(A_sym, -0.05, (x0, x1), Lanczos(; krylovdim = 12, maxiter = 10, tol = 1.0e-12, verbosity = SILENT_LEVEL))...)
            check_exp("expintegrator_arnoldi_real", expintegrator(A_nsr, 0.05, (x0, x1), Arnoldi(; krylovdim = 12, maxiter = 10, tol = 1.0e-12, verbosity = SILENT_LEVEL))...)

            # 15. Iterators
            it = LanczosIterator(A_sym, x0)
            fact = initialize(it; verbosity = SILENT_LEVEL)
            for _ in 1:7
                expand!(it, fact; verbosity = SILENT_LEVEL)
            end
            shrink!(fact, 5; verbosity = SILENT_LEVEL)
            s = snaps["iter_lanczos_real"]
            @test _bits_eq(collect(basis(fact)), s["V"])
            @test _bits_eq(Matrix(rayleighquotient(fact)), s["H"])
            @test _bits_eq(residual(fact), s["residual"])
            @test _bits_eq(normres(fact), s["normres"])

            it = BlockLanczosIterator(A_sym, bx0, 15, KrylovDefaults.orth, 1.0e-12)
            fact = initialize(it; verbosity = SILENT_LEVEL)
            expand!(it, fact; verbosity = SILENT_LEVEL)
            expand!(it, fact; verbosity = SILENT_LEVEL)
            s = snaps["iter_blocklanczos_real"]
            @test _bits_eq(collect(basis(fact)), s["V"])
            @test _bits_eq(Matrix(fact.H[1:fact.k, 1:fact.k]), s["H"])
            @test _bits_eq(normres(fact), s["normres"])

            it = ArnoldiIterator(A_nsr, x0)
            fact = initialize(it; verbosity = SILENT_LEVEL)
            for _ in 1:7
                expand!(it, fact; verbosity = SILENT_LEVEL)
            end
            shrink!(fact, 5; verbosity = SILENT_LEVEL)
            s = snaps["iter_arnoldi_real"]
            @test _bits_eq(collect(basis(fact)), s["V"])
            @test _bits_eq(Matrix(rayleighquotient(fact)), s["H"])
            @test _bits_eq(residual(fact), s["residual"])
            @test _bits_eq(normres(fact), s["normres"])

            it = GKLIterator(A_rect, x0_rect)
            fact = initialize(it; verbosity = SILENT_LEVEL)
            for _ in 1:7
                expand!(it, fact; verbosity = SILENT_LEVEL)
            end
            shrink!(fact, 5; verbosity = SILENT_LEVEL)
            s = snaps["iter_gkl_real"]
            @test _bits_eq(collect(basis(fact, Val(:U))), s["U"])
            @test _bits_eq(collect(basis(fact, Val(:V))), s["V"])
            @test _bits_eq(Matrix(rayleighquotient(fact)), s["B"])
            @test _bits_eq(residual(fact), s["residual"])
            @test _bits_eq(normres(fact), s["normres"])

            it = BiArnoldiIterator(A_nsr, x0, x1)
            fact = initialize(it; verbosity = SILENT_LEVEL)
            for _ in 1:7
                expand!(it, fact; verbosity = SILENT_LEVEL)
            end
            shrink!(fact, 5; verbosity = SILENT_LEVEL)
            s = snaps["iter_biarnoldi_real"]
            @test _bits_eq(collect(basis(fact)[1]), s["VH"])
            @test _bits_eq(collect(basis(fact)[2]), s["WK"])
            @test _bits_eq(Matrix(rayleighquotient(fact)[1]), s["HVH"])
            @test _bits_eq(Matrix(rayleighquotient(fact)[2]), s["HWK"])
            @test _bits_eq(normres(fact)[1], s["normresV"])
            @test _bits_eq(normres(fact)[2], s["normresW"])
        finally
            KrylovKit.set_num_threads(prev_nt)
        end
    end
end
