# Deterministic bit-identity snapshot generator for KrylovKit.jl.
#
# Run against a clean checkout of commit `fdc8803` (baseline before pluggable
# basis refactor) at JULIA_NUM_THREADS=1, JULIA_NO_SYSIMAGE=1 on cloudtop-2:
#
#   cloudtop2-test-run --root <fdc8803-worktree> --timeout 1800 -- \
#     env JULIA_NUM_THREADS=1 JULIA_NO_SYSIMAGE=1 \
#     ~/bin/julia --startup-file=no --project=test benchmark/snapshots/gen_snapshots.jl
#
# Redirect stdout (stripping runner banner lines if any, or use the sentinel
# markers `# BEGIN_SNAPSHOTS_FDC8803` / `# END_SNAPSHOTS_FDC8803`) into
# `benchmark/snapshots/snapshots_fdc8803.jl`.
#
# Uses pure integer/rational formulas for all matrices and starting vectors so
# fixtures never depend on RNG stream changes across Julia versions.

using KrylovKit
using KrylovKit: SILENT_LEVEL
using LinearAlgebra
using Printf

# Deterministic fixtures (exact integer/rational formulas; must match bit_identity.jl)
function _snap_sym_mat(m::Int)
    return [
        i == j ? Float64(2 * m + i) : Float64(1) / Float64((i - j)^2 + 2)
        for i in 1:m, j in 1:m
    ]
end

function _snap_herm_mat(m::Int)
    return [
        i == j ? ComplexF64(2 * m + i, 0) :
        ComplexF64(
            Float64(1) / Float64((i - j)^2 + 2),
            Float64(sign(i - j)) / Float64((i - j)^2 + 3),
        )
        for i in 1:m, j in 1:m
    ]
end

function _snap_spd_mat(m::Int)
    return [
        i == j ? Float64(m + 2 + (i % 3)) : Float64(1) / Float64((i - j)^2 + 4)
        for i in 1:m, j in 1:m
    ]
end

function _snap_nonsym_real(m::Int)
    return [
        i == j ? Float64(i) :
        Float64(((i * 7 + j * 13) % 19) - 9) / Float64(10 * (abs(i - j) + 1))
        for i in 1:m, j in 1:m
    ]
end

function _snap_nonsym_cplx(m::Int)
    return [
        i == j ? ComplexF64(i, ((i * 5) % 7) - 3) / 2.0 :
        ComplexF64(
            Float64(((i * 7 + j * 13) % 19) - 9),
            Float64(((i * 3 + j * 11) % 17) - 8),
        ) / Float64(10 * (abs(i - j) + 1))
        for i in 1:m, j in 1:m
    ]
end

function _snap_rect_real(m::Int, k::Int)
    return [
        Float64(((i * 7 + j * 13) % 23) - 11) / Float64(10 + i + j) +
        (i == j ? 2.0 : 0.0)
        for i in 1:m, j in 1:k
    ]
end

function _snap_vec_real(m::Int, offset::Int = 0)
    return [Float64(((i * 11 + 3 + offset * 7) % 17) - 8) / 5.0 for i in 1:m]
end

function _snap_vec_cplx(m::Int, offset::Int = 0)
    return [
        ComplexF64(
            Float64(((i * 11 + 3 + offset * 7) % 17) - 8),
            Float64(((i * 7 + 5 + offset * 5) % 13) - 6),
        ) / 5.0
        for i in 1:m
    ]
end

function _snap_block_real(m::Int, bs::Int)
    return Block([
        [
            Float64(((i * (j + 5) * 7 + j * 11) % 23) - 11) / 5.0
            for i in 1:m
        ]
        for j in 1:bs
    ])
end

function _snap_realmap(m::Int)
    A = _snap_nonsym_cplx(m)
    B = [
        ComplexF64(
            Float64(((i * 5 + j * 9) % 13) - 6),
            Float64(((i * 11 + j * 3) % 11) - 5),
        ) / Float64(20 * (abs(i - j) + 1))
        for i in 1:m, j in 1:m
    ]
    function f(x, ::Val{C}) where {C}
        if C
            return adjoint(A) * x + transpose(B) * conj(x)
        else
            return A * x + B * conj(x)
        end
    end
    f(x) = f(x, Val(false))
    return f
end

# Bit-exact encoding as Julia literal strings using UInt64 hex
_hex(x::UInt64) = @sprintf("0x%016x", x)
_enc_scalar(x::Float64) = _hex(reinterpret(UInt64, x))
_enc_scalar(x::ComplexF64) = "($(_hex(reinterpret(UInt64, real(x)))), $(_hex(reinterpret(UInt64, imag(x)))))"
_enc_scalar(x::Int) = string(x)
_enc_vec(v::AbstractVector) = "[" * join(_enc_scalar.(v), ", ") * "]"
function _enc_mat(M::AbstractMatrix)
    cols = [join(_enc_scalar.(view(M, :, j)), ", ") for j in axes(M, 2)]
    return "reshape([" * join(cols, ", ") * "], $(size(M, 1)), $(size(M, 2)))"
end
_enc_vecs(vs::AbstractVector) = "[" * join(_enc_vec.(vs), ", ") * "]"

function _emit_entry(io::IO, key::String, fields::Vector{Pair{String, String}})
    println(io, "    $(repr(key)) => Dict{String, Any}(")
    for (k, v) in fields
        println(io, "        $(repr(k)) => $v,")
    end
    println(io, "    ),")
end

function _emit_eig(io, key, vals, vecs, info)
    _emit_entry(io, key, [
        "vals" => _enc_vec(vals),
        "vecs" => _enc_vecs(vecs),
        "normres" => _enc_vec(info.normres),
        "numiter" => _enc_scalar(info.numiter),
        "numops" => _enc_scalar(info.numops),
        "converged" => _enc_scalar(info.converged),
    ])
end

function _emit_lin(io, key, x, info)
    _emit_entry(io, key, [
        "sol" => _enc_vec(x),
        "residual" => _enc_vec(info.residual),
        "normres" => _enc_scalar(info.normres),
        "numiter" => _enc_scalar(info.numiter),
        "numops" => _enc_scalar(info.numops),
        "converged" => _enc_scalar(info.converged),
    ])
end

function _emit_exp(io, key, w, info)
    _emit_entry(io, key, [
        "sol" => _enc_vec(w),
        "normres" => _enc_scalar(info.normres),
        "numiter" => _enc_scalar(info.numiter),
        "numops" => _enc_scalar(info.numops),
        "converged" => _enc_scalar(info.converged),
    ])
end

function _alloc_warm(f)
    f()
    return @allocated f()
end

function main()
    @assert Threads.nthreads() == 1 "gen_snapshots.jl must run with JULIA_NUM_THREADS=1"
    @assert KrylovKit.get_num_threads() == 1 "KrylovKit.get_num_threads() must be 1"

    m = 20
    mr = 24
    kr = 16
    A_sym = _snap_sym_mat(m)
    A_herm = _snap_herm_mat(m)
    B_spd = _snap_spd_mat(m)
    A_nsr = _snap_nonsym_real(m)
    A_nsc = _snap_nonsym_cplx(m)
    A_rect = _snap_rect_real(mr, kr)
    x0 = _snap_vec_real(m, 0)
    x1 = _snap_vec_real(m, 1)
    x0_rect = _snap_vec_real(mr, 0)
    z0 = _snap_vec_cplx(m, 0)
    z1 = _snap_vec_cplx(m, 1)
    bx0 = _snap_block_real(m, 3)
    f_rm = _snap_realmap(m)

    blas_cfg = string(BLAS.get_config())
    git_sha = try
        strip(read(`git rev-parse HEAD`, String))
    catch
        "fdc8803"
    end

    io = stdout
    println(io, "# BEGIN_SNAPSHOTS_FDC8803")
    println(io, "# Auto-generated by test/basis/gen_snapshots.jl — do not edit by hand.")
    println(io, "# Reference commit: $(git_sha)")
    println(io, "const SNAPSHOT_COMMIT = $(repr(git_sha))")
    println(io, "const SNAPSHOT_VERSION = VersionNumber($(repr(string(VERSION))))")
    println(io, "const SNAPSHOT_BLAS_CONFIG = $(repr(blas_cfg))")
    println(io, "const SNAPSHOT_THREADS = $(Threads.nthreads())")
    println(io, "const SNAPSHOTS_FDC8803 = Dict{String, Any}(")

    # 1. eigsolve - Lanczos real & complex
    vals, vecs, info = eigsolve(A_sym, x0, 3, :SR, Lanczos(; krylovdim = 10, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL))
    _emit_eig(io, "eigsolve_lanczos_real", vals, vecs, info)

    vals, vecs, info = eigsolve(A_herm, z0, 3, :SR, Lanczos(; krylovdim = 10, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL))
    _emit_eig(io, "eigsolve_lanczos_cplx", vals, vecs, info)

    # 2. eigsolve - BlockLanczos real
    vals, vecs, info = eigsolve(A_sym, bx0, 3, :SR, BlockLanczos(; krylovdim = 15, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL))
    _emit_eig(io, "eigsolve_blocklanczos_real", vals, vecs, info)

    # 3. eigsolve - Arnoldi real & complex
    vals, vecs, info = eigsolve(A_nsr, x0, 3, :LR, Arnoldi(; krylovdim = 10, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL))
    _emit_eig(io, "eigsolve_arnoldi_real", vals, vecs, info)

    vals, vecs, info = eigsolve(A_nsc, z0, 3, :LM, Arnoldi(; krylovdim = 10, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL))
    _emit_eig(io, "eigsolve_arnoldi_cplx", vals, vecs, info)

    # 4. schursolve - real & complex
    Tmat, svecs, vals, info = schursolve(A_nsr, x0, 3, :LR, Arnoldi(; krylovdim = 10, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL))
    _emit_entry(io, "schursolve_real", [
        "T" => _enc_mat(Matrix(Tmat)),
        "vecs" => _enc_vecs(svecs),
        "vals" => _enc_vec(vals),
        "normres" => _enc_vec(info.normres),
        "numiter" => _enc_scalar(info.numiter),
        "numops" => _enc_scalar(info.numops),
        "converged" => _enc_scalar(info.converged),
    ])

    Tmat, svecs, vals, info = schursolve(A_nsc, z0, 3, :LM, Arnoldi(; krylovdim = 10, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL))
    _emit_entry(io, "schursolve_cplx", [
        "T" => _enc_mat(Matrix(Tmat)),
        "vecs" => _enc_vecs(svecs),
        "vals" => _enc_vec(vals),
        "normres" => _enc_vec(info.normres),
        "numiter" => _enc_scalar(info.numiter),
        "numops" => _enc_scalar(info.numops),
        "converged" => _enc_scalar(info.converged),
    ])

    # 5. realeigsolve
    vals, vecs, info = realeigsolve(f_rm, z0, 3, :LR, Arnoldi(; krylovdim = 12, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL))
    _emit_eig(io, "realeigsolve_cplx", vals, vecs, info)

    # 6. bieigsolve - real & complex
    vals, (bvs, bws), (infoV, infoW) = bieigsolve(A_nsr, x0, x1, 3, :LR, BiArnoldi(; krylovdim = 10, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL))
    _emit_entry(io, "bieigsolve_real", [
        "vals" => _enc_vec(vals),
        "rvecs" => _enc_vecs(bvs),
        "lvecs" => _enc_vecs(bws),
        "normresV" => _enc_vec(infoV.normres),
        "normresW" => _enc_vec(infoW.normres),
        "numiter" => _enc_scalar(infoV.numiter),
        "numops" => _enc_scalar(infoV.numops),
        "converged" => _enc_scalar(infoV.converged),
    ])

    vals, (bvs, bws), (infoV, infoW) = bieigsolve(A_nsc, z0, z1, 3, :LM, BiArnoldi(; krylovdim = 10, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL))
    _emit_entry(io, "bieigsolve_cplx", [
        "vals" => _enc_vec(vals),
        "rvecs" => _enc_vecs(bvs),
        "lvecs" => _enc_vecs(bws),
        "normresV" => _enc_vec(infoV.normres),
        "normresW" => _enc_vec(infoW.normres),
        "numiter" => _enc_scalar(infoV.numiter),
        "numops" => _enc_scalar(infoV.numops),
        "converged" => _enc_scalar(infoV.converged),
    ])

    # 7. geneigsolve - GolubYe
    vals, vecs, info = geneigsolve((A_sym, B_spd), x0, 3, :SR, GolubYe(; krylovdim = 10, maxiter = 30, tol = 1.0e-10, verbosity = SILENT_LEVEL))
    _emit_eig(io, "geneigsolve_real", vals, vecs, info)

    # 8. svdsolve - GKL
    S, lvecs, rvecs, info = svdsolve(A_rect, x0_rect, 3, :LR, GKL(; krylovdim = 10, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL))
    _emit_entry(io, "svdsolve_real", [
        "vals" => _enc_vec(S),
        "lvecs" => _enc_vecs(lvecs),
        "rvecs" => _enc_vecs(rvecs),
        "normres" => _enc_vec(info.normres),
        "numiter" => _enc_scalar(info.numiter),
        "numops" => _enc_scalar(info.numops),
        "converged" => _enc_scalar(info.converged),
    ])

    # 9. linsolve - GMRES & GMRES-DR
    x, info = linsolve(A_nsr, x0, zero(x0), GMRES(; krylovdim = 8, maxiter = 10, tol = 1.0e-12, verbosity = SILENT_LEVEL))
    _emit_lin(io, "linsolve_gmres_real", x, info)

    x, info = linsolve(A_nsr, x0, zero(x0), GMRES(; krylovdim = 8, deflationdim = 3, maxiter = 10, tol = 1.0e-12, verbosity = SILENT_LEVEL))
    _emit_lin(io, "linsolve_gmresdr_real", x, info)

    x, info = linsolve(A_nsc, z0, zero(z0), GMRES(; krylovdim = 8, maxiter = 10, tol = 1.0e-12, verbosity = SILENT_LEVEL))
    _emit_lin(io, "linsolve_gmres_cplx", x, info)

    # 10. reallinsolve
    x, info = reallinsolve(f_rm, z0, zero(z0), GMRES(; krylovdim = 12, maxiter = 10, tol = 1.0e-12, verbosity = SILENT_LEVEL), 10.0, 1.0)
    _emit_lin(io, "reallinsolve_cplx", x, info)

    # 11. lssolve - LSMR
    x, info = lssolve(A_rect, x0_rect, LSMR(; krylovdim = 10, maxiter = 30, tol = 1.0e-12, verbosity = SILENT_LEVEL))
    _emit_lin(io, "lssolve_lsmr_real", x, info)

    # 12. reallssolve - LSMR
    x, info = reallssolve(f_rm, z0, LSMR(; krylovdim = 10, maxiter = 30, tol = 1.0e-12, verbosity = SILENT_LEVEL), 1.0)
    _emit_lin(io, "reallssolve_cplx", x, info)

    # 13. exponentiate - Lanczos & Arnoldi
    w, info = exponentiate(A_sym, -0.05, x0, Lanczos(; krylovdim = 12, maxiter = 10, tol = 1.0e-12, verbosity = SILENT_LEVEL))
    _emit_exp(io, "exponentiate_lanczos_real", w, info)

    w, info = exponentiate(A_nsr, 0.05, x0, Arnoldi(; krylovdim = 12, maxiter = 10, tol = 1.0e-12, verbosity = SILENT_LEVEL))
    _emit_exp(io, "exponentiate_arnoldi_real", w, info)

    # 14. expintegrator - Lanczos & Arnoldi
    w, info = expintegrator(A_sym, -0.05, (x0, x1), Lanczos(; krylovdim = 12, maxiter = 10, tol = 1.0e-12, verbosity = SILENT_LEVEL))
    _emit_exp(io, "expintegrator_lanczos_real", w, info)

    w, info = expintegrator(A_nsr, 0.05, (x0, x1), Arnoldi(; krylovdim = 12, maxiter = 10, tol = 1.0e-12, verbosity = SILENT_LEVEL))
    _emit_exp(io, "expintegrator_arnoldi_real", w, info)

    # 15. Iterators (initialize + expand! + shrink!)
    it = LanczosIterator(A_sym, x0)
    fact = initialize(it; verbosity = SILENT_LEVEL)
    for _ in 1:7
        expand!(it, fact; verbosity = SILENT_LEVEL)
    end
    shrink!(fact, 5; verbosity = SILENT_LEVEL)
    _emit_entry(io, "iter_lanczos_real", [
        "V" => _enc_vecs(collect(basis(fact))),
        "H" => _enc_mat(Matrix(rayleighquotient(fact))),
        "residual" => _enc_vec(residual(fact)),
        "normres" => _enc_scalar(normres(fact)),
    ])

    it = BlockLanczosIterator(A_sym, bx0, 15, KrylovDefaults.orth, 1.0e-12)
    fact = initialize(it; verbosity = SILENT_LEVEL)
    expand!(it, fact; verbosity = SILENT_LEVEL)
    expand!(it, fact; verbosity = SILENT_LEVEL)
    _emit_entry(io, "iter_blocklanczos_real", [
        "V" => _enc_vecs(collect(basis(fact))),
        "H" => _enc_mat(Matrix(fact.H[1:fact.k, 1:fact.k])),
        "normres" => _enc_scalar(normres(fact)),
    ])

    it = ArnoldiIterator(A_nsr, x0)
    fact = initialize(it; verbosity = SILENT_LEVEL)
    for _ in 1:7
        expand!(it, fact; verbosity = SILENT_LEVEL)
    end
    shrink!(fact, 5; verbosity = SILENT_LEVEL)
    _emit_entry(io, "iter_arnoldi_real", [
        "V" => _enc_vecs(collect(basis(fact))),
        "H" => _enc_mat(Matrix(rayleighquotient(fact))),
        "residual" => _enc_vec(residual(fact)),
        "normres" => _enc_scalar(normres(fact)),
    ])

    it = GKLIterator(A_rect, x0_rect)
    fact = initialize(it; verbosity = SILENT_LEVEL)
    for _ in 1:7
        expand!(it, fact; verbosity = SILENT_LEVEL)
    end
    shrink!(fact, 5; verbosity = SILENT_LEVEL)
    _emit_entry(io, "iter_gkl_real", [
        "U" => _enc_vecs(collect(basis(fact, Val(:U)))),
        "V" => _enc_vecs(collect(basis(fact, Val(:V)))),
        "B" => _enc_mat(Matrix(rayleighquotient(fact))),
        "residual" => _enc_vec(residual(fact)),
        "normres" => _enc_scalar(normres(fact)),
    ])

    it = BiArnoldiIterator(A_nsr, x0, x1)
    fact = initialize(it; verbosity = SILENT_LEVEL)
    for _ in 1:7
        expand!(it, fact; verbosity = SILENT_LEVEL)
    end
    shrink!(fact, 5; verbosity = SILENT_LEVEL)
    _emit_entry(io, "iter_biarnoldi_real", [
        "VH" => _enc_vecs(collect(basis(fact)[1])),
        "WK" => _enc_vecs(collect(basis(fact)[2])),
        "HVH" => _enc_mat(Matrix(rayleighquotient(fact)[1])),
        "HWK" => _enc_mat(Matrix(rayleighquotient(fact)[2])),
        "normresV" => _enc_scalar(normres(fact)[1]),
        "normresW" => _enc_scalar(normres(fact)[2]),
    ])

    println(io, ")")

    # Warm-path @allocated baselines (same Julia version & 1 thread)
    alloc_eig = _alloc_warm(() -> eigsolve(A_sym, x0, 3, :SR, Lanczos(; krylovdim = 10, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL)))
    alloc_lin = _alloc_warm(() -> linsolve(A_nsr, x0, zero(x0), GMRES(; krylovdim = 8, maxiter = 10, tol = 1.0e-12, verbosity = SILENT_LEVEL)))
    alloc_svd = _alloc_warm(() -> svdsolve(A_rect, x0_rect, 3, :LR, GKL(; krylovdim = 10, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL)))

    it_l = LanczosIterator(A_sym, x0)
    f_l = initialize(it_l; verbosity = SILENT_LEVEL)
    expand!(it_l, f_l; verbosity = SILENT_LEVEL)
    shrink!(f_l, 1; verbosity = SILENT_LEVEL)
    alloc_l_init = _alloc_warm(() -> initialize!(it_l, f_l; verbosity = SILENT_LEVEL))
    alloc_l_exp = begin
        initialize!(it_l, f_l; verbosity = SILENT_LEVEL)
        expand!(it_l, f_l; verbosity = SILENT_LEVEL)
        initialize!(it_l, f_l; verbosity = SILENT_LEVEL)
        @allocated expand!(it_l, f_l; verbosity = SILENT_LEVEL)
    end
    alloc_l_shr = begin
        expand!(it_l, f_l; verbosity = SILENT_LEVEL)
        shrink!(f_l, 2; verbosity = SILENT_LEVEL)
        expand!(it_l, f_l; verbosity = SILENT_LEVEL)
        @allocated shrink!(f_l, 2; verbosity = SILENT_LEVEL)
    end

    it_a = ArnoldiIterator(A_nsr, x0)
    f_a = initialize(it_a; verbosity = SILENT_LEVEL)
    expand!(it_a, f_a; verbosity = SILENT_LEVEL)
    shrink!(f_a, 1; verbosity = SILENT_LEVEL)
    alloc_a_init = _alloc_warm(() -> initialize!(it_a, f_a; verbosity = SILENT_LEVEL))
    alloc_a_exp = begin
        initialize!(it_a, f_a; verbosity = SILENT_LEVEL)
        expand!(it_a, f_a; verbosity = SILENT_LEVEL)
        initialize!(it_a, f_a; verbosity = SILENT_LEVEL)
        @allocated expand!(it_a, f_a; verbosity = SILENT_LEVEL)
    end
    alloc_a_shr = begin
        expand!(it_a, f_a; verbosity = SILENT_LEVEL)
        shrink!(f_a, 2; verbosity = SILENT_LEVEL)
        expand!(it_a, f_a; verbosity = SILENT_LEVEL)
        @allocated shrink!(f_a, 2; verbosity = SILENT_LEVEL)
    end

    println(io, "const ALLOC_BASELINES_FDC8803 = Dict{String, Int}(")
    for (k, v) in [
        "eigsolve_lanczos_real" => alloc_eig,
        "linsolve_gmres_real" => alloc_lin,
        "svdsolve_real" => alloc_svd,
        "lanczos_initialize!" => alloc_l_init,
        "lanczos_expand!" => alloc_l_exp,
        "lanczos_shrink!" => alloc_l_shr,
        "arnoldi_initialize!" => alloc_a_init,
        "arnoldi_expand!" => alloc_a_exp,
        "arnoldi_shrink!" => alloc_a_shr,
    ]
        println(io, "    $(repr(k)) => $v,")
    end
    println(io, ")")
    println(io, "# END_SNAPSHOTS_FDC8803")
end

main()
