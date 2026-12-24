# CPU benchmark comparing StridedBasisProto vs KrylovKit.OrthonormalBasis (v0.10.5).
#
# Run on cloudtop-2 / cloudtop-3 (NEVER afeuerpfeil-1):
#   cloudtop2-test-run --root <wt> --timeout 1200 -- \
#       ~/bin/julia --project=benchmark/basis -t 16 benchmark/basis/bench_cpu.jl
#
# Optional CLI flags:
#   --blas-threads=N    Explicit BLAS thread count (default: Threads.nthreads())
#   --kthreads=N        KrylovKit.set_num_threads(N) (default: Threads.nthreads())
#   --out=PATH          Output TSV/JSON/Markdown path (default: benchmark/basis/cpu_results.tsv)
#   --quick             Smaller subset for smoke testing

using Pkg
using LinearAlgebra
using LinearAlgebra: Givens, BLAS
using Random
using Printf
using SparseArrays
using BenchmarkTools
using VectorInterface
using KrylovKit
using TensorKit

include(joinpath(@__DIR__, "proto.jl"))

# ==============================================================================
# CLI parsing
# ==============================================================================
function parse_args(args)
    blas_threads = Threads.nthreads()
    kthreads = Threads.nthreads()
    out_path = joinpath(@__DIR__, "cpu_results.tsv")
    quick = false
    max_n = 4_000_000
    kinds_filter = nothing
    for a in args
        if startswith(a, "--blas-threads=")
            blas_threads = parse(Int, split(a, "=", limit = 2)[2])
        elseif startswith(a, "--kthreads=")
            kthreads = parse(Int, split(a, "=", limit = 2)[2])
        elseif startswith(a, "--out=")
            out_path = split(a, "=", limit = 2)[2]
        elseif startswith(a, "--max-n=")
            max_n = parse(Int, split(a, "=", limit = 2)[2])
        elseif startswith(a, "--kinds=")
            kinds_filter = Symbol.(split(split(a, "=", limit = 2)[2], ","))
        elseif a == "--quick"
            quick = true
        end
    end
    return (; blas_threads, kthreads, out_path, quick, max_n, kinds_filter)
end

function measure_cpu(f::F, setup::S = nothing; reps::Int = 7, min_time_s::Float64 = 0.05) where {F, S}
    # Warmup
    setup === nothing || setup()
    f()
    # Allocation measurement
    setup === nothing || setup()
    alloc = @allocated f()
    # Timed samples (adaptive inner repeats if op < 200 us)
    setup === nothing || setup()
    t0 = @elapsed f()
    inner = (setup === nothing && t0 < 2e-4) ? clamp(round(Int, 5e-4 / max(t0, 1e-9)), 1, 200) : 1
    times = Vector{Float64}(undef, reps)
    t_total = 0.0
    n_done = 0
    for r in 1:reps
        setup === nothing || setup()
        t = @elapsed begin
            for _ in 1:inner
                f()
            end
        end
        times[r] = (t / inner) * 1e6 # microseconds
        t_total += t
        n_done = r
        if r >= 3 && t_total >= min_time_s && t >= 0.05
            break
        end
    end
    return median(view(times, 1:n_done)), Int(alloc)
end

# ==============================================================================
# Helpers
# ==============================================================================

function rel_err(a, b)
    na = norm(a)
    nb = norm(b)
    denom = max(na, nb, eps(real(eltype(a))))
    return norm(a - b) / denom
end

function verify_su2_weighted_dot(proto::TensorMap; rng = MersenneTwister(123))
    w = build_flat_weights(proto)
    @assert w !== nothing "Expected non-unit weights for SU2Irrep TensorMap"
    x = _rand_like(rng, proto)
    y = _rand_like(rng, proto)
    ref = inner(x, y)
    got = dot(x.data, w .* y.data)
    err = abs(got - ref) / max(abs(ref), eps(real(typeof(ref))))
    @assert err <= 1e-12 "SU2 weighted flat dot mismatch: rel_err=$err (got=$got, ref=$ref)"
    return err
end

function make_proto(kind::Symbol, E::Type, target_n::Int)
    if kind === :Vector
        return zeros(E, target_n)
    elseif kind === :TM_Trivial
        sp = make_trivial_space(target_n)
        return zeros(E, sp)
    elseif kind === :TM_U1
        sp = make_u1_ac_space(target_n; n_sectors = 30)
        return zeros(E, sp)
    elseif kind === :TM_SU2
        sp = make_su2_ac_space(target_n; n_sectors = 10)
        return zeros(E, sp)
    else
        error("Unknown kind: $kind")
    end
end

# Copy vector contents from src to dst without allocating
function reset_vec!(dst::Vector, src::Vector)
    copyto!(dst, src)
    return dst
end
function reset_vec!(dst::TensorMap, src::TensorMap)
    copyto!(dst.data, src.data)
    return dst
end

# ==============================================================================
# Per-operation benchmark + correctness check
# ==============================================================================

struct BenchRow
    op::String
    kind::String
    eltype::String
    n_target::Int
    n_actual::Int
    k::Int
    kk_median_us::Float64
    sb_median_us::Float64
    speedup::Float64
    kk_alloc_bytes::Int
    sb_alloc_bytes::Int
    rel_err::Float64
    ortho_err_kk::Float64
    ortho_err_sb::Float64
end

function bench_ops_for_case!(
        rows::Vector{BenchRow}, kind::Symbol, E::Type, n_target::Int, k::Int;
        quick::Bool = false
    )
    rng = MersenneTwister(1000 + n_target + k)
    proto = make_proto(kind, E, n_target)
    n_actual = length(flatstorage(proto))
    kmax = k + 2

    if kind === :TM_SU2
        verify_su2_weighted_dot(proto; rng)
    end

    # Build orthonormal bases
    ob, sb = make_matched_bases(proto, k, kmax; rng)
    ortho_sb = orthonormality_error(sb)
    ortho_kk = k <= 30 ? orthonormality_error(ob) : ortho_sb

    x_orig = _rand_like(rng, proto)
    x_kk = deepcopy(x_orig)
    x_sb = deepcopy(x_orig)
    h_kk = Vector{E}(undef, k)
    h_sb = Vector{E}(undef, k)
    y_kk = deepcopy(x_orig)
    y_sb = deepcopy(x_orig)

    reps_val = quick ? 3 : (n_actual >= 1_000_000 ? 5 : 9)

    function record!(opname, kk_us, kk_alloc, sb_us, sb_alloc, rerr)
        push!(rows, BenchRow(
            opname, string(kind), string(E), n_target, n_actual, k,
            kk_us, sb_us, kk_us / max(sb_us, 1e-9),
            kk_alloc, sb_alloc,
            rerr, ortho_kk, ortho_sb
        ))
    end

    # 1. project!!
    KrylovKit.project!!(h_kk, ob, x_orig)
    proto_project!(h_sb, sb, x_orig)
    rerr = rel_err(h_kk, h_sb)
    @assert rerr <= 1e-10 "project mismatch ($kind, $E, n=$n_actual, k=$k): $rerr"
    kk_us, kk_al = measure_cpu(() -> KrylovKit.project!!(h_kk, ob, x_orig); reps = reps_val)
    sb_us, sb_al = measure_cpu(() -> proto_project!(h_sb, sb, x_orig); reps = reps_val)
    record!("project!", kk_us, kk_al, sb_us, sb_al, rerr)

    # 2. unproject!!
    h_in = randn(rng, E, k)
    reset_vec!(y_kk, x_orig)
    reset_vec!(y_sb, x_orig)
    KrylovKit.unproject!!(y_kk, ob, h_in, -1, 1)
    proto_unproject!(y_sb, sb, h_in, -1, 1)
    rerr = rel_err(flatstorage(y_kk), flatstorage(y_sb))
    @assert rerr <= 1e-10 "unproject mismatch ($kind, $E, n=$n_actual, k=$k): $rerr"
    kk_us, kk_al = measure_cpu(() -> KrylovKit.unproject!!(y_kk, ob, h_in, -1, 1), () -> reset_vec!(y_kk, x_orig); reps = reps_val)
    sb_us, sb_al = measure_cpu(() -> proto_unproject!(y_sb, sb, h_in, -1, 1), () -> reset_vec!(y_sb, x_orig); reps = reps_val)
    record!("unproject!", kk_us, kk_al, sb_us, sb_al, rerr)

    # 3. orthogonalize!! CGS2
    reset_vec!(x_kk, x_orig)
    reset_vec!(x_sb, x_orig)
    KrylovKit.orthogonalize!!(x_kk, ob, h_kk, ClassicalGramSchmidt2())
    proto_orthogonalize_cgs2!(x_sb, sb, h_sb)
    rerr = max(rel_err(flatstorage(x_kk), flatstorage(x_sb)), rel_err(h_kk, h_sb))
    @assert rerr <= 1e-10 "CGS2 mismatch ($kind, $E, n=$n_actual, k=$k): $rerr"
    kk_us, kk_al = measure_cpu(() -> KrylovKit.orthogonalize!!(x_kk, ob, h_kk, ClassicalGramSchmidt2()), () -> reset_vec!(x_kk, x_orig); reps = reps_val)
    sb_us, sb_al = measure_cpu(() -> proto_orthogonalize_cgs2!(x_sb, sb, h_sb), () -> reset_vec!(x_sb, x_orig); reps = reps_val)
    record!("orth_CGS2", kk_us, kk_al, sb_us, sb_al, rerr)

    # 4. orthogonalize!! MGS2
    reset_vec!(x_kk, x_orig)
    reset_vec!(x_sb, x_orig)
    KrylovKit.orthogonalize!!(x_kk, ob, h_kk, ModifiedGramSchmidt2())
    proto_orthogonalize_mgs2!(x_sb, sb, h_sb)
    rerr = max(rel_err(flatstorage(x_kk), flatstorage(x_sb)), rel_err(h_kk, h_sb))
    @assert rerr <= 1e-10 "MGS2 mismatch ($kind, $E, n=$n_actual, k=$k): $rerr"
    kk_us, kk_al = measure_cpu(() -> KrylovKit.orthogonalize!!(x_kk, ob, h_kk, ModifiedGramSchmidt2()), () -> reset_vec!(x_kk, x_orig); reps = reps_val)
    sb_us, sb_al = measure_cpu(() -> proto_orthogonalize_mgs2!(x_sb, sb, h_sb), () -> reset_vec!(x_sb, x_orig); reps = reps_val)
    record!("orth_MGS2", kk_us, kk_al, sb_us, sb_al, rerr)

    # 5. basistransform! (k -> m where m = max(1, div(k, 2)))
    m = max(1, div(k, 2))
    Qmat = Matrix(qr(randn(rng, E, k, k)).Q)
    U = Qmat[:, 1:m]
    ob_bt = KrylovKit.OrthonormalBasis([deepcopy(v) for v in ob])
    sb_bt = StridedBasisProto(proto, kmax)
    sb_bt.k = k
    copyto!(view(sb_bt.data, :, 1:k), view(sb.data, :, 1:k))
    KrylovKit.basistransform!(ob_bt, U)
    proto_basistransform!(sb_bt, U)
    max_bt_err = 0.0
    for j in 1:m
        max_bt_err = max(max_bt_err, rel_err(flatstorage(ob_bt[j]), view(sb_bt.data, :, j)))
    end
    @assert max_bt_err <= 1e-10 "basistransform! mismatch ($kind, $E, n=$n_actual, k=$k): $max_bt_err"
    U_sq = Qmat
    bt_reps = n_actual >= 1_000_000 ? 3 : reps_val
    kk_us, kk_al = measure_cpu(() -> KrylovKit.basistransform!(ob, U_sq); reps = bt_reps)
    sb_us, sb_al = measure_cpu(() -> proto_basistransform!(sb, U_sq); reps = bt_reps)
    record!("basistransform!", kk_us, kk_al, sb_us, sb_al, max_bt_err)

    # 6. Givens rmul!
    G, _ = givens(randn(rng, E), randn(rng, E), 1, min(2, k))
    for j in 1:k
        copyto!(view(sb.data, :, j), flatstorage(ob[j]))
    end
    rmul!(ob, G)
    proto_rmul_givens!(sb, G)
    rerr_g = max(
        rel_err(flatstorage(ob[G.i1]), view(sb.data, :, G.i1)),
        rel_err(flatstorage(ob[G.i2]), view(sb.data, :, G.i2))
    )
    @assert rerr_g <= 1e-10 "Givens rmul! mismatch ($kind, $E, n=$n_actual, k=$k): $rerr_g"
    kk_us, kk_al = measure_cpu(() -> rmul!(ob, G); reps = reps_val)
    sb_us, sb_al = measure_cpu(() -> proto_rmul_givens!(sb, G); reps = reps_val)
    record!("rmul_Givens!", kk_us, kk_al, sb_us, sb_al, rerr_g)

    # 7. push! (KrylovKit allocates via scale(r, 1/β) + push!, StridedBasisProto does copy-in push_scaled!)
    invβ = inv(real(E)(2.5))
    kk_us, kk_al = measure_cpu(() -> (push!(ob, scale(x_orig, invβ)); pop!(ob)); reps = reps_val)
    sb_us, sb_al = measure_cpu(() -> (push_scaled!(sb, x_orig, invβ); resize!(sb, k)); reps = reps_val)
    record!("push_scaled!", kk_us, kk_al, sb_us, sb_al, 0.0)

    return nothing
end

# ==============================================================================
# End-to-end microbenchmarks:
#   (A) Arnoldi expansion to k=30 (sparse matrix on Vector; local contraction on U1 TensorMap)
#   (B) GMRES-like restart cycle (expand k=30 + basistransform! to m=15)
# ==============================================================================

function arnoldi_proto_run(A, x0, k::Int; alloc_work::Bool = false)
    sb = StridedBasisProto(x0, k + 1; alloc_work = alloc_work)
    E = eltype(flatstorage(x0))
    H = zeros(E, k + 1, k)
    w = similar(x0)
    arnoldi_proto_run!(sb, H, w, A, x0, k)
    return sb, H, w
end

function arnoldi_proto_run!(sb::StridedBasisProto, H::Matrix, w, A, x0, k::Int)
    empty!(sb)
    β0 = proto_norm(sb, x0)
    push_scaled!(sb, x0, inv(β0))
    for j in 1:k
        vj = sb[j]
        w = _apply_op!(w, A, vj)
        hj = view(H, 1:j, j)
        proto_orthogonalize_cgs2!(w, sb, hj)
        β = proto_norm(sb, w)
        H[j + 1, j] = β
        if j < k
            push_scaled!(sb, w, inv(β))
        end
    end
    return sb, H, w
end

function _apply_op!(w::Vector, A::SparseMatrixCSC, v::AbstractVector)
    mul!(w, A, v)
    return w
end

function _apply_op!(w::TensorMap, A::TensorMap, v::TensorMap)
    # Apply A on the right virtual index: w = v * A (both have same space if A: V_R <- V_R)
    mul!(w, v, A)
    return w
end

function bench_end_to_end!(rows::Vector{BenchRow}; quick::Bool = false)
    rng = MersenneTwister(9999)
    k = 30
    m_restart = 15

    # (A1) Sparse matrix on Vector{Float64}, n = 100_000 (nnz/row ≈ 8)
    for (E, n) in [(Float64, 100_000), (ComplexF64, 100_000)]
        A = sprandn(rng, E, n, n, 8 / n) + E(2.0) * I
        x0 = randn(rng, E, n)

        # KrylovKit ArnoldiIterator (CGS2)
        function run_kk_arnoldi()
            iter = ArnoldiIterator(A, x0, ClassicalGramSchmidt2())
            F = initialize(iter)
            sizehint!(F, k)
            for _ in 2:k
                expand!(iter, F)
            end
            return F
        end

        F_kk = run_kk_arnoldi()
        sb_p, H_p, _ = arnoldi_proto_run(A, x0, k)
        # Verify Hessenberg matrix matches KrylovKit's Rayleigh quotient
        H_kk = Matrix(rayleighquotient(F_kk))
        rerr = rel_err(H_kk, H_p[1:k, 1:k])
        @assert rerr <= 1e-10 "Arnoldi sparse H mismatch ($E, n=$n): $rerr"
        ortho_kk = orthonormality_error(basis(F_kk))
        ortho_sb = orthonormality_error(sb_p)

        samples_val = quick ? 3 : 8
        t_kk = @benchmark $run_kk_arnoldi() evals=1 samples=samples_val seconds=2.0
        t_sb = @benchmark arnoldi_proto_run($A, $x0, $k) evals=1 samples=samples_val seconds=2.0
        kk_us = median(t_kk).time / 1e3
        sb_us = median(t_sb).time / 1e3
        push!(rows, BenchRow(
            "e2e_arnoldi_k30", "SparseVector", string(E), n, n, k,
            kk_us, sb_us, kk_us / max(sb_us, 1e-9),
            Int(t_kk.memory), Int(t_sb.memory),
            rerr, ortho_kk, ortho_sb
        ))

        # (B1) GMRES-like restart cycle: Arnoldi k=30 + basistransform! to m=15
        U_restart = Matrix(qr(randn(rng, E, k, k)).Q)[:, 1:m_restart]
        function run_kk_gmres_cycle()
            F = run_kk_arnoldi()
            KrylovKit.basistransform!(basis(F), U_restart)
            return F
        end
        function run_sb_gmres_cycle()
            sb2, H2, w2 = arnoldi_proto_run(A, x0, k; alloc_work = true)
            proto_basistransform!(sb2, U_restart)
            return sb2, H2, w2
        end
        t_kk_g = @benchmark $run_kk_gmres_cycle() evals=1 samples=samples_val seconds=2.0
        t_sb_g = @benchmark $run_sb_gmres_cycle() evals=1 samples=samples_val seconds=2.0
        kk_us_g = median(t_kk_g).time / 1e3
        sb_us_g = median(t_sb_g).time / 1e3
        push!(rows, BenchRow(
            "e2e_gmres_restart_30to15", "SparseVector", string(E), n, n, k,
            kk_us_g, sb_us_g, kk_us_g / max(sb_us_g, 1e-9),
            Int(t_kk_g.memory), Int(t_sb_g.memory),
            rerr, ortho_kk, ortho_sb
        ))
    end

    # (A2) TensorMap U1 contraction operator, target n = 100_000
    for E in (Float64, ComplexF64)
        sp = make_u1_ac_space(100_000; n_sectors = 30)
        x0 = _rand_like(rng, zeros(E, sp))
        n_actual = length(x0.data)
        V_R = domain(sp)[1]
        A_tm = _rand_like(rng, zeros(E, V_R ← V_R))
        op_kk = v -> v * A_tm

        function run_kk_tm_arnoldi()
            iter = ArnoldiIterator(op_kk, x0, ClassicalGramSchmidt2())
            F = initialize(iter)
            sizehint!(F, k)
            for _ in 2:k
                expand!(iter, F)
            end
            return F
        end

        F_kk = run_kk_tm_arnoldi()
        sb_p, H_p, _ = arnoldi_proto_run(A_tm, x0, k)
        H_kk = Matrix(rayleighquotient(F_kk))
        rerr = rel_err(H_kk, H_p[1:k, 1:k])
        @assert rerr <= 1e-10 "Arnoldi TM_U1 H mismatch ($E): $rerr"
        ortho_kk = orthonormality_error(basis(F_kk))
        ortho_sb = orthonormality_error(sb_p)

        samples_val = quick ? 3 : 8
        t_kk = @benchmark $run_kk_tm_arnoldi() evals=1 samples=samples_val seconds=2.0
        t_sb = @benchmark arnoldi_proto_run($A_tm, $x0, $k) evals=1 samples=samples_val seconds=2.0
        kk_us = median(t_kk).time / 1e3
        sb_us = median(t_sb).time / 1e3
        push!(rows, BenchRow(
            "e2e_arnoldi_k30", "TM_U1_contract", string(E), 100_000, n_actual, k,
            kk_us, sb_us, kk_us / max(sb_us, 1e-9),
            Int(t_kk.memory), Int(t_sb.memory),
            rerr, ortho_kk, ortho_sb
        ))

        U_restart = Matrix(qr(randn(rng, E, k, k)).Q)[:, 1:m_restart]
        function run_kk_tm_gmres()
            F = run_kk_tm_arnoldi()
            KrylovKit.basistransform!(basis(F), U_restart)
            return F
        end
        function run_sb_tm_gmres()
            sb2, H2, w2 = arnoldi_proto_run(A_tm, x0, k; alloc_work = true)
            proto_basistransform!(sb2, U_restart)
            return sb2, H2, w2
        end
        t_kk_g = @benchmark $run_kk_tm_gmres() evals=1 samples=samples_val seconds=2.0
        t_sb_g = @benchmark $run_sb_tm_gmres() evals=1 samples=samples_val seconds=2.0
        kk_us_g = median(t_kk_g).time / 1e3
        sb_us_g = median(t_sb_g).time / 1e3
        push!(rows, BenchRow(
            "e2e_gmres_restart_30to15", "TM_U1_contract", string(E), 100_000, n_actual, k,
            kk_us_g, sb_us_g, kk_us_g / max(sb_us_g, 1e-9),
            Int(t_kk_g.memory), Int(t_sb_g.memory),
            rerr, ortho_kk, ortho_sb
        ))
    end
end

# ==============================================================================
# Main driver
# ==============================================================================

function main()
    opts = parse_args(ARGS)
    BLAS.set_num_threads(opts.blas_threads)
    KrylovKit.set_num_threads(opts.kthreads)

    println("=== CPU Benchmark Configuration ===")
    println("Host: $(gethostname())")
    println("Julia: $(VERSION)")
    println("Threads.nthreads(): $(Threads.nthreads())")
    println("KrylovKit.get_num_threads(): $(KrylovKit.get_num_threads())")
    println("BLAS vendor/config: $(BLAS.get_config())")
    println("BLAS.get_num_threads(): $(BLAS.get_num_threads())")
    println("Output: $(opts.out_path)")

    # Runtime check: TensorKit SubArray offset-drop bug vs Memory-wrap fix
    let rng_chk = MersenneTwister(777)
        sp_u1 = make_u1_ac_space(2000; n_sectors = 10)
        n_u1 = length(zeros(Float64, sp_u1).data)
        M_u1 = randn(rng_chk, Float64, n_u1, 3)
        res_u1 = verify_tensormap_column_wrapping(M_u1, sp_u1)
        println("=== CPU TensorMap Column-Wrap Verification (U1Irrep) ===")
        println("  SubArray view(M,:,2) rejected by TensorMap{A<:DenseVector}: $(res_u1.subarray_rejected_by_type); permute bug observed: $(res_u1.subarray_bug_observed)")
        println("  Memory-wrap permute rel_err: $(res_u1.err_safe_perm), inner rel_err: $(res_u1.err_safe_inner)")
        @assert res_u1.err_safe_perm <= 1e-12
        @assert res_u1.err_safe_inner <= 1e-12
    end
    flush(stdout)

    rows = BenchRow[]

    if opts.quick
        kinds = [:Vector, :TM_U1, :TM_SU2]
        eltypes = [Float64]
        ns = [10_000, 100_000]
        ks = [10, 30]
    else
        kinds = opts.kinds_filter === nothing ? [:Vector, :TM_Trivial, :TM_U1, :TM_SU2] : opts.kinds_filter
        eltypes = [Float64, ComplexF64]
        ns = filter(<=(opts.max_n), [1_000, 10_000, 100_000, 1_000_000, 4_000_000])
        ks = [10, 30, 100]
    end

    for kind in kinds
        for E in eltypes
            for n in ns
                # For n=4_000_000, only run k=10 and k=30 (k=100 * 4e6 * 16B * 2 ≈ 12.8 GB is fine on 236GB RAM,
                # but keep ComplexF64 k=100 quick/bounded by skipping TM_Trivial duplicate if needed;
                # actually 12.8 GB is totally fine on 236 GB RAM, just keep ComplexF64 n=4e6 to k<=30 for runtime budget)
                for k in ks
                    if n == 4_000_000 && k == 100 && kind !== :Vector
                        continue
                    end
                    @printf("Running kind=%-10s E=%-10s n=%-8d k=%-3d ...\n", kind, E, n, k)
                    flush(stdout)
                    bench_ops_for_case!(rows, kind, E, n, k; quick = opts.quick)
                end
            end
        end
    end

    println("Running end-to-end Arnoldi & GMRES-restart microbenchmarks...")
    flush(stdout)
    bench_end_to_end!(rows; quick = opts.quick)

    # Write TSV
    open(opts.out_path, "w") do io
        println(io, "op\tkind\teltype\tn_target\tn_actual\tk\tkk_median_us\tsb_median_us\tspeedup\tkk_alloc_bytes\tsb_alloc_bytes\trel_err\tortho_err_kk\tortho_err_sb")
        for r in rows
            @printf(io, "%s\t%s\t%s\t%d\t%d\t%d\t%.3f\t%.3f\t%.3f\t%d\t%d\t%.3e\t%.3e\t%.3e\n",
                r.op, r.kind, r.eltype, r.n_target, r.n_actual, r.k,
                r.kk_median_us, r.sb_median_us, r.speedup,
                r.kk_alloc_bytes, r.sb_alloc_bytes,
                r.rel_err, r.ortho_err_kk, r.ortho_err_sb)
        end
    end
    println("Wrote $(length(rows)) rows to $(opts.out_path)")
end

main()
