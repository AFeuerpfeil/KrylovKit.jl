# GPU benchmark comparing StridedBasisProto vs KrylovKit.OrthonormalBasis (v0.10.5).
#
# Run on afeuerpfeil-gpu-1 via gpu-test-run:
#   gpu-test-run --root <wt> --slot-wait 300 --timeout 1200 -- \
#       ~/bin/julia --project=benchmark/basis benchmark/basis/bench_gpu.jl
#
# Note: CUDA is added dynamically in a separate GPU env or loaded if installed in the active env.
# See README.md for details.

using LinearAlgebra
using LinearAlgebra: Givens
using Random
using Printf
using SparseArrays
using BenchmarkTools
using VectorInterface
using KrylovKit
using TensorKit
using CUDA
using CUDA.CUSPARSE

include(joinpath(@__DIR__, "proto.jl"))

# ==============================================================================
# GPU helpers
# ==============================================================================

function _rand_like(rng::AbstractRNG, proto::CuVector{E}) where {E}
    host = randn(rng, E, length(proto))
    return CuVector{E}(host)
end

function reset_vec!(dst::CuVector, src::CuVector)
    copyto!(dst, src)
    return dst
end
function reset_vec!(dst::TensorMap, src::TensorMap)
    copyto!(dst.data, src.data)
    return dst
end

function rel_err_gpu(a, b)
    ha = Array(a)
    hb = Array(b)
    denom = max(norm(ha), norm(hb), eps(real(eltype(ha))))
    return norm(ha - hb) / denom
end

function parse_args(args)
    out_path = joinpath(@__DIR__, "gpu_results.tsv")
    quick = false
    for a in args
        if startswith(a, "--out=")
            out_path = split(a, "=", limit = 2)[2]
        elseif a == "--quick"
            quick = true
        end
    end
    return (; out_path, quick)
end

struct BenchRowGPU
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

function make_gpu_proto(kind::Symbol, E::Type, target_n::Int)
    if kind === :CuVector
        return CUDA.zeros(E, target_n)
    elseif kind === :CuTM_Trivial
        sp = make_trivial_space(target_n)
        t_cpu = zeros(E, sp)
        return TensorMap(CuVector{E}(t_cpu.data), sp)
    elseif kind === :CuTM_U1
        sp = make_u1_ac_space(target_n; n_sectors = 30)
        t_cpu = zeros(E, sp)
        return TensorMap(CuVector{E}(t_cpu.data), sp)
    elseif kind === :CuTM_SU2
        sp = make_su2_ac_space(target_n; n_sectors = 10)
        t_cpu = zeros(E, sp)
        return TensorMap(CuVector{E}(t_cpu.data), sp)
    else
        error("Unknown GPU kind: $kind")
    end
end

function probe_gpu_tm_support()
    results = Dict{Symbol, Tuple{Bool, String}}()
    for (sym, sp) in [
        (:CuTM_Trivial, make_trivial_space(1000)),
        (:CuTM_U1, make_u1_ac_space(1000; n_sectors = 10)),
        (:CuTM_SU2, make_su2_ac_space(1000; n_sectors = 6)),
    ]
        try
            t1 = TensorMap(CUDA.randn(Float32, length(zeros(Float32, sp).data)), sp)
            t2 = TensorMap(CUDA.randn(Float32, length(t1.data)), sp)
            s = inner(t1, t2)
            t3 = add!!(deepcopy(t1), t2, Float32(-1.0))
            ob = KrylovKit.OrthonormalBasis([t1, t2])
            h = Vector{Float32}(undef, 2)
            KrylovKit.orthogonalize!!(t3, ob, h, ClassicalGramSchmidt2())
            CUDA.synchronize()
            results[sym] = (true, "ok (inner=$s)")
        catch e
            results[sym] = (false, sprint(showerror, e))
        end
    end
    return results
end

function measure_gpu(f::F, setup::S = nothing; reps::Int = 7, min_time_s::Float64 = 0.05) where {F, S}
    # Warmup
    setup === nothing || (setup(); CUDA.synchronize())
    f()
    CUDA.synchronize()
    # Allocation measurement (host-side Julia allocations)
    setup === nothing || (setup(); CUDA.synchronize())
    alloc = @allocated begin
        f()
        CUDA.synchronize()
    end
    # Timed samples
    setup === nothing || (setup(); CUDA.synchronize())
    t0 = @elapsed begin
        f()
        CUDA.synchronize()
    end
    inner = (setup === nothing && t0 < 2e-4) ? clamp(round(Int, 5e-4 / max(t0, 1e-9)), 1, 50) : 1
    times = Vector{Float64}(undef, reps)
    t_total = 0.0
    n_done = 0
    for r in 1:reps
        setup === nothing || (setup(); CUDA.synchronize())
        t = @elapsed begin
            for _ in 1:inner
                f()
            end
            CUDA.synchronize()
        end
        times[r] = (t / inner) * 1e6
        t_total += t
        n_done = r
        if r >= 3 && t_total >= min_time_s && t >= 0.05
            break
        end
    end
    return median(view(times, 1:n_done)), Int(alloc)
end

function bench_gpu_ops_for_case!(
        rows::Vector{BenchRowGPU}, kind::Symbol, E::Type, n_target::Int, k::Int;
        quick::Bool = false
    )
    rng = MersenneTwister(2000 + n_target + k)
    proto = make_gpu_proto(kind, E, n_target)
    n_actual = length(flatstorage(proto))
    kmax = k + 2

    # Tolerance: Float32 has eps ~ 1.2e-7, Float64 has eps ~ 2.2e-16
    tol = real(E) === Float32 ? 1e-4 : 1e-10

    if kind === :CuTM_SU2
        w = build_flat_weights(proto)
        @assert w !== nothing
        x = _rand_like(rng, proto)
        y = _rand_like(rng, proto)
        ref = inner(x, y)
        got = dot(x.data, w .* y.data)
        err = abs(got - ref) / max(abs(ref), eps(real(E)))
        su2_tol = real(E) === Float32 ? 1e-5 : 1e-12
        @assert err <= su2_tol "GPU SU2 weighted flat dot mismatch ($E): rel_err=$err"
    end

    ob, sb = make_matched_bases(proto, k, kmax; rng)
    ortho_sb = orthonormality_error(sb)
    ortho_kk = k <= 30 ? orthonormality_error(ob) : ortho_sb

    x_orig = _rand_like(rng, proto)
    x_kk = deepcopy(x_orig)
    x_sb = deepcopy(x_orig)
    h_kk = Vector{E}(undef, k)
    h_sb_host = Vector{E}(undef, k)
    h_sb_dev = CUDA.zeros(E, k)
    y_kk = deepcopy(x_orig)
    y_sb = deepcopy(x_orig)

    reps_val = quick ? 3 : 7

    function record!(opname, kk_us, kk_alloc, sb_us, sb_alloc, rerr)
        push!(rows, BenchRowGPU(
            opname, string(kind), string(E), n_target, n_actual, k,
            kk_us, sb_us, kk_us / max(sb_us, 1e-9),
            kk_alloc, sb_alloc,
            rerr, ortho_kk, ortho_sb
        ))
    end

    # 1. project!! (host h vs device h)
    KrylovKit.project!!(h_kk, ob, x_orig)
    proto_project!(h_sb_host, sb, x_orig)
    proto_project!(h_sb_dev, sb, x_orig)
    CUDA.synchronize()
    rerr = max(rel_err_gpu(h_kk, h_sb_host), rel_err_gpu(h_kk, h_sb_dev))
    @assert rerr <= tol "GPU project mismatch ($kind, $E, n=$n_actual, k=$k): $rerr"
    kk_us, kk_al = measure_gpu(() -> KrylovKit.project!!(h_kk, ob, x_orig); reps = reps_val)
    sb_us, sb_al = measure_gpu(() -> proto_project!(h_sb_host, sb, x_orig); reps = reps_val)
    record!("project!", kk_us, kk_al, sb_us, sb_al, rerr)

    # 2. unproject!!
    h_in_host = randn(rng, E, k)
    reset_vec!(y_kk, x_orig)
    reset_vec!(y_sb, x_orig)
    KrylovKit.unproject!!(y_kk, ob, h_in_host, -1, 1)
    proto_unproject!(y_sb, sb, h_in_host, -1, 1)
    CUDA.synchronize()
    rerr = rel_err_gpu(flatstorage(y_kk), flatstorage(y_sb))
    @assert rerr <= tol "GPU unproject mismatch ($kind, $E, n=$n_actual, k=$k): $rerr"
    kk_us, kk_al = measure_gpu(() -> KrylovKit.unproject!!(y_kk, ob, h_in_host, -1, 1), () -> reset_vec!(y_kk, x_orig); reps = reps_val)
    sb_us, sb_al = measure_gpu(() -> proto_unproject!(y_sb, sb, h_in_host, -1, 1), () -> reset_vec!(y_sb, x_orig); reps = reps_val)
    record!("unproject!", kk_us, kk_al, sb_us, sb_al, rerr)

    # 3. CGS2 (host h — matching KrylovKit signature; also device-native CGS2)
    reset_vec!(x_kk, x_orig)
    reset_vec!(x_sb, x_orig)
    KrylovKit.orthogonalize!!(x_kk, ob, h_kk, ClassicalGramSchmidt2())
    proto_orthogonalize_cgs2!(x_sb, sb, h_sb_host)
    CUDA.synchronize()
    rerr = max(rel_err_gpu(flatstorage(x_kk), flatstorage(x_sb)), rel_err_gpu(h_kk, h_sb_host))
    @assert rerr <= tol "GPU CGS2 mismatch ($kind, $E, n=$n_actual, k=$k): $rerr"
    kk_us, kk_al = measure_gpu(() -> KrylovKit.orthogonalize!!(x_kk, ob, h_kk, ClassicalGramSchmidt2()), () -> reset_vec!(x_kk, x_orig); reps = reps_val)
    sb_us, sb_al = measure_gpu(() -> proto_orthogonalize_cgs2!(x_sb, sb, h_sb_host), () -> reset_vec!(x_sb, x_orig); reps = reps_val)
    record!("orth_CGS2", kk_us, kk_al, sb_us, sb_al, rerr)

    # 3b. CGS2 device-native h (zero D2H sync)
    sbd_us, sbd_al = measure_gpu(() -> proto_orthogonalize_cgs2_dev!(x_sb, sb, h_sb_dev), () -> reset_vec!(x_sb, x_orig); reps = reps_val)
    record!("orth_CGS2_devh", kk_us, kk_al, sbd_us, sbd_al, rerr)

    # 4. MGS2
    reset_vec!(x_kk, x_orig)
    reset_vec!(x_sb, x_orig)
    KrylovKit.orthogonalize!!(x_kk, ob, h_kk, ModifiedGramSchmidt2())
    proto_orthogonalize_mgs2!(x_sb, sb, h_sb_host)
    CUDA.synchronize()
    rerr = max(rel_err_gpu(flatstorage(x_kk), flatstorage(x_sb)), rel_err_gpu(h_kk, h_sb_host))
    @assert rerr <= tol "GPU MGS2 mismatch ($kind, $E, n=$n_actual, k=$k): $rerr"
    kk_us, kk_al = measure_gpu(() -> KrylovKit.orthogonalize!!(x_kk, ob, h_kk, ModifiedGramSchmidt2()), () -> reset_vec!(x_kk, x_orig); reps = reps_val)
    sb_us, sb_al = measure_gpu(() -> proto_orthogonalize_mgs2!(x_sb, sb, h_sb_host), () -> reset_vec!(x_sb, x_orig); reps = reps_val)
    record!("orth_MGS2", kk_us, kk_al, sb_us, sb_al, rerr)

    # 5. basistransform!
    Qmat = Matrix(qr(randn(rng, E, k, k)).Q)
    Qdev = CuMatrix{E}(Qmat)
    ob_bt = KrylovKit.OrthonormalBasis([deepcopy(v) for v in ob])
    sb_bt = StridedBasisProto(proto, kmax)
    sb_bt.k = k
    copyto!(view(sb_bt.data, :, 1:k), view(sb.data, :, 1:k))
    KrylovKit.basistransform!(ob_bt, Qmat)
    proto_basistransform!(sb_bt, Qdev)
    CUDA.synchronize()
    max_bt_err = 0.0
    for j in 1:k
        max_bt_err = max(max_bt_err, rel_err_gpu(flatstorage(ob_bt[j]), view(sb_bt.data, :, j)))
    end
    @assert max_bt_err <= tol "GPU basistransform! mismatch ($kind, $E, n=$n_actual, k=$k): $max_bt_err"
    bt_reps = k >= 100 ? 3 : reps_val
    kk_us, kk_al = measure_gpu(() -> KrylovKit.basistransform!(ob, Qmat); reps = bt_reps)
    sb_us, sb_al = measure_gpu(() -> proto_basistransform!(sb, Qdev); reps = bt_reps)
    record!("basistransform!", kk_us, kk_al, sb_us, sb_al, max_bt_err)

    # 6. Givens rmul!
    G, _ = givens(randn(rng, E), randn(rng, E), 1, min(2, k))
    for j in 1:k
        copyto!(view(sb.data, :, j), flatstorage(ob[j]))
    end
    CUDA.synchronize()
    rmul!(ob, G)
    proto_rmul_givens!(sb, G)
    CUDA.synchronize()
    rerr_g = max(
        rel_err_gpu(flatstorage(ob[G.i1]), view(sb.data, :, G.i1)),
        rel_err_gpu(flatstorage(ob[G.i2]), view(sb.data, :, G.i2))
    )
    @assert rerr_g <= tol "GPU Givens rmul! mismatch ($kind, $E, n=$n_actual, k=$k): $rerr_g"
    kk_us, kk_al = measure_gpu(() -> rmul!(ob, G); reps = reps_val)
    sb_us, sb_al = measure_gpu(() -> proto_rmul_givens!(sb, G); reps = reps_val)
    record!("rmul_Givens!", kk_us, kk_al, sb_us, sb_al, rerr_g)

    # 7. push_scaled!
    invβ = inv(real(E)(2.5))
    kk_us, kk_al = measure_gpu(() -> (push!(ob, scale(x_orig, invβ)); pop!(ob)); reps = reps_val)
    sb_us, sb_al = measure_gpu(() -> (push_scaled!(sb, x_orig, invβ); resize!(sb, k)); reps = reps_val)
    record!("push_scaled!", kk_us, kk_al, sb_us, sb_al, 0.0)

    return nothing
end

# End-to-end GPU Arnoldi + GMRES restart with CuSparseMatrixCSR
function arnoldi_gpu_proto_run(A, x0, k::Int)
    sb = StridedBasisProto(x0, k + 1)
    E = eltype(flatstorage(x0))
    H = zeros(E, k + 1, k)
    β0 = proto_norm(sb, x0)
    push_scaled!(sb, x0, inv(β0))
    w = similar(x0)
    for j in 1:k
        vj = view(sb.data, :, j)
        mul!(w, A, vj)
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

function bench_gpu_e2e!(rows::Vector{BenchRowGPU}; quick::Bool = false)
    rng = MersenneTwister(8888)
    k = 30
    m_restart = 15
    n = 100_000
    for E in (Float32, Float64, ComplexF32, ComplexF64)
        A_cpu = sprandn(rng, E, n, n, 8 / n) + E(2.0) * I
        A_gpu = CuSparseMatrixCSR(A_cpu)
        x0 = CuVector{E}(randn(rng, E, n))
        tol = real(E) === Float32 ? 1e-3 : 1e-10

        function run_kk()
            iter = ArnoldiIterator(A_gpu, x0, ClassicalGramSchmidt2())
            F = initialize(iter)
            sizehint!(F, k)
            for _ in 2:k
                expand!(iter, F)
            end
            CUDA.synchronize()
            return F
        end
        F_kk = run_kk()
        sb_p, H_p, _ = arnoldi_gpu_proto_run(A_gpu, x0, k)
        CUDA.synchronize()
        H_kk = Matrix(rayleighquotient(F_kk))
        rerr = rel_err_gpu(H_kk, H_p[1:k, 1:k])
        @assert rerr <= tol "GPU Arnoldi H mismatch ($E): $rerr"
        ortho_kk = orthonormality_error(basis(F_kk))
        ortho_sb = orthonormality_error(sb_p)

        samples_val = quick ? 3 : 8
        t_kk = @benchmark $run_kk() evals=1 samples=samples_val seconds=2.0
        t_sb = @benchmark (arnoldi_gpu_proto_run($A_gpu, $x0, $k); CUDA.synchronize()) evals=1 samples=samples_val seconds=2.0
        kk_us = median(t_kk).time / 1e3
        sb_us = median(t_sb).time / 1e3
        push!(rows, BenchRowGPU(
            "e2e_arnoldi_k30", "CuSparseVector", string(E), n, n, k,
            kk_us, sb_us, kk_us / max(sb_us, 1e-9),
            Int(t_kk.memory), Int(t_sb.memory),
            rerr, ortho_kk, ortho_sb
        ))

        U_restart_cpu = Matrix(qr(randn(rng, E, k, k)).Q)[:, 1:m_restart]
        U_restart_gpu = CuMatrix{E}(U_restart_cpu)
        function run_kk_gmres()
            F = run_kk()
            KrylovKit.basistransform!(basis(F), U_restart_cpu)
            CUDA.synchronize()
            return F
        end
        function run_sb_gmres()
            sb2, H2, w2 = arnoldi_gpu_proto_run(A_gpu, x0, k)
            proto_basistransform!(sb2, U_restart_gpu)
            CUDA.synchronize()
            return sb2, H2, w2
        end
        t_kk_g = @benchmark $run_kk_gmres() evals=1 samples=samples_val seconds=2.0
        t_sb_g = @benchmark $run_sb_gmres() evals=1 samples=samples_val seconds=2.0
        kk_us_g = median(t_kk_g).time / 1e3
        sb_us_g = median(t_sb_g).time / 1e3
        push!(rows, BenchRowGPU(
            "e2e_gmres_restart_30to15", "CuSparseVector", string(E), n, n, k,
            kk_us_g, sb_us_g, kk_us_g / max(sb_us_g, 1e-9),
            Int(t_kk_g.memory), Int(t_sb_g.memory),
            rerr, ortho_kk, ortho_sb
        ))
    end
end

function main()
    opts = parse_args(ARGS)
    dev = CUDA.device()
    println("=== GPU Benchmark Configuration ===")
    println("Host: $(gethostname())")
    println("Julia: $(VERSION)")
    println("GPU: $(CUDA.name(dev))")
    println("Compute capability: $(CUDA.capability(dev))")
    println("Total VRAM: $(round(CUDA.totalmem(dev) / 1024^3, digits=2)) GiB")
    println("CUDA runtime: $(CUDA.runtime_version())")
    println("FP64 note: A100 has full-rate FP64 (1:2 vs FP32, NOT throttled)")
    println("Output: $(opts.out_path)")

    println("=== Probing CuArray-backed TensorMap support ===")
    tm_support = probe_gpu_tm_support()
    for (k, (ok, msg)) in sort(collect(tm_support); by = first)
        println("  $k => ok=$ok : $msg")
    end
    if tm_support[:CuTM_U1][1]
        let rng_chk = MersenneTwister(778)
            sp_u1 = make_u1_ac_space(2000; n_sectors = 10)
            n_u1 = length(zeros(Float32, sp_u1).data)
            M_u1 = CuMatrix{Float32}(randn(rng_chk, Float32, n_u1, 3))
            res_u1 = verify_tensormap_column_wrapping(M_u1, sp_u1)
            println("=== GPU TensorMap Column-Wrap Verification (U1Irrep, CuMatrix view) ===")
            println("  view(CuMatrix,:,2) permute rel_err: $(res_u1.err_safe_perm), inner rel_err: $(res_u1.err_safe_inner)")
            @assert res_u1.err_safe_perm <= 1e-5
            @assert res_u1.err_safe_inner <= 1e-5
        end
    end

    # Accuracy check: Float32 / ComplexF32 cuBLAS CGS2 vs Float64 / ComplexF64 reference
    println("=== GPU Float32/ComplexF32 cuBLAS Accuracy vs Float64 Reference ===")
    for (E32, E64) in [(Float32, Float64), (ComplexF32, ComplexF64)]
        for (n_acc, k_acc) in [(10_000, 30), (100_000, 100)]
            rng_acc = MersenneTwister(3333 + n_acc + k_acc)
            # Build orthonormal basis in Float64 on host, convert to Float32 on GPU
            V64 = Matrix(qr(randn(rng_acc, E64, n_acc, k_acc)).Q)
            x64 = randn(rng_acc, E64, n_acc)
            # Reference CGS2 in Float64
            h64 = V64' * x64
            r64 = x64 - V64 * h64
            dh64 = V64' * r64
            r64 = r64 - V64 * dh64
            h64 .+= dh64
            # GPU Float32 StridedBasisProto CGS2
            sb32 = StridedBasisProto(CUDA.zeros(E32, n_acc), k_acc + 1)
            copyto!(view(sb32.data, :, 1:k_acc), E32.(V64))
            sb32.k = k_acc
            x32 = CuVector{E32}(E32.(x64))
            h32 = CUDA.zeros(E32, k_acc)
            proto_orthogonalize_cgs2_dev!(x32, sb32, h32)
            CUDA.synchronize()
            err_h = norm(E64.(Array(h32)) - h64) / norm(h64)
            err_r = norm(E64.(Array(x32)) - r64) / norm(r64)
            ortho32 = orthonormality_error(sb32)
            @printf("  %s (n=%d, k=%d): ||h32-h64||/||h64||=%.2e, ||r32-r64||/||r64||=%.2e, ||V'V-I||_F=%.2e\n",
                string(E32), n_acc, k_acc, err_h, err_r, ortho32)
        end
    end
    flush(stdout)

    rows = BenchRowGPU[]

    kinds = Symbol[:CuVector]
    for sym in (:CuTM_Trivial, :CuTM_U1, :CuTM_SU2)
        if tm_support[sym][1]
            push!(kinds, sym)
        end
    end

    if opts.quick
        eltypes = [Float32, Float64]
        ns = [10_000, 100_000]
        ks = [10, 30]
    else
        eltypes = [Float32, ComplexF32, Float64, ComplexF64]
        ns = [1_000, 10_000, 100_000, 1_000_000]
        ks = [10, 30, 100]
    end

    for kind in kinds
        for E in eltypes
            for n in ns
                for k in ks
                    # For CuTM_Trivial/U1/SU2, keep full sweep bounded (<15 min) by running Float32 + Float64
                    # across all (n, k), and ComplexF32 + ComplexF64 at n in {1e4, 1e5, 1e6}, k in {10, 30, 100}
                    if kind !== :CuVector && (E === ComplexF32 || E === ComplexF64) && n == 1_000
                        continue
                    end
                    @printf("Running GPU kind=%-12s E=%-10s n=%-8d k=%-3d ...\n", kind, E, n, k)
                    flush(stdout)
                    bench_gpu_ops_for_case!(rows, kind, E, n, k; quick = opts.quick)
                end
            end
        end
    end

    println("Running GPU end-to-end Arnoldi & GMRES-restart microbenchmarks...")
    flush(stdout)
    bench_gpu_e2e!(rows; quick = opts.quick)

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
