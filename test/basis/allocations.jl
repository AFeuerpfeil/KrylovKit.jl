# Warm-path @allocated regression checks (§1.3, §8, R-INT11).
# - StridedBasis kernels must allocate 0 B after warm-up.
# - OrthonormalBasisSpec() solver/iterator allocations <= fdc8803 baseline (when
#   snapshot metadata matches current Julia VERSION and thread count == 1).

using KrylovKit:
    StridedBasis, StridedBasisSpec, allocate_basis,
    project!!, unproject!!, rank1update!, basistransform!,
    setscaled!, pushscaled!, pushscaled!!, truncate!

@testset "StridedBasis zero-allocation warm kernels" begin
    for T in (Float64, ComplexF64)
        m = 64
        maxdim = 16
        k = 10
        b = allocate_basis(StridedBasisSpec(), zeros(T, m), maxdim)
        Q = Matrix(qr(randn(T, m, k)).Q)
        for j in 1:k
            push!(b, Q[:, j])
        end
        v = randn(T, m)
        y = zeros(T, k)
        x = randn(T, k)
        U = Matrix(qr(randn(T, k, k)).Q)
        G = LinearAlgebra.Givens{T}(1, 3, real(T)(0.6), T <: Complex ? T(0.48 + 0.64im) : T(0.8))

        # Pre-warm lazy buf so basistransform! runs warm
        basistransform!(b, U)

        # Warm up every kernel
        truncate!(b, k); push!(b, v); truncate!(b, k)
        b[1] = v
        setscaled!(b, 1, v, T(0.5))
        truncate!(b, k); pushscaled!(b, v, T(0.5)); truncate!(b, k)
        truncate!(b, k); pushscaled!!(b, v, T(0.5)); truncate!(b, k)
        project!!(y, b, v)
        unproject!!(v, b, x)
        rank1update!(b, v, x, T(0.5), T(0.9))
        basistransform!(b, U)
        rmul!(b, G)

        # Measure warm-path allocations
        @test (@allocated begin
            truncate!(b, k)
            push!(b, v)
        end) == 0
        @test (@allocated (b[2] = v)) == 0
        @test (@allocated setscaled!(b, 2, v, T(0.5))) == 0
        truncate!(b, k)
        @test (@allocated pushscaled!(b, v, T(0.5))) == 0
        truncate!(b, k)
        @test (@allocated pushscaled!!(b, v, T(0.5))) == 0
        truncate!(b, k)
        @test (@allocated project!!(y, b, v)) == 0
        @test (@allocated unproject!!(v, b, x)) == 0
        @test (@allocated rank1update!(b, v, x, T(0.5), T(0.9))) == 0
        @test (@allocated basistransform!(b, U)) == 0
        @test (@allocated rmul!(b, G)) == 0

        # NB3: mixed-eltype real U on complex basis allocates 0 B warm
        if T <: Complex
            U_real = Matrix(qr(randn(real(T), k, k)).Q)
            basistransform!(b, U_real) # warm up dUbuf
            @test (@allocated basistransform!(b, U_real)) == 0
        end

        # NB6: _dropfirst! on StridedBasis allocates 0 B warm (no owned copy)
        KrylovKit._dropfirst!(b)
        push!(b, v)
        @test (@allocated KrylovKit._dropfirst!(b)) == 0
        push!(b, v)
    end
end

# OrthonormalBasisSpec() <= fdc8803 baseline (checked when snapshots file is loaded)
const _ALLOC_SNAP_FILE = joinpath(@__DIR__, "..", "..", "benchmark", "snapshots", "snapshots_fdc8803.jl")
isfile(_ALLOC_SNAP_FILE) || error("Missing required snapshot file: $_ALLOC_SNAP_FILE")

let mod = Module(:AllocSnapCheck)
    Base.include(mod, _ALLOC_SNAP_FILE)
    snap_ver = mod.SNAPSHOT_VERSION
    baselines = mod.ALLOC_BASELINES_FDC8803

    @testset "OrthonormalBasisSpec allocation non-regression vs fdc8803" begin
        prev_nt = KrylovKit.get_num_threads()
        KrylovKit.disable_threads()
        try
            m, mr, kr = 20, 24, 16
            A_sym = [i == j ? Float64(2 * m + i) : 1.0 / Float64((i - j)^2 + 2) for i in 1:m, j in 1:m]
            A_nsr = [i == j ? Float64(i) : Float64(((i * 7 + j * 13) % 19) - 9) / Float64(10 * (abs(i - j) + 1)) for i in 1:m, j in 1:m]
            A_rect = [Float64(((i * 7 + j * 13) % 23) - 11) / Float64(10 + i + j) + (i == j ? 2.0 : 0.0) for i in 1:mr, j in 1:kr]
            x0 = [Float64(((i * 11 + 3) % 17) - 8) / 5.0 for i in 1:m]
            x0_rect = [Float64(((i * 11 + 3) % 17) - 8) / 5.0 for i in 1:mr]

            warm_alloc(f) = (f(); @allocated f())

            if VERSION == snap_ver && Threads.nthreads() == 1
                a_eig = warm_alloc(() -> eigsolve(A_sym, x0, 3, :SR, Lanczos(; krylovdim = 10, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL)))
                a_lin = warm_alloc(() -> linsolve(A_nsr, x0, zero(x0), GMRES(; krylovdim = 8, maxiter = 10, tol = 1.0e-12, verbosity = SILENT_LEVEL)))
                a_svd = warm_alloc(() -> svdsolve(A_rect, x0_rect, 3, :LR, GKL(; krylovdim = 10, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL)))

                @test a_eig <= baselines["eigsolve_lanczos_real"]
                @test a_lin <= baselines["linsolve_gmres_real"]
                @test a_svd <= baselines["svdsolve_real"]

                it_l = LanczosIterator(A_sym, x0)
                f_l = initialize(it_l; verbosity = SILENT_LEVEL)
                expand!(it_l, f_l; verbosity = SILENT_LEVEL)
                shrink!(f_l, 1; verbosity = SILENT_LEVEL)
                a_l_init = warm_alloc(() -> initialize!(it_l, f_l; verbosity = SILENT_LEVEL))
                initialize!(it_l, f_l; verbosity = SILENT_LEVEL)
                expand!(it_l, f_l; verbosity = SILENT_LEVEL)
                initialize!(it_l, f_l; verbosity = SILENT_LEVEL)
                a_l_exp = @allocated expand!(it_l, f_l; verbosity = SILENT_LEVEL)
                expand!(it_l, f_l; verbosity = SILENT_LEVEL)
                shrink!(f_l, 2; verbosity = SILENT_LEVEL)
                expand!(it_l, f_l; verbosity = SILENT_LEVEL)
                a_l_shr = @allocated shrink!(f_l, 2; verbosity = SILENT_LEVEL)
                @test a_l_init <= baselines["lanczos_initialize!"]
                @test a_l_exp <= baselines["lanczos_expand!"]
                @test a_l_shr <= baselines["lanczos_shrink!"]

                it_a = ArnoldiIterator(A_nsr, x0)
                f_a = initialize(it_a; verbosity = SILENT_LEVEL)
                expand!(it_a, f_a; verbosity = SILENT_LEVEL)
                shrink!(f_a, 1; verbosity = SILENT_LEVEL)
                a_a_init = warm_alloc(() -> initialize!(it_a, f_a; verbosity = SILENT_LEVEL))
                initialize!(it_a, f_a; verbosity = SILENT_LEVEL)
                expand!(it_a, f_a; verbosity = SILENT_LEVEL)
                initialize!(it_a, f_a; verbosity = SILENT_LEVEL)
                a_a_exp = @allocated expand!(it_a, f_a; verbosity = SILENT_LEVEL)
                expand!(it_a, f_a; verbosity = SILENT_LEVEL)
                shrink!(f_a, 2; verbosity = SILENT_LEVEL)
                expand!(it_a, f_a; verbosity = SILENT_LEVEL)
                a_a_shr = @allocated shrink!(f_a, 2; verbosity = SILENT_LEVEL)
                @test a_a_init <= baselines["arnoldi_initialize!"]
                @test a_a_exp <= baselines["arnoldi_expand!"]
                @test a_a_shr <= baselines["arnoldi_shrink!"]
            else
                @info "Skipping fdc8803 allocation baseline check (requires VERSION==$snap_ver and nthreads()==1; got VERSION=$VERSION, nthreads()=$(Threads.nthreads()))"
                # Still smoke-test that solvers run cleanly
                eigsolve(A_sym, x0, 3, :SR, Lanczos(; krylovdim = 10, maxiter = 20, tol = 1.0e-12, verbosity = SILENT_LEVEL))
                @test true
            end
        finally
            KrylovKit.set_num_threads(prev_nt)
        end
    end
end

@testset "CPU vector reuse reduces allocations per restart" begin
    n = 100_000
    vbytes = n * sizeof(Float64)
    d0 = [2.0 + 0.5 * sin(0.01 * i) for i in 1:n]
    A = Tridiagonal(fill(-0.6, n - 1), d0, fill(-0.4, n - 1))
    b = [cos(0.003 * i) for i in 1:n]
    x0 = zeros(Float64, n)
    K = 8

    for (bname, bspec) in (("OrthonormalBasis", KrylovKit.OrthonormalBasisSpec()), ("StridedBasis", StridedBasisSpec()))
        alg1 = GMRES(; krylovdim = K, maxiter = 1, tol = 1.0e-14, basis = bspec, verbosity = SILENT_LEVEL)
        alg5 = GMRES(; krylovdim = K, maxiter = 5, tol = 1.0e-14, basis = bspec, verbosity = SILENT_LEVEL)
        linsolve(A, b, x0, alg1)
        linsolve(A, b, x0, alg5)
        a1 = @allocated linsolve(A, b, x0, alg1)
        a5 = @allocated linsolve(A, b, x0, alg5)
        # Without reuse, 4 extra restarts allocate >= 4 * K = 32 extra vectors.
        # With reuse, extra allocations across 4 restarts are well under 2 vectors.
        extra_per_restart_v = (a5 - a1) / (4 * vbytes)
        @test extra_per_restart_v < 1.0
    end

    # GMRES-DR with deflationdim = 2
    alg_dr1 = GMRES(; krylovdim = K, deflationdim = 2, maxiter = 1, tol = 1.0e-14, verbosity = SILENT_LEVEL)
    alg_dr5 = GMRES(; krylovdim = K, deflationdim = 2, maxiter = 5, tol = 1.0e-14, verbosity = SILENT_LEVEL)
    linsolve(A, b, x0, alg_dr1)
    linsolve(A, b, x0, alg_dr5)
    adr1 = @allocated linsolve(A, b, x0, alg_dr1)
    adr5 = @allocated linsolve(A, b, x0, alg_dr5)
    @test (adr5 - adr1) / (4 * vbytes) < 2.0

    # Arnoldi eigsolve restarts reuse basis & basistransform! slots
    alg_e1 = Arnoldi(; krylovdim = 10, maxiter = 1, tol = 1.0e-14, verbosity = SILENT_LEVEL)
    alg_e5 = Arnoldi(; krylovdim = 10, maxiter = 5, tol = 1.0e-14, verbosity = SILENT_LEVEL)
    eigsolve(A, b, 3, :LM, alg_e1)
    eigsolve(A, b, 3, :LM, alg_e5)
    ae1 = @allocated eigsolve(A, b, 3, :LM, alg_e1)
    ae5 = @allocated eigsolve(A, b, 3, :LM, alg_e5)
    # Without reuse, 4 restarts allocate ~4 * (4 expand + 6 basistransform!) = 40 vectors.
    @test (ae5 - ae1) / vbytes < 10.0

    # Lanczos eigsolve restarts reuse basis & basistransform! slots
    A_sym = SymTridiagonal(d0, fill(-0.5, n - 1))
    for bspec in (KrylovKit.OrthonormalBasisSpec(), StridedBasisSpec())
        # Use maxiter = 2 vs 6 so StridedBasis lazy basistransform! scratch is included in both
        alg_l2 = Lanczos(; krylovdim = 10, maxiter = 2, tol = 1.0e-14, basis = bspec, verbosity = SILENT_LEVEL)
        alg_l6 = Lanczos(; krylovdim = 10, maxiter = 6, tol = 1.0e-14, basis = bspec, verbosity = SILENT_LEVEL)
        eigsolve(A_sym, b, 3, :SR, alg_l2)
        eigsolve(A_sym, b, 3, :SR, alg_l6)
        al2 = @allocated eigsolve(A_sym, b, 3, :SR, alg_l2)
        al6 = @allocated eigsolve(A_sym, b, 3, :SR, alg_l6)
        @test (al6 - al2) / vbytes < 10.0
    end
end
