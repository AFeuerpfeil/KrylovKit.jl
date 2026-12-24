using KrylovKit
using ParallelTestRunner

const init_code = quote
    using Random
    Random.seed!(76543210)

    using Test, TestExtras, Logging
    using LinearAlgebra, SparseArrays
    using KrylovKit
    using KrylovKit: SILENT_LEVEL, WARN_LEVEL, STARTSTOP_LEVEL, EACHITERATION_LEVEL
    using VectorInterface

    include($(joinpath(@__DIR__, "testsetup.jl")))
    using .TestSetup

    # Parameters
    # ----------
    const n = 10
    const N = 100

    const η₀ = 0.75 # seems to be necessary to get sufficient convergence for GKL iteration with Float32 precision
    const cgs = ClassicalGramSchmidt()
    const mgs = ModifiedGramSchmidt()
    const cgs2 = ClassicalGramSchmidt2()
    const mgs2 = ModifiedGramSchmidt2()
    const cgsr = ClassicalGramSchmidtIR(η₀)
    const mgsr = ModifiedGramSchmidtIR(η₀)
end

testsuite = find_tests(@__DIR__)
delete!(testsuite, "testsetup")
# Exclude gated GPU tests (separate project env test/gpu/Project.toml) and snapshot generator script
for k in collect(keys(testsuite))
    if startswith(k, "gpu") || k == "basis/gen_snapshots" || k == "basis/snapshots_fdc8803"
        delete!(testsuite, k)
    end
end

ptr_env = Pair{String, String}[]
if haskey(ENV, "KRYLOVKIT_EXPECT_4THREADS")
    push!(ptr_env, "KRYLOVKIT_EXPECT_4THREADS" => ENV["KRYLOVKIT_EXPECT_4THREADS"])
end
ptr_exeflags = Base.julia_cmd().exec[2:end]
if Threads.nthreads() > 1 && !any(f -> startswith(f, "-t") || startswith(f, "--threads"), ptr_exeflags)
    push!(ptr_exeflags, "--threads=$(Threads.nthreads())")
end
runtests(KrylovKit, ARGS; testsuite, init_code, env = ptr_env, exeflags = ptr_exeflags)
