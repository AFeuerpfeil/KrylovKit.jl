using Test
using Random
using LinearAlgebra
using CUDA
using KrylovKit
using KrylovKit: SILENT_LEVEL

Random.seed!(76543210)

@assert CUDA.functional() "GPU tests require a functional CUDA device (run via gpu-test-run)"

include(joinpath(@__DIR__, "strided_basis_cuda.jl"))
