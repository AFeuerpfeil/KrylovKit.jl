# Warm-path @allocated regression checks for StridedBasis kernels (0 B after warm-up).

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

        # Mixed-eltype real U on complex basis allocates 0 B warm
        if T <: Complex
            U_real = Matrix(qr(randn(real(T), k, k)).Q)
            basistransform!(b, U_real) # warm up dUbuf
            @test (@allocated basistransform!(b, U_real)) == 0
        end

        # _dropfirst! on StridedBasis allocates 0 B warm (no owned copy)
        KrylovKit._dropfirst!(b)
        push!(b, v)
        @test (@allocated KrylovKit._dropfirst!(b)) == 0
        push!(b, v)
    end
end
