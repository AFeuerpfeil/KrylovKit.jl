"""
    abstract type AbstractBasisSpec end

Supertype for lightweight, immutable specifications describing how to construct a
[`Basis`](@ref) container inside Krylov factorizations and solvers via
[`allocate_basis`](@ref).

Concrete subtypes must implement `allocate_basis(spec, v, maxdim::Int)`.
"""
abstract type AbstractBasisSpec end

"""
    OrthonormalBasisSpec() <: AbstractBasisSpec

Default basis specification that allocates a standard in-memory
[`OrthonormalBasis`](@ref) backed by `Vector{T}`.
"""
struct OrthonormalBasisSpec <: AbstractBasisSpec end
