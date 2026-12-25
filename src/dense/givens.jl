# Elementary Givens rotation
using LinearAlgebra: Givens

# for reference: Julia LinearAlgebra.Givens
# immutable Givens{T} <: AbstractRotation{T}
#     i1::Int
#     i2::Int
#     c::T
#     s::T
# end

LinearAlgebra.rmul!(b::Basis, G::Givens) = _rmul!(b, G)
LinearAlgebra.rmul!(b::OrthonormalBasis{<:Array}, G::Givens) = _rmul_linear!(b, G)

@fastmath function _rmul_linear!(b::OrthonormalBasis{<:Array}, G::Givens)
    q1, q2 = b[G.i1], b[G.i2]
    c = G.c
    s = G.s
    for i in eachindex(q1, q2)
        q1[i], q2[i] = c * q1[i] - conj(s) * q2[i], s * q1[i] + c * q2[i]
    end
    return b
end

function _rmul!(b::Basis, G::Givens)
    q1, q2 = b[G.i1], b[G.i2]
    q1′ = add(q1, q2, -conj(G.s), G.c)
    q2′ = add!!(q2, q1, G.s, G.c)
    _replace_slot!(b, G.i1, q1′)
    _replace_slot!(b, G.i2, q2′)
    return b
end

# New types for discarding or for storing successive Givens transformations
struct NoVecs end
const novecs = NoVecs()
rmulc!(::NoVecs, ::Any) = novecs
