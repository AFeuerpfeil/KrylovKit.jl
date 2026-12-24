# Prototype preallocated strided Krylov basis for benchmarking against
# KrylovKit.OrthonormalBasis (v0.10.5).
#
# Benchmark-local only (does NOT modify KrylovKit/src/).

using LinearAlgebra
using LinearAlgebra: Givens, BLAS
using VectorInterface
using KrylovKit
using TensorKit

# ==============================================================================
# Flat-storage & weight trait helpers (prototype for Vector, CuVector, TensorMap)
# ==============================================================================

flatstorage(x::AbstractVector) = x
flatstorage(x::TensorMap) = x.data

wrapflat(::Type{<:AbstractVector}, col::AbstractVector, ::Nothing) = col
function wrapflat(::Type{TT}, col::AbstractVector, sp::TensorMapSpace) where {TT <: TensorMap}
    return TensorMap(col, sp)
end

has_nonunit_weights(::Any) = false
function has_nonunit_weights(t::TensorMap)
    return !(FusionStyle(sectortype(t)) isa UniqueFusion)
end

"""
    build_flat_weights(proto) -> Union{Nothing, AbstractVector}

Return `nothing` when the inner product on `flatstorage(x)` is unweighted Euclidean
(`dot(a, b)`), or a real weight vector `w` of length `length(flatstorage(proto))`
matching the backend array type of `flatstorage(proto)` such that
`dot(flatstorage(x), w .* flatstorage(y)) == inner(x, y)`.

For `TensorMap` with non-abelian sectors (e.g. `SU2Irrep`), each block `c` contributes
`dim(c) * dot(bx, by)`, so `w[r] .= dim(c)` for the range `r` of block `c` in `t.data`.
"""
build_flat_weights(::AbstractVector) = nothing
function build_flat_weights(t::TensorMap)
    if FusionStyle(sectortype(t)) isa UniqueFusion
        return nothing
    end
    n = length(t.data)
    RT = real(eltype(t.data))
    w_host = Vector{RT}(undef, n)
    bs = TensorKit.blockstructure(space(t))
    for (c, (_, r)) in pairs(bs)
        @inbounds w_host[r] .= convert(RT, dim(c))
    end
    # Match device storage of t.data (works for both CPU Vector and GPU CuVector)
    if t.data isa Vector
        return w_host
    else
        w_dev = similar(t.data, RT, n)
        copyto!(w_dev, w_host)
        return w_dev
    end
end

# ==============================================================================
# StridedBasisProto
# ==============================================================================

"""
    StridedBasisProto{T, M, W, S, B}

Preallocated strided Krylov basis storing up to `kmax` vectors as columns of a single
contiguous matrix `M` (`n × kmax`).

Fields:
- `data::M`: contiguous `n × kmax` matrix (`Matrix{E}` on CPU or `CuMatrix{E}` on GPU).
- `k::Int`: current number of active basis vectors (`0 <= k <= kmax`).
- `space::S`: `nothing` for plain vectors, or `TensorMapSpace` for `TensorMap`.
- `weights::W`: `nothing` for unweighted Euclidean inner product, or length-`n` real weight vector.
- `wbuf::B`: length-`n` scratch vector for weighted `w .* x` (only allocated when `weights !== nothing`).
- `work::M`: preallocated `n × kmax` scratch matrix for `basistransform!` GEMM.
- `hbuf::Vector`: preallocated length-`kmax` scratch vector for CGS2 second pass (host or device matching `h`).
"""
mutable struct StridedBasisProto{T, M <: AbstractMatrix, W, S, B, H}
    data::M
    k::Int
    space::S
    weights::W
    wbuf::B
    work::M
    hbuf::H
end

function StridedBasisProto(proto::T, kmax::Int; alloc_work::Bool = true) where {T}
    v0 = flatstorage(proto)
    n = length(v0)
    E = eltype(v0)
    data = similar(v0, E, n, kmax)
    work = alloc_work ? similar(v0, E, n, kmax) : similar(v0, E, 0, 0)
    sp = proto isa TensorMap ? space(proto) : nothing
    w = build_flat_weights(proto)
    wbuf = isnothing(w) ? nothing : similar(v0, E, n)
    hbuf = similar(v0, E, kmax)
    return StridedBasisProto{T, typeof(data), typeof(w), typeof(sp), typeof(wbuf), typeof(hbuf)}(
        data, 0, sp, w, wbuf, work, hbuf
    )
end

Base.length(b::StridedBasisProto) = b.k
capacity(b::StridedBasisProto) = size(b.data, 2)
vec_length(b::StridedBasisProto) = size(b.data, 1)
Base.eltype(::Type{<:StridedBasisProto{T}}) where {T} = T
Base.empty!(b::StridedBasisProto) = (b.k = 0; return b)

function Base.resize!(b::StridedBasisProto, k::Int)
    0 <= k <= capacity(b) || throw(BoundsError(b, k))
    b.k = k
    return b
end

@inline active_matrix(b::StridedBasisProto) = view(b.data, :, 1:b.k)
@inline colview(b::StridedBasisProto, j::Int) = view(b.data, :, j)

function _col_vector_alias(M::Matrix{E}, j::Int) where {E}
    n = size(M, 1)
    # Zero-offset Vector aliasing column j of M (safe while M is kept alive, e.g. by StridedBasisProto).
    # Avoids TensorKit StridedSubblocks dropping SubArray offset on view(M, :, j).
    mem = unsafe_wrap(Memory{E}, pointer(M, 1 + (j - 1) * n), n)
    return Base.wrap(Array, mem, (n,))
end

function _col_vector_alias(M::AbstractMatrix, j::Int)
    # For GPU (CuMatrix), view(M, :, j) is a zero-offset CuVector backed by an offset CuPtr.
    return view(M, :, j)
end

@inline function Base.getindex(b::StridedBasisProto{T}, j::Int) where {T}
    @boundscheck 1 <= j <= b.k || throw(BoundsError(b, j))
    if b.space === nothing
        return view(b.data, :, j)
    else
        col = _col_vector_alias(b.data, j)
        return TensorMap(col, b.space)
    end
end

# Copy-in push! (zero allocation)
@inline function Base.push!(b::StridedBasisProto, x)
    knew = b.k + 1
    knew <= capacity(b) || throw(BoundsError(b, knew))
    copyto!(view(b.data, :, knew), flatstorage(x))
    b.k = knew
    return b
end

# Copy-in scaled push!: V[:, k+1] = α * x (zero allocation, replaces push!(V, scale(r, 1/β)))
@inline function push_scaled!(b::StridedBasisProto, x, α::Number)
    knew = b.k + 1
    knew <= capacity(b) || throw(BoundsError(b, knew))
    dst = view(b.data, :, knew)
    src = flatstorage(x)
    dst .= α .* src
    b.k = knew
    return b
end

# ==============================================================================
# Core Basis Kernels on StridedBasisProto
# ==============================================================================

# Internal helper: prepare possibly weighted source vector for adjoint GEMV
@inline function _weighted_vec(b::StridedBasisProto, xflat::AbstractVector)
    if b.weights === nothing
        return xflat
    else
        b.wbuf .= b.weights .* xflat
        return b.wbuf
    end
end

"""
    proto_project!(h, b::StridedBasisProto, x, α=true, β=false)

Computes `h = β * h + α * V[:, 1:k]' * (w .* x)` via a single BLAS-2 GEMV (`mul!`).
If `b.data` is on GPU (`CuMatrix`) and `h` is a host `Vector`, projects into `view(b.hbuf, 1:k)`
on device and copies back to `h` (single small D2H transfer).
"""
@inline _is_host_array(A::AbstractArray) = parent(A) isa Array

@inline function _copy_d2h!(dst::AbstractVector, src::AbstractVector)
    if dst isa Array
        copyto!(dst, src)
    else
        copyto!(dst, Array(src))
    end
    return dst
end

@inline function _copy_h2d!(dst::AbstractVector, src::AbstractVector)
    if src isa Array
        copyto!(dst, src)
    else
        copyto!(dst, collect(src))
    end
    return dst
end

function proto_project!(
        h::AbstractVector, b::StridedBasisProto, x,
        α::Number = true, β::Number = false
    )
    k = b.k
    length(h) == k || throw(DimensionMismatch("length(h)=$(length(h)) != k=$k"))
    k == 0 && return h
    V = view(b.data, :, 1:k)
    xw = _weighted_vec(b, flatstorage(x))
    if _is_host_array(b.data) == _is_host_array(h)
        mul!(h, V', xw, α, β)
    else
        hdev = view(b.hbuf, 1:k)
        if β == 0
            mul!(hdev, V', xw, α, false)
        else
            _copy_h2d!(hdev, h)
            mul!(hdev, V', xw, α, β)
        end
        _copy_d2h!(h, hdev)
    end
    return h
end

"""
    proto_unproject!(y, b::StridedBasisProto, h, α=true, β=false)

Computes `y = β * y + α * V[:, 1:k] * h` via a single BLAS-2 GEMV (`mul!`).
"""
function proto_unproject!(
        y, b::StridedBasisProto, h::AbstractVector,
        α::Number = true, β::Number = false
    )
    k = b.k
    length(h) == k || throw(DimensionMismatch("length(h)=$(length(h)) != k=$k"))
    yflat = flatstorage(y)
    if k == 0
        if β == 0
            fill!(yflat, zero(eltype(yflat)))
        elseif β != 1
            rmul!(yflat, β)
        end
        return y
    end
    V = view(b.data, :, 1:k)
    if _is_host_array(b.data) == _is_host_array(h)
        mul!(yflat, V, h, α, β)
    else
        hdev = view(b.hbuf, 1:k)
        _copy_h2d!(hdev, h)
        mul!(yflat, V, hdev, α, β)
    end
    return y
end

# CGS (1 pass)
function proto_orthogonalize_cgs!(v, b::StridedBasisProto, h::AbstractVector)
    proto_project!(h, b, v, true, false)
    proto_unproject!(v, b, h, -1, true)
    return v, h
end

# CGS2 (2 passes, zero allocation using preallocated b.hbuf)
function proto_orthogonalize_cgs2!(v, b::StridedBasisProto, h::AbstractVector)
    k = b.k
    length(h) == k || throw(DimensionMismatch())
    k == 0 && return v, h
    V = view(b.data, :, 1:k)
    vflat = flatstorage(v)
    if _is_host_array(b.data) == _is_host_array(h)
        s = view(b.hbuf, 1:k)
        # Pass 1
        mul!(h, V', _weighted_vec(b, vflat), true, false)
        mul!(vflat, V, h, -1, true)
        # Pass 2
        mul!(s, V', _weighted_vec(b, vflat), true, false)
        mul!(vflat, V, s, -1, true)
        h .+= s
    else
        # GPU basis with host h: keep intermediate s on device, only 1 D2H copy at the end
        hdev = view(b.hbuf, 1:k)
        # Pass 1
        mul!(hdev, V', _weighted_vec(b, vflat), true, false)
        mul!(vflat, V, hdev, -1, true)
        _copy_d2h!(h, hdev)
        # Pass 2
        mul!(hdev, V', _weighted_vec(b, vflat), true, false)
        mul!(vflat, V, hdev, -1, true)
        s_host = Array(hdev)
        h .+= s_host
    end
    return v, h
end

# CGS2 when h is already on the same device as b.data (zero-alloc GPU native path)
function proto_orthogonalize_cgs2_dev!(v, b::StridedBasisProto, h::AbstractVector)
    k = b.k
    k == 0 && return v, h
    V = view(b.data, :, 1:k)
    vflat = flatstorage(v)
    s = view(b.hbuf, 1:k)
    mul!(h, V', _weighted_vec(b, vflat), true, false)
    mul!(vflat, V, h, -1, true)
    mul!(s, V', _weighted_vec(b, vflat), true, false)
    mul!(vflat, V, s, -1, true)
    h .+= s
    return v, h
end

# MGS (1 pass) using BLAS-1 dot / axpy! on column views
function proto_orthogonalize_mgs!(v, b::StridedBasisProto, h::AbstractVector)
    k = b.k
    length(h) == k || throw(DimensionMismatch())
    vflat = flatstorage(v)
    if b.weights === nothing
        @inbounds for j in 1:k
            qj = view(b.data, :, j)
            s = dot(qj, vflat)
            axpy!(-s, qj, vflat)
            h[j] = s
        end
    else
        w = b.weights
        wb = b.wbuf
        @inbounds for j in 1:k
            qj = view(b.data, :, j)
            wb .= w .* vflat
            s = dot(qj, wb)
            axpy!(-s, qj, vflat)
            h[j] = s
        end
    end
    return v, h
end

# MGS2 (2 passes)
function proto_orthogonalize_mgs2!(v, b::StridedBasisProto, h::AbstractVector)
    k = b.k
    length(h) == k || throw(DimensionMismatch())
    vflat = flatstorage(v)
    if b.weights === nothing
        @inbounds for j in 1:k
            qj = view(b.data, :, j)
            s = dot(qj, vflat)
            axpy!(-s, qj, vflat)
            h[j] = s
        end
        @inbounds for j in 1:k
            qj = view(b.data, :, j)
            s = dot(qj, vflat)
            axpy!(-s, qj, vflat)
            h[j] += s
        end
    else
        w = b.weights
        wb = b.wbuf
        @inbounds for j in 1:k
            qj = view(b.data, :, j)
            wb .= w .* vflat
            s = dot(qj, wb)
            axpy!(-s, qj, vflat)
            h[j] = s
        end
        @inbounds for j in 1:k
            qj = view(b.data, :, j)
            wb .= w .* vflat
            s = dot(qj, wb)
            axpy!(-s, qj, vflat)
            h[j] += s
        end
    end
    return v, h
end

"""
    proto_basistransform!(b::StridedBasisProto, U::AbstractMatrix)

Compute `V[:, 1:m] = V[:, 1:k] * U` via a single BLAS-3 GEMM into preallocated `b.work`,
then `copyto!` back into `V[:, 1:m]` (zero allocation when `U` is on the same device as `b.data`).
"""
function proto_basistransform!(b::StridedBasisProto, U::AbstractMatrix)
    k, m = size(U)
    k == b.k || throw(DimensionMismatch("size(U,1)=$k != length(b)=$(b.k)"))
    m <= capacity(b) || throw(DimensionMismatch("size(U,2)=$m > capacity=$(capacity(b))"))
    Vsrc = view(b.data, :, 1:k)
    Wdst = view(b.work, :, 1:m)
    if _is_host_array(b.data) == _is_host_array(U)
        mul!(Wdst, Vsrc, U)
    else
        Udev = similar(b.data, eltype(U), k, m)
        copyto!(Udev, U)
        mul!(Wdst, Vsrc, Udev)
    end
    copyto!(view(b.data, :, 1:m), Wdst)
    b.k = m
    return b
end

"""
    proto_rmul_givens!(b::StridedBasisProto, G::Givens)

Apply Givens rotation `G` to columns `G.i1` and `G.i2` of `b.data` in place.
Matches KrylovKit's `rmul!(b::OrthonormalBasis, G::Givens)` convention:
    q1' = c * q1 - conj(s) * q2
    q2' = s * q1 + c * q2
"""
function proto_rmul_givens!(b::StridedBasisProto, G::Givens)
    q1 = view(b.data, :, G.i1)
    q2 = view(b.data, :, G.i2)
    c = G.c
    s = G.s
    if b.data isa Array
        _givens_cols_cpu!(q1, q2, c, s)
    else
        # GPU-safe fused broadcast using b.wbuf or b.work[:, end] scratch column
        tmp = view(b.work, :, size(b.work, 2))
        @. tmp = c * q1 - conj(s) * q2
        @. q2 = s * q1 + c * q2
        copyto!(q1, tmp)
    end
    return b
end

@fastmath function _givens_cols_cpu!(q1::AbstractVector, q2::AbstractVector, c, s)
    cs = conj(s)
    @inbounds @simd for i in eachindex(q1, q2)
        a = q1[i]
        b = q2[i]
        q1[i] = c * a - cs * b
        q2[i] = s * a + c * b
    end
    return nothing
end

# ==============================================================================
# Helper: Norm using flatstorage + optional weights
# ==============================================================================

function proto_norm(b::StridedBasisProto, x)
    xflat = flatstorage(x)
    if b.weights === nothing
        return norm(xflat)
    else
        b.wbuf .= b.weights .* xflat
        return sqrt(real(dot(xflat, b.wbuf)))
    end
end

# ==============================================================================
# TensorMap space builders targeting total flat dimension ~ n
# ==============================================================================

"""
    make_trivial_space(n::Int) -> TensorMapSpace

Trivial (no symmetry) TensorMap with flat storage length `n`.
Uses a 2-leg space `ℂ^m ← ℂ^p` with `m * p ≈ n` (or `ℂ^n ← ℂ^1` for exact `n`).
"""
function make_trivial_space(n::Int)
    return ℂ^n ← ℂ^1
end

"""
    make_u1_ac_space(target_n::Int; n_sectors::Int = 30) -> TensorMapSpace

Build an MPS-like `AC` TensorMap space `V_L ⊗ V_phys ← V_R` with `U1Irrep` symmetry
having `~n_sectors` sectors in `V_L` and `V_R` and total flat length `length(t.data)`
close to `target_n`.
"""
function make_u1_ac_space(target_n::Int; n_sectors::Int = 30)
    # Physical space: spin-1/2 or spin-1 style 2-state U(1) space: charges 0 and 1
    Vphys = U1Space(0 => 1, 1 => 1)
    # Virtual space: n_sectors consecutive integer charges centered at 0
    half = div(n_sectors, 2)
    qs = (-half):(half - 1)
    # Approximate total flat dim: sum_q (d_q + d_{q-1}) * d_q ≈ 2 * n_sectors * d^2
    # Choose uniform bond dim per sector so 2 * n_sectors * d^2 ≈ target_n
    d = max(1, round(Int, sqrt(target_n / (2 * length(qs)))))
    Vvirt = U1Space(q => d for q in qs)
    sp = Vvirt ⊗ Vphys ← Vvirt
    return sp
end

"""
    make_su2_ac_space(target_n::Int; n_sectors::Int = 10) -> TensorMapSpace

Build an MPS-like `AC` TensorMap space `V_L ⊗ V_phys ← V_R` with `SU2Irrep` symmetry
(non-abelian, so `dim(c) = 2j + 1 > 1` for `j > 0`) and total flat length close to `target_n`.
"""
function make_su2_ac_space(target_n::Int; n_sectors::Int = 10)
    # Physical space: spin-1/2 (j = 1/2)
    Vphys = SU2Space(1//2 => 1)
    # Virtual space: integer + half-integer spins 0, 1/2, 1, ..., (n_sectors-1)/2
    js = [j // 2 for j in 0:(n_sectors - 1)]
    # Probe with d=1 to get exact quadratic scaling factor
    V1 = SU2Space(j => 1 for j in js)
    sp1 = V1 ⊗ Vphys ← V1
    n1 = length(zeros(Float64, sp1).data)
    d = max(1, round(Int, sqrt(target_n / max(n1, 1))))
    Vvirt = SU2Space(j => d for j in js)
    return Vvirt ⊗ Vphys ← Vvirt
end

# ==============================================================================
# Build matched OrthonormalBasis & StridedBasisProto (guaranteed orthonormal)
# ==============================================================================

function make_matched_bases(proto::T, k::Int, kmax::Int; rng = MersenneTwister(42)) where {T}
    sb = StridedBasisProto(proto, kmax)
    ob = KrylovKit.OrthonormalBasis{T}()
    sizehint!(ob, kmax)

    # Fast orthonormal basis generation: fill columns in sb and orthonormalize via BLAS-2 CGS2
    # (identical mathematical orthonormal basis, 20x faster setup at k=100, n>=1e6).
    h_tmp = similar(sb.hbuf, k)
    for j in 1:k
        v = _rand_like(rng, proto)
        if j > 1
            proto_orthogonalize_cgs2_dev!(v, sb, view(h_tmp, 1:(j - 1)))
        end
        β = proto_norm(sb, v)
        v = scale!!(v, inv(β))
        push!(ob, v)
        push!(sb, v)
    end
    return ob, sb
end

function _rand_like(rng::AbstractRNG, proto::Vector{E}) where {E}
    return randn(rng, E, length(proto))
end
function _rand_like(rng::AbstractRNG, proto::TensorMap)
    t = similar(proto)
    if t.data isa Vector
        randn!(rng, t.data)
    else
        host = randn(rng, eltype(t.data), length(t.data))
        copyto!(t.data, host)
    end
    return t
end

# Orthonormality error ||V'V - I||_F
function orthonormality_error(b::StridedBasisProto)
    k = b.k
    V = view(b.data, :, 1:k)
    if b.weights === nothing
        G = Array(V' * V)
    else
        W = b.weights
        # Weighted Gram matrix: V' * (W .* V)
        WV = W .* V
        G = Array(V' * WV)
    end
    return norm(G - I)
end

function orthonormality_error(b::KrylovKit.OrthonormalBasis)
    k = length(b)
    E = scalartype(first(b))
    # For large bases, use Hermitian symmetry (half the calls) and skip if k > 30
    # (sb's BLAS-3 Gram matrix already verifies ||V'V - I||_F for all k).
    if k > 30
        return NaN
    end
    G = Matrix{E}(undef, k, k)
    for j in 1:k
        G[j, j] = inner(b[j], b[j])
        for i in 1:(j - 1)
            val = inner(b[i], b[j])
            G[i, j] = val
            G[j, i] = conj(val)
        end
    end
    return norm(G - I)
end

# ==============================================================================
# Runtime verification of TensorKit SubArray aliasing bug vs Memory-wrap fix
# ==============================================================================

"""
    verify_tensormap_column_wrapping(; gpu::Bool = false)

Demonstrates:
1. On CPU, wrapping `TensorMap(view(M, :, 2), sp)` exhibits TensorKit's `StridedSubblocks`
   SubArray-offset drop bug during `permute`: the permuted tensor silently reads column 1
   instead of column 2!
2. Wrapping via `_col_vector_alias(M, 2)` (`Base.wrap(Array, unsafe_wrap(Memory{T}, ...), (n,))`)
   has zero offset and produces exact `permute` and `inner` results matching a standalone copy.
3. On GPU (`CuMatrix`), `view(M, :, 2)` yields a `CuVector` with an offset `CuPtr` (offset 0
   in Julia indexing); verifies `permute` and `inner` on column 2 match a standalone copy.
"""
function verify_tensormap_column_wrapping(M::AbstractMatrix{E}, sp::TensorMapSpace) where {E}
    n = size(M, 1)
    @assert size(M, 2) >= 2
    ref1 = TensorMap(copy(view(M, :, 1)), sp)
    ref2 = TensorMap(copy(view(M, :, 2)), sp)
    # Permute (1, 2) <- (3,) to (2, 3) <- (1,) for a 3-leg AC tensor (N1=2, N2=1)
    p = ((2, 3), (1,))
    ref1_p = TensorKit.permute(ref1, p)
    ref2_p = TensorKit.permute(ref2, p)

    # Check Memory-wrap / GPU-view alias
    col2_safe = _col_vector_alias(M, 2)
    tm2_safe = TensorMap(col2_safe, sp)
    tm2_safe_p = GC.@preserve M TensorKit.permute(tm2_safe, p)
    err_safe_perm = norm(Array(tm2_safe_p.data) - Array(ref2_p.data)) / max(norm(Array(ref2_p.data)), eps(real(E)))
    err_safe_inner = abs(inner(tm2_safe, ref2) - inner(ref2, ref2)) / max(abs(inner(ref2, ref2)), eps(real(E)))

    subarray_rejected_by_type = false
    subarray_bug_observed = false
    err_subarray_vs_col1 = NaN
    err_subarray_vs_col2 = NaN
    if M isa Matrix
        vcol = view(M, :, 2)
        try
            S = spacetype(sp)
            N1 = numout(sp)
            N2 = numin(sp)
            tm2_view = TensorMap{E, S, N1, N2, typeof(vcol)}(vcol, sp)
            tm2_view_p = TensorKit.permute(tm2_view, p)
            err_subarray_vs_col1 = norm(tm2_view_p.data - ref1_p.data) / max(norm(ref1_p.data), eps(real(E)))
            err_subarray_vs_col2 = norm(tm2_view_p.data - ref2_p.data) / max(norm(ref2_p.data), eps(real(E)))
            subarray_bug_observed = (err_subarray_vs_col1 < 1e-12 && err_subarray_vs_col2 > 1e-2)
        catch e
            subarray_rejected_by_type = e isa TypeError || e isa MethodError
        end
    end
    return (;
        subarray_rejected_by_type,
        subarray_bug_observed,
        err_subarray_vs_col1,
        err_subarray_vs_col2,
        err_safe_perm,
        err_safe_inner,
    )
end
