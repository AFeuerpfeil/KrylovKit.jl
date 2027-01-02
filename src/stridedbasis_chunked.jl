# Chunked storage & bounded-scratch transform helpers for `StridedBasis`.
# Split from `src/stridedbasis.jl` (zero behavior change).

function _chunked_strided_basis(
        data0::M, maxdim::Int, proto::P,
        weights::W, chunk_cols::Int;
        hbuf::Union{Nothing, AbstractVector{S}} = nothing,
    ) where {
        S <: Number, M <: AbstractMatrix{S}, P,
        W <: Union{Nothing, AbstractVector{<:Real}},
    }
    maxdim >= 0 || throw(ArgumentError("maxdim = $maxdim must be >= 0"))
    chunk_cols > 0 || throw(ArgumentError("chunk_cols = $chunk_cols must be > 0"))
    w = _normalize_weights(data0, weights)
    if hbuf === nothing
        hbuf_val = Vector{S}(undef, maxdim)
    else
        length(hbuf) == maxdim || throw(DimensionMismatch("length(hbuf) = $(length(hbuf)) != maxdim = $maxdim"))
        hbuf_val = hbuf
    end
    T = typeof(proto)
    colvecs = Vector{T}(undef, 0)
    chunks = Vector{M}(undef, 0)
    if maxdim > 0
        sizehint!(colvecs, maxdim)
        sizehint!(chunks, cld(maxdim, chunk_cols))
    end
    B = typeof(similar(data0, S, 0))
    return StridedBasis{T, S, M, P, typeof(w), typeof(hbuf_val), B}(
        data0, 0, maxdim, proto, colvecs, w, hbuf_val, nothing, nothing, nothing, nothing, nothing,
        chunk_cols, chunks, nothing
    )
end

@inline _is_chunked(b::StridedBasis) = b.chunk_cols > 0

@inline function _col_chunk_and_loc(b::StridedBasis{<:Any, <:Any, M}, i::Int) where {M}
    if b.chunk_cols > 0
        q, r = divrem(i - 1, b.chunk_cols)
        return (@inbounds b.chunks[q + 1])::M, r + 1
    end
    return b.data, i
end

@noinline function _grow_chunks!(b::StridedBasis{T, S, M}, target_ci::Int) where {T, S, M}
    c = b.chunk_cols
    while length(b.chunks) < target_ci
        next_ci = length(b.chunks) + 1
        col_lo = (next_ci - 1) * c + 1
        c_len = min(c, b.maxdim - col_lo + 1)
        ch = flatalloc(b.proto, c_len)::M
        if b.weights !== nothing
            fill!(ch, zero(S))
        end
        push!(b.chunks, ch)
        n = size(ch, 1)
        @inbounds for j in 1:c_len
            col = _column_view(ch, j, n)
            cv = wrapflat(b.proto, col)
            _release_derived!(cv, col)
            push!(b.colvecs, cv)
        end
    end
    return nothing
end

@inline function _ensure_chunk!(b::StridedBasis{<:Any, <:Any, M}, ci::Int) where {M}
    ci > length(b.chunks) && _grow_chunks!(b, ci)
    return (@inbounds b.chunks[ci])::M
end

@inline function _ensure_col_chunk_and_loc!(b::StridedBasis{<:Any, <:Any, M}, i::Int) where {M}
    if b.chunk_cols > 0
        q, r = divrem(i - 1, b.chunk_cols)
        return _ensure_chunk!(b, q + 1), r + 1
    end
    return b.data, i
end

@inline function _chunk_segment(c::Int, ci::Int, ch_cols::Int, r_lo::Int, r_hi::Int)
    g_lo = (ci - 1) * c + 1
    seg_lo = max(r_lo, g_lo)
    seg_hi = min(r_hi, g_lo + ch_cols - 1)
    return (seg_lo - g_lo + 1):(seg_hi - g_lo + 1), (seg_lo - r_lo + 1):(seg_hi - r_lo + 1)
end

function _project_chunked!(
        y_dev::AbstractVector{S}, b::StridedBasis{<:Any, S}, xw::AbstractVector,
        a::S, βs, r_lo::Int, r_hi::Int
    ) where {S}
    c = b.chunk_cols
    ci_lo = fld(r_lo - 1, c) + 1
    ci_hi = fld(r_hi - 1, c) + 1
    for ci in ci_lo:ci_hi
        ch = @inbounds b.chunks[ci]
        loc_r, out_r = _chunk_segment(c, ci, size(ch, 2), r_lo, r_hi)
        Vc = view(ch, :, loc_r)
        yc = view(y_dev, out_r)
        mul!(yc, Vc', xw, a, βs)
        _release_derived!(y_dev, yc)
        _release_derived!(ch, Vc)
    end
    return y_dev
end

function _unproject_chunked!(
        fy::AbstractVector{S}, b::StridedBasis{<:Any, S}, x_dev::AbstractVector{S},
        a::S, βs, r_lo::Int, r_hi::Int
    ) where {S}
    c = b.chunk_cols
    ci_lo = fld(r_lo - 1, c) + 1
    ci_hi = fld(r_hi - 1, c) + 1
    for ci in ci_lo:ci_hi
        ch = @inbounds b.chunks[ci]
        loc_r, out_r = _chunk_segment(c, ci, size(ch, 2), r_lo, r_hi)
        Vc = view(ch, :, loc_r)
        xc = view(x_dev, out_r)
        β_cur = (ci == ci_lo) ? βs : one(S)
        mul!(fy, Vc, xc, a, β_cur)
        _release_derived!(x_dev, xc)
        _release_derived!(ch, Vc)
    end
    return fy
end

@inline function _ensure_cscratch!(b::StridedBasis{<:Any, S}) where {S}
    cs = b.cscratch
    if cs === nothing
        cs = _ChunkedTransformScratch{S}(b.maxdim, b.chunk_cols)
        b.cscratch = cs
    end
    return cs::_ChunkedTransformScratch{S}
end

function _upload_small_mat!(dUbuf::AbstractMatrix{S}, H_raw::Matrix{S}, r::Int, c::Int) where {S}
    vdU = vec(dUbuf)
    vdUv = view(vdU, 1:(r * c))
    dM = reshape(vdUv, r, c)
    copyto!(dM, 1, H_raw, 1, r * c)
    return dM, vdU, vdUv
end

function _release_small_mat!(dUbuf, dM, vdU, vdUv)
    _release_derived!(vdUv, dM)
    _release_derived!(vdU, vdUv)
    _release_derived!(dUbuf, vdU)
    return nothing
end

# Bounded-scratch in-place `V[:, 1:n] <- V[:, 1:m] * U` (`n <= m == b.k`) for chunked
# `StridedBasis` using only one chunk-sized scratch buffer `b.buf` (`n_rows × c`).
# Factors `U = Q * [R; 0]` on host via `LAPACK.geqrf!`, applies `Q` via panel-blocked
# Householder (forward columnwise compact WY `Tpanel`, panel width `p <= c`) and then
# `R` (upper triangular) in reverse chunk order.
function _basistransform_chunked!(b::StridedBasis{<:Any, S, M}, U::AbstractMatrix) where {S, M}
    m, n = size(U)
    c = b.chunk_cols
    is_dev = _is_device_matrix(b.data)
    if m <= c
        # All active columns reside in chunk 1: single GEMM into the 1-chunk scratch `buf`.
        ch = @inbounds b.chunks[1]
        buf = _ensure_buf!(b)
        Vsrc = view(ch, :, 1:m)
        Bdst = view(buf, :, 1:n)
        if eltype(U) !== S || (is_dev && !_is_device_matrix(U))
            dUbuf = _ensure_dUbuf!(b)
            if is_dev
                vdU = vec(dUbuf)
                vdUv = view(vdU, 1:(m * n))
                Us = reshape(vdUv, m, n)
                if !_is_device_matrix(U)
                    _copy_host_mat_to_dev!(Us, U, _ensure_hUbuf!(b))
                else
                    Us .= U
                end
                mul!(Bdst, Vsrc, Us)
                _release_small_mat!(dUbuf, Us, vdU, vdUv)
            else
                Us = view(dUbuf, 1:m, 1:n)
                @inbounds for j in 1:n, i in 1:m
                    Us[i, j] = convert(S, U[i, j])
                end
                mul!(Bdst, Vsrc, Us)
                _release_derived!(dUbuf, Us)
            end
        else
            mul!(Bdst, Vsrc, U)
        end
        Vdst = view(ch, :, 1:n)
        copyto!(Vdst, Bdst)
        _release_derived!(ch, Vdst)
        _release_derived!(buf, Bdst)
        _release_derived!(ch, Vsrc)
        return b
    end
    if !(S <: LinearAlgebra.BlasFloat)
        return _generic_basistransform!(b, U)
    end
    cs = _ensure_cscratch!(b)
    Fmat = reshape(view(vec(cs.Fmat), 1:(m * n)), m, n)
    tau = view(cs.tau, 1:n)
    dUbuf = is_dev ? _ensure_dUbuf!(b) : nothing
    if _is_device_matrix(U)
        if eltype(U) === S && U isa DenseMatrix
            copyto!(cs.Fmat, 1, U, 1, m * n)
        elseif is_dev
            vdU = vec(dUbuf::M)
            vdUv = view(vdU, 1:(m * n))
            Us = reshape(vdUv, m, n)
            Us .= U
            copyto!(cs.Fmat, 1, vdUv, 1, m * n)
            _release_small_mat!(dUbuf, Us, vdU, vdUv)
        else
            Uh = Array(U)
            @inbounds for j in 1:n, i in 1:m
                Fmat[i, j] = convert(S, Uh[i, j])
            end
        end
    else
        @inbounds for j in 1:n, i in 1:m
            Fmat[i, j] = convert(S, U[i, j])
        end
    end
    LinearAlgebra.LAPACK.geqrf!(Fmat, tau)
    buf = _ensure_buf!(b)

    # Step 1: apply Q = H_1 ... H_n on the right in panels of width p <= c.
    # For each panel j0:j1, H_{j0}...H_{j1} = I - Vpanel * Tpanel * Vpanel'.
    # Thus V[:, j0:m] <- V[:, j0:m] - (V[:, j0:m] * Vpanel) * (Tpanel * Vpanel').
    j0 = 1
    while j0 <= n
        j1 = min(j0 + c - 1, n)
        p = j1 - j0 + 1
        tau_sub = view(tau, j0:j1)
        if !all(iszero, tau_sub)
            len = m - j0 + 1
            Vpanel = reshape(view(vec(cs.Vpanel), 1:(len * p)), len, p)
            fill!(Vpanel, zero(S))
            @inbounds for jj in 1:p
                Vpanel[jj, jj] = one(S)
                for ii in (jj + 1):len
                    Vpanel[ii, jj] = Fmat[j0 + ii - 1, j0 + jj - 1]
                end
            end
            Tpanel = reshape(view(vec(cs.Tpanel), 1:(p * p)), p, p)
            fill!(Tpanel, zero(S))
            @inbounds for jj in 1:p
                tj = tau_sub[jj]
                Tpanel[jj, jj] = tj
                if !iszero(tj) && jj > 1
                    # Forward columnwise compact WY: T[1:jj-1, jj] = -tj * T[1:jj-1, 1:jj-1] * (V[:, 1:jj-1]' * V[:, jj])
                    for ii in 1:(jj - 1)
                        acc = zero(S)
                        for rr in jj:len
                            acc += conj(Vpanel[rr, ii]) * Vpanel[rr, jj]
                        end
                        Tpanel[ii, jj] = -tj * acc
                    end
                    for ii in 1:(jj - 1)
                        s_acc = Tpanel[ii, ii] * Tpanel[ii, jj]
                        for kk in (ii + 1):(jj - 1)
                            s_acc += Tpanel[ii, kk] * Tpanel[kk, jj]
                        end
                        Tpanel[ii, jj] = s_acc
                    end
                end
            end
            TVh = reshape(view(vec(cs.TVh), 1:(p * len)), p, len)
            mul!(TVh, LinearAlgebra.UpperTriangular(Tpanel), Vpanel')
            W = view(buf, :, 1:p)
            ci_lo = fld(j0 - 1, c) + 1
            ci_hi = fld(m - 1, c) + 1
            if is_dev
                dVp, vdU1, vdUv1 = _upload_small_mat!(dUbuf::M, cs.Vpanel, len, p)
                for ci in ci_lo:ci_hi
                    ch = @inbounds b.chunks[ci]
                    loc_r, out_r = _chunk_segment(c, ci, size(ch, 2), j0, m)
                    Vc = view(ch, :, loc_r)
                    Vp_c = view(dVp, out_r, :)
                    mul!(W, Vc, Vp_c, one(S), ci == ci_lo ? false : one(S))
                    _release_derived!(dVp, Vp_c)
                    _release_derived!(ch, Vc)
                end
                _release_small_mat!(dUbuf, dVp, vdU1, vdUv1)
                dTVh, vdU2, vdUv2 = _upload_small_mat!(dUbuf::M, cs.TVh, p, len)
                for ci in ci_lo:ci_hi
                    ch = @inbounds b.chunks[ci]
                    loc_r, out_r = _chunk_segment(c, ci, size(ch, 2), j0, m)
                    Vc = view(ch, :, loc_r)
                    TVh_c = view(dTVh, :, out_r)
                    mul!(Vc, W, TVh_c, -one(S), one(S))
                    _release_derived!(dTVh, TVh_c)
                    _release_derived!(ch, Vc)
                end
                _release_small_mat!(dUbuf, dTVh, vdU2, vdUv2)
            else
                for ci in ci_lo:ci_hi
                    ch = @inbounds b.chunks[ci]
                    loc_r, out_r = _chunk_segment(c, ci, size(ch, 2), j0, m)
                    Vc = view(ch, :, loc_r)
                    mul!(W, Vc, view(Vpanel, out_r, :), one(S), ci == ci_lo ? false : one(S))
                    _release_derived!(ch, Vc)
                end
                for ci in ci_lo:ci_hi
                    ch = @inbounds b.chunks[ci]
                    loc_r, out_r = _chunk_segment(c, ci, size(ch, 2), j0, m)
                    Vc = view(ch, :, loc_r)
                    mul!(Vc, W, view(TVh, :, out_r), -one(S), one(S))
                    _release_derived!(ch, Vc)
                end
            end
            _release_derived!(buf, W)
        end
        j0 = j1 + 1
    end

    # Step 2: apply upper-triangular R = triu(Fmat[1:n, 1:n]) in reverse chunk order.
    Rmat = reshape(view(vec(cs.Rmat), 1:(n * n)), n, n)
    @inbounds for j in 1:n
        for i in 1:j
            Rmat[i, j] = Fmat[i, j]
        end
        for i in (j + 1):n
            Rmat[i, j] = zero(S)
        end
    end
    ci_max = fld(n - 1, c) + 1
    if is_dev
        dR, vdUr, vdUvr = _upload_small_mat!(dUbuf::M, cs.Rmat, n, n)
        for ci_out in ci_max:-1:1
            ch_out = @inbounds b.chunks[ci_out]
            out_glo = (ci_out - 1) * c + 1
            out_ghi = min(n, out_glo + size(ch_out, 2) - 1)
            w_out = out_ghi - out_glo + 1
            W = view(buf, :, 1:w_out)
            for ci_in in 1:ci_out
                ch_in = @inbounds b.chunks[ci_in]
                in_glo = (ci_in - 1) * c + 1
                in_ghi = min(out_ghi, in_glo + size(ch_in, 2) - 1)
                w_in = in_ghi - in_glo + 1
                Vin = view(ch_in, :, 1:w_in)
                Rblk = view(dR, in_glo:in_ghi, out_glo:out_ghi)
                mul!(W, Vin, Rblk, one(S), ci_in == 1 ? false : one(S))
                _release_derived!(dR, Rblk)
                _release_derived!(ch_in, Vin)
            end
            Vout = view(ch_out, :, 1:w_out)
            copyto!(Vout, W)
            _release_derived!(ch_out, Vout)
            _release_derived!(buf, W)
        end
        _release_small_mat!(dUbuf, dR, vdUr, vdUvr)
    else
        for ci_out in ci_max:-1:1
            ch_out = @inbounds b.chunks[ci_out]
            out_glo = (ci_out - 1) * c + 1
            out_ghi = min(n, out_glo + size(ch_out, 2) - 1)
            w_out = out_ghi - out_glo + 1
            W = view(buf, :, 1:w_out)
            for ci_in in 1:ci_out
                ch_in = @inbounds b.chunks[ci_in]
                in_glo = (ci_in - 1) * c + 1
                in_ghi = min(out_ghi, in_glo + size(ch_in, 2) - 1)
                w_in = in_ghi - in_glo + 1
                Vin = view(ch_in, :, 1:w_in)
                Rblk = view(Rmat, in_glo:in_ghi, out_glo:out_ghi)
                mul!(W, Vin, Rblk, one(S), ci_in == 1 ? false : one(S))
                _release_derived!(ch_in, Vin)
            end
            Vout = view(ch_out, :, 1:w_out)
            copyto!(Vout, W)
            _release_derived!(ch_out, Vout)
            _release_derived!(buf, W)
        end
    end
    return b
end

