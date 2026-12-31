function linsolve(operator, b, x₀, alg::GMRES, a₀::Number = 0, a₁::Number = 1; alg_rrule = alg)
    deflationdim = alg.deflationdim
    name = deflationdim > 0 ? "GMRES-DR" : "GMRES"

    # Initial function operation and division defines number type
    y₀ = apply(operator, x₀)
    T = typeof(inner(b, y₀) / norm(b) * one(a₀) * one(a₁))
    α₀ = convert(T, a₀)::T
    α₁ = convert(T, a₁)::T
    # Continue computing r = b - a₀ * x₀ - a₁ * operator(x₀)
    r = scale(b, one(T))
    r = iszero(α₀) ? r : add!!(r, x₀, -α₀)
    r_new = add!!(r, y₀, -α₁)
    _release_if_unaliased!(r, (r_new, b, x₀))
    _release_if_unaliased!(y₀, (r_new, b, x₀))
    r = r_new
    if typeof(x₀) === typeof(r)
        Sr = _unique_scalartype(typeof(r))
        x = scale(x₀, Sr === nothing ? one(T) : one(Sr))
    else
        x = scale!!(zerovector(r), x₀, 1)
    end
    β = norm(r)
    S = typeof(β)

    # Algorithm parameters
    maxiter = alg.maxiter
    krylovdim = alg.krylovdim
    tol::S = alg.tol

    # Check for early return
    if β < tol
        if alg.verbosity >= STARTSTOP_LEVEL
            @info """$name linsolve converged without any iterations:
            * norm of residual = $(normres2string(β))
            * number of operations = 1"""
        end
        return (x, ConvergenceInfo(1, r, β, 0, 1))
    elseif alg.verbosity >= STARTSTOP_LEVEL
        @info "$name linsolve starts with norm of residual = $(normres2string(β))"
    end

    # Initialize data structures
    y = Vector{T}(undef, krylovdim + 1)
    gs = Vector{Givens{T}}(undef, krylovdim)
    R = fill(zero(T), (krylovdim, krylovdim))
    numiter = 0
    numops = 1 # operator has been applied once to determine T and r

    iter = ArnoldiIterator(operator, r, alg.orth; basis = alg.basis, maxdim = krylovdim + 1)
    fact = initialize(iter; verbosity = SILENT_LEVEL)
    sizehint!(fact, alg.krylovdim + 1)
    numops += 1 # start applies operator once
    y[1] = β
    y[2] = zero(T)

    # Solve-local vector recycling pool (never increases GPU peak memory):
    # - When `operator` supports in-place apply, pool up to `krylovdim` (`krylovdim + 1` for
    #   GMRES-DR) vectors on OrthonormalBasis or 1 vector on copy-in bases (StridedBasis).
    # - When `operator` allocates its own output, leave `pool = nothing` on reclaimable
    #   storage (GPU) so dead vectors return to the mempool immediately; on CPU only pool
    #   `deflationdim + 1` vectors for GMRES-DR `basistransform!` scratch.
    V0 = basis(fact)
    VT = eltype(V0)
    inplace_op = _supports_inplace_apply(operator, r)
    is_gpu_like = _releases_storage(r)
    if inplace_op && maxiter > 1
        pool_cap = V0 isa OrthonormalBasis ? (deflationdim > 0 ? krylovdim + 1 : krylovdim) : 1
        pool = sizehint!(Vector{VT}(), pool_cap)
    elseif inplace_op && copies_on_push(typeof(V0))
        pool_cap = 1
        pool = sizehint!(Vector{VT}(), 1)
    elseif !is_gpu_like && deflationdim > 0 && maxiter > 1 && V0 isa OrthonormalBasis
        pool_cap = deflationdim + 1
        pool = sizehint!(Vector{VT}(), pool_cap)
    else
        pool_cap = 0
        pool = nothing
    end

    # Track whether `fact` was already released on a normal exit; on exception `finally`
    # releases `fact` while preserving caller-owned `x₀` and `b`.
    ok = false
    fact_ref = Ref(fact)
    fact_released_ref = Ref(false)
    local x, r, β, converged, numiter, numops, r_released
    try
        x, r, β, converged, numiter, numops, r_released = _gmres_loop!(
            operator, b, x₀, alg, name, deflationdim, α₀, α₁, T, r, x, β, tol,
            krylovdim, maxiter, y, gs, R, iter, fact, fact_ref, fact_released_ref,
            numiter, numops, is_gpu_like, pool, pool_cap
        )
        ok = true
    finally
        _pool_drain!(pool)
        if !ok && !fact_released_ref[]
            _release_gmres_fact!(fact_ref[], nothing, nothing, x₀, b)
        end
    end
    if !fact_released_ref[]
        _release_gmres_fact!(fact_ref[], x, r_released ? nothing : r, x₀, b)
    end
    return (x, ConvergenceInfo(converged, r, β, numiter, numops))
end

function _gmres_loop!(
        operator, b, x₀, alg::GMRES, name::String, deflationdim::Int, α₀, α₁, ::Type{T},
        r, x, β, tol, krylovdim::Int, maxiter::Int, y, gs, R, iter, fact::F,
        fact_ref::Base.RefValue{F}, fact_released_ref::Base.RefValue{Bool},
        numiter::Int, numops::Int, is_gpu_like::Bool, pool, pool_cap::Int
    ) where {T, F}
    fact_released = false
    r_released = false
    converged = 0
    S = typeof(β)
    while true # restart loop
        # Release the idle outer residual `r` during the inner Arnoldi loop when its
        # storage is actually reclaimable and it is not aliased with caller inputs, `x`,
        # or `fact`. It will be reallocated on demand after the loop.
        # Note: `iter` retains a reference to `r` only until the next restart constructs
        # a new `ArnoldiIterator`; `expand!` never reads `iter.x₀` (only checks `r !== iter.x₀`).
        if !r_released && _releases_storage(r) &&
                r !== x₀ && r !== b && r !== x &&
                !_basis_contains_ref(fact.V, r) && r !== fact.r
            if copies_on_push(typeof(fact.V)) && r === iter.x₀
                release!(r)
            else
                _pool_release!(pool, r, pool_cap)
            end
            r_released = true
        end
        numiter += 1
        # QR of the starting Hessenberg matrix; y[1:(k + 1)] holds the residual in the basis
        # extended with residual(fact) / normres(fact)
        k = length(fact)
        H = rayleighquotient(fact)
        for j in 1:k
            _gmres_hessenbergcolumn!(R, gs, H, j, α₀, α₁)
            hj = j < k ? H[j + 1, j] : normres(fact)
            gs[j], R[j, j] = givens(R[j, j], α₁ * hj, j, j + 1)
            lmul!(gs[j], y)
        end
        β = convert(S, abs(y[k + 1]))

        while (!iszero(R[k, k]) && β > tol && length(fact) < krylovdim) # inner arnoldi loop
            if alg.verbosity >= EACHITERATION_LEVEL
                @info "$name linsolve in iteration $numiter; step $k: normres = $(normres2string(β))"
            end
            fact = expand!(iter, fact; verbosity = SILENT_LEVEL, pool = pool, pool_cap = pool_cap)
            numops += 1 # expand! applies the operator once
            k = length(fact)
            H = rayleighquotient(fact)
            _gmres_hessenbergcolumn!(R, gs, H, k, α₀, α₁)

            # Compute new Givens rotations for final row and also apply to right hand side
            if hypot(R[k, k], α₁ * normres(fact)) < tol
                if alg.verbosity >= WARN_LEVEL
                    @warn "$name linsolve in iteration $numiter; step $k: linear operator is singular in Krylov subspace"
                end
                # rotate all the weight into y[k + 1]
                gs[k], y[k + 1] = givens(zero(T), y[k], k + 1, k)
                y[k] = zero(T)
                R[k, k] = zero(T)
            else
                gs[k], R[k, k] = givens(R[k, k], α₁ * normres(fact), k, k + 1)
                y[k + 1] = zero(T)
                lmul!(gs[k], y)
            end

            # New error
            β = convert(S, abs(y[k + 1]))
        end

        # Solve upper triangular system
        if iszero(R[k, k]) && iszero(y[k])
            ldiv!(UpperTriangular(R), y, 1:(k - 1))
        else
            ldiv!(UpperTriangular(R), y, 1:k)
        end

        # Update x
        V = basis(fact)
        x_new = unproject!!(x, V, view(y, 1:k), 1, 1)
        if r_released
            _release_if_unaliased!(x, (x_new, x₀, b))
        else
            _release_if_unaliased!(x, (x_new, x₀, b, r))
        end
        x = x_new

        kept = 0 # length of the factorization kept by a deflated restart
        if β > tol && numiter < maxiter
            if deflationdim > 0 && k == krylovdim && !iszero(R[k, k])
                kept = _gmresdr_deflate!(fact, y, gs, α₀, α₁, deflationdim, pool, pool_cap)
            end
            if kept == 0
                # Recompute residual without reevaluating operator
                w = residual(fact)
                pushscaled!!(V, w, 1 / normres(fact))
                if is_gpu_like && V isa OrthonormalBasis && !(V isa OrthonormalBasis{<:Array}) && k >= 1
                    _rmul_givens_chain!(V, gs, k, pool, pool_cap, w)
                elseif V isa OrthonormalBasis && !(V isa OrthonormalBasis{<:Array})
                    for i in 1:k
                        G = gs[i]'
                        q1, q2 = V.basis[G.i1], V.basis[G.i2]
                        q1′ = add(q1, q2, -conj(G.s), G.c)
                        q2′ = add!!(q2, q1, G.s, G.c)
                        V.basis[G.i1] = q1′
                        V.basis[G.i2] = q2′
                        q1 !== q1′ && q1 !== w && release!(q1)
                        q2 !== q2′ && q2 !== w && release!(q2)
                    end
                else
                    for i in 1:k
                        rmul!(V, gs[i]')
                    end
                end
                if r_released
                    vk1 = V[k + 1]
                    slot = _pop_gmres_restart_scratch!(pool, V, (vk1, residual(fact), b, x₀, x))
                    if slot !== nothing
                        r_new = scale!!(slot, vk1, y[k + 1])
                        r_new !== slot && _pool_release!(pool, slot, pool_cap)
                        r = r_new
                    else
                        r = scale(vk1, y[k + 1])
                    end
                    r_released = false
                else
                    r_old = r
                    r_new = scale!!(r, V[k + 1], y[k + 1])
                    if r_old !== r_new && r_old !== b && r_old !== x₀ && r_old !== x &&
                            !_basis_contains_ref(V, r_old) && r_old !== residual(fact)
                        _pool_release!(pool, r_old, pool_cap)
                    end
                    r = r_new
                end
            end
        else
            # Recompute residual and its norm explicitly, to ensure that no
            # numerical errors have accumulated
            if r_released
                slot = _pop_gmres_exit_scratch!(pool, V, (residual(fact), b, x₀, x))
                if slot !== nothing
                    r_tmp = scale!!(slot, b, one(T))
                    r_tmp !== slot && _pool_release!(pool, slot, pool_cap)
                else
                    r_tmp = scale(b, one(T))
                end
                r = r_tmp
                r_released = false
            else
                r_old = r
                r_tmp = scale!!(r, b, 1)
                if r_old !== r_tmp && r_old !== b && r_old !== x₀ && r_old !== x &&
                        !_basis_contains_ref(V, r_old) && r_old !== residual(fact)
                    release!(r_old)
                end
                r = r_tmp
            end
            # Release basis and `fact.r` before explicit residual recomputation so
            # `Ax = apply(operator, x, α₀, α₁)` does not overlap with the full basis.
            _release_gmres_fact!(fact, x, r_tmp, x₀, b)
            _pool_drain!(pool)
            fact_released = true
            fact_released_ref[] = true
            Ax = apply(operator, x, α₀, α₁)
            r_new = add!!(r_tmp, Ax, -1)
            _release_if_unaliased!(Ax, (r_new, x, b, x₀))
            _release_if_unaliased!(r_tmp, (r_new, x, b, x₀))
            r = r_new
            numops += 1
            β = norm(r)
            if β < tol
                if alg.verbosity >= STARTSTOP_LEVEL
                    @info """$name linsolve converged at iteration $numiter, step $k:
                    * norm of residual = $(normres2string(β))
                    * number of operations = $numops"""
                end
                converged = 1
                break
            end
        end
        if numiter >= maxiter
            if alg.verbosity >= WARN_LEVEL
                @warn """$name linsolve stopped without converging after $numiter iterations:
                * norm of residual = $(normres2string(β))
                * number of operations = $numops"""
            end
            converged = 0
            break
        end
        if alg.verbosity >= EACHITERATION_LEVEL
            @info "$name linsolve in iteration $numiter; step $k: normres = $(normres2string(β))"
        end

        if kept == 0
            # Restart Arnoldi factorization with new r
            iter = ArnoldiIterator(operator, r, alg.orth; basis = alg.basis, maxdim = krylovdim + 1)
            if fact_released
                fact = initialize(iter; verbosity = SILENT_LEVEL)
                sizehint!(fact, alg.krylovdim + 1)
                fact_ref[] = fact
                fact_released = false
                fact_released_ref[] = false
            else
                fact = initialize!(iter, fact; verbosity = SILENT_LEVEL, pool = pool, pool_cap = pool_cap)
            end
            numops += 1 # initialize / initialize! applies operator once
            y[1] = β
            y[2] = zero(T)
        end
    end
    return x, r, β, converged, numiter, numops, r_released
end

function _rmul_givens_chain!(b::OrthonormalBasis, gs, k::Int, pool, pool_cap::Int, keep = nothing)
    # Reuse a single scratch vector across all `k` Givens rotations instead of allocating
    # a fresh `q1′` per rotation (for non-Array GPU/wrapper bases).
    tmp = (pool isa Vector && !isempty(pool)) ? pop!(pool) : nothing
    for i in 1:k
        G = gs[i]'
        q1, q2 = b.basis[G.i1], b.basis[G.i2]
        if tmp !== nothing && tmp !== q1 && tmp !== q2
            t_in = scale!!(tmp, q1, VectorInterface.One())
            q1′ = add!!(t_in, q2, -conj(G.s), G.c)
            if t_in !== tmp
                _pool_release!(pool, tmp, pool_cap)
            end
            if q1′ !== t_in
                _pool_release!(pool, t_in, pool_cap)
            end
        else
            tmp !== nothing && _pool_release!(pool, tmp, pool_cap)
            q1′ = add(q1, q2, -conj(G.s), G.c)
        end
        q2′ = add!!(q2, q1, G.s, G.c)
        b.basis[G.i1] = q1′
        old_q2 = b.basis[G.i2]
        b.basis[G.i2] = q2′
        if old_q2 !== q2′ && old_q2 !== keep
            _pool_release!(pool, old_q2, pool_cap)
        end
        tmp = (q1 !== keep && !_vec_contains_ref(b.basis, q1)) ? q1 : nothing
    end
    tmp !== nothing && _pool_release!(pool, tmp, pool_cap)
    return b
end

@inline function _pop_gmres_restart_scratch!(pool, V::Basis, keeps::Tuple)
    if pool isa Vector && !isempty(pool)
        return pop!(pool)
    end
    if V isa OrthonormalBasis && length(V.basis) >= 2
        slot = @inbounds V.basis[1]
        if !_contains_id(slot, keeps) && !_vec_contains_ref(view(V.basis, 2:length(V.basis)), slot)
            @inbounds V.basis[1] = pop!(V.basis)
            return slot
        end
    end
    return nothing
end

@inline function _pop_gmres_exit_scratch!(pool, V::Basis, keeps::Tuple)
    if pool isa Vector && !isempty(pool)
        return pop!(pool)
    end
    if V isa OrthonormalBasis && !isempty(V.basis)
        len = length(V.basis)
        slot = @inbounds V.basis[len]
        if !_contains_id(slot, keeps) && !_vec_contains_ref_range(V.basis, len - 1, slot)
            pop!(V.basis)
            return slot
        end
    end
    return nothing
end

@inline function _release_gmres_fact!(fact, x, r, x₀, b)
    V = fact.V
    old_r = fact.r
    r_aliased = _basis_contains_ref(V, old_r)
    release_basis!(V)
    if !r_aliased && old_r !== x && old_r !== r && old_r !== x₀ && old_r !== b
        release!(old_r)
    end
    return nothing
end

# Copy column k of α₀ + α₁ * H into R and apply the previous Givens rotations
function _gmres_hessenbergcolumn!(R, gs, H, k, α₀, α₁)
    @inbounds begin
        for i in 1:(k - 1)
            R[i, k] = α₁ * H[i, k]
        end
        R[k, k] = α₀ + α₁ * H[k, k]
        Rk = view(R, :, k)
        for i in 1:(k - 1)
            lmul!(gs[i], Rk)
        end
    end
    return R
end

# Deflated restart of GMRES-DR (R. B. Morgan, SIAM J. Sci. Comput. 24, 20 (2002)): shrink the
# Arnoldi factorization `fact` of length m, with Hessenberg matrix G = α₀ + α₁ * H of the shifted
# map and g = α₁ * normres(fact), to length k, in four steps:
# 1. U: orthonormal Schur basis of the `deflationdim` harmonic Ritz values of smallest modulus, the
#    eigenvalues of G + |g|² G⁻ᴴ eₘ eₘᵀ (complex conjugate pairs are kept together);
# 2. w: unit vector along [-conj(g) G⁻ᴴ eₘ; 1], which spans the orthogonal complement of the
#    range of [G; g eₘᵀ] and thus contains the GMRES residual, orthogonalized against [U; 0];
# 3. the projected Hessenberg matrix [U; 0]ᴴ [H; h eₘᵀ] U and its last row wᴴ [H; h eₘᵀ] U,
#    restored to Arnoldi form, such that A * V * U = V * U * Hk + [V v] * w * hk';
# 4. the residual coordinates, the basis [V v] * [[U; 0] w] and the factorization.
# Returns k, with the residual coordinates in y[1:(k + 1)], or 0 if this is not possible.
function _gmresdr_deflate!(
        fact::ArnoldiFactorization, y, gs, α₀, α₁, deflationdim,
        pool = nothing, pool_cap::Int = 0
    )
    m = length(fact)
    T = eltype(y)
    H = Matrix{T}(rayleighquotient(fact))
    G = Matrix(α₀ * I, size(H))
    G .+= α₁ .* H
    h = normres(fact)
    g = α₁ * h

    # 1. harmonic Ritz values: eigenvalues of the Hessenberg matrix G + |g|² G⁻ᴴ eₘ eₘᵀ
    F = lu(G'; check = false)
    issuccess(F) || return 0
    f = Vector{T}(rayleighextension(fact))
    LinearAlgebra.ldiv!(F, f)
    M = copy(G)
    view(M, :, m) .+= abs2(g) .* f
    M, Q, vals = hschur!(M, Matrix{T}(I, m, m))
    select = fill(false, m)
    keep = view(sortperm(vals; by = abs), 1:deflationdim)
    if keep[end] < m && !iszero(M[keep[end] + 1, keep[end]])
        keep = view(keep, 1:(deflationdim - 1))
    end
    k = length(keep)
    k == 0 && return 0
    select[keep] .= true
    M, Q, = partitionschur!(M, Q, select)
    U = view(Q, :, 1:k)

    # 2. residual direction
    w = vcat(-conj(g) .* f, one(T))
    wm = view(w, 1:m)
    Udw = U' * wm
    mul!(wm, U, Udw, -1, 1)
    # second orthogonalization
    mul!(Udw, U', wm)
    mul!(wm, U, Udw, -1, 1)
    w = normalize!(w)

    # 3. projected Hessenberg matrix, restored to Arnoldi form
    HU = H * U
    Hk = zeros(T, k + 1, k + 1)
    mul!(view(Hk, 1:k, 1:k), U', HU)
    hk = mul!((w[m + 1] * h) .* conj.(view(U, m, :)), HU', wm, +1, +1)
    _restorearnoldiform!(U, Hk, hk, k)

    # 4. residual coordinates, basis and factorization
    z = zeros(T, m + 1)
    z[m + 1] = y[m + 1]
    for i in m:-1:1
        lmul!(gs[i]', z)
    end
    mul!(view(y, 1:k), U', view(z, 1:m))
    y[k + 1] = dot(w, z)

    V = basis(fact)
    pushscaled!!(V, residual(fact), 1 / h)
    _basistransform!(V, hcat(vcat(U, zeros(T, 1, k)), w), pool, pool_cap)
    B = rayleighquotient(fact)
    for j in 1:k, i in 1:(j + 1)
        B[i, j] = Hk[i, j]
    end
    shrink!(fact, k; pool = pool, pool_cap = pool_cap)
    return k
end
