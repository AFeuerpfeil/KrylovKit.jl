function eigsolve(
        A, x₀, howmany::Int, which::Selector, alg::Lanczos;
        alg_rrule = Arnoldi(;
            tol = alg.tol,
            krylovdim = alg.krylovdim,
            maxiter = alg.maxiter,
            eager = alg.eager,
            orth = alg.orth,
            basis = alg.basis
        )
    )
    krylovdim = alg.krylovdim
    maxiter = alg.maxiter
    if howmany > krylovdim
        error("krylov dimension $(krylovdim) too small to compute $howmany eigenvalues")
    end

    ## FIRST ITERATION: setting up
    # Initialize Lanczos factorization
    iter = LanczosIterator(A, x₀, alg.orth; basis = alg.basis, maxdim = krylovdim)
    fact = initialize(iter; verbosity = alg.verbosity)
    numops = 1
    numiter = 1
    sizehint!(fact, krylovdim)
    β = normres(fact)
    tol::typeof(β) = alg.tol

    # allocate storage
    HH = fill(zero(eltype(fact)), krylovdim + 1, krylovdim)
    UU = fill(zero(eltype(fact)), krylovdim, krylovdim)
    dvbuf = Vector{eltype(fact)}(undef, krylovdim)
    evbuf = Vector{eltype(fact)}(undef, max(krylovdim - 1, 0))

    # Solve-local vector recycling pool (mirrors Arnoldi `_schursolve`)
    V0 = basis(fact)
    VT = eltype(V0)
    r0 = residual(fact)
    inplace_op = _supports_inplace_apply(A, r0)
    is_gpu_like = _releases_storage(r0)
    if inplace_op && maxiter > 1
        pool_cap = V0 isa OrthonormalBasis ? krylovdim : 1
        pool = sizehint!(Vector{VT}(), pool_cap)
    elseif inplace_op && copies_on_push(typeof(V0))
        pool_cap = 1
        pool = sizehint!(Vector{VT}(), 1)
    elseif !is_gpu_like && maxiter > 1 && V0 isa OrthonormalBasis
        pool_cap = krylovdim
        pool = sizehint!(Vector{VT}(), pool_cap)
    else
        pool_cap = 0
        pool = nothing
    end

    return try
        _lanczos_loop!(
            iter, fact, howmany, which, alg, krylovdim, maxiter, tol,
            HH, UU, dvbuf, evbuf, numops, numiter, pool, pool_cap
        )
    finally
        _pool_drain!(pool)
        _release_fact!(fact)
    end
end

function _lanczos_loop!(
        iter, fact, howmany::Int, which::Selector, alg::Lanczos, krylovdim::Int, maxiter::Int,
        tol, HH, UU, dvbuf, evbuf, numops::Int, numiter::Int, pool, pool_cap::Int
    )
    converged = 0
    local D, U, f
    while true
        β = normres(fact)
        K = length(fact)

        # diagonalize Krylov factorization
        if β <= tol && K < howmany
            if alg.verbosity >= WARN_LEVEL
                _warn_invariant_subspace(K, tol, howmany)
            end
        end
        if K == krylovdim || β <= tol || (alg.eager && K >= howmany)
            U = copyto!(view(UU, 1:K, 1:K), I)
            f = view(HH, K + 1, 1:K)
            T = rayleighquotient(fact) # symtridiagonal

            # compute eigenvalues
            if K == 1
                D = [T[1, 1]]
                f[1] = β
                converged = Int(β <= tol)
            else
                if K < krylovdim
                    dv = copyto!(view(dvbuf, 1:K), T.dv)
                    ev = copyto!(view(evbuf, 1:(K - 1)), T.ev)
                    T = SymTridiagonal(dv, ev)
                end
                D, U = tridiageigh!(T, U)
                by, rev = eigsort(which)
                p = sortperm(D; by = by, rev = rev)
                D, U = permuteeig!(D, U, p)
                mul!(f, view(U, K, :), β)
                converged = 0
                while converged < K && abs(f[converged + 1]) <= tol
                    converged += 1
                end
            end

            if converged >= howmany || β <= tol
                break
            elseif alg.verbosity >= EACHITERATION_LEVEL
                @info "Lanczos eigsolve in iteration $numiter, step = $K: $converged values converged, normres = $(normres2string(abs.(f[1:howmany])))"
            end
        end

        if K < krylovdim # expand Krylov factorization
            fact = expand!(iter, fact; verbosity = alg.verbosity, pool = pool, pool_cap = pool_cap)
            numops += 1
        else ## shrink and restart
            if numiter == maxiter
                break
            end

            # Determine how many to keep
            keep = div(3 * krylovdim + 2 * converged, 5) # strictly smaller than krylovdim since converged < howmany <= krylovdim, at least equal to converged

            # Restore Lanczos form in the first keep columns
            H = fill!(view(HH, 1:(keep + 1), 1:keep), zero(eltype(HH)))
            @inbounds for j in 1:keep
                H[j, j] = D[j]
                H[keep + 1, j] = f[j]
            end
            @inbounds for j in keep:-1:1
                h, ν = householder(H, j + 1, 1:j, j)
                H[j + 1, j] = ν
                H[j + 1, 1:(j - 1)] .= zero(eltype(H))
                lmul!(h, H)
                rmul!(view(H, 1:j, :), h')
                rmul!(U, h')
            end
            @inbounds for j in 1:keep
                fact.αs[j] = H[j, j]
                fact.βs[j] = H[j + 1, j]
            end

            # Update B by applying U using Householder reflections
            B = basis(fact)
            B = _basistransform!(B, view(U, :, 1:keep), pool, pool_cap)
            r = residual(fact)
            r_scaled = scale!!(r, 1 / β)
            _replace_slot!(B, keep + 1, r_scaled, pool, pool_cap)
            r_scaled !== r && !_basis_contains_ref(B, r_scaled) && _pool_release!(pool, r_scaled, pool_cap)

            # Shrink Lanczos factorization (`shrink!` releases/pools `r` if unaliased)
            fact = shrink!(fact, keep; verbosity = alg.verbosity, pool = pool, pool_cap = pool_cap)
            numiter += 1
        end
    end

    howmany′ = max(converged, min(howmany, length(D)))
    values = D[1:howmany′]

    # Compute eigenvectors
    V = view(U, :, 1:howmany′)

    # Compute convergence information
    vectors = let B = basis(fact)
        [B * v for v in cols(V)]
    end
    residuals = let r = residual(fact)
        [scale(r, last(v)) for v in cols(V)]
    end
    normresiduals = let f = f
        map(i -> abs(f[i]), 1:howmany′)
    end

    if (converged < howmany′) && alg.verbosity >= WARN_LEVEL # all values are converged after an invariant subspace
        @warn """Lanczos eigsolve stopped without convergence after $numiter iterations:
        * $converged eigenvalues converged
        * norm of residuals = $(normres2string(normresiduals))
        * number of operations = $numops"""
    elseif alg.verbosity >= STARTSTOP_LEVEL
        @info """Lanczos eigsolve finished after $numiter iterations:
        * $converged eigenvalues converged
        * norm of residuals = $(normres2string(normresiduals))
        * number of operations = $numops"""
    end

    return values, vectors,
        ConvergenceInfo(converged, residuals, normresiduals, numiter, numops)
end
