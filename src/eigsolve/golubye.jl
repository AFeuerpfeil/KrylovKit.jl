function geneigsolve(f, x₀, howmany::Int, which::Selector, alg::GolubYe)
    krylovdim = alg.krylovdim
    maxiter = alg.maxiter
    howmany > krylovdim &&
        error("krylov dimension $(krylovdim) too small to compute $howmany eigenvalues")

    ## FIRST ITERATION: setting up
    numiter = 1
    ax₀, bx₀ = genapply(f, x₀)
    numops = 1
    β₀ = norm(x₀)
    iszero(β₀) && throw(ArgumentError("initial vector should not have norm zero"))
    xax = inner(x₀, ax₀) / β₀^2
    xbx = inner(x₀, bx₀) / β₀^2
    T = promote_type(typeof(xax), typeof(xbx))
    invβ₀ = one(T) / β₀
    v = scale(x₀, invβ₀)
    t_av = zerovector(v)
    av = scale!!(t_av, ax₀, invβ₀)
    t_av !== av && release!(t_av)
    t_bv = zerovector(v)
    bv = scale!!(t_bv, bx₀, invβ₀)
    t_bv !== bv && t_bv !== av && release!(t_bv)
    _release_if_unaliased!(ax₀, (x₀, v, av, bv, bx₀))
    _release_if_unaliased!(bx₀, (x₀, v, av, bv))
    ρ = checkhermitian(xax) / checkposdef(xbx)
    r = add!!(av, bv, -ρ)
    tol::typeof(ρ) = alg.tol

    # allocate storage
    HHA = fill(zero(T), krylovdim + 1, krylovdim + 1)
    HHB = fill(zero(T), krylovdim + 1, krylovdim + 1)

    # Start Lanczos iteration with A - ρ ⋅ B
    numiter = 1
    vold = v
    V = allocate_basis(alg.basis, v, krylovdim + 1)
    push!(V, v)
    v_released = false
    BV = [bv]
    sizehint!(BV, krylovdim + 1)

    r, α = orthogonalize!!(r, v, alg.orth) # α should be zero, otherwise ρ was miscalculated
    β = norm(r)
    converged = 0

    values = resize!(Vector{typeof(ρ)}(undef, howmany), 0)
    vectors = resize!(Vector{typeof(v)}(undef, howmany), 0)
    residuals = resize!(Vector{typeof(r)}(undef, howmany), 0)
    normresiduals = resize!(Vector{typeof(β)}(undef, howmany), 0)

    K = 1
    HHA[K, K] = real(α)
    if alg.verbosity >= EACHITERATION_LEVEL + 1
        @info "Golub-Ye iteration $numiter, step $K: normres = $(normres2string(β))"
    end
    howmany′ = howmany
    return try
        _golubye_loop!(f, x₀, V, BV, HHA, HHB, howmany, howmany′, which, alg, krylovdim, maxiter, tol, T, ρ, vold, v, v_released, bv, r, α, β, K, values, vectors, residuals, normresiduals, converged, numiter, numops)
    finally
        # Keep only returned `vectors`/`residuals` and caller `x₀`.
        # For `OrthonormalBasis`, check per-entry aliasing. For copy-in bases
        # (`copies_on_push(typeof(V)) == true`, e.g. `StridedBasis`), `release_basis!(V)` is
        # always safe. For unknown custom bases (conservatively assumed to alias), skip
        # `release_basis!(V)` to avoid risking use-after-release on caller/returned vectors.
        if V isa OrthonormalBasis
            for vi in V.basis
                if vi !== x₀ && !_vec_contains_ref(vectors, vi) && !_vec_contains_ref(residuals, vi)
                    release!(vi)
                end
            end
            empty!(V.basis)
        elseif copies_on_push(typeof(V))
            release_basis!(V)
            if !_retains_proto(typeof(V)) &&
                    vold !== x₀ && !_vec_contains_ref(BV, vold) &&
                    !_vec_contains_ref(vectors, vold) && !_vec_contains_ref(residuals, vold)
                release!(vold)
            end
        end
        for bvi in BV
            if bvi !== x₀ && !_vec_contains_ref(vectors, bvi) && !_vec_contains_ref(residuals, bvi)
                release!(bvi)
            end
        end
        empty!(BV)
    end
end

function _golubye_loop!(f, x₀, V, BV, HHA, HHB, howmany::Int, howmany′::Int, which::Selector, alg::GolubYe, krylovdim::Int, maxiter::Int, tol, ::Type{T}, ρ, vold, v, v_released::Bool, bv, r, α, β, K::Int, values, vectors, residuals, normresiduals, converged::Int, numiter::Int, numops::Int) where {T}
    bv_released = false
    while true
        β = norm(r)
        if β <= tol && K < howmany′
            if alg.verbosity >= WARN_LEVEL
                _warn_invariant_subspace(K, tol, howmany)
            end
            howmany′ = K
        end
        if K == krylovdim - converged || β <= tol # process
            if !_basis_contains_ref(V, r) && !_vec_contains_ref(BV, r) &&
                    !_vec_contains_ref(vectors, r) && !_vec_contains_ref(residuals, r)
                _release_if_unaliased!(r, (x₀, vold, v, bv))
            end
            if numiter > 1
                # add vold - v, or thus just vold as v is first vector in subspace
                v_prev = v
                v_prev_rel = v_released
                v, = orthonormalize!!(vold, V, alg.orth)
                v_released = false
                if !v_prev_rel && v_prev !== v && v_prev !== vold &&
                        !_basis_contains_ref(V, v_prev) && !_vec_contains_ref(BV, v_prev) &&
                        !_vec_contains_ref(vectors, v_prev) && !_vec_contains_ref(residuals, v_prev)
                    _release_if_unaliased!(v_prev, (x₀, bv))
                end
                bv_prev = bv
                av, bv = genapply(f, v)
                if !bv_released && bv_prev !== bv && !_basis_contains_ref(V, bv_prev) &&
                        !_vec_contains_ref(BV, bv_prev) && !_vec_contains_ref(vectors, bv_prev) &&
                        !_vec_contains_ref(residuals, bv_prev)
                    _release_if_unaliased!(bv_prev, (x₀, vold, v, av, r))
                end
                bv_released = false
                numops += 1
                av_raw = av
                av = add!!(av, bv, -ρ)
                if av_raw !== av && !_basis_contains_ref(V, av_raw) &&
                        !_vec_contains_ref(BV, av_raw) && !_vec_contains_ref(vectors, av_raw) &&
                        !_vec_contains_ref(residuals, av_raw)
                    _release_if_unaliased!(av_raw, (v, bv, x₀, vold))
                end
                project!!(view(HHA, 1:K, K + 1), V, av)
                @inbounds for i in 1:K
                    HHA[K + 1, i] = conj(HHA[i, K + 1])
                end
                K += 1
                HHA[K, K] = checkhermitian(inner(v, av))
                if !_basis_contains_ref(V, av) && !_vec_contains_ref(BV, av) &&
                        !_vec_contains_ref(vectors, av) && !_vec_contains_ref(residuals, av)
                    _release_if_unaliased!(av, (v, bv, x₀, vold))
                end
                push!(V, v)
                push!(BV, bv)
                if copies_on_push(typeof(V)) &&
                        !_vec_contains_ref(BV, v) && !_vec_contains_ref(vectors, v) &&
                        !_vec_contains_ref(residuals, v) && v !== x₀ && v !== vold
                    release!(v)
                    v_released = true
                end
            end
            for i in 1:converged
                # add converged vectors
                v_prev = v
                v_prev_rel = v_released
                v, = orthonormalize(vectors[i], V, alg.orth)
                v_released = false
                if !v_prev_rel && v_prev !== v &&
                        !_basis_contains_ref(V, v_prev) && !_vec_contains_ref(BV, v_prev) &&
                        !_vec_contains_ref(vectors, v_prev) && !_vec_contains_ref(residuals, v_prev)
                    _release_if_unaliased!(v_prev, (x₀, vold, bv))
                end
                bv_prev = bv
                av, bv = genapply(f, v)
                if !bv_released && bv_prev !== bv && !_basis_contains_ref(V, bv_prev) &&
                        !_vec_contains_ref(BV, bv_prev) && !_vec_contains_ref(vectors, bv_prev) &&
                        !_vec_contains_ref(residuals, bv_prev)
                    _release_if_unaliased!(bv_prev, (x₀, vold, v, av, r))
                end
                bv_released = false
                numops += 1
                av_raw = av
                av = add!!(av, bv, -ρ)
                if av_raw !== av && !_basis_contains_ref(V, av_raw) &&
                        !_vec_contains_ref(BV, av_raw) && !_vec_contains_ref(vectors, av_raw) &&
                        !_vec_contains_ref(residuals, av_raw)
                    _release_if_unaliased!(av_raw, (v, bv, x₀, vold))
                end
                project!!(view(HHA, 1:K, K + 1), V, av)
                @inbounds for j in 1:K
                    HHA[K + 1, j] = conj(HHA[j, K + 1])
                end
                K += 1
                HHA[K, K] = checkhermitian(inner(v, av))
                if !_basis_contains_ref(V, av) && !_vec_contains_ref(BV, av) &&
                        !_vec_contains_ref(vectors, av) && !_vec_contains_ref(residuals, av)
                    _release_if_unaliased!(av, (v, bv, x₀, vold))
                end
                push!(V, v)
                push!(BV, bv)
                if copies_on_push(typeof(V)) &&
                        !_vec_contains_ref(BV, v) && !_vec_contains_ref(vectors, v) &&
                        !_vec_contains_ref(residuals, v) && v !== x₀ && v !== vold
                    release!(v)
                    v_released = true
                end
            end

            # Process
            HA = view(HHA, 1:K, 1:K)
            HB = view(HHB, 1:K, 1:K)
            buildHB!(HB, V, BV)
            HA .+= ρ .* HB

            D, Z = geneigh!(HA, HB)
            by, rev = eigsort(which)
            p = sortperm(D; by, rev)

            converged = 0
            for i in eachindex(vectors)
                vi = vectors[i]
                if vi !== x₀ && vi !== vold && (v_released || vi !== v) && vi !== r &&
                        !_basis_contains_ref(V, vi) && !_vec_contains_ref(BV, vi) &&
                        !_vec_contains_ref_range(vectors, i - 1, vi)
                    release!(vi)
                end
            end
            for i in eachindex(residuals)
                ri = residuals[i]
                if ri !== x₀ && ri !== vold && (v_released || ri !== v) && ri !== r &&
                        !_basis_contains_ref(V, ri) && !_vec_contains_ref(BV, ri) &&
                        !_vec_contains_ref(vectors, ri) && !_vec_contains_ref_range(residuals, i - 1, ri)
                    release!(ri)
                end
            end
            resize!(values, 0)
            resize!(vectors, 0)
            resize!(residuals, 0)
            resize!(normresiduals, 0)
            v_unpushed = false
            bv_released = false
            for k in 1:K
                z = view(Z, :, p[k])
                v_prev = v
                v_prev_rel = v_released
                t_v = zerovector(vold)
                v = unproject!!(t_v, V, z)
                t_v !== v && _release_if_unaliased!(t_v, (x₀, vold, v))
                v_released = false
                if !v_prev_rel && v_prev !== v && !_basis_contains_ref(V, v_prev) &&
                        !_vec_contains_ref(BV, v_prev) && !_vec_contains_ref(vectors, v_prev) &&
                        !_vec_contains_ref(residuals, v_prev)
                    _release_if_unaliased!(v_prev, (x₀, vold, bv, r))
                end
                av, bv_new = genapply(f, v)
                bv_old = bv
                bv_old_rel = bv_released
                bv = bv_new
                bv_released = false
                if !bv_old_rel && bv_old !== bv && !_basis_contains_ref(V, bv_old) &&
                        !_vec_contains_ref(BV, bv_old) && !_vec_contains_ref(vectors, bv_old) &&
                        !_vec_contains_ref(residuals, bv_old)
                    _release_if_unaliased!(bv_old, (x₀, vold, v, av, r))
                end
                numops += 1
                ρ = checkhermitian(inner(v, av)) / checkposdef(inner(v, bv))
                r = add!!(av, bv, -ρ)
                if !_basis_contains_ref(V, av) && !_vec_contains_ref(BV, av) &&
                        !_vec_contains_ref(vectors, av) && !_vec_contains_ref(residuals, av)
                    _release_if_unaliased!(av, (x₀, vold, v, bv, r))
                end
                β = norm(r)

                if β < tol * norm(z)
                    converged += 1
                elseif numiter < maxiter
                    v_unpushed = true
                    break # in last iteration, keep adding nonconverged vectors up to howmany
                end
                push!(values, ρ)
                push!(vectors, v)
                push!(residuals, r)
                push!(normresiduals, β)
                if (k < K || converged >= howmany′ || numiter == maxiter) &&
                        bv !== x₀ && bv !== vold && bv !== v && bv !== r &&
                        !_basis_contains_ref(V, bv) && !_vec_contains_ref(BV, bv) &&
                        !_vec_contains_ref(vectors, bv) && !_vec_contains_ref(residuals, bv)
                    release!(bv)
                    bv_released = true
                end
                if (k == howmany′ && numiter == maxiter)
                    break
                end
            end
            if converged >= howmany′
                if v_unpushed
                    if !v_released && !_basis_contains_ref(V, v) && !_vec_contains_ref(BV, v) &&
                            !_vec_contains_ref(vectors, v) && !_vec_contains_ref(residuals, v)
                        _release_if_unaliased!(v, (x₀, vold))
                    end
                    if !bv_released && !_basis_contains_ref(V, bv) && !_vec_contains_ref(BV, bv) &&
                            !_vec_contains_ref(vectors, bv) && !_vec_contains_ref(residuals, bv)
                        _release_if_unaliased!(bv, (x₀, vold, v))
                    end
                    if !_basis_contains_ref(V, r) && !_vec_contains_ref(BV, r) &&
                            !_vec_contains_ref(vectors, r) && !_vec_contains_ref(residuals, r)
                        _release_if_unaliased!(r, (x₀, vold, v, bv))
                    end
                end
                howmany′ = converged
                break
            end
            if alg.verbosity >= EACHITERATION_LEVEL
                @info "Golub-Ye geneigsolve in iter $numiter: $converged values converged, normres = $(normres2string(normresiduals))"
            end
        end

        if K < krylovdim - converged
            # expand
            r_old = r
            v_prev = v
            v_prev_rel = v_released
            v = scale!!(r_old, 1 / β)
            v_released = false
            if !v_prev_rel && v_prev !== v && v_prev !== r_old &&
                    !_basis_contains_ref(V, v_prev) && !_vec_contains_ref(BV, v_prev) &&
                    !_vec_contains_ref(vectors, v_prev) && !_vec_contains_ref(residuals, v_prev)
                _release_if_unaliased!(v_prev, (x₀, vold, bv))
            end
            if r_old !== v && !_basis_contains_ref(V, r_old) && !_vec_contains_ref(BV, r_old) &&
                    !_vec_contains_ref(vectors, r_old) && !_vec_contains_ref(residuals, r_old)
                _release_if_unaliased!(r_old, (x₀, vold, v, bv))
            end
            push!(V, v)
            if copies_on_push(typeof(V)) &&
                    !_vec_contains_ref(BV, v) && !_vec_contains_ref(vectors, v) &&
                    !_vec_contains_ref(residuals, v) && v !== x₀ && v !== vold &&
                    v !== bv
                release!(v)
                v_released = true
            end
            HHA[K + 1, K] = β
            HHA[K, K + 1] = β
            βold = β
            bv_prev = bv
            bv_prev_rel = bv_released
            r, α, β, bv = golubyerecurrence(f, ρ, V, βold, alg.orth)
            bv_released = false
            if !bv_prev_rel && bv_prev !== bv && !_basis_contains_ref(V, bv_prev) &&
                    !_vec_contains_ref(BV, bv_prev) && !_vec_contains_ref(vectors, bv_prev) &&
                    !_vec_contains_ref(residuals, bv_prev)
                _release_if_unaliased!(bv_prev, (x₀, vold, v, r))
            end
            numops += 1
            K += 1
            n = hypot(α, β, βold)
            HHA[K, K] = checkhermitian(α, n)
            push!(BV, bv)

            if alg.verbosity >= EACHITERATION_LEVEL + 1
                @info "Golub-Ye iteration $numiter, step $K: normres = $(normres2string(β))"
            end
        else # restart
            numiter == maxiter && break
            if V isa OrthonormalBasis
                for vi in V.basis
                    if vi !== vold && vi !== v && vi !== r && vi !== x₀ &&
                            !_vec_contains_ref(vectors, vi) && !_vec_contains_ref(residuals, vi)
                        release!(vi)
                    end
                end
                empty!(V.basis)
            else
                empty!(V)
            end
            for i in eachindex(BV)
                bvi = BV[i]
                if bvi !== vold && bvi !== bv && bvi !== v && bvi !== r &&
                        bvi !== x₀ && !_vec_contains_ref(vectors, bvi) && !_vec_contains_ref(residuals, bvi)
                    release!(bvi)
                end
            end
            resize!(BV, 0)
            fill!(HHA, zero(T))
            fill!(HHB, zero(T))
            K = 1

            invβ = 1 / norm(v)
            v_old = v
            v = scale!!(v_old, invβ)
            if v_old !== v && !_vec_contains_ref(vectors, v_old) &&
                    !_vec_contains_ref(residuals, v_old)
                _release_if_unaliased!(v_old, (x₀, vold, v, bv, r))
            end
            bv_old = bv
            bv = scale!!(bv_old, invβ)
            if bv_old !== bv && !_vec_contains_ref(vectors, bv_old) &&
                    !_vec_contains_ref(residuals, bv_old)
                _release_if_unaliased!(bv_old, (x₀, vold, v, bv, r))
            end
            r_old = r
            r = scale!!(r_old, invβ)
            if r_old !== r && !_vec_contains_ref(vectors, r_old) &&
                    !_vec_contains_ref(residuals, r_old)
                _release_if_unaliased!(r_old, (x₀, vold, v, bv, r))
            end
            r, α = orthogonalize!!(r, v, alg.orth) # α should be zero, otherwise ρ was miscalculated
            β = norm(r)
            push!(V, v)
            v_released = false
            if copies_on_push(typeof(V)) &&
                    !_vec_contains_ref(vectors, v) && !_vec_contains_ref(residuals, v) &&
                    v !== x₀ && v !== vold && v !== bv && v !== r
                release!(v)
                v_released = true
            end
            HHA[K, K] = real(α)
            push!(BV, bv)
            numiter += 1
            if alg.verbosity >= EACHITERATION_LEVEL + 1
                @info "Golub-Ye iteration $numiter, step $K: normres = $(normres2string(β))"
            end
        end
    end
    if (converged < howmany′) && alg.verbosity >= WARN_LEVEL
        @warn """Golub-Ye geneigsolve stopped without convergence after $numiter iterations:
        * $converged eigenvalues converged
        * norm of residuals = $(normres2string(normresiduals))
        * number of operations = $numops"""
    elseif alg.verbosity >= STARTSTOP_LEVEL
        @info """Golub-Ye geneigsolve finished after $numiter iterations:
        * $converged eigenvalues converged
        * norm of residuals = $(normres2string(normresiduals))
        * number of operations = $numops"""
    end

    return values, vectors,
        ConvergenceInfo(converged, residuals, normresiduals, numiter, numops)
end

function golubyerecurrence(f, ρ, V::Basis, β, orth::ClassicalGramSchmidt)
    v = V[end]
    av, bv = genapply(f, v)
    w = add!!(av, bv, -ρ)
    α = inner(v, w)

    w = add!!(w, V[end - 1], -β)
    w = add!!(w, v, -α)
    β = norm(w)
    return w, α, β, bv
end
function golubyerecurrence(f, ρ, V::Basis, β, orth::ModifiedGramSchmidt)
    v = V[end]
    av, bv = genapply(f, v)
    w = add!!(av, bv, -ρ)
    w = add!!(w, V[end - 1], -β)

    w, α = orthogonalize!!(w, v, orth)
    β = norm(w)
    return w, α, β, bv
end
function golubyerecurrence(f, ρ, V::Basis, β, orth::ClassicalGramSchmidt2)
    v = V[end]
    av, bv = genapply(f, v)
    w = add!!(av, bv, -ρ)
    α = inner(v, w)
    w = add!!(w, V[end - 1], -β)
    w = add!!(w, v, -α)

    S = promote_type(scalartype(w), scalartype(eltype(V)))
    s = _cgs_orth_buf!(V, S, length(V))
    w, s = orthogonalize!!(w, V, s, ClassicalGramSchmidt())
    α += s[end]
    β = norm(w)
    return w, α, β, bv
end
function golubyerecurrence(f, ρ, V::Basis, β, orth::ModifiedGramSchmidt2)
    v = V[end]
    av, bv = genapply(f, v)
    w = add!!(av, bv, -ρ)
    w = add!!(w, V[end - 1], -β)
    w, α = orthogonalize!!(w, v, ModifiedGramSchmidt())

    # Overwriting `s` is intentional: only the final overlap with `q === V[end] === v`
    # contributes to the diagonal entry `α` (matching CGS2's `α += s[end]`).
    # The initial `s = α` is dead; preserved verbatim for bit-identity.
    s = α
    for q in V
        w, s = orthogonalize!!(w, q, ModifiedGramSchmidt())
    end
    α += s
    β = norm(w)
    return w, α, β, bv
end
function golubyerecurrence(f, ρ, V::Basis, β, orth::ClassicalGramSchmidtIR)
    v = V[end]
    av, bv = genapply(f, v)
    w = add!!(av, bv, -ρ)
    α = inner(v, w)
    w = add!!(w, V[end - 1], -β)
    w = add!!(w, v, -α)

    ab2 = abs2(α) + abs2(β)
    β = norm(w)
    nold = sqrt(abs2(β) + ab2)
    if eps(one(β)) < β < orth.η * nold
        S = promote_type(scalartype(w), scalartype(eltype(V)))
        s = _cgs_orth_buf!(V, S, length(V))
        while eps(one(β)) < β < orth.η * nold
            nold = β
            w, s = orthogonalize!!(w, V, s, ClassicalGramSchmidt())
            α += s[end]
            β = norm(w)
        end
    end
    return w, α, β, bv
end
function golubyerecurrence(f, ρ, V::Basis, β, orth::ModifiedGramSchmidtIR)
    v = V[end]
    av, bv = genapply(f, v)
    w = add!!(av, bv, -ρ)
    w = add!!(w, V[end - 1], -β)

    w, α = orthogonalize!!(w, v, ModifiedGramSchmidt())
    ab2 = abs2(α) + abs2(β)
    β = norm(w)
    nold = sqrt(abs2(β) + ab2)
    while eps(one(β)) < β < orth.η * nold
        nold = β
        # Overwriting `s` is intentional: only the final overlap with `q === V[end] === v`
        # contributes to the diagonal entry `α` (matching CGSIR's `α += s[end]`).
        # The initial `s = zero(α)` is dead; preserved verbatim for bit-identity.
        s = zero(α)
        for q in V
            w, s = orthogonalize!!(w, q, ModifiedGramSchmidt())
        end
        α += s
        β = norm(w)
    end
    return w, α, β, bv
end

function buildHB!(HB, V, BV)
    m = length(V)
    return @inbounds for j in 1:m
        HB[j, j] = checkposdef(inner(V[j], BV[j]))
        if j < m
            project!!(view(HB, (j + 1):m, j), V, BV[j], true, false, (j + 1):m)
            for i in (j + 1):m
                HB[j, i] = conj(HB[i, j])
            end
        end
    end
end
