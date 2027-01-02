function linsolve(operator, b, x₀, alg::CG, a₀::Real = 0, a₁::Real = 1; alg_rrule = alg)
    # Initial function operation and division defines number type
    y₀ = apply(operator, x₀)
    T = typeof(inner(b, y₀) / norm(b) * one(a₀) * one(a₁))
    α₀ = convert(T, a₀)
    α₁ = convert(T, a₁)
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
    normr = norm(r)
    S = typeof(normr)

    # Algorithm parameters
    maxiter = alg.maxiter
    tol::S = alg.tol
    numops = 1 # operator has been applied once to determine r
    numiter = 0

    # Check for early return
    if normr < tol
        if alg.verbosity >= STARTSTOP_LEVEL
            @info """CG linsolve converged without any iterations:
            * norm of residual = $(normres2string(normr))
            * number of operations = 1"""
        end
        return (x, ConvergenceInfo(1, r, normr, numiter, numops))
    elseif alg.verbosity >= STARTSTOP_LEVEL
        @info "CG linsolve starts with norm of residual = $(normres2string(normr))"
    end

    # First iteration
    ρ = normr^2
    p = scale(r, VectorInterface.One())
    inplace_op = _supports_inplace_apply(operator, p)
    q = apply(operator, p, α₀, α₁)
    α = ρ / inner(p, q)
    x = add!!(x, p, +α)
    r = add!!(r, q, -α)
    normr = norm(r)
    ρold = ρ
    ρ = normr^2
    β = ρ / ρold
    numops += 1
    numiter += 1
    if !inplace_op || _contains_id(q, (p, r, x, b, x₀))
        _release_if_unaliased!(q, (p, r, x, b, x₀))
        q = nothing
    end

    if normr < tol
        if alg.verbosity >= STARTSTOP_LEVEL
            @info """CG linsolve converged at iteration $numiter:
            * norm of residual = $(normres2string(normr))
            * number of operations = $numops"""
        end
        _release_if_unaliased!(p, (r, x, b, x₀))
        q !== nothing && _release_if_unaliased!(q, (r, x, b, x₀, p))
        return (x, ConvergenceInfo(1, r, normr, numiter, numops))
    end
    if alg.verbosity >= EACHITERATION_LEVEL
        @info "CG linsolve in iteration $numiter: normres = $(normres2string(normr))"
    end

    try
        while true
            p = add!!(p, r, 1, β)
            if inplace_op && q !== nothing && !_contains_id(q, (p, r, x, b, x₀))
                q_new = _apply_shift_reuse(q, operator, p, α₀, α₁)
                q_new !== q && release!(q)
                q = q_new
            else
                q !== nothing && _release_if_unaliased!(q, (p, r, x, b, x₀))
                q = apply(operator, p, α₀, α₁)
            end
            α = ρ / inner(p, q)
            x = add!!(x, p, α)
            r = add!!(r, q, -α)
            if !inplace_op || _contains_id(q, (p, r, x, b, x₀))
                _release_if_unaliased!(q, (p, r, x, b, x₀))
                q = nothing
            end
            normr = norm(r)
            if normr < tol # recompute to account for buildup of floating point errors
                r_old = r
                r = scale!!(r_old, b, 1)
                _release_if_unaliased!(r_old, (r, x, b, x₀, p, q))
                if inplace_op && q !== nothing && !_contains_id(q, (p, r, x, b, x₀))
                    q_new = _apply_shift_reuse(q, operator, x, α₀, α₁)
                    q_new !== q && release!(q)
                    q = q_new
                    r_old = r
                    r = add!!(r_old, q, -1)
                    _release_if_unaliased!(r_old, (r, x, b, x₀, p, q))
                else
                    Ax = apply(operator, x, α₀, α₁)
                    r_old = r
                    r = add!!(r_old, Ax, -1)
                    _release_if_unaliased!(r_old, (r, Ax, x, b, x₀, p, q))
                    _release_if_unaliased!(Ax, (r, x, b, x₀, p, q))
                end
                normr = norm(r)
                ρ = normr^2
                β = zero(β) # restart CG
            else
                ρold = ρ
                ρ = normr^2
                β = ρ / ρold
            end
            numops += 1
            numiter += 1
            if normr < tol
                if alg.verbosity >= STARTSTOP_LEVEL
                    @info """CG linsolve converged at iteration $numiter:
                    * norm of residual = $(normres2string(normr))
                    * number of operations = $numops"""
                end
                return (x, ConvergenceInfo(1, r, normr, numiter, numops))
            end
            if numiter >= maxiter
                if alg.verbosity >= WARN_LEVEL
                    @warn """CG linsolve stopped without converging after $numiter iterations:
                    * norm of residual = $(normres2string(normr))
                    * number of operations = $numops"""
                end
                return (x, ConvergenceInfo(0, r, normr, numiter, numops))
            end
            if alg.verbosity >= EACHITERATION_LEVEL
                @info "CG linsolve in iteration $numiter: normres = $(normres2string(normr))"
            end
        end
    finally
        _release_if_unaliased!(p, (x, r, b, x₀))
        q !== nothing && _release_if_unaliased!(q, (x, r, b, x₀, p))
    end
    error("unreachable")
end
