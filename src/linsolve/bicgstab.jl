function linsolve(operator, b, x₀, alg::BiCGStab, a₀::Number = 0, a₁::Number = 1; alg_rrule = alg)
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
            @info """BiCGStab linsolve converged without any iterations:
            * norm of residual = $(normres2string(normr))
            * number of operations = $numops"""
        end
        return (x, ConvergenceInfo(1, r, normr, numiter, numops))
    elseif alg.verbosity >= STARTSTOP_LEVEL
        @info "BiCGStab linsolve starts with norm of residual = $(normres2string(normr))"
    end

    # First iteration
    numiter += 1
    r_shadow = scale(r, VectorInterface.One())     # shadow residual
    ρ = inner(r_shadow, r)

    # Method fails if ρ is zero.
    if ρ ≈ 0.0
        if alg.verbosity >= WARN_LEVEL
            @warn """BiCGStab linsolve errored after $numiter iterations:
            * norm of residual = $(normres2string(normr))
            * number of operations = $numops"""
        end
        release!(r_shadow)
        return (x, ConvergenceInfo(0, r, normr, numiter, numops))
    end

    p = nothing
    v = nothing
    s = nothing
    xhalf = nothing
    t = nothing
    ret_x = x
    ret_r = r
    try
        ## BiCG part of the algorithm.
        p = scale(r, VectorInterface.One())
        v = apply(operator, p, α₀, α₁)
        numops += 1

        σ = inner(r_shadow, v)
        α = ρ / σ

        s = scale(r, VectorInterface.One())
        s = add!!(s, v, -α) # half step residual

        xhalf = scale(x, VectorInterface.One())
        xhalf = add!!(xhalf, p, +α) # half step iteration

        normr = norm(s)

        # Check for early return at half step.
        if normr < tol
            # Replace approximate residual with the actual residual.
            s_tmp = scale(b, one(T))
            Axh = apply(operator, xhalf, α₀, α₁)
            s_tmp_old = s_tmp
            s_tmp = add!!(s_tmp_old, Axh, -1)
            _release_if_unaliased!(s_tmp_old, (s_tmp, Axh, x, r, b, x₀, r_shadow, p, v, s, xhalf, t))
            _release_if_unaliased!(Axh, (s_tmp, x, r, b, x₀, r_shadow, p, v, s, xhalf, t))
            numops += 1

            normr_act = norm(s_tmp)
            if normr_act < tol
                if alg.verbosity >= STARTSTOP_LEVEL
                    @info """BiCGStab linsolve converged at iteration $(numiter - 1 / 2):
                    * norm of residual = $(normres2string(normr_act))
                    * number of operations = $numops"""
                end
                ret_x = xhalf
                ret_r = s_tmp
                return (xhalf, ConvergenceInfo(1, s_tmp, normr_act, numiter, numops))
            end
            _release_if_unaliased!(s, (s_tmp, x, r, b, x₀, r_shadow, p, v, xhalf, t))
            s = s_tmp
        end

        ## GMRES part of the algorithm.
        t = apply(operator, s, α₀, α₁)
        numops += 1

        ω = inner(t, s) / inner(t, t)

        x = scale!!(x, xhalf, 1)
        x = add!!(x, s, +ω) # full step iteration

        r = scale!!(r, s, 1)
        r = add!!(r, t, -ω) # full step residual

        # Check for early return at full step.
        normr = norm(r)
        if normr < tol
            # Replace approximate residual with the actual residual.
            r_old = r
            r = scale!!(r_old, b, 1)
            _release_if_unaliased!(r_old, (r, x, b, x₀, r_shadow, p, v, s, xhalf, t))
            Ax = apply(operator, x, α₀, α₁)
            r_old = r
            r = add!!(r_old, Ax, -1)
            _release_if_unaliased!(r_old, (r, Ax, x, b, x₀, r_shadow, p, v, s, xhalf, t))
            _release_if_unaliased!(Ax, (r, x, b, x₀, r_shadow, p, v, s, xhalf, t))
            numops += 1

            normr_act = norm(r)
            if normr_act < tol
                if alg.verbosity >= STARTSTOP_LEVEL
                    @info """BiCGStab linsolve converged at iteration $(numiter):
                    * norm of residual = $(normres2string(normr_act))
                    * number of operations = $numops"""
                end
                ret_x = x
                ret_r = r
                return (x, ConvergenceInfo(1, r, normr_act, numiter, numops))
            end
        end
        if alg.verbosity >= EACHITERATION_LEVEL
            @info "BiCGStab linsolve in iteration $numiter: normres = $(normres2string(normr))"
        end

        while true
            numiter += 1
            ρold = ρ
            ρ = inner(r_shadow, r)
            β = (ρ / ρold) * (α / ω)

            p = add!!(p, v, -ω)
            p = add!!(p, r, 1, β)

            if v !== nothing && !_contains_id(v, (x, r, b, x₀, p, s, xhalf, r_shadow, t))
                v_new = _apply_shift_reuse(v, operator, p, α₀, α₁)
                v_new !== v && release!(v)
                v = v_new
            else
                v = apply(operator, p, α₀, α₁)
            end
            numops += 1

            σ = inner(r_shadow, v)
            α = ρ / σ

            s = scale!!(s, r, 1)
            s = add!!(s, v, -α) # half step residual

            xhalf = scale!!(xhalf, x, 1)
            xhalf = add!!(xhalf, p, +α) # half step iteration

            normr = norm(s)

            # Check for return at half step.
            if normr < tol
                # Compute non-approximate residual.
                s_tmp = scale(b, one(T))
                Axh = apply(operator, xhalf, α₀, α₁)
                s_tmp_old = s_tmp
                s_tmp = add!!(s_tmp_old, Axh, -1)
                _release_if_unaliased!(s_tmp_old, (s_tmp, Axh, x, r, b, x₀, r_shadow, p, v, s, xhalf, t))
                _release_if_unaliased!(Axh, (s_tmp, x, r, b, x₀, r_shadow, p, v, s, xhalf, t))
                numops += 1

                normr_act = norm(s_tmp)
                if normr_act < tol
                    if alg.verbosity >= STARTSTOP_LEVEL
                        @info """BiCGStab linsolve converged at iteration $(numiter - 1 / 2):
                        * norm of residual = $(normres2string(normr_act))
                        * number of operations = $numops"""
                    end
                    ret_x = xhalf
                    ret_r = s_tmp
                    return (xhalf, ConvergenceInfo(1, s_tmp, normr_act, numiter, numops))
                end
                _release_if_unaliased!(s, (s_tmp, x, r, b, x₀, r_shadow, p, v, xhalf, t))
                s = s_tmp
            end
            if alg.verbosity >= EACHITERATION_LEVEL
                @info "BiCGStab linsolve in iteration $(numiter - 1 / 2): normres = $(normres2string(normr))"
            end

            ## GMRES part of the algorithm.
            if t !== nothing && !_contains_id(t, (x, r, b, x₀, p, s, xhalf, r_shadow, v))
                t_new = _apply_shift_reuse(t, operator, s, α₀, α₁)
                t_new !== t && release!(t)
                t = t_new
            else
                t = apply(operator, s, α₀, α₁)
            end
            numops += 1

            ω = inner(t, s) / inner(t, t)

            x = scale!!(x, xhalf, 1)
            x = add!!(x, s, +ω) # full step iteration

            r = scale!!(r, s, 1)
            r = add!!(r, t, -ω) # full step residual

            # Check for return at full step.
            normr = norm(r)
            if normr < tol
                # Replace approximate residual with the actual residual.
                r_old = r
                r = scale!!(r_old, b, 1)
                _release_if_unaliased!(r_old, (r, x, b, x₀, r_shadow, p, v, s, xhalf, t))
                Ax = apply(operator, x, α₀, α₁)
                r_old = r
                r = add!!(r_old, Ax, -1)
                _release_if_unaliased!(r_old, (r, Ax, x, b, x₀, r_shadow, p, v, s, xhalf, t))
                _release_if_unaliased!(Ax, (r, x, b, x₀, r_shadow, p, v, s, xhalf, t))
                numops += 1

                normr_act = norm(r)
                if normr_act < tol
                    if alg.verbosity >= STARTSTOP_LEVEL
                        @info """BiCGStab linsolve converged at iteration $(numiter):
                        * norm of residual = $(normres2string(normr_act))
                        * number of operations = $numops"""
                    end
                    ret_x = x
                    ret_r = r
                    return (x, ConvergenceInfo(1, r, normr_act, numiter, numops))
                end
            end
            if numiter >= maxiter
                if alg.verbosity >= WARN_LEVEL
                    @warn """BiCGStab linsolve stopped without converging after $numiter iterations:
                    * norm of residual = $(normres2string(normr))
                    * number of operations = $numops"""
                end
                ret_x = x
                ret_r = r
                return (x, ConvergenceInfo(0, r, normr, numiter, numops))
            end
            if alg.verbosity >= EACHITERATION_LEVEL
                @info "BiCGStab linsolve in iteration $numiter: normres = $(normres2string(normr))"
            end
        end
    finally
        _release_if_unaliased!(r_shadow, (ret_x, ret_r, b, x₀))
        p !== nothing && _release_if_unaliased!(p, (ret_x, ret_r, b, x₀, r_shadow))
        v !== nothing && _release_if_unaliased!(v, (ret_x, ret_r, b, x₀, r_shadow, p))
        s !== nothing && _release_if_unaliased!(s, (ret_x, ret_r, b, x₀, r_shadow, p, v))
        xhalf !== nothing && _release_if_unaliased!(xhalf, (ret_x, ret_r, b, x₀, r_shadow, p, v, s))
        t !== nothing && _release_if_unaliased!(t, (ret_x, ret_r, b, x₀, r_shadow, p, v, s, xhalf))
        _release_if_unaliased!(x, (ret_x, ret_r, b, x₀, r_shadow, p, v, s, xhalf, t))
        _release_if_unaliased!(r, (ret_x, ret_r, b, x₀, r_shadow, p, v, s, xhalf, t, x))
    end
    error("unreachable")
end
