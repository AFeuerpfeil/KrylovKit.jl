function lssolve(operator, b, alg::LSMR, λ_::Real = 0)
    # Initialisation: determine number type
    u₀ = b
    v₀ = apply_adjoint(operator, u₀)
    T = typeof(inner(v₀, v₀) / inner(u₀, u₀))
    u = scale(u₀, one(T))
    v = scale(v₀, one(T))
    β = norm(u)
    S = typeof(β)
    tol::S = alg.tol

    # Check for early return, before normalising: ‖Aᴴb‖ = α * β vanishes whenever
    # `b` or `Aᴴb` does, and then `x = 0` solves the (damped) least-squares problem
    absζ̄ = norm(v)
    if absζ̄ <= tol
        if alg.verbosity > STARTSTOP_LEVEL
            @info """LSMR lssolve converged without any iterations:
            * ‖b - A * x ‖ = $(normres2string(β))
            * ‖[b - A * x; λ * x] ‖ = $(normres2string(β))
            * ‖ Aᴴ(b - A x) - λ^2 x ‖ = $(normres2string(absζ̄))
            * number of operations = 1"""
        end
        x_zero = zerovector(v)
        _release_if_unaliased!(v₀, (u₀, u, v, x_zero))
        _release_if_unaliased!(v, (u₀, u, x_zero))
        return (x_zero, ConvergenceInfo(1, u, absζ̄, 0, 1))
    elseif alg.verbosity >= STARTSTOP_LEVEL
        @info "LSMR lssolve starts with convergence measure ‖ Aᴴ(b - A x) - λ^2 x ‖ = $(normres2string(absζ̄))"
    end

    _release_if_unaliased!(v₀, (u₀, u, v))
    u = scale!!(u, 1 / β)
    v = scale!!(v, 1 / β)
    α = norm(v)
    v = scale!!(v, 1 / α)

    K = alg.krylovdim
    V = allocate_basis(alg.basis, v, K)
    push!(V, v)
    Vv = zeros(T, K) # storage for reorthogonalization

    # Scalar variables for the bidiagonalization
    ᾱ = α
    ζ̄ = α * β
    ρ = one(S)
    θ = zero(S)
    ρ̄ = one(S)
    c̄ = one(S)
    s̄ = zero(S)

    absζ̄ = abs(ζ̄)

    # Vector variables
    x = zerovector(v)
    h = scale(v, one(T)) # we need h to be a copy of v when we reuse v₀ in the reorthogonalisation
    h̄ = zerovector(v)

    r = scale(u, β)
    Ah = zerovector(u)
    Ah̄ = zerovector(u)

    # Algorithm parameters
    numiter = 0
    numops = 1 # One (adjoint) function application for v
    maxiter = alg.maxiter
    λ::S = convert(S, λ_)

    return try
        _lsmr_loop!(operator, u₀, V, Vv, K, u, v, copies_on_push(typeof(V)) ? v : nothing, x, r, h, h̄, Ah, Ah̄, α, β, ᾱ, ρ, ρ̄, θ, c̄, s̄, ζ̄, tol, maxiter, λ, numops, numiter, alg)
    finally
        release_basis!(V)
        copies_on_push(typeof(V)) && _release_if_unaliased!(v, (u₀,))
    end
end

function _lsmr_loop!(operator, u₀, V, Vv, K, u, v, v_proto, x, r, h, h̄, Ah, Ah̄, α, β, ᾱ, ρ, ρ̄, θ, c̄, s̄, ζ̄, tol, maxiter, λ, numops, numiter, alg)
    ret_x = nothing
    ret_r = nothing
    try
        while true
            numiter += 1
            Av = apply_normal(operator, v)
            numops += 1
            Ah = add!!(Ah, Av, 1, -θ / ρ)

            # βₖ₊₁ uₖ₊₁ = A vₖ - αₖ uₖ₊₁
            u_old = u
            u = add!!(Av, u, -α)
            if u_old !== v && u_old !== v_proto && !_basis_contains_ref(V, u_old)
                _release_if_unaliased!(u_old, (u, u₀, x, r, h, h̄, Ah, Ah̄))
            end
            if Av !== u_old && Av !== v && Av !== v_proto && !_basis_contains_ref(V, Av)
                _release_if_unaliased!(Av, (u, u₀, x, r, h, h̄, Ah, Ah̄))
            end
            β = norm(u)
            if β > tol
                u = scale!!(u, 1 / β)
                # αₖ₊₁ vₖ₊₁ = Aᴴ uₖ₊₁ - βₖ₊₁ vₖ
                v_old = v
                Atu = apply_adjoint(operator, u)
                v = add!!(Atu, v_old, -β)
                numops += 1
                if Atu !== v_old && Atu !== v_proto && !_basis_contains_ref(V, Atu)
                    _release_if_unaliased!(Atu, (v, u₀, u, x, r, h, h̄, Ah, Ah̄))
                end
                if v_old !== v && v_old !== v_proto && !_basis_contains_ref(V, v_old)
                    _release_if_unaliased!(v_old, (u₀, u, x, r, h, h̄, Ah, Ah̄))
                end
                # Reorthogonalize v against previous vectors
                if K > 1
                    v, = orthogonalize!!(v, V, view(Vv, 1:length(V)), alg.orth)
                end

                α = norm(v)
                if α > tol
                    v = scale!!(v, 1 / α)
                    # add new vector to subspace at position numiter+1
                    if length(V) < K
                        push!(V, v)
                    else
                        slot = mod1(numiter + 1, K)
                        # `apply_normal` may return its input, so `u` can alias the evicted slot
                        if V isa OrthonormalBasis && V.basis[slot] === u
                            V.basis[slot] = v
                        else
                            _replace_slot!(V, slot, v)
                        end
                    end
                end
            end

            # Construct rotation P̂ₖ
            α̂ = hypot(ᾱ, λ) # α̂ₖ = sqrt(ᾱₖ^2 + λ^2)
            ĉ = ᾱ / α̂ # ĉ = ᾱₖ / α̂ₖ
            ŝ = λ / α̂ # ŝₖ = λ / α̂ₖ

            # Use a plane rotation Pₖ to turn Bₖ to Rₖ
            ρold = ρ # ρₖ₋₁
            ρ = hypot(α̂, β) # ρₖ
            c = α̂ / ρ # cₖ = α̂ₖ / ρₖ
            s = β / ρ # sₖ = βₖ₊₁ / ρₖ
            θ = s * α # θₖ₊₁ = sₖ * αₖ₊₁
            ᾱ = c * α # ᾱₖ₊₁ = cₖ * αₖ₊₁

            # Use a plane rotation P̄ₖ to turn Rₖᵀ to R̄ₖ
            ρ̄old = ρ̄ # ρ̄ₖ₋₁
            θ̄ = s̄ * ρ # θ̄ₖ = s̄ₖ₋₁ * ρₖ
            c̄ρ = c̄ * ρ # c̄ₖ₋₁ * ρₖ
            ρ̄ = hypot(c̄ρ, θ) # ρ̄ₖ = sqrt((c̄ₖ₋₁ * ρₖ)^2 + θₖ₊₁^2)
            c̄ = c̄ρ / ρ̄ # c̄ₖ = c̄ₖ₋₁ * ρₖ / ρ̄ₖ
            s̄ = θ / ρ̄ # s̄ₖ = θₖ₊₁ / ρ̄ₖ
            ζ = c̄ * ζ̄ # ζₖ = c̄ₖ * ζ̄_{k}
            ζ̄ = -s̄ * ζ̄ # ζ̄ₖ₊₁ = -s̄ₖ * ζ̄ₖ

            # Update h, h̄, x
            h̄ = add!!(h̄, h, 1, -θ̄ * ρ / (ρold * ρ̄old)) # h̄ₖ = hₖ - θ̄ₖ * ρₖ / (ρₖ₋₁ * ρ̄ₖ₋₁) * h̄ₖ₋₁
            Ah̄ = add!!(Ah̄, Ah, 1, -θ̄ * ρ / (ρold * ρ̄old)) # h̄ₖ = hₖ - θ̄ₖ * ρₖ / (ρₖ₋₁ * ρ̄ₖ₋₁) * h̄ₖ₋₁

            x = add!!(x, h̄, ζ / (ρ * ρ̄)) # xₖ = xₖ₋₁ + ζₖ / (ρₖ * ρ̄ₖ) * h̄ₖ
            r = add!!(r, Ah̄, -ζ / (ρ * ρ̄)) # rₖ = rₖ₋₁ - ζₖ / (ρₖ * ρ̄ₖ) * Ah̄ₖ

            h = add!!(h, v, 1, -θ / ρ) # hₖ₊₁ = vₖ₊₁ - θₖ₊₁ / ρₖ * hₖ
            # Ah is updated in the next iteration when A v is computed

            absζ̄ = abs(ζ̄)
            if absζ̄ <= tol
                if alg.verbosity >= STARTSTOP_LEVEL
                    @info """LSMR lssolve converged at iteration $numiter:
                    * ‖ b - A x ‖ = $(normres2string(norm(r)))
                    * ‖ x ‖ = $(normres2string(norm(x)))
                    * ‖ Aᴴ(b - A x) - λ^2 x ‖ = $(normres2string(absζ̄))
                    * number of operations = $numops"""
                end
                ret_x = x
                ret_r = r
                return (x, ConvergenceInfo(1, r, absζ̄, numiter, numops))
            end
            if numiter >= maxiter
                if alg.verbosity >= WARN_LEVEL
                    @warn """LSMR lssolve finished without converging after $numiter iterations:
                    * ‖ b - A x ‖ = $(normres2string(norm(r)))
                    * ‖ x ‖ = $(normres2string(norm(x)))
                    * ‖ Aᴴ(b - A x) - λ^2 x ‖ = $(normres2string(absζ̄))
                    * number of operations = $numops"""
                end
                ret_x = x
                ret_r = r
                return (x, ConvergenceInfo(0, r, absζ̄, numiter, numops))
            end
            if alg.verbosity >= EACHITERATION_LEVEL
                @info "LSMR lssolve in iter $numiter: convergence measure ‖ Aᴴ(b - A x) - λ^2 x ‖ = $(normres2string(absζ̄))"
            end
        end
    finally
        (u === v_proto || _basis_contains_ref(V, u)) || _release_if_unaliased!(u, (ret_x, ret_r, u₀))
        (v === v_proto || _basis_contains_ref(V, v)) || _release_if_unaliased!(v, (ret_x, ret_r, u₀, u))
        _release_if_unaliased!(h, (ret_x, ret_r, u₀, u, v, v_proto))
        _release_if_unaliased!(h̄, (ret_x, ret_r, u₀, u, v, v_proto, h))
        _release_if_unaliased!(Ah, (ret_x, ret_r, u₀, u, v, v_proto, h, h̄))
        _release_if_unaliased!(Ah̄, (ret_x, ret_r, u₀, u, v, v_proto, h, h̄, Ah))
        _release_if_unaliased!(x, (ret_x, ret_r, u₀, u, v, v_proto, h, h̄, Ah, Ah̄))
        _release_if_unaliased!(r, (ret_x, ret_r, u₀, u, v, v_proto, h, h̄, Ah, Ah̄, x))
    end
    error("unreachable")
end
