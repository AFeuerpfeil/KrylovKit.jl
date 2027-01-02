"""
    function expintegrator(A, t::Number, u₀, u₁, …; kwargs...)
    function expintegrator(A, t::Number, (u₀, u₁, …); kwargs...)
    function expintegrator(A, t::Number, (u₀, u₁, …), algorithm)

Compute ``y = ϕ₀(t*A)*u₀ + t*ϕ₁(t*A)*u₁ + t^2*ϕ₂(t*A)*u₂ + …``, where `A` is a general
linear map, i.e. a `AbstractMatrix` or just a general function or callable object and `u₀`,
`u₁` are of any Julia type with vector like behavior. Here, ``ϕ₀(z) = exp(z)`` and
``ϕⱼ₊₁ = (ϕⱼ(z) - 1/j!)/z``. In particular, ``y = x(t)`` represents the solution of the ODE
``ẋ(t) = A*x(t) + ∑ⱼ t^j/j! uⱼ₊₁`` with ``x(0) = u₀``.

!!! note

    When there are only input vectors `u₀` and `u₁`, `t` can equal `Inf`, in which the
    algorithm tries to evolve all the way to the fixed point `y = - A \\ u₁ + P₀ u₀` with
    `P₀` the projector onto the eigenspace of eigenvalue zero (if any) of `A`. If `A` has
    any eigenvalues with real part larger than zero, however, the solution to the ODE will
    diverge, i.e. the fixed point is not stable.

### Arguments:

The linear map `A` can be an `AbstractMatrix` (dense or sparse) or a general function or
callable object that implements the action of the linear map on a vector. If `A` is an
`AbstractMatrix`, `x` is expected to be an `AbstractVector`, otherwise `x` can be of any
type that behaves as a vector and supports the required methods (see KrylovKit docs).

The time parameter `t` can be real or complex, and it is better to choose `t` e.g. imaginary
and `A` hermitian, then to absorb the imaginary unit in an antihermitian `A`. For the
former, the Lanczos scheme is used to built a Krylov subspace, in which an approximation to
the exponential action of the linear map is obtained. The arguments `u₀`, `u₁`, … can be
of any type and should be in the domain of `A`.

### Return values:

The return value is always of the form `y, info = expintegrator(...)` with

  - `y`: the result of the computation, i.e.
    ``y = ϕ₀(t*A)*u₀ + t*ϕ₁(t*A)*u₁ + t^2*ϕ₂(t*A)*u₂ + …``

  - `info`: an object of type [`ConvergenceInfo`], which has the following fields

      + `info.converged::Int`: 0 or 1 if the solution `y` at time `t` was found with an
        error below the requested tolerance per unit time, i.e. if `info.normres <= tol * abs(t)`
      + `info.residual::Nothing`: value `nothing`, there is no concept of a residual in
        this case
      + `info.normres::Real`: a (rough) estimate of the total error accumulated in the
        solution
      + `info.numops::Int`: number of times the linear map was applied, i.e. number of times
        `f` was called, or a vector was multiplied with `A`
      + `info.numiter::Int`: number of times the Krylov subspace was restarted (see below)

### Keyword arguments:

Keyword arguments and their default values are given by:

  - `verbosity::Int = SILENT_LEVEL`: verbosity level, i.e. 
    - SILENT_LEVEL (suppress all messages)
    - WARN_LEVEL (only warnings)
    - STARTSTOP_LEVEL (one message with convergence info at the end)
    - EACHITERATION_LEVEL (progress info after every iteration)
    - EACHITERATION_LEVEL+ (all of the above and additional information about the Lanczos or Arnoldi iteration)
  - `krylovdim = 30`: the maximum dimension of the Krylov subspace that will be constructed.
    Note that the dimension of the vector space is not known or checked, e.g. `x₀` should
    not necessarily support the `Base.length` function. If you know the actual problem
    dimension is smaller than the default value, it is useful to reduce the value of
    `krylovdim`, though in principle this should be detected.
  - `tol = 1e-12`: the requested accuracy per unit time, i.e. if you want a certain
    precision `ϵ` on the final result, set `tol = ϵ/abs(t)`. If you work in e.g. single
    precision (`Float32`), you should definitely change the default value.
  - `maxiter::Int = 100`: the number of times the Krylov subspace can be rebuilt; see below
    for further details on the algorithms.
  - `issymmetric`: if the linear map is symmetric, only meaningful if `T<:Real`
  - `ishermitian`: if the linear map is hermitian
    The default value for the last two depends on the method. If an `AbstractMatrix` is
    used, `issymmetric` and `ishermitian` are checked for that matrix, otherwise the default
    values are `issymmetric = false` and `ishermitian = T <: Real && issymmetric`.
  - `eager::Bool = false`: if true, eagerly try to compute the result after every expansion
    of the Krylov subspace to test for convergence, otherwise wait until the Krylov subspace
    as dimension `krylovdim`. This can result in a faster return, for example if the total
    time for the evolution is quite small, but also has some overhead, as more computations
    are performed after every expansion step.

### Algorithm

The last method, without keyword arguments and the different vectors `u₀`, `u₁`, … in a
tuple, is the one that is finally called, and can also be used directly. Here, one
specifies the algorithm explicitly as either [`Lanczos`](@ref), for real symmetric or
complex hermitian linear maps, or [`Arnoldi`](@ref), for general linear maps. Note that
these names refer to the process for building the Krylov subspace, and that one can still
use complex time steps in combination with e.g. a real symmetric map.
"""
function expintegrator end

function expintegrator(A, t::Number, u₀, us...; kwargs...)
    Ts = typeof.(inner.((u₀, us...), (u₀,)))
    T = promote_type(typeof(t), Ts...)
    alg = eigselector(A, T; kwargs...)
    return expintegrator(A, t, (u₀, us...), alg)
end

function _exp_augmented(H::AbstractMatrix, K::Int, p::Int)
    return exp(H) # LinearAlgebra.exp! is type unstable for SubArray instances
end
function _exp_augmented(H::AbstractMatrix{T}, K::Int, p::Int) where {T <: LinearAlgebra.BlasFloat}
    # LinearAlgebra.exp! calls LAPACK.gebal!('B', M), which isolates the trailing p + 1
    # rows/columns and balances H[1:K, 1:K] alone. When row 1 is scaled by s < 1, the
    # isolated coupling H[1, K + 1] = 1 is inflated to 1 / s, forcing excess
    # scaling-and-squaring in exp! (amplifying roundoff for si ≲ 62 and overflowing
    # Int64 2^si for si >= 63). Applying the exact diagonal similarity
    # diag(I_K, s * I_{p + 1}) keeps the balanced coupling at 1.
    # For `Lanczos`, `rayleighquotient(fact)` is real `SymTridiagonal` (times `sgn * Δτ`),
    # so `gebal!` yields `sc == 1` and callers bypass this helper.
    M = Matrix(H)
    ilo, ihi, sc = LAPACK.gebal!('B', M)
    r = findfirst(!iszero, view(M, 1:K, K + 1))
    s = (r !== nothing && ilo <= r <= ihi) ? sc[r] : one(real(T))
    copyto!(M, H)
    if zero(s) < s < one(s)
        M[1, K + 1] = s
    end
    expH = LinearAlgebra.exp!(M)
    if zero(s) < s < one(s)
        # Note: for extreme `s` (especially in `Float32`), tiny entries can underflow to
        # zero during `exp!`'s internal unbalancing before being scaled back by `inv(s)`.
        rmul!(view(expH, 1:K, (K + 1):(K + p + 1)), inv(s))
    end
    return expH
end

@inline function _exp_release_if_unaliased!(
        x, u::Tuple, w::AbstractVector, max_w::Int, w₀, fact = nothing, extra = nothing
    )
    (x === w₀ || x === extra || _contains_id(x, u) || _vec_contains_ref_range(w, max_w, x)) &&
        return nothing
    if fact !== nothing && (x === residual(fact) || _basis_contains_ref(basis(fact), x))
        return nothing
    end
    release!(x)
    return nothing
end

@inline function _vec_contains_ref_assigned_range(vs::AbstractVector, stop::Int, x)
    @inbounds for i in 1:stop
        isassigned(vs, i) && vs[i] === x && return true
    end
    return false
end

@inline function _exp_pool_cap(pool_cap::Int, fact, w₀, u::Tuple, w::AbstractVector)
    pool_cap == 0 && return 0
    r = residual(fact)
    V = basis(fact)
    proto = V isa StridedBasis ? V.proto : nothing
    return (r === proto || r === w₀ || _contains_id(r, u) || _vec_contains_ref(w, r)) ? 0 : pool_cap
end

@inline function _release_fact_and_w!(state, keeps::Tuple, w::AbstractVector, max_w::Int)
    bases = _fact_bases(state)
    old_r = _fact_residual(state)
    @inbounds for j in 2:max_w
        isassigned(w, j) || continue
        wj = w[j]
        if wj !== old_r && !_contains_id(wj, keeps) && !_vec_contains_ref_assigned_range(w, j - 1, wj) &&
                !_any_basis_contains_ref(bases, wj)
            release!(wj)
        end
    end
    r_aliased = _any_basis_contains_ref(bases, old_r)
    _release_bases!(bases)
    if !r_aliased && !_contains_id(old_r, keeps)
        release!(old_r)
    end
    return nothing
end

function expintegrator(A, t::Number, u::Tuple, alg::Union{Lanczos, Arnoldi})
    @assert !isempty(u)
    p = max(1, length(u) - 1)

    # process initial vector and determine result type
    u₀ = first(u)
    β₀ = norm(u₀)
    Au₀ = apply(A, u₀) # used to determine return type
    numops = 1
    T = promote_type(typeof(t), (typeof.(inner.(u, (Au₀,))))...)
    S = real(T)
    w₀ = scale(u₀, one(T))

    # maxiter, krylovdim and related allocations
    maxiter = alg.maxiter
    @assert maxiter >= 1
    krylovdim = alg.krylovdim
    K = krylovdim
    HH = zeros(T, (krylovdim + p + 1, krylovdim + p + 1))

    # time step parameters
    η::S = alg.tol # tol is per unit time
    totalerr = zero(η)
    sgn = sign(t)
    τ::S = abs(t)
    if isfinite(τ)
        Δτ = τ  # don't try any clever initial guesses, rely on correction mechanism
        Δτmin = τ / alg.maxiter
        maxerr = τ * η
    else
        Δτ = oneunit(S)
        Δτmin = zero(S)
        maxerr = η
    end
    totaltimestring = @sprintf("%.2e", τ)

    # safety factors
    δ::S = 1.2
    γ::S = 0.8

    # initial vectors
    τ₀ = zero(τ)
    w = Vector{typeof(w₀)}(undef, p + 1)
    w[1] = w₀
    # reuse the result of apply computed earlier:
    if typeof(Au₀) === typeof(w₀) && !_contains_id(Au₀, u) && Au₀ !== w₀
        w[2] = Au₀
    else
        t_w = zerovector(w₀)
        w[2] = scale!!(t_w, Au₀, one(T))
        t_w !== w[2] && release!(t_w)
        _release_if_unaliased!(Au₀, (w[2], w₀, u...))
    end
    for j in 1:p
        if j > 1
            w[j + 1] = apply(A, w[j])
            numops += 1
        end
        lfac = 1
        for l in 0:(length(u) - 1 - j)
            w_prev = w[j + 1]
            w_new = add!!(w_prev, u[j + l + 1], (sgn * τ₀)^l / lfac)
            w[j + 1] = w_new
            w_prev !== w_new && _exp_release_if_unaliased!(w_prev, u, w, j + 1, w₀)
            lfac *= l + 1
        end
    end
    β = norm(w[p + 1])
    if β < η && p == 1
        if alg.verbosity >= STARTSTOP_LEVEL
            @info "expintegrate finished after 0 iterations, converged to fixed point up to error = $(normres2string(β))"
        end
        _release_if_unaliased!(w[2], (w₀, u...))
        return w₀, ConvergenceInfo(1, nothing, β, 0, numops)
    end

    # initialize iterator
    if alg isa Lanczos
        iter = LanczosIterator(A, w[p + 1], alg.orth; basis = alg.basis, maxdim = krylovdim)
    else
        iter = ArnoldiIterator(A, w[p + 1], alg.orth; basis = alg.basis, maxdim = krylovdim)
    end
    fact = initialize(iter; verbosity = alg.verbosity)
    numops += 1
    sizehint!(fact, krylovdim)

    # Solve-local recycling pool (cap=1 for concrete StridedBasis + in-place operators only;
    # ONB, non-copy-in, and custom copy-in bases remain unchanged).
    V0 = basis(fact)
    r0 = residual(fact)
    pool_cap = (alg.basis isa StridedBasisSpec && V0 isa StridedBasis && _supports_inplace_apply(A, r0)) ? 1 : 0
    pool = pool_cap > 0 ? sizehint!(Vector{eltype(V0)}(), 1) : nothing

    # start outer iteration loop
    numiter = 1
    return try
        _expintegrator_loop!(A, u, w, w₀, iter, fact, HH, p, T, S, maxiter, krylovdim, η, totalerr, sgn, τ, Δτ, Δτmin, maxerr, totaltimestring, δ, γ, τ₀, β, numops, numiter, alg, pool, pool_cap)
    finally
        _pool_drain!(pool)
        # Note: `w[2:p+1]` are assigned before entering `try`; guard with `isassigned`
        # defensively in case of partial initialization and deduplicate aliases against
        # `keeps`, `w`, `basis(fact)`, and `residual(fact)` without allocating.
        _release_fact_and_w!(fact, (w[1], u...), w, p + 1)
    end
end

function _expintegrator_loop!(A, u, w, w₀, iter, fact, HH, p::Int, ::Type{T}, ::Type{S}, maxiter::Int, krylovdim::Int, η, totalerr, sgn, τ, Δτ, Δτmin, maxerr, totaltimestring, δ, γ, τ₀, β, numops::Int, numiter::Int, alg, pool, pool_cap::Int) where {T, S}
    while true
        K = length(fact)
        V = basis(fact)

        if K == krylovdim
            if numiter < maxiter
                Δτ = min(Δτ, τ - τ₀)
                if isfinite(τ) # try to adapt minimal time step
                    Δτmin = (τ - τ₀) / (maxiter - numiter + 1)
                end
            else
                Δτ = τ - τ₀
            end

            # Small matrix exponential and error estimation
            H = fill!(view(HH, 1:(K + p + 1), 1:(K + p + 1)), zero(T))
            mul!(view(H, 1:K, 1:K), rayleighquotient(fact), sgn * Δτ)
            H[1, K + 1] = 1
            for i in 1:p
                H[K + i, K + i + 1] = 1
            end
            expH = alg isa Lanczos ? exp(H) : _exp_augmented(H, K, p)
            ϵ = abs(Δτ^p * β * normres(fact) * expH[K, K + p + 1])
            ω = ϵ / (Δτ * η)

            q::S = K / 2
            while numiter < maxiter && ω >= one(ω) && Δτ > Δτmin
                ϵ_prev = ϵ
                Δτ_prev = Δτ
                Δτ = max(Δτ * (γ / ω)^(1 / (q + 1)), Δτmin)
                H = fill!(view(HH, 1:(K + p + 1), 1:(K + p + 1)), zero(T))
                mul!(view(H, 1:K, 1:K), rayleighquotient(fact), sgn * Δτ)
                H[1, K + 1] = 1
                for i in 1:p
                    H[K + i, K + i + 1] = 1
                end
                expH = alg isa Lanczos ? exp(H) : _exp_augmented(H, K, p)
                ϵ = abs(Δτ^p * β * normres(fact) * expH[K, K + p + 1])
                ω = ϵ / (Δτ * η)
                q = max(zero(q), log(ϵ / ϵ_prev) / log(Δτ / Δτ_prev) - 1)
            end

            # take time step
            τ₀ = numiter < maxiter ? τ₀ + Δτ : τ # to avoid floating point errors
            totalerr += ϵ
            jfac = 1
            for j in 1:(p - 1)
                w_old = w₀
                w₀ = add!!(w_old, w[j + 1], (sgn * Δτ)^j / jfac)
                w[1] = w₀
                w_old !== w₀ && _exp_release_if_unaliased!(w_old, u, w, p + 1, w₀, fact)
                jfac *= (j + 1)
            end
            w_old = w[p + 1]
            w_new = unproject!!(w_old, basis(fact), view(expH, 1:K, K + p))
            w[p + 1] = w_new
            w_old !== w_new && _exp_release_if_unaliased!(w_old, u, w, p + 1, w₀, fact)
            # add first correction
            w_old = w[p + 1]
            w_new = add!!(w_old, residual(fact), expH[K, K + p + 1])
            w[p + 1] = w_new
            w_old !== w_new && _exp_release_if_unaliased!(w_old, u, w, p + 1, w₀, fact)
            w_old = w₀
            w₀ = add!!(w_old, w[p + 1], β * (sgn * Δτ)^p)
            w[1] = w₀
            w_old !== w₀ && _exp_release_if_unaliased!(w_old, u, w, p + 1, w₀, fact)

            # increase time step for next iteration:
            if ω < γ
                Δτ *= (γ / ω)^(1 / (q + 1))
            end
        elseif normres(fact) <= ((τ - τ₀) * η) || alg.eager
            # Small matrix exponential and error estimation
            H = fill!(view(HH, 1:(K + p + 1), 1:(K + p + 1)), zero(T))
            mul!(view(H, 1:K, 1:K), rayleighquotient(fact), sgn * (τ - τ₀))
            H[1, K + 1] = 1
            for i in 1:p
                H[K + i, K + i + 1] = 1
            end
            expH = alg isa Lanczos ? exp(H) : _exp_augmented(H, K, p)
            ϵ = abs((τ - τ₀)^p * β * normres(fact) * expH[K, K + p + 1])
            ω = ϵ / ((τ - τ₀) * η)
            if ω < one(ω)
                # take time step
                totalerr += ϵ
                jfac = 1
                for j in 1:(p - 1)
                    w_old = w₀
                    w₀ = add!!(w_old, w[j + 1], (sgn * (τ - τ₀))^j / jfac)
                    w[1] = w₀
                    w_old !== w₀ && _exp_release_if_unaliased!(w_old, u, w, p + 1, w₀, fact)
                    jfac *= (j + 1)
                end
                w_old = w[p + 1]
                w_new = unproject!!(w_old, basis(fact), view(expH, 1:K, K + p))
                w[p + 1] = w_new
                w_old !== w_new && _exp_release_if_unaliased!(w_old, u, w, p + 1, w₀, fact)
                # add first correction
                w_old = w[p + 1]
                w_new = add!!(w_old, residual(fact), expH[K, K + p + 1])
                w[p + 1] = w_new
                w_old !== w_new && _exp_release_if_unaliased!(w_old, u, w, p + 1, w₀, fact)
                w_old = w₀
                w₀ = add!!(w_old, w[p + 1], β * (sgn * (τ - τ₀))^p)
                w[1] = w₀
                w_old !== w₀ && _exp_release_if_unaliased!(w_old, u, w, p + 1, w₀, fact)
                τ₀ = τ
            end
        end
        if τ₀ >= τ
            if totalerr <= maxerr
                if alg.verbosity >= STARTSTOP_LEVEL
                    @info """expintegrate finished after $numiter iterations:
                    * total error = $(normres2string(totalerr))
                    * number of operations = $numops"""
                end
                return w₀, ConvergenceInfo(1, nothing, totalerr, numiter, numops)
            else
                if alg.verbosity >= WARN_LEVEL
                    @warn """expintegrate did not reach sufficiently small error after $numiter iterations:
                    * total error = $(normres2string(totalerr))
                    * number of operations = $numops"""
                end
                return w₀, ConvergenceInfo(0, nothing, totalerr, numiter, numops)
            end
        end
        if K < krylovdim
            step_cap = _exp_pool_cap(pool_cap, fact, w₀, u, w)
            fact = expand!(iter, fact; verbosity = alg.verbosity, pool = pool, pool_cap = step_cap)
            numops += 1
        else
            for j in 1:p
                w_old = w[j + 1]
                wj = w[j]
                w_new = if _supports_inplace_apply(A, wj) &&
                        w_old !== w₀ && w_old !== wj && !_contains_id(w_old, u) &&
                        !_vec_contains_ref_range(w, j, w_old) &&
                        !_vec_contains_ref(view(w, (j + 2):(p + 1)), w_old) &&
                        w_old !== residual(fact) &&
                        !_basis_contains_ref(basis(fact), w_old)
                    res = _apply_inplace!(w_old, A, wj)
                    res === nothing ? apply(A, wj) : res
                else
                    apply(A, wj)
                end
                numops += 1
                lfac = 1
                for l in 0:(length(u) - 1 - j)
                    w_prev = w_new
                    w_new = add!!(w_prev, u[j + l + 1], (sgn * τ₀)^l / lfac)
                    if w_prev !== w_new && w_prev !== w_old
                        _exp_release_if_unaliased!(w_prev, u, w, p + 1, w₀, fact, w_new)
                    end
                    lfac *= l + 1
                end
                w[j + 1] = w_new
                if w_old !== w_new && w_old !== wj
                    _exp_release_if_unaliased!(w_old, u, w, p + 1, w₀, fact)
                end
            end
            β = norm(w[p + 1])
            if β < η && p == 1 # w₀ is fixed point of ODE
                if alg.verbosity >= STARTSTOP_LEVEL
                    @info "expintegrate finished after $numiter iterations, converged to fixed point up to error = $(normres2string(totalerr))"
                end
                return w₀, ConvergenceInfo(1, nothing, β, numiter, numops)
            end

            if alg.verbosity >= EACHITERATION_LEVEL
                timestring = @sprintf("%.2e", τ₀)
                @info "expintegrate in iteration $numiter: reached time $timestring of $totaltimestring, total error = $(normres2string(totalerr))"
            end

            if alg isa Lanczos
                iter = LanczosIterator(A, w[p + 1], alg.orth; basis = alg.basis, maxdim = krylovdim)
            else
                iter = ArnoldiIterator(A, w[p + 1], alg.orth; basis = alg.basis, maxdim = krylovdim)
            end
            step_cap = _exp_pool_cap(pool_cap, fact, w₀, u, w)
            fact = initialize!(iter, fact; verbosity = alg.verbosity, pool = pool, pool_cap = step_cap)
            numops += 1
            numiter += 1
        end
    end
end
