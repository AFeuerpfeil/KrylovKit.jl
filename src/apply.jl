apply(A::AbstractMatrix, x::AbstractVector) = A * x
apply(f, x) = f(x)

"""
    _supports_inplace_apply(op, x) -> Bool

Internal trait returning `true` when [`_apply_inplace!`](@ref) can write `apply(op, x)`
directly into a preallocated destination vector `y` of compatible type and shape without
allocating a new output buffer.

Defaults to `false` (arbitrary callable operators allocate their own output).
`AbstractMatrix` operators acting on mutable `AbstractVector`s (or `SubArray` views) return
`true` via `mul!(y, A, x)`. Downstream packages (e.g. `MPSKit`) may overload
`_supports_inplace_apply` and `_apply_inplace!` for custom linear-map types.
"""
@inline _supports_inplace_apply(op, x) = false
@inline _supports_inplace_apply(::AbstractMatrix, x::AbstractVector) =
    ismutabletype(typeof(x)) || x isa SubArray

"""
    _apply_inplace!(y, op, x) -> result_or_nothing

Internal hook to compute `apply(op, x)` into a solver-owned preallocated destination buffer
`y`, returning the filled vector (usually `y`) or `nothing` if in-place application is
unsupported for `(y, op, x)` (in which case KrylovKit falls back to `apply(op, x)`).

Safety contract for callers (KrylovKit):
- `y` is a solver-owned vector of the same space/type/shape as `apply(op, x)` (typically a
  recycled basis or residual slot).
- `y` is guaranteed not to alias `x`, caller inputs, returned values, or any live basis slot.
- `y` may contain arbitrary stale values (including `NaN`/`Inf`) from earlier iterations.

Contract for implementations (e.g. `MPSKit` transfer/derivative operators):
- Must also overload [`_supports_inplace_apply`](@ref) to return `true` for `(op, x)` so
  solvers enable solve-local slot pooling (without it, solvers do not retain dead vectors
  in a pool, keeping GPU peak memory unchanged).
- Must completely overwrite `y` without reading its prior contents (equivalent to `β = 0`
  in `mul!(y, A, x, true, false)`).
- Must not mutate `x`.
- Must return either `y` (mutated in place), a newly allocated vector `w !== y` (in which
  case KrylovKit recycles/releases `y`), or `nothing` to decline in-place execution.
- Should be numerically consistent with `apply(op, x)` (bit-identical where required).
"""
@inline _apply_inplace!(y, op, x) = nothing
@inline function _apply_inplace!(y::AbstractVector, A::AbstractMatrix, x::AbstractVector)
    return mul!(y, A, x)
end

@inline _apply_with_pool(operator, x, ::Nothing) = apply(operator, x)
@inline function _apply_with_pool(operator, x, pool::Vector)
    if !isempty(pool) && _supports_inplace_apply(operator, x)
        slot = pop!(pool)
        w = try
            _apply_inplace!(slot, operator, x)
        catch
            push!(pool, slot)
            rethrow()
        end
        if w !== nothing
            w !== slot && _pool_release!(pool, slot)
            return w
        end
        push!(pool, slot)
    end
    return apply(operator, x)
end

function apply(operator, x, α₀, α₁)
    y = apply(operator, x)
    if α₀ != zero(α₀) || α₁ != one(α₁)
        y_new = add!!(y, x, α₀, α₁)
        _release_if_unaliased!(y, (y_new, x))
        y = y_new
    end

    return y
end

# GKL, SVD, LSMR
apply_normal(A::AbstractMatrix, x::AbstractVector) = A * x
apply_adjoint(A::AbstractMatrix, x::AbstractVector) = A' * x
apply_normal((f, fadjoint)::Tuple{Any, Any}, x) = f(x)
apply_adjoint((f, fadjoint)::Tuple{Any, Any}, x) = fadjoint(x)
apply_normal(f, x) = f(x, Val(false))
apply_adjoint(f, x) = f(x, Val(true))

# generalized eigenvalue problem
genapply((A, B)::Tuple{Any, Any}, x) = (apply(A, x), apply(B, x))
genapply(f, x) = f(x)

# attempt type inference first but fall back to actual values if failed
function apply_scalartype(f, x, as::Number...)
    0 <= length(as) <= 2 || throw(ArgumentError("unknown type of function application"))
    Tfx = Base.promote_op(apply, typeof(f), typeof(x), typeof.(as)...)
    if Tfx !== Union{} && Tfx !== Any
        T = Base.promote_op(inner, typeof(x), Tfx)
        T <: Number && return T
    end
    # if this is reached, type inference failed due to instability or error
    # retry in value domain - will also give better stacktrace
    return typeof(inner(x, apply(f, x, as...)))
end

function genapply_scalartype(f, x)
    Tfx = Base.promote_op(genapply, typeof(f), typeof(x))
    if Tfx <: Tuple
        @assert length(fieldtypes(Tfx)) == 2
        Tfx1, Tfx2 = fieldtypes(Tfx)
        T1 = Base.promote_op(inner, typeof(x), Tfx1)
        T2 = Base.promote_op(inner, typeof(x), Tfx2)
        T = promote_type(T1, T2)
        T <: Number && return T
    end
    # if this is reached, type inference failed due to instability or error
    # retry in value domain - will also give better stacktrace
    fx1, fx2 = genapply(f, x)
    α1 = inner(x, fx1)
    α2 = inner(x, fx2)
    return promote_type(typeof(α1), typeof(α2))
end
