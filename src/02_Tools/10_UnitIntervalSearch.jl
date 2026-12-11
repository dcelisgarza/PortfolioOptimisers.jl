"""
    bisect_unit_interval(step, lo::Number, n_steps::Integer) -> Tuple{Number, Any}

Returns a point of `(max(lo, 0), 1]` at which `step` passes, and the value of `step` there.

The search starts from the interval between `lo` and one, and each bisection step halves it. The point is the upper end of the last interval, whose width is ``2^{-m}`` of the first one for ``m`` steps, the count `n_steps`. The lower end of that interval is the lower end of the search, or a point at which `step` fails.

A test can pass from some point up to one, and fail below it. The returned point is then the smallest one that passes, up to the width of the last interval. Another test can also pass at a smaller point, which the search does not find.

`step` returns `nothing` at a point that fails, and a value at a point that passes. A test that returns a `Bool` is the step `t -> test(t) || nothing`.

# Algorithm

 1. Raise `lo` to zero when it is negative, and set the upper end to one. `step` must pass at one, and the function does not call it there.
 2. When `lo` is one or more, the interval is empty. Return one and `nothing`, with no call.
 3. Call `step` at the middle of the interval. When it passes, the middle is the new upper end, and the function keeps the value of `step` there. When it fails, the middle is the new lower end.
 4. Repeat step 3 `n_steps` times, or until no number lies between the two ends.
 5. Return the upper end, and the value of `step` there. A caller that needs the value does not compute it again.

# Arguments

  - `step`: A function of the point that returns `nothing` or a value.
  - `lo`: The lower end of the interval. A negative value stands for zero.
  - $(arg_dict[:bisect_n_steps])

# Returns

  - `(x, val)`: The point, and the value of `step` at `x`. `val` is `nothing` when no call passes, and `x` is then one.

# Related

  - [`search_unit_interval`](@ref)
  - [`ConditionNumberAlpha`](@ref)
  - [`TylerShrinkage`](@ref)
"""
function bisect_unit_interval(step, lo::Number, n_steps::Integer)
    lo = max(lo, zero(lo))
    hi = one(lo)
    val = nothing
    if lo >= hi
        return hi, val
    end
    for _ in 1:n_steps
        mid = (lo + hi) / 2
        if !(lo < mid < hi)
            break
        end
        mid_val = step(mid)
        if isnothing(mid_val)
            lo = mid
        else
            hi, val = mid, mid_val
        end
    end
    return hi, val
end
"""
    search_unit_interval(step, lo::Number, n_steps::Integer) -> Tuple{Number, Any}

Returns a point of `[0, 1]` above `lo` at which `step` passes, and the value of `step` there.

[`bisect_unit_interval`](@ref) never returns the point zero. This function returns zero when `lo` is negative and `step` passes at zero.

# Algorithm

 1. When `lo` is negative, call `step` at zero. When it passes, return zero and its value.
 2. Otherwise, return the result of [`bisect_unit_interval`](@ref).

# Arguments

  - `step`: A function of the point that returns `nothing` or a value.
  - `lo`: The lower end of the search. A negative value lets the search take zero.
  - $(arg_dict[:bisect_n_steps]) The call at zero is not one of them.

# Returns

  - `(x, val)`: The point, and the value of `step` at `x`. `val` is `nothing` when no call passes, and `x` is then one.

# Related

  - [`bisect_unit_interval`](@ref)
  - [`ConditionNumberIntensity`](@ref)
"""
function search_unit_interval(step, lo::Number, n_steps::Integer)
    z = zero(lo)
    val = lo < z ? step(z) : nothing
    return isnothing(val) ? bisect_unit_interval(step, lo, n_steps) : (z, val)
end
