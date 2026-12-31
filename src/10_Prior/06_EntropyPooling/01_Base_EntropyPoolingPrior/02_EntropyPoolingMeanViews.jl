"""
    add_ep_constraint!(epc::AbstractDict, lhs::MatNum, rhs::VecNum, key::Symbol)

Add an entropy pooling view constraint to the constraint dictionary.

`add_ep_constraint!` normalises a constraint block and adds it to the entropy pooling constraint dictionary `epc`. If `epc` already holds a block under the same key, the function appends the new block to that block.

Every view that is linear in the posterior probabilities goes into `epc` as a block ``(\\mathbf{A},\\, \\boldsymbol{B})`` of the system ``\\mathbf{A} \\boldsymbol{p} = \\boldsymbol{B}`` or ``\\mathbf{A} \\boldsymbol{p} \\leq \\boldsymbol{B}``. The key names the sense of the block, and the optimiser reads the block by that key.

# Mathematical definition

The function divides each row by the norm of its left-hand side. This does not change what the row states:

```math
\\begin{align}
\\tilde{\\boldsymbol{a}}_{i} &= \\dfrac{\\boldsymbol{a}_{i}}{\\lVert \\boldsymbol{a}_{i} \\rVert_{2}}\\,, \\\\
\\tilde{B}_{i} &= \\dfrac{B_{i}}{\\lVert \\boldsymbol{a}_{i} \\rVert_{2}}\\,.
\\end{align}
```

The inner solve stops on one tolerance for every row. With a norm of its own, the row of a bond has the same weight as the row of a stock.

Where:

  - $(math_dict[:A])
  - $(math_dict[:B])
  - $(math_dict[:ep_post_probs])
  - ``\\boldsymbol{a}_{i}``, ``B_{i}``: Row ``i`` of ``\\mathbf{A}`` and entry ``i`` of ``\\boldsymbol{B}``.

# Algorithm

 1. Leave out each row of `lhs` that is zero in every scenario, and its entry of `rhs`. No posterior moves the left-hand side of such a row. When no row remains, return with no change of `epc`.
 2. Calculate the norm of each row of `lhs` into `sc`. Each one is positive, because no row is zero.
 3. Divide each row of `lhs` and its entry of `rhs` by its norm. The result is the normalised block.
 4. Store the pair under `key` when `epc` holds no such key.
 5. Otherwise, stack the normalised `lhs` under the block that `epc` holds, and append `rhs` to the right-hand side of that block.

The function does not read the target of a row that it leaves out. The caller of an `:eq` or an `:ineq` block refuses a zero row whose target is not met, with [`ep_assert_attainable_rows`](@ref). The optimiser relaxes a `:feq` row, so a zero row under that key adds only a constant to the penalty. The rows of the tail views below the level one are never zero. The test for zero is exact, and the division by the norm gives noise of any size the size one. The caller first sets a row that holds only rounding noise to zero, with [`zero_round_off_rows!`](@ref).

# Arguments

  - `epc`: Dictionary of entropy pooling constraints, which maps each key to an `(lhs, rhs)` pair.
  - `lhs`: Left-hand side constraint matrix.
  - `rhs`: Right-hand side constraint vector.
  - `key`: Key of the sense of the block, one of `:eq`, `:ineq`, `:feq`, `:cvar_eq` and `:cvar_ineq`.

# Returns

  - `nothing`: The function mutates `epc` in place.

# Related

  - [`entropy_pooling`](@ref)
  - [`ep_assert_attainable_rows`](@ref)
  - [`zero_round_off_rows!`](@ref)
  - [`MeucciEntropyPoolingPrior`](@ref)
"""
function add_ep_constraint!(epc::AbstractDict, lhs::MatNum, rhs::VecNum, key::Symbol)
    # A row that is zero in every scenario states `0 == b` or `0 <= b`, which no posterior
    # moves. A block of such rows has a zero norm, and the division made it `NaN` (#2978).
    if any(iszero, eachrow(lhs))
        keep = findall(!iszero, eachrow(lhs))
        if isempty(keep)
            return nothing
        end
        return add_ep_constraint!(epc, lhs[keep, :], rhs[keep], key)
    end
    #! Each row has a norm of its own. The inner solve stops on one tolerance for every row, so
    #! one norm for the block left the row of a small asset with no weight: the variance view
    #! of a bond beside a stock of 1000 times its volatility missed by 24 %. See issue #3269.
    sc = LinearAlgebra.norm.(eachrow(lhs))
    lhs = lhs ./ sc
    rhs = rhs ./ sc
    epc[key] = if !haskey(epc, key)
        (lhs, rhs)
    else
        (vcat(epc[key][1], lhs), append!(epc[key][2], rhs))
    end
    return nothing
end
"""
    zero_round_off_row!(y::AbstractVector{<:Real}, b::Real, a::VecNum, Z::MatNum,
                        d::Option{<:VecNum} = nothing) -> Real

Set one view row that is round-off of its own terms to zero, and return its target, which is zero when that is round-off too.

A view row is the product of the coefficients of the view and the scenario series of its assets. The terms can cancel in every scenario, as in `0.3*B + 0.7*C - B` on two assets with the same returns. Every posterior then meets the view, and the row holds only the rounding of the product. [`add_ep_constraint!`](@ref) divides a row by its norm, which gives that noise the size one in every number type. It drops the zero row that this function leaves.

The bound comes from the terms of the row, so a view with small coefficients or a small target keeps its row. The function does not change:

  - A row with at least one scenario above its bound.
  - A row of one asset, because one term has no cancellation.
  - A row whose returns already hold rounding, such as the returns of two price series with a constant ratio. That rounding has the size of one, not of the returns.
  - A row whose coefficient cancels in part, as in `10*B - 9.3*B - 0.7*C`. The coefficient of `B` holds the rounding of `10*B`. Write each asset once.

# Mathematical definition

The row is round-off when it meets the bound of a sum of its terms in every scenario:

```math
\\begin{align}
\\left\\lvert y_{t} \\right\\rvert &\\leq n\\, u \\sum_{i = 1}^{N} \\left\\lvert a_{i} z_{i,\\,t} \\right\\rvert\\,, \\quad \\forall\\, t = 1,\\ldots,T\\,.
\\end{align}
```

Where:

  - ``y_{t}``: Entry of the row at scenario ``t``, the computed value of ``\\sum_{i} a_{i} z_{i,\\,t}`` or its negative.
  - ``a_{i}``: Coefficient of asset ``i`` in the view.
  - ``z_{i,\\,t}``: Series of the statistic of asset ``i`` at scenario ``t``, such as the return for a mean view.
  - ``n``: Number of coefficients of the view that are not zero.
  - ``u``: The [`round_off_unit`](@ref) of the type of the row.
  - $(math_dict[:T])
  - $(math_dict[:N])

# Algorithm

 1. Count the nonzero coefficients of `a`, and multiply the count by the [`round_off_unit`](@ref). The result is `tol`.
 2. Compare each entry of the row with `tol` times the sum of the absolute terms of its scenario. Stop at the first scenario above its bound, and return `b`.
 3. When every scenario is under its bound, set the row to zero. A `prior(...)` reference puts a rounding of the same size into the target. Return zero too when the target is at most `tol` times `s`, and `b` otherwise. Here `s` sums the absolute coefficient of each asset times the largest absolute entry of its series, plus its entry of `d`.

# Arguments

  - `y`: The row, one entry for each scenario. The function changes it in place.
  - `b`: Target of the row.
  - `a`: Coefficients of the view, one for each asset.
  - `Z`: Series of the statistic, one row for each asset and one column for each scenario.
  - `d`: Constant of each asset that the target holds and the scenarios do not, the residual variance of a variance view, or `nothing`.

# Returns

  - `b::Real`: The target of the row, or zero.

# Related

  - [`zero_round_off_rows!`](@ref): the same rule for each row of a block.
  - [`add_ep_constraint!`](@ref)
  - [`round_off_unit`](@ref)
  - [`zero_round_off_sum`](@ref): the same rule for a coefficient.
  - [`ep_add_mean_loss_view!`](@ref)
"""
function zero_round_off_row!(y::AbstractVector{<:Real}, b::Real, a::VecNum, Z::MatNum,
                             d::Option{<:VecNum} = nothing)::Real
    tol = count(!iszero, a) * round_off_unit(eltype(y))
    # A `NaN` entry is under no bound, so its row stays.
    if !all(t -> abs(y[t]) <= tol * sum(i -> abs(a[i] * Z[i, t]), eachindex(a)),
            eachindex(y))
        return b
    end
    fill!(y, zero(eltype(y)))
    s = sum(eachindex(a)) do i
        di = isnothing(d) ? zero(eltype(Z)) : abs(d[i])
        return abs(a[i]) * (maximum(abs, view(Z, i, :)) + di)
    end
    return abs(b) <= tol * s ? zero(b) : b
end
"""
    zero_round_off_rows!(lhs::AbstractMatrix{<:Real}, rhs::AbstractVector{<:Real},
                         A::MatNum, Z::MatNum, d::Option{<:VecNum} = nothing) -> Nothing

Set each row of a view block that is round-off of its own terms to zero, with its target when that is round-off too.

[`zero_round_off_row!`](@ref) states the bound and the rows that keep their noise.

# Arguments

  - `lhs`: Left-hand side block, the product of `A` and `Z`, one row for each view and one column for each scenario.
  - `rhs`: Target of each row.
  - `A`: Coefficient matrix, one row for each view and one column for each asset.
  - `Z`: Series of the statistic, one row for each asset and one column for each scenario.
  - `d`: Constant of each asset that the target holds and the scenarios do not, the residual variance of a variance view, or `nothing`.

# Returns

  - `nothing`: The function changes `lhs` and `rhs` in place.

# Related

  - [`zero_round_off_row!`](@ref)
  - [`add_ep_constraint!`](@ref)
  - [`ep_mu_views!`](@ref)
  - [`ep_sigma_views!`](@ref)
  - [`ep_sk_views!`](@ref)
  - [`ep_kt_views!`](@ref)
"""
function zero_round_off_rows!(lhs::AbstractMatrix{<:Real}, rhs::AbstractVector{<:Real},
                              A::MatNum, Z::MatNum, d::Option{<:VecNum} = nothing)::Nothing
    for k in eachindex(rhs)
        rhs[k] = zero_round_off_row!(view(lhs, k, :), rhs[k], view(A, k, :), Z, d)
    end
    return nothing
end
"""
    ep_assert_attainable_rows(lhs::MatNum, rhs::VecNum, key::Symbol,
                              w::Option{<:VecNum}, label, name::AbstractString)

Refuse a view row that no reweighting of the scenarios can meet.

A row of a block in the entropy pooling constraint dictionary states ``\\sum_{t} p_{t} y_{t} \\lessgtr b``, where ``y`` is the row of `lhs`. The posterior probabilities sum to one, so the left-hand side is an average of ``y``, and it is between the smallest and the largest entry of ``y``. The posterior of entropy pooling puts no mass where the prior puts none, so only the entries at a positive prior probability count. For each row, the band is exact. A target on the edge of the band needs all the mass on the scenarios at that edge. The dual of the problem then has no finite solution, so the method refuses the edge too, as [`ep_assert_reachable_view`](@ref) does for a tail view whose measure meets the edge only in a limit. A row that is constant on the support has no edge: every posterior meets it when the prior does, and none meets it otherwise.

Without this check, the dual solve of such a row runs to an unbounded multiplier, and the posterior weights overflow. The first consumer of the weights then fails with an error that names neither the view nor the bound.

# Algorithm

 1. For each row `k` of `lhs`, read `lo` and `hi` with `extrema` over a view of the row. When `w` is not `nothing`, read only the entries at `w > 0`. Neither step copies the row or makes a mask.
 2. When `lo == hi`, the row is constant on the support. When `key` is `:eq`, raise an error unless `rhs[k] == lo`. Otherwise, raise an error unless `lo <= rhs[k]`.
 3. When `lo < hi` and `key` is `:eq`, raise an error unless `lo < rhs[k] < hi`. Otherwise, the row is `<=`, and raise an error unless `lo < rhs[k]`.

# Arguments

  - `lhs`: Left-hand side block, one row for each view and one column for each scenario.
  - `rhs`: Right-hand side vector, one target for each row of `lhs`.
  - `key`: Sense of the block, `:eq` or `:ineq`. An `:ineq` row is `<=`.
  - `w`: Prior probabilities of the scenarios, or `nothing` to count every scenario. A caller resolves an [`AbstractDynamicWeights`](@ref) with [`get_observation_weights`](@ref) first.
  - `label`: Callable that takes the index `k` of a row and returns its view, for the error message. The method calls it only for a row that it refuses.
  - `name`: The name of the view family, for the error message.

# Validation

  - If `key` is `:eq`, `lo < rhs[k] < hi` for every row `k`. Else `lo < rhs[k]`. A row that is constant on the support, `lo == hi`, needs `rhs[k] == lo` under `:eq` and `lo <= rhs[k]` under `:ineq`. A row that breaks this raises a `DomainError` that names the view and the band.

# Returns

  - `nothing`.

# Related

  - [`ep_assert_reachable_view`](@ref)
  - [`add_ep_constraint!`](@ref)
  - [`ep_mu_views!`](@ref)
"""
function ep_assert_attainable_rows(lhs::MatNum, rhs::VecNum, key::Symbol,
                                   w::Option{<:VecNum}, label, name::AbstractString)
    for k in eachindex(rhs)
        row = view(lhs, k, :)
        # Only the support of `w` bounds the band: a posterior puts no mass where the prior
        # puts none (#1260).
        lo, hi = if isnothing(w)
            extrema(row)
        else
            extrema(y for (y, wt) in zip(row, w) if wt > zero(wt))
        end
        b = rhs[k]
        # A row that is constant on the support holds at every posterior when the prior
        # meets it, so its edge is no edge.
        flat = b == lo == hi
        @argcheck((lo < b || flat) && (key != :eq || b < hi || flat),
                  DomainError(b,
                              "The $(name) view `$(label(k))` cannot be met: its row states a weighted average of the scenarios $(ifelse(key == :eq, "==", "<=")) $(b), and every reweighting of the scenarios at a positive prior probability keeps that average $(ifelse(lo == hi, "at $(lo)", "inside the open interval ($(lo), $(hi))")). Move the target into that band, or use a prior whose scenarios spread wider."))
    end
    return nothing
end
"""
    ep_view_row_label(A::MatNum, B::VecNum, k::Integer, key::Symbol, sets::UniverseSets)

Write the view that one row of a linear constraint block states.

A block of [`get_linear_constraints`](@ref) keeps no equation for its rows. This method writes row `k` again from its coefficients, the names of the universe and its target, for the error message of [`ep_assert_attainable_rows`](@ref). An `:ineq` row is `<=`, because the parser negates a `>=` row.

# Arguments

  - `A`: Coefficient matrix of the block, one row for each view and one column for each asset.
  - `B`: Target of each row.
  - `k`: Index of the row.
  - `key`: Sense of the block, `:eq` or `:ineq`.
  - `sets`: Universe sets that name the columns of `A`.

# Returns

  - `label::String`: The view of row `k`, such as `"1.0*A1 == 0.003"`.

# Related

  - [`ep_assert_attainable_rows`](@ref)
"""
function ep_view_row_label(A::MatNum, B::VecNum, k::Integer, key::Symbol,
                           sets::UniverseSets)
    nx = sets.dict[sets.xkey]
    terms = join(("$(A[k, i])*$(nx[i])" for i in axes(A, 2) if !iszero(A[k, i])), " + ")
    return "$(terms) $(ifelse(key == :eq, "==", "<=")) $(B[k])"
end
"""
    announce_ep_departures(ni::VecStr, ledger::VecStr, viewless::Bool) -> Nothing

Report, once for each entropy pooling fit, the assets that left the investable universe and the views that their departure removed.

It is the call of [`announce_non_investable`](@ref) for the entropy pooling family. The four [`ep_prior`](@ref) methods call it, so all four use the same words. It names the process an entropy pooling fit. The default message names an optimisation, which is wrong for a call of `prior(pe, X)` outside an optimisation.

The fit calls it at its end, not at the reduction. A staged algorithm runs its view builders between its solves, so the Departure Ledger is complete only after the last stage states its views. An earlier report misses the departures of the later stages, and a report for each stage gives three messages for one departure.

`viewless` makes the message a warning. If the departures removed each view that has a row, the fit has no row, and the posterior is the prior probabilities. That is not the result that the caller asked for. A view that every posterior meets has no row, such as an upper bound on the value at risk above the worst loss. The message names that case too. Every other departure removes only a part of the view set, and its message is an `@info`.

# Arguments

  - `ni`: The names that the Investable Mask left out, from [`investable_views`](@ref).
  - `ledger`: The Departure Ledger, which the view builders filled.
  - `viewless`: Whether the departures removed a view and the fit holds no view row.

# Returns

  - `nothing`.

# Related

  - [`announce_non_investable`](@ref)
  - [`investable_views`](@ref)
  - [`record_non_investable_drop!`](@ref)
  - [`EntropyPoolingPrior`](@ref)
  - [`MeucciEntropyPoolingPrior`](@ref)
"""
function announce_ep_departures(ni::VecStr, ledger::VecStr, viewless::Bool)::Nothing
    consequence = if viewless
        "Every view stated named one of them or holds at every posterior, so the fit proceeds with no view row and its posterior is its prior probabilities."
    else
        "A view row naming one of them is dropped whole, and a group sheds them before its coefficient is spread."
    end
    return announce_non_investable(ni, ledger, "entropy pooling fit", consequence;
                                   warn = viewless)
end
"""
    is_prior_function(x, ::Type{T}) where {T} -> Bool

Return `true` when an expression tree is a function of numbers and of prior values alone.

# Algorithm

 1. Return `true` for a number and for the macro call of a literal that is not `NaN`. Return `false` for any other leaf, such as the name of an asset.
 2. Return `true` for `prior(k)` with an integer `k`, the form in which [`prior_term_form`](@ref) writes reference `k`.
 3. For any other call, find the function in [`allowed_functions`](@ref). Return `true` when it takes this count of arguments of type `T`, and each argument is such a tree.
 4. Return `false` for any other expression, such as a pair `(A, B)`.

# Arguments

  - `x`: The tree, or one of its leaves.
  - `T`: Number type of the view.

# Returns

  - `flag::Bool`: `true` when [`evaluate_prior_function`](@ref) can evaluate the tree.

# Related

  - [`prior_term_form`](@ref)
  - [`evaluate_prior_function`](@ref)
"""
function is_prior_function(x, ::Type{T})::Bool where {T}
    if !isa(x, Expr)
        return isa(x, Number)
    elseif x.head != :call
        return x.head == :macrocall && last(x.args) != "NaN"
    end
    head, args = x.args[1], view(x.args, 2:length(x.args))
    if head === :prior
        return length(args) == 1 && isa(args[1], Integer)
    end
    return haskey(allowed_functions, head) &&
           hasmethod(allowed_functions[head], NTuple{length(args), T}) &&
           all(a -> is_prior_function(a, T), args)
end
"""
    evaluate_prior_function(x, vals::AbstractVector, ::Type{T}) where {T}

Evaluate a function of prior values from its expression tree.

The function calls the functions of [`allowed_functions`](@ref) alone, and it runs no `eval`. A reference to a pair of groups holds one value for each spanned pair, so the function acts on each value.

# Algorithm

 1. Convert a number to `T`. Read the macro call of a literal with [`read_literal_macro`](@ref), and convert its number to `T`.
 2. Return `vals[k]` for `prior(k)`.
 3. For any other call, evaluate the arguments, and broadcast the function over them.

# Arguments

  - `x`: The tree, which [`is_prior_function`](@ref) accepts.
  - `vals`: The value of each reference. Each one is a number, or a vector with one value for each spanned pair.
  - `T`: Number type of the view.

# Returns

  - The value, a number or a vector.

# Related

  - [`prior_term_value`](@ref)
  - [`is_prior_function`](@ref)
"""
function evaluate_prior_function(x, vals::AbstractVector, ::Type{T}) where {T}
    if !isa(x, Expr)
        return T(x)
    elseif x.head == :macrocall
        return T(read_literal_macro(x))
    elseif x.args[1] === :prior
        return vals[x.args[2]]
    end
    args = [evaluate_prior_function(a, vals, T) for a in view(x.args, 2:length(x.args))]
    return broadcast(allowed_functions[x.args[1]], args...)
end
"""
    prior_term_form(v::AbstractString, eqn::AbstractString,
                    ::Type{T}) where {T} -> Expr

Return the expression tree of a term that is a function of prior values, such as `sqrt(prior(A))`.

The function reads the form of the term and no value, so its answer does not depend on the universe or on the prior.

# Algorithm

 1. Write reference `k` of `v` as `prior(k)`, and parse the text. The names go before the parse, because `Meta.parse` reads `prior(BTC-USD)` as a difference.
 2. Refuse a tree that [`is_prior_function`](@ref) does not accept.

# Arguments

  - `v`: The name of the term, with its groups written as their members.
  - `eqn`: The equation of the view, for the message.
  - `T`: Number type of the view.

# Validation

  - `v` holds numbers, `prior(...)` references and the functions of [`allowed_functions`](@ref) alone. A posterior term, a function inside a reference, a `NaN`, or a wrong count of arguments raises an `ArgumentError`.

# Returns

  - `form::Expr`: The tree, with reference `k` written as `prior(k)`.

# Related

  - [`prior_term_value`](@ref)
  - [`is_prior_function`](@ref)
"""
function prior_term_form(v::AbstractString, eqn::AbstractString, ::Type{T})::Expr where {T}
    k = Ref(0)
    tree = Meta.parse(replace(v, prior_reference_pattern => _ -> "prior($(k[] += 1))"))
    @argcheck(is_prior_function(tree, T),
              ArgumentError("The term `$(v)` of the view `$(eqn)` is not a function of prior values that a view can call. A function in an entropy pooling view reads numbers and `prior(...)` references alone, such as `sqrt(prior(A))`, and takes its usual count of arguments. `NaN` is not a number here. Write each posterior term as a name with a number as its coefficient, such as `0.5*A`."))
    return tree
end
"""
    prior_term_value(look, v::AbstractString, form::Expr, eqn::AbstractString,
                     ::Type{T}) where {T}

Return the value of a function of `prior(...)` references, such as `sqrt(prior(A))`.

The value comes in two steps. The prior values are read first, and the function is then applied to them. The value of a group is the sum over its members. `sqrt(prior(g))` is the root of the sum, and not the sum of the roots. Over a pair of groups, a reference holds one value for each spanned pair, and the function acts on each value.

The caller calls it only for a view that it keeps, whose names the universe holds. A `DomainError` then never comes from a view that a departed or an unknown name drops.

A function can increase rounding. `sqrt(abs(prior(A)))` of a prior value that is rounding error near `1e-17` is near `3e-9`, and no check reads that value as zero.

# Algorithm

 1. Read the value of each reference of `v` with `look`. The value of the empty group `prior()`, which [`expand_prior_term`](@ref) writes, is zero.
 2. Evaluate the tree with [`evaluate_prior_function`](@ref).

# Arguments

  - `look`: Function of the text of one reference. It returns the prior value.
  - `v`: The name of the term, with its groups written as their members.
  - `form`: The answer of [`prior_term_form`](@ref) for `v`.
  - `eqn`: The equation of the view, for the messages.
  - `T`: Number type of the view.

# Validation

  - The references to pairs of groups in `v` have equal lengths. Raises a `DimensionMismatch` otherwise.
  - The value of a function is real and finite. Raises a `DomainError` that names the term, the view and the prior values otherwise. `log(prior(A))` of a negative prior value is such a value, and `1/prior(A)` of a zero is one too. The coefficient of the term does not matter, so `0*log(prior(A))` raises too. A name with the coefficient zero drops its view in the same way, and a coefficient that cancels can be round-off and not zero.

# Returns

  - `val`: The value, a number or a vector with one value for each spanned pair.

# Related

  - [`prior_term_form`](@ref)
  - [`subtract_prior_functions`](@ref)
  - [`expand_prior_term`](@ref)
"""
function prior_term_value(look, v::AbstractString, form::Expr, eqn::AbstractString,
                          ::Type{T}) where {T}
    refs = [something(m.captures[1]) for m in eachmatch(prior_reference_pattern, v)]
    vals = [isempty(ref) ? zero(T) : look(ref) for ref in refs]
    @argcheck(allequal(length(x) for x in vals if isa(x, AbstractVector)),
              DimensionMismatch("The term `$(v)` of the view `$(eqn)` holds pairs of groups with different numbers of pairs."))
    at() = join(("`prior($(ref))` = $(x)" for (ref, x) in zip(refs, vals)), ", ")
    val = try
        evaluate_prior_function(form, vals, T)
    catch err
        if !(err isa DomainError)
            rethrow()
        end
        throw(DomainError(err.val,
                          "The term `$(v)` of the view `$(eqn)` has no real value at $(at())."))
    end
    @argcheck(all(isfinite, val),
              DomainError(val,
                          "The term `$(v)` of the view `$(eqn)` is not finite at $(at())."))
    return val
end
"""
    own_terms_cancel(vars::VecStr, coef::VecNum) -> Bool

Return `true` when the coefficients of each name of a view sum to zero.

The members of a group are terms of their own. The view `g - A - B` over the members `A` and `B` thus holds each name two times, with the coefficients `1` and `-1`. [`get_linear_constraints`](@ref) sums them, and it drops the row. A row with a function of prior values must know this before the function is applied, because the value of the function can raise.

# Algorithm

 1. Take each name of `vars` once, and sum its coefficients.
 2. A sum that is round-off of its terms is zero, as [`zero_round_off_sum`](@ref) states. The count of the terms leaves out a coefficient of zero. This is the rule of [`get_linear_constraints`](@ref).
 3. Return `true` when each sum is zero, and when `vars` is empty.

# Arguments

  - `vars`: The names of the posterior terms of the view.
  - `coef`: The coefficient of each term.

# Returns

  - `flag::Bool`: `true` when the terms constrain nothing.

# Related

  - [`subtract_prior_functions`](@ref)
  - [`zero_round_off_sum`](@ref)
  - [`get_linear_constraints`](@ref)
"""
function own_terms_cancel(vars::VecStr, coef::VecNum)::Bool
    return all(unique(vars)) do v
        c = view(coef, findall(==(v), vars))
        return iszero(zero_round_off_sum(sum(c), sum(abs, c), count(!iszero, c)))
    end
end
"""
    row_with_bare_names(res::ParsingResult) -> ParsingResult

Write the bare names in place of each `prior(...)` term of a view.

[`replace_prior_views`](@ref) calls it for a view with a name that the universe does not hold. [`get_linear_constraints`](@ref) then finds each name of the view in the row, reports it, and drops the row.

# Algorithm

 1. Write the names that [`prior_term_names`](@ref) reads in place of each term. A function of more than one reference gives more than one name.
 2. Give each name the coefficient of its term. The row is dropped, so no value reads the coefficient.
 3. Return the row with the `rhs` and the `eqn` of `res`.

# Arguments

  - `res`: Parsed view, with its groups written as their members.

# Returns

  - `res::ParsingResult`: The row of names.

# Related

  - [`replace_prior_views`](@ref)
  - [`prior_term_names`](@ref)
  - [`get_linear_constraints`](@ref)
"""
function row_with_bare_names(res::ParsingResult)
    vars, coef = empty(res.vars), empty(res.coef)
    for (v, c) in zip(res.vars, res.coef), n in prior_term_names(v)
        push!(vars, n)
        push!(coef, c)
    end
    return rebuild_struct(res, (; vars = vars, coef = coef))
end
"""
    row_without_references(res::ParsingResult, rhs::Option{<:Number},
                           idx::AbstractVector{<:Integer}) -> ParsingResult
    row_without_references(res::ParsingResult, rhs::Option{<:Union{Number, VecNum}},
                           idx::AbstractVector{<:Integer},
                           jk_idx::AbstractVector) -> RhoParsingResult

Keep the posterior terms of a view, whose `prior(...)` terms are in `rhs` already.

The first method is for [`replace_prior_views`](@ref), and the second one for the pairs of [`replace_coprior_views`](@ref).

# Algorithm

 1. Keep the terms at `idx`.
 2. When none is left, the coefficient of each one is zero, or `rhs` is `nothing`, the view states only constants. Return the terms with the `rhs` and the `eqn` of `res`, so that the report of the view names its references.
 3. In the other case, make the equation string again, and return the terms with `rhs`.

# Arguments

  - `res`: Parsed view, with its groups written as their members.
  - `rhs`: The right-hand side of `res`, less the value of each `prior(...)` term. `nothing` when [`subtract_prior_functions`](@ref) found that the posterior terms cancel.
  - `idx`: The positions of the posterior terms.
  - `jk_idx`: The index pair of each posterior term.

# Returns

  - `res::Union{ParsingResult, RhoParsingResult}`: The row of the posterior terms.

# Related

  - [`subtract_prior_functions`](@ref)
  - [`replace_prior_views`](@ref)
  - [`replace_coprior_views`](@ref)
"""
@inline function row_without_references(res::ParsingResult, rhs::Option{<:Number},
                                        idx::AbstractVector{<:Integer})
    vars, coef = res.vars[idx], res.coef[idx]
    if isnothing(rhs) || all(iszero, coef)
        return rebuild_struct(res, (; vars = vars, coef = coef))
    end
    eqn = join(string.(coef) .* "*" .* vars, " + ")
    return ParsingResult(vars, coef, res.op, rhs, "$(eqn) $(res.op) $(rhs)")
end
@inline function row_without_references(res::ParsingResult,
                                        rhs::Option{<:Union{Number, VecNum}},
                                        idx::AbstractVector{<:Integer},
                                        jk_idx::AbstractVector)
    vars, coef = res.vars[idx], res.coef[idx]
    if isnothing(rhs) || all(iszero, coef)
        return RhoParsingResult(vars, coef, res.op, res.rhs, res.eqn, jk_idx)
    end
    eqn = join(string.(coef) .* "*" .* vars, " + ")
    return RhoParsingResult(vars, coef, res.op, rhs, "$(eqn) $(res.op) $(rhs)", jk_idx)
end
"""
    subtract_prior_functions(look, rhs, fns::AbstractVector{<:Pair}, res::ParsingResult,
                             idx::AbstractVector{<:Integer})

Subtract each function of prior values of a view from its right-hand side.

[`replace_prior_views`](@ref) and [`replace_coprior_views`](@ref) call it last, for a view whose names the universe holds. A function with no real value thus never raises for a view that a departed or an unknown name drops.

# Algorithm

 1. When the posterior terms constrain nothing, as [`own_terms_cancel`](@ref) states, return `nothing`. [`row_without_references`](@ref) then keeps the equation of `res`, which holds the functions. The caller of the verb drops such a row, so no function of it can raise.
 2. Calculate the value of each function with [`prior_term_value`](@ref), and subtract the value times the coefficient of its term. A function over a pair of groups holds one value for each spanned pair, so the subtraction broadcasts.

# Arguments

  - `look`: Function of the text of one reference. It returns the prior value.
  - `rhs`: The right-hand side of `res`, less the value of each term that is one reference. It is a number, or a vector with one value for each spanned pair.
  - `fns`: The position of each function in `res.vars`, with its tree from [`prior_term_form`](@ref).
  - `res`: Parsed view, with its groups written as their members.
  - `idx`: The positions of the posterior terms.

# Returns

  - `rhs`: The adjusted right-hand side, or `nothing` when the posterior terms cancel.

# Related

  - [`own_terms_cancel`](@ref)
  - [`prior_term_value`](@ref)
  - [`row_without_references`](@ref)
  - [`replace_prior_views`](@ref)
  - [`replace_coprior_views`](@ref)
"""
function subtract_prior_functions(look, rhs, fns::AbstractVector{<:Pair},
                                  res::ParsingResult, idx::AbstractVector{<:Integer})
    if own_terms_cancel(res.vars[idx], res.coef[idx])
        return nothing
    end
    for (i, tree) in fns
        val = prior_term_value(look, res.vars[i], tree, res.eqn, typeof(res.rhs))
        rhs = rhs ⊖ val ⊙ res.coef[i]
    end
    return rhs
end
"""
    replace_prior_views(res::ParsingResult, pr::AbstractPriorResult, sets::UniverseSets,
                        key::Symbol, alpha::Option{<:Number} = nothing, params...)

Replace the prior references of a parsed view with their prior values.

`replace_prior_views` finds each reference of the form `prior(A)` in a parsed view constraint, a [`ParsingResult`](@ref). It replaces the reference with the prior value that `pr` gives. The optimisation then reads such a term as a constant, not as a variable.

A term can also be a function of prior values, such as `sqrt(prior(A))`, `prior(A)*prior(B)` or `max(prior(A), 0.5)`. Its value is the function of the prior values, and it is a constant too.

# Mathematical definition

A parsed view is the row ``\\sum_{k} c_{k} v_{k} \\lessgtr b``. A term whose variable is `prior(a)` holds the constant ``\\pi_{a}``, not an unknown. The function moves each such term to the right-hand side, which gives an equivalent row over the other terms:

```math
\\sum_{k \\notin \\mathcal{P}} c_{k} v_{k} \\lessgtr b - \\sum_{k \\in \\mathcal{P}} c_{k} \\pi_{k}\\,.
```

Where:

  - ``c_{k}``, ``v_{k}``: Coefficient and variable of the ``k``-th term of the view.
  - ``b``: Right-hand side of the view.
  - ``\\mathcal{P}``: Terms whose variable holds a `prior(...)` reference.
  - ``\\pi_{a}``: Prior value of the statistic `key` for asset ``a``, which [`get_pr_value`](@ref) reads at the level `alpha` and with the parameters `params...`.
  - ``\\pi_{k}``: Constant of term ``k``. It is ``\\pi_{a}`` for the term `prior(a)`. For a function ``f`` of ``m`` references, it is ``f(\\pi_{a_{1}}, \\ldots, \\pi_{a_{m}})``.

# Algorithm

 1. Take each term in turn. For a term that is one reference, find its asset in the universe. Subtract the prior value from [`get_pr_value`](@ref), times the coefficient of the term, from `rhs`.
 2. For a term that is a function of references, as [`holds_prior`](@ref) states, read its form with [`prior_term_form`](@ref), and find its names in the universe. Record the term, and apply no function yet.
 3. Return `res` unchanged when no term holds a reference.
 4. Find whether the universe holds each name of the view, those of the other terms too. When it does not, return the row that [`row_with_bare_names`](@ref) writes. [`get_linear_constraints`](@ref) then drops the whole row, and reports a name that is not on the Non-Investable Axis.
 5. When step 2 recorded a term, subtract the value of each function from `rhs` with [`subtract_prior_functions`](@ref).
 6. Return the row of the other terms with [`row_without_references`](@ref), which holds the adjusted `rhs`. When the other terms constrain nothing, [`get_linear_constraints`](@ref) reports the view and drops it.

# Arguments

  - `res`: Parsed view constraint, with its variables and coefficients.

  - `pr`: Prior result that gives the prior values.

  - `sets`: Universe sets that map the asset names to indices.

  - `key`: Tag of the statistic, such as `:mu`, `:var` or `:cvar`.

  - `alpha`: Significance level of a tail view, or `nothing`.

  - `params...`: More parameters of the statistic, which the method passes to [`get_pr_value`](@ref). A tail view passes here the observation weights at which the method reads the reference. A relativistic value-at-risk view also passes its deformation parameter.

# Validation

  - A term that holds a reference holds no name of the posterior, so `B*prior(A)` raises an `ArgumentError`. [`prior_term_form`](@ref) states the rule.
  - In a view that the function does not drop, the value of a function is real and finite. [`prior_term_value`](@ref) raises a `DomainError` that names the view otherwise. Neither rule depends on `strict`.

# Returns

  - `res::ParsingResult`: The parsing result, with each prior reference replaced by its value. When the universe does not hold a name of the view, each reference is replaced by its bare name instead. When every term is a reference, the result has no term.

# Related

  - [`ParsingResult`](@ref)
  - [`prior_reference`](@ref)
  - [`holds_prior`](@ref)
  - [`row_with_bare_names`](@ref)
  - [`subtract_prior_functions`](@ref): applies each function of a view that is kept.
  - [`row_without_references`](@ref)
  - [`get_linear_constraints`](@ref): drops the row of an unresolved reference, and a row with no term.
  - [`get_pr_value`](@ref): reads the prior value that replaces each reference.
  - [`LowOrderPrior`](@ref)
  - [`UniverseSets`](@ref)
  - [`prior`](@ref)
"""
function replace_prior_views(res::ParsingResult, pr::AbstractPriorResult,
                             sets::UniverseSets, key::Symbol,
                             alpha::Option{<:Number} = nothing, params...)
    nx = sets.dict[sets.xkey]
    variables, coeffs, T = res.vars, res.coef, typeof(res.rhs)
    idx_rm = Vector{Int}(undef, 0)
    fns::Option{Vector{Pair{Int, Expr}}} = nothing
    rhs::T = res.rhs
    unresolved = false
    for (i, (v, c)) in enumerate(zip(variables, coeffs))
        name = prior_reference(v)
        if !isnothing(name)
            j = findfirst(==(name), nx)
            if isnothing(j)
                unresolved = true
                continue
            end
            rhs -= get_pr_value(pr, j, Val(key), alpha, params...) * c
            push!(idx_rm, i)
        elseif holds_prior(v)
            fns = push!(@something(fns, Pair{Int, Expr}[]),
                        i => prior_term_form(v, res.eqn, T))
            unresolved |= !all(in(nx), prior_term_names(v))
            push!(idx_rm, i)
        end
    end
    if isempty(idx_rm) && !unresolved
        return res
    end
    idx = setdiff(1:length(variables), idx_rm)
    # A row is one statement, so a name that the universe does not hold takes the row with
    # it: `A == prior(X)` without its reference states `A == 0` (#3021). The bare names give
    # the row to `get_linear_constraints`, which is the one place that drops a row and tells
    # a typo from a departed asset. It goes before any function is applied, so no function
    # of a dropped row can raise. See ADR 0125.
    if unresolved || !all(i -> variables[i] in nx, idx)
        return row_with_bare_names(res)
    end
    if !isnothing(fns)
        total = subtract_prior_functions(rhs, fns, res, idx) do name
            j = something(findfirst(==(name), nx))
            return get_pr_value(pr, j, Val(key), alpha, params...)
        end
        return row_without_references(res, total, idx)
    end
    # A view of references alone states constants, and so does a view whose other terms
    # have the coefficient zero. It follows `strict` as every other row does (#3021), and it
    # keeps its equation, which the report of the drop names.
    return row_without_references(res, rhs, idx)
end
"""
    replace_prior_views(res::VecPR, args...)

Replace the prior references of every view constraint of a group.

`replace_prior_views` applies [`replace_prior_views`](@ref) to each parsed view constraint of a vector. [`parse_equation`](@ref) returns a vector of results for a group of view equations, so every view verb gets this shape.

The loop is a comprehension, not a broadcast. Each parameter after `res` is one value for the full group. A broadcast reads a `Tuple` or a vector of observation weights as a container to iterate together with `res`. That raises a `DimensionMismatch` when a group holds more than one equation, which is the case that this method is for.

# Algorithm

 1. Call the method for one view once for each element of `res`, with `args...`.
 2. Return the vector of the results, one for each element of `res`, in the order of `res`.

# Arguments

  - `res`: Vector of parsed view constraints.
  - `args...`: The arguments that the method passes to [`replace_prior_views`](@ref).

# Returns

  - `res::Vector{<:ParsingResult}`: One parsing result for each element of `res`, with each prior reference replaced by its value.

# Related

  - [`ParsingResult`](@ref)
  - [`LowOrderPrior`](@ref)
  - [`UniverseSets`](@ref)
"""
function replace_prior_views(res::VecPR, args...)
    return [replace_prior_views(resi, args...) for resi in res]
end
"""
    get_pr_value(pr::AbstractPriorResult, i::Integer, ::Val{:mu}, args...)

Read the prior mean of asset `i`.

`get_pr_value` is the dispatch table that resolves a `prior(...)` reference inside a view. This method reads the statistic that the tag `Val(:mu)` names, the `i`-th entry of `pr.mu`. [`replace_prior_views`](@ref) calls it.

# Arguments

  - `pr`: Prior result that holds the asset returns.
  - `i`: Index of the asset.
  - `::Val{:mu}`: Dispatch tag of the mean.
  - `args...`: More arguments, which the method does not read.

# Returns

  - `mu::Number`: Prior mean of asset `i`.

# Related

  - [`LowOrderPrior`](@ref)
  - [`HighOrderPrior`](@ref)
  - [`AbstractPriorResult`](@ref)
  - [`get_pr_value`](@ref)
"""
function get_pr_value(pr::AbstractPriorResult, i::Integer, ::Val{:mu}, args...)
    return pr.mu[i]
end
"""
    ep_mu_views!(mu_views::Nothing, args...; kwargs...)

Do nothing when a problem states no mean view.

`ep_mu_views!` is the verb that turns a group of mean views into rows of the entropy pooling constraint dictionary. This method is the branch for an absent view. It registers no row, so a caller can call the verb with `mu_views = nothing` and needs no special case.

# Arguments

  - `mu_views::Nothing`: Shows that the problem states no mean view.
  - `args...`: More positional arguments, which the method does not read.
  - `kwargs...`: More keyword arguments, which the method does not read.

# Returns

  - `nothing`.

# Related

  - [`ep_mu_views!`](@ref)
  - [`MeucciEntropyPoolingPrior`](@ref)
"""
function ep_mu_views!(mu_views::Nothing, args...; kwargs...)
    return nothing
end
"""
    ep_mu_views!(mu_views::LinearConstraintEstimator, epc::AbstractDict,
                 pr::AbstractPriorResult, sets::UniverseSets,
                 w::Option{<:ObsWeights} = nothing; strict::Bool = false,
                 ledger::Option{<:AbstractVector} = nothing)

Add the mean views of a group to the entropy pooling constraint dictionary.

`ep_mu_views!` parses the mean view equations of a [`LinearConstraintEstimator`](@ref), replaces each prior reference with its value, and makes the linear constraints of the views. It adds the constraints to the entropy pooling constraint dictionary `epc`. The statistic is the mean of the posterior distribution. The mean is linear in the posterior probabilities, so the view needs no auxiliary variable and fixes no moment.

# Mathematical definition

The posterior mean of an asset is the average of its returns, weighted by the posterior probabilities. A view states a linear combination of such means:

```math
\\begin{align}
\\mathrm{E}_{\\boldsymbol{p}}[x_{i}] &= \\sum_{t=1}^{T} p_{t} x_{t,\\,i}\\,, \\\\
\\sum_{i=1}^{N} a_{k,\\,i} \\mathrm{E}_{\\boldsymbol{p}}[x_{i}] &\\lessgtr B_{k}\\,, \\quad \\forall\\, k = 1,\\ldots,K\\,.
\\end{align}
```

The left-hand side is linear in ``\\boldsymbol{p}``, so the ``K`` views are the block ``\\left(\\mathbf{A} \\mathbf{X}^{\\intercal},\\, \\boldsymbol{B}\\right)``.

Where:

  - $(math_dict[:ep_post_probs])
  - $(math_dict[:x_ti_ret])
  - $(math_dict[:T])
  - $(math_dict[:N])
  - $(math_dict[:A])
  - $(math_dict[:B])
  - ``a_{k,\\,i}``: Coefficient that asset ``i`` takes in view ``k``, the ``(k, i)`` entry of ``\\mathbf{A}``.
  - ``K``: Number of views that the group states.
  - ``\\mathbf{X}``: ``T \\times N`` matrix of the returns of the prior.

# Algorithm

 1. Parse the view equations of `mu_views.val` into one [`ParsingResult`](@ref) for each view.
 2. Replace every group name by the assets it spans.
 3. Replace every `prior(...)` reference by the prior mean, through [`replace_prior_views`](@ref).
 4. Turn the parsed views into the linear constraint blocks `lcs`, one for `:ineq` and one for `:eq`. Under `strict = false`, every row of the group can drop, and `lcs` is then `nothing`. The group then states no view, and the call returns with no row added.
 5. For each block that `lcs` holds, make `A * transpose(X)`. Set a row that is round-off of its terms to zero, with [`zero_round_off_rows!`](@ref). Refuse a row that no reweighting of the scenarios on the support of `w` meets, with [`ep_assert_attainable_rows`](@ref).
 6. Add `A * transpose(X)` against `B` under its key with [`add_ep_constraint!`](@ref).

# Arguments

  - `mu_views`: Mean view constraints.
  - `epc`: Dictionary of entropy pooling constraints, which maps each key to an `(lhs, rhs)` pair.
  - `pr`: Prior result that holds the asset returns.
  - `sets`: Universe sets that map the asset names to indices.
  - $(arg_dict[:ep_view_support_w])
  - `strict`: If `true`, raise an error for an asset that the universe does not hold. If `false`, warn.
  - $(arg_dict[:ledger]) [`replace_group_by_assets`](@ref) and [`get_linear_constraints`](@ref) fill it.

# Validation

  - $(val_dict[:ep_attainable_row])

# Returns

  - `nothing`: The function mutates `epc` in place.

# Related

  - [`add_ep_constraint!`](@ref)
  - [`zero_round_off_rows!`](@ref)
  - [`replace_prior_views`](@ref)
  - [`get_pr_value`](@ref): reads the prior mean that a `prior(...)` reference resolves to.
  - [`fix_mu!`](@ref): holds a mean at the prior value when a view on a higher moment can move it.
  - [`MeucciEntropyPoolingPrior`](@ref)
"""
function ep_mu_views!(mu_views::LinearConstraintEstimator, epc::AbstractDict,
                      pr::AbstractPriorResult, sets::UniverseSets,
                      w::Option{<:ObsWeights} = nothing; strict::Bool = false,
                      ledger::Option{<:AbstractVector} = nothing)
    X = pr.X
    mu_views = parse_equation(mu_views.val; datatype = eltype(X))
    mu_views = replace_group_by_assets(mu_views, sets, false, true, false; ledger = ledger)
    mu_views = replace_prior_views(mu_views, pr, sets, :mu)
    lcs = get_linear_constraints(mu_views, sets; datatype = eltype(X), strict = strict,
                                 ledger = ledger)
    #! Under `strict = false` a view that names no asset is warned about and dropped, and
    #! a group whose every row drops parses to `nothing`. The warning is the whole
    #! diagnosis, so the family states no view and the fit proceeds without one. Reading a
    #! block off the `nothing` raised a `FieldError` naming an internal field one call after
    #! that warning. See issue #852.
    if isnothing(lcs)
        return nothing
    end
    ws = get_observation_weights(w, X)
    for p in (:ineq, :eq)
        if isnothing(getproperty(lcs, p))
            continue
        end
        (; A, B) = getproperty(lcs, p)
        # Row `k` of `A * transpose(X)` is the scenario series of the left-hand side of
        # view `k`, so its band is exact for a view of one asset and of many (#1920).
        lhs = A * transpose(X)
        zero_round_off_rows!(lhs, B, A, transpose(X))
        ep_assert_attainable_rows(lhs, B, p, ws, k -> ep_view_row_label(A, B, k, p, sets),
                                  "mean")
        add_ep_constraint!(epc, lhs, B, p)
    end
    return nothing
end
"""
    ep_add_mean_loss_view!(epc::AbstractDict, X::MatNum, idx::VecInt, coef::VecNum,
                           op::Symbol, rhs::Number, eqn::AbstractString, w::VecNum)

Add a tail view at the level one to the entropy pooling constraint dictionary, as one row on the posterior mean loss.

At `alpha = 1` the tail holds the whole sample, so the conditional, the entropic and the relativistic value at risk are all the mean loss. The mean loss is linear in the posterior probabilities. One row states the view exactly, for every operator and for coefficients of both signs. It needs no auxiliary variable. [`ep_tail_views!`](@ref) calls this function for each view of a group at that level, and reads no formulation.

# Mathematical definition

```math
\\begin{align}
\\sum_{i} c_{i} R_{1}(X_{i}) = \\sum_{t=1}^{T} p_{t} \\sum_{i} c_{i} \\left(-x_{t,\\,i}\\right) &\\lessgtr b\\,.
\\end{align}
```

Where:

  - ``R_{1}``: Conditional, entropic or relativistic value at risk at the level one, the mean loss.
  - ``c_{i}``: Coefficient of asset ``i`` in the view.
  - ``b``: Target of the view.
  - $(math_dict[:ep_post_probs])
  - $(math_dict[:x_ti_ret])
  - $(math_dict[:T])

# Algorithm

 1. Calculate `loss`, the coefficient-weighted sum of the losses of the assets in each observation.
 2. Set `loss` to zero when it is round-off of its terms, with [`zero_round_off_row!`](@ref).
 3. Refuse a target that no reweighting of the sample on the support of `w` reaches, with [`ep_assert_reachable_view`](@ref). The whole left-hand side is one series, so its band is exact for several assets too. Return when `loss` is constant on the support, because every posterior then meets the view.
 4. Multiply `loss` and `rhs` by minus one when `op` is `:geq`, because an `:ineq` row is `<=`.
 5. Add the row under `:eq` or `:ineq` with [`add_ep_constraint!`](@ref).

# Arguments

  - `epc`: Dictionary of entropy pooling constraints, which maps each key to an `(lhs, rhs)` pair.
  - `X`: Asset returns matrix.
  - `idx`: Indices of the assets that the view names.
  - `coef`: Coefficient of each named asset.
  - `op`: Operator of the view, `:eq`, `:geq` or `:leq`.
  - `rhs`: Target of the view.
  - `eqn`: Equation of the view, for the error messages.
  - `w`: Prior probability weights.

# Returns

  - `nothing`: The function mutates `epc` in place.

# Related

  - [`ep_tail_views!`](@ref)
  - [`ep_mu_views!`](@ref): the same row with the opposite sign.
  - [`add_ep_constraint!`](@ref)
  - [`zero_round_off_row!`](@ref)
  - [`ep_assert_reachable_view`](@ref)
  - [`ConditionalValueatRiskView`](@ref)
  - [`EntropicValueatRiskView`](@ref)
  - [`RelativisticValueatRiskView`](@ref)
"""
function ep_add_mean_loss_view!(epc::AbstractDict, X::MatNum, idx::VecInt, coef::VecNum,
                                op::Symbol, rhs::Number, eqn::AbstractString, w::VecNum)
    Xi = view(X, :, idx)
    loss = -(Xi * coef)
    rhs = zero_round_off_row!(loss, rhs, coef, transpose(Xi))
    # A constant series binds no posterior, so its view adds no row.
    if !ep_assert_reachable_view(op, rhs, [loss], [one(eltype(loss))], w, eqn, "mean loss")
        return nothing
    end
    s = ifelse(op == :geq, -one(rhs), one(rhs))
    add_ep_constraint!(epc, reshape(s * loss, 1, :), [s * rhs],
                       ifelse(op == :eq, :eq, :ineq))
    return nothing
end
"""
    fix_mu!(epc::AbstractDict, fixed::AbstractVector, to_fix::BitVector,
            pr::AbstractPriorResult)

Hold the mean of the named assets at the prior value.

`fix_mu!` finds the assets that `to_fix` names and `fixed` does not. It adds rows to the entropy pooling constraint dictionary `epc` that hold the mean of these assets at the prior value. With these rows, a view on a higher moment, such as the variance or the skewness, does not move the mean of these assets. The function marks the new assets in `fixed`.

The rows go under the `:feq` key. The optimiser relaxes the rows of this key with a penalised slack, and does not enforce them exactly. A fixing row is not a view. If a fixing row and a view cannot both hold, the optimiser lets the fixing row miss its target.

# Mathematical definition

The rows hold the posterior mean of each named asset at the prior mean:

```math
\\sum_{t=1}^{T} p_{t} x_{t,\\,i} = \\mu_{i}\\,, \\quad \\forall\\, i \\in \\mathcal{F}\\,.
```

Where:

  - $(math_dict[:ep_post_probs])
  - $(math_dict[:x_ti_ret])
  - $(math_dict[:ep_mu_prior_i])
  - $(math_dict[:T])
  - ``\\mathcal{F}``: Assets that `to_fix` names and `fixed` does not already hold.

# Algorithm

 1. Read the assets that `to_fix` names and `fixed` does not already hold into `fix`.
 2. Return when `fix` names no asset.
 3. Add one `:feq` row for each named asset, `transpose(view(pr.X, :, fix))` against `pr.mu[fix]`, with [`add_ep_constraint!`](@ref).
 4. Mark the named assets in `fixed`, so a later call adds no second row for them.

# Arguments

  - `epc`: Dictionary of entropy pooling constraints, which maps each key to an `(lhs, rhs)` pair.
  - `fixed`: Boolean vector that marks the assets whose mean is already fixed.
  - `to_fix`: Boolean vector that marks the assets whose mean must be fixed.
  - `pr`: Prior result that holds the asset returns.

# Returns

  - `nothing`: The function mutates `epc` and `fixed` in place.

# Related

  - [`add_ep_constraint!`](@ref)
  - [`ep_mu_views!`](@ref)
  - [`fix_sigma!`](@ref): the same rule, one moment higher.
  - [`MeucciEntropyPoolingPrior`](@ref)
"""
function fix_mu!(epc::AbstractDict, fixed::AbstractVector, to_fix::BitVector,
                 pr::AbstractPriorResult)
    fix = to_fix .& .!fixed
    if any(fix)
        add_ep_constraint!(epc, transpose(view(pr.X, :, fix)), pr.mu[fix], :feq)
        fixed .= fixed .| fix
    end
    return nothing
end
"""
    get_pr_value(pr::AbstractPriorResult, i::Integer, ::Val{:var}, alpha::Number,
                 w::Option{<:ObsWeights} = nothing)

Read the prior value at risk of asset `i` at the level `alpha`.

`get_pr_value` is the dispatch table that resolves a `prior(...)` reference inside a view. This method reads the statistic that the tag `Val(:var)` names. It applies [`ValueatRisk`](@ref) to the `i`-th column of `pr.X`. That is the ``\\alpha``-quantile of the loss series under `w`, the observation weights of the first prior result. With a non-uniform `w`, the method reads the reference from the distribution that the prior of the caller has.

# Arguments

  - `pr`: Prior result that holds the asset returns.
  - `i`: Index of the asset.
  - `::Val{:var}`: Dispatch tag of the value at risk.
  - `alpha`: Significance level, for example `0.05` for the value at risk at 5%.
  - $(arg_dict[:oow])

# Returns

  - `var::Number`: Prior value at risk of asset `i` at the level `alpha`.

# Related

  - [`LowOrderPrior`](@ref)
  - [`HighOrderPrior`](@ref)
  - [`AbstractPriorResult`](@ref)
  - [`get_pr_value`](@ref)
"""
function get_pr_value(pr::AbstractPriorResult, i::Integer, ::Val{:var}, alpha::Number,
                      w::Option{<:ObsWeights} = nothing)
    return ValueatRisk(; alpha = alpha, w = w)(view(pr.X, :, i))
end
