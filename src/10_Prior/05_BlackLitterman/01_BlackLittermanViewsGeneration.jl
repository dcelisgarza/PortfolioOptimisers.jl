"""
$(DocStringExtensions.TYPEDEF)

Black-Litterman views in matrix form: the views matrix `P` and the view returns `Q`.

Each row of `P` holds the coefficients of one view over the names of one axis, assets or factors. The same entry of `Q` holds the expected return of that view. [`black_litterman_views`](@ref) assembles the pair from view equations. A caller can also construct the pair, and a Black-Litterman prior estimator then uses it as it is.

# Mathematical definition

This type stores the pair ``(\\mathbf{P}, \\boldsymbol{q})`` of the view creation model:

```math
\\begin{align}
\\mathbf{P}\\,\\boldsymbol{\\mu}_{e} &= \\boldsymbol{q} + \\boldsymbol{\\nu}\\,.
\\end{align}
```

Where:

  - ``\\mathbf{P}``: ``K \\times N`` views matrix (each row encodes one view).
  - ``\\boldsymbol{\\mu}_{e}``: ``N \\times 1`` prior expected excess returns vector.
  - ``\\boldsymbol{q}``: ``K \\times 1`` vector of view expected returns.
  - ``\\boldsymbol{\\nu}``: ``K \\times 1`` estimation error of the views.

[black1991](@citet) write the estimation error of the views as ``\\boldsymbol{\\varepsilon}``. The name "view creation model" and the symbol ``\\boldsymbol{\\nu}`` come from [cajas2025](@citet).

This type does **not** hold the view uncertainty matrix ``\\boldsymbol{\\Omega}``. [`calc_omega`](@ref) and [`bl_preroll`](@ref) make it from ``\\mathbf{P}`` and from the covariance of the distribution that the views update.

`excl` holds the indices of the views that the caller wrote and that `P` and `Q` do not hold. The indices count over all the views that the caller wrote, so `excl` can be longer than `Q`. [`remove_excl_views`](@ref) reads `excl` to remove the confidences of those views.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    BlackLittermanViews(;
        P::MatNum,
        Q::VecNum,
        excl::Option{<:VecInt} = nothing
    ) -> BlackLittermanViews

Keywords correspond to the struct's fields.

## Validation

  - `!isempty(P)` and `!isempty(Q)`. Raises an [`IsEmptyError`](@ref).
  - `size(P, 1) == length(Q)`. Raises a `DimensionMismatch`.
  - If `excl` is not `nothing`:
      + `!isempty(excl)`. Raises an [`IsEmptyError`](@ref).
      + `allunique(excl)`. Raises an `ArgumentError`.
      + Each entry of `excl` is in `1:(length(Q) + length(excl))`. Raises a `DomainError`.

# Examples

```jldoctest
julia> BlackLittermanViews(; P = [1 2 3 4; 5 6 7 8], Q = [9; 10])
BlackLittermanViews
     P ┼ 2×4 Matrix{Int64}
     Q ┼ Vector{Int64}: [9, 10]
  excl ┴ nothing
```

# Related

  - [`black_litterman_views`](@ref)
  - [`calc_omega`](@ref)

# References

  - $(ref_dict[:black1991]) Appendix, item 7. $(ref_dict[:no_original_source])
  - $(ref_dict[:cajas2025]) Section 5.1.3, Equation 5.5.
"""
@concrete struct BlackLittermanViews <: AbstractResult
    """
    $(field_dict[:P])
    """
    P
    """
    $(field_dict[:Q])
    """
    Q
    """
    $(field_dict[:excl])
    """
    excl
    function BlackLittermanViews(P::MatNum, Q::VecNum, excl::Option{<:VecInt})
        @argcheck(!isempty(P), IsEmptyError("P cannot be empty"))
        @argcheck(!isempty(Q), IsEmptyError("Q cannot be empty"))
        @argcheck(size(P, 1) == length(Q),
                  DimensionMismatch("size(P, 1) = $(size(P, 1)) must match length(Q) = $(length(Q))"))
        if !isnothing(excl)
            @argcheck(!isempty(excl), IsEmptyError("excl cannot be empty"))
            @argcheck(allunique(excl),
                      ArgumentError("excl must not repeat an index, got $excl"))
            # `excl` indexes the views the caller wrote, the kept rows and the dropped ones, so
            # it can be longer than `Q`. `remove_excl_views` reads it over that same count.
            n = length(Q) + length(excl)
            @argcheck(all(i -> one(i) <= i <= n, excl),
                      DomainError(excl,
                                  "`excl` indexes the views that the caller wrote, `length(Q) + length(excl) = $n`, so every entry must lie in `1:$n`."))
        end
        return new{typeof(P), typeof(Q), typeof(excl)}(P, Q, excl)
    end
end
function BlackLittermanViews(; P::MatNum, Q::VecNum,
                             excl::Option{<:VecInt} = nothing)::BlackLittermanViews
    return BlackLittermanViews(P, Q, excl)
end
"""
    const Lc_BLV = Union{LinearConstraintEstimator, BlackLittermanViews}

Alias for the union of the two shapes of Black-Litterman views: a [`LinearConstraintEstimator`](@ref) of view equations, and a precomputed [`BlackLittermanViews`](@ref).

# Related

  - [`LinearConstraintEstimator`](@ref)
  - [`BlackLittermanViews`](@ref)
"""
const Lc_BLV = Union{LinearConstraintEstimator, BlackLittermanViews}
"""
    get_black_litterman_views(lcs::PR_VecPR, sets::UniverseSets,
                              key::Option{<:AbstractString} = nothing;
                              datatype::DataType = Float64, strict::Bool = false,
                              ledger::Option{<:AbstractVector} = nothing)

Assemble parsed Black-Litterman view equations into a [`BlackLittermanViews`](@ref).

The function reads one or more [`ParsingResult`](@ref) objects from [`parse_equation`](@ref). It resolves each name against one universe of a [`UniverseSets`](@ref), and it writes one row of `P` and one entry of `Q` for each view that it keeps.

`key` selects the universe that the names resolve against, as it does for [`get_linear_constraints`](@ref). If `key` is `nothing`, the universe is `sets.dict[sets.xkey]`. The function does not re-base a view. The estimator that owns the views selects the distribution that they update, and it passes the matching key. `P` has one row for each kept view and `length(sets.dict[key])` columns. The message for a name that does not resolve names the axis, which [`universe_axis`](@ref) reads.

The function **drops** a view that it cannot assemble, and it does not refuse it. The index of the view goes into `excl`, and the other rows keep their order. The indices count over all the views that the caller wrote, so `excl` can be longer than `Q`. [`remove_excl_views`](@ref) removes the matching entries of a confidence vector. When the function drops every view, no row is left and it returns `nothing`. The caller, [`bl_preroll`](@ref), decides what that result means.

**The function drops a full row.** A view is one statement about several names, with one right-hand side. Thus a name that does not resolve removes the full row, and not only its own term. Without `c`, the view `a + c == 0.05` becomes `a == 0.05`, which is a different and stronger statement than the caller wrote.

The cause of the failure decides only whether the function reports the drop. [`counterpart_axis_names`](@ref) reads the **counterpart axis**. In practice it is the Non-Investable Axis, which [`investable_views`](@ref) makes for the caller that derives the Investable Mask. A name on the counterpart axis was correct over the universe that the caller received, and the data removed it. The function drops its row with no report, under both settings of `strict`. The caller that derives the Investable Mask reports the departure once, through [`announce_non_investable`](@ref). A name on neither axis is a typo, and the function reports it through [`strict_diagnostic`](@ref).

# Algorithm

 1. When `lcs` is a vector, check that it is not empty.
 2. Read the universe key `k`, the universe `nx`, the name of its axis and its counterpart axis with [`constraint_row_universe`](@ref).
 3. For each parsed view `lc`, in the order that the caller wrote them, set each of the `length(nx)` coefficients of the row accumulator `At` to zero, with the sums `Sa` of their absolute terms and the counts `nt` of their terms, mark the view as kept, and do steps 4 to 7.
 4. For each pair `(v, c)` of a variable and its coefficient in `lc`, build the indicator `Ai = (nx .== v)`. When `Ai` selects no entry, mark the row as dropped, and end the reading of the row. Otherwise add `Ai * c` to `At` with [`add_constraint_row_term!`](@ref), which also updates `Sa` and `nt`.
 5. When the row is marked as dropped, report its names with [`report_unresolved_names`](@ref). That function names each typo of the row once, and records the row in `ledger` when it holds a name on the counterpart axis. Push the index `i` of the view onto `excl`, and go to the next view.
 6. Set each entry of `At` that is round-off of its terms to zero, with [`zero_round_off_sum`](@ref). When each entry of `At` is zero, each name of the view resolved and the coefficients cancel. Report the row through [`strict_diagnostic`](@ref), push `i` onto `excl`, and go to the next view. Do not write a row.
 7. Append `At` to `P` and `lc.rhs` to `Q`.
 8. When `P` holds at least one row, reshape it to `length(nx)` rows and transpose it, so each row of `P` is one view. Return a [`BlackLittermanViews`](@ref) of `P`, `Q` and `excl`, with `nothing` in place of an empty `excl`. When `P` is empty, return `nothing`.

# Arguments

  - `lcs`: One [`ParsingResult`](@ref) or a vector of them, the parsed view equations.
  - `sets`: The [`UniverseSets`](@ref) that the names resolve against.
  - $(arg_dict[:ekey])
  - `datatype`: The numeric type of the coefficients and of the view returns.
  - `strict`: If `true`, a name that resolves against neither axis raises an `ArgumentError`, and a row whose coefficients cancel raises an [`IsZeroError`](@ref). If `false`, both warn.
  - $(arg_dict[:ledger]) The function records in it each row that it drops for a name on the counterpart axis, through [`report_unresolved_names`](@ref).

# Validation

  - When `lcs` is a vector, `!isempty(lcs)`.
  - A name that matches no entry of `sets.dict[key]` and no name of the counterpart axis raises an error through [`strict_diagnostic`](@ref) when `strict` is `true`, and warns otherwise. The message names the axis. The function drops the row in both cases.
  - A name on the counterpart axis drops its row with no report, under both settings of `strict`.
  - A view whose names all resolve and whose coefficients cancel raises an [`IsZeroError`](@ref) when `strict` is `true`, and warns otherwise. The function drops the row in both cases.
  - The assembled pair passes the checks of the [`BlackLittermanViews`](@ref) constructor.

# Returns

  - `blv::Option{<:BlackLittermanViews}`: The assembled views: `P`, with one row for each kept view and `length(sets.dict[key])` columns, the view returns `Q`, and the indices `excl` of the dropped views, or `nothing` in `excl` when the function drops no view. The result is `nothing` when the function drops every view.

# Examples

```jldoctest
julia> sets = UniverseSets(; xkey = "nx", dict = Dict("nx" => ["A", "B", "C"]));

julia> lcs = parse_equation(["A + B == 0.05", "C == 0.02"]);

julia> PortfolioOptimisers.get_black_litterman_views(lcs, sets)
BlackLittermanViews
     P ┼ 2×3 LinearAlgebra.Transpose{Float64, Matrix{Float64}}
     Q ┼ Vector{Float64}: [0.05, 0.02]
  excl ┴ nothing
```

# Related

  - [`BlackLittermanViews`](@ref)
  - [`parse_equation`](@ref)
  - [`UniverseSets`](@ref)
  - [`strict_diagnostic`](@ref) Decides whether an unresolved name raises or warns.
  - [`universe_axis`](@ref)
  - [`counterpart_axis_names`](@ref)
  - [`add_constraint_row_term!`](@ref)
  - [`zero_round_off_sum`](@ref)
  - [`record_non_investable_drop!`](@ref)
  - [`investable_views`](@ref)
  - [`remove_excl_views`](@ref) Drops the confidences of the views this function excluded.
  - [`bl_preroll`](@ref) The caller that decides what a `nothing` answer means.
"""
function get_black_litterman_views(lcs::PR_VecPR, sets::UniverseSets,
                                   key::Option{<:AbstractString} = nothing;
                                   datatype::DataType = Float64, strict::Bool = false,
                                   ledger::Option{<:AbstractVector} = nothing)
    if isa(lcs, AbstractVector)
        @argcheck(!isempty(lcs), IsEmptyError("lcs cannot be empty"))
    end
    P = Vector{datatype}(undef, 0)
    Q = Vector{datatype}(undef, 0)
    excl = Vector{Int}(undef, 0)
    universe = constraint_row_universe(nothing, sets, key)
    k, nx, axis = universe
    At = Vector{datatype}(undef, length(nx))
    Sa = similar(At)
    nt = Vector{Int}(undef, length(nx))
    Ai = BitVector(undef, length(nx))
    for (i, lc) in enumerate(lcs)
        fill!(At, zero(eltype(At)))
        fill!(Sa, zero(eltype(Sa)))
        fill!(nt, 0)
        dropped = false
        for (v, c) in zip(lc.vars, lc.coef)
            Ai .= nx .== v
            if !any(isone, Ai)
                # A view is a **row**: `a + c == 0.05` fitted without `c` asserts
                # `a == 0.05`, which is a different and stronger claim than the caller
                # wrote — and one the Black-Litterman update would then blend the prior
                # against. So the row goes whole, whatever the name's failure was. See ADR
                # 0125.
                dropped = true
                break
            end
            add_constraint_row_term!(At, Sa, nt, Ai * c)
        end
        # `excl` carries the index either way, so `remove_excl_views` drops the confidence
        # of a row that went to a departure exactly as it drops one that resolved nothing.
        if dropped
            report_unresolved_names(lc.vars, "the view row `$(lc.eqn)`", universe, strict,
                                    ledger)
            push!(excl, i)
            continue
        end
        # Terms that cancel after a group became its assets leave their rounding (#2997).
        At .= zero_round_off_sum.(At, Sa, nt)
        if !any(!iszero, At)
            # Every name of the row resolved — one that did not took the row with it above
            # — so this row resolved and still summed to zero, by its own cancelling
            # coefficients or by holding no name at all. It is not a typo.
            msg = empty_row_msg(lc.eqn, nx, k; noun = "view", axis = axis,
                                constant = isempty(lc.vars))
            strict_diagnostic(msg, strict; id = @log_id(lc.eqn, k), exception = IsZeroError,
                              consequence = "row dropped")
            push!(excl, i)
            continue
        end
        append!(P, At)
        append!(Q, lc.rhs)
    end
    return if !isempty(P)
        P = transpose(reshape(P, length(nx), :))
        BlackLittermanViews(; P = P, Q = Q, excl = isempty(excl) ? nothing : excl)
    else
        nothing
    end
end
"""
    black_litterman_views(views::Option{<:BlackLittermanViews}, args...; kwargs...)
    black_litterman_views(views::EqnType, sets::UniverseSets,
                          key::Option{<:AbstractString} = nothing;
                          datatype::DataType = Float64, strict::Bool = false,
                          ledger::Option{<:AbstractVector} = nothing)
    black_litterman_views(views::LinearConstraintEstimator, sets::UniverseSets,
                          key::Option{<:AbstractString} = nothing;
                          datatype::DataType = Float64, strict::Bool = false,
                          ledger::Option{<:AbstractVector} = nothing)

Assemble Black-Litterman views into a [`BlackLittermanViews`](@ref), or return precomputed views unchanged.

The two routes give the same pair. When a caller passes back the [`BlackLittermanViews`](@ref) that this function assembled from a [`LinearConstraintEstimator`](@ref), it gets the same `P` and the same `Q`. A caller that precomputes the pair loses only the resolution of names.

# Algorithm

 1. When `views` is `nothing` or a [`BlackLittermanViews`](@ref), return it unchanged. The caller assembled the pair over its own universe, and this function cannot check it. The method ignores `sets`, `key`, `datatype`, `strict` and `ledger`.
 2. When `views` is a [`LinearConstraintEstimator`](@ref), select the key: `views.key` when it is not `nothing`, and the `key` argument otherwise. Do step 3 on `views.val` with that key.
 3. When `views` is an `EqnType`, parse it with [`parse_equation`](@ref) under the `==` operator alone. The result is the parsed views `lcs`. A Black-Litterman view is an equality, so the function accepts no inequality operator.
 4. Replace each group name in `lcs` by its member assets with [`replace_group_by_assets`](@ref), under `sets`. A name of the list under the key of step 2 is not a group name, also when `sets.dict` holds a group of that name. That function removes the departed members of a group *before* it divides the coefficient of the group, so the coefficient is divided among the members that remain.
 5. Assemble the pair from `lcs` with [`get_black_litterman_views`](@ref), under the key of step 2, and return its result.

# Arguments

  - `views`:

      + `nothing` or [`BlackLittermanViews`](@ref): The method returns it unchanged. The caller assembled a precomputed `P` over its own universe, and this function cannot check it.
      + `EqnType`: The method parses the equations, replaces each group by its member assets with `sets`, and assembles the pair with [`get_black_litterman_views`](@ref).
      + [`LinearConstraintEstimator`](@ref): The method calls the `EqnType` method on the `val` field of the estimator. When the `key` field of the estimator is not `nothing`, it takes precedence over the `key` argument. [`rebase_linear_constraints`](@ref) uses the same precedence: the argument is the axis that the caller uses, and the field is the override of the user.

  - `sets`: The [`UniverseSets`](@ref) that the names and the groups resolve against.

  - $(arg_dict[:ekey])

  - `datatype`: The numeric type of the coefficients and of the view returns.

  - `strict`: Passed to [`get_black_litterman_views`](@ref), which states what it raises.

  - $(arg_dict[:ledger]) The method passes it to [`replace_group_by_assets`](@ref) and to [`get_black_litterman_views`](@ref), so the ledger records a group that loses members and a row that the assembly drops.

# Returns

  - `blv::Option{<:BlackLittermanViews}`: The assembled views, the input when it is precomputed, or `nothing` when no view is left.

# Examples

```jldoctest
julia> sets = UniverseSets(; xkey = "nx", dict = Dict("nx" => ["A", "B", "C"]));

julia> black_litterman_views(["A + B == 0.05", "C == 0.02"], sets)
BlackLittermanViews
     P ┼ 2×3 LinearAlgebra.Transpose{Float64, Matrix{Float64}}
     Q ┼ Vector{Float64}: [0.05, 0.02]
  excl ┴ nothing

julia> lce = LinearConstraintEstimator(; val = ["A == 0.03", "B + C == 0.04"]);

julia> black_litterman_views(lce, sets)
BlackLittermanViews
     P ┼ 2×3 LinearAlgebra.Transpose{Float64, Matrix{Float64}}
     Q ┼ Vector{Float64}: [0.03, 0.04]
  excl ┴ nothing
```

# Related

  - [`BlackLittermanViews`](@ref)
  - [`get_black_litterman_views`](@ref)
  - [`parse_equation`](@ref)
  - [`replace_group_by_assets`](@ref) Expands a group name into its member assets.
  - [`UniverseSets`](@ref)
  - [`LinearConstraintEstimator`](@ref)
  - [`Lc_BLV`](@ref) The union of the two shapes this function admits.
"""
function black_litterman_views(views::Option{<:BlackLittermanViews}, args...; kwargs...)
    return views
end
function black_litterman_views(eqn::EqnType, sets::UniverseSets,
                               key::Option{<:AbstractString} = nothing;
                               datatype::DataType = Float64, strict::Bool = false,
                               ledger::Option{<:AbstractVector} = nothing)
    lcs = parse_equation(eqn; ops1 = ("==",), ops2 = (:call, :(==)), datatype = datatype)
    lcs = replace_group_by_assets(lcs, sets, true;
                                  nx = constraint_row_universe(nothing, sets, key)[2],
                                  ledger = ledger)
    return get_black_litterman_views(lcs, sets, key; datatype = datatype, strict = strict,
                                     ledger = ledger)
end
function black_litterman_views(lcs::LinearConstraintEstimator, sets::UniverseSets,
                               key::Option{<:AbstractString} = nothing;
                               datatype::DataType = Float64, strict::Bool = false,
                               ledger::Option{<:AbstractVector} = nothing)
    return black_litterman_views(lcs.val, sets, ifelse(isnothing(lcs.key), key, lcs.key);
                                 datatype = datatype, strict = strict, ledger = ledger)
end
"""
    assert_bl_views_conf(::Nothing, args...)
    assert_bl_views_conf(views_conf::Number, ::EqnType)
    assert_bl_views_conf(views_conf::VecNum, val::EqnType)
    assert_bl_views_conf(views_conf::Num_VecNum, views::LinearConstraintEstimator)
    assert_bl_views_conf(views_conf::Num_VecNum, views::BlackLittermanViews)

Check the view confidences of a Black-Litterman prior estimator against its views.

Each confidence must lie strictly in `(0, 1)`. A **scalar** is one confidence for all the views, for any number of views. A **vector** holds one confidence for each view that the caller wrote, so the function counts only a vector against the views. A scalar ``v`` and the constant vector of ``v`` give the same ``\\mathbf{\\Omega}`` in [`calc_omega`](@ref).

A precomputed [`BlackLittermanViews`](@ref) with `excl` holds `length(Q) + length(excl)` views that the caller wrote. [`remove_excl_views`](@ref) then removes the confidences of the views in `excl`, so one confidence remains for each row of `P`.

The bound is necessary. [`calc_omega`](@ref) changes a confidence ``v`` into the scale ``1/v - 1``, which is negative for each ``v > 1`` and each ``v < 0``. A view uncertainty matrix with a negative diagonal entry is not a covariance. Without the bound, the estimator returns a result made from such a matrix, and it raises no error. [`calc_omega`](@ref) states why the bound also refuses the two endpoints.

# Arguments

  - `views_conf`: One confidence, or a vector of confidences.
  - `views`: The views, a [`LinearConstraintEstimator`](@ref) or a [`BlackLittermanViews`](@ref).
  - `val`: The equations of a [`LinearConstraintEstimator`](@ref).

# Validation

Each method selects one shape of `views_conf` and one shape of `views`, and refuses the input that the pair does not accept.

  - `(::Nothing, args...)`: There is no confidence, so the method checks nothing.
  - `(::Number, ::EqnType)`: `0 < views_conf < 1`, through [`assert_unit_interval`](@ref). The method does not check the count, because one scalar is for any number of equations.
  - `(::VecNum, ::EqnType)`: When `val` is a vector of equations, `length(val) == length(views_conf)`. When `val` is one equation, `length(views_conf) == 1`. Then `all(x -> 0 < x < 1, views_conf)`.
  - `(::Num_VecNum, ::LinearConstraintEstimator)`: The method checks nothing itself, and sends `views.val` to the two methods above.
  - `(::Num_VecNum, ::BlackLittermanViews)`: When `views_conf` is a vector, `length(views_conf) == length(views.Q) + length(views.excl)`, with no `excl` term when `views.excl` is `nothing`. Then `all(x -> 0 < x < 1, views_conf)`. A precomputed pair resolves no name, so this is the only site that sees its confidences.

# Returns

  - `nothing`.

# Related

  - [`BlackLittermanViews`](@ref)
  - [`calc_omega`](@ref)
  - [`assert_unit_interval`](@ref)
"""
function assert_bl_views_conf(::Nothing, args...)::Nothing
    return nothing
end
function assert_bl_views_conf(views_conf::Number, ::EqnType)::Nothing
    assert_unit_interval(views_conf, :views_conf)
    return nothing
end
function assert_bl_views_conf(views_conf::VecNum, val::EqnType)::Nothing
    if isa(val, AbstractVector)
        @argcheck(length(val) == length(views_conf),
                  DimensionMismatch("length(val) = $(length(val)) must match length(views_conf) = $(length(views_conf))"))
    else
        @argcheck(length(views_conf) == 1,
                  DimensionMismatch("views_conf must have length 1 for a single view, got $(length(views_conf))"))
    end
    @argcheck(all(x -> zero(x) < x < one(x), views_conf),
              DomainError(views_conf,
                          "`views_conf` holds $(count(x -> !(zero(x) < x < one(x)), views_conf)) entries outside `(0, 1)`. A view confidence scales the view uncertainty by `1 / v - 1`, so every entry must lie in `(0, 1)`."))
    return nothing
end
function assert_bl_views_conf(views_conf::Num_VecNum,
                              views::LinearConstraintEstimator)::Nothing
    return assert_bl_views_conf(views_conf, views.val)
end
function assert_bl_views_conf(views_conf::Num_VecNum, views::BlackLittermanViews)::Nothing
    # A scalar broadcasts over every view, which is what `calc_omega`'s scalar branch is for,
    # and the equation-shaped routes above accept it over any number of views. Only a vector
    # states one confidence per view, so only a vector is length-checked. Checking a scalar
    # here refused `views_conf = 0.4` over two precomputed views while accepting `[0.4, 0.4]`,
    # which reaches `calc_omega` as the same number.
    if isa(views_conf, AbstractVector)
        # A vector holds one confidence for each view the caller wrote, as on the
        # equation-shaped routes, and `remove_excl_views` then drops the entries of `excl`.
        # Counted against `Q` alone, a vector over the kept rows lost an entry there and
        # `calc_omega` broadcast the one that was left over every row.
        n = length(views.Q) + (isnothing(views.excl) ? 0 : length(views.excl))
        @argcheck(length(views_conf) == n,
                  DimensionMismatch("length(views_conf) ($(length(views_conf))) must match the number of views that the caller wrote, length(views.Q) + length(views.excl) ($n)"))
    end
    # Precomputed views resolve no names, so this is the only site that sees their confidences.
    # Without the bound a confidence outside `(0, 1)` reaches `calc_omega`, whose `1/v - 1` scale
    # is then negative, and the estimator answers from a view uncertainty matrix that is not a
    # covariance. The equation-shaped view routes above already refuse the same input.
    @argcheck(all(x -> zero(x) < x < one(x), views_conf),
              DomainError(views_conf,
                          "`views_conf` holds $(count(x -> !(zero(x) < x < one(x)), views_conf)) entries outside `(0, 1)`. A view confidence scales the view uncertainty by `1 / v - 1`, so every entry must lie in `(0, 1)`."))
    return nothing
end

"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype of the periods that the views of a Black-Litterman prior can describe.

An [`EmpiricalPrior`](@ref) with a `horizon` states moments of the compounded returns over that horizon. The views of a Black-Litterman prior over it can describe one period of the data, or the whole horizon. The field `view_period` of each Black-Litterman prior states which. A prior with no horizon does not read it.

The period also holds for the risk-free rate `rf` and for the equilibrium mean, because the update compares them with the views.

# Interfaces

A new period needs a method of this function, with a `Number` as the horizon:

  - [`horizon_exponent`](@ref): The exponent that takes the posterior to the horizon, or `nothing` when the update reads the moments over the horizon.

# Related

  - [`OnePeriodViews`](@ref)
  - [`HorizonViews`](@ref)
  - [`BlackLittermanPrior`](@ref)
  - [`BayesianBlackLittermanPrior`](@ref)
  - [`FactorBlackLittermanPrior`](@ref)
  - [`AugmentedBlackLittermanPrior`](@ref)
"""
abstract type AbstractViewPeriod <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Each view describes one period of the data, and the posterior compounds to the horizon.

This is the default of each Black-Litterman prior, and the meaning that a view has in an entropy pooling prior. With daily returns and a horizon of 252, the view `"A - B == 0.0002"` is a difference of `0.0002` for each day. The update reads the one-period image of the prior moments. A view does not change when the horizon changes.

The default `tau` is one over the number of observations, which is the variance of the mean over one period.

# Constructors

    OnePeriodViews() -> OnePeriodViews

# Examples

```jldoctest
julia> OnePeriodViews()
OnePeriodViews()
```

# Related

  - [`AbstractViewPeriod`](@ref)
  - [`HorizonViews`](@ref)
  - [`compounded_posterior`](@ref)
"""
struct OnePeriodViews <: AbstractViewPeriod end
"""
$(DocStringExtensions.TYPEDEF)

Each view describes the whole horizon of the prior.

Use it for an opinion such as "A beats B by 5 % this year", with yearly moments from a horizon of 252 days: `"A - B == 0.05"`. The update reads the moments over the horizon, and `rf` is a rate over the horizon.

The mean over ``h`` periods has an error of about ``h`` times the error over one period, and the covariance grows with ``h`` alone. The default `tau` of a prior with these views is thus ``h / T`` in place of ``1 / T``, with ``T`` the number of observations. A `tau` of the caller does not change. The form ``h / T`` is of first order in the returns of one period. A [`BayesianBlackLittermanPrior`](@ref) keeps ``1 / T``, because it weighs each view against the covariance of the returns and not against the error of the mean.

An entropy pooling prior has no such option. A difference of two compounded means is not linear in the probabilities. A view on a tail or on a higher moment over a horizon has no exact form over one period.

# Constructors

    HorizonViews() -> HorizonViews

# Examples

```jldoctest
julia> HorizonViews()
HorizonViews()
```

# Related

  - [`AbstractViewPeriod`](@ref)
  - [`OnePeriodViews`](@ref)
  - [`view_mean_count`](@ref)
"""
struct HorizonViews <: AbstractViewPeriod end
"""
    horizon_exponent(vp::AbstractViewPeriod, horizon::Nothing) -> Nothing
    horizon_exponent(vp::OnePeriodViews, horizon::Number) -> Number
    horizon_exponent(vp::HorizonViews, horizon::Number) -> Nothing

Gives the exponent that takes a Black-Litterman posterior from the period of its views to the horizon.

[`view_prior`](@ref), [`view_mean_count`](@ref), [`view_period_rate`](@ref) and [`compounded_posterior`](@ref) read the exponent. `nothing` leaves the moments as they are.

# Arguments

  - `vp`: The period of the views.
  - `horizon`: The horizon that the wrapped prior result states, or `nothing`.

# Returns

  - `k::Option{<:Number}`: `horizon` under [`OnePeriodViews`](@ref). `nothing` under [`HorizonViews`](@ref), and for no horizon.

# Related

  - [`AbstractViewPeriod`](@ref)
  - [`AbstractHorizonLift`](@ref)
"""
function horizon_exponent(::AbstractViewPeriod, ::Nothing)
    return nothing
end
function horizon_exponent(::OnePeriodViews, horizon::Number)
    return horizon
end
function horizon_exponent(::HorizonViews, ::Number)
    return nothing
end
"""
    view_prior(k::Nothing, pr::AbstractPriorResult) -> AbstractPriorResult
    view_prior(k::Number, pr::AbstractPriorResult) -> AbstractPriorResult

Gives the prior result whose moments describe the period of the Black-Litterman views.

# Arguments

  - `k`: The exponent of [`horizon_exponent`](@ref).
  - $(arg_dict[:pr])

# Returns

  - `pr::AbstractPriorResult`: The argument itself for `k = nothing`, and the answer of [`one_period_prior`](@ref) otherwise.

# Related

  - [`AbstractViewPeriod`](@ref)
  - [`one_period_prior`](@ref)
"""
function view_prior(::Nothing, pr::AbstractPriorResult)
    return pr
end
function view_prior(::Number, pr::AbstractPriorResult)
    return one_period_prior(pr)
end
"""
    view_mean_count(k::Option{<:Number}, horizon::Option{<:Number}, T::Number) -> Number

Gives the number of observations of the prior mean over the period of the Black-Litterman views.

[`bl_preroll`](@ref) takes one over this number as the default `tau`. A sample of ``T`` periods holds ``T / h`` horizons of ``h`` periods, so views over the horizon read ``T / h``.

# Arguments

  - `k`: The exponent of [`horizon_exponent`](@ref).
  - `horizon`: The horizon of the wrapped prior result, or `nothing`.
  - `T`: The number of observations of the prior mean, in periods of the data.

# Returns

  - `T::Number`: `T / horizon` for views over the horizon, and `T` otherwise.

# Related

  - [`HorizonViews`](@ref)
  - [`bl_preroll`](@ref)
"""
function view_mean_count(::Option{<:Number}, ::Option{<:Number}, T::Number)
    return T
end
function view_mean_count(::Nothing, horizon::Number, T::Number)
    return T / oftype(inv(T), horizon)
end
"""
    view_period_rate(k::Nothing, rf::Number) -> Tuple{Nothing, Number}
    view_period_rate(k::Number, rf::Number) -> Tuple{Number, Nothing}

Gives the risk-free rate at the one place where a [`BayesianBlackLittermanPrior`](@ref) adds it.

A rate over one period of a horizon joins the intercepts of the regression, so the asset moments compound with it. Each other rate joins the asset mean of the result.

# Arguments

  - `k`: The exponent of [`horizon_exponent`](@ref).
  - `rf`: The risk-free rate, over the period of the views.

# Returns

  - `(b_rf, mu_rf)::Tuple`: The rate that joins the intercepts, and the rate that joins the asset mean of the result. One of them is `nothing`.

# Related

  - [`apply_rf`](@ref)
  - [`AbstractViewPeriod`](@ref)
"""
function view_period_rate(::Nothing, rf::Number)
    return nothing, rf
end
function view_period_rate(::Number, rf::Number)
    return rf, nothing
end
"""
    compounded_posterior(k::Nothing, mu::VecNum, prior_sigma::MatNum,
                         posterior_sigma::MatNum) -> Tuple{VecNum, MatNum}
    compounded_posterior(k::Number, mu::VecNum, prior_sigma::MatNum,
                         posterior_sigma::MatNum) -> Tuple{VecNum, MatNum}

Takes a Black-Litterman posterior from one period to the horizon.

The posterior covariance of [`vanilla_posteriors`](@ref) is a sum of two parts. The prior covariance describes returns that are new in each period. The rest is the variance of the error of the posterior mean. That error is the same number in each period of the horizon, so its variance grows with ``k^2``, and the variance of the returns grows with ``k``. The function thus compounds the two parts apart. Over 252 periods and a sample of 1500, the whole posterior covariance compounded as new returns gives a variance that is 14 % too small.

# Mathematical definition

The error scales the mean gross return of each period by one factor, log-normal and independent of the returns of the period. It adds ``\\mathbf{E}`` to their covariance. Then:

```math
\\begin{align}
\\hat{\\mu}_{k, i} &= g_i^k - 1\\,, \\\\
\\hat{\\Sigma}_{k, ij} &= g_i^k g_j^k \\left(\\left(1 + \\frac{\\Sigma_{ij}}{g_i g_j}\\right)^{k} \\left(1 + \\frac{E_{ij}}{g_i g_j + \\Sigma_{ij}}\\right)^{k^2} - 1\\right)\\,, \\\\
\\mathbf{E} &= \\hat{\\mathbf{\\Sigma}} - \\mathbf{\\Sigma}\\,, \\quad g_i = 1 + \\hat{\\mu}_i\\,.
\\end{align}
```

Where:

  - ``\\hat{\\boldsymbol{\\mu}}``, ``\\hat{\\mathbf{\\Sigma}}``: Posterior mean and posterior covariance over one period.
  - ``\\mathbf{\\Sigma}``: Prior covariance over one period.
  - ``\\mathbf{E}``: Covariance of the error of the posterior mean.
  - ``k``: Number of periods.
  - ``\\hat{\\boldsymbol{\\mu}}_k``, ``\\hat{\\mathbf{\\Sigma}}_k``: Posterior mean and posterior covariance over the horizon.

With no error, the covariance is the one of [`compounded_covariance`](@ref). Over one period, with ``k = 1``, the covariance is the posterior covariance itself. The mean is the compounded posterior mean, as in each other prior of the library. It leaves out the small growth that an uncertain mean adds to a compounded return.

# Arguments

  - `k`: The exponent of [`horizon_exponent`](@ref), or `nothing` to return `mu` and `posterior_sigma` themselves.
  - `mu`: The posterior mean over one period, with the risk-free rate.
  - `prior_sigma`: The covariance that the views updated, without the error of the mean that it can hold, from [`process_covariance`](@ref).
  - `posterior_sigma`: The posterior covariance, before its matrix processing.

# Validation

  - The rules of [`compounded_mean`](@ref) on `mu`, and those of [`gross_return_covariance`](@ref) on the two parts of the covariance.
  - The rules of [`assert_finite_horizon`](@ref) on the answer.

# Returns

  - `(mu_k, sigma_k)::Tuple{VecNum, MatNum}`: The posterior moments at the horizon.

# Related

  - [`AbstractViewPeriod`](@ref)
  - [`compounded_moments`](@ref)
  - [`vanilla_posteriors`](@ref)
"""
function compounded_posterior(::Nothing, mu::VecNum, ::MatNum, posterior_sigma::MatNum)
    return mu, posterior_sigma
end
function compounded_posterior(k::Number, mu::VecNum, prior_sigma::MatNum,
                              posterior_sigma::MatNum)
    mu_k = compounded_mean(mu, k)
    r = gross_return_covariance(mu, mu, prior_sigma)
    # The error over the second moment of the returns, so one period gives the posterior.
    c = (gross_return_covariance(mu, mu, posterior_sigma) .- r) ./ (1 .+ r)
    e = convert(promote_type(eltype(mu), eltype(r), eltype(c)), k)
    a = exp.(e .* log1p.(mu))
    sigma_k = a .* transpose(a) .* expm1.(e .* log1p.(r) .+ e^2 .* log1p.(c))
    assert_finite_horizon(k, sigma_k)
    return mu_k, sigma_k
end
"""
    process_covariance(k::Option{<:Number}, pr::AbstractPriorResult, sigma::MatNum) -> MatNum
    process_covariance(one_period_sigma::Nothing, k, pr, sigma) -> MatNum
    process_covariance(one_period_sigma::MatNum, k, pr, sigma) -> MatNum

Gives the part of a prior covariance that describes returns that are new in each period.

[`compounded_posterior`](@ref) compounds that part apart from the error of the mean. A prior that is a Black-Litterman posterior itself holds both parts, and its `one_period_sigma` tells them apart.

# Mathematical definition

Let ``\\ell_{1}`` and ``\\ell_{h}`` be the logarithms of one plus the relative covariance over one period and over ``h`` periods. The new returns add ``s`` and the error adds ``c`` over one period:

```math
\\begin{align}
\\ell_{1} &= s + c\\,, \\\\
\\ell_{h} &= h s + h^2 c\\,, \\\\
s &= \\ell_{1} - \\frac{\\ell_{h} - h \\ell_{1}}{h^2 - h}\\,.
\\end{align}
```

Where:

  - ``\\ell_{1}``, ``\\ell_{h}``: ``\\log(1 + \\Sigma_{ij} / (g_i g_j))`` over one period and over the horizon, with the mean gross returns ``g`` of the same period.
  - ``s``, ``c``: The parts of the new returns and of the error of the mean.
  - ``h``: The horizon of `pr`.

# Arguments

  - `one_period_sigma`: The covariance over one period that `pr` states, or `nothing`.
  - `k`: The exponent of [`horizon_exponent`](@ref).
  - $(arg_dict[:pr])
  - `sigma`: The covariance of `pr` over the period of the views.

# Returns

  - `sigma::MatNum`: The covariance of the new returns, over the period of the views. It is the argument for a prior that states no `one_period_sigma`, and for a horizon of one period.

# Related

  - [`compounded_posterior`](@ref)
  - [`stated_one_period_covariance`](@ref)
"""
function process_covariance(k::Option{<:Number}, pr::AbstractPriorResult, sigma::MatNum)
    return process_covariance(stated_one_period_covariance(pr), k, pr, sigma)
end
function process_covariance(::Nothing, ::Option{<:Number}, ::AbstractPriorResult,
                            sigma::MatNum)
    return sigma
end
function process_covariance(one_period_sigma::MatNum, k::Option{<:Number},
                            pr::AbstractPriorResult, sigma::MatNum)
    h = pr.horizon
    if isone(h)
        return sigma
    end
    mu = one_period_mean(pr)
    h = convert(eltype(mu), h)
    l1 = log1p.(gross_return_covariance(mu, mu, one_period_sigma))
    lh = log1p.(gross_return_covariance(pr.mu, pr.mu, pr.sigma))
    s = l1 .- (lh .- h .* l1) ./ (h^2 - h)
    mu, s = isnothing(k) ? (pr.mu, h .* s) : (mu, s)
    return (one(eltype(mu)) .+ mu) .* transpose(one(eltype(mu)) .+ mu) .* expm1.(s)
end
"""
    one_period_posterior(mp::AbstractMatrixProcessingEstimator, k::Option{<:Number},
                         horizon::Option{<:Number}, mu::VecNum, process_sigma::MatNum,
                         posterior_sigma::MatNum, X::MatNum, T::Number;
                         kwargs...) -> Option{<:MatNum}

Gives the covariance over one period that a Black-Litterman posterior states in `one_period_sigma`.

# Algorithm

 1. With no `horizon`, return `nothing`, because the posterior describes one period.
 2. For views over one period, take `posterior_sigma`. For views over the horizon, take it to one period with [`compounded_posterior`](@ref) at the exponent `1 / horizon`. A posterior over the horizon with no image over one period gives `nothing`. In that case [`compounded_posterior`](@ref) raises a [`SingularFitError`](@ref), which the method catches, so the fit of the prior still gives its posterior over the horizon. [`one_period_prior`](@ref) then raises the error that names the entry.
 3. Process the matrix with `mp`, as the posterior with no horizon is processed.

# Arguments

  - `mp`: The matrix processing of the posterior covariance.
  - `k`: The exponent of [`horizon_exponent`](@ref).
  - `horizon`: The horizon of the prior, or `nothing`.
  - `mu`: The posterior mean, over the period of the views.
  - `process_sigma`: The answer of [`process_covariance`](@ref).
  - `posterior_sigma`: The posterior covariance over the period of the views, before its matrix processing.
  - `X`: The returns that the matrix processing reads.
  - `T`: The number of observations of the covariance.
  - `kwargs...`: Keyword arguments of [`sample_matrix_processing!`](@ref).

# Returns

  - `one_period_sigma::Option{<:MatNum}`: The covariance over one period, or `nothing`.

# Related

  - [`compounded_posterior`](@ref)
  - [`LowOrderPrior`](@ref)
"""
function one_period_posterior(::AbstractMatrixProcessingEstimator, ::Option{<:Number},
                              ::Nothing, ::VecNum, ::MatNum, ::MatNum, ::MatNum, ::Number;
                              kwargs...)
    return nothing
end
function one_period_posterior(mp::AbstractMatrixProcessingEstimator, k::Option{<:Number},
                              horizon::Number, mu::VecNum, process_sigma::MatNum,
                              posterior_sigma::MatNum, X::MatNum, T::Number; kwargs...)
    one_period_sigma = if isnothing(k)
        try
            compounded_posterior(inv(horizon), mu, process_sigma, posterior_sigma)[2]
        catch e
            if !(isa(e, SingularFitError))
                rethrow()
            end
            return nothing
        end
    else
        copy(posterior_sigma)
    end
    sample_matrix_processing!(mp, one_period_sigma, X, T; kwargs...)
    return one_period_sigma
end

public AbstractViewPeriod
export black_litterman_views, BlackLittermanViews, OnePeriodViews, HorizonViews
