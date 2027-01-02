"""
$(DocStringExtensions.TYPEDEF)

Supertype for the algorithms that name the clock a one-off fee charge falls on.

[`Fees`](@ref) and [`FeesEstimator`](@ref) each carry this family in their `fa` field, bound to `Option{<:AbstractFeeAmortisation}`. The field decides which observations of a return series carry the fixed charges `fl`, `fs` and `flq`. It affects no other term, because `l`, `s`, `tn` and `lq` are rates per period and charge on every observation. The family has two leaves. [`FirstObservationFees`](@ref) charges the two fixed amounts one time, on the first observation, and [`AmortisedFees`](@ref) spreads them evenly over a horizon instead. A `nothing` `fa` is the default, and it names the first-observation clock.

Every site that reads the field dispatches on the leaf it holds, not on this supertype. A third clock added to the family therefore raises a `MethodError` until someone writes its methods. The supertype groups the clocks and implements none of them.

The cross-validation schemes hold the same family in a field of the same name. There it overrides the fee's own clock for a fold's realised series. [`fold_evaluation`](@ref) reads that field, and a `nothing` there inherits the clock of the fee.

# Related

  - [`AmortisedFees`](@ref)
  - [`FirstObservationFees`](@ref)
  - [`Fees`](@ref)
  - [`FeesEstimator`](@ref)
  - [`fold_evaluation`](@ref)
  - [`Option`](@ref)
  - [`AbstractAlgorithm`](@ref)
"""
abstract type AbstractFeeAmortisation <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Spreads the one-off terms of a fee, the fixed charges `fl`, `fs` and `flq`, evenly over a holding period.

The algorithm holds no number. Every site that charges a fee knows the observation count it charges over and passes it in. [`charge_fees`](@ref) passes the length of the series, [`calc_total_fees`](@ref) takes the horizon as an argument, and the model passes the observation count of the fit. No field stores the count of the holding period, so the count cannot disagree with the series that the site charges.

[`FirstObservationFees`](@ref) names the other clock, which charges the two fixed terms one time, on the first observation. A `nothing` `fa` names that clock too.

The turnover charge `tn` is a rate per period, so it charges on every observation beside `l` and `s`. This algorithm never divides it.

# Constructors

    AmortisedFees() -> AmortisedFees

# Examples

```jldoctest
julia> AmortisedFees()
AmortisedFees()
```

# Related

  - [`AbstractFeeAmortisation`](@ref)
  - [`Fees`](@ref)
  - [`FeesEstimator`](@ref)
  - [`calc_fees`](@ref)
  - [`charge_fees`](@ref)
"""
struct AmortisedFees <: AbstractFeeAmortisation end
"""
$(DocStringExtensions.TYPEDEF)

Charges the one-off terms of a fee, the fixed charges `fl`, `fs` and `flq`, on the first observation of a return series.

The algorithm holds no number, and it names the same clock as a `nothing` `fa`. On a [`Fees`](@ref) it is therefore a synonym for `nothing`. A caller that must name this clock uses this type. The `fa` field of a cross-validation scheme is such a caller. There `nothing` inherits the clock of the fee, so the scheme needs a different value for the first-observation clock.

The turnover charge `tn` is a rate per period, so it charges on every observation beside `l` and `s`. This algorithm never moves it.

# Constructors

    FirstObservationFees() -> FirstObservationFees

# Examples

```jldoctest
julia> FirstObservationFees()
FirstObservationFees()
```

# Related

  - [`AbstractFeeAmortisation`](@ref)
  - [`AmortisedFees`](@ref)
  - [`Fees`](@ref)
  - [`FeesEstimator`](@ref)
  - [`calc_fees`](@ref)
  - [`charge_fees`](@ref)
  - [`fold_evaluation`](@ref)
"""
struct FirstObservationFees <: AbstractFeeAmortisation end
"""
$(DocStringExtensions.TYPEDEF)

Names the per-asset fee rates, for [`fees_constraints`](@ref) to align to a universe.

Every fee field accepts a dictionary, a pair, or a vector of pairs keyed by asset or group name. The matching `d*` field fills every asset that the keys miss. Each default fills only its own field. `l` draws on `dl`, `s` on `ds`, `fl` on `dfl` and `fs` on `dfs`, and none draws on a neighbour's default. [`fees_constraints`](@ref) resolves the names against a [`UniverseSets`](@ref) and returns a [`Fees`](@ref), whose fee fields are plain per-asset vectors and whose `kwargs` is the `kwargs` of this estimator.

!!! warning

    `l`, `s`, `tn` and `lq` are rates per period, and each of them charges on every observation of a return series. `fa` affects none of the four. `fl`, `fs` and `flq` charge each non-zero position one time for the whole holding period. On a return series they are a fraction of capital, and in the finite allocation they are a currency amount. `fa` names the clock they fall on, and a `nothing` `fa` charges them on the first observation. The units of the fees and returns must also be consistent.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    FeesEstimator(;
        tn::Option{<:TnE_Tn} = nothing,
        l::Option{<:VectorEstValType} = nothing,
        s::Option{<:VectorEstValType} = nothing,
        fl::Option{<:VectorEstValType} = nothing,
        fs::Option{<:VectorEstValType} = nothing,
        lq::Option{<:TnE_Tn} = nothing,
        flq::Option{<:TnE_Tn} = nothing,
        dl::Option{<:Number} = nothing,
        ds::Option{<:Number} = nothing,
        dfl::Option{<:Number} = nothing,
        dfs::Option{<:Number} = nothing,
        fa::Option{<:AbstractFeeAmortisation} = nothing,
        kwargs::NamedTuple = (; atol = 1e-8)
    ) -> FeesEstimator

Keywords correspond to the struct's fields.

## Validation

  - The constructor checks `l`, `fl`, `fs`, `dl`, `dfl` and `dfs` with [`assert_nonempty_nonneg_finite_val`](@ref).
  - The constructor checks `s` and `ds` with [`assert_nonempty_finite_val`](@ref). A negative short rate is a credit. The bound `s >= -l` reads both rates on one asset axis, so [`Fees`](@ref) checks it after the resolution, through [`assert_short_fee_convex`](@ref).

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `tn`: Recursively updated through [`factory`](@ref).
  - `lq`: Recursively updated through [`factory`](@ref).
  - `flq`: Recursively updated through [`factory`](@ref).

## View parameters

[`port_opt_view`](@ref) takes the view of these `@vprop` fields at the selected indices:

  - `tn`: Recursively viewed through [`port_opt_view`](@ref).
  - `l`: Sliced to the selected indices through [`port_opt_view`](@ref).
  - `s`: Sliced to the selected indices through [`port_opt_view`](@ref).
  - `fl`: Sliced to the selected indices through [`port_opt_view`](@ref).
  - `fs`: Sliced to the selected indices through [`port_opt_view`](@ref).
  - `lq`: Recursively viewed through [`port_opt_view`](@ref).
  - `flq`: Recursively viewed through [`port_opt_view`](@ref).

The estimator states every term over one universe, so one index slices every term. [`investable_fees_view`](@ref) alone splits the axes, on the resolved [`Fees`](@ref).

# Examples

```jldoctest
julia> FeesEstimator(; tn = TurnoverEstimator(; w = [0.2, 0.3, 0.5], val = Dict("A" => 0.1)),
                     l = Dict("A" => 0.001, "B" => 0.002), s = ["A" => 0.001, "B" => 0.002],
                     fl = Dict("A" => 5.0), fs = ["B" => 10.0])
FeesEstimator
      tn ┼ TurnoverEstimator
         │       w ┼ Vector{Float64}: [0.2, 0.3, 0.5]
         │     val ┼ Dict{String, Float64}: Dict("A" => 0.1)
         │    dval ┼ nothing
         │   fixed ┴ Bool: false
       l ┼ Dict{String, Float64}: Dict("B" => 0.002, "A" => 0.001)
       s ┼ Vector{Pair{String, Float64}}: ["A" => 0.001, "B" => 0.002]
      fl ┼ Dict{String, Float64}: Dict("A" => 5.0)
      fs ┼ Vector{Pair{String, Float64}}: ["B" => 10.0]
      lq ┼ nothing
     flq ┼ nothing
      dl ┼ nothing
      ds ┼ nothing
     dfl ┼ nothing
     dfs ┼ nothing
      fa ┼ nothing
  kwargs ┴ @NamedTuple{atol::Float64}: (atol = 1.0e-8,)
```

# Related

  - [`Fees`](@ref)
  - [`TurnoverEstimator`](@ref)
  - [`Turnover`](@ref)
  - [`AbstractEstimator`](@ref)
  - [`Option`](@ref)
  - [`TnE_Tn`](@ref)
  - [`VectorEstValType`](@ref)
  - [`AbstractFeeAmortisation`](@ref)
  - [`AmortisedFees`](@ref)
  - [`fees_constraints`](@ref)
  - [`factory`](@ref)
  - [`port_opt_view`](@ref)
"""
@propagatable @concrete struct FeesEstimator <: AbstractEstimator
    """
    $(field_dict[:tn_fees])
    """
    @fprop @vprop tn
    """
    $(field_dict[:l_fees])
    """
    @vprop l
    """
    $(field_dict[:s_fees])
    """
    @vprop s
    """
    $(field_dict[:fl])
    """
    @vprop fl
    """
    $(field_dict[:fs])
    """
    @vprop fs
    """
    $(field_dict[:lq_fees])
    """
    @fprop @vprop lq
    """
    $(field_dict[:flq_fees])
    """
    @fprop @vprop flq
    """
    $(field_dict[:dl])
    """
    dl
    """
    $(field_dict[:ds])
    """
    ds
    """
    $(field_dict[:dfl])
    """
    dfl
    """
    $(field_dict[:dfs])
    """
    dfs
    """
    $(field_dict[:fa_fees])
    """
    fa
    """
    $(field_dict[:kwargs_fee])
    """
    kwargs
    function FeesEstimator(tn::Option{<:TnE_Tn}, l::Option{<:VectorEstValType},
                           s::Option{<:VectorEstValType}, fl::Option{<:VectorEstValType},
                           fs::Option{<:VectorEstValType}, lq::Option{<:TnE_Tn} = nothing,
                           flq::Option{<:TnE_Tn} = nothing, dl::Option{<:Number} = nothing,
                           ds::Option{<:Number} = nothing, dfl::Option{<:Number} = nothing,
                           dfs::Option{<:Number} = nothing,
                           fa::Option{<:AbstractFeeAmortisation} = nothing,
                           kwargs::NamedTuple = (; atol = 1e-8))::FeesEstimator
        assert_nonempty_nonneg_finite_val(l, :l)
        # A negative short rate is a credit, and `Fees` checks it against `l` after the
        # resolution, because only then do the two rates sit on one asset axis.
        assert_nonempty_finite_val(s, :s)
        assert_nonempty_nonneg_finite_val(fl, :fl)
        assert_nonempty_nonneg_finite_val(fs, :fs)
        assert_nonempty_nonneg_finite_val(dl, :dl)
        assert_nonempty_finite_val(ds, :ds)
        assert_nonempty_nonneg_finite_val(dfl, :dfl)
        assert_nonempty_nonneg_finite_val(dfs, :dfs)
        return new{typeof(tn), typeof(l), typeof(s), typeof(fl), typeof(fs), typeof(lq),
                   typeof(flq), typeof(dl), typeof(ds), typeof(dfl), typeof(dfs),
                   typeof(fa), typeof(kwargs)}(tn, l, s, fl, fs, lq, flq, dl, ds, dfl, dfs,
                                               fa, kwargs)
    end
end
function FeesEstimator(; tn::Option{<:TnE_Tn} = nothing,
                       l::Option{<:VectorEstValType} = nothing,
                       s::Option{<:VectorEstValType} = nothing,
                       fl::Option{<:VectorEstValType} = nothing,
                       fs::Option{<:VectorEstValType} = nothing,
                       lq::Option{<:TnE_Tn} = nothing, flq::Option{<:TnE_Tn} = nothing,
                       dl::Option{<:Number} = nothing, ds::Option{<:Number} = nothing,
                       dfl::Option{<:Number} = nothing, dfs::Option{<:Number} = nothing,
                       fa::Option{<:AbstractFeeAmortisation} = nothing,
                       kwargs::NamedTuple = (; atol = 1e-8))::FeesEstimator
    return FeesEstimator(tn, l, s, fl, fs, lq, flq, dl, ds, dfl, dfs, fa, kwargs)
end
"""
$(DocStringExtensions.TYPEDEF)

The charges of the sale of the assets that a selection step of a `Pipeline` left out of the universe of a fit.

A book that holds such an asset must sell it. The fee charges the sale at `lq` when the caller states that rate, and at the turnover rate `tn` of the asset otherwise. It also charges `flq` when the caller states it. [`selection_exit_fees`](@ref) gives the rule.

The fit sees no column for the asset. The charge thus has axes of its own, and [`Fees`](@ref) carries it in its field `exits`. Each [`Turnover`](@ref) holds the previous weights of the assets beside their rates, so a reader needs no other data.

[`state_selection_exits`](@ref) builds it. A caller does not.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    SelectionExits(; lq::Option{<:Turnover} = nothing, flq::Option{<:Turnover} = nothing) -> SelectionExits

Keywords correspond to the struct's fields.

## Validation

  - `lq` or `flq` is stated, else an `IsNothingError`.

# Related

  - [`Fees`](@ref)
  - [`Turnover`](@ref)
  - [`state_selection_exits`](@ref)
  - [`join_exits`](@ref)
  - [`calc_liquidation_fees`](@ref)
  - [`calc_fixed_liquidation_fees`](@ref)
"""
@concrete struct SelectionExits <: AbstractResult
    """
    `lq`: Proportional fees of the sale of the assets that the selection left out, at the rate `lq` or `tn` of the fee, or `nothing`.
    """
    lq
    """
    `flq`: Fixed fees of the sale of the assets that the selection left out, or `nothing`.
    """
    flq
    function SelectionExits(lq::Option{<:Turnover}, flq::Option{<:Turnover})
        @argcheck(!(isnothing(lq) && isnothing(flq)),
                  IsNothingError("an exit states a proportional rate `lq`, a fixed rate `flq`, or both"))
        return new{typeof(lq), typeof(flq)}(lq, flq)
    end
end
function SelectionExits(; lq::Option{<:Turnover} = nothing,
                        flq::Option{<:Turnover} = nothing)::SelectionExits
    return SelectionExits(lq, flq)
end
"""
$(DocStringExtensions.TYPEDEF)

Charges a portfolio a turnover fee, a long or short proportional fee, and a long or short fixed fee.

The long and short components key on the sign of the position, not on the sign of the trade. An asset held long pays `l` and `fl`, and an asset held short pays `s` and `fs`, whatever the direction of the rebalance that reached it. The turnover component keys on the trade instead. It holds a [`Turnover`](@ref) whose `val` is a per-asset fee rate rather than a bound.

Two more fields charge a forced exit. `lq` is a proportional rate and `flq` a fixed amount, and both price the sale to zero of the positions of the assets that left the Investable Mask. Each is a [`Turnover`](@ref) whose `w` holds the previous weights of those assets.

A fixed fee is a charge per position held, whatever its size. Only a non-zero position pays one, and `isapprox` receives `kwargs` to decide how near zero counts as zero.

A fee value is either a scalar, which applies to all assets, or a vector of per-asset values. [`calc_fees`](@ref) computes the portfolio fees and [`calc_asset_fees`](@ref) the per asset fees.

!!! warning

    `l`, `s`, `tn` and `lq` are rates per period, and each of them charges on every observation of a return series. `fa` affects none of the four. `fl`, `fs` and `flq` charge each non-zero position one time for the whole holding period. On a return series they are a fraction of capital, and in the finite allocation they are a currency amount. `fa` names the clock they fall on, and a `nothing` `fa` charges them on the first observation. The units of the fees and returns must also be consistent.

## The axis a fee is on

A caller states every field over the full universe, the two liquidation charges `lq` and `flq` included, because a caller cannot know which asset will delist. [`investable_fees_view`](@ref) then places the fee on the axes the Investable Mask defines. It puts the five holding fields on the investable assets and `lq` and `flq` on the complement.

`investable_fees_view` records the mask it reduced on in `imsk`, so a reader of the returned fee can tell which axes it is on. A `nothing` `imsk` means the fee is a caller's statement on the full universe, and a `BitVector` means `investable_fees_view` has run. A caller writes the field only on a fee that the caller reduced by hand. When an unmarked fee meets `investable_fees_view` with no mask, no asset has left. The verb then drops `lq` and `flq`, and does not charge every position as a forced exit. When a marked fee meets `investable_fees_view` a second time, the verb returns it untouched.

# Mathematical definition

## Portfolio fees

On a return series, the fee of the portfolio has a term per period and a one-off term:

```math
\\begin{align}
F_{\\text{r}}(\\boldsymbol{w}) &\\coloneqq F_{\\text{Tn}} + F_{\\text{p}} + F_{\\text{lq}} \\\\
F_{\\text{o}}(\\boldsymbol{w}) &\\coloneqq F_{\\text{f}} + F_{\\text{flq}} \\\\
F_{\\text{Tn}}(\\boldsymbol{w}) &= \\boldsymbol{Tn} \\cdot \\boldsymbol{f}_{\\text{Tn}}\\\\
F_{\\text{p}}(\\boldsymbol{w}) &= \\left(1\\left\\{\\boldsymbol{w} \\geq 0\\right\\} \\odot \\boldsymbol{w}\\right) \\cdot \\boldsymbol{f}_{\\text{p}}^{+} - \\left(1\\left\\{\\boldsymbol{w} \\lt 0\\right\\} \\odot \\boldsymbol{w}\\right) \\cdot \\boldsymbol{f}_{\\text{p}}^{-} \\\\
F_{\\text{f}}(\\boldsymbol{w}) &= 1\\left\\{\\boldsymbol{w} \\geq 0 \\land \\boldsymbol{w} \\neq 0\\right\\} \\cdot \\boldsymbol{f}_{\\text{f}}^{+} + 1\\left\\{\\boldsymbol{w} \\lt 0 \\land \\boldsymbol{w} \\neq 0\\right\\} \\cdot\\boldsymbol{f}_{\\text{f}}^{-} \\\\
F_{\\text{lq}} &= \\left\\lvert \\boldsymbol{w}_{\\text{lq}} \\right\\rvert \\cdot \\boldsymbol{f}_{\\text{lq}} \\\\
F_{\\text{flq}} &= 1\\left\\{\\boldsymbol{w}_{\\text{flq}} \\neq 0\\right\\} \\cdot \\boldsymbol{f}_{\\text{flq}}
\\end{align}
```

The clock `fa` puts the one-off term on the observations ``t = 1, \\ldots, T`` of the series:

```math
\\begin{align}
c_t(\\boldsymbol{w}) &= F_{\\text{r}}(\\boldsymbol{w}) + 1\\left\\{t = 1\\right\\} F_{\\text{o}}(\\boldsymbol{w}) && \\text{a } \\texttt{nothing} \\text{ or a } \\texttt{FirstObservationFees} \\text{ clock,} \\\\
c_t(\\boldsymbol{w}) &= F_{\\text{r}}(\\boldsymbol{w}) + \\frac{F_{\\text{o}}(\\boldsymbol{w})}{T} && \\text{an } \\texttt{AmortisedFees} \\text{ clock,} \\\\
\\sum_{t = 1}^{T} c_t(\\boldsymbol{w}) &= T F_{\\text{r}}(\\boldsymbol{w}) + F_{\\text{o}}(\\boldsymbol{w}) && \\text{on each clock.}
\\end{align}
```

The finite allocation charges the same three terms on the money value of the shares it buys. It holds the share counts and the prices, so ``\\boldsymbol{x} \\odot \\boldsymbol{p}`` is the exact money in each position. [`set_allocation_fees!`](@ref) writes the terms in the allocation's own variables, and the charge enters the budget constraint rather than the cash. On a return series `fl` and `fs` are a fraction of capital, and in the allocation they are a currency amount.

## Per asset fees

The per asset fees use the same definitions, with an elementwise (Hadamard) product in place of each dot product. The terms of the assets that stay and the terms of the assets that left are on two different axes, so they are two vectors and never one sum.

```math
\\begin{align}
\\boldsymbol{F}_{\\text{r}}(\\boldsymbol{w}) &\\coloneqq \\boldsymbol{F}_{\\text{Tn}} + \\boldsymbol{F}_{\\text{p}} \\\\
\\boldsymbol{F}_{\\text{o}}(\\boldsymbol{w}) &\\coloneqq \\boldsymbol{F}_{\\text{f}} \\\\
\\boldsymbol{F}_{\\text{Tn}}(\\boldsymbol{w}) &= \\boldsymbol{Tn} \\odot \\boldsymbol{f}_{\\text{Tn}}\\\\
\\boldsymbol{F}_{\\text{p}}(\\boldsymbol{w}) &= \\left(1\\left\\{\\boldsymbol{w} \\geq 0\\right\\} \\odot \\boldsymbol{w}\\right) \\odot \\boldsymbol{f}_{\\text{p}}^{+} - \\left(1\\left\\{\\boldsymbol{w} \\lt 0\\right\\} \\odot \\boldsymbol{w}\\right) \\odot \\boldsymbol{f}_{\\text{p}}^{-} \\\\
\\boldsymbol{F}_{\\text{f}}(\\boldsymbol{w}) &= 1\\left\\{\\boldsymbol{w} \\geq 0 \\land \\boldsymbol{w} \\neq 0\\right\\} \\odot \\boldsymbol{f}_{\\text{f}}^{+} + 1\\left\\{\\boldsymbol{w} \\lt 0 \\land \\boldsymbol{w} \\neq 0\\right\\} \\odot\\boldsymbol{f}_{\\text{f}}^{-} \\\\
\\boldsymbol{F}_{\\text{lq}} &= \\left\\lvert \\boldsymbol{w}_{\\text{lq}} \\right\\rvert \\odot \\boldsymbol{f}_{\\text{lq}} \\\\
\\boldsymbol{F}_{\\text{flq}} &= 1\\left\\{\\boldsymbol{w}_{\\text{flq}} \\neq 0\\right\\} \\odot \\boldsymbol{f}_{\\text{flq}}
\\end{align}
```

Where:

  - $(math_dict[:w_port])
  - ``F``: Portfolio fee.
  - ``\\boldsymbol{F}``: `N × 1` per asset vector of portfolio fees. ``\\boldsymbol{F}_{\\text{lq}}`` and ``\\boldsymbol{F}_{\\text{flq}}`` have one entry per asset that left the Investable Mask instead.
  - ``\\boldsymbol{f}``: `N × 1` per asset fee vector. A scalar value applies to all assets.
  - ``\\text{r},\\, \\text{o}``: Subscripts for the term per period and the one-off term.
  - ``\\text{lq},\\, \\text{flq}``: Subscripts for the proportional and the fixed liquidation charge, the fields `lq` and `flq`. They price the assets that left the Investable Mask.
  - ``\\boldsymbol{w}_{\\text{lq}},\\, \\boldsymbol{w}_{\\text{flq}}``: The previous weights of the assets that left, the `w` field of `lq` and of `flq`. A forced exit sells each position to zero, so the traded amount is ``\\left\\lvert \\boldsymbol{w}_{\\text{lq}} \\right\\rvert``, and the fee charges both sides.
  - ``c_t``: Fee charged at observation ``t`` of a return series.
  - $(math_dict[:T])
  - ``\\boldsymbol{Tn}``: `N × 1` turnover vector as defined in [`Turnover`](@ref). The `w` field of the turnover object holds the benchmark weight vector, and the new weight vector is the portfolio weight vector.
  - ``+,\\, -``: Superscripts for the long and the short fees. Brokers sometimes charge different fees for long and short positions.
  - ``\\text{Tn},\\, \\text{p},\\, \\text{f}``: Subscripts for the turnover, the proportional and the fixed fees. A [`Turnover`](@ref) holds the turnover fee, and its `val` is the per asset fee rate.
  - ``1\\left\\{\\cdot\\right\\}``: Elementwise (Hadamard) indicator function. It is `1` when the condition is true and `0` otherwise. It selects the long fee where the asset weight is non-negative and the short fee otherwise.
  - ``\\boldsymbol{w} \\neq 0``: Evaluated as `!isapprox(w, 0; kwargs...)`, so `kwargs` decides how near zero counts as zero. Only the fixed terms use this test, ``\\boldsymbol{w}_{\\text{flq}} \\neq 0`` included, because a proportional fee on a zero weight is zero.
  - ``\\odot``: Elementwise (Hadamard) product.

The turnover term is the linear transaction cost of Equations 1 and 2 of [pogue1969](@cite), with one rate on the two sides of the trade. The proportional and the fixed fees key on the sign of the position, not of the trade, so they price a holding.

The definition subtracts the short proportional term. ``\\boldsymbol{w}`` is negative wherever its indicator is one, so the minus sign makes the fee a positive charge when ``\\boldsymbol{f}_{\\text{p}}^{-}`` is non-negative.

## A negative short rate is a credit

`s` can be negative down to `-l`, asset by asset. Per asset, the proportional term ``\\phi(w) = l \\max(w, 0) - s \\min(w, 0)`` has slope ``l`` for ``w > 0`` and ``-s`` for ``w < 0``, so it is convex if and only if ``s \\geq -l``. The constructor refuses a rate below that bound, because a model that charges a non-convex fee is no longer convex.

The two ends of the range model two kinds of fee:

  - `s = l` charges ``l \\lvert w \\rvert``. This is a carry or a borrow cost on the position, whatever its sign.
  - `s = -l` charges the linear ``l w``. This is an expense ratio that the instrument holds and that the returns do not show. It lowers the return of the asset, and a short position earns it.

The default leaves `s` at `nothing`, which charges a short position nothing.

## The per asset fees sum to the portfolio fee

The two families compute the same definition. [`calc_asset_fees`](@ref) splits over the assets what [`calc_fees`](@ref) contracts into a scalar, so the entries of the vector sum to the scalar. The one exception is the sale of an asset that a selection step of a `Pipeline` left out, in `exits`. The fit holds no column for that asset, so the split has no entry for it. [`calc_selection_exit_fees`](@ref) gives the cost of these sales, and the split and that cost sum to the scalar. The sums differ in the order in which they add, so the identity holds to rounding and not to `==`.

## The JuMP model charges the same fee only when the decomposition is pinned

[`set_non_fixed_fees!`](@ref) writes the proportional terms against the model's `lw` and `sw` variables rather than against ``\\boldsymbol{w}``, and it writes no fixed term at all. A fixed fee needs a binary variable, and the MIP builder writes it instead.

Under a [`PartsBoundWeights`](@ref) head those variables only bound the parts of ``\\boldsymbol{w}``, so the model's fee is an upper bound on this definition. The budget pins `sum(lw)` and `sum(sw)` whether or not the portfolio holds a short position, so the model charges both sides in full.

Setting `xbgt = true` on the [`JuMPOptimiser`](@ref) pins the decomposition, and the model's fee then agrees with this definition. The setting adds binary variables, so the same problem then needs a mixed-integer conic solver rather than a conic one.

A negative `s` does not use the parts. With the parts, a slack `sw` earns a credit on an exposure that the model does not hold, and the bound falls below the definition. [`set_proportional_fees!`](@ref) charges the whole proportional fee against ``\\boldsymbol{w}`` instead, through the epigraph of ``\\max(l w, -s w)``, which equals the definition exactly.

A long-only model needs no pinning, because it holds no short side to bound.

## Fee amortisation

`l`, `s`, `tn` and `lq` are rates per period. Each of them charges one time per observation of a return series, and `fa` affects none of them.

`fl`, `fs` and `flq` charge each non-zero position one time for the whole holding period, as a fraction of capital on a return series and as a currency amount in the finite allocation. The `fa` field names the clock they fall on. Both [`calc_fees`](@ref) and [`calc_asset_fees`](@ref) return a pair, `(amortised, one_time)`.

A `nothing` `fa` puts the fixed charges in `one_time`, and [`charge_fees`](@ref) subtracts that from the first observation alone. An [`AmortisedFees`](@ref) divides them by the observation count and adds them to `amortised`, so every observation carries an equal share and `one_time` is zero.

The field holds no count. Every site that charges a fee knows the count it charges over and passes it in, so the count cannot disagree with the series. The JuMP model applies the same rule through `:one_time_fees` and [`charge_one_time_fees`](@ref).

The two clocks charge the same total over a horizon of `T` observations, which is the number [`calc_total_fees`](@ref) reports. They differ in where they place the one-off charge. One charges it whole on the first observation, and the other charges a `1 / T` share of it on each observation. So the charge of each observation differs, and so does the path of the cumulative return.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    Fees(;
        tn::Option{<:Turnover} = nothing,
        l::Option{<:Num_VecNum} = nothing,
        s::Option{<:Num_VecNum} = nothing,
        fl::Option{<:Num_VecNum} = nothing,
        fs::Option{<:Num_VecNum} = nothing,
        lq::Option{<:Turnover} = nothing,
        flq::Option{<:Turnover} = nothing,
        fa::Option{<:AbstractFeeAmortisation} = nothing,
        kwargs::NamedTuple = (; atol = 1e-8),
        imsk::Option{<:BitVector} = nothing,
        exits::Option{<:SelectionExits} = nothing
    ) -> Fees

Keywords correspond to the struct's fields.

## Validation

  - The constructor checks `l`, `fl` and `fs` with [`assert_nonempty_nonneg_finite_val`](@ref).
  - The constructor checks `s` with [`assert_nonempty_finite_val`](@ref), and checks `s >= -l` entry by entry with [`assert_short_fee_convex`](@ref). A `nothing` `l` reads as zero there.
  - The `val` of `tn`, `lq` and `flq` is finite. [`Turnover`](@ref) accepts a `+Inf` rate, which is an uncapped bound, but a fee rate of `+Inf` gives the model an infinite coefficient.

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `tn`: Recursively updated through [`factory`](@ref).
  - `lq`: Recursively updated through [`factory`](@ref).
  - `flq`: Recursively updated through [`factory`](@ref).

## View parameters

`Fees` defines its own [`port_opt_view`](@ref) method rather than deriving one from field tags, because the view reads the mark `imsk`.

  - `tn`: Recursively viewed at the selected indices through [`port_opt_view`](@ref).
  - `l`: Sliced to the selected indices.
  - `s`: Sliced to the selected indices.
  - `fl`: Sliced to the selected indices.
  - `fs`: Sliced to the selected indices.
  - `lq`: Recursively viewed at the selected indices on an unmarked fee, which states it over the same universe as the other terms. Set to `nothing` on a marked fee, whose exits are outside every selection of the axis it holds.
  - `flq`: As `lq`.
  - `imsk`: Set to `nothing`. The view only slices, and [`investable_fees_view`](@ref) writes the mark.
  - `exits`: Set to `nothing`, because its assets are on no axis that the indices read. Only the [`SurvivorIndex`](@ref) of the cut of a `Pipeline` keeps it, on an unmarked fee.

The pretty-printer shows `imsk` and `exits` only when they are set, so a fee that a caller wrote prints no row for them. See [`show_fields`](@ref).

# Examples

```jldoctest
julia> Fees(; tn = Turnover(; w = [0.2, 0.3, 0.5], val = [0.1, 0.0, 0.0]), l = [0.001, 0.002, 0.0],
            s = [0.001, 0.002, 0.0], fl = [5.0, 0.0, 0.0], fs = [0.0, 10.0, 0.0])
Fees
      tn ┼ Turnover
         │       w ┼ Vector{Float64}: [0.2, 0.3, 0.5]
         │     val ┼ Vector{Float64}: [0.1, 0.0, 0.0]
         │   fixed ┴ Bool: false
       l ┼ Vector{Float64}: [0.001, 0.002, 0.0]
       s ┼ Vector{Float64}: [0.001, 0.002, 0.0]
      fl ┼ Vector{Float64}: [5.0, 0.0, 0.0]
      fs ┼ Vector{Float64}: [0.0, 10.0, 0.0]
      lq ┼ nothing
     flq ┼ nothing
      fa ┼ nothing
  kwargs ┴ @NamedTuple{atol::Float64}: (atol = 1.0e-8,)
```

# Related

  - [`add_to_fees!`](@ref)
  - [`set_non_fixed_fees!`](@ref)
  - [`set_long_non_fixed_fees!`](@ref)
  - [`set_short_non_fixed_fees!`](@ref)
  - [`set_proportional_fees!`](@ref)
  - [`set_turnover_fees!`](@ref)
  - [`FeesEstimator`](@ref)
  - [`Option`](@ref)
  - [`Turnover`](@ref)
  - [`Num_VecNum`](@ref)
  - [`AbstractResult`](@ref)
  - [`AbstractFeeAmortisation`](@ref)
  - [`AmortisedFees`](@ref)
  - [`charge_fees`](@ref)
  - [`assert_nonempty_nonneg_finite_val`](@ref)
  - [`assert_nonempty_finite_val`](@ref)
  - [`assert_short_fee_convex`](@ref)
  - [`fees_constraints`](@ref)
  - [`calc_fees`](@ref)
  - [`calc_asset_fees`](@ref)
  - [`calc_net_returns`](@ref)
  - [`set_non_fixed_fees!`](@ref)
  - [`PartsBoundWeights`](@ref)
  - [`JuMPOptimiser`](@ref)
  - [`MeanRisk`](@ref)
  - [`Variance`](@ref)
  - [`factory`](@ref)
  - [`port_opt_view`](@ref)
  - [`investable_fees_view`](@ref)
  - [`lift_fees`](@ref)
  - [`show_fields`](@ref)

# References

  - $(ref_dict[:pogue1969]) Pages 8 and 12, Equations 1 and 2.
"""
@propagatable @concrete struct Fees <: AbstractResult
    """
    $(field_dict[:tnr])
    """
    @fprop tn
    """
    $(field_dict[:l_fees])
    """
    l
    """
    $(field_dict[:s_fees])
    """
    s
    """
    $(field_dict[:fl])
    """
    fl
    """
    $(field_dict[:fs])
    """
    fs
    """
    $(field_dict[:lq_fees])
    """
    @fprop lq
    """
    $(field_dict[:flq_fees])
    """
    @fprop flq
    """
    $(field_dict[:fa_fees])
    """
    fa
    """
    $(field_dict[:kwargs_fee])
    """
    kwargs
    """
    $(field_dict[:imsk_fees])
    """
    imsk
    """
    $(field_dict[:exits_fees])
    """
    exits
    function Fees(tn::Option{<:Turnover}, l::Option{<:Num_VecNum}, s::Option{<:Num_VecNum},
                  fl::Option{<:Num_VecNum}, fs::Option{<:Num_VecNum},
                  lq::Option{<:Turnover} = nothing, flq::Option{<:Turnover} = nothing,
                  fa::Option{<:AbstractFeeAmortisation} = nothing,
                  kwargs::NamedTuple = (; atol = 1e-8), imsk::Option{<:BitVector} = nothing,
                  exits::Option{<:SelectionExits} = nothing)::Fees
        assert_nonempty_nonneg_finite_val(l, :l)
        assert_nonempty_finite_val(s, :s)
        assert_short_fee_convex(l, s)
        assert_nonempty_nonneg_finite_val(fl, :fl)
        assert_nonempty_nonneg_finite_val(fs, :fs)
        # A `Turnover` lets a `+Inf` rate through, because as a bound it is the uncapped cap.
        # As a fee it prices a trade at infinity, and the model cannot hold that coefficient.
        isnothing(tn) || assert_finite(tn.val, "tn.val")
        isnothing(lq) || assert_finite(lq.val, "lq.val")
        isnothing(flq) || assert_finite(flq.val, "flq.val")
        return new{typeof(tn), typeof(l), typeof(s), typeof(fl), typeof(fs), typeof(lq),
                   typeof(flq), typeof(fa), typeof(kwargs), typeof(imsk), typeof(exits)}(tn,
                                                                                         l,
                                                                                         s,
                                                                                         fl,
                                                                                         fs,
                                                                                         lq,
                                                                                         flq,
                                                                                         fa,
                                                                                         kwargs,
                                                                                         imsk,
                                                                                         exits)
    end
end
function Fees(; tn::Option{<:Turnover} = nothing, l::Option{<:Num_VecNum} = nothing,
              s::Option{<:Num_VecNum} = nothing, fl::Option{<:Num_VecNum} = nothing,
              fs::Option{<:Num_VecNum} = nothing, lq::Option{<:Turnover} = nothing,
              flq::Option{<:Turnover} = nothing,
              fa::Option{<:AbstractFeeAmortisation} = nothing,
              kwargs::NamedTuple = (; atol = 1e-8), imsk::Option{<:BitVector} = nothing,
              exits::Option{<:SelectionExits} = nothing)::Fees
    return Fees(tn, l, s, fl, fs, lq, flq, fa, kwargs, imsk, exits)
end
"""
    assert_short_fee_convex(l::Option{<:Num_VecNum}, s::Nothing)
    assert_short_fee_convex(l::Nothing, s::Num_VecNum)
    assert_short_fee_convex(l::Num_VecNum, s::Num_VecNum)

Check that the short proportional rate `s` of a [`Fees`](@ref) keeps the proportional fee convex.

Per asset, the proportional fee is ``\\phi(w) = l \\max(w, 0) - s \\min(w, 0)``. Its slope is ``l`` for ``w > 0`` and ``-s`` for ``w < 0``, so ``\\phi`` is convex if and only if ``s \\geq -l``. Convexity keeps every JuMP model that charges the fee convex. A negative `s` is a credit on a short position. At ``s = -l`` the fee is the linear ``l w`` on either sign. This models an expense ratio that the instrument holds, and a short position earns it.

# Algorithm

 1. On a `nothing` `s`, check nothing.
 2. On a `nothing` `l`, read `l` as zero, so `s` must be non-negative.
 3. Otherwise check `s .>= -l` entry by entry. A scalar applies to every asset.

# Arguments

  - `l`: The long proportional rate, or `nothing`.
  - `s`: The short proportional rate, or `nothing`.

# Validation

  - `all(s .>= -l)`, which raises a `DomainError` that names the convexity bound.

# Returns

  - `nothing`.

# Related

  - [`Fees`](@ref)
  - [`set_proportional_fees!`](@ref)
"""
function assert_short_fee_convex(::Option{<:Num_VecNum}, ::Nothing)::Nothing
    return nothing
end
function assert_short_fee_convex(::Nothing, s::Num_VecNum)::Nothing
    return assert_short_fee_convex(zero(eltype(s)), s)
end
function assert_short_fee_convex(l::Num_VecNum, s::Num_VecNum)::Nothing
    @argcheck(all(Broadcast.instantiate(Broadcast.broadcasted((si, li) -> si >= -li, s, l))),
              DomainError(s,
                          "the short fee `s` must be at least `-l` on every asset, because the proportional fee `l max(w, 0) - s min(w, 0)` is convex if and only if `s >= -l`. `s = -l` charges the linear fee `l w`, which credits a short position"))
    return nothing
end
"""
    show_fields(fees::Fees)

Return the fields the pretty-printer renders for a [`Fees`](@ref). These are the nine fields before `imsk`, and each of `imsk` and `exits` that is set.

[`investable_fees_view`](@ref) writes `imsk`. A fee that a caller states over the whole universe therefore holds `nothing` there and prints no `imsk` row. A fee that `investable_fees_view` reduced shows the mask it reduced the fee on, so a reader can tell the two states apart at the REPL. A [`Pipeline`](@ref) writes `exits`, so a fee that prints the row charges the sale of assets that a selection left out.

# Algorithm

 1. Take the names of the nine fields before `imsk`.
 2. Add `:imsk` when `fees.imsk` is set.
 3. Add `:exits` when `fees.exits` is set.

# Arguments

  - `fees`: The fee to render.

# Returns

  - `NTuple{N, Symbol}`: The field names to print, in declaration order.

# Related

  - [`Fees`](@ref)
  - [`investable_fees_view`](@ref)
  - [`show_fields`](@ref)
  - [`set_show_nothing_fields!`](@ref)
"""
function show_fields(fees::Fees)
    names = (:tn, :l, :s, :fl, :fs, :lq, :flq, :fa, :kwargs)
    names = isnothing(fees.imsk) ? names : (names..., :imsk)
    return isnothing(fees.exits) ? names : (names..., :exits)
end
"""
    override_fee_amortisation(fees::Option{<:Fees}, fa::Nothing)
    override_fee_amortisation(fees::Nothing, fa::AbstractFeeAmortisation)
    override_fee_amortisation(fees::Fees, fa::AbstractFeeAmortisation)

Return the fee a report charges, from the fee a fit saw and the clock the report states.

The `fa` field of a [`Fees`](@ref) names the clock the fixed charges `fl`, `fs` and `flq` fall on. A cross-validation scheme has a field of the same name, and the two clocks need not agree. The optimiser prices a fixed fee the way the objective requires, and the report charges it the way the fund paid it. This verb resolves the pair, and it affects only the fold's realised series.

A `nothing` `fa` on the scheme inherits the fee's clock, so the verb returns the fee unchanged and builds no object. A stated `fa` rebuilds the fee with that clock and leaves every other field of it alone. The rate fields `l`, `s`, `tn` and `lq` charge on every observation whatever the clock is, so the override changes none of their numbers.

# Algorithm

 1. On a `nothing` `fa`, return `fees` unchanged, whether it is a [`Fees`](@ref) or `nothing`.
 2. On a stated `fa` and a `nothing` `fees`, return `nothing`. There is no fee to charge, so there is no clock to state.
 3. On a stated `fa` and a [`Fees`](@ref), rebuild the fee with that `fa` with [`rebuild_struct`](@ref). The five fee fields, the two liquidation charges `lq` and `flq`, `kwargs` and the mark `imsk` stay the same.

# Arguments

  - `fees`: The fee the fit saw, or `nothing`.
  - `fa`: The clock the scheme states, or `nothing` to inherit the fee's own.

# Returns

  - `Option{<:Fees}`: The fee the report charges.

# Related

  - [`Fees`](@ref)
  - [`AbstractFeeAmortisation`](@ref)
  - [`AmortisedFees`](@ref)
  - [`FirstObservationFees`](@ref)
  - [`fold_evaluation`](@ref)
  - [`charge_fees`](@ref)
"""
function override_fee_amortisation(fees::Option{<:Fees}, ::Nothing)
    return fees
end
function override_fee_amortisation(::Nothing, ::AbstractFeeAmortisation)
    return nothing
end
function override_fee_amortisation(fees::Fees, fa::AbstractFeeAmortisation)
    return rebuild_struct(fees, (; fa = fa))
end
"""
    const FeesE_Fees = Union{Fees, FeesEstimator}

Union type for fee constraint objects and estimators.

There is no vector counterpart, and [`fees_constraints`](@ref) has no vector method. [`Fees`](@ref) already combines every fee component in one object, so an optimiser holds exactly one. See [`RkbE_Rkb`](@ref) for why some constraint families are singular and others are not.

# Related

  - [`Fees`](@ref)
  - [`FeesEstimator`](@ref)
"""
const FeesE_Fees = Union{Fees, FeesEstimator}
"""
    needs_previous_weights(fe::FeesE_Fees) -> Bool

Check whether a fee constraint or estimator needs the previous portfolio weights, through its three turnover fields `fe.tn`, `fe.lq` and `fe.flq`.

Only these three fields use a previous weight vector. `tn` charges the trade from the previous weights, and `lq` and `flq` charge the forced sale of the previous positions of the assets that left. The proportional and fixed terms key on the sign of the position that `w` already carries, so a [`Fees`](@ref) whose three turnover fields are `nothing` needs none.

# Algorithm

 1. Forward `fe.tn`, `fe.lq` and `fe.flq` to [`needs_previous_weights`](@ref), which returns `!tn.fixed` on a turnover object and `false` on `nothing`.
 2. Return `true` when one of the three answers is `true`.

# Arguments

  - `fe`: Fee constraint or estimator.

# Returns

  - `Bool`: `true` if the fee needs the previous weights, `false` otherwise.

# Related

  - [`FeesEstimator`](@ref)
  - [`Fees`](@ref)
"""
function needs_previous_weights(fe::FeesE_Fees)::Bool
    return needs_previous_weights(fe.tn) ||
           needs_previous_weights(fe.lq) ||
           needs_previous_weights(fe.flq)
end
"""
    strip_liquidation_charges(fees, imsk::Nothing; exits = nothing)

Drop the two liquidation charges, `lq` and `flq`, when no asset left the universe.

A caller states `lq` and `flq` over the full universe, because the caller cannot know in advance which asset will delist. [`investable_fees_view`](@ref) narrows them to the complement of the Investable Mask. But a window in which every asset is investable derives no mask, and no complement. Without this verb, `lq` and `flq` keep their full width, and the fee charges them in full for assets that never left.

This verb drops `lq` and `flq` in that case. It returns unchanged a fee that holds neither liquidation charge, so it allocates nothing for a caller who states no liquidation. A derived mask means that `investable_fees_view` has put `lq` and `flq` on the right axis, so the verb takes no mask but `nothing`.

The verb does not check the mark `fees.imsk`. Under a `nothing` mask it drops `lq` and `flq` of any fee it receives. A hierarchical fit uses this when it prices the risk of a cluster from a fee that [`investable_fees_view`](@ref) has already reduced. Only the result charges the exit, so no sub-problem can charge it.

`investable_fees_view` is the verb that tells a fee that the caller states over the full universe from the reduced fee of a result. It checks `fees.imsk` and calls this verb for an unmarked fee only. This verb keeps the mark, so a reduced fee stays reduced with `lq` and `flq` gone.

# Algorithm

 1. On a `nothing` `fees`, return `nothing`.
 2. On a fee with `lq` and `flq` already `nothing` and with the `exits` of the keyword, return `fees` unchanged, so the common case allocates nothing.
 3. Otherwise rebuild the fee with `lq` and `flq` set to `nothing` and with the `exits` of the keyword, and keep every other field.

# Arguments

  - `fees`: The fee to strip, or `nothing`.
  - `imsk`: `nothing`, the Investable Mask of a window in which every asset is investable.
  - `exits`: The [`SelectionExits`](@ref) that the fee keeps. The default drops them, because no sub-problem charges an exit. `investable_fees_view` keeps those of the fee.

# Returns

  - `fees::Option{<:Fees}`: The fee, with no liquidation charge when none can apply.

# Related

  - [`Fees`](@ref)
  - [`port_opt_view`](@ref)
  - [`investable_mask`](@ref)
  - [`fees_constraints`](@ref)
"""
function strip_liquidation_charges(::Nothing, ::Nothing)
    return nothing
end
function strip_liquidation_charges(fees::Fees, ::Nothing;
                                   exits::Option{<:SelectionExits} = nothing)
    return if isnothing(fees.lq) && isnothing(fees.flq) && fees.exits === exits
        fees
    else
        Fees(; tn = fees.tn, l = fees.l, s = fees.s, fl = fees.fl, fs = fees.fs,
             lq = nothing, flq = nothing, fa = fees.fa, kwargs = fees.kwargs,
             imsk = fees.imsk, exits = exits)
    end
end
"""
    investable_fees_view(fees::Nothing, imsk, X)
    investable_fees_view(fees::Fees, imsk::Nothing, X)
    investable_fees_view(fees::Fees, imsk::BitVector, X::MatNum)
    investable_fees_view(fees::Fees, imsk::BitVector, n::Integer)

Place a fee resolved over the caller's universe onto the axes an Investable Mask defines, and mark it with that mask.

[`fees_constraints`](@ref) resolves a fee against the `sets` the caller stated before the fee reaches this verb, and this verb then reduces the resolved fee. That order lets a name-keyed fee name an asset the data later delists. After the reduction, `sets` holds only the investable names, so a departed name is missing and `strict` refuses it. A liquidation charge keyed by name cannot resolve at all, because its `w` is already on the complement while `sets` is on the mask. The resolution before the view avoids both problems.

This is the only verb that splits a [`Fees`](@ref) across two axes. `tn`, `l`, `s`, `fl` and `fs` price the positions that the portfolio holds, so they go on the investable axis. `lq` and `flq` price the positions that it must sell, so they go on the complement. [`port_opt_view`](@ref) cannot make this split. It gets an index, and an index does not tell an asset that left from an asset of another cluster or subset.

The verb has one arm for each kind of mask. A `BitVector` means that assets left, and the verb splits the fee at the mask. The width of the unreduced universe is the check of the mask: a fit site gives it through `X`, and a consumer that holds no full-width matrix states it as `n`. A `nothing` mask means every asset is investable, so there is no complement to slice to. [`strip_liquidation_charges`](@ref) drops `lq` and `flq` instead, which keeps that path allocation-free.

This is the only verb that writes `fees.imsk`. It checks the mark before it acts, so it is idempotent. A caller states the two liquidation charges over the full universe, and a result holds them on the complement of its mask. Their widths cannot tell the two apart, and this one verb serves both.

`expected_risk(r, w, pr, fees)` on an all-investable prior meets the caller's fee under a `nothing` mask. It must drop `lq` and `flq`, or it charges every position as a forced exit on every period. `expected_risk(r, res)` on a reduced result meets the result's fee under the same `nothing` mask, because the reduced prior holds no `NaN`. It must charge the exit that `lq` and `flq` hold.

The mark tells the two cases apart. An unmarked fee is a caller's statement and takes the arm the mask names. This verb already reduced a fee marked with this mask, so the verb returns it as it is. The verb refuses a fee marked with another mask, because its `lq` and `flq` hold no rate for an asset that the other reduction kept.

# Algorithm

 1. On a `nothing` fee, return `nothing`.
 2. On a marked fee, return it untouched when the mark is `imsk`, or when the mark is a `BitVector` and `imsk` is `nothing`. Raise an `ArgumentError` that names both masks when the mark is a `BitVector` other than `imsk`.
 3. On an unmarked fee and a `nothing` mask, pass the fee to [`strip_liquidation_charges`](@ref). That verb drops `lq` and `flq`, and it returns unchanged a fee that holds neither liquidation charge. Keep `exits`, whose assets left before this fit.
 4. On an unmarked fee and a `BitVector` mask, check the widths. Keep `exits`. Slice `tn`, `l`, `s`, `fl` and `fs` to the mask, and `lq` and `flq` to its complement. Set `lq` and `flq` to `nothing` when the complement is empty. Mark the result with `imsk`.

# Arguments

  - `fees`: The fee resolved over the caller's full universe, a fee this verb already reduced, or `nothing`.
  - `imsk`: The Investable Mask, or `nothing` when every asset is investable.
  - `X`: The unreduced returns matrix. The verb uses only its width, to check the mask.
  - `n`: The width of the unreduced universe, for a caller that holds no matrix of it.

# Validation

  - On an unmarked fee, `length(imsk)` and the length of each vector of the fee are the width of the unreduced universe, else a `DimensionMismatch` that names the two lengths.
  - The verb refuses a fee marked with a `BitVector` other than `imsk`, with an `ArgumentError` that names the two masks. An earlier call of this verb sliced its `lq` and `flq` to the complement of its own mask, so they hold no rate for an asset that left under the caller's mask. A charge of zero for that asset overstates the net return. Lift the fee with [`lift_fees`](@ref) and reduce the caller's statement instead.

# Returns

  - `Option{<:Fees}`: The fee on the axes the mask leaves, marked with the mask.

# Related

  - [`Fees`](@ref)
  - [`port_opt_view`](@ref)
  - [`assert_fees_width`](@ref)
  - [`strip_liquidation_charges`](@ref)
  - [`lift_fees`](@ref)
  - [`investable_mask`](@ref)
  - [`investable_reduction`](@ref)
  - [`result_investable_view`](@ref)
  - [`fees_constraints`](@ref)
"""
function investable_fees_view(::Nothing, ::Any, ::Any)
    return nothing
end
function investable_fees_view(fees::Fees, ::Nothing, ::Any)
    # A marked fee has been through this verb: its `lq` and `flq` are on the complement of
    # its own mask and hold the exit charge, so they stay. An unmarked fee is a caller's
    # statement on the full universe, and a `nothing` mask means nothing left it.
    # The assets of `exits` did leave, and no mask of this fit names them, so they stay too.
    return if isnothing(fees.imsk)
        strip_liquidation_charges(fees, nothing; exits = fees.exits)
    else
        fees
    end
end
function investable_fees_view(fees::Fees, imsk::BitVector, X::MatNum)
    return investable_fees_view(fees, imsk, size(X, 2))
end
function investable_fees_view(fees::Fees, imsk::BitVector, n::Integer)
    return investable_fees_view(fees, fees.imsk, imsk, n)
end
# The mark of the fee, `fees.imsk`, picks the arm: an unmarked fee is reduced, and a marked
# one is checked.
function investable_fees_view(fees::Fees, ::Nothing, imsk::BitVector, n::Integer)
    @argcheck(length(imsk) == n,
              DimensionMismatch("the Investable Mask ($(length(imsk))) must match the unreduced universe ($n)"))
    assert_fees_width(fees, n)
    i = findall(imsk)
    j = findall(!, imsk)
    # An empty complement means that no asset left, so there is nothing to liquidate. A
    # `Turnover` refuses an empty `w`, so `nothing` is also the answer that the type needs.
    ex = !isempty(j)
    return Fees(; tn = port_opt_view(fees.tn, i), l = port_opt_view(fees.l, i),
                s = port_opt_view(fees.s, i), fl = port_opt_view(fees.fl, i),
                fs = port_opt_view(fees.fs, i),
                lq = ex ? port_opt_view(fees.lq, j) : nothing,
                flq = ex ? port_opt_view(fees.flq, j) : nothing, fa = fees.fa,
                kwargs = fees.kwargs, imsk = imsk, exits = fees.exits)
end
function investable_fees_view(fees::Fees, mark::BitVector, imsk::BitVector, ::Integer)
    @argcheck(mark == imsk,
              ArgumentError("a fee reduced on one Investable Mask cannot be reduced on another. Its two liquidation charges, `lq` and `flq`, were sliced to the complement of its own mask, so they hold no rate for an asset the caller's mask says left, and charging nothing for it would overstate the net return. Lift the fee with `lift_fees` and reduce the caller's own statement, or pass the fee the caller stated over the full universe.\nGot\nfindall(.!fees.imsk) => $(findall(.!fees.imsk))\nfindall(.!imsk) => $(findall(.!imsk))"))
    return fees
end
"""
    assert_fees_width(fees::Fees, n::Integer) -> nothing

Check that a fee states each of its terms over a universe of `n` assets.

An unmarked fee is a statement over one universe, its exits included, because a caller cannot know which asset will leave. A term of another length is on another axis, and an index of the universe then selects the entry of the wrong asset. A scalar term applies to every asset, so it has no length to check.

# Algorithm

 1. For `l`, `s`, `fl` and `fs`, check the length of a vector.
 2. For `tn`, `lq` and `flq`, check the length of `w`, and the length of a vector `val`.

# Arguments

  - `fees`: The unmarked fee.
  - `n`: The number of assets of the universe.

# Validation

  - Each vector of `fees` has `n` entries, else a `DimensionMismatch` that names the term and the two lengths.

# Returns

  - `nothing`.

# Related

  - [`Fees`](@ref)
  - [`investable_fees_view`](@ref)
  - [`FiniteAllocationInput`](@ref)
"""
function assert_fees_width(fees::Fees, n::Integer)::Nothing
    for name in (:l, :s, :fl, :fs)
        assert_fee_term_width(getfield(fees, name), name, n)
    end
    for name in (:tn, :lq, :flq)
        tn = getfield(fees, name)
        if !isnothing(tn)
            assert_fee_term_width(tn.w, name, n)
            assert_fee_term_width(tn.val, name, n)
        end
    end
    return nothing
end
"""
    assert_fee_term_width(x::Option{<:Number}, name::Symbol, n::Integer) -> nothing
    assert_fee_term_width(x::VecNum, name::Symbol, n::Integer) -> nothing

Check that one term of a fee has an entry for each of `n` assets.

# Algorithm

 1. On `nothing` or a scalar `x`, return. The term has no axis.
 2. On a vector `x`, check its length.

# Arguments

  - `x`: The term, or one of the two parts of a [`Turnover`](@ref).
  - `name`: The name of the term in the fee, for the message.
  - `n`: The number of assets of the universe.

# Validation

  - A vector `x` has `n` entries, else a `DimensionMismatch`.

# Returns

  - `nothing`.

# Related

  - [`assert_fees_width`](@ref)
"""
function assert_fee_term_width(::Option{<:Number}, ::Symbol, ::Integer)::Nothing
    return nothing
end
function assert_fee_term_width(x::VecNum, name::Symbol, n::Integer)::Nothing
    @argcheck(length(x) == n,
              DimensionMismatch("the fee term `$name` holds $(length(x)) entries, and the universe holds $n assets. An unmarked fee states each term over the whole universe, the exits `lq` and `flq` included. State the mask of a fee that you reduced by hand in its `imsk`."))
    return nothing
end
"""
    port_opt_view(fees::Fees, i, args...)

Sub-select a fee to the assets `i`.

An unmarked fee states each term over one universe, so one index slices every term, `lq` and `flq` included. The exit charge of an asset is in the view of that asset alone. So the views of a partition of the universe hold each exit one time, and an inner fit that reduces its view finds the rate of the asset that left. No index of a view says that an asset left. [`investable_fees_view`](@ref) says it, with a mask.

A marked fee holds its exits on the complement of its own mask, which is outside every selection of the axis that `i` indexes. A fit charges an exit at its outer level only, so the view drops `lq` and `flq`.

The field `exits` holds assets that a [`Pipeline`](@ref) left out, so `i` cannot name them, and no part of the book owns their sale. A view that keeps the field charges the sale one time for each part of a partition. The view thus drops it. The one exception is the [`SurvivorIndex`](@ref) of the cut itself. The `Pipeline` writes the field just before that view, and the view is the whole book that remains.

# Algorithm

 1. Slice `tn`, `l`, `s`, `fl` and `fs` at `i`.
 2. On an unmarked fee, slice `lq` and `flq` at `i` too. On a marked fee, set the two to `nothing`.
 3. Keep `exits` on an unmarked fee when `i` is a [`SurvivorIndex`](@ref). Set it to `nothing` otherwise.
 4. Rebuild the fee with no mark. Keep `fa` and `kwargs`.

# Arguments

  - `fees`: The fee to view.
  - `i`: Indices of the assets that the view keeps, on the axis that the holding terms are on.
  - `args...`: Ignored.

# Returns

  - `fees::Fees`: The fee of the assets `i`, unmarked.

# Related

  - [`Fees`](@ref)
  - [`Turnover`](@ref)
  - [`port_opt_view`](@ref)
  - [`investable_fees_view`](@ref)
  - [`SurvivorIndex`](@ref)
"""
function port_opt_view(fees::Fees, i, args...)::Fees
    lq, flq = isnothing(fees.imsk) ? (fees.lq, fees.flq) : (nothing, nothing)
    exits = isnothing(fees.imsk) && isa(i, SurvivorIndex) ? fees.exits : nothing
    return Fees(; tn = port_opt_view(fees.tn, i), l = port_opt_view(fees.l, i),
                s = port_opt_view(fees.s, i), fl = port_opt_view(fees.fl, i),
                fs = port_opt_view(fees.fs, i), lq = port_opt_view(lq, i),
                flq = port_opt_view(flq, i), fa = fees.fa, kwargs = fees.kwargs,
                imsk = nothing, exits = exits)
end
"""
    lift_fees(fees::Nothing)
    lift_fees(fees::Fees)

Put a fee that [`investable_fees_view`](@ref) reduced back onto the full universe, on both of its axes.

This verb is the inverse of [`investable_fees_view`](@ref). An optimisation reduced to its Investable Mask expands the solved weights back to the caller's universe. Its result then pairs a full-length `w` with a fee on two reduced axes, with `tn`, `l`, `s`, `fl` and `fs` on the investable assets and `lq` and `flq` on the complement. A consumer that indexes the fee by the full-length weights meets a four-element field and a five-element selector, and fails on the index.

This verb moves the fee onto the axis of the weights. It lifts at the mask the fee holds in `imsk`, which `investable_fees_view` wrote when it reduced the fee, so the fee alone records the axes it is on.

Every per-asset field comes back with length `length(imsk)`, with a zero wherever the field states nothing. The five holding fields hold a zero at each asset that left, and `lq` and `flq` hold a zero at each asset that stayed. A zero rate charges nothing and a zero reference weight trades nothing, so the lift changes no charge of the reduced fee. A scalar rate applies to every asset whatever the axis is, so the verb returns it untouched. The lifted fee is unmarked, because it is on the full universe again.

# Algorithm

 1. On a `nothing` `fees`, or an unmarked one, return `fees` unchanged. An unmarked fee is a caller's statement on the full universe, or the fee of an optimisation that reduced on nothing, and either is on the full universe already.
 2. Lift `tn` at `fees.imsk` with [`lift_turnover`](@ref), and `l`, `s`, `fl` and `fs` with [`lift_fee_rate`](@ref).
 3. Lift `lq` and `flq` at `.!fees.imsk`, the complement that `lq` and `flq` are on, with the same verb as step 2.
 4. Rebuild through the keyword constructor. Keep `fa`, `kwargs` and `exits`, and set `imsk` to `nothing`.

# Arguments

  - `fees`: The fee to lift, or `nothing`.

# Returns

  - `fees::Option{<:Fees}`: The fee on the full universe, unmarked.

# Examples

```jldoctest
julia> fees = Fees(; l = [0.001, 0.002], lq = Turnover(; w = [0.25], val = [0.01]),
                   imsk = BitVector([true, false, true]));

julia> PortfolioOptimisers.lift_fees(fees).l
3-element Vector{Float64}:
 0.001
 0.0
 0.002

julia> PortfolioOptimisers.lift_fees(fees).lq.w
3-element Vector{Float64}:
 0.0
 0.25
 0.0

julia> PortfolioOptimisers.lift_fees(fees).imsk

```

# Related

  - [`Fees`](@ref)
  - [`lift_fee_rate`](@ref)
  - [`lift_turnover`](@ref)
  - [`investable_fees_view`](@ref)
  - [`port_opt_view`](@ref)
  - [`result_investable_mask`](@ref)
  - [`FiniteAllocationInput`](@ref)
"""
function lift_fees(::Nothing)
    return nothing
end
function lift_fees(fees::Fees)
    return lift_fees(fees, fees.imsk)
end
function lift_fees(fees::Fees, ::Nothing)
    return fees
end
function lift_fees(fees::Fees, imsk::BitVector)::Fees
    # The complement is where `lq` and `flq` live, so it is the mask they lift at.
    cmsk = .!imsk
    return Fees(; tn = lift_turnover(fees.tn, imsk), l = lift_fee_rate(fees.l, imsk),
                s = lift_fee_rate(fees.s, imsk), fl = lift_fee_rate(fees.fl, imsk),
                fs = lift_fee_rate(fees.fs, imsk), lq = lift_turnover(fees.lq, cmsk),
                flq = lift_turnover(fees.flq, cmsk), fa = fees.fa, kwargs = fees.kwargs,
                imsk = nothing, exits = fees.exits)
end
"""
    lift_fee_rate(x::Number, ::BitVector)
    lift_fee_rate(x::Option{<:VecNum}, imsk::BitVector)

Put one per-asset fee rate back onto the full universe, zero where the mask is `false`.

This is the per-field step of [`lift_fees`](@ref). A `nothing` field states no fee and a scalar field states one rate for every asset, so neither is on an axis and the verb returns both untouched. A vector field holds one entry per asset of the reduced axis, so the verb expands it with [`expand_investable_weights`](@ref).

# Algorithm

 1. On a `Number` `x`, return `x`.
 2. On a `VecNum` or a `nothing` `x`, return [`expand_investable_weights`](@ref) of `x` at `imsk`. Entry ``k`` of `x` goes to the position of the ``k``-th `true` of `imsk`, and every `false` position holds a zero. That function returns `nothing` for `nothing`.

# Arguments

  - `x`: The rate to lift: `nothing`, a scalar, or one entry per asset of the reduced axis.
  - `imsk`: The mask that [`investable_fees_view`](@ref) reduced the rate on.

# Returns

  - `x`: The rate on the full universe.

# Related

  - [`lift_fees`](@ref)
  - [`lift_turnover`](@ref)
  - [`expand_investable_weights`](@ref)
"""
function lift_fee_rate(x::Number, ::BitVector)
    return x
end
function lift_fee_rate(x::Option{<:VecNum}, imsk::BitVector)
    return expand_investable_weights(imsk, x)
end
"""
    lift_turnover(tn::Nothing, ::BitVector)
    lift_turnover(tn::Turnover, imsk::BitVector)

Put a [`Turnover`](@ref) back onto the full universe, zero where the mask is `false`.

This is the nested step of [`lift_fees`](@ref). A [`Turnover`](@ref) holds a reference weight per asset and a rate that is either a scalar or one entry per asset, so `w` always expands and `val` expands through [`lift_fee_rate`](@ref). A zero reference weight trades nothing, so the fee charges nothing for an asset that the mask leaves out.

# Algorithm

 1. On a `nothing` `tn`, return `nothing`.
 2. Expand `tn.w` at `imsk` with [`expand_investable_weights`](@ref), and `tn.val` with [`lift_fee_rate`](@ref).
 3. Rebuild the [`Turnover`](@ref) from the two expanded fields, with `tn.fixed` unchanged.

# Arguments

  - `tn`: The turnover to lift, or `nothing`.
  - `imsk`: The mask that [`investable_fees_view`](@ref) reduced the turnover on.

# Returns

  - `tn`: The turnover on the full universe, or `nothing`.

# Related

  - [`lift_fees`](@ref)
  - [`lift_fee_rate`](@ref)
  - [`Turnover`](@ref)
"""
function lift_turnover(::Nothing, ::BitVector)
    return nothing
end
function lift_turnover(tn::Turnover, imsk::BitVector)::Turnover
    return Turnover(; w = expand_investable_weights(imsk, tn.w),
                    val = lift_fee_rate(tn.val, imsk), fixed = tn.fixed)
end
"""
    fees_constraints(fees::FeesEstimator, sets::UniverseSets; datatype::DataType = Float64,
                     strict::Bool = false)

Resolve the name-keyed fee fields of a [`FeesEstimator`](@ref) against a universe into a [`Fees`](@ref) of plain per-asset vectors.

Seven fields carry a specification keyed by name: the three turnover fields `tn`, `lq` and `flq`, and the four proportional and fixed fields. Each of the four fills its gaps from its own default. `l` draws on `dl`, `s` on `ds`, `fl` on `dfl` and `fs` on `dfs`. A default never fills a neighbour's field. The three turnover fields resolve through [`turnover_constraints`](@ref), so a [`FeesEstimator`](@ref) that holds a [`TurnoverEstimator`](@ref) returns a [`Fees`](@ref) that holds a [`Turnover`](@ref). `fees.fa` holds no universe-keyed specification, so the result holds it unchanged.

# Algorithm

 1. Resolve `fees.tn` against the universe of `sets` with [`turnover_constraints`](@ref). The result is a [`Turnover`](@ref) whose `val` is one turnover fee rate per asset. A `nothing` `tn` stays `nothing`.
 2. Resolve `fees.l` with [`estimator_to_val`](@ref) into `l`, one long proportional rate per asset in the order of the universe. Every asset the keys miss takes `fees.dl`, or `zero(datatype)` when `fees.dl` is `nothing`. A `nothing` `fees.l` stays `nothing`.
 3. Resolve `fees.s` the same way against `fees.ds` into `s`.
 4. Resolve `fees.fl` the same way against `fees.dfl` into `fl`.
 5. Resolve `fees.fs` the same way against `fees.dfs` into `fs`.
 6. Resolve `fees.lq` and `fees.flq` the same way as step 1, over the full universe of `sets`. [`investable_fees_view`](@ref) moves them to the complement of the Investable Mask later.
 7. Build a [`Fees`](@ref) from the seven resolved fields, `fees.fa` unchanged, and `fees.kwargs` unchanged. `fees.kwargs` sets how near zero a weight must be for the fixed terms to treat it as zero.

# Arguments

  - `fees`: The [`FeesEstimator`](@ref) that states the turnover, proportional and fixed fee values.
  - `sets`: The [`UniverseSets`](@ref) that holds the asset names or indices.
  - `datatype`: Output data type for fee values.
  - `strict`: If `true`, a mismatch between assets and fee values throws an error. If `false`, it warns.

# Validation

  - A key that names neither an asset nor a group of `sets` raises an `ArgumentError` when `strict` is `true`, and warns otherwise. Steps 1 to 6 each check their own field, so one bad key in `l` raises whatever `s`, `fl` and `fs` hold.

# Returns

  - `fe::Fees`: The turnover, proportional and fixed fee values, aligned with `sets`.

# Examples

```jldoctest
julia> sets = UniverseSets(; dict = Dict("nx" => ["A", "B", "C"]));

julia> fees = FeesEstimator(;
                            tn = TurnoverEstimator(; w = [0.2, 0.3, 0.5], val = Dict("A" => 0.1),
                                                   dval = 0.0),
                            l = Dict("A" => 0.001, "B" => 0.002), s = ["A" => 0.001, "B" => 0.002],
                            fl = Dict("A" => 5.0), fs = ["B" => 10.0]);

julia> fees_constraints(fees, sets)
Fees
      tn ┼ Turnover
         │       w ┼ Vector{Float64}: [0.2, 0.3, 0.5]
         │     val ┼ Vector{Float64}: [0.1, 0.0, 0.0]
         │   fixed ┴ Bool: false
       l ┼ Vector{Float64}: [0.001, 0.002, 0.0]
       s ┼ Vector{Float64}: [0.001, 0.002, 0.0]
      fl ┼ Vector{Float64}: [5.0, 0.0, 0.0]
      fs ┼ Vector{Float64}: [0.0, 10.0, 0.0]
      lq ┼ nothing
     flq ┼ nothing
      fa ┼ nothing
  kwargs ┴ @NamedTuple{atol::Float64}: (atol = 1.0e-8,)

julia> fees = FeesEstimator(;
                            tn = TurnoverEstimator(; w = [0.2, 0.3, 0.5], val = Dict("A" => 0.1),
                                                   dval = 0.0, fixed = true),
                            l = Dict("A" => 0.001, "B" => 0.002), s = ["A" => 0.001, "B" => 0.002],
                            fl = Dict("A" => 5.0), fs = ["B" => 10.0]);

julia> fees_constraints(fees, sets)
Fees
      tn ┼ Turnover
         │       w ┼ Vector{Float64}: [0.2, 0.3, 0.5]
         │     val ┼ Vector{Float64}: [0.1, 0.0, 0.0]
         │   fixed ┴ Bool: true
       l ┼ Vector{Float64}: [0.001, 0.002, 0.0]
       s ┼ Vector{Float64}: [0.001, 0.002, 0.0]
      fl ┼ Vector{Float64}: [5.0, 0.0, 0.0]
      fs ┼ Vector{Float64}: [0.0, 10.0, 0.0]
      lq ┼ nothing
     flq ┼ nothing
      fa ┼ nothing
  kwargs ┴ @NamedTuple{atol::Float64}: (atol = 1.0e-8,)
```

# Related

  - [`FeesEstimator`](@ref)
  - [`Fees`](@ref)
  - [`turnover_constraints`](@ref)
  - [`TurnoverEstimator`](@ref)
  - [`Turnover`](@ref)
  - [`estimator_to_val`](@ref)
  - [`UniverseSets`](@ref)
"""
function fees_constraints(fees::FeesEstimator, sets::UniverseSets;
                          datatype::DataType = Float64, strict::Bool = false)::Fees
    return Fees(;
                tn = turnover_constraints(fees.tn, sets; datatype = datatype,
                                          strict = strict),
                l = estimator_to_val(fees.l, sets, fees.dl; datatype = datatype,
                                     strict = strict),
                s = estimator_to_val(fees.s, sets, fees.ds; datatype = datatype,
                                     strict = strict),
                fl = estimator_to_val(fees.fl, sets, fees.dfl; datatype = datatype,
                                      strict = strict),
                fs = estimator_to_val(fees.fs, sets, fees.dfs; datatype = datatype,
                                      strict = strict),
                lq = turnover_constraints(fees.lq, sets; datatype = datatype,
                                          strict = strict),
                flq = turnover_constraints(fees.flq, sets; datatype = datatype,
                                           strict = strict), fa = fees.fa,
                kwargs = fees.kwargs)
end
"""
    fees_constraints(fees::Option{<:Fees}, args...; kwargs...)

Return a resolved fee, or `nothing`, unchanged.

This method lets a caller call `fees_constraints` on any fee input: a [`FeesEstimator`](@ref), a [`Fees`](@ref) or `nothing`. It returns a [`Fees`](@ref) or a `nothing` as it receives it.

# Algorithm

 1. Return `fees`. A [`Fees`](@ref) already holds one rate per asset, so the method resolves no universe. The method reads none of its other arguments and none of its keywords.

# Arguments

  - `fees`: An existing [`Fees`](@ref) object or `nothing`.
  - `args...`: Positional arguments that the method does not read.
  - `kwargs...`: Keyword arguments that the method does not read.

# Returns

  - `fe::Option{<:Fees}`: The input constraint object, unchanged.

# Examples

```jldoctest
julia> fees = Fees(; tn = Turnover(; w = [0.2, 0.3, 0.5], val = [0.1, 0.0, 0.0]),
                   l = [0.001, 0.002, 0.0]);

julia> fees_constraints(fees)
Fees
      tn ┼ Turnover
         │       w ┼ Vector{Float64}: [0.2, 0.3, 0.5]
         │     val ┼ Vector{Float64}: [0.1, 0.0, 0.0]
         │   fixed ┴ Bool: false
       l ┼ Vector{Float64}: [0.001, 0.002, 0.0]
       s ┼ nothing
      fl ┼ nothing
      fs ┼ nothing
      lq ┼ nothing
     flq ┼ nothing
      fa ┼ nothing
  kwargs ┴ @NamedTuple{atol::Float64}: (atol = 1.0e-8,)

julia> fees_constraints(nothing)

```

# Related

  - [`FeesEstimator`](@ref)
  - [`Fees`](@ref)
  - [`Option`](@ref)
"""
function fees_constraints(fees::Option{<:Fees}, args...; kwargs...)::Option{<:Fees}
    return fees
end
"""
    calc_fees(w::VecNum, ::Nothing, ::Function)
    calc_fees(w::VecNum, fees::Number, op::Function)
    calc_fees(w::VecNum, fees::VecNum, op::Function)

Compute the proportional fees for portfolio weights.

This is one term of the total fee. [`calc_periodic_fees`](@ref) calls it twice, under `.>=` for the long side and under `.<` for the short side, and negates the short call. [`Fees`](@ref) states the closed form as ``F_{\\text{p}}``.

# Algorithm

 1. On a `nothing` `fees`, return `zero(eltype(w))`. The method reads neither `w` nor `op`.
 2. Otherwise build `idx`, the mask of the assets that `op` selects against a zero of the promoted element type.
 3. On a `Number` `fees`, scale the selected weights by the one rate, and sum them.
 4. On a `VecNum` `fees`, contract the selected rates with the selected weights.

# Arguments

  - `w`: Portfolio weights.

  - `fees`: Fee rate.

      + `nothing`: No proportional fee. The method returns zero.
      + `Number`: One rate for every asset that `op` selects.
      + `VecNum`: One rate per asset.

  - `op`: Broadcast comparison that selects the assets, `.>=` for the long side and `.<` for the short side. A `nothing` `fees` does not read it.

# Returns

  - `val::Number`: The proportional fee of the selected side.

# Examples

```jldoctest
julia> calc_fees([0.1, 0.2], 0.01, .>=)
0.003
```

# Related

  - [`Fees`](@ref)
  - [`VecNum`](@ref)
  - [`calc_asset_fees`](@ref)
  - [`calc_fixed_fees`](@ref)
  - [`calc_asset_fixed_fees`](@ref)
  - [`calc_net_returns`](@ref)
"""
function calc_fees(w::VecNum, ::Nothing, ::Function)
    return zero(eltype(w))
end
function calc_fees(w::VecNum, fees::Number, op::Function)
    idx = op(w, zero(promote_type(eltype(w), eltype(fees))))
    return sum(fees * w[idx])
end
function calc_fees(w::VecNum, fees::VecNum, op::Function)
    idx = op(w, zero(promote_type(eltype(w), eltype(fees))))
    return LinearAlgebra.dot(fees[idx], w[idx])
end
"""
    calc_fees(w::VecNum, ::Nothing)
    calc_fees(w::VecNum, tn::Turnover)

Compute the turnover fees for portfolio weights.

This is one term of the total fee. [`Fees`](@ref) states the closed form as ``F_{\\text{Tn}}``, and treats `tn.val` as a per-asset fee rate rather than as a bound. No method here uses the `fixed` flag of [`Turnover`](@ref). The flag decides, through [`factory`](@ref), which reference weights `tn.w` holds. When this method runs, `tn.w` already holds the vector to charge the fee against.

# Algorithm

 1. On a `nothing` `tn`, return `zero(eltype(w))`. The method reads `w` only for its element type.
 2. Otherwise form the traded amount per asset, the absolute difference between `w` and the reference weights `tn.w`.
 3. On a `Number` `tn.val`, sum the traded amount and scale it by the one rate.
 4. On a `VecNum` `tn.val`, contract the rates with the traded amount.

Steps 3 and 4 are not the same expression. They agree to rounding when `tn.val` is a constant vector, and they differed by `3.47e-18` on `w = [0.6, -0.4, 0.0, 0.25]`, `tn.w = [0.1, 0.2, 0.3, 0.4]` and a rate of `0.02`.

# Arguments

  - `w`: Portfolio weights.

  - `tn`: Turnover structure.

      + `nothing`: No turnover fee. The method returns zero.
      + `tn.val::Number`: One turnover rate for every asset.
      + `tn.val::VecNum`: One turnover rate per asset.

# Returns

  - `val::Number`: Turnover fee.

# Examples

```jldoctest
julia> calc_fees([0.8, 0.2], Turnover(; w = [0.0, 0.0], val = 0.02))
0.02
```

# Related

  - [`Fees`](@ref)
  - [`VecNum`](@ref)
  - [`Turnover`](@ref)
  - [`calc_asset_fees`](@ref)
  - [`calc_fixed_fees`](@ref)
  - [`calc_asset_fixed_fees`](@ref)
  - [`calc_net_returns`](@ref)
"""
function calc_fees(w::VecNum, ::Nothing)
    return zero(eltype(w))
end
function calc_fees(w::VecNum, tn::Turnover{<:Any, <:Number})
    return tn.val * sum(abs, w - tn.w)
end
function calc_fees(w::VecNum, tn::Turnover{<:Any, <:VecNum})
    return LinearAlgebra.dot(tn.val, abs.(w - tn.w))
end
"""
    calc_fixed_fees(w::VecNum, ::Nothing, kwargs::NamedTuple, ::Function)
    calc_fixed_fees(w::VecNum, fees::Number, kwargs::NamedTuple, op::Function)
    calc_fixed_fees(w::VecNum, fees::VecNum, kwargs::NamedTuple, op::Function)

Compute the fixed portfolio fees for the assets the portfolio holds.

A fixed fee is a charge per position held, whatever its size. [`Fees`](@ref) states the closed form as ``F_{\\text{f}}``.

# Algorithm

 1. On a `nothing` `fees`, return `zero(eltype(w))`. The method reads neither `kwargs` nor `op`.
 2. Otherwise build `idx1`, the mask of the assets that `op` selects against a zero of the promoted element type.
 3. Build `idx2`, the mask of the selected positions that `isapprox` does not call zero. The method forwards `kwargs` to `isapprox`, so its `atol` sets the boundary. Under the default `atol = 1e-8` a weight of `1e-9` pays no fee and a weight of `1e-7` pays one.
 4. On a `Number` `fees`, scale the count of the positions that `idx2` marks by the one rate.
 5. On a `VecNum` `fees`, sum the rates of the positions that `idx2` marks.

# Arguments

  - `w`: Portfolio weights.

  - `fees`: Fee rate.

      + `nothing`: No fixed fee. The method returns zero.
      + `Number`: One rate for every asset that `op` selects.
      + `VecNum`: One rate per asset.

  - `kwargs`: Named tuple of keyword arguments that decides how small an asset weight must be for `isapprox` to call it zero.

  - `op`: Broadcast comparison that selects the assets, `.>=` for the long side and `.<` for the short side. A `nothing` `fees` does not read it.

# Returns

  - `val::Number`: Total fixed fee.

# Examples

```jldoctest
julia> calc_fixed_fees([0.1, 0.2], 0.01, (; atol = 1e-6), .>=)
0.02
```

# Related

  - [`Fees`](@ref)
  - [`VecNum`](@ref)
  - [`calc_asset_fees`](@ref)
  - [`calc_fees`](@ref)
  - [`calc_asset_fixed_fees`](@ref)
  - [`calc_net_returns`](@ref)
"""
function calc_fixed_fees(w::VecNum, ::Nothing, kwargs::NamedTuple, op::Function)
    return zero(eltype(w))
end
function calc_fixed_fees(w::VecNum, fees::Number, kwargs::NamedTuple, op::Function)
    idx1 = op(w, zero(promote_type(eltype(w), eltype(fees))))
    idx2 = .!isapprox.(w[idx1], zero(promote_type(eltype(w), eltype(fees))); kwargs...)
    return fees * sum(idx2)
end
function calc_fixed_fees(w::VecNum, fees::VecNum, kwargs::NamedTuple, op::Function)
    idx1 = op(w, zero(promote_type(eltype(w), eltype(fees))))
    idx2 = .!isapprox.(w[idx1], zero(promote_type(eltype(w), eltype(fees))); kwargs...)
    return sum(fees[idx1][idx2])
end
"""
    calc_fees(w::VecNum, T::Number, fees::Fees)

Compute total fees for portfolio weights.

Sums the proportional, fixed, turnover and liquidation fees. [`calc_asset_fees(w::VecNum, fees::Fees)`](@ref) splits the same total over the assets, and its sum is this number up to the order of summation.

The verb returns a pair, `(amortised, one_time)`. `l`, `s`, `tn` and `lq` are rates per period, so they charge on every observation and go into `amortised`. `fl`, `fs` and `flq` charge each non-zero position one time for the whole holding period, as a fraction of capital on the weights this verb takes. So `fees.fa` decides where they go. A `nothing` `fa` puts them in `one_time`, and an [`AmortisedFees`](@ref) divides them by `T`, adds them to `amortised` and leaves `one_time` zero.

`T` is the observation count the calling site charges over, and the site always knows it, so no fee stores one. [`charge_fees`](@ref) passes the length of the series it applies the pair to, and [`calc_total_fees`](@ref) contracts the pair to the cost of a whole holding period.

# Algorithm

 1. Charge the per period terms with [`calc_periodic_fees`](@ref).
 2. Charge the one-off terms with [`calc_one_off_fees`](@ref).
 3. On a `nothing` `fees.fa`, return the two charges unchanged.
 4. On an [`AmortisedFees`](@ref) `fees.fa`, divide the one-off charge by `T`, add it to the per period charge, and return that number beside a zero of the same type.

# Arguments

  - `w`: Portfolio weights.
  - `T`: The observation count that the site charges the fee over.
  - `fees`: [`Fees`](@ref) structure.

# Returns

  - `amortised::Number`: The charge every observation carries.
  - `one_time::Number`: The charge the first observation carries alone.

# Examples

```jldoctest
julia> fees = Fees(; l = [0.01, 0.02], s = [0.01, 0.02], fl = [5.0, 0.0], fs = [0.0, 10.0]);

julia> calc_fees([0.1, -0.2], 21, fees)
(0.005, 15.0)
```

# Related

  - [`Fees`](@ref)
  - [`VecNum`](@ref)
  - [`calc_asset_fees`](@ref)
  - [`calc_fixed_fees`](@ref)
  - [`calc_net_returns`](@ref)
"""
function calc_fees(w::VecNum, T::Number, fees::Fees)
    return calc_fees(w, T, fees, fees.fa)
end
function calc_fees(w::VecNum, ::Number, fees::Fees, ::Union{Nothing, FirstObservationFees})
    return (calc_periodic_fees(w, fees), calc_one_off_fees(w, fees))
end
function calc_fees(w::VecNum, T::Number, fees::Fees, ::AmortisedFees)
    val = calc_periodic_fees(w, fees) + calc_one_off_fees(w, fees) / T
    return (val, zero(val))
end
"""
    calc_asset_fees(w::VecNum, ::Nothing, ::Function)
    calc_asset_fees(w::VecNum, fees::Number, op::Function)
    calc_asset_fees(w::VecNum, fees::VecNum, op::Function)

Compute the proportional per asset fees for portfolio weights.

This is one term of the total fee. It is the elementwise form of [`calc_fees(w::VecNum, fees::Number, op::Function)`](@ref), and [`Fees`](@ref) states the closed form as ``\\boldsymbol{F}_{\\text{p}}``.

# Algorithm

 1. On a `nothing` `fees`, return a vector with one zero per asset, in the element type of `w`. The method reads `w` only for its length and its element type, and it does not read `op`.
 2. Otherwise allocate `fees_w`, a vector with one zero per asset, in the promoted element type. An asset the mask of step 3 leaves out keeps its zero.
 3. Build `idx`, the mask of the assets that `op` selects against a zero of the promoted element type.
 4. On a `Number` `fees`, write the selected weights, scaled by the one rate, into the selected entries of `fees_w`.
 5. On a `VecNum` `fees`, write the selected weights, multiplied elementwise by the selected rates, into the selected entries of `fees_w`.

# Arguments

  - `w`: Portfolio weights.

  - `fees`: Fee rate.

      + `nothing`: No proportional fee. The method returns zero.
      + `Number`: One rate for every asset that `op` selects.
      + `VecNum`: One rate per asset.

  - `op`: Broadcast comparison that selects the assets, `.>=` for the long side and `.<` for the short side. A `nothing` `fees` does not read it.

# Returns

  - `val::VecNum`: The proportional fee of each asset on the selected side, and zero elsewhere.

# Examples

```jldoctest
julia> calc_asset_fees([0.1, 0.2], 0.01, .>=)
2-element Vector{Float64}:
 0.001
 0.002
```

# Related

  - [`Fees`](@ref)
  - [`VecNum`](@ref)
  - [`calc_asset_fees`](@ref)
  - [`calc_fixed_fees`](@ref)
  - [`calc_asset_fixed_fees`](@ref)
  - [`calc_net_returns`](@ref)
"""
function calc_asset_fees(w::VecNum, ::Nothing, ::Function)
    return zeros(eltype(w), length(w))
end
function calc_asset_fees(w::VecNum, fees::Number, op::Function)
    fees_w = zeros(promote_type(eltype(w), eltype(fees)), length(w))
    idx = op(w, zero(promote_type(eltype(w), eltype(fees))))
    fees_w[idx] = fees * w[idx]
    return fees_w
end
function calc_asset_fees(w::VecNum, fees::VecNum, op::Function)
    fees_w = zeros(promote_type(eltype(w), eltype(fees)), length(w))
    idx = op(w, zero(promote_type(eltype(w), eltype(fees))))
    fees_w[idx] = fees[idx] ⊙ w[idx]
    return fees_w
end
"""
    calc_asset_fees(w::VecNum, ::Nothing)
    calc_asset_fees(w::VecNum, tn::Turnover)

Compute the per asset turnover fees for portfolio weights.

This is one term of the total fee. It is the elementwise form of [`calc_fees(w::VecNum, tn::Turnover)`](@ref), and [`Fees`](@ref) states the closed form as ``\\boldsymbol{F}_{\\text{Tn}}``. No method here uses the `fixed` flag of [`Turnover`](@ref), for the reason the docstring of that scalar form gives.

# Algorithm

 1. On a `nothing` `tn`, return a vector with one zero per asset, in the element type of `w`.
 2. Otherwise form the traded amount per asset, the absolute difference between `w` and the reference weights `tn.w`.
 3. On a `Number` `tn.val`, scale the traded amount by the one rate.
 4. On a `VecNum` `tn.val`, multiply the traded amount elementwise by the per-asset rates.

# Arguments

  - `w`: Portfolio weights.

  - `tn`: Turnover structure.

      + `nothing`: No turnover fee. The method returns zero.
      + `tn.val::Number`: One turnover rate for every asset.
      + `tn.val::VecNum`: One turnover rate per asset.

# Returns

  - `val::VecNum`: Per asset turnover fee.

# Examples

```jldoctest
julia> calc_asset_fees([0.1, 0.2], Turnover(; w = [0.0, 0.0], val = 0.01))
2-element Vector{Float64}:
 0.001
 0.002
```

# Related

  - [`Fees`](@ref)
  - [`VecNum`](@ref)
  - [`calc_fees`](@ref)
  - [`calc_fixed_fees`](@ref)
  - [`calc_asset_fixed_fees`](@ref)
  - [`calc_net_returns`](@ref)
"""
function calc_asset_fees(w::VecNum, ::Nothing)
    return zeros(eltype(w), length(w))
end
function calc_asset_fees(w::VecNum, tn::Turnover{<:Any, <:Number})
    return tn.val * abs.(w - tn.w)
end
function calc_asset_fees(w::VecNum, tn::Turnover{<:Any, <:VecNum})
    return tn.val ⊙ abs.(w - tn.w)
end
"""
    calc_asset_fixed_fees(w::VecNum, ::Nothing, kwargs::NamedTuple, ::Function)
    calc_asset_fixed_fees(w::VecNum, fees::Number, kwargs::NamedTuple, op::Function)
    calc_asset_fixed_fees(w::VecNum, fees::VecNum, kwargs::NamedTuple, op::Function)

Compute the per asset fixed portfolio fees for the assets the portfolio holds.

This is the elementwise form of [`calc_fixed_fees`](@ref), and its entries sum to the number that function returns. [`Fees`](@ref) states the closed form as ``\\boldsymbol{F}_{\\text{f}}``.

# Algorithm

 1. On a `nothing` `fees`, return a vector with one zero per asset, in the element type of `w`. The method reads neither `kwargs` nor `op`.
 2. Otherwise allocate `fees_w`, a vector with one zero per asset, in the promoted element type. An asset the masks of steps 3 and 4 leave out keeps its zero.
 3. Build `idx1`, the mask of the assets that `op` selects against a zero of the promoted element type.
 4. Build `idx2`, the mask of the selected positions that `isapprox` does not call zero. The method forwards `kwargs` to `isapprox`, so its `atol` sets the boundary.
 5. On a `Number` `fees`, write the one rate times `idx2` into the selected entries of `fees_w`.
 6. On a `VecNum` `fees`, write the selected per-asset rates times `idx2` into the selected entries of `fees_w`.

# Arguments

  - `w`: Portfolio weights.

  - `fees`: Fee rate.

      + `nothing`: No fixed fee. The method returns zero.
      + `Number`: One rate for every asset that `op` selects.
      + `VecNum`: One rate per asset.

  - `kwargs`: Named tuple of keyword arguments that decides how small an asset weight must be for `isapprox` to call it zero.

  - `op`: Broadcast comparison that selects the assets, `.>=` for the long side and `.<` for the short side. A `nothing` `fees` does not read it.

# Returns

  - `val::VecNum`: The fixed fee of each asset on the selected side, and zero elsewhere.

# Examples

```jldoctest
julia> calc_asset_fixed_fees([0.1, 0.2], 0.01, (; atol = 1e-6), .>=)
2-element Vector{Float64}:
 0.01
 0.01
```

# Related

  - [`Fees`](@ref)
  - [`VecNum`](@ref)
  - [`calc_asset_fees`](@ref)
  - [`calc_fees`](@ref)
  - [`calc_fixed_fees`](@ref)
  - [`calc_net_returns`](@ref)
"""
function calc_asset_fixed_fees(w::VecNum, ::Nothing, ::NamedTuple, ::Function)
    return zeros(eltype(w), length(w))
end
function calc_asset_fixed_fees(w::VecNum, fees::Number, kwargs::NamedTuple, op::Function)
    fees_w = zeros(promote_type(eltype(w), eltype(fees)), length(w))
    idx1 = op(w, zero(promote_type(eltype(w), eltype(fees))))
    idx2 = .!isapprox.(w[idx1], zero(promote_type(eltype(w), eltype(fees))); kwargs...)
    fees_w[idx1] = fees * idx2
    return fees_w
end
function calc_asset_fixed_fees(w::VecNum, fees::VecNum, kwargs::NamedTuple, op::Function)
    fees_w = zeros(promote_type(eltype(w), eltype(fees)), length(w))
    idx1 = op(w, zero(promote_type(eltype(w), eltype(fees))))
    idx2 = .!isapprox.(w[idx1], zero(promote_type(eltype(w), eltype(fees))); kwargs...)
    fees_w[idx1] = fees[idx1] ⊙ idx2
    return fees_w
end
"""
    calc_asset_fees(w::VecNum, T::Number, fees::Fees)

Compute total per asset fees for portfolio weights.

Sums the proportional, fixed, turnover and liquidation fees. Each half sums to the matching half of the pair [`calc_fees(w::VecNum, T::Number, fees::Fees)`](@ref) returns, up to the order of summation, less the charge of `fees.exits`. Those assets are outside the universe of the fee, so the split has no entry for them. [`calc_selection_exit_fees`](@ref) gives their two halves.

The verb returns a pair, `(amortised, one_time)`, and each half is itself a pair with one entry per axis of a reduced [`Fees`](@ref). The first entry is the charge of the assets that stayed, and the second is the charge of the assets that left.

`l`, `s` and `tn` are rates per period and go into `amortised`, as `lq` does on the other axis. `fl` and `fs` charge each non-zero position one time for the whole holding period, as a fraction of capital on the weights this verb takes. So `fees.fa` decides where they go, as it does for `flq`. A `nothing` `fa` puts them in `one_time`, and an [`AmortisedFees`](@ref) divides them by `T`, adds them to `amortised` and leaves `one_time` zero. The doctest below shows all four vectors.

`T` is the observation count the calling site charges over, and the site always knows it, so no fee stores one. [`charge_asset_fees`](@ref) passes the row count of the matrix it applies the pair to, and [`calc_total_asset_fees`](@ref) contracts the pair to the cost of a whole holding period.

# Algorithm

 1. Charge the per period terms with [`calc_asset_periodic_fees`](@ref), which covers both axes.
 2. Charge the one-off terms with [`calc_asset_one_off_fees`](@ref), which covers both axes.
 3. On a `nothing` `fees.fa`, return the two charges unchanged.
 4. On an [`AmortisedFees`](@ref) `fees.fa`, divide each one-off charge by `T`, add it to the per period charge of its own axis, and return those beside zeros of the same type. The liquidation axis sums through [`add_liquidation_terms`](@ref). A caller sets `lq` and `flq` independently, and an unset one gives an empty vector.

# Arguments

  - `w`: Portfolio weights.
  - `T`: The observation count that the site charges the fee over.
  - `fees`: [`Fees`](@ref) structure.

# Returns

  - `amortised::Tuple{VecNum, VecNum}`: The charge every observation carries, per asset that stayed and per asset that left.
  - `one_time::Tuple{VecNum, VecNum}`: The charge the first observation carries alone, on the same two axes. It is zero under an [`AmortisedFees`](@ref), which spreads it into `amortised`.

# Examples

```jldoctest
julia> fees = Fees(; l = [0.01, 0.02], s = [0.01, 0.02], fl = [5.0, 0.0], fs = [0.0, 10.0]);

julia> calc_asset_fees([0.1, -0.2], 21, fees)
(([0.001, 0.004], Float64[]), ([5.0, 10.0], Float64[]))
```

# Related

  - [`Fees`](@ref)
  - [`VecNum`](@ref)
  - [`calc_fees`](@ref)
  - [`calc_asset_fixed_fees`](@ref)
  - [`calc_selection_exit_fees`](@ref)
  - [`calc_net_returns`](@ref)
"""
function calc_asset_fees(w::VecNum, T::Number, fees::Fees)
    return calc_asset_fees(w, T, fees, fees.fa)
end
function calc_asset_fees(w::VecNum, ::Number, fees::Fees,
                         ::Union{Nothing, FirstObservationFees})
    return (calc_asset_periodic_fees(w, fees), calc_asset_one_off_fees(w, fees))
end
function calc_asset_fees(w::VecNum, T::Number, fees::Fees, ::AmortisedFees)
    pi, pl = calc_asset_periodic_fees(w, fees)
    oi, ol = calc_asset_one_off_fees(w, fees)
    vi = pi + oi / T
    vl = add_liquidation_terms(pl, ol / T)
    return ((vi, vl), (zero(vi), zero(vl)))
end
"""
    add_liquidation_terms(a::VecNum, b::VecNum)

Add the two terms of the liquidation axis, when either term can be unset.

A caller sets `lq` and `flq` independently. The verb that prices an unset liquidation charge returns an empty vector, not a vector of zeros, because it has no length to build one from. The axis is the complement of the Investable Mask, and that verb takes no mask. So a `Fees` that sets `flq` and no `lq` gives one term over the complement and one empty term. An elementwise sum of the two raises a `DimensionMismatch` on a correct fee.

An empty term charges nothing, so the sum is the other term. Two set terms span the same complement and add elementwise. The investable axis needs no such verb, because its terms come from `w` and always span it.

# Algorithm

 1. On an empty `a`, return `b`.
 2. On an empty `b`, return `a`.
 3. Otherwise return the elementwise sum `a + b`.

# Arguments

  - `a`: One term of the axis.
  - `b`: The other term of the axis.

# Returns

  - `val::VecNum`: The two terms summed, or whichever of them is set.

# Related

  - [`calc_asset_fees`](@ref)
  - [`calc_asset_liquidation_fees`](@ref)
  - [`calc_asset_fixed_liquidation_fees`](@ref)
  - [`AmortisedFees`](@ref)
"""
function add_liquidation_terms(a::VecNum, b::VecNum)
    return if isempty(a)
        b
    elseif isempty(b)
        a
    else
        a + b
    end
end

"""
    calc_liquidation_fees(::Nothing)
    calc_liquidation_fees(lq::Turnover{<:Any, <:Number})
    calc_liquidation_fees(lq::Turnover{<:Any, <:VecNum})
    calc_liquidation_fees(exits::SelectionExits)

Charge the proportional cost of the positions a forced exit sells.

`lq` is on the complement of the Investable Mask, so its entries are the assets that left, never the assets the programme holds. A forced exit is a trade to zero. The target weight of every entry is therefore zero, the turnover `|target - lq.w|` is `abs.(lq.w)`, and the charge is the rate times the absolute previous weight. `lq` is the only input, so the verb needs no weight vector and takes none.

The charge is a rate, so it falls on every period beside `l`, `s` and `tn`, and [`calc_periodic_fees`](@ref) adds it there.

# Algorithm

 1. On a `nothing` `lq`, return `false`. No asset left the universe, so the charge is zero, and a `Bool` zero adds to a charge of any element type without widening it.
 2. On a scalar rate, return `lq.val * sum(abs, lq.w)`.
 3. On a per asset rate, return `dot(lq.val, abs.(lq.w))`.
 4. On a [`SelectionExits`](@ref), return the charge of its `lq`.

# Arguments

  - `lq`: The proportional liquidation rate, or `nothing`.
  - `exits`: The charges of the assets that a selection left out.

# Returns

  - `val::Number`: The proportional charge of the forced exit.

# Examples

```jldoctest
julia> PortfolioOptimisers.calc_liquidation_fees(nothing)
false

julia> PortfolioOptimisers.calc_liquidation_fees(Turnover(; w = [0.25], val = [0.01]))
0.0025
```

# Related

  - [`Fees`](@ref)
  - [`Turnover`](@ref)
  - [`calc_fees`](@ref)
  - [`calc_periodic_fees`](@ref)
  - [`calc_fixed_liquidation_fees`](@ref)
"""
function calc_liquidation_fees(::Nothing)
    return false
end
function calc_liquidation_fees(lq::Turnover{<:Any, <:Number})
    return lq.val * sum(abs, lq.w)
end
function calc_liquidation_fees(lq::Turnover{<:Any, <:VecNum})
    return LinearAlgebra.dot(lq.val, abs.(lq.w))
end
function calc_liquidation_fees(exits::SelectionExits)
    return calc_liquidation_fees(exits.lq)
end
"""
    calc_fixed_liquidation_fees(::Nothing, ::NamedTuple)
    calc_fixed_liquidation_fees(flq::Turnover, kwargs::NamedTuple)
    calc_fixed_liquidation_fees(exits::SelectionExits, kwargs::NamedTuple)

Charge the fixed cost of the positions a forced exit sells.

This is the fixed counterpart of [`calc_liquidation_fees`](@ref), and it takes no weight vector for the same reason. `flq` is on the complement of the Investable Mask. The verb charges its amount once for each entry whose absolute previous weight is not `isapprox` to zero under `kwargs`, the threshold `fl` and `fs` already use.

A liquidated short is a trade as much as a liquidated long, so the verb charges both sides. It calls [`calc_fixed_fees`](@ref) twice against `flq.w`, once under `.>=` and once under `.<`. [`calc_one_off_fees`](@ref) uses the same pattern for `fl` and `fs`, and here one rate serves both sides. The two selections are disjoint, so no entry pays twice.

The charge is fixed per position, so it falls one time for the whole holding period beside `fl` and `fs`, on the clock `fees.fa` names. It is a fraction of capital on a return series and in the JuMP model, and a currency amount in the finite allocation.

# Algorithm

 1. On a `nothing` `flq`, return `false`, the same `Bool` zero [`calc_liquidation_fees`](@ref) returns.
 2. Otherwise charge [`calc_fixed_fees`](@ref) on `flq.w` and `flq.val` under `.>=`, the liquidated long positions.
 3. Charge the same under `.<`, the liquidated short positions.
 4. Return the sum of the two. On a [`SelectionExits`](@ref), take the steps on its `flq`.

# Arguments

  - `flq`: The fixed liquidation charge, or `nothing`.
  - `exits`: The charges of the assets that a selection left out.
  - `kwargs`: Forwarded to `isapprox` to decide how near zero counts as zero.

# Returns

  - `val::Number`: The fixed charge of the forced exit.

# Examples

```jldoctest
julia> PortfolioOptimisers.calc_fixed_liquidation_fees(nothing, (; atol = 1e-8))
false

julia> PortfolioOptimisers.calc_fixed_liquidation_fees(Turnover(; w = [0.25, -0.4],
                                                                val = [5.0, 7.0]), (; atol = 1e-8))
12.0
```

# Related

  - [`Fees`](@ref)
  - [`Turnover`](@ref)
  - [`calc_fixed_fees`](@ref)
  - [`calc_one_off_fees`](@ref)
  - [`calc_liquidation_fees`](@ref)
"""
function calc_fixed_liquidation_fees(::Nothing, ::NamedTuple)
    return false
end
function calc_fixed_liquidation_fees(flq::Turnover, kwargs::NamedTuple)
    return calc_fixed_fees(flq.w, flq.val, kwargs, .>=) +
           calc_fixed_fees(flq.w, flq.val, kwargs, .<)
end
function calc_fixed_liquidation_fees(exits::SelectionExits, kwargs::NamedTuple)
    return calc_fixed_liquidation_fees(exits.flq, kwargs)
end
"""
    calc_selection_exit_fees(T::Number, fees::Option{<:Fees}) -> Tuple{Number, Number}

Charge the sale of the assets that a selection step of a `Pipeline` left out of the universe of a fit.

[`calc_fees`](@ref) and [`calc_net_returns`](@ref) charge each sale in full. The per asset split of [`calc_asset_fees`](@ref) and [`calc_net_asset_returns`](@ref) has one entry for each asset of the fit. An asset that was left out has none. This verb gives the part that the split does not hold. The split and this part sum to the whole fee.

The verb returns a pair, `(amortised, one_time)`, on the clock of `fees.fa`, as [`calc_fees`](@ref) does. Every observation carries the first number, and the first observation alone carries the second. The cost over the `T` observations is thus `T * amortised + one_time`.

# Algorithm

 1. On a `nothing` `fees`, return a pair of zeros.
 2. Charge the proportional part with [`calc_liquidation_fees`](@ref) and the fixed part with [`calc_fixed_liquidation_fees`](@ref), on `fees.exits`.
 3. On an [`AmortisedFees`](@ref) `fees.fa`, divide the fixed part by `T`, add it to the proportional part, and return that number beside a zero. Otherwise return the two parts.

# Arguments

  - `T`: The number of observations that the fee covers.
  - `fees`: The fee of a result, or `nothing`.

# Returns

  - `amortised::Number`: The charge that every observation carries.
  - `one_time::Number`: The charge that the first observation carries alone.

Each number is `false`, the `Bool` zero, when the fee charges no such sale.

# Examples

```jldoctest
julia> exits = PortfolioOptimisers.SelectionExits(; lq = Turnover(; w = [0.25], val = 0.01),
                                                  flq = Turnover(; w = [0.25], val = 0.002));

julia> calc_selection_exit_fees(10, Fees(; exits = exits))
(0.0025, 0.002)
```

# Related

  - [`Fees`](@ref)
  - [`SelectionExits`](@ref)
  - [`calc_fees`](@ref)
  - [`calc_asset_fees`](@ref)
  - [`calc_net_asset_returns`](@ref)
"""
function calc_selection_exit_fees(::Number, ::Nothing)
    return (false, false)
end
function calc_selection_exit_fees(T::Number, fees::Fees)
    val = calc_liquidation_fees(fees.exits)
    fixed = calc_fixed_liquidation_fees(fees.exits, fees.kwargs)
    return if isa(fees.fa, AmortisedFees)
        (val + fixed / T, false)
    else
        (val, fixed)
    end
end
"""
    calc_asset_liquidation_fees(w::VecNum, ::Nothing)
    calc_asset_liquidation_fees(w::VecNum, lq::Turnover)

Split the proportional cost of a forced exit over the assets that left.

This is the per asset counterpart of [`calc_liquidation_fees`](@ref). Its entries sum to that number, and they are on the complement of the Investable Mask. There is one entry per asset that left, in the order that `lq` holds them, so each charge maps to the asset that caused it.

`nothing` gives an empty vector rather than a vector of zeros, because the complement is empty when no asset exited. A reader can then tell "no asset left" from "an asset left and owed nothing".

# Algorithm

 1. On a `nothing` `lq`, return an empty vector in the element type of `w`.
 2. Otherwise call [`calc_asset_fees`](@ref) on `lq` against a zero vector the length of `lq.w`. The result is `lq.val .* abs.(lq.w)`.

# Arguments

  - `w`: Portfolio weights, read for their element type.
  - `lq`: The proportional liquidation rate, or `nothing`.

# Returns

  - `val::VecNum`: The proportional charge per liquidated asset.

# Examples

```jldoctest
julia> PortfolioOptimisers.calc_asset_liquidation_fees([0.5, 0.5],
                                                       Turnover(; w = [-0.4, 0.25],
                                                                val = [0.002, 0.010]))
2-element Vector{Float64}:
 0.0008
 0.0025
```

# Related

  - [`Fees`](@ref)
  - [`calc_liquidation_fees`](@ref)
  - [`calc_asset_periodic_fees`](@ref)
  - [`calc_asset_fixed_liquidation_fees`](@ref)
"""
function calc_asset_liquidation_fees(w::VecNum, ::Nothing)
    return zeros(eltype(w), 0)
end
function calc_asset_liquidation_fees(w::VecNum, lq::Turnover)
    return calc_asset_fees(zeros(eltype(w), length(lq.w)), lq)
end
"""
    calc_asset_fixed_liquidation_fees(w::VecNum, ::Nothing, ::NamedTuple)
    calc_asset_fixed_liquidation_fees(w::VecNum, flq::Turnover, kwargs::NamedTuple)

Split the fixed cost of a forced exit over the assets that left.

This is the per asset counterpart of [`calc_fixed_liquidation_fees`](@ref). It is on the complement axis, and it is empty when no asset exited. The verb charges both liquidated sides, so it sums the two selections of [`calc_asset_fixed_fees`](@ref). They are disjoint, so no entry pays twice.

# Algorithm

 1. On a `nothing` `flq`, return an empty vector in the element type of `w`.
 2. Otherwise charge [`calc_asset_fixed_fees`](@ref) on `flq.w` and `flq.val` under `.>=` and again under `.<`, and return the elementwise sum.

# Arguments

  - `w`: Portfolio weights, read for their element type.
  - `flq`: The fixed liquidation charge, or `nothing`.
  - `kwargs`: Forwarded to `isapprox` to decide how near zero counts as zero.

# Returns

  - `val::VecNum`: The fixed charge per liquidated asset.

# Examples

```jldoctest
julia> PortfolioOptimisers.calc_asset_fixed_liquidation_fees([0.5, 0.5],
                                                             Turnover(; w = [-0.4, 0.25],
                                                                      val = [7.0, 5.0]),
                                                             (; atol = 1e-8))
2-element Vector{Float64}:
 7.0
 5.0
```

# Related

  - [`Fees`](@ref)
  - [`calc_fixed_liquidation_fees`](@ref)
  - [`calc_asset_one_off_fees`](@ref)
  - [`calc_asset_liquidation_fees`](@ref)
"""
function calc_asset_fixed_liquidation_fees(w::VecNum, ::Nothing, ::NamedTuple)
    return zeros(eltype(w), 0)
end
function calc_asset_fixed_liquidation_fees(::VecNum, flq::Turnover, kwargs::NamedTuple)
    return calc_asset_fixed_fees(flq.w, flq.val, kwargs, .>=) +
           calc_asset_fixed_fees(flq.w, flq.val, kwargs, .<)
end
"""
    calc_periodic_fees(w::VecNum, fees::Fees)

Charge the terms of a fee that fall on every observation.

`l`, `s`, `tn` and `lq` are rates per period, so each of them charges one time per observation of a return series. `fees.fa` affects none of the four. [`calc_fees`](@ref) adds this number to the one-off terms of [`calc_one_off_fees`](@ref), and [`calc_total_fees`](@ref) multiplies it by the horizon. [`Fees`](@ref) states the closed form as ``F_{\\text{r}}``.

# Algorithm

 1. Charge the long proportional term with [`calc_fees`](@ref) on `fees.l` under `.>=`.
 2. Charge the short proportional term with the same verb on `fees.s` under `.<`, and negate it. `w` is negative on that side, so the negation makes the term a charge under a non-negative `s` and a credit under a negative one.
 3. Charge the turnover term with [`calc_fees`](@ref) on `fees.tn`.
 4. Charge the proportional forced exit with [`calc_liquidation_fees`](@ref) on `fees.lq`, and that of the assets that a selection left out on `fees.exits`.
 5. Return the sum of the terms.

# Arguments

  - `w`: Portfolio weights.
  - `fees`: [`Fees`](@ref) structure.

# Returns

  - `val::Number`: The per period charge, before the one-off terms.

# Examples

```jldoctest
julia> fees = Fees(; l = 0.01, fl = 5.0, tn = Turnover(; w = [0.0, 0.0], val = 0.002));

julia> PortfolioOptimisers.calc_periodic_fees([0.5, 0.5], fees)
0.012
```

# Related

  - [`Fees`](@ref)
  - [`VecNum`](@ref)
  - [`calc_fees`](@ref)
  - [`calc_one_off_fees`](@ref)
  - [`calc_total_fees`](@ref)
  - [`calc_asset_periodic_fees`](@ref)
"""
function calc_periodic_fees(w::VecNum, fees::Fees)
    return calc_fees(w, fees.l, .>=) - calc_fees(w, fees.s, .<) +
           calc_fees(w, fees.tn) +
           calc_liquidation_fees(fees.lq) +
           calc_liquidation_fees(fees.exits)
end
"""
    calc_asset_periodic_fees(w::VecNum, fees::Fees)

Split over the assets the terms of a fee that fall on every observation.

This is the per asset counterpart of [`calc_periodic_fees`](@ref). Its entries sum to that number, up to the order of summation, less the charge of `fees.exits`. Those assets are outside the universe of the fee, so the split has no entry for them.

# Algorithm

 1. Charge the long proportional term with [`calc_asset_fees`](@ref) on `fees.l` under `.>=`.
 2. Charge the short proportional term with the same verb on `fees.s` under `.<`, and negate it.
 3. Charge the turnover term with [`calc_asset_fees`](@ref) on `fees.tn`.
 4. Charge the proportional forced exit with [`calc_asset_liquidation_fees`](@ref) on `fees.lq`. `lq` is a rate, so it falls on every period beside `l`, `s` and `tn`, and no clock affects it.
 5. Return the pair: the elementwise sum of the three vectors of steps 1 to 3, and the vector of step 4.

# Arguments

  - `w`: Portfolio weights.
  - `fees`: [`Fees`](@ref) structure.

# Returns

The verb returns a pair, one entry per axis of a reduced [`Fees`](@ref).

  - `investable::VecNum`: The per period charge of each asset that stayed, from `l`, `s` and `tn`, which [`investable_fees_view`](@ref) sliced to the Investable Mask.
  - `liquidation::VecNum`: The per period charge of each asset that left, from `lq`, which `investable_fees_view` sliced to the mask's complement. It is empty when `lq` is unset, because the axis has no length to build a vector of zeros from.

# Examples

```jldoctest
julia> fees = Fees(; l = 0.01, fl = 5.0, tn = Turnover(; w = [0.0, 0.0], val = 0.002));

julia> PortfolioOptimisers.calc_asset_periodic_fees([0.5, 0.5], fees)
([0.006, 0.006], Float64[])
```

# Related

  - [`Fees`](@ref)
  - [`VecNum`](@ref)
  - [`calc_asset_fees`](@ref)
  - [`calc_asset_one_off_fees`](@ref)
  - [`calc_total_asset_fees`](@ref)
  - [`calc_periodic_fees`](@ref)
"""
function calc_asset_periodic_fees(w::VecNum, fees::Fees)
    return (calc_asset_fees(w, fees.l, .>=) - calc_asset_fees(w, fees.s, .<) +
            calc_asset_fees(w, fees.tn), calc_asset_liquidation_fees(w, fees.lq))
end
"""
    calc_one_off_fees(w::VecNum, fees::Fees)

Charge the terms of a fee that fall one time over a holding period.

`fl` and `fs` charge each non-zero position, and `flq` each position a forced exit sold, one time for the whole holding period. They are the only terms `fees.fa` affects. [`Fees`](@ref) states the closed form as ``F_{\\text{o}}``. On the weights this method takes, each charge is a fraction of capital. The method takes no price, because a fixed fee does not scale with the size of the position.

# Algorithm

 1. Charge the long fixed term with [`calc_fixed_fees`](@ref) on `fees.fl` under `.>=`.
 2. Charge the short fixed term with the same verb on `fees.fs` under `.<`.
 3. Charge the fixed forced exit with [`calc_fixed_liquidation_fees`](@ref) on `fees.flq`, and that of the assets that a selection left out on `fees.exits`.
 4. Return the sum of the terms.

# Arguments

  - `w`: Portfolio weights.
  - `fees`: [`Fees`](@ref) structure.

# Returns

  - `val::Number`: The charge of one holding period.

# Examples

```jldoctest
julia> fees = Fees(; l = 0.01, fl = 5.0, tn = Turnover(; w = [0.0, 0.0], val = 0.002));

julia> PortfolioOptimisers.calc_one_off_fees([0.5, 0.5], fees)
10.0
```

# Related

  - [`Fees`](@ref)
  - [`VecNum`](@ref)
  - [`calc_fixed_fees`](@ref)
  - [`calc_fixed_liquidation_fees`](@ref)
  - [`calc_periodic_fees`](@ref)
  - [`calc_total_fees`](@ref)
  - [`calc_asset_one_off_fees`](@ref)
"""
function calc_one_off_fees(w::VecNum, fees::Fees)
    return calc_fixed_fees(w, fees.fl, fees.kwargs, .>=) +
           calc_fixed_fees(w, fees.fs, fees.kwargs, .<) +
           calc_fixed_liquidation_fees(fees.flq, fees.kwargs) +
           calc_fixed_liquidation_fees(fees.exits, fees.kwargs)
end
"""
    calc_asset_one_off_fees(w::VecNum, fees::Fees)

Split over the assets the terms of a fee that fall one time over a holding period.

This is the per asset counterpart of [`calc_one_off_fees`](@ref). Its entries sum to that number, up to the order of summation, less the charge of `fees.exits`, which has no entry here.

# Algorithm

 1. Charge the long fixed term with [`calc_asset_fixed_fees`](@ref) on `fees.fl` under `.>=`.
 2. Charge the short fixed term with the same verb on `fees.fs` under `.<`.
 3. Charge the fixed forced exit with [`calc_asset_fixed_liquidation_fees`](@ref) on `fees.flq`. `flq` charges one time per position, so it falls on the clock `fees.fa` names, beside `fl` and `fs`.
 4. Return the pair: the elementwise sum of the two vectors of steps 1 and 2, and the vector of step 3.

# Arguments

  - `w`: Portfolio weights.
  - `fees`: [`Fees`](@ref) structure.

# Returns

The verb returns a pair, one entry per axis of a reduced [`Fees`](@ref).

  - `investable::VecNum`: The one-off charge of each asset that stayed, from `fl` and `fs`, which [`investable_fees_view`](@ref) sliced to the Investable Mask.
  - `liquidation::VecNum`: The one-off charge of each asset that left, from `flq`, which `investable_fees_view` sliced to the mask's complement. It is empty when `flq` is unset, because the axis has no length to build a vector of zeros from.

# Examples

```jldoctest
julia> fees = Fees(; l = 0.01, fl = 5.0, tn = Turnover(; w = [0.0, 0.0], val = 0.002));

julia> PortfolioOptimisers.calc_asset_one_off_fees([0.5, 0.5], fees)
([5.0, 5.0], Float64[])
```

# Related

  - [`Fees`](@ref)
  - [`VecNum`](@ref)
  - [`calc_asset_fixed_fees`](@ref)
  - [`calc_asset_periodic_fees`](@ref)
  - [`calc_total_asset_fees`](@ref)
  - [`calc_one_off_fees`](@ref)
"""
function calc_asset_one_off_fees(w::VecNum, fees::Fees)
    return (calc_asset_fixed_fees(w, fees.fl, fees.kwargs, .>=) +
            calc_asset_fixed_fees(w, fees.fs, fees.kwargs, .<),
            calc_asset_fixed_liquidation_fees(w, fees.flq, fees.kwargs))
end
"""
    calc_total_fees(w::VecNum, T::Number, fees::Option{<:Fees})

Charge the whole cost of holding a portfolio for `T` periods.

[`calc_fees`](@ref) gives the charge of one observation of a return series. This verb gives the charge of the whole holding period, so it charges the per period terms `T` times and the one-off terms one time. [`Fees`](@ref) states the closed form as the sum of ``c_t`` over the ``T`` observations, which is the same on each clock. It needs the rates, the fixed amounts and the horizon, and nothing else. `fees.fa` affects no term here, because that field places a one-off cost on a return series, and this verb reports no series. The finite allocation states the same rule in money, in its own variables, through [`set_allocation_fees!`](@ref) and [`allocation_fee`](@ref).

# Algorithm

 1. Charge `T` times the per period terms with [`calc_periodic_fees`](@ref).
 2. Charge the one-off terms one time with [`calc_one_off_fees`](@ref).
 3. Return the sum of the two terms.

# Arguments

  - `w`: Portfolio weights.
  - `T`: Horizon, in periods.
  - `fees`: [`Fees`](@ref) structure, or `nothing`.

# Returns

  - `val::Number`: The whole cost of the holding period.

# Examples

```jldoctest
julia> fees = Fees(; l = 0.01, fl = 5.0, tn = Turnover(; w = [0.0, 0.0], val = 0.002));

julia> calc_total_fees([0.5, 0.5], 252, fees)
13.024000000000001
```

# Related

  - [`Fees`](@ref)
  - [`VecNum`](@ref)
  - [`calc_fees`](@ref)
  - [`calc_periodic_fees`](@ref)
  - [`calc_one_off_fees`](@ref)
  - [`calc_total_asset_fees`](@ref)
  - [`set_allocation_fees!`](@ref)
  - [`allocation_fee`](@ref)
"""
function calc_total_fees(w::VecNum, ::Number, ::Nothing)
    return zero(eltype(w))
end
function calc_total_fees(w::VecNum, T::Number, fees::Fees)
    return T * calc_periodic_fees(w, fees) + calc_one_off_fees(w, fees)
end
"""
    calc_total_asset_fees(w::VecNum, T::Number, fees::Option{<:Fees})

Split over the assets the whole cost of holding a portfolio for `T` periods.

This is the per asset counterpart of [`calc_total_fees`](@ref). Its entries sum to that number, up to the order of summation, less the charge of `fees.exits`, which has no entry here. [`calc_selection_exit_fees`](@ref) gives that charge.

# Algorithm

 1. Charge `T` times the per period terms with [`calc_asset_periodic_fees`](@ref). The step scales both halves of its pair, because both are rates.
 2. Charge the one-off terms one time with [`calc_asset_one_off_fees`](@ref). The step scales neither half, because the holding period pays both one time.
 3. Return the pair, each axis summed with its own half. The first entry is the investable total. The second is the liquidation total through [`add_liquidation_terms`](@ref), which handles the axis whose two terms a caller sets independently.

# Arguments

  - `w`: Portfolio weights.
  - `T`: Horizon, in periods.
  - `fees`: [`Fees`](@ref) structure, or `nothing`.

# Returns

The verb returns a pair, one entry per axis of a reduced [`Fees`](@ref).

  - `investable::VecNum`: The whole cost of the holding period for each asset that stayed, from `l`, `s`, `tn`, `fl` and `fs`, which [`investable_fees_view`](@ref) sliced to the Investable Mask.
  - `liquidation::VecNum`: The whole cost of the forced exit of each asset that left, from `lq` and `flq`, which `investable_fees_view` sliced to the mask's complement. It is empty when neither liquidation charge is set.

# Examples

```jldoctest
julia> fees = Fees(; l = 0.01, fl = 5.0, tn = Turnover(; w = [0.0, 0.0], val = 0.002));

julia> calc_total_asset_fees([0.5, 0.5], 252, fees)
([6.5120000000000005, 6.5120000000000005], Float64[])
```

# Related

  - [`Fees`](@ref)
  - [`VecNum`](@ref)
  - [`calc_asset_fees`](@ref)
  - [`calc_asset_periodic_fees`](@ref)
  - [`calc_asset_one_off_fees`](@ref)
  - [`calc_total_fees`](@ref)
"""
function calc_total_asset_fees(w::VecNum, ::Number, ::Nothing)
    return (zeros(eltype(w), length(w)), zeros(eltype(w), 0))
end
function calc_total_asset_fees(w::VecNum, T::Number, fees::Fees)
    pi, pl = calc_asset_periodic_fees(w, fees)
    oi, ol = calc_asset_one_off_fees(w, fees)
    return (T * pi + oi, add_liquidation_terms(T * pl, ol))
end

export FeesEstimator, Fees, AmortisedFees, FirstObservationFees, fees_constraints,
       calc_fees, calc_fixed_fees, calc_asset_fees, calc_asset_fixed_fees, calc_total_fees,
       calc_total_asset_fees, calc_selection_exit_fees
public investable_fees_view
