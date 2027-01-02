"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for all budget constraint estimators.

# Related

  - [`AbstractBudgetEstimator`](@ref)
  - [`AbstractBudgetCostEstimator`](@ref)
  - [`BudgetRange`](@ref)
"""
abstract type AbstractBudgetConstraintEstimator <: AbstractJuMPConstraintEstimator end
"""
    const Num_BgtCE = Union{Number, AbstractBudgetConstraintEstimator}

Union of scalar budget values and [`AbstractBudgetConstraintEstimator`](@ref) instances.
"""
const Num_BgtCE = Union{Number, AbstractBudgetConstraintEstimator}
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for estimators that specify the portfolio budget range (sum of
weights).

# Related

  - [`BudgetRange`](@ref)
"""
abstract type AbstractBudgetEstimator <: AbstractBudgetConstraintEstimator end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for estimators that specify transaction cost budgets.

Each member holds a reference portfolio `w` and a `fixed` flag. [`factory`](@ref factory(bgt::BudgetCosts, w::VecNum)) and [`needs_previous_weights`](@ref needs_previous_weights(bgt::AbstractBudgetCostEstimator)) read both.

# Related

  - [`BudgetCosts`](@ref)
  - [`BudgetMarketImpact`](@ref)
"""
abstract type AbstractBudgetCostEstimator <: AbstractBudgetConstraintEstimator end
"""
$(DocStringExtensions.TYPEDEF)

Bounds the sum of the portfolio weights inside a closed interval, rather than pinning it to one value.

At least one of `lb` or `ub` must be given; the absent side is left unbounded. The same type
serves the net budget `bgt`, the short budget `sbgt` and the gross budget `gbgt`.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    BudgetRange(; lb::Option{<:Number} = 1.0, ub::Option{<:Number} = 1.0) -> BudgetRange

Keywords correspond to the struct's fields.

## Validation

  - At least one of `lb`, `ub` must not be `nothing`.
  - `lb` and `ub` must be finite.
  - `lb <= ub` when both are provided.

# Related

  - [`BudgetCosts`](@ref)
  - [`BudgetMarketImpact`](@ref)
  - [`set_weight_constraints!`](@ref)
"""
@concrete struct BudgetRange <: AbstractBudgetEstimator
    """
    $(field_dict[:lb])
    """
    lb
    """
    $(field_dict[:ub])
    """
    ub
    function BudgetRange(lb::Option{<:Number}, ub::Option{<:Number})
        lb_flag = isnothing(lb)
        ub_flag = isnothing(ub)
        @argcheck(!(lb_flag && ub_flag),
                  ArgumentError("at least one of lb or ub must not be nothing, got lb = $lb, ub = $ub"))
        if !lb_flag
            @argcheck(isfinite(lb), IsNonFiniteError("lb must be finite, got $lb"))
        end
        if !ub_flag
            @argcheck(isfinite(ub), IsNonFiniteError("ub must be finite, got $ub"))
        end
        if !lb_flag && !ub_flag
            @argcheck(lb <= ub,
                      DomainError((lb, ub),
                                  "`BudgetRange.lb` is $lb and `ub` is $ub. A lower budget is at most its upper budget, so `lb <= ub` must hold."))
        end
        return new{typeof(lb), typeof(ub)}(lb, ub)
    end
end
function BudgetRange(; lb::Option{<:Number} = 1.0, ub::Option{<:Number} = 1.0)
    return BudgetRange(lb, ub)
end
"""
    const Num_BgtRg = Union{Number, AbstractBudgetEstimator}

Alias for a scalar budget value or budget range.

Matches either a plain number (fixed budget, e.g. `1.0`) or an [`AbstractBudgetEstimator`](@ref), such as a [`BudgetRange`](@ref) (interval budget constraint). Used for dispatch in budget constraint generation.

# Related

  - [`AbstractBudgetEstimator`](@ref)
  - [`BudgetRange`](@ref)
  - [`set_long_short_budget_constraints!`](@ref)
"""
const Num_BgtRg = Union{Number, AbstractBudgetEstimator}
"""
    set_budget_constraints!(model::JuMP.Model, ::Nothing, w::VecNum; prefix::Symbol = Symbol(""))
    set_budget_constraints!(model::JuMP.Model, val::Number, w::VecNum; prefix::Symbol = Symbol(""))
    set_budget_constraints!(model::JuMP.Model, bgt::BudgetRange, w::VecNum; prefix::Symbol = Symbol(""))
    set_budget_constraints!(model::JuMP.Model, bgt::BudgetCosts, w::VecNum; prefix::Symbol = Symbol(""))
    set_budget_constraints!(model::JuMP.Model, bgt::BudgetMarketImpact, w::VecNum; prefix::Symbol = Symbol(""))

Add budget constraints to the JuMP optimisation model.

The method on `nothing` adds no row. The other methods add the portfolio budget constraint that the type of the budget states. Any other type or arity is a `MethodError`.

A number and a [`BudgetRange`](@ref) register their rows under `prefix`, the namespace of the block whose owner states the budget. A budget that pays costs registers its trade variables, its cost expression and its rows in the shared Model State, because they measure the trade of the one weight vector. The rows are `wp_ub` and `wn_ub`, the bounds of the trades ([`set_trade_bound_constraints!`](@ref)), `cost_bgt_trade`, the trade of the weights from the reference, and for [`BudgetMarketImpact`](@ref) the power cones `wip_pcone` and `win_pcone`. So it goes on the first block of a model, the block of its owner, and refuses a non-empty `prefix`.

# Mathematical definition

Fixed / range:

```math
\\begin{align}
k \\cdot \\mathrm{lb} &\\leq \\sum_i w_i \\leq k \\cdot \\mathrm{ub}\\,.
\\end{align}
```

Where:

  - $(math_dict[:w_port])
  - $(math_dict[:k_budget])
  - ``\\mathrm{lb}``, ``\\mathrm{ub}``: Lower and upper budget bounds.

Linear cost budget ([`BudgetCosts`](@ref)):

```math
\\begin{align}
\\sum_i w_i + \\boldsymbol{v}_p^\\intercal \\boldsymbol{w}_p + \\boldsymbol{v}_n^\\intercal \\boldsymbol{w}_n + k\\,c \\in [k\\,\\mathrm{lb},\\; k\\,\\mathrm{ub}]\\,.
\\end{align}
```

Where:

  - $(math_dict[:w_port])
  - $(math_dict[:k_budget])
  - ``\\boldsymbol{w}_p``, ``\\boldsymbol{w}_n``: Positive and negative weight increments.
  - ``\\boldsymbol{v}_p``, ``\\boldsymbol{v}_n``: Cost coefficient vectors for positive and negative changes.
  - ``c``: The `exit_cost` of the budget, the cost of the sale of the assets that a cut took out of the universe.
  - ``\\mathrm{lb}``, ``\\mathrm{ub}``: Lower and upper budget bounds.

Power-law market-impact budget ([`BudgetMarketImpact`](@ref)):

```math
\\begin{align}
\\sum_i w_i + \\boldsymbol{v}_p^\\intercal \\boldsymbol{w}_p^{1/\\beta} + \\boldsymbol{v}_n^\\intercal \\boldsymbol{w}_n^{1/\\beta} + k\\,c \\in [k\\,\\mathrm{lb},\\; k\\,\\mathrm{ub}]\\,.
\\end{align}
```

Where:

  - $(math_dict[:w_port])
  - $(math_dict[:k_budget])
  - ``\\boldsymbol{w}_p``, ``\\boldsymbol{w}_n``: Positive and negative weight increments.
  - ``\\boldsymbol{v}_p``, ``\\boldsymbol{v}_n``: Market-impact cost coefficient vectors.
  - ``\\beta \\in (0, 1)``: Reciprocal of the market impact exponent, so the realised power law is ``1/\\beta``.
  - ``c``: The `exit_cost` of the budget, as above.
  - ``\\mathrm{lb}``, ``\\mathrm{ub}``: Lower and upper budget bounds.

The power is raised through a three-dimensional power cone, one per asset per sign, so the
model stays convex. [`BudgetMarketImpact`](@ref) states the full system.

# Arguments

  - $(arg_dict[:model])
  - `val::Number`: Fixed budget scalar.
  - `bgt`: Budget constraint specification ([`BudgetRange`](@ref), [`BudgetCosts`](@ref), or [`BudgetMarketImpact`](@ref)), or `nothing` for no budget.
  - `w`: Portfolio weight vector.
  - $(arg_dict[:prefix_kw])

# Validation

  - A [`BudgetCosts`](@ref) or a [`BudgetMarketImpact`](@ref) under a non-empty `prefix`. An `ArgumentError` is thrown.

# Returns

  - `nothing`.

# Related

  - [`BudgetRange`](@ref)
  - [`BudgetCosts`](@ref)
  - [`BudgetMarketImpact`](@ref)
  - [`set_weight_constraints!`](@ref)
"""
function set_budget_constraints!(::JuMP.Model, ::Nothing, ::VecNum;
                                 prefix::Symbol = Symbol(""))
    return nothing
end
"""
$(DocStringExtensions.TYPEDEF)

Charges the portfolio budget for transaction costs that grow linearly with the traded volume.

Models the cost of the bid-ask spread, of slippage, of a borrowing charge, or of a management
fee. The cost is charged **against the budget**: the weights and their costs together must not
exceed `bgt`, so a portfolio that trades more may hold less. The part of the budget that the
weights and their costs do not use is cash.

The rows are Equations 1 to 3 of [pogue1969](@cite) with one linear segment on each side of the trade. Exhibit 3 of that work charges the cost against the cash of the revised portfolio, as the first row charges it against the budget.

**The budget row is a ceiling, not an equality.** Equation 2.6 of [boyd2017](@cite) states the self-financing condition as an equality, and Section 4.7 of that work relaxes it to an inequality, because the equality is not convex. Equation 9.15 of [cajas2025](@cite) and Equation 6.2 of [mosek2023c](@cite) keep the equality on the two parts of the trade, and Section 6.1 of [mosek2023c](@cite) states that the equality keeps one of the two parts at zero. It does not: nothing makes ``\\boldsymbol{w}_p`` and ``\\boldsymbol{w}_n`` complementary, so the equality charges a cost for a buy and a sale of one asset together, and so holds cash that it reports as cost. The ceiling admits exactly the weights whose cost fits the budget, at every solution of a convex programme. A floor on the weights and their costs is not convex either, so the floor of a [`BudgetRange`](@ref) bounds the invested weights alone.

**`xbgt = true` pins the budget exactly**, as the `xbgt` of [`JuMPOptimiser`](@ref) pins the long and short parts. One binary for each asset keeps the buy or the sale of the asset at zero, so the charge is the cost of the trade, and a floor that holds the cost is exact. A scalar `bgt` then pins `sum(w)` plus the cost, and the floor of a [`BudgetRange`](@ref) holds the cost. [`set_cost_budget_mip_constraints!`](@ref) writes these rows, and the problem needs a mixed-integer solver. [`BudgetMarketImpact`](@ref) has no such option.

The budget also pays for a sale that the optimiser does not choose. A selection step of a [`Pipeline`](@ref) or the Investable Mask can take a held asset out of the universe. The view at that cut writes the cost of the sale into `exit_cost`, at the rates of this budget. The same trade then needs the same cash, whoever makes it. A delisted asset pays nothing, because nobody can trade it.

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{1}^\\intercal \\boldsymbol{w} + \\boldsymbol{v}_p^\\intercal \\boldsymbol{w}_p + \\boldsymbol{v}_n^\\intercal \\boldsymbol{w}_n + k\\,c &\\leq k\\,\\mathrm{ub}\\,, \\\\
\\boldsymbol{1}^\\intercal \\boldsymbol{w} &\\geq k\\,\\mathrm{lb}\\,, \\\\
\\boldsymbol{w} - k\\,\\boldsymbol{w}_0 &= \\boldsymbol{w}_p - \\boldsymbol{w}_n\\,, \\\\
\\boldsymbol{w}_p &\\leq k\\,\\boldsymbol{u}_p\\,, \\\\
\\boldsymbol{w}_n &\\leq k\\,\\boldsymbol{u}_n\\,, \\\\
\\boldsymbol{w}_p,\\; \\boldsymbol{w}_n &\\geq \\boldsymbol{0}\\,.
\\end{align}
```

Where:

  - $(math_dict[:w_port])
  - $(math_dict[:k_budget])
  - ``\\boldsymbol{w}_0``: Reference portfolio the trade starts from (`w`). [`factory`](@ref factory(bgt::BudgetCosts, w::VecNum)) replaces it with the weights of the previous fold or step, unless `fixed` is `true`.
  - ``\\boldsymbol{w}_p``, ``\\boldsymbol{w}_n``: Positive and negative weight increments.
  - ``\\boldsymbol{v}_p``, ``\\boldsymbol{v}_n``: Cost coefficient vectors for positive and negative changes.
  - ``\\boldsymbol{u}_p``, ``\\boldsymbol{u}_n``: Upper limits on the positive and negative increments. An entry `Inf` gives its increment no limit, see [`set_trade_bound_constraints!`](@ref).
  - ``c``: The cost of the sale of each held asset that left the universe, `exit_cost`. [`budget_exit_cost`](@ref) gives it, and it is zero when no such asset was sold.
  - ``\\mathrm{ub}``: Ceiling of the weights and their costs. A scalar `bgt` gives it, and a [`BudgetRange`](@ref) gives its `ub`. A `ub` of `nothing` writes no ceiling.
  - ``\\mathrm{lb}``: Floor of the invested weights, the `lb` of a [`BudgetRange`](@ref). A scalar `bgt`, and a `lb` of `nothing`, write no floor.

The rows above are those of `xbgt = false`. With `xbgt = true`, the floor holds the cost, ``\\boldsymbol{1}^\\intercal \\boldsymbol{w} + \\boldsymbol{v}_p^\\intercal \\boldsymbol{w}_p + \\boldsymbol{v}_n^\\intercal \\boldsymbol{w}_n + k\\,c \\geq k\\,\\mathrm{lb}``, a scalar `bgt` is also its ``\\mathrm{lb}``, and [`set_cost_budget_mip_constraints!`](@ref) states the complementarity rows.

Every row is homogeneous in ``(\\boldsymbol{w}, k)``. Under [`MaximumRatio`](@ref), the start portfolio ``\\boldsymbol{w}_0``, the caps and the budget therefore scale with ``k``, and the weights do not depend on `ohf` while the ceiling binds. Where it does not bind, `ohf` sets the share of cash, see the warning below. Every other objective fixes ``k = 1``.

A `bgt = 1.0` and a [`MaximumReturn`](@ref) objective meet the ceiling to **1.5e-8** on a
five-asset sample with a positive mean: `sum(w) + 0.01 * sum(abs.(w - w0))` lands on
**0.9999999851855913**.

!!! warning

    The programme holds cash wherever cash serves the objective better than an asset, and the
    ceiling alone does not stop it. Under [`MinimumRisk`](@ref), a scalar `bgt` sells the book to
    cash: on the sample above, minimising the variance gives `sum(w) = 0.0045`. Give a floor on
    the invested weights to bound the cash: `bgt = BudgetRange(; lb = 0.95, ub = 1.0)` gives
    `sum(w) = 0.95` on the same sample. Or write `xbgt = true` to hold no cash, under a
    mixed-integer solver. Under [`MaximumRatio`](@ref) with `rf = 0`, cash does
    not change the ratio, so the share of cash is not unique and `ohf` sets it: on the same
    sample the ratio agrees to 1e-6 from `ohf = 1e-3` to `ohf = 0.3`, and `sum(w)` plus the
    cost is 0.70 at `ohf = 1e-3`, 0.71 at the default and 0.95 at `ohf = 0.3`. A positive `rf`
    makes cash lower the ratio, so the ceiling binds.

!!! note

    Where the ceiling does not bind, ``\\boldsymbol{w}_p`` and ``\\boldsymbol{w}_n`` can both be
    positive. The weights stay exact, but the value of `cost_bgt_expr` can then exceed the cost
    of the trade. Compute the cost from the weights.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    BudgetCosts(;
        bgt::Num_BgtRg = 1.0,
        w::VecNum,
        vp::Num_VecNum = 1.0,
        vn::Num_VecNum = 1.0,
        up::Num_VecNum = 1.0,
        un::Num_VecNum = 1.0,
        fixed::Bool = false,
        xbgt::Bool = false,
        exit_cost::Number = zero(eltype(w))
    ) -> BudgetCosts

Keywords correspond to the struct's fields.

## Validation

  - If `bgt` is a number, it is finite, `IsNonFiniteError` otherwise. A [`BudgetRange`](@ref) checks its own bounds.
  - `!isempty(w)`.
  - If `vp` is a vector: `!isempty(vp)` and all elements `>= 0`. If scalar: `>= 0`.
  - If `vn` is a vector: `!isempty(vn)` and all elements `>= 0`. If scalar: `>= 0`.
  - If `up` is a vector: `!isempty(up)` and all elements `>= 0`. If scalar: `>= 0`.
  - If `un` is a vector: `!isempty(un)` and all elements `>= 0`. If scalar: `>= 0`.
  - If `xbgt` is `true`: each entry of `up` and of `un` is finite. A `DomainError` is thrown otherwise.
  - `exit_cost` is finite and `>= 0`.

## View parameters

[`port_opt_view`](@ref) takes the view of these `@vprop` fields at the selected indices:

  - `w`: Sliced to the selected indices through [`port_opt_view`](@ref).
  - `vp`: Sliced to the selected indices through [`port_opt_view`](@ref).
  - `vn`: Sliced to the selected indices through [`port_opt_view`](@ref).
  - `up`: Sliced to the selected indices through [`port_opt_view`](@ref).
  - `un`: Sliced to the selected indices through [`port_opt_view`](@ref).

At an [`InvestableIndex`](@ref) or a [`SurvivorIndex`](@ref), the view also adds the cost of the sale of the other assets to `exit_cost`, see [`budget_exit_cost`](@ref). Every other view keeps `exit_cost`.

# Related

  - [`BudgetRange`](@ref)
  - [`BudgetMarketImpact`](@ref)
  - [`port_opt_view`](@ref)
  - [`set_budget_constraints!`](@ref)
  - [`set_cost_budget_constraints!`](@ref)

# References

  - $(ref_dict[:pogue1969]) Pages 11 and 12, Equations 1 to 3, and page 29, Exhibit 3.
  - $(ref_dict[:boyd2017]) Section 2.5, Equation 2.6, and Section 4.7.
  - $(ref_dict[:cajas2025]) Section 9.1, Equations 9.14 and 9.15, and Listing 9.8.
  - $(ref_dict[:mosek2023c]) Section 6.1, Equation 6.2.
"""
@propagatable @concrete struct BudgetCosts <: AbstractBudgetCostEstimator
    """
    $(field_dict[:bgt_cost_target])
    """
    bgt
    """
    $(field_dict[:pw])
    """
    @vprop w
    """
    $(field_dict[:vp_cost])
    """
    @vprop vp
    """
    $(field_dict[:vn_cost])
    """
    @vprop vn
    """
    $(field_dict[:up_cost])
    """
    @vprop up
    """
    $(field_dict[:un_cost])
    """
    @vprop un
    """
    $(field_dict[:fixed])
    """
    fixed
    """
    $(field_dict[:xbgt_cost])
    """
    xbgt
    """
    $(field_dict[:exit_cost])
    """
    exit_cost
    function BudgetCosts(bgt::Num_BgtRg, w::VecNum, vp::Num_VecNum, vn::Num_VecNum,
                         up::Num_VecNum, un::Num_VecNum, fixed::Bool, xbgt::Bool,
                         exit_cost::Number = zero(eltype(w)))
        if isa(bgt, Number)
            @argcheck(isfinite(bgt), IsNonFiniteError("bgt must be finite, got $bgt"))
        end
        @argcheck(!isempty(w), IsEmptyError("w cannot be empty"))
        assert_nonempty(vp, :vp)
        assert_nonneg(vp, :vp)
        assert_nonempty(vn, :vn)
        assert_nonneg(vn, :vn)
        assert_nonempty(up, :up)
        assert_nonneg(up, :up)
        assert_nonempty(un, :un)
        assert_nonneg(un, :un)
        if xbgt
            @argcheck(all(isfinite, up) && all(isfinite, un),
                      DomainError((up, un),
                                  "xbgt = true gates the buy and the sale of each asset with a binary variable, and the row of each gate needs a finite bound of the trade. Give finite up and un, or set xbgt = false"))
        end
        assert_nonempty_nonneg_finite_val(exit_cost, :exit_cost)
        return new{typeof(bgt), typeof(w), typeof(vp), typeof(vn), typeof(up), typeof(un),
                   typeof(fixed), typeof(xbgt), typeof(exit_cost)}(bgt, w, vp, vn, up, un,
                                                                   fixed, xbgt, exit_cost)
    end
end
function BudgetCosts(; bgt::Num_BgtRg = 1.0, w::VecNum, vp::Num_VecNum = 1.0,
                     vn::Num_VecNum = 1.0, up::Num_VecNum = 1.0, un::Num_VecNum = 1.0,
                     fixed::Bool = false, xbgt::Bool = false,
                     exit_cost::Number = zero(eltype(w)))
    return BudgetCosts(bgt, w, vp, vn, up, un, fixed, xbgt, exit_cost)
end
"""
$(DocStringExtensions.TYPEDEF)

Charges the portfolio budget and the return for market impact costs that follow an empirical power law.

Extends [`BudgetCosts`](@ref) with a power cone, so the charge grows as the traded volume
raised to ``1/\\mathrm{beta}``. Unlike a linear cost, the charge is **also subtracted from the
return expression** of every term whose `settings.mic` is `true`.

Section 6.3 of [mosek2023c](@cite) states this cost, charges it against the budget, and writes it as a power cone. That work names page 452 of [grinoldkahn1999](@cite) as the source of the power law. No copy of that work was found. [cajas2025](@cite) splits the trade into its two signs, as the rows below do.

**The budget row is a ceiling, as for [`BudgetCosts`](@ref).** Section 6.3 of [mosek2023c](@cite) states that its equality lets the solver treat the charge as a riskless asset and throw money away, and it adds a risk-free security to stop that. A ceiling is that security at a zero rate: the part of the budget that the weights and their costs do not use is cash. Section 4.7 of [boyd2017](@cite) relaxes the self-financing equality to the same inequality. The floor of a [`BudgetRange`](@ref) bounds the invested weights alone.

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{1}^\\intercal \\boldsymbol{w} + \\boldsymbol{v}_p^\\intercal \\boldsymbol{\\iota}_p + \\boldsymbol{v}_n^\\intercal \\boldsymbol{\\iota}_n + k\\,c &\\leq k\\,\\mathrm{ub}\\,, \\\\
\\boldsymbol{1}^\\intercal \\boldsymbol{w} &\\geq k\\,\\mathrm{lb}\\,, \\\\
(\\iota_{p,i},\\; k,\\; w_{p,i}) &\\in \\mathcal{K}_{\\mathrm{pow}}^\\beta \\quad \\forall i = 1,\\dots,N\\,, \\\\
(\\iota_{n,i},\\; k,\\; w_{n,i}) &\\in \\mathcal{K}_{\\mathrm{pow}}^\\beta \\quad \\forall i = 1,\\dots,N\\,, \\\\
\\boldsymbol{w} - k\\,\\boldsymbol{w}_0 &= \\boldsymbol{w}_p - \\boldsymbol{w}_n\\,, \\\\
\\boldsymbol{w}_p &\\leq k\\,\\boldsymbol{u}_p\\,, \\\\
\\boldsymbol{w}_n &\\leq k\\,\\boldsymbol{u}_n\\,, \\\\
\\boldsymbol{w}_p,\\; \\boldsymbol{w}_n &\\geq \\boldsymbol{0}\\,.
\\end{align}
```

Where:

  - $(math_dict[:w_port])
  - $(math_dict[:k_budget])
  - $(math_dict[:N])
  - ``\\boldsymbol{w}_0``: Reference portfolio the trade starts from (`w`). [`factory`](@ref factory(bgt::BudgetCosts, w::VecNum)) replaces it with the weights of the previous fold or step, unless `fixed` is `true`.
  - ``\\boldsymbol{w}_p``, ``\\boldsymbol{w}_n``: Positive and negative weight increments.
  - ``\\boldsymbol{\\iota}_p``, ``\\boldsymbol{\\iota}_n``: Auxiliary variables the power cone bounds below by ``w_p^{1/\\beta}`` and ``w_n^{1/\\beta}``.
  - ``\\boldsymbol{v}_p``, ``\\boldsymbol{v}_n``: Market impact cost coefficients for positive and negative trades.
  - ``\\boldsymbol{u}_p``, ``\\boldsymbol{u}_n``: Upper limits on the positive and negative increments. An entry `Inf` gives its increment no limit, see [`set_trade_bound_constraints!`](@ref).
  - ``\\mathcal{K}_{\\mathrm{pow}}^\\beta``: Three-dimensional power cone of exponent ``\\beta``.
  - ``c``: The cost of the sale of each held asset that left the universe, `exit_cost`. [`budget_exit_cost`](@ref) gives it, and it is zero when no such asset was sold.
  - ``\\mathrm{ub}``: Ceiling of the weights and their costs. A scalar `bgt` gives it, and a [`BudgetRange`](@ref) gives its `ub`. A `ub` of `nothing` writes no ceiling.
  - ``\\mathrm{lb}``: Floor of the invested weights, the `lb` of a [`BudgetRange`](@ref). A scalar `bgt`, and a `lb` of `nothing`, write no floor.

Every row is homogeneous in ``(\\boldsymbol{w}, k)``. Under [`MaximumRatio`](@ref), the start portfolio ``\\boldsymbol{w}_0``, the caps and the budget therefore scale with ``k``, and the weights do not depend on `ohf`. Every other objective fixes ``k = 1``.

!!! note

    **`beta` is the reciprocal of the power law's exponent.** The cone gives
    ``\\iota_i \\geq w_i^{1/\\beta}``, so the default `beta = 2/3` charges the volume raised to
    **3/2**. Equation 1 of [toth2011](@cite) is the square-root law of the price impact, and
    the cost is the impact times the traded volume, so it grows as the volume raised to 3/2.
    The cone needs `0 < beta < 1`; the
    constructor refuses both endpoints, because a solver reports `SLOW_PROGRESS` on either.

A `bgt = 1.0` and a [`MaximumReturn`](@ref) objective meet the ceiling to **5.7e-8** on a
five-asset sample with a positive mean: `sum(w) + 0.01 * sum(abs.(w - w0) .^ 1.5)` lands on
**0.999999942738817**.

!!! warning

    The programme holds cash wherever cash serves the objective better than an asset, and the
    ceiling alone does not stop it. Under [`MinimumRisk`](@ref), a scalar `bgt` sells the book to
    cash: on the sample above, minimising the variance gives `sum(w) = 0.0047`. Give a floor on
    the invested weights to bound the cash, such as `bgt = BudgetRange(; lb = 0.95, ub = 1.0)`.

!!! note

    The auxiliary variables carry no upper bound, so where the ceiling does not bind they can
    exceed ``w_p^{1/\\beta}`` and ``w_n^{1/\\beta}``. The weights stay exact, but the value of
    `cost_bgt_expr`, and the return term that subtracts it, can then charge more than the trade
    costs. Compute the cost from the weights.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    BudgetMarketImpact(;
        bgt::Num_BgtRg = 1.0,
        w::VecNum,
        vp::Num_VecNum = 1.0,
        vn::Num_VecNum = 1.0,
        up::Num_VecNum = 1.0,
        un::Num_VecNum = 1.0,
        beta::Number = 2/3,
        fixed::Bool = false,
        exit_cost::Number = zero(eltype(w))
    ) -> BudgetMarketImpact

Keywords correspond to the struct's fields.

## Validation

  - If `bgt` is a number, it is finite, `IsNonFiniteError` otherwise. A [`BudgetRange`](@ref) checks its own bounds.
  - `!isempty(w)`.
  - If `vp` is a vector: `!isempty(vp)` and all elements `>= 0`. If scalar: `>= 0`.
  - If `vn` is a vector: `!isempty(vn)` and all elements `>= 0`. If scalar: `>= 0`.
  - If `up` is a vector: `!isempty(up)` and all elements `>= 0`. If scalar: `>= 0`.
  - If `un` is a vector: `!isempty(un)` and all elements `>= 0`. If scalar: `>= 0`.
  - `0 < beta < 1`.
  - `exit_cost` is finite and `>= 0`.

## View parameters

[`port_opt_view`](@ref) takes the view of these `@vprop` fields at the selected indices:

  - `w`: Sliced to the selected indices through [`port_opt_view`](@ref).
  - `vp`: Sliced to the selected indices through [`port_opt_view`](@ref).
  - `vn`: Sliced to the selected indices through [`port_opt_view`](@ref).
  - `up`: Sliced to the selected indices through [`port_opt_view`](@ref).
  - `un`: Sliced to the selected indices through [`port_opt_view`](@ref).

At an [`InvestableIndex`](@ref) or a [`SurvivorIndex`](@ref), the view also adds the cost of the sale of the other assets to `exit_cost`, see [`budget_exit_cost`](@ref). Every other view keeps `exit_cost`.

# Related

  - [`BudgetRange`](@ref)
  - [`BudgetCosts`](@ref)
  - [`port_opt_view`](@ref)
  - [`set_budget_constraints!`](@ref)
  - [`add_market_impact_cost!`](@ref)

# References

  - $(ref_dict[:mosek2023c]) Section 6.3, Equations 6.4 to 6.6. $(ref_dict[:no_original_source])
  - $(ref_dict[:grinoldkahn1999])
  - $(ref_dict[:toth2011]) Section 1, Equation 1.
  - $(ref_dict[:cajas2025]) Section 9.3, Equations 9.22 and 9.23.
  - $(ref_dict[:boyd2017]) Section 4.7.
"""
@propagatable @concrete struct BudgetMarketImpact <: AbstractBudgetCostEstimator
    """
    $(field_dict[:bgt_cost_target])
    """
    bgt
    """
    $(field_dict[:pw])
    """
    @vprop w
    """
    $(field_dict[:vp_cost])
    """
    @vprop vp
    """
    $(field_dict[:vn_cost])
    """
    @vprop vn
    """
    $(field_dict[:up_cost])
    """
    @vprop up
    """
    $(field_dict[:un_cost])
    """
    @vprop un
    """
    $(field_dict[:beta_mic])
    """
    beta
    """
    $(field_dict[:fixed])
    """
    fixed
    """
    $(field_dict[:exit_cost])
    """
    exit_cost
    function BudgetMarketImpact(bgt::Num_BgtRg, w::VecNum, vp::Num_VecNum, vn::Num_VecNum,
                                up::Num_VecNum, un::Num_VecNum, beta::Number, fixed::Bool,
                                exit_cost::Number = zero(eltype(w)))
        if isa(bgt, Number)
            @argcheck(isfinite(bgt), IsNonFiniteError("bgt must be finite, got $bgt"))
        end
        @argcheck(!isempty(w), IsEmptyError("w cannot be empty"))
        assert_nonempty(vp, :vp)
        assert_nonneg(vp, :vp)
        assert_nonempty(vn, :vn)
        assert_nonneg(vn, :vn)
        assert_nonempty(up, :up)
        assert_nonneg(up, :up)
        assert_nonempty(un, :un)
        assert_nonneg(un, :un)
        @argcheck(zero(beta) < beta < one(beta),
                  DomainError(beta,
                              "beta must satisfy 0 < beta < 1; the power cone is degenerate at both endpoints, and a solver reports SLOW_PROGRESS. The realised power law exponent is 1/beta, so beta = 2/3 charges the volume raised to 3/2"))
        assert_nonempty_nonneg_finite_val(exit_cost, :exit_cost)
        return new{typeof(bgt), typeof(w), typeof(vp), typeof(vn), typeof(up), typeof(un),
                   typeof(beta), typeof(fixed), typeof(exit_cost)}(bgt, w, vp, vn, up, un,
                                                                   beta, fixed, exit_cost)
    end
end
function BudgetMarketImpact(; bgt::Num_BgtRg = 1.0, w::VecNum, vp::Num_VecNum = 1.0,
                            vn::Num_VecNum = 1.0, up::Num_VecNum = 1.0,
                            un::Num_VecNum = 1.0, beta::Number = 2 / 3, fixed::Bool = false,
                            exit_cost::Number = zero(eltype(w)))
    return BudgetMarketImpact(bgt, w, vp, vn, up, un, beta, fixed, exit_cost)
end
"""
    factory(bgt::BudgetCosts, w::VecNum)
    factory(bgt::BudgetMarketImpact, w::VecNum)

Replace the reference portfolio of a cost budget with the weights `w`, unless its `fixed` field is `true`.

A [`BudgetCosts`](@ref) and a [`BudgetMarketImpact`](@ref) charge the cost of the move from their reference `w` against the budget. A fold of a walk-forward, or a step of an online rule, trades from the weights that it holds, and [`factory(opt::JuMPOptimiser, w::AbstractVector)`](@ref) passes these weights to the `bgt` of the optimiser. So the charged cost is the cost of the trade of the fold, as for a [`Turnover`](@ref) on `tn` or on `fees`. A `fixed` estimator keeps the reference that it was built with.

A number, a [`BudgetRange`](@ref) and `nothing` hold no reference, so they take the leaf method of [`factory`](@ref), which returns them unchanged. A [`TimeDependent`](@ref) schedule applies `factory` to each entry.

# Algorithm

 1. If `bgt.fixed` is `true`, return `bgt` unchanged.
 2. Else rebuild `bgt` through its keyword constructor with `w` as the reference portfolio. Every other field keeps its value.

# Arguments

  - `bgt`: The net budget of a [`JuMPOptimiser`](@ref).
  - `w`: The weights that the fold or the step trades from.

# Validation

  - Step 2 calls the keyword constructor, so it checks `w` as the constructor does.

# Returns

  - `bgt`: `bgt` unchanged in step 1. Else a new estimator of the same type with `w` as its reference.

# Examples

```jldoctest
julia> bgt = BudgetCosts(; w = [0.2, 0.3, 0.5], vp = 0.01, vn = 0.01);

julia> factory(bgt, [0.1, 0.4, 0.5]).w
3-element Vector{Float64}:
 0.1
 0.4
 0.5

julia> bgt = BudgetCosts(; w = [0.2, 0.3, 0.5], vp = 0.01, vn = 0.01, fixed = true);

julia> factory(bgt, [0.1, 0.4, 0.5]).w
3-element Vector{Float64}:
 0.2
 0.3
 0.5
```

# Related

  - [`BudgetCosts`](@ref)
  - [`BudgetMarketImpact`](@ref)
  - [`needs_previous_weights(bgt::AbstractBudgetCostEstimator)`](@ref)
  - [`factory(tn::TurnoverEstimator, w::VecNum)`](@ref): Reads the `fixed` flag in the same way.
"""
function factory(bgt::BudgetCosts, w::VecNum)::BudgetCosts
    return bgt.fixed ? bgt : rebuild_struct(bgt, (; w = w))
end
# `@propagatable` writes `factory(x::BudgetMarketImpact, args...)`, so this method names the
# concrete type to be the more specific one.
function factory(bgt::BudgetMarketImpact, w::VecNum)::BudgetMarketImpact
    return bgt.fixed ? bgt : rebuild_struct(bgt, (; w = w))
end
"""
    needs_previous_weights(bgt::AbstractBudgetCostEstimator) -> Bool
    needs_previous_weights(bgt::Number) -> Bool

Tell whether a net budget reads the weights of the previous fold or step.

A cost budget that is not `fixed` measures its cost from the weights that [`factory`](@ref factory(bgt::BudgetCosts, w::VecNum)) gives it, so it needs them. A `fixed` cost budget and a number need none. So a walk-forward that holds a cost budget that is not `fixed` runs its folds in order, as one that holds a [`Turnover`](@ref) does.

# Algorithm

 1. On an [`AbstractBudgetCostEstimator`](@ref), return `!bgt.fixed`.
 2. On a number, return `false`.

# Arguments

  - `bgt`: The net budget of a [`JuMPOptimiser`](@ref).

# Returns

  - `Bool`: `true` if `bgt` needs the previous weights, else `false`.

# Related

  - [`factory(bgt::BudgetCosts, w::VecNum)`](@ref)
  - [`needs_previous_weights(tn::TnE_Tn)`](@ref): Reads the same `fixed` flag.
"""
function needs_previous_weights(bgt::AbstractBudgetCostEstimator)::Bool
    return !bgt.fixed
end
function needs_previous_weights(::Number)::Bool
    return false
end
function set_budget_constraints!(model::JuMP.Model, val::Number, w::VecNum;
                                 prefix::Symbol = Symbol(""))
    budget_row!(model, prefix, :bgt, val, ==, w)
    return nothing
end
function set_budget_constraints!(model::JuMP.Model, bgt::BudgetRange, w::VecNum;
                                 prefix::Symbol = Symbol(""))
    budget_row!(model, prefix, :bgt_lb, bgt.lb, >=, w)
    budget_row!(model, prefix, :bgt_ub, bgt.ub, <=, w)
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Check that a budget that pays costs goes on the first block of a model.

A [`BudgetCosts`](@ref) or a [`BudgetMarketImpact`](@ref) registers the trade variables `wp` and `wn` and the expression `cost_bgt_expr` in the shared Model State, so a second one in the same model collides with the first. The net budget belongs to the owner of the model, whose block is the first, under the empty prefix.

# Arguments

  - `bgt`: The budget that pays costs.
  - `prefix`: The Model State namespace of the block.

# Validation

  - `prefix` is empty. An `ArgumentError` is thrown otherwise.

# Returns

  - `nothing`.

# Related

  - [`set_budget_constraints!`](@ref)
  - [`set_block_constraints!`](@ref)
"""
function assert_cost_budget_prefix(bgt::AbstractBudgetCostEstimator,
                                   prefix::Symbol)::Nothing
    @argcheck(prefix == Symbol(""),
              ArgumentError("a `$(nameof(typeof(bgt)))` net budget registers its trade variables in the shared Model State, so it goes on the first block of a model, the block of its owner. The block under the prefix `$prefix` must take `bgt = nothing`."))
    return nothing
end
"""
    set_long_short_budget_constraints!(model::JuMP.Model, bgt::Option{<:Num_BgtRg}, sbgt::Option{<:Num_BgtRg}; prefix::Symbol = Symbol(""))
    set_long_short_budget_constraints!(model::JuMP.Model, bgt::Option{<:AbstractBudgetCostEstimator}, ::Nothing; prefix::Symbol = Symbol(""))

Set budget constraints for long and short portfolio positions in the JuMP model.

One method for each pair of a net budget `bgt` and a short budget `sbgt`, a number or a [`BudgetRange`](@ref), with `nothing` in at most one slot. The rows go under `prefix`, the namespace of the block, and they read the parts that [`weight_parts!`](@ref) gives the block. The net budget is the budget of the owner of the block, so the block of a set passes `nothing`.

The method with no short budget and no net budget, or with an [`AbstractBudgetCostEstimator`](@ref) net budget, adds no row. A cost budget forbids a short budget, so it never meets one here. Any other type or arity is a `MethodError`.

# Arguments

  - $(arg_dict[:model])
  - `bgt`: The net budget, or `nothing`.
  - `sbgt`: The short budget, or `nothing`.
  - $(arg_dict[:prefix_kw])

# Returns

  - `nothing`.

# Related

  - [`BudgetRange`](@ref)
  - [`set_cost_budget_constraints!`](@ref)
  - [`weight_parts!`](@ref)
"""
function set_long_short_budget_constraints!(::JuMP.Model,
                                            ::Option{<:AbstractBudgetCostEstimator},
                                            ::Nothing; prefix::Symbol = Symbol(""))
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Assert that a gross budget is admissible alongside the net and short budgets.

`bgt` and `sbgt` constrain the net and gross exposures only *together*. When both are numbers, the long budget is `sum(lw) == bgt + sbgt` and the short budget is `sum(sw) == sbgt`, so the gross budget `sum(lw) + sum(sw)` is `bgt + 2 * sbgt`, the row that `gbgt` writes. The realised gross exposure `norm(w, 1)` equals it when `xbgt` is `true`, and it can be smaller when `xbgt` is `false`. `gbgt` exists for the combination they cannot reach — gross pinned with net free — so it is rejected when they already determine the gross exposure, and when the weight bounds forbid short positions (whereupon gross and net coincide and `bgt` already owns the constraint). A gross budget whose upper end lies below the magnitude of the net budget is rejected too, see [`assert_gross_budget_reaches_net`](@ref).

Only the statically-decidable contradictions are caught. Ranges may still conflict at solve time, surfacing as infeasibility, and a [`WeightBoundsEstimator`](@ref) is not resolved until then. [`TimeDependent`](@ref) schedules are reached through [`assert_time_dependent_substitution`](@ref).

A [`ProgrammeAllocationSet`](@ref) and the held optimiser of a [`FollowTheLeader`](@ref) rule pass `bgt = 1`, the budget of one that the online head owns.

# Related

  - [`JuMPOptimiser`](@ref)
  - [`set_gross_budget_constraints!`](@ref)
  - [`set_long_short_budget_constraints!`](@ref)
  - [`gross_budget_bounds_msg`](@ref)
  - [`assert_gross_budget_reaches_net`](@ref)
"""
function assert_gross_budget_admissible(bgt, sbgt, gbgt, wb)::Nothing
    @argcheck(!(isa(bgt, Number) && isa(sbgt, Number)),
              ArgumentError("gross budget (gbgt) is over-determined: net budget (bgt = $bgt) and short budget (sbgt = $sbgt) already pin the gross budget at bgt + 2 * sbgt = $(bgt + 2 * sbgt). Give at most two of bgt, sbgt and gbgt. gbgt exists for the case that bgt and sbgt cannot express, a pinned gross budget with a free net exposure (bgt = nothing)."))
    if isa(wb, WeightBounds)
        @argcheck(w_neg_flag(wb.lb) || w_neg_flag(wb.ub),
                  ArgumentError(gross_budget_bounds_msg(wb.lb, wb.ub)))
    end
    assert_gross_budget_reaches_net(bgt, gbgt)
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Assert that the gross budget `gbgt` can reach the magnitude of the net budget `bgt`.

The gross row reads the long and short parts of the weights, and each part bounds its side of the weight, `lw_i >= max(w_i, 0)` and `sw_i >= max(-w_i, 0)`. This holds under both decomposition contracts. So the gross exposure is at least the magnitude of the net exposure, and a gross budget whose upper end lies below the least magnitude that the net budget admits leaves no feasible weights. The bound holds at every `k`, because both rows scale with it.

# Mathematical definition

```math
\\begin{align}
\\sum_i lw_i + \\sum_i sw_i &\\geq \\sum_i \\lvert w_i \\rvert \\geq \\Bigl\\lvert \\sum_i w_i \\Bigr\\rvert\\,.
\\end{align}
```

Where:

  - ``lw_i``, ``sw_i``: The long and short parts of weight ``i``.
  - $(math_dict[:w_port])

# Validation

  - The upper end of `gbgt` is non-negative. An `ArgumentError` is thrown otherwise.
  - The upper end of `gbgt` is at least [`net_budget_floor`](@ref) of `bgt`. An `ArgumentError` is thrown otherwise.

A `gbgt` with no upper end, a `bgt` whose interval holds zero, `nothing`, an [`AbstractBudgetCostEstimator`](@ref) and a [`TimeDependent`](@ref) schedule state no static floor or ceiling, so they pass.

# Related

  - [`assert_gross_budget_admissible`](@ref)
  - [`net_budget_floor`](@ref)
  - [`set_gross_budget_constraints!`](@ref)
"""
function assert_gross_budget_reaches_net(bgt, gbgt)::Nothing
    hi = gross_budget_ceiling(gbgt)
    if isnothing(hi)
        return nothing
    end
    @argcheck(zero(hi) <= hi,
              ArgumentError("gross budget (gbgt) has the upper end $hi, below zero: the gross exposure sum(lw) + sum(sw) is at least norm(w, 1), so it is never negative."))
    lo = net_budget_floor(bgt)
    if !isnothing(lo)
        @argcheck(lo <= hi,
                  ArgumentError("gross budget (gbgt) has the upper end $hi, below $lo, the least magnitude of the net budget (bgt = $bgt): the gross exposure sum(lw) + sum(sw) is at least norm(w, 1), which is at least abs(sum(w)), so no weights meet both budgets. Raise gbgt to at least $lo, or let bgt admit a smaller magnitude."))
    end
    return nothing
end
"""
    net_budget_floor(bgt::Number)
    net_budget_floor(bgt::BudgetRange)
    net_budget_floor(bgt::Option{<:UnresolvedValue})

Returns the least magnitude `abs(sum(w))` that the net budget `bgt` admits, or `nothing` when it states no positive floor.

A number admits its own magnitude. A [`BudgetRange`](@ref) admits the distance from zero to its interval: its lower bound when that is positive, the negative of its upper bound when that is negative, and no floor when the interval holds zero. `nothing`, an [`AbstractBudgetCostEstimator`](@ref) and a [`TimeDependent`](@ref) schedule are the other values that reach it, and they state no floor. Any other type is a `MethodError`.

# Related

  - [`assert_gross_budget_reaches_net`](@ref)
"""
function net_budget_floor(bgt::Number)
    return abs(bgt)
end
function net_budget_floor(bgt::BudgetRange)
    lb = bgt.lb
    ub = bgt.ub
    return if !isnothing(lb) && lb > zero(lb)
        lb
    elseif !isnothing(ub) && ub < zero(ub)
        -ub
    else
        nothing
    end
end
function net_budget_floor(::Option{<:UnresolvedValue})
    return nothing
end
"""
    gross_budget_ceiling(gbgt::Number)
    gross_budget_ceiling(gbgt::BudgetRange)
    gross_budget_ceiling(gbgt::Option{<:UnresolvedValue})

Returns the upper end of the gross budget `gbgt`, or `nothing` when it states none.

A number is its own upper end, and a [`BudgetRange`](@ref) has its `ub`. `nothing`, an [`AbstractBudgetCostEstimator`](@ref) and a [`TimeDependent`](@ref) schedule are the other values that reach it, and they state none. Any other type is a `MethodError`.

# Related

  - [`assert_gross_budget_reaches_net`](@ref)
"""
function gross_budget_ceiling(gbgt::Number)
    return gbgt
end
function gross_budget_ceiling(gbgt::BudgetRange)
    return gbgt.ub
end
function gross_budget_ceiling(::Option{<:UnresolvedValue})
    return nothing
end
# No gross budget, or a schedule that `assert_time_dependent_substitution` reaches, has
# nothing to assert here.
function assert_gross_budget_admissible(::Any, ::Any, ::Union{Nothing, TimeDependent},
                                        ::Any)::Nothing
    return nothing
end
"""
    set_gross_budget_constraints!(model::JuMP.Model, gbgt::Option{<:Num_BgtRg}; prefix::Symbol = Symbol(""))

Constrain the gross exposure (leverage) `sum(lw) + sum(sw)`, independently of the net exposure.

A number pins it; a [`BudgetRange`](@ref) bounds it on either side, and `nothing` adds no row. Any other type or arity is a `MethodError`. Whether the constraint pins the *realised* gross exposure `norm(w, 1)` or merely bounds it depends on `xbgt` — see [`short_mip_threshold_constraints`](@ref). The rows go under `prefix`, the namespace of the block, and they read the parts that [`weight_parts!`](@ref) gives the block.

# Arguments

  - `model::JuMP.Model`: JuMP optimisation model.
  - `gbgt`: Gross budget specification, or `nothing` for no constraint.
  - $(arg_dict[:prefix_kw])

# Returns

  - `nothing`.

# Related

  - [`JuMPOptimiser`](@ref)
  - [`assert_gross_budget_admissible`](@ref)
  - [`set_long_short_budget_constraints!`](@ref)
"""
function set_gross_budget_constraints!(::JuMP.Model, ::Nothing; prefix::Symbol = Symbol(""))
    return nothing
end
function set_gross_budget_constraints!(model::JuMP.Model, gbgt::Number;
                                       prefix::Symbol = Symbol(""))
    lw, sw = weight_parts!(model, prefix)
    budget_row!(model, prefix, :gbgt, gbgt, ==, lw, sw)
    return nothing
end
function set_gross_budget_constraints!(model::JuMP.Model, gbgt::BudgetRange;
                                       prefix::Symbol = Symbol(""))
    lw, sw = weight_parts!(model, prefix)
    budget_row!(model, prefix, :gbgt_lb, gbgt.lb, >=, lw, sw)
    budget_row!(model, prefix, :gbgt_ub, gbgt.ub, <=, lw, sw)
    return nothing
end
function set_long_short_budget_constraints!(model::JuMP.Model, bgt::Number, ::Nothing;
                                            prefix::Symbol = Symbol(""))
    lw, _ = weight_parts!(model, prefix)
    budget_row!(model, prefix, :lbgt, bgt, ==, lw)
    return nothing
end
function set_long_short_budget_constraints!(model::JuMP.Model, ::Nothing, sbgt::Number;
                                            prefix::Symbol = Symbol(""))
    _, sw = weight_parts!(model, prefix)
    budget_row!(model, prefix, :sbgt, sbgt, ==, sw)
    return nothing
end
function set_long_short_budget_constraints!(model::JuMP.Model, bgt::Number, sbgt::Number;
                                            prefix::Symbol = Symbol(""))
    lw, sw = weight_parts!(model, prefix)
    budget_row!(model, prefix, :lbgt, bgt + sbgt, ==, lw)
    budget_row!(model, prefix, :sbgt, sbgt, ==, sw)
    return nothing
end
function set_long_short_budget_constraints!(model::JuMP.Model, bgt::BudgetRange, ::Nothing;
                                            prefix::Symbol = Symbol(""))
    lw, _ = weight_parts!(model, prefix)
    budget_row!(model, prefix, :lbgt_lb, bgt.lb, >=, lw)
    budget_row!(model, prefix, :lbgt_ub, bgt.ub, <=, lw)
    return nothing
end
function set_long_short_budget_constraints!(model::JuMP.Model, ::Nothing, sbgt::BudgetRange;
                                            prefix::Symbol = Symbol(""))
    _, sw = weight_parts!(model, prefix)
    budget_row!(model, prefix, :sbgt_lb, sbgt.lb, >=, sw)
    budget_row!(model, prefix, :sbgt_ub, sbgt.ub, <=, sw)
    return nothing
end
function set_long_short_budget_constraints!(model::JuMP.Model, bgt::BudgetRange,
                                            sbgt::Number; prefix::Symbol = Symbol(""))
    lw, sw = weight_parts!(model, prefix)
    budget_row!(model, prefix, :lbgt_lb, offset_bound(bgt.lb, sbgt), >=, lw)
    budget_row!(model, prefix, :lbgt_ub, offset_bound(bgt.ub, sbgt), <=, lw)
    budget_row!(model, prefix, :sbgt, sbgt, ==, sw)
    return nothing
end
function set_long_short_budget_constraints!(model::JuMP.Model, bgt::Number,
                                            sbgt::BudgetRange; prefix::Symbol = Symbol(""))
    lw, sw = weight_parts!(model, prefix)
    budget_row!(model, prefix, :lbgt_lb, offset_bound(bgt, sbgt.lb), >=, lw)
    budget_row!(model, prefix, :sbgt_lb, sbgt.lb, >=, sw)
    budget_row!(model, prefix, :lbgt_ub, offset_bound(bgt, sbgt.ub), <=, lw)
    budget_row!(model, prefix, :sbgt_ub, sbgt.ub, <=, sw)
    return nothing
end
function set_long_short_budget_constraints!(model::JuMP.Model, bgt::BudgetRange,
                                            sbgt::BudgetRange; prefix::Symbol = Symbol(""))
    lw, sw = weight_parts!(model, prefix)
    # A bound of the long part needs the bound of the net budget and the bound of the short
    # budget on the same side.
    budget_row!(model, prefix, :lbgt_lb, offset_bound(bgt.lb, sbgt.lb), >=, lw)
    budget_row!(model, prefix, :sbgt_lb, sbgt.lb, >=, sw)
    budget_row!(model, prefix, :lbgt_ub, offset_bound(bgt.ub, sbgt.ub), <=, lw)
    budget_row!(model, prefix, :sbgt_ub, sbgt.ub, <=, sw)
    return nothing
end
"""
    budget_row!(model::JuMP.Model, prefix::Symbol, name::Symbol, v::Nothing, sense, xs...)
    budget_row!(model::JuMP.Model, prefix::Symbol, name::Symbol, v::Number, sense, x::AbstractVector)
    budget_row!(model::JuMP.Model, prefix::Symbol, name::Symbol, v::Number, sense, lw::AbstractVector, sw::AbstractVector)

Add one budget row on the sum of one vector or of two, `sc * (sum(x) - k * v)` against zero, under `prefix` and `name`.

`sense` is `==`, `>=` or `<=`, the comparison of the row with zero, and the method states it as the MOI set `EqualTo`, `GreaterThan` or `LessThan` at zero. That set gives the row that the comparison gives. A bound `v = nothing` states no side, so the method adds no row. Every number and [`BudgetRange`](@ref) budget writes its rows through this function, so each such row of a block goes into the namespace of the block. A budget that pays costs writes its rows in the shared Model State and refuses a prefix, [`assert_cost_budget_prefix`](@ref).

The method takes the vectors and not their sum, so the whole expression goes inside one `JuMP.@constraint`, which builds it in place. A sum built outside the macro allocates each partial expression. On 50 assets, the gross row built from `s = sum(lw) + sum(sw)` and `e = sc * (s - k * v)` outside the macro allocated 50168 bytes, and the same row inside the macro allocated 38568 bytes.

# Arguments

  - $(arg_dict[:model])
  - `prefix`: The Model State namespace of the block.
  - `name`: The name of the row.
  - `v`: The budget, a number, or `nothing` for no row.
  - `sense`: The comparison with zero.
  - `x`, or `lw` and `sw`: The vector whose sum the budget bounds, or the two vectors whose sums it bounds together.

# Returns

  - `nothing`.

# Related

  - [`set_budget_constraints!`](@ref)
  - [`set_long_short_budget_constraints!`](@ref)
  - [`set_gross_budget_constraints!`](@ref)
"""
function budget_row!(::JuMP.Model, ::Symbol, ::Symbol, ::Nothing, ::Any,
                     ::AbstractVector...)::Nothing
    return nothing
end
function budget_row!(model::JuMP.Model, prefix::Symbol, name::Symbol, v::Number, sense,
                     x::AbstractVector)::Nothing
    k = get_k(model)
    sc = get_constraint_scale(model)
    set = budget_row_set(model, sense)
    state_set!(model, prefix, name, JuMP.@constraint(model, sc * (sum(x) - k * v) in set))
    return nothing
end
function budget_row!(model::JuMP.Model, prefix::Symbol, name::Symbol, v::Number, sense,
                     lw::AbstractVector, sw::AbstractVector)::Nothing
    k = get_k(model)
    sc = get_constraint_scale(model)
    set = budget_row_set(model, sense)
    state_set!(model, prefix, name,
               JuMP.@constraint(model, sc * (sum(lw) + sum(sw) - k * v) in set))
    return nothing
end
"""
    budget_row_set(model::JuMP.Model, ::typeof(==))
    budget_row_set(model::JuMP.Model, ::typeof(>=))
    budget_row_set(model::JuMP.Model, ::typeof(<=))

Return the MOI set at zero, in the value type of `model`, that a comparison of a budget row with zero states.

# Returns

  - `MOI.EqualTo`, `MOI.GreaterThan` or `MOI.LessThan` at zero.

# Related

  - [`budget_row!`](@ref)
"""
function budget_row_set(model::JuMP.Model, ::typeof(==))
    return JuMP.MOI.EqualTo(zero(JuMP.value_type(typeof(model))))
end
function budget_row_set(model::JuMP.Model, ::typeof(>=))
    return JuMP.MOI.GreaterThan(zero(JuMP.value_type(typeof(model))))
end
function budget_row_set(model::JuMP.Model, ::typeof(<=))
    return JuMP.MOI.LessThan(zero(JuMP.value_type(typeof(model))))
end
"""
    offset_bound(b::Option{<:Number}, s::Option{<:Number})
    offset_bound(b::Number, s::Number)

Return the bound on one side of the sum of the long parts of the weights, or `nothing` for no row.

The bound is the side `b` of the net budget plus the same side `s` of the short budget. The rows `w_lw` and `w_sw` of [`weight_parts!`](@ref) make `lw` and `sw` upper bounds of the positive and the negative parts of `w`. When the parts are tight, `sum(lw)` is `sum(w)` plus `sum(sw)`. A side of `sum(lw)` thus needs the same side of both budgets, and a missing side of either budget gives no row:

  - A missing upper side of the short budget gives `sum(sw)`, and thus `sum(lw)`, no upper bound.
  - A missing lower side of the short budget leaves `sum(lw)` the lower bound `b` of the net budget. The net row and `w_lw` give that bound, `sum(lw) >= sum(w) >= b`, and the row is not necessary.
  - A missing side of the net budget gives `sum(lw)` no bound on that side.

# Returns

  - `b + s` when both are numbers, and `nothing` otherwise.

# Related

  - [`set_long_short_budget_constraints!`](@ref)
"""
function offset_bound(::Option{<:Number}, ::Option{<:Number})::Nothing
    return nothing
end
function offset_bound(b::Number, s::Number)::Number
    return b + s
end
"""
    set_cost_budget_constraints!(model::JuMP.Model, val::Number, w::VecNum, cost, xbgt::Bool)
    set_cost_budget_constraints!(model::JuMP.Model, bgt::BudgetRange, w::VecNum, cost, xbgt::Bool)

Write the rows of a budget that pays the trading costs `cost`.

A fixed value writes the ceiling `cost_bgt`, under which the weights and
their costs together must stay. A [`BudgetRange`](@ref) writes that ceiling at its `ub` as
`cost_bgt_ub`, and a floor of the invested weights alone at its `lb` as `cost_bgt_lb`.

No row is an equality, and no floor holds the cost. The parts of the trade are not
complementary, so a row that the cost must reach lets the solver buy and sell one asset together,
charge the cost of both, and hold that charge as cash. A ceiling admits exactly the weights whose
cost fits the budget. [`BudgetCosts`](@ref) gives the sources. With `xbgt = true` the floor is
left out here, and [`set_cost_budget_mip_constraints!`](@ref) adds a floor that holds the cost,
under a complementary split.

The caller builds `cost` and registers it as `cost_bgt_expr`, because the two cost families
charge different quantities. [`BudgetCosts`](@ref) charges the raw increments `wp` and `wn`.
[`BudgetMarketImpact`](@ref) charges the power-cone variables `wip` and `win`, which bound the
increments raised to `1/beta`. Both add `k` times their `exit_cost`, the cost of the sales that
the model has no variable for.

# Arguments

  - $(arg_dict[:model])
  - `val`, `bgt`: Fixed budget value or [`BudgetRange`](@ref).
  - `w`: Portfolio weight vector.
  - `cost`: The expression `cost_bgt_expr`, the cost of every trade.
  - `xbgt`: The `xbgt` of a [`BudgetCosts`](@ref), and `false` for a [`BudgetMarketImpact`](@ref). When `true`, no floor is written here.

# Returns

  - `nothing`.

# Related

  - [`set_budget_constraints!`](@ref)
  - [`budget_exit_cost`](@ref)
  - [`BudgetCosts`](@ref)
  - [`BudgetMarketImpact`](@ref)
  - [`set_long_short_budget_constraints!`](@ref)
"""
function set_cost_budget_constraints!(model::JuMP.Model, val::Number, w::VecNum, cost,
                                      ::Bool)
    k = get_k(model)
    sc = get_constraint_scale(model)
    JuMP.@constraint(model, cost_bgt, sc * (sum(w) + cost - k * val) <= 0)
    return nothing
end
function set_cost_budget_constraints!(model::JuMP.Model, bgt::BudgetRange, w::VecNum, cost,
                                      xbgt::Bool)
    k = get_k(model)
    sc = get_constraint_scale(model)
    lb = bgt.lb
    ub = bgt.ub
    if !isnothing(lb) && !xbgt
        JuMP.@constraint(model, cost_bgt_lb, sc * (sum(w) - k * lb) >= 0)
    end
    if !isnothing(ub)
        JuMP.@constraint(model, cost_bgt_ub, sc * (sum(w) + cost - k * ub) <= 0)
    end
    return nothing
end
function set_budget_constraints!(model::JuMP.Model, bgt::BudgetCosts, w::VecNum;
                                 prefix::Symbol = Symbol(""))
    assert_cost_budget_prefix(bgt, prefix)
    wb = bgt.w
    up = bgt.up
    un = bgt.un
    k = get_k(model)
    sc = get_constraint_scale(model)
    N = length(w)
    JuMP.@variable(model, wp[1:N], lower_bound = 0)
    JuMP.@variable(model, wn[1:N], lower_bound = 0)
    set_trade_bound_constraints!(model, wp, wn, up, un)
    JuMP.@constraint(model, cost_bgt_trade, sc * (w - wb * k - wp + wn) == 0)
    JuMP.@expression(model, cost_bgt_expr,
                     dot_scalar(bgt.vp, wp) + dot_scalar(bgt.vn, wn) + k * bgt.exit_cost)
    set_cost_budget_constraints!(model, bgt.bgt, w, cost_bgt_expr, bgt.xbgt)
    return nothing
end
function set_budget_constraints!(model::JuMP.Model, bgt::BudgetMarketImpact, w::VecNum;
                                 prefix::Symbol = Symbol(""))
    assert_cost_budget_prefix(bgt, prefix)
    wb = bgt.w
    up = bgt.up
    un = bgt.un
    k = get_k(model)
    beta = bgt.beta
    sc = get_constraint_scale(model)
    N = length(w)
    JuMP.@variable(model, wp[1:N], lower_bound = 0)
    JuMP.@variable(model, wn[1:N], lower_bound = 0)
    JuMP.@variable(model, wip[1:N])
    JuMP.@variable(model, win[1:N])
    set_trade_bound_constraints!(model, wp, wn, up, un)
    JuMP.@constraint(model, cost_bgt_trade, sc * (w - wb * k - wp + wn) == 0)
    JuMP.@constraint(model, wip_pcone[i = 1:N],
                     [sc * wip[i], sc * k, sc * wp[i]] in JuMP.MOI.PowerCone(beta))
    JuMP.@constraint(model, win_pcone[i = 1:N],
                     [sc * win[i], sc * k, sc * wn[i]] in JuMP.MOI.PowerCone(beta))
    JuMP.@expression(model, cost_bgt_expr,
                     dot_scalar(bgt.vp, wip) + dot_scalar(bgt.vn, win) + k * bgt.exit_cost)
    set_cost_budget_constraints!(model, bgt.bgt, w, cost_bgt_expr, false)
    return nothing
end
"""
    set_cost_budget_mip_constraints!(model::JuMP.Model, bgt::BudgetCosts, wb::WeightBounds, ss::Num_BoundBigM)
    set_cost_budget_mip_constraints!(model::JuMP.Model, bgt::Option{<:Num_BgtRg}, wb::WeightBounds, ss::Num_BoundBigM)
    set_cost_budget_mip_constraints!(model::JuMP.Model, bgt::BudgetMarketImpact, wb::WeightBounds, ss::Num_BoundBigM)

Pin a [`BudgetCosts`](@ref) budget whose `xbgt` is `true`: keep one part of the trade of each asset at zero, and add the floor that holds the cost.

The budget builder [`set_budget_constraints!`](@ref) writes the ceiling of the weights and their costs. A ceiling is exact under any split of the trade, and a floor that holds the cost is exact only under a complementary split. So this builder adds one binary ``z_i`` for each asset, keeps the buy under ``z_i`` and the sale under ``1 - z_i``, and then adds the floor. A scalar `bgt` gets its floor at `bgt`, so the ceiling and the floor pin the weights and their costs. It runs in the MIP step of [`set_block_constraints!`](@ref), which holds the big-M `big_m` and the weight bounds. A model that skips that step states the convex form of the budget, [`convex_budget`](@ref).

The method on a number, on a [`BudgetRange`](@ref), on `nothing` and on a [`BudgetMarketImpact`](@ref) adds no row, and so does a [`BudgetCosts`](@ref) whose `xbgt` is `false`. A [`BudgetMarketImpact`](@ref) has no exact form: the cone variables can exceed ``w_p^{1/\\beta}`` and ``w_n^{1/\\beta}``, and an upper bound on a convex power is not convex.

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{w}_p &\\leq \\boldsymbol{u}_p \\odot \\boldsymbol{g}\\,, \\\\
\\boldsymbol{w}_n &\\leq \\boldsymbol{u}_n \\odot (k - \\boldsymbol{g})\\,, \\\\
\\boldsymbol{1}^\\intercal \\boldsymbol{w} + \\boldsymbol{v}_p^\\intercal \\boldsymbol{w}_p + \\boldsymbol{v}_n^\\intercal \\boldsymbol{w}_n + k\\,c &\\geq k\\,\\mathrm{lb}\\,.
\\end{align}
```

Where:

  - $(math_dict[:w_port])
  - $(math_dict[:k_budget])
  - ``\\boldsymbol{w}_p``, ``\\boldsymbol{w}_n``, ``\\boldsymbol{v}_p``, ``\\boldsymbol{v}_n``, ``\\boldsymbol{u}_p``, ``\\boldsymbol{u}_n``: As in [`BudgetCosts`](@ref).
  - ``\\boldsymbol{g}``: The gate ``k\\,\\boldsymbol{z}`` of the binaries ``\\boldsymbol{z}``. [`declare_mip_gate!`](@ref) declares both, under the names `cost_bgt_z` and `cost_bgt_g`. The scale of a gate is ``\\max(\\boldsymbol{u}_p, \\boldsymbol{u}_n)``, for the check of a Gate Leak.
  - ``\\mathrm{lb}``: The scalar `bgt`, or the `lb` of a [`BudgetRange`](@ref). A `lb` of `nothing` adds no floor.

Under a head that holds each asset, [`set_held_cost_constraints!`](@ref) gives each binary the side of the trade that the sign of its asset leaves.

# Arguments

  - $(arg_dict[:model])
  - `bgt`: The net budget of the owner of the block.
  - $(arg_dict[:wb_arg])
  - $(arg_dict[:ss_arg])

# Returns

  - `nothing`.

# Related

  - [`BudgetCosts`](@ref)
  - [`declare_mip_gate!`](@ref)
  - [`set_cost_budget_constraints!`](@ref)
  - [`set_block_constraints!`](@ref)
  - [`set_exact_budget_constraints!`](@ref): Pins the long and short parts of the weights in the same way.
  - [`set_held_cost_constraints!`](@ref)
"""
function set_cost_budget_mip_constraints!(::JuMP.Model, ::Option{<:Num_BgtRg},
                                          ::WeightBounds, ::Num_BoundBigM)::Nothing
    return nothing
end
function set_cost_budget_mip_constraints!(::JuMP.Model, ::BudgetMarketImpact,
                                          ::WeightBounds, ::Num_BoundBigM)::Nothing
    return nothing
end
function set_cost_budget_mip_constraints!(model::JuMP.Model, bgt::BudgetCosts,
                                          wb::WeightBounds, ss::Num_BoundBigM)::Nothing
    if !bgt.xbgt
        return nothing
    end
    k = get_k(model)
    sc = get_constraint_scale(model)
    wp = shared_get(model, :wp)
    wn = shared_get(model, :wn)
    # The rows read each gate with the bound of the buy and of the sale.
    z, g = declare_mip_gate!(model, AssetMIPSpace(), :cost_bgt_z, :cost_bgt_g, length(wp),
                             wb, ss, max.(bgt.up, bgt.un))
    JuMP.@constraint(model, cost_bgt_wp_xbgt, sc * (wp ⊖ bgt.up ⊙ g) <= 0)
    JuMP.@constraint(model, cost_bgt_wn_xbgt, sc * (wn ⊖ bgt.un ⊙ (k .- g)) <= 0)
    set_held_cost_constraints!(model, z, bgt.w, decomposition_contract(model))
    lb = isa(bgt.bgt, Number) ? bgt.bgt : bgt.bgt.lb
    if !isnothing(lb)
        JuMP.@constraint(model, cost_bgt_lb,
                         sc *
                         (sum(get_w(model)) + shared_get(model, :cost_bgt_expr) - k * lb) >=
                         0)
    end
    return nothing
end
"""
    convex_budget(bgt::Option{<:Union{Num_BgtRg, BudgetMarketImpact}})
    convex_budget(bgt::BudgetCosts)

Return the net budget `bgt` in the form that a model with no MIP step states: a [`BudgetCosts`](@ref) with `xbgt = false`. A number, a [`BudgetRange`](@ref), a [`BudgetMarketImpact`](@ref) and `nothing` have no MIP form, so they come back as they are. Any other type is a `MethodError`.

A [`BudgetCosts`](@ref) with `xbgt = true` leaves out the floor of its [`BudgetRange`](@ref) in [`set_cost_budget_constraints!`](@ref), because [`set_cost_budget_mip_constraints!`](@ref) adds the floor that holds the cost, in the MIP step of [`set_block_constraints!`](@ref). The centring model of [`UnconstrainedNearOptimalCentring`](@ref) runs no MIP step, so with that budget it would hold no floor at all. The convex form keeps the floor `sum(w) >= k lb` of the invested weights. The cost is not negative, so a portfolio on that floor also meets the floor that holds the cost. A scalar `bgt` keeps its ceiling in both forms.

# Arguments

  - `bgt`: The net budget of the optimiser.

# Returns

  - `bgt`, or a copy of a [`BudgetCosts`](@ref) with `xbgt = false`.

# Related

  - [`BudgetCosts`](@ref)
  - [`set_cost_budget_constraints!`](@ref)
  - [`set_cost_budget_mip_constraints!`](@ref)
  - [`UnconstrainedNearOptimalCentring`](@ref)
"""
function convex_budget(bgt::Option{<:Union{Num_BgtRg, BudgetMarketImpact}})
    return bgt
end
function convex_budget(bgt::BudgetCosts)::BudgetCosts
    return rebuild_struct(bgt, (; xbgt = false))
end

"""
$(DocStringExtensions.TYPEDSIGNATURES)

Pin the long/short decomposition, so the budgets built on `lw`/`sw` hold *exactly*.

`lw` and `sw` carry the long and short parts of the weights, and `bgt`, `sbgt` and `gbgt` are
all stated in terms of them. Whether those budgets *pin* the realised exposure or merely
*bound* it depends on how the head related the parts to the weights, so this dispatches on the
head's [`AbstractDecompositionContract`](@ref). Both methods take the sign from `ind`, whichever
bundle carries one — a dedicated sign bit, or the long/short bits of a builder that already
needed them for thresholds or cardinality.

# Mathematical definition

Both contracts emit the *sign pair*, which forces `sw = 0` on the long side and `lw = 0` on the
short side:

```math
\\begin{align}
lw_i - M^l_i\\, g^l_i &\\leq 0\\,, & sw_i - M^s_i\\, g^s_i &\\leq 0\\,.
\\end{align}
```

The scales ``M^l_i`` and ``M^s_i`` come from [`pin_gate_scales`](@ref). They are ``M`` for a bundle whose gates are bits, and the finite bound of the side for a [`LongShortIndicators`](@ref) bundle, whose gates scale with the budget.

Under [`PartsBoundWeights`](@ref) that leaves the *held* side free to overstate itself (`lw_i`
may exceed `w_i`), so two more constraints close the slack:

```math
\\begin{align}
lw_i - w_i - M(1 - b^l_i) &\\leq 0\\,, & sw_i + w_i - M(1 - b^s_i) &\\leq 0\\,.
\\end{align}
```

Where:

  - ``g^l_i``, ``g^s_i``: Long and short *gates* ([`long_gate`](@ref), [`short_gate`](@ref)), which relax to continuous variables when the budget is free.
  - ``b^l_i``, ``b^s_i``: Long and short *binaries* ([`long_bin`](@ref), [`short_bin`](@ref)). The slack-closing pair keys on these rather than the gates, because it must key on a bit that is exactly 0 or 1 even when the gates relax.
  - ``w_i``: Weight expression for position ``i`` in the space of `sp`.
  - ``M``: Big-M constant.
  - ``M^l_i``, ``M^s_i``: Scales of the long and the short part of position ``i``, from [`pin_gate_scales`](@ref).

Together they give `lw_i == max(w_i, 0)` and `sw_i == max(-w_i, 0)`: `b^l_i = 1` turns the
first into `lw_i <= w_i`, which against the head's `lw_i >= w_i` is an equality; both bits zero
gives `lw_i == sw_i == 0`, hence `w_i == 0`.

Under [`WeightsFromParts`](@ref) the pair alone is enough and the slack-closing constraints are
not emitted: `w = lw - sw` is an identity, so `sw_i = 0` already leaves `lw_i == w_i`.

A [`HeldIndicators`](@ref) bundle takes a [`WeightsFromParts`](@ref) method of its own. The
held builder pins the decomposition only for that head, because [`run_mip_builder!`](@ref) gives
an explicit `xbgt` on a model with a short side to the sign or the long-short builder. A held
bundle under any other contract is a `MethodError`. So the [`PartsBoundWeights`](@ref) method
takes the two bundles that carry binaries: [`LongShortIndicators`](@ref) and
[`SignIndicators`](@ref).

The held bit carries no sign, and the bounds of the call give the side of each entry, so the
gates of the held method are linear forms of the held bit:

```math
\\begin{align}
g^l_i &= s_i + (1 - 2 s_i)\\, ib_i\\,, & g^s_i &= 1 - g^l_i\\,.
\\end{align}
```

``ib_i`` is the held bit of entry ``i``. ``s_i`` is one on an entry whose bounds admit a short
weight and no long one, and zero on every other entry. So a long entry has the gates ``ib_i`` and ``1 - ib_i``, and a short entry has the
reverse, as the sign bit of [`SignIndicators`](@ref) gives. A held entry opens the part of its own
side. An entry that is not held opens the other part, and the rows of [`mip_wb`](@ref) keep that
part at zero, because the bounds of the entry admit no weight of that sign. A long entry with the
row ``sw_i \\leq 0`` has the same feasible set, but Pajarito repeated one integer solution on it
under a tight big-M.

For the check of a Gate Leak, each row raises the scales of its gates and binaries to ``M^l_i``, ``M^s_i`` and ``M`` ([`raise_long_scale!`](@ref)). The held method reads the held bit itself with ``M``.

The contract `dc` defaults to [`decomposition_contract`](@ref) of `model`, so a call with six
arguments reads the contract off the model.

# Arguments

  - $(arg_dict[:model])
  - `sp::AbstractMIPSpace`: Weight space the constraints act on. The [`PartsBoundWeights`](@ref) method reads the parts of the block under `sp.prefix` with [`block_parts`](@ref): the shared parts, or the parts of a block after a long-only block.
  - `ind::AbstractMIPIndicators`: Indicator bundle supplying the sign.
  - `wx::VecNum`: Weight expression in the space of `sp`.
  - $(arg_dict[:wb_arg]) [`pin_gate_scales`](@ref) reads it.
  - `ss`: Big-M expression, as registered by [`set_mip_ss_expr!`](@ref).
  - `dc::AbstractDecompositionContract`: The head's contract. There is deliberately no method for `nothing`. A model with no head contract and no parts has no decomposition to pin. A block after a long-only block makes parts of its own and sets no contract, so its caller passes the contract `PartsBoundWeights()` of those parts ([`block_parts`](@ref)).

# Returns

  - `nothing`.

# Related

  - [`AbstractDecompositionContract`](@ref)
  - [`set_long_short_budget_constraints!`](@ref)
  - [`set_gross_budget_constraints!`](@ref)
  - [`AbstractMIPIndicators`](@ref)
"""
function set_exact_budget_constraints!(model::JuMP.Model, sp::AbstractMIPSpace,
                                       ind::AbstractMIPIndicators, wx::VecNum,
                                       wb::WeightBounds, ss,
                                       ::WeightsFromParts = decomposition_contract(model))
    lw = shared_get(model, :lw)
    sw = shared_get(model, :sw)
    sc = get_constraint_scale(model)
    ml, ms = pin_gate_scales(ind, wb, ss)
    model[mip_key(sp, :xbgt_lw_ub)] = JuMP.@constraint(model,
                                                       sc * (lw - ml ⊙ long_gate(ind)) <= 0)
    model[mip_key(sp, :xbgt_sw_ub)] = JuMP.@constraint(model,
                                                       sc * (sw - ms ⊙ short_gate(ind)) <=
                                                       0)
    raise_long_scale!(model, ind, ml, 0)
    raise_short_scale!(model, ind, ms, 0)
    return nothing
end
function set_exact_budget_constraints!(model::JuMP.Model, sp::AbstractMIPSpace,
                                       ind::HeldIndicators, wx::VecNum, ::WeightBounds, ss,
                                       ::WeightsFromParts = decomposition_contract(model))
    lw = shared_get(model, :lw)
    sw = shared_get(model, :sw)
    sc = get_constraint_scale(model)
    # The gates are linear forms of the held bit with constant coefficients: `ib` on the side
    # of the bounds of an entry, `1 - ib` on the other. One fused broadcast in the macro of
    # each row builds them with no temporary vector of expressions. The short row writes
    # `1 - s` of the docstring as `.!s`, which builds 8 bytes less for each entry (#2435).
    s = ind.sht
    c = 1 .- 2 .* s
    ib = ind.ib
    model[mip_key(sp, :xbgt_lw_ub)] = JuMP.@constraint(model,
                                                       sc *
                                                       (lw .- ss .* s .- ss .* c .* ib) <=
                                                       0)
    model[mip_key(sp, :xbgt_sw_ub)] = JuMP.@constraint(model,
                                                       sc *
                                                       (sw .- ss .* .!s .+ ss .* c .* ib) <=
                                                       0)
    # Each row reads the held bit itself with the big-M constant.
    raise_mip_gate_scale!(model, ib, 0, ss)
    return nothing
end
function set_exact_budget_constraints!(model::JuMP.Model, sp::AbstractMIPSpace,
                                       ind::Union{LongShortIndicators, SignIndicators},
                                       wx::VecNum, wb::WeightBounds, ss,
                                       ::PartsBoundWeights)
    lw, sw = block_parts(model, sp.prefix)
    sc = get_constraint_scale(model)
    ml, ms = pin_gate_scales(ind, wb, ss)
    model[mip_key(sp, :xbgt_lw_ub)] = JuMP.@constraint(model,
                                                       sc * (lw - ml ⊙ long_gate(ind)) <= 0)
    model[mip_key(sp, :xbgt_sw_ub)] = JuMP.@constraint(model,
                                                       sc * (sw - ms ⊙ short_gate(ind)) <=
                                                       0)
    model[mip_key(sp, :xbgt_lw_eq)] = JuMP.@constraint(model,
                                                       sc *
                                                       (lw - wx - ss * (1 .- long_bin(ind))) <=
                                                       0)
    model[mip_key(sp, :xbgt_sw_eq)] = JuMP.@constraint(model,
                                                       sc * (sw + wx -
                                                             ss * (1 .- short_bin(ind))) <=
                                                       0)
    raise_long_scale!(model, ind, ml, ss)
    raise_short_scale!(model, ind, ms, ss)
    return nothing
end

export BudgetRange, BudgetCosts, BudgetMarketImpact
