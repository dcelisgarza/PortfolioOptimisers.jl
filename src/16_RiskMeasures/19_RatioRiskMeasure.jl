"""
$(DocStringExtensions.TYPEDEF)

Measures the risk of `r1` divided by the risk of `r2`, for a hierarchical optimiser.

`r1` is the numerator and `r2` is the denominator. Both sides are optimisation risk measures, so a hierarchical optimiser can use the ratio as its risk. `settings.scale` weights the ratio in a vector of measures, and the `scale` of `r1` and of `r2` does not act. The ratio follows IEEE division: a denominator of zero gives `Inf` or `-Inf`, and `0 / 0` gives `NaN`. [`bigger_is_better`](@ref) of the ratio is that of `r1`. The ratio is homogeneous of the degree of `r1` minus the degree of `r2`. When the two degrees are equal, the contributions of [`risk_contribution`](@ref) sum to zero and not to the ratio.

# Mathematical definition

```math
\\begin{align}
\\mathrm{RiskRatio}(\\boldsymbol{x}) &= \\frac{r_1(\\boldsymbol{x})}{r_2(\\boldsymbol{x})}\\,.
\\end{align}
```

Where:

  - ``\\mathrm{RiskRatio}(\\boldsymbol{x})``: Risk ratio of the portfolio.
  - $(math_dict[:xret])
  - ``r_1``: Risk measure of the numerator.
  - ``r_2``: Risk measure of the denominator.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    RiskRatio(;
        settings::HierarchicalRiskMeasureSettings = HierarchicalRiskMeasureSettings(),
        r1::OptimisationRiskMeasure = Variance(),
        r2::OptimisationRiskMeasure = ConditionalValueatRisk()
    ) -> RiskRatio

Keywords correspond to the struct's fields.

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `r1`: Recursively updated through [`factory`](@ref).
  - `r2`: Recursively updated through [`factory`](@ref).

## View parameters

[`port_opt_view`](@ref) takes the view of these `@vprop` fields at the selected indices:

  - `r1`: Recursively viewed through [`port_opt_view`](@ref).
  - `r2`: Recursively viewed through [`port_opt_view`](@ref).

# Examples

```jldoctest
julia> RiskRatio()
RiskRatio
  settings ┼ HierarchicalRiskMeasureSettings
           │   scale ┴ Float64: 1.0
        r1 ┼ Variance
           │    settings ┼ RiskMeasureSettings
           │             │   scale ┼ Float64: 1.0
           │             │      ub ┼ nothing
           │             │     rke ┴ Bool: true
           │       sigma ┼ nothing
           │        chol ┼ nothing
           │          rc ┼ nothing
           │         alg ┼ SquaredSOCRiskExpression()
           │    mtx_sqrt ┼ EigenFallbackSquareRoot()
           │   ratio_alg ┼ SquareRootRatio()
           │      corner ┴ nothing
        r2 ┼ ConditionalValueatRisk
           │   settings ┼ RiskMeasureSettings
           │            │   scale ┼ Float64: 1.0
           │            │      ub ┼ nothing
           │            │     rke ┴ Bool: true
           │      alpha ┼ Float64: 0.05
           │          w ┴ nothing
```

On a returns path whose Range is 0.625 and whose worst realisation is 0.25, the ratio is 2.5.

```jldoctest
julia> RiskRatio(; r1 = Range(), r2 = WorstRealisation())([0.125, -0.25, 0.0625, -0.125, 0.375])
2.5
```

# Related

  - [`HierarchicalRiskMeasure`](@ref)
  - [`HierarchicalRiskMeasureSettings`](@ref)
  - [`OptimisationRiskMeasure`](@ref)
  - [`NonOptimisationRiskRatio`](@ref)
  - [`homogeneity_degree`](@ref)
"""
@propagatable @concrete struct RiskRatio <: HierarchicalRiskMeasure
    """
    $(field_dict[:settings_rm])
    """
    settings
    """
    $(field_dict[:r1])
    """
    @fprop @vprop r1
    """
    $(field_dict[:r2])
    """
    @fprop @vprop r2
    function RiskRatio(settings::HierarchicalRiskMeasureSettings,
                       r1::OptimisationRiskMeasure, r2::OptimisationRiskMeasure)
        return new{typeof(settings), typeof(r1), typeof(r2)}(settings, r1, r2)
    end
end
function RiskRatio(;
                   settings::HierarchicalRiskMeasureSettings = HierarchicalRiskMeasureSettings(),
                   r1::OptimisationRiskMeasure = Variance(),
                   r2::OptimisationRiskMeasure = ConditionalValueatRisk())::RiskRatio
    return RiskRatio(settings, r1, r2)
end
# Deferrable slots — see `deferred_slots`. The two measures carry their own, so both the check
# and the derived recursion in `resolve_deferred_quantities` reach them through the children.
deferred_slots(r::RiskRatio) = (; r1 = r.r1, r2 = r.r2)
"""
$(DocStringExtensions.TYPEDEF)

Measures the risk of `r1` divided by the risk of `r2`, for analysis and for scoring.

No optimiser takes the ratio as an objective or as a constraint, so each side can be any base risk measure, such as [`MeanReturn`](@ref), or a vector of them. `r1` is the numerator and `r2` is the denominator. The ratio follows IEEE division: a denominator of zero gives `Inf` or `-Inf`, and `0 / 0` gives `NaN`.

[`bigger_is_better`](@ref) of the ratio is that of `r1`, so a return over a risk is better when it is larger, and a risk over a return is better when it is smaller. A vector `r1` must agree on its polarity. The ratio is homogeneous of the degree of `r1` minus the degree of `r2` when each side has one degree. When the two degrees are equal, the contributions of [`risk_contribution`](@ref) sum to zero and not to the ratio.

# Mathematical definition

```math
\\begin{align}
\\mathrm{RiskRatio}(\\boldsymbol{x}) &= \\frac{S_1\\left(r_1(\\boldsymbol{x})\\right)}{S_2\\left(r_2(\\boldsymbol{x})\\right)}\\,.
\\end{align}
```

Where:

  - ``\\mathrm{RiskRatio}(\\boldsymbol{x})``: Risk ratio of the portfolio.
  - $(math_dict[:xret])
  - ``r_1``: Risk measure of the numerator, or a vector of them.
  - ``r_2``: Risk measure of the denominator, or a vector of them.
  - ``S_1``, ``S_2``: The scalarisers `sca1` and `sca2`, which are the identity on a single measure.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    NonOptimisationRiskRatio(;
        settings::HierarchicalRiskMeasureSettings = HierarchicalRiskMeasureSettings(),
        r1::BaseRM_VecBaseRM = Variance(),
        sca1::Option{<:Scalariser} = nothing,
        r2::BaseRM_VecBaseRM = ConditionalValueatRisk(),
        sca2::Option{<:Scalariser} = nothing
    ) -> NonOptimisationRiskRatio

Keywords correspond to the struct's fields.

## Multiplicity

Each side takes one risk measure or a vector of them, and each side has its own scalariser. `sca1` combines `r1`, and `sca2` combines `r2`. Each scalariser field comes directly after the field that it combines, and the two scalarisers can differ.

!!! warning

    A side that is a vector of one measure type whose elements differ in a type parameter has a `UnionAll` element type. When the elements differ in the type of a part that the bind of a data benchmark reads, the bind cannot find from the type whether the side holds a data benchmark. Such a part is a slot that takes a Deferred Quantity, such as `sigma` in `[Variance(), Variance(; sigma = S)]`, the `tr` of a [`TrackingRiskMeasure`](@ref), or a side of a nested ratio. Then each bind of a data benchmark allocates, also when the side holds none, and Julia cannot infer the type of the bound ratio. A side whose elements differ in another part only, such as two [`ConditionalValueatRisk`](@ref) with different `w`, costs nothing. To get the compiled path, narrow the side yourself with [`concrete_typed_array`](@ref), such as `r1 = concrete_typed_array([Variance(), Variance(; sigma = S)])`. The ratio keeps the vector that you give, and does not narrow it, because each [`factory`](@ref) and each [`port_opt_view`](@ref) of the ratio rebuilds its sides and would pay the copy again. A [`port_opt_view`](@ref) can give a narrowed side back with the `UnionAll` element type. A head takes that view before the bind when an asset is not investable, so there the narrowing gives no gain.

The two fields take precedence over a `sca` keyword of the caller. The ratio does not pass that keyword to its sides, so its value always uses the scalarisers that the type holds.

## Validation

  - If `r1` is a vector: `!isempty(r1)`.
  - If `r2` is a vector: `!isempty(r2)`.

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `r1`: Recursively updated through [`factory`](@ref).
  - `r2`: Recursively updated through [`factory`](@ref).

## View parameters

[`port_opt_view`](@ref) takes the view of these `@vprop` fields at the selected indices:

  - `r1`: Recursively viewed through [`port_opt_view`](@ref).
  - `r2`: Recursively viewed through [`port_opt_view`](@ref).

# Examples

```jldoctest
julia> NonOptimisationRiskRatio()
NonOptimisationRiskRatio
  settings ┼ HierarchicalRiskMeasureSettings
           │   scale ┴ Float64: 1.0
        r1 ┼ Variance
           │    settings ┼ RiskMeasureSettings
           │             │   scale ┼ Float64: 1.0
           │             │      ub ┼ nothing
           │             │     rke ┴ Bool: true
           │       sigma ┼ nothing
           │        chol ┼ nothing
           │          rc ┼ nothing
           │         alg ┼ SquaredSOCRiskExpression()
           │    mtx_sqrt ┼ EigenFallbackSquareRoot()
           │   ratio_alg ┼ SquareRootRatio()
           │      corner ┴ nothing
      sca1 ┼ nothing
        r2 ┼ ConditionalValueatRisk
           │   settings ┼ RiskMeasureSettings
           │            │   scale ┼ Float64: 1.0
           │            │      ub ┼ nothing
           │            │     rke ┴ Bool: true
           │      alpha ┼ Float64: 0.05
           │          w ┴ nothing
      sca2 ┴ nothing
```

# Related

  - [`NonOptimisationRiskMeasure`](@ref)
  - [`AbstractBaseRiskMeasure`](@ref)
  - [`RiskRatio`](@ref)
"""
@propagatable @concrete struct NonOptimisationRiskRatio <: NonOptimisationRiskMeasure
    """
    $(field_dict[:settings_rm])
    """
    settings
    """
    $(field_dict[:r1_vec])
    """
    @fprop @vprop r1
    """
    $(field_dict[:sca_r1])
    """
    sca1
    """
    $(field_dict[:r2_vec])
    """
    @fprop @vprop r2
    """
    $(field_dict[:sca_r2])
    """
    sca2
    function NonOptimisationRiskRatio(settings::HierarchicalRiskMeasureSettings,
                                      r1::BaseRM_VecBaseRM, sca1::Option{<:Scalariser},
                                      r2::BaseRM_VecBaseRM, sca2::Option{<:Scalariser})
        if isa(r1, VecBaseRM)
            @argcheck(!isempty(r1), IsEmptyError("r1 cannot be empty"))
        end
        if isa(r2, VecBaseRM)
            @argcheck(!isempty(r2), IsEmptyError("r2 cannot be empty"))
        end
        return new{typeof(settings), typeof(r1), typeof(sca1), typeof(r2), typeof(sca2)}(settings,
                                                                                         r1,
                                                                                         sca1,
                                                                                         r2,
                                                                                         sca2)
    end
end
function NonOptimisationRiskRatio(;
                                  settings::HierarchicalRiskMeasureSettings = HierarchicalRiskMeasureSettings(),
                                  r1::BaseRM_VecBaseRM = Variance(),
                                  sca1::Option{<:Scalariser} = nothing,
                                  r2::BaseRM_VecBaseRM = ConditionalValueatRisk(),
                                  sca2::Option{<:Scalariser} = nothing)::NonOptimisationRiskRatio
    return NonOptimisationRiskRatio(settings, r1, sca1, r2, sca2)
end
# Deferrable slots — see `deferred_slots`. Each side is one measure or a vector of them, and
# the derived recursion resolves a vector element by element.
deferred_slots(r::NonOptimisationRiskRatio) = (; r1 = r.r1, r2 = r.r2)
"""
    bigger_is_better(r::Union{RiskRatio, NonOptimisationRiskRatio}) -> Bool

Return whether a larger value of the ratio `r` is better, which is the answer of its numerator `r1`.

The ratio grows with its numerator and falls with its denominator. So a return over a risk is better when it is larger, and a risk over a risk, or a risk over a return, is better when it is smaller. [`MeanReturnRiskRatio`](@ref) follows the same rule, and returns `true`. A vector `r1` answers through the method for a vector, which throws an `ArgumentError` when its elements disagree.

# Arguments

  - `r`: The ratio measure.

# Validation

  - When `r1` is a vector, its elements agree on `bigger_is_better`.

# Returns

  - `Bool`: `bigger_is_better(r.r1)`.

# Examples

```jldoctest
julia> PortfolioOptimisers.bigger_is_better(NonOptimisationRiskRatio(; r1 = MeanReturn(),
                                                                     r2 = Variance()))
true

julia> PortfolioOptimisers.bigger_is_better(NonOptimisationRiskRatio(; r1 = Variance(),
                                                                     r2 = MeanReturn()))
false

julia> PortfolioOptimisers.bigger_is_better(RiskRatio())
false
```

# Related

  - [`bigger_is_better`](@ref)
  - [`RiskRatio`](@ref)
  - [`NonOptimisationRiskRatio`](@ref)
  - [`MeanReturnRiskRatio`](@ref)
"""
function bigger_is_better(r::Union{RiskRatio, NonOptimisationRiskRatio})::Bool
    return bigger_is_better(r.r1)
end
"""
    const RkRatioRM = Union{RiskRatio, NonOptimisationRiskRatio}

Groups the two ratio measures whose value is one risk divided by another risk.

Both members hold their two risks in the fields `r1` and `r2`, so one method of [`supports_precomputed_returns`](@ref), of [`needs_previous_weights`](@ref) and of [`reader_frames`](@ref) answers for both. Their [`expected_risk`](@ref) methods stay separate, because only [`NonOptimisationRiskRatio`](@ref) carries a scalariser for each field.

# Related

  - [`RiskRatio`](@ref)
  - [`NonOptimisationRiskRatio`](@ref)
  - [`supports_precomputed_returns`](@ref)
  - [`needs_previous_weights`](@ref)
  - [`reader_frames`](@ref)
  - [`expected_risk`](@ref)
"""
const RkRatioRM = Union{RiskRatio, NonOptimisationRiskRatio}
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return whether [`RkRatioRM`](@ref) `r` supports evaluation on a precomputed return series.

Returns `true` only when both constituent risk measures support precomputed returns.

# Related

  - [`RkRatioRM`](@ref)
  - [`supports_precomputed_returns`](@ref)
  - [`expected_risk_from_returns`](@ref)
"""
function supports_precomputed_returns(r::RkRatioRM)
    return supports_precomputed_returns(r.r1) && supports_precomputed_returns(r.r2)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return whether [`RkRatioRM`](@ref) `r` reads the previous portfolio weights.

The ratio reads them when one of its sides does, such as a [`TurnoverRiskMeasure`](@ref) whose `fixed` is `false`. A side that is a vector reads them when one of its measures does.

# Related

  - [`RkRatioRM`](@ref)
  - [`needs_previous_weights`](@ref)
"""
function needs_previous_weights(r::RkRatioRM)
    return needs_previous_weights(r.r1) || needs_previous_weights(r.r2)
end
"""
    reader_frames(r::RkRatioRM, path::AbstractString, refit::Bool) -> ReturnsFrames

Return the frames of the readers inside the two sides of a ratio measure, for the frame walk of a head.

A side can hold a risk measure with a reader, such as an [`UncertaintySetVariance`](@ref) with a prior of its own. Each of those readers belongs to the group of the head that holds the ratio. The method walks the fields of `r` with [`composite_frames`](@ref), so a ratio with no reader builds no path.

# Arguments

  - `r`: The ratio measure.
  - $(arg_dict[:frame_path])
  - $(arg_dict[:frame_refit])

# Returns

  - `fr::ReturnsFrames`: The frames of the two sides.

# Related

  - [`reader_frames`](@ref)
  - [`composite_frames`](@ref)
  - [`RkRatioRM`](@ref)
"""
function reader_frames(r::RkRatioRM, path::AbstractString, refit::Bool)
    return composite_frames(r, path, refit)
end
# Precomputed-returns contract for the ratio composites: decompose onto the series, mirroring
# the `(w, X, fees)` decomposition of their `expected_risk` methods. Each component routes
# through `expected_risk_from_returns` rather than being called as a function, because a
# widened field may hold a **vector** — a vector is not callable, and a call method on
# `AbstractVector` would be piracy on `Base`. The detour also upgrades a raw `MethodError` to
# the guard's named refusal. On a single supported measure the guard returns `r(x)`, so the
# number is unchanged.
#
# `RkRatioRM` splits for the same reason its `expected_risk` methods do: `RiskRatio` has no
# `sca1`/`sca2` to name.
function (r::RiskRatio)(x::VecNum)
    return expected_risk_from_returns(r.r1, x) / expected_risk_from_returns(r.r2, x)
end
function (r::NonOptimisationRiskRatio)(x::VecNum)
    return expected_risk_from_returns(r.sca1, r.r1, x) /
           expected_risk_from_returns(r.sca2, r.r2, x)
end

export RiskRatio, NonOptimisationRiskRatio
