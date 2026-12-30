"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the algorithms that solve the problem of an elastic net at one strength.

[`CoordinateDescent`](@ref) serves every `theta`, and [`LeastAngleRegression`](@ref) is exact at `theta = 1`. The `alg` field of [`ElasticNet`](@ref) holds the algorithm.

# Interfaces

To add an algorithm, subtype `AbstractElasticNetAlgorithm`, keep its settings in the fields of the struct, and add the methods below. [`strength_path`](@ref) alone reads `elastic_net_knots`. An algorithm that does not add it gets a method that throws an `ArgumentError`.

## `elastic_net_solve`

  - `elastic_net_solve(alg::MyElasticNetAlgorithm, prob::ElasticNetProblem, a::VecNum, ridge::VecNum) -> VecNum`: Return the coefficients that minimise the objective of [`ElasticNet`](@ref) at the strength that `a` and `ridge` hold.

[`StatsAPI.fit(::ElasticNet, ::MatNum, ::VecNum)`](@ref) calls it once. It does not call it when the start point is the optimum. The method raises no warning of its own. The fit measures the duality gap of the coefficients, and warns when the gap is above the tolerance of the target.

### Arguments

  - `alg`: The new algorithm.
  - `prob`: The problem, see [`ElasticNetProblem`](@ref). The method can change `prob.z` and `prob.r`, and no other field.
  - `a`: The ``L_1`` threshold of each column, ``\\gamma \\vartheta``, or zero at the intercept column.
  - `ridge`: The ridge term of each column, ``\\gamma (1 - \\vartheta)``, or zero at the intercept column.

### Returns

  - `z::VecNum`: The coefficients on the columns of `prob.P`, with an exact zero at each column outside the active set.

## `elastic_net_knots`

  - `elastic_net_knots(alg::MyElasticNetAlgorithm, prob::ElasticNetProblem) -> Tuple`: Return the strengths at which the active set moves, and the coefficients at each strength.

[`strength_path`](@ref) calls it once.

### Arguments

  - `alg`: The new algorithm.
  - `prob`: The problem. The method must not change it.

### Returns

  - `(gammas, Z)::Tuple`: The strengths in decreasing order, from the largest strength of the path down to zero, and a vector with the coefficients at each strength.

# Related

  - [`ElasticNet`](@ref)
  - [`ElasticNetProblem`](@ref)
  - [`CoordinateDescent`](@ref)
  - [`LeastAngleRegression`](@ref)
  - [`elastic_net_solve`](@ref)
  - [`elastic_net_knots`](@ref)
"""
abstract type AbstractElasticNetAlgorithm <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Holds the data of one fit of an elastic net, which an algorithm of the target reads.

[`elastic_net_problem`](@ref) makes it from an [`ElasticNet`](@ref), a design and a response. It does not hold the strength, because one problem serves every strength.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`AbstractElasticNetAlgorithm`](@ref)
  - [`elastic_net_problem`](@ref)
  - [`elastic_net_solve`](@ref)
  - [`elastic_net_knots`](@ref)
"""
@concrete struct ElasticNetProblem <: AbstractResult
    """
    The standardised design ``\\mathbf{P}``, `observations × columns`.
    """
    P
    """
    The weighted design, ``\\mathbf{V} \\mathbf{P}``. It is `P` itself when the fit has no weights.
    """
    Q
    """
    The response.
    """
    y
    """
    The frequency weights of the rows, or `nothing`.
    """
    v
    """
    Whether each column is penalised. It is `false` at the intercept column alone.
    """
    penalised
    """
    The weighted squared norm of each column. It is zero for a column of zeros, and the coefficient of that column is then zero.
    """
    nrm2
    """
    The coefficients of the start point, zero on each penalised column.
    """
    z
    """
    The residual of the start point.
    """
    r
    """
    The product of each penalised column of `Q` with the residual of the start point, one entry per penalised column.
    """
    g
end
"""
$(DocStringExtensions.TYPEDEF)

Fits a response by least squares with a penalty on the ``L_1`` and the squared ``L_2`` norm of the coefficients.

The objective is Equation (15) of [lai2018ktpt](@cite), the elastic net of [zouhastie2005](@citet), under observation weights. It is Equation (3) of [zouhastie2005](@cite) with ``\\lambda_1 = 2 \\vartheta \\gamma`` and ``\\lambda_2 = (1 - \\vartheta) \\gamma``, so ``\\vartheta`` is the mixing weight of Equation (2) of [friedman2010](@cite), not the ratio ``\\lambda_2 / (\\lambda_1 + \\lambda_2)`` of [zouhastie2005](@cite). Equation (10) of [friedman2010](@cite) is the coordinate update. `strength` sets ``\\gamma``: [`MiddleOfPath`](@ref), the default, reads it off the data as [lai2018ktpt](@citet) do, and [`FixedStrength`](@ref) takes it from the caller. `theta = 0.99` is the value of [lai2018ktpt](@cite). It is almost the lasso, and it keeps the objective strictly convex.

The target adds no intercept and does not standardise the columns by default, as in the model of [lai2018ktpt](@cite). The glmnet package does both by default. An estimator that adds a column of ones names it with [`InterceptColumn`](@ref) through [`factory`](@ref), and the fit then leaves that coefficient out of the penalty. A variance estimator in `ve` divides each penalised column by its standard deviation before the fit, and the fit scales the coefficients back. A column whose standard deviation is zero has no scale, so it keeps its units. `ve` reads the observation weights of the target, so the scale and the fit weigh the rows alike.

The observation weights enter as the frequency weights of [`kish_frequency_weights`](@ref), the weights that [`LinearModel`](@ref) passes to `GLM`. Weights that are not `StatsBase.FrequencyWeights` then sum to their Kish effective sample size. Uniform weights give the unweighted fit at the same strength. The scale of the weights moves the fit under [`FixedStrength`](@ref) alone, because [`MiddleOfPath`](@ref) scales with them.

`alg` solves the problem at that strength, and [`CoordinateDescent`](@ref) is the default. [`LeastAngleRegression`](@ref) is exact, and it serves `theta = 1` alone. It is the default of [`Lasso`](@ref).

The fit then measures the duality gap of the coefficients, which bounds the distance of their objective from its minimum. The fit warns when the gap is above `gap_tol` times the weighted sum of squares of the response. That sum is about the intercept, or about zero when the design has no intercept column. The limit adds one rounding unit of the element type, at the weighted sum of squares of the response about zero. [`ElasticNetFit`](@ref) records the gap.

The default `gap_tol` suits `Float64`. Over `Float32` at `theta = 1`, the rounding of the coefficients alone leaves a gap above the limit. Most fits of a [`Lasso`](@ref) then warn at their optimum, and at `theta = 0.99` they do not. Pass `Float64` data. A `gap_tol` of about `1e-4` also stops these warnings, but it can hide a fit on nearly collinear columns that stopped early.

At `theta = 1` the rounding also limits the strength, for each element type. The gap compares the strength with the product of each column and the residual. The rounding of that product is at most about ``K \\epsilon \\max_{k} \\lVert \\mathbf{V}^{1/2} \\mathbf{P}_{k} \\rVert_{2} \\lVert \\mathbf{V}^{1/2} \\boldsymbol{y} \\rVert_{2}`` for ``K`` columns and the rounding unit ``\\epsilon`` of the element type.

Divide this bound by the square root of `gap_tol`. Below that strength a fit can warn although its coefficients are right but for rounding, and the computer can decide whether it does. For five columns of `Float64` data the strength is at least about `1e-11` of the largest one. A wider element type, such as `BigFloat`, resolves the gap.

The penalty depends on the units of each column, so the fit is not invariant to the basis of the design, and [`is_basis_invariant`](@ref) returns `false`. [`StepwiseRegression`](@ref) accepts the target under `:aic`, `:aicc` and `:bic` alone, because these criteria read the effective degrees of freedom that [`ElasticNetFit`](@ref) states.

The effective degrees of freedom is the trace of the smoother on the active set of the fit. That trace is exact at a fixed strength. [`MiddleOfPath`](@ref) reads the strength off the response, so the divergence of its fit has one more term, and `sdiv` gates it. With `sdiv = nothing`, the default, the count leaves the term out. [`StrengthDivergence`](@ref) adds it. Under [`FixedStrength`](@ref) the term is zero, so `StrengthDivergence()` adds zero.

The size of the term was measured on 2000 draws of a design of 60 observations, an intercept and 5 factors. The coefficients were `[0.5, 1, -0.5, 0, 0, 0.25]`, and the noise had a unit variance. The trace was above the mean finite-difference divergence of the fit by 0.06 at `theta = 0.5` and by 0.03 at `theta = 0.99`. The standard error was 0.014. One factor costs about one degree of freedom, so the term did not change a comparison of two models.

# Mathematical definition

```math
\\begin{align}
\\mathbf{P} &= \\mathbf{X} \\mathbf{S}^{-1}\\,,\\\\
\\hat{\\boldsymbol{z}} &= \\underset{\\boldsymbol{z}}{\\arg\\min} \\left(\\boldsymbol{y} - \\mathbf{P} \\boldsymbol{z}\\right)^\\intercal \\mathbf{V} \\left(\\boldsymbol{y} - \\mathbf{P} \\boldsymbol{z}\\right) + \\gamma \\sum_{k \\in \\mathcal{K}} \\left( 2 \\vartheta \\lvert z_k \\rvert + (1 - \\vartheta) z_k^2 \\right)\\,,\\\\
\\hat{\\boldsymbol{b}} &= \\mathbf{S}^{-1} \\hat{\\boldsymbol{z}}\\,.
\\end{align}
```

Where:

  - ``\\mathbf{X}``: Design matrix of the caller, one row per observation and one column per regressor.
  - ``\\mathbf{S}``: Diagonal matrix of the standard deviations of the columns of ``\\mathbf{X}`` under `ve`. The entry is one at the intercept column, and at a column of zero standard deviation. It is the identity when `ve` is `nothing`.
  - $(math_dict[:P_enet])
  - $(math_dict[:y_enet])
  - $(math_dict[:z_enet])
  - $(math_dict[:V_enet]) Its diagonal holds the frequency weights of [`kish_frequency_weights`](@ref).
  - $(math_dict[:K_enet])
  - $(math_dict[:gamma_enet])
  - $(math_dict[:theta_enet])
  - ``\\hat{\\boldsymbol{b}}``: Coefficients of the fit on the columns of ``\\mathbf{X}``, which `StatsAPI.coef` returns.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ElasticNet(;
        theta::Real = 0.99,
        strength::AbstractPenaltyStrength = MiddleOfPath(),
        alg::AbstractElasticNetAlgorithm = CoordinateDescent(),
        gap_tol::Real = 1e-8,
        sdiv::Option{<:AbstractStrengthDivergence} = nothing,
        ve::Option{<:StatsBase.CovarianceEstimator} = nothing,
        w::Option{<:ObsWeights} = nothing,
        intercept_col::Option{<:Integer} = nothing
    ) -> ElasticNet

Keywords correspond to the struct's fields. The constructor passes `w` to `ve` through [`factory`](@ref).

## Validation

  - `0 <= theta <= 1`. A `DomainError` is thrown otherwise.
  - `theta > 0` when `strength` is a [`MiddleOfPath`](@ref). A `DomainError` is thrown otherwise, because a ridge alone has no strength above which every coefficient is zero.
  - `theta == 1` when `alg` is a [`LeastAngleRegression`](@ref). A `DomainError` is thrown otherwise.
  - `strength` does not read the observations, as [`reads_observations`](@ref) states. An `ArgumentError` is thrown otherwise.
  - `gap_tol >= 0`. A `DomainError` is thrown otherwise.
  - If `w` is a vector, `!isempty(w)`. An `IsEmptyError` is thrown otherwise.
  - If `intercept_col` is not `nothing`, `intercept_col >= 1`. A `DomainError` is thrown otherwise.

# Examples

```jldoctest
julia> ElasticNet()
ElasticNet
          theta ┼ Float64: 0.99
       strength ┼ MiddleOfPath
                │   ratio ┴ Float64: 0.001
            alg ┼ CoordinateDescent
                │   max_iters ┼ Int64: 10000
                │         tol ┴ Float64: 1.0e-10
        gap_tol ┼ Float64: 1.0e-8
           sdiv ┼ nothing
             ve ┼ nothing
              w ┼ nothing
  intercept_col ┴ nothing

julia> X = [1.0 0.5; 1.0 -0.2; 1.0 0.9; 1.0 0.1];

julia> y = [1.2, 0.4, 1.9, 0.6];

julia> tgt = factory(ElasticNet(; strength = FixedStrength(; gamma = 1e6)), InterceptColumn(1));

julia> m = PortfolioOptimisers.StatsAPI.fit(tgt, X, y);

julia> PortfolioOptimisers.StatsAPI.coef(m) ≈ [sum(y) / 4, 0.0]
true
```

# Related

  - [`AbstractPenalisedRegressionTarget`](@ref)
  - [`Lasso`](@ref)
  - [`AbstractPenaltyStrength`](@ref)
  - [`MiddleOfPath`](@ref)
  - [`FixedStrength`](@ref)
  - [`AbstractElasticNetAlgorithm`](@ref)
  - [`CoordinateDescent`](@ref)
  - [`LeastAngleRegression`](@ref)
  - [`strength_path`](@ref)
  - [`InterceptColumn`](@ref)
  - [`LinearModel`](@ref)
  - [`KernelTrendPattern`](@ref)
  - [`StrengthDivergence`](@ref)
  - [`ElasticNetFit`](@ref)
  - [`StepwiseRegression`](@ref)
  - [`StatsAPI.fit(::ElasticNet, ::MatNum, ::VecNum)`](@ref)

# References

  - $(ref_dict[:friedman2010]) Section 2.5, Equations (1), (2) and (10).
  - $(ref_dict[:zouhastie2005]) Equation (3).
  - $(ref_dict[:lai2018ktpt]) Equation (15).
  - $(ref_dict[:tibshirani2012]) Remark (The elastic net) after Equation (28).
"""
@concrete struct ElasticNet <: AbstractPenalisedRegressionTarget
    """
    The share of the ``L_1`` penalty, `1` for the lasso and `0` for the ridge.
    """
    theta
    """
    The rule that sets the regularisation strength.
    """
    strength
    """
    The algorithm that solves the problem at the strength of the rule.
    """
    alg
    """
    The relative tolerance on the duality gap of the fit. The fit warns above it. The default is for `Float64`, and `Float32` data need a larger value.
    """
    gap_tol
    """
    The rule that adds the Strength Divergence to the effective degrees of freedom of the fit, or `nothing` to leave it out.
    """
    sdiv
    """
    $(field_dict[:ve_slot]) It standardises each penalised column, or `nothing` to fit the columns as they are.
    """
    ve
    """
    $(field_dict[:ow])
    """
    w
    """
    The index of the column of ones that the estimator names with [`InterceptColumn`](@ref), or `nothing`. The fit does not penalise or standardise that column.
    """
    intercept_col
    function ElasticNet(theta::Real, strength::AbstractPenaltyStrength,
                        alg::AbstractElasticNetAlgorithm, gap_tol::Real,
                        sdiv::Option{<:AbstractStrengthDivergence},
                        ve::Option{<:StatsBase.CovarianceEstimator},
                        w::Option{<:ObsWeights}, intercept_col::Option{<:Integer})
        @argcheck(zero(theta) <= theta <= one(theta),
                  DomainError(theta, "theta must be in [0, 1]"))
        @argcheck(!(iszero(theta) && isa(strength, MiddleOfPath)),
                  DomainError(theta,
                              "theta = 0 is a ridge alone, which has no strength above which every coefficient is zero, so MiddleOfPath has no path to read. State theta > 0, or a FixedStrength"))
        @argcheck(isone(theta) || !isa(alg, LeastAngleRegression),
                  DomainError(theta,
                              "LeastAngleRegression follows the path of a lasso, which is theta = 1. State theta = 1, or a CoordinateDescent"))
        @argcheck(!reads_observations(strength),
                  ArgumentError("a $(nameof(typeof(strength))) reads the observations of the sample, and an ElasticNet gives its strength rule a summary of them. Use MiddleOfPath or FixedStrength."))
        @argcheck(gap_tol >= zero(gap_tol),
                  DomainError(gap_tol, "gap_tol must not be negative"))
        if isa(w, AbstractVector)
            @argcheck(!isempty(w), IsEmptyError)
        end
        if !isnothing(intercept_col)
            @argcheck(intercept_col >= 1,
                      DomainError(intercept_col, "intercept_col must be at least 1"))
        end
        fs = (theta, strength, alg, gap_tol, sdiv, ve, w, intercept_col)
        return new{map(typeof, fs)...}(theta, strength, alg, gap_tol, sdiv, ve, w,
                                       intercept_col)
    end
end
function ElasticNet(; theta::Real = 0.99,
                    strength::AbstractPenaltyStrength = MiddleOfPath(),
                    alg::AbstractElasticNetAlgorithm = CoordinateDescent(),
                    gap_tol::Real = 1e-8,
                    sdiv::Option{<:AbstractStrengthDivergence} = nothing,
                    ve::Option{<:StatsBase.CovarianceEstimator} = nothing,
                    w::Option{<:ObsWeights} = nothing,
                    intercept_col::Option{<:Integer} = nothing)::ElasticNet
    return ElasticNet(theta, strength, alg, gap_tol, sdiv, factory(ve, w), w, intercept_col)
end
"""
    Lasso(; kwargs...) -> ElasticNet

Fits each response by the lasso, a least-squares fit with a penalty on the ``L_1`` norm of the coefficients alone.

It is an [`ElasticNet`](@ref) at `theta = 1`, with [`LeastAngleRegression`](@ref) as its algorithm and every other default of that target. The fit is then exact but for rounding, and the docstring of [`LeastAngleRegression`](@ref) states the limit that rounding sets for columns that are almost equal. `alg = CoordinateDescent()` gives the coordinate sweeps. They can be faster when the columns have little correlation, and they can stop before the optimum when the columns are almost collinear.

A lasso can have more than one minimiser when two columns are equal, or when the design has more columns than observations. The fit returns one of them, and that docstring states which one.

# Arguments

  - `kwargs`: Every keyword of [`ElasticNet`](@ref) but `theta`.

# Validation

  - `theta` is not a keyword of the lasso. An `ArgumentError` is thrown otherwise.
  - The rules of [`ElasticNet`](@ref).

# Returns

  - `tgt::ElasticNet`: The regression target, at `theta = 1`.

# Examples

```jldoctest
julia> Lasso(; strength = FixedStrength(; gamma = 0.5))
ElasticNet
          theta ┼ Int64: 1
       strength ┼ FixedStrength
                │   gamma ┴ Float64: 0.5
            alg ┼ LeastAngleRegression()
        gap_tol ┼ Float64: 1.0e-8
           sdiv ┼ nothing
             ve ┼ nothing
              w ┼ nothing
  intercept_col ┴ nothing
```

# Related

  - [`ElasticNet`](@ref)
  - [`LeastAngleRegression`](@ref)
  - [`CoordinateDescent`](@ref)
  - [`strength_path`](@ref)
  - [`MiddleOfPath`](@ref)
  - [`FixedStrength`](@ref)
  - [`TargetRegression`](@ref)
"""
function Lasso(; kwargs...)::ElasticNet
    @argcheck(!haskey(kwargs, :theta),
              ArgumentError("a Lasso is the ElasticNet at theta = 1, so it takes no theta. State theta on an ElasticNet"))
    return ElasticNet(; theta = 1, alg = LeastAngleRegression(), kwargs...)
end
"""
    factory(tgt::ElasticNet, w::ObsWeights) -> ElasticNet

Return a new [`ElasticNet`](@ref) whose fit weighs the observations by `w`.

# Algorithm

 1. Rebuild `tgt` with `w` in place of `tgt.w` and every other field unchanged, through [`rebuild_struct`](@ref). The keyword constructor that it calls passes `w` to `tgt.ve` through [`factory`](@ref), so the standardisation reads the same weights.

# Arguments

  - `tgt`: The regression target.
  - $(arg_dict[:ow])

# Returns

  - `tgt::ElasticNet`: A new regression target that holds the weights.

# Related

  - [`ElasticNet`](@ref)
  - [`factory`](@ref)
  - [`regression_target_weights(::ElasticNet)`](@ref)
"""
function factory(tgt::ElasticNet, w::ObsWeights)::ElasticNet
    return rebuild_struct(tgt, (; w = w))
end
"""
    factory(tgt::ElasticNet, ic::InterceptColumn) -> ElasticNet

Return a new [`ElasticNet`](@ref) whose fit leaves the column of ones that an estimator names out of the penalty.

# Algorithm

 1. Rebuild `tgt` with `ic.k` in place of `tgt.intercept_col` and every other field unchanged, through [`rebuild_struct`](@ref).

# Arguments

  - `tgt`: The regression target.
  - `ic`: The intercept column.

# Returns

  - `tgt::ElasticNet`: A new regression target that does not penalise or standardise column `ic.k`.

# Related

  - [`ElasticNet`](@ref)
  - [`InterceptColumn`](@ref)
  - [`factory`](@ref)
"""
function factory(tgt::ElasticNet, ic::InterceptColumn)::ElasticNet
    return rebuild_struct(tgt, (; intercept_col = ic.k))
end
"""
    regression_target_weights(tgt::ElasticNet)

Return the observation weights that an [`ElasticNet`](@ref) carries into its fit, or `nothing`.

The method returns `tgt.w` as it is, so it does not resolve an [`AbstractDynamicWeights`](@ref) against a design.

# Arguments

  - `tgt`: The regression target.

# Returns

  - `w::Option{ObsWeights}`: `tgt.w`.

# Related

  - [`ElasticNet`](@ref)
  - [`regression_target_weights`](@ref)
  - [`factory(::ElasticNet, ::ObsWeights)`](@ref)
"""
function regression_target_weights(tgt::ElasticNet)
    return tgt.w
end
"""
    is_constant_preserving(tgt::ElasticNet) -> Bool

Return whether the fit of the elastic net to a constant response is that constant as the intercept and zero as every other coefficient.

The loss is the sum of squared residuals, and the penalty is zero at factor coefficients of zero. When an [`InterceptColumn`](@ref) names the column of ones, the fit leaves the intercept out of the penalty, and the answer is `true`. A target with `intercept_col = nothing` shrinks each coefficient, and the answer is `false`.

# Arguments

  - `tgt`: The regression target.

# Returns

  - `flag::Bool`: `true` when `tgt.intercept_col` names the intercept.

# Related

  - [`ElasticNet`](@ref)
  - [`InterceptColumn`](@ref)
  - [`AbstractRegressionTarget`](@ref)
"""
function is_constant_preserving(tgt::ElasticNet)::Bool
    return !isnothing(tgt.intercept_col)
end
"""
    obs_weights_view(tgt::ElasticNet, i) -> ElasticNet

Return an [`ElasticNet`](@ref) whose observation weights, and the weights of its variance estimator, are cut to the observations `i`.

The target is not [`@propagatable`](@ref), so it needs this method of [`obs_weights_view`](@ref). The drop of a Shared Series gap cuts the observations of a fit, and it then cuts the weights of the regression too, see [`shared_series_estimator`](@ref).

# Algorithm

 1. Index `tgt.w` with [`obs_weights_index`](@ref).
 2. Cut the variance estimator `tgt.ve` with [`obs_weights_view`](@ref).
 3. Rebuild the target with the two cut fields through [`rebuild_struct`](@ref). The other fields keep their values.

# Arguments

  - `tgt`: The regression target.
  - `i`: The observations to keep: a mask of the full sample, or their positions.

# Validation

  - The rules of [`obs_weights_index`](@ref).

# Returns

  - `tgt::ElasticNet`: The target at the kept observations.

# Related

  - [`ElasticNet`](@ref)
  - [`obs_weights_view`](@ref)
  - [`regression_target_weights(::ElasticNet)`](@ref)
"""
function obs_weights_view(tgt::ElasticNet, i)::ElasticNet
    return rebuild_struct(tgt,
                          (; ve = obs_weights_view(tgt.ve, i),
                           w = obs_weights_index(tgt.w, i)))
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the coefficients of a fitted elastic net, its strength, its counts and its duality gap.

[`StatsAPI.fit(::ElasticNet, ::MatNum, ::VecNum)`](@ref) returns it. `StatsAPI.coef` returns `b`, and `StatsAPI.predict` multiplies a design by `b`. `StatsAPI.dof`, `StatsAPI.nobs`, `StatsAPI.deviance`, `StatsAPI.loglikelihood`, `StatsAPI.aic`, `StatsAPI.aicc` and `StatsAPI.bic` read the counts, in the forms that `GLM` uses for a fitted [`LinearModel`](@ref). [`residual_count`](@ref) returns `rdof`.

# Mathematical definition

```math
\\begin{align}
\\mathbf{H} &= \\mathbf{P}_{\\mathcal{A}} \\left(\\mathbf{P}_{\\mathcal{A}}^\\intercal \\mathbf{V} \\mathbf{P}_{\\mathcal{A}} + \\gamma (1 - \\vartheta) \\mathbf{D}_{\\mathcal{A}}\\right)^{-1} \\mathbf{P}_{\\mathcal{A}}^\\intercal \\mathbf{V}\\,,\\\\
\\widehat{\\mathrm{df}} &= \\operatorname{tr}(\\mathbf{H}) + \\delta\\,,\\\\
\\nu &= T - \\operatorname{tr}\\left(2 \\mathbf{S} - \\mathbf{S}^\\intercal \\mathbf{S}\\right)\\,,\\quad \\mathbf{S} = \\mathbf{V}^{1/2} \\mathbf{H} \\mathbf{V}^{-1/2}\\,.
\\end{align}
```

Where:

  - ``\\mathbf{H}``: Smoother of the fit on its active set. The fitted response is ``\\mathbf{H} \\boldsymbol{y}`` while the active set and the strength do not move.
  - ``\\mathbf{P}_{\\mathcal{A}}``: Columns of the active set ``\\mathcal{A}``, the columns whose coefficient is nonzero and the intercept column.
  - ``\\mathbf{D}_{\\mathcal{A}}``: Diagonal matrix with one for each penalised column of the active set and zero for the intercept column.
  - $(math_dict[:V_enet])
  - $(math_dict[:gamma_enet])
  - $(math_dict[:theta_enet])
  - ``\\widehat{\\mathrm{df}}``: Effective degrees of freedom of the fit, `df`.
  - ``\\delta``: Term of a strength that reads the response, which the `sdiv` field of the target adds through [`strength_divergence`](@ref). It is zero under `sdiv = nothing`.
  - ``\\nu``: Residual count, `rdof`.
  - ``\\mathbf{S}``: Smoother of the weighted rows. It is ``\\mathbf{H}`` itself without weights, and it is symmetric.
  - $(math_dict[:T])

At a fixed strength, the trace of ``\\mathbf{H}`` is an unbiased estimate of the degrees of freedom. Remark (The elastic net) after Equation (28) of [tibshirani2012](@cite) states it. Remark (The lasso with intercept) after it extends the result to an unpenalised intercept.

The residual count follows from the mean of the weighted residual sum of squares. With ``\\boldsymbol{y} = \\boldsymbol{\\mu} + \\boldsymbol{\\varepsilon}`` and ``\\mathbf{V}^{1/2} \\boldsymbol{\\varepsilon}`` of covariance ``\\sigma^{2} \\mathbf{I}``,

```math
\\begin{align}
\\mathbb{E}\\left[\\mathrm{RSS}\\right] &= \\sigma^{2} \\operatorname{tr}\\left((\\mathbf{I} - \\mathbf{S})^\\intercal (\\mathbf{I} - \\mathbf{S})\\right) + \\lVert \\mathbf{V}^{1/2} (\\mathbf{I} - \\mathbf{H}) \\boldsymbol{\\mu} \\rVert^{2}\\,.
\\end{align}
```

When the bias term is small, ``\\mathrm{RSS} / \\sigma^{2}`` has the mean ``\\nu``, and ``\\nu`` is the count of the chi-squared law that [`ResidualInflation`](@ref) reads. For a projection, ``\\mathbf{S}^\\intercal \\mathbf{S} = \\mathbf{S}``, and ``\\nu = T - p``, the count of a fitted [`LinearModel`](@ref) with ``p`` columns. A ridge part shrinks ``\\mathbf{S}``, so ``\\nu`` is below ``T - \\operatorname{tr}(\\mathbf{H})``, and the count ``T - \\operatorname{tr}(\\mathbf{H})`` overstates the residual count. The term ``\\delta`` does not enter ``\\nu``, because no source states the residual law of a fit whose strength reads the response.

The scores take the residual variance at its maximum-likelihood value ``\\mathrm{RSS} / n``, with ``n`` the sum of the frequency weights of [`kish_frequency_weights`](@ref). `StatsAPI.dof` adds one to ``\\widehat{\\mathrm{df}}`` for that variance, as `GLM` adds one to the rank of a fitted [`LinearModel`](@ref). Equation (2.5) of [hurvich1998](@cite) states AICc of a linear smoother with ``\\operatorname{tr}(\\mathbf{H})`` in place of the number of columns. `StatsAPI.aicc` with this `dof` is ``n`` times that form plus a constant. Equation (2.16) of [zou2007](@cite) proposes BIC with the effective degrees of freedom for the lasso, and does not derive it.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`ElasticNet`](@ref)
  - [`StatsAPI.coef(::ElasticNetFit)`](@ref)
  - [`StatsAPI.predict(::ElasticNetFit, ::MatNum)`](@ref)
  - [`StatsAPI.dof(::ElasticNetFit)`](@ref)
  - [`residual_count`](@ref)
  - [`elastic_net_counts`](@ref)
  - [`elastic_net_gap!`](@ref)
  - [`StepwiseRegression`](@ref)

# References

  - $(ref_dict[:tibshirani2012]) Remark (The elastic net) after Equation (28), and Remark (The lasso with intercept).
  - $(ref_dict[:hurvich1998]) Equation (2.5). Page 273 cites Section 3.5 of [hastie1990](@cite) for the effective degrees of freedom of a linear smoother, and the residual count above follows the derivation of this docstring. $(ref_dict[:no_original_source])
  - $(ref_dict[:zou2007]) Equation (2.16).
  - $(ref_dict[:hastie2009]) Section 7.6, Equation (7.32).
"""
@concrete struct ElasticNetFit <: AbstractResult
    """
    The coefficients on the columns of the design of the caller, one per column.
    """
    b
    """
    The regularisation strength ``\\gamma`` that the strength rule gave, on the standardised columns when the target has a `ve`.
    """
    gamma
    """
    The effective degrees of freedom of the fit, the trace of the smoother on the active set plus the term of `sdiv`.
    """
    df
    """
    The weighted residual sum of squares of the fit, under the frequency weights of [`kish_frequency_weights`](@ref).
    """
    rss
    """
    The number of observations, the sum of the frequency weights, or the number of rows without weights.
    """
    nobs
    """
    The residual count, the number of rows less ``\\operatorname{tr}(2 \\mathbf{S} - \\mathbf{S}^\\intercal \\mathbf{S})``.
    """
    rdof
    """
    The duality gap of the coefficients, in the units of the objective. The objective is above its minimum by at most the gap, as [`elastic_net_gap!`](@ref) states.
    """
    gap
end
"""
    StatsAPI.dof(m::ElasticNetFit) -> Real
    StatsAPI.nobs(m::ElasticNetFit) -> Real
    StatsAPI.deviance(m::ElasticNetFit) -> Real
    StatsAPI.loglikelihood(m::ElasticNetFit) -> Real
    StatsAPI.aic(m::ElasticNetFit) -> Real
    StatsAPI.aicc(m::ElasticNetFit) -> Real
    StatsAPI.bic(m::ElasticNetFit) -> Real

Return the counts and the scores of a fitted [`ElasticNet`](@ref).

[`ElasticNetFit`](@ref) is not a `StatsAPI.StatisticalModel`, so each score has a method of its own, in the form of `StatsAPI`. The forms match `GLM` for a fitted [`LinearModel`](@ref) under the same weights, with the effective degrees of freedom in place of the rank.

# Mathematical definition

```math
\\begin{align}
k &= \\widehat{\\mathrm{df}} + 1\\,,\\\\
\\ln \\hat{L} &= -\\frac{n}{2} \\left(\\ln \\frac{2 \\pi\\, \\mathrm{RSS}}{n} + 1\\right)\\,,\\\\
\\mathrm{AIC} &= 2k - 2\\ln\\hat{L}\\,,\\\\
\\mathrm{AICC} &= \\mathrm{AIC} + \\frac{2k(k+1)}{n - k - 1}\\,,\\\\
\\mathrm{BIC} &= k\\ln n - 2\\ln\\hat{L}\\,.
\\end{align}
```

Where:

  - ``k``: `StatsAPI.dof`, the effective degrees of freedom plus one for the residual variance.
  - ``\\widehat{\\mathrm{df}}``: `m.df`.
  - ``\\hat{L}``: Maximum of the Gaussian likelihood, at the residual variance ``\\mathrm{RSS} / n``.
  - ``\\mathrm{RSS}``: `StatsAPI.deviance`, the weighted residual sum of squares `m.rss`.
  - ``n``: `StatsAPI.nobs`, `m.nobs`.

Equation (2.5) of [hurvich1998](@cite) states AICc with the residual variance estimated, and `StatsAPI.aicc` is ``n`` times that form plus ``n \\ln 2\\pi``. Equation (2.16) of [zou2007](@cite) writes BIC with a known error variance ``\\sigma^{2}``, as ``\\mathrm{RSS} / (n \\sigma^{2}) + \\ln(n)\\, \\widehat{\\mathrm{df}} / n``. The form here puts the maximum-likelihood estimate ``\\mathrm{RSS} / n`` in place of ``\\sigma^{2}``, as `GLM` does for a fitted [`LinearModel`](@ref).

# Arguments

  - `m`: The fitted model.

# Returns

  - `x::Real`: The count or the score.

# Related

  - [`ElasticNetFit`](@ref)
  - [`STEPWISE_REGRESSION_CRITERIA`](@ref)
  - [`regression_criterion_func`](@ref)

# References

  - $(ref_dict[:hurvich1998]) Equation (2.5).
  - $(ref_dict[:zou2007]) Equation (2.16).
"""
function StatsAPI.dof(m::ElasticNetFit)
    return m.df + 1
end
function StatsAPI.nobs(m::ElasticNetFit)
    return m.nobs
end
function StatsAPI.deviance(m::ElasticNetFit)
    return m.rss
end
function StatsAPI.loglikelihood(m::ElasticNetFit)
    n = m.nobs
    return -n / 2 * (log(2 * pi * m.rss / n) + 1)
end
function StatsAPI.aic(m::ElasticNetFit)
    return -2 * StatsAPI.loglikelihood(m) + 2 * StatsAPI.dof(m)
end
function StatsAPI.aicc(m::ElasticNetFit)
    k = StatsAPI.dof(m)
    n = m.nobs
    return StatsAPI.aic(m) + 2 * k * (k + 1) / (n - k - 1)
end
function StatsAPI.bic(m::ElasticNetFit)
    return -2 * StatsAPI.loglikelihood(m) + StatsAPI.dof(m) * log(m.nobs)
end
"""
    residual_count(m::ElasticNetFit, X::MatNum) -> Real

Return the residual count of a fitted [`ElasticNet`](@ref), `m.rdof`.

[`ElasticNetFit`](@ref) states the count and its derivation. The design does not change it, because the fit already holds the count of its own design.

# Arguments

  - `m`: The fitted model.
  - `X`: The design of the fit, which the method does not read.

# Returns

  - `nu::Real`: `m.rdof`.

# Related

  - [`residual_count`](@ref)
  - [`ElasticNetFit`](@ref)
"""
function residual_count(m::ElasticNetFit, ::MatNum)
    return m.rdof
end
"""
    StatsAPI.coef(m::ElasticNetFit) -> VecNum

Return the coefficients of a fitted [`ElasticNet`](@ref), one per column of the design.

# Arguments

  - `m`: The fitted model.

# Returns

  - `b::VecNum`: `m.b`.

# Related

  - [`ElasticNetFit`](@ref)
  - [`StatsAPI.predict(::ElasticNetFit, ::MatNum)`](@ref)
"""
function StatsAPI.coef(m::ElasticNetFit)
    return m.b
end
"""
    StatsAPI.predict(m::ElasticNetFit, X::MatNum) -> VecNum

Return the fitted response of a fitted [`ElasticNet`](@ref) on a design.

# Arguments

  - `m`: The fitted model.
  - `X`: The design matrix, `observations × regressors`, with the columns of the design of the fit.

# Returns

  - `yhat::VecNum`: `X * m.b`, one entry per row of `X`.

# Related

  - [`ElasticNetFit`](@ref)
  - [`StatsAPI.coef(::ElasticNetFit)`](@ref)
"""
function StatsAPI.predict(m::ElasticNetFit, X::MatNum)
    return X * m.b
end
"""
    elastic_net_design(tgt::ElasticNet, X::MatNum) -> Tuple

Return the standardised design of an [`ElasticNet`](@ref), the design with each row weighted, the scale of the columns, and the weights of the rows.

# Algorithm

 1. When `tgt.ve` is `nothing`, set the scale `s` to `nothing`. Otherwise `s` is the standard deviation of each column of `X` under `tgt.ve`, through [`library_covariance_estimator`](@ref). Put one in place of a zero, and in place of the intercept column `tgt.intercept_col`.
 2. Divide each column of `X` by its entry of `s`, which gives `P`. When `s` is `nothing`, `P` is `X`.
 3. Resolve `tgt.w` against `X` with [`fit_observation_weights`](@ref), and scale it with [`kish_frequency_weights`](@ref), which gives `v`. When `v` is `nothing`, `Q` is `P`. Otherwise multiply each row of `P` by its entry of `v`, which gives `Q`.

# Arguments

  - `tgt`: The regression target.
  - `X`: The design matrix `observations × regressors`.

# Validation

  - $(val_dict[:ofw])

# Returns

  - `(P, Q, s, v)::Tuple`: The standardised design ``\\mathbf{P}``, the weighted design ``\\mathbf{V} \\mathbf{P}``, the scale of the columns or `nothing`, and the frequency weights of the rows or `nothing`.

# Related

  - [`StatsAPI.fit(::ElasticNet, ::MatNum, ::VecNum)`](@ref)
  - [`kish_frequency_weights`](@ref)
"""
function elastic_net_design(tgt::ElasticNet, X::MatNum)
    s = if isnothing(tgt.ve)
        nothing
    else
        sd = map(v -> iszero(v) ? one(v) : v,
                 vec(Statistics.std(library_covariance_estimator(tgt.ve), X; dims = 1)))
        if !isnothing(tgt.intercept_col)
            sd[tgt.intercept_col] = one(eltype(sd))
        end
        sd
    end
    P = isnothing(s) ? X : X ./ transpose(s)
    v = kish_frequency_weights(fit_observation_weights(tgt.w, X))
    Q = isnothing(v) ? P : v .* P
    return P, Q, s, v
end
"""
    elastic_net_problem(tgt::ElasticNet, X::MatNum, y::VecNum) -> Tuple

Return the problem of an [`ElasticNet`](@ref) on a design and a response, the scale of its columns and the limit of its duality gap.

# Algorithm

 1. Build the standardised design `P`, the weighted design `Q`, the scale `s` and the weights `v` with [`elastic_net_design`](@ref).
 2. Mark the penalised columns in `pen`: every column but `tgt.intercept_col`. Compute `nrm2`, the weighted squared norm of each column.
 3. Start from the coefficients `z` at zero and the residual `r` equal to `y`. With an intercept column, fit that column alone first, and take its residual as `r`.
 4. Compute `lim`, the largest duality gap that raises no warning. It is `tgt.gap_tol` times the weighted sum of squares of `r`, plus a rounding term. That term is the rounding unit of the element type times `yy`, the weighted sum of squares of `y`.
 5. Compute `g`, the product of each penalised column of `Q` with `r`.

# Arguments

  - `tgt`: The regression target.
  - `X`: The design matrix `observations × regressors`.
  - `y`: The response vector.

# Validation

  - $(val_dict[:ofw])

# Returns

  - `(prob, s, lim)::Tuple`: The [`ElasticNetProblem`](@ref), the scale of the columns or `nothing`, and the limit of the gap.

# Related

  - [`ElasticNetProblem`](@ref)
  - [`StatsAPI.fit(::ElasticNet, ::MatNum, ::VecNum)`](@ref)
  - [`strength_path`](@ref)
"""
function elastic_net_problem(tgt::ElasticNet, X::MatNum, y::VecNum)
    P, Q, s, v = elastic_net_design(tgt, X)
    n = size(P, 2)
    pen = fill(true, n)
    if !isnothing(tgt.intercept_col)
        pen[tgt.intercept_col] = false
    end
    nrm2 = vec(sum(P .* Q; dims = 1))
    z = zeros(promote_type(eltype(Q), eltype(y)), n)
    r = copyto!(similar(y, eltype(z)), y)
    V = isnothing(v) ? LinearAlgebra.I : LinearAlgebra.Diagonal(v)
    yy = LinearAlgebra.dot(y, V, y)
    if !isnothing(tgt.intercept_col)
        z[tgt.intercept_col] = LinearAlgebra.dot(view(Q, :, tgt.intercept_col), y) /
                               nrm2[tgt.intercept_col]
        r .-= z[tgt.intercept_col] .* view(P, :, tgt.intercept_col)
    end
    lim = tgt.gap_tol * LinearAlgebra.dot(r, V, r) + eps(eltype(z)) * yy
    g = [LinearAlgebra.dot(view(Q, :, k), r) for k in findall(pen)]
    return ElasticNetProblem(P, Q, y, v, pen, nrm2, z, r, g), s, lim
end
"""
    elastic_net_fit(tgt::ElasticNet, prob::ElasticNetProblem, s::Option{<:VecNum}, z::VecNum, lam::Number, ridge::VecNum, lim::Number) -> ElasticNetFit

Return the fitted model of an [`ElasticNet`](@ref) from its coefficients at one strength.

# Algorithm

 1. Compute the residual `res` of the coefficients.
 2. Compute the counts of the fit with [`elastic_net_counts`](@ref), and its duality gap `gap` with [`elastic_net_gap!`](@ref).
 3. Warn with [`warn_elastic_net_gap`](@ref) when `gap` is above `lim`.
 4. Divide the coefficients by `s`, and return them with `lam`, the counts and `gap` in an [`ElasticNetFit`](@ref).

# Arguments

  - `tgt`: The regression target.
  - `prob`: The problem.
  - `s`: The scale of the columns, or `nothing`.
  - `z`: The coefficients on the columns of `prob.P`.
  - `lam`: The strength.
  - `ridge`: The ridge term of each column, zero at the intercept column.
  - `lim`: The largest gap that raises no warning.

# Returns

  - `m::ElasticNetFit`: The fitted model.

# Related

  - [`elastic_net_problem`](@ref)
  - [`StatsAPI.fit(::ElasticNet, ::MatNum, ::VecNum)`](@ref)
  - [`strength_path`](@ref)
"""
function elastic_net_fit(tgt::ElasticNet, prob::ElasticNetProblem, s::Option{<:VecNum},
                         z::VecNum, lam::Number, ridge::VecNum, lim::Number)
    (; P, Q, y, v, penalised, nrm2, g) = prob
    res = P * z
    res .= y .- res
    sys = (; P = P, Q = Q, y = y, z = z, res = res, pen = penalised, ridge = ridge, g = g,
           lam = lam, nrm2 = nrm2, w = v)
    cnt = elastic_net_counts(tgt, sys)
    gap = elastic_net_gap!(tgt, sys, cnt.rss)
    warn_elastic_net_gap(tgt.alg, gap, lim)
    return ElasticNetFit(isnothing(s) ? z : z ./ s, lam, cnt.df, cnt.rss, cnt.nobs,
                         cnt.rdof, gap)
end
"""
    StatsAPI.fit(tgt::ElasticNet, X::MatNum, y::VecNum) -> ElasticNetFit

Fit an [`ElasticNet`](@ref) to the design `X` and the response `y`.

[`ElasticNet`](@ref) states the objective. The fit solves it at one strength, which the strength rule gives, with the algorithm of the target.

# Algorithm

 1. Build the problem `prob`, the scale `s` of the columns and the limit `lim` of the duality gap with [`elastic_net_problem`](@ref).
 2. Compute the strength `lam` with [`penalty_strength`](@ref) from `prob.g`, and refuse one that is negative or not finite. Compute the ridge term `ridge` of each column, zero at the intercept column.
 3. When every entry of `prob.g` is zero, the start point is the optimum. Otherwise compute the threshold `a` of each column, zero at the intercept column, and solve the problem with [`elastic_net_solve`](@ref).
 4. Return the fitted model with [`elastic_net_fit`](@ref), which measures the counts and the duality gap, and warns when the gap is above `lim`.

# Arguments

  - `tgt`: The regression target.
  - `X`: The design matrix `observations × regressors`.
  - `y`: The response vector.

# Validation

  - `0 <= lam < Inf`, whichever rule and algorithm the target holds. A `DomainError` is thrown otherwise. Data with a `NaN` give such a strength under [`MiddleOfPath`](@ref).

# Returns

  - `m::ElasticNetFit`: The fitted model.

# Related

  - [`ElasticNet`](@ref)
  - [`ElasticNetFit`](@ref)
  - [`elastic_net_problem`](@ref)
  - [`elastic_net_solve`](@ref)
  - [`elastic_net_fit`](@ref)
  - [`strength_path`](@ref)
"""
function StatsAPI.fit(tgt::ElasticNet, X::MatNum, y::VecNum)
    prob, s, lim = elastic_net_problem(tgt, X, y)
    (; penalised, z, g) = prob
    lam = penalty_strength(tgt.strength, g, tgt.theta)
    @argcheck(zero(lam) <= lam < Inf,
              DomainError(lam,
                          "the strength rule must return a strength that is not negative and is finite. A NaN in the design or in the response makes MiddleOfPath return NaN"))
    ridge = (lam * (one(tgt.theta) - tgt.theta)) .* penalised
    if !all(iszero, g)
        a = (lam * tgt.theta) .* penalised
        z = elastic_net_solve(tgt.alg, prob, a, ridge)
    end
    return elastic_net_fit(tgt, prob, s, z, lam, ridge, lim)
end
"""
    warn_elastic_net_gap(alg::AbstractElasticNetAlgorithm, gap::Number, lim::Number) -> Nothing

Warns when the duality gap of a fit of an elastic net is not at or below its limit.

A gap of `NaN` comes from coefficients that are not finite, and it warns too.

[`elastic_net_fit`](@ref) calls it after each fit. [`log_limit`](@ref) caps the warnings.

# Arguments

  - `alg`: The algorithm of the fit, which the warning names.
  - `gap`: The duality gap of the fit.
  - `lim`: The largest gap that raises no warning.

# Returns

  - `nothing`.

# Related

  - [`elastic_net_gap!`](@ref)
  - [`ElasticNet`](@ref)
  - [`AbstractElasticNetAlgorithm`](@ref)
"""
function warn_elastic_net_gap(alg::AbstractElasticNetAlgorithm, gap::Number,
                              lim::Number)::Nothing
    # The negation also catches a gap of `NaN`, which compares below no limit.
    if !(gap <= lim)
        @warn("The fit of an ElasticNet did not reach the optimum. Its duality gap is $gap, and the tolerance of the target allows $lim. The coefficients are the ones that $(nameof(typeof(alg))) returned. Give an algorithm that iterates more iterations, use LeastAngleRegression at theta = 1 when it is not the algorithm, give the data a wider element type, or raise gap_tol when this gap is small enough.",
              maxlog = log_limit(:warn), _id = @log_id())
    end
    return nothing
end
"""
    elastic_net_gap!(tgt::ElasticNet, sys::NamedTuple, rss::Number) -> Number

Return the duality gap of the coefficients of a fitted [`ElasticNet`](@ref).

The gap is an upper bound on the distance between the objective at the coefficients and its minimum, and it is zero at the optimum. It holds for every algorithm, because it reads the coefficients alone.

# Mathematical definition

Each vector ``\\boldsymbol{u}`` with ``\\mathbf{P}_{k}^\\intercal \\mathbf{V} \\boldsymbol{u} = 0`` at the intercept column gives a lower bound on the minimum of the objective ``F``,

```math
\\begin{align}
D(\\boldsymbol{u}) &= 2 \\boldsymbol{u}^\\intercal \\mathbf{V} \\boldsymbol{y} - \\boldsymbol{u}^\\intercal \\mathbf{V} \\boldsymbol{u} - \\sum_{k \\in \\mathcal{K}} \\frac{\\max\\left(\\lvert \\mathbf{P}_{k}^\\intercal \\mathbf{V} \\boldsymbol{u} \\rvert - \\gamma \\vartheta, 0\\right)^{2}}{\\gamma (1 - \\vartheta)}\\,.
\\end{align}
```

At ``\\vartheta = 1`` the sum goes, and the bound holds when ``\\lvert \\mathbf{P}_{k}^\\intercal \\mathbf{V} \\boldsymbol{u} \\rvert \\leq \\gamma`` at each penalised column. The function takes ``\\boldsymbol{u} = d\\, \\tilde{\\boldsymbol{r}}``, for which the gap ``F(\\boldsymbol{z}) - D(\\boldsymbol{u})`` is

```math
\\begin{align}
\\tilde{\\boldsymbol{r}} &= \\boldsymbol{r} - m\\, \\mathbf{P}_{0}\\,,\\quad m = \\frac{\\mathbf{P}_{0}^\\intercal \\mathbf{V} \\boldsymbol{r}}{\\mathbf{P}_{0}^\\intercal \\mathbf{V} \\mathbf{P}_{0}}\\,,\\quad c_{k} = \\mathbf{P}_{k}^\\intercal \\mathbf{V} \\tilde{\\boldsymbol{r}}\\,,\\\\
F(\\boldsymbol{z}) - D(\\boldsymbol{u}) &= m^{2}\\, \\mathbf{P}_{0}^\\intercal \\mathbf{V} \\mathbf{P}_{0} + (1 - d)^{2}\\, \\tilde{\\boldsymbol{r}}^\\intercal \\mathbf{V} \\tilde{\\boldsymbol{r}}\\\\
&\\quad + \\sum_{k \\in \\mathcal{K}} \\left( \\gamma \\left(2 \\vartheta \\lvert z_{k} \\rvert + (1 - \\vartheta) z_{k}^{2}\\right) - 2 d\\, z_{k} c_{k} + \\frac{\\max\\left(d \\lvert c_{k} \\rvert - \\gamma \\vartheta, 0\\right)^{2}}{\\gamma (1 - \\vartheta)} \\right)\\,.
\\end{align}
```

Where:

  - ``F``: Objective of [`ElasticNet`](@ref).
  - ``D``: Dual objective.
  - ``\\boldsymbol{r}``: Residual of the coefficients, ``\\boldsymbol{y} - \\mathbf{P} \\boldsymbol{z}``.
  - ``\\mathbf{P}_{0}``: Intercept column. Without one, ``m = 0`` and ``\\tilde{\\boldsymbol{r}} = \\boldsymbol{r}``.
  - ``d``: Scale of the dual point. The scale ``\\min(1, \\gamma \\vartheta / \\max_{k} \\lvert c_{k} \\rvert)`` serves every ``\\vartheta``, and the last term is then zero. For ``\\vartheta < 1`` the scale one is valid too, and the gap is the smaller of the two.
  - $(math_dict[:z_enet])
  - $(math_dict[:P_enet])
  - $(math_dict[:V_enet])
  - $(math_dict[:y_enet])
  - $(math_dict[:gamma_enet])
  - $(math_dict[:theta_enet])
  - $(math_dict[:K_enet])

Each term of the gap is non-negative, so the form subtracts no two large numbers. At ``\\gamma = 0`` the objective is the least-squares loss, and the gap is ``m^{2}\\, \\mathbf{P}_{0}^\\intercal \\mathbf{V} \\mathbf{P}_{0} + \\boldsymbol{c}^\\intercal \\left(\\mathbf{P}^\\intercal \\mathbf{V} \\mathbf{P}\\right)^{+} \\boldsymbol{c}``.

# Algorithm

 1. With an intercept column, take `m`, the coefficient of `sys.res` on that column, and remove `m` times the column from `sys.res`. Call the squared norm of the part that went `ga`.
 2. Take `c`, the product of the transpose of `sys.Q` with `sys.res`.
 3. When the strength is zero, return `ga` plus the quadratic form of `c` in the pseudo-inverse of the weighted Gram matrix of the design.
 4. Take the scale `d` that puts every column at or below the threshold. Add the terms of the definition at the scale one, which gives `gap_1`, and at the scale `d`, which gives `gap_d`.
 5. Return the smaller of the two, or `gap_d` alone at `theta = 1`. Return zero when rounding makes it negative.

# Arguments

  - `tgt`: The regression target.
  - `sys`: The fit, as the `# Interfaces` section of [`AbstractStrengthDivergence`](@ref) states it, without `A` and `Mi`. The function changes `sys.res`.
  - `rss`: The weighted residual sum of squares of the fit.

# Returns

  - `gap::Number`: The duality gap, in the units of the objective of [`ElasticNet`](@ref).

# Related

  - [`StatsAPI.fit(::ElasticNet, ::MatNum, ::VecNum)`](@ref)
  - [`ElasticNetFit`](@ref)
  - [`elastic_net_counts`](@ref)
"""
function elastic_net_gap!(tgt::ElasticNet, sys::NamedTuple, rss::Number)
    (; P, Q, z, res, pen, lam, nrm2) = sys
    (; theta, intercept_col) = tgt
    ga = zero(rss)
    if !isnothing(intercept_col)
        m = LinearAlgebra.dot(view(Q, :, intercept_col), res) / nrm2[intercept_col]
        res .-= m .* view(P, :, intercept_col)
        ga = m^2 * nrm2[intercept_col]
    end
    c = transpose(Q) * res
    if iszero(lam)
        return ga + LinearAlgebra.dot(c, LinearAlgebra.pinv(transpose(Q) * P), c)
    end
    a = lam * theta
    b = lam * (one(theta) - theta)
    cmax = maximum(abs, c)
    d = cmax <= a ? one(a / cmax) : a / cmax
    gap_1 = ga + zero(d)
    gap_d = ga + (one(d) - d)^2 * (rss - ga)
    for k in eachindex(z)
        if pen[k]
            h = 2 * a * abs(z[k]) + b * z[k]^2
            gap_d += h - 2 * d * z[k] * c[k]
            gap_1 += h - 2 * z[k] * c[k]
            if !isone(theta)
                gap_1 += max(abs(c[k]) - a, zero(a))^2 / b
            end
        end
    end
    # At `theta = 1` the residual is a dual point only when no column is above the threshold,
    # and `d` is then one.
    gap = isone(theta) ? gap_d : min(gap_1, gap_d)
    return max(gap, zero(gap))
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the counts of a fitted elastic net and its weighted residual sum of squares.

This type is an implementation detail and is not intended for direct use. [`elastic_net_counts`](@ref) makes it, and [`elastic_net_fit`](@ref) copies its fields into the [`ElasticNetFit`](@ref) that it returns. [`ElasticNetFit`](@ref) states each count and its derivation.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`elastic_net_counts`](@ref)
  - [`ElasticNetFit`](@ref)
"""
@concrete struct ElasticNetCounts
    """
    `df`: The effective degrees of freedom of the fit, the trace of the smoother on the active set plus the term of `sdiv`.
    """
    df
    """
    `rss`: The weighted residual sum of squares of the fit, under the frequency weights of [`kish_frequency_weights`](@ref).
    """
    rss
    """
    `nobs`: The number of observations, the sum of the frequency weights, or the number of rows without weights.
    """
    nobs
    """
    `rdof`: The residual count, the number of rows less ``\\operatorname{tr}(2 \\mathbf{S} - \\mathbf{S}^\\intercal \\mathbf{S})``.
    """
    rdof
end
"""
    elastic_net_counts(tgt::ElasticNet, sys::NamedTuple) -> ElasticNetCounts

Return the effective degrees of freedom, the weighted residual sum of squares, the number of observations and the residual count of a fitted [`ElasticNet`](@ref).

[`ElasticNetFit`](@ref) states the counts and their derivation. The method reads them off the equations of the active set that [`elastic_net_polish`](@ref) solves. It needs the pseudo-inverse of one matrix with one row per active column.

# Mathematical definition

```math
\\begin{align}
\\mathbf{B} &= \\mathbf{M}^{-1} \\mathbf{P}_{\\mathcal{A}}^\\intercal \\mathbf{V} \\mathbf{P}_{\\mathcal{A}}\\,,\\quad \\mathbf{M} = \\mathbf{P}_{\\mathcal{A}}^\\intercal \\mathbf{V} \\mathbf{P}_{\\mathcal{A}} + \\gamma (1 - \\vartheta) \\mathbf{D}_{\\mathcal{A}}\\,,\\\\
\\operatorname{tr}(\\mathbf{H}) &= \\operatorname{tr}(\\mathbf{B})\\,,\\quad \\operatorname{tr}(\\mathbf{S}^\\intercal \\mathbf{S}) = \\operatorname{tr}(\\mathbf{B}^{2})\\,.
\\end{align}
```

Where:

  - ``\\mathbf{B}``: Matrix with one row and one column per active column. It has the nonzero eigenvalues of ``\\mathbf{H}``.
  - ``\\mathbf{M}``: Matrix of the equations of the active set.
  - ``\\mathbf{H}``, ``\\mathbf{S}``: Smoother of the fit and smoother of the weighted rows, as [`ElasticNetFit`](@ref) states them.
  - ``\\mathbf{P}_{\\mathcal{A}}``: Columns of the active set.
  - ``\\mathbf{D}_{\\mathcal{A}}``: Diagonal matrix with one for each penalised column of the active set and zero for the intercept column.
  - $(math_dict[:V_enet])
  - $(math_dict[:gamma_enet])
  - $(math_dict[:theta_enet])

The trace is invariant under a cyclic permutation, so ``\\operatorname{tr}(\\mathbf{H}) = \\operatorname{tr}(\\mathbf{B})``. ``\\mathbf{S}`` is symmetric, and ``\\mathbf{S}^{2}`` has the trace of ``\\mathbf{B}^{2}`` too.

# Algorithm

 1. Find `A`, the indices of the nonzero coefficients of `sys.z` and of the column that `sys.pen` does not penalise.
 2. Build the matrix of the equations of the active set, and take its pseudo-inverse `Mi`. For `theta < 1` the matrix is positive definite, and `Mi` is its inverse. At `theta = 1` the matrix is singular when the active set holds more columns than there are observations. Then `B` is the projection onto the row space of the active columns, and its trace is their rank. An LU solve of such a matrix does not always fail, and it returns rounding noise in place of the rank.
 3. Multiply `Mi` by the weighted Gram matrix of the active set, which gives `B`. Take `tH`, the trace of `B`.
 4. Add the term of `tgt.sdiv` to `tH` with [`strength_divergence`](@ref), which gives `df`.
 5. Compute the weighted residual sum of squares `rss` of `sys.res` and the number of observations `nobs` under `sys.w`.
 6. Take the residual count `rdof`, the number of rows less `2 tH - tr(B^2)`.

# Arguments

  - `tgt`: The regression target.
  - `sys`: The fit, as the `# Interfaces` section of [`AbstractStrengthDivergence`](@ref) states it, without `A` and `Mi`.

# Returns

  - `cnt::ElasticNetCounts`: The counts that [`ElasticNetFit`](@ref) holds.

# Related

  - [`ElasticNetCounts`](@ref)
  - [`ElasticNetFit`](@ref)
  - [`StatsAPI.fit(::ElasticNet, ::MatNum, ::VecNum)`](@ref)
  - [`strength_divergence`](@ref)
  - [`elastic_net_polish`](@ref)
"""
function elastic_net_counts(tgt::ElasticNet, sys::NamedTuple)
    (; P, Q, z, res, pen, ridge, w) = sys
    A = findall(k -> !iszero(z[k]) || !pen[k], eachindex(z))
    G = transpose(view(Q, :, A)) * view(P, :, A)
    Mi = LinearAlgebra.pinv(G + LinearAlgebra.Diagonal(view(ridge, A)))
    B = Mi * G
    tH = LinearAlgebra.tr(B)
    df = tH + strength_divergence(tgt.sdiv, tgt, (; sys..., A = A, Mi = Mi))
    rss = isnothing(w) ? sum(abs2, res) : LinearAlgebra.dot(w, abs2.(res))
    nobs = observation_weight_count(w, size(P, 1))
    rdof = size(P, 1) - (2 * tH - LinearAlgebra.dot(B, transpose(B)))
    return ElasticNetCounts(df, rss, nobs, rdof)
end
"""
    strength_divergence(sdiv::Nothing, tgt::ElasticNet, sys::NamedTuple) -> Real
    strength_divergence(sdiv::StrengthDivergence, tgt::ElasticNet, sys::NamedTuple) -> Real

Return the term that a strength rule which reads the response adds to the effective degrees of freedom of an [`ElasticNet`](@ref).

[`StrengthDivergence`](@ref) states the term. The `# Interfaces` section of [`AbstractStrengthDivergence`](@ref) states `sys` and the method that a rule of the caller adds.

# Algorithm

The method that Julia selects is the algorithm.

 1. `nothing`: return zero, so the count is the trace of the smoother.
 2. [`StrengthDivergence`](@ref): take `dg`, the gradient of the strength with [`penalty_strength_gradient`](@ref). Multiply the pseudo-inverse `sys.Mi` by `(1 - theta) z + theta sign(z)` on the penalised columns of the active set, zero at the intercept column. The negative of the product is the derivative of the active coefficients in the strength. Multiply the active columns of `P` by that derivative, which gives `v`, the derivative of the fitted response. With an intercept column, remove from `v` its weighted projection onto that column. Return the product of `dg` with the penalised columns of `Q` and `v`.

# Arguments

  - `sdiv`: The rule, or `nothing`.
  - `tgt`: The regression target.
  - `sys`: The fit.

# Returns

  - `t::Real`: The term, ``\\nabla_{\\boldsymbol{y}} \\gamma^{\\intercal} \\partial \\hat{\\boldsymbol{\\mu}} / \\partial \\gamma``.

# Related

  - [`AbstractStrengthDivergence`](@ref)
  - [`StrengthDivergence`](@ref)
  - [`elastic_net_counts`](@ref)
  - [`penalty_strength_gradient`](@ref)
"""
function strength_divergence(::Nothing, ::ElasticNet, sys::NamedTuple)
    return zero(eltype(sys.z))
end
function strength_divergence(::StrengthDivergence, tgt::ElasticNet, sys::NamedTuple)
    (; P, Q, z, pen, g, nrm2, A, Mi) = sys
    dg = penalty_strength_gradient(tgt.strength, g, tgt.theta)
    zA = z[A]
    pA = pen[A]
    dz = -(Mi * (((one(tgt.theta) - tgt.theta) .* zA .+ tgt.theta .* sign.(zA)) .* pA))
    v = view(P, :, A) * dz
    if !isnothing(tgt.intercept_col)
        v .-= (LinearAlgebra.dot(view(Q, :, tgt.intercept_col), v) /
               nrm2[tgt.intercept_col]) .* view(P, :, tgt.intercept_col)
    end
    return LinearAlgebra.dot(dg, transpose(view(Q, :, pen)) * v)
end

export ElasticNet, Lasso
public AbstractElasticNetAlgorithm, ElasticNetProblem, strength_divergence
