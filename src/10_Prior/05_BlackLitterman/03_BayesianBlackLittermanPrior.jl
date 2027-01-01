"""
$(DocStringExtensions.TYPEDEF)

Bayesian Black-Litterman prior estimator for asset returns.

`BayesianBlackLittermanPrior` is a low order prior estimator. It applies views to the factors of a factor prior, and it updates the factor distribution by Bayes' rule. The asset moments are the posterior predictive distribution that the factor model gives.

The model and the posterior equations follow [cajas2025](@citet), who follows [kolmritter2016](@citet). [cajas2025](@citet) writes the view error covariance as ``\\tau\\mathbf{\\Sigma}_f``. The library uses ``\\tau\\,\\mathrm{Diag}(\\mathbf{P}\\mathbf{\\Sigma}_f\\mathbf{P}^\\intercal)``, which has one row per view. [cajas2025](@citet) has no regression intercept. The library adds the intercept ``\\boldsymbol{b}`` to the posterior asset mean.

A field typed [`TD`](@ref) or [`TD_Option`](@ref) can hold a [`TimeDependent`](@ref) per-fold schedule in place of a static value. The fold loop of an optimiser that holds the estimator resolves each schedule at each fold. A fit with no fold sets each one to its static default, or to the `default` of its schedule, see [`reset_time_dependent_fields`](@ref). `views` and `sets` have no static default. A schedule in one of them needs a `default` to reach a fit with no fold.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    BayesianBlackLittermanPrior(;
        pe::AbstractLowOrderPriorEstimator_Factor_AssetFactor = FactorPrior(;
            pe = EmpiricalPrior(;
                me = EquilibriumExpectedReturns()
            )
        ),
        f_mp::AbstractMatrixProcessingEstimator = MatrixProcessing(),
        mp::AbstractMatrixProcessingEstimator = MatrixProcessing(),
        views::TD{<:Lc_BLV},
        sets::TD_Option{<:UniverseSets} = nothing,
        views_conf::TD_Option{<:Num_VecNum} = nothing,
        constant::AbstractConstantViewRule = EqualVarianceConstants(),
        rf::TD{<:Number} = 0.0,
        tau::TD_Option{<:Number} = nothing,
        horizon_lift::AbstractHorizonLift = CompoundedHorizonLift(),
        view_period::AbstractViewPeriod = OnePeriodViews(),
        cache::Option{<:AbstractPartialFitState} = nothing,
        x_src::Option{<:AbstractReturnsSource} = nothing
    ) -> BayesianBlackLittermanPrior

Keywords correspond to the struct's fields.

## Composition: what this estimator forwards

The estimator applies the views to the **factors**, and the views reach the assets through the regression loadings. So the estimator gives a posterior for both blocks. It forwards the wrapped prior whole, with these changes:

  - `mu` and `sigma` are the asset posterior. The estimator **drops** `chol`, because the posterior covariance replaces the covariance that `chol` factorises.
  - The factor block `f_pr` holds the **posterior** factor moments, `mu_hat` and the inverse of the posterior precision, processed by `f_mp`. The estimator drops its `chol` for the same reason. Its `w` and the diagnostics of that weighting forward with no change, because the views do not change the observation axis.
  - All other fields forward. `X` is the `X` of the wrapped prior with no change, so `w`, `ens`, `kld` and `ow` still describe the axis of their fit. `rr` is a regression over data that the views do not change.

Both blocks are posterior, so the returned prior result is **internally consistent**: `mu == rr.M * f_pr.mu + rr.b + rf` holds when `horizon` is `nothing`. At the default `rf = 0.0`, this is the plain identity. On a `250 × 5` sample over three factors at `rf = 0.03`, the largest difference between the two sides is `1.4e-17`. [`FactorBlackLittermanPrior`](@ref) satisfies the identity too, for the same reason. The other two members do not. See the warnings on [`BlackLittermanPrior`](@ref) and [`AugmentedBlackLittermanPrior`](@ref).

With a `horizon`, the projection is the lift that `horizon_lift` states.

## The period of the views

When the wrapped prior has a `horizon`, `view_period` states the period of the views and of `rf`. [`OnePeriodViews`](@ref), the default, updates the one-period image of the factor moments, and the posterior factor moments then compound to the horizon. [`HorizonViews`](@ref) updates the factor moments over the horizon.

The posterior factor covariance is the covariance of the factor returns. Each period takes a new draw from it, and it compounds as a covariance of returns does. The moments over the horizon are right under that meaning alone. Under one draw that holds for the whole horizon, the covariance over the horizon is much larger than the one of this prior. The other three members keep the error of the mean apart, see [`compounded_posterior`](@ref).

!!! warning

    The update weighs the view uncertainty against the covariance of the factor returns, which holds no `tau`. In this member alone, `tau` then moves the posterior mean under the default view uncertainty. The default `tau` is `1/T` for each `view_period`, and not `horizon/T` as in the other three members.

    The view uncertainty and the covariance of the factor returns then grow with the horizon at one rate. The posterior of an opinion over the horizon is then close to the posterior of the same opinion over one period. The gap grows with the horizon, because the update is linear and compounding is not. [`OnePeriodViews`](@ref) is the exact form for an opinion over one period.

!!! warning

    The returned `mu` and `sigma` are the Black-Litterman posterior, but `w` is the observation weighting of the **wrapped prior**, forwarded with no change. Black-Litterman gives no posterior over the observations, so no weighting that agrees with the posterior exists. If the estimator drops `w`, the unweighted empirical distribution takes its place, and that is further from the weights that the caller computed. So `pr.w`, `pr.ens`, `pr.kld` and `pr.ow` describe the prior, not the posterior.

## What this estimator refuses

The update inverts the factor covariance of the wrapped prior twice, so it needs a factor axis of full rank. A factor model that states a re-based Factor Family through [`has_family_rebasis`](@ref) carries `f_pr` on the **raw** axis. The re-basis makes that axis a linear image of a smaller axis, so the covariance on it is singular. The estimator refuses such a prior result with an `ArgumentError` that names the wrapped estimator.

The inversion **raises no error** on such a matrix. It returns entries of the order of `1e18`, and the update continues to a posterior with the same scale as the prior. A caller who reads the result sees no sign that it is meaningless. For this reason, the refusal reads what the result *states* and does not test its rank, and it raises an error, not a warning.

[`HighOrderFactorPriorEstimator`](@ref) accepts the same prior result, because it projects through `rr.M` and does not invert the factor covariance.

## The views are written on the factor axis

`views` resolves against `sets.dict[sets.tfkey]`, the factor axis that [`UniverseSets`](@ref) declares. The Bayesian update changes the factor distribution, and the assets get the update through the loadings. The asset axis is still necessary, because every `UniverseSets` carries one, and [`port_opt_view`](@ref) slices it. The factor entries come back with no change, so this field is `@vprop` and needs no exemption.

`sets.dict[sets.tfkey]` must name the columns of `F` **in order**. [`factor_universe`](@ref) checks it. When the axis is missing or has the wrong length, the error names the factor axis, not the asset axis.

## Validation

  - If `views` is a [`LinearConstraintEstimator`](@ref), `!isnothing(sets)`.
  - If `views_conf` is not `nothing`, [`assert_bl_views_conf`](@ref) checks `views_conf`.
  - If `constant` names its ratios, `!isnothing(sets)`.
  - If `tau` is not `nothing`, `tau > 0`.
  - Each entry of a schedule meets the rules, see [`assert_time_dependent_substitution`](@ref). The rebuild at each fold checks the rules again.
  - `x_src` is `nothing`, `DataSource()` or `ExcessSource()`, see [`assert_returns_source`](@ref).
  - The `x_src` of `pe` is `nothing`, because the prior picks the returns that it reads, see [`assert_inner_reader`](@ref).

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `pe`: Recursively updated through [`factory`](@ref).
  - `cache`: Carried unchanged through [`factory`](@ref).

## View parameters

[`port_opt_view`](@ref) takes the view of these `@vprop` fields at the selected indices:

  - `pe`: Recursively viewed through [`port_opt_view`](@ref).
  - `sets`: Sliced to the selected indices through [`port_opt_view`](@ref).
  - `cache`: Sliced to the selected assets through [`port_opt_view`](@ref).

# Examples

```jldoctest
julia> BayesianBlackLittermanPrior(;
                                   sets = UniverseSets(;
                                                       dict = Dict("nx" => ["A", "B", "C"],
                                                                   "nf" => ["F1", "F2"])),
                                   views = LinearConstraintEstimator(;
                                                                     val = ["F1 == 0.03",
                                                                            "F2 == 0.04"]))
BayesianBlackLittermanPrior
            pe ┼ FactorPrior
               │             pe ┼ EmpiricalPrior
               │                │           ce ┼ PortfolioOptimisersCovariance
               │                │              │   ce ┼ Covariance
               │                │              │      │          me ┼ SimpleExpectedReturns
               │                │              │      │             │   w ┴ nothing
               │                │              │      │          ce ┼ GeneralCovariance
               │                │              │      │             │   ce ┼ StatsBase.SimpleCovariance: StatsBase.SimpleCovariance(true)
               │                │              │      │             │    w ┴ nothing
               │                │              │      │   deviation ┼ FullDeviation()
               │                │              │      │           w ┴ nothing
               │                │              │   mp ┼ MatrixProcessing
               │                │              │      │      pdm ┼ PositiveDefinite
               │                │              │      │          │      alg ┼ UnionAll: NearestCorrelationMatrix.Newton
               │                │              │      │          │   kwargs ┴ @NamedTuple{}: NamedTuple()
               │                │              │      │       dn ┼ nothing
               │                │              │      │       dt ┼ nothing
               │                │              │      │   custom ┼ nothing
               │                │              │      │    order ┴ NTuple{4, Symbol}: (:pdm, :dn, :dt, :custom)
               │                │           me ┼ EquilibriumExpectedReturns
               │                │              │   ce ┼ PortfolioOptimisersCovariance
               │                │              │      │   ce ┼ Covariance
               │                │              │      │      │          me ┼ SimpleExpectedReturns
               │                │              │      │      │             │   w ┴ nothing
               │                │              │      │      │          ce ┼ GeneralCovariance
               │                │              │      │      │             │   ce ┼ StatsBase.SimpleCovariance: StatsBase.SimpleCovariance(true)
               │                │              │      │      │             │    w ┴ nothing
               │                │              │      │      │   deviation ┼ FullDeviation()
               │                │              │      │      │           w ┴ nothing
               │                │              │      │   mp ┼ MatrixProcessing
               │                │              │      │      │      pdm ┼ PositiveDefinite
               │                │              │      │      │          │      alg ┼ UnionAll: NearestCorrelationMatrix.Newton
               │                │              │      │      │          │   kwargs ┴ @NamedTuple{}: NamedTuple()
               │                │              │      │      │       dn ┼ nothing
               │                │              │      │      │       dt ┼ nothing
               │                │              │      │      │   custom ┼ nothing
               │                │              │      │      │    order ┴ NTuple{4, Symbol}: (:pdm, :dn, :dt, :custom)
               │                │              │    w ┼ nothing
               │                │              │    l ┴ Int64: 1
               │                │      horizon ┼ nothing
               │                │   fill_limit ┼ nothing
               │                │        x_src ┴ nothing
               │             mp ┼ MatrixProcessing
               │                │      pdm ┼ PositiveDefinite
               │                │          │      alg ┼ UnionAll: NearestCorrelationMatrix.Newton
               │                │          │   kwargs ┴ @NamedTuple{}: NamedTuple()
               │                │       dn ┼ nothing
               │                │       dt ┼ nothing
               │                │   custom ┼ nothing
               │                │    order ┴ NTuple{4, Symbol}: (:pdm, :dn, :dt, :custom)
               │             re ┼ StepwiseRegression
               │                │        crit ┼ PValue
               │                │             │   alpha ┴ Float64: 0.05
               │                │   direction ┼ ForwardSelection()
               │                │      target ┼ LinearModel
               │                │             │   kwargs ┴ @NamedTuple{}: NamedTuple()
               │                │      choice ┼ BatchChoice()
               │                │    included ┼ nothing
               │                │       x_src ┴ nothing
               │             ve ┼ SimpleVariance
               │                │          me ┼ SimpleExpectedReturns
               │                │             │   w ┴ nothing
               │                │           w ┼ nothing
               │                │   corrected ┴ Bool: true
               │            rsd ┼ Bool: true
               │       mtx_sqrt ┼ EigenFallbackSquareRoot()
               │   horizon_lift ┼ CompoundedHorizonLift()
               │          x_src ┴ nothing
          f_mp ┼ MatrixProcessing
               │      pdm ┼ PositiveDefinite
               │          │      alg ┼ UnionAll: NearestCorrelationMatrix.Newton
               │          │   kwargs ┴ @NamedTuple{}: NamedTuple()
               │       dn ┼ nothing
               │       dt ┼ nothing
               │   custom ┼ nothing
               │    order ┴ NTuple{4, Symbol}: (:pdm, :dn, :dt, :custom)
            mp ┼ MatrixProcessing
               │      pdm ┼ PositiveDefinite
               │          │      alg ┼ UnionAll: NearestCorrelationMatrix.Newton
               │          │   kwargs ┴ @NamedTuple{}: NamedTuple()
               │       dn ┼ nothing
               │       dt ┼ nothing
               │   custom ┼ nothing
               │    order ┴ NTuple{4, Symbol}: (:pdm, :dn, :dt, :custom)
         views ┼ LinearConstraintEstimator
               │   val ┼ Vector{String}: ["F1 == 0.03", "F2 == 0.04"]
               │   key ┴ nothing
          sets ┼ UniverseSets
               │     xkey ┼ String: "nx"
               │    uxkey ┼ String: "ux"
               │    tfkey ┼ String: "nf"
               │   utfkey ┼ String: "uf"
               │    cfkey ┼ String: "ncf"
               │   ucfkey ┼ String: "ucf"
               │    nikey ┼ String: "ni"
               │     dict ┴ Dict{String, Vector{String}}: Dict("nf" => ["F1", "F2"], "nx" => ["A", "B", "C"])
    views_conf ┼ nothing
      constant ┼ EqualVarianceConstants()
            rf ┼ Float64: 0.0
           tau ┼ nothing
  horizon_lift ┼ CompoundedHorizonLift()
   view_period ┼ OnePeriodViews()
         x_src ┴ nothing
```

## The incremental fit

This prior has no exact incremental recursion, and it takes the online step by a **refit from a sample buffer**. [`Online`](@ref) seeds `cache`, and [`partial_fit!`](@ref) adds each observation to it with no change. The [`prior`](@ref) method with one argument then runs the batch verb of this estimator over the rows that the buffer kept. The result is the batch fit over those rows, and a `max_history` on the wrapper sets the window of the whole fit.

`cache` goes through the three propagation channels as every partial-fit state does. [`factory`](@ref) carries it with no change, and [`port_opt_view`](@ref) cuts it to the selected assets. [`obs_weights_view`](@ref) drops it, because a state has no cut on the observation axis. The show method does not print `cache`, because a buffer that changes at each step is not part of the configuration.

# Related

  - [`AbstractLowOrderPriorEstimator_Factor`](@ref)
  - [`FactorPrior`](@ref)
  - [`BlackLittermanViews`](@ref)
  - [`UniverseSets`](@ref)
  - [`LowOrderPrior`](@ref)
  - [`prior`](@ref)
  - [`factory`](@ref)
  - [`port_opt_view`](@ref)

# References

  - $(ref_dict[:kolmritter2016])
  - $(ref_dict[:cajas2025]) Section 5.3, Equations 5.23, 5.34 and 5.35. $(ref_dict[:no_original_source])
"""
@propagatable @concrete struct BayesianBlackLittermanPrior <:
                               AbstractLowOrderPriorEstimator_Factor
    """
    $(field_dict[:pe])
    """
    @fprop @vprop pe
    """
    $(field_dict[:f_mp])
    """
    f_mp
    """
    $(field_dict[:mp])
    """
    mp
    """
    $(field_dict[:views])
    """
    views
    """
    $(field_dict[:sets_f])
    """
    @vprop sets
    """
    $(field_dict[:views_conf])
    """
    views_conf
    """
    $(field_dict[:bl_constant_f])
    """
    constant
    """
    $(field_dict[:bl_rf])
    """
    rf
    """
    $(field_dict[:tau])
    """
    tau
    """
    $(field_dict[:horizon_lift])
    """
    horizon_lift
    """
    $(field_dict[:view_period])
    """
    view_period
    """
    $(field_dict[:pfcache])
    """
    @fprop @vprop cache
    """
    $(field_dict[:x_src_pe])
    """
    x_src
    function BayesianBlackLittermanPrior(pe::AbstractLowOrderPriorEstimator_Factor_AssetFactor,
                                         f_mp::AbstractMatrixProcessingEstimator,
                                         mp::AbstractMatrixProcessingEstimator,
                                         views::TD{<:Lc_BLV},
                                         sets::TD_Option{<:UniverseSets},
                                         views_conf::TD_Option{<:Num_VecNum},
                                         constant::AbstractConstantViewRule,
                                         rf::TD{<:Number}, tau::TD_Option{<:Number},
                                         horizon_lift::AbstractHorizonLift,
                                         view_period::AbstractViewPeriod,
                                         cache::Option{<:AbstractPartialFitState},
                                         x_src::Option{<:AbstractReturnsSource})
        assert_returns_source(x_src, DATA_RETURNS_SOURCES, :BayesianBlackLittermanPrior)
        assert_inner_reader(pe, :pe, :BayesianBlackLittermanPrior)
        assert_bl(views, sets, views_conf, constant, tau)
        assert_time_dependent_substitution(BayesianBlackLittermanPrior,
                                           (; pe, f_mp, mp, views, sets, views_conf,
                                            constant, rf, tau, horizon_lift, view_period,
                                            cache, x_src),
                                           time_dependent_field_defaults(BayesianBlackLittermanPrior))
        return new{typeof(pe), typeof(f_mp), typeof(mp), typeof(views), typeof(sets),
                   typeof(views_conf), typeof(constant), typeof(rf), typeof(tau),
                   typeof(horizon_lift), typeof(view_period), typeof(cache), typeof(x_src)}(pe,
                                                                                            f_mp,
                                                                                            mp,
                                                                                            views,
                                                                                            sets,
                                                                                            views_conf,
                                                                                            constant,
                                                                                            rf,
                                                                                            tau,
                                                                                            horizon_lift,
                                                                                            view_period,
                                                                                            cache,
                                                                                            x_src)
    end
end
function BayesianBlackLittermanPrior(;
                                     pe::AbstractLowOrderPriorEstimator_Factor_AssetFactor = FactorPrior(;
                                                                                                         pe = EmpiricalPrior(;
                                                                                                                             me = EquilibriumExpectedReturns())),
                                     f_mp::AbstractMatrixProcessingEstimator = MatrixProcessing(),
                                     mp::AbstractMatrixProcessingEstimator = MatrixProcessing(),
                                     views::TD{<:Lc_BLV},
                                     sets::TD_Option{<:UniverseSets} = nothing,
                                     views_conf::TD_Option{<:Num_VecNum} = nothing,
                                     constant::AbstractConstantViewRule = EqualVarianceConstants(),
                                     rf::TD{<:Number} = 0.0,
                                     tau::TD_Option{<:Number} = nothing,
                                     horizon_lift::AbstractHorizonLift = CompoundedHorizonLift(),
                                     view_period::AbstractViewPeriod = OnePeriodViews(),
                                     cache::Option{<:AbstractPartialFitState} = nothing,
                                     x_src::Option{<:AbstractReturnsSource} = nothing)::BayesianBlackLittermanPrior
    return BayesianBlackLittermanPrior(pe, f_mp, mp, views, sets, views_conf, constant, rf,
                                       tau, horizon_lift, view_period, cache, x_src)
end
function time_dependent_field_defaults(::Type{<:BayesianBlackLittermanPrior})::NamedTuple
    return (; views = NoDefault(), sets = NoDefault(), rf = 0.0)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Give every field of a [`BayesianBlackLittermanPrior`](@ref) to print, except `cache`.

The state in `cache` changes at each step of an incremental fit, and it is not part of the configuration. Each site that prints the estimator also prints this state, unless this method leaves it out. Set `set_show_nothing_fields!(:BayesianBlackLittermanPrior, true)` to print it.

# Arguments

  - `::BayesianBlackLittermanPrior`: Prior estimator, read for its type alone.

# Returns

  - `fields::Tuple`: The field names to render, which is `(:pe, :f_mp, :mp, :views, :sets, :views_conf, :constant, :rf, :tau, :horizon_lift, :view_period, :x_src)`.

# Related

  - [`BayesianBlackLittermanPrior`](@ref)
  - [`show_fields`](@ref)
  - [`set_show_nothing_fields!`](@ref)
"""
function show_fields(::BayesianBlackLittermanPrior)
    return (:pe, :f_mp, :mp, :views, :sets, :views_conf, :constant, :rf, :tau,
            :horizon_lift, :view_period, :x_src)
end
# Expose `:me` and `:ce` from the embedded prior estimator `pe` for transparent access
# (see [`@forward_properties`](@ref)).
@forward_properties BayesianBlackLittermanPrior begin
    forward(pe, me, ce)
end
"""
    prior(pe::BayesianBlackLittermanPrior, X::MatNum, F::MatNum,
          pnl::Option{<:AssetPanel} = nothing; dims::Int = 1, strict::Bool = false,
          kwargs...)

Compute Bayesian Black-Litterman prior moments for asset returns.

`prior` fits the wrapped factor prior, and it updates the factor distribution with the factor views by Bayes' rule. The asset moments are the posterior predictive distribution of the factor model.

When `pe.tau` is `nothing`, the blending parameter is `1/T`, where `T` is the effective number of observations of the factor mean, `pr.f_pr.eoc[1]` of the wrapped prior. It is the number of observations of the oriented `F` when the factor prior states no count. `pe.rf` reaches the result once, on the posterior asset expected returns. [`apply_rf`](@ref) owns that rule, and the factor block never carries the rate. This is the one Black-Litterman member that does not call [`vanilla_posteriors`](@ref). Its update is the conditional posterior of the factor parameter. The asset moments are a posterior predictive distribution, not a second run of the master equations.

# Mathematical definition

This is **not** the classic Black-Litterman update on the assets. The views apply to the factor parameter ``\\boldsymbol{\\theta}``, and the asset moments are the posterior *predictive* distribution of the factor model. The model is:

```math
\\begin{align}
\\boldsymbol{r} &\\sim \\mathcal{N}(\\mathbf{M}\\boldsymbol{\\theta} + \\boldsymbol{b},\\ \\mathbf{\\Sigma})\\,, \\\\
\\boldsymbol{\\theta} &\\sim \\mathcal{N}(\\boldsymbol{\\Pi}_f,\\ \\mathbf{\\Sigma}_f)\\,, \\\\
\\mathbf{P}\\boldsymbol{\\theta} &\\sim \\mathcal{N}(\\boldsymbol{q},\\ \\mathbf{\\Omega})\\,.
\\end{align}
```

The conditional posterior of ``\\boldsymbol{\\theta}`` given the views is Gaussian, with precision ``\\mathbf{H}``:

```math
\\begin{align}
\\mathbf{H} &= \\mathbf{\\Sigma}_f^{-1} + \\mathbf{P}^\\intercal \\mathbf{\\Omega}^{-1} \\mathbf{P}\\,, \\\\
\\bar{\\mathbf{\\Sigma}}_f &= \\mathbf{H}^{-1}\\,, \\\\
\\bar{\\boldsymbol{\\Pi}}_f &= \\mathbf{H}^{-1}\\left(\\mathbf{\\Sigma}_f^{-1}\\boldsymbol{\\Pi}_f + \\mathbf{P}^\\intercal \\mathbf{\\Omega}^{-1} \\boldsymbol{q}\\right)\\,.
\\end{align}
```

With ``\\mathbf{V} = \\left(\\mathbf{H} + \\mathbf{M}^\\intercal \\mathbf{\\Sigma}^{-1} \\mathbf{M}\\right)^{-1}``, the posterior predictive asset moments are:

```math
\\begin{align}
\\hat{\\mathbf{\\Sigma}}_{BBL} &= \\left(\\mathbf{\\Sigma}^{-1} - \\mathbf{\\Sigma}^{-1}\\mathbf{M}\\,\\mathbf{V}\\,\\mathbf{M}^\\intercal \\mathbf{\\Sigma}^{-1}\\right)^{-1}\\,, \\\\
\\hat{\\boldsymbol{\\mu}}_{BBL} &= \\hat{\\mathbf{\\Sigma}}_{BBL}\\,\\mathbf{\\Sigma}^{-1}\\mathbf{M}\\,\\mathbf{V}\\,\\mathbf{H}\\,\\bar{\\boldsymbol{\\Pi}}_f + \\boldsymbol{b} + r_{f}\\,.
\\end{align}
```

By the Woodbury identity, the two are equal to a form with no inverse of ``\\mathbf{\\Sigma}``:

```math
\\begin{align}
\\hat{\\mathbf{\\Sigma}}_{BBL} &= \\mathbf{\\Sigma} + \\mathbf{M}\\,\\bar{\\mathbf{\\Sigma}}_f\\,\\mathbf{M}^\\intercal\\,, \\\\
\\hat{\\boldsymbol{\\mu}}_{BBL} &= \\mathbf{M}\\,\\bar{\\boldsymbol{\\Pi}}_f + \\boldsymbol{b} + r_{f}\\,.
\\end{align}
```

The function computes this form. It also holds for an asset covariance that is singular, such as that of a universe with a constant asset.

Where:

  - ``N``, ``K``, ``K_v``, ``T``: The number of assets, of factors, of views, and of observations.
  - ``\\boldsymbol{r}``: ``N \\times 1`` asset return vector of the model.
  - ``\\boldsymbol{\\theta}``: ``K \\times 1`` factor parameter that the views apply to.
  - ``\\hat{\\boldsymbol{\\mu}}_{BBL}``: ``N \\times 1`` Bayesian Black-Litterman posterior asset mean, `pr.mu`.
  - ``\\hat{\\mathbf{\\Sigma}}_{BBL}``: ``N \\times N`` Bayesian Black-Litterman posterior asset covariance, `pr.sigma`.
  - ``\\boldsymbol{\\Pi}_f``, ``\\mathbf{\\Sigma}_f``: ``K \\times 1`` and ``K \\times K`` prior factor moments, from `pe.pe`.
  - ``\\mathbf{H}``: ``K \\times K`` posterior factor precision, the sum of the prior precision and the view precision.
  - ``\\bar{\\boldsymbol{\\Pi}}_f``, ``\\bar{\\mathbf{\\Sigma}}_f``: ``K \\times 1`` and ``K \\times K`` posterior factor moments, reported in `pr.f_pr`.
  - ``\\mathbf{\\Sigma}``: ``N \\times N`` prior asset covariance matrix, from `pe.pe`.
  - ``\\mathbf{V}``: ``K \\times K`` inverse of the sum of ``\\mathbf{H}`` and the factor precision ``\\mathbf{M}^\\intercal \\mathbf{\\Sigma}^{-1} \\mathbf{M}`` of the asset model.
  - ``\\mathbf{M}``: ``N \\times K`` factor loadings matrix, `pr.rr.M`.
  - ``\\boldsymbol{b}``: ``N \\times 1`` regression intercept vector, `pr.rr.b`.
  - ``\\mathbf{P}``: ``K_v \\times K`` views matrix, over the **factor** axis.
  - ``\\boldsymbol{q}``: ``K_v \\times 1`` views vector.
  - ``\\mathbf{\\Omega}``: ``K_v \\times K_v`` view uncertainty matrix, ``\\mathrm{Diag}(\\mathbf{P}(\\tau\\mathbf{\\Sigma}_f)\\mathbf{P}^\\intercal)`` from [`calc_omega`](@ref) and [`bl_preroll`](@ref).
  - ``\\tau``: Scaling parameter, `1/T` by default.
  - ``r_{f}``: Risk-free rate, added once by [`apply_rf`](@ref).

Two facts change what a caller can do. First, ``\\mathbf{P}`` is over the factor axis, so it has ``K`` columns and not ``N``. The quantities of this estimator cannot give the classic master equation on the asset axis. Second, the closed form of ``\\hat{\\boldsymbol{\\mu}}_{BBL}`` is the identity of the *Composition* section above.

The estimator checks the width of ``\\mathbf{P}``. A precomputed [`BlackLittermanViews`](@ref) with a `P` of five columns, against a prior of three factors, raises a `DimensionMismatch` from [`bl_preroll`](@ref). The error gives `size(P, 2) => 5` and `size(prior_sigma, 1) => 3`. Views in asset names raise an `IsNothingError`, because no name resolves against the factor universe.

# Algorithm

 1. Set each [`TimeDependent`](@ref) schedule that a fold loop did not resolve to its value outside every fold loop, with [`reset_time_dependent_fit`](@ref). Inside a fold, that function refuses such a schedule. Then orient `X` and `F` with [`dims_oriented`](@ref), to `observations × assets` and `observations × factors`. Orient the keywords with [`dims_oriented_keywords`](@ref).
 2. When `pe.views` resolves names, check the declared factor axis against the width of `F` with [`factor_universe`](@ref), through [`assert_bbl_views_axis`](@ref). A precomputed [`BlackLittermanViews`](@ref) resolves no name, so step 6 checks its width instead.
 3. Fit the wrapped prior `pe.pe` on `(X, F)`. The result is `prior_result`. [`bbl_posterior`](@ref) does the rest of this step and steps 4 to 16. So the refit of [`scenario_prior`](@ref) under new scenario weights uses the same code to blend the views into the refit `prior_result`. When `prior_result` prices no asset, see [`prices_no_asset`](@ref), no view applies. Return `prior_result` through [`forward_prior`](@ref) with `chol = nothing`, the `NaN` estimate of the wrapped prior. Otherwise, check that `prior_result` carries a regression with [`assert_prior_regression`](@ref).
 4. Find the Investable Mask with [`investable_mask`](@ref), and view the fitted prior at the mask with [`investable_prior`](@ref). This step uses the mask alone, not [`investable_views`](@ref). The views apply to the factors, so this member needs no Non-Investable Axis and reads no asset universe.
 5. Read `posterior_X`, `f_pr` and `rr` from the *reduced* prior. Refuse an `rr` that states a re-based Factor Family through [`has_family_rebasis`](@ref). Cut the factor moments of `f_pr` and the loadings to the ready factors of [`ready_factor_mask`](@ref). A [`FactorPrior`](@ref) over a factor prior that states no moment for some factors gives `NaN` at each asset that loads on them. The investable assets thus load on the ready factors alone. [`bl_ready_preroll`](@ref) drops a view that reads a factor that is not ready, and the fit reports the drop once.
 6. Make the views and their uncertainty with [`bl_ready_preroll`](@ref), over the **factor** prior covariance and the count of the factor mean from [`moment_observation_count`](@ref). The covariance describes the period of `pe.view_period`, see [`view_prior`](@ref). Read `P`, `Q` and `omega` from the result with [`bl_view_block`](@ref). The axis is `:tfkey`, because these views apply to the factors. A view set with no row left gives a `0 × K` block. The steps below then give the moments of the factor model of this member, and these are *not* the moments of the wrapped prior. See the note under `bl_view_block`.
 7. Move the views on constant factors alone into the factor mean with [`constant_view_update`](@ref), under the rule `pe.constant`. Take the constant factors out of the update with [`moving_factor_view`](@ref). A factor of zero variance has no precision, and its mean is known. Build the posterior factor precision ``\\mathbf{H}`` as `sigma_hat`.
 8. Solve `sigma_hat` against the sum of the two precision-weighted means. The result is `mu_hat`, the posterior factor mean ``\\bar{\\boldsymbol{\\Pi}}_f`` of the factors that step 7 keeps.
 9. Invert `sigma_hat` for the posterior factor covariance ``\\bar{\\mathbf{\\Sigma}}_f``. Build the posterior asset covariance `posterior_sigma` from it, the loadings and the covariance of the reduced prior, in the form with no inverse of `prior_sigma`. Build the posterior asset mean from the loadings and `mu_hat`, and add `rr.b`. [`restore_constant_factors`](@ref) puts the constant factors back into the factor pair, with the mean of step 7 and a zero variance. When `prior_result` has a `horizon`, take the factor pair to it with [`compounded_moments`](@ref). Do this step over the period that `pe.horizon_lift` states, with the parts that [`lift_part`](@ref) picks. A rate over one period joins `rr.b`, see [`view_period_rate`](@ref).
10. Process `posterior_sigma` in place with [`sample_matrix_processing!`](@ref), under `pe.mp`, `posterior_X` and the count of the covariance of the prior from [`moment_observation_count`](@ref). This step comes after the mean of step 9, so `pe.mp` does not change the mean.
11. Take the two moments to the horizon of `prior_result` with [`repaired_compounded_moments`](@ref), which repairs the covariance under `pe.mp`. Add `pe.rf` to the mean with [`apply_rf`](@ref), when step 9 did not add it.
12. Process the covariance in place under `pe.f_mp`, the columns of `F` at the ready factors and the count of the factor covariance. Write the posterior factor pair back onto the whole factor axis with [`expand_moment`](@ref), with `NaN` at each factor that is not ready.
13. Forward the factor block with [`forward_prior`](@ref). Replace `mu` and `sigma` with the posterior factor pair, and drop `chol`. Do not expand the block, because the reduction did not change the factor axis.
14. Announce the departures once with [`announce_bl_departures`](@ref). [`investable_universe_names`](@ref) gives their names.
15. Write both asset posteriors back onto the full asset universe with [`expand_moment`](@ref). A non-investable asset then carries `NaN` in `mu` and on the diagonal of `sigma`.
16. Forward all of `prior_result` with [`forward_prior`](@ref). Replace `mu` and `sigma` with the expanded asset pair, state `one_period_sigma` with [`bbl_one_period_covariance`](@ref), drop `chol`, and replace `f_pr` with the block of step 13.

# Arguments

  - `pe`: Bayesian Black-Litterman prior estimator.
  - `X`: Asset returns matrix (observations × assets).
  - `F`: Factor matrix (observations × factors).
  - $(arg_dict[:pnl_prior])
  - $(arg_dict[:dims])
  - `strict`: If `true`, enforce strict validation of views and sets. Default is `false`.
  - `kwargs...`: More keyword arguments, for the wrapped prior and for matrix processing.

# Validation

  - `dims in (1, 2)`.
  - If `pe.views` is a [`LinearConstraintEstimator`](@ref), `haskey(pe.sets.dict, pe.sets.tfkey)` and `length(pe.sets.dict[pe.sets.tfkey]) == size(F, 2)`, both through [`factor_universe`](@ref).
  - The prior result of `pe.pe` must carry a regression result when it prices an asset, through [`assert_prior_regression`](@ref).
  - That regression result must state no re-based Factor Family, through [`has_family_rebasis`](@ref). A re-basis makes `f_pr.sigma` singular, and steps 7 and 8 invert it.
  - With a `horizon`, the rules of [`compounded_covariance`](@ref) on the prior moments and on the posterior. A view over the horizon can move a mean to a loss of the whole investment. The [`SingularFitError`](@ref) reaches the caller, and a solve of [`optimise`](@ref) runs its fallback chain.

# Returns

  - `pr::LowOrderPrior`: Result object with the asset returns, the posterior asset mean vector and the posterior asset covariance matrix. Its factor block `f_pr` holds the **posterior** factor moments. Both blocks are posterior, so `pr.mu == pr.rr.M * pr.f_pr.mu + pr.rr.b + pe.rf` holds when `pr.horizon` is `nothing`. `chol` is `nothing` on both blocks. When the wrapped prior prices no asset, the result is its `NaN` estimate. A solve of [`optimise`](@ref) over it fails, and its fallback chain runs.

# Related

  - [`BayesianBlackLittermanPrior`](@ref)
  - [`LowOrderPrior`](@ref)
  - [`prior`](@ref)
  - [`bl_preroll`](@ref): Assembles `P`, `Q` and `omega` at `pe.sets.tfkey`, and resolves `pe.tau` to `1/T` when the estimator carries none.
  - [`calc_omega`](@ref)
  - [`apply_rf`](@ref)
  - [`forward_prior`](@ref)
  - [`vanilla_posteriors`](@ref): The master equations that this estimator does **not** use. The three other members use them.
"""
function prior(pe::BayesianBlackLittermanPrior, X::MatNum, F::MatNum,
               pnl::Option{<:AssetPanel} = nothing; dims::Int = 1, strict::Bool = false,
               kwargs...)
    pe = reset_time_dependent_fit(pe)
    X, F = dims_oriented(dims, X, F)
    kwargs = dims_oriented_keywords(dims; kwargs...)
    assert_bbl_views_axis(pe, F)
    prior_result = prior(pe.pe, X, F, pnl; strict = strict, kwargs...)
    return bbl_posterior(pe, prior_result, F, strict; kwargs...)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Refuses a [`BayesianBlackLittermanPrior`](@ref) whose factor universe does not describe the factor returns.

The fit and the refit of [`scenario_prior`](@ref) both run this check before they fit the wrapped prior.

# Arguments

  - `pe`: Bayesian Black-Litterman prior estimator.
  - `F`: Factor returns, `observations × factors`.

# Validation

  - If `pe.views` is a [`LinearConstraintEstimator`](@ref), `haskey(pe.sets.dict, pe.sets.tfkey)` and `length(pe.sets.dict[pe.sets.tfkey]) == size(F, 2)`, both through [`factor_universe`](@ref).

# Returns

  - `nothing`.

# Related

  - [`BayesianBlackLittermanPrior`](@ref)
  - [`assert_bl_views_axis`](@ref)
"""
function assert_bbl_views_axis(pe::BayesianBlackLittermanPrior, F::MatNum)
    # The views update the *factor* distribution — the assets are its projection through the
    # loadings — so they resolve against the declared factor axis, not against `xkey`. Only the
    # views that resolve *names* need a universe: a `BlackLittermanViews` result carries its own
    # `P`, so demanding one for it would reject the legitimate precomputed-views configuration,
    # which `assert_bl` deliberately permits to supply no `sets` at all.
    if isa(pe.views, LinearConstraintEstimator)
        factor_universe(pe.sets, pe.sets.tfkey, size(F, 2),
                        "BayesianBlackLittermanPrior, whose views are written in factor names",
                        "F")
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Blends the factor views of a [`BayesianBlackLittermanPrior`](@ref) into the result of its wrapped prior.

This function holds all the work of the estimator after the fit of the wrapped prior. That work is the rest of step 3 and steps 4 to 16 of the returns-matrix method of [`prior`](@ref). The batch fit calls it with the result of a fit over the matrices of the caller. The refit of [`scenario_prior`](@ref) calls it with the result of a refit of the wrapped prior under new scenario weights. The function does not read the asset returns, because the result carries them. It reads the factor returns for the observation count of the views and for the processing of the factor covariance.

# Arguments

  - `pe`: Bayesian Black-Litterman prior estimator.
  - `prior_result`: The result of the wrapped prior `pe.pe`.
  - `F`: Factor returns, `observations × factors`.
  - `strict`: If `true`, enforce strict validation of views and sets.
  - `nx`: The names of the assets of the prior, or `nothing`. The matrix processing reads them at the Investable Mask, cut with [`asset_names_at`](@ref) as the covariance is.
  - `kwargs...`: More keyword arguments, for matrix processing.

# Validation

  - The rules of the returns-matrix method of [`prior`](@ref), from step 3 on.

# Returns

  - `pr::LowOrderPrior`: The result that the returns-matrix method of [`prior`](@ref) states.

# Related

  - [`BayesianBlackLittermanPrior`](@ref)
  - [`bl_posterior`](@ref)
  - [`scenario_prior`](@ref)
"""
function bbl_posterior(pe::BayesianBlackLittermanPrior, prior_result::AbstractPriorResult,
                       F::MatNum, strict::Bool; nx::Option{<:VecStr} = nothing, kwargs...)
    # A wrapped prior that prices no asset gives the `NaN` estimate, and no view applies to
    # it. The check comes before the check of the regression, because a `NaN` estimate can
    # carry none, as that of an `AugmentedBlackLittermanPrior` over an asset prior in its
    # warm-up does (#2587).
    @return_no_asset_estimate(prior_result)
    assert_prior_regression(prior_result, :pe)
    # The reduction, once, at this estimator's entry. The views land on the *factors*, so the
    # view axis is untouched by a departure and no view row can be dropped for one — which is
    # why this member reduces with the mask alone rather than through [`investable_views`](@ref):
    # it has no Non-Investable Axis to mint, and demanding an asset universe it otherwise
    # never reads would refuse a legitimate factor-only `sets`.
    #
    # What a departure does poison is the asset side: `prior_sigma` holds a `NaN` row and
    # column for the asset that left, and the matrix processing below factorises the posterior
    # covariance. It would fail there, and name neither the asset nor the reason.
    imsk = investable_mask(prior_result)
    vpr = investable_prior(imsk, prior_result)
    posterior_X, f_pr, rr = vpr.X, vpr.f_pr, vpr.rr
    # The views land on the factors, so the update below inverts `f_sigma` twice. A factor
    # model fitted in a re-based Factor Family states a raw factor axis that is a linear
    # image of a smaller one, so a covariance on that axis is singular by construction.
    #
    # The inversion RAISES NOTHING on such a matrix. Measured on the fixture of
    # `test/test_12i_cross_sectional_factor_rr_slot.jl`: the solve returns entries of order
    # `1e18` and the update carries on to a posterior whose scale looks like the prior's, so
    # a caller reading the result sees no sign that it is meaningless. That is what the
    # refusal is for, and it is why the refusal reads the result's own statement rather than
    # testing a rank -- a tolerance this matrix passes cannot separate the two cases.
    @argcheck(!has_family_rebasis(rr),
              ArgumentError("`pe` returned a prior whose factor model was fitted in a re-based Factor Family, so `pr.f_pr.sigma` sits on the raw factor axis of `pr.rr.M` and that axis is a linear image of a smaller one. $(nameof(BayesianBlackLittermanPrior)) applies its views to the factor distribution and inverts that covariance, which is singular by construction, so the update has no answer.\nApply the views on the asset axis with `$(nameof(BlackLittermanPrior))`, which reads no factor covariance, or wrap a prior whose factor model re-bases no family.\nGot\npe => $(nameof(typeof(pe.pe)))\nrr => $(nameof(typeof(rr)))"))
    # A factor prior that states no moment for some factors leaves the assets that load on
    # the others alone, which the investable cut above keeps. Their loadings on the other
    # factors are zero, so the update runs over the ready factors, and a view that reads
    # another factor is dropped (#2598).
    # The views describe the period that `pe.view_period` states, so the update reads the
    # factor moments over that period, and `k_h` takes the posterior to the horizon (#3265).
    horizon = prior_result.horizon
    k_h = horizon_exponent(pe.view_period, horizon)
    vf_pr = view_prior(k_h, f_pr)
    rdy, fmsk, rfpr = ready_factor_view(vf_pr)
    f_mu, f_sigma = rfpr.mu, rfpr.sigma
    # `pe.sets` goes through unreduced and unminted: the views resolve against `tfkey`, and
    # the reduction took asset columns, which that universe does not describe. `fdrops`
    # takes the rows that a factor with no moment drops, and no row for a departed asset.
    # The default `tau` is one over the count of the factor mean, which the factor prior
    # states, and not one over the rows of `F` (#1893). The update weighs a view against the
    # covariance of the returns, which grows with the horizon as the view uncertainty does, so
    # the count does not read the horizon.
    fdrops = String[]
    T = moment_observation_count(f_pr, 1)
    blp = bl_ready_preroll(pe.views, pe.sets, pe.views_conf, vf_pr.sigma, pe.tau, T,
                           eltype(posterior_X), strict, rdy; fdrops = fdrops)
    # A view set with no row left takes an empty block rather than the prior pair, and this
    # is the one member where that is the *right* answer rather than a stacking convenience.
    # The update below is a precision sum — `sigma_hat = inv(f_sigma) + P'Ω⁻¹P` — so a
    # `0 × K` `P` adds exactly zero and there is no `tau * sigma` estimation-error term for
    # it to inflate, which is what rules the empty block out for the members that run
    # `vanilla_posteriors`. What comes out is `f_sigma` and `f_mu` unchanged on the factor
    # side, and by Woodbury `sigma_a + M * f_sigma * M'` with `M * f_mu + b` on the asset
    # side: the moments this member's factor model implies. That is NOT its wrapped prior,
    # and it cannot be — this member transforms the prior it wraps whether or not a view is
    # stated, so there is no unadjusted answer for it to fall back to. See
    # [`bl_view_block`](@ref).
    # A view on constant factors alone moves their mean before the update (#2973). The
    # precision sum reads the covariance of the factors with no `tau`, so the scale is one.
    mv = positive_variance_mask(f_sigma)
    vblp, f_mu = constant_view_update(mv, blp, f_mu, pe.constant, pe.sets, :tfkey;
                                      msk = rdy, scale = one(eltype(f_sigma)),
                                      strict = strict)
    P, Q, omega = bl_view_block(vblp, size(f_sigma, 1), eltype(posterior_X))
    # The update inverts the covariance of the factors, and a constant factor has none to
    # invert (#2869). Its mean is known, so it moves to the constants of the two equations.
    # The intercepts describe one period, and `lift_residual` states them on the scale on which
    # this member adds them to the factor means. `pe.rf` describes the period of the views, so
    # over one period it joins the intercepts, and the asset moments compound with it.
    hl = pe.horizon_lift
    b_rf, h_rf = view_period_rate(k_h, pe.rf)
    Mr, br = reduce_columns(rr.M, fmsk), lift_residual(hl, horizon, apply_rf(b_rf, rr.b))
    v_mu, v_sigma, P, Q, M, b = moving_factor_view(mv, f_mu, f_sigma, P, Q, Mr, br)
    sigma_hat = v_sigma \ LinearAlgebra.I + transpose(P) * (omega \ P)
    mu_hat = sigma_hat \ (v_sigma \ v_mu + transpose(P) * (omega \ Q))
    f_posterior_sigma = sigma_hat \ LinearAlgebra.I
    r_mu, r_sigma = restore_constant_factors(mv, f_mu, mu_hat, f_posterior_sigma)
    r_mu, r_sigma = compounded_moments(r_mu, r_sigma, k_h)
    # The closed form of the predictive moments inverts no asset covariance, which has no
    # inverse over a constant asset (#2975).
    k = one_period_exponent(hl, horizon)
    M, b = lift_part(horizon, M, Mr), lift_part(horizon, b, br)
    lift_mu = lift_part(horizon, mu_hat, r_mu)
    lift_sigma = compounded_covariance(lift_mu, lift_mu,
                                       lift_part(horizon, f_posterior_sigma, r_sigma), k)
    posterior_sigma = compounded_covariance(vpr.mu, vpr.mu, vpr.sigma, k) +
                      M * lift_sigma * transpose(M)
    posterior_mu = M * compounded_mean(lift_mu, k) + b
    one_period_sigma = bbl_one_period_covariance(stated_one_period_covariance(vpr), pe.mp,
                                                 horizon, Mr, r_mu, r_sigma, posterior_X,
                                                 moment_observation_count(prior_result, 2);
                                                 nx = asset_names_at(nx, imsk), kwargs...)
    # The mean reads the unprocessed covariance, as in the other three members, so `pe.mp`
    # changes the covariance alone and `mu == rr.M * f_pr.mu + rr.b + rf` holds under it
    # with no horizon.
    # The posterior is assembled from the moments of the prior, so the denoiser reads the
    # count of the covariance of the prior (#1893).
    sample_matrix_processing!(pe.mp, posterior_sigma, posterior_X,
                              moment_observation_count(prior_result, 2);
                              nx = asset_names_at(nx, imsk), kwargs...)
    posterior_mu, posterior_sigma = repaired_compounded_moments(horizon_exponent(hl,
                                                                                 horizon),
                                                                pe.mp, posterior_mu,
                                                                posterior_sigma)
    # `pe.rf` is applied once (see [`apply_rf`](@ref)): here, on the asset expected returns
    # this estimator returns, or beside the intercepts when it describes one period of a
    # horizon. The wrapped prior's moments are used as they stand, so a rate that prior
    # applied internally is left alone.
    posterior_mu = apply_rf(h_rf, posterior_mu)
    # The views land on the *factors*, so `mu_hat` and `sigma_hat` are the posterior factor
    # moments — `sigma_hat` is a precision (`inv(f_sigma) + P'Ω⁻¹P`), so the covariance is its
    # inverse. Reporting them rather than the prior ones is what makes this prior result
    # internally consistent: `mu == rr.M * f_pr.mu + rr.b` holds exactly afterwards with no
    # horizon, where
    # forwarding the prior block left the asset and factor halves describing different
    # distributions.
    # `pe.f_mp` processes the factor block for the same reason `pe.mp` processes the asset one,
    # and is separate for the same reason `FactorBlackLittermanPrior` keeps the two apart.
    sample_matrix_processing!(pe.f_mp, r_sigma, reduce_columns(F, fmsk),
                              moment_observation_count(f_pr, 2); kwargs...)
    # The posterior states no moment for a factor that the prior does not state, so the
    # factor block keeps the whole factor axis, with `NaN` at that factor.
    r_mu = expand_moment(r_mu, fmsk, 1)
    r_sigma = expand_moment(r_sigma, fmsk)
    # `chol` is the factor block's only drop — `f_posterior_sigma` supersedes the covariance it
    # factorises. The views do not touch the observation axis, so the factor prior's `w` and
    # that weighting's diagnostics forward untouched (ADR 0046).
    posterior_fpr = forward_prior(f_pr; mu = r_mu, sigma = r_sigma, chol = nothing,
                                  one_period_sigma = nothing)
    announce_bl_departures(investable_universe_names(pe.sets, imsk), String[], fdrops,
                           isnothing(blp))
    # The expansion, onto the caller's own universe: a prior result lives on the FULL asset
    # axis, with a `NaN` in `mu` and on the diagonal of `sigma` for an asset that is not
    # investable, so that the next layer derives the same mask this one did. The factor block
    # is not expanded — the reduction never touched the factor axis.
    posterior_mu = expand_moment(posterior_mu, imsk, 1)
    posterior_sigma = expand_moment(posterior_sigma, imsk)
    # Everything else the wrapped prior carried is forwarded (see [`forward_prior`](@ref));
    # `chol` is the only drop, because `posterior_sigma` supersedes the covariance it
    # factorises. `posterior_X` is `prior_result.X` unchanged, so the wrapped `w` still
    # describes exactly the rows of the returned `X`, and its `ens`/`kld`/`ow` still describe
    # that `w`. `rr` is unchanged — the
    # regression is over data the views do not modify — so the factor block it projects is now
    # the posterior one.
    return forward_prior(prior_result; mu = posterior_mu, sigma = posterior_sigma,
                         chol = nothing,
                         one_period_sigma = expand_moment(one_period_sigma, imsk),
                         f_pr = posterior_fpr)
end
"""
    bbl_one_period_covariance(one_period_sigma::Nothing, args...; kwargs...) -> Nothing
    bbl_one_period_covariance(one_period_sigma::MatNum, mp::AbstractMatrixProcessingEstimator,
                              horizon::Number, M::MatNum, f_mu::VecNum, f_sigma::MatNum,
                              X::MatNum, T::Number; kwargs...) -> MatNum

Gives the covariance over one period that a [`BayesianBlackLittermanPrior`](@ref) states in `one_period_sigma`.

The posterior covariance of this prior is the covariance of the wrapped prior plus the part of the factors. The part of the factors is new in each period, so it compounds whole. The wrapped prior can be a Black-Litterman posterior, or a factor model over one. It then holds the error of a mean, which is the same number in each period, and it states its own covariance over one period. The sum of the two parts over one period is the answer.

# Algorithm

 1. Return `nothing` when the wrapped prior states no covariance over one period. The covariance over the horizon then gives the one over one period.
 2. Take the factor covariance to one period with [`compounded_covariance`](@ref), put it on the assets with `M`, and add the matrix of the wrapped prior.
 3. Process the sum with `mp`, as the posterior covariance is processed.

# Arguments

  - `one_period_sigma`: The covariance over one period that the wrapped prior states, or `nothing`.
  - `mp`: The matrix processing of the posterior covariance.
  - `horizon`: The horizon of the wrapped prior.
  - `M`: The loadings of the ready factors.
  - `f_mu`, `f_sigma`: The posterior factor moments over the horizon.
  - `X`: The returns that the matrix processing reads.
  - `T`: The number of observations of the covariance.
  - `kwargs...`: Keyword arguments of [`sample_matrix_processing!`](@ref).

# Returns

  - `one_period_sigma::Option{<:MatNum}`: The covariance over one period, or `nothing`.

# Related

  - [`bbl_posterior`](@ref)
  - [`stated_one_period_covariance`](@ref)
  - [`one_period_posterior`](@ref)
"""
function bbl_one_period_covariance(::Nothing, args...; kwargs...)
    return nothing
end
function bbl_one_period_covariance(one_period_sigma::MatNum,
                                   mp::AbstractMatrixProcessingEstimator, horizon::Number,
                                   M::MatNum, f_mu::VecNum, f_sigma::MatNum, X::MatNum,
                                   T::Number; kwargs...)
    k = one_period_exponent(CompoundedHorizonLift(), horizon)
    sigma = one_period_sigma +
            M * compounded_covariance(f_mu, f_mu, f_sigma, k) * transpose(M)
    sample_matrix_processing!(mp, sigma, X, T; kwargs...)
    return sigma
end
"""
    lift_part(horizon::Nothing, moving, whole)
    lift_part(horizon::Number, moving, whole)

Picks the part of a factor model that a [`BayesianBlackLittermanPrior`](@ref) lifts onto the assets.

[`moving_factor_view`](@ref) leaves out the factors that do not move, and puts their part into the intercepts. Each factor compounds to a horizon, a constant one too, so a lift with a horizon reads the model of every ready factor.

# Arguments

  - `horizon`: The horizon of the wrapped prior result, or `nothing`.
  - `moving`: The loadings, the intercepts or a moment over the factors that move.
  - `whole`: The same part over every ready factor.

# Returns

  - `x`: `moving` when `k` is `nothing`, and `whole` otherwise.

# Related

  - [`BayesianBlackLittermanPrior`](@ref)
  - [`moving_factor_view`](@ref)
  - [`one_period_exponent`](@ref)
"""
function lift_part(::Nothing, moving, ::Any)
    return moving
end
function lift_part(::Number, ::Any, whole)
    return whole
end
"""
    moving_factor_view(mv::Nothing, f_mu::VecNum, f_sigma::MatNum, P::MatNum, Q::VecNum,
                       M::MatNum, b::VecNum)
    moving_factor_view(mv::BitVector, f_mu::VecNum, f_sigma::MatNum, P::MatNum, Q::VecNum,
                       M::MatNum, b::VecNum)

Takes the constant factors out of the quantities of the update of a [`BayesianBlackLittermanPrior`](@ref).

A constant factor has a variance of exactly zero, so the factor covariance has no inverse. The mean of such a factor is known, and no view on another factor changes it. Its part of each view goes to the value of the view. Its part of each asset goes to the intercept of the asset. The update of the other factors then has a covariance that it can invert.

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{q}' &= \\boldsymbol{q} - \\mathbf{P}_Z \\boldsymbol{\\Pi}_{f, Z}\\,, \\\\
\\boldsymbol{b}' &= \\boldsymbol{b} + \\mathbf{M}_Z \\boldsymbol{\\Pi}_{f, Z}\\,.
\\end{align}
```

Where:

  - ``Z``: Factors with a variance of zero. A subscript ``Z`` takes their columns or their entries.
  - ``\\boldsymbol{q}``, ``\\boldsymbol{q}'``: Values of the views, before and after the change.
  - ``\\mathbf{P}``: View matrix, one row for each view and one column for each factor.
  - ``\\boldsymbol{\\Pi}_f``: Prior factor mean.
  - ``\\boldsymbol{b}``, ``\\boldsymbol{b}'``: Intercepts of the assets, before and after the change.
  - ``\\mathbf{M}``: Loadings, one row for each asset and one column for each factor.

# Arguments

  - `mv`: The mask of the factors of positive variance from [`positive_variance_mask`](@ref). `nothing` when no factor is constant, and the method then returns its arguments.
  - `f_mu`: Prior factor mean.
  - `f_sigma`: Prior factor covariance.
  - `P`: View matrix.
  - `Q`: Values of the views.
  - `M`: Loadings of the assets.
  - `b`: Intercepts of the assets.

# Returns

  - `(f_mu, f_sigma, P, Q, M, b)`: The same six quantities, over the factors of positive variance.

# Related

  - [`BayesianBlackLittermanPrior`](@ref)
  - [`restore_constant_factors`](@ref)
  - [`positive_variance_mask`](@ref)
"""
function moving_factor_view(::Nothing, f_mu::VecNum, f_sigma::MatNum, P::MatNum, Q::VecNum,
                            M::MatNum, b::VecNum)
    return f_mu, f_sigma, P, Q, M, b
end
function moving_factor_view(mv::BitVector, f_mu::VecNum, f_sigma::MatNum, P::MatNum,
                            Q::VecNum, M::MatNum, b::VecNum)
    z = .!mv
    mu_z = f_mu[z]
    return f_mu[mv], f_sigma[mv, mv], P[:, mv], Q - P[:, z] * mu_z, M[:, mv],
           b + M[:, z] * mu_z
end
"""
    restore_constant_factors(mv::Nothing, f_mu::VecNum, mu_hat::VecNum, sigma::MatNum)
    restore_constant_factors(mv::BitVector, f_mu::VecNum, mu_hat::VecNum, sigma::MatNum)

Puts the constant factors back into the posterior factor moments of a [`BayesianBlackLittermanPrior`](@ref).

A constant factor keeps its mean in `f_mu` and its zero variance. This function is the inverse of the cut of [`moving_factor_view`](@ref).

# Arguments

  - `mv`: The mask of the factors of positive variance, or `nothing` when no factor is constant. The method for `nothing` returns the two moments.
  - `f_mu`: Mean of all the factors before the update, which holds the views on constant factors alone.
  - `mu_hat`: Posterior mean of the factors of positive variance.
  - `sigma`: Posterior covariance of the factors of positive variance.

# Returns

  - `(mu, sigma)`: The posterior mean and covariance of all the factors.

# Related

  - [`BayesianBlackLittermanPrior`](@ref)
  - [`moving_factor_view`](@ref)
"""
function restore_constant_factors(::Nothing, ::VecNum, mu_hat::VecNum, sigma::MatNum)
    return mu_hat, sigma
end
function restore_constant_factors(mv::BitVector, f_mu::VecNum, mu_hat::VecNum,
                                  sigma::MatNum)
    mu = Vector{eltype(mu_hat)}(f_mu)
    mu[mv] = mu_hat
    S = zeros(eltype(sigma), length(mv), length(mv))
    S[mv, mv] = sigma
    return mu, S
end
function factor_residual_config(pe::BayesianBlackLittermanPrior)
    return factor_residual_config(pe.pe)
end

export BayesianBlackLittermanPrior
