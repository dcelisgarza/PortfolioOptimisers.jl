"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the static defaults of the [`HierarchicalEqualRiskContribution`](@ref) fields that may hold a [`TimeDependent`](@ref).

The constructor's substitution check and [`time_dependent_field_defaults`](@ref) both read it, so the file states the fold-less value of each field once. A field whose static default is `nothing` has no entry.

# Related

  - [`HierarchicalEqualRiskContribution`](@ref)
  - [`time_dependent_field_defaults`](@ref)
  - [`assert_time_dependent_substitution`](@ref)
"""
function herc_td_defaults()::NamedTuple
    return (; cle = ClustersEstimator(), ri = Variance(), ro = Variance(), scai = nothing,
            scao = nothing)
end
"""
$(DocStringExtensions.TYPEDEF)

Splits weight down the dendrogram between clusters by their outer risk `ro`, then splits each cluster's share between its assets by their inner risk `ri`.

This is the Hierarchical Equal Risk Contribution algorithm of Section 1 of [raffinot2018](@cite). It differs from [`HierarchicalRiskParity`](@ref) in two ways. It stops at the optimal number of clusters, not at the individual assets, and it splits at the branches of the dendrogram, not at the halves of a leaf order. The dendrogram split follows the hierarchical clustering based allocation of [raffinot2017](@cite), which [raffinot2018](@cite) reviews in the same section. The name is the source's. The portfolio is not a risk parity portfolio, and the clusters do not contribute equally to risk. It solves no optimisation problem, so it accepts a risk measure that is not convex. The weight finaliser of `opt` acts on the result, and [`optimise_once`](@ref) states the steps.

# Mathematical definition

Cut the dendrogram into ``K`` clusters. The ``K - 1`` nodes of the dendrogram above the cut each split their weight between their two branches, and every cluster lies wholly in one branch of each node above it:

```math
\\begin{align}
\\tilde{w}_i(C_k) &= \\frac{\\rho_o(\\{i\\})^{-1}}{\\sum_{l \\in C_k} \\rho_o(\\{l\\})^{-1}} \\quad \\forall\\, i \\in C_k\\,,\\\\
\\tilde{\\rho}_o(C_k) &= \\rho_o\\left(\\tilde{\\boldsymbol{w}}(C_k)\\right)\\,,\\\\
\\alpha_n &= \\frac{\\sum_{C_k \\subseteq B_2(n)} \\tilde{\\rho}_o(C_k)}{\\sum_{C_k \\subseteq B_1(n)} \\tilde{\\rho}_o(C_k) + \\sum_{C_k \\subseteq B_2(n)} \\tilde{\\rho}_o(C_k)}\\,,\\\\
W(C_k) &= \\prod_{n \\in \\mathcal{N},\\, C_k \\subseteq B_1(n)} \\alpha_n \\prod_{n \\in \\mathcal{N},\\, C_k \\subseteq B_2(n)} \\left(1 - \\alpha_n\\right)\\,,\\\\
v_i &= \\frac{\\rho_i(\\{i\\})^{-1}}{\\sum_{l \\in C_k} \\rho_i(\\{l\\})^{-1}} \\quad \\forall\\, i \\in C_k\\,,\\\\
w_i &= W(C_k) \\, v_i \\quad \\forall\\, i \\in C_k\\,.
\\end{align}
```

Where:

  - ``\\rho_i``, ``\\rho_o``: The inner measure `ri` and the outer measure `ro`, resolved by [`factory`](@ref) against the prior.
  - ``\\rho(\\{i\\})``: Risk of asset ``i`` held alone under the measure ``\\rho``, from [`unitary_expected_risks`](@ref).
  - ``C_k``: The ``k``-th cluster. The ``K`` clusters partition the universe.
  - ``\\mathcal{N}``: The ``K - 1`` nodes of the dendrogram above the cut.
  - ``B_1(n)``, ``B_2(n)``: The left and right branches of node ``n``. Each is a union of whole clusters.
  - ``\\tilde{\\boldsymbol{w}}(C_k)``: Naive risk parity weights inside cluster ``C_k`` under ``\\rho_o``, zero outside it.
  - ``\\tilde{\\rho}_o(C_k)``: Risk of that naive risk parity sub-portfolio.
  - ``\\alpha_n``: Split factor of node ``n``, the fraction of its weight that goes to ``B_1(n)``.
  - ``W(C_k)``: Weight of cluster ``C_k``, the product of the split factors on the path from the root to ``C_k``.
  - ``v_i``: Share of asset ``i`` in the weight of its cluster.
  - $(math_dict[:w_i_asset])

The split factor ``\\alpha_n`` is Step 2.4 of Section 12.2.2 of [cajas2025](@cite), where the risk of a branch is the sum of the risks of its clusters. The branch with the lower risk receives more weight. Step 3 of [raffinot2018](@cite) prints the factor of the first branch as ``\\mathcal{RC}_1 / (\\mathcal{RC}_1 + \\mathcal{RC}_2)``, which gives the first branch more weight when its risk is higher. This type does not follow that print. The shares ``v_i`` are the naive risk parity weights of Step 4 of [raffinot2018](@cite).

Two ratios have no value when a risk is exactly zero, and each one takes its limit there. One asset, or one branch, of zero risk takes all of the weight. Several share it equally, which is the limit when their risks go to zero at an equal rate. That rate needs no order of the assets. The assets of zero risk then share a cluster equally in ``\\boldsymbol{v}`` and in ``\\tilde{\\boldsymbol{w}}(C_k)``, see [`normalise_inverse_risks!`](@ref). Two branches of zero risk split at ``\\alpha_n = 1/2``, whatever their numbers of clusters, see [`risk_split_factor`](@ref).

An upper bound can cut an asset of zero risk. The weight finaliser then starts from the weights of [`level_weights`](@ref). It gives the limit of its own answer as the risks of zero go to zero. Each risk that is exactly zero is the same small number at each ratio that reads it, see [`herc_levels`](@ref). Under a measure of degree one, such as [`StandardDeviation`](@ref), another rate of the risk of a cluster gives other weights.

When `ri` is a vector, [`herc_intra_cluster_weights`](@ref) states the shares ``v_i`` that the scalariser `scai` makes. When `ro` is a vector, [`herc_cluster_risk`](@ref) states the risk ``\\tilde{\\rho}_o(C_k)`` that the scalariser `scao` makes.

The weights of the two branches of a node sum to the weight of the node, and the shares inside a cluster sum to one, so ``\\sum_k W(C_k) = 1`` and ``\\sum_i w_i = 1``. When ``K = 2`` the one split gives each cluster a weight in inverse proportion to its risk. When ``K > 2`` a cluster's weight is a product of split factors, and it is in general not the weight of a flat inverse-risk allocation over the ``K`` clusters. The weights depend on the merge tree and on the cut. They do not depend on the order of the leaves.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    HierarchicalEqualRiskContribution(;
        opt::HierarchicalOptimiser = HierarchicalOptimiser(),
        cle::TD{<:HClE_HCl} = ClustersEstimator(),
        ri::TD{<:OptRM_VecOptRM} = Variance(),
        ro::TD{<:Counterpart_Option{<:OptRM_VecOptRM}} = ri,
        scai::TD_Option{<:AbstractScalariser} = nothing,
        scao::TD_Option{<:Counterpart_Option{<:AbstractScalariser}} = scai,
        ex::FLoops.Transducers.Executor = FLoops.ThreadedEx(),
        fb::TDO_Option{<:OptE_Opt} = nothing
    ) -> HierarchicalEqualRiskContribution

Keywords correspond to the struct's fields. Fields typed [`TD`](@ref) or [`TDO_Option`](@ref) may hold a [`TimeDependent`](@ref) per-fold schedule instead of a static value. The clustering, the inner and outer risk measures, their scalarisers and the fallback are problem definition, so a cross-validation fold loop resolves them per fold. A fold-less `optimise` runs with each at its static default, which is `nothing` for `fb`. The executor `ex` is execution control and stays static.

## Validation

  - If `ri` is a vector: `!isempty(ri)`. If `ro` is a vector: `!isempty(ro)`. The constructor throws an `IsEmptyError` otherwise.
  - `ri` and `ro` hold no [`NoRisk`](@ref), alone or in a vector. The constructor throws an `ArgumentError` otherwise, through [`assert_risk_measure_required`](@ref), because a measure that is zero for every asset adds no risk to the split.
  - `fb` schedules: `bind !== :nearest`. The constructor throws an `ArgumentError` otherwise.
  - If `ri` holds a [`DataBenchmarkTracking`](@ref): `opt.pe` must not state `x_src = ExcessSource()`, see [`assert_data_benchmark_prior`](@ref).
  - If `ro` holds a [`DataBenchmarkTracking`](@ref): `opt.pe` must not state `x_src = ExcessSource()`, see [`assert_data_benchmark_prior`](@ref).
  - A reader that states no source and reads the raw returns data, beside a reader that states `x_src = ExcessSource()`, logs one warning that names its path, see [`warn_raw_readers`](@ref). The head then builds as configured.

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `opt`: Recursively updated through [`factory`](@ref).
  - `ri`: Recursively updated through [`factory`](@ref).
  - `ro`: Recursively updated through [`factory`](@ref).
  - `fb`: Recursively updated through [`factory`](@ref).

## View parameters

`HierarchicalEqualRiskContribution` defines its own [`port_opt_view`](@ref) method rather than deriving one from field tags.

  - The method reads the returns matrix `X` as its third argument. When `opt.pe` holds a prior result, the method replaces `X` with `opt.pe.X`, so it views the children against the observations of that prior, not against the caller's matrix.
  - `ri`, `ro` and `opt` recurse through [`port_opt_view`](@ref) with that matrix.
  - When `ri` and `ro` are the same object, the method views it once and gives the view to both fields, so the two fields stay one object on the subset.
  - `fb` recurses through [`view_child`](@ref) with that matrix.
  - `cle` is viewed through [`port_opt_view`](@ref). A clustering estimator fits again on the view, and its [`PrecomputedDistance`](@ref) keeps the assets of the view. A precomputed clustering is used as it is.
  - `scai`, `scao` and `ex` stay unchanged.

## Observation weight parameters

[`obs_weights_view`](@ref) indexes these fields to the selected observations:

  - `cle`: Recursively indexed through [`obs_weights_view`](@ref).

# Examples

```jldoctest
julia> HierarchicalEqualRiskContribution()
HierarchicalEqualRiskContribution
   opt ┼ HierarchicalOptimiser
       │       pe ┼ EmpiricalPrior
       │          │           ce ┼ PortfolioOptimisersCovariance
       │          │              │   ce ┼ Covariance
       │          │              │      │          me ┼ SimpleExpectedReturns
       │          │              │      │             │   w ┴ nothing
       │          │              │      │          ce ┼ GeneralCovariance
       │          │              │      │             │   ce ┼ StatsBase.SimpleCovariance: StatsBase.SimpleCovariance(true)
       │          │              │      │             │    w ┴ nothing
       │          │              │      │   deviation ┼ FullDeviation()
       │          │              │      │           w ┴ nothing
       │          │              │   mp ┼ MatrixProcessing
       │          │              │      │      pdm ┼ PositiveDefinite
       │          │              │      │          │      alg ┼ UnionAll: NearestCorrelationMatrix.Newton
       │          │              │      │          │   kwargs ┴ @NamedTuple{}: NamedTuple()
       │          │              │      │       dn ┼ nothing
       │          │              │      │       dt ┼ nothing
       │          │              │      │   custom ┼ nothing
       │          │              │      │    order ┴ NTuple{4, Symbol}: (:pdm, :dn, :dt, :custom)
       │          │           me ┼ SimpleExpectedReturns
       │          │              │   w ┴ nothing
       │          │      horizon ┼ nothing
       │          │   fill_limit ┼ nothing
       │          │        x_src ┴ nothing
       │      slv ┼ nothing
       │       wb ┼ WeightBounds
       │          │   lb ┼ Float64: 0.0
       │          │   ub ┴ Float64: 1.0
       │     fees ┼ nothing
       │     sets ┼ nothing
       │       wf ┼ IterativeWeightFinaliser
       │          │   max_iters ┴ Int64: 100
       │   strict ┴ Bool: false
   cle ┼ ClustersEstimator
       │      ce ┼ PortfolioOptimisersCovariance
       │         │   ce ┼ Covariance
       │         │      │          me ┼ SimpleExpectedReturns
       │         │      │             │   w ┴ nothing
       │         │      │          ce ┼ GeneralCovariance
       │         │      │             │   ce ┼ StatsBase.SimpleCovariance: StatsBase.SimpleCovariance(true)
       │         │      │             │    w ┴ nothing
       │         │      │   deviation ┼ FullDeviation()
       │         │      │           w ┴ nothing
       │         │   mp ┼ MatrixProcessing
       │         │      │      pdm ┼ PositiveDefinite
       │         │      │          │      alg ┼ UnionAll: NearestCorrelationMatrix.Newton
       │         │      │          │   kwargs ┴ @NamedTuple{}: NamedTuple()
       │         │      │       dn ┼ nothing
       │         │      │       dt ┼ nothing
       │         │      │   custom ┼ nothing
       │         │      │    order ┴ NTuple{4, Symbol}: (:pdm, :dn, :dt, :custom)
       │      de ┼ Distance
       │         │       power ┼ nothing
       │         │   transform ┴ CanonicalDistance()
       │     alg ┼ HierarchicalClusteringAlgorithm
       │         │       linkage ┼ WardLinkage
       │         │               │   presquared ┴ Bool: false
       │         │   branchorder ┴ OptimalLeafOrder()
       │     onc ┼ OptimalNumberClusters
       │         │   max_k ┼ SquareRootClusterCeiling()
       │         │       k ┼ SecondOrderDifference
       │         │         │   measure ┼ StandardisedValue
       │         │         │           │   mv ┼ MeanValue
       │         │         │           │      │   w ┴ nothing
       │         │         │           │   sv ┼ StandardDeviationValue
       │         │         │           │      │           w ┼ nothing
       │         │         │           │      │   corrected ┴ Bool: true
       │         │         │   central ┴ Bool: false
       │   x_src ┴ nothing
    ri ┼ Variance
       │            settings ┼ RiskMeasureSettings
       │                     │   scale ┼ Float64: 1.0
       │                     │      ub ┼ nothing
       │                     │     rke ┴ Bool: true
       │               sigma ┼ nothing
       │                chol ┼ nothing
       │                  rc ┼ nothing
       │         formulation ┼ SquaredSOCRiskExpression()
       │            mtx_sqrt ┼ EigenFallbackSquareRoot()
       │   ratio_formulation ┼ SquareRootRatio()
       │              corner ┴ nothing
    ro ┼ Variance
       │            settings ┼ RiskMeasureSettings
       │                     │   scale ┼ Float64: 1.0
       │                     │      ub ┼ nothing
       │                     │     rke ┴ Bool: true
       │               sigma ┼ nothing
       │                chol ┼ nothing
       │                  rc ┼ nothing
       │         formulation ┼ SquaredSOCRiskExpression()
       │            mtx_sqrt ┼ EigenFallbackSquareRoot()
       │   ratio_formulation ┼ SquareRootRatio()
       │              corner ┴ nothing
  scai ┼ nothing
  scao ┼ nothing
    ex ┼ Transducers.ThreadedEx{@NamedTuple{}}: Transducers.ThreadedEx()
    fb ┴ nothing
```

# Related

  - [`SameAsCounterpart`](@ref)
  - [`optimise`](@ref)
  - [`HierarchicalEqualRiskContributionResult`](@ref)
  - [`AbstractClusteringOptimisationEstimator`](@ref)
  - [`HierarchicalRiskParity`](@ref)
  - [`SchurComplementHierarchicalRiskParity`](@ref)
  - [`HierarchicalOptimiser`](@ref)
  - [`unitary_expected_risks`](@ref)
  - [`herc_risk`](@ref)
  - [`factory`](@ref)
  - [`port_opt_view`](@ref)

# References

  - $(ref_dict[:raffinot2017])
  - $(ref_dict[:raffinot2018]) Section 1, Steps 1 to 4.
  - $(ref_dict[:cajas2025]) Section 12.2.2, Steps 2.1 to 3.
"""
@propagatable @concrete struct HierarchicalEqualRiskContribution <:
                               AbstractClusteringOptimisationEstimator
    """
    $(field_dict[:opt_hier])
    """
    @fprop opt
    """
    $(field_dict[:cle])
    """
    @oprop cle
    """
    $(field_dict[:ri])
    """
    @fprop ri
    """
    $(field_dict[:ro]) $(val_dict[:counterpart_copy]) The counterpart is `ri`.
    """
    @fprop ro
    """
    $(field_dict[:scai])
    """
    scai
    """
    $(field_dict[:scao]) $(val_dict[:counterpart_copy]) The counterpart is `scai`.
    """
    scao
    """
    $(field_dict[:ex])
    """
    ex
    """
    $(field_dict[:fb])
    """
    @fprop fb
    function HierarchicalEqualRiskContribution(opt::HierarchicalOptimiser,
                                               cle::TD{<:HClE_HCl},
                                               ri::TD{<:OptRM_VecOptRM},
                                               ro::TD{<:Counterpart_Option{<:OptRM_VecOptRM}},
                                               scai::TD_Option{<:AbstractScalariser},
                                               scao::TD_Option{<:Counterpart_Option{<:AbstractScalariser}},
                                               ex::FLoops.Transducers.Executor,
                                               fb::TDO_Option{<:OptE_Opt})
        assert_no_nearest_bind_optimiser_schedule(fb, :fb,
                                                  :HierarchicalEqualRiskContribution)
        if isa(ri, AbstractVector)
            @argcheck(!isempty(ri), IsEmptyError("ri cannot be empty"))
        end
        if isa(ro, AbstractVector)
            @argcheck(!isempty(ro), IsEmptyError("ro cannot be empty"))
        end
        assert_risk_measure_required(ri, :HierarchicalEqualRiskContribution)
        assert_risk_measure_required(ro, :HierarchicalEqualRiskContribution)
        assert_time_dependent_substitution(HierarchicalEqualRiskContribution,
                                           (; opt, cle, ri, ro, scai, scao, ex, fb),
                                           herc_td_defaults())
        assert_data_benchmark_prior(ri, opt.pe, :ri, :HierarchicalEqualRiskContribution,
                                    "opt.pe")
        assert_data_benchmark_prior(ro, opt.pe, :ro, :HierarchicalEqualRiskContribution,
                                    "opt.pe")
        est = new{typeof(opt), typeof(cle), typeof(ri), typeof(ro), typeof(scai),
                  typeof(scao), typeof(ex), typeof(fb)}(opt, cle, ri, ro, scai, scao, ex,
                                                        fb)
        warn_raw_readers(est)
        return est
    end
end
function HierarchicalEqualRiskContribution(;
                                           opt::HierarchicalOptimiser = HierarchicalOptimiser(),
                                           cle::TD{<:HClE_HCl} = ClustersEstimator(),
                                           ri::TD{<:OptRM_VecOptRM} = Variance(),
                                           ro::TD{<:Counterpart_Option{<:OptRM_VecOptRM}} = ri,
                                           scai::TD_Option{<:AbstractScalariser} = nothing,
                                           scao::TD_Option{<:Counterpart_Option{<:AbstractScalariser}} = scai,
                                           ex::FLoops.Transducers.Executor = FLoops.ThreadedEx(),
                                           fb::TDO_Option{<:OptE_Opt} = nothing)::HierarchicalEqualRiskContribution
    return HierarchicalEqualRiskContribution(opt, cle, ri, ro, scai, scao, ex, fb)
end
# The outer measure and scalariser can follow the inner ones, see `counterpart`.
counterpart(::Type{<:HierarchicalEqualRiskContribution}, ::Val{:ro}) = :ri
counterpart(::Type{<:HierarchicalEqualRiskContribution}, ::Val{:scao}) = :scai
function time_dependent_field_defaults(::HierarchicalEqualRiskContribution)::NamedTuple
    return herc_td_defaults()
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return whether the [`HierarchicalEqualRiskContribution`](@ref) needs previous portfolio weights.

Returns `true` when `opt.opt`, `opt.ri`, `opt.ro` or `opt.fb` needs previous weights, or when a [`TimeDependent`](@ref) schedule in a field holds a value that does. A [`TurnoverRiskMeasure`](@ref) and a turnover fee both need them.

# Related

  - [`needs_previous_weights`](@ref)
  - [`HierarchicalEqualRiskContribution`](@ref)
"""
function needs_previous_weights(opt::HierarchicalEqualRiskContribution)
    return (any(f -> needs_previous_weights(getfield(opt, f)),
                time_dependent_fields(opt)) ||
            needs_previous_weights(opt.opt) ||
            needs_previous_weights(opt.ri) ||
            needs_previous_weights(opt.ro) ||
            needs_previous_weights(opt.fb))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return a view of [`HierarchicalEqualRiskContribution`](@ref) `hec` sliced to asset indices `i`.

When `hec.opt.pe` holds a prior result, the view reads that prior's `X` in place of the `X` it receives. The struct's `## View parameters` states what each field does.

# Related

  - [`HierarchicalEqualRiskContribution`](@ref)
  - [`port_opt_view`](@ref)
"""
function port_opt_view(hec::HierarchicalEqualRiskContribution, i, X::MatNum,
                       args...)::HierarchicalEqualRiskContribution
    X = isa(hec.opt.pe, AbstractPriorResult) ? hec.opt.pe.X : X
    ri = hec.ri
    ro = hec.ro
    if ri === ro
        ri = ro = port_opt_view(ri, i, X)
    else
        ri = port_opt_view(ri, i, X)
        ro = port_opt_view(ro, i, X)
    end
    opt = port_opt_view(hec.opt, i, X)
    return HierarchicalEqualRiskContribution(; ri = ri, ro = ro, opt = opt,
                                             cle = port_opt_view(hec.cle, i, X),
                                             scai = hec.scai, scao = hec.scao, ex = hec.ex,
                                             fb = view_child(hec.fb, i, X))
end
"""
    bind_data_benchmark(hec::HierarchicalEqualRiskContribution, rd::ReturnsResult)

Bind every [`DataBenchmarkTracking`](@ref) of the inner measures `ri` and the outer measures `ro` to the benchmark of the rows that the optimiser fits on.

The optimiser calls it after [`investable_reduction`](@ref), so the benchmark has the rows and the investable columns of the prior. The constructor already refused a data benchmark beside a prior that states `x_src = ExcessSource()`, see [`assert_data_benchmark_prior`](@ref).

# Algorithm

 1. Bind the inner measures `hec.ri` to `rd` with [`bind_data_benchmark`](@ref), giving `ri`.
 2. Bind the outer measures `hec.ro` the same way, giving `ro`.
 3. Return `hec` itself when `ri === hec.ri` and `ro === hec.ro`.
 4. Otherwise rebuild `hec` with `ri` and `ro` through its keyword constructor, with [`rebuild_struct`](@ref).

# Related

  - [`bind_data_benchmark`](@ref)
  - [`DataBenchmarkTracking`](@ref)
  - [`HierarchicalEqualRiskContribution`](@ref)
"""
function bind_data_benchmark(hec::HierarchicalEqualRiskContribution, rd::ReturnsResult)
    ri = bind_data_benchmark(hec.ri, rd)
    ro = bind_data_benchmark(hec.ro, rd)
    return if ri === hec.ri && ro === hec.ro
        hec
    else
        rebuild_struct(hec, (; ri = ri, ro = ro))
    end
end
function non_investable_universe(hec::HierarchicalEqualRiskContribution, ni::VecStr)
    return rebuild_struct(hec, (; opt = non_investable_universe(hec.opt, ni)))
end
"""
    herc_intra_cluster_weights(sca::Option{<:AbstractScalariser}, r::AbstractOptimisationRiskMeasure, rku::VecNum,
                               cl::VecInt) -> VecNum
    herc_intra_cluster_weights(sca::Option{<:AbstractScalariser}, rs::VecOptRM, rkus::VecVecNum,
                               cl::VecInt) -> VecNum

Return the shares that divide the weight of cluster `cl` between its assets.

One measure gives the naive risk parity weights inside the cluster, and ignores `sca`. A vector of measures gives the naive risk parity weights of each measure, and the scalariser combines them into one vector that sums to one.

# Mathematical definition

```math
\\begin{align}
v^{(k)}_i &= \\frac{\\rho_k(\\{i\\})^{-1}}{\\sum_{l \\in C} \\rho_k(\\{l\\})^{-1}} \\quad \\forall\\, i \\in C\\,,\\\\
u_i &= \\begin{cases}
\\sum_{k} s_k \\, v^{(k)}_i & \\text{sum}\\,,\\\\
v^{(k^\\star)}_i,\\; k^\\star = \\underset{k}{\\arg\\max} \\sum_{l \\in C} s_k \\, \\rho_k(\\{l\\}) & \\text{max}\\,,\\\\
v^{(k^\\star)}_i,\\; k^\\star = \\underset{k}{\\arg\\min} \\sum_{l \\in C} s_k \\, \\rho_k(\\{l\\}) & \\text{min}\\,,\\\\
\\frac{1}{\\gamma} \\log \\sum_{k} \\exp\\left(\\gamma \\, s_k \\, v^{(k)}_i\\right) & \\text{log-sum-exp}\\,,
\\end{cases}\\\\
v_i &= \\frac{u_i}{\\sum_{l \\in C} u_l} \\quad \\forall\\, i \\in C\\,.
\\end{align}
```

Where:

  - ``C``: The cluster `cl`.
  - ``\\rho_k``: Risk measure ``k``. One measure is the case of one ``k`` with ``s_k = 1``.
  - ``\\rho_k(\\{i\\})``: Risk of asset ``i`` held alone under ``\\rho_k``.
  - ``v^{(k)}_i``: Naive risk parity weight of asset ``i`` inside ``C`` under ``\\rho_k``.
  - $(math_dict[:s_k_scale])
  - $(math_dict[:gamma_lse])
  - ``u_i``: The combined weight of asset ``i`` before the normalisation.
  - ``v_i``: Share of asset ``i`` in the weight of ``C``.

The four cases are [`SumScalariser`](@ref), [`MaximumScalariser`](@ref), [`MinimumScalariser`](@ref) and [`LogSumExpScalariser`](@ref). `nothing` takes the sum. Under a sum, ``\\boldsymbol{v}`` is the average of the ``\\boldsymbol{v}^{(k)}`` weighted by ``s_k``. A maximum or a minimum selects one measure by its total scaled unitary risk over ``C``, and ``\\boldsymbol{v}`` is that measure's ``\\boldsymbol{v}^{(k)}``. The shares sum to one under every scalariser, so the cluster keeps the weight that the split factors give it. When ``C`` holds an asset of zero risk under ``\\rho_k``, ``\\boldsymbol{v}^{(k)}`` takes the limit that [`normalise_inverse_risks!`](@ref) states.

# Arguments

  - `sca`: Scalarisation strategy.
  - `r`, `rs`: A risk measure, or a vector of them, already resolved by [`factory`](@ref).
  - `rku`, `rkus`: The unitary risks of `r`, or of each measure of `rs`, from [`unitary_expected_risks`](@ref).
  - `cl`: Asset indices of the cluster.

# Returns

  - `v::VecNum`: The shares, of length `length(cl)`, in the order of `cl`.

# Related

  - [`HierarchicalEqualRiskContribution`](@ref)
  - [`herc_cluster_risk`](@ref)
  - [`unitary_expected_risks`](@ref)
  - [`scalarise`](@ref)
"""
function herc_intra_cluster_weights(::Option{<:AbstractScalariser},
                                    ::AbstractOptimisationRiskMeasure, rku::VecNum,
                                    cl::VecInt)
    rk = view(rku, cl)
    return normalise_inverse_risks!(inv.(rk), rk)
end
function herc_intra_cluster_weights(sca::Union{Nothing, SumScalariser, LogSumExpScalariser},
                                    rs::VecOptRM, rkus::VecVecNum, cl::VecInt)
    u = scalarise(sca, pairs(rs)) do (k, r)
        return r.settings.scale * herc_intra_cluster_weights(sca, r, rkus[k], cl)
    end
    return u ./= sum(u)
end
function herc_intra_cluster_weights(sca::Union{MaximumScalariser, MinimumScalariser},
                                    rs::VecOptRM, rkus::VecVecNum, cl::VecInt)
    k = herc_selected_measure(sca, rs, rkus, cl)
    return herc_intra_cluster_weights(sca, rs[k], rkus[k], cl)
end
"""
    herc_selected_measure(sca::Union{MaximumScalariser, MinimumScalariser}, rs::VecOptRM,
                          rkus::VecVecNum, cl::VecInt) -> Integer

Gives the position of the measure that a maximum or a minimum selects for the shares of cluster `cl`.

[`herc_intra_cluster_weights`](@ref) states the selection, by the total scaled unitary risk over the cluster.

# Arguments

  - `sca`: Scalarisation strategy.
  - `rs`: The risk measures, already resolved by [`factory`](@ref).
  - `rkus`: The unitary risks of each measure of `rs`, from [`unitary_expected_risks`](@ref).
  - `cl`: Asset indices of the cluster.

# Returns

  - `k::Integer`: The position in `rs`.

# Related

  - [`herc_intra_cluster_weights`](@ref)
  - [`herc_share_levels`](@ref)
"""
function herc_selected_measure(sca::Union{MaximumScalariser, MinimumScalariser},
                               rs::VecOptRM, rkus::VecVecNum, cl::VecInt)
    return scalarise(sca, pairs(rs); by = first) do (k, r)
        return (r.settings.scale * sum(view(rkus[k], cl)), k)
    end[2]
end
"""
    herc_share_levels(sca::Option{<:AbstractScalariser}, r::AbstractOptimisationRiskMeasure, rku::VecNum,
                      cl::VecInt) -> WeightLevels
    herc_share_levels(sca::Option{<:AbstractScalariser}, rs::VecOptRM, rkus::VecVecNum, cl::VecInt)
        -> WeightLevels

Gives the coefficient and the level of the share of each asset of cluster `cl`.

A share that is not zero has the level zero, and it is its own coefficient. [`herc_intra_cluster_weights`](@ref) gives the shares.

# Algorithm

 1. One measure: give the levels of [`inverse_risk_levels`](@ref) for the risks of the cluster.
 2. A vector under [`MaximumScalariser`](@ref) or [`MinimumScalariser`](@ref): give the levels of the measure that [`herc_selected_measure`](@ref) selects.
 3. A vector of one measure under [`LogSumExpScalariser`](@ref): give the levels of that measure.
 4. A longer vector under [`LogSumExpScalariser`](@ref): give each share the level zero. No share is zero there, because the logarithm of the number of measures is positive.
 5. A vector under a sum: a share is zero when it is zero under each measure. Its level is one, and its coefficient is the average of the coefficients of the measures, weighted by their scales.

# Arguments

  - `sca`: Scalarisation strategy.
  - `r`, `rs`: A risk measure, or a vector of them, already resolved by [`factory`](@ref).
  - `rku`, `rkus`: The unitary risks of `r`, or of each measure of `rs`, from [`unitary_expected_risks`](@ref).
  - `cl`: Asset indices of the cluster.

# Returns

  - `wl::WeightLevels`: The levels, in the order of `cl`.

# Related

  - [`herc_levels`](@ref)
  - [`herc_intra_cluster_weights`](@ref)
"""
function herc_share_levels(::Option{<:AbstractScalariser},
                           ::AbstractOptimisationRiskMeasure, rku::VecNum, cl::VecInt)
    return inverse_risk_levels(view(rku, cl))
end
function herc_share_levels(sca::Union{MaximumScalariser, MinimumScalariser}, rs::VecOptRM,
                           rkus::VecVecNum, cl::VecInt)
    k = herc_selected_measure(sca, rs, rkus, cl)
    return herc_share_levels(sca, rs[k], rkus[k], cl)
end
function herc_share_levels(sca::LogSumExpScalariser, rs::VecOptRM, rkus::VecVecNum,
                           cl::VecInt)
    return if isone(length(rs))
        herc_share_levels(sca, only(rs), only(rkus), cl)
    else
        WeightLevels(herc_intra_cluster_weights(sca, rs, rkus, cl), zeros(Int, length(cl)))
    end
end
function herc_share_levels(sca::Option{<:SumScalariser}, rs::VecOptRM, rkus::VecVecNum,
                           cl::VecInt)
    u = herc_intra_cluster_weights(sca, rs, rkus, cl)
    c = sum(zip(rs, rkus)) do (r, rku)
        return r.settings.scale * herc_share_levels(sca, r, rku, cl).c
    end
    z = iszero.(u)
    return WeightLevels(ifelse.(z, c ./ sum(r -> r.settings.scale, rs), u), Int.(z))
end
"""
    branch_level(own::Number, other::Number) -> Tuple{Number, Int}

Gives the coefficient and the level of the part of a node that goes to one of its two branches.

# Mathematical definition

```math
\\begin{align}
\\left(c,\\, k\\right) &= \\begin{cases}
\\left(\\dfrac{1}{2},\\, 0\\right) & \\rho = \\rho' = 0\\,,\\\\
\\left(1,\\, 0\\right) & \\rho = 0,\\, \\rho' \\neq 0\\,,\\\\
\\left(\\dfrac{1}{\\rho},\\, 1\\right) & \\rho \\neq 0,\\, \\rho' = 0\\,,\\\\
\\left(\\dfrac{\\rho'}{\\rho + \\rho'},\\, 0\\right) & \\textrm{otherwise}\\,.
\\end{cases}
\\end{align}
```

Where:

  - ``\\rho``, ``\\rho'``: Risk of the branch, and risk of the other branch of the node.
  - ``c``, ``k``: The coefficient and the level. A risk ``e`` in place of each risk of zero gives the branch the part ``c\\, e^{k}`` to leading order.

# Arguments

  - `own`: Risk of the branch.
  - `other`: Risk of the other branch.

# Returns

  - `(c, k)::Tuple`: The coefficient and the level.

# Related

  - [`split_branch!`](@ref)
  - [`risk_split_factor`](@ref)
"""
function branch_level(own::Number, other::Number)
    o = one(own + other)
    return if iszero(own)
        (iszero(other) ? o / 2 : o / 1, 0)
    elseif iszero(other)
        (o / own, 1)
    else
        (other / (own + other), 0)
    end
end
"""
    split_branch!(w::VecNum, ln, rn, lrisk::Number, rrisk::Number) -> Nothing
    split_branch!(wl::WeightLevels, ln, rn, lrisk::Number, rrisk::Number) -> Nothing

Scale the weights of the two branches of a node by their parts of the node, in place.

The method for weights multiplies them by the factors of [`risk_split_factor`](@ref). The method for [`WeightLevels`](@ref) multiplies the coefficients and adds the levels of [`branch_level`](@ref).

# Arguments

  - `w`, `wl`: The weights, or their levels, over the whole universe. The function changes them.
  - `ln`, `rn`: Asset indices of the left and of the right branch.
  - `lrisk`, `rrisk`: Risk of the left and of the right branch.

# Returns

  - `nothing`.

# Related

  - [`herc_split!`](@ref)
"""
function split_branch!(w::VecNum, ln, rn, lrisk::Number, rrisk::Number)
    alpha = risk_split_factor(lrisk, rrisk)
    w[ln] .*= alpha
    w[rn] .*= one(alpha) - alpha
    return nothing
end
function split_branch!(wl::WeightLevels, ln, rn, lrisk::Number, rrisk::Number)
    for (n, own, other) in ((ln, lrisk, rrisk), (rn, rrisk, lrisk))
        c, k = branch_level(own, other)
        wl.c[n] .*= c
        wl.k[n] .+= k
    end
    return nothing
end
"""
    herc_split!(s::Union{VecNum, WeightLevels}, clr::AbstractClusteringResult,
                cls::VecVecInt, rkcl::VecNum) -> Nothing

Scale the shares of the assets by the split factors of the nodes above the cut of the dendrogram, in place.

# Algorithm

 1. Build the nodes `nd` of the dendrogram of `N` assets with [`to_tree`](@ref). The cut does the first `N - clr.k` merges of [`cophenetic_order`](@ref), as [`cut_dendrogram`](@ref) does. The other `clr.k - 1` merges are the nodes above the cut, also on a tree with an inversion.
 2. For each node above the cut, read the assets `ln` and `rn` of its two branches, and the clusters `lc` and `rc` inside them.
 3. Sum the risks of `lc` and of `rc`, and scale the two branches with [`split_branch!`](@ref).

# Arguments

  - `s`: The shares of each cluster, or their levels, over the whole universe. The function changes them.
  - `clr`: The clustering result.
  - `cls`: Asset indices of each cluster, one entry per cluster.
  - `rkcl`: Risk of each cluster.

# Returns

  - `nothing`.

# Related

  - [`HierarchicalEqualRiskContribution`](@ref)
  - [`herc_risk`](@ref)
  - [`herc_levels`](@ref)
"""
function herc_split!(s::Union{VecNum, WeightLevels}, clr::AbstractClusteringResult,
                     cls::VecVecInt, rkcl::VecNum)
    nd = to_tree(clr.res)[2]
    N = sum(length, cls)
    # `cut_dendrogram` does the first `N - k` merges of `cophenetic_order`, so the last
    # `k - 1` merges of that order are the nodes above the cut. A sort of the nodes by height
    # alone picks a node inside a cluster when two heights tie at the cut, or below an
    # inversion, and the split factor of that node is `0 / 0`.
    lc = Vector{Int}(undef, 0)
    rc = Vector{Int}(undef, 0)
    for j in view(cophenetic_order(clr.res), (N - clr.k + 1):(N - 1))
        node = nd[N + j]
        ln = pre_order(node.left)
        rn = pre_order(node.right)
        for (i, cl) in pairs(cls)
            if issubset(cl, ln)
                push!(lc, i)
            elseif issubset(cl, rn)
                push!(rc, i)
            end
        end
        split_branch!(s, ln, rn, sum(view(rkcl, lc)), sum(view(rkcl, rc)))
        empty!(lc)
        empty!(rc)
    end
    return nothing
end
"""
    herc_levels(sca::Option{<:AbstractScalariser}, r::OptRM_VecOptRM, rku::AbstractVector,
                clr::AbstractClusteringResult, cls::VecVecInt, rkcl::VecNum, u::Number)
        -> WeightLevels

Gives the coefficient and the level of each raw weight of HERC.

A raw weight is the product of the share of the asset in its cluster and of the split factors above the cluster. The coefficients multiply and the levels add, so a book can hold more than two levels. An asset of zero risk in each of two clusters is the least case with three levels.

Each risk that is exactly zero counts as the same small number, at each ratio that reads it. This is the rule by which two branches of zero risk split at one half, see [`risk_split_factor`](@ref).

# Arguments

  - `sca`: The scalariser of the shares.
  - `r`: The inner risk measure, or a vector of them, already resolved by [`factory`](@ref).
  - `rku`: The unitary risks of `r`, or of each measure of it, from [`unitary_expected_risks`](@ref).
  - `clr`: The clustering result.
  - `cls`: Asset indices of each cluster, one entry per cluster.
  - `rkcl`: Risk of each cluster, from [`herc_risk`](@ref).
  - `u`: The number of small risks that a cluster risk of zero stands for, from [`zero_cluster_risk_unit`](@ref).

# Returns

  - `wl::WeightLevels`: The levels, over the whole universe.

# Related

  - [`HierarchicalEqualRiskContribution`](@ref)
  - [`herc_share_levels`](@ref)
  - [`herc_split!`](@ref)
  - [`zero_weight_levels`](@ref)
"""
function herc_levels(sca::Option{<:AbstractScalariser}, r::OptRM_VecOptRM,
                     rku::AbstractVector, clr::AbstractClusteringResult, cls::VecVecInt,
                     rkcl::VecNum, u::Number)
    N = sum(length, cls)
    wl = WeightLevels(Vector{eltype(rkcl)}(undef, N), Vector{Int}(undef, N))
    for cl in cls
        s = herc_share_levels(sca, r, rku, cl)
        wl.c[cl] = s.c
        wl.k[cl] = s.k
    end
    herc_split!(wl, clr, cls, rkcl ./ u)
    return wl
end
"""
    zero_cluster_risk_unit(sca::Option{<:AbstractScalariser}, r::AbstractOptimisationRiskMeasure) -> Integer
    zero_cluster_risk_unit(sca::Option{<:AbstractScalariser}, rs::VecOptRM) -> Number

Gives the number of small risks that a cluster risk of exactly zero stands for.

[`herc_cluster_risk`](@ref) combines the scaled risks of a vector of measures. With the small risk ``e`` in place of each zero, the cluster risk is ``e`` times the same combination of the scales alone. One measure has no scale there, and its number is one. A vector that holds one measure two times thus gives the weights of that measure.

# Arguments

  - `sca`: The scalariser of the cluster risks.
  - `r`, `rs`: The outer risk measure, or a vector of them.

# Returns

  - `u::Number`: The combination of the scales, or one when it is zero. Each cluster risk is then zero, and the scales give no ratio.

# Related

  - [`herc_levels`](@ref)
  - [`scalarise`](@ref)
"""
function zero_cluster_risk_unit(::Option{<:AbstractScalariser},
                                ::AbstractOptimisationRiskMeasure)
    return 1
end
function zero_cluster_risk_unit(sca::Option{<:AbstractScalariser}, rs::VecOptRM)
    u = scalarise(r -> r.settings.scale, sca, rs)
    return iszero(u) ? one(u) : u
end
"""
    herc_cluster_risk(sca::Option{<:AbstractScalariser}, r::AbstractOptimisationRiskMeasure, rku::VecNum,
                      cl::VecInt, X::MatNum, fees::Option{<:Fees}) -> Number
    herc_cluster_risk(sca::Option{<:AbstractScalariser}, rs::VecOptRM, rkus::VecVecNum, cl::VecInt,
                      X::MatNum, fees::Option{<:Fees}) -> Number

Return the risk of the naive risk parity sub-portfolio of cluster `cl`, the risk from which HERC forms its split factors.

One measure ignores `sca`. A vector of measures builds one sub-portfolio per measure, because the weights follow that measure's own unitary risks, and the scalariser combines their scaled risks into one number.

# Mathematical definition

```math
\\begin{align}
\\tilde{w}^{(k)}_i(C) &= \\frac{\\rho_k(\\{i\\})^{-1}}{\\sum_{l \\in C} \\rho_k(\\{l\\})^{-1}} \\quad \\forall\\, i \\in C\\,,\\\\
p_k &= s_k \\, \\rho_k\\left(\\tilde{\\boldsymbol{w}}^{(k)}(C)\\right)\\,,\\\\
\\tilde{\\rho}(C) &= \\begin{cases}
\\sum_{k} p_k & \\text{sum}\\,,\\\\
\\max_{k} p_k & \\text{max}\\,,\\\\
\\min_{k} p_k & \\text{min}\\,,\\\\
\\frac{1}{\\gamma} \\log \\sum_{k} \\exp\\left(\\gamma \\, p_k\\right) & \\text{log-sum-exp}\\,.
\\end{cases}
\\end{align}
```

Where:

  - ``C``: The cluster `cl`.
  - ``\\rho_k``: Risk measure ``k``. One measure is the case of one ``k``, and its risk is not scaled, so ``s_k = 1``.
  - ``\\rho_k(\\{i\\})``: Risk of asset ``i`` held alone under ``\\rho_k``.
  - ``\\tilde{\\boldsymbol{w}}^{(k)}(C)``: Naive risk parity weights of ``\\rho_k`` inside ``C``, zero outside it.
  - $(math_dict[:s_k_scale])
  - ``p_k``: The scaled risk of the sub-portfolio of ``\\rho_k``.
  - $(math_dict[:gamma_lse])
  - ``\\tilde{\\rho}(C)``: The combined risk of the cluster.

When ``C`` holds an asset of zero risk under ``\\rho_k``, ``\\tilde{\\boldsymbol{w}}^{(k)}(C)`` takes the limit that [`normalise_inverse_risks!`](@ref) states.

The risk of one measure carries no scale. Every cluster would carry the same scale, and a split factor is a ratio of cluster risks, so the scale would cancel.

# Arguments

  - `sca`: Scalarisation strategy.
  - `r`, `rs`: A risk measure, or a vector of them, already resolved by [`factory`](@ref).
  - `rku`, `rkus`: The unitary risks of `r`, or of each measure of `rs`, from [`unitary_expected_risks`](@ref).
  - `cl`: Asset indices of the cluster.
  - `X`: Asset return matrix, observations by assets.
  - `fees`: Fees, or `nothing`.

# Returns

  - `risk::Number`: The combined risk of the cluster.

# Related

  - [`HierarchicalEqualRiskContribution`](@ref)
  - [`herc_intra_cluster_weights`](@ref)
  - [`unitary_expected_risks`](@ref)
  - [`scalarise`](@ref)
"""
function herc_cluster_risk(sca::Option{<:AbstractScalariser},
                           r::AbstractOptimisationRiskMeasure, rku::VecNum, cl::VecInt,
                           X::MatNum, fees::Option{<:Fees})
    w = zeros(eltype(X), size(X, 2))
    w[cl] = herc_intra_cluster_weights(sca, r, rku, cl)
    return expected_risk(r, w, X, fees)
end
function herc_cluster_risk(sca::Option{<:AbstractScalariser}, rs::VecOptRM, rkus::VecVecNum,
                           cl::VecInt, X::MatNum, fees::Option{<:Fees})
    return scalarise(sca, pairs(rs)) do (k, r)
        return r.settings.scale * herc_cluster_risk(sca, r, rkus[k], cl, X, fees)
    end
end
"""
    herc_risk(hec::HierarchicalEqualRiskContribution, pr::AbstractPriorResult,
              cls::VecVecInt, fees::Option{<:Fees}, rd::Option{<:ReturnsResult}) -> Tuple

Compute the shares inside each cluster and the risk of each cluster that HERC allocates with.

# Algorithm

 1. Resolve the inner measure `ri` against `pr` and `hec.opt.slv`, with [`resolve_ucs_measure`](@ref). An [`UncertaintySetVariance`](@ref) fits the estimator of its set on `rd`.
 2. Compute its unitary risks `riku`, with [`unitary_expected_risks`](@ref).
 3. Read the outer measure and the outer scalariser with [`slot_value`](@ref), because each one can hold [`SameAsCounterpart`](@ref). When the outer measure is the same object as `hec.ri`, take `ro = ri` and `roku = riku`, so the two read one fitted set. Otherwise resolve `ro` and compute `roku` the same way.
 4. For each cluster `cl`, under the executor `hec.ex`, write the shares of [`herc_intra_cluster_weights`](@ref) into `w[cl]`, and the risk of [`herc_cluster_risk`](@ref) into the cluster's entry of `rkcl`.

# Arguments

  - `hec`: The optimiser. It gives the measures, the scalarisers `scai` and `scao`, and the executor `ex`.
  - `pr`: Prior result. Its `X` is the return matrix, and its moments resolve the measures.
  - `cls`: Asset indices of each cluster, one entry per cluster.
  - `fees`: Resolved fees, or `nothing`. The caller resolves them on its own universe and strips both liquidation charges, `lq` and `flq`, first, because a cluster-level risk prices no forced exit. The exiting asset is in no cluster, because its column is `NaN`.
  - `rd`: Returns data, on the assets of `pr`.

# Returns

  - `(w, rkcl, ri, ro, riku)::Tuple`: The shares over the whole universe, the risk of each cluster, the two resolved measures, and the unitary risks of the inner measure. The shares of each cluster sum to one, so the split factors still have to scale them.

# Related

  - [`HierarchicalEqualRiskContribution`](@ref)
  - [`herc_intra_cluster_weights`](@ref)
  - [`herc_cluster_risk`](@ref)
  - [`unitary_expected_risks`](@ref)
"""
function herc_risk(hec::HierarchicalEqualRiskContribution, pr::AbstractPriorResult,
                   cls::VecVecInt, fees::Option{<:Fees}, rd::Option{<:ReturnsResult})
    X = pr.X
    ri = resolve_ucs_measure(hec.ri, pr, hec.opt.slv, rd)
    riku = unitary_expected_risks(ri, X, fees)
    hro, scao = slot_value(hec, Val(:ro)), slot_value(hec, Val(:scao))
    ro = hec.ri === hro ? ri : resolve_ucs_measure(hro, pr, hec.opt.slv, rd)
    roku = hec.ri === hro ? riku : unitary_expected_risks(ro, X, fees)
    # A weight is a quotient of two risks, so it takes the type of the returns. A `Float32`
    # sample stays in `Float32`.
    T = eltype(X)
    w = Vector{T}(undef, size(X, 2))
    rkcl = Vector{T}(undef, length(cls))
    FLoops.@floop hec.ex for (i, cl) in pairs(cls)
        w[cl] = herc_intra_cluster_weights(hec.scai, ri, riku, cl)
        rkcl[i] = herc_cluster_risk(scao, ro, roku, cl, X, fees)
    end
    return w, rkcl, ri, ro, riku
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Run the Hierarchical Equal Risk Contribution optimisation.

[`optimise`](@ref) calls this method. The struct [`HierarchicalEqualRiskContribution`](@ref) states the mathematics.

# Algorithm

 1. Resolve every [`TimeDependent`](@ref) field of `hec` to its static default, with [`reset_time_dependent_estimator`](@ref).
 2. Fit the prior `pr` with `opt.pe` on `rd`. The prior reads the returns in the frame that its own `x_src` states. `rd` keeps its raw returns, and the clustering reads the frame that its own `x_src` states.
 3. Find the Investable Mask `imsk` of `pr`. Resolve the fees `fees` on the full universe, and place them on the assets of `imsk`.
 4. Remove the two liquidation charges, `lq` and `flq`, from `fees`, giving `cfees`, the fees that the risks read.
 5. Reduce `pr`, `hec` and `rd` to the assets of `imsk`, with [`investable_reduction`](@ref). `X` is the returns matrix of the reduced `pr`, and `N` its number of assets.
 6. Cluster the assets with `cle`, giving `clr`, and cut its dendrogram into `clr.k` clusters, giving `cls`, the asset indices of each cluster.
 7. Compute the shares `w` and the cluster risks `rkcl` with [`herc_risk`](@ref).
 8. Scale the shares `w` by the split factors of the nodes above the cut, with [`herc_split!`](@ref).
 9. Resolve the weight bounds `wb` from `opt.wb` and `opt.sets`, and divide `w` by its sum.
10. When a weight is zero, compute the levels `wl` of the book with [`herc_levels`](@ref), through [`zero_weight_levels`](@ref).
11. Apply `opt.wf` with [`finalise_levelled_weights`](@ref), giving `retcode`, the final `w` and its levels `wl`.
12. Return a [`HierarchicalEqualRiskContributionResult`](@ref). Its [`HierarchicalResult`](@ref) expands `w` back onto the full asset universe through `imsk`.

# Arguments

  - `hec`: The hierarchical equal risk contribution optimiser to use.
  - $(arg_dict[:rd]) If `isa(hec.opt.pe, AbstractPriorResult)`, a standalone optimisation does not need `rd`, but a fallback, the clustering or the estimator of an uncertainty set can need it.
  - `rmsk`: The mask of a fit again after a refusal, or `nothing` on the first fit.
  - `kwargs`: Keyword arguments that the method accepts and does not read.

# Related

  - [`HierarchicalEqualRiskContribution`](@ref)
  - [`herc_risk`](@ref)
  - [`optimise`](@ref)
"""
function optimise_once(hec::HierarchicalEqualRiskContribution,
                       rd::Option{<:ReturnsResult} = nothing;
                       rmsk::Option{BitVector} = nothing, kwargs...)
    hec = reset_time_dependent_estimator(hec)
    pr = prior(hec.opt.pe, rd)
    # Resolve the fee on the caller's universe before `investable_reduction` narrows `sets`.
    # A name stated over that universe must not be refused because the data delisted the
    # asset. A liquidation charge keyed by name cannot resolve at all once its `w` sits on
    # the complement while `sets` sits on the mask. `investable_fees_view` then places the
    # resolved fee on the axes the mask leaves.
    # A weight is a quotient of two risks, so it takes the type of the returns. A `Float32`
    # sample stays in `Float32`.
    T = eltype(pr.X)
    # An asset that a `FeatureDistance` of the clustering cannot read in the window of its
    # Asset Panel departs with the non-investable assets (`feature_readable_mask`). So does
    # an asset with a gap in the rows that a plain graph reader reads (`graph_reader_mask`).
    # A fit again after a refusal of the distance reader passes its mask as `rmsk`.
    imsk = distance_reader_entry_mask((hec.cle, finaliser_readers(hec.opt.wf)...), pr, rd,
                                      hec.opt.strict; rmsk = rmsk)
    fees = investable_fees_view(fees_constraints(hec.opt.fees, hec.opt.sets;
                                                 strict = hec.opt.strict, datatype = T),
                                imsk, pr.X)
    # The block of the weight finaliser resolves its names on the same universe, and follows
    # the mask as the fee does.
    wf = investable_finaliser(hec.opt.wf, hec.opt.sets, hec.opt.strict, imsk, pr.X)
    # A forced exit is charged once, against the full-universe weight vector the fit
    # rebuilds, so only the result charges it. No sub-problem below holds that vector —
    # the exiting asset is in no cluster, its column being `NaN` — so none prices an exit.
    cfees = strip_liquidation_charges(fees, nothing)
    # The prior fits on the coverage universe and returns a result on the full asset
    # universe, where an asset it could not estimate carries `NaN`. Reduce once, here:
    # the distance the clustering is built from never sees a `NaN`, and the cluster count
    # is chosen on the investable universe. The weights are expanded back in
    # `HierarchicalResult`.
    hec0, pr0, rd0 = hec, pr, rd
    _, pr, hec, rd = investable_reduction(pr, hec, rd, imsk)
    hec = bind_data_benchmark(hec, rd)
    X = pr.X
    N = size(X, 2)
    # A distance reader that refuses an asset the prior kept raises before it clusters. Fit
    # again from the same prior result, without that asset (`distance_reader_refusal_mask`).
    clr = distance_reader_call(clusterise, hec.cle, pr; rd = rd,
                               implied_volatility_kwargs(rd)...)
    rwf = distance_reader_call(fit_finaliser_readers, wf, pr, rd, hec.opt.strict)
    if clr isa DistanceReaderRefusalError || rwf isa DistanceReaderRefusalError
        err = clr isa DistanceReaderRefusalError ? clr : rwf
        return optimise_once(rebuild_struct(hec0,
                                            (;
                                             opt = rebuild_struct(hec0.opt, (; pe = pr0)))),
                             rd0;
                             rmsk = distance_reader_refusal_mask(err, imsk, rd0,
                                                                 hec0.opt.strict),
                             kwargs...)
    end
    assert_clustering_universe(clr, N)
    idx = assignments(clr)
    cls = [findall(x -> x == i, idx) for i in 1:(clr.k)]
    w, rkcl, ri, ro, riku = herc_risk(hec, pr, cls, cfees, rd)
    herc_split!(w, clr, cls, rkcl)
    wb = weight_bounds_constraints(hec.opt.wb, hec.opt.sets; rd = rd, N = N,
                                   strict = hec.opt.strict, datatype = T)
    w /= sum(w)
    wl = zero_weight_levels(w, herc_levels, hec.scai, ri, riku, clr, cls, rkcl,
                            zero_cluster_risk_unit(slot_value(hec, Val(:scao)), ro))
    retcode, w, wl = finalise_levelled_weights(rwf, wb, w, wl, pr, rd, hec.opt.sets, fees,
                                               hec.opt.strict)
    return HierarchicalEqualRiskContributionResult(;
                                                   hr = HierarchicalResult(; pr = pr,
                                                                           wb = wb,
                                                                           fees = fees,
                                                                           retcode = retcode,
                                                                           w = w, wl = wl,
                                                                           imsk = imsk),
                                                   clr = clr, ri = ri, ro = ro,
                                                   scai = hec.scai,
                                                   scao = slot_value(hec, Val(:scao)),
                                                   fb = nothing)
end

export HierarchicalEqualRiskContribution
