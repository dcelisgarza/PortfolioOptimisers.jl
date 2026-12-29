"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the static defaults of the [`HierarchicalRiskParity`](@ref) fields that may hold a [`TimeDependent`](@ref).

The constructor's substitution check and [`time_dependent_field_defaults`](@ref) both read it, so the file states the fold-less value of each field once. A field whose static default is `nothing` has no entry.

# Related

  - [`HierarchicalRiskParity`](@ref)
  - [`time_dependent_field_defaults`](@ref)
  - [`assert_time_dependent_substitution`](@ref)
"""
function hierarchical_risk_parity_td_defaults()::NamedTuple
    return (; ser = HierarchicalSeriation(), r = Variance(), sca = nothing)
end
"""
$(DocStringExtensions.TYPEDEF)

Allocates weights by recursively bisecting the dendrogram's leaf order and splitting each part's weight in inverse proportion to the risk of its two halves.

This is the Hierarchical Risk Parity algorithm. It orders the assets with the seriation `ser`, then splits that order until every part holds one asset. The default seriation clusters the assets and orders the leaves of the dendrogram, as [lopezdeprado2016](@cite) does. A [`SpectralSeriation`](@ref) orders them with no tree, and a [`FixedSeriationResult`](@ref) states the order. The split is stage 3 of [lopezdeprado2016](@cite), recursive bisection, which measures the risk of a half as a variance. Section 12.1.3 of [cajas2025](@cite) extends it to any risk measure, and so does this type. It solves no optimisation problem, so it accepts a risk measure that is not convex. The resolved weight bounds clamp the weights of the two halves at every split, and the weight finaliser of `opt` acts on the result. [`optimise_once`](@ref) states the steps.

# Mathematical definition

The order of the seriation is the root part. A part ``C`` of more than one asset splits into its two halves ``C_1`` and ``C_2``. The split repeats on each half until every part holds one asset. The part's weight ``W(C)`` divides between the two halves:

```math
\\begin{align}
\\tilde{w}_i(C) &= \\frac{\\rho(\\{i\\})^{-1}}{\\sum_{j \\in C} \\rho(\\{j\\})^{-1}} \\quad \\forall\\, i \\in C\\,,\\\\
\\tilde{\\rho}(C) &= \\rho\\left(\\tilde{\\boldsymbol{w}}(C)\\right)\\,,\\\\
\\alpha &= \\frac{\\tilde{\\rho}(C_2)}{\\tilde{\\rho}(C_1) + \\tilde{\\rho}(C_2)}\\,,\\\\
W(C_1) &= \\alpha \\, W(C)\\,,\\\\
W(C_2) &= (1 - \\alpha) \\, W(C)\\,,\\\\
w_i &= W(\\{i\\})\\,.
\\end{align}
```

Where:

  - ``\\rho``: Risk measure `r`, resolved by [`factory`](@ref) against the prior. When `r` is a vector, [`hrp_scalarised_risk`](@ref) states the pair ``\\left(\\tilde{\\rho}(C_1), \\tilde{\\rho}(C_2)\\right)`` that the scalariser `sca` makes.
  - ``\\rho(\\{i\\})``: Risk of asset ``i`` held alone, from [`unitary_expected_risks`](@ref).
  - ``\\tilde{\\boldsymbol{w}}(C)``: Naive risk parity weights inside part ``C``, zero outside it.
  - ``\\tilde{\\rho}(C)``: Risk of that naive risk parity sub-portfolio.
  - $(math_dict[:alpha_split_hier])
  - $(math_dict[:C_halves_hier])
  - ``W(C)``: Weight of part ``C``, with ``W = 1`` for the root part.
  - $(math_dict[:w_i_asset])

Two ratios have no value when a risk is exactly zero, and each one takes its limit there. A constant asset has such a variance, and an asset that never falls below the target has such a lower partial moment.

One asset, or one half, of zero risk takes all of the weight. Several share it equally, which is the limit when their risks go to zero at an equal rate. That rate needs no order of the assets. The assets of zero risk then share ``\\tilde{\\boldsymbol{w}}(C)`` equally, see [`normalise_inverse_risks!`](@ref), and two halves of zero risk split at ``\\alpha = 1/2``, see [`risk_split_factor`](@ref). The value ``1/2`` does not depend on how many assets of zero risk each half holds.

These two weights hold when no weight bound of a half binds, as under the default bounds, zero and one for every asset. [`split_factor_weight_constraints`](@ref) states them under a bound that binds. The weights of the two halves sum to the weight of their part, so ``\\sum_i w_i = 1``. When the weight bounds admit a portfolio, every asset holds its bounds, see [`split_factor_weight_constraints`](@ref).

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    HierarchicalRiskParity(;
        opt::HierarchicalOptimiser = HierarchicalOptimiser(),
        ser::TD{<:SerE_SerR} = HierarchicalSeriation(),
        r::TD{<:OptRM_VecOptRM} = Variance(),
        sca::TD_Option{<:AbstractScalariser} = nothing,
        fb::TDO_Option{<:OptE_Opt} = nothing
    ) -> HierarchicalRiskParity

Keywords correspond to the struct's fields. Fields typed [`TD`](@ref) or [`TDO_Option`](@ref) may hold a [`TimeDependent`](@ref) per-fold schedule instead of a static value. The seriation, the risk measure, the scalariser and the fallback are problem definition, so a cross-validation fold loop resolves them per fold. A fold-less `optimise` runs with each at its static default, which is `nothing` for `fb`.

## Validation

  - If `r` is a vector: `!isempty(r)`. The constructor throws an `IsEmptyError` otherwise.
  - `r` holds no [`NoRisk`](@ref), alone or in a vector. The constructor throws an `ArgumentError` otherwise, through [`assert_risk_measure_required`](@ref), because a measure that is zero for every asset adds no risk to the split.
  - `fb` schedules: `bind !== :nearest`. The constructor throws an `ArgumentError` otherwise.
  - If `r` holds a [`DataBenchmarkTracking`](@ref): `opt.pe` must not state `x_src = ExcessSource()`, see [`assert_data_benchmark_prior`](@ref).
  - A reader that states no source and reads the raw returns data, beside a reader that states `x_src = ExcessSource()`, logs one warning that names its path, see [`warn_raw_readers`](@ref). The head then builds as configured.

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `opt`: Recursively updated through [`factory`](@ref).
  - `r`: Recursively updated through [`factory`](@ref).
  - `fb`: Recursively updated through [`factory`](@ref).

## View parameters

`HierarchicalRiskParity` defines its own [`port_opt_view`](@ref) method rather than deriving one from field tags.

  - The method reads the returns matrix `X` as its third argument. When `opt.pe` holds a prior result, the method replaces `X` with `opt.pe.X`, so it views the children against the observations of that prior, not against the caller's matrix.
  - `r`, `opt` and `ser` recurse through [`port_opt_view`](@ref) with that matrix. A [`FixedSeriationResult`](@ref) keeps the assets of the view in its order.
  - `fb` recurses through [`view_child`](@ref) with that matrix.
  - `sca` stays unchanged.

## Observation weight parameters

[`obs_weights_view`](@ref) indexes these fields to the selected observations:

  - `ser`: Recursively indexed through [`obs_weights_view`](@ref).

# Examples

```jldoctest
julia> HierarchicalRiskParity()
HierarchicalRiskParity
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
  ser ┼ HierarchicalSeriation
      │   cle ┼ ClustersEstimator
      │       │      ce ┼ PortfolioOptimisersCovariance
      │       │         │   ce ┼ Covariance
      │       │         │      │          me ┼ SimpleExpectedReturns
      │       │         │      │             │   w ┴ nothing
      │       │         │      │          ce ┼ GeneralCovariance
      │       │         │      │             │   ce ┼ StatsBase.SimpleCovariance: StatsBase.SimpleCovariance(true)
      │       │         │      │             │    w ┴ nothing
      │       │         │      │   deviation ┼ FullDeviation()
      │       │         │      │           w ┴ nothing
      │       │         │   mp ┼ MatrixProcessing
      │       │         │      │      pdm ┼ PositiveDefinite
      │       │         │      │          │      alg ┼ UnionAll: NearestCorrelationMatrix.Newton
      │       │         │      │          │   kwargs ┴ @NamedTuple{}: NamedTuple()
      │       │         │      │       dn ┼ nothing
      │       │         │      │       dt ┼ nothing
      │       │         │      │   custom ┼ nothing
      │       │         │      │    order ┴ NTuple{4, Symbol}: (:pdm, :dn, :dt, :custom)
      │       │      de ┼ Distance
      │       │         │       power ┼ nothing
      │       │         │   transform ┴ CanonicalDistance()
      │       │     alg ┼ HierarchicalClusteringAlgorithm
      │       │         │       linkage ┼ WardLinkage
      │       │         │               │   presquared ┴ Bool: false
      │       │         │   branchorder ┴ OptimalLeafOrder()
      │       │     onc ┼ OptimalNumberClusters
      │       │         │   max_k ┼ SquareRootClusterCeiling()
      │       │         │       k ┼ SecondOrderDifference
      │       │         │         │   measure ┼ StandardisedValue
      │       │         │         │           │   mv ┼ MeanValue
      │       │         │         │           │      │   w ┴ nothing
      │       │         │         │           │   sv ┼ StandardDeviationValue
      │       │         │         │           │      │           w ┼ nothing
      │       │         │         │           │      │   corrected ┴ Bool: true
      │       │         │         │   central ┴ Bool: false
      │       │   x_src ┴ nothing
    r ┼ Variance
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
  sca ┼ nothing
   fb ┴ nothing
```

# Related

  - [`optimise`](@ref)
  - [`HierarchicalRiskParityResult`](@ref)
  - [`AbstractClusteringOptimisationEstimator`](@ref)
  - [`HierarchicalOptimiser`](@ref)
  - [`HierarchicalEqualRiskContribution`](@ref)
  - [`SchurComplementHierarchicalRiskParity`](@ref)
  - [`unitary_expected_risks`](@ref)
  - [`split_factor_weight_constraints`](@ref)
  - [`factory`](@ref)
  - [`port_opt_view`](@ref)

# References

  - $(ref_dict[:lopezdeprado2016]) Online supplementary materials, Stage 3 and Appendix A.2.
  - $(ref_dict[:cajas2025]) Section 12.1.3.
"""
@propagatable @concrete struct HierarchicalRiskParity <:
                               AbstractClusteringOptimisationEstimator
    """
    $(field_dict[:opt_hier])
    """
    @fprop opt
    """
    $(field_dict[:ser])
    """
    @oprop ser
    """
    $(field_dict[:r])
    """
    @fprop r
    """
    $(field_dict[:sca])
    """
    sca
    """
    $(field_dict[:fb])
    """
    @fprop fb
    function HierarchicalRiskParity(opt::HierarchicalOptimiser, ser::TD{<:SerE_SerR},
                                    r::TD{<:OptRM_VecOptRM},
                                    sca::TD_Option{<:AbstractScalariser},
                                    fb::TDO_Option{<:OptE_Opt})
        assert_no_nearest_bind_optimiser_schedule(fb, :fb, :HierarchicalRiskParity)
        if isa(r, AbstractVector)
            @argcheck(!isempty(r), IsEmptyError("r cannot be empty"))
        end
        assert_risk_measure_required(r, :HierarchicalRiskParity)
        assert_time_dependent_substitution(HierarchicalRiskParity, (; opt, ser, r, sca, fb),
                                           hierarchical_risk_parity_td_defaults())
        assert_data_benchmark_prior(r, opt.pe, :r, :HierarchicalRiskParity, "opt.pe")
        est = new{typeof(opt), typeof(ser), typeof(r), typeof(sca), typeof(fb)}(opt, ser, r,
                                                                                sca, fb)
        warn_raw_readers(est)
        return est
    end
end
function HierarchicalRiskParity(; opt::HierarchicalOptimiser = HierarchicalOptimiser(),
                                ser::TD{<:SerE_SerR} = HierarchicalSeriation(),
                                r::TD{<:OptRM_VecOptRM} = Variance(),
                                sca::TD_Option{<:AbstractScalariser} = nothing,
                                fb::TDO_Option{<:OptE_Opt} = nothing)::HierarchicalRiskParity
    return HierarchicalRiskParity(opt, ser, r, sca, fb)
end
function time_dependent_field_defaults(::HierarchicalRiskParity)::NamedTuple
    return hierarchical_risk_parity_td_defaults()
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return whether the [`HierarchicalRiskParity`](@ref) needs previous portfolio weights.

Returns `true` when `opt.opt`, `opt.r` or `opt.fb` needs previous weights, or when a [`TimeDependent`](@ref) schedule in a field holds a value that does. A [`TurnoverRiskMeasure`](@ref) and a turnover fee both need them.

# Related

  - [`needs_previous_weights`](@ref)
  - [`HierarchicalRiskParity`](@ref)
"""
function needs_previous_weights(opt::HierarchicalRiskParity)
    return (any(f -> needs_previous_weights(getfield(opt, f)),
                time_dependent_fields(opt)) ||
            needs_previous_weights(opt.opt) ||
            needs_previous_weights(opt.r) ||
            needs_previous_weights(opt.fb))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return a view of [`HierarchicalRiskParity`](@ref) `hrp` sliced to asset indices `i`.

When `hrp.opt.pe` holds a prior result, the view reads that prior's `X` in place of the `X` it receives. The struct's `## View parameters` states what each field does.

# Related

  - [`HierarchicalRiskParity`](@ref)
  - [`port_opt_view`](@ref)
"""
function port_opt_view(hrp::HierarchicalRiskParity, i, X::MatNum,
                       args...)::HierarchicalRiskParity
    X = isa(hrp.opt.pe, AbstractPriorResult) ? hrp.opt.pe.X : X
    r = port_opt_view(hrp.r, i, X)
    opt = port_opt_view(hrp.opt, i, X)
    return HierarchicalRiskParity(; r = r, opt = opt, ser = port_opt_view(hrp.ser, i, X),
                                  sca = hrp.sca, fb = view_child(hrp.fb, i, X))
end
"""
    bind_data_benchmark(hrp::HierarchicalRiskParity, rd::ReturnsResult)

Bind every [`DataBenchmarkTracking`](@ref) of the risk measures `r` to the benchmark of the rows that the optimiser fits on.

The optimiser calls it after [`investable_reduction`](@ref), so the benchmark has the rows and the investable columns of the prior. The constructor already refused a data benchmark beside a prior that states `x_src = ExcessSource()`, see [`assert_data_benchmark_prior`](@ref).

# Algorithm

 1. Bind the measures `hrp.r` to `rd` with [`bind_data_benchmark`](@ref), giving `r`.
 2. Return `hrp` itself when `r === hrp.r`.
 3. Otherwise rebuild `hrp` with `r` through its keyword constructor, with [`rebuild_struct`](@ref).

# Related

  - [`bind_data_benchmark`](@ref)
  - [`DataBenchmarkTracking`](@ref)
  - [`HierarchicalRiskParity`](@ref)
"""
function bind_data_benchmark(hrp::HierarchicalRiskParity, rd::ReturnsResult)
    r = bind_data_benchmark(hrp.r, rd)
    return r === hrp.r ? hrp : rebuild_struct(hrp, (; r = r))
end
function non_investable_universe(hrp::HierarchicalRiskParity,
                                 ni::VecStr)::HierarchicalRiskParity
    return rebuild_struct(hrp, (; opt = non_investable_universe(hrp.opt, ni)))
end
"""
    split_factor_weight_constraints(alpha::Number, wb::WeightBounds, w::VecNum,
                                    lc::VecNum, rc::VecNum) -> Tuple

Split the weight of a part between its two halves at a split factor, and clamp the two weights to the weight bounds.

The bounds of a half are the sums of the bounds of its assets. [`HierarchicalRiskParity`](@ref) and [`SchurComplementHierarchicalRiskParity`](@ref) both call it at every split.

# Mathematical definition

```math
\\begin{align}
L(C) &= \\sum_{i \\in C} l_i\\,,\\\\
U(C) &= \\sum_{i \\in C} u_i\\,,\\\\
W_1 &= \\min\\left(U(C_1), \\max\\left(L(C_1), \\alpha \\, W(C)\\right)\\right)\\,,\\\\
W(C_2) &= \\min\\left(U(C_2), \\max\\left(L(C_2), W(C) - W_1\\right)\\right)\\,,\\\\
W(C_1) &= W(C) - W(C_2)\\,.
\\end{align}
```

Where:

  - ``l_i``, ``u_i``: Lower and upper weight bounds of asset ``i``, with ``l_i \\leq u_i``.
  - ``L(C)``, ``U(C)``: Lower and upper bounds on the total weight of part ``C``.
  - $(math_dict[:C_halves_hier])
  - ``W(C)``: Weight of the part ``C`` before the split. It can be zero or negative.
  - $(math_dict[:alpha_split_hier])
  - ``W_1``: The weight of ``C_1`` clamped to its own bounds.
  - ``W(C_1)``, ``W(C_2)``: Weights of the two halves after the split.

The clamp to the bounds of ``C_2`` comes last. When the bounds of the two halves cannot both hold, those of ``C_2`` hold and those of ``C_1`` do not. When ``L(C) \\leq W(C) \\leq U(C)``, both halves hold their bounds. The root part has ``W = 1``. When ``\\sum_i l_i \\leq 1 \\leq \\sum_i u_i``, every part keeps its total inside its bounds. Every asset then holds its own bounds at the last split, up to rounding.

The clamp acts on the weights and not on the factor. A bound on the factor is a bound on the weight divided by ``W(C)``. Rounding can leave a ``W(C)`` of about `1e-17` in place of zero. The division then makes a weight of order one from the rounding error. A negative ``W(C)`` also reverses the order of the two bounds of the factor.

# Algorithm

 1. Read the weight of the part, `c`, from the first member of the left half. Every member of a part carries the weight of the part.
 2. Clamp `alpha * c` to the bounds of the left half, giving `l`.
 3. Clamp `(1 - alpha) * c` to the bounds of the right half, giving `r`. When the clamp of step 2 moves `l`, clamp `c - l` instead.
 4. Return `l` and `r` when the clamp of step 3 does not move `r`, or `c - r` and `r` when it does. The two weights sum to `c`, up to rounding. When no clamp moves a weight, each half gets the product of its share and `c`.

# Arguments

  - `alpha`: The unclamped split factor, the left half's share of the part's weight.
  - `wb`: Resolved weight bounds. `wb.lb` and `wb.ub` must be vectors over the whole universe, which is what [`weight_bounds_constraints`](@ref) returns.
  - `w`: The current weight vector, before this split.
  - `lc`: Asset indices of the left half.
  - `rc`: Asset indices of the right half.

# Returns

  - `(l, r)::Tuple`: The weight of the left half and the weight of the right half.

# Related

  - [`HierarchicalRiskParity`](@ref)
  - [`SchurComplementHierarchicalRiskParity`](@ref)
  - [`risk_split_factor`](@ref)
  - [`WeightBounds`](@ref)
  - [`weight_bounds_constraints`](@ref)
"""
function split_factor_weight_constraints(alpha::Number, wb::WeightBounds, w::VecNum,
                                         lc::VecNum, rc::VecNum)
    c = w[lc[1]]
    (; lb, ub) = wb
    l0 = alpha * c
    l = clamp(l0, sum(view(lb, lc)), sum(view(ub, lc)))
    r0 = l == l0 ? (one(alpha) - alpha) * c : c - l
    r = clamp(r0, sum(view(lb, rc)), sum(view(ub, rc)))
    return r == r0 ? l : c - r, r
end
"""
    bisected_parts(items::AbstractVector) -> Vector

Gives the two halves of each part that holds more than one asset, in order.

# Arguments

  - `items`: The parts, each a vector of asset indices.

# Returns

  - `items`: The halves. Two entries that follow each other are the halves of one part.

# Related

  - [`hrp_weights`](@ref)
  - [`schur_split_weights`](@ref)
"""
function bisected_parts(items::AbstractVector)
    return [i[j:k] for i in items
            for (j, k) in ((1, div(length(i), 2)), (1 + div(length(i), 2), length(i)))
            if length(i) > 1]
end
"""
    split_part!(w::VecNum, wl::Option{<:WeightLevels}, wb::WeightBounds, lc::VecNum,
                rc::VecNum, lrisk::Number, rrisk::Number, u::Number = one(lrisk)) -> Nothing

Shares the weight of a part between its two halves, inside their bounds, in place.

The split factor is that of [`risk_split_factor`](@ref), and [`split_factor_weight_constraints`](@ref) clamps the two weights. When `wl` holds levels, [`split_part_levels!`](@ref) splits them too.

# Arguments

  - `w`: The weights. Every member of a part carries the weight of the part. The function changes them.
  - `wl`: The levels of `w`, or `nothing`. The function changes them.
  - `wb`: Resolved weight bounds, one bound for each asset on each side.
  - `lc`, `rc`: Asset indices of the left and of the right half.
  - `lrisk`, `rrisk`: Risk of the left and of the right half.
  - `u`: The number of small risks that a risk of zero stands for, from [`hrp_scalarised_risk`](@ref). The levels alone read it.

# Returns

  - `nothing`.

# Related

  - [`HierarchicalRiskParity`](@ref)
  - [`SchurComplementHierarchicalRiskParity`](@ref)
"""
function split_part!(w::VecNum, wl::Option{<:WeightLevels}, wb::WeightBounds, lc::VecNum,
                     rc::VecNum, lrisk::Number, rrisk::Number,
                     u::Number = one(lrisk))::Nothing
    alpha = risk_split_factor(lrisk, rrisk)
    l, r = split_factor_weight_constraints(alpha, wb, w, lc, rc)
    if !isnothing(wl)
        c = w[lc[1]]
        clamped = l != alpha * c || r != (one(alpha) - alpha) * c
        # The scales of the measures can be zero, and each risk is then zero.
        n = iszero(u) ? one(u) : u
        split_part_levels!(wl, wb, (lc, rc), (lrisk / n, rrisk / n), (l, r), clamped)
    end
    w[lc] .= l
    w[rc] .= r
    return nothing
end
"""
    split_part_levels!(wl::WeightLevels, wb::WeightBounds, parts::Tuple, risks::Tuple,
                       ws::Tuple, clamped::Bool) -> Nothing

Shares the level of a part between its two halves, in place.

# Mathematical definition

With ``(c, k)`` the coefficient and the level of the part, half ``n`` gets:

```math
\\begin{align}
\\left(c_{n},\\, k_{n}\\right) &= \\begin{cases}
\\left(W_{n},\\, 0\\right) & \\textrm{a bound clamps the split}\\,,\\\\
\\left(0,\\, 0\\right) & W_{n} = 0 \\textrm{ and the bounds hold it there}\\,,\\\\
\\left(c,\\, k\\right) & \\textrm{the bounds hold the other half at zero}\\,,\\\\
\\left(c\\, c_{b},\\, k + k_{b}\\right) & \\textrm{otherwise}\\,.
\\end{cases}
\\end{align}
```

Where:

  - ``W_{n}``: Weight of the half after the split.
  - ``c_{b}``, ``k_{b}``: The coefficient and the level of [`branch_level`](@ref) for the risks of the two halves.

A bound does not go to zero with the small risk, so the two parts of a clamped split have the level zero. The bounds hold a half at zero when its upper bounds sum to zero. They also hold it there when the lower bounds of the other half take the whole weight of a part that is not zero. Such a zero is a true zero.

# Arguments

  - `wl`: The levels. The function changes them.
  - `wb`: Resolved weight bounds, one bound for each asset on each side.
  - `parts`: Asset indices of the left and of the right half.
  - `risks`: Risk of the left and of the right half.
  - `ws`: Weight of the left and of the right half after the split.
  - `clamped`: Whether a bound clamps the split.

# Returns

  - `nothing`.

# Related

  - [`split_part!`](@ref)
  - [`split_factor_weight_constraints`](@ref)
"""
function split_part_levels!(wl::WeightLevels, wb::WeightBounds, parts::Tuple, risks::Tuple,
                            ws::Tuple, clamped::Bool)::Nothing
    i = first(parts[1])
    c, k = wl.c[i], wl.k[i]
    s = sum(ws)
    shut = ntuple(2) do n
        return iszero(ws[n]) && (iszero(sum(view(wb.ub, parts[n]))) ||
                                 !iszero(s) && sum(view(wb.lb, parts[3 - n])) >= s)
    end
    for n in 1:2
        cn, kn = if clamped
            ws[n], 0
        elseif shut[n]
            zero(c), 0
        elseif shut[3 - n]
            c, k
        else
            cb, kb = branch_level(risks[n], risks[3 - n])
            c * cb, k + kb
        end
        wl.c[parts[n]] .= cn
        wl.k[parts[n]] .= kn
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Run the Hierarchical Risk Parity optimisation for a single risk measure.

[`optimise`](@ref) calls this method. The struct [`HierarchicalRiskParity`](@ref) states the mathematics.

Recursive bisection splits the leaf order of the dendrogram, so that order is an input of the allocation. The `branchorder` field of the clustering algorithm states it, see [`AbstractBranchOrder`](@ref).

# Algorithm

 1. Resolve every [`TimeDependent`](@ref) field of `hrp` to its static default, with [`reset_time_dependent_estimator`](@ref).
 2. Fit the prior `pr` with `opt.pe` on `rd`. The prior reads the returns in the frame that its own `x_src` states. `rd` keeps its raw returns, and the clustering reads the frame that its own `x_src` states.
 3. Find the Investable Mask `imsk` of `pr`. Resolve the fees `fees` on the full universe, and place them on the assets of `imsk`.
 4. Remove the two liquidation charges, `lq` and `flq`, from `fees`, giving `cfees`, the fees that the risks read.
 5. Reduce `pr`, `hrp` and `rd` to the assets of `imsk`, with [`investable_reduction`](@ref). `X` is the returns matrix of the reduced `pr`.
 6. Order the assets with `ser`, through [`seriate`](@ref), giving the seriation result `ser`. A distance reader that refuses an asset gives a fit again without it. Check that the order covers the reduced universe with [`assert_seriation_universe`](@ref).
 7. Resolve the risk measure `r` against `pr` and `opt.slv`, with [`resolve_ucs_measure`](@ref). An [`UncertaintySetVariance`](@ref) fits the estimator of its set on the reduced `rd`, so every risk below is the worst case over one fitted set.
 8. Compute the risk of each asset held alone, `rku`, with [`unitary_expected_risks`](@ref).
 9. Resolve the weight bounds `wb` from `opt.wb` and `opt.sets`. Expand a side that resolves to a scalar or to `nothing` to one bound per asset, because [`split_factor_weight_constraints`](@ref) sums the bounds of each half.
10. Split the order with [`hrp_weights`](@ref), giving `w`. The naive risk parity weights of the halves come from [`normalise_inverse_risks!`](@ref), and [`split_factor_weight_constraints`](@ref) clamps each split to `wb`.
11. When a weight is zero, compute the levels `wl` of the book with [`hrp_levels`](@ref), through [`zero_weight_levels`](@ref).
12. Apply the weight finaliser `opt.wf` with [`finalise_levelled_weights`](@ref), giving `retcode`, the final `w` and its levels `wl`.
13. Return a [`HierarchicalRiskParityResult`](@ref). Its [`HierarchicalResult`](@ref) expands `w` back onto the full asset universe through `imsk`.

# Arguments

  - `hrp`: The hierarchical risk parity optimiser to use.
  - $(arg_dict[:rd]) When `hrp.opt.pe` holds a prior result, the allocation reads no returns from `rd`, but a fallback, the seriation or the estimator of an uncertainty set can.
  - `rmsk`: The mask of a fit again after a refusal, or `nothing` on the first fit.
  - `kwargs`: Ignored.

# Related

  - [`HierarchicalRiskParity`](@ref)
  - [`UncertaintySetVariance`](@ref)
  - [`optimise`](@ref)
  - [`optimise_once`](@ref)
"""
function optimise_once(hrp::HierarchicalRiskParity{<:Any, <:Any,
                                                   <:AbstractOptimisationRiskMeasure},
                       rd::Option{<:ReturnsResult} = nothing;
                       rmsk::Option{BitVector} = nothing, kwargs...)
    hrp = reset_time_dependent_estimator(hrp)
    pr = prior(hrp.opt.pe, rd)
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
    imsk = distance_reader_entry_mask((hrp.ser, finaliser_readers(hrp.opt.wf)...), pr, rd,
                                      hrp.opt.strict; rmsk = rmsk)
    fees = investable_fees_view(fees_constraints(hrp.opt.fees, hrp.opt.sets;
                                                 strict = hrp.opt.strict, datatype = T),
                                imsk, pr.X)
    # The block of the weight finaliser resolves its names on the same universe, and follows
    # the mask as the fee does.
    wf = investable_finaliser(hrp.opt.wf, hrp.opt.sets, hrp.opt.strict, imsk, pr.X)
    # A forced exit is charged once, against the full-universe weight vector the fit
    # rebuilds, so only the result charges it. No sub-problem below holds that vector —
    # the exiting asset is in no cluster, its column being `NaN` — so none prices an exit.
    cfees = strip_liquidation_charges(fees, nothing)
    # The prior fits on the coverage universe and returns a result on the full asset
    # universe, where an asset it could not estimate carries `NaN`. Reduce once, here:
    # the distance the clustering is built from never sees a `NaN`, and the cluster count
    # is chosen on the investable universe. The weights are expanded back in
    # `HierarchicalResult`.
    hrp0, pr0, rd0 = hrp, pr, rd
    _, pr, hrp, rd = investable_reduction(pr, hrp, rd, imsk)
    hrp = bind_data_benchmark(hrp, rd)
    X = pr.X
    # Recursive bisection splits the order of the seriation.
    # A distance reader that refuses an asset the prior kept raises before it orders. Fit
    # again from the same prior result, without that asset (`distance_reader_refusal_mask`).
    ser = distance_reader_call(seriate, hrp.ser, pr; rd = rd,
                               implied_volatility_kwargs(rd)...)
    rwf = distance_reader_call(fit_finaliser_readers, wf, pr, rd, hrp.opt.strict)
    if ser isa DistanceReaderRefusalError || rwf isa DistanceReaderRefusalError
        err = ser isa DistanceReaderRefusalError ? ser : rwf
        return optimise_once(rebuild_struct(hrp0,
                                            (;
                                             opt = rebuild_struct(hrp0.opt, (; pe = pr0)))),
                             rd0;
                             rmsk = distance_reader_refusal_mask(err, imsk, rd0,
                                                                 hrp0.opt.strict),
                             kwargs...)
    end
    assert_seriation_universe(ser, size(X, 2))
    r = resolve_ucs_measure(hrp.r, pr, hrp.opt.slv, rd)
    rku = unitary_expected_risks(r, X, cfees)
    wb = weight_bounds_constraints(hrp.opt.wb, hrp.opt.sets; rd = rd, N = size(X, 2),
                                   strict = hrp.opt.strict, datatype = T)
    # The estimator method keeps a scalar or a `nothing` side. The split sums the bounds of
    # each half, so this call expands such a side to one bound per asset.
    wb = weight_bounds_constraints(wb; N = size(X, 2), datatype = T)
    w = hrp_weights(hrp.sca, r, rku, wb, ser.order, X, cfees)
    wl = zero_weight_levels(w, wb, hrp_levels, hrp.sca, r, rku, wb, ser.order, X, cfees)
    retcode, w, wl = finalise_levelled_weights(rwf, wb, w, wl, pr, rd, hrp.opt.sets, fees,
                                               hrp.opt.strict)
    return HierarchicalRiskParityResult(;
                                        hr = HierarchicalResult(; pr = pr, wb = wb,
                                                                fees = fees,
                                                                retcode = retcode, w = w,
                                                                wl = wl, imsk = imsk),
                                        ser = ser, r = r, sca = hrp.sca, fb = nothing)
end
"""
    hrp_scalarised_risk(sca::Option{<:AbstractScalariser}, wu::MatNum, rkus::VecVecNum, lc::VecNum,
                        rc::VecNum, rs::VecOptRM, X::MatNum,
                        fees::Option{<:Fees}) -> Tuple
    hrp_scalarised_risk(sca::Option{<:AbstractScalariser}, wu::MatNum, rku::VecNum, lc::VecNum,
                        rc::VecNum, r::AbstractOptimisationRiskMeasure, X::MatNum,
                        fees::Option{<:Fees}) -> Tuple

Combine several risk measures into the one left and one right risk that a bisection step needs.

Each measure builds its own naive risk parity sub-portfolio for the two halves, because the weights follow that measure's own unitary risks. The scalariser then combines the pairs of the measures into a single pair. The method for one measure gives the pair of that measure, with no scale.

# Mathematical definition

```math
\\begin{align}
\\tilde{w}^{(k)}_i(C) &= \\frac{\\rho_k(\\{i\\})^{-1}}{\\sum_{j \\in C} \\rho_k(\\{j\\})^{-1}} \\quad \\forall\\, i \\in C\\,,\\\\
\\boldsymbol{p}_k &= s_k \\left(\\rho_k\\left(\\tilde{\\boldsymbol{w}}^{(k)}(C_1)\\right), \\rho_k\\left(\\tilde{\\boldsymbol{w}}^{(k)}(C_2)\\right)\\right)\\,,\\\\
\\left(\\tilde{\\rho}(C_1), \\tilde{\\rho}(C_2)\\right) &= \\begin{cases}
\\sum_{k} \\boldsymbol{p}_k & \\text{sum}\\,,\\\\
\\boldsymbol{p}_{k^\\star},\\; k^\\star = \\underset{k}{\\arg\\max}\\, \\boldsymbol{1}^\\intercal \\boldsymbol{p}_k & \\text{max}\\,,\\\\
\\boldsymbol{p}_{k^\\star},\\; k^\\star = \\underset{k}{\\arg\\min}\\, \\boldsymbol{1}^\\intercal \\boldsymbol{p}_k & \\text{min}\\,,\\\\
\\frac{1}{\\gamma} \\log \\sum_{k} \\exp\\left(\\gamma \\, \\boldsymbol{p}_k\\right) & \\text{log-sum-exp}\\,.
\\end{cases}
\\end{align}
```

Where:

  - ``\\rho_k``: Risk measure ``k`` of `rs`.
  - ``\\rho_k(\\{i\\})``: Risk of asset ``i`` held alone under ``\\rho_k``, the entry ``i`` of `rkus[k]`.
  - ``\\tilde{\\boldsymbol{w}}^{(k)}(C)``: Naive risk parity weights of ``\\rho_k`` inside part ``C``, zero outside it.
  - $(math_dict[:s_k_scale])
  - ``\\boldsymbol{p}_k``: The scaled pair of risks of the two halves under ``\\rho_k``.
  - $(math_dict[:C_halves_hier])
  - $(math_dict[:gamma_lse]) The logarithm and the exponential act on each entry of the pair.

When a half holds an asset of zero unitary risk under ``\\rho_k``, ``\\tilde{\\boldsymbol{w}}^{(k)}(C)`` takes the limit that [`normalise_inverse_risks!`](@ref) states.

The four cases are [`SumScalariser`](@ref), [`MaximumScalariser`](@ref), [`MinimumScalariser`](@ref) and [`LogSumExpScalariser`](@ref). A maximum or a minimum selects one measure by the total of its pair and returns that measure's own pair. It does not take the maximum or the minimum of each entry.

# Arguments

  - `sca`: Scalarisation strategy.
  - `wu`: Scratch weight matrix, of size `size(X, 2)` by two. It is refilled per measure.
  - `rkus`, `rku`: The unitary risks of each measure, from [`unitary_expected_risks`](@ref). `rkus[k]` belongs to `rs[k]`, and has length `size(X, 2)`. `rku` belongs to the one measure `r`.
  - `lc`: Asset indices of the left half.
  - `rc`: Asset indices of the right half.
  - `rs`, `r`: Vector of risk measures, or one measure, already resolved by [`factory`](@ref).
  - `X`: Asset return matrix, observations by assets.
  - `fees`: Fees, or `nothing`.

# Returns

  - `(lrisk, rrisk, u)::Tuple`: The combined left and right risk, and the value `u` of the same combination when each measure has the risk one. A combined risk of zero stands for `u` times the small risk of [`WeightLevels`](@ref).

# Related

  - [`HierarchicalRiskParity`](@ref)
  - [`scalarise`](@ref)
  - [`unitary_expected_risks`](@ref)
  - [`herc_intra_cluster_weights`](@ref)
"""
function hrp_scalarised_risk(sca::Option{<:AbstractScalariser}, wu::MatNum, rkus::VecVecNum,
                             lc::VecNum, rc::VecNum, rs::VecOptRM, X::MatNum,
                             fees::Option{<:Fees})
    return scalarise(sca, zip(rs, rkus); by = p -> p[1] + p[2]) do (r, rku)
        return hrp_scalarised_risk(sca, wu, rku, lc, rc, r, X, fees) .* r.settings.scale
    end
end
function hrp_scalarised_risk(::Option{<:AbstractScalariser}, wu::MatNum, rku::VecNum,
                             lc::VecNum, rc::VecNum, r::AbstractOptimisationRiskMeasure,
                             X::MatNum, fees::Option{<:Fees})
    fill!(wu, zero(eltype(wu)))
    lrk = view(rku, lc)
    rrk = view(rku, rc)
    normalise_inverse_risks!(map!(inv, view(wu, lc, 1), lrk), lrk)
    normalise_inverse_risks!(map!(inv, view(wu, rc, 2), rrk), rrk)
    return expected_risk(r, view(wu, :, 1), X, fees),
           expected_risk(r, view(wu, :, 2), X, fees), one(eltype(X))
end
"""
    hrp_weights(sca::Option{<:AbstractScalariser}, r::OptRM_VecOptRM, rku::AbstractVector,
                wb::WeightBounds, order::VecInt, X::MatNum, fees::Option{<:Fees},
                wl::Option{<:WeightLevels} = nothing) -> VecNum

Runs the recursive bisection of Hierarchical Risk Parity, for one risk measure or a vector of them.

# Algorithm

 1. Set every entry of `w` to one, and set `items` to the one part `order`.
 2. Replace each part in `items` that holds more than one asset by its two halves. Stop when `items` is empty.
 3. For each pair of halves, compute the risks `lrisk` and `rrisk` with [`hrp_scalarised_risk`](@ref), and share the weight of the part with [`split_part!`](@ref). Go back to step 2.
 4. Divide `w` by its sum, and the coefficients of `wl` by the same number.

# Arguments

  - `sca`: Scalarisation strategy. One measure does not read it.
  - `r`: The risk measure, or a vector of them, already resolved.
  - `rku`: The unitary risks of `r`, or of each measure of it, from [`unitary_expected_risks`](@ref).
  - `wb`: Resolved weight bounds, one bound for each asset on each side.
  - `order`: The leaf order to split.
  - `X`: Asset return matrix, observations by assets.
  - `fees`: Fees, or `nothing`.
  - `wl`: The levels that the walk fills, or `nothing`.

# Returns

  - `w::VecNum`: The weights, which sum to one.

# Related

  - [`HierarchicalRiskParity`](@ref)
  - [`hrp_levels`](@ref)
"""
function hrp_weights(sca::Option{<:AbstractScalariser}, r::OptRM_VecOptRM,
                     rku::AbstractVector, wb::WeightBounds, order::VecInt, X::MatNum,
                     fees::Option{<:Fees}, wl::Option{<:WeightLevels} = nothing)
    N = size(X, 2)
    wu = Matrix{eltype(X)}(undef, N, 2)
    w = ones(eltype(X), N)
    items = [order]
    while length(items) > 0
        items = bisected_parts(items)
        for i in 1:2:length(items)
            lc = items[i]
            rc = items[i + 1]
            lrisk, rrisk, u = hrp_scalarised_risk(sca, wu, rku, lc, rc, r, X, fees)
            split_part!(w, wl, wb, lc, rc, lrisk, rrisk, u)
        end
    end
    s = sum(w)
    if !isnothing(wl)
        wl.c ./= s
    end
    return w / s
end
"""
    hrp_levels(sca::Option{<:AbstractScalariser}, r::OptRM_VecOptRM, rku::AbstractVector,
               wb::WeightBounds, order::VecInt, X::MatNum, fees::Option{<:Fees})
        -> WeightLevels

Gives the coefficient and the level of each raw weight of Hierarchical Risk Parity.

A second run of [`hrp_weights`](@ref) fills them. A head calls it through [`zero_weight_levels`](@ref), so a book with no weight of zero runs the bisection once. A book whose zeros all come from upper bounds of zero also runs it once.

# Arguments

  - `sca`, `r`, `rku`, `wb`, `order`, `X`, `fees`: The arguments of [`hrp_weights`](@ref).

# Returns

  - `wl::WeightLevels`: The levels, in the order of the columns of `X`.

# Related

  - [`split_part_levels!`](@ref)
  - [`HierarchicalRiskParity`](@ref)
"""
function hrp_levels(sca::Option{<:AbstractScalariser}, r::OptRM_VecOptRM,
                    rku::AbstractVector, wb::WeightBounds, order::VecInt, X::MatNum,
                    fees::Option{<:Fees})
    wl = WeightLevels(ones(eltype(X), size(X, 2)), zeros(Int, size(X, 2)))
    hrp_weights(sca, r, rku, wb, order, X, fees, wl)
    return wl
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Run the Hierarchical Risk Parity optimisation for a vector of risk measures, scalarising each cluster's risk.

[`optimise`](@ref) calls this method. It runs the steps of the single-measure method, with two changes.

# Algorithm

 1. Run steps 1 to 8 of the single-measure method. `r` is now a vector of resolved measures.
 2. Compute the unitary risks of each measure once, `rkus`, with [`unitary_expected_risks`](@ref). They do not depend on the split.
 3. Run steps 9 to 13 of the single-measure method. [`hrp_scalarised_risk`](@ref) combines the measures into one pair of risks at each split, with `sca`.

# Arguments

  - `hrp`: The hierarchical risk parity optimiser to use, with a vector of risk measures.
  - $(arg_dict[:rd]) When `hrp.opt.pe` holds a prior result, the allocation reads no returns from `rd`, but a fallback, the seriation or the estimator of an uncertainty set can.
  - `rmsk`: The mask of a fit again after a refusal, or `nothing` on the first fit.
  - `kwargs`: Ignored.

# Related

  - [`HierarchicalRiskParity`](@ref)
  - [`hrp_scalarised_risk`](@ref)
  - [`optimise`](@ref)
  - [`optimise_once`](@ref)
"""
function optimise_once(hrp::HierarchicalRiskParity{<:Any, <:Any, <:VecOptRM},
                       rd::Option{<:ReturnsResult} = nothing;
                       rmsk::Option{BitVector} = nothing, kwargs...)
    hrp = reset_time_dependent_estimator(hrp)
    pr = prior(hrp.opt.pe, rd)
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
    imsk = distance_reader_entry_mask((hrp.ser, finaliser_readers(hrp.opt.wf)...), pr, rd,
                                      hrp.opt.strict; rmsk = rmsk)
    fees = investable_fees_view(fees_constraints(hrp.opt.fees, hrp.opt.sets;
                                                 strict = hrp.opt.strict, datatype = T),
                                imsk, pr.X)
    # The block of the weight finaliser resolves its names on the same universe, and follows
    # the mask as the fee does.
    wf = investable_finaliser(hrp.opt.wf, hrp.opt.sets, hrp.opt.strict, imsk, pr.X)
    # A forced exit is charged once, against the full-universe weight vector the fit
    # rebuilds, so only the result charges it. No sub-problem below holds that vector —
    # the exiting asset is in no cluster, its column being `NaN` — so none prices an exit.
    cfees = strip_liquidation_charges(fees, nothing)
    # The prior fits on the coverage universe and returns a result on the full asset
    # universe, where an asset it could not estimate carries `NaN`. Reduce once, here:
    # the distance the clustering is built from never sees a `NaN`, and the cluster count
    # is chosen on the investable universe. The weights are expanded back in
    # `HierarchicalResult`.
    hrp0, pr0, rd0 = hrp, pr, rd
    _, pr, hrp, rd = investable_reduction(pr, hrp, rd, imsk)
    hrp = bind_data_benchmark(hrp, rd)
    X = pr.X
    # Recursive bisection splits the order of the seriation.
    # A distance reader that refuses an asset the prior kept raises before it orders. Fit
    # again from the same prior result, without that asset (`distance_reader_refusal_mask`).
    ser = distance_reader_call(seriate, hrp.ser, pr; rd = rd,
                               implied_volatility_kwargs(rd)...)
    rwf = distance_reader_call(fit_finaliser_readers, wf, pr, rd, hrp.opt.strict)
    if ser isa DistanceReaderRefusalError || rwf isa DistanceReaderRefusalError
        err = ser isa DistanceReaderRefusalError ? ser : rwf
        return optimise_once(rebuild_struct(hrp0,
                                            (;
                                             opt = rebuild_struct(hrp0.opt, (; pe = pr0)))),
                             rd0;
                             rmsk = distance_reader_refusal_mask(err, imsk, rd0,
                                                                 hrp0.opt.strict),
                             kwargs...)
    end
    assert_seriation_universe(ser, size(X, 2))
    r = resolve_ucs_measure(hrp.r, pr, hrp.opt.slv, rd)
    rkus = unitary_expected_risks(r, X, cfees)
    wb = weight_bounds_constraints(hrp.opt.wb, hrp.opt.sets; rd = rd, N = size(X, 2),
                                   strict = hrp.opt.strict, datatype = T)
    # As in the single-measure method: one bound per asset on each side.
    wb = weight_bounds_constraints(wb; N = size(X, 2), datatype = T)
    w = hrp_weights(hrp.sca, r, rkus, wb, ser.order, X, cfees)
    wl = zero_weight_levels(w, wb, hrp_levels, hrp.sca, r, rkus, wb, ser.order, X, cfees)
    retcode, w, wl = finalise_levelled_weights(rwf, wb, w, wl, pr, rd, hrp.opt.sets, fees,
                                               hrp.opt.strict)
    return HierarchicalRiskParityResult(;
                                        hr = HierarchicalResult(; pr = pr, wb = wb,
                                                                fees = fees,
                                                                retcode = retcode, w = w,
                                                                wl = wl, imsk = imsk),
                                        ser = ser, r = r, sca = hrp.sca, fb = nothing)
end
@pipe_delegates HierarchicalRiskParity opt
@pipe_route_sigma_ucs HierarchicalRiskParity
"""
    pipe_route(x::HierarchicalRiskParity, t::Val{:cle}, v)
    pipe_accepts(x::HierarchicalRiskParity, t::Val{:cle}) -> Bool
    pipe_route(x::SchurComplementHierarchicalRiskParity, t::Val{:cle}, v)
    pipe_accepts(x::SchurComplementHierarchicalRiskParity, t::Val{:cle}) -> Bool

Route the clustering of a [`Pipeline`](@ref) into the seriation `ser` of HRP or Schur.

The configuration `opt` holds no clustering, so the target goes to `x.ser`. A [`HierarchicalSeriation`](@ref) has the field `cle`, and takes the clustering there. A seriation with no field `cle`, such as a [`SpectralSeriation`](@ref), reads no tree, so the optional target passes without a change, see [`unroutable_target`](@ref).

# Arguments

  - `x`: The optimiser.
  - `t`: The target `:cle`.
  - `v`: The clustering result.

# Returns

  - `x′`: The optimiser with the clustering in its seriation, or `flag::Bool` for `pipe_accepts`.

# Related

  - [`pipe_route`](@ref)
  - [`pipe_accepts`](@ref)
  - [`HierarchicalSeriation`](@ref)
"""
function pipe_route(x::HierarchicalRiskParity, t::Val{:cle}, v)
    return Accessors.set(x, Accessors.PropertyLens{:ser}(), pipe_route(x.ser, t, v))
end
function pipe_accepts(x::HierarchicalRiskParity, t::Val{:cle})::Bool
    return pipe_accepts(x.ser, t)
end
export HierarchicalRiskParity
