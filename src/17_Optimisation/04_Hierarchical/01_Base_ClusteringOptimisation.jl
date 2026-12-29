"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the shared configuration that a hierarchical optimiser holds in its `opt` field.

A subtype is not an optimiser, so [`optimise`](@ref) does not take one. [`HierarchicalOptimiser`](@ref) is the one subtype, and [`HierarchicalRiskParity`](@ref), [`HierarchicalEqualRiskContribution`](@ref) and [`SchurComplementHierarchicalRiskParity`](@ref) each hold one.

# Related

  - [`AbstractBaseOptimisationEstimator`](@ref)
  - [`HierarchicalOptimiser`](@ref)
  - [`AbstractClusteringOptimisationEstimator`](@ref)
"""
abstract type AbstractBaseClusteringOptimisationEstimator <:
              AbstractBaseOptimisationEstimator end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the optimisers that cluster the assets and allocate over the clusters.

It has four subtypes. [`HierarchicalRiskParity`](@ref), [`HierarchicalEqualRiskContribution`](@ref) and [`SchurComplementHierarchicalRiskParity`](@ref) hold a [`HierarchicalOptimiser`](@ref) in the field `opt` and a fallback in the field `fb`. The methods of this file that dispatch on the family read those two fields, so a new subtype that holds them needs no method of its own for time-dependent constraints. [`NestedClustered`](@ref) holds neither field, and it overrides all four of those methods.

# Related

  - [`AbstractNonFiniteAllocationOptimisationEstimator`](@ref)
  - [`HierarchicalRiskParity`](@ref)
  - [`HierarchicalEqualRiskContribution`](@ref)
  - [`SchurComplementHierarchicalRiskParity`](@ref)
  - [`NestedClustered`](@ref)
  - [`AbstractBaseClusteringOptimisationEstimator`](@ref)
"""
abstract type AbstractClusteringOptimisationEstimator <:
              AbstractNonFiniteAllocationOptimisationEstimator end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return `true` when a clustering optimiser, or an estimator it holds, carries a [`TimeDependent`](@ref) schedule.

The optimiser is time-dependent when any one of three things holds:

  - one of its own fields holds a schedule that [`time_dependent_fields`](@ref) returns;
  - its inner optimiser `opt.opt` is time-dependent;
  - its fallback `opt.fb` is time-dependent.

[`NestedClustered`](@ref) overrides this with its own method.

# Arguments

  - `opt`: Clustering optimiser that holds the fields `opt` and `fb`.

# Returns

  - `flag::Bool`: `true` when a fold loop must resolve a schedule before the optimiser runs.

# Related

  - [`update_time_dependent_estimator`](@ref)
  - [`reset_time_dependent_estimator`](@ref)
  - [`time_dependent_fields`](@ref)
"""
function is_time_dependent(opt::AbstractClusteringOptimisationEstimator)
    return (!isempty(time_dependent_fields(opt)) ||
            is_time_dependent(opt.opt) ||
            is_time_dependent(opt.fb))
end
function assert_time_dependent_fold_count(opt::AbstractClusteringOptimisationEstimator,
                                          n::Integer, all_binds::Bool = true)::Nothing
    assert_time_dependent_fields_fold_count(opt, n, all_binds)
    assert_time_dependent_fold_count(opt.opt, n, all_binds)
    assert_time_dependent_fold_count(opt.fb, n, all_binds)
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Replace every [`TimeDependent`](@ref) schedule of a clustering optimiser with its value at the fold that `ctx` describes.

The fallback is resolved after the optimiser's own fields, so a fallback that a schedule selects for this fold is itself resolved. [`NestedClustered`](@ref) overrides this with its own method.

# Algorithm

 1. Return `opt` unchanged when [`is_time_dependent`](@ref) is `false`.
 2. Replace each scheduled field of `opt` with its value at the fold, through [`update_time_dependent_fields`](@ref). This gives the new `opt`.
 3. Resolve the inner optimiser `opt.opt` and the fallback `opt.fb` of the new `opt` with the same `ctx` and `all_binds`.
 4. Rebuild `opt` with the two resolved estimators, through [`rebuild_struct`](@ref).

# Arguments

  - `opt`: Clustering optimiser that holds the fields `opt` and `fb`.
  - `ctx`: Fold context of the current fold.
  - `all_binds`: Whether the fold loop resolves the schedules bound to `:nearest` as well as those bound to `:outermost`.

# Returns

  - `opt`: The optimiser with no schedule left for this fold loop, of the same type as the input.

# Related

  - [`is_time_dependent`](@ref)
  - [`reset_time_dependent_estimator`](@ref)
  - [`TimeDependentContext`](@ref)
"""
function update_time_dependent_estimator(opt::AbstractClusteringOptimisationEstimator,
                                         ctx::TimeDependentContext, all_binds::Bool = true)
    if !is_time_dependent(opt)
        return opt
    end
    opt = update_time_dependent_fields(opt, ctx, all_binds)
    return rebuild_struct(opt,
                          (; opt = update_time_dependent_estimator(opt.opt, ctx, all_binds),
                           fb = update_time_dependent_estimator(opt.fb, ctx, all_binds)))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Replace every [`TimeDependent`](@ref) schedule of a clustering optimiser with its static default.

A fold-less [`optimise`](@ref) calls it first, so the optimiser runs with each scheduled field at its default. [`NestedClustered`](@ref) overrides this with its own method.

# Algorithm

 1. Return `opt` unchanged when [`is_time_dependent`](@ref) is `false`.
 2. Replace each scheduled field of `opt` with its static default, through [`reset_time_dependent_fields`](@ref). This gives the new `opt`.
 3. Reset the inner optimiser `opt.opt` and the fallback `opt.fb` of the new `opt`.
 4. Rebuild `opt` with the two reset estimators, through [`rebuild_struct`](@ref).

# Arguments

  - `opt`: Clustering optimiser that holds the fields `opt` and `fb`.

# Returns

  - `opt`: The optimiser with no schedule left, of the same type as the input.

# Related

  - [`is_time_dependent`](@ref)
  - [`update_time_dependent_estimator`](@ref)
  - [`hierarchical_optimiser_td_defaults`](@ref)
"""
function reset_time_dependent_estimator(opt::AbstractClusteringOptimisationEstimator)
    if !is_time_dependent(opt)
        return opt
    end
    opt = reset_time_dependent_fields(opt)
    return rebuild_struct(opt,
                          (; opt = reset_time_dependent_estimator(opt.opt),
                           fb = reset_time_dependent_estimator(opt.fb)))
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the fields that the results of hierarchical risk parity and hierarchical equal risk contribution share.

The order or the clustering that the allocation read is not a shared field. [`HierarchicalRiskParityResult`](@ref) holds its seriation in `ser`, and [`HierarchicalEqualRiskContributionResult`](@ref) holds its clustering in `clr`.

[`HierarchicalRiskParityResult`](@ref) and [`HierarchicalEqualRiskContributionResult`](@ref) each hold it as their first field, `hr`, as a JuMP result holds a [`JuMPOptimisationResult`](@ref) as `jr`. Each of the two adds the risk measures and the scalarisers of its own estimator, and ends in the fallback field `fb`.

The core holds no `fb`. The generic `factory(res, fb)` rebuilds a result from all of its fields but the last, and puts `fb` in the last field. Each of the two results ends in `fb`, so that method keeps the core unchanged. The core is not an [`AbstractOptimisationResult`](@ref), so `factory(res, fb)` does not take it.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    HierarchicalResult(;
        pr::Option{<:AbstractPriorResult},
        wb::Option{<:WeightBounds},
        fees::Option{<:Fees},
        retcode::AbstractOptimisationReturnCode,
        w::Option{<:VecNum},
        wl::Option{<:WeightLevels} = nothing,
        imsk::Option{<:BitVector} = nothing
    ) -> HierarchicalResult

Keywords correspond to the struct's fields.

The keyword constructor expands `w` from the investable assets to the full universe, through [`expand_investable_weights`](@ref), and then calls the positional constructor. [`HierarchicalRiskParity`](@ref) and [`HierarchicalEqualRiskContribution`](@ref) build their results through the keyword constructor, so the stored `w` has one entry per asset of the universe, and a non-investable asset holds zero. When `imsk` is `nothing`, `w` is stored as it is given. The positional constructor always stores `w` as it is given, so it is the constructor for weights that are already expanded.

# Related

  - [`AbstractBaseHierarchicalOptimisationResult`](@ref)
  - [`HierarchicalRiskParityResult`](@ref)
  - [`HierarchicalEqualRiskContributionResult`](@ref)
  - [`investable_reduction`](@ref)
  - [`expand_investable_weights`](@ref)
"""
@concrete struct HierarchicalResult <: AbstractBaseHierarchicalOptimisationResult
    """
    $(field_dict[:pr])
    """
    pr
    """
    $(field_dict[:wb])
    """
    wb
    """
    $(field_dict[:fees])
    """
    fees
    """
    $(field_dict[:retcode])
    """
    retcode
    """
    $(field_dict[:pw])
    """
    w
    """
    $(field_dict[:wl])
    """
    wl::Option{WeightLevels}
    """
    $(field_dict[:imsk])
    """
    imsk
    function HierarchicalResult(pr::Option{<:AbstractPriorResult},
                                wb::Option{<:WeightBounds}, fees::Option{<:Fees},
                                retcode::AbstractOptimisationReturnCode,
                                w::Option{<:VecNum}, wl::Option{<:WeightLevels},
                                imsk::Option{<:BitVector})
        return new{typeof(pr), typeof(wb), typeof(fees), typeof(retcode), typeof(w),
                   typeof(imsk)}(pr, wb, fees, retcode, w, wl, imsk)
    end
end
function HierarchicalResult(; pr::Option{<:AbstractPriorResult}, wb::Option{<:WeightBounds},
                            fees::Option{<:Fees}, retcode::AbstractOptimisationReturnCode,
                            w::Option{<:VecNum}, wl::Option{<:WeightLevels} = nothing,
                            imsk::Option{<:BitVector} = nothing)::HierarchicalResult
    return HierarchicalResult(pr, wb, fees, retcode, expand_investable_weights(imsk, w),
                              expand_investable_weights(imsk, wl), imsk)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Assert that a clustering covers exactly the assets the optimisation allocates over.

[`clusterise`](@ref) returns a fitted [`AbstractClusteringResult`](@ref) unchanged, so a caller who states one instead of an estimator also states the leaf order, and nothing slices that order. Under an Investable Mask, or inside a subset or a nested view, the optimisation runs on fewer assets than the caller clustered. The leaf order would then index the wrong columns, and the optimisation would return wrong weights without an error. This check raises before the leaf order is read.

To keep one clustering method while the universe changes, state a [`ClustersEstimator`](@ref). It refits on each window, so its result always matches.

# Algorithm

 1. Read one cluster label per asset with [`assignments`](@ref).
 2. Throw a `DimensionMismatch` when their count is not `N`.

# Arguments

  - `clr`: Clustering result, fitted by [`clusterise`](@ref) or stated by the caller.
  - `N`: Number of assets the optimisation runs on, after the reduction.

# Validation

  - The clustering carries one label per asset of the reduced universe, else a `DimensionMismatch` is raised.

# Returns

  - `nothing`.

# Related

  - [`clusterise`](@ref)
  - [`Clusters`](@ref)
  - [`ClustersEstimator`](@ref)
  - [`investable_reduction`](@ref)
"""
function assert_clustering_universe(clr::AbstractClusteringResult, N::Integer)::Nothing
    Nc = length(assignments(clr))
    @argcheck(Nc == N,
              DimensionMismatch("the clustering covers $(Nc) assets, but the optimisation runs on $(N). A fitted clustering result is used exactly as stated, so it must be stated over the universe the optimisation runs on. State a `ClustersEstimator` instead when the universe changes."))
    return nothing
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the weights and the fitted state of a hierarchical risk parity optimisation.

[`HierarchicalRiskParity`](@ref) returns it. It holds the shared [`HierarchicalResult`](@ref) as `hr`, the seriation result whose order the bisection split as `ser`, and the risk measure and the scalariser of its estimator, with the measure stored resolved. A [`HierarchicalSeriationResult`](@ref) in `ser` holds the clustering, `res.ser.clr`.

Every property of `hr` reads through this type, so `res.w`, `res.pr`, `res.wb`, `res.fees`, `res.retcode` and `res.imsk` read as if they were fields of `res`.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    HierarchicalRiskParityResult(;
        hr::HierarchicalResult,
        ser::AbstractSeriationResult,
        r::BaseRM_VecBaseRM,
        sca::Option{<:AbstractScalariser},
        fb::Option{<:OptE_Opt_FbChain}
    ) -> HierarchicalRiskParityResult

Keywords correspond to the struct's fields.

# Related

  - [`AbstractHierarchicalOptimisationResult`](@ref)
  - [`HierarchicalResult`](@ref)
  - [`HierarchicalRiskParity`](@ref)
  - [`HierarchicalEqualRiskContributionResult`](@ref)
"""
@concrete struct HierarchicalRiskParityResult <: AbstractHierarchicalOptimisationResult
    """
    $(field_dict[:hr_core])
    """
    hr <: HierarchicalResult
    """
    $(field_dict[:ser_res])
    """
    ser
    """
    $(field_dict[:r_res])
    """
    r::BaseRM_VecBaseRM
    """
    $(field_dict[:sca_res])
    """
    sca::Option{<:AbstractScalariser}
    """
    $(field_dict[:fb_res])
    """
    fb
    function HierarchicalRiskParityResult(hr::HierarchicalResult,
                                          ser::AbstractSeriationResult, r::BaseRM_VecBaseRM,
                                          sca::Option{<:AbstractScalariser},
                                          fb::Option{<:OptE_Opt_FbChain})
        return new{typeof(hr), typeof(ser), typeof(fb)}(hr, ser, r, sca, fb)
    end
end
function HierarchicalRiskParityResult(; hr::HierarchicalResult,
                                      ser::AbstractSeriationResult, r::BaseRM_VecBaseRM,
                                      sca::Option{<:AbstractScalariser},
                                      fb::Option{<:OptE_Opt_FbChain})::HierarchicalRiskParityResult
    return HierarchicalRiskParityResult(hr, ser, r, sca, fb)
end
# Unique fields resolve directly; every other property forwards into the embedded core, so
# `res.w`, `res.pr`, `res.wb`, `res.fees` and `res.retcode` stay source-compatible across the
# split. The rule is declared per leaf rather than on the abstract type, because
# `SchurComplementHierarchicalRiskParityResult` joins the family with flat fields and has no `hr`.
@forward_properties HierarchicalRiskParityResult begin
    forward(hr)
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the weights and the fitted state of a hierarchical equal risk contribution optimisation.

[`HierarchicalEqualRiskContribution`](@ref) returns it. It holds the shared [`HierarchicalResult`](@ref) as `hr`, and the two risk measures and the two scalarisers of its estimator, one pair inside the clusters and one pair across them. Both measures are stored resolved. The types of the measures and of the scalarisers are not type parameters of the Result, so the Results of two such estimators have one type, and a verb that reads them compiles one time.

It also holds the clustering that cut the assets into clusters as `clr`. Every property of `hr` reads through this type, so `res.w`, `res.pr`, `res.wb`, `res.fees`, `res.retcode` and `res.imsk` read as if they were fields of `res`.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    HierarchicalEqualRiskContributionResult(;
        hr::HierarchicalResult,
        clr::AbstractClusteringResult,
        ri::BaseRM_VecBaseRM,
        ro::BaseRM_VecBaseRM,
        scai::Option{<:AbstractScalariser},
        scao::Option{<:AbstractScalariser},
        fb::Option{<:OptE_Opt_FbChain}
    ) -> HierarchicalEqualRiskContributionResult

Keywords correspond to the struct's fields.

# Related

  - [`AbstractHierarchicalOptimisationResult`](@ref)
  - [`HierarchicalResult`](@ref)
  - [`HierarchicalEqualRiskContribution`](@ref)
  - [`HierarchicalRiskParityResult`](@ref)
"""
@concrete struct HierarchicalEqualRiskContributionResult <:
                 AbstractHierarchicalOptimisationResult
    """
    $(field_dict[:hr_core])
    """
    hr <: HierarchicalResult
    """
    $(field_dict[:clr])
    """
    clr
    """
    $(field_dict[:ri_res])
    """
    ri::BaseRM_VecBaseRM
    """
    $(field_dict[:ro_res])
    """
    ro::BaseRM_VecBaseRM
    """
    $(field_dict[:scai])
    """
    scai::Option{<:AbstractScalariser}
    """
    $(field_dict[:scao])
    """
    scao::Option{<:AbstractScalariser}
    """
    $(field_dict[:fb_res])
    """
    fb
    function HierarchicalEqualRiskContributionResult(hr::HierarchicalResult,
                                                     clr::AbstractClusteringResult,
                                                     ri::BaseRM_VecBaseRM,
                                                     ro::BaseRM_VecBaseRM,
                                                     scai::Option{<:AbstractScalariser},
                                                     scao::Option{<:AbstractScalariser},
                                                     fb::Option{<:OptE_Opt_FbChain})
        return new{typeof(hr), typeof(clr), typeof(fb)}(hr, clr, ri, ro, scai, scao, fb)
    end
end
function HierarchicalEqualRiskContributionResult(; hr::HierarchicalResult,
                                                 clr::AbstractClusteringResult,
                                                 ri::BaseRM_VecBaseRM, ro::BaseRM_VecBaseRM,
                                                 scai::Option{<:AbstractScalariser},
                                                 scao::Option{<:AbstractScalariser},
                                                 fb::Option{<:OptE_Opt_FbChain})::HierarchicalEqualRiskContributionResult
    return HierarchicalEqualRiskContributionResult(hr, clr, ri, ro, scai, scao, fb)
end
@forward_properties HierarchicalEqualRiskContributionResult begin
    forward(hr)
end
"""
    result_investable_mask(res::HierarchicalResult)
    result_investable_mask(res::HierarchicalRiskParityResult)
    result_investable_mask(res::HierarchicalEqualRiskContributionResult)

Read the Investable Mask a hierarchical result reduced on.

The core holds the mask in its field `imsk`, and each of the two leaves holds the core in its field `hr`. The generic method returns `nothing` for a result type that has no method of its own, and the property that a leaf forwards does not change the dispatch. So each leaf reads the mask through `hr`. Without these methods, a fold would keep the full weight vector and charge against it a per-asset fee that the result holds for the investable assets only.

# Arguments

  - `res`: A hierarchical result, or one of its two leaves.

# Returns

  - `imsk::Option{BitVector}`: The Investable Mask, or `nothing` when the optimisation reduced on nothing.

# Related

  - [`result_investable_mask`](@ref)
  - [`HierarchicalResult`](@ref)
  - [`HierarchicalRiskParityResult`](@ref)
  - [`HierarchicalEqualRiskContributionResult`](@ref)
"""
function result_investable_mask(res::HierarchicalResult)
    return res.imsk
end
function result_investable_mask(res::Union{HierarchicalRiskParityResult,
                                           HierarchicalEqualRiskContributionResult})
    return result_investable_mask(res.hr)
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the prior, the bounds and the fees that a hierarchical optimiser shares with its siblings.

[`HierarchicalRiskParity`](@ref), [`HierarchicalEqualRiskContribution`](@ref) and [`SchurComplementHierarchicalRiskParity`](@ref) each hold one in their field `opt`. Each of them uses these fields to select the returns, fit the prior, resolve the fees and the weight bounds, and finalise the weights. The input that orders or cuts the assets is not shared: HRP and Schur hold a seriation in `ser`, and HERC holds a clustering in `cle`.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    HierarchicalOptimiser(;
        pe::Onl{<:TD{<:PrE_Pr}} = EmpiricalPrior(),
        slv::Option{<:Slv_VecSlv} = nothing,
        wb::TD_Option{<:WbE_Wb} = WeightBounds(),
        fees::TD_Option{<:FeesE_Fees} = nothing,
        sets::TD_Option{<:UniverseSets} = nothing,
        wf::TD{<:AbstractWeightFinaliser} = IterativeWeightFinaliser(),
        strict::Bool = false,
        cache::Option{<:ReturnsBufferState} = nothing
    ) -> HierarchicalOptimiser

Keywords correspond to the struct's fields. A field typed [`TD`](@ref) or [`TD_Option`](@ref) can hold a [`TimeDependent`](@ref) schedule, one value per fold, in place of a static value. A cross-validation fold loop resolves the schedule on each fold, and a fold-less `optimise` runs with the field at its static default. These fields are the problem definition: the prior estimator, the weight bounds, the fees, the asset sets and the weight finaliser. The fields `slv` and `strict` control the execution, and they are always static.

## Validation

  - If `wb`, or a slot of `wf`, is keyed by name ([`name_keyed`](@ref)): `!isnothing(sets)`. A [`ScoreWeightBounds`](@ref) with a number or a vector of numbers in `val` names no asset and needs no sets.
  - The rule of [`assert_data_benchmark_prior`](@ref) for a tracking error in a slot of `wf`.
  - If a field holds a [`TimeDependent`](@ref) schedule: the constructor runs again with each value of the schedule in that field, so a value that the constructor refuses raises here and not in a later fold.

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `fees`: Recursively updated through [`factory`](@ref).
  - `wf`: Recursively updated through [`factory`](@ref).
  - `cache`: Carried unchanged through [`factory`](@ref).

## View parameters

[`port_opt_view`](@ref) takes the view of these `@vprop` fields at the selected indices:

  - `pe`: Recursively viewed through [`port_opt_view`](@ref).
  - `wb`: Recursively viewed through [`port_opt_view`](@ref).
  - `fees`: Recursively viewed through [`port_opt_view`](@ref).
  - `sets`: Sliced to the selected indices through [`port_opt_view`](@ref).
  - `wf`: Recursively viewed through [`port_opt_view`](@ref).
  - `cache`: Sliced to the selected assets through [`port_opt_view`](@ref).

## Observation weight parameters

[`obs_weights_view`](@ref) indexes these fields to the selected observations:

  - `pe`: Recursively indexed through [`obs_weights_view`](@ref).
  - `fees`: Recursively indexed through [`obs_weights_view`](@ref).
  - `wf`: Recursively indexed through [`obs_weights_view`](@ref).
  - `cache`: Removed by [`obs_weights_view`](@ref), because a state has no slice on the observation axis.

# Examples

```jldoctest
julia> HierarchicalOptimiser()
HierarchicalOptimiser
      pe ┼ EmpiricalPrior
         │           ce ┼ PortfolioOptimisersCovariance
         │              │   ce ┼ Covariance
         │              │      │          me ┼ SimpleExpectedReturns
         │              │      │             │   w ┴ nothing
         │              │      │          ce ┼ GeneralCovariance
         │              │      │             │   ce ┼ StatsBase.SimpleCovariance: StatsBase.SimpleCovariance(true)
         │              │      │             │    w ┴ nothing
         │              │      │   deviation ┼ FullDeviation()
         │              │      │           w ┴ nothing
         │              │   mp ┼ MatrixProcessing
         │              │      │      pdm ┼ PositiveDefinite
         │              │      │          │      alg ┼ UnionAll: NearestCorrelationMatrix.Newton
         │              │      │          │   kwargs ┴ @NamedTuple{}: NamedTuple()
         │              │      │       dn ┼ nothing
         │              │      │       dt ┼ nothing
         │              │      │   custom ┼ nothing
         │              │      │    order ┴ NTuple{4, Symbol}: (:pdm, :dn, :dt, :custom)
         │           me ┼ SimpleExpectedReturns
         │              │   w ┴ nothing
         │      horizon ┼ nothing
         │   fill_limit ┼ nothing
         │        x_src ┴ nothing
     slv ┼ nothing
      wb ┼ WeightBounds
         │   lb ┼ Float64: 0.0
         │   ub ┴ Float64: 1.0
    fees ┼ nothing
    sets ┼ nothing
      wf ┼ IterativeWeightFinaliser
         │   max_iters ┴ Int64: 100
  strict ┴ Bool: false
```

# Related

  - [`AbstractBaseClusteringOptimisationEstimator`](@ref)
  - [`HierarchicalRiskParity`](@ref)
  - [`HierarchicalEqualRiskContribution`](@ref)
  - [`SchurComplementHierarchicalRiskParity`](@ref)
  - [`factory`](@ref)
  - [`port_opt_view`](@ref)
  - [`obs_weights_view`](@ref)
"""
@propagatable @concrete struct HierarchicalOptimiser <:
                               AbstractBaseClusteringOptimisationEstimator
    """
    $(field_dict[:pe])
    """
    @vprop @oprop pe
    """
    $(field_dict[:slv])
    """
    slv
    """
    $(field_dict[:wb])
    """
    @vprop wb
    """
    $(field_dict[:fees])
    """
    @fprop @vprop fees
    """
    $(field_dict[:sets])
    """
    @vprop sets
    """
    $(field_dict[:wf])
    """
    @fprop @vprop @oprop wf
    """
    $(field_dict[:strict_opt]) Under `true` the fit also refuses an asset with a gap in the rows that a plain graph reader reads, which it otherwise drops with a warning, see [`graph_reader_mask`](@ref). It also refuses an asset that a distance reader of the fit cannot estimate, which it otherwise drops with a warning, see [`distance_reader_refusal_mask`](@ref).
    """
    strict
    """
    $(field_dict[:cache_opt])
    """
    @fprop @vprop cache
    function HierarchicalOptimiser(pe::Onl{<:TD{<:PrE_Pr}}, slv::Option{<:Slv_VecSlv},
                                   wb::TD_Option{<:WbE_Wb}, fees::TD_Option{<:FeesE_Fees},
                                   sets::TD_Option{<:UniverseSets},
                                   wf::TD{<:AbstractWeightFinaliser}, strict::Bool,
                                   cache::Option{<:ReturnsBufferState})
        if name_keyed(wb) || name_keyed(wf)
            @argcheck(!isnothing(sets), IsNothingError("sets cannot be nothing"))
        end
        assert_data_benchmark_prior(wf, pe, :wf, :HierarchicalOptimiser)
        assert_time_dependent_substitution(HierarchicalOptimiser,
                                           (; pe, slv, wb, fees, sets, wf, strict),
                                           hierarchical_optimiser_td_defaults())
        return new{typeof(pe), typeof(slv), typeof(wb), typeof(fees), typeof(sets),
                   typeof(wf), typeof(strict), typeof(cache)}(pe, slv, wb, fees, sets, wf,
                                                              strict, cache)
    end
end
function HierarchicalOptimiser(; pe::Onl{<:TD{<:PrE_Pr}} = EmpiricalPrior(),
                               slv::Option{<:Slv_VecSlv} = nothing,
                               wb::TD_Option{<:WbE_Wb} = WeightBounds(),
                               fees::TD_Option{<:FeesE_Fees} = nothing,
                               sets::TD_Option{<:UniverseSets} = nothing,
                               wf::TD{<:AbstractWeightFinaliser} = IterativeWeightFinaliser(),
                               strict::Bool = false,
                               cache::Option{<:ReturnsBufferState} = nothing)::HierarchicalOptimiser
    return HierarchicalOptimiser(pe, slv, wb, fees, sets, wf, strict, cache)
end
function non_investable_universe(opt::HierarchicalOptimiser, ni::VecStr)
    return rebuild_struct(opt, (; sets = non_investable_sets(opt.sets, ni)))
end
"""
    reader_frames(opt::HierarchicalOptimiser, path::AbstractString, refit::Bool) -> ReturnsFrames
    group_frames(opt::HierarchicalOptimiser) -> ReturnsFrames
    group_frames(est::AbstractClusteringOptimisationEstimator) -> ReturnsFrames

Walk the readers of a hierarchical head, for the warning of a forgotten raw reader and the gap rule of the head.

The group of a hierarchical head is the head, the configuration that it holds in `opt`, and every reader in their slots: the prior `opt.pe`, the seriation `ser` of HRP and Schur or the clustering `cle` of HERC, and the readers inside the risk measures. [`field_frames`](@ref) walks every field. The walk stops at a fallback, because it is a head with its own group. A configuration that takes an online step with no head answers for its own slots. [`NestedClustered`](@ref) holds its prior in `pe` and has a method of its own.

# Arguments

  - `opt`: The configuration of a hierarchical head.
  - $(arg_dict[:frame_path])
  - $(arg_dict[:frame_refit])
  - `est`: The hierarchical head.

# Returns

  - `fr::ReturnsFrames`: The frames of the slots of `opt`, at `path` or from the configuration itself, or of the group of `est`.

# Related

  - [`field_frames`](@ref)
  - [`warn_raw_readers`](@ref)
  - [`group_source`](@ref)
"""
function reader_frames(opt::HierarchicalOptimiser, path::AbstractString, refit::Bool)
    return field_frames(opt, path, refit)
end
function group_frames(opt::HierarchicalOptimiser)
    return field_frames(opt, "", refits_regression(opt.pe))
end
function group_frames(est::AbstractClusteringOptimisationEstimator)
    return field_frames(est, "", refits_regression(est.opt.pe))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the one copy of the static defaults of the schedulable fields of [`HierarchicalOptimiser`](@ref).

The constructor reads it to try each value of a schedule, and [`time_dependent_field_defaults`](@ref) returns it, so the two agree on the fold-less value of each field. It names `pe`, `wb` and `wf`. The fields `fees` and `sets` default to `nothing`, so they have no entry.

# Returns

  - `defaults::NamedTuple`: The default value of each schedulable field whose default is not `nothing`.

# Related

  - [`HierarchicalOptimiser`](@ref)
  - [`time_dependent_field_defaults`](@ref)
  - [`assert_time_dependent_substitution`](@ref)
"""
function hierarchical_optimiser_td_defaults()::NamedTuple
    return (; pe = EmpiricalPrior(), wb = WeightBounds(), wf = IterativeWeightFinaliser())
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return `true` when a [`HierarchicalOptimiser`](@ref) reads the weights of the previous fold.

The optimiser reads them when its fees do, as a turnover fee does, when a slot of its weight finaliser does, or when one of its [`TimeDependent`](@ref) schedules does.

# Arguments

  - `opt`: The shared configuration of a hierarchical optimiser.

# Returns

  - `flag::Bool`: `true` when a fold loop must pass the previous weights through [`factory`](@ref).

# Related

  - [`needs_previous_weights`](@ref)
  - [`HierarchicalOptimiser`](@ref)
"""
function needs_previous_weights(opt::HierarchicalOptimiser)
    return needs_previous_weights(opt.fees) ||
           needs_previous_weights(opt.wf) ||
           any(f -> needs_previous_weights(getfield(opt, f)), time_dependent_fields(opt))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the value that each schedulable field of a [`HierarchicalOptimiser`](@ref) takes when no fold resolves it.

It returns [`hierarchical_optimiser_td_defaults`](@ref), which the constructor also reads.

# Returns

  - `defaults::NamedTuple`: The static default of `pe`, `wb` and `wf`.

# Related

  - [`HierarchicalOptimiser`](@ref)
  - [`hierarchical_optimiser_td_defaults`](@ref)
  - [`TimeDependent`](@ref)
  - [`TimeDependentContext`](@ref)
"""
function time_dependent_field_defaults(::HierarchicalOptimiser)::NamedTuple
    return hierarchical_optimiser_td_defaults()
end
"""
    is_time_dependent(opt::HierarchicalOptimiser)
    assert_time_dependent_fold_count(opt::HierarchicalOptimiser, n::Integer,
                                     all_binds::Bool = true)
    update_time_dependent_estimator(opt::HierarchicalOptimiser, ctx::TimeDependentContext,
                                    all_binds::Bool = true)

Walk the [`TimeDependent`](@ref) schedules of a [`HierarchicalOptimiser`](@ref): its fields, and the schedule inside its weight finaliser `wf`, such as the prior `pe` of a [`JuMPWeightFinaliser`](@ref).

# Algorithm

The method that Julia selects is the algorithm.

 1. `is_time_dependent`: answer `true` when a field holds a schedule that [`time_dependent_fields`](@ref) returns, or when `opt.wf` is time-dependent.
 2. `assert_time_dependent_fold_count`: check the fields with [`assert_time_dependent_fields_fold_count`](@ref), and the finaliser with [`assert_finaliser_fold_count`](@ref).
 3. `update_time_dependent_estimator`: return `opt` when it holds no schedule. Otherwise resolve the fields with [`update_time_dependent_fields`](@ref), then the finaliser of the result, and rebuild `opt` with it.

# Arguments

  - `opt`: The shared configuration of a hierarchical optimiser.
  - `n`: The number of folds.
  - `ctx`: The context of the fold.
  - `all_binds`: When `false`, a schedule with `bind === :nearest` stays in place for the nearest fold loop.

# Validation

  - Each vector schedule has `n` entries. A `DimensionMismatch` is thrown otherwise.

# Returns

  - `flag::Bool`, `nothing`, or `opt::HierarchicalOptimiser` with the schedules of the fold resolved.

# Related

  - [`HierarchicalOptimiser`](@ref)
  - [`update_time_dependent_estimator`](@ref)
"""
function is_time_dependent(opt::HierarchicalOptimiser)
    return !isempty(time_dependent_fields(opt)) || is_time_dependent(opt.wf)
end
function assert_time_dependent_fold_count(opt::HierarchicalOptimiser, n::Integer,
                                          all_binds::Bool = true)::Nothing
    assert_time_dependent_fields_fold_count(opt, n, all_binds)
    assert_finaliser_fold_count(opt.wf, n, all_binds)
    return nothing
end
function update_time_dependent_estimator(opt::HierarchicalOptimiser,
                                         ctx::TimeDependentContext, all_binds::Bool = true)
    if !is_time_dependent(opt)
        return opt
    end
    opt = update_time_dependent_fields(opt, ctx, all_binds)
    return rebuild_struct(opt,
                          (; wf = update_time_dependent_estimator(opt.wf, ctx, all_binds)))
end
"""
    unitary_expected_risks(r::AbstractOptimisationRiskMeasure, X::MatNum,
                           fees::Option{<:Fees} = nothing) -> Vector
    unitary_expected_risks(rs::VecOptRM, X::MatNum,
                           fees::Option{<:Fees} = nothing) -> Vector{<:Vector}

Compute the expected risk of each asset held alone, once per measure.

The result has one entry per asset, not per cluster. [`HierarchicalRiskParity`](@ref) and [`HierarchicalEqualRiskContribution`](@ref) weight the assets of a cluster in proportion to the inverse of these risks, which is the naive risk parity allocation inside the cluster.

# Mathematical definition

```math
\\begin{align}
\\rho(\\{i\\}) &= R(\\boldsymbol{e}_i)\\,, \\quad i = 1,\\, \\ldots,\\, N\\,.
\\end{align}
```

For [`Variance`](@ref), ``\\rho(\\{i\\}) = \\Sigma_{ii}``, so the vector is the diagonal of the covariance matrix. A measure that reads the returns evaluates ``R`` on the returns of asset ``i`` net of the fees that `fees` charges on ``\\boldsymbol{e}_i``.

Where:

  - ``\\rho(\\{i\\})``: Risk of asset ``i`` held alone.
  - $(math_dict[:R_w])
  - ``\\boldsymbol{e}_i``: Weight vector that is one at asset ``i`` and zero at every other asset.
  - ``\\Sigma_{ii}``: Variance of asset ``i``.
  - $(math_dict[:N])

# Algorithm

 1. Make the weight vector `wk`, all zero, of length `size(X, 2)`. Its entries take the element type of `X`.
 2. For each asset `i`, set `wk[i]` to one, evaluate `expected_risk(r, wk, X, fees)` as the `i`-th risk, and set `wk[i]` back to zero.
 3. Collect the risks into `rk`, whose element type is the type that `expected_risk` returns.

A vector of measures runs these steps for each measure. It then widens the vectors to one element type, the promoted type of all the risks. Over `Float32` returns a [`Variance`](@ref) gives `Float32` risks, and a measure with a `Float64` parameter gives `Float64` risks. The widening is exact.

# Arguments

  - `r`, `rs`: A risk measure, or a vector of them, already resolved by [`factory`](@ref).
  - `X`: Asset return matrix, observations by assets.
  - `fees`: Fees to charge against each unit portfolio, or `nothing`.

# Returns

  - `rk::Vector`: Expected risk of each asset held alone, of length `size(X, 2)`. Its element type is the type of the risk, not the element type of `X`.
  - `rks::Vector{<:Vector}`: For a vector of measures, one vector of risks per measure, in the order of `rs`. All of them have one element type.

# Related

  - [`unitary_expected_risks!`](@ref)
  - [`HierarchicalRiskParity`](@ref)
  - [`HierarchicalEqualRiskContribution`](@ref)
"""
function unitary_expected_risks(r::AbstractOptimisationRiskMeasure, X::MatNum,
                                fees::Option{<:Fees} = nothing)
    # The weights take the element type of the returns, and `map` takes the type of the
    # risks from the values `expected_risk` returns.
    wk = zeros(eltype(X), size(X, 2))
    return map(eachindex(wk)) do i
        wk[i] = one(eltype(wk))
        rki = expected_risk(r, wk, X, fees)
        wk[i] = zero(eltype(wk))
        return rki
    end
end
function unitary_expected_risks(rs::VecOptRM, X::MatNum, fees::Option{<:Fees} = nothing)
    rks = [unitary_expected_risks(r, X, fees) for r in rs]
    T = mapreduce(eltype, promote_type, rks)
    return convert(Vector{Vector{T}}, rks)
end
"""
    unitary_expected_risks!(wk::VecNum, rk::VecNum, r::AbstractOptimisationRiskMeasure,
                            X::MatNum, fees::Option{<:Fees} = nothing) -> Nothing

Write the expected risk of each asset held alone into `rk`.

This is the in-place form of [`unitary_expected_risks`](@ref), which states the mathematics. A caller that evaluates several risk measures uses it to reuse one pair of buffers.

# Algorithm

 1. Set every entry of `rk` to zero.
 2. For each asset `i`, set `wk[i]` to one, evaluate `expected_risk(r, wk, X, fees)` into `rk[i]`, and set `wk[i]` back to zero.

# Arguments

  - `wk`: Scratch weight vector, of length `size(X, 2)`. It must be all zero on entry, and it is all zero on exit, because each step sets one entry to one and then back to zero.
  - `rk`: Output risk vector, of length `size(X, 2)`. It is overwritten in full. Its element type must hold a risk.
  - `r`: Risk measure, already resolved by [`factory`](@ref).
  - `X`: Asset return matrix, observations by assets.
  - `fees`: Fees to charge against each unit portfolio, or `nothing`.

# Returns

  - `nothing`. The result is `rk`.

# Related

  - [`unitary_expected_risks`](@ref)
  - [`HierarchicalRiskParity`](@ref)
  - [`HierarchicalEqualRiskContribution`](@ref)
"""
function unitary_expected_risks!(wk::VecNum, rk::VecNum, r::AbstractOptimisationRiskMeasure,
                                 X::MatNum, fees::Option{<:Fees} = nothing)
    fill!(rk, zero(eltype(rk)))
    for i in eachindex(wk)
        wk[i] = one(eltype(wk))
        rk[i] = expected_risk(r, wk, X, fees)
        wk[i] = zero(eltype(wk))
    end
    return nothing
end
"""
    normalise_inverse_risks!(v::VecNum, rk::VecNum) -> VecNum

Divide the inverses `v` of the risks `rk` by their sum, in place.

The result is the naive risk parity weights of a group of assets.

# Mathematical definition

```math
\\begin{align}
Z &= \\left\\{ i : \\rho_i = 0 \\right\\}\\,,\\\\
w_i &= \\begin{cases}
\\dfrac{\\rho_i^{-1}}{\\sum_{j} \\rho_j^{-1}} & Z = \\varnothing\\,,\\\\
\\dfrac{1}{\\lvert Z \\rvert} & Z \\neq \\varnothing,\\, i \\in Z\\,,\\\\
0 & Z \\neq \\varnothing,\\, i \\notin Z\\,.
\\end{cases}
\\end{align}
```

Where:

  - ``\\rho_i``: Risk of asset ``i`` of the group held alone, the entry ``i`` of `rk`.
  - ``Z``: Assets of the group with a risk of exactly zero, and ``\\lvert Z \\rvert`` their number.
  - ``w_i``: Weight of asset ``i`` in the group.

The two cases of ``Z \\neq \\varnothing`` are the limit of the first case when the risks of ``Z`` go to zero together at an equal rate. The test of ``Z`` is exact and takes no tolerance. A risk that is zero only up to rounding, such as a variance of `1e-34`, is positive. It takes the first case, which gives almost all of the weight to the asset.

# Algorithm

 1. Sum `v`, giving `s`. When `s` is finite, divide `v` by it and return. A group whose positive and negative risks have inverses that cancel has a sum of zero, and its weights are not finite.
 2. Otherwise find the smallest magnitude `m` of `rk`.
 3. Write one into `v` at each risk of zero, and `m / rk[i]` at each other asset. When `m` is zero, the other assets get zero. When `m` is not zero, these are the inverses times a common factor, and the weights do not change. The inverse of a very small risk then does not overflow. A risk of `NaN` makes every weight `NaN`.
 4. Divide `v` by its sum.

# Arguments

  - `v`: The inverses of `rk`, `inv.(rk)`. The function overwrites it with the weights.
  - `rk`: Risk of each asset of the group held alone, in the order of `v`.

# Returns

  - `v::VecNum`: The weights of the group. They sum to one.

# Related

  - [`risk_split_factor`](@ref)
  - [`unitary_expected_risks`](@ref)
  - [`hrp_scalarised_risk`](@ref)
  - [`herc_intra_cluster_weights`](@ref)
  - [`naive_portfolio_risk`](@ref)
  - [`InverseVolatility`](@ref)
"""
function normalise_inverse_risks!(v::VecNum, rk::VecNum)
    s = sum(v)
    if isfinite(s)
        return v ./= s
    end
    m = minimum(abs, rk)
    v .= ifelse.(iszero.(rk), one(m), m ./ rk)
    return v ./= sum(v)
end
"""
    inverse_risk_levels(rk::VecNum) -> WeightLevels

Gives the coefficient and the level of each inverse-risk weight of a group of assets.

# Mathematical definition

```math
\\begin{align}
\\left(c_{i},\\, k_{i}\\right) &= \\begin{cases}
\\left(w_{i},\\, 0\\right) & Z = \\varnothing\\,,\\\\
\\left(\\dfrac{1}{\\lvert Z \\rvert},\\, 0\\right) & Z \\neq \\varnothing,\\, i \\in Z\\,,\\\\
\\left(\\dfrac{1}{\\lvert Z \\rvert \\rho_{i}},\\, 1\\right) & Z \\neq \\varnothing,\\, i \\notin Z\\,.
\\end{cases}
\\end{align}
```

Where:

  - ``c_{i}``, ``k_{i}``: The coefficient and the level of asset ``i``. A risk ``e`` in place of each risk of zero gives the weight ``c_{i} e^{k_{i}}`` to leading order.
  - ``\\rho_{i}``: Risk of asset ``i`` of the group held alone.
  - ``Z``: Assets of the group with a risk of exactly zero, and ``\\lvert Z \\rvert`` their number.
  - ``w_{i}``: Weight of asset ``i`` from [`normalise_inverse_risks!`](@ref).

The inverse of a risk under about `6e-309` in `Float64`, or `3e-39` in `Float32`, overflows. Beside a risk of zero, the finaliser then reports a failure. A wider type of the returns gives the weights.

# Arguments

  - `rk`: Risk of each asset of the group held alone.

# Returns

  - `wl::WeightLevels`: The levels, in the order of `rk`.

# Related

  - [`WeightLevels`](@ref)
  - [`normalise_inverse_risks!`](@ref)
  - [`InverseVolatility`](@ref)
  - [`herc_share_levels`](@ref)
"""
function inverse_risk_levels(rk::VecNum)
    z = iszero.(rk)
    n = count(z)
    if iszero(n)
        return WeightLevels(normalise_inverse_risks!(inv.(rk), rk), zeros(Int, length(rk)))
    end
    return WeightLevels(ifelse.(z, one(eltype(rk)), inv.(rk)) ./ n, Int.(.!z))
end
"""
    risk_split_factor(lrisk::Number, rrisk::Number) -> Number

Return the fraction of the weight of a part that goes to its left half, from the risks of its two halves.

# Mathematical definition

```math
\\begin{align}
\\alpha &= \\begin{cases}
\\dfrac{1}{2} & \\tilde{\\rho}(C_1) = \\tilde{\\rho}(C_2) = 0\\,,\\\\
1 - \\dfrac{\\tilde{\\rho}(C_1)}{\\tilde{\\rho}(C_1) + \\tilde{\\rho}(C_2)} & \\text{otherwise}\\,.
\\end{cases}
\\end{align}
```

Where:

  - $(math_dict[:alpha_split_hier])
  - $(math_dict[:C_halves_hier])
  - ``\\tilde{\\rho}(C)``: Risk of the part ``C``.

The first case is the limit of the second when the two risks go to zero together at an equal rate. The test is exact and takes no tolerance. When one risk alone is zero, the half of zero risk takes all of the weight. Two risks of opposite signs that cancel are not the first case, and their factor is not finite. A risk of `NaN` gives `NaN`.

# Arguments

  - `lrisk`: Risk of the left half.
  - `rrisk`: Risk of the right half.

# Returns

  - `alpha::Number`: The split factor, in the type of the ratio of the two risks. [`split_factor_weight_constraints`](@ref) splits the weight of the part at it, under the weight bounds.

# Related

  - [`normalise_inverse_risks!`](@ref)
  - [`split_factor_weight_constraints`](@ref)
  - [`HierarchicalRiskParity`](@ref)
  - [`SchurComplementHierarchicalRiskParity`](@ref)
  - [`HierarchicalEqualRiskContribution`](@ref)
"""
function risk_split_factor(lrisk::Number, rrisk::Number)
    if iszero(lrisk) && iszero(rrisk)
        return one(lrisk + rrisk) / 2
    end
    return one(lrisk) - lrisk / (lrisk + rrisk)
end

export HierarchicalResult, HierarchicalRiskParityResult,
       HierarchicalEqualRiskContributionResult, HierarchicalOptimiser
