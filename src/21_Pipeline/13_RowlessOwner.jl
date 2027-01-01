"""
    map_recursions(f, opt::OnlinePortfolioSelection)
    map_recursions(f, opt::PreviousWeights)
    map_recursions(f, bl::Blend)
    map_recursions(f, opt)

Apply `f` to each [`OnlinePortfolioSelection`](@ref) head that takes its online step inside the row owner of a [`Pipeline`](@ref).

[`fit_owner_from_state`](@ref) needs the walk, because a view of a recursion is not the recursion over the assets of the view. It drops the states with [`shed_recursion`](@ref), and runs each recursion again with [`refold_recursion`](@ref).

An optimiser that is not a recursion keeps its state, because the view of that state at the assets is exact. It thus keeps the window that an [`Online`](@ref) in its prior declared.

# Algorithm

The method that Julia selects is the algorithm.

 1. An [`OnlinePortfolioSelection`](@ref): walk its fallback, and call `f` on the head with that fallback. A head that took no step keeps its place. Such a head is the fallback of another head that keeps the rows for it, see [`step_fallback`](@ref).
 2. A [`PreviousWeights`](@ref): walk its fallback, the only part that takes a step.
 3. A [`Blend`](@ref) whose members take the step: walk each member. Under `Online(blend)` no member folds, so the `Blend` stays as it is. Its fallback reads the rebuilt returns data, and has no state.
 4. Any other value: return it unchanged.

# Arguments

  - `f`: The function to apply. It takes the head and returns the new one.
  - `opt`, `bl`: The stepped row owner, or one of its parts.

# Returns

  - `opt′`: The row owner with the new heads.

# Related

  - [`fit_owner_from_state`](@ref)
  - [`shed_recursion`](@ref)
  - [`refold_recursion`](@ref)
"""
function map_recursions(f::F, opt::OnlinePortfolioSelection) where {F}
    return if isnothing(opt.cache)
        opt
    else
        f(rebuild_struct(opt, (; fb = map_recursions(f, opt.fb))))
    end
end
function map_recursions(f::F, opt::PreviousWeights) where {F}
    return rebuild_struct(opt, (; fb = map_recursions(f, opt.fb)))
end
function map_recursions(f::F, bl::Blend) where {F}
    return if isa(bl.cache, ReturnsBufferState)
        rebuild_struct(bl,
                       (;
                        members = map_blend_members(m -> map_recursions(f, m), bl.members)))
    else
        bl
    end
end
function map_recursions(::Any, opt)
    return opt
end
"""
    shed_recursion(opt::OnlinePortfolioSelection)

Drop the state of the recursion of a stepped head that [`refold_recursion`](@ref) runs again over other assets.

The state of a rule can have no view at a part of its assets, see [`rule_state_view`](@ref). The new recursion reads no such state, so its view is work with no reader. The method keeps the rows `fbr` that the head holds for a fallback with a schedule. The view of these rows is exact.

# Algorithm

 1. Put `nothing` in place of the state of the rule `st` and of the rows `X` that the rules read.

# Arguments

  - `opt`: The stepped head.

# Returns

  - `opt′`: The head. Only [`refold_recursion`](@ref) can read it.

# Related

  - [`map_recursions`](@ref)
  - [`view_owner`](@ref)
"""
function shed_recursion(opt::OnlinePortfolioSelection)
    return rebuild_struct(opt,
                          (;
                           cache = rebuild_struct(opt.cache, (; st = nothing, X = nothing))))
end
"""
    refold_recursion(opt::OnlinePortfolioSelection, rd::ReturnsResult,
                     gsrc::Option{<:ExcessSource})

Run the recursion of a stepped head again over the returns data `rd`.

[`fit_owner_from_state`](@ref) calls it when `rd` holds other assets than the recursion, or when a step of the [`Pipeline`](@ref) changed the row owner.

# Algorithm

 1. Reset the schedules of the head to their value with no fold, with [`reset_time_dependent_estimator`](@ref).
 2. Drop the rows of `rd` with a gap of a vector benchmark under `gsrc`, with [`shared_series_view`](@ref).
 3. Fold each row left from the Start Allocation with [`fold_online_selection`](@ref), as [`optimise_once`](@ref) does.
 4. Keep the rows that the old state holds for a fallback with a schedule.

# Arguments

  - `opt`: The stepped head, viewed at the assets of `rd`.
  - `rd`: The returns data of every observation folded.
  - `gsrc`: The source of the gap drop of the row owner, see [`pipeline_gap_sources`](@ref).

# Returns

  - `opt′`: The head with the state of the recursion over `rd`.

# Related

  - [`map_recursions`](@ref)
  - [`fit_owner_from_state`](@ref)
  - [`fold_online_selection`](@ref)
"""
function refold_recursion(opt::OnlinePortfolioSelection, rd::ReturnsResult,
                          gsrc::Option{<:ExcessSource})
    opt = reset_time_dependent_estimator(opt)
    state = fold_online_selection(opt, nothing, shared_series_view(rd, gsrc, false))
    return rebuild_struct(opt, (; cache = rebuild_struct(state, (; fbr = opt.cache.fbr))))
end
"""
    fold_context_cap(opt::Union{JuMPOptimiser, AbstractBaseClusteringOptimisationEstimator, InverseVolatility, NestedClustered, AbstractBaseStackingOptimisationEstimator, AbstractBaseSubsetResamplingOptimisationEstimator, EqualWeighted, RandomWeighted, BestConstantRebalancedPortfolio, Blend})
    fold_context_cap(opt::Union{AbstractJuMPOptimisationEstimator, HierarchicalRiskParity, HierarchicalEqualRiskContribution, SchurComplementHierarchicalRiskParity})
    fold_context_cap(opt::PreviousWeights)
    fold_context_cap(cache::Union{ReturnsBufferState, PipelineBufferState})
    fold_context_cap(x)

Return the number of rows that a stepped optimiser keeps, or `nothing` when it keeps every row.

The Fold Context of an optimiser has the cap of the buffer of its prior, which an [`Online`](@ref) declares. A [`PreviousWeights`](@ref) keeps no context and folds the rows into its fallback. The [`Pipeline`](@ref) keeps the rows for it under the cap of that fallback, see [`fold_pipeline_owner`](@ref).

# Algorithm

The method that Julia selects is the algorithm.

 1. An optimiser with a Fold Context: read the cap of its state.
 2. A head that holds a bundle: ask the bundle.
 3. A `PreviousWeights`: ask the fallback.
 4. A state of rows: return its `max_history`.
 5. Any other value: return `nothing`. An [`OnlinePortfolioSelection`](@ref) head is one, because its recursion starts at the first row. An optimiser with no step and a precomputed result are others.

# Arguments

  - `opt`, `cache`, `x`: The stepped optimiser, its state, or another value.

# Returns

  - `cap::Option{<:Integer}`: The cap.

# Related

  - [`fold_pipeline_owner`](@ref)
  - [`fold_context`](@ref)
  - [`step_online_cap`](@ref)
"""
function fold_context_cap(opt::Union{JuMPOptimiser,
                                     AbstractBaseClusteringOptimisationEstimator,
                                     InverseVolatility, NestedClustered,
                                     AbstractBaseStackingOptimisationEstimator,
                                     AbstractBaseSubsetResamplingOptimisationEstimator,
                                     EqualWeighted, RandomWeighted,
                                     BestConstantRebalancedPortfolio, Blend})
    return fold_context_cap(opt.cache)
end
function fold_context_cap(opt::Union{AbstractJuMPOptimisationEstimator,
                                     HierarchicalRiskParity,
                                     HierarchicalEqualRiskContribution,
                                     SchurComplementHierarchicalRiskParity})
    return fold_context_cap(opt.opt)
end
function fold_context_cap(opt::PreviousWeights)
    return fold_context_cap(opt.fb)
end
function fold_context_cap(cache::Union{ReturnsBufferState, PipelineBufferState})
    return cache.max_history
end
function fold_context_cap(::Any)
    return nothing
end
