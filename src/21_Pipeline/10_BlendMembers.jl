function assert_blend_member(p::Pipeline)::Nothing
    @argcheck(pipe_writes(p) in PIPELINE_TERMINAL_SLOTS,
              ArgumentError("a Pipeline member of a Blend must end with an optimisation step or an allocation step, so that the Blend can read its weights, but its last step writes the :$(pipe_writes(p)) slot"))
    return nothing
end
function assert_blend_member(res::PipelineResult)::Nothing
    opt = getfield(res, :ctx).opt
    @argcheck(isa(opt, AbstractOptimisationResult),
              ArgumentError("a PipelineResult member of a Blend must hold the Result of an optimisation step, so that the Blend can read its weights, but its :opt slot holds a $(typeof(opt))"))
    return assert_blend_member(opt)
end
function assert_external_optimiser(::Union{Pipeline, PipelineResult})::Nothing
    return nothing
end
function assert_internal_optimiser(::Union{Pipeline, PipelineResult})::Nothing
    return nothing
end
function blend_member_view(member::PipelineResult, ::Any, ::MatNum)
    return member
end
function assert_prediction_blend_bounds(::ScoreWeightBounds)::Nothing
    return throw(ArgumentError("a `ScoreWeightBounds` scores the assets on the returns of the fit, and a Blend of predictions holds the fold Results of its members, which record no training rows. Bound the weights of the Blend with `WeightBounds` or a `WeightBoundsEstimator`, or blend the members by `cross_val_predict` of a Blend whose members are the held fold Results."))
end
"""
    blend_member_result(p::Pipeline, rd::ReturnsResult; kwargs...)
    blend_member_result(res::PipelineResult, rd::ReturnsResult; kwargs...)

Give the Result of a [`Pipeline`](@ref) member of a [`Blend`](@ref) on the returns `rd`, or return a [`PipelineResult`](@ref) member.

A `Pipeline` that starts from returns fits on `rd`. A `Pipeline` that starts from prices has no prices in a call on returns alone, so the method refuses it. A `Blend` that is the optimisation step of a `Pipeline` fits such a member on the prices of the Pipeline Context first, see [`fit_blend_pipelines`](@ref). The method ignores `kwargs`.

# Arguments

  - `p`: The member pipeline.
  - `res`: The member pipeline Result.
  - $(arg_dict[:rd])
  - `kwargs`: Ignored.

# Validation

  - The first step of `p` does not read prices. The method throws an `ArgumentError` that names the remedy otherwise.

# Returns

  - `res::PipelineResult`: The Result of the member.

# Related

  - [`Blend`](@ref)
  - [`fit_blend_pipelines`](@ref)
"""
function blend_member_result(p::Pipeline, rd::ReturnsResult; kwargs...)
    @argcheck(!(:prices in pipe_reads(p)),
              ArgumentError("a Pipeline member of the Blend starts from prices, and a call on returns alone has no prices to give it. Make the Blend the optimisation step of a Pipeline that starts from prices, `fit(Pipeline(; steps = [PricesToReturns(), blend]), prices)`, and the member reads the prices of that Pipeline."))
    return StatsAPI.fit(p, rd)
end
function blend_member_result(res::PipelineResult, ::ReturnsResult; kwargs...)
    return res
end
function blend_member_output(mws::AbstractWeightsSource, res::PipelineResult)
    src = weights_source_result(mws, res)
    return src.retcode, src.w, getfield(res, :ctx).returns.nx
end
function blend_member_levels(mws::AbstractWeightsSource, res::PipelineResult)
    return blend_member_levels(mws, weights_source_result(mws, res))
end
"""
    fit_blend_pipelines(bl::Blend, ctx::PipelineContext)
    fit_blend_pipelines(p::Pipeline, ctx::PipelineContext)
    fit_blend_pipelines(member, ctx::PipelineContext)

Fit each [`Pipeline`](@ref) member of a [`Blend`](@ref) on the Data Slot of `ctx` that its first step reads.

A `Blend` that is the optimisation step of a `Pipeline` reads the Pipeline Context. A member that starts from prices reads `ctx.prices`, and every other member reads `ctx.returns`, by the rule of a nested pipeline. The method replaces each such member with its [`PipelineResult`](@ref), so [`optimise`](@ref) of the `Blend` on `ctx.returns` reads its weights. A `Blend` member recurses, and every other member stays unchanged.

# Algorithm

 1. Resolve every [`TimeDependent`](@ref) field of `bl` to its static default, with [`reset_time_dependent_estimator`](@ref), as `optimise` does.
 2. For each member with a positive Combination Weight, fit it with this function.
 3. Rebuild `bl` with the fitted members.

# Arguments

  - `bl`, `p`, `member`: The blend, a member pipeline, or any other member.
  - `ctx`: The Pipeline Context of the step.

# Returns

  - The blend or the member, with its pipelines fitted.

# Related

  - [`Blend`](@ref)
  - [`run_step`](@ref)
  - [`blend_member_result`](@ref)
"""
function fit_blend_pipelines(bl::Blend, ctx::PipelineContext)
    bl = reset_time_dependent_estimator(bl)
    members = [is_blend_member_active(bl.scale, k) ? fit_blend_pipelines(m, ctx) : m
               for (k, m) in pairs(bl.members)]
    return rebuild_struct(bl, (; members = members))
end
function fit_blend_pipelines(p::Pipeline, ctx::PipelineContext)
    return run_step(p, ctx)[1]
end
function fit_blend_pipelines(member, ::PipelineContext)
    return member
end
function run_step(bl::Blend, ctx::PipelineContext, ::Option{PipelineStep} = nothing)
    require_slot(ctx, :returns, bl)
    res = optimise(fit_blend_pipelines(bl, ctx), ctx.returns)
    return res, set_slot(ctx, :opt, res)
end
"""
    pipe_reads(bl::Blend)

Return the slots of the Pipeline Context that a [`Blend`](@ref) step reads.

The step reads `:returns`, and also `:prices` when a member, at any depth, is a [`Pipeline`](@ref) that starts from prices.

# Related

  - [`pipe_reads`](@ref)
  - [`fit_blend_pipelines`](@ref)
"""
function pipe_reads(bl::Blend)
    reads_prices = any(m -> isa(m, Union{Pipeline, Blend}) && :prices in pipe_reads(m),
                       blend_members(bl.members))
    return reads_prices ? (:returns, :prices) : (:returns,)
end
