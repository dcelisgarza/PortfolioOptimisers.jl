function assert_blend_member(p::PredictionResult)::Nothing
    return assert_blend_member(p.res)
end
function assert_blend_member(p::MultiPeriodPredictionResult)::Nothing
    return assert_blend_member(first(p.pred))
end
function assert_blend_member(p::PopulationPredictionResult)::Nothing
    @argcheck(!isempty(p.pred),
              IsEmptyError("a PopulationPredictionResult member of a Blend holds no path, so it has no fold to blend"))
    return assert_blend_member(first(p.pred))
end
function assert_external_optimiser(::AbstractPredictionResult)::Nothing
    return nothing
end
function assert_internal_optimiser(::AbstractPredictionResult)::Nothing
    return nothing
end
function blend_member_view(p::AbstractPredictionResult, ::Any, ::MatNum)
    return p
end
"""
    is_prediction_member(x)

Return whether `x` is a prediction member of a [`Blend`](@ref).

A prediction member is an [`AbstractPredictionResult`](@ref), or a `Blend` whose members are prediction members. Every other member gives `false`, and so does a `Blend` whose `members` is a [`TimeDependent`](@ref) schedule.

# Related

  - [`Blend`](@ref)
  - [`assert_blend_member_kinds`](@ref)
"""
function is_prediction_member(::Any)
    return false
end
function is_prediction_member(::AbstractPredictionResult)
    return true
end
function is_prediction_member(bl::Blend)
    return isa(bl.members, AbstractVector) && is_prediction_member(first(bl.members))
end
"""
    prediction_shape(p::AbstractPredictionResult)
    prediction_shape(bl::Blend)

Give a prediction that has the shape and the folds of a prediction member of a [`Blend`](@ref).

A prediction gives itself. A `Blend` of predictions gives the shape of its first member. Its constructor checks that each member has the shape and the folds of the first. The checks of [`assert_same_folds`](@ref) read the shape, and [`predict`](@ref) of a `Blend` reads it in place of a member that it does not blend.

# Related

  - [`assert_same_folds`](@ref)
  - [`Blend`](@ref)
"""
function prediction_shape(p::AbstractPredictionResult)
    return p
end
function prediction_shape(bl::Blend)
    return prediction_shape(first(bl.members))
end
"""
    assert_same_folds(a::PredictionResult, b::PredictionResult, k::Integer, at::AbstractString)
    assert_same_folds(a::MultiPeriodPredictionResult, b::MultiPeriodPredictionResult, k::Integer, at::AbstractString)
    assert_same_folds(a::PopulationPredictionResult, b::PopulationPredictionResult, k::Integer, at::AbstractString)
    assert_same_folds(a, b, k::Integer, at::AbstractString)

Check that prediction member `k` of a [`Blend`](@ref) has the shape and the folds of member 1.

A blended fold is the mean of one fold of each member, so the members must cover the same observations in the same folds.

# Arguments

  - `a`: The shape of member 1, from [`prediction_shape`](@ref).
  - `b`: The shape of member `k`.
  - `k`: The position of the member, for the messages.
  - `at`: The path and the fold of the check, for the messages.

# Validation

  - `a` and `b` are predictions of one type. The fallback method throws an `ArgumentError` that names both types.
  - Two multi-period predictions hold as many folds, and two populations as many paths. The method throws a `DimensionMismatch` otherwise.
  - Two folds record the same rows `idx` and the same timestamps `ts`. The method throws an `ArgumentError` that names the member and the fold otherwise.

# Returns

  - `nothing`.

# Related

  - [`prediction_shape`](@ref)
  - [`assert_blend_member_kinds`](@ref)
"""
function assert_same_folds(a, b, k::Integer, at::AbstractString)::Nothing
    return throw(ArgumentError("member $k of the Blend is a $(Base.typename(typeof(b)).wrapper) and member 1 is a $(Base.typename(typeof(a)).wrapper)$at. The prediction members of a Blend have one shape: a fold, the folds of one path, or the paths of a population."))
end
function assert_same_folds(a::PredictionResult, b::PredictionResult, k::Integer,
                           at::AbstractString)::Nothing
    @argcheck(a.idx == b.idx && a.rd.ts == b.rd.ts,
              ArgumentError("member $k of the Blend covers other observations than member 1$at: the rows `idx` or the timestamps `ts` of its fold differ. Blend the predictions of one split, such as the predictions that one search keeps, or the predictions of pipelines that each start with the same `ObservationWindow`."))
    return nothing
end
function assert_same_folds(a::MultiPeriodPredictionResult, b::MultiPeriodPredictionResult,
                           k::Integer, at::AbstractString)::Nothing
    @argcheck(length(a.pred) == length(b.pred),
              DimensionMismatch("member $k of the Blend holds $(length(b.pred)) folds and member 1 holds $(length(a.pred))$at"))
    for f in eachindex(a.pred, b.pred)
        assert_same_folds(a.pred[f], b.pred[f], k, "$at, in fold $f")
    end
    return nothing
end
function assert_same_folds(a::PopulationPredictionResult, b::PopulationPredictionResult,
                           k::Integer, at::AbstractString)::Nothing
    @argcheck(length(a.pred) == length(b.pred),
              DimensionMismatch("member $k of the Blend holds $(length(b.pred)) paths and member 1 holds $(length(a.pred))$at"))
    for j in eachindex(a.pred, b.pred)
        assert_same_folds(a.pred[j], b.pred[j], k, "$at, in path $j")
    end
    return nothing
end
"""
    assert_blend_member_kinds(members::AbstractVector)

Check that the members of a [`Blend`](@ref) are of one kind, and that prediction members share their folds.

[`erase_blend_members`](@ref) calls it. The members are all prediction members, or all members of the other kinds. A `Blend` of predictions blends them fold by fold through [`predict`](@ref). A `Blend` of the other kinds fits them through [`optimise`](@ref). Prediction members have one shape and one set of folds.

# Arguments

  - `members`: The members of the `Blend`.

# Validation

  - Each member is a prediction member, by [`is_prediction_member`](@ref), or none is. The function throws an `ArgumentError` that names the first member of the other kind otherwise.
  - Each prediction member passes [`assert_same_folds`](@ref) against member 1.

# Returns

  - `nothing`.

# Related

  - [`is_prediction_member`](@ref)
  - [`assert_same_folds`](@ref)
  - [`Blend`](@ref)
"""
function assert_blend_member_kinds(members::AbstractVector)::Nothing
    m1 = is_prediction_member(first(members))
    for k in eachindex(members)
        @argcheck(is_prediction_member(members[k]) == m1,
                  ArgumentError("member $k of the Blend is $(m1 ? "not " : "")a prediction and member 1 is$(m1 ? "" : " not"). A Blend of predictions blends them fold by fold with `predict`, and a Blend of other members fits them with `optimise`, so the members are all of one kind."))
    end
    if m1
        p1 = prediction_shape(first(members))
        for j in Iterators.drop(eachindex(members), 1)
            assert_same_folds(p1, prediction_shape(members[j]), j, "")
        end
    end
    return nothing
end
function blend_member_result(p::PredictionResult, ::ReturnsResult; kwargs...)
    return p
end
function blend_member_result(p::Union{MultiPeriodPredictionResult,
                                      PopulationPredictionResult}, ::ReturnsResult;
                             kwargs...)
    return throw(ArgumentError("a member of the Blend is a $(Base.typename(typeof(p)).wrapper), which holds one portfolio for each fold, and `optimise` reads one weight vector for each member. Blend the folds with `predict(blend, rd)`."))
end
function blend_member_output(mws::AbstractWeightsSource, p::PredictionResult)
    (rc, w, _) = blend_member_output(mws, p.res)
    # The fold viewed its returns at the Investable Mask of the Result, so `p.rd.nx` names
    # the weights of that view.
    return rc, investable_weights_view(result_investable_mask(p.res), w), p.rd.nx
end
function blend_member_levels(mws::AbstractWeightsSource, p::PredictionResult)
    return investable_weights_view(result_investable_mask(p.res),
                                   blend_member_levels(mws, p.res))
end
"""
    prediction_fold_rows(ts, rts, idx)

Find the rows of the returns data of [`predict`](@ref) of a [`Blend`](@ref) that a fold of its prediction members covers.

The timestamps of the fold name its rows when the fold and the returns data both carry timestamps. A prediction of a [`Pipeline`](@ref) that starts from prices records no rows, so its timestamps name them. Otherwise the rows `idx` that the fold records are the rows, positions in the returns data that the cross-validation split.

# Arguments

  - `ts`: The timestamps of the fold, or `nothing`.
  - `rts`: The timestamps of the returns data, or `nothing`.
  - `idx`: The rows that the fold records, or `nothing`.

# Validation

  - Each timestamp of the fold is a timestamp of the returns data. The method throws an `ArgumentError` that names the first one that is not otherwise.
  - The fold carries timestamps that the returns data can match, or rows. The method throws an `ArgumentError` otherwise.

# Returns

  - `rows::VecInt`: The rows of the returns data.

# Related

  - [`predict`](@ref)
  - [`Blend`](@ref)
"""
function prediction_fold_rows(ts::AbstractVector, rts::AbstractVector, ::Any)
    rows = indexin(ts, rts)
    missed = findfirst(isnothing, rows)
    @argcheck(isnothing(missed),
              ArgumentError("a fold of the prediction members covers the timestamp $(ts[something(missed)]), which the returns data of `predict` does not hold. Give the returns data that the members were predicted on."))
    return Vector{Int}(rows)
end
function prediction_fold_rows(::Nothing, ::Any, idx::VecInt)
    return idx
end
function prediction_fold_rows(::AbstractVector, ::Nothing, idx::VecInt)
    return idx
end
function prediction_fold_rows(::Nothing, ::Any, ::Nothing)
    return throw(ArgumentError("a fold of the prediction members records no rows and no timestamps, so `predict` cannot find the returns of the fold. Predict the members with `cross_val_predict`, which records the rows of each fold."))
end
function prediction_fold_rows(::AbstractVector, ::Nothing, ::Nothing)
    return throw(ArgumentError("a fold of the prediction members records timestamps and no rows, and the returns data of `predict` holds no timestamps, so `predict` cannot find the returns of the fold. Give returns data with timestamps."))
end
"""
    assert_prediction_blend_bounds(wb)

Refuse a weight bound of a [`Blend`](@ref) of predictions that reads the returns of a fit.

[`predict`](@ref) of a `Blend` blends the held fold Results of its members, and a fold records no training rows. A bound that scores the assets on the returns of the fit has no returns that it can read without a look ahead. The pipeline file holds the method that refuses [`ScoreWeightBounds`](@ref). Every other bound passes.

# Validation

  - The method for `ScoreWeightBounds` throws an `ArgumentError`.

# Returns

  - `nothing`.

# Related

  - [`predict`](@ref)
  - [`Blend`](@ref)
"""
function assert_prediction_blend_bounds(::Any)::Nothing
    return nothing
end
"""
    member_prediction(p::AbstractPredictionResult, rd::ReturnsResult; kwargs...)
    member_prediction(bl::Blend, rd::ReturnsResult; kwargs...)

Give the prediction of a prediction member of a [`Blend`](@ref).

A prediction gives itself. A `Blend` of predictions gives its own blended prediction through [`predict`](@ref), with the same keywords, so a nested `Blend` blends by recursion.

# Related

  - [`predict`](@ref)
  - [`Blend`](@ref)
"""
function member_prediction(p::AbstractPredictionResult, ::ReturnsResult; kwargs...)
    return p
end
function member_prediction(bl::Blend, rd::ReturnsResult; kwargs...)
    return StatsAPI.predict(bl, rd; kwargs...)
end
"""
    blend_fold(bl::Blend, preds::AbstractVector, rd::ReturnsResult, fe::FoldEvaluation,
               w_prev::Option{<:VecNum})

Blend one fold of the prediction members of a [`Blend`](@ref) into one portfolio, and predict it over the rows of the fold.

# Algorithm

 1. Find the rows of the fold in `rd` with [`prediction_fold_rows`](@ref), from the fold of member 1.
 2. Rebuild `bl` with the folds `preds` as its members. A fold holds its Result, so the `Blend` reads its weights and does not fit it. The weights carry the names of the assets of the fold.
 3. When `w_prev` is not `nothing`, give it to the `Blend` through [`factory`](@ref), as the fold loop of a cross-validation does.
 4. Optimise the `Blend` on the rows of the fold, giving one [`BlendResult`](@ref).
 5. Predict the `BlendResult` over the rows of the fold with the settings of `fe`, so the blended weights drift and pay fees as one portfolio.

# Arguments

  - `bl`: The blend, which holds no schedule.
  - `preds`: Fold `f` of each member, a [`PredictionResult`](@ref), in the order of the members. The fold loop of [`blend_prediction`](@ref) fills the same vector again for each fold, and the vector becomes the member vector of the `Blend`.
  - $(arg_dict[:rd])
  - `fe`: The evaluation settings of the prediction.
  - `w_prev`: The weights of the previous blended fold, or `nothing`.

# Returns

  - `pred::PredictionResult`: The blended fold.

# Related

  - [`predict`](@ref)
  - [`blend_prediction`](@ref)
"""
function blend_fold(bl::Blend, preds::AbstractVector, rd::ReturnsResult, fe::FoldEvaluation,
                    w_prev::Option{<:VecNum})
    p1 = first(preds)::PredictionResult
    rows = prediction_fold_rows(p1.rd.ts, rd.ts, p1.idx)
    blf = rebuild_struct(bl, (; members = preds))
    if !isnothing(w_prev)
        blf = factory(blf, one_previous_portfolio(blf, w_prev))
    end
    res = optimise(blf, port_opt_view(rd, rows, :))
    return StatsAPI.predict(res, rd, rows; wd = fe.wd,
                            hwd = held_weights_drift(fe.wd, fe.pws), fa = fe.fa,
                            store_weight_path = fe.store_weight_path, strict = fe.strict,
                            w_prev = w_prev)
end
"""
    blend_prediction(bl::Blend, p1::PredictionResult, preds::AbstractVector,
                     rd::ReturnsResult, fe::FoldEvaluation)
    blend_prediction(bl::Blend, p1::MultiPeriodPredictionResult, preds::AbstractVector,
                     rd::ReturnsResult, fe::FoldEvaluation)
    blend_prediction(bl::Blend, p1::PopulationPredictionResult, preds::AbstractVector,
                     rd::ReturnsResult, fe::FoldEvaluation)

Blend the predictions of the members of a [`Blend`](@ref) into one prediction of their shape.

`p1` is the prediction of member 1, and the method of its type gives the shape. A fold gives one blended fold. The folds of one path give one blended fold for each fold, in order. When the `Blend` needs previous weights, fold ``f + 1`` reads them from the last blended fold that can pass them on. The fold loop of a walk-forward does the same. A population gives one blended path for each path, and each path is a timeline of its own.

# Arguments

  - `bl`: The blend, which holds no schedule.
  - `p1`: The prediction of member 1.
  - `preds`: The prediction of each member, in the order of the members.
  - $(arg_dict[:rd])
  - `fe`: The evaluation settings of the prediction.

# Returns

  - A [`PredictionResult`](@ref), a [`MultiPeriodPredictionResult`](@ref) that carries the `id` of member 1, or a [`PopulationPredictionResult`](@ref).

# Related

  - [`blend_fold`](@ref)
  - [`predict`](@ref)
"""
function blend_prediction(bl::Blend, ::PredictionResult, preds::AbstractVector,
                          rd::ReturnsResult, fe::FoldEvaluation)
    return blend_fold(bl, preds, rd, fe, nothing)
end
function blend_prediction(bl::Blend, p1::MultiPeriodPredictionResult, preds::AbstractVector,
                          rd::ReturnsResult, fe::FoldEvaluation)
    prev_w_flag = needs_previous_weights(bl)
    folds = Vector{PredictionResult}(undef, length(p1.pred))
    fold_members = Vector{Union{AbstractEstimator, AbstractResult}}(undef, length(preds))
    prev = nothing
    for f in eachindex(folds)
        w_prev = prev_w_flag ? previous_weights(fe.pws, prev) : nothing
        map!(p -> p.pred[f], fold_members, preds)
        folds[f] = blend_fold(bl, fold_members, rd, fe, w_prev)
        prev = advance_previous_fold(fe.pws, prev, folds[f])
    end
    return MultiPeriodPredictionResult(; pred = folds, id = p1.id)
end
function blend_prediction(bl::Blend, p1::PopulationPredictionResult, preds::AbstractVector,
                          rd::ReturnsResult, fe::FoldEvaluation)
    paths = [blend_prediction(bl, p1.pred[j], [p.pred[j] for p in preds], rd, fe)
             for j in eachindex(p1.pred)]
    return PopulationPredictionResult(; pred = paths)
end
"""
    predict(bl::Blend, rd::ReturnsResult; wd = nothing, pws = DriftDependentWeights(),
            fa = nothing,
            store_weight_path::Bool = false, strict::Bool = false)

Blend the cross-validation predictions that are the members of a [`Blend`](@ref), fold by fold, into one prediction of their shape.

A member of the `Blend` is a [`PredictionResult`](@ref), a [`MultiPeriodPredictionResult`](@ref) or a [`PopulationPredictionResult`](@ref), or a `Blend` of such members. A prediction comes from [`cross_val_predict`](@ref) or from the `rank_predictions` of a search, and the `Blend` blends the backtests of different strategies.

Each blended fold is one portfolio, also in each path of a population. It is the [`BlendResult`](@ref) of the held fold Results of the members, with the `scale`, `wr`, `wb`, `wf` and `fees` of the `Blend`. Its returns come from `rd`, so the blended weights drift and pay fees as one portfolio. The mean of the return series of the members is not the blended fold: it cannot apply `wb`, `wf` or `fees`.

The blended prediction equals [`cross_val_predict`](@ref) of a `Blend` whose members are the held fold Results on the same split. The two take the same weight drift, Previous-Weights Source and Fee Clock. The weights of a fold carry the names of its assets. The members can hold other universes, such as the pipelines of other strategies or the paths of a [`MultipleRandomised`](@ref). A fold records no training rows, so the `Blend` of a fold reads the rows of that fold.

The method runs no fold loop, so it refuses a [`TimeDependent`](@ref) schedule. A schedule of a field resolves at each fold of `cross_val_predict` of the `Blend` of the held fold Results.

A nested `Blend` of prediction `Blend`s blends by recursion. Predictions of several searches share one split when each pipeline starts with the same [`ObservationWindow`](@ref).

# Arguments

  - `bl`: A `Blend` of prediction members.
  - $(arg_dict[:rd]) It holds the rows of every fold, by timestamp or by position.
  - `wd::Option{<:AbstractWeightDrift} = nothing`: The Weight Drift of the blended series, or `nothing` for a series formed from the target weights.
  - `pws::PrevWeightsSource_DriftRule = DriftDependentWeights()`: The Previous-Weights Source that a fold reads, resolved with `wd` as a walk-forward resolves it.
  - `fa::Option{<:AbstractFeeAmortisation} = nothing`: The Fee Clock of the blended series, or `nothing` to inherit the clock of the fee.
  - `store_weight_path::Bool = false`: Whether the record of a fold stores the weight path.
  - `strict::Bool = false`: Whether a Held Gap raises an `ArgumentError` rather than warning.

# Validation

  - `bl` holds no [`TimeDependent`](@ref) schedule, at any depth. The method throws an `ArgumentError` that names `cross_val_predict` otherwise, because no fold loop resolves a schedule here.
  - The members are prediction members. The method throws an `ArgumentError` that names `optimise` otherwise.
  - `bl.fb` is `nothing`, and `bl.wb` does not read the returns of the fit (see [`assert_prediction_blend_bounds`](@ref)). The method throws an `ArgumentError` otherwise, because a fold records no training rows.
  - The checks of [`prediction_fold_rows`](@ref), and the checks of [`optimise`](@ref) of the `Blend` of each fold.

# Returns

  - A [`PredictionResult`](@ref), a [`MultiPeriodPredictionResult`](@ref) or a [`PopulationPredictionResult`](@ref), as the members are.

# Examples

```jldoctest
julia> rd = ReturnsResult(; nx = ["A", "B", "C"],
                          X = [0.01 0.02 -0.01; -0.02 0.01 0.03; 0.03 -0.01 0.02;
                               0.01 0.0 -0.02; -0.01 0.02 0.01; 0.02 0.01 0.0;
                               0.0 0.01 0.02; -0.01 0.0 0.01]);

julia> cv = IndexWalkForward(4, 2);

julia> p1 = cross_val_predict(EqualWeighted(), rd, cv);

julia> p2 = cross_val_predict(InverseVolatility(), rd, cv);

julia> pb = predict(Blend(; members = [p1, p2]), rd);

julia> pb.pred[2].res.w ≈ (p1.pred[2].res.w + p2.pred[2].res.w) / 2
true
```

# Related

  - [`Blend`](@ref)
  - [`blend_prediction`](@ref)
  - [`cross_val_predict`](@ref)
  - [`MultiPeriodPredictionResult`](@ref)
  - [`PopulationPredictionResult`](@ref)
"""
function StatsAPI.predict(bl::Blend, rd::ReturnsResult;
                          wd::Option{<:AbstractWeightDrift} = nothing,
                          pws::PrevWeightsSource_DriftRule = DriftDependentWeights(),
                          fa::Option{<:AbstractFeeAmortisation} = nothing,
                          store_weight_path::Bool = false, strict::Bool = false)
    @argcheck(!is_time_dependent(bl),
              ArgumentError("the Blend holds a `TimeDependent` schedule, and `predict` blends the folds that its prediction members hold with no fold loop, so no fold resolves the schedule. Give each field of the Blend one value, or blend the held fold Results with `cross_val_predict(Blend(; members = TimeDependent(...), ...), rd, cv)` on the split of the members, whose fold loop resolves each schedule."))
    @argcheck(is_prediction_member(bl),
              ArgumentError("the members of the Blend are not predictions, so the Blend has no folds to blend. Fit it with `optimise(blend, rd)`, and predict its Result with `predict(optimise(blend, rd), rd)`."))
    members = bl.members
    @argcheck(isnothing(bl.fb),
              ArgumentError("a Blend of predictions blends held fold Results, and a fold records no training rows, so the fallback `fb` has no rows to fit on. Set `fb = nothing`."))
    assert_prediction_blend_bounds(bl.wb)
    fe = FoldEvaluation(wd, resolve_previous_weights_source(pws, wd), fa, store_weight_path,
                        strict)
    preds = [if is_blend_member_active(bl.scale, k)
                 member_prediction(m, rd; wd = wd, pws = pws, fa = fa,
                                   store_weight_path = store_weight_path, strict = strict)
             else
                 prediction_shape(m)
             end
             for (k, m) in pairs(members)]
    return blend_prediction(bl, first(preds), preds, rd, fe)
end
