"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the sub-portfolio enumeration of a meta-optimiser, which states what a sub-portfolio is and which assets it sees.

A meta-optimiser solves one inner problem for each sub-portfolio, predicts the returns of each sub-portfolio, and gives the outer optimiser a synthetic universe with one asset for each sub-portfolio. One module does this for every meta-optimiser that owns an outer optimiser. The two meta-optimisers of the library differ in one respect only, and this type names it.

  - [`NestedClustered`](@ref) enumerates cluster index sets. It views its one inner optimiser onto each cluster, and it views every full-universe quantity, the Prior Result and the Fees, onto that cluster too.
  - [`Stacking`](@ref) enumerates inner optimisers. Each one sees the whole universe, so the module views nothing.

[`FullUniverse`](@ref) and [`ClusterUniverse`](@ref) declare the two. The module reads them through the four methods below, so a third meta-optimiser needs a third subtype and no copy of the module.

# Interfaces

To implement a new sub-portfolio enumeration, subtype `AbstractSubPortfolioUniverse` and implement the following methods:

  - `sub_portfolio_count(u::AbstractSubPortfolioUniverse, opti) -> Integer`: The number of sub-portfolios. `opti` is the inner optimiser field of the meta-optimiser.
  - `sub_portfolio_predict(u::AbstractSubPortfolioUniverse, opti, i::Integer, rd::ReturnsResult, cv, ex) -> MultiPeriodPredictionResult`: The cross-validation prediction of sub-portfolio `i`, one [`cross_val_predict`](@ref) call. On the combinatorial path the call returns a [`PopulationPredictionResult`](@ref) instead.
  - `sub_portfolio_view(u::AbstractSubPortfolioUniverse, x, i::Integer)`: The full-universe quantity `x`, a Prior Result or Fees or `nothing`, viewed onto sub-portfolio `i`.
  - `fold_weight_matrix(predictions::VecMPredRes, u::AbstractSubPortfolioUniverse, f::Integer, na::Integer) -> Matrix`: The weights of every sub-portfolio in fold `f`, as an `assets × sub-portfolios` matrix over all `na` assets.

## Arguments

  - `u`: The sub-portfolio enumeration.
  - `opti`: The inner optimiser field of the meta-optimiser.
  - `i`: The index of the sub-portfolio.
  - `rd`: The returns data of the meta-optimiser.
  - `cv`: The cross-validation scheme, a copy that belongs to sub-portfolio `i`.
  - `ex`: The FLoops executor.
  - `x`: A Prior Result, Fees, or `nothing`.
  - `predictions`: One prediction result for each sub-portfolio.
  - `f`: The index of the fold.
  - `na`: The number of real assets.

## Returns

  - `sub_portfolio_count`: The number of sub-portfolios.
  - `sub_portfolio_predict`: The prediction result of sub-portfolio `i`.
  - `sub_portfolio_view`: `x` viewed onto sub-portfolio `i`.
  - `fold_weight_matrix`: The `assets × sub-portfolios` weight matrix of fold `f`.

# Examples

An enumeration that splits the assets into two halves. The fold-less prediction then returns the net return of each half's equal-weight portfolio. It reads the rule of the panel collapse off the `pcol` field of its second argument, and the prior estimator `pe` of the meta-optimiser off the same argument, which here is a named tuple in place of a meta-optimiser.

```jldoctest
julia> struct Halves <: PortfolioOptimisers.AbstractSubPortfolioUniverse
           n::Int
       end

julia> halves(u::Halves) = [1:(u.n ÷ 2), (u.n ÷ 2 + 1):(u.n)];

julia> PortfolioOptimisers.sub_portfolio_count(::Halves, opti) = 2

julia> function PortfolioOptimisers.sub_portfolio_view(u::Halves, x, i::Integer)
           return PortfolioOptimisers.port_opt_view(x, halves(u)[i])
       end

julia> function PortfolioOptimisers.sub_portfolio_predict(u::Halves, opti, i::Integer,
                                                          rd::ReturnsResult, cv, ex)
           return cross_val_predict(opti, rd, cv; cols = halves(u)[i], ex = ex)
       end

julia> function PortfolioOptimisers.fold_weight_matrix(predictions, u::Halves, f::Integer,
                                                       na::Integer)
           W = zeros(na, 2)
           for (i, cl) in enumerate(halves(u))
               W[cl, i] = predictions[i].pred[f].res.w
           end
           return W
       end

julia> rd = ReturnsResult(; nx = ["A", "B", "C", "D"],
                          X = [0.5 0.25 -0.25 0.125; -0.5 0.75 0.25 0.375]);

julia> res = [optimise(EqualWeighted(), PortfolioOptimisers.port_opt_view(rd, cl))
              for cl in halves(Halves(4))];

julia> W = [0.5 0.0; 0.5 0.0; 0.0 0.5; 0.0 0.5];

julia> pr = prior(EmpiricalPrior(), rd);

julia> PortfolioOptimisers.predict_outer_returns(nothing,
                                                 (; pcol = RenormaliseActive(),
                                                  pe = EmpiricalPrior()), Halves(4), rd, pr,
                                                 nothing, W, res).X
2×2 Matrix{Float64}:
 0.375  -0.0625
 0.125   0.3125
```

# Related

  - [`FullUniverse`](@ref)
  - [`ClusterUniverse`](@ref)
  - [`sub_portfolio_count`](@ref)
  - [`sub_portfolio_predict`](@ref)
  - [`sub_portfolio_view`](@ref)
  - [`fold_weight_matrix`](@ref)
  - [`predict_outer_returns`](@ref)
"""
abstract type AbstractSubPortfolioUniverse <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Makes each inner optimiser a sub-portfolio that sees the whole universe.

This is the enumeration of [`Stacking`](@ref). The module views nothing onto a sub-portfolio, and an inner weight vector already covers every asset, so [`fold_weight_matrix`](@ref) adds no zeros.

# Related

  - [`AbstractSubPortfolioUniverse`](@ref)
  - [`ClusterUniverse`](@ref)
  - [`Stacking`](@ref)
"""
struct FullUniverse <: AbstractSubPortfolioUniverse end
"""
$(DocStringExtensions.TYPEDEF)

Makes each cluster a sub-portfolio that sees only its own assets.

This is the enumeration of [`NestedClustered`](@ref). One inner optimiser serves every sub-portfolio, viewed onto the assets of that sub-portfolio, so an inner weight vector is as long as its cluster. [`fold_weight_matrix`](@ref) puts zeros at the other assets.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`AbstractSubPortfolioUniverse`](@ref)
  - [`FullUniverse`](@ref)
  - [`NestedClustered`](@ref)
"""
@concrete struct ClusterUniverse <: AbstractSubPortfolioUniverse
    """
    Asset indices of each sub-portfolio. They partition the universe, so a column with zeros at the other assets is the real weight of the sub-portfolio over the whole asset axis.
    """
    cls
    function ClusterUniverse(cls::T1) where {T1 <: VecVecInt}
        return new{T1}(cls)
    end
end
"""
    sub_portfolio_count(u::FullUniverse, opti)
    sub_portfolio_count(u::ClusterUniverse, opti)

Count the sub-portfolios.

A [`FullUniverse`](@ref) enumerates the inner optimisers, so it has one sub-portfolio for each optimiser in `opti`. A [`ClusterUniverse`](@ref) enumerates the clusters, and one inner optimiser serves all of them.

# Arguments

  - `u`: Sub-portfolio enumeration.
  - `opti`: The inner optimiser field of the meta-optimiser. It is a vector of optimisers for a [`FullUniverse`](@ref), and one optimiser for a [`ClusterUniverse`](@ref), which does not read it.

# Returns

  - The number of sub-portfolios.

# Related

  - [`AbstractSubPortfolioUniverse`](@ref)
  - [`sub_portfolio_predict`](@ref)
"""
function sub_portfolio_count(::FullUniverse, opti)
    return length(opti)
end
function sub_portfolio_count(u::ClusterUniverse, ::Any)
    return length(u.cls)
end
"""
    sub_portfolio_predict(u::FullUniverse, opti, i, rd, cv, ex)
    sub_portfolio_predict(u::ClusterUniverse, opti, i, rd, cv, ex)

Cross-validate sub-portfolio `i`.

The method makes one [`cross_val_predict`](@ref) call, and the enumeration selects the optimiser and the assets. A [`FullUniverse`](@ref) runs `opti[i]` and passes no `cols`. The sub-portfolio is the whole universe, and the method of `cross_val_predict` for a precomputed [`AbstractOptimisationResult`](@ref) has no `cols` keyword, so a colon there raises a `MethodError`. A [`ClusterUniverse`](@ref) runs the one inner optimiser on `u.cls[i]`.

# Arguments

  - `u`: Sub-portfolio enumeration.
  - `opti`: The inner optimiser field of the meta-optimiser.
  - `i`: Sub-portfolio index.
  - `rd`: Returns data.
  - `cv`: Cross-validation scheme, the copy that belongs to this sub-portfolio.
  - `ex`: FLoops executor that controls parallelism.

# Returns

  - The cross-validation prediction result of sub-portfolio `i`.

# Related

  - [`AbstractSubPortfolioUniverse`](@ref)
  - [`sub_portfolio_count`](@ref)
  - [`sub_portfolio_cv`](@ref)
  - [`cross_val_predict`](@ref)
"""
function sub_portfolio_predict(::FullUniverse, opti, i::Integer, rd::ReturnsResult, cv,
                               ex::FLoops.Transducers.Executor)
    return cross_val_predict(opti[i], rd, cv; ex = ex)
end
function sub_portfolio_predict(u::ClusterUniverse, opti, i::Integer, rd::ReturnsResult, cv,
                               ex::FLoops.Transducers.Executor)
    return cross_val_predict(opti, rd, cv; cols = u.cls[i], ex = ex)
end
"""
    sub_portfolio_view(u::FullUniverse, x, i::Integer)
    sub_portfolio_view(u::ClusterUniverse, x, i::Integer)

View a full-universe quantity onto sub-portfolio `i`.

The quantities are the two that the predicted returns of a sub-portfolio read: the Prior Result and the Fees. A [`FullUniverse`](@ref) sub-portfolio holds the whole universe, so the method returns `x` unchanged. A [`ClusterUniverse`](@ref) sub-portfolio restricts `x` to its cluster through [`port_opt_view`](@ref).

# Arguments

  - `u`: Sub-portfolio enumeration.
  - `x`: Full-universe quantity, or `nothing`.
  - `i`: Sub-portfolio index.

# Returns

  - `x`, viewed onto sub-portfolio `i`.

# Related

  - [`AbstractSubPortfolioUniverse`](@ref)
  - [`port_opt_view`](@ref)
  - [`predict_outer_returns`](@ref)
"""
function sub_portfolio_view(::FullUniverse, x, ::Integer)
    return x
end
function sub_portfolio_view(u::ClusterUniverse, x, i::Integer)
    return port_opt_view(x, u.cls[i])
end
"""
    sub_portfolio_cv(cv)

Give one sub-portfolio its own copy of the cross-validation scheme.

The module cross-validates the sub-portfolios in parallel. A scheme that draws its splits from a random number generator holds mutable state, and two sub-portfolios that advance one generator at the same time get different folds on each run. So the method copies a scheme that has an `rng` field, and each copy starts from the same state. It returns a scheme with no `rng` field unchanged.

No scheme that the `cv` field of a meta-optimiser accepts ([`OptCVE_Onl`](@ref)) has an `rng` field, so every scheme a meta-optimiser runs today takes the second branch. A scheme with an `rng` field must implement `Base.copy`.

# Arguments

  - `cv`: Cross-validation scheme.

# Returns

  - A copy of `cv` when it has an `rng` field, otherwise `cv` itself.

# Related

  - [`sub_portfolio_predictions`](@ref)
  - [`cross_val_predict`](@ref)
"""
function sub_portfolio_cv(cv)
    return !hasfield(typeof(cv), :rng) ? cv : copy(cv)
end
"""
    const FinaliserContext = Tuple{Option{<:AbstractPriorResult}, Option{<:ReturnsResult},
                                   Option{<:UniverseSets}, Option{<:Fees}, Bool}

The context that a meta head gives its weight finaliser: `(pr, rd, sets, fees, strict)`, which [`finalise_weight_bounds`](@ref) takes after the weights.

# Related

  - [`outer_optimisation_finaliser`](@ref)
  - [`subset_resampling_finaliser`](@ref)
  - [`finalise_weight_bounds`](@ref)
"""
const FinaliserContext = Tuple{Option{<:AbstractPriorResult}, Option{<:ReturnsResult},
                               Option{<:UniverseSets}, Option{<:Fees}, Bool}
"""
    enough_solved(min_solved::CountOf, n::Integer, K::Integer) -> Bool
    enough_solved(min_solved::FractionOf, n::Integer, K::Integer) -> Bool

Say whether `n` solved sub-portfolios of `K` are enough for a meta-optimiser to give an answer.

A count above `K` asks for every sub-portfolio. A fraction is the least share `n / K`, and the method rounds no count. So `FractionOf(0.07)` of `100` sub-portfolios asks for `7`. No value accepts `n = 0`.

# Arguments

  - `min_solved`: The `min_solved` field of the meta-optimiser.
  - `n`: The number of sub-portfolios that solved.
  - `K`: The number of sub-portfolios.

# Returns

  - `flag::Bool`: `true` when enough sub-portfolios solved.

# Examples

```jldoctest
julia> PortfolioOptimisers.enough_solved(FractionOf(0.5), 2, 3)
true

julia> PortfolioOptimisers.enough_solved(CountOf(5), 2, 3)
false
```

# Related

  - [`dropped_sub_portfolios`](@ref)
  - [`CountOf`](@ref)
  - [`FractionOf`](@ref)
"""
function enough_solved(min_solved::CountOf, n::Integer, K::Integer)::Bool
    return n >= min(min_solved.val, K)
end
function enough_solved(min_solved::FractionOf, n::Integer, K::Integer)::Bool
    f = min_solved.val
    # The share takes the type of the fraction, so the two round in the same way.
    return n * one(f) / K >= f
end
"""
    dropped_sub_portfolios(min_solved::AbstractCountOrFraction, retcodes) -> BitVector

Find the sub-portfolios that a meta-optimiser drops: the failed ones, when enough of the others solved.

A sub-portfolio solved when [`any_solved`](@ref) holds of its return code, the one that its own fallback chain ended with. So the fallback of the sub-portfolio substitutes first, then the meta-optimiser drops, and then the fallback of the meta-optimiser replaces.

A dropped sub-portfolio is a synthetic asset with no returns. [`NestedClustered`](@ref) and [`Stacking`](@ref) set its inner weights to zero and its outer returns to `NaN`, so the Investable Mask of the outer prior removes it from the outer problem. [`SubsetResampling`](@ref) has no outer problem, and it averages the other subsets.

# Algorithm

 1. Find the sub-portfolios that did not solve, giving `failed`.
 2. Return `failed` when [`enough_solved`](@ref) holds of the number of the others.
 3. Otherwise drop none, so the failed codes make the return code of the meta-optimiser a failure.

# Arguments

  - `min_solved`: The `min_solved` field of the meta-optimiser.
  - `retcodes`: The return codes of the sub-portfolios, at one point of an efficient frontier.

# Returns

  - `dropped::BitVector`: One entry for each sub-portfolio, `true` for one that the meta-optimiser drops.

# Related

  - [`enough_solved`](@ref)
  - [`warn_dropped_sub_portfolios`](@ref)
  - [`outer_optimisation_finaliser`](@ref)
  - [`subset_resampling_finaliser`](@ref)
"""
function dropped_sub_portfolios(min_solved::AbstractCountOrFraction,
                                retcodes::VecOptRetCode)::BitVector
    failed = .!any_solved.(retcodes)
    K = length(failed)
    return enough_solved(min_solved, K - count(failed), K) ? failed : falses(K)
end
"""
    warn_dropped_sub_portfolios(dropped::BitVector)

Log one warning that names the sub-portfolios that a meta-optimiser drops. The function logs nothing when it drops none.

# Arguments

  - `dropped`: One entry for each sub-portfolio, from [`dropped_sub_portfolios`](@ref).

# Returns

  - `nothing`.

# Related

  - [`dropped_sub_portfolios`](@ref)
  - [`NestedClustered`](@ref)
  - [`Stacking`](@ref)
  - [`SubsetResampling`](@ref)
"""
function warn_dropped_sub_portfolios(dropped::BitVector)::Nothing
    if any(dropped)
        @warn("$(count(dropped)) of the $(length(dropped)) sub-portfolios failed, and the meta-optimiser drops them: $(findall(dropped)). Check `retcode.res.opti` of the result for the return code of each sub-portfolio.",
              maxlog = log_limit(:warn), _id = @log_id())
    end
    return nothing
end
"""
    failed_outer_result(rdo::ReturnsResult) -> NaiveOptimisationResult

Give the failed outer result of a meta-optimiser whose synthetic assets have no return.

When no sub-portfolio solves, no synthetic asset has a return. The outer prior then has no asset to estimate, and it throws an `IsEmptyError`. The meta-optimisers take this result in its place, so their return code is a failure and their fallback runs.

# Arguments

  - `rdo`: The returns data of the outer problem, with no finite return.

# Returns

  - `res::NaiveOptimisationResult`: An [`OptimisationFailure`](@ref) with one `NaN` weight for each synthetic asset.

# Related

  - [`NestedClustered`](@ref)
  - [`Stacking`](@ref)
  - [`failed_hold_weights`](@ref)
  - [`predict_outer_returns`](@ref)
"""
function failed_outer_result(rdo::ReturnsResult)::NaiveOptimisationResult
    return NaiveOptimisationResult(; pr = rdo, wb = nothing,
                                   retcode = OptimisationFailure(;
                                                                 res = "no sub-portfolio has a return, so the outer problem has no asset."),
                                   w = failed_hold_weights(rdo.X), fb = nothing)
end
"""
    solved_weight_levels(res::AbstractNonFiniteAllocationOptimisationResult) -> Option{WL_VecWL}

Gives the levels of a sub-portfolio that solved, or `nothing`.

The column of a dropped sub-portfolio is zero in the combination, so it holds no level.

# Arguments

  - `res`: The result of the sub-portfolio.

# Returns

  - `wl::Option{WL_VecWL}`: The levels of [`weight_levels`](@ref), or `nothing`.

# Related

  - [`outer_optimisation_finaliser`](@ref)
  - [`mixed_weight_levels`](@ref)
"""
function solved_weight_levels(res::AbstractNonFiniteAllocationOptimisationResult)
    return any_solved(res.retcode) ? weight_levels(res) : nothing
end
"""
    member_books(w0::VecNum, resi::VecOpt, wi::MatNum, idxs::Option{<:AbstractVector})
        -> Option{Base.Generator}

Gives the book of each sub-portfolio, for [`finalise_mixed_weights`](@ref).

A mix `w0` with no weight of zero has no levels, so it gets no book and the function builds nothing.

# Arguments

  - `w0`: The mix, before its bounds.
  - `resi`: The results of the inner optimisations.
  - `wi`: Inner weights, `assets × sub-portfolios`.
  - `idxs`: The positions of the assets of each sub-portfolio, or `nothing` when each one holds all the assets.

# Returns

  - `books`: `nothing`, or one `(idx, u, l)` for each sub-portfolio: its positions, its weights, and the levels of [`solved_weight_levels`](@ref).

# Related

  - [`mixed_weight_levels`](@ref)
"""
function member_books(w0::VecNum, resi::VecOpt, wi::MatNum, idxs::Option{<:AbstractVector})
    if !any(iszero, w0)
        return nothing
    end
    pos = isnothing(idxs) ? fill(axes(wi, 1), length(resi)) : idxs
    return ((pos[j], view(wi, pos[j], j), solved_weight_levels(resi[j])) for j in
                                                                             eachindex(pos,
                                                                                       resi))
end
"""
    outer_optimisation_finaliser(wb::WeightBounds, wf::AbstractWeightFinaliser, resi::VecOpt,
                                 rco::AbstractOptimisationReturnCode, w::VecNum, wi::MatNum,
                                 partial::Bool,
                                 ctx::FinaliserContext =
                                     (nothing, nothing, nothing, nothing, false),
                                 vl = nothing, idxs = nothing)
    outer_optimisation_finaliser(wb::WeightBounds, wf::AbstractWeightFinaliser, resi::VecOpt,
                                 rcos::VecOptRetCode, ws::VecVecNum, wi::MatNum,
                                 partial::Bool,
                                 ctx::FinaliserContext =
                                     (nothing, nothing, nothing, nothing, false),
                                 vl = nothing, idxs = nothing)

Combine the inner and outer weights of a meta-optimiser, and finalise them under its weight bounds.

The return code reports a failure at any of the three stages: an inner solve, the outer solve, and the finalisation of the combined weights. The failure of an inner solve alone leaves a success when the meta-optimiser dropped that sub-portfolio.

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{w} &= \\mathbf{W} \\boldsymbol{v}\\,.
\\end{align}
```

Where:

  - ``\\boldsymbol{w}``: Combined weights over the ``N`` assets, before the finalisation.
  - $(math_dict[:W_inner])
  - $(math_dict[:v_outer]) [`Stacking`](@ref) passes the coefficients of [`combination_weights`](@ref) in its place.
  - $(math_dict[:N])

# Algorithm

 1. Combine the weights, giving `w0 = wi * w`.
 2. Finalise `w0` with `wf` under `wb` through [`finalise_mixed_weights`](@ref), giving `retcode`, the finalised `w` and its levels `wl`. The books are those of [`member_books`](@ref), which gives none when `w0` holds no zero. A sub-portfolio that did not solve gives no levels.
 3. Read the return code of every inner result, giving `resi_retcodes`.
 4. When an inner return code, `rco` or `retcode` is a failure, build the payload `(; msg, opti, opto, wb)`. `msg` has one line for each stage that failed, in the order inner, outer, finalisation. `opti` is `resi_retcodes`, `opto` is `rco`, and `wb` is the return code of step 2.
 5. Replace `retcode` with a code whose `res` is the payload. It is an [`OptimisationSuccess`](@ref) when `partial` holds and the inner stage alone failed, and an [`OptimisationFailure`](@ref) otherwise.
 6. Return `(retcode, w, wl)`. The method returns the weights of step 2 when a stage fails too.

The method for an efficient frontier runs these steps once for each pair of `rcos` and `ws`.

# Arguments

  - `wb`: Weight bounds over the ``N`` assets.
  - `wf`: Weight finaliser.
  - `resi`: The results of the inner optimisations.
  - `rco`: The return code of the outer optimisation.
  - `w`: Outer weights, one entry for each sub-portfolio.
  - `rcos`, `ws`: The return codes and outer weights of the points of an efficient frontier.
  - `wi`: Inner weights, `assets × sub-portfolios`.
  - `partial`: Whether the meta-optimiser dropped the sub-portfolios that failed, see [`dropped_sub_portfolios`](@ref). Their columns of `wi` are zero.
  - `ctx`: The context of the head, `(pr, rd, sets, fees, strict)`, which [`finalise_weight_bounds`](@ref) takes.
  - `vl`: The [`WeightLevels`](@ref) of the outer weights, one entry for each point on an efficient frontier, or `nothing`.
  - `idxs`: The positions of the assets of each sub-portfolio. `nothing` gives each one all the assets.

# Returns

  - `(retcode, w, wl)`: The return code, the finalised weights, and their levels or `nothing`. The frontier method returns a vector of return codes, a vector of weight vectors, and the levels of each point or `nothing`.

# Related

  - [`NestedClustered`](@ref)
  - [`Stacking`](@ref)
  - [`finalise_weight_bounds`](@ref)
  - [`WeightBounds`](@ref)
"""
function outer_optimisation_finaliser(wb::WeightBounds, wf::AbstractWeightFinaliser,
                                      resi::VecOpt, rco::AbstractOptimisationReturnCode,
                                      w::VecNum, wi::MatNum, partial::Bool,
                                      ctx::FinaliserContext = (nothing, nothing, nothing,
                                                               nothing, false),
                                      vl::Option{<:WeightLevels} = nothing,
                                      idxs::Option{<:AbstractVector} = nothing)
    w0 = wi * w
    books = member_books(w0, resi, wi, idxs)
    retcode, w, wl = finalise_mixed_weights(wf, wb, w0, w, vl, books, ctx...)
    wb_flag = !any_solved(retcode)
    opto_flag = !any_solved(rco)
    resi_retcodes = getproperty.(resi, :retcode)
    resi_flag = !all(any_solved, resi_retcodes)
    if resi_flag || opto_flag || wb_flag
        msg = ""
        if resi_flag
            msg *= "opti failed.\n"
        end
        if opto_flag
            msg *= "opto failed.\n"
        end
        if wb_flag
            msg *= "weight bounds finalisation failed.\n"
        end
        res = (; msg = msg, opti = resi_retcodes, opto = rco, wb = retcode)
        retcode = if partial && !opto_flag && !wb_flag
            OptimisationSuccess(; res = res)
        else
            OptimisationFailure(; res = res)
        end
    end
    return retcode, w, wl
end
function outer_optimisation_finaliser(wb::WeightBounds, wf::AbstractWeightFinaliser,
                                      resi::VecOpt, rcos::VecOptRetCode, ws::VecVecNum,
                                      wi::MatNum, partial::Bool,
                                      ctx::FinaliserContext = (nothing, nothing, nothing,
                                                               nothing, false),
                                      vl::Option{<:WL_VecWL} = nothing,
                                      idxs::Option{<:AbstractVector} = nothing)
    points = map(eachindex(rcos, ws)) do j
        return outer_optimisation_finaliser(wb, wf, resi, rcos[j], ws[j], wi, partial, ctx,
                                            member_weight_levels(vl, j), idxs)
    end
    return map(x -> x[1], points), map(x -> x[2], points),
           frontier_weight_levels(map(x -> x[3], points))
end
"""
    combination_weights(scale::Nothing, w::VecNum_VecVecNum)
    combination_weights(scale::VecNum, w::VecNum)
    combination_weights(scale::VecNum, w::VecVecNum)

Apply a Combination Weight to the outer weights of a meta-optimiser.

The outer optimiser decides how much of each sub-portfolio to hold. A Combination Weight is a fixed belief about the same quantity, so the two multiply, and the method rescales the products to the total that the outer optimiser chose. Schur Complement Hierarchical Risk Parity blends its parameter bundles in the same way.

The rescale makes only the ratios between the entries of a Combination Weight matter. A common factor cancels, so the weight needs no normalised form. Three cases give back `w` unchanged:

  - a uniform weight, whatever its sum;
  - a lone sub-portfolio, because one element is not a combination;
  - an outer total other than one keeps its total, so the method does not overrule a `bgt` of `0.9`.

The outer problem never sees the weight. A common factor on every synthetic return column moves the trade-off between return and risk of [`MaximumUtility`](@ref), so a uniform weight in the outer problem is not neutral. A weight in the outer problem also needs every [`predict_outer_returns`](@ref) method to apply it, and a method that drops it makes a cross-validated run disagree with a fold-less run.

# Mathematical definition

```math
\\begin{align}
c_k &= \\begin{cases}
\\dfrac{s_k v_k}{\\sum_{j=1}^{K} s_j v_j} \\sum_{j=1}^{K} v_j & \\text{if } \\sum_{j=1}^{K} s_j v_j \\neq 0 \\text{ and } \\sum_{j=1}^{K} v_j \\neq 0\\,,\\\\
s_k v_k & \\text{otherwise}\\,.
\\end{cases}
\\end{align}
```

Where:

  - $(math_dict[:c_k_comb])
  - $(math_dict[:s_k_comb])
  - $(math_dict[:v_outer])
  - $(math_dict[:K_sub])

The first case keeps the total, ``\\sum_k c_k = \\sum_k v_k``, and the ratios, ``c_k / c_j = s_k v_k / (s_j v_j)``. In the second case no scalar rescale can keep a zero total and apply the tilt at the same time, so the tilted products stand. They are finite and keep their ratios. A denominator near zero is not a degenerate case. The large factor is the correct rescale of a combination that nearly cancels.

# Algorithm

 1. Multiply the weight into the outer weights, giving `c = scale .* w`.
 2. Divide the two totals, giving the factor `f = sum(w) / sum(c)`.
 3. Return `c` when `f` is zero or not finite, otherwise `c * f`. A factor that overflows is not finite, so it takes the second case too.

A `scale` of `nothing` returns `w`, and a frontier applies the steps to each point.

# Arguments

  - `scale`: Combination Weight, one entry for each sub-portfolio, or `nothing`.
  - `w`: Outer weights, one entry for each sub-portfolio, or a vector of them on an efficient frontier.

# Returns

  - `w` when `scale` is `nothing`, otherwise the coefficients ``\\boldsymbol{c}``.

# Related

  - [`outer_optimisation_finaliser`](@ref)
  - [`Stacking`](@ref)
"""
function combination_weights(::Nothing, w::VecNum_VecVecNum)
    return w
end
function combination_weights(scale::VecNum, w::VecNum)
    c = scale .* w
    f = sum(w) / sum(c)
    # A zero, infinite or NaN factor is every way the rescale can fail to exist: a
    # zero-total combination, a zero-total outer allocation, and the `0/0` of both at
    # once. The tilt stands unrescaled in each, which is finite and keeps its ratios.
    return iszero(f) || !isfinite(f) ? c : c * f
end
function combination_weights(scale::VecNum, w::VecVecNum)
    return [combination_weights(scale, wi) for wi in w]
end
"""
    combination_levels(scale::Option{<:VecNum}, w::VecNum_VecVecNum, vl::Nothing)
    combination_levels(scale::Nothing, w::VecNum_VecVecNum, vl::WL_VecWL)
    combination_levels(scale::VecNum, w::VecNum, vl::WeightLevels)
    combination_levels(scale::VecNum, w::VecVecNum, vl::AbstractVector)

Apply a Combination Weight to outer weights that can hold [`WeightLevels`](@ref).

With no levels, or with no Combination Weight, the weights are those of [`combination_weights`](@ref). An outer weight of zero can hold a ratio to the others. A Combination Weight of zero on each sub-portfolio of level zero then leaves the next level. The rescale gives that level the total of the outer weights.

# Algorithm

The method for one book with levels does these steps.

 1. Multiply `scale` into the coefficients of `vl`, giving `c`.
 2. Find the lowest level `m` with a coefficient that is not zero. When there is none, return the weights of [`combination_weights`](@ref) and no levels.
 3. Take the products of `scale` and `w` when `m` is zero, and the coefficients of level `m` otherwise. Rescale them to the total of `w`, by the rule of [`combination_weights`](@ref).
 4. Rescale `c` by the same factor, and lower each level by `m`.

The method for an efficient frontier does the steps for each point.

# Arguments

  - `scale`: Combination Weight, one entry for each sub-portfolio, or `nothing`.
  - `w`: Outer weights, or a vector of them on an efficient frontier.
  - `vl`: The levels of `w`, one entry for each point on an efficient frontier, or `nothing`.

# Returns

  - `(v, vl)`: The coefficients of the sub-portfolios, and their levels or `nothing`.

# Related

  - [`combination_weights`](@ref)
  - [`mixed_weight_levels`](@ref)
"""
function combination_levels(scale::Option{<:VecNum}, w::VecNum_VecVecNum, ::Nothing)
    return combination_weights(scale, w), nothing
end
function combination_levels(::Nothing, w::VecNum_VecVecNum, vl::WL_VecWL)
    return w, vl
end
function combination_levels(scale::VecNum, w::VecNum, vl::WeightLevels)
    c = scale .* vl.c
    held = .!iszero.(c)
    if !any(held)
        return combination_weights(scale, w), nothing
    end
    m = minimum(view(vl.k, held))
    v = iszero(m) ? scale .* w : ifelse.(held .& (vl.k .== m), c, zero(eltype(c)))
    f = sum(w) / sum(v)
    # As in `combination_weights`: a rescale that does not exist leaves the products.
    f = iszero(f) || !isfinite(f) ? one(f) : f
    return v * f, WeightLevels(c * f, ifelse.(held, vl.k .- m, 0))
end
function combination_levels(scale::VecNum, w::VecVecNum,
                            vl::AbstractVector{<:Option{WeightLevels}})
    points = [combination_levels(scale, wi, vi) for (wi, vi) in zip(w, vl)]
    return map(first, points), frontier_weight_levels(map(last, points))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the names of the synthetic assets of a meta-optimiser, `_1`, `_2`, …, one for each sub-portfolio.

The outer returns data carry these names, and the sets of the outer optimiser of a [`NestedClustered`](@ref) take them.

# Arguments

  - `n`: The number of sub-portfolios.

# Returns

  - `nx::Vector{String}`: The names, in the order of the sub-portfolios.

# Related

  - [`predict_outer_returns`](@ref)
  - [`rebuild_returns_result`](@ref)
  - [`NestedClustered`](@ref)
"""
function synthetic_asset_names(n::Integer)::Vector{String}
    return ["_$i" for i in 1:n]
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Prepare the returns data of the outer problem from the inner weights `wi`.

The method collapses every per-asset quantity of `rd` onto the synthetic assets, and it allocates the buffer that the caller fills with the synthetic returns. Benchmark returns are extensive and collapse as a weighted sum. The implied volatilities and the Asset Panel are intensive and collapse as convex combinations, so the gross exposure of a sub-portfolio does not scale them. On a time-varying panel, the implied volatilities read the active members of each row, under the rule `alg` of the panel collapse, as the Asset Panel does (see [`collapse_asset_panel`](@ref)).

Destructure all six returned values. Julia discards trailing values without an error, so a caller that names five binds `pnl` to the name it means for the buffer `X`, and its first write into that name fails.

# Mathematical definition

```math
\\begin{align}
\\mathbf{B}^{o} &= \\mathbf{B} \\mathbf{W}\\,,\\\\
V^{o}_{tk} &= \\frac{\\sum_{i=1}^{N} \\tilde{W}_{ik} m_{ti} V_{ti}}{d_{tk}}\\,,\\\\
a^{o}_{k} &= \\frac{\\sum_{i=1}^{N} \\tilde{W}_{ik} m_{Ti} a_{i}}{d_{Tk}}\\,.
\\end{align}
```

Where:

  - ``\\mathbf{B}``, ``\\mathbf{B}^{o}``: Benchmark returns, `observations × assets` and `observations × sub-portfolios`. A benchmark that is not a matrix is kept as it is.
  - ``V_{ti}``, ``V^{o}_{tk}``: Implied volatilities, `observations × assets` and `observations × sub-portfolios`.
  - ``a_{i}``, ``a^{o}_{k}``: Implied volatility risk premium adjustment, one entry for each asset and one for each sub-portfolio. A scalar adjustment is kept as it is.
  - $(math_dict[:m_active_panel]) With no panel, or a static one, ``m_{ti} = 1``.
  - ``T``: The last observation of `rd`, the one at which the outer fit stands.
  - ``d_{tk}``: Divisor of the rule `alg`, see [`active_weight_divisor`](@ref). It is ``1`` with no panel, with a static one, and under [`InactiveAsCash`](@ref).
  - $(math_dict[:W_inner])
  - $(math_dict[:W_tilde_syn])
  - $(math_dict[:N])

A column of zeros in ``\\mathbf{W}`` gives a column of zeros in ``\\mathbf{V}^{o}``. Its entry in ``\\boldsymbol{a}^{o}`` is the mean of ``\\boldsymbol{a}``, because a Returns Result refuses a zero there.

# Algorithm

 1. When `rd.B` is a matrix, collapse the cells that [`benchmark_cells`](@ref) reads, giving `B = benchmark_cells(rd) * wi`, and name its columns `nb = ["_b1", …]`. A gap in the benchmark or in the returns of an asset, or an inactive cell, gives zero and not `NaN`. Otherwise keep `rd.B` and `rd.nb`.
 2. Read the active mask of `rd.pnl`, giving `m`. It is `nothing` with no panel or a static one.
 3. When `rd.iv` is present or `rd.ivpa` is a vector, normalise `wi` with [`synthetic_asset_weights`](@ref), giving `wn`. Collapse `rd.iv` and `rd.ivpa` with [`collapse_rate`](@ref), on `wn`, `m` and `alg`.
 4. Collapse the Asset Panel with [`collapse_asset_panel`](@ref) under `alg`, giving `pnl`.
 5. Allocate the buffer `X`, `observations × sub-portfolios`, with the element type that promotes the element types of `rd.X` and `wi`.

# Arguments

  - `rd`: The returns data of the meta-optimiser.
  - `wi`: Inner weights, `assets × sub-portfolios`.
  - `alg`: The rule of the panel collapse, the `pcol` field of the meta-optimiser.

# Returns

  - `nb`: Names of the benchmark columns.
  - `B`: Benchmark returns.
  - `iv`: Implied volatilities, or `nothing`.
  - `ivpa`: Implied volatility risk premium adjustment, or `nothing`.
  - `pnl`: Asset Panel over the synthetic assets, or `nothing`.
  - `X`: Uninitialised buffer for the outer returns matrix.

# Related

  - [`ReturnsResult`](@ref)
  - [`predict_outer_returns`](@ref)
  - [`collapse_asset_panel`](@ref)
  - [`collapse_rate`](@ref)
  - [`synthetic_asset_weights`](@ref)
  - [`features_are_assets`](@ref)
  - [`AbstractPanelCollapseAlgorithm`](@ref)
"""
function prepare_outer_rd(rd::ReturnsResult, wi::MatNum,
                          alg::AbstractPanelCollapseAlgorithm)
    nb, B = if !isa(rd.B, MatNum)
        rd.nb, rd.B
    else
        ["_b$(i)" for i in 1:size(wi, 2)], benchmark_cells(rd) * wi
    end
    iv = rd.iv
    ivpa = rd.ivpa
    if !isnothing(iv) || isa(ivpa, AbstractVector)
        # `iv` and `ivpa` are intensive, so they collapse as convex combinations, over the
        # members the panel holds active.
        wn = synthetic_asset_weights(wi)
        m = isnothing(rd.pnl) ? nothing : rd.pnl.amsk
        iv = collapse_rate(iv, wn, m, alg)
        ivpa = collapse_rate(ivpa, wn, m, alg)
    end
    # Features are intensive too. When a tensor Panel Field's labels *are* the asset names
    # the contraction is two-sided, so the synthetic universe keeps a square field whose
    # labels are the synthetic asset names — which is what keeps the square case true one
    # level up.
    pnl = collapse_asset_panel(rd.pnl, wi, rd.nx, alg)
    # `rd` is the meta-optimiser's own returns result, not a fitted prior, so this row
    # count is the panel the sub-portfolios were scored over. It is not the model-wide
    # `:T` a JuMP head registers.
    X = Matrix{promote_type(eltype(rd.X), eltype(wi))}(undef, size(rd.X, 1), size(wi, 2))
    return nb, B, iv, ivpa, pnl, X
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

View the returns data of a meta-optimiser onto the observations its Prior Result answers on.

The outer problem reads the net return of each sub-portfolio off the scenarios of the Prior Result, one row per scenario, so its returns data must hold one row per scenario too. A prior that answers on every observation leaves `rd` whole. A [`CrossSectionalFactorPrior`](@ref) answers on the observations it fitted, which are the last ones of `rd`, because its Descriptor warm-up and its exposure lag consume the first. So a prior with fewer scenarios than `rd` has observations takes the last rows of `rd`, and the timestamps, the benchmark, the Exogenous Series and the Asset Panel of the outer problem follow them. A prior that dropped the observations of a Shared Series gap from the `rd` that it read takes the last of the observations that it kept, see [`prior_data_rows`](@ref).

# Arguments

  - `rd`: The returns data of the meta-optimiser.
  - `pr`: The Prior Result over the whole universe.

# Validation

  - `size(pr.X, 1) <= size(rd.X, 1)`. Raises a `DimensionMismatch`, because a prior with more scenarios than observations states no row of `rd` for each of them.

# Returns

  - `rd::ReturnsResult`: `rd` itself, or its view onto the `size(pr.X, 1)` observations that [`prior_data_rows`](@ref) pairs with the scenarios.

# Related

  - [`predict_outer_returns`](@ref)
  - [`prepare_outer_rd`](@ref)
  - [`port_opt_view`](@ref)
"""
function outer_prior_rows(rd::ReturnsResult, pr::AbstractPriorResult)::ReturnsResult
    T = size(rd.X, 1)
    n = size(pr.X, 1)
    @argcheck(n <= T,
              DimensionMismatch("the outer problem of a meta-optimiser reads one row of net returns per scenario of the Prior Result, and the prior states $n scenarios over $T observations. A prior that generates more scenarios than observations cannot build the returns of the synthetic assets; give the meta-optimiser a prior that answers on the observations"))
    return n == T ? rd : port_opt_view(rd, prior_data_rows(pr, T, n), :)
end
"""
    assert_fold_alignment(predictions) -> VecPredRes

Check that fold `f` of every sub-portfolio covers the same observations, and return the folds of the first sub-portfolio.

A meta-optimiser runs the same cross-validation scheme over the same returns data for every sub-portfolio, so fold `f` covers the same observations for each of them. [`rebuild_returns_result`](@ref) needs this. Its `reshape(X, :, N)` lines up the `N` stacked return vectors row by row, and the weight matrix of a fold exists only when they agree. The check matters most on the combinatorial path, where the `scorer` of each sub-portfolio selects its path on its own.

# Algorithm

 1. Read the folds of the first sub-portfolio, giving `pred1`, and their number `nf`.
 2. For each sub-portfolio, check that it has `nf` folds.
 3. For each fold, compare the timestamps with those of `pred1` when the returns data has a clock, and the number of return entries when it has none.

The number of entries is the strongest check available without a clock, and it is the one `reshape` needs.

# Arguments

  - `predictions`: One [`MultiPeriodPredictionResult`](@ref) for each sub-portfolio.

# Validation

  - Every sub-portfolio has the same number of folds as the first, else `DimensionMismatch`.
  - Fold `f` of every sub-portfolio has the timestamps of fold `f` of the first, or the same number of return entries when there are no timestamps, else `DimensionMismatch`.

# Returns

  - The per-fold [`PredictionResult`](@ref) objects of the first sub-portfolio.

# Related

  - [`rebuild_returns_result`](@ref)
  - [`fold_row_indices`](@ref)
"""
function assert_fold_alignment(predictions::VecMPredRes)
    pred1 = predictions[1].pred
    nf = length(pred1)
    for (i, prediction) in enumerate(predictions)
        predi = prediction.pred
        @argcheck(length(predi) == nf,
                  DimensionMismatch("every sub-portfolio must run the same number of cross-validation folds, but sub-portfolio 1 has $(nf) and sub-portfolio $(i) has $(length(predi))"))
        for f in 1:nf
            ts1 = pred1[f].rd.ts
            aligned = if isnothing(ts1)
                length(predi[f].rd.X) == length(pred1[f].rd.X)
            else
                predi[f].rd.ts == ts1
            end
            @argcheck(aligned,
                      DimensionMismatch("sub-portfolios 1 and $(i) disagree on the observations fold $(f) covers, so their predictions cannot be laid out side by side. Every sub-portfolio of a meta-optimiser must run the same cross-validation over the same returns result."))
        end
    end
    return pred1
end
"""
    fold_row_indices(rd, pred) -> VecVecInt

Find the rows of the original returns data that each cross-validation fold covers.

A fold records its rows in the `idx` of its [`PredictionResult`](@ref), and [`rebuild_fold_rates`](@ref) reads them there. This method finds them from the timestamps. [`port_opt_view`](@ref) slices `ts` with the `test_idx` of the fold, so the `rd.ts` of a fold is its slice of the original clock, and [`feature_row_indices`](@ref) finds the rows from it. This works on the combinatorial path too, where [`sort_predictions`](@ref) puts the folds of a path in split order and not in time order. The timestamps carry the order that the folds have.

Only a time-varying Asset Panel needs the rows. A static panel has no observation axis, so only the time-varying shape needs the clock.

# Arguments

  - `rd`: The original [`ReturnsResult`](@ref). The observation axis of a time-varying `rd.pnl` is parallel to its `ts`.
  - `pred`: The per-fold [`PredictionResult`](@ref) objects of one sub-portfolio.

# Validation

  - `rd.ts` is not `nothing`, else `IsNothingError`.

# Returns

  - One vector of row indices for each fold.

# Related

  - [`feature_row_indices`](@ref)
  - [`fold_feature_anchors`](@ref)
  - [`assert_fold_alignment`](@ref)
"""
function fold_row_indices(rd::ReturnsResult, pred::VecPredRes)
    @argcheck(!isnothing(rd.ts),
              IsNothingError("a time-varying Asset Panel holds its observation axis parallel to the returns result's timestamps, so collapsing it onto a meta-optimiser's synthetic assets fold by fold needs `ts` to find the rows of the panel that each fold covers. Got ts => nothing. Supply timestamps, or pass a static Asset Panel, which has no observation axis to align."))
    return [feature_row_indices(rd.pnl, p.rd.ts, rd.ts) for p in pred]
end
"""
    fold_weight_matrix(predictions, u::FullUniverse, f, na)
    fold_weight_matrix(predictions, u::ClusterUniverse, f, na)

Write the sub-portfolio weights of fold `f` as the `assets × sub-portfolios` matrix that the collapse of the Asset Panel reads.

# Mathematical definition

```math
\\begin{align}
W_{ik} &= \\begin{cases}
w^{(f)}_{k,i} & \\text{if } i \\in \\mathcal{C}_k\\,,\\\\
0 & \\text{otherwise}\\,.
\\end{cases}
\\end{align}
```

Where:

  - ``W_{ik}``: Entry of the weight matrix of fold ``f``, the weight of sub-portfolio ``k`` on asset ``i``.
  - ``w^{(f)}_{k,i}``: Weight of sub-portfolio ``k`` on asset ``i`` in fold ``f``.
  - ``\\mathcal{C}_k``: Assets of sub-portfolio ``k``. It is every asset for a [`FullUniverse`](@ref), and cluster ``k`` for a [`ClusterUniverse`](@ref).

The clusters of a [`ClusterUniverse`](@ref) partition the assets, so a column is the real weight of its sub-portfolio over every asset.

# Arguments

  - `predictions`: One [`MultiPeriodPredictionResult`](@ref) for each sub-portfolio.
  - `u`: Sub-portfolio enumeration, an [`AbstractSubPortfolioUniverse`](@ref).
  - `f`: Fold index.
  - `na`: Number of real assets.

# Returns

  - The `assets × sub-portfolios` weight matrix of fold `f`.

# Related

  - [`AbstractSubPortfolioUniverse`](@ref)
  - [`rebuild_asset_panel`](@ref)
  - [`collapse_asset_panel`](@ref)
"""
function fold_weight_matrix(predictions::VecMPredRes, ::FullUniverse, f::Integer,
                            na::Integer)
    ws = [prediction.pred[f].res.w for prediction in predictions]
    W = Matrix{mapreduce(eltype, promote_type, ws)}(undef, na, length(ws))
    @inbounds for (i, w) in enumerate(ws)
        W[:, i] = w
    end
    return W
end
function fold_weight_matrix(predictions::VecMPredRes, u::ClusterUniverse, f::Integer,
                            na::Integer)
    ws = [prediction.pred[f].res.w for prediction in predictions]
    W = zeros(mapreduce(eltype, promote_type, ws), na, length(ws))
    @inbounds for (i, (w, cl)) in enumerate(zip(ws, u.cls))
        W[cl, i] = w
    end
    return W
end
"""
    fold_asset_panel(pnl::AssetPanel, nx, wi, anchor, alg) -> AssetPanel

Collapse the original [`AssetPanel`](@ref) onto the synthetic assets of one fold, with an observation axis.

The collapse is [`collapse_asset_panel`](@ref) of the original panel with the weights of the fold, under the rule `alg` of the panel collapse. The anchor of the fold depends on the shape of the panel:

  - A static panel has no observation axis, so its anchor is the number of observations of the fold. The method repeats its one collapsed panel over them. The collapse depends on the weights of the fold, so it is constant in one fold and changes in the next, and the outer problem sees a time-varying panel.
  - For a time-varying panel, the method first cuts the panel to the rows of the fold in the original clock, and the collapse keeps that observation axis and the collapsed universe masks of those rows. The anchor is those rows, and [`fold_row_indices`](@ref) finds them from the timestamps of the fold.

# Algorithm

 1. For a static panel, collapse it, giving `c`, and lift every field of `c` to the `anchor` observations of the fold with [`panel_field_lift`](@ref). Both universe masks are all `true`.
 2. For a time-varying panel, view the rows `anchor` with [`port_opt_view`](@ref) and collapse that view.

[`rebuild_asset_panel`](@ref) returns before this method when the returns data has no panel.

# Arguments

  - `pnl`: The original Asset Panel, not sliced.
  - `nx`: The asset names of the returns data, or `nothing`. Only the square case reads them.
  - `wi`: The weights of the fold, `assets × sub-portfolios`.
  - `anchor`: The number of observations of the fold for a static panel, its rows for a time-varying one.
  - `alg`: The rule of the panel collapse, the `pcol` field of the meta-optimiser.

# Returns

  - A time-varying Asset Panel over the observations of the fold.

# Related

  - [`collapse_asset_panel`](@ref)
  - [`fold_weight_matrix`](@ref)
  - [`fold_feature_anchors`](@ref)
  - [`rebuild_asset_panel`](@ref)
  - [`panel_field_lift`](@ref)
"""
function fold_asset_panel(pnl::AssetPanel, nx::Option{<:VecStr}, wi::MatNum, anchor,
                          alg::AbstractPanelCollapseAlgorithm)
    if panel_is_static(pnl)
        c = collapse_asset_panel(pnl, wi, nx, alg)
        n = Int(anchor)
        na = panel_axes(c)[end]
        return AssetPanel(; pf = [panel_field_lift(f, n) for f in c.pf],
                          amsk = trues(n, na), emsk = trues(n, na))
    end
    return collapse_asset_panel(port_opt_view(pnl, anchor, :, nx), wi, nx, alg)
end
"""
    panel_field_stack(fs::AbstractVector{<:NumericPanelField}) -> NumericPanelField
    panel_field_stack(fs::AbstractVector{<:TensorPanelField}) -> TensorPanelField

Stack the collapses of one Panel Field over the folds, along the observation axis.

Every fold collapses the same source field onto the same synthetic assets, so the fold results agree on every axis except the observations, and the stack concatenates them there. The observed masks stack with the values. [`collapse_panel_field`](@ref) turns a categorical field into a tensor field, so a fold result is never categorical.

# Algorithm

 1. Concatenate the values of every fold along the observation axis.
 2. Concatenate the observed masks in the same way, or keep `nothing` when the field carries none. Concatenate the placeholder masks with [`panel_pmsk_vcat`](@ref).
 3. Build the field again with its keyword constructor, which runs every check again.

# Arguments

  - `fs`: One collapsed Panel Field for each fold, in fold order.

# Returns

  - The stacked Panel Field.

# Related

  - [`rebuild_asset_panel`](@ref)
  - [`fold_asset_panel`](@ref)
  - [`AbstractPanelField`](@ref)
"""
function panel_field_stack(fs::AbstractVector{<:NumericPanelField})
    return NumericPanelField(; name = fs[1].name, vals = vcat((f.vals for f in fs)...),
                             omsk = if isnothing(fs[1].omsk)
                                 nothing
                             else
                                 vcat((f.omsk for f in fs)...)
                             end,
                             pmsk = panel_pmsk_vcat([f.pmsk for f in fs],
                                                    [f.vals for f in fs]))
end
function panel_field_stack(fs::AbstractVector{<:TensorPanelField})
    return TensorPanelField(; name = fs[1].name, axis = fs[1].axis, labels = fs[1].labels,
                            groups = fs[1].groups,
                            vals = cat((f.vals for f in fs)...; dims = 3),
                            omsk = if isnothing(fs[1].omsk)
                                nothing
                            else
                                cat((f.omsk for f in fs)...; dims = 3)
                            end,
                            pmsk = panel_pmsk_vcat([f.pmsk for f in fs],
                                                   [f.vals for f in fs]))
end
"""
    fold_feature_anchors(rd, pred)

Give each fold the anchor that [`fold_asset_panel`](@ref) needs: the number of observations for a static panel, and the rows for a time-varying one.

Only a time-varying panel needs rows, so only that shape asks the returns data for timestamps. A static panel runs on the fold sizes alone.

# Arguments

  - `rd`: The original [`ReturnsResult`](@ref).
  - `pred`: The per-fold [`PredictionResult`](@ref) objects of one sub-portfolio.

# Returns

  - One anchor for each fold: an `Integer` for a static panel or no panel, a vector of row indices for a time-varying one.

# Related

  - [`fold_asset_panel`](@ref)
  - [`fold_row_indices`](@ref)
"""
function fold_feature_anchors(rd::ReturnsResult, pred::VecPredRes)
    return if !isnothing(rd.pnl) && !panel_is_static(rd.pnl)
        fold_row_indices(rd, pred)
    else
        [length(p.rd.X) for p in pred]
    end
end
"""
    rebuild_asset_panel(rd, predictions, u, pred1, alg)

Compute the [`AssetPanel`](@ref) of the outer problem on the cross-validated path.

For each fold, the method makes the same [`collapse_asset_panel`](@ref) call that [`prepare_outer_rd`](@ref) makes on the fold-less path, with the same asset names, the same original panel and the same rule `alg`, and the weights of that fold. Thus `cv`, which controls execution only, does not change what the outer optimiser measures.

The stacked panel is time-varying. The fold panels cover disjoint windows of one synthetic universe, and the method stacks their universe masks with their values. So a sub-portfolio with no active member at an observation is inactive there, on this path as on the fold-less one. A static panel has no inactive member, and its folds give universe masks that are all `true`.

# Algorithm

 1. Return `nothing` when `rd` carries no panel.
 2. For each fold, build its weight matrix with [`fold_weight_matrix`](@ref) and collapse the original panel with [`fold_asset_panel`](@ref) at the anchor from [`fold_feature_anchors`](@ref), giving `ps`.
 3. Stack each Panel Field over the folds with [`panel_field_stack`](@ref), giving `pf`.
 4. Stack the active masks and the estimation masks of the folds, and build the panel.

# Arguments

  - `rd`: The original [`ReturnsResult`](@ref). The method collapses its panel without slicing it first.
  - `predictions`: One [`MultiPeriodPredictionResult`](@ref) for each sub-portfolio.
  - `u`: Sub-portfolio enumeration, an [`AbstractSubPortfolioUniverse`](@ref).
  - `pred1`: The folds of the first sub-portfolio, from [`assert_fold_alignment`](@ref). Every sub-portfolio agrees with them, so they set the fold boundaries.
  - `alg`: The rule of the panel collapse, the `pcol` field of the meta-optimiser.

# Returns

  - `pnl::Option{AssetPanel}`: The Asset Panel over the synthetic assets, or `nothing` when `rd` carries none.

# Related

  - [`AbstractSubPortfolioUniverse`](@ref)
  - [`rebuild_returns_result`](@ref)
  - [`prepare_outer_rd`](@ref)
  - [`fold_asset_panel`](@ref)
  - [`fold_feature_anchors`](@ref)
  - [`panel_field_stack`](@ref)
"""
function rebuild_asset_panel(rd::ReturnsResult, predictions::VecMPredRes,
                             u::AbstractSubPortfolioUniverse, pred1::VecPredRes,
                             alg::AbstractPanelCollapseAlgorithm)
    # A local, so the check below narrows it; a second read of the field would not be.
    pnl = rd.pnl
    if isnothing(pnl)
        return nothing
    end
    na = size(rd.X, 2)
    ps = [fold_asset_panel(pnl, rd.nx, fold_weight_matrix(predictions, u, f, na), anchor,
                           alg)
          for (f, anchor) in enumerate(fold_feature_anchors(rd, pred1))]
    pf = if isnothing(ps[1].pf)
        nothing
    else
        AbstractPanelField[panel_field_stack(concrete_typed_array_if_abstract([p.pf[k]
                                                                               for p in ps]))
                           for k in eachindex(ps[1].pf)]
    end
    return AssetPanel(; pf = pf, amsk = reduce(vcat, [p.amsk for p in ps]),
                      emsk = reduce(vcat, [p.emsk for p in ps]))
end
"""
    rebuild_fold_rates(rd, predictions, u, pred1, alg, iv, ivpa)

Compute the implied volatilities of the outer problem on the cross-validated path, under the rule of the panel collapse.

Each fold collapses `rd.iv` and `rd.ivpa` with the weights of its sub-portfolio through [`collapse_fold_rate`](@ref), which reads the active mask and the finite cells under [`RenormaliseActive`](@ref), whatever the rule. The fold-less path weighs the members that it reads under the rule (see [`prepare_outer_rd`](@ref)). So this method collapses the original `rd.iv` and `rd.ivpa` again for each fold, with [`collapse_rate`](@ref) on the weights of that fold, as [`rebuild_asset_panel`](@ref) does for the panel. It does this with no panel, a static one and a time-varying one: under [`InactiveAsCash`](@ref) the two rules differ wherever `iv` holds a cell that is not finite. The rows of a fold are the `idx` that its [`PredictionResult`](@ref) records, so the method needs no timestamps. Under [`RenormaliseActive`](@ref) with no active mask, the values of the predictions are already the collapse of the rule, and the method keeps them bit for bit.

# Algorithm

 1. Read the active mask of `rd.pnl` with [`panel_moment_masks`](@ref), giving `am`. It is `nothing` with no panel or a static one.
 2. Return `iv` and `ivpa` when `rd` carries neither `rd.iv` nor a vector `rd.ivpa`, or when `alg` is [`RenormaliseActive`](@ref) and `am` is `nothing`.
 3. For each fold, normalise its weight matrix from [`fold_weight_matrix`](@ref) with [`synthetic_asset_weights`](@ref), and collapse the rows `idx` of `rd.iv` and the vector `rd.ivpa` with [`collapse_rate`](@ref), on the rows `idx` of the active mask.
 4. Stack the collapsed `iv` of the folds in fold order, and take `ivpa` from the last fold, as each prediction keeps the adjustment of its last fold.

# Arguments

  - `rd`: The original [`ReturnsResult`](@ref).
  - `predictions`: One [`MultiPeriodPredictionResult`](@ref) for each sub-portfolio.
  - `u`: Sub-portfolio enumeration, an [`AbstractSubPortfolioUniverse`](@ref).
  - `pred1`: The folds of the first sub-portfolio, from [`assert_fold_alignment`](@ref).
  - `alg`: The rule of the panel collapse, the `pcol` field of the meta-optimiser.
  - `iv`: The stacked implied volatilities of the predictions, `observations × sub-portfolios`, or `nothing`.
  - `ivpa`: The adjustments of the predictions, one for each sub-portfolio, or `nothing`.

# Validation

  - Every fold of `pred1` records its rows in `idx`, else `IsNothingError`.

# Returns

  - `(iv, ivpa)`: The implied volatilities and the adjustments of the outer problem.

# Related

  - [`rebuild_returns_result`](@ref)
  - [`rebuild_asset_panel`](@ref)
  - [`collapse_rate`](@ref)
  - [`prepare_outer_rd`](@ref)
"""
function rebuild_fold_rates(rd::ReturnsResult, predictions::VecMPredRes,
                            u::AbstractSubPortfolioUniverse, pred1::VecPredRes,
                            alg::AbstractPanelCollapseAlgorithm, iv, ivpa)
    # A static panel has no active mask, so it collapses as no panel does.
    am = first(panel_moment_masks(rd.pnl))
    #! A fold collapses under `RenormaliseActive()`, so with no active mask its rates already
    #! follow that rule, and they keep their bits.
    if (isnothing(rd.iv) && !isa(rd.ivpa, AbstractVector)) ||
       (isa(alg, RenormaliseActive) && isnothing(am))
        return iv, ivpa
    end
    @argcheck(all(p -> !isnothing(p.idx), pred1),
              IsNothingError("the implied volatilities of a meta-optimiser collapse again for each cross-validation fold, so every fold must record the rows it covers in `idx`. Got idx => nothing. Build the predictions with `cross_val_predict`, which records them."))
    na = size(rd.X, 2)
    rates = map(eachindex(pred1)) do f
        rows = pred1[f].idx
        W = synthetic_asset_weights(fold_weight_matrix(predictions, u, f, na))
        m = isnothing(am) ? nothing : view(am, rows, :)
        return (collapse_rate(isnothing(rd.iv) ? nothing : view(rd.iv, rows, :), W, m, alg),
                collapse_rate(rd.ivpa, W, m, alg))
    end
    iv = isnothing(rd.iv) ? iv : reduce(vcat, first.(rates))
    ivpa = isa(rd.ivpa, AbstractVector) ? last(rates[end]) : ivpa
    return iv, ivpa
end
"""
    rebuild_returns_result(rd, predictions, u, alg)

Build the returns data of the outer problem from the cross-validation predictions of the sub-portfolios.

Column `k` of the result is the out-of-sample prediction of sub-portfolio `k`, and its rows are the rows of the folds, in fold order. `u` is the sub-portfolio enumeration: a [`ClusterUniverse`](@ref) for [`NestedClustered`](@ref) and a [`FullUniverse`](@ref) for [`Stacking`](@ref). It states where the weights of a fold sit on the asset axis.

`u` is positional and has no default. With a full-universe default, a two-argument call still runs. That is correct for [`Stacking`](@ref), but for [`NestedClustered`](@ref) it writes the weights of every cluster to the wrong rows and gives a wrong Asset Panel with no error. `alg` is the rule of the panel collapse, and it has no default for the same reason: the fold-less path reads the rule of the meta-optimiser, and this path must read the same one.

The folds carry no Asset Panel. The method collapses the original `rd.pnl` again for each fold, with the same [`collapse_asset_panel`](@ref) call as [`prepare_outer_rd`](@ref) makes on the fold-less path, and stacks the fold results along the observation axis (see [`rebuild_asset_panel`](@ref)). The stack has the `assets × features × observations` shape of a time-varying panel, and a [`FeatureDistance`](@ref) with its default [`LastRow`](@ref) reads the collapse of the last fold. The inner solves still see the panel of their own cluster. The collapse of the original panel also serves a square panel under [`NestedClustered`](@ref). Its folds see the returns of one cluster each, so their own panels have different feature axes and do not stack.

# Algorithm

 1. Copy the returns `X`, and `B` and `iv` when present, of the first prediction. Wrap its `ivpa` in a vector when present. Each prediction keeps the `ivpa` of its last fold as one number.
 2. Check the folds with [`assert_fold_alignment`](@ref), giving `pred1`.
 3. Append the returns, `iv` and `B` of every other prediction, and push its `ivpa`.
 4. Reshape the returns to `observations × sub-portfolios`, giving `X`.
 5. Check that the folds cover `size(X, 1)` observations, `nobs`.
 6. Build the Asset Panel with [`rebuild_asset_panel`](@ref) under `alg`, giving `pnl`.
 7. Reshape `B` and `iv` to `observations × sub-portfolios`, and name the benchmark columns `_b1`, `_b2`, ….
 8. Collapse `iv` and `ivpa` again under `alg` with [`rebuild_fold_rates`](@ref).
 9. Build the [`ReturnsResult`](@ref), with the asset names `_1`, `_2`, … and the factors and timestamps of the first prediction.

The method reads `predictions` and does not change them, so two calls on one vector give the same result.

# Arguments

  - `rd`: The original [`ReturnsResult`](@ref).
  - `predictions`: One [`MultiPeriodPredictionResult`](@ref) for each sub-portfolio.
  - `u`: Sub-portfolio enumeration, an [`AbstractSubPortfolioUniverse`](@ref).
  - `alg`: The rule of the panel collapse, the `pcol` field of the meta-optimiser.

# Validation

  - The checks of [`assert_fold_alignment`](@ref).
  - The folds of the first sub-portfolio cover as many observations as the stacked returns have rows, else `DimensionMismatch`.
  - The checks of [`rebuild_fold_rates`](@ref).

# Returns

  - The returns data of the outer problem, one synthetic asset for each sub-portfolio.

# Related

  - [`AbstractSubPortfolioUniverse`](@ref)
  - [`NestedClustered`](@ref)
  - [`Stacking`](@ref)
  - [`MultiPeriodPredictionResult`](@ref)
  - [`rebuild_asset_panel`](@ref)
  - [`rebuild_fold_rates`](@ref)
  - [`assert_fold_alignment`](@ref)
  - [`prepare_outer_rd`](@ref)
"""
function rebuild_returns_result(rd::ReturnsResult, predictions::VecMPredRes,
                                u::AbstractSubPortfolioUniverse,
                                alg::AbstractPanelCollapseAlgorithm)
    N = length(predictions)
    nb = rd.nb
    B_flag = !isnothing(rd.B)
    iv_flag = !isnothing(rd.iv)
    ivpa_flag = !isnothing(rd.ivpa)
    rd1 = predictions[1].mrd
    # Copies, not the first prediction's own buffers: the loop below grows these, and
    # appending into `predictions[1].mrd` would leave the predictions mutated — a second
    # call on the same vector would then assemble a result of the wrong height. `ivpa` is
    # per-sub-portfolio rather than per-observation, so it is *wrapped*, not copied: each
    # fold already collapsed it to one number and `MultiPeriodPredictionResult` kept the
    # last fold's, so this builds the length-`N` vector from `N` scalars.
    X = copy(rd1.X)
    B = B_flag ? copy(rd1.B) : nothing
    iv = iv_flag ? copy(rd1.iv) : nothing
    ivpa = ivpa_flag ? [rd1.ivpa] : nothing
    pred1 = assert_fold_alignment(predictions)
    @inbounds for i in 2:N
        rdi = predictions[i].mrd
        append!(X, rdi.X)
        if iv_flag
            append!(iv, rdi.iv)
        end
        if ivpa_flag
            push!(ivpa, rdi.ivpa)
        end
        if B_flag
            append!(B, rdi.B)
        end
    end
    X = reshape(X, :, N)
    # The stacked rows are the fold rows, in fold order. `reshape` above has assumed it
    # since before the feature matrix existed; the recompute below depends on it too.
    # This count is the folds' own, not the model-wide `:T` of any one sub-portfolio.
    nobs = sum(p -> length(p.rd.X), pred1)
    @argcheck(nobs == size(X, 1),
              DimensionMismatch("the stacked sub-portfolio returns must have one row per cross-validated observation, but the folds cover $(nobs) observations and the stacked returns have $(size(X, 1))"))
    pnl = rebuild_asset_panel(rd, predictions, u, pred1, alg)
    if B_flag
        B = reshape(B, :, N)
        nb = ["_b$(i)" for i in 1:N]
    end
    iv = iv_flag ? reshape(iv, :, N) : nothing
    iv, ivpa = rebuild_fold_rates(rd, predictions, u, pred1, alg, iv, ivpa)
    return ReturnsResult(; nx = synthetic_asset_names(N), X = X, nf = rd1.nf, F = rd1.F,
                         nb = nb, B = B, ne = rd1.ne, E = rd1.E, ts = rd1.ts, iv = iv,
                         ivpa = ivpa, pnl = pnl)
end
"""
    sub_portfolio_predictions(::Type{T}, opti, u, rd, cv, ex) where {T}

Cross-validate every sub-portfolio in parallel, over the same returns data.

Every sub-portfolio runs the same cross-validation over the same returns data, which is the condition that [`assert_fold_alignment`](@ref) checks.

# Algorithm

 1. Allocate one slot of type `T` for each of the [`sub_portfolio_count`](@ref) sub-portfolios, giving `predictions`.
 2. For each sub-portfolio `i`, in parallel under `ex`, give it its own scheme with [`sub_portfolio_cv`](@ref) and write the result of [`sub_portfolio_predict`](@ref) to `predictions[i]`.

# Arguments

  - `T`: Element type of the prediction vector. It is [`MultiPeriodPredictionResult`](@ref) on the non-combinatorial path and [`PopulationPredictionResult`](@ref) on the combinatorial one.
  - `opti`: The inner optimiser field of the meta-optimiser.
  - `u`: Sub-portfolio enumeration, an [`AbstractSubPortfolioUniverse`](@ref).
  - `rd`: Returns data.
  - `cv`: Cross-validation scheme.
  - `ex`: FLoops executor that controls parallelism.

# Returns

  - One prediction result for each sub-portfolio.

# Related

  - [`predict_outer_returns`](@ref)
  - [`sub_portfolio_predict`](@ref)
  - [`sub_portfolio_cv`](@ref)
"""
function sub_portfolio_predictions(::Type{T}, opti, u::AbstractSubPortfolioUniverse,
                                   rd::ReturnsResult, cv,
                                   ex::FLoops.Transducers.Executor) where {T}
    predictions = Vector{T}(undef, sub_portfolio_count(u, opti))
    FLoops.@floop ex for i in eachindex(predictions)
        predictions[i] = sub_portfolio_predict(u, opti, i, rd, sub_portfolio_cv(cv), ex)
    end
    return predictions
end
"""
    outer_returns_source(pr::AbstractPriorResult, rd::ReturnsResult,
                         x_src::Option{<:AbstractReturnsSource})
    outer_returns_source(pr::AbstractPriorResult, rd::ReturnsResult, x_src::ExcessSource)

Return the returns on which the outer problem of a meta-optimiser scores its sub-portfolios, in the raw frame of `rd`.

The outer problem reads the raw returns of the sub-portfolios, as a cross-validated prediction reads them, and the readers of the outer optimiser state their own sources. The returns of the Prior Result are in the frame that the prior of the meta-optimiser was fitted in, and the Prior Result records that frame, see [`prior_returns_source`](@ref). When it records `ExcessSource()`, the frame is the excess over the benchmark, so this function adds the benchmark back. The source comes from the Result and not from the estimator, because three paths put a Result in place of the prior estimator: the call with no data on an online fold, a prior step of a [`Pipeline`](@ref), and a Prior Result that the caller computed. A Prior Result that a returns-matrix method of [`prior`](@ref) fitted records no source, so the outer problem reads it as raw.

# Mathematical definition

```math
\\begin{align}
\\mathbf{S} &= \\begin{cases}
\\mathbf{X}_{\\mathcal{P}} & \\text{the prior reads the raw returns}\\,,\\\\
\\mathbf{X}_{\\mathcal{P}} + \\mathbf{B} & \\text{the prior states the Excess Frame}\\,.
\\end{cases}
\\end{align}
```

Where:

  - ``\\mathbf{S}``: Returns that the sub-portfolios are scored on, `observations × assets`.
  - ``\\mathbf{X}_{\\mathcal{P}}``: Returns of the Prior Result, `pr.X`.
  - ``\\mathbf{B}``: Benchmark returns of `rd`. A vector benchmark adds the same value to each asset of an observation.

# Arguments

  - `pr`: The Prior Result of the meta-optimiser.
  - `rd`: The returns data of the meta-optimiser, on the observations of `pr`.
  - `x_src`: The source that `pr` records, see [`prior_returns_source`](@ref).

# Returns

  - The matrix ``\\mathbf{S}`` when `x_src` is [`ExcessSource`](@ref), and `pr` otherwise.

# Related

  - [`predict_outer_returns`](@ref)
  - [`benchmark_relative_returns`](@ref)
"""
function outer_returns_source(pr::AbstractPriorResult, ::ReturnsResult,
                              ::Option{<:AbstractReturnsSource})
    return pr
end
function outer_returns_source(pr::AbstractPriorResult, rd::ReturnsResult, ::ExcessSource)
    return isa(rd.B, VecNum) ? pr.X .+ rd.B : pr.X + rd.B
end
"""
    predict_outer_returns(cv::Nothing, opt, u::AbstractSubPortfolioUniverse, rd::ReturnsResult,
                          pr::AbstractPriorResult, fees::Option{<:Fees}, wi::MatNum,
                          resi::VecOpt)
    predict_outer_returns(cv::OptCVE_Onl, opt, u::AbstractSubPortfolioUniverse,
                          rd::ReturnsResult, pr::AbstractPriorResult,
                          fees::Option{<:Fees}, wi::MatNum, resi::VecOpt)
    predict_outer_returns(cv::CombinatorialCrossValidation, opt,
                          u::AbstractSubPortfolioUniverse, rd::ReturnsResult,
                          pr::AbstractPriorResult, fees::Option{<:Fees}, wi::MatNum,
                          resi::VecOpt)
    predict_outer_returns(cv, opt, u::AbstractSubPortfolioUniverse, rd::Nothing,
                          pr::AbstractPriorResult, fees::Option{<:Fees}, wi::MatNum,
                          resi::VecOpt)

Predict the returns of the sub-portfolios of a meta-optimiser as the [`ReturnsResult`](@ref) of the outer problem.

One module serves every meta-optimiser that owns an outer optimiser. The sub-portfolio enumeration is the only part that changes between them, and it arrives as `u`. [`NestedClustered`](@ref) passes a [`ClusterUniverse`](@ref) and [`Stacking`](@ref) a [`FullUniverse`](@ref). No method reads the type of the meta-optimiser.

The methods dispatch on `cv`, which selects the prediction, so a custom cross-validation scheme is a method on the first argument:

  - Without folds, the column of each sub-portfolio is the net return of its own solve in `resi`, on the Prior Result and the Fees viewed onto it with [`sub_portfolio_view`](@ref).
  - A scheme of [`OptCVE_Onl`](@ref) predicts each sub-portfolio out of sample and stacks the folds with [`rebuild_returns_result`](@ref). An Online Scheme steps each sub-portfolio from fold to fold and does not refit it.
  - A [`CombinatorialCrossValidation`](@ref) does the same, and first the `scorer` of the meta-optimiser selects one path from the population of each sub-portfolio. When `scorer` is `nothing`, [`NearestQuantilePrediction`](@ref) selects it. A sub-portfolio with no path whose every fold solved has no path to select, so its column is `NaN`, as the column of a dropped sub-portfolio is (see [`dropped_sub_portfolios`](@ref)).
  - A solve on a precomputed prior holds no returns data, `rd = nothing`. Every scheme reads the rows of the returns data, so the method on `nothing` raises an [`IsNothingError`](@ref) under any `cv`.

`wi` holds the weights of the inner optimisers alone. A Combination Weight acts at the combination after the outer solve, so no method applies it here (see [`combination_weights`](@ref)).

# Mathematical definition

Without folds:

```math
\\begin{align}
R_{tk} &= \\boldsymbol{x}_t^\\intercal \\mathbf{W}_{\\cdot k}\\,.
\\end{align}
```

Where:

  - ``R_{tk}``: Return of synthetic asset ``k`` at observation ``t``, before Fees.
  - $(math_dict[:x_t_obs])
  - $(math_dict[:W_inner])

With Fees, [`calc_net_returns`](@ref) subtracts the fee of sub-portfolio ``k`` from its column.

# Algorithm

Without folds:

 1. View `rd` onto the observations the Prior Result answers on with [`outer_prior_rows`](@ref). Prepare the returns data of the outer problem from it with [`prepare_outer_rd`](@ref) under the rule `opt.pcol`, giving `nb`, `B`, `iv`, `ivpa`, `pnl` and the buffer `X`.
 2. Take the returns that the sub-portfolios are scored on with [`outer_returns_source`](@ref) under the source that `pr` records, giving `src`. It is the Prior Result, or the returns of the Prior Result with the benchmark added back when `pr` records `x_src = ExcessSource()`.
 3. For each inner result `res` in `resi`, write its net returns with [`calc_net_returns`](@ref) to column `i` of `X`, on `src` and Fees viewed onto sub-portfolio `i`.
 4. Build the [`ReturnsResult`](@ref), with the asset names `_1`, `_2`, … and the factors and timestamps of `rd`. The Exogenous Graphs of `rd` are over the assets, and a synthetic asset is not a node of them, so the result holds no graph. The arm with folds holds none either.

With cross-validation:

 1. Cross-validate every sub-portfolio with [`sub_portfolio_predictions`](@ref) under the scheme `cv`, giving `predictions`.
 2. On the combinatorial path, select one path of each population with `opt.scorer`, or with [`NearestQuantilePrediction`](@ref) when it is `nothing`. Take the first path of a population for which [`member_solved`](@ref) holds of no path.
 3. Stack the predictions with [`rebuild_returns_result`](@ref) under the rule `opt.pcol`.
 4. On the combinatorial path, set the column of each population with no solved path to `NaN`.

# Arguments

  - `cv`: The cross-validation scheme of the meta-optimiser, or `nothing`.
  - `opt`: The meta-optimiser. Every method reads its `pcol` field, the rule of the panel collapse. The method without folds also reads the source of its prior estimator `pe`. The cross-validated methods read its `opti` and `ex` fields, and the combinatorial method reads its `scorer` field.
  - `u`: Sub-portfolio enumeration.
  - `rd`: Returns data, or `nothing` when the solve holds none.
  - `pr`: Prior Result over the whole universe.
  - `fees`: Fees over the whole universe.
  - `wi`: Inner weights, `assets × sub-portfolios`.
  - `resi`: The results of the inner optimisations.

# Returns

  - The [`ReturnsResult`](@ref) of the outer problem, one synthetic asset for each sub-portfolio.

# Related

  - [`AbstractSubPortfolioUniverse`](@ref)
  - [`prepare_outer_rd`](@ref)
  - [`rebuild_returns_result`](@ref)
  - [`sub_portfolio_predictions`](@ref)
  - [`NestedClustered`](@ref)
  - [`Stacking`](@ref)
"""
function predict_outer_returns(::Nothing, opt, u::AbstractSubPortfolioUniverse,
                               rd::ReturnsResult, pr::AbstractPriorResult,
                               fees::Option{<:Fees}, wi::MatNum, resi::VecOpt)
    rd = outer_prior_rows(rd, pr)
    nb, B, iv, ivpa, pnl, X = prepare_outer_rd(rd, wi, opt.pcol)
    src = outer_returns_source(pr, rd, prior_returns_source(pr))
    for (i, res) in enumerate(resi)
        X[:, i] = calc_net_returns(res, sub_portfolio_view(u, src, i),
                                   sub_portfolio_view(u, fees, i))
    end
    # The Exogenous Graphs are over the assets, and a synthetic asset is not a node of them,
    # so the outer returns hold none, as the arm with folds holds none.
    return ReturnsResult(; nx = synthetic_asset_names(size(wi, 2)), X = X, nf = rd.nf,
                         F = rd.F, nb = nb, B = B, ne = rd.ne, E = rd.E, ts = rd.ts,
                         iv = iv, ivpa = ivpa, pnl = pnl)
end
function predict_outer_returns(cv::OptCVE_Onl, opt, u::AbstractSubPortfolioUniverse,
                               rd::ReturnsResult, ::AbstractPriorResult, ::Option{<:Fees},
                               ::MatNum, ::VecOpt)
    predictions = sub_portfolio_predictions(MultiPeriodPredictionResult, opt.opti, u, rd,
                                            cv, opt.ex)
    return rebuild_returns_result(rd, predictions, u, opt.pcol)
end
function predict_outer_returns(cv::CombinatorialCrossValidation, opt,
                               u::AbstractSubPortfolioUniverse, rd::ReturnsResult,
                               ::AbstractPriorResult, ::Option{<:Fees}, ::MatNum, ::VecOpt)
    predictions = sub_portfolio_predictions(PopulationPredictionResult, opt.opti, u, rd, cv,
                                            opt.ex)
    scorer = isnothing(opt.scorer) ? NearestQuantilePrediction() : opt.scorer
    solved = [any(member_solved, prediction.pred) for prediction in predictions]
    paths = [solved[i] ? scorer(predictions[i]) : first(predictions[i].pred)
             for i in eachindex(predictions)]
    rdo = rebuild_returns_result(rd, paths, u, opt.pcol)
    rdo.X[:, .!solved] .= NaN
    return rdo
end
function predict_outer_returns(::Any, ::Any, ::AbstractSubPortfolioUniverse, ::Nothing,
                               ::AbstractPriorResult, ::Option{<:Fees}, ::MatNum, ::VecOpt)
    return throw(IsNothingError("the outer problem of a meta-optimiser reads the rows of the returns data, and the solve holds none (`rd = nothing`), as a solve on a precomputed prior does. Pass the returns data to `optimise(opt, rd)`."))
end
"""
    assert_meta_scorer(cv::Option{<:OptCVE_Onl},
                       scorer::Option{<:PredictionCrossValScorer})

Refuse a `scorer` that the cross-validation scheme of a meta-optimiser never reads.

[`predict_outer_returns`](@ref) reads the scorer on the combinatorial path alone, where it selects one path from the population of each sub-portfolio. Under any other scheme, and with no scheme, a scorer has no effect. So the constructors of [`NestedClustered`](@ref) and [`Stacking`](@ref) refuse it, and the user learns at construction that the configuration does nothing.

# Validation

  - `isnothing(scorer) || isa(cv, CombinatorialCrossValidation)`. The function throws an `ArgumentError` otherwise.

# Arguments

  - `cv`: The `cv` field of the meta-optimiser.
  - `scorer`: The `scorer` field of the meta-optimiser.

# Returns

  - `nothing`.

# Related

  - [`NestedClustered`](@ref)
  - [`Stacking`](@ref)
  - [`predict_outer_returns`](@ref)
  - [`PredictionCrossValScorer`](@ref)
"""
function assert_meta_scorer(cv::Option{<:OptCVE_Onl},
                            scorer::Option{<:PredictionCrossValScorer})::Nothing
    @argcheck(isnothing(scorer) || isa(cv, CombinatorialCrossValidation),
              ArgumentError("`scorer` selects one path of a combinatorial cross-validation, so it needs `cv::CombinatorialCrossValidation`, got `cv::$(nameof(typeof(cv)))`. Set `scorer = nothing`, or use a `CombinatorialCrossValidation`."))
    return nothing
end
public AbstractSubPortfolioUniverse, sub_portfolio_count, sub_portfolio_predict,
       sub_portfolio_view, fold_weight_matrix
