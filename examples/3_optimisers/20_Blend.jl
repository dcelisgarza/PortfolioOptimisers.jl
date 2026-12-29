#=
```@meta
Description = "Blend in PortfolioOptimisers.jl: the weighted mean of the weights of several portfolios, of the kept candidates of a hyperparameter search, and its online step."
```

# [Blend](@id example-blend)

[`Stacking`](@ref) chooses the weight of each inner portfolio by solving an outer problem over
the returns of the portfolios. [`Blend`](@ref) chooses none. It fits its members, reads their
target weights, and takes their weighted mean under member weights, `scale`, that you fix
beforehand. It fits no prior and solves no outer problem, so it costs one fit for each member
and nothing more.

This page shows four uses.

  - A [`Blend`](@ref) of optimisation estimators, and of optimisation Results.
  - A [`Blend`](@ref) of the kept candidates of a hyperparameter search, with a rule that turns
    their ranks or scores into the member weights.
  - A [`Blend`](@ref) of the predictions that the search kept.
  - The online step, where the members fold the rows that arrive one batch at a time.

!!! tip "When to reach for this"
    Reach for a [`Blend`](@ref) when you hold several portfolios that you trust about equally,
    and you do not trust an outer optimiser to weigh them. The gap between the best scores of
    a search is often inside the noise of its folds, so the mean of the best few candidates
    can be steadier than the one that ranks first. If you want the data to choose the weights
    of the portfolios, use [`Stacking`](@ref).
=#

using PortfolioOptimisers, PrettyTables

resfmt = (v, i, j) -> begin
    if j == 1
        return v
    else
        return isa(v, Number) ? "$(round(v*100, digits=3)) %" : v
    end
end;

#=
## 1. Data and members

We use one year of daily prices for twenty S&P 500 stocks. The members are a minimum-variance
[`MeanRisk`](@ref), an [`InverseVolatility`](@ref) and an [`EqualWeighted`](@ref) portfolio.
=#

using CSV, TimeSeries, DataFrames, Clarabel

X = TimeArray(CSV.File(joinpath(@__DIR__, "..", "SP500.csv.gz")); timestamp = :Date)[(end - 252):end]
rd = prices_to_returns(X)

slv = Solver(; name = :clarabel1, solver = Clarabel.Optimizer,
             settings = Dict("verbose" => false),
             check_sol = (; allow_local = true, allow_almost = true))

mr = MeanRisk(; obj = MinimumRisk(), opt = JuMPOptimiser(; slv = slv))
iv = InverseVolatility()
ew = EqualWeighted()

#=
## 2. A blend of optimisers

A member is an optimisation estimator, an optimisation Result, a [`Pipeline`](@ref) or a
[`PipelineResult`](@ref), a finite allocation Result, or a [`TimeDependent`](@ref) schedule of
optimisers. The docstring of [`Blend`](@ref) holds the table of member kinds.

With no `scale`, the mean is the equal mean. [`optimise`](@ref) fits each member on the returns
that it receives, and returns a [`BlendResult`](@ref). Its field `wi` holds the weight of each
member on the assets of the call, one column for each member. Its field `scale` holds the
coefficient of each member in the mean, which sum to one.
=#

bl = Blend(; members = [mr, iv, ew])
res_bl = optimise(bl, rd)

pretty_table(DataFrame(; assets = rd.nx, MinVar = res_bl.wi[:, 1], InvVol = res_bl.wi[:, 2],
                       EqualW = res_bl.wi[:, 3], Blend = res_bl.w); formatters = [resfmt])

#=
The first property is that the weights of the blend are the mean of the weights of the members.
The check fails when the blend stops averaging.
=#

res_mr = optimise(mr, rd)
res_iv = optimise(iv, rd)
res_ew = optimise(ew, rd)
@assert res_bl.w ≈ (res_mr.w + res_iv.w + res_ew.w) / 3

#=
Only the ratios between the entries of `scale` matter. The coefficients of the members that the
mean reads sum to one. A member with a zero entry is not fitted, so a grid search over `scale`
can turn a member off.
=#

bl2 = Blend(; members = [mr, iv, ew], scale = [2, 1, 0])
res_bl2 = optimise(bl2, rd)
@assert res_bl2.w ≈ (2 * res_mr.w + res_iv.w) / 3
@assert isnothing(res_bl2.res[3])
res_bl2.scale

#=
### 2.1 Results as members

A member that is already a Result is read as it is. The `Blend` refits nothing, so it reads the
weights of the Result by position, and the Result must hold one weight for each asset of the
call. This blends portfolios that you fitted somewhere else.
=#

bl_res = Blend(; members = [res_mr, res_iv])
@assert optimise(bl_res, rd).w ≈ (res_mr.w + res_iv.w) / 2

#=
### 2.2 Compared with stacking

A [`Stacking`](@ref) of the same members solves an outer minimum-variance problem over their
returns, so its weights follow the data. The blend weights follow the `scale` that you set. With
a minimum-variance outer problem, the stack puts all its weight on the member of lowest
variance, as the [meta-optimiser example](@ref example-meta-optimisers) shows. The blend keeps
every member in the portfolio.
=#

res_stk = optimise(Stacking(; opti = [mr, iv, ew],
                            opto = MeanRisk(; opt = JuMPOptimiser(; slv = slv))), rd)
pretty_table(DataFrame(; assets = rd.nx, Stacking = res_stk.w, Blend = res_bl.w);
             formatters = [resfmt])

#=
## 3. A blend of the candidates of a search

[`search_cross_validation`](@ref) scores each candidate on the folds and keeps the best
`n_best` of them, in rank order. Section 2.1 of the
[hyperparameter tuning example](@ref example-hyperparameter-tuning) describes the result. The
search fits no candidate on the whole sample. `Blend(res; v, ranks, scale, pred)` takes the
kept candidates as its members, and reads the member weights from their ranks or their
scores. Keywords of the `Blend` constructor, such as `wb` or `fees`, pass through it.

We tune the ridge penalty of the minimum-variance portfolio, and keep the four best of seven
values.
=#

mrl2 = MeanRisk(; obj = MinimumRisk(),
                opt = JuMPOptimiser(; slv = slv, l2 = L2Regularisation()))
gs = GridSearchCrossValidation(["opt.l2.val" => [1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2, 1e-1]];
                               cv = KFold(; n_folds = 4), r = ConditionalValueatRisk(),
                               n_best = 4)
res_gs = search_cross_validation(mrl2, gs, rd)

pretty_table(DataFrame("Rank" => eachindex(res_gs.ranked), "Column" => res_gs.rank_idx,
                       "Mean score" => res_gs.rank_scores))

#=
The default is the equal mean of the kept candidates. A rule of
[`AbstractCandidateWeightAlgorithm`](@ref) in `scale` gives member weights that depend on
the ranks or on the scores. The rule runs once, when the constructor builds the `Blend`, and the
`scale` field holds the vector that it gives. The weight of a candidate is then fixed, as the weight of every member of a
[`Blend`](@ref) is.

  - [`InverseRankWeight`](@ref) gives the candidate of rank ``r`` the weight ``1 / r``.
  - [`LinearRankWeight`](@ref) gives it ``n - r + 1``, for ``n`` candidates.
  - [`ExponentialScoreWeight`](@ref)`(; eta)` gives it ``\exp(\eta (s_r - \max_j s_j))``, for the score
    ``s_r``. A larger `eta` concentrates the weight on the best score.
  - [`ProportionalScoreWeight`](@ref) gives it the score itself, so every score must be positive.
    Scores of a risk measure are negative, so this rule refuses them.

We print the member weights that each rule gives the four kept candidates.
=#

rules = ["equal" => nothing, "InverseRankWeight" => InverseRankWeight(),
         "LinearRankWeight" => LinearRankWeight(),
         "ExponentialScoreWeight" => ExponentialScoreWeight(; eta = 1e3)]
blends = [Blend(res_gs; scale = r) for (_, r) in rules]

pretty_table(DataFrame("Rank" => eachindex(res_gs.ranked),
                       [name => if isnothing(bl_k.scale)
                            fill(1, length(res_gs.ranked))
                        else
                            collect(bl_k.scale)
                        end for ((name, _), bl_k) in zip(rules, blends)]...))

#=
The blend of the candidates is the weighted mean of the weights that each candidate gives on
the data of the call. The check rebuilds that mean by hand from the `ranked` field of the
search, with the linear rank weights ``4, 3, 2, 1``.
=#

bl_lin = Blend(res_gs; scale = LinearRankWeight())
res_lin = optimise(bl_lin, rd)
w_hand = sum(k -> (5 - k) * optimise(res_gs.ranked[k], rd).w, 1:4) / 10
@assert res_lin.w ≈ w_hand

#=
`ranks` keeps a part of the ranking, such as `ranks = 1:2` for the two best candidates. A search
under [`EachValue`](@ref) keeps one ranking for each risk measure or each scorer, and `v` names
one of them. The members of the blend are the candidates of those ranks.
=#

bl_top2 = Blend(res_gs; ranks = 1:2)
@assert length(bl_top2.members) == 2
@assert optimise(bl_top2, rd).w ≈
        (optimise(res_gs.ranked[1], rd).w + optimise(res_gs.ranked[2], rd).w) / 2

pretty_table(DataFrame(; assets = rd.nx, Best = optimise(res_gs.ranked[1], rd).w,
                       Top2 = optimise(bl_top2, rd).w, Linear = res_lin.w);
             formatters = [resfmt])

#=
### 3.1 A blend of the kept predictions

`pred = true` takes the cross-validation predictions that the search kept as the members, in
place of the configurations. The search keeps predictions when `rank_prediction = true`. Here
[`predict`](@ref) of the blend blends the predictions fold by fold into one backtest. The members
of one blend are all predictions or none is.
=#

gs_pred = GridSearchCrossValidation(["opt.l2.val" => [1e-4, 1e-3, 1e-2, 1e-1]];
                                    cv = KFold(; n_folds = 4), r = ConditionalValueatRisk(),
                                    n_best = 2, rank_prediction = true)
res_pred = search_cross_validation(mrl2, gs_pred, rd)
bl_pred = Blend(res_pred; pred = true)
pp = predict(bl_pred, rd)

#=
Each fold of the blended prediction holds the mean of the weights that the members gave in
that fold.
=#

@assert length(pp.pred) == length(res_pred.rank_predictions[1].pred)
@assert pp.pred[1].res.w ≈
        (res_pred.rank_predictions[1].pred[1].res.w +
         res_pred.rank_predictions[2].pred[1].res.w) / 2

#=
## 4. The online step

An online run folds the rows that arrive, one batch at a time, instead of refitting on the whole
history. [`partial_fit!`](@ref) of a [`Blend`](@ref) steps each member by its own rule, and
`optimise(blend)` with no returns reads out the blend of the members as they stand. The blend
keeps the rows that it folds. Its result is the batch blend of the results of the members. When
the step of each member gives the batch fit of that member over the rows it folded, as the steps
of the two members below do, the result equals the batch blend of the same members over every
row folded so far.

We fold the first 150 rows, then 50 more, and compare with the batch blend over the 200 rows.
=#

function rows(r)
    return ReturnsResult(; nx = rd.nx, X = rd.X[r, :], ts = rd.ts[r])
end

bl_on = Blend(; members = [iv, ew], scale = [2, 1])
on = partial_fit!(bl_on, rows(1:150))
on = partial_fit!(on, rows(151:200))
@assert optimise(on).w ≈ optimise(bl_on, rows(1:200)).w

#=
`Online(blend; max_history)` declares the refit of the whole blend instead. It keeps one buffer
of the returns, capped at `max_history` rows, and no member steps. The result is `optimise(blend,
rows)` over the buffer, so the cap gives a rolling window, and a schedule on the members passes
where the first form refuses it. The declaration is a step of a [`Pipeline`](@ref), and an Online
Scheme such as [`OnlineIndexWalkForward`](@ref) resolves it in its warm-up. The batch
walk-forward over the same window refits the blend on each fold, and a buffer capped at the
window gives the same weights.
=#

members = [mr, iv]
batch = cross_val_predict(Blend(; members = members), rd, IndexWalkForward(100, 40))
rolling = cross_val_predict(Pipeline(;
                                     steps = [Online(Blend(; members = members);
                                                     max_history = 100)]), rd,
                            OnlineIndexWalkForward(100, 40))
@assert length(batch.pred) == length(rolling.pred) > 1
@assert all(isapprox(b.res.w, r.res.w; atol = 1e-6)
            for (b, r) in zip(batch.pred, rolling.pred))

#=
Each fold of the online run holds the same blend as the batch fold, and the online run folds
only the new rows of each fold into its buffer. The [online walk-forward user
guide](@ref user-guide-the-online-walk-forward) shows the scheme, and the first form runs under
it as well, with each member updating by its own rule.

## 5. Summary

  - [`Blend`](@ref) takes the weighted mean of the weights of its members under member
    weights that you fix. It fits no prior and solves no outer problem.
  - A member is an estimator, a Result, a pipeline or a prediction. A zero entry of `scale`
    turns a member off, and it is then not fitted.
  - `Blend(res; scale)` takes the kept candidates of a search as its members, and turns their
    ranks or their scores into the member weights with
    [`InverseRankWeight`](@ref), [`LinearRankWeight`](@ref), [`ExponentialScoreWeight`](@ref)
    or [`ProportionalScoreWeight`](@ref).
  - `partial_fit!` steps the members, and `Online(blend; max_history)` refits the whole blend on
    a rolling buffer. The refit gives the batch blend of the rows in the buffer, and the step
    gives it when each member steps to its own batch fit.
=#
