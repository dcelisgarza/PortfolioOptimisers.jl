#=
```@meta
Description = "The optimiser families of PortfolioOptimisers.jl with one minimal call each: mean-risk, risk budgeting, hierarchical, near-optimal centering, naive and meta."
```

# [Optimisers](@id user-guide-optimisers)

This page makes one call from each family of optimisers. Every optimiser takes the same call,
`optimise(estimator)`, or `optimise(estimator, rd)` for the naive optimisers and the
meta-optimisers. The result holds the asset weights in its field `w`. For the objectives, the risk
measures and the variants of each family, follow the links into the
[optimiser examples](@ref example-meanrisk-objectives).

We compute one empirical prior and give it to every JuMP, clustering and meta-optimiser. The naive
optimisers take the returns directly.
=#

using PortfolioOptimisers, CSV, TimeSeries, DataFrames, PrettyTables, Clarabel, StatsPlots

resfmt = (v, i, j) -> begin
    return if j == 1
        v
    else
        isa(v, AbstractFloat) ? "$(round(v*100, digits=3)) %" : v
    end
end;

X = TimeArray(CSV.File(joinpath(@__DIR__, "../examples/SP500.csv.gz")); timestamp = :Date)[(end - 252):end]
rd = prices_to_returns(X)
pr = prior(EmpiricalPrior(), rd)

#=
Every JuMP optimiser below uses this solver. After each solve, the optimiser passes the solver's
`check_sol` field to JuMP's `assert_is_solved_and_feasible`, which decides which solver statuses
count as a solution. The default, `(;)`, accepts `OPTIMAL` or `LOCALLY_SOLVED` at a
`FEASIBLE_POINT`. If the solver marks its solution as approximate, the check fails, and the
optimiser tries the next solver in its list.

`allow_almost = true` also accepts the `ALMOST_*` statuses. We set it, because a conic solver that
stops at its tolerance on a well-posed portfolio problem still returns usable weights.
`allow_local = true` is JuMP's default, so it changes nothing here. To accept only `OPTIMAL`, set
`allow_local = false`.
=#

slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
             settings = Dict("verbose" => false),
             check_sol = (; allow_local = true, allow_almost = true))

#=
## 1. Naive optimisers

A naive optimiser uses a fixed rule and no solver. [`InverseVolatility`](@ref) weights each asset
by the reciprocal of its volatility. [`EqualWeighted`](@ref) gives each asset the same weight.
[`RandomWeighted`](@ref) draws the weights from a Dirichlet distribution. They take the
[`ReturnsResult`](@ref) directly. [`OnlinePortfolioSelection`](@ref) is also a naive optimiser. It
moves its allocation after each period by a rule of its own, and it has its own page,
[Online portfolio selection](@ref user-guide-online-portfolio-selection).
=#

res_iv = optimise(InverseVolatility(), rd)
res_ew = optimise(EqualWeighted(), rd)

#=
## 2. JuMP optimisers and `MeanRisk`

A JuMP optimiser solves a mathematical program, and it accepts more constraints and objectives
than the other families. It needs a [`JuMPOptimiser`](@ref) that holds the prior and a
[`Solver`](@ref). [Clarabel](https://clarabel.org/stable/) suits a problem with no
integer variables. The most used JuMP optimiser is [`MeanRisk`](@ref), and its
default objective is [`MinimumRisk`](@ref).
=#

res_mr = optimise(MeanRisk(; obj = MinimumRisk(),
                           opt = JuMPOptimiser(; pe = pr, slv = slv)))

#=
`MeanRisk` also takes the objectives [`MaximumUtility`](@ref), [`MaximumRatio`](@ref) and
[`MaximumReturn`](@ref), and it computes efficient frontiers. See
[MeanRisk Objectives](@ref example-meanrisk-objectives) and
[Efficient Frontier](@ref example-efficient-frontier).

The risk measure is the `r` field of `MeanRisk` and of the clustering optimisers below, and its
default is [`Variance`](@ref). The measure sets the kind of risk that the optimiser penalises.
[`Variance`](@ref) penalises the spread of the returns, [`ConditionalValueatRisk`](@ref) the left
tail, [`MaximumDrawdown`](@ref) the largest fall from a peak, and [`OrderedWeightsArray`](@ref) a
weighted sum of the sorted returns. [Risk measures](@ref user-guide-risk-measures) lists every measure with
its alias, what it penalises and the optimisers that accept it. You can also put several measures
in one objective. See
[Multiple Risk Measures](@ref example-multiple-risk-measures).

The return is the `ret` field of [`JuMPOptimiser`](@ref), an [`ArithmeticReturn`](@ref) by
default. Like `r`, it takes one term or a vector of terms. The optimiser multiplies each term by
its scale and adds the terms into one return expression. Each term has its own
[`JuMPReturnsSettings`](@ref), which set its scale, its lower bound, and whether it enters the
sum. So a term can bound the portfolio's return and add nothing to the objective. With this you
can measure how much of one return you give up to keep another above a floor
([ℓ1 uncertainty sets](@ref example-l1-uncertainty-sets-the-quintile-and-1-n-portfolios)).

To measure the drawdowns of a portfolio without optimising them, call [`drawdowns`](@ref) on its
returns after the optimisation. See
[Performance Attribution](@ref example-performance-attribution-and-post-optimisation-diagnostics).

The other JuMP optimisers take the same `opt = JuMPOptimiser(...)` keyword:

  - [`RiskBudgeting`](@ref) and [`RelaxedRiskBudgeting`](@ref) give each asset, or each factor, a
    target share of the risk. See [Risk Budgeting](@ref example-risk-budgeting).
  - [`NearOptimalCentring`](@ref) returns the centre of the set of portfolios whose return and
    risk are close to those of the optimal portfolio. See
    [Near Optimal Centering](@ref example-near-optimal-centering).

We run risk budgeting with its default budget, which gives every asset the same share of the risk.
=#

res_rb = optimise(RiskBudgeting(; opt = JuMPOptimiser(; pe = pr, slv = slv)))

#=
The default formulation, [`LogRiskBudgeting`](@ref), needs the sign of each weight before the
solve, and by default it holds every asset long. [`MixedIntegerRiskBudgeting`](@ref), another
formulation of [`AssetRiskBudgeting`](@ref), finds the signs with binary variables, so it needs a
mixed-integer conic solver. Its field `held_side` sets how the build finds the sides that a constraint closes. The
default, [`WeightBoundsHeldSide`](@ref), reads the weight bounds alone, and
[`LinearRelaxationHeldSide`](@ref) also solves linear programmes in the build. Both give the same
optimum. The [risk budgeting example](@ref example-risk-budgeting) builds a long-short portfolio
with each.
=#

@assert MixedIntegerRiskBudgeting().held_side isa WeightBoundsHeldSide

#=
### Which risk measures each optimiser family accepts

The family of an optimiser sets the risk measures that it accepts. Every JuMP optimiser with an
`r` field accepts the same [`AbstractRiskMeasure`](@ref)s. [`RelaxedRiskBudgeting`](@ref) has no `r`
field. The clustering optimisers accept those measures and also the measures that only a
clustering optimiser can use. You can ask with [`supports_risk_measure`](@ref) and
[`supported_risk_measures`](@ref):

```julia
supports_risk_measure(MeanRisk, ConditionalValueatRisk)
supported_risk_measures(HierarchicalRiskParity)
```

The first call returns `true`, and the second returns `AbstractOptimisationRiskMeasure`. For a
meta-optimiser, `NestedClustered`, `Stacking` or `SubsetResampling`, the answer depends on
the optimisers that it holds. The [risk measures](@ref user-guide-risk-measures) page shows every measure
against these classes.

## 3. Clustering optimisers

A clustering optimiser builds the weights from a hierarchy of the assets and not from one
program. It takes a [`HierarchicalOptimiser`](@ref) that holds the prior, and a clustering of the
assets. The clustering sits in the seriation of [`HierarchicalRiskParity`](@ref) (HRP), the best
known, and in the `cle` field of [`HierarchicalEqualRiskContribution`](@ref).
[`SchurComplementHierarchicalRiskParity`](@ref) is in the same family. See
[Clustering Optimisers](@ref example-clustering-optimisers).
=#

clr = clusterise(ClustersEstimator(), pr.X)
hopt = HierarchicalOptimiser(; pe = pr)
res_hrp = optimise(HierarchicalRiskParity(; opt = hopt,
                                          ser = HierarchicalSeriation(; cle = clr),
                                          r = Variance()))

#=
### 3.1 Clustering on something other than the returns

`clusterise(ClustersEstimator(), pr.X)` computes its distance from the correlation of the returns,
so the hierarchy shows only the structure that the returns contain. A [`FeatureDistance`](@ref) in
the estimator's `de` field clusters the assets on a matrix of features instead. A feature can be a
sector or a country, a profile of factor loadings, or any other quantity you have for each asset.
That matrix comes from an [`AssetPanel`](@ref). [`panel_input`](@ref) turns keys of a
[`UniverseSets`](@ref) into the fields of the panel, and [`asset_panel`](@ref) builds the panel.
The panel goes on the returns, next to `X`, and not on the estimator.

We label each asset with its sector and with where most of its revenue comes from, and we cluster
the assets on those two labels.
=#

sector = Dict("AAPL" => "Tech", "AMD" => "Tech", "MSFT" => "Tech", "BAC" => "Financials",
              "JPM" => "Financials", "CVX" => "Energy", "XOM" => "Energy",
              "RRC" => "Energy", "GE" => "Industrials", "BBY" => "Discretionary",
              "HD" => "Discretionary", "KO" => "Staples", "PEP" => "Staples",
              "PG" => "Staples", "WMT" => "Staples", "JNJ" => "Health", "LLY" => "Health",
              "MRK" => "Health", "PFE" => "Health", "UNH" => "Health")
revenue = Dict("AAPL" => "Global", "AMD" => "Global", "MSFT" => "Global",
               "BAC" => "Domestic", "JPM" => "Global", "CVX" => "Global", "XOM" => "Global",
               "RRC" => "Domestic", "GE" => "Global", "BBY" => "Domestic",
               "HD" => "Domestic", "KO" => "Global", "PEP" => "Global", "PG" => "Global",
               "WMT" => "Domestic", "JNJ" => "Global", "LLY" => "Global", "MRK" => "Global",
               "PFE" => "Global", "UNH" => "Domestic")

sets_z = UniverseSets(; xkey = "nx",
                      dict = Dict("nx" => rd.nx, "nx_sector" => [sector[a] for a in rd.nx],
                                  "nx_revenue" => [revenue[a] for a in rd.nx]))
vals_z = ["nx_sector", "nx_revenue"]
rd_z = ReturnsResult(; nx = rd.nx, X = rd.X, ts = rd.ts,
                     pnl = asset_panel(panel_input(sets_z, vals_z)))

res_hrp_z = optimise(HierarchicalRiskParity(; opt = HierarchicalOptimiser(; pe = pr),
                                            ser = HierarchicalSeriation(;
                                                                        cle = ClustersEstimator(;
                                                                                                de = FeatureDistance())),
                                            r = Variance()), rd_z)

#=
The `ape` field of [`FeatureDistance`](@ref) sets where the panel comes from. With `nothing`, it
reads the panel on the [`ReturnsResult`](@ref). With [`RegressionPanel`](@ref) or
[`PhylogenyPanel`](@ref), it builds a panel when it runs, from the prior and the returns that it
receives.

The two choices give different panels only when the optimiser runs on part of the data, inside a
cross-validation fold or inside a subproblem of a meta-optimiser. There the optimiser takes the part
of a stored panel that the fold uses. A panel estimator instead fits a new panel on the returns of
the fold. For a fixed label, such as a sector, the two give the same panel. For a panel estimated
from the returns, they give different panels. A panel estimator is also the only way to use a
feature that changes with time on every fold, because it fits the feature on the rows of the fold.

See
[Feature Matrices as a Distance Source](@ref example-feature-matrices-as-a-distance-source)
for the panel estimators, the features that change with time, and a comparison over a walk-forward.

### 3.2 Clustering on a graph of relations

A relation between firms, such as a supplier and its customer, is a graph and not a label. An
[`ExogenousGraph`](@ref) holds a directed, weighted graph over named nodes, and a node can be an
asset or an entity that is not an asset, such as an industry. An edge from `A` to `B` states that
`A` depends on `B`. The returns data holds the graphs by name, in its fields `ng` and `G`, and
each consumer reads the graph in force at the last row of its window. An
[`ExogenousGraphSeries`](@ref) holds a graph that changes over time.

[`WalkDistance`](@ref) measures how much two assets share their direct and indirect dependencies,
from the walks of one and two hops in the graph. It goes in the `de` field of the clustering, as
the feature distance does. An asset with no edge along the walk has no profile, and the fit gives
it a zero weight, so we link each asset to its sector and add a few links of supply.
=#

edges_g = vcat([(a, sector[a], 1.0) for a in rd.nx],
               [("BBY", "AAPL", 0.5), ("MSFT", "AMD", 0.3), ("WMT", "PG", 0.3),
                ("WMT", "KO", 0.2), ("UNH", "PFE", 0.2)])
rd_g = ReturnsResult(; nx = rd.nx, X = rd.X, ts = rd.ts, ng = ["supply"],
                     G = [ExogenousGraph(; edges = edges_g)])

res_hrp_g = optimise(HierarchicalRiskParity(; opt = HierarchicalOptimiser(; pe = pr),
                                            ser = HierarchicalSeriation(;
                                                                        cle = ClustersEstimator(;
                                                                                                de = WalkDistance(;
                                                                                                                  ng = "supply"))),
                                            r = Variance()), rd_g)
@assert sum(res_hrp_g.w) ≈ 1 && all(>(0), res_hrp_g.w)

#=
The same distance works in [`HierarchicalEqualRiskContribution`](@ref),
[`SchurComplementHierarchicalRiskParity`](@ref) and [`NestedClustered`](@ref).
[`graph_union`](@ref) and [`GraphUnion`](@ref) join several graphs, such as a supply graph and a
credit graph, so that a path can change relation on its way. [`BlendDistance`](@ref) joins the
walk distance with the distance of the returns, and [`PrecomputedDistance`](@ref) gives the
clustering a distance matrix that you measured elsewhere. [`ExogenousNetwork`](@ref) reads a graph
as the network of the phylogeny and centrality constraints. See
[Exogenous graphs](@ref example-exogenous-graphs) for each of these.

### 3.3 The order, the linkage and the number of clusters

Three settings of a clustering optimiser change its weights without changing its family.

The `ser` field of HRP and SCHRP holds the seriation that orders the assets for the bisection.
[`HierarchicalSeriation`](@ref) reads the leaf order of a dendrogram, [`SpectralSeriation`](@ref)
orders the assets with no tree, and a [`FixedSeriationResult`](@ref) is an order that you state.
A seriation estimator reads the returns of the prior, which the prior result in `hopt` holds, so
the call takes no returns.
=#

res_spec = optimise(HierarchicalRiskParity(; opt = hopt, ser = SpectralSeriation(),
                                           r = Variance()))
res_fixed = optimise(HierarchicalRiskParity(; opt = hopt,
                                            ser = FixedSeriationResult(;
                                                                       order = res_spec.ser.order),
                                            r = Variance()))
@assert isperm(res_spec.ser.order) && res_fixed.w == res_spec.w

#=
The `linkage` of a [`HierarchicalClusteringAlgorithm`](@ref) names how the tree merges clusters.
[`WeightedLinkage`](@ref) gives a tree with no inversion, as [`WardLinkage`](@ref) does.
[`CentroidLinkage`](@ref) and [`MedianLinkage`](@ref) can give a tree with an inversion, a merge
that sits lower than a merge below it. [`cut_dendrogram`](@ref) cuts such a tree into exactly `k`
clusters, where `Clustering.cutree` can throw a `BoundsError`.

The `max_k` field of [`OptimalNumberClusters`](@ref) is the largest number of clusters that the
search considers. It takes an integer, or a function of the number of assets, so the ceiling follows
the universe. The default is [`SquareRootClusterCeiling`](@ref). [`SecondOrderDifference`](@ref) takes `central`, which names the centre count of
each second-order difference instead of the smallest.
=#

clr_centroid = clusterise(ClustersEstimator(;
                                            alg = HierarchicalClusteringAlgorithm(;
                                                                                  linkage = CentroidLinkage()),
                                            onc = OptimalNumberClusters(;
                                                                        max_k = n -> n ÷ 2,
                                                                        k = SecondOrderDifference(;
                                                                                                  central = true))),
                          pr.X)
@assert length(unique(cut_dendrogram(clr_centroid.res, clr_centroid.k))) == clr_centroid.k
@assert clr_centroid.k <= size(pr.X, 2) ÷ 2

#=
See [Clustering Optimisers](@ref example-clustering-optimisers) for the weights under each order, a
count of the inversions of each linkage, the memory of a spectral order in a walk-forward, and the
number of clusters under each ceiling.

## 4. Meta-optimisers

A meta-optimiser combines other optimisers. [`NestedClustered`](@ref) (NCO) runs an inner
optimiser inside each cluster, and an outer optimiser across the portfolios of the clusters.
[`Stacking`](@ref) runs several inner optimisers and combines their weights with an outer
optimiser. [`SubsetResampling`](@ref) runs one optimiser on random subsets of the assets and
combines the weights. See [Meta Optimisers](@ref example-meta-optimisers).

In the call below, the inner optimiser holds the computed prior `pr`, and the outer one must not.
The outer problem has one asset for each cluster, so the outer optimiser computes its own prior.
=#

res_nco = optimise(NestedClustered(; pe = pr, cle = clr,
                                   opti = MeanRisk(; obj = MinimumRisk(),
                                                   opt = JuMPOptimiser(; pe = pr,
                                                                       slv = slv)),
                                   opto = MeanRisk(; obj = MinimumRisk(),
                                                   opt = JuMPOptimiser(; slv = slv))), rd)

#=
### 4.1 Blend

[`Blend`](@ref) is the meta-optimiser with no outer problem. It fits its members, reads their
weights, and takes their weighted mean under member weights, `scale`, that you fix. It
costs one fit for each member. [`Stacking`](@ref) lets the data choose the weights of its
members, and a `Blend` keeps the weights that you set. With no `scale`, the mean is the equal
mean. A member is an optimiser, a fitted result, or a [`Pipeline`](@ref).

The same constructor blends the best few candidates of a hyperparameter search. `Blend(res)`
takes the candidates that a search kept, and `scale = InverseRankWeight()` weighs each one by the
inverse of its rank. See [Blend](@ref example-blend) for the candidates, the rules that weigh
them, and the online step.
=#

res_bl = optimise(Blend(;
                        members = [InverseVolatility(),
                                   MeanRisk(; opt = JuMPOptimiser(; pe = pr, slv = slv))],
                        scale = [1, 3]), rd)
res_bl.w ≈ (res_iv.w + 3 * res_mr.w) / 4

#=
A meta-optimiser fails when one of its sub-portfolios fails, unless you say how many must solve. `min_solved` of [`NestedClustered`](@ref), [`Stacking`](@ref) and
[`SubsetResampling`](@ref) takes a [`CountOf`](@ref) or a [`FractionOf`](@ref) of the
sub-portfolios. The meta-optimiser drops the ones that failed, logs a warning that names them, and
answers with the rest. A dropped sub-portfolio gets a zero weight. See
[Meta Optimisers](@ref example-meta-optimisers) for a stack that drops a failed member.
=#

#=
## 5. Comparing the families

We print the weights of the six optimisers in one table and plot them. The naive rules, risk
budgeting and HRP give some weight to every asset. `MeanRisk` with `MinimumRisk` and NCO put most
of the weight in a few assets with a low variance. The six optimisers use the same returns, so
the differences come from the optimisers alone.
=#

results = [res_iv, res_ew, res_mr, res_rb, res_hrp, res_nco]
labels = ["InvVol", "EqualW", "MinRisk", "RiskBudget", "HRP", "NCO"]

pretty_table(DataFrame(["Asset" => rd.nx,
                        [labels[i] => results[i].w for i in eachindex(results)]...]);
             formatters = [resfmt], title = "Weights by optimiser family")

plot_stacked_bar_composition(results, rd; xticks = (1:length(labels), labels))

#src ## Findings (authoring dogfooding — stripped from rendered docs)
#src - Shallow breadth-tour guide page split from monolith §2. One minimal blessed call per
#src   family: naive (InverseVolatility/EqualWeighted), JuMP (MeanRisk MinimumRisk + RiskBudgeting),
#src   clustering (HierarchicalRiskParity), meta (NestedClustered/NCO). Variants/objectives
#src   deferred to the 3_optimisers examples via cross-links.
#src - Clustering needs clusterise(ClustersEstimator(), pr.X) → HierarchicalRiskParity(; opt = HierarchicalOptimiser(; pe), ser = HierarchicalSeriation(; cle)).
#src   NCO needs inner opti (pe=pr) + outer opto (no pe), matching examples/3_optimisers/07.
#src - VERIFIED end-to-end on kaimon (session f102cae9): all 6 optimisers OptimisationSuccess,
#src   weights sum≈1, len 20. Default ClustersEstimator() clusters cleanly (no explicit DBHT
#src   needed, unlike ex06). Max weights IV 8.2 / EW 5.0 / MinRisk 37 / RB 8.2 / HRP 13.1 /
#src   NCO 31.8 % — naive+RB+HRP spread, MinRisk+NCO concentrate (§5 prose matched to this).
