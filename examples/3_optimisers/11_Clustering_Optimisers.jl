#=
```@meta
Description = "Clustering optimisers in PortfolioOptimisers.jl: hierarchical risk parity, HERC and Schur complement allocation from a dendrogram of the assets."
```

# [Clustering optimisers](@id example-clustering-optimisers)

The optimisers we have met so far, [`MeanRisk`](@ref), [`RiskBudgeting`](@ref) and
[`NearOptimalCentring`](@ref), solve one problem over every asset at once. A clustering
optimiser works in two steps. It first groups the assets into a tree, the dendrogram, built
from how they move together. It then splits the budget inside each group and between the
groups. It never inverts the full covariance matrix and it reads no expected returns, so an
error in those estimates moves the weights less, and variance-based risk needs no solver.

`PortfolioOptimisers` has three members of this family.

  - [`HierarchicalRiskParity`](@ref), or HRP, orders the assets by the dendrogram, splits that
    ordered list in half again and again, and splits the budget between the two halves in
    inverse proportion to their risk.
  - [`HierarchicalEqualRiskContribution`](@ref), or HERC, cuts the dendrogram into clusters,
    splits the budget between the clusters down the tree's branches in inverse proportion to
    their risk, and splits each cluster's share between its assets in inverse proportion to
    their own risk. Despite the name, the clusters do not contribute equal risk. Each of the two
    levels takes its own risk measure and its own scalariser.
  - [`SchurComplementHierarchicalRiskParity`](@ref), or SCHRP, corrects the covariance of each
    sub-cluster with a Schur complement. At `gamma = 0` it gives HRP, and as `gamma` rises
    toward 1 it moves toward the minimum-variance portfolio.

!!! tip "When to reach for this"
    Reach for a clustering optimiser when you want the correlation structure of the assets to
    drive the allocation rather than a return forecast. It spreads the money over groups that
    move differently, it holds up when the covariance matrix is noisy or near-singular, and it
    needs no solver. Use HRP for the plain robust case, HERC when you want to set the split
    inside a cluster apart from the split between clusters, and SCHRP when you want some of
    the efficiency of mean-variance without losing the stability of the hierarchy. If you want
    a stated trade-off between return and risk instead, use [`MeanRisk`](@ref).
=#

using PortfolioOptimisers, PrettyTables
tsfmt = (v, i, j) -> begin
    if j == 1
        return Date(v)
    else
        return v
    end
end;
resfmt = (v, i, j) -> begin
    if j == 1
        return v
    else
        return isa(v, Number) ? "$(round(v*100, digits=3)) %" : v
    end
end;

#=
## 1. Data

We use one year of daily prices for twenty S&P 500 stocks.
=#

using CSV, TimeSeries, DataFrames

X = TimeArray(CSV.File(joinpath(@__DIR__, "..", "SP500.csv.gz")); timestamp = :Date)[(end - 252):end]
pretty_table(X[(end - 5):end]; formatters = [tsfmt])

rd = prices_to_returns(X)

#=
## 2. Prior and clustering

A clustering optimiser needs two things you can compute once, a prior for the covariance and
a clustering of the assets. We compute both here and hand them to every optimiser below, so
the only difference between the results is the allocation rule.

We cluster with the Direct Bubble Hierarchical Tree algorithm, [`DBHT`](@ref), which builds the
tree from the distance matrix the correlations give.
=#

pr = prior(EmpiricalPrior(), rd)
clr = clusterise(ClustersEstimator(; alg = DBHT()), pr.X)

#=
The two plots below show the structure every optimiser on this page acts on. The first is
the dendrogram.
=#

using StatsPlots
plot_dendrogram(clr, rd.nx)
# The second is the correlation heatmap, reordered by the tree, with a box around each cluster.
plot_clusters(clr, rd.nx)

#=
## 3. Hierarchical risk parity (HRP)

HRP orders the assets by the dendrogram, splits that ordered list in half again and again, and
splits the budget between the two halves of each split in inverse proportion to their risk. We
pass the shared prior through a [`HierarchicalOptimiser`](@ref) and the clustering through the
seriation of the optimiser, a `HierarchicalSeriation`, whose `cle` field holds it. Variance
needs no solver, so we pass none.
=#

opt = HierarchicalOptimiser(; pe = pr)
ser = HierarchicalSeriation(; cle = clr)
res_hrp = optimise(HierarchicalRiskParity(; opt = opt, ser = ser, r = Variance()))

#=
## 4. Hierarchical equal risk contribution (HERC)

HERC splits the budget between the clusters down the tree's branches in inverse proportion to
their risk, which is the outer level, and splits each cluster's share between its assets in
inverse proportion to their own risk, which is the inner level. It takes one risk measure per
level, `ri` and `ro`, and one scalariser per level, `scai` and `scao`. It holds its own
clustering in the field `cle`. We use [`Variance`](@ref) at both levels.
=#

res_herc = optimise(HierarchicalEqualRiskContribution(; opt = opt, cle = clr,
                                                      ri = Variance(), ro = Variance()))

#=
## 5. Schur-complement HRP (SCHRP)

SCHRP corrects the covariance of each half of a split with a Schur complement. The correction
subtracts a term that the covariances between the two halves build, and `gamma` scales it. At
`gamma = 0` the result is HRP. As `gamma` rises, more of the covariance between the halves
enters, and the allocation moves toward the minimum-variance portfolio. Under the default
[`MonotonicSchurComplement`](@ref), `gamma` is the upper end of a search. The optimiser uses
the largest value from 0 to `gamma` up to which the variance of the portfolio keeps falling. We
run three values so you can compare them.
=#

res_schur0 = optimise(SchurComplementHierarchicalRiskParity(; opt = opt, ser = ser,
                                                            params = SchurComplementParameters(;
                                                                                               r = Variance(),
                                                                                               gamma = 0.0)))
res_schur5 = optimise(SchurComplementHierarchicalRiskParity(; opt = opt, ser = ser,
                                                            params = SchurComplementParameters(;
                                                                                               r = Variance(),
                                                                                               gamma = 0.5)))
res_schur9 = optimise(SchurComplementHierarchicalRiskParity(; opt = opt, ser = ser,
                                                            params = SchurComplementParameters(;
                                                                                               r = Variance(),
                                                                                               gamma = 0.9)))

#=
## 6. Comparing the allocations

Read the SCHRP column at `gamma = 0` against the HRP column, then read the two columns at the
higher values of `gamma`. Under the search, two values of `gamma` can give almost the same
weights, as 0.5 and 0.9 do here.
=#

pretty_table(DataFrame(; :assets => rd.nx, :HRP => res_hrp.w, :HERC => res_herc.w,
                       Symbol("SCHRP γ=0") => res_schur0.w,
                       Symbol("SCHRP γ=0.5") => res_schur5.w,
                       Symbol("SCHRP γ=0.9") => res_schur9.w); formatters = [resfmt])

#=
The next plot stacks the same five allocations.
=#

plot_stacked_bar_composition([res_hrp, res_herc, res_schur0, res_schur5, res_schur9], rd)

#=
The last plot draws the share of the variance of the HRP portfolio that each asset carries.
Read it against the HRP weights in the table above. The plot needs a variance that holds a
covariance, and [`factory`](@ref) gives it the covariance of the prior.
=#

rv = factory(Variance(), pr)
plot_risk_contribution(rv, res_hrp, rd)

#=
## 7. The seriation slot

HRP and SCHRP bisect an order of the assets, and the `ser` field holds what gives the order. It
takes a seriation estimator, which [`seriate`](@ref) runs on the data, or a seriation result,
which the optimiser uses as it is. Section 3 passed a [`HierarchicalSeriation`](@ref), whose
order is the leaf order of the dendrogram. [`SpectralSeriation`](@ref) orders the assets with no
tree, by their coordinates in the leading eigenspace of a Laplacian of the distances.
[`FixedSeriationResult`](@ref) is an order that you state, such as an order by sector or an order
that another implementation gave.

We run HRP under the spectral order and under a sector order, and compare them with the
dendrogram order of section 3. A seriation estimator reads the returns of the prior, and the
prior result in `opt` holds them, so the call takes no [`ReturnsResult`](@ref), as in section 3.
=#

res_spec = optimise(HierarchicalRiskParity(; opt = opt, ser = SpectralSeriation(),
                                           r = Variance()))

sector = Dict("AAPL" => "Tech", "AMD" => "Tech", "MSFT" => "Tech", "BAC" => "Financials",
              "JPM" => "Financials", "CVX" => "Energy", "XOM" => "Energy",
              "RRC" => "Energy", "GE" => "Industrials", "BBY" => "Discretionary",
              "HD" => "Discretionary", "KO" => "Staples", "PEP" => "Staples",
              "PG" => "Staples", "WMT" => "Staples", "JNJ" => "Health", "LLY" => "Health",
              "MRK" => "Health", "PFE" => "Health", "UNH" => "Health")
sector_order = sortperm([sector[a] for a in rd.nx])
res_sector = optimise(HierarchicalRiskParity(; opt = opt,
                                             ser = FixedSeriationResult(;
                                                                        order = sector_order),
                                             r = Variance()))

pretty_table(DataFrame(; :assets => rd.nx, :Dendrogram => res_hrp.w,
                       :Spectral => res_spec.w, :Sector => res_sector.w);
             formatters = [resfmt])

#=
The three orders put the assets in three sequences, so the halves of each split differ, and so do
the weights. Each result keeps its seriation result in the property `ser`, and the order is the
property `order`. The check below states what the slot reads. HRP reads the order and nothing
else, so a [`FixedSeriationResult`](@ref) that holds the order of another result gives that
result's weights exactly.
=#

res_fixed = optimise(HierarchicalRiskParity(; opt = opt,
                                            ser = FixedSeriationResult(;
                                                                       order = res_spec.ser.order),
                                            r = Variance()))
@assert isperm(res_spec.ser.order) && res_fixed.w == res_spec.w
@assert res_hrp.w != res_spec.w

#=
A spectral result also reports how reliable its order is. `multiplicity` is the dimension of the
eigenspace. At 1 the coordinates are fixed up to a sign, which the library fixes by a rule. Above
1, or at a gap near zero between the two largest eigenvalues, a small change of the distances can
change the order, and the fit gives no warning, so read the two numbers when the order matters.
=#

(multiplicity = res_spec.ser.multiplicity, gap = res_spec.ser.gap)

#=
### The memory of a spectral order in a walk-forward

The sign of a coordinate is arbitrary, so two fits on nearly the same data can give an order and
its reverse. The recursive bisection of a reversed order is not the bisection of the order, so a
reversal moves the weights, by up to 2.3 percentage points at the first fold below.
A [`SpectralSeriation`](@ref) keeps a memory of its last fit in the
field `cache`, a [`SpectralSeriationState`](@ref). The next fit projects the coordinates of the
memory onto its own eigenspace, which keeps the orientation, and it breaks a tie by the order of
the memory. The online walk-forward writes the memory back after each fold. We seed the memory
with the reverse of the order that a first fit gives, and run the walk-forward with and without
the seed. Every fold of the seeded run then gives the reverse of the order of the unseeded run,
so the memory carried the orientation through the whole walk.
=#

sr0 = seriate(SpectralSeriation(), pr)
flipped = SpectralSeriationState(; coordinates = -sr0.coordinates,
                                 order = reverse(sr0.order))
cv = OnlineIndexWalkForward(120, 5)
function spectral_hrp(cache)
    return HierarchicalRiskParity(;
                                  opt = HierarchicalOptimiser(;
                                                              pe = Online(EmpiricalPrior())),
                                  ser = SpectralSeriation(; cache = cache))
end
pred_a = cross_val_predict(spectral_hrp(nothing), rd, cv)
pred_b = cross_val_predict(spectral_hrp(flipped), rd, cv)
orders_a = [p.res.ser.order for p in pred_a.pred]
orders_b = [p.res.ser.order for p in pred_b.pred]
@assert seriate(SpectralSeriation(; cache = flipped), pr).order == reverse(sr0.order)
@assert all(orders_b .== reverse.(orders_a))
@assert pred_a.opt.ser.cache.order == orders_a[end]

(folds = length(orders_a),
 largest_weight_gap = maximum(abs, pred_b.pred[1].res.w - pred_a.pred[1].res.w))

#=
The walk-forward returns the estimator that it threaded in `opt`, and its `ser.cache` holds the
order of the last fold. A [`Pipeline`](@ref) carries the memory to its optimisation step too, and
gives the same orders as the bare walk.
=#

pipe = Pipeline(;
                steps = ("prior" => Online(EmpiricalPrior()),
                         "opt" => HierarchicalRiskParity(; ser = SpectralSeriation())))
pred_pipe = cross_val_predict(pipe, rd, cv)
@assert pred_pipe.opt.steps[end].ser.cache isa SpectralSeriationState
@assert [p.res.ser.order for p in pred_pipe.pred] == orders_a

#=
## 8. Linkages, and a tree with inversions

[`HierarchicalClusteringAlgorithm`](@ref) takes the linkage of the tree in the field `linkage`, [`WardLinkage`](@ref) by
default. Three more are [`WeightedLinkage`](@ref), whose distance from a merged cluster to another
cluster is the mean of the distances of its two parts, and [`CentroidLinkage`](@ref) and [`MedianLinkage`](@ref), whose distance is the
distance between centres. The last two can give an inversion, a merge that sits lower than a merge
below it. A plot of the raw heights shows each inversion. We cluster the assets under the four
linkages and count the inversions.
=#

linkages = ["Ward" => WardLinkage(), "Weighted" => WeightedLinkage(),
            "Centroid" => CentroidLinkage(), "Median" => MedianLinkage()]
clrs = Dict(name => clusterise(ClustersEstimator(;
                                                 alg = HierarchicalClusteringAlgorithm(;
                                                                                       linkage = l)),
                               pr.X) for (name, l) in linkages)
function inversions(h)
    return count(v -> any(c -> c > 0 && h.heights[c] > h.heights[v], h.merges[v, :]),
                 eachindex(h.heights))
end
pretty_table(DataFrame("Linkage" => first.(linkages),
                       "Inversions" => [inversions(clrs[n].res) for n in first.(linkages)],
                       "Clusters selected" => [clrs[n].k for n in first.(linkages)]))
@assert inversions(clrs["Ward"].res) == 0 && inversions(clrs["Weighted"].res) == 0
@assert inversions(clrs["Centroid"].res) > 0 && inversions(clrs["Median"].res) > 0

#=
`Clustering.cutree` replays the merges in the order of the raw heights, so it needs a parent after
its children. On a tree with an inversion it can throw a `BoundsError`, as it does below at
`k = 4`. [`cut_dendrogram`](@ref) cuts in the order of
[`cophenetic_heights`](@ref), which are the raw heights made monotone, so it gives exactly `k`
clusters on any tree. On a tree with no inversion the two give the same labels.
=#

hc = clrs["Centroid"].res
using Clustering
cutree_error = try
    Clustering.cutree(hc; k = 4)
catch err
    typeof(err)
end
labels = cut_dendrogram(hc, 4)
@assert cutree_error == BoundsError && length(unique(labels)) == 4
@assert cut_dendrogram(clrs["Ward"].res, 4) == Clustering.cutree(clrs["Ward"].res; k = 4)
(cutree = cutree_error, cluster_sizes = [count(==(c), labels) for c in 1:4])

#=
The clustering that HERC reads cuts its tree with the same function, so a centroid tree runs
through HERC. The clustering estimator goes in the field `cle`.
=#

res_herc_centroid = optimise(HierarchicalEqualRiskContribution(; opt = opt,
                                                               cle = ClustersEstimator(;
                                                                                       alg = HierarchicalClusteringAlgorithm(;
                                                                                                                             linkage = CentroidLinkage())),
                                                               ri = Variance(),
                                                               ro = Variance()))
@assert sum(res_herc_centroid.w) ≈ 1 && res_herc_centroid.clr.k == clrs["Centroid"].k

#=
## 9. The number of clusters

HERC, and any use of a [`ClustersEstimator`](@ref) on a hierarchical tree, picks the number of
clusters with [`OptimalNumberClusters`](@ref). Its field `max_k` is the largest count that the
search considers. It takes an integer or a function of the number of assets. The default,
[`SquareRootClusterCeiling`](@ref), is the square root of the number of assets rounded down. Its field `k` holds the score.
[`SecondOrderDifference`](@ref) takes `central`. With `central = false`, each second-order
difference names the smallest of its three counts. With `central = true`, it names the centre
count. We select the count on the centroid tree over three ceilings and both settings of `central`.
On this tree, `central = false` selects 4, the ceiling of the default search, under all three
ceilings. `central = true` selects 2 under the default ceiling and 5 under the other two, so a
ceiling that you state can change the count.
=#

N = size(rd.X, 2)
ceilings = ["square root" => SquareRootClusterCeiling(), "10" => 10,
            "half the assets" => (n -> n ÷ 2)]
function select_k(max_k, centre)
    return clusterise(ClustersEstimator(;
                                        alg = HierarchicalClusteringAlgorithm(;
                                                                              linkage = CentroidLinkage()),
                                        onc = OptimalNumberClusters(; max_k = max_k,
                                                                    k = SecondOrderDifference(;
                                                                                              central = centre))),
                      pr.X).k
end
ks = DataFrame("Ceiling" => first.(ceilings),
               "centre = false" => [select_k(last(c), false) for c in ceilings],
               "centre = true" => [select_k(last(c), true) for c in ceilings])
pretty_table(ks)

@assert all(<=(floor(Int, sqrt(N))), ks[1, 2:3])
@assert all(<=(10), ks[2, 2:3]) && all(<=(N ÷ 2), ks[3, 2:3])
@assert ks[!, "centre = false"] == [4, 4, 4] && ks[!, "centre = true"] == [2, 5, 5]

#=
A function of the number of assets keeps the ceiling in step with the universe, so it needs no
edit when the universe changes size. The function must return an integer of at least 1, and the
search lowers the result to the number of assets when it is larger.
=#

#src ## Findings (authoring dogfooding — stripped from rendered docs)
#src - Page runs end-to-end once the risk-contribution measure is factory-populated. HRP,
#src   HERC and the three-point SCHRP gamma sweep all solve; SCHRP γ=0 reproduces HRP and
#src   drifts as γ grows, as documented.
#src - ERGO (record-only per hybrid policy → issue #125): calling
#src   `plot_risk_contribution(Variance(), res, rd)` with a *bare* Variance (sigma = nothing)
#src   throws a cryptic `MethodError: no method matching *(::Nothing, ::SubArray...)` from
#src   `dot(w, sigma, w)` deep in `expected_risk`, rather than a contextual message telling
#src   the user to populate sigma via `factory(Variance(), prior)`. A `@argcheck`/`isnothing`
#src   guard in the Variance functor (src/16_RiskMeasures/02_Variance.jl:297) would mirror the
#src   friendly error already added for factor risk contribution. Worked around here with
#src   `factory`.
