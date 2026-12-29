#=
```@meta
Description = "Exogenous graphs in PortfolioOptimisers.jl: supply and credit graphs on the returns data, the walk distance in HRP, and a cap on the dependency exposure."
```

# [Exogenous graphs](@id example-exogenous-graphs)

The returns show how the assets moved together. They do not show why. A firm buys from its
suppliers, a bank lends to firms, and a supplier can have no listing at all. An
[`ExogenousGraph`](@ref) states such a relation as a directed, weighted graph over named nodes,
and the returns data holds it beside the returns. A node can be an asset or an entity that is
not an asset, and each consumer finds the assets among the nodes by name.

This page builds two graphs over twenty stocks of the S&P 500, a supply chain and a credit
graph, and shows each consumer of a graph.

  - The three forms of an [`ExogenousGraph`](@ref), a graph that changes over time as an
    [`ExogenousGraphSeries`](@ref), and the ingestion layer that carries both onto the returns.
  - A union of relations, with [`graph_union`](@ref) and [`GraphUnion`](@ref).
  - The walk distance, [`WalkDistance`](@ref) over a [`WalkProfilePanel`](@ref), in
    [`HierarchicalRiskParity`](@ref), [`HierarchicalEqualRiskContribution`](@ref),
    [`SchurComplementHierarchicalRiskParity`](@ref) and [`NestedClustered`](@ref), in a
    walk-forward and in an online walk-forward.
  - A blend of the walk distance and the distance of the returns, [`BlendDistance`](@ref), and a
    distance that you measured, [`PrecomputedDistance`](@ref).
  - The network readers over a graph, [`ExogenousNetwork`](@ref).
  - The dependency exposure of a portfolio to each node, [`dependency_exposure`](@ref), its
    section of the [`portfolio_report`](@ref), and a cap on it with [`DependencySpace`](@ref).

!!! tip "When to reach for this"
    Reach for an exogenous graph when you know a relation between the assets that the returns
    of your window do not show, such as a shared supplier, a lender or an owner. A shock that
    travels along a supply chain may not have happened in the sample, so the correlations cannot
    see it. A graph lets the clustering group the assets that share a dependency, and lets a
    constraint cap how much of the portfolio depends on one node.

!!! note "The graphs on this page are illustrative"
    The edges and the weights below are made up for the example, at the level of an industry. In
    practice, the input-output tables of the Bureau of Economic Analysis of the United States give
    the share of the inputs of each industry that comes from each other industry, and the
    disclosures of a firm name its main customers. Either source fills the edge list of the first
    section with no other change.
=#

using PortfolioOptimisers, CSV, TimeSeries, DataFrames, PrettyTables, Clarabel, StatsPlots

resfmt = (v, i, j) -> begin
    if j == 1
        return v
    else
        return isa(v, Number) ? "$(round(v*100, digits=3)) %" : v
    end
end;

#=
## 1. An exogenous graph

An edge from `A` to `B` states that `A` depends on `B`. In the supply graph, an edge goes from a
customer to its supplier, and its weight is the share of the purchases of the customer that come
from the supplier. Some nodes are industries with no asset, such as `Foundry` or `CrudeOil`. An
industry depends on the firms that produce for it, so the edge `CrudeOil => XOM` closes the chain
from a consumer firm, through its inputs, to the oil producers.

The edge-list form takes `(source, target, weight)` tuples. The nodes are the names in the order
of their first use.
=#

supply_edges = [("AAPL", "Foundry", 0.6), ("AAPL", "Logistics", 0.2),
                ("AMD", "Foundry", 0.8), ("AMD", "Chemicals", 0.1), ("MSFT", "AMD", 0.3),
                ("MSFT", "Logistics", 0.1), ("BBY", "AAPL", 0.4), ("BBY", "MSFT", 0.1),
                ("BBY", "Logistics", 0.3), ("HD", "Logistics", 0.4), ("HD", "GE", 0.1),
                ("HD", "Chemicals", 0.2), ("WMT", "PG", 0.2), ("WMT", "KO", 0.1),
                ("WMT", "PEP", 0.1), ("WMT", "Logistics", 0.3), ("KO", "Agriculture", 0.4),
                ("KO", "Packaging", 0.4), ("PEP", "Agriculture", 0.5),
                ("PEP", "Packaging", 0.3), ("PG", "Chemicals", 0.4),
                ("PG", "Packaging", 0.3), ("GE", "Steel", 0.4), ("GE", "Chemicals", 0.2),
                ("GE", "Foundry", 0.1), ("XOM", "Steel", 0.3), ("CVX", "Steel", 0.3),
                ("RRC", "Steel", 0.4), ("JNJ", "Chemicals", 0.3), ("JNJ", "Logistics", 0.1),
                ("LLY", "Chemicals", 0.3), ("LLY", "Logistics", 0.1),
                ("MRK", "Chemicals", 0.3), ("MRK", "Logistics", 0.1),
                ("PFE", "Chemicals", 0.3), ("PFE", "Logistics", 0.1), ("UNH", "JNJ", 0.1),
                ("UNH", "LLY", 0.1), ("UNH", "MRK", 0.1), ("UNH", "PFE", 0.1),
                ("Packaging", "Chemicals", 0.5), ("Packaging", "NaturalGas", 0.2),
                ("Chemicals", "NaturalGas", 0.4), ("Chemicals", "CrudeOil", 0.4),
                ("Logistics", "CrudeOil", 0.6), ("Agriculture", "Chemicals", 0.3),
                ("Agriculture", "NaturalGas", 0.2), ("CrudeOil", "XOM", 0.5),
                ("CrudeOil", "CVX", 0.5), ("NaturalGas", "RRC", 0.5),
                ("NaturalGas", "XOM", 0.3), ("NaturalGas", "CVX", 0.2)]
supply1 = ExogenousGraph(; edges = supply_edges)

#=
The graph stores its adjacency `At` with the sources in its columns, not in its rows. `At[j, i]` is the
weight of the edge from node `i` to node `j`. So the out-edges of a node are one column, and the
exposure of a weight vector to the targets of its assets is a product `At * w`.
[`adjacency`](@ref) gives the matrix with the sources in its rows, as the edge list writes them,
with no copy. The check reads one edge both ways.
=#

i_aapl = findfirst(==("AAPL"), supply1.nodes)
i_fdry = findfirst(==("Foundry"), supply1.nodes)
@assert adjacency(supply1)[i_aapl, i_fdry] == supply1.At[i_fdry, i_aapl] == 0.6

#=
The credit graph is a block: two banks in the rows, the firms they lend to in the columns, and
the share of the loan book of the bank in each cell. A bank depends on its borrowers, so an edge
goes from the bank to the firm. The nodes of a block are the sources, then each target that is not
a source. The block form builds the same graph as the edge list of its cells that are not zero
over those nodes, and it stores a sparse adjacency.
=#

lenders = ["JPM", "BAC"]
borrowers = ["GE", "XOM", "CVX", "HD", "WMT", "RRC", "BBY"]
loans = [0.3 0.2 0.2 0.3 0.0 0.0 0.0;
         0.3 0.0 0.0 0.0 0.3 0.2 0.2]
credit = ExogenousGraph(; sources = lenders, targets = borrowers, A = loans)
@assert credit == ExogenousGraph(; nodes = vcat(lenders, borrowers),
                                 edges = [(lenders[i], borrowers[j], loans[i, j])
                                          for i in axes(loans, 1), j in axes(loans, 2)
                                          if !iszero(loans[i, j])])

#=
The third form, `ExogenousGraph(; nodes, A)`, takes a square adjacency over a list of nodes. Its
docstring shows it.

## 2. A graph that changes, through the ingestion layer

A supply chain changes. Halfway through the year, Apple moves a third of its foundry purchases to
AMD. An [`ExogenousGraphSeries`](@ref) holds the graph as a list of change points. The graph at a
key is in force from that key to the next one. A key is a row position or a timestamp, and we use
the dates of the prices.

[`price_ingestion`](@ref) takes the names `ng` and the graphs `G` beside the prices, and
[`prices_to_returns`](@ref) carries them onto the returns data. A date key stays a date, so the
graph in force at each row of the returns is the graph in force at its date.
=#

X = TimeArray(CSV.File(joinpath(@__DIR__, "..", "SP500.csv.gz")); timestamp = :Date)[(end - 252):end]
tp = timestamp(X)

supply2 = ExogenousGraph(;
                         edges = vcat(filter(e -> e[1:2] != ("AAPL", "Foundry"),
                                             supply_edges),
                                      [("AAPL", "Foundry", 0.4), ("AAPL", "AMD", 0.2)]))
supply = ExogenousGraphSeries(; ts = [tp[1], tp[127]], graphs = [supply1, supply2])

rd = prices_to_returns(price_ingestion(PriceIngestion(), X; ng = ["supply", "credit"],
                                       G = [supply, credit]))
rd.ng

#=
A consumer reads the graph in force at the last row of its window, with
[`graph_in_force`](@ref). A view of the first 84 rows of the returns, the training window of the
first fold below, ends before the change, so it reads the first graph. A fold never reads a graph
of its future.
=#

@assert graph_in_force(rd, "supply") == supply2
@assert graph_in_force(PortfolioOptimisers.port_opt_view(rd, 1:84, :), "supply") == supply1

#=
[`plot_exogenous_graph`](@ref) draws the graph in force at the last row in layers. A node sits to
the right of each node that points to it, so the figure reads from left to right as a chain of
dependencies does. The assets and the other nodes take two colours.
=#

plot_exogenous_graph(rd, "supply"; size = (900, 600))

#=
## 3. A union of relations

A bank depends on its borrowers, and a borrower depends on its suppliers. So a path from a bank
can change relation on its way: `JPM => HD => Logistics => CrudeOil`. A consumer that reads each
graph apart cannot follow that path. A union joins the relations before the consumer reads them.

[`graph_union`](@ref) builds the union of the graphs you hold. Its adjacency is the weighted sum of
the adjacencies of the parts, over the union of their nodes. With `nrm = WeightShare()`, each edge
of a part is first divided by the total weight of its node along the direction `dir`, the
out-edges by default, so a relation with large numbers does not outweigh one with small numbers. A
union with a series is a series.
=#

u = graph_union(supply, credit; nrm = WeightShare())
typeof(u)

#=
We store the union under a name of its own, beside its parts. The check reads the edge from `HD`
to `Logistics` in the snapshot in force at the last row. `HD` buys 70 % of its inputs in the
graph, and 40 % from `Logistics`, so its share is `0.4 / 0.7`. `HD` has no edge in the credit
graph, so the union keeps the share.
=#

rd_u = ReturnsResult(; nx = rd.nx, X = rd.X, ts = rd.ts,
                     ng = ["supply", "credit", "supply+credit"], G = [supply, credit, u])
u_last = graph_in_force(rd_u, "supply+credit")
i_hd = findfirst(==("HD"), u_last.nodes)
i_lg = findfirst(==("Logistics"), u_last.nodes)
@assert adjacency(u_last)[i_hd, i_lg] ≈ 0.4 / 0.7

#=
A [`GraphUnion`](@ref) states the same union by the names of its parts, in the `ng` field of a
consumer. The consumer builds the union of the snapshots in force at the last row of its window,
so a series of parts needs no stored copy of the union. Store the output of
[`graph_union`](@ref) under a name of its own when many consumers read one union. The check
compares the walk distance of section 4 over the spec and over the stored union.
=#

gu = GraphUnion(; ng = ["supply", "credit"], nrm = WeightShare())
ce = PortfolioOptimisersCovariance()
@assert last(cor_and_dist(WalkDistance(; ng = gu), ce, rd.X; rd = rd)) ≈
        last(cor_and_dist(WalkDistance(; ng = "supply+credit"), ce, rd_u.X; rd = rd_u))

plot_exogenous_graph(rd, gu; size = (900, 600))

#=
## 4. The walk distance in the clustering optimisers

The walk profile of an asset is the weighted sum of the nodes that its walks of one to `n` hops
reach, each walk weighted by a decay of its number of hops. Two firms that buy from the same
suppliers, or from the suppliers of the same suppliers, have close profiles.
[`WalkProfilePanel`](@ref) builds the profiles from the graph in force, and [`WalkDistance`](@ref)
is the [`FeatureDistance`](@ref) that measures them. The defaults walk two hops along the
out-edges with the weight ``2^{-h}``, on the shares of the weights.

The distance goes in the `de` field of a [`ClustersEstimator`](@ref), as any distance does. An
asset that the walk cannot read is an asset that is not a node of the graph, or that has no edge
along the walk. The banks are not nodes of the supply graph, so the fit drops them, and they get a
zero weight. The log message names them with this cause, and the graph and the direction of the
walk. The prior prices the banks, so the message does not say that they left the investable
universe.
=#

hrp_supply = HierarchicalRiskParity(;
                                    ser = HierarchicalSeriation(;
                                                                cle = ClustersEstimator(;
                                                                                        de = WalkDistance(;
                                                                                                          ng = "supply"))))
res_supply = optimise(hrp_supply, rd)
i_banks = findall(in(lenders), rd.nx)
@assert all(iszero, res_supply.w[i_banks])

#=
Over the union, the banks walk to their borrowers and on to the suppliers, so every asset has a
profile, and every asset has a weight. We fit the four clustering optimisers on the walk distance
of the union.
=#

cle_u = ClustersEstimator(; de = WalkDistance(; ng = gu))
opts = ["HRP" => HierarchicalRiskParity(; ser = HierarchicalSeriation(; cle = cle_u)),
        "HERC" => HierarchicalEqualRiskContribution(; cle = cle_u),
        "Schur" => SchurComplementHierarchicalRiskParity(;
                                                         ser = HierarchicalSeriation(; cle = cle_u)),
        "NCO" => NestedClustered(; cle = cle_u, opti = InverseVolatility(),
                                 opto = InverseVolatility())]
res_walk = [optimise(o, rd) for (_, o) in opts]
@assert all(r -> all(>(0), r.w) && sum(r.w) ≈ 1, res_walk)

pretty_table(DataFrame(["Asset" => rd.nx,
                        [first(p) => r.w for (p, r) in zip(opts, res_walk)]...]);
             formatters = [resfmt])

#=
### 4.1 Each fold reads its own graph

In a walk-forward, each fold reads the graph in force at the last row of its training window.
The first fold trains on 84 rows, before the change of the supply graph, and its weights are the
weights of a fit on those rows alone.
=#

hrp_u = first(opts)[2]
pred_b = cross_val_predict(hrp_u, rd, IndexWalkForward(84, 42; expand_train = true))
@assert pred_b.pred[1].res.w ≈
        optimise(hrp_u, PortfolioOptimisers.port_opt_view(rd, 1:84, :)).w

#=
The online walk-forward reads the graphs the same way. [`Online`](@ref) around the prior folds
the rows of each fold into the prior, in place of a refit on the whole history, and the walk
distance reads the graph in force at the last row folded so far. With an expanding window, it
gives the weights of the batch walk-forward.
=#

hrp_on = HierarchicalRiskParity(;
                                opt = HierarchicalOptimiser(;
                                                            pe = Online(EmpiricalPrior())),
                                ser = HierarchicalSeriation(; cle = cle_u))
pred_on = cross_val_predict(hrp_on, rd, OnlineIndexWalkForward(84, 42))
@assert length(pred_on.pred) == length(pred_b.pred)
@assert all(isapprox(a.res.w, b.res.w; rtol = 1e-8)
            for (a, b) in zip(pred_on.pred, pred_b.pred))

#=
## 5. A blend of distances

The walk distance reads the graph alone, and the canonical [`Distance`](@ref) reads the
correlation of the returns alone. [`BlendDistance`](@ref) joins the two. Each part computes its
own distance matrix, and the default [`QuadraticBlend`](@ref) takes the root of the weighted mean
of their squares. The check rebuilds the blend from its parts.
=#

de_ret = Distance(; transform = CanonicalDistance())
de_walk = WalkDistance(; ng = gu)
de_blend = BlendDistance(; des = [de_ret, de_walk], w = [0.5, 0.5])
D_ret = last(cor_and_dist(de_ret, ce, rd.X; rd = rd))
D_walk = last(cor_and_dist(de_walk, ce, rd.X; rd = rd))
D_blend = last(cor_and_dist(de_blend, ce, rd.X; rd = rd))
@assert D_blend ≈ sqrt.(0.5 * D_ret .^ 2 + 0.5 * D_walk .^ 2)

#=
The walk distance is a chord on the non-negative orthant, and the canonical distance is a chord
on the sphere. A blend of the two has no exact inverse to a similarity, so the constructor takes
[`ChordSimilarity`](@ref), and its docstring asks you to state `sim` for such a blend. The weight
of a part is not its share of the tree: the docstring of [`BlendDistance`](@ref) reports what a
blend changed out of sample on three data sets.
=#

res_hrp = [optimise(HierarchicalRiskParity(;
                                           ser = HierarchicalSeriation(;
                                                                       cle = ClustersEstimator(;
                                                                                               de = de))),
                    rd) for de in (de_ret, de_walk, de_blend)]
pretty_table(DataFrame(["Asset" => rd.nx, "Returns" => res_hrp[1].w, "Walk" => res_hrp[2].w,
                        "Blend" => res_hrp[3].w]); formatters = [resfmt])

#=
## 6. A distance that you measured

[`PrecomputedDistance`](@ref) gives a reader a distance matrix that you computed elsewhere, such as
from a graph tool or a text model. Every reader of a distance estimator takes it. `nx` names the
asset of each row, so a fit over a subset of the assets, such as a cluster of
[`NestedClustered`](@ref), reads the rows of its assets by name. Here we store the walk distance
of the union at the last row. HRP reads the stored matrix and gives the weights of the walk
distance.
=#

pd = PrecomputedDistance(; D = D_walk, nx = rd.nx)
res_pd = optimise(HierarchicalRiskParity(;
                                         ser = HierarchicalSeriation(;
                                                                     cle = ClustersEstimator(;
                                                                                             de = pd))),
                  rd)
@assert res_pd.w ≈ res_hrp[2].w

#=
A stored matrix does not change with the folds. In a walk-forward, each fold reads the same
matrix, while a [`WalkDistance`](@ref) reads the graph in force at each fold.

## 7. A network over a graph

[`ExogenousNetwork`](@ref) reads a named graph as a network of the assets. Each network reader
takes it: the phylogeny constraints, the centrality constraints and the [`PhylogenyPanel`](@ref).
A path between two assets can go through a node that is not an asset. With
`sep = HopCount(; n = 2)`, two assets are related when a path of at most two edges joins them,
such as `KO => Agriculture <= PEP`.
=#

xn = ExogenousNetwork(; ng = gu, sep = HopCount(; n = 2))
P = phylogeny_matrix(xn, rd).X
@assert P[findfirst(==("KO"), rd.nx), findfirst(==("PEP"), rd.nx)] == 1

#=
A centrality reads the direction of the edges. Along the out-edges, the in-degree of an asset,
`DegreeCentrality(; dir = InEdges())`, counts the nodes that depend on it directly, divided by the number
of nodes less one. An oil producer has three: `CrudeOil`, `NaturalGas` and a bank. A [`CentralityConstraint`](@ref) bounds the weighted
average centrality of the portfolio. We halve the centrality of the minimum-variance portfolio,
so the portfolio holds less of the assets that many nodes depend on. The check reads the bound
on the weights.
=#

slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
             settings = Dict("verbose" => false),
             check_sol = (; allow_local = true, allow_almost = true))
cte = CentralityEstimator(; pl = ExogenousNetwork(; ng = gu, dir = OutEdges()),
                          ct = DegreeCentrality(; dir = InEdges()))
c = centrality_vector(cte, rd).X
res_mv = optimise(MeanRisk(; opt = JuMPOptimiser(; slv = slv)), rd)
cap_c = sum(c .* res_mv.w) / 2
res_c = optimise(MeanRisk(;
                          opt = JuMPOptimiser(; slv = slv,
                                              cte = CentralityConstraint(; A = cte,
                                                                         B = cap_c))), rd)
@assert sum(c .* res_c.w) <= cap_c + 1e-6

#=
## 8. The dependency exposure

The dependency exposure of a portfolio to a node is the weight of the node itself, when it is an
asset, plus the weight of each held asset that depends on it. [`DependencyExposure`](@ref) states
the graph, the reach and the direction. Its defaults follow every shortest path along the
out-edges. [`dependency_exposure`](@ref) applies it to a Result, a prediction or bare weights, and
splits each exposure into three parts: `weight`, `direct` at one hop and `indirect` at two hops
or more.

We measure the exposure of the minimum-variance portfolio over the union. A held asset reaches a
node at most once, so the exposure to a node is at most the sum of the weights.
=#

dex = DependencyExposure(; ng = gu)
df_mv = DataFrame(dependency_exposure(res_mv, rd, dex))
sort!(df_mv, :total; rev = true)
@assert df_mv.total ≈ df_mv.weight + df_mv.direct + df_mv.indirect
@assert all(<=(1 + 1e-8), df_mv.total)

pretty_table(first(df_mv[:, [:node, :weight, :direct, :indirect, :total]], 10);
             formatters = [resfmt])

#=
The minimum-variance portfolio holds mostly consumer staples and health care. Close to 88 % of it
depends on `Chemicals` through the inputs of these firms, and the same part depends on `CrudeOil`
at two hops or more. Every held asset reaches `Steel` at the end of the chain. The correlations of
the last year do not show these dependencies.

### 8.1 A cap on the exposure

[`DependencySpace`](@ref) turns a constraint written in node names into a constraint on the
weights. It goes in the `space` field of an [`ExposureConstraintEstimator`](@ref), as
[`FactorSpace`](@ref) does for a factor. The row `"CrudeOil <= 0.3"` caps the exposure to crude
oil at 30 %. The space reads the graph in force at the last row of the returns, so each fold of a
walk-forward reads its own graph. The check measures the exposure of the capped portfolio with
the same graph and the same reach.
=#

sets = UniverseSets(; dict = Dict("nx" => rd.nx))
ece = ExposureConstraintEstimator(;
                                  lce = LinearConstraintEstimator(;
                                                                  val = ["CrudeOil <= 0.3"]),
                                  space = DependencySpace(; ng = gu))
mr_cap = MeanRisk(; opt = JuMPOptimiser(; slv = slv, sets = sets, lcse = ece))
res_cap = optimise(mr_cap, rd)
df_cap = DataFrame(dependency_exposure(res_cap, rd, dex))
oil(df) = only(df.total[df.node .== "CrudeOil"])
@assert oil(df_cap) <= 0.3 + 1e-6

pretty_table(DataFrame(["Asset" => rd.nx, "Minimum variance" => res_mv.w,
                        "CrudeOil <= 30 %" => res_cap.w]); formatters = [resfmt])

#=
The cap moves weight to the oil producers. The edge `CrudeOil => CVX` states that crude oil
depends on `CVX`, and `CVX` does not depend on crude oil, so its weight adds nothing to the
exposure to `CrudeOil`. The direction of the edges sets what the cap measures. A cap on what an
asset depends on reads the out-edges, the default. `DependencySpace(; dir = InEdges())` reads the
edges the other way, so it caps the weight of the assets that the node depends on.
=#

#=
### 8.2 The section of the report

[`portfolio_report`](@ref) takes pairs `title => de` in its keyword `dependency`, and adds a
section "Dependency exposure" to each entry. A walk-forward gives one row of weights for each
fold, each with the graph of its fold, so the table of a path shows the exposure of the last fold
and its distribution over the folds. Section 6 of the
[Portfolio report example](@ref example-portfolio-report) writes a report to a file.
=#

pred_cap = cross_val_predict(mr_cap, rd, IndexWalkForward(84, 42))
rep = portfolio_report([predict(res_mv, rd), pred_cap];
                       names = ["Minimum variance", "Capped walk-forward"],
                       dependency = ["Supply and credit" => dex]);
@assert all(e -> any(s -> s.title == "Dependency exposure", e.sections), rep.entries)

#=
The table of the walk-forward reads `dependency_exposure` of the path, with one row for each fold.
The field `L` of the [`DependencyExposureResult`](@ref) holds the long part of the three parts
of the exposure, `rows × nodes × 3`, which is the whole exposure of a long-only portfolio. Each
fold caps its own exposure on its own graph.
=#

ex_path = dependency_exposure(pred_cap, dex)
k_oil = findfirst(==("CrudeOil"), ex_path.nodes)
@assert all(<=(0.3 + 1e-6), sum(ex_path.L[:, k_oil, :]; dims = 2))

#=
The figure compares the exposure of the two portfolios to the eight nodes with the largest
exposure of the minimum-variance portfolio. The cap lowers the exposure to `CrudeOil` and to the
nodes on the paths to it. It also lowers the exposure to the oil producers, although it holds more
of them: the consumer firms that it sells reach `XOM` and `CVX` through crude oil, and that part is
larger than the weight that it adds. The exposure to `Steel` stays at 100 %, because every held
asset, the oil producers included, reaches it.
=#

top_nodes = df_mv.node[1:8]
node_total(df, n) = only(df.total[df.node .== n])
@assert all(n -> node_total(df_cap, n) < node_total(df_mv, n), ["XOM", "CVX"])
@assert node_total(df_cap, "Steel") ≈ node_total(df_mv, "Steel") ≈ 1
groupedbar(top_nodes,
           hcat([node_total(df_mv, n) for n in top_nodes],
                [node_total(df_cap, n) for n in top_nodes]);
           label = ["Minimum variance" "CrudeOil <= 30 %"], ylabel = "Dependency exposure",
           xrotation = 45, title = "Dependency exposure to the largest nodes",
           size = (900, 500))

#=
## 9. Summary

  - An [`ExogenousGraph`](@ref) holds a relation that the returns do not show, over nodes that can
    be assets or other entities. An [`ExogenousGraphSeries`](@ref) holds one that changes, and
    [`price_ingestion`](@ref) carries both onto the returns data with `ng` and `G`.
  - Each consumer reads the graph in force at the last row of its window, so a fold reads no graph
    of its future, in a batch and in an online walk-forward.
  - [`graph_union`](@ref) and [`GraphUnion`](@ref) join relations, so a path can change relation
    on its way.
  - [`WalkDistance`](@ref) clusters the assets on their direct and indirect dependencies in every
    clustering optimiser. [`BlendDistance`](@ref) joins it with the distance of the returns, and
    [`PrecomputedDistance`](@ref) gives a reader a matrix that you measured.
  - [`ExogenousNetwork`](@ref) reads the graph as the network of the phylogeny and centrality
    readers.
  - [`dependency_exposure`](@ref) measures the exposure of a portfolio to each node, the report
    shows it, and [`DependencySpace`](@ref) caps it in the optimisation.
=#
