include(joinpath(@__DIR__, "test12_setup.jl"))
using Clustering, StableRNGs, LinearAlgebra

# The two source kinds. Both are *estimators* -- `PhylogenyPanel` holds no Result -- so
# both refit from whatever `X` they are handed. `PEX` is `NTE`'s graph materialised once, as
# the reference the kernels are checked against.
const NTE = NetworkEstimator(; sep = HopCount(; n = 2))
const CLE = ClustersEstimator()
const PEX = Matrix{Float64}(phylogeny_matrix(NTE, rd.X).X)
const NA = size(rd.X, 2)

#=
The producer's matrix, read back off the static panel it returns. `#804` moved the derived
feature source onto the distance, so `asset_panel` is the verb and `"proximity"` is the field.
=#
function proxmat(ape, rdx, Xm)
    return PortfolioOptimisers.panel_field(PortfolioOptimisers.asset_panel(ape, nothing,
                                                                           rdx, Xm),
                                           "proximity").vals
end
@testset "phylogeny_features: the two kernels" begin
    Zb = phylogeny_features(Proximity(; decay = nothing), NTE, rd.X)
    Zg = phylogeny_features(Proximity(), NTE, rd.X)
    Zc = phylogeny_features(Proximity(), CLE, rd.X)

    for Z in (Zb, Zg, Zc)
        @test isa(Z, Matrix{Float64})       # never Int or BitMatrix: the gemm path needs it
        @test size(Z) == (NA, NA)
        @test issymmetric(Z)
        @test all(isfinite, Z)
    end

    # The retirement gate. `BinaryNeighbourhood` *was* `phylogeny_matrix` with the diagonal
    # restored, so checking `decay = nothing` against that expression is the retired type's own
    # implementation, not a paraphrase of it -- a flat decay under a budget that still cuts
    # is an indicator, which is exactly what the deleted member produced.
    @test Zb == Matrix{Float64}(phylogeny_matrix(NTE, rd.X).X) + I
    @test all(z -> z in (0.0, 1.0), Zb)
    # And it is the budget doing the cutting, not the decay: no decay emits a zero, yet the
    # matrix is full of them.
    @test any(iszero, Zb)
    @test all(==(1), separation_decay.(Ref(nothing), 0:10, 2))

    # Graded keeps the step count `clamp!(P, 0, 1)` destroys: a direct neighbour scores `n`,
    # the asset itself `n + 1`, anything past `n` hops zero.
    @test all(==(NTE.sep.n.val + 1), diag(Zg))
    @test sort(unique(Zg)) == [0.0, 1.0, 2.0, 3.0]
    @test Zg != Zb
    # Their supports agree: grading changes the values, not which pairs are within `n` hops.
    @test (Zg .> 0) == (Zb .> 0)

    # A clustering source is a partition: co-membership with the diagonal restored, so the
    # matrix is 0/1 and every row is a cluster indicator.
    @test Zc == Matrix{Float64}(phylogeny_matrix(CLE, rd.X).X) + I
    @test all(z -> z in (0.0, 1.0), Zc)
    @test all(isone, diag(Zc))
    # A partition has no hop structure to decay, so `collapse` is inert rather than an error --
    # the same treatment a static feature matrix gets from `FeatureDistance`'s collapse alg.
    @test phylogeny_features(Proximity(; decay = nothing), CLE, rd.X) == Zc
end

@testset "The diagonal picks between two different algorithms" begin
    # Three-node path 1 - 2 - 3. With a zero diagonal the two *non-adjacent* endpoints come
    # out identical and the adjacent pairs maximally far: that is structural equivalence,
    # the opposite of the proximity the type promises.
    A = Float64[0 1 0; 1 0 1; 0 1 0]
    de = FeatureDistance()
    Dopen = distance(de, A)
    @test Dopen[1, 3] == 0.0                     # two hops apart, yet identical
    @test isapprox(Dopen[1, 2], sqrt(0.5))       # adjacent, yet maximally distant
    @test Dopen[1, 3] < Dopen[1, 2]

    # `+ I` is exactly what every kernel does to the graph it builds; applying it here lets
    # the diagonal argument be made on a hand-built path rather than a fitted universe.
    Dclosed = distance(de, A + I)
    @test Dclosed[1, 2] < Dclosed[1, 3]          # monotone in hop count, as promised
    @test Dclosed[1, 2] == Dclosed[2, 3]
    @test all(>(0), Dclosed[i, k] for i in 1:3, k in 1:3 if i != k)

    # The fold argument: an asset view of a spanning tree routinely isolates the selected
    # vertices from each other. A zero diagonal makes those rows zero rows, and
    # `ChordDistance`'s zero-vector convention then declares all of them identical.
    A1 = Matrix{Float64}(phylogeny_matrix(NetworkEstimator(; sep = HopCount(; n = 1)),
                                          rd.X).X)
    j = first(k
              for k in Iterators.product(1:NA, 1:NA, 1:NA)
              if k[1] < k[2] < k[3] && all(iszero, A1[collect(k), collect(k)]))
    sub = A1[collect(j), collect(j)]
    @test all(iszero, distance(de, sub))         # every isolated asset "identical"
    Dsub = distance(de, sub + I)
    @test all(iszero, diag(Dsub))
    @test all(d -> isapprox(d, sqrt(0.5)), Dsub[i, k] for i in 1:3, k in 1:3 if i != k)
end

@testset "A clustering source is admitted, and what it costs" begin
    # `pl` is bound by `NwE_ClE`: both source kinds, both estimators. A precomputed result
    # of either kind is rejected by the type -- an Estimator does not hold a Result.
    @test isa(PhylogenyPanel(; pl = CLE), PhylogenyPanel)
    @test_throws TypeError PhylogenyPanel(; pl = clusterise(ClustersEstimator(), rd.X))
    @test_throws TypeError PhylogenyPanel(; pl = PhylogenyResult(; X = PEX))

    # The cost of the partition source, which is why a graph is preferred: `P * transpose(P) - I` has row `i`
    # equal to the co-membership indicator of asset `i`, so the distance depends on nothing
    # but cluster size — and a size-two cluster's *within*-cluster distance equals its
    # across-cluster distance, because `- I` leaves each row a lone 1 pointing at the other
    # member, making the two rows orthogonal.
    asg = [1, 1, 1, 2, 2, 3, 3]
    P = Float64[(i != k && asg[i] == asg[k]) for i in eachindex(asg), k in eachindex(asg)]
    D = distance(FeatureDistance(), P)
    @test length(unique(round.(D; digits = 10))) == 3
    @test D[4, 5] == D[1, 4]                     # same cluster, yet as far as a different one
    @test D[4, 5] == maximum(D)
    # The three values that the `PhylogenyPanel` docstring quotes for this matrix.
    @test sort(unique(round.(D; digits = 3))) == [0.0, 0.5, 0.707]
end

@testset "PhylogenyPanel constructs, validates and produces a square matrix" begin
    ape = PhylogenyPanel()
    @test isa(ape, PortfolioOptimisers.AbstractAssetPanelEstimator)
    @test isa(ape.pl, NetworkEstimator)
    @test ape.proximity == Proximity()
    @test isa(Proximity(), PortfolioOptimisers.AbstractPhylogenyFeatureAlgorithm)
    @test isa(Proximity(; decay = nothing),
              PortfolioOptimisers.AbstractPhylogenyFeatureAlgorithm)

    # Both sources refit, so the universe always matches by construction -- there is no
    # stored matrix left that could describe a different one.
    for alg in (Proximity(; decay = nothing), Proximity()), pl in (NTE, CLE)
        Z = proxmat(PhylogenyPanel(; pl = pl, proximity = alg), rd, rd.X)
        @test size(Z) == (NA, NA)              # the only producer whose axes coincide
        @test Z == phylogeny_features(alg, pl, rd.X)
    end

    # Squareness is derived from the labels, not declared: the other producer is rectangular
    # and nothing records either case.
    prf = prior(FactorPrior(), rd)
    lf = PortfolioOptimisers.panel_field(PortfolioOptimisers.asset_panel(RegressionPanel(),
                                                                         prf, rd, rd.X),
                                         "loadings")
    @test size(lf.vals, 2) != NA
    @test !PortfolioOptimisers.features_are_assets(lf, rd.nx)
end

@testset "A subproblem measures its own neighbourhood, by refitting" begin
    i = [1, 4, 7, 11, 15]
    de = FeatureDistance()

    # A subproblem is measured on its own neighbourhood structure — "related to asset k, for
    # k in this subproblem" — because the producer **refits** on the subproblem's universe
    # rather than having a matrix describing a larger one cut down. `distance` therefore does
    # not commute with the subselection, which was the whole content of the deleted flag.
    rdv = ReturnsResult(; nx = rd.nx[i], X = rd.X[:, i])
    Zfull = proxmat(PhylogenyPanel(; pl = NTE), rd, rd.X)
    Zr = proxmat(PhylogenyPanel(; pl = NTE), rdv, rdv.X)
    @test size(Zr) == (length(i), length(i))
    @test distance(de, Zr) != distance(de, Zfull)[i, i]

    # A rectangular producer is the contrast: its trailing axis is not the asset axis, so a
    # view keeps every row's feature vector intact and the distance does commute.
    prf = prior(FactorPrior(), rd)
    L(pr) = PortfolioOptimisers.panel_field(PortfolioOptimisers.asset_panel(RegressionPanel(),
                                                                            pr, nothing,
                                                                            pr.X),
                                            "loadings").vals
    @test distance(de, L(PortfolioOptimisers.port_opt_view(prf, i))) ==
          distance(de, L(prf))[i, i]
end

@testset "A producer is configuration, so a view passes it through" begin
    # A producer embeds no data: `PhylogenyPanel` holds an estimator, so a view has nothing to
    # slice and the source refits on the viewed returns instead. That is why the `ape` slot
    # carries no view tag at all.
    i = [2, 5, 9, 13]
    for pl in (NTE, CLE)
        de = FeatureDistance(; ape = PhylogenyPanel(; pl = pl))
        @test PortfolioOptimisers.port_opt_view(de, i).ape.pl === pl
    end
    @test PortfolioOptimisers.port_opt_view(FeatureDistance(; ape = RegressionPanel()),
                                            i).ape == RegressionPanel()

    # The producer refits on the viewed universe, which is the whole point: the Feature
    # Matrix a subproblem sees describes the subproblem's assets.
    rdv = ReturnsResult(; nx = rd.nx[i], X = rd.X[:, i])
    Zv = proxmat(PhylogenyPanel(; pl = NTE), rdv, rdv.X)
    @test size(Zv) == (length(i), length(i))
    @test Zv == phylogeny_features(Proximity(), NTE, rd.X[:, i])
end

@testset "A square feature matrix drives an optimisation end to end" begin
    mk(ape) = HierarchicalRiskParity(;
                                     ser = HierarchicalSeriation(;
                                                                 cle = ClustersEstimator(;
                                                                                         de = FeatureDistance(;
                                                                                                              ape = ape))))
    wb = optimise(mk(PhylogenyPanel(; pl = NTE, proximity = Proximity(; decay = nothing))),
                  rd).w
    wg = optimise(mk(PhylogenyPanel(; pl = NTE, proximity = Proximity())), rd).w
    wc = optimise(mk(PhylogenyPanel(; pl = CLE)), rd).w

    for w in (wb, wg, wc)
        @test length(w) == NA
        @test sum(w) ≈ 1
        @test all(isfinite, w)
    end
    # Graded is not binary in disguise: the retained step count changes the hierarchy.
    @test wb != wg
    # A partition is a different structure again, not a relabelling of either graph variant.
    @test wc != wb
    @test wc != wg

    # How far neighbourhood overlap departs from the returns correlation depends on which
    # source it came from, and the two cases are genuinely different.
    Dr = distance(Distance(; transform = CanonicalDistance()),
                  PortfolioOptimisersCovariance(), rd.X)
    hc = Clustering.hclust(Dr; linkage = :ward)

    # Endogenous: the network is *filtered from* that same correlation, so topology is not
    # independent of it. The merge order and the weights differ, but the coarse cuts do not
    # — they agree at k = 2 and k = 3 and only diverge from k = 4 on. Recorded rather than
    # asserted away: it is what an endogenous source buys, and what it does not.
    hf = Clustering.hclust(distance(FeatureDistance(),
                                    proxmat(PhylogenyPanel(; pl = NTE), rd, rd.X));
                           linkage = :ward)
    @test hf.merges != hc.merges
    @test Clustering.cutree(hf; k = 3) == Clustering.cutree(hc; k = 3)
    @test Clustering.cutree(hf; k = 4) != Clustering.cutree(hc; k = 4)

    # Both sources are now endogenous -- every square-producing source refits from the
    # returns, so there is no exogenous square route left in the family. A partition source
    # is endogenous too, and coarser: it recodes a clustering of the same returns, so it
    # agrees with the correlation hierarchy at the cut that defined it.
    Zc = proxmat(PhylogenyPanel(; pl = CLE), rd, rd.X)
    hxc = Clustering.hclust(distance(FeatureDistance(), Zc); linkage = :ward)
    @test size(Zc) == (NA, NA)
    @test length(unique(Zc)) == 2
end

@testset "The recursion hazard fails loudly rather than looping" begin
    # A `FeatureDistance` inside the source's own `de` is handed a bare returns matrix, with
    # no carrier and no producer of its own, so there is no panel to find and none to recurse
    # into. It fails loudly rather than looping.
    ape = PhylogenyPanel(; pl = NetworkEstimator(; de = FeatureDistance()))
    @test_throws PortfolioOptimisers.IsNothingError PortfolioOptimisers.asset_panel(ape,
                                                                                    nothing,
                                                                                    rd,
                                                                                    rd.X)
    res = @test_throws PortfolioOptimisers.IsNothingError phylogeny_features(Proximity(;
                                                                                       decay = nothing),
                                                                             NetworkEstimator(;
                                                                                              de = FeatureDistance()),
                                                                             rd.X)
    @test occursin("Asset Panel", res.value.msg)
end

# The separation family. Like the decay family it lives in `08_Phylogeny/01_Base_Phylogeny.jl`
# for include order -- `NetworkEstimator` carries it as a field -- so its tests live beside
# the consumer that grades what it measures.
@testset "HopCount carries the budget the network estimator used to" begin
    @test isa(HopCount(), PortfolioOptimisers.AbstractSeparationAlgorithm)
    @test HopCount().n.val == 1
    @test HopCount(; n = 4).n.val == 4
    # The budget moved off `NetworkEstimator` onto the member that states its unit, so the
    # old spelling is gone rather than deprecated.
    @test NetworkEstimator().sep == HopCount()
    @test !hasproperty(NetworkEstimator(), :n)
    # `n >= 1` came with it: the validation is on the member, not on the estimator.
    @test_throws DomainError HopCount(; n = 0)
    @test_throws DomainError HopCount(; n = -2)
    @test isa(NetworkEstimator(; sep = HopCount(; n = 3)), NetworkEstimator)
    @test_throws TypeError NetworkEstimator(; sep = 3)

    # `separation_matrix` is the hop matrix `phylogeny_features` used to build inline, one
    # `gdistances` per vertex, and the sentinel it reports is passed through unrepaired.
    G = PortfolioOptimisers.Graphs
    g = G.SimpleGraph(PortfolioOptimisers.calc_adjacency(NTE, rd.X; dims = 1))
    d = separation_matrix(NTE.sep, NTE, rd.X; dims = 1)
    @test isa(d, Matrix{Int})
    @test size(d) == (NA, NA)
    @test issymmetric(d)
    @test all(iszero, diag(d))
    @test d == reduce(hcat, G.gdistances(g, v) for v in 1:NA)

    # `separation_budget` is configured rather than observed for a hop count, so neither the
    # estimator nor the separations it produced can move it.
    @test separation_budget(NTE.sep, NTE, d) == NTE.sep.n.val == 2
    @test separation_budget(HopCount(; n = 7), NTE, d) == 7
    @test separation_budget(HopCount(; n = 7), NTE, zeros(Int, 2, 2)) == 7
end

# The separation decay family. It lives in `08_Phylogeny/01_Base_Phylogeny.jl` for include
# order rather than for ownership -- `Proximity` is its only consumer -- so its
# tests live beside that consumer.
@testset "The decay members honour the contract they are held to" begin
    dks = (LinearDecay(), ExponentialDecay(), ExponentialDecay(; rate = 0.25),
           ExponentialDecay(; rate = 4.0), ReciprocalDecay(),
           ReciprocalDecay(; power = 0.5), ReciprocalDecay(; power = 3.0))
    for dk in dks
        @test isa(dk, PortfolioOptimisers.AbstractSeparationDecayAlgorithm)
        for max_d in (1, 2, 5, 8)
            fs = [separation_decay(dk, d, max_d) for d in 0:max_d]
            @test all(isfinite, fs)
            @test fs[1] > 0                       # `f(0) > 0`
            @test all(<=(fs[1]), fs)              # and maximal
            @test issorted(fs; rev = true)        # monotone non-increasing
            # Truncation is `n`'s job alone, so nothing inside the budget may reach zero:
            # that is what makes a zero in `Z` mean "unreachable" and nothing else.
            @test all(>(0), fs)
        end
    end

    # `d` is a *real* separation, not a hop count. One family serves both variants, so the
    # members must not assume an integer -- and the halfway point must sit between.
    for dk in dks
        @test separation_decay(dk, 0.5, 3) < separation_decay(dk, 0, 3)
        @test separation_decay(dk, 0.5, 3) > separation_decay(dk, 1, 3)
    end

    # `max_d` is the budget in scope and only `LinearDecay` reads it -- the other members are
    # pinned at `f(0) = 1` and ignore it, which is what decouples contrast from reach.
    @test separation_decay(LinearDecay(), 0, 3) == 4
    @test separation_decay(LinearDecay(), 0, 7) == 8
    for dk in (ExponentialDecay(; rate = 2.0), ReciprocalDecay(; power = 2.0))
        @test separation_decay(dk, 0, 3) == 1
        @test separation_decay(dk, 2, 3) == separation_decay(dk, 2, 99)
    end

    # The closed forms, stated rather than paraphrased.
    @test separation_decay(LinearDecay(), 2, 5) == 5 + 1 - 2
    @test separation_decay(ExponentialDecay(; rate = 0.7), 3, 5) == exp(-0.7 * 3)
    @test separation_decay(ReciprocalDecay(; power = 1.5), 3, 5) == inv((1 + 3)^1.5)
    # Rate, not ratio: `ratio^d` is available as `rate = -log(ratio)`.
    @test separation_decay(ExponentialDecay(; rate = -log(0.6)), 4, 9) ≈ 0.6^4
    # The exponential falls off by a constant factor per unit of separation; the reciprocal
    # does not, which is the point of shipping both.
    ed, rd_ = ExponentialDecay(; rate = 0.8), ReciprocalDecay(; power = 0.8)
    es = [separation_decay(ed, d, 5) for d in 0:5]
    rs = [separation_decay(rd_, d, 5) for d in 0:5]
    @test all(≈(exp(-0.8)), es[2:end] ./ es[1:(end - 1)])
    @test !all(≈(rs[2] / rs[1]), rs[2:end] ./ rs[1:(end - 1)])
    @test rs[end] > es[end]                       # heavier tail

    # `power` is a fall-off dial on the shipped spelling `(1 + d)^-p`: raising it lowers the
    # score at every `d > 0` and moves `f(0) = 1` not at all. The rejected spelling
    # `(1 + d^p)^-1` is what `ReciprocalDecay`'s docstring contrasts it with, and the
    # contrast is that the rejected one pivots at `d = 1` and reverses direction across it.
    for d in (0.25, 0.5, 1.0, 2.0, 4.0)
        @test separation_decay(ReciprocalDecay(; power = 3.0), d, 9) <
              separation_decay(ReciprocalDecay(; power = 1.0), d, 9)
    end
    @test separation_decay(ReciprocalDecay(; power = 3.0), 0, 9) ==
          separation_decay(ReciprocalDecay(; power = 1.0), 0, 9) ==
          1
    alt_recip(d, p) = inv(1 + d^p)
    @test alt_recip(1.0, 3.0) == alt_recip(1.0, 1.0) == 0.5
    @test alt_recip(0.5, 3.0) > alt_recip(0.5, 1.0)
    @test alt_recip(2.0, 3.0) < alt_recip(2.0, 1.0)

    # Field validation, on the members that carry a parameter.
    @test_throws DomainError ExponentialDecay(; rate = 0)
    @test_throws DomainError ExponentialDecay(; rate = -1.0)
    # An infinite rate scores the separation 0 as exp(-Inf * 0) = NaN (#2195).
    @test_throws DomainError ExponentialDecay(; rate = Inf)
    @test_throws DomainError ExponentialDecay(; rate = NaN)
    @test ExponentialDecay(; rate = 1e300).rate == 1e300
    @test separation_decay(ExponentialDecay(; rate = 1e300), 0, 3) == 1
    @test ReciprocalDecay(; power = Inf).power == Inf
    @test separation_decay(ReciprocalDecay(; power = Inf), 0, 3) == 1
    @test_throws DomainError ReciprocalDecay(; power = 0)
    @test_throws DomainError ReciprocalDecay(; power = -0.5)
    @test ExponentialDecay().rate == 1.0
    @test ReciprocalDecay().power == 1.0
end

@testset "decay = nothing is the flat end of the family, and does not mean no truncation" begin
    @test isnothing(Proximity(; decay = nothing).decay)
    # Constant, so it is the one decay that is not strictly decreasing -- which is why it
    # sits outside the loop above and why the contract asks for monotone *non*-increasing.
    for max_d in (1, 2, 5, 8), d in 0:max_d
        @test separation_decay(nothing, d, max_d) == 1
    end
    @test separation_decay(nothing, 0.5, 3) == separation_decay(nothing, 0, 3)
    @test separation_decay(nothing, 2, 3) == separation_decay(nothing, 2, 99)
    # It satisfies the contract by construction, so it opts out of the probe with the other
    # shipped members -- and would pass it if it did not.
    @test isnothing(PortfolioOptimisers.assert_separation_decay(nothing, 0:3, 3))
    # The probe of the fallback reads `f(0) > 0`, monotone non-increasing and non-negative.
    fs = separation_decay.(nothing, 0:3, 3)
    @test fs[1] > 0 && issorted(fs; rev = true) && all(>=(0), fs)

    # The name is about the fall-off alone: the budget still cuts, so what comes out is an
    # indicator of the neighbourhood the budget selects and not a matrix of ones.
    for n in (1, 2, 3)
        pl = NetworkEstimator(; sep = HopCount(; n = n))
        Z = phylogeny_features(Proximity(; decay = nothing), pl, rd.X)
        @test sort(unique(Z)) == [0.0, 1.0]
        @test Z != ones(NA, NA)
        @test Z == Matrix{Float64}(phylogeny_matrix(pl, rd.X).X) + I
        # The support is the graded variant's, whatever the fall-off -- the budget is the
        # only thing that selects.
        @test (Z .> 0) == (phylogeny_features(Proximity(), pl, rd.X) .> 0)
    end
end

# A decay defined outside the library. `assert_separation_decay` is opt-out: the fallback on
# the abstract type probes, and only the shipped members turn it off.
struct DecayNoTop <: PortfolioOptimisers.AbstractSeparationDecayAlgorithm end
PortfolioOptimisers.separation_decay(::DecayNoTop, d, max_d) = d + 1
struct DecayZeroAtZero <: PortfolioOptimisers.AbstractSeparationDecayAlgorithm end
PortfolioOptimisers.separation_decay(::DecayZeroAtZero, d, max_d) = -float(d)
struct DecayNonMonotone <: PortfolioOptimisers.AbstractSeparationDecayAlgorithm end
PortfolioOptimisers.separation_decay(::DecayNonMonotone, d, max_d) = d == 1 ? 0.1 : 1.0
struct DecayInfinite <: PortfolioOptimisers.AbstractSeparationDecayAlgorithm end
PortfolioOptimisers.separation_decay(::DecayInfinite, d, max_d) = iszero(d) ? Inf : 1.0
struct DecayFine <: PortfolioOptimisers.AbstractSeparationDecayAlgorithm end
PortfolioOptimisers.separation_decay(::DecayFine, d, max_d) = inv(2.0^d)
# Goes negative at `d = 2`, so a probe over `0:3` walks straight into it.
struct DecayNegativeInLoop <: PortfolioOptimisers.AbstractSeparationDecayAlgorithm end
PortfolioOptimisers.separation_decay(::DecayNegativeInLoop, d, max_d) = 1.0 - d
# Non-negative everywhere `0:1` looks, negative by `d = 3`. Only the endpoint catches it.
struct DecayNegativeAtBudget <: PortfolioOptimisers.AbstractSeparationDecayAlgorithm end
PortfolioOptimisers.separation_decay(::DecayNegativeAtBudget, d, max_d) = 1.0 - d / 2

@testset "The contract is enforced on extensions, not merely documented" begin
    # `Proximity`'s diagonal comes out of the decay itself, so a member that is not
    # maximal at `d = 0` silently produces the structural-equivalence matrix the diagonal
    # exists to prevent -- see the diagonal testset above. Hence a *probing* fallback.
    @test_throws DomainError PortfolioOptimisers.assert_separation_decay(DecayNoTop(), 0:3,
                                                                         3)
    @test_throws DomainError PortfolioOptimisers.assert_separation_decay(DecayZeroAtZero(),
                                                                         0:3, 3)
    @test_throws DomainError PortfolioOptimisers.assert_separation_decay(DecayNonMonotone(),
                                                                         0:3, 3)
    @test_throws DomainError PortfolioOptimisers.assert_separation_decay(DecayInfinite(),
                                                                         0:3, 3)
    @test isnothing(PortfolioOptimisers.assert_separation_decay(DecayFine(), 0:3, 3))
    # The probe does not depend on the caller handing it sorted separations.
    @test_throws DomainError PortfolioOptimisers.assert_separation_decay(DecayNonMonotone(),
                                                                         [3, 0, 2, 1], 3)
    @test isnothing(PortfolioOptimisers.assert_separation_decay(DecayFine(), [3, 0, 2, 1],
                                                                3))
    # `0` is the unreachable sentinel, so a negative score inside the budget would put a
    # *reachable* pair below an *unreachable* one. Caught at a probed `d`...
    @test_throws DomainError PortfolioOptimisers.assert_separation_decay(DecayNegativeInLoop(),
                                                                         0:3, 3)
    # ...and caught at `max_d` when `ds` stops short of it, which is what makes the extra
    # out-of-loop evaluation load-bearing rather than redundant: every probed value here is
    # non-negative, and a weighted separation can never hand the probe an exhaustive `ds`.
    @test all(>=(0),
              PortfolioOptimisers.separation_decay.(Ref(DecayNegativeAtBudget()), 0:1, 3))
    @test_throws DomainError PortfolioOptimisers.assert_separation_decay(DecayNegativeAtBudget(),
                                                                         0:1, 3)
    # Non-negative, *not* strictly positive: a decay bottoming out at zero inside the budget
    # says "no relatedness", which is what an unreachable pair says too.
    @test PortfolioOptimisers.separation_decay(DecayNegativeInLoop(), 1, 1) == 0
    @test isnothing(PortfolioOptimisers.assert_separation_decay(DecayNegativeInLoop(), 0:1,
                                                                1))

    # The shipped members opt out, so the check costs nothing for what ships.
    for dk in (LinearDecay(), ExponentialDecay(), ReciprocalDecay())
        @test isnothing(PortfolioOptimisers.assert_separation_decay(dk, 0:3, 3))
    end
    # And they would pass the probe if they did not: `LinearDecay` is negative above
    # `max_d + 1`, but the clause is scoped to the budget, so nothing there is violated.
    @test PortfolioOptimisers.separation_decay(LinearDecay(), 5, 3) == -1
    for dk in (LinearDecay(), ExponentialDecay(), ReciprocalDecay()), max_d in (1, 3, 8)
        @test isnothing(invoke(PortfolioOptimisers.assert_separation_decay,
                               Tuple{PortfolioOptimisers.AbstractSeparationDecayAlgorithm,
                                     Any, Number}, dk, 0:max_d, max_d))
    end

    # It fires from the kernel too, before the `assets^2` loop rather than inside it.
    @test_throws DomainError phylogeny_features(Proximity(; decay = DecayNoTop()), NTE,
                                                rd.X)
    # And a well-behaved outside member just works -- the family is open.
    Zx = phylogeny_features(Proximity(; decay = DecayFine()), NTE, rd.X)
    @test all(==(1.0), diag(Zx))
    @test sort(unique(Zx)) == [0.0, 0.25, 0.5, 1.0]
end

@testset "Proximity carries the decay, and linear is unchanged" begin
    @test Proximity().decay == LinearDecay()
    @test Proximity(; decay = ExponentialDecay()).decay == ExponentialDecay()
    # The field is bound by type rather than checked at runtime, so a non-decay is refused
    # at construction.
    @test_throws TypeError Proximity(; decay = 2.0)

    # Linear reproduces the hardcoded fall-off `Proximity` shipped before the decay
    # family existed, re-derived here from the graph rather than paraphrased. Verified
    # bit-for-bit against the pre-change output over 17 matrices -- four graph algorithms,
    # budgets 1 to 8, full universe and a slice -- on issue #197.
    G = PortfolioOptimisers.Graphs
    for n in (1, 2, 3, 5)
        pl = NetworkEstimator(; sep = HopCount(; n = n))
        g = G.SimpleGraph(PortfolioOptimisers.calc_adjacency(pl, rd.X; dims = 1))
        ref = zeros(Float64, NA, NA)
        for v in 1:NA
            h = G.gdistances(g, v)
            for u in 1:NA
                ref[u, v] = ifelse(h[u] <= n, Float64(n + 1 - h[u]), 0.0)
            end
        end
        @test phylogeny_features(Proximity(), pl, rd.X) == ref
        @test phylogeny_features(Proximity(; decay = LinearDecay()), pl, rd.X) == ref
    end

    # A different decay changes the values, not which pairs are inside the budget: the
    # support is the binary variant's, whatever the fall-off.
    Zb = phylogeny_features(Proximity(; decay = nothing), NTE, rd.X)
    for dk in
        (LinearDecay(), ExponentialDecay(; rate = 0.5), ExponentialDecay(; rate = 3.0),
         ReciprocalDecay(), ReciprocalDecay(; power = 2.0))
        Z = phylogeny_features(Proximity(; decay = dk), NTE, rd.X)
        @test isa(Z, Matrix{Float64})             # the gemm path still
        @test issymmetric(Z)
        @test (Z .> 0) == (Zb .> 0)
        @test all(==(separation_decay(dk, 0, NTE.sep.n.val)), diag(Z))
        @test maximum(Z) == separation_decay(dk, 0, NTE.sep.n.val)
    end

    # The exponential's fall-off, read off the matrix: the score at each hop level is
    # `exp(-rate * hops)`, and the diagonal is 1 rather than `n + 1`.
    Zg = phylogeny_features(Proximity(), NTE, rd.X)
    Ze = phylogeny_features(Proximity(; decay = ExponentialDecay(; rate = 0.9)), NTE, rd.X)
    for h in 0:(NTE.sep.n.val)
        m = Zg .== NTE.sep.n.val + 1 - h
        @test any(m)
        @test all(≈(exp(-0.9 * h)), Ze[m])
    end
    @test all(==(1.0), diag(Ze))
    # Sharper fall-off really is sharper: the same pairs, further apart in score.
    Zs = phylogeny_features(Proximity(; decay = ExponentialDecay(; rate = 3.0)), NTE, rd.X)
    far = Zg .== 1.0                              # exactly `n` hops away
    @test all(Zs[far] .< Ze[far])
end

@testset "An unreachable pair scores zero without evaluating the decay" begin
    # Two disjoint edges: 1-2 and 3-4. Every cross-component pair is unreachable, which
    # `gdistances` reports as `typemax(Int)`. Every structure a shipped estimator can build
    # is connected -- a spanning tree or a PMFG -- so a disconnected one is handed to the
    # kernels directly. That is what the graph-taking entry points are for, and it is why no
    # test double subtypes `AbstractNetworkEstimator` to answer `calc_adjacency` any more.
    G = PortfolioOptimisers.Graphs
    A = [0 1 0 0; 1 0 0 0; 0 0 0 1; 0 0 1 0]
    g = PortfolioOptimisers.separation_graph(HopCount(), G.SimpleGraph(A))
    @test G.gdistances(g, 1)[3] == typemax(Int)
    # `separation_matrix` passes the sentinel through unrepaired, which is what makes
    # `is_related` the guard rather than a tidy-up.
    dd = separation_matrix(HopCount(), g)
    @test dd[1, 3] == typemax(Int)
    @test dd[1, 2] == 1
    # The sentinel is not a separation, whatever the budget says. `isfinite` alone would
    # admit it, which is the whole reason the test belongs to the family.
    @test isfinite(dd[1, 3])
    @test !PortfolioOptimisers.is_reachable(HopCount(), dd[1, 3])
    @test !PortfolioOptimisers.is_related(HopCount(), dd[1, 3], typemax(Int))
    @test PortfolioOptimisers.is_related(HopCount(), dd[1, 2], 1)

    # The budget comparison must *short-circuit*, not merely select: `ifelse` evaluates both
    # branches, and `ReciprocalDecay` overflows `1 + d` at `typemax(Int)` -- for a fractional
    # power that is a `DomainError` rather than a discarded number.
    @test_throws DomainError inv((1 + typemax(Int))^0.5)
    dk = ReciprocalDecay(; power = 0.5)
    Zr = PortfolioOptimisers._proximity_features(Proximity(; decay = dk), HopCount(; n = 1),
                                                 dd, 1, Float64)
    @test Zr[1, 3] == 0.0
    @test Zr[1, 2] == separation_decay(dk, 1, 1) == inv(sqrt(2))
    @test all(==(1.0), diag(Zr))
    # And the same for a beyond-budget but reachable pair, which is the other zero.
    Ap = [0 1 0; 1 0 1; 0 1 0]
    dp = separation_matrix(HopCount(),
                           PortfolioOptimisers.separation_graph(HopCount(),
                                                                G.SimpleGraph(Ap)))
    Zp = PortfolioOptimisers._proximity_features(Proximity(; decay = dk), HopCount(; n = 1),
                                                 dp, 1, Float64)
    @test Zp[1, 3] == 0.0
    @test Zp[1, 2] == inv(sqrt(2))
end

# A weighted graph chosen by the test, driving both separations over the same structure --
# which is what lets them be compared at all. The kernels take the structure, so this is two
# helpers rather than an `AbstractNetworkEstimator` that answers internal generics: the
# weighted graph is what a `PathLength` measures over, and `separation_graph` binarises it
# for a `HopCount`. `NetworkEstimator()` stands in `separation_budget`'s inert slot.
const SWG = PortfolioOptimisers.SimpleWeightedGraphs
fixed_graph(::PathLength, W::Matrix{Float64}) = SWG.SimpleWeightedGraph(W)
function fixed_graph(sep::HopCount, W::Matrix{Float64})
    return PortfolioOptimisers.separation_graph(sep, SWG.SimpleWeightedGraph(W))
end
function fixed_features(alg::Proximity, sep, W::Matrix{Float64})
    g = fixed_graph(sep, W)
    d = separation_matrix(sep, g)
    return PortfolioOptimisers._proximity_features(alg, sep, d,
                                                   separation_budget(sep,
                                                                     NetworkEstimator(), d),
                                                   Float64)
end
# 1 - 2 - 3 - 4 with a long shortcut 1 - 3. Hops call `(1, 3)` adjacent and `(2, 4)` two
# apart; path lengths call `(2, 4)` the closer of the two. Constructed rather than found:
# over twenty real assets the two separations strictly invert 0.16% of pairs of pairs on a
# minimum spanning tree and *none at all* on a PMFG, so sampling would prove nothing.
const WX = [0.0 1.0 5.0 0.0; 1.0 0.0 1.0 0.0; 5.0 1.0 0.0 0.1; 0.0 0.0 0.1 0.0]

@testset "PathLength measures the structure the hop count counts" begin
    @test isa(PathLength(), PortfolioOptimisers.AbstractSeparationAlgorithm)
    @test isnothing(PathLength().max_d)
    @test PathLength(; max_d = 0.5).max_d == 0.5
    @test isa(NetworkEstimator(; sep = PathLength()), NetworkEstimator)
    # A budget of zero keeps nothing but the diagonal, so it is refused as `HopCount`'s is.
    @test_throws DomainError PathLength(; max_d = 0)
    @test_throws DomainError PathLength(; max_d = -1.5)
    @test_throws DomainError PathLength(; max_d = NaN)

    nt = NetworkEstimator(; sep = PathLength())
    np = NetworkEstimator(; graph = MaximumDistanceSimilarity(), sep = PathLength())
    dt = separation_matrix(nt.sep, nt, rd.X; dims = 1)
    @test isa(dt, Matrix{Float64})
    @test size(dt) == (NA, NA)
    @test issymmetric(dt)
    @test all(iszero, diag(dt))                   # the diagonal is zero, not the sentinel

    # The oracle for both branches: the path runs over the *distances* on the structure's
    # own edge set. On the tree branch the structure already carries them, so the two graph
    # builders return the same graph.
    G = PortfolioOptimisers.Graphs
    gt = PortfolioOptimisers.calc_distance_weighted_graph(nt, rd.X; dims = 1)
    @test gt == PortfolioOptimisers.calc_weighted_adjacency_graph(nt, rd.X; dims = 1)
    @test dt == G.floyd_warshall_shortest_paths(gt).dists

    # On the PMFG branch the structure is selected by similarity and then re-weighted: same
    # edges, different values. Both halves are checked, because either alone would pass on a
    # graph that had quietly changed shape.
    gp = PortfolioOptimisers.calc_distance_weighted_graph(np, rd.X; dims = 1)
    Ap = PortfolioOptimisers.calc_adjacency(np, rd.X; dims = 1)
    Wp = Matrix(G.adjacency_matrix(gp))
    @test (Wp .!= 0) == (Matrix(Ap) .!= 0)
    _, Dp = PortfolioOptimisers.cor_and_dist(np.de, np.ce, rd.X; dims = 1)
    @test all(Wp[i, k] == Dp[i, k] for i in 1:NA, k in 1:NA if Wp[i, k] != 0)

    # And it is emphatically *not* the PMFG's own weights. A path over similarities
    # minimises total similarity, so it prefers the route through the weakest links -- yet
    # it correlates 0.95 to 0.97 with the right answer, which is why the check is an
    # equality against `D` and not a plausibility test.
    gs = PortfolioOptimisers.calc_weighted_adjacency_graph(np, rd.X; dims = 1)
    Ws = Matrix(G.adjacency_matrix(gs))
    @test maximum(Wp) < minimum(Ws[Ws .!= 0])     # distances below every similarity here
    @test separation_matrix(np.sep, np, rd.X; dims = 1) !=
          G.floyd_warshall_shortest_paths(gs).dists
    up = [i < k for i in 1:NA, k in 1:NA]
    rs = StatsBase.cor(separation_matrix(np.sep, np, rd.X; dims = 1)[up],
                       G.floyd_warshall_shortest_paths(gs).dists[up])
    @test 0.95 <= round(rs; digits = 2) <= 0.97
end

@testset "The two separations order the same graph differently" begin
    dp = separation_matrix(PathLength(), fixed_graph(PathLength(), WX))
    dh = separation_matrix(HopCount(), fixed_graph(HopCount(), WX))
    @test dp == [0.0 1.0 2.0 2.1; 1.0 0.0 1.0 1.1; 2.0 1.0 0.0 0.1; 2.1 1.1 0.1 0.0]
    @test dh == [0 1 1 2; 1 0 1 2; 1 1 0 1; 2 2 1 0]

    # The inversion, stated as the pair-of-pairs comparison it is: hops rank `(1, 3)` closer
    # than `(2, 4)`, path lengths rank them the other way round.
    @test dh[1, 3] < dh[2, 4]
    @test dp[1, 3] > dp[2, 4]
    # The shortcut is on the graph and is not the shortest path: 5.0 direct against 2.0
    # through vertex 2. Weights select the route, they do not merely label it.
    @test WX[1, 3] == 5.0
    @test dp[1, 3] == WX[1, 2] + WX[2, 3]

    # And the inversion survives into `Z`, which is the only place a consumer sees it.
    Zp = fixed_features(Proximity(), PathLength(), WX)
    Zh = fixed_features(Proximity(), HopCount(; n = 2), WX)
    @test Zp[1, 3] < Zp[2, 4]
    @test Zh[1, 3] > Zh[2, 4]
    # The scales are not comparable either: the budgets are in different units, so the
    # diagonal is `delta + 1` on one and `n + 1` on the other.
    @test all(==(2.1 + 1), diag(Zp))
    @test all(==(2 + 1), diag(Zh))
end

@testset "On the fixture the two separations agree by the numbers PathLength states" begin
    # The docstring of `PathLength` states a Pearson correlation of 0.99 on the tree and 0.97
    # to 0.98 on a PMFG, 0.16% of the pairs of pairs in the opposite order on the tree, and
    # none on a PMFG. An earlier text said 0.95 to 0.98 on a PMFG.
    up = [i < k for i in 1:NA, k in 1:NA]
    function agreement(alg)
        nh = if isnothing(alg)
            NetworkEstimator(; sep = HopCount())
        else
            NetworkEstimator(; graph = alg, sep = HopCount())
        end
        np = if isnothing(alg)
            NetworkEstimator(; sep = PathLength())
        else
            NetworkEstimator(; graph = alg, sep = PathLength())
        end
        a = Float64.(separation_matrix(nh.sep, nh, rd.X; dims = 1)[up])
        b = separation_matrix(np.sep, np, rd.X; dims = 1)[up]
        m = length(a)
        inverted = count(((a[i] < a[k]) && (b[i] > b[k])) ||
                             ((a[i] > a[k]) && (b[i] < b[k])) for i in 1:m
                         for k in (i + 1):m)
        return StatsBase.cor(a, b), inverted / binomial(m, 2)
    end
    r, f = agreement(nothing)
    @test round(r; digits = 2) == 0.99
    @test round(100 * f; digits = 2) == 0.16
    for alg in (MaximumDistanceSimilarity(), ExponentialSimilarity(),
                GeneralExponentialSimilarity(), ComplementSimilarity())
        r, f = agreement(alg)
        @test 0.97 <= round(r; digits = 2) <= 0.98
        @test iszero(f)
    end
end

@testset "The budget is the observed diameter, and a chosen one is capped by it" begin
    nte = NetworkEstimator()
    d = separation_matrix(PathLength(), fixed_graph(PathLength(), WX))
    @test separation_budget(PathLength(), nte, d) == 2.1 == maximum(d)
    # A number below the diameter is used as given -- that is what buys fold-stability.
    @test separation_budget(PathLength(; max_d = 1.0), nte, d) == 1.0
    # Above it, the clamp bites. It truncates nothing, since no pair sits beyond 2.1; it
    # keeps `LinearDecay`'s scale top off a number the graph never reaches.
    @test separation_budget(PathLength(; max_d = 100.0), nte, d) == 2.1
    @test all(==(2.1 + 1),
              diag(fixed_features(Proximity(), PathLength(; max_d = 100.0), WX)))

    # `HopCount` is handed the same matrix and still pays nothing for it: its budget is
    # configured, so no reduction over `d` happens on that path at all.
    @test separation_budget(HopCount(; n = 3), nte, d) == 3

    # An epsilon-ball: the budget cuts, the decay does not fall off. Newly expressible, and
    # what the flat decay `nothing` is for.
    Zb = fixed_features(Proximity(; decay = nothing), PathLength(; max_d = 1.2), WX)
    @test sort(unique(Zb)) == [0.0, 1.0]
    @test Zb == Float64[(d[i, k] <= 1.2) for i in 1:4, k in 1:4]
    @test Zb[1, 3] == 0.0                         # 2.0 away, outside the ball
    @test Zb[2, 4] == 1.0                         # 1.1 away, inside it
end

@testset "An unreachable weighted pair is Inf, and the budget still guards the decay" begin
    # Two components, 1 - 2 and 3 - 4. `floyd_warshall_shortest_paths` reports `typemax(T)`,
    # which on `Float64` weights is `Inf` -- a sentinel the arithmetic tolerates, unlike the
    # hop count's `typemax(Int)`.
    Wd = [0.0 1.0 0.0 0.0; 1.0 0.0 0.0 0.0; 0.0 0.0 0.0 2.0; 0.0 0.0 2.0 0.0]
    nte = NetworkEstimator()
    d = separation_matrix(PathLength(), fixed_graph(PathLength(), Wd))
    @test d[1, 3] == Inf
    @test d[3, 4] == 2.0

    # The sentinel is excluded from the diameter rather than repaired into it. Taking it
    # would make the budget `Inf`, and `LinearDecay` then scores `Inf` at every separation.
    @test separation_budget(PathLength(), nte, d) == 2.0
    @test separation_decay(LinearDecay(), 1.0, Inf) == Inf

    # So the budget comparison is load-bearing under a weighted separation too, for the
    # opposite reason to the hop count's: `LinearDecay` at the sentinel is `-Inf`, not an
    # overflow, and `-Inf` would sort every unreachable pair below every reachable one.
    @test separation_decay(LinearDecay(), Inf, 2.0) == -Inf
    Z = fixed_features(Proximity(), PathLength(), Wd)
    @test Z[1, 3] == 0.0
    @test Z[1, 2] == 2.0 + 1 - 1.0
    @test all(==(3.0), diag(Z))

    # A graph with no edges at all is the degenerate end of the same rule: the diameter is
    # zero, every pair is unreachable, and the honest answer is the identity.
    Wn = zeros(Float64, 4, 4)
    gn = fixed_graph(PathLength(), Wn)
    @test separation_budget(PathLength(), nte, separation_matrix(PathLength(), gn)) == 0.0
    @test fixed_features(Proximity(), PathLength(), Wn) == Matrix{Float64}(I, 4, 4)
end

@testset "PathLength drives the whole feature-prior path" begin
    for (alg, sep) in Iterators.product((Proximity(), Proximity(; decay = nothing),
                                         Proximity(; decay = ExponentialDecay(; rate = 0.8)),
                                         Proximity(; decay = ReciprocalDecay())),
                                        (PathLength(), PathLength(; max_d = 0.5)))
        pl = NetworkEstimator(; sep = sep)
        Z = phylogeny_features(alg, pl, rd.X)
        @test isa(Z, Matrix{Float64})             # the gemm path, as for every other kernel
        @test size(Z) == (NA, NA)
        @test issymmetric(Z)
        @test all(isfinite, Z)
        @test all(>(0), diag(Z))                  # the diagonal is the top of the scale
        @test maximum(Z) == first(diag(Z))
        @test proxmat(PhylogenyPanel(; pl = pl, proximity = alg), rd, rd.X) == Z
    end

    # `max_d = nothing` reaches the whole connected component, so a flat decay over a graph
    # that is connected by construction is the matrix of ones -- and a chosen budget is what
    # makes it selective again.
    pl = NetworkEstimator(; sep = PathLength())
    @test phylogeny_features(Proximity(; decay = nothing), pl, rd.X) == ones(NA, NA)
    @test any(iszero,
              phylogeny_features(Proximity(; decay = nothing),
                                 NetworkEstimator(; sep = PathLength(; max_d = 0.5)), rd.X))

    # `sep` is the estimator's, not the algorithm's, so a clustering source has no `sep` to
    # be inert -- swapping the separation cannot change a partition's answer because a
    # partition never reaches this kernel's separation branch.
    @test phylogeny_features(Proximity(), CLE, rd.X) ==
          Matrix{Float64}(phylogeny_matrix(CLE, rd.X).X) + I

    # `decay = nothing` is the neighbourhood indicator, so it must equal the phylogeny matrix with
    # the diagonal restored -- on *both* separations. #238 established the equality for a
    # hop count; the radius ball now has to satisfy it too, and it is not a coincidence:
    # both sides threshold the same separations at the same budget.
    for alg in (KruskalTree(), MaximumDistanceSimilarity()),
        sep in (HopCount(; n = 2), PathLength(), PathLength(; max_d = 0.5))

        pl = NetworkEstimator(; graph = alg, sep = sep)
        @test phylogeny_features(Proximity(; decay = nothing), pl, rd.X) ==
              Matrix{Float64}(phylogeny_matrix(pl, rd.X).X) + I
    end
end

@testset "The docstrings of 09_AssetPanelEstimators.jl against numbers" begin
    PO = PortfolioOptimisers
    G = PO.Graphs
    decays = (LinearDecay(), ExponentialDecay(; rate = 0.7), ReciprocalDecay(; power = 1.5),
              nothing)
    fdecay(::LinearDecay, d, B) = B + 1 - d
    fdecay(::ExponentialDecay, d, B) = exp(-0.7 * d)
    fdecay(::ReciprocalDecay, d, B) = (1 + d)^(-1.5)
    fdecay(::Nothing, d, B) = 1.0

    # Issue #1972 removed the integer case: integer data convert at the carrier.
    # A float type is kept.
    @test isa(phylogeny_features(Proximity(; decay = ExponentialDecay()), NTE,
                                 Float32.(rd.X)), Matrix{Float32})
    @test isa(phylogeny_features(Proximity(), CLE, Float32.(rd.X)), Matrix{Float32})

    # The graph form of `Proximity`, under a path length, against a Floyd-Warshall
    # separation matrix of the same structure and each decay written out.
    for dk in decays, dmx in (nothing, 0.5, 2.0)
        sep = PathLength(; max_d = dmx)
        pl = NetworkEstimator(; sep = sep)
        g = PO.separation_graph(sep, pl, rd.X; dims = 1)
        D = G.floyd_warshall_shortest_paths(g, G.weights(g)).dists
        B = isnothing(dmx) ? maximum(D) : min(dmx, maximum(D))
        ref = [D[i, k] <= B ? fdecay(dk, D[i, k], B) : 0.0 for i in 1:NA, k in 1:NA]
        Z = phylogeny_features(Proximity(; decay = dk), pl, rd.X)
        @test isapprox(Z, ref; rtol = 1e-14)
        @test all(==(fdecay(dk, 0.0, B)), diag(Z))
    end

    # The partition form: one where two assets share a cluster, zero otherwise, whatever
    # the algorithm.
    cl = clusterise(CLE, rd.X)
    asg = Clustering.cutree(cl.res; k = cl.k)
    ref = [Float64(asg[i] == asg[k]) for i in 1:NA, k in 1:NA]
    @test phylogeny_features(Proximity(), CLE, rd.X) == ref
    @test phylogeny_features(Proximity(; decay = ExponentialDecay()), CLE, rd.X) == ref

    # `PhylogenyPanel`'s table and the linear figures under the default one-hop budget,
    # graded by the kernel on the path 1 - 2 - 3.
    de = FeatureDistance()
    d3 = Float64[0 1 2; 1 0 1; 2 1 0]
    Z1 = PO._proximity_features(Proximity(), HopCount(), d3, 1, Float64)
    @test Z1 == Float64[2 1 0; 1 2 1; 0 1 2]
    D1 = distance(de, Z1)
    @test round(D1[1, 3]; digits = 3) == 0.632
    @test round(D1[1, 2]; digits = 3) == 0.367
    Zn = PO._proximity_features(Proximity(; decay = nothing), HopCount(), d3, 1, Float64)
    @test Zn == Float64[0 1 0; 1 0 1; 0 1 0] + I
    Dn = distance(de, Zn)
    @test round(Dn[1, 3]; digits = 3) == 0.5
    @test round(Dn[1, 2]; digits = 3) == 0.303
    @test distance(de, Zn - I)[1, 3] == 0.0
    @test round(distance(de, Zn - I)[1, 2]; digits = 3) == 0.707

    # `expand_investable_loadings`: the rows on the mask are `L`, the rows off it are zero,
    # and the observed mask is the mask, row for row.
    rng = StableRNG(848)
    for _ in 1:50
        msk = BitVector(rand(rng, Bool, 9))
        any(msk) || (msk[1] = true)
        L = randn(rng, count(msk), 4)
        vals, omsk = PO.expand_investable_loadings(L, msk)
        if all(msk)
            @test vals === L && isnothing(omsk)
            continue
        end
        @test size(vals) == size(omsk) == (9, 4)
        @test vals[msk, :] == L
        @test all(iszero, vals[.!msk, :])
        @test omsk == repeat(msk, 1, 4)
    end
    # A mask that holds every asset, and no mask at all, both give back `L` unexpanded.
    L = randn(rng, 9, 4)
    @test PO.expand_investable_loadings(L, trues(9)) === (L, nothing)
    @test PO.expand_investable_loadings(L, nothing) === (L, nothing)
end
