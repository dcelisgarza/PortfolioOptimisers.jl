using PortfolioOptimisers, Test, Clustering, CSV, DataFrames, TimeSeries, StableRNGs,
      StatsBase, LinearAlgebra, Clarabel

# An `AbstractDynamicWeights` resolves against whatever window it is handed, so its length
# always matches the collapse's observation axis by construction — which is why it, and not
# a static `AbstractWeights`, is what cross-fold weighting requires. Declared here because
# the library ships no concrete subtype.
struct WindowLengthWeights <: PortfolioOptimisers.AbstractDynamicWeights end
function PortfolioOptimisers.get_observation_weights(::WindowLengthWeights,
                                                     X::PortfolioOptimisers.VecNum;
                                                     kwargs...)
    return aweights(collect(range(1, length(X)) ./ sum(1:length(X))))
end
function PortfolioOptimisers.get_observation_weights(::WindowLengthWeights,
                                                     X::PortfolioOptimisers.MatNum;
                                                     dims::Int = 1, kwargs...)
    T = size(X, dims)
    return aweights(collect(range(1, T) ./ sum(1:T)))
end

include(joinpath(@__DIR__, "asset_panel_fixture.jl"))
const PO = PortfolioOptimisers
@testset "Feature matrix routing" begin
    rd0 = prices_to_returns(price_ingestion(PriceIngestion(),
                                            TimeArray(CSV.File(joinpath(@__DIR__,
                                                                        "./assets/SP500.csv.gz"));
                                                      timestamp = :Date)[(end - 252):end];
                                            F = TimeArray(CSV.File(joinpath(@__DIR__,
                                                                            "./assets/Factors.csv.gz"));
                                                          timestamp = :Date)[(end - 252):end]))
    na = size(rd0.X, 2)
    rng = StableRNG(20260728)
    # The user-supplied carrier. Deliberately unrelated to the returns, so a distance
    # derived from it cannot coincide with a correlation distance by accident.
    Zd = abs.(randn(rng, na, 6))
    nzd = ["z$i" for i in 1:6]
    rd = ReturnsResult(; nx = rd0.nx, X = rd0.X, nf = rd0.nf, F = rd0.F, ts = rd0.ts,
                       pnl = matrix_panel(nzd, Zd))
    # The produced panel: factor loadings, `assets × factors`, built at the point of use.
    ape = RegressionPanel()
    pr_fac = prior(FactorPrior(), rd)
    Zp = PO.panel_field(PO.asset_panel(ape, pr_fac, rd, rd.X), "loadings").vals
    pr_noz = prior(EmpiricalPrior(), rd)
    # A carrier that states no universe beyond the finiteness of its returns holds no panel.
    # `rd0` runs through the layer, and its prices hold no gap, so the layer emits none
    # (ADR 0132, amended by #1882). The fixture with a mask-only panel is built by hand.
    rd_noz = ReturnsResult(; nx = rd0.nx, X = rd0.X, nf = rd0.nf, F = rd0.F, ts = rd0.ts)
    rd_msk = ReturnsResult(; nx = rd0.nx, X = rd0.X, nf = rd0.nf, F = rd0.F, ts = rd0.ts,
                           pnl = AssetPanel(; amsk = trues(size(rd0.X)),
                                            emsk = trues(size(rd0.X))))
    fde = FeatureDistance()
    pde = FeatureDistance(; ape = ape)
    cde = Distance(; transform = CanonicalDistance())
    slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                 check_sol = (; allow_local = true, allow_almost = true),
                 settings = Dict("verbose" => false))

    @testset "The panel reaches the kernel, and the clusters differ" begin
        cle_f = ClustersEstimator(; de = fde)
        cle_c = ClustersEstimator(; de = cde)

        # `nothing` in the `ape` slot reads the panel the data carrier holds.
        clr_d = clusterise(cle_f, rd)
        @test clr_d.D == distance(fde, Zd)
        # And it is genuinely a different clustering from the correlation one, not a
        # relabelling of it — a test that passes on an ignored panel is worthless.
        clr_c = clusterise(cle_c, rd)
        @test clr_d.D != clr_c.D
        @test clr_d.res.merges != clr_c.res.merges

        # A producer is the other route, and the two give different answers, so the slot is
        # doing real work.
        clr_p = clusterise(ClustersEstimator(; de = pde), pr_fac; rd = rd)
        @test clr_p.D == distance(fde, Zp)
        @test clr_p.D != clr_d.D

        # A producer ignores the carrier's panel entirely: it builds its own.
        @test clusterise(ClustersEstimator(; de = pde), pr_fac; rd = rd_noz).D == clr_p.D
    end

    @testset "Every clustering and network consumer is reachable" begin
        # `cor_and_dist`: hierarchical, non-hierarchical, DBHT.
        for alg in (HierarchicalClusteringAlgorithm(), KMeansAlgorithm(), DBHT())
            cle = ClustersEstimator(; de = fde, alg = alg)
            clr = clusterise(cle, rd)
            @test clr.D == distance(fde, Zd)
            @test size(clr.D) == (na, na)
            @test clr.k >= 1
        end
        # `distance`: the tree branch of `calc_adjacency`.
        nte_t = NetworkEstimator(; de = fde, graph = KruskalTree())
        A_f = phylogeny_matrix(nte_t, rd)
        A_c = phylogeny_matrix(NetworkEstimator(; de = cde, graph = KruskalTree()), rd)
        @test A_f.X != A_c.X
        # `cor_and_dist`: the similarity-matrix branch of `calc_adjacency`.
        nte_s = NetworkEstimator(; de = fde, graph = MaximumDistanceSimilarity())
        @test phylogeny_matrix(nte_s, rd).X != phylogeny_matrix(NetworkEstimator(; de = cde,
                                            graph = MaximumDistanceSimilarity()), rd).X
        # `NetworkClustersEstimator`, both branches.
        for nte in (nte_t, nte_s)
            clr = clusterise(NetworkClustersEstimator(; nte = nte), rd)
            @test clr.D == distance(fde, Zd)
            # A fit finds the `FeatureDistance` of the network that the clustering holds (#1912).
            # Asset 1 holds a placeholder at every label, so no feature of it is readable,
            # and the fit drops it as a non-investable asset: it gets no weight, and the
            # others get the weights of the fit on the returns data without it.
            o = trues(na, size(Zd, 2))
            o[1, :] .= false
            rd_hole = ReturnsResult(; nx = rd0.nx, X = rd0.X, nf = rd0.nf, F = rd0.F,
                                    ts = rd0.ts,
                                    pnl = AssetPanel(;
                                                     pf = [TensorPanelField(; name = "z",
                                                                            axis = "factor",
                                                                            labels = nzd,
                                                                            vals = Zd,
                                                                            omsk = o,
                                                                            pmsk = .!o)]))
            hrp = HierarchicalRiskParity(;
                                         ser = HierarchicalSeriation(;
                                                                     cle = NetworkClustersEstimator(;
                                                                                                    nte = nte)))
            res_hole = optimise(hrp, rd_hole)
            res_view = optimise(hrp, PO.port_opt_view(rd_hole, 2:na))
            @test iszero(res_hole.w[1])
            @test isapprox(sum(res_hole.w), 1)
            @test res_hole.w[2:end] ≈ res_view.w
        end
        # `logo!`'s `distance(je.de, S, X)`: the second positional is a *similarity
        # matrix*, which is why the three-argument method must not bound it. `logo!` is
        # called from matrix processing, which has no carrier, so a `FeatureDistance`
        # there is unreachable by construction — and says so rather than silently using
        # the returns.
        sigma = pr_noz.sigma
        S = StatsBase.cov2cor(sigma, sqrt.(diag(sigma)))
        @test distance(cde, S, rd0.X) isa Matrix
        @test_throws PortfolioOptimisers.IsNothingError distance(fde, S, rd0.X)
        @test_throws PortfolioOptimisers.IsNothingError PortfolioOptimisers.logo(LoGo(;
                                                                                      de = fde),
                                                                                 copy(sigma),
                                                                                 rd0.X)

        # Constraint generation gets its features for free, through the same bridge.
        plc = SemiDefinitePhylogenyEstimator(; pl = nte_t)
        @test phylogeny_constraints(plc, rd).A == A_f.X
        cte = CentralityEstimator(; pl = nte_t)
        @test centrality_vector(cte, rd).X != centrality_vector(CentralityEstimator(;
                                                pl = NetworkEstimator(; de = cde,
                                                                      graph = KruskalTree())),
                            rd).X
        @test asset_phylogeny(nte_t, fill(inv(na), na), rd) isa Number
        @test average_centrality(cte, fill(inv(na), na), rd) isa Number
    end

    @testset "An absent panel throws, and the message names the cause" begin
        cle = ClustersEstimator(; de = fde)

        # 1. No carrier at all: driven straight from a returns matrix.
        e = try
            clusterise(cle, rd0.X)
        catch err
            err
        end
        @test isa(e, PortfolioOptimisers.IsNothingError)
        @test occursin("ReturnsResult", e.msg)
        @test occursin("RegressionPanel", e.msg)

        # 2. A carrier that holds no panel, in either slot.
        for (pr, rdx) in ((rd_noz, nothing), (rd_noz, rd_noz))
            e = try
                isnothing(rdx) ? clusterise(cle, pr) : clusterise(cle, pr; rd = rdx)
            catch err
                err
            end
            @test isa(e, PortfolioOptimisers.IsNothingError)
            @test occursin("asset_panel", e.msg)
        end

        # 2b. A carrier of gapped prices holds a panel with no Panel Field, which is the
        # layer's common case: a caller holding only prices has no market capitalisation
        # and no sector. Such a panel states a universe and carries no feature data, and
        # the refusal names that cause — the panel, the Feature Matrix and `asset_panel` —
        # rather than the emptiness of the matrix it would otherwise have derived. Issue
        # #1003. Its Panel Fields are `nothing`, never an empty vector (#1882).
        @test isnothing(rd0.pnl)
        @test isnothing(rd_msk.pnl.pf)
        e = try
            clusterise(cle, rd_msk)
        catch err
            err
        end
        @test isa(e, PortfolioOptimisers.IsNothingError)
        @test occursin("Panel Field", e.msg)
        @test occursin("Feature Matrix", e.msg)
        @test occursin("asset_panel", e.msg)
        # The refusal is the resolution's, not the kernel's, so the labels a caller
        # rebuilds refuse with the same message.
        el = try
            feature_labels(rd_msk.pnl)
        catch err
            err
        end
        @test isa(el, PortfolioOptimisers.IsNothingError)
        @test el.msg == e.msg
        # And it outranks the selector's own emptiness diagnostic: a `sel` naming a Panel
        # Field a fieldless panel cannot hold is refused for the panel, not for the entry.
        es = try
            feature_matrix(rd_msk.pnl, [nzd[1]])
        catch err
            err
        end
        @test isa(es, PortfolioOptimisers.IsNothingError)
        @test es.msg == e.msg

        # 3. A prior result alone carries no panel at all, and the message says so.
        e = try
            clusterise(cle, pr_noz)
        catch err
            err
        end
        @test isa(e, PortfolioOptimisers.IsNothingError)
        @test occursin("a prior result carries no panel", e.msg)

        # 4. A producer that reads a prior, at a site with none.
        e = try
            clusterise(ClustersEstimator(; de = pde), rd)
        catch err
            err
        end
        @test isa(e, PortfolioOptimisers.IsNothingError)
        @test occursin("PhylogenyPanel", e.msg)

        # A panel that is present but unused stays silent, matching `iv`/`ivpa`/`F`/`B`.
        @test clusterise(ClustersEstimator(; de = cde), rd).D ==
              clusterise(ClustersEstimator(; de = cde), rd_noz).D
    end

    @testset "dims is ignored on the routed path" begin
        # The ambient `dims` describes `X`; a stacked Feature Matrix is canonically
        # assets-major, so the three-argument methods hardcode `dims = 1`.
        cle = ClustersEstimator(; de = fde)
        @test clusterise(cle, rd; dims = 1).D == distance(fde, Zd; dims = 1)
        Zsq = abs.(randn(rng, na, na))
        rd_sq = ReturnsResult(; nx = rd0.nx, X = rd0.X, ts = rd0.ts,
                              pnl = matrix_panel(["z$i" for i in 1:na], Zsq))
        # A square matrix is the only shape where a transposed read would not throw, so it is
        # the only one that can prove `dims` is not consulted.
        @test clusterise(cle, rd_sq; dims = 2).D == distance(fde, Zsq; dims = 1)
        @test clusterise(cle, rd_sq; dims = 2).D != distance(fde, Zsq; dims = 2)
    end

    @testset "The producer slot drives a full optimisation" begin
        hopt_d = HierarchicalOptimiser(; slv = slv)
        hopt_p = HierarchicalOptimiser(; pe = FactorPrior(), slv = slv)
        hopt_c = HierarchicalOptimiser(; slv = slv)
        cle_d = ClustersEstimator(; de = fde)
        cle_p = ClustersEstimator(; de = pde)
        cle_c = ClustersEstimator(; de = cde)
        # The clustering is the seriation's of an HRP or a Schur, and the HERC's own.
        hier(oe, opt, cle) =
            if oe === HierarchicalRiskParity
                oe(; opt = opt, ser = HierarchicalSeriation(; cle = cle))
            else
                oe(; opt = opt, cle = cle)
            end
        # The clusters sit in `res.ser.clr` of an HRP and in `res.clr` of a HERC.
        clr_of(res) = hasproperty(res, :ser) ? res.ser.clr : res.clr
        # The source selector is gone: there is one carrier and one producer slot.
        @test !hasproperty(hopt_d, :z_src)

        for oe in (HierarchicalRiskParity, HierarchicalEqualRiskContribution)
            wd = optimise(hier(oe, hopt_d, cle_d), rd)
            wp = optimise(hier(oe, hopt_p, cle_p), rd)
            wc = optimise(hier(oe, hopt_c, cle_c), rd)
            for res in (wd, wp, wc)
                @test isapprox(sum(res.w), 1)
                @test all(isfinite, res.w)
            end
            # The clusters — hence the weights — actually come from the panel.
            @test clr_of(wd).D == distance(fde, Zd)
            @test clr_of(wp).D == distance(fde, Zp)
            @test wd.w != wc.w
            @test wp.w != wd.w
        end

        # `SchurComplementHierarchicalRiskParity` forwards the field too.
        ws = optimise(SchurComplementHierarchicalRiskParity(; opt = hopt_d,
                                                            ser = HierarchicalSeriation(;
                                                                                        cle = cle_d)),
                      rd)
        @test ws.ser.clr.D == distance(fde, Zd)

        jopt = JuMPOptimiser(; slv = slv)
        @test !hasproperty(jopt, :z_src)
        nco = NestedClustered(; cle = ClustersEstimator(; de = fde),
                              opti = MeanRisk(; opt = jopt), opto = MeanRisk(; opt = jopt))
        @test !hasproperty(nco, :z_src)
        wn = optimise(nco, rd)
        @test wn.clr.D == distance(fde, Zd)
        @test isapprox(sum(wn.w), 1)

        # The producer survives the constructor round trip through `port_opt_view`, which is
        # what keeps it stable across NCO clusters and cross-validation folds.
        i = [1, 3, 5, 7]
        @test PortfolioOptimisers.port_opt_view(hier(HierarchicalRiskParity, hopt_p, cle_p),
                                                i, rd.X).ser.cle.de.ape === ape
    end

    @testset "A constraint-generating JuMPOptimiser routes the panel too" begin
        nte = NetworkEstimator(; de = fde, graph = KruskalTree())
        mr_f = MeanRisk(;
                        opt = JuMPOptimiser(; slv = slv,
                                            ple = SemiDefinitePhylogenyEstimator(;
                                                                                 pl = nte)))
        mr_c = MeanRisk(;
                        opt = JuMPOptimiser(; slv = slv,
                                            ple = SemiDefinitePhylogenyEstimator(;
                                                                                 pl = NetworkEstimator(;
                                                                                                       de = cde,
                                                                                                       graph = KruskalTree()))))
        wf = optimise(mr_f, rd)
        wc = optimise(mr_c, rd)
        @test isapprox(sum(wf.w), 1)
        @test wf.w != wc.w
    end

    @testset "collapse_weights rejects a window-length mismatch" begin
        Z3 = permutedims(abs.(randn(rng, 6, 5, 4)), (2, 3, 1))
        # A static `AbstractWeights` is fixed at construction and outlives the fold. A
        # longer one used to be read positionally, silently giving the oldest weights to
        # the newest observations.
        wlong = pweights(fill(1.0, 8))
        wshort = pweights(fill(1.0, 4))
        wexact = pweights([1.0, 1, 1, 1, 1, 5])
        for alg in (AggregateDistances, AggregateFeatures)
            for w in (wlong, wshort)
                @test_throws DimensionMismatch distance(FeatureDistance(;
                                                                        collapse = alg(;
                                                                                       w = w)),
                                                        Z3)
            end
            @test distance(FeatureDistance(; collapse = alg(; w = wexact)), Z3) isa Matrix
        end
        # An `AbstractDynamicWeights` resolves against the window it is handed, so it is
        # fold-local and correct without a length check firing.
        for alg in (AggregateDistances, AggregateFeatures)
            dw = FeatureDistance(; collapse = alg(; w = WindowLengthWeights()))
            D6 = distance(dw, Z3)
            D3 = distance(dw, Z3[:, :, 4:6])
            @test size(D6) == size(D3) == (5, 5)
            @test D6 != D3
        end
    end

    #=
    An Asset Panel that holds only features can be swallowed whole. One that holds anything
    else -- an observed mask, a one-hot level -- cannot: a distance measured over every
    column is one the caller did not ask for, and it is finite, symmetric and plausible, so
    nothing downstream reports it. `sel` is the cut, and these tests pin what each entry may
    name and what an entry that resolves against nothing does.
    =#
    @testset "sel names Panel Fields, levels, labels and masks" begin
        D_all = distance(fde, Zd; dims = 1)
        D_cut = distance(fde, Zd[:, 1:2]; dims = 1)
        # A panel carrying one of each kind, so every entry form has something to resolve
        # against. `mcap` blanks and `sector` does not, which is what separates the two
        # observed-mask cases. Each blank holds a placeholder (#1631).
        gnum = NumericPanelField(; name = "mcap", vals = [1.0, 2.0, 3.0],
                                 omsk = [true, false, true], pmsk = [false, true, false])
        gcat = CategoricalPanelField(; name = "sector", levels = ["T", "E"],
                                     codes = [1, 2, 1])
        gten = TensorPanelField(; name = "beta", axis = "factor", labels = ["mkt", "smb"],
                                vals = [1.0 2.0; 3.0 4.0; 5.0 6.0],
                                omsk = [true true; true false; true true],
                                pmsk = [false false; false true; false false])
        gpnl = AssetPanel(; pf = [gnum, gcat, gten])

        @testset "construction refuses what cannot be read" begin
            @test isnothing(FeatureDistance().sel)
            @test FeatureDistance().strict === false
            # An empty selection is refused rather than read as "every Panel Field":
            # `nothing` already says that, and a selection that silently widens to the whole
            # panel is the failure `sel` exists to remove.
            @test_throws PortfolioOptimisers.IsEmptyError FeatureDistance(; sel = String[])
            @test_throws ArgumentError FeatureDistance(; sel = ["z1", "z1"])
            # There is no integer entry: every field, level and label carries a name, so a
            # position has nothing to index.
            @test_throws ArgumentError FeatureDistance(; sel = [1, 2])
            @test_throws ArgumentError FeatureDistance(; sel = [""])
            @test_throws ArgumentError FeatureDistance(; sel = ["z1" => :nope])
            @test_throws ArgumentError FeatureDistance(; sel = ["z1" => String[]])
            @test_throws ArgumentError FeatureDistance(; sel = ["z1" => ["a", "a"]])
            @test_throws ArgumentError FeatureDistance(; sel = ["z1" => ["a", ""]])
            @test_throws ArgumentError FeatureDistance(; sel = [1 => "a"])
            @test_throws ArgumentError FeatureDistance(; sel = ["" => "a"])
            @test_throws ArgumentError FeatureDistance(; sel = ["z1" => 1])
        end

        @testset "a nothing selector stacks every Panel Field's values" begin
            @test feature_labels(rd.pnl) == ["z$i" for i in 1:6]
            @test feature_matrix(rd.pnl) == Zd
            @test distance(FeatureDistance(), nothing, rd.X; rd = rd) == D_all
            # A mask is never among them: a bare name, and an absent selector, are the
            # values alone.
            @test feature_labels(gpnl) ==
                  ["mcap", "sector" => "T", "sector" => "E", "beta" => "mkt",
                   "beta" => "smb"]
        end

        @testset "the four entry forms, and the order of sel is the column order" begin
            @test feature_labels(gpnl, ["sector"]) == ["sector" => "T", "sector" => "E"]
            @test feature_labels(gpnl, ["sector" => "E"]) == ["sector" => "E"]
            @test feature_labels(gpnl, ["beta" => ["smb", "mkt"]]) ==
                  ["beta" => "smb", "beta" => "mkt"]
            @test feature_labels(gpnl, ["mcap" => :observed]) == ["mcap" => :observed]
            # Mixed entries are admitted, and the vector's order is the column order.
            sel = ["beta" => "smb", "mcap", "sector" => ["E"], "mcap" => :observed]
            @test feature_labels(gpnl, sel) ==
                  ["beta" => "smb", "mcap", "sector" => "E", "mcap" => :observed]
            # `mcap` and `beta` hold a placeholder at row 2, so their value columns hold `NaN`
            # there (#1508), and the mask column shows the blank.
            @test isequal(feature_matrix(gpnl, sel),
                          [2.0 1.0 0.0 1.0; NaN NaN 1.0 0.0; 6.0 3.0 0.0 1.0])
            @test isequal(feature_matrix(gpnl, reverse(sel)),
                          feature_matrix(gpnl, sel)[:, [4, 3, 2, 1]])
        end

        @testset "a label vector is a selector that rebuilds the same matrix" begin
            for sel in (nothing, ["mcap"], ["sector"], ["beta" => ["smb", "mkt"]],
                        ["mcap" => :observed, "beta" => :observed, "sector"])
                lab = feature_labels(gpnl, sel)
                @test isequal(feature_matrix(gpnl, lab), feature_matrix(gpnl, sel))
                @test feature_labels(gpnl, lab) == lab
            end
        end

        @testset "a Panel Field contributes one observed-mask column" begin
            # One column whatever the kind, and whatever the number of value columns.
            @test size(feature_matrix(gpnl, ["beta" => :observed]), 2) == 1
            @test feature_matrix(gpnl, ["mcap" => :observed]) ==
                  reshape([1.0, 0.0, 1.0], 3, 1)
            # A tensor Panel Field's mask carries a label axis of its own, so its column
            # holds where every label of that asset was observed.
            @test feature_matrix(gpnl, ["beta" => :observed]) ==
                  reshape([1.0, 0.0, 1.0], 3, 1)
            # `omsk === nothing` means the Panel Field cannot blank, so every cell was
            # observed and the column is ones. That holds for a tensor Panel Field too,
            # whose mask would otherwise be reduced over its label axis.
            @test feature_matrix(gpnl, ["sector" => :observed]) == ones(3, 1)
            bare = TensorPanelField(; name = "raw", axis = "factor",
                                    labels = ["mkt", "smb"],
                                    vals = [1.0 2.0; 3.0 4.0; 5.0 6.0])
            @test feature_matrix(AssetPanel(; pf = [bare]), ["raw" => :observed]) ==
                  ones(3, 1)
        end

        @testset "names select the same columns through the routed entry point" begin
            de_cut = FeatureDistance(; sel = ["z1", "z2"])
            @test distance(de_cut, nothing, rd.X; rd = rd) == D_cut
            @test distance(de_cut, nothing, rd.X; rd = rd) != D_all
            S, D = cor_and_dist(de_cut, nothing, rd.X; rd = rd)
            @test D == D_cut
            @test S == PortfolioOptimisers.distance_to_similarity(fde.sim; D = D_cut)
            k = [4, 1, 6]
            @test feature_matrix(rd.pnl, ["z$i" for i in k]) == Zd[:, k]
        end

        @testset "the kernel stacks the rows its collapse reads (#1064)" begin
            # A time-varying panel with one Panel Field of each kind, two of them
            # blanking, and a lifted static classification, so every column writer is
            # cut to `rows` at least once.
            Tt, Nt = 7, 3
            rng = StableRNG(1064)
            ov = rand(rng, Bool, Tt, Nt)
            tv = NumericPanelField(; name = "mcap", vals = abs.(randn(rng, Tt, Nt)) .+ 1,
                                   omsk = ov, pmsk = .!ov)
            ot = permutedims(rand(rng, Bool, Tt, Nt, 2), (2, 3, 1))
            tt = TensorPanelField(; name = "beta", axis = "factor", labels = ["mkt", "smb"],
                                  vals = permutedims(randn(rng, Tt, Nt, 2), (2, 3, 1)),
                                  omsk = ot, pmsk = .!ot)
            tc = PortfolioOptimisers.panel_field_lift(gcat, Tt)
            tpnl = AssetPanel(; pf = [tv, tt, tc], amsk = trues(Tt, Nt),
                              emsk = trues(Tt, Nt))
            @test isa(tc.codes, PortfolioOptimisers.RepeatedObservations)
            sel = ["mcap", "mcap" => :observed, "beta", "beta" => :observed, "sector"]
            Zt = feature_matrix(tpnl, sel)
            @test size(Zt) == (Nt, 7, Tt)
            # `rows` cuts the observation axis alone, keeps it, and every writer agrees
            # with the full stack row for row.
            @test isequal(feature_matrix(tpnl, sel; rows = Tt:Tt), Zt[:, :, Tt:Tt])
            @test isequal(feature_matrix(tpnl, sel; rows = [2, 5]), Zt[:, :, [2, 5]])
            @test isequal(feature_matrix(tpnl, sel; rows = 3:5), Zt[:, :, 3:5])
            @test eltype(feature_matrix(tpnl, sel; rows = Tt:Tt)) == eltype(Zt)
            # The rows must lie on the observation axis, and a static panel has none.
            @test_throws ArgumentError feature_matrix(tpnl, sel; rows = [0, 2])
            @test_throws ArgumentError feature_matrix(tpnl, sel; rows = 1:(Tt + 1))
            # A `Bool` mask is an `AbstractVector{<:Integer}`, and it names the rows it holds
            # `true` at, as `selectdim` reads it. Its length is the observation count and
            # not the stack's, which threw a DimensionMismatch before #845.
            bmsk = [false, true, false, false, true, false, false]
            @test isequal(feature_matrix(tpnl, sel; rows = bmsk), Zt[:, :, [2, 5]])
            @test PortfolioOptimisers.stacked_axes((Tt, Nt), bmsk) == (2, Nt)
            @test_throws ArgumentError feature_matrix(tpnl, sel; rows = [true, false])
            @test_throws ArgumentError feature_matrix(gpnl; rows = 1:1)
            @test isequal(feature_matrix(gpnl; rows = Colon()), feature_matrix(gpnl))
            @test PortfolioOptimisers.stacked_axes((Tt, Nt), Colon()) == (Tt, Nt)
            @test PortfolioOptimisers.stacked_axes((Nt,), Colon()) == (Nt,)
            @test PortfolioOptimisers.stacked_axes((Tt, Nt), 2:3) == (2, Nt)
            # Only the AbstractLastObservation family names its rows, and only on a time-varying panel.
            @test PortfolioOptimisers.collapse_rows(LastRow(), tpnl) == Tt:Tt
            @test PortfolioOptimisers.collapse_rows(LastRow(), gpnl) === Colon()
            for alg in (AggregateFeatures(), AggregateDistances(), StackObservations())
                @test PortfolioOptimisers.collapse_rows(alg, tpnl) === Colon()
            end
            # The routed entry stacks what its collapse reads, with a zero at a placeholder,
            # and the distance it measures is the one the full stack gives on the cells it
            # can read: active, and holding data in each value column (#1508, #1631). With
            # half of the cells blank, a collapse can refuse, and the refusal is the same.
            trd = ReturnsResult(; nx = ["a", "b", "c"], X = randn(rng, Tt, Nt), pnl = tpnl)
            Z0 = feature_matrix(tpnl, sel; placeholder = 0)
            R = PortfolioOptimisers.feature_data_cells(tpnl,
                                                       PortfolioOptimisers.select_fields(tpnl,
                                                                                         sel,
                                                                                         false))
            res(f) =
                try
                    f()
                catch e
                    sprint(showerror, e)
                end
            for alg in
                (LastRow(), LastActiveRow(), AggregateFeatures(), AggregateDistances(),
                 StackObservations())
                de_r = FeatureDistance(; sel = sel, collapse = alg)
                Zr = feature_matrix(de_r, nothing, trd, trd.X)
                rr = PortfolioOptimisers.readable_window_rows(alg, tpnl, R)
                @test size(Zr, 3) == length((1:Tt)[rr])
                @test isequal(Zr, Z0[:, :, rr])
                @test isequal(res(() -> distance(de_r, nothing, trd.X; rd = trd)),
                              res(() -> distance(de_r, Z0; amsk = R, nx = trd.nx)))
            end
            # The labels are untouched by the rows: the rebuild is the measurement
            # column for column.
            de_l = FeatureDistance(; sel = sel)
            @test feature_labels(de_l, nothing, trd, trd.X) == feature_labels(tpnl, sel)
            @test isequal(feature_matrix(tpnl, feature_labels(tpnl, sel); rows = Tt:Tt,
                                         placeholder = 0),
                          feature_matrix(de_l, nothing, trd, trd.X))
        end

        @testset "an unresolvable field, level or label warns and drops, or throws" begin
            @test (@test_logs (:warn,) feature_matrix(rd.pnl, ["z1", "z2", "nope"])) ==
                  Zd[:, 1:2]
            @test_throws ArgumentError feature_matrix(rd.pnl, ["z1", "nope"]; strict = true)
            # A level and a label resolve in their own Panel Field's namespace.
            @test (@test_logs (:warn,) feature_labels(gpnl, ["sector" => "nope", "mcap"])) ==
                  ["mcap"]
            @test_throws ArgumentError feature_matrix(gpnl, ["beta" => ["nope"]];
                                                      strict = true)
            # A numeric Panel Field has no second namespace, so every key paired with it is
            # absent.
            @test_throws ArgumentError feature_matrix(gpnl, ["mcap" => "nope"];
                                                      strict = true)
            # Every entry dropping leaves nothing to measure. That is not a droppable
            # thing, so it throws whatever `strict` says.
            @test_throws PortfolioOptimisers.IsEmptyError feature_matrix(rd.pnl,
                                                                         ["no1", "no2"])
            @test_throws PortfolioOptimisers.IsEmptyError distance(FeatureDistance(;
                                                                                   sel = ["no1"]),
                                                                   nothing, rd.X; rd = rd)
            # Two entries that expand to one column double that column's contribution.
            @test_throws ArgumentError feature_matrix(gpnl, ["sector", "sector" => "T"])
        end

        @testset "dims names the asset axis at the raw-matrix entry point" begin
            # The routed entry point always stacks assets-major, so `dims` is meaningful
            # only where a caller hands a matrix in directly.
            @test distance(fde, permutedims(Zd[:, 1:2]); dims = 2) == D_cut
            Z3s = cat(Zd, 2 * Zd; dims = 3)
            @test distance(fde, Z3s[:, 1:2, :]; dims = 1) ==
                  distance(fde, Z3s[:, 1:2, :]; dims = 1)
        end

        @testset "the square case selects reference assets, not assets" begin
            # When the feature axis is the asset axis, a name is an asset used as a
            # reference column. Every row survives, so the matrix stays assets x assets.
            nxs = ["A", "B", "C"]
            Zsq = [1.0 0.2 0.1; 0.2 1.0 0.7; 0.1 0.7 1.0]
            sq_pnl = asset_panel([TensorPanelInput(; name = "prox", axis = "asset",
                                                   labels = nxs, vals = Zsq)])
            @test PO.features_are_assets(PO.panel_field(sq_pnl, "prox"), nxs)
            rd_sq3 = ReturnsResult(; nx = nxs, X = randn(rng, 40, 3) / 100, pnl = sq_pnl)
            D_sq = distance(FeatureDistance(; sel = ["prox" => ["A", "B"]]), nothing,
                            rd_sq3.X; rd = rd_sq3)
            @test size(D_sq) == (3, 3)
            @test D_sq == distance(fde, Zsq[:, 1:2]; dims = 1)
        end

        @testset "the panel travels whole, and a producer builds its own" begin
            # There is one carrier and one producer slot: the resolution reads either
            # carrier slot, and a producer ignores both panels and builds a fresh one.
            @test PO.asset_panel(nothing, pr_noz, rd, rd.X) === rd.pnl
            @test PO.asset_panel(nothing, rd, nothing, rd.X) === rd.pnl
            @test isdisjoint(feature_labels(PO.asset_panel(ape, pr_fac, rd, rd.X)),
                             feature_labels(rd.pnl))
        end

        @testset "the selector survives the whole routed path" begin
            de_sel = FeatureDistance(; sel = ["z1", "z2"])
            rd_cut = ReturnsResult(; nx = rd.nx, X = rd.X,
                                   pnl = matrix_panel(["z1", "z2"], Zd[:, 1:2]))
            pm_sel = phylogeny_matrix(NetworkEstimator(; de = de_sel), rd)
            pm_ref = phylogeny_matrix(NetworkEstimator(; de = fde), rd_cut)
            pm_all = phylogeny_matrix(NetworkEstimator(; de = fde), rd)
            @test pm_sel.X == pm_ref.X
            @test pm_sel.X != pm_all.X
            # A name the produced panel does not carry cannot resolve: `strict` names the
            # entry that failed, and the default drops every entry and reports an empty
            # selection.
            de_strict = FeatureDistance(; ape = ape, sel = ["z1", "z2"], strict = true)
            @test_throws ArgumentError phylogeny_matrix(NetworkEstimator(; de = de_strict),
                                                        pr_fac; rd = rd)
            @test_throws PortfolioOptimisers.IsEmptyError phylogeny_matrix(NetworkEstimator(;
                                                                                            de = FeatureDistance(;
                                                                                                                 ape = ape,
                                                                                                                 sel = ["z1",
                                                                                                                        "z2"])),
                                                                           pr_fac; rd = rd)
        end

        @testset "factory carries the new fields" begin
            de_sel = FeatureDistance(; ape = ape, sel = ["z1", "z2"], strict = true)
            f = factory(de_sel, pr_noz)
            @test f.sel == de_sel.sel
            @test f.ape == de_sel.ape
            @test f.strict === de_sel.strict
        end
        @testset "the stack's type is the panel's, whichever columns are selected" begin
            # A `0`/`1` column carries no type of its own, so a selection of indicator or
            # mask columns alone takes the panel's type, the promotion over every Panel
            # Field's values, and not a literal `Float64`. Only a panel with no numeric or
            # tensor Panel Field at all falls to `Float64`.
            p32 = asset_panel([NumericPanelInput(; name = "mcap", vals = Float32[1, 2, 3]),
                               CategoricalPanelInput(; name = "sector",
                                                     vals = ["a", "b", "a"])])
            @test eltype(feature_matrix(p32)) === Float32
            @test eltype(feature_matrix(p32, ["sector"])) === Float32
            @test eltype(feature_matrix(p32, ["mcap" => :observed])) === Float32
            @test eltype(feature_matrix(p32, ["sector" => "a", "sector" => :observed])) ===
                  Float32
            pcat = asset_panel([CategoricalPanelInput(; name = "sector",
                                                      vals = ["a", "b", "a"])])
            @test eltype(feature_matrix(pcat)) === Float64
        end
        @testset "a numeric Panel Field paired with a key names the forms it takes" begin
            # A numeric Panel Field has no levels or labels, so the diagnostic says so and
            # names the bare name and `:observed`, rather than "not one of its 0 label(s)".
            err = @test_throws ArgumentError feature_matrix(gpnl, ["mcap" => "nope"];
                                                            strict = true)
            @test occursin("numeric Panel Field", err.value.msg)
            @test occursin(":observed", err.value.msg)
            @test !occursin("0 label", err.value.msg)
        end

        @testset "a LabelGroup entry selects the labels of one group (#1402)" begin
            # Groups interleave with the labels, so the selection must follow the label
            # order and not gather the group's labels from one block.
            tg = TensorPanelField(; name = "expo", axis = "factor",
                                  labels = ["mom12", "val", "mom6", "size"],
                                  groups = ["momentum", "value", "momentum", "size"],
                                  vals = [1.0 2.0 3.0 4.0; 5.0 6.0 7.0 8.0;
                                          9.0 10.0 11.0 12.0])
            tpnl = AssetPanel(; pf = [gnum, gcat, gten, tg])
            mom = ["expo" => LabelGroup("momentum")]
            @test feature_labels(tpnl, mom) == ["expo" => "mom12", "expo" => "mom6"]
            @test feature_matrix(tpnl, mom) ==
                  feature_matrix(tpnl, ["expo" => ["mom12", "mom6"]])
            @test feature_matrix(tpnl, mom) == tg.vals[:, tg.groups .== "momentum"]
            # The labels are a selector that rebuilds the matrix.
            @test feature_matrix(tpnl, feature_labels(tpnl, mom)) ==
                  feature_matrix(tpnl, mom)
            # Two groups take two entries, in the order sel writes them, beside other forms.
            sel = ["expo" => LabelGroup("size"), "mcap", "expo" => LabelGroup("momentum")]
            @test feature_labels(tpnl, sel) ==
                  ["expo" => "size", "mcap", "expo" => "mom12", "expo" => "mom6"]
            # `mcap` holds a placeholder at row 2, so it holds `NaN` there (#1508).
            @test isequal(feature_matrix(tpnl, sel),
                          [4.0 1.0 1.0 3.0; 8.0 NaN 5.0 7.0; 12.0 3.0 9.0 11.0])
            # The time-varying shape selects the same labels on every observation, and the
            # documented slice of the values by group is the same array.
            tv = TensorPanelField(; name = "expo", axis = "factor", labels = tg.labels,
                                  groups = tg.groups,
                                  vals = reshape(collect(1.0:24.0), 3, 4, 2))
            tvp = AssetPanel(; pf = [tv], amsk = trues(2, 3), emsk = trues(2, 3))
            @test feature_matrix(tvp, mom) == tv.vals[:, tv.groups .== "momentum", :]
            @test feature_matrix(tvp, mom; rows = [2]) ==
                  tv.vals[:, tv.groups .== "momentum", 2:2]
            # The routed distance reads the same columns as the label list.
            @test FeatureDistance(; sel = mom).sel == mom

            # Construction refuses an empty group, and the entry check refuses a group the
            # generated constructor let through without its check.
            @test_throws IsEmptyError LabelGroup("")
            @test LabelGroup(; group = "momentum") == LabelGroup("momentum")
            @test_throws ArgumentError FeatureDistance(; sel = ["expo" => LabelGroup(1)])
            # A group and a label entry that hold one label double its column.
            @test_throws ArgumentError feature_matrix(tpnl, [mom; "expo" => "mom6"])
            @test_throws ArgumentError feature_matrix(tpnl, ["expo"; mom])

            # A group the field does not hold warns and drops, or throws under strict, with
            # the nearest group as a suggestion.
            @test (@test_logs (:warn,) feature_labels(tpnl,
                                                      ["expo" => LabelGroup("zzz"), "mcap"])) ==
                  ["mcap"]
            err = @test_throws ArgumentError feature_matrix(tpnl,
                                                            ["expo" =>
                                                                 LabelGroup("momentm")];
                                                            strict = true)
            @test occursin("did you mean `momentum`", err.value.msg)
            # A field with no groups resolves no group: a numeric field, a categorical field,
            # and a tensor field built without groups.
            for name in ("mcap", "sector", "beta")
                err = @test_throws ArgumentError feature_matrix(tpnl,
                                                                [name =>
                                                                     LabelGroup("momentum")];
                                                                strict = true)
                @test occursin("carries no groups", err.value.msg)
            end
            # Under `strict = false` the entry of a field with no groups warns and drops.
            @test (@test_logs (:warn,) feature_labels(tpnl,
                                                      ["mcap" => LabelGroup("momentum"),
                                                       "expo" => LabelGroup("momentum")])) ==
                  ["expo" => "mom12", "expo" => "mom6"]
        end
    end
end
@testset "The routed FeatureDistance units against their docstrings" begin
    # Each assertion pins one number or one raise that a docstring of
    # `src/06_Distance/05_FeatureDistance.jl` states, measured under #1066.
    Dst = PortfolioOptimisers.Distances
    @testset "the similarity leaves [-1, 1] above a distance of 2, not 1" begin
        # CosineDist is bounded by 2: a negative cosine crosses 1, and the similarity
        # `1 - D` stays inside [-1, 1] on a signed scale.
        Zs = [1.0 -1.0; -1.0 1.0; 0.5 0.5]
        S, D = cor_and_dist(FeatureDistance(; metric = Dst.CosineDist()), Zs)
        @test maximum(D) > 1
        @test maximum(D) <= 2
        @test minimum(S) < 0
        @test minimum(S) >= -1
        # Euclidean has no bound, so large features cross 2 and leave [-1, 1].
        Se, De = cor_and_dist(FeatureDistance(; metric = Dst.Euclidean()),
                              [10.0 0.0; 0.0 10.0; 1.0 1.0])
        @test maximum(De) > 2
        @test minimum(Se) < -1
    end
    @testset "CorrDist leaves NaN against a constant vector that is not zero" begin
        Zk = [1.0 1.0 1.0; 0.0 0.0 0.0; 1.0 2.0 3.0; 3.0 1.0 2.0]
        Dk = distance(FeatureDistance(; metric = Dst.CorrDist()), Zk)
        # Row 1 is constant and not zero, so its pairs with rows 3 and 4 stay NaN.
        @test isnan(Dk[1, 3]) && isnan(Dk[1, 4])
        # Row 2 is the zero vector, so the zero-feature-vector convention patches it.
        @test Dk[1, 2] == 1 && Dk[2, 3] == 1 && Dk[2, 4] == 1
        # One feature makes every feature vector constant.
        D1 = distance(FeatureDistance(; metric = Dst.CorrDist()),
                      reshape([1.0, 2.0, 3.0], 3, 1))
        @test all(isnan, (D1[i, j] for i in 1:3, j in 1:3 if i != j))
    end
    @testset "AggregateDistances runs the kernel's two steps once per observation" begin
        rng = StableRNG(1066)
        Z3 = permutedims(randn(rng, 5, 4, 3), (2, 3, 1))
        w = aweights(rand(rng, 5))
        de = FeatureDistance(; collapse = AggregateDistances(; w = w))
        Dref = sum(w[t] * PortfolioOptimisers.feature_distance(de.metric, Z3[:, :, t], 1)
                   for t in 1:5) / sum(w)
        @test isapprox(distance(de, Z3), Dref; rtol = 1e-14)
    end
    @testset "the three-argument methods raise what their Validation states" begin
        rng = StableRNG(7)
        X = randn(rng, 60, 5) / 100
        nx = ["A$i" for i in 1:5]
        Zp = abs.(randn(rng, 5, 3))
        rd = ReturnsResult(; nx = nx, X = X, pnl = matrix_panel(["f1", "f2", "f3"], Zp))
        rds = ReturnsResult(; nx = nx, X = X,
                            pnl = matrix_panel(["f1", "f2", "f3"], Zp .- 1))
        strict = FeatureDistance(; sel = ["nope"], strict = true)
        @test_throws ArgumentError feature_matrix(strict, nothing, rd, rd.X)
        @test_throws ArgumentError feature_labels(strict, nothing, rd, rd.X)
        @test_throws ArgumentError cor_and_dist(strict, nothing, rd.X; rd = rd)
        # The stacked matrix meets `assert_feature_matrix`: Jaccard refuses signed input.
        jac = FeatureDistance(; metric = Dst.Jaccard())
        @test_throws DomainError distance(jac, nothing, rds.X; rd = rds)
        @test_throws DomainError cor_and_dist(jac, nothing, rds.X; rd = rds)
        @test_throws PortfolioOptimisers.IsNothingError cor_and_dist(FeatureDistance(),
                                                                     nothing, X)
        # The call that `feature_labels` recommends, on a real optimisation result.
        fde = FeatureDistance(; sel = ["f3", "f1"])
        res = optimise(HierarchicalRiskParity(;
                                              ser = HierarchicalSeriation(;
                                                                          cle = ClustersEstimator(;
                                                                                                  de = fde))),
                       rd)
        @test feature_labels(fde, res.pr, rd, rd.X) == ["f3", "f1"]
        @test feature_matrix(fde, res.pr, rd, rd.X) == Zp[:, [3, 1]]
    end
end
