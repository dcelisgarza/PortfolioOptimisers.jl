#=
A `PrecomputedDistance` with named rows reaches every holder of a distance estimator (#2527).

A reader of a fit selects the rows of the assets of its call by the names of the returns data,
as a `FeatureDistance` selects the assets of its panel. So a fit over a subset of the assets
reads the distances of the subset at any depth, also where no view reaches: a part of a
`BlendDistance`, the network of a phylogeny or a centrality constraint, a `LoGo` inside a prior,
a `NetworkClustersEstimator`, a `PhylogenyPanel` and the clustering of an asset selection.

Each case compares the named matrix over the universe with the unnamed matrix cut by hand to the
assets of the call, or with the estimated distance it equals, and checks that the unnamed
matrix over the universe raises the `DimensionMismatch` that asks for the names.
=#
using Test, PortfolioOptimisers, LinearAlgebra, StableRNGs, Clarabel, Logging
const PO = PortfolioOptimisers

const PDH_SLV = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                       check_sol = (; allow_local = true, allow_almost = true),
                       settings = Dict("verbose" => false))
const PDH_CD = Distance(; alg = CanonicalDistance())
const PDH_QUIET = NullLogger()

# Ten assets for the drop of a `NaN` asset, and twenty assets in two blocks of ten for the
# readers that need nine assets at least, such as the `LoGo` of a cluster.
const PDH_X = randn(StableRNG(2527), 200, 10) .* 0.01 .+ 0.0005
const PDH_NX = ["A$i" for i in 1:10]
const PDH_RD = ReturnsResult(; nx = PDH_NX, X = PDH_X)
const PDH_D = cor_and_dist(PDH_CD, PortfolioOptimisersCovariance(), PDH_X)[2]
const PDH_DN = let D = copy(PDH_D)
    D[4, 4] = NaN
    D
end
const PDH_IDX = setdiff(1:10, 4)
const PDH_RDI = ReturnsResult(; nx = PDH_NX[PDH_IDX], X = PDH_X[:, PDH_IDX])

const PDH_F = randn(StableRNG(25270), 300, 2)
const PDH_X20 = hcat(PDH_F[:, 1] .+ 0.6 .* randn(StableRNG(25271), 300, 10),
                     PDH_F[:, 2] .+ 0.6 .* randn(StableRNG(25272), 300, 10)) .* 0.01
const PDH_NX20 = ["B$i" for i in 1:20]
const PDH_NF = ["f1", "f2"]
const PDH_RD20 = ReturnsResult(; nx = PDH_NX20, X = PDH_X20, nf = PDH_NF, F = PDH_F .* 0.01)
const PDH_D20 = cor_and_dist(PDH_CD, PortfolioOptimisersCovariance(), PDH_X20)[2]
const PDH_SUB = [1:9; 11:20]
const PDH_RDS = PO.port_opt_view(PDH_RD20, PDH_SUB)

pdh_named(D, nx) = PrecomputedDistance(; D = D, nx = nx)
pdh_mr(; kwargs...) = MeanRisk(; opt = JuMPOptimiser(; slv = PDH_SLV, kwargs...))
pdh_quiet(f) = with_logger(f, PDH_QUIET)

@testset "PrecomputedDistance: the names of its rows (#2527)" begin
    D = [0.0 0.2 0.9; 0.2 0.0 0.8; 0.9 0.8 0.0]
    @test_throws DimensionMismatch PrecomputedDistance(; D = D, nx = ["a", "b"])
    @test_throws ArgumentError PrecomputedDistance(; D = D, nx = ["a", "b", "a"])
    de = PrecomputedDistance(; D = D, S = 2 .* D, nx = ["a", "b", "c"])
    # A reader selects by the names of the call, in the order of the call.
    rd = ReturnsResult(; nx = ["c", "a"], X = ones(4, 2))
    S, Dc = cor_and_dist(de, nothing, rd.X; rd = rd)
    @test Dc == D[[3, 1], [3, 1]] && S == 2 .* D[[3, 1], [3, 1]]
    @test distance(de, nothing, rd.X; nx = ["b", "c"]) == D[[2, 3], [2, 3]]
    @test distance(de, nothing, rd.X; pr = rd) == D[[3, 1], [3, 1]]
    # The names of the call equal the stored names: the reader copies the matrices whole.
    S, Dc = cor_and_dist(de, nothing, ones(4, 3); nx = ["a", "b", "c"])
    @test Dc == D && S == 2 .* D && Dc !== de.D && S !== de.S
    @test cor_and_dist(PrecomputedDistance(; D = D, nx = ["a", "b", "c"]), nothing, rd.X;
                       rd = rd)[1] == 1 .- D[[3, 1], [3, 1]]
    # A call with no names reads the rows in their order.
    @test distance(de, nothing, D) == D
    @test distance(de, nothing, nothing; nx = ["b"]) == D[[2], [2]]
    @test_throws DimensionMismatch distance(de, nothing, rd.X; nx = ["a", "d"])
    @test_throws DimensionMismatch distance(de, nothing, rd.X; nx = ["a", "b", "c"])
    # A view keeps the names of its rows.
    v = PO.port_opt_view(de, [1, 3])
    @test v.nx == ["a", "c"] && v.D == D[[1, 3], [1, 3]]
    @test distance(v, nothing, ones(2, 1); nx = ["c"]) == D[[3], [3]]
    # The cut of the names of a step that cuts its assets.
    @test PO.asset_names_at(["a", "b", "c"], [true, false, true]) == ["a", "c"]
    @test PO.asset_names_at(["a", "b"], nothing) == ["a", "b"]
    @test isnothing(PO.asset_names_at(nothing, [1]))
end

@testset "A part of a BlendDistance drops the NaN asset (#2527, row 1 and 2)" begin
    blend(D, nx) = BlendDistance(; des = [Distance(), pdh_named(D, nx)])
    opts = (b -> HierarchicalEqualRiskContribution(; cle = ClustersEstimator(; de = b)),
            b -> HierarchicalRiskParity(;
                                        ser = HierarchicalSeriation(;
                                                                    cle = ClustersEstimator(;
                                                                                            de = b))),
            b -> HierarchicalRiskParity(; ser = SpectralSeriation(; de = b)))
    for opt in opts
        w = pdh_quiet(() -> optimise(opt(blend(PDH_DN, PDH_NX)), PDH_RD).w)
        @test iszero(w[4])
        wi = optimise(opt(blend(PDH_DN[PDH_IDX, PDH_IDX], PDH_NX[PDH_IDX])), PDH_RDI).w
        @test w[PDH_IDX] ≈ wi
    end
    # Unnamed, the part of the blend is not viewed, and its count does not match.
    @test_throws DimensionMismatch pdh_quiet(() -> optimise(HierarchicalEqualRiskContribution(;
                                                                                              cle = ClustersEstimator(;
                                                                                                                      de = BlendDistance(;
                                                                                                                                         des = [Distance(),
                                                                                                                                                PrecomputedDistance(;
                                                                                                                                                                    D = PDH_DN)]))),
                                                            PDH_RD))
end

@testset "A phylogeny and a centrality constraint read their network by name (#2527, rows 3 and 4)" begin
    ple(de) = SemiDefinitePhylogenyEstimator(; pl = NetworkEstimator(; de = de))
    # Row 3: a plain fit drops the `NaN` asset.
    w = pdh_quiet(() -> optimise(pdh_mr(; ple = ple(pdh_named(PDH_DN, PDH_NX))), PDH_RD).w)
    @test iszero(w[4])
    wi = optimise(pdh_mr(; ple = ple(PrecomputedDistance(; D = PDH_DN[PDH_IDX, PDH_IDX]))),
                  PDH_RDI).w
    @test isapprox(w[PDH_IDX], wi; rtol = 1e-6)
    # Row 4: the same estimator as `opti` of `NestedClustered`, at the assets of each cluster.
    nco(opti) = NestedClustered(; opti = opti, opto = pdh_mr())
    w = optimise(nco(pdh_mr(; ple = ple(pdh_named(PDH_D, PDH_NX)))), PDH_RD).w
    @test isapprox(w, optimise(nco(pdh_mr(; ple = ple(PDH_CD))), PDH_RD).w; rtol = 1e-6)
    @test_throws DimensionMismatch optimise(nco(pdh_mr(;
                                                       ple = ple(PrecomputedDistance(;
                                                                                     D = PDH_D)))),
                                            PDH_RD)
    # The network of a centrality constraint, through `CentralityEstimator`.
    cte(de) = CentralityConstraint(;
                                   A = CentralityEstimator(;
                                                           pl = NetworkEstimator(; de = de)),
                                   B = MinimumValue(), comp = >=)
    w = optimise(nco(pdh_mr(; cte = cte(pdh_named(PDH_D, PDH_NX)))), PDH_RD).w
    @test isapprox(w, optimise(nco(pdh_mr(; cte = cte(PDH_CD))), PDH_RD).w; rtol = 1e-6)
end

@testset "A LoGo inside a prior reads the names of the prior (#2527, row 5)" begin
    logo(de) = MatrixProcessing(; alg = LoGo(; de = de))
    pe(de) = EmpiricalPrior(; ce = PortfolioOptimisersCovariance(; mp = logo(de)))
    nco(de) = NestedClustered(;
                              cle = ClustersEstimator(;
                                                      onc = OptimalNumberClusters(;
                                                                                  alg = 2)),
                              opti = pdh_mr(; pe = pe(de)), opto = pdh_mr())
    w = optimise(nco(pdh_named(PDH_D20, PDH_NX20)), PDH_RD20).w
    @test w ≈ optimise(nco(PDH_CD), PDH_RD20).w
    @test_throws DimensionMismatch optimise(nco(PrecomputedDistance(; D = PDH_D20)),
                                            PDH_RD20)
    # The priors whose matrix processing reads a LoGo over the assets, at a subset.
    Ds = PrecomputedDistance(; D = PDH_D20[PDH_SUB, PDH_SUB])
    Dn = pdh_named(PDH_D20, PDH_NX20)
    xf = UniverseSets(; dict = Dict("nx" => PDH_NX20[PDH_SUB], "nf" => PDH_NF))
    fv = LinearConstraintEstimator(; val = ["f1 == 0.001"])
    xv = LinearConstraintEstimator(; val = ["B1 == 0.003"])
    for pes in (de -> pe(de), de -> FactorPrior(; mp = logo(de)),
                de -> BlackLittermanPrior(; pe = EmpiricalPrior(),
                                          sets = UniverseSets(;
                                                              dict = Dict("nx" =>
                                                                              PDH_NX20[PDH_SUB])),
                                          views = xv, mp = logo(de)),
                de -> FactorBlackLittermanPrior(; sets = xf, views = fv, mp = logo(de)),
                de -> BayesianBlackLittermanPrior(; sets = xf, views = fv, mp = logo(de)))
        @test prior(pes(Dn), PDH_RDS).sigma == prior(pes(Ds), PDH_RDS).sigma
    end
    # The block of a covariance with an asset outside the Coverage Universe cuts the names.
    sigma = PO.Statistics.cov(PDH_X20)
    sigma[5, :] .= NaN
    sigma[:, 5] .= NaN
    k = setdiff(1:20, 5)
    s1 = PO.matrix_processing_block!(logo(Dn), copy(sigma), PDH_X20; nx = PDH_NX20)
    s0 = PO.matrix_processing_block!(logo(PrecomputedDistance(; D = PDH_D20[k, k])),
                                     copy(sigma), PDH_X20)
    @test isequal(s1, s0)
end

@testset "The holders that the issue did not measure (#2527)" begin
    # A `NetworkClustersEstimator` drops the `NaN` asset in HERC and in NCO.
    ncl(D, nx) = NetworkClustersEstimator(; nte = NetworkEstimator(; de = pdh_named(D, nx)))
    for opt in (c -> HierarchicalEqualRiskContribution(; cle = c),
                c -> NestedClustered(; cle = c, opti = pdh_mr(), opto = pdh_mr()))
        w = pdh_quiet(() -> optimise(opt(ncl(PDH_DN, PDH_NX)), PDH_RD).w)
        @test iszero(w[4])
        wi = optimise(opt(ncl(PDH_DN[PDH_IDX, PDH_IDX], PDH_NX[PDH_IDX])), PDH_RDI).w
        @test isapprox(w[PDH_IDX], wi; rtol = 1e-6)
    end
    # A `PhylogenyPanel` in the panel of a `FeatureDistance`, which no view reaches.
    Ds = PrecomputedDistance(; D = PDH_D20[PDH_SUB, PDH_SUB])
    Dn = pdh_named(PDH_D20, PDH_NX20)
    herc(de) = HierarchicalEqualRiskContribution(;
                                                 cle = ClustersEstimator(;
                                                                         de = FeatureDistance(;
                                                                                              ape = PhylogenyPanel(;
                                                                                                                   pl = NetworkEstimator(;
                                                                                                                                         de = de)))))
    @test optimise(herc(Dn), PDH_RDS).w == optimise(herc(Ds), PDH_RDS).w
    @test_throws DimensionMismatch optimise(herc(PrecomputedDistance(; D = PDH_D20)),
                                            PDH_RDS)
    # The clustering of an asset selection, on the returns that a Pipeline step passes.
    sel(de) = RedundancySelector(;
                                 alg = ClusterGroups(; cle = ClustersEstimator(; de = de)),
                                 score = SCM())
    @test fit_preprocessing(sel(Dn), PDH_RDS).nx == fit_preprocessing(sel(Ds), PDH_RDS).nx
    @test_throws DimensionMismatch fit_preprocessing(sel(PrecomputedDistance(; D = PDH_D20)),
                                                     PDH_RDS)
end
