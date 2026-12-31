#=
Parity of map #1375 for the five cross-sectional transforms, the Exposure Estimators and the
Neutralisation (#1381). Every `Parity_*` file this test reads is an output of the oracle, stored
with the harness of #1376, and each testset states how its case was made.

Every output is at parity. The measure found no defect in the library, and three differences:

  - the rank of a tie. The transforms rank a tie by its midrank on both sides. The rank statistics
    of the diagnostics rank it by its midrank by default (#1332), where the oracle ranks it by the
    order of the assets, so the oracle's rank coefficient changes when the assets are listed in
    another order. `ties = :ordinal` keeps the oracle's rule one keyword away. Better.
  - a benchmark weight that is missing on an inactive or unobserved cell reads as zero. The oracle
    refuses the composite and the derived member on a panel whose weight field keeps its default
    policy, which writes NaN outside the active mask. Its prior writes the field under its zero
    policy instead, and ours equals the oracle under that policy. Better. On an active cell the
    zero is named by a warning, and `strict = true` refuses the cell, as the oracle does (row R36
    of #1416, #1520).
  - the constant exposure is `NaN` on an inactive cell, where the oracle writes one. No fit reads
    such a cell, so no fitted quantity moves (#721). Deliberate difference.
=#
include(joinpath(@__DIR__, "parity_harness.jl"))

# The small fixture of the harness, rebuilt with a `benchmark_weights` Panel Field and with blanks
# in an active stretch. The benchmark weight is the market capitalisation, zero on asset 8 over
# observations 20 to 25, so an active finite cell sits outside the estimation set. `style2` is
# blank on asset 1 at observations 30 and 31 and on asset 7 at observation 50, and
# `book_equity` is blank on asset 1 at observation 30, where two of the three Descriptors of the
# composite are then missing. `bw40`, when it is given, replaces the raw benchmark weight of asset 3
# at observation 40, an active cell: `NaN` makes it a blank that the fill does not observe.
function parity_exposure_case(; fx = parity_small_panel(),
                              bw40::Union{Nothing, Real} = nothing)
    pnl = fx.rd.pnl
    amsk = pnl.amsk
    raw(name) = parity_field_rows(panel_field(pnl, name),
                                  amsk .& something(panel_field(pnl, name).omsk, amsk))
    names = ["market_cap", "adj_close", "adj_shares_outstanding", "adj_volume",
             "short_interest", "book_equity", "total_assets", "net_income_ttm", "sales_ttm",
             "style1", "style2"]
    vals = Dict(n => raw(n) for n in names)
    vals["style2"][30:31, 1] .= NaN
    vals["style2"][50, 7] = NaN
    vals["book_equity"][30, 1] = NaN
    bw = copy(vals["market_cap"])
    bw[20:25, 8] .= 0.0
    if !isnothing(bw40)
        bw[40, 3] = bw40
    end
    vals["benchmark_weights"] = bw
    T = size(amsk, 1)
    ccys = ["EUR", "JPY", "USD"]
    pf = [[NumericPanelInput(; name = n, vals = vals[n],
                             fill = ForwardPanelFill(; val = 0.0))
           for n in [names; "benchmark_weights"]];
          CategoricalPanelInput(; name = "industry", vals = repeat(permutedims(fx.ind), T));
          CategoricalPanelInput(; name = "currency",
                                vals = repeat(permutedims(ccys[fx.code]), T))]
    rd = ReturnsResult(; nx = fx.rd.nx, X = fx.rd.X, ne = fx.rd.ne, E = fx.rd.E,
                       pnl = asset_panel(pf; amsk = amsk, emsk = pnl.emsk))
    return (; rd, amsk, fx)
end

# The matrix of the transform cases: `style1` of the small fixture, `NaN` outside the active mask,
# with the tie of assets 9, 10 and 11 at observation 37, a second tie of assets 1 and 2 at
# observation 70, and blanks on asset 5 at observations 44 to 46. The weights are the benchmark
# weights of `parity_exposure_case`, zero wherever they are not finite. The groups are the
# industry codes, missing on asset 2 at observations 40 to 45.
function parity_transform_case(; c = parity_exposure_case())
    rd = c.rd
    X = parity_field_rows(panel_field(rd.pnl, "style1"), c.amsk)
    X[70, 2] = X[70, 1]
    X[44:46, 5] .= NaN
    w = parity_field_rows(panel_field(rd.pnl, "benchmark_weights"), c.amsk)
    w[.!isfinite.(w)] .= 0.0
    G = cross_sectional_groups(rd.pnl, "industry")
    G[40:45, 2] .= PortfolioOptimisers.CS_MISSING_GROUP
    return (; X, w, G)
end

# The five transforms, in the order of the stored columns. The scoring members take
# `min_group_size = 3`, so the groups of three or four assets stand, and the one-asset group
# "Utilities" and the cells with a missing group fall back to the whole cross-section.
function parity_transforms()
    return ["Winsoriser" => CrossSectionalWinsoriser(),
            "TanhShrinker" => CrossSectionalTanhShrinker(),
            "Standardiser" => CrossSectionalStandardiser(; min_group_size = 3),
            "GaussianRank" => CrossSectionalGaussianRank(; min_group_size = 3),
            "PercentileRank" => CrossSectionalPercentileRank(; min_group_size = 3)]
end
function parity_transform_settings(t)
    return ["Plain" => (nothing, nothing), "W" => (t.w, nothing),
            "Groups" => (nothing, t.G), "WGroups" => (t.w, t.G)]
end

# The members of the exposure cases. Each composite reads a ratio with a blank, a Panel Field
# with blanks, and a logarithm, with weights 0.5, 0.3 and 0.2 and a coverage of 0.6, so a cell
# where `style2` alone is missing stands and the cell where two Descriptors are missing is NaN.
function parity_exposures()
    ds = [BookToPrice(), Passthrough(; field = "style2"), LogMarketCap()]
    c1 = CompositeExposure(; descriptors = ds, weights = [0.5, 0.3, 0.2],
                           min_coverage = 0.6)
    c2 = CompositeExposure(; descriptors = ds, weights = [0.5, 0.3, 0.2],
                           min_coverage = 0.6, outlier = CrossSectionalTanhShrinker(),
                           scoring = CrossSectionalGaussianRank(; min_group_size = 3),
                           group = "industry")
    d1 = DerivedExposure(; source = "c1", f = x -> x .^ 2)
    d2 = DerivedExposure(; source = "c1", f = x -> x .^ 2,
                         outlier = CrossSectionalWinsoriser(),
                         scoring = CrossSectionalStandardiser(; min_group_size = 3),
                         group = "industry")
    return (; c1, c2, d1, d2)
end

function parity_passthrough(f)
    return CompositeExposure(; descriptors = [Passthrough(; field = f)], outlier = nothing,
                             scoring = nothing, family = "style")
end

# The factor prior of the fits below clips its regime multiplier to (0.7, 1.6), as the oracle
# does by default; #1383 owns that default.
function parity_neutralise_prior(; neutralise = nothing,
                                 factors = ["market" => ConstantExposure(),
                                            "size" => CompositeExposure(;
                                                                        descriptors = [LogMarketCap()],
                                                                        outlier = nothing,
                                                                        family = "style"),
                                            "style1" => parity_passthrough("style1"),
                                            "style2" => parity_passthrough("style2")])
    pe = EmpiricalPrior(; me = ExpWeightedExpectedReturns(),
                        ce = RegimeAdjustedExpWeightedCovariance(; centring = PreCentred(),
                                                                 debias = nothing,
                                                                 regime_mult_bounds = (0.7,
                                                                                       1.6)))
    return CrossSectionalFactorPrior(; lambda = 1, factors = factors,
                                     neutralise = neutralise, min_assets = 5, pe = pe,
                                     ve = PARITY_VE)
end

@testset "Parity: the cross-sectional transforms, the Factor Exposures and the Neutralisation (#1381)" begin
    c = parity_exposure_case()
    t = parity_transform_case(; c = c)

    # `parity_transform_case()`, each transform of `parity_transforms()` under each setting of
    # `parity_transform_settings`, one column per pair, `vec` of the 80 × 12 output. Measured on
    # the small panel, cell by cell: maxrel 2.1e-16 (winsoriser), 9.4e-16 (tanh shrinker),
    # 7.1e-16 (standardiser), 0.0 (percentile rank). The 40 × 250 panel agrees the same way,
    # live and not stored.
    @testset "The five transforms, with and without weights and groups" begin
        O = parity_load("cross_sectional_transform", "Small", "Transforms")
        k = 0
        for (m, ct) in parity_transforms(), (s, (w, g)) in parity_transform_settings(t)
            k += 1
            Y = cross_sectional_transform(ct, t.X; w = w, groups = g)
            # The Gaussian rank of the asset in the middle of an odd cross-section is zero, and
            # the recentring leaves a residue near 1e-17 on each side, with either sign, so a
            # cell comparison of it is meaningless. Against the largest entry the rank agrees to
            # a measured 4.7e-16, and to 1.2e-14 cell by cell on the cells above 1e-12.
            sc = m == "GaussianRank" ? :array : :cell
            @test parity_compare(vec(Y), O[:, k]; scale = sc, name = "$m $s").ok
        end
        @test k == size(O, 2) == 20
    end

    # The transforms rank a tie by its midrank, on both sides. A rank statistic of the
    # diagnostics does too by default (#1332). The oracle ranks by the order of the assets
    # there, measured on its own code: the forecast [1, 1, 2, 2] against the target [1, 2, 3, 4]
    # scores 1.0, and against the same pairs listed in the order [2, 1, 4, 3] it scores 0.6.
    # The midrank gives 4 / √20 in both orders, which is Spearman's coefficient with tied
    # ranks, and `ties = :ordinal` gives the oracle's two values.
    @testset "A tie takes its midrank" begin
        PO = PortfolioOptimisers
        P = cross_sectional_transform(CrossSectionalPercentileRank(), t.X)
        @test P[37, 9] == P[37, 10] == P[37, 11]
        @test P[70, 1] == P[70, 2]
        a = [1.0, 1.0, 2.0, 2.0]
        b = [1.0, 2.0, 3.0, 4.0]
        p = [2, 1, 4, 3]
        @test PO.cross_sectional_spearman_correlation(a, b) ≈ 4 / sqrt(20) rtol = 1e-15
        @test PO.cross_sectional_spearman_correlation(a[p], b[p]) ≈ 4 / sqrt(20) rtol = 1e-15
        @test PO.cross_sectional_spearman_correlation(a, b; ties = :ordinal) == 1.0
        @test PO.cross_sectional_spearman_correlation(a[p], b[p]; ties = :ordinal) ≈ 0.6 rtol = 1e-15
        @test isnan(PO.cross_sectional_spearman_correlation(fill(1.0, 5), collect(1.0:5.0)))
    end

    # `parity_exposure_case()`, the members of `parity_exposures()`, one column per member, `vec`
    # of the 80 × 12 output: `c1`, `c2`, `d1` and `d2`, each derived member from the `c1` of our
    # side, then the four levels of `OneHotExposure(; field = "industry")`. The oracle ran on the
    # panel with its benchmark weights zero outside the active mask, which is the form its prior
    # writes. Measured maxrel 9.5e-14, 2.0e-13, 2.5e-16 and 5.6e-15, and 0.0 on the one-hot
    # block. The 40 × 250 panel agrees the same way, live and not stored.
    @testset "The composite, the derived and the one-hot members" begin
        O = parity_load("factor_exposure", "Small", "Exposures")
        xs = parity_exposures()
        # Every blank weight of this panel is on an inactive cell, so no member warns (#1520).
        L1 = @test_nowarn factor_exposure(xs.c1, c.rd)
        @test parity_compare(vec(L1), O[:, 1]; name = "composite").ok
        @test parity_compare(vec(@test_nowarn(factor_exposure(xs.c2, c.rd))), O[:, 2];
                             name = "composite, grouped").ok
        @test parity_compare(vec(@test_nowarn(factor_exposure(xs.d1, c.rd, L1))), O[:, 3];
                             name = "derived").ok
        @test parity_compare(vec(@test_nowarn(factor_exposure(xs.d2, c.rd, L1))), O[:, 4];
                             name = "derived, grouped").ok
        B = factor_exposure(OneHotExposure(; field = "industry", family = "industry"), c.rd)
        @test size(B, 2) == 4
        for l in 1:4
            @test parity_compare(vec(permutedims(B[:, l, :])), O[:, 4 + l];
                                 name = "one-hot $l").ok
        end
        # The weight field holds NaN outside the active mask, and our read makes it zero.
        @test any(isnan, PortfolioOptimisers.panel_field_values(c.rd, "benchmark_weights"))
        # The coverage binds where two of the three Descriptors are missing.
        @test isnan(L1[30, 1]) && isfinite(L1[31, 1]) && isfinite(L1[50, 7])
    end

    # Row R36 of #1416, built by #1520. A blank benchmark weight on an active cell is unknown, and
    # it reads as zero, which takes the asset out of the estimation set of that observation. The
    # oracle refuses the member there, as `strict = true` does. Ours names the zero, and its
    # answer is the answer with a zero weight, which is the oracle's under its zero policy. The
    # blank on asset 3 at observation 40 moves the composite by about 0.1.
    @testset "An active blank benchmark weight reads as zero, and is named" begin
        cn = parity_exposure_case(; bw40 = NaN)
        cz = parity_exposure_case(; bw40 = 0.0)
        @test cn.amsk[40, 3]
        xs = parity_exposures()
        msg = r"not finite on 1 active cell\(s\) of the Asset Panel, first at observation 40 for the assets \[\"a3\"\]"
        Ln = @test_logs (:warn, msg) factor_exposure(xs.c1, cn.rd)
        Lz = @test_nowarn factor_exposure(xs.c1, cz.rd)
        @test isequal(Ln, Lz)
        @test maximum(abs, filter(isfinite, Ln .- factor_exposure(xs.c1, c.rd))) > 0.05
        Dn = @test_logs (:warn, msg) factor_exposure(xs.d2, cn.rd, Lz)
        @test isequal(Dn, factor_exposure(xs.d2, cz.rd, Lz))
        @test_throws msg factor_exposure(xs.c1, cn.rd; strict = true)
        @test_throws msg factor_exposure(xs.d2, cn.rd, Lz; strict = true)
    end

    # The oracle writes one on every cell, and ours writes NaN on an inactive one (#721). The
    # fits below read the constant on a panel with inactive assets, at parity.
    @testset "The constant exposure is one on every active cell" begin
        K = factor_exposure(ConstantExposure(), c.rd)
        @test all(isone, K[c.amsk])
        @test all(isnan, K[.!c.amsk])
    end

    # `parity_small_panel()`, the prior of `parity_neutralise_prior` with the Neutralisation
    # `"style1" => ["size"], "style2" => ["size", "style1"]`. The outputs are the loadings of the
    # latest observation, the factor returns, `mu` and `sigma`. The Neutralisation moves the
    # loadings of the two styles by up to 0.83. Measured maxrel 1.2e-15 (loadings), 1.6e-13
    # (factor returns) and 2.2e-15 (`mu`).
    @testset "The Neutralisation inside a fit" begin
        fx = parity_small_panel()
        pr = prior(parity_neutralise_prior(;
                                           neutralise = ["style1" => ["size"],
                                                         "style2" => ["size", "style1"]]),
                   fx.rd)
        load(o) = parity_load("CrossSectionalFactorPrior", "Neutralised", o)
        @test pr.rr.nf == ["market", "size", "style1", "style2"]
        @test parity_compare(pr.rr.M, load("Loadings"); name = "loadings").ok
        @test parity_compare(pr.rr.csr.f, load("FactorReturns"); name = "factor returns").ok
        # The relisted asset is in its warm-up at the latest observation, so neither side
        # states its variance, and both state its mean and its covariances (#1377, #1384).
        @test parity_compare(pr.mu, vec(load("Mu")); name = "mu").ok
        # A covariance compares against its largest entry (#1376). Measured maxscaled 2.1e-16,
        # and maxrel 1.0e-13 cell by cell on its near-zero off-diagonal entries. They were
        # 3.8e-13 and 6.5e-11 when the lift repaired the systematic block `L F L'`, which the oracle does not repair (#1576).
        @test parity_compare(pr.sigma, load("Sigma"); scale = :array, name = "sigma").ok
        # The Neutralisation left the other factors alone.
        pp = prior(parity_neutralise_prior(), fx.rd)
        @test isequal(pr.rr.M[:, 1:2], pp.rr.M[:, 1:2])
        @test maximum(abs, filter(isfinite, pr.rr.M[:, 3:4] .- pp.rr.M[:, 3:4])) > 0.5
    end

    # The oracle's API has no observed factor of this form, so this check is internal;
    # `test_12x` runs the oracle's observed-factor path on a continuous loading (`Macro`). An observed
    # member states its return, the column `series` of the Exogenous Series, and the regression
    # explains the returns net of it, `X_t - Z(t - lag) r_t`. So the estimated factors equal those
    # of the fit without the observed member on those net returns, which this testset builds by
    # hand.
    @testset "An observed factor takes the return it states" begin
        fx = parity_small_panel()
        rd = fx.rd
        xe = parity_passthrough("style2")
        obs = ObservedExposure(; xe = xe, series = "MACRO", family = "macro")
        base = ["market" => ConstantExposure(), "style1" => parity_passthrough("style1")]
        po = prior(parity_neutralise_prior(; factors = [base; "macro" => obs]), rd)
        r = rd.E[:, findfirst(isequal("MACRO"), rd.ne)]
        n = size(po.f_pr.X, 1)
        @test po.rr.nf == ["market", "style1", "macro"]
        @test po.f_pr.X[:, 3] == r[(end - n + 1):end]
        # The exposure of the wrapped member: the passthrough of `style2`, NaN outside the active
        # mask. A composite outside a prior reads a `benchmark_weights` field that the prior writes,
        # so the Descriptor gives it here.
        Z = descriptor(Passthrough(; field = "style2"), rd)
        Xn = copy(rd.X)
        Xn[2:end, :] .-= Z[1:(end - 1), :] .* r[2:end]
        rdn = ReturnsResult(; nx = rd.nx, X = Xn, pnl = rd.pnl)
        pn = prior(parity_neutralise_prior(; factors = base), rdn)
        # Measured bit-equal, the factor returns and the residuals.
        @test parity_compare(po.rr.csr.f, pn.rr.csr.f; rtol = 0.0, name = "observed").ok
        @test parity_compare(po.rr.csr.eps, pn.rr.csr.eps; rtol = 0.0, name = "eps").ok
    end
end

#=
Parity of the cross-sectional regression and its weight policies (#1382, map #1375).

Each stored case is the output of the oracle on the inputs that the fixtures below build, through
the CSV exchange of `parity_harness.jl`. The regression is measured alone on four designs: a dense
one, one that is rank deficient on every observation, one that is exactly collinear, and one that
is nearly singular. The weight policies are measured alone on a residual matrix with the masks of
a panel, and inside the Cross-Sectional Factor Prior on `parity_small_panel()`.

Two verdicts are Better. On an exactly collinear design the oracle solves the normal equations, and
its solve does not fail on a normal matrix that is singular in exact arithmetic, so its factor
returns carry a component along the null direction that round-off chooses. We give the
minimum-norm solution. On a nearly singular design the normal equations square the condition
number: against the exact least-squares answer, ours is within 8.8e-11 and the oracle's is within
7.6e-4. A zero idiosyncratic variance is Better too: the oracle refuses its infinite inverse, and
ours equals the oracle's own answer at a variance that is tiny but not zero. A missing market
capitalisation is Better as well: the oracle refuses the whole fit, and the prior gives the pair a
weight of zero, which keeps each cross-section a weighted least squares over the pairs whose
weights are known.
=#

# A dense design: a market column of ones and `K - 1` Gaussian styles. About one pair in ten
# carries a zero weight, and half of those carry a missing return or a missing exposure, which a
# pair of zero weight may carry. `Z2` is a second exposure tensor on another asset axis.
function parity_cs_dense(; T::Integer = 40, N::Integer = 30, K::Integer = 4,
                         seed::Integer = 1382)
    rng = StableRNG(seed)
    Z = permutedims(randn(rng, T, N, K), (2, 3, 1))
    Z[:, 1, :] .= 1.0
    f = 0.01 .* randn(rng, T, K)
    X = [LinearAlgebra.dot(view(Z, i, :, t), view(f, t, :)) + 0.02 * randn(rng)
         for t in 1:T, i in 1:N]
    mcap = exp.(randn(rng, T, N) .+ 3.0)
    W = sqrt.(mcap)
    W[rand(rng, T, N) .< 0.1] .= 0.0
    for t in 1:T, i in 1:N
        if iszero(W[t, i])
            u = rand(rng)
            if u < 0.25
                X[t, i] = NaN
            elseif u < 0.5
                Z[i, 2, t] = NaN
            end
        end
    end
    Z2 = permutedims(randn(rng, T, 7, K), (2, 3, 1))
    Z2[:, 1, :] .= 1.0
    return (; Z, X, W, Z2)
end
# A design that is rank deficient on every observation: a market column beside a one-hot block of
# three industries, whose columns sum to the market column, and one style. Observation 3 carries no
# positive weight, and observation 5 carries three, fewer than the five factors.
function parity_cs_deficient(; T::Integer = 12, N::Integer = 20, seed::Integer = 1383)
    rng = StableRNG(seed)
    ind = [mod1(i, 3) for i in 1:N]
    Z = zeros(N, 5, T)
    Z[:, 1, :] .= 1.0
    for i in 1:N
        Z[i, 1 + ind[i], :] .= 1.0
    end
    Z[:, 5, :] = permutedims(randn(rng, T, N))
    X = 0.01 .* randn(rng, T) .+ 0.005 .* randn(rng, T, N) .+
        0.003 .* permutedims(Z[:, 5, :])
    W = exp.(0.5 .* randn(rng, T, N))
    W[3, :] .= 0.0
    W[5, 4:end] .= 0.0
    return (; Z, X, W)
end
# The same collinear design with a positive weight on every pair, so no observation is empty and
# no observation has fewer assets than factors.
function parity_cs_collinear()
    q = parity_cs_deficient(; seed = 1386)
    return (; Z = q.Z, X = q.X, W = exp.(0.5 .* randn(StableRNG(1387), size(q.X))))
end
# A design that is nearly singular: the third column is the second one plus `delta` times noise.
function parity_cs_near_singular(; T::Integer = 6, N::Integer = 30, delta::Real = 1e-6,
                                 seed::Integer = 1384)
    rng = StableRNG(seed)
    Z = zeros(N, 3, T)
    Z[:, 1, :] .= 1.0
    Z[:, 2, :] = permutedims(randn(rng, T, N))
    Z[:, 3, :] = Z[:, 2, :] .+ delta .* permutedims(randn(rng, T, N))
    X = 0.01 .* randn(rng, T) .+ 0.02 .* permutedims(Z[:, 2, :]) .+
        0.005 .* randn(rng, T, N)
    W = exp.(0.5 .* randn(rng, T, N))
    return (; Z, X, W)
end
# The exact weighted least-squares factor returns of each observation, in 256-bit arithmetic.
function parity_cs_exact(Z, X, W)
    return setprecision(BigFloat, 256) do
        F = zeros(BigFloat, size(X, 1), size(Z, 2))
        for t in axes(X, 1)
            idx = findall(>(0), view(W, t, :))
            w = big.(W[t, idx])
            A = big.(Z[idx, :, t])
            y = big.(X[t, idx])
            F[t, :] = (transpose(A) * (w .* A)) \ (transpose(A) * (w .* y))
        end
        return Float64.(F)
    end
end
# First-pass residuals with a volatility for each asset, and the masks of a panel: asset 3 lists at
# observation 11, asset 4 is inactive on 30:40, asset 6 is outside the estimation universe on 1:20,
# and about one active pair in twenty is not eligible. A residual is `NaN` where the asset is
# inactive. Under `zero = true`, asset 2 has a zero residual on every observation, so its
# idiosyncratic variance is zero.
function parity_cs_weights_fixture(; T::Integer = 60, N::Integer = 25, seed::Integer = 1385,
                                   zero::Bool = false)
    rng = StableRNG(seed)
    vol = range(0.005, 0.05; length = N)
    eps = randn(rng, T, N) .* transpose(vol)
    amsk = trues(T, N)
    amsk[1:10, 3] .= false
    amsk[30:40, 4] .= false
    emsk = copy(amsk)
    emsk[1:20, 6] .= false
    msk = emsk .& (rand(rng, T, N) .>= 0.05)
    eps[.!amsk] .= NaN
    if zero
        eps[:, 2] .= 0.0
    end
    mcap = exp.(randn(rng, T, N) .+ 3.0)
    return (; eps, mcap, msk, emsk, amsk)
end
# The zero-variance fixture with a residual of asset 2 that is tiny but not zero.
function parity_cs_weights_tiny()
    fx = parity_cs_weights_fixture(; zero = true)
    eps = copy(fx.eps)
    eps[:, 2] = 1e-100 .* randn(StableRNG(1388), size(eps, 1))
    return merge(fx, (; eps))
end
# The fixture with assets 7 to 21, 15 of 25, on one shared residual series times `s`, so their
# variances are equal: zero at `s = 0`, and tiny but not zero at `s = 1e-100`. After the warm-up
# more than half of each row's inverse variances are then infinite at `s = 0` (#1520).
function parity_cs_weights_half(; s::Real = 0.0)
    fx = parity_cs_weights_fixture()
    eps = copy(fx.eps)
    z = randn(StableRNG(1520), size(eps, 1))
    for j in 7:21
        eps[:, j] = s .* z
    end
    return merge(fx, (; eps))
end
# Every asset on the shared residual series, and every asset active and estimable, so every
# variance is equal (#1520). The eligibility mask keeps the pairs that the fixture drops at random.
function parity_cs_weights_all(; s::Real = 0.0)
    fx = parity_cs_weights_fixture()
    T, N = size(fx.eps)
    eps = repeat(s .* randn(StableRNG(1520), T), 1, N)
    msk = fx.msk .| .!fx.emsk .| .!fx.amsk
    return (; eps, mcap = fx.mcap, msk, emsk = trues(T, N), amsk = trues(T, N))
end
# The weight cases: tag => (p, lambda, ratio, wins). A `lambda` of zero is `MarketCapWeights`.
const PARITY_CS_WEIGHT_CASES = ["Cap00" => (0.0, 0.0, 20.0, (0.025, 0.975)),
                                "Cap05" => (0.5, 0.0, 20.0, (0.025, 0.975)),
                                "Cap10" => (1.0, 0.0, 20.0, (0.025, 0.975)),
                                "Cap20" => (2.0, 0.0, 20.0, (0.025, 0.975)),
                                "Blend05" => (0.5, 0.5, 20.0, (0.025, 0.975)),
                                "Blend025Ratio3" => (0.5, 0.25, 3.0, (0.025, 0.975)),
                                "Blend10Ratio3Wins10" => (0.5, 1.0, 3.0, (0.1, 0.9)),
                                "Blend075Cap10Wins05" => (1.0, 0.75, 20.0, (0.05, 0.95)),
                                "Blend05Cap00" => (0.0, 0.5, 20.0, (0.025, 0.975))]
# The variance of the weights clips its regime multiplier to (0.7, 1.6), as the oracle does by
# default. That default is #1383's to measure, and this file measures the weights.
function parity_cs_weights(fx, (p, lambda, ratio, wins);
                           ve = RegimeAdjustedExpWeightedVariance(; centring = PreCentred(),
                                                                  debias = nothing,
                                                                  regime_mult_bounds = (0.7,
                                                                                        1.6)))
    alg = if iszero(lambda)
        MarketCapWeights(; p = p)
    else
        # The oracle gives an asset with no variance no inverse variance part.
        BlendedInverseVarianceWeights(; p = p, lambda = lambda, ratio = ratio, wins = wins,
                                      inverse_variance_fill = ZeroInverseVarianceFill())
    end
    W0 = PortfolioOptimisers.cross_sectional_weights_initial(alg,
                                                             iszero(p) ? nothing : fx.mcap,
                                                             fx.msk)
    W1 = if PortfolioOptimisers.needs_second_pass(alg)
        PortfolioOptimisers.cross_sectional_weights_refine(alg, W0, fx.eps, ve, fx.msk;
                                                           emsk = fx.emsk, amsk = fx.amsk)
    else
        W0
    end
    return (; alg, W0, W1)
end
# The writers of the exchange that the oracle side reads. Each factor is one file.
function parity_cs_write(dir::AbstractString, Z, X, W; Z2 = nothing)
    mkpath(dir)
    for k in axes(Z, 2)
        parity_write_rows(joinpath(dir, "Z_$(k).csv"), permutedims(Z[:, k, :]))
    end
    parity_write_rows(joinpath(dir, "X.csv"), X)
    parity_write_rows(joinpath(dir, "W.csv"), W)
    if !isnothing(Z2)
        for k in axes(Z2, 2)
            parity_write_rows(joinpath(dir, "Z2_$(k).csv"), permutedims(Z2[:, k, :]))
        end
    end
    return dir
end
function parity_cs_weights_write(dir::AbstractString, fx, cases)
    mkpath(dir)
    parity_write_rows(joinpath(dir, "eps.csv"), fx.eps)
    parity_write_rows(joinpath(dir, "mcap.csv"), fx.mcap)
    parity_write_rows(joinpath(dir, "mask.csv"), Int.(fx.msk))
    parity_write_rows(joinpath(dir, "emask.csv"), Int.(fx.emsk))
    parity_write_rows(joinpath(dir, "amask.csv"), Int.(fx.amsk))
    open(joinpath(dir, "cases.csv"), "w") do io
        for (tag, (p, lambda, ratio, wins)) in cases
            println(io, join((tag, p, lambda, ratio, wins[1], wins[2]), ','))
        end
    end
    return dir
end

@testset "Parity: the cross-sectional regression and its weights (#1382)" begin
    lin(; kwargs...) = CrossSectionalLinearRegression(; kwargs...)
    tgt(; kwargs...) = CrossSectionalTargetRegression(; kwargs...)
    loadl(c, o) = parity_load("CrossSectionalLinearRegression", c, o)
    loadt(c, o) = parity_load("CrossSectionalTargetRegression", c, o)

    @testset "A dense design, at parity" begin
        # `Dense` fits `parity_cs_dense()` with the default linear member. `DenseIntercept` drops
        # the market column and fits an intercept instead, with the linear member and with the
        # default `LinearModel` target. The oracle's external-regressor member wraps its own
        # least-squares regressor, with and without an intercept.
        d = parity_cs_dense()
        csr = cross_sectional_regression(lin(), d.Z, d.X, d.W)
        # Measured maxrel 7.9e-14.
        @test parity_compare(csr.f, loadl("Dense", "Coef"); name = "Dense f").ok
        # Measured maxrel 3.2e-13, on a small residual. A pair of zero weight whose return or
        # exposure is missing has a missing residual on both sides.
        @test parity_compare(csr.eps, loadl("Dense", "Eps"); name = "Dense eps").ok
        # The oracle's count of valid assets is the count of positive weights.
        @test csr.n == vec(count(>(0), d.W; dims = 2))
        @test isnothing(csr.b)
        # The weighted coefficient of determination of each observation, and its mean. The
        # oracle's per-observation value is its own score of a one-observation model. Measured
        # maxrel 1.8e-15 and 2.3e-16.
        @test parity_compare(cross_sectional_regression_r2(csr, d.Z, d.X, d.W),
                             vec(loadl("Dense", "R2")); name = "Dense r2").ok
        @test parity_compare([mean_cross_sectional_regression_r2(csr, d.Z, d.X, d.W)],
                             vec(loadl("Dense", "Score")); name = "Dense score").ok
        # A prediction on another asset axis. Measured maxrel 1.2e-13.
        @test parity_compare(predict(csr, d.Z2), loadl("Dense", "Predict2");
                             name = "Dense predict").ok

        Zi = d.Z[:, 2:end, :]
        csi = cross_sectional_regression(lin(; intercept = true), Zi, d.X, d.W)
        # Measured maxrel 2.2e-14 and 1.1e-14.
        @test parity_compare(csi.f, loadl("DenseIntercept", "Coef"); name = "Intercept f").ok
        @test parity_compare(csi.b, vec(loadl("DenseIntercept", "Intercept"));
                             name = "Intercept b").ok

        # The target member solves through the default `LinearModel`. Measured maxrel 1.6e-13,
        # 2.4e-14 and 3.4e-15.
        cst = cross_sectional_regression(tgt(), d.Z, d.X, d.W)
        @test parity_compare(cst.f, loadt("Dense", "Coef"); name = "Target f").ok
        csti = cross_sectional_regression(tgt(; intercept = true), Zi, d.X, d.W)
        @test parity_compare(csti.f, loadt("DenseIntercept", "Coef");
                             name = "Target intercept f").ok
        @test parity_compare(csti.b, vec(loadt("DenseIntercept", "Intercept"));
                             name = "Target intercept b").ok
    end

    @testset "A rank-deficient design, at parity" begin
        # `Deficient` fits `parity_cs_deficient()` with the default linear member. Its empty
        # observation makes the oracle's batched solve fail, so the oracle pseudo-inverts every
        # normal matrix, which gives the minimum-norm solution that we give.
        q = parity_cs_deficient()
        csr = cross_sectional_regression(lin(), q.Z, q.X, q.W)
        # Measured maxrel 3.2e-14. The empty observation has zero factor returns on both sides.
        @test parity_compare(csr.f, loadl("Deficient", "Coef"); name = "Deficient f").ok
        @test iszero(csr.f[3, :]) && csr.n[3] == 0 && csr.n[5] == 3
        # Observation 5 fits its three assets exactly, so its residuals are round-off on both
        # sides: maxrel 1.5 on those cells, and maxscaled 2.4e-15 against the largest residual.
        @test parity_compare(csr.eps, loadl("Deficient", "Eps"); scale = :array,
                             name = "Deficient eps").ok
        # The empty observation has no ratio on either side. Measured maxrel 7.0e-16.
        r2 = cross_sectional_regression_r2(csr, q.Z, q.X, q.W)
        @test parity_compare(r2, vec(loadl("Deficient", "R2")); name = "Deficient r2").ok
        @test isnan(r2[3])
        # The oracle's external-regressor member refuses the empty observation, and so does ours.
        @test_throws ArgumentError cross_sectional_regression(tgt(), q.Z, q.X, q.W)
    end

    @testset "An exactly collinear design: Better" begin
        # `Collinear` fits `parity_cs_collinear()` with the default linear member. Every
        # observation has rank 4 over 5 factors and no observation is empty, so the oracle's
        # solve of the normal equations does not fail, and its answer is one point of the
        # solution set that round-off chooses.
        c = parity_cs_collinear()
        csr = cross_sectional_regression(lin(), c.Z, c.X, c.W)
        fo = loadl("Collinear", "Coef")
        # The residuals are unique, and they agree. Measured maxscaled 9.8e-16, and maxrel
        # 3.4e-12 on residuals near zero.
        @test parity_compare(csr.eps, loadl("Collinear", "Eps"); scale = :array,
                             name = "Collinear eps").ok
        # The two answers differ along the null direction alone: the market column less the
        # three industry columns. Measured 1.0e-17.
        v = [1.0, -1.0, -1.0, -1.0, 0.0]
        D = fo .- csr.f
        @test maximum(abs.(D .- (D * v) .* transpose(v) ./ LinearAlgebra.dot(v, v))) < 1e-15
        # Ours is the minimum-norm solution: it has no component along the null direction, and
        # its norm is below the oracle's on every observation. The oracle's is up to 5.9 times
        # larger.
        @test maximum(abs.(csr.f * v)) < 1e-15
        @test all(LinearAlgebra.norm(csr.f[t, :]) < LinearAlgebra.norm(fo[t, :])
                  for t in axes(fo, 1))
    end

    @testset "A nearly singular design: Better" begin
        # `NearSingular` fits `parity_cs_near_singular()` with the default linear member. The
        # condition number of each weighted design is 1.5e6 to 2.7e6. We solve the weighted
        # design by QR, and the oracle solves the normal equations, which squares it.
        s = parity_cs_near_singular()
        exact = parity_cs_exact(s.Z, s.X, s.W)
        relerr(a) = maximum(abs.(a .- exact)) / maximum(abs.(exact))
        csr = cross_sectional_regression(lin(), s.Z, s.X, s.W)
        # Measured 8.8e-11 for ours, and 7.6e-4 for the oracle.
        @test relerr(csr.f) < 1e-9
        @test relerr(loadl("NearSingular", "Coef")) > 1e-4
        # Every member that solves the design itself stays near the exact answer. Measured
        # 8.8e-11.
        for alg in (UncheckedSolve(), RankDeficiencyRefusal())
            @test relerr(cross_sectional_regression(lin(; solve = alg), s.Z, s.X, s.W).f) <
                  1e-9
        end
    end

    @testset "The members that only we have, against the rank of the design" begin
        d = parity_cs_dense()
        q = parity_cs_deficient()
        c = parity_cs_collinear()
        fit(alg, x) = cross_sectional_regression(lin(; solve = alg), x.Z, x.X, x.W).f
        # A full-rank design: the three members agree. Measured maxrel 2.9e-15.
        f0 = fit(PseudoInverseFallback(), d)
        for alg in (UncheckedSolve(), RankDeficiencyRefusal())
            @test parity_compare(fit(alg, d), f0; name = "Dense $(nameof(typeof(alg)))").ok
        end
        # A rank-deficient design: the two members give the answer of least norm, the one of the
        # pseudo-inverse of the weighted design.
        for x in (q, c)
            fm = reduce(vcat, map(axes(x.X, 1)) do t
                            sw = sqrt.(x.W[t, :])
                            B = LinearAlgebra.pinv(sw .* x.Z[:, :, t]; rtol = 1e-10)
                            return permutedims(B * (sw .* x.X[t, :]))
                        end)
            for alg in (PseudoInverseFallback(), UncheckedSolve())
                @test parity_compare(fit(alg, x), fm; name = "$(nameof(typeof(alg)))").ok
            end
        end
        # The refusal names the rank, and the other members of the family (#1625).
        err = try
            fit(RankDeficiencyRefusal(), c)
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("observation 1 has rank 4 over 5 factors and 20 eligible assets",
                       err.msg)
        @test occursin("DependentColumnDrop() to give the dependent factors a return of zero",
                       err.msg)
        @test occursin("UncheckedSolve() to take the answer unchecked", err.msg)
    end

    @testset "The weight policies alone, at parity" begin
        # Each case of `PARITY_CS_WEIGHT_CASES` on `parity_cs_weights_fixture()`. The oracle's
        # weight step reads the residuals through a stub regressor, and returns the weights of
        # its last pass. A `lambda` of zero takes one pass on both sides.
        wf = parity_cs_weights_fixture()
        for (tag, cfg) in PARITY_CS_WEIGHT_CASES
            (; alg, W0, W1) = parity_cs_weights(wf, cfg)
            @test PortfolioOptimisers.needs_second_pass(alg) == !iszero(cfg[2])
            # The cap weights of a power of zero and of one are the mask and the capitalisation.
            if tag == "Cap00"
                @test W0 == Float64.(wf.msk)
            elseif tag == "Cap10"
                @test W0 == ifelse.(wf.msk, wf.mcap, 0.0)
            elseif tag in ("Cap05", "Cap20")
                # Measured maxrel 2.1e-16 and 0.
                @test parity_compare(W0, parity_load("MarketCapWeights", tag, "W0");
                                     name = "$(tag) W0").ok
            else
                # Measured maxrel 3.6e-16 to 5.3e-16. `ratio = 3` binds, and the levels
                # (0.1, 0.9) and (0.05, 0.95) replace the oracle's fixed winsorisation levels.
                @test parity_compare(W1,
                                     parity_load("BlendedInverseVarianceWeights", tag,
                                                 "W1"); name = "$(tag) W1").ok
            end
        end
    end

    @testset "A zero idiosyncratic variance: Better" begin
        # Asset 2 of `parity_cs_weights_fixture(; zero = true)` has a zero residual, so its
        # inverse variance is infinite on every observation after the warm-up. The oracle
        # refuses the infinity in its winsorisation. The stored case is the oracle's answer on
        # `parity_cs_weights_tiny()`, where the residual is tiny but not zero.
        cfg = ("Blend05" => (0.5, 0.5, 20.0, (0.025, 0.975)))[2]
        stored = parity_load("BlendedInverseVarianceWeights", "Blend05Tiny", "W1")
        # The floor of the variance is off, so the inverse is infinite, as in the oracle.
        ve = RegimeAdjustedExpWeightedVariance(; centring = PreCentred(), debias = nothing,
                                               regime_mult_bounds = (0.7, 1.6),
                                               min_val = 0.0)
        wz = parity_cs_weights_fixture(; zero = true)
        V = PortfolioOptimisers.variance_series(ve, wz.eps; emsk = wz.emsk, amsk = wz.amsk)
        IV = PortfolioOptimisers.cross_sectional_lagged_inverse(V, wz.msk, nothing)
        @test count(isinf, view(IV, :, 2)) == 20
        W1 = parity_cs_weights(wz, cfg; ve = ve).W1
        @test all(isfinite, W1)
        # Each row sums to one, and our answer at zero is the oracle's limit. Measured maxrel
        # 4.3e-16.
        @test all(x -> isapprox(x, 1; rtol = 1e-12),
                  sum(view(W1, 2:size(W1, 1), :); dims = 2))
        @test parity_compare(W1, stored; name = "zero variance").ok
        # Our answer on the tiny residual is at parity too. Measured maxrel 4.3e-16.
        @test parity_compare(parity_cs_weights(parity_cs_weights_tiny(), cfg; ve = ve).W1,
                             stored; name = "tiny variance").ok
    end

    # Row R43 of #1416, a defect of ours fixed by #1520. With half or more of a row's inverse
    # variances infinite, the median is infinite and the cap does not bind. The row then took
    # `Inf / Inf`, and lost its inverse-variance part, so it summed to `1 - lambda`. With every
    # variance zero, the clamp wrote `NaN`, and the row fell back to the cap weights. The limit as
    # the zero variances go to zero together gives each infinite entry an equal share of the
    # inverse-variance part, and each finite entry none.
    @testset "Half or more zero idiosyncratic variances: the limit" begin
        alg = BlendedInverseVarianceWeights(; p = 1.0, lambda = 0.5)
        blend(IV, W0) = PortfolioOptimisers.cross_sectional_weights_blend(alg, W0, copy(IV),
                                                                          trues(size(IV)),
                                                                          nothing)
        cap = [0.1 0.2 0.3 0.4]
        r = blend([1.0 2.0 Inf Inf], cap)
        @test r ≈ 0.5 .* cap .+ 0.5 .* [0.0 0.0 0.5 0.5] rtol = 1e-15
        # The finite path at an inverse variance of 1e300 is the oracle's rule, and gives the same.
        @test r ≈ blend([1.0 2.0 1e300 1e300], cap) rtol = 1e-15
        r = blend([1.0 2.0 3.0 Inf Inf Inf Inf], fill(1 / 7, 1, 7))
        @test sum(r) ≈ 1 rtol = 1e-15
        @test r ≈ [fill(1 / 14, 1, 3) fill(1 / 14 + 1 / 8, 1, 4)] rtol = 1e-15
        @test blend([Inf Inf Inf Inf], cap) ≈ [0.175 0.225 0.275 0.325] rtol = 1e-15
        # The clamp lifts every entry that is not NaN when the whole estimation set is infinite.
        IV = [Inf 3.0 Inf NaN]
        PortfolioOptimisers.cross_sectional_winsorise!(IV, [1.0 0.0 1.0 1.0],
                                                       (0.025, 0.975))
        @test isequal(IV, [Inf Inf Inf NaN])
        @test PortfolioOptimisers.cross_sectional_median_cap!(IV, 20.0) == [true]
        @test isequal(IV, [1/3 1/3 1/3 NaN])
        # One zero variance among 41: the level 0.975 lands on the 40th order statistic, beside
        # the infinite entry, where `Statistics.quantile` reads `0 * Inf` as `NaN`. The bound is
        # that order statistic, 40, as on the oracle's finite path, so the zero-variance asset
        # takes the share of an inverse variance of 40, not the median cap (0.1814 before).
        row41(x) = reshape([collect(1.0:40.0); x], 1, 41)
        IV = row41(Inf)
        W0 = fill(1 / 41, 1, 41)
        PortfolioOptimisers.cross_sectional_winsorise!(IV, W0, (0.025, 0.975))
        @test IV[end] == 40.0
        @test blend(row41(Inf), W0) ≈ blend(row41(1e300), W0) rtol = 1e-15
        # The lower bound too: the level 0.5 of `[1, 2, Inf]` is the order statistic 2, beside
        # the infinite entry, so the clamp lifts 1 to 2. A `NaN` bound left it at 1.
        IV = [1.0 2.0 Inf]
        PortfolioOptimisers.cross_sectional_winsorise!(IV, ones(1, 3), (0.5, 1.0))
        @test isequal(IV, [2.0 2.0 Inf])

        # The full weight step against the oracle, which refuses an infinity, on the residuals
        # `1e-100` times the shared series. Our answers at zero and at 1e-100 are both its limit.
        ve = RegimeAdjustedExpWeightedVariance(; centring = PreCentred(), debias = nothing,
                                               regime_mult_bounds = (0.7, 1.6),
                                               min_val = 0.0)
        cfg = ("Blend05" => (0.5, 0.5, 20.0, (0.025, 0.975)))[2]
        hz = parity_cs_weights_half()
        V = PortfolioOptimisers.variance_series(ve, hz.eps; emsk = hz.emsk, amsk = hz.amsk)
        IV = PortfolioOptimisers.cross_sectional_lagged_inverse(V, hz.msk, nothing)
        rows = [t for t in axes(IV, 1) if any(isinf, view(IV, t, :))]
        @test length(rows) == 20
        @test all(t -> 2 * count(isinf, view(IV, t, :)) > count(!isnan, view(IV, t, :)),
                  rows)
        stored = parity_load("BlendedInverseVarianceWeights", "Blend05HalfTiny", "W1")
        W1 = parity_cs_weights(hz, cfg; ve = ve).W1
        @test all(x -> isapprox(x, 1; rtol = 1e-12),
                  sum(view(W1, 2:size(W1, 1), :); dims = 2))
        # Measured maxrel 3.7e-16, at zero and at 1e-100.
        @test parity_compare(W1, stored; name = "half zero").ok
        @test parity_compare(parity_cs_weights(parity_cs_weights_half(; s = 1e-100), cfg;
                                               ve = ve).W1, stored; name = "half tiny").ok
        # Every variance zero: the equal share of the eligible pairs blended with the cap weights.
        az = parity_cs_weights_all()
        (; W0, W1) = parity_cs_weights(az, cfg; ve = ve)
        lim = 0.5 .* az.msk ./ sum(az.msk; dims = 2) .+ 0.5 .* W0 ./ sum(W0; dims = 2)
        @test W1[41:end, :] ≈ lim[41:end, :] rtol = 1e-15
        stored = parity_load("BlendedInverseVarianceWeights", "Blend05AllTiny", "W1")
        # Measured maxrel 2.7e-16 at zero and 4.3e-16 at 1e-100.
        @test parity_compare(W1, stored; name = "all zero").ok
        @test parity_compare(parity_cs_weights(parity_cs_weights_all(; s = 1e-100), cfg;
                                               ve = ve).W1, stored; name = "all tiny").ok
    end

    @testset "The weights inside the prior, at parity" begin
        # Each stored case is the fit of `parity_small_panel()` with a market factor, the two
        # passthrough styles and `min_assets = 5`, under the weight policy the case names. The factor
        # covariance and the idiosyncratic variance clip their regime multiplier to (0.7, 1.6),
        # and the variance has no floor, as the oracle's defaults state. Both are set here, so
        # the defaults of the prior, which #1383 measures, do not move these cases. The outputs
        # are the factor returns, the regression weights, the idiosyncratic variance history,
        # `mu` and `sigma`. The case of `lambda = 0.5` alone is `MasksTwoPass` of
        # `test_12o_parity_harness.jl`.
        fx = parity_small_panel()
        mpass(f) = CompositeExposure(; descriptors = [Passthrough(; field = f)],
                                     outlier = nothing, scoring = nothing, family = "style")
        factors = ["market" => ConstantExposure(), "style1" => mpass("style1"),
                   "style2" => mpass("style2")]
        pe = EmpiricalPrior(; me = ExpWeightedExpectedReturns(),
                            ce = RegimeAdjustedExpWeightedCovariance(;
                                                                     centring = PreCentred(),
                                                                     debias = nothing,
                                                                     regime_mult_bounds = (0.7,
                                                                                           1.6)))
        ve = RegimeAdjustedExpWeightedVariance(; centring = PreCentred(), debias = nothing,
                                               regime_mult_bounds = (0.7, 1.6),
                                               min_val = 0.0)
        # Asset 4 is in its warm-up at the latest observation: both sides state its mean and
        # its covariances, and neither states its variance (#1384).
        load(c, o) = parity_load("CrossSectionalFactorPrior", c, o)
        @testset "$(c)" for (c, wa) in ("WeightsBlend03Ratio3" =>
                                            BlendedInverseVarianceWeights(; lambda = 0.3, ratio = 3.0,
                                                                          inverse_variance_fill = ZeroInverseVarianceFill()),
                                        "WeightsBlend10Ratio5Wins10" =>
                                            BlendedInverseVarianceWeights(; lambda = 1.0, ratio = 5.0,
                                                                          wins = (0.1, 0.9),
                                                                          inverse_variance_fill = ZeroInverseVarianceFill()),
                                        "WeightsBlend05Cap10" =>
                                            BlendedInverseVarianceWeights(; p = 1.0, lambda = 0.5,
                                                                          inverse_variance_fill = ZeroInverseVarianceFill()),
                                        "WeightsCap10" => MarketCapWeights(; p = 1.0))
            pr = prior(CrossSectionalFactorPrior(; lambda = 1, factors = factors,
                                                 min_assets = 5, wa = wa, pe = pe, ve = ve),
                       fx.rd)
            # Measured maxrel 4.5e-14, 1.2e-15, 1.9e-15 and 3.9e-14 at most.
            @test parity_compare(pr.rr.csr.f, load(c, "FactorReturns"); name = "$(c) f").ok
            @test parity_compare(pr.rr.rw, load(c, "RegressionWeights"); name = "$(c) rw").ok
            @test parity_compare(pr.rr.vs, load(c, "IdioVariances"); name = "$(c) vs").ok
            @test parity_compare(pr.mu, vec(load(c, "Mu")); name = "$(c) mu").ok
            # A covariance compares against its largest entry, because its small off-diagonal
            # entries come from a cancellation (#1376). Measured maxscaled 2.1e-15, and maxrel
            # 4.6e-14 cell by cell. They were 3.3e-13 and 4.6e-11 when the lift repaired the systematic block `L F L'`, which the oracle does not repair (#1576).
            @test parity_compare(pr.sigma, load(c, "Sigma"); scale = :array,
                                 name = "$(c) sigma").ok
        end
    end

    @testset "A missing market capitalisation: Better (#725)" begin
        # The oracle refuses a panel whose market capitalisation is not finite on an active
        # pair, and names the field, so one missing value stops the fit of every observation.
        # The regression weight `cap^p` sets the efficiency of the fit and not its model: any
        # non-negative weights of full rank give an unbiased weighted least squares. A pair whose
        # weight is unknown therefore takes the weight zero, and the fit is the weighted least
        # squares over the pairs whose weights are known. The prior drops the pair from both
        # masks, which #725 records, and it imputes nothing: an imputation is the fill policy of
        # the Panel Field, which runs before the prior reads it.
        fx = parity_small_panel()
        only(filter(f -> f.name == "market_cap", fx.rd.pnl.pf)).vals[46, 8] = NaN
        pr = prior(CrossSectionalFactorPrior(; lambda = 1,
                                             factors = ["market" => ConstantExposure()],
                                             min_assets = 5,
                                             wa = BlendedInverseVarianceWeights(;
                                                                                lambda = 0.5)),
                   fx.rd)
        # The regression weights start at observation 2, after the lag of one.
        @test iszero(pr.rr.rw[47 - 1, 8])
        @test count(iszero, pr.rr.rw[46, :]) < size(pr.rr.rw, 2)
        # The other weights of that observation are normalised again, so they sum to one.
        @test isapprox(sum(pr.rr.rw[46, :]), 1; rtol = 1e-12)
        @test all(isfinite, pr.rr.csr.f)
        # The weight policy alone refuses the capitalisation of an eligible pair, and names it.
        @test_throws DomainError PortfolioOptimisers.cross_sectional_weights_initial(MarketCapWeights(),
                                                                                     [NaN 1.0],
                                                                                     [true true])
    end
end
