#=
What a stream remembers of its first fit, in a prior that another prior fits again (#3072).

`PinnedChoice()` keeps the choice of the first fit, and `SeedWindow()` keeps its window. The panel is
the one of `test_12z_parity_return_forecasts.jl`: the family `style` drops `style1` over the first
block, and the batch fit over every row drops `style2`.
=#
using PortfolioOptimisers, LinearAlgebra, StableRNGs, Statistics, Test
include(joinpath(@__DIR__, "test06c_setup.jl"))
include(joinpath(@__DIR__, "parity_harness.jl"))
include(joinpath(@__DIR__, "parity_grid.jl"))

@testset "A refit keeps the choice of the first fit (#3072)" begin
    PO = PortfolioOptimisers
    rd = grid_fixture(parity_large_panel())
    T, N = size(rd.X)
    blocks = (1:90, 91:170, 171:T)
    style = (; grid_config("Base", rd)..., families = ["style" => nothing])
    csfp(; kw...) = CrossSectionalFactorPrior(; lambda = 1, style..., kw...)
    free, pin = csfp(), csfp(; choice = PinnedChoice())
    stated(m) = csfp(; families = ["style" => m])
    rows(r, i) = PO.port_opt_view(r, i, :)
    dropped(pr) = only(pr.rr.nf[PO.dropped_factor_indices(pr.rr.fcb)])
    function stream(pe, r = rd)
        return foldl((e, i) -> partial_fit!(e, rows(r, i)), blocks;
                     init = PO.update_online_estimator(pe))
    end
    function agrees(a, b; rtol = 1e-7)
        return isapprox(a.mu, b.mu; rtol = rtol, nans = true) &&
               isapprox(a.sigma, b.sigma; rtol = rtol, nans = true)
    end
    logs(r) = PO.rebuild_struct(r, (; X = log1p.(r.X)))
    # The premise: the choice moves between the first block and the whole sample.
    @test dropped(prior(free, rows(rd, blocks[1]))) == "style1"
    @test dropped(prior(free, rd)) == "style2"
    sets = UniverseSets(; dict = Dict("nx" => rd.nx))
    # The factor returns of a test below read assets with a return at every row. A gap in a
    # factor return drops its row, and the first block then has too few rows for a fit.
    full = findall(i -> all(isfinite, view(rd.X, :, i)) && all(view(rd.pnl.amsk, :, i)),
                   1:N)
    @test length(full) >= 2
    views = LinearConstraintEstimator(; val = "$(rd.nx[full[1]]) == 0.001")
    in_mean(p; kw...) = EmpiricalPrior(; me = PriorExpectedReturns(; pe = p), kw...)

    @testset "The walk of the pin" begin
        hosts = ("itself" => (p -> p, e -> e),
                 "Black-Litterman" =>
                     (p -> in_mean(BlackLittermanPrior(; pe = p, sets = sets,
                                                       views = views)), e -> e.me.pe.pe),
                 "high order" =>
                     (p -> in_mean(HighOrderPriorEstimator(; pe = p, kte = nothing,
                                                           ske = nothing)),
                      e -> e.me.pe.pe), "expected returns" => (in_mean, e -> e.me.pe),
                 "a fold with no effect" => (p -> EmpiricalPrior(;
                                                                 me = PriorExpectedReturns(; pe = p,
                                                                                           step_rule = FoldOnStep())),
                                             e -> e.me.pe))
        for (name, (host, inner)) in hosts
            @testset "$name" begin
                @test PO.pending_choice(host(pin)) && !PO.pending_choice(host(free))
                @test !PO.pending_choice(host(stated("style1")))
                e = stream(Online(host(pin)))
                @test inner(e).families == ["style" => "style1"]
                @test !PO.pending_choice(e)
                @test agrees(prior(e), prior(host(stated("style1")), rd))
                # A batch choice chooses again, and it writes nothing.
                b = stream(Online(host(free)))
                @test inner(b).families == ["style" => nothing]
                @test agrees(prior(b), prior(host(free), rd))
            end
        end
    end
    @testset "The carry of an EmpiricalPrior" begin
        for horizon in (nothing, 5)
            r = isnothing(horizon) ? rd : logs(rd)
            first_choice = dropped(prior(free, rows(r, blocks[1])))
            e = stream(in_mean(pin; horizon = horizon))
            @test e.me.pe.families == ["style" => first_choice]
            @test agrees(prior(e),
                         prior(in_mean(stated(first_choice); horizon = horizon), rd))
            b = stream(in_mean(free; horizon = horizon))
            @test b.me.pe.families == ["style" => nothing]
            @test agrees(prior(b), prior(in_mean(free; horizon = horizon), rd))
            # Under the fold, the state of the inner prior keeps the choice.
            f = stream(EmpiricalPrior(;
                                      me = PriorExpectedReturns(; pe = pin,
                                                                step_rule = FoldOnStep()),
                                      horizon = horizon))
            @test f.me.pe.families == ["style" => nothing] && !PO.pending_choice(f)
            @test agrees(prior(f), prior(e))
        end
        # A window over the inner prior: the pin reads the window of the first block.
        win(p) = EmpiricalPrior(;
                                me = WindowedExpectedReturns(;
                                                             me = PriorExpectedReturns(;
                                                                                       pe = p),
                                                             window = 80))
        first_choice = dropped(prior(free, rows(rd, 11:90)))
        e = stream(win(pin))
        @test e.me.me.pe.families == ["style" => first_choice]
        @test agrees(prior(e), prior(win(stated(first_choice)), rd))
        # Two priors deep.
        e = stream(in_mean(in_mean(pin)))
        @test e.me.pe.me.pe.families == ["style" => "style1"]
        @test agrees(prior(e), prior(in_mean(in_mean(stated("style1"))), rd))
        # An estimator with no choice to pin comes back as it is.
        @test PO.pin_prior_choice(free, rd.X, nothing) === free
        me = win(free).me
        @test PO.pin_prior_choice(me, rd.X, nothing) === me
        # A block too short for a fit pins nothing, and the next one pins.
        e = partial_fit!(in_mean(pin), rows(rd, 1:2))
        @test PO.pending_choice(e)
    end
    @testset "The marks of a Shared Series" begin
        B = 0.001 .* randn(StableRNG(3_072), T)
        B[[20, 60, 200]] .= NaN
        rg = PO.rebuild_struct(rd, (; nb = ["bench"], B = B))
        for host in (p -> in_mean(p; x_src = ExcessSource()),
                     p -> Online(in_mean(p; x_src = ExcessSource())))
            e = stream(host(pin), rg)
            m = last(only(e.me.pe.families))
            kept = setdiff(blocks[1], (20, 60))
            @test m == dropped(prior(free,
                                     PO.rebuild_struct(rows(rg, kept),
                                                       (; X = rg.X[kept, :] .- B[kept]))))
            @test agrees(prior(e), prior(in_mean(stated(m); x_src = ExcessSource()), rg))
        end
    end
    @testset "An entropy-pooling prior and an opinion pool" begin
        # The assets with a return at every row. The scenarios of a late listing hold a gap,
        # and an entropy-pooling view then refuses, in batch too (#3116).
        rv = PO.port_opt_view(rd, full)
        @test dropped(prior(free, rows(rv, blocks[1]))) == "style1"
        @test dropped(prior(free, rv)) == "style2"
        rsets = UniverseSets(; dict = Dict("nx" => rv.nx))
        ep(p) = EntropyPoolingPrior(; pe = p, sets = rsets, mu_views = views)
        e = stream(Online(ep(pin)), rv)
        @test e.pe.families == ["style" => "style1"]
        @test agrees(prior(e), prior(ep(stated("style1")), rv); rtol = 1e-5)
        # The dropped member reads no observation weight, so the batch fit pins nothing.
        @test !PO.choice_reads_weights(ep(pin))
        @test PO.pin_weighted_choice(ep(pin), rv.X, nothing, rv.pnl).pe === pin
        sw = StepwiseRegression(; choice = PinnedChoice())
        @test PO.choice_reads_weights(ep(FactorPrior(; re = sw)))
        @test !PO.choice_reads_weights(ep(FactorPrior()))
        @test !PO.choice_reads_weights([1.0]) && PO.choice_reads_weights([sw])
        # Each prior of a pool pins its own choice, with no factor returns. An opinion answers
        # on every row, and the lag of the factor prior drops one, so an `EmpiricalPrior`
        # holds it.
        op(p) = OpinionPoolingPrior(; pe = in_mean(p),
                                    pes = [ep(in_mean(p)), ep(EmpiricalPrior())])
        e = stream(Online(op(pin)), rv)
        @test e.pes[1].pe.me.pe.families == e.pe.me.pe.families == ["style" => "style1"]
        @test agrees(prior(e), prior(op(stated("style1")), rv); rtol = 1e-5)
    end
    @testset "The asset prior of an augmented Black-Litterman prior" begin
        F = rd.X[:, full[1:2]] .+ 0.001 .* randn(StableRNG(3_073), T, 2)
        rf = PO.rebuild_struct(rd, (; nf = ["f1", "f2"], F = F))
        both = UniverseSets(; dict = Dict("nx" => rf.nx, "nf" => rf.nf))
        fviews = LinearConstraintEstimator(; val = "f1 == 0.001")
        abl(p) = AugmentedBlackLittermanPrior(; a_pe = p, sets = both, a_views = views,
                                              f_views = fviews)
        e = stream(Online(abl(pin)), rf)
        @test e.a_pe.families == ["style" => "style1"]
        @test agrees(prior(e), prior(abl(stated("style1")), rf); rtol = 1e-6)
        @test PO.adopt_pinned_choice(abl(pin), e).a_pe.families == e.a_pe.families
        @test PO.adopt_pinned_choice(abl(free), abl(free)) isa AugmentedBlackLittermanPrior
    end
end

@testset "A refit refuses a seed window (#3072)" begin
    PO = PortfolioOptimisers
    X = 0.01 .* randn(StableRNG(30_721), 60, 4)
    # The default warm-up of the mean is its half-life, 14 rows, and the window holds 10.
    ew = ExpWeightedExpectedReturns(; decay = 0.95, min_obs = 5)
    mean_seed(; me = ew) = WindowedExpectedReturns(; me = me, window = 10,
                                                   rule = SeedWindow())
    message(f) =
        try
            f()
            ""
        catch e
            sprint(showerror, e)
        end
    refused(pe, path, x = X) = occursin("holds a `SeedWindow` at `$path`",
                                        message(() -> partial_fit!(pe, x)))
    seeded = EmpiricalPrior(; me = mean_seed())
    @test refused(EmpiricalPrior(; me = PriorExpectedReturns(; pe = seeded)),
                  "me.pe.me.rule")
    # The message names the keyword of the rule that keeps the window.
    @test occursin("`step_rule = FoldOnStep()`",
                   message(() -> partial_fit!(EmpiricalPrior(;
                                                             me = PriorExpectedReturns(;
                                                                                       pe = seeded)),
                                              X)))
    semi = Covariance(; deviation = DownsideDeviation(), me = mean_seed())
    @test !PO.supports_partial_fit(semi)
    @test refused(EmpiricalPrior(; ce = semi), "ce.me.rule")
    kte = Cokurtosis(; me = mean_seed(), deviation = DownsideDeviation())
    ske = Coskewness(; me = mean_seed(), deviation = DownsideDeviation())
    @test refused(HighOrderPriorEstimator(; kte = kte), "kte.me.rule")
    @test refused(HighOrderPriorEstimator(; ske = ske), "ske.me.rule")
    # An algorithm of a member holds an estimator that a refit fits again.
    iv = ImpliedVolatility(; ppy = 252,
                           predictor = ImpliedVolatilityRegression(;
                                                                   ve = WindowedVariance(;
                                                                                         window = 10,
                                                                                         rule = SeedWindow())))
    @test refused(EmpiricalPrior(; ce = iv), "ce.predictor.ve.rule")
    @test occursin("ce.predictor.ve.rule", message(() -> Online(EmpiricalPrior(; ce = iv))))
    # `Online` seeds the buffer before the first step, and that step makes the check too. A
    # buffer with a cap folds no co-moment, so it refuses the window of one that folds.
    online(n) = PO.update_online_estimator(Online(EmpiricalPrior(); max_history = n))
    views = PO.BlackLittermanViews(; P = [1.0 0 0 0], Q = [0.01])
    hosted(p) = BlackLittermanPrior(; pe = p, views = views)
    folds = WindowedCokurtosis(; kte = Cokurtosis(), window = 10, rule = SeedWindow())
    @test PO.supports_partial_fit(folds)
    @test refused(HighOrderPriorEstimator(; pe = online(nothing), ske = ske), "ske.me.rule")
    @test refused(HighOrderPriorEstimator(; pe = online(30), kte = folds), "kte.rule")
    @test refused(HighOrderPriorEstimator(; pe = hosted(online(30)), kte = folds),
                  "kte.rule")
    e = partial_fit!(HighOrderPriorEstimator(; pe = online(nothing), kte = folds), X)
    @test isnothing(e.kte.window) && !PO.awaits_first_step(e)
    @test !PO.awaits_first_step(EmpiricalPrior()) && PO.awaits_first_step(online(30))
    # The members of a Cross-Sectional Factor Prior.
    rd = synthetic_asset_panel(; n_assets = 12, n_observations = 40, n_industries = 3,
                               rng = StableRNG(3_072), late_listing_proba = 0.0,
                               delisting_proba = 0.0, missing_ratio = 0.0).rd
    csfp(; kw...) = CrossSectionalFactorPrior(; min_assets = 5,
                                              factors = ["market" => ConstantExposure()],
                                              kw...)
    ce = semi
    @test refused(csfp(; pe = EmpiricalPrior(; ce = ce)), "pe.ce.me.rule", rd)
    @test refused(csfp(; ce = ce), "ce.me.rule", rd)
    @test refused(csfp(; ce = ThresholdedCovariance(; ce = ce, t = 0.1)), "ce.ce.me.rule",
                  rd)
    # The blocks refit over the rows, so the window of a member that folds is refused too.
    seed_ce = WindowedCovariance(; ce = Covariance(), window = 10, rule = SeedWindow())
    @test refused(csfp(; ce = BlockDiagonalCovariance(; ce = seed_ce)), "ce.ce.rule", rd)
    # With no `ce` the prior reads no correlation, and a `ce` that folds keeps its window.
    @test partial_fit!(csfp(), rd) isa CrossSectionalFactorPrior
    @test partial_fit!(csfp(; ce = ThresholdedCovariance(; ce = seed_ce)), rd) isa
          CrossSectionalFactorPrior
    folds_ce = PO.cross_sectional_correlation_folds
    @test folds_ce(nothing) && folds_ce(Covariance()) && !folds_ce(ce)
    # The regression target of a Return Forecast is fitted again over the matured samples.
    seed_ve = WindowedVariance(; window = 10, rule = SeedWindow())
    vol = ExpWeightedVolatility(; ce = seed_ve)
    forecast(d; kw...) = TargetReturnForecast(;
                                              scores = DescriptorScores(;
                                                                        descriptors = [d]),
                                              kw...)
    @test refused(csfp(;
                       rfe = forecast(Passthrough(; field = "a");
                                      target = ElasticNet(; ve = seed_ve))),
                  "rfe.target.ve.rule", rd)
    # The window of a Descriptor belongs to each observation, so the step takes it.
    for tgt in (LinearModel(), ElasticNet())
        pe = csfp(; rfe = forecast(vol; target = tgt))
        @test PO.seed_window_path(pe) == "rfe.scores.descriptors[1].ce.rule"
        @test isnothing(PO.assert_carry_members(pe, nothing))
    end
    # A rolling window stays legal, and equals the batch fit.
    roll = EmpiricalPrior(;
                          me = PriorExpectedReturns(;
                                                    pe = EmpiricalPrior(;
                                                                        me = WindowedExpectedReturns(;
                                                                                                     me = ew,
                                                                                                     window = 10))))
    e = partial_fit!(partial_fit!(roll, X[1:30, :]), X[31:60, :])
    @test all(isfinite, prior(roll, X).mu)
    @test isapprox(prior(e).mu, prior(roll, X).mu; rtol = 1e-10)
    # The fold on each step keeps the window of the first fit.
    fold = EmpiricalPrior(;
                          me = PriorExpectedReturns(; pe = seeded,
                                                    step_rule = FoldOnStep()))
    f = partial_fit!(partial_fit!(fold, X[1:30, :]), X[31:60, :])
    g = partial_fit!(partial_fit!(seeded, X[1:30, :]), X[31:60, :])
    @test isapprox(prior(f).mu, prior(g).mu; rtol = 1e-10)
    @test !isapprox(prior(f).mu, prior(roll, X).mu; rtol = 1e-6)
end

@testset "A block with no observation does not spend a seed window (#3072)" begin
    PO = PortfolioOptimisers
    X = 0.01 .* randn(StableRNG(30_723), 60, 4)
    ew = ExpWeightedExpectedReturns(; decay = 0.95, min_obs = 5)
    seeded(; kw...) = (; window = 40, rule = SeedWindow(), kw...)
    # A step of no rows. The window of the co-moment then cuts the next step.
    host = HighOrderPriorEstimator(;
                                   pe = PO.update_online_estimator(Online(EmpiricalPrior())),
                                   kte = WindowedCokurtosis(;
                                                            seeded(; kte = Cokurtosis())...),
                                   ske = WindowedCoskewness(;
                                                            seeded(; ske = Coskewness())...))
    e = partial_fit!(host, X[1:0, :])
    @test e.kte.window == 40 && e.ske.window == 40
    e = partial_fit!(e, X)
    @test isnothing(e.kte.window) && isnothing(e.ske.window)
    a, b = prior(e), prior(partial_fit!(host, X))
    @test isapprox(a.kt, b.kt; rtol = 1e-10) && isapprox(a.sk, b.sk; rtol = 1e-10)
    @test isapprox(a.kt, cokurtosis(Cokurtosis(), X[21:60, :]); rtol = 1e-10)
    @test !isapprox(a.kt, cokurtosis(Cokurtosis(), X); rtol = 1e-3)
    # A first step whose every observation has a gap of a Shared Series.
    pe = EmpiricalPrior(; me = WindowedExpectedReturns(; seeded(; me = ew)...),
                        ce = WindowedCovariance(; seeded(; ce = Covariance())...))
    g = partial_fit!(pe, X[1:2, :]; gaps = trues(2))
    @test g.me.window == 40 && g.ce.window == 40
    a = prior(partial_fit!(g, X[3:60, :]))
    @test isapprox(a.mu, vec(mean(ew, X[21:60, :])); rtol = 1e-10)
    @test isapprox(a.sigma, cov(Covariance(), X[21:60, :]); rtol = 1e-10)
    # The block has its observations on the columns too, and a spent window stays spent.
    me = WindowedExpectedReturns(; seeded(; me = ew)...)
    @test partial_fit!(me, zeros(4, 0); dims = 2).window == 40
    me = partial_fit!(me, X)
    @test isnothing(partial_fit!(me, X[1:0, :]).window)
    @test isapprox(mean(partial_fit!(me, X[1:0, :])), mean(me); rtol = 1e-12)
end
