#=
The rule of a prior inside the expected returns, under an online step (#3074).

`RefitOnRead()` fits the inner prior again at each call with no data. `FoldOnStep()` folds each step
into it. Each check folds a stream in several steps and compares the call with no data with the
batch fit over the same rows, and with the other rule.
=#
using PortfolioOptimisers, Dates, LinearAlgebra, StableRNGs, Statistics, StatsBase, Test
include(joinpath(@__DIR__, "test06c_setup.jl"))

# A prior of a caller that does not fold with no wrapper.
struct NoFoldProbe{T} <: PortfolioOptimisers.AbstractLowOrderPriorEstimator_Asset
    cache::T
end
NoFoldProbe(; cache = nothing) = NoFoldProbe(cache)
# A prior of a caller that folds the returns alone, by an exact fold of its own.
struct MeanProbe{T} <: PortfolioOptimisers.AbstractLowOrderPriorEstimator_Asset
    me::T
end
MeanProbe(; me = SimpleExpectedReturns()) = MeanProbe(me)
PortfolioOptimisers.supports_partial_fit(::MeanProbe) = true
function PortfolioOptimisers.partial_fit!(pe::MeanProbe,
                                          X::PortfolioOptimisers.VecNum_MatNum,
                                          F::PortfolioOptimisers.Option{<:PortfolioOptimisers.VecNum_MatNum} = nothing;
                                          kwargs...)
    return MeanProbe(partial_fit!(pe.me, X; kwargs...))
end
function PortfolioOptimisers.prior(pe::MeanProbe; kwargs...)
    mu = vec(mean(pe.me))
    N = length(mu)
    return LowOrderPrior(; X = zeros(2, N), mu = mu, sigma = Matrix(1.0I, N, N))
end

# A prior of a caller that folds every part of a step, through the method of `fold_prior_step`.
struct HostProbe{T} <: PortfolioOptimisers.AbstractLowOrderPriorEstimator_Asset
    pe::T
end
HostProbe(; pe = EmpiricalPrior()) = HostProbe(pe)
PortfolioOptimisers.folds_unwrapped(::HostProbe) = true
function PortfolioOptimisers.fold_prior_step(pe::HostProbe, rd::ReturnsResult,
                                             gaps::PortfolioOptimisers.Option{<:AbstractVector{Bool}})
    return HostProbe(PortfolioOptimisers.fold_prior_step(pe.pe, rd, gaps))
end
PortfolioOptimisers.prior(pe::HostProbe; kwargs...) = prior(pe.pe; kwargs...)
function PortfolioOptimisers.prior(pe::HostProbe, X::PortfolioOptimisers.MatNum,
                                   F = nothing, pnl = nothing; kwargs...)
    return prior(pe.pe, X, F, pnl; kwargs...)
end

# A weights algorithm of a caller that holds an estimator. No algorithm of the library holds one.
struct WeightsProbe{T} <: PortfolioOptimisers.AbstractCrossSectionalWeightsAlgorithm
    ve::T
end

@testset "A prior in the expected returns takes a step rule (#3074)" begin
    PO = PortfolioOptimisers
    T, N = 120, 12
    base = synthetic_asset_panel(; n_assets = N, n_observations = T, n_industries = 3,
                                 rng = StableRNG(3_063), late_listing_proba = 0.0,
                                 delisting_proba = 0.0, missing_ratio = 0.0).rd
    m = 0.004 .* randn(StableRNG(3_064), T)
    ts = collect(Date(2024, 1, 1):Day(1):(Date(2024, 1, 1) + Day(T - 1)))
    # The estimation mask leaves one asset out for a part of the stream.
    emsk = copy(base.pnl.amsk)
    emsk[1:30, 4] .= false
    full = PO.rebuild_struct(base,
                             (; X = base.X .+ m, ne = ["SPX"], E = reshape(m, :, 1),
                              ts = ts,
                              pnl = AssetPanel(; pf = base.pnl.pf, amsk = base.pnl.amsk,
                                               emsk = emsk)))
    plain = ReturnsResult(; nx = full.nx, X = full.X, ts = ts,
                          pnl = AssetPanel(; amsk = base.pnl.amsk, emsk = emsk))
    size_factor = "size" =>
        CompositeExposure(; descriptors = [LogMarketCap()], family = "style")
    csfp = CrossSectionalFactorPrior(; min_assets = 5,
                                     factors = [size_factor,
                                                "mkt" => ObservedExposure(;
                                                                          xe = ConstantExposure(),
                                                                          series = "SPX")])
    dated = CrossSectionalFactorPrior(; min_assets = 5,
                                      factors = ["market" => ConstantExposure(),
                                                 size_factor],
                                      rfe = TargetReturnForecast(;
                                                                 scores = DescriptorScores(;
                                                                                           descriptors = [Reversal(;
                                                                                                                   window = 5)]),
                                                                 half_life = 10.0,
                                                                 cv = DateWalkForward(2, 1;
                                                                                      period = Week(1))))
    sets = UniverseSets(; dict = Dict("nx" => full.nx))
    views = LinearConstraintEstimator(; val = "$(full.nx[1]) == 0.002")
    rows(rd, r) = PO.port_opt_view(rd, r, :)
    function folded(pe, rd; cuts = (1:100, 101:117, 118:118, 119:T))
        return foldl((e, r) -> partial_fit!(e, rows(rd, r)), cuts;
                     init = PO.update_online_estimator(pe))
    end
    function agrees(a, b; rtol = 1e-8)
        return isapprox(a.mu, b.mu; rtol = rtol, nans = true) &&
               isapprox(a.sigma, b.sigma; rtol = rtol, nans = true) &&
               all(zip(a.eoc, b.eoc)) do (x, y)
                   # A prior with no observation weights states no count.
                   return if isnothing(x) || isnothing(y)
                       x === y
                   else
                       isapprox(x, y; rtol = rtol)
                   end
               end
    end
    message(f) =
        try
            f()
            ""
        catch e
            sprint(showerror, e)
        end
    outer(p, rule; k...) = EmpiricalPrior(;
                                          me = PriorExpectedReturns(; pe = p,
                                                                    step_rule = rule), k...)

    @testset "The two rules equal the batch fit" begin
        semi = EmpiricalPrior(; ce = Covariance(; deviation = DownsideDeviation()))
        shrunk = EmpiricalPrior(; me = ShrunkExpectedReturns())
        bl(p) = BlackLittermanPrior(; pe = p, sets = sets, views = views)
        for (p, rd) in ((csfp, full), (dated, full), (bl(csfp), full),
                        (HighOrderPriorEstimator(; pe = csfp), full), (EmpiricalPrior(), plain),
                        (semi, plain), (shrunk, plain), (bl(EmpiricalPrior()), plain)),
            horizon in (nothing, 5)

            b = prior(outer(p, RefitOnRead(); horizon = horizon), rd)
            # A batch fit ignores the rule.
            @test agrees(prior(outer(p, FoldOnStep(); horizon = horizon), rd), b; rtol = 0)
            r = folded(outer(p, RefitOnRead(); horizon = horizon), rd)
            f = folded(outer(p, FoldOnStep(); horizon = horizon), rd)
            @test agrees(prior(r), b)
            @test agrees(prior(f), b)
            # The default keeps no state in the member, and the other rule does.
            @test isnothing(PO.online_entry_state(r.me))
            @test !isnothing(PO.online_entry_state(f.me)) && f.me.step_rule === FoldOnStep()
        end
        # The rule has no effect under `Online`.
        pe = outer(csfp, FoldOnStep())
        o = folded(Online(pe), full)
        @test isnothing(PO.online_entry_state(o.me))
        @test agrees(prior(o), prior(pe, full))
        # A host over the outer prior.
        ho = HighOrderPriorEstimator(; pe = pe)
        @test agrees(prior(folded(ho, full)), prior(ho, full))
    end
    @testset "The matrix form of the step" begin
        X = Matrix(full.X)
        iv = 0.15 .+ 0.1 .* rand(StableRNG(3_074), T, N)
        vol = EmpiricalPrior(;
                             ce = ImpliedVolatility(; ppy = 252,
                                                    predictor = ImpliedVolatilityPremium()))
        for (p, kw) in ((EmpiricalPrior(), (;)), (vol, (; ivpa = 1.1)),
                        (HighOrderPriorEstimator(), (;)),
                        (HighOrderPriorEstimator(; pe = vol), (; ivpa = 1.1))),
            horizon in (nothing, 5)

            pe = outer(p, FoldOnStep(); horizon = horizon)
            surface(r) = isempty(kw) ? kw : (; kw..., iv = iv[r, :])
            o = partial_fit!(partial_fit!(pe, X[1:70, :]; surface(1:70)...), X[71:T, :];
                             surface(71:T)...)
            @test agrees(prior(o), prior(pe, X; surface(1:T)...))
        end
        # One observation at a time.
        for p in (EmpiricalPrior(), HighOrderPriorEstimator()), horizon in (nothing, 5)
            pe = outer(p, FoldOnStep(); horizon = horizon)
            o = foldl((e, t) -> partial_fit!(e, X[t, :]), 1:40; init = pe)
            @test agrees(prior(o), prior(pe, X[1:40, :]))
        end
        # No fit of either prior reads a marked row.
        gaps = falses(T)
        gaps[[7, 80]] .= true
        kept = findall(!, gaps)
        pe = outer(vol, FoldOnStep())
        o = partial_fit!(pe, X; gaps = gaps, iv = iv, ivpa = 1.1)
        @test agrees(prior(o), prior(pe, X[kept, :]; iv = iv[kept, :], ivpa = 1.1))
        @test PO.buffer_fit_count(PO.prior_returns_buffer(o.me.pe)) == length(kept)
        # The co-moments of a High Order Prior read the returns and the active mask alone.
        for d in (1, 2)
            ho = HighOrderPriorEstimator(; pe = vol)
            side(A) = d == 1 ? A : permutedims(A)
            o = partial_fit!(ho, side(X); dims = d, iv = side(iv), ivpa = 1.1)
            a, b = prior(o), prior(ho, X; iv = iv, ivpa = 1.1)
            @test agrees(a, b) &&
                  isapprox(a.kt, b.kt; rtol = 1e-8) &&
                  isapprox(a.sk, b.sk; rtol = 1e-8)
        end
        ho = HighOrderPriorEstimator(; pe = vol)
        a = prior(partial_fit!(ho, X; gaps = gaps, iv = iv, ivpa = 1.1))
        b = prior(ho, X[kept, :]; iv = iv[kept, :], ivpa = 1.1)
        @test agrees(a, b) &&
              isapprox(a.kt, b.kt; rtol = 1e-8) &&
              isapprox(a.sk, b.sk; rtol = 1e-8)
        # A matrix carries no panel.
        @test occursin("Panel Fields",
                       message(() -> partial_fit!(outer(csfp, FoldOnStep()), X)))
    end
    @testset "A gap of a Shared Series" begin
        B = 0.5 .* m .+ 0.001 .* randn(StableRNG(3_065), T)
        B[[40, 105, 118]] .= NaN
        rg = PO.rebuild_struct(full, (; nb = ["bench"], B = B))
        for p in (csfp, dated)
            pe = outer(p, FoldOnStep(); x_src = ExcessSource())
            # The third step of the stream is one marked row, and the inner prior computes
            # nothing for it.
            @test agrees(prior(folded(pe, rg)), prior(pe, rg))
        end
        # Fixed observation weights have one entry for each observation, and lose the marked
        # ones with the rows.
        w = StatsBase.pweights(range(0.5, 1.5; length = T))
        rp = PO.rebuild_struct(plain, (; nb = ["bench"], B = B))
        gaps = isnan.(B)
        kept = findall(!, gaps)
        wce = PortfolioOptimisersCovariance(;
                                            ce = Covariance(;
                                                            me = SimpleExpectedReturns(;
                                                                                       w = w),
                                                            ce = GeneralCovariance(; w = w)))
        for p in (EmpiricalPrior(; me = SimpleExpectedReturns(; w = w)),
                  EmpiricalPrior(; me = SimpleExpectedReturns(; w = w), ce = wce),
                  HighOrderPriorEstimator(;
                                          pe = EmpiricalPrior(; me = SimpleExpectedReturns(; w = w)))),
            horizon in (nothing, 5), rule in (RefitOnRead(), FoldOnStep())

            pe = outer(p, rule; horizon = horizon, x_src = ExcessSource())
            @test agrees(prior(folded(pe, rp)), prior(pe, rp))
            # The matrix form states the marks.
            pm = outer(p, rule; horizon = horizon)
            o = partial_fit!(pm, Matrix(plain.X); gaps = gaps)
            b = prior(PO.obs_weights_view(pm, kept), plain.X[kept, :])
            @test agrees(prior(o), b)
        end
    end
    @testset "A member of the outer prior reads more than the inner prior" begin
        step = PO.inner_prior_step(EmpiricalPrior(), full, full.X)
        @test isnothing(step.pnl.pf) && step.pnl.emsk == emsk && isnothing(step.F)
        @test PO.inner_prior_step(csfp, full, full.X).pnl === full.pnl
        none = ReturnsResult(; nx = full.nx, X = full.X)
        @test isnothing(PO.inner_prior_step(EmpiricalPrior(), none, full.X).pnl)
    end
    @testset "The constructor refuses a prior that does not fold" begin
        for p in (EntropyPoolingPrior(; sets = sets, mu_views = views), NoFoldProbe(),
                  HighOrderPriorEstimator(; pe = NoFoldProbe()))
            msg = message(() -> PriorExpectedReturns(; pe = p, step_rule = FoldOnStep()))
            @test occursin("does not fold without `Online`", msg) &&
                  occursin("Set `step_rule = RefitOnRead()`", msg)
            @test PriorExpectedReturns(; pe = p).step_rule === RefitOnRead()
        end
        # A prior of the caller that folds a whole step through `fold_prior_step`.
        pe = outer(HostProbe(), FoldOnStep())
        @test agrees(prior(folded(pe, plain)), prior(pe, plain))
        # A prior of the caller with an exact fold of its own takes both rules.
        me = PriorExpectedReturns(; pe = MeanProbe(), step_rule = FoldOnStep())
        @test PO.folds_unwrapped(me.pe)
        o = folded(EmpiricalPrior(; me = me), plain)
        @test isapprox(prior(o).mu, vec(mean(plain.X; dims = 1)); rtol = 1e-10)
    end
    @testset "The constructor refuses the rule where the step cannot fold" begin
        me = PriorExpectedReturns(; pe = csfp, step_rule = FoldOnStep())
        cov = Covariance(; me = me)
        regression = DimensionReductionRegression(; ve = SimpleVariance(; me = me))
        text(path) = "holds a `FoldOnStep` at `$path`"
        host(; k...) = CrossSectionalFactorPrior(; min_assets = 5, factors = csfp.factors,
                                                 k...)
        # One row for each family of members that can hold the estimator.
        for (path, build) in ("me.me.step_rule" =>
                                  () -> EmpiricalPrior(; me = WindowedExpectedReturns(; me = me, window = 90)),
                              "me.me.step_rule" =>
                                  () -> EmpiricalPrior(; me = ShrunkExpectedReturns(; me = me)),
                              "me.me.step_rule" =>
                                  () -> EmpiricalPrior(; me = ExcessExpectedReturns(; me = me)),
                              "ce.me.step_rule" => () -> EmpiricalPrior(; ce = cov),
                              "ce.ce.me.step_rule" =>
                                  () -> EmpiricalPrior(; ce = PortfolioOptimisersCovariance(; ce = cov)),
                              "ce.me.step_rule" => () -> EmpiricalPrior(; ce = GerberCovariance(; me = me)),
                              "ce.me.step_rule" =>
                                  () -> EmpiricalPrior(; ce = MinimumCovarianceDeterminant(; me = me)),
                              "kte.me.step_rule" =>
                                  () -> HighOrderPriorEstimator(; kte = Cokurtosis(; me = me)),
                              "ske.me.step_rule" =>
                                  () -> HighOrderPriorEstimator(; ske = Coskewness(; me = me)),
                              "ve.me.step_rule" => () -> host(; ve = SimpleVariance(; me = me)),
                              "ce.me.step_rule" => () -> host(; ce = cov),
                              "re.ve.me.step_rule" => () -> FactorPrior(; re = regression),
                              "ve.me.step_rule" => () -> FactorPrior(; ve = SimpleVariance(; me = me)),
                              "ve.me.step_rule" =>
                                  () -> FactorBlackLittermanPrior(; sets = sets, views = views,
                                                                  ve = SimpleVariance(; me = me)),
                              "re.ve.me.step_rule" =>
                                  () -> AugmentedBlackLittermanPrior(; sets = sets, a_views = views,
                                                                     f_views = views, re = regression),
                              "kte.me.step_rule" =>
                                  () -> HighOrderFactorPriorEstimator(; kte = Cokurtosis(; me = me)),
                              "ske.me.step_rule" =>
                                  () -> HighOrderFactorPriorEstimator(; ske = Coskewness(; me = me)),
                              # An algorithm that holds an estimator is a node of the walk.
                              "ce.predictor.ve.me.step_rule" =>
                                  () -> EmpiricalPrior(;
                                                       ce = ImpliedVolatility(; ppy = 252,
                                                                              predictor = ImpliedVolatilityRegression(;
                                                                                                                      ve = SimpleVariance(;
                                                                                                                                          me = me)))),
                              "ce.alg.ce.me.step_rule" =>
                                  () -> EmpiricalPrior(;
                                                       ce = SCovariance(;
                                                                        alg = RobustStartS(;
                                                                                           ce = MinimumCovarianceDeterminant(;
                                                                                                                             me = me)))),
                              "re.target.ve.me.step_rule" =>
                                  () -> FactorPrior(;
                                                    re = StepwiseRegression(; crit = :aic,
                                                                            target = ElasticNet(;
                                                                                                ve = SimpleVariance(;
                                                                                                                    me = me)))),
                              # The other members of a Cross-Sectional Factor Prior.
                              "factors[1].ce.me.step_rule" =>
                                  () -> host(;
                                             factors = ["vol" => ExpWeightedVolatility(;
                                                                                       ce = SimpleVariance(; me = me))]),
                              "neutralise[1].ce.me.step_rule" =>
                                  () -> host(;
                                             neutralise = ["market" => ExpWeightedVolatility(;
                                                                                             ce = SimpleVariance(;
                                                                                                                 me = me))]),
                              "cre.target.ve.me.step_rule" =>
                                  () -> host(;
                                             cre = CrossSectionalTargetRegression(; solve = UncheckedSolve(),
                                                                                  target = ElasticNet(;
                                                                                                      ve = SimpleVariance(;
                                                                                                                          me = me)))),
                              "rfe.target.ve.me.step_rule" =>
                                  () -> host(;
                                             rfe = TargetReturnForecast(;
                                                                        scores = DescriptorScores(;
                                                                                                  descriptors = [Passthrough(;
                                                                                                                             field = "a")]),
                                                                        target = ElasticNet(;
                                                                                            ve = SimpleVariance(;
                                                                                                                me = me)))))
            msg = message(build)
            @test (path, occursin(text(path), msg) && occursin("RefitOnRead()", msg)) ==
                  (path, true)
        end
        # The walk enters a tuple, a named tuple, a dictionary and an algorithm, and finds
        # nothing in a container with no rule.
        for (path, x) in ("[2].step_rule" => (1, me), "a.step_rule" => (; a = me),
                          "[\"a\"].step_rule" => Dict("a" => me))
            @test PO.fold_rule_path(x) == path
        end
        seed = WindowedExpectedReturns(; window = 10, rule = SeedWindow())
        for (path, x) in ("[2].rule" => (1, seed), "a.rule" => (; a = seed),
                          "[\"a\"].rule" => Dict("a" => seed),
                          "ve.me.rule" =>
                              ImpliedVolatilityRegression(; ve = SimpleVariance(; me = seed)))
            @test PO.seed_window_path(x) == path
        end
        # The type of a named tuple answers, also when its elements have different types.
        mixed = (; maxiter = 100, name = "a", tol = 1e-3)
        @test Base.infer_return_type(PO.fold_rule_path, Tuple{typeof(mixed), Bool}) ===
              Nothing
        for x in
            ((1, 2), (;), (; a = 1), mixed, Dict("a" => 1), ImpliedVolatilityRegression())
            @test isnothing(PO.fold_rule_path(x)) && isnothing(PO.seed_window_path(x))
        end
        # The positional constructor makes the check too, and the default rule passes it.
        @test_throws ArgumentError EmpiricalPrior(cov, SimpleExpectedReturns(), nothing,
                                                  nothing, nothing, nothing, nothing,
                                                  nothing)
        @test EmpiricalPrior(; ce = Covariance(; me = PriorExpectedReturns())).ce.me.step_rule ===
              RefitOnRead()
        # The place of the rule is right at each depth of priors, so each constructor takes it.
        right = EmpiricalPrior(; me = me)
        for pe in (right, HighOrderPriorEstimator(; pe = right), FactorPrior(; pe = right),
                   Online(right),
                   host(;
                        pe = EmpiricalPrior(; me = PriorExpectedReturns(; step_rule = FoldOnStep()))),
                   EmpiricalPrior(; me = PriorExpectedReturns(; pe = right)))
            @test isa(pe, Union{PO.AbstractPriorEstimator, Online})
        end
        # The type of a member with no such rule answers, so the check has no cost.
        plain_ce = PortfolioOptimisersCovariance()
        @test Base.infer_return_type(PO.fold_rule_path, Tuple{typeof(plain_ce), Bool}) ===
              Nothing
        @test isnothing(PO.assert_fold_rule_place(plain_ce, :ce, "EmpiricalPrior"))
    end
    @testset "The step refuses the rule that no constructor can judge" begin
        me = PriorExpectedReturns(; pe = csfp, step_rule = FoldOnStep())
        refused(pe, path) = occursin("holds a `FoldOnStep` at `$path`",
                                     message(() -> partial_fit!(pe, full)))
        # The inner prior is right by itself, and the outer prior fits it again.
        inner = PriorExpectedReturns(; pe = EmpiricalPrior(; me = me))
        @test refused(EmpiricalPrior(; me = inner), "me.pe.me.step_rule")
        fold = PriorExpectedReturns(; step_rule = FoldOnStep())
        @test refused(CrossSectionalFactorPrior(; min_assets = 5, factors = csfp.factors,
                                                pe = EmpiricalPrior(; me = fold,
                                                                    ce = Covariance(;
                                                                                    deviation = DownsideDeviation()))),
                      "pe.me.step_rule")
        # A prior that is right by itself, inside an estimator that a member of a
        # Cross-Sectional Factor Prior holds. The constructor takes it, and the step does not.
        ve = SimpleVariance(; me = PriorExpectedReturns(; pe = EmpiricalPrior(; me = fold)))
        vol = ExpWeightedVolatility(; ce = ve)
        target = ElasticNet(; ve = ve)
        scores = DescriptorScores(; descriptors = [Passthrough(; field = "a")])
        for (path, kw) in ("factors[1].descriptors[1].ce" => (;
                                                              factors = ["vol" =>
                                                                             CompositeExposure(; descriptors = [vol], family = "style")]),
                           "neutralise[1].ce" =>
                               (; factors = csfp.factors, neutralise = ["market" => vol]),
                           "cre.target.ve" => (; factors = csfp.factors,
                                               cre = CrossSectionalTargetRegression(; solve = UncheckedSolve(),
                                                                                    target = target)),
                           "wa.ve" => (; factors = csfp.factors, wa = WeightsProbe(ve)),
                           "rfe.target.ve" => (; factors = csfp.factors,
                                               rfe = TargetReturnForecast(; scores = scores, target = target)))
            @test refused(CrossSectionalFactorPrior(; min_assets = 5, kw...),
                          "$path.me.pe.me.step_rule")
        end
        # The walk reads a vector and a Pair, and the default rule is not a match.
        @test PO.fold_rule_path([1, "a" => me]) == "[2].step_rule"
        @test isnothing(PO.fold_rule_path(PriorExpectedReturns()))
        # The forecaster of an online selection head.
        @test occursin("holds a `FoldOnStep` at `step_rule`",
                       message(() -> ForecastReversion(; me = me)))
        # Two nested priors, each under the rule, fold.
        nested = PriorExpectedReturns(; pe = EmpiricalPrior(; me = me),
                                      step_rule = FoldOnStep())
        pe = EmpiricalPrior(; me = nested)
        @test agrees(prior(folded(pe, full)), prior(pe, full))
    end
    @testset "The factor prior of a Cross-Sectional Factor Prior" begin
        fold = PriorExpectedReturns(; step_rule = FoldOnStep())
        grows = PriorExpectedReturns(;
                                     pe = EmpiricalPrior(;
                                                         ce = Covariance(;
                                                                         deviation = DownsideDeviation())),
                                     step_rule = FoldOnStep())
        @test PO.carry_folds(EmpiricalPrior(; me = fold))
        @test !PO.carry_folds(EmpiricalPrior(; me = grows))
        @test !PO.carry_folds(EmpiricalPrior(; me = PriorExpectedReturns()))
        host(pe; k...) = CrossSectionalFactorPrior(; min_assets = 5, factors = csfp.factors,
                                                   pe = pe, k...)
        pe = host(EmpiricalPrior(; me = fold); carry = FoldOnly())
        @test agrees(prior(folded(pe, full)), prior(pe, full))
        @test_throws ArgumentError host(EmpiricalPrior(; me = grows); carry = FoldOnly())
    end
    @testset "The state follows the view, the copy and the weights" begin
        i = 1:(N - 2)
        ri = PO.port_opt_view(plain, :, i)
        pe = outer(EmpiricalPrior(), FoldOnStep())
        o = folded(pe, plain; cuts = (1:100,))
        v = PO.port_opt_view(o, i)
        @test v.me.step_rule === FoldOnStep()
        @test agrees(prior(partial_fit!(v, rows(ri, 101:T))), prior(pe, ri))
        # `partial_fit` leaves the estimator that it takes unchanged.
        b = prior(o)
        n = PO.partial_fit(o, rows(plain, 101:T))
        @test agrees(prior(o), b; rtol = 0) && agrees(prior(n), prior(pe, plain))
        @test PO.obs_weights_view(o.me, 1:5).step_rule === FoldOnStep()
        # The states of two blocks merge under both rules.
        function merged(x, y)
            if isa(x, PO.AbstractPartialFitState)
                return PO.merge_states(x, y)
            elseif !isa(x, Union{PO.AbstractEstimator, StatsBase.CovarianceEstimator})
                return x
            end
            new = Dict(f => merged(getfield(x, f), getfield(y, f))
                       for f in fieldnames(typeof(x)))
            moved = filter(f -> new[f] !== getfield(x, f), fieldnames(typeof(x)))
            return if isempty(moved)
                x
            else
                PO.rebuild_struct(x, NamedTuple{moved}(map(f -> new[f], moved)))
            end
        end
        for rule in (RefitOnRead(), FoldOnStep()), horizon in (nothing, 5)
            pe = outer(EmpiricalPrior(), rule; horizon = horizon)
            m = merged(folded(pe, plain; cuts = (1:70,)), folded(pe, plain; cuts = (71:T,)))
            @test isnothing(PO.online_entry_state(m.me)) == (rule === RefitOnRead())
            @test agrees(prior(m), prior(pe, plain))
        end
        pe = outer(csfp, FoldOnStep())
        @test_throws ArgumentError merged(folded(pe, full; cuts = (1:60,)),
                                          folded(pe, full; cuts = (61:T,)))
        # The state of a Cross-Sectional Factor Prior has no view of the assets.
        @test_throws ArgumentError PO.port_opt_view(folded(outer(csfp, FoldOnStep()), full;
                                                           cuts = (1:100,)), i)
    end
end
