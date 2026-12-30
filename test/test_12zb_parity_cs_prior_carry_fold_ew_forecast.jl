#=
The checks of this subject are split over the files `test_12zb_parity_cs_prior_carry_fold*.jl`, so that each file of the
suite runs in about the same time. This file holds one part of them.

The carry fold of the Cross-Sectional Factor Prior (#1471, map #1375, ADR 0193).

An unwrapped prior folds as a carry: its first step seeds a `CrossSectionalCarryState`, and each
step computes the exposures, the regression and the idiosyncratic variance of the new
observations alone, from the panel rows that its Descriptors read. The factor prior and the
idiosyncratic variance fold, and the Return Forecast and the idiosyncratic correlation refit at the
call with no data. A factor that comes alive keeps every fitted observation, and folds the factor
prior again (#1627). A batch choice
that moves folds the move, and solves again each observation whose answer depends on the basis
(#1605, #1613). It folds the same way under a target that gives the same coefficients in every
basis, as `is_basis_invariant` answers (#1614), and under a `GeneralisedLinearModel` target (#1615).

A step folds the member states in place, as every fold does, so each stream reads the prior out
right after its step.

Every `Parity_CrossSectionalFactorPrior_CarrySeed*` file is an output of the oracle's online update
over the stream of #1468, rows 1-90, 91-170 and 171-250 of the exchange that
`parity_write(dir, grid_fixture(parity_large_panel()); filled = true)` writes. Its factor prior
is an exponentially weighted mean and covariance of half-life 20 and `min_observations = 5`, whose
window of 60 rows cuts the factor returns of the first call alone. Each file stacks the three steps
vertically, as the `Online*` files of test_12z do: one row of `mu`, one 40 x 40 block of `sigma`,
or the factor returns of every row fitted so far. The cases are `SeedStyle` (`Base` with
`families = ["style" => nothing]`) and `SeedIndustry` (`FamOne`). The pinned choice with no window
is checked against the `Online*Fold*` files of test_12z.

A prior whose tree reads the Exogenous Series folds on the carry route too (#1479, ADR 0193): the
buffer and the carried rows hold the series, and the state derives each row of the returns net of
the observed factors one time. Its pinned choice under currency factors is checked against the
`OnlineCurrencyStyle_Fold*` files of test_12z.

A slot that reads the Return Forecast history makes the state carry it (#1484): each step fits the
member once for each new observation, and the history and the resolved `lambda` and `c` equal those
of the batch fit over the same rows.
=#
include(joinpath(@__DIR__, "parity_harness.jl"))
include(joinpath(@__DIR__, "parity_grid.jl"))
include(joinpath(@__DIR__, "test06c_setup.jl"))

# Test-local rules of `lambda` and `c` that read the Return Forecast history (#1484). Each records
# the history it got, and its number moves with every row of it.
struct CarryHistoryShrinkage <:
       PortfolioOptimisers.AbstractSpannedShrinkageCalibrationAlgorithm
    seen::Vector{Any}
end
CarryHistoryShrinkage() = CarryHistoryShrinkage(Any[])
PortfolioOptimisers.reads_forecast_history(::CarryHistoryShrinkage) = true
function (r::CarryHistoryShrinkage)(key, pr, w, slv, ctx)
    h = ctx.cs.hist
    push!(r.seen, copy(h))
    return 1 / (1 + sum(abs, filter(isfinite, h)))
end
struct CarryHistoryScale <:
       PortfolioOptimisers.AbstractOrthogonalForecastScaleCalibrationAlgorithm
    seen::Vector{Any}
end
CarryHistoryScale() = CarryHistoryScale(Any[])
PortfolioOptimisers.reads_forecast_history(::CarryHistoryScale) = true
function (r::CarryHistoryScale)(key, pr, w, slv, ctx)
    h = ctx.cs.hist
    push!(r.seen, copy(h))
    return mean(abs, filter(isfinite, h)) * 100
end
# A test-local rule of `c` that records the fit of the prior it reads (#1572).
struct ContextRecordScale <:
       PortfolioOptimisers.AbstractOrthogonalForecastScaleCalibrationAlgorithm
    seen::Vector{Any}
end
ContextRecordScale() = ContextRecordScale(Any[])
PortfolioOptimisers.reads_forecast_history(::ContextRecordScale) = true
function (r::ContextRecordScale)(key, pr, w, slv, ctx)
    push!(r.seen, ctx.cs)
    return 1.0
end
# A test-local target that fits as a `LinearModel` and keeps the default answer of
# `is_basis_invariant`, so a move of the dropped member under it fits every observation again
# (#1614).
struct BasisBoundTarget <: PortfolioOptimisers.AbstractUnpenalisedRegressionTarget end
function PortfolioOptimisers.factory(::BasisBoundTarget, w::PortfolioOptimisers.ObsWeights)
    return factory(LinearModel(), w)
end
# A test-local forecast that computes no history and reads the idiosyncratic variances of its
# block, so a fit of its history reads them from a block that is cut to an observation.
struct VarianceReadForecast <: PortfolioOptimisers.AbstractReturnForecastEstimator end
function PortfolioOptimisers.return_forecast(::VarianceReadForecast, ::ReturnsResult,
                                             csfm::CrossSectionalFactorModel, cre = nothing)
    v = PortfolioOptimisers.forecast_idiosyncratic_variances(csfm)
    mu = [isfinite(x) ? sqrt(x) : 0.0 for x in view(v, size(v, 1), :)]
    return PortfolioOptimisers.CustomValueReturnForecastResult(; mu = mu)
end

@testset "The carry fold of the Cross-Sectional Factor Prior (#1471)" begin
    po = PortfolioOptimisers
    fx = parity_large_panel()
    rd = grid_fixture(fx)
    N = size(rd.X, 2)
    edges = (0, 90, 170, 250)
    rows(r, i) = po.port_opt_view(r, i, :)
    # Equal cell by cell, a `NaN` equal to a `NaN`.
    same(a, b) = size(a) == size(b) && all(((x, y),) -> isequal(x, y) || x == y, zip(a, b))
    function relerr(a, b)
        return maximum(abs, filter(isfinite, a - b); init = 0.0) /
               maximum(abs, filter(isfinite, b); init = 0.0)
    end
    # The prior after each step of a stream, and its call with no data at once.
    function stream(pe, r = rd, e = edges)
        out = []
        for k in 1:(length(e) - 1)
            pe = partial_fit!(pe, rows(r, (e[k] + 1):e[k + 1]))
            pr = try
                prior(pe)
            catch err
                err
            end
            push!(out, (; pe = pe, pr = pr))
        end
        return out
    end
    batch(pe, k, r = rd, e = edges) = prior(pe, rows(r, 1:e[k + 1]))
    function message(f)
        return try
            f()
            ""
        catch err
            sprint(showerror, err)
        end
    end
    function agrees(x, b)
        return same(x.mu, b.mu) &&
               same(x.sigma, b.sigma) &&
               same(x.X, b.X) &&
               same(x.o_X, b.o_X) &&
               same(x.f_pr.X, b.f_pr.X) &&
               same(x.rr.csr.f, b.rr.csr.f) &&
               same(x.rr.vs, b.rr.vs) &&
               same(x.rr.Ms, b.rr.Ms) &&
               same(x.rr.rw, b.rr.rw) &&
               isequal(x.rr.edof, b.rr.edof) &&
               x.rr.idx == b.rr.idx
    end
    # Equal to rounding, with the same `NaN` cells. The gap over the largest finite entry, and
    # zero when the two are equal, so a block with no finite entry other than zero compares.
    function close_to(p, q; tol = 1e-12)
        gap = maximum(abs, filter(isfinite, p - q); init = 0.0)
        return size(p) == size(q) &&
               isequal(isnan.(p), isnan.(q)) &&
               (iszero(gap) || relerr(p, q) < tol)
    end
    # A move of a batch choice keeps the factor returns of the old basis and selects their
    # columns, where the batch fit solves each row in the new basis, so the two differ by
    # rounding alone (#1605, #1613).
    function near(x, b; tol = 1e-12)
        return all(((p, q),) -> close_to(p, q; tol = tol),
                   ((x.mu, b.mu), (x.sigma, b.sigma), (x.X, b.X), (x.o_X, b.o_X),
                    (x.f_pr.X, b.f_pr.X), (x.rr.csr.f, b.rr.csr.f), (x.rr.vs, b.rr.vs),
                    (x.rr.Ms, b.rr.Ms), (x.rr.rw, b.rr.rw))) && x.rr.idx == b.rr.idx
    end
    dropped(pr) = pr.rr.nf[po.dropped_factor_indices(pr.rr.fcb)]
    style = (; grid_config("Base", rd)..., families = ["style" => nothing])
    industry = grid_config("FamOne", rd)

    @testset "An exponentially weighted Return Forecast folds its rows (#1574)" begin
        # The batch fit is a forward recursion over the rows whose target is known. A step
        # reads its new rows and the `lag + horizon - 1` rows before them, whose targets
        # mature at the step, from the carried state of the recursion. The Reversal and the
        # GrowthRate scores fold from their carried states (#1587, #1598), so the carry keeps
        # the rows of the lag of the prior alone.
        sharpe = IdiosyncraticSharpeUnit()
        ind = grid_config("FamOne", rd).factors
        scores(nm) = DescriptorScores(;
                                      descriptors = [Passthrough(;
                                                                 field = "net_income_ttm"),
                                                     Reversal(; window = 30),
                                                     GrowthRate(; field = "sales_ttm",
                                                                lag = 5)], neutralise = nm,
                                      nw = BlockRegressionWeights(), group = "industry")
        ew(nm, unit; kw...) = ExpWeightedReturnForecast(; scores = scores(nm),
                                                        half_life = 10, scale = 0.5,
                                                        unit = unit, kw...)
        fk = (; lambda = 0.4, c = 0.6, min_assets = 5, pe = GRID_PE, ve = GRID_VE)
        e = (0, 90, 91, 92, 93, 170, 250)
        # The first fit holds two rows, so the first steps carry fewer rows than the gap of
        # four. Passthrough scores and a short variance warm-up let the recursion advance in
        # them. The factor prior reads too few rows until the last step, so only the last
        # step reads out, and it reads the rows and the state of the early steps.
        e0 = (0, 3, 4, 5, 6, 7, 8, 120)
        early = (; grid_config("Base", rd)..., fk..., ofit = UnadjustedForecast(),
                 ve = ExpWeightedVariance(; decay = 2.0^(-1 / 20), min_obs = 2),
                 rfe = ExpWeightedReturnForecast(;
                                                 scores = DescriptorScores(;
                                                                           descriptors = [Passthrough(;
                                                                                                      field = "net_income_ttm"),
                                                                                          Passthrough(;
                                                                                                      field = "sales_ttm")]),
                                                 half_life = 10, horizon = 2, lag = 3))
        st = partial_fit!(CrossSectionalFactorPrior(; early...), rows(rd, 1:3))
        st = partial_fit!(partial_fit!(st, rows(rd, 4:4)), rows(rd, 5:8)).cache
        @test size(st.fh, 1) == 7 && st.fst.n == 2
        wv = WindowedVariance(;
                              ve = ExpWeightedVariance(; decay = 2.0^(-1 / 20),
                                                       min_obs = 5), window = 60)
        # The batch choice of `style` moves at the second step, and the move folds (#1605). A
        # rolling window does not fold, so it fits every observation again from an empty state
        # of the recursion. A refit leaves a plain `Matrix`, and a step appends to a view of a
        # backing.
        cases = (((; fk..., factors = ind, families = ["industry" => nothing],
                   rfe = ew(["industry", "style1"], sharpe)), e),
                 ((; fk..., factors = ind, lag = 2,
                   rfe = ew(["industry", "style1"], IdiosyncraticReturnUnit(); horizon = 3,
                            lag = 2, min_obs = 20, normalise = false)), e),
                 ((; style..., fk..., ofit = UnadjustedForecast(),
                   rfe = ew(nothing, sharpe; horizon = 2, lag = 3)), e), (early, e0),
                 ((; style..., fk..., ofit = ScoreNeutralisation(),
                   rfe = ew(nothing, IdiosyncraticReturnUnit())), edges),
                 ((; style..., fk..., ve = wv, rfe = ew(["style1"], sharpe; horizon = 2)),
                  edges))
        for (cfg, ee) in cases
            pe = CrossSectionalFactorPrior(; cfg...)
            @test po.lookback(pe) == (cfg === early ? 2 : 30)
            @test po.cross_sectional_carry_rows(pe) == pe.lag + 1
            for (k, x) in enumerate(stream(pe, rd, ee))
                # A block too short for a fit refuses on both sides.
                b = try
                    batch(pe, k, rd, ee)
                catch err
                    err
                end
                st = x.pe.cache
                if b isa Exception
                    @test x.pr isa Exception
                    continue
                end
                # A window that the prior cannot price gives the `NaN` estimate on both sides
                # (#2587, #2601).
                if po.prices_no_asset(b)
                    @test po.prices_no_asset(x.pr)
                    @test isequal(x.pr.mu, b.mu) && isequal(x.pr.sigma, b.sigma)
                    continue
                end
                if k > 1
                    @test isa(st.csr.f, SubArray) == !isa(pe.ve, WindowedVariance)
                end
                rf, rb = x.pr.rr.forecast, b.rr.forecast
                @test size(st.win.X, 1) <= 6
                @test size(st.fh) == size(st.vs) == size(rb.hist)
                @test relerr(x.pr.mu, b.mu) < 1e-13 &&
                      relerr(x.pr.sigma, b.sigma) < 1e-13 &&
                      relerr(rf.hist, rb.hist) < 1e-13
                @test isequal(isnan.(rf.hist), isnan.(rb.hist))
                # The state of the recursion equals the one of the batch fit.
                @test rf.n == rb.n == st.fst.n
                @test relerr(rf.A, rb.A) < 1e-13 && relerr(rf.c, rb.c) < 1e-13
                @test isequal(isnan.(rf.coef), isnan.(rb.coef)) &&
                      relerr(rf.coef, rb.coef) < 1e-12
            end
        end
        # A step copies the carried state, so the state of an earlier step stays as it is.
        pe = CrossSectionalFactorPrior(; first(first(cases))...)
        pe = partial_fit!(partial_fit!(pe, rows(rd, 1:90)), rows(rd, 91:91))
        A0 = copy(pe.cache.fst.A)
        st0 = pe.cache
        partial_fit!(pe, rows(rd, 92:92))
        @test st0.fst.A == A0
    end

    @testset "The blend of a step reads the variance of the true residuals (#3128, #3165)" begin
        # Asset 1 is alone in "A" at each row, and asset 2 is alone in "B" at rows 61 to 80. The
        # asset 2 has no return at rows 78 to 81. Asset 3 is back in "B" from row 81. The return
        # of row 82 reads the exposures of row 81, so asset 2 has a sibling there, and the
        # variance that it reads rests on the true residuals before row 61.
        T, n = 110, 12
        rng = StableRNG(3128)
        lvl = repeat(permutedims([a == 1 ? "A" : (a <= 3 ? "B" : "C") for a in 1:n]), T)
        lvl[61:80, 3] .= "C"
        X = 0.01 .* randn(rng, T, n)
        X[78:81, 2] .= NaN
        lp = ReturnsResult(; nx = ["a$a" for a in 1:n], X = X,
                           pnl = asset_panel([NumericPanelInput(; name = "market_cap",
                                                                vals = repeat(exp.(20 .+
                                                                                   randn(rng,
                                                                                         1,
                                                                                         n)),
                                                                              T)),
                                              CategoricalPanelInput(; name = "industry",
                                                                    vals = lvl)]))
        fc = ["market" => ConstantExposure(),
              "industry" => OneHotExposure(; field = "industry", family = "industry")]
        e = (0, 60, 79, 80, 81, 82, T)
        ewv = ExpWeightedVariance(; decay = 2.0^(-1 / 20), min_obs = 2)
        function estimator(wa, leverage, ve = ewv)
            return CrossSectionalFactorPrior(; min_assets = 5, pe = GRID_PE,
                                             cre = CrossSectionalLinearRegression(;
                                                                                  leverage = leverage),
                                             wa = wa, ve = ve,
                                             families = ["industry" => nothing],
                                             factors = fc)
        end
        totals_one(rr) = all(isapprox(1; rtol = 1e-12), sum(rr.rw; dims = 2))
        fills = (CapitalisationInverseVarianceFill(), ZeroInverseVarianceFill())
        for lambda in (0.0, 0.5, 1.0), leverage in (true, false), fill in fills
            pe = estimator(BlendedInverseVarianceWeights(; lambda = lambda,
                                                         inverse_variance_fill = fill),
                           leverage)
            for (k, x) in enumerate(stream(pe, lp, e))
                b = batch(pe, k, lp, e)
                @test near(x.pr, b; tol = 1e-11)
                @test isnothing(b.rr.csr.h1) == !leverage
                @test totals_one(b.rr) && totals_one(x.pr.rr)
                if iszero(lambda)
                    # The blend is then the capitalisation weights, so its fit is theirs.
                    m = batch(estimator(MarketCapWeights(), leverage), k, lp, e).rr.csr.f
                    @test close_to(b.rr.csr.f, m; tol = 1e-11)
                    @test close_to(x.pr.rr.csr.f, m; tol = 1e-11)
                end
            end
        end
        # Asset 2 is delisted at rows 80 to 89, and lists again at row 90 beside asset 3 or alone.
        # Asset 4 lists at row 70 as the only asset of "D". Row `t` of the fit reads the
        # exposures of row `t`, so it is the first observation of an asset that lists at `t`. The
        # row before it has an active asset with no residual. `ewv` drops the history of asset 2
        # at the delisting. The available-case variance goes on with it, so it has a value there
        # that rests on the true residuals before row 61, and the asset takes a weight by it
        # beside a sibling. The return of row 80 can be finite, as that of a delisting is, and no
        # variance reads it.
        amsk = trues(T, n)
        amsk[80:89, 2] .= false
        amsk[1:69, 4] .= false
        Xn = ifelse.(amsk, 0.01 .* randn(rng, T, n), NaN)
        mcap = repeat(exp.(20 .+ randn(rng, 1, n)), T)
        e = (0, 60, 70, 71, 72, 90, 91, 92, T)
        available = SimpleVariance(; cvg = CoveragePolicy())
        for ve in (ewv, available), beside in (true, false), lambda in (0.5, 1.0),
            (gone, fill) in zip((NaN, 0.013), fills)

            X = copy(Xn)
            X[80, 2] = gone
            lvl = repeat(permutedims([a == 1 ? "A" : (a <= 3 ? "B" : "C") for a in 1:n]), T)
            lvl[61:(beside ? 89 : T), 3] .= "C"
            lvl[:, 4] .= "D"
            lp = ReturnsResult(; nx = ["a$a" for a in 1:n], X = X,
                               pnl = asset_panel([NumericPanelInput(; name = "market_cap",
                                                                    vals = mcap),
                                                  CategoricalPanelInput(; name = "industry",
                                                                        vals = lvl)];
                                                 amsk = amsk))
            pe = estimator(BlendedInverseVarianceWeights(; lambda = lambda,
                                                         inverse_variance_fill = fill),
                           true, ve)
            steps = stream(pe, lp, e)
            for (k, x) in enumerate(steps)
                @test near(x.pr, batch(pe, k, lp, e); tol = 1e-11)
            end
            rr = prior(pe, lp).rr
            g = prior(estimator(MarketCapWeights(), true), lp).rr.rw
            g = g ./ sum(g; dims = 2)
            @test totals_one(rr)
            @test isnan(rr.vs[89, 2]) == (ve === ewv)
            @test isfinite(rr.csr.eps[79, 2]) == isfinite(gone)
            @test !rr.csr.h1[79, 2] && !rr.amr[79, 2]
            for x in (rr, last(steps).pr.rr)
                if beside && ve === available
                    @test !isapprox(x.rw[90, 2], g[90, 2]; rtol = 1e-3)
                else
                    # No variance: the weight of the rule beside a sibling, and the whole
                    # capitalisation weight of an asset that is alone.
                    c = beside && isa(fill, ZeroInverseVarianceFill) ? 1 - lambda : 1
                    @test x.rw[90, 2] ≈ c * g[90, 2] atol = 1e-15
                end
            end
            @test iszero(rr.csr.eps[90, 2]) == !beside
            @test rr.rw[70, 4] ≈ g[70, 4] rtol = 1e-13
            @test iszero(rr.csr.eps[70, 4])
        end
    end

    @testset "A step reads the variance of an asset that was alone as the batch does (#3165, #3166)" begin
        # Asset 1 is alone in "A" from the first row, and asset 2 is alone in "B" at rows 41 to
        # 70. Asset 3 joins "A" and asset 4 comes back to "B" at row 71. Row `t` of the fit reads
        # the exposures of row `t`. The steps cut the stream before, at and after row 71.
        T, n = 110, 14
        rng = StableRNG(3165)
        lvl = repeat(permutedims([a == 1 ? "A" : (a == 2 || a == 4 ? "B" : "C")
                                  for a in 1:n]), T)
        lvl[41:70, 4] .= "C"
        lvl[71:T, 3] .= "A"
        X = 0.01 .* randn(rng, T, n)
        mcap = repeat(exp.(20 .+ 0.5 .* randn(rng, 1, n)), T)
        lp = ReturnsResult(; nx = ["a$a" for a in 1:n], X = X,
                           pnl = asset_panel([NumericPanelInput(; name = "market_cap",
                                                                vals = mcap),
                                              NumericPanelInput(; name = "s1",
                                                                vals = randn(rng, T, n)),
                                              CategoricalPanelInput(; name = "industry",
                                                                    vals = lvl)]))
        rfe = ExpWeightedReturnForecast(;
                                        scores = DescriptorScores(;
                                                                  descriptors = [Passthrough(;
                                                                                             field = "s1")]),
                                        half_life = 10, horizon = 1, lag = 1)
        ewv = ExpWeightedVariance(; decay = 2.0^(-1 / 20), min_obs = 5)
        rav = RegimeAdjustedExpWeightedVariance(; min_obs = 5, centring = PreCentred())
        available = SimpleVariance(; cvg = CoveragePolicy())
        window = WindowedVariance(; ve = available, window = collect(1:60))
        fills = (CapitalisationInverseVarianceFill(), ZeroInverseVarianceFill())
        # A window of indices needs each of its rows at the first step.
        steps(ve) = (0, (ve === window ? () : (60,))..., 69, 70, 71, 72, 76, 77, T)
        g = mcap[1, :] .^ 0.5
        g ./= sum(g)
        for ve in (ewv, rav, available, window),
            (rule, fill) in
            ((UnmaskedLeverageOne(), fills[1]), (MaskedLeverageOne(), fills[1]),
             (UnmaskedLeverageOne(), fills[2]))

            pe = CrossSectionalFactorPrior(; lambda = 0.4, c = 0.6, min_assets = 5,
                                           pe = GRID_PE,
                                           wa = BlendedInverseVarianceWeights(;
                                                                              lambda = 1.0,
                                                                              inverse_variance_fill = fill),
                                           ve = ve, variance_leverage_one_mask = rule,
                                           rfe = rfe, families = ["industry" => nothing],
                                           factors = ["market" => ConstantExposure(),
                                                      "industry" => OneHotExposure(;
                                                                                   field = "industry",
                                                                                   family = "industry")])
            e = steps(ve)
            for (k, x) in enumerate(stream(pe, lp, e))
                b = batch(pe, k, lp, e)
                @test near(x.pr, b; tol = 1e-11)
                @test close_to(x.pr.rr.vs, b.rr.vs) && close_to(x.pr.rr.rw, b.rr.rw)
                @test x.pr.rr.variance_leverage_one_mask ===
                      b.rr.variance_leverage_one_mask ===
                      rule
                @test isequal(isnan.(x.pr.rr.edof), isnan.(b.rr.edof))
                @test close_to(x.pr.rr.forecast.hist, b.rr.forecast.hist; tol = 1e-11)
            end
            rr = prior(pe, lp).rr
            @test all(rr.csr.h1[1:70, 1]) && !any(rr.csr.h1[71:end, 1])
            # The variance of asset 1 needs true residuals, and the first one is at row 71.
            wait = ve === window ? (T - 1) : ve === available ? 72 : 75
            # The zero rule gives it no weight from there until the variance arrives.
            whole = isa(fill, ZeroInverseVarianceFill) ? 70 : wait
            @test all(isapprox(g[1]; rtol = 1e-12), rr.rw[1:whole, 1])
            @test all(iszero, rr.rw[(whole + 1):wait, 1])
            @test rr.rw[T - 1, 1] > 0 || ve === window
            # The variance that the block states follows the rule.
            if isa(rule, MaskedLeverageOne)
                @test all(isnan, rr.vs[1:(wait - 1), 1])
                @test rr.vs[70, 2] > 0
            else
                @test iszero(rr.vs[70, 1])
            end
            # A window of the rows 1 to 60 holds the zeros alone, so no reader takes its zero.
            v = po.forecast_idiosyncratic_variances(rr)
            @test ve !== window || all(isnan, v[:, 1])
            @test ve !== window || iszero(rr.vs[end, 1]) == isa(rule, UnmaskedLeverageOne)
        end
    end

    @testset "A finite return of an inactive asset ends no mark (#3121, #3122, #3128)" begin
        # Asset 1 is alone in "A" at rows 1 to 79, and it is delisted at rows 80 to 89. At row 90
        # it is active with no residual, and asset 3 joins "A". The available-case variance goes
        # on with the history, so the variance after row 90 is the zero of the rows before the
        # delisting. The return of row 80 is that of a delisting, or a feed writes zeros at each
        # inactive row. No variance reads them, so the variance keeps its mark: the forecast fit
        # and the metric accept the zero. The variance of the blend has no true residual at all.
        # So the asset keeps its capitalisation weight at row 90, as each asset with no variance.
        T, n = 110, 12
        rng = StableRNG(3121)
        lvl = repeat(permutedims([a == 1 ? "A" : (a <= 3 ? "B" : "C") for a in 1:n]), T)
        lvl[90:T, 3] .= "A"
        amsk = trues(T, n)
        amsk[80:89, 1] .= false
        Xn = 0.01 .* randn(rng, T, n)
        mcap = repeat(exp.(20 .+ randn(rng, 1, n)), T)
        s1 = randn(rng, T, n)
        e = (0, 60, 79, 80, 81, 90, 91, 92, T)
        metric = InverseIdiosyncraticVarianceMetric()
        scores = DescriptorScores(; descriptors = [Passthrough(; field = "s1")])
        ewf(horizon) = ExpWeightedReturnForecast(; scores = scores, half_life = 10,
                                                 horizon = horizon, lag = 1)
        function estimator(wa; cvg = CoveragePolicy(), rfe = ewf(1))
            return CrossSectionalFactorPrior(; lambda = 0.4, c = 0.6, min_assets = 5,
                                             pe = GRID_PE, wa = wa,
                                             ve = SimpleVariance(; cvg = cvg),
                                             families = ["industry" => nothing],
                                             factors = ["market" => ConstantExposure(),
                                                        "industry" => OneHotExposure(;
                                                                                     field = "industry",
                                                                                     family = "industry")],
                                             rfe = rfe)
        end
        function panel(gone, lvl = lvl)
            X = copy(Xn)
            X[80:89, 1] = gone
            return ReturnsResult(; nx = ["a$a" for a in 1:n], X = X,
                                 pnl = asset_panel([NumericPanelInput(; name = "market_cap",
                                                                      vals = mcap),
                                                    NumericPanelInput(; name = "s1",
                                                                      vals = s1),
                                                    CategoricalPanelInput(;
                                                                          name = "industry",
                                                                          vals = lvl)];
                                                   amsk = amsk))
        end
        lambda = 0.5
        pe = estimator(BlendedInverseVarianceWeights(; lambda = lambda))
        none = panel(fill(NaN, 10))
        ref = prior(pe, none).rr
        g = prior(estimator(MarketCapWeights()), none).rr.rw
        g = g ./ sum(g; dims = 2)
        for gone in ([0.013; fill(NaN, 9)], zeros(10))
            lp = panel(gone)
            for (k, x) in enumerate(stream(pe, lp, e))
                b = batch(pe, k, lp, e)
                @test near(x.pr, b; tol = 1e-11)
                @test relerr(x.pr.mu, b.mu) < 1e-11
                @test x.pr.rr.amr == b.rr.amr == amsk[2:e[k + 1], :]
                for rr in (b.rr, x.pr.rr)
                    v = po.forecast_idiosyncratic_variances(rr)
                    @test all(isnan, view(v, 1:min(89, size(v, 1)), 1))
                    if e[k + 1] == 90
                        @test isfinite(rr.csr.eps[79, 1]) && !rr.csr.h1[79, 1]
                        @test iszero(rr.vs[89, 1]) && isnan(rr.csr.eps[89, 1])
                        # The metric refuses a variance of zero that has no mark.
                        @test findall(po.leverage_one_assets(rr)) == [1]
                        @test po.orthogonality_weights(metric, rr) ==
                              inv.(po.idiosyncratic_variances(rr))
                        @test isnan(po.cross_sectional_diagnostic_weights(metric, rr)[89,
                                                                                      1])
                        @test isnan(po.idio_diagnostic_data(rr)[2][89, 1])
                    elseif e[k + 1] > 90
                        # Asset 3 has the exposure of the level too, so asset 1 is not alone,
                        # and its weight matters.
                        @test !rr.csr.h1[90, 1]
                        @test rr.rw[90, 1] ≈ g[90, 1] rtol = 1e-12
                    end
                end
            end
            # The return of an inactive asset moves no weight and no factor return.
            rr = prior(pe, lp).rr
            @test close_to(rr.rw, ref.rw) && close_to(rr.csr.f, ref.csr.f)
            @test close_to(rr.vs, ref.vs)
            # A slot that reads the history of a forecast that computes none: each row of it
            # is a fit on a block that is cut to an observation, in the batch and in the step.
            rl, bl = CarryHistoryShrinkage(), CarryHistoryShrinkage()
            hist(l) = po.rebuild_struct(pe, (; lambda = l, rfe = VarianceReadForecast()))
            for (k, x) in enumerate(stream(hist(rl), lp, e))
                b = batch(hist(bl), k, lp, e)
                @test near(x.pr, b; tol = 1e-11)
                @test relerr(rl.seen[k], bl.seen[k]) < 1e-11
                if e[k + 1] >= 90
                    @test iszero(rl.seen[k][89, 1]) && iszero(bl.seen[k][89, 1])
                end
            end
        end

        # `ExpireCoverage` keeps the variance of a delisted asset for `after` rows, so it is
        # finite at an inactive row whose return can be finite too. Asset 3 is in "A" to row 76,
        # so asset 1 is alone at rows 77 to 79. Row `t` of the fit holds the return of row
        # `t + 1`, so the fit marks its rows 77 and 78, and its row 79 holds the true return of
        # row 80. The variance there last read a marked residual. The forward target of an
        # earlier row, at which the asset was active, reads that return and no other one, in the
        # batch and in the step (#3121). A Target Return Forecast in the return unit and with no
        # calibration reads no variance, so it takes the sample of row 78 too.
        lvle = copy(lvl)
        lvle[1:76, 3] .= "A"
        held = CoveragePolicy(; delist = ExpireCoverage(; after = 2))
        tgf = TargetReturnForecast(; scores = scores, half_life = 10.0, horizon = 1,
                                   lag = 1, calibrate = false)
        # The part of the fit that each result keeps: the history of the forecast, or the
        # coefficients of the target regression, which moves with each sample that it reads.
        kept(rf::po.ExpWeightedReturnForecastResult) = rf.hist
        kept(rf::po.TargetReturnForecastResult) = po.StatsAPI.coef(rf.model)
        for (rfe, row) in ((ewf(3), 76), (tgf, 78)),
            gone in ([0.013; fill(NaN, 9)], zeros(10))

            lp = panel(gone, lvle)
            pa = estimator(BlendedInverseVarianceWeights(; lambda = lambda); cvg = held,
                           rfe = rfe)
            @test po.folds_forecast_rows(rfe)
            for (k, x) in enumerate(stream(pa, lp, e))
                b = batch(pa, k, lp, e)
                @test near(x.pr, b; tol = 1e-11)
                @test relerr(x.pr.mu, b.mu) < 1e-11
                @test close_to(kept(x.pr.rr.forecast), kept(b.rr.forecast); tol = 1e-11)
                if e[k + 1] >= 80
                    rr = b.rr
                    @test rr.csr.h1[76:79, 1] == [false, true, true, false]
                    @test isfinite(rr.csr.eps[79, 1]) && isfinite(rr.vs[79, 1])
                    @test !rr.amr[79, 1]
                    y = po.forward_mean_returns(po.forecast_idiosyncratic_returns(rr),
                                                rfe.horizon, rfe.lag)
                    @test y[row, 1] == rr.csr.eps[79, 1]
                end
            end
        end
    end

    @testset "A step keeps the mark of a variance over a missing return, asset $(i) (#3122)" for i in
                                                                                                 (1,
                                                                                                  2)
        # Asset 1 is alone in "A" at each row. Asset 2 is alone in "B" at rows 61 to 79, where
        # asset 3 is in "C", so its variance decays from a positive value there. The asset `i`
        # has no return at row 80, and asset 3 is back in "B" from that row, so the target of
        # the missing row is finite. A fit starts one row late, so row `t` of the returns is row
        # `t - 1` of the fit. The step of row 81 reads the rows 79 and 80 of the fit alone, and
        # the marked row 78 is before them.
        T, n, tg = 110, 12, 80
        rng = StableRNG(3122)
        lvl = repeat(permutedims([a == 1 ? "A" : (a <= 3 ? "B" : "C") for a in 1:n]), T)
        lvl[61:(tg - 1), 3] .= "C"
        X = 0.01 .* randn(rng, T, n)
        X[tg, i] = NaN
        mcap = repeat(exp.(20 .+ randn(rng, 1, n)), T)
        lp = ReturnsResult(; nx = ["a$a" for a in 1:n], X = X,
                           pnl = asset_panel([NumericPanelInput(; name = "market_cap",
                                                                vals = mcap),
                                              NumericPanelInput(; name = "s1",
                                                                vals = randn(rng, T, n)),
                                              CategoricalPanelInput(; name = "industry",
                                                                    vals = lvl)]))
        pe = CrossSectionalFactorPrior(; lambda = 0.4, c = 0.6, min_assets = 5,
                                       pe = GRID_PE,
                                       ve = ExpWeightedVariance(; decay = 2.0^(-1 / 20),
                                                                min_obs = 2),
                                       families = ["industry" => nothing],
                                       factors = ["market" => ConstantExposure(),
                                                  "industry" =>
                                                      OneHotExposure(; field = "industry",
                                                                     family = "industry")],
                                       rfe = ExpWeightedReturnForecast(;
                                                                       scores = DescriptorScores(;
                                                                                                 descriptors = [Passthrough(;
                                                                                                                            field = "s1")]),
                                                                       half_life = 10,
                                                                       horizon = 1,
                                                                       lag = 1))
        e = (0, 60, tg, tg + 1, tg + 2, T)
        b = batch(pe, 5, lp, e).rr
        @test b.csr.h1[tg - 2, i] && !b.csr.h1[tg - 1, i]
        @test isfinite(b.vs[tg - 1, i]) && b.vs[tg - 1, i] == b.vs[tg - 2, i]
        @test iszero(b.vs[tg - 1, i]) == (i == 1)
        @test isfinite(b.csr.eps[tg, 2])
        for (k, x) in enumerate(stream(pe, lp, e))
            b = batch(pe, k, lp, e)
            rf, rb = x.pr.rr.forecast, b.rr.forecast
            @test rf.n == rb.n
            @test relerr(rf.A, rb.A) < 1e-13 && relerr(rf.c, rb.c) < 1e-13
            @test isequal(isnan.(rf.hist), isnan.(rb.hist)) &&
                  relerr(rf.hist, rb.hist) < 1e-13
            @test relerr(x.pr.mu, b.mu) < 1e-13
            # A set reads the mark of asset 1 off the stepped prior as off the batch prior.
            for rule in (MeanLeverageOneVariance(), ZeroLeverageOneVariance())
                ue = OrthogonalUncertaintySet(; leverage_one_variance = rule)
                (mo, so), (mb, sb) = ucs(ue, x.pr), ucs(ue, b)
                @test relerr(mo.L * transpose(mo.L), mb.L * transpose(mb.L)) < 1e-10
                @test relerr(so.Q * transpose(so.Q), sb.Q * transpose(sb.Q)) < 1e-10
                @test relerr(so.C, sb.C) < 1e-10
            end
        end
    end
end
