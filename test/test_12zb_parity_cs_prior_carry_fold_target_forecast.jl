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

    @testset "A Target Return Forecast folds one row from its prequential state (#1581)" begin
        # Under the prequential rule with a LinearModel of no keyword argument, the batch fit
        # and a step run one fold, `return_forecast_step`. The state carries the normal
        # equations, the two calibration regressions and the coefficients of the rows whose
        # target has not matured, so the carry keeps the panel rows of the look-back alone.
        # The Reversal and the GrowthRate scores fold from their carried states (#1587,
        # #1598), so the carry keeps the rows of the lag of the prior alone.
        sharpe = IdiosyncraticSharpeUnit()
        ind = grid_config("FamOne", rd).factors
        ds = DescriptorScores(;
                              descriptors = [Passthrough(; field = "net_income_ttm"),
                                             Reversal(; window = 30),
                                             GrowthRate(; field = "sales_ttm", lag = 5)],
                              group = "industry")
        tf(; kw...) = TargetReturnForecast(; scores = ds, half_life = 10.0, kw...)
        fk = (; lambda = 0.4, c = 0.6, min_assets = 5, pe = GRID_PE, ve = GRID_VE)
        wv = WindowedVariance(;
                              ve = ExpWeightedVariance(; decay = 2.0^(-1 / 20),
                                                       min_obs = 5), window = 60)
        coef(rf) = isnothing(rf.model) ? Float64[] : po.StatsAPI.coef(rf.model)
        function slope(a, b)
            return isequal(a, b) || isapprox(a, b; rtol = 1e-12)
        end
        # The carry equals the batch fit at each step, and returns the same refusal.
        function check(pe, ee, r = rd)
            xs = stream(pe, r, ee)
            for (k, x) in enumerate(xs)
                b = try
                    batch(pe, k, r, ee)
                catch err
                    err
                end
                if !isa(b, LowOrderPrior)
                    @test typeof(x.pr) == typeof(b)
                    continue
                end
                # A window that the prior cannot price gives the `NaN` estimate on both sides
                # (#2587, #2601).
                if po.prices_no_asset(b)
                    @test po.prices_no_asset(x.pr)
                    @test isequal(x.pr.mu, b.mu) && isequal(x.pr.sigma, b.sigma)
                    continue
                end
                rf, rb = x.pr.rr.forecast, b.rr.forecast
                @test relerr(x.pr.mu, b.mu) < 1e-13 && relerr(x.pr.sigma, b.sigma) < 1e-13
                @test relerr(rf.mu, rb.mu) < 1e-13 && isequal(isnan.(rf.mu), isnan.(rb.mu))
                @test relerr(coef(rf), coef(rb)) < 1e-12
                @test slope(rf.calib, rb.calib)
                @test isnothing(rf.ocalib) == isnothing(rb.ocalib)
                @test isnothing(rf.ocalib) || slope(rf.ocalib, rb.ocalib)
                st = x.pe.cache
                @test size(st.fh, 1) == size(st.vs, 1)
                @test size(st.fst.B, 1) <= po.forecast_target_gap(pe.rfe)
            end
            return xs
        end
        e = (0, 90, 91, 92, 93, 170, 250)
        # The default, a Sharpe unit with an intercept, the calibration of the orthogonal
        # part, a member that reads the block alone with a gap of three rows, a batch choice
        # that moves at the second step, and a rolling variance that refits every step. The
        # move folds (#1605). The rolling variance fits every observation again from the
        # scores that the state carries. A refit leaves a plain `Matrix`, and a step appends
        # to a view of a backing.
        for cfg in
            ((; fk..., factors = ind, families = ["industry" => nothing], rfe = tf()),
             (; fk..., factors = ind, rfe = tf(; unit = sharpe, intercept = true)),
             (; fk..., factors = ind, ofit = OrthogonalPartCalibration(), rfe = tf()),
             (; fk..., factors = ind, lag = 2, ofit = UnadjustedForecast(),
              rfe = tf(; whole_history = false, horizon = 2, lag = 2)),
             (; style..., fk..., rfe = tf()), (; style..., fk..., ve = wv, rfe = tf()))
            pe = CrossSectionalFactorPrior(; cfg...)
            @test po.folds_forecast_rows(pe.rfe)
            @test po.lookback(pe) == 30 && po.cross_sectional_carry_rows(pe) == pe.lag + 1
            xs = check(pe, e)
            @test all(x -> size(x.pe.cache.win.X, 1) == pe.lag + 1, xs)
            @test all(x -> isa(x.pe.cache.csr.f, SubArray) == !isa(pe.ve, WindowedVariance),
                      xs[2:end])
        end
        # A target with a keyword argument does not fold under the prequential default, so the
        # carry fits the member again over every row, which is exact.
        gk = LinearModel(; kwargs = (; dropcollinear = true))
        pe = CrossSectionalFactorPrior(; fk..., factors = ind, rfe = tf(; target = gk))
        @test !po.folds_forecast_rows(pe.rfe)
        for (k, x) in enumerate(stream(pe, rd, e))
            b = batch(pe, k, rd, e)
            @test relerr(x.pr.mu, b.mu) < 1e-13 && relerr(x.pr.sigma, b.sigma) < 1e-13
            @test relerr(x.pr.rr.forecast.mu, b.rr.forecast.mu) < 1e-13 &&
                  isequal(isnan.(x.pr.rr.forecast.mu), isnan.(b.rr.forecast.mu))
        end
        # Under `whole_history` a row before the block trains the fit when its forward window
        # reaches into the block. With a gap of four rows the first row before the block
        # matures at the fourth block row, after the first fit, so a step reads it again.
        pas = DescriptorScores(;
                               descriptors = [Passthrough(; field = "net_income_ttm"),
                                              Passthrough(; field = "sales_ttm")])
        pe = CrossSectionalFactorPrior(; style..., fk...,
                                       rfe = TargetReturnForecast(; scores = pas, lag = 4,
                                                                  half_life = 10.0))
        @test po.cross_sectional_carry_rows(pe) == 2
        check(pe, (0, 3, 4, 5, 6, 7, 8, 12, 40))
        # A horizon above one under `whole_history` folds too (#1588), and the carry keeps the
        # rows of the look-back alone.
        h2 = CrossSectionalFactorPrior(; fk..., factors = ind, rfe = tf(; horizon = 2))
        @test po.folds_forecast_rows(h2.rfe)
        @test po.cross_sectional_carry_rows(h2) == 2
        # A slot that reads the history reads the rows of the fold: the row of an
        # observation is the forecast of a fit through that observation.
        rl, bl = CarryHistoryShrinkage(), CarryHistoryShrinkage()
        cfg = (; fk..., factors = ind, rfe = tf())
        pc = CrossSectionalFactorPrior(; cfg..., lambda = rl)
        pb = CrossSectionalFactorPrior(; cfg..., lambda = bl)
        for (k, x) in enumerate(stream(pc, rd, e))
            b = batch(pb, k, rd, e)
            @test relerr(rl.seen[k], bl.seen[k]) < 1e-13
            @test isequal(isnan.(rl.seen[k]), isnan.(bl.seen[k]))
            @test isapprox(x.pr.rr.lambda, b.rr.lambda; rtol = 1e-12)
            @test size(x.pe.cache.hist, 1) == size(x.pe.cache.fh, 1) - 1
        end
    end

    @testset "A walk-forward calibration in the batch prior and in the carry (#2984, #3013)" begin
        ind = grid_config("FamOne", rd).factors
        ds = DescriptorScores(; descriptors = [Passthrough(; field = "net_income_ttm")],
                              group = "industry")
        ts = collect(Date(2024, 1, 1):Day(1):(Date(2024, 1, 1) + Day(size(rd.X, 1) - 1)))
        rdt = po.rebuild_struct(rd, (; ts = ts))
        fk = (; factors = ind, lambda = 0.4, c = 0.6, min_assets = 5, pe = GRID_PE,
              ve = GRID_VE)
        prior_of(cv; kw...) = CrossSectionalFactorPrior(; fk...,
                                                        rfe = TargetReturnForecast(;
                                                                                   scores = ds,
                                                                                   half_life = 10.0,
                                                                                   cv = cv,
                                                                                   kw...))
        weekly = DateWalkForward(2, 1; period = Week(1))
        e = (0, 60, 61, 90)
        # One sample tests each fold, so the rule of two samples for each fold never ended the
        # warm-up of the first scheme. The second one needs the timestamps of every step.
        for pe in (prior_of(IndexWalkForward(400, 1)), prior_of(weekly),
                   prior_of(weekly; whole_history = false))
            for (k, x) in enumerate(stream(pe, rdt, e))
                b = batch(pe, k, rdt, e)
                @test isfinite(b.rr.forecast.calib)
                @test isapprox(x.pr.rr.forecast.calib, b.rr.forecast.calib; rtol = 1e-12)
                @test near(x.pr, b)
            end
        end
        # The matrix method reads the timestamps from its keyword.
        r1 = rows(rdt, 1:60)
        b = prior(prior_of(weekly), r1)
        m = prior(prior_of(weekly), r1.X, r1.F, r1.pnl; ts = r1.ts, iv = r1.iv,
                  ivpa = r1.ivpa)
        @test isequal(m.mu, b.mu)
        # Every other forecast carries no timestamp.
        pq = partial_fit!(prior_of(PrequentialCalibration()), rows(rdt, 1:60))
        @test isnothing(pq.cache.win.ts)
        # A step with no timestamp is refused by name.
        pd = partial_fit!(prior_of(weekly), rows(rdt, 1:60))
        @test length(pd.cache.win.ts) == 60
        @test occursin("timestamps", message(() -> partial_fit!(pd, rows(rd, 61:62))))
        @test occursin("carries no timestamps `ts`",
                       message(() -> prior(prior_of(weekly), rows(rd, 1:60))))
    end
end
