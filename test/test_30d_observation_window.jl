#=
`ObservationWindow`, the first step of a `Pipeline` that keeps a window of the rows of the
data. One equality defines it: a pipeline with the window equals the pipeline without it on
the data sliced by hand at `observation_window_rows(w, data)`. Every testset below checks one
consequence of that equality, or one refusal.
=#
using Test, PortfolioOptimisers, TimeSeries, Dates, StableRNGs, TimeZones, LinearAlgebra
using PortfolioOptimisers: port_opt_view, observation_window_rows

@testset "ObservationWindow" begin
    po = PortfolioOptimisers

    T, N = 80, 4
    ts = Date(2020, 1, 1) .+ Day.(0:(T - 1))
    P = 100 .* cumprod(1 .+ 0.01 .* randn(StableRNG(11), T, N); dims = 1)
    nx = string.("A", 1:N)
    pr = PricesResult(; X = TimeArray(ts, P, nx))
    rd = po.prices_to_returns(pr.X)
    rd_nots = ReturnsResult(; nx = nx, X = Matrix(rd.X))
    tail(p) = (PricesToReturns(), EmpiricalPrior(), InverseVolatility())
    rtail() = (EmpiricalPrior(), InverseVolatility())
    hand(w, d) = port_opt_view(d, observation_window_rows(w, d), :)
    function same_fit(w, d)
        steps = isa(d, PricesResult) ? tail(d) : rtail()
        a = fit(Pipeline(; steps = (w, steps...)), d)
        b = fit(Pipeline(; steps = steps), hand(w, d))
        return isequal(a.w, b.w) && a.results[1].rows == observation_window_rows(w, d)
    end

    @testset "construction" begin
        w = ObservationWindow(; length = 5)
        @test w.length isa CountOf && w.partial
        @test ObservationWindow(; length = 0.5).length isa FractionOf
        @test_throws ArgumentError ObservationWindow()
        @test_throws ArgumentError ObservationWindow(; start = 1, stop = 5, length = 2)
        @test_throws ArgumentError ObservationWindow(; start = 1, stop = Date(2020))
        @test_throws ArgumentError ObservationWindow(; start = Date(2020), stop = 5)
        @test_throws DomainError ObservationWindow(; start = 5, stop = 1)
        @test_throws DomainError ObservationWindow(; start = Date(2021), stop = Date(2020))
        @test_throws DomainError ObservationWindow(; start = 0)
        @test_throws DomainError ObservationWindow(; stop = -1)
        @test_throws DomainError ObservationWindow(; length = Day(0))
        @test_throws DomainError ObservationWindow(; length = Day(0) + Month(0))
        tz = tz"Europe/London"
        @test_throws ArgumentError ObservationWindow(;
                                                     start = ZonedDateTime(2020, 1, 1, tz),
                                                     stop = DateTime(2020, 2, 1))
        # Each entry of a schedule passes the checks of construction.
        @test_throws DomainError ObservationWindow(;
                                                   length = TimeDependent([CountOf(2),
                                                                           Day(0)]))
        w = ObservationWindow(; length = TimeDependent([CountOf(2), CountOf(3)]))
        @test po.is_time_dependent(w)
        # The entries of one fold are checked together: `start = 6` and `stop = 2` at fold 2.
        @test_throws DomainError ObservationWindow(; start = TimeDependent([1, 6, 1, 1]),
                                                   stop = TimeDependent([5, 2, 5, 5]))
        # Each fold of this schedule gives a valid window, and no bound outside a fold.
        w = ObservationWindow(; start = TimeDependent([1, nothing]),
                              stop = TimeDependent([5, 9]),
                              length = TimeDependent([nothing, CountOf(2)]))
        ctx = po.TimeDependentContext(; i = 2, n = 2, rd = rd, train_idx = [1:9, 1:9],
                                      test_idx = [10:12, 10:12])
        w2 = po.update_time_dependent_estimator(w, ctx)
        @test isnothing(w2.start) && w2.stop == 9 && w2.length == CountOf(2)
        # The values outside a fold are checked together when they give a bound.
        @test_throws DomainError ObservationWindow(;
                                                   start = TimeDependent([1, 2];
                                                                         default = 5),
                                                   stop = TimeDependent([5, 9];
                                                                        default = 3))
        # A function schedule is checked at its fold.
        @test po.is_time_dependent(ObservationWindow(;
                                                     length = TimeDependent(ctx -> CountOf(3)),
                                                     start = TimeDependent([1, 2])))
        @test !po.is_time_dependent(ObservationWindow(; length = 3))
        @test Pipeline(; steps = (ObservationWindow(; length = 3), rtail()...)).names ==
              ("window", "prior", "opt")
    end

    @testset "the rounding mode of a fraction (#3018)" begin
        # 0.28 of 80 price rows is 22.4 rows, and 0.001 of them is one row in each mode.
        rows_of(; kw...) = observation_window_rows(ObservationWindow(; kw...), pr)
        for (r, k) in
            ((RoundDown, 22), (RoundNearest, 22), (RoundNearestTiesUp, 22), (RoundUp, 23),
             (RoundFromZero, 23))
            @test rows_of(; length = FractionOf(0.28), rounding = r) == (81 - k):80
            @test rows_of(; start = 5, length = FractionOf(0.28), rounding = r) == 5:(4 + k)
            @test rows_of(; stop = 40, length = FractionOf(0.28), rounding = r) ==
                  (41 - k):40
            @test po.window_length(FractionOf(0.001), 80, r) === CountOf(1)
            # A count, a period and `nothing` round nothing.
            @test all(x -> po.window_length(x, 80, r) === x, (CountOf(90), Day(3), nothing))
        end
        @test ObservationWindow(; length = 0.28).rounding === RoundDown
        @test rows_of(; length = FractionOf(0.28)) == 59:80
        w = ObservationWindow(; length = FractionOf(0.28), rounding = RoundUp)
        @test ObservationWindow(nothing, nothing, 0.28, true, RoundUp) === w
        @test same_fit(w, pr) && same_fit(w, rd)
        # A schedule of the length rounds by the mode of the window, at a fold and outside it.
        w = ObservationWindow(;
                              length = TimeDependent([FractionOf(0.28), FractionOf(0.5)];
                                                     default = FractionOf(0.28)),
                              rounding = RoundUp)
        ctx = po.TimeDependentContext(; i = 1, n = 2, rd = rd, train_idx = [1:9, 1:9],
                                      test_idx = [10:12, 10:12])
        w1 = po.update_time_dependent_estimator(w, ctx)
        @test w1.length === FractionOf(0.28) && w1.rounding === RoundUp
        @test po.reset_time_dependent_step(w).rounding === RoundUp
        @test fit(Pipeline(; steps = (w, tail(pr)...)), pr).results[1].rows == 58:80
    end

    @testset "the rows function is not the price-level `window_rows`" begin
        # `window_rows` counts the return rows that a price-level statistic reads. The rows
        # of a window are another function, so one generic function holds no two meanings.
        @test observation_window_rows !== po.window_rows
        @test !hasmethod(po.window_rows, Tuple{ObservationWindow, typeof(rd)})
        @test !hasmethod(observation_window_rows, Tuple{Nothing})
    end

    @testset "rows of each form" begin
        @test observation_window_rows(ObservationWindow(; length = CountOf(10)), rd) ==
              70:79
        @test observation_window_rows(ObservationWindow(; length = CountOf(10)), pr) ==
              71:80
        @test observation_window_rows(ObservationWindow(; length = FractionOf(0.25)), pr) ==
              61:80
        @test observation_window_rows(ObservationWindow(; start = 5, length = CountOf(3)),
                                      rd) == 5:7
        @test observation_window_rows(ObservationWindow(; start = 5,
                                                        length = FractionOf(0.1)), pr) ==
              5:12
        @test observation_window_rows(ObservationWindow(; stop = 20, length = CountOf(5)),
                                      rd) == 16:20
        @test observation_window_rows(ObservationWindow(; stop = 20,
                                                        length = FractionOf(0.1)), pr) ==
              13:20
        @test observation_window_rows(ObservationWindow(; start = 3, stop = 9), rd) == 3:9
        @test observation_window_rows(ObservationWindow(; start = 70), rd) == 70:79
        @test observation_window_rows(ObservationWindow(; stop = 4), rd) == 1:4
        # A period ending at the last row, at a date, and at a position: `(t - p, t]`.
        @test observation_window_rows(ObservationWindow(; length = Day(10)), pr) == 71:80
        @test observation_window_rows(ObservationWindow(; stop = Date(2020, 1, 20),
                                                        length = Day(5)), pr) == 16:20
        @test observation_window_rows(ObservationWindow(; stop = 20, length = Week(1)),
                                      pr) == 14:20
        @test observation_window_rows(ObservationWindow(; length = Week(1) + Day(2)), pr) ==
              72:80
        # A period from a date and from a position: `[t, t + p)`.
        @test observation_window_rows(ObservationWindow(; start = Date(2020, 1, 5),
                                                        length = Day(5)), pr) == 5:9
        @test observation_window_rows(ObservationWindow(; start = 5, length = Day(5)),
                                      pr) == 5:9
        @test observation_window_rows(ObservationWindow(; start = Date(2020, 1, 5),
                                                        stop = Date(2020, 1, 9)), pr) == 5:9
        # A `Date` bound selects the rows of `DateTime` timestamps from midnight.
        tsd = DateTime(2020, 1, 1, 12) .+ Day.(0:(T - 1))
        rdt = ReturnsResult(; nx = nx, X = Matrix(rd.X)[:, :], ts = tsd[2:end])
        @test observation_window_rows(ObservationWindow(; start = Date(2020, 1, 5),
                                                        stop = Date(2020, 1, 9)), rdt) ==
              4:7
        @test observation_window_rows(ObservationWindow(; stop = DateTime(2020, 1, 9, 12),
                                                        length = Hour(48)), rdt) == 7:8
        # A zoned clock, with a calendar period.
        tz = tz"America/New_York"
        tsz = ZonedDateTime(2020, 3, 1, 12, tz) .+ Day.(0:(T - 2))
        rdz = ReturnsResult(; nx = nx, X = Matrix(rd.X), ts = tsz)
        wz = ObservationWindow(; start = ZonedDateTime(2020, 3, 5, 12, tz),
                               length = Day(10))
        @test observation_window_rows(wz, rdz) == 5:14
        @test same_fit(wz, rdz)
        @test_throws ArgumentError observation_window_rows(ObservationWindow(;
                                                                             start = Date(2020,
                                                                                          3,
                                                                                          5)),
                                                           rdz)
        # A period from a position after the last row counts from the last row. A count
        # counts from the position itself.
        @test observation_window_rows(ObservationWindow(; stop = 100, length = Day(5)),
                                      rd) == 75:79
        @test isempty(observation_window_rows(ObservationWindow(; stop = 100,
                                                                length = CountOf(5)), rd))
        # A window with no row.
        @test isempty(observation_window_rows(ObservationWindow(; start = Date(2030, 1, 1)),
                                              pr))
        @test isempty(observation_window_rows(ObservationWindow(; start = 200), rd))
        @test isempty(observation_window_rows(ObservationWindow(; stop = Date(2010, 1, 1)),
                                              pr))
    end

    @testset "partial and the record of the kept rows" begin
        res = ObservationWindowResult(; rows = 2:5)
        @test res.rows == 2:5 && !res.clamped && isnothing(res.ts_first)
        @test isnothing(po.assert_window_refit(Pipeline(; steps = rtail())))
        res = fit_preprocessing(ObservationWindow(; length = CountOf(100)), rd)
        @test res.rows == 1:79 && res.clamped
        @test res.ts_first == rd.ts[1] && res.ts_last == rd.ts[end]
        res = fit_preprocessing(ObservationWindow(; length = CountOf(100), partial = false),
                                rd)
        @test isempty(res.rows) && res.clamped && isnothing(res.ts_first)
        # A prediction reads every row, so neither half of the window cuts new data.
        w5 = ObservationWindow(; length = CountOf(5))
        @test apply_preprocessing(w5, pr) === pr && apply_preprocessing(w5, rd) === rd
        @test apply_preprocessing(fit_preprocessing(w5, rd), rd) === rd
        @test apply_preprocessing(fit_preprocessing(w5, pr), pr) === pr
        res = fit_preprocessing(ObservationWindow(; length = CountOf(5)), rd_nots)
        @test res.rows == 75:79 && !res.clamped && isnothing(res.ts_last)
        for w in (ObservationWindow(; start = 70, length = CountOf(20)),
                  ObservationWindow(; stop = 100), ObservationWindow(; start = 70, stop = 100),
                  ObservationWindow(; length = Year(1)),
                  ObservationWindow(; start = Date(2019, 12, 1)),
                  ObservationWindow(; stop = Date(2021, 1, 1)),
                  ObservationWindow(; start = 60, length = Day(30)))
            @test fit_preprocessing(w, pr).clamped
        end
        @test !fit_preprocessing(ObservationWindow(; length = Day(30)), pr).clamped
        @test !fit_preprocessing(ObservationWindow(; start = 10, length = FractionOf(0.5)),
                                 pr).clamped
        # The data fills a period window when no `Date` lies between the open end of the
        # window and the data: `Day(T)` over `T` daily rows keeps every row, as `CountOf(T)`.
        for w in (ObservationWindow(; length = Day(T), partial = false),
                  ObservationWindow(; start = ts[1], length = Day(T), partial = false),
                  ObservationWindow(; length = CountOf(T), partial = false))
            res = fit_preprocessing(w, pr)
            @test res.rows == 1:T && !res.clamped
        end
        @test fit_preprocessing(ObservationWindow(; length = Day(T + 1)), pr).clamped
        @test fit_preprocessing(ObservationWindow(; start = ts[1], length = Day(T + 1)), pr).clamped
        @test same_fit(ObservationWindow(; length = Day(T), partial = false), pr)
        # Each fold of a walk forward by dates fills its window of 20 days.
        cvr = cross_val_predict(Pipeline(;
                                         steps = (ObservationWindow(; length = Day(20),
                                                                    partial = false),
                                                  tail(pr)...)), pr,
                                DateWalkForward(Day(20), 5))
        @test all(p -> p.res.retcode isa OptimisationSuccess, cvr.pred)
        # The rows function applies `partial`, so the rows equal those of the fit.
        wf = ObservationWindow(; length = CountOf(100), partial = false)
        @test observation_window_rows(wf, rd) == 1:0
        @test observation_window_rows(ObservationWindow(; length = CountOf(100)), rd) ==
              1:79
        @test fit(Pipeline(; steps = (wf, rtail()...)), rd).results[1].rows ==
              observation_window_rows(wf, rd)
    end

    @testset "timestamps are needed" begin
        for w in (ObservationWindow(; length = Day(5)),
                  ObservationWindow(; start = Date(2020, 1, 5)),
                  ObservationWindow(; stop = Date(2020, 1, 5)))
            @test_throws ArgumentError observation_window_rows(w, rd_nots)
            @test_throws ArgumentError fit(Pipeline(; steps = (w, rtail()...)), rd_nots)
        end
        @test observation_window_rows(ObservationWindow(; start = 2, stop = 4), rd_nots) ==
              2:4
    end

    @testset "fit and predict equal a slice by hand" begin
        windows = (ObservationWindow(; length = CountOf(30)),
                   ObservationWindow(; length = FractionOf(0.5)),
                   ObservationWindow(; length = Day(40)),
                   ObservationWindow(; stop = Date(2020, 2, 20), length = Day(30)),
                   ObservationWindow(; start = Date(2020, 1, 10), stop = Date(2020, 2, 20)),
                   ObservationWindow(; start = 5, stop = 60),
                   ObservationWindow(; start = 5, length = CountOf(40)))
        for w in windows, d in (pr, rd)
            @test same_fit(w, d)
        end
        w = windows[1]
        a = fit(Pipeline(; steps = (w, tail(pr)...)), pr)
        b = fit(Pipeline(; steps = tail(pr)), hand(w, pr))
        pa, pb = predict(a, pr), predict(b, pr)
        @test isequal(pa.rd.X, pb.rd.X) && length(pa.rd.X) == T - 1
        a = fit(Pipeline(; steps = (w, rtail()...)), rd)
        b = fit(Pipeline(; steps = rtail()), hand(w, rd))
        @test isequal(predict(a, rd).rd.X, predict(b, rd).rd.X)
        @test isequal(predict(a, rd, 10:20).rd.X, predict(b, rd, 10:20).rd.X)
        # A period keeps the rows of its timestamps at each level: 10 price rows give 9
        # returns, and 10 return rows are 10 returns.
        w10 = ObservationWindow(; length = Day(10))
        @test size(fit(Pipeline(; steps = (w10, tail(pr)...)), pr).ctx.returns.X, 1) == 9
        @test size(fit(Pipeline(; steps = (w10, rtail()...)), rd).ctx.returns.X, 1) == 10
        # The window keeps the factors and the benchmark of the same rows.
        rdf = ReturnsResult(; nx = nx, X = Matrix(rd.X), nf = ["f"],
                            F = Matrix(rd.X)[:, 1:1], nb = ["b"], B = Matrix(rd.X)[:, 2],
                            ts = rd.ts)
        cut = a.ctx.returns
        @test size(cut.X, 1) == 30
        fr = fit(Pipeline(; steps = (w, rtail()...)), rdf).ctx.returns
        @test isequal(fr.F, hand(w, rdf).F) && isequal(fr.B, hand(w, rdf).B)
    end

    @testset "a window that keeps no row fails the fit" begin
        we = ObservationWindow(; start = Date(2030, 1, 1))
        res = fit(Pipeline(; steps = (we, tail(pr)...)), pr)
        @test res.ctx.opt.retcode isa OptimisationFailure
        @test all(isnan, res.w) && length(res.w) == N
        @test isnothing(res.results[2]) && isnothing(res.results[3])
        @test res.results[1] isa ObservationWindowResult
        # The failed fit predicts `NaN` over every row, at both levels.
        pred = predict(res, pr)
        @test length(pred.rd.X) == T - 1 && all(isnan, pred.rd.X)
        res = fit(Pipeline(; steps = (ObservationWindow(; start = 500), rtail()...)), rd)
        @test all(isnan, predict(res, rd).rd.X)
        # A fallback that is a precomputed result answers. An estimator fallback fails.
        res0 = optimise(EqualWeighted(), rd)
        res = fit(Pipeline(;
                           steps = (we, PricesToReturns(), InverseVolatility(; fb = res0))),
                  pr)
        @test res.ctx.opt.retcode isa OptimisationSuccess && res.w == res0.w
        @test length(res.ctx.opt.fb) == 1
        res = fit(Pipeline(;
                           steps = (we, PricesToReturns(),
                                    InverseVolatility(;
                                                      fb = EqualWeighted(;
                                                                         fb = InverseVolatility())))),
                  pr)
        @test res.ctx.opt.retcode isa OptimisationFailure && length(res.ctx.opt.fb) == 2
        # A nested pipeline answers with its optimisation step, and its fallback answers.
        inner = Pipeline(; steps = (EmpiricalPrior(), InverseVolatility(; fb = res0)))
        res = fit(Pipeline(; steps = (ObservationWindow(; start = 500), inner)), rd)
        @test res.ctx.opt.retcode isa OptimisationSuccess && res.w == res0.w
        inner = Pipeline(; steps = (EmpiricalPrior(), InverseVolatility()))
        res = fit(Pipeline(; steps = (ObservationWindow(; start = 500), inner)), rd)
        @test res.ctx.opt.retcode isa OptimisationFailure && all(isnan, res.w)
        # A precomputed result as the last step answers itself.
        res = fit(Pipeline(; steps = (ObservationWindow(; start = 500), res0)), rd)
        @test res.ctx.opt === res0
        # A callable optimisation step fails.
        ps = PipelineStep(; est = ctx -> optimise(EqualWeighted(), ctx.returns),
                          reads = (:returns,), writes = :opt)
        res = fit(Pipeline(; steps = (ObservationWindow(; start = 500), ps)), rd)
        @test res.ctx.opt.retcode isa OptimisationFailure
        # `partial = false` on short data fails the same way.
        wf = ObservationWindow(; length = CountOf(100), partial = false)
        @test fit(Pipeline(; steps = (wf, rtail()...)), rd).ctx.opt.retcode isa
              OptimisationFailure
        # One price row gives no return, so the window keeps no row. Two price rows give
        # one return, and one return row is an observation.
        w1 = ObservationWindow(; length = CountOf(1))
        @test observation_window_rows(w1, pr) == 1:0
        @test observation_window_rows(w1, rd) == 79:79
        @test observation_window_rows(ObservationWindow(; length = CountOf(2)), pr) == 79:80
        res = fit(Pipeline(; steps = (w1, tail(pr)...)), pr)
        @test res.results[1].rows == 1:0 && res.ctx.opt.retcode isa OptimisationFailure
        # The fourth fold keeps one price row: it fails, and the loop runs on.
        late = Pipeline(;
                        steps = (ObservationWindow(; start = Date(2020, 2, 29)),
                                 tail(pr)...))
        cvr = cross_val_predict(late, pr, IndexWalkForward(30, 10))
        @test [p.res.retcode isa OptimisationFailure for p in cvr.pred] ==
              [true, true, true, true, false]
        # No optimisation step: no failure to return.
        @test_throws po.IsEmptyError fit(Pipeline(;
                                                  steps = (we, PricesToReturns(),
                                                           EmpiricalPrior())), pr)
        @test_throws po.IsEmptyError fit(Pipeline(; steps = (we,)), pr)
    end

    @testset "the position of the step" begin
        w = ObservationWindow(; length = CountOf(40))
        # A split after the window splits the window.
        pipe = Pipeline(;
                        steps = (w, TrainTestSplit(; test_size = CountOf(10)), tail(pr)...))
        res = fit(pipe, pr)
        @test isequal(res.w,
                      fit(Pipeline(; steps = tail(pr)), port_opt_view(pr, 41:70, :)).w)
        @test length(fit_predict(pipe, pr).rd.X) == 9
        @test_throws ArgumentError Pipeline(; steps = (PricesToReturns(), w, rtail()...))
        @test_throws ArgumentError Pipeline(;
                                            steps = (w, PricesToReturns(),
                                                     TrainTestSplit(; test_size = 5),
                                                     rtail()...))
        @test_throws ArgumentError Pipeline(;
                                            steps = (PipelineStep(; est = w,
                                                                  writes = :returns),
                                                     rtail()...))
        # A nested pipeline that starts with a window cuts its own data alone.
        rinner = Pipeline(; steps = (w, rtail()...))
        outer = Pipeline(; steps = (PricesToReturns(), rinner))
        @test isequal(fit(outer, pr).w, fit(rinner, rd).w)
        @test_throws ArgumentError Pipeline(;
                                            steps = (Pipeline(;
                                                              steps = (w,
                                                                       PricesToReturns())),
                                                     rtail()...))
        # A PipelineStep around the nested pipeline takes the rule of the bare one.
        cut = Pipeline(;
                       steps = (ObservationWindow(; length = CountOf(20)),
                                PricesToReturns()))
        @test_throws ArgumentError Pipeline(;
                                            steps = (PipelineStep(; est = cut,
                                                                  writes = :returns,
                                                                  reads = (:prices,)),
                                                     rtail()...))
        ps = PipelineStep(; est = rinner, writes = :opt, reads = (:returns,))
        @test isequal(fit(Pipeline(; steps = (PricesToReturns(), ps)), pr).w,
                      fit(rinner, rd).w)
    end

    @testset "each fold fits on the window of its training rows" begin
        w = ObservationWindow(; length = CountOf(15))
        pipe = Pipeline(; steps = (w, tail(pr)...))
        cv = IndexWalkForward(30, 10)
        cvr = cross_val_predict(pipe, pr, cv)
        folds = split(cv, pr)
        for (i, pred) in enumerate(cvr.pred)
            train = port_opt_view(pr, folds.train_idx[i], :)
            ref = fit(Pipeline(; steps = tail(pr)), hand(w, train))
            @test isequal(pred.res.w, ref.w)
        end
        # A search over the length of the window.
        gs = search_cross_validation(pipe,
                                     GridSearchCrossValidation(["window.length" =>
                                                                    [CountOf(8),
                                                                     CountOf(20)]];
                                                               cv = cv), pr)
        @test size(gs.test_scores, 2) == 2
        @test gs.opt.steps[1].length in (CountOf(8), CountOf(20))
        # A candidate window that keeps no row scores as a failure at each fold, and the
        # search keeps the other candidate.
        gs = search_cross_validation(pipe,
                                     GridSearchCrossValidation(["window.start" =>
                                                                    [Date(2030, 1, 1), 1]];
                                                               cv = cv), pr)
        @test all(isnan, gs.test_scores[:, 1]) && all(isfinite, gs.test_scores[:, 2])
        @test gs.opt.steps[1].start == 1
        # A schedule of the length resolves at each fold.
        lens = [CountOf(5), CountOf(10), CountOf(15), CountOf(20), CountOf(25)]
        wtd = ObservationWindow(; length = TimeDependent(lens; default = CountOf(12)))
        pipe = Pipeline(; steps = (wtd, tail(pr)...))
        cv = IndexWalkForward(30, 10)
        @test length(split(cv, pr).train_idx) == length(lens)
        cvr = cross_val_predict(pipe, pr, cv)
        for (i, pred) in enumerate(cvr.pred)
            train = port_opt_view(pr, folds.train_idx[i], :)
            ref = fit(Pipeline(; steps = tail(pr)),
                      hand(ObservationWindow(; length = lens[i]), train))
            @test isequal(pred.res.w, ref.w)
        end
        @test fit(pipe, pr).results[1].rows == 69:80
        bad = Pipeline(;
                       steps = (ObservationWindow(;
                                                  length = TimeDependent([CountOf(5),
                                                                          CountOf(6)])),
                                tail(pr)...))
        @test_throws DimensionMismatch cross_val_predict(bad, pr, cv)
        # A fit with no fold and no bound outside a fold has no window to keep.
        @test_throws po.TimeDependentDefaultError fit(bad, pr)
        # A window with no row in a fold: the fold fails, and the loop runs on.
        late = Pipeline(;
                        steps = (ObservationWindow(; start = Date(2020, 3, 1)),
                                 tail(pr)...))
        cvr = cross_val_predict(late, pr, cv)
        @test cvr.pred[1].res.retcode isa OptimisationFailure
        @test all(isnan, cvr.pred[1].rd.X)
        @test cvr.pred[end].res.retcode isa OptimisationSuccess
    end

    @testset "the online step refuses the window, and Online(pipe) cuts its buffer" begin
        w = ObservationWindow(; length = CountOf(20))
        pipe = Pipeline(; steps = (w, tail(pr)...))
        ocv = OnlineIndexWalkForward(30, 10)
        err = try
            cross_val_predict(pipe, pr, ocv)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError && occursin("Online(pipe)", err.msg)
        @test_throws ArgumentError po.partial_fit!(pipe, pr)
        # The refit route equals the batch walk-forward, and a cap nests in the window.
        b = cross_val_predict(pipe, pr, IndexWalkForward(30, 10; expand_train = true))
        o = cross_val_predict(po.Online(pipe), pr, ocv)
        @test all(isapprox(x.res.w, y.res.w; atol = 1e-12)
                  for (x, y) in zip(b.pred, o.pred))
        b = cross_val_predict(pipe, pr, IndexWalkForward(25, 10))
        o = cross_val_predict(po.Online(pipe; max_history = 25), pr,
                              OnlineIndexWalkForward(25, 10))
        @test all(isapprox(x.res.w, y.res.w; atol = 1e-12)
                  for (x, y) in zip(b.pred, o.pred))
    end

    @testset "an asset with no return in the window" begin
        X = Matrix(rd.X)
        X[41:end, 1] .= NaN
        rdn = ReturnsResult(; nx = nx, X = X, ts = rd.ts)
        w = ObservationWindow(; start = 50)
        pipe = Pipeline(; steps = (w, EmpiricalPrior(), EqualWeighted()))
        a = fit(pipe, rdn)
        b = fit(Pipeline(; steps = (EmpiricalPrior(), EqualWeighted())), hand(w, rdn))
        @test isequal(a.w, b.w)
    end
end
