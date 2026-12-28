# Stand-in readers of the returns for the testset "Returns Source". They implement the
# contract of the frame walk as a reader and a head do. A method is defined at the top
# level, so that the testset can call it.
module ReturnsSourceStandIn
import PortfolioOptimisers as PO
struct Reader
    x_src::Any
end
struct RegressionReader
    x_src::Any
end
struct Holder
    pe::Any
    r::Any
    re::Any
end
struct OwnSource <: PO.AbstractReturnsSource end
function PO.returns_source(x::Reader)
    return x.x_src
end
function PO.reader_frames(x::Reader, path::AbstractString, ::Bool)
    return PO.source_frames(x.x_src, path, true)
end
function PO.reader_frames(x::RegressionReader, path::AbstractString, refit::Bool)
    return PO.source_frames(x.x_src, path, refit)
end
function PO.group_frames(h::Holder)
    refit = PO.refits_regression(h.pe)
    return PO.merge_frames(PO.reader_frames(h.pe, "pe", refit),
                           PO.reader_frames(h.r, "r", refit),
                           PO.reader_frames(h.re, "re", refit))
end
end

# `Accessors.@set` expands when the test set is lowered, before a `using` inside it runs.
using Accessors: Accessors
@testset "Struct tests" begin
    using Test, PortfolioOptimisers, AverageShiftedHistograms, Dates, Clarabel, CSV,
          TimeSeries
    @testset "VectorScalar" begin
        @test_throws IsEmptyError VectorScalar(; v = Float64[], s = 1)
        @test_throws DomainError VectorScalar(; v = [Inf, Inf, NaN], s = 1)
        @test_throws DomainError VectorScalar(; v = [1.0, -2.0, 3.0], s = Inf)
        vs = VectorScalar(; v = [1.0, -2.0, 3.0], s = 2)
        @test vs.v == [1.0, -2.0, 3.0]
        @test vs.s == 2
    end
    @testset "Constructor validation" begin
        @test_throws IsNonFiniteError ExcessExpectedReturns(; rf = Inf)
        @test_throws IsNonFiniteError MeanReturnRiskRatio(; rf = NaN)
        @test_throws IsNonFiniteError ExpectedReturnRiskRatio(; rf = -Inf)
        @test_throws DomainError NearestQuantilePrediction(; q = 1.5)
        @test_throws DomainError NearestQuantilePrediction(; q = -0.1)
        @test_throws DomainError KatzCentrality(; alpha = 0.0)
        @test_throws DomainError KatzCentrality(; alpha = -0.3)
        @test_throws DomainError GreedyAllocation(; unit = LotUnit(0))
        @test_throws DomainError GreedyAllocation(; unit = LotUnit(-1))
        # FiniteAllocationInput (U4)
        @test isa(FiniteAllocationInput(; w = [0.5, 0.5], prices = [10.0, 20.0]),
                  PortfolioOptimisers.AbstractEstimator)
        @test FiniteAllocationInput(; w = [0.5, 0.5], prices = [10.0, 20.0]).cash == 1e6
        @test_throws PortfolioOptimisers.IsEmptyError FiniteAllocationInput(; w = Float64[],
                                                                            prices = Float64[])
        @test_throws DimensionMismatch FiniteAllocationInput(; w = [0.5],
                                                             prices = [1.0, 2.0])
        @test_throws DomainError FiniteAllocationInput(; w = [1.0], prices = [1.0],
                                                       cash = -5.0)
        @test_throws PortfolioOptimisers.IsNothingError FiniteAllocationInput(; w = [1.0],
                                                                              prices = [1.0],
                                                                              fees = Fees())
    end
    @testset "Norms" begin
        @test isapprox(PortfolioOptimisers.norm_error(L1Norm(), [0.5, 0.5], [0.6, 0.4], 2),
                       PortfolioOptimisers.norm_error(L1Norm(), [0.5, 0.5] - [0.6, 0.4], 2))
        @test isapprox(PortfolioOptimisers.norm_error(L2Norm(), [0.5, 0.5], [0.6, 0.4], 2),
                       PortfolioOptimisers.norm_error(L2Norm(), [0.5, 0.5] - [0.6, 0.4], 2))
        @test isapprox(PortfolioOptimisers.norm_error(LpNorm(), [0.5, 0.5], [0.6, 0.4], 2),
                       PortfolioOptimisers.norm_error(LpNorm(), [0.5, 0.5] - [0.6, 0.4], 2))
        @test isapprox(PortfolioOptimisers.norm_error(LInfNorm(), [0.5, 0.5], [0.6, 0.4],
                                                      2),
                       PortfolioOptimisers.norm_error(LInfNorm(), [0.5, 0.5] - [0.6, 0.4],
                                                      2))
    end
    @testset "ReturnsResult" begin
        X = rand(3, 4)
        F = rand(3, 2)
        B1 = rand(3, 4)
        B2 = rand(3)
        iv = rand(3, 4)
        ivpa = rand(4)
        nx = string.(1:4)
        nf = string.(1:2)
        nb1 = string.(1:4)
        nb2 = ["1"]
        ts = Date(2020, 1, 1) .+ Day.(0:2)
        @test_throws IsNonFiniteError PortfolioOptimisers.assert_all_finite([1 NaN; 3 4])
        @test_throws IsNothingError ReturnsResult(; nx = nothing, X = X)
        @test_throws IsNothingError ReturnsResult(; nx = nx)
        @test_throws IsEmptyError ReturnsResult(; nx = String[], X = X)
        @test_throws IsEmptyError ReturnsResult(; nx = nx, X = Matrix{Float64}(undef, 0, 0))
        @test_throws DimensionMismatch ReturnsResult(; nx = nx, X = rand(3, 5))

        @test_throws IsNothingError ReturnsResult(; nf = nothing, F = F)
        @test_throws IsNothingError ReturnsResult(; nf = nf)
        @test_throws IsEmptyError ReturnsResult(; nf = String[], F = F)
        @test_throws IsEmptyError ReturnsResult(; nf = nf, F = Matrix{Float64}(undef, 0, 0))
        @test_throws DimensionMismatch ReturnsResult(; nf = nf, F = rand(3, 5))

        @test_throws DimensionMismatch ReturnsResult(; nx = nx, X = X, nf = nf,
                                                     F = rand(4, 2))

        @test_throws IsEmptyError ReturnsResult(; ts = Date[])
        @test_throws IsNothingError ReturnsResult(; ts = ts)
        @test_throws DimensionMismatch ReturnsResult(; ts = ts, nx = nx, X = rand(2, 4))
        @test_throws DimensionMismatch ReturnsResult(; ts = ts, nf = nf, F = rand(2, 2))

        @test_throws IsEmptyError ReturnsResult(; ts = ts, nx = nx, X = X, nf = nf, F = F,
                                                iv = Matrix{Float64}(undef, 0, 0))
        @test_throws DimensionMismatch ReturnsResult(; ts = ts, nx = nx, X = X, nf = nf,
                                                     F = F, iv = [Inf Inf])
        @test_throws DimensionMismatch ReturnsResult(; ts = ts, nx = nx, X = X, nf = nf,
                                                     F = F, iv = [0 -1])
        @test_throws DomainError ReturnsResult(; ts = ts, nx = nx, X = X, nf = nf, F = F,
                                               iv = fill(Inf, 3, 4))
        @test_throws DomainError ReturnsResult(; ts = ts, nx = nx, X = X, nf = nf, F = F,
                                               iv = [0 -1 0 0; 0 0 0 0; 0 0 0 0])

        @test_throws DomainError ReturnsResult(; ts = ts, nx = nx, X = X, nf = nf, F = F,
                                               iv = iv, ivpa = 0)
        @test_throws IsEmptyError ReturnsResult(; ts = ts, nx = nx, X = X, nf = nf, F = F,
                                                iv = iv, ivpa = Float64[])
        @test_throws DomainError ReturnsResult(; ts = ts, nx = nx, X = X, nf = nf, F = F,
                                               iv = iv, ivpa = [0])
        @test_throws DomainError ReturnsResult(; ts = ts, nx = nx, X = X, nf = nf, F = F,
                                               iv = iv, ivpa = Inf)
        @test_throws DomainError ReturnsResult(; ts = ts, nx = nx, X = X, nf = nf, F = F,
                                               iv = iv, ivpa = [Inf; Inf])
        @test_throws DimensionMismatch ReturnsResult(; ts = ts, nx = nx, X = X, nf = nf,
                                                     F = F, iv = iv, ivpa = [1])

        rr = ReturnsResult(; ts = ts, nx = nx, X = X, nf = nf, F = F, nb = nb1, B = B1,
                           iv = iv, ivpa = ivpa)
        @test rr.ts === ts
        @test rr.nx === nx
        @test rr.X === X
        @test rr.nf === nf
        @test rr.F === F
        @test rr.nb === nb1
        @test rr.B === B1
        @test rr.iv === iv
        @test rr.ivpa === ivpa

        rr = ReturnsResult(; ts = ts, nx = nx, X = X, nf = nf, F = F, nb = nb2, B = B2,
                           iv = iv, ivpa = 1)
        @test rr.ivpa == 1
        @test rr.nb === nb2
        @test rr.B === B2

        rr = ReturnsResult()
        @test isnothing(rr.ts)
        @test isnothing(rr.nx)
        @test isnothing(rr.X)
        @test isnothing(rr.nf)
        @test isnothing(rr.F)
        @test isnothing(rr.iv)
        @test isnothing(rr.ivpa)
    end
    @testset "ReturnsResult agrees with its docstrings" begin
        PO = PortfolioOptimisers
        X = [0.1 0.2 0.3; 0.4 0.5 0.6; 0.7 0.8 0.9; 1.0 1.1 1.2]
        nx = ["A", "B", "C"]
        F = [1.0 2.0; 3.0 4.0; 5.0 6.0; 7.0 8.0]
        nf = ["F1", "F2"]
        Bm = X ./ 10
        Bv = [0.01, 0.02, 0.03, 0.04]
        ts = Date(2020, 1, 1) .+ Day.(0:3)
        iv = fill(0.2, 4, 3)
        ivpa = [1.0, 2.0, 3.0]

        # Implied volatilities need the asset returns they describe. Before the check the
        # call reached size(nothing) and threw a MethodError.
        @test_throws IsNothingError ReturnsResult(; iv = iv)
        # A benchmark name needs the benchmark returns it names, as nx needs X.
        @test_throws IsNothingError ReturnsResult(; nb = ["BM"])
        @test_throws IsNothingError ReturnsResult(; nx = nx, X = X, nb = ["BM"])
        # A vector benchmark needs no name, and takes at most one.
        @test isnothing(ReturnsResult(; nx = nx, X = X, B = Bv).nb)
        @test_throws DimensionMismatch ReturnsResult(; nx = nx, X = X, nb = ["a", "b"],
                                                     B = Bv)
        @test_throws IsNothingError ReturnsResult(; nx = nx, X = X, B = Bm)
        @test_throws ArgumentError ReturnsResult(; nx = ["A", "A", "C"], X = X)
        # The timestamps need X or F, and agree with the rows of B.
        @test_throws IsNothingError ReturnsResult(; ts = ts, B = Bv)
        @test ReturnsResult(; ts = ts, nf = nf, F = F).ts === ts
        @test_throws DimensionMismatch ReturnsResult(; ts = ts[1:3], nf = nf, F = F[1:3, :],
                                                     B = Bv)
        err = try
            ReturnsResult(; ts = [ts[1], ts[2], ts[2], ts[1]], nx = nx, X = X)
        catch e
            e
        end
        @test isa(err, ArgumentError)
        @test occursin("2 duplicate(s), the first being 2020-01-02", err.msg)
        # ivpa is checked only beside iv, and NaN marks an absent implied volatility.
        @test isnothing(ReturnsResult(; nx = nx, X = X, iv = iv).ivpa)
        @test ReturnsResult(; nx = nx, X = X, ivpa = -1.0).ivpa == -1.0
        @test isnan(ReturnsResult(; nx = nx, X = X, iv = [NaN 0.3 0.4; iv[2:end, :]]).iv[1])

        # The two-argument view indexes assets, and a matrix benchmark follows them.
        rd = ReturnsResult(; nx = nx, X = X, nf = nf, F = F, nb = nx, B = Bm, ts = ts,
                           iv = iv, ivpa = ivpa)
        v = PO.port_opt_view(rd, [3, 1])
        @test v.nx == ["C", "A"]
        @test v.X == X[:, [3, 1]]
        @test v.nb == ["C", "A"]
        @test v.B == Bm[:, [3, 1]]
        @test v.iv == iv[:, [3, 1]]
        @test v.ivpa == [3.0, 1.0]
        @test v.F === F && v.nf === nf && v.ts === ts
        # A vector benchmark and a scalar ivpa pass through an asset view.
        rdv = ReturnsResult(; nx = nx, X = X, nb = ["BM"], B = Bv, iv = iv, ivpa = 2.0)
        v = PO.port_opt_view(rdv, 2:3)
        @test v.B === Bv && v.nb === rdv.nb && v.ivpa == 2.0
        # The four-argument view indexes observations, then assets, then factors.
        v = PO.port_opt_view(rd, 2:3, [3, 1], [2])
        @test v.nx == ["C", "A"]
        @test v.X == X[2:3, [3, 1]]
        @test v.nf == ["F2"]
        @test v.F == F[2:3, [2]]
        @test v.B == Bm[2:3, [3, 1]]
        @test v.ts == ts[2:3]
        @test v.iv == iv[2:3, [3, 1]]
        @test v.ivpa == [3.0, 1.0]
        v = PO.port_opt_view(rdv, 1:2, [1])
        @test v.B == Bv[1:2] && v.nb === rdv.nb
        # A call of the wrong shape and a subtype with no method each throw an ArgumentError.
        @test_throws ArgumentError PO.port_opt_view(rd)
        @test_throws ArgumentError PO.port_opt_view(rd, 1; factors = 1)
        @test_throws ArgumentError PO.port_opt_view(rd, 1, 2, 3, 4)
        @test_throws ArgumentError PO.port_opt_view(PredictionReturnsResult(; nx = nx,
                                                                            X = Bv), 1)

        # benchmark_relative_returns gives the matrix a reader fits on and builds no
        # ReturnsResult (ADR 0204): `rd` keeps its raw `X` and its `B`. One method per
        # value of the source picks the matrix (ADR 0212).
        x1 = benchmark_relative_returns(rdv, ExcessSource())
        @test x1 == X .- Bv
        @test rdv.X === X && rdv.B === Bv
        x2 = benchmark_relative_returns(rd, ExcessSource())
        @test x2 == X - Bm
        @test rd.X === X && rd.B === Bm
        for x_src in (nothing, DataSource())
            @test benchmark_relative_returns(rd, x_src) === rd.X
            @test benchmark_relative_returns(rdv, x_src) === rdv.X
        end
        # A gap of the benchmark gives a gap of the excess return, and only there.
        Bg = copy(Bv)
        Bg[2] = NaN
        xg = benchmark_relative_returns(ReturnsResult(; nx = nx, X = X, nb = ["BM"],
                                                      B = Bg), ExcessSource())
        @test all(isnan, xg[2, :]) && xg[[1; 3:end], :] == (X .- Bv)[[1; 3:end], :]
        # ExcessSource() on returns with no benchmark is a refusal, not a pass-through.
        rn = ReturnsResult(; nx = nx, X = X)
        @test benchmark_relative_returns(rn, DataSource()) === rn.X
        err = try
            benchmark_relative_returns(rn, ExcessSource())
        catch e
            e
        end
        @test isa(err, ArgumentError) && occursin("x_src = ExcessSource()", err.msg)
        # Returns data holds no Prior Result, so PriorSource() reads nothing here.
        err = try
            benchmark_relative_returns(rd, PriorSource())
        catch e
            e
        end
        @test isa(err, ArgumentError) && occursin("x_src = PriorSource()", err.msg)
        # Returns data with no returns holds nothing to subtract from.
        re = ReturnsResult()
        @test isnothing(benchmark_relative_returns(re, ExcessSource()))
        @test_throws MethodError benchmark_relative_returns(rd, true)
        @test_throws MethodError benchmark_relative_returns(rn, :data)
        @test_throws MethodError benchmark_relative_returns(ReturnsResult(; nb = ["BM"],
                                                                          B = Bv),
                                                            ExcessSource())
        # The Shared Series of a fit: a vector benchmark only under ExcessSource().
        Bh = copy(Bv)
        Bh[3] = NaN
        rh = ReturnsResult(; nx = nx, X = X, nb = ["BM"], B = Bh)
        @test PO.shared_benchmark(Bh, ExcessSource()) === Bh
        @test isnothing(PO.shared_benchmark(Bm, ExcessSource()))
        for x_src in (nothing, DataSource(), PriorSource())
            @test isnothing(PO.shared_benchmark(Bh, x_src))
            @test isnothing(PO.shared_series_rows(rh, x_src, false))
            @test isnothing(PO.shared_series_gaps(rh, x_src, false))
            @test PO.shared_series_view(rh, x_src, false) === rh
        end
        @test PO.shared_series_rows(rh, ExcessSource(), false) == [1, 2, 4]
        @test PO.shared_series_gaps(rh, ExcessSource(), false) ==
              [false, false, true, false]
        @test PO.shared_series_view(rh, ExcessSource(), false).X == X[[1, 2, 4], :]
        @test_throws PO.IsEmptyError PO.shared_series_view(ReturnsResult(; nx = nx, X = X,
                                                                         nb = ["BM"],
                                                                         B = fill(NaN, 4)),
                                                           ExcessSource(), false)
        # A gap of a matrix benchmark goes into the estimation mask under ExcessSource().
        Bmg = copy(Bm)
        Bmg[2, 3] = NaN
        amsk = trues(4, 3)
        rmb = ReturnsResult(; nx = nx, X = X, nb = nx, B = Bmg,
                            pnl = AssetPanel(; amsk = amsk, emsk = copy(amsk)))
        @test PO.benchmark_estimation_mask(rmb, DataSource()) === rmb
        @test PO.benchmark_estimation_mask(rmb, nothing) === rmb
        rmx = PO.benchmark_estimation_mask(rmb, ExcessSource())
        @test !rmx.pnl.emsk[2, 3] && count(!, rmx.pnl.emsk) == 1
        @test PO.shared_series_view(rmb, ExcessSource(), false).pnl.emsk == rmx.pnl.emsk

        # asset_panel reads rd first, then a ReturnsResult in the pr slot, else it throws.
        pv = [1.0 2.0 3.0; 4.0 5.0 6.0; 7.0 8.0 9.0; 1.0 2.0 3.0]
        pnl = asset_panel([NumericPanelInput(; name = "a", vals = pv)])
        pnl2 = asset_panel([NumericPanelInput(; name = "b", vals = pv)])
        rp = ReturnsResult(; nx = nx, X = X, pnl = pnl)
        rp2 = ReturnsResult(; nx = nx, X = X, pnl = pnl2)
        @test PO.asset_panel(nothing, rp2, rp, X) === pnl
        @test PO.asset_panel(nothing, rp2, nothing, X) === pnl2
        @test_throws IsNothingError PO.asset_panel(nothing, 1, nothing, X)
        @test_throws IsNothingError PO.asset_panel(nothing, nothing, rd, X)
        @test PO.panel_field(PO.port_opt_view(rp, [3, 1]).pnl, "a").vals == pv[:, [3, 1]]
        @test PO.panel_field(PO.port_opt_view(rp, 2:3, [3, 1]).pnl, "a").vals ==
              pv[2:3, [3, 1]]
    end
    @testset "Returns Source" begin
        # The values, the shared assertion, the refusal of an inner reader and the frame
        # walk (ADR 0211, ADR 0212, ADR 0214, ADR 0215). No reader holds `x_src` yet in
        # this file, so a stand-in reader exercises the contract that the readers use.
        PO = PortfolioOptimisers
        @test DataSource() isa PO.AbstractReturnsSource
        @test ExcessSource() isa PO.AbstractReturnsSource
        @test PriorSource() isa PO.AbstractReturnsSource
        @test PO.source_label(nothing) == "nothing"
        @test PO.source_label(ExcessSource()) == "ExcessSource()"
        # Each family admits its own set, and the refusal names the field, the reader, the
        # value and the admitted values.
        for x_src in PO.DATA_RETURNS_SOURCES
            @test isnothing(PO.assert_returns_source(x_src, PO.DATA_RETURNS_SOURCES, :Pe))
        end
        @test isnothing(PO.assert_returns_source(PriorSource(), PO.ALL_RETURNS_SOURCES,
                                                 :Graph))
        err = try
            PO.assert_returns_source(PriorSource(), PO.DATA_RETURNS_SOURCES, :Pe)
        catch e
            e
        end
        @test isa(err, ArgumentError)
        @test err.msg ==
              "`x_src = PriorSource()` is not a source that `Pe` reads. Its `x_src` admits nothing, DataSource() or ExcessSource()."
        @test_throws MethodError PO.assert_returns_source(:data, PO.ALL_RETURNS_SOURCES,
                                                          :Pe)
        # A value that is not a reader states no source, so it passes as an inner reader.
        @test isnothing(PO.returns_source(1.0))
        @test isnothing(PO.assert_inner_reader(1.0, :pe, :Holder))
        # A stand-in reader. Its walk method is the one a reader of the returns writes.
        sr = ReturnsSourceStandIn
        @test isnothing(PO.assert_inner_reader(sr.Reader(nothing), :pe, :FactorPrior))
        err = try
            PO.assert_inner_reader(sr.Reader(ExcessSource()), :pe, :FactorPrior)
        catch e
            e
        end
        @test isa(err, ArgumentError)
        @test occursin("the `pe` of `FactorPrior`", err.msg)
        @test occursin("It is `ExcessSource()`. State the source on `FactorPrior`", err.msg)
        # The walk: one answer per source, and a vector at the paths of its positions.
        @test PO.join_path("", :pe) == "pe" && PO.join_path("opt", "pe") == "opt.pe"
        @test PO.source_frames(ExcessSource(), "pe", true).excess
        @test PO.source_frames(nothing, "pe", true).raw == ["pe"]
        @test isempty(PO.source_frames(nothing, "re", false).raw)
        for x_src in (DataSource(), PriorSource())
            f = PO.source_frames(x_src, "pe", true)
            @test !f.excess && isempty(f.raw)
        end
        # The queries on the source: one answer per source, and a source of the caller's
        # own takes the answer of the abstract type.
        srcs = (nothing, DataSource(), ExcessSource(), PriorSource(), sr.OwnSource())
        @test map(PO.reads_excess_frame, srcs) == (false, false, true, false, false)
        @test map(PO.reads_prior_returns, srcs) == (false, false, false, true, false)
        @test map(PO.takes_prior_loadings, srcs) == (true, false, false, true, false)
        @test map(PO.folds_raw_returns, srcs) == (true, true, false, false, false)
        f = PO.reader_frames(1.0, "x", true)
        @test !f.excess && isempty(f.raw)
        f = PO.reader_frames([sr.Reader(nothing), 1.0, sr.Reader(ExcessSource())], "r",
                             false)
        @test f.excess && f.raw == ["r[1]"]
        @test PO.merge_frames().raw == String[] && !PO.merge_frames().excess
        @test !PO.refits_regression(nothing)
        # The group of a head: the gap rule and the warning read the same walk.
        @test !PO.group_frames(1.0).excess && isnothing(PO.group_source(1.0))
        quiet = sr.Holder(sr.Reader(DataSource()), [sr.Reader(ExcessSource())],
                          sr.RegressionReader(nothing))
        @test PO.group_source(quiet) === ExcessSource()
        @test isempty(PO.group_frames(quiet).raw)
        @test_logs PO.warn_raw_readers(quiet)
        loud = sr.Holder(sr.Reader(nothing), [sr.Reader(DataSource()), sr.Reader(nothing)],
                         sr.RegressionReader(ExcessSource()))
        @test PO.group_frames(loud).raw == ["pe", "r[2]"]
        @test_logs (:warn,
                    "`Holder` holds a reader that states `x_src = ExcessSource()`, and these readers state no source and read the raw returns data: `pe`, `r[2]`. State `x_src = DataSource()` on each one to keep the raw returns, or `x_src = ExcessSource()` to read the returns in excess of the benchmark.") PO.warn_raw_readers(loud)
        # A head with no reader of the Excess Frame is silent, and reads no benchmark.
        raw = sr.Holder(sr.Reader(nothing), sr.Reader(nothing),
                        sr.RegressionReader(nothing))
        @test isnothing(PO.group_source(raw))
        @test_logs PO.warn_raw_readers(raw)
        # A Pipeline passes the frames of its steps joined to those of its optimiser.
        @test_logs (:warn, r"`Float64` holds a reader") PO.warn_raw_readers(1.0,
                                                                            PO.ReturnsFrames(true,
                                                                                             ["pe"]))
    end
    @testset "Denoise" begin
        @test_throws DomainError ShrunkDenoise(; alpha = -eps())
        @test_throws DomainError ShrunkDenoise(; alpha = 1.0 + eps())
        sd = ShrunkDenoise(; alpha = 0.5)
        @test sd.alpha == 0.5
        # Ticket 2663: the weight also takes a rule, which states no number to check.
        @test_throws DomainError ConditionNumberAlpha(; max_cond = 1)
        cna = ConditionNumberAlpha(; max_cond = 80)
        @test cna.max_cond == 80
        @test ConditionNumberAlpha().max_cond == 50
        # The count of its search (#2752).
        @test cna.n_steps === ConditionNumberAlpha().n_steps === 10
        @test ConditionNumberAlpha(; n_steps = 4).n_steps == 4
        @test ConditionNumberAlpha(80, 10) === cna
        for k in (0, -1)
            @test_throws DomainError ConditionNumberAlpha(; n_steps = k)
        end
        @test_throws TypeError ConditionNumberAlpha(; n_steps = 2.5)
        @test ShrunkDenoise(; alpha = cna).alpha === cna
        @test ShrunkDenoise(cna).alpha === cna

        @test_throws DomainError Denoise(; m = 1)
        @test_throws DomainError Denoise(; n = 1)

        dn = Denoise()
        @test dn.alg == ShrunkDenoise()
        @test dn.args == Tuple{}()
        @test dn.kwargs == NamedTuple{}()
        @test dn.kernel === AverageShiftedHistograms.Kernels.gaussian
        @test dn.m == 10
        @test dn.n == 1000

        dn = Denoise(; alg = FixedDenoise(), args = (1,), kwargs = (foo = 2,),
                     kernel = AverageShiftedHistograms.Kernels.logistic, m = 5, n = 20)
        @test dn.alg == FixedDenoise()
        @test dn.args == (1,)
        @test dn.kwargs == (foo = 2,)
        @test dn.kernel === AverageShiftedHistograms.Kernels.logistic
        @test dn.m == 5
        @test dn.n == 20
    end
    @testset "Detone" begin
        @test_throws DomainError Detone(; n = 0)
        dt = Detone()
        @test dt.n == 1
        dt = Detone(; n = 5)
        @test dt.n == 5
    end
    @testset "Solver" begin
        @test_throws IsEmptyError Solver(; solver = nothing, settings = Dict{String, Any}())
        @test_throws IsEmptyError Solver(; solver = nothing, settings = Pair{String, Any}[])
        # A key of `settings` is a string, a model attribute or an optimizer attribute,
        # the three kinds of key that `JuMP.set_attribute` takes for a model.
        MOI = PortfolioOptimisers.JuMP.MOI
        @test Solver(; solver = nothing, settings = MOI.Silent() => true).settings ==
              (MOI.Silent() => true)
        @test length(Solver(; solver = nothing,
                            settings = ["verbose" => false, MOI.TimeLimitSec() => 1.0,
                                        MOI.Name() => "m"]).settings) == 3
        @test length(Solver(; solver = nothing,
                            settings = Dict{Any, Any}(MOI.RawOptimizerAttribute("verbose") =>
                                                          false, "max_iter" => 10)).settings) ==
              2
        @test_throws ArgumentError Solver(; solver = nothing, settings = :verbose => false)
        @test_throws ArgumentError Solver(; solver = nothing,
                                          settings = [:verbose => false])
        @test_throws ArgumentError Solver(; solver = nothing,
                                          settings = Dict(:verbose => false))

        s = Solver(; solver = nothing)
        @test s.name == ""
        @test isnothing(s.solver)
        @test isnothing(s.settings)
        @test s.check_sol == NamedTuple{}()
        @test s.add_bridges == true

        s = Solver(; name = "MySolver", solver = :X, settings = Dict("param" => 1),
                   check_sol = (foo = 2,), add_bridges = false)
        @test s.name == "MySolver"
        @test s.solver == :X
        @test s.settings == Dict("param" => 1)
        @test s.check_sol == (foo = 2,)
        @test s.add_bridges == false
    end
    @testset "JuMPResult" begin
        trials = Dict(:try => false)
        logger = SimpleLogger()
        with_logger(logger) do
            @test_logs (:warn, PortfolioOptimisers.failed_solve_msg(trials)) JuMPResult(;
                                                                                        trials = Dict(:try =>
                                                                                                          false),
                                                                                        success = false)
        end
        res = JuMPResult(; trials = trials, success = true)
        @test res.trials === trials
        @test res.success == true
    end
    @testset "failed_solve_msg" begin
        pe = PortfolioOptimisers
        trials = Dict("clarabel2" =>
                          Dict(:optimize! => ErrorException("boom\nsecond line")),
                      "clarabel1" => Dict(:assert_is_solved_and_feasible =>
                                              ArgumentError("infeasible"),
                                          :settings => Dict("verbose" => true)))
        msg = pe.failed_solve_msg(trials)
        # Deterministic (solvers sorted by name), one bounded line per failed stage.
        @test occursin("2 solver trial(s)", msg)
        @test first(findfirst("clarabel1", msg)) < first(findfirst("clarabel2", msg))
        @test occursin("clarabel1: assert_is_solved_and_feasible → ArgumentError: infeasible",
                       msg)
        @test occursin("clarabel2: optimize! → boom", msg)
        # Log hygiene: solver settings and post-first-line payloads never reach the log.
        @test !occursin("verbose", msg)
        @test !occursin("second line", msg)
        # Over-long first lines are truncated.
        long = pe.failed_solve_msg(Dict("s" => Dict(:optimize! => ErrorException("x"^500))))
        @test occursin("…", long)
        @test length(long) < 500
    end
    @testset "A failed solve states its termination status in words" begin
        pe = PortfolioOptimisers
        MOI = pe.JuMP.MOI
        # The method of `first_error_line` on a status holds the text (#2088), and it does
        # not cut the text to the line length.
        @test pe.first_error_line(MOI.INFEASIBLE, 200) ==
              "INFEASIBLE: no solution satisfies every constraint. Review the constraints and the input data."
        @test pe.first_error_line(MOI.INFEASIBLE, 5) ==
              pe.first_error_line(MOI.INFEASIBLE, 200)
        @test startswith(pe.first_error_line(MOI.LOCALLY_INFEASIBLE, 200),
                         "LOCALLY_INFEASIBLE: no solution satisfies every constraint.")
        @test startswith(pe.first_error_line(MOI.DUAL_INFEASIBLE, 200),
                         "DUAL_INFEASIBLE: the problem is unbounded if it is feasible")
        @test startswith(pe.first_error_line(MOI.INFEASIBLE_OR_UNBOUNDED, 200),
                         "INFEASIBLE_OR_UNBOUNDED: the problem is infeasible or unbounded")
        for st in (MOI.ALMOST_INFEASIBLE, MOI.ALMOST_DUAL_INFEASIBLE)
            @test occursin("at reduced numerical accuracy", pe.first_error_line(st, 200))
        end
        # Every other status is stated by its name alone.
        @test pe.first_error_line(MOI.ITERATION_LIMIT, 200) == "ITERATION_LIMIT"
        # The first line of the error of `assert_is_solved_and_feasible` holds no status, so the
        # status has a line of its own, and the many lines of a solution summary are left out.
        slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                     settings = Dict("verbose" => false))
        model = pe.JuMP.Model()
        x = pe.JuMP.add_variable(model,
                                 pe.JuMP.ScalarVariable(pe.JuMP.VariableInfo(true, 1.0,
                                                                             true, 0.0,
                                                                             false, NaN,
                                                                             false, NaN,
                                                                             false, false)))
        pe.JuMP.set_objective(model, MOI.MIN_SENSE, x)
        res = @test_logs (:warn, r"clarabel: termination_status → INFEASIBLE: no solution") match_mode = :any pe.optimise_JuMP_model!(model,
                                                                                                                                      slv)
        @test !res.success
        @test res.trials[:clarabel][:termination_status] == MOI.INFEASIBLE
        @test !occursin("solver_name",
                        pe.failed_solve_msg(Dict(:s => Dict(:err =>
                                                                pe.JuMP.solution_summary(model)))))
        # The optimisation path writes the same warning. A floor of 0.5 on each of the three
        # weights cannot meet a budget of one.
        X = [0.01 0.02 -0.01; -0.02 0.01 0.03; 0.03 -0.01 0.02; 0.0 0.02 0.01]
        pr = prior(EmpiricalPrior(), ReturnsResult(; nx = ["A", "B", "C"], X = X))
        opt = JuMPOptimiser(; pe = pr, slv = slv, wb = WeightBounds(; lb = 0.5, ub = 1.0))
        r = @test_logs (:warn, r"clarabel: termination_status → INFEASIBLE: no solution") match_mode = :any optimise(MeanRisk(;
                                                                                                                              opt = opt))
        @test isa(r.retcode, OptimisationFailure)
        @test r.retcode.res[:clarabel][:termination_status] == MOI.INFEASIBLE
    end
    @testset "OWA" begin
        @test_throws DomainError NormalisedConstantRelativeRiskAversion(; g = 0)
        @test_throws DomainError NormalisedConstantRelativeRiskAversion(; g = 1)
        ncrra = NormalisedConstantRelativeRiskAversion()
        @test ncrra.g == 0.5

        ncrra = NormalisedConstantRelativeRiskAversion(; g = 0.25)
        @test ncrra.g == 0.25

        @test_throws IsEmptyError OWAJuMP(; slv = Solver[])
        @test_throws DomainError OWAJuMP(; slv = Solver(; solver = nothing), max_phi = 0)
        @test_throws DomainError OWAJuMP(; slv = Solver(; solver = nothing), max_phi = 1)
        @test_throws DomainError OWAJuMP(; slv = Solver(; solver = nothing), sc = 0)
        @test_throws DomainError OWAJuMP(; slv = Solver(; solver = nothing), sc = Inf)
        @test_throws DomainError OWAJuMP(; slv = Solver(; solver = nothing), so = 0)
        @test_throws DomainError OWAJuMP(; slv = Solver(; solver = nothing), so = Inf)

        owj = OWAJuMP(; slv = Solver(; solver = nothing))
        @test owj.slv == Solver(; solver = nothing)
        @test owj.max_phi == 0.5
        # Each objective gives the scale that is `nothing` (#1907).
        @test isnothing(owj.sc)
        @test isnothing(owj.so)
        @test owj.alg == MaximumEntropy()

        owj = OWAJuMP(; slv = Solver(; solver = nothing, name = "Foo"), max_phi = 0.25,
                      sc = 2.0, so = 3.0, alg = MinimumSumSquares())
        @test owj.slv == Solver(; solver = nothing, name = "Foo")
        @test owj.max_phi == 0.25
        @test owj.sc == 2.0
        @test owj.so == 3.0
        @test owj.alg == MinimumSumSquares()
    end
    @testset "Turnover" begin
        w = rand(3)
        @test_throws IsEmptyError TurnoverEstimator(; w = Float64[], val = "a" => 1)
        @test_throws DomainError TurnoverEstimator(; w = Float64[Inf], val = "a" => 1)

        @test_throws DomainError TurnoverEstimator(; w = [1], val = "a" => -1)
        @test_throws DomainError TurnoverEstimator(; w = [1], val = ["a" => -1])
        @test_throws DomainError TurnoverEstimator(; w = [1], val = Dict("a" => -1))

        # A named cap is finite. `assert_finite` used to be `any`, so a multi-entry `val`
        # carrying an infinity slipped through while the single-entry case below was
        # refused; both are refused now.
        @test_throws DomainError TurnoverEstimator(; w = [1], val = "a" => Inf)
        @test_throws DomainError TurnoverEstimator(; w = [1], val = ["a" => Inf])
        @test_throws DomainError TurnoverEstimator(; w = [1], val = Dict("a" => Inf))
        @test_throws DomainError TurnoverEstimator(; w = [1, 2],
                                                   val = ["a" => 0.1, "b" => Inf])
        @test_throws DomainError TurnoverEstimator(; w = [1, 2],
                                                   val = Dict("a" => 0.1, "b" => Inf))

        # `dval` is the exception: it caps every asset `val` does not name, and `+Inf` is
        # how it leaves them uncapped. `dval = nothing` fills zero, which freezes them.
        @test TurnoverEstimator(; w = [1], val = "a" => 0.1, dval = Inf).dval == Inf
        @test_throws DomainError TurnoverEstimator(; w = [1], val = "a" => 0.1, dval = NaN)

        @test_throws IsEmptyError TurnoverEstimator(; w = [1, 2],
                                                    val = Dict{String, Number}())
        @test_throws IsEmptyError TurnoverEstimator(; w = [1, 2],
                                                    val = Pair{String, Number}[])

        @test_throws DomainError TurnoverEstimator(; w = [1], val =  val = "a" => 1 ,
                                                   dval = -eps())

        tn = TurnoverEstimator(; w = w, val = Dict("A" => 0.1, "B" => 0.2))
        @test tn.w === w
        @test tn.val == Dict("A" => 0.1, "B" => 0.2)
        @test isnothing(tn.dval)

        tn = TurnoverEstimator(; w = w, val = Dict("A" => 0.1, "B" => 0.2), dval = 0.2)
        @test tn.w === w
        @test tn.val == Dict("A" => 0.1, "B" => 0.2)
        @test tn.dval == 0.2

        tn = concrete_typed_array([TurnoverEstimator(; w = w, fixed = true,
                                                     val = Dict("A" => 0.1, "B" => 0.2)),
                                   TurnoverEstimator(; w = w,
                                                     val = Dict("A" => 0.1, "B" => 0.2)),
                                   Turnover(; w = w, fixed = true), Turnover(; w = w)])
        @test PortfolioOptimisers.needs_previous_weights.(tn) == [false, true, false, true]
        @test PortfolioOptimisers.needs_previous_weights(tn) == true
        tns = PortfolioOptimisers.factory(tn, [-1, -2, -3])
        for tn in tns
            if tn.fixed
                @test tn.w == w
            else
                @test tn.w == [-1, -2, -3]
            end
        end
        tns2 = PortfolioOptimisers.port_opt_view(tns, [2, 3])
        for (tn2, tn) in zip(tns2, tns)
            @test tn2.w == view(tn.w, [2, 3])
        end

        @test_throws IsEmptyError Turnover(; w = Float64[], val = 0)

        @test_throws DomainError Turnover(; w = Float64[Inf], val = 0)
        @test_throws DomainError Turnover(; w = [1], val = -1)
        @test_throws DomainError Turnover(; w = [1], val = [-1])

        # The reference weights are held to finiteness; the cap is not. `+Inf` is the
        # uncapped cap, which `turnover_constraints` expands `dval = Inf` into.
        @test Turnover(; w = [1], val = Inf).val == Inf
        @test Turnover(; w = [1], val = [Inf]).val == [Inf]
        @test_throws DomainError Turnover(; w = [1], val = NaN)
        @test_throws DomainError Turnover(; w = [1], val = [NaN])

        @test_throws DimensionMismatch Turnover(; w = [1], val = [1, 2])
    end
    @testset "Fees" begin
        @test_throws DomainError FeesEstimator(; l = "a" => -1)
        @test_throws DomainError FeesEstimator(; l = "a" => Inf)
        @test_throws DomainError FeesEstimator(; l = ["a" => -1])
        @test_throws DomainError FeesEstimator(; l = ["a" => Inf])
        @test_throws DomainError FeesEstimator(; l = Dict("a" => -1))
        @test_throws DomainError FeesEstimator(; l = Dict("a" => Inf))
        @test_throws IsEmptyError FeesEstimator(; l = Dict{String, Number}())
        @test_throws IsEmptyError FeesEstimator(; l = Pair{String, Number}[])

        # A negative short rate is a credit, which `Fees` checks against `l` (#1518).
        @test FeesEstimator(; s = "a" => -1) isa FeesEstimator
        @test_throws DomainError FeesEstimator(; s = "a" => Inf)
        @test FeesEstimator(; s = ["a" => -1]) isa FeesEstimator
        @test_throws DomainError FeesEstimator(; s = ["a" => Inf])
        @test FeesEstimator(; s = Dict("a" => -1)) isa FeesEstimator
        @test_throws DomainError FeesEstimator(; s = Dict("a" => Inf))
        @test_throws IsEmptyError FeesEstimator(; s = Dict{String, Number}())
        @test_throws IsEmptyError FeesEstimator(; s = Pair{String, Number}[])

        @test_throws DomainError FeesEstimator(; fl = "a" => -1)
        @test_throws DomainError FeesEstimator(; fl = "a" => Inf)
        @test_throws DomainError FeesEstimator(; fl = ["a" => -1])
        @test_throws DomainError FeesEstimator(; fl = ["a" => Inf])
        @test_throws DomainError FeesEstimator(; fl = Dict("a" => -1))
        @test_throws DomainError FeesEstimator(; fl = Dict("a" => Inf))
        @test_throws IsEmptyError FeesEstimator(; fl = Dict{String, Number}())
        @test_throws IsEmptyError FeesEstimator(; fl = Pair{String, Number}[])

        @test_throws DomainError FeesEstimator(; fs = "a" => -1)
        @test_throws DomainError FeesEstimator(; fs = "a" => Inf)
        @test_throws DomainError FeesEstimator(; fs = ["a" => -1])
        @test_throws DomainError FeesEstimator(; fs = ["a" => Inf])
        @test_throws DomainError FeesEstimator(; fs = Dict("a" => -1))
        @test_throws DomainError FeesEstimator(; fs = Dict("a" => Inf))
        @test_throws IsEmptyError FeesEstimator(; fs = Dict{String, Number}())
        @test_throws IsEmptyError FeesEstimator(; fs = Pair{String, Number}[])

        f = FeesEstimator(; l = "a" => 1, s = ["a" => 1], fl = Dict("a" => 1), fs = 1)
        @test !PortfolioOptimisers.needs_previous_weights(f)
        @test PortfolioOptimisers.needs_previous_weights(Fees(; tn = Turnover(; w = [1])))
    end
    rd = prices_to_returns(price_ingestion(PriceIngestion(),
                                           TimeArray(CSV.File(joinpath(@__DIR__,
                                                                       "./assets/SP500.csv.gz"));
                                                     timestamp = :Date)[(end - 252):end];
                                           F = TimeArray(CSV.File(joinpath(@__DIR__,
                                                                           "./assets/Factors.csv.gz"));
                                                         timestamp = :Date)[(end - 252):end]))
    slv = Solver(; name = :clarabel1, solver = Clarabel.Optimizer,
                 check_sol = (; allow_local = true, allow_almost = true),
                 settings = Dict("verbose" => false))
    hopt1 = HierarchicalOptimiser(; slv = slv)
    hopt2 = HierarchicalOptimiser(; slv = slv, fees = Fees(; tn = Turnover(; w = [1])))
    jopt1 = JuMPOptimiser(; slv = slv)
    jopt2 = JuMPOptimiser(; slv = slv,
                          tr = TrackingError(; tr = WeightsTracking(; w = [1])))
    w0 = [1, 2, 3]
    @testset "Optimiser chain" begin
        chain_opt = InverseVolatility(;
                                      fb = EqualWeighted(;
                                                         fb = RandomWeighted(;
                                                                             fb = HierarchicalRiskParity(;
                                                                                                         r = TurnoverRiskMeasure(;
                                                                                                                                 w = [1],
                                                                                                                                 fixed = true),
                                                                                                         fb = HierarchicalEqualRiskContribution(;
                                                                                                                                                ri = TurnoverRiskMeasure(;
                                                                                                                                                                         w = [1],
                                                                                                                                                                         fixed = true),
                                                                                                                                                ro = TurnoverRiskMeasure(;
                                                                                                                                                                         w = [1],
                                                                                                                                                                         fixed = true),
                                                                                                                                                fb = SchurComplementHierarchicalRiskParity(;
                                                                                                                                                                                           fb = MeanRisk(;
                                                                                                                                                                                                         r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                 w = [1],
                                                                                                                                                                                                                                 fixed = true),
                                                                                                                                                                                                         opt = jopt1,
                                                                                                                                                                                                         fb = FactorRiskContribution(;
                                                                                                                                                                                                                                     r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                             w = [1],
                                                                                                                                                                                                                                                             fixed = true),
                                                                                                                                                                                                                                     opt = jopt1,
                                                                                                                                                                                                                                     fb = NearOptimalCentering(;
                                                                                                                                                                                                                                                               r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                       w = [1],
                                                                                                                                                                                                                                                                                       fixed = true),
                                                                                                                                                                                                                                                               opt = jopt1,
                                                                                                                                                                                                                                                               fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                  opt = jopt1,
                                                                                                                                                                                                                                                                                  fb = RelaxedRiskBudgeting(;
                                                                                                                                                                                                                                                                                                            opt = jopt1,
                                                                                                                                                                                                                                                                                                            fb = NestedClustered(;
                                                                                                                                                                                                                                                                                                                                 opti = Stacking(;
                                                                                                                                                                                                                                                                                                                                                 opti = [MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                                                                                                  opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                  fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                     r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                             w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                             fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                     opt = jopt1))],
                                                                                                                                                                                                                                                                                                                                                 opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                 r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                         w = [1],
                                                                                                                                                                                                                                                                                                                                                                                         fixed = true),
                                                                                                                                                                                                                                                                                                                                                                 opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                 fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                    r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                            w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                            fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                    opt = jopt1))),
                                                                                                                                                                                                                                                                                                                                 opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                 r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                         w = [1],
                                                                                                                                                                                                                                                                                                                                                                         fixed = true),
                                                                                                                                                                                                                                                                                                                                                 opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                 fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                    r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                            w = [1],
                                                                                                                                                                                                                                                                                                                                                                                            fixed = true),
                                                                                                                                                                                                                                                                                                                                                                    opt = jopt1)),
                                                                                                                                                                                                                                                                                                                                 fb = Stacking(;
                                                                                                                                                                                                                                                                                                                                               opti = [MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                        w = [1],
                                                                                                                                                                                                                                                                                                                                                                                        fixed = true),
                                                                                                                                                                                                                                                                                                                                                                opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                   r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                           w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                           fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                   opt = jopt1))],
                                                                                                                                                                                                                                                                                                                                               opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                               r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                       w = [1],
                                                                                                                                                                                                                                                                                                                                                                                       fixed = true),
                                                                                                                                                                                                                                                                                                                                                               opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                               fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                  opt = jopt1)),
                                                                                                                                                                                                                                                                                                                                               fb = SubsetResampling(;
                                                                                                                                                                                                                                                                                                                                                                     subset_size = 0.8,
                                                                                                                                                                                                                                                                                                                                                                     opt = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                                    r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                            w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                            fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                    opt = jopt1),
                                                                                                                                                                                                                                                                                                                                                                     fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                        r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                                w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                                fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                        opt = jopt1)))))))))))))))
        @test !PortfolioOptimisers.needs_previous_weights(chain_opt)
        @test !PortfolioOptimisers.needs_previous_weights(factory(chain_opt, w0))

        chain_opt = InverseVolatility(;
                                      fb = EqualWeighted(;
                                                         fb = RandomWeighted(;
                                                                             fb = HierarchicalRiskParity(;
                                                                                                         r = TurnoverRiskMeasure(;
                                                                                                                                 w = [1],
                                                                                                                                 fixed = true),
                                                                                                         fb = HierarchicalEqualRiskContribution(;
                                                                                                                                                ri = TurnoverRiskMeasure(;
                                                                                                                                                                         w = [1],
                                                                                                                                                                         fixed = true),
                                                                                                                                                ro = TurnoverRiskMeasure(;
                                                                                                                                                                         w = [1],
                                                                                                                                                                         fixed = true),
                                                                                                                                                fb = SchurComplementHierarchicalRiskParity(;
                                                                                                                                                                                           fb = MeanRisk(;
                                                                                                                                                                                                         r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                 w = [1],
                                                                                                                                                                                                                                 fixed = true),
                                                                                                                                                                                                         opt = jopt1,
                                                                                                                                                                                                         fb = FactorRiskContribution(;
                                                                                                                                                                                                                                     r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                             w = [1],
                                                                                                                                                                                                                                                             fixed = true),
                                                                                                                                                                                                                                     opt = jopt1,
                                                                                                                                                                                                                                     fb = NearOptimalCentering(;
                                                                                                                                                                                                                                                               r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                       w = [1],
                                                                                                                                                                                                                                                                                       fixed = true),
                                                                                                                                                                                                                                                               opt = jopt1,
                                                                                                                                                                                                                                                               fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                  opt = jopt1,
                                                                                                                                                                                                                                                                                  fb = RelaxedRiskBudgeting(;
                                                                                                                                                                                                                                                                                                            opt = jopt1,
                                                                                                                                                                                                                                                                                                            fb = NestedClustered(;
                                                                                                                                                                                                                                                                                                                                 opti = Stacking(;
                                                                                                                                                                                                                                                                                                                                                 opti = [MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                                                                                                  opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                  fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                     r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                             w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                             fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                     opt = jopt1))],
                                                                                                                                                                                                                                                                                                                                                 opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                 r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                         w = [1],
                                                                                                                                                                                                                                                                                                                                                                                         fixed = true),
                                                                                                                                                                                                                                                                                                                                                                 opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                 fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                    r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                            w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                            fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                    opt = jopt1))),
                                                                                                                                                                                                                                                                                                                                 opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                 r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                         w = [1],
                                                                                                                                                                                                                                                                                                                                                                         fixed = true),
                                                                                                                                                                                                                                                                                                                                                 opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                 fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                    r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                            w = [1],
                                                                                                                                                                                                                                                                                                                                                                                            fixed = true),
                                                                                                                                                                                                                                                                                                                                                                    opt = jopt1)),
                                                                                                                                                                                                                                                                                                                                 fb = Stacking(;
                                                                                                                                                                                                                                                                                                                                               opti = [MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                        w = [1],
                                                                                                                                                                                                                                                                                                                                                                                        fixed = true),
                                                                                                                                                                                                                                                                                                                                                                opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                   r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                           w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                           fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                   opt = jopt1))],
                                                                                                                                                                                                                                                                                                                                               opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                               r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                       w = [1],
                                                                                                                                                                                                                                                                                                                                                                                       fixed = true),
                                                                                                                                                                                                                                                                                                                                                               opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                               fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                  opt = jopt1)),
                                                                                                                                                                                                                                                                                                                                               fb = SubsetResampling(;
                                                                                                                                                                                                                                                                                                                                                                     subset_size = 0.8,
                                                                                                                                                                                                                                                                                                                                                                     opt = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                                    r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                            w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                            fixed = false),
                                                                                                                                                                                                                                                                                                                                                                                    opt = jopt1),
                                                                                                                                                                                                                                                                                                                                                                     fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                        r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                                w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                                fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                        opt = jopt1)))))))))))))))

        @test PortfolioOptimisers.needs_previous_weights(chain_opt)
        chain_opt = factory(chain_opt, w0)
        @test chain_opt.fb.fb.fb.fb.fb.fb.fb.fb.fb.fb.fb.fb.fb.opt.r.w === w0

        chain_opt = InverseVolatility(;
                                      fb = EqualWeighted(;
                                                         fb = RandomWeighted(;
                                                                             fb = HierarchicalRiskParity(;
                                                                                                         r = TurnoverRiskMeasure(;
                                                                                                                                 w = [1],
                                                                                                                                 fixed = true),
                                                                                                         fb = HierarchicalEqualRiskContribution(;
                                                                                                                                                ri = TurnoverRiskMeasure(;
                                                                                                                                                                         w = [1],
                                                                                                                                                                         fixed = true),
                                                                                                                                                ro = TurnoverRiskMeasure(;
                                                                                                                                                                         w = [1],
                                                                                                                                                                         fixed = true),
                                                                                                                                                fb = SchurComplementHierarchicalRiskParity(;
                                                                                                                                                                                           fb = MeanRisk(;
                                                                                                                                                                                                         r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                 w = [1],
                                                                                                                                                                                                                                 fixed = true),
                                                                                                                                                                                                         opt = jopt1,
                                                                                                                                                                                                         fb = FactorRiskContribution(;
                                                                                                                                                                                                                                     r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                             w = [1],
                                                                                                                                                                                                                                                             fixed = true),
                                                                                                                                                                                                                                     opt = jopt1,
                                                                                                                                                                                                                                     fb = NearOptimalCentering(;
                                                                                                                                                                                                                                                               r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                       w = [1],
                                                                                                                                                                                                                                                                                       fixed = true),
                                                                                                                                                                                                                                                               opt = jopt1,
                                                                                                                                                                                                                                                               fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                  opt = jopt1,
                                                                                                                                                                                                                                                                                  fb = RelaxedRiskBudgeting(;
                                                                                                                                                                                                                                                                                                            opt = jopt1,
                                                                                                                                                                                                                                                                                                            fb = NestedClustered(;
                                                                                                                                                                                                                                                                                                                                 opti = Stacking(;
                                                                                                                                                                                                                                                                                                                                                 opti = [MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                                                                                                  opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                  fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                     r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                             w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                             fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                     opt = jopt1))],
                                                                                                                                                                                                                                                                                                                                                 opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                 r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                         w = [1],
                                                                                                                                                                                                                                                                                                                                                                                         fixed = true),
                                                                                                                                                                                                                                                                                                                                                                 opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                 fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                    r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                            w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                            fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                    opt = jopt1))),
                                                                                                                                                                                                                                                                                                                                 opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                 r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                         w = [1],
                                                                                                                                                                                                                                                                                                                                                                         fixed = true),
                                                                                                                                                                                                                                                                                                                                                 opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                 fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                    r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                            w = [1],
                                                                                                                                                                                                                                                                                                                                                                                            fixed = true),
                                                                                                                                                                                                                                                                                                                                                                    opt = jopt1)),
                                                                                                                                                                                                                                                                                                                                 fb = Stacking(;
                                                                                                                                                                                                                                                                                                                                               opti = [MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                        w = [1],
                                                                                                                                                                                                                                                                                                                                                                                        fixed = true),
                                                                                                                                                                                                                                                                                                                                                                opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                   r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                           w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                           fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                   opt = jopt1))],
                                                                                                                                                                                                                                                                                                                                               opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                               r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                       w = [1],
                                                                                                                                                                                                                                                                                                                                                                                       fixed = true),
                                                                                                                                                                                                                                                                                                                                                               opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                               fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                  opt = jopt1)),
                                                                                                                                                                                                                                                                                                                                               fb = SubsetResampling(;
                                                                                                                                                                                                                                                                                                                                                                     subset_size = 0.8,
                                                                                                                                                                                                                                                                                                                                                                     opt = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                                    r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                            w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                            fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                    opt = jopt1),
                                                                                                                                                                                                                                                                                                                                                                     fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                        r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                                w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                                fixed = false),
                                                                                                                                                                                                                                                                                                                                                                                        opt = jopt1)))))))))))))))

        @test PortfolioOptimisers.needs_previous_weights(chain_opt)
        chain_opt = factory(chain_opt, w0)
        @test chain_opt.fb.fb.fb.fb.fb.fb.fb.fb.fb.fb.fb.fb.fb.fb.r.w === w0

        chain_opt = InverseVolatility(;
                                      fb = EqualWeighted(;
                                                         fb = RandomWeighted(;
                                                                             fb = HierarchicalRiskParity(;
                                                                                                         r = TurnoverRiskMeasure(;
                                                                                                                                 w = [1],
                                                                                                                                 fixed = true),
                                                                                                         fb = HierarchicalEqualRiskContribution(;
                                                                                                                                                ri = TurnoverRiskMeasure(;
                                                                                                                                                                         w = [1],
                                                                                                                                                                         fixed = true),
                                                                                                                                                ro = TurnoverRiskMeasure(;
                                                                                                                                                                         w = [1],
                                                                                                                                                                         fixed = true),
                                                                                                                                                fb = SchurComplementHierarchicalRiskParity(;
                                                                                                                                                                                           fb = MeanRisk(;
                                                                                                                                                                                                         r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                 w = [1],
                                                                                                                                                                                                                                 fixed = true),
                                                                                                                                                                                                         opt = jopt1,
                                                                                                                                                                                                         fb = FactorRiskContribution(;
                                                                                                                                                                                                                                     r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                             w = [1],
                                                                                                                                                                                                                                                             fixed = true),
                                                                                                                                                                                                                                     opt = jopt1,
                                                                                                                                                                                                                                     fb = NearOptimalCentering(;
                                                                                                                                                                                                                                                               r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                       w = [1],
                                                                                                                                                                                                                                                                                       fixed = true),
                                                                                                                                                                                                                                                               opt = jopt1,
                                                                                                                                                                                                                                                               fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                  opt = jopt1,
                                                                                                                                                                                                                                                                                  fb = RelaxedRiskBudgeting(;
                                                                                                                                                                                                                                                                                                            opt = jopt1,
                                                                                                                                                                                                                                                                                                            fb = NestedClustered(;
                                                                                                                                                                                                                                                                                                                                 opti = Stacking(;
                                                                                                                                                                                                                                                                                                                                                 opti = [MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                                                                                                  opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                  fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                     r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                             w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                             fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                     opt = jopt1))],
                                                                                                                                                                                                                                                                                                                                                 opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                 r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                         w = [1],
                                                                                                                                                                                                                                                                                                                                                                                         fixed = true),
                                                                                                                                                                                                                                                                                                                                                                 opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                 fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                    r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                            w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                            fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                    opt = jopt1))),
                                                                                                                                                                                                                                                                                                                                 opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                 r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                         w = [1],
                                                                                                                                                                                                                                                                                                                                                                         fixed = true),
                                                                                                                                                                                                                                                                                                                                                 opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                 fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                    r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                            w = [1],
                                                                                                                                                                                                                                                                                                                                                                                            fixed = true),
                                                                                                                                                                                                                                                                                                                                                                    opt = jopt1)),
                                                                                                                                                                                                                                                                                                                                 fb = Stacking(;
                                                                                                                                                                                                                                                                                                                                               opti = [MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                        w = [1],
                                                                                                                                                                                                                                                                                                                                                                                        fixed = true),
                                                                                                                                                                                                                                                                                                                                                                opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                   r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                           w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                           fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                   opt = jopt1))],
                                                                                                                                                                                                                                                                                                                                               opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                               r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                       w = [1],
                                                                                                                                                                                                                                                                                                                                                                                       fixed = true),
                                                                                                                                                                                                                                                                                                                                                               opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                               fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                          fixed = false),
                                                                                                                                                                                                                                                                                                                                                                                  opt = jopt1)),
                                                                                                                                                                                                                                                                                                                                               fb = SubsetResampling(;
                                                                                                                                                                                                                                                                                                                                                                     subset_size = 0.8,
                                                                                                                                                                                                                                                                                                                                                                     opt = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                                    r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                            w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                            fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                    opt = jopt1)))))))))))))))

        @test PortfolioOptimisers.needs_previous_weights(chain_opt)
        chain_opt = factory(chain_opt, w0)
        @test chain_opt.fb.fb.fb.fb.fb.fb.fb.fb.fb.fb.fb.fb.opto.fb.r.w === w0

        chain_opt = InverseVolatility(;
                                      fb = EqualWeighted(;
                                                         fb = RandomWeighted(;
                                                                             fb = HierarchicalRiskParity(;
                                                                                                         r = TurnoverRiskMeasure(;
                                                                                                                                 w = [1],
                                                                                                                                 fixed = true),
                                                                                                         fb = HierarchicalEqualRiskContribution(;
                                                                                                                                                ri = TurnoverRiskMeasure(;
                                                                                                                                                                         w = [1],
                                                                                                                                                                         fixed = true),
                                                                                                                                                ro = TurnoverRiskMeasure(;
                                                                                                                                                                         w = [1],
                                                                                                                                                                         fixed = true),
                                                                                                                                                fb = SchurComplementHierarchicalRiskParity(;
                                                                                                                                                                                           fb = MeanRisk(;
                                                                                                                                                                                                         r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                 w = [1],
                                                                                                                                                                                                                                 fixed = true),
                                                                                                                                                                                                         opt = jopt1,
                                                                                                                                                                                                         fb = FactorRiskContribution(;
                                                                                                                                                                                                                                     r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                             w = [1],
                                                                                                                                                                                                                                                             fixed = true),
                                                                                                                                                                                                                                     opt = jopt1,
                                                                                                                                                                                                                                     fb = NearOptimalCentering(;
                                                                                                                                                                                                                                                               r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                       w = [1],
                                                                                                                                                                                                                                                                                       fixed = true),
                                                                                                                                                                                                                                                               opt = jopt1,
                                                                                                                                                                                                                                                               fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                  opt = jopt1,
                                                                                                                                                                                                                                                                                  fb = RelaxedRiskBudgeting(;
                                                                                                                                                                                                                                                                                                            opt = jopt1,
                                                                                                                                                                                                                                                                                                            fb = NestedClustered(;
                                                                                                                                                                                                                                                                                                                                 opti = Stacking(;
                                                                                                                                                                                                                                                                                                                                                 opti = [MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                                                                                                  opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                  fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                     r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                             w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                             fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                     opt = jopt1))],
                                                                                                                                                                                                                                                                                                                                                 opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                 r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                         w = [1],
                                                                                                                                                                                                                                                                                                                                                                                         fixed = true),
                                                                                                                                                                                                                                                                                                                                                                 opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                 fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                    r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                            w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                            fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                    opt = jopt1))),
                                                                                                                                                                                                                                                                                                                                 opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                 r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                         w = [1],
                                                                                                                                                                                                                                                                                                                                                                         fixed = true),
                                                                                                                                                                                                                                                                                                                                                 opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                 fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                    r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                            w = [1],
                                                                                                                                                                                                                                                                                                                                                                                            fixed = true),
                                                                                                                                                                                                                                                                                                                                                                    opt = jopt1)),
                                                                                                                                                                                                                                                                                                                                 fb = Stacking(;
                                                                                                                                                                                                                                                                                                                                               opti = [MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                        w = [1],
                                                                                                                                                                                                                                                                                                                                                                                        fixed = true),
                                                                                                                                                                                                                                                                                                                                                                opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                   r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                           w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                           fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                   opt = jopt1))],
                                                                                                                                                                                                                                                                                                                                               opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                               r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                       w = [1],
                                                                                                                                                                                                                                                                                                                                                                                       fixed = false),
                                                                                                                                                                                                                                                                                                                                                               opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                               fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                  opt = jopt1)))))))))))))))
        @test PortfolioOptimisers.needs_previous_weights(chain_opt)
        chain_opt = factory(chain_opt, w0)
        @test chain_opt.fb.fb.fb.fb.fb.fb.fb.fb.fb.fb.fb.fb.opto.r.w === w0

        chain_opt = InverseVolatility(;
                                      fb = EqualWeighted(;
                                                         fb = RandomWeighted(;
                                                                             fb = HierarchicalRiskParity(;
                                                                                                         r = TurnoverRiskMeasure(;
                                                                                                                                 w = [1],
                                                                                                                                 fixed = true),
                                                                                                         fb = HierarchicalEqualRiskContribution(;
                                                                                                                                                ri = TurnoverRiskMeasure(;
                                                                                                                                                                         w = [1],
                                                                                                                                                                         fixed = true),
                                                                                                                                                ro = TurnoverRiskMeasure(;
                                                                                                                                                                         w = [1],
                                                                                                                                                                         fixed = true),
                                                                                                                                                fb = SchurComplementHierarchicalRiskParity(;
                                                                                                                                                                                           fb = MeanRisk(;
                                                                                                                                                                                                         r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                 w = [1],
                                                                                                                                                                                                                                 fixed = true),
                                                                                                                                                                                                         opt = jopt1,
                                                                                                                                                                                                         fb = FactorRiskContribution(;
                                                                                                                                                                                                                                     r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                             w = [1],
                                                                                                                                                                                                                                                             fixed = true),
                                                                                                                                                                                                                                     opt = jopt1,
                                                                                                                                                                                                                                     fb = NearOptimalCentering(;
                                                                                                                                                                                                                                                               r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                       w = [1],
                                                                                                                                                                                                                                                                                       fixed = true),
                                                                                                                                                                                                                                                               opt = jopt1,
                                                                                                                                                                                                                                                               fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                  opt = jopt1,
                                                                                                                                                                                                                                                                                  fb = RelaxedRiskBudgeting(;
                                                                                                                                                                                                                                                                                                            opt = jopt1,
                                                                                                                                                                                                                                                                                                            fb = NestedClustered(;
                                                                                                                                                                                                                                                                                                                                 opti = Stacking(;
                                                                                                                                                                                                                                                                                                                                                 opti = [MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                                                                                                  opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                  fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                     r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                             w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                             fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                     opt = jopt1))],
                                                                                                                                                                                                                                                                                                                                                 opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                 r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                         w = [1],
                                                                                                                                                                                                                                                                                                                                                                                         fixed = true),
                                                                                                                                                                                                                                                                                                                                                                 opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                 fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                    r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                            w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                            fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                    opt = jopt1))),
                                                                                                                                                                                                                                                                                                                                 opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                 r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                         w = [1],
                                                                                                                                                                                                                                                                                                                                                                         fixed = true),
                                                                                                                                                                                                                                                                                                                                                 opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                 fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                    r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                            w = [1],
                                                                                                                                                                                                                                                                                                                                                                                            fixed = true),
                                                                                                                                                                                                                                                                                                                                                                    opt = jopt1)),
                                                                                                                                                                                                                                                                                                                                 fb = Stacking(;
                                                                                                                                                                                                                                                                                                                                               opti = [MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                        w = [1],
                                                                                                                                                                                                                                                                                                                                                                                        fixed = false),
                                                                                                                                                                                                                                                                                                                                                                opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                   r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                           w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                           fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                   opt = jopt1))],
                                                                                                                                                                                                                                                                                                                                               opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                               r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                       w = [1],
                                                                                                                                                                                                                                                                                                                                                                                       fixed = true),
                                                                                                                                                                                                                                                                                                                                                               opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                               fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                  opt = jopt1)))))))))))))))
        @test PortfolioOptimisers.needs_previous_weights(chain_opt)
        chain_opt = factory(chain_opt, w0)
        @test chain_opt.fb.fb.fb.fb.fb.fb.fb.fb.fb.fb.fb.fb.opti[1].r.w === w0

        chain_opt = InverseVolatility(;
                                      fb = EqualWeighted(;
                                                         fb = RandomWeighted(;
                                                                             fb = HierarchicalRiskParity(;
                                                                                                         r = TurnoverRiskMeasure(;
                                                                                                                                 w = [1],
                                                                                                                                 fixed = true),
                                                                                                         fb = HierarchicalEqualRiskContribution(;
                                                                                                                                                ri = TurnoverRiskMeasure(;
                                                                                                                                                                         w = [1],
                                                                                                                                                                         fixed = true),
                                                                                                                                                ro = TurnoverRiskMeasure(;
                                                                                                                                                                         w = [1],
                                                                                                                                                                         fixed = true),
                                                                                                                                                fb = SchurComplementHierarchicalRiskParity(;
                                                                                                                                                                                           fb = MeanRisk(;
                                                                                                                                                                                                         r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                 w = [1],
                                                                                                                                                                                                                                 fixed = true),
                                                                                                                                                                                                         opt = jopt1,
                                                                                                                                                                                                         fb = FactorRiskContribution(;
                                                                                                                                                                                                                                     r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                             w = [1],
                                                                                                                                                                                                                                                             fixed = true),
                                                                                                                                                                                                                                     opt = jopt1,
                                                                                                                                                                                                                                     fb = NearOptimalCentering(;
                                                                                                                                                                                                                                                               r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                       w = [1],
                                                                                                                                                                                                                                                                                       fixed = true),
                                                                                                                                                                                                                                                               opt = jopt1,
                                                                                                                                                                                                                                                               fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                  opt = jopt1,
                                                                                                                                                                                                                                                                                  fb = RelaxedRiskBudgeting(;
                                                                                                                                                                                                                                                                                                            opt = jopt1,
                                                                                                                                                                                                                                                                                                            fb = NestedClustered(;
                                                                                                                                                                                                                                                                                                                                 opti = Stacking(;
                                                                                                                                                                                                                                                                                                                                                 opti = [MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                                                                                                  opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                  fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                     r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                             w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                             fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                     opt = jopt1))],
                                                                                                                                                                                                                                                                                                                                                 opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                 r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                         w = [1],
                                                                                                                                                                                                                                                                                                                                                                                         fixed = true),
                                                                                                                                                                                                                                                                                                                                                                 opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                 fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                    r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                            w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                            fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                    opt = jopt1))),
                                                                                                                                                                                                                                                                                                                                 opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                 r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                         w = [1],
                                                                                                                                                                                                                                                                                                                                                                         fixed = true),
                                                                                                                                                                                                                                                                                                                                                 opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                 fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                    r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                            w = [1],
                                                                                                                                                                                                                                                                                                                                                                                            fixed = false),
                                                                                                                                                                                                                                                                                                                                                                    opt = jopt1)),
                                                                                                                                                                                                                                                                                                                                 fb = Stacking(;
                                                                                                                                                                                                                                                                                                                                               opti = [MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                        w = [1],
                                                                                                                                                                                                                                                                                                                                                                                        fixed = true),
                                                                                                                                                                                                                                                                                                                                                                opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                   r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                           w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                           fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                   opt = jopt1))],
                                                                                                                                                                                                                                                                                                                                               opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                               r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                       w = [1],
                                                                                                                                                                                                                                                                                                                                                                                       fixed = true),
                                                                                                                                                                                                                                                                                                                                                               opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                               fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                  opt = jopt1)))))))))))))))
        @test PortfolioOptimisers.needs_previous_weights(chain_opt)
        chain_opt = factory(chain_opt, w0)
        @test chain_opt.fb.fb.fb.fb.fb.fb.fb.fb.fb.fb.fb.opto.fb.r.w === w0

        chain_opt = InverseVolatility(;
                                      fb = EqualWeighted(;
                                                         fb = RandomWeighted(;
                                                                             fb = HierarchicalRiskParity(;
                                                                                                         r = TurnoverRiskMeasure(;
                                                                                                                                 w = [1],
                                                                                                                                 fixed = true),
                                                                                                         fb = HierarchicalEqualRiskContribution(;
                                                                                                                                                ri = TurnoverRiskMeasure(;
                                                                                                                                                                         w = [1],
                                                                                                                                                                         fixed = true),
                                                                                                                                                ro = TurnoverRiskMeasure(;
                                                                                                                                                                         w = [1],
                                                                                                                                                                         fixed = true),
                                                                                                                                                fb = SchurComplementHierarchicalRiskParity(;
                                                                                                                                                                                           fb = MeanRisk(;
                                                                                                                                                                                                         r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                 w = [1],
                                                                                                                                                                                                                                 fixed = true),
                                                                                                                                                                                                         opt = jopt1,
                                                                                                                                                                                                         fb = FactorRiskContribution(;
                                                                                                                                                                                                                                     r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                             w = [1],
                                                                                                                                                                                                                                                             fixed = true),
                                                                                                                                                                                                                                     opt = jopt1,
                                                                                                                                                                                                                                     fb = NearOptimalCentering(;
                                                                                                                                                                                                                                                               r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                       w = [1],
                                                                                                                                                                                                                                                                                       fixed = true),
                                                                                                                                                                                                                                                               opt = jopt1,
                                                                                                                                                                                                                                                               fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                  opt = jopt1,
                                                                                                                                                                                                                                                                                  fb = RelaxedRiskBudgeting(;
                                                                                                                                                                                                                                                                                                            opt = jopt1,
                                                                                                                                                                                                                                                                                                            fb = NestedClustered(;
                                                                                                                                                                                                                                                                                                                                 opti = Stacking(;
                                                                                                                                                                                                                                                                                                                                                 opti = [MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                                                                                                  opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                  fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                     r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                             w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                             fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                     opt = jopt1))],
                                                                                                                                                                                                                                                                                                                                                 opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                 r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                         w = [1],
                                                                                                                                                                                                                                                                                                                                                                                         fixed = true),
                                                                                                                                                                                                                                                                                                                                                                 opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                 fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                    r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                            w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                            fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                    opt = jopt1))),
                                                                                                                                                                                                                                                                                                                                 opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                 r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                         w = [1],
                                                                                                                                                                                                                                                                                                                                                                         fixed = false),
                                                                                                                                                                                                                                                                                                                                                 opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                 fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                    r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                            w = [1],
                                                                                                                                                                                                                                                                                                                                                                                            fixed = true),
                                                                                                                                                                                                                                                                                                                                                                    opt = jopt1)),
                                                                                                                                                                                                                                                                                                                                 fb = Stacking(;
                                                                                                                                                                                                                                                                                                                                               opti = [MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                        w = [1],
                                                                                                                                                                                                                                                                                                                                                                                        fixed = true),
                                                                                                                                                                                                                                                                                                                                                                opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                   r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                           w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                           fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                   opt = jopt1))],
                                                                                                                                                                                                                                                                                                                                               opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                               r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                       w = [1],
                                                                                                                                                                                                                                                                                                                                                                                       fixed = true),
                                                                                                                                                                                                                                                                                                                                                               opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                               fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                  opt = jopt1)))))))))))))))
        @test PortfolioOptimisers.needs_previous_weights(chain_opt)
        chain_opt = factory(chain_opt, w0)
        @test chain_opt.fb.fb.fb.fb.fb.fb.fb.fb.fb.fb.fb.opto.r.w === w0

        chain_opt = InverseVolatility(;
                                      fb = EqualWeighted(;
                                                         fb = RandomWeighted(;
                                                                             fb = HierarchicalRiskParity(;
                                                                                                         r = TurnoverRiskMeasure(;
                                                                                                                                 w = [1],
                                                                                                                                 fixed = true),
                                                                                                         fb = HierarchicalEqualRiskContribution(;
                                                                                                                                                ri = TurnoverRiskMeasure(;
                                                                                                                                                                         w = [1],
                                                                                                                                                                         fixed = true),
                                                                                                                                                ro = TurnoverRiskMeasure(;
                                                                                                                                                                         w = [1],
                                                                                                                                                                         fixed = true),
                                                                                                                                                fb = SchurComplementHierarchicalRiskParity(;
                                                                                                                                                                                           fb = MeanRisk(;
                                                                                                                                                                                                         r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                 w = [1],
                                                                                                                                                                                                                                 fixed = true),
                                                                                                                                                                                                         opt = jopt1,
                                                                                                                                                                                                         fb = FactorRiskContribution(;
                                                                                                                                                                                                                                     r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                             w = [1],
                                                                                                                                                                                                                                                             fixed = true),
                                                                                                                                                                                                                                     opt = jopt1,
                                                                                                                                                                                                                                     fb = NearOptimalCentering(;
                                                                                                                                                                                                                                                               r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                       w = [1],
                                                                                                                                                                                                                                                                                       fixed = true),
                                                                                                                                                                                                                                                               opt = jopt1,
                                                                                                                                                                                                                                                               fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                  opt = jopt1,
                                                                                                                                                                                                                                                                                  fb = RelaxedRiskBudgeting(;
                                                                                                                                                                                                                                                                                                            opt = jopt1,
                                                                                                                                                                                                                                                                                                            fb = NestedClustered(;
                                                                                                                                                                                                                                                                                                                                 opti = Stacking(;
                                                                                                                                                                                                                                                                                                                                                 opti = [MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                                                                                                  opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                  fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                     r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                             w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                             fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                     opt = jopt1))],
                                                                                                                                                                                                                                                                                                                                                 opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                 r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                         w = [1],
                                                                                                                                                                                                                                                                                                                                                                                         fixed = true),
                                                                                                                                                                                                                                                                                                                                                                 opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                 fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                    r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                            w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                            fixed = false),
                                                                                                                                                                                                                                                                                                                                                                                    opt = jopt1))),
                                                                                                                                                                                                                                                                                                                                 opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                 r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                         w = [1],
                                                                                                                                                                                                                                                                                                                                                                         fixed = true),
                                                                                                                                                                                                                                                                                                                                                 opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                 fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                    r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                            w = [1],
                                                                                                                                                                                                                                                                                                                                                                                            fixed = true),
                                                                                                                                                                                                                                                                                                                                                                    opt = jopt1)),
                                                                                                                                                                                                                                                                                                                                 fb = Stacking(;
                                                                                                                                                                                                                                                                                                                                               opti = [MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                        w = [1],
                                                                                                                                                                                                                                                                                                                                                                                        fixed = true),
                                                                                                                                                                                                                                                                                                                                                                opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                   r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                           w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                           fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                   opt = jopt1))],
                                                                                                                                                                                                                                                                                                                                               opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                               r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                       w = [1],
                                                                                                                                                                                                                                                                                                                                                                                       fixed = true),
                                                                                                                                                                                                                                                                                                                                                               opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                               fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                  opt = jopt1)))))))))))))))
        @test PortfolioOptimisers.needs_previous_weights(chain_opt)
        chain_opt = factory(chain_opt, w0)
        @test chain_opt.fb.fb.fb.fb.fb.fb.fb.fb.fb.fb.fb.opti.opto.fb.r.w === w0

        chain_opt = InverseVolatility(;
                                      fb = EqualWeighted(;
                                                         fb = RandomWeighted(;
                                                                             fb = HierarchicalRiskParity(;
                                                                                                         r = TurnoverRiskMeasure(;
                                                                                                                                 w = [1],
                                                                                                                                 fixed = true),
                                                                                                         fb = HierarchicalEqualRiskContribution(;
                                                                                                                                                ri = TurnoverRiskMeasure(;
                                                                                                                                                                         w = [1],
                                                                                                                                                                         fixed = true),
                                                                                                                                                ro = TurnoverRiskMeasure(;
                                                                                                                                                                         w = [1],
                                                                                                                                                                         fixed = true),
                                                                                                                                                fb = SchurComplementHierarchicalRiskParity(;
                                                                                                                                                                                           fb = MeanRisk(;
                                                                                                                                                                                                         r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                 w = [1],
                                                                                                                                                                                                                                 fixed = true),
                                                                                                                                                                                                         opt = jopt1,
                                                                                                                                                                                                         fb = FactorRiskContribution(;
                                                                                                                                                                                                                                     r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                             w = [1],
                                                                                                                                                                                                                                                             fixed = true),
                                                                                                                                                                                                                                     opt = jopt1,
                                                                                                                                                                                                                                     fb = NearOptimalCentering(;
                                                                                                                                                                                                                                                               r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                       w = [1],
                                                                                                                                                                                                                                                                                       fixed = true),
                                                                                                                                                                                                                                                               opt = jopt1,
                                                                                                                                                                                                                                                               fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                  opt = jopt1,
                                                                                                                                                                                                                                                                                  fb = RelaxedRiskBudgeting(;
                                                                                                                                                                                                                                                                                                            opt = jopt1,
                                                                                                                                                                                                                                                                                                            fb = NestedClustered(;
                                                                                                                                                                                                                                                                                                                                 opti = Stacking(;
                                                                                                                                                                                                                                                                                                                                                 opti = [MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                                                                                                  opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                  fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                     r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                             w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                             fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                     opt = jopt1))],
                                                                                                                                                                                                                                                                                                                                                 opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                 r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                         w = [1],
                                                                                                                                                                                                                                                                                                                                                                                         fixed = false),
                                                                                                                                                                                                                                                                                                                                                                 opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                 fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                    r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                            w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                            fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                    opt = jopt1))),
                                                                                                                                                                                                                                                                                                                                 opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                 r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                         w = [1],
                                                                                                                                                                                                                                                                                                                                                                         fixed = true),
                                                                                                                                                                                                                                                                                                                                                 opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                 fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                    r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                            w = [1],
                                                                                                                                                                                                                                                                                                                                                                                            fixed = true),
                                                                                                                                                                                                                                                                                                                                                                    opt = jopt1)),
                                                                                                                                                                                                                                                                                                                                 fb = Stacking(;
                                                                                                                                                                                                                                                                                                                                               opti = [MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                        w = [1],
                                                                                                                                                                                                                                                                                                                                                                                        fixed = true),
                                                                                                                                                                                                                                                                                                                                                                opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                   r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                           w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                           fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                   opt = jopt1))],
                                                                                                                                                                                                                                                                                                                                               opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                               r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                       w = [1],
                                                                                                                                                                                                                                                                                                                                                                                       fixed = true),
                                                                                                                                                                                                                                                                                                                                                               opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                               fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                  opt = jopt1)))))))))))))))
        @test PortfolioOptimisers.needs_previous_weights(chain_opt)
        chain_opt = factory(chain_opt, w0)
        @test chain_opt.fb.fb.fb.fb.fb.fb.fb.fb.fb.fb.fb.opti.opto.r.w === w0

        chain_opt = InverseVolatility(;
                                      fb = EqualWeighted(;
                                                         fb = RandomWeighted(;
                                                                             fb = HierarchicalRiskParity(;
                                                                                                         r = TurnoverRiskMeasure(;
                                                                                                                                 w = [1],
                                                                                                                                 fixed = true),
                                                                                                         fb = HierarchicalEqualRiskContribution(;
                                                                                                                                                ri = TurnoverRiskMeasure(;
                                                                                                                                                                         w = [1],
                                                                                                                                                                         fixed = true),
                                                                                                                                                ro = TurnoverRiskMeasure(;
                                                                                                                                                                         w = [1],
                                                                                                                                                                         fixed = true),
                                                                                                                                                fb = SchurComplementHierarchicalRiskParity(;
                                                                                                                                                                                           fb = MeanRisk(;
                                                                                                                                                                                                         r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                 w = [1],
                                                                                                                                                                                                                                 fixed = true),
                                                                                                                                                                                                         opt = jopt1,
                                                                                                                                                                                                         fb = FactorRiskContribution(;
                                                                                                                                                                                                                                     r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                             w = [1],
                                                                                                                                                                                                                                                             fixed = true),
                                                                                                                                                                                                                                     opt = jopt1,
                                                                                                                                                                                                                                     fb = NearOptimalCentering(;
                                                                                                                                                                                                                                                               r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                       w = [1],
                                                                                                                                                                                                                                                                                       fixed = true),
                                                                                                                                                                                                                                                               opt = jopt1,
                                                                                                                                                                                                                                                               fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                  opt = jopt1,
                                                                                                                                                                                                                                                                                  fb = RelaxedRiskBudgeting(;
                                                                                                                                                                                                                                                                                                            opt = jopt1,
                                                                                                                                                                                                                                                                                                            fb = NestedClustered(;
                                                                                                                                                                                                                                                                                                                                 opti = Stacking(;
                                                                                                                                                                                                                                                                                                                                                 opti = [MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                                                                                                  opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                  fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                     r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                             w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                             fixed = false),
                                                                                                                                                                                                                                                                                                                                                                                     opt = jopt1))],
                                                                                                                                                                                                                                                                                                                                                 opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                 r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                         w = [1],
                                                                                                                                                                                                                                                                                                                                                                                         fixed = true),
                                                                                                                                                                                                                                                                                                                                                                 opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                 fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                    r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                            w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                            fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                    opt = jopt1))),
                                                                                                                                                                                                                                                                                                                                 opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                 r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                         w = [1],
                                                                                                                                                                                                                                                                                                                                                                         fixed = true),
                                                                                                                                                                                                                                                                                                                                                 opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                 fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                    r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                            w = [1],
                                                                                                                                                                                                                                                                                                                                                                                            fixed = true),
                                                                                                                                                                                                                                                                                                                                                                    opt = jopt1)),
                                                                                                                                                                                                                                                                                                                                 fb = Stacking(;
                                                                                                                                                                                                                                                                                                                                               opti = [MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                        w = [1],
                                                                                                                                                                                                                                                                                                                                                                                        fixed = true),
                                                                                                                                                                                                                                                                                                                                                                opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                   r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                           w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                           fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                   opt = jopt1))],
                                                                                                                                                                                                                                                                                                                                               opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                               r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                       w = [1],
                                                                                                                                                                                                                                                                                                                                                                                       fixed = true),
                                                                                                                                                                                                                                                                                                                                                               opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                               fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                  opt = jopt1)))))))))))))))
        @test PortfolioOptimisers.needs_previous_weights(chain_opt)
        chain_opt = factory(chain_opt, w0)
        @test chain_opt.fb.fb.fb.fb.fb.fb.fb.fb.fb.fb.fb.opti.opti[1].fb.r.w === w0

        chain_opt = InverseVolatility(;
                                      fb = EqualWeighted(;
                                                         fb = RandomWeighted(;
                                                                             fb = HierarchicalRiskParity(;
                                                                                                         r = TurnoverRiskMeasure(;
                                                                                                                                 w = [1],
                                                                                                                                 fixed = true),
                                                                                                         fb = HierarchicalEqualRiskContribution(;
                                                                                                                                                ri = TurnoverRiskMeasure(;
                                                                                                                                                                         w = [1],
                                                                                                                                                                         fixed = true),
                                                                                                                                                ro = TurnoverRiskMeasure(;
                                                                                                                                                                         w = [1],
                                                                                                                                                                         fixed = true),
                                                                                                                                                fb = SchurComplementHierarchicalRiskParity(;
                                                                                                                                                                                           fb = MeanRisk(;
                                                                                                                                                                                                         r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                 w = [1],
                                                                                                                                                                                                                                 fixed = true),
                                                                                                                                                                                                         opt = jopt1,
                                                                                                                                                                                                         fb = FactorRiskContribution(;
                                                                                                                                                                                                                                     r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                             w = [1],
                                                                                                                                                                                                                                                             fixed = true),
                                                                                                                                                                                                                                     opt = jopt1,
                                                                                                                                                                                                                                     fb = NearOptimalCentering(;
                                                                                                                                                                                                                                                               r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                       w = [1],
                                                                                                                                                                                                                                                                                       fixed = true),
                                                                                                                                                                                                                                                               opt = jopt1,
                                                                                                                                                                                                                                                               fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                  opt = jopt1,
                                                                                                                                                                                                                                                                                  fb = RelaxedRiskBudgeting(;
                                                                                                                                                                                                                                                                                                            opt = jopt1,
                                                                                                                                                                                                                                                                                                            fb = NestedClustered(;
                                                                                                                                                                                                                                                                                                                                 opti = Stacking(;
                                                                                                                                                                                                                                                                                                                                                 opti = [MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                                                                                                          fixed = false),
                                                                                                                                                                                                                                                                                                                                                                  opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                  fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                     r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                             w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                             fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                     opt = jopt1))],
                                                                                                                                                                                                                                                                                                                                                 opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                 r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                         w = [1],
                                                                                                                                                                                                                                                                                                                                                                                         fixed = true),
                                                                                                                                                                                                                                                                                                                                                                 opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                 fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                    r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                            w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                            fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                    opt = jopt1))),
                                                                                                                                                                                                                                                                                                                                 opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                 r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                         w = [1],
                                                                                                                                                                                                                                                                                                                                                                         fixed = true),
                                                                                                                                                                                                                                                                                                                                                 opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                 fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                    r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                            w = [1],
                                                                                                                                                                                                                                                                                                                                                                                            fixed = true),
                                                                                                                                                                                                                                                                                                                                                                    opt = jopt1)),
                                                                                                                                                                                                                                                                                                                                 fb = Stacking(;
                                                                                                                                                                                                                                                                                                                                               opti = [MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                        w = [1],
                                                                                                                                                                                                                                                                                                                                                                                        fixed = true),
                                                                                                                                                                                                                                                                                                                                                                opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                   r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                           w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                           fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                   opt = jopt1))],
                                                                                                                                                                                                                                                                                                                                               opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                               r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                       w = [1],
                                                                                                                                                                                                                                                                                                                                                                                       fixed = true),
                                                                                                                                                                                                                                                                                                                                                               opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                               fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                  opt = jopt1)))))))))))))))
        @test PortfolioOptimisers.needs_previous_weights(chain_opt)
        chain_opt = factory(chain_opt, w0)
        @test chain_opt.fb.fb.fb.fb.fb.fb.fb.fb.fb.fb.fb.opti.opti[1].r.w === w0

        chain_opt = InverseVolatility(;
                                      fb = EqualWeighted(;
                                                         fb = RandomWeighted(;
                                                                             fb = HierarchicalRiskParity(;
                                                                                                         r = TurnoverRiskMeasure(;
                                                                                                                                 w = [1],
                                                                                                                                 fixed = true),
                                                                                                         fb = HierarchicalEqualRiskContribution(;
                                                                                                                                                ri = TurnoverRiskMeasure(;
                                                                                                                                                                         w = [1],
                                                                                                                                                                         fixed = true),
                                                                                                                                                ro = TurnoverRiskMeasure(;
                                                                                                                                                                         w = [1],
                                                                                                                                                                         fixed = true),
                                                                                                                                                fb = SchurComplementHierarchicalRiskParity(;
                                                                                                                                                                                           fb = MeanRisk(;
                                                                                                                                                                                                         r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                 w = [1],
                                                                                                                                                                                                                                 fixed = true),
                                                                                                                                                                                                         opt = jopt1,
                                                                                                                                                                                                         fb = FactorRiskContribution(;
                                                                                                                                                                                                                                     r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                             w = [1],
                                                                                                                                                                                                                                                             fixed = true),
                                                                                                                                                                                                                                     opt = jopt1,
                                                                                                                                                                                                                                     fb = NearOptimalCentering(;
                                                                                                                                                                                                                                                               r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                       w = [1],
                                                                                                                                                                                                                                                                                       fixed = true),
                                                                                                                                                                                                                                                               opt = jopt1,
                                                                                                                                                                                                                                                               fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                          fixed = false),
                                                                                                                                                                                                                                                                                  opt = jopt1,
                                                                                                                                                                                                                                                                                  fb = RelaxedRiskBudgeting(;
                                                                                                                                                                                                                                                                                                            opt = jopt1,
                                                                                                                                                                                                                                                                                                            fb = NestedClustered(;
                                                                                                                                                                                                                                                                                                                                 opti = Stacking(;
                                                                                                                                                                                                                                                                                                                                                 opti = [MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                                                                                                  opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                  fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                     r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                             w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                             fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                     opt = jopt1))],
                                                                                                                                                                                                                                                                                                                                                 opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                 r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                         w = [1],
                                                                                                                                                                                                                                                                                                                                                                                         fixed = true),
                                                                                                                                                                                                                                                                                                                                                                 opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                 fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                    r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                            w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                            fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                    opt = jopt1))),
                                                                                                                                                                                                                                                                                                                                 opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                 r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                         w = [1],
                                                                                                                                                                                                                                                                                                                                                                         fixed = true),
                                                                                                                                                                                                                                                                                                                                                 opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                 fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                    r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                            w = [1],
                                                                                                                                                                                                                                                                                                                                                                                            fixed = true),
                                                                                                                                                                                                                                                                                                                                                                    opt = jopt1)),
                                                                                                                                                                                                                                                                                                                                 fb = Stacking(;
                                                                                                                                                                                                                                                                                                                                               opti = [MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                        w = [1],
                                                                                                                                                                                                                                                                                                                                                                                        fixed = true),
                                                                                                                                                                                                                                                                                                                                                                opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                   r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                           w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                           fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                   opt = jopt1))],
                                                                                                                                                                                                                                                                                                                                               opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                               r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                       w = [1],
                                                                                                                                                                                                                                                                                                                                                                                       fixed = true),
                                                                                                                                                                                                                                                                                                                                                               opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                               fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                  opt = jopt1)))))))))))))))
        @test PortfolioOptimisers.needs_previous_weights(chain_opt)
        chain_opt = factory(chain_opt, w0)
        @test chain_opt.fb.fb.fb.fb.fb.fb.fb.fb.fb.r.w === w0

        chain_opt = InverseVolatility(;
                                      fb = EqualWeighted(;
                                                         fb = RandomWeighted(;
                                                                             fb = HierarchicalRiskParity(;
                                                                                                         r = TurnoverRiskMeasure(;
                                                                                                                                 w = [1],
                                                                                                                                 fixed = true),
                                                                                                         fb = HierarchicalEqualRiskContribution(;
                                                                                                                                                ri = TurnoverRiskMeasure(;
                                                                                                                                                                         w = [1],
                                                                                                                                                                         fixed = true),
                                                                                                                                                ro = TurnoverRiskMeasure(;
                                                                                                                                                                         w = [1],
                                                                                                                                                                         fixed = true),
                                                                                                                                                fb = SchurComplementHierarchicalRiskParity(;
                                                                                                                                                                                           fb = MeanRisk(;
                                                                                                                                                                                                         r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                 w = [1],
                                                                                                                                                                                                                                 fixed = true),
                                                                                                                                                                                                         opt = jopt1,
                                                                                                                                                                                                         fb = FactorRiskContribution(;
                                                                                                                                                                                                                                     r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                             w = [1],
                                                                                                                                                                                                                                                             fixed = true),
                                                                                                                                                                                                                                     opt = jopt1,
                                                                                                                                                                                                                                     fb = NearOptimalCentering(;
                                                                                                                                                                                                                                                               r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                       w = [1],
                                                                                                                                                                                                                                                                                       fixed = false),
                                                                                                                                                                                                                                                               opt = jopt1,
                                                                                                                                                                                                                                                               fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                  opt = jopt1,
                                                                                                                                                                                                                                                                                  fb = RelaxedRiskBudgeting(;
                                                                                                                                                                                                                                                                                                            opt = jopt1,
                                                                                                                                                                                                                                                                                                            fb = NestedClustered(;
                                                                                                                                                                                                                                                                                                                                 opti = Stacking(;
                                                                                                                                                                                                                                                                                                                                                 opti = [MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                                                                                                  opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                  fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                     r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                             w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                             fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                     opt = jopt1))],
                                                                                                                                                                                                                                                                                                                                                 opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                 r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                         w = [1],
                                                                                                                                                                                                                                                                                                                                                                                         fixed = true),
                                                                                                                                                                                                                                                                                                                                                                 opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                 fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                    r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                            w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                            fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                    opt = jopt1))),
                                                                                                                                                                                                                                                                                                                                 opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                 r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                         w = [1],
                                                                                                                                                                                                                                                                                                                                                                         fixed = true),
                                                                                                                                                                                                                                                                                                                                                 opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                 fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                    r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                            w = [1],
                                                                                                                                                                                                                                                                                                                                                                                            fixed = true),
                                                                                                                                                                                                                                                                                                                                                                    opt = jopt1)),
                                                                                                                                                                                                                                                                                                                                 fb = Stacking(;
                                                                                                                                                                                                                                                                                                                                               opti = [MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                        w = [1],
                                                                                                                                                                                                                                                                                                                                                                                        fixed = true),
                                                                                                                                                                                                                                                                                                                                                                opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                   r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                           w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                           fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                   opt = jopt1))],
                                                                                                                                                                                                                                                                                                                                               opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                               r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                       w = [1],
                                                                                                                                                                                                                                                                                                                                                                                       fixed = true),
                                                                                                                                                                                                                                                                                                                                                               opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                               fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                  opt = jopt1)))))))))))))))
        @test PortfolioOptimisers.needs_previous_weights(chain_opt)
        chain_opt = factory(chain_opt, w0)
        @test chain_opt.fb.fb.fb.fb.fb.fb.fb.fb.r.w === w0

        chain_opt = InverseVolatility(;
                                      fb = EqualWeighted(;
                                                         fb = RandomWeighted(;
                                                                             fb = HierarchicalRiskParity(;
                                                                                                         r = TurnoverRiskMeasure(;
                                                                                                                                 w = [1],
                                                                                                                                 fixed = true),
                                                                                                         fb = HierarchicalEqualRiskContribution(;
                                                                                                                                                ri = TurnoverRiskMeasure(;
                                                                                                                                                                         w = [1],
                                                                                                                                                                         fixed = true),
                                                                                                                                                ro = TurnoverRiskMeasure(;
                                                                                                                                                                         w = [1],
                                                                                                                                                                         fixed = true),
                                                                                                                                                fb = SchurComplementHierarchicalRiskParity(;
                                                                                                                                                                                           fb = MeanRisk(;
                                                                                                                                                                                                         r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                 w = [1],
                                                                                                                                                                                                                                 fixed = true),
                                                                                                                                                                                                         opt = jopt1,
                                                                                                                                                                                                         fb = FactorRiskContribution(;
                                                                                                                                                                                                                                     r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                             w = [1],
                                                                                                                                                                                                                                                             fixed = false),
                                                                                                                                                                                                                                     opt = jopt1,
                                                                                                                                                                                                                                     fb = NearOptimalCentering(;
                                                                                                                                                                                                                                                               r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                       w = [1],
                                                                                                                                                                                                                                                                                       fixed = true),
                                                                                                                                                                                                                                                               opt = jopt1,
                                                                                                                                                                                                                                                               fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                  opt = jopt1,
                                                                                                                                                                                                                                                                                  fb = RelaxedRiskBudgeting(;
                                                                                                                                                                                                                                                                                                            opt = jopt1,
                                                                                                                                                                                                                                                                                                            fb = NestedClustered(;
                                                                                                                                                                                                                                                                                                                                 opti = Stacking(;
                                                                                                                                                                                                                                                                                                                                                 opti = [MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                                                                                                  opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                  fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                     r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                             w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                             fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                     opt = jopt1))],
                                                                                                                                                                                                                                                                                                                                                 opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                 r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                         w = [1],
                                                                                                                                                                                                                                                                                                                                                                                         fixed = true),
                                                                                                                                                                                                                                                                                                                                                                 opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                 fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                    r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                            w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                            fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                    opt = jopt1))),
                                                                                                                                                                                                                                                                                                                                 opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                 r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                         w = [1],
                                                                                                                                                                                                                                                                                                                                                                         fixed = true),
                                                                                                                                                                                                                                                                                                                                                 opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                 fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                    r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                            w = [1],
                                                                                                                                                                                                                                                                                                                                                                                            fixed = true),
                                                                                                                                                                                                                                                                                                                                                                    opt = jopt1)),
                                                                                                                                                                                                                                                                                                                                 fb = Stacking(;
                                                                                                                                                                                                                                                                                                                                               opti = [MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                        w = [1],
                                                                                                                                                                                                                                                                                                                                                                                        fixed = true),
                                                                                                                                                                                                                                                                                                                                                                opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                   r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                           w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                           fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                   opt = jopt1))],
                                                                                                                                                                                                                                                                                                                                               opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                               r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                       w = [1],
                                                                                                                                                                                                                                                                                                                                                                                       fixed = true),
                                                                                                                                                                                                                                                                                                                                                               opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                               fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                  opt = jopt1)))))))))))))))
        @test PortfolioOptimisers.needs_previous_weights(chain_opt)
        chain_opt = factory(chain_opt, w0)
        @test chain_opt.fb.fb.fb.fb.fb.fb.fb.r.w === w0

        chain_opt = InverseVolatility(;
                                      fb = EqualWeighted(;
                                                         fb = RandomWeighted(;
                                                                             fb = HierarchicalRiskParity(;
                                                                                                         r = TurnoverRiskMeasure(;
                                                                                                                                 w = [1],
                                                                                                                                 fixed = true),
                                                                                                         fb = HierarchicalEqualRiskContribution(;
                                                                                                                                                ri = TurnoverRiskMeasure(;
                                                                                                                                                                         w = [1],
                                                                                                                                                                         fixed = true),
                                                                                                                                                ro = TurnoverRiskMeasure(;
                                                                                                                                                                         w = [1],
                                                                                                                                                                         fixed = true),
                                                                                                                                                fb = SchurComplementHierarchicalRiskParity(;
                                                                                                                                                                                           fb = MeanRisk(;
                                                                                                                                                                                                         r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                 w = [1],
                                                                                                                                                                                                                                 fixed = false),
                                                                                                                                                                                                         opt = jopt1,
                                                                                                                                                                                                         fb = FactorRiskContribution(;
                                                                                                                                                                                                                                     r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                             w = [1],
                                                                                                                                                                                                                                                             fixed = true),
                                                                                                                                                                                                                                     opt = jopt1,
                                                                                                                                                                                                                                     fb = NearOptimalCentering(;
                                                                                                                                                                                                                                                               r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                       w = [1],
                                                                                                                                                                                                                                                                                       fixed = true),
                                                                                                                                                                                                                                                               opt = jopt1,
                                                                                                                                                                                                                                                               fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                  opt = jopt1,
                                                                                                                                                                                                                                                                                  fb = RelaxedRiskBudgeting(;
                                                                                                                                                                                                                                                                                                            opt = jopt1,
                                                                                                                                                                                                                                                                                                            fb = NestedClustered(;
                                                                                                                                                                                                                                                                                                                                 opti = Stacking(;
                                                                                                                                                                                                                                                                                                                                                 opti = [MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                                                                                                  opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                  fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                     r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                             w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                             fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                     opt = jopt1))],
                                                                                                                                                                                                                                                                                                                                                 opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                 r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                         w = [1],
                                                                                                                                                                                                                                                                                                                                                                                         fixed = true),
                                                                                                                                                                                                                                                                                                                                                                 opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                 fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                    r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                            w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                            fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                    opt = jopt1))),
                                                                                                                                                                                                                                                                                                                                 opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                 r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                         w = [1],
                                                                                                                                                                                                                                                                                                                                                                         fixed = true),
                                                                                                                                                                                                                                                                                                                                                 opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                 fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                    r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                            w = [1],
                                                                                                                                                                                                                                                                                                                                                                                            fixed = true),
                                                                                                                                                                                                                                                                                                                                                                    opt = jopt1)),
                                                                                                                                                                                                                                                                                                                                 fb = Stacking(;
                                                                                                                                                                                                                                                                                                                                               opti = [MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                        w = [1],
                                                                                                                                                                                                                                                                                                                                                                                        fixed = true),
                                                                                                                                                                                                                                                                                                                                                                opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                   r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                           w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                           fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                   opt = jopt1))],
                                                                                                                                                                                                                                                                                                                                               opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                               r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                       w = [1],
                                                                                                                                                                                                                                                                                                                                                                                       fixed = true),
                                                                                                                                                                                                                                                                                                                                                               opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                               fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                  opt = jopt1)))))))))))))))
        @test PortfolioOptimisers.needs_previous_weights(chain_opt)
        chain_opt = factory(chain_opt, w0)
        @test chain_opt.fb.fb.fb.fb.fb.fb.r.w === w0

        chain_opt = InverseVolatility(;
                                      fb = EqualWeighted(;
                                                         fb = RandomWeighted(;
                                                                             fb = HierarchicalRiskParity(;
                                                                                                         r = TurnoverRiskMeasure(;
                                                                                                                                 w = [1],
                                                                                                                                 fixed = true),
                                                                                                         fb = HierarchicalEqualRiskContribution(;
                                                                                                                                                ri = TurnoverRiskMeasure(;
                                                                                                                                                                         w = [1],
                                                                                                                                                                         fixed = true),
                                                                                                                                                ro = TurnoverRiskMeasure(;
                                                                                                                                                                         w = [1],
                                                                                                                                                                         fixed = false),
                                                                                                                                                fb = SchurComplementHierarchicalRiskParity(;
                                                                                                                                                                                           fb = MeanRisk(;
                                                                                                                                                                                                         r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                 w = [1],
                                                                                                                                                                                                                                 fixed = true),
                                                                                                                                                                                                         opt = jopt1,
                                                                                                                                                                                                         fb = FactorRiskContribution(;
                                                                                                                                                                                                                                     r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                             w = [1],
                                                                                                                                                                                                                                                             fixed = true),
                                                                                                                                                                                                                                     opt = jopt1,
                                                                                                                                                                                                                                     fb = NearOptimalCentering(;
                                                                                                                                                                                                                                                               r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                       w = [1],
                                                                                                                                                                                                                                                                                       fixed = true),
                                                                                                                                                                                                                                                               opt = jopt1,
                                                                                                                                                                                                                                                               fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                  opt = jopt1,
                                                                                                                                                                                                                                                                                  fb = RelaxedRiskBudgeting(;
                                                                                                                                                                                                                                                                                                            opt = jopt1,
                                                                                                                                                                                                                                                                                                            fb = NestedClustered(;
                                                                                                                                                                                                                                                                                                                                 opti = Stacking(;
                                                                                                                                                                                                                                                                                                                                                 opti = [MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                                                                                                  opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                  fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                     r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                             w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                             fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                     opt = jopt1))],
                                                                                                                                                                                                                                                                                                                                                 opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                 r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                         w = [1],
                                                                                                                                                                                                                                                                                                                                                                                         fixed = true),
                                                                                                                                                                                                                                                                                                                                                                 opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                 fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                    r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                            w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                            fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                    opt = jopt1))),
                                                                                                                                                                                                                                                                                                                                 opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                 r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                         w = [1],
                                                                                                                                                                                                                                                                                                                                                                         fixed = true),
                                                                                                                                                                                                                                                                                                                                                 opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                 fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                    r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                            w = [1],
                                                                                                                                                                                                                                                                                                                                                                                            fixed = true),
                                                                                                                                                                                                                                                                                                                                                                    opt = jopt1)),
                                                                                                                                                                                                                                                                                                                                 fb = Stacking(;
                                                                                                                                                                                                                                                                                                                                               opti = [MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                        w = [1],
                                                                                                                                                                                                                                                                                                                                                                                        fixed = true),
                                                                                                                                                                                                                                                                                                                                                                opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                   r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                           w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                           fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                   opt = jopt1))],
                                                                                                                                                                                                                                                                                                                                               opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                               r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                       w = [1],
                                                                                                                                                                                                                                                                                                                                                                                       fixed = true),
                                                                                                                                                                                                                                                                                                                                                               opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                               fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                  opt = jopt1)))))))))))))))
        @test PortfolioOptimisers.needs_previous_weights(chain_opt)
        chain_opt = factory(chain_opt, w0)
        @test chain_opt.fb.fb.fb.fb.ro.w === w0

        chain_opt = InverseVolatility(;
                                      fb = EqualWeighted(;
                                                         fb = RandomWeighted(;
                                                                             fb = HierarchicalRiskParity(;
                                                                                                         r = TurnoverRiskMeasure(;
                                                                                                                                 w = [1],
                                                                                                                                 fixed = true),
                                                                                                         fb = HierarchicalEqualRiskContribution(;
                                                                                                                                                ri = TurnoverRiskMeasure(;
                                                                                                                                                                         w = [1],
                                                                                                                                                                         fixed = false),
                                                                                                                                                ro = TurnoverRiskMeasure(;
                                                                                                                                                                         w = [1],
                                                                                                                                                                         fixed = true),
                                                                                                                                                fb = SchurComplementHierarchicalRiskParity(;
                                                                                                                                                                                           fb = MeanRisk(;
                                                                                                                                                                                                         r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                 w = [1],
                                                                                                                                                                                                                                 fixed = true),
                                                                                                                                                                                                         opt = jopt1,
                                                                                                                                                                                                         fb = FactorRiskContribution(;
                                                                                                                                                                                                                                     r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                             w = [1],
                                                                                                                                                                                                                                                             fixed = true),
                                                                                                                                                                                                                                     opt = jopt1,
                                                                                                                                                                                                                                     fb = NearOptimalCentering(;
                                                                                                                                                                                                                                                               r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                       w = [1],
                                                                                                                                                                                                                                                                                       fixed = true),
                                                                                                                                                                                                                                                               opt = jopt1,
                                                                                                                                                                                                                                                               fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                  opt = jopt1,
                                                                                                                                                                                                                                                                                  fb = RelaxedRiskBudgeting(;
                                                                                                                                                                                                                                                                                                            opt = jopt1,
                                                                                                                                                                                                                                                                                                            fb = NestedClustered(;
                                                                                                                                                                                                                                                                                                                                 opti = Stacking(;
                                                                                                                                                                                                                                                                                                                                                 opti = [MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                                                                                                  opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                  fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                     r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                             w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                             fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                     opt = jopt1))],
                                                                                                                                                                                                                                                                                                                                                 opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                 r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                         w = [1],
                                                                                                                                                                                                                                                                                                                                                                                         fixed = true),
                                                                                                                                                                                                                                                                                                                                                                 opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                 fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                    r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                            w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                            fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                    opt = jopt1))),
                                                                                                                                                                                                                                                                                                                                 opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                 r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                         w = [1],
                                                                                                                                                                                                                                                                                                                                                                         fixed = true),
                                                                                                                                                                                                                                                                                                                                                 opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                 fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                    r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                            w = [1],
                                                                                                                                                                                                                                                                                                                                                                                            fixed = true),
                                                                                                                                                                                                                                                                                                                                                                    opt = jopt1)),
                                                                                                                                                                                                                                                                                                                                 fb = Stacking(;
                                                                                                                                                                                                                                                                                                                                               opti = [MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                        w = [1],
                                                                                                                                                                                                                                                                                                                                                                                        fixed = true),
                                                                                                                                                                                                                                                                                                                                                                opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                   r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                           w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                           fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                   opt = jopt1))],
                                                                                                                                                                                                                                                                                                                                               opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                               r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                       w = [1],
                                                                                                                                                                                                                                                                                                                                                                                       fixed = true),
                                                                                                                                                                                                                                                                                                                                                               opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                               fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                  opt = jopt1)))))))))))))))
        @test PortfolioOptimisers.needs_previous_weights(chain_opt)
        chain_opt = factory(chain_opt, w0)
        @test chain_opt.fb.fb.fb.fb.ri.w === w0

        chain_opt = InverseVolatility(;
                                      fb = EqualWeighted(;
                                                         fb = RandomWeighted(;
                                                                             fb = HierarchicalRiskParity(;
                                                                                                         r = TurnoverRiskMeasure(;
                                                                                                                                 w = [1],
                                                                                                                                 fixed = false),
                                                                                                         fb = HierarchicalEqualRiskContribution(;
                                                                                                                                                ri = TurnoverRiskMeasure(;
                                                                                                                                                                         w = [1],
                                                                                                                                                                         fixed = true),
                                                                                                                                                ro = TurnoverRiskMeasure(;
                                                                                                                                                                         w = [1],
                                                                                                                                                                         fixed = true),
                                                                                                                                                fb = SchurComplementHierarchicalRiskParity(;
                                                                                                                                                                                           fb = MeanRisk(;
                                                                                                                                                                                                         r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                 w = [1],
                                                                                                                                                                                                                                 fixed = true),
                                                                                                                                                                                                         opt = jopt1,
                                                                                                                                                                                                         fb = FactorRiskContribution(;
                                                                                                                                                                                                                                     r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                             w = [1],
                                                                                                                                                                                                                                                             fixed = true),
                                                                                                                                                                                                                                     opt = jopt1,
                                                                                                                                                                                                                                     fb = NearOptimalCentering(;
                                                                                                                                                                                                                                                               r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                       w = [1],
                                                                                                                                                                                                                                                                                       fixed = true),
                                                                                                                                                                                                                                                               opt = jopt1,
                                                                                                                                                                                                                                                               fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                  opt = jopt1,
                                                                                                                                                                                                                                                                                  fb = RelaxedRiskBudgeting(;
                                                                                                                                                                                                                                                                                                            opt = jopt1,
                                                                                                                                                                                                                                                                                                            fb = NestedClustered(;
                                                                                                                                                                                                                                                                                                                                 opti = Stacking(;
                                                                                                                                                                                                                                                                                                                                                 opti = [MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                                                                                                  opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                  fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                     r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                             w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                             fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                     opt = jopt1))],
                                                                                                                                                                                                                                                                                                                                                 opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                 r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                         w = [1],
                                                                                                                                                                                                                                                                                                                                                                                         fixed = true),
                                                                                                                                                                                                                                                                                                                                                                 opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                 fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                    r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                            w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                            fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                    opt = jopt1))),
                                                                                                                                                                                                                                                                                                                                 opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                 r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                         w = [1],
                                                                                                                                                                                                                                                                                                                                                                         fixed = true),
                                                                                                                                                                                                                                                                                                                                                 opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                 fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                    r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                            w = [1],
                                                                                                                                                                                                                                                                                                                                                                                            fixed = true),
                                                                                                                                                                                                                                                                                                                                                                    opt = jopt1)),
                                                                                                                                                                                                                                                                                                                                 fb = Stacking(;
                                                                                                                                                                                                                                                                                                                                               opti = [MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                                r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                        w = [1],
                                                                                                                                                                                                                                                                                                                                                                                        fixed = true),
                                                                                                                                                                                                                                                                                                                                                                opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                                fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                   r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                           w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                           fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                   opt = jopt1))],
                                                                                                                                                                                                                                                                                                                                               opto = MeanRisk(;
                                                                                                                                                                                                                                                                                                                                                               r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                       w = [1],
                                                                                                                                                                                                                                                                                                                                                                                       fixed = true),
                                                                                                                                                                                                                                                                                                                                                               opt = jopt1,
                                                                                                                                                                                                                                                                                                                                                               fb = RiskBudgeting(;
                                                                                                                                                                                                                                                                                                                                                                                  r = TurnoverRiskMeasure(;
                                                                                                                                                                                                                                                                                                                                                                                                          w = [1],
                                                                                                                                                                                                                                                                                                                                                                                                          fixed = true),
                                                                                                                                                                                                                                                                                                                                                                                  opt = jopt1)))))))))))))))
        @test PortfolioOptimisers.needs_previous_weights(chain_opt)
        chain_opt = factory(chain_opt, w0)
        @test chain_opt.fb.fb.fb.r.w === w0
    end
    @testset "Documentation dictionaries" begin
        # A `Dict` literal is last-wins, so a repeated key used to drop the earlier entry
        # with no warning. `unique_key_dict!` fills the documentation dictionaries and
        # refuses a repeat at load time, naming both descriptions.
        @test_throws ArgumentError PortfolioOptimisers.unique_key_dict!(Dict{Symbol,
                                                                             String}(),
                                                                        :demo, :a => "one",
                                                                        :b => "two",
                                                                        :a => "three")
        msg = try
            PortfolioOptimisers.unique_key_dict!(Dict{Symbol, String}(), :demo, :a => "one",
                                                 :a => "three")
        catch err
            sprint(showerror, err)
        end
        @test occursin("`demo` has a repeated key, `:a`", msg)
        @test occursin("first: one", msg)
        @test occursin("later: three", msg)
        good = PortfolioOptimisers.unique_key_dict!(Dict{Symbol, String}(), :demo,
                                                    :a => "one", :b => "two")
        @test good == Dict(:a => "one", :b => "two")
        @test isa(good, Dict{Symbol, String})
        # A table is filled by several files, so the guard also holds across two calls. A
        # key that returns with the description it holds is a second evaluation of the same
        # file, as Revise makes, and changes nothing.
        @test PortfolioOptimisers.unique_key_dict!(good, :demo, :a => "one",
                                                   :c => "three") === good
        @test good == Dict(:a => "one", :b => "two", :c => "three")
        @test_throws ArgumentError PortfolioOptimisers.unique_key_dict!(good, :demo,
                                                                        :b => "other")
        @test good[:b] == "two"
        # Every documentation table has an entry, and `field_dict` holds one entry for
        # each key of `arg_dict`.
        for d in (PortfolioOptimisers.arg_dict, PortfolioOptimisers.field_dict,
                  PortfolioOptimisers.val_dict, PortfolioOptimisers.ret_dict,
                  PortfolioOptimisers.math_dict, PortfolioOptimisers.err_name_dict,
                  PortfolioOptimisers.ref_dict)
            @test !isempty(d)
        end
        @test keys(PortfolioOptimisers.field_dict) == keys(PortfolioOptimisers.arg_dict)
        # The `:ple` collision this guard was written for: the surviving JuMP entry is now
        # named like its neighbours, and the shadowed phylogeny entry had no reader.
        @test !haskey(PortfolioOptimisers.arg_dict, :ple)
        @test occursin("Phylogeny constraint estimator(s).",
                       PortfolioOptimisers.arg_dict[:ple_jmp])
        @test PortfolioOptimisers.field_dict[:ple_jmp] ==
              "Phylogeny constraint estimator(s)."
    end
    @testset "UniverseSets" begin
        both = Dict{String, Vector{String}}("nx" => ["AAPL", "MSFT", "JPM"],
                                            "nx_sector" => ["Tech", "Tech", "Fin"],
                                            "ux_sector" => ["Tech", "Fin"],
                                            "nf" => ["MTUM", "VLUE", "QUAL"],
                                            "nf_style" => ["Mom", "Val", "Qual"],
                                            "uf_style" => ["Mom", "Val", "Qual"],
                                            "ncf" => ["Size", "Value"],
                                            "ncf_family" => ["Style", "Style"],
                                            "ucf_family" => ["Style"],
                                            "defensive" => ["VLUE", "QUAL"],
                                            "nz" => ["Tech", "Fin", "AAPL"])
        sets = UniverseSets(; dict = both)
        @test sets.xkey == "nx"
        @test sets.uxkey == "ux"
        @test sets.tfkey == "nf"
        @test sets.utfkey == "uf"
        @test sets.cfkey == "ncf"
        @test sets.ucfkey == "ucf"

        # Both factor axes are optional: the asset axis alone must still construct.
        @test UniverseSets(; dict = Dict("nx" => ["A", "B"])).tfkey == "nf"
        @test UniverseSets(; dict = Dict("nx" => ["A", "B"])).cfkey == "ncf"
        @test UniverseSets(; dict = Dict("nx" => ["A", "B"])).ucfkey == "ucf"

        # The two factor axes are never validated against each other: declaring one alone
        # is a complete, valid object. A problem with only a cross-sectional model is the
        # case that would break if the rule read both axes at once.
        @test UniverseSets(;
                           dict = Dict("nx" => ["A", "B"], "ncf" => ["Size"],
                                       "ncf_family" => ["Style"],
                                       "ucf_family" => ["Style"])) isa UniverseSets

        # `#806` deleted the declared feature axis: a taxonomy reaches the Asset Panel
        # through `panel_input`, which reads one `xkey`-prefixed key as one Panel Field, and
        # the panel names its own columns. So `nz` is a plain, axis-blind group like any
        # other, of any length and with no uniqueness rule of its own.
        @test !hasproperty(UniverseSets(; dict = Dict("nx" => ["A", "B"])), :zkey)
        @test UniverseSets(; dict = Dict("nx" => ["A", "B"], "nz" => ["a", "a"])).dict["nz"] ==
              ["a", "a"]
        @test UniverseSets(; dict = Dict("nx" => ["A", "B"], "nz_whatever" => ["x"])).dict["nz_whatever"] ==
              ["x"]

        # Factor partitions are length-checked against the factor universe.
        @test_throws DimensionMismatch UniverseSets(;
                                                    dict = Dict("nx" => ["A", "B"],
                                                                "nf" => ["F1", "F2"],
                                                                "nf_style" => ["Mom"]))
        # A `utfkey` group needs its matching `tfkey` partition to exist.
        @test_throws KeyError UniverseSets(;
                                           dict = Dict("nx" => ["A", "B"],
                                                       "nf" => ["F1", "F2"],
                                                       "uf_style" => ["Mom"]))
        # A factor-prefixed key without a factor universe is incoherent, not optional.
        @test_throws KeyError UniverseSets(;
                                           dict = Dict("nx" => ["A", "B"],
                                                       "nf_style" => ["Mom", "Val"]))
        @test_throws KeyError UniverseSets(;
                                           dict = Dict("nx" => ["A", "B"],
                                                       "uf_style" => ["Mom", "Val"]))

        # The cross-sectional axis obeys the same two rules, and each failure names *that*
        # axis rather than the time-series one. The rule is written once and called twice,
        # so these four cases are what proves the second call site is wired.
        @test_throws DimensionMismatch UniverseSets(;
                                                    dict = Dict("nx" => ["A", "B"],
                                                                "ncf" => ["F1", "F2"],
                                                                "ncf_family" => ["Style"]))
        @test_throws KeyError UniverseSets(;
                                           dict = Dict("nx" => ["A", "B"],
                                                       "ncf" => ["F1", "F2"],
                                                       "ucf_family" => ["Style"]))
        @test_throws KeyError UniverseSets(;
                                           dict = Dict("nx" => ["A", "B"],
                                                       "ncf_family" => ["Style", "Style"]))
        @test_throws KeyError UniverseSets(;
                                           dict = Dict("nx" => ["A", "B"],
                                                       "ucf_family" => ["Style", "Val"]))
        # The message names the cross-sectional axis, so a caller who declared the
        # time-series one is not sent to the wrong key.
        @test occursin("cross-sectional factor",
                       sprint(showerror,
                              try
                                  UniverseSets(;
                                               dict = Dict("nx" => ["A", "B"],
                                                           "ncf_family" => ["S", "S"]))
                              catch e
                                  e
                              end))

        # All six keys must be pairwise prefix-disjoint, in both orders -- 30 ordered
        # checks. In turn: two keys equal, xkey == tfkey, tfkey prefixes utfkey, xkey
        # prefixes tfkey, uxkey prefixes utfkey, cfkey == tfkey, cfkey prefixes ucfkey,
        # tfkey prefixes cfkey.
        for (xkey, uxkey, tfkey, utfkey, cfkey, ucfkey) in
            (("nx", "nx", "nf", "uf", "ncf", "ucf"), ("nx", "ux", "nx", "uf", "ncf", "ucf"),
             ("nx", "ux", "nf", "nf_", "ncf", "ucf"), ("n", "ux", "nf", "uf", "ncf", "ucf"),
             ("nx", "u", "nf", "uf", "ncf", "ucf"), ("nx", "ux", "nf", "uf", "nf", "ucf"),
             ("nx", "ux", "nf", "uf", "ncf", "ncf_"),
             ("nx", "ux", "nc", "uf", "ncf", "ucf"))
            @test_throws ArgumentError UniverseSets(; xkey = xkey, uxkey = uxkey,
                                                    tfkey = tfkey, utfkey = utfkey,
                                                    cfkey = cfkey, ucfkey = ucfkey,
                                                    dict = Dict("nx" => ["A", "B"],
                                                                "n" => ["A", "B"]))
        end

        # A view slices the asset axis and leaves the factor axis bit-identical.
        v = PortfolioOptimisers.port_opt_view(sets, [1, 3])
        @test v.dict["nx"] == ["AAPL", "JPM"]
        @test v.dict["nx_sector"] == ["Tech", "Fin"]
        @test v.dict["ux_sector"] == ["Tech", "Fin"]
        @test v.dict["nf"] === sets.dict["nf"]
        @test v.dict["nf_style"] === sets.dict["nf_style"]
        @test v.dict["uf_style"] === sets.dict["uf_style"]
        # The cross-sectional axis is carried through exactly as the time-series one is:
        # an asset index has no meaning on either.
        @test v.dict["ncf"] === sets.dict["ncf"]
        @test v.dict["ncf_family"] === sets.dict["ncf_family"]
        @test v.dict["ucf_family"] === sets.dict["ucf_family"]
        @test v.dict["defensive"] === sets.dict["defensive"]
        # `nz` is a plain group now, so it passes through for the ordinary reason: nothing
        # is written over it and an asset index has no meaning on it.
        @test v.dict["nz"] === sets.dict["nz"]
        @test (v.xkey, v.uxkey, v.tfkey, v.utfkey, v.cfkey, v.ucfkey) ==
              (sets.xkey, sets.uxkey, sets.tfkey, sets.utfkey, sets.cfkey, sets.ucfkey)

        # A view collapsing the asset universe to one sector recomputes only `ux_sector`.
        v = PortfolioOptimisers.port_opt_view(sets, [1, 2])
        @test v.dict["ux_sector"] == ["Tech"]
        @test v.dict["uf_style"] == ["Mom", "Val", "Qual"]
        @test v.dict["ucf_family"] == ["Style"]

        # Non-default axis keys are honoured, not just the defaults.
        alt = UniverseSets(; xkey = "assets", uxkey = "uassets", tfkey = "factors",
                           utfkey = "ufactors", cfkey = "styles", ucfkey = "ustyles",
                           dict = Dict("assets" => ["A", "B"],
                                       "assets_sector" => ["Tech", "Fin"],
                                       "factors" => ["F1"], "factors_style" => ["Mom"],
                                       "ufactors_style" => ["Mom"], "styles" => ["Size"],
                                       "styles_family" => ["Style"],
                                       "ustyles_family" => ["Style"],
                                       "features" => ["Tech", "Fin"]))
        v = PortfolioOptimisers.port_opt_view(alt, [2])
        @test v.dict["assets"] == ["B"]
        @test v.dict["assets_sector"] == ["Fin"]
        @test v.dict["factors_style"] === alt.dict["factors_style"]
        @test v.dict["styles_family"] === alt.dict["styles_family"]
        @test v.dict["ustyles_family"] === alt.dict["ustyles_family"]
        @test v.dict["features"] === alt.dict["features"]
        @test v.cfkey == "styles"
        @test v.ucfkey == "ustyles"

        # The value type of the view comes from its entries, not from `sets.dict` (#2469).
        # A dict of views takes a view of another index type. The row view of a
        # `ReturnsResult` gives such a dict, and a dict typed by its first value raised a
        # `MethodError` here.
        names = ["A", "B", "C"]
        vsets = UniverseSets(;
                             dict = Dict("nx" => view(names, :),
                                         "nx_sector" => view(["Tech", "Fin", "Tech"], :),
                                         "ni" => view(["D"], :)))
        v = PortfolioOptimisers.port_opt_view(vsets, [1, 3])
        @test v.dict["nx"] == ["A", "C"]
        @test v.dict["nx_sector"] == ["Tech", "Tech"]
        @test parent(v.dict["nx"]) === names
        @test !haskey(v.dict, "ni")
        # A dict of vectors keeps each view a view, so the slice copies no group, and the
        # entries that the view does not slice stay the same objects.
        v = PortfolioOptimisers.port_opt_view(sets, [1, 3])
        @test parent(v.dict["nx"]) === sets.dict["nx"]
        @test v.dict["ux_sector"] isa Vector{String}
        @test v.dict["defensive"] === sets.dict["defensive"]
        @test typeof(v.dict) <: Dict{String}
        # A view of a view slices the selected assets again.
        @test PortfolioOptimisers.port_opt_view(v, [2]).dict["nx"] == ["JPM"]

        # A write into a copy takes a value type that holds the new entry. A view whose
        # groups are all views gives a dict of views, and the entry of a fit then writes a
        # `Vector` of departed names on it (#2469).
        v = PortfolioOptimisers.port_opt_view(vsets, [1, 3])
        w = PortfolioOptimisers.non_investable_sets(v, ["B"])
        @test w.dict["ni"] == ["B"]
        @test w.dict["nx"] === v.dict["nx"]
        @test !haskey(v.dict, "ni")
        @test valtype(w.dict) == AbstractVector{String}
        # A value type that holds the entry stays as it is.
        w = PortfolioOptimisers.sets_with_entry(sets, "defensive", ["QUAL"])
        @test typeof(w.dict) === typeof(sets.dict)
        @test w.dict["defensive"] == ["QUAL"]
        @test sets.dict["defensive"] == ["VLUE", "QUAL"]
    end
    @testset "No key of a UniverseSets is a name on an axis (#3139)" begin
        PO = PortfolioOptimisers
        base = Dict("nx" => ["A", "B", "C"], "nf" => ["F1", "F2"], "ncf" => ["S1", "S2"],
                    "ni" => ["Z"])
        with(prs...) = merge(base, Dict(prs...))
        clash_msg(d; kw...) =
            try
                UniverseSets(; dict = d, kw...)
                ""
            catch e
                @test isa(e, ArgumentError)
                e.msg
            end
        defaults = (xkey = "nx", uxkey = "ux", tfkey = "nf", utfkey = "uf", cfkey = "ncf",
                    ucfkey = "ucf", nikey = "ni")
        keys_of(us) = NamedTuple{keys(defaults)}(getfield(us, f) for f in keys(defaults))
        @testset "A group with a name of an axis" begin
            # A group with a name of each axis. The message names the key and the axis.
            for (nm, axis) in (("A", "nx"), ("F2", "nf"), ("S1", "ncf"), ("Z", "ni"))
                for g in (["B", "C"], [nm, "B"], String[], [nm, nm])
                    msg = clash_msg(with(nm => g))
                    @test occursin("`$nm` is a name on the axis `$axis`", msg)
                    @test occursin("`$(nm)_group`", msg)
                end
                # A group of the one entry of its own name has one meaning.
                @test UniverseSets(; dict = with(nm => [nm])).dict[nm] == [nm]
            end
            # A partition is a key too.
            @test occursin("`nx_s` is a name on the axis `nx`",
                           clash_msg(Dict("nx" => ["nx_s", "B"], "nx_s" => ["a", "b"])))
        end
        @testset "The values of the key fields are reserved" begin
            # The value of a key field is reserved on every axis and in every partition, whether or
            # not `dict` holds it, and a list of that one name is no exception. The values are read
            # from the fields: with other keys, the other values are refused and the defaults are
            # valid names.
            @test PO.SETS_KEY_DEFAULTS == defaults
            @test keys(defaults) == fieldnames(UniverseSets)[1:7]
            @test all(f -> getfield(UniverseSets(; dict = base), f) == defaults[f],
                      keys(defaults))
            custom = (xkey = "assets", uxkey = "u_assets", tfkey = "macro",
                      utfkey = "u_macro", cfkey = "style", ucfkey = "u_style",
                      nikey = "gone")
            # One dictionary for each place of a name, under the keys `ks`.
            function named(ks, nm)
                d = Dict(ks.xkey => ["A", "B"])
                return (Dict(ks.xkey => [nm, "B"]), Dict(ks.xkey => [nm]),
                        merge(d, Dict(ks.tfkey => ["F", nm])),
                        merge(d, Dict(ks.cfkey => [nm, "S"])),
                        merge(d, Dict(ks.nikey => [nm])),
                        merge(d, Dict(ks.xkey * "_s" => ["a", nm])),
                        merge(d,
                              Dict(ks.xkey * "_s" => ["a", nm],
                                   ks.uxkey * "_s" => ["a", nm])))
            end
            for (ks, other) in ((defaults, custom), (custom, defaults)), f in keys(ks)
                for d in named(ks, ks[f])
                    msg = clash_msg(d; ks...)
                    @test occursin("`$(ks[f])` is a name under the key", msg)
                    @test occursin("the value of its field `$f`", msg)
                    @test occursin("`$f = \"_$(ks[f])\"`", msg)
                end
                # A default of the library is an ordinary name under other keys, and a name that
                # only starts with a key is valid.
                for nm in (other[f], ks[f] * "t"), d in named(ks, nm)
                    @test isa(UniverseSets(; ks..., dict = d), UniverseSets)
                end
            end
        end
        @testset "An entry under a key is the axis" begin
            # An entry under a key is the axis, as before.
            @test UniverseSets(; dict = Dict("nx" => ["A"], "ni" => ["Z"])).dict["ni"] ==
                  ["Z"]
            nsets = UniverseSets(; nikey = "gone", dict = Dict("nx" => ["ni", "B"]))
            nred = PO.non_investable_sets(PO.port_opt_view(nsets, [2]), ["ni"])
            @test nred.dict == Dict("nx" => ["B"], "gone" => ["ni"])
            # Two axes can share a name, because a consumer reads one of them.
            @test isa(UniverseSets(;
                                   dict = Dict("nx" => ["A", "B"], "nf" => ["A"],
                                               "ncf" => ["A"])), UniverseSets)
        end
        @testset "Each constructor holds the rule, and a view runs no check" begin
            # The positional constructor, which a lens write calls, holds the rule too, and a
            # dictionary with values of an abstract type gives the same answer.
            @test_throws ArgumentError UniverseSets("nx", "ux", "nf", "uf", "ncf", "ucf",
                                                    "ni", with("A" => ["B"]))
            @test_throws ArgumentError UniverseSets(;
                                                    dict = Dict{String, Any}("nx" =>
                                                                                 ["A", "B"],
                                                                             "A" =>
                                                                                 ("A", "B")))

            # A lens write and a rebuild run the rule. The constructor of a view runs no check, so
            # it takes a dictionary that the checked constructor refuses.
            ok = UniverseSets(; dict = base)
            @test_throws ArgumentError Accessors.@set ok.dict = with("A" => ["B"])
            @test_throws ArgumentError Accessors.@set ok.nikey = "A"
            @test_throws ArgumentError PO.rebuild_struct(ok,
                                                         (; dict = with("nx" => ["ni"])))
            @test UniverseSets(ok, with("A" => ["B"])).dict["A"] == ["B"]
        end
        @testset "A view and the entry of a fit build valid sets" begin
            # Each step of the library that builds sets from valid ones gives valid ones. A view
            # keeps the group of an asset that it drops, and the entry of a fit then declares
            # that asset on the Non-Investable Axis.
            sets = UniverseSets(;
                                dict = Dict("nx" => ["A", "B", "C"],
                                            "nx_s" => ["x", "y", "x"], "ux_s" => ["x", "y"],
                                            "nf" => ["F1", "F2"], "A" => ["A"],
                                            "g" => ["A", "B"]))
            for i in ([1, 3], [2], [3, 1], Int[], 1:3, :, [2, 2])
                v = PO.port_opt_view(sets, i)
                @test v.dict["nx"] == sets.dict["nx"][i]
                @test v.dict["A"] == ["A"] && v.dict["g"] == ["A", "B"]
                # The checked constructor accepts each view and gives the same value.
                w = PO.rebuild_struct(v, (; dict = v.dict))
                @test typeof(w) == typeof(v)
                @test all(f -> getfield(w, f) == getfield(v, f), fieldnames(UniverseSets))
            end
            red = PO.non_investable_sets(PO.port_opt_view(sets, [2, 3]), ["A"])
            @test red.dict["ni"] == ["A"] && red.dict["A"] == ["A"]
            @test PO.estimator_to_val("A" => 0.3, red) == [0.0, 0.0]
            @test PO.estimator_to_val("A" => 0.3, red, nothing, "ni") == [0.3]
            # A group of one name can be a tuple, and a tuple with another name clashes.
            tup(v) = UniverseSets(; dict = Dict{String, Any}("nx" => ["A", "B"], "A" => v))
            @test PO.estimator_to_val("A" => 0.3, tup(("A",))) == [0.3, 0.0]
            for v in (("B",), ("A", "B"), ("A", "A"), ())
                @test_throws ArgumentError tup(v)
            end
        end
        @testset "A pipeline step moves its keys away from the names" begin
            # A step of a pipeline builds its sets from the names of the returns, and it moves
            # each key away from them.
            function step_sets(nx; nf = nothing)
                F = isnothing(nf) ? nothing : zeros(2, length(nf))
                rd = ReturnsResult(; nx = nx, X = zeros(2, length(nx)), nf = nf, F = F)
                return PO.pipeline_asset_sets(PO.PipelineContext(; returns = rd), nothing)
            end
            @test keys_of(step_sets(["A", "B"])) == defaults
            @test keys_of(step_sets(["A", "B"]; nf = ["nxt", "F"])) == defaults
            for f in keys(defaults)
                moved = merge(defaults, NamedTuple{(f,)}((defaults[f] * "_",)))
                us = step_sets(["cu", defaults[f]]; nf = ["F"])
                @test keys_of(us) == moved
                @test us.dict == Dict(us.xkey => ["cu", defaults[f]], us.tfkey => ["F"])
                us = step_sets(["cu"]; nf = [defaults[f], "F"])
                @test keys_of(us) == moved && us.dict[us.tfkey] == [defaults[f], "F"]
            end
            @test step_sets(["ni_", "ni"]; nf = ["ni__", "F"]).nikey == "ni___"
            @test keys_of(step_sets(collect(values(defaults)))) ==
                  map(k -> k * "_", defaults)
        end
        @testset "A pipeline step over the nodes of a graph" begin
            # A step over the nodes of a graph also names the nodes. A row on the node `nx` caps
            # the reach of that node, and not the whole universe.
            graph = ExogenousGraph(; edges = [("A", "nx", 1.0), ("B", "ni", 1.0)])
            rdg = ReturnsResult(; nx = ["A", "B", "C"], X = zeros(2, 3), ng = ["g"],
                                G = [graph])
            ctx = PO.PipelineContext(; returns = rdg)
            node_row(nm) = ExposureConstraintEstimator(;
                                                       lce = LinearConstraintEstimator(;
                                                                                       val = "$nm <= 0.3"),
                                                       space = DependencySpace())
            for (nm, row) in (("nx", [1.0 0.0 0.0]), ("ni", [0.0 1.0 0.0]))
                ece = node_row(nm)
                @test keys_of(PO.pipeline_asset_sets(ctx, ece)) ==
                      merge(defaults, (; xkey = "nx_", nikey = "ni_"))
                @test PO.constraint_step_value(ece, ctx).ineq.A == row
            end
            # Another step reads no node, so its keys do not move.
            @test keys_of(PO.pipeline_asset_sets(ctx,
                                                 LinearConstraintEstimator(;
                                                                           val = "A <= 1"))) ==
                  defaults
        end
        @testset "A new axis that brings a clash" begin
            # A new axis that brings a clash is refused, as the names of the synthetic assets of
            # a `NestedClustered` are.
            outer = UniverseSets(; dict = Dict("nx" => ["X", "Y"], "_1" => ["_1", "_2"]))
            @test_throws ArgumentError PO.sets_with_entry(outer, "nx", ["_1", "_2"])
        end
    end
    @testset "A unique-entry group lists each entry of its partition once (#3139)" begin
        PO = PortfolioOptimisers
        base = Dict("nx" => ["A", "B", "C"], "nx_s" => ["x", "y", "x"],
                    "nf" => ["F1", "F2", "F3"], "nf_s" => ["x", "y", "x"],
                    "ncf" => ["S1", "S2", "S3"], "ncf_s" => ["x", "y", "x"])
        us(prs...) = UniverseSets(; dict = merge(base, Dict(prs...)))
        for (u, p) in ("ux" => "nx", "uf" => "nf", "ucf" => "ncf")
            @test us(u * "_s" => ["x", "y"]).dict[u * "_s"] == ["x", "y"]
            @test us(u => base[p]).dict[u] == base[p]
            # Another order is valid, and the list stays as the user wrote it.
            for v in (["y", "x"], ("y", "x"))
                s = UniverseSets(;
                                 dict = merge(Dict{String, Any}(base), Dict(u * "_s" => v)))
                @test s.dict[u * "_s"] === v
            end
            # An entry that is missing, one too many, one twice, and one of another partition.
            for v in (["x"], ["x", "y", "z"], ["x", "y", "x"], ["x", "x"], ["x", "z"],
                      ("x", "x"), String[])
                d = merge(Dict{String, Any}(base), Dict(u * "_s" => v))
                e = @test_throws ArgumentError UniverseSets(; dict = d)
                @test occursin("`$(u)_s` does not list each entry of its partition `$(p)_s` once",
                               e.value.msg)
                @test occursin("unique(dict[$(p)_s]) => [\"x\", \"y\"]", e.value.msg)
            end
            @test_throws ArgumentError us(u => base[p][2:2])
        end
        # A row on the group of all assets has one meaning, before a view and after it.
        ux_row(s) = linear_constraints(LinearConstraintEstimator(; val = "ux <= 0.3"), s).ineq.A
        sets = us("ux" => base["nx"])
        @test ux_row(sets) == [1.0 1.0 1.0]
        @test ux_row(PO.port_opt_view(sets, [1, 2])) == [1.0 1.0]
        # The labels can be of any type, and a tuple is a list too.
        @test isa(UniverseSets(;
                               dict = Dict{String, Any}("nx" => ["A", "B"],
                                                        "nx_c" => [2, 1], "ux_c" => (2, 1))),
                  UniverseSets)
    end
    @testset "The order of a unique-entry group is the order of the rows (#3139)" begin
        PO = PortfolioOptimisers
        sector = ["Tech", "Fin", "Energy", "Fin", "Tech", "Energy"]
        val = Dict("Tech" => 0.1, "Fin" => 0.2, "Energy" => 0.3)
        # The numbers of a key over the group, read back through the rows of the matrix, act on
        # the assets of the sector that each number names.
        function numbers_agree(s)
            A = asset_sets_matrix("nx_sector", s)
            labels, groups = s.dict["nx_sector"], s.dict["ux_sector"]
            t = threshold_constraints(ThresholdEstimator(;
                                                         val = [g => val[g] for g in groups],
                                                         key = "ux_sector"), s)
            @test transpose(A) * t.val == [val[l] for l in labels]
            for g in groups
                lce = LinearConstraintEstimator(; val = "$g <= 1", key = "ux_sector")
                lc = linear_constraints(lce, s; datatype = Int)
                @test lc.ineq.A * A == transpose(labels .== g)
            end
            # An estimator gives the rows of its key.
            @test asset_sets_matrix(AssetSetsMatrixEstimator(; val = "nx_sector"), s) == A
        end
        rows(labels, groups) = [l == g for g in groups, l in labels]
        for ux in (["Energy", "Fin", "Tech"], ("Energy", "Fin", "Tech"),
                   ["Tech", "Fin", "Energy"], ["Fin", "Energy", "Tech"])
            s = UniverseSets(;
                             dict = Dict{String, Any}("nx" =>
                                                          ["A", "B", "C", "D", "E", "F"],
                                                      "nx_sector" => sector,
                                                      "ux_sector" => ux))
            @test asset_sets_matrix("nx_sector", s) == rows(sector, ux)
            # A key names a vector, so a tuple group orders the rows and is no key.
            isa(ux, Tuple) || numbers_agree(s)
            # `[2, 4, 3]` drops a sector, `2:6` changes the first use, and the rest are the whole
            # universe, one asset and none. A view of a view keeps the order too.
            for i in ([2, 4, 3], 2:6, [6, 5, 4], :, [5], Int[])
                v = PO.port_opt_view(s, i)
                left = [g for g in ux if g in sector[i]]
                @test v.dict["ux_sector"] == left
                @test v.dict["ux_sector"] isa Vector{String}
                @test asset_sets_matrix("nx_sector", v) == rows(sector[i], left)
                isempty(left) || numbers_agree(v)
            end
            @test PO.port_opt_view(PO.port_opt_view(s, 2:6), [2, 4]).dict["ux_sector"] ==
                  [g for g in ux if g in ("Energy", "Tech")]
        end
        # The group of the whole axis is the partition itself.
        s = UniverseSets(; dict = Dict("nx" => ["A", "B"], "ux" => ["B", "A"]))
        @test asset_sets_matrix("nx", s) == [0 1; 1 0]
        # With no group of the partition, the rows have the order of the first use. A key with
        # no prefix has no group, also when a name looks like one.
        s = UniverseSets(;
                         dict = Dict("nx" => ["A", "B"], "nx_s" => ["y", "x"],
                                     "grp" => ["y", "x"], "nxgrp" => ["x", "y"],
                                     "uxgrp" => ["x", "y"]))
        for k in ("nx_s", "grp")
            @test asset_sets_matrix(k, s) == [1 0; 0 1]
        end
        # Other keys give the same answer.
        s = UniverseSets(; xkey = "assets", uxkey = "groups",
                         dict = Dict("assets" => ["A", "B"], "assets_s" => ["y", "x"],
                                     "groups_s" => ["x", "y"]))
        @test asset_sets_matrix("assets_s", s) == [0 1; 1 0]
        # A constraint over a factor group gives its numbers in the order of the group, and an
        # asset view does not change that group.
        for (p, u) in ("nf" => "uf", "ncf" => "ucf")
            s = UniverseSets(;
                             dict = Dict("nx" => ["A", "B"], p => ["F1", "F2", "F3"],
                                         p * "_s" => ["y", "x", "y"],
                                         u * "_s" => ["x", "y"]))
            lce = LinearConstraintEstimator(; val = "x + 2 * y <= 1", key = u * "_s")
            for t in (s, PO.port_opt_view(s, [2]))
                @test t.dict[u * "_s"] === s.dict[u * "_s"]
                @test linear_constraints(lce, t).ineq.A == [1.0 2.0]
            end
        end
    end
    @testset "factor_axis_key" begin
        sets = UniverseSets(;
                            dict = Dict("nx" => ["A", "B", "C"], "nf" => ["F1", "F2"],
                                        "ncf" => ["Size", "Value"]))
        M = [1.0 0.0; 0.0 1.0; 1.0 1.0]
        b = [0.0, 0.0, 0.0]
        reg = Regression(; M = M, b = b)
        csfm = PortfolioOptimisers.CrossSectionalFactorModel(; M = M, b = b)

        # The key follows the block that carries `M`, so no caller can name the wrong axis.
        @test PortfolioOptimisers.factor_axis_key(sets, reg) == sets.tfkey
        @test PortfolioOptimisers.factor_axis_key(sets, csfm) == sets.cfkey
        # A specification answers the axis its own family fits on. `RegE_Reg` admits only
        # the time-series estimator family, so the three methods cover the alias exactly.
        @test PortfolioOptimisers.factor_axis_key(sets, StepwiseRegression()) == sets.tfkey
        @test PortfolioOptimisers.factor_axis_key(sets, DimensionReductionRegression()) ==
              sets.tfkey

        # Non-default keys are read off `sets`, never hard-coded.
        alt = UniverseSets(; tfkey = "factors", utfkey = "ufactors", cfkey = "styles",
                           ucfkey = "ustyles",
                           dict = Dict("nx" => ["A", "B", "C"], "factors" => ["F1", "F2"],
                                       "styles" => ["Size", "Value"]))
        @test PortfolioOptimisers.factor_axis_key(alt, reg) == "factors"
        @test PortfolioOptimisers.factor_axis_key(alt, csfm) == "styles"

        # There is deliberately no fallback on the loadings root: an unrecognised member
        # raises rather than silently inheriting an axis.
        @test_throws MethodError PortfolioOptimisers.factor_axis_key(sets, nothing)

        # `factor_universe` reads the key it is handed, and reports the axis that is
        # missing rather than the other one.
        @test PortfolioOptimisers.factor_universe(sets, sets.cfkey, 2, "a test", "M") ==
              ["Size", "Value"]
        @test_throws DimensionMismatch PortfolioOptimisers.factor_universe(sets, sets.cfkey,
                                                                           3, "a test", "M")
        bare = UniverseSets(; dict = Dict("nx" => ["A", "B", "C"], "nf" => ["F1", "F2"]))
        @test_throws KeyError PortfolioOptimisers.factor_universe(bare, bare.cfkey, 2,
                                                                  "a test", "M")
    end
    @testset "PartialLinearConstraint" begin
        # The form is `A * x <= B`, so a half with more bounds than rows -- or more rows
        # than bounds -- is satisfied by no `x`. The pair is refused at construction, where
        # the message names the fields, rather than at model assembly, where it does not.
        @test_throws DimensionMismatch PartialLinearConstraint(;
                                                               A = [1.0 0.0 0.0;
                                                                    0.0 1.0 0.0],
                                                               B = [0.5, 0.4, 0.3])
        @test_throws DimensionMismatch PartialLinearConstraint(;
                                                               A = [1.0 0.0 0.0;
                                                                    0.0 1.0 0.0], B = [0.5])
        @test_throws IsEmptyError PartialLinearConstraint(;
                                                          A = Matrix{Float64}(undef, 0, 0),
                                                          B = [0.5])
        @test_throws IsEmptyError PartialLinearConstraint(; A = [1.0 0.0], B = Float64[])
        # A conformable pair still constructs, and a one-row half is the common case.
        plc = PartialLinearConstraint(; A = [1.0 0.0 0.0], B = [0.5])
        @test size(plc.A, 1) == length(plc.B)
        # The rule survives a lazy transpose, which is the shape the generators build.
        plc = PartialLinearConstraint(; A = transpose(reshape([1.0, 0.0, 0.0], 3, 1)),
                                      B = [0.5])
        @test size(plc.A, 1) == length(plc.B)
        # `merge_partial_linear_constraints` sums both counts, so a merge of conformable
        # halves is conformable.
        merged = PortfolioOptimisers.merge_partial_linear_constraints([PartialLinearConstraint(;
                                                                                               A = [1.0 0.0],
                                                                                               B = [0.5]),
                                                                       PartialLinearConstraint(;
                                                                                               A = [0.0 1.0;
                                                                                                    1.0 1.0],
                                                                                               B = [0.25,
                                                                                                    0.75])])
        @test size(merged.A, 1) == length(merged.B) == 3
    end
    @testset "A scalar risk budget resolves to RiskBudget(1.0)" begin
        sets = UniverseSets(; dict = Dict("nx" => ["A", "B", "C"]))
        #=
        `risk_budget_constraints` normalises the budget to sum to one, and a scalar
        divided by itself is `1.0`. So a scalar states one allocation over a one-entry
        axis, whatever the scalar was, and only a one-asset universe can consume it.
        This is documented behaviour, and this testset is what makes it visible: the
        routing tests assert the target of the step, not the value it produces.
        =#
        for v in (0.2, 0.9)
            rkb = risk_budget_constraints(RiskBudgetEstimator(; val = v), sets)
            @test rkb.val == 1.0
        end
        # The uniform budget over the universe is written as `nothing`.
        @test risk_budget_constraints(nothing; N = 3).val == fill(inv(3), 3)
        # `UniformValues()` reaches the same vector through the estimator.
        rkb = risk_budget_constraints(RiskBudgetEstimator(; val = UniformValues()), sets)
        @test isapprox(rkb.val, fill(inv(3), 3))
        # A named budget resolves per asset: the unnamed one takes `dval`, which defaults
        # to 1/N, and the result is normalised.
        rkb = risk_budget_constraints(RiskBudgetEstimator(;
                                                          val = Dict("A" => 0.2,
                                                                     "B" => 0.8)), sets)
        @test isapprox(rkb.val, [0.15, 0.6, 0.25])
        #=
        Both constructors run the same guards, and the POSITIONAL route is the one that
        needed the fix. `@concrete` emits a generic `RiskBudget(val::__T_val) where
        __T_val`, and a scalar matches it whenever the inner constructor is narrower than
        a scalar. The inner one was typed `VecNum`, so `RiskBudget(-1.0)` returned an
        object holding `-1.0` while `RiskBudget(; val = -1.0)` raised. `Num_VecNum` is
        more specific than the unbounded generic for a scalar too, so the hole closes and
        the keyword form needs no copy of the checks. `Threshold` has always been typed
        this way, which is why it never had the hole. Issue #518.
        =#
        @test_throws DomainError RiskBudget(-1.0)
        @test_throws DomainError RiskBudget(; val = -1.0)
        @test_throws DomainError RiskBudget([0.5, -1.0])
        @test_throws DomainError RiskBudget(; val = [0.5, -1.0])
        @test_throws PortfolioOptimisers.IsEmptyError RiskBudget(Float64[])
        @test_throws PortfolioOptimisers.IsEmptyError RiskBudget(; val = Float64[])
        # A scalar and a zero entry both stay admissible.
        @test RiskBudget(0.7).val == 0.7
        @test RiskBudget(; val = 0.7).val == 0.7
        @test RiskBudget([0.0, 1.0]).val == [0.0, 1.0]
        # `Threshold` is the sibling of the same shape, and every route raises there too.
        @test_throws DomainError Threshold(-1.0)
        @test_throws DomainError Threshold(; val = -1.0)
    end
end

# `src/15_Tracking.jl`, swept under issue #547. `factory(tr::WeightsTracking, w)` and
# `needs_previous_weights(tr::VecTr)` were the file's six coverage misses; the rest of the
# testset is the condition-2 measurement the ticket asked for.
@testset "Tracking" begin
    using PortfolioOptimisers, Test

    PO = PortfolioOptimisers
    wb = [0.3, 0.2, 0.4, 0.1]
    Xt = [0.01 0.02 -0.01 0.03; 0.03 0.04 0.02 -0.02; -0.01 0.005 0.01 0.04]

    @testset "the constructors validate w and err" begin
        # `assert_nonempty_finite_val` demands every entry, not one. A single non-finite
        # weight makes the tracking benchmark non-finite, so it is refused at the door.
        @test_throws PortfolioOptimisers.IsEmptyError WeightsTracking(; w = Float64[])
        @test_throws PortfolioOptimisers.IsEmptyError ReturnsTracking(; w = Float64[])
        @test_throws DomainError WeightsTracking(; w = [NaN, NaN])
        @test_throws DomainError ReturnsTracking(; w = [Inf, NaN])
        @test_throws DomainError WeightsTracking(; w = [0.5, NaN])
        @test_throws DomainError ReturnsTracking(; w = [0.5, Inf])
        @test WeightsTracking(; w = [0.5, 0.5]).w[1] == 0.5

        tr = WeightsTracking(; w = wb)
        @test_throws DomainError TrackingError(; tr = tr, err = -0.01)
        @test_throws DomainError TrackingError(; tr = tr, err = Inf)
        @test_throws DomainError TrackingError(; tr = tr, err = NaN)
        @test TrackingError(; tr = tr, err = 0.0).err == 0.0
    end

    @testset "the benchmark is the net return series" begin
        # `tracking_benchmark(tr::WeightsTracking, X)` is `calc_net_returns`, hand-checked.
        trn = WeightsTracking(; w = wb)
        @test PO.tracking_benchmark(trn, Xt) == Xt * wb
        @test PO.tracking_benchmark(trn, Xt) ≈ [0.006, 0.023, 0.006]

        # a fee is the one scalar, subtracted from every period
        trf = WeightsTracking(; fees = Fees(; l = 0.001), w = wb)
        @test PO.tracking_benchmark(trf, Xt) ≈ Xt * wb .- 0.001
        @test PO.tracking_benchmark(trf, Xt) ≈ [0.005, 0.022, 0.005]

        # `fees = nothing` reaches the `args...` method, not the `Fees` one
        @test PO.tracking_benchmark(trn, Xt) == calc_net_returns(wb, Xt, nothing)
    end

    @testset "a ReturnsTracking benchmark reads only the row count" begin
        rt = ReturnsTracking(; w = [0.01, 0.02, 0.03])
        @test PO.tracking_benchmark(rt) === rt.w
        @test PO.tracking_benchmark(rt, zeros(3, 2)) === rt.w
        @test PO.tracking_benchmark(rt, zeros(3)) === rt.w
        # A series of the wrong length is refused with both lengths, not subtracted from
        # the rows deep inside a reader.
        err = try
            PO.tracking_benchmark(rt, zeros(7, 2))
        catch e
            e
        end
        @test isa(err, ArgumentError)
        @test occursin("3 entries", err.msg) && occursin("7 rows", err.msg)
        @test_throws ArgumentError PO.tracking_benchmark(rt, zeros(2))
        @test_throws MethodError PO.tracking_benchmark(rt, zeros(3, 2), :nonsense)
        # The walk names the field that holds a series, and passes a weights benchmark.
        @test PO.returns_tracking_path(rt) == ""
        @test PO.returns_tracking_path(TrackingError(; tr = rt, err = 0.1)) == "tr"
        @test PO.returns_tracking_path([Variance(), TrackingRiskMeasure(; tr = rt)]) ==
              "[2].tr"
        @test PO.returns_tracking_path(:a => TrackingRiskMeasure(; tr = rt)) == "tr"
        @test isnothing(PO.returns_tracking_path(TrackingError(;
                                                               tr = WeightsTracking(;
                                                                                    w = [0.5,
                                                                                         0.5]),
                                                               err = 0.1)))
        @test isnothing(PO.returns_tracking_path([1.0, 2.0]))
        @test isnothing(PO.returns_tracking_path(nothing))
        # A schedule answers through its default only, because entry i is fold i's alone.
        @test isnothing(PO.returns_tracking_path(TimeDependent([TrackingRiskMeasure(;
                                                                                    tr = rt),
                                                                Variance()])))
        @test PO.returns_tracking_path(TimeDependent([Variance()];
                                                     default = TrackingRiskMeasure(;
                                                                                   tr = rt))) ==
              "default.tr"
        # A batch fold loop refuses a series over more than one fold, and names the field.
        @test isnothing(PO.assert_folds_track_no_series(TrackingRiskMeasure(; tr = rt), 1))
        err = try
            PO.assert_folds_track_no_series(TrackingRiskMeasure(; tr = rt), 2)
        catch e
            e
        end
        @test isa(err, ArgumentError)
        @test occursin("at `tr`", err.msg) && occursin("DataBenchmarkTracking", err.msg)
        @test isnothing(PO.assert_folds_track_no_series(TrackingRiskMeasure(;
                                                                            tr = DataBenchmarkTracking()),
                                                        2))
    end

    @testset "factory obeys fixed the way Turnover's does" begin
        tn = Turnover(; w = [0.1, 0.2, 0.3, 0.4], val = 0.01)
        neww = [0.25, 0.25, 0.25, 0.25]

        # `fixed = true` returns the object itself and never reads `w`
        trF = WeightsTracking(; fees = Fees(; tn = tn), w = wb, fixed = true)
        @test PO.factory(trF, neww) === trF
        @test PO.factory(trF, neww).w == wb

        # `fixed = false` takes the new weights, and hands the OLD ones to the turnover
        trV = WeightsTracking(; fees = Fees(; tn = tn), w = wb, fixed = false)
        fV = PO.factory(trV, neww)
        @test fV.w == neww
        @test fV.fees.tn.w == wb
        @test fV.fixed == false

        # which is the rule `Turnover`'s own factory follows
        @test PO.factory(Turnover(; w = [0.1, 0.2, 0.3, 0.4], val = 0.01), wb).w == wb
        @test PO.factory(Turnover(; w = [0.1, 0.2, 0.3, 0.4], val = 0.01, fixed = true),
                         wb).w == [0.1, 0.2, 0.3, 0.4]
    end

    @testset "needs_previous_weights on a vector is any, not all" begin
        teFixed = TrackingError(; tr = WeightsTracking(; w = wb, fixed = true), err = 0.01)
        teFree = TrackingError(; tr = WeightsTracking(; w = wb, fixed = false), err = 0.01)
        teRet = TrackingError(; tr = ReturnsTracking(; w = [0.01, 0.02]), err = 0.01)

        @test !PO.needs_previous_weights(teFixed)
        @test PO.needs_previous_weights(teFree)
        @test !PO.needs_previous_weights(teRet)

        # `all` would answer `false` here, so the mixed vector is the discriminating case
        @test PO.needs_previous_weights([teFixed, teFree])
        @test PO.needs_previous_weights([teFree, teFixed])
        @test !PO.needs_previous_weights([teFixed, teRet])
        @test PO.needs_previous_weights([teFree, teFree])
    end

    @testset "the SquaredL2Norm bound is the square of the L2Norm bound" begin
        # Both norms share one cone, and `tracking_error_soc_factor` is where they meet.
        # `err = 9e-6` under `SquaredL2Norm` is `err = 3e-3` under `L2Norm`: the two write
        # the identical bound, with no dependence on `T`.
        @test PO.tracking_error_soc_factor(SquaredL2Norm(), 9e-6, 252) ==
              PO.tracking_error_soc_factor(L2Norm(), 3e-3, 252)
        @test PO.tracking_error_soc_factor(SquaredL2Norm(), 5e-6, 252) ≈
              PO.tracking_error_soc_factor(L2Norm(), sqrt(5e-6), 252)

        # `ddof` moves the bound, through `norm_factor`
        @test PO.norm_factor(L2Norm(; ddof = 0), 252) == sqrt(252)
        @test PO.norm_factor(L2Norm(; ddof = 1), 252) == sqrt(251)
        @test PO.norm_factor(SquaredL2Norm(; ddof = 1), 252) == 251
        @test PO.tracking_error_soc_factor(L2Norm(; ddof = 0), 3e-3, 252) !=
              PO.tracking_error_soc_factor(L2Norm(; ddof = 1), 3e-3, 252)

        # and `norm_error` divides by exactly that factor
        a = [0.01, -0.02, 0.03]
        b = [0.005, -0.015, 0.02]
        @test PO.norm_error(L2Norm(), a, b, nothing) == LinearAlgebra.norm(a - b)
        @test PO.norm_error(SquaredL2Norm(), a, b, 3) ≈
              PO.norm_error(L2Norm(; ddof = 1), a, b, 3)^2
    end
end
