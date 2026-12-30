#=
The Unpriced Asset Rule of the online head (issue #2599): what a step does when a reader of the
step cannot price an asset that the panel marks active. `DropUnpricedAsset`, the default, trades
the step without the asset, and `HoldWholeStep` holds the whole step. A mask with no asset left
is a Held Step under both rules.
=#
using Test, PortfolioOptimisers, StableRNGs, LinearAlgebra, Statistics, Dates, Clarabel,
      JuMP, Logging

# A loss that prices the assets of a fixed mask alone.
struct UnpricedLoss <: PortfolioOptimisers.AbstractOnlineObjective
    g::Vector{Float64}
end
function PortfolioOptimisers.loss_gradient(obj::UnpricedLoss, ::AbstractVector,
                                           ::AbstractVector, ::Any)
    return copy(obj.g)
end
PortfolioOptimisers.rows_needed(::UnpricedLoss) = 0

@testset "Online portfolio selection: the Unpriced Asset Rule" begin
    po = PortfolioOptimisers
    OPS = po.OnlinePortfolioSelection
    quiet(f) = with_logger(f, NullLogger())
    resolve(set, n) = po.resolve_allocation_set(set, n, false, Float64)
    rows(r, i) = po.port_opt_view(r, i, :)
    held(o) = !isnothing(o.cache.hold)
    slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                 settings = Dict("verbose" => false))
    function fold(o, r, n)
        out, hs = Vector{Float64}[], Bool[]
        quiet() do
            for t in 1:n
                o = partial_fit!(o, rows(r, t:t))
                push!(out, copy(o.cache.w))
                push!(hs, held(o))
            end
        end
        return out, hs, o
    end
    T, N = 40, 4
    X = 0.01 .* randn(StableRNG(1), T, N)
    ts = Date(2020, 1, 1) .+ Day.(0:(T - 1))
    nx = string.("A", 1:N)
    panel(m) = AssetPanel(; amsk = m, emsk = copy(m))
    rd = ReturnsResult(; nx = nx, X = X, ts = ts)
    # The loss cannot price the second asset, which the panel marks active at every row.
    gap = UnpricedLoss([0.1, NaN, -0.1, 0.0])

    @testset "The field, its default and the step" begin
        @test OPS().unpriced === DropUnpricedAsset()
        o = OPS(; unpriced = HoldWholeStep())
        @test o.unpriced === HoldWholeStep()
        @test po.port_opt_view(o, 1:2).unpriced === HoldWholeStep()
        @test po.factory(o, fill(0.25, 4)).unpriced === HoldWholeStep()
        @test DropUnpricedAsset() isa po.AbstractUnpricedAssetAlgorithm
        @test HoldWholeStep() isa po.AbstractUnpricedAssetAlgorithm
        @test po.projection_step_unpriced(nothing) === DropUnpricedAsset()
        amsk = BitVector([1, 0, 1, 1])
        # The step keeps the active mask of the row only under the rule that reads it.
        sd = po.ProjectionStep(OPS(), nothing, 1, amsk)
        sh = po.ProjectionStep(o, nothing, 1, amsk)
        @test isnothing(sd.amsk) && sh.amsk === amsk
        @test po.projection_step_unpriced(sh) === HoldWholeStep()
        @test isnothing(po.ProjectionStep(o, nothing, 1).amsk)
        # The weighting of a mixture reads the rule and holds no mask.
        ws = po.expert_weighting_step(sh)
        @test ws.unpriced === HoldWholeStep() && isnothing(ws.amsk)
        @test isnothing(po.expert_weighting_step(nothing))
    end

    @testset "The helper of the four readers" begin
        keep = BitVector([1, 0, 1])
        args = ("a reader cannot price [\"b\"]", "Give it more rows.", "no asset is left.")
        id = hash(:unpriced_test)
        @test (@test_logs (:warn, r"cannot price \[\"b\"\], so the fit leaves") po.unpriced_asset_mask(DropUnpricedAsset(),
                                                                                                       keep,
                                                                                                       false,
                                                                                                       args...;
                                                                                                       id = id)) ===
              keep
        err = try
            po.unpriced_asset_mask(DropUnpricedAsset(), keep, true, args...; id = id,
                                   what = "the gap")
        catch e
            e
        end
        @test err isa IsNonFiniteError && occursin("refuses the gap. Give it", err.msg)
        @test_throws NoInvestableAssetError quiet() do
            return po.unpriced_asset_mask(DropUnpricedAsset(), falses(3), false, args...;
                                          id = id)
        end
        # A hold drops nothing, so `strict` does not refuse it, and it writes no warning.
        for strict in (false, true)
            sig = @test_logs try
                po.unpriced_asset_mask(HoldWholeStep(), keep, strict, args...; id = id)
            catch e
                e
            end
            @test sig isa po.UnpricedAssetHold
            @test occursin("cannot price [\"b\"], and the head holds the whole step",
                           sig.msg)
        end
    end

    @testset "The check of a mask against the active mask of the row" begin
        imsk = BitVector([1, 0, 1, 1])
        @test !po.unpriced_step_hold!(nothing, imsk, "r")
        sd = po.ProjectionStep(; ts = 1)
        @test !po.unpriced_step_hold!(sd, imsk, "r") && isempty(sd.held)
        sh = po.ProjectionStep(; ts = 1, unpriced = HoldWholeStep(), rows = rows(rd, 1:2))
        @test po.unpriced_step_hold!(sh, imsk, "the loss")
        @test occursin("the loss cannot price 1 asset(s) that are active at the row: [\"A2\"]",
                       only(sh.held).reason)
        # An asset that the panel marks inactive leaves the step under every rule.
        si = po.ProjectionStep(; ts = 1, unpriced = HoldWholeStep(), amsk = imsk)
        @test !po.unpriced_step_hold!(si, imsk, "r") && isempty(si.held)
        @test po.unpriced_step_hold!(si, BitVector([1, 0, 0, 1]), "r")
        @test occursin("1 asset(s) that are active at the row: [3]", only(si.held).reason)
        @test !po.unpriced_step_hold!(sh, trues(4), "r")
    end

    @testset "A loss that cannot price an active asset" begin
        alg = GradientProjection(; eta = 1.0, obj = gap)
        wd, hd, od = fold(OPS(; rule = alg), rd, 5)
        wh, hh, oh = fold(OPS(; rule = alg, unpriced = HoldWholeStep()), rd, 5)
        # The default trades without the asset, and the book holds a zero there.
        @test !any(hd) && all(w -> iszero(w[2]), wd)
        # The hold trades nothing, so the book drifts as a buy-and-hold from the start, and
        # every row holds.
        wb, _, _ = fold(OPS(; rule = BuyAndHold()), rd, 5)
        @test all(hh) && wh ≈ wb
        res = optimise(oh)
        @test isa(res.retcode, OptimisationSuccess) && isa(res.retcode.res, po.HeldStep)
        # The rule reads no rows, so the step holds no names, and the reason gives the index.
        @test occursin("a reader of the rule cannot price 1 asset(s) that are active at the row: [2]",
                       res.retcode.res.reason)
        @test occursin("HoldWholeStep", res.retcode.res.reason)
        # The head warns once for each held row.
        o1 = partial_fit!(OPS(; rule = alg, unpriced = HoldWholeStep()), rows(rd, 1:1))
        @test_logs (:warn, r"HoldWholeStep") partial_fit!(o1, rows(rd, 2:2))
        # The Causal Pass runs the same step for each row (ADR 0155).
        @test quiet(() -> optimise(OPS(; rule = alg, unpriced = HoldWholeStep()),
                                   rows(rd, 1:5))).w ≈ wh[end]
        # `strict` refuses no hold.
        ws, hs, _ = fold(OPS(; rule = alg, unpriced = HoldWholeStep(), strict = true), rd,
                         3)
        @test all(hs) && ws == wh[1:3]
        # In a mixture the expert whose loss cannot price the asset holds its own book, and
        # the mixture blends it with the other expert. So the fund keeps the asset, and it
        # still trades at the held row.
        mix = ExpertMixture(; experts = [alg, ExponentiatedGradient()])
        wm, hm, _ = fold(OPS(; rule = mix, unpriced = HoldWholeStep()), rd, 4)
        wmd, hmd, _ = fold(OPS(; rule = mix), rd, 4)
        @test all(hm) && !any(hmd)
        @test all(w -> w[2] > 0, wm) && !isapprox(wm, wb[1:4])
        # A loss that prices every active asset trades under both rules, and an inactive
        # asset leaves the step as before.
        am = trues(T, N)
        am[:, 2] .= false
        Xi = copy(X)
        Xi[.!am] .= NaN
        ri = ReturnsResult(; nx = nx, X = Xi, ts = ts, pnl = panel(am))
        wi, hi, _ = fold(OPS(; rule = alg, unpriced = HoldWholeStep()), ri, 5)
        wj, hj, _ = fold(OPS(; rule = alg), ri, 5)
        @test !any(hi) && wi == wj && all(w -> iszero(w[2]), wi)
        # The projection onto a programme set holds on the mask of the rule too.
        pset = ProgrammeAllocationSet(; slv = slv)
        wp, hp, _ = fold(OPS(; rule = alg, set = pset, unpriced = HoldWholeStep()), rd, 3)
        @test all(hp) && wp ≈ wb[1:3]
        sp = po.ProjectionStep(; rows = rows(rd, 1:20), ts = 20, unpriced = HoldWholeStep())
        w4 = fill(0.25, N)
        @test po.project(EuclideanProjection(), resolve(pset, N), w4, w4,
                         BitVector([1, 0, 1, 1]), sp) == w4
        @test occursin("a reader of the rule cannot price 1 asset(s) that are active at the row: [\"A2\"]",
                       only(sp.held).reason)
    end

    @testset "A prior of a programme set that leaves out an active asset" begin
        # The plain prior of the set reads every row, so it leaves out the second asset,
        # which has a gap at the first three rows.
        af = trues(T, N)
        af[1:3, 2] .= false
        Xf = copy(X)
        Xf[.!af] .= NaN
        rf = ReturnsResult(; nx = nx, X = Xf, ts = ts, pnl = panel(af))
        set = ProgrammeAllocationSet(; slv = slv,
                                     r = Variance(;
                                                  settings = RiskMeasureSettings(;
                                                                                 ub = 1.0)))
        alg = ExponentiatedGradient()
        wd, hd, _ = fold(OPS(; rule = alg, set = set), rf, 8)
        wh, hh, oh = fold(OPS(; rule = alg, set = set, unpriced = HoldWholeStep()), rf, 8)
        # The first step holds under both rules: the head holds one row.
        @test hd[1] && hh[1]
        # From row 4 the asset is active, and the default trades without it.
        @test !any(hd[4:8]) && all(w -> iszero(w[2]), wd[4:8])
        @test all(hh[4:8])
        @test occursin("a reader of the Allocation Set cannot price 1 asset(s) that are active at the row: [\"A2\"]",
                       oh.cache.hold.reason)
    end

    @testset "A graph reader of a programme set that meets a gap" begin
        # The data of #2028: the prior of the set fills the gap of `e`, and a plain graph
        # reader of the set reads that gap.
        rng8 = StableRNG(424242)
        T8, N8 = 120, 8
        F8 = randn(rng8, T8, 2)
        X8 = (F8 * randn(rng8, 2, N8) .+ randn(rng8, T8, N8)) ./ 100 .+ 0.0005
        X8[1:60, 5] .= NaN
        amsk8 = trues(T8, N8)
        amsk8[1:60, 5] .= false
        rd8 = ReturnsResult(; nx = string.('a':'h'), X = X8, pnl = panel(amsk8))
        pe8 = EmpiricalPrior(; me = ExpWeightedExpectedReturns(; decay = 0.9, min_obs = 2),
                             ce = ExpWeightedCovariance(; decay = 0.9, min_obs = 2,
                                                        centring = PreCentred()),
                             fill_limit = 1)
        # A loose risk ceiling reads the prior, so the set fits it. A set whose only slots read
        # the rows fits no prior, and its graph reader reads the rows (#2654).
        set = ProgrammeAllocationSet(; slv = slv, pe = pe8, wb = WeightBounds(; ub = 0.5),
                                     r = Variance(;
                                                  settings = RiskMeasureSettings(;
                                                                                 ub = 1.0)),
                                     ple = SemiDefinitePhylogenyEstimator(;
                                                                          pl = NetworkEstimator()))
        alg = ExponentiatedGradient()
        # From row 61 the asset is active, and from row 62 the prior of the set prices it.
        o = quiet(() -> partial_fit!(OPS(; rule = alg, set = set), rows(rd8, 1:61)))
        oh = quiet(() -> partial_fit!(OPS(; rule = alg, set = set,
                                          unpriced = HoldWholeStep()), rows(rd8, 1:61)))
        # At row 61 the prior of the set leaves the asset out with no report: the default
        # trades without it, and the hold reads the mask of the entry.
        @test !held(o) && iszero(o.cache.w[5])
        @test held(oh) &&
              occursin("a reader of the Allocation Set cannot price 1 asset(s) that are active at the row: [\"e\"]",
                       oh.cache.hold.reason)
        # At row 62 the graph reader meets the gap. The default warns and trades without it.
        warn = (:warn, r"a graph reader of the Allocation Set reads the returns data")
        o = @test_logs warn match_mode = :any partial_fit!(o, rows(rd8, 62:62))
        @test !held(o) && iszero(o.cache.w[5])
        # The hold writes no warning of the reader, and the head warns for the row.
        oh = @test_logs (:warn, r"HoldWholeStep") match_mode = :any partial_fit!(oh,
                                                                                 rows(rd8,
                                                                                      62:62))
        @test held(oh)
        @test occursin("a graph reader of the Allocation Set reads the returns data with a plain moment estimator",
                       oh.cache.hold.reason)
        # Under `strict` the default refuses the gap, and the hold does not.
        os = quiet(() -> partial_fit!(OPS(; rule = alg, set = set, strict = true),
                                      rows(rd8, 1:61)))
        @test_throws IsNonFiniteError quiet(() -> partial_fit!(os, rows(rd8, 62:62)))
        ohs = quiet(() -> partial_fit!(OPS(; rule = alg, set = set, strict = true,
                                           unpriced = HoldWholeStep()), rows(rd8, 1:62)))
        @test held(ohs)
    end

    @testset "A leader with no damping that leaves out an active asset" begin
        af = trues(T, N)
        af[1:3, 2] .= false
        Xf = copy(X)
        Xf[.!af] .= NaN
        rf = ReturnsResult(; nx = nx, X = Xf, ts = ts, pnl = panel(af))
        leader = FollowTheLeader(; opt = MeanRisk(; opt = JuMPOptimiser(; slv = slv)),
                                 sel = LastRows(; window = 10))
        wd, hd, _ = fold(OPS(; rule = leader), rf, 8)
        wh, hh, oh = fold(OPS(; rule = leader, unpriced = HoldWholeStep()), rf, 8)
        # The plain prior of the leader leaves out the asset while its window holds the gap.
        @test !any(hd[4:8]) && all(w -> iszero(w[2]), wd[4:8])
        @test all(hh[4:8])
        @test occursin("the leader cannot price 1 asset(s) that are active at the row: [\"A2\"]",
                       oh.cache.hold.reason)
    end

    @testset "A mask with no asset left is a Held Step under both rules" begin
        fx = ["A", "B", "C", "D", "E", "F"]
        M = [1.0 0.0; 0.5 0.5; 0.0 1.0; 0.8 0.2; 0.2 0.8; 0.3 0.3]
        F = 0.01 .* randn(StableRNG(5), 60, 2)
        Xe = F * transpose(M) .+ 0.001 .* randn(StableRNG(6), 60, 6)
        fsets = UniverseSets(; dict = Dict("nx" => fx, "nf" => ["f1", "f2"]))
        row = ExposureConstraintEstimator(;
                                          lce = LinearConstraintEstimator(;
                                                                          val = "f1 <= 2.0"),
                                          space = FactorSpace(;
                                                              re = StepwiseRegression(;
                                                                                      x_src = DataSource())))
        fset = ProgrammeAllocationSet(; slv = slv, sets = fsets, lcse = row)
        # A handover: the first five assets depart at row 31, and the sixth lists there. At
        # row 31 the rule keeps the sixth asset alone, and the rows hold one cell of it.
        am = trues(60, 6)
        am[31:end, 1:5] .= false
        am[1:30, 6] .= false
        Xh = copy(Xe)
        Xh[.!am] .= NaN
        hand = ReturnsResult(; nx = fx, X = Xh, nf = ["f1", "f2"], F = F, pnl = panel(am))
        for unpriced in (DropUnpricedAsset(), HoldWholeStep())
            ws, hs, o = fold(OPS(; set = fset, unpriced = unpriced), hand, 33)
            @test hs[31] && !hs[32]
            @test ws[31] ≈ ws[30]
        end
        # The direct call of the reader raises the error that the entry catches.
        X10 = rows(hand, 1:31)
        only6 = BitVector([0, 0, 0, 0, 0, 1])
        @test_throws NoInvestableAssetError quiet() do
            return po.exposure_fit_mask(only6, only6, X10, false)
        end
        st = po.ProjectionStep(; rows = X10, ts = 31)
        w = fill(1 / 6, 6)
        @test quiet(() -> po.project(EntropicProjection(), resolve(fset, 6), w, w, only6,
                                     st)) == w
        @test occursin("two cells of no asset", only(st.held).reason)
        # The remedy of the error ends with a full stop, and the reason writes one stop.
        @test occursin("`FactorSpace(; re = Regression(; M = M))`. The step trades nothing",
                       only(st.held).reason)
        # The rule mask and the mask of the set prior share no asset.
        af = trues(T, N)
        af[1:3, 2] .= false
        af[:, 4] .= false
        Xf = copy(X)
        Xf[.!af] .= NaN
        rf = ReturnsResult(; nx = nx, X = Xf, ts = ts, pnl = panel(af))
        pset = resolve(ProgrammeAllocationSet(; slv = slv,
                                              r = Variance(;
                                                           settings = RiskMeasureSettings(;
                                                                                          ub = 1.0))),
                       N)
        sp = po.ProjectionStep(; rows = rows(rf, 1:20), ts = 20)
        w4 = fill(0.25, N)
        @test quiet(() -> po.project(EuclideanProjection(), pset, w4, w4,
                                     BitVector([0, 1, 0, 0]), sp)) == w4
        @test occursin("prices no asset that the programme keeps", only(sp.held).reason)
    end
end
