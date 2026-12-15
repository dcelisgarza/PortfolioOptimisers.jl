# The sweep of the wrapper measures (#607): `NoRisk` and its two guards, `RiskRatio` and
# `NonOptimisationRiskRatio`, `EqualRisk`, and the homogeneity correction of the risk
# contributions. Three defects: a ratio with a return in its numerator answered
# `bigger_is_better = false`, a ratio whose degree is not one and `VarianceSkewKurtosis` gave
# risk contributions that did not sum to the risk, and `EqualRisk` returned a `Float64` for
# every weight type.
using Clarabel, HiGHS, JuMP, LinearAlgebra, Statistics, StableRNGs

const PO = PortfolioOptimisers

const _X607 = randn(StableRNG(987456), 200, 5) * 0.01 .+ 0.0005
const _pr607 = prior(EmpiricalPrior(), _X607)
const _w607 = [0.3, 0.25, 0.2, 0.15, 0.1]
const _x607 = [0.125, -0.25, 0.0625, -0.125, 0.375]
const _clar607 = Solver(; solver = Clarabel.Optimizer, settings = Dict("verbose" => false))
const _highs607 = Solver(; solver = HiGHS.Optimizer,
                         settings = Dict("log_to_console" => false))

# The message of the `ArgumentError` that `f` throws.
function _msg607(f)
    try
        f()
    catch e
        if !(e isa ArgumentError)
            rethrow()
        end
        return e.msg
    end
    return error("no ArgumentError")
end

@testset "Wrapper risk measures" begin
    @testset "NoRisk measures zero in the element type of the returns" begin
        @test NoRisk()(_x607) === 0.0
        @test NoRisk()(Float32[0.1, -0.2]) === 0.0f0
        @test NoRisk()(Rational{Int}[1 // 2, -1 // 3]) === 0 // 1
        @test expected_risk(NoRisk(), _w607, _pr607) == 0
        @test iszero(risk_contribution(NoRisk(), _w607, _pr607))
        # The bound has no effect, because the settings refuse a negative bound.
        @test_throws DomainError RiskMeasureSettings(; ub = -1.0)
    end

    @testset "MeanRisk accepts NoRisk under the objectives that ignore the risk" begin
        wb = WeightBounds(; lb = 0.0, ub = 0.4)
        res = Dict(map((MaximumReturn(), MaximumUtility())) do obj
                       nameof(typeof(obj)) => optimise(MeanRisk(; r = NoRisk(), obj = obj,
                                                                opt = JuMPOptimiser(; pe = _pr607,
                                                                                    slv = _highs607, wb = wb)))
                   end)
        for (nm, r) in res
            @test isa(r.retcode, OptimisationSuccess)
            @test iszero(r.model[:risk])
            # Only affine rows: a linear programme, which HiGHS solves.
            @test all(t -> t[1] <: Union{JuMP.AffExpr, Vector{JuMP.AffExpr}},
                      JuMP.list_of_constraint_types(r.model))
        end
        # The utility loses its risk term, so the two objectives agree.
        @test isapprox(res[:MaximumUtility].w, res[:MaximumReturn].w; atol = 1e-8)
        # The weights fill the three largest means up to the bound.
        @test isapprox(res[:MaximumReturn].w,
                       [i in sortperm(_pr607.mu; rev = true)[1:2] ? 0.4 : 0.0 for i in 1:5] .+
                       [i == sortperm(_pr607.mu; rev = true)[3] ? 0.2 : 0.0 for i in 1:5];
                       atol = 1e-8)
    end

    @testset "The refusals name the cause" begin
        o = JuMPOptimiser(; pe = _pr607, slv = _clar607)
        vf = Variance(; settings = RiskMeasureSettings(; rke = false))
        no = "a `NoRisk` measure is present and it measures nothing"
        rk = "every risk measure carries `settings.rke = false`"
        for obj in (MinimumRisk(), MaximumRatio())
            msg = _msg607(() -> MeanRisk(; r = NoRisk(), obj = obj, opt = o))
            @test occursin("incompatible with $(nameof(typeof(obj)))", msg)
            @test occursin(no, msg)
            @test occursin(rk, _msg607(() -> MeanRisk(; r = vf, obj = obj, opt = o)))
        end
        # The mixed vector is refused too, with the NoRisk cause.
        @test occursin(no,
                       _msg607(() -> MeanRisk(; r = [NoRisk(), Variance()],
                                              obj = MinimumRisk(), opt = o)))
        for (T, f) in ((:RiskBudgeting, () -> RiskBudgeting(; r = NoRisk(), opt = o)),
                       (:FactorRiskContribution, () -> FactorRiskContribution(; r = NoRisk(), opt = o)),
                       (:NearOptimalCentering, () -> NearOptimalCentering(; r = NoRisk(), opt = o)),
                       (:HierarchicalRiskParity, () -> HierarchicalRiskParity(; r = NoRisk())),
                       (:HierarchicalEqualRiskContribution,
                        () -> HierarchicalEqualRiskContribution(; ri = NoRisk())),
                       (:HierarchicalEqualRiskContribution,
                        () -> HierarchicalEqualRiskContribution(; ro = NoRisk())))
            msg = _msg607(f)
            @test startswith(msg, "$T needs a non-zero risk expression, but $no")
        end
        # A risk expression that is not zero passes under every objective.
        @test isnothing(PO.assert_no_risk_objective_compatibility(Variance(),
                                                                  MinimumRisk()))
        @test isnothing(PO.assert_risk_measure_required(Variance(), :RiskBudgeting))
        # The JuMP optimisers refuse `rke = false`, the hierarchical ones do not read it.
        @test occursin(rk, _msg607(() -> RiskBudgeting(; r = vf, opt = o)))
        @test HierarchicalRiskParity(; r = vf) isa HierarchicalRiskParity
    end

    @testset "The two tests of a zero risk expression" begin
        vf = Variance(; settings = RiskMeasureSettings(; rke = false))
        @test PO.norisk_flag(NoRisk())
        @test PO.norisk_flag([Variance(), NoRisk()])
        @test !PO.norisk_flag(vf)
        @test !PO.norisk_flag(Variance())
        @test PO.zero_risk_expression_flag(NoRisk())
        @test PO.zero_risk_expression_flag(vf)
        @test PO.zero_risk_expression_flag([vf, vf])
        @test PO.zero_risk_expression_flag([NoRisk(), Variance()])
        # A measure that bounds the risk and stays out of the objective is not refused.
        @test !PO.zero_risk_expression_flag([Variance(),
                                             Variance(;
                                                      settings = RiskMeasureSettings(;
                                                                                     rke = false,
                                                                                     ub = 0.1))])
        @test !PO.zero_risk_expression_flag(Variance[])
        @test PO.zero_risk_expression_cause([NoRisk()]) ==
              "a `NoRisk` measure is present and it measures nothing"
        @test startswith(PO.zero_risk_expression_cause([vf]), "every risk measure carries")
        # The cause of the table of `norisk_flag`: the risk of NoRisk is zero, so the
        # minimum of the pair is zero and HRP divides zero by zero.
        @test iszero(PO.unitary_expected_risks(NoRisk(), _X607))
        @test iszero(expected_risk([NoRisk(), Variance()], _w607, _pr607;
                                   sca = MinimumScalariser()))
        @test expected_risk([NoRisk(), Variance()], _w607, _pr607;
                            sca = MaximumScalariser()) ==
              expected_risk(Variance(), _w607, _pr607)
    end

    @testset "A ratio is the quotient of its two sides" begin
        sd, cv = StandardDeviation(), ConditionalValueatRisk()
        @test expected_risk(RiskRatio(; r1 = sd, r2 = cv), _w607, _pr607) ==
              expected_risk(sd, _w607, _pr607) / expected_risk(cv, _w607, _pr607)
        r = NonOptimisationRiskRatio(; r1 = [sd, cv], sca1 = MaximumScalariser(),
                                     r2 = [Variance(), WorstRealisation()],
                                     sca2 = SumScalariser())
        @test expected_risk(r, _w607, _pr607) ≈
              max(expected_risk(sd, _w607, _pr607), expected_risk(cv, _w607, _pr607)) /
              (expected_risk(Variance(), _w607, _pr607) +
               expected_risk(WorstRealisation(), _w607, _pr607))
        @test RiskRatio(; r1 = Range(), r2 = WorstRealisation())(_x607) == 2.5
        # A zero denominator follows IEEE division: a constant asset held alone. The constant
        # is a power of two, so every partial sum is exact, and the variance is zero on every
        # host. A constant of 0.001 gave a variance of 4.3e-37 on the CI host.
        Xz = hcat(fill(2.0^-10, 50), randn(StableRNG(1), 50, 2) * 0.01)
        prz = prior(EmpiricalPrior(), Xz)
        wz = [1.0, 0.0, 0.0]
        @test iszero(expected_risk(Variance(), wz, prz))
        @test expected_risk(RiskRatio(; r1 = cv, r2 = Variance()), wz, prz) == -Inf
        @test isnan(expected_risk(RiskRatio(; r1 = Variance(), r2 = sd), wz, prz))
    end

    @testset "A ratio carries its scale into a vector of measures" begin
        v, cv = Variance(), ConditionalValueatRisk()
        rr = RiskRatio(; settings = HierarchicalRiskMeasureSettings(; scale = 2.5), r1 = v,
                       r2 = cv)
        @test fieldnames(RiskRatio) == (:settings, :r1, :r2)
        @test RiskRatio(; r1 = v, r2 = cv).settings.scale == 1
        # Each verb that rebuilds the measure keeps the settings.
        @test factory(rr, _pr607).settings === rr.settings
        @test PO.port_opt_view(rr, 1:3).settings === rr.settings
        rk, vk = expected_risk(rr, _w607, _pr607), expected_risk(v, _w607, _pr607)
        # The scale does not act on a single measure, and the scales of the sides never act.
        @test rk == vk / expected_risk(cv, _w607, _pr607)
        sides = RiskRatio(; r1 = Variance(; settings = RiskMeasureSettings(; scale = 3.0)),
                          r2 = ConditionalValueatRisk(;
                                                      settings = RiskMeasureSettings(;
                                                                                     scale = 7.0)))
        @test expected_risk(sides, _w607, _pr607) == rk
        for (sca, agg) in
            ((nothing, vk + 2.5 * rk), (MaximumScalariser(), max(vk, 2.5 * rk)),
             (MinimumScalariser(), min(vk, 2.5 * rk)))
            @test expected_risk([v, rr], _w607, _pr607; sca = sca) ≈ agg
            # The vector form of the gradient is the one of the scalarised value.
            g = risk_gradient([v, rr], _w607, _pr607; sca = sca)
            gs = risk_gradient(v, _w607, _pr607), 2.5 * risk_gradient(rr, _w607, _pr607)
            want = isnothing(sca) ? gs[1] + gs[2] : agg == vk ? gs[1] : gs[2]
            @test isapprox(g, want; rtol = 1e-6)
        end
        # A vector of one measure gives the weights of that measure, at any scale.
        opt = HierarchicalOptimiser(; pe = _pr607)
        hrp(r, sca = nothing) = optimise(HierarchicalRiskParity(; r = r, sca = sca,
                                                                opt = opt)).w
        herc(r, sca = nothing) = optimise(HierarchicalEqualRiskContribution(; ri = r,
                                                                            ro = r,
                                                                            scai = sca,
                                                                            scao = sca,
                                                                            opt = opt)).w
        for f in (hrp, herc)
            @test f([rr]) ≈ f(rr)
            # The scale moves the combination. A large scale leaves the ratio alone, and a
            # scale of zero leaves the other measure alone.
            big = RiskRatio(; settings = HierarchicalRiskMeasureSettings(; scale = 1e12),
                            r1 = v, r2 = cv)
            zro = RiskRatio(; settings = HierarchicalRiskMeasureSettings(; scale = 0.0),
                            r1 = v, r2 = cv)
            @test isapprox(f([v, big]), f(rr); rtol = 1e-8)
            @test f([v, zro]) ≈ f(v)
            @test f([v, big], MaximumScalariser()) ≈ f(rr)
            @test !isapprox(f([v, rr]), f([v, big]); rtol = 1e-6)
        end
        # The other readers of `settings.scale`: the returns path, and the score of a member.
        rp = RiskRatio(; settings = HierarchicalRiskMeasureSettings(; scale = 2.5),
                       r1 = Range(), r2 = WorstRealisation())
        @test PO.expected_risk_from_returns([Range(), rp], _x607) == 0.625 + 2.5 * 2.5
        @test PO.oriented_member_score(rp, _x607) == -6.25
    end

    @testset "The numerator decides the polarity of a ratio" begin
        bib = PO.bigger_is_better
        @test bib(NonOptimisationRiskRatio(; r1 = MeanReturn(), r2 = Variance()))
        @test !bib(NonOptimisationRiskRatio(; r1 = Variance(), r2 = MeanReturn()))
        @test !bib(NonOptimisationRiskRatio())
        @test !bib(RiskRatio())
        @test bib(NonOptimisationRiskRatio(; r1 = [MeanReturn(), MeanReturn()],
                                           r2 = Variance()))
        @test bib(MeanReturnRiskRatio())
        @test_throws ArgumentError bib(NonOptimisationRiskRatio(;
                                                                r1 = [MeanReturn(),
                                                                      Variance()]))
        # The export of `RiskRatio` lives in the file that defines it, and nowhere else.
        srcdir = joinpath(dirname(pathof(PortfolioOptimisers)), "16_RiskMeasures")
        owners = filter(readdir(srcdir; join = true)) do f
            return isfile(f) &&
                   any(l -> startswith(l, "export") && occursin(r"\bRiskRatio\b", l),
                       eachline(f))
        end
        @test basename.(owners) == ["19_RatioRiskMeasure.jl"]
    end

    @testset "A walk enters the sides of a ratio (#2330)" begin
        X = _X607
        T, N = size(X)
        wb = fill(1 / N, N)
        bv = X * wb .+ 0.001
        Bm = 0.5 .* X
        nx = ["A$i" for i in 1:N]
        rdv = ReturnsResult(; nx = nx, X = X, nb = ["BM"], B = bv)
        rdm = ReturnsResult(; nx = nx, X = X, nb = nx, B = Bm)
        td = TrackingRiskMeasure(; tr = DataBenchmarkTracking())
        ts = TrackingRiskMeasure(; tr = ReturnsTracking(; w = bv))
        sd = StandardDeviation()
        ratios(t) = (RiskRatio(; r1 = t, r2 = Variance()),
                     RiskRatio(; r1 = Variance(), r2 = t),
                     RiskRatio(; r1 = RiskRatio(; r1 = t, r2 = sd), r2 = Variance()),
                     NonOptimisationRiskRatio(; r1 = [ConditionalValueatRisk(), t],
                                              sca1 = MaximumScalariser(), r2 = t),
                     MeanReturnRiskRatio(; rk = t),
                     MeanReturnRiskRatio(; rk = [ConditionalValueatRisk(), t]),
                     ExpectedReturnRiskRatio(; rk = t),
                     RiskTrackingRiskMeasure(; tr = WeightsTracking(; w = wb, fixed = true),
                                             r = RiskRatio(; r1 = t, r2 = sd)))
        @testset "The data benchmark" begin
            for (r, rs) in zip(ratios(td), ratios(ts))
                @test PO.holds_data_benchmark(r)
                @test !PO.holds_data_benchmark(rs)
                # A composite with no data benchmark, and a reader with no rows, give the
                # composite itself.
                @test PO.bind_data_benchmark(rs, rdv) === rs
                @test PO.bind_data_benchmark(r, nothing) === r
                # A second bind replaces the first one.
                br = PO.bind_data_benchmark(PO.bind_data_benchmark(r, rdm), rdv)
                prv = prior(EmpiricalPrior(), rdv)
                @test expected_risk(br, _w607, prv) == expected_risk(rs, _w607, prv)
            end
            # The value level binds the rows. A vector benchmark is the series, and a matrix
            # gives the series of the benchmarks of the assets.
            for (r, rs) in zip((MeanReturnRiskRatio(; rk = td),
                                NonOptimisationRiskRatio(; r1 = MeanReturn(), r2 = [td, td])),
                               (MeanReturnRiskRatio(; rk = ts),
                                NonOptimisationRiskRatio(; r1 = MeanReturn(), r2 = [ts, ts])))
                @test expected_risk(r, _w607, rdv) == expected_risk(rs, _w607, rdv)
                @test expected_risk(r, _w607, rdm) ==
                      expected_risk(PO.bind_data_benchmark(r, rdm), _w607, X)
                @test expected_risk(r, _w607, rdm) != expected_risk(r, _w607, rdv)
            end
            @test_throws ArgumentError expected_risk(MeanReturnRiskRatio(; rk = td), _w607,
                                                     ReturnsResult(; nx = nx, X = X))
            # The hierarchical heads read the bound ratio.
            for mk in (r -> HierarchicalRiskParity(; r = r),
                       r -> HierarchicalEqualRiskContribution(; ri = r, ro = r))
                wd = optimise(mk(ratios(td)[1]), rdv).w
                @test wd == optimise(mk(ratios(ts)[1]), rdv).w
                @test !isapprox(wd, optimise(mk(Variance()), rdv).w; rtol = 1e-2)
                @test isa(optimise(mk(ratios(td)[1]), rdm).retcode, OptimisationSuccess)
            end
            # A matrix benchmark follows the assets that are investable.
            am = trues(T, N)
            am[:, N] .= false
            Xn = copy(X)
            Xn[.!am] .= NaN
            k = 1:(N - 1)
            rdn = ReturnsResult(; nx = nx, X = Xn, nb = nx, B = Bm,
                                pnl = AssetPanel(; amsk = am, emsk = copy(am)))
            rdk = ReturnsResult(; nx = nx[k], X = X[:, k], nb = nx[k], B = Bm[:, k])
            wn = optimise(HierarchicalRiskParity(; r = ratios(td)[1]), rdn).w
            @test iszero(wn[N])
            @test wn[k] ≈ optimise(HierarchicalRiskParity(; r = ratios(td)[1]), rdk).w
        end
        @testset "The predicate of the bind follows the types, and costs nothing" begin
            for r in (Variance(), VarianceSkewKurtosis(), ConditionalValueatRisk(),
                      LowOrderMoment(; mu = ones(N)), RiskRatio(), MeanReturnRiskRatio(),
                      ExpectedReturnRiskRatio(), NonOptimisationRiskRatio(),
                      TrackingError(; tr = WeightsTracking(; w = wb), err = 0.01),
                      RiskTrackingError(; tr = WeightsTracking(; w = wb), r = Variance(),
                                        err = 0.01), wb, nothing)
                @test !PO.holds_data_benchmark(r)
                @test PO.bind_data_benchmark(r, rdv) === r
            end
            @test PO.holds_data_benchmark(RiskTrackingError(;
                                                            tr = WeightsTracking(; w = wb),
                                                            r = td, err = 0.01))
            @test PO.holds_data_benchmark([TrackingError(; tr = DataBenchmarkTracking(),
                                                         err = 0.01)])
            # A vector that holds no data benchmark comes back with no copy.
            vm = [Variance(), ConditionalValueatRisk(), Range()]
            bytes(v, rd) = @allocated PO.bind_data_benchmark(v, rd)
            PO.bind_data_benchmark(vm, rdv)
            bytes(vm, rdv)
            @test PO.bind_data_benchmark(vm, rdv) === vm
            @test iszero(bytes(vm, rdv))
            # A ratio whose side is a mixed vector infers the type of its bind, so it comes back
            # with no allocation, and a data benchmark on that side keeps the type of the ratio.
            nm = NonOptimisationRiskRatio(; r1 = vm, r2 = Variance())
            @test (@inferred PO.bind_data_benchmark(nm, rdv)) === nm
            bytes(nm, rdv)
            @test iszero(bytes(nm, rdv))
            nd = NonOptimisationRiskRatio(; r1 = [Variance(), td, Range()], r2 = Variance())
            bd = @inferred PO.bind_data_benchmark(nd, rdv)
            @test typeof(bd) == typeof(nd)
            @test bd.r1[2].tr.B == rdv.B
            # A side of one struct whose elements differ in a type parameter has a `UnionAll`
            # element type, and a ratio keeps it with no copy, because each rebuild would pay
            # the copy again (#2407). A caller who narrows the side with `concrete_typed_array`
            # gets a bind that infers, and a side with no data benchmark costs nothing (#2386).
            tw = TrackingRiskMeasure(; tr = WeightsTracking(; w = wb))
            sides(r) = isa(r, NonOptimisationRiskRatio) ? (r.r1, r.r2) : (r.rk,)
            ratios_of(side) = (NonOptimisationRiskRatio(; r1 = side, r2 = side),
                               MeanReturnRiskRatio(; rk = side),
                               ExpectedReturnRiskRatio(; rk = side))
            for (side, held) in
                (([Variance(), Variance(; sigma = cov(X))], false), ([tw, ts], false),
                 ([NonOptimisationRiskRatio(; r1 = Variance(), r2 = Range()),
                   NonOptimisationRiskRatio(; r1 = sd, r2 = Range())], false),
                 (Union{Variance, Range}[Variance(), Variance(; sigma = cov(X)), Range()],
                  false), ([tw, td], true))
                narrow = concrete_typed_array(side)
                @test isa(eltype(narrow), Union)
                for (r, rn) in zip(ratios_of(side), ratios_of(narrow))
                    @test all(s -> s === side, sides(r))
                    @test all(s -> s === narrow, sides(rn))
                    @test PO.holds_data_benchmark(r) == PO.holds_data_benchmark(rn) == held
                    if held
                        for br in (PO.bind_data_benchmark(r, rdv),
                                   PO.bind_data_benchmark(rn, rdv))
                            @test all(s -> s[2].tr.B === rdv.B && s[1] === tw, sides(br))
                        end
                    else
                        @test PO.bind_data_benchmark(r, rdv) === r
                        @test (@inferred PO.bind_data_benchmark(rn, rdv)) === rn
                        bytes(rn, rdv)
                        @test iszero(bytes(rn, rdv))
                    end
                end
            end
            # A side whose element type is abstract, concrete or a `Union` of concrete types
            # keeps its vector too.
            @test NonOptimisationRiskRatio(; r1 = vm).r1 === vm
            vc = [Variance(), Variance()]
            @test MeanReturnRiskRatio(; rk = vc).rk === vc
            vu = Union{typeof(Variance()), typeof(Range())}[Variance(), Range()]
            @test ExpectedReturnRiskRatio(; rk = vu).rk === vu
            # A side whose elements differ only in a part that the bind does not read, such as
            # the `w` of `ConditionalValueatRisk`, has a `UnionAll` element type too, but the
            # types answer the predicate, so its bind costs nothing with no narrowing.
            vw = [ConditionalValueatRisk(),
                  ConditionalValueatRisk(; w = eweights(1:T, 0.1))]
            @test isa(eltype(vw), UnionAll)
            for r in ratios_of(vw)
                @test (@inferred PO.bind_data_benchmark(r, rdv)) === r
                bytes(r, rdv)
                @test iszero(bytes(r, rdv))
            end
            # A view of the assets gives a narrowed side back with the `UnionAll` element
            # type, so its bind pays again, as the warnings of the three ratios state. A
            # change that keeps the narrow type fails here, and removes those sentences.
            vn = concrete_typed_array([Variance(), Variance(; sigma = cov(X))])
            rnv = PO.port_opt_view(NonOptimisationRiskRatio(; r1 = vn, r2 = Range()),
                                   1:(N - 1), X)
            @test isa(eltype(rnv.r1), UnionAll)
        end
        @testset "The previous weights" begin
            tn = TurnoverRiskMeasure(; w = wb)
            tf = TurnoverRiskMeasure(; w = wb, fixed = true)
            for f in ((a, b) -> RiskRatio(; r1 = a, r2 = b),
                      (a, b) -> NonOptimisationRiskRatio(; r1 = a, r2 = b),
                      (a, b) -> NonOptimisationRiskRatio(; r1 = [a, Variance()], r2 = [b]))
                @test PO.needs_previous_weights(f(tn, tf))
                @test PO.needs_previous_weights(f(tf, tn))
                @test !PO.needs_previous_weights(f(tf, tf))
            end
            @test PO.needs_previous_weights(HierarchicalRiskParity(;
                                                                   r = RiskRatio(; r1 = tn,
                                                                                 r2 = sd)))
        end
        @testset "The view of the assets" begin
            i = [1, 3]
            tw = TrackingRiskMeasure(; tr = WeightsTracking(; w = wb))
            vw(r) = PO.port_opt_view(r, i, X)
            @test vw(RiskRatio(; r1 = tw, r2 = sd)).r1.tr.w == wb[i]
            @test vw(RiskRatio(; r1 = sd, r2 = tw)).r2.tr.w == wb[i]
            @test vw(NonOptimisationRiskRatio(; r1 = [sd, tw], r2 = tw)).r1[2].tr.w == wb[i]
            @test vw(MeanReturnRiskRatio(; rk = tw)).rk.tr.w == wb[i]
            mu = collect(1.0:N)
            rt = ArithmeticReturn(; mu = mu)
            ve = vw(ExpectedReturnRiskRatio(; rt = rt, rk = [tw]))
            @test ve.rt.mu == mu[i]
            @test ve.rk[1].tr.w == wb[i]
            @test vw(ExpectedReturn(; rt = rt)).rt.mu == mu[i]
            @test vw(RiskRatio()) === RiskRatio()
            # A head cuts the sides of the ratio to the assets that are investable.
            am = trues(T, N)
            am[:, N] .= false
            Xn = copy(X)
            Xn[.!am] .= NaN
            k = 1:(N - 1)
            rdn = ReturnsResult(; nx = nx, X = Xn,
                                pnl = AssetPanel(; amsk = am, emsk = copy(am)))
            rdk = ReturnsResult(; nx = nx[k], X = X[:, k])
            S = cov(X)
            for (r, rk) in (((RiskRatio(; r1 = Variance(; sigma = S), r2 = sd)),
                             (RiskRatio(; r1 = Variance(; sigma = S[k, k]), r2 = sd))),
                            ((RiskRatio(; r1 = tw, r2 = Variance())),
                             (RiskRatio(;
                                        r1 = TrackingRiskMeasure(; tr = WeightsTracking(; w = wb[k])),
                                        r2 = Variance()))))
                wn = optimise(HierarchicalRiskParity(; r = r), rdn).w
                @test iszero(wn[N])
                @test wn[k] ≈ optimise(HierarchicalRiskParity(; r = rk), rdk).w
            end
        end
        @testset "The readers" begin
            un = DeltaUncertaintySet(; pe = EmpiricalPrior())
            ux = DeltaUncertaintySet(; pe = EmpiricalPrior(; x_src = ExcessSource()))
            usv, usx = UncertaintySetVariance(; ucs = un),
                       UncertaintySetVariance(; ucs = ux)
            fr(r) = PO.reader_frames(r, "r", false)
            @test fr(RiskRatio(; r1 = usv, r2 = Variance())).raw == ["r.r1.ucs.pe"]
            @test fr(RiskRatio(; r1 = Variance(), r2 = usv)).raw == ["r.r2.ucs.pe"]
            @test fr(NonOptimisationRiskRatio(; r1 = [sd, usv], r2 = usv)).raw ==
                  ["r.r1[2].ucs.pe", "r.r2.ucs.pe"]
            @test fr(RiskRatio(; r1 = usx, r2 = Variance())).excess
            for r in (RiskRatio(), NonOptimisationRiskRatio(; r1 = [sd, Variance()]),
                      RiskRatio(; r1 = td, r2 = sd))
                @test !fr(r).excess && isempty(fr(r).raw)
            end
            @test PO.holds_reader([sd, usv], false)
            @test !PO.holds_reader([sd, Variance()], false)
            @test !PO.holds_reader([0.5, 0.5], false)
            # A composite with no reader builds no path, so its walk costs what the walk of a
            # single measure costs. The answer is stored in `sink`, so each walk pays for the
            # empty answer it returns. Without the store, the compiler drops that answer from
            # a walk that it inlines, but not from a method that a coverage run instruments:
            # under `--code-coverage=@src/16_RiskMeasures` the ratio paid 32 bytes and the
            # single measure 0 (#2488).
            sink = Ref{Any}()
            frb(r) = @allocated sink[] = PO.reader_frames(r, "r", false)
            frb(Variance())
            for r in (RiskRatio(), MeanReturnRiskRatio())
                frb(r)
                @test frb(r) == frb(Variance())
            end
            # The head names the reader that its warning missed.
            pex = EmpiricalPrior(; x_src = ExcessSource())
            @test_logs (:warn, r"r\.r1\.ucs\.pe") HierarchicalRiskParity(;
                                                                         r = RiskRatio(;
                                                                                       r1 = usv,
                                                                                       r2 = sd),
                                                                         opt = HierarchicalOptimiser(;
                                                                                                     pe = pex))
        end
    end

    @testset "EqualRisk splits every cluster evenly" begin
        @test EqualRisk()([0.5, 0.3, 0.2, 0.0]) === 0.25
        @test EqualRisk()(Float32[0.6, 0.4]) === 0.5f0
        @test EqualRisk()(Rational{Int}[1, 2, 3]) === 1 // 3
        @test EqualRisk()([1, 2, 3, 4]) === 0.25
        @test expected_risk(EqualRisk(), _w607, _pr607) == 0.2
        hrp = Dict(4 => fill(0.25, 4), 5 => [0.25, 0.25, 0.125, 0.125, 0.25],
                   6 => [0.25, 0.125, 0.25, 0.125, 0.125, 0.125])
        for N in (4, 5, 6)
            pr = prior(EmpiricalPrior(), randn(StableRNG(11), 300, N) * 0.01)
            opt = HierarchicalOptimiser(; pe = pr)
            @test optimise(HierarchicalRiskParity(; r = EqualRisk(), opt = opt)).w ≈ hrp[N]
            w = optimise(HierarchicalEqualRiskContribution(; ri = EqualRisk(),
                                                           ro = EqualRisk(), opt = opt)).w
            @test sum(w) ≈ 1
            # Each cluster splits evenly, and its assets share its weight equally.
            @test all(v -> any(c -> isapprox(v, c; atol = 1e-12),
                               (1 / 2, 1 / 4, 1 / 6, 1 / 8)), w)
        end
    end

    @testset "The degree of homogeneity of each measure" begin
        hd = PO.homogeneity_degree
        @test hd(ConditionalValueatRisk()) == 1
        @test hd(StandardDeviation()) == 1
        @test hd(NoRisk()) == 1
        @test hd(Variance()) == 2
        @test hd(Kurtosis(; alg = SOCRiskExpression())) == 2
        @test hd(LowOrderMoment(; alg = EvenMoment(; p = 3))) == 2
        @test hd(ThirdCentralMoment()) == 3
        @test hd(Skewness()) == 3
        @test hd(HighOrderMoment(; alg = ThirdLowerMoment())) == 3
        @test hd(HighOrderMoment(; alg = FourthMoment())) == 4
        @test hd(Kurtosis(; alg = QuadraticRiskExpression())) == 4
        @test hd(EqualRisk()) == 0
        @test hd(ThirdCentralMoment(; ve = SimpleVariance())) == 0
        # A variance estimator in `ve` moves the measure out of the cubed and the fourth power
        # unions, whose `alg` it shares, and into the scale-free union.
        sv = SimpleVariance(; me = nothing)
        @test hd(HighOrderMoment(; alg = FourthMoment(), ve = sv)) == 0
        @test hd(HighOrderMoment(; alg = FourthMoment(; alg = SemiMoment()), ve = sv)) == 0
        @test hd(HighOrderMoment(; alg = ThirdLowerMoment(), ve = sv)) == 0
        @test hd(RiskRatio()) == 1
        @test hd(RiskRatio(; r1 = StandardDeviation())) == 0
        @test hd(RiskRatio(; r1 = Kurtosis(; alg = QuadraticRiskExpression()))) == 3
        @test hd(NonOptimisationRiskRatio(; r1 = ConditionalValueatRisk(), r2 = Variance())) ==
              -1
        @test hd(NonOptimisationRiskRatio(; r1 = [Variance(), Variance()])) == 1
        @test isnothing(hd(NonOptimisationRiskRatio(;
                                                    r1 = [Variance(), StandardDeviation()])))
        @test isnothing(hd(NonOptimisationRiskRatio(; r1 = [Variance(), Variance()],
                                                    sca1 = LogSumExpScalariser())))
        @test hd(MeanReturnRiskRatio()) == 0
        @test isnothing(hd(MeanReturnRiskRatio(; rf = 0.01)))
        @test isnothing(hd(VarianceSkewKurtosis()))
        @test PO.adjust_risk_contribution(Variance(), 1 // 2) === 1 // 4
        @test PO.adjust_risk_contribution(ThirdCentralMoment(), 0.75) == 0.25
        @test PO.adjust_risk_contribution(EqualRisk(), 0.5) === 0.5
        @test PO.adjust_risk_contribution(VarianceSkewKurtosis(), 0.5) === 0.5
        @test PO.adjust_risk_contribution(NonOptimisationRiskRatio(;
                                                                   r1 = ConditionalValueatRisk(),
                                                                   r2 = Variance()),
                                          0.5) === -0.5
    end

    @testset "The contributions sum to the risk of a homogeneous measure" begin
        # By hand: the variance has the contributions `w .* (Σ * w)`.
        S = _pr607.sigma
        @test risk_contribution(Variance(), _w607, _pr607) ≈ _w607 .* (S * _w607)
        prh = prior(HighOrderPriorEstimator(), _X607)
        for r in (Variance(), StandardDeviation(), ConditionalValueatRisk(),
                  ThirdCentralMoment(), Skewness(), HighOrderMoment(; alg = FourthMoment()),
                  Kurtosis(; alg = SOCRiskExpression()),
                  Kurtosis(; alg = QuadraticRiskExpression()),
                  LowOrderMoment(; alg = EvenMoment(; p = 3)),
                  NegativeSkewness(; alg = QuadraticRiskExpression()),
                  RiskRatio(; r1 = Kurtosis(; alg = QuadraticRiskExpression())),
                  NonOptimisationRiskRatio(; r1 = ConditionalValueatRisk(), r2 = Variance()),
                  VarianceSkewKurtosis(), [Variance(), VarianceSkewKurtosis()])
            rr = factory(r, prh)
            @test sum(risk_contribution(rr, _w607, prh)) ≈ expected_risk(rr, _w607, prh) rtol = 1e-6
        end
        # The skewness term of the composite has degree 3, by hand.
        v, s, k = PO.variance_skew_kurtosis_terms(factory(VarianceSkewKurtosis(), prh),
                                                  _w607)
        @test v ≈ dot(_w607, prh.sigma, _w607)
        @test s ≈ dot(_w607, prh.sk, kron(_w607, _w607))
        @test k ≈ dot(kron(_w607, _w607), prh.kt, kron(_w607, _w607))
        # The contributions of a measure of degree 0 sum to zero, and not to its risk. Each
        # one is not zero, except for EqualRisk, whose risk does not read the weights.
        for r in (ThirdCentralMoment(; ve = SimpleVariance()),
                  RiskRatio(; r1 = StandardDeviation()),
                  HighOrderMoment(; alg = FourthMoment(), ve = SimpleVariance(; me = nothing)))
            rr = factory(r, prh)
            rc = risk_contribution(rr, _w607, prh)
            @test !iszero(expected_risk(rr, _w607, prh))
            @test abs(sum(rc)) < 1e-8
            @test maximum(abs, rc) > 1e-3
        end
        @test iszero(risk_contribution(EqualRisk(), _w607, prh))
    end

    @testset "A measure with a fixed target has no degree" begin
        # `|x - c|` with a fixed `c ≠ 0` is not homogeneous in `w` (#1909). Each pair names a
        # measure and its degree. The loop checks the degree by its definition,
        # `R(c w) = c^d R(w)` at `c = 2` and `c = 3`. A measure with no degree fails the
        # definition for every `d`.
        hd = PO.homogeneity_degree
        w0 = fill(0.2, 5)
        mu = vec(mean(_X607; dims = 1))
        prh = prior(HighOrderPriorEstimator(), _X607)
        sv = SimpleVariance(; me = nothing)
        cases = [LowOrderMoment(; mu = 0.01) => nothing, LowOrderMoment(; mu = 0.0) => 1,
                 LowOrderMoment(; mu = mu) => 1,
                 LowOrderMoment(; mu = VectorScalar(; v = mu, s = 0.01)) => nothing,
                 LowOrderMoment(; mu = VectorScalar(; v = mu, s = 0.0)) => 1,
                 LowOrderMoment(; mu = 0.01, alg = SecondMoment()) => nothing,
                 LowOrderMoment(; mu = 0.01, alg = EvenMoment(; p = 3)) => nothing,
                 HighOrderMoment(; mu = 0.01) => nothing,
                 HighOrderMoment(; mu = 0.01, alg = FourthMoment()) => nothing,
                 HighOrderMoment(; mu = 0.01, ve = sv) => nothing,
                 HighOrderMoment(; mu = mu, alg = FourthMoment()) => 4,
                 ThirdCentralMoment(; mu = 0.01) => nothing,
                 ThirdCentralMoment(; mu = 0.01, ve = SimpleVariance()) => nothing,
                 ThirdCentralMoment(; mu = mu) => 3,
                 MedianAbsoluteDeviation(; mu = 0.01) => nothing,
                 MedianAbsoluteDeviation(; mu = mu) => 1, MedianAbsoluteDeviation() => 1,
                 TrackingRiskMeasure(; tr = WeightsTracking(; w = w0)) => nothing,
                 TrackingRiskMeasure(; tr = WeightsTracking(; w = w0),
                                     alg = SquaredL2Norm()) => nothing,
                 TrackingRiskMeasure(; tr = WeightsTracking(; w = zeros(5)),
                                     alg = SquaredL2Norm()) => 2,
                 TrackingRiskMeasure(; tr = ReturnsTracking(; w = _X607 * w0)) => nothing,
                 TrackingRiskMeasure(; tr = ReturnsTracking(; w = zeros(200))) => 1,
                 TrackingRiskMeasure(; tr = DataBenchmarkTracking(; B = _X607 * w0)) =>
                     nothing,
                 # A matrix benchmark gives the series `B * w`, which scales with `w`.
                 TrackingRiskMeasure(; tr = DataBenchmarkTracking(; B = 0.5 * _X607)) => 1,
                 RiskTrackingRiskMeasure(; tr = WeightsTracking(; w = w0)) => nothing,
                 # With zero benchmark weights, the measure tracks its inner measure.
                 RiskTrackingRiskMeasure(; tr = WeightsTracking(; w = zeros(5))) => 2,
                 RiskTrackingRiskMeasure(; tr = WeightsTracking(; w = zeros(5)),
                                         r = ConditionalValueatRisk(),
                                         alg = DependentVariableTracking()) => 1,
                 TurnoverRiskMeasure(; w = w0) => nothing,
                 TurnoverRiskMeasure(; w = zeros(5)) => 1,
                 # A relative drawdown compounds the returns.
                 RelativeMaximumDrawdown() => nothing, RelativeAverageDrawdown() => nothing,
                 RelativeConditionalDrawdownatRisk() => nothing,
                 RelativeDrawdownatRisk() => nothing, RelativeUlcerIndex() => nothing,
                 MaximumDrawdown() => 1, ExpectedReturn() => 1,
                 ExpectedReturn(; rt = LogarithmicReturn()) => nothing,
                 ExpectedReturn(; rt = [ArithmeticReturn(), LogarithmicReturn()]) =>
                     nothing, ExpectedReturnRiskRatio() => -1,
                 ExpectedReturnRiskRatio(; rk = StandardDeviation()) => 0,
                 ExpectedReturnRiskRatio(; rf = 0.01) => nothing,
                 ExpectedReturnRiskRatio(; rt = LogarithmicReturn()) => nothing,
                 NonOptimisationRiskRatio(;
                                          r1 = Kurtosis(; alg = QuadraticRiskExpression()),
                                          r2 = TurnoverRiskMeasure(; w = w0)) => nothing]
        for (r, d) in cases
            rr = factory(r, prh)
            @test isequal(hd(r), d)
            @test isequal(hd(rr), d)
            r1 = expected_risk(rr, _w607, prh)
            q2 = expected_risk(rr, 2 * _w607, prh) / r1
            q3 = expected_risk(rr, 3 * _w607, prh) / r1
            if isnothing(d)
                d2 = log(abs(q2)) / log(2)
                d3 = log(abs(q3)) / log(3)
                @test !(isapprox(d2, d3; atol = 1e-6) &&
                        isapprox(d2, round(d2); atol = 1e-6))
            else
                @test q2 ≈ 2.0^d rtol = 1e-6
                @test q3 ≈ 3.0^d rtol = 1e-6
            end
        end
        # The solver measures of the relative drawdowns need no evaluation for their degree.
        for r in (RelativeEntropicDrawdownatRisk(), RelativePowerNormDrawdownatRisk(),
                  RelativeRelativisticDrawdownatRisk())
            @test isnothing(hd(r))
        end
        # An unbound data benchmark has no known target, so it claims no degree.
        @test PO.has_fixed_target(DataBenchmarkTracking())
        @test !PO.has_fixed_target(DataBenchmarkTracking(; B = zeros(200)))
        @test !PO.has_fixed_target(MeanCentering())
        # A ratio with no degree gives the plain marginal contributions. The old degree
        # `4 - 1 = 3` divided them by 3.
        r = factory(NonOptimisationRiskRatio(;
                                             r1 = Kurtosis(;
                                                           alg = QuadraticRiskExpression()),
                                             r2 = TurnoverRiskMeasure(; w = w0)), prh)
        rc = risk_contribution(r, _w607, prh)
        @test rc ≈ _w607 .* risk_gradient(r, _w607, prh) rtol = 1e-6
        @test sum(rc) ≈ dot(_w607, risk_gradient(r, _w607, prh)) rtol = 1e-6
    end

    @testset "A fee that does not scale with the weights takes the degree" begin
        # A fixed fee, a turnover fee against weights that are not zero, and a liquidation
        # charge move the net returns by an amount that does not scale with `w` (#1910). A
        # fee that every period pays cancels from a measure that a constant shift does not
        # change. A one-off fee on the first observation cancels from no measure. Each
        # triple names a measure, a fee and the degree. The loop checks the degree by its
        # definition, and checks the contributions against the risk or the gradient.
        hd = PO.homogeneity_degree
        w0 = fill(0.2, 5)
        mu = vec(mean(_X607; dims = 1))
        prh = prior(HighOrderPriorEstimator(), _X607)
        tn = Fees(; tn = Turnover(; w = w0, val = 0.001))
        tn0 = Fees(; tn = Turnover(; w = zeros(5), val = 0.001))
        fl = Fees(; fl = 0.0001)
        fla = Fees(; fl = 0.0001, fa = AmortisedFees())
        l = Fees(; l = fill(0.001, 5))
        m2 = LowOrderMoment(; alg = SecondMoment())
        m20 = LowOrderMoment(; alg = SecondMoment(), mu = 0.0)
        cases = [(m2, tn, 2), (m2, fla, 2), (m2, fl, nothing), (m20, tn, nothing),
                 (m20, fla, nothing), (m20, l, 2), (m20, tn0, 2),
                 (LowOrderMoment(; alg = SecondMoment(), mu = mu), tn, 2),
                 (ThirdCentralMoment(), tn, 3), (ThirdCentralMoment(), fl, nothing),
                 (HighOrderMoment(; alg = FourthMoment()), tn, 4),
                 (BrownianDistanceVariance(), tn, 2),
                 (BrownianDistanceVariance(), fl, nothing), (Variance(), fl, 2),
                 (Variance(), tn, 2), (ConditionalValueatRisk(), tn, nothing),
                 (ConditionalValueatRisk(), tn0, 1), (MaximumDrawdown(), tn, nothing),
                 (TrackingRiskMeasure(; tr = WeightsTracking(; w = zeros(5)),
                                      alg = SquaredL2Norm()), tn, nothing),
                 (RiskTrackingRiskMeasure(; tr = WeightsTracking(; w = zeros(5)), r = m2),
                  tn, 2),
                 (RiskTrackingRiskMeasure(; tr = WeightsTracking(; w = zeros(5)), r = m2),
                  fl, nothing),
                 (RiskRatio(; r1 = ConditionalValueatRisk(), r2 = Variance()), tn, nothing),
                 (RiskRatio(; r1 = ConditionalValueatRiskRange(), r2 = Variance()), tn, -1),
                 (OrderedWeightsArray(; w = owa_gmd(200)), tn, 1),
                 (OrderedWeightsArray(; w = owa_cvar(200, 0.05)), tn, nothing),
                 (RiskRatio(; r1 = OrderedWeightsArray(), r2 = Variance()), tn, -1),
                 (RiskRatio(; r1 = OrderedWeightsArrayRange(), r2 = Variance()), tn, -1),
                 (RiskRatio(;
                            r1 = OrderedWeightsArray(;
                                                     w = OrderedWeightsArrayConditionalValueatRisk()),
                            r2 = Variance()), tn, nothing), (ExpectedReturn(), fl, nothing),
                 (ExpectedReturn(;
                                 rt = ArithmeticReturn(;
                                                       settings = JuMPReturnsSettings(;
                                                                                      fee = false))),
                  fl, 1)]
        T = size(_X607, 1)
        for (r, f, d) in cases
            rr = factory(r, prh)
            @test isequal(hd(r, f, T), d)
            @test isequal(hd(rr, f, T), d)
            r1 = expected_risk(rr, _w607, prh, f)
            q2 = expected_risk(rr, 2 * _w607, prh, f) / r1
            q3 = expected_risk(rr, 3 * _w607, prh, f) / r1
            if isnothing(d)
                d2 = log(abs(q2)) / log(2)
                d3 = log(abs(q3)) / log(3)
                @test !(isapprox(d2, d3; atol = 1e-6) &&
                        isapprox(d2, round(d2); atol = 1e-6))
            else
                @test q2 ≈ 2.0^d rtol = 1e-6
                @test q3 ≈ 3.0^d rtol = 1e-6
            end
        end
        # A measure with a degree under the fee decomposes its risk. A measure with none
        # gives the plain marginal contributions, which the old degree 2 divided by 2.
        for (r, f) in ((m2, tn), (m2, fla), (ThirdCentralMoment(), tn),
                       (RiskRatio(; r1 = ConditionalValueatRiskRange(), r2 = Variance()), tn))
            rr = factory(r, prh)
            @test sum(risk_contribution(rr, _w607, prh, f)) ≈
                  expected_risk(rr, _w607, prh, f) rtol = 1e-6
        end
        # An OWA measure sorts the returns, so its finite difference misses by 1.2e-6 here.
        # With no degree, the sum is minus the risk.
        rr = factory(RiskRatio(; r1 = OrderedWeightsArray(), r2 = Variance()), prh)
        @test sum(risk_contribution(rr, _w607, prh, tn)) ≈ expected_risk(rr, _w607, prh, tn) rtol = 1e-5
        for (r, f) in ((m2, fl), (m20, tn),
                       (RiskRatio(; r1 = ConditionalValueatRisk(), r2 = Variance()), tn))
            rr = factory(r, prh)
            g = risk_gradient(rr, _w607, prh, f)
            rc = risk_contribution(rr, _w607, prh, f)
            @test rc ≈ _w607 .* g rtol = 1e-6
            @test sum(rc) ≈ dot(_w607, g) rtol = 1e-6
        end
        # A liquidation charge does not read the weights, so it falls on each period.
        lq = Fees(; lq = Turnover(; w = [0.25], val = 0.01))
        @test PO.has_fixed_fee(lq, false)
        @test !PO.has_fixed_fee(lq, true)
        @test PO.has_fixed_fee(Fees(; flq = Turnover(; w = [0.25], val = 0.01)), true)
        @test !PO.has_fixed_fee(Fees(; tn = Turnover(; w = w0, val = 0.0)), false)
        @test !PO.has_fixed_fee(nothing, false)
        for f in (owa_gmd, owa_rg, owa_cvarrg, owa_tgrg, owa_l_moment), t in (20, 57, 200)
            @test PO.sums_to_zero(PO.resolve_owa_weights(f, t))
        end
        @test !PO.sums_to_zero(PO.resolve_owa_weights(owa_wr, T))
        @test PO.cancels_constant_fee(OrderedWeightsArray(), T)
        @test !PO.cancels_constant_fee(OrderedWeightsArray(;
                                                           w = OrderedWeightsArrayConditionalValueatRisk()),
                                       T)
        @test PO.cancels_constant_fee(OrderedWeightsArrayRange(; w1 = owa_tg(200)))
        @test PO.cancels_constant_fee(OrderedWeightsArrayRange(;
                                                               w1 = OrderedWeightsArrayTailGini()),
                                      T)
        # `owa_tg` and `owa_wr` both sum to -1, so their range does not move. Without `T`,
        # the sum of a builder is not known.
        @test PO.cancels_constant_fee(OrderedWeightsArrayRange(; w1 = owa_tg, w2 = owa_wr),
                                      T)
        @test !PO.cancels_constant_fee(OrderedWeightsArrayRange(; w1 = owa_tg,
                                                                w2 = owa_gmd), T)
        @test !PO.cancels_constant_fee(OrderedWeightsArrayRange())
        @test PO.cancels_constant_fee(GenericValueatRiskRange())
        @test !PO.reads_fees(ValueatRisk(; alg = DistributionValueatRisk()))
        @test !PO.reads_fees(VarianceSkewKurtosis())
        # A range reads the fees when one of its tails does.
        dvar = ValueatRisk(; alg = DistributionValueatRisk())
        cvar = ConditionalValueatRisk()
        @test PO.reads_fees(GenericValueatRiskRange(; loss = cvar, gain = cvar))
        @test PO.reads_fees(GenericValueatRiskRange(; loss = dvar, gain = cvar))
        @test PO.reads_fees(GenericValueatRiskRange(; loss = cvar, gain = dvar))
        @test !PO.reads_fees(GenericValueatRiskRange(; loss = dvar, gain = dvar))
        @test PO.sums_to_zero([1 // 2, -1 // 2])
        @test !PO.sums_to_zero([1 // 2, -1 // 3])
    end

    @testset "An OWA weight builder sums at the observation count of the data" begin
        # The sum of the weights of a builder can change with `T`, so `adjusted_risk` passes
        # the row count of the returns to the degree (#1911). A user closure whose weights sum
        # to zero keeps degree -1 on a side of a ratio under a fixed periodic fee, and its
        # contributions sum to the risk. `LinearMoment` at `k = 3` sums to 0.00332 at `T` =
        # 200, so the fee does not cancel, and the ratio has no degree.
        hd = PO.homogeneity_degree
        T = size(_X607, 1)
        prh = prior(HighOrderPriorEstimator(), _X607)
        tn = Fees(; tn = Turnover(; w = fill(0.2, 5), val = 0.001))
        rr = factory(RiskRatio(; r1 = OrderedWeightsArray(; w = t -> owa_gmd(t)),
                               r2 = Variance()), prh)
        @test isnothing(hd(rr, tn))
        @test hd(rr, tn, T) == -1
        @test sum(risk_contribution(rr, _w607, prh, tn)) ≈ expected_risk(rr, _w607, prh, tn) rtol = 1e-5
        @test PO.cancels_constant_fee(OrderedWeightsArray(; w = LinearMoment()), T)
        lm3 = OrderedWeightsArray(; w = LinearMoment(; k = 3))
        @test !PO.cancels_constant_fee(lm3, T)
        rr = factory(RiskRatio(; r1 = lm3, r2 = Variance()), prh)
        @test isnothing(hd(rr, tn, T))
        g = risk_gradient(rr, _w607, prh, tn)
        @test risk_contribution(rr, _w607, prh, tn) ≈ _w607 .* g rtol = 1e-6
        # A range of two builders reads both tails at `T`, so a vector tail and a builder
        # tail with the same sum cancel.
        @test PO.cancels_constant_fee(OrderedWeightsArrayRange(; w1 = owa_tg(T),
                                                               w2 = t -> reverse(owa_tg(t))),
                                      T)
    end

    @testset "A measure that reads the expected returns of a prior takes the risk path" begin
        # `risk_contribution`, `risk_gradient` and each composite raised the `ArgumentError`
        # of the default of `risk_input_kind` for `ExpectedReturn` and
        # `ExpectedReturnRiskRatio` (#1917). The `factory` of the risk path fills `mu`, so
        # the resolved measure reads `X`. Each contribution equals `w .* g / d`, with `g` an
        # independent central difference of `expected_risk` on the prior and `d` the degree
        # that `adjusted_risk` divides by.
        prh = prior(HighOrderPriorEstimator(), _X607)
        w = _w607
        T = size(_X607, 1)
        h = 1e-6
        e(i) = (1:5) .== i
        cdiff(r, pr, fe) = [(expected_risk(r, w .+ h .* e(i), pr, fe) -
                             expected_risk(r, w .- h .* e(i), pr, fe)) / (2 * h)
                            for i in 1:5]
        degree(r, fe) = something(PO.homogeneity_degree(factory(r, prh), fe, T), 1)
        tr = WeightsTracking(; w = fill(0.2, 5))
        cv = ConditionalValueatRisk()
        rs = (ExpectedReturn(), ExpectedReturnRiskRatio(; rk = cv),
              NonOptimisationRiskRatio(; r1 = ExpectedReturn(), r2 = cv),
              NonOptimisationRiskRatio(; r1 = [ExpectedReturn(), MeanReturn()], r2 = cv),
              MeanReturnRiskRatio(; rk = ExpectedReturn()),
              RiskTrackingRiskMeasure(; r = ExpectedReturn(), tr = tr),
              ExpectedReturnRiskRatio(; rk = ExpectedReturn()),
              ExpectedReturn(; rt = NoReturn()),
              ExpectedReturn(;
                             rt = [ArithmeticReturn(),
                                   ArithmeticReturn(;
                                                    settings = JuMPReturnsSettings(;
                                                                                   rte = false))]))
        for fe in (nothing, Fees(; l = 0.001)), r in rs
            d = degree(r, fe)
            d = iszero(d) ? 1 : d
            g = cdiff(r, prh, fe)
            @test isapprox(risk_contribution(r, w, prh, fe), w .* g ./ d; atol = 1e-9)
            @test isapprox(risk_gradient(r, w, prh, fe), g; atol = 1e-9)
        end
        # A vector divides each element by its own degree, and both elements have degree 1.
        rv = [ExpectedReturn(), cv]
        @test isapprox(risk_contribution(rv, w, prh), w .* cdiff(rv, prh, nothing);
                       atol = 1e-9)
        # The degree of `ExpectedReturn` is 1, so its contributions sum to its value.
        @test sum(risk_contribution(ExpectedReturn(), w, prh)) ≈ dot(w, prh.mu) rtol = 1e-8
        # The route on `X` and the route on the prior read one ladder, bit for bit.
        for r in (ExpectedReturn(), ExpectedReturnRiskRatio(; rk = cv)),
            fe in (nothing, Fees(; l = 0.001))

            @test expected_risk(factory(r, prh), w, prh.X, fe) ===
                  expected_risk(r, w, prh, fe)
        end
        @test expected_risk(ExpectedReturn(), w, prh) === dot(w, prh.mu)
        @test expected_risk(ExpectedReturnRiskRatio(; rk = cv), w, prh) ===
              expected_ratio(cv, ArithmeticReturn(), w, prh)
        # A population of weight vectors takes the generic route, one value for each.
        w2 = fill(0.2, 5)
        for r in (ExpectedReturn(), ExpectedReturnRiskRatio(; rk = cv))
            @test expected_risk(r, [w, w2], prh) ==
                  [expected_risk(r, w, prh), expected_risk(r, w2, prh)]
        end
        # A bare matrix and a returns result hold no `mu`, and a weight path is one row of
        # weights per observation. Each refusal names its cause.
        rd = ReturnsResult(; nx = ["A$i" for i in 1:5], X = _X607)
        for data in (_X607, rd)
            @test_throws PO.IsNothingError expected_risk(ExpectedReturn(), w, data)
            @test_throws PO.IsNothingError expected_risk(ExpectedReturnRiskRatio(), w, data)
        end
        wp = repeat(transpose(w), T)
        @test occursin("weight path",
                       _msg607(() -> expected_risk(ExpectedReturn(), wp, prh)))
        @test occursin("weight path",
                       _msg607(() -> expected_risk(ExpectedReturnRiskRatio(), wp, prh)))
    end

    @testset "An independent tracking measure with fees decomposes every ratio" begin
        # With fees, the tracking measure with independent variables raised the
        # `ArgumentError` of `risk_input_kind` for `MeanReturnRiskRatio`,
        # `NonOptimisationRiskRatio` and `ExpectedReturnRiskRatio`, in `expected_risk`,
        # `risk_contribution` and `risk_gradient` (#1918). Each ratio now decomposes onto the
        # measures that it wraps, and a vector side scalarises them. `g` is an independent
        # central difference of `expected_risk`. The EVaR side is a solve, so the tolerances of
        # its solver are tight enough that the difference converges at the step `h`.
        prh = prior(HighOrderPriorEstimator(), _X607)
        w = _w607
        T = size(_X607, 1)
        h = 1e-4
        e(i) = (1:5) .== i
        cdiff(r, fe) = [(expected_risk(r, w .+ h .* e(i), prh, fe) -
                         expected_risk(r, w .- h .* e(i), prh, fe)) / (2 * h) for i in 1:5]
        slv = Solver(; solver = Clarabel.Optimizer,
                     check_sol = (; allow_local = true, allow_almost = true),
                     settings = Dict("verbose" => false, "tol_gap_abs" => 1e-12,
                                     "tol_gap_rel" => 1e-12, "tol_feas" => 1e-12,
                                     "max_iter" => 500))
        cv = ConditionalValueatRisk()
        ev = EntropicValueatRisk(; slv = slv)
        tr = WeightsTracking(; w = fill(0.2, 5))
        rs = (MeanReturnRiskRatio(; rk = cv),
              MeanReturnRiskRatio(; rk = [cv, ev], sca = MaximumScalariser(), rf = 1e-4),
              NonOptimisationRiskRatio(; r1 = MeanReturn(), r2 = cv),
              NonOptimisationRiskRatio(; r1 = [MeanReturn(), ExpectedReturn()],
                                       sca1 = MaximumScalariser(), r2 = [ev, cv]),
              ExpectedReturnRiskRatio(; rk = cv),
              ExpectedReturnRiskRatio(; rk = ev, rf = 1e-4))
        for fe in (nothing, Fees(; l = 0.001)), ri in rs
            r = RiskTrackingRiskMeasure(; r = ri, tr = tr)
            d = something(PO.homogeneity_degree(factory(r, prh), fe, T), 1)
            d = iszero(d) ? 1 : d
            g = cdiff(r, fe)
            @test isapprox(risk_gradient(r, w, prh, fe), g; atol = 1e-5)
            @test isapprox(risk_contribution(r, w, prh, fe), w .* g ./ d; atol = 1e-5)
        end
        # The value with fees reads the series of the active weights, net of the fee of `w`.
        fe = Fees(; l = 0.001)
        x = _X607 * (w - tr.w) .- 0.001 * sum(w)
        r = RiskTrackingRiskMeasure(;
                                    r = NonOptimisationRiskRatio(; r1 = MeanReturn(),
                                                                 r2 = cv), tr = tr)
        @test isapprox(expected_risk(r, w, prh, fe), mean(x) / cv(x); rtol = 1e-12)
    end

    @testset "A logarithmic return reads the observation weights of the prior" begin
        # The value twin of a `LogarithmicReturn` read its own `w` alone, and the model, after
        # `factory`, reads `pr.w` when `w` is `nothing`. The two routes of a measure that holds
        # the term now read the weights of the prior (#1917).
        rd = ReturnsResult(; nx = ["A$i" for i in 1:5], X = _X607)
        sets = UniverseSets(; dict = Dict("nx" => rd.nx))
        views = LinearConstraintEstimator(; val = ["A1 == 0.003"])
        pew = prior(EntropyPoolingPrior(; sets = sets, mu_views = views), rd)
        w = _w607
        @test !allequal(pew.w)
        @test expected_return(LogarithmicReturn(), w, pew) ≈ mean(log1p.(_X607 * w), pew.w)
        @test factory(LogarithmicReturn(), pew).w === pew.w
        r = ExpectedReturn(; rt = LogarithmicReturn())
        @test expected_risk(r, w, pew) === expected_risk(factory(r, pew), w, pew.X)
        rr = ExpectedReturnRiskRatio(; rt = LogarithmicReturn(),
                                     rk = ConditionalValueatRisk())
        h = 1e-6
        g = [(expected_risk(rr, w .+ h .* ((1:5) .== i), pew) -
              expected_risk(rr, w .- h .* ((1:5) .== i), pew)) / (2 * h) for i in 1:5]
        @test isapprox(risk_contribution(rr, w, pew), w .* g; atol = 1e-9)
    end
end
