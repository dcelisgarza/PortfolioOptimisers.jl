# A ratio reads a risk that is only the round-off of the returns as zero (#3096). Each expected
# value is the value of the exact arithmetic, where cash has no risk, or the plain quotient.
using PortfolioOptimisers, StatsBase, Statistics, Test, StableRNGs, LinearAlgebra
# A rule of the user that calls every risk round-off, so a ratio that stays finite did not
# receive the rule.
struct EveryRiskRoundOff <: PortfolioOptimisers.AbstractConstantSeriesRule end
function PortfolioOptimisers.round_off_bound(::EveryRiskRoundOff, a::Number, ::Number,
                                             ::Integer)
    return typemax(a)
end
@testset "A ratio at a risk of round-off" begin
    PO = PortfolioOptimisers
    rng = StableRNG(3096)
    # Cash whose returns come from its prices.
    function cash(T, g, n)
        p = T.(100 .* (1 + big(g)) .^ (0:n))
        return p[2:end] ./ p[1:(end - 1)] .- 1
    end
    T = 252
    X = [cash(Float64, 1e-4, T) cash(Float64, 2e-4, T) 1e-4 .+ 1e-2 .* randn(rng, T)]
    pr = prior(HighOrderPriorEstimator(), X)
    ret = ArithmeticReturn()
    w = [1.0, 0, 0]
    second(form) = LowOrderMoment(; moment = SecondMoment(; formulation = form))
    tail(r) = GenericValueatRiskRange(; loss = r, gain = r)
    # A deviation, a square, a third moment and its root, a fourth moment and its root, a range
    # and a composite. No real returns give `main` the infinite ratio of cash.
    risks = (StandardDeviation(), Variance(), LowOrderMoment(),
             LowOrderMoment(; moment = MeanAbsoluteDeviation()),
             second(SOCRiskExpression()), second(QuadraticRiskExpression()),
             LowOrderMoment(; moment = EvenMoment()), HighOrderMoment(),
             HighOrderMoment(; moment = FourthMoment()), Kurtosis(),
             Kurtosis(; formulation = QuadraticRiskExpression()), VarianceSkewKurtosis(),
             BrownianDistanceVariance(), MedianAbsoluteDeviation(),
             MedianAbsoluteDeviation(; normalise = false), Range(), ValueatRiskRange(),
             ConditionalValueatRiskRange(), OrderedWeightsArray(),
             OrderedWeightsArray(; owa = owa_gmd(T)), OrderedWeightsArrayRange(),
             tail(ConditionalValueatRisk()), EntropicValueatRiskRange(),
             RelativisticValueatRiskRange(), PowerNormValueatRiskRange(),
             DistributionallyRobustConditionalValueatRiskRange(; r_a = 0.0, r_b = 0.0))
    @testset "Cash has an infinite ratio under each family of measures" begin
        for r in risks
            rk, rt, rr = expected_risk_ret_ratio(r, ret, w, pr)
            @test rr == Inf
            @test expected_ratio(r, ret, w, pr) == Inf
            # The risk keeps its value.
            @test rk == expected_risk(r, w, pr)
            @test expected_ratio(r, ret, w, pr; rf = 1.5e-4) == -Inf
            # Cash against its own rate is zero over zero.
            @test isnan(expected_ratio(r, ret, w, pr; rf = rt + 1e-17))
            @test expected_sric(r, ret, w, pr) == Inf
            @test last(expected_risk_ret_sric(r, ret, w, pr)) == Inf
            # The asset that moves keeps the plain quotient.
            v = [0.0, 0, 1]
            rk, rt, rr = expected_risk_ret_ratio(r, ret, v, pr; rf = 1e-5)
            @test rr == (rt - 1e-5) / rk && isfinite(rr)
        end
        # The cases above hold a risk that is not zero, so the bound decides them.
        @test count(r -> !iszero(expected_risk(r, w, pr)), risks) > length(risks) / 2
    end
    @testset "The bound grows with the gross weight" begin
        b = [11.0, -10, 0]
        for r in (StandardDeviation(), Variance(), Range())
            rk, rt, rr = expected_risk_ret_ratio(r, ret, b, pr)
            @test rk > 0 && rr == copysign(Inf, rt)
        end
        @test PO.gross_weight(b) == 21
        @test PO.gross_weight([b b]') == 21
        @test PO.gross_weight([1.0 2; -3 1; 0 0]) == 4
    end
    @testset "A horizon grows the bound with its square root" begin
        # The moments over 252 periods have 16 times the round-off of one period. Without the
        # factor, cash that pays 2e-5 a period had a ratio near 3e12.
        for g in (2e-5, 1e-4, 4e-4), H in (1, 21, 252, 2520)
            prh = prior(EmpiricalPrior(; horizon = H), reshape(cash(Float64, g, T), :, 1))
            for r in (StandardDeviation(), Variance())
                @test expected_ratio(r, ret, [1.0], prh) == Inf
            end
        end
        @test PO.horizon_gross_weight(nothing, w) === PO.gross_weight(w)
        @test PO.horizon_gross_weight(4, [2.0, -1]) == 6
        @test PO.horizon_gross_weight(0.25, [2.0, -1]) == 3
        # A real risk keeps its quotient.
        prh = prior(EmpiricalPrior(; horizon = 252), X)
        rk, rt, rr = expected_risk_ret_ratio(StandardDeviation(), ret, [0.0, 0, 1], prh)
        @test rr == rt / rk && isfinite(rr)
    end
    @testset "A vector of measures gives its bounds to the scalariser" begin
        rs = [StandardDeviation(), Variance(; settings = RiskMeasureSettings(; scale = 2))]
        for sca in (nothing, SumScalariser(), MaximumScalariser(), MinimumScalariser())
            @test expected_ratio(rs, ret, w, pr; sca = sca) == Inf
            v = [0.5, 0, 0.5]
            rk, rt, rr = expected_risk_ret_ratio(rs, ret, v, pr; sca = sca)
            @test rr == rt / rk
        end
        # The log-sum-exp of a set of zeros is not zero, so its ratio is finite.
        sca = LogSumExpScalariser()
        rk, rt, rr = expected_risk_ret_ratio(rs, ret, w, pr; sca = sca)
        @test rr == rt / rk && isfinite(rr)
        @test PO.risk_round_off(sca, rs, 1e-3) == 0
        @test PO.risk_round_off(nothing, rs, 1e-3) == 1e-3 + 2 * 1e-6
    end
    @testset "The ratio measures" begin
        x = X[:, 1]
        y = X[:, 3]
        sd = LowOrderMoment(; moment = SecondMoment(; formulation = SOCRiskExpression()))
        mr = MeanReturnRiskRatio(; r = sd)
        er = ExpectedReturnRiskRatio(; r = sd)
        rr = RiskRatio(; num = sd, den = Range())
        nr = NonOptimisationRiskRatio(; num = MeanReturn(), den = [sd, Range()],
                                      den_sca = MaximumScalariser())
        path = repeat(w', T)
        for r in (mr, nr)
            @test r(x) == Inf
            @test expected_risk(r, w, X) == Inf
        end
        # A weight path takes a measure of the net returns.
        for r in (MeanReturnRiskRatio(; r = Range()),
                  NonOptimisationRiskRatio(; num = MeanReturn(), den = Range()))
            @test expected_risk(r, path, X) == Inf
            @test expected_risk(r, repeat([0.0 0 1], T), X) ≈ r(y) rtol = 1e-12
        end
        @test isnan(expected_risk(RiskRatio(; num = ValueatRiskRange(), den = Range()),
                                  path, X))
        @test expected_risk(er, w, pr) == Inf
        # Two risks that are round-off give no ratio.
        @test isnan(rr(x)) && isnan(expected_risk(rr, w, X))
        @test rr(y) == sd(y) / Range()(y)
        @test mr(y) == mean(y) / sd(y)
        @test nr(y) == MeanReturn()(y) / max(sd(y), Range()(y))
        # The field beats the keyword, and each route takes the rule.
        every = EveryRiskRoundOff()
        v = [0.0, 0, 1]
        for (f, r) in ((MeanReturnRiskRatio, (; r = sd)), (RiskRatio, (; num = sd)),
                       (NonOptimisationRiskRatio, (; num = MeanReturn(), den = sd)))
            q = f(; r..., constant = every)
            @test isnan(q(y)) && isnan(expected_risk(q, v, X))
            @test isfinite(f(; r...)(y))
        end
        q = ExpectedReturnRiskRatio(; r = sd, constant = every)
        @test isnan(expected_risk(q, v, pr; constant = PriceRatioRoundOff()))
        @test isfinite(expected_risk(er, v, pr; constant = every))
        for f in (expected_ratio, expected_sric)
            @test isnan(f(sd, ret, v, pr; constant = every))
        end
        for f in (expected_risk_ret_ratio, expected_risk_ret_sric)
            @test isnan(last(f(sd, ret, v, pr; constant = every)))
        end
        # The active weights of a tracking measure, on a series that pays a fee.
        fees = Fees(; l = 1e-5)
        for r in (mr, nr)
            @test PO.difference_risk(r, w, w, X, fees) == Inf
            @test PO.difference_risk(r, v, v, X, fees) ≈ r(X * v .- 1e-5) rtol = 1e-10
        end
        @test isnan(PO.difference_risk(rr, w, w, X, fees))
        re = PO.factory(er, pr)
        @test PO.difference_risk(re, w, w, X, fees) == Inf
        @test expected_risk(re, w, X) == Inf
        # A ratio inside a ratio has no unit of a return.
        for r in (mr, er, rr, nr, EqualRisk())
            @test PO.risk_round_off(r, 1e-3) == 0
        end
    end
    @testset "A real risk keeps its quotient" begin
        sd = LowOrderMoment(; moment = SecondMoment(; formulation = SOCRiskExpression()))
        x = 1e-4 .+ 1e-9 .* randn(rng, T)
        @test MeanReturnRiskRatio(; r = sd)(x) == mean(x) / sd(x)
        # One bound for all measures would erase the variance of these returns.
        y = Float32.(1e-4 .+ 1e-5 .* randn(rng, T))
        r = LowOrderMoment(;
                           moment = SecondMoment(; formulation = QuadraticRiskExpression()))
        @test r(y) < PO.round_off_bound(PriceRatioRoundOff(), 1.0f-4, 1.0f0, T)
        v = MeanReturnRiskRatio(; r = r)(y)
        @test isfinite(v) && v ≈ mean(y) / r(y)
        # The tail measure of cash is a real gain.
        @test MeanReturnRiskRatio()(X[:, 1]) ≈ -1 rtol = 1e-12
        # An infinite return keeps the quotient of an infinite mean.
        @test PO.round_off_ratio(Inf, Inf, 1e-2, Inf) == Inf
        @test isnan(PO.round_off_ratio(1.0, 1e-15, NaN, 1e-15))
        # A risk of round-off can be below zero, and cash keeps its sign.
        @test PO.round_off_ratio(1e-4, 1e-15, -1e-16, 1e-15) == Inf
    end
    @testset "The value of round-off for each family" begin
        b = 2.0^-10
        q(r) = PO.risk_round_off(r, b)
        nsk(f) = NegativeSkewness(; formulation = f)
        @test q(StandardDeviation()) == q(MaximumDrawdown()) == q(MeanReturn()) == b
        @test q(MedianAbsoluteDeviation()) == 2b
        @test q(MedianAbsoluteDeviation(; normalise = false)) == b
        @test q(Range()) == q(EntropicValueatRiskRange()) == 2b
        @test q(Variance()) == q(Kurtosis()) == b^2
        @test q(BrownianDistanceVariance()) == 4 * b^2
        @test q(nsk(QuadraticRiskExpression())) == q(Skewness()) == b^3
        @test q(nsk(SOCRiskExpression())) ≈ b^1.5
        @test q(Kurtosis(; formulation = QuadraticRiskExpression())) == b^4
        @test q(OrderedWeightsArray()) == 2b
        @test q(OrderedWeightsArray(; owa = [-3.0, 0, 2])) == 5b
        # A builder has no vector. The barrier keeps the constant method in the run.
        @test PO.owa_gross_weight(Base.inferencebarrier(owa_gmd)) == 2
        @test q(OrderedWeightsArrayRange()) == 4b
        @test q(VarianceSkewKurtosis()) == b^2 + b^3 + b^4
        @test q(PO.GainTail(ConditionalValueatRisk())) == b
        tr = RiskTrackingRiskMeasure(; tr = WeightsTracking(; w = [1.0]), r = Variance())
        @test q(tr) == b^2
    end
    @testset "The Sortino and Calmar ratios of a summary" begin
        x = X[:, 1]
        # Cash against its own rate has a shortfall of round-off.
        @test sum(abs2, min.(x .- 1e-4, 0)) > 0
        ps = performance_summary(x; rf = 1e-4)
        @test isnan(ps.sortino) && isnan(ps.calmar)
        # A rate above the return of cash gives a real shortfall.
        @test performance_summary(x; rf = 2e-4).sortino ≈ -1 rtol = 1e-10
        # A loss at a constant rate has a real drawdown.
        z = cash(Float64, -1e-4, T)
        @test performance_summary(z).calmar ≈ -1 / (T - 1) rtol = 0.1
        # A hedge of two equal accounts is round-off as a whole, and its path adds it.
        h = cash(Float64, 1e-4, 10T) .- cash(Float64, 1e-4, 10T + 1)[2:end]
        ps = performance_summary(h)
        @test ps.max_drawdown < 0 && isnan(ps.calmar) && isnan(ps.sortino)
        y = X[:, 3]
        ps = performance_summary(y; constant = EveryRiskRoundOff())
        @test isnan(ps.sortino) && isnan(ps.calmar)
        ps = performance_summary(y)
        @test ps.sortino ≈ mean(y) / sqrt(mean(abs2, min.(y, 0)))
        @test ps.calmar == ps.ann_return / abs(ps.max_drawdown)
    end
end
