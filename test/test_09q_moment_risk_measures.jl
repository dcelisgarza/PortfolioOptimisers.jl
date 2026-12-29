# The sweep of `src/16_RiskMeasures/03_MomentRiskMeasures.jl` (#598): every moment against a
# hand computation, the Moment Target and the divisor of each measure, the standardised moments
# against the unstandardised ones, the validation of `EvenMoment` and of `mu`, the helpers of
# the file, and the model of every low-order moment against its functor. The model of
# `MeanAbsoluteDeviation` measured `2 E[max(tau - r, 0)]`, which is the mean absolute deviation
# only when the target is the mean of the net series, so a stated target or a prior mean that
# is not the sample mean gave a model that disagreed with the functor.
using Clarabel, JuMP, LinearAlgebra, Statistics, StatsBase, StableRNGs

const PO = PortfolioOptimisers

# A short series with a mean of 0.002, so each hand computation is short.
const _x598 = [0.02, -0.01, 0.03, -0.04, 0.01]
const _X598 = reshape(_x598, :, 1)
const _d598 = _x598 .- mean(_x598)
const _dm598 = min.(_d598, 0)
const _lw598 = pweights([1.0, 2.0, 1.0, 3.0, 1.0])

const _Xm598 = 0.01 .* randn(StableRNG(598), 120, 4) .+ [0.001 0.0005 0.0012 0.0003]
const _rd598 = ReturnsResult(; nx = ["a", "b", "c", "d"], X = _Xm598)
const _pr598 = prior(EmpiricalPrior(), _rd598)
# Tight tolerances: at the default ones the epigraph of a second or an even moment sits up to
# 3e-4 above the functor, relative, and at these ones within 2e-6.
const _slv598 = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                       settings = Dict("verbose" => false, "tol_gap_abs" => 1e-10,
                                       "tol_gap_rel" => 1e-10, "tol_feas" => 1e-10),
                       check_sol = (; allow_local = true, allow_almost = true))

# The value the model holds in `risk` and the value of the functor at the optimal weights.
function _model_and_value598(r, pr; obj = MinimumRisk(), fees = nothing)
    opt = JuMPOptimiser(; pe = pr, slv = _slv598, fees = fees)
    sol = optimise(MeanRisk(; r = r, obj = obj, opt = opt), _rd598)
    @test isa(sol.retcode, OptimisationSuccess)
    return JuMP.value(sol.model[:risk]),
           expected_risk(factory(r, pr, _slv598), sol.w, pr.X, fees), sol.w
end

@testset "Moment risk measures" begin
    @testset "Each moment against a hand computation" begin
        x = _x598
        T = length(x)
        @test LowOrderMoment(; moment = FirstLowerMoment())(x) ≈ mean(max.(mean(x) .- x, 0))
        @test LowOrderMoment(; moment = FirstLowerMoment())(x) ≈ 0.0108
        @test LowOrderMoment(; moment = MeanAbsoluteDeviation())(x) ≈ mean(abs.(_d598))
        @test LowOrderMoment(; moment = MeanAbsoluteDeviation())(x) ≈ 0.0216
        @test HighOrderMoment(; moment = ThirdLowerMoment())(x) ≈ -mean(_dm598 .^ 3)
        @test HighOrderMoment(; moment = FourthMoment())(x) ≈ mean(_d598 .^ 4)
        @test HighOrderMoment(; moment = FourthMoment(; deviation = DownsideDeviation()))(x) ≈
              mean(_dm598 .^ 4)
        @test LowOrderMoment(; moment = EvenMoment())(x) ≈ sqrt(mean(_d598 .^ 4))
        @test LowOrderMoment(; moment = EvenMoment(; deviation = DownsideDeviation()))(x) ≈
              sqrt(mean(_dm598 .^ 4))
        @test LowOrderMoment(; moment = EvenMoment(; p = 3, ddof = 1))(x) ≈
              (sum(_d598 .^ 6) / (T - 1))^(1 / 3)
        # At p = 2 and ddof = 0 the even moment is the square root of the fourth moment.
        @test LowOrderMoment(; moment = EvenMoment())(x) ≈
              sqrt(HighOrderMoment(; moment = FourthMoment())(x))
        # The two forms of the functor give one value.
        @test LowOrderMoment(; moment = FirstLowerMoment())(x) ≈
              LowOrderMoment(; moment = FirstLowerMoment())([1.0], _X598)
    end

    @testset "The mean absolute deviation against the first lower moment" begin
        x = _x598
        flm(mu) = LowOrderMoment(; mu = mu, moment = FirstLowerMoment())(x)
        mad(mu) = LowOrderMoment(; mu = mu, moment = MeanAbsoluteDeviation())(x)
        # Against the mean the two-sided measure is twice the one-sided one.
        @test mad(nothing) ≈ 2 * flm(nothing)
        # Against another target the identity keeps the gap between the mean and the target.
        for tau in (0.0, 0.004, -0.01)
            @test mad(tau) ≈ mean(abs.(x .- tau))
            @test flm(tau) ≈ mean(max.(tau .- x, 0))
            @test mad(tau) ≈ 2 * flm(tau) + mean(x) - tau
        end
        @test mad(0.0) ≈ 0.022
    end

    @testset "The Moment Target moves the deviations, not the reduction" begin
        x = _x598
        X = _X598
        w = [1.0]
        r(mu) = LowOrderMoment(; mu = mu, moment = FirstLowerMoment())
        @test r(0.005)(w, X) ≈ mean(max.(0.005 .- x, 0))
        @test r([0.005])(w, X) ≈ mean(max.(0.005 .- x, 0))
        @test r(VectorScalar(; v = [0.005], s = 0.001))(w, X) ≈ mean(max.(0.006 .- x, 0))
        # Observation weights weigh the target and the mean of the reduction alike.
        rw = LowOrderMoment(; w = _lw598, moment = FirstLowerMoment())
        @test rw(w, X) ≈ mean(max.(mean(x, _lw598) .- x, 0), _lw598)
        # The five methods of `calc_moment_target`.
        w2 = [0.6, 0.4]
        @test PO.calc_moment_target(LowOrderMoment(), nothing, x) ≈ mean(x)
        @test PO.calc_moment_target(LowOrderMoment(; w = _lw598), nothing, x) ≈
              mean(x, _lw598)
        @test PO.calc_moment_target(LowOrderMoment(; mu = [0.1, 0.2]), w2, nothing) ≈ 0.14
        @test PO.calc_moment_target(HighOrderMoment(;
                                                    mu = VectorScalar(; v = [0.1, 0.2],
                                                                      s = 0.05)), w2,
                                    nothing) ≈ 0.19
        @test PO.calc_moment_target(HighOrderMoment(; mu = 0.3), nothing, nothing) == 0.3
    end

    @testset "A per-asset target is net of the mean fee per period" begin
        X2 = [0.02 0.01; -0.01 0.0; 0.03 -0.02; -0.04 0.01; 0.01 0.02]
        w2 = [0.6, 0.4]
        fees = Fees(; l = 0.002)
        nx = PO.calc_net_returns(w2, X2, fees)
        dv = PO.calc_deviations_vec(LowOrderMoment(; mu = [0.001, 0.002]), w2, X2, fees)
        # The fee of a long book that sums to one is 0.002 per period.
        @test dv ≈ nx .- (dot(w2, [0.001, 0.002]) - 0.002)
        # A number and the mean of the series take no fee.
        @test PO.calc_deviations_vec(LowOrderMoment(; mu = 0.001), w2, X2, fees) ≈
              nx .- 0.001
        @test PO.calc_deviations_vec(LowOrderMoment(), w2, X2, fees) ≈ nx .- mean(nx)
        # The single-argument form reads no asset weights, so a per-asset target refuses it.
        @test PO.calc_deviations_vec(LowOrderMoment(), _x598) ≈ _d598
        @test_throws MethodError PO.calc_deviations_vec(LowOrderMoment(; mu = [0.1]), _x598)
        @test PO.supports_precomputed_returns(LowOrderMoment())
        @test PO.supports_precomputed_returns(HighOrderMoment(; mu = 0.1))
        @test !PO.supports_precomputed_returns(LowOrderMoment(; mu = [0.1]))
        @test !PO.supports_precomputed_returns(HighOrderMoment(;
                                                               mu = VectorScalar(;
                                                                                 v = [0.1],
                                                                                 s = 0.0)))
        @test !PO.supports_precomputed_returns(LowOrderMoment(;
                                                              mu = SimpleExpectedReturns()))
    end

    @testset "The divisor of the second moment is the divisor of ve" begin
        x = _x598
        T = length(x)
        unc = SimpleVariance(; me = nothing, corrected = false)
        @test LowOrderMoment(; moment = SecondMoment())(x) ≈ sum(_d598 .^ 2) / (T - 1)
        @test LowOrderMoment(; moment = SecondMoment(; ve = unc))(x) ≈ sum(_d598 .^ 2) / T
        @test LowOrderMoment(; moment = SecondMoment(; deviation = DownsideDeviation()))(x) ≈
              sum(_dm598 .^ 2) / (T - 1)
        @test LowOrderMoment(; moment = SecondMoment(; formulation = SOCRiskExpression()))(x) ≈
              sqrt(sum(_d598 .^ 2) / (T - 1))
        # `ve` reads the deviations at a mean of zero, so its `me` has no effect.
        ve_me = SimpleVariance(; me = SimpleExpectedReturns())
        @test LowOrderMoment(; moment = SecondMoment(; ve = ve_me))(x) ≈
              LowOrderMoment(; moment = SecondMoment())(x)
        # Against a stated target it is the second moment about that target.
        @test LowOrderMoment(; mu = 0.05, moment = SecondMoment())(x) ≈
              sum((x .- 0.05) .^ 2) / (T - 1)
        # With observation weights the divisor is `varcorrection` of the weights.
        r = LowOrderMoment(; w = _lw598, moment = SecondMoment())
        @test r.moment.ve.w === _lw598
        dw = x .- mean(x, _lw598)
        @test r(x) ≈ StatsBase.varcorrection(_lw598, true) * sum(_lw598 .* dw .^ 2)
    end

    @testset "A standardised moment divides by the divisor of ve" begin
        x = _x598
        T = length(x)
        sv = SimpleVariance(; me = nothing)
        unc = SimpleVariance(; me = nothing, corrected = false)
        num = -mean(_dm598 .^ 3)
        r = HighOrderMoment(; ve = sv)
        ru = HighOrderMoment(; ve = unc)
        @test r(x) ≈ num / (sum(_dm598 .^ 2) / (T - 1))^1.5
        @test ru(x) ≈ num / mean(_dm598 .^ 2)^1.5
        @test r(x) ≈ 1.4555036361053537
        @test ru(x) ≈ 2.034128169893555
        # The unstandardised value is the numerator alone, and `ve = nothing` is the default.
        @test HighOrderMoment().ve === nothing
        @test HighOrderMoment(; moment = ThirdLowerMoment())(x) ≈ num
        fm = FourthMoment()
        sfm = FourthMoment(; deviation = DownsideDeviation())
        @test HighOrderMoment(; moment = fm, ve = sv)(x) ≈
              mean(_d598 .^ 4) / (sum(_d598 .^ 2) / (T - 1))^2
        @test HighOrderMoment(; moment = sfm, ve = sv)(x) ≈
              mean(_dm598 .^ 4) / (sum(_dm598 .^ 2) / (T - 1))^2
        # The weights of the measure reach the estimator of the denominator.
        rw = HighOrderMoment(; w = _lw598, ve = sv)
        @test rw.ve.w === _lw598
        dmw = min.(x .- mean(x, _lw598), 0)
        @test rw(x) ≈
              -mean(dmw .^ 3, _lw598) / var(dmw, _lw598; mean = 0, corrected = true)^1.5
    end

    @testset "EvenMoment takes an even order and a divisor T_d" begin
        x = _x598
        T = length(x)
        @test_throws DomainError EvenMoment(; p = 1)
        @test_throws DomainError EvenMoment(; ddof = -1)
        msg = try
            EvenMoment(; p = 1)
            ""
        catch e
            sprint(showerror, e)
        end
        @test occursin("`2p`", msg)
        # The order 2p is even for every integer p, so no odd order can be stated.
        @test all(p -> iseven(2 * EvenMoment(; p = p).p), 2:6)
        # Observation weights scale the divisor by their sum.
        r = LowOrderMoment(; w = _lw598, moment = EvenMoment(; ddof = 1))
        dw = x .- mean(x, _lw598)
        @test r(x) ≈ (sum(_lw598 .* dw .^ 4) / ((T - 1) / T * sum(_lw598)))^(1 / 2)
        rs = LowOrderMoment(; w = _lw598,
                            moment = EvenMoment(; deviation = DownsideDeviation()))
        @test rs(x) ≈ (sum(_lw598 .* min.(dw, 0) .^ 4) / sum(_lw598))^(1 / 2)
        # The degenerate divisors.
        @test LowOrderMoment(; moment = EvenMoment(; ddof = T))(x) == Inf
        @test_throws DomainError LowOrderMoment(; moment = EvenMoment(; ddof = T + 1))(x)
    end

    @testset "Frequency weights give the even moment of the repeated sample (#2953)" begin
        # A frequency weight counts observations, so `ddof` comes off the sum of the weights.
        # The divisor scaled `T - ddof` to that sum.
        x = _Xm598 * fill(0.25, 4)
        T = length(x)
        k = (1:T) .% 4
        rows = reduce(vcat, [fill(t, k[t]) for t in 1:T])
        wf = fweights(k)
        @test PO.even_moment_divisor(wf, T, 1) ≈ length(rows) - 1
        @test PO.even_moment_divisor(nothing, T, 1) === T - 1
        @test PO.even_moment_divisor(_lw598, T, 1) == (T - 1) / T * sum(_lw598)
        for alg in (FullDeviation(), DownsideDeviation()), ddof in (0, 1, 30)
            e = EvenMoment(; ddof = ddof, deviation = alg)
            r = LowOrderMoment(; w = wf, moment = e)
            @test r(x) ≈ LowOrderMoment(; moment = e)(x[rows])
            m, v, _ = _model_and_value598(r, _pr598)
            @test isapprox(m, v; rtol = 1e-5, atol = 1e-9)
        end
    end

    @testset "The validation of mu and w" begin
        for M in (LowOrderMoment, HighOrderMoment)
            @test_throws PO.IsEmptyError M(; mu = Float64[])
            @test_throws PO.IsNonFiniteError M(; mu = NaN)
            @test_throws PO.IsNonFiniteError M(; mu = [Inf])
            @test_throws DomainError M(; w = pweights([-1.0, 1, 1, 1, 1]))
        end
        @test_throws DomainError VectorScalar(; v = [NaN], s = 0.0)
    end

    @testset "factory, the views and the deferred slot" begin
        pr = _pr598
        # A member that holds no estimator returns unchanged.
        @test factory(FirstLowerMoment(), _lw598) === FirstLowerMoment()
        @test factory(EvenMoment(), _lw598) isa EvenMoment
        @test factory(ThirdLowerMoment(), _lw598) === ThirdLowerMoment()
        # `factory` keeps the `ve` of a standardised moment with the weights it selects, and a
        # view keeps it.
        lw = pweights(fill(1.0, 120))
        rs = factory(HighOrderMoment(; w = lw, ve = SimpleVariance(; me = nothing)), pr)
        @test rs.ve.w === lw
        @test rs.moment isa ThirdLowerMoment
        @test PO.port_opt_view(rs, [2, 4]).ve === rs.ve
        for M in (LowOrderMoment, HighOrderMoment)
            # A measure that states nothing takes the mean and the weights of the prior.
            r = factory(M(), pr)
            @test r.mu === pr.mu
            @test r.w === pr.w
            # A stated target and stated weights stay.
            ws = pweights(fill(1.0, 120))
            r = factory(M(; mu = 0.01, w = ws), pr)
            @test r.mu == 0.01
            @test r.w === ws
            # A deferred target resolves against the prior.
            r = factory(M(; mu = SimpleExpectedReturns()), pr)
            @test r.mu ≈ vec(mean(_Xm598; dims = 1))
            @test PO.resolve_deferred_quantities(M(; mu = 0.01), pr).mu == 0.01
            # A view slices a per-asset target and keeps every other slot.
            v = PO.port_opt_view(M(; mu = [0.1, 0.2, 0.3, 0.4], w = ws), [2, 4])
            @test v.mu == [0.2, 0.4]
            @test v.w === ws
            @test PO.port_opt_view(M(; mu = 0.01), [2, 4]).mu == 0.01
            @test PO.port_opt_view(M(), [2, 4]).mu === nothing
            dq = PO.port_opt_view(M(; mu = SimpleExpectedReturns()), [2, 4]).mu
            @test dq isa SimpleExpectedReturns
        end
    end

    @testset "moment_risk overwrites the deviations of a full fourth moment" begin
        val = copy(_d598)
        PO.moment_risk(HighOrderMoment(; moment = FourthMoment()), val)
        @test val ≈ _d598 .^ 4
        val = copy(_d598)
        PO.moment_risk(HighOrderMoment(;
                                       moment = FourthMoment(;
                                                             deviation = DownsideDeviation())),
                       val)
        @test val == _d598
    end

    @testset "The model of each low-order moment agrees with its functor" begin
        algs = (FirstLowerMoment(), MeanAbsoluteDeviation(), SecondMoment(),
                SecondMoment(; deviation = DownsideDeviation()),
                SecondMoment(; formulation = SOCRiskExpression()), EvenMoment(),
                EvenMoment(; deviation = DownsideDeviation()))
        for alg in algs, mu in (nothing, 0.0, fill(0.004, 4))
            m, v, _ = _model_and_value598(LowOrderMoment(; mu = mu, moment = alg), _pr598)
            @test isapprox(m, v; rtol = 1e-5, atol = 1e-9)
        end
    end

    @testset "A zero-weight loss does not move the even moment model" begin
        # Every asset loses 0.3 on the third observation, which carries no weight. Its power
        # cone rows do not change the optimum, but at the default tolerances the solver
        # stalled on them before they were dropped, as in the EVaR and power-norm programmes.
        X0 = copy(_Xm598)
        X0[3, :] .= -0.3
        rd0 = ReturnsResult(; nx = _rd598.nx, X = X0)
        rd1 = ReturnsResult(; nx = _rd598.nx, X = X0[setdiff(1:120, 3), :])
        w0 = pweights([1.0; 1.0; 0.0; ones(117)])
        slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                     settings = Dict("verbose" => false),
                     check_sol = (; allow_local = true, allow_almost = true))
        for (p, alg) in
            ((2, FullDeviation()), (2, DownsideDeviation()), (3, FullDeviation()))
            e = EvenMoment(; p = p, deviation = alg)
            s0 = optimise(MeanRisk(; r = LowOrderMoment(; w = w0, mu = 0.0, moment = e),
                                   opt = JuMPOptimiser(; pe = prior(EmpiricalPrior(), rd0),
                                                       slv = slv)), rd0)
            s1 = optimise(MeanRisk(; r = LowOrderMoment(; mu = 0.0, moment = e),
                                   opt = JuMPOptimiser(; pe = prior(EmpiricalPrior(), rd1),
                                                       slv = slv)), rd1)
            @test isapprox(s0.w, s1.w; atol = 1e-8)
            @test isapprox(JuMP.value(s0.model[:risk]), JuMP.value(s1.model[:risk]);
                           rtol = 1e-8)
        end
    end

    @testset "The model of the mean absolute deviation holds for every target" begin
        M(; kw...) = LowOrderMoment(; moment = MeanAbsoluteDeviation(), kw...)
        ws = pweights(collect(range(0.5, 1.5; length = 120)))
        cases = ((M(; mu = 0.0), _pr598, nothing),
                 (M(; mu = VectorScalar(; v = fill(0.001, 4), s = 0.0005)), _pr598,
                  nothing), (M(; w = ws), _pr598, nothing),
                 (M(; w = ws, mu = 0.0), _pr598, nothing),
                 (M(; mu = 0.0), _pr598, Fees(; l = 0.002)))
        for (r, pr, fees) in cases
            m, v, _ = _model_and_value598(r, pr; fees = fees)
            @test isapprox(m, v; rtol = 1e-6, atol = 1e-9)
        end
        # A prior mean that is not the sample mean moves the default target off the mean.
        prjs = prior(EmpiricalPrior(; me = ShrunkExpectedReturns(; shr = JamesStein())),
                     _rd598)
        w1 = [1.0, 0.0, 0.0, 0.0]
        @test abs(mean(_Xm598 * w1) - dot(w1, prjs.mu)) > 1e-4
        m, v, _ = _model_and_value598(M(), prjs)
        @test isapprox(m, v; rtol = 1e-6, atol = 1e-9)
        # The bound acts on the mean absolute deviation itself.
        ub = 0.006
        r = M(; mu = 0.0, settings = RiskMeasureSettings(; ub = ub))
        _, v, _ = _model_and_value598(r, _pr598; obj = MaximumReturn())
        @test v <= ub + 1e-7
        @test v >= ub - 1e-4
    end

    # Issue 2516. Under analytic weights `[1, q]` the corrected divisor `s - sum(w .^ 2) / s`
    # cancels: it lost digits from `q = 1e-12` and was zero, so `NaN`, at `q = 1e-18`. The
    # moment of `[0.01, -0.02]` is `0.03^2 / 2 = 4.5e-4` for every `q`.
    @testset "A concentrated set of analytic weights keeps the digits of the divisor" begin
        x = [0.01, -0.02]
        X2 = [x x]
        for q in (1e-6, 1e-12, 1e-14, 1e-18)
            w = aweights([1.0, q])
            ve = SimpleVariance(; w = w)
            @test isapprox(var(ve, x), 4.5e-4; rtol = 1e-12)
            @test isapprox(std(ve, x), sqrt(4.5e-4); rtol = 1e-12)
            @test all(v -> isapprox(v, 4.5e-4; rtol = 1e-12), var(ve, X2))
            @test all(v -> isapprox(v, 4.5e-4; rtol = 1e-12),
                      cov(GeneralCovariance(; w = w), X2))
            @test var(ve, [-0.01, -0.01]) == 0.0
            @test isapprox(PO.vector_to_scalar_measure(VarianceValue(; w = w), x), 4.5e-4;
                           rtol = 1e-12)
            @test isapprox(PO.vector_to_scalar_measure(StandardDeviationValue(; w = w), x),
                           sqrt(4.5e-4); rtol = 1e-12)
            # The available-case arms read the same divisor.
            cvg = CoveragePolicy()
            @test all(v -> isapprox(v, 4.5e-4; rtol = 1e-12),
                      var(SimpleVariance(; w = w, cvg = cvg), X2))
            @test all(v -> isapprox(v, 4.5e-4; rtol = 1e-12),
                      cov(Covariance(; w = w, cvg = cvg), X2))
            # The divisor of the count is `n D / s`, with `D = 2q / (1 + q)`.
            cnt = PO.variance_count(ve, X2)
            n = (1 + q)^2 / (1 + q^2)
            @test all(m -> isapprox(m, n * 2q / (1 + q)^2; rtol = 1e-12), cnt.m)
            # A correlation does not read the divisor.
            @test cor(GeneralCovariance(; w = w), [x -x]) ≈ [1.0 -1.0; -1.0 1.0]
        end
        q = 1e-18
        w = aweights([1.0, q])
        xm = reshape(x, :, 1)
        rv = LowOrderMoment(; w = w, moment = SecondMoment())
        rs = LowOrderMoment(; w = w, mu = 0.0,
                            moment = SecondMoment(; deviation = DownsideDeviation()))
        @test isapprox(rv([1.0], xm), 4.5e-4; rtol = 1e-12)
        @test isapprox(rs([1.0], xm), 2.0e-4; rtol = 1e-12)
        # A single precision set keeps its digits too, and one observation of positive weight
        # has no corrected variance.
        @test isapprox(var(SimpleVariance(; w = aweights(Float32[1, 1.0f-10])),
                           Float32.(x)), 4.5f-4; rtol = 1.0f-5)
        @test isnan(var(SimpleVariance(; w = aweights([1.0, 0.0])), x))
        # An exact type has no cancellation, and an uncorrected moment divides by the sum.
        wr = aweights([1 // 1, 1 // 1000])
        @test PO.weighted_moment_correction(wr, true) === StatsBase.varcorrection(wr, true)
        @test PO.weighted_moment_correction(w, false) === StatsBase.varcorrection(w, false)
        # The model puts the factor inside the norm, and finds the second asset, whose
        # semi-deviation is `0.01 / sqrt(2)`.
        Xj = zeros(100, 2)
        Xj[1, :] = [0.01, 0.01]
        Xj[2, :] = [-0.02, -0.01]
        p = zeros(100)
        p[1:2] = [1.0, 1e-18]
        prj = prior(EmpiricalPrior(), Xj)
        for (alg2, val) in
            ((SquaredSOCRiskExpression(), 5e-5), (SOCRiskExpression(), sqrt(5e-5)),
             (QuadraticRiskExpression(), 5e-5), (RSOCRiskExpression(), 5e-5))
            r = LowOrderMoment(; w = aweights(p), mu = 0.0,
                               moment = SecondMoment(; deviation = DownsideDeviation(),
                                                     formulation = alg2))
            sol = optimise(MeanRisk(; r = r,
                                    opt = JuMPOptimiser(; pe = prj, slv = _slv598)))
            @test isa(sol.retcode, OptimisationSuccess)
            @test isapprox(sol.w, [0.0, 1.0]; atol = 1e-4)
            @test isapprox(expected_risk(r, sol.w, Xj), val; rtol = 1e-5)
        end
        # A set of weights whose Kish count is two or more keeps the factor of `StatsBase`, bit
        # for bit, and so does every moment that reads it.
        rng = StableRNG(2516)
        Xr = randn(rng, 50, 3) .* 0.02
        for wr in (aweights(rand(rng, 50)), aweights([1.0, 1.0]))
            @test PO.weighted_moment_correction(wr, true) ===
                  StatsBase.varcorrection(wr, true)
            @test PO.second_moment_weights(wr, true) ==
                  (StatsBase.varcorrection(wr, true), sqrt.(wr))
        end
        wr = aweights(rand(rng, 50))
        @test var(SimpleVariance(; w = wr), Xr) == var(Xr, wr, 1; corrected = true)
        @test cov(GeneralCovariance(; w = wr), Xr) == cov(Xr, wr, 1; corrected = true)
        @test PO.vector_to_scalar_measure(VarianceValue(; w = wr), Xr[:, 1]) ==
              var(Xr[:, 1], wr; corrected = true)
        # Frequency weights keep the divisor of `StatsBase`, `sum(w) - 1`.
        @test PO.variance_count(SimpleVariance(; w = fweights([2, 3])), X2).m == [4.0, 4.0]
        # Below a Kish count of two the factor is the sum over the pairs, `1.5 / (2 * 0.5)`,
        # which agrees with the factor of `StatsBase` where that factor still holds its digits.
        wk = aweights([1.0, 0.5])
        @test PO.weighted_moment_correction(wk, true) == 1.5
        @test PO.weighted_moment_correction(wk, true) ≈ StatsBase.varcorrection(wk, true)
    end
end
