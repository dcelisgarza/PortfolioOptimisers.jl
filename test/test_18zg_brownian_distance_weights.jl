# `BrownianDistanceVariance` under observation weights (#2987). Each expected value is computed
# here from the definition of the measure, or from the sample with each observation repeated.
using PortfolioOptimisers, StatsBase, Clarabel, HiGHS, Test, StableRNGs, LinearAlgebra,
      JuMP, Logging

# Weights that resolve against the data, one method for a series and one for a matrix.
struct RampBrownianWeights <: PortfolioOptimisers.AbstractDynamicWeights end
function PortfolioOptimisers.get_observation_weights(::RampBrownianWeights,
                                                     X::PortfolioOptimisers.VecNum;
                                                     kwargs...)
    return AnalyticWeights(collect(1.0:length(X)))
end
function PortfolioOptimisers.get_observation_weights(::RampBrownianWeights,
                                                     X::PortfolioOptimisers.MatNum;
                                                     dims::Int = 1, kwargs...)
    return AnalyticWeights(collect(1.0:size(X, dims)))
end
@testset "BrownianDistanceVariance: observation weights" begin
    PO = PortfolioOptimisers
    # The definition, a double sum over the pairs.
    function bdv(x, w)
        p = w ./ sum(w)
        d2 = sum(p[i] * p[j] * abs2(x[i] - x[j]) for i in eachindex(x), j in eachindex(x))
        d = sum(p[i] * p[j] * abs(x[i] - x[j]) for i in eachindex(x), j in eachindex(x))
        return d2 + d^2
    end
    rng = StableRNG(2987)
    inequality = InequalityBrownianDistanceVariance()
    norm_one = NormOneConeBrownianDistanceVariance()
    exact = ExactOrderedWeightsArray()
    network = SortingNetworkOrderedWeightsArray()
    @testset "The functor" begin
        # By hand: `D = 4 // 175` and `2 var = 27 // 30625`.
        x = [1 // 100, -2 // 100, 3 // 100, 0 // 1]
        c = [1, 2, 3, 1]
        @test (4 // 175)^2 + 27 // 30625 == 43 // 30625 == bdv(x, c .// 1)
        # Rational weights and returns give the rational number, with no rounding. The scale
        # and the type of the weights have no effect.
        @test BrownianDistanceVariance(; w = AnalyticWeights(c .// 1))(x) == 43 // 30625
        @test BrownianDistanceVariance(; w = AnalyticWeights(c .// 9))(x) == 43 // 30625
        for W in (FrequencyWeights, AnalyticWeights, ProbabilityWeights, Weights)
            @test isapprox(BrownianDistanceVariance(; w = W(c))(Float64.(x)), 43 / 30625;
                           rtol = 1e-12)
        end
        # Whole frequencies give the sample that repeats each observation.
        rep = [x[t] for t in eachindex(x) for _ in 1:c[t]]
        @test isapprox(BrownianDistanceVariance()(Float64.(rep)), 43 / 30625; rtol = 1e-12)
        @test isapprox(BrownianDistanceVariance(; w = AnalyticWeights(big.(c)))(big.(x)),
                       43 // 30625; rtol = 1e-60)
        @test isapprox(BrownianDistanceVariance()(Float64.(x)), 21 / 20000; rtol = 1e-12)
        # A long sample against the double sum. The measure lies above the distance variance
        # of the weighted sample, and the gap has a closed form.
        T = 80
        y = randn(rng, T) ./ 50
        ew = eweights(1:T, 0.05)
        r = BrownianDistanceVariance(; w = ew)
        @test isapprox(r(y), bdv(y, ew); rtol = 1e-12)
        @test !isapprox(r(y), BrownianDistanceVariance()(y); rtol = 1e-3)
        @test isapprox(r(-y), r(y); rtol = 1e-12)
        @test isapprox(r(y .+ 1), r(y); rtol = 1e-10)
        p = ew ./ sum(ew)
        D = abs.(y .- y')
        A = D .- D * p .- (D * p)' .+ dot(p, D, p)
        dvar = sum(p .* A .^ 2 .* p')
        @test isapprox(r(y) - dvar, 2 * sum(p .* (D * p) .^ 2); rtol = 1e-10)
        # An observation of weight zero has no effect, whatever its return.
        for z in (1e6, NaN, Inf)
            w0 = AnalyticWeights([collect(ew); 0.0])
            @test isapprox(r(y), BrownianDistanceVariance(; w = w0)([y; z]); rtol = 1e-12)
            w0 = AnalyticWeights([0.0; collect(ew)])
            @test isapprox(r(y), BrownianDistanceVariance(; w = w0)([z; y]); rtol = 1e-12)
        end
        # The square of the sum of these integers is above the largest `Int64`. The functor divides
        # by the sum first, and this check guards that order. The models have a check of their own.
        big_w = FrequencyWeights(rand(rng, 0:3, T) .* 10^9)
        @test isapprox(BrownianDistanceVariance(; w = big_w)(y), bdv(y, Float64.(big_w));
                       rtol = 1e-12)
        # Weights that hold a range.
        @test isapprox(BrownianDistanceVariance(; w = AnalyticWeights(1:T))(y),
                       bdv(y, 1.0:T); rtol = 1e-12)
        # Weights that resolve against the returns.
        @test isapprox(BrownianDistanceVariance(; w = RampBrownianWeights())(y),
                       bdv(y, 1.0:T); rtol = 1e-12)
        # No weights and equal weights give the same bits.
        for w in (AnalyticWeights(fill(0.3, T)), FrequencyWeights(fill(2, T)), uweights(T))
            @test BrownianDistanceVariance(; w = w)(y) === BrownianDistanceVariance()(y)
        end
        # A constant series has no dispersion, and one observation has none either.
        for v in (0.1, -0.3)
            @test BrownianDistanceVariance(; w = ew)(fill(v, T)) === 0.0
        end
        @test BrownianDistanceVariance(; w = AnalyticWeights([0.0, 2.0]))([0.1, 0.2]) ===
              0.0
        # The type of the returns stays.
        @test isa(BrownianDistanceVariance(; w = AnalyticWeights(Float32[1, 2, 3]))(Float32[0.1,
                                                                                            0.2,
                                                                                            0.4]),
                  Float32)
    end
    @testset "Construction, factory and view" begin
        T = 20
        wv = AnalyticWeights(collect(1.0:T))
        own = AnalyticWeights(collect(T:-1.0:1))
        @test isnothing(BrownianDistanceVariance().w)
        @test_throws PO.IsEmptyError BrownianDistanceVariance(;
                                                              w = AnalyticWeights(Float64[]))
        @test_throws DomainError BrownianDistanceVariance(;
                                                          w = AnalyticWeights([1.0, -1.0]))
        @test_throws DimensionMismatch BrownianDistanceVariance(; w = wv)(ones(T + 1))
        @test_throws SingularFitError BrownianDistanceVariance(;
                                                               w = AnalyticWeights(zeros(T)))(ones(T))
        # The positional constructor takes the weights after the settings.
        rs = RiskMeasureSettings(; scale = 2.0)
        r = BrownianDistanceVariance(rs, wv, RSOCRiskExpression(), exact)
        @test r.w === wv &&
              r.formulation === RSOCRiskExpression() &&
              r.mean_distance === exact
        X = randn(rng, T, 3) ./ 50
        pr = LowOrderPrior(; X = X, mu = vec(mean(X; dims = 1)), sigma = cov(X), w = wv)
        pr0 = LowOrderPrior(; X = X, mu = pr.mu, sigma = pr.sigma)
        r = BrownianDistanceVariance()
        @test PO.factory(r, pr).w === wv
        @test PO.factory(r, pr0) === r
        @test PO.factory(BrownianDistanceVariance(; w = own), pr).w === own
        wp = fill(1 / 3, 3)
        @test isapprox(expected_risk(r, wp, pr), bdv(X * wp, wv); rtol = 1e-12)
        @test isapprox(expected_risk(r, wp, pr0), bdv(X * wp, ones(T)); rtol = 1e-12)
        v = PO.obs_weights_view(BrownianDistanceVariance(; w = wv), 3:7)
        @test v.w == wv[3:7]
    end

    # The models. The solver runs at tight tolerances, as in `test_18j_formulations.jl`.
    T, N = 24, 4
    X = randn(rng, T, N) .* [0.01 0.012 0.015 0.02] .+ [0.0002 0.0004 0.0008 0.0015]
    count = rand(rng, 0:3, T)
    count[1:4] .= (0, 1, 2, 3)
    pos = findall(!iszero, count)
    nx = ["A", "B", "C", "D"]
    rd = ReturnsResult(; nx = nx, X = X)
    function prior_of(X, w = nothing)
        return LowOrderPrior(; X = X, mu = vec(mean(X; dims = 1)), sigma = cov(X), w = w)
    end
    fw = FrequencyWeights(count)
    pr = prior_of(X, fw)
    pr0 = prior_of(X)
    slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                 check_sol = (; allow_local = true, allow_almost = true),
                 settings = Dict("verbose" => false, "tol_gap_abs" => 1e-10,
                                 "tol_gap_rel" => 1e-10, "tol_feas" => 1e-10))
    function solve(r, pr = pr; obj = MinimumRisk(), slv = slv)
        return optimise(MeanRisk(; r = r, obj = obj,
                                 opt = JuMPOptimiser(; pe = pr, slv = slv)), rd)
    end
    rows(m) = JuMP.num_constraints(m; count_variable_in_set_constraints = true)
    f = BrownianDistanceVariance(; w = fw)
    algs = [(a1, a2)
            for a1 in (QuadraticRiskExpression(), RSOCRiskExpression(),
                       SquaredSOCRiskExpression()) for a2 in (inequality, norm_one, exact)]
    ref = solve(BrownianDistanceVariance(; mean_distance = inequality))
    @testset "Each formulation states the weighted measure" begin
        # The weighted optimum is not the one of the unweighted sample.
        free = solve(BrownianDistanceVariance(; mean_distance = inequality), pr0)
        @test maximum(abs, free.w - ref.w) > 1e-2
        @test f(X * ref.w) < f(X * free.w)
        # The sample with each observation repeated, with no weights, is the same problem.
        rep = [t for t in 1:T for _ in 1:count[t]]
        two = solve(BrownianDistanceVariance(), prior_of(X[rep, :]))
        @test isapprox(two.w, ref.w; atol = 2e-4)
        @test isapprox(BrownianDistanceVariance()(X[rep, :] * ref.w), f(X * ref.w);
                       rtol = 1e-12)
        P = div(length(pos) * (length(pos) - 1), 2)
        for (a1, a2) in algs
            res = solve(BrownianDistanceVariance(; formulation = a1, mean_distance = a2))
            @test isa(res.retcode, OptimisationSuccess)
            @test isapprox(res.w, ref.w; atol = 2e-4)
            x = X * res.w
            m = res.model
            @test isapprox(JuMP.value(m[:bdvariance_risk_1]), f(x); rtol = 5e-5)
            @test isapprox(JuMP.value(m[:risk]), f(x); rtol = 5e-5)
            @test isapprox(JuMP.value(m[:bdvariance_mu_1]), mean(x, fw); atol = 1e-8)
            # One distance for each pair of observations of positive weight, and each one is
            # the true distance at the minimum.
            d = JuMP.value.(m[a2 === exact ? :bdvariance_owa_d_1 : :Dt_1])
            @test length(d) == P
            @test maximum(abs,
                          d - [abs(x[pos[i]] - x[pos[j]]) for j in eachindex(pos)
                               for i in (j + 1):length(pos)]) < 1e-6
            @test length(m[:bdvariance_xc_1]) == length(pos)
            @test !haskey(m, :bdvariance_owa_a_1) && !haskey(m, :bdvariance_owa_lo_1)
        end
        # Weights in the measure win over the weights of the prior.
        own = AnalyticWeights(collect(1.0:T))
        res = solve(BrownianDistanceVariance(; w = own, mean_distance = exact))
        @test isapprox(JuMP.value(res.model[:bdvariance_risk_1]), bdv(X * res.w, own);
                       rtol = 5e-5)
        # Large integer weights give the model of the small ones. The products of two of them
        # and the square of their sum are above the largest `Int64`.
        large = FrequencyWeights(count .* 4 * 10^9)
        for a2 in (inequality, norm_one, exact)
            r1 = BrownianDistanceVariance(; w = fw, mean_distance = a2)
            r2 = BrownianDistanceVariance(; w = large, mean_distance = a2)
            one, two = solve(r1, pr0), solve(r2, pr0)
            @test isapprox(two.w, one.w; atol = 1e-6)
            key = a2 === exact ? :bdvariance_owa_d_1 : :Dt_1
            c1, c2 = map((one.model, two.model)) do m
                return JuMP.coefficient.(Ref(m[:bdvariance_md_ub_1]), m[key])
            end
            @test all(>(0), c2)
            @test isapprox(c2, c1; rtol = 1e-12)
        end
        # Weights that hold a range.
        for a2 in (inequality, norm_one, exact)
            r1 = BrownianDistanceVariance(; w = FrequencyWeights(1:T), mean_distance = a2)
            r2 = BrownianDistanceVariance(; w = FrequencyWeights(collect(1:T)),
                                          mean_distance = a2)
            @test isapprox(solve(r1).w, solve(r2).w; rtol = 1e-10)
        end
        # Weights that resolve against the returns of the prior.
        ramp = AnalyticWeights(collect(1.0:T))
        res = solve(BrownianDistanceVariance(; w = RampBrownianWeights(),
                                             mean_distance = exact))
        @test isapprox(res.w,
                       solve(BrownianDistanceVariance(; w = ramp, mean_distance = exact)).w;
                       atol = 1e-6)
        @test isapprox(JuMP.value(res.model[:bdvariance_risk_1]), bdv(X * res.w, ramp);
                       rtol = 5e-5)
        # One observation of positive weight has no pair and no dispersion.
        lone = prior_of(X, FrequencyWeights([t == 5 ? 2 : 0 for t in 1:T]))
        for (a1, a2) in algs
            res = solve(BrownianDistanceVariance(; formulation = a1, mean_distance = a2),
                        lone)
            @test isa(res.retcode, OptimisationSuccess)
            @test isapprox(sum(res.w), 1; rtol = 1e-6)
            @test abs(JuMP.value(res.model[:bdvariance_risk_1])) < 1e-8
        end
        # The case of the issue: the posterior weights of an entropy pooling prior.
        view = LinearConstraintEstimator(; val = "A == $(1.5 * maximum(abs, pr0.mu))")
        ep = EntropyPoolingPrior(; sets = UniverseSets(; dict = Dict("nx" => nx)),
                                 mu_views = view)
        post = prior(ep, rd)
        @test maximum(post.w) > 1.01 * minimum(post.w)
        res = solve(BrownianDistanceVariance(; mean_distance = exact), ep)
        @test isa(res.retcode, OptimisationSuccess)
        @test isapprox(JuMP.value(res.model[:bdvariance_risk_1]), bdv(X * res.w, post.w);
                       rtol = 5e-5)
        @test_throws ArgumentError solve(BrownianDistanceVariance(), ep)
        # HiGHS takes the quadratic form with linear rows.
        highs = Solver(; name = :highs, solver = HiGHS.Optimizer,
                       settings = Dict("log_to_console" => false))
        for a2 in (inequality, exact)
            res = solve(BrownianDistanceVariance(; mean_distance = a2); slv = highs)
            @test isa(res.retcode, OptimisationSuccess)
            @test isapprox(res.w, ref.w; atol = 2e-4)
            @test isapprox(JuMP.value(res.model[:risk]), f(X * res.w); rtol = 5e-5)
        end
        # A tracked measure reads the weights of the prior too, so its bound holds the weighted
        # value of the difference, or the difference of the weighted values.
        wb = [0.4, 0.3, 0.2, 0.1]
        gap = (w -> bdv(X * (w - wb), fw), w -> abs(bdv(X * w, fw) - bdv(X * wb, fw)))
        top = solve(NoRisk(); obj = MaximumReturn()).w
        for (a, g) in
            zip((IndependentVariableTracking(), DependentVariableTracking()), gap)
            r = RiskTrackingRiskMeasure(; tr = WeightsTracking(; w = wb),
                                        settings = RiskMeasureSettings(; ub = g(top) / 2),
                                        r = BrownianDistanceVariance(;
                                                                     mean_distance = inequality),
                                        tracking = a)
            res = solve(r; obj = MaximumReturn())
            @test isa(res.retcode, OptimisationSuccess)
            @test isapprox(g(res.w), g(top) / 2; rtol = 1e-4)
            @test isapprox(expected_risk(r, res.w, pr), g(res.w); rtol = 1e-10)
        end
    end
    @testset "A bound holds the weighted measure" begin
        lo = f(X * ref.w)
        for obj in (MaximumReturn(), MaximumRatio())
            top = f(X * solve(BrownianDistanceVariance(; mean_distance = inequality);
                      obj = obj).w)
            ub = (lo + top) / 2
            for (a1, a2) in algs
                res = solve(BrownianDistanceVariance(; formulation = a1, mean_distance = a2,
                                                     settings = RiskMeasureSettings(;
                                                                                    ub = ub));
                            obj = obj)
                @test isa(res.retcode, OptimisationSuccess)
                @test isapprox(f(X * res.w), ub; rtol = 1e-4)
                @test haskey(res.model, :bdvariance_dev_1)
            end
        end
    end
    @testset "The sorting network" begin
        # It takes no weights that differ, and the message names the forms that do.
        for a1 in
            (QuadraticRiskExpression(), RSOCRiskExpression(), SquaredSOCRiskExpression())
            @test_throws ArgumentError solve(BrownianDistanceVariance(; formulation = a1))
        end
        err = try
            solve(BrownianDistanceVariance())
        catch e
            sprint(showerror, e)
        end
        for a in (inequality, norm_one, exact)
            @test occursin(string(nameof(typeof(a))), err)
        end
        # Equal weights build the model of no weights, for every formulation.
        eq = prior_of(X, AnalyticWeights(fill(0.7, T)))
        for a2 in (network, inequality, norm_one, exact)
            r = BrownianDistanceVariance(; mean_distance = a2)
            one, none = solve(r, eq), solve(r, pr0)
            @test isa(one.retcode, OptimisationSuccess)
            @test isapprox(one.w, none.w; rtol = 1e-10)
            @test JuMP.num_variables(one.model) == JuMP.num_variables(none.model)
            @test rows(one.model) == rows(none.model)
        end
        # The sizes of the models with no weights.
        K = length(PO.sorting_network(BitonicMerge(), T))
        base = N + 2
        for (a2, n) in ((network, T + 2 * K), (inequality, div(T * (T - 1), 2)),
                        (norm_one, div(T * (T - 1), 2)), (exact, 3 * T))
            m = solve(BrownianDistanceVariance(; mean_distance = a2), pr0).model
            @test JuMP.num_variables(m) == base + n
        end
    end
    @testset "Two measures in one model both count" begin
        w1, w2 = AnalyticWeights(collect(1.0:T)), AnalyticWeights(collect(T:-1.0:1))
        r1 = BrownianDistanceVariance(; w = w1, mean_distance = exact)
        r2 = BrownianDistanceVariance(; w = w2, mean_distance = inequality,
                                      settings = RiskMeasureSettings(; scale = 3.0))
        res = @test_logs(min_level = Logging.Warn, solve([r1, r2]))
        @test isa(res.retcode, OptimisationSuccess)
        x = X * res.w
        @test length(res.model[:risk_vec]) == 2
        @test isapprox(JuMP.value(res.model[:bdvariance_risk_1]), bdv(x, w1); rtol = 5e-5)
        @test isapprox(JuMP.value(res.model[:bdvariance_risk_2]), bdv(x, w2); rtol = 5e-5)
        @test isapprox(JuMP.value(res.model[:risk]), bdv(x, w1) + 3 * bdv(x, w2);
                       rtol = 5e-5)
        # The bound of the second measure holds, and it had no effect before.
        ub = (f(X * ref.w) + f(X * solve(NoRisk(); obj = MaximumReturn()).w)) / 2
        bnd = BrownianDistanceVariance(; mean_distance = exact,
                                       settings = RiskMeasureSettings(; ub = ub))
        res = solve([r1, bnd]; obj = MaximumReturn())
        @test isa(res.retcode, OptimisationSuccess)
        @test isapprox(f(X * res.w), ub; rtol = 1e-4)
        @test !haskey(res.model, :bdvariance_dev_1)
        @test haskey(res.model, :bdvariance_dev_2)
    end
end
