# The functor of the distributionally robust measures gives the robust value of the definition
# (#2781). The value at a fixed portfolio is checked against the dual programme of the measure,
# written out entry by entry and solved by HiGHS, a reference that shares no code with the
# library. The functor at the optimum of an optimisation is checked against the risk expression
# of the model. A Frontier on a robust measure spans the robust risk of its two corners.
using HiGHS, Clarabel, JuMP, LinearAlgebra, StableRNGs, StatsBase

const PO = PortfolioOptimisers

# The programme of Equation 27 at a fixed `w`, with one support dual for each observation, each
# asset and each piece, solved as a linear programme. `y` is the series of the rows and `A` the
# ambiguity matrix of the transport term.
function _fixed_w_programme(alpha, l, radius, y, w, A; ow = nothing)
    T, N = size(A)
    m = Model(HiGHS.Optimizer)
    set_silent(m)
    a1 = -1.0
    b1 = l
    a2 = -1 - l / alpha
    b2 = l * (1 - 1 / alpha)
    @variable(m, lb)
    @variable(m, tau)
    @variable(m, s[1:T])
    @variable(m, u[1:T, 1:N] >= 0)
    @variable(m, v[1:T, 1:N] >= 0)
    @constraint(m, [t = 1:T], b1 * tau + a1 * y[t] + A[t, :]' * u[t, :] <= s[t])
    @constraint(m, [t = 1:T], b2 * tau + a2 * y[t] + A[t, :]' * v[t, :] <= s[t])
    @constraint(m, [t = 1:T, j = 1:N], -u[t, j] - a1 * w[j] <= lb)
    @constraint(m, [t = 1:T, j = 1:N], u[t, j] + a1 * w[j] <= lb)
    @constraint(m, [t = 1:T, j = 1:N], -v[t, j] - a2 * w[j] <= lb)
    @constraint(m, [t = 1:T, j = 1:N], v[t, j] + a2 * w[j] <= lb)
    p = isnothing(ow) ? fill(1 / T, T) : ow ./ sum(ow)
    @objective(m, Min, radius * lb + p' * s)
    optimize!(m)
    return termination_status(m) == MOI.OPTIMAL ? objective_value(m) : -Inf
end

const _hgs2781 = Solver(; name = :highs, solver = HiGHS.Optimizer,
                        check_sol = (; allow_local = true, allow_almost = true),
                        settings = Dict("log_to_console" => false))
const _clr2781 = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                        check_sol = (; allow_local = true, allow_almost = true),
                        settings = Dict("verbose" => false, "tol_gap_abs" => 1e-10,
                                        "tol_gap_rel" => 1e-10, "tol_feas" => 1e-10))

@testset "Distributionally robust measures: the functor is the robust value (#2781)" begin
    @testset "The value at a fixed portfolio is the dual programme" begin
        rng = StableRNG(2781)
        nneg = 0
        for _ in 1:150
            T = rand(rng, 5:40)
            N = rand(rng, 1:6)
            X = 0.03 .* randn(rng, T, N) .+ 0.001
            # An observation outside the support makes an entry of the ambiguity matrix
            # negative, and the programme then reads the other end of the support interval.
            if rand(rng) < 0.2
                X[rand(rng, 1:T), rand(rng, 1:N)] = rand(rng, (-1.3, 1.3))
            end
            w = rand(rng) < 0.5 ? rand(rng, N) : randn(rng, N)
            w ./= sum(abs, w)
            alpha = rand(rng, (0.01, 0.05, 0.2, 0.5, 0.9))
            l = rand(rng, (0.1, 1.0, 3.0))
            radius = rand(rng, (1e-4, 1e-3, 0.02, 0.2, 2.0))
            p = rand(rng) < 0.3 ? rand(rng, T) : nothing
            ow = isnothing(p) ? nothing : pweights(p)
            x = X * w
            r = DistributionallyRobustConditionalValueatRisk(; alpha = alpha, l = l,
                                                             r = radius, w = ow)
            ref = _fixed_w_programme(alpha, l, radius, x, w, X .+ 1; ow = p)
            val = r(w, X)
            nneg += isinf(ref)
            @test isequal(val, ref) || isapprox(val, ref; rtol = 1e-9, atol = 1e-12)
            # The gain tail of a range reads the negated returns and `1 .- X`.
            ref = _fixed_w_programme(alpha, l, radius, -x, w, 1 .- X; ow = p)
            val = PO.gain_tail_risk(r, w, X, nothing)
            @test isequal(val, ref) || isapprox(val, ref; rtol = 1e-9, atol = 1e-12)
            # The drawdown twin reads the portfolio drawdown in its rows and the drawdowns of
            # the assets in its transport term.
            rd = DistributionallyRobustConditionalDrawdownatRisk(; alpha = alpha, l = l,
                                                                 r = radius, w = ow)
            ref = _fixed_w_programme(alpha, l, radius, PO.absolute_drawdown_vec(x), w,
                                     PO.absolute_drawdown_arr(X) .+ 1; ow = p)
            val = rd(w, X)
            @test isequal(val, ref) || isapprox(val, ref; rtol = 1e-9, atol = 1e-12)
        end
        # Some samples lie so far outside the support that the ball holds no distribution.
        @test nneg > 0
    end

    @testset "An empty ball gives minus infinity, and an exact zero slope its edge" begin
        # One entry of -0.5 in the ambiguity matrix over two observations puts the mean
        # distance to the support at 0.25. A radius below it leaves the ball empty, a radius
        # equal to it makes the dual flat past the largest weight.
        X = [-1.5 0.01; 0.02 -0.01]
        w = [0.5, 0.5]
        for (radius, val) in ((0.1, -Inf), (0.25, nothing), (0.5, nothing))
            r = DistributionallyRobustConditionalValueatRisk(; alpha = 0.5, l = 1.0,
                                                             r = radius)
            ref = _fixed_w_programme(0.5, 1.0, radius, X * w, w, X .+ 1)
            if isnothing(val)
                @test isapprox(r(w, X), ref; rtol = 1e-12)
            else
                @test r(w, X) == val
                @test isinf(ref)
            end
        end
        # A large radius makes the smallest multiplier optimal, the equally weighted limit
        # of Proposition 7.2.
        X = 0.02 .* randn(StableRNG(27811), 30, 3)
        w = [0.2, 0.3, 0.5]
        r = DistributionallyRobustConditionalValueatRisk(; alpha = 0.05, l = 1.0, r = 50.0)
        @test isapprox(r(w, X), _fixed_w_programme(0.05, 1.0, 50.0, X * w, w, X .+ 1);
                       rtol = 1e-12)
    end

    @testset "The cutting plane ends when the crossing leaves the bracket" begin
        # A crossing at or past an end of the bracket can only come from the rounding of the
        # arithmetic. The search then keeps the least value it holds.
        f(x) = (abs(x), sign(x))
        @test PO.convex_line_minimum(f, -1.0, 1.0, -1.0, 1.0, 1.0, 1.0) == 0.0
        @test PO.convex_line_minimum(f, 0.0, 0.0, -1.0, 1.0, -5.0, 1.0) == -5.0
    end

    @testset "The value in another precision" begin
        X = 0.02 .* randn(StableRNG(27812), 25, 4) .+ 0.001
        w = [0.4, 0.3, 0.2, 0.1]
        r = DistributionallyRobustConditionalValueatRisk(; alpha = 0.1, l = 2.0, r = 1e-3)
        v = r(w, X)
        @test r(big.(w), big.(X)) isa BigFloat
        @test isapprox(r(big.(w), big.(X)), v; rtol = 1e-12)
        # The type comes from the data and the parameters together.
        @test r(Float32.(w), Float32.(X)) isa Float64
        r32 = DistributionallyRobustConditionalValueatRisk(; alpha = 0.1f0, l = 2.0f0,
                                                           r = 1.0f-3)
        @test r32(Float32.(w), Float32.(X)) isa Float32
        @test isapprox(r32(Float32.(w), Float32.(X)), v; rtol = 1e-4)
    end

    @testset "A fee moves the rows only" begin
        X = 0.02 .* randn(StableRNG(27813), 30, 3) .+ 0.001
        w = [0.5, 0.3, 0.2]
        fees = Fees(; l = 0.001)
        r = DistributionallyRobustConditionalValueatRisk(; alpha = 0.05, l = 1.0, r = 1e-3)
        @test isapprox(r(w, X, fees),
                       _fixed_w_programme(0.05, 1.0, 1e-3, PO.calc_net_returns(w, X, fees),
                                          w, X .+ 1); rtol = 1e-10)
        @test isapprox(expected_risk(r, w, X, fees), r(w, X, fees))
        # A constant shift of the rows moves the value at the rate `1 + l`.
        c = 0.003
        @test isapprox(PO.robust_tail_risk(r, X * w .+ c, w, X, 1.0),
                       r(w, X) - PO.translation_rate(r) * c; rtol = 1e-10)
        @test PO.translation_rate(r) == 2.0
        @test PO.translation_rate(ConditionalValueatRisk()) == 1
    end

    @testset "The measures read the weights and the scenarios" begin
        x = randn(StableRNG(27814), 20)
        for r in (DistributionallyRobustConditionalValueatRisk(),
                  DistributionallyRobustConditionalValueatRiskRange(),
                  DistributionallyRobustConditionalDrawdownatRisk())
            @test PO.risk_input_kind(r) isa PO.WeightsReturnsFeesInput
            @test !PO.supports_precomputed_returns(r)
            @test_throws ArgumentError r(x)
        end
        g = GenericValueatRiskRange(; loss = DistributionallyRobustConditionalValueatRisk())
        @test PO.risk_input_kind(g) isa PO.WeightsReturnsFeesInput
        @test PO.risk_input_kind(GenericValueatRiskRange()) isa PO.NetReturnsInput
        @test_throws ArgumentError g(x)
        # Only a range whose two tails move at the same rate cancels a constant fee.
        @test PO.cancels_constant_fee(DistributionallyRobustConditionalValueatRiskRange())
        @test !PO.cancels_constant_fee(DistributionallyRobustConditionalValueatRiskRange(;
                                                                                         l_b = 2.0))
        @test !PO.cancels_constant_fee(g)
        @test PO.cancels_constant_fee(GenericValueatRiskRange(;
                                                              loss = DistributionallyRobustConditionalValueatRisk(),
                                                              gain = DistributionallyRobustConditionalValueatRisk()))
        @test PO.cancels_constant_fee(GenericValueatRiskRange())
    end

    rng = StableRNG(2778)
    X = 0.02 .* randn(rng, 60, 6) .+ [0.002 0.001 0.0 -0.001 0.0015 0.0005]
    pr = prior(EmpiricalPrior(), X)
    p = collect(range(0.2, 1.0; length = size(X, 1)))
    wp = pweights(p)
    prw = PO.LowOrderPrior(; X = pr.X, mu = pr.mu, sigma = pr.sigma, w = wp)
    drc(; kw...) = DistributionallyRobustConditionalValueatRisk(; alpha = 0.05, l = 1.0,
                                                                r = 1e-3, kw...)
    drd(; kw...) = DistributionallyRobustConditionalDrawdownatRisk(; alpha = 0.1, l = 1.0,
                                                                   r = 1e-3, kw...)
    drr(; kw...) = DistributionallyRobustConditionalValueatRiskRange(; alpha = 0.05,
                                                                     beta = 0.1, l_a = 1.0,
                                                                     l_b = 2.0, r_a = 1e-3,
                                                                     r_b = 2e-3, kw...)
    solve(r, pe; obj = MinimumRisk(), slv = _hgs2781, kw...) = optimise(MeanRisk(; r = r,
                                                                                 obj = obj,
                                                                                 opt = JuMPOptimiser(;
                                                                                                     pe = pe,
                                                                                                     slv = slv,
                                                                                                     kw...)))
    short = (; wb = WeightBounds(; lb = -1, ub = 1), sbgt = 1, bgt = 1)

    @testset "The functor at the optimum is the risk expression of the model" begin
        # The parity cases of #2778. The risk expression of a ratio is homogenised, so it is
        # divided by the scale `k` of the model.
        cases = (("cvar", drc(), pr, MinimumRisk(), (;)),
                 ("cvar r = 0.02", drc(; r = 0.02), pr, MinimumRisk(), (;)),
                 ("cvar short", drc(), pr, MinimumRisk(), short),
                 ("cvar ratio", drc(), pr, MaximumRatio(), (;)),
                 ("cvar weighted", drc(; w = wp), pr, MinimumRisk(), (;)),
                 ("cvar prior weights", drc(), prw, MinimumRisk(), (;)),
                 ("cdar", drd(), pr, MinimumRisk(), (;)),
                 ("cdar weighted", drd(; w = wp), pr, MinimumRisk(), (;)),
                 ("cdar short", drd(), pr, MinimumRisk(), short),
                 ("range", drr(), pr, MinimumRisk(), (;)),
                 ("range weighted", drr(; w = wp), pr, MinimumRisk(), (;)),
                 ("generic range",
                  GenericValueatRiskRange(; loss = drc(), gain = drc(; l = 2.0)), pr,
                  MinimumRisk(), (;)))
        for (name, r, pe, obj, kw) in cases
            sol = solve(r, pe; obj = obj, kw...)
            k = obj isa MaximumRatio ? JuMP.value(sol.model[:k]) : 1.0
            @test isapprox(expected_risk(r, sol.w, pe), JuMP.value(sol.model[:risk]) / k;
                           rtol = 1e-8)
        end
        # Several measures: each functor is the expression of its own entry.
        sol = solve([drc(), Variance(),
                     drd(; settings = RiskMeasureSettings(; scale = 2.0))], pr;
                    slv = _clr2781)
        @test isapprox(expected_risk(drc(), sol.w, pr),
                       JuMP.value(sol.model[:drcvar_risk_1]); rtol = 1e-6)
        @test isapprox(expected_risk(drd(), sol.w, pr),
                       JuMP.value(sol.model[:drcdar_risk_3]); rtol = 1e-6)
        sol = solve([drr(), ConditionalValueatRisk(), drc(; alpha = 0.1)], pr)
        @test isapprox(expected_risk(drr(), sol.w, pr),
                       JuMP.value(sol.model[:drcvar_range_risk_1]); rtol = 1e-8)
        @test isapprox(expected_risk(drc(; alpha = 0.1), sol.w, pr),
                       JuMP.value(sol.model[:drcvar_risk_3]); rtol = 1e-8)
    end

    @testset "A Frontier spans the robust risk of its two corners" begin
        # The reproduction of #2781: the low end of the span was the plain CVaR of the
        # minimum risk portfolio, below the robust minimum, so the first point was infeasible.
        for (r, rf) in
            ((drc(; settings = RiskMeasureSettings(; ub = Frontier(; N = 4))), drc()),
             (drd(; settings = RiskMeasureSettings(; ub = Frontier(; N = 4))), drd()))
            res = solve(r, pr; obj = MaximumReturn(), slv = _clr2781)
            @test all(w -> all(isfinite, w), res.w)
            lo = solve(rf, pr; slv = _clr2781)
            hi = solve(rf, pr; obj = MaximumReturn(), slv = _clr2781)
            rks = [expected_risk(rf, w, pr) for w in res.w]
            @test isapprox(first(rks), expected_risk(rf, lo.w, pr); rtol = 1e-5)
            @test isapprox(last(rks), expected_risk(rf, hi.w, pr); rtol = 1e-5)
            @test issorted(rks)
            rts = [expected_return(ArithmeticReturn(), w, pr) for w in res.w]
            @test issorted(rts)
            @test isapprox(last(rts), expected_return(ArithmeticReturn(), hi.w, pr);
                           rtol = 1e-5)
        end
    end
end
