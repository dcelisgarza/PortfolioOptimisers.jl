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

# The programme is infeasible in its primal when the ball holds no distribution on the support,
# and its dual is then unbounded: the functor raises a `SingularFitError` there (#2782). Elsewhere
# the functor is the optimum of the programme.
function _test_robust_value(f, ref)
    if isinf(ref)
        @test_throws SingularFitError f()
    else
        @test isapprox(f(), ref; rtol = 1e-9, atol = 1e-12)
    end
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
            nneg += isinf(ref)
            _test_robust_value(() -> r(w, X), ref)
            # The gain tail of a range reads the negated returns and `1 .- X`.
            ref = _fixed_w_programme(alpha, l, radius, -x, w, 1 .- X; ow = p)
            _test_robust_value(() -> PO.gain_tail_risk(r, w, X, nothing), ref)
            # The drawdown twin reads the portfolio drawdown in its rows and the drawdowns of
            # the assets in its transport term.
            rd = DistributionallyRobustConditionalDrawdownatRisk(; alpha = alpha, l = l,
                                                                 r = radius, w = ow)
            ref = _fixed_w_programme(alpha, l, radius, PO.absolute_drawdown_vec(x), w,
                                     PO.absolute_drawdown_arr(X) .+ 1; ow = p)
            _test_robust_value(() -> rd(w, X), ref)
        end
        # Some samples lie so far outside the support that the ball holds no distribution,
        # and there the functor refuses the value (#2782).
        @test nneg > 0
    end

    @testset "An empty ball raises, and a radius equal to the distance gives its edge" begin
        # One entry of -0.5 in the ambiguity matrix over two observations puts the mean
        # distance to the support at 0.25. A radius below it leaves the ball empty, a radius
        # equal to it holds the projected sample alone (#2782).
        X = [-1.5 0.01; 0.02 -0.01]
        w = [0.5, 0.5]
        for radius in (0.1, 0.25, 0.5)
            r = DistributionallyRobustConditionalValueatRisk(; alpha = 0.5, l = 1.0,
                                                             r = radius)
            ref = _fixed_w_programme(0.5, 1.0, radius, X * w, w, X .+ 1)
            if radius < 0.25
                @test isinf(ref)
                err = try
                    r(w, X)
                catch e
                    e
                end
                @test err isa SingularFitError
                @test occursin("r = $(radius)", err.msg)
                @test occursin("observation 1", err.msg) && occursin("asset 1", err.msg)
                @test occursin("0.25", err.msg)
            else
                @test isapprox(r(w, X), ref; rtol = 1e-12)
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
        @test PO.convex_line_minimum(f, -1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 10) ==
              (0.0, 0.0, 0.0, 0.0, 0.0)
        @test first(PO.convex_line_minimum(f, 0.0, 0.0, -1.0, 1.0, -5.0, 1.0, 10)) == -5.0
    end

    @testset "The count of pieces bounds the cutting plane, and a bound that runs out warns" begin
        @test PO.robust_tail_piece_bound(1, 1) == 3
        @test PO.robust_tail_piece_bound(10, 2) == 5 * 46
        @test PO.robust_tail_piece_bound(10^6, 10^4) ==
              20001 * (div(10^6 * (10^6 - 1), 2) + 1)
        @test PO.robust_tail_piece_bound(10^9, 10^6) == typemax(Int)
        # A function with more pieces than the bound states stops at the bound, keeps the
        # least value it holds, and warns.
        g(x) = (x^2, 2x)
        v = @test_logs (:warn, r"did not end") PO.convex_line_minimum(g, -1.0, 1.0, -2.0,
                                                                      2.0, 4.0, 4.0, 2)
        @test first(v) == 0.0625
    end

    @testset "A step of the rounding at the bound gives no warning" begin
        # The search is at its minimum after `robust_tail_piece_bound(1, 1)` steps. The crossing
        # of the last bracket is outside it for the first two rows. For the last two it is
        # inside a bracket of one or two rounding steps, at the value (#3259).
        for (a, l, rad, y) in
            ((1e-4, 1e-6, 0.02, 0.12), (1e-3, 0.01, 0.02, 0.03), (1e-4, 1e-6, 1e-3, 0.14),
             (1e-4, 0.01, 1e-3, 0.14))
            r = DistributionallyRobustConditionalValueatRisk(; alpha = a, l = l, r = rad)
            X = fill(y, 1, 1)
            v = @test_logs min_level = Base.CoreLogging.Warn r([1.0], X)
            @test isapprox(v, r(big.([1.0]), big.(X)); atol = 1e-16)
        end
        # A search that has not ended still warns when the bound is one step too small.
        h(x) = (max(-x, 0.25x - 0.5, x - 2), x < 0.4 ? -1.0 : x < 2 ? 0.25 : 1.0)
        @test_logs min_level = Base.CoreLogging.Warn PO.convex_line_minimum(h, -4.0, 4.0,
                                                                            -1.0, 4.0, 2.0,
                                                                            1.0, 3)
        v = @test_logs (:warn, r"did not end") PO.convex_line_minimum(h, -4.0, 4.0, -1.0,
                                                                      4.0, 2.0, 1.0, 1)
        @test first(v) > -0.4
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

# The robust programme of the returns `X * w` over a long-only book with a budget of one,
# written as Equation 27 reads it, on the raw sample. It is the definition also when an
# observation lies outside the support, and HiGHS solves it as one linear programme.
function _raw_programme_optimum(alpha, l, radius, X, A, y; ow = nothing)
    T, N = size(A)
    m = Model(HiGHS.Optimizer)
    set_silent(m)
    a1, b1, a2, b2 = -1.0, l, -1 - l / alpha, l * (1 - 1 / alpha)
    @variable(m, w[1:N] >= 0)
    @constraint(m, sum(w) == 1)
    @variable(m, lb)
    @variable(m, tau)
    @variable(m, s[1:T])
    @variable(m, u[1:T, 1:N] >= 0)
    @variable(m, v[1:T, 1:N] >= 0)
    yw = y(w)
    @constraint(m, [t = 1:T], b1 * tau + a1 * yw[t] + A[t, :]' * u[t, :] <= s[t])
    @constraint(m, [t = 1:T], b2 * tau + a2 * yw[t] + A[t, :]' * v[t, :] <= s[t])
    @constraint(m, [t = 1:T, j = 1:N], u[t, j] + a1 * w[j] <= lb)
    @constraint(m, [t = 1:T, j = 1:N], -u[t, j] - a1 * w[j] <= lb)
    @constraint(m, [t = 1:T, j = 1:N], v[t, j] + a2 * w[j] <= lb)
    @constraint(m, [t = 1:T, j = 1:N], -v[t, j] - a2 * w[j] <= lb)
    p = isnothing(ow) ? fill(1 / T, T) : ow ./ sum(ow)
    @objective(m, Min, radius * lb + p' * s)
    optimize!(m)
    return termination_status(m), objective_value(m), value.(w)
end

@testset "A sample outside the support of the ball (#2782)" begin
    # The reproductions of #2782. Each was unbounded below before the fix: the solver
    # reported a dual infeasible model, or an objective near -1e12 at an ALMOST status.
    rng = StableRNG(270)
    X = 0.02 .* randn(rng, 250, 20) .+ 0.0005 .* randn(rng, 1, 20)
    D = PO.absolute_drawdown_arr(X) .+ 1
    Xn = copy(X)
    Xn[5, 2] = -1.5
    Xg = copy(X)
    Xg[7, 2] = 1.5
    t, j = Tuple(argmin(D))
    solve(r, X) = optimise(MeanRisk(; r = r, obj = MinimumRisk(),
                                    opt = JuMPOptimiser(; pe = prior(EmpiricalPrior(), X),
                                                        slv = _clr2781)))
    function refusal(f)
        return try
            f()
            nothing
        catch e
            e
        end
    end
    w = fill(1 / 20, 20)
    # The distance of each sample to the support, as the library sums it. A radius one
    # rounding below it is refused, because the ball is then empty.
    dist(A, ow = nothing) = PO.robust_tail_support_distance(Inf, A, ow)
    @test dist(Xn .+ 1) == 0.5 / 250
    @test isapprox(dist(D), sum(x -> max(-x, 0), D) / 250; rtol = 1e-14)
    for (R, Xs, t, j, dbar) in
        ((DistributionallyRobustConditionalDrawdownatRisk, X, t, j, dist(D)),
         (DistributionallyRobustConditionalValueatRisk, Xn, 5, 2, dist(Xn .+ 1)),
         (r -> DistributionallyRobustConditionalValueatRiskRange(; r_a = 1e-3, r_b = r), Xg,
          7, 2, dist(1 .- Xg)))
        rm = if R === DistributionallyRobustConditionalDrawdownatRisk ||
                R === DistributionallyRobustConditionalValueatRisk
            R(; r = 1e-3)
        else
            R(1e-3)
        end
        # A radius below the mean distance to the support leaves the ball empty: the build
        # and the functor refuse it, and name the farthest observation and asset.
        for err in (refusal(() -> solve(rm, Xs)), refusal(() -> expected_risk(rm, w, Xs)))
            @test err isa SingularFitError
            @test occursin("observation $t", err.msg) && occursin("asset $j", err.msg)
            @test occursin("r = 0.001", err.msg)
        end
        # At a radius of the distance, and above it, the optimum is finite, and the functor
        # at the optimum is the risk expression of the model.
        for radius in (dbar, dbar + 0.01)
            rm = if R === DistributionallyRobustConditionalDrawdownatRisk ||
                    R === DistributionallyRobustConditionalValueatRisk
                R(; r = radius)
            else
                R(radius)
            end
            sol = solve(rm, Xs)
            val = JuMP.value(sol.model[:risk])
            @test isfinite(val)
            @test isapprox(expected_risk(rm, sol.w, Xs), val; rtol = 1e-6)
        end
    end

    # The value pins the definition: the optimum of the raw programme, on a return below
    # -100 %, on a gain above +100 % (the gain tail reads -X), and on a drawdown past -100 %.
    rng = StableRNG(27820)
    X = 0.02 .* randn(rng, 40, 5) .+ 0.001
    Xn = copy(X)
    Xn[5, 2] = -1.5
    Xn[9, 4] = -1.1
    Xg = copy(X)
    Xg[7, 2] = 1.5
    Xd = copy(X)
    Xd[11:12, 4] .= -0.6
    Dd = PO.absolute_drawdown_arr(Xd) .+ 1
    p = collect(range(0.2, 1.0; length = 40))
    for ow in (nothing, p)
        q = isnothing(ow) ? fill(1 / 40, 40) : ow ./ sum(ow)
        wts = isnothing(ow) ? nothing : pweights(ow)
        dn = PO.robust_tail_support_distance(Inf, Xn .+ 1, wts)
        @test isapprox(dn, 0.5 * q[5] + 0.1 * q[9]; rtol = 1e-14)
        for radius in (dn, dn + 0.005)
            st, ref, wref = _raw_programme_optimum(0.05, 1.0, radius, Xn, Xn .+ 1,
                                                   w -> Xn * w; ow = ow)
            @test st == MOI.OPTIMAL
            rm = DistributionallyRobustConditionalValueatRisk(; r = radius, w = wts)
            sol = optimise(MeanRisk(; r = rm, obj = MinimumRisk(),
                                    opt = JuMPOptimiser(; pe = prior(EmpiricalPrior(), Xn),
                                                        slv = _hgs2781)))
            @test isapprox(JuMP.value(sol.model[:risk]), ref; atol = 1e-10)
            @test isapprox(sol.w, wref; atol = 1e-6)
            @test isapprox(rm(sol.w, Xn), ref; atol = 1e-10)
        end
        # The gain tail of a range reads -X and 1 - X.
        dg = 0.5 * q[7]
        st, ref, wref = _raw_programme_optimum(0.05, 1.0, dg + 0.001, Xg, 1 .- Xg,
                                               w -> -Xg * w; ow = ow)
        @test st == MOI.OPTIMAL
        rm = DistributionallyRobustConditionalValueatRisk(; r = dg + 0.001, w = wts)
        @test isapprox(PO.gain_tail_risk(rm, wref, Xg, nothing), ref; atol = 1e-10)
        # The drawdown twin, at the weights of its own optimum.
        dd = sum(q .* vec(sum(x -> max(-x, 0), Dd; dims = 2)))
        rm = DistributionallyRobustConditionalDrawdownatRisk(; r = dd + 0.005, w = wts)
        sol = optimise(MeanRisk(; r = rm, obj = MinimumRisk(),
                                opt = JuMPOptimiser(; pe = prior(EmpiricalPrior(), Xd),
                                                    slv = _hgs2781)))
        ref = _fixed_w_programme(0.05, 1.0, dd + 0.005,
                                 PO.absolute_drawdown_vec(Xd * sol.w), sol.w, Dd; ow = ow)
        @test isapprox(JuMP.value(sol.model[:risk]), ref; atol = 1e-10)
        @test isapprox(rm(sol.w, Xd), ref; atol = 1e-10)
    end

    # An observation of zero weight holds no mass, so it adds nothing to the distance, and a
    # radius below its distance still builds.
    p0 = ones(40)
    p0[5] = 0.0
    p0[9] = 0.0
    rm = DistributionallyRobustConditionalValueatRisk(; r = 1e-3, w = pweights(p0))
    st, ref, _ = _raw_programme_optimum(0.05, 1.0, 1e-3, Xn, Xn .+ 1, w -> Xn * w; ow = p0)
    sol = optimise(MeanRisk(; r = rm, obj = MinimumRisk(),
                            opt = JuMPOptimiser(; pe = prior(EmpiricalPrior(), Xn),
                                                slv = _hgs2781)))
    @test isapprox(JuMP.value(sol.model[:risk]), ref; atol = 1e-10)
    @test isapprox(rm(sol.w, Xn), ref; atol = 1e-10)
    # Inside the support too: an observation of zero weight with the largest loss takes
    # nothing from the tail, and the tail fills from the observations after it.
    Xz = copy(X)
    Xz[3, :] .= -0.5
    p0 = ones(40)
    p0[3] = 0.0
    rm = DistributionallyRobustConditionalValueatRisk(; r = 1e-3, w = pweights(p0))
    st, ref, _ = _raw_programme_optimum(0.05, 1.0, 1e-3, Xz, Xz .+ 1, w -> Xz * w; ow = p0)
    sol = optimise(MeanRisk(; r = rm, obj = MinimumRisk(),
                            opt = JuMPOptimiser(; pe = prior(EmpiricalPrior(), Xz),
                                                slv = _hgs2781)))
    @test isapprox(JuMP.value(sol.model[:risk]), ref; atol = 1e-10)
    @test isapprox(rm(sol.w, Xz), ref; atol = 1e-10)
    @test isapprox(rm(sol.w, Xz),
                   DistributionallyRobustConditionalValueatRisk(; r = 1e-3)(sol.w,
                                                                            Xz[setdiff(1:40,
                                                                                       3),
                                                                               :]);
                   rtol = 1e-12)
    # The farthest entry that the error names is one of an observation with weight.
    p0 = ones(40)
    p0[5] = 0.0
    rm = DistributionallyRobustConditionalValueatRisk(; r = 1e-3, w = pweights(p0))
    err = refusal(() -> rm(fill(0.2, 5), Xn))
    @test err isa SingularFitError
    @test occursin("observation 9", err.msg) && occursin("asset 4", err.msg)
end

@testset "A ball that holds no distribution fails the solve, so it falls back (#2782)" begin
    # The distance of a sample to the support is a value of the window. The review of #2820
    # found that its refusal, a `DomainError`, went past the fallback chain of a solve, where
    # the unbounded model had failed the solve before. The refusal is now a
    # `SingularFitError`, which the solve reads as the failure of the window (#2708).
    X = 0.02 .* randn(StableRNG(27822), 60, 4) .+ 0.001
    X[5, 2] = -1.5
    rd = ReturnsResult(; nx = string.(1:4), X = X)
    for r in (DistributionallyRobustConditionalValueatRisk(; r = 1e-3),
              DistributionallyRobustConditionalDrawdownatRisk(; r = 1e-3),
              DistributionallyRobustConditionalValueatRiskRange(; r_a = 1e-3, r_b = 1e-3))
        heads = (fb -> MeanRisk(; r = r, obj = MinimumRisk(),
                                opt = JuMPOptimiser(; slv = _clr2781), fb = fb),
                 fb -> HierarchicalRiskParity(; r = r, fb = fb))
        for mk in heads
            res = optimise(mk(nothing), rd)
            @test isa(res.retcode, OptimisationFailure)
            @test all(isnan, res.w)
            # The drawdown of asset 2 stays outside the support after observation 5, so its
            # farthest entry can be a later observation.
            @test occursin("the robust value does not exist", res.retcode.res)
            @test occursin("and asset 2 lies farthest", res.retcode.res)
            # The fallback chain runs, in a solve and in the step of a Pipeline.
            resf = optimise(mk(EqualWeighted()), rd)
            @test resf.w == fill(0.25, 4)
            @test isa(resf.fb[1][2].retcode, OptimisationFailure)
            @test fit(Pipeline(; steps = (mk(EqualWeighted()),)), rd).w == fill(0.25, 4)
        end
    end
    # A radius above the distance keeps the solve.
    r = DistributionallyRobustConditionalValueatRisk(; r = 0.02)
    @test isa(optimise(MeanRisk(; r = r, obj = MinimumRisk(),
                                opt = JuMPOptimiser(; slv = _clr2781)), rd).retcode,
              OptimisationSuccess)
end
