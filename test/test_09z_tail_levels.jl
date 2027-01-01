# The levels zero and one of the tail measures (#2901, #2903). Each expected value is computed by
# hand from the definition of the measure on five observations.
using PortfolioOptimisers, StatsBase, Clarabel, HiGHS, JuMP, Test
# A formulation of a user, with no method of `assert_quantile_level`.
struct OpenLevelFormulation <: PortfolioOptimisers.AbstractValueatRiskFormulation end
@testset "The tail measures at the levels zero and one" begin
    PO = PortfolioOptimisers
    x = [0.02, -0.03, 0.01, 0.05, -0.01]     # drawdowns 0, -0.03, -0.02, 0, -0.01
    y = [-0.02, -0.03, 0.01, 0.02, -0.01]    # drawdowns -0.02, -0.05, -0.04, -0.02, -0.03
    wb0 = pweights([1.0, 2, 1, 0, 1])        # no weight on the best return of each series
    w1 = pweights([1.0, 0, 1, 1, 2])         # no weight on the worst return
    wt = pweights([1.0, 2, 1, 3, 1])
    cases = [(z, w) for z in (x, y) for w in (nothing, wb0, w1, wt)]
    function check(f, vals)
        for ((z, w), val) in zip(cases, vals)
            @test isapprox(f(w)(z), val; atol = 1e-12)
        end
        return nothing
    end
    @testset "The quantile at level one is the best case" begin
        check(w -> ValueatRisk(; alpha = 1, w = w),
              (-0.05, -0.02, -0.05, -0.05, -0.02, -0.01, -0.02, -0.02))
        check(w -> ValueatRiskRange(; alpha = 1, beta = 1, w = w),
              (-0.08, -0.05, -0.06, -0.08, -0.05, -0.04, -0.04, -0.05))
        for R in (DrawdownatRisk, RelativeDrawdownatRisk)
            check(w -> R(; alpha = 1, w = w), (0, 0, 0, 0, 0.02, 0.02, 0.02, 0.02))
        end
        # A level below one reaches the last observation too. The index was clamped to it, also
        # when its weight was zero.
        @test ValueatRisk(; alpha = 1 - 1e-10, w = wb0)(x) == -0.02
        # The best return has a zero weight, so the second best one sets the value.
        @test PO.best_positive_weight_loss(x, wb0) == -0.02
    end
    @testset "Level zero is the largest loss of positive weight" begin
        ref = (0.03, 0.03, 0.01, 0.03, 0.03, 0.03, 0.02, 0.03)
        for f in (w -> ValueatRisk(; alpha = 0, w = w),
                  # The slack exempts no observation at level zero.
                  w -> ValueatRisk(; alpha = 0, w = w, formulation = MIPValueatRisk(; s = 0.3)),
                  w -> RelativisticValueatRisk(; alpha = 0, w = w),
                  w -> PowerNormValueatRisk(; alpha = 0, w = w),
                  w -> OWA_CVaR(; alpha = 0, w = w), w -> OWA_TG(; alpha = 0, w = w))
            check(f, ref)
        end
        ranges = (ValueatRiskRange, ConditionalValueatRiskRange, EntropicValueatRiskRange,
                  RelativisticValueatRiskRange, PowerNormValueatRiskRange)
        for R in ranges
            check(w -> R(; alpha = 0, beta = 0, w = w),
                  (0.08, 0.05, 0.06, 0.08, 0.05, 0.04, 0.04, 0.05))
        end
        check(w -> OWA_CVaR_RG(; alpha = 0, beta = 0, w = w),
              (0.08, 0.05, 0.06, 0.08, 0.05, 0.04, 0.04, 0.05))
        for R in ranges[2:end]
            check(w -> R(; alpha = 1, beta = 0, w = w),
                  (0.042, 0.028, 0.038, 0.03625, 0.026, 0.026, 0.022, 0.0225))
        end
        for R in (DrawdownatRisk, RelativisticDrawdownatRisk, PowerNormDrawdownatRisk)
            check(w -> R(; alpha = 0, w = w),
                  (0.03, 0.03, 0.02, 0.03, 0.05, 0.05, 0.04, 0.05))
        end
        for R in (RelativeDrawdownatRisk, RelativeRelativisticDrawdownatRisk,
                  RelativePowerNormDrawdownatRisk)
            check(w -> R(; alpha = 0, w = w),
                  (0.03, 0.03, 0.0203, 0.03, 0.0494, 0.0494, 0.039894, 0.0494))
        end
    end
    @testset "One observation is the whole tail at every level" begin
        w = pweights([2.0])
        for l in (0, 0.5, 1), v in (nothing, w)
            @test ConditionalValueatRisk(; alpha = l, w = v)([-0.1]) == 0.1
            @test ConditionalValueatRiskRange(; alpha = l, beta = l, w = v)([-0.1]) == 0
            for R in (ConditionalDrawdownatRisk, RelativeConditionalDrawdownatRisk)
                @test isapprox(R(; alpha = l, w = v)([-0.1]), 0.1; atol = 1e-15)
            end
        end
    end
    @testset "The grid of the tail Gini keeps the number type at level zero" begin
        for (l, T) in ((0 // 1, Rational{Int}), (0, Float64), (0.0f0, Float32))
            alphas, v = PO.tail_gini_levels(zero(l), l, 9)
            @test eltype(alphas) == eltype(v) == T
            @test iszero(only(alphas)) && isone(only(v))
        end
        @test typeof(PO.tail_gini_levels(1 // 10000, 0 // 1, 9)) ==
              typeof(PO.tail_gini_levels(1 // 10000, 1 // 20, 9))
    end
    @testset "A tail inside the sample, and a range with one tail at level zero" begin
        check(w -> ConditionalValueatRiskRange(; alpha = 0, beta = 0.4, w = w),
              (0.065, 0.045, 0.045, 0.078125, 0.045, 0.03, 0.035, 0.049375))
        check(w -> ConditionalValueatRiskRange(; alpha = 0.4, beta = 0, w = w),
              (0.07, 0.05, 0.06, 0.07125, 0.045, 0.04, 0.035, 0.045625))
        # A weighted tail ends inside the weight of one observation, and takes a part of it.
        check(w -> ConditionalDrawdownatRisk(; alpha = 0.4, w = w),
              (0.025, 0.03, 0.015, 0.025625, 0.045, 0.05, 0.035, 0.045625))
        # The functor sorts a copy.
        z = copy(x)
        ConditionalValueatRiskRange(; alpha = 0.4, beta = 0.4)(z)
        @test z == x
    end
    @testset "The Worst-Case Distribution at level zero" begin
        # All the mass is on the worst return of positive weight, and in the gain tail on the best.
        unit(t) = Float64.(1:5 .== t)
        for (w, lo, hi) in ((nothing, 2, 4), (wb0, 2, 1), (w1, 5, 4))
            for R in (RelativisticValueatRisk, PowerNormValueatRisk)
                @test PO.worst_case_distribution(R(; alpha = 0, w = w), x) == unit(lo)
            end
            for R in (EntropicValueatRiskRange, RelativisticValueatRiskRange,
                      PowerNormValueatRiskRange)
                r = R(; alpha = 0, beta = 0, w = w)
                @test PO.worst_case_distribution(r, x) == (unit(lo), unit(hi))
            end
        end
    end
    @testset "The ordered weights at level zero" begin
        worst = [-1.0, 0, 0, 0, 0]
        @test owa_cvar(5, 0) == worst
        @test OrderedWeightsArrayConditionalValueatRisk(; alpha = 0)(5) == worst
        # The default `alpha_i` is above zero, and level zero does not read it.
        @test owa_tg(5; alpha = 0) == worst
        # The grid keeps the type of a positive level.
        @test typeof(PO.tail_gini_levels(1e-4, 0.0f0, 9)) ===
              typeof(PO.tail_gini_levels(1e-4, 0.05f0, 9))
        @test OrderedWeightsArrayTailGini(; alpha = 0)(5) == worst
        # The levels are 0, 0.4 and 0.8, with the weights 0, 1/2 and 1/2.
        tg = OrderedWeightsArrayTailGini(; alpha_i = 0, alpha = 0.8, a_sim = 3)
        @test tg(5) ≈ [-3 / 8, -3 / 8, -1 / 8, -1 / 8, 0]
        for (w, val) in ((nothing, 0.01125), (wt, 0.00828125), (w1, 0.00375))
            @test isapprox(OrderedWeightsArray(; owa = tg, w = w)(x), val; atol = 1e-12)
        end
    end
    @testset "A level with no value is refused" begin
        for R in
            (ValueatRisk, DrawdownatRisk, RelativeDrawdownatRisk, ConditionalValueatRisk,
             RelativisticValueatRisk, RelativisticDrawdownatRisk,
             RelativeRelativisticDrawdownatRisk, PowerNormValueatRisk,
             PowerNormDrawdownatRisk, RelativePowerNormDrawdownatRisk, ValueatRiskRange,
             ConditionalValueatRiskRange, EntropicValueatRiskRange,
             RelativisticValueatRiskRange, PowerNormValueatRiskRange,
             DistributionallyRobustConditionalValueatRisk,
             DistributionallyRobustConditionalValueatRiskRange,
             DistributionallyRobustConditionalDrawdownatRisk,
             OrderedWeightsArrayConditionalValueatRisk, OrderedWeightsArrayTailGini)
            @test_throws DomainError R(; alpha = 1 + eps())
            @test_throws DomainError R(; alpha = -eps())
        end
        # The parametric quantile is infinite at both ends.
        alg = DistributionValueatRisk()
        for a in (0, 1)
            @test_throws DomainError ValueatRisk(; alpha = a, formulation = alg)
            @test_throws DomainError ValueatRiskRange(; alpha = 0.05, beta = a,
                                                      formulation = alg)
        end
        # A rule has no number to check until it resolves.
        @test isnothing(PO.assert_quantile_level(alg, nothing, :alpha))
        # A formulation of a user keeps the open interval until it adds a method.
        user = OpenLevelFormulation()
        @test ValueatRisk(; alpha = 0.05, formulation = user).formulation === user
        for a in (0, 1)
            @test_throws DomainError ValueatRisk(; alpha = a, formulation = user)
            @test_throws DomainError ValueatRiskRange(; alpha = 0.05, beta = a,
                                                      formulation = user)
        end
        @test_throws DomainError OrderedWeightsArrayTailGini(; alpha_i = 0.05, alpha = 0.05)
        @test_throws DomainError owa_tg(5; alpha_i = -eps(), alpha = 0.05)
    end
    X = [-0.04 0.02; 0.03 -0.02; 0.01 0.01; -0.01 0.04; 0.02 -0.05]
    v5 = pweights([1.0, 1, 1, 1, 0])         # no weight on the last row
    @testset "A rule in the outer level of the tail Gini" begin
        # The rule has no number at construction, so the inner level is checked alone.
        rule = CountOf(4)
        @test_throws DomainError OrderedWeightsArrayTailGini(; alpha_i = 1, alpha = rule)
        @test_throws DomainError OrderedWeightsArrayTailGini(; alpha_i = -eps(),
                                                             alpha = rule)
        tg = OrderedWeightsArrayTailGini(; alpha_i = 0, alpha = rule, a_sim = 3)
        @test tg.alpha === rule
        # Four of the five observations are the level 0.8, with the levels 0, 0.4 and 0.8.
        tg = PO.resolve_deferred_quantities(tg, prior(EmpiricalPrior(), X))
        @test tg.alpha ≈ 0.8
        @test tg(5) ≈ [-3 / 8, -3 / 8, -1 / 8, -1 / 8, 0]
        # Three of the five are the level 0.6, below the inner level 0.7.
        late = OrderedWeightsArrayTailGini(; alpha_i = 0.7, alpha = CountOf(3))
        @test_throws DomainError PO.resolve_deferred_quantities(late,
                                                                prior(EmpiricalPrior(), X))
    end
    clarabel = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                      check_sol = (; allow_local = true, allow_almost = true),
                      settings = Dict("verbose" => false))
    highs = Solver(; name = :highs, solver = HiGHS.Optimizer,
                   settings = Dict("log_to_console" => false, "mip_rel_gap" => 0.0))
    function solved(r, slv; X = X)
        rd = ReturnsResult(; nx = ["A", "B"], X = X)
        pr = prior(EmpiricalPrior(), rd)
        res = optimise(MeanRisk(; r = r, obj = MinimumRisk(),
                                opt = JuMPOptimiser(; pe = pr, slv = slv)), rd)
        @test isa(res.retcode, OptimisationSuccess)
        risk = JuMP.value(res.model[:risk])
        # The model gives the value of the functor.
        @test isapprox(risk, expected_risk(factory(r, pr, slv), res.w, pr); atol = 1e-6)
        return risk, res.w[1], res.model
    end
    @testset "The programmes at level one" begin
        for (w, val, a) in ((nothing, -0.04, 0), (wb0, -0.03, 1), (v5, -0.04, 0))
            risk, wa, _ = solved(ValueatRisk(; alpha = 1, w = w), highs)
            @test isapprox(risk, val; atol = 1e-6)
            @test isapprox(wa, a; atol = 1e-5)
        end
        # Both assets have the range 0.07 on the rows of `wb0`, so the weight is not unique there.
        for (w, val, a) in ((nothing, -0.09, 0), (wb0, -0.07, nothing), (v5, -0.07, 1))
            risk, wa, _ = solved(ValueatRiskRange(; alpha = 1, beta = 1, w = w), highs)
            @test isapprox(risk, val; atol = 1e-6)
            @test isnothing(a) || isapprox(wa, a; atol = 1e-5)
        end
        # The slack reaches the whole sample at a level below one, and the best case holds.
        risk, _, _ = solved(ValueatRisk(; alpha = 0.95,
                                        formulation = MIPValueatRisk(; s = 0.1)), highs)
        @test isapprox(risk, -0.04; atol = 1e-6)
        # Every row of the first asset has a drawdown, and the least one of the second is 0.01.
        Xd = [-0.02 -0.01; -0.03 -0.04; 0.01 0.02; 0.02 0.0; -0.01 0.01]
        risk, wa, _ = solved(DrawdownatRisk(; alpha = 1), highs; X = Xd)
        @test isapprox(risk, 0.01; atol = 1e-6)
        @test isapprox(wa, 0; atol = 1e-5)
    end
    @testset "The programmes at level zero" begin
        exact = ExactOrderedWeightsArray()
        for (w, val, a) in ((nothing, 0.16 / 13, 7 / 13), (wb0, 0.16 / 13, 7 / 13),
                            (v5, 0.02 / 11, 4 / 11))
            for (r, slv) in ((ValueatRisk(; alpha = 0, w = w), highs),
                             (RelativisticValueatRisk(; alpha = 0, w = w), clarabel),
                             (PowerNormValueatRisk(; alpha = 0, w = w), clarabel),
                             (OWA_CVaR(; alpha = 0, w = w), clarabel),
                             (OWA_CVaR(; alpha = 0, w = w, formulation = exact), clarabel),
                             (OWA_TG(; alpha = 0, w = w, formulation = exact), clarabel))
                risk, wa, _ = solved(r, slv)
                @test isapprox(risk, val; atol = 1e-6)
                @test isapprox(wa, a; atol = 1e-5)
            end
        end
        for (w, val, a) in ((nothing, 0.33 / 13, 7 / 13), (wb0, 0.29 / 13, 7 / 13),
                            (v5, 0.26 / 11, 4 / 11))
            for R in (ConditionalValueatRiskRange, EntropicValueatRiskRange,
                      RelativisticValueatRiskRange, PowerNormValueatRiskRange)
                risk, wa, _ = solved(R(; alpha = 0, beta = 0, w = w), clarabel)
                @test isapprox(risk, val; atol = 1e-6)
                @test isapprox(wa, a; atol = 1e-5)
            end
            for (r, slv) in ((ValueatRiskRange(; alpha = 0, beta = 0, w = w), highs),
                             (OWA_CVaR_RG(; alpha = 0, beta = 0, w = w, formulation = exact), clarabel))
                risk, wa, _ = solved(r, slv)
                @test isapprox(risk, val; atol = 1e-6)
                @test isapprox(wa, a; atol = 1e-5)
            end
        end
        # The sorting network takes no weights that differ.
        network = SortingNetworkOrderedWeightsArray()
        for (r, val) in ((OWA_CVaR(; alpha = 0, formulation = network), 0.16 / 13),
                         (OWA_CVaR_RG(; alpha = 0, beta = 0, formulation = network), 0.33 / 13))
            risk, wa, _ = solved(r, clarabel)
            @test isapprox(risk, val; atol = 1e-6)
            @test isapprox(wa, 7 / 13; atol = 1e-5)
        end
        for w in (nothing, w1), R in (RelativisticDrawdownatRisk, PowerNormDrawdownatRisk)
            risk, _, _ = solved(R(; alpha = 0, w = w), clarabel)
            @test isapprox(risk, solved(DrawdownatRisk(; alpha = 0, w = w), highs)[1];
                           atol = 1e-6)
        end
    end
    @testset "The form of the programmes" begin
        # Level zero needs neither a cone nor a binary.
        for r in (ValueatRisk(; alpha = 0), DrawdownatRisk(; alpha = 0))
            @test !any(JuMP.is_binary, JuMP.all_variables(solved(r, highs)[3]))
        end
        for R in (RelativisticValueatRisk, PowerNormValueatRisk)
            types = JuMP.list_of_constraint_types(solved(R(; alpha = 0), clarabel)[3])
            @test !any(((_, S),) -> S <: Union{MOI.PowerCone, MOI.SecondOrderCone}, types)
        end
        # The scaled coefficients of the binaries in the cardinality row, and its bound.
        function cardinality_row(r)
            m = solved(r, highs)[3]
            con = JuMP.constraint_object(m[:csvar_1])
            c = [JuMP.coefficient(con.func, z) for z in m[:z_var_1]]
            return c / c[1], con.set.upper / c[1]
        end
        s = 1e-5
        alg = MIPValueatRisk(; s = s)
        # One binary of positive weight stays off at level one, and the binary of the row with
        # weight zero does not count.
        for (w, on) in ((nothing, ones(5)), (wb0, [1.0, 1, 1, 0, 1]))
            c, ub = cardinality_row(ValueatRisk(; alpha = 1, w = w, formulation = alg))
            @test c ≈ on
            @test ub ≈ sum(on) - 1
        end
        # A lower level keeps the bound on the exempt weight.
        for w in (nothing, wb0), a in (0.05, 0.4)
            c, ub = cardinality_row(ValueatRisk(; alpha = a, w = w, formulation = alg))
            @test c ≈ (isnothing(w) ? ones(5) : wb0)
            @test ub ≈ 5 * (a + s)
        end
    end
end

# Issue #3181. The closed forms multiplied an infinite return by a mass of zero, or added two
# infinities of opposite sign, and gave NaN.
@testset "An infinite return with no mass in a tail has no term" begin
    PO = PortfolioOptimisers
    cvar(a, w = nothing) = ConditionalValueatRisk(; alpha = a, w = w)
    owac(a, w = nothing) = OrderedWeightsArray(;
                                               owa = OrderedWeightsArrayConditionalValueatRisk(;
                                                                                               alpha = a),
                                               w = w)
    rng(a, b, w = nothing) = ConditionalValueatRiskRange(; alpha = a, beta = b, w = w)
    owar(a, b, w = nothing) = OrderedWeightsArrayRange(;
                                                       owa_lo = OrderedWeightsArrayConditionalValueatRisk(;
                                                                                                          alpha = a),
                                                       owa_hi = reverse ∘
                                                                OrderedWeightsArrayConditionalValueatRisk(;
                                                                                                          alpha = b),
                                                       w = w)
    w1 = pweights(ones(5))
    w0 = pweights([0.0, 1, 1, 1, 1])
    two = [-Inf, -Inf, 0.01, 0.02, 0.03]
    top = [-0.02, 0.01, 0.03, 0.02, Inf]
    low = [-Inf, -0.03, 0.01, 0.02, 0.03]
    near(a, b) = a == b || isapprox(a, b; atol = 1e-15)
    for f in (cvar, owac), w in (nothing, w1)
        # Two losses of +Inf in the tail, and one.
        @test f(0.2, w)(two) == f(0.3, w)(two) == Inf
        @test f(0.2, w)(low) == f(0.4, w)(low) == Inf
        # The tail of level 0.8 holds the four finite returns, and a larger one holds the gain.
        @test near(f(0.8, w)(top), -0.01)
        @test near(f(0.7, w)(top), -0.025 / 3.5)
        @test f(0.9, w)(top) == f(1, w)(top) == -Inf
        # An infinite loss outweighs an infinite gain.
        @test f(1, w)([two[2:end]; Inf]) == Inf
        # A NaN return has no place in the order.
        @test isnan(f(1, w)([two[2:end]; NaN]))
    end
    # An infinite loss of zero weight has no probability.
    for f in (cvar, owac)
        @test near(f(0.4, w0)(low), 0.015) && near(f(0, w0)(low), 0.03)
        @test near(f(1, pweights([1.0, 1, 1, 1, 0]))(top), -0.01)
    end
    @test OrderedWeightsArray(; owa = [-1.0, 0, 0, 0, 0])(top) == 0.02
    # A mass that the rounding of the sum leaves is none. The seven smallest returns hold the
    # level 0.7 of ten, and `0.7 * 10` or the sum of their weights can miss seven.
    for T in 3:40, k in 1:(T - 1)
        x = [0.001 .* (1:k); fill(Inf, T - k)]
        m = -0.001 * (k + 1) / 2
        for f in (cvar, owac), w in (nothing, pweights(fill(0.1, T)))
            @test isapprox(f(k / T, w)(x), m; atol = 1e-12)
        end
    end
    # A loss of +Inf keeps the smallest positive weight.
    @test cvar(0.2, pweights([1e-20, 1, 1, 1, 1]))(low) == Inf
    # A level below the rounding of one still holds the largest loss.
    for f in (cvar, owac), w in (nothing, w1), a in (1e-17, 1e-300)
        @test f(a, w)(two) == f(a, w)(low) == Inf
    end
    x32 = [-Inf32; fill(0.01f0, 999)]
    @test cvar(1.0f-4)(x32) == cvar(1.0f-4, pweights(ones(Float32, 1000)))(x32) == Inf32
    # In a long `Float32` sample the bound on the rounding is above each probability.
    x32 = [0.001f0 .* (1:7000); fill(Inf32, 3000)]
    for f in (cvar, owac), w in (nothing, pweights(ones(Float32, 10000)))
        @test isapprox(f(0.7f0, w)(x32), -3.5005; rtol = 1e-4)
    end
    # At the level one each return with a weight has a mass, a very small one too.
    @test cvar(1, pweights([1, 1, 1, 1, 1e-20]))(top) == -Inf
    # The gain tail of a range follows the same rule on its own side.
    for f in (rng, owar), w in (nothing, w1)
        @test f(0.2, 0.2, w)(two) == f(0.2, 0.2, w)(top) == f(0.8, 0.4, w)(low) == Inf
        # Both tails hold the whole sample, so each return has the coefficient zero.
        @test iszero(f(1, 1, w)(two)) && iszero(f(1, 1, w)(top))
        # The rounding of the probabilities leaves no coefficient, at each size of the sample.
        for T in 6:3:40
            wT = isnothing(w) ? w : pweights(fill(0.1, T))
            @test iszero(f(1, 1, wT)([-Inf; 0.001 .* (2:T)]))
        end
        # The best return enters the gain tail alone, and the level zero reads one entry.
        @test f(0, 0.2, w)(top) == f(0.2, 0, w)(top) == f(0, 0, w)(low) == Inf
    end
    @test near(rng(0.4, 0.2, w0)(low), 0.045) && near(owar(0.4, 0.2, w0)(low), 0.045)
    # The drawdown kernel, on a series with two entries of -Inf.
    x = [0.01, -0.02, -Inf, -0.01, 0.01]
    for w in (nothing, w1),
        R in (ConditionalDrawdownatRisk, RelativeConditionalDrawdownatRisk)

        @test R(; alpha = 0.4, w = w)([0.01, -0.02, 0.0, 0.01, -Inf]) == Inf
    end
    @test ConditionalDrawdownatRisk(; alpha = 0.2)(x) == Inf
    @test ConditionalDrawdownatRisk(; alpha = 0.2, w = w1)(x) == Inf
    @test isapprox(ConditionalDrawdownatRisk(; alpha = 1, w = pweights([1.0, 1, 0, 0, 0]))(x),
                   0.01; atol = 1e-15)
    # The other weight builders with a zero weight at the infinite return.
    tg = OrderedWeightsArrayTailGini(; alpha = 0.4)
    @test isfinite(OrderedWeightsArray(; owa = tg)(top))
    @test isfinite(OrderedWeightsArray(; owa = tg, w = pweights([2.0, 1, 1, 1, 1]))(top))
    @test OrderedWeightsArray(; owa = owa_gmd, w = pweights([2.0, 1, 1, 1, 1]))(top) == Inf
    lm = OrderedWeightsArray(; owa = LinearMoment(; k = 2), w = pweights([2.0, 1, 1, 1, 1]))
    @test lm(top) == Inf
end

# Issue #3258. A range added a tail of +Inf and a tail of -Inf, and gave NaN. Its value is the
# limit as the infinite returns grow together.
@testset "A range of two infinite tails is its limit" begin
    PO = PortfolioOptimisers
    var(a, w = nothing) = ValueatRisk(; alpha = a, w = w)
    cvar(a, w = nothing) = ConditionalValueatRisk(; alpha = a, w = w)
    evar(a, w = nothing) = EntropicValueatRisk(; alpha = a, w = w)
    rlvar(a, w = nothing) = RelativisticValueatRisk(; alpha = a, w = w)
    pnvar(a, w = nothing) = PowerNormValueatRisk(; alpha = a, w = w)
    two(l, g) = GenericValueatRiskRange(; loss = l, gain = g)
    # The coherent ranges, each with the generic range of the same two tails.
    coherent = ((a, b, w) -> ConditionalValueatRiskRange(; alpha = a, beta = b, w = w),
                (a, b, w) -> two(cvar(a, w), cvar(b, w)),
                (a, b, w) -> EntropicValueatRiskRange(; alpha = a, beta = b, w = w),
                (a, b, w) -> two(evar(a, w), evar(b, w)),
                (a, b, w) -> RelativisticValueatRiskRange(; alpha = a, beta = b, w = w),
                (a, b, w) -> two(rlvar(a, w), rlvar(b, w)),
                (a, b, w) -> PowerNormValueatRiskRange(; alpha = a, beta = b, w = w),
                (a, b, w) -> two(pnvar(a, w), pnvar(b, w)))
    quantile_ranges = ((a, b, w) -> ValueatRiskRange(; alpha = a, beta = b, w = w),
                       (a, b, w) -> two(var(a, w), var(b, w)))
    lo = [-Inf, -0.03, 0.01, 0.02, 0.03]
    hi = [-0.02, 0.01, 0.03, 0.02, Inf]
    mix = [-Inf, 0.01, 0.03, 0.02, Inf]
    w1 = pweights([2.0, 1, 1, 1, 2])
    zero_range(v) = isapprox(v, 0; atol = 1e-15)
    for f in coherent, w in (nothing, w1)
        # The loss tail has more of an infinite loss than the gain tail, at each level below one.
        for x in (lo, hi, mix), (a, b) in ((0.9, 0.9), (0.05, 0.9), (0.9, 0.05), (1, 0.9))
            @test f(a, b, w)(x) == Inf
        end
        # At the level one each tail is the mean, so no return has a coefficient.
        for x in (lo, hi, mix)
            @test zero_range(f(1, 1, w)(x))
        end
    end
    for f in quantile_ranges, w in (nothing, w1)
        # The two tails read the same return, and then a finite one and an infinite one.
        @test f(0.05, 0.9, w)(lo) === f(0.9, 0.05, w)(hi) === 0.0
        @test f(0.9, 0.9, w)(lo) == f(0.9, 0.9, w)(hi) == -Inf
        @test f(0.05, 0.05, w)(mix) == Inf
        @test f(0.9, 0.9, w)(mix) == -Inf
    end
    # The range of equal returns is zero, also when they are infinite.
    for x in (fill(Inf, 3), fill(-Inf, 3)),
        (a, b) in ((0.5, 0.9), (0.9, 0.5), (1, 1), (0, 0))

        for f in (coherent..., quantile_ranges...), w in (nothing, pweights([1.0, 2, 3]))
            @test f(a, b, w)(x) == 0
        end
        @test two(WorstRealisation(), WorstRealisation())(x) == Range()(x) == 0
        @test OrderedWeightsArrayRange()(x) == OrderedWeightsArray(; owa = owa_gmd)(x) == 0
    end
    @test Range()(lo) == Range()(hi) == Range()(mix) == Inf
    # Two tails of different kinds. The entropic tail holds the infinite loss in part, and the
    # quantile holds it in full.
    for l in (cvar(0.9), evar(0.9), rlvar(0.9), pnvar(0.9))
        @test two(l, var(0.9))(lo) == -Inf
        @test two(l, cvar(0.9))(lo) == Inf
        # A tail at a level of at most the share of the infinite loss holds it in full too.
        @test two(typeof(l).name.wrapper(; alpha = 0.2), var(0.9))(lo) === 0.0
    end
    @test two(var(0.9), evar(0.05))(hi) == two(var(0.9), WorstRealisation())(hi) === 0.0
    # The share is a sum of probabilities, and the level can miss it by the rounding.
    for T in 3:40, k in 1:(T - 1), l in (cvar, evar)
        x = [fill(-Inf, k); 0.001 .* (1:(T - k))]
        w = pweights(fill(0.1, T))
        @test zero_range(two(l(k / T), var((T - k) / T + 1 / (2T)))(x))
        @test zero_range(two(l(k / T, w), var((T - k) / T + 1 / (2T), w))(x))
    end
    # An infinite part that cancels leaves the finite returns, when the weights of the tails
    # differ: the coefficients are the difference of the probabilities.
    wl = pweights([1.0, 3, 1, 1, 2])
    wg = pweights([1.0, 1, 2, 3, 1])
    d = -0.03 * -2 + 0.01 * 1 + 0.02 * 2 - 0.03 * 1
    for l in (cvar, evar, rlvar, pnvar)
        @test isapprox(two(l(1, wl), l(1, wg))(lo), d / 8; atol = 1e-15)
    end
    # A NaN return has no order. One of zero weight does not enter.
    w0 = pweights([1.0, 1, 1, 1, 0])
    xn = [-Inf, -0.03, 0.01, 0.02, NaN]
    for f in (coherent..., quantile_ranges...)
        @test isnan(f(0.05, 0.9, nothing)(xn))
        @test isequal(f(0.05, 0.9, w0)(xn), f(0.05, 0.9, w0)(lo))
        @test zero_range(f(1, 1, w0)(xn)) && zero_range(f(1, 1, w0)(lo))
    end
    # At the level one the two signs cancel inside each tail, and the tail is its own rounding.
    for T in 4:14,
        w in (nothing, pweights(fill(0.1, T)), pweights(0.1 .* (1 .+ (1:T) .% 3)))

        x = 0.001 .* (1:T) .- 0.003
        x[1], x[4] = -Inf, Inf
        for f in coherent
            @test zero_range(f(1, 1, w)(x))
        end
    end
    # A tail of a small share is not rounding, whatever the other returns are.
    @test two(cvar(0.5), cvar(1))([-Inf, 0.01, 0.02]) == Inf
    @test two(cvar(0.5, pweights([1e-20, 1, 1])), cvar(1, pweights([1e-20, 1, 1])))([-Inf,
                                                                                     0.01,
                                                                                     0.02]) ==
          Inf
    # The two quantiles read the infinite loss, and not the NaN.
    @test isnan(ValueatRiskRange(; alpha = 0.05, beta = 0.5)([-Inf, 0.01, NaN]))
    @test isnan(two(var(0.05), var(0.5))([-Inf, 0.01, NaN]))
    # The type of the data stays.
    @test EntropicValueatRiskRange(; alpha = 0.9f0)(Float32.(lo)) === Inf32
    @test ValueatRiskRange(; alpha = 0.05f0, beta = 0.9f0)(Float32.(lo)) === 0.0f0
    # The value on the weights, and the contributions: zero where the value is zero.
    X = [lo [0.01, 0.02, -0.01, 0.03, -0.02]]
    wp = [0.6, 0.4]
    @test two(cvar(0.9), cvar(0.9))(wp, X) == two(evar(0.9), cvar(0.9))(wp, X) == Inf
    @test two(cvar(0.9), var(0.9))(wp, X) == -Inf
    for r in
        (EntropicValueatRiskRange(; alpha = 1), RelativisticValueatRiskRange(; alpha = 1),
         PowerNormValueatRiskRange(; alpha = 1), two(cvar(1), cvar(1)),
         two(evar(1), evar(1)), two(evar(0.2), var(0.9)),
         ValueatRiskRange(; alpha = 0.05, beta = 0.9))
        @test all(isapprox.(risk_contribution(r, wp, X), 0; atol = 1e-10))
    end
    for r in (EntropicValueatRiskRange(; alpha = 0.5), two(evar(0.5), evar(0.5)))
        @test risk_contribution(r, [1.0], fill(Inf, 3, 1)) == [0.0]
    end
end

# A dynamic weight takes its values from the returns, and not from the series of the limit.
struct TailSizeWeights <: PortfolioOptimisers.AbstractDynamicWeights end
function PortfolioOptimisers.get_observation_weights(::TailSizeWeights,
                                                     x::PortfolioOptimisers.VecNum;
                                                     kwargs...)
    return pweights([v == -Inf ? 1.0 : 1.0 + (v < 0) for v in x])
end
@testset "The limit of a range keeps the dynamic weights of the returns" begin
    x = [-Inf, -0.03, 0.01, 0.02, 0.03]
    ws = pweights([1.0, 2, 1, 1, 1])
    # The infinite loss has the share 1/6 of the returns, and 1/8 of the negated returns. The
    # two tails of a Value-at-Risk range read the weights of the returns.
    for (a, b) in ((0.05, 0.86), (0.05, 0.9), (0.9, 0.9), (0.2, 0.2))
        @test ValueatRiskRange(; alpha = a, beta = b, w = TailSizeWeights())(x) ===
              ValueatRiskRange(; alpha = a, beta = b, w = ws)(x)
    end
    @test ValueatRiskRange(; alpha = 0.05, beta = 0.86, w = TailSizeWeights())(x) === 0.0
    # The weights of the signs give the share 1/3, and the level 0.2 is below it.
    @test GenericValueatRiskRange(;
                                  loss = EntropicValueatRisk(; alpha = 0.2,
                                                             w = TailSizeWeights()),
                                  gain = ValueatRisk(; alpha = 0.9, w = TailSizeWeights()))(x) ==
          -Inf
end
