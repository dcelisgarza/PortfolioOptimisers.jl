# The OWA measures under observation weights (#2875). Each expected value is computed here from
# the definition of the measure, or from a measure that has weights of its own.
using PortfolioOptimisers, StatsBase, Clarabel, Test, StableRNGs, LinearAlgebra, JuMP
@testset "OWA: observation weights" begin
    PO = PortfolioOptimisers
    gini(x, p) = sum(p[i] * p[j] * abs(x[i] - x[j]) for i in eachindex(x)
                     for j in 1:(i - 1)) /
                 sum(p[i] * p[j] for i in eachindex(x) for j in 1:(i - 1))
    exact = ExactOrderedWeightsArray()
    rng = StableRNG(2875)
    T = 37
    x = randn(rng, T) ./ 50
    wv = rand(rng, T)
    wv[[3, 9]] .= 0
    aw = AnalyticWeights(wv)
    pos = wv .> 0
    builders = (owa_gmd, owa_l_moment, owa_l_moment_crm, LinearMoment(),
                LinearMoment(; k = 4), owa_cvar,
                OrderedWeightsArrayConditionalValueatRisk(; alpha = 0.13),
                OrderedWeightsArrayConditionalValueatRisk(; alpha = 1.0), owa_tg,
                OrderedWeightsArrayTailGini(; alpha = 0.3), owa_wr, owa_rg, owa_cvar_rg,
                owa_tg_rg, reverse ∘ owa_tg, owa_gmd(T), S -> owa_cvar(S, 0.21))
    @testset "The Gini mean difference by hand" begin
        y = [0.03, -0.01, 0.02]
        p = [0.5, 0.2, 0.3]
        # 0.5·0.2·0.04 + 0.5·0.3·0.01 + 0.2·0.3·0.03 over 0.5·0.2 + 0.5·0.3 + 0.2·0.3
        ref = (0.1 * 0.04 + 0.15 * 0.01 + 0.06 * 0.03) / 0.31
        @test OWA_GMD(; w = AnalyticWeights(p))(y) ≈ ref
        @test OWA_GMD(; w = AnalyticWeights(p))(y) ≈ gini(y, p)
        @test OWA_GMD(; w = AnalyticWeights(10 * p))(y) ≈ ref
        @test !(ref ≈ OWA_GMD()(y))
        # The L-moment of order two is half of it.
        for f in (owa_l_moment, owa_l_moment_crm, LinearMoment())
            @test OrderedWeightsArray(; owa = f, w = AnalyticWeights(p))(y) ≈ ref / 2
        end
        @test OWA_GMD(; w = aw)(x) ≈ gini(x, wv)
        # Two frequencies are two observations.
        @test OWA_GMD(; w = FrequencyWeights([2, 1, 1]))(y) ≈
              OWA_GMD()([0.03, 0.03, -0.01, 0.02])
        # One observation has no pair, and a plain `Weights` has no correction.
        @test_throws SingularFitError OWA_GMD(; w = AnalyticWeights([0, 1, 0]))(y)
        @test_throws ArgumentError OWA_GMD(; w = Weights(p))(y)
    end
    @testset "Builders with an exact distortion" begin
        for (a, b) in ((0.13, 0.21), (0.05, 0.5), (0.4, 1.0))
            @test OWA_CVaR(; alpha = a, w = aw)(x) ≈
                  ConditionalValueatRisk(; alpha = a, w = aw)(x)
            @test OWA_CVaR_RG(; alpha = a, beta = b, w = aw)(x) ≈
                  ConditionalValueatRiskRange(; alpha = a, beta = b, w = aw)(x)
        end
        @test OrderedWeightsArray(; owa = owa_cvar, w = aw)(x) ≈
              ConditionalValueatRisk(; w = aw)(x)
        @test OrderedWeightsArray(; owa = owa_cvar_rg, w = aw)(x) ≈
              ConditionalValueatRiskRange(; w = aw)(x)
        # The tail Gini is the sum of the CVaR over its levels.
        alphas, q = PO.tail_gini_levels(1e-4, 0.3, 20)
        @test OWA_TG(; alpha = 0.3, a_sim = 20, w = aw)(x) ≈
              sum(c * ConditionalValueatRisk(; alpha = a, w = aw)(x)
                  for (a, c) in zip(alphas, q))
        @test OrderedWeightsArray(; owa = owa_tg, w = aw)(x) ≈ OWA_TG(; w = aw)(x)
        @test OrderedWeightsArray(; owa = owa_tg_rg, w = aw)(x) ≈ OWA_TG_RG(; w = aw)(x)
        # An observation of weight zero is not a worst or a best return.
        y = copy(x)
        y[3], y[9] = -1.0, 1.0
        @test OWA_WR(; w = aw)(y) ≈ -minimum(y[pos])
        @test OWA_RG(; w = aw)(y) ≈ maximum(y[pos]) - minimum(y[pos])
        @test OrderedWeightsArray(; owa = owa_rg, w = aw)(y) ≈ OWA_RG(; w = aw)(y)
        # Frequencies give the sample that repeats each observation.
        fw = FrequencyWeights(rand(rng, 0:3, T))
        xx = reduce(vcat, fill.(x, fw))
        for f in
            (owa_gmd, LinearMoment(), OrderedWeightsArrayTailGini(; alpha = 0.3), owa_wr,
             owa_rg, OrderedWeightsArrayConditionalValueatRisk(; alpha = 0.13),
             LinearMoment(; k = 3), LinearMoment(; k = 4), reverse ∘ LinearMoment(; k = 3),
             S -> owa_l_moment_crm(S; k = 4), S -> owa_cvar(S, 0.21))
            @test OrderedWeightsArray(; owa = f, w = fw)(x) ≈
                  OrderedWeightsArray(; owa = f)(xx)
        end
    end
    @testset "Integer levels and weights" begin
        @test OWA_CVaR(; alpha = 1, w = aw)(x) ≈ OWA_CVaR(; alpha = 1.0, w = aw)(x)
        @test OWA_CVaR_RG(; alpha = 1, beta = 1, w = aw)(x) ≈ 0 atol = 1e-12
        v = [-1; zeros(Int, T - 2); 1]
        for alg in (exact, ApproximateOrderedWeightsArray())
            @test OrderedWeightsArray(; owa = v, w = aw, formulation = alg)(x) ≈
                  OrderedWeightsArray(; owa = float.(v), w = aw, formulation = alg)(x)
        end
        @test OrderedWeightsArrayRange(; owa_lo = v, w = aw)(x) ≈
              OrderedWeightsArrayRange(; owa_lo = float.(v), w = aw)(x)
    end
    @testset "A vector and a plain function take the interpolant" begin
        om = owa_l_moment_crm(T; k = 4)
        p = wv ./ sum(wv)
        C = [0; cumsum(om)]
        G(u) = (t = clamp(u * T, 0, T); k = min(floor(Int, t), T - 1);
                C[k + 1] + (t - k) * om[k + 1])
        o = sortperm(x)
        P = [0; cumsum(p[o])]
        ref = sum(x[o[k]] * (G(P[k + 1]) - G(P[k])) for k in 1:T)
        for f in (om, S -> owa_l_moment_crm(S; k = 4))
            @test OrderedWeightsArray(; owa = f, w = aw)(x) ≈ ref
        end
        # A vector of `Float32` keeps its type, as it does with no weights.
        @test isa(OrderedWeightsArray(; owa = Float32.(om),
                                      w = AnalyticWeights(Float32.(wv)))(Float32.(x)),
                  Float32)
        # The range of a function and that of its vector hold the same breakpoints.
        @test OrderedWeightsArrayRange(; owa_lo = S -> owa_tg(S; alpha = 0.5), w = aw)(x) ≈
              OrderedWeightsArrayRange(; owa_lo = owa_tg(T; alpha = 0.5), w = aw)(x)
    end
    @testset "The L-moments read the count of the weights" begin
        p = wv ./ sum(wv)
        # Order two and the orders above it read one count.
        @test PO.owa_moment_count(aw) ≈ inv(sum(abs2, p))
        @test PO.owa_moment_count(ProbabilityWeights(wv)) ≈ count(pos)
        @test PO.owa_moment_count(FrequencyWeights([2, 0, 3])) ≈ 5
        for k in (3, 4), W in (AnalyticWeights, ProbabilityWeights)
            r(v) = OrderedWeightsArray(; owa = LinearMoment(; k = k), w = W(v))
            # A row of weight zero is not in the sample.
            @test r(wv)(x) ≈ r(wv[pos])(x[pos])
        end
        # A whole count gives the weights of that count.
        d = PO.owa_distortion(LinearMoment(; k = 3), ProbabilityWeights(wv), T, :owa)
        @test PO.distortion_value(d, 0.3) ≈
              PO.distortion_value(PO.owa_interpolant(owa_l_moment_crm(count(pos); k = 3)),
                                  0.3)
        # A count between two whole numbers gives the mean of the neighbours, with no jump.
        g(n, u) = PO.distortion_value(PO.owa_count_distortion(LinearMoment(; k = 3), n,
                                                              :owa), u)
        for u in (0.1, 0.45, 0.9)
            @test g(7.25, u) ≈ 0.75 * g(7, u) + 0.25 * g(8, u)
            @test g(8 - 1e-6, u) ≈ g(8, u) atol = 1e-6
            @test g(8 + 1e-6, u) ≈ g(8, u) atol = 1e-6
        end
        @test issorted(PO.owa_count_distortion(LinearMoment(; k = 4), 9.4, :owa).s)
        # Fewer observations than the order have no L-moment of that order.
        y = [0.03, -0.01, 0.02, 0.01]
        for w in (AnalyticWeights([1, 1, 0, 0]), FrequencyWeights([1, 0, 1, 0]))
            @test_throws SingularFitError OWA_LMoment(; k = 3, w = w)(y)
        end
        @test_throws ArgumentError OWA_LMoment(; k = 3, w = Weights([1, 2, 1, 1]))(y)
        # The coefficients of a solve are those of the repeated sample too.
        slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                     settings = Dict("verbose" => false),
                     check_sol = (; allow_local = true, allow_almost = true))
        lm = LinearMoment(; weighting = OWAJuMP(; slv = slv), k = 5)
        for f in ([3, 1, 2, 4], [2, 2, 2, 2])
            @test OrderedWeightsArray(; owa = lm, w = FrequencyWeights(f))(y) ≈
                  OrderedWeightsArray(; owa = lm)(reduce(vcat, fill.(y, f)))
        end
    end
    @testset "Rules for a count that is not whole" begin
        mean_rule, rounded, polynomial = NeighbourMeanCount(), RoundedCount(),
                                         PolynomialCount()
        rules = (mean_rule, rounded, polynomial)
        lm(k, rule; kw...) = LinearMoment(; k = k, fractional_count = rule, kw...)
        risk(k, rule, w, y) = OWA_LMoment(; k = k, fractional_count = rule, w = w)(y)
        @test LinearMoment().fractional_count === mean_rule
        # The mass of each return at k = 3 and the count 3.5, by exact fractions from the
        # definition of the L-moments. The running maximum acts on the last one.
        y = [-0.03, 0.01, 0.02]
        f(e) = FrequencyWeights([1.5 + e, 1, 1])
        below = dot([-17, 12, 12] .// 63, y)
        above = dot([-58, 32, 40] .// 252, y)
        @test risk(3, rounded, f(-1e-6), y) ≈ below atol = 1e-6
        @test risk(3, rounded, f(1e-6), y) ≈ above atol = 1e-6
        # The count is a quotient, so a distance to the half below `sqrt(eps)` is rounding.
        @test risk(3, rounded, f(-1e-9), y) ≈ above atol = 1e-9
        @test abs(below - above) > 1e-4
        @test risk(3, mean_rule, f(0), y) ≈ (below + above) / 2
        @test risk(3, polynomial, f(0), y) ≈ dot([-28, 18, 18] .// 105, y)
        # An exact half rounds up. The quotient gives this Kish count of 4.5 a last bit below
        # it. Each mode keeps a whole count, also one that the quotient gives a last bit off.
        hw = AnalyticWeights([1, 2, 1, 1, 1])
        hy = [0.02, -0.01, 0.03, -0.04, 0.01]
        at(m, w, v) = PO.owa_risk(PO.owa_interpolant(owa_l_moment_crm(m; k = 3)), v, w)
        @test PO.owa_moment_count(hw) ≈ 4.5
        for (rule, m) in ((rounded, 5), (RoundedCount(; rounding = RoundDown), 4),
                          (RoundedCount(; rounding = RoundUp), 5),
                          (RoundedCount(; rounding = RoundNearest), 4))
            @test risk(3, rule, hw, hy) ≈ at(m, hw, hy)
            @test risk(3, rule, ProbabilityWeights([1, 2, 1, 3, 1]), hy) ≈
                  at(5, ProbabilityWeights([1, 2, 1, 3, 1]), hy)
        end
        @test !(at(4, hw, hy) ≈ at(5, hw, hy))
        # A count of 5.5 gives six with both nearest modes.
        gw = AnalyticWeights([5, 5, 4, 3, 3, 2])
        gy = [0.02, -0.01, 0.03, -0.04, 0.01, 0.0]
        @test PO.owa_moment_count(gw) ≈ 5.5
        for (mode, m) in ((RoundNearestTiesUp, 6), (RoundNearest, 6), (RoundDown, 5))
            @test risk(3, RoundedCount(mode), gw, gy) ≈ at(m, gw, gy)
        end
        # The check of the order reads the count before the rounding, so no mode lifts a
        # count above the order, and none takes a count at the order below it.
        down, up = RoundedCount(; rounding = RoundDown), RoundedCount(; rounding = RoundUp)
        for rule in (down, up)
            @test_throws SingularFitError risk(5, rule, hw, hy)
        end
        @test risk(4, down, hw, hy) ≈
              PO.owa_risk(PO.owa_interpolant(owa_l_moment_crm(4; k = 4)), hy, hw)
        @test risk(5, down, ProbabilityWeights([1, 2, 1, 3, 1]), hy) ≈
              risk(5, mean_rule, ProbabilityWeights([1, 2, 1, 3, 1]), hy)
        # The mode keeps its type through each constructor.
        @test RoundedCount(; rounding = RoundDown) === RoundedCount(RoundDown)
        @test lm(3, down).fractional_count.rounding === RoundDown
        @test OWA_LMoment(; k = 3, fractional_count = down).owa.fractional_count === down
        # The other two have no jump where the rounded count has one, and none at a whole
        # count.
        for k in (3, 4, 5), rule in (mean_rule, polynomial), c in (7.5, 8)
            v = [0.03, -0.01, 0.0, 0.02, -0.02]
            g(e) = risk(k, rule, FrequencyWeights([c - 6 + e, 1, 2, 1, 2]), v)
            @test g(-1e-8) ≈ g(1e-8) atol = 1e-7
            @test g(0) ≈ g(1e-8) atol = 1e-7
        end
        # Whole counts give the same bits, and so do no weights and order two.
        n = zeros(Int, T)
        n[1:8] .= [3, 1, 2, 1, 1, 4, 1, 2]
        half = AnalyticWeights(float.(eachindex(x) .<= 20))
        for k in (2, 3, 4, 6), w in (FrequencyWeights(n), half, nothing)
            @test risk(k, mean_rule, w, x) ===
                  risk(k, rounded, w, x) ===
                  risk(k, polynomial, w, x)
        end
        @test allequal(risk(2, rule, aw, x) for rule in rules)
        @test allunique(risk(3, rule, aw, x) for rule in rules)
        # The polynomial takes the value of the interpolant at each whole place.
        for k in 3:8, m in (k, k + 1, 25)
            b = lm(k, polynomial)
            d = PO.owa_moment_polynomial(PO.owa_moment_coefficients(b.weighting, m, k),
                                         float(m))
            @test [d.g(i / m) for i in 1:m] ≈ cumsum(b(m))
        end
        # A range takes the difference of its tails in each pair of forms.
        p4 = lm(4, polynomial)
        for (lo, hi) in
            ((p4, reverse ∘ p4), (p4, reverse ∘ OrderedWeightsArrayTailGini(; alpha = 0.3)),
             (owa_wr, reverse ∘ p4), (owa_gmd(T), reverse ∘ p4), (p4, reverse(owa_gmd(T)))),
            w in (aw, FrequencyWeights(fill(0.5, T)))

            @test OrderedWeightsArrayRange(; owa_lo = lo, owa_hi = hi, w = w)(x) ≈
                  OrderedWeightsArray(; owa = lo, w = w)(x) -
                  OrderedWeightsArray(; owa = hi, w = w)(x)
        end
        # The coefficients of a programme are the mean of those of the two neighbours.
        slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                     settings = Dict("verbose" => false),
                     check_sol = (; allow_local = true, allow_almost = true))
        for alg in (MaximumEntropy(), MinimumSumSquares(), MinimumSquaredDistance())
            jm = OWAJuMP(; slv = slv, obj = alg)
            a, b = PO.owa_moment_coefficients(jm, 9, 5),
                   PO.owa_moment_coefficients(jm, 10, 5)
            @test sum(a) ≈ 1 rtol = 1e-6
            @test PO.owa_l_moment_matrix(9, 5) * a ≈ owa_l_moment_crm(9, jm; k = 5) rtol = 1e-4
            @test PO.owa_moment_coefficients(jm, 9.25, 5) ≈ 0.75 * a + 0.25 * b rtol = 1e-4
            @test PO.owa_moment_coefficients(jm, 9.0, 5) ≈ a rtol = 1e-4
        end
        # The programme of order three is infeasible.
        @test (@test_logs (:warn, r"Reverting to ncrra_coefficients") match_mode = :any PO.owa_moment_coefficients(OWAJuMP(;
                                                                                                                           slv = slv),
                                                                                                                   30,
                                                                                                                   3)) ≈
              PO.ncrra_coefficients(Float64, 2, 0.5)
        # The element type reaches the loop, so no coefficient is boxed: 18 numbers take 208
        # bytes, and one box for each took 544.
        ncrra(m) = PO.ncrra_coefficients(Float64, m, 0.5)
        ncrra(18)
        @test @allocated(ncrra(18)) < 400
    end
    @testset "No weights and equal weights" begin
        for f in builders
            ref = OrderedWeightsArray(; owa = f)(x)
            v = isa(f, AbstractVector) ? f : f(T)
            @test ref ≈ dot(v, sort(x))
            for w in (ones(T), fill(0.3, T))
                @test OrderedWeightsArray(; owa = f, w = AnalyticWeights(w))(x) ≈ ref
                # The distortion itself gives the same value.
                d = PO.owa_distortion(f, AnalyticWeights(w), T, :owa)
                @test PO.owa_risk(d, x, AnalyticWeights(w)) ≈ ref
            end
            @test OrderedWeightsArray(; owa = f, w = FrequencyWeights(ones(Int, T)))(x) ≈
                  ref
        end
        # A count of one is the sample itself, so the weights keep their bits and their type.
        @test PO.owa_form(owa_gmd, FrequencyWeights(ones(Int, T)), T, :owa) === owa_gmd(T)
        # Equal frequencies above one give the pairs of the repeated sample.
        w2 = FrequencyWeights(fill(2, T))
        for f in (owa_gmd, owa_l_moment, LinearMoment(), owa_wr, LinearMoment(; k = 4),
                  S -> owa_l_moment_crm(S; k = 3), reverse ∘ owa_tg)
            @test OrderedWeightsArray(; owa = f, w = w2)(x) ≈
                  OrderedWeightsArray(; owa = f)(repeat(x, 2))
        end
        # The form is a sorted vector, so the sorting network takes it. A vector states no
        # weights for another count, and it does not change.
        v = PO.owa_form(LinearMoment(; k = 4), w2, T, :owa)
        @test isa(v, Vector) && length(v) == T && issorted(v)
        @test PO.owa_form(owa_gmd(T), w2, T, :owa) == owa_gmd(T)
        # Equal counts that are not whole give a vector too, so a range can hold a vector
        # beside a builder.
        h = FrequencyWeights(fill(0.5, T))
        @test OWA_GMD(; w = h)(x) ≈ OWA_GMD()(x) * (T - 1) / T * (T / 2) / (T / 2 - 1)
        # The vector is sorted at each element type, so the sorting network takes it. Equal
        # weights beside each other are one number, and not two that differ by a last bit.
        for F in (Float32, Float64, BigFloat), TS in (24, T, 60), c in (0.5, 2),
            f in (owa_gmd, owa_rg, owa_cvar, owa_tg, owa_tg_rg, LinearMoment(; k = 3),
                  LinearMoment(; k = 4), S -> owa_l_moment_crm(S; k = 3))

            hs = FrequencyWeights(fill(F(c), TS))
            v = PO.owa_form(f, hs, TS, :owa)
            @test isa(v, Vector) && issorted(v)
            # They are the steps of the distortion, with its two jumps.
            d = PO.owa_distortion(f, hs, TS, :owa)
            ref = diff([PO.distortion_value(d, k / eltype(v)(TS)) for k in 0:TS])
            ref[1] += d.lo
            ref[end] += d.hi
            @test v ≈ ref
            # A whole count gives each return the sum of the weights of its copies.
            if c == 2
                @test v ≈ vec(sum(reshape(f(2 * TS), 2, TS); dims = 1))
            end
        end
        # A builder with a distortion of its own reads no vector of the repeated sample, whose
        # length here is more than the memory holds.
        @test OWA_CVaR(; alpha = 0.13, w = FrequencyWeights(fill(10^12, T)))(x) ≈
              ConditionalValueatRisk(; alpha = 0.13)(x)
        # Frequencies that sum to less than one hold no observation.
        @test_throws SingularFitError OrderedWeightsArray(; owa = S -> owa_cvar(S, 0.21),
                                                          w = FrequencyWeights(wv ./
                                                                               (2 * sum(wv))))(x)
        @test OrderedWeightsArrayRange(; owa_lo = owa_tg(T), owa_hi = owa_wr, w = h)(x) ≈
              OrderedWeightsArrayRange(; owa_lo = owa_tg(T), owa_hi = owa_wr)(x)
        @test OrderedWeightsArrayRange(; owa_lo = owa_gmd, w = w2)(x) ≈
              2 * OWA_GMD()(repeat(x, 2))
    end
    @testset "Construction, factory and view" begin
        for M in (OrderedWeightsArray, OrderedWeightsArrayRange)
            @test isnothing(M().w)
            @test_throws PO.IsEmptyError M(; w = AnalyticWeights(Float64[]))
            @test_throws DomainError M(; w = AnalyticWeights([1.0, -1.0]))
            @test_throws DimensionMismatch M(; w = AnalyticWeights(ones(T + 1)))(x)
        end
        @test_throws DimensionMismatch OrderedWeightsArray(; owa = owa_gmd(T + 1), w = aw)(x)
        # The positional constructors take the weights before the formulation.
        rs = RiskMeasureSettings(; scale = 2.0)
        @test OrderedWeightsArray(rs, owa_tg, aw, exact).w === aw
        @test OrderedWeightsArrayRange(rs, owa_tg, ReversedOWAWeights(), aw, exact).w === aw
        @test_throws PO.IsEmptyError OrderedWeightsArray(rs, Float64[], aw, exact)
        X = randn(rng, T, 3) ./ 50
        pr = LowOrderPrior(; X = X, mu = vec(mean(X; dims = 1)), sigma = cov(X), w = aw)
        pr0 = LowOrderPrior(; X = X, mu = pr.mu, sigma = pr.sigma)
        own = AnalyticWeights(collect(1.0:T))
        for r in (OWA_GMD(), OWA_TG_RG())
            @test PO.factory(r, pr).w === aw
            @test PO.factory(r, pr0) === r
            wp = fill(1 / 3, 3)
            @test expected_risk(r, wp, pr) ≈ PO.factory(r, pr)(X * wp)
            @test !(expected_risk(r, wp, pr) ≈ expected_risk(r, wp, pr0))
        end
        @test PO.factory(OWA_GMD(; w = own), pr).w === own
        # A rule in a builder counts its scenarios under the weights of the measure, as the
        # rule of a measure that holds its own level does.
        rule = CountOf(4)
        for (r, ref) in ((OrderedWeightsArray(;
                                              owa = OrderedWeightsArrayConditionalValueatRisk(;
                                                                                              alpha = rule),
                                              w = own),
                          ConditionalValueatRisk(; alpha = rule, w = own)),
                         (OrderedWeightsArrayRange(;
                                                   owa_lo = OrderedWeightsArrayConditionalValueatRisk(;
                                                                                                      alpha = rule),
                                                   w = own),
                          ConditionalValueatRiskRange(; alpha = rule, beta = rule, w = own)))
            wp = fill(1 / 3, 3)
            @test expected_risk(r, wp, pr) ≈ expected_risk(ref, wp, pr)
        end
        tails = PO.range_tails(OWA_TG_RG(; w = own))
        @test tails.loss.w === tails.gain.w === own
    end
    @testset "Two ends of rational numbers are one end only when they are equal (#3161)" begin
        z = 0 // 1
        a = PO.OrderedWeightsArrayDistortion(z, [1 // 2, 1 // 1], [1 // 1, 2 // 1], z, z,
                                             3 // 2)
        b = PO.OrderedWeightsArrayDistortion(z, [1 // 3, 1 // 1], [3 // 1, 5 // 1], z, z,
                                             13 // 3)
        d = a - b
        @test d.u == [1 // 3, 1 // 2, 1 // 1] && eltype(d.u) == Rational{Int}
        @test d.s == [-2, -4, -3]
        @test d.total == sum(d.s .* diff([0; d.u])) == -17 // 6
    end
    @testset "Distortion" begin
        d = PO.owa_distortion(OrderedWeightsArrayTailGini(; alpha = 0.3, a_sim = 5), aw, T,
                              :owa)
        rd = reverse(reverse(d))
        @test rd.u ≈ d.u && rd.s == d.s && rd.lo == d.lo && rd.hi == d.hi
        g = PO.owa_distortion(owa_gmd, aw, T, :owa)
        # The norm is the integral of the power of the density.
        for (e, k) in Iterators.product((d, g, g - reverse(d)), (2.0, 3.0))
            grid = ((1:200_000) .- 0.5) ./ 200_000
            dens = [e.q * (2 * u - 1) + e.s[searchsortedfirst(e.u, u)] for u in grid]
            @test PO.owa_density_norm(e, k, T) ≈ (T^(1 - k) * mean(abs.(dens) .^ k))^(1 / k) rtol = 1e-3
        end
        # A step function in descending order is put in ascending order.
        a = PO.arrange_distortion(-d)
        @test issorted(a.s) && a.u[end] == 1
        # The box holds the mass of each observation, whatever the order of the returns.
        p = wv ./ sum(wv)
        l, h = PO.owa_box(g, p)
        @test all(l .<= h) && sum(l) <= 0 <= sum(h)
        # At equal weights, the interpolant gives the box and the norm of the vector.
        om = owa_l_moment_crm(T; k = 4)
        i = PO.arrange_distortion(PO.owa_distortion(om, aw, T, :owa))
        l, h = PO.owa_box(i, fill(1 / T, T))
        @test all(isapprox.(l, minimum(om); atol = 1e-12)) &&
              all(isapprox.(h, maximum(om); atol = 1e-12))
        @test PO.owa_density_norm(i, 3.0, T) ≈ norm(om, 3)
    end
    @testset "MeanRisk" begin
        TX, N = 40, 5
        X = randn(rng, TX, N) ./ 100
        X[1:10, :] .-= 0.004 .* (1:N)'
        w = rand(rng, TX)
        w[1:10] .*= 4
        w[[5, 17]] .= 0
        w = AnalyticWeights(w)
        slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                     settings = Dict("verbose" => false, "max_step_fraction" => 0.75),
                     check_sol = (; allow_local = true, allow_almost = true))
        mkpr(w) = LowOrderPrior(; X = X, mu = vec(mean(X; dims = 1)), sigma = cov(X), w = w)
        mkopt(w) = JuMPOptimiser(; pe = mkpr(w), slv = slv)
        opt, opt0 = mkopt(w), mkopt(nothing)
        solve(r, opt) = optimise(MeanRisk(; r = r, obj = MinimumRisk(), opt = opt))
        # The name, the measure, and the largest gap of the approximate model, measured.
        cases = ((OWA_GMD, (;), 0.02), (OWA_CVaR, (; alpha = 0.13), 1e-5),
                 (OWA_TG, (; alpha = 0.2, a_sim = 20), 0.01), (OWA_WR, (;), 1e-5),
                 (OWA_RG, (;), 1e-5), (OWA_CVaR_RG, (; alpha = 0.13, beta = 0.3), 1e-5),
                 (OWA_TG_RG, (; alpha = 0.2, a_sim = 20), 0.02),
                 (OWA_LMoment, (; k = 4), 0.2),
                 ((; kw...) -> OrderedWeightsArray(; owa = owa_tg(TX; alpha = 0.3), kw...),
                  (;), 0.02),
                 ((; kw...) -> OrderedWeightsArrayRange(; owa_lo = owa_gmd, kw...), (;),
                  0.02))
        for (f, kw, gap) in cases
            re, ra = f(; kw..., formulation = exact), f(; kw...)
            rw = PO.factory(re, opt.pe)
            se, sa, s0 = solve(re, opt), solve(ra, opt), solve(re, opt0)
            @test isa(se.retcode, OptimisationSuccess) &&
                  isa(sa.retcode, OptimisationSuccess)
            best = rw(X * se.w)
            # The model of the exact form states the risk that `expected_risk` reads.
            @test objective_value(se.model) ≈ expected_risk(re, se.w, opt.pe) rtol = 1e-4
            # The approximate model lies at or above it, by no more than the measured gap.
            ga = objective_value(sa.model) / rw(X * sa.w) - 1
            @test -1e-4 <= ga <= gap
            @test rw(X * sa.w) >= best * (1 - 1e-5)
            # The weights of the measure give the same model as those of the prior.
            @test solve(f(; kw..., formulation = exact, w = w), opt0).w ≈ se.w rtol = 1e-4
            if f !== OWA_WR
                @test !isapprox(s0.w, se.w; rtol = 1e-3)
                @test rw(X * s0.w) > best * (1 + 1e-4)
            end
            @test_throws "takes no observation weights that differ" solve(f(; kw...,
                                                                            formulation = SortingNetworkOrderedWeightsArray()),
                                                                          opt)
        end
        # The exact optimum of the CVaR is that of the measure with its own programme.
        @test solve(OWA_CVaR(; alpha = 0.13, formulation = exact), opt).w ≈
              solve(ConditionalValueatRisk(; alpha = 0.13), opt).w rtol = 1e-3
        @testset "The rules for a count that is not whole" begin
            lm(rule, alg; k = 3, kw...) = OWA_LMoment(; k = k, fractional_count = rule,
                                                      formulation = alg, kw...)
            for rule in (NeighbourMeanCount(), RoundedCount())
                r = lm(rule, exact)
                s = solve(r, opt)
                @test objective_value(s.model) ≈ expected_risk(r, s.w, opt.pe) rtol = 1e-4
            end
            net = SortingNetworkOrderedWeightsArray()
            apx = ApproximateOrderedWeightsArray()
            bad = "Use `NeighbourMeanCount()`"
            hw = FrequencyWeights(fill(0.5, TX))
            pl = LinearMoment(; k = 3, fractional_count = PolynomialCount())
            for alg in (exact, apx, net)
                @test_throws bad solve(lm(PolynomialCount(), alg), opt)
                @test_throws bad solve(lm(PolynomialCount(), alg; w = hw), opt0)
                @test_throws bad solve(OrderedWeightsArrayRange(; owa_lo = pl,
                                                                formulation = alg), opt)
            end
            # Order two and whole counts have the programme of the other rules.
            cw = FrequencyWeights([isodd(t) ? 2 : 1 for t in 1:TX])
            for alg in (exact, apx), (k, w) in ((2, nothing), (3, cw))
                @test solve(lm(PolynomialCount(), alg; k = k, w = w), opt).w ==
                      solve(lm(NeighbourMeanCount(), alg; k = k, w = w), opt).w
            end
        end
        @testset "Equal weights give the unweighted model" begin
            for e in (AnalyticWeights(fill(0.5, TX)), FrequencyWeights(ones(Int, TX))),
                alg in (exact, ApproximateOrderedWeightsArray(),
                        SortingNetworkOrderedWeightsArray()), f in (OWA_GMD, OWA_TG_RG)

                r = f(; formulation = alg)
                a, b = solve(r, mkopt(e)), solve(r, opt0)
                @test num_variables(a.model) == num_variables(b.model)
                @test a.w ≈ b.w rtol = 1e-6
            end
        end
        @testset "Weights that hold a range" begin
            for alg in (exact, ApproximateOrderedWeightsArray())
                a, b = map((aweights(1:TX), aweights(collect(1:TX)))) do v
                    return solve(OrderedWeightsArray(; formulation = alg, w = v), opt0)
                end
                @test isa(a.retcode, OptimisationSuccess)
                @test a.w ≈ b.w rtol = 1e-10
            end
        end
        @testset "The gain side of a range" begin
            # A model with the measure on the negated returns is the measure of `-X`.
            wp = collect(range(0.1, 0.3; length = N))
            for alg in (exact, ApproximateOrderedWeightsArray()),
                r in (OWA_CVaR(; alpha = 0.13, formulation = alg, w = w),
                      OWA_WR(; formulation = alg, w = w), OWA_RG(; formulation = alg, w = w),
                      OWA_CVaR_RG(; alpha = 0.13, beta = 0.3, formulation = alg, w = w))

                m = JuMP.Model(Clarabel.Optimizer)
                set_silent(m)
                PO.set_model_scales!(m, 1, 1)
                # An anonymous variable, because a named one would take the place of `w` here.
                m[:w] = JuMP.@variable(m, [1:N])
                JuMP.@constraint(m, m[:w] == wp)
                JuMP.@expression(m, k, 1)
                PO.set_model_observations!(m, TX)
                rk = PO.set_risk_constraints!(m, 1, r, MeanRisk(; r = r, opt = opt), opt.pe;
                                              loss = false)
                JuMP.@objective(m, Min, rk)
                optimize!(m)
                @test value(rk) ≈ r(-X * wp) rtol = 1e-4
            end
        end
    end
end
