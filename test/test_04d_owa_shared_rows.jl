# The measures of one build share the rows that do not read their weights (#3045): the sorting
# network of the ordered weights arrays, and the distances of the pairs of observations. A second
# measure with another `ordering`, or with the other pair formulation, states the same risk on
# rows of its own, so it gives the unshared model to compare with.
using PortfolioOptimisers, StatsBase, Clarabel, Test, StableRNGs, LinearAlgebra, JuMP

# A range of a user's own, because no range of the library takes an `OrderedWeightsArray` tail.
struct SharedRowsRange{T1, T2, T3} <: PortfolioOptimisers.AbstractRangeRiskMeasure
    settings::T1
    loss::T2
    gain::T3
end
# A range with a bound rebuilds each tail by keyword, a range in a tail too.
SharedRowsRange(; settings, loss, gain) = SharedRowsRange(settings, loss, gain)
function PortfolioOptimisers.risk_input_kind(::SharedRowsRange)
    return PortfolioOptimisers.NetReturnsInput()
end
function PortfolioOptimisers.range_tails(r::SharedRowsRange)
    return PortfolioOptimisers.RangeTails(r.loss, r.gain)
end
PortfolioOptimisers.range_risk_key(::SharedRowsRange) = :shared_rows_range_risk_
(r::SharedRowsRange)(x::PortfolioOptimisers.VecNum) = r.loss(x) + r.gain(-x)

@testset "Shared rows of the ordered weights arrays" begin
    PO = PortfolioOptimisers
    rng = StableRNG(3045)
    T, N = 24, 4
    X = randn(rng, T, N) .* [0.01 0.012 0.015 0.02] .+ [0.0002 0.0006 0.0012 0.0025]
    rd = ReturnsResult(; nx = ["A", "B", "C", "D"], X = X)
    pr = LowOrderPrior(; X = X, mu = vec(mean(X; dims = 1)), sigma = cov(X))
    slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                 check_sol = (; allow_local = true, allow_almost = true),
                 settings = Dict("verbose" => false, "tol_gap_abs" => 1e-10,
                                 "tol_gap_rel" => 1e-10, "tol_feas" => 1e-10))
    function solve(r; obj = MinimumRisk(), sca = SumScalariser())
        res = optimise(MeanRisk(; r = r, obj = obj,
                                opt = JuMPOptimiser(; pe = pr, slv = slv, sca = sca)), rd)
        @test isa(res.retcode, OptimisationSuccess)
        return res
    end
    vars(res) = JuMP.num_variables(res.model)
    rows(res) = JuMP.num_constraints(res.model; count_variable_in_set_constraints = true)
    rs(; kwargs...) = RiskMeasureSettings(; kwargs...)
    network = SortingNetworkOrderedWeightsArray()
    other = SortingNetworkOrderedWeightsArray(; ordering = WireOrdering())
    K = length(PO.sorting_network(BitonicMerge(), T))
    gmd(alg = network; kw...) = OrderedWeightsArray(; owa = owa_gmd, formulation = alg,
                                                    settings = rs(; kw...))
    tail(alg = network; kw...) = OrderedWeightsArray(; owa = owa_tg, formulation = alg,
                                                     settings = rs(; kw...))
    value_of(r, res) = expected_risk(r, res.w, pr)

    @testset "The list of the shared blocks" begin
        m = JuMP.Model()
        calls = Ref(0)
        block() = (calls[] += 1; [calls[]])
        share(id, term = rs(); prefix = Symbol("")) = PO.share_risk_rows!(block, m, :blocks,
                                                                          id, term;
                                                                          prefix = prefix)
        a = share((network, 1:3))
        @test share((network, [1, 2, 3])) === a
        @test share((network, 1:3), rs(; scale = 0.0)) === a
        @test share((network, 1:3), rs(; scale = -1.0, rke = false)) === a
        @test calls[] == 1
        @test share((network, 1:4)) == [2]
        @test share((other, 1:3)) == [3]
        @test share((network, 1:3); prefix = :a_) == [4]
        @test length(m[:blocks]) == 3 && length(m[:a_blocks]) == 1
        # The objective raises the risk of a negative scale, so its block is never shared.
        @test share((network, 1:3), rs(; scale = -1.0)) == [5]
        @test share((network, 1:3), rs(; scale = -1.0)) == [6]
        @test length(m[:blocks]) == 3
        @test PO.observation_pairs([2, 3, 5]) == ([3, 5, 5], [2, 2, 3])
        @test PO.observation_pairs([7]) == (Int[], Int[])
    end

    @testset "One network for each measure of the family" begin
        one = solve(gmd())
        @test vars(one) == N + T + 2 * K
        @test length(one.model[:sowa_z_1]) == 2 * K
        range_r = OrderedWeightsArrayRange(; formulation = network)
        bdv = BrownianDistanceVariance()
        four = solve([gmd(), tail(), range_r, bdv])
        m = four.model
        # The distance variance adds its mean and its mean distance.
        @test vars(four) == vars(one) + 2
        @test length(m[:sorting_networks]) == 1
        for (z, eq, a, b) in ((:sowa_z_2, :csowa_eq_2, :csowa_a_2, :csowa_b_2),
                              (:sowa_range_z_3, :csowa_range_eq_3, :csowa_range_a_3, :csowa_range_b_3),
                              (:bdvariance_sowa_z_4, :cbdvariance_sowa_eq_4, :cbdvariance_sowa_a_4,
                               :cbdvariance_sowa_b_4))
            @test m[z] === m[:sowa_z_1]
            @test m[eq] == m[:csowa_eq_1]
            @test m[a] == m[:csowa_a_1]
            @test m[b] == m[:csowa_b_1]
        end
        # Each measure keeps an expression of its own, and the shared sort is exact for each.
        x = X * four.w
        for (key, r) in
            ((:sowa_risk_1, gmd()), (:sowa_risk_2, tail()), (:sowa_range_risk_3, range_r),
             (:bdvariance_risk_4, bdv))
            @test isapprox(JuMP.value(m[key]), r(x); rtol = 5e-5)
        end
        two, own = solve([gmd(), tail()]), solve([gmd(), tail(other)])
        @test vars(two) == vars(one)
        @test rows(two) == rows(one)
        @test vars(own) == vars(one) + 2 * K
        @test rows(own) == rows(one) + 3
    end

    @testset "The optimum is the one of two networks" begin
        lo, hi = solve([gmd(), tail()]), solve(NoRisk(); obj = MaximumReturn())
        ub(r) = (value_of(r, lo) + value_of(r, hi)) / 2
        ug, ut = ub(gmd()), ub(tail())
        # Each anonymous function has a type of its own, so the element type is `Tuple`.
        cases = Tuple[(alg -> [gmd(), tail(alg; scale = 0.7)], obj)
                      for obj in (MinimumRisk(), MaximumUtility(; l = 0.5), MaximumRatio())]
        append!(cases,
                [(alg -> [gmd(), tail(alg; ub = ut, rke = false)], obj)
                 for obj in (MinimumRisk(), MaximumRatio(), MaximumReturn())])
        push!(cases, (alg -> [gmd(; ub = ug), tail(alg; ub = ut)], MaximumReturn()),
              (alg -> [BrownianDistanceVariance(), tail(alg)], MinimumRisk()),
              (alg -> [gmd(), OrderedWeightsArrayRange(; formulation = alg)],
               MinimumRisk()))
        # Two equal distance variances, one with a bound: they share one network, and the bound
        # of one measure holds beside the other.
        dv(; kw...) = BrownianDistanceVariance(; settings = rs(; kw...))
        least = solve(dv())
        ud = (value_of(dv(), least) + value_of(dv(), hi)) / 2
        twin = solve([dv(), dv(; ub = ud)]; obj = MaximumReturn())
        solo = solve(dv(; ub = ud); obj = MaximumReturn())
        @test length(twin.model[:sorting_networks]) == 1
        @test twin.model[:bdvariance_sowa_z_1] === twin.model[:bdvariance_sowa_z_2]
        @test value_of(dv(), twin) <= ud * (1 + 1e-5)
        @test isapprox(twin.w, solo.w; atol = 1e-4)
        for (r, obj) in cases
            res, ref = solve(r(network); obj = obj), solve(r(other); obj = obj)
            @test vars(res) + 2 * K == vars(ref)
            @test isapprox(res.w, ref.w; atol = 1e-4)
        end
        bnd = solve([gmd(; ub = ug), tail(; ub = ut)]; obj = MaximumReturn())
        @test value_of(gmd(), bnd) <= ug * (1 + 1e-5)
        @test value_of(tail(), bnd) <= ut * (1 + 1e-5)
        for sca in (MaximumScalariser(), LogSumExpScalariser(; gamma = 100))
            res, ref = solve([gmd(), tail()]; sca = sca),
                       solve([gmd(), tail(other)]; sca = sca)
            @test vars(res) + 2 * K == vars(ref)
            @test isapprox(res.w, ref.w; atol = 1e-4)
        end
    end

    @testset "A measure that keeps its own network" begin
        # Another network, or another order of its variables.
        merge = SortingNetworkOrderedWeightsArray(; merge = OddEvenMerge())
        res = solve([gmd(), tail(other), tail(merge), gmd(other)])
        @test length(res.model[:sorting_networks]) == 3
        @test res.model[:sowa_z_4] === res.model[:sowa_z_2]
        @test res.model[:sowa_z_2] !== res.model[:sowa_z_1]
        # The objective raises a risk of negative scale to its bound, on a network of its own.
        # The other measures then keep the optimum that the bound alone gives.
        low = solve(gmd())
        ub = 1.5 * value_of(tail(), low)
        neg = tail(; scale = -1.0, ub = ub)
        for r in ([gmd(), neg], [neg, gmd()])
            res = solve(r)
            @test length(res.model[:sorting_networks]) == 1
            @test res.model[:sowa_z_1] !== res.model[:sowa_z_2]
            @test isapprox(res.w, low.w; atol = 1e-4)
            i = findfirst(!=(neg), r)
            @test isapprox(JuMP.value(res.model[Symbol(:sowa_risk_, i)]),
                           value_of(gmd(), res); rtol = 5e-5)
        end
        # With `rke = false` the objective does not read the scale, so the network is shared.
        res = solve([gmd(), tail(; scale = -1.0, ub = ub, rke = false)])
        @test res.model[:sowa_z_1] === res.model[:sowa_z_2]
        # A tracked risk reads the weights of its own build.
        for alg in (IndependentVariableTracking(), DependentVariableTracking())
            track = RiskTrackingRiskMeasure(; tr = WeightsTracking(; w = fill(0.25, 4)),
                                            r = gmd(), tracking = alg)
            m = solve([gmd(), track]).model
            p = isa(alg, IndependentVariableTracking) ? :tr_iv_2_ : :tr_dv_2_
            @test length(m[:sorting_networks]) ==
                  length(m[Symbol(p, :sorting_networks)]) ==
                  1
            @test m[Symbol(p, :sowa_z_1)] !== m[:sowa_z_1]
        end
    end

    @testset "The tails of a range read the scale of the range" begin
        # The settings of a tail say `rke = false` and a scale of one. The keyword `term` alone
        # tells its builder that the objective raises the range.
        off = rs(; rke = false)
        fw = FrequencyWeights(mod.(1:T, 3))
        # The builders alone, because the square of a raised distance variance is not convex.
        function build(r)
            m = JuMP.Model()
            PO.set_model_scales!(m, 1, 1)
            m[:w] = JuMP.@variable(m, [1:N])
            JuMP.@expression(m, k, 1)
            PO.set_model_observations!(m, T)
            head = MeanRisk(; r = r, opt = JuMPOptimiser(; pe = pr, slv = slv))
            for (i, ri) in enumerate(r)
                PO.set_risk_constraints!(m, i, ri, head, pr)
            end
            return m
        end
        exact = ExactOrderedWeightsArray()
        bdv(st; kw...) = BrownianDistanceVariance(; settings = st, kw...)
        forms = ((st -> OrderedWeightsArray(; formulation = network, settings = st),
                  :sowa_z_, :sorting_networks),
                 (st -> OrderedWeightsArrayRange(; formulation = network, settings = st),
                  :sowa_range_z_, :sorting_networks),
                 (st -> OrderedWeightsArray(; formulation = exact, w = fw, settings = st),
                  :owa_d_, :owa_pairs),
                 (st -> bdv(st), :bdvariance_sowa_z_, :sorting_networks),
                 (st -> bdv(st; w = fw, mean_distance = exact), :bdvariance_owa_d_,
                  :owa_pairs),
                 (st -> bdv(st; w = fw,
                            mean_distance = InequalityBrownianDistanceVariance()), :Dt_,
                  :bdvariance_pairs),
                 (st -> bdv(st; w = fw,
                            mean_distance = NormOneConeBrownianDistanceVariance()), :Dt_,
                  :bdvariance_pairs))
        for (form, key, list) in forms, ub in (nothing, 1.0)
            t = form(off)
            # A range in the loss tail gives `term` to tails of its own.
            nest(st) = SharedRowsRange(st, SharedRowsRange(off, t, t), t)
            names = Symbol.(key, (1, :loss_loss_2, :gain_loss_2, :gain_2))
            m = build([form(rs()), nest(rs(; ub = ub))])
            @test all(n -> m[n] === m[names[1]], names)
            @test length(m[list]) == 1
            m = build([form(rs()), nest(rs(; scale = -1.0, ub = ub))])
            @test allunique(objectid(m[n]) for n in names)
            @test length(m[list]) == 1
        end
        # The raised tails stop at their bound, and the other measure keeps its optimum.
        low = solve(gmd())
        x = X * low.w
        ul, ug = 1.5 * tail()(x), 1.5 * tail()(-x)
        for r in (SharedRowsRange(rs(; scale = -1.0, ub = ul + ug), tail(; rke = false),
                                  tail(; rke = false)),
                  SharedRowsRange(rs(; scale = -1.0), tail(; rke = false, ub = ul),
                                  tail(; rke = false, ub = ug)))
            res = solve([gmd(), r])
            @test isapprox(res.w, low.w; atol = 1e-4)
            @test isapprox(JuMP.value(res.model[:sowa_risk_1]), value_of(gmd(), res);
                           rtol = 5e-5)
        end
    end

    @testset "The distances of the pairs" begin
        count = rand(rng, 1:3, T)
        count[1:3] .= 0
        fw1 = FrequencyWeights(count)
        fw2 = FrequencyWeights(count .* (1:T))
        full = FrequencyWeights(collect(1:T))
        inequality = InequalityBrownianDistanceVariance()
        norm_one = NormOneConeBrownianDistanceVariance()
        exact = ExactOrderedWeightsArray()
        bdv(w, alg; kw...) = BrownianDistanceVariance(; w = w, mean_distance = alg,
                                                      settings = rs(; kw...))
        P = div((T - 3) * (T - 4), 2)
        for (alg, alt, keys) in
            ((inequality, norm_one, (:Dt_, :Dx_, :cp_bdvariance_, :cn_bdvariance_)),
             (norm_one, inequality, (:Dt_, :Dx_, :cbdvariance_noc_)),
             (exact, inequality,
              (:bdvariance_owa_d_, :bdvariance_owa_delta_, :cbdvariance_owa_d_pos_,
               :cbdvariance_owa_d_neg_)))
            one = solve(bdv(fw1, alg))
            two = solve([bdv(fw1, alg), bdv(fw2, alg; scale = 3.0)])
            ref = solve([bdv(fw1, alg), bdv(fw2, alt; scale = 3.0)])
            # The second measure adds its mean and its mean distance.
            @test vars(two) == vars(one) + 2
            @test vars(ref) >= vars(two) + P
            @test isapprox(two.w, ref.w; atol = 1e-4)
            for key in keys
                @test two.model[Symbol(key, 1)] == two.model[Symbol(key, 2)]
            end
            x = X * two.w
            for (i, w) in enumerate((fw1, fw2))
                @test isapprox(JuMP.value(two.model[Symbol(:bdvariance_risk_, i)]),
                               bdv(w, alg)(x); rtol = 5e-5)
            end
            # Weights that are positive on other observations state other pairs.
            own = solve([bdv(fw1, alg), bdv(full, alg)])
            @test own.model[Symbol(keys[1], 1)] != own.model[Symbol(keys[1], 2)]
        end
        # No weights and weights that are positive everywhere state the same pairs.
        for alg in (inequality, norm_one)
            m = solve([bdv(nothing, alg), bdv(full, alg)]).model
            @test m[:Dt_1] === m[:Dt_2]
            @test length(m[:bdvariance_pairs]) == 1
        end
        # The exact form of an ordered weights array holds the same pairs.
        r = OrderedWeightsArray(; owa = owa_gmd, formulation = exact, w = fw1)
        res = solve([r, bdv(fw2, exact)])
        @test res.model[:owa_d_1] === res.model[:bdvariance_owa_d_2]
        @test isapprox(JuMP.value(res.model[:owa_risk_1]), r(X * res.w); rtol = 5e-5)
        # The objective raises a risk of negative scale, so it reads distances of its own.
        low = solve(r)
        r2 = OrderedWeightsArray(; owa = owa_gmd, formulation = exact, w = fw2)
        neg = OrderedWeightsArray(; owa = owa_gmd, formulation = exact, w = fw2,
                                  settings = rs(; scale = -1.0, ub = 1.5 * r2(X * low.w)))
        res = solve([r, neg])
        @test res.model[:owa_d_1] !== res.model[:owa_d_2]
        @test isapprox(res.w, low.w; atol = 1e-4)
        # The rows of the exact form with no weights hold the weights of the measure.
        m = solve([gmd(exact), tail(exact)]).model
        @test m[:cowa_1] != m[:cowa_2]
    end
end
