using JuMP

# A finaliser with no method of `level_weights`, which records the weights that it gets.
struct KeepsInput2946{T} <: PortfolioOptimisers.AbstractWeightFinaliser
    seen::T
end
function PortfolioOptimisers.opt_weight_bounds(wf::KeepsInput2946, wb::WeightBounds, w,
                                               ctx...)
    return copyto!(wf.seen, w)
end
@testset "A bound on an asset of zero risk leaves the rest by inverse risk (#2946)" begin
    using PortfolioOptimisers, Test, StableRNGs, LinearAlgebra, Clarabel, Statistics
    PO = PortfolioOptimisers
    N = 8
    V0 = [2, 3, 0, 1.7, 4, 1.4, 5, 2.4]
    X = randn(StableRNG(2946), 60, N)
    slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                 settings = Dict("verbose" => false),
                 check_sol = (; allow_local = true, allow_almost = true))
    solved(res) = isa(res.retcode, OptimisationSuccess)
    set(x, prs...) = (x = float.(collect(x)); foreach(p -> x[first(p)] = last(p), prs); x)
    bounds(; lb = (), ub = ()) = WeightBounds(; lb = set(zeros(N), lb...),
                                              ub = set(ones(N), ub...))
    prior_of(S, Y = X) = LowOrderPrior(; X = Y, mu = zeros(eltype(Y), N), sigma = S)
    small(V, e) = ifelse.(iszero.(V), e, V)
    # The inverse volatility head on the variances `V`.
    iv(V, wb; Y = X, kwargs...) = optimise(InverseVolatility(;
                                                             pe = prior_of(diagm(eltype(Y).(V)),
                                                                           Y), wb = wb,
                                                             kwargs...))
    # The limit of the book that keeps the ratios, by hand: assets at `fixed`, and the rest
    # of the budget by the inverse risks `c`.
    function shares(c, fixed...)
        w = zeros(N)
        foreach(p -> w[first(p)] = last(p), fixed)
        r = setdiff(1:N, first.(fixed))
        w[r] = (1 - sum(w)) .* c[r] ./ sum(c[r])
        return w
    end
    c0 = ifelse.(iszero.(V0), 0.0, inv.(sqrt.(V0)))
    row1 = shares(c0, 3 => 0.2)

    @testset "InverseVolatility gives the limit" begin
        V5 = set(V0, 5 => 0)
        cases = ((V0, bounds(; ub = (3 => 0.2,)), row1, 1e-8),
                 (V0, bounds(; lb = (7 => 0.15,), ub = (3 => 0.2,)),
                  shares(c0, 3 => 0.2, 7 => 0.15), 1e-8),
                 (V0, bounds(; ub = (3 => 0.2, 6 => 0.15)), shares(c0, 3 => 0.2, 6 => 0.15),
                  1e-8), (V0, bounds(; lb = (3 => 0.1,), ub = (3 => 0.2,)), row1, 1e-8),
                 (V0, WeightBounds(; lb = fill(-0.1, N), ub = set(ones(N), 3 => 0.2)), row1,
                  1e-8),
                 (V0, bounds(; lb = (1 => -0.2,), ub = (3 => 0.2, 1 => -0.05)),
                  shares(c0, 3 => 0.2, 1 => -0.05), 1e-8),
                 (V0, WeightBounds(; lb = zeros(N), ub = fill(0.2, N)), row1, 1e-8),
                 (V5, bounds(; ub = (3 => 0.2, 5 => 0.3)), shares(c0, 3 => 0.2, 5 => 0.3),
                  1e-8),
                 (V5, bounds(; ub = (3 => 0.2,)), set(zeros(N), 3 => 0.2, 5 => 0.8), 1e-4),
                 (V0, bounds(; lb = (1 => 0.1,), ub = (3 => 0.95,)),
                  set(zeros(N), 1 => 0.1, 3 => 0.9), 1e-4),
                 (V0, bounds(; lb = (1 => 0.5, 2 => 0.4), ub = (3 => 0.2,)),
                  set(zeros(N), 1 => 0.5, 2 => 0.4, 3 => 0.1), 1e-4),
                 (zeros(N), bounds(; ub = (3 => 0.05,)), set(fill(0.95 / 7, N), 3 => 0.05),
                  1e-8))
        for (V, wb, w, tol) in cases
            res = iv(V, wb)
            @test solved(res)
            @test res.w ≈ w atol = 1e-12
            @test iv(small(V, 1e-12), wb).w ≈ w atol = tol
        end
        # A floor under the share of its asset: the loop pins the asset at a small risk, and
        # the entropic projection gives the limit.
        wb = bounds(; lb = (7 => 0.05,), ub = (3 => 0.2,))
        res = iv(V0, wb)
        @test solved(res)
        @test res.w ≈ row1 atol = 1e-12
        @test iv(small(V0, 1e-12), wb; wf = EntropicWeightFinaliser()).w ≈ row1 atol = 1e-8
        # The variance in place of the volatility, and the type of the returns.
        wb = bounds(; ub = (3 => 0.2,))
        c2 = c0 .^ 2
        @test iv(V0, wb; sq = true).w ≈ shares(c2, 3 => 0.2) atol = 1e-12
        r32 = iv(V0, WeightBounds(; lb = 0.0f0, ub = Float32.(wb.ub)); Y = Float32.(X))
        @test solved(r32)
        @test r32.w isa Vector{Float32}
        @test r32.w ≈ row1 atol = 1e-6
    end

    @testset "Each finaliser gives the limit of its own answer" begin
        wb = bounds(; ub = (3 => 0.2,))
        equal = set(fill(0.8 / 7, N), 3 => 0.2)
        @test iv(V0, wb; wf = EntropicWeightFinaliser()).w ≈ row1 atol = 1e-12
        # A negative lower bound sends the entropic finaliser to the Euclidean projection.
        nb = WeightBounds(; lb = fill(-0.1, N), ub = wb.ub)
        @test iv(V0, nb; wf = EntropicWeightFinaliser()).w ≈ equal atol = 1e-12
        # An absent lower bound is zero, and the head resolves it to `-Inf` (#3101).
        ab = WeightBounds(; lb = nothing, ub = wb.ub)
        @test iv(V0, ab; wf = EntropicWeightFinaliser()).w ≈ row1 atol = 1e-12
        @test iv(small(V0, 1e-12), ab; wf = EntropicWeightFinaliser()).w ≈ row1 atol = 1e-8
        # An asset that the bounds short is outside the domain of the entropic projection.
        sb = WeightBounds(; lb = nothing, ub = set(wb.ub, 1 => -0.05))
        @test iv(V0, sb; wf = EntropicWeightFinaliser()).w ==
              iv(V0, sb; wf = EuclideanWeightFinaliser()).w
        @test iv(V0, wb; wf = EuclideanWeightFinaliser()).w ≈ equal atol = 1e-12
        # The rule of the threshold finaliser shares the rest, and `nothing` leaves cash.
        th(; kwargs...) = ThresholdWeightFinaliser(; lt = Threshold(; val = 0.1), kwargs...)
        for (wf, w) in ((th(), shares(set(c0, 5 => 0, 7 => 0), 3 => 0.2)),
                        (th(; wr = EvenRedistribution()), equal),
                        (th(; wr = AssetRedistribution(; idx = 7)), set(zeros(N), 3 => 0.2, 7 => 0.8)))
            res = iv(V0, wb; wf = wf)
            @test solved(res)
            @test res.w ≈ w atol = 1e-12
            @test iv(small(V0, 1e-24), wb; wf = wf).w ≈ w atol = 1e-8
        end
        res = @test_logs (:warn,) match_mode = :any iv(V0, wb; wf = th(; wr = nothing))
        @test solved(res)
        @test res.w == set(zeros(N), 3 => 0.2)
        # Each asset of zero risk is inside its bounds and under its threshold, and its cap
        # excludes it. The rest then needs the assets of positive risk.
        V3 = set(V0, 1 => 0, 2 => 0)
        cap = bounds(; ub = (1 => 0.5, 2 => 0.5, 3 => 0.5))
        res = iv(V3, cap;
                 wf = ThresholdWeightFinaliser(;
                                               lt = Threshold(;
                                                              val = set(zeros(N), 1 => 0.6,
                                                                        2 => 0.6, 3 => 0.6))))
        @test solved(res)
        @test res.w ≈ shares(set(c0, 1 => 0, 2 => 0), 3 => 0) atol = 1e-12
        # Under the threshold finaliser the levels are far apart, so three levels keep the
        # shares to a rounding error. The last asset has no threshold that removes it.
        wl3 = PO.WeightLevels([1.0, 1, 3, 5], [0, 1, 1, 2])
        th3 = ThresholdWeightFinaliser(; lt = Threshold(; val = [0.1, 0.1, 0.1, 0]))
        wb3 = WeightBounds(; lb = zeros(4), ub = [0.2, 1, 1, 1])
        w3 = PO.opt_weight_bounds(th3, wb3, PO.level_weights(th3, wb3, [1.0, 0, 0, 0], wl3))
        @test w3 ≈ [0.2, 0.2, 0.6, 0] atol = 1e-14
        # A finaliser with no method gets the limit book of today.
        seen = zeros(N)
        iv(V0, wb; wf = KeepsInput2946(seen))
        @test seen == set(zeros(N), 3 => 1)
    end

    @testset "A book of rational numbers has the levels of its floating-point book" begin
        # A `Rational` has no `floatmin` and no `eps`, and its book is as valid (#3160).
        c, k = [1 // 2, 1 // 2, 1 // 4, 3 // 4], [0, 0, 1, 1]
        w, wl = [1 // 2, 1 // 2, 0 // 1, 0 // 1], PO.WeightLevels(c, k)
        wf, fl = float.(w), PO.WeightLevels(float.(c), k)
        box(ub) = WeightBounds(; lb = zero(ub), ub = ub)
        # No bound cuts the book, so the finaliser reads it at a small risk.
        rc, v, vl = PO.finalise_levelled_weights(IterativeWeightFinaliser(),
                                                 box(ones(Rational{Int}, 4)), w, wl,
                                                 nothing, nothing, nothing, nothing, false)
        @test isa(rc, OptimisationSuccess)
        @test v == w && vl === wl
        # An upper bound of zero removes an asset at a small risk, and its level goes.
        ub = [1 // 1, 1 // 1, 1 // 1, 0 // 1]
        @test PO.small_risk_moves_weights(IterativeWeightFinaliser(), box(ub), w, wl)
        # The start of a threshold finaliser, and the levels of a power.
        th4 = ThresholdWeightFinaliser(; lt = Threshold(; val = fill(0.1, 4)))
        ub = [1 // 5, 1 // 5, 1 // 1, 1 // 1]
        @test PO.level_weights(th4, box(ub), w, wl) ≈
              PO.level_weights(th4, box(float.(ub)), wf, fl) rtol = 1e-14
        p = PO.powered_weight_levels(wl, 1.5)
        @test p.c ≈ PO.powered_weight_levels(fl, 1.5).c rtol = 1e-14
        @test p.k == PO.powered_weight_levels(fl, 1.5).k
    end

    @testset "A JuMP finaliser that divides by the weights gives its own limit" begin
        wb = bounds(; ub = (3 => 0.2,))
        jw(obj; kwargs...) = JuMPWeightFinaliser(; slv = slv, obj = obj, kwargs...)
        rel(n) = jw(ErrorWeightFinaliser(; norm = n))
        # A failed solve warns, and the fallback also gives `row1`. So a solve must not warn.
        quiet(f) = @test_logs min_level = Base.CoreLogging.Warn f()
        # The norm `p` of `x ./ c` is least on the active level. Bounds alone have an exact
        # minimiser, so no solver runs.
        for (n, p, w) in ((L2Norm(), 2, shares(c0 .^ 2, 3 => 0.2)),
                          (SquaredL2Norm(), 2, shares(c0 .^ 2, 3 => 0.2)), (LInfNorm(), Inf, row1),
                          (LpNorm(; p = 3), 3, shares(c0 .^ 1.5, 3 => 0.2)))
            res = quiet(() -> iv(V0, wb; wf = rel(n)))
            @test solved(res)
            @test res.w ≈ w atol = 1e-12
        end
        # The L1 norm fills the largest inverse risk first. Equal inverse risks share in any
        # ratio, so the test reads the objective and not the weights.
        r = setdiff(1:N, 3)
        for V in (V0, set(V0, 4 => 1.4))
            c = ifelse.(iszero.(V), 0.0, inv.(sqrt.(V)))
            cap = WeightBounds(; lb = zeros(N), ub = set(fill(0.3, N), 3 => 0.2))
            res = quiet(() -> iv(V, cap; wf = rel(L1Norm())))
            @test solved(res)
            w = set(zeros(N), 3 => 0.2, 4 => 0.3, 6 => 0.3, 1 => 0.2)
            @test sum(res.w[r] ./ c[r]) ≈ sum(w[r] ./ c[r]) rtol = 1e-12
            @test iv(V, cap; wf = jw(LogBarrierProjection())).w ≈ res.w atol = 1e-12
        end
        # An order near one takes a very large power of the inverse risks, and it fills the
        # largest one first, as the L1 norm does.
        near = set(1e-4 * [2, 3, 1, 1.7, 4, 5, 6, 7], 3 => 0)
        res = quiet(() -> iv(near, bounds(; ub = (3 => 0.2, 4 => 0.3)); sq = true,
                             wf = rel(LpNorm(; p = 1.01))))
        @test solved(res)
        @test res.w ≈ set(zeros(N), 1 => 0.5, 3 => 0.2, 4 => 0.3) atol = 1e-12
        # An absolute deviation is continuous in the weights.
        wa = jw(ErrorWeightFinaliser(; norm = L2Norm(), dev = AbsoluteWeightDeviation()))
        @test iv(V0, wb; wf = wa).w ≈ set(fill(0.8 / 7, N), 3 => 0.2) atol = 1e-4
        # The entropic geometry fixed each zero, and the programme had no feasible vector.
        @test quiet(() -> iv(V0, wb; wf = jw(EntropicProjection()))).w ≈ row1 atol = 1e-12
        # The programme refuses a negative lower bound, and so does its exact form.
        nb = WeightBounds(; lb = fill(-0.1, N), ub = wb.ub)
        @test_throws DomainError iv(V0, nb; wf = jw(EntropicProjection()))
        # An absent lower bound is zero, unless the upper bound shorts the asset (#3101).
        ab = WeightBounds(; lb = nothing, ub = wb.ub)
        @test quiet(() -> iv(V0, ab; wf = jw(EntropicProjection()))).w ≈ row1 atol = 1e-12
        sb = WeightBounds(; lb = nothing, ub = set(wb.ub, 1 => -0.05))
        @test_throws DomainError iv(V0, sb; wf = jw(EntropicProjection()))
        for proj in (TsallisProjection(), LogBarrierProjection())
            @test PO.divides_by_target(proj)
        end
        # A divergence has no value under zero, so a stage writes its own floor when the model
        # holds no lower bound, and it writes none beside `w_lb`.
        wl = PO.WeightLevels(ifelse.(iszero.(V0), 1.0, c0), ifelse.(iszero.(V0), 1, 0))
        for proj in (EntropicProjection(), TsallisProjection(), LogBarrierProjection()),
            lb in (nothing, 0.0)

            model = JuMP.Model()
            PO.set_model_scales!(model, 2.0, 1.0)
            JuMP.@expression(model, k, 1)
            JuMP.@variable(model, w[1:N])
            PO.set_finaliser_bounds!(model, WeightBounds(; lb = lb, ub = wb.ub), 1.0)
            f = PO.set_level_term!(model, proj, 1, [3], wl)
            @test f === model[:level_term_1] && f == 1.0 * w[3]
            @test haskey(model, :w_lb) == !isnothing(lb)
            @test haskey(model, :level_floor_1) == isnothing(lb)
            if isnothing(lb)
                row = JuMP.constraint_object(model[:level_floor_1])
                @test row.func == [2.0 * w[3]] && isa(row.set, JuMP.MOI.Nonnegatives)
            end
        end
        # A slot can cut the asset of zero risk inside its bounds.
        sets = UniverseSets(; dict = Dict("nx" => ["a$i" for i in 1:N]))
        for u in (0.2, 0.6)
            lcse = LinearConstraintEstimator(; val = "a3 <= $u")
            for (alg, c) in ((EntropicProjection(), c0),
                             (ErrorWeightFinaliser(; norm = L2Norm()), c0 .^ 2))
                res = iv(V0, bounds(); sets = sets, wf = jw(alg; lcse = lcse))
                @test solved(res)
                @test res.w ≈ shares(c, 3 => u) atol = 1e-4
            end
        end
        # A slot that cuts nothing keeps the book.
        lcse = LinearConstraintEstimator(; val = "a3 <= 1")
        res = iv(V0, bounds(); sets = sets, wf = jw(EntropicProjection(); lcse = lcse))
        @test res.w ≈ set(zeros(N), 3 => 1) atol = 1e-4
    end

    @testset "HierarchicalEqualRiskContribution gives the limit" begin
        # The covariance of `V`, with one correlation inside a cluster and one between.
        function sigma(V, cls)
            k = [findfirst(c -> i in c, cls) for i in 1:N]
            R = [i == j ? 1.0 : (k[i] == k[j] ? 0.5 : 0.1) for i in 1:N, j in 1:N]
            return R .* sqrt.(V) .* sqrt.(V)'
        end
        ct0 = clusterise(ClustersEstimator(), X)
        tree(m, h, k) = PO.Clusters(;
                                    res = PO.Clustering.Hclust(m, float.(h), collect(1:N),
                                                               :single), S = ct0.S,
                                    D = ct0.D, k = k)
        two = tree([-1 -2; 1 -3; 2 -4; -5 -6; 4 -7; 5 -8; 3 6], [1, 2, 3, 4, 5, 6, 9], 2)
        three = tree([-1 -2; 1 -3; -4 -5; -6 -7; 4 -8; 2 3; 6 5], [1, 2, 3, 4, 5, 8, 9], 3)
        c2, c3 = [1:4, 5:8], [1:3, 4:5, 6:8]
        @test [findall(==(i), assignments(two)) for i in 1:2] == collect.(c2)
        @test [findall(==(i), assignments(three)) for i in 1:3] == collect.(c3)
        # The zero risks of the inner and of the outer measure are one small number `e`, at
        # each ratio that reads it, so the levels need no covariance of the small risk.
        function herc(V, clr, cls, wb; r = Variance(), wf = IterativeWeightFinaliser(),
                      sets = nothing, kwargs...)
            pe = prior_of(sigma(V, cls))
            return optimise(HierarchicalEqualRiskContribution(; ri = r, cle = clr,
                                                              opt = HierarchicalOptimiser(;
                                                                                          pe = pe,
                                                                                          wb = wb,
                                                                                          wf = wf,
                                                                                          sets = sets),
                                                              kwargs...))
        end
        A = [0.191760, 0.127840, 0.2, 0.225600, 0.040292, 0.115120, 0.032234, 0.067154]
        ub3 = bounds(; ub = (3 => 0.2,))
        cases = ((V0, two, c2, ub3, A),
                 (V0, three, c3, ub3, [0, 0, 0.2, 0, 0, 0.429338, 0.120215, 0.250447]),
                 (set(V0, 7 => 0), three, c3, bounds(; ub = (3 => 0.2, 7 => 0.3)),
                  [0, 0, 0.2, 0, 0, 0.315789, 0.3, 0.184211]),
                 (set(V0, 7 => 0), three, c3, bounds(; ub = (7 => 0.3,)),
                  [0, 0, 0.235972, 0, 0, 0.293070, 0.3, 0.170958]),
                 (set(V0, 1 => 0, 2 => 0), three, c3,
                  bounds(; ub = (1 => 0.1, 2 => 0.1, 3 => 0.1)),
                  [0.1, 0.1, 0.1, 0, 0, 0.375671, 0.105188, 0.219141]),
                 (set(V0, 2 => 0), three, c3, bounds(; ub = (2 => 0.2, 3 => 0.2)),
                  [0, 0.2, 0.2, 0, 0, 0.322004, 0.090161, 0.187835]))
        for (V, clr, cls, wb, w) in cases
            res = herc(V, clr, cls, wb)
            @test solved(res)
            @test res.w ≈ w atol = 1e-6
        end
        # A small risk of an asset with no correlation, where the limit needs no rate.
        S = sigma(V0, c2)
        S[3, 3] = 1e-10
        res = optimise(HierarchicalEqualRiskContribution(; cle = two,
                                                         opt = HierarchicalOptimiser(;
                                                                                     pe = prior_of(S),
                                                                                     wb = ub3)))
        # The part of the second cluster is one minus a number near one, which rounds it.
        @test res.w ≈ herc(V0, two, c2, ub3).w atol = 1e-6
        res = herc(V0, two, c2, ub3; r = StandardDeviation())
        @test res.w ≈
              [0.200431, 0.163651, 0.2, 0.217398, 0.044818, 0.075756, 0.040086, 0.057859] atol = 1e-6
        # One measure given two times is that measure under a sum, a maximum and a minimum.
        # The scales move nothing, because each cluster risk holds them.
        two_scales = [Variance(), Variance(; settings = RiskMeasureSettings(; scale = 3.0))]
        for sca in (nothing, SumScalariser(), MaximumScalariser(), MinimumScalariser())
            @test herc(V0, two, c2, ub3; r = two_scales, scai = sca, scao = sca).w ≈ A atol = 1e-6
        end
        # A minimum selects a measure with the scale zero, so each cluster risk is zero and each
        # cluster gets one half. The second cluster is at its caps, and the first shares.
        zero_scale = [Variance(; settings = RiskMeasureSettings(; scale = 0.0)), Variance()]
        sca = MinimumScalariser()
        res = herc(V0, two, c2, bounds(; ub = (3 => 0.2, (i => 0.1 for i in 5:8)...));
                   r = zero_scale, scai = sca, scao = sca)
        c = set(c0 .^ 2, (i => 0 for i in 5:8)...)
        @test solved(res)
        @test res.w ≈ set(0.4 * c / sum(c), 3 => 0.2, (i => 0.1 for i in 5:8)...) atol = 1e-8
        # One measure in a vector is that measure under a log-sum-exp.
        for sca in (nothing, SumScalariser(), MaximumScalariser(), MinimumScalariser())
            @test herc(V0, two, c2, ub3; r = [Variance(), Variance()], scai = sca).w ≈ A atol = 1e-6
        end
        lse = LogSumExpScalariser(; gamma = 50.0)
        @test herc(V0, two, c2, ub3; r = [Variance()], scai = lse, scao = nothing).w ≈ A atol = 1e-6
        # Three levels, and a slot in place of the bounds. The entropic programme gives the book
        # of the exact projection, and the L2 programme the one of its closed form. Asset 7 has
        # level zero, the assets 3, 6 and 8 have level one, and the rest has level two.
        sets = UniverseSets(; dict = Dict("nx" => ["a$i" for i in 1:N]))
        V7 = set(V0, 7 => 0)
        for caps in ((7 => 0.3,), (3 => 0.1, 6 => 0.1, 7 => 0.3, 8 => 0.1)),
            alg in (EntropicProjection(), ErrorWeightFinaliser(; norm = L2Norm()))

            lcse = LinearConstraintEstimator(; val = ["a$i <= $u" for (i, u) in caps])
            jf(; kwargs...) = JuMPWeightFinaliser(; slv = slv, obj = alg, kwargs...)
            exact = herc(V7, three, c3, bounds(; ub = caps); wf = jf())
            res = herc(V7, three, c3, bounds(); wf = jf(; lcse = lcse), sets = sets)
            @test solved(exact) && solved(res)
            @test res.w ≈ exact.w atol = 1e-4
            if isa(alg, EntropicProjection)
                @test exact.w ≈ herc(V7, three, c3, bounds(; ub = caps)).w atol = 1e-8
            end
        end
        # A log-sum-exp of two measures gives no share of zero, and it shares the cluster of the
        # asset of zero risk equally here. That cluster holds the budget.
        res = herc(V0, two, c2, ub3; r = [Variance(), Variance()], scai = lse,
                   scao = nothing)
        @test solved(res)
        @test res.w ≈ set(zeros(N), 1 => 0.8 / 3, 2 => 0.8 / 3, 3 => 0.2, 4 => 0.8 / 3) atol = 1e-8
    end

    @testset "The helpers" begin
        WL = PO.WeightLevels
        # Three levels: the first two are at their caps, and the third shares the rest.
        wl = WL([1.0, 1, 1, 3], [0, 1, 2, 2])
        w = [1.0, 0, 0, 0]
        wb = WeightBounds(; lb = zeros(4), ub = [0.2, 0.3, 1, 1])
        @test PO.active_level_weights(wb, w, wl) ≈ [0.2, 0.3, 0.125, 0.375]
        @test PO.active_level_weights(WeightBounds(; lb = nothing, ub = wb.ub), w, wl) ≈
              [0.2, 0.3, 0.125, 0.375]
        # Level zero holds the budget, or no level does: the limit book itself.
        @test PO.active_level_weights(WeightBounds(; lb = zeros(4), ub = nothing), w,
                                      wl) === w
        tight = WeightBounds(; lb = zeros(4), ub = fill(0.2, 4))
        @test PO.active_level_weights(tight, w, wl) === w
        # A coefficient that is not positive gets no weight above the least one.
        @test PO.active_level_weights(wb, w, WL([1.0, 1, -1, 3], [0, 1, 2, 2])) ≈
              [0.2, 0.3, 0, 0.5]

        d = sqrt(eps())
        v = PO.tail_level_weights(w, wl, d)
        @test v ≈ [1, d, d^2 / 3, d^2] rtol = 1e-6
        @test sum(v) ≈ 1 atol = 1e-15
        @test PO.tail_level_weights(w, WL(w, zeros(Int, 4)), d) === w
        @test PO.tail_level_weights(w, WL([1.0, -1, -1, -1], [0, 1, 1, 1]), d) == w
        @test eltype(PO.tail_level_weights(Float32.(w), WL(ones(Float32, 4), [0, 1, 1, 1]),
                                           d)) === Float32
        # The ratio of the threshold finaliser keeps the last level above an underflow.
        flat(T, K) = (T[1; zeros(T, K)], WL(ones(T, K + 1), collect(0:K)))
        tf = ThresholdWeightFinaliser(; lt = Threshold(; val = 0.1))
        least(wf, T, K) = minimum(PO.level_weights(wf, wb, flat(T, K)...))
        @test least(tf, Float64, 1) ≈ eps() rtol = 1e-6
        @test least(tf, Float64, 2) ≈ eps()^2 rtol = 1e-6
        @test least(tf, Float32, 8) >= floatmin(Float32)
        # A slot leaves the limit book to the programme, which reads the levels.
        lcse = LinearConstraintEstimator(; val = "a1 <= 0.2")
        x, xl = flat(Float64, 3)
        for alg in (ErrorWeightFinaliser(), EntropicProjection())
            jf = JuMPWeightFinaliser(; slv = slv, lcse = lcse, obj = alg)
            @test PO.level_weights(jf, wb, x, xl) === x
        end

        # The levels of the minimiser of each objective.
        ml = WL([0.5, 2, 3, 2, 1], [0, 1, 1, 1, 2])
        rel(n) = ErrorWeightFinaliser(; norm = n)
        @test PO.minimiser_levels(rel(LInfNorm()), ml) === ml
        @test PO.minimiser_levels(rel(L2Norm()), ml).c == [0.25, 4, 9, 4, 1]
        # A power reads the ratios to the largest coefficient of each level.
        ranked = PO.minimiser_levels(rel(LpNorm(; p = 3)), ml)
        @test ranked.c ≈ [0.5, (2 / 3)^1.5, 1, (2 / 3)^1.5, 1] && ranked.k == ml.k
        for alg in (rel(L1Norm()), TsallisProjection())
            ranked = PO.minimiser_levels(alg, ml)
            @test ranked.c == [0.5, 1, 1, 1, 1] && ranked.k == [0, 2, 1, 2, 3]
        end
        # A ratio that underflows starts a new level. A coefficient that is not positive stays.
        ranked = PO.powered_weight_levels(WL([1.0, 5e3, 6e3, 1e-3, -1], [0, 1, 1, 1, 1]),
                                          101)
        @test ranked.c ≈ [1, (5 / 6)^101, 1, 1, -1] && ranked.k == [0, 1, 1, 2, 1]
        @test PO.powered_weight_levels(WL(Float32[1, 5, 6], [0, 1, 1]), 2.0).c isa
              Vector{Float32}
        @test isnothing(PO.minimiser_levels(ErrorWeightFinaliser(; norm = L2Norm(),
                                                                 dev = AbsoluteWeightDeviation()),
                                            ml))
        @test isnothing(PO.minimiser_levels(EuclideanProjection(), ml))

        @test PO.branch_level(0.0, 0.0) == (0.5, 0)
        @test PO.branch_level(0.0, 2.0) == (1, 0)
        @test PO.branch_level(2.0, 0.0) == (0.5, 1)
        @test PO.branch_level(1.0, 3.0) == (0.75, 0)

        wl = PO.inverse_risk_levels([0.0, 2, 0, 4])
        @test wl.c == [0.5, 0.25, 0.5, 0.125]
        @test wl.k == [0, 1, 0, 1]
        wl = PO.inverse_risk_levels([1.0, 3])
        @test wl.c == [0.75, 0.25]
        @test wl.k == [0, 0]
    end

    @testset "Bounds that cannot hold the budget fail as before" begin
        res = iv(V0, WeightBounds(; lb = zeros(N), ub = fill(0.1, N)))
        @test isa(res.retcode, OptimisationFailure)
    end

    @testset "No other book computes levels" begin
        never(args...) = error("no levels")
        wb = bounds(; ub = (3 => 0.2,))
        wf = IterativeWeightFinaliser()
        p = fill(1 / N, N)
        z = set(zeros(N), 3 => 1)
        # No weight is zero, so no level is computed.
        @test isnothing(PO.zero_weight_levels(p, never))
        @test_throws ErrorException PO.zero_weight_levels(z, never)
        # A book with a zero that is inside its bounds keeps its weights and its levels.
        wl = PO.WeightLevels(set(ones(N), 3 => 1), Int.((1:N) .!= 3))
        rc, w, l = PO.finalise_levelled_weights(wf, bounds(), z, wl)
        @test isa(rc, OptimisationSuccess) && w == z && l === wl
        rc, w, l = PO.finalise_levelled_weights(wf, wb, p, nothing)
        @test w == p && isnothing(l)
        # The alias `PO` is a local variable, and a call through it allocates.
        function bytes(wf, wb, w)
            return @allocated PortfolioOptimisers.finaliser_moves_weights(wf, wb, w)
        end
        bytes(wf, wb, p)
        @test iszero(bytes(wf, wb, p))
    end
end

@testset "Caps that hold the budget up to rounding (#3177)" begin
    using PortfolioOptimisers, Test, StableRNGs, LinearAlgebra
    PO = PortfolioOptimisers
    solved(res) = isa(res.retcode, OptimisationSuccess)
    iwf, ewf = IterativeWeightFinaliser(), EntropicWeightFinaliser()
    book = [0.05, 0.15, 0.2, 0.2, 0.2, 0.2, 0.0]
    caps = [fill(1 / 6, 6); 1.0]
    # The caps are the whole budget, and their sum rounds to less than one.
    @test sum(caps[1:6]) < 1

    @testset "A plain book keeps its zero" begin
        for wf in (iwf, ewf), lb in (0.0, zeros(7), nothing)
            w = PO.opt_weight_bounds(wf, WeightBounds(; lb = lb, ub = caps), book)
            @test w ≈ caps .* (1:7 .< 7) rtol = 1e-14
            @test iszero(w[7])
        end
        # A lower bound of the zero is a part of the budget.
        lb = [zeros(6); 0.1]
        ub = [fill(0.15, 6); 1.0]
        w = PO.opt_weight_bounds(iwf, WeightBounds(; lb = lb, ub = ub), book)
        @test w ≈ [fill(0.15, 6); 0.1] rtol = 1e-14
        # Caps in `Float32` carry their own rounding, on each side of the budget.
        sides = Set{Int}()
        for n in 2:40
            u = [fill(1.0f0 / n, n); 1.0f0]
            push!(sides, sign(sum(Float64, u[1:n]) - 1))
            w0 = [range(1, 2; length = n); 0.0]
            w0 ./= sum(w0)
            for x in (w0, Float32.(w0))
                w = PO.opt_weight_bounds(iwf, WeightBounds(; lb = 0, ub = u), x)
                @test iszero(w[end])
                @test w[1:n] ≈ u[1:n] rtol = 1e-5
            end
        end
        @test -1 in sides && 1 in sides
        # The return code reads the same rounding. Twenty-five caps of `1.0f0 / 25` sum to less
        # than one by more than the tolerance of a `Float64` book.
        for n in (25, 31), T in (Float64, Float32), L in (0.0, 0.0f0), wf in (iwf, ewf)
            u = [fill(1.0f0 / n, n); 1.0f0]
            w0 = [range(1, 2; length = n); 0.0]
            wb = WeightBounds(; lb = L, ub = u)
            rc, w = PO.finalise_weight_bounds(wf, wb, T.(w0 ./ sum(w0)))
            @test isa(rc, OptimisationSuccess)
            @test isconcretetype(eltype(w))
            @test w ≈ u .* (1:(n + 1) .<= n) rtol = 1e-6
            @test iszero(w[end])
        end
        short = [fill(1.0f0 / 25, 25); 0.0f0]
        @test 1 - sum(Float64, short) > PO.weights_bound_tolerance(Float64)
        # A larger miss of the budget is a failure in each type.
        wb = WeightBounds(; lb = 0.0f0, ub = 1.0f0)
        @test PO.weights_meet_bounds(wb, Float64.(short), 1.0)
        @test !PO.weights_meet_bounds(wb, (1 - 1e-5) .* Float64.(short), 1.0)
        @test !PO.weights_meet_bounds(WeightBounds(; lb = 0.0, ub = 1.0), Float64.(short),
                                      1.0)
        # A budget that is not one, and a book of rational numbers.
        w = PO.opt_weight_bounds(iwf, WeightBounds(; lb = 0.0, ub = 3 .* caps), 3 .* book)
        @test w ≈ 3 .* caps .* (1:7 .< 7) rtol = 1e-14
        q = PO.opt_weight_bounds(iwf,
                                 WeightBounds(; lb = 0 // 1,
                                              ub = [fill(1 // 6, 6); 1 // 1]),
                                 [1 // 20, 3 // 20, 1 // 5, 1 // 5, 1 // 5, 1 // 5, 0 // 1])
        @test q == [fill(1 // 6, 6); 0 // 1]
        # Caps with room, or with too little, keep the projection as before.
        for c in (0.1, 0.16)
            wb = WeightBounds(; lb = 0.0, ub = [fill(c, 6); 1.0])
            @test PO.opt_weight_bounds(iwf, wb, book) ≈
                  PO.euclidean_weight_projection(book, wb) rtol = 1e-12
        end
        wb = WeightBounds(; lb = 0.0, ub = [fill(0.3, 6); 1.0])
        @test PO.opt_weight_bounds(iwf, wb, book) == book
    end

    @testset "A book with levels keeps them" begin
        wl = PO.WeightLevels([book[1:6]; 1.0], [zeros(Int, 6); 1])
        for ub in (caps, [fill(1.0f0 / 6, 6); 1.0f0]), wf in (iwf, ewf)
            wb = WeightBounds(; lb = 0.0, ub = ub)
            p, m, lo, hi = PO.active_level_book(wb, book, wl)
            @test iszero(m)
            @test lo == zeros(7) && hi == ub
            rc, w, l = PO.finalise_levelled_weights(wf, wb, book, wl)
            @test isa(rc, OptimisationSuccess)
            @test w ≈ ub .* (1:7 .< 7) rtol = 1e-6
            @test iszero(w[7])
            @test l.k == [0, 0, 0, 0, 0, 0, 1]
            @test l.c[7] > 0
        end
        # Lower bounds that hold the budget up to rounding leave nothing for level 1.
        floors = WeightBounds(; lb = [fill(1 / 6, 6); 0.0], ub = 1.0)
        w = fill(1 / 6, 7) .* (1:7 .< 7)
        w ./= sum(w)
        @test sum(floors.lb) < 1
        @test PO.small_risk_moves_weights(iwf, floors, w, wl)
        @test isnothing(PO.bounded_weight_levels(floors, w, w, wl))
    end

    @testset "A mix reads the ratios of the zeros" begin
        # The first three assets have no risk, and the caps of the inner book are the whole
        # budget. The last two have the inverse volatilities 1 and 3.
        X = randn(StableRNG(3177), 30, 5)
        rd = ReturnsResult(; nx = string.('a':'e'), X = X)
        pe(V) = LowOrderPrior(; X = X, mu = zeros(5), sigma = diagm(V))
        V(e) = [e, e, e, 1, 1 / 9]
        ub = [0.7, 0.2, 0.1, 1, 1]
        @test sum(ub[1:3]) < 1
        inner(e, wf) = InverseVolatility(; pe = pe(V(e)), wf = wf,
                                         wb = WeightBounds(; lb = 0.0, ub = ub))
        for wf in (iwf, ewf), e in (0.0, 1e-16)
            res = optimise(Stacking(; pe = pe(V(0.0)), opti = [inner(e, wf)],
                                    opto = EqualWeighted(),
                                    wb = WeightBounds(; lb = 0.0,
                                                      ub = [0.3, 0.2, 0.1, 1, 1])), rd)
            @test solved(res)
            @test res.w ≈ [0.3, 0.2, 0.1, 0.1, 0.3] atol = 1e-6
        end
    end
end
