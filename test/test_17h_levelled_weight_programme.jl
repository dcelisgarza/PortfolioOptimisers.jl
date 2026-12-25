using JuMP: JuMP

# An objective of a user that divides by the weights, and states no stages.
struct OwnRelative2946 <: PortfolioOptimisers.JuMPWeightFinaliserFormulation end
PortfolioOptimisers.divides_by_target(::OwnRelative2946) = true
function PortfolioOptimisers.set_clustering_weight_finaliser_alg!(model, ::OwnRelative2946,
                                                                  wi)
    alg = ErrorWeightFinaliser(; alg = L2Norm())
    return PortfolioOptimisers.set_clustering_weight_finaliser_alg!(model, alg, wi)
end
@testset "The programme of a weight finaliser at a risk of exactly zero (#2946)" begin
    using PortfolioOptimisers, Test, LinearAlgebra, StableRNGs, Clarabel, HiGHS
    #=
    A book with Weight Levels has a target `c * e^k` for each asset, with one small number `e`
    for each risk of zero. The answer of the programme is its limit at `e = 0`. Each expected
    book is a closed form, the exact answer of bounds alone, or the answer of the programme
    itself at `e <= 1e-6` in 256-bit arithmetic.
    =#
    PO = PortfolioOptimisers
    WL = PO.WeightLevels
    clarabel = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                      settings = Dict("verbose" => false),
                      check_sol = (; allow_local = true, allow_almost = true))
    highs = Solver(; name = :highs, solver = HiGHS.Optimizer,
                   settings = Dict("log_to_console" => false))
    rel(n) = ErrorWeightFinaliser(; alg = n)
    algs = (rel(L1Norm()), rel(L2Norm()), rel(SquaredL2Norm()), rel(LpNorm(; p = 3)),
            rel(LInfNorm()), EntropicProjection(), TsallisProjection(),
            LogBarrierProjection())
    linear = (rel(L1Norm()), rel(LInfNorm()))
    solved(rc) = isa(rc, OptimisationSuccess)
    rows(A, b) = LinearConstraint(; ineq = PartialLinearConstraint(; A = A, B = b))
    caps(u) = rows(Matrix(1.0I, length(u), length(u)), u)
    free(N; lb = zeros(N), ub = ones(N)) = WeightBounds(; lb = lb, ub = ub)
    # The limit book of the levels, and its finalised form.
    limit(c, k) = ifelse.(iszero.(k), c, 0.0) ./ sum(c[iszero.(k)])
    function fin(alg, c, k, wb; slv = clarabel, kwargs...)
        wf = JuMPWeightFinaliser(; slv = slv, alg = alg, kwargs...)
        rc, w, _ = PO.finalise_levelled_weights(wf, wb, limit(c, k), WL(c, k), nothing,
                                                nothing, nothing, nothing, false)
        return rc, w
    end
    # Counts the calls of a solver, and refuses each call after `stop`.
    function counted(solver, stop = typemax(Int))
        n = Ref(0)
        make() = (n[] += 1) > stop ? error("the test stops the solver") : solver.solver()
        return Solver(; name = :counted, solver = make, settings = solver.settings,
                      check_sol = solver.check_sol), n
    end

    @testset "A slot of caps gives the answer of the same bounds" begin
        c = [0.6, 0.4, 0.5, 1.2, 0.9, 2.0, 0.3, 0.8]
        for (K, k) in ((1, [0, 0, 1, 1, 1, 1, 1, 1]), (2, [0, 0, 1, 1, 2, 2, 1, 2]),
                       (3, [0, 0, 1, 2, 3, 3, 1, 2])), m in 0:K
            # The levels under `m` cannot hold the budget, and level `m` can.
            u = [k[i] < m ? 0.04 + 0.01 * i : 1.0 for i in 1:8]
            for alg in algs, slv in (clarabel, highs)
                if slv === highs && !(alg in linear)
                    continue
                end
                rc, w = fin(alg, c, k, free(8); slv = slv, lcse = caps(u))
                x = fin(alg, c, k, free(8; ub = u))[2]
                @test solved(rc)
                @test w ≈ x atol = 1e-4
                @test all(iszero, w[k .> m]) || isa(alg, EntropicProjection)
            end
        end
    end

    @testset "A slot that does not bind takes one solve and loses no accuracy" begin
        c, k = [0.6, 0.4, 0.5, 1.2, 0.9], [0, 0, 1, 1, 2]
        slot = caps(fill(0.9, 5))
        for alg in algs
            one_solve, n = counted(clarabel)
            plain = JuMPWeightFinaliser(; slv = one_solve, alg = alg, lcse = slot)
            # The same slot on a book with no levels has one solve.
            PO.finalise_weight_bounds(plain, free(5), fill(0.2, 5))
            calls, n[] = n[], 0
            rc, w = fin(alg, c, k, free(5); slv = one_solve, lcse = slot)
            @test solved(rc)
            @test n[] == calls
            @test w ≈ [0.6, 0.4, 0, 0, 0] atol = 1e-4
            @test all(iszero, w[3:5])
        end
        for alg in linear
            rc, w = fin(alg, c, k, free(5); slv = highs, lcse = slot)
            @test solved(rc)
            @test w ≈ [0.6, 0.4, 0, 0, 0] atol = 1e-12
        end
    end

    @testset "A slot that is not a cap" begin
        # Two levels in one row: level one can trade against the mix of its neighbours.
        c, k = [1.0, 2, 10], [0, 1, 2]
        tie = rows([1.0 0 -1], [0.0])
        x = 0.5 / (1 + inv(sqrt(10)))
        rc, w = fin(EntropicProjection(), c, k, free(3); lcse = tie)
        @test solved(rc)
        @test w ≈ [x, 1 - 2x, x] atol = 1e-4
        # The unit of each level moves nothing.
        rc, w = fin(EntropicProjection(), [1.0, 2e3, 1e7], k, free(3); lcse = tie)
        @test w ≈ [x, 1 - 2x, x] atol = 1e-4
        # Each other objective takes the lowest level first.
        for alg in algs
            isa(alg, EntropicProjection) && continue
            rc, w = fin(alg, c, k, free(3); lcse = tie)
            @test solved(rc)
            @test w ≈ [0, 1, 0] atol = 1e-6
        end
        # Two rows, against the programme at a small `e` in 256-bit arithmetic.
        c, k = [0.6, 0.4, 0.5, 1.2, 0.9, 2.0], [0, 0, 1, 1, 2, 2]
        two = rows([1.0 1 0 0 0 0; 0 0.5 1 1 0 0; 1 0 0 0 0 -1], [0.5, 0.45, 0.15])
        lex = [0.3, 0.2, 0, 0.35, 0, 0.15]
        for (alg, x) in ((EntropicProjection(), [0.3, 0.2, 0.1029412, 0.2470588, 0, 0.15]),
                         (LogBarrierProjection(), lex), (TsallisProjection(), lex),
                         (rel(L1Norm()), lex),
                         (rel(L2Norm()), [0.2876147, 0.2123853, 0.0508593, 0.292948, 0.018578, 0.1376147]))
            rc, w = fin(alg, c, k, free(6); lcse = two)
            @test solved(rc)
            @test w ≈ x atol = 1e-4
        end
    end

    @testset "Bounds that are not zero and one" begin
        c, k = [1.0, 2, 1, 3], [0, 1, 1, 2]
        slot = caps([0.2, 1, 1, 1])
        norms = ((L1Norm(), [1.0, 0]), (L2Norm(), [0.8, 0.2]),
                 (SquaredL2Norm(), [0.8, 0.2]), (LpNorm(; p = 3), [2^1.5, 1] / (1 + 2^1.5)),
                 (LInfNorm(), [2 / 3, 1 / 3]))
        for (n, r) in norms
            # An asset whose level gets no weight stays at zero, and not at its lower bound.
            rc, w = fin(rel(n), c, k, free(4; lb = fill(-0.1, 4)); lcse = slot)
            @test solved(rc)
            @test w ≈ [0.2; 0.8 * r; 0] atol = 1e-5
            @test iszero(w[4])
            # An upper bound under zero is the least weight of its asset.
            wb = free(4; lb = fill(-0.1, 4), ub = [1, 1, 1, -0.05])
            rc, w = fin(rel(n), c, k, wb; lcse = slot)
            @test solved(rc)
            @test w ≈ [0.2; 0.85 * r; -0.05] atol = 1e-5
            # A row that forces a short weight: the norm weighs its size.
            rc, w = fin(rel(n), c, k, free(4; lb = fill(-0.5, 4));
                        lcse = rows([1.0 0 0 0; 0 0 1 0], [0.2, -0.1]))
            @test solved(rc)
            @test w ≈ [0.2, 0.9, -0.1, 0] atol = 1e-5
        end
        # A floor of an asset of level two, and no lower bound under a divergence.
        for alg in algs
            rc, w = fin(alg, c, k, free(4; lb = [0, 0, 0, 0.1]); lcse = slot)
            x = fin(alg, c, k, free(4; lb = [0, 0, 0, 0.1], ub = [0.2, 1, 1, 1]))[2]
            @test solved(rc)
            @test w ≈ x atol = 1e-4
        end
        for alg in (EntropicProjection(), TsallisProjection(), LogBarrierProjection())
            rc, w = fin(alg, c, k, WeightBounds(; lb = nothing, ub = nothing); lcse = slot)
            @test solved(rc)
            @test w ≈ fin(alg, c, k, free(4; ub = [0.2, 1, 1, 1]))[2] atol = 1e-4
        end
    end

    @testset "A true zero is the last asset that takes weight" begin
        c, k = [1.0, 1, 0], [0, 1, 0]
        for alg in algs[1:5]
            rc, w = fin(alg, c, k, free(3); lcse = caps([0.3, 0.8, 1.0]))
            @test solved(rc)
            @test w ≈ [0.3, 0.7, 0] atol = 1e-6
            rc, w = fin(alg, c, k, free(3); lcse = caps([0.3, 0.4, 1.0]))
            @test solved(rc)
            @test w ≈ [0.3, 0.4, 0.3] atol = 1e-5
        end
        # A divergence has no value there, so the programme has no answer.
        for alg in algs[6:8]
            rc, w = fin(alg, c, k, free(3); lcse = caps([0.3, 0.8, 1.0]))
            @test solved(rc)
            @test w ≈ [0.3, 0.7, 0] atol = 1e-5
            rc, w = @test_logs (:warn,) match_mode = :any fin(alg, c, k, free(3);
                                                              lcse = caps([0.3, 0.4, 1.0]))
            @test isa(rc, OptimisationFailure)
        end
    end

    @testset "A mixed-integer slot" begin
        c, k = [1.0, 3, 2, 1, 5], [0, 1, 1, 1, 2]
        wb = free(5; ub = [0.3, 0.5, 0.5, 0.5, 1])
        for (alg, w3) in ((rel(L1Norm()), [0.3, 0.5, 0.2, 0, 0]),
                          (rel(LInfNorm()), [0.3, 0.42, 0.28, 0, 0]))
            rc, w = fin(alg, c, k, wb; slv = highs, card = 3)
            @test solved(rc)
            @test w ≈ w3 atol = 1e-6
            # Two assets of level one hold the budget, so asset 5 of level two gets nothing.
            rc, w = fin(alg, c, k, wb; slv = highs, card = 2)
            @test solved(rc)
            @test w ≈ [0, 0.5, 0.5, 0, 0] atol = 1e-6
            # One asset needs level two.
            rc, w = fin(alg, c, k, wb; slv = highs, card = 1)
            @test solved(rc)
            @test w ≈ [0, 0, 0, 0, 1] atol = 1e-6
        end
    end

    @testset "A penalty of the block" begin
        l2 = L2Regularisation(; val = 0.5, alg = QuadraticRiskExpression())
        c, k = [0.7, 0.3, 1, 2], [0, 0, 1, 1]
        slot = rows([1.0 1 0 0], [0.4])
        # The squared norm holds level one, and it weighs the penalty at level zero.
        x = (1 / 0.7 + (0.4 / 0.3 - 1) / 0.3 + 0.2) / (1 / 0.49 + 1 / 0.09 + 1)
        rc, w = fin(rel(SquaredL2Norm()), c, k, free(4); lcse = slot, l2 = l2)
        @test solved(rc)
        @test w ≈ [x, 0.4 - x, 0.12, 0.48] atol = 1e-4
        # The entropic divergence weighs the penalty on each level.
        rc, w = fin(EntropicProjection(), c, k, free(4); lcse = slot, l2 = l2)
        @test solved(rc)
        @test sum(w[1:2]) ≈ 0.4 atol = 1e-6
        for (i, j) in ((1, 2), (3, 4))
            @test log(w[i] / w[j]) - log(c[i] / c[j]) + (w[i] - w[j]) ≈ 0 atol = 1e-3
        end
        # A penalty with a slot that does not bind meets level zero alone.
        rc, w = fin(rel(SquaredL2Norm()), c, k, free(4); lcse = rows([1.0 1 0 0], [1.0]),
                    l2 = l2)
        x = (1 / 0.7 + (1 / 0.3 - 1) / 0.3 + 0.5) / (1 / 0.49 + 1 / 0.09 + 1)
        @test w ≈ [x, 1 - x, 0, 0] atol = 1e-5
    end

    @testset "A penalty under a norm that is not squared" begin
        l2 = L2Regularisation(; val = 0.5, alg = QuadraticRiskExpression())
        # The small risk makes the deviation of level zero smaller than the penalty, so the
        # penalty splits level zero equally. Without it the L2 norm gives 0.1931 and 0.2069.
        c, k = [0.7, 0.3, 1, 2], [0, 0, 1, 1]
        slot = rows([1.0 1 0 0], [0.4])
        w = fin(rel(L2Norm()), c, k, free(4); lcse = slot)[2]
        @test w ≈ [0.1931034, 0.2068966, 0.12, 0.48] atol = 1e-4
        for (n, r) in ((L2Norm(), [1, 4] / 5), (LpNorm(; p = 3), [1, 2^1.5] / (1 + 2^1.5)),
                       (LInfNorm(), [1, 2] / 3))
            rc, w = fin(rel(n), c, k, free(4); lcse = slot, l2 = l2)
            @test solved(rc)
            @test w ≈ [0.2; 0.2; 0.6 * r] atol = 1e-3
        end
        # The L1 norm weighs the penalty at level zero, and it fills the largest target first.
        rc, w = fin(rel(L1Norm()), c, k, free(4); lcse = slot, l2 = l2)
        @test solved(rc)
        @test w[3:4] ≈ [0, 0.6] atol = 1e-5
        # A floor of an asset of level one has the same effect, and level zero holds the rest.
        rc, w = fin(rel(L2Norm()), c, k, free(4; lb = [0, 0, 0.2, 0]);
                    lcse = rows([1.0 1 0 0], [1.0]), l2 = l2)
        @test solved(rc)
        @test w ≈ [0.4, 0.4, 0.2, 0] atol = 1e-3
        # A true zero comes before each level, and the penalty comes next.
        rc, w = fin(rel(L2Norm()), [1.0, 1, 3, 0], [0, 1, 1, 0], free(4);
                    lcse = rows([1.0 0 0 0; 0 1 1 0], [0.1, 0.4]), l2 = l2)
        @test solved(rc)
        @test w ≈ [0.1, 0.2, 0.2, 0.5] atol = 1e-3
        # Under the L2 norm a level one under a level two has the power of the penalty. The
        # weights minimise `w2^2 / 0.5^2 + w3^2 / 1.5^2` over `2 A = 0.5`, plus the penalty.
        c, k = [1.0, 0.5, 1.5, 2], [0, 1, 1, 2]
        tie = rows([1.0 0 0 0; 0 1 1 0], [0.1, 0.4])
        a2, a3 = 2 / 0.5^2 + 0.5, 2 / 1.5^2 + 0.5
        x = 0.4 * a3 / (a2 + a3)
        rc, w = fin(rel(L2Norm()), c, k, free(4); lcse = tie, l2 = l2)
        @test solved(rc)
        @test w ≈ [0.1, x, 0.4 - x, 0.5] atol = 1e-3
        # The unit of the small risk moves nothing.
        w = fin(rel(L2Norm()), c .* [1, 10, 10, 100], k, free(4); lcse = tie, l2 = l2)[2]
        @test w ≈ [0.1, x, 0.4 - x, 0.5] atol = 1e-3
        # Under a cubic norm, a level two under a level three.
        rc, w = fin(rel(LpNorm(; p = 3)), c, [0, 2, 2, 3], free(4); lcse = tie, l2 = l2)
        slope(x, c) = 16 * x^2 / c^3 + x
        @test solved(rc)
        @test sum(w[2:3]) ≈ 0.4 atol = 1e-5
        @test slope(w[2], 0.5) ≈ slope(w[3], 1.5) rtol = 2e-2

        @test PO.level_steps([1, 2, 3], 0.0) == [(3, false), (2, false), (1, false)]
        @test PO.level_steps([1, 2, 3], 2.5) ==
              [(3, false), (0, true), (2, false), (1, false)]
        @test PO.level_steps([1, 2], 1.0) == [(2, false), (1, true)]
        @test PO.level_steps([1, 2], Inf) == [(0, true), (2, false), (1, false)]
        @test PO.level_steps(Int[], 0.5) == [(0, true)]
        @test PO.penalty_level(LpNorm(; p = 1.5), 3.0) == 1
    end

    @testset "A stage that fails is a failure, and the fallback runs" begin
        c, k = [0.6, 0.4, 0.5, 1.2, 0.9], [0, 0, 1, 1, 2]
        u = [0.1, 0.2, 0.15, 0.15, 1]
        slot = caps(u)
        x = PO.finalise_levelled_weights(IterativeWeightFinaliser(), free(5; ub = u),
                                         limit(c, k), WL(c, k))[2]
        for alg in
            (rel(L1Norm()), rel(L2Norm()), EntropicProjection(), LogBarrierProjection())
            whole, n = counted(clarabel)
            @test solved(fin(alg, c, k, free(5); slv = whole, lcse = slot)[1])
            for stop in unique((0, 1, n[] ÷ 2, n[] - 1))
                part, _ = counted(clarabel, stop)
                rc, w = @test_logs (:warn,) match_mode = :any fin(alg, c, k, free(5);
                                                                  slv = part, lcse = slot)
                @test isa(rc, OptimisationFailure)
                @test haskey(rc.res, :counted)
                # The loop reads the bounds and no slot, so level zero holds its book.
                @test w ≈ limit(c, k) atol = 1e-12
            end
            # The bounds that the loop reads give the shares of the levels.
            part, _ = counted(clarabel, n[] - 1)
            rc, w = @test_logs (:warn,) match_mode = :any fin(alg, c, k, free(5; ub = u);
                                                              slv = part, lcse = slot)
            @test isa(rc, OptimisationFailure)
            @test w ≈ x atol = 1e-12
        end
        # The fallback chain of a head.
        X = randn(StableRNG(2946), 30, 5)
        pr = LowOrderPrior(; X = X, mu = zeros(5), sigma = diagm([0.0, 1, 2, 3, 4]))
        slot = caps([0.2, 1, 1, 1, 1])
        whole, n = counted(clarabel)
        head(slv) = InverseVolatility(; pe = pr, fb = EqualWeighted(),
                                      wf = JuMPWeightFinaliser(; slv = slv, lcse = slot))
        rd = ReturnsResult(; nx = string.(1:5), X = X)
        res = optimise(head(whole), rd)
        @test res.w ≈ [0.2, 0.8, 0, 0, 0] atol = 1e-6
        part, _ = counted(clarabel, n[] - 1)
        res = @test_logs (:warn,) match_mode = :any optimise(head(part), rd)
        @test res.w ≈ fill(0.2, 5) atol = 1e-12
    end

    @testset "The slot of a head, and a mix of its book" begin
        V = [0.0, 0, 1, 1.21, 1.69, 4, 9]
        X = randn(StableRNG(2946), 40, 7)
        nx = string.('a':'g')
        rd = ReturnsResult(; nx = nx, X = X)
        pr = LowOrderPrior(; X = X, mu = zeros(7), sigma = diagm(V))
        sets = UniverseSets(; dict = Dict("nx" => nx))
        head(wf, wb = free(7)) = InverseVolatility(; pe = pr, wf = wf, wb = wb, sets = sets)
        set(x, prs...) = (foreach(p -> x[first(p)] = last(p), prs); x)
        # The default objective, the relative L1 norm. The asset `c` has the least risk above
        # zero, so it takes the rest of the budget.
        for slv in (clarabel, highs)
            slot = LinearConstraintEstimator(; val = ["a <= 0.3", "b <= 0.3"])
            res = optimise(head(JuMPWeightFinaliser(; slv = slv, lcse = slot)), rd)
            @test solved(res.retcode)
            @test res.w ≈ [0.3, 0.3, 0.4, 0, 0, 0, 0] atol = 1e-6
        end
        # The assets of no risk hold the budget of the member, so the rest of its book is zero,
        # and the mix shares by the coefficients of the levels.
        inner = head(JuMPWeightFinaliser(; slv = clarabel, alg = EntropicProjection()),
                     free(7; ub = set(ones(7), 1 => 0.3)))
        @test all(iszero, optimise(inner, rd).w[3:7])
        out = free(7; ub = set(ones(7), 1 => 0.1, 2 => 0.1))
        res = optimise(Stacking(; pe = pr, opti = [inner], opto = EqualWeighted(),
                                wb = out), rd)
        x = inv.(sqrt.(V[3:7]))
        @test solved(res.retcode)
        @test res.w ≈ [0.1; 0.1; 0.8 * x / sum(x)] atol = 1e-6
        # The member with a slot that does not bind keeps its zeros too.
        slot = LinearConstraintEstimator(; val = "a <= 0.3")
        inner = head(JuMPWeightFinaliser(; slv = clarabel, alg = EntropicProjection(),
                                         lcse = slot))
        w = optimise(inner, rd).w
        @test w ≈ [0.3, 0.7, 0, 0, 0, 0, 0] atol = 1e-6
        @test all(iszero, w[3:7])
    end

    @testset "An objective of a user has one solve on small targets" begin
        c, k = [0.6, 0.4, 0.5, 1.2], [0, 0, 1, 1]
        u = [0.1, 0.2, 1, 1]
        wf = JuMPWeightFinaliser(; slv = clarabel, alg = OwnRelative2946(), lcse = caps(u))
        v = PO.level_weights(wf, free(4), limit(c, k), WL(c, k))
        @test minimum(v) ≈ sqrt(eps()) * 0.5 / 1.2 rtol = 1e-6
        rc, w = fin(OwnRelative2946(), c, k, free(4); lcse = caps(u))
        @test solved(rc)
        @test w ≈ [0.1, 0.2, 0.7 * 0.25 / 1.69, 0.7 * 1.44 / 1.69] atol = 1e-4
        # The least target does not move with the number of levels.
        for K in 1:3
            @test PO.target_level_ratio(Float64, K)^K ≈ sqrt(eps())
        end
        @test PO.target_level_ratio(Float32, 1) == eps(Float32)
    end

    @testset "The model holds each expression and row under a name" begin
        c, k = [0.6, 0.4, 0.5, 1.2, 0.9], [0, 0, 1, 1, 2]
        wb = free(5; ub = [0.1, 0.2, 0.15, 0.15, 1])
        for (alg, keys) in ((rel(L2Norm()), (:level_t_1, :level_cone_1, :level_t_2)),
                            (LogBarrierProjection(), (:level_z, :level_curve)),
                            (TsallisProjection(), (:level_z, :level_curve)))
            model = JuMP.Model()
            PO.set_model_scales!(model, 2.0, 3.0)
            model[:k] = JuMP.@expression(model, 1)
            model[:w] = JuMP.@variable(model, [1:5])
            PO.set_finaliser_bounds!(model, wb, 1.0)
            res, w = PO.solve_finaliser_programme!(model, alg, limit(c, k), wb, WL(c, k),
                                                   clarabel)
            @test res.success
            @test w ≈ fin(alg, c, k, wb)[2] atol = 1e-4
            for key in (:obj_expr, :level_obj, :level_term_1, :level_term_2, :level_hold_1,
                        :level_hold_2, keys...)
                @test haskey(model, key)
            end
        end
    end
end
