using JuMP: JuMP

# An objective of a user that divides by the weights, and states no stages.
struct OwnRelative2946 <: PortfolioOptimisers.AbstractJuMPWeightFinaliserFormulation end
PortfolioOptimisers.divides_by_target(::OwnRelative2946) = true
function PortfolioOptimisers.set_clustering_weight_finaliser_alg!(model, ::OwnRelative2946,
                                                                  wi)
    alg = ErrorWeightFinaliser(; norm = L2Norm())
    return PortfolioOptimisers.set_clustering_weight_finaliser_alg!(model, alg, wi)
end
# A custom term of the objective: a quadratic penalty that the library reads as any custom term.
struct OwnPenalty2946 <: PortfolioOptimisers.AbstractCustomJuMPObjective end
function PortfolioOptimisers.add_custom_objective_term!(model::JuMP.Model, obj,
                                                        ::OwnPenalty2946, optimiser, attrs)
    w = PortfolioOptimisers.get_w(model)
    PortfolioOptimisers.add_to_objective_penalty!(model,
                                                  JuMP.@expression(model,
                                                                   0.5 * sum(w .^ 2)))
    return nothing
end
# A place of the penalty at the level `f(M)`, under each norm.
struct OwnPlacement2946{F} <: PortfolioOptimisers.AbstractPenaltyPlacement
    f::F
end
function PortfolioOptimisers.penalty_level(pen::OwnPlacement2946,
                                           ::PortfolioOptimisers.AbstractNormError,
                                           M::Number)
    return pen.f(M)
end
@testset "The programme of a weight finaliser at a risk of exactly zero (#2946)" begin
    using PortfolioOptimisers, Test, LinearAlgebra, StableRNGs, Clarabel, HiGHS, Pajarito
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
    quiet(opt) = JuMP.optimizer_with_attributes(opt, JuMP.MOI.Silent() => true)
    pajarito = Solver(; name = :pajarito,
                      solver = JuMP.optimizer_with_attributes(Pajarito.Optimizer,
                                                              "verbose" => false,
                                                              "oa_solver" =>
                                                                  quiet(HiGHS.Optimizer),
                                                              "conic_solver" =>
                                                                  quiet(Clarabel.Optimizer)),
                      check_sol = (; allow_local = true, allow_almost = true))
    rel(n; kwargs...) = ErrorWeightFinaliser(; norm = n, kwargs...)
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
    function fin(obj, c, k, wb; slv = clarabel, kwargs...)
        wf = JuMPWeightFinaliser(; slv = slv, obj = obj, kwargs...)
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
            plain = JuMPWeightFinaliser(; slv = one_solve, obj = alg, lcse = slot)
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

    @testset "A slot with an integer variable that cuts the assets of zero risk" begin
        c, k = [0.97, 0.03, 1, 0.5], [0, 0, 1, 1]
        cut = rows([1.0 1 0 0], [0.5])
        text = r"not always the exact limit"
        warn = Base.CoreLogging.Warn
        # With asset 2 out, asset 4 can hold its very small target. A last stage that does not
        # count the excluded assets gives [0.47, 0.03, 0.5, 0].
        rc, w = @test_logs((:warn, text), match_mode = :any,
                           fin(rel(L1Norm()), c, k, free(4); slv = highs, card = 3,
                               lcse = cut))
        @test solved(rc)
        @test w ≈ [0.5, 0, 0.5, 0] atol = 1e-6
        # Asset 4 can hold no weight above zero, so it takes no place of the slot: with a bound
        # of zero, and with a threshold above its bound beside a short side.
        for (lb, ub4, lt) in ((zeros(4), 0.0, nothing),
                              (fill(-0.1, 4), 0.2, Threshold(; val = [0, 0, 0, 0.3])))
            rc, w = fin(rel(L1Norm()), c, k, free(4; lb = lb, ub = [1, 1, 1, ub4]);
                        slv = highs, card = 3, lcse = cut, lt = lt)
            @test solved(rc)
            @test w ≈ [0.47, 0.03, 0.5, 0] atol = 1e-6
        end
        # No integer variable, and then assets of zero risk that hold the budget.
        rc, w = @test_logs(min_level = warn,
                           fin(rel(L1Norm()), c, k, free(4); slv = highs, lcse = cut))
        @test solved(rc)
        @test w ≈ [0.47, 0.03, 0.5, 0] atol = 1e-6
        rc, w = @test_logs(min_level = warn,
                           fin(rel(L1Norm()), c, k, free(4); slv = highs, card = 3))
        @test solved(rc)
        @test w ≈ [0.97, 0.03, 0, 0] atol = 1e-6
        # The penalty beside the floors frees asset 4, and the slot cuts nothing.
        rc, w = @test_logs(min_level = warn,
                           fin(rel(LInfNorm()), [0.7, 0.3, 1, 2], k,
                               free(4; lb = [0, 0, 0.1, 0.1]); slv = highs, card = 4,
                               linf = 0.5))
        @test solved(rc)
        @test w ≈ [0.35, 0.35, 0.1, 0.2] atol = 1e-5
        # Each other norm has the warning, and a divergence of an exact limit has none.
        rc, w = @test_logs((:warn, text), match_mode = :any,
                           fin(rel(LInfNorm()), c, k, free(4); slv = highs, card = 3,
                               lcse = cut))
        @test solved(rc)
        for alg in algs[2:8]
            model = JuMP.Model()
            JuMP.@variable(model, z, Bin)
            st, lo = [0, 0, 1, 1], zeros(4)
            exact = isa(alg, Union{EntropicProjection, TsallisProjection})
            logs = exact ? () : ((:warn, text),)
            @test_logs(logs..., min_level = warn,
                       PO.warn_integer_levels(model, alg, st, lo, [0.5, 0, 0.5, 0]))
            @test_logs(min_level = warn,
                       PO.warn_integer_levels(model, alg, st, lo, [0.97, 0.03, 0, 0]))
            @test_logs(min_level = warn,
                       PO.warn_integer_levels(JuMP.Model(), alg, st, lo, [0.5, 0, 0.5, 0]))
        end
        # A model with no integer variable has no count, so its last stage is the old one.
        model = JuMP.Model()
        PO.set_model_scales!(model, 1.0, 1.0)
        model[:k] = JuMP.@expression(model, 1)
        model[:w] = JuMP.@variable(model, [1:4])
        wb = free(4; ub = [0.3, 0.2, 1, 1])
        PO.set_finaliser_bounds!(model, wb, 1.0)
        res, _ = PO.solve_finaliser_programme!(model, rel(L1Norm()), limit(c, k), wb,
                                               WL(c, k), nothing, highs)
        @test res.success
        @test !haskey(model, :level_excluded)
        @test JuMP.isequal_canonical(model[:level_obj], model[:obj_expr])
    end

    @testset "A penalty of the block" begin
        l2 = L2Regularisation(; val = 0.5, formulation = QuadraticRiskExpression())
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
        l2 = L2Regularisation(; val = 0.5, formulation = QuadraticRiskExpression())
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
            @test w ≈ [0.2; 0.2; 0.6 * r] atol = 1e-4
            # The coefficients can be rational numbers (#3160).
            rc, v = fin(rel(n), [7 // 10, 3 // 10, 1 // 1, 2 // 1], k, free(4); lcse = slot,
                        l2 = l2)
            @test solved(rc)
            @test v ≈ w atol = 1e-6
        end
        # The L1 norm weighs the penalty at level zero, and it fills the largest target first.
        rc, w = fin(rel(L1Norm()), c, k, free(4); lcse = slot, l2 = l2)
        @test solved(rc)
        @test w[3:4] ≈ [0, 0.6] atol = 1e-5
        # A floor of an asset of level one has the same effect, and level zero holds the rest.
        rc, w = fin(rel(L2Norm()), c, k, free(4; lb = [0, 0, 0.2, 0]);
                    lcse = rows([1.0 1 0 0], [1.0]), l2 = l2)
        @test solved(rc)
        @test w ≈ [0.4, 0.4, 0.2, 0] atol = 1e-5
        # A true zero comes before each level, and the penalty comes next.
        rc, w = fin(rel(L2Norm()), [1.0, 1, 3, 0], [0, 1, 1, 0], free(4);
                    lcse = rows([1.0 0 0 0; 0 1 1 0], [0.1, 0.4]), l2 = l2)
        @test solved(rc)
        @test w ≈ [0.1, 0.2, 0.2, 0.5] atol = 1e-4
        # Under the L2 norm a level one under a level two has the power of the penalty. The
        # weights minimise `w2^2 / 0.5^2 + w3^2 / 1.5^2` over `2 A = 0.5`, plus the penalty.
        c, k = [1.0, 0.5, 1.5, 2], [0, 1, 1, 2]
        tie = rows([1.0 0 0 0; 0 1 1 0], [0.1, 0.4])
        a2, a3 = 2 / 0.5^2 + 0.5, 2 / 1.5^2 + 0.5
        x = 0.4 * a3 / (a2 + a3)
        rc, w = fin(rel(L2Norm()), c, k, free(4); lcse = tie, l2 = l2)
        @test solved(rc)
        @test w ≈ [0.1, x, 0.4 - x, 0.5] atol = 1e-4
        # The unit of the small risk moves nothing.
        w = fin(rel(L2Norm()), c .* [1, 10, 10, 100], k, free(4); lcse = tie, l2 = l2)[2]
        @test w ≈ [0.1, x, 0.4 - x, 0.5] atol = 1e-4
        # Under a cubic norm, a level two under a level three.
        rc, w = fin(rel(LpNorm(; p = 3)), c, [0, 2, 2, 3], free(4); lcse = tie, l2 = l2)
        slope(x, c) = 16 * x^2 / c^3 + x
        @test solved(rc)
        @test sum(w[2:3]) ≈ 0.4 atol = 1e-5
        @test slope(w[2], 0.5) ≈ slope(w[3], 1.5) rtol = 2e-2

        for share in (true, false)
            @test PO.level_steps([1, 2, 3], 0.0, share) ==
                  [(3, false), (2, false), (1, false)]
            @test PO.level_steps([1, 2, 3], 2.5, share) ==
                  [(3, false), (0, true), (2, false), (1, false)]
            @test PO.level_steps([1, 2], Inf, share) == [(0, true), (2, false), (1, false)]
            @test PO.level_steps(Int[], 0.5, share) == [(0, true)]
        end
        # A level equal to the one of the penalty shares its solve, or comes directly after it.
        for x in (1.0, prevfloat(1.0), nextfloat(1.0))
            @test PO.level_steps([1, 2], x, true) == [(2, false), (1, true)]
            @test PO.level_steps([1, 2], x, false) == [(2, false), (0, true), (1, false)]
        end
        limit_place, zero_place = LimitPenaltyPlacement(), LevelZeroPenaltyPlacement()
        for (n, x) in
            ((L1Norm(), 0), (SquaredL2Norm(), 0), (L2Norm(), 1.5), (LpNorm(; p = 1.5), 1),
             (LInfNorm(), 3), (LpNorm(; p = Inf), 3))
            @test PO.penalty_level(limit_place, n, 3.0) ==
                  PO.penalty_level(rel(n), 3.0) ==
                  x
            @test iszero(PO.penalty_level(rel(n; placement = zero_place), Inf))
        end
        @test iszero(PO.penalty_level(EntropicProjection(), 3.0))
    end

    @testset "The place of a penalty" begin
        near, smooth = LimitPenaltyPlacement(), LevelZeroPenaltyPlacement()
        @test rel(L2Norm()).placement === near
        quad(val) = L2Regularisation(; val = val, formulation = QuadraticRiskExpression())
        c, k = [0.7, 0.3, 1, 2], [0, 0, 1, 1]
        norms = ((L2Norm(), [1, 4] / 5), (LpNorm(; p = 3), [1, 2^1.5] / (1 + 2^1.5)),
                 (LInfNorm(), [1, 2] / 3))
        # A quadratic penalty. The smooth weight of asset 1 is the root of the slope of the
        # norm plus the slope of the penalty. The L-infinity norm has a kink there, so the
        # penalty moves nothing.
        slot = rows([1.0 1 0 0], [0.4])
        for ((n, r), x) in zip(norms, (0.1938413, 0.2289839, 0.28))
            for val in (0.05, 0.5)
                rc, w = fin(rel(n), c, k, free(4); lcse = slot, l2 = quad(val))
                @test solved(rc)
                @test w ≈ [0.2; 0.2; 0.6 * r] atol = 1e-4
            end
            rc, w = fin(rel(n; placement = smooth), c, k, free(4); lcse = slot,
                        l2 = quad(0.5))
            @test solved(rc)
            @test w ≈ [x; 0.4 - x; 0.6 * r] atol = 1e-4
        end
        # Each strictly convex penalty splits level zero equally, whatever its cone.
        for l2 in (L2Regularisation(; val = 0.5), quad(0.5),
                   L2Regularisation(; val = 0.5, formulation = SquaredSOCRiskExpression()),
                   [quad(0.0), L2Regularisation(; val = 0.5, formulation = RSOCRiskExpression())])
            rc, w = fin(rel(L2Norm()), c, k, free(4); lcse = slot, l2 = l2)
            @test solved(rc)
            @test w ≈ [0.2, 0.2, 0.12, 0.48] atol = 1e-5
        end
        w = fin(rel(L2Norm()), c, k, free(4); lcse = slot,
                lp = LpRegularisation(; p = 3, val = 0.5))[2]
        @test w ≈ [0.2, 0.2, 0.12, 0.48] atol = 1e-5
        # A linear penalty, the largest weight. It has many books of least value.
        slot = rows([1.0 1 0 0], [0.8])
        for ((n, r), x) in zip(norms, (0.5209544, 0.5361605, 0.56)),
            slv in (clarabel, highs)

            if slv === highs && !isa(n, LInfNorm)
                continue
            end
            rc, w = fin(rel(n), c, k, free(4); slv = slv, lcse = slot, linf = 0.5)
            @test solved(rc)
            @test w ≈ [0.4; 0.4; 0.2 * r] atol = 1e-4
            rc, w = fin(rel(n; placement = smooth), c, k, free(4); slv = slv, lcse = slot,
                        linf = 0.5)
            @test solved(rc)
            @test w ≈ [x; 0.8 - x; 0.2 * r] atol = 1e-4
        end
        # The place has no effect where the terms of the levels add up, with no penalty, and
        # when level zero holds the book.
        same(obj, args...; kwargs...) = begin
            a = fin(rel(obj), c, k, free(4); kwargs...)[2]
            return a == fin(rel(obj; placement = smooth), c, k, free(4); kwargs...)[2]
        end
        slot = rows([1.0 1 0 0], [0.4])
        @test same(L1Norm(); lcse = slot, l2 = quad(0.5))
        @test same(SquaredL2Norm(); lcse = slot, l2 = quad(0.5))
        @test same(L2Norm(); lcse = slot)
        @test same(L2Norm(); lcse = rows([1.0 1 0 0], [1.0]), l2 = quad(0.5))
    end

    @testset "The place of a user" begin
        at(f) = OwnPlacement2946(f)
        l2 = L2Regularisation(; val = 0.5, formulation = QuadraticRiskExpression())
        c = [0.7, 0.3, 1, 2, 1, 2]
        r3 = [1, 2^1.5] / (1 + 2^1.5)
        norms = ((L1Norm(), [0, 1]), (L2Norm(), [1, 4] / 5), (SquaredL2Norm(), [1, 4] / 5),
                 (LpNorm(; p = 3), r3), (LInfNorm(), [1, 2] / 3),
                 (LpNorm(; p = Inf), [1, 2] / 3))
        # Two levels above zero hold weights. The penalty splits each level after it equally,
        # and the norm splits each level before it.
        k = [0, 0, 1, 1, 2, 2]
        slot = rows([1.0 1 0 0 0 0; 0 0 1 1 0 0], [0.4, 0.3])
        for (n, r) in norms, f in (M -> M / 2, M -> M / 4, M -> 3 * M / 4, identity)
            x = f(2.0)
            if isa(n, L2Norm) && isone(x)
                continue
            end
            slv, calls = counted(clarabel)
            rc, w = fin(rel(n; placement = at(f)), c, k, free(6); slv = slv, lcse = slot,
                        l2 = l2)
            @test solved(rc)
            @test w ≈ [0.2; 0.2; x < 1 ? 0.3 * r : [0.15, 0.15]; 0.3 * r] atol = 1e-4
            @test calls[] == (x < 1 ? 5 : 4)
        end
        # Level one has the order of the penalty under the L2 norm, so the place of a user at
        # that level is the place of the library.
        @test fin(rel(L2Norm(); placement = at(M -> M / 2)), c, k, free(6); lcse = slot,
                  l2 = l2)[2] == fin(rel(L2Norm()), c, k, free(6); lcse = slot, l2 = l2)[2]
        # Four levels, and the place of the docstring.
        for (n, _) in norms
            rc, w = fin(rel(n; placement = at(M -> M / 4)), c, [0, 0, 1, 2, 3, 4], free(6);
                        lcse = rows([1.0 1 0 0 0 0; 0 0 1 0 0 0; 0 0 0 1 0 0; 0 0 0 0 1 0],
                                    [0.4, 0.2, 0.2, 0.1]), l2 = l2)
            @test solved(rc)
            @test w ≈ [0.2, 0.2, 0.2, 0.2, 0.1, 0.1] atol = 1e-4
        end
        # A floor on a true zero makes the highest level infinite.
        c, k = [0.7, 0.3, 1, 2, 0], [0, 0, 1, 1, 0]
        wb = free(5; lb = [0, 0, 0, 0, 0.1])
        slot = rows([1.0 1 0 0 0], [0.4])
        for (n, _) in norms, f in (M -> min(one(M), M), M -> M / 2)
            rc, w = fin(rel(n; placement = at(f)), c, k, wb; lcse = slot, l2 = l2)
            @test solved(rc)
            @test w ≈ [0.2, 0.2, 0.25, 0.25, 0.1] atol = 1e-4
        end
        # An answer that is no level has a named refusal: `0 * Inf` is `NaN`.
        for (n, _) in norms, f in (M -> 0 * M, M -> -one(M))
            @test_throws DomainError fin(rel(n; placement = at(f)), c, k, wb; lcse = slot,
                                         l2 = l2)
        end
        # A book with each weight at level zero has one place for the penalty, so the finaliser asks
        # for none: `M - 1` is under zero there, and `one(M)` is above the highest level. The same
        # places on a cut book are level zero and level one.
        cb, kb = [0.7, 0.3, 1, 2], [0, 0, 1, 1]
        cut = rows([1.0 1 0 0], [0.4])
        for (n, r) in norms, f in (M -> M - 1, one)
            slv, calls = counted(clarabel)
            rc, w = fin(rel(n; placement = at(f)), cb, kb, free(4); slv = slv, l2 = l2)
            @test solved(rc)
            @test calls[] == 1
            @test w == fin(rel(n), cb, kb, free(4); l2 = l2)[2]
            @test w[3:4] == [0, 0]
            rc, w = fin(rel(n; placement = at(f)), cb, kb, free(4); lcse = cut, l2 = l2)
            @test solved(rc)
            if iszero(f(1.0))
                @test w ==
                      fin(rel(n; placement = LevelZeroPenaltyPlacement()), cb, kb, free(4);
                          lcse = cut, l2 = l2)[2]
            else
                @test w ≈ [0.2; 0.2; 0.6 * r] atol = 1e-4
            end
        end
        # A linear penalty needs a row that holds it, and level zero then decides.
        for slv in (clarabel, highs)
            rc, w = fin(rel(L1Norm(); placement = at(M -> M / 2)), [0.7, 0.3, 1, 2],
                        [0, 0, 1, 1], free(4); slv = slv, lcse = rows([1.0 1 0 0], [0.8]),
                        linf = 0.5)
            @test solved(rc)
            @test w ≈ [0.4, 0.4, 0, 0.2] atol = 1e-4
        end
        # A floor sets the L-infinity norm of level two. Asset 5 is then free up to 0.2, and it
        # takes that weight from level one, which comes before the penalty.
        c, k = [0.7, 0.3, 1, 1, 2], [0, 0, 1, 2, 2]
        wb = free(5; lb = [0, 0, 0, 0.1, 0])
        for n in (LInfNorm(), LpNorm(; p = Inf))
            rc, w = fin(rel(n; placement = at(M -> M / 4)), c, k, wb; lcse = slot, l2 = l2)
            @test solved(rc)
            @test w ≈ [0.2, 0.2, 0.3, 0.1, 0.2] atol = 1e-4
            rc, w = fin(rel(n; placement = LevelZeroPenaltyPlacement()), c, k, wb;
                        lcse = slot)
            @test solved(rc)
            @test w ≈ [0.28, 0.12, 0.5, 0.1, 0] atol = 1e-4
        end
        @test PO.level_shares_penalty(rel(L2Norm()), 2.0, 1.0)
        @test !PO.level_shares_penalty(rel(LpNorm(; p = 3)), 2.0, 1.0)
        @test !PO.level_shares_penalty(rel(L2Norm()), Inf, 1.0)
        @test !PO.level_shares_penalty(EntropicProjection(), 2.0, 0.0)
    end

    @testset "A norm of an infinite order is the L-infinity norm" begin
        c, k = [0.7, 0.3, 1, 2], [0, 0, 1, 1]
        same = LpNorm(; p = Inf)
        wl = WL(c, k)
        @test PO.minimiser_levels(rel(same), wl) === wl
        l2 = L2Regularisation(; val = 0.5, formulation = QuadraticRiskExpression())
        slot = rows([1.0 1 0 0], [0.4])
        for (wb, x, kwargs) in ((free(4), [0.2, 0.2, 0.2, 0.4], (; lcse = slot, l2 = l2)),
                                (free(4), [0.28, 0.12, 0.2, 0.4], (; lcse = slot)),
                                (free(4; lb = [0, 0, 0.1, 0.1]), [0.35, 0.35, 0.1, 0.2], (; l2 = l2)))
            for n in (LInfNorm(), same)
                rc, w = fin(rel(n), c, k, wb; kwargs...)
                @test solved(rc)
                @test w ≈ x atol = 1e-4
            end
        end
    end

    @testset "A solver with no quadratic row" begin
        c, k = [0.7, 0.3, 1, 2], [0, 0, 1, 1]
        slot = rows([1.0 1 0 0], [0.4])
        l2 = L2Regularisation(; val = 0.5, formulation = QuadraticRiskExpression())
        smooth = rel(LInfNorm(); placement = LevelZeroPenaltyPlacement())
        # The stage of a strictly convex penalty gives the answer, so no row holds it, and the
        # sequence has three solves.
        slv, n = counted(highs)
        rc, w = fin(rel(LInfNorm()), c, k, free(4); slv = slv, lcse = slot, l2 = l2)
        @test solved(rc)
        @test n[] == 3
        @test w ≈ [0.2, 0.2, 0.2, 0.4] atol = 1e-5
        rc, w = fin(smooth, c, k, free(4); slv = highs, lcse = slot, l2 = l2)
        @test solved(rc)
        @test w ≈ [0.28, 0.12, 0.2, 0.4] atol = 1e-5
        # A custom term can be a reward, so a row holds it. HiGHS refuses that row, and the
        # warning names the way out.
        own = (; lcse = slot, cobj = OwnPenalty2946())
        rc, w = @test_logs((:warn, r"placement = LevelZeroPenaltyPlacement"),
                           match_mode = :any,
                           fin(rel(LInfNorm()), c, k, free(4); slv = highs, own...))
        @test isa(rc, OptimisationFailure)
        @test haskey(rc.res, :highs)
        rc, w = fin(smooth, c, k, free(4); slv = highs, own...)
        @test solved(rc)
        @test w ≈ [0.28, 0.12, 0.2, 0.4] atol = 1e-5
        # The next solver of the vector has its turn.
        rc, w = fin(rel(LInfNorm()), c, k, free(4); slv = [highs, clarabel], own...)
        @test solved(rc)
        @test w ≈ [0.2, 0.2, 0.2, 0.4] atol = 1e-3
        @test !PO.strictly_convex_term([L2Regularisation(; val = 0.0)])
    end

    @testset "A floor above the active level" begin
        # The penalty comes before the levels under its own, so their assets are free when a
        # solve minimises it. Each expected book minimises half the sum of the squares over the
        # weights that the floors and the caps leave.
        l2 = L2Regularisation(; val = 0.5, formulation = QuadraticRiskExpression())
        c = [0.7, 0.3, 1, 2]
        l2n, l3n, linf = L2Norm(), LpNorm(; p = 3), LInfNorm()
        for (n, k, lb, x) in
            ((linf, [0, 0, 1, 1], [0, 0, 0.1, 0.1], [0.35, 0.35, 0.1, 0.2]),
             (linf, [0, 0, 1, 1], fill(0.05, 4), [0.425, 0.425, 0.05, 0.1]),
             # Level one ties with the penalty: `w1 = 21 w3`.
             (l2n, [0, 0, 1, 2], [0, 0, 0, 0.1], [18.9 / 43, 18.9 / 43, 0.9 / 43, 0.1]),
             (l2n, [0, 0, 1, 3], [0, 0, 0, 0.1], [0.3, 0.3, 0.3, 0.1]),
             (l3n, [0, 0, 1, 2], [0, 0, 0, 0.1], [0.3, 0.3, 0.3, 0.1]))
            rc, w = fin(rel(n), c, k, free(4; lb = lb); l2 = l2)
            @test solved(rc)
            @test w ≈ x atol = 1e-5
            # The smooth form leaves the assets of positive risk at their floors.
            rc, w = fin(rel(n; placement = LevelZeroPenaltyPlacement()), c, k,
                        free(4; lb = lb); l2 = l2)
            @test solved(rc)
            @test w[3:4] == lb[3:4]
        end
        # A linear penalty, the largest weight.
        for slv in (clarabel, highs)
            rc, w = fin(rel(linf), c, [0, 0, 1, 1], free(4; lb = [0, 0, 0.1, 0.1]);
                        slv = slv, linf = 0.5)
            @test solved(rc)
            @test w ≈ [0.35, 0.35, 0.1, 0.2] atol = 1e-5
        end
        # True zeros have a level above each other one.
        rc, w = fin(rel(l2n), [0.7, 0.3, 1, 0], [0, 0, 1, 0], free(4; lb = [0, 0, 0, 0.1]);
                    l2 = l2)
        @test solved(rc)
        @test w ≈ [0.3, 0.3, 0.3, 0.1] atol = 1e-5
        rc, w = fin(rel(linf), [0.5, 0.5, 0, 0], zeros(Int, 4),
                    free(4; lb = [0, 0, 0.1, 0]); l2 = l2)
        @test solved(rc)
        @test w ≈ [0.4, 0.4, 0.1, 0.1] atol = 1e-5
        # The active level shares the stage of the penalty: `81 w2 = (1 + 20 / 2.25) w3`.
        c = [1.0, 0.5, 1.5, 2]
        rc, w = fin(rel(l2n), c, [0, 1, 1, 2], free(4; lb = [0, 0, 0, 0.1]);
                    lcse = rows([1.0 0 0 0], [0.1]), l2 = l2)
        a2, a3 = 81, 1 + 20 / 2.25
        @test solved(rc)
        @test w ≈ [0.1, 0.8 * a3 / (a2 + a3), 0.8 * a2 / (a2 + a3), 0.1] atol = 1e-4
        # The active level is above the penalty, so its term comes first.
        rc, w = fin(rel(l2n), ones(4), [0, 1, 2, 3], free(4; lb = [0, 0, 0, 0.1]);
                    lcse = rows([1.0 1 0 0], [0.4]), l2 = l2)
        @test solved(rc)
        @test w ≈ [0.2, 0.2, 0.5, 0.1] atol = 1e-5
    end

    @testset "A solve that fails on a stage that can hold the budget" begin
        l2 = L2Regularisation(; val = 0.05, formulation = QuadraticRiskExpression())
        c = [0.7, 0.3, 1, 2]
        slot = rows([1.0 0 0 0], [0.6])
        # The solver raises on the calls `bad`, and it solves each other one.
        function fails(solver, bad)
            n = Ref(0)
            make() =
                if (n[] += 1) in bad
                    error("the test stops the solver")
                else
                    solver.solver()
                end
            return Solver(; name = :fails, solver = make, settings = solver.settings,
                          check_sol = solver.check_sol)
        end
        # A solver with loose tolerances leaves weights near 1e-6 on the stages above zero.
        loose = Solver(; name = :loose, solver = Clarabel.Optimizer,
                       settings = Dict("verbose" => false, "tol_gap_abs" => 1e-5,
                                       "tol_gap_rel" => 1e-5, "tol_feas" => 1e-6),
                       check_sol = (; allow_local = true, allow_almost = true))
        for n in (L2Norm(), LpNorm(; p = 3), LInfNorm()),
            (k, bad) in (([0, 0, 1, 1], 1:1), ([0, 0, 1, 2], 1:2)), slv in
                                                                    (clarabel, loose)

            rc, w = fin(rel(n), c, k, free(4); slv = fails(slv, bad), lcse = slot, l2 = l2)
            @test solved(rc)
            @test w ≈ [0.6, 0.4, 0, 0] atol = 1e-3
            @test all(iszero, w[3:4])
        end
        # The failure releases level one, and the floor on level two releases it again for the
        # stage of the penalty. The model holds its term one time.
        for (n, x) in ((L2Norm(), [18.9 / 43, 18.9 / 43, 0.9 / 43, 0.1]),
                       (LpNorm(; p = 3), [0.3, 0.3, 0.3, 0.1]), (LInfNorm(), [0.3, 0.3, 0.3, 0.1]))
            rc, w = fin(rel(n), c, [0, 0, 1, 2], free(4; lb = [0, 0, 0, 0.1]);
                        slv = fails(clarabel, 1:1),
                        l2 = L2Regularisation(; val = 0.5,
                                              formulation = QuadraticRiskExpression()))
            @test solved(rc)
            @test w ≈ x atol = 1e-4
        end
        # A second failure on the same stage is a failure of the finaliser.
        rc, _ = fin(rel(L2Norm()), c, [0, 0, 1, 1], free(4); slv = fails(clarabel, (1, 3)),
                    lcse = slot, l2 = l2)
        @test isa(rc, OptimisationFailure)
        # A slot that leaves a very small weight to level one. The solver states that level
        # zero cannot hold the budget, so the penalty comes first.
        rc, w = fin(rel(LInfNorm()), c, [0, 0, 1, 1], free(4);
                    lcse = rows([1.0 1 0 0], [0.99995]), l2 = l2)
        @test solved(rc)
        @test w[1:2] ≈ [0.499975, 0.499975] atol = 1e-4
        # A solver with no cone for the norm is a failure, and it raises nothing.
        rc, _ = fin(rel(L2Norm()), c, [0, 0, 1, 1], free(4); slv = highs,
                    lcse = rows([1.0 1 0 0], [0.4]))
        @test isa(rc, OptimisationFailure)
        status(s) = Dict(:a => Dict(:termination_status => s))
        @test PO.states_infeasible(status(JuMP.MOI.INFEASIBLE))
        @test !PO.states_infeasible(status(JuMP.MOI.TIME_LIMIT))
        @test !PO.states_infeasible(Dict(:a => Dict(:optimize! => ErrorException("x"))))
    end

    @testset "A log-barrier stage fixes the assets that it leaves at zero" begin
        c, k = [0.6, 0.4, 3, 2, 1, 0.5], [0, 0, 1, 1, 1, 2]
        rc, w = fin(LogBarrierProjection(), c, k, free(6; ub = [1, 1, 0.5, 1, 1, 1]);
                    lcse = rows([1.0 1 0 0 0 0], [0.4]))
        @test solved(rc)
        @test w[3:4] ≈ [0.5, 0.1] atol = 1e-5
        @test all(iszero, w[5:6])
    end

    @testset "Two sets of assets that share the least term" begin
        # One asset of level zero holds 0.8, and each of the two gives the same penalty. The
        # deviation of level zero then decides, so the answer is the larger target.
        l2 = L2Regularisation(; val = 0.5)
        for (c0, x) in (([0.7, 0.3], [0.8, 0]), ([0.3, 0.7], [0, 0.8]))
            rc, w = fin(rel(L2Norm()), [c0; 1; 2], [0, 0, 1, 1],
                        free(4; lb = [0, 0, 0.2, 0]); slv = pajarito, card = 2, l2 = l2)
            @test solved(rc)
            @test w ≈ [x; 0.2; 0] atol = 1e-4
        end
        # Assets 3 and 4 give the same term of level one. A row lets asset 1 hold a weight
        # beside one of them alone, and level zero prefers asset 1.
        for (row, x) in (([1.0 0 0 -2], [0, 0.4]), ([1.0 0 -2 0], [0.4, 0]))
            rc, w = fin(rel(L2Norm()), [0.7, 0.3, 1, 1], [0, 0, 1, 1], free(4);
                        slv = pajarito, card = 2, lcse = rows([1.0 1 0 0; row], [0.6, 0]))
            @test solved(rc)
            @test w ≈ [0.6; 0; x] atol = 1e-4
        end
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
            for stop in 0:(n[] - 1)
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
        inner = head(JuMPWeightFinaliser(; slv = clarabel, obj = EntropicProjection()),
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
        inner = head(JuMPWeightFinaliser(; slv = clarabel, obj = EntropicProjection(),
                                         lcse = slot))
        w = optimise(inner, rd).w
        @test w ≈ [0.3, 0.7, 0, 0, 0, 0, 0] atol = 1e-6
        @test all(iszero, w[3:7])
    end

    @testset "An objective of a user has one solve on small targets" begin
        c, k = [0.6, 0.4, 0.5, 1.2], [0, 0, 1, 1]
        u = [0.1, 0.2, 1, 1]
        wf = JuMPWeightFinaliser(; slv = clarabel, obj = OwnRelative2946(), lcse = caps(u))
        v = PO.level_weights(wf, free(4), limit(c, k), WL(c, k))
        @test minimum(v) ≈ sqrt(eps()) * 0.5 / 1.2 rtol = 1e-6
        # A book of rational numbers has the same targets (#3160).
        x = PO.level_weights(wf, free(4), [3 // 5, 2 // 5, 0, 0],
                             WL([3 // 5, 2 // 5, 1 // 2, 6 // 5], k))
        @test x ≈ v rtol = 1e-14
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
                                                   nothing, clarabel)
            @test res.success
            @test w ≈ fin(alg, c, k, wb)[2] atol = 1e-4
            for key in (:obj_expr, :level_obj, :level_term_1, :level_term_2, :level_hold_1,
                        :level_hold_2, keys...)
                @test haskey(model, key)
            end
        end
    end

    @testset "The answer meets a long-only row of the block (#2981)" begin
        # The model holds no such row, so the violation that the entry states is known: 0.05.
        model = JuMP.Model()
        PO.set_model_scales!(model, 1.0, 1.0)
        model[:k] = JuMP.@expression(model, 1)
        model[:w] = w = JuMP.@variable(model, [1:3])
        c, k, wb = [0.6, 0.4, 1], [0, 0, 1], free(3)
        PO.set_finaliser_bounds!(model, wb, 1.0)
        PO.register_long_only_row!(model, JuMP.@expression(model, w - [0.5, 0.45, 0]))
        res, x = PO.solve_finaliser_programme!(model, rel(L2Norm()), limit(c, k), wb,
                                               WL(c, k), nothing, clarabel)
        @test res.success
        @test x ≈ [0.6, 0.45, 0] atol = 1e-6
        @test iszero(x[3])
    end
end
