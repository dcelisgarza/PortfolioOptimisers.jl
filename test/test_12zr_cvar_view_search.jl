#=
The search for the value at risk of the conditional value at risk views of
`MeucciEntropyPoolingPrior` (#3269).

The search of more than one view stopped on an absolute number in the unit of the returns. Two
views on returns of 1e-5 missed their targets by 10 % with no error, and a bond beside a stock
is such a case. Each testset below reads the posterior itself: the conditional value at risk of
each view, the divergence from the prior, or the value at risk.

Every panel is synthetic. `cvar_panel` draws `N` assets of a volatility of 1 % with a common
factor.
=#
const PO = PortfolioOptimisers
const Optim = PO.Optim
const Newton = ConditionalValueatRiskNewtonEntropyPooling
# The search that minimises the misses. With no step tolerance `Optim` goes on for minutes.
function miss_search(tol)
    options = Optim.Options(; outer_x_abstol = tol, x_abstol = tol)
    return OptimEntropyPooling(; args = (Optim.Fminbox(), options))
end

function cvar_panel(seed; T = 250, N = 2, rho = 0.6)
    rng = StableRNG(seed)
    f = randn(rng, T)
    return (sqrt(rho) .* f .+ sqrt(1 - rho) .* randn(rng, T, N)) .* 0.01
end
uniform_weights(X) = pweights(fill(inv(size(X, 1)), size(X, 1)))
function cvars_of(X, alphas, w = uniform_weights(X))
    return [ConditionalValueatRisk(; alpha = a, w = w)(X[:, i])
            for (i, a) in enumerate(alphas)]
end
worst_losses(X) = -vec(minimum(X; dims = 1))
# The prior with one view on each column of `X`, at the levels `alphas` and the targets `B`.
function view_prior(B, alphas; kwargs...)
    names = string.('A' .+ (0:(length(B) - 1)))
    cvar_views = [ConditionalValueatRiskView(; alpha = a,
                                             views = LinearConstraintEstimator(;
                                                                               val = "$n == $b"))
                  for (n, b, a) in zip(names, B, alphas)]
    return MeucciEntropyPoolingPrior(; sets = UniverseSets(; dict = Dict("nx" => names)),
                                     cvar_views = cvar_views, kwargs...)
end
# The largest miss of the views, as a fraction of the worst loss of the asset.
function view_miss(p, X, B, alphas)
    return maximum(abs.(cvars_of(X, alphas, pweights(p ./ sum(p))) .- B) ./ worst_losses(X))
end
# Two views that a known posterior meets. The posterior is a random tilt of the prior.
function tilted_views(seed)
    rng = StableRNG(seed)
    X = randn(rng, 60, 2) .* 0.01
    p = exp.(1.5 .* randn(rng, 60))
    alphas = [0.05, 0.1]
    return X, cvars_of(X, alphas, pweights(p ./ sum(p))), alphas
end
# The data of one search, in units of the worst loss, as the prior makes them.
function search_problem(X, B, alphas; w = uniform_weights(X), opt = OptimEntropyPooling(),
                        d_opt = Newton(), epc = Dict{Symbol, Tuple{PO.MatNum, PO.VecNum}}())
    s = worst_losses(X)
    names = string.('A' .+ (0:(length(B) - 1)))
    cvv = PO.ConditionalValueatRiskViewSearch(X ./ transpose(s), B ./ s, float.(alphas),
                                              d_opt, nothing, s, names)
    return PO.ValueatRiskNewtonProblem(cvv, PO.ep_loss_order(cvv.X),
                                       PO.ep_lowest_losses(cvv.X, w), epc, w, w ./ sum(w),
                                       opt, sqrt(eps()))
end
function first_point(pb)
    base = PO.ep_posterior_tails(pb.cvv, pb.ord, pb.q)
    return PO.ep_newton_point(pb, PO.ep_newton_start(pb, base...))
end
divergence(pb, p) = StatsBase.kldivergence(p ./ sum(p), pb.q)

@testset "The views hold, and the posterior does not depend on the unit of the returns" begin
    X = cvar_panel(1; N = 3)
    for (N, alphas) in
        ((1, [0.05]), (2, [0.05, 0.05]), (3, [0.5, 0.5, 0.5]), (3, [0.05, 0.1, 0.5]))
        Y = X[:, 1:N]
        B = cvars_of(Y, alphas) .* [1.1, 1.05, 0.95][1:N]
        pr = prior(view_prior(B, alphas), Y)
        tol = PO.ep_search_tolerance(Newton(), Y)
        @test view_miss(pr.w, Y, B, alphas) <= tol
        for scale in (1e-3, 1e2)
            prs = prior(view_prior(B .* scale, alphas), Y .* scale)
            @test view_miss(prs.w, Y .* scale, B .* scale, alphas) <= tol
            @test isapprox(prs.w, pr.w; rtol = 1e-6)
        end
    end
end
@testset "A bond beside a stock keeps both of its views" begin
    X = cvar_panel(2; rho = 0.2) .* [1.0 1e-3]
    alphas = [0.05, 0.05]
    B = cvars_of(X, alphas) .* [1.15, 0.9]
    pr = prior(view_prior(B, alphas), X)
    @test view_miss(pr.w, X, B, alphas) <= PO.ep_search_tolerance(Newton(), X)
    # Each row of a block has a norm of its own. With one norm for the block, the variance view
    # of the bond missed by 24 %.
    m, s2 = vec(mean(X; dims = 1)), vec(var(X; dims = 1, corrected = false))
    val = ["A == $(1.2 * s2[1])", "B == $(0.8 * s2[2])"]
    pv = prior(MeucciEntropyPoolingPrior(;
                                         sets = UniverseSets(;
                                                             dict = Dict("nx" => ["A", "B"])),
                                         sigma_views = LinearConstraintEstimator(;
                                                                                 val = val)),
               X)
    moved = [LinearAlgebra.dot(pv.w, (X[:, i] .- m[i]) .^ 2) for i in 1:2]
    @test isapprox(moved, s2 .* [1.2, 0.8]; rtol = 1e-6)
    @test isapprox(moved[2], 0.8 * s2[2]; rtol = 1e-6)
end
@testset "The search keeps its views at the edges of the losses" begin
    # The value at risk is below zero when the posterior puts less than the level on the losses
    # above zero, as a level of one half on assets with a high mean does.
    X = cvar_panel(3) .+ 0.004
    alphas = [0.5, 0.5]
    B = cvars_of(X, alphas) .* [0.6, 0.8]
    pr = prior(view_prior(B, alphas), X)
    @test view_miss(pr.w, X, B, alphas) <= PO.ep_search_tolerance(Newton(), X)
    @test ValueatRisk(; alpha = 0.5, w = pr.w)(X[:, 1]) < 0
    # A view at the worst loss is a linear row beside the searched one.
    alphas = [0.05, 0.05]
    B = [worst_losses(X)[1], 1.05 * cvars_of(X, alphas)[2]]
    pr = prior(view_prior(B, alphas), X)
    @test view_miss(pr.w, X, B, alphas) <= PO.ep_search_tolerance(Newton(), X)
    # The weights of the observations are the prior of the pooling, and a zero stays zero.
    w = pweights(vcat(zeros(50), range(1, 3; length = 200)))
    B = cvars_of(X, alphas, w) .* [1.1, 0.9]
    pr = prior(view_prior(B, alphas; w = w), X)
    @test view_miss(pr.w, X, B, alphas) <= PO.ep_search_tolerance(Newton(), X)
    @test all(iszero, pr.w[1:50])
end
@testset "The posterior is the one of the smallest divergence" begin
    # Two views that raise their values have one solution, so a tight search of the other kind
    # finds the same posterior.
    X = cvar_panel(4)
    alphas = [0.05, 0.05]
    B = cvars_of(X, alphas) .* [1.1, 1.15]
    pr = prior(view_prior(B, alphas), X)
    old = prior(view_prior(B, alphas; dm_opt = miss_search(1e-8)), X)
    @test isapprox(pr.kld, old.kld; rtol = 1e-4)
    # A view that lowers its value has a solution at more than one scenario. The search goes on
    # from the first one to those beside it.
    X = cvar_panel(27; T = 60, N = 1)
    pb = search_problem(X, 0.8 .* cvars_of(X, [0.05]), [0.05])
    first_sol, _ = PO.ep_newton_search(pb, first_point(pb), 50)
    best, n = PO.ep_newton_descent(pb, first_sol, 50, 450)
    @test PO.ep_lowering_views(pb, first_sol) == [1]
    @test divergence(pb, best.probs) < 0.96 * divergence(pb, first_sol.probs)
    # With no solve left, the descent keeps its point.
    @test PO.ep_newton_descent(pb, first_sol, 50, 0) === (first_sol, 0)
    # With no neighbour, the descent has no loss to try.
    alone = search_problem(X, 0.8 .* cvars_of(X, [0.05]), [0.05];
                           d_opt = Newton(; neighbours = 0))
    @test PO.ep_newton_descent(alone, first_sol, 50, 450) === (first_sol, 0)
    # The largest count means every loss below the target but the candidate.
    every = search_problem(X, 0.8 .* cvars_of(X, [0.05]), [0.05];
                           d_opt = Newton(; neighbours = typemax(Int)))
    losses = PO.ep_neighbour_losses(every, first_sol, 1)
    @test length(losses) == count(<(every.cvv.B[1]), -every.cvv.X) - 1
    # The solutions of two starts can be far apart, so `starts` compares them.
    rng = StableRNG(881)
    rho = 0.9 * rand(rng)
    f = randn(rng, 60)
    X = (sqrt(rho) .* f .+ sqrt(1 - rho) .* randn(rng, 60, 2)) .* 0.01
    alphas = [0.05, 0.1]
    B = cvars_of(X, alphas) .* [0.7, 0.8]
    kld(n) = prior(view_prior(B, alphas; dm_opt = Newton(; starts = n)), X).kld
    @test kld(3) < 0.95 * kld(1)
    @test isapprox(kld(3), kld(20); rtol = 1e-6)
end
@testset "A later start meets the views that the first one does not" begin
    X, B, alphas = tilted_views(49)
    @test_throws r"in 20 entropy pooling solves from 1 starts" prior(view_prior(B, alphas;
                                                                                dm_opt = Newton(;
                                                                                                max_iters = 20)),
                                                                     X)
    pr = prior(view_prior(B, alphas), X)
    @test view_miss(pr.w, X, B, alphas) <= PO.ep_search_tolerance(Newton(), X)
end
@testset "Views that no posterior meets" begin
    # The second asset is half of the first one, so its views ask for two different tails.
    X = cvar_panel(5; N = 1) * [1.0 0.5]
    alphas = [0.05, 0.05]
    B = cvars_of(X, alphas) .* [1.1, 0.9]
    @test_throws r"^CVaR entropy pooling optimisation failed\. The search" prior(view_prior(B,
                                                                                            alphas),
                                                                                 X)
    # No share of that line is feasible but zero, so the posterior is the prior.
    pr = @test_logs (:warn, r"goes the share") match_mode = :any prior(view_prior(B, alphas;
                                                                                  on_infeasible = TargetLineFallback()),
                                                                       X)
    @test pr.kld < 1e-6
    # A share between zero and one. Each conditional value at risk goes the same part of the
    # way from the prior to its target.
    X = cvar_panel(1; rho = 0.98)
    c0 = cvars_of(X, alphas)
    B = c0 .* [1.2, 0.8]
    msg = r"goes the share 0\.52\d+ of the way .* A at 0\.05: 0\.0243\d+ of 0\.0264\d+; B at 0\.05: 0\.0198\d+ of 0\.0177\d+\."
    pr = @test_logs (:warn, msg) match_mode = :any prior(view_prior(B, alphas;
                                                                    on_infeasible = TargetLineFallback()),
                                                         X)
    shares = (cvars_of(X, alphas, pr.w) .- c0) ./ (B .- c0)
    @test isapprox(shares[1], shares[2]; atol = 1e-4)
    @test 0.5 < shares[1] < 0.55
    # Views that hold give the same posterior under each rule.
    B = c0 .* [1.05, 1.04]
    @test prior(view_prior(B, alphas), X).w ==
          prior(view_prior(B, alphas; on_infeasible = TargetLineFallback()), X).w
end
# Two assets of a correlation of 0.95. The first view raises its value by a part `s` of 20 %,
# and the second one lowers its value by the same part.
function opposite_views(seed, s)
    rng = StableRNG(seed)
    x = randn(rng, 60) .* 0.01
    y = 0.95 .* x .+ sqrt(1 - 0.95^2) .* 0.01 .* randn(rng, 60)
    X = hcat(x, y ./ 2)
    c0 = cvars_of(X, [0.1, 0.1])
    return X, c0 .* (1 .+ s .* [0.2, -0.2]), c0
end
@testset "Two views of similar assets in opposite directions" begin
    alphas = [0.1, 0.1]
    # The value at risk of the second asset goes from 0.45 of its worst loss to a gain. The
    # reference of the divergence is a conic programme for each loss of the second asset.
    X, B, _ = opposite_views(8, 0.4625)
    pr = prior(view_prior(B, alphas), X)
    @test view_miss(pr.w, X, B, alphas) <= PO.ep_search_tolerance(Newton(), X)
    @test ValueatRisk(; alpha = 0.1, w = pr.w)(X[:, 2]) < 0
    @test isapprox(pr.kld, 1.02571; rtol = 1e-3)
    # The view that lowers its value has a negative multiplier. The derivative of its own tail
    # mass has the sign of a view that raises its value there.
    X, B, _ = opposite_views(8, 0.46)
    pb = search_problem(X, B, alphas)
    pt, _ = PO.ep_newton_search(pb, first_point(pb), 100)
    @test PO.ep_tail_response(pb, pt)[2][2, 2] < 0
    @test PO.ep_lowering_views(pb, pt) == [2]
    # A linear programme for each loss of the second asset gives the largest share, 0.60829.
    X, B, c0 = opposite_views(6, 1.0)
    pr = @test_logs (:warn, r"goes the share 0\.608\d+ of") match_mode = :any prior(view_prior(B,
                                                                                               alphas;
                                                                                               on_infeasible = TargetLineFallback()),
                                                                                    X)
    @test isapprox((cvars_of(X, alphas, pr.w) .- c0) ./ (B .- c0), [0.60829, 0.60829];
                   atol = 1e-4)
end
@testset "A line that holds nowhere gives the base posterior" begin
    # The search has one solve, so it fails at each share. The base posterior is the prior, and
    # it is an array of its own: the weights of the caller do not change.
    X = cvar_panel(1; N = 1) * [1.0 0.5]
    alphas = [0.05, 0.05]
    w = pweights(collect(1.0:250))
    for wi in (nothing, w)
        B = cvars_of(X, alphas, something(wi, uniform_weights(X))) .* [1.3, 0.6]
        pe = view_prior(B, alphas; w = wi, dm_opt = Newton(; max_iters = 1),
                        on_infeasible = TargetLineFallback())
        pr = @test_logs (:warn, r"goes the share 0\.0 of") match_mode = :any prior(pe, X)
        @test pr.w ≈ (isnothing(wi) ? fill(1 / 250, 250) : w ./ sum(w))
        @test isnothing(wi) || pr.w.values !== pe.w.values
    end
end
@testset "A tolerance below the rounding of the share ends the bisection" begin
    # Two `Float32` shares above one half are 6e-8 apart, so their distance does not fall to `tol`.
    X = cvar_panel(1; T = 60, rho = 0.98)
    alphas = [0.1, 0.1]
    c0 = cvars_of(X, alphas)
    B = c0 .* [1.05, 0.95]
    rule = TargetLineFallback(; tol = 1.0f-8)
    pr = prior(view_prior(B, alphas; dm_opt = Newton(; max_iters = 20),
                          on_infeasible = rule), X)
    shares = (cvars_of(X, alphas, pr.w) .- c0) ./ (B .- c0)
    @test isapprox(shares[1], shares[2]; atol = 1e-4)
    @test 0.1 < shares[1] < 1
end
@testset "The line goes through values below zero" begin
    # The base values are below zero and the targets are not, so a goal is below zero too.
    X = cvar_panel(1; rho = 0.98) .+ 0.02
    alphas = [0.5, 0.5]
    c0 = cvars_of(X, alphas)
    @test all(<(0), c0)
    B = [0.0, 0.005]
    for dm_opt in (Newton(), miss_search(1e-4))
        rule = TargetLineFallback(; tol = 1e-2)
        pr = prior(view_prior(B, alphas; dm_opt = dm_opt, on_infeasible = rule), X)
        shares = (cvars_of(X, alphas, pr.w) .- c0) ./ (B .- c0)
        @test isapprox(shares[1], shares[2]; atol = 5e-2)
        @test 0.5 < shares[1] < 0.8
    end
end
@testset "A search with a loose rule does not miss a view with no error" begin
    X = cvar_panel(6)
    alphas = [0.05, 0.05]
    B = cvars_of(X, alphas) .* [1.1, 0.95]
    loose = miss_search(1e-1)
    @test_throws r"misses a view by .* of the worst loss of its asset" prior(view_prior(B,
                                                                                        alphas;
                                                                                        dm_opt = loose),
                                                                             X)
    pr = prior(view_prior(B, alphas; dm_opt = loose,
                          on_infeasible = InfeasibleViewRefusal(; tol = 0.5)), X)
    @test 1e-4 < view_miss(pr.w, X, B, alphas) < 0.5
    # The root search of one view meets its view to the tolerance that the rule derives.
    root = ConditionalValueatRiskEntropyPooling()
    pr = prior(view_prior(B[1:1], alphas[1:1]; ds_opt = root), X[:, 1:1])
    @test view_miss(pr.w, X[:, 1:1], B[1:1], alphas[1:1]) <= PO.ep_search_tolerance(root, X)
    @test isapprox(pr.w, prior(view_prior(B[1:1], alphas[1:1]), X[:, 1:1]).w; rtol = 1e-5)
end
@testset "The tolerance of a search" begin
    # It is the sum of what the search leaves and of what the inner solve leaves. The inner solve
    # runs in `Float64` for returns of each precision.
    e, inner = eps(), sqrt(100 * eps())
    for F in (Float64, Float32)
        X = zeros(F, 100, 2)
        @test isapprox(PO.ep_search_tolerance(Newton(), X), sqrt(eps(F)) + inner)
        @test isapprox(PO.ep_search_tolerance(Newton(; tol = 1e-4), X), 1e-4 + inner)
        @test isapprox(PO.ep_search_tolerance(Newton(; tol = 1e-12), X), 1e-12 + inner)
        @test isapprox(PO.ep_search_tolerance(ConditionalValueatRiskEntropyPooling(), X),
                       inner)
        @test isapprox(PO.ep_search_tolerance(OptimEntropyPooling(), X), cbrt(e) + inner)
    end
end
@testset "The response of the tail masses is their derivative" begin
    X = cvar_panel(7)
    alphas = [0.05, 0.1]
    # The inner solve is tight, because the difference of two solves divides their errors by `h`.
    options = Optim.Options(; x_abstol = 1e-12, f_reltol = 1e-14, g_abstol = 1e-12,
                            outer_x_abstol = 1e-12, iterations = 10_000,
                            outer_iterations = 50)
    opt = OptimEntropyPooling(; args = (Optim.Fminbox(; mu0 = 1e-5), options))
    pb = search_problem(X, cvars_of(X, alphas) .* [1.15, 0.9], alphas; opt = opt)
    function finite_difference(pb, pt; h = 1e-5)
        H = -pb.cvv.X .> transpose(pt.etas)
        cols = map(eachindex(pt.etas)) do i
            up, down = copy(pt.etas), copy(pt.etas)
            up[i] += h
            down[i] -= h
            (transpose(H) * PO.ep_newton_point(pb, up).probs .-
             transpose(H) * PO.ep_newton_point(pb, down).probs) ./ 2h
        end
        return reduce(hcat, cols)
    end
    function moved_point(pb)
        base = PO.ep_posterior_tails(pb.cvv, pb.ord, pb.q)
        return PO.ep_newton_point(pb, 0.97 .* PO.ep_newton_start(pb, base...))
    end
    pt = moved_point(pb)
    mass, S, _ = PO.ep_tail_response(pb, pt)
    @test mass ≈ [sum(pt.probs[-pb.cvv.X[:, i] .> pt.etas[i]]) for i in 1:2]
    @test isapprox(S, finite_difference(pb, pt); rtol = 1e-3)
    # The first view raises its value and the second one lowers it.
    @test PO.ep_lowering_views(pb, pt) == [2]
    # The rows of the other views are in the response: an equality, an inequality that is
    # active, and one that is not.
    m = vec(mean(pb.cvv.X; dims = 1))
    A = permutedims(pb.cvv.X)
    PO.add_ep_constraint!(pb.epc, A[1:1, :] .^ 2, [mean(abs2, pb.cvv.X[:, 1]) * 1.05], :eq)
    PO.add_ep_constraint!(pb.epc, A, [m[1] - 0.02, 1.0], :ineq)
    pt = moved_point(pb)
    # The multiplier of an active inequality has the error of the barrier of the inner solve.
    @test isapprox(PO.ep_tail_response(pb, pt)[2], finite_difference(pb, pt); rtol = 1e-2)
end
@testset "The search compares what its solves minimise" begin
    # The fixed rows of an earlier stage cannot hold beside these views. The solve pays
    # `slack_pen` for each unit that they miss. A solution of a smaller divergence can miss them by
    # more. With the divergence alone, three starts gave a larger value than one start, 205 in
    # place of 160.
    rng = StableRNG(7)
    rho = 0.9 * rand(rng)
    f = randn(rng, 100)
    X = (sqrt(rho) .* f .+ sqrt(1 - rho) .* randn(rng, 100, 2)) .* 0.01
    alphas = [0.05, 0.1]
    B = cvars_of(X, alphas) .* (0.6 .+ 0.35 .* rand(rng, 2))
    m, s2 = vec(mean(X; dims = 1)), vec(var(X; dims = 1, corrected = false))
    rng = StableRNG(1007)
    v = s2 .* (0.5 .+ 0.7 .* rand(rng, 2))
    epc = Dict{Symbol, Tuple{PO.MatNum, PO.VecNum}}()
    PO.add_ep_constraint!(epc, permutedims((X .- transpose(m)) .^ 2), v, :eq)
    PO.add_ep_constraint!(epc, permutedims(X), m .+ sqrt.(s2) .* randn(rng, 2), :feq)
    values = map((1, 3)) do starts
        pb = search_problem(X, B, alphas; epc = copy(epc),
                            d_opt = Newton(; starts = starts))
        p = PO.ep_cvar_search!(pb.cvv.d_opt, pb.cvv, pb.epc, pb.w, pb.opt)
        lhs, rhs = epc[:feq]
        return divergence(pb, p) + pb.opt.slack_pen * sum(abs, lhs * (p ./ sum(p)) .- rhs)
    end
    @test values[2] <= values[1] * (1 + 1e-6)
    @test values[2] < 140
end
@testset "A Newton step stops inside the box of the candidates" begin
    # The first step of the search goes above the target of the second view, which is the upper
    # end of its candidate. The search takes a shorter step, and the views hold.
    X, alphas = cvar_panel(5; T = 60), [0.2, 0.5]
    B = cvars_of(X, alphas) .* [1.3, 0.55]
    pb = search_problem(X, B, alphas)
    pt = first_point(pb)
    @test any(pt.etas .+ PO.ep_newton_step(pb, pt) .>= pb.cvv.B)
    new, _ = PO.ep_newton_trial(pb, pt, 50)
    @test all(pb.lo .<= new.etas .< pb.cvv.B)
    pr = prior(view_prior(B, alphas), X)
    @test view_miss(pr.w, X, B, alphas) <= PO.ep_search_tolerance(Newton(), X)
end

@testset "`max_halvings` limits the shorter steps that go away from the views" begin
    # Each step of this set puts the posterior farther from the views than the start, so the
    # trial returns the point of the longest one.
    X, B, alphas = tilted_views(134)
    trials = map((0, 1, 3)) do k
        pb = search_problem(X, B, alphas; d_opt = Newton(; max_halvings = k))
        return PO.ep_newton_trial(pb, first_point(pb), 50)
    end
    @test last.(trials) == (1, 2, 4)
    @test allequal(new.etas for (new, _) in trials)
end
@testset "A dual whose minimiser is far from the start converges" begin
    # The rows hold at a posterior by construction. The solve takes more than 11 outer
    # iterations, so a limit of that size refuses rows that hold.
    rng = StableRNG(1258)
    X = randn(rng, 60, 6) .* 0.01
    p = exp.(6 .* randn(rng, 60))
    m = vec(transpose(X) * (p ./ sum(p)))
    epc = Dict{Symbol, Tuple{PO.MatNum, PO.VecNum}}()
    PO.add_ep_constraint!(epc, permutedims(X), m, :eq)
    q = PO.entropy_pooling(uniform_weights(X), epc, OptimEntropyPooling())
    @test isapprox(transpose(X) * q, m; atol = 1e-8)
    short = OptimEntropyPooling(;
                                args = (Optim.Fminbox(; mu0 = 1e-5),
                                        Optim.Options(; outer_iterations = 11)))
    @test_throws ErrorException PO.entropy_pooling(uniform_weights(X), epc, short)
end
@testset "Returns and weights of single precision" begin
    # The precision of the returns sets the tolerance, and the dual solve runs in the precision
    # of its start. In the precision of `Float32` weights, the rounding of the gradient is above
    # the stopping rule, and each inner solve failed. The search has few solves, so that it ends
    # soon when they all fail.
    X = Float32.(cvar_panel(1))
    alphas = [0.05, 0.05]
    ramp = pweights(Float32.(1:250) ./ sum(Float32.(1:250)))
    few = Newton(; max_iters = 10)
    for w in (nothing, pweights(fill(inv(250.0f0), 250)), ramp),
        alg in (ExpEntropyPooling(), LogEntropyPooling()), n in 1:2

        B = cvars_of(X, alphas, something(w, uniform_weights(X))) .* [1.1, 0.9]
        pr = prior(view_prior(B[1:n], alphas[1:n]; w = w, ds_opt = few, dm_opt = few,
                              opt = OptimEntropyPooling(; alg = alg)), X[:, 1:n])
        @test view_miss(pr.w, X[:, 1:n], B[1:n], alphas[1:n]) <=
              PO.ep_search_tolerance(few, X)
    end
    # The root search of one view reads a `Float64` residual at a `Float32` candidate.
    root = ConditionalValueatRiskEntropyPooling()
    B = cvars_of(X, alphas) .* [1.1, 0.9]
    pr = prior(view_prior(B[1:1], alphas[1:1]; ds_opt = root), X[:, 1:1])
    @test view_miss(pr.w, X[:, 1:1], B[1:1], alphas[1:1]) <= 1e-6
    # The descent of a view that lowers its value mixes the losses with the candidates.
    X = Float32.(cvar_panel(27; T = 60))
    B = cvars_of(X, alphas) .* [0.8, 0.9]
    pr = prior(view_prior(B, alphas), X)
    @test view_miss(pr.w, X, B, alphas) <= PO.ep_search_tolerance(Newton(), X)
end
@testset "The rows hold to the stopping rule under weights of single precision" begin
    # A stopping rule of 1e-12 is below the rounding of `Float32`, so a solve in that precision
    # fails under each form. The limits end such a solve soon.
    rng = StableRNG(3)
    X = randn(rng, 60, 3)
    p = exp.(randn(rng, 60))
    m = vec(transpose(X) * (p ./ sum(p)))
    epc = Dict{Symbol, Tuple{PO.MatNum, PO.VecNum}}()
    PO.add_ep_constraint!(epc, permutedims(X), m, :eq)
    w = pweights(fill(inv(60.0f0), 60))
    options = Optim.Options(; g_abstol = 1e-12, outer_g_abstol = 1e-12, iterations = 200,
                            outer_iterations = 10)
    for alg in (ExpEntropyPooling(), LogEntropyPooling())
        opt = OptimEntropyPooling(; alg = alg,
                                  args = (Optim.Fminbox(; mu0 = 1e-5), options))
        q = PO.entropy_pooling(w, epc, opt)
        @test isapprox(transpose(X) * q, m; atol = 1e-10)
        @test isapprox(sum(q), 1; atol = 1e-10)
    end
end
@testset "A variance view holds beside a correlation view" begin
    # The views on the correlations are rows that a slack relaxes. With one norm for the rows of
    # a block, the relaxed rows moved the variance views by up to 7 %.
    rng = StableRNG(1)
    X = (0.01 .* randn(rng, 300, 5) .+ 0.008 .* randn(rng, 300)) .* [1.0 0.6 1.4 0.1 0.8]
    s2 = vec(var(X; dims = 1))
    val = ["C == $(1.2 * s2[3])", "D == $(0.8 * s2[4])"]
    pe = MeucciEntropyPoolingPrior(;
                                   sets = UniverseSets(;
                                                       dict = Dict("nx" =>
                                                                       ["A", "B", "C", "D",
                                                                        "E"])),
                                   sigma_views = LinearConstraintEstimator(; val = val),
                                   rho_views = LinearConstraintEstimator(;
                                                                         val = ["(A, C) == 0.6",
                                                                                "(B, E) == 0.2"]))
    pr = prior(pe, X)
    m = vec(mean(X; dims = 1))
    moved = [LinearAlgebra.dot(pr.w, (X[:, i] .- m[i]) .^ 2) for i in 3:4]
    @test isapprox(moved, s2[3:4] .* [1.2, 0.8]; rtol = 1e-2)
    @test isapprox(moved[2], 0.8 * s2[4]; rtol = 1e-2)
end
@testset "A Newton step stays finite when two views are one" begin
    # Two equal columns make the system singular. The step then goes to the values at risk.
    X = cvar_panel(8; N = 1) * [1.0 1.0]
    alphas = [0.05, 0.05]
    pb = search_problem(X, cvars_of(X, alphas) .* 1.1, alphas)
    pt = first_point(pb)
    @test all(isfinite, PO.ep_newton_step(pb, pt))
    B = cvars_of(X, alphas) .* 1.1
    pr = prior(view_prior(B, alphas), X)
    @test view_miss(pr.w, X, B, alphas) <= PO.ep_search_tolerance(Newton(), X)
end
@testset "A dual value proves that no posterior meets the rows" begin
    # The mean of the first row is above its largest entry.
    A = permutedims([0.0 1.0; 1.0 0.0; 0.5 0.5])
    w = pweights([0.2, 0.3, 0.5])
    for alg in (ExpEntropyPooling(), LogEntropyPooling())
        opt = OptimEntropyPooling(; alg = alg)
        solve(rows...) = begin
            epc = Dict{Symbol, Tuple{PO.MatNum, PO.VecNum}}()
            for (key, lhs, rhs) in rows
                PO.add_ep_constraint!(epc, lhs, rhs, key)
            end
            PO.entropy_pooling(w, epc, opt)
        end
        msg = r"^Entropy pooling optimisation failed\. No posterior meets every view"
        @test_throws msg solve((:eq, A[1:1, :], [1.2]))
        @test_throws msg solve((:ineq, A[1:1, :], [-0.1]))
        # Each inequality can hold, and the two cannot hold together.
        @test_throws msg solve((:ineq, [A[1:1, :]; -A[1:1, :]], [0.3, -0.7]))
        # A row that a slack relaxes is no contradiction, and the target near the largest
        # entry of a row is none.
        p = solve((:eq, A[1:1, :], [0.4]), (:feq, A[2:2, :], [5.0]))
        @test isapprox(LinearAlgebra.dot(A[1, :], p), 0.4; atol = 1e-6)
        p = solve((:eq, A[1:1, :], [0.99]))
        @test isapprox(LinearAlgebra.dot(A[1, :], p), 0.99; atol = 1e-6)
    end
    # The proof needs a point of the box and a finite value.
    dual = PO.EntropyPoolingDual(A, [1.0, 2.0], [0.0 Inf; -Inf Inf], fill(eps(), 2),
                                 zeros(2), w, -log(0.2))
    @test_throws ErrorException PO.ep_refuse_unattainable_rows(3.0, [1.0, 1.0], dual)
    @test isnothing(PO.ep_refuse_unattainable_rows(1.0, [1.0, 1.0], dual))
    @test isnothing(PO.ep_refuse_unattainable_rows(3.0, [-1.0, 1.0], dual))
    @test isnothing(PO.ep_refuse_unattainable_rows(Inf, [1.0, 1.0], dual))
    # A value above the largest divergence by its own rounding is no proof.
    bound = maximum(-log.(w))
    @test isnothing(PO.ep_refuse_unattainable_rows(nextfloat(bound), [1.0, 1.0], dual))
end
# Views on four assets and on three sums of them, at the values of one posterior. The views agree,
# and the rows contradict each other by the rounding of `F` plus `gap`.
function agreeing_rows(F, seed, kind; T = 10, gap = 0.0)
    rng = StableRNG(seed)
    X = F.(randn(rng, 4, T))
    p = exp.(1.5 .* randn(rng, T))
    p ./= sum(p)
    S = F.(abs.(randn(rng, 3, 4))) * X
    m, ms = F.(X * p), F.(S * p .- gap)
    epc = Dict{Symbol, Tuple{PO.MatNum, PO.VecNum}}()
    if kind == :eq
        PO.add_ep_constraint!(epc, [X; S], [m; ms], :eq)
    else
        PO.add_ep_constraint!(epc, -X, -m, :ineq)
        PO.add_ep_constraint!(epc, S, ms, :ineq)
    end
    return epc
end
function row_miss(epc, p)
    return maximum(maximum(key == :eq ? abs.(A * p .- b) : max.(A * p .- b, 0))
                   for (key, (A, b)) in epc)
end
@testset "Views that agree hold when their rows are rounded" begin
    # Rows of `Float32` at 10 scenarios contradict each other by about 3e-8. The proof read that
    # as a contradiction of the views, and it refused about one set in four.
    msg = r"^Entropy pooling optimisation failed\. No posterior meets every view"
    for W in (Float64, Float32), kind in (:eq, :ineq)
        w = pweights(fill(inv(W(10)), 10))
        for seed in 1:20
            epc = agreeing_rows(Float32, seed, kind)
            @test row_miss(epc, PO.entropy_pooling(w, epc, OptimEntropyPooling())) < 1e-5
        end
        # A contradiction above the rounding is one of the views.
        epc = agreeing_rows(Float32, 1, kind; gap = 1e-3)
        @test_throws msg PO.entropy_pooling(w, epc, OptimEntropyPooling())
    end
    # The precision of the weights does not hide a contradiction of `Float64` rows. The slack of
    # the proof had the precision of the weights, and the solve gave a posterior.
    for W in (Float64, Float32)
        epc = agreeing_rows(Float64, 1, :eq; T = 1000, gap = 1e-5)
        @test_throws msg PO.entropy_pooling(pweights(fill(inv(W(1000)), 1000)), epc,
                                            OptimEntropyPooling())
    end
end
# An inner optimiser that raises `ex` after `n` solves.
struct RaisingEP{O, E} <: PO.AbstractEntropyPoolingOptimiser
    opt::O
    ex::E
    n::Int
    count::Base.RefValue{Int}
end
function PO.entropy_pooling(w::PO.VecNum, epc::AbstractDict, o::RaisingEP)
    o.count[] += 1
    if o.count[] > o.n
        throw(o.ex)
    end
    return PO.entropy_pooling(w, epc, o.opt)
end
@testset "An inequality that the other views hold at equality" begin
    # The multiplier of such a row is not unique, and the barrier of the box solver pushed it to
    # infinity. The solve then ran for seconds, or it missed the rows by up to 2 % of their norm
    # with no error.
    # These options are the default ones with a limit of time, and a solve that reaches it raises.
    limit = (Optim.Fminbox(; mu0 = 1e-5), Optim.Options(; time_limit = 5.0))
    stack(rows...) = permutedims(reduce(hcat, rows))
    solve(w, epc, alg) = PO.entropy_pooling(w, epc,
                                            OptimEntropyPooling(; alg, args = limit))
    function problem(ineq, eq)
        epc = Dict{Symbol, Tuple{PO.MatNum, PO.VecNum}}()
        PO.add_ep_constraint!(epc, ineq..., :ineq)
        isnothing(eq) || PO.add_ep_constraint!(epc, eq..., :eq)
        return epc
    end
    for T in (10, 60, 1000), seed in 1:4, alg in (ExpEntropyPooling(), LogEntropyPooling())
        rng = StableRNG(seed)
        a, b = 0.01 .* randn(rng, T), 0.02 .* randn(rng, T)
        v = a .^ 2
        p = exp.(0.5 .* randn(rng, T))
        p ./= sum(p)
        ma, mb, mv = map(x -> LinearAlgebra.dot(p, x), (a, b, v))
        w = pweights(fill(inv(T), T))
        for epc in (problem((stack(-(a + b), a + b), [-(ma + mb), ma + mb + 1e-4]),
                            (stack(a, b), [ma, mb])), problem((stack(-a, a), [-ma, ma]), nothing),
                    problem((stack(-a, -b, a + b), [-ma, -mb, ma + mb]), nothing),
                    problem((stack(-v), [-mv]), (stack(a, v), [ma, mv])))
            @test row_miss(epc, solve(w, epc, alg)) < 1e-7
        end
    end
    # The case that ran for 9 s. Its targets agree to the rounding of the sum alone.
    rng = StableRNG(1)
    f = randn(rng, 1000)
    X = (sqrt(0.6) .* f .+ sqrt(0.4) .* randn(rng, 1000, 2)) .* 0.01 .+ 0.0005
    s = vec(sum(X; dims = 2))
    epc = problem((stack(-s, s), [-0.0033, 0.0034]), (permutedims(X), [0.0012, 0.0021]))
    w = pweights(fill(1e-3, 1000))
    @test row_miss(epc, solve(w, epc, ExpEntropyPooling())) < 1e-9
    dual = PO.ep_dual_problem(w, epc, 1e3)
    @test isinf.(PO.ep_free_tight_rows(dual).wb[:, 1]) == [true, true, true, true, false]
    # The observations of zero prior probability do not count. The rows depend on each other over
    # the others alone, and the last asset is zero there.
    off = [s .+ [zeros(999); 1.0] [zeros(999); 1.0]]
    epc = problem((-permutedims(off), [-0.0033, 0.0]), (permutedims(X), [0.0012, 0.0021]))
    w0 = pweights([fill(inv(999), 999); 0.0])
    dual = PO.ep_free_tight_rows(PO.ep_dual_problem(w0, epc, 1e3))
    @test all(isinf, dual.wb[:, 1])
    @test row_miss(epc, solve(w0, epc, ExpEntropyPooling())) < 1e-7
    # A row that is not at its bound keeps its box, and rows with no dependence keep the problem.
    loose = problem((stack(-s, s), [-0.0032, 0.0034]), (permutedims(X), [0.0012, 0.0021]))
    dual = PO.ep_dual_problem(w, loose, 1e3)
    @test PO.ep_free_tight_rows(dual) === dual
    # The weights of two inequality rows that bring the third nearest to zero. The first solution
    # has a negative weight, so the function stops using that row.
    U = [1.0 0.9 -0.2; 0.0 0.5 -1.0]
    free = falses(3)
    d = PO.ep_nonnegative_combination(U, 3, free)
    @test all(>=(0), d) && d[3] == 1
    grid = [LinearAlgebra.norm(U * [x, y, 1.0]) for x in 0:0.01:2, y in 0:0.01:3]
    @test LinearAlgebra.norm(U * d) <= minimum(grid) + 1e-12
end
@testset "Only the failure of an inner solve is a failed candidate" begin
    X = cvar_panel(9)
    alphas = [0.05, 0.05]
    B = cvars_of(X, alphas) .* [1.1, 1.05]
    failing(ex, n) = RaisingEP(OptimEntropyPooling(), ex, n, Ref(0))
    solve(opt, rule) = begin
        pb = search_problem(X, B, alphas)
        PO.ep_cvar_posterior!(rule, pb.cvv, pb.epc, pb.w, opt)
    end
    @test_throws ArgumentError solve(failing(ArgumentError("x"), 1),
                                     InfeasibleViewRefusal())
    @test_throws ArgumentError solve(failing(ArgumentError("x"), 1), TargetLineFallback())
    @test_throws r"found no posterior" solve(failing(ErrorException("x"), 1),
                                             InfeasibleViewRefusal())
    # The first solve holds no searched view. Its failure raises under each rule.
    @test_throws ErrorException solve(failing(ErrorException("x"), 0), TargetLineFallback())
    # When every solve of a trial fails, it ends at the step that no longer moves a candidate.
    pt = first_point(search_problem(X, B, alphas))
    pb = search_problem(X, B, alphas; opt = failing(ErrorException("x"), 0))
    new, n = PO.ep_newton_trial(pb, pt, 1000)
    @test isnothing(new)
    @test 1 < n < 1000
    # A target at the lowest loss leaves no candidate.
    pb = search_problem(X, B, alphas)
    cvv = PO.ConditionalValueatRiskViewSearch(pb.cvv.X, pb.lo, alphas, Newton(), nothing,
                                              pb.cvv.scale, pb.cvv.names)
    @test_throws r"in 0 entropy pooling solves from 0 starts" PO.ep_cvar_search!(Newton(),
                                                                                 cvv,
                                                                                 pb.epc,
                                                                                 pb.w,
                                                                                 pb.opt)
    @test_throws DomainError PO.ep_cvar_rows!(pb.epc, pb.cvv, pb.lo, pb.lo .- 1)
end
@testset "The search and the rules validate their fields" begin
    for kw in ((; tol = 0.0), (; tol = -1.0), (; tol = Inf), (; max_iters = 0),
               (; start_iters = 0), (; starts = 0), (; max_halvings = -1), (; neighbours = -1))
        @test_throws DomainError Newton(; kw...)
    end
    for rule in (InfeasibleViewRefusal, TargetLineFallback)
        @test isnothing(rule().tol)
        @test_throws DomainError rule(; tol = 0.0)
        @test_throws DomainError rule(; tol = Inf)
    end
    @test MeucciEntropyPoolingPrior().on_infeasible == InfeasibleViewRefusal()
end
