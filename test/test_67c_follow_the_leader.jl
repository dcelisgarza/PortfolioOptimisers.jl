#=
The third algorithm set of the online portfolio selection family (issue #1178 on map #1148):
`FollowTheLeader` over a Sample Selector, the seven selectors, the block of the head's set that
a re-solve and each member of its fallback chain take (ADR 0164), `FollowTheLeadingHistory`,
`RankOneCovariance` with the `ShortTermLossControlPortfolio` constructor, and the
pattern-matching and risk-aversion aggregations as configurations.

Parity: follow the leader equals a walk-forward at `test_size = 1` over `MeanRisk` under
`LogarithmicReturn` with an expanding window, fold for fold; the selectors are checked
against their papers' definitions on hand fixtures; the four tests ADR 0164 owes are here; the
log-optimal programme is written by hand as an exponential cone per row, which pins the
exp-concave leader of Hazan and Kale at its value against the mean log return, and the corner
leader the solver-free fixed point stops short of at its default budget.
=#
using Test, PortfolioOptimisers, StableRNGs, LinearAlgebra, Statistics, Dates, Clarabel,
      HiGHS, Pajarito, JuMP
# A custom objective term that costs the weight of the first asset. On a set it tests the
# leader re-solve of the set's `cobj` (#2032).
struct FirstCosts <: PortfolioOptimisers.AbstractCustomJuMPObjective
    c::Float64
end
function PortfolioOptimisers.add_custom_objective_term!(model::JuMP.Model, ::Any,
                                                        t::FirstCosts, ::Any, ::Any)
    w = PortfolioOptimisers.get_w(model)
    PortfolioOptimisers.add_to_objective_penalty!(model,
                                                  JuMP.@expression(model, t.c * w[1]))
    return nothing
end
@testset "Online portfolio selection: the third set" begin
    po = PortfolioOptimisers
    OPS = po.OnlinePortfolioSelection
    rows(r, i) = po.port_opt_view(r, i, :)
    resolve(set, N) = po.resolve_allocation_set(set, N, false, Float64)

    slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                 settings = Dict("verbose" => false, "tol_gap_abs" => 1e-12,
                                 "tol_gap_rel" => 1e-12, "tol_feas" => 1e-12,
                                 "max_iter" => 500),
                 check_sol = (; allow_local = true, allow_almost = true))
    mip = Solver(; name = :mip,
                 solver = optimizer_with_attributes(Pajarito.Optimizer, "verbose" => false,
                                                    "oa_solver" =>
                                                        optimizer_with_attributes(HiGHS.Optimizer,
                                                                                  MOI.Silent() =>
                                                                                      true),
                                                    "conic_solver" =>
                                                        optimizer_with_attributes(Clarabel.Optimizer,
                                                                                  "verbose" =>
                                                                                      false)),
                 check_sol = (; allow_local = true, allow_almost = true))
    logopt(; kw...) = MeanRisk(; obj = MaximumReturn(),
                               opt = JuMPOptimiser(; pe = EmpiricalPrior(), slv = slv,
                                                   ret = LogarithmicReturn(), kw...))
    log_wealth(w, X) = sum(log.(X * w))

    rng = StableRNG(11)
    T, N = 40, 4
    R = 0.02 .* randn(rng, T, N)
    X = 1 .+ R
    nx = ["A", "B", "C", "D"]
    ts = Date(2020, 1, 1) .+ Day.(0:(T - 1))
    rd = ReturnsResult(; nx = nx, X = R, ts = ts)

    @testset "Sample Selectors on a hand fixture" begin
        @test_throws DomainError LastRows(; window = 0)
        @test_throws DomainError HistogramMatch(; window = 0)
        @test_throws ArgumentError HistogramMatch(; edges = [1, 1])
        @test_throws ArgumentError HistogramMatch(; edges = [2, 1])
        @test_throws Exception HistogramMatch(; edges = Float64[])
        @test_throws DomainError KernelMatch(; radius = 0)
        @test_throws DomainError KernelMatch(; radius = Inf)
        @test_throws DomainError NearestNeighbourMatch(; neighbours = 0)
        @test_throws DomainError NearestNeighbourMatch(; neighbours = 1.0)
        @test_throws DomainError CorrelationMatch(; rho = 1.5)
        @test_throws DomainError ClusterMatch(; window = 0)
        # The cle reads the windows of the selector, in the frame of the step, so it
        # is an inner reader and states no source (ADR 0211, decisions 3 and 7).
        @test_throws ArgumentError ClusterMatch(;
                                                cle = ClustersEstimator(;
                                                                        x_src = ExcessSource()))
        @test isnothing(po.rows_needed(Prefix()))
        @test po.rows_needed(LastRows(; window = 7)) == 7
        @test isnothing(po.rows_needed(CorrelationMatch()))
        # Six rows of two assets: the two-row windows before rows 3, 4, 5 and 6 are
        # "up, up", "up, down", "down, up" and "up, up" in asset 1, and the latest window
        # (rows 5 and 6) is "up, up" as well.
        H = [1.1 0.9; 1.2 1.0; 1.1 1.1; 0.8 1.1; 1.3 0.9; 1.2 1.1]
        @test po.select_rows(Prefix(), H) == 1:6
        @test po.select_rows(LastRows(; window = 4), H) == 3:6
        @test po.select_rows(LastRows(; window = 10), H) == 1:6
        # No candidate until window + 1 rows exist.
        @test isempty(po.select_rows(HistogramMatch(; window = 2), H[1:2, :]))
        @test isempty(po.select_rows(CorrelationMatch(; window = 2), H[1:2, :]))
        # The window compared for row i is the two rows before it, and the latest window
        # is the last two rows; the two never coincide. The histogram cell at edges = [1]
        # is the direction of every entry: the window before row 3 (rows 1, 2) is up-up in
        # asset 1 and down-flat in asset 2, as the latest (rows 5, 6) is; the window before
        # row 6 (rows 4, 5) is down-up and up-down. Row 3 alone shares the cell.
        hm = HistogramMatch(; window = 2)
        cell(v) = po.histogram_cell([1], v)
        @test cell(vec(H[1:2, :])) == cell(vec(H[5:6, :]))
        @test cell(vec(H[4:5, :])) != cell(vec(H[5:6, :]))
        @test po.select_rows(hm, H) == [3]
        # A finer partition separates rows 1-2 from 5-6 at 1.15.
        @test isempty(po.select_rows(HistogramMatch(; window = 2, edges = [1, 1.15]), H))
        # A history whose first window recurs at the end matches itself: rows 7 and 8
        # repeat rows 1 and 2, so the window before row 3 is the latest window.
        H8 = vcat(H, H[1:2, :])
        @test po.select_rows(hm, H8) == [3, 7]
        @test po.select_rows(HistogramMatch(; window = 2, edges = [1, 1.15]), H8) == [3]
        # The kernel: distances of the candidate windows from the latest one.
        latest = vec(H[5:6, :])
        d = [norm(vec(H[(i - 2):(i - 1), :]) - latest) for i in 3:6]
        @test po.select_rows(KernelMatch(; window = 2, radius = 0.3), H) == (3:6)[d .<= 0.3]
        @test isempty(po.select_rows(KernelMatch(; window = 2, radius = 1e-9), H))
        @test po.select_rows(KernelMatch(; window = 2, radius = 1e-9), H8) == [3]
        # Nearest neighbours by count and by fraction, the fraction floored.
        order = sortperm(d)
        @test po.select_rows(NearestNeighbourMatch(; window = 2, neighbours = 2), H) ==
              sort((3:6)[order[1:2]])
        @test po.select_rows(NearestNeighbourMatch(; window = 2, neighbours = 10), H) == 3:6
        @test po.select_rows(NearestNeighbourMatch(; window = 2, neighbours = 0.5), H) ==
              sort((3:6)[order[1:2]])
        @test isempty(po.select_rows(NearestNeighbourMatch(; window = 2, neighbours = 0.2),
                                     H))
        # The floor is exact: 0.29 * 100 is 28.999999999999996.
        @test all(k -> po.neighbour_count(FractionOf(k / 100), 100) == k, 1:100)
        # The mode of the fraction rounds 0.8 and 1.2 of the four candidates. A fraction that
        # rounds to zero gives the empty sample (#3018).
        for (r, a, b) in ((nothing, 0, 1), (RoundDown, 0, 1), (RoundNearest, 1, 1),
                          (RoundNearestTiesUp, 1, 1), (RoundUp, 1, 2))
            nn(f) = NearestNeighbourMatch(; window = 2,
                                          neighbours = FractionOf(f; rounding = r))
            @test po.select_rows(nn(0.2), H) == sort((3:6)[order[1:a]])
            @test po.select_rows(nn(0.3), H) == sort((3:6)[order[1:b]])
            @test po.neighbour_count(FractionOf(0.5; rounding = r), 0) == 0
        end
        # Correlation of the concatenated windows; the recurring window correlates with
        # the latest at one, so a threshold near one keeps row 3 of H8 alone.
        c = [cor(vec(H[(i - 2):(i - 1), :]), latest) for i in 3:6]
        @test cor(vec(H8[1:2, :]), vec(H8[7:8, :])) ≈ 1
        @test po.select_rows(CorrelationMatch(; window = 2, rho = 0.999), H8) == [3]
        @test isempty(po.select_rows(CorrelationMatch(; window = 2, rho = 0.999), H))
        @test po.select_rows(CorrelationMatch(; window = 2, rho = 0.1), H) ==
              (3:6)[c .>= 0.1]
        @test po.select_rows(CorrelationMatch(; window = 2, rho = -1), H) == 3:6
        # A constant window has no correlation, and CORN sets it to zero: it matches at a
        # threshold of zero or less, and at no positive threshold.
        Hc = copy(H)
        Hc[1:2, :] .= 1
        @test isnan(cor(vec(Hc[1:2, :]), vec(Hc[5:6, :])))
        @test 3 in po.select_rows(CorrelationMatch(; window = 2, rho = -1), Hc)
        @test 3 in po.select_rows(CorrelationMatch(; window = 2, rho = 0), Hc)
        @test !(3 in po.select_rows(CorrelationMatch(; window = 2, rho = 0.1), Hc))
        # Clusters: fewer than two candidates is the empty selection; on a fixture of
        # two clear regimes the latest window's cluster is its own regime.
        @test isempty(po.select_rows(ClusterMatch(; window = 2), H[1:3, :]))
        up = [1.1 1.1; 1.2 1.1]
        dn = [0.9 0.9; 0.8 0.9]
        G = vcat(up, dn, up, dn, up, dn, up)
        cm = ClusterMatch(; window = 2,
                          cle = ClustersEstimator(; alg = KMeansAlgorithm(; seed = 1),
                                                  onc = OptimalNumberClusters(; max_k = 2)))
        sel = po.select_rows(cm, G)
        @test !isempty(sel)
        @test 3 in sel || 7 in sel
    end

    @testset "Follow the leader over the solver-free optimiser" begin
        ftl = OPS(; rule = FollowTheLeader())
        @test FollowTheLeader().gamma == 0
        @test_throws DomainError FollowTheLeader(; gamma = 1.5)
        @test isnothing(po.rows_needed(FollowTheLeader()))
        @test po.rows_needed(FollowTheLeader(; sel = LastRows(; window = 5))) == 5
        # The Causal Pass after rows 1:t is the best constant rebalanced portfolio of
        # those rows, at every t, and the fold on one row is the leader of one row.
        for t in (1, 2, 5, 20, T)
            @test isapprox(optimise(ftl, rows(rd, 1:t)).w,
                           optimise(BestConstantRebalancedPortfolio(), rows(rd, 1:t)).w;
                           atol = 1e-14)
        end
        # The variable rebalanced portfolio: the last W rows, the window filling first.
        vrp = OPS(; rule = FollowTheLeader(; sel = LastRows(; window = 6)))
        @test isapprox(optimise(vrp, rows(rd, 1:3)).w,
                       optimise(BestConstantRebalancedPortfolio(), rows(rd, 1:3)).w;
                       atol = 1e-14)
        @test isapprox(optimise(vrp, rows(rd, 1:20)).w,
                       optimise(BestConstantRebalancedPortfolio(), rows(rd, 15:20)).w;
                       atol = 1e-14)
        # The batch–online identity, at test_size 1 and in a block.
        o = po.partial_fit!(vrp, rows(rd, 1:8))
        o = po.partial_fit!(o, rows(rd, 9:13))
        @test optimise(o).w == optimise(vrp, rows(rd, 1:13)).w
        @test po.observation_count(o) == 13
        # An empty selection answers the uniform portfolio: no pattern matches yet.
        pm = OPS(; rule = FollowTheLeader(; sel = CorrelationMatch(; window = 3)))
        @test optimise(pm, rows(rd, 1:3)).w == fill(0.25, 4)
        # ... projected onto the set in the rule's geometry under a cap.
        pmc = OPS(; rule = FollowTheLeader(; sel = CorrelationMatch(; window = 3)),
                  set = BoundedAllocationSet(; wb = WeightBounds(0, 0.2)))
        @test_throws ArgumentError optimise(pmc, rows(rd, 1:3))
        pmc = OPS(; rule = FollowTheLeader(; sel = CorrelationMatch(; window = 3)),
                  set = BoundedAllocationSet(; wb = WeightBounds(0.1, 0.4)))
        @test optimise(pmc, rows(rd, 1:3)).w == fill(0.25, 4)
        # The damping: the mix of the leader and the held allocation, unprojected on the
        # bounded set.
        wscrp = OPS(; rule = FollowTheLeader(; gamma = 0.3))
        w1 = optimise(ftl, rows(rd, 1:1)).w
        w2 = optimise(wscrp, rows(rd, 1:1)).w
        @test w2 ≈ 0.7 .* w1 .+ 0.3 .* fill(0.25, 4)
        # A bounded set goes into the fixed point's wb: the repaired fixed point.
        cap = OPS(; rule = FollowTheLeader(),
                  set = BoundedAllocationSet(; wb = WeightBounds(0, 0.5)))
        @test isapprox(optimise(cap, rd).w,
                       optimise(BestConstantRebalancedPortfolio(;
                                                                wb = WeightBounds(0, 0.5)),
                                rd).w; atol = 1e-14)
        @test maximum(optimise(cap, rd).w) <= 0.5 + 1e-12
        # A programme set is refused by name on the solver-free leader, and through a
        # mixture and a leading history over it.
        pset = ProgrammeAllocationSet(; slv = slv)
        @test_throws ArgumentError OPS(; rule = FollowTheLeader(), set = pset)
        @test_throws ArgumentError OPS(;
                                       rule = ExpertMixture(;
                                                            experts = [FollowTheLeader()]),
                                       set = pset)
        @test_throws ArgumentError OPS(;
                                       rule = FollowTheLeadingHistory(;
                                                                      rule = FollowTheLeader()),
                                       set = pset)
        # Views slice the held optimiser.
        v = po.port_opt_view(OPS(; rule = FollowTheLeader(; opt = logopt())), [1, 2])
        @test v.rule.sel === Prefix()
        # The mode stays through a view and an online step, and the online step equals the
        # batch fit (#3018).
        sel = NearestNeighbourMatch(; window = 1,
                                    neighbours = FractionOf(0.3; rounding = RoundUp))
        nn = OPS(; rule = FollowTheLeader(; sel = sel))
        @test po.port_opt_view(nn, [1, 2]).rule.sel === sel
        o = po.partial_fit!(po.partial_fit!(nn, rows(rd, 1:5)), rows(rd, 6:9))
        @test o.rule.sel === sel
        @test optimise(o).w ≈ optimise(nn, rows(rd, 1:9)).w
        # The buffer holds returns; the selector reads relatives.
        st = po.partial_fit!(ftl, rows(rd, 1:5)).cache
        @test po.sample_buffer(st.X.X) == R[1:5, :]
    end

    @testset "Follow the leader over a JuMP head equals the walk-forward" begin
        ftl = OPS(; rule = FollowTheLeader(; opt = logopt()))
        k = 5
        cv = IndexWalkForward(k, 1; expand_train = true)
        pred = cross_val_predict(logopt(), rd, cv)
        for i in 1:4
            @test isapprox(pred.pred[i].res.w, optimise(ftl, rows(rd, 1:(k + i - 1))).w;
                           atol = 1e-6)
        end
        # ... and the head under the online step walks the same folds.
        cvo = OnlineIndexWalkForward(k, 1)
        predo = cross_val_predict(ftl, rd, cvo)
        for i in 1:4
            @test isapprox(predo.pred[i].res.w, pred.pred[i].res.w; atol = 1e-6)
        end
        # The solver-free and the solved leader agree to the solver's tolerance on an
        # interior fixture: two assets alternating 1.4 and 0.75 in anti-phase, with noise.
        rngi = StableRNG(2150)
        Ti = 30
        Xi = hcat(ifelse.(isodd.(1:Ti), 1.4, 0.75), ifelse.(isodd.(1:Ti), 0.75, 1.4),
                  ones(Ti), ones(Ti)) .* (1 .+ 0.01 .* randn(rngi, Ti, 4))
        rdi = ReturnsResult(; nx = nx, X = Xi .- 1)
        wi = optimise(ftl, rdi).w
        @test all(wi[1:2] .> 0.2)
        @test isapprox(wi, optimise(OPS(; rule = FollowTheLeader()), rdi).w; atol = 1e-6)
        # A head that fits a covariance needs two rows: one row is the uniform portfolio.
        @test po.leader_min_rows(logopt()) == 2
        @test po.leader_min_rows(BestConstantRebalancedPortfolio()) == 1
        @test optimise(ftl, rows(rd, 1:1)).w == fill(0.25, 4)
        @test !(optimise(ftl, rows(rd, 1:2)).w == fill(0.25, 4))
        # The names the head pins reach the carrier: a set on the held optimiser by name.
        named = OPS(;
                    rule = FollowTheLeader(;
                                           opt = logopt(;
                                                        wb = WeightBoundsEstimator(;
                                                                                   ub = Dict("A" =>
                                                                                                 0.1)),
                                                        sets = UniverseSets(;
                                                                            dict = Dict("nx" =>
                                                                                            nx)))))
        @test optimise(named, rd).w[1] <= 0.1 + 1e-8
        # The log-optimal programme by hand, an exponential cone per row, with an optional
        # squared penalty on the weights against the SUM of the logs.
        function hand_logopt(Xr; l2 = 0.0)
            m = JuMP.Model(Clarabel.Optimizer)
            JuMP.set_silent(m)
            JuMP.set_optimizer_attribute(m, "tol_gap_abs", 1e-12)
            JuMP.set_optimizer_attribute(m, "tol_gap_rel", 1e-12)
            JuMP.set_optimizer_attribute(m, "tol_feas", 1e-12)
            n, d = size(Xr)
            JuMP.@variable(m, 0 <= b[1:d] <= 1)
            JuMP.@variable(m, u[1:n])
            JuMP.@constraint(m, sum(b) == 1)
            for i in 1:n
                JuMP.@constraint(m, [u[i], 1.0, dot(Xr[i, :], b)] in MOI.ExponentialCone())
            end
            JuMP.@objective(m, Max, sum(u) - l2 * dot(b, b))
            JuMP.optimize!(m)
            return JuMP.value.(b)
        end
        # The exp-concave leader of Hazan and Kale: the paper's ½‖w‖² against the sum of the
        # logs is 1 / (2n) against their mean, so the squared regularisation at that value is
        # the leader on n rows, and the same value is not it on another n.
        for t in (10, 25)
            hk = hand_logopt(X[1:t, :]; l2 = 0.5)
            ec = FollowTheLeader(;
                                 opt = logopt(;
                                              l2 = L2Regularisation(; val = 0.5 / t,
                                                                    formulation = QuadraticRiskExpression())))
            @test isapprox(optimise(OPS(; rule = ec), rows(rd, 1:t)).w, hk; atol = 1e-6)
            fixed = FollowTheLeader(;
                                    opt = logopt(;
                                                 l2 = L2Regularisation(; val = 0.5,
                                                                       formulation = QuadraticRiskExpression())))
            @test !isapprox(optimise(OPS(; rule = fixed), rows(rd, 1:t)).w, hk; atol = 1e-2)
        end
        # A leader on a corner: the solved form is exact, and the solver-free default's fixed
        # point stops short of it at its budget, where a larger `max_iters` closes the gap. Row 30
        # of the fixture drops two assets.
        w30 = hand_logopt(X[1:30, :])
        @test count(<(1e-6), w30) == 2
        @test isapprox(optimise(ftl, rows(rd, 1:30)).w, w30; atol = 1e-6)
        wfp = @test_logs (:warn, r"stopped at `max_iters = 20000`") match_mode = :any optimise(OPS(;
                                                                                                   rule = FollowTheLeader()),
                                                                                               rows(rd,
                                                                                                    1:30)).w
        @test maximum(abs.(wfp .- w30)) > 1e-2
        # The warning keys its `maxlog = 1` on `max_iters` (#1690), so a second leader at the
        # same budget does not warn again, and a leader at another budget does.
        short_logs, _ = Test.collect_test_logs() do
            optimise(OPS(; rule = FollowTheLeader()), rows(rd, 1:30))
            optimise(OPS(; rule = FollowTheLeader()), rows(rd, 1:30))
            return optimise(OPS(;
                                rule = FollowTheLeader(;
                                                       opt = BestConstantRebalancedPortfolio(;
                                                                                             max_iters = 10))),
                            rows(rd, 1:30))
        end
        @test [match(r"max_iters = (\d+)", string(l.message))[1]
               for l in short_logs if occursin("solver-free leader", string(l.message))] ==
              ["20000", "10"]
        # The flag is the certificate's: at the budget it reads `false`, and the certificate
        # bounds the shortfall of the log wealth from the leader's.
        r30 = optimise(BestConstantRebalancedPortfolio(), rows(rd, 1:30))
        @test !r30.retcode.res.converged
        @test log_wealth(w30, X[1:30, :]) - log_wealth(r30.w, X[1:30, :]) <=
              r30.retcode.res.gap
        # Under a budget that lets the certificate meet `tol`, the weights reach the leader.
        long = BestConstantRebalancedPortfolio(; max_iters = 10_000_000)
        rl = optimise(long, rows(rd, 1:30))
        @test rl.retcode.res.converged
        @test isapprox(rl.w, w30; atol = 1e-8)
        # The numbers the docstring of FollowTheLeader states for this fixture.
        @test 0.06 < maximum(abs.(wfp .- w30)) < 0.07
        @test 6e-5 < log_wealth(w30, X[1:30, :]) - log_wealth(wfp, X[1:30, :]) < 6.5e-5
        @test 1.4e6 < rl.retcode.res.iterations < 1.5e6
        @test rl.retcode.res.gap <= 1e-12
        @test maximum(abs.(rl.w .- w30)) < 2e-9
        @test isapprox(optimise(OPS(; rule = FollowTheLeader(; opt = long)),
                                rows(rd, 1:30)).w, w30; atol = 1e-8)
    end

    @testset "The held budgets meet the head's budget of one (#2034)" begin
        # The re-solve sets the held budget to one, so the leader's model holds the head's row
        # `sum(w) == k` (#2047). A held budget that excludes one held every step at
        # `dc3d282e50`, when the row stood beside the held optimiser's rows.
        ftl(; kw...) = FollowTheLeader(; opt = logopt(; kw...))
        ls = WeightBounds(; lb = -1.0, ub = 1.0)
        w0 = fill(1 / N, N)
        @test_throws DomainError ftl(; bgt = 0.5)
        @test_throws "owns the budget of one" ftl(; bgt = 0.5)
        @test_throws DomainError ftl(; bgt = BudgetRange(; lb = 1.1, ub = 1.2))
        @test_throws DomainError ftl(; bgt = BudgetRange(; lb = nothing, ub = 0.9))
        # A cost estimator is refused in every form: with the head's row its cost is a band
        # about its reference, which the wealth recursion never pays.
        @test_throws ArgumentError ftl(; bgt = BudgetCosts(; bgt = 1.0, w = w0))
        @test_throws "AbstractBudgetCostEstimator" ftl(;
                                                       bgt = BudgetMarketImpact(;
                                                                                bgt = BudgetRange(;
                                                                                                  lb = 0.9,
                                                                                                  ub = 1.1),
                                                                                w = w0))
        # Each entry and the explicit default of a schedule meet the same rules.
        @test_throws DomainError ftl(; bgt = TimeDependent([1.0, 0.5]))
        @test_throws DomainError ftl(; bgt = TimeDependent([1.0, 1.0]; default = 0.5))
        @test_throws ArgumentError ftl(; bgt = TimeDependent([1.0, BudgetCosts(; w = w0)]))
        # The gross budget meets a net budget of one, as on a programme set.
        @test_throws ArgumentError ftl(; bgt = nothing, gbgt = 0.8, wb = ls)
        @test_throws ArgumentError ftl(; bgt = nothing, gbgt = TimeDependent([1.2, 0.8]),
                                       wb = ls)
        @test_throws "over-determined" ftl(; bgt = nothing, sbgt = 0.1, gbgt = 1.5, wb = ls)
        # The net budget check is a value check: its no-op method takes the set that reaches
        # it, `nothing` and an Unresolved Value, and any other type is a `MethodError` (#2108).
        @test isnothing(po.assert_net_budget_admits_one(nothing))
        @test isnothing(po.assert_net_budget_admits_one(TimeDependent([1.0, 1.0])))
        @test_throws MethodError po.assert_net_budget_admits_one("one")
        # A budget that holds one, a function schedule and the solver-free leader pass.
        for kw in
            ((; bgt = 1), (; bgt = nothing), (; bgt = BudgetRange(; lb = 0.8, ub = 1.2)),
             (; bgt = BudgetRange(; lb = nothing, ub = 1.5)),
             (; bgt = TimeDependent(ctx -> 0.5)), (; bgt = TimeDependent([1.0, nothing])),
             (; bgt = nothing, gbgt = 1.2, wb = ls),
             (; bgt = nothing, sbgt = BudgetRange(; lb = 0.0, ub = 0.2), gbgt = 1.5,
              wb = ls))
            @test isa(ftl(; kw...), FollowTheLeader)
        end
        @test isa(FollowTheLeader(), FollowTheLeader)
        # A view rebuilds the rule through its constructor and keeps an admitted budget.
        @test po.port_opt_view(ftl(; bgt = nothing), [1, 2]).opt.opt.bgt === nothing
        # The budgets that hold one solve on every step and play a leader that sums to one,
        # the leader of the default budget.
        r1 = optimise(OPS(; rule = ftl()), rows(rd, 1:10))
        for kw in ((; bgt = nothing), (; bgt = BudgetRange(; lb = 0.8, ub = 1.2)))
            r = optimise(OPS(; rule = ftl(; kw...)), rows(rd, 1:10))
            @test !isa(r.retcode.res, po.HeldStep)
            @test isapprox(sum(r.w), 1; atol = 1e-8)
            @test isapprox(r.w, r1.w; atol = 1e-6)
        end
    end

    @testset "The re-solve passes the set as a second block (#2047)" begin
        lead(; fb = nothing, kw...) = MeanRisk(; obj = MaximumReturn(),
                                               opt = JuMPOptimiser(; pe = EmpiricalPrior(),
                                                                   slv = slv,
                                                                   ret = LogarithmicReturn(),
                                                                   kw...), fb = fb)
        bcrp = BestConstantRebalancedPortfolio
        w0 = fill(1 / N, N)
        rdv = rows(rd, 1:10)
        # Each member of the fallback chain has the kind of the held estimator, and a JuMP
        # member meets the budget rules of the held estimator.
        @test isa(FollowTheLeader(; opt = lead(; fb = lead(; bgt = nothing))),
                  FollowTheLeader)
        @test isa(FollowTheLeader(; opt = bcrp(; fb = bcrp())), FollowTheLeader)
        @test_throws ArgumentError FollowTheLeader(; opt = lead(; fb = EqualWeighted()))
        @test_throws "a `BestConstantRebalancedPortfolio` after a `MeanRisk`" FollowTheLeader(;
                                                                                              opt = lead(;
                                                                                                         fb = bcrp()))
        @test_throws ArgumentError FollowTheLeader(; opt = bcrp(; fb = lead()))
        @test_throws "precomputed result" FollowTheLeader(;
                                                          opt = lead(;
                                                                     fb = optimise(lead(),
                                                                                   rdv)))
        @test_throws DomainError FollowTheLeader(; opt = lead(; fb = lead(; bgt = 0.5)))
        @test_throws DomainError FollowTheLeader(;
                                                 opt = lead(;
                                                            fb = lead(;
                                                                      fb = lead(;
                                                                                bgt = BudgetRange(;
                                                                                                  lb = 1.1,
                                                                                                  ub = 1.2)))))
        # The chain takes the budget of one on each JuMP member, and the bounds of a bounded
        # set on each solver-free member.
        bset = resolve(BoundedAllocationSet(; wb = WeightBounds(0, 0.4)), N)
        ch = po.leader_chain(lead(; bgt = nothing, fb = lead(; bgt = nothing)), bset, 1.0)
        @test ch.opt.bgt == 1 && ch.fb.opt.bgt == 1 && isnothing(ch.fb.fb)
        bc = po.leader_chain(bcrp(; fb = bcrp()), bset, 1.0)
        @test bc.wb.ub == bset.wb.ub && bc.fb.wb.ub == bset.wb.ub && isnothing(bc.fb.fb)
        # The entry of a bounded set is a programme set whose block holds its bounds alone,
        # so it fits no prior. A programme set takes the book of the step through `factory`.
        e = po.leader_block(bset, lead(), w0, rdv)
        @test isa(e[1], ProgrammeAllocationSet) && e[1].wb.ub == bset.wb.ub && e[2] === rdv
        @test isnothing(po.allocation_set_prior(e[1], rdv))
        tset = resolve(ProgrammeAllocationSet(; slv = slv,
                                              tn = Turnover(; w = zeros(N), val = 0.2)), N)
        ep = po.leader_block(tset, lead(), w0, rdv)
        @test ep[1].tn.w == w0 && ep[2] === rdv
        # The leader's model holds the block of the set under `blk_2_` and the budget of one
        # in the row of the leader. The block of the set carries no budget row.
        res = optimise(po.leader_chain(lead(; bgt = nothing), bset, 1.0), rdv;
                       blocks = (e,))
        @test haskey(res.model, :blk_2_w_ub) && haskey(res.model, :bgt)
        @test !haskey(res.model, :blk_2_bgt) && !haskey(res.model, :aset_bgt)
        @test maximum(res.w) <= 0.4 + 1e-8 && isapprox(sum(res.w), 1; atol = 1e-8)
        @test maximum(optimise(lead(; bgt = nothing), rdv).w) > 0.4 + 1e-3
    end

    @testset "A fallback leader solves on the head's set (#2035)" begin
        # The held optimiser stops at `max_iter = 0`, so its fallback is the leader. At
        # `dc3d282e50` the fallback solved without the set, and the leader put the budget on
        # one asset, 0.9999999937 against the cap of 0.2. The set now reaches each member of
        # the chain as a block of the entry (#2045, #2047).
        rngf = StableRNG(424242)
        Tf, Nf = 80, 8
        Ff = randn(rngf, Tf, 2)
        Rf = (Ff * randn(rngf, 2, Nf) .+ randn(rngf, Tf, Nf)) ./ 100 .+ 0.0005
        rdf = ReturnsResult(; nx = string.('a':'h'), X = Rf)
        bad = Solver(; name = :bad, solver = Clarabel.Optimizer,
                     settings = Dict("verbose" => false, "max_iter" => 0))
        cap = ProgrammeAllocationSet(; slv = slv, wb = WeightBounds(; lb = 0.0, ub = 0.2))
        lead(s; fb = nothing) = MeanRisk(; obj = MaximumReturn(),
                                         opt = JuMPOptimiser(; slv = s), fb = fb)
        free = optimise(OPS(; rule = FollowTheLeader(; opt = lead(slv))), rdf).w
        ok = optimise(OPS(; rule = FollowTheLeader(; opt = lead(slv)), set = cap), rdf).w
        fb = optimise(OPS(; rule = FollowTheLeader(; opt = lead(bad; fb = lead(slv))),
                          set = cap), rdf).w
        # The leader leaves the cap without the set, so the cap binds.
        @test maximum(free) > 0.2 + 1e-3
        @test maximum(ok) <= 0.2 + 1e-8
        # The fallback leader keeps the cap, and it is the leader of the held solver.
        @test maximum(fb) <= 0.2 + 1e-8
        @test isapprox(fb, ok; atol = 1e-8)
        @test isapprox(sum(fb), 1; atol = 1e-8)
        # A member that cannot take the set raises at construction.
        @test_throws ArgumentError FollowTheLeader(; opt = lead(bad; fb = EqualWeighted()))
    end

    @testset "A centring leader that drops rows of a programme set is refused (R48 of #1817)" begin
        # The centring model of `UnconstrainedNearOptimalCentring` holds the bounds and the
        # budgets of a later block alone. Under the set's row `a + b <= 0.05` the head played
        # `a + b = 0.2054` at `gamma = 0`, at `c51fe04fa1` and at `v0.33.0`, outside its set.
        rngc = StableRNG(424242)
        Tc, Nc = 80, 8
        Fc = randn(rngc, Tc, 2)
        Rc = (Fc * randn(rngc, 2, Nc) .+ randn(rngc, Tc, Nc)) ./ 100 .+ 0.0005
        rdc = ReturnsResult(; nx = string.('a':'h'), X = Rc)
        lset = ProgrammeAllocationSet(; slv = slv,
                                      sets = UniverseSets(; dict = Dict("nx" => rdc.nx)),
                                      lcse = LinearConstraintEstimator(;
                                                                       val = ["a + b <= 0.05"]))
        bset = BoundedAllocationSet(; wb = WeightBounds(; lb = 0.0, ub = 0.2))
        noc(alg; fb = nothing) = NearOptimalCentring(; opt = JuMPOptimiser(; slv = slv),
                                                     constraints = alg, fb = fb)
        ucn = UnconstrainedNearOptimalCentring()
        ccn = ConstrainedNearOptimalCentring()
        mr = MeanRisk(; opt = JuMPOptimiser(; slv = slv))
        # The held leader, a member of its chain, an expert of a mixture and an entry of a
        # schedule on the set are each refused.
        @test_throws ArgumentError OPS(; rule = FollowTheLeader(; opt = noc(ucn)),
                                       set = lset)
        @test_throws "UnconstrainedNearOptimalCentring" OPS(;
                                                            rule = FollowTheLeader(;
                                                                                   opt = noc(ucn)),
                                                            set = lset)
        @test_throws ArgumentError OPS(;
                                       rule = FollowTheLeader(;
                                                              opt = MeanRisk(;
                                                                             opt = JuMPOptimiser(;
                                                                                                 slv = slv),
                                                                             fb = noc(ucn))),
                                       set = lset)
        @test_throws ArgumentError OPS(;
                                       rule = ExpertMixture(;
                                                            experts = [BuyAndHold(),
                                                                       FollowTheLeader(;
                                                                                       opt = noc(ucn))]),
                                       set = lset)
        @test_throws ArgumentError OPS(; rule = FollowTheLeader(; opt = noc(ucn)),
                                       set = TimeDependent([lset, lset]))
        # A bounded set holds bounds alone, which the centring model keeps. The constrained
        # centring keeps every row of the set, as the other heads do.
        wb = optimise(OPS(; rule = FollowTheLeader(; opt = noc(ucn)), set = bset), rdc).w
        @test maximum(wb) <= 0.2 + 1e-8
        for h in (noc(ccn), mr, noc(ccn; fb = noc(ccn)))
            w = optimise(OPS(; rule = FollowTheLeader(; opt = h), set = lset), rdc).w
            @test w[1] + w[2] <= 0.05 + 1e-6
            @test isapprox(sum(w), 1; atol = 1e-8)
        end
        # The leader alone gives `a` and `b` more than the row admits, so the row binds.
        wfree = optimise(OPS(; rule = FollowTheLeader(; opt = noc(ccn))), rdc).w
        @test wfree[1] + wfree[2] > 0.05 + 1e-3
    end

    @testset "The set's custom objective term enters the re-solve (#2032)" begin
        # The reproduction of #2032. The first asset has the highest drift, so the leader
        # alone holds it. A cost of 10 on its weight moves the leader to another asset. At
        # `dc3d282e50` the cost on the set changed no weight, and the cost on the held
        # optimiser did.
        R2 = 0.02 .* randn(StableRNG(23), 40, 3) .+ [0.01 0.0 0.0]
        rd2 = ReturnsResult(; nx = ["A", "B", "C"], X = R2)
        ftlw(; okw = (;), skw = (;)) = optimise(OPS(;
                                                    rule = FollowTheLeader(;
                                                                           opt = logopt(;
                                                                                        okw...)),
                                                    set = ProgrammeAllocationSet(;
                                                                                 slv = slv,
                                                                                 skw...)),
                                                rd2).w
        base = ftlw()
        onset = ftlw(; skw = (; cobj = FirstCosts(10.0)))
        onopt = ftlw(; okw = (; cobj = FirstCosts(10.0)))
        @test base[1] > 0.99
        @test onopt[1] < 1e-6
        @test isapprox(onset, onopt; atol = 1e-6)
        # The set's term goes in once. A cost of 0.0041 splits the leader between the first
        # two assets. A term that went in twice would give the weights of twice the cost. Half
        # of the cost on the set and half on the held optimiser add up to the whole cost.
        c = 0.0041
        cost(x) = (; cobj = FirstCosts(x))
        wopt = ftlw(; okw = cost(c))
        @test 0.3 < wopt[1] < 0.5
        @test isapprox(ftlw(; skw = cost(c)), wopt; atol = 1e-6)
        @test isapprox(ftlw(; okw = cost(c / 2), skw = cost(c / 2)), wopt; atol = 1e-6)
        @test ftlw(; okw = cost(2 * c))[1] < 1e-6
        @test ftlw(; okw = cost(c / 2))[1] > 0.99
    end

    @testset "A semidefinite phylogeny of the set binds in the re-solve (#2126)" begin
        # The reproduction of #2126. On `c51fe04fa1` the variance of the leader took the
        # second-order cone, because it read the phylogeny of the block of the head alone.
        # The rows of the set sat on a lift that no term held down and that took no penalty,
        # so the linked pairs kept 0.01997 at `p = 0.05` and at `p = 10`.
        rngp = StableRNG(123)
        Tp, Np, Nfp = 120, 6, 3
        Fp = randn(rngp, Tp, Nfp) .* 0.02
        Bp = randn(rngp, Np, Nfp)
        Xp = Fp * transpose(Bp) .+ randn(rngp, Tp, Np) .* 0.01 .+ 0.001
        rdp = ReturnsResult(; X = Xp, nx = string.(1:Np), F = Fp, nf = string.(1:Nfp))
        slvp = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                      settings = Dict("verbose" => false),
                      check_sol = (; allow_local = true, allow_almost = true))
        Ap = zeros(Int, Np, Np)
        Ap[2, 6] = Ap[6, 2] = 1
        Ap[2, 3] = Ap[3, 2] = 1
        pset(p) =
            if isnothing(p)
                ProgrammeAllocationSet(; slv = slvp)
            else
                ProgrammeAllocationSet(; slv = slvp,
                                       ple = SemiDefinitePhylogeny(; A = Ap, pen = p))
            end
        link(w) = maximum(abs, Ap .* (w * transpose(w)))
        vlead = MeanRisk(; opt = JuMPOptimiser(; slv = slvp))
        clead = MeanRisk(; r = ConditionalValueatRisk(), opt = JuMPOptimiser(; slv = slvp))
        ftlp(h, p) = optimise(OPS(; rule = FollowTheLeader(; opt = h), set = pset(p)), rdp).w
        batch = optimise(MeanRisk(;
                                  opt = JuMPOptimiser(; slv = slvp,
                                                      ple = SemiDefinitePhylogeny(; A = Ap,
                                                                                  pen = 0.05))),
                         rdp).w
        @test link(batch) < 1e-6
        # The variance of the leader holds the lift down, as in the batch head, so the rows
        # bind and the penalty is omitted at each `p`.
        @test link(ftlp(vlead, nothing)) > 1e-2
        wv = ftlp(vlead, 0.05)
        @test link(wv) < 1e-6
        @test isapprox(ftlp(vlead, 10.0), wv; atol = 1e-6)
        # A leader with no variance keeps the penalty, which binds the rows.
        @test link(ftlp(clead, nothing)) > 1e-2
        @test link(ftlp(clead, 0.05)) < 1e-6
        # Phase 1 of the block of the set marks the weights of the head, so the variance
        # states its term on the `W` that the rows of the set bind.
        rdv = rows(rdp, 1:60)
        sres = resolve(pset(0.05), Np)
        e = po.leader_block(sres, vlead, fill(1 / Np, Np), rdv)
        m = optimise(po.leader_chain(vlead, sres, 1.0), rdv; blocks = (e,)).model
        @test haskey(m, :sdp_phylogeny) && haskey(m, :blk_2_sdp_plg_1)
        @test !haskey(m, :blk_2_sdp_plg_p_1) && !haskey(m, :dev_1)
        @test issubset(keys(m[:variance_risk_1].terms), Set(vec(m[:W])))
        # The tracking errors of the head build their variance in phase 1 of the head, before
        # phase 1 of the set. So the block of the set marks the weights before the head (R63
        # of #1817). A dependent variance tracks only in the semidefinite form, and on the
        # parent of the fix it took the second-order cone, and every solve raised
        # `UnsupportedConstraint`. It now gives the weights of the phylogeny on the head.
        trk = RiskTrackingError(; tr = WeightsTracking(; w = fill(1 / Np, Np)),
                                r = Variance(), err = 1e-4,
                                tracking = DependentVariableTracking())
        tlead = MeanRisk(; opt = JuMPOptimiser(; slv = slvp, tr = trk))
        tlead_pl = MeanRisk(;
                            opt = JuMPOptimiser(; slv = slvp, tr = trk,
                                                ple = SemiDefinitePhylogeny(; A = Ap,
                                                                            pen = 0.05)))
        rt = optimise(po.leader_chain(tlead, sres, 1.0), rdv;
                      blocks = (po.leader_block(sres, tlead, fill(1 / Np, Np), rdv),))
        s0 = resolve(pset(nothing), Np)
        rt0 = optimise(po.leader_chain(tlead_pl, s0, 1.0), rdv;
                       blocks = (po.leader_block(s0, tlead_pl, fill(1 / Np, Np), rdv),))
        @test isa(rt.retcode, po.OptimisationSuccess)
        @test link(rt.w) < 1e-6
        @test isapprox(rt.w, rt0.w; atol = 1e-6)
        # A factor head writes no term on the lift of the asset weights, so the head refuses
        # the set with a semidefinite phylogeny on a chain that holds one.
        frc = FactorRiskContribution(; opt = JuMPOptimiser(; slv = slvp))
        @test_throws "whose `ple` holds a semidefinite phylogeny" OPS(;
                                                                      rule = FollowTheLeader(;
                                                                                             opt = frc),
                                                                      set = pset(0.05))
        @test_throws ArgumentError OPS(;
                                       rule = FollowTheLeader(;
                                                              opt = MeanRisk(;
                                                                             opt = JuMPOptimiser(;
                                                                                                 slv = slvp),
                                                                             fb = frc)),
                                       set = pset(0.05))
        @test isa(OPS(; rule = FollowTheLeader(; opt = frc), set = pset(nothing)), OPS)
        @test isa(OPS(; rule = FollowTheLeader(; opt = vlead), set = pset(0.05)), OPS)
    end

    @testset "A schedule in a leader resolves at each fold (#2049)" begin
        # The leader solves at each step, and its `optimise` resets a schedule to its
        # fold-less value. At `a449f96722` the fold loop read the head's own fields alone, so
        # every fold solved on the static `wb` and the entries never ran.
        ftl(; kw...) = FollowTheLeader(; opt = logopt(; kw...))
        lo = WeightBounds(; lb = 0.0, ub = 0.3)
        hi = WeightBounds(; lb = 0.0, ub = 1.0)
        r = rows(rd, 2:11)
        # Fold `i` of the alternating schedule is fold `i` of the static run on entry `i`, in
        # the online arm and in the batch arm. A Prefix leader at `gamma = 0` keeps no state,
        # so each fold reads the entry of its own fold alone.
        for cv in
            (OnlineIndexWalkForward(5, 1), IndexWalkForward(5, 1; expand_train = true))
            n = length(po.split(cv, r).train_idx)
            sched = [isodd(i) ? lo : hi for i in 1:n]
            p = cross_val_predict(OPS(; rule = ftl(; wb = TimeDependent(sched))), r, cv)
            pl = cross_val_predict(OPS(; rule = ftl(; wb = lo)), r, cv)
            ph = cross_val_predict(OPS(; rule = ftl(; wb = hi)), r, cv)
            for i in 1:n
                @test p.pred[i].res.w == (isodd(i) ? pl : ph).pred[i].res.w
            end
            @test all(i -> maximum(p.pred[i].res.w) <= 0.3 + 1e-8, 1:2:n)
            @test all(i -> maximum(p.pred[i].res.w) > 0.9, 2:2:n)
        end
        # The walk enters a rule over rules: a leader among the experts of a mixture.
        cv = OnlineIndexWalkForward(5, 1)
        n = length(po.split(cv, r).train_idx)
        mix(wb) = OPS(; rule = ExpertMixture(; experts = [BuyAndHold(), ftl(; wb = wb)]))
        head = mix(TimeDependent(fill(lo, n)))
        @test po.is_time_dependent(head)
        pm = cross_val_predict(head, r, cv)
        pm0 = cross_val_predict(mix(lo), r, cv)
        @test all(i -> pm.pred[i].res.w == pm0.pred[i].res.w, 1:n)
        # A schedule in a leader is held to the fold count, and the error names the field.
        @test_throws DimensionMismatch cross_val_predict(mix(TimeDependent([lo, hi])), r,
                                                         cv)
        @test_throws "time-dependent entries for wb (2)" cross_val_predict(mix(TimeDependent([lo,
                                                                                              hi])),
                                                                           r, cv)
        # A solve with no fold reads the explicit default, else the static default.
        wl = optimise(OPS(; rule = ftl(; wb = lo)), r).w
        @test optimise(OPS(; rule = ftl(; wb = TimeDependent([hi, hi]; default = lo))),
                       r).w == wl
        @test optimise(OPS(; rule = ftl(; wb = TimeDependent([lo, lo]))), r).w ==
              optimise(OPS(; rule = ftl()), r).w
        # A rule that holds no schedule comes back as the same object.
        ctx = po.TimeDependentContext(; i = 1, n_folds = 1, rd = r, train_idx = [1:5],
                                      test_idx = [6:6])
        for alg in (ftl(), ExpertMixture(; experts = [BuyAndHold(), ftl()]), BuyAndHold(),
                    [BuyAndHold(), ftl()])
            @test !po.is_time_dependent(alg)
            @test po.update_time_dependent_estimator(alg, ctx) === alg
        end
        plain = OPS(; rule = ftl())
        @test !po.is_time_dependent(plain)
        @test po.update_time_dependent_estimator(plain, ctx) === plain
    end

    @testset "A leader schedule that reads the previous weights gets them in a batch (#2054)" begin
        # At `ce1298948e` the head answered `needs_previous_weights` from its own fields
        # and `fb` alone. So a batch walk-forward ran its folds in parallel, and a schedule
        # in the leader read `ctx.w_prev = nothing` at every fold.
        ftl(; kw...) = FollowTheLeader(; opt = logopt(; kw...))
        lo = WeightBounds(; lb = 0.0, ub = 0.3)
        hi = WeightBounds(; lb = 0.0, ub = 1.0)
        pwf = po.PreviousWeightsFunction(; f = ctx -> (isnothing(ctx.w_prev) ? hi : lo))
        head = OPS(; rule = ftl(; wb = TimeDependent(pwf)))
        @test po.needs_previous_weights(head)
        @test po.schedule_reads_previous_weights(head)
        experts = [BuyAndHold(), ftl(; wb = TimeDependent(pwf))]
        @test po.needs_previous_weights(OPS(; rule = ExpertMixture(; experts = experts)))
        # A turnover of the leader measures from the Price-Adjusted Allocation of the step,
        # which `factory` gives it inside the rule. So a cost-aware leader still runs its
        # folds in parallel, and so does a schedule whose entries are fixed values.
        tn = Turnover(; w = zeros(N), val = 0.2)
        @test po.needs_previous_weights(ftl(; tn = tn).opt)
        @test !po.needs_previous_weights(OPS(; rule = ftl(; tn = tn)))
        @test !po.needs_previous_weights(OPS(; rule = ftl(; wb = TimeDependent([lo, hi]))))
        @test !po.needs_previous_weights(OPS(; rule = ftl()))
        @test !po.schedule_reads_previous_weights(OPS(; rule = ftl()))
        # The walk enters an optimiser entry of a schedule, and a vector of optimisers.
        lead = logopt(; wb = TimeDependent(pwf))
        @test po.schedule_reads_previous_weights(TimeDependent([logopt(), lead]))
        @test !po.schedule_reads_previous_weights(TimeDependent([logopt(), logopt()]))
        @test po.schedule_reads_previous_weights([logopt(), lead])
        @test !po.schedule_reads_previous_weights([logopt(), logopt()])
        # Fold 1 reads no previous weights and solves on `hi`. Every later fold reads the
        # weights of the fold before it and solves on `lo`, in the batch arm as in the
        # online arm. A Prefix leader at `gamma = 0` keeps no state.
        r = rows(rd, 2:11)
        for cv in
            (OnlineIndexWalkForward(5, 1), IndexWalkForward(5, 1; expand_train = true))
            n = length(po.split(cv, r).train_idx)
            p = cross_val_predict(head, r, cv)
            pl = cross_val_predict(OPS(; rule = ftl(; wb = lo)), r, cv)
            ph = cross_val_predict(OPS(; rule = ftl(; wb = hi)), r, cv)
            @test p.pred[1].res.w == ph.pred[1].res.w
            for i in 2:n
                @test p.pred[i].res.w == pl.pred[i].res.w
            end
            @test maximum(ph.pred[2].res.w) > 0.9
        end
    end

    @testset "A leader in the Excess Frame fits the excess returns its rows carry (#1646)" begin
        # The rows buffer of the head keeps every field of the rows, the benchmark among
        # them, so the leader picks `X - B` as a batch fit over the same window does
        # (ADR 0204).
        Bv = 0.01 .* randn(StableRNG(1646), T)
        rdB = ReturnsResult(; nx = nx, X = R, ts = ts, nb = ["BM"], B = Bv)
        minv(xs = nothing) = MeanRisk(; obj = MinimumRisk(),
                                      opt = JuMPOptimiser(;
                                                          pe = EmpiricalPrior(; x_src = xs),
                                                          slv = slv))
        lead = minv(ExcessSource())
        ftl = OPS(; rule = FollowTheLeader(; opt = lead))
        win = po.buffer_returns_result(po.partial_fit!(ftl, rows(rdB, 1:8)).cache.X)
        @test win.X == R[1:8, :] &&
              win.B == Bv[1:8] &&
              win.nb == ["BM"] &&
              win.ts == ts[1:8]
        # Follow the leader equals the walk-forward of its leader, fold for fold.
        k = 5
        pred = cross_val_predict(lead, rdB, IndexWalkForward(k, 1; expand_train = true))
        for i in 1:4
            @test isapprox(pred.pred[i].res.w, optimise(ftl, rows(rdB, 1:(k + i - 1))).w;
                           atol = 1e-5)
        end
        # The benchmark moves a minimum-variance leader: var(x'w - b) is not var(x'w).
        @test !isapprox(optimise(ftl, rows(rdB, 1:12)).w,
                        optimise(OPS(; rule = FollowTheLeader(; opt = minv())),
                                 rows(rdB, 1:12)).w; atol = 1e-2)
        # A leader in the Excess Frame on rows with no benchmark refuses: no excess return
        # exists without one.
        @test_throws ArgumentError optimise(ftl, rows(rd, 1:8))
    end

    @testset "The built-in programmes take the source of the leader's prior (#1663)" begin
        # SPOLC and OLDEM give their prior to the `MeanRisk` they build, so each equals the
        # walk-forward of its own leader over the window of its selector, fold for fold. The
        # turnover fee of OLDEM measures from the head's book, and that of a walk-forward
        # from its own last weights, so the parity takes `xi = 0`. The prior of OLDEM draws
        # its subsystems at random, and a `seed` draws the same ones at every fit, so the
        # walk-forward and the rule read one prior. Without it each fit draws its own, and
        # the leader of the first fold moves between the first and the third asset from one
        # draw to the next (#2524). Under this seed the benchmark moves the book of OLDEM from
        # the fourth asset to the third.
        Bm = 0.01 .* randn(StableRNG(1663), T, N)
        rdm = ReturnsResult(; nx = nx, X = R, ts = ts, nb = nx .* "_b", B = Bm)
        sp(xs) = ShortTermLossControlPortfolio(; slv = slv,
                                               pe = EmpiricalPrior(;
                                                                   ce = RankOneCovariance(),
                                                                   x_src = xs))
        ld(xs; xi = 0.002) = LowDimensionEnsemblePortfolio(; N = N, slv = slv,
                                                           pe = LowDimensionEnsemblePrior(;
                                                                                          x_src = xs,
                                                                                          seed = 2),
                                                           xi = xi)
        @test po.returns_source(sp(ExcessSource()).opt.opt.pe) === ExcessSource()
        @test isnothing(po.returns_source(sp(nothing).opt.opt.pe))
        @test po.returns_source(ld(ExcessSource()).opt.opt.pe) === ExcessSource()
        @test isnothing(po.returns_source(ld(nothing).opt.opt.pe))
        for (alg, k) in ((sp(ExcessSource()), 5), (ld(ExcessSource(); xi = 0.0), 6))
            ftl = OPS(; rule = alg)
            pred = cross_val_predict(alg.opt, rdm, IndexWalkForward(k, 1))
            for i in 1:6
                @test isapprox(pred.pred[i].res.w,
                               optimise(ftl, rows(rdm, 1:(k + i - 1))).w; atol = 1e-6)
            end
        end
        # The benchmark moves the leader.
        for alg in (sp, ld)
            @test !isapprox(optimise(OPS(; rule = alg(ExcessSource())), rows(rdm, 1:16)).w,
                            optimise(OPS(; rule = alg(nothing)), rows(rdm, 1:16)).w;
                            atol = 0.5)
        end
    end

    @testset "The Allocation Set Constraint (ADR 0164)" begin
        # Sixty rows of three assets on a two-period cycle: the first two co-moving, the
        # second with the lower drift, the third in anti-phase. The unconstrained leader is
        # all-in on the first, because every other asset's mean ratio to it is below one.
        T2 = 60
        odd = isodd.(1:T2)
        R3 = hcat(ifelse.(odd, 0.05, -0.02), ifelse.(odd, 0.044, -0.026),
                  ifelse.(odd, -0.01, 0.03))
        X3 = 1 .+ R3
        rd3 = ReturnsResult(; nx = ["A", "B", "C"], X = R3)
        @test all(mean(X3[:, j] ./ X3[:, 1]) < 1 for j in 2:3)
        free = optimise(OPS(; rule = FollowTheLeader(; opt = logopt())), rd3).w
        @test free[1] > 0.99
        # 1. The constrained leader on the capped set equals MeanRisk with the bound on
        #    opt, and the set enters every fold's programme.
        cset = ProgrammeAllocationSet(; slv = slv, wb = WeightBounds(0, 0.5))
        capped = OPS(; rule = FollowTheLeader(; opt = logopt()), set = cset)
        wc = optimise(capped, rd3).w
        wo = optimise(logopt(; wb = WeightBounds(0, 0.5)), rd3).w
        @test isapprox(wc, wo; atol = 1e-6)
        @test maximum(wc) <= 0.5 + 1e-8
        @test wc[1] ≈ 0.5 atol = 1e-6
        # 2. The projected leader is not it: the projection spreads the excess evenly,
        #    the constrained solve moves it to the asset in anti-phase.
        wp = po.project(EuclideanProjection(),
                        resolve(BoundedAllocationSet(; wb = WeightBounds(0, 0.5)), 3), free,
                        free)
        @test isapprox(wp, [0.5, 0.25, 0.25]; atol = 1e-6)
        @test !isapprox(wc, wp; atol = 1e-2)
        @test wc[3] > wp[3] + 0.1
        @test log_wealth(wc, X3) > log_wealth(wp, X3)
        # Both homes hold: a bound on opt and a bound on the set intersect.
        both = OPS(; rule = FollowTheLeader(; opt = logopt(; wb = WeightBounds(0, 0.6))),
                   set = cset)
        @test isapprox(optimise(both, rd3).w, wc; atol = 1e-6)
        both2 = OPS(; rule = FollowTheLeader(; opt = logopt(; wb = WeightBounds(0, 0.4))),
                    set = cset)
        @test maximum(optimise(both2, rd3).w) <= 0.4 + 1e-8
        # 3. The mix repair on the turnover example: w_t = [0.5, 0.5, 0],
        #    x_t = [1.5, 0.5, 1], so the book is [0.75, 0.25, 0]; tn = 0.2; γ = 0.5. On
        #    rows whose leader is the second asset, the constrained leader sits at the
        #    ceiling, [0.55, 0.45, 0], the mix [0.525, 0.475, 0] does not, and the second
        #    projection repairs it.
        tset = resolve(ProgrammeAllocationSet(; slv = slv,
                                              tn = Turnover(; w = zeros(3), val = 0.2)), 3)
        wt = [0.5, 0.5, 0.0]
        xt = [1.5, 0.5, 1.0]
        book = wt .* xt ./ dot(wt, xt)
        @test book ≈ [0.75, 0.25, 0]
        rowsT = ReturnsResult(; nx = ["C", "A", "B"], X = R3[:, [3, 1, 2]])
        # The update of the leader at a row, with the rows of the row and its log of holds.
        function at_row(alg, w, set)
            st = po.ProjectionStep(; rows = rowsT, ts = 1)
            return po.online_update!(alg, nothing, w, xt, rowsT, set, st), st.held
        end
        alg0 = FollowTheLeader(; opt = logopt())
        (_, w0), held0 = at_row(alg0, wt, tset)
        @test isempty(held0)
        @test isapprox(w0, [0.55, 0.45, 0]; atol = 1e-6)
        alg5 = FollowTheLeader(; opt = logopt(), gamma = 0.5)
        (_, w5), held5 = at_row(alg5, wt, tset)
        @test isempty(held5)
        mix = 0.5 .* w0 .+ 0.5 .* wt
        @test maximum(abs.(mix .- book)) > 0.2
        @test all(abs.(w5 .- book) .<= 0.2 + 1e-6)
        @test !isapprox(w5, mix; atol = 1e-3)
        @test sum(w5) ≈ 1
        # On the bounded set the mix is not projected, and at γ = 0 nothing is.
        bset = resolve(BoundedAllocationSet(), 3)
        (_, wb5), _ = at_row(alg5, wt, bset)
        (_, wb0), _ = at_row(alg0, wt, bset)
        @test isapprox(wb5, 0.5 .* wb0 .+ 0.5 .* wt; atol = 1e-10)
        # 4. Under card = 2 the leader holds two names and the mix of it with a
        #    two-name book is projected back to two. A MIP kind on the set needs a
        #    MIP-capable solver on the held optimiser, whose model it enters.
        mset = resolve(ProgrammeAllocationSet(; slv = mip, card = 2), 3)
        algm = FollowTheLeader(; opt = logopt(; slv = mip))
        (_, wm0), heldm = at_row(algm, wt, mset)
        @test isempty(heldm)
        @test count(x -> x > 1e-6, wm0) <= 2
        wq = [0.0, 0.5, 0.5]
        algq = FollowTheLeader(; opt = logopt(; slv = mip), gamma = 0.5)
        (_, wm5), _ = at_row(algq, wq, mset)
        @test count(x -> x > 1e-6, wm5) <= 2
        @test sum(wm5) ≈ 1 atol = 1e-6
        # ... and on the conic solver alone the MIP kind is a Held Step.
        (_, wmh), heldh = at_row(alg0, wt, mset)
        @test length(heldh) == 1 && wmh == book
        # The set's other kinds reach the leader's model through the adapter: a linear
        # constraint, a variance ceiling read on the head's rows, a tracking error in
        # every norm, and a turnover beside the head's own turnover, at a free index.
        lset = ProgrammeAllocationSet(; slv = slv,
                                      lcse = LinearConstraintEstimator(; val = :(A <= 0.3)),
                                      sets = UniverseSets(;
                                                          dict = Dict("nx" =>
                                                                          ["A", "B", "C"])))
        @test optimise(OPS(; rule = FollowTheLeader(; opt = logopt()), set = lset), rd3).w[1] <=
              0.3 + 1e-8
        S3 = cov(R3)
        vub = 0.5 * dot(free, S3, free)
        vset = ProgrammeAllocationSet(; slv = slv,
                                      r = Variance(;
                                                   settings = RiskMeasureSettings(;
                                                                                  ub = vub)))
        wv = optimise(OPS(; rule = FollowTheLeader(; opt = logopt()), set = vset), rd3).w
        @test dot(wv, S3, wv) <= vub * (1 + 1e-4)
        @test !isapprox(wv, free; atol = 1e-3)
        # An infeasible ceiling is a Held Step, not a weaker set: four noisy assets have
        # no zero-variance portfolio.
        vres = optimise(OPS(; rule = FollowTheLeader(; opt = logopt()),
                            set = ProgrammeAllocationSet(; slv = slv,
                                                         r = Variance(;
                                                                      settings = RiskMeasureSettings(;
                                                                                                     ub = 1e-12)))),
                        rows(rd, 1:20))
        @test isa(vres.retcode.res, po.HeldStep)
        # The tracking error in every norm: the deviation from the benchmark series over
        # the head's rows meets the norm's own ceiling, scaled as the head's builders
        # scale it, and binds. The ceiling is 1e-4: at 1e-6 the feasible set is a ball the
        # solver must resolve at its own 1e-12 tolerances, and on some CI hosts it returned
        # a Held Step; at 1e-4 every norm still binds, and at 1e-3 two of them no longer do.
        b3 = fill(1 / 3, 3)
        tr_bound(alg::L1Norm, err, T) = err * (T - alg.ddof)
        tr_bound(alg::L2Norm, err, T) = err * sqrt(T - alg.ddof)
        tr_bound(alg::SquaredL2Norm, err, T) = sqrt(err * (T - alg.ddof))
        tr_bound(alg::LpNorm, err, T) = err * (T - alg.ddof)^(1 / alg.p)
        tr_bound(::LInfNorm, err, T) = err
        tr_norm(::L1Norm, d) = sum(abs, d)
        tr_norm(::Union{<:L2Norm, <:SquaredL2Norm}, d) = norm(d)
        tr_norm(alg::LpNorm, d) = norm(d, alg.p)
        tr_norm(::LInfNorm, d) = maximum(abs, d)
        for alg in (L1Norm(), L2Norm(), SquaredL2Norm(), LpNorm(; p = 3), LInfNorm())
            eset = ProgrammeAllocationSet(; slv = slv,
                                          tr = TrackingError(; err = 1e-4, norm = alg,
                                                             tr = WeightsTracking(; w = b3,
                                                                                  fixed = true)))
            res_e = optimise(OPS(; rule = FollowTheLeader(; opt = logopt()), set = eset),
                             rd3)
            @test !isa(res_e.retcode.res, po.HeldStep)
            d = R3 * (res_e.w .- b3)
            @test tr_norm(alg, d) <= tr_bound(alg, 1e-4, T2) * (1 + 1e-4)
            @test tr_norm(alg, d) >= tr_bound(alg, 1e-4, T2) * (1 - 1e-2)
            @test !isapprox(res_e.w, free; atol = 1e-2)
        end
        # A turnover on the held optimiser reads the same book the set's does, through
        # `factory`: both ceilings hold from the drifted previous target.
        tnopt = logopt(; tn = Turnover(; val = 0.05, w = b3))
        htn = OPS(; rule = FollowTheLeader(; opt = tnopt),
                  set = ProgrammeAllocationSet(; slv = slv,
                                               tn = Turnover(; w = zeros(3), val = 0.3)))
        rtn = optimise(htn, rd3)
        @test !isa(rtn.retcode.res, po.HeldStep)
        prev = optimise(htn, rows(rd3, 1:(T2 - 1))).w
        bookT = prev .* X3[T2, :] ./ dot(prev, X3[T2, :])
        @test all(abs.(rtn.w .- bookT) .<= 0.05 + 1e-6)
        @test !isapprox(rtn.w, wc; atol = 1e-2)
        # A failed re-solve is a Held Step: the update answers the book, the head warns,
        # and the read-out carries the record as a success.
        stuck = MeanRisk(; obj = MaximumReturn(),
                         opt = JuMPOptimiser(; pe = EmpiricalPrior(),
                                             slv = Solver(; name = :one,
                                                          solver = Clarabel.Optimizer,
                                                          settings = Dict("verbose" =>
                                                                              false,
                                                                          "max_iter" => 1)),
                                             ret = LogarithmicReturn()))
        hopt = OPS(; rule = FollowTheLeader(; opt = stuck), fb = EqualWeighted())
        resh = @test_logs (:warn, r"Held Step at 2020-01-03") match_mode=:any optimise(hopt,
                                                                                       rows(rd,
                                                                                            1:3))
        @test isa(resh.retcode, OptimisationSuccess)
        @test isa(resh.retcode.res, po.HeldStep)
        @test occursin("follow-the-leader programme", resh.retcode.res.reason)
        @test haskey(resh.retcode.res.trials, :one)
        # Row 1 is the uniform portfolio (one row, no covariance); rows 2 and 3 are held,
        # so the answer is that portfolio drifted through both.
        wexp = fill(0.25, 4)
        for t in 2:3
            wexp = wexp .* X[t, :] ./ dot(wexp, X[t, :])
        end
        @test isapprox(resh.w, wexp; atol = 1e-12)
    end

    @testset "RankOneCovariance and the PSD factor" begin
        W5 = X[1:5, :]
        S = cov(RankOneCovariance(), R[1:5, :])
        @test size(S) == (4, 4) && issymmetric(S)
        @test rank(S) == 1
        @test minimum(eigvals(Symmetric(S))) >= -1e-12
        # The paper's algorithm 1 by hand: θ₁ = Ξ₁₁², u₁ the principal right singular
        # vector of the uncentred window, tr(D) the centred energy.
        F = svd(W5)
        theta = F.S[1]^2
        u = F.V[:, 1]
        Xc = W5 .- mean(W5; dims = 1)
        trD = sum(abs2, Xc)
        @test trD ≈ tr(Diagonal(F.S .^ 2) -
                       Diagonal(F.S) * F.U' * ones(5, 5) * F.U * Diagonal(F.S) / 5)
        zeta = theta * (trD / (4 * 4))^(-1 / 2)
        @test isapprox(S, zeta .* u * u'; atol = 1e-10)
        # The shift: zero decomposes the returns themselves, a different direction.
        S0 = cov(RankOneCovariance(; shift = 0), R[1:5, :])
        @test !isapprox(S0, S; rtol = 1e-3)
        @test_throws ArgumentError cov(RankOneCovariance(), R[1:1, :])
        @test_throws DomainError RankOneCovariance(; shift = Inf)
        C = cor(RankOneCovariance(), R[1:5, :])
        @test all(diag(C) .== 1)
        @test all(abs.(C) .<= 1)
        @test C[1, 2] == sign(S[1, 2])
        @test cov(RankOneCovariance(), permutedims(R[1:5, :]); dims = 2) ≈ S
        # ζ₁* minimises the paper's equation 48, ρ²(θ₁u₁u₁ᵀ)/ρ(Σ̂) + ρ(Σ̂)ρ(Σ̂_MP), with
        # ρ(A) = tr(A)/(N rank(A)) and rank(Σ̂_MP) = w − 1.
        f48(z) = (theta / 4)^2 / (z / 4) + (z / 4) * (trD / (4 * 4))
        zs = range(zeta / 2, 3zeta / 2; length = 100_001)
        @test isapprox(zs[argmin(f48.(zs))], zeta; rtol = 1e-4)
        # The quotient is the mean of the sample variances of the window.
        @test trD / (4 * 4) ≈ mean(var(W5; dims = 1))
        # A window longer than N + 1 keeps Algorithm 1's w − 1, not the rank N of Σ̂_MP.
        Wl = X[1:12, 1:3]
        Xcl = Wl .- mean(Wl; dims = 1)
        @test rank(Xcl' * Xcl) == 3
        Fl = svd(Wl)
        @test isapprox(cov(RankOneCovariance(), R[1:12, 1:3]),
                       Fl.S[1]^2 * sqrt(3 * 11 / sum(abs2, Xcl)) .* Fl.V[:, 1] *
                       Fl.V[:, 1]'; rtol = 1e-10)
        # A window whose rows are all the same has no centred energy: the estimate is zero,
        # and every correlation off the diagonal is zero, where the paper divides by zero.
        # The column means of equal rows carry round-off, so a test of the centred energy
        # alone missed 114 of these 240 constant windows.
        @test all(iszero(cov(RankOneCovariance(), repeat(R[t:t, :], w, 1)))
                  for t in axes(R, 1), w in 2:7)
        Rc = repeat(R[1:1, :], 3, 1)
        @test cor(RankOneCovariance(), Rc) == I(4)
        # An asset that the principal vector does not load has zero variance and zero
        # correlation.
        Rz = copy(R[1:5, :])
        Rz[:, 3] .= -1
        @test all(iszero, cov(RankOneCovariance(), Rz)[3, :])
        @test cor(RankOneCovariance(), Rz)[3, :] == [0, 0, 1, 0]
        # Where the correlation is defined it is the correlation of the covariance.
        d = sqrt.(diag(S))
        @test isapprox(C, S ./ (d * d'); atol = 1e-12)
        # The element type is derived from the data.
        S32 = cov(RankOneCovariance(), Float32.(R[1:5, :]))
        @test eltype(S32) == Float32 && isapprox(S32, S; rtol = 1e-4)
        # The factor: bitwise the Cholesky where it exists, a PSD factor where it does not.
        A = cov(R)
        ef = EigenFallbackSquareRoot()
        @test matrix_square_root(ef, A) == cholesky(A).L
        L = matrix_square_root(ef, S)
        @test isapprox(L * L', S; atol = 1e-12)
        @test_throws PortfolioOptimisers.SingularFitError matrix_square_root(ef,
                                                                             [1.0 0.5;
                                                                              0.4 1.0])
        @test_throws PortfolioOptimisers.SingularFitError matrix_square_root(ef, -A)
    end

    @testset "ShortTermLossControlPortfolio" begin
        alg = ShortTermLossControlPortfolio(; slv = slv)
        @test alg.sel == LastRows(; window = 5)
        @test alg.gamma == 0
        @test isa(alg.opt.r[1], WorstRealisation)
        @test isa(alg.opt.r[2], Variance) && alg.opt.r[2].settings.scale == 0.025
        @test isa(alg.opt.opt.pe.ce, RankOneCovariance)
        @test_throws DomainError ShortTermLossControlPortfolio(; slv = slv, gamma = -1)
        @test_throws DomainError ShortTermLossControlPortfolio(; slv = slv, window = 0)
        # γ = 0 is the pure max-min: on two assets a line search over the simplex.
        W6 = R[10:15, 1:2]
        X6 = 1 .+ W6
        rd6 = ReturnsResult(; nx = ["A", "B"], X = W6)
        w0 = optimise(OPS(;
                          rule = ShortTermLossControlPortfolio(; window = 6, gamma = 0,
                                                               slv = slv)), rd6).w
        grid = 0:0.0005:1
        best = argmax([minimum(X6 * [b, 1 - b]) for b in grid])
        @test isapprox(w0[1], grid[best]; atol = 1e-3)
        # γ = 0.025 on a hand window: the paper's quadratic programme in z = [b; q].
        alg25 = ShortTermLossControlPortfolio(; window = 6, gamma = 0.025, slv = slv)
        w25 = optimise(OPS(; rule = alg25), rd6).w
        Sro = cov(RankOneCovariance(), W6)
        m = JuMP.Model(Clarabel.Optimizer)
        JuMP.set_silent(m)
        JuMP.@variable(m, 0 <= b[1:2] <= 1)
        JuMP.@variable(m, q)
        JuMP.@constraint(m, sum(b) == 1)
        JuMP.@constraint(m, X6 * b .>= q)
        JuMP.@objective(m, Max, q - 0.025 * dot(b, Sro, b))
        JuMP.optimize!(m)
        @test isapprox(w25, JuMP.value.(b); atol = 1e-5)
        @test !isapprox(w25, w0; atol = 1e-4)
        # The scales reach the programme's optimiser and leave its leader as it is (#1756).
        @test alg25.opt.opt.sc == 1 && alg25.opt.opt.so == 1
        algs = ShortTermLossControlPortfolio(; window = 6, gamma = 0.025, slv = slv, sc = 2,
                                             so = 1e-3)
        @test algs.opt.opt.sc == 2 && algs.opt.opt.so == 1e-3
        @test isapprox(optimise(OPS(; rule = algs), rd6).w, w25; atol = 1e-5)
        # The window fills before the rule reads five rows: one row is uniform, two rows
        # is the programme on two.
        @test optimise(OPS(; rule = alg25), rows(rd, 1:1)).w == fill(0.25, 4)
        @test sum(optimise(OPS(; rule = alg25), rows(rd, 1:2)).w) ≈ 1 atol = 1e-6
        # Under a cap the head's set enters the programme.
        wcap = optimise(OPS(; rule = alg25,
                            set = ProgrammeAllocationSet(; slv = slv,
                                                         wb = WeightBounds(0, 0.5))), rd6).w
        @test maximum(wcap) <= 0.5 + 1e-6
    end

    @testset "FollowTheLeadingHistory" begin
        @test_throws DomainError FollowTheLeadingHistory(; alpha = 0)
        @test_throws ArgumentError FollowTheLeadingHistory(;
                                                           eset = BoundedAllocationSet(;
                                                                                       wb = WeightBounds([0.0,
                                                                                                          0.0],
                                                                                                         [1.0,
                                                                                                          1.0])))
        # The lifetime rule: i = r 2^k lives through i + 2^(k + 2) + 1.
        @test all(po.expert_alive(1, t) for t in 1:6) && !po.expert_alive(1, 7)
        @test po.expert_alive(4, 21) && !po.expert_alive(4, 22)
        @test po.expert_alive(6, 15) && !po.expert_alive(6, 16)
        @test po.expert_alive(8, 41) && !po.expert_alive(8, 42)
        # One row by hand under an exponentiated-gradient base: the first expert steps
        # from the Start Allocation, the newcomer starts uniform, and the weights are
        # one half each.
        eg = ExponentiatedGradient(; eta = 0.5)
        flh = FollowTheLeadingHistory(; rule = eg, prune = false)
        u = fill(0.25, 4)
        x1 = X[1, :]
        _, h1 = po.online_update!(eg, po.rule_state_seed(eg, u), u, x1, nothing,
                                  resolve(BoundedAllocationSet(), 4),
                                  po.ProjectionStep(; ts = 1))
        r1 = optimise(OPS(; rule = flh), rows(rd, 1:1))
        @test isapprox(r1.w, 0.5 .* h1 .+ 0.5 .* u; atol = 1e-14)
        st1 = po.partial_fit!(OPS(; rule = flh), rows(rd, 1:1)).cache.st
        @test st1.born == [1, 2] && st1.p == [0.5, 0.5]
        # Without pruning every expert lives; with it the working set is logarithmic.
        stf = po.partial_fit!(OPS(; rule = flh), rd).cache.st
        @test length(stf.h) == T + 1 && stf.born == 1:(T + 1)
        stp = po.partial_fit!(OPS(; rule = FollowTheLeadingHistory(; rule = eg)), rd).cache.st
        @test length(stp.h) < T + 1
        @test all(b -> po.expert_alive(b, T + 1), stp.born)
        @test sum(stp.p) ≈ 1
        # The newcomer's share is 1 / (t + 1) before the pruning renormalises.
        @test stf.p[end] ≈ 1 / (T + 1)
        # An Expert Set caps the trust in one copy.
        cape = FollowTheLeadingHistory(; rule = eg, prune = false,
                                       eset = BoundedAllocationSet(;
                                                                   wb = WeightBounds(0.1,
                                                                                     0.6)))
        stc = po.partial_fit!(OPS(; rule = cape), rows(rd, 1:3)).cache.st
        @test length(stc.p) == 4
        @test all(0.1 - 1e-12 .<= stc.p .<= 0.6 + 1e-12) && sum(stc.p) ≈ 1
        @test stc.p[end] > 1 / 4 - 1e-12
        # A bound no probability vector over the two experts of the first row meets is
        # refused there.
        cape4 = FollowTheLeadingHistory(; rule = eg, prune = false,
                                        eset = BoundedAllocationSet(;
                                                                    wb = WeightBounds(0,
                                                                                      0.4)))
        @test_throws ArgumentError po.partial_fit!(OPS(; rule = cape4), rows(rd, 1:1))
        # The blend meets the head's set once more under a programme set with a
        # cardinality, and the identity holds.
        o = po.partial_fit!(OPS(; rule = FollowTheLeadingHistory(; rule = eg)),
                            rows(rd, 1:7))
        o = po.partial_fit!(o, rows(rd, 8:12))
        @test optimise(o).w ≈
              optimise(OPS(; rule = FollowTheLeadingHistory(; rule = eg)), rows(rd, 1:12)).w
        # Copy, view and merge of the carrier.
        @test copy(stp).h == stp.h && !(copy(stp).h[1] === stp.h[1])
        v = po.port_opt_view(stp, [1, 2])
        @test length(v.h[1]) == 2 && sum(v.h[1]) ≈ 1 && v.born == stp.born
        @test_throws ArgumentError po.merge_states(stp, stp)
        @test po.port_opt_view(FollowTheLeadingHistory(; rule = eg), [1, 2]).rule === eg
        # Under the Newton base and a capped set the recursion stays in the set.
        wn = optimise(OPS(; rule = FollowTheLeadingHistory(),
                          set = BoundedAllocationSet(; wb = WeightBounds(0, 0.4))), rd).w
        @test maximum(wn) <= 0.4 + 1e-10 && sum(wn) ≈ 1
    end

    @testset "The papers' rules by hand (sweep of 08_FollowTheLeader.jl)" begin
        # Follow the leading history of Hazan and Seshadhri (2009), Algorithm 1, by hand over
        # a buy-and-hold base: the copy started at period k holds the uniform allocation
        # drifted through rows k to t - 1, so every copy has a closed form. The lifetime is
        # counted independently of `expert_alive`, by halving.
        function drift(k, t)
            if k == t
                return fill(0.25, 4)
            end
            v = vec(prod(X[k:(t - 1), :]; dims = 1))
            return v ./ sum(v)
        end
        twos(b) = iseven(b) ? 1 + twos(b ÷ 2) : 0
        alive(b, t) = b <= t <= b + 2^(twos(b) + 2) + 1
        function hand_flh(n, a, prune)
            live, q = [1], [1.0]
            for t in 1:n
                ret = [dot(drift(k, t), X[t, :]) for k in live]
                qh = q .* ret .^ a
                qh ./= sum(qh)
                live, q = [live; t + 1], [(1 - 1 / (t + 1)) .* qh; 1 / (t + 1)]
                if prune
                    keep = alive.(live, t + 1)
                    live, q = live[keep], q[keep] ./ sum(q[keep])
                end
            end
            return live, q, sum(q[j] .* drift(live[j], n + 1) for j in eachindex(live))
        end
        for (n, a, prune) in
            ((12, 1.0, true), (12, 2.5, true), (9, 0.5, false), (T, 1.0, true))
            born_h, p_h, w_h = hand_flh(n, a, prune)
            alg = FollowTheLeadingHistory(; rule = BuyAndHold(), alpha = a, prune = prune)
            st = po.partial_fit!(OPS(; rule = alg), rows(rd, 1:n)).cache.st
            @test st.born == born_h
            @test isapprox(st.p, p_h; atol = 1e-14)
            @test isapprox(optimise(OPS(; rule = alg), rows(rd, 1:n)).w, w_h; atol = 1e-14)
        end
        # The working set: O(log t) copies, and a start period in [s, (s + t) / 2] for every
        # s <= t. A copy is alive in 2^(j + 2) + 2 periods, one more than the paper's
        # lifetime 2^(j + 2) + 1, because the paper's interval includes both ends.
        wset(t) = [k for k in 1:t if po.expert_alive(k, t)]
        @test maximum(length(wset(t)) / log2(t) for t in 2:4096) < 2.5
        @test all(t -> all(s -> any(k -> s <= k <= (s + t) / 2, wset(t)), 1:t), 1:300)
        @test all(k -> count(t -> po.expert_alive(k, t), k:(k + 200)) == 2^(twos(k) + 2) + 2,
                  1:40)
        # The nearest neighbours: the earlier period wins a tie at the boundary. With a
        # window of one, rows 2, 4 and 6 follow a window equal to the latest one.
        Ht = [1.0 1.0; 1.1 1.0; 1.0 1.0; 1.1 1.0; 1.0 1.0; 1.2 1.0; 1.0 1.0]
        @test po.select_rows(NearestNeighbourMatch(; window = 1, neighbours = 2), Ht) ==
              [2, 4]
        @test po.select_rows(NearestNeighbourMatch(; window = 1, neighbours = 1), Ht) == [2]
        # RACORN penalises the standard deviation of the log return. The library's
        # StandardDeviation reads the covariance of the return, so the two differ, and they
        # agree to the first order in the return.
        wr = [0.4, 0.3, 0.2, 0.1]
        Rr = 0.2 .* randn(StableRNG(3), 12, 4)
        sdr = expected_risk(StandardDeviation(), wr, prior(EmpiricalPrior(), Rr))
        @test sdr ≈ std(Rr * wr)
        @test !isapprox(sdr, std(log.(1 .+ Rr * wr)); rtol = 1e-2)
        @test isapprox(expected_risk(StandardDeviation(), wr,
                                     prior(EmpiricalPrior(), 1e-3 .* Rr)),
                       std(log.(1 .+ 1e-3 .* Rr * wr)); rtol = 1e-3)
    end

    @testset "Configurations: the pattern-matching aggregations" begin
        # The kernel paper's grid of (window, radius) experts under the wealth weighting:
        # the mixture's wealth is at least the best expert's over the count.
        experts = [FollowTheLeader(;
                                   sel = KernelMatch(; window = w, radius = 0.05 * 4 / l))
                   for w in 1:2 for l in 1:3]
        mix = OPS(; rule = ExpertMixture(; experts = experts))
        wm = optimise(mix, rd).w
        @test sum(wm) ≈ 1 && all(wm .>= -1e-12)
        pathw(alg) = [optimise(OPS(; rule = alg), rows(rd, 1:t)).w for t in 1:(T - 1)]
        wealth(path) = prod(dot(path[t], X[t + 1, :]) for t in 1:(T - 1))
        wealths = [wealth(pathw(e)) for e in experts]
        @test wealth(pathw(ExpertMixture(; experts = experts))) >=
              maximum(wealths) / length(experts) * (1 - 1e-10)
        # CORN-U: windows 1 to W at one threshold, mixed uniformly by wealth.
        cornu = ExpertMixture(;
                              experts = [FollowTheLeader(;
                                                         sel = CorrelationMatch(;
                                                                                window = w))
                                         for w in 1:3])
        @test sum(optimise(OPS(; rule = cornu), rd).w) ≈ 1
        # RACORN-K: correlation-matched samples under a standard-deviation penalty beside
        # the mean log return, over a grid of thresholds at one window and one λ, the top-k
        # of them by wealth. The paper's grid also runs over windows and λ.
        sdopt = MeanRisk(; r = StandardDeviation(), obj = MaximumUtility(; l = 1),
                         opt = JuMPOptimiser(; pe = EmpiricalPrior(), slv = slv,
                                             ret = LogarithmicReturn()))
        racorn = ExpertMixture(;
                               experts = [FollowTheLeader(;
                                                          sel = CorrelationMatch(;
                                                                                 window = 2,
                                                                                 rho = rho),
                                                          opt = sdopt) for rho in 0:0.3:0.9],
                               weighting = TopK(; k = 2))
        wr = optimise(OPS(; rule = racorn), rows(rd, 1:12)).w
        @test sum(wr) ≈ 1 atol = 1e-6
        @test all(wr .>= -1e-8)
        pr = po.partial_fit!(OPS(; rule = racorn), rows(rd, 1:12)).cache.st.p
        @test count(>(0), pr) == 2
        # A mixture of leaders under a programme set: every expert's programme takes the
        # set, and the blend is projected once more.
        wpm = optimise(OPS(;
                           rule = ExpertMixture(;
                                                experts = [FollowTheLeader(;
                                                                           opt = logopt()),
                                                           FollowTheLeader(;
                                                                           sel = LastRows(;
                                                                                          window = 5),
                                                                           opt = logopt())]),
                           set = ProgrammeAllocationSet(; slv = slv,
                                                        wb = WeightBounds(0, 0.5))),
                       rows(rd, 1:10)).w
        @test maximum(wpm) <= 0.5 + 1e-6
    end

    @testset "Docstrings and the public surface" begin
        docs = [string(@doc(FollowTheLeader)), string(@doc(FollowTheLeadingHistory)),
                string(@doc(Prefix)), string(@doc(LastRows)), string(@doc(HistogramMatch)),
                string(@doc(KernelMatch)), string(@doc(NearestNeighbourMatch)),
                string(@doc(CorrelationMatch)), string(@doc(ClusterMatch)),
                string(@doc(RankOneCovariance)),
                string(@doc(ShortTermLossControlPortfolio)), string(@doc(po.leader_block)),
                string(@doc(po.leader_chain)), string(@doc(po.assert_leader_chain)),
                string(@doc(po.AbstractSampleSelector)), string(@doc(matrix_square_root))]
        @test all(d -> !occursin("No documentation found", d), docs)
        @test occursin("follow-the-leader rule", docs[1])
    end
end
