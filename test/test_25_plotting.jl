using PortfolioOptimisers, StatsBase, Test
# Two dynamic rules of the observation weights: one gives a type with no bias correction, and
# the other a type that has one.
struct PlainPlotWeights <: PortfolioOptimisers.AbstractDynamicWeights end
struct AnalyticPlotWeights <: PortfolioOptimisers.AbstractDynamicWeights end
function PortfolioOptimisers.get_observation_weights(::PlainPlotWeights,
                                                     X::PortfolioOptimisers.VecNum;
                                                     kwargs...)
    return StatsBase.eweights(length(X), 0.05)
end
function PortfolioOptimisers.get_observation_weights(::AnalyticPlotWeights,
                                                     X::PortfolioOptimisers.VecNum;
                                                     kwargs...)
    return StatsBase.aweights(collect(StatsBase.eweights(length(X), 0.05)))
end
# A rule of the user that calls every series constant, so a figure that keeps its volatility did
# not receive the rule.
struct EveryPlottedConstant <: PortfolioOptimisers.AbstractConstantSeriesRule end
function PortfolioOptimisers.round_off_bound(::EveryPlottedConstant, a::Number, ::Number,
                                             ::Integer)
    return typemax(a)
end
# A Mean Test of the user that counts its calls, so a figure that leaves the count at zero did
# not pass the test to its table.
struct CountedPlotTest <: PortfolioOptimisers.AbstractMeanTestEstimator
    calls::Base.RefValue{Int}
end
CountedPlotTest() = CountedPlotTest(Ref(0))
function PortfolioOptimisers.mean_test(mt::CountedPlotTest, c::PortfolioOptimisers.VecNum,
                                       window::Real, rng)
    mt.calls[] += 1
    return PortfolioOptimisers.mean_test(OverlapMeanTest(), c, window, rng)
end
@testset "Plotting" begin
    using Test, PortfolioOptimisers, StatsPlots, GraphRecipes, Clarabel, CSV, TimeSeries,
          TOML, LinearAlgebra, Random, Statistics, StatsBase

    ## ── helpers ──────────────────────────────────────────────────────────────
    is_plot(x) = x isa Plots.Plot || x isa Plots.AbstractLayout

    ## ── shared test data ──────────────────────────────────────────────────────
    rng = MersenneTwister(42)
    T, N = 120, 5
    X = randn(rng, T, N) .* 0.01
    w = (1:N) ./ sum(1:N)
    mu = vec(mean(X; dims = 1))
    sigma = cov(X)
    nx = string.('A':'E')

    rd = prices_to_returns(price_ingestion(PriceIngestion(),
                                           TimeArray(CSV.File(exampledata("SP500.csv.gz"));
                                                     timestamp = :Date)[(end - 252):end];
                                           F = TimeArray(CSV.File(exampledata("Factors.csv.gz"));
                                                         timestamp = :Date)[(end - 252):end]))

    # w_rd matches the number of assets in rd (SP500 slice, typically 20)
    w_rd = fill(1 / size(rd.X, 2), size(rd.X, 2))

    pr = prior(EmpiricalPrior(), rd)
    f_pr = prior(FactorPrior(), rd)

    slv = [Solver(; name = :c1, solver = Clarabel.Optimizer,
                  check_sol = (; allow_local = true, allow_almost = true),
                  settings = "verbose" => false),
           Solver(; name = :c2, solver = Clarabel.Optimizer,
                  check_sol = (; allow_local = true, allow_almost = true),
                  settings = ["verbose" => false, "max_step_fraction" => 0.95])]

    r_cvr = ConditionalValueatRisk()   # return-based: works with raw X windows
    mr = MeanRisk(; r = r_cvr, opt = JuMPOptimiser(; slv = slv))
    res = optimise(mr, rd)

    @testset "Keyword validation" begin
        # alpha validated in plot_drawdowns, plot_histogram, plot_performance_summary
        @test_throws DomainError plot_drawdowns(w, X; alpha = -eps())
        @test_throws DomainError plot_drawdowns(w, X; alpha = 1 + eps())
        @test_throws DomainError plot_histogram(w, X; alpha = -eps())
        @test_throws DomainError plot_histogram(w, X; alpha = 1 + eps())
        @test_throws DomainError plot_performance_summary(w, X; alpha = 1.1)
        # kappa validated in plot_drawdowns, plot_histogram
        @test_throws DomainError plot_drawdowns(w, X; kappa = 0.0)
        @test_throws DomainError plot_histogram(w, X; kappa = 1.0)
        # delta validated in plot_risk_contribution, plot_factor_risk_contribution
        @test_throws DomainError plot_risk_contribution(r_cvr, w, X; delta = 0.0)
        # points validated in plot_histogram
        @test_throws DomainError plot_histogram(w, X; points = -1)
        # window validated in plot_rolling_measure, plot_rolling_drawdowns, and each message
        # names the keyword (#2882)
        @test_throws DomainError plot_rolling_measure(r_cvr, w, X; window = -1)
        @test_throws DomainError plot_rolling_drawdowns(w, X; window = -1)
        @test_throws "window must be >= 0" plot_rolling_measure(r_cvr, w, X; window = -1)
        @test_throws "window must be >= 0" plot_rolling_drawdowns(w, X; window = -1)
        @test_throws "window must be no longer" plot_rolling_drawdowns(w, X;
                                                                       window = size(X, 1) +
                                                                                1)
    end

    @testset "A plot function with no extension names its trigger packages (#1952)" begin
        PO_h = PortfolioOptimisers
        hint(exc, args...) = sprint(io -> PO_h.plots_extension_hint(io, exc, args...))
        msg = hint(MethodError(plot_composition, (1,)), false)
        @test occursin("`PortfolioOptimisersPlotsExt` implements `plot_composition`", msg)
        @test occursin("using StatsPlots`.", msg)
        # `plot_network` alone draws with GraphRecipes, so it has an extension of its own,
        # and the other plot functions load without GraphRecipes and GeometryTypes (#2186).
        msg = hint(MethodError(plot_network, (1,)), false)
        @test occursin("`PortfolioOptimisersGraphRecipesExt` implements `plot_network`",
                       msg)
        @test occursin("using GraphRecipes, StatsPlots`.", msg)
        exts = TOML.parsefile(joinpath(pkgdir(PO_h), "Project.toml"))["extensions"]
        @test exts["PortfolioOptimisersPlotsExt"] == "StatsPlots"
        @test Set(exts["PortfolioOptimisersGraphRecipesExt"]) ==
              Set(["GraphRecipes", "StatsPlots"])
        # With the extension loaded, a `MethodError` comes from a wrong argument. The handler
        # that the error display calls reads the loaded extension.
        @test isempty(hint(MethodError(plot_composition, (1,)), Any[Int], ()))
        # A function with a method of the package itself is no plot function.
        @test isempty(hint(MethodError(PO_h.finite_columns, (1,)), false))
        # A function of another module gets no hint.
        @test isempty(hint(MethodError(sum, (1, 2, 3)), false))
        # The rule of the hint: each function of the package with no method of the package
        # itself takes its methods from the extension that `plot_extension` names.
        verbs = [f
                 for f in (getfield(PO_h, n)
                           for n in names(PO_h; all = true) if isdefined(PO_h, n))
                 if f isa Function &&
                        parentmodule(f) === PO_h &&
                        !any(m -> m.module === PO_h, methods(f))]
        @test default_report_figures in verbs
        ext_of(f) = Base.get_extension(PO_h, first(PO_h.plot_extension(f)))
        @test all(f -> any(m -> m.module === ext_of(f), methods(f)), verbs)
    end

    @testset "A page loads GraphRecipes only to draw a network (#2186)" begin
        # GraphRecipes serves `plot_network` alone, and it invalidates much of the compiled
        # code of the caller. A reader copies the `using` line of a page, so a page that draws
        # no network loads StatsPlots alone. R71 of #1817 found 62 pages that still loaded both.
        root = pkgdir(PortfolioOptimisers)
        pages = [joinpath(dir, f) for top in ("examples", "user_guide")
                 for (dir, _, fs) in walkdir(joinpath(root, top))
                 for f in fs if endswith(f, ".jl")]
        @test length(pages) > 50
        # `\s` also matches a line break, so the pattern reads a `using` line that continues.
        loads_graphrecipes(text) = occursin(r"^using\s+(?:[\w.]+\s*,\s*)*GraphRecipes\b"m,
                                            text)
        draws_network(text) = occursin(r"\bplot_network\(", text)
        stale(p) = (text = read(p, String);
                    loads_graphrecipes(text) && !draws_network(text))
        @test isempty([relpath(p, root) for p in pages if stale(p)])
        # The pattern reads a `using` line that continues, and a call of `plot_network`.
        @test loads_graphrecipes("x = 1\nusing PortfolioOptimisers, StatsPlots,\n      GraphRecipes\n")
        @test !loads_graphrecipes("# `plot_network` also needs `GraphRecipes`.\n")
        @test draws_network("plot_network(NetworkEstimator(), rd)")
        @test !draws_network("[`plot_network`](@ref)")
    end

    @testset "plot_portfolio_cumulative_returns" begin
        @test is_plot(plot_portfolio_cumulative_returns(w, X))
        @test is_plot(plot_portfolio_cumulative_returns(w, X; ts = 1:T))
        @test is_plot(plot_portfolio_cumulative_returns(w, X; compound = true))
        @test is_plot(plot_portfolio_cumulative_returns(w_rd, rd))
        @test is_plot(plot_portfolio_cumulative_returns(w_rd, pr))
        @test is_plot(plot_portfolio_cumulative_returns(res, rd))
        @test is_plot(plot_portfolio_cumulative_returns(res))
    end

    @testset "plot_asset_cumulative_returns" begin
        @test is_plot(plot_asset_cumulative_returns(w, X))
        @test is_plot(plot_asset_cumulative_returns(w, X; nx = nx))
        @test is_plot(plot_asset_cumulative_returns(w_rd, rd))
    end

    @testset "plot_composition" begin
        @test is_plot(plot_composition(w))
        @test is_plot(plot_composition(w, nx))
    end

    @testset "plot_stacked_bar_composition" begin
        # VecVecNum: vector of weight vectors
        @test is_plot(plot_stacked_bar_composition([w, w], nx))
    end

    @testset "plot_stacked_area_composition" begin
        @test is_plot(plot_stacked_area_composition([w, w], nx))
    end

    @testset "plot_risk_contribution" begin
        @test is_plot(plot_risk_contribution(r_cvr, w, X))
        @test is_plot(plot_risk_contribution(r_cvr, w, X; nx = nx))
        @test is_plot(plot_risk_contribution(r_cvr, w_rd, rd))
    end

    @testset "plot_factor_risk_contribution" begin
        # rd supplies both asset returns (rd.X) and factor data for regression
        @test is_plot(plot_factor_risk_contribution(r_cvr, w_rd, rd.X; rd = rd))
        # The last bar is the off-factor contribution, not an intercept, and the factor names
        # apply only when they count the columns of the loadings (#1290). A large `N` keeps
        # every bar, so no bar folds into "Others".
        p_sw = plot_factor_risk_contribution(r_cvr, w_rd, rd.X; rd = rd, N = 100)
        @test p_sw[1][:xaxis][:ticks][2] == [rd.nf; "Off-factor"]
        nf_ab = string.('a':'z')[1:length(rd.nf)]
        p_nf = plot_factor_risk_contribution(r_cvr, w_rd, rd.X; rd = rd, nf = nf_ab,
                                             N = 100)
        @test p_nf[1][:xaxis][:ticks][2] == [nf_ab; "Off-factor"]
        # A dimension-reduction regression fits fewer columns than there are factors, so the
        # factor names would put a factor's name on the off-factor bar.
        re_dr = DimensionReductionRegression()
        k_dr = length(factor_risk_contribution(r_cvr, w_rd, rd.X; rd = rd, re = re_dr)) - 1
        @test k_dr < length(rd.nf)
        p_dr = plot_factor_risk_contribution(r_cvr, w_rd, rd.X; rd = rd, re = re_dr,
                                             N = 100)
        @test p_dr[1][:xaxis][:ticks][2] == [string.(1:k_dr); "Off-factor"]
    end

    @testset "plot_dendrogram" begin
        cle = ClustersEstimator()
        clr = clusterise(cle, pr.X)
        @test is_plot(plot_dendrogram(clr))
        @test is_plot(plot_dendrogram(cle, pr.X))
        @test is_plot(plot_dendrogram(cle, pr))
        @test is_plot(plot_dendrogram(cle, rd))
    end

    @testset "plot_clusters" begin
        cle = ClustersEstimator()
        clr = clusterise(cle, pr.X)
        @test is_plot(plot_clusters(clr))
        @test is_plot(plot_clusters(cle, pr.X))
        @test is_plot(plot_clusters(cle, pr, rd.nx))
        @test is_plot(plot_clusters(cle, rd))

        # A non-unit diagonal sends plot_clusters down its cov2cor! branch, which must not
        # rewrite the caller's stored similarity matrix.
        cov_clr = Clusters(; res = clr.res, S = 4 * clr.S, D = clr.D, k = clr.k)
        S0 = copy(cov_clr.S)
        @test is_plot(plot_clusters(cov_clr))
        @test cov_clr.S == S0
    end

    @testset "plot_drawdowns" begin
        @test is_plot(plot_drawdowns(w, X))
        @test is_plot(plot_drawdowns(w_rd, rd))
        @test is_plot(plot_drawdowns(w, X; compound = true))
    end

    @testset "#2852: a risk line at a zero loss reads 0.0%, not -0.0%" begin
        # A series of gains never goes under water, so each drawdown measure is a zero loss,
        # and a series whose worst return is zero has a zero loss in each tail measure. Each
        # line sits at the return of that loss, `+0.0`, and a unary minus made it `-0.0`.
        Xg = [0.01 0.02; 0.02 0.01; 0.03 0.01]
        wg = [0.5, 0.5]
        no_negative_zero(p) = !any(s -> occursin("-0.0%", s[:label]), p.series_list)
        @test no_negative_zero(plot_drawdowns(wg, Xg))
        @test no_negative_zero(plot_drawdowns(wg, Xg; compound = true))
        @test no_negative_zero(plot_histogram([0.0, 0.01, 0.02, 0.03]))
    end

    @testset "plot_histogram" begin
        @test is_plot(plot_histogram(w, X))
        @test is_plot(plot_histogram(w, X; reference = false))
        @test is_plot(plot_histogram(w_rd, rd))

        # #1284: `reference = true` overlays the pdf of the Normal fitted to the returns, not
        # a kernel density, and `reference = false` overlays no curve.
        ret = X * w
        mu_n, sigma_n = mean(ret), std(ret; corrected = false)
        p_ref = plot_histogram(w, X)
        s_ref = p_ref.series_list[end]
        @test startswith(s_ref[:label], "Normal")
        @test s_ref[:x] ≈ range(extrema(ret)...; length = ceil(Int, 4 * sqrt(T)))
        @test s_ref[:y] ≈
              exp.(-(s_ref[:x] .- mu_n) .^ 2 ./ (2 * sigma_n^2)) ./ (sigma_n * sqrt(2 * pi))
        p_noref = plot_histogram(w, X; reference = false)
        @test length(p_noref.series_list) == length(p_ref.series_list) - 1
        @test !any(s -> startswith(s[:label], "Normal"), p_noref.series_list)
    end

    @testset "plot_histogram reads only the finite returns (#2056)" begin
        # A fold that failed to solve has `NaN` returns. The figure draws the finite returns,
        # and every series, the bins, the lines and the Normal density, equals the figure of
        # the finite returns alone.
        ret = X * w
        ret_nan = copy(ret)
        ret_nan[7] = NaN
        ret_nan[40] = Inf
        same(p, q) = length(p.series_list) == length(q.series_list) &&
                     all(a[:label] == b[:label] &&
                         isequal(a[:x], b[:x]) &&
                         isequal(a[:y], b[:y])
                         for (a, b) in zip(p.series_list, q.series_list))
        @test same(plot_histogram(ret_nan), plot_histogram(ret_nan[isfinite.(ret_nan)]))
        @test !same(plot_histogram(ret_nan), plot_histogram(ret))
        # A series with no finite return, such as a path whose every fold failed, draws the
        # axes alone.
        @test isempty(plot_histogram([NaN, Inf, -Inf]).series_list)
        # The Gini mean difference needs a pair, so one finite return is refused by its count.
        for one_return in ([NaN, 0.01], [0.01])
            err = try
                plot_histogram(one_return)
            catch e
                e
            end
            @test err isa DomainError
            @test err.val == 1
            @test occursin("1 finite return.", err.msg)
        end
        @test !isempty(plot_histogram([NaN, 0.01, 0.02]).series_list)
    end

    @testset "plot_histogram draws the tail Gini at the level of the caller" begin
        # The line read the default level of `owa_tg`, 0.05, and its label the `alpha` of the
        # caller.
        ret = X * w
        tail_gini(p) = only(s[:x][1]
                            for s in p.series_list if occursin("Tail Gini", s[:label]))
        for alpha in (0.05, 0.1, 0.25)
            @test tail_gini(plot_histogram(ret; alpha = alpha)) ≈
                  -OrderedWeightsArray(; owa = owa_tg(T; alpha = alpha))(ret)
        end
        @test tail_gini(plot_histogram(ret; alpha = 0.1)) >
              tail_gini(plot_histogram(ret; alpha = 0.05))
        # The tail Gini has no value at a level that is not above its inner level, as its
        # constructor states. The caller gives a lower inner level.
        @test_throws DomainError plot_histogram(ret; alpha = 1e-4)
        @test_throws DomainError OrderedWeightsArrayTailGini(; alpha = 1e-4)
        @test tail_gini(plot_histogram(ret; alpha = 1e-4, alpha_i = 1e-6)) ≈
              -OrderedWeightsArray(; owa = owa_tg(T; alpha = 1e-4, alpha_i = 1e-6))(ret)
        # At level zero the line is the worst return, and at level one each figure draws.
        @test tail_gini(plot_histogram(ret; alpha = 0)) ≈ minimum(ret)
        @test isa(plot_histogram(ret; alpha = 1), Plots.Plot)
        for alpha in (0, 1), compound in (false, true)
            @test isa(plot_drawdowns(ret; ts = 1:T, alpha = alpha, compound = compound),
                      Plots.Plot)
        end
        # Each method passes the two keywords of the line, and the line reads both.
        tg = -OrderedWeightsArray(;
                                  owa = owa_tg(T; alpha = 0.25, alpha_i = 0.1, a_sim = 7))(ret)
        @test !(tg ≈ -OrderedWeightsArray(; owa = owa_tg(T; alpha = 0.25))(ret))
        kw = (; alpha = 0.25, alpha_i = 0.1, a_sim = 7)
        @test tail_gini(plot_histogram(ret; kw...)) ≈ tg
        @test tail_gini(plot_histogram(w, X; kw...)) ≈ tg
        @test tail_gini(plot_histogram(w_rd, rd; kw...)) ≈
              tail_gini(plot_histogram(calc_net_returns(w_rd, rd.X, nothing); kw...))
        for bad in
            ((; alpha_i = -0.1), (; alpha_i = 0.05), (; alpha_i = 0.1), (; alpha_i = NaN),
             (; a_sim = 1))
            @test_throws DomainError plot_histogram(ret; bad...)
        end
        # An inner level of zero starts the grid at the largest loss (#2901).
        @test tail_gini(plot_histogram(ret; alpha_i = 0)) ≈
              -OrderedWeightsArray(; owa = owa_tg(T; alpha_i = 0))(ret)
    end

    @testset "#2877: a weight goes with its return, and every line reads the weights" begin
        ret = X * w
        ret_nan = copy(ret)
        ret_nan[7] = NaN
        ret_nan[40] = Inf
        obs = isfinite.(ret_nan)
        fin = ret_nan[obs]
        wv = collect(range(0.5, 1.5; length = T))
        same(p, q) = length(p.series_list) == length(q.series_list) &&
                     all(a[:label] == b[:label] &&
                         isequal(a[:x], b[:x]) &&
                         isequal(a[:y], b[:y])
                         for (a, b) in zip(p.series_list, q.series_list))
        line(p, name) = only(s for s in p.series_list if occursin(name, s[:label]))
        at(p, name) = line(p, name)[:x][1]
        level(p, name) = line(p, name)[:y][1]
        # The figure of the series with absent returns is the figure of the finite returns
        # under their own weights. Before, the weights of the absent returns stayed, and the
        # figure raised a `DimensionMismatch`.
        for rw in (aweights(wv), pweights(wv), fweights(1 .+ (1:T) .% 3))
            v = rw[obs]
            p = plot_histogram(ret_nan; rw = rw)
            @test same(p, plot_histogram(fin; rw = v))
            mu_w = mean(fin, v)
            @test at(p, "Mean:") ≈ mu_w
            @test at(p, "Mean - Std") ≈ mu_w - std(fin, v; corrected = true)
            @test at(p, "Mean - MAD") ≈
                  mu_w - LowOrderMoment(; w = v, moment = MeanAbsoluteDeviation())(fin)
            @test at(p, "% VaR") ≈ -ValueatRisk(; w = v)(fin)
            @test at(p, "% CVaR") ≈ -ConditionalValueatRisk(; w = v)(fin)
            # The Normal law is the maximum likelihood fit under the weights.
            s2 = sum(v .* (fin .- mu_w) .^ 2) / sum(v)
            nl = line(p, "Normal")
            @test nl[:y] ≈ exp.(-(nl[:x] .- mu_w) .^ 2 ./ (2 * s2)) ./ sqrt(2 * pi * s2)
            # The two ordered weights arrays read the weights, as every other line does (#2875).
            @test at(p, "Mean - GMD") ≈ mu_w - OrderedWeightsArray(; w = v)(fin)
            @test !(at(p, "Mean - GMD") ≈ mu_w - OrderedWeightsArray()(fin))
            @test at(p, "Tail Gini") ≈
                  -OrderedWeightsArray(; owa = OrderedWeightsArrayTailGini(), w = v)(fin)
            @test !any(s -> occursin("unweighted", s[:label]), p.series_list)
        end
        PLT = Base.get_extension(PortfolioOptimisers, :PortfolioOptimisersPlotsExt)
        # The label of a tail measure states its level. It rounds the tail, so a level close to
        # one is not 100 % (#3201).
        for (a, txt) in
            (0.05 => "95.0", 0.01 => "99.0", 0.025 => "97.5", 0.0005 => "99.95",
             0.0001 => "99.99", 0.00001 => "99.999", 0 => "100.0", 0.05f0 => "95.0",
             1 // 40 => "97.5")
            vals, labels = PLT.performance_summary_figures(performance_summary(fin;
                                                                               alpha = a))
            @test "$(txt)% CVaR %" in labels
            p = plot_drawdowns(fin; ts = 1:length(fin), alpha = a)
            @test count(s -> startswith(string(s[:label]), "$(txt)% "), p.series_list) == 4
            p = plot_histogram(fin; alpha = a, alpha_i = a / 10)
            @test count(s -> startswith(string(s[:label]), "$(txt)% "), p.series_list) == 5
        end
        @test PLT.confidence_percent(1) == 0
        @test PLT.confidence_percent(1 / 3) == 66.6667
        for (k, txt) in (0.004 => "0.004", 0.125 => "0.125", 0.3 => "0.3")
            for p in (plot_drawdowns(fin; ts = 1:length(fin), kappa = k),
                      plot_histogram(fin; kappa = k))
                @test any(s -> occursin("($(txt)):", string(s[:label])), p.series_list)
            end
        end

        # A plain `Weights`, which `eweights` also gives, has no bias correction, so the figure
        # raises, as every other moment of the library does (ADR 0087).
        @test_throws ArgumentError plot_histogram(ret; rw = eweights(T, 0.05))
        @test_throws ArgumentError std(SimpleVariance(; w = eweights(T, 0.05)), ret)
        # A dynamic rule obeys the same rule, so its method gives a type with a correction.
        @test_throws ArgumentError plot_histogram(ret; rw = PlainPlotWeights())
        p = plot_histogram(ret; rw = AnalyticPlotWeights())
        @test same(p, plot_histogram(ret; rw = aweights(collect(eweights(T, 0.05)))))
        # The keyword takes observation weights alone, so a plain vector is refused by name.
        @test_throws TypeError plot_histogram(ret; rw = collect(wv))
        @test_throws TypeError plot_drawdowns(ret; ts = 1:T, rw = collect(wv))
        # The bins are weighted. Two bins of width 0.5 hold the weights 3 and 7 of 10.
        p = plot_histogram([0.0, 0.1, 0.2, 0.9]; rw = aweights([1.0, 1.0, 1.0, 7.0]),
                           bins = 2)
        @test maximum(filter(isfinite, p.series_list[1][:y])) ≈ 0.7 / 0.5
        # A figure with no weight on a finite return has no value, so it draws the axes alone.
        lone = aweights([1.0, 0.0, 0.0])
        @test isempty(plot_histogram([NaN, 0.01, 0.02]; rw = lone).series_list)

        # The drawdown figure read the returns whole. Its curves were `NaN` from the first
        # absent return on, with no axis limits, and its tail lines had a wrong finite value.
        for compound in (false, true), rw in (nothing, aweights(wv))
            v = isnothing(rw) ? nothing : rw[obs]
            p = plot_drawdowns(ret_nan; ts = 1:T, compound = compound, rw = rw)
            q = plot_drawdowns(fin; ts = 1:length(fin), compound = compound, rw = v)
            @test [s[:label] for s in p.series_list] == [s[:label] for s in q.series_list]
            @test [level(p, k) for k in ("Average", "Ulcer", "% DaR", "RLDaR")] ==
                  [level(q, k) for k in ("Average", "Ulcer", "% DaR", "RLDaR")]
            for i in 1:2
                @test isnan.(p.series_list[i][:y]) == .!obs
                @test p.series_list[i][:y][obs] == q.series_list[i][:y]
            end
            @test all(isfinite, p[2][:yaxis][:lims])
            # Each drawdown measure that holds observation weights reads them.
            rs = if compound
                ("Average" => RelativeAverageDrawdown(; w = v),
                 "Ulcer" => RelativeUlcerIndex(; w = v),
                 "% DaR" => RelativeDrawdownatRisk(; w = v),
                 "% CDaR" => RelativeConditionalDrawdownatRisk(; w = v),
                 "Maximum" => RelativeMaximumDrawdown(),
                 "% EDaR" => RelativeEntropicDrawdownatRisk(; w = v),
                 "% RLDaR" => RelativeRelativisticDrawdownatRisk(; w = v))
            else
                ("Average" => AverageDrawdown(; w = v), "Ulcer" => UlcerIndex(; w = v),
                 "% DaR" => DrawdownatRisk(; w = v),
                 "% CDaR" => ConditionalDrawdownatRisk(; w = v),
                 "Maximum" => MaximumDrawdown(),
                 "% EDaR" => EntropicDrawdownatRisk(; w = v),
                 "% RLDaR" => RelativisticDrawdownatRisk(; w = v))
            end
            for (k, r) in rs
                @test level(p, k) ≈ -100 * r(fin)
            end
        end
        for p in (plot_drawdowns([NaN, NaN]; ts = 1:2),
                  plot_drawdowns([NaN, 0.01, 0.02]; ts = 1:3, rw = lone))
            @test length(p.subplots) == 2 && isempty(p.series_list)
        end
    end

    @testset "plot_network" begin
        ne = NetworkEstimator()
        @test is_plot(plot_network(ne, X, nx))
    end
    @testset "plot_exogenous_graph (#2287)" begin
        EXT = Base.get_extension(PortfolioOptimisers, :PortfolioOptimisersPlotsExt)
        # A supply chain with an edge over a layer, a source that moves to its target, a cycle
        # with a self-loop, a second component that is one cycle, and a node with no edge.
        nodes = ["Phone", "Chip", "Wafer", "Car", "Steel", "Glass", "X1", "X2", "X3",
                 "Alone"]
        edges = [("Wafer", "Chip", 1.0), ("Chip", "Phone", 0.6), ("Wafer", "Phone", 0.2),
                 ("Glass", "Phone", 0.5), ("Chip", "Car", 0.3), ("Car", "Steel", 0.8),
                 ("Steel", "Car", -0.1), ("Steel", "Steel", 0.4), ("X1", "X2", 1.0),
                 ("X2", "X3", 1.0), ("X3", "X1", 0.5)]
        g = ExogenousGraph(; nodes = nodes, edges = edges)
        x, y = EXT.layered_layout(g)
        at = Dict(name => k for (k, name) in enumerate(nodes))
        lay(name) = x[at[name]]
        @test lay.(["Wafer", "Chip", "Phone", "Car", "Steel"]) == [1, 2, 3, 3, 4]
        # The other rule would put `Glass` at layer 1.
        @test lay("Glass") == 2
        @test lay.(["X1", "X2", "X3"]) == [1, 2, 3]
        # No two nodes share a point, and the components do not overlap.
        @test allunique(zip(x, y))
        comp(names) = extrema(y[at[name]] for name in names)
        main = comp(nodes[1:6])
        ring = comp(["X1", "X2", "X3"])
        @test main[1] > ring[2] > y[at["Alone"]]
        # The layout is the same for the same graph.
        @test EXT.layered_layout(g) == (x, y)
        # A straight edge, a bowed one over a layer, a reciprocal pair on two sides, a ring.
        path(s, t, r = false) = EXT.graph_edge_path(x, y, at[s], at[t], r)
        @test length(path("Wafer", "Chip")[1]) == 2
        @test length(path("Wafer", "Phone")[1]) == 25
        _, py = path("Car", "Steel", true)
        _, qy = path("Steel", "Car", true)
        mid(p) = p[13]
        centre = (y[at["Car"]] + y[at["Steel"]]) / 2
        @test (mid(py) - centre) * (mid(qy) - centre) < 0
        rx, ry = path("Steel", "Steel")
        @test rx[1] ≈ rx[end] && ry[1] ≈ ry[end] && all(>=(y[at["Steel"]] - 1e-12), ry)
        # A bow over many layers stays within a row of its ends.
        ly = EXT.graph_edge_path([1.0, 41.0], [0.0, 0.0], 1, 2, false)[2]
        @test 0.7 < maximum(abs, ly) <= 0.75
        # A barycentre sweep removes the one crossing of two crossed edges.
        cross = ExogenousGraph(;
                               edges = [("a", "d", 1.0), ("b", "c", 1.0), ("a", "e", 1.0),
                                        ("b", "e", 1.0)])
        cx, cy = EXT.layered_layout(cross)
        pos = Dict(name => k for (k, name) in enumerate(cross.nodes))
        @test (cy[pos["a"]] - cy[pos["b"]]) * (cy[pos["d"]] - cy[pos["c"]]) > 0
        # A graph of one cycle and a graph with no edge have a layout.
        @test is_plot(plot_exogenous_graph(ExogenousGraph(; nodes = ["a", "b"],
                                                          A = zeros(2, 2))))
        # The figure: one series for the negative edges, and the node series of each group.
        plt = plot_exogenous_graph(g)
        @test is_plot(plt)
        n_nodes(p) = count(s -> s[:seriestype] == :scatter, p.series_list)
        @test n_nodes(plt) == 1
        @test any(s -> s[:linecolor] == StatsPlots.Plots.plot_color(:firebrick),
                  plt.series_list)
        @test n_nodes(plot_exogenous_graph(g;
                                           groups = Dict("Car" => "Auto", "Chip" => "Tech"))) ==
              3
        # The returns data: the graph in force at the last row, by name, and a union.
        h = ExogenousGraph(; edges = [("Phone", "Car", 1.0)])
        rdg = ReturnsResult(; nx = ["Phone", "Car"], X = rand(6, 2),
                            ng = ["supply", "peers"],
                            G = [ExogenousGraphSeries(; ts = [1, 4], graphs = [h, g]), h])
        n_labels(p) = length(p.subplots[1][:annotations])
        @test n_labels(plot_exogenous_graph(rdg, "supply")) == 10
        @test n_labels(plot_exogenous_graph(PortfolioOptimisers.port_opt_view(rdg, 1:3, :),
                                            "supply")) == 2
        @test n_labels(plot_exogenous_graph(rdg, GraphUnion(; ng = ["supply", "peers"]))) ==
              10
        @test n_nodes(plot_exogenous_graph(rdg, "supply")) == 2
        @test n_nodes(plot_exogenous_graph(rdg, "peers")) == 1
        @test_throws ArgumentError plot_exogenous_graph(rdg)
        one_graph = ReturnsResult(; nx = ["Phone", "Car"], X = rand(6, 2), ng = ["supply"],
                                  G = [h])
        @test is_plot(plot_exogenous_graph(one_graph; title = "Supply"))
        # The limits.
        @test_throws ArgumentError plot_exogenous_graph(g; max_nodes = 9)
        @test_throws ArgumentError plot_exogenous_graph(g; max_edges = 10)
        @test is_plot(plot_exogenous_graph(g; max_nodes = 10, max_edges = 11))
    end

    @testset "plot_centrality" begin
        cte = CentralityEstimator()
        @test is_plot(plot_centrality(cte, X, nx; N = 20, percentage = true))
    end

    @testset "plot_correlation" begin
        @test is_plot(plot_correlation(sigma, nx))
        C = sigma ./ (sqrt.(diag(sigma)) .* sqrt.(diag(sigma))')
        @test is_plot(plot_correlation(C, nx))
    end

    @testset "plot_mu" begin
        @test is_plot(plot_mu(mu))
        @test is_plot(plot_mu(pr.mu, rd.nx))
    end

    @testset "plot_sigma" begin
        @test is_plot(plot_sigma(sigma))
        @test is_plot(plot_sigma(pr.sigma, rd.nx))
        @test is_plot(plot_sigma(sigma; variance = true))
    end

    @testset "plot_factor_loadings" begin
        @test is_plot(plot_factor_loadings(f_pr))
        @test is_plot(plot_factor_loadings(f_pr, rd.nx, rd.nf))
        @test is_plot(plot_factor_loadings(f_pr, rd))
    end

    @testset "plot_factor_sigma" begin
        @test is_plot(plot_factor_sigma(f_pr.f_sigma, rd.nf))
        @test is_plot(plot_factor_sigma(f_pr))
        @test is_plot(plot_factor_sigma(f_pr, rd.nf))
        @test is_plot(plot_factor_sigma(f_pr, rd))
    end

    @testset "plot_eigenspectrum" begin
        @test is_plot(plot_eigenspectrum(sigma))
        @test is_plot(plot_eigenspectrum(sigma; n_obs = T, reference = true))
    end

    @testset "plot_rolling_measure" begin
        # use return-based risk measure (CVaR), not covariance-based (Variance)
        @test is_plot(plot_rolling_measure(r_cvr, w, X))
        @test is_plot(plot_rolling_measure(r_cvr, w, X; window = 20))
        # The method rolls the series through `rolling_window_measure` rather than through a
        # second copy of the loop, so a `window` longer than the sample now raises. It used
        # to give an empty vector of risks and an empty plot, which the neighbouring
        # docstring already called a caller error (#770).
        @test is_plot(plot_rolling_measure(r_cvr, w, X; window = size(X, 1)))
        @test_throws DomainError plot_rolling_measure(r_cvr, w, X; window = size(X, 1) + 1)
    end

    @testset "plot_cv_scores" begin
        scores = [0.5, 0.6, 0.55, 0.52, 0.58]
        @test is_plot(plot_cv_scores(scores))
        @test is_plot(plot_cv_scores(scores, string.(1:5)))
    end

    @testset "plot_turnover" begin
        K = 6
        w_series = [normalize(abs.(randn(rng, N)), 1) for _ in 1:K]
        @test is_plot(plot_turnover(w_series))
        @test is_plot(plot_turnover(w_series; ts = 1:K))
        # #937 moved the sum out of the extension and into `calc_turnover`, so the plot now
        # draws a verb rather than computing one. The series it draws is unchanged: the
        # expression below is the one the extension carried inline before the move.
        expected = [sum(abs, w_series[t] .- w_series[t - 1]) for t in 2:K]
        @test PortfolioOptimisers.calc_turnover(w_series)[2:end] ≈ expected
        @test plot_turnover(w_series).series_list[1][:y] ≈ expected
        @test plot_turnover(w_series).series_list[1][:x] == 2:K
    end

    @testset "plot_factor_mu" begin
        @test is_plot(plot_factor_mu(f_pr.f_mu))
        @test is_plot(plot_factor_mu(f_pr.f_mu, rd.nf))
        @test is_plot(plot_factor_mu(f_pr))
        @test is_plot(plot_factor_mu(f_pr, rd.nf))
        @test is_plot(plot_factor_mu(f_pr, rd))
    end

    @testset "Factor entry points guard the factor block" begin
        # `pr` is an `EmpiricalPrior` result, so it has no factor block. Each of the six
        # prior-taking factor entry points must reach `assert_prior_regression` and throw
        # its message. This is a falsification witness for two distinct pre-fix behaviours:
        # `plot_factor_loadings` did check, but threw a bare `ArgumentError` whose message
        # named neither the cause nor the remedy; `plot_factor_sigma` and `plot_factor_mu`
        # had the check written but *unreachable*, because their optional axis-name argument
        # defaulted to a size taken off the missing block — `1:size(pr.f_sigma, 1)` and
        # `1:length(pr.f_mu)` — which Julia evaluates before the body, so the one-argument
        # form died on `size(::Nothing, ::Int64)` / `length(::Nothing)` instead.
        @test isnothing(pr.rr)
        @test isnothing(pr.f_pr)
        for f in (plot_factor_loadings, plot_factor_sigma, plot_factor_mu)
            @test_throws PortfolioOptimisers.IsNothingError f(pr)
            @test_throws PortfolioOptimisers.IsNothingError f(pr, rd)
        end

        # The plotting lead names the entry point and its matrix-arity escape hatch; the
        # shared tail names the one cause and the one remedy, and is the same string the
        # estimator consumers get, so the two cannot drift apart on the diagnosis.
        err = try
            plot_factor_loadings(pr)
        catch e
            e
        end
        @test occursin("`plot_factor_loadings` draws the regression loadings `rr.M`",
                       err.msg)
        @test occursin("plot_factor_loadings(M, nx, nf)", err.msg)
        @test occursin(PortfolioOptimisers.prior_regression_remedy, err.msg)
        # …and it does *not* claim the caller is an estimator, which is the default lead.
        @test !occursin("this estimator projects factor moments", err.msg)

        err_mu = try
            plot_factor_mu(pr, rd)
        catch e
            e
        end
        @test occursin("`plot_factor_mu` draws the factor expected returns `f_pr.mu`",
                       err_mu.msg)
        @test occursin(PortfolioOptimisers.prior_regression_remedy, err_mu.msg)
    end

    @testset "plot_benchmark" begin
        B_vec = randn(rng, T)
        @test is_plot(plot_benchmark(w, X, B_vec))
        # VecVecNum form: vector of benchmark return vectors
        @test is_plot(plot_benchmark(w, X, [B_vec, randn(rng, T)]))
    end

    @testset "#2952: a cumulative return continues after an absent return" begin
        # Each curve was `NaN` from the first absent return on.
        ret = X * w
        gap = copy(ret)
        gap[[7, 8]] .= NaN
        gap[40] = Inf
        obs = isfinite.(gap)
        ys(p) = [s[:y] for s in p.series_list]
        function broken(y, compound)
            return isnan.(y) == .!obs && y[obs] == cumulative_returns(gap[obs], compound)
        end
        for compound in (false, true)
            y = only(ys(plot_portfolio_cumulative_returns(gap; ts = 1:T,
                                                          compound = compound)))
            @test broken(y, compound)
            # The break holds the value before it.
            @test y[9] ≈ (compound ? y[6] * (1 + gap[9]) : y[6] + gap[9])
            # A complete series does not move.
            y0 = cumulative_returns(ret, compound)
            @test only(ys(plot_portfolio_cumulative_returns(ret; ts = 1:T,
                                                            compound = compound))) == y0
            # Each series of a vector reads its own absent returns.
            y1, y2 = ys(plot_portfolio_cumulative_returns([gap, ret]; ts = 1:T,
                                                          compound = compound))
            @test broken(y1, compound) && y2 == y0
            for (a, b) in ((gap, ret), (ret, gap))
                y1, y2, y3 = ys(plot_benchmark(a, [b, ret]; ts = 1:T, compound = compound))
                @test y3 == y0
                @test if a === gap
                    (broken(y1, compound) && y2 == y0)
                else
                    (y1 == y0 && broken(y2, compound))
                end
            end
            # An asset that lists late starts at its first return, one with a gap continues,
            # and a delisted one stops.
            Xg = copy(X)
            Xg[1:9, 1] .= NaN
            Xg[20:24, 2] .= NaN
            Xg[50:end, 3] .= NaN
            p = plot_asset_cumulative_returns(w, Xg; nx = nx, N = N, compound = compound)
            Y = Dict(s[:label] => s[:y] for s in p.series_list)
            Z = calc_net_asset_returns(w, X)
            for i in 1:N
                o = isfinite.(Xg[:, i])
                @test isnan.(Y[nx[i]]) == .!o
                @test Y[nx[i]][o] ≈ cumulative_returns(Z[o, i], compound)
            end
        end
        # A population draws the lines of each member. The figure had no line.
        fold = predict(res, rd)
        pop = PopulationPredictionResult(; pred = [fold, fold])
        q = plot_asset_cumulative_returns(fold; N = 3)
        p = plot_asset_cumulative_returns(pop; N = 3, linewidth = 5)
        @test length(q.series_list) == 4
        @test ys(p) == [ys(q); ys(q)]
        @test [s[:label] for s in p.series_list] ==
              ["$(PortfolioOptimisers.population_path_key(fold, k)), $(s[:label])"
               for k in 1:2 for s in q.series_list]
        @test all(s -> s[:linewidth] == 5, p.series_list)
        # A series with no finite return draws no value.
        @test all(isnan, only(ys(plot_portfolio_cumulative_returns([NaN, NaN]; ts = 1:2))))
    end

    @testset "plot_coskewness" begin
        sk = randn(rng, N, N^2)
        @test is_plot(plot_coskewness(sk))
        @test is_plot(plot_coskewness(sk, nx))
    end

    @testset "plot_cokurtosis" begin
        kt_raw = randn(rng, N^2, N^2)
        kt = kt_raw * kt_raw'
        @test is_plot(plot_cokurtosis(kt))
        @test is_plot(plot_cokurtosis(kt; heatmap = true))
    end

    @testset "plot_prior" begin
        @test is_plot(plot_prior(pr))
        @test is_plot(plot_prior(pr, rd))
    end

    @testset "Optimisation-based dispatch" begin
        @test !isnothing(res)

        @test is_plot(plot_asset_cumulative_returns(res, rd))
        @test is_plot(plot_composition(res, rd))
        @test is_plot(plot_composition(res, pr))
        @test is_plot(plot_risk_contribution(r_cvr, res, rd))
        @test is_plot(plot_risk_contribution(r_cvr, res, pr))
        @test is_plot(plot_drawdowns(res, rd))
        @test is_plot(plot_histogram(res, rd))
        @test is_plot(plot_rolling_measure(r_cvr, res, rd))
        @test is_plot(plot_prior(res))
        @test is_plot(plot_prior(res, rd))
        # default r=Variance() has no sigma; pass CVaR which computes from returns
        @test is_plot(plot_portfolio_dashboard(res, rd; r = r_cvr))
        @test is_plot(plot_measures([res], pr))
    end

    @testset "Cross-validation dispatch" begin
        mr    = MeanRisk(; opt = JuMPOptimiser(; slv = slv))
        mpred = cross_val_predict(mr, rd, IndexWalkForward(80, 40))

        @test is_plot(plot_portfolio_cumulative_returns(mpred))
        @test is_plot(plot_drawdowns(mpred))
        @test is_plot(plot_histogram(mpred))
        @test is_plot(plot_rolling_measure(r_cvr, mpred))
        @test is_plot(plot_composition(mpred))
        @test is_plot(plot_weight_stability(mpred))
        @test is_plot(plot_turnover(mpred))
        @test is_plot(plot_cv_dashboard(mpred))

        # A failed fold has `NaN` weights and `NaN` returns, and every figure still draws. No
        # allocation meets a lower bound of 0.6 on every asset, so every fold fails.
        bad = cross_val_predict(MeanRisk(;
                                         opt = JuMPOptimiser(; slv = slv,
                                                             wb = WeightBounds(; lb = 0.6,
                                                                               ub = 1.0))),
                                rd, IndexWalkForward(80, 40))
        @test all(f -> isa(f.res.retcode, OptimisationFailure), bad.pred)
        @test isempty(plot_histogram(bad).series_list)
        @test isempty(plot_weight_stability(bad).series_list)
        @test is_plot(plot_cv_dashboard(bad))
        # A failed fold holds no weight, so the boxes of a path with one equal the boxes of the
        # path without it.
        mixed = MultiPeriodPredictionResult(;
                                            pred = [mpred.pred[1]; bad.pred[2];
                                                    mpred.pred[3:end]])
        kept = MultiPeriodPredictionResult(; pred = [mpred.pred[1]; mpred.pred[3:end]])
        ys(p) = [s[:y] for s in p.series_list]
        @test isequal(ys(plot_weight_stability(mixed)), ys(plot_weight_stability(kept)))
        # The curve of a path breaks over a failed fold, and the later folds draw (#2952).
        y = only(ys(plot_portfolio_cumulative_returns(mixed)))
        o = isfinite.(mixed.mrd.X)
        @test any(!, o) && o[end]
        @test isnan.(y) == .!o
        @test y[o] == only(ys(plot_portfolio_cumulative_returns(kept)))
        # A population draws one curve for each member, under the key of the member.
        pop = PopulationPredictionResult(; pred = [mpred, bad])
        pc = plot_portfolio_cumulative_returns(pop)
        @test length(pc.series_list) == 2
        @test isequal(pc.series_list[1][:y],
                      plot_portfolio_cumulative_returns(mpred).series_list[1][:y])
        @test all(isnan, pc.series_list[2][:y])
        @test [s[:label] for s in pc.series_list] ==
              [string(PortfolioOptimisers.population_path_key(p, k))
               for (k, p) in enumerate(pop.pred)]
        # A series attribute reaches each curve of a population, as it reaches the curve of a
        # path, and the curve keeps the key of its member as its label.
        pk = plot_portfolio_cumulative_returns(pop; linewidth = 5, linestyle = :dash)
        @test all(s -> s[:linewidth] == 5 && s[:linestyle] === :dash, pk.series_list)
        @test [s[:label] for s in pk.series_list] == [s[:label] for s in pc.series_list]
        @test isempty(plot_weight_stability(PopulationPredictionResult(; pred = [bad])).series_list)
        # The drawdowns and the histogram of a population read the mean of the return series of
        # its members, so two copies of one path draw the figures of that path.
        pop2 = PopulationPredictionResult(; pred = [mpred, mpred])
        for f in (plot_drawdowns, plot_histogram)
            @test isequal(f(pop2).series_list[1][:y], f(mpred).series_list[1][:y])
        end
        # The mean at an observation reads the members that have a return there. So a failed
        # fold, or a path of failed folds, takes no observation from the other members, and an
        # observation that no member has stays absent.
        rolling_cvar(p) = plot_rolling_measure(r_cvr, p; window = 20)
        # The rolling figure of a path has a gap at each window that holds a row of the failed
        # fold, for a tail, a moment and a drawdown measure.
        touch = [any(!, view(o, (t - 19):t)) for t in 20:length(o)]
        for r in (r_cvr, LowOrderMoment(), MaximumDrawdown())
            yr = only(ys(plot_rolling_measure(r, mixed; window = 20)))
            y0 = only(ys(plot_rolling_measure(r, mpred; window = 20)))
            @test isnan.(yr) == touch
            @test yr[.!touch] == y0[.!touch]
        end
        pop_of(ps...) = PopulationPredictionResult(; pred = [ps...])
        same(a, b) = length(a) == length(b) &&
                     all(((x, y),) -> isequal(isfinite.(x), isfinite.(y)) &&
                                      isapprox(filter(isfinite, x), filter(isfinite, y)),
                         zip(a, b))
        for f in (plot_drawdowns, plot_histogram, rolling_cvar)
            full = ys(f(mpred))
            @test all(p -> same(ys(f(p)), full),
                      (pop_of(mpred, mixed), pop_of(mixed, mpred), pop_of(mpred, bad)))
            @test isequal(ys(f(pop_of(mixed, mixed))), ys(f(mixed)))
        end
        @test isempty(plot_histogram(pop_of(bad, bad)).series_list)
        # At an observation that two different members have, the mean is the plain mean. A
        # population builds each path again from its folds, so the folds hold the half.
        half = MultiPeriodPredictionResult(;
                                           pred = map(mpred.pred) do p
                                               x = p.rd.X ./ 2
                                               rdh = PortfolioOptimisers.rebuild_struct(p.rd,
                                                                                        (;
                                                                                         X = x))
                                               return PredictionResult(; res = p.res,
                                                                       rd = rdh)
                                           end)
        ph = ys(plot_drawdowns(pop_of(mpred, half, bad)))[1]
        @test ph ≈ 3 / 4 * ys(plot_drawdowns(mpred))[1]
    end

    @testset "plot_efficient_frontier" begin
        # Frontier result (VecVecNum weights)
        mr_f  = MeanRisk(; opt = JuMPOptimiser(; slv = slv, ret = ArithmeticReturn(; settings = JuMPReturnsSettings(; lb = Frontier(; N = 8)))))
        res_f = optimise(mr_f, rd)
        @test is_plot(plot_efficient_frontier(res_f, rd))
        @test is_plot(plot_efficient_frontier(res_f, pr))
        @test is_plot(plot_efficient_frontier(res_f, rd; min_risk = false,
                                              max_score = false))
        # Vector-of-results form
        mr1  = MeanRisk(; opt = JuMPOptimiser(; slv = slv))
        res1 = optimise(mr1, rd)
        mr2  = MeanRisk(; opt = JuMPOptimiser(; slv = slv), r = ConditionalValueatRisk())
        res2 = optimise(mr2, rd)
        @test is_plot(plot_efficient_frontier([res1, res2], rd))
        # A result that holds no prior has nothing to reduce. Measures that read the weights
        # alone draw their points, and one that reads a series refuses by its own message.
        bare(v) = NaiveOptimisationResult(; pr = nothing, wb = nothing,
                                          retcode = OptimisationSuccess(), w = v,
                                          fb = nothing)
        vs = [collect(w), fill(1 / N, N)]
        rv = Variance(; sigma = cov(X))
        p = plot_efficient_frontier(bare.(vs), rd; x = rv, y = rv, c = rv, factory = false,
                                    min_risk = false, max_score = false)
        xs = reduce(vcat, [s[:x] for s in p.series_list])
        @test extrema(filter(isfinite, xs)) == extrema(rv.(vs))
        @test_throws IsNothingError plot_efficient_frontier(bare.(vs), rd; x = rv,
                                                            y = r_cvr, c = rv,
                                                            factory = false)
    end

    @testset "#2940: a star of the frontier marks a portfolio with a finite measure" begin
        # The weights are fixed, so no solve decides which portfolio is the best one. A
        # portfolio that holds nothing is cash, whose ratio is `0 / 0`, and a portfolio that
        # failed to solve has `NaN` weights. `argmin` and `argmax` return the position of a
        # `NaN`, so each of the two took a star.
        prf = prior(EmpiricalPrior(), ReturnsResult(; nx = nx, X = X))
        cash = zeros(N)
        failed = fill(NaN, N)
        held = [collect(w), fill(1 / N, N)]
        score = [expected_risk(ExpectedReturn(), v, prf) /
                 expected_risk(PortfolioOptimisers.factory(Variance(), prf), v, prf)
                 for v in held]
        best = held[argmax(score)]
        point(v) = (expected_risk(PortfolioOptimisers.factory(Variance(), prf), v, prf),
                    expected_risk(ExpectedReturn(), v, prf))
        stars(p) = Dict(s[:label] => (only(s[:x]), only(s[:y]))
                        for s in p.series_list if s[:markershape] === :star5)
        max_label(p) = only(k for k in keys(stars(p)) if startswith(k, "Max "))
        same_point(a, b) = isapprox(collect(a), collect(b); rtol = 1e-10, atol = 1e-15)
        least = held[argmin([first(point(v)) for v in held])]
        # Cash has the least risk, a finite zero, and no score.
        p = plot_efficient_frontier([cash, held...], prf)
        @test length(stars(p)) == 2
        @test same_point(stars(p)["Min Risk"], (0.0, 0.0))
        @test same_point(stars(p)[max_label(p)], point(best))
        # A failed point takes neither star.
        p = plot_efficient_frontier([held..., failed], prf)
        @test length(stars(p)) == 2
        @test same_point(stars(p)["Min Risk"], point(least))
        @test same_point(stars(p)[max_label(p)], point(best))
        # With no finite score there is no best score, and with no finite point no star at all,
        # so the legend names none.
        @test collect(keys(stars(plot_efficient_frontier([cash, cash], prf)))) ==
              ["Min Risk"]
        @test isempty(stars(plot_efficient_frontier([failed, failed], prf)))
        # The measure of an axis can be the one with no value: a star has no place there.
        ext = Base.get_extension(PortfolioOptimisers, :PortfolioOptimisersPlotsExt)
        p = ext.efficient_frontier_plot([1.0, 2.0, 3.0], [NaN, 5.0, 6.0], [9.0, 7.0, Inf],
                                        "x", "y", "c")
        @test stars(p) == Dict("Min Risk" => (2.0, 5.0), "Max c" => (2.0, 5.0))
    end

    @testset "plot_performance_summary" begin
        @test is_plot(plot_performance_summary(w, X))
        @test is_plot(plot_performance_summary(w_rd, rd))
        mr_p  = MeanRisk(; opt = JuMPOptimiser(; slv = slv))
        res_p = optimise(mr_p, rd)
        @test is_plot(plot_performance_summary(res_p, rd))
        mpred_p = cross_val_predict(mr_p, rd, IndexWalkForward(80, 40))
        @test is_plot(plot_performance_summary(mpred_p))
        # The four bars of #1184: a benchmark fills three of them, the held path the fourth,
        # and the empty `NaN` bars of a bare series still draw.
        bench = fill(0.001, length(mpred_p.mrd.X))
        @test is_plot(plot_performance_summary(mpred_p; benchmark = bench))
        @test is_plot(plot_performance_summary(w, X; benchmark = fill(0.001, size(X, 1))))
        ps_b = performance_summary(mpred_p; benchmark = bench)
        @test all(isfinite,
                  (ps_b.excess_return, ps_b.tracking_error, ps_b.information_ratio,
                   ps_b.turnover))
        @test is_plot(plot_performance_summary(ps_b))
        # A prediction over returns data with a benchmark draws the three excess bars with
        # no keyword, as its summary reads them, and `benchmark = nothing` empties them
        # again (#1664).
        rd_b = ReturnsResult(; nx = rd.nx, X = rd.X, ts = rd.ts, nb = ["M"],
                             B = fill(0.001, size(rd.X, 1)))
        pred_b = cross_val_predict(EqualWeighted(), rd_b, IndexWalkForward(80, 40))
        ps_d = performance_summary(pred_b)
        @test all(isfinite,
                  (ps_d.excess_return, ps_d.tracking_error, ps_d.information_ratio))
        @test isequal(plot_performance_summary(pred_b).series_list[1][:y],
                      plot_performance_summary(ps_d).series_list[1][:y])
        ps_n = performance_summary(pred_b; benchmark = nothing)
        @test isnan(ps_n.excess_return)
        @test isequal(plot_performance_summary(pred_b; benchmark = nothing).series_list[1][:y],
                      plot_performance_summary(ps_n).series_list[1][:y])
        # Many entries draw one panel for each figure, with one bar for each entry, and an
        # extra measure draws a panel of its own (#1934). The label names the keys of the
        # entry that are not `nothing`.
        p_many = plot_performance_summary([pred_b, mpred_p]; names = ["b", "mr"],
                                          measures = [:mdd => MaximumDrawdown()],
                                          size = (900, 900))
        @test length(p_many.subplots) == 12
        @test p_many.subplots[12][:title] == "mdd"
        @test p_many.subplots[1][:xaxis][:ticks][2] == ["b", "mr"]
        ppop = cross_val_predict(EqualWeighted(), rd,
                                 CombinatorialCrossValidation(; n_folds = 4,
                                                              n_test_folds = 2))
        p_pop = plot_performance_summary(performance_summary(ppop))
        @test p_pop.subplots[1][:xaxis][:ticks][2][1] == "path 1"
        pext = Base.get_extension(PortfolioOptimisers, :PortfolioOptimisersPlotsExt)
        two = performance_summary([w, w], X)
        @test pext.performance_summary_entry_labels(two) == ["member 1", "member 2"]
        # A summary built by hand with no key labels each entry by its position.
        named = performance_summary([X * w])
        unnamed = PerformanceSummaryResult([nothing],
                                           (getfield(named, f)
                                            for f in
                                                fieldnames(PerformanceSummaryResult)[2:end])...)
        @test pext.performance_summary_entry_labels(unnamed) == ["Entry 1"]
        # The rule of a constant series goes to the summary and not to the bars (#3071).
        ps_flat = performance_summary(X * w; constant = EveryPlottedConstant())
        @test iszero(ps_flat.ann_volatility)
        y_flat = plot_performance_summary(X * w; constant = EveryPlottedConstant()).series_list[1][:y]
        @test isequal(y_flat, plot_performance_summary(ps_flat).series_list[1][:y])
        @test !isequal(y_flat, plot_performance_summary(X * w).series_list[1][:y])
        # One entry with an extra measure draws one bar more.
        p_one = plot_performance_summary(X * w; measures = [:mdd => MaximumDrawdown()])
        @test length(p_one[1][:xaxis][:ticks][2]) == 12
    end

    @testset "plot_rolling_drawdowns" begin
        @test is_plot(plot_rolling_drawdowns(w, X))
        @test is_plot(plot_rolling_drawdowns(w_rd, rd))
        @test is_plot(plot_rolling_drawdowns(w, X; window = 20))
        @test is_plot(plot_rolling_drawdowns(w, X; compound = true))
        mr_d  = MeanRisk(; opt = JuMPOptimiser(; slv = slv))
        res_d = optimise(mr_d, rd)
        @test is_plot(plot_rolling_drawdowns(res_d, rd))
        mpred_d = cross_val_predict(mr_d, rd, IndexWalkForward(80, 40))
        @test is_plot(plot_rolling_drawdowns(mpred_d))
    end

    @testset "Error dispatch – unsupported PredictionResult" begin
        mr   = MeanRisk(; opt = JuMPOptimiser(; slv = slv))
        raw  = cross_val_predict(mr, rd, KFold(; n_folds = 2)).pred
        pred = isa(raw[1], PredictionResult) ? raw[1] : raw[1].pred[1]

        @test is_plot(plot_asset_cumulative_returns(pred))
        @test_throws ArgumentError plot_risk_contribution(r_cvr, pred)
        @test_throws ArgumentError plot_factor_risk_contribution(r_cvr, pred)
    end
    @testset "A drifted fold plots its risk contributions (#769)" begin
        # The blanket refusal above is lifted for a fold that carries a Held Weights
        # record: that record keeps the fold's asset returns, which is exactly what the
        # refusal said a `PredictionResult` had lost.
        mr = MeanRisk(; opt = JuMPOptimiser(; slv = slv))
        raw = cross_val_predict(mr, rd, KFold(; n_folds = 2, wd = SelfFinancingDrift())).pred
        pred = isa(raw[1], PredictionResult) ? raw[1] : raw[1].pred[1]

        @test !isnothing(pred.hw)
        @test is_plot(plot_risk_contribution(r_cvr, pred))
        @test is_plot(plot_factor_risk_contribution(r_cvr, pred))
        @test is_plot(plot_risk_contribution(r_cvr, pred; percentage = false))

        # A fold whose result carries an Investable Mask: the record comes back on the
        # caller's universe and the fee stays on the investable one, so both figures view
        # the weights and the returns at the mask before they draw.
        Nm = size(rd.X, 2)
        km = 3
        mu = collect(pr.mu)
        sigma = collect(pr.sigma)
        Xn = collect(pr.X)
        mu[km] = NaN
        sigma[km, :] .= NaN
        sigma[:, km] .= NaN
        Xn[:, km] .= NaN
        prn = LowOrderPrior(; X = Xn, mu = mu, sigma = sigma)
        fees_m = Fees(; tn = Turnover(; w = fill(1 / Nm, Nm), val = fill(0.001, Nm)))
        res_m = optimise(MeanRisk(; r = r_cvr,
                                  opt = JuMPOptimiser(; pe = prn, slv = slv, fees = fees_m)),
                         rd)
        Xm = copy(rd.X)
        Xm[:, km] .= NaN
        pred_m = predict(res_m, ReturnsResult(; nx = rd.nx, X = Xm, nf = rd.nf, F = rd.F),
                         collect((size(rd.X, 1) - 30):size(rd.X, 1));
                         wd = SelfFinancingDrift())
        @test PortfolioOptimisers.result_investable_mask(res_m)[km] == false
        @test is_plot(plot_risk_contribution(r_cvr, pred_m))
        @test is_plot(plot_factor_risk_contribution(r_cvr, pred_m))
    end
    @testset "Cross-sectional regression diagnostics (#798)" begin
        # Each figure draws one level-2 verb. The block is built by hand rather than fitted,
        # because the diagnostics read only the histories the block carries.
        rng_cs = MersenneTwister(798)
        Tc, Nc, Kc = 10, 8, 3
        Ms_cs = permutedims(randn(rng_cs, Tc, Nc, Kc), (2, 3, 1))
        csr_cs = CrossSectionalRegression(; f = 0.02 * randn(rng_cs, Tc, Kc),
                                          eps = 0.01 * randn(rng_cs, Tc, Nc),
                                          n = fill(Nc, Tc))
        csfm_cs = CrossSectionalFactorModel(; M = Ms_cs[:, :, Tc], b = zeros(Nc),
                                            csr = csr_cs, Ms = Ms_cs,
                                            rw = abs.(randn(rng_cs, Tc, Nc)) .+ 0.1,
                                            nf = ["value", "size", "momentum"], lag = 1)
        # `rr` and `f_pr` are the factor block and travel together, so the factor prior is
        # built alongside the loadings even though these figures never read it.
        fpr_cs = LowOrderPrior(; X = randn(rng_cs, Tc, Kc), mu = zeros(Kc),
                               sigma = Matrix(1.0 * I, Kc, Kc))
        pr_cs = LowOrderPrior(; X = randn(rng_cs, Tc, Nc), mu = zeros(Nc),
                              sigma = Matrix(1.0 * I, Nc, Nc), rr = csfm_cs, f_pr = fpr_cs)

        for plt in (plot_cross_sectional_regression_r2,
                    plot_cross_sectional_regression_adjusted_r2,
                    plot_cross_sectional_regression_aic, plot_cross_sectional_regression_bic,
                    plot_exposure_condition_number)
            @test is_plot(plt(csfm_cs))
            @test is_plot(plt(pr_cs))
        end
        for plt in (plot_cross_sectional_regression_t_stats, plot_exposure_vif)
            @test is_plot(plt(csfm_cs))
            @test is_plot(plt(pr_cs))
            @test is_plot(plt(csfm_cs; nf = ["a", "b", "c"]))
        end
        @test is_plot(plot_cross_sectional_regression_t_stat_exceedance_rate(csfm_cs))
        @test is_plot(plot_cross_sectional_regression_t_stat_exceedance_rate(pr_cs))
        @test is_plot(plot_cross_sectional_regression_t_stat_exceedance_rate(csfm_cs;
                                                                             threshold = 1,
                                                                             nf = ["a", "b",
                                                                                   "c"]))
        # A block that names no factor is labelled by position.
        bare = CrossSectionalFactorModel(; M = Ms_cs[:, :, Tc], b = zeros(Nc), csr = csr_cs,
                                         Ms = Ms_cs, lag = 1)
        @test is_plot(plot_exposure_vif(bare))
        # Each figure draws a view of the answer, labelled with the names the view keeps.
        PO = PortfolioOptimisers
        t_cs = PO.port_opt_view(cross_sectional_regression_t_stats(csfm_cs), [1, 3])
        for plt in (plot_cross_sectional_regression_t_stats, plot_exposure_vif,
                    plot_cross_sectional_regression_t_stat_exceedance_rate)
            r_cs = if plt === plot_exposure_vif
                PO.port_opt_view(exposure_vif(csfm_cs), [1, 3])
            else
                t_cs
            end
            @test is_plot(plt(r_cs))
        end
        p_tv = plot_cross_sectional_regression_t_stats(t_cs)
        @test [x[:label] for x in p_tv.series_list] == string.(t_cs.nf)
        @test isequal(p_tv.series_list[2][:y], t_cs.X[:, 2])
        # A prior result that carries no factor block names the remedy.
        no_rr = LowOrderPrior(; X = randn(rng_cs, Tc, Nc), mu = zeros(Nc),
                              sigma = Matrix(1.0 * I, Nc, Nc))
        @test_throws PortfolioOptimisers.IsNothingError plot_exposure_vif(no_rr)
        @test_throws PortfolioOptimisers.IsNothingError plot_cross_sectional_regression_r2(no_rr)
    end
    @testset "The four factor attribution plots" begin
        # A hand-built factor model block, so the plots are exercised without a panel fit. The two
        # factors sit in two families, and the block keeps every history the realised attribution
        # and its standard errors read.
        rng_fa = StableRNG(782_101)
        Ms_fa = Array{Float64, 3}(undef, 3, 2, 4)
        for t in 1:4
            Ms_fa[:, :, t] = [1.0 0.5+0.1*t; 1.0 -0.5; 1.0 1.5]
        end
        f_fa = randn(rng_fa, 4, 2) ./ 50
        eps_fa = randn(rng_fa, 4, 3) ./ 200
        csr_fa = CrossSectionalRegression(; f = f_fa, eps = eps_fa, n = [3, 3, 3, 3])
        rw_fa = fill(1 / 3, 4, 3)
        vs_fa = fill(1.0e-4, 4, 3)
        rr_fa = CrossSectionalFactorModel(; M = Ms_fa[:, :, 4], b = [0.001, 0.0005, 0.0012],
                                          csr = csr_fa, Ms = Ms_fa, vs = vs_fa,
                                          esigma = [1.2e-4, 1.8e-4, 1.6e-4], rw = rw_fa,
                                          bw = rw_fa, nf = ["market", "value"],
                                          fam = ["market", "style"], lag = 0)
        fpr_fa = LowOrderPrior(; X = f_fa, mu = vec(mean(f_fa; dims = 1)),
                               sigma = cov(f_fa))
        X_fa = f_fa * transpose(rr_fa.M) .+ eps_fa
        mu_fa = rr_fa.M * fpr_fa.mu .+ rr_fa.b
        sigma_fa = rr_fa.M * fpr_fa.sigma * transpose(rr_fa.M) + Diagonal(rr_fa.esigma)
        pr_fa = LowOrderPrior(; X = X_fa, mu = mu_fa, sigma = sigma_fa, rr = rr_fa,
                              f_pr = fpr_fa)
        w_fa = [0.5, 0.3, 0.2]
        fa_r = factor_attribution(w_fa, pr_fa, X_fa; se = true)
        fa_p = factor_attribution(w_fa, pr_fa)
        rd_fa = ReturnsResult(; nx = ["a", "b", "c"], X = X_fa, nf = ["market", "value"],
                              F = f_fa)
        for plt in (plot_attribution_vol_contrib, plot_attribution_mu_contrib,
                    plot_attribution_exposure, plot_attribution_mu_vs_vol)
            # Both axes, both sides, with and without a row limit.
            @test is_plot(plt(fa_r))
            @test is_plot(plt(fa_p))
            @test is_plot(plt(fa_r; by_family = true))
            @test is_plot(plt(fa_p; by_family = true))
            @test is_plot(plt(fa_r; N = 1))
            @test is_plot(plt(fa_r; rd = rd_fa))
            @test is_plot(plt(fa_r; nf = ["one", "two"]))
            @test_throws DomainError plt(fa_r; N = 0)
        end
        @test_throws DomainError plot_attribution_mu_contrib(fa_r; z = -1)
        # A block that names no family has no family axis to draw.
        no_fam = CrossSectionalFactorModel(; M = rr_fa.M, b = rr_fa.b, csr = csr_fa,
                                           Ms = Ms_fa, esigma = rr_fa.esigma, lag = 0)
        pr_nf = LowOrderPrior(; X = X_fa, mu = mu_fa, sigma = sigma_fa, rr = no_fam,
                              f_pr = fpr_fa)
        fa_nf = factor_attribution(w_fa, pr_nf)
        @test isnothing(fa_nf.fmbd)
        for plt in (plot_attribution_vol_contrib, plot_attribution_mu_contrib,
                    plot_attribution_exposure, plot_attribution_mu_vs_vol)
            @test_throws ArgumentError plt(fa_nf; by_family = true)
        end
    end
    @testset "Cross-sectional exposure diagnostics (#799)" begin
        # Each figure draws one level-2 verb. The block carries a benchmark weight history,
        # because the default weighting of the exposure group reads it.
        rng_ex = MersenneTwister(799)
        Te, Ne, Ke = 12, 8, 3
        Ms_ex = permutedims(randn(rng_ex, Te, Ne, Ke), (2, 3, 1))
        csr_ex = CrossSectionalRegression(; f = 0.02 * randn(rng_ex, Te, Ke),
                                          eps = 0.01 * randn(rng_ex, Te, Ne),
                                          n = fill(Ne, Te))
        csfm_ex = CrossSectionalFactorModel(; M = Ms_ex[:, :, Te], b = zeros(Ne),
                                            csr = csr_ex, Ms = Ms_ex,
                                            rw = abs.(randn(rng_ex, Te, Ne)) .+ 0.1,
                                            bw = fill(1 / Ne, Te, Ne),
                                            vs = abs.(randn(rng_ex, Te, Ne)) .+ 0.5,
                                            nf = ["value", "size", "momentum"], lag = 1)
        fpr_ex = LowOrderPrior(; X = randn(rng_ex, Te, Ke), mu = zeros(Ke),
                               sigma = Matrix(1.0 * I, Ke, Ke))
        pr_ex = LowOrderPrior(; X = randn(rng_ex, Te, Ne), mu = zeros(Ne),
                              sigma = Matrix(1.0 * I, Ne, Ne), rr = csfm_ex, f_pr = fpr_ex)

        for plt in (plot_exposure_correlation, plot_exposure_dispersion)
            @test is_plot(plt(csfm_ex))
            @test is_plot(plt(pr_ex))
            @test is_plot(plt(csfm_ex; nf = ["a", "b", "c"]))
            @test is_plot(plt(csfm_ex; weighting = nothing))
        end
        @test is_plot(plot_exposure_stability(csfm_ex; step = 3))
        @test is_plot(plot_exposure_stability(pr_ex; step = 3))
        @test is_plot(plot_exposure_stability(csfm_ex; step = 3, nf = ["a", "b", "c"],
                                              weighting = RegressionWeightMetric()))
        @test is_plot(plot_cumulative_exposure_ic(csfm_ex))
        @test is_plot(plot_cumulative_exposure_ic(pr_ex))
        @test is_plot(plot_cumulative_exposure_ic(csfm_ex; rank = false,
                                                  nf = ["a", "b", "c"]))
        @test is_plot(plot_exposure_distribution(csfm_ex))
        @test is_plot(plot_exposure_distribution(pr_ex; factor = 2))
        @test is_plot(plot_exposure_distribution(csfm_ex; factor = 3, observation = 4,
                                                 nf = ["a", "b", "c"]))
        # A block that names no factor is labelled by position.
        bare_ex = CrossSectionalFactorModel(; M = Ms_ex[:, :, Te], b = zeros(Ne),
                                            csr = csr_ex, Ms = Ms_ex, lag = 1)
        @test is_plot(plot_exposure_correlation(bare_ex; weighting = nothing))
        @test is_plot(plot_exposure_distribution(bare_ex))
        # A re-based block labels the cumulative information coefficient on the reduced
        # axis when it is asked for the reduced answer.
        fcb_ex = FactorFamilyBasis(; fnm = ["industry"], fi = [[1, 2]], di = [2],
                                   ratios = reshape(collect(range(0.4, 0.9; length = Te)),
                                                    Te, 1), K = Ke)
        reb_ex = CrossSectionalFactorModel(; M = Ms_ex[:, :, Te],
                                           L = PortfolioOptimisers.reduce_loadings(fcb_ex,
                                                                                   Ms_ex[:,
                                                                                         :,
                                                                                         Te]),
                                           b = zeros(Ne),
                                           # A re-based fit states its factor returns on the
                                           # reduced axis (#1367).
                                           csr = CrossSectionalRegression(;
                                                                          f = PortfolioOptimisers.reduce_factor_returns(fcb_ex,
                                                                                                                        csr_ex.f),
                                                                          eps = csr_ex.eps,
                                                                          n = csr_ex.n),
                                           Ms = Ms_ex,
                                           rw = abs.(randn(rng_ex, Te, Ne)) .+ 0.1,
                                           fcb = fcb_ex, nf = ["value", "size", "momentum"],
                                           lag = 1)
        @test is_plot(plot_cumulative_exposure_ic(reb_ex; reduced = true))
        # Each exposure figure draws a view of the answer, labelled with the names the view
        # keeps.
        PO = PortfolioOptimisers
        keep = ["momentum", "value"]
        p_cv = plot_exposure_correlation(PO.port_opt_view(exposure_correlation(csfm_ex),
                                                          keep))
        @test is_plot(p_cv)
        @test size(p_cv.series_list[1][:z]) == (2, 2)
        for (plt, r) in ((plot_exposure_dispersion, exposure_dispersion(csfm_ex)),
                         (plot_exposure_stability, exposure_stability(csfm_ex; step = 3)),
                         (plot_cumulative_exposure_ic, exposure_ic(csfm_ex)))
            p_v = plt(PO.port_opt_view(r, keep))
            @test is_plot(p_v)
            @test [x[:label] for x in p_v.series_list if !isempty(x[:label])] == keep
        end
        @test [x[:label]
               for x in
                   plot_cumulative_exposure_ic(exposure_ic(reb_ex; reduced = true)).series_list] ==
              ["value", "momentum"]
        # A prior result that carries no factor block names the remedy.
        no_rr_ex = LowOrderPrior(; X = randn(rng_ex, Te, Ne), mu = zeros(Ne),
                                 sigma = Matrix(1.0 * I, Ne, Ne))
        @test_throws PortfolioOptimisers.IsNothingError plot_exposure_correlation(no_rr_ex)
        @test_throws PortfolioOptimisers.IsNothingError plot_exposure_distribution(no_rr_ex)
    end
    @testset "The factor model summary and the factor forecast plots (#801)" begin
        # The summary figure draws the Result, and the two forecast figures draw the factor
        # covariance the prior carries.
        rng_fs = MersenneTwister(801)
        Tf, Nf, Kf = 12, 8, 3
        Ms_fs = permutedims(randn(rng_fs, Tf, Nf, Kf), (2, 3, 1))
        csr_fs = CrossSectionalRegression(; f = 0.02 * randn(rng_fs, Tf, Kf),
                                          eps = 0.01 * randn(rng_fs, Tf, Nf),
                                          n = fill(Nf, Tf))
        csfm_fs = CrossSectionalFactorModel(; M = Ms_fs[:, :, Tf], b = zeros(Nf),
                                            csr = csr_fs, Ms = Ms_fs,
                                            rw = abs.(randn(rng_fs, Tf, Nf)) .+ 0.1,
                                            bw = fill(1 / Nf, Tf, Nf),
                                            nf = ["value", "size", "momentum"], lag = 1)
        f_sigma_fs = Matrix(1.0 * I, Kf, Kf)
        f_sigma_fs[1, 2] = f_sigma_fs[2, 1] = 0.3
        fpr_fs = LowOrderPrior(; X = randn(rng_fs, Tf, Kf), mu = zeros(Kf),
                               sigma = f_sigma_fs)
        pr_fs = LowOrderPrior(; X = randn(rng_fs, Tf, Nf), mu = zeros(Nf),
                              sigma = Matrix(1.0 * I, Nf, Nf), rr = csfm_fs, f_pr = fpr_fs)

        fs = factor_model_summary(csfm_fs; ppy = 252, step = 3)
        @test is_plot(plot_factor_model_summary(fs))
        @test is_plot(plot_factor_model_summary(fs; nf = ["a", "b", "c"]))
        # A view of the summary draws the factors it keeps.
        p_fsv = plot_factor_model_summary(PortfolioOptimisers.port_opt_view(fs, 2:3))
        @test length(p_fsv.series_list) >= 2
        @test is_plot(plot_factor_model_summary(csfm_fs; ppy = 252, step = 3))
        # The rule of a constant series goes to the summary (#3071).
        fs_flat = factor_model_summary(csfm_fs; step = 3, constant = EveryPlottedConstant())
        @test all(iszero, fs_flat.ann_volatility)
        bars_fs(p) = [sr[:y] for sr in p.series_list]
        b_flat = bars_fs(plot_factor_model_summary(csfm_fs; step = 3,
                                                   constant = EveryPlottedConstant()))
        @test isequal(b_flat, bars_fs(plot_factor_model_summary(fs_flat)))
        @test !isequal(b_flat, bars_fs(plot_factor_model_summary(csfm_fs; step = 3)))
        @test is_plot(plot_factor_model_summary(pr_fs; ppy = 252, step = 3))
        @test is_plot(plot_factor_model_summary(csfm_fs; ppy = 252, step = 3,
                                                nf = ["a", "b", "c"], weighting = nothing,
                                                coverage_weighting = nothing))
        # A block with no exposure history draws its four factor return columns alone.
        bare_fs = CrossSectionalFactorModel(; M = Ms_fs[:, :, Tf], b = zeros(Nf),
                                            csr = csr_fs, lag = 1)
        @test is_plot(plot_factor_model_summary(bare_fs; ppy = 252))

        @test is_plot(plot_factor_forecast_correlation(pr_fs))
        @test is_plot(plot_factor_forecast_correlation(pr_fs, ["a", "b", "c"]))
        @test is_plot(plot_factor_forecast_correlation(f_sigma_fs))
        @test is_plot(plot_factor_forecast_volatilities(pr_fs))
        @test is_plot(plot_factor_forecast_volatilities(pr_fs, ["a", "b", "c"]; ppy = 252))
        @test is_plot(plot_factor_forecast_volatilities(f_sigma_fs))

        @test is_plot(plot_factor_cumulative_returns(csfm_fs))
        @test is_plot(plot_factor_cumulative_returns(pr_fs))
        @test is_plot(plot_factor_cumulative_returns(csfm_fs; compound = true,
                                                     nf = ["a", "b", "c"]))
        # An absent factor return contributes nothing to the running sum.
        f_gap = copy(csr_fs.f)
        f_gap[4, 2] = NaN
        gap_fs = CrossSectionalFactorModel(; M = Ms_fs[:, :, Tf], b = zeros(Nf),
                                           csr = CrossSectionalRegression(; f = f_gap,
                                                                          eps = csr_fs.eps,
                                                                          n = csr_fs.n),
                                           Ms = Ms_fs, lag = 1)
        @test is_plot(plot_factor_cumulative_returns(gap_fs))
        # The series are the columns of the history, labelled with the names of the block,
        # and the running sum holds flat over the absent return.
        p_cum = plot_factor_cumulative_returns(csfm_fs)
        @test [x[:label] for x in p_cum.series_list] == csfm_fs.nf
        p_gap = plot_factor_cumulative_returns(gap_fs)
        @test p_gap.series_list[2][:y][4] == p_gap.series_list[2][:y][3]
        # A re-based block carries the factor return history on its own axis, and the names
        # follow it (#1912).
        fcb_fs = FactorFamilyBasis(; fnm = ["ind"], fi = [[1, 2, 3]], di = [3],
                                   ratios = [0.5 0.25; 0.25 2.0], K = 3)
        fr_fs = 0.02 * randn(rng_fs, Tf, 2)
        # The regression holds factor returns other than `fr`, so a summary that read
        # `csr.f` in place of the raw history draws other sums (#1926).
        csr2_fs = CrossSectionalRegression(; f = 2 .* fr_fs .+ 0.01, eps = csr_fs.eps,
                                           n = csr_fs.n)
        @test csr2_fs.f != fr_fs
        rebased_fs = CrossSectionalFactorModel(; M = Ms_fs[:, 1:2, Tf], L = Ms_fs[:, :, Tf],
                                               b = zeros(Nf), csr = csr2_fs,
                                               Ms = Ms_fs[:, 1:2, :],
                                               nf = ["value", "size"], lag = 1,
                                               fcb = fcb_fs, fr = fr_fs)
        p_rb = plot_factor_cumulative_returns(rebased_fs)
        @test is_plot(p_rb)
        @test [x[:label] for x in p_rb.series_list] == rebased_fs.nf
        # The running sums are those of the raw factor return history, not of the reduced
        # axis.
        @test [collect(x[:y]) for x in p_rb.series_list] ≈
              [cumsum(fr_fs[:, j]) for j in 1:2]
        # A prior result that carries no factor block names the remedy.
        no_rr_fs = LowOrderPrior(; X = randn(rng_fs, Tf, Nf), mu = zeros(Nf),
                                 sigma = Matrix(1.0 * I, Nf, Nf))
        @test_throws PortfolioOptimisers.IsNothingError plot_factor_model_summary(no_rr_fs)
        @test_throws PortfolioOptimisers.IsNothingError plot_factor_forecast_correlation(no_rr_fs)
        @test_throws PortfolioOptimisers.IsNothingError plot_factor_forecast_volatilities(no_rr_fs)
        @test_throws PortfolioOptimisers.IsNothingError plot_factor_cumulative_returns(no_rr_fs)
    end
    @testset "Cross-sectional idiosyncratic diagnostics (#800)" begin
        # Each figure draws one level-2 verb. The group reads `csr.eps` and `vs` alone, so
        # the block carries no exposure history and no weights.
        rng_id = MersenneTwister(800)
        Ti, Ni, Ki = 12, 8, 3
        vs_id = abs.(randn(rng_id, Ti, Ni)) .+ 0.5
        csr_id = CrossSectionalRegression(; f = 0.02 * randn(rng_id, Ti, Ki),
                                          eps = sqrt.(vs_id) .* randn(rng_id, Ti, Ni),
                                          n = fill(Ni, Ti))
        csfm_id = CrossSectionalFactorModel(; M = randn(rng_id, Ni, Ki), b = zeros(Ni),
                                            csr = csr_id, vs = vs_id, lag = 1)
        fpr_id = LowOrderPrior(; X = randn(rng_id, Ti, Ki), mu = zeros(Ki),
                               sigma = Matrix(1.0 * I, Ki, Ki))
        pr_id = LowOrderPrior(; X = randn(rng_id, Ti, Ni), mu = zeros(Ni),
                              sigma = Matrix(1.0 * I, Ni, Ni), rr = csfm_id, f_pr = fpr_id)
        for plt in (plot_idio_calibration, plot_idio_kurtosis, plot_idio_skewness,
                    plot_idio_vol_ic, plot_idio_vol_residual_dependence)
            @test is_plot(plt(csfm_id))
            @test is_plot(plt(pr_id))
        end
        @test is_plot(plot_idio_tail_rate(csfm_id))
        @test is_plot(plot_idio_tail_rate(pr_id))
        @test is_plot(plot_idio_tail_rate(csfm_id; threshold = 2))
        # Each plot draws its verb under the same `ahead` (ADR 0187), and the two rules differ.
        for (plt, f) in ((plot_idio_calibration, idio_calibration),
                         (plot_idio_tail_rate, idio_tail_rate), (plot_idio_kurtosis, idio_kurtosis),
                         (plot_idio_skewness, idio_skewness))
            @test !isequal(f(csfm_id), f(csfm_id; ahead = false))
            for ahead in (true, false), src in (csfm_id, pr_id)
                @test isequal(plt(src; ahead = ahead).series_list[1][:y],
                              f(csfm_id; ahead = ahead))
            end
        end
        # A block that carries no idiosyncratic variance history names the field.
        no_vs_id = CrossSectionalFactorModel(; M = randn(rng_id, Ni, Ki), b = zeros(Ni),
                                             csr = csr_id, lag = 1)
        @test_throws PortfolioOptimisers.IsNothingError plot_idio_calibration(no_vs_id)
        # A prior result that carries no factor block names the remedy.
        no_rr_id = LowOrderPrior(; X = randn(rng_id, Ti, Ni), mu = zeros(Ni),
                                 sigma = Matrix(1.0 * I, Ni, Ni))
        @test_throws PortfolioOptimisers.IsNothingError plot_idio_calibration(no_rr_id)
        @test_throws PortfolioOptimisers.IsNothingError plot_idio_vol_ic(no_rr_id)
    end
    @testset "The forecast evaluation figures (#942)" begin
        # Every figure takes the `ForecastEvaluationResult` and never the block, which is
        # the one place this group diverges from the diagnostics above: the forecast
        # history can cost a rolling refit, so the caller pairs once and every figure reads
        # that pairing. What a figure draws is read from the axis ticks, the number of
        # series and the series' own values, never from the length of a drawn polygon.
        rng_fp = MersenneTwister(942)
        T_fp, N_fp, K_fp = 24, 6, 3
        eps_fp = randn(rng_fp, T_fp, N_fp) ./ 100
        y_fp = PortfolioOptimisers.forward_mean_returns(eps_fp, 1, 1)
        # The forecast is the next observation's residual with noise on it, so every figure
        # has an ordering to find rather than a flat series to draw.
        alpha_fp = [t < T_fp ? eps_fp[t + 1, i] + randn(rng_fp) / 400 : randn(rng_fp) / 100
                    for t in 1:T_fp, i in 1:N_fp]
        fe_fp = forecast_evaluation(alpha_fp, y_fp; ppy = 252)
        Ms_fp = permutedims(randn(rng_fp, T_fp, N_fp, K_fp), (2, 3, 1))
        csr_fp = CrossSectionalRegression(; f = 0.02 * randn(rng_fp, T_fp, K_fp),
                                          eps = eps_fp, n = fill(N_fp, T_fp))
        csfm_fp = CrossSectionalFactorModel(; M = Ms_fp[:, :, T_fp], b = zeros(N_fp),
                                            csr = csr_fp, Ms = Ms_fp,
                                            rw = abs.(randn(rng_fp, T_fp, N_fp)) .+ 0.1,
                                            bw = fill(1 / N_fp, T_fp, N_fp),
                                            nf = ["value", "size", "momentum"], lag = 1)
        rd_fp = ReturnsResult(; nx = string.(1:N_fp), X = eps_fp)

        # ── the two coefficient figures ───────────────────────────────────────
        ic_fp = forecast_ic(fe_fp)
        p_cic = plot_forecast_cumulative_ic(fe_fp)
        @test is_plot(p_cic)
        @test length(p_cic.series_list) == 2
        @test p_cic[1][:title] == "Cumulative Forecast IC"
        # A date that carries no coefficient contributes nothing to the running sum, so
        # each series ends at the sum of the finite entries of its column.
        @test p_cic.series_list[1][:y][end] ≈ sum(filter(isfinite, ic_fp[:, 1]))
        @test p_cic.series_list[2][:y][end] ≈ sum(filter(isfinite, ic_fp[:, 2]))
        @test [s[:label] for s in p_cic.series_list] == ["Spearman", "Pearson"]
        @test is_plot(plot_forecast_cumulative_ic(fe_fp, csfm_fp))
        @test is_plot(plot_forecast_cumulative_ic(fe_fp, csfm_fp;
                                                  weighting = RegressionWeightMetric(),
                                                  min_count = 4))

        p_ric = plot_forecast_rolling_ic(fe_fp; window = 4)
        @test is_plot(p_ric)
        @test length(p_ric.series_list) == 2
        @test p_ric[1][:title] == "Rolling Forecast IC (window=4)"
        # The first three windows are not complete, so they carry no mean.
        @test all(isnan, p_ric.series_list[1][:y][1:3])
        @test isfinite(p_ric.series_list[1][:y][4])
        @test p_ric.series_list[1][:y][4] ≈ Statistics.mean(ic_fp[1:4, 1])
        # `window = 0` takes the square root of the number of evaluation dates.
        w0_fp = ceil(Int, sqrt(length(fe_fp.idx)))
        @test plot_forecast_rolling_ic(fe_fp)[1][:title] ==
              "Rolling Forecast IC (window=$(w0_fp))"
        @test_throws DomainError plot_forecast_rolling_ic(fe_fp;
                                                          window = length(fe_fp.idx) + 1)
        @test_throws "window must be in 1:" plot_forecast_rolling_ic(fe_fp; window = -1)
        @test is_plot(plot_forecast_rolling_ic(fe_fp, csfm_fp; window = 5))

        # ── the two book figures ──────────────────────────────────────────────
        p_cr = plot_forecast_cumulative_returns(fe_fp)
        @test is_plot(p_cr)
        @test length(p_cr.series_list) == 2
        @test p_cr[1][:title] == "Forecast Book Cumulative Returns (Uncompounded)"
        @test [s[:label] for s in p_cr.series_list] == ["Rank", "Z-Score"]
        rank_ret_fp = forecast_portfolio(fe_fp; book = :rank).ret
        @test p_cr.series_list[1][:y][end] ≈ sum(filter(isfinite, rank_ret_fp))
        @test plot_forecast_cumulative_returns(fe_fp; compound = true)[1][:title] ==
              "Forecast Book Cumulative Returns (Compounded)"
        # One book alone draws one series.
        @test length(plot_forecast_cumulative_returns(fe_fp; books = (:zscore,)).series_list) ==
              1

        # ── the two comparison overlays (#1072) ───────────────────────────────
        # The vector method is the comparison: one series per evaluation on the dates the
        # evaluations share, a zero reference line, and the labels are the names. A second
        # forecast over the same target is the sign-flipped first, so its series is the
        # negative of the first's and the overlay is read off the values, not the count.
        fe2_fp = forecast_evaluation(-alpha_fp, y_fp; ppy = 252)
        p_oic = plot_forecast_cumulative_ic([fe_fp, fe2_fp]; names = ["a", "b"])
        @test is_plot(p_oic)
        # Two series and the reference line.
        @test length(p_oic.series_list) == 3
        @test p_oic[1][:title] == "Cumulative Forecast IC (Spearman)"
        @test [s[:label] for s in p_oic.series_list[1:2]] == ["a", "b"]
        @test p_oic.series_list[1][:y] ≈ p_cic.series_list[1][:y]
        @test p_oic.series_list[2][:y] ≈ -p_cic.series_list[1][:y]
        # `hline!` draws a `:straightline` at the value, and it carries no label.
        @test p_oic.series_list[3][:seriestype] == :straightline
        @test all(iszero, p_oic.series_list[3][:y])
        @test p_oic.series_list[3][:label] == ""
        # `rank = false` overlays the Pearson coefficient.
        p_opc = plot_forecast_cumulative_ic([fe_fp, fe2_fp]; rank = false)
        @test p_opc[1][:title] == "Cumulative Forecast IC (Pearson)"
        @test p_opc.series_list[1][:y] ≈ p_cic.series_list[2][:y]
        # An absent name numbers the forecasts, and a length-1 vector is the one-forecast
        # case.
        @test [s[:label] for s in p_opc.series_list[1:2]] == ["Forecast 1", "Forecast 2"]
        @test length(plot_forecast_cumulative_ic([fe_fp]).series_list) == 2
        # The block arity resolves the weighting the same way the single-forecast one does.
        p_oicw = plot_forecast_cumulative_ic([fe_fp, fe2_fp], csfm_fp;
                                             weighting = RegressionWeightMetric(),
                                             names = ["a", "b"])
        @test p_oicw.series_list[1][:y] ≈ plot_forecast_cumulative_ic(fe_fp, csfm_fp;
                                                                      weighting = RegressionWeightMetric()).series_list[1][:y]
        p_ocr = plot_forecast_cumulative_returns([fe_fp, fe2_fp]; names = ["a", "b"])
        @test is_plot(p_ocr)
        @test length(p_ocr.series_list) == 3
        @test p_ocr[1][:title] == "Forecast Rank Book Cumulative Returns (Uncompounded)"
        @test [s[:label] for s in p_ocr.series_list[1:2]] == ["a", "b"]
        @test p_ocr.series_list[1][:y] ≈ p_cr.series_list[1][:y]
        @test p_ocr.series_list[2][:y] ≈ -p_cr.series_list[1][:y]
        @test p_ocr.series_list[3][:seriestype] == :straightline
        @test all(iszero, p_ocr.series_list[3][:y])
        p_ozr = plot_forecast_cumulative_returns([fe_fp, fe2_fp]; book = :zscore,
                                                 compound = true)
        @test p_ozr[1][:title] == "Forecast Z-Score Book Cumulative Returns (Compounded)"
        @test p_ozr.series_list[1][:y] ≈
              plot_forecast_cumulative_returns(fe_fp; books = (:zscore,), compound = true).series_list[1][:y]
        # Two forecasts on different dates overlay nothing, and a name per forecast is
        # owed: the overlay refuses what the summary refuses. The last row of the target
        # is not scorable, so the shorter panel loses two dates and not one.
        fe3_fp = forecast_evaluation(alpha_fp[1:(T_fp - 2), :], y_fp[1:(T_fp - 2), :];
                                     ppy = 252)
        @test_throws PortfolioOptimisers.ConflictingArgumentError plot_forecast_cumulative_ic([fe_fp,
                                                                                               fe3_fp])
        @test_throws PortfolioOptimisers.ConflictingArgumentError plot_forecast_cumulative_returns([fe_fp,
                                                                                                    fe3_fp])
        @test_throws DimensionMismatch plot_forecast_cumulative_ic([fe_fp, fe2_fp];
                                                                   names = ["a"])
        @test_throws PortfolioOptimisers.IsEmptyError plot_forecast_cumulative_returns(ForecastEvaluationResult[])

        s_fp = forecast_quantile_spread(fe_fp; quantiles = (0.1, 0.3))
        p_qr = plot_forecast_quantile_returns(fe_fp; quantiles = (0.1, 0.3))
        @test is_plot(p_qr)
        @test length(p_qr.series_list) == 2
        @test p_qr[1][:title] == "Forecast Quantile Spread Returns (Uncompounded)"
        @test [s[:label] for s in p_qr.series_list] == ["q = 0.1", "q = 0.3"]
        @test p_qr.series_list[2][:y][end] ≈ sum(filter(isfinite, s_fp.spread[:, 2]))

        # ── a window longer than one observation (#3186) ──────────────────────
        # A date adds the returns of its window to the path, and only the returns that no
        # later window holds when the windows overlap. So each path below is the target of
        # its dates times two at a step of three, and times one at a step of one.
        yh_fp = PortfolioOptimisers.forward_mean_returns(eps_fp, 2, 1)
        for (step_fp, span_fp) in ((3, 2), (2, 2), (1, 1))
            feh_fp = forecast_evaluation(alpha_fp, yh_fp; horizon = 2, step = step_fp)
            path_fp(x) = cumsum(span_fp .* map(v -> isfinite(v) ? v : 0.0, x))
            wealth_fp(x) = cumprod(1 .+ span_fp .* map(v -> isfinite(v) ? v : 0.0, x))
            ret_fp = forecast_portfolio(feh_fp; book = :zscore).ret
            kw_fp = (; books = (:zscore,))
            @test plot_forecast_cumulative_returns(feh_fp; kw_fp...).series_list[1][:y] ≈
                  path_fp(ret_fp)
            @test plot_forecast_cumulative_returns(feh_fp; compound = true, kw_fp...).series_list[1][:y] ≈
                  wealth_fp(ret_fp)
            @test plot_forecast_cumulative_returns([feh_fp]; book = :zscore).series_list[1][:y] ≈
                  path_fp(ret_fp)
            sp_fp = forecast_quantile_spread(feh_fp; quantiles = (0.3,)).spread[:, 1]
            @test plot_forecast_quantile_returns(feh_fp; quantiles = (0.3,)).series_list[1][:y] ≈
                  path_fp(sp_fp)
        end

        # ── the calibration ───────────────────────────────────────────────────
        c_fp = forecast_calibration(fe_fp; bins = 4)
        p_cal = plot_forecast_calibration(fe_fp; bins = 4)
        @test is_plot(p_cal)
        # The curve is drawn as a scatter and the slope is laid over it as a line, so the
        # figure carries exactly the two series the verb answers.
        @test length(p_cal.series_list) == 2
        @test p_cal.series_list[1][:x] ≈ c_fp.curve.mean_alpha
        @test p_cal.series_list[1][:y] ≈ c_fp.curve.mean_y
        @test p_cal.series_list[2][:y] ≈ c_fp.slope .* c_fp.curve.mean_alpha
        @test is_plot(plot_forecast_calibration(fe_fp, csfm_fp; bins = 4))

        # ── the four window figures ───────────────────────────────────────────
        t_hp = forecast_holding_period(fe_fp, eps_fp; n_periods = 3)
        p_hic = plot_forecast_ic_by_holding_period(fe_fp, eps_fp; n_periods = 3)
        @test is_plot(p_hic)
        @test length(p_hic.series_list) == 2
        @test p_hic[1][:title] == "Forecast IC by Holding Period"
        @test p_hic.series_list[1][:x] == t_hp.period
        @test all(isequal.(p_hic.series_list[1][:y], t_hp.spearman_mean_ic))
        @test all(isequal.(p_hic.series_list[2][:y], t_hp.pearson_mean_ic))
        p_hbk = plot_forecast_portfolio_by_holding_period(fe_fp, eps_fp; n_periods = 3)
        @test length(p_hbk.series_list) == 4
        @test p_hbk[1][:title] == "Forecast Books by Holding Period"
        @test all(isequal.(p_hbk.series_list[2][:y], t_hp.rank_sharpe))
        @test all(isequal.(p_hbk.series_list[3][:y], t_hp.zscore_ann_return))

        t_dc = forecast_decay(fe_fp, eps_fp; n_periods = 3)
        p_dic = plot_forecast_ic_decay(fe_fp, eps_fp; n_periods = 3)
        @test length(p_dic.series_list) == 2
        @test p_dic[1][:title] == "Forecast IC Decay"
        @test all(isequal.(p_dic.series_list[2][:y], t_dc.pearson_mean_ic))
        p_dbk = plot_forecast_portfolio_decay(fe_fp, eps_fp; n_periods = 3)
        @test length(p_dbk.series_list) == 4
        @test p_dbk[1][:title] == "Forecast Books by Decay Window"
        @test all(isequal.(p_dbk.series_list[4][:y], t_dc.zscore_sharpe))
        # `ppy` reaches the table of each book figure (R10 of #1630). It fell into `kwargs...`,
        # so the figure drew the columns at the `ppy` of the evaluation.
        p2 = 2 * fe_fp.ppy
        t_dc2 = forecast_decay(fe_fp, eps_fp; n_periods = 3, ppy = p2)
        t_hp2 = forecast_holding_period(fe_fp, eps_fp; n_periods = 3, ppy = p2)
        @test !all(isequal.(t_dc2.rank_ann_return, t_dc.rank_ann_return))
        @test all(isequal.(plot_forecast_portfolio_decay(fe_fp, eps_fp; n_periods = 3,
                                                         ppy = p2).series_list[1][:y],
                           t_dc2.rank_ann_return))
        @test all(isequal.(plot_forecast_portfolio_by_holding_period(fe_fp, eps_fp;
                                                                     n_periods = 3,
                                                                     ppy = p2).series_list[1][:y],
                           t_hp2.rank_ann_return))
        @test all(isequal.(plot_forecast_portfolio_decay(fe_fp, rd_fp, csfm_fp;
                                                         n_periods = 3, ppy = p2).series_list[1][:y],
                           t_dc2.rank_ann_return))
        # The Mean Test and the rule of a constant series reach the table of each window
        # figure (#3071). They fell into `kwargs...` too, and the chart took them in silence.
        t_dcf = forecast_decay(fe_fp, eps_fp; n_periods = 3,
                               constant = EveryPlottedConstant())
        @test !isequal(t_dcf.rank_sharpe, t_dc.rank_sharpe)
        for (f, verb) in ((plot_forecast_ic_by_holding_period, forecast_holding_period),
                          (plot_forecast_portfolio_by_holding_period, forecast_holding_period),
                          (plot_forecast_ic_decay, forecast_decay),
                          (plot_forecast_portfolio_decay, forecast_decay)),
            args in ((fe_fp, eps_fp), (fe_fp, rd_fp, csfm_fp))

            mt, mv = CountedPlotTest(), CountedPlotTest()
            p_mt = f(args...; n_periods = 3, mt = mt, constant = EveryPlottedConstant())
            t_mt = verb(args...; n_periods = 3, mt = mv, constant = EveryPlottedConstant())
            @test mt.calls[] == mv.calls[] > 0
            if length(p_mt.series_list) == 4
                @test isequal(p_mt.series_list[2][:y], t_mt.rank_sharpe)
                @test isequal(p_mt.series_list[4][:y], t_mt.zscore_sharpe)
            end
        end
        # The carrier-and-block arity builds the target history off the block, so it draws
        # the same table without the caller holding one.
        @test all(isequal.(plot_forecast_ic_decay(fe_fp, rd_fp, csfm_fp; n_periods = 3).series_list[2][:y],
                           t_dc.pearson_mean_ic))
        @test is_plot(plot_forecast_ic_by_holding_period(fe_fp, rd_fp, csfm_fp;
                                                         n_periods = 2))
        @test is_plot(plot_forecast_portfolio_by_holding_period(fe_fp, rd_fp, csfm_fp;
                                                                n_periods = 2))
        @test is_plot(plot_forecast_portfolio_decay(fe_fp, rd_fp, csfm_fp; n_periods = 2))

        # ── the factor correlation ────────────────────────────────────────────
        p_fc = plot_forecast_factor_correlation(fe_fp, Ms_fp)
        @test is_plot(p_fc)
        @test length(p_fc.series_list) == K_fp
        @test p_fc[1][:title] == "Forecast Factor Correlation (Pearson)"
        @test [s[:label] for s in p_fc.series_list] == ["1", "2", "3"]
        @test all(isequal.(p_fc.series_list[2][:y],
                           forecast_factor_correlation(fe_fp, Ms_fp)[:, 2]))
        # The figure draws every observation by default, and the evaluation grid when the
        # caller names it: the x-axis is the row set, the y-axis its answer (#1071).
        @test p_fc.series_list[2][:x] == collect(axes(fe_fp.alpha, 1))
        p_fcg = plot_forecast_factor_correlation(fe_fp, Ms_fp; idx = fe_fp.idx)
        @test p_fcg.series_list[2][:x] == fe_fp.idx
        @test all(isequal.(p_fcg.series_list[2][:y],
                           forecast_factor_correlation(fe_fp, Ms_fp; idx = fe_fp.idx)[:, 2]))
        @test plot_forecast_factor_correlation(fe_fp, csfm_fp; idx = fe_fp.idx).series_list[1][:x] ==
              fe_fp.idx
        @test plot_forecast_factor_correlation(fe_fp, Ms_fp; rank = true)[1][:title] ==
              "Forecast Factor Correlation (Spearman)"
        # The block arity labels its series off the block's own factor names.
        @test [s[:label]
               for s in plot_forecast_factor_correlation(fe_fp, csfm_fp).series_list] ==
              csfm_fp.nf
        # The answer of the block method draws with its names, and a view draws the factors
        # it keeps.
        c_fp = forecast_factor_correlation(fe_fp, csfm_fp)
        p_cr = plot_forecast_factor_correlation(PortfolioOptimisers.port_opt_view(c_fp,
                                                                                  [3]))
        @test [x[:label] for x in p_cr.series_list] == [csfm_fp.nf[3]]
        @test isequal(p_cr.series_list[1][:y], c_fp.X[:, 3])
        @test [s[:label]
               for s in
                   plot_forecast_factor_correlation(fe_fp, csfm_fp; nf = ["a", "b", "c"]).series_list] ==
              ["a", "b", "c"]

        # ── the summary ───────────────────────────────────────────────────────
        fs_fp = forecast_evaluation_summary([fe_fp, fe_fp]; names = ["a", "b"])
        p_sum = plot_forecast_evaluation_summary(fs_fp)
        @test is_plot(p_sum)
        # A summary that carries no quantile block draws the ten headline columns alone,
        # and its title says which block it is missing.
        @test length(p_sum[1][:xaxis][:ticks][2]) == 10
        @test p_sum[1][:title] == "Forecast Evaluation Summary (no quantile spread)"
        # A grouped bar draws a `:shape` and a `:scatter` per group, so the series count
        # is twice the number of forecasts and the label is what says which is which.
        @test unique([sr[:label] for sr in p_sum.series_list]) == ["a", "b"]
        # A quantile block contributes one column per quantile and clears the title.
        fs_q = forecast_evaluation_summary([fe_fp, fe_fp]; names = ["a", "b"],
                                           quantiles = (0.1, 0.25))
        p_sq = plot_forecast_evaluation_summary(fs_q)
        @test length(p_sq[1][:xaxis][:ticks][2]) == 12
        @test p_sq[1][:xaxis][:ticks][2][11] == "Spread Sharpe q = 0.1"
        @test p_sq[1][:title] == "Forecast Evaluation Summary"
        # A single evaluation is the length-1 case, and the four computing arities reach
        # the same figure.
        @test unique([sr[:label]
                      for sr in plot_forecast_evaluation_summary(fe_fp).series_list]) ==
              ["Forecast 1"]
        # A summary of one evaluation holds scalar fields, and a spread over the tail
        # fractions, and it draws as the length-1 case (#1934).
        fs_one = forecast_evaluation_summary(fe_fp; quantiles = (0.1, 0.25))
        @test fs_one.spearman_mean_ic isa Number
        p_one = plot_forecast_evaluation_summary(fs_one)
        @test unique([sr[:label] for sr in p_one.series_list]) == ["Forecast 1"]
        @test length(p_one[1][:xaxis][:ticks][2]) == 12
        @test is_plot(plot_forecast_evaluation_summary(fe_fp, csfm_fp))
        # Every keyword of the summary goes to the summary, and none to the chart (#3071).
        bars_fp(p) = [sr[:y] for sr in p.series_list]
        fs_flat = forecast_evaluation_summary(fe_fp; constant = EveryPlottedConstant())
        @test iszero(fs_flat.rank_ann_volatility)
        for args in ((fe_fp,), ([fe_fp],), (fe_fp, csfm_fp), ([fe_fp], csfm_fp))
            mt = CountedPlotTest()
            b_flat = bars_fp(plot_forecast_evaluation_summary(args...; mt = mt,
                                                              constant = EveryPlottedConstant()))
            @test mt.calls[] == 2
            @test isequal(b_flat,
                          bars_fp(plot_forecast_evaluation_summary(forecast_evaluation_summary(args...;
                                                                                               constant = EveryPlottedConstant()))))
            @test !isequal(b_flat, bars_fp(plot_forecast_evaluation_summary(args...)))
        end
        # Evaluations on different dates raise, unless the caller aligns or lists them.
        # One panel with a blank first row starts a date later.
        late_fp = copy(alpha_fp)
        late_fp[1, :] .= NaN
        fe_late_fp = forecast_evaluation(late_fp, y_fp; ppy = 252)
        @test_throws PortfolioOptimisers.ConflictingArgumentError plot_forecast_evaluation_summary([fe_fp,
                                                                                                    fe_late_fp])
        for kw in ((; align = true), (; paired = false))
            fes = [fe_fp, fe_late_fp]
            @test isequal(bars_fp(plot_forecast_evaluation_summary(fes; kw...)),
                          bars_fp(plot_forecast_evaluation_summary(forecast_evaluation_summary(fes;
                                                                                               kw...))))
        end
        @test is_plot(plot_forecast_evaluation_summary([fe_fp]; quantiles = (0.2,)))
        @test is_plot(plot_forecast_evaluation_summary([fe_fp], csfm_fp;
                                                       weighting = RegressionWeightMetric(),
                                                       names = ["a"], bins = 4))
    end

    @testset "A drawn plot keeps the frame, a computed plot reduces (#857)" begin
        # ADR 0118's plotting half. A heatmap or a bar chart of a Prior Result draws the
        # full universe and leaves a blank for a non-investable asset; a plot that computes
        # on the prior's blocks reduces to the Investable Mask first, because `eigvals` and
        # a plain moment estimator both refuse a `NaN`.
        #
        # The oracle for a computed plot is the same figure over the universe with the dead
        # asset removed **by hand**, which is the oracle `test/test_50_investable_reduction.jl`
        # uses for the optimiser side.
        rng_pv = MersenneTwister(857)
        T_pv, N_pv = 160, 5
        X_pv = randn(rng_pv, T_pv, N_pv) ./ 100 .+ 0.0005
        nx_pv = ["a", "b", "c", "d", "e"]
        k_pv, keep_pv = 3, [1, 2, 4, 5]
        rd_pv = ReturnsResult(; nx = nx_pv, X = X_pv)
        pr_pv = prior(EmpiricalPrior(), rd_pv)
        hpr_pv = prior(HighOrderPriorEstimator(), rd_pv)

        mu_pv = collect(pr_pv.mu)
        sigma_pv = collect(pr_pv.sigma)
        Xn_pv = collect(pr_pv.X)
        mu_pv[k_pv] = NaN
        sigma_pv[k_pv, :] .= NaN
        sigma_pv[:, k_pv] .= NaN
        Xn_pv[:, k_pv] .= NaN
        prn_pv = LowOrderPrior(; X = Xn_pv, mu = mu_pv, sigma = sigma_pv)
        prk_pv = LowOrderPrior(; X = pr_pv.X[:, keep_pv], mu = pr_pv.mu[keep_pv],
                               sigma = pr_pv.sigma[keep_pv, keep_pv])

        skn_pv = collect(hpr_pv.sk)
        ktn_pv = collect(hpr_pv.kt)
        skn_pv[k_pv, :] .= NaN
        ktn_pv[k_pv, :] .= NaN
        ktn_pv[:, k_pv] .= NaN
        hprn_pv = HighOrderPrior(; pr = prn_pv, kt = ktn_pv, D2 = hpr_pv.D2, L2 = hpr_pv.L2,
                                 S2 = hpr_pv.S2, sk = skn_pv, V = hpr_pv.V,
                                 skmp = hpr_pv.skmp)
        hprk_pv = PortfolioOptimisers.port_opt_view(hpr_pv, keep_pv)

        w_pv = [0.4, 0.3, 0.0, 0.2, 0.1]
        # A bar series is a polygon whose vertices are separated by `NaN`, so two figures are
        # compared with `isequal` rather than `==`.
        sy_pv(p, i = 1) = p.series_list[i][:y]
        same_pv(a, b) = length(a) == length(b) && all(isequal.(a, b))

        # ── the three ranking and colour rules ────────────────────────────────────────
        @test PortfolioOptimisers.finite_magnitudes([1.0, -2.0, NaN, 0.5]) ==
              [1.0, 2.0, 0.0, 0.5]
        @test PortfolioOptimisers.finite_magnitudes([1.0, -2.0]) == [1.0, 2.0]
        @test PortfolioOptimisers.finite_symmetric_clim([1.0 NaN; -3.0 2.0]) == (-3.0, 3.0)
        @test PortfolioOptimisers.finite_columns([1.0 NaN 3.0; 4.0 5.0 6.0], [1, 2, 3]) ==
              [1, 3]
        # The blank never takes a top slot from a live asset, and it ranks last.
        N_rel, idx_rel = PortfolioOptimisers.relevant_assets([0.4, 0.3, NaN, 0.2, 0.1], 5,
                                                             3)
        @test N_rel == 3
        @test idx_rel == [1, 2, 4, 5, 3]

        # ── the reduction verb ────────────────────────────────────────────────────────
        prv_pv, nxv_pv, wv_pv = PortfolioOptimisers.investable_plot_view(prn_pv, nx_pv,
                                                                         w_pv)
        @test length(prv_pv.mu) == length(keep_pv)
        @test collect(nxv_pv) == nx_pv[keep_pv]
        @test collect(wv_pv) == w_pv[keep_pv]
        # A complete prior and a returns result are the identity, objects included.
        @test PortfolioOptimisers.investable_plot_view(pr_pv, nx_pv, w_pv) ===
              (pr_pv, nx_pv, w_pv)
        @test PortfolioOptimisers.investable_plot_view(rd_pv, nx_pv, w_pv) ===
              (rd_pv, nx_pv, w_pv)

        # ── piece 1: the drawn plots keep the frame ───────────────────────────────────
        for p_pv in (plot_mu(prn_pv, nx_pv), plot_mu(prn_pv, nx_pv; N = 3),
                     plot_sigma(prn_pv, nx_pv), plot_sigma(prn_pv, nx_pv; N = 3),
                     plot_correlation(prn_pv, nx_pv), plot_prior(prn_pv, nx_pv),
                     plot_coskewness(hprn_pv, nx_pv),
                     plot_cokurtosis(hprn_pv, nx_pv; heatmap = true))
            @test is_plot(p_pv)
        end
        # A count that does not truncate keeps the frame: the axis carries every asset,
        # gapped or not. The bar itself is missing, which is what the backend draws at a
        # `NaN`, so the gapped figure holds fewer polygon vertices than the complete one.
        # `plot_mu` takes the count explicitly, because its default is the effective
        # number of the magnitudes, which truncates this universe.
        @test plot_mu(prn_pv, nx_pv; N = N_pv)[1][:xaxis][:ticks][2] == nx_pv
        @test plot_sigma(prn_pv, nx_pv)[1][:xaxis][:ticks][2] == nx_pv
        @test length(sy_pv(plot_mu(prn_pv, nx_pv; N = N_pv))) <
              length(sy_pv(plot_mu(pr_pv, nx_pv; N = N_pv)))
        @test length(sy_pv(plot_sigma(prn_pv, nx_pv))) <
              length(sy_pv(plot_sigma(pr_pv, nx_pv)))
        # A blank never takes a top slot, so a truncated frame holds live assets alone.
        @test nx_pv[k_pv] ∉ plot_mu(prn_pv, nx_pv; N = 3)[1][:xaxis][:ticks][2]
        @test nx_pv[k_pv] ∉ plot_sigma(prn_pv, nx_pv; N = 3)[1][:xaxis][:ticks][2]
        @test size(plot_correlation(prn_pv, nx_pv).series_list[1][:z]) == (N_pv, N_pv)
        @test size(plot_coskewness(hprn_pv, nx_pv).series_list[1][:z]) == (N_pv, N_pv^2)
        @test size(plot_cokurtosis(hprn_pv, nx_pv; heatmap = true).series_list[1][:z]) ==
              (N_pv^2, N_pv^2)
        # A gapped loadings row leaves a blank, and the colour limit stays finite.
        M_pv = randn(rng_pv, N_pv, 3)
        M_pv[k_pv, :] .= NaN
        nf_pv = ["f1", "f2", "f3"]
        @test is_plot(plot_factor_loadings(M_pv, nx_pv, nf_pv))
        @test all(isfinite, PortfolioOptimisers.finite_symmetric_clim(M_pv))

        # ── piece 2: the computed plots reduce ────────────────────────────────────────
        cte_pv = CentralityEstimator()
        ne_pv = NetworkEstimator()
        @test same_pv(sy_pv(plot_eigenspectrum(prn_pv)), sy_pv(plot_eigenspectrum(prk_pv)))
        @test !same_pv(sy_pv(plot_eigenspectrum(prn_pv)), sy_pv(plot_eigenspectrum(pr_pv)))
        @test same_pv(sy_pv(plot_eigenspectrum(prn_pv, rd_pv)),
                      sy_pv(plot_eigenspectrum(prk_pv, rd_pv)))
        @test same_pv(sy_pv(plot_centrality(cte_pv, prn_pv, nx_pv)),
                      sy_pv(plot_centrality(cte_pv, prk_pv, nx_pv[keep_pv])))
        @test same_pv(sy_pv(plot_cokurtosis(hprn_pv, nx_pv)),
                      sy_pv(plot_cokurtosis(hprk_pv, nx_pv[keep_pv])))
        # The returns-result arity takes both sides through the same door.
        @test same_pv(sy_pv(plot_cokurtosis(hprn_pv, rd_pv)),
                      sy_pv(plot_cokurtosis(hprn_pv, nx_pv)))
        @test is_plot(plot_cokurtosis(hprn_pv, rd_pv; heatmap = true))
        @test is_plot(plot_network(ne_pv, prn_pv, w_pv))
        @test is_plot(plot_network(ne_pv, prn_pv))

        # ── piece 4: the "rest" aggregate excludes what it cannot value ───────────────
        p_ac_pv = plot_asset_cumulative_returns(w_pv, prn_pv; N = 2)
        @test all(s_pv -> all(isfinite, s_pv[:y]), p_ac_pv.series_list)

        # ── piece 3: a prediction is finite by the fold's filter ──────────────────────
        Xd_pv = copy(X_pv)
        Xd_pv[:, k_pv] .= NaN
        Xd_pv[140:end, 5] .= NaN
        rdd_pv = ReturnsResult(; nx = nx_pv, X = Xd_pv)
        res_pv = optimise(MeanRisk(; opt = JuMPOptimiser(; pe = prn_pv, slv = slv)), rd_pv)
        pred_pv = predict(res_pv, rdd_pv, collect(130:T_pv))
        @test all(isfinite, sy_pv(plot_portfolio_cumulative_returns(pred_pv)))
        @test is_plot(plot_drawdowns(pred_pv))
        @test is_plot(plot_histogram(pred_pv))

        # The optimisation-result arity of `plot_network` resolved its own prior through a
        # local that was not yet defined, so it raised an `UndefVarError` on every call.
        # Behind that stood a second defect: the result carries the prior of the universe it
        # solved, which ADR 0115 reduced, and weights the solution expanded onto the full
        # one, so the two axes must be paired. Issue #884 owns the rest of that class.
        @test PortfolioOptimisers.result_investable_mask(res_pv) ==
              BitVector([1, 1, 0, 1, 1])
        @test is_plot(plot_network(ne_pv, res_pv))
        @test is_plot(plot_network(ne_pv, res_pv; rd = rd_pv))

        # A network over an Exogenous Graph reads the returns data, which each arity passes
        # (#2295). The prior arities read it on the Investable Mask of the prior.
        g_xn = ExogenousGraph(; edges = [(a, b, 1.0) for a in nx_pv for b in ["hub"]])
        rd_xn = ReturnsResult(; nx = nx_pv, X = X_pv, ng = ["g"], G = [g_xn])
        en_xn = ExogenousNetwork(; sep = HopCount(; n = 2), strict = true)
        @test is_plot(plot_network(en_xn, rd_xn))
        @test is_plot(plot_network(en_xn, prn_pv, w_pv; rd = rd_xn))
        @test is_plot(plot_network(en_xn, pr_pv; rd = rd_xn))
        @test is_plot(plot_network(en_xn, res_pv; rd = rd_xn))
        @test_throws PortfolioOptimisers.IsNothingError plot_network(en_xn, prn_pv)
        # The result arity takes the prior in `pr` and the returns data in `rd`, and views
        # each at the Investable Mask of the result (#2397). With one keyword for both, a
        # prior could not reach an Exogenous Graph.
        @test is_plot(plot_network(en_xn, res_pv; pr = prn_pv, rd = rd_xn))
        @test is_plot(plot_network(en_xn, res_pv; pr = res_pv.pr, rd = rd_xn))
        @test is_plot(plot_network(ne_pv, res_pv; pr = prn_pv))
        @test_throws PortfolioOptimisers.IsNothingError plot_network(en_xn, res_pv;
                                                                     pr = prn_pv)
        cte_xn = CentralityEstimator(; pl = en_xn)
        for p_xn in (plot_centrality(cte_xn, rd_xn),
                     plot_centrality(cte_xn, prn_pv, nx_pv; rd = rd_xn),
                     plot_centrality(cte_xn, res_pv, rd_xn))
            @test is_plot(p_xn)
        end
        @test PortfolioOptimisers.plot_returns_data(prn_pv, rd_xn).nx == nx_pv[keep_pv]
        @test PortfolioOptimisers.plot_returns_data(pr_pv, rd_xn) === rd_xn
    end

    @testset "A plot of a series from weights filters the gaps (#1992)" begin
        X_gp = randn(MersenneTwister(1992), 60, 3) ./ 100
        Xg_gp = copy(X_gp)
        Xg_gp[1:20, 2] .= NaN
        B_gp = vec(sum(X_gp; dims = 2)) ./ 3
        rd_gp = ReturnsResult(; nx = ["a", "b", "c"], X = Xg_gp, nb = ["idx"], B = B_gp)
        res_gp = optimise(EqualWeighted(), ReturnsResult(; nx = ["a", "b", "c"], X = X_gp))
        ser_gp(p) = p.series_list[1][:y]
        Xz_gp = map(x -> isfinite(x) ? x : 0.0, Xg_gp)
        r_gp = ConditionalValueatRisk()
        figs_gp = (plot_portfolio_cumulative_returns, plot_drawdowns, plot_histogram,
                   plot_rolling_drawdowns, (w, x) -> plot_rolling_measure(r_gp, w, x),
                   (res, rd) -> plot_rolling_measure(r_gp, res, rd))
        w0_gp, wh_gp = [0.6, 0.0, 0.4], [0.4, 0.3, 0.3]
        for f in figs_gp[1:5]
            # A gap at a zero weight draws the figure of the complete returns, silently.
            want = ser_gp(f(w0_gp, X_gp))
            @test isequal(@test_logs(min_level = Base.CoreLogging.Warn,
                                     ser_gp(f(w0_gp, Xg_gp))), want)
            @test isequal(@test_logs(min_level = Base.CoreLogging.Warn,
                                     ser_gp(f(w0_gp, rd_gp))), want)
            # A Held Gap contributes zero, with a warning that names the asset.
            want = ser_gp(f(wh_gp, Xz_gp))
            got = @test_logs (:warn, r"Assets \[\"b\"\] carry") ser_gp(f(wh_gp, rd_gp))
            @test isequal(got, want)
            got = @test_logs (:warn, r"Assets \[2\] carry") ser_gp(f(wh_gp, Xg_gp))
            @test isequal(got, want)
        end
        for f in (figs_gp[1:4]..., figs_gp[6])
            @test isequal(@test_logs((:warn, r"Assets \[\"b\"\] carry"),
                                     ser_gp(f(res_gp, rd_gp))),
                          ser_gp(f(res_gp,
                                   ReturnsResult(; nx = ["a", "b", "c"], X = Xz_gp))))
        end
        want = ser_gp(plot_benchmark(w0_gp, X_gp, B_gp))
        @test all(isfinite, want)
        @test ser_gp(plot_benchmark(w0_gp, Xg_gp, B_gp)) == want
        @test ser_gp(plot_benchmark(w0_gp, rd_gp)) == want
        @test @test_logs((:warn, r"Assets \[\"b\"\] carry"),
                         ser_gp(plot_benchmark(res_gp, rd_gp))) ==
              ser_gp(plot_benchmark(fill(1 / 3, 3), Xz_gp, B_gp))
        # The summary plot sends `strict` to the summary.
        @test_throws ArgumentError plot_performance_summary(wh_gp, rd_gp; strict = true)
        @test isequal(ser_gp(plot_performance_summary(w0_gp, rd_gp; strict = true)),
                      ser_gp(plot_performance_summary(w0_gp, X_gp)))
        # `strict` refuses a Held Gap in each plot, and it lets a gap at a zero weight pass.
        for f in (plot_portfolio_cumulative_returns, plot_drawdowns, plot_histogram,
                  plot_rolling_drawdowns,
                  (w, x; kw...) -> plot_rolling_measure(r_gp, w, x; kw...))
            for x in (Xg_gp, rd_gp)
                @test_throws ArgumentError f(wh_gp, x; strict = true)
                @test isequal(ser_gp(f(w0_gp, x; strict = true)), ser_gp(f(w0_gp, X_gp)))
            end
            @test_throws ArgumentError f(res_gp, rd_gp; strict = true)
        end
        @test_throws ArgumentError plot_benchmark(wh_gp, Xg_gp, B_gp; strict = true)
        @test_throws ArgumentError plot_benchmark(wh_gp, rd_gp; strict = true)
        @test_throws ArgumentError plot_benchmark(res_gp, rd_gp; strict = true)
        # The dashboard filters once, and its message names the asset, not the column of the
        # view at the Investable Mask, where "c" is the second column.
        Xd_gp = copy(X_gp)
        Xd_gp[:, 1] .= NaN
        Xd_gp[1:20, 3] .= NaN
        resd_gp = optimise(EqualWeighted(),
                           ReturnsResult(; nx = ["a", "b", "c"], X = Xd_gp[21:60, :]))
        rdd_gp = ReturnsResult(; nx = ["a", "b", "c"], X = Xd_gp)
        dash_gp(x; kw...) = plot_portfolio_dashboard(resd_gp, x; r = r_gp, kw...)
        got = @test_logs (:warn, r"Assets \[\"c\"\] carry") dash_gp(rdd_gp)
        Xdz_gp = map(x -> isfinite(x) ? x : 0.0, Xd_gp)
        want = dash_gp(ReturnsResult(; nx = ["a", "b", "c"], X = Xdz_gp))
        @test length(got.series_list) == length(want.series_list)
        @test all(isequal(g[:y], h[:y])
                  for (g, h) in zip(got.series_list, want.series_list))
        @test_throws ArgumentError dash_gp(rdd_gp; strict = true)
    end

    @testset "A plot of a measure of weights filters the gaps (#2313)" begin
        X_gm = randn(MersenneTwister(2313), 60, 3) ./ 100
        F_gm = randn(MersenneTwister(2314), 60, 2) ./ 100
        Xg_gm = copy(X_gm)
        Xg_gm[1:20, 2] .= NaN
        Xz_gm = map(x -> isfinite(x) ? x : 0.0, Xg_gm)
        nx_gm = ["a", "b", "c"]
        rd_of(X) = ReturnsResult(; nx = nx_gm, X = X, nf = ["f", "g"], F = F_gm)
        rd_gm, rdz_gm = rd_of(Xg_gm), rd_of(Xz_gm)
        res_gm = optimise(EqualWeighted(), rd_of(X_gm))
        ys_gm(p) = [s[:y] for s in p.series_list]
        r_gm = ConditionalValueatRisk()
        re_gm = Regression(; M = randn(MersenneTwister(2315), 3, 2), b = zeros(3))
        w0_gm, wh_gm = [0.6, 0.0, 0.4], [0.4, 0.3, 0.3]
        axes_gm = (; x = r_gm, y = LowOrderMoment(), c = MeanReturn())
        rc_gm(w, d; kw...) = plot_risk_contribution(r_gm, w, d; N = 3, kw...)
        frc_gm(w, d; kw...) = plot_factor_risk_contribution(r_gm, w, d; re = re_gm, N = 3,
                                                            kw...)
        # A gap at a zero weight is silent, and a Held Gap gives one warning for the figure.
        for f in (rc_gm, frc_gm, (w, d; kw...) -> plot_measures(w, d; axes_gm..., kw...),
                  (w, d; kw...) -> plot_measures(w, d; axes_gm..., z = r_gm, kw...),
                  (w, d; kw...) -> plot_efficient_frontier([w, w0_gm], d; axes_gm..., kw...))
            @test isequal(@test_logs(min_level = Base.CoreLogging.Warn,
                                     ys_gm(f(w0_gm, rd_gm; strict = true))),
                          ys_gm(f(w0_gm, rdz_gm)))
            @test isequal(@test_logs((:warn, r"Assets \[\"b\"\] carry"),
                                     ys_gm(f(wh_gm, rd_gm))), ys_gm(f(wh_gm, rdz_gm)))
            @test_throws ArgumentError f(wh_gm, rd_gm; strict = true)
        end
        for f in (rc_gm, frc_gm)
            @test isequal(@test_logs((:warn, r"Assets \[2\] carry"),
                                     ys_gm(f(wh_gm, Xg_gm))), ys_gm(f(wh_gm, Xz_gm)))
            @test_throws ArgumentError f(wh_gm, Xg_gm; strict = true)
        end
        # The result arities, with one warning for each result.
        for f in ((res, rd; kw...) -> plot_risk_contribution(r_gm, res, rd; N = 3, kw...),
                  (res, rd; kw...) -> plot_factor_risk_contribution(r_gm, res, rd; re = re_gm,
                                                                    N = 3, kw...),
                  (res, rd; kw...) -> plot_measures([res], rd; axes_gm..., kw...))
            @test isequal(@test_logs((:warn, r"Assets \[\"b\"\] carry"),
                                     ys_gm(f(res_gm, rd_gm))), ys_gm(f(res_gm, rdz_gm)))
            @test_throws ArgumentError f(res_gm, rd_gm; strict = true)
        end
        # The default `StepwiseRegression` fits each asset on the rows where its return is
        # finite, so both arities plot the loadings of the gapped returns (#2370).
        rr_gm = regression(StepwiseRegression(), Xg_gm, F_gm)
        @test isequal(ys_gm(plot_factor_risk_contribution(r_gm, res_gm, rd_gm; N = 3)),
                      ys_gm(plot_factor_risk_contribution(r_gm, res_gm, rdz_gm; re = rr_gm,
                                                          N = 3)))
        @test is_plot(plot_factor_risk_contribution(r_gm, wh_gm, rd_gm; rd = rd_gm, N = 3))
        # A result with no prior leaves the refusal to the measure.
        res0_gm = PortfolioOptimisers.rebuild_struct(res_gm, (; pr = nothing))
        @test_throws PortfolioOptimisers.IsNothingError plot_measures([res0_gm]; axes_gm...)
        # A result whose prior is returns data filters them too.
        resr_gm = optimise(EqualWeighted(), rd_gm)
        @test isequal(ys_gm(plot_measures([resr_gm]; axes_gm...)),
                      ys_gm(plot_measures([resr_gm], rdz_gm; axes_gm...)))
        # The bars take the names of the returns data, and a data benchmark binds to them.
        p_gm = plot_risk_contribution(r_gm, wh_gm, rdz_gm; N = 3)
        @test xticks(p_gm)[1][2] == nx_gm
        rdb_gm = ReturnsResult(; nx = nx_gm, X = X_gm, nb = ["i"], B = X_gm[:, 1])
        te_gm = TrackingRiskMeasure(; tr = DataBenchmarkTracking())
        @test is_plot(plot_risk_contribution(te_gm, wh_gm, rdb_gm; N = 3))
        # A gapped prior is reduced once, before the measures bind to it.
        pr_gm = prior(EmpiricalPrior(), rd_of(X_gm))
        mu_gm, sigma_gm, Xn_gm = collect(pr_gm.mu), collect(pr_gm.sigma), copy(X_gm)
        mu_gm[2] = NaN
        sigma_gm[2, :] .= NaN
        sigma_gm[:, 2] .= NaN
        Xn_gm[:, 2] .= NaN
        prn_gm = LowOrderPrior(; X = Xn_gm, mu = mu_gm, sigma = sigma_gm)
        prk_gm = LowOrderPrior(; X = X_gm[:, [1, 3]], mu = pr_gm.mu[[1, 3]],
                               sigma = pr_gm.sigma[[1, 3], [1, 3]])
        # The reduced prior and the prior of two assets sum in a different order, so
        # the figures agree to the last bit only.
        @test ys_gm(plot_measures(w0_gm, prn_gm)) ≈
              ys_gm(plot_measures(w0_gm[[1, 3]], prk_gm))
        @test_logs((:warn, r"Assets \[2\] are not investable"),
                   plot_measures(wh_gm, prn_gm))
        @test_throws ArgumentError plot_measures(wh_gm, prn_gm; strict = true)
        @test ys_gm(plot_efficient_frontier([w0_gm, w0_gm], prn_gm)) ≈
              ys_gm(plot_efficient_frontier([w0_gm[[1, 3]], w0_gm[[1, 3]]], prk_gm))
        @test_logs((:warn, r"Assets \[2\] are not investable"),
                   plot_efficient_frontier([res_gm, res_gm], prn_gm))
        @test_throws ArgumentError plot_efficient_frontier([res_gm, res_gm], prn_gm;
                                                           strict = true)
        # A gap of the scenarios at a priced asset is filtered once for a plot, with one
        # message, and it reads as a zero (#3116).
        gapped_gm(v) = LowOrderPrior(; X = (Y = copy(X_gm); Y[1:10, 2] .= v; Y),
                                     mu = pr_gm.mu, sigma = pr_gm.sigma)
        prg_gm, prz_gm = gapped_gm(NaN), gapped_gm(0.0)
        for f in (p -> plot_measures(wh_gm, p; axes_gm...),
                  p -> plot_efficient_frontier([wh_gm, wh_gm], p),
                  p -> plot_risk_contribution(r_gm, wh_gm, p; N = 3))
            a_gm = @test_logs (:warn, r"Assets \[2\] carry") f(prg_gm)
            @test isequal(ys_gm(a_gm), ys_gm(f(prz_gm)))
        end
        @test_throws ArgumentError plot_measures(wh_gm, prg_gm; axes_gm..., strict = true)
        # The figure of a result views the prior at the mask, where asset 3 is the second
        # asset. The message keeps the position of the caller.
        gap3_gm(X) = LowOrderPrior(; X = (Y = copy(X); Y[1:10, end] .= NaN; Y),
                                   mu = zeros(size(X, 2)), sigma = one(X'X))
        pr3_gm = gap3_gm(X_gm)
        rs3_gm = NaiveOptimisationResult(; pr = gap3_gm(X_gm[:, [1, 3]]), wb = nothing,
                                         retcode = OptimisationSuccess(), w = [0.6, 0.4],
                                         imsk = BitVector([1, 0, 1]), fb = nothing)
        for f in (() -> plot_measures([rs3_gm], pr3_gm; axes_gm...),
                  () -> plot_measures([rs3_gm]; axes_gm...),
                  () -> plot_efficient_frontier(rs3_gm, pr3_gm),
                  () -> plot_efficient_frontier(rs3_gm, rd_of(X_gm)),
                  () -> plot_efficient_frontier([rs3_gm], rd_of(X_gm)),
                  () -> plot_portfolio_cumulative_returns(rs3_gm, pr3_gm),
                  () -> plot_portfolio_cumulative_returns(rs3_gm),
                  () -> plot_risk_contribution(r_gm, rs3_gm, pr3_gm))
            @test_logs (:warn, r"Assets \[\"?3\"?\] carry") f()
        end
    end

    @testset "Every result arity pairs the result's two universes (#884)" begin
        # The rest of the class the `plot_network` fix above named. A result carries `w` on
        # the caller's universe, and `pr` and `fees` on the one the fit solved, so an arity
        # that read two of the three separately raised, or drew four bars under five names.
        # Every arity now reads the three through `result_investable_view`, and a drawn
        # figure of a result draws the investable universe, each bar under its own name.
        rng_ru = MersenneTwister(884)
        T_ru, N_ru = 160, 5
        X_ru = randn(rng_ru, T_ru, N_ru) ./ 100 .+ 0.0005
        nx_ru = ["a", "b", "c", "d", "e"]
        k_ru, keep_ru = 3, [1, 2, 4, 5]
        rd_ru = ReturnsResult(; nx = nx_ru, X = X_ru)
        pr_ru = prior(EmpiricalPrior(), rd_ru)
        mu_ru = collect(pr_ru.mu)
        sigma_ru = collect(pr_ru.sigma)
        Xn_ru = collect(pr_ru.X)
        mu_ru[k_ru] = NaN
        sigma_ru[k_ru, :] .= NaN
        sigma_ru[:, k_ru] .= NaN
        Xn_ru[:, k_ru] .= NaN
        prn_ru = LowOrderPrior(; X = Xn_ru, mu = mu_ru, sigma = sigma_ru)
        fees_ru = Fees(; l = fill(0.001, N_ru))
        res_ru = optimise(MeanRisk(;
                                   opt = JuMPOptimiser(; pe = prn_ru, slv = slv,
                                                       fees = fees_ru)), rd_ru)
        @test PortfolioOptimisers.result_investable_mask(res_ru) ==
              BitVector([1, 1, 0, 1, 1])
        @test length(res_ru.fees.l) == length(keep_ru)
        ticks_ru(p) = p[1][:xaxis][:ticks][2]
        ys_ru(p) = p.series_list[1][:y]

        # The two raising arities of each figure draw.
        @test is_plot(plot_portfolio_cumulative_returns(res_ru))
        @test is_plot(plot_portfolio_cumulative_returns(res_ru, prn_ru))
        @test is_plot(plot_portfolio_cumulative_returns(res_ru, rd_ru))
        @test is_plot(plot_asset_cumulative_returns(res_ru))
        @test is_plot(plot_asset_cumulative_returns(res_ru, prn_ru))
        @test is_plot(plot_asset_cumulative_returns(res_ru, rd_ru))
        @test is_plot(plot_risk_contribution(r_cvr, res_ru, prn_ru))
        @test is_plot(plot_risk_contribution(r_cvr, res_ru, rd_ru))
        @test is_plot(plot_drawdowns(res_ru, rd_ru))
        @test is_plot(plot_histogram(res_ru, rd_ru))
        @test is_plot(plot_rolling_measure(r_cvr, res_ru, rd_ru))
        @test is_plot(plot_rolling_drawdowns(res_ru, rd_ru))
        @test is_plot(plot_measures([res_ru]))
        @test is_plot(plot_measures([res_ru], prn_ru))
        @test is_plot(plot_efficient_frontier(res_ru, rd_ru))
        @test is_plot(plot_efficient_frontier(res_ru, prn_ru))
        @test is_plot(plot_efficient_frontier([res_ru, res_ru], rd_ru))
        @test is_plot(plot_portfolio_dashboard(res_ru, rd_ru; r = r_cvr))
        @test is_plot(plot_portfolio_dashboard(res_ru, prn_ru))
        @test is_plot(plot_correlation(res_ru, rd_ru))
        @test is_plot(plot_eigenspectrum(res_ru, rd_ru))

        # The portfolio series is the one the hand-reduced problem scores, under the
        # reduced fee, and the caller's carrier gives the same series as the result's own.
        ret_ru = calc_net_returns(res_ru.w[keep_ru], X_ru[:, keep_ru],
                                  Fees(; l = fill(0.001, length(keep_ru))))
        cum_ru = cumulative_returns(ret_ru, false)
        @test ys_ru(plot_portfolio_cumulative_returns(res_ru)) ≈ cum_ru
        @test ys_ru(plot_portfolio_cumulative_returns(res_ru, prn_ru)) ≈ cum_ru
        @test ys_ru(plot_portfolio_cumulative_returns(res_ru, rd_ru)) ≈ cum_ru

        # The mislabelling arities label each bar with its own asset: the caller's names
        # viewed at the mask, or the asset's own index when the caller gives none.
        # `plot_mu` takes the count explicitly: its default is the effective number of the
        # magnitudes, which truncates this universe.
        Nk_ru = length(keep_ru)
        @test ticks_ru(plot_mu(res_ru, rd_ru; N = Nk_ru)) == nx_ru[keep_ru]
        @test ticks_ru(plot_sigma(res_ru, rd_ru)) == nx_ru[keep_ru]
        @test ticks_ru(plot_risk_contribution(r_cvr, res_ru, rd_ru)) == nx_ru[keep_ru]
        @test ticks_ru(plot_risk_contribution(r_cvr, res_ru, prn_ru)) == keep_ru
        @test ticks_ru(plot_mu(res_ru; N = Nk_ru)) == string.(keep_ru)
        # The bars are the reduced prior's own, under the reduced names.
        @test isequal(ys_ru(plot_mu(res_ru, rd_ru)),
                      ys_ru(plot_mu(pr_ru.mu[keep_ru], nx_ru[keep_ru])))
        @test is_plot(plot_prior(res_ru, rd_ru))
        @test size(plot_correlation(res_ru, rd_ru).series_list[1][:z]) ==
              (length(keep_ru), length(keep_ru))
        pred_ru = predict(res_ru, rd_ru, collect(130:T_ru))
        @test ticks_ru(plot_mu(pred_ru, rd_ru; N = Nk_ru)) == nx_ru[keep_ru]
        @test is_plot(plot_sigma(pred_ru))
        # A fold carries its weights on the caller's universe and its names on the investable
        # one, so the composition views the weights at the mask. It raised a `BoundsError`.
        @test ticks_ru(plot_composition(pred_ru; N = Nk_ru)) == nx_ru[keep_ru]
        @test isequal(ys_ru(plot_composition(pred_ru; N = Nk_ru)),
                      ys_ru(plot_composition(res_ru.w[keep_ru], nx_ru[keep_ru]; N = Nk_ru)))
    end

    @testset "The sweep of src/22_Plotting.jl (#1075, #1325)" begin
        # Each claim the docstrings of `src/22_Plotting.jl` state, checked with numbers. A bar
        # is a polygon of six vertices, so the height of bar `i` is entry `6(i - 1) + 1` of the
        # series' `:y`, and a `NaN` bar draws no polygon. A horizontal line keeps its level in
        # `:y`, and a horizontal bar keeps its length in `:x`.
        import Distributions
        bars_sw(p, i = 1) = p.series_list[i][:y][1:6:end]
        level_sw(p) = p.series_list[end][:y][1]
        PO_sw = PortfolioOptimisers
        EXT_sw = Base.get_extension(PortfolioOptimisers, :PortfolioOptimisersPlotsExt)
        rng_sw = StableRNG(1075)
        T_sw, N_sw = 80, 5
        X_sw = randn(rng_sw, T_sw, N_sw) ./ 100 .+ 0.0003
        w_sw = [0.35, 0.25, 0.2, 0.15, 0.05]
        nx_sw = string.('a':'e')
        ret_sw = X_sw * w_sw
        rd_sw = ReturnsResult(; X = X_sw, nx = nx_sw)

        # ── relevant_assets: the count reads shares, so it does not move with the scale ──
        mu_sw = [5e-4, 4e-4, 3e-4, 2e-4, 1e-4, 1e-4, 5e-5, 5e-5]
        @test PO_sw.relevant_assets(mu_sw, 8)[1] == 6
        @test PO_sw.relevant_assets(252 .* mu_sw, 8)[1] == 6
        deg_sw = [5.0, 4, 3, 3, 2, 1, 1, 1]
        @test PO_sw.relevant_assets(deg_sw, 8)[1] == 7
        @test PO_sw.relevant_assets(100 .* deg_sw, 8)[1] == 7
        # A long-short book of gross two fell into the share branch and drew one asset.
        @test PO_sw.relevant_assets([0.9, -0.5, 0.4, 0.2], 4)[1] == 4
        # With nothing to rank, every entry is drawn. Both raised an `InexactError`.
        @test PO_sw.relevant_assets(zeros(4), 4) == (4, [1, 2, 3, 4])
        @test PO_sw.relevant_assets(fill(NaN, 3), 3)[1] == 3
        @test PO_sw.relevant_assets(zeros(3), 3, 0.5)[1] == 3
        # A share keeps strictly more than `1 - n` of the magnitude.
        @test PO_sw.relevant_assets([0.5, 0.3, 0.2], 3, 0.25)[1] == 2
        @test PO_sw.relevant_assets([0.5, 0.5], 2, 0.5)[1] == 2
        @test PO_sw.relevant_assets(w_sw, 5, 0.5)[1] == 2
        # A count is clamped to `[1, M]`.
        @test PO_sw.relevant_assets([0.5, 0.3, 0.2], 3, 2)[1] == 2
        @test PO_sw.relevant_assets([0.5, 0.3, 0.2], 3, 7.2)[1] == 3
        # A non-finite entry ranks as a zero, among the zeros by position.
        @test PO_sw.relevant_assets([NaN, 0.0, 1.0], 3, 3)[2] == [3, 1, 2]
        # The asset figure takes a share too; its `N` was typed `Integer`.
        p_sw = plot_asset_cumulative_returns(w_sw, X_sw; nx = nx_sw, N = 0.5)
        @test [s[:label] for s in p_sw.series_list] == ["a", "b", "Others"]

        # ── the finite helpers ────────────────────────────────────────────────────────
        @test PO_sw.finite_magnitudes([NaN, -2.0, Inf]) == [0.0, 2.0, 0.0]
        @test PO_sw.finite_symmetric_clim([NaN NaN; NaN NaN]) == (0.0, 0.0)
        @test_throws ArgumentError PO_sw.finite_symmetric_clim(zeros(0, 0))
        @test PO_sw.finite_columns([1.0 NaN 3.0; 4.0 5.0 6.0], [3, 2, 1]) == [3, 1]

        # ── composition and risk contribution ────────────────────────────────────────
        p_sw = plot_composition(w_sw, nx_sw; N = 2)
        @test bars_sw(p_sw) ≈ [0.35, 0.25, 0.4]
        @test p_sw[1][:xaxis][:ticks][2] == ["a", "b", "Others"]
        r_sw = ConditionalValueatRisk()
        rc_sw = risk_contribution(r_sw, w_sw, X_sw)
        p_sw = plot_risk_contribution(r_sw, w_sw, X_sw; N = N_sw)
        @test bars_sw(p_sw) ≈ rc_sw ./ sum(rc_sw)
        @test level_sw(p_sw) ≈ 1 / N_sw
        p_sw = plot_risk_contribution(r_sw, w_sw, X_sw; N = N_sw, percentage = false)
        @test bars_sw(p_sw) ≈ rc_sw
        @test level_sw(p_sw) ≈ mean(rc_sw)
        # Each stacked figure names one segment per asset, not per portfolio.
        ws_sw = [w_sw, reverse(w_sw), fill(0.2, N_sw)]
        @test unique([s[:label] for s in plot_stacked_bar_composition(ws_sw).series_list]) ==
              string.(1:N_sw)
        @test [s[:label] for s in plot_stacked_area_composition(ws_sw).series_list] ==
              string.(1:N_sw)

        # ── the return figures ────────────────────────────────────────────────────────
        p_sw = plot_histogram(w_sw, X_sw)
        xs_sw = p_sw.series_list[end][:x]
        @test length(xs_sw) == ceil(Int, 4 * sqrt(T_sw))
        @test extrema(xs_sw) == extrema(ret_sw)
        # The Normal fit is the maximum likelihood one, divisor `T`.
        m_sw = mean(ret_sw)
        s_sw = sqrt(sum(abs2, ret_sw .- m_sw) / T_sw)
        @test p_sw.series_list[end][:y] ≈
              exp.(-((xs_sw .- m_sw) ./ s_sw) .^ 2 ./ 2) ./ (s_sw * sqrt(2 * pi))
        @test length(plot_histogram(w_sw, X_sw; points = 7).series_list[end][:x]) == 7
        W_sw = ceil(Int, sqrt(T_sw))
        p_sw = plot_rolling_measure(r_sw, w_sw, X_sw)
        @test p_sw.series_list[1][:y] ≈ PO_sw.rolling_window_measure(r_sw, ret_sw, W_sw)
        @test p_sw.series_list[1][:x][1] == W_sw
        p_sw = plot_rolling_drawdowns(w_sw, X_sw; window = 10)
        dd_sw = [100 * minimum(drawdowns(ret_sw[(t - 9):t], false)) for t in 10:T_sw]
        @test p_sw.series_list[1][:y] ≈ dd_sw
        @test maximum(dd_sw) <= 0
        # A window longer than the series draws nothing, so it raises.
        @test_throws DomainError plot_rolling_drawdowns(w_sw, X_sw; window = T_sw + 1)
        ps_sw = performance_summary(w_sw, X_sw)
        v_sw = [ps_sw.ann_return * 100, ps_sw.ann_volatility * 100, ps_sw.sharpe,
                ps_sw.sortino, ps_sw.calmar, ps_sw.max_drawdown * 100, ps_sw.cvar * 100,
                ps_sw.excess_return * 100, ps_sw.tracking_error * 100,
                ps_sw.information_ratio, ps_sw.turnover * 100]
        p_sw = plot_performance_summary(ps_sw)
        @test length(p_sw[1][:xaxis][:ticks][2]) == 11
        @test all(isnan, v_sw[8:11])
        @test bars_sw(p_sw) ≈ filter(!isnan, v_sw)
        p_sw = plot_turnover(ws_sw)
        @test p_sw.series_list[1][:y] ≈ [sum(abs, ws_sw[k] - ws_sw[k - 1]) for k in 2:3]
        @test p_sw.series_list[1][:x] == 2:3

        # ── the moment figures ────────────────────────────────────────────────────────
        S_sw = cov(X_sw)
        q_sw = N_sw / T_sw
        s2_sw = tr(S_sw) / N_sw
        p_sw = plot_eigenspectrum(S_sw; n_obs = T_sw)
        @test bars_sw(p_sw) ≈ sort(eigvals(Symmetric(S_sw)); rev = true)
        @test p_sw.series_list[3][:y][1] ≈ s2_sw * (1 + sqrt(q_sw))^2
        @test p_sw.series_list[4][:y][1] ≈ s2_sw * (1 - sqrt(q_sw))^2
        # With more assets than observations the lower edge is not drawn.
        @test length(plot_eigenspectrum(S_sw; n_obs = 3).series_list) == 3
        hpr_sw = prior(HighOrderPriorEstimator(), rd_sw)
        kt_sw = hpr_sw.kt
        @test level_sw(plot_cokurtosis(kt_sw)) ≈ tr(kt_sw) / size(kt_sw, 1)
        C_sw = StatsBase.cov2cor(S_sw, sqrt.(diag(S_sw)))
        p_sw = plot_correlation(S_sw)
        @test Matrix(p_sw.series_list[1][:z].surf) ≈ C_sw
        @test p_sw[1][:clims] == (-1.0, 1.0)
        @test plot_correlation(C_sw)[1][:clims] == extrema(C_sw)
        # A pair with no correlation is a blank cell, and the finite cells set the limits.
        C_gap = copy(C_sw)
        C_gap[1, 2] = C_gap[2, 1] = NaN
        @test plot_correlation(C_gap)[1][:clims] == extrema(filter(isfinite, C_gap))
        # `plot_sigma` reads `N` as a count and draws every asset without one.
        @test length(bars_sw(plot_sigma(S_sw))) == N_sw
        @test length(bars_sw(plot_sigma(S_sw; N = 0.5))) == 1
        # The coskewness guard runs before the default names, so it raises its own error.
        hpr_nosk = HighOrderPrior(; pr = prior(EmpiricalPrior(), rd_sw), kt = kt_sw,
                                  L2 = hpr_sw.L2, S2 = hpr_sw.S2)
        @test_throws ArgumentError plot_coskewness(hpr_nosk)
        cte_sw = CentralityEstimator()
        sc_sw = centrality_vector(cte_sw, X_sw).X
        p_sw = plot_centrality(cte_sw, X_sw, nx_sw; N = 2)
        @test bars_sw(p_sw) ≈ sort(sc_sw ./ sum(sc_sw); rev = true)[1:2]
        @test sum(bars_sw(p_sw)) < 1

        # ── a high order prior over a factor prior keeps its factor block in `pr.pr` ──
        F_sw = randn(rng_sw, T_sw, 2) ./ 100
        rdF_sw = ReturnsResult(; X = X_sw, nx = nx_sw, F = F_sw, nf = ["f1", "f2"])
        fpr_sw = prior(FactorPrior(), rdF_sw)
        hof_sw = prior(HighOrderPriorEstimator(; pe = FactorPrior()), rdF_sw)
        @test isnothing(hof_sw.f_pr)
        @test PO_sw.factor_plot_prior(hof_sw) === hof_sw.pr.f_pr
        # The four factor figures raised a `FieldError` on this carrier.
        @test bars_sw(plot_factor_mu(hof_sw; N = 2)) ≈ fpr_sw.f_pr.mu
        @test is_plot(plot_factor_sigma(hof_sw))
        @test plot_factor_forecast_correlation(hof_sw)[1][:clims] == (-1.0, 1.0)
        p_sw = plot_factor_forecast_volatilities(hof_sw; ppy = 252)
        @test p_sw.series_list[1][:x][1:6:end] ≈ sort(sqrt.(diag(fpr_sw.f_pr.sigma) .* 252))

        # ── the clustering figures pass `dims` and reduce a gapped prior ──────────────
        cle_sw = ClustersEstimator()
        z_sw(p) = Matrix(p[3].series_list[1][:z].surf)
        @test z_sw(plot_clusters(cle_sw, Matrix(X_sw'), nx_sw; dims = 2)) ≈
              z_sw(plot_clusters(cle_sw, X_sw, nx_sw))
        # A carrier holds its observations along the rows. Its bridge passes `dims = 1`
        # after the caller's keywords, so `dims = 2` has no effect (#1348).
        @test z_sw(plot_clusters(cle_sw, rd_sw; dims = 2)) ==
              z_sw(plot_clusters(cle_sw, rd_sw))
        pr_sw = prior(EmpiricalPrior(), rd_sw)
        Xn_sw = collect(pr_sw.X)
        Xn_sw[:, 3] .= NaN
        mun_sw = collect(pr_sw.mu)
        mun_sw[3] = NaN
        sn_sw = collect(pr_sw.sigma)
        sn_sw[3, :] .= NaN
        sn_sw[:, 3] .= NaN
        prn_sw = LowOrderPrior(; X = Xn_sw, mu = mun_sw, sigma = sn_sw)
        keep_sw = [1, 2, 4, 5]
        # Both raised an `IsNonFiniteError`; both now draw the investable universe.
        @test plot_dendrogram(cle_sw, prn_sw, nx_sw)[1][:xaxis][:ticks][2] ==
              plot_dendrogram(cle_sw, X_sw[:, keep_sw], nx_sw[keep_sw])[1][:xaxis][:ticks][2]
        @test size(z_sw(plot_clusters(cle_sw, prn_sw, nx_sw))) ==
              (length(keep_sw), length(keep_sw))

        # ── the attribution rows rank by finite magnitude ────────────────────────────
        @test EXT_sw.attribution_plot_rows([NaN, 1.0, 0.5], 1) == [2]
        @test EXT_sw.attribution_plot_rows([0.1, NaN, -2.0, 0.5], 2) == [3, 4]

        # ── the cross-validation figures ─────────────────────────────────────────────
        mpred_sw = cross_val_predict(MeanRisk(; opt = JuMPOptimiser(; slv = slv)), rd_sw,
                                     IndexWalkForward(40, 20))
        rs_sw = [ConditionalValueatRisk(), MaximumDrawdown()]
        max_sw = [expected_risk(rs_sw, p; sca = MaximumScalariser()) for p in mpred_sw.pred]
        sum_sw = [expected_risk(rs_sw, p) for p in mpred_sw.pred]
        # `sca` reached the bar attributes and never the scores.
        @test bars_sw(plot_cv_scores(rs_sw, mpred_sw; sca = MaximumScalariser())) ≈ max_sw
        @test bars_sw(plot_cv_scores(rs_sw, mpred_sw)) ≈ sum_sw
        @test !(max_sw ≈ sum_sw)
        # A population draws one bar for each path, scored under the same `sca`.
        ppred_sw = PopulationPredictionResult(; pred = [mpred_sw, mpred_sw])
        pmax_sw = expected_risk(rs_sw, mpred_sw; sca = MaximumScalariser())
        @test bars_sw(plot_cv_scores(rs_sw, ppred_sw; sca = MaximumScalariser())) ≈
              [pmax_sw, pmax_sw]
        # A path scores to one number, which the scatter raised on. `plt` is drawn into.
        base_sw = plot(; title = "base")
        @test plot_measures(mpred_sw; plt = base_sw) === base_sw
        @test base_sw.series_list[1][:x] ≈
              [expected_risk(ConditionalValueatRisk(), mpred_sw)]
        @test length(plot_measures(mpred_sw.pred[1]).series_list[1][:x]) == 1

        # ── the cross-sectional and forecast reference lines ─────────────────────────
        Ms_sw = permutedims(randn(rng_sw, 10, 8, 3), (2, 3, 1))
        csr_sw = CrossSectionalRegression(; f = 0.02 * randn(rng_sw, 10, 3),
                                          eps = 0.01 * randn(rng_sw, 10, 8),
                                          n = fill(8, 10))
        csfm_sw = CrossSectionalFactorModel(; M = Ms_sw[:, :, 10], b = zeros(8),
                                            csr = csr_sw, Ms = Ms_sw,
                                            rw = abs.(randn(rng_sw, 10, 8)) .+ 0.1,
                                            nf = ["value", "size", "momentum"], lag = 1)
        # The line was fixed at 0.05 whatever the threshold.
        for c_sw in (2, 3)
            p_sw = plot_cross_sectional_regression_t_stat_exceedance_rate(csfm_sw;
                                                                          threshold = c_sw)
            @test level_sw(p_sw) ≈ 2 * Distributions.ccdf(Distributions.Normal(), c_sw)
        end
        @test level_sw(plot_exposure_vif(csfm_sw)) == 1.0
        eps_sw = randn(rng_sw, 24, 6) ./ 100
        y_sw = PO_sw.forward_mean_returns(eps_sw, 1, 1)
        alpha_sw() = [t < 24 ? eps_sw[t + 1, i] + randn(rng_sw) / 400 : randn(rng_sw) / 100
                      for t in 1:24, i in 1:6]
        fes_sw = [forecast_evaluation(alpha_sw(), y_sw; ppy = 252),
                  forecast_evaluation(alpha_sw(), y_sw; ppy = 252)]
        # A compounded book starts near one, so its break-even line is one.
        @test level_sw(plot_forecast_cumulative_returns(fes_sw)) == 0.0
        @test level_sw(plot_forecast_cumulative_returns(fes_sw; compound = true)) == 1.0
        ic_sw = forecast_ic(fes_sw[1])
        @test plot_forecast_cumulative_ic(fes_sw[1]).series_list[1][:y] ≈
              cumsum([isfinite(x) ? x : zero(x) for x in view(ic_sw, :, 1)])
        roll_sw = [t < 3 ? NaN : let v = filter(isfinite, ic_sw[(t - 2):t, 1])
                       isempty(v) ? NaN : mean(v)
                   end for t in axes(ic_sw, 1)]
        @test isapprox(plot_forecast_rolling_ic(fes_sw[1]; window = 3).series_list[1][:y],
                       roll_sw; nans = true)
    end
end
