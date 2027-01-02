#=
The split of a Return Forecast follows the Unseen Member rule of its prior (#3193).

The prior splits its Return Forecast into the part that the latest exposures span and the rest. An
asset with no forecast, or with no return on the last row, has no weight in the split. When no asset
of a country has a weight, the design of the split is deficient, and before the fix the answer
depended on the member that the family drops. Under `ZeroUnseenMember` the split now gives the
member a coefficient of zero, as the factor regression does.
=#

@testset "The split of a Return Forecast follows the Unseen Member rule (#3193)" begin
    PO = PortfolioOptimisers
    T, N = 80, 12
    names = ["Banks", "Energy", "Software"]
    industry = [names[mod1(i, 3)] for i in 1:N]
    # A constant market capitalisation gives each row the same zero-sum condition. The moments of
    # the factor returns then do not depend on the dropped member, so the `lambda` that reads
    # them states the dependence of the split alone.
    function split_data(closed = falses(N); constant::Bool = false, closed_rows = T:T)
        rng = StableRNG(7)
        m = 0.01 .* randn(rng, T)
        g = 0.01 .* randn(rng, T, 3)
        X = [m[t] + g[t, mod1(i, 3)] for t in 1:T, i in 1:N] .+ 0.003 .* randn(rng, T, N)
        mcap = 1e9 .* exp.(0.5 .* randn(rng, 1, N)) .*
               exp.(cumsum(0.01 .* randn(rng, T, N); dims = 1))
        mcap[:, industry .== "Software"] .*= 3
        X[closed_rows, closed] .= NaN
        if constant
            mcap .= mcap[T:T, :]
        end
        pnl = asset_panel([NumericPanelInput(; name = "market_cap", vals = mcap),
                           CategoricalPanelInput(; name = "industry",
                                                 vals = repeat(permutedims(industry), T))];
                          amsk = trues(T, N), emsk = trues(T, N))
        return ReturnsResult(; nx = ["a$i" for i in 1:N], X = X, pnl = pnl)
    end
    one_hot = "industry" => OneHotExposure(; field = "industry", family = "industry")
    est(drop; factors = ["market" => ConstantExposure(), one_hot], kw...) = CrossSectionalFactorPrior(;
                                                                                                      factors = factors,
                                                                                                      families = ["industry" =>
                                                                                                                      drop],
                                                                                                      min_assets = 4,
                                                                                                      pe = EmpiricalPrior(),
                                                                                                      kw...)
    drops = "industry=" .* names
    value(b, e, s) = [k == "Banks" ? b : k == "Energy" ? e : s for k in industry]
    gap = CustomValueReturnForecast(; mu = value(NaN, 0.002, 0.004))
    full = CustomValueReturnForecast(; mu = value(0.001, 0.002, 0.004))
    rows(rd, r) = PO.port_opt_view(rd, r, :)

    @testset "The default factor covariance does not depend on the dropped member" begin
        # The regime multiplier of `PortfolioTarget` reads one portfolio of the factors. It reads
        # every member (#3260), so the `lambda` that reads the factor moments depends on the
        # dropped member under no target.
        rd = split_data(; constant = true)
        ce(; kw...) = EmpiricalPrior(; me = ExpWeightedExpectedReturns(),
                                     ce = RegimeAdjustedExpWeightedCovariance(;
                                                                              centring = PreCentred(),
                                                                              kw...))
        base = CrossSectionalFactorPrior(; factors = ["market" => ConstantExposure()])
        @test base.pe.ce.regime_target === MahalanobisTarget()
        lambdas(pe) = [prior(est(d; rfe = full, pe = pe), rd).rr.lambda for d in drops]
        l = lambdas(base.pe)
        @test all(x -> isapprox(x, l[1]; rtol = 1e-8), l)
        @test l == lambdas(ce(; regime_target = MahalanobisTarget()))
        p = lambdas(ce(; regime_target = PortfolioTarget()))
        @test all(x -> isapprox(x, p[1]; rtol = 1e-8), p)
    end

    @testset "A member with no forecast" begin
        rd = split_data()
        spanned = [prior(est(d; rfe = gap, lambda = 0.0), rd) for d in drops]
        for p in spanned
            @test p.f_pr.mu ≈ spanned[1].f_pr.mu atol = 1e-15
            # Zero to rounding: the family states the return of its dropped member as a sum.
            @test abs(p.f_pr.mu[2]) < 1e-17
            @test p.f_pr.mu ≈ [0.00355, 0, -0.00155, 0.00045] atol = 5e-6
            # The zero-sum condition of the last row holds over the two members that are seen.
            w = [sum(p.rr.bw[end, industry .== k]) for k in names]
            @test abs(sum(w .* p.f_pr.mu[2:4])) < 1e-12 * sum(w .* abs.(p.f_pr.mu[2:4]))
            # The forecast is constant in each industry, so the exposures span all of it.
            @test p.mu[2:3] ≈ [0.002, 0.004] rtol = 1e-12
        end
        blend = [prior(est(d; rfe = gap), split_data(; constant = true)) for d in drops]
        for p in blend
            @test p.rr.lambda ≈ blend[1].rr.lambda rtol = 1e-10
            @test p.mu ≈ blend[1].mu rtol = 1e-10 nans = true
        end
    end

    @testset "A member with no return on the last row" begin
        for closed in names
            rd = split_data(industry .== closed; constant = true)
            for kw in ((; lambda = 0.0), (;))
                # The factor prior of this fit takes no gap, so the mask of the unfitted returns
                # is off.
                ps = [prior(est(d; rfe = full, ufmask = UnmaskedUnfittedReturn(), kw...),
                            rd) for d in drops]
                for p in ps
                    @test p.f_pr.mu ≈ ps[1].f_pr.mu rtol = 1e-10
                    @test p.rr.lambda ≈ ps[1].rr.lambda rtol = 1e-10
                    @test p.mu ≈ ps[1].mu rtol = 1e-10
                end
                if !isempty(kw)
                    @test abs(ps[1].f_pr.mu[findfirst(==(closed), names) + 1]) < 1e-17
                end
            end
        end
    end

    @testset "The solved rule keeps the least-norm answer" begin
        p = prior(est("industry=Banks"; rfe = gap, lambda = 0.0,
                      unseen = SolvedUnseenMember()), split_data())
        q = p.rr.rw[end, :]
        q[industry .== "Banks"] .= 0
        L = p.rr.L
        a = replace(gap.mu, NaN => 0.0)
        g = pinv(sqrt.(q) .* L) * (sqrt.(q) .* a)
        @test L * g ≈ (p.rr.M * p.f_pr.mu) rtol = 1e-10
    end

    @testset "A split with no Unseen Member is the regression on the reduced exposures" begin
        p = prior(est("industry=Banks"; rfe = full, lambda = 0.0), split_data())
        cre = CrossSectionalLinearRegression()
        w = p.rr.rw[end, :]
        s = PO.cross_sectional_alpha_split(cre, full.mu, p.rr.L, w)
        basis = PO.cross_sectional_split_basis(p.rr.fcb, size(p.rr.rw, 1), 4)
        t = PO.cross_sectional_alpha_split(cre, full.mu, p.rr.L, w, p.rr.unseen, basis,
                                           p.rr.M)
        @test s.g == t.g && s.ap == t.ap
        @test isnothing(PO.cross_sectional_split_basis(nothing, 1, 4))
    end

    @testset "An observed factor, the history of the forecast, and the carry fold" begin
        rng = StableRNG(11)
        E = randn(rng, T, 1) ./ 100
        # The banks are closed on the last ten rows, so each of those rows has an Unseen Member.
        base = split_data(industry .== "Banks"; constant = true, closed_rows = (T - 9):T)
        rd = ReturnsResult(; nx = base.nx, X = base.X, ne = ["fx"], E = E, pnl = base.pnl)
        scores = DescriptorScores(; descriptors = [LogMarketCap()])
        rfe = FixedWeightedReturnForecast(; scores = scores, scale = 0.02)
        # The observed factor ends the factor axis, and the split leaves it out.
        fx = "fx" => ObservedExposure(;
                                      xe = CompositeExposure(; descriptors = [LogMarketCap()],
                                                             family = "style"), series = "fx")
        factors = ["market" => ConstantExposure(), one_hot, fx]
        for lambda in (0.0, PrecisionBlend(; err = ForecastHistoryError())),
            c in (1.0, ForecastCalibrationSlope())

            ps = [prior(est(d; factors = factors, rfe = rfe, lambda = lambda, c = c,
                            ufmask = UnmaskedUnfittedReturn()), rd) for d in drops]
            for (d, p) in zip(drops, ps)
                @test p.rr.lambda ≈ ps[1].rr.lambda rtol = 1e-8
                @test p.rr.c ≈ ps[1].rr.c rtol = 1e-8
                @test p.f_pr.mu ≈ ps[1].f_pr.mu rtol = 1e-8
                @test p.mu ≈ ps[1].mu rtol = 1e-8 nans = true
                st = est(d; factors = factors, rfe = rfe, lambda = lambda, c = c,
                         ufmask = UnmaskedUnfittedReturn())
                for r in (1:45, 46:69, 70:71, 72:72, 73:T)
                    st = partial_fit!(st, rows(rd, r))
                end
                q = prior(st)
                @test q.f_pr.mu ≈ p.f_pr.mu rtol = 1e-8
                @test q.mu ≈ p.mu rtol = 1e-8 nans = true
            end
        end
    end
end
