#=
Observed factors on `CrossSectionalFactorPrior` (#1368, ADR 0184). An observed member declares
factors whose return the caller observes, read from the Exogenous Series by name. The regression
runs on the returns net of them, and they then follow the estimated factors on every axis of the
factor model. `CurrencyExposure` gives one Currency Factor per currency level, and
`ObservedExposure` gives one factor from a member it wraps.

The fixture holds two currencies. The base-currency return of an asset is its local return plus
the Currency Excess Return of its currency, so the derived local return of the fit is the local
return the fixture drew, and the estimated factor is recovered from it.
=#
using Dates, Statistics

function obs_fixture(; T = 80, N = 12, seed = 1_368, amsk = trues(T, N), R = nothing,
                     Eo = nothing, warm = 0)
    # The warm-up is a run of leading observations with no active asset.
    amsk = copy(amsk)
    amsk[1:warm, :] .= false
    rng = StableRNG(seed)
    beta = collect(range(0.6, 1.4; length = N))
    fl = 0.01 .* randn(rng, T)
    loc = fl .* transpose(beta) .+ 0.002 .* randn(rng, T, N)
    Rc = isnothing(R) ? hcat(0.003 .* randn(rng, T), 0.002 .* randn(rng, T)) : R
    lv = ["EUR", "USD"]
    code = [i <= N ÷ 2 ? 2 : 1 for i in 1:N]
    X = loc .+ Rc[:, code]
    B = repeat(transpose(beta), T)
    mcap = ones(T, N)
    X[.!amsk] .= NaN
    pnl = asset_panel([NumericPanelInput(; name = "beta", vals = B),
                       NumericPanelInput(; name = "market_cap", vals = mcap),
                       CategoricalPanelInput(; name = "currency",
                                             vals = repeat(permutedims(lv[code]), T))];
                      amsk = amsk, emsk = copy(amsk))
    rd = ReturnsResult(; nx = ["a$i" for i in 1:N], X = X, ne = lv,
                       E = isnothing(Eo) ? Rc : Eo, pnl = pnl)
    return (; rd, loc, fl, R = Rc, code, beta)
end
function obs_pass(field, family)
    return CompositeExposure(; descriptors = [Passthrough(; field = field)],
                             outlier = nothing, scoring = nothing, family = family)
end
function obs_prior(; kwargs...)
    return CrossSectionalFactorPrior(; lambda = 1,
                                     factors = ["beta" => obs_pass("beta", "market"),
                                                "currency" => CurrencyExposure()], bp = 0,
                                     wa = MarketCapWeights(; p = 0), min_assets = 3,
                                     kwargs...)
end

@testset "Observed factors" begin
    PO = PortfolioOptimisers

    @testset "Currency factors are stored as direct factors" begin
        fx = obs_fixture()
        pr = prior(obs_prior(), fx.rd)
        rr = pr.rr
        @test rr.nf == ["beta", "currency=EUR", "currency=USD"]
        @test rr.fam == ["market", "currency", "currency"]
        # The observed returns are the Currency Excess Returns of the fitted rows, unchanged.
        @test rr.fx == fx.R[2:end, :]
        @test pr.f_pr.X[:, 2:3] == fx.R[2:end, :]
        @test cross_sectional_factor_returns(rr) == pr.f_pr.X
        # The regression ran on the local returns, so the observed factors did not enter it.
        @test size(rr.csr.f, 2) == 1
        @test cor(rr.csr.f[:, 1], fx.fl[2:end]) > 0.99
        # The combined model reproduces the base-currency returns exactly.
        X = fx.rd.X
        for t in 2:size(rr.Ms, 3)
            @test X[t + 1, :] ≈ rr.Ms[:, :, t - 1] * pr.f_pr.X[t, :] + rr.csr.eps[t, :]
        end
        @test pr.o_X == X[2:end, :]
        # The axis a caller declares before the fit is the axis of the block.
        @test cross_sectional_factor_axis(obs_prior(), fx.rd).nf == rr.nf
        us = cross_sectional_factor_sets(obs_prior(), fx.rd)
        @test us.dict["currency"] == ["currency=EUR", "currency=USD"]
    end

    @testset "The moments are the factor model the block states" begin
        pr = prior(obs_prior(), obs_fixture().rd)
        rr = pr.rr
        @test pr.mu ≈ rr.M * pr.f_pr.mu + rr.b
        @test pr.sigma ≈ rr.M * pr.f_pr.sigma * transpose(rr.M) + Diagonal(rr.esigma)
        # The shrinkage reaches the estimated factor alone.
        p0 = prior(obs_prior(; lambda = 0.0), obs_fixture().rd)
        @test p0.mu ≈ rr.M[:, 2:3] * pr.f_pr.mu[2:3]
    end

    @testset "A constrained family keeps its zero-sum condition, and the basis passes the currencies through" begin
        rng = StableRNG(3)
        T, N = 100, 12
        ind = [mod(i, 2) + 1 for i in 1:N]
        I1 = repeat(transpose(Float64.(ind .== 1)), T)
        I2 = repeat(transpose(Float64.(ind .== 2)), T)
        mcap = repeat(transpose([ind[i] == 1 ? 2.0 : 1.0 for i in 1:N]), T)
        fi = 0.006 .* randn(rng, T, 2)
        loc = 0.01 .* randn(rng, T) .+ I1 .* fi[:, 1] .+ I2 .* fi[:, 2] .+
              0.001 .* randn(rng, T, N)
        R = hcat(0.003 .* randn(rng, T), 0.002 .* randn(rng, T))
        code = [mod(i - 1, 2) + 1 for i in 1:N]
        X = loc .+ R[:, code]
        pnl = asset_panel([NumericPanelInput(; name = "ind_1", vals = I1),
                           NumericPanelInput(; name = "ind_2", vals = I2),
                           NumericPanelInput(; name = "market_cap", vals = mcap),
                           CategoricalPanelInput(; name = "currency",
                                                 vals = repeat(permutedims(["EUR", "USD"][code]),
                                                               T))]; amsk = trues(T, N),
                          emsk = trues(T, N))
        rd = ReturnsResult(; nx = ["a$i" for i in 1:N], X = X, ne = ["EUR", "USD"], E = R,
                           pnl = pnl)
        pe = CrossSectionalFactorPrior(; lambda = 1,
                                       factors = ["market" => ConstantExposure(),
                                                  "ind_1" => obs_pass("ind_1", "industry"),
                                                  "ind_2" => obs_pass("ind_2", "industry"),
                                                  "currency" => CurrencyExposure()],
                                       families = ["industry" => nothing], min_assets = 4,
                                       bp = 1, wa = MarketCapWeights(; p = 1))
        pr = prior(pe, rd)
        rr = pr.rr
        @test rr.nf == ["market", "ind_1", "ind_2", "currency=EUR", "currency=USD"]
        @test rr.fcb.K == length(rr.nf)
        @test PO.reduce_factor_names(rr.fcb, rr.nf) ==
              ["market", "ind_1", "currency=EUR", "currency=USD"] ||
              PO.reduce_factor_names(rr.fcb, rr.nf) ==
              ["market", "ind_2", "currency=EUR", "currency=USD"]
        @test pr.f_pr.X[:, 4:5] ≈ R[2:end, :]
        # The benchmark weights hold 2/3 of the weight in industry 1, so its return and the
        # return of industry 2 sum to zero under 2/3 and 1/3.
        @test pr.f_pr.X[:, 2:3] * [2 / 3, 1 / 3] ≈ zeros(T - 1) atol = 1e-12
        @test pr.sigma ≈
              getfield(rr, :L) *
              PO.reduce_factor_covariance(rr.fcb, pr.f_pr.sigma) *
              transpose(getfield(rr, :L)) + Diagonal(rr.esigma) rtol = 1e-10
    end

    @testset "The regression diagnostics and the attribution know the observed factors" begin
        fx = obs_fixture()
        pr = prior(obs_prior(), fx.rd)
        @test PO.cross_sectional_diagnostic_factor_names(pr.rr) == ["beta"]
        @test size(cross_sectional_regression_t_stats(pr.rr).X, 2) == 1
        @test all(isfinite, cross_sectional_regression_r2(pr.rr))
        w = fill(1 / 12, 12)
        # A standard error reads the idiosyncratic variance of every pair of the regression, so
        # the attribution fits a variance estimate with no warm-up (#1388).
        pa = prior(obs_prior(;
                             ve = RegimeAdjustedExpWeightedVariance(;
                                                                    centring = PreCentred(),
                                                                    min_obs = 1)), fx.rd)
        fa = factor_attribution(w, pa, fx.rd.X; se = true)
        @test isnan(fa.fbd.mu_se[2]) && isnan(fa.fbd.mu_se[3])
        @test isfinite(fa.fbd.mu_se[1])
    end

    @testset "The currency exposures are NaN on an inactive asset" begin
        amsk = trues(80, 12)
        amsk[1:10, 1] .= false
        fx = obs_fixture(; amsk = amsk)
        rr = prior(obs_prior(), fx.rd).rr
        @test all(isnan, rr.Ms[1, 2:3, 1:9])
        @test all(isfinite, rr.Ms[1, 2:3, 10:end])
        @test all(isfinite, rr.Ms[2:end, 2:3, :])
    end

    @testset "A gap in the rows the warm-up and the lag consume is accepted" begin
        for warm in (0, 5)
            clean = obs_fixture(; warm = warm)
            Eg = copy(clean.R)
            Eg[1:(warm + 1), :] .= NaN
            gap = obs_fixture(; warm = warm, Eo = Eg)
            pc = prior(obs_prior(), clean.rd)
            pg = prior(obs_prior(), gap.rd)
            @test pg.rr.fx == clean.R[(warm + 2):end, :]
            @test pg.mu ≈ pc.mu
            @test pg.sigma ≈ pc.sigma
        end
    end

    @testset "A late observed series is a gap, and the factor prior states its moments (#1530)" begin
        fx = obs_fixture()
        Eg = copy(fx.R)
        # EUR starts at observation 11, nine fitted observations after the lag.
        Eg[1:10, 1] .= NaN
        gap = obs_fixture(; Eo = Eg)
        eur = findall(==(1), fx.code)
        usd = findall(==(2), fx.code)
        for pe in (obs_prior(), obs_prior(; pe = EmpiricalPrior()))
            pr = prior(pe, gap.rd)
            # The net returns of the EUR holders are NaN on the gap, so the regression
            # drops them there and keeps every asset after it.
            @test all(==(length(usd)), pr.rr.csr.n[1:9])
            @test all(==(length(fx.code)), pr.rr.csr.n[10:end])
            # The factor prior states the factor moments from the factor returns as the
            # fit stores them, the gap of EUR among them.
            F = hcat(pr.rr.csr.f, pr.rr.fx)
            @test count(isnan, F) == 9
            q = prior(pe.pe, F)
            @test isequal(pr.f_pr.mu, q.mu)
            @test isequal(pr.f_pr.sigma, q.sigma)
        end
        # The default factor prior is mask-aware, so it estimates EUR from the observations
        # the series has, and every asset is investable.
        pd = prior(obs_prior(), gap.rd)
        @test all(isfinite, pd.mu) && all(isfinite, pd.sigma)
        # A plain factor prior leaves EUR out of its Coverage Universe, so only the EUR
        # holders leave the Investable Mask.
        pp = prior(obs_prior(; pe = EmpiricalPrior()), gap.rd)
        @test isnan(pp.f_pr.mu[2]) && isfinite(pp.f_pr.mu[1]) && isfinite(pp.f_pr.mu[3])
        @test PO.investable_mask(pp) == [i in usd for i in eachindex(fx.code)]
        # The carry fold equals the batch fit, with a first step inside the gap.
        for pe in (obs_prior(), obs_prior(; pe = EmpiricalPrior())),
            edges in ((0, 40, 60, 80), (0, 5, 40, 80))

            p = pe
            for k in 1:(length(edges) - 1)
                p = partial_fit!(p,
                                 PO.port_opt_view(gap.rd, (edges[k] + 1):edges[k + 1], :))
            end
            @test isa(p.cache, PO.CrossSectionalCarryState)
            a = prior(p)
            b = prior(pe, gap.rd)
            for (x, y) in ((a.mu, b.mu), (a.sigma, b.sigma))
                @test isequal(isfinite.(x), isfinite.(y))
                @test filter(isfinite, x) ≈ filter(isfinite, y)
            end
        end
        # A late series that every asset holds leaves no asset on the gap, and the refusal
        # names the series, on the batch fit and on the carry fold.
        m = 0.004 .* randn(StableRNG(7), 80)
        mg = copy(m)
        mg[1:10] .= NaN
        rd = ReturnsResult(; nx = fx.rd.nx, X = fx.rd.X .+ m, ne = ["EUR", "USD", "SPX"],
                           E = hcat(fx.R, mg), pnl = fx.rd.pnl)
        pm = obs_prior(;
                       factors = ["beta" => obs_pass("beta", "style"),
                                  "currency" => CurrencyExposure(),
                                  "mkt" => ObservedExposure(; xe = ConstantExposure(),
                                                            series = "SPX")])
        for f in
            (() -> prior(pm, rd), () -> partial_fit!(pm, PO.port_opt_view(rd, 1:40, :)))
            err = try
                f()
                nothing
            catch e
                e
            end
            @test err isa ArgumentError
            @test occursin("observed factors [\"mkt\"] have no return", err.msg)
        end
    end

    @testset "The refusals" begin
        fx = obs_fixture()
        rd0 = ReturnsResult(; nx = fx.rd.nx, X = fx.rd.X, pnl = fx.rd.pnl)
        @test_throws PO.IsNothingError prior(obs_prior(), rd0)
        rd1 = ReturnsResult(; nx = fx.rd.nx, X = fx.rd.X, ne = ["EUR"], E = fx.R[:, 1:1],
                            pnl = fx.rd.pnl)
        @test_throws ArgumentError prior(obs_prior(), rd1)
        # A column no currency names is ignored.
        rd2 = ReturnsResult(; nx = fx.rd.nx, X = fx.rd.X, ne = ["JPY", "USD", "EUR"],
                            E = hcat(fx.R[:, 2], fx.R[:, 2], fx.R[:, 1]), pnl = fx.rd.pnl)
        @test prior(obs_prior(), rd2).rr.fx == fx.R[2:end, :]
        # An infinite return on a fitted row names the series and the observation. A NaN
        # marks a gap, which the testset of the late series states (#1530).
        for v in (Inf, -Inf)
            Eb = copy(fx.R)
            Eb[6, 1] = v
            err = try
                prior(obs_prior(), obs_fixture(; Eo = Eb).rd)
                nothing
            catch e
                e
            end
            @test err isa PO.IsNonFiniteError
            @test occursin("[\"EUR\"]", err.msg) && occursin("observation 6", err.msg)
        end
        # Issue #2135: an observed member whose Descriptor warms up over the whole history is
        # named by its name, after the names of the estimated factors. The window lies wholly
        # inside the warm-up, so the prior gives the `NaN` estimate and the warning names the
        # member (#2602). A direct call of the warm-up kernel keeps the named refusal.
        rdm = ReturnsResult(; nx = fx.rd.nx, X = fx.rd.X, ne = ["EUR", "USD", "SPX"],
                            E = hcat(fx.R, 0.004 .* randn(StableRNG(7), 80)),
                            pnl = fx.rd.pnl)
        mom = CompositeExposure(; descriptors = [RollingLogReturn(; window = 100)],
                                family = "momentum")
        pm = obs_prior(;
                       factors = ["beta" => obs_pass("beta", "style"),
                                  "currency" => CurrencyExposure(),
                                  "mom" => ObservedExposure(; xe = mom, series = "SPX")])
        prm = @test_logs((:warn, r"factor\(s\) \"mom\" have no finite"), match_mode = :any,
                         prior(pm, rdm))
        @test PO.prices_no_asset(prm) && isequal(prm.X, rdm.X)
        stm = PO.cross_sectional_exposure_stage(pm, rdm.X, nothing, rdm.pnl; ne = rdm.ne,
                                                E = rdm.E)
        @test isempty(stm.rw)
        res = @test_throws ArgumentError PO.assert_cross_sectional_rows(stm, pm.lag)
        @test occursin("factor(s) \"mom\" have no finite", res.value.msg)
        # A family holds estimated factors or observed ones.
        @test_throws ArgumentError CrossSectionalFactorPrior(; lambda = 1,
                                                             factors = ["beta" =>
                                                                            obs_pass("beta",
                                                                                     "currency"),
                                                                        "currency" =>
                                                                            CurrencyExposure()])
        @test_throws ArgumentError CrossSectionalFactorPrior(; lambda = 1,
                                                             factors = ["beta" =>
                                                                            obs_pass("beta",
                                                                                     "market"),
                                                                        "currency" =>
                                                                            CurrencyExposure()],
                                                             families = ["currency" =>
                                                                             nothing])
        # A label no estimated member claims is free, "currency" included.
        @test CrossSectionalFactorPrior(; lambda = 1,
                                        factors = ["beta" => obs_pass("beta", "currency")]) isa
              CrossSectionalFactorPrior
        @test_throws ArgumentError CrossSectionalFactorPrior(; lambda = 1,
                                                             factors = ["beta" =>
                                                                            obs_pass("beta",
                                                                                     "market")],
                                                             lx = "local")
        @test_throws ArgumentError ObservedExposure(; xe = CurrencyExposure(), series = "x")
        # The regression needs an estimated member, so observed members alone are refused at
        # construction, under every Spanned Shrinkage.
        for lambda in (1, PrecisionBlend())
            err = try
                CrossSectionalFactorPrior(; lambda = lambda,
                                          factors = ["ccy" => CurrencyExposure()])
            catch e
                e
            end
            @test err isa ArgumentError && occursin("observed members alone", err.msg)
        end
        # An empty name is refused with a message about the Exogenous Series (#1365).
        err = try
            ObservedExposure(; xe = ConstantExposure(), series = "")
        catch e
            e
        end
        @test err isa PO.IsEmptyError
        @test occursin("Exogenous Series", err.msg)
        @test_throws ArgumentError ObservedExposure(;
                                                    xe = DerivedExposure(; source = "beta",
                                                                         f = abs,
                                                                         family = "x"),
                                                    series = "x")
        # An observed member that wraps a member of many factors is refused at the fit.
        pe = CrossSectionalFactorPrior(; lambda = 1,
                                       factors = ["beta" => obs_pass("beta", "market"),
                                                  "ccy" => ObservedExposure(;
                                                                            xe = OneHotExposure(;
                                                                                                field = "currency",
                                                                                                family = "c"),
                                                                            series = "EUR")],
                                       min_assets = 3)
        @test_throws DimensionMismatch prior(pe, fx.rd)
    end

    @testset "The base currency takes no factor" begin
        # The base currency earns no Currency Excess Return, so its return is zero.
        fz = obs_fixture(; R = hcat(0.003 .* randn(StableRNG(11), 80), zeros(80)))
        rd = ReturnsResult(; nx = fz.rd.nx, X = fz.rd.X, ne = ["EUR"], E = fz.R[:, 1:1],
                           pnl = fz.rd.pnl)
        fb = ["beta" => obs_pass("beta", "market"),
              "currency" => CurrencyExposure(; base = "USD")]
        pr = prior(obs_prior(; factors = fb), rd)
        @test pr.rr.nf == ["beta", "currency=EUR"]
        usd = findall(==(2), fz.code)
        @test all(iszero, pr.rr.Ms[usd, 2, :])
        @test all(isfinite, pr.sigma)
        @test cross_sectional_factor_axis(obs_prior(; factors = fb), rd).nf == pr.rr.nf
        # A factor of the base currency has no variance. The factor covariance keeps its zero
        # row and column (#1429), so the factor adds no risk, and the asset covariance is the
        # one of the fit that `base` drops the factor from.
        rdz = ReturnsResult(; nx = fz.rd.nx, X = fz.rd.X, ne = ["EUR", "USD"], E = fz.R,
                            pnl = fz.rd.pnl)
        prz = prior(obs_prior(), rdz)
        @test prz.rr.nf == ["beta", "currency=EUR", "currency=USD"]
        @test all(iszero, prz.f_pr.sigma[3, :])
        @test all(iszero, prz.f_pr.sigma[:, 3])
        @test all(isfinite, prz.sigma)
        @test isapprox(prz.sigma, pr.sigma; rtol = 1e-12)
        @test_throws ArgumentError prior(obs_prior(;
                                                   factors = ["beta" => obs_pass("beta",
                                                                                 "market"),
                                                              "currency" =>
                                                                  CurrencyExposure(;
                                                                                   base = "GBP")]),
                                         rd)
    end

    @testset "A universe of the base currency alone gives no Currency Factor and reads no series (#1969)" begin
        fx = obs_fixture()
        T, N = size(fx.loc)
        m = 0.004 .* randn(StableRNG(7), T)
        pnl = asset_panel([NumericPanelInput(; name = "beta",
                                             vals = repeat(transpose(fx.beta), T)),
                           NumericPanelInput(; name = "market_cap", vals = ones(T, N)),
                           NumericPanelInput(; name = "local", vals = fx.loc),
                           CategoricalPanelInput(; name = "currency",
                                                 vals = fill("USD", T, N))];
                          amsk = trues(T, N), emsk = trues(T, N))
        ccy = "currency" => CurrencyExposure(; base = "USD")
        mkt = "mkt" => ObservedExposure(; xe = ConstantExposure(), series = "SPX")
        f0 = ["beta" => obs_pass("beta", "style")]
        # The member gives no factor, so the prior with it is the prior without it: with no
        # Exogenous Series, with one that holds no column the member could read, and with a
        # Panel Field of net returns that the fit no longer reads.
        rds = (ReturnsResult(; nx = fx.rd.nx, X = fx.loc, pnl = pnl),
               ReturnsResult(; nx = fx.rd.nx, X = fx.loc, ne = ["junk"], E = zeros(T, 1),
                             pnl = pnl))
        for rd in rds, kw in ((;), (; lx = "local"))
            pr = prior(obs_prior(; factors = vcat(f0, ccy), kw...), rd)
            p0 = prior(obs_prior(; factors = f0), rd)
            @test pr.rr.nf == p0.rr.nf == ["beta"]
            @test isnothing(pr.rr.fx)
            @test pr.mu == p0.mu
            @test pr.sigma == p0.sigma
            @test cross_sectional_factor_axis(obs_prior(; factors = vcat(f0, ccy)), rd).nf ==
                  pr.rr.nf
        end
        # Beside an observed member that reads returns, the member drops out of both stages,
        # and the other member reads its own series alone.
        rdm = ReturnsResult(; nx = fx.rd.nx, X = fx.loc .+ m, ne = ["SPX"],
                            E = reshape(m, :, 1), pnl = pnl)
        fm = vcat(f0, ccy, mkt)
        pm = prior(obs_prior(; factors = fm), rdm)
        pm0 = prior(obs_prior(; factors = vcat(f0, mkt)), rdm)
        @test pm.rr.nf == pm0.rr.nf == ["beta", "mkt"]
        @test pm.rr.fx == pm0.rr.fx == m[2:end, :]
        @test pm.mu == pm0.mu
        @test pm.sigma == pm0.sigma
        # The configuration alone cannot tell, and the data of a step can.
        @test PO.reads_exogenous_series(last(ccy))
        @test !PO.reads_exogenous_series(last(ccy), rds[1])
        @test !PO.reads_exogenous_series(obs_prior(; factors = vcat(f0, ccy)), rds[1])
        # The carry fold and the refit under `Online` take steps with no Exogenous Series, the
        # carry keeps the member in its folded list, and both equal the batch fit.
        for (fl, rd, b) in
            ((vcat(f0, ccy), rds[1], prior(obs_prior(; factors = f0), rds[1])),
             (fm, rdm, pm0))
            p = obs_prior(; factors = fl)
            o = PO.update_online_estimator(Online(p))
            for (a, z) in ((0, 40), (40, 60), (60, T))
                p = partial_fit!(p, PO.port_opt_view(rd, (a + 1):z, :))
                o = partial_fit!(o, PO.port_opt_view(rd, (a + 1):z, :))
            end
            @test isa(p.cache, PO.CrossSectionalCarryState)
            @test any(x -> x isa CurrencyExposure, last.(p.cache.xf))
            for q in (prior(p), prior(o))
                @test q.mu ≈ b.mu
                @test q.sigma ≈ b.sigma
            end
        end
    end

    @testset "A named Panel Field of local returns replaces the derived ones" begin
        fx = obs_fixture()
        pf = Any[f for f in fx.rd.pnl.pf]
        push!(pf, NumericPanelField(; name = "local", vals = fx.loc))
        pnl = AssetPanel(; pf = identity.(pf), amsk = fx.rd.pnl.amsk, emsk = fx.rd.pnl.emsk)
        rd = ReturnsResult(; nx = fx.rd.nx, X = fx.rd.X, ne = fx.rd.ne, E = fx.R, pnl = pnl)
        pn = prior(obs_prior(; lx = "local"), rd)
        pd = prior(obs_prior(), rd)
        @test pn.rr.csr.f ≈ pd.rr.csr.f
        @test pn.mu ≈ pd.mu
        @test pn.sigma ≈ pd.sigma
    end

    @testset "An observed market factor reads its return from E" begin
        fx = obs_fixture()
        m = 0.004 .* randn(StableRNG(7), 80)
        X = fx.rd.X .+ m
        rd = ReturnsResult(; nx = fx.rd.nx, X = X, ne = ["EUR", "USD", "SPX"],
                           E = hcat(fx.R, m), pnl = fx.rd.pnl)
        pe = obs_prior(;
                       factors = ["beta" => obs_pass("beta", "style"),
                                  "currency" => CurrencyExposure(),
                                  "mkt" => ObservedExposure(; xe = ConstantExposure(),
                                                            series = "SPX")])
        pr = prior(pe, rd)
        @test pr.rr.nf == ["beta", "currency=EUR", "currency=USD", "mkt"]
        @test pr.rr.fam == ["style", "currency", "currency", "market"]
        @test pr.f_pr.X[:, 4] == m[2:end]
        @test cor(pr.rr.csr.f[:, 1], fx.fl[2:end]) > 0.99
    end

    @testset "A wrapping prior hands the Exogenous Series on" begin
        fx = obs_fixture()
        hp = prior(HighOrderPriorEstimator(; pe = obs_prior()), fx.rd)
        @test hp.rr.fx == fx.R[2:end, :]
        # A prior that reads no Exogenous Series ignores it.
        @test prior(EmpiricalPrior(), fx.rd).mu ≈ vec(mean(fx.rd.X; dims = 1))
    end
end
