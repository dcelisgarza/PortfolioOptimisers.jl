# A sample that is constant to round-off is constant for each reader that treats a constant as a
# case of its own (#3091). Each expected value is the one of the exactly constant sample, or of
# the sample without it.
using PortfolioOptimisers, StatsBase, Statistics, Test, StableRNGs, LinearAlgebra
# A rule of the user that calls every series constant, so an answer that stays finite did not
# receive the rule.
struct EveryReaderConstant <: PortfolioOptimisers.AbstractConstantSeriesRule end
function PortfolioOptimisers.round_off_bound(::EveryReaderConstant, a::Number, ::Number,
                                             ::Integer)
    return typemax(a)
end
# The returns of cash that come from its prices.
function price_cash(T, g, n)
    p = T.(97.31 .* (1 + big(g)) .^ (0:n))
    return p[2:end] ./ p[1:(end - 1)] .- 1
end
@testset "The readers of a sample that is constant to round-off" begin
    PO = PortfolioOptimisers
    every = EveryReaderConstant()
    @testset "The early exit gives the answer of the full test" begin
        rng = StableRNG(3091)
        function full(x, c, constant)
            lo, hi = extrema(x)
            m = clamp(mean(x), lo, hi)
            return PO.is_round_off_spread(constant, max(hi - m, m - lo),
                                          max(abs(lo), abs(hi)), c, length(x))
        end
        hits = 0
        for T in (Float16, Float32, Float64), n in (1, 2, 3, 10, 252, 5000),
            constant in (PriceRatioRoundOff(), EntryCountRoundOff()), c in (0, 1, 2),
            level in (0, 1e-4, 0.3, 1), k in (0, 1, 3, 30, 1000)

            u = eps(T) * max(T(level), T(c))
            x = T(level) .+ k .* u .* T.(rand(rng, n) .- 0.5)
            a = PO.constant_to_round_off(x, T(c); constant = constant)
            @test a == full(x, T(c), constant)
            hits += a
        end
        # Both answers occur.
        @test 100 < hits < 2000
        @test !PO.constant_to_round_off(Float64[], 1.0)
        @test !PO.constant_to_round_off([NaN, NaN], 1.0)
        @test !PO.constant_to_round_off([0.1, 0.1, NaN], 1.0)
        @test !PO.constant_to_round_off([Inf, Inf], 1.0)
        @test PO.constant_to_round_off([1 // 3, 1 // 3], 1)
        @test !PO.constant_to_round_off([1 // 3, 1 // 3 + 1 // 10^15], 1)
        x = collect(1.0:1e5)
        PO.constant_to_round_off(x, 1.0)
        @test @allocated(PO.constant_to_round_off(x, 1.0)) == 0
    end
    @testset "A forecast that is flat to round-off has no book" begin
        row = repeat([0.3 / 1000 (0.1 + 0.2) / 1000], 1, 3)
        for s in (1, 1e-12, 1e3, -1), kind in (:rank, :zscore), tr in (:average, :ordinal)
            @test !allequal(s .* row)
            @test all(iszero, PO.forecast_portfolio_weights(s .* row, [1], kind, tr))
            # The unit of a forecast is free, so a small one keeps its order.
            w = PO.forecast_portfolio_weights(s * 1e-12 .* [1.0 2 3 4 5 6], [1], kind, tr)
            @test w ≈ sign(s) .* [-5 -3 -1 1 3 5] ./ 9
        end
        # A date with a flat forecast is a rebalance to no book, and an empty one carries.
        a = [1.0 2 3 NaN; 0.3 (0.1 + 0.2) 0.3 0.3; NaN NaN NaN NaN; 3 1 2 4;
             NaN NaN NaN NaN]
        w = PO.forecast_portfolio_weights(a, 1:5, :rank, :average)
        @test w[1, :] == [-1, 0, 1, 0] && all(iszero, w[2:3, :])
        @test w[4, :] == [0.5, -1.5, -0.5, 1.5] / 2 && w[5, :] == w[4, :]
        # A forecast in a short type has the round-off of that type.
        f = repeat([0.3f0 nextfloat(0.3f0)], 1, 3)
        @test all(iszero, PO.forecast_portfolio_weights(f, [1], :rank, :average, Float64))
        @test sum(abs, PO.forecast_portfolio_weights(Float64.(f), [1], :rank, :average)) ≈ 2
    end
    @testset "A cross-section that is equal to round-off has no shape" begin
        z = [1.5 nextfloat(1.5) 1.5 1.5 NaN; 1 2 3 5 NaN]
        m = PO.idio_row_moments(z, 1)
        @test m.n == 4 && iszero(m.m2) && iszero(m.m3) && iszero(m.m4)
        @test isequal(idio_calibration(z), [0.0, std([1, 2, 3, 5]; corrected = false)]) ||
              iszero(idio_calibration(z)[1])
        @test isnan(idio_kurtosis(z)[1]) && isfinite(idio_kurtosis(z)[2])
        @test isnan(idio_skewness(z)[1]) && isfinite(idio_skewness(z)[2])
    end
    @testset "Equal returns have no coefficient of determination" begin
        rng = StableRNG(2)
        N, K = 6, 3
        B = randn(rng, N, K, 2)
        f = 1e-2 .* randn(rng, 2, K)
        sys = [dot(B[i, :, t], f[t, :]) for t in 1:2, i in 1:N]
        # The sum of the systematic part and the residual is one return for each asset.
        eps = [0.01; 0.01] .- sys
        @test !allequal([dot(B[i, :, 1], f[1, :]) + eps[1, i] for i in 1:N])
        eps[2, :] .+= 1e-3 .* randn(rng, N)
        w = rand(rng, 2, N)
        for u in (nothing, w)
            r2 = cross_sectional_regression_r2(B, f, eps, u)
            @test isnan(r2[1]) && isfinite(r2[2])
            adj = cross_sectional_regression_adjusted_r2(B, f, eps, u; k = 2)
            @test isnan(adj[1]) && isfinite(adj[2])
            @test all(isnan, cross_sectional_regression_r2(B, f, eps, u; constant = every))
            @test all(isnan,
                      cross_sectional_regression_adjusted_r2(B, f, eps, u; k = 2,
                                                             constant = every))
            # A score with no total sum of squares does not read the rule.
            @test all(isfinite, cross_sectional_regression_aic(B, f, eps, u))
        end
        # The method on the returns of the fit.
        X = [price_cash(Float64, 4e-4, N)'; 1e-2 .* randn(rng, 1, N)]
        @test !allequal(X[1, :])
        csr = cross_sectional_regression(CrossSectionalLinearRegression(), B, X, w)
        r2 = cross_sectional_regression_r2(csr, B, X, w)
        @test isnan(r2[1]) && isfinite(r2[2])
        @test mean_cross_sectional_regression_r2(csr, B, X, w) == r2[2]
        @test all(isnan, cross_sectional_regression_r2(csr, B, X, w; constant = every))
        @test isnan(mean_cross_sectional_regression_r2(csr, B, X, w; constant = every))
        # Observations with no eligible asset.
        @test all(isnan, cross_sectional_regression_r2(B, f, fill(NaN, 2, N)))
    end
    @testset "A coefficient has the round-off of a quotient of size one" begin
        # Each entry is a small coefficient with the round-off of sums of size one.
        ic = [1e-3 + k * eps() for k in repeat([0, 1, 3, -2], 10)]
        moving = 1e-3 .+ 1e-2 .* randn(StableRNG(5), 40)
        X = [ic moving]
        X[7, :] .= NaN
        for mt in (OverlapMeanTest(), WildBootstrapMeanTest(; rng = StableRNG(1)))
            s = exposure_ic_summary(X; mt = mt, assets = 50)
            @test iszero(s.std_ic[1]) && isnan(s.ic_ir[1]) && isnan(s.t_stat[1])
            @test s.mean_ic[1] ≈ 1e-3 && isone(s.hit_rate[1])
            @test isfinite(s.ic_ir[2]) && isfinite(s.t_stat[2])
            p = forecast_ic_summary(X; mt = mt, assets = 50)
            @test isnan(p.spearman.ic_ir) && isnan(p.spearman.t_stat)
            @test isfinite(p.pearson.ic_ir)
        end
        # The number of assets raises the bound.
        y = reshape(0.5 .+ 100 * eps() .* repeat([-1, 1], 5), :, 1)
        @test isfinite(exposure_ic_summary(y; mt = OverlapMeanTest()).ic_ir[1])
        @test isnan(exposure_ic_summary(y; mt = OverlapMeanTest(), assets = 500).ic_ir[1])
    end
    @testset "Cash takes no part in an online rule" begin
        rng = StableRNG(7)
        W = 5
        L = log1p.(1e-2 .* randn(rng, 2W, 4))
        flat = copy(L)
        flat[:, 2] .= log1p(1e-4)
        cash = copy(L)
        cash[1:W, 2] = log1p.(price_cash(Float64, 4e-4, W))
        cash[(W + 1):end, 2] = log1p.(price_cash(Float64, 3e-4, W))
        corr(L; kw...) = first(PO.lagged_window_correlation(L[1:W, :], L[(W + 1):end, :];
                                                            kw...))
        @test !allequal(cash[1:W, 2])
        C = corr(cash)
        @test iszero(C[2, :]) && iszero(C[:, 2])
        keep = [1, 3, 4]
        @test C[keep, keep] == corr(flat)[keep, keep]
        @test all(iszero, corr(L; constant = every))
        # The rule reaches the kernel from the field.
        simplex = PO.resolve_allocation_set(BoundedAllocationSet(), 4, false, Float64)
        step(alg) = last(PO.online_update!(alg, PO.rule_state_seed(alg, fill(0.25, 4)),
                                           fill(0.25, 4), exp.(L[end, :]),
                                           ReturnsResult(; nx = string.(1:4),
                                                         X = expm1.(L)), simplex))
        w = step(AntiCorrelation(; window = W))
        held = exp.(L[end, :]) ./ sum(exp.(L[end, :]))
        @test !isapprox(w, held; rtol = 1e-6)
        @test step(AntiCorrelation(; window = W, constant = every)) ≈ held
        # A window of cash matches at no positive threshold.
        ramp = collect(1.0:5.0)
        x = 1 .+ price_cash(Float64, 4e-4, 5)
        @test !allequal(x)
        y = 1 .+ price_cash(Float64, 3e-4, 5)
        sel = CorrelationMatch(; window = 5, rho = 1e-9)
        rows(sel, c, l) = PO.matched_rows(sel, zeros(0, 0), c, l)
        @test rows(sel, [x, y, -x, -y, ramp, -ramp], ramp) == [5]
        for l in (x, -x, y)
            @test isempty(rows(sel, [x, y, -x, -y, ramp, -ramp], l))
        end
        @test rows(CorrelationMatch(; window = 5, rho = 0), [x, ramp], x) == [1, 2]
        @test isempty(rows(CorrelationMatch(; window = 5, rho = 0.1, constant = every),
                           [ramp], ramp))
    end
    @testset "Cash from prices has no tail and is no dimension of a ball" begin
        rng = StableRNG(11)
        T, N = 400, 6
        X = 4e-4 .+
            1e-2 .* (randn(rng, T, N) ./
                     sqrt.(sum(abs2, randn(rng, T, N, 5); dims = 3)[:, :, 1] ./ 5))
        pk = prior(EmpiricalPrior(), X)
        ctx(s) = CalibrationContext(; alpha = 0.1, series = s)
        run(rule, pr, s, key = :kappa) = rule(key, pr, nothing, nothing, ctx(s))
        series = (ReturnsSeries(), AbsoluteDrawdownSeries(), RelativeDrawdownSeries())
        for g in (1e-4, -1e-4)
            c = price_cash(Float64, g, T)
            @test !allequal(c)
            pr = prior(EmpiricalPrior(), [X[:, 1:3] c X[:, 4:end]])
            @test pr.sigma[4, 4] > 0
            for s in series
                @test PO.hill_tail_pool(s, pr.X, -1) == PO.hill_tail_pool(s, X, -1)
                for rule in (HillTailDecay(; min_k = 5), RadialTailDecay(; min_k = 5))
                    @test run(rule, pr, s) ≈ run(rule, pk, s) rtol = 1e-12
                end
                for rule in
                    (ConcentrationRadius(), DimensionalRateRadius(), DualNormRadius())
                    @test run(rule, pr, s, :r) ≈ run(rule, pk, s, :r) rtol = 1e-12
                end
            end
        end
        # Cash to which a shrunk covariance gives a variance is no dimension either.
        v = [pk.sigma zeros(N); zeros(1, N) 1e-5]
        ps = LowOrderPrior(; X = [X fill(1e-4, T)], mu = [pk.mu; 1e-4], sigma = v)
        @test run(ConcentrationRadius(), ps, ReturnsSeries(), :r) ≈
              run(ConcentrationRadius(), pk, ReturnsSeries(), :r)
        @test size(PO.radial_series_inputs(ReturnsSeries(), ps)[1]) == (T, N)
        # Each rule takes the field. With every asset constant there is no tail and no ball.
        for s in series
            for rule in (HillTailDecay, RadialTailDecay)
                @test_throws PO.SingularFitError run(rule(; min_k = 5, constant = every),
                                                     pk, s)
            end
            for rule in (ConcentrationRadius, DimensionalRateRadius, DualNormRadius)
                @test iszero(run(rule(; constant = every), pk, s, :r))
            end
        end
    end
end
