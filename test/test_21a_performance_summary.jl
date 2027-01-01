#=
`performance_summary` had no behavioural test -- only the plotting smoke tests in
`test_25_plotting.jl`, which assert that a figure comes back. Its standard error of the
Sharpe ratio was wrong because of that.

The source states the variance of the estimator as

    (1 - gamma_1 * SR + (gamma_2 - 1) / 4 * SR ^ 2) / (T - 1),

where `gamma_2` is the RAW fourth standardised moment. `StatsBase.kurtosis` returns the
EXCESS moment `g_2 = gamma_2 - 3`, so the coefficient is `(g_2 + 2) / 4`. The code wrote
`g_2 / 4`, which drops the whole `SR ^ 2 / 2` term the naive expression carries, so a normal
series was reported as more precise than it is.

The other statistics are pinned here too, because nothing else pins them.
=#

@testset "performance_summary: the statistics" begin
    ret = [0.01, -0.02, 0.03, 0.005, -0.01, 0.02, -0.005, 0.015]
    ps = performance_summary(ret; ppy = 4, alpha = 0.25)
    T = length(ret)
    m = mean(ret)
    s = std(ret)
    @test ps.n_periods == T
    @test ps.ppy == 4
    @test ps.alpha == 0.25
    @test !ps.compound
    @test isapprox(ps.ann_return, m * 4)
    @test isapprox(ps.ann_volatility, s * sqrt(4))
    @test isapprox(ps.sharpe, (m * 4) / (s * sqrt(4)))
    # The downside deviation divides by `T`, not by the count of losing periods.
    ddev = sqrt(mean(min.(ret, 0) .^ 2) * 4)
    @test isapprox(ps.sortino, (m * 4) / ddev)
    dd = PortfolioOptimisers.drawdowns(PortfolioOptimisers.cumulative_returns(ret, false),
                                       false; cumulative = true)
    @test isapprox(ps.max_drawdown, minimum(dd))
    @test isapprox(ps.calmar, (m * 4) / abs(minimum(dd)))
    # `cvar` is reported in return space, the opposite sign to the risk measure.
    @test isapprox(ps.cvar, -ConditionalValueatRisk(; alpha = 0.25)(ret))
    @test ps.cvar <= 0
end

@testset "performance_summary: the default ppy states each figure per period" begin
    # `ppy = 1` is the identity of the annualisation, so it is right at any data frequency.
    # A default of 252 assumed daily data and scaled a monthly mean 21 times too much (#1517).
    ret = [0.01, -0.02, 0.03, 0.005, -0.01, 0.02, -0.005, 0.015]
    ps = performance_summary(ret)
    @test ps.ppy == 1
    for f in fieldnames(PerformanceSummaryResult)
        @test isequal(getproperty(ps, f), getproperty(performance_summary(ret; ppy = 1), f))
    end
    @test isapprox(ps.ann_return, mean(ret))
    @test isapprox(ps.ann_volatility, std(ret))
    # The old default is one keyword away.
    ps252 = performance_summary(ret; ppy = 252)
    @test ps252.ppy == 252
    @test isapprox(ps252.ann_return, 252 * mean(ret))
    @test isapprox(ps252.ann_volatility, sqrt(252) * std(ret))
    @test isapprox(ps252.sharpe, sqrt(252) * ps.sharpe)
    @test isapprox(ps252.calmar, 252 * ps.calmar)
end

@testset "performance_summary: the Sharpe ratio standard error" begin
    ret = [0.01, -0.02, 0.03, 0.005, -0.01, 0.02, -0.005, 0.015]
    ps = performance_summary(ret; ppy = 4)
    T = length(ret)
    sr_p = mean(ret) / std(ret)
    g1 = StatsBase.skewness(ret)
    g2 = StatsBase.kurtosis(ret)
    # The `+ 2` converts the excess fourth moment to the raw one the source states.
    want = sqrt((1 - g1 * sr_p + (g2 + 2) / 4 * sr_p^2) / (T - 1) * 4)
    @test isapprox(ps.sharpe_stderr, want)
    # The form the code used to carry is a different number, so this is not a tie.
    wrong = sqrt((1 - g1 * sr_p + g2 / 4 * sr_p^2) / (T - 1) * 4)
    @test !isapprox(ps.sharpe_stderr, wrong)

    # On a normal series the expression must reduce to the naive `sqrt((1 + SR^2 / 2) / T)`
    # of Lo (2002). Only the corrected coefficient does: a Gaussian sample has `g2 = 0`, and
    # `g2 / 4` then leaves `1` where `(g2 + 2) / 4` leaves `1 + SR^2 / 2`.
    rng = StableRNG(99887766)
    T2 = 250
    nsim = 20_000
    srs = Vector{Float64}(undef, nsim)
    for i in 1:nsim
        r = randn(rng, T2) .+ 0.5          # per-period Sharpe ratio of 0.5
        srs[i] = mean(r) / std(r)
    end
    empirical = std(srs)
    SR = 0.5
    corrected = sqrt((1 + (0 + 2) / 4 * SR^2) / (T2 - 1))
    dropped = sqrt((1 + 0 / 4 * SR^2) / (T2 - 1))
    @test isapprox(corrected, empirical; rtol = 5e-3)
    @test !isapprox(dropped, empirical; rtol = 5e-3)
    @test abs(corrected - empirical) < abs(dropped - empirical)
end

@testset "performance_summary: validation and the degenerate series" begin
    ret = [0.01, -0.02, 0.03, 0.005]
    # The level of the CVaR takes the range of the CVaR, `0 <= alpha <= 1` (#2880).
    @test_throws DomainError performance_summary(ret; alpha = -0.1)
    @test_throws DomainError performance_summary(ret; alpha = 1.1)
    @test performance_summary(ret; alpha = 1.0).cvar ≈ sum(ret) / length(ret)
    @test_throws DomainError performance_summary(ret; ppy = 0)
    # A constant series has no drawdown, no losing period and no volatility, so every ratio
    # that divides by one of them is `NaN`.
    flat = performance_summary(fill(0.01, 10))
    @test isnan(flat.sortino)
    @test isnan(flat.calmar)
    @test iszero(flat.max_drawdown)
    @test iszero(flat.ann_volatility)
    @test isnan(flat.sharpe)
    @test isnan(flat.sharpe_stderr)
end

@testset "#2852: a zero tail reports a positive zero cvar" begin
    # The worst return is zero, so the CVaR is a zero loss, `+0.0`. The summary states it in
    # return space, and a unary minus made it `-0.0`, which a table prints as `-0.00`.
    ps = performance_summary([0.0, 0.01, 0.02, 0.03]; ppy = 4, alpha = 0.05)
    @test iszero(ps.cvar) && !signbit(ps.cvar)
    @test iszero(ps.max_drawdown) && !signbit(ps.max_drawdown)
end

@testset "#3146: a series with a failed fold has no figure of its returns" begin
    # The tail figure and a drawdown measure were finite, and counted the absent rows.
    ret = [0.01, -0.02, 0.03, -0.01, 0.02, -0.03, 0.01, 0.02]
    ms = [:cvar90 => ConditionalValueatRisk(; alpha = 0.1), :mdd => MaximumDrawdown(),
          :mean => MeanReturn()]
    gapped = copy(ret)
    gapped[3:4] .= NaN
    s = performance_summary(gapped; measures = ms)
    for f in (:ann_return, :ann_volatility, :sharpe, :sharpe_stderr, :sortino, :calmar,
              :max_drawdown, :cvar)
        @test isnan(getproperty(s, f))
    end
    @test all(isnan, values(s.risk)) && s.n_periods == 8
    full = performance_summary(ret; measures = ms)
    @test full.cvar == -ConditionalValueatRisk()(ret)
    @test all(isfinite, values(full.risk))
    # Each entry of a call has its own answer.
    @test isnan.(performance_summary([ret, gapped]).cvar) == [false, true]
    # The level of the measure is a `Float64`, and the `NaN` of a gapped `Float32` series is a
    # `Float32`. The columns of the entries have one number type.
    ret32 = Float32.(ret)
    gapped32 = Float32.(gapped)
    s32 = performance_summary([ret32, gapped32]; measures = ms)
    @test eltype(s32.cvar) === Float64
    @test eltype(s32.risk.cvar90) === Float64
    @test all(v -> isconcretetype(eltype(v)), values(s32.risk))
    @test isnan.(s32.cvar) == [false, true]
    @test s32.cvar[1] == performance_summary(ret32; measures = ms).cvar
end
@testset "#1333: a constant series and a constant excess series give NaN ratios" begin
    # The mean of equal values can round off them: `mean(fill(0.1, 3))` is
    # `0.10000000000000002`. `std` about that mean was a tiny positive number, so the guards
    # did not fire and the Sharpe ratio read about `2e16`. The mean is now clamped to the least
    # and greatest entry, which makes it the common value. A length of 3 rounds; a length of
    # 2, 4 or 8 divides exactly and passes by luck.
    @test mean(fill(0.1, 3)) != 0.1
    ps = performance_summary(fill(0.1, 3); ppy = 12, benchmark = fill(0.05, 3))
    @test ps.ann_return == 0.1 * 12
    @test iszero(ps.ann_volatility)
    @test isnan(ps.sharpe)
    @test isnan(ps.sharpe_stderr)
    @test isapprox(ps.excess_return, 0.05 * 12)
    @test iszero(ps.tracking_error)
    @test isnan(ps.information_ratio)
    # Every constant series of the issue's sweep, of both signs, and a constant excess series
    # over a benchmark that is not constant.
    for T in 2:9, v in (0.1, 0.3, 0.7, 1 / 3, -0.2, 2.2, 0.123456789)
        c = performance_summary(fill(v, T))
        @test iszero(c.ann_volatility)
        @test isnan(c.sharpe) && isnan(c.sharpe_stderr)
        b = collect(range(0.0, 0.01; length = T))
        e = performance_summary(b .+ v; benchmark = b)
        @test iszero(e.tracking_error) || !allequal((b .+ v) .- b)
        @test isnan(e.information_ratio) || !allequal((b .+ v) .- b)
    end
end

@testset "#3071: a series that is constant to round-off has no volatility" begin
    x = [isodd(t) ? 0.3 / 1000 : (0.1 + 0.2) / 1000 for t in 1:250]
    ps = performance_summary(x; ppy = 252)
    @test ps.ann_return ≈ 252 * 3e-4
    @test iszero(ps.ann_volatility)
    @test isnan(ps.sharpe) && isnan(ps.sharpe_stderr)
    ps32 = performance_summary([isodd(t) ? 3.0f-4 : nextfloat(3.0f-4) for t in 1:250];
                               ppy = 252.0f0)
    @test iszero(ps32.ann_volatility) && isnan(ps32.sharpe) && ps32.sharpe isa Float32
    # Cash whose returns come from its prices. The round-off has the size of the price ratio.
    for (T, g) in ((Float64, 1e-4), (Float64, 1e-6), (Float32, 1.0f-4))
        p = T(100) .* T(1 + g) .^ (0:252)
        r = p[2:end] ./ p[1:(end - 1)] .- 1
        @test std(r) > length(r) * eps(T) * maximum(abs, r)
        pc = performance_summary(r; ppy = 252)
        @test iszero(pc.ann_volatility) && isnan(pc.sharpe)
        @test isnan(probabilistic_sharpe_ratio(r))
        # Its excess over a second cash account is constant too.
        q = T(50) .* T(1 + 2g) .^ (0:252)
        pq = performance_summary(r; benchmark = q[2:end] ./ q[1:(end - 1)] .- 1)
        @test iszero(pq.tracking_error) && isnan(pq.information_ratio)
    end
    # One observation still has no volatility at all.
    @test isnan(performance_summary([0.01]).ann_volatility)
    # A fund that beats its benchmark by a constant has no tracking error. The difference has
    # the round-off of the two returns, which is larger than that of the constant.
    b = [0.02, -0.03, 0.01, 0.05, -0.04]
    f = b .+ 1e-6
    e = f .- b
    @test maximum(abs, e .- mean(e)) > length(e) * eps() * maximum(abs, e)
    pe = performance_summary(f; ppy = 252, benchmark = b)
    @test pe.excess_return ≈ 252e-6
    @test iszero(pe.tracking_error)
    @test isnan(pe.information_ratio)
    # The difference of two series of different number types has the round-off of the shorter
    # type. The type of the figures is the wider one.
    cash(T, g) = (p = T.(100 .* (1 + big(g)) .^ (0:252)); p[2:end] ./ p[1:(end - 1)] .- 1)
    for (T, S) in ((Float32, Float64), (Float64, Float32)),
        r in (PriceRatioRoundOff(), EntryCountRoundOff())

        px = performance_summary(cash(T, 1e-4); benchmark = cash(S, 1e-4), constant = r)
        @test iszero(px.tracking_error) && isnan(px.information_ratio)
        @test px.tracking_error isa Float64
        py = performance_summary(cash(T, 1e-4); benchmark = S.(1e-2 .* sin.(1:252)),
                                 constant = r)
        @test py.tracking_error > 0 && isfinite(py.information_ratio)
    end
    # A small spread that the data hold keeps its number.
    q = 1e-4 .+ 1e-9 .* sin.(1:250)
    pq = performance_summary(q; benchmark = zeros(250))
    @test pq.sharpe ≈ mean(q) / std(q) rtol = 1e-12
    @test pq.information_ratio ≈ pq.sharpe
    @test isfinite(pq.sharpe_stderr)
end

@testset "#3071: the keyword `constant` names the rule of a constant series" begin
    count = EntryCountRoundOff()
    cash(T, g) = (p = T.(100 .* (1 + big(g)) .^ (0:252)); p[2:end] ./ p[1:(end - 1)] .- 1)
    for T in (Float64, Float32)
        # A book of 11 in one cash account and of -10 in another multiplies the round-off of
        # each, so its spread is above the bound of one price ratio.
        a, b = T(11) .* cash(T, 1e-4), T(10) .* cash(T, 2e-4)
        h = a .- b
        ps = performance_summary(h)
        @test ps.ann_volatility ≈ std(h) && isfinite(ps.sharpe)
        pc = performance_summary(h; constant = count)
        @test iszero(pc.ann_volatility) && isnan(pc.sharpe) && isnan(pc.sharpe_stderr)
        @test pc.ann_return ≈ ps.ann_return
        # The excess over a benchmark reads the rule too.
        @test isfinite(performance_summary(a; benchmark = b).information_ratio)
        pe = performance_summary(a; benchmark = b, constant = count)
        @test iszero(pe.tracking_error) && isnan(pe.information_ratio)
        # Every series of a vector of candidates reads the one rule of the call.
        pv = performance_summary([h, a .+ b]; constant = count)
        @test all(iszero, pv.ann_volatility)
        # The summary records the rule, for one entry and for many.
        @test ps.constant === PriceRatioRoundOff() && pc.constant === pv.constant === count
        @test all(>(0), performance_summary([h, a .+ b]).ann_volatility)
        # The weights route forms the same book.
        X = [cash(T, 1e-4) cash(T, 2e-4)]
        w = T[11, -10]
        @test performance_summary(w, X).ann_volatility > 0
        @test iszero(performance_summary(w, X; constant = count).ann_volatility)
    end
    @test_throws TypeError performance_summary([0.01, 0.02]; constant = nothing)
end

@testset "performance_summary: a guarded statistic keeps the number type of the series" begin
    # #1193. A guard's `NaN` must take the number type its finite branch lands in. A bare
    # `NaN` literal is `Float64`, so a `Float32` series came back with a `Float64` Sortino,
    # Calmar and standard error when their guards fired and a `Float32` one when they did
    # not; and the excess statistics wrote a `Float32` `NaN` where the finite tracking error
    # and information ratio are `Float64`, because `sqrt(252)` is. `0.25f0` is exact in
    # binary, so the standard deviation of the constant series is an exact zero and every
    # guard fires.
    flat = performance_summary(fill(0.25f0, 10))
    @test iszero(flat.ann_volatility)
    @test isnan(flat.sharpe) &&
          isnan(flat.sharpe_stderr) &&
          isnan(flat.sortino) &&
          isnan(flat.calmar)
    live = performance_summary(Float32[0.02, -0.01, 0.03, -0.02];
                               benchmark = Float32[0.01, 0, 0.01, 0])
    @test all(isfinite,
              (live.sharpe, live.sharpe_stderr, live.sortino, live.calmar,
               live.excess_return, live.tracking_error, live.information_ratio))
    @test live.sortino isa Float32
    for f in (:sharpe, :sharpe_stderr, :sortino, :calmar, :excess_return, :tracking_error,
              :information_ratio)
        @test typeof(getproperty(flat, f)) == typeof(getproperty(live, f))
    end
    # A zero tracking error is the guard of the information ratio.
    tied = performance_summary(Float32[0.02, -0.01, 0.03, -0.02];
                               benchmark = Float32[0.02, -0.01, 0.03, -0.02])
    @test isnan(tied.information_ratio)
    @test typeof(tied.information_ratio) == typeof(live.information_ratio)
end

#=
Issue #549, conditions 2 and 3. `src/18_ExpectedReturns.jl` held 49 of child map 8's 66
misses, and `brinson_attribution` had no test in the whole suite. Every check below was run
with real numbers in the REPL first, and each quoted number is the one the REPL returned.
=#

using Dates, Clarabel

const PO = PortfolioOptimisers

# One fixture for the whole of #549. The prior is empirical, so `pr.mu` is the column mean
# of `X` and `pr.X` is `X` itself.
const ER_RNG = StableRNG(987654321)
const ER_X = randn(ER_RNG, 60, 4) .* 0.02 .+ 0.001
const ER_PR = prior(EmpiricalPrior(), ER_X)
const ER_W = [0.4, 0.3, 0.2, 0.1]
const ER_MU = [0.01, 0.02, 0.03, 0.04]

@testset "#549: the three expected returns" begin
    @testset "`ArithmeticReturn` contracts the weights with `mu`" begin
        r = ArithmeticReturn(; mu = ER_MU)
        # `dot(w, mu)` by hand: 0.4*0.01 + 0.3*0.02 + 0.2*0.03 + 0.1*0.04 = 0.02.
        @test expected_return(r, ER_W, ER_PR) == 0.02
        @test expected_return(r, ER_W, ER_PR) == dot(ER_W, ER_MU)
        # The term's own `mu` wins over the prior's, and an unstated one falls back.
        @test expected_return(ArithmeticReturn(), ER_W, ER_PR) == dot(ER_W, ER_PR.mu)
        @test expected_return(ArithmeticReturn(), ER_W, ER_PR) != 0.02
    end

    @testset "the fee is subtracted exactly once" begin
        r = ArithmeticReturn(; mu = ER_MU)
        fees = Fees(; l = 0.01)
        # Issue #898: `calc_fees` returns the pair `(amortised, one_time)`. `l` is a rate
        # per period, so the whole charge is in the first half and the second is zero.
        f, f_one_off = calc_fees(ER_W, size(ER_X, 1), fees)
        # `calc_fees` is 0.01 on a long-only unit budget, so the net figure is 0.01.
        @test isapprox(f, 0.01)
        @test iszero(f_one_off)
        @test isapprox(expected_return(r, ER_W, ER_PR, fees), 0.02 - f)
    end

    @testset "a Deferred Quantity in the `mu` slot resolves against the prior" begin
        # The prior is in hand, so `resolve_deferred_quantities` fits the estimator here.
        r = ArithmeticReturn(; mu = MedianExpectedReturns())
        mu_med = vec(PO.mean(MedianExpectedReturns(), ER_X))
        @test isapprox(expected_return(r, ER_W, ER_PR), dot(ER_W, mu_med))
        # 0.00346890140412576, and the empirical prior's own answer is a different number.
        @test !isapprox(expected_return(r, ER_W, ER_PR), dot(ER_W, ER_PR.mu))
    end

    @testset "`LogarithmicReturn` is the mean of the log, not the log of the mean" begin
        unweighted = expected_return(LogarithmicReturn(), ER_W, ER_PR)
        @test isapprox(unweighted, mean(log1p.(ER_X * ER_W)))
        # The observation weights reach `mean`, so the weighted form is a different number.
        ow = StatsBase.pweights(range(0.5, 1.5; length = 60))
        weighted = expected_return(LogarithmicReturn(; w = ow), ER_W, ER_PR)
        @test isapprox(weighted, mean(log1p.(ER_X * ER_W), ow))
        @test !isapprox(weighted, unweighted)
        # The whole point of the estimator: 0.002200065746599195 is not `log1p` of the
        # arithmetic answer.
        @test !isapprox(unweighted, log1p(dot(ER_W, ER_PR.mu)))
        # The fee reaches this term too.
        fees = Fees(; l = 0.01)
        @test isapprox(expected_return(LogarithmicReturn(), ER_W, ER_PR, fees),
                       unweighted - first(calc_fees(ER_W, size(ER_X, 1), fees)))
    end

    @testset "`NoReturn` is a typed zero that charges no fee" begin
        fees = Fees(; l = 0.01)
        # `settings.fee` is `true` by default and the term still charges nothing.
        @test NoReturn().settings.fee
        @test iszero(expected_return(NoReturn(), ER_W, ER_PR, fees))
        @test iszero(expected_return(NoReturn(), ER_W, ER_PR))
        z = expected_return(NoReturn(), Float32[0.5, 0.5, 0, 0], ER_PR, fees)
        @test z === zero(Float32)
    end
end

@testset "#549: `term_fees` follows the fee flag alone" begin
    fees = Fees(; l = 0.01)
    @test isapprox(PO.term_fees(ER_W, fees, size(ER_X, 1), true),
                   first(calc_fees(ER_W, size(ER_X, 1), fees)))
    @test iszero(PO.term_fees(ER_W, fees, size(ER_X, 1), false))
    @test iszero(PO.term_fees(ER_W, nothing, size(ER_X, 1), true))
    # The gross figure comes back when the term's own flag is `false`.
    gross = ArithmeticReturn(; mu = ER_MU, settings = JuMPReturnsSettings(; fee = false))
    net = ArithmeticReturn(; mu = ER_MU, settings = JuMPReturnsSettings(; fee = true))
    @test expected_return(gross, ER_W, ER_PR, fees) == 0.02
    @test isapprox(expected_return(net, ER_W, ER_PR, fees),
                   0.02 - first(calc_fees(ER_W, size(ER_X, 1), fees)))
end

@testset "#549: the aggregate is aggregate over aggregate" begin
    # Two terms, different scales, and the second one disabled.
    rA = ArithmeticReturn(; mu = ER_MU, settings = JuMPReturnsSettings(; scale = 2.0))
    rB = ArithmeticReturn(; mu = fill(0.05, 4),
                          settings = JuMPReturnsSettings(; scale = 3.0, rte = false))
    rts = [rA, rB]

    @testset "the sum runs over the enabled terms at their own scale" begin
        # 2.0 * 0.02 = 0.04. The disabled term would have added 3.0 * 0.05 = 0.15.
        @test expected_return(rts, ER_W, ER_PR) == 0.04
        @test expected_return([rA], ER_W, ER_PR) == 0.04
        @test expected_return([rB], ER_W, ER_PR) == 0.0
        # One expected return per weight vector on the `VecVecNum` method.
        wv = [ER_W, fill(0.25, 4)]
        @test expected_return(rts, wv, ER_PR) == [0.04, 0.05]
        # `settings.scale` is a combination weight of the AGGREGATE, so the singular
        # method never applies it: the same term alone gives 0.02 and not 2.0 * 0.02.
        @test expected_return(rA, wv, ER_PR) == [0.02, 0.025]
    end

    @testset "`sca` scalarises the risk axis and never the return axis" begin
        rks = [factory(Variance(), ER_PR),
               factory(ConditionalValueatRisk(; alpha = 0.1), ER_PR)]
        rk_sum = expected_risk(rks, ER_W, ER_PR; sca = SumScalariser())
        rk_max = expected_risk(rks, ER_W, ER_PR; sca = MaximumScalariser())
        @test !isapprox(rk_sum, rk_max)
        rt = expected_return(rts, ER_W, ER_PR)
        rat_sum = expected_ratio(rks, rts, ER_W, ER_PR; sca = SumScalariser(), rf = 0.001)
        rat_max = expected_ratio(rks, rts, ER_W, ER_PR; sca = MaximumScalariser(),
                                 rf = 0.001)
        @test isapprox(rat_sum, (rt - 0.001) / rk_sum)
        @test isapprox(rat_max, (rt - 0.001) / rk_max)
        @test !isapprox(rat_sum, rat_max)
        # The return axis is the same 0.04 under both scalarisers.
        for sca in (SumScalariser(), MaximumScalariser())
            rk, rtt, rr = expected_risk_ret_ratio(rks, rts, ER_W, ER_PR; sca = sca,
                                                  rf = 0.001)
            @test rtt == 0.04
            @test isapprox(rr, (rtt - 0.001) / rk)
        end
    end

    @testset "the SRIC penalty is applied once, not per element" begin
        rks = [factory(Variance(), ER_PR),
               factory(ConditionalValueatRisk(; alpha = 0.1), ER_PR)]
        T, N = size(ER_PR.X)
        @test (T, N) == (60, 4)
        sr = expected_ratio(rks, rts, ER_W, ER_PR; sca = SumScalariser(), rf = 0.001)
        pen = PO.sric_penalty(sr, ER_PR, 1)
        @test pen == N / (T * sr)
        sric = expected_sric(rks, rts, ER_W, ER_PR; sca = SumScalariser(), rf = 0.001)
        @test sric == sr - pen
        # Two measures and two terms, so a per-element penalty would be four times as
        # large and visibly different: 2.3314625367769004 against 2.4134055727315573.
        @test !isapprox(sric, sr - 2 * 2 * pen)
        rk, rtt, sric2 = expected_risk_ret_sric(rks, rts, ER_W, ER_PR;
                                                sca = SumScalariser(), rf = 0.001)
        @test sric2 == sric
        @test rtt == 0.04
        @test isapprox(rk, expected_risk(rks, ER_W, ER_PR; sca = SumScalariser()))
    end
end

@testset "#549: the two prior-reading measures" begin
    rA = ArithmeticReturn(; mu = ER_MU, settings = JuMPReturnsSettings(; scale = 2.0))
    rB = ArithmeticReturn(; mu = fill(0.05, 4),
                          settings = JuMPReturnsSettings(; scale = 3.0, rte = false))

    @testset "`ExpectedReturn` reports the aggregate return as its risk" begin
        fees = Fees(; l = 0.01)
        r = ExpectedReturn(; ret = ArithmeticReturn(; mu = ER_MU))
        @test expected_risk(r, ER_W, ER_PR) == 0.02
        @test isapprox(expected_risk(r, ER_W, ER_PR, fees),
                       0.02 - first(calc_fees(ER_W, size(ER_X, 1), fees)))
        @test expected_risk(ExpectedReturn(; ret = [rA, rB]), ER_W, ER_PR) == 0.04
        @test keys(PO.deferred_slots(r)) == (:ret,)
        @test_throws PortfolioOptimisers.IsEmptyError ExpectedReturn(;
                                                                     ret = PO.AbstractJuMPReturnsEstimator[])
    end

    @testset "`ExpectedReturnRiskRatio` pins its own `sca` and `rf`" begin
        rks = [factory(Variance(), ER_PR),
               factory(ConditionalValueatRisk(; alpha = 0.1), ER_PR)]
        rts = [rA, rB]
        r = ExpectedReturnRiskRatio(; ret = rts, r = rks, sca = SumScalariser(), rf = 0.001)
        want = expected_ratio(rks, rts, ER_W, ER_PR; sca = SumScalariser(), rf = 0.001)
        @test expected_risk(r, ER_W, ER_PR) == want
        # A `sca` and an `rf` at the call site lose to the fields.
        @test expected_risk(r, ER_W, ER_PR; sca = MaximumScalariser(), rf = 0.5) == want
        @test keys(PO.deferred_slots(r)) == (:ret, :r)
        @test !PO.needs_previous_weights(r)
        @test_throws PortfolioOptimisers.IsEmptyError ExpectedReturnRiskRatio(;
                                                                              ret = PO.AbstractJuMPReturnsEstimator[])
        @test_throws PortfolioOptimisers.IsEmptyError ExpectedReturnRiskRatio(;
                                                                              r = PO.AbstractBaseRiskMeasure[])
        @test_throws PortfolioOptimisers.IsNonFiniteError ExpectedReturnRiskRatio(;
                                                                                  rf = NaN)
        @test_throws PortfolioOptimisers.IsNonFiniteError ExpectedReturnRiskRatio(;
                                                                                  rf = Inf)
    end

    @testset "a vector of weight vectors resolves the measure once" begin
        wv = [ER_W, fill(0.25, 4)]
        r = ExpectedReturn(; ret = ArithmeticReturn(; mu = MedianExpectedReturns()))
        mu_med = vec(PO.mean(MedianExpectedReturns(), ER_X))
        @test isapprox(expected_risk(r, wv, ER_PR), [dot(wi, mu_med) for wi in wv])
        rr = ExpectedReturnRiskRatio(; r = Variance(), rf = 0.001,
                                     sca = MaximumScalariser())
        @test isapprox(expected_risk(rr, wv, ER_PR),
                       [expected_risk(factory(rr, ER_PR), wi, ER_PR) for wi in wv])
    end

    @testset "the performance group answers that bigger is better" begin
        @test PO.bigger_is_better(ExpectedReturn())
        @test PO.bigger_is_better(ExpectedReturnRiskRatio())
        @test PO.bigger_is_better(MeanReturn())
        @test PO.bigger_is_better(MeanReturnRiskRatio())
    end
end

@testset "#549: a prior-reading measure refuses a prediction result" begin
    # A prediction result needs no solver: a `NaiveOptimisationResult` is already solved.
    res = NaiveOptimisationResult(; pr = nothing, wb = nothing,
                                  retcode = OptimisationSuccess(), w = [0.5, 0.5],
                                  fb = nothing)
    rdv = PredictionReturnsResult(; nx = ["A", "B"], X = [0.01, -0.02, 0.03, 0.005],
                                  ts = nothing)
    rdvv = PredictionReturnsResult(; nx = ["A", "B"], X = [[0.01, -0.02], [0.03, 0.005]],
                                   ts = nothing)
    predv = PredictionResult(; res = res, rd = rdv)
    predvv = PredictionResult(; res = res, rd = rdvv)
    mpred = MultiPeriodPredictionResult(; pred = [predv])
    ppred = PopulationPredictionResult(; pred = [predv])

    @testset "all four methods raise, and none returns a figure" begin
        for pred in (predv, predvv, mpred, ppred)
            @test_throws ArgumentError expected_risk(ExpectedReturn(), pred)
            @test_throws ArgumentError expected_risk(ExpectedReturnRiskRatio(), pred)
        end
    end

    @testset "the message names the type it refused and the replacement" begin
        msg = PO.prrm_prediction_message(ExpectedReturn(), predv)
        @test occursin("PredictionResult", msg)
        @test occursin("MeanReturn", msg)
        # A singular `ret` swaps cleanly, so the message carries no second sentence.
        @test !occursin("return terms", msg)

        msg_rr = PO.prrm_prediction_message(ExpectedReturnRiskRatio(), mpred)
        @test occursin("MultiPeriodPredictionResult", msg_rr)
        @test occursin("MeanReturnRiskRatio", msg_rr)

        # A vector `ret` cannot collapse to a measure that carries no return estimator.
        wide = ExpectedReturn(; ret = [ArithmeticReturn(), NoReturn()])
        msg_wide = PO.prrm_prediction_message(wide, predv)
        @test occursin("`ret` holds 2 return terms", msg_wide)
        @test occursin("Scalarise the terms yourself", msg_wide)
    end
end

@testset "#549: `brinson_attribution`" begin
    # Four assets in two classes. `X` holds PRICES, so the period return of an asset is the
    # ratio of its last value in the range to its first, less one.
    ts = [Date(2020, 1, 1), Date(2020, 1, 2), Date(2020, 1, 3), Date(2020, 1, 4)]
    P = [100.0 50.0 20.0 10.0
         102.0 51.0 21.0 10.5
         104.0 49.0 22.0 11.0
         110.0 56.0 23.0 12.5]
    Xta = TimeArray(ts, P, [:A, :B, :C, :D])
    ac = DataFrame(; Asset = ["A", "B", "C", "D"], Class = ["Eq", "Eq", "Bd", "Bd"])
    wp = [0.4, 0.2, 0.3, 0.1]
    wb = [0.25, 0.25, 0.25, 0.25]
    ret = [110.0 / 100 - 1, 56.0 / 50 - 1, 23.0 / 20 - 1, 12.5 / 10 - 1]

    @testset "`X` is prices, and the four terms are the hand-computed ones" begin
        df = brinson_attribution(Xta, wp, wb, ac, :Class)
        ret_b = dot(ret, wb)
        # 0.155, the benchmark return of the whole universe.
        @test isapprox(ret_b, 0.155)
        w_i = wp[1] + wp[2]
        wb_i = wb[1] + wb[2]
        ret_i = (wp[1] * ret[1] + wp[2] * ret[2]) / w_i
        ret_b_i = (wb[1] * ret[1] + wb[2] * ret[2]) / wb_i
        AA = (w_i - wb_i) * (ret_b_i - ret_b)
        SS = wb_i * (ret_i - ret_b_i)
        In = (w_i - wb_i) * (ret_i - ret_b_i)
        @test isapprox(df[1, "Eq"], AA)
        @test isapprox(df[2, "Eq"], SS)
        @test isapprox(df[3, "Eq"], In)
        @test isapprox(df[4, "Eq"], AA + SS + In)
        # -0.0045 and -0.0065 are the REPL's own numbers for the first and the last row.
        @test isapprox(df[1, "Eq"], -0.0045)
        @test isapprox(df[4, "Eq"], -0.0065)
        @test names(df) == ["effect", "Eq", "Bd", "Total"]
    end

    @testset "the identity holds, per class and overall" begin
        df = brinson_attribution(Xta, wp, wb, ac, :Class)
        for class in ("Eq", "Bd", "Total")
            @test isapprox(df[4, class], df[1, class] + df[2, class] + df[3, class])
        end
        # The `Total` column is the row sum over the class columns.
        for i in 1:4
            @test isapprox(df[i, "Total"], df[i, "Eq"] + df[i, "Bd"])
        end
        # And the overall total excess return is the portfolio's excess over the benchmark.
        @test isapprox(df[4, "Total"], dot(wp, ret) - dot(wb, ret))
        @test isapprox(df[4, "Total"], -0.021)
    end

    @testset "both dates filter, and each date filters alone (#2161)" begin
        df = brinson_attribution(Xta, wp, wb, ac, :Class, Date(2020, 1, 2),
                                 Date(2020, 1, 3))
        ret23 = [104.0 / 102 - 1, 49.0 / 51 - 1, 22.0 / 21 - 1, 11.0 / 10.5 - 1]
        @test isapprox(df[4, "Total"], dot(wp, ret23) - dot(wb, ret23))
        @test isapprox(df[4, "Total"], 0.00014005602240894574)
        # A series read as returns rather than prices gives a different number, which is
        # what settles the question the ticket asks.
        raw = vec(values(Xta[3]))
        @test !isapprox(df[4, "Total"], dot(wp, raw) - dot(wb, raw))
        # Issue #2161: each bound applies on its own. A start alone runs to the last
        # observation, and an end alone runs from the first.
        from2 = brinson_attribution(Xta, wp, wb, ac, :Class, Date(2020, 1, 2), nothing)
        ret24 = [110.0 / 102 - 1, 56.0 / 51 - 1, 23.0 / 21 - 1, 12.5 / 10.5 - 1]
        @test isapprox(from2[4, "Total"], dot(wp, ret24) - dot(wb, ret24))
        @test from2 == brinson_attribution(Xta, wp, wb, ac, :Class, Date(2020, 1, 2),
                                           Date(2020, 1, 4))
        to3 = brinson_attribution(Xta, wp, wb, ac, :Class, nothing, Date(2020, 1, 3))
        ret13 = [104.0 / 100 - 1, 49.0 / 50 - 1, 22.0 / 20 - 1, 11.0 / 10 - 1]
        @test isapprox(to3[4, "Total"], dot(wp, ret13) - dot(wb, ret13))
        @test !isapprox(from2[4, "Total"], to3[4, "Total"])
        # A DateTime bound of Date prices compares through the promotion of Dates, and a
        # bound between two observations takes the observations inside it.
        @test brinson_attribution(Xta, wp, wb, ac, :Class, DateTime(2020, 1, 1, 12),
                                  DateTime(2020, 1, 3, 12)) == df
        # A window that holds no observation is refused, and the message names both bounds.
        err = @test_throws ArgumentError brinson_attribution(Xta, wp, wb, ac, :Class,
                                                             DateTime(2020, 1, 2, 1),
                                                             DateTime(2020, 1, 2, 2))
        @test occursin("2020-01-02T01:00:00", err.value.msg) &&
              occursin("2020-01-02T02:00:00", err.value.msg)
        @test_throws ArgumentError brinson_attribution(Xta, wp, wb, ac, :Class,
                                                       Date(2020, 1, 3), Date(2020, 1, 2))
        # A bound is a timestamp. A string is not parsed.
        @test_throws MethodError brinson_attribution(Xta, wp, wb, ac, :Class, "2020-01-02")
    end

    @testset "a repeated timestamp of the prices is refused (#3174)" begin
        # The start read the first of two rows at one timestamp, and the end read the last.
        for (i, at) in ((1, "2020-01-01"), (2, "2020-01-02"), (4, "2020-01-04"))
            rows = sort([1:4; i])
            Xr = TimeArray(ts[rows], P[rows, :], [:A, :B, :C, :D])
            err = @test_throws ArgumentError brinson_attribution(Xr, wp, wb, ac, :Class)
            @test occursin("asset prices (X)", err.value.msg) && occursin(at, err.value.msg)
            @test_throws ArgumentError brinson_attribution(Xr, wp, wb, ac, :Class,
                                                           Date(2020, 1, 2),
                                                           Date(2020, 1, 3))
        end
    end

    @testset "a zero-weight class is a `NaN`, and neither division is guarded" begin
        # A class holding zero PORTFOLIO weight makes `ret_i` a `NaN`, so the three rows
        # that read it are `NaN`. `AA_i` reads only the benchmark, so it stays finite.
        dfz = brinson_attribution(Xta, [0.5, 0.5, 0.0, 0.0], wb, ac, :Class)
        @test isfinite(dfz[1, "Bd"])
        @test all(isnan, [dfz[2, "Bd"], dfz[3, "Bd"], dfz[4, "Bd"]])
        @test all(isnan, [dfz[2, "Total"], dfz[3, "Total"], dfz[4, "Total"]])
        @test isfinite(dfz[1, "Total"])
        # A class holding zero BENCHMARK weight makes `ret_b_i` a `NaN`, and that one
        # reaches all four rows because `AA_i` reads it too.
        dfb = brinson_attribution(Xta, wp, [0.5, 0.5, 0.0, 0.0], ac, :Class)
        @test all(isnan, [dfb[i, "Bd"] for i in 1:4])
        @test all(isnan, [dfb[i, "Total"] for i in 1:4])
    end
end

@testset "#549: every `performance_summary` route reaches the same statistics" begin
    ret = vec(ER_X * ER_W)
    base = performance_summary(ret; ppy = 12)
    rd = ReturnsResult(; nx = ["A", "B", "C", "D"], X = ER_X)

    @testset "the weights-and-matrix routes" begin
        @test performance_summary(ER_W, ER_X; ppy = 12).ann_return == base.ann_return
        @test performance_summary(ER_W, rd; ppy = 12).ann_return == base.ann_return
        # `l` is a rate per period, so it is charged on every observation and moves the
        # annualised return by `ppy` times the per period charge. A fixed fee
        # would not, because it is charged one time for the whole holding period.
        fees = Fees(; l = 0.01)
        net = performance_summary(ER_W, ER_X, fees; ppy = 12)
        @test isapprox(net.ann_return,
                       base.ann_return - 12 * first(calc_fees(ER_W, size(ER_X, 1), fees)))
    end

    @testset "the optimisation-result route" begin
        X2 = ER_X[:, 1:2]
        rd2 = ReturnsResult(; nx = ["A", "B"], X = X2)
        res = NaiveOptimisationResult(; pr = nothing, wb = nothing,
                                      retcode = OptimisationSuccess(), w = [0.5, 0.5],
                                      fb = nothing)
        @test performance_summary(res, rd2; ppy = 12).ann_return ==
              performance_summary([0.5, 0.5], X2; ppy = 12).ann_return
    end

    @testset "the prediction-result routes read the realised series" begin
        res = NaiveOptimisationResult(; pr = nothing, wb = nothing,
                                      retcode = OptimisationSuccess(), w = [0.5, 0.5],
                                      fb = nothing)
        rdv = PredictionReturnsResult(; nx = ["A", "B"], X = [0.01, -0.02, 0.03, 0.005],
                                      ts = nothing)
        rdvv = PredictionReturnsResult(; nx = ["A", "B"],
                                       X = [[0.01, -0.02], [0.03, 0.005]], ts = nothing)
        predv = PredictionResult(; res = res, rd = rdv)
        predvv = PredictionResult(; res = res, rd = rdvv)
        mpred = MultiPeriodPredictionResult(; pred = [predv])
        # 0.025 = mean([0.01, -0.02, 0.03, 0.005]) * 4.
        @test isapprox(performance_summary(predv; ppy = 4).ann_return, 0.025)
        # A vector of vectors gives one entry for each member (#1934):
        # mean([0.01, -0.02]) * 4 = -0.02 and mean([0.03, 0.005]) * 4 = 0.07.
        psvv = performance_summary(predvv; ppy = 4)
        @test isapprox(psvv.ann_return, [-0.02, 0.07])
        @test psvv.members == [1, 2]
        @test isapprox(performance_summary(mpred; ppy = 4).ann_return, 0.025)
    end
end

@testset "#773: `performance_summary` reads a weight path, and the caveat is written" begin
    # Decision #772: the weight argument's type is the picker. `performance_summary` is
    # bound `ArrNum`, so it admits a matrix already, and the gap was one method deep at the
    # base verb. `calc_net_returns(U, X, fees)` closes it, so this scorer gains no method.
    PO = PortfolioOptimisers
    X = [0.01 0.02; -0.02 0.01; 0.03 -0.01; 0.005 0.02]
    w = [0.6, 0.4]
    fees = Fees(; l = 0.001, fl = 0.002)
    wd = SelfFinancingDrift()
    U = PO.weight_path(wd, w, X)
    Uc = PO.weight_path(nothing, w, X)

    # A path is scored as the series that path produces, on the method that already takes a
    # series. Every statistic agrees, not only the first. The path holds weights and the
    # series does not, so only the weight statistics differ: the mean over the rows of the
    # path of `n_eff` (#1934) and of each exposure (#1962).
    ps_path = performance_summary(U, X, fees; ppy = 4)
    ps_ret = performance_summary(calc_net_returns(U, X, fees); ppy = 4)
    wfs = (:n_eff, :long_exposure, :short_exposure, :gross_exposure, :net_exposure)
    for f in fieldnames(typeof(ps_path))
        f in wfs && continue
        @test isequal(getfield(ps_path, f), getfield(ps_ret, f))
    end
    @test all(f -> isnan(getfield(ps_ret, f)), wfs)
    @test ps_path.n_eff ≈ mean(number_effective_assets(U[i, :]) for i in axes(U, 1))
    @test ps_path.gross_exposure ≈ mean(sum(abs, U[i, :]) for i in axes(U, 1))

    # It is the series the drift route forms from the same window under the same drift.
    @test isapprox(ps_path.ann_return,
                   performance_summary(calc_net_returns(w, X, fees, wd); ppy = 4).ann_return)

    # A drifted path moves the statistics, and a constant path reproduces the target read.
    ps_target = performance_summary(w, X, fees; ppy = 4)
    @test ps_path.ann_return != ps_target.ann_return
    @test isapprox(performance_summary(Uc, X, fees; ppy = 4).ann_return,
                   ps_target.ann_return)

    # The returns-result route forwards its weights to the same base verb.
    rd = ReturnsResult(; nx = ["A", "B"], X = X)
    @test performance_summary(U, rd, fees; ppy = 4).ann_return == ps_path.ann_return

    # The caveat rides in both of the places #772 named: the field text every renderer
    # inherits, and the docstring beside the non-normality paragraph. `sharpe_stderr`
    # corrects for the third and fourth moments and not for serial dependence, and a
    # drifted series is serially dependent through the weights it held.
    @test occursin("serial dependence", PO.field_dict[:ps_sharpe_stderr])
    doc = string(Base.Docs.doc(Base.Docs.Binding(PO, :performance_summary)))
    @test occursin("serial dependence", doc)
    @test occursin("Weight Drift", doc)
    @test occursin("long-run variance estimator", doc)
end

@testset "#2186: the folds of a prediction Result have one concrete type for every optimiser" begin
    # ADR 0067, amendment of 2026-11-18. The field `res` of a `PredictionResult` is not a
    # type parameter, so the type of a fold does not name its optimiser. The constructor of
    # `MultiPeriodPredictionResult` narrows the folds to that type, and a verb on the Result
    # compiles one time for all the optimisers.
    rd = ReturnsResult(; nx = ["A", "B", "C", "D"], X = ER_X)
    cv = IndexWalkForward(20, 10)
    p = cross_val_predict(InverseVolatility(), rd, cv)
    q = cross_val_predict(HierarchicalRiskParity(), rd, cv)
    @test length(p.pred) == 4
    @test isconcretetype(eltype(p.pred))
    @test typeof(p) === typeof(q)
    # The field keeps the Result of the optimiser of each fold.
    @test fieldtype(eltype(p.pred), :res) ===
          PO.AbstractNonFiniteAllocationOptimisationResult
    @test typeof(p.pred[1].res) !== typeof(q.pred[1].res)
    # A reader of `res` infers abstractly, but the value is concrete at run time.
    ps = performance_summary(p; ppy = 12)
    @test ps.turnover isa Float64
    @test ps.turnover > 0
    # A vector that is already narrow is not copied, and gives the same figures.
    n = MultiPeriodPredictionResult(; pred = p.pred, id = p.id, opt = p.opt)
    @test n.pred === p.pred
    psn = performance_summary(n; ppy = 12)
    for f in fieldnames(typeof(ps))
        @test isequal(getfield(psn, f), getfield(ps, f))
    end
    # Folds of two types have no one concrete type, so the constructor keeps the vector that
    # it was given, and does not call itself again.
    f2 = PO.rebuild_struct(q.pred[2], (; idx = collect(q.pred[2].idx)))
    @test typeof(f2) !== eltype(p.pred)
    m = MultiPeriodPredictionResult(; pred = PredictionResult[p.pred[1], f2])
    @test eltype(m.pred) === PredictionResult
    @test m.pred[2].res === q.pred[2].res
end

@testset "#1939: a Result does not carry the type of its risk measure" begin
    # ADR 0067, amendment of 2026-11-02. An optimisation Result held the type of its
    # resolved risk measure in a type parameter, so each new risk measure gave a new
    # Result type, a new fold type, and a new compilation of every verb on them. The field
    # `r` keeps its bound and leaves the type parameters.
    rd = ReturnsResult(; nx = ["A", "B", "C", "D"], X = ER_X)
    slv = Solver(; solver = Clarabel.Optimizer, settings = ["verbose" => false])
    opt = JuMPOptimiser(; slv = slv)
    rv = optimise(MeanRisk(; r = Variance(), opt = opt), rd)
    rc = optimise(MeanRisk(; r = ConditionalValueatRisk(), opt = opt), rd)
    @test typeof(rv) === typeof(rc)
    @test rc.r isa ConditionalValueatRisk
    hv = optimise(HierarchicalRiskParity(; r = Variance()), rd)
    hc = optimise(HierarchicalRiskParity(; r = ConditionalValueatRisk()), rd)
    @test typeof(hv) === typeof(hc)
    @test hc.r isa ConditionalValueatRisk
    # The folds of two risk measures have one type, so a fold reader compiles one time.
    cv = IndexWalkForward(20, 10)
    pv = cross_val_predict(MeanRisk(; r = Variance(), opt = opt), rd, cv)
    pc = cross_val_predict(MeanRisk(; r = ConditionalValueatRisk(), opt = opt), rd, cv)
    @test typeof(pv.pred[1]) === typeof(pc.pred[1])
    @test typeof(pv) === typeof(pc)
end

@testset "#1941: a Result does not carry the type of its scalariser or returns estimator" begin
    # ADR 0067, amendment of 2026-11-02. Every JuMP optimisation Result held the types of
    # `sca` and `ret` in the type parameters of `p_a`, and the hierarchical Results held the
    # types of their scalarisers and of the HERC measures. Each new part gave a new Result type
    # and a new compilation of every verb on it. The fields keep their bounds and leave the
    # type parameters.
    rd = ReturnsResult(; nx = ["A", "B", "C", "D"], X = ER_X)
    slv = Solver(; solver = Clarabel.Optimizer, settings = ["verbose" => false])
    r0 = optimise(MeanRisk(; opt = JuMPOptimiser(; slv = slv)), rd)
    rs = optimise(MeanRisk(; opt = JuMPOptimiser(; slv = slv, sca = MaximumScalariser())),
                  rd)
    rr = optimise(MeanRisk(; opt = JuMPOptimiser(; slv = slv, ret = NoReturn())), rd)
    @test typeof(r0) === typeof(rs) === typeof(rr)
    @test rs.sca isa MaximumScalariser
    @test rr.ret isa NoReturn
    h0 = optimise(HierarchicalRiskParity(), rd)
    hs = optimise(HierarchicalRiskParity(; sca = MaximumScalariser()), rd)
    @test typeof(h0) === typeof(hs)
    @test hs.sca isa MaximumScalariser
    e0 = optimise(HierarchicalEqualRiskContribution(), rd)
    e1 = optimise(HierarchicalEqualRiskContribution(; ri = ConditionalValueatRisk(),
                                                    ro = StandardDeviation(),
                                                    scai = MaximumScalariser(),
                                                    scao = MaximumScalariser()), rd)
    @test typeof(e0) === typeof(e1)
    @test e1.ri isa ConditionalValueatRisk
    @test e1.ro isa StandardDeviation
    @test e1.scai isa MaximumScalariser
    @test e1.scao isa MaximumScalariser
end

#=
Issue #1934 (ADR 0227): one summary of one series, a population of paths, the members of a
prediction and a set of candidates, with extra risk measures, a risk-free rate, the effective
number of assets, and a table. The shape follows the type of the input.
=#

# A one-fold prediction over a series, on the timestamps and the weights handed in.
function ps_prediction(r, ts; w = [1.0], nx = ["P"], B = nothing)
    res = PO.NaiveOptimisationResult(; pr = nothing, wb = nothing,
                                     retcode = OptimisationSuccess(), w = w, fb = nothing)
    rd = PO.PredictionReturnsResult(; nx = nx, X = r, ts = ts,
                                    nb = isnothing(B) ? nothing : ["b"], B = B)
    return PredictionResult(; res = res, rd = rd)
end
const PS_FIGS = (:n_periods, :ann_return, :ann_volatility, :sharpe, :sharpe_stderr,
                 :sortino, :calmar, :max_drawdown, :cvar, :excess_return, :tracking_error,
                 :information_ratio, :turnover, :n_eff, :long_exposure, :short_exposure,
                 :gross_exposure, :net_exposure, :ts_first, :ts_last)
const PS_TS = Date(2024, 1, 1) .+ Day.(0:59)
const PS_RD = ReturnsResult(; nx = ["A", "B", "C", "D"], X = ER_X, ts = PS_TS)

@testset "#1934: the shape follows the type of the input" begin
    ret = vec(ER_X * ER_W)
    ps = performance_summary(ret; ppy = 12)
    @testset "one series gives scalar fields, and the keys are `nothing`" begin
        @test ps.sharpe isa Number && ps.n_periods isa Integer
        @test isnothing(ps.names) && isnothing(ps.paths) && isnothing(ps.members)
        @test isnothing(ps.ts_first) && isnothing(ps.ts_last)
        @test ps.rf == 0 && isnan(ps.n_eff) && isempty(ps.measures) && isempty(ps.risk)
        @test @inferred(performance_summary(ret)) isa PerformanceSummaryResult
        @test @inferred(performance_summary(ER_W, ER_X)) isa PerformanceSummaryResult
        @test @inferred(performance_summary(ER_W, PS_RD)) isa PerformanceSummaryResult
    end
    @testset "a vector of one input gives vectors of length one" begin
        v1 = @inferred performance_summary([ret]; ppy = 12)
        @test v1.names == ["Portfolio 1"]
        for f in PS_FIGS
            @test isequal(getfield(v1, f), [getfield(ps, f)])
        end
        @test v1.ppy == 12 && v1.rf == 0
    end
    @testset "a returns result gives the dates of its rows" begin
        pr = performance_summary(ER_W, PS_RD)
        @test pr.ts_first == PS_TS[1] && pr.ts_last == PS_TS[end]
        @test pr.n_eff ≈ number_effective_assets(ER_W)
    end
end

@testset "#1934: the extra risk measures" begin
    ret = vec(ER_X * ER_W)
    ms = [:cvar_99 => ConditionalValueatRisk(; alpha = 0.01), :mdd => MaximumDrawdown(),
          :ulcer => UlcerIndex()]
    ps = performance_summary(ret; measures = ms)
    @test keys(ps.measures) == (:cvar_99, :mdd, :ulcer)
    for (k, r) in ms
        @test ps.risk[k] == PO.expected_risk_from_returns(r, ret)
    end
    # A tuple of pairs is the same call, and the released figures do not move.
    pt = performance_summary(ret; measures = Tuple(ms))
    @test pt.risk == ps.risk
    base = performance_summary(ret)
    for f in PS_FIGS
        @test isequal(getfield(ps, f), getfield(base, f))
    end
    # A measure that cannot read a series is refused at entry, by its key and its type:
    # the wrong benchmark would raise a `DimensionMismatch` at the first figure.
    err = try
        performance_summary(ret; benchmark = ret[1:2],
                            measures = [:ok => MaximumDrawdown(), :v => Variance(),
                                        :sd => StandardDeviation()])
    catch e
        e
    end
    @test err isa ArgumentError
    # The type prints with its module prefix outside `Main`, so the check reads the name.
    @test occursin("`v` (`", err.msg) && occursin("Variance{", err.msg)
    @test occursin("`sd` (`", err.msg) && occursin("StandardDeviation{", err.msg)
    @test occursin("expected_risk", err.msg) && !occursin("`ok`", err.msg)
    # A repeated name, a name of a released column and a bad entry are refused.
    @test_throws ArgumentError performance_summary(ret;
                                                   measures = [:a => MaximumDrawdown(),
                                                               :a => UlcerIndex()])
    @test_throws ArgumentError performance_summary(ret;
                                                   measures = [:sharpe => UlcerIndex()])
    @test_throws ArgumentError performance_summary(ret; measures = [:n_eff => UlcerIndex()])
    @test_throws ArgumentError performance_summary(ret; measures = ["a" => UlcerIndex()])
    @test_throws ArgumentError performance_summary(ret; measures = [:a => 1.0])
    # An empty vector of measures is no measure.
    @test isempty(performance_summary(ret; measures = Pair{Symbol, UlcerIndex}[]).risk)
    # Every shape reads the same series: an optimisation result and its prediction agree.
    res = optimise(EqualWeighted(), PS_RD)
    a = performance_summary(res, PS_RD; measures = ms)
    b = performance_summary(predict(res, PS_RD); measures = ms)
    @test a.risk.mdd ≈ b.risk.mdd
    @test PO.bigger_is_better(last(ms[1])) == false
end

@testset "#1934: the risk-free rate" begin
    ret = vec(ER_X * ER_W)
    rf = 0.0005
    ps = performance_summary(ret; ppy = 12, rf = rf)
    ps0 = performance_summary(ret; ppy = 12)
    m = mean(ret)
    s = std(ret)
    @test ps.rf == rf
    @test ps.sharpe ≈ (m - rf) * 12 / (s * sqrt(12))
    # The downside deviation is measured below `rf`, the target of the numerator (R32 of
    # #1817).
    @test ps.sortino ≈ (m - rf) * 12 / sqrt(mean(min.(ret .- rf, 0) .^ 2) * 12)
    # A series that never loses but always earns less than `rf` has a shortfall in every
    # period, so its Sortino ratio is negative and finite, not `NaN`.
    low = [0.001, 0.002, 0.0015, 0.0005]
    pl = performance_summary(low; ppy = 12, rf = 0.003)
    @test pl.sortino ≈ (mean(low) - 0.003) * 12 / sqrt(mean((low .- 0.003) .^ 2) * 12)
    @test pl.sortino < 0
    @test isnan(performance_summary(low; ppy = 12).sortino)
    sr = (m - rf) / s
    v = PO.sharpe_ratio_variance_factor(sr, skewness(ret), kurtosis(ret)) /
        (length(ret) - 1)
    @test ps.sharpe_stderr ≈ sqrt(v * 12)
    for f in (:ann_return, :ann_volatility, :calmar, :max_drawdown, :cvar, :excess_return)
        @test isequal(getfield(ps, f), getfield(ps0, f))
    end
    @test ps.sharpe < ps0.sharpe
    @test_throws DomainError performance_summary(ret; rf = Inf)
    @test_throws DomainError performance_summary(ret; rf = NaN)
end

@testset "#1934: a population gives one entry for each path" begin
    for cv in (CombinatorialCrossValidation(; n_folds = 5, n_test_folds = 2),
               MultipleRandomised(IndexWalkForward(30, 10); subset_size = 3, n_subsets = 3,
                                  rng = StableRNG(11), seed = 7))
        ppred = cross_val_predict(InverseVolatility(), PS_RD, cv)
        pps = performance_summary(ppred; ppy = 12)
        @test length(pps.sharpe) == length(ppred.pred)
        @test pps.paths == [p.id for p in ppred.pred]
        @test all(isnothing, pps.names) && all(isnothing, pps.members)
        for k in eachindex(ppred.pred)
            one = performance_summary(ppred.pred[k]; ppy = 12)
            for f in PS_FIGS
                @test isequal(getfield(pps, f)[k], getfield(one, f))
            end
        end
    end
    # A single-fold prediction in a population has no `id`, so its position keys it.
    a = ps_prediction([0.01, -0.02, 0.03], PS_TS[1:3])
    b = ps_prediction([0.02, 0.01], PS_TS[4:5])
    pp = performance_summary(PopulationPredictionResult(; pred = [a, b]))
    @test pp.paths == [1, 2]
    @test_throws PO.IsEmptyError performance_summary(PopulationPredictionResult())
end

@testset "#1934: a prediction with many members gives one entry for each member" begin
    X = [[0.01, -0.02, 0.03, 0.005], [0.02, 0.01, -0.01, 0.0]]
    B = [[0.0, 0.01, 0.0, 0.01], [0.01, 0.0, 0.0, -0.01]]
    pred = ps_prediction(X, PS_TS[1:4]; w = [0.5, 0.5], nx = ["A", "B"], B = B)
    ps = performance_summary(pred; ppy = 4)
    @test ps.members == [1, 2] && all(isnothing, ps.paths)
    for j in 1:2
        one = performance_summary(X[j]; ppy = 4, benchmark = B[j])
        for f in (:ann_return, :sharpe, :sortino, :excess_return, :tracking_error)
            @test getfield(ps, f)[j] == getfield(one, f)
        end
    end
    # `benchmark = nothing` turns the excess statistics off for every member.
    @test all(isnan, performance_summary(pred; benchmark = nothing).excess_return)
    # A weight set with many members gives one entry for each member.
    W = [[0.4, 0.3, 0.2, 0.1], [0.25, 0.25, 0.25, 0.25]]
    pw = performance_summary(W, PS_RD; ppy = 12)
    @test pw.members == [1, 2]
    @test pw.sharpe[2] == performance_summary(W[2], PS_RD; ppy = 12).sharpe
    @test pw.n_eff ≈ [number_effective_assets(W[1]), 4.0]
    # A frontier gives one portfolio for each member: its optimisation result reads the
    # weights of each member, and its prediction the targets of each member's folds.
    slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                 check_sol = (; allow_local = true, allow_almost = true),
                 settings = Dict("verbose" => false))
    mr = MeanRisk(;
                  opt = JuMPOptimiser(; slv = slv,
                                      ret = ArithmeticReturn(;
                                                             settings = JuMPReturnsSettings(;
                                                                                            lb = Frontier(;
                                                                                                          N = 3)))))
    fres = optimise(mr, PS_RD)
    pr = performance_summary(fres, PS_RD; ppy = 12)
    @test pr.members == [1, 2, 3]
    @test pr.sharpe == performance_summary(fres.w, PS_RD; ppy = 12).sharpe
    @test pr.n_eff ≈ number_effective_assets.(fres.w)
    fpred = cross_val_predict(mr, PS_RD, IndexWalkForward(30, 10))
    pf = performance_summary(fpred; ppy = 12)
    for j in 1:3
        @test pf.n_eff[j] ≈
              mean(f -> number_effective_assets(PO.fold_target(f, j)), fpred.pred)
        @test isequal(pf.turnover[j], PO.held_path_turnover(fpred, j))
    end
    @test !allequal(pf.n_eff)
end

@testset "#1934: a vector of candidates gives the long form" begin
    ppred = cross_val_predict(InverseVolatility(), PS_RD,
                              CombinatorialCrossValidation(; n_folds = 5, n_test_folds = 2))
    single = cross_val_predict(EqualWeighted(), PS_RD, IndexWalkForward(30, 10))
    X = [[0.01, -0.02, 0.03], [0.02, 0.01, -0.01]]
    many = ps_prediction(X, PS_TS[1:3]; w = [0.5, 0.5], nx = ["A", "B"])
    ps = performance_summary([ppred, single, many]; names = ["pop", "ew", "two"])
    P = length(ppred.pred)
    @test ps.names == vcat(fill("pop", P), "ew", "two", "two")
    @test isequal(ps.paths, vcat([p.id for p in ppred.pred], nothing, nothing, nothing))
    @test isequal(ps.members, vcat(fill(nothing, P), nothing, 1, 2))
    @test ps.sharpe[P + 1] == performance_summary(single).sharpe
    # Entries on different rows are permitted, and each carries its own rows.
    @test ps.n_periods[P + 1] == 30 && ps.n_periods[P + 2] == 3
    @test ps.ts_first[P + 2] == PS_TS[1] && ps.ts_last[P + 2] == PS_TS[3]
    @test ps.ts_last[P + 1] == PS_TS[end]
    # The default names, a wrong length and an empty vector.
    @test performance_summary([single, many]).names ==
          ["Portfolio 1", "Portfolio 2", "Portfolio 2"]
    @test_throws DimensionMismatch performance_summary([single, many]; names = ["a"])
    @test_throws PO.IsEmptyError performance_summary(Vector{Float64}[])
    @test_throws PO.IsEmptyError performance_summary(PO.AbstractPredictionResult[])
    # A benchmark that a caller gives is checked against each entry.
    @test_throws DimensionMismatch performance_summary([single, many]; benchmark = zeros(3))
    # A vector of optimisation results reads the returns result of the call.
    r1 = optimise(EqualWeighted(), PS_RD)
    r2 = optimise(InverseVolatility(), PS_RD)
    pr = performance_summary([r1, r2], PS_RD; names = ["ew", "iv"])
    @test pr.names == ["ew", "iv"]
    @test pr.sharpe ==
          [performance_summary(r1, PS_RD).sharpe, performance_summary(r2, PS_RD).sharpe]
    @test pr.n_eff ≈ [4.0, number_effective_assets(r2.w)]
    # The field `res` of a fold has an abstract type (ADR 0067, amendment of 2026-11-18), so
    # the weight figures of a summary of predictions are not checked with `@inferred`. A
    # vector of optimisation results holds concrete weights, and it infers.
    @test @inferred(performance_summary([r1, r1], PS_RD)) isa PerformanceSummaryResult
end

@testset "#1934: the effective number of assets" begin
    single = cross_val_predict(InverseVolatility(), PS_RD, IndexWalkForward(30, 10))
    ps = performance_summary(single)
    @test ps.n_eff ≈ mean(f -> number_effective_assets(PO.fold_target(f)), single.pred)
    @test performance_summary(single.pred[1]).n_eff ≈
          number_effective_assets(PO.fold_target(single.pred[1]))
    @test isnan(performance_summary(vec(ER_X * ER_W)).n_eff)
end

@testset "#1934: the table" begin
    ret = vec(ER_X * ER_W)
    ps = performance_summary([ret, ret[1:30]]; names = ["a", "b"], ppy = 12, rf = 0.001,
                             measures = [:mdd => MaximumDrawdown()])
    df = DataFrame(ps)
    cols = ["name", "path", "member", "ts_first", "ts_last", "n_periods", "ann_return",
            "ann_volatility", "sharpe", "sharpe_stderr", "sortino", "calmar",
            "max_drawdown", "cvar", "excess_return", "tracking_error", "information_ratio",
            "turnover", "n_eff", "long_exposure", "short_exposure", "gross_exposure",
            "net_exposure", "mdd"]
    @test names(df) == cols
    @test size(df, 1) == 2
    @test df.name == ["a", "b"] && df.n_periods == [60, 30] && df.mdd == ps.risk.mdd
    @test metadata(df, "ppy") == 12 && metadata(df, "rf") == 0.001
    @test metadata(df, "alpha") == 0.05 && metadata(df, "compound") == false
    @test metadata(df, "constant") === ps.constant === PriceRatioRoundOff()
    one = DataFrame(performance_summary(ret))
    @test size(one) == (1, 23)
    @test one.sharpe == [performance_summary(ret).sharpe]
    @test collect(keys(PO.performance_summary_columns())) == Symbol.(cols[1:23])
end

@testset "#1962: the exposures of a book, and an effective number free of its scale" begin
    # The count reads the concentration of the book and not its leverage.
    @test number_effective_assets([1.0, -1.0]) == 2
    @test number_effective_assets([0.5, -0.5]) == 2
    @test number_effective_assets([0.65, 0.65, -0.3]) ≈ 1.6^2 / (2 * 0.65^2 + 0.3^2)
    @test number_effective_assets(3 .* ER_W) ≈ number_effective_assets(ER_W)
    # On weights whose absolute values sum to one, it is the inverse of the HHI.
    @test number_effective_assets(ER_W) ≈ inv(sum(abs2, ER_W))
    # A book with no position holds no asset.
    @test isnan(number_effective_assets(zeros(3)))

    X = ER_X[:, 1:3]
    ls = [0.65, 0.65, -0.3]
    ps = performance_summary(ls, X)
    @test ps.long_exposure ≈ 1.3 && ps.short_exposure ≈ 0.3
    @test ps.gross_exposure ≈ 1.6 && ps.net_exposure ≈ 1.0
    @test ps.n_eff ≈ number_effective_assets(ls)
    # A dollar-neutral book has a net exposure of zero. Issue #1972 removed the integer
    # case: integer weights are outside the domain.
    dn = performance_summary([1.0, -1.0, 0.0], X)
    @test dn.net_exposure == 0 && dn.gross_exposure == 2 && dn.n_eff == 2
    # A long-only book with a budget of one.
    lo = performance_summary(ER_W, ER_X)
    @test lo.long_exposure ≈ 1 && lo.short_exposure == 0
    @test lo.gross_exposure ≈ 1 && lo.net_exposure ≈ 1
    # A weight path takes the mean of each figure over its rows.
    U = [0.6 0.4 0.0; 0.7 0.5 -0.2; 0.5 0.5 0.0; 0.6 0.6 -0.2]
    pu = performance_summary(U, X[1:4, :])
    @test pu.gross_exposure ≈ 1.2 && pu.short_exposure ≈ 0.1 && pu.net_exposure ≈ 1.0
    @test pu.n_eff ≈ mean(number_effective_assets, eachrow(U))
    # Many members give one entry for each member.
    pv = performance_summary([ls, [0.5, -0.5, 0.0]], X)
    @test pv.net_exposure ≈ [1.0, 0.0] && pv.gross_exposure ≈ [1.6, 1.0]
    @test pv.n_eff ≈ [number_effective_assets(ls), 2.0]
    # A multi-period prediction takes the mean over its folds of each figure of the target.
    pred = cross_val_predict(InverseVolatility(), PS_RD, IndexWalkForward(30, 10))
    pp = performance_summary(pred)
    @test pp.gross_exposure ≈ mean(f -> sum(abs, PO.fold_target(f)), pred.pred)
    @test pp.long_exposure ≈ pp.gross_exposure && pp.short_exposure == 0
    one = performance_summary(pred.pred[1])
    @test one.net_exposure ≈ sum(PO.fold_target(pred.pred[1]))
    # A bare series holds no weights.
    pr = performance_summary(vec(X * ls))
    @test all(isnan,
              (pr.long_exposure, pr.short_exposure, pr.gross_exposure, pr.net_exposure))
end

@testset "#2104: the Result checks its values, and the private records of the verb" begin
    ret = [0.01, -0.02, 0.03, 0.005, -0.01, 0.02, -0.005, 0.015]
    one = performance_summary(ret; measures = [:mdd => MaximumDrawdown()])
    many = performance_summary([ret, 2 .* ret]; names = ["a", "b"],
                               measures = [:mdd => MaximumDrawdown()])
    fields(ps) = Dict(f => getfield(ps, f) for f in fieldnames(PerformanceSummaryResult))
    # The keyword constructor takes each field by name and rebuilds the same summary.
    for ps in (one, many)
        kw = PerformanceSummaryResult(; fields(ps)...)
        @test all(f -> isequal(getfield(kw, f), getfield(ps, f)),
                  fieldnames(PerformanceSummaryResult))
    end
    # The keys, the dates, `measures` and `risk` take their defaults.
    bare = PerformanceSummaryResult(;
                                    (k => v
                                     for (k, v) in fields(one)
                                     if !(k in
                                          (:names, :paths, :members, :ts_first, :ts_last,
                                           :measures, :risk)))...)
    @test isnothing(bare.names) && isnothing(bare.ts_first) && bare.risk == (;)
    # A summary of many entries takes `nothing` at each entry of an omitted key or date, the
    # shape that `performance_summary` builds and that the readers index.
    bare2 = PerformanceSummaryResult(;
                                     (k => v
                                      for (k, v) in fields(many)
                                      if !(k in
                                           (:names, :paths, :members, :ts_first, :ts_last)))...)
    @test isequal(bare2.names, [nothing, nothing]) && isequal(bare2.paths, many.paths)
    @test isequal(bare2.ts_last, many.ts_last)
    rebuilt(ps, k, v) = PerformanceSummaryResult(; fields(ps)..., k => v)
    # A key of one entry is any value, such as the vector `id` of a path.
    @test rebuilt(one, :paths, [1, 2]).paths == [1, 2]
    @test_throws DimensionMismatch rebuilt(many, :paths, [1, 2, 3])
    pp = cross_val_predict(InverseVolatility(), PS_RD,
                           CombinatorialCrossValidation(; n_folds = 5, n_test_folds = 2))
    pv = PopulationPredictionResult(;
                                    pred = [MultiPeriodPredictionResult(; pred = p.pred,
                                                                        id = [k, 0],
                                                                        opt = p.opt)
                                            for (k, p) in enumerate(pp.pred)])
    @test performance_summary(pv).paths[1:2] == [[1, 0], [2, 0]]
    # The settings of the call.
    @test_throws DomainError rebuilt(one, :alpha, 1.5)
    @test_throws DomainError rebuilt(one, :ppy, 0)
    @test_throws DomainError rebuilt(one, :rf, Inf)
    @test_throws TypeError rebuilt(one, :constant, nothing)
    @test_throws UndefKeywordError PerformanceSummaryResult(;
                                                            (k => v
                                                             for (k, v) in fields(one)
                                                             if k !== :constant)...)
    # `risk` has the names of `measures`, and `measures` holds risk measures.
    @test_throws ArgumentError rebuilt(one, :risk, (; x = 1.0))
    @test_throws ArgumentError rebuilt(one, :measures, (; mdd = 1.0))
    # Each field of an entry has the shape of `n_periods`.
    @test_throws DimensionMismatch rebuilt(one, :sharpe, [1.0])
    @test_throws r"one value, because the summary has one entry" rebuilt(one, :sharpe,
                                                                         [1.0])
    @test_throws DimensionMismatch rebuilt(many, :sharpe, 1.0)
    @test_throws r"a vector of 2 entries" rebuilt(many, :sharpe, 1.0)
    @test_throws DimensionMismatch rebuilt(many, :names, ["a"])
    @test_throws DimensionMismatch rebuilt(many, :risk, (; mdd = 1.0))
    # No count, deviation, turnover or exposure is negative, and `NaN` passes.
    @test_throws DomainError rebuilt(one, :ann_volatility, -0.1)
    @test_throws DomainError rebuilt(many, :short_exposure, [0.1, -0.1])
    @test isnan(rebuilt(one, :turnover, NaN).turnover)

    # The checked keywords of the call.
    opts = PO.SummaryOptions(; ppy = 12, measures = [:mdd => MaximumDrawdown()])
    @test opts.ppy == 12 && opts.alpha == 0.05 && !opts.compound && opts.rf == 0
    @test keys(opts.measures) == (:mdd,)
    @test opts.constant === PriceRatioRoundOff()
    @test_throws DomainError PO.SummaryOptions(12, 0.05, false, NaN, (;),
                                               PriceRatioRoundOff())
    @test_throws DomainError PO.SummaryOptions(-1, 0.05, false, 0, (;),
                                               PriceRatioRoundOff())
    @test_throws DomainError PO.SummaryOptions(12, 1.1, false, 0, (;), PriceRatioRoundOff())

    # One record for the weight statistics, and its mean over many weight vectors.
    ws = PO.weight_statistics([0.65, 0.65, -0.3])
    @test ws isa PO.WeightStatistics
    @test (ws.long_exposure, ws.short_exposure, ws.gross_exposure, ws.net_exposure) ==
          (1.3, 0.3, 1.6, 1.0)
    mw = PO.mean_weight_statistics([ws, PO.weight_statistics([1.0, 0.0, 0.0])])
    @test mw.n_eff ≈ (ws.n_eff + 1) / 2 && mw.gross_exposure ≈ 1.3
    @test PO.entry_weight_statistics(nothing, NaN) isa PO.WeightStatistics

    # An entry takes the name of its candidate through `rebuild_struct`.
    e = PO.input_entries(nothing, ret)
    @test e isa PO.SummaryEntry && isnothing(e.name)
    @test only(PO.entry_list(e, "a")).name == "a"
    @test only(PO.entry_list(e, "a")).ret === e.ret
end

# Issue #3281: the summary read the drawdown of the cumulative series, which is NaN after a
# return of +Inf.
@testset "The drawdown of a series with an infinite gain" begin
    ret = [-0.02, 0.01, Inf, -0.1, 0.02]
    for compound in (false, true)
        @test isapprox(performance_summary(ret; compound = compound).max_drawdown, -0.1;
                       atol = 1e-15)
    end
end
