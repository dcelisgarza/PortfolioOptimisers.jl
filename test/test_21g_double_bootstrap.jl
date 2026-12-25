#=
The hurdle of a multiple test by the double bootstrap.

The reference is the text of `harveyliu2020`, and not another implementation. `literal_rates`
writes Steps I to IV of its Section I.B on real matrices: it builds each `Y_i` and each of its
resamples, and it computes a mean and a standard deviation for each column. The estimator builds
none of these matrices, so the two agree only when the closed form of the t-statistic is right.
The two read one stream of random numbers.

The first test needs no random number. A sample of four periods has 256 resamples, and the test
lists them all.
=#

# A rule of a constant series that calls each series constant.
struct EveryTrialConstant <: PortfolioOptimisers.AbstractConstantSeriesRule end
function PortfolioOptimisers.is_round_off_spread(::EveryTrialConstant, d::Number, a::Number,
                                                 c::Number, n::Integer)
    return true
end
# The t-statistic of the finite entries, zero where the column has no spread.
function plain_t(x)
    x = filter(!isnan, x)
    return if length(x) < 2 || maximum(x) - minimum(x) <= 1e-12 * maximum(abs, x)
        0.0
    else
        mean(x) / std(x) * sqrt(length(x))
    end
end
# `RFDR`, `RMISS` and `RRATIO` of Section I.B, and the mark of a resample with no miss.
function realised_rates(rejected, is_true)
    fp = count(rejected .& .!is_true)
    tp = count(rejected .& is_true)
    fn = count(.!rejected .& is_true)
    tn = count(.!rejected .& .!is_true)
    return [fp + tp > 0 ? fp / (fp + tp) : 0.0, fn + tn > 0 ? fn / (fn + tn) : 0.0,
            fn > 0 ? fp / fn : 0.0, fn == 0 ? 1.0 : 0.0]
end
function literal_rates(X0, K, hurdles, n_perturb, n_sim, alg, block_size, rng)
    T, N = size(X0)
    draw() = PortfolioOptimisers.bootstrap_indices(alg, rng, T, block_size)
    nanmean(x) = mean(filter(!isnan, x))
    E = zeros(length(hurdles), 4)
    for _ in 1:n_perturb
        is_true = falses(N)
        Y = X0 .- [nanmean(c) for c in eachcol(X0)]'
        if K > 0
            Xi = X0[draw(), :]                                               # Step I
            top = sortperm([plain_t(c) for c in eachcol(Xi)]; rev = true)[1:K]  # Step II
            is_true[top] .= true
            for n in top
                Y[:, n] .+= nanmean(Xi[:, n])
            end
        end
        for _ in 1:n_sim                                                     # Step III
            t = [plain_t(c) for c in eachcol(Y[draw(), :])]
            for (h, hurdle) in enumerate(hurdles)
                E[h, :] .+= realised_rates(t .> hurdle, is_true)
            end
        end
    end
    return E ./ (n_perturb * n_sim)                                          # Step IV
end
rate_matrix(res) = hcat(res.type1, res.type2, res.odds, res.no_miss)
# A target that reads two rates, as a caller can write one.
struct BothHurdleRates <: PortfolioOptimisers.AbstractHurdleTarget
    q::Float64
    odds::Float64
end
function PortfolioOptimisers.meets_target(tgt::BothHurdleRates, type1::Number, ::Number,
                                          odds::Number)
    return type1 <= tgt.q && odds <= tgt.odds
end
# Independent trials of `T` periods, the first `K` of them with a mean of `mu` deviations.
function hurdle_trials(rng, T, N, K, mu)
    X = 0.01 .* randn(rng, T, N)
    X[:, 1:K] .+= 0.01 * mu
    return X
end

# The factors `b` of the t-statistics of 20 resamples, zero where a trial has no spread.
function resample_factors(st)
    N = size(st.Z, 2)
    A, B, C = ntuple(_ -> zeros(eltype(st.Z), N, 20), 3)
    W = zeros(eltype(st.Z), size(st.Z, 1), 20)
    PortfolioOptimisers.draw_resamples!(A, B, C, W, st, DoubleBootstrap(; p0 = 0),
                                        StableRNG(1))
    return B
end

@testset "Double bootstrap: the exact law of four periods" begin
    # In integers and fractions, so that no comparison rounds. No resample has a t-statistic
    # that equals an entry of the grid.
    P = [1 2; -1 1; 3 -2; 2 0]
    hurdles = 0.3:0.5:4.8
    exceeds(x, h) = sum(x) > 0 && 3 * sum(x)^2 > h^2 * (4 * sum(abs2, x) - sum(x)^2) > 0
    exact = zeros(Int, 10)
    for idx in Iterators.product(1:4, 1:4, 1:4, 1:4)
        # Four times the returns less their mean.
        Y = (4 .* P .- sum(P; dims = 1))[collect(idx), :]
        exact .+= [any(c -> exceeds(c, 3 // 10 + k // 2), eachcol(Y)) for k in 0:9]
    end
    @test exact == [166, 134, 92, 92, 36, 28, 28, 28, 20, 8]

    R = 0.01 .* P
    db = DoubleBootstrap(; p0 = 0, target = TypeOneRateTarget(; q = 0.1), hurdles = hurdles,
                         seed = 1)
    res = multiple_testing_hurdle(db, R)
    # Six standard errors of a rate over 1e5 resamples.
    @test maximum(abs, res.type1 .- exact ./ 256) < 0.01
    # 20 of 256 is below 0.1, and 28 of 256 is above it.
    @test res.hurdle == hurdles[9]
    @test isapprox(res.t_stats, [plain_t(c) for c in eachcol(R)]; rtol = 1e-12)
    @test isapprox(res.t_stats, [1.46385, 0.29277]; atol = 1e-5)
    # With no true trial there is no miss.
    @test res.n_true == 0
    @test all(iszero, res.type2)
    @test all(iszero, res.odds)
    @test all(isone, res.no_miss)
end

@testset "Double bootstrap: the steps of the source on real matrices" begin
    hurdles = 0.33:0.4:4.4
    X = hurdle_trials(StableRNG(42), 40, 12, 3, 0.6)
    G = copy(X)
    G[1:15, 2] .= NaN
    G[[3, 17, 29], 5] .= NaN
    G[1:34, 9] .= NaN
    for data in (X, G), K in (0, 2),
        (alg, block_size) in
        ((StationaryBootstrap(), 1), (StationaryBootstrap(), 4), (CircularBootstrap(), 3),
         (MovingBootstrap(), 4))

        db = DoubleBootstrap(; p0 = iszero(K) ? 0 : CountOf(K), hurdles = hurdles,
                             n_perturb = 4, n_sim = 90, bootstrap = alg,
                             block_size = block_size, rng = StableRNG(7))
        res = multiple_testing_hurdle(db, data)
        ref = literal_rates(data, K, hurdles, 4, 90, alg, block_size, StableRNG(7))
        @test res.n_true == K
        @test isapprox(rate_matrix(res), ref; atol = 1e-12)
        # The case reads every rate, and not a matrix of zeros.
        @test maximum(res.type1) > 0
        @test iszero(K) || all(x -> maximum(x) > 0, (res.type2, res.odds))
    end
    # Whole resamples of three periods have no spread, and they reject no trial.
    S = [0.01 0.02 -0.01; -0.01 0.01 0.03; 0.03 -0.02 0.02]
    db = DoubleBootstrap(; p0 = 0, hurdles = hurdles, n_perturb = 2, n_sim = 200,
                         rng = StableRNG(3))
    @test isapprox(rate_matrix(multiple_testing_hurdle(db, S)),
                   literal_rates(S, 0, hurdles, 2, 200, StationaryBootstrap(), 1,
                                 StableRNG(3)); atol = 1e-12)
    st = PortfolioOptimisers.StandardisedTrials(S, 0; constant = PriceRatioRoundOff())
    A, B, C, W = zeros(3, 200), zeros(3, 200), zeros(3, 200), zeros(3, 200)
    PortfolioOptimisers.draw_resamples!(A, B, C, W, st, db, StableRNG(3))
    @test any(w -> maximum(w) == 3, eachcol(W))
    @test all(all(iszero, B[:, j]) for j in 1:200 if maximum(W[:, j]) == 3)
end

@testset "Double bootstrap: the hurdle is a quantile of the largest t-statistic" begin
    X = hurdle_trials(StableRNG(11), 240, 30, 0, 0.0)
    db = DoubleBootstrap(; p0 = 0, n_perturb = 1, n_sim = 4_000, rng = StableRNG(5))
    res = multiple_testing_hurdle(db, X)
    rng = StableRNG(5)
    Y = X .- mean(X; dims = 1)
    top = map(1:4_000) do _
        idx = PortfolioOptimisers.bootstrap_indices(StationaryBootstrap(), rng, 240, 1)
        return maximum(plain_t, eachcol(view(Y, idx, :)))
    end
    @test isapprox(res.type1, [mean(top .> h) for h in res.hurdles]; atol = 1e-12)
    # The least entry of the grid at or above the quantile at 95 %.
    k = findfirst(==(res.hurdle), res.hurdles)
    @test 1 < k < length(res.hurdles)
    @test mean(top .<= res.hurdles[k]) >= 0.95 > mean(top .<= res.hurdles[k - 1])
end

@testset "Double bootstrap: the belief" begin
    X = hurdle_trials(StableRNG(21), 120, 20, 5, 0.5)
    run(p0; R = X, kwargs...) = multiple_testing_hurdle(DoubleBootstrap(; p0 = p0,
                                                                        n_perturb = 10,
                                                                        n_sim = 100,
                                                                        rng = StableRNG(9),
                                                                        kwargs...), R)
    a, b = run(0.1), run(CountOf(2))
    @test a.n_true == b.n_true == 2
    @test rate_matrix(a) == rate_matrix(b)
    @test run(2).n_true == 2
    # 0.125 of 20 is an exact half. It rounds up unless the fraction states a mode.
    @test run(0.125).n_true == 3
    @test run(FractionOf(0.125; rounding = RoundDown)).n_true == 2
    # Zero stays the number it is, in each type.
    @test DoubleBootstrap(; p0 = 0).p0 === 0
    @test DoubleBootstrap(; p0 = 0.0).p0 === 0.0
    # More true trials make a discovery less likely to be false.
    @test run(0).hurdle > run(5).hurdle

    # A constant trial and a short one are not tested, and they move no other number.
    short = fill(NaN, 120)
    short[1:2] .= [0.01, 0.02]
    c = run(CountOf(2); R = hcat(X[:, 1:7], fill(0.001, 120), short, X[:, 8:end]))
    @test isnan(c.t_stats[8]) && isnan(c.t_stats[9])
    @test isapprox(c.t_stats[[1:7; 10:22]], b.t_stats; rtol = 1e-12)
    @test rate_matrix(c) == rate_matrix(b)
    @test isequal(c.hurdle, b.hurdle)
    # A fraction is a part of the tested trials: 0.12 of 22 would be 3.
    @test run(0.12; R = hcat(X, fill(0.001, 120), short)).n_true == 2
end

@testset "Double bootstrap: the search and the targets" begin
    hs = [1.0, 2.0, 3.0, 4.0]
    z = zeros(4)
    odds = [0.1, 0.9, 0.5, 0.1]
    least(tgt; t1 = z, t2 = z, od = z) = PortfolioOptimisers.least_hurdle(tgt, hs, t1, t2,
                                                                          od)
    # The first hurdle is below the level too, and the search does not accept it.
    @test least(OddsRatioTarget(; odds = 0.2); od = odds) == 4
    @test least(OddsRatioTarget(; odds = 0.6); od = odds) == 3
    @test least(OddsRatioTarget(; odds = 1); od = odds) == 1
    @test isnan(least(OddsRatioTarget(; odds = 0.05); od = odds))
    # The level itself is permitted.
    @test least(TypeOneRateTarget(; q = 0.25); t1 = [0.5, 0.25, 0.1, 0.0]) == 2
    @test PortfolioOptimisers.meets_target(TypeOneRateTarget(; q = 0.05), 0.04, 1, 9)
    @test !PortfolioOptimisers.meets_target(OddsRatioTarget(; odds = 0.2), 0, 0, 0.3)

    X = hurdle_trials(StableRNG(31), 120, 20, 5, 0.3)
    run(tgt) = multiple_testing_hurdle(DoubleBootstrap(; p0 = 0.25, target = tgt,
                                                       hurdles = 0.5:0.25:6, n_perturb = 10,
                                                       n_sim = 100, rng = StableRNG(9)), X)
    a, b = run(TypeOneRateTarget()), run(OddsRatioTarget(; odds = 1 / 5))
    @test rate_matrix(a) == rate_matrix(b)
    ka, kb = findfirst(==(a.hurdle), a.hurdles), findfirst(==(b.hurdle), b.hurdles)
    @test all(<=(0.05), a.type1[ka:end]) && a.type1[ka - 1] > 0.05
    @test all(<=(0.2), b.odds[kb:end]) && b.odds[kb - 1] > 0.2
    # A target of the caller reads the three rates.
    c = run(BothHurdleRates(0.05, 0.2))
    @test c.hurdle == max(a.hurdle, b.hurdle)
    # No hurdle of the grid meets the level, and the comparison selects no trial.
    d = multiple_testing_hurdle(DoubleBootstrap(; p0 = 0, hurdles = [0.5, 1.0],
                                                n_perturb = 1, n_sim = 100, seed = 1), X)
    @test isnan(d.hurdle)
    @test isempty(findall(d.t_stats .> d.hurdle))
end

@testset "Double bootstrap: scale, risk-free rate, seed and number types" begin
    X = hurdle_trials(StableRNG(41), 60, 10, 2, 0.6)
    run(R; rf = 0, kw...) = multiple_testing_hurdle(DoubleBootstrap(; p0 = 0.2,
                                                                    hurdles = 0.33:0.5:5,
                                                                    n_perturb = 5,
                                                                    n_sim = 100, kw...), R;
                                                    rf = rf)
    base = run(X; rng = StableRNG(1))
    for other in (run(1e-4 .* X; rng = StableRNG(1)),
                  run(X .+ 0.002; rf = 0.002, rng = StableRNG(1)))
        @test isapprox(rate_matrix(other), rate_matrix(base); atol = 1e-12)
        @test isequal(other.hurdle, base.hurdle)
        @test isapprox(other.t_stats, base.t_stats; rtol = 1e-8)
    end
    # A seed gives one result, and the generator of the caller does not move.
    rng = StableRNG(2)
    @test rate_matrix(run(X; rng = rng, seed = 3)) ==
          rate_matrix(run(X; rng = rng, seed = 3))
    @test rng == StableRNG(2)
    @test rate_matrix(run(X; rng = rng)) != rate_matrix(run(X; rng = rng))

    f = run(Float32.(X); hurdles = 0.33f0:0.5f0:5.0f0, rng = StableRNG(1))
    @test eltype(f.t_stats) === Float32
    @test f.hurdle isa Float32
    @test isapprox(rate_matrix(f), rate_matrix(base); atol = 0.01)
    g = multiple_testing_hurdle(DoubleBootstrap(; p0 = 0.2, hurdles = 0.33:0.5:5,
                                                n_perturb = 2, n_sim = 50,
                                                rng = StableRNG(1)), big.(X))
    @test eltype(g.t_stats) === BigFloat
    @test isapprox(rate_matrix(g),
                   rate_matrix(multiple_testing_hurdle(DoubleBootstrap(; p0 = 0.2,
                                                                       hurdles = 0.33:0.5:5,
                                                                       n_perturb = 2,
                                                                       n_sim = 50,
                                                                       rng = StableRNG(1)),
                                                       X)); atol = 1e-12)
end

@testset "Double bootstrap: a block raises the hurdle of dependent returns" begin
    rng = StableRNG(51)
    X = zeros(400, 40)
    X[1, :] .= randn(rng, 40)
    for t in 2:400
        X[t, :] .= 0.3 .* X[t - 1, :] .+ randn(rng, 40)
    end
    run(block_size) = multiple_testing_hurdle(DoubleBootstrap(; p0 = 0, n_perturb = 1,
                                                              n_sim = 2_000,
                                                              block_size = block_size,
                                                              rng = StableRNG(1)), X).hurdle
    @test run(10) >= run(1) + 0.5
end

@testset "Double bootstrap: returns that are constant to round-off" begin
    lo, hi = 0.3 / 1000, (0.1 + 0.2) / 1000
    @test hi > lo
    X = hurdle_trials(StableRNG(71), 40, 6, 1, 0.8)
    flat = [isodd(t) ? lo : hi for t in 1:40]
    run(R) = multiple_testing_hurdle(DoubleBootstrap(; p0 = CountOf(1), n_perturb = 3,
                                                     n_sim = 50, rng = StableRNG(1)), R)
    a, b = run(X), run(hcat(X[:, 1:3], flat, X[:, 4:6]))
    # The computed standard deviation of the column is positive, and its spread is round-off.
    @test std(flat) > 0
    @test isnan(b.t_stats[4])
    @test isapprox(b.t_stats[[1:3; 5:7]], a.t_stats; rtol = 1e-12)
    @test rate_matrix(a) == rate_matrix(b)
    # The type of the risk-free rate does not change the round-off of the returns.
    flat32 = [isodd(t) ? 3.0f-4 : nextfloat(3.0f-4) for t in 1:40]
    R32 = hcat(Float32.(X), flat32)
    for rf in (0, 0.0f0, 0.0, 1e-5)
        db = DoubleBootstrap(; p0 = 0, n_perturb = 1, n_sim = 10, rng = StableRNG(1))
        t = multiple_testing_hurdle(db, R32; rf = rf).t_stats
        @test isnan(t[7]) && !any(isnan, t[1:6])
    end

    # A trial with one return away from the others is tested. A resample that does not draw
    # this return holds values one unit in the last place apart, and it has no spread.
    one_off = [isodd(t) ? 1.0 : nextfloat(1.0) for t in 1:40]
    one_off[7] = 1 - 1e-9
    st = PortfolioOptimisers.StandardisedTrials(hcat(X[:, 1], one_off), 0;
                                                constant = PriceRatioRoundOff())
    @test size(st.Z, 2) == 2
    A, B, C, W = zeros(2, 200), zeros(2, 200), zeros(2, 200), zeros(40, 200)
    PortfolioOptimisers.draw_resamples!(A, B, C, W, st, DoubleBootstrap(; p0 = 0),
                                        StableRNG(1))
    absent = findall(iszero, W[7, :])
    @test 0 < length(absent) < 200
    @test all(iszero, B[2, absent])
    @test all(>(0), B[2, setdiff(1:200, absent)])
    @test all(>(0), B[1, :])

    # Cash whose returns come from its prices has the round-off of a price ratio. The trial is
    # not tested, and it is no discovery. A trial that leaves cash for two periods, with a gain
    # and a loss of one size, is tested. A resample without these periods has no spread.
    for T in (Float64, Float32)
        p = T.(100 .* (1 + big(1e-4)) .^ (0:40))
        cash = p[2:end] ./ p[1:(end - 1)] .- 1
        @test std(cash) > 40 * eps(T) * maximum(abs, cash)
        c = run(hcat(T.(X[:, 1:3]), cash, T.(X[:, 4:6])))
        @test isnan(c.t_stats[4])
        @test isequal(c.t_stats[[1:3; 5:7]], run(T.(X)).t_stats)
        trade = copy(cash)
        trade[7] += T(0.01)
        trade[23] -= T(0.01)
        st = PortfolioOptimisers.StandardisedTrials(hcat(T.(X[:, 1]), trade), 0;
                                                    constant = PriceRatioRoundOff())
        @test size(st.Z, 2) == 2
        A, B, C = ntuple(_ -> zeros(T, 2, 200), 3)
        W = zeros(T, 40, 200)
        PortfolioOptimisers.draw_resamples!(A, B, C, W, st, DoubleBootstrap(; p0 = 0),
                                            StableRNG(1))
        absent = findall(iszero, W[7, :] .+ W[23, :])
        @test 0 < length(absent) < 200
        @test all(iszero, B[2, absent])
        @test all(>(0), B[2, setdiff(1:200, absent)])
        @test all(>(0), B[1, :])
        # The rule is the caller's. A book that multiplies two cash accounts is constant under
        # the rule that grows with the number of entries alone.
        q = T.(100 .* (1 + big(2e-4)) .^ (0:40))
        h = T(11) .* cash .- T(10) .* (q[2:end] ./ q[1:(end - 1)] .- 1)
        function trade_t(rule)
            db = DoubleBootstrap(; p0 = 0, n_perturb = 1, n_sim = 10, constant = rule,
                                 rng = StableRNG(1))
            return multiple_testing_hurdle(db, hcat(T.(X), h)).t_stats[7]
        end
        @test isfinite(trade_t(PriceRatioRoundOff()))
        @test isnan(trade_t(EntryCountRoundOff()))
    end

    # A long `Float32` trial with one large return keeps its spread in every resample. The
    # round-off of an entry does not grow with the number of periods.
    T = 100_000
    long = randn(StableRNG(72), Float32, T, 1) ./ 1000
    long[7] = 0.1f0
    st = PortfolioOptimisers.StandardisedTrials(long, 0; constant = PriceRatioRoundOff())
    @test eltype(st.Z) === Float32
    @test all(>(0), resample_factors(st))

    # At 504 periods the worst-case bound of the rounding error of a `Float16` variance is
    # twice the variance. Returns with a spread keep it, and constant returns have none.
    short_type = Float16.(randn(StableRNG(73), 1500, 3))
    st = PortfolioOptimisers.StandardisedTrials(short_type[1:504, :], 0;
                                                constant = PriceRatioRoundOff())
    @test eltype(st.Z) === Float16
    @test all(>(0), resample_factors(st))
    Z = repeat(Float16.(0.1:0.1:0.9)', 504)
    none = zeros(Float16, 9)
    st = PortfolioOptimisers.StandardisedTrials(Z, abs2.(Z), nothing, none, none, none)
    @test all(iszero, resample_factors(st))
    # At 1500 periods the bound of the error of a mean is above the largest return.
    db = DoubleBootstrap(; p0 = 0, n_perturb = 1, n_sim = 400, rng = StableRNG(1))
    res = multiple_testing_hurdle(db, short_type)
    @test !any(isnan, res.t_stats)
    @test res.hurdle > 1.5
    # `Float16` holds each count up to 2048, which is `2 / eps(Float16)`.
    @test_throws DomainError multiple_testing_hurdle(db,
                                                     Float16.(randn(StableRNG(73), 2048, 3)))
end

@testset "Double bootstrap: the batches of resamples" begin
    PO = PortfolioOptimisers
    # The verb draws 600 resamples in batches of 256, 256 and 88. Here they are one batch.
    X = hurdle_trials(StableRNG(81), 700, 3, 0, 0.0)
    db = DoubleBootstrap(; p0 = 0, hurdles = 0.33:0.4:4.4, n_perturb = 1, n_sim = 600,
                         rng = StableRNG(1))
    st = PO.StandardisedTrials(X, 0; constant = PriceRatioRoundOff())
    A, B, C, W = zeros(3, 600), zeros(3, 600), zeros(3, 600), zeros(700, 600)
    PO.draw_resamples!(A, B, C, W, st, db, StableRNG(1))
    res = multiple_testing_hurdle(db, X)
    top = vec(maximum(A .* B; dims = 1))
    @test isapprox(res.type1, [mean(top .> h) for h in res.hurdles]; atol = 1e-12)

    # The counts of a batch take `8T * 256` bytes, and not `8T * n_sim`. The indices of the
    # resamples take `8T * n_sim` bytes in total.
    T = 20_000
    L = hurdle_trials(StableRNG(82), T, 2, 0, 0.0)
    long = DoubleBootstrap(; p0 = 0, n_perturb = 1, n_sim = 1_000, rng = StableRNG(1))
    multiple_testing_hurdle(long, L)
    @test (@allocated multiple_testing_hurdle(long, L)) < 8 * T * (1_000 + 400)
end

@testset "Double bootstrap: several short trials raise the hurdle" begin
    X = hurdle_trials(StableRNG(91), 250, 60, 0, 0.0)
    G = copy(X)
    G[9:end, 1:12] .= NaN
    run(R) = multiple_testing_hurdle(DoubleBootstrap(; p0 = 0, hurdles = 1.5:0.1:12,
                                                     n_perturb = 1, n_sim = 4_000,
                                                     rng = StableRNG(1)), R).hurdle
    @test run(G) > run(X) + 1
end

@testset "Double bootstrap: refusals" begin
    PO = PortfolioOptimisers
    @test_throws DomainError TypeOneRateTarget(; q = 0)
    @test_throws DomainError TypeOneRateTarget(; q = 1.0)
    @test_throws DomainError OddsRatioTarget(; odds = 0.0)
    @test_throws DomainError OddsRatioTarget(; odds = Inf)
    @test_throws UndefKeywordError OddsRatioTarget()
    @test_throws UndefKeywordError DoubleBootstrap()
    # A plain one is a count or the whole set, and the library does not guess.
    @test_throws DomainError DoubleBootstrap(; p0 = 1.0)
    @test_throws DomainError DoubleBootstrap(; p0 = -0.1)
    @test_throws DomainError DoubleBootstrap(; p0 = NaN)
    for p0 in (0, 0.0)
        @test_throws PO.ConflictingArgumentError DoubleBootstrap(; p0 = p0,
                                                                 target = OddsRatioTarget(;
                                                                                          odds = 1))
    end
    @test_throws PO.IsEmptyError DoubleBootstrap(; p0 = 0, hurdles = Float64[])
    @test_throws DomainError DoubleBootstrap(; p0 = 0, hurdles = [1.0, Inf])
    # A resample with no spread of a trial has a t-statistic of zero, which must reject nothing.
    @test_throws DomainError DoubleBootstrap(; p0 = 0, hurdles = [-0.5, 0.5])
    @test DoubleBootstrap(; p0 = 0, hurdles = [0, 1]).hurdles == [0, 1]
    @test_throws ArgumentError DoubleBootstrap(; p0 = 0, hurdles = [2.0, 1.0])
    @test_throws ArgumentError DoubleBootstrap(; p0 = 0, hurdles = [1.0, 1.0])
    @test_throws DomainError DoubleBootstrap(; p0 = 0, n_perturb = 0)
    @test_throws DomainError DoubleBootstrap(; p0 = 0, n_sim = 0)
    @test_throws DomainError DoubleBootstrap(; p0 = 0, block_size = 0)
    # The product of the counts meets the cap, also when it overflows an `Int`.
    @test_throws DomainError DoubleBootstrap(; p0 = 0, n_perturb = 2_000, n_sim = 1_000)
    @test_throws DomainError DoubleBootstrap(; p0 = 0, n_perturb = 2^40, n_sim = 2^40)

    X = hurdle_trials(StableRNG(61), 30, 6, 1, 0.5)
    db = DoubleBootstrap(; p0 = CountOf(1), n_perturb = 2, n_sim = 10, seed = 1)
    @test multiple_testing_hurdle(db, X) isa DoubleBootstrapResult
    # The rule of a constant series is a field of the estimator, and the call has no other.
    @test db.constant === PriceRatioRoundOff()
    every = DoubleBootstrap(; p0 = 0, n_perturb = 1, n_sim = 10,
                            constant = EveryTrialConstant())
    @test_throws PO.IsEmptyError multiple_testing_hurdle(every, X)
    @test_throws MethodError multiple_testing_hurdle(db, X; constant = PriceRatioRoundOff())
    @test_throws PO.IsNonFiniteError multiple_testing_hurdle(db, [X; fill(Inf, 1, 6)])
    @test_throws PO.IsNonFiniteError multiple_testing_hurdle(db, X; rf = NaN)
    @test_throws PO.IsEmptyError multiple_testing_hurdle(db, fill(0.01, 30, 6))
    @test_throws PO.IsEmptyError multiple_testing_hurdle(db, X[1:2, :])
    run(p0, R = X) = multiple_testing_hurdle(DoubleBootstrap(; p0 = p0, n_perturb = 2,
                                                             n_sim = 10, seed = 1), R)
    # No trial, every trial, and more than every trial.
    @test_throws DomainError run(0.01)
    @test_throws DomainError run(CountOf(6))
    @test_throws DomainError run(FractionOf(1.0))
    @test_throws DomainError run(CountOf(7))
    # The second trial has a mean far below zero in every resample.
    @test_throws DomainError run(CountOf(2), hcat(X[:, 1], X[:, 2] .- 1, X[:, 3] .- 1))
    # A resample of one block is a copy or a rotation of the sample.
    for alg in (StationaryBootstrap(), CircularBootstrap(), MovingBootstrap())
        blocks(block_size) = multiple_testing_hurdle(DoubleBootstrap(; p0 = 0,
                                                                     n_perturb = 1,
                                                                     n_sim = 10,
                                                                     bootstrap = alg,
                                                                     block_size = block_size,
                                                                     seed = 1), X)
        @test_throws DomainError blocks(30)
        @test_throws DomainError blocks(31)
        @test blocks(29) isa DoubleBootstrapResult
    end
    @test_throws DimensionMismatch DoubleBootstrapResult(; hurdle = 1.0, hurdles = [1.0],
                                                         type1 = [0.1], type2 = [0.1],
                                                         odds = [0.1, 0.2], no_miss = [0.0],
                                                         t_stats = [2.0], n_true = 0)
end
