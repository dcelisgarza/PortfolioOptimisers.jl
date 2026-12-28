#=
The variance of an exponentially weighted estimator before its warm-up mask (#3006), from the same
state and the same pass as the published one.
=#
@testset "The variance before the warm-up mask" begin
    PO = PortfolioOptimisers
    rng = StableRNG(3006)
    T, N = 90, 5
    X = 0.01 * randn(rng, T, N)
    X[1:70, 2] .= NaN
    X[rand(rng, 1:T, 9), 3] .= NaN
    A = trues(T, N)
    A[1:60, 4] .= false
    A[40:45, 1] .= false
    E = trues(T, N)
    E[:, 5] .= false
    ves = (ExpWeightedVariance(; decay = 0.95, min_obs = 25),
           ExpWeightedVariance(; decay = 0.95, min_obs = 25, centring = PreCentred()),
           RegimeAdjustedExpWeightedVariance(; decay = 0.95, min_obs = 25,
                                             regime_min_obs = 5),
           RegimeAdjustedExpWeightedVariance(; decay = 0.95, min_obs = 25, hac_lags = 2))
    for ve in ves, am in (nothing, A)
        kw = (; estimation_mask = E, active_mask = am)
        val, pre = PO.warmup_variance_series(ve, X; kw...)
        # The published series does not move, and the other one agrees with it where it is not
        # `NaN`.
        @test isequal(val, PO.variance_series(ve, X; kw...))
        k = isfinite.(val)
        @test pre[k] == val[k]
        # It is `NaN` where an asset is inactive or has no term, and nowhere else.
        lag = PO.centring_lag(ve.centring)
        for i in 1:N, t in 1:T
            s = isnothing(am) ? 0 : something(findlast(!, view(A, 1:t, i)), 0)
            n = count(isfinite, view(X, (s + 1):t, i))
            @test isnan(pre[t, i]) == (n <= lag)
        end
        vt, pt = PO.warmup_variance_series(ve, collect(X'); dims = 2,
                                           estimation_mask = collect(E'),
                                           active_mask = if isnothing(am)
                                               nothing
                                           else
                                               collect(A')
                                           end)
        @test isequal(vt, collect(val')) && isequal(pt, collect(pre'))
        # The state gives the last row, after one block and after two.
        ma(r) = isnothing(am) ? nothing : A[r, :]
        for cut in ((1:T,), (1:80, 81:T))
            st = foldl((e, r) -> partial_fit!(e, X[r, :]; estimation_mask = E[r, :],
                                              active_mask = ma(r)), cut; init = ve)
            @test isequal(PO.warmup_variance(st), pre[T:T, :])
            @test isequal(var(st), val[T:T, :])
        end
    end
    # A plain recursion does not read `min_obs`, so a fit with `min_obs = 1` gives the same
    # number. The regime statistic reads it, so there the fit differs.
    ve, rv = ves[1], ves[3]
    @test isequal(PO.warmup_variance_series(ve, X)[2],
                  PO.variance_series(ExpWeightedVariance(; decay = 0.95, min_obs = 1), X))
    r1 = PO.variance_series(RegimeAdjustedExpWeightedVariance(; decay = 0.95, min_obs = 1,
                                                              regime_min_obs = 5), X)
    @test !isapprox(PO.warmup_variance_series(rv, X)[2][T, 1], r1[T, 1]; rtol = 1e-6)
    # A direct value of a row of the warm-up. The regime multiplier is one number for all the
    # assets, so the ready asset 1 gives it, and asset 2 has 20 of the 25 observations.
    pv = RegimeAdjustedExpWeightedVariance(; decay = 0.95, min_obs = 25, regime_min_obs = 5,
                                           centring = PreCentred())
    val, pre = PO.warmup_variance_series(pv, X)
    function raw(i)
        x = filter(isfinite, X[:, i])
        u = 0.95 .^ (length(x) .- eachindex(x))
        return sum(u .* x .^ 2) / sum(u)
    end
    m = val[T, 1] / raw(1)
    @test isnan(val[T, 2]) && !isapprox(m, 1; rtol = 1e-6)
    @test pre[T, 2] ≈ m * raw(2) rtol = 1e-10
    # Any other estimator gives the published variance, and an estimator with no state refuses.
    Y = 0.01 * randn(rng, 40, 3)
    val, pre = PO.warmup_variance_series(SimpleVariance(), Y)
    @test val === pre && isequal(val, PO.variance_series(SimpleVariance(), Y))
    sv = partial_fit!(SimpleVariance(), Y)
    @test PO.warmup_variance(sv) == var(sv)
    @test_throws ArgumentError PO.warmup_variance(ExpWeightedVariance())
    @test_throws ArgumentError PO.warmup_variance(RegimeAdjustedExpWeightedVariance())
end
