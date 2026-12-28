const PO = PortfolioOptimisers

# The sweep of `src/05_Moments/32_CrossSectionalFactorModel/02_CrossSectionalWeights.jl`.
# Each testset states one formula of the file with an oracle that the library does not share:
# the three equations of `BlendedInverseVarianceWeights` written out per observation over the
# sets that its `Where:` list names, with the expanding sample variance of `Statistics`.
# `test_08j_base_regression.jl` holds the refusals, the infinite variances and the timing of
# the lag, so this file does not repeat them.

const CSWS_EPS, CSWS_MCAP, CSWS_MASK = let rng = StableRNG(698)
    T, N = 9, 41
    eps = randn(rng, T, N) .* exp.(randn(rng, 1, N))
    mcap = exp.(10 .+ 2 .* randn(rng, T, N))
    mask = rand(rng, T, N) .> 0.15
    # One eligible pair with a zero capitalisation, which leaves the estimation universe.
    mcap[5, findfirst(mask[5, :])] = 0.0
    eps, mcap, mask
end

# The second-pass weights of the `# Mathematical definition`. `M` is the eligible set of the
# observation, `V` the eligible assets with a variance estimate, and `E` the assets of `V`
# with a positive capitalisation weight. The sample variance needs two residuals, so `V` is
# empty before the third observation.
function csws_oracle(eps, mcap, mask, p, lambda, ratio, wins)
    T, N = size(eps)
    W = zeros(T, N)
    for t in 1:T
        M = findall(mask[t, :])
        if isempty(M)
            continue
        end
        g = [mcap[t, i]^p for i in M]
        g ./= sum(g)
        V = t >= 3 ? M : Int[]
        E = [i for i in V if mcap[t, i]^p > 0]
        u = if isempty(E)
            g
        else
            iv = [inv(var(eps[1:(t - 1), i])) for i in V]
            lo, hi = quantile([inv(var(eps[1:(t - 1), i])) for i in E], collect(wins))
            c = clamp.(iv, lo, hi)
            uv = min.(c, ratio * median(c))
            uu = zeros(length(M))
            uu[indexin(V, M)] = uv ./ sum(uv)
            uu
        end
        W[t, M] = lambda .* u .+ (1 - lambda) .* g
    end
    return W
end

@testset "Cross-sectional weights sweep" begin
    @testset "The blend states its three equations" begin
        cases = [(0.5, 0.6, 20.0, (0.025, 0.975)), (0.5, 1.0, 1.5, (0.1, 0.9)),
                 (0.0, 0.3, 3.0, (0.0, 1.0)), (1.0, 0.8, 2.0, (0.2, 0.7))]
        for (p, lambda, ratio, wins) in cases
            alg = BlendedInverseVarianceWeights(; p = p, lambda = lambda, ratio = ratio,
                                                wins = wins)
            W0 = PO.cs_weights_initial(alg, CSWS_MCAP, CSWS_MASK)
            W1 = PO.cs_weights_refine(alg, W0, CSWS_EPS, SimpleVariance(), CSWS_MASK)
            @test isapprox(W1,
                           csws_oracle(CSWS_EPS, CSWS_MCAP, CSWS_MASK, p, lambda, ratio,
                                       wins); rtol = 1e-12)
            # A single zero capitalisation leaves the row finite, and both components sum to
            # one, so every row of eligible weights does too.
            @test all(isfinite, W1)
            @test all(W1[.!CSWS_MASK] .== 0)
            @test all(t -> sum(W1[t, :]) ≈ 1, axes(W1, 1))
        end
        # The two bounds bind on this panel, so the oracle reads them.
        tight = csws_oracle(CSWS_EPS, CSWS_MCAP, CSWS_MASK, 0.5, 1.0, 1.5, (0.1, 0.9))
        loose = csws_oracle(CSWS_EPS, CSWS_MCAP, CSWS_MASK, 0.5, 1.0, 1e9, (0.0, 1.0))
        @test !isapprox(tight[3:end, :], loose[3:end, :]; rtol = 1e-3)
        # An observation with no variance estimate takes the capitalisation weights alone.
        alg = BlendedInverseVarianceWeights(; lambda = 1.0)
        W0 = PO.cs_weights_initial(alg, CSWS_MCAP, CSWS_MASK)
        W1 = PO.cs_weights_refine(alg, W0, CSWS_EPS, SimpleVariance(), CSWS_MASK)
        @test W1[1:2, :] ≈ W0[1:2, :] ./ sum(W0[1:2, :]; dims = 2)
    end

    @testset "An asset alone in its level takes its capitalisation weight (#3128, #3165)" begin
        # Asset 7 has a mark from observation 4, so it takes its capitalisation weight from row 4
        # on, whatever the scale of its first three residuals. The other assets have the weights
        # of the panel without it, on the rest of the total.
        T, N = size(CSWS_EPS)
        i, o = 7, setdiff(1:N, 7)
        mask = copy(CSWS_MASK)
        mask[:, i] .= true
        h1 = falses(T, N)
        h1[4:T, i] .= true
        refine(alg, W0, eps, ve, m; kw...) = PO.cs_weights_refine(alg, W0, eps, ve, m;
                                                                  kw...)
        share(W0) = W0 ./ sum(W0; dims = 2)
        sv = SimpleVariance(; cvg = CoveragePolicy())
        for lambda in (0.3, 0.5, 1.0), s in (0.0, 1e-5, 1e-3, 1e-1)
            alg = BlendedInverseVarianceWeights(; lambda = lambda)
            eps = copy(CSWS_EPS)
            eps[1:3, i] = s .* [1, -1, 2]
            eps[4:T, i] .= 0
            W0 = PO.cs_weights_initial(alg, CSWS_MCAP, mask)
            W1 = refine(alg, W0, eps, sv, mask; h1 = h1)
            Wo = refine(alg, W0[:, o], eps[:, o], sv, mask[:, o])
            g = share(W0)[4:T, i]
            @test W1[4:T, o] ≈ (1 .- g) .* Wo[4:T, :] rtol = 1e-13
            @test W1[4:T, i] ≈ g rtol = 1e-13
            @test all(isapprox(1; rtol = 1e-13), sum(W1; dims = 2))
            plain = refine(alg, W0, eps, sv, mask)
            @test W1[1:3, :] == plain[1:3, :]
            # Without the mask the other assets lose weight to the asset.
            @test !isapprox(plain[4:T, o], (1 .- g) .* Wo[4:T, :]; rtol = 1e-3)
            # A plain estimator reads no gap. The refusal names the asset and the cure.
            @test_throws "asset 7 is alone in a level of a factor at observation 4" refine(alg,
                                                                                           W0,
                                                                                           eps,
                                                                                           SimpleVariance(),
                                                                                           mask;
                                                                                           h1 = h1)
            @test_throws PO.IsNonFiniteError refine(alg, W0, eps, SimpleVariance(), mask;
                                                    h1 = h1)
            @test refine(alg, W0, eps, SimpleVariance(), mask; h1 = falses(T, N)) ==
                  refine(alg, W0, eps, SimpleVariance(), mask)
        end
        # A blend coefficient of zero gives the capitalisation weights, with a mark too.
        alg = BlendedInverseVarianceWeights(; lambda = 0.0)
        W0 = PO.cs_weights_initial(alg, CSWS_MCAP, mask)
        @test refine(alg, W0, CSWS_EPS, sv, mask; h1 = h1) ≈ share(W0) rtol = 1e-13
        # After the marks the variance is that of the residuals with the gaps written by hand.
        alg = BlendedInverseVarianceWeights(; lambda = 0.5)
        ve = ExpWeightedVariance(; decay = 0.9, min_obs = 2)
        eps = copy(CSWS_EPS)
        eps[4:5, i] .= 0
        eps[6:7, i] .= NaN
        h1 = falses(T, N)
        h1[4:5, i] .= true
        gaps = copy(eps)
        gaps[4:5, i] .= NaN
        W0 = PO.cs_weights_initial(alg, CSWS_MCAP, mask)
        W1 = refine(alg, W0, eps, ve, mask; h1 = h1)
        Wo = refine(alg, W0[:, o], eps[:, o], ve, mask[:, o])
        plain = refine(alg, W0, eps, ve, mask)
        byhand = refine(alg, W0, gaps, ve, mask)
        rest = [1:3; 6:T]
        @test W1[rest, :] == byhand[rest, :]
        @test W1[4:5, o] ≈ (1 .- share(W0)[4:5, i]) .* Wo[4:5, :] rtol = 1e-13
        @test W1[4:5, i] ≈ share(W0)[4:5, i] rtol = 1e-14
        @test plain[9, i] > W1[9, i]
        # An observation where each variance states nothing takes the capitalisation weights.
        W1 = refine(alg, W0, zeros(T, N), ve, mask; h1 = trues(T, N))
        @test W1 ≈ share(W0) rtol = 1e-14
        # A mask with no mark keeps every bit.
        @test refine(alg, W0, eps, ve, mask; h1 = falses(T, N)) == plain
        # An asset that was alone before the block has a mark at each row with no variance
        # before it. The last row is the history, which a finite variance does not end.
        m0 = [true, true]
        lagged(h1, V, m, v0 = nothing, am = nothing) = PO.leverage_one_lagged_mask(h1, V,
                                                                                   am, m,
                                                                                   v0)
        V = [NaN 0.1; 0.2 0.3]
        @test lagged(falses(2, 2), V, m0) == [1 1; 1 0; 1 1]
        @test lagged(falses(2, 2), V, m0, [0.1, NaN]) == [0 1; 1 0; 1 1]
        @test lagged(BitMatrix([0 0; 0 1]), V, m0) == [1 1; 1 1; 1 1]
        @test lagged(BitMatrix([0 0; 0 1]), fill(NaN, 2, 2), nothing) == [0 0; 0 1; 0 1]
        # A delisting ends the history.
        am = BitMatrix([0 1; 1 1])
        @test lagged(falses(2, 2), fill(NaN, 2, 2), m0, nothing, am) == [1 1; 0 1; 0 1]
        @test_throws DimensionMismatch lagged(falses(2, 2), V, m0, nothing, trues(1, 2))
        @test isnothing(lagged(nothing, ones(2, 2), nothing))
        # No mark in the block and none before it: no row to pay for, and a state of one type.
        for m in (nothing, falses(2))
            @test isnothing(lagged(falses(2, 2), V, m))
        end
        last_mark = PO.leverage_one_last_mark
        @test last_mark(falses(2, 3), nothing) == falses(3)
        @test last_mark(trues(2, 2), trues(3, 2)) == trues(2)
        @test isnothing(last_mark(nothing, nothing))
        @test_throws DimensionMismatch lagged(falses(2, 3), ones(2, 2), nothing)
    end

    @testset "A variance that rests on no true residual gives no weight (#3165, #3166)" begin
        # Asset 7 is alone at rows 1 to 4, and a sibling joins it at row 5. The variance needs
        # two true residuals, so it is finite after row 6 for the first time. The asset keeps its
        # capitalisation weight to row 6. A window of the indices 1 to 4 reads no true residual,
        # so the asset keeps that weight at each later row.
        T, N = size(CSWS_EPS)
        i, o = 7, setdiff(1:N, 7)
        mask = copy(CSWS_MASK)
        mask[:, i] .= true
        eps = copy(CSWS_EPS)
        eps[1:4, i] .= 0
        h1 = falses(T, N)
        h1[1:4, i] .= true
        gaps = copy(eps)
        gaps[1:4, i] .= NaN
        sv = SimpleVariance(; cvg = CoveragePolicy())
        cases = ((ExpWeightedVariance(; decay = 0.9, min_obs = 2), 6), (sv, 6),
                 (WindowedVariance(; ve = sv, window = collect(1:4)), T),
                 (WindowedVariance(; ve = sv, window = 3), 6))
        for (ve, last) in cases, lambda in (0.0, 0.5, 1.0)
            alg = BlendedInverseVarianceWeights(; lambda = lambda)
            W0 = PO.cs_weights_initial(alg, CSWS_MCAP, mask)
            g = W0 ./ sum(W0; dims = 2)
            W1 = PO.cs_weights_refine(alg, W0, eps, ve, mask; h1 = h1)
            Wo = PO.cs_weights_refine(alg, W0[:, o], eps[:, o], ve, mask[:, o])
            @test W1[1:last, i] ≈ g[1:last, i] rtol = 1e-13
            @test W1[1:last, o] ≈ (1 .- g[1:last, i]) .* Wo[1:last, :] rtol = 1e-13
            @test all(isapprox(1; rtol = 1e-13), sum(W1; dims = 2))
            # With a variance, the row is the blend of the residuals with the gaps by hand.
            byhand = PO.cs_weights_refine(alg, W0, gaps, ve, mask)
            @test W1[(last + 1):T, :] == byhand[(last + 1):T, :]
        end
    end

    @testset "An asset that was alone and a new listing both have no variance (#3165)" begin
        # Asset 7 is alone at rows 1 to 4. Asset 8 lists at row 5 in the same level, with the
        # same capitalisation. The variance needs two residuals, so neither has one at rows 5
        # and 6. Asset 7 keeps its capitalisation weight, and the new listing has the share
        # `1 - lambda` of it. With returns of 2 % and -1 %, the level return is their mean by
        # those weights: 0.5 % at `lambda = 0`, 1 % at 0.5 and 2 % at 1.
        T, N = size(CSWS_EPS)
        i, j = 7, 8
        mask, eps, mcap = copy(CSWS_MASK), copy(CSWS_EPS), copy(CSWS_MCAP)
        mask[:, i] .= true
        mask[1:4, j] .= false
        mask[5:T, j] .= true
        eps[1:4, i] .= 0
        eps[1:4, j] .= NaN
        mcap[:, j] .= mcap[:, i]
        h1 = falses(T, N)
        h1[1:4, i] .= true
        ve = ExpWeightedVariance(; decay = 0.9, min_obs = 2)
        for (lambda, level) in ((0.0, 0.005), (0.5, 0.01), (1.0, 0.02))
            alg = BlendedInverseVarianceWeights(; lambda = lambda)
            W0 = PO.cs_weights_initial(alg, mcap, mask)
            g = W0 ./ sum(W0; dims = 2)
            W1 = PO.cs_weights_refine(alg, W0, eps, ve, mask; h1 = h1)
            for t in 5:6
                @test W1[t, i] ≈ g[t, i] rtol = 1e-13
                @test W1[t, j] ≈ (1 - lambda) * g[t, i] atol = 1e-15
                @test (0.02 * W1[t, i] - 0.01 * W1[t, j]) / (W1[t, i] + W1[t, j]) ≈ level rtol = 1e-12
            end
            @test all(isapprox(1; rtol = 1e-13), sum(W1; dims = 2))
            # Each of the two has a variance from row 7 on.
            gaps = copy(eps)
            gaps[1:4, i] .= NaN
            @test W1[7:T, :] == PO.cs_weights_refine(alg, W0, gaps, ve, mask)[7:T, :]
        end
    end

    @testset "Two variance estimators with no variance give one weight (#3165)" begin
        # Asset 7 is alone at row 1 and never delisted. It has true residuals at rows 2 and 3 and
        # no return at rows 4 to 7, and it is fitted again at row 8. A window of two rows has a
        # variance after row 3 and none after row 7. An exponentially weighted variance that
        # needs four residuals never has one. Neither has a variance at row 8, so each gives the
        # asset its capitalisation weight there. The same history with a delisting at row 5 is
        # that of a new listing, so each gives the share `1 - lambda`.
        T, N = size(CSWS_EPS)
        i = 7
        mask, eps = copy(CSWS_MASK), copy(CSWS_EPS)
        mask[:, i] .= true
        mask[4:7, i] .= false
        eps[1, i] = 0
        eps[4:7, i] .= NaN
        h1 = falses(T, N)
        h1[1, i] = true
        short = WindowedVariance(; ve = SimpleVariance(; cvg = CoveragePolicy()),
                                 window = 2)
        slow = ExpWeightedVariance(; decay = 0.9, min_obs = 4)
        gaps = copy(eps)
        gaps[1, i] = NaN
        for (ve, first) in ((short, true), (slow, false))
            v = PO.variance_series(ve, gaps)[:, i]
            @test isfinite(v[3]) == first && isnan(v[7])
        end
        for ve in (short, slow), lambda in (0.0, 0.5, 1.0), listed in (true, false)
            active = trues(T, N)
            active[5, i] = listed
            alg = BlendedInverseVarianceWeights(; lambda = lambda)
            W0 = PO.cs_weights_initial(alg, CSWS_MCAP, mask)
            g = W0[8, i] / sum(W0[8, :])
            W1 = PO.cs_weights_refine(alg, W0, eps, ve, mask; h1 = h1, active_mask = active)
            @test W1[8, i] ≈ (listed ? 1 : 1 - lambda) * g atol = 1e-15
            @test sum(W1[8, :]) ≈ 1 rtol = 1e-13
        end
    end

    @testset "A mark ends with the variance that it marks (#3128)" begin
        # Asset 7 is a Leverage-One Pair at rows 4 and 5, and it is delisted at rows 6 and 7. The
        # variance reads the active mask, so it is `NaN` after the delisting.
        T, N = size(CSWS_EPS)
        i, o = 7, setdiff(1:N, 7)
        gap = 6:7
        mask, active = copy(CSWS_MASK), trues(T, N)
        mask[:, i] .= true
        mask[gap, i] .= false
        active[gap, i] .= false
        eps = copy(CSWS_EPS)
        eps[4:5, i] .= 0
        eps[gap, i] .= NaN
        ve = ExpWeightedVariance(; decay = 0.9, min_obs = 2)
        for lambda in (0.0, 0.5, 1.0)
            alg = BlendedInverseVarianceWeights(; lambda = lambda)
            W0 = PO.cs_weights_initial(alg, CSWS_MCAP, mask)
            g = W0 ./ sum(W0; dims = 2)
            function refine(rows, m, am, c = 1:N)
                h1 = falses(T, N)
                h1[rows, i] .= true
                E = copy(eps)
                E[rows, i] .= 0
                return PO.cs_weights_refine(alg, W0[:, c], E[:, c], ve, m[:, c];
                                            h1 = h1[:, c], active_mask = am[:, c])
            end
            # Listed again beside a sibling: no variance and no mark, as a first listing.
            W1 = refine(4:5, mask, active)
            @test W1[8, i] ≈ (1 - lambda) * g[8, i] atol = 1e-15
            @test all(isapprox(1; rtol = 1e-13), sum(W1; dims = 2))
            # Listed again alone: the capitalisation weight, and the others do not depend on it.
            W1 = refine([4, 5, 8], mask, active)
            Wo = refine(Int[], mask, active, o)
            @test W1[8, i] ≈ g[8, i] rtol = 1e-14
            @test W1[8, o] ≈ (1 - g[8, i]) .* Wo[8, :] rtol = 1e-13
            # A first listing alone at row 5 takes the same rule.
            m, am = copy(mask), copy(active)
            m[1:4, i] .= false
            am[1:4, i] .= false
            W1 = refine([5], m, am)
            @test W1[5, i] ≈ g[5, i] rtol = 1e-14
            @test W1[5, o] ≈ (1 - g[5, i]) .* Wo[5, :] rtol = 1e-13
        end
    end

    @testset "The variance of the true residuals goes on after a delisting (#3128, #3165)" begin
        # Asset 7 has a sibling at rows 1 to 3. It is alone at rows 4 and 5, delisted at rows 6 and
        # 7, active with no residual at row 8, and fitted again at row 9. An estimator that keeps
        # the history has a variance after row 8 that rests on the true residuals of rows 1 to 3,
        # so row 9 reads it unless the asset is alone there. An estimator that drops the history
        # has none. The delisting ended the mark too, so the asset is as a new listing, and each
        # of those estimators gives it the share `1 - lambda` of its capitalisation weight. The
        # return of the day of the delisting can be finite, and a feed can write zeros after it.
        # No estimator reads such a residual.
        T, N = size(CSWS_EPS)
        i, o = 7, setdiff(1:N, 7)
        mask, active = copy(CSWS_MASK), trues(T, N)
        mask[:, i] .= true
        mask[6:8, i] .= false
        active[6:7, i] .= false
        eps = copy(CSWS_EPS)
        eps[8, i] = NaN
        gones = ([NaN, NaN], [0.013, NaN], [0.0, 0.0])
        simple(alg) = SimpleVariance(; cvg = CoveragePolicy(; alg = alg))
        cases = ((simple(DecayCoverage()), true),
                 (simple(ExpireCoverage(; after = 1)), true),
                 (simple(ResetCoverage()), false),
                 (Covariance(; cvg = CoveragePolicy()), true),
                 (WindowedVariance(; ve = simple(DecayCoverage()), window = 8), true),
                 (WindowedVariance(; ve = simple(DecayCoverage()), window = 3), false),
                 (ExpWeightedVariance(; decay = 0.9, min_obs = 2), false),
                 (RegimeAdjustedExpWeightedVariance(; min_obs = 2), false))
        for (ve, keeps) in cases, lambda in (0.0, 0.5, 1.0), alone in (true, false),
            gone in gones

            rows = alone ? [4, 5, 9] : [4, 5]
            h1 = falses(T, N)
            h1[rows, i] .= true
            E = copy(eps)
            E[6:7, i] = gone
            E[rows, i] .= 0
            G = copy(E)
            G[rows, i] .= NaN
            @test isfinite(PO.variance_series(ve, G; active_mask = active)[8, i]) == keeps
            alg = BlendedInverseVarianceWeights(; lambda = lambda)
            W0 = PO.cs_weights_initial(alg, CSWS_MCAP, mask)
            g = W0 ./ sum(W0; dims = 2)
            W1 = PO.cs_weights_refine(alg, W0, E, ve, mask; h1 = h1, active_mask = active)
            @test all(isapprox(1; rtol = 1e-13), sum(W1; dims = 2))
            if alone
                Wo = PO.cs_weights_refine(alg, W0[:, o], E[:, o], ve, mask[:, o];
                                          active_mask = active[:, o])
                @test W1[9, i] ≈ g[9, i] rtol = 1e-14
                @test W1[9, o] ≈ (1 - g[9, i]) .* Wo[9, :] rtol = 1e-13
            elseif keeps
                byhand = PO.cs_weights_refine(alg, W0, G, ve, mask; active_mask = active)
                @test W1[9, :] == byhand[9, :]
                @test iszero(lambda) || !isapprox(W1[9, i], g[9, i]; rtol = 1e-3)
            else
                @test W1[9, i] ≈ (1 - lambda) * g[9, i] atol = 1e-15
            end
        end
    end

    @testset "The factor returns do not depend on an asset alone in its level (#3128)" begin
        # The indicator factor holds asset 40 alone, so no other factor return can depend on
        # its return or on its weight.
        T, N = 60, 40
        rng = StableRNG(3128)
        o = 1:(N - 1)
        X = 0.01 .* randn(rng, T, N)
        cols = ["market_cap" => repeat(exp.(20 .+ randn(rng, 1, N)), T),
                "s1" => randn(rng, T, N), "s2" => randn(rng, T, N),
                "alone" => repeat([zeros(1, N - 1) 1.0], T)]
        panel(j) = ReturnsResult(; nx = ["a$a" for a in j], X = X[:, j],
                                 pnl = asset_panel([NumericPanelInput(; name = k,
                                                                      vals = v[:, j])
                                                    for (k, v) in cols]))
        pass(k) = k =>
            CompositeExposure(; descriptors = [Passthrough(; field = k)], outlier = nothing,
                              scoring = nothing)
        function fit(j, ks, lambda; cre = CrossSectionalLinearRegression())
            return prior(CrossSectionalFactorPrior(; minra = 5, cre = cre,
                                                   wa = BlendedInverseVarianceWeights(;
                                                                                      lambda = lambda),
                                                   factors = ["market" =>
                                                                  ConstantExposure();
                                                              pass.(ks)]), panel(j)).rr.csr
        end
        for lambda in (0.5, 1.0)
            a = fit(1:N, ["s1", "s2", "alone"], lambda)
            b = fit(o, ["s1", "s2"], lambda)
            @test all(a.h1[:, N]) && !any(a.h1[:, o])
            @test a.f[:, 1:3] ≈ b.f rtol = 1e-11
            # The level keeps the return of the asset net of the other factors.
            @test all(!iszero, a.f[:, 4]) && all(isfinite, a.f[:, 4])
            @test all(iszero, a.eps[:, N])
            # With no leverage check the fit states no mask, and the returns move.
            c = fit(1:N, ["s1", "s2", "alone"], lambda;
                    cre = CrossSectionalLinearRegression(; leverage = false))
            @test isnothing(c.h1)
            @test !isapprox(c.f[:, 1:3], b.f; rtol = 1e-4)
        end
    end

    @testset "A row of zero capitalisations returns NaN for its eligible pairs" begin
        alg = BlendedInverseVarianceWeights(; lambda = 0.5)
        mask = [true true false; true true true; true true true]
        W0 = PO.cs_weights_initial(alg, [0.0 0.0 1.0; 4.0 9.0 1.0; 1.0 1.0 1.0], mask)
        W1 = PO.cs_weights_refine(alg, W0, [1.0 2.0 0.5; 3.0 6.0 1.0; 2.0 4.0 3.0],
                                  SimpleVariance(), mask)
        @test all(isnan, W1[1, 1:2])
        @test W1[1, 3] == 0
        @test all(isfinite, W1[2:3, :])
    end

    @testset "A power of zero takes the type of the power" begin
        mask = [true false true]
        @test PO.cross_sectional_cap_weights(0, nothing, mask) == [1 0 1]
        @test eltype(PO.cross_sectional_cap_weights(0, nothing, mask)) == Int
        @test eltype(PO.cross_sectional_cap_weights(0.0f0, nothing, mask)) == Float32
    end
end
