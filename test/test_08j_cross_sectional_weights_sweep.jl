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

    @testset "An asset alone in its level takes its capitalisation weight (#3128)" begin
        # Asset 7 has a mark from observation 4, so its variance states nothing from row 5 on,
        # whatever the scale of its first three residuals. The other assets have the weights of
        # the panel without it.
        T, N = size(CSWS_EPS)
        i, o = 7, setdiff(1:N, 7)
        mask = copy(CSWS_MASK)
        mask[:, i] .= true
        h1 = falses(T, N)
        h1[4:T, i] .= true
        refine(alg, W0, eps, ve, m; kw...) = PO.cs_weights_refine(alg, W0, eps, ve, m;
                                                                  kw...)
        for lambda in (0.3, 0.5, 1.0), s in (0.0, 1e-5, 1e-3, 1e-1)
            alg = BlendedInverseVarianceWeights(; lambda = lambda)
            eps = copy(CSWS_EPS)
            eps[1:3, i] = s .* [1, -1, 2]
            eps[4:T, i] .= 0
            W0 = PO.cs_weights_initial(alg, CSWS_MCAP, mask)
            W1 = refine(alg, W0, eps, SimpleVariance(), mask; h1 = h1)
            Wo = refine(alg, W0[:, o], eps[:, o], SimpleVariance(), mask[:, o])
            @test W1[5:T, o] ≈ Wo[5:T, :] rtol = 1e-13
            @test W1[5:T, i] ≈ W0[5:T, i] ./ vec(sum(W0[5:T, :]; dims = 2)) rtol = 1e-13
            # The mark of observation 4 is the first one, and row 5 is the first that reads it.
            plain = refine(alg, W0, eps, SimpleVariance(), mask)
            @test W1[1:4, :] == plain[1:4, :]
            # Without the mask the other assets lose weight to the asset.
            @test !isapprox(plain[5:T, o], Wo[5:T, :]; rtol = 1e-3)
        end
        # A missing residual moves no variance of this estimator, so the mark stays over the gap.
        # A finite residual with no mark ends it.
        alg = BlendedInverseVarianceWeights(; lambda = 0.5)
        ve = ExpWeightedVariance(; decay = 0.9, min_obs = 2)
        eps = copy(CSWS_EPS)
        eps[4:5, i] .= 0
        eps[6:7, i] .= NaN
        h1 = falses(T, N)
        h1[4:5, i] .= true
        W0 = PO.cs_weights_initial(alg, CSWS_MCAP, mask)
        W1 = refine(alg, W0, eps, ve, mask; h1 = h1)
        Wo = refine(alg, W0[:, o], eps[:, o], ve, mask[:, o])
        plain = refine(alg, W0, eps, ve, mask)
        @test W1[5:8, o] ≈ Wo[5:8, :] rtol = 1e-13
        @test W1[9, :] == plain[9, :]
        # An observation where each variance states nothing takes the capitalisation weights.
        W1 = refine(alg, W0, zeros(T, N), ve, mask; h1 = trues(T, N))
        @test W1[2:T, :] ≈ W0[2:T, :] ./ sum(W0[2:T, :]; dims = 2) rtol = 1e-14
        # A mask with no mark keeps every bit.
        @test refine(alg, W0, eps, ve, mask; h1 = falses(T, N)) == plain
        # The mark before the first observation holds until the first finite residual.
        m0 = [true, true]
        marks = PO.leverage_one_lagged_mask(falses(2, 2), [NaN 0.1; 0.2 0.3], m0)
        @test marks == [1 1; 1 0; 0 0]
        @test isnothing(PO.leverage_one_lagged_mask(nothing, ones(2, 2), nothing))
        @test_throws DimensionMismatch PO.leverage_one_lagged_mask(falses(2, 3), ones(2, 2),
                                                                   nothing)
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
