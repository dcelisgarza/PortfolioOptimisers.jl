#=
Factor attribution (issues #782 and #783, map #643).

WHAT THIS FILE GATES. `factor_attribution` decomposes a portfolio's volatility and mean return over
the factors, the factor families and the assets of a factor model, and returns one
`FactorAttributionResult`. The decomposition is a set of exact identities, and every one of them is
asserted at machine precision, because each is a construction rather than an estimate:

 1. The four components sum to the total: the volatility contributions to the portfolio volatility,
    the mean return contributions to the portfolio mean return, and the variance shares to one.
 2. The factor rows sum to the systematic component, and the family rows sum to the same.
 3. The asset rows sum to the systematic and idiosyncratic components. They do NOT reach the total:
    the unattributed remainder is a property of the portfolio and has no per-asset split.
 4. The asset-by-factor matrix sums to the factor rows over the assets, and to the assets'
    systematic rows over the factors.
 5. The predicted remainder is at rounding level on a plain fit, and equals the measured gap under a
    wrapping prior that replaces `mu` and `sigma` while it forwards the block.
 6. `ppy` scales means and variances by `ppy` and volatilities by its square root, and leaves the
    shares and the correlations alone.
 7. The `i`-th entry of a rolling call equals the single-window call over that window.
 8. The standard errors equal a direct sandwich, computed by hand on a two-observation fixture.
 9. A time-series `FactorPrior` block decomposes the same way (#783). Its loadings are static, its
    lag is zero, and it names no family, so the family axis and the standard errors are absent
    rather than empty. Under `rsd = false` the block carries no residual variance, the predicted
    idiosyncratic variance is zero, and the factor rows then agree with `factor_risk_contribution`
    exactly, because the leakage term the docstring names is `pinv(M) * D * w` and `D` is zero.

THE ORACLE IS AN EXTERNAL ATTRIBUTION MODULE, whose four test files this one mirrors. Two
departures are deliberate and are recorded in the resolution comment of #708 and in the docstring
of `factor_attribution`:

  - The predicted side carries an unattributed remainder, which the oracle's own predicted
    attribution cannot express. Under decision 5 of #708 the predicted totals anchor on `pr.mu` and
    `pr.sigma`, which is what the optimiser saw, so a wrapping prior's gap lands in the remainder.
  - The spread of the weight history uses the corrected denominator, as the spread of the exposure
    history beside it does. The oracle uses the uncorrected one for the weights alone.
=#
using Statistics, Distributions, Dates, Random
include(joinpath(@__DIR__, "test06c_setup.jl"))

# The four factors every testset fits: a market intercept, the one-hot industry block and two style
# composites. The market intercept and the industry block are collinear, which is what exercises the
# rank-deficient branch of the sandwich covariance.
function fa_factors()
    return ["market" => ConstantExposure(),
            "industry" => OneHotExposure(; field = "industry", family = "industry"),
            "size" => CompositeExposure(; descriptors = [LogMarketCap()], family = "style"),
            "value" => CompositeExposure(; descriptors = [BookToPrice()], family = "style")]
end

# An idiosyncratic variance estimate with no warm-up, so the standard errors read a stated variance
# at every pair of the regression.
const FA_VE1 = RegimeAdjustedExpWeightedVariance(; centring = PreCentred(), min_obs = 1)

function fa_prior(; n_assets::Integer = 20, n_observations::Integer = 60,
                  n_industries::Integer = 3, seed::Integer = 782_001, kwargs...)
    rd = synthetic_asset_panel(; n_assets = n_assets, n_observations = n_observations,
                               n_industries = n_industries, rng = StableRNG(seed)).rd
    pe = CrossSectionalFactorPrior(; lambda = 1, factors = fa_factors(), min_assets = 5,
                                   kwargs...)
    return prior(pe, rd), rd
end

# The time-series route of #783: a `FactorPrior` whose block is a `Regression`. The loadings are
# static, the lag is zero, and the two return series live on the carrier rather than on the block.
function fa_ts_prior(; rsd::Bool = true, n_assets::Integer = 8, n_factors::Integer = 3,
                     n_observations::Integer = 90, seed::Integer = 783_001)
    rng = StableRNG(seed)
    F = randn(rng, n_observations, n_factors) ./ 100
    B = randn(rng, n_assets, n_factors)
    X = F * transpose(B) .+ randn(rng, n_observations, n_assets) ./ 200
    rd = ReturnsResult(; nx = ["a$(i)" for i in 1:n_assets], X = X,
                       nf = ["f$(i)" for i in 1:n_factors], F = F)
    return prior(FactorPrior(; rsd = rsd), rd), rd
end

# Equal weights over the whole universe. Every asset of the fixture above is investable, so the
# refusal the cross-sectional route needs does not arise here.
function fa_ts_weights(pr)
    return fill(inv(length(pr.mu)), length(pr.mu))
end

# A member of the loadings family that is neither of the two the library ships. The root refusal of
# each of the five reads needs one, now that `Regression` answers them all.
struct FaOtherRegression <: PortfolioOptimisers.AbstractLoadingsRegressionResult end

# A weight vector supported on the investable universe alone. A holding in an asset the prior could
# not estimate is refused, and every other testset takes weights from here.
function fa_weights(pr; seed::Integer = 782_002)
    N = length(pr.mu)
    imsk = PortfolioOptimisers.investable_mask(pr)
    act = isnothing(imsk) ? collect(1:N) : findall(imsk)
    w = zeros(N)
    w[act] = rand(StableRNG(seed), length(act))
    return w ./ sum(w)
end

# The net portfolio series the realised methods form, over the returns the prior can attribute.
function fa_net_returns(w, pr, rd)
    return PortfolioOptimisers.attribution_net_returns(w, rd.X, nothing, false)
end

@testset "The block helpers, and the refusals of their root" begin
    PO = PortfolioOptimisers
    pr, _ = fa_prior()
    rr = pr.rr
    @testset "The five reads answer the block's own fields" begin
        @test PO.attribution_idiosyncratic_covariance(rr) === rr.esigma
        @test PO.attribution_idiosyncratic_returns(rr, pr) === rr.csr.eps
        @test PO.attribution_factor_returns(rr, pr) === rr.csr.f
        @test PO.attribution_exposures(rr) === rr.Ms
        @test PO.attribution_lag(rr) == rr.lag
    end
    @testset "The optional reads answer the block, and the root answers nothing" begin
        @test PO.attribution_families(rr) === rr.fam
        @test PO.attribution_family_basis(rr) === rr.fcb
        @test PO.attribution_regression_weights(rr) === rr.rw
        @test PO.attribution_idiosyncratic_variances(rr) === rr.vs
    end
    @testset "A block that keeps no history answers its loadings, and refuses the rest" begin
        bare = CrossSectionalFactorModel(; M = rr.M, b = rr.b)
        @test PO.attribution_exposures(bare) === bare.M
        @test iszero(PO.attribution_lag(bare))
        @test_throws PO.IsNothingError PO.attribution_idiosyncratic_covariance(bare)
        @test_throws PO.IsNothingError PO.attribution_idiosyncratic_returns(bare, pr)
        @test_throws PO.IsNothingError PO.attribution_factor_returns(bare, pr)
    end
    @testset "The root of each of the five names the type it cannot read" begin
        other = FaOtherRegression()
        for v in (PO.attribution_idiosyncratic_covariance, PO.attribution_exposures,
                  PO.attribution_lag)
            e = try
                v(other)
                nothing
            catch err
                err
            end
            @test isa(e, ArgumentError)
            @test occursin("FaOtherRegression", e.msg)
        end
        for v in (PO.attribution_idiosyncratic_returns, PO.attribution_factor_returns)
            e = try
                v(other, pr)
                nothing
            catch err
                err
            end
            @test isa(e, ArgumentError)
            @test occursin("FaOtherRegression", e.msg)
        end
        @test isnothing(PO.attribution_families(other))
        @test isnothing(PO.attribution_family_basis(other))
        @test isnothing(PO.attribution_regression_weights(other))
        @test isnothing(PO.attribution_idiosyncratic_variances(other))
    end
end

@testset "The predicted decomposition and its identities" begin
    PO = PortfolioOptimisers
    pr, _ = fa_prior()
    w = fa_weights(pr)
    fa = factor_attribution(w, pr; assets = true)
    @testset "The Result reports an expected return, and every axis is filled" begin
        @test isa(fa, FactorAttributionResult)
        @test isa(fa, PO.AbstractResult)
        @test !fa.realised
        @test isone(fa.ppy)
        @test isa(fa.fbd, AttributionBreakdown)
        @test isnothing(fa.fbd.labels)
        @test isnothing(fa.fbd.exposure_std)
        @test isa(fa.fmbd, AttributionBreakdown)
        @test fa.fmbd.labels == ["industry", "market", "style"]
        @test isa(fa.abd, AssetAttributionBreakdown)
        @test isa(fa.afc, AssetFactorContribution)
    end
    @testset "The four components sum to the total" begin
        @test fa.sys.vol_contrib + fa.idio.vol_contrib + fa.unattr.vol_contrib ≈
              fa.total.vol_contrib
        @test fa.sys.mu_contrib + fa.idio.mu_contrib + fa.unattr.mu_contrib ≈
              fa.total.mu_contrib
        @test fa.sys.pct_var + fa.idio.pct_var + fa.unattr.pct_var ≈ fa.total.pct_var
        @test isone(fa.total.pct_var)
        @test isone(fa.total.corr)
        @test fa.total.vol_contrib == fa.total.vol
    end
    @testset "The remainder is a gap, so it carries no series" begin
        @test isnan(fa.unattr.vol)
        @test isnan(fa.unattr.corr)
        @test isapprox(fa.unattr.pct_var, 0; atol = 1e-10)
    end
    @testset "The factor rows and the family rows sum to the systematic component" begin
        @test sum(fa.fbd.vol_contrib) ≈ fa.sys.vol_contrib
        @test sum(fa.fbd.mu_contrib) ≈ fa.sys.mu_contrib
        @test sum(fa.fbd.pct_var) ≈ fa.sys.pct_var
        @test sum(fa.fmbd.vol_contrib) ≈ fa.sys.vol_contrib
        @test sum(fa.fmbd.mu_contrib) ≈ fa.sys.mu_contrib
        @test sum(fa.fmbd.exposure) ≈ sum(fa.fbd.exposure)
    end
    @testset "A family carries no standalone moment of its own" begin
        @test isnothing(fa.fmbd.vol)
        @test isnothing(fa.fmbd.corr)
        @test isnothing(fa.fmbd.mu)
        @test isnothing(fa.fmbd.exposure_std)
    end
    @testset "The asset rows sum to the two components the model explains" begin
        @test sum(fa.abd.sys_vol_contrib) ≈ fa.sys.vol_contrib
        @test sum(fa.abd.idio_vol_contrib) ≈ fa.idio.vol_contrib
        @test sum(fa.abd.sys_mu_contrib) ≈ fa.sys.mu_contrib
        @test sum(fa.abd.idio_mu_contrib) ≈ fa.idio.mu_contrib
        @test fa.abd.vol_contrib ≈ fa.abd.sys_vol_contrib .+ fa.abd.idio_vol_contrib
        @test fa.abd.mu_contrib ≈ fa.abd.sys_mu_contrib .+ fa.abd.idio_mu_contrib
        @test fa.abd.weight == w
        @test isnothing(fa.abd.weight_std)
    end
    @testset "The asset-by-factor matrix sums to both axes it lies between" begin
        @test vec(sum(fa.afc.vol_contrib; dims = 1)) ≈ fa.fbd.vol_contrib
        @test vec(sum(fa.afc.mu_contrib; dims = 1)) ≈ fa.fbd.mu_contrib
        @test vec(sum(fa.afc.vol_contrib; dims = 2)) ≈ fa.abd.sys_vol_contrib
        @test vec(sum(fa.afc.mu_contrib; dims = 2)) ≈ fa.abd.sys_mu_contrib
    end
    @testset "The exposure is the loadings against the weights" begin
        @test fa.fbd.exposure ≈ transpose(PO.attribution_finite(pr.rr.M)) * w
        @test fa.fbd.mu ≈ pr.f_pr.mu
        @test fa.fbd.mu_contrib ≈ fa.fbd.exposure .* pr.f_pr.mu
    end
    @testset "The asset axis is filled only when it is asked for" begin
        bare = factor_attribution(w, pr)
        @test isnothing(bare.abd)
        @test isnothing(bare.afc)
        @test isa(bare.fmbd, AttributionBreakdown)
        @test bare.sys.vol_contrib ≈ fa.sys.vol_contrib
    end
    @testset "The predicted side carries no standard error" begin
        @test isnothing(fa.sys.mu_se)
        @test isnothing(fa.idio.mu_se)
        @test isnothing(fa.fbd.mu_se)
        @test isnothing(fa.fmbd.mu_se)
    end
end

@testset "Annualisation scales the three kinds of number apart" begin
    pr, _ = fa_prior()
    w = fa_weights(pr)
    a = factor_attribution(w, pr; assets = true)
    b = factor_attribution(w, pr; assets = true, ppy = 252)
    s2 = sqrt(252)
    @test b.ppy == 252
    @test b.total.mu_contrib ≈ 252 * a.total.mu_contrib
    @test b.sys.mu_contrib ≈ 252 * a.sys.mu_contrib
    @test b.total.vol_contrib ≈ s2 * a.total.vol_contrib
    @test b.sys.vol ≈ s2 * a.sys.vol
    @test b.fbd.vol_contrib ≈ s2 * a.fbd.vol_contrib
    @test b.fbd.mu_contrib ≈ 252 * a.fbd.mu_contrib
    @test b.abd.vol_contrib ≈ s2 * a.abd.vol_contrib
    @test b.afc.mu_contrib ≈ 252 * a.afc.mu_contrib
    @test b.sys.pct_var ≈ a.sys.pct_var
    @test b.sys.corr ≈ a.sys.corr
    @test b.fbd.corr ≈ a.fbd.corr
    @test b.fbd.exposure ≈ a.fbd.exposure
    @test b.abd.weight ≈ a.abd.weight
    # The four components still sum after the scaling.
    @test b.sys.vol_contrib + b.idio.vol_contrib + b.unattr.vol_contrib ≈
          b.total.vol_contrib
end

@testset "A wrapping prior's gap lands in the remainder" begin
    PO = PortfolioOptimisers
    pr, rd = fa_prior()
    w = fa_weights(pr)
    plain = factor_attribution(w, pr)
    # A wrapping prior replaces `mu` and `sigma` and forwards `rr` and `f_pr` unchanged (ADR 0046),
    # so the model no longer reproduces the anchors and the two gaps are measurable. The tilt is
    # built here rather than fitted, for a reason of this fixture rather than of the composition:
    # issue #840 gave the Asset Panel its seat in the returns-matrix method, so a wrapping prior
    # does compose a Cross-Sectional Factor Prior, and
    # `test/test_12k_cross_sectional_factor_prior.jl` fits one. This fixture's panel delists, so
    # the fit states `NaN` at a non-investable asset and a wrapper's matrix processing refuses the
    # moments. The carrier this testset builds is exactly what such a composition produces, and it
    # is what the anchoring rule is stated over.
    tilt = LowOrderPrior(; X = pr.X, mu = pr.mu .+ 0.002, sigma = 1.3 * pr.sigma,
                         rr = pr.rr, f_pr = pr.f_pr)
    fa = factor_attribution(w, tilt)
    M = PO.attribution_finite(tilt.rr.M)
    D = PO.attribution_idiosyncratic_matrix(PO.attribution_finite(tilt.rr.esigma))
    bp = PO.attribution_finite(tilt.rr.b)
    sigma = PO.attribution_finite(tilt.sigma)
    mu = PO.attribution_finite(tilt.mu)
    sigma_p = sqrt(dot(w, sigma, w))
    @test fa.total.mu_contrib ≈ dot(w, mu)
    @test fa.total.vol_contrib ≈ sigma_p
    @test fa.unattr.mu_contrib ≈ dot(w, mu .- M * tilt.f_pr.mu .- bp)
    @test fa.unattr.vol_contrib ≈
          dot(w, (sigma .- M * tilt.f_pr.sigma * transpose(M) .- D) * w) / sigma_p
    # The plain fit reproduces its own anchors, so its gap is at rounding level and the tilt's is
    # not: the remainder is what tells the two apart.
    @test abs(plain.unattr.pct_var) < 1e-9
    @test fa.sys.vol_contrib + fa.idio.vol_contrib + fa.unattr.vol_contrib ≈
          fa.total.vol_contrib
end

@testset "The realised decomposition and its identities" begin
    PO = PortfolioOptimisers
    pr, rd = fa_prior()
    w = fa_weights(pr)
    fa = factor_attribution(w, pr, rd.X; assets = true)
    ret = fa_net_returns(w, pr, rd)
    al = PO.attribution_align(PO.attribution_block_arrays(pr.rr, pr), length(ret))
    aret = view(ret, al.rows)
    @testset "The Result reports a mean return over the aligned history" begin
        @test fa.realised
        @test fa.total.mu_contrib ≈ mean(aret)
        @test fa.total.vol_contrib ≈ std(aret)
        @test isone(fa.total.pct_var)
        @test length(al.rows) == size(pr.rr.csr.f, 1) - pr.rr.lag
    end
    @testset "The four components sum to the total" begin
        @test fa.sys.vol_contrib + fa.idio.vol_contrib + fa.unattr.vol_contrib ≈
              fa.total.vol_contrib
        @test fa.sys.mu_contrib + fa.idio.mu_contrib + fa.unattr.mu_contrib ≈
              fa.total.mu_contrib
        @test fa.sys.pct_var + fa.idio.pct_var + fa.unattr.pct_var ≈ fa.total.pct_var
    end
    @testset "The remainder carries a series of its own, unlike the predicted one" begin
        @test isfinite(fa.unattr.vol)
        @test isfinite(fa.unattr.corr)
    end
    @testset "The factor rows and the family rows sum to the systematic component" begin
        @test sum(fa.fbd.vol_contrib) ≈ fa.sys.vol_contrib
        @test sum(fa.fbd.mu_contrib) ≈ fa.sys.mu_contrib
        @test sum(fa.fmbd.vol_contrib) ≈ fa.sys.vol_contrib
        @test sum(fa.fmbd.mu_contrib) ≈ fa.sys.mu_contrib
    end
    @testset "The asset rows sum to the two components the model explains" begin
        @test sum(fa.abd.sys_vol_contrib) ≈ fa.sys.vol_contrib
        @test sum(fa.abd.idio_vol_contrib) ≈ fa.idio.vol_contrib
        @test sum(fa.abd.sys_mu_contrib) ≈ fa.sys.mu_contrib
        @test sum(fa.abd.idio_mu_contrib) ≈ fa.idio.mu_contrib
        @test fa.abd.vol_contrib ≈ fa.abd.sys_vol_contrib .+ fa.abd.idio_vol_contrib
    end
    @testset "The asset-by-factor matrix sums to both axes it lies between" begin
        @test vec(sum(fa.afc.vol_contrib; dims = 1)) ≈ fa.fbd.vol_contrib
        @test vec(sum(fa.afc.mu_contrib; dims = 1)) ≈ fa.fbd.mu_contrib
        @test vec(sum(fa.afc.vol_contrib; dims = 2)) ≈ fa.abd.sys_vol_contrib
        @test vec(sum(fa.afc.mu_contrib; dims = 2)) ≈ fa.abd.sys_mu_contrib
    end
    @testset "The realised exposure is a history, so it carries a spread" begin
        @test isa(fa.fbd.exposure_std, AbstractVector)
        @test all(x -> x >= 0, fa.fbd.exposure_std)
        @test isa(fa.fmbd.exposure_std, AbstractVector)
        @test length(fa.fmbd.exposure_std) == length(fa.fmbd.labels)
    end
    @testset "A constant weight carries a spread of exactly zero (#1515)" begin
        @test fa.abd.weight == w
        @test fa.abd.weight_std == zero(w)
    end
    @testset "The three entry points that form the same series agree" begin
        @test factor_attribution(w, pr, ReturnsResult(; nx = rd.nx, X = rd.X)).sys.vol_contrib ≈
              fa.sys.vol_contrib
        W = repeat(transpose(w), length(ret))
        fw = factor_attribution(W, pr, ret; assets = true)
        @test fw.sys.vol_contrib ≈ fa.sys.vol_contrib
        @test fw.total.mu_contrib ≈ fa.total.mu_contrib
        @test fw.abd.vol_contrib ≈ fa.abd.vol_contrib
        # A weight history whose rows are identical has a spread of zero.
        @test maximum(abs, fw.abd.weight_std) < 1e-14
        @test fw.abd.weight ≈ w
    end
end

# The identities above hold for any set of values that is wrong but consistent, so this testset
# computes every field of a realised Result from its definition. The alignment is written out from
# the block's own fields rather than read from `attribution_align`, and the weights move over the
# history, so the weight spread, the exposure spread and the per-observation exposure all differ
# from their constant-weight values.
@testset "The realised decomposition matches a direct computation" begin
    PO = PortfolioOptimisers
    pr, rd = fa_prior()
    rr = pr.rr
    N, K = length(pr.mu), length(rr.nf)
    w0 = fa_weights(pr)
    fin(x) = isfinite(x) ? x : zero(x)
    X0 = fin.(rd.X)
    Tx = size(X0, 1)
    Wh = [w0[i] * (1 + 0.3 * sin(0.7 * t + i)) for t in 1:Tx, i in 1:N]
    Wh ./= sum(Wh; dims = 2)
    ret = [dot(view(Wh, t, :), view(X0, t, :)) for t in 1:Tx]
    ppy = 12
    fa = factor_attribution(Wh, pr, ret; assets = true, ppy = ppy)
    # The j-th aligned observation reads the exposures of block row j, the factor and
    # idiosyncratic returns of block row j + lag, and the caller's row Tx - Tb + lag + j.
    lag, Tb = rr.lag, size(rr.csr.f, 1)
    n = Tb - lag
    rows = [Tx - Tb + lag + j for j in 1:n]
    # A pair with no idiosyncratic return or no exposure adds nothing to the net series, so it
    # is zero in both the exposure and the idiosyncratic return (#1388).
    act = [all(isfinite, rr.Ms[i, :, j]) && isfinite(rr.csr.eps[j + lag, i])
           for j in 1:n, i in 1:N]
    B = [act[j, :] .* fin.(rr.Ms[:, :, j]) for j in 1:n]
    F = fin.(rr.csr.f[(1:n) .+ lag, :])
    E = act .* fin.(rr.csr.eps[(1:n) .+ lag, :])
    W = Wh[rows, :]
    r = ret[rows]
    sig = std(r)
    cv(x) = dot(x .- mean(x), r .- mean(r)) / (n - 1)
    G = reduce(vcat, [transpose(transpose(B[j]) * W[j, :]) for j in 1:n])
    S = reduce(vcat, [transpose(B[j] * F[j, :]) for j in 1:n])
    s = vec(sum(G .* F; dims = 2))
    e = vec(sum(W .* E; dims = 2))
    @testset "The alignment leaves the intercept of each observation" begin
        # Over the pairs the fit covered, the caller's return less the model is one number per
        # observation. A pair with no exposure left the fit, so its return is in the remainder.
        for j in 1:n
            cov_i = [i
                     for i in 1:N
                     if all(isfinite, rr.Ms[i, :, j]) && isfinite(rr.csr.eps[j + lag, i])]
            res = [X0[rows[j], i] - S[j, i] - E[j, i] for i in cov_i]
            @test maximum(res) - minimum(res) < 1e-10
        end
    end
    @testset "Each component is its series against the portfolio" begin
        for (c, got) in ((s, fa.sys), (e, fa.idio), (r .- s .- e, fa.unattr))
            @test got.vol ≈ std(c) * sqrt(ppy)
            @test got.vol_contrib ≈ cv(c) / sig * sqrt(ppy)
            @test got.pct_var ≈ cv(c) / sig^2
            @test got.mu_contrib ≈ mean(c) * ppy
            @test got.corr ≈ cv(c) / (std(c) * sig)
        end
        @test fa.total.vol ≈ sig * sqrt(ppy)
        @test fa.total.mu_contrib ≈ mean(r) * ppy
    end
    @testset "Each factor row reads its exposure and its return series" begin
        @test fa.fbd.exposure ≈ vec(mean(G; dims = 1))
        @test fa.fbd.exposure_std ≈ vec(std(G; dims = 1))
        @test fa.fbd.vol ≈ vec(std(F; dims = 1)) .* sqrt(ppy)
        @test fa.fbd.corr ≈ [cv(F[:, k]) / (std(F[:, k]) * sig) for k in 1:K]
        @test fa.fbd.vol_contrib ≈ [cv(G[:, k] .* F[:, k]) / sig for k in 1:K] .* sqrt(ppy)
        @test fa.fbd.pct_var ≈ [cv(G[:, k] .* F[:, k]) / sig^2 for k in 1:K]
        @test fa.fbd.mu ≈ vec(mean(F; dims = 1)) .* ppy
        @test fa.fbd.mu_contrib ≈ vec(mean(G .* F; dims = 1)) .* ppy
        _, fidx = PO.attribution_family_index(rr.fam)
        @test fa.fmbd.exposure_std ≈ [std(vec(sum(G[:, i]; dims = 2))) for i in fidx]
    end
    @testset "Each asset row reads the model return of the asset" begin
        A = S .+ E
        @test fa.abd.weight ≈ vec(mean(W; dims = 1))
        @test fa.abd.weight_std ≈ vec(std(W; dims = 1))
        # `ddof` sets the divisor of the weight spread alone (#1515).
        fa0 = factor_attribution(Wh, pr, ret; assets = true, ppy = ppy, ddof = 0)
        @test fa0.abd.weight_std ≈ vec(std(W; dims = 1, corrected = false))
        @test fa0.abd.weight_std ≈ fa.abd.weight_std .* sqrt((n - 1) / n)
        @test fa0.fbd.exposure_std == fa.fbd.exposure_std
        @test fa0.sys.vol_contrib == fa.sys.vol_contrib
        @test fa0.abd.vol_contrib == fa.abd.vol_contrib
        @test_throws DomainError factor_attribution(Wh, pr, ret; ddof = -1)
        @test_throws DomainError factor_attribution(Wh, pr, ret; ddof = n)
        @test_throws DomainError factor_attribution(Wh, pr, ret, n; ddof = n)
        @test fa.abd.sys_vol_contrib ≈
              [cv(W[:, i] .* S[:, i]) / sig for i in 1:N] .* sqrt(ppy)
        @test fa.abd.sys_mu_contrib ≈ vec(mean(W .* S; dims = 1)) .* ppy
        @test fa.abd.idio_vol_contrib ≈
              [cv(W[:, i] .* E[:, i]) / sig for i in 1:N] .* sqrt(ppy)
        @test fa.abd.idio_mu_contrib ≈ vec(mean(W .* E; dims = 1)) .* ppy
        # The standalone numbers read the active pairs of the asset alone. An asset with fewer
        # than two has no volatility and no correlation, and one with none has no mean.
        a(i) = A[act[:, i], i]
        ra(i) = r[act[:, i]]
        @test isapprox(fa.abd.vol, [std(a(i)) for i in 1:N] .* sqrt(ppy); nans = true)
        @test isapprox(fa.abd.corr, [std(a(i)) > 0 ? cor(a(i), ra(i)) : NaN for i in 1:N];
                       nans = true)
        @test fa.abd.vol_contrib ≈ [cv(W[:, i] .* A[:, i]) / sig for i in 1:N] .* sqrt(ppy)
        @test fa.abd.pct_var ≈ [cv(W[:, i] .* A[:, i]) / sig^2 for i in 1:N]
        @test isapprox(fa.abd.mu, [mean(a(i)) for i in 1:N] .* ppy; nans = true)
        @test fa.abd.mu_contrib ≈ vec(mean(W .* A; dims = 1)) .* ppy
    end
    @testset "Each asset-by-factor entry is one term of the systematic return" begin
        pnl(i, k) = [W[j, i] * B[j][i, k] * F[j, k] for j in 1:n]
        @test fa.afc.vol_contrib ≈ [cv(pnl(i, k)) / sig * sqrt(ppy) for i in 1:N, k in 1:K]
        @test fa.afc.mu_contrib ≈ [mean(pnl(i, k)) * ppy for i in 1:N, k in 1:K]
    end
end

# A number type the weights carry reaches every number a realised attribution reports, and so does
# a narrower one: the types come from the data, never from the annualisation or a division.
@testset "The number type of the data reaches every field" begin
    pr, rd = fa_prior()
    w = fa_weights(pr)
    ret = fa_net_returns(w, pr, rd)
    Wb = repeat(transpose(BigFloat.(w)), length(ret))
    fa = factor_attribution(Wb, pr, ret; assets = true, se = true)
    for v in (fa.fbd.exposure, fa.fbd.vol_contrib, fa.fbd.mu_se, fa.fmbd.mu_se,
              fa.abd.sys_vol_contrib, fa.abd.idio_vol_contrib, fa.afc.vol_contrib,
              fa.afc.mu_contrib, [fa.sys.vol_contrib, fa.idio.vol_contrib, fa.sys.mu_se])
        @test eltype(v) == BigFloat
    end
    # The sandwich fixture below in Float32, with a currency factor: the errors stay Float32,
    # and the currency row and family carry a Float32 NaN.
    Ms = Array{Float32, 3}(undef, 3, 2, 2)
    Ms[:, :, 1] = [1 0.5; 1 -0.5; 1 1.5]
    Ms[:, :, 2] = [1 0.4; 1 -0.6; 1 1.2]
    f = Float32[0.01 0.02; -0.005 0.03]
    eps = Float32[0.001 -0.002 0.0015; -0.0005 0.001 -0.0008]
    rw = Float32[0.4 0.35 0.25; 0.3 0.45 0.25]
    vs = Float32[1.0e-4 2.0e-4 1.5e-4; 1.2e-4 1.8e-4 1.6e-4]
    csr = CrossSectionalRegression(; f = f[:, 1:1], eps = eps, n = [3, 3])
    rr = CrossSectionalFactorModel(; M = Ms[:, :, 2], b = Float32[0.001, 0.0005, 0.0012],
                                   csr = csr, Ms = Ms, vs = vs,
                                   esigma = Float32[1.2e-4, 1.8e-4, 1.6e-4], rw = rw,
                                   bw = rw, nf = ["market", "usd"],
                                   fam = ["market", "currency"], lag = 0, fx = f[:, 2:2])
    X = Float32[0.011 0.003 0.02; 0.004 0.012 0.009]
    f_pr = LowOrderPrior(; X = f, mu = vec(mean(f; dims = 1)), sigma = cov(f))
    p32 = LowOrderPrior(; X = X, mu = rr.M * f_pr.mu .+ rr.b,
                        sigma = rr.M * f_pr.sigma * transpose(rr.M) + Diagonal(rr.esigma),
                        rr = rr, f_pr = f_pr)
    f32 = factor_attribution(Float32[0.5, 0.3, 0.2], p32, X; se = true, assets = true)
    # The volatilities scale by the square root of `ppy`, which is taken in the type of the
    # data, so the default integer `ppy` does not widen them.
    for v in ([f32.total.vol, f32.sys.vol, f32.sys.vol_contrib, f32.unattr.vol_contrib],
              f32.fbd.vol, f32.fbd.vol_contrib, f32.abd.vol, f32.abd.vol_contrib,
              f32.afc.vol_contrib)
        @test eltype(v) == Float32
    end
    @test typeof(f32.sys.mu_se) == Float32
    @test eltype(f32.fbd.mu_se) == Float32
    @test eltype(f32.fmbd.mu_se) == Float32
    @test isnan(f32.fbd.mu_se[2])
    @test isnan(f32.fmbd.mu_se[1])
end

@testset "A collinear cross-section takes the pseudo-inverse" begin
    # The market intercept is the sum of the one-hot industry block, so the Gram matrix of every
    # observation is rank-deficient and the sandwich falls back to the pseudo-inverse. The answer is
    # the minimum-norm one, so it is finite; a plain solve would return an arbitrarily large number.
    PO = PortfolioOptimisers
    # The sandwich reads the idiosyncratic variance of every pair of the regression, so a history
    # inside the warm-up of the default variance estimate has no standard error (#1388). An
    # estimate with no warm-up states every variance.
    pr0, rd = fa_prior()
    @test isnan(factor_attribution(fa_weights(pr0), pr0, rd.X; se = true).sys.mu_se)
    pr, rd = fa_prior(; ve = FA_VE1)
    w = fa_weights(pr)
    al = PO.attribution_align(PO.attribution_block_arrays(pr.rr, pr), size(rd.X, 1))
    G = transpose(view(al.B, :, :, 1)) * Diagonal(view(al.rw, 1, :)) * view(al.B, :, :, 1)
    @test PO.cross_sectional_rank(G) < size(G, 2)
    fa = factor_attribution(w, pr, rd.X; se = true)
    @test isfinite(fa.sys.mu_se)
    @test fa.sys.mu_se == fa.idio.mu_se
    @test all(isfinite, fa.fbd.mu_se)
    @test all(isfinite, fa.fmbd.mu_se)
    # The error of a mean return contribution is small beside the contribution itself.
    @test fa.sys.mu_se < 1
end

@testset "#3071: a series that is constant to round-off has no volatility" begin
    PO = PortfolioOptimisers
    pr, rd = fa_prior()
    w = fa_weights(pr)
    ulp(T) = [isodd(t) ? 0.3 / 1000 : (0.1 + 0.2) / 1000 for t in 1:T]
    # A portfolio with no volatility has no attribution, as an exactly constant one.
    T = size(rd.X, 1)
    @test std(ulp(T)) > 0
    @test_throws DomainError factor_attribution(w, pr, fill(3e-4, T))
    @test_throws DomainError factor_attribution(w, pr, ulp(T))
    # A factor and an asset with no volatility have no correlation with the portfolio.
    blk = PO.attribution_block_arrays(pr.rr, pr)
    al = PO.attribution_align(blk, T)
    n = length(al.rows)
    i = findfirst(!iszero, w)
    k = 2
    ret = fa_net_returns(w, pr, rd)[al.rows]
    # Cash from its prices has the round-off of a price ratio, which the bound of a coefficient
    # does not cover.
    p = 100 .* 1.0003 .^ (0:n)
    cash = p[2:end] ./ p[1:(end - 1)] .- 1
    @test PO.sample_mean_std(cash)[2] > 0
    al.B[i, :, :] .= 0
    for flat in (ulp(n), cash)
        al.f[:, k] .= flat
        al.eps[:, i] .= flat
        fa = PO.realised_attribution(w, ret, al, blk.fam, true, false, 1,
                                     PO.attribution_weight_moments(w, 1, n),
                                     PO.EntrywiseUnknown())
        @test iszero(fa.fbd.vol[k]) && isnan(fa.fbd.corr[k])
        @test count(isnan, fa.fbd.corr) == 1
        @test iszero(fa.abd.vol[i]) && isnan(fa.abd.corr[i])
        @test fa.abd.mu[i] ≈ 3e-4
    end
    # A component with no volatility has no covariance and no correlation either.
    c = PO.attribution_series_component(ulp(n), ret .- mean(ret), std(ret),
                                        PO.attribution_scale(12), nothing)
    @test iszero(c.vol) && iszero(c.vol_contrib) && iszero(c.pct_var) && isnan(c.corr)
    @test c.mu_contrib ≈ 12 * 3e-4
    # A component of a portfolio that the factors span is a difference of returns: its entries are
    # the round-off of those returns, and they correlate with nothing.
    c = PO.attribution_series_component([isodd(t) ? 3e-17 : -1e-17 for t in 1:n],
                                        ret .- mean(ret), std(ret),
                                        PO.attribution_scale(12), nothing)
    @test iszero(c.vol) && iszero(c.vol_contrib) && isnan(c.corr)
end

# Two rules of the user. The first calls every series constant. The second calls constant every
# series but the one whose largest absolute entry it holds.
struct FaEverySeriesConstant <: PortfolioOptimisers.AbstractConstantSeriesRule end
function PortfolioOptimisers.round_off_bound(::FaEverySeriesConstant, a::Number, ::Number,
                                             ::Integer)
    return typemax(a)
end
struct FaOneSeriesVaries{T} <: PortfolioOptimisers.AbstractConstantSeriesRule
    a::T
end
function PortfolioOptimisers.round_off_bound(rule::FaOneSeriesVaries, a::Number, ::Number,
                                             ::Integer)
    return a == rule.a ? -one(a) : typemax(a)
end

@testset "#3071: the rule of a constant series reaches every series of the attribution" begin
    PO = PortfolioOptimisers
    pr, rd = fa_prior()
    w = fa_weights(pr)
    ret = fa_net_returns(w, pr, rd)
    rows = PO.attribution_align(PO.attribution_block_arrays(pr.rr, pr), length(ret)).rows
    n = length(rows)
    # The portfolio itself: each route refuses it, as it refuses a constant one.
    every = FaEverySeriesConstant()
    @test_throws DomainError factor_attribution(w, pr, ret; constant = every)
    @test_throws DomainError factor_attribution(w, pr, ret, n; constant = every)
    @test_throws DomainError factor_attribution(w, pr, rd; constant = every)
    @test_throws DomainError factor_attribution(w, pr, rd.X, nothing; constant = every)
    # The rule leaves the portfolio alone, and calls each part of it constant.
    rule = FaOneSeriesVaries(maximum(abs, ret[rows]))
    fa = factor_attribution(w, pr, ret; assets = true)
    fc = factor_attribution(w, pr, ret; assets = true, constant = rule)
    fr = only(factor_attribution(w, pr, ret, n; assets = true, constant = rule))
    @test all(>(0), fa.fbd.vol) && fa.sys.vol > 0 && fa.idio.vol > 0
    @test any(>(0), fa.abd.vol)
    for f in (fc, fr)
        @test f.total.vol ≈ fa.total.vol
        for c in (f.sys, f.idio, f.unattr)
            @test iszero(c.vol) && iszero(c.vol_contrib) && isnan(c.corr)
        end
        @test all(iszero, f.fbd.vol) && all(isnan, f.fbd.corr)
        # An asset with no active pair has no volatility at all.
        @test all(v -> iszero(v) || isnan(v), f.abd.vol) && all(isnan, f.abd.corr)
        @test any(iszero, f.abd.vol)
    end
    # In `Float32` the bound that grows with the count of the entries reaches a portfolio with
    # a small volatility, and the default keeps it.
    x = Float32.(1e-4 .+ 1e-6 .* sin.(1:length(ret)))
    @test factor_attribution(w, pr, x).total.vol > 0
    @test_throws DomainError factor_attribution(w, pr, x; constant = EntryCountRoundOff())
    # The predicted methods read no series, so they take no rule.
    @test_throws MethodError factor_attribution(w, pr; constant = PriceRatioRoundOff())
end

@testset "The remainder holds the intercept, the fee and the drift" begin
    PO = PortfolioOptimisers
    pr, rd = fa_prior()
    w = fa_weights(pr)
    plain = factor_attribution(w, pr, rd.X)
    # A fee lowers every net return by a constant, so it moves the mean of the remainder by exactly
    # that constant and leaves every other component alone.
    fees = Fees(; l = 0.01)
    fee = factor_attribution(w, pr, rd.X, fees)
    @test fee.sys.mu_contrib ≈ plain.sys.mu_contrib
    @test fee.idio.mu_contrib ≈ plain.idio.mu_contrib
    @test fee.unattr.mu_contrib ≈
          plain.unattr.mu_contrib + fee.total.mu_contrib - plain.total.mu_contrib
    @test fee.sys.mu_contrib + fee.idio.mu_contrib + fee.unattr.mu_contrib ≈
          fee.total.mu_contrib
    # The per-observation intercept of the fit is not in `eps`, so its share is in the remainder.
    @test !isnothing(pr.rr.csr)
    @test abs(plain.unattr.mu_contrib) > 0
end

@testset "The rolling methods" begin
    PO = PortfolioOptimisers
    pr, rd = fa_prior()
    w = fa_weights(pr)
    ret = fa_net_returns(w, pr, rd)
    al = PO.attribution_align(PO.attribution_block_arrays(pr.rr, pr), length(ret))
    T = length(al.rows)
    @testset "One window over the whole aligned history is the single-window call" begin
        roll = factor_attribution(w, pr, rd.X, T)
        one = factor_attribution(w, pr, rd.X; assets = true)
        @test isa(roll, Vector{<:FactorAttributionResult})
        @test isone(length(roll))
        @test roll[1].total.vol_contrib ≈ one.total.vol_contrib
        @test roll[1].total.mu_contrib ≈ one.total.mu_contrib
        @test roll[1].fbd.vol_contrib ≈ one.fbd.vol_contrib
    end
    @testset "The i-th window's total is the mean and the spread of that window" begin
        window = 30
        roll = factor_attribution(w, pr, rd.X, window)
        @test length(roll) == T - window + 1
        aret = view(ret, al.rows)
        for (j, t) in enumerate(window:T)
            slice = view(aret, (t - window + 1):t)
            @test roll[j].total.mu_contrib ≈ mean(slice)
            @test roll[j].total.vol_contrib ≈ std(slice)
            @test roll[j].sys.vol_contrib +
                  roll[j].idio.vol_contrib +
                  roll[j].unattr.vol_contrib ≈ roll[j].total.vol_contrib
        end
    end
    @testset "The stride skips windows without moving them" begin
        every = factor_attribution(w, pr, rd.X, 30)
        third = factor_attribution(w, pr, rd.X, 30; step = 3)
        @test length(third) == length(30:3:T)
        @test third[1].total.mu_contrib ≈ every[1].total.mu_contrib
        @test third[2].total.mu_contrib ≈ every[4].total.mu_contrib
    end
    @testset "Every realised form carries the same rolling twin" begin
        a = factor_attribution(w, pr, rd.X, 30)
        b = factor_attribution(w, pr, rd.X, nothing, 30)
        c = factor_attribution(w, pr, ReturnsResult(; nx = rd.nx, X = rd.X), 30)
        d = factor_attribution(repeat(transpose(w), length(ret)), pr, ret, 30)
        for other in (b, c, d)
            @test length(other) == length(a)
            @test other[end].total.vol_contrib ≈ a[end].total.vol_contrib
        end
    end
end

@testset "The standard errors match a direct sandwich" begin
    PO = PortfolioOptimisers
    # A hand-built block with no lag, two observations and two factors, so the sandwich is small
    # enough to write out beside the verb's own answer.
    M = [1.0 0.5; 1.0 -0.5; 1.0 1.5]
    Ms = Array{Float64, 3}(undef, 3, 2, 2)
    Ms[:, :, 1] = M
    Ms[:, :, 2] = [1.0 0.4; 1.0 -0.6; 1.0 1.2]
    f = [0.01 0.02; -0.005 0.03]
    eps = [0.001 -0.002 0.0015; -0.0005 0.001 -0.0008]
    rw = [0.4 0.35 0.25; 0.3 0.45 0.25]
    vs = [1.0e-4 2.0e-4 1.5e-4; 1.2e-4 1.8e-4 1.6e-4]
    csr = CrossSectionalRegression(; f = f, eps = eps, n = [3, 3])
    rr = CrossSectionalFactorModel(; M = Ms[:, :, 2], b = [0.001, 0.0005, 0.0012],
                                   csr = csr, Ms = Ms, vs = vs,
                                   esigma = [1.2e-4, 1.8e-4, 1.6e-4], rw = rw, bw = rw,
                                   nf = ["market", "style"], fam = ["market", "style"],
                                   lag = 0)
    X = [0.011 0.003 0.02; 0.004 0.012 0.009]
    fmu = vec(mean(f; dims = 1))
    fsig = cov(f)
    f_pr = LowOrderPrior(; X = f, mu = fmu, sigma = fsig)
    mu = rr.M * fmu .+ rr.b
    sigma = rr.M * fsig * transpose(rr.M) + Diagonal(rr.esigma)
    pr = LowOrderPrior(; X = X, mu = mu, sigma = sigma, rr = rr, f_pr = f_pr)
    w = [0.5, 0.3, 0.2]
    fa = factor_attribution(w, pr, X; se = true)
    # The sandwich of each observation, written out: `G^-1 B' W Omega W B G^-1`.
    scale = 1 / 2
    g = [transpose(Ms[:, :, t]) * w for t in 1:2]
    V = map(1:2) do t
        B = Ms[:, :, t]
        W = Diagonal(rw[t, :])
        G = transpose(B) * W * B
        S = transpose(B) * Diagonal(rw[t, :] .^ 2 .* vs[t, :]) * B
        Gi = inv(G)
        return Gi * S * transpose(Gi)
    end
    @test fa.sys.mu_se ≈ scale * sqrt(sum(dot(g[t], V[t], g[t]) for t in 1:2))
    @test fa.idio.mu_se == fa.sys.mu_se
    @test fa.fbd.mu_se ≈
          [scale * sqrt(sum(g[t][k]^2 * V[t][k, k] for t in 1:2)) for k in 1:2]
    @test isnothing(fa.unattr.mu_se)
    @test isnothing(fa.total.mu_se)
    @testset "A family's error reads its whole covariance block" begin
        labels, fidx = PortfolioOptimisers.attribution_family_index(["market", "style"])
        @test labels == ["market", "style"]
        @test fa.fmbd.mu_se ≈ [scale *
                               sqrt(sum(dot(view(g[t], i), view(V[t], i, i), view(g[t], i)) for t in 1:2))
                               for i in fidx]
    end
    @testset "Annualisation scales the errors as it scales a mean" begin
        b = factor_attribution(w, pr, X; se = true, ppy = 12)
        @test b.sys.mu_se ≈ 12 * fa.sys.mu_se
        @test b.fbd.mu_se ≈ 12 * fa.fbd.mu_se
    end
    @testset "An observed factor carries no estimation uncertainty" begin
        # The block states the observed factor through `fx`, whatever its family label.
        cur = CrossSectionalFactorModel(; M = rr.M, b = rr.b,
                                        csr = CrossSectionalRegression(; f = csr.f[:, 1:1],
                                                                       eps = csr.eps,
                                                                       n = csr.n), Ms = Ms,
                                        vs = vs, esigma = rr.esigma, rw = rw, bw = rw,
                                        nf = ["market", "usd"],
                                        fam = ["market", "currency"], lag = 0,
                                        fx = csr.f[:, 2:2])
        prc = LowOrderPrior(; X = X, mu = mu, sigma = sigma, rr = cur, f_pr = f_pr)
        fc = factor_attribution(w, prc, X; se = true)
        @test isnan(fc.fbd.mu_se[2])
        @test isfinite(fc.fbd.mu_se[1])
        @test fc.fmbd.labels == ["currency", "market"]
        @test isnan(fc.fmbd.mu_se[1])
        @test isfinite(fc.fmbd.mu_se[2])
        # The currency factor leaves the regression, so the systematic error is the market's alone.
        @test isfinite(fc.sys.mu_se)
    end
    @testset "An unknown variance follows the rule of the unstated kind (#2229)" begin
        # One pair of the regression is in the warm-up of its variance.
        vsn = copy(vs)
        vsn[2, 3] = NaN
        rrn = CrossSectionalFactorModel(; M = rr.M, b = rr.b, csr = csr, Ms = Ms, vs = vsn,
                                        esigma = rr.esigma, rw = rw, bw = rw,
                                        nf = ["market", "style"], fam = ["market", "style"],
                                        lag = 0)
        prn = LowOrderPrior(; X = X, mu = mu, sigma = sigma, rr = rrn, f_pr = f_pr)
        fe = factor_attribution(w, prn, X; se = true)
        @test isnan(fe.sys.mu_se)
        @test all(isnan, fe.fbd.mu_se)
        # The leverage kind does not read the variance of a pair in the warm-up.
        fl = factor_attribution(w, prn, X; se = true,
                                unknown = KindwiseUnknown(; leverage = ZeroUnknown()))
        @test isnan(fl.sys.mu_se)
        # Under `ZeroUnknown` the variance is zero: the direct sandwich with that entry at zero.
        vs0 = ifelse.(isnan.(vsn), 0.0, vsn)
        V0 = map(1:2) do t
            B = Ms[:, :, t]
            G = transpose(B) * Diagonal(rw[t, :]) * B
            S = transpose(B) * Diagonal(rw[t, :] .^ 2 .* vs0[t, :]) * B
            Gi = inv(G)
            return Gi * S * transpose(Gi)
        end
        fz = factor_attribution(w, prn, X; se = true, unknown = ZeroUnknown())
        @test fz.sys.mu_se ≈ scale * sqrt(sum(dot(g[t], V0[t], g[t]) for t in 1:2))
        @test fz.fbd.mu_se ≈
              [scale * sqrt(sum(g[t][k]^2 * V0[t][k, k] for t in 1:2)) for k in 1:2]
        @test fz.sys.mu_se < fa.sys.mu_se
        fk = factor_attribution(w, prn, X; se = true,
                                unknown = KindwiseUnknown(; unstated = ZeroUnknown()))
        @test fk.sys.mu_se == fz.sys.mu_se
        @test fk.fbd.mu_se == fz.fbd.mu_se
    end
    @testset "The decomposition of the fixture is exact, and its remainder is the intercept" begin
        @test fa.sys.vol_contrib + fa.idio.vol_contrib + fa.unattr.vol_contrib ≈
              fa.total.vol_contrib
        @test fa.sys.mu_contrib + fa.idio.mu_contrib + fa.unattr.mu_contrib ≈
              fa.total.mu_contrib
    end
end

@testset "A static loadings block needs no alignment" begin
    PO = PortfolioOptimisers
    M = [1.0 0.5; 1.0 -0.5; 1.0 1.5]
    f = [0.01 0.02; -0.005 0.03; 0.002 -0.01]
    eps = [0.001 -0.002 0.0015; -0.0005 0.001 -0.0008; 0.0002 0.0003 -0.0004]
    csr = CrossSectionalRegression(; f = f, eps = eps, n = [3, 3, 3])
    rr = CrossSectionalFactorModel(; M = M, b = [0.001, 0.0005, 0.0012], csr = csr,
                                   esigma = [1.2e-4, 1.8e-4, 1.6e-4])
    fmu = vec(mean(f; dims = 1))
    fsig = cov(f)
    f_pr = LowOrderPrior(; X = f, mu = fmu, sigma = fsig)
    mu = M * fmu .+ rr.b
    sigma = M * fsig * transpose(M) + Diagonal(rr.esigma)
    X = f * transpose(M) .+ eps
    pr = LowOrderPrior(; X = X, mu = mu, sigma = sigma, rr = rr, f_pr = f_pr)
    w = [0.5, 0.3, 0.2]
    @test PO.attribution_exposures(rr) === M
    @test iszero(PO.attribution_lag(rr))
    fa = factor_attribution(w, pr, X; assets = true)
    @test length(PO.attribution_align(PO.attribution_block_arrays(rr, pr), 3).rows) == 3
    # A static block reconstructs the returns exactly, so nothing is left over.
    @test abs(fa.unattr.pct_var) < 1e-12
    @test sum(fa.fbd.vol_contrib) ≈ fa.sys.vol_contrib
    @test sum(fa.abd.sys_vol_contrib) ≈ fa.sys.vol_contrib
    @test fa.fbd.exposure ≈ transpose(M) * w
    # The exposures do not move, so their spread is zero.
    @test maximum(abs, fa.fbd.exposure_std) < 1e-14
    @test isnothing(fa.fmbd)
end

@testset "A time-series FactorPrior block decomposes the same way" begin
    PO = PortfolioOptimisers
    @testset "The five reads answer the block, and the two series answer the carrier" begin
        pr, _ = fa_ts_prior()
        rr = pr.rr
        @test isa(rr, Regression)
        @test PO.attribution_idiosyncratic_covariance(rr) === rr.esigma
        @test PO.attribution_exposures(rr) === rr.M
        @test iszero(PO.attribution_lag(rr))
        @test PO.attribution_factor_returns(rr, pr) === pr.f_pr.X
        # `pr.X` is the reconstruction `F * M' .+ b'`, so the difference against the returns the
        # carrier was fitted on is the residual series the lift measured its variances from.
        eps = PO.attribution_idiosyncratic_returns(rr, pr)
        @test eps == pr.o_X - pr.X
        @test vec(var(eps; dims = 1)) ≈ rr.esigma
        # A `Regression` carries no family, no regression weighting and no variance history, so
        # the four optional reads answer through the root.
        @test isnothing(PO.attribution_families(rr))
        @test isnothing(PO.attribution_family_basis(rr))
        @test isnothing(PO.attribution_regression_weights(rr))
        @test isnothing(PO.attribution_idiosyncratic_variances(rr))
    end
    @testset "The predicted totals are the prior's own moments" begin
        pr, _ = fa_ts_prior()
        w = fa_ts_weights(pr)
        fa = factor_attribution(w, pr; assets = true)
        @test !fa.realised
        @test fa.total.vol ≈ expected_risk(StandardDeviation(), w, pr)
        @test fa.total.mu_contrib ≈ expected_return(ArithmeticReturn(), w, pr)
        @test fa.sys.vol_contrib + fa.idio.vol_contrib + fa.unattr.vol_contrib ≈
              fa.total.vol_contrib
        @test fa.sys.mu_contrib + fa.idio.mu_contrib + fa.unattr.mu_contrib ≈
              fa.total.mu_contrib
        @test fa.sys.pct_var + fa.idio.pct_var + fa.unattr.pct_var ≈ one(fa.total.pct_var)
        # `M * F * M' + Diagonal(esigma)` is the carrier's own covariance, so nothing is left.
        @test abs(fa.unattr.pct_var) < 1e-12
        # The block names no family, so the family axis is absent rather than empty.
        @test isnothing(fa.fmbd)
        @test sum(fa.fbd.vol_contrib) ≈ fa.sys.vol_contrib
        @test sum(fa.abd.sys_vol_contrib) ≈ fa.sys.vol_contrib
        @test sum(fa.abd.idio_vol_contrib) ≈ fa.idio.vol_contrib
        # The loadings do not move, so the exposure is the static loadings against the weights.
        @test fa.fbd.exposure ≈ transpose(pr.rr.M) * w
        @test isnothing(fa.fbd.exposure_std)
    end
    @testset "The factor rows differ from factor_risk_contribution by the leakage alone" begin
        pr, _ = fa_ts_prior()
        w = fa_ts_weights(pr)
        fa = factor_attribution(w, pr)
        M, F = pr.rr.M, pr.f_pr.sigma
        D = Diagonal(pr.rr.esigma)
        K = size(M, 2)
        sigma_p = sqrt(dot(w, pr.sigma, w))
        # The docstring of `factor_attribution` states the term in closed form: the Euler share
        # of `factor_risk_contribution` carries `(M' w)_k * (pinv(M) * D * w)_k / sigma_P` on top
        # of this decomposition's, and this decomposition holds it in the idiosyncratic component.
        leak = (transpose(M) * w) .* (pinv(M) * D * w) ./ sigma_p
        frc = factor_risk_contribution(StandardDeviation(), w, pr)
        @test length(frc) == K + 1
        @test maximum(abs, frc[1:K] - leak - fa.fbd.vol_contrib) < 1e-12
        # The term is not zero on this fit, so the two really do disagree.
        @test maximum(abs, frc[1:K] - fa.fbd.vol_contrib) > 1e-8
    end
    @testset "Under rsd = false the block carries no residual variance" begin
        pr, rd = fa_ts_prior(; rsd = false)
        w = fa_ts_weights(pr)
        @test isnothing(pr.rr.esigma)
        @test iszero(PO.attribution_idiosyncratic_covariance(pr.rr))
        fa = factor_attribution(w, pr; assets = true)
        # The carrier's covariance carries no residual block either, so the systematic component
        # reaches the total on its own and the remainder stays at rounding level.
        @test iszero(fa.idio.vol)
        @test iszero(fa.idio.vol_contrib)
        @test iszero(fa.idio.pct_var)
        @test all(iszero, fa.abd.idio_vol_contrib)
        @test fa.sys.pct_var ≈ one(fa.sys.pct_var)
        @test abs(fa.unattr.pct_var) < 1e-12
        # The intercept is a mean and not a variance, so the idiosyncratic mean survives.
        @test fa.idio.mu_contrib ≈ dot(w, pr.rr.b)
        # The leakage is `pinv(M) * D * w`, and `D` is zero, so the two decompositions agree.
        K = size(pr.rr.M, 2)
        frc = factor_risk_contribution(StandardDeviation(), w, pr)
        @test maximum(abs, frc[1:K] - fa.fbd.vol_contrib) < 1e-12
        # `rsd` sizes the predicted residual block alone. The realised idiosyncratic series is
        # measured from the returns, so it survives `rsd = false` unchanged.
        far = factor_attribution(w, pr, rd.X)
        @test far.idio.vol > zero(far.idio.vol)
        @test far.idio.vol ≈ factor_attribution(w, first(fa_ts_prior()), rd.X).idio.vol
    end
    @testset "The realised components sum to the total on the caller's returns" begin
        for rsd in (true, false)
            pr, rd = fa_ts_prior(; rsd = rsd)
            w = fa_ts_weights(pr)
            fa = factor_attribution(w, pr, rd.X; assets = true)
            @test fa.realised
            @test fa.total.mu_contrib ≈ mean(rd.X * w)
            @test fa.total.vol ≈ std(rd.X * w)
            @test fa.sys.vol_contrib + fa.idio.vol_contrib + fa.unattr.vol_contrib ≈
                  fa.total.vol_contrib
            @test fa.sys.mu_contrib + fa.idio.mu_contrib + fa.unattr.mu_contrib ≈
                  fa.total.mu_contrib
            @test fa.sys.pct_var + fa.idio.pct_var + fa.unattr.pct_var ≈
                  one(fa.total.pct_var)
            @test sum(fa.fbd.vol_contrib) ≈ fa.sys.vol_contrib
            @test sum(fa.abd.sys_vol_contrib) ≈ fa.sys.vol_contrib
            # The model reconstructs the returns exactly, so the remainder is rounding.
            @test abs(fa.unattr.pct_var) < 1e-12
        end
    end
    @testset "A static block needs no alignment, no family axis and no standard error" begin
        pr, rd = fa_ts_prior()
        w = fa_ts_weights(pr)
        T = size(rd.X, 1)
        # The lag is zero, so the aligned history is the whole of the caller's series.
        @test PO.attribution_align(PO.attribution_block_arrays(pr.rr, pr), T).rows == 1:T
        fa = factor_attribution(w, pr, rd.X)
        @test isnothing(fa.fmbd)
        @test isnothing(fa.sys.mu_se)
        @test isnothing(fa.fbd.mu_se)
        # `se = true` reads the regression weights and the idiosyncratic variance history, and a
        # `Regression` keeps neither, so the sandwich names the first it cannot read.
        @test_throws PO.IsNothingError factor_attribution(w, pr, rd.X; se = true)
        # The returns move even though the loadings do not, so the rolling twin still rolls.
        fas = factor_attribution(w, pr, rd.X, 30)
        @test length(fas) == T - 30 + 1
        @test fas[end].total.mu_contrib ≈ mean(view(rd.X, (T - 29):T, :) * w)
        @test fas[end].total.vol ≈ std(view(rd.X, (T - 29):T, :) * w)
    end
    @testset "A carrier that stored no original returns is refused by name" begin
        pr, rd = fa_ts_prior()
        w = fa_ts_weights(pr)
        stub = LowOrderPrior(; X = pr.X, mu = pr.mu, sigma = pr.sigma, rr = pr.rr,
                             f_pr = pr.f_pr)
        @test isnothing(stub.o_X)
        # `original_X` falls back to `X` on such a carrier, so the residual series would be zero
        # at every observation rather than missing, which is why the read refuses instead.
        @test_throws PO.IsNothingError factor_attribution(w, stub, rd.X)
        # The predicted side reads no series, so it answers as it did.
        @test isa(factor_attribution(w, stub), FactorAttributionResult)
    end
end

@testset "The entry points that read an optimisation result" begin
    PO = PortfolioOptimisers
    pr, rd = fa_prior()
    w = fa_weights(pr)
    res = NaiveOptimisationResult(; pr = pr, wb = nothing, retcode = OptimisationSuccess(),
                                  w = w, fb = nothing)
    @testset "A result carries its own weights and its own prior" begin
        @test factor_attribution(res, pr).sys.vol_contrib ≈
              factor_attribution(w, pr).sys.vol_contrib
        @test factor_attribution(res).sys.vol_contrib ≈
              factor_attribution(w, pr).sys.vol_contrib
        rdr = ReturnsResult(; nx = rd.nx, X = rd.X)
        @test factor_attribution(res, pr, rdr).sys.vol_contrib ≈
              factor_attribution(w, pr, rd.X).sys.vol_contrib
        @test length(factor_attribution(res, pr, rdr, 30)) ==
              length(factor_attribution(w, pr, rd.X, 30))
    end
    @testset "A cross-validation's folds stack into one weight history" begin
        ret = fa_net_returns(w, pr, rd)
        T = length(ret)
        h = T ÷ 2
        folds = [PredictionResult(; res = res,
                                  rd = PredictionReturnsResult(; nx = rd.nx,
                                                               X = collect(view(ret, r)),
                                                               ts = nothing))
                 for r in (1:h, (h + 1):T)]
        mpred = MultiPeriodPredictionResult(; pred = folds)
        W, mret = PO.attribution_prediction_history(mpred)
        @test size(W) == (T, length(w))
        @test mret ≈ ret
        @test all(i -> view(W, :, i) == fill(w[i], T), eachindex(w))
        fa = factor_attribution(mpred, pr; assets = true)
        @test fa.sys.vol_contrib ≈ factor_attribution(w, pr, rd.X).sys.vol_contrib
        @test fa.total.mu_contrib ≈ factor_attribution(w, pr, rd.X).total.mu_contrib
        @test length(factor_attribution(mpred, pr, 30)) ==
              length(factor_attribution(w, pr, rd.X, 30))
    end
    @testset "A cross-validation's folds are matched to the block by their row key (#1493)" begin
        ret = fa_net_returns(w, pr, rd)
        T = length(ret)
        # The fit drops the first observation for the lag, and records the rows it covers.
        @test pr.rr.idx == 2:T
        @test pr.rr.ts == rd.ts[2:T]
        function fold(r; idx = r, ts = rd.ts[r])
            return PredictionResult(; res = res,
                                    rd = PredictionReturnsResult(; nx = rd.nx,
                                                                 X = collect(view(ret, r)),
                                                                 ts = ts), idx = idx)
        end
        folds(rs; kw...) = MultiPeriodPredictionResult(;
                                                       pred = [fold(r; kw...) for r in rs])
        # Data row `t` is block row `t - 1`, and its exposures are those of the row before.
        blk = PO.attribution_block_arrays(pr.rr, pr)
        function bare(rows, args...)
            br = rows .- 1
            return factor_attribution(repeat(transpose(w), length(rows)),
                                      blk.B[:, :, br .- blk.lag], blk.f[br, :],
                                      blk.eps[br, :], ret[rows], args...; lag = 0,
                                      fam = blk.fam)
        end
        gap(a, b) = maximum(abs,
                            [a.total.vol - b.total.vol;
                             a.sys.vol_contrib - b.sys.vol_contrib;
                             a.idio.vol_contrib - b.idio.vol_contrib;
                             a.sys.mu_contrib - b.sys.mu_contrib;
                             a.fbd.vol_contrib - b.fbd.vol_contrib])
        # Two folds that end ten rows before the block, which the tail rule refused. Each key
        # finds the same rows: both keys, the positions alone, the timestamps alone.
        rs = (21:40, 41:50)
        ref = bare(21:50)
        for m in (folds(rs), folds(rs; ts = nothing), folds(rs; idx = nothing))
            @test gap(factor_attribution(m, pr), ref) <= 1e-15
        end
        @test length(factor_attribution(folds(rs), pr, 10)) == length(bare(21:50, 10))
        # A series that names no row keeps the tail rule.
        @test_throws DimensionMismatch factor_attribution(folds(rs; idx = nothing,
                                                                ts = nothing), pr)
        # Data rows 1 and 2 have no exposures in the block, so a fold that starts there
        # leaves them out, and the attribution starts at row 3.
        fa1 = factor_attribution(folds((1:20, 21:40)), pr)
        @test gap(fa1, bare(3:40)) <= 1e-15
        @test fa1.total.vol ≈ std(ret[3:40]) rtol = 1e-14
        @test PO.attribution_series_key(folds(rs)).idx == 21:50
        @test PO.attribution_series_key(folds(rs)).ts == rd.ts[21:50]
        @test isnothing(PO.attribution_series_key(folds(rs; idx = nothing)).idx)
        # A whole-sample prediction names no fold, so it records no position.
        @test isnothing(predict(res, rd).idx)
    end
    @testset "The row match leaves out the edges and refuses a gap, a repeat and no overlap (#1493)" begin
        # Under a lag of one the first key has no exposures, so the aligned keys are 2, 3, 5, 6.
        bk = [1, 2, 3, 5, 6]
        @test PO.attribution_match_rows(bk, [1, 2, 3], 1) == (2:3, [1, 2])
        @test PO.attribution_match_rows(bk, [5, 6, 7], 1) == (1:2, [3, 4])
        d = rd.ts[bk]
        @test last(PO.attribution_match_rows(d, d[[3, 4]], 1)) == [2, 3]
        @test_throws DimensionMismatch PO.attribution_match_rows(bk, [7, 8], 1)
        # Key 4 lies between two rows of the block, which holds no row for it.
        @test_throws ArgumentError PO.attribution_match_rows(bk, [3, 4, 5], 1)
        @test_throws ArgumentError PO.attribution_match_rows(bk, [3, 3], 1)
        @test_throws ArgumentError PO.attribution_match_rows(bk, [5, 3], 1)
        # The timestamps come first, the positions next, and no shared key gives nothing.
        t = rd.ts[1:3]
        key(idx, ts) = PO.AttributionRowKey(idx, ts)
        @test PO.attribution_key_pair(key(1:3, t), key(4:6, t)).block == t
        @test PO.attribution_key_pair(key(1:3, nothing), key(4:6, t)).block == 1:3
        @test isnothing(PO.attribution_key_pair(key(nothing, nothing), key(4:6, t)))
        blk = PO.attribution_block_arrays(pr.rr, pr)
        @test_throws DimensionMismatch PO.attribution_key_align(blk, 5, key(1:4, nothing))
        # A FactorPrior block records the positions of its observations (#1495), and a block
        # built by hand records no key.
        tsr = first(fa_ts_prior()).rr
        k = PO.attribution_row_key(tsr)
        @test k.idx == 1:90 && isnothing(k.ts)
        k = PO.attribution_row_key(Regression(; M = tsr.M))
        @test isnothing(k.idx) && isnothing(k.ts)
    end
end

@testset "Every cross-validation scheme matches its folds to the block by their row key" begin
    PO = PortfolioOptimisers
    pr, rd = fa_prior()
    # The same panel with no timestamps, so the folds match the block by position alone.
    rdn = ReturnsResult(; nx = rd.nx, X = rd.X, nf = rd.nf, F = rd.F, pnl = rd.pnl)
    # A path that holds a Leverage-One Pair has a `NaN` split on both routes (#1579), and two
    # `NaN` are no gap.
    d(x, y) = isequal(x, y) ? zero(x) : x - y
    gap(a, b) = maximum(abs,
                        [d(a.total.vol, b.total.vol);
                         d(a.sys.vol_contrib, b.sys.vol_contrib);
                         d(a.idio.vol_contrib, b.idio.vol_contrib);
                         d(a.sys.mu_contrib, b.sys.mu_contrib);
                         d.(a.fbd.vol_contrib, b.fbd.vol_contrib)])
    # The one call on a path against the bare-array route over the data rows its folds name.
    # Data row `t` is block row `t - 1`, its exposures are those of the row before, and rows 1
    # and 2 have none, so the bare route starts at row 3.
    function path_gap(mp, prr)
        blk = PO.attribution_block_arrays(prr.rr, prr)
        W, ret = PO.attribution_prediction_history(mp)
        rows = reduce(vcat, p.idx for p in mp.pred)
        k = findall(>=(3), rows)
        br = rows[k] .- 1
        ref = factor_attribution(W[k, :], blk.B[:, :, br .- blk.lag], blk.f[br, :],
                                 blk.eps[br, :], ret[k]; lag = 0, fam = blk.fam,
                                 h1 = blk.h1[br, :])
        return gap(factor_attribution(mp, prr), ref)
    end
    opt = EqualWeighted()
    mr = MultipleRandomised(IndexWalkForward(15, 10); n_subsets = 2, subset_size = 8,
                            window_size = 50, seed = 1)
    cvs = (KFold(; n_folds = 3), IndexWalkForward(20, 10), HindsightSplit())
    @testset "A single path, $(nameof(typeof(cv))), timestamps $(!isnothing(data.ts))" for cv in
                                                                                           cvs,
                                                                                           data in
                                                                                           (rd,
                                                                                            rdn)

        mp = cross_val_predict(opt, data, cv)
        # Measured: a difference of exactly zero.
        @test path_gap(mp, pr) == 0
    end
    @testset "Each combinatorial path, timestamps $(!isnothing(data.ts))" for data in
                                                                              (rd, rdn)
        pop = cross_val_predict(opt, data,
                                CombinatorialCrossValidation(; n_folds = 4,
                                                             n_test_folds = 2))
        @test all(p -> path_gap(p, pr) == 0, pop.pred)
        # The population method attributes each path, one entry per path.
        fas = factor_attribution(pop, pr)
        @test length(fas) == length(pop.pred)
        @test [f.total.vol for f in fas] ==
              [factor_attribution(p, pr).total.vol for p in pop.pred]
        @test length.(factor_attribution(pop, pr, 10)) ==
              [length(factor_attribution(p, pr, 10)) for p in pop.pred]
    end
    @testset "Each randomised path against a prior on its own assets, timestamps $(!isnothing(data.ts))" for data in
                                                                                                             (rd,
                                                                                                              rdn)
        pop = cross_val_predict(opt, data, mr)
        pe = CrossSectionalFactorPrior(; lambda = 1, factors = fa_factors(), min_assets = 5)
        for p in pop.pred
            c = [findfirst(==(n), data.nx) for n in p.pred[1].rd.nx]
            prs = prior(pe, PO.port_opt_view(data, :, c))
            # The subset prior covers every row of the data, so the folds match it by row.
            @test prs.rr.idx == 2:size(data.X, 1)
            @test path_gap(p, prs) == 0
        end
        # A path holds 8 of the 20 assets, so the prior of the whole universe refuses it.
        @test_throws DimensionMismatch factor_attribution(pop, pr)
    end
end

@testset "The rule for an unknown entry, helper by helper (#1515)" begin
    PO = PortfolioOptimisers
    w = [0.5, 0.0, 0.5]
    # A held asset keeps its unknown entries under the entry rule, and no asset keeps them
    # when they read as zero.
    @test PO.attribution_unknown_keep(EntrywiseUnknown(), w) == [true, false, true]
    @test PO.attribution_unknown_keep(ZeroUnknown(), w) == falses(3)
    # The rest that a solver leaves near zero is no holding, and `tol` states the limit (#3309).
    wd = [0.5, 2.4e-7, 0.5]
    @test PO.attribution_unknown_keep(EntrywiseUnknown(), wd) == [true, false, true]
    @test PO.attribution_unknown_keep(EntrywiseUnknown(; tol = 0), wd) == trues(3)
    @test_throws DomainError EntrywiseUnknown(; tol = -1)
    keep = BitVector([true, false, false])
    A = [NaN 1.0; NaN 2.0; 3.0 NaN]
    @test isequal(PO.attribution_unknown_rows(A, keep), [NaN 1.0; 0.0 2.0; 3.0 0.0])
    v = [NaN, NaN, 1.0]
    @test isequal(PO.attribution_unknown_rows(v, keep), [NaN, 0.0, 1.0])
    @test isequal(PO.attribution_unknown_block(v, keep), [NaN, 0.0, 1.0])
    # A full block keeps an unknown entry only between two kept assets.
    E = fill(NaN, 3, 3)
    E[3, 3] = 2.0
    keep2 = BitVector([true, true, false])
    @test isequal(PO.attribution_unknown_block(E, keep2),
                  [NaN NaN 0.0; NaN NaN 0.0; 0.0 0.0 2.0])
    @test PO.attribution_standalone(EntrywiseUnknown(), A) === A
    @test isequal(PO.attribution_standalone(ZeroUnknown(), A), [0.0 1.0; 0.0 2.0; 3.0 0.0])
    # A contribution of an asset with no weight is zero, and the sign of a finite zero stays.
    C = [NaN -0.0; NaN NaN; 1.0 2.0]
    H = PO.attribution_held_entries(C, w)
    @test isequal(H, [NaN -0.0; 0.0 0.0; 1.0 2.0])
    @test occursin("`NaN`", PO.attribution_unknown_note(EntrywiseUnknown()))
    @test occursin("reads as zero", PO.attribution_unknown_note(ZeroUnknown()))
    # The realised standalone moments read the active pairs, or every observation.
    act = [true, false, true]
    @test PO.attribution_standalone_pairs(EntrywiseUnknown(), act) === act
    @test PO.attribution_standalone_pairs(ZeroUnknown(), act) == trues(3)
    # The active mask of the returns data.
    @test isnothing(PO.panel_active_cells(nothing))
    # A history that the block does not carry, and a stack with no family re-basis.
    @test isnothing(PO.attribution_finite(nothing))
    V = reshape(collect(1.0:12.0), 2, 2, 3)
    @test PO.expand_factor_covariance(nothing, V) === V
end
@testset "The refusals" begin
    PO = PortfolioOptimisers
    pr, rd = fa_prior()
    w = fa_weights(pr)
    # Issue #844: a holding in a non-investable asset takes the library's strictness policy.
    # The default warns and names the assets, which is what a walk-forward over a panel with a
    # delisting needs; `strict = true` keeps the refusal. Issue #1515: the rule `unknown` sets
    # the numbers, entry by entry, or with every unknown entry read as zero.
    @testset "A holding the prior could not estimate is warned about, and refused under strict" begin
        imsk = PO.investable_mask(pr)
        @test !isnothing(imsk)
        j = findfirst(!, imsk)
        bad = copy(w)
        bad[j] = 0.1
        T = size(rd.X, 1)
        W = repeat(transpose(bad), T)
        holds(l) = occursin("Assets [$(j)] are not investable", l.message)
        logs, fa = Test.collect_test_logs(() -> factor_attribution(bad, pr; assets = true))
        @test count(holds, logs) == 1
        @test any(l -> occursin("is `NaN`", l.message), logs)
        # The variance of the held asset is unknown, so the total is unknown, and an asset the
        # portfolio does not hold still contributes zero.
        @test isnan(PO.attribution_idiosyncratic_covariance(pr.rr)[j])
        @test isnan(fa.total.vol_contrib) && isnan(fa.idio.vol_contrib)
        @test fa.abd.weight[j] == 0.1
        z = iszero.(bad)
        @test all(iszero, fa.abd.sys_vol_contrib[z]) && all(iszero, fa.abd.pct_var[z])
        # `ZeroUnknown()` reads the unknown entries as zero, so the numbers are finite and the
        # four components sum to the total.
        logs, fz = Test.collect_test_logs(() -> factor_attribution(bad, pr; assets = true,
                                                                   unknown = ZeroUnknown()))
        @test count(holds, logs) == 1
        @test any(l -> occursin("reads as zero", l.message), logs)
        @test isfinite(fz.total.vol_contrib)
        @test fz.sys.vol_contrib + fz.idio.vol_contrib + fz.unattr.vol_contrib ≈
              fz.total.vol_contrib
        fin(x) = isfinite(x) ? x : zero(x)
        @test fz.fbd.exposure ≈ transpose(fin.(pr.rr.M)) * bad
        @test fz.abd.weight[j] == 0.1
        # The rest that a solver leaves on that asset is no holding, so it makes no number
        # unknown and no report (#3309). `tol = 0` keeps the exact test.
        rest = copy(w)
        rest[j] = 2.4e-7
        fr = factor_attribution(rest, pr; assets = true, strict = true)
        f0 = factor_attribution(w, pr; assets = true, strict = true)
        @test fr.total.vol_contrib ≈ f0.total.vol_contrib rtol = 1e-5
        @test fr.idio.vol_contrib ≈ f0.idio.vol_contrib rtol = 1e-5
        @test all(isfinite, fr.abd.vol_contrib)
        @test isnan(factor_attribution(rest, pr; unknown = EntrywiseUnknown(; tol = 0)).total.vol_contrib)
        logs, far = Test.collect_test_logs(() -> factor_attribution(bad, pr, rd.X))
        @test count(holds, logs) == 1
        @test isfinite(far.total.vol_contrib)
        ret = PO.attribution_net_returns(bad, rd.X, nothing, false)
        logs, faw = Test.collect_test_logs(() -> factor_attribution(W, pr, ret))
        @test count(holds, logs) == 1
        @test faw.total.vol_contrib ≈ far.total.vol_contrib
        @test_throws ArgumentError factor_attribution(bad, pr; strict = true)
        @test_throws ArgumentError factor_attribution(bad, pr, rd.X; strict = true)
        @test_throws ArgumentError factor_attribution(W, pr, ret; strict = true)
        @test_throws ArgumentError factor_attribution(W, pr, ret, 30; strict = true)
    end
    @testset "A method on a result names an asset by its position in the universe of the caller" begin
        # The result left one asset out, and the prior or the returns have a gap at a later one.
        # The view of the result moves the later asset, and the message states its position in
        # the weights of the result.
        PO = PortfolioOptimisers
        keep = trues(length(w))
        keep[findfirst(iszero, w)] = false
        out = findfirst(!, keep)
        j = findlast(!iszero, w)
        @test out < j
        # A result holds the prior and the weights of the kept assets. The constructor expands
        # the weights.
        prk = PO.port_opt_view(pr, findall(keep))
        res = NaiveOptimisationResult(; pr = prk, wb = nothing, imsk = keep,
                                      retcode = OptimisationSuccess(), w = w[keep],
                                      fb = nothing)
        @test res.w == w
        text(f) = join((l.message for l in Test.collect_test_logs(f)[1]), "\n")
        # A gap of the returns, at an asset that the weights hold.
        X = copy(rd.X)
        X[7, j] = NaN
        rdx = ReturnsResult(; nx = rd.nx, X = X)
        gap = Regex("Assets \\[$(j)\\]")
        for f in ((; kw...) -> factor_attribution(res, pr, rdx; kw...),
                  (; kw...) -> factor_attribution(res, pr, rdx, 30; kw...))
            @test occursin(gap, text(f))
            @test_throws gap f(; strict = true)
            # The names of the caller take the view of the result.
            @test_throws Regex("Assets \\[\"$(rd.nx[j])\"\\]") f(; strict = true,
                                                                 nx = rd.nx)
        end
        # A holding that the prior could not estimate.
        k = findlast(!, PO.investable_mask(pr))
        @test out < k
        bad = copy(w)
        bad[k] = 0.1
        held = NaiveOptimisationResult(; pr = prk, wb = nothing, imsk = keep,
                                       retcode = OptimisationSuccess(), w = bad[keep],
                                       fb = nothing)
        rdr = ReturnsResult(; nx = rd.nx, X = rd.X)
        named = Regex("Assets \\[$(k)\\] are not investable")
        ticker = Regex("Assets \\[\"$(rd.nx[k])\"\\] are not investable")
        for f in ((; kw...) -> factor_attribution(held, pr; kw...),
                  (; kw...) -> factor_attribution(held, pr, rdr; kw...),
                  (; kw...) -> factor_attribution(held, pr, rdr, 30; kw...))
            @test occursin(named, text(f))
            @test occursin(ticker, text(() -> f(; nx = rd.nx)))
            # The refusal of the net returns can come before the one of the prior.
            @test_throws Regex("Assets \\[$(k)\\]") f(; strict = true)
        end
        # A method on weights names the position in the weights, or the entry of `nx`.
        @test occursin(named, text(() -> factor_attribution(bad, pr)))
        @test occursin(ticker, text(() -> factor_attribution(bad, pr; nx = rd.nx)))
        @test occursin(ticker, text(() -> factor_attribution(bad, pr, rd.X; nx = rd.nx)))
    end
    @testset "Weights over another universe are refused before any read of them" begin
        # Eight weights against a prior of twenty assets: each prior route refuses with the
        # two counts, rather than failing on an index of the mask or of the returns.
        w8 = fill(1 / 8, 8)
        T = size(rd.X, 1)
        W8 = repeat(transpose(w8), T)
        ret = randn(StableRNG(782_010), T) ./ 100
        for f in (() -> factor_attribution(w8, pr), () -> factor_attribution(w8, pr, rd.X),
                  () -> factor_attribution(w8, pr, rd.X, 10),
                  () -> factor_attribution(W8, pr, ret),
                  () -> factor_attribution(W8, pr, ret, 10))
            @test_throws "the weights hold 8 assets, and the factor model describes 20" f()
        end
        @test_throws DimensionMismatch PO.assert_attribution_assets(W8, 20)
        @test isnothing(PO.assert_attribution_assets(w, length(w)))
    end
    @testset "A held observation with no return is zeroed with a warning, and refused under strict" begin
        t = 7
        i = findfirst(!iszero, w)
        X = copy(rd.X)
        X[t, i] = NaN
        earns(l) = occursin("earns no return", l.message) &&
                   occursin("the first at observation $(t)", l.message)
        logs, fa = Test.collect_test_logs(() -> factor_attribution(w, pr, X))
        @test count(earns, logs) == 1
        # The zeroed pair is the same series as an explicit zero, which warns about nothing.
        Y = copy(rd.X)
        Y[t, i] = 0.0
        ref = @test_logs min_level = Logging.Warn factor_attribution(w, pr, Y)
        @test fa.total.vol_contrib ≈ ref.total.vol_contrib
        @test fa.total.mu_contrib ≈ ref.total.mu_contrib
        @test_throws ArgumentError factor_attribution(w, pr, X; strict = true)
        @test_throws ArgumentError factor_attribution(w, pr, X, 30; strict = true)
        # A zero weight at a non-finite return is silent under both settings.
        k = findfirst(iszero, w)
        Z = copy(rd.X)
        Z[t, k] = NaN
        @test_logs min_level = Logging.Warn factor_attribution(w, pr, Z; strict = true)
    end
    @testset "A non-finite entry in a caller's series is named by observation" begin
        ret = fa_net_returns(w, pr, rd)
        ret[3] = NaN
        W = repeat(transpose(w), length(ret))
        err = try
            factor_attribution(W, pr, ret)
        catch e
            e
        end
        @test err isa IsNonFiniteError
        @test occursin("observations [3]", err.msg)
    end
    @testset "A prior with no factor block is refused before the arithmetic" begin
        Xp = randn(StableRNG(782_003), 40, 3) ./ 100
        plain = prior(EmpiricalPrior(), ReturnsResult(; nx = ["a", "b", "c"], X = Xp))
        @test isnothing(plain.rr)
        @test_throws PO.IsNothingError factor_attribution([0.4, 0.3, 0.3], plain)
        @test_throws PO.IsNothingError factor_attribution([0.4, 0.3, 0.3], plain, Xp)
    end
    @testset "The scalar guards" begin
        @test_throws DomainError factor_attribution(w, pr; ppy = 0)
        @test_throws DomainError factor_attribution(w, pr; ppy = -1)
        @test_throws DomainError factor_attribution(w, pr, rd.X, 0)
        # One observation has no sample volatility, so the window names itself rather than
        # the volatility it would leave undefined.
        err = try
            factor_attribution(w, pr, rd.X, 1)
        catch e
            e
        end
        @test err isa DomainError && err.val == 1
        @test length(factor_attribution(w, pr, rd.X, 2)) ==
              size(pr.rr.csr.f, 1) - pr.rr.lag - 1
        @test_throws DomainError factor_attribution(w, pr, rd.X, 10_000)
        @test_throws DomainError factor_attribution(w, pr, rd.X, 30; step = 0)
    end
    @testset "A block with no history cannot answer a realised attribution" begin
        bare = CrossSectionalFactorModel(; M = pr.rr.M, b = pr.rr.b)
        stub = LowOrderPrior(; X = pr.X, mu = pr.mu, sigma = pr.sigma, rr = bare,
                             f_pr = pr.f_pr)
        @test_throws PO.IsNothingError factor_attribution(w, stub, rd.X)
    end
    @testset "A history shorter than the block is refused by name" begin
        @test_throws DimensionMismatch factor_attribution(w, pr, view(rd.X, 1:10, :))
        # A block whose exposure lag reaches its whole history leaves nothing to align.
        short = CrossSectionalFactorModel(; M = pr.rr.M, b = pr.rr.b, csr = pr.rr.csr,
                                          Ms = pr.rr.Ms, esigma = pr.rr.esigma,
                                          lag = size(pr.rr.csr.f, 1))
        stub = LowOrderPrior(; X = pr.X, mu = pr.mu, sigma = pr.sigma, rr = short,
                             f_pr = pr.f_pr)
        @test_throws DimensionMismatch factor_attribution(w, stub, rd.X)
    end
    @testset "`se = true` needs the two histories the sandwich reads" begin
        no_rw = CrossSectionalFactorModel(; M = pr.rr.M, b = pr.rr.b, csr = pr.rr.csr,
                                          Ms = pr.rr.Ms, esigma = pr.rr.esigma,
                                          fam = pr.rr.fam, lag = pr.rr.lag)
        stub = LowOrderPrior(; X = pr.X, mu = pr.mu, sigma = pr.sigma, rr = no_rw,
                             f_pr = pr.f_pr)
        @test isa(factor_attribution(w, stub, rd.X), FactorAttributionResult)
        @test_throws PO.IsNothingError factor_attribution(w, stub, rd.X; se = true)
    end
end

# A Factor Family re-basis drops one column per constrained family from the basis the fit solves
# in, so `csr.f` is narrower than the exposure history it is read against. The realised methods
# align the two, and before this testset existed they raised a `DimensionMismatch` instead: every
# fixture above leaves `families` unset, where the two axes happen to agree.
@testset "A constrained Factor Family leaves the realised decomposition on the raw axis" begin
    PO = PortfolioOptimisers
    pr, rd = fa_prior(; families = ["industry" => nothing], ve = FA_VE1)
    rr = pr.rr
    w = fa_weights(pr)
    @testset "The read answers the raw factor axis, not the basis the fit solved in" begin
        @test PO.has_family_rebasis(rr)
        @test size(rr.csr.f, 2) < size(rr.Ms, 2)
        f = PO.attribution_factor_returns(rr, pr)
        @test size(f, 2) == size(rr.Ms, 2) == length(rr.nf)
        # The block carries the raw-axis history itself. With no Scenario Cap to trim the
        # nested factor prior, that prior holds the same rows (#1422).
        @test f === rr.fr
        @test f == pr.f_pr.X
        # A re-based block that carries no raw-axis history has nothing to multiply the
        # exposures by, so the read refuses it.
        nofr = CrossSectionalFactorModel(;
                                         (k => getfield(rr, k)
                                          for k in fieldnames(typeof(rr)) if k != :fr)...)
        @test_throws PO.IsNothingError PO.attribution_factor_returns(nofr, pr)
    end
    @testset "The realised decomposition runs, and its identities close" begin
        fa = factor_attribution(w, pr, rd.X; assets = true)
        @test isa(fa, FactorAttributionResult)
        @test fa.realised
        @test length(fa.fbd.vol_contrib) == length(rr.nf)
        @test fa.sys.vol_contrib + fa.idio.vol_contrib + fa.unattr.vol_contrib ≈
              fa.total.vol_contrib
        @test fa.sys.mu_contrib + fa.idio.mu_contrib + fa.unattr.mu_contrib ≈
              fa.total.mu_contrib
        @test fa.sys.pct_var + fa.idio.pct_var + fa.unattr.pct_var ≈ one(fa.total.pct_var)
        @test sum(fa.fbd.vol_contrib) ≈ fa.sys.vol_contrib
        @test sum(fa.fmbd.vol_contrib) ≈ fa.sys.vol_contrib
    end
    @testset "The systematic error does not move under the change of basis" begin
        # The raw Gram matrix is singular under the re-basis, so the sandwich is taken in the
        # reduced basis. Mapped back onto the raw axis, it gives the same systematic error.
        fa = factor_attribution(w, pr, rd.X; se = true)
        ret = fa_net_returns(w, pr, rd)
        al = PO.attribution_align(PO.attribution_block_arrays(rr, pr), length(ret))
        T = size(al.f, 1)
        g = reduce(vcat, [transpose(transpose(al.B[:, :, t]) * w) for t in 1:T])
        red = PO.attribution_reduce_for_errors(al.fcb, al.unseen, al.B, al.rw, g, al.no, T)
        @test red.nr < size(g, 2)
        keep = findall(!, red.observed)
        V = zeros(red.nr, red.nr, T)
        for t in 1:T
            L, idx = PO.attribution_return_map(view(red.B, :, :, t), view(al.rw, t, :),
                                               keep)
            V[keep, keep, t] = L * LinearAlgebra.Diagonal(al.vs[t, idx]) * transpose(L)
        end
        Vf = PO.expand_factor_covariance(al.fcb, V)
        @test fa.sys.mu_se ≈ sqrt(sum(dot(g[t, :], Vf[:, :, t], g[t, :]) for t in 1:T)) / T
        @test fa.fbd.mu_se ≈
              [sqrt(sum(g[t, k]^2 * Vf[k, k, t] for t in 1:T)) / T for k in axes(g, 2)]
        @test all(isfinite, fa.fmbd.mu_se)
    end
    @testset "The predicted decomposition answers the same axis" begin
        fa = factor_attribution(w, pr)
        @test length(fa.fbd.vol_contrib) == length(rr.nf)
        @test sum(fa.fbd.vol_contrib) ≈ fa.sys.vol_contrib
    end
end

# A prior built by hand, with three assets and two factors, so every number of the predicted side
# is checked against its closed form in the docstrings of `factor_attribution` and
# `predicted_attribution_assets`, and not only against the identities it satisfies (#838).
function fa_hand_prior(; T::Type = Float64, F = [0.04 0.006; 0.006 0.09])
    B = T[1.0 0.5; 0.8 -0.2; 0.3 1.2]
    b = T[0.001, -0.002, 0.0005]
    F = T.(F)
    muf = T[0.01, 0.02]
    D = T[0.01, 0.02, 0.015]
    rng = StableRNG(838)
    f_pr = LowOrderPrior(; X = randn(rng, T, 10, 2), mu = muf, sigma = F)
    rr = PortfolioOptimisers.Regression(; M = B, b = b, esigma = D)
    return LowOrderPrior(; X = randn(rng, T, 10, 3), mu = B * muf + b,
                         sigma = B * F * transpose(B) + Diagonal(D), rr = rr, f_pr = f_pr)
end

@testset "The predicted side reproduces its closed forms" begin
    PO = PortfolioOptimisers
    pr = fa_hand_prior()
    B, b, F, muf, D = pr.rr.M, pr.rr.b, pr.f_pr.sigma, pr.f_pr.mu, Diagonal(pr.rr.esigma)
    w = [0.5, 0.3, 0.2]
    p = 12
    fa = factor_attribution(w, pr; assets = true, ppy = p)
    g = transpose(B) * w
    sP = sqrt(dot(w, pr.sigma, w))
    sS2, sI2 = dot(g, F, g), dot(w, D, w)
    SM = B * F * transpose(B) + D
    @testset "The three components and the total" begin
        @test fa.sys.vol ≈ sqrt(p * sS2)
        @test fa.sys.vol_contrib ≈ sqrt(p) * sS2 / sP
        @test fa.sys.pct_var ≈ sS2 / sP^2
        @test fa.sys.mu_contrib ≈ p * dot(g, muf)
        @test fa.sys.corr ≈ sqrt(sS2) / sP
        @test fa.idio.vol ≈ sqrt(p * sI2)
        @test fa.idio.vol_contrib ≈ sqrt(p) * sI2 / sP
        @test fa.idio.mu_contrib ≈ p * dot(w, b)
        @test fa.idio.corr ≈ sqrt(sI2) / sP
        # The prior's covariance is the model's, so the gap is at rounding level.
        @test abs(fa.unattr.vol_contrib) < 1e-15
        @test abs(fa.unattr.mu_contrib) < 1e-15
        @test fa.total.vol ≈ sqrt(p) * sP
        @test fa.total.mu_contrib ≈ p * dot(w, pr.mu)
    end
    @testset "The factor axis" begin
        Fg = F * g
        @test fa.fbd.exposure ≈ g
        @test fa.fbd.vol ≈ sqrt.(p .* diag(F))
        @test fa.fbd.corr ≈ Fg ./ (sqrt.(diag(F)) .* sP)
        @test fa.fbd.vol_contrib ≈ sqrt(p) .* g .* Fg ./ sP
        @test fa.fbd.pct_var ≈ g .* Fg ./ sP^2
        @test fa.fbd.mu_contrib ≈ p .* g .* muf
    end
    @testset "The asset axis and the asset-by-factor matrices" begin
        vol = sqrt.(diag(SM))
        @test fa.abd.vol ≈ sqrt(p) .* vol
        @test fa.abd.corr ≈ (SM * w) ./ (vol .* sP)
        @test fa.abd.vol_contrib ≈ sqrt(p) .* w .* (SM * w) ./ sP
        @test fa.abd.sys_vol_contrib ≈ sqrt(p) .* w .* (B * F * g) ./ sP
        @test fa.abd.idio_vol_contrib ≈ sqrt(p) .* w .* (D * w) ./ sP
        @test fa.abd.pct_var ≈ w .* (SM * w) ./ sP^2
        @test fa.abd.mu ≈ p .* (B * muf + b)
        @test fa.abd.sys_mu_contrib ≈ p .* w .* (B * muf)
        @test fa.abd.idio_mu_contrib ≈ p .* w .* b
        @test fa.afc.vol_contrib ≈
              [sqrt(p) * w[i] * B[i, k] * (F * g)[k] / sP for i in 1:3, k in 1:2]
        @test fa.afc.mu_contrib ≈ [p * w[i] * B[i, k] * muf[k] for i in 1:3, k in 1:2]
    end
    @testset "The correlations are those of the model, measured on a simulated history" begin
        rng = StableRNG(838_001)
        T = 200_000
        fs = cholesky(F).L * randn(rng, 2, T) .+ muf
        es = sqrt.(pr.rr.esigma) .* randn(rng, 3, T)
        R = B * fs .+ b .+ es
        rp = vec(transpose(w) * R)
        # The sampling error of a correlation is about 1 / sqrt(T), which is 0.0022.
        @test isapprox(cor(vec(transpose(g) * fs), rp), fa.sys.corr; atol = 5e-3)
        @test isapprox(cor(vec(transpose(w) * es), rp), fa.idio.corr; atol = 5e-3)
        @test isapprox([cor(fs[k, :], rp) for k in 1:2], fa.fbd.corr; atol = 5e-3)
        @test isapprox([cor(R[i, :], rp) for i in 1:3], fa.abd.corr; atol = 5e-3)
    end
    @testset "A factor with no volatility has no correlation" begin
        fz = factor_attribution(w, fa_hand_prior(; F = [0.04 0.0; 0.0 0.0]))
        @test isnan(fz.fbd.corr[2])
        @test iszero(fz.fbd.vol[2])
        @test isfinite(fz.fbd.corr[1])
        @test isnan(PO.attribution_safe_corr(0.1, 0.0, 0.2))
        @test isnan(PO.attribution_safe_corr(0.1, NaN, 0.2))
    end
    @testset "An integer ppy keeps the float type of the data" begin
        # Issue #1972 removed the integer-weight case: integer weights are outside the
        # domain.
        f32 = factor_attribution(Float32[0.5, 0.3, 0.2], fa_hand_prior(; T = Float32);
                                 assets = true)
        # The default `ppy = 1` is an `Int`, and its bare square root is a `Float64`. The scale
        # takes the data's type, so no volatility is widened past the correlations beside it.
        for x in (f32.total.vol, f32.sys.vol, f32.sys.vol_contrib, f32.unattr.vol_contrib,
                  f32.sys.corr, f32.unattr.vol, f32.total.mu_contrib)
            @test isa(x, Float32)
        end
        for v in (f32.fbd.vol, f32.fbd.vol_contrib, f32.abd.vol, f32.abd.vol_contrib,
                  f32.afc.vol_contrib)
            @test eltype(v) == Float32
        end
        @test PO.attribution_scale(252, 1.0f0).s2 === sqrt(252.0f0)
        @test PO.attribution_scale(252).s2 === sqrt(252)
        @test PO.attribution_scale(12.0, 1.0f0).s2 === sqrt(12.0)
    end
end

@testset "The standard errors read the rank of the fit and its dropped columns (#1719)" begin
    PO = PortfolioOptimisers
    seq = PO.FLoops.SequentialEx()
    T, N = 6, 30
    rng = StableRNG(1719)
    Z = permutedims(randn(rng, T, N, 3), (2, 3, 1))
    Z[:, 3, :] = Z[:, 1, :]
    X = randn(rng, T, N) ./ 100
    W = 1.0 .+ rand(rng, T, N)
    vs = fill(1e-4, T, N)
    w = fill(1 / N, N)
    ret = X * w
    # Under `DependentColumnDrop()` the factor of the dropped column took a return of zero
    # by the rule, so it has no estimation error, and the kept factor has the error of the
    # fit on the kept columns. Without the mask the pseudo-inverse splits the error of the
    # pair in two halves.
    r = cross_sectional_regression(CrossSectionalLinearRegression(;
                                                                  solve = DependentColumnDrop(),
                                                                  ex = seq), Z, X, W)
    @test all(r.dc[:, 3]) && !any(r.dc[:, 1:2])
    se(args...; kw...) = factor_attribution(w, args..., ret; lag = 0, rw = W, vs = vs,
                                            se = true, kw...)
    fd = se(Z, r.f, r.eps; dc = r.dc)
    f2 = se(Z[:, 1:2, :], r.f[:, 1:2], r.eps)
    f0 = se(Z, r.f, r.eps)
    @test fd.fbd.mu_se[1:2] ≈ f2.fbd.mu_se
    @test fd.fbd.mu_se[3] == 0
    @test f0.fbd.mu_se[1]≈f0.fbd.mu_se[3] rtol=1e-10
    @test fd.sys.mu_se ≈ f2.sys.mu_se
    # A nearly dependent pair keeps both columns in the fit, so the sandwich keeps both too.
    # A rank test on the Gram matrix truncated it from a design condition number of 1e8.
    Zn = copy(Z)
    Zn[:, 3, :] = Z[:, 1, :] .+ 1e-9 .* transpose(randn(StableRNG(2), T, N))
    q = W[1, :]
    s2 = vs[1, :]
    L, idx = PO.attribution_return_map(Zn[:, :, 1], q, 1:3)
    @test idx == 1:N
    V = L * LinearAlgebra.Diagonal(s2) * L'
    B = Zn[:, :, 1]
    Dp = LinearAlgebra.pinv(sqrt.(q) .* B; rtol = 0)
    @test V≈Dp * LinearAlgebra.Diagonal(q .* s2) * Dp' rtol=1e-4
    @test V[1, 1] > 1e10 * V[2, 2]
    # A weight of zero leaves the pair out of the design, as the fit leaves it out.
    q0 = copy(q)
    q0[1] = 0
    L0, idx0 = PO.attribution_return_map(Z[:, :, 1], q0, 1:2)
    @test idx0 == 2:N
    @test L0 ≈ first(PO.attribution_return_map(Z[2:end, :, 1], q[2:end], 1:2))
    # A design of rank zero estimates no factor return, so it reads no variance.
    @test PO.attribution_return_map(zeros(N, 2), q, 1:2) == (zeros(2, 0), Int[])
    # LAPACK takes no `Float16`, so the decomposition promotes it.
    L16, _ = PO.attribution_return_map(Float16.(Z[:, :, 1]), Float16.(q), 1:2)
    @test L16 ≈ first(PO.attribution_return_map(Z[:, :, 1], q, 1:2)) rtol = 1e-2
    @test PO.attribution_dropped_observation(r.dc, Z[:, :, 1], nothing, 1:3, 3, 1).P ==
          LinearAlgebra.Diagonal([1.0, 1.0, 0.0])
    # A mask that drops no column at any observation answers as no mask does, and an
    # observation that drops nothing among others that drop a column keeps its own error
    # (#1912).
    fn = se(Z, r.f, r.eps; dc = falses(T, 3))
    @test fn.fbd.mu_se == f0.fbd.mu_se
    @test fn.sys.mu_se == f0.sys.mu_se
    dcm = copy(r.dc)
    dcm[1, :] .= false
    fm = se(Z, r.f, r.eps; dc = dcm)
    @test 0 < fm.fbd.mu_se[3] < f0.fbd.mu_se[3]
    @test fm.fbd.mu_se[1] > f0.fbd.mu_se[1]
end

@testset "The error of a factor return does not depend on the units of a factor (#3178)" begin
    PO = PortfolioOptimisers
    N, K = 50, 4
    # The variance of each factor return under unit residual variances, in 256-bit arithmetic.
    # The design has full rank, so the normal equations state the map.
    function exact_errors(B, q)
        Bb, qb = big.(B), big.(q)
        M = (transpose(Bb) * (qb .* Bb)) \ transpose(qb .* Bb)
        return Float64.(sqrt.(vec(sum(abs2, M; dims = 2))))
    end
    errors(B, q) = sqrt.(vec(sum(abs2, first(PO.attribution_return_map(B, q, 1:size(B, 2)));
                                 dims = 2)))
    for u in (1e-14, 1e-6, 1.0, 1e6, 1e9, 1e12), seed in 1:20
        rng = StableRNG(seed)
        B = hcat(ones(N), randn(rng, N, K - 1))
        q = 1 .+ rand(rng, N)
        B[:, 3] .*= u
        # The largest error over the panels is 4e-15.
        @test all(isapprox.(errors(B, q), exact_errors(B, q); rtol = 1e-13))
    end
    # A design of lower rank keeps the answer of least norm in the units of the caller.
    for u in (1.0, 1e3), seed in 1:5
        rng = StableRNG(seed)
        B = randn(rng, N, K)
        B[:, 4] = B[:, 1] + B[:, 2]
        B[:, 3] .*= u
        q = 1 .+ rand(rng, N)
        s = sqrt.(q)
        M, idx = PO.attribution_return_map(B, q, 1:K)
        @test idx == 1:N
        @test M ≈ LinearAlgebra.pinv(s .* B; rtol = 1e-12) .* transpose(s) rtol = 1e-11
    end
end

# A number with one derivative, for the errors as a function of the idiosyncratic variances.
struct VarianceDual3141 <: Real
    v::Float64
    d::Float64
end
VarianceDual3141(x::Real) = VarianceDual3141(Float64(x), 0.0)
VarianceDual3141(x::VarianceDual3141) = x
Base.convert(::Type{VarianceDual3141}, x::Real) = VarianceDual3141(x)
Base.convert(::Type{VarianceDual3141}, x::VarianceDual3141) = x
Base.promote_rule(::Type{VarianceDual3141}, ::Type{<:Real}) = VarianceDual3141
Base.:+(a::VarianceDual3141, b::VarianceDual3141) = VarianceDual3141(a.v + b.v, a.d + b.d)
Base.:-(a::VarianceDual3141, b::VarianceDual3141) = VarianceDual3141(a.v - b.v, a.d - b.d)
Base.:-(a::VarianceDual3141) = VarianceDual3141(-a.v, -a.d)
function Base.:*(a::VarianceDual3141, b::VarianceDual3141)
    return VarianceDual3141(a.v * b.v, a.d * b.v + a.v * b.d)
end
function Base.:/(a::VarianceDual3141, b::VarianceDual3141)
    return VarianceDual3141(a.v / b.v, (a.d * b.v - a.v * b.d) / b.v^2)
end
Base.sqrt(a::VarianceDual3141) = VarianceDual3141(sqrt(a.v), a.d / (2 * sqrt(a.v)))
Base.:<(a::VarianceDual3141, b::VarianceDual3141) = a.v < b.v
Base.:(==)(a::VarianceDual3141, b::VarianceDual3141) = a.v == b.v
Base.isnan(a::VarianceDual3141) = isnan(a.v)
Base.isfinite(a::VarianceDual3141) = isfinite(a.v)

# A market column beside shares that add to one, rounded to 8 decimals. The rank test keeps every
# column, so the covariance of the factor returns holds terms of the order of 1e16, and a sum over
# the collinear factors must cancel them before it squares.
@testset "The standard errors of factors that are collinear up to rounding (#3141)" begin
    PO = PortfolioOptimisers
    function shares(N, K)
        S = [1 / (1 + mod(7 * i * j, 11)) for i in 1:N, j in 1:K]
        return round.(S ./ sum(S; dims = 2); digits = 8)
    end
    function errors(w, B, rw, vs; kw...)
        T, N = size(rw)
        rng = StableRNG(3141)
        ret = randn(rng, T) ./ 100
        return factor_attribution(w, repeat(B, 1, 1, T), randn(rng, T, size(B, 2)) ./ 100,
                                  randn(rng, T, N) ./ 100, ret; lag = 0, rw = rw, vs = vs,
                                  se = true, kw...)
    end
    # The variance of `B * f` for a book `w`, from the normal equations in extended precision.
    function variance(w, B, q, s2)
        Bb, qb = big.(B), big.(q)
        c = ((Bb' * (qb .* Bb)) \ (Bb' * big.(w)))
        return sum(abs2, sqrt.(big.(s2)) .* qb .* (Bb * c))
    end
    @testset "An equal book has the error of its closed form" begin
        # The ones are in the span of the design, so the variance of the systematic return of an
        # equal book is the variance of one asset over their number.
        T = 5
        for N in (6, 8, 12)
            S = [1 / (i + j) for i in 1:N, j in 1:3]
            B = hcat(ones(N), round.(S ./ sum(S; dims = 2); digits = 8))
            w, rw, vs = fill(1 / N, N), ones(T, N), fill(4e-4, T, N)
            fa = errors(w, B, rw, vs; fam = ["all", "all", "all", "all"])
            @test fa.sys.mu_se ≈ sqrt(4e-4 / (N * T)) rtol = 1e-6
            # A family that holds the collinear factors sums the same terms.
            @test fa.fmbd.mu_se ≈ [fa.sys.mu_se] rtol = 1e-6
            # The panel without the market column spans the same book.
            @test errors(w, B[:, 2:4], rw, vs).sys.mu_se ≈ fa.sys.mu_se rtol = 1e-6
        end
    end
    @testset "A constrained Factor Family beside the shares" begin
        T, N = 4, 30
        m = Float64.(isodd.(1:N))
        B = hcat(ones(N), shares(N, 3), m, 1 .- m)
        w = [1.0 + mod(3 * i, 5) for i in 1:N]
        w ./= sum(w)
        rw = [1 + mod(5 * i, 7) / 7 for _ in 1:T, i in 1:N]
        vs = [1e-4 * (1 + mod(2 * i, 3)) for _ in 1:T, i in 1:N]
        ratios = reshape([0.5, 0.7, 0.9, 1.1], T, 1)
        fcb = FactorFamilyBasis(; fnm = ["side"], fi = [[5, 6]], di = [2], ratios = ratios,
                                K = 6)
        fa = errors(w, B, rw, vs; fcb = fcb, fam = ["a", "a", "a", "a", "a", "a"])
        v = sum(variance(w, hcat(B[:, 1:4], B[:, 5] .- ratios[t] .* B[:, 6]), rw[t, :],
                         vs[t, :]) for t in 1:T)
        @test fa.sys.mu_se ≈ Float64(sqrt(v)) / T rtol = 1e-6
        @test fa.fmbd.mu_se ≈ [fa.sys.mu_se] rtol = 1e-6
        # The dropped factor is a multiple of its family, so its error is the same multiple.
        g = transpose(B) * w
        r, _ = PO.attribution_return_map(hcat(B[:, 1:4], B[:, 5] .- 0.5 .* B[:, 6]),
                                         rw[1, :], 1:5)
        raw = PO.attribution_raw_map(fcb, r, 1:5, 5, 1)
        @test raw[1:5, :] == r
        @test raw[6, :] ≈ -0.5 .* r[5, :]
        @test all(isfinite, fa.fbd.mu_se) && fa.fbd.mu_se[6] > 0 && g[6] > 0
    end
    @testset "A book that holds no Leverage-One Pair keeps its error" begin
        # Asset 7 is the one member of a level, so it is a Leverage-One Pair. The scale of the
        # leverage index of a book sums over every pair, and it is far above round-off.
        T, N = 2, 40
        level = Float64.((1:N) .== 7)
        B = hcat(ones(N), shares(N, 4), level, sin.(3.0 .* (1:N)))
        rw, vs = ones(T, N), fill(4e-4, T, N)
        vs[:, 7] .= 0
        h1 = falses(T, N)
        h1[:, 7] .= true
        for k in (3, 4, 5, 8, 11, 20, 33)
            w = zeros(N)
            w[[k, k + 5]] .= 0.5
            fa = errors(w, B, rw, vs; h1 = h1)
            v = T * variance(w, B, rw[1, :], vs[1, :])
            @test fa.sys.mu_se ≈ Float64(sqrt(v)) / T rtol = 1e-6
        end
        # A holder of the pair has no error of its own.
        w = zeros(N)
        w[[7, 8]] .= 0.5
        @test isnan(errors(w, B, rw, vs; h1 = h1).sys.mu_se)
    end
    @testset "A negative variance that an error reads is refused by its pair" begin
        T, N = 6, 8
        rng = StableRNG(31410)
        B = repeat(hcat(ones(N), sin.(1:N)), 1, 1, T)
        f, eps = randn(rng, T, 2) ./ 100, randn(rng, T, N) ./ 100
        rw, vs, w = ones(T, N), fill(4e-4, T, N), fill(1 / N, N)
        # The series starts two observations before the block, so block row 5 is observation 7.
        ret = randn(rng, T + 2) ./ 100
        run(vs, args...; lag = 1, rw = rw, eps = eps, se = true, kw...) = factor_attribution(w,
                                                                                             B,
                                                                                             f,
                                                                                             eps,
                                                                                             ret,
                                                                                             args...;
                                                                                             lag = lag,
                                                                                             rw = rw,
                                                                                             vs = vs,
                                                                                             se = se,
                                                                                             kw...)
        vn = copy(vs)
        vn[5, 3] = -1e-8
        for lag in (0, 1), args in ((), (3,))
            @test_throws DomainError run(vn, args...; lag = lag)
            @test_throws ["observation 7", "asset 3"] run(vn, args...; lag = lag)
        end
        @test_throws ["observation 7", "asset 3"] run(vn; unknown = ZeroUnknown())
        # No error reads the variance without `se`.
        @test isnothing(run(vn; se = false).sys.mu_se)
        # A pair of weight zero, or an inactive pair, is not read.
        rw0 = copy(rw)
        rw0[5, 3] = 0
        @test run(vn; rw = rw0).sys.mu_se == run(vs; rw = rw0).sys.mu_se
        epsn = copy(eps)
        epsn[5, 3] = NaN
        @test run(vn; eps = epsn).sys.mu_se == run(vs; eps = epsn).sys.mu_se
        # The first observation has no exposures under a lag of one.
        v1 = copy(vs)
        v1[1, 3] = -1e-8
        @test run(v1).sys.mu_se == run(vs).sys.mu_se
        # A variance of zero is a variance, and `NaN` states none.
        vz = copy(vs)
        vz[5, 3] = 0
        @test 0 < run(vz).sys.mu_se < run(vs).sys.mu_se
        vz[5, 3] = NaN
        @test isnan(run(vz).sys.mu_se)
    end
    @testset "The refusal names the asset of the universe of the caller" begin
        # The result leaves asset 1 out, so its view moves each later asset by one position.
        pr, rd = fa_prior(; ve = FA_VE1)
        w = fa_weights(pr)
        w[1] = 0
        w ./= sum(w)
        keep = trues(length(w))
        keep[1] = false
        # The block holds the array of the prior, so the prior reads the negative entry.
        blk = PO.attribution_block_arrays(pr.rr, pr)
        t = size(blk.rw, 1) - 1
        j = findfirst(i -> i > 2 && blk.rw[t, i] > 0 && blk.vs[t, i] >= 0, 1:length(w))
        blk.vs[t, j] = -1e-8
        # The block and the return series end at one observation.
        o = size(rd.X, 1) - size(blk.rw, 1) + t
        res = NaiveOptimisationResult(; pr = PO.port_opt_view(pr, findall(keep)),
                                      wb = nothing, imsk = keep,
                                      retcode = OptimisationSuccess(), w = w[keep],
                                      fb = nothing)
        @test res.w == w
        rdr = ReturnsResult(; nx = rd.nx, X = rd.X)
        at(name) = ["observation $(o) of the return series", "asset $(name) is negative"]
        @test_throws at(j) factor_attribution(res, pr, rdr; se = true)
        @test_throws at(j) factor_attribution(res, pr, rdr, 30; se = true)
        # The prior of the result is on the kept assets already.
        @test_throws at(j) factor_attribution(res, nothing, rdr; se = true)
        # The names of the caller take the view of the result.
        for args in ((), (30,))
            @test_throws at(rd.nx[j]) factor_attribution(res, pr, rdr, args...; se = true,
                                                         nx = rd.nx)
        end
        # A method on weights names the position in the weights, or the entry of `nx`.
        ret = fa_net_returns(w, pr, rd)
        for args in ((), (30,))
            @test_throws at(j) factor_attribution(w, pr, ret, args...; se = true)
            @test_throws at(rd.nx[j]) factor_attribution(w, pr, ret, args...; se = true,
                                                         nx = rd.nx)
        end
    end
    @testset "An observation with no regression adds nothing to an error" begin
        # No asset has a weight at the second observation, so the return map has no column. The
        # other observations hold one design, so each adds the same variance.
        T, N = 4, 8
        w, B = [1:N;] ./ sum(1:N), hcat(ones(N), sin.(1:N))
        rw, vs = ones(T, N), fill(4e-4, T, N)
        full = errors(w, B, rw, vs; fam = ["m", "s"])
        rw[2, :] .= 0
        part = errors(w, B, rw, vs; fam = ["m", "s"])
        @test part.sys.mu_se ≈ sqrt((T - 1) / T) * full.sys.mu_se
        @test part.fbd.mu_se ≈ sqrt((T - 1) / T) .* full.fbd.mu_se
        @test part.fmbd.mu_se ≈ sqrt((T - 1) / T) .* full.fmbd.mu_se
    end
    @testset "An unknown variance reaches each error, and an unestimated factor has none" begin
        L = [1.0 2.0; 3.0 4.0]
        @test PO.attribution_raw_map(nothing, L, [1, 2], 2, 1) === L
        @test PO.attribution_raw_map(nothing, L, [1, 3], 3, 1) ==
              [1.0 2.0; 0.0 0.0; 3.0 4.0]
        N = 8
        B = hcat(ones(N), sin.(1:N))
        q, s2 = ones(N), fill(4e-4, N)
        s2[3] = NaN
        function terms(q)
            L, idx = PO.attribution_return_map(B, q, 1:2)
            return PO.attribution_family_terms([[1], [1, 2]], [0.5, 0.2], L,
                                               LinearAlgebra.Diagonal(s2[idx]))
        end
        @test all(isnan, terms(q))
        # A weight of zero keeps the unknown variance out.
        q[3] = 0
        @test all(isfinite, terms(q))
    end
    @testset "An error has a derivative at a variance of zero" begin
        # The variance of an answer is linear in the idiosyncratic variances, so its
        # derivative is a number where one of them is zero. The root of a zero has none.
        T, N = 3, 8
        w = fill(1 / N, N)
        B = hcat(ones(N), sin.(1:N))
        v = fill(4e-4, T, N)
        v[2, 3] = 0
        at(d) = VarianceDual3141.(v, d)
        fam = ["m", "s"]
        plain = errors(w, B, ones(T, N), v; fam = fam)
        fa = errors(w, B, ones(T, N), at(1.0); fam = fam)
        # A step `h` in each variance moves an error by `h` times its derivative.
        h = 1e-9
        fd = errors(w, B, ones(T, N), v .+ h; fam = fam)
        for (x, y, z) in ((fa.sys.mu_se, plain.sys.mu_se, fd.sys.mu_se),
                          zip(fa.fbd.mu_se, plain.fbd.mu_se, fd.fbd.mu_se)...,
                          zip(fa.fmbd.mu_se, plain.fmbd.mu_se, fd.fmbd.mu_se)...)
            @test x.v ≈ y
            @test x.d ≈ (z - y) / h rtol = 1e-4
        end
    end
end

@testset "A pair that is inactive turns the exposures into a history (#1912)" begin
    B = [1.0 2.0; 3.0 4.0; 5.0 6.0]
    f = [0.01 -0.02; 0.03 0.01; -0.01 0.02]
    eps = [0.1 0.2 0.3; 0.1 NaN 0.3; 0.2 0.1 -0.1] ./ 10
    w = [0.5, 0.3, 0.2]
    # The held pair of the second observation and the second asset has no residual, so it
    # adds nothing to the systematic or the idiosyncratic series, and nothing to the total.
    act = isfinite.(eps)
    sys = [sum(w[i] * act[t, i] * dot(B[i, :], f[t, :]) for i in 1:3) for t in 1:3]
    idio = [sum(w[i] * ifelse(act[t, i], eps[t, i], 0.0) for i in 1:3) for t in 1:3]
    ret = sys + idio
    fa = factor_attribution(w, B, f, eps, ret)
    @test fa.sys.vol ≈ std(sys)
    @test fa.idio.vol ≈ std(idio)
    @test fa.total.vol ≈ std(ret)
    @test abs(fa.unattr.vol) < 1e-12
    # Zeroing only the residual would leave the pair in the systematic series.
    full = [dot(w, B * f[t, :]) for t in 1:3]
    @test !isapprox(fa.sys.vol, std(full); rtol = 1e-3)
end

# A rule of one's own for the variance of a Leverage-One Pair. Its errors answer what `answer`
# makes of the plug-in errors.
struct FaOwnLeverage{F} <: PortfolioOptimisers.AbstractUnknownEntryRule
    answer::F
end
PortfolioOptimisers.attribution_leverage_split(::FaOwnLeverage, args...) = nothing
function PortfolioOptimisers.attribution_leverage_errors(rule::FaOwnLeverage, h1, reg, ses,
                                                         pass)
    return rule.answer(ses)
end

@testset "A rule of one's own answers its standard errors as an AttributionErrorsResult (#2105)" begin
    pr, rd = fa_prior(; ve = FA_VE1)
    w = fa_weights(pr)
    fa(answer) = factor_attribution(w, pr, rd.X; se = true,
                                    unknown = KindwiseUnknown(;
                                                              leverage = FaOwnLeverage(answer)))
    ref = @test_logs min_level = Logging.Error factor_attribution(w, pr, rd.X; se = true,
                                                                  unknown = KindwiseUnknown(;
                                                                                            leverage = ZeroUnknown()))
    @test (@test_logs min_level = Logging.Error fa(identity)).sys.mu_se == ref.sys.mu_se
    # A named tuple of the v0.33 shape is refused, so the check of the type runs on every
    # answer.
    @test_throws MethodError fa(s -> (; sys = s.sys, factor = s.factor, family = s.family))
end

@testset "Static loadings take no factor return at an inactive pair" begin
    # Asset 1 has no idiosyncratic return at observation 2, so it is inactive there and adds
    # nothing to the portfolio return. A static loadings matrix must then add nothing to the
    # systematic component at that pair either. Had the matrix kept `w B f` there, the
    # systematic mean would be 0.01 and the remainder -0.0016667, so the total would hide the
    # error. The direct computation reads each active pair alone.
    w = [0.5, 0.5]
    B = reshape([1.0, 2.0], 2, 1)
    f = reshape([0.01, 0.02, -0.01, 0.03, -0.02, 0.01], 6, 1)
    eps = zeros(6, 2)
    eps[2, 1] = NaN
    act = isfinite.(eps)
    ret = [sum(w[i] * act[t, i] * B[i, 1] * f[t, 1] for i in 1:2) for t in 1:6]
    sys = [w[i] * act[t, i] * B[i, 1] * f[t, 1] for t in 1:6, i in 1:2]
    r = factor_attribution(w, B, f, eps, ret; assets = true)
    @test r.sys.mu_contrib ≈ mean(ret) rtol = 1e-14
    @test r.sys.mu_contrib ≈ 0.008333333333333333 rtol = 1e-14
    @test abs(r.unattr.mu_contrib) < 1e-16
    @test r.fbd.mu_contrib ≈ [mean(ret)] rtol = 1e-14
    @test vec(r.afc.mu_contrib) ≈ vec(mean(sys; dims = 1)) rtol = 1e-14
    @test r.abd.sys_mu_contrib ≈ vec(mean(sys; dims = 1)) rtol = 1e-14
    # The same loadings as a history give the same split.
    B3 = repeat(B, 1, 1, 6)
    @test factor_attribution(w, B3, f, eps, ret; lag = 0, assets = true).afc.mu_contrib ≈
          r.afc.mu_contrib rtol = 1e-14
    # Each rolling window reads the zeroed pairs of its own rows.
    for (j, x) in enumerate(factor_attribution(w, B, f, eps, ret, 3))
        @test x.sys.mu_contrib ≈ mean(view(ret, j:(j + 2))) atol = 1e-16
        @test abs(x.unattr.mu_contrib) < 1e-16
    end
end
