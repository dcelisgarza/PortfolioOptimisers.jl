#=
The slot `ce` of the `CrossSectionalFactorPrior` (#3006): the estimator of the correlations of the
idiosyncratic returns.

The reference of each check is the definition. The slot gives the correlations of its estimator on
the standardised idiosyncratic returns, and the published variances give the scale:
`esigma[i, j] = rho[i, j] * sqrt(ev[i] * ev[j])`, with `esigma[i, i] = ev[i]`. The first test set
builds returns with a known idiosyncratic covariance, so it reads the truth.
=#
using Statistics, LinearAlgebra, StableRNGs, Random, Dates, Distributions
include(joinpath(@__DIR__, "test06c_setup.jl"))
const ICS = PortfolioOptimisers

function ics_factors()
    return ["market" => ConstantExposure(),
            "industry" => OneHotExposure(; field = "industry", family = "industry"),
            "size" => CompositeExposure(; descriptors = [LogMarketCap()], family = "style"),
            "value" => CompositeExposure(; descriptors = [BookToPrice()], family = "style")]
end
# A panel with late listings, delistings and missing returns. `issuer` names pairs of assets, and
# the assets of one issuer share half of their variance beyond the factors.
function ics_panel(; n_assets = 40, n_observations = 160, seed = 3006, kw...)
    rd = synthetic_asset_panel(; n_assets, n_observations, n_industries = 3,
                               rng = StableRNG(seed), kw...).rd
    return ics_issuers(rd,
                       repeat(permutedims(["i$(cld(i, 2))" for i in 1:n_assets]),
                              n_observations))
end
function ics_issuers(rd, issuer)
    T, N = size(rd.X)
    z = 0.02 .* randn(StableRNG(77), T, N)
    X = rd.X .+ [z[t, cld(i, 2)] for t in 1:T, i in 1:N]
    f = asset_panel([CategoricalPanelInput(; name = "issuer", vals = issuer)];
                    amsk = rd.pnl.amsk, emsk = rd.pnl.emsk)
    kept = filter(p -> p.name != "issuer", rd.pnl.pf)
    pnl = AssetPanel(; pf = vcat(kept, f.pf), amsk = rd.pnl.amsk, emsk = rd.pnl.emsk)
    return ReturnsResult(; nx = rd.nx, X = X, ts = rd.ts, pnl = pnl)
end
ics_rows(rd, r) = ICS.port_opt_view(rd, r, :)
function ics_prior(ce; kw...)
    return CrossSectionalFactorPrior(; lambda = 1, factors = ics_factors(), min_assets = 5,
                                     ce = ce, kw...)
end
# The standardised idiosyncratic returns that the slot reads, and the active mask of their rows.
function ics_residuals(pe, pr, rd)
    r = (size(rd.X, 1) - size(pr.rr.vs, 1) + 1):size(rd.X, 1)
    amr, emr = rd.pnl.amsk[r, :], rd.pnl.emsk[r, :]
    eps = ICS.leverage_one_residuals(pe.leverage_one_mask, pr.rr.csr.h1, pr.rr.csr.eps)
    # The variance reads the residual of a Leverage-One Pair under its own rule (#3165).
    gap = isa(pe.variance_leverage_one_mask, MaskedLeverageOne)
    Ev = gap ? ifelse.(pr.rr.csr.h1, NaN, pr.rr.csr.eps) : pr.rr.csr.eps
    _, V = ICS.warmup_variance_series(pe.ve, Ev; dims = 1, emsk = emr, amsk = amr)
    return ICS.cross_sectional_standardised_residuals(eps, V, amr, nothing), amr, r
end
ics_investable(pr) = findall(isfinite, diag(pr.sigma))
ics_close(a, b; rtol = 1e-10) = isapprox(a, b; rtol = rtol, nans = true)
# A plain estimator with no repair of its own, whose matrix is indefinite: each three assets
# in turn have the correlations 0.9, 0.9 and -0.9, so the smallest eigenvalue is -0.8.
struct IcsIndefiniteCov <: ICS.AbstractCovarianceEstimator end
function Statistics.cov(::IcsIndefiniteCov, X::ICS.MatNum; kwargs...)
    N = size(X, 2)
    R = Matrix{Float64}(I, N, N)
    for k in 1:3:(N - 2)
        R[k, k + 1] = R[k + 1, k] = R[k, k + 2] = R[k + 2, k] = 0.9
        R[k + 1, k + 2] = R[k + 2, k + 1] = -0.9
    end
    return R
end

@testset "The idiosyncratic covariance slot" begin
    rd = ics_panel()
    shares = BlockDiagonalCovariance(; group = "issuer", links = nothing,
                                     min_group_cor = nothing)
    ew = ExpWeightedCovariance(; centring = PreCentred())

    @testset "The risk of a pair of share classes reads their common part" begin
        # Assets 1 and 2 are two share classes: their idiosyncratic returns share one part, so
        # their correlation is 0.9. The variance of `x1 - x2` is `2 s^2 (1 - 0.9)`, and a
        # diagonal gives about `2 s^2`, ten times too much. The share classes load on the market
        # alike, so the systematic part of the pair is zero. The market is the mean of the `N`
        # returns, so the idiosyncratic return of asset 1 is `x1` less that mean. Its variance
        # is `s^2 (1 - 2 (1 + rho) / N + (N + 2 rho) / N^2)`, and `x1 - x2` does not change.
        rng = StableRNG(5)
        T, N, s, rho = 3000, 24, 0.02, 0.9
        c = randn(rng, T)
        E = s .* randn(rng, T, N)
        for i in 1:2
            E[:, i] .= sqrt(rho) .* s .* c .+ sqrt(1 - rho) .* E[:, i]
        end
        X = 0.01 .* randn(rng, T) .+ E
        issuer = repeat(permutedims([i <= 2 ? "one" : "i$i" for i in 1:N]), T)
        pnl = asset_panel([NumericPanelInput(; name = "market_cap", vals = ones(T, N)),
                           CategoricalPanelInput(; name = "issuer", vals = issuer)])
        rs = ReturnsResult(; nx = ["a$i" for i in 1:N], X = X, pnl = pnl)
        function risk(ce)
            pr = prior(CrossSectionalFactorPrior(; lambda = 1, bp = 0.0, min_assets = 5,
                                                 factors = ["market" => ConstantExposure()],
                                                 ve = SimpleVariance(), ce = ce), rs)
            w = [1.0; -1.0; zeros(N - 2)]
            return dot(w, pr.sigma, w), pr
        end
        truth = 2 * s^2 * (1 - rho)
        v0, p0 = risk(nothing)
        diagonal = 2 * s^2 * (1 - 2 * (1 + rho) / N + (N + 2 * rho) / N^2)
        @test isapprox(v0, diagonal; rtol = 0.1)
        inner = Covariance()
        for ce in (BlockDiagonalCovariance(; ce = inner, group = "issuer", links = nothing,
                                           min_group_cor = nothing),
                   ThresholdedCovariance(; ce = inner, t = 0.3))
            v, p = risk(ce)
            @test isapprox(v, truth; rtol = 0.15)
            # The slot adds the correlation alone: the means and the variances do not move.
            @test p.mu == p0.mu && diag(p.sigma) ≈ diag(p0.sigma)
            @test diag(p.rr.esigma) == p.rr.vs[end, :] == p0.rr.esigma
            @test count(!iszero, p.rr.esigma) == N + 2
            @test transpose(p.chol) * p.chol ≈ p.sigma
        end
    end

    @testset "An empty slot gives the diagonal of the latest variances" begin
        pr = prior(ics_prior(nothing), rd)
        @test isnothing(CrossSectionalFactorPrior(; factors = ics_factors()).ce)
        @test isequal(pr.rr.esigma, pr.rr.vs[end, :])
    end

    @testset "The block is the correlation of the estimator at the scale of the variances: $name" for (name,
                                                                                                       ce) in
                                                                                                      ("a plain estimator" =>
                                                                                                           ExpWeightedCovariance(;
                                                                                                                                 centring = PreCentred()),
                                                                                                       "a threshold" =>
                                                                                                           ThresholdedCovariance(;
                                                                                                                                 ce = ew,
                                                                                                                                 t = 0.2),
                                                                                                       "known groups" =>
                                                                                                           shares,
                                                                                                       "links" =>
                                                                                                           BlockDiagonalCovariance(;
                                                                                                                                   ce = ew))
        pe = ics_prior(ce)
        # This check reads the step itself, so no square root stands between the estimator
        # and the block.
        pr = prior(ics_prior(nothing), rd)
        S, amr, r = ics_residuals(pe, pr, rd)
        ev = pr.rr.vs[end, :]
        grp = ICS.cross_sectional_known_groups(ce, rd.pnl, r)
        D = ICS.cross_sectional_idiosyncratic_covariance(ce, pe.scomp, pe.min_core, S, ev,
                                                         amr, grp)
        kw = isnothing(grp) ? (;) : (; groups = grp.codes)
        C = cov(ce, S; amsk = amr, kw...)
        i = findall(isfinite, ev)
        R = cov2cor(C[i, i])
        @test isapprox(D[i, i], ifelse.(isfinite.(R), R, 0.0) .* sqrt.(ev[i] * ev[i]');
                       rtol = 1e-10)
        @test isequal(diag(D), ev) && issymmetric(D[i, i])
        @test ics_close(prior(pe, rd).rr.esigma, D)
    end

    @testset "Known Groups keep the pairs of one issuer alone" begin
        pr = prior(ics_prior(shares), rd)
        i = ics_investable(pr)
        D = pr.rr.esigma
        same = [cld(a, 2) == cld(b, 2) for a in i, b in i]
        @test all(iszero, D[i, i][.!same])
        @test count(!iszero, D[i, i]) > length(i)
        @test isposdef(D[i, i])
        # The pairs carry the common part that the panel adds.
        off = [D[a, b] / sqrt(D[a, a] * D[b, b]) for a in i
               for b in i if b == a + 1 && isodd(a)]
        @test !isempty(off) && mean(off) > 0.2
    end

    @testset "The correlation does not read the warm-up of the variance" begin
        # `min_obs` states when the prior publishes a variance. The variance itself does not
        # read it, so the correlation of two assets with a published variance does not either.
        # `ew` and `shares` get no repair from the prior that reads the whole block, so the
        # block of the assets with a variance in both fits is the same in both.
        for ce in (ew, shares)
            rr1, rr40 = map((1, 40)) do m
                ve = ExpWeightedVariance(; centring = PreCentred(), min_obs = m)
                return prior(ics_prior(ce; ve = ve), rd).rr
            end
            i = findall(isfinite, diag(rr40.esigma))
            @test length(i) > 10
            # The longer warm-up hides variances of these assets, so the rule has rows to read.
            @test count(isfinite, rr1.vs[:, i]) > count(isfinite, rr40.vs[:, i])
            @test rr1.esigma[i, i] ≈ rr40.esigma[i, i]
        end
        # The published variances hold no value there, so the scenarios keep their average.
        ve = ExpWeightedVariance(; centring = PreCentred(), min_obs = 40)
        a, b = prior(ics_prior(nothing; ve = ve), rd), prior(ics_prior(shares; ve = ve),
                                                             rd)
        @test isequal(a.X, b.X) && isequal(a.mu, b.mu) && isequal(a.rr.vs, b.rr.vs)
    end

    @testset "An estimated centre keeps the warm-up of the variance out of the correlation" begin
        # Under a known centre of zero the last return has its full weight in the variance, so
        # `|z|` after `n` returns is at most `sqrt((1 - d^n) / (1 - d))`. An estimated centre
        # gives no bound: after two returns the variance reads their difference alone.
        d = 0.97
        x = reshape([0.02, 0.0201, -0.01, 0.015, 0.003, -0.022], :, 1)
        z(c) = x ./ sqrt.(ICS.warmup_variance_series(ExpWeightedVariance(; decay = d,
                                                                         centring = c), x)[2])
        @test all(abs.(z(PreCentred())) .<=
                  sqrt.((1 .- d .^ axes(x, 1)) ./ (1 - d)) .* (1 + 1e-12))
        @test abs(z(EstimatedCentring())[2]) > 100
        known = ICS.standardises_in_warmup
        @test known(ExpWeightedVariance(; centring = PreCentred()))
        @test known(RegimeAdjustedExpWeightedVariance(; centring = PreCentred()))
        @test !known(ExpWeightedVariance()) && !known(RegimeAdjustedExpWeightedVariance())
        @test !known(SimpleVariance())
        # The block is the correlation over the rows with a published variance, in the batch
        # fit and in the fold, for a `ce` that folds and for one that refits.
        for ve in (ExpWeightedVariance(; min_obs = 40),
                   RegimeAdjustedExpWeightedVariance(; min_obs = 40)),
            ce in (ThresholdedCovariance(; ce = ew), shares)

            pe = ics_prior(ce; ve = ve)
            pr = prior(pe, rd)
            Sw, amr, r = ics_residuals(pe, pr, rd)
            eps = ICS.leverage_one_residuals(pe.leverage_one_mask, pr.rr.csr.h1,
                                             pr.rr.csr.eps)
            S = ICS.cross_sectional_standardised_residuals(eps, pr.rr.vs, amr, nothing)
            grp = ICS.cross_sectional_known_groups(ce, rd.pnl, r)
            D(S) = ICS.cross_sectional_idiosyncratic_covariance(ce, pe.scomp, pe.min_core,
                                                                S, pr.rr.vs[end, :], amr,
                                                                grp)
            @test count(isfinite, Sw) > count(isfinite, S)
            @test ics_close(pr.rr.esigma, D(S)) && !ics_close(pr.rr.esigma, D(Sw))
            st = partial_fit!(pe, ics_rows(rd, 1:60))
            st = partial_fit!(partial_fit!(st, ics_rows(rd, 61:61)), ics_rows(rd, 62:160))
            @test ics_close(prior(st).rr.esigma, pr.rr.esigma; rtol = 1e-9)
            @test ics_close(prior(st).sigma, pr.sigma; rtol = 1e-9)
        end
    end

    @testset "The carry fold gives the batch fit: $(nameof(typeof(ce)))" for ce in
                                                                             (ThresholdedCovariance(;
                                                                                                    ce = ew,
                                                                                                    t = 0.2),
                                                                              ThresholdedCovariance(;
                                                                                                    ce = Covariance(),
                                                                                                    t = 0.2),
                                                                              BlockDiagonalCovariance(;
                                                                                                      group = "issuer",
                                                                                                      links = nothing,
                                                                                                      min_group_cor = nothing),
                                                                              BlockDiagonalCovariance(;
                                                                                                      ce = ExpWeightedCovariance()))
        # The label of asset 5 changes inside the rows of the second step, so the fold must
        # read the labels again.
        T, N = size(rd.X)
        issuer = repeat(permutedims(["i$(cld(i, 2))" for i in 1:N]), T)
        issuer[111:end, 5] .= "i1"
        rn = ics_issuers(rd, issuer)
        pe = ics_prior(ce)
        for r in ((60, 160), (60, 100, 130, 160), (60, 61, 62, 160))
            st = partial_fit!(pe, ics_rows(rn, 1:r[1]))
            for k in 2:length(r)
                @test ics_close(prior(st).sigma, prior(pe, ics_rows(rn, 1:r[k - 1])).sigma;
                                rtol = 1e-9)
                st = partial_fit!(st, ics_rows(rn, (r[k - 1] + 1):r[k]))
            end
            a, b = prior(st), prior(pe, rn)
            @test ics_close(a.sigma, b.sigma; rtol = 1e-9) && isequal(a.mu, b.mu)
            @test ics_close(a.rr.esigma, b.rr.esigma; rtol = 1e-9)
        end
        if ICS.cross_sectional_correlation_folds(ce)
            @test ics_prior(ce; carry = FoldOnly()).ce === ce
        else
            @test_throws r"`ce` \(BlockDiagonalCovariance\) does not fold" ics_prior(ce;
                                                                                     carry = FoldOnly())
        end
    end

    @testset "The correlation divides by the variance under its own Leverage-One rule: $(nameof(typeof(ce)))" for ce in
                                                                                                                  (ThresholdedCovariance(;
                                                                                                                                         ce = ew,
                                                                                                                                         t = 0.05),
                                                                                                                   shares)
        # Asset 1 is alone in its industry up to row 70, where asset 3 joins it. Its residual
        # is zero up to there. `variance_leverage_one_mask` states whether the variance reads the zeros.
        rng = StableRNG(3165)
        T, N = 120, 12
        lvl = repeat(permutedims([a == 1 ? "A" : (a in (2, 4) ? "B" : "C") for a in 1:N]),
                     T)
        lvl[71:T, 3] .= "A"
        c = 0.01 .* randn(rng, T, N)
        X = 0.01 .* randn(rng, T, N) .+ [c[t, cld(i, 2)] for t in 1:T, i in 1:N]
        pnl = asset_panel([NumericPanelInput(; name = "market_cap",
                                             vals = repeat(exp.(randn(rng, 1, N)), T)),
                           CategoricalPanelInput(; name = "industry", vals = lvl),
                           CategoricalPanelInput(; name = "issuer",
                                                 vals = repeat(permutedims(["i$(cld(i, 2))"
                                                                            for i in 1:N]),
                                                               T))])
        rl = ReturnsResult(; nx = ["a$i" for i in 1:N], X = X, pnl = pnl)
        blocks = map((UnmaskedLeverageOne(), MaskedLeverageOne())) do rule
            pe = CrossSectionalFactorPrior(; lambda = 1, min_assets = 3, ce = ce,
                                           ve = ExpWeightedVariance(;
                                                                    centring = PreCentred(),
                                                                    min_obs = 10),
                                           variance_leverage_one_mask = rule,
                                           families = ["industry" => nothing],
                                           factors = ["market" => ConstantExposure(),
                                                      "industry" => OneHotExposure(;
                                                                                   field = "industry",
                                                                                   family = "industry")])
            pr = prior(pe, rl)
            @test all(pr.rr.csr.h1[1:69, 1]) && !any(pr.rr.csr.h1[71:end, 1])
            S, amr, r = ics_residuals(pe, pr, rl)
            grp = ICS.cross_sectional_known_groups(ce, pnl, r)
            D = ICS.cross_sectional_idiosyncratic_covariance(ce, pe.scomp, pe.min_core, S,
                                                             pr.rr.vs[end, :], amr, grp)
            @test ics_close(pr.rr.esigma, D)
            @test all(isfinite, D) && count(!iszero, D) > N
            # Each step gives the batch fit, on both sides of the row at which asset 3 joins.
            st = partial_fit!(pe, ics_rows(rl, 1:60))
            for q in (61:69, 70:70, 71:71, 72:72, 73:T)
                st = partial_fit!(st, ics_rows(rl, q))
                a, b = prior(st), prior(pe, ics_rows(rl, 1:last(q)))
                @test ics_close(a.rr.vs, b.rr.vs)
                @test ics_close(a.rr.esigma, b.rr.esigma; rtol = 1e-9)
                @test ics_close(a.sigma, b.sigma; rtol = 1e-9)
            end
            return cov2cor(D)
        end
        # The zeros make the first returns of asset 1 after row 70 too large, so the rule moves
        # its correlations.
        @test !isapprox(blocks[1][1, :], blocks[2][1, :]; rtol = 1e-3)
    end

    @testset "The constructor refuses an estimator that the prior cannot fit" begin
        @test_throws ArgumentError ics_prior(SimpleVariance())
        for ce in (ThresholdedCovariance(; ce = shares, t = 0.1),
                   PortfolioOptimisersCovariance(; ce = shares),
                   BlockDiagonalCovariance(; ce = shares),
                   Covariance(; me = PriorExpectedReturns(; pe = ics_prior(nothing))))
            @test_throws r"reads a Panel Field inside a" ics_prior(ce)
        end
        # A Panel Field that the panel does not hold is refused by the fit.
        bad = BlockDiagonalCovariance(; group = "not_there", links = nothing,
                                      min_group_cor = nothing)
        @test_throws KeyError prior(ics_prior(bad), rd)
        @test_throws r"holds no Panel Field named `not_there`" prior(ics_prior(bad), rd)
    end

    @testset "A plain estimator with an indefinite block gives the `NaN` estimate, and the default threshold of zero repairs it" begin
        # The prior repairs no plain estimator. The default threshold of zero cuts nothing and
        # repairs the block.
        ce = IcsIndefiniteCov()
        raw = @test_logs((:warn, r"has no square root"), match_mode = :any,
                         prior(ics_prior(ce), rd))
        @test ICS.prices_no_asset(raw)
        fixed = prior(ics_prior(ThresholdedCovariance(; ce = ce)), rd)
        i = ics_investable(fixed)
        D = fixed.rr.esigma[i, i]
        @test isposdef(D)
        @test diag(D) == fixed.rr.vs[end, i]
        @test count(!iszero, D) > length(i)
    end

    @testset "The steps have one type" begin
        S = randn(StableRNG(1), 80, 4)
        am = trues(80, 4)
        ev = [1.0, 2.0, 3.0, 4.0]
        g = ICS.KnownGroups([1, 1, 2, 2], ["a", "b"])
        f(ce) = ICS.cross_sectional_idiosyncratic_covariance(ce, DiagonalCompletion(),
                                                             FractionOf(0.5), S, ev, am, g)
        @test @inferred(ICS.cross_sectional_rescaled_covariance([4.0 1.0; 1.0 1.0],
                                                                [1.0, 9.0])) ≈
              [1.0 1.5; 1.5 9.0]
        @test f(nothing) === ev
        @test f(BlockDiagonalCovariance(; group = "x", links = nothing,
                                        min_group_cor = nothing)) isa Matrix{Float64}
        @test eltype(ICS.cross_sectional_rescaled_covariance(Float32[4 1; 1 1],
                                                             Float32[1, 9])) === Float32
    end
end
