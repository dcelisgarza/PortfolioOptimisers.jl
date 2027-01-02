#=
The Cross-Sectional Factor Prior (issues #725 and #739, map #643).

WHAT THIS FILE GATES. The estimator builds a point-in-time factor model from an Asset Panel and
lifts it onto the assets. Four identities are exact and are asserted at machine precision, because
each one is a construction rather than an estimate:

 1. `Ms[t - lag] f_t + eps_t == X_t` on every eligible pair. The realised factor returns expand
    with the LAGGED family ratios exactly so that this holds.
 2. `L F L' + D == sigma` on the investable block, and `chol' chol == sigma` beside it.
 3. `mu == M f_pr.mu + b` on the investable assets. `b` is zero until a Return Forecast
    Estimator fills it, and the identity holds either way.
 4. A constrained Factor Family drives the benchmark-weighted sum of its factor returns to zero,
    again under the LAGGED ratios.

The recovery testset is statistical, not exact: the synthetic panel's Panel Fields are noisy
functions of the true loadings, so a fitted exposure correlates with the truth rather than equalling
it. The one exception is the industry block, which a one-hot exposure recovers exactly.

THE FOUR STORED CASES ARE THE ORACLE'S OWN OUTPUT.
`CrossSectionalFactorPriorFactorReturns.csv.gz` and
`CrossSectionalFactorPriorFamilyFactorReturns.csv.gz` hold the factor returns the oracle's
own prior produced, driven on the panel `csfp_oracle_case` rebuilds, with the
same four factors, the same lag, the same two capitalisation powers and the same factor prior.
`CrossSectionalFactorPriorForecastMu.csv.gz` and
`CrossSectionalFactorPriorFamilyForecastMu.csv.gz` hold the expected returns the same prior
produced on the same panel, with its fixed-weighted forecast over `signal`, a shrinkage of one and a
confidence of one. The forecast itself agrees BIT FOR BIT, the factor mean to 1.1e-18 and the
expected returns to 1.6e-17, in both the plain and the constrained-family case. The
whole fit was diffed the same way before the cases were stored, over 40 assets and 120 observations:
the loadings and the benchmark weights agree BIT FOR BIT, the regression weights to 5.7e-14, the
factor returns to 1.3e-16, the idiosyncratic returns to 5.9e-16 and the factor mean to 1.1e-18, in
both the plain and the constrained-family case. The two libraries solve the same weighted least
squares by different routes -- this one factorises the weighted design, the oracle
solves the normal equations -- so machine precision is the agreement to expect.

The panel of those testsets is fully active and carries no blank cell, and its two style exposures
are standardised in the test rather than by a Descriptor. Both choices are deliberate: they take
every departure below out of the picture, so the stored cases measure the fit alone. Issue #721
already diffed the Factor Exposures themselves.

ONE DEPARTURE FROM THE ORACLE, recorded in the resolution comment of #725. Two
others are gone. The first, recorded in that of #739, went with issue #835, which built ADR 0112, so
the Return Forecast Estimator now reads the WHOLE carrier and answers on the block's rows. The
second went with issue #925, below.

  - The benchmark mask and the eligibility mask both drop a pair whose market capitalisation is not
    finite. The oracle lets such a pair carry a `NaN` weight. The library refuses
    a non-finite capitalisation on an eligible pair, and `exposure_benchmark_weights` already zeroes
    a non-finite weight, so dropping the pair is what the library's own convention asks for.

THE IDIOSYNCRATIC OVERLAY'S FILL VALUE IS KEYED ON THE ESTIMATOR (issue #925). The overlay used to
write a zero at every standardised residual that was still not finite, which happens only where the
asset is inactive, and it wrote it unconditionally: no estimator in the `ce` slot ever saw the gap.
It now asks `ce` what a gapped cell is worth to it with `gap_fill_value`. A plain moment estimator
takes the fallback zero, because it refuses a gapped sample outright; a gap-aware one answers `NaN`,
which leaves the gap where it is and is handed the panel's active mask beside it. The slot is empty by
default, and the overlay is `ThresholdedCovariance(; ce, t)` in it (#3006).
`ExpWeightedCovariance(; centring = PreCentred())` as its inner estimator is what the oracle's own
default is. `gap_fill_value` recurses
through a composite that forwards the sample untouched, and `test_08z` gates the trait itself.
=#
using Statistics, Distributions, Dates, Random, Clarabel
include(joinpath(@__DIR__, "test06c_setup.jl"))
include(joinpath(@__DIR__, "parity_grid.jl"))

# A prior of a caller that states each keyword of the returns-data method and takes no other.
struct StatedKeywordPrior <: PortfolioOptimisers.AbstractLowOrderPriorEstimator_Asset end
function PortfolioOptimisers.prior(::StatedKeywordPrior, X::PortfolioOptimisers.MatNum, F,
                                   pnl; iv, ivpa, ne, E, nx, strict, dims, cache_reg)
    return LowOrderPrior(; X = X, mu = vec(mean(X; dims = 1)), sigma = cov(X))
end
# A prior and a Return Forecast Estimator of a caller that hold another one, and state its answer.
struct HoldingPrior{T} <: PortfolioOptimisers.AbstractLowOrderPriorEstimator_Asset
    pe::T
end
function PortfolioOptimisers.prior(p::HoldingPrior, X::PortfolioOptimisers.MatNum, args...;
                                   kwargs...)
    return prior(p.pe, X, args...; kwargs...)
end
function PortfolioOptimisers.reads_timestamps(p::HoldingPrior)
    return PortfolioOptimisers.reads_timestamps(p.pe)
end
struct HoldingForecast{T} <: PortfolioOptimisers.AbstractReturnForecastEstimator
    rfe::T
end
function PortfolioOptimisers.return_forecast(f::HoldingForecast, rd::ReturnsResult,
                                             csfm::CrossSectionalFactorModel, cre = nothing)
    return return_forecast(f.rfe, rd, csfm, cre)
end
function PortfolioOptimisers.reads_timestamps(f::HoldingForecast)
    return PortfolioOptimisers.reads_timestamps(f.rfe)
end

# The four factors every fast testset fits: a market intercept, the one-hot industry block and two
# style composites. Seven factors over sixty assets keeps `min_assets` at thirty and the fit quick.
function csfp_factors()
    return ["market" => ConstantExposure(),
            "industry" => OneHotExposure(; field = "industry", family = "industry"),
            "size" => CompositeExposure(; descriptors = [LogMarketCap()], family = "style"),
            "value" => CompositeExposure(; descriptors = [BookToPrice()], family = "style")]
end

function csfp_panel(; n_assets::Integer = 60, n_observations::Integer = 300,
                    n_industries::Integer = 4, seed::Integer = 725_001, kwargs...)
    return synthetic_asset_panel(; n_assets = n_assets, n_observations = n_observations,
                                 n_industries = n_industries, rng = StableRNG(seed),
                                 kwargs...)
end

# `Ms[t - lag] f_t + eps_t` against `X_t`, over every pair whose arithmetic is finite. The block's
# exposure history is contemporaneous with the returns, so the identity is checkable from `lag + 1`.
function csfp_reconciliation(pr, rd, lag)
    rr = pr.rr
    Ms, f, eps = rr.Ms, pr.f_pr.X, rr.csr.eps
    T, N = size(eps)
    X = view(rd.X, (size(rd.X, 1) - T + 1):size(rd.X, 1), :)
    d = 0.0
    n = 0
    for t in (lag + 1):T, i in 1:N
        v = LinearAlgebra.dot(view(Ms, i, :, t - lag), view(f, t, :)) + eps[t, i]
        if isfinite(v) && isfinite(X[t, i])
            d = max(d, abs(v - X[t, i]))
            n += 1
        end
    end
    return d, n
end

# The benchmark-weighted sum of a family's factor returns, relative to the sum of the magnitudes of
# its terms. The exposures are read `lag` observations back, because the fit's coefficients are
# coordinates in the basis of that observation.
function csfp_zero_sum(rr, f, ind, lag)
    bw, Ms = rr.bw, rr.Ms
    z = 0.0
    for u in axes(f, 1)
        t = u - lag
        if t < 1
            continue
        end
        s = 0.0
        tot = 0.0
        for k in ind
            c = 0.0
            for a in axes(bw, 2)
                e = Ms[a, k, t]
                if isfinite(e)
                    c += bw[t, a] * e
                end
            end
            s += c * f[u, k]
            tot += abs(c * f[u, k])
        end
        z = max(z, abs(s) / max(tot, eps()))
    end
    return z
end

# The largest benchmark-weighted inner product between a factor of `a` and a factor of `b`.
function csfp_orthogonality(rr, a, b)
    bw, Ms = rr.bw, rr.Ms
    o = 0.0
    for t in axes(Ms, 3), p in a, q in b
        s = 0.0
        for j in axes(bw, 2)
            x = Ms[j, p, t]
            y = Ms[j, q, t]
            if isfinite(x) && isfinite(y)
                s += bw[t, j] * x * y
            end
        end
        o = max(o, abs(s))
    end
    return o
end

function csfp_investable(pr)
    msk = PortfolioOptimisers.investable_mask(pr)
    return isnothing(msk) ? collect(eachindex(pr.mu)) : findall(msk)
end

# The fit keeps the tail of the observation axis: the window left after the Descriptors' warm-up
# and the exposure lag. `pr.X` has one row per surviving observation, so the rows the fit used are
# recoverable from the carrier and that count alone.
fit_rows(rd, pr) = (size(rd.X, 1) - size(pr.X, 1) + 1):size(rd.X, 1)

# The standardised idiosyncratic returns with no fill that the scatter of `pe` reads, and their
# active mask, rebuilt from the result `pr` of the batch fit on `rd`.
function csfp_scatter_input(pe, pr, rd)
    PO = PortfolioOptimisers
    rr = pr.rr
    amr = view(rd.pnl.amsk, fit_rows(rd, pr), :)
    emr = view(rd.pnl.emsk, fit_rows(rd, pr), :)
    Ev = PO.leverage_one_variance_residuals(pe.variance_leverage_one_mask, pe.ve, rr.csr.h1,
                                            rr.csr.eps, 0)
    _, V = PO.cross_sectional_variance_history(pe.ce, pe.ve, Ev, emr, amr)
    E = PO.leverage_one_residuals(pe.leverage_one_mask, rr.csr.h1, rr.csr.eps)
    return PO.cross_sectional_standardised_residuals(E, V, amr, nothing), amr
end

# A matrix processing estimator of a caller, which is not a `MatrixProcessing`. The prior builds it
# and never fits it.
struct CsfpCallerMatrixProcessing <: PortfolioOptimisers.AbstractMatrixProcessingEstimator end
# A matrix processing estimator of a caller that runs the default steps and states the default
# repair, so its lift is the lift of the default `MatrixProcessing` (#1765).
struct CsfpPosdefMatrixProcessing <: PortfolioOptimisers.AbstractMatrixProcessingEstimator end
function PortfolioOptimisers.matrix_processing!(::CsfpPosdefMatrixProcessing,
                                                sigma::PortfolioOptimisers.MatNum,
                                                X::PortfolioOptimisers.MatNum; kwargs...)
    return matrix_processing!(MatrixProcessing(), sigma, X; kwargs...)
end
function PortfolioOptimisers.matrix_processing_posdef(::CsfpPosdefMatrixProcessing)
    return PositiveDefinite()
end

@testset "The estimator, its defaults and its refusals" begin
    PO = PortfolioOptimisers
    pe = CrossSectionalFactorPrior(; factors = csfp_factors())
    @testset "Every default is the oracle's own" begin
        @test isa(pe, PO.AbstractLowOrderPriorEstimator_Asset)
        @test isa(pe.cre, CrossSectionalLinearRegression)
        @test isa(pe.wa, MarketCapWeights)
        @test pe.wa.p == 0.5
        # Issues #1373 and #1374. The factor prior decays on the half-life of the
        # idiosyncratic variance, and both measure a second moment about zero.
        @test isa(pe.pe, EmpiricalPrior)
        @test isa(pe.pe.me, ExpWeightedExpectedReturns)
        @test isa(pe.pe.ce, RegimeAdjustedExpWeightedCovariance)
        @test isa(pe.pe.ce.centring, PreCentred)
        @test isa(pe.ve, RegimeAdjustedExpWeightedVariance)
        @test isa(pe.ve.centring, PreCentred)
        @test pe.pe.me.decay == pe.pe.ce.decay == pe.ve.decay
        # The oracle's threshold is zero by default, which is the diagonal.
        @test isnothing(pe.ce)
        @test isone(pe.bp)
        @test pe.mcap == "market_cap"
        @test pe.bw == "benchmark_weights"
        @test isone(pe.lag)
        @test isnothing(pe.min_assets)
        @test isnothing(pe.rfe)
        # The default Spanned Shrinkage is a rule: the precision blend of the latest spanned
        # part had a smaller error than `lambda = 1` on every measured case. A stated
        # `lambda = 1` gives the mean that the stored parity cases pin.
        @test isa(pe.lambda, PrecisionBlend)
        @test isa(pe.lambda.err, CurrentForecastError)
        @test isone(pe.c)
        @test isnothing(pe.neutralise)
        @test isnothing(pe.families)
    end
    @testset "The three list fields collect Pairs and a dictionary alike" begin
        @test [first(p) for p in pe.factors] == ["market", "industry", "size", "value"]
        d = CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors(),
                                      neutralise = Dict("style" => "industry"),
                                      families = ["industry" => nothing])
        @test [first(p) for p in d.neutralise] == ["style"]
        @test [first(p) for p in d.families] == ["industry"]
        @test_throws ArgumentError CrossSectionalFactorPrior(; lambda = 1,
                                                             factors = ["a" =>
                                                                            ConstantExposure(),
                                                                        "a" =>
                                                                            ConstantExposure()])
        @test_throws PO.IsEmptyError CrossSectionalFactorPrior(; lambda = 1,
                                                               factors = Pair{String, Any}[])
    end
    @testset "A rebuild holds the vectors it was built from (#1825)" begin
        f = csfp_factors()
        fam = ["industry" => nothing]
        p = CrossSectionalFactorPrior(; lambda = 1, factors = f, families = fam)
        @test p.factors === f
        @test p.families === fam
        r = PO.rebuild_struct(p, (; cache = nothing))
        @test r.factors === f
        @test r.families === fam
        # A dictionary, and a key that is not a String, are still collected.
        d = Dict("industry" => nothing)
        q = CrossSectionalFactorPrior(; lambda = 1, factors = f, families = d)
        @test q.families == ["industry" => nothing]
        @test q.families !== d
        @test PO.rebuild_struct(q, (; cache = nothing)).families === q.families
        @test PO.string_key_pairs([:a => 1]) == ["a" => 1]
    end
    @testset "The step selects its route by the type of the state alone (#2662)" begin
        # The step of the prior dispatches on the type of the prior with no parameter, so a
        # field added to the prior leaves the route of each state unchanged. The route reads
        # the type of `pe.cache`: no state or the state of the carry fold takes the carry, and
        # any other state, such as the buffer of `Online`, takes the refit.
        pe = CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors())
        m = which(PO.fold_prior_step, Tuple{typeof(pe), ReturnsResult, Nothing})
        @test m.sig.parameters[2] === CrossSectionalFactorPrior
        route(C) = which(PO.fold_prior_step, Tuple{typeof(pe), C, ReturnsResult, Nothing}).sig.parameters[3]
        carry = Union{Nothing, PO.CrossSectionalCarryState}
        @test route(Nothing) == carry
        @test route(PO.CrossSectionalCarryState) == carry
        @test route(PO.SampleBufferState) === PO.AbstractPartialFitState
        @test route(PO.PriorCarryState) === PO.AbstractPartialFitState
        # The Choice Rule of the carry reads the type of `pe.families`, not a type parameter
        # of the prior.
        fc(F) = which(PO.cross_sectional_fold_choice,
                      Tuple{PO.BatchChoice, F, PO.CrossSectionalCarryState}).sig.parameters[3]
        @test fc(Nothing) === Nothing
        @test fc(Vector{Pair{String, Nothing}}) == AbstractVector{<:Pair}
        rdp = csfp_panel(; n_assets = 20, n_observations = 160, n_industries = 3,
                         seed = 782_101).rd
        rows(r, i) = PO.port_opt_view(r, i, :)
        st = partial_fit!(CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors(),
                                                    min_assets = 5), rows(rdp, 1:150))
        @test isa(st.cache, PO.CrossSectionalCarryState)
        @test isa(partial_fit!(st, rows(rdp, 151:160)).cache, PO.CrossSectionalCarryState)
        o = partial_fit!(PO.update_online_estimator(Online(CrossSectionalFactorPrior(;
                                                                                     lambda = 1,
                                                                                     factors = csfp_factors(),
                                                                                     min_assets = 5))),
                         rows(rdp, 1:150))
        @test isa(o.cache, PO.SampleBufferState)
    end
    @testset "min_assets takes a count or a fraction of the assets of the window (#2661)" begin
        f = csfp_factors()
        est(; kw...) = CrossSectionalFactorPrior(; lambda = 1, factors = f, kw...)
        @test est(; min_assets = 5).min_assets === CountOf(5)
        @test est(; min_assets = 0.5).min_assets === FractionOf(0.5)
        @test_throws DomainError est(; min_assets = 1.0)
        @test PO.cross_sectional_minra(est(), 4, 60) == 30
        @test PO.cross_sectional_minra(est(), 20, 60) == 40
        @test PO.cross_sectional_minra(est(; min_assets = 5), 20, 60) == 5
        @test PO.cross_sectional_minra(est(; min_assets = 0.25), 4, 10) == 3
        # The batch fit and the carry fold resolve a fraction over the assets of the window.
        rdp = csfp_panel(; n_assets = 20, n_observations = 160, n_industries = 3,
                         seed = 782_101).rd
        N = size(rdp.X, 2)
        rows = PO.port_opt_view(rdp, 1:150, :)
        msg = "min_assets = $N eligible assets"
        @test_throws msg prior(est(; min_assets = FractionOf(1)), rows)
        @test_throws msg partial_fit!(est(; min_assets = FractionOf(1)), rows)
        @test isequal(prior(est(; min_assets = FractionOf(0.25)), rows).sigma,
                      prior(est(; min_assets = 5), rows).sigma)
        @test isequal(prior(partial_fit!(est(; min_assets = FractionOf(0.25)), rows)).sigma,
                      prior(partial_fit!(est(; min_assets = 5), rows)).sigma)
        # The mode of the fraction rounds 2.5 assets of ten, to at least one asset (#3018).
        for (r, k) in
            ((nothing, 3), (RoundUp, 3), (RoundNearestTiesUp, 3), (RoundNearest, 2),
             (RoundDown, 2))
            ef(x) = est(; min_assets = FractionOf(x; rounding = r))
            @test PO.cross_sectional_minra(ef(0.25), 4, 10) == k
            @test PO.cross_sectional_minra(ef(0.01), 4, 10) == 1
        end
        # The batch fit and the carry fold read the mode: a floor of `N - 0.6` assets is `N`
        # under `RoundUp` and `N - 1` under `RoundDown`.
        answer(f) =
            try
                f().sigma
            catch err
                sprint(showerror, err)
            end
        for (r, k) in ((RoundUp, N), (RoundDown, N - 1))
            pf = est(; min_assets = FractionOf((N - 0.6) / N; rounding = r))
            pk = est(; min_assets = k)
            @test PO.cross_sectional_minra(pf, 4, N) == k
            @test isequal(answer(() -> prior(pf, rows)), answer(() -> prior(pk, rows)))
            @test isequal(answer(() -> prior(partial_fit!(pf, rows))),
                          answer(() -> prior(partial_fit!(pk, rows))))
        end
    end
    @testset "A pin has nothing to read from a buffer that fits nothing or holds no panel (#1912)" begin
        # A pinned choice writes the dropped member of each family into `families` at the first
        # fit of the refit route, and a step with nothing to fit leaves the family as written.
        rdp = csfp_panel(; n_assets = 20, n_observations = 160, n_industries = 3,
                         seed = 782_101).rd
        rows(r, i) = PO.port_opt_view(r, i, :)
        est(; kw...) = CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors(),
                                                 families = ["industry" => nothing],
                                                 choice = PinnedChoice(), min_assets = 5,
                                                 kw...)
        refit(e, r) = partial_fit!(PO.update_online_estimator(Online(e)), r)
        # Too few rows follow the warm-up for a first fit, so there is nothing to pin yet.
        @test only(refit(est(), rows(rdp, 1:2)).families) == ("industry" => nothing)
        # The first fit pins the member, and the refit answers the batch fit.
        o = refit(est(), rows(rdp, 1:150))
        name = last(only(o.families))
        @test startswith(name, "industry=")
        b = prior(est(), rows(rdp, 1:150))
        po = prior(o)
        @test isequal(po.mu, b.mu)
        @test isequal(po.sigma, b.sigma)
        # Every observation is a gap of the Shared Series, so a fit keeps none: nothing pins.
        rdg = ReturnsResult(; nx = rdp.nx, X = rdp.X, nb = ["BM"],
                            B = fill(NaN, size(rdp.X, 1)), pnl = rdp.pnl, ts = rdp.ts)
        og = refit(est(; x_src = ExcessSource()), rows(rdg, 1:50))
        @test only(og.families) == ("industry" => nothing)
        # The returns record no Asset Panel, which the exposures are read from.
        rdn = ReturnsResult(; nx = rdp.nx, X = rdp.X)
        @test only(refit(est(), rdn).families) == ("industry" => nothing)
        # A family that names its dropped member is already pinned, and stays as written.
        pinned = est(; families = ["industry" => name])
        @test only(refit(pinned, rows(rdp, 1:150)).families) == ("industry" => name)
        @test isequal(prior(refit(pinned, rows(rdp, 1:150))).mu, b.mu)
        # A pin on a member that the fit does not choose stays as written too, and the refit
        # answers the batch fit under that pin, not under the member the fit chooses (#1926).
        # The basis honours a pinned member, so the exit for a set with every member pinned
        # is a short cut: it gives the families that the steps after it give.
        other = "industry=Banks"
        @test other != name
        pinned_other = est(; families = ["industry" => other])
        o_other = refit(pinned_other, rows(rdp, 1:150))
        @test only(o_other.families) == ("industry" => other)
        b_other = prior(pinned_other, rows(rdp, 1:150))
        @test isequal(prior(o_other).mu, b_other.mu)
        @test !isequal(b_other.mu, b.mu)
    end
    @testset "The scalar guards" begin
        f = csfp_factors()
        @test_throws DomainError ThresholdedCovariance(; t = 1.5)
        @test_throws DomainError CrossSectionalFactorPrior(; lambda = 1, factors = f,
                                                           bp = -1.0)
        @test_throws DomainError CrossSectionalFactorPrior(; lambda = 1, factors = f,
                                                           lag = 0)
        @test_throws DomainError CrossSectionalFactorPrior(; lambda = 1, factors = f,
                                                           min_assets = 0)
        @test_throws DomainError CrossSectionalFactorPrior(; factors = f, lambda = 1.5)
        @test_throws DomainError CrossSectionalFactorPrior(; lambda = 1, factors = f,
                                                           c = -0.1)
        @test_throws PO.IsEmptyError CrossSectionalFactorPrior(; lambda = 1, factors = f,
                                                               mcap = "")
        @test_throws PO.IsEmptyError CrossSectionalFactorPrior(; lambda = 1, factors = f,
                                                               bw = "")
    end
    @testset "A factor must read its benchmark weights from the field the prior writes" begin
        size_w = CompositeExposure(; descriptors = [LogMarketCap()], bw = "w")
        size2_w = DerivedExposure(; source = "size", f = x -> abs2.(x), bw = "w")
        size_d = CompositeExposure(; descriptors = [LogMarketCap()])
        # Each member that reads benchmark weights is checked on its own.
        @test_throws ArgumentError CrossSectionalFactorPrior(; lambda = 1,
                                                             factors = ["size" => size_w])
        @test_throws ArgumentError CrossSectionalFactorPrior(; lambda = 1,
                                                             factors = ["size" => size_d,
                                                                        "size2" => size2_w])
        @test_throws ArgumentError CrossSectionalFactorPrior(; lambda = 1,
                                                             factors = ["size" => size_d],
                                                             bw = "w")
        # A member that reads no benchmark weight passes whatever the prior names.
        p = CrossSectionalFactorPrior(; lambda = 1,
                                      factors = ["market" => ConstantExposure(),
                                                 "industry" =>
                                                     OneHotExposure(; field = "industry",
                                                                    family = "industry"),
                                                 "size" => size_w, "size2" => size2_w],
                                      bw = "w")
        @test p.bw == "w"
        # The name is a label and nothing more: renaming it on both sides fits the same model.
        rd = csfp_panel(; n_assets = 20, n_observations = 60, n_industries = 3,
                        seed = 782_001).rd
        fd = ["market" => ConstantExposure(), "size" => size_d]
        fw = ["market" => ConstantExposure(), "size" => size_w]
        pd = prior(CrossSectionalFactorPrior(; lambda = 1, factors = fd, min_assets = 5),
                   rd)
        pw = prior(CrossSectionalFactorPrior(; lambda = 1, factors = fw, min_assets = 5,
                                             bw = "w"), rd)
        # An asset the fit states no variance for is `NaN` in both, so `==` cannot compare them.
        @test isequal(pw.mu, pd.mu)
        @test isequal(pw.sigma, pd.sigma)
        @test any(isnan, diag(pd.sigma))
    end
    @testset "A matrix with no panel is refused by name" begin
        rd = csfp_panel(; n_assets = 10, n_observations = 20, n_industries = 2).rd
        @test_throws PO.IsNothingError prior(pe, rd.X)
        @test_throws PO.IsNothingError prior(pe, rd.X, nothing, nothing)
        # A carrier with no panel reads the universe of its finiteness (#1882), and the
        # exposure that reads a Panel Field names the field it does not find.
        @test_throws KeyError prior(pe, ReturnsResult(; nx = rd.nx, X = rd.X))
        # The residual declaration has no shape that can express this estimator's block.
        @test_throws ArgumentError PO.factor_residual_config(pe)
    end
end

@testset "The exposure history and its dependency order" begin
    PO = PortfolioOptimisers
    rd = csfp_panel(; n_assets = 12, n_observations = 40, n_industries = 3).rd
    mcap = PO.panel_field_values(rd, "market_cap")
    msk = isfinite.(rd.X) .& rd.pnl.emsk
    PO.cross_sectional_cap_finite!(msk, mcap)
    W = PO.cross_sectional_cap_weights(1.0, mcap, msk)
    rdb = PO.cross_sectional_benchmark_returns(rd, "benchmark_weights", W)
    @testset "The panel gains the benchmark weights, and refuses to overwrite a field" begin
        @test PO.panel_field(rdb.pnl, "benchmark_weights").vals == W
        @test length(rdb.pnl.pf) == length(rd.pnl.pf) + 1
        # A field of the same name may be one the caller built, so writing over it would lose
        # data without a word. The helper refuses it, and so does the fit that calls it.
        @test_throws ArgumentError PO.cross_sectional_benchmark_returns(rdb,
                                                                        "benchmark_weights",
                                                                        2 .* W)
        pe = CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors(),
                                       min_assets = 5)
        @test_throws ArgumentError prior(pe, rdb)
        # Another name for the prior's field clears the clash.
        rdw = PO.cross_sectional_benchmark_returns(rdb, "w", 2 .* W)
        @test PO.panel_field(rdw.pnl, "w").vals == 2 .* W
        @test PO.panel_field(rdw.pnl, "benchmark_weights").vals == W
    end
    @testset "A derived member is computed after its source, wherever it is written" begin
        f = ["size2" => DerivedExposure(; source = "size", f = x -> abs2.(x)),
             "size" =>
                 CompositeExposure(; descriptors = [LogMarketCap()], family = "style"),
             "market" => ConstantExposure()]
        lay, src = PO.cross_sectional_exposure_order(f)
        # The source and the constant member read nothing of each other, so they share a layer.
        @test lay == [[2, 3], [1]]
        @test src == [2, 0, 0]
        hist = PO.cross_sectional_exposure_history(f, rdb)
        # The factor axis keeps the order the caller wrote, whatever order the fit took.
        @test hist.nf == ["size2", "size", "market"]
        @test hist.fam == ["style", "style", "market"]
        @test size(hist.Ms) == (size(rd.X, 2), 3, size(rd.X, 1))
        @test isequal(permutedims(hist.Ms[:, 1, :]),
                      factor_exposure(last(f[1]), rdb, permutedims(hist.Ms[:, 2, :])))
    end
    @testset "An unknown source, a self-reference and a cycle are refused" begin
        @test_throws ArgumentError PO.cross_sectional_exposure_order(["a" =>
                                                                          DerivedExposure(;
                                                                                          source = "b",
                                                                                          f = identity)])
        @test_throws ArgumentError PO.cross_sectional_exposure_order(["a" =>
                                                                          DerivedExposure(;
                                                                                          source = "a",
                                                                                          f = identity)])
        @test_throws ArgumentError PO.cross_sectional_exposure_order(["a" =>
                                                                          DerivedExposure(;
                                                                                          source = "b",
                                                                                          f = identity),
                                                                      "b" =>
                                                                          DerivedExposure(;
                                                                                          source = "a",
                                                                                          f = identity)])
    end
    @testset "A one-hot source is refused, because a derived member reads one exposure" begin
        f = ["industry" => OneHotExposure(; field = "industry", family = "industry"),
             "d" => DerivedExposure(; source = "industry", f = identity)]
        @test_throws ArgumentError PO.cross_sectional_exposure_history(f, rdb)
    end
    @testset "A history that is all warm-up, and a blank market capitalisation" begin
        # Every exposure is NaN, so no observation carries a usable asset and the whole
        # history is warm-up.
        Ms = fill(NaN, size(rd.X, 2), 2, size(rd.X, 1))
        nf = ["momentum", "industry=Energy"]
        # Issue #2135: the refusal names the factors whose exposure is finite nowhere, the
        # observed ones after the estimated ones, by name and not by column. A factor that
        # is finite somewhere is not named.
        res = @test_throws ArgumentError PO.cross_sectional_warmup(rd.X, Ms, rd.pnl.emsk,
                                                                   nf)
        @test occursin("factor(s) \"momentum\", \"industry=Energy\" have no finite",
                       res.value.msg)
        Mh = copy(Ms)
        Mh[2, 1, 3] = 0.0
        Zo = fill(NaN, size(rd.X, 2), 1, size(rd.X, 1))
        res = @test_throws ArgumentError PO.cross_sectional_warmup(rd.X, Mh, rd.pnl.emsk,
                                                                   [nf; "beta"], Zo)
        @test occursin("factor(s) \"industry=Energy\", \"beta\" have", res.value.msg)
        @test PO.cross_sectional_cold_factors(Mh[:, 1:1, :], nf[1:1], nothing) == ""
        # A name per column of the two histories, or the refusal could not name them.
        @test_throws DimensionMismatch PO.cross_sectional_warmup(rd.X, Mh, rd.pnl.emsk, nf,
                                                                 Zo)
        # The fit names the factor that the user wrote. The one-hot block before it takes
        # three columns, so its column is the fifth.
        f = ["market" => ConstantExposure(),
             "industry" => OneHotExposure(; field = "industry", family = "industry"),
             "momentum" =>
                 CompositeExposure(; descriptors = [RollingLogReturn(; window = 50)],
                                   family = "style")]
        # The window lies wholly inside the warm-up, so the prior gives the `NaN` estimate,
        # and its warning names the factor (#2602).
        pw = @test_logs((:warn, r"factor\(s\) \"momentum\" have no finite"),
                        match_mode = :any,
                        prior(CrossSectionalFactorPrior(; factors = f), rd))
        @test PO.prices_no_asset(pw) && isequal(pw.X, rd.X)
        # The first observation is warm, so the count of leading cold observations is zero.
        Ms[1, :, 1] .= 0.0
        @test iszero(PO.cross_sectional_warmup(rd.X, Ms, rd.pnl.emsk, nf))
        # A pair with no market capitalisation leaves the two weight masks.
        msk = trues(2, 2)
        PO.cross_sectional_cap_finite!(msk, [1.0 NaN; 2.0 3.0])
        @test msk == [true false; true true]
        PO.cross_sectional_cap_finite!(msk, nothing)
        @test msk == [true false; true true]
    end
    @testset "A static Asset Panel states no point-in-time universe" begin
        pnl = AssetPanel(; pf = [NumericPanelField(; name = "a", vals = [1.0, 2.0])])
        @test_throws ArgumentError PO.cross_sectional_panel_masks(pnl)
        @test PO.cross_sectional_panel_masks(rd.pnl) == (rd.pnl.amsk, rd.pnl.emsk)
    end
end

@testset "The fit, and the four identities it makes exact" begin
    PO = PortfolioOptimisers
    res = csfp_panel()
    rd = res.rd
    pr = prior(CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors()), rd)
    rr = pr.rr
    i = csfp_investable(pr)
    @testset "The result is a LowOrderPrior over the full asset universe" begin
        @test isa(pr, LowOrderPrior)
        @test length(pr.mu) == size(rd.X, 2)
        @test size(pr.sigma) == (size(rd.X, 2), size(rd.X, 2))
        @test size(pr.X) == size(pr.o_X)
        @test size(pr.X, 1) == size(rr.csr.f, 1)
        @test size(pr.chol, 2) == length(pr.mu)
        @test isa(rr, CrossSectionalFactorModel)
        @test isa(pr.f_pr, LowOrderPrior)
        #=
        `#803` made the Asset Panel the one carrier of feature data, so no prior result
        carries one. The scenario rows are the tail of the observation axis -- the window
        left after the Descriptor warm-up and the exposure lag -- so a consumer recovers the
        masks that produced them from `rd` and the row count, which is what the diagnostics
        below do.
        =#
        @test !hasproperty(pr, :pnl)
        @test size(view(rd.pnl.amsk, fit_rows(rd, pr), :)) == size(pr.X)
    end
    @testset "A non-investable asset carries NaN, and the mask is derived from it" begin
        @test length(i) < length(pr.mu)
        @test all(isfinite, view(pr.mu, i))
        @test all(isfinite, view(pr.sigma, i, i))
        j = setdiff(eachindex(pr.mu), i)
        @test all(isnan, view(pr.mu, j))
        @test all(isnan, [pr.sigma[k, k] for k in j])
        @test findall(PO.investable_mask(pr)) == i
    end
    @testset "The exposures lagged by one reproduce the returns exactly" begin
        d, n = csfp_reconciliation(pr, rd, 1)
        @test n > 10_000
        @test d < 1e-14
    end
    @testset "The covariance and its square root agree with the factor model" begin
        L = rr.M[i, :]
        S = L * pr.f_pr.sigma * transpose(L) + LinearAlgebra.diagm(rr.esigma[i])
        @test isapprox(S, pr.sigma[i, i]; atol = 1e-12)
        C = pr.chol[:, i]
        @test isapprox(transpose(C) * C, pr.sigma[i, i]; atol = 1e-12)
        @test size(pr.chol, 1) == size(rr.M, 2) + length(i)
    end
    @testset "mu is the loadings through the factor mean, plus the orthogonal part" begin
        # `rtol`, not `==`: the fit and this line both form `M * f_pr.mu`, and the reduction
        # order of that product is the BLAS thread count of the machine, so the two answers
        # differ in the last bit on a CI runner.
        @test isapprox(view(pr.mu, i), view(rr.M * pr.f_pr.mu + rr.b, i); rtol = 1e-14)
        # The Return Forecast enters `b` after this ticket, so it is zero here.
        @test iszero(rr.b)
    end
    @testset "The block carries the fourteen facts of the fit" begin
        @test size(rr.Ms) == (size(rd.X, 2), length(rr.nf), size(rr.csr.f, 1))
        # `isequal`, not `==`: an inactive asset carries a NaN Factor Exposure.
        @test isequal(rr.Ms[:, :, end], rr.M)
        @test size(rr.vs) == size(rr.rw) == size(rr.bw) == size(rr.csr.eps)
        @test rr.nf ==
              ["market", "industry=Real Estate", "industry=Software", "industry=Banks",
               "industry=Energy", "size", "value"]
        @test rr.fam ==
              ["market", "industry", "industry", "industry", "industry", "style", "style"]
        @test isone(rr.lag)
        # The prior states no Return Forecast Estimator here, so the block carries none.
        @test isnothing(rr.forecast)
        @test isnothing(getfield(rr, :L))
        @test isnothing(rr.fcb)
        @test !PO.has_family_rebasis(rr)
        @test isa(rr.esigma, AbstractVector)
        # `isequal`, not `==`: the variance resets when the active mask turns an asset off,
        # so an asset inactive at the latest observation carries a NaN variance (#1377).
        @test isequal(rr.esigma, rr.vs[end, :])
        @test all(isnan, rr.vs[end, .!rd.pnl.amsk[end, :]])
        # The pre-fit axis verb and the fitted block answer the same axis.
        ax = PO.cross_sectional_factor_axis(csfp_factors(), rd)
        @test ax.nf == rr.nf
        @test ax.fam == rr.fam
    end
    @testset "The scenarios carry the latest factor and idiosyncratic risk" begin
        amsk = view(rd.pnl.amsk, fit_rows(rd, pr), :)
        S = PO.cross_sectional_standardised_residuals(rr.csr.eps, rr.vs, amsk,
                                                      MeanResidualFill())
        @test isequal(pr.X, pr.f_pr.X * transpose(rr.M) .+ S .* transpose(sqrt.(rr.esigma)))
        # An asset that was not listed at an observation has no residual there. Its scenario
        # takes the mean standardised residual of the other assets of the observation (#3116).
        # The oracle leaves `NaN` there.
        am = view(amsk, :, i)
        @test count(!, am) > 0
        @test all(isfinite, view(pr.X, :, i))
        Z = PO.cross_sectional_standardised_residuals(rr.csr.eps, rr.vs, amsk, nothing)
        F = pr.f_pr.X * transpose(rr.M)
        @test all(CartesianIndices(am)) do k
            am[k] && return true
            t, j = k[1], i[k[2]]
            # No asset has a standardised residual while each variance is in its warm-up,
            # and the rule then gives zero.
            zf = filter(isfinite, Z[t, :])
            z = isempty(zf) ? 0.0 : mean(zf)
            return isapprox(pr.X[t, j], F[t, j] + z * sqrt(rr.esigma[j]); atol = 1e-14)
        end
        # An asset that the prior cannot price keeps its column of `NaN`.
        @test all(isnan, view(pr.X, :, setdiff(axes(pr.X, 2), i)))
    end
    @testset "The residual fill rule moves the missing cells alone" begin
        pe = CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors())
        @test pe.residual_fill === MeanResidualFill()
        p0 = prior(CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors(),
                                             residual_fill = ZeroResidualFill()), rd)
        amsk = view(rd.pnl.amsk, fit_rows(rd, pr), :)
        gap = isnan.(PO.cross_sectional_standardised_residuals(rr.csr.eps, rr.vs, amsk,
                                                               nothing))
        @test isequal(p0.X[.!gap], pr.X[.!gap])
        @test isequal(p0.mu, pr.mu) && isequal(p0.sigma, pr.sigma)
        F = pr.f_pr.X * transpose(rr.M)
        g = view(gap, :, i)
        @test count(g) > 0
        @test isapprox(p0.X[:, i][g], F[:, i][g]; rtol = 1e-14)
        @test !isapprox(p0.X[:, i][g], pr.X[:, i][g]; rtol = 1e-3)
        # The correlation of the residuals reads no fill, so a threshold above zero gives the
        # same covariance under both rules (#1384).
        ta = prior(CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors(),
                                             ce = ThresholdedCovariance(; t = 0.1)), rd)
        tb = prior(CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors(),
                                             ce = ThresholdedCovariance(; t = 0.1),
                                             residual_fill = ZeroResidualFill()), rd)
        @test !isequal(ta.sigma, pr.sigma)
        @test isequal(ta.sigma, tb.sigma) && !isequal(ta.X, tb.X)
    end
end

#=
Issue #840. A wrapping prior holds no carrier: it reaches the estimator it nests through the
returns-matrix method. The Asset Panel travels there as the third positional argument, so an
estimator that is fitted on a panel composes like any other one.

The panel of this testset is fully active. A wrapping prior processes the moments it is handed,
and the fit states `NaN` at an asset it holds no moment for, which such processing refuses.

Neither wrapper here reweights observations. The testset below covers the three that do.
=#
@testset "A wrapping prior composes the fit, because the panel travels" begin
    PO = PortfolioOptimisers
    rd = csfp_panel(; n_assets = 20, n_observations = 60, n_industries = 3, seed = 782_001,
                    late_listing_proba = 0.0, delisting_proba = 0.0, missing_ratio = 0.0).rd
    pe = CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors(), min_assets = 5)
    pr = prior(pe, rd)
    @testset "The returns-matrix method fits from the panel alone" begin
        @test all(isfinite, pr.mu)
        prm = prior(pe, rd.X, nothing, rd.pnl)
        # The implied volatilities have the axes of the returns, so they turn with them.
        iv = fill(0.2, size(rd.X))
        prt = prior(pe, permutedims(rd.X), nothing, rd.pnl; dims = 2, iv = permutedims(iv))
        @test isapprox(prt.sigma, prm.sigma; nans = true)
        @test prm.mu == pr.mu
        @test prm.sigma == pr.sigma
        @test prm.X == pr.X
        @test isa(prm.rr, CrossSectionalFactorModel)
    end
    @testset "A Black-Litterman prior replaces the moments and forwards the block" begin
        sets = UniverseSets(; dict = Dict("nx" => rd.nx))
        views = LinearConstraintEstimator(; val = "$(rd.nx[1]) == 0.002")
        bl = prior(BlackLittermanPrior(; pe = pe, sets = sets, views = views), rd)
        @test size(bl.X) == size(pr.X)
        @test all(isfinite, bl.mu)
        @test bl.mu != pr.mu
        @test isa(bl.rr, CrossSectionalFactorModel)
        @test bl.rr.M == pr.rr.M
        @test bl.f_pr.mu == pr.f_pr.mu
    end
    @testset "A high order prior wraps the same fit" begin
        ho = prior(HighOrderPriorEstimator(; pe = pe), rd)
        @test isa(ho, HighOrderPrior)
        @test ho.pr.mu == pr.mu
        @test isa(ho.pr.rr, CrossSectionalFactorModel)
    end
    @testset "The timestamps reach a wrapped forecast that cuts its folds at dates (#3013)" begin
        T = size(rd.X, 1)
        ts = collect(Date(2024, 1, 1):Day(1):(Date(2024, 1, 1) + Day(T - 1)))
        rdt, rdn = (PO.rebuild_struct(rd, (; ts = x)) for x in (ts, nothing))
        weekly = DateWalkForward(2, 1; period = Week(1))
        forecast(cv) = TargetReturnForecast(;
                                            scores = DescriptorScores(;
                                                                      descriptors = [Reversal(;
                                                                                              window = 5)]),
                                            half_life = 10.0, cv = cv)
        over(rfe; k...) = CrossSectionalFactorPrior(; lambda = 0.4, c = 0.6, min_assets = 5,
                                                    factors = csfp_factors(), rfe = rfe,
                                                    k...)
        inner = over(forecast(weekly))
        b = prior(inner, rdt)
        @test isfinite(b.rr.forecast.calib)
        sets = UniverseSets(; dict = Dict("nx" => rd.nx))
        views = LinearConstraintEstimator(; val = "$(rd.nx[1]) == 0.002")
        bl(p) = BlackLittermanPrior(; pe = p, sets = sets, views = views)
        ep(p) = EntropyPoolingPrior(; pe = p, sets = sets, mu_views = views)
        pool(p) = OpinionPoolingPrior(; data_pe = p,
                                      pes = [EntropyPoolingPrior(; sets = sets,
                                                                 mu_views = views)])
        @test prior(bl(inner), rdt).rr.forecast.calib == b.rr.forecast.calib
        @test prior(HighOrderPriorEstimator(; pe = inner), rdt).pr.rr.forecast.calib ==
              b.rr.forecast.calib
        @test prior(HoldingPrior(inner), rdt).mu == b.mu
        # The holder does not opt in to the neutralisation of its scores, so neither side has it.
        whole = (; ofit = UnadjustedForecast())
        @test prior(over(HoldingForecast(forecast(weekly)); whole...), rdt).mu ≈
              prior(over(forecast(weekly); whole...), rdt).mu rtol = 1e-12
        for wrap in (bl, ep, pool, HoldingPrior)
            @test PO.reads_timestamps(wrap(inner))
            @test all(isfinite, prior(wrap(inner), rdt).mu)
            @test_throws PO.IsNothingError prior(wrap(inner), rdn)
            # A forecast that cuts no fold at a date gets no timestamp and needs none.
            counted = wrap(over(forecast(IndexWalkForward(200, 20))))
            @test !PO.reads_timestamps(counted)
            @test all(isfinite, prior(counted, rdn).mu)
        end
        # An expected returns estimator that holds the prior gets the timestamps too.
        moment(p) = PriorExpectedReturns(; pe = p)
        late = (T - 49):T
        windowed(p) = WindowedExpectedReturns(; me = moment(p), window = 50)
        for (me, r) in ((moment, rdt), (windowed, PO.port_opt_view(rdt, late, :)))
            pw = prior(EmpiricalPrior(; me = me(inner)), rdt)
            @test pw.mu ≈ prior(inner, r).mu rtol = 1e-10
            @test PO.reads_timestamps(EmpiricalPrior(; me = me(inner)))
            @test PO.reads_timestamps(HighOrderPriorEstimator(;
                                                              pe = EmpiricalPrior(;
                                                                                  me = me(inner))))
            @test_throws PO.IsNothingError prior(EmpiricalPrior(; me = me(inner)), rdn)
            @test all(isfinite, prior(EmpiricalPrior(; me = me(pe)), rdn).mu)
            # The refit arm of an online selection rule reads the rows as the batch prior does.
            x = rdt.X[end, :]
            @test PO.refit_rows((m, X, pnl, kw) -> vec(mean(m, X, pnl; kw...)), me(inner),
                                rdt, x, nothing) ≈ pw.mu rtol = 1e-10
            @test !haskey(PO.refit_rows((m, X, pnl, kw) -> kw, me(pe), rdt, x, nothing),
                          :ts)
        end
        @test PO.reads_timestamps(ShrunkExpectedReturns(; me = moment(inner)))
        @test !@inferred(PO.reads_timestamps(EmpiricalPrior()))
        @test @inferred(PO.ts_kwargs(EmpiricalPrior(), rdt)) === (;)
        # A prior that reads no timestamp gets no keyword, so it can refuse one.
        @test !PO.reads_timestamps(StatedKeywordPrior())
        @test prior(StatedKeywordPrior(), rdt).mu == vec(mean(rd.X; dims = 1))
        # The online step of a Black-Litterman prior folds the prior that it holds.
        @test prior(partial_fit!(bl(inner), rdt)).mu ≈ prior(bl(inner), rdt).mu rtol = 1e-8
        # A refit records the timestamps (#3063).
        @test PO.reads_timestamps(Online(inner))
        o = prior(partial_fit!(PO.update_online_estimator(Online(inner)), rdt))
        @test o.mu ≈ b.mu rtol = 1e-10
        @test o.rr.forecast.calib ≈ b.rr.forecast.calib rtol = 1e-10
    end
end

#=
Issue #849, and ADR 0116. A prior that reweights observations works on the observation axis its
nested prior ANSWERED. This fit drops the observations the Descriptors warm up over and the
observations the exposure lag consumes, so it answers on fewer rows than it is given. The three
reweighting priors fit the nested prior first and read their prior probabilities on its rows, so
all three compose this estimator.

The mean view is enforced on the matrix the constraint was built against, which is the first,
unweighted fit. The moments of the result come from the refit, so `pr.mu` is not the reweighted
scenario mean.
=#
@testset "A prior that reweights observations composes the fit" begin
    rd = csfp_panel(; n_assets = 20, n_observations = 60, n_industries = 3, seed = 782_001,
                    late_listing_proba = 0.0, delisting_proba = 0.0, missing_ratio = 0.0).rd
    pe = CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors(), min_assets = 5)
    pr = prior(pe, rd)
    sets = UniverseSets(; dict = Dict("nx" => rd.nx))
    views = LinearConstraintEstimator(; val = "$(rd.nx[1]) == 0.002")
    T = size(pr.X, 1)
    @test T < size(rd.X, 1)
    @testset "Both entropy pooling priors answer on the rows the fit kept" begin
        for wr in (EntropyPoolingPrior(; pe = pe, sets = sets, mu_views = views),
                   MeucciEntropyPoolingPrior(; pe = pe, sets = sets, mu_views = views))
            pw = prior(wr, rd)
            @test size(pw.X) == size(pr.X)
            @test length(pw.w) == T
            @test isapprox(sum(pw.w), 1; rtol = 1e-6)
            @test isapprox(LinearAlgebra.dot(pw.w, pr.X[:, 1]), 0.002; rtol = 1e-5)
            @test isa(pw.rr, CrossSectionalFactorModel)
            @test all(isfinite, pw.mu)
        end
    end
    @testset "An opinion pool makes the scenarios in data_pe and pools over them" begin
        op = OpinionPoolingPrior(; data_pe = pe,
                                 pes = [EntropyPoolingPrior(; sets = sets,
                                                            mu_views = views)])
        pw = prior(op, rd)
        @test size(pw.X) == size(pr.X)
        @test length(pw.w) == T
        @test isapprox(pw.mu[1], 0.002; rtol = 1e-5)
    end
    @testset "An opinion that answers on a shorter axis is refused by name" begin
        op = OpinionPoolingPrior(;
                                 pes = [EntropyPoolingPrior(; pe = pe, sets = sets,
                                                            mu_views = views)])
        @test_throws DimensionMismatch prior(op, rd)
    end
    @testset "A caller's prior probabilities are stated on the axis the fit answered" begin
        w = StatsBase.pweights(fill(inv(T), T))
        @test length(prior(EntropyPoolingPrior(; pe = pe, sets = sets, mu_views = views,
                                               w = w), rd).w) == T
        Ti = size(rd.X, 1)
        wbad = StatsBase.pweights(fill(inv(Ti), Ti))
        @test_throws DimensionMismatch prior(EntropyPoolingPrior(; pe = pe, sets = sets,
                                                                 mu_views = views,
                                                                 w = wbad), rd)
    end
    @testset "The count of the scenarios runs the exposure stage, not the fit" begin
        PO = PortfolioOptimisers
        sc(p) = PO.scenario_count(p, rd.X, nothing, rd.pnl)
        # The data decides the rows of the warm-up, so the configuration counts nothing.
        @test isnothing(PO.kept_scenarios(pe, size(rd.X, 1)))
        @test sc(pe) == T
        @test sc(HighOrderPriorEstimator(; pe = pe)) == T
        pc = CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors(),
                                       min_assets = 5,
                                       pe = EmpiricalPrior(; max_scenarios = 20))
        @test sc(pc) == size(prior(pc, rd).X, 1) == 20
        pl = CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors(),
                                       min_assets = 5, lag = 3)
        @test sc(pl) == size(prior(pl, rd).X, 1) == T - 2
        # A window too short for the lag gives the `NaN` estimate over every row of the
        # window, so the count reads the same check and counts every row (#2601).
        pb = CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors(),
                                       min_assets = 5, lag = T)
        prb = @test_logs((:warn, r"so a fit needs"), match_mode = :any, prior(pb, rd))
        @test PO.prices_no_asset(prb)
        @test sc(pb) == size(prb.X, 1) == size(rd.X, 1)
    end
    @testset "strict reaches the factor prior the estimator nests" begin
        # The `pe` slot admits a view-taking prior, whose views name factors on an axis the
        # caller declared. A name the axis lacks is a warning by default and a refusal under
        # `strict`, and the flag must cross the estimator to get there, as it does in
        # `FactorPrior`.
        nf = PortfolioOptimisers.cross_sectional_factor_axis(csfp_factors(), rd).nf
        fsets = UniverseSets(; dict = Dict("nx" => nf))
        bad = LinearConstraintEstimator(; val = "zzz == 0.001")
        pe_ep = CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors(),
                                          min_assets = 5,
                                          pe = EntropyPoolingPrior(; sets = fsets,
                                                                   mu_views = bad))
        logs, pw = Test.collect_test_logs(; min_level = Logging.Warn) do
            prior(pe_ep, rd)
        end
        @test length(logs) == 1
        # A view the prior drops leaves the moments of its own nested prior, a plain
        # `EmpiricalPrior`, and not those of the default factor prior, which decays.
        pr0 = prior(CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors(),
                                              min_assets = 5, pe = EmpiricalPrior()), rd)
        @test isapprox(pw.f_pr.mu, pr0.f_pr.mu; atol = 1e-12)
        @test_throws ArgumentError prior(pe_ep, rd; strict = true)
        @test_throws ArgumentError prior(pe_ep, rd.X, nothing, rd.pnl; strict = true)
        # A view the axis carries is enforced on the factor prior under either setting.
        good = LinearConstraintEstimator(; val = "$(nf[1]) == 0.001")
        pe_ok = CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors(),
                                          min_assets = 5,
                                          pe = EntropyPoolingPrior(; sets = fsets,
                                                                   mu_views = good))
        for s in (false, true)
            ps = prior(pe_ok, rd; strict = s)
            @test isapprox(ps.f_pr.mu[1], 0.001; rtol = 1e-5)
        end
    end
    @testset "The refit under the posterior holds the model and reweights the factor prior" begin
        # A Scenario Cap in the factor prior keeps the last 30 of the factor returns as
        # scenarios, and the regression reads every fitted observation. The refit gave the 30
        # posterior weights to every field and failed with a bare `DimensionMismatch`
        # (#1685). It now holds the regression and the residual block, as the refit of a
        # `FactorPrior` does (ADR 0205), and gives the weights to the factor prior alone,
        # with a zero weight on each factor return that the cap removed (ADR 0209).
        pec = CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors(),
                                        min_assets = 5,
                                        pe = EmpiricalPrior(; max_scenarios = 30))
        prc = prior(pec, rd)
        @test size(prc.X, 1) == 30
        wu = StatsBase.pweights(fill(inv(30), 30))
        for wr in (EntropyPoolingPrior(; pe = pec, sets = sets, mu_views = views),
                   EntropyPoolingPrior(; pe = pec, sets = sets, mu_views = views,
                                       stages = H0_EntropyPooling()),
                   EntropyPoolingPrior(; pe = pec, sets = sets, mu_views = views, w = wu),
                   MeucciEntropyPoolingPrior(; pe = pec, sets = sets, mu_views = views))
            pw = prior(wr, rd)
            @test length(pw.w) == 30
            @test pw.X == prc.X
            @test isapprox(LinearAlgebra.dot(pw.w, pw.X[:, 1]), 0.002; rtol = 1e-5)
            @test pw.rr.csr.f == prc.rr.csr.f
            @test pw.rr.esigma == prc.rr.esigma
            # The factor mean of the posterior is the mean of the factor scenarios under the
            # posterior weights.
            @test isapprox(pw.f_pr.mu, transpose(prc.f_pr.X) * pw.w; atol = 1e-15)
        end
        pw = prior(EntropyPoolingPrior(; pe = pe, sets = sets, mu_views = views), rd)
        @test pw.X == pr.X
        @test pw.rr.csr.f == pr.rr.csr.f
        # A pool on the factors refits on the factor returns that the prior gives it. A pool
        # with `data_pe` reads other rows, so the entropy pooling prior refuses it when it is
        # built.
        nf = PortfolioOptimisers.cross_sectional_factor_axis(csfp_factors(), rd).nf
        fsets = UniverseSets(; dict = Dict("nx" => nf))
        fview = LinearConstraintEstimator(; val = "$(nf[1]) == 0.001")
        ops = [EntropyPoolingPrior(; sets = fsets, mu_views = fview)]
        pop = CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors(),
                                        min_assets = 5,
                                        pe = OpinionPoolingPrior(; pes = ops))
        pp = prior(pop, rd)
        pw = prior(EntropyPoolingPrior(; pe = pop, sets = sets, mu_views = views), rd)
        @test pw.X == pp.X
        @test isapprox(LinearAlgebra.dot(pw.w, pw.X[:, 1]), 0.002; rtol = 1e-5)
        pop1 = CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors(),
                                         min_assets = 5,
                                         pe = OpinionPoolingPrior(;
                                                                  data_pe = EmpiricalPrior(),
                                                                  pes = ops))
        @test_throws ArgumentError EntropyPoolingPrior(; pe = pop1, sets = sets,
                                                       mu_views = views)
    end
    @testset "A caller's w on a nested prior reaches the residual correlation of the refit (#1927)" begin
        # The `ce` of the prior reads the standardised idiosyncratic returns, and a
        # `Covariance` reads observation weights. A nested entropy pooling prior fits the
        # cross-sectional prior under its own `w`, so the `ce` of the fit that the views read
        # carries `w`. An augmented Black-Litterman prior hands its asset prior to
        # `scenario_factory`, whose refit holds `ce`, so the refit must carry `w` too. The
        # refit without it reads a residual correlation that no view read, and moves `sigma`
        # by 2.1e-5 against a largest entry of 6.7e-4.
        PO = PortfolioOptimisers
        F = randn(StableRNG(1927), size(rd.X, 1), 2) ./ 100
        asets = UniverseSets(; xkey = "nx",
                             dict = Dict("nx" => rd.nx, "nf" => ["F1", "F2"]))
        v = collect(range(1, 3; length = T))
        wn = StatsBase.aweights(v ./ sum(v))
        csc(pe0, ce) = CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors(),
                                                 min_assets = 5, pe = pe0,
                                                 ce = ThresholdedCovariance(; ce = ce,
                                                                            t = 0.1))
        abl(a, f) = AugmentedBlackLittermanPrior(; a_pe = a, f_pe = f, sets = asets,
                                                 re = DimensionReductionRegression(),
                                                 a_views = LinearConstraintEstimator(;
                                                                                     val = "$(rd.nx[2]) == 0.001"),
                                                 f_views = LinearConstraintEstimator(;
                                                                                     val = "F1 == 0.001"))
        nested = EntropyPoolingPrior(; pe = csc(EmpiricalPrior(), Covariance()), w = wn)
        av = LinearConstraintEstimator(; val = "$(rd.nx[1]) == 0.003")
        for mk in (EntropyPoolingPrior, MeucciEntropyPoolingPrior)
            pw = prior(mk(; pe = abl(nested, EmpiricalPrior()), sets = asets,
                          mu_views = av), rd.X, F, rd.pnl)
            w = pw.w
            @test length(w) == T
            # The reference states every weight of the refit. The factor prior of the asset
            # prior reads the posterior `w`, and `ce` reads `wn`. The factor prior of the
            # augmented prior reads every row of `F`, and the first row, which no scenario
            # covers, takes a zero weight.
            ref(ce) = prior(abl(csc(PO.factory(EmpiricalPrior(), w), ce),
                                PO.factory(EmpiricalPrior(),
                                           StatsBase.aweights(vcat(0.0, w)))), rd.X, F,
                            rd.pnl)
            pr1 = ref(PO.factory(Covariance(), wn))
            @test isapprox(pw.mu, pr1.mu; rtol = 1e-12)
            @test isapprox(pw.sigma, pr1.sigma; rtol = 1e-12)
            pr0 = ref(Covariance())
            @test !isapprox(pw.sigma, pr0.sigma; rtol = 1e-6)
        end
    end
    @testset "A plain variance estimator reads the masks and the weights of its rows (#1928)" begin
        # The fit hands `ve` both universe masks, one row for each row of the residuals, and a
        # caller's `w` on a nested entropy pooling prior reaches `ve` too. The expanding series
        # cuts all three to the rows of each fit, so row t is the variance of the residuals of
        # the first t rows, under the weights those rows carry.
        PO = PortfolioOptimisers
        csv(ve) = CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors(),
                                            min_assets = 5, ve = ve)
        function vs_reference(ve, eps, w)
            return permutedims(reduce(hcat,
                                      [vec(var(if isnothing(w)
                                                   ve
                                               else
                                                   PO.factory(ve,
                                                              StatsBase.aweights(w[1:t]))
                                               end, eps[1:t, :])) for t in axes(eps, 1)]))
        end
        for ve in (SimpleVariance(), Covariance())
            p1 = csv(ve)
            pv = prior(p1, rd)
            # Row 1 is a fit on one residual, so it is NaN in both.
            @test isapprox(pv.rr.vs, vs_reference(ve, pv.rr.csr.eps, nothing); rtol = 1e-12,
                           nans = true)
            v = collect(range(1, 3; length = size(pv.rr.csr.eps, 1)))
            wn = StatsBase.aweights(v ./ sum(v))
            for mk in (EntropyPoolingPrior, MeucciEntropyPoolingPrior)
                pw = prior(mk(; pe = p1, sets = sets, mu_views = views, w = wn), rd)
                @test isapprox(pw.rr.vs, vs_reference(ve, pw.rr.csr.eps, wn); rtol = 1e-12,
                               nans = true)
                @test !isapprox(pw.rr.vs[2:end, :], pv.rr.vs[2:end, :]; rtol = 1e-6)
            end
        end
    end
    @testset "A composite as ve fits as its inner estimator, with or without a step in mp" begin
        # The note of `PortfolioOptimisersCovariance`: the fit of row 1 of the variance series
        # has no finite diagonal entry, and the composite returns it as it is, without `mp`
        # (#2551), so the series has `NaN` in row 1, as the series of the inner estimator has.
        # Before #2551 a step in `mp` raised there.
        csv(ve) = CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors(),
                                            min_assets = 5, ve = ve)
        pw = prior(csv(WindowedCovariance()), rd)
        @test all(isnan, pw.rr.vs[1, :])
        @test all(isfinite, pw.rr.vs[2:end, :])
        dw = descriptor(ExpWeightedVolatility(; ce = WindowedCovariance()), rd)
        @test any(isfinite, dw)
        for inner in (Covariance(), ExpWeightedCovariance())
            pn = prior(csv(inner), rd)
            dn = descriptor(ExpWeightedVolatility(; ce = inner), rd)
            for mp in (MatrixProcessing(), MatrixProcessing(; pdm = nothing))
                ce = PortfolioOptimisersCovariance(; ce = inner, mp = mp)
                pc = prior(csv(ce), rd)
                @test all(isnan, pc.rr.vs[1, :])
                @test isapprox(pc.rr.vs, pn.rr.vs; rtol = 1e-14, nans = true)
                @test isapprox(pc.sigma, pn.sigma; rtol = 1e-14)
                @test isapprox(pc.mu, pn.mu; rtol = 1e-14)
                @test isapprox(descriptor(ExpWeightedVolatility(; ce = ce), rd), dn;
                               rtol = 1e-14, nans = true)
            end
        end
    end
    @testset "A covariance estimator of another package as ve (#2282)" begin
        PO = PortfolioOptimisers
        sc = StatsBase.SimpleCovariance(; corrected = true)
        csv(ve; kw...) = CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors(),
                                                   min_assets = 5, ve = ve, kw...)
        # The second pass reads the variance series of the first pass too.
        for kw in ((;), (; wa = BlendedInverseVarianceWeights(; lambda = 0.5)))
            pf = prior(csv(sc; kw...), rd)
            ps = prior(csv(SimpleVariance(); kw...), rd)
            @test isapprox(pf.rr.vs, ps.rr.vs; rtol = 1e-10, nans = true)
            @test isapprox(pf.sigma, ps.sigma; rtol = 1e-10)
            @test isapprox(pf.mu, ps.mu; rtol = 1e-10)
            @test pf.rr.ediv == ps.rr.ediv
        end
        @test isapprox(descriptor(ExpWeightedVolatility(; ce = sc), rd),
                       descriptor(ExpWeightedVolatility(; ce = SimpleVariance()), rd);
                       rtol = 1e-10, nans = true)
        # `sc` has no fold, so the online step fits every idiosyncratic return again.
        for wa in (MarketCapWeights(), BlendedInverseVarianceWeights(; lambda = 0.5))
            pe = csv(sc; wa = wa)
            pb = prior(pe, rd)
            for i in (1:40, 41:50, 51:60)
                pe = partial_fit!(pe, PO.port_opt_view(rd, i, :))
            end
            po = prior(pe)
            @test isapprox(po.rr.vs, pb.rr.vs; rtol = 1e-9, nans = true)
            @test isapprox(po.sigma, pb.sigma; rtol = 1e-9)
            @test isapprox(po.mu, pb.mu; rtol = 1e-9)
        end
    end
    @testset "The carry fold takes every ve that folds, and refuses a gap of a plain one (#2285)" begin
        # The fold gave both masks to each `ve` and read `var(ve)` with no data, and each
        # raised a `MethodError` outside the variance estimators of the exponential family.
        PO = PortfolioOptimisers
        csv(ve; kw...) = CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors(),
                                                   min_assets = 5, ve = ve, kw...)
        function stream(pe, r)
            for i in (1:40, 41:50, 51:60)
                pe = partial_fit!(pe, PO.port_opt_view(r, i, :))
            end
            return pe
        end
        function same(pe, r)
            po = prior(stream(pe, r))
            pb = prior(pe, r)
            return isapprox(po.rr.vs, pb.rr.vs; rtol = 1e-10, nans = true) &&
                   isapprox(po.sigma, pb.sigma; rtol = 1e-10, nans = true) &&
                   isapprox(po.mu, pb.mu; rtol = 1e-10, nans = true)
        end
        two = BlendedInverseVarianceWeights(; lambda = 0.5)
        cvg = CoveragePolicy()
        for ve in
            (SimpleVariance(), Covariance(), GeneralCovariance(), ExpWeightedCovariance(),
             SimpleVariance(; cvg = cvg), Covariance(; cvg = cvg)),
            wa in (MarketCapWeights(), two)

            @test same(csv(ve; wa = wa), rd)
        end
        # A wrapper gives the masks to the fold of its inner estimator.
        rc = RegimeAdjustedExpWeightedCovariance(; min_obs = 5)
        nopd = PortfolioOptimisersCovariance(; ce = rc,
                                             mp = MatrixProcessing(; pdm = nothing))
        wc = WindowedCovariance(; ce = rc, rule = SeedWindow())
        wv = WindowedVariance(; ve = SimpleVariance(), rule = SeedWindow())
        for ve in (wv, GeodesicShrinkageCovariance(), ThresholdedCovariance(),
                   GraphicalLassoCovariance())
            @test same(csv(ve; wa = two), rd)
        end
        # A mask-aware `ve` reads the gaps of a panel, in the step as in the batch fit.
        rg = csfp_panel(; n_assets = 20, n_observations = 60, n_industries = 3,
                        seed = 782_001, late_listing_proba = 0.3, delisting_proba = 0.2).rd
        ge = GeodesicShrinkageCovariance(; ce = ExpWeightedCovariance(; min_obs = 5))
        gl = GraphicalLassoCovariance(; ce = ExpWeightedCovariance(; min_obs = 5))
        tc = ThresholdedCovariance(; ce = ExpWeightedCovariance(; min_obs = 5))
        for ve in (rc, nopd, wc, ge, gl, tc, SimpleVariance(; cvg = cvg))
            @test same(csv(ve), rg)
        end
        # A plain `ve` refuses a gap that arrives at a step, as its batch fit refuses it.
        X = copy(rd.X)
        X[45, 3] = NaN
        rn = ReturnsResult(; nx = rd.nx, X = X, pnl = rd.pnl)
        for ve in (SimpleVariance(), GeneralCovariance(), GeodesicShrinkageCovariance())
            pe = csv(ve)
            @test_throws IsNonFiniteError prior(pe, rn)
            p1 = partial_fit!(pe, PO.port_opt_view(rn, 1:40, :))
            @test_throws IsNonFiniteError partial_fit!(p1, PO.port_opt_view(rn, 41:60, :))
        end
    end
end

@testset "A constrained Factor Family re-bases the fit" begin
    PO = PortfolioOptimisers
    rd = csfp_panel().rd
    pe = CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors(),
                                   families = ["industry" => nothing])
    pr = prior(pe, rd)
    rr = pr.rr
    i = csfp_investable(pr)
    ind = findall(isequal("industry"), rr.fam)
    @testset "The block states the re-basis, and L sits beside the basis" begin
        @test !isnothing(getfield(rr, :L))
        @test !isnothing(rr.fcb)
        @test PO.has_family_rebasis(rr)
        @test isa(rr.fcb, FactorFamilyBasis)
        @test rr.fcb.fnm == ["industry"]
        @test size(getfield(rr, :L), 2) == PO.reduced_factor_count(rr.fcb)
        @test size(rr.M, 2) == rr.fcb.K
    end
    @testset "The benchmark-weighted family return is zero at every observation" begin
        @test length(ind) == 4
        @test csfp_zero_sum(rr, pr.f_pr.X, ind, 1) < 1e-12
    end
    @testset "The re-basis leaves the return reconciliation exact" begin
        d, n = csfp_reconciliation(pr, rd, 1)
        @test n > 10_000
        @test d < 1e-14
    end
    @testset "The moments are built through the reduced basis, never the expanded one" begin
        L = getfield(rr, :L)[i, :]
        F = PO.reduce_factor_covariance(rr.fcb, pr.f_pr.sigma)
        S = L * F * transpose(L) + LinearAlgebra.diagm(rr.esigma[i])
        @test isapprox(S, pr.sigma[i, i]; atol = 1e-12)
        # The expanded factor covariance is singular by construction, so it cannot be the
        # one the square root came from.
        @test LinearAlgebra.rank(pr.f_pr.sigma) == PO.reduced_factor_count(rr.fcb)
        # The two sides take different routes through the re-basis, so they agree to
        # floating point rather than bit for bit as they do on the raw axis.
        @test isapprox(view(pr.mu, i), view(rr.M * pr.f_pr.mu + rr.b, i); rtol = 1e-12)
    end
end

@testset "Neutralisation removes the benchmark-weighted overlap" begin
    PO = PortfolioOptimisers
    rd = csfp_panel().rd
    ctl = prior(CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors()), rd)
    pr = prior(CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors(),
                                         neutralise = ["style" => "industry"]), rd)
    sty = findall(isequal("style"), pr.rr.fam)
    ind = findall(isequal("industry"), pr.rr.fam)
    @test length(sty) == 2
    @test csfp_orthogonality(ctl.rr, sty, ind) > 1e3
    @test csfp_orthogonality(pr.rr, sty, ind) < 1e-8
    # The market and the industry blocks are untouched: only the key's columns are rewritten.
    @test isequal(pr.rr.Ms[:, ind, :], ctl.rr.Ms[:, ind, :])
    @test isequal(pr.rr.Ms[:, 1, :], ctl.rr.Ms[:, 1, :])
end

@testset "The weight policy, the overlay and the lag" begin
    PO = PortfolioOptimisers
    rd = csfp_panel().rd
    @testset "The blended policy takes a second pass, and its weights sum to one" begin
        pr = prior(CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors(),
                                             wa = BlendedInverseVarianceWeights(;
                                                                                lambda = 0.5)),
                   rd)
        @test PO.needs_second_pass(BlendedInverseVarianceWeights(; lambda = 0.5))
        @test all(x -> isapprox(x, 1.0), sum(pr.rr.rw; dims = 2))
        @test all(x -> x >= 0, pr.rr.rw)
        d, n = csfp_reconciliation(pr, rd, 1)
        @test d < 1e-14
    end
    @testset "A covariance estimator in the slot turns esigma from a vector into a matrix" begin
        pr = prior(CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors(),
                                             ce = ThresholdedCovariance(; t = 0.2)), rd)
        es = pr.rr.esigma
        i = csfp_investable(pr)
        @test isa(es, AbstractMatrix)
        @test size(es) == (length(pr.mu), length(pr.mu))
        @test isapprox(es[i, i], transpose(es[i, i]))
        @test isapprox([es[k, k] for k in i], pr.rr.vs[end, i])
        @test LinearAlgebra.isposdef(es[i, i])
        L = pr.rr.M[i, :]
        S = L * pr.f_pr.sigma * transpose(L) + es[i, i]
        @test isapprox(S, pr.sigma[i, i]; atol = 1e-12)
        C = pr.chol[:, i]
        @test isapprox(transpose(C) * C, pr.sigma[i, i]; atol = 1e-12)
    end
    @testset "The overlay asks the estimator what a gapped cell is worth" begin
        # Issue #925. The overlay used to fill before it estimated, so no estimator in the slot
        # ever saw the gap. It now asks. The two answers are the two routes, and this testset
        # pins each against the estimator call it is supposed to make: nothing downstream of
        # that call differs between them.
        T, N, t = 80, 4, 0.2
        rng = StableRNG(925_001)
        g = randn(rng, T)
        # A shared driver, so the pairwise correlations clear the threshold and the testset is
        # not measuring a block of structural zeroes.
        S = 0.7 .* g .+ 0.7 .* randn(rng, T, N)
        amsk = trues(T, N)
        amsk[51:T, 4] .= false                    # asset 4 delists
        amsk[1:20, 3] .= false                    # asset 3 lists late
        S[51:T, 4] .= NaN
        S[1:20, 3] .= NaN
        ev = fill(0.04, N)
        se = sqrt.(ev)
        Z = map(x -> isfinite(x) ? x : 0.0, S)
        # The tail of the overlay, which is the same on both routes. `pdm` is `nothing` below,
        # so the identity is exact rather than up to a positive definite repair.
        function overlay_tail(C)
            R = StatsBase.cov2cor(Matrix(C), sqrt.(LinearAlgebra.diag(C)))
            for k in CartesianIndices(R)
                if k[1] != k[2] && !(abs(R[k]) > t)
                    R[k] = zero(eltype(R))
                end
            end
            for i in axes(R, 1)
                R[i, i] = one(eltype(R))
            end
            return R .* se .* transpose(se)
        end

        # The slot of a prior with this `ce`, a threshold and no repair.
        function idio(ce)
            return PO.cross_sectional_idiosyncratic_covariance(ThresholdedCovariance(;
                                                                                     ce = ce,
                                                                                     t = t,
                                                                                     pdm = nothing),
                                                               DiagonalCompletion(),
                                                               FractionOf(0.5), S, ev, amsk)
        end

        # An empty slot answers the variances, and reads no residual.
        @test PO.cross_sectional_idiosyncratic_covariance(nothing, DiagonalCompletion(),
                                                          FractionOf(0.5), S, ev, amsk) ===
              ev

        # A plain moment estimator refuses a gapped sample, so the overlay fills for it, and
        # the fill is the fallback zero and nothing else.
        plain = PortfolioOptimisersCovariance()
        @test iszero(PO.gap_fill_value(plain))
        @test_throws PO.IsNonFiniteError Statistics.cov(plain, S; dims = 1)
        Dp = idio(plain)
        @test isapprox(Dp, overlay_tail(Statistics.cov(plain, Z; dims = 1)))
        @test all(isfinite, Dp)

        # The gap-aware default is handed the gap and the mask instead, so its answer is the
        # masked estimator's own.
        ce = ExpWeightedCovariance(; centring = PreCentred())
        @test isnan(PO.gap_fill_value(ce))
        Dg = idio(ce)
        @test isapprox(Dg, overlay_tail(Statistics.cov(ce, S; dims = 1, amsk = amsk)))
        # The fill would have moved it: the mask freezes a delisted asset's block, and the
        # fill keeps decaying it, so the two routes part on the pairs the gap touches.
        Df = overlay_tail(Statistics.cov(ce, Z; dims = 1))
        @test !isapprox(Dg, Df)
        @test iszero(Dg[1, 4]) && !iszero(Df[1, 4])
        # Nothing non-finite survives the tail, which is what lets the warm-up `NaN` through.
        @test all(isfinite, Dg)

        # A composite that forwards the sample untouched keeps the gap, so the overlay takes
        # the same route through it as it takes through the estimator it wraps.
        for w in (PortfolioOptimisersCovariance(; ce = ce), ProcessedCovariance(; ce = ce),
                  CorrelationCovariance(; ce = ce))
            @test isnan(PO.gap_fill_value(w))
        end
        @test isapprox(idio(PortfolioOptimisersCovariance(; ce = ce,
                                                          mp = MatrixProcessing(;
                                                                                pdm = nothing))),
                       Dg)
        # A window over the gap-aware estimator keeps the gap too, and it cuts the mask.
        for window in (T, 40)
            r = (T - window + 1):T
            @test isapprox(idio(WindowedCovariance(; ce = ce, window = window)),
                           overlay_tail(Statistics.cov(ce, S[r, :]; dims = 1,
                                                       amsk = amsk[r, :])))
        end
    end
    @testset "The overlay block is exactly symmetric, so the clip keeps a square root (#1604)" begin
        # `R .* se .* se'` multiplies the two triangles in a different order. On this block the
        # product is positive definite and asymmetric at round-off, and the clip reads the lower
        # triangle alone, so it accepted the block unchanged. The square root then threw
        # `PosDefException(-1)`, "matrix is not Hermitian". The overlay now copies the lower
        # triangle into the upper one, so every repair reads the input it read before.
        T, N, t = 80, 6, 0.2
        rng = StableRNG(1604)
        g = randn(rng, T)
        S = 0.7 .* g .+ 0.7 .* randn(rng, T, N)
        amsk = trues(T, N)
        ev = 0.01 .+ 0.05 .* rand(rng, N)
        ce = PortfolioOptimisersCovariance()
        C = Statistics.cov(ce, S; dims = 1)
        R = StatsBase.cov2cor(Matrix(C), sqrt.(LinearAlgebra.diag(C)))
        R[(abs.(R) .<= t) .& .!LinearAlgebra.I(N)] .= 0
        Dp = R .* sqrt.(ev) .* transpose(sqrt.(ev))
        clip = PositiveDefinite(; alg = ClippedNearestCorrelation())
        @test !LinearAlgebra.issymmetric(Dp)
        @test PO.posdef_accepts(clip.alg, Dp)
        function idio(pdm)
            return PO.cross_sectional_idiosyncratic_covariance(ThresholdedCovariance(;
                                                                                     ce = ce,
                                                                                     t = t,
                                                                                     pdm = pdm),
                                                               DiagonalCompletion(),
                                                               FractionOf(0.5), S, ev, amsk)
        end
        D0 = idio(nothing)
        # The diagonal is the variances that the prior publishes, to the last bit.
        @test LinearAlgebra.diag(D0) == ev
        @test isapprox(D0, LinearAlgebra.Symmetric(Dp, :L); rtol = 1e-14)
        D = idio(clip)
        @test LinearAlgebra.issymmetric(D)
        @test D == D0
        Q = PO.matrix_square_root(EigenFallbackSquareRoot(), D)
        @test isapprox(Q * transpose(Q), D)
    end
    @testset "The idiosyncratic block takes the repair of its estimator, the clip by default (#1604)" begin
        fac = csfp_factors()
        clip = PositiveDefinite(; alg = ClippedNearestCorrelation())
        @test isnothing(CrossSectionalFactorPrior(; factors = fac).ce)
        @test ThresholdedCovariance(; t = 0.2).pdm == clip
        # At `t = 0.2` the thresholded block is indefinite, so each repair binds.
        function est(; mp = MatrixProcessing(), kw...)
            return CrossSectionalFactorPrior(; lambda = 1, factors = fac, mp = mp,
                                             ce = ThresholdedCovariance(; t = 0.2, kw...))
        end
        pc = prior(est(), rd)
        pn = prior(est(; pdm = PositiveDefinite()), rd)
        i = csfp_investable(pc)
        @test i == csfp_investable(pn)
        @test pc.rr.esigma[i, i] != pn.rr.esigma[i, i]
        @test LinearAlgebra.isposdef(pc.rr.esigma[i, i])
        # `mp.pdm` repairs the sum alone, so it leaves the block where `pdm` put it.
        pm = prior(est(; mp = MatrixProcessing(; pdm = clip)), rd)
        @test isequal(pm.rr.esigma, pc.rr.esigma)
        # With no repair the indefinite block has no square root, so the prior prices no asset.
        pz = @test_logs((:warn, r"has no square root"), match_mode = :any,
                        prior(est(; pdm = nothing), rd))
        @test PO.prices_no_asset(pz)
    end
    @testset "A block rule of `ce` reads the standardised idiosyncratic returns (#3036, #3065)" begin
        # A driver outside the factors joins three assets. The first and the third have a return
        # at alternate observations, so they share four of them. Each shares many with the
        # second, and single linkage joins the three. The driver is small, because the factor
        # returns carry a part of it to the peers of the three. The adaptive cutoff refuses the
        # link of a pair with few shared observations, whose correlation is noise.
        i = findall(all, eachcol(rd.pnl.amsk))[1:3]
        Xb = copy(rd.X)
        Tb = size(Xb, 1)
        Xb[:, i] .+= 0.03 .* randn(StableRNG(3036), Tb)
        Xb[1:2:(Tb - 4), i[1]] .= NaN
        Xb[2:2:(Tb - 4), i[3]] .= NaN
        rdb = PO.rebuild_struct(rd, (; X = Xb))
        fit(bcor) = CrossSectionalFactorPrior(; factors = csfp_factors(),
                                              ce = BlockDiagonalCovariance(;
                                                                           ce = Covariance(;
                                                                                           cvg = CoveragePolicy()),
                                                                           links = CorrelationLinks(;
                                                                                                    linkage = SingleLinkage(),
                                                                                                    t = AdaptiveLinkThreshold(;
                                                                                                                              t = 0.7)),
                                                                           bcor = bcor,
                                                                           pdm = nothing,
                                                                           min_group_cor = nothing))
        # The first and the third share too few observations for a correlation of their own. The
        # block with a zero there has no square root, and `pdm = nothing` does not repair it.
        # The mean of the block does, and no rule of the pairs changes the returns or the blocks.
        raw = @test_logs((:warn, r"has no square root"), match_mode = :any,
                         prior(fit(PairwiseRows(; min_obs = 20)), rdb))
        @test PO.prices_no_asset(raw)
        late = PairwiseRows(; min_obs = 20, unfitted = BlockAverageCorrelation())
        pe = fit(late)
        pr = prior(pe, rdb)
        S, amr = csfp_scatter_input(pe, pr, rdb)
        blocks = covariance_blocks(pe.ce, S; amsk = amr)
        @test findall(==(blocks[i[1]]), blocks) == i
        # The reference is the correlation of each pair over the rows that it shares.
        shared(p, q) = findall(isfinite.(S[:, i[p]]) .& isfinite.(S[:, i[q]]))
        r(p, q) = Statistics.cor(S[shared(p, q), i[p]], S[shared(p, q), i[q]])
        @test length(shared(1, 3)) == 4 && min(r(1, 2), r(2, 3)) > 0.7
        a = (r(1, 2) + r(2, 3)) / 2
        common = CommonCorrelation(; bcor = PairwiseRows(; min_obs = 20))
        stated = CommonCorrelation(; measure = 0.9, bcor = PairwiseRows(; min_obs = 20))
        for (bcor, want) in
            ((late, [r(1, 2), a, r(2, 3)]), (common, fill(a, 3)), (stated, fill(0.9, 3)))
            prb = prior(fit(bcor), rdb)
            D = prb.rr.esigma[i, i]
            @test LinearAlgebra.diag(D) ≈ prb.rr.vs[end, i]
            R = StatsBase.cov2cor(D)
            @test [R[1, 2], R[1, 3], R[2, 3]] ≈ want
        end
    end
    @testset "A power of zero reads no market capitalisation" begin
        @test !PO.cross_sectional_needs_market_cap(0.0, MarketCapWeights(; p = 0.0))
        @test PO.cross_sectional_needs_market_cap(1.0, MarketCapWeights(; p = 0.0))
        @test PO.cross_sectional_needs_market_cap(0.0, MarketCapWeights(; p = 0.5))
        pr = prior(CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors(),
                                             bp = 0.0, wa = MarketCapWeights(; p = 0.0)),
                   rd)
        @test all(x -> x >= 0, pr.rr.bw)
        d, n = csfp_reconciliation(pr, rd, 1)
        @test d < 1e-14
    end
    @testset "A longer lag shortens the fit and stays exact" begin
        pr = prior(CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors(),
                                             lag = 5), rd)
        @test pr.rr.lag == 5
        @test size(pr.X, 1) ==
              size(prior(CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors()),
                         rd).X, 1) - 4
        d, n = csfp_reconciliation(pr, rd, 5)
        @test d < 1e-14
    end
    @testset "Too short a history gives the `NaN` estimate, and too thin a cross-section is refused" begin
        short = csfp_panel(; n_assets = 40, n_observations = 8, n_industries = 2).rd
        # A window shorter than the lag prices no asset, so the prior gives the `NaN`
        # estimate (#2601).
        pr = @test_logs((:warn, r"the exposures lag the returns by lag = 20"),
                        match_mode = :any,
                        prior(CrossSectionalFactorPrior(; lambda = 1,
                                                        factors = csfp_factors(), lag = 20),
                              short))
        @test PortfolioOptimisers.prices_no_asset(pr)
        @test_throws ArgumentError prior(CrossSectionalFactorPrior(; lambda = 1,
                                                                   factors = csfp_factors(),
                                                                   min_assets = 10_000), rd)
    end
end

# The panel every stored case is driven on, and the four factors of that fit. A fully active
# panel with no blank cell: every departure the two libraries have over an inactive or an
# unobserved cell is then out of the picture, and the stored cases measure the fit alone.
#
# The two style fields are standardised here rather than by a Descriptor, so a passthrough
# exposure is bit-identical on both sides and the diff isolates the fit. `signal` is a field no
# Factor Exposure reads, so a Return Forecast built on it carries a part the factors do not
# span, and the stored `mu` measures the split rather than a projection onto the design.
function csfp_oracle_case()
    PO = PortfolioOptimisers
    rd0 = csfp_panel(; n_assets = 40, n_observations = 120, n_industries = 3,
                     seed = 725_900, late_listing_proba = 0.0, delisting_proba = 0.0,
                     missing_ratio = 0.0).rd
    function csfp_zscore(A)
        B = similar(A)
        for t in axes(A, 1)
            r = view(A, t, :)
            B[t, :] = (r .- Statistics.mean(r)) ./ Statistics.std(r; corrected = false)
        end
        return B
    end
    mcap = PO.panel_field_values(rd0, "market_cap")
    pf = Any[f for f in rd0.pnl.pf]
    push!(pf, NumericPanelField(; name = "style1", vals = csfp_zscore(log.(mcap))))
    push!(pf,
          NumericPanelField(; name = "style2",
                            vals = csfp_zscore(PO.panel_field_values(rd0, "book_equity") ./
                                               mcap)))
    push!(pf,
          NumericPanelField(; name = "signal",
                            vals = csfp_zscore(randn(StableRNG(739_100), size(rd0.X)...))))
    rd = ReturnsResult(; nx = rd0.nx, X = rd0.X, ts = rd0.ts,
                       pnl = AssetPanel(; pf = identity.(pf), amsk = rd0.pnl.amsk,
                                        emsk = rd0.pnl.emsk))
    csfp_pass(field) = CompositeExposure(; descriptors = [Passthrough(; field = field)],
                                         outlier = nothing, scoring = nothing,
                                         family = "style")
    factors = ["market" => ConstantExposure(),
               "industry" => OneHotExposure(; field = "industry", family = "industry"),
               "style1" => csfp_pass("style1"), "style2" => csfp_pass("style2")]
    return rd, factors
end

@testset "The fit matches the oracle's own output" begin
    rd, factors = csfp_oracle_case()
    @test all(rd.pnl.amsk)
    for (nm, fams) in (("", nothing), ("Family", ["industry" => nothing]))
        pr = prior(CrossSectionalFactorPrior(; lambda = 1, factors = factors,
                                             families = fams), rd)
        E = Matrix(CSV.read(testdata("CrossSectionalFactorPrior$(nm)FactorReturns.csv.gz"),
                            DataFrame))
        @test size(pr.f_pr.X) == size(E)
        @test all(isfinite, E)
        # The two libraries solve the same weighted least squares by different routes: this
        # one factorises the weighted design, and the oracle solves the
        # normal equations. The absolute agreement is therefore machine precision, and a
        # near-zero factor return makes the relative figure larger than that. Measured maxabs
        # 1.2e-16 against a largest entry of 0.029.
        @test maximum(abs, pr.f_pr.X - E) < 1e-14
        # The stored factor returns pin the residuals too, because the reconciliation is
        # exact: `Ms[t - 1] f_t + eps_t == X_t`.
        d, n = csfp_reconciliation(pr, rd, 1)
        @test n > 4000
        @test d < 1e-14
    end
end

@testset "The Return Forecast splits into a spanned part and an orthogonal part" begin
    PO = PortfolioOptimisers
    rd = csfp_panel().rd
    # The market factor and the one-hot industry block sum to the same column, so the split's
    # coefficients are not unique under the four factors the other testsets fit. These three
    # are independent, so `g` is the vector the forecast was built from.
    factors = ["market" => ConstantExposure(),
               "size" =>
                   CompositeExposure(; descriptors = [LogMarketCap()], family = "style"),
               "value" =>
                   CompositeExposure(; descriptors = [BookToPrice()], family = "style")]
    pr0 = prior(CrossSectionalFactorPrior(; lambda = 1, factors = factors), rd)
    M = pr0.rr.M
    i = csfp_investable(pr0)
    N = length(pr0.mu)
    @testset "A spanned forecast is the factor mean itself at lambda = 0" begin
        g0 = [0.001, 0.002, -0.003]
        for c in (0.0, 0.5, 1.0)
            pr = prior(CrossSectionalFactorPrior(; factors = factors, lambda = 0.0, c = c,
                                                 rfe = CustomValueReturnForecast(;
                                                                                 mu = M *
                                                                                      g0)),
                       rd)
            @test isapprox(pr.f_pr.mu, g0; atol = 1e-15)
            @test maximum(abs, view(pr.rr.b, i)) < 1e-15
            @test isapprox(view(pr.mu, i), view(M * g0, i); atol = 1e-15)
            @test isa(pr.rr.forecast, CustomValueReturnForecastResult)
        end
    end
    @testset "An orthogonal forecast leaves the factor mean alone and scales into b" begin
        # A forecast the latest exposures do not span, built by projecting a ramp out of the
        # column space of `M` under the latest regression weights.
        w = pr0.rr.rw[end, :]
        fin = findall(k -> w[k] > zero(eltype(w)) && all(isfinite, view(M, k, :)), 1:N)
        y = zeros(N)
        y[fin] = collect(range(-0.01, 0.01; length = length(fin)))
        A = M[fin, :]
        W = LinearAlgebra.Diagonal(w[fin])
        ap = copy(y)
        ap[fin] = view(y, fin) -
                  A * ((transpose(A) * W * A) \ (transpose(A) * W * view(y, fin)))
        pr = prior(CrossSectionalFactorPrior(; factors = factors, lambda = 1.0, c = 0.5,
                                             rfe = CustomValueReturnForecast(; mu = ap)),
                   rd)
        @test isapprox(pr.f_pr.mu, pr0.f_pr.mu; atol = 1e-15)
        @test isapprox(view(pr.rr.b, i), 0.5 * view(ap, i); atol = 1e-15)
    end
    @testset "A forecast of zeros, of NaNs, and no estimator at all" begin
        # Each of the three states the same thing: nothing to span and nothing to add.
        for mu in (zeros(N), fill(NaN, N))
            pr = prior(CrossSectionalFactorPrior(; factors = factors, lambda = 0.0, c = 1.0,
                                                 rfe = CustomValueReturnForecast(; mu = mu)),
                       rd)
            @test iszero(pr.f_pr.mu)
            @test iszero(pr.rr.b)
            @test iszero(view(pr.mu, i))
        end
        # A forecast that is not finite at one asset alone is a split, and that asset's
        # orthogonal part is `NaN` whatever `c` is, because `0 * NaN` is `NaN`: the prior
        # states no expected return for it, and it leaves the Investable Mask while its
        # variance stays finite. The oracle answers the same.
        mu1 = zeros(N)
        mu1[i[1]] = NaN
        mu1[i[2]] = 0.01
        for c in (0.0, 1.0)
            pr = prior(CrossSectionalFactorPrior(; factors = factors, lambda = 1.0, c = c,
                                                 rfe = CustomValueReturnForecast(;
                                                                                 mu = mu1)),
                       rd)
            @test isnan(pr.rr.b[i[1]])
            @test isnan(pr.mu[i[1]])
            @test isfinite(pr.sigma[i[1], i[1]])
            @test length(csfp_investable(pr)) == length(i) - 1
        end
        # With no estimator the spanned part is zero, so `lambda` shrinks the factor mean.
        for lambda in (0.0, 0.25, 1.0)
            pr = prior(CrossSectionalFactorPrior(; factors = factors, lambda = lambda), rd)
            @test isapprox(pr.f_pr.mu, lambda * pr0.f_pr.mu; atol = 1e-18)
            @test iszero(pr.rr.b)
            @test isnothing(pr.rr.forecast)
        end
    end
end

@testset "The Return Forecast split matches the oracle's own output" begin
    rd, factors = csfp_oracle_case()
    # One passthrough Descriptor over `signal`, scored by neither transform, so the forecast
    # is bit-identical on both sides and the two stored cases measure the split alone.
    rfe = FixedWeightedReturnForecast(;
                                      scores = DescriptorScores(;
                                                                descriptors = [Passthrough(;
                                                                                           field = "signal")],
                                                                outlier = nothing,
                                                                scoring = nothing),
                                      scale = 0.02)
    for (nm, fams) in (("", nothing), ("Family", ["industry" => nothing]))
        # The stored cases were fitted with a sample factor prior, so the factor mean is the
        # sample mean of the factor returns.
        fpe = EmpiricalPrior()
        pr = oracle_moments(fpe,
                            prior(CrossSectionalFactorPrior(; factors = factors,
                                                            families = fams, pe = fpe,
                                                            rfe = rfe, lambda = 1.0,
                                                            c = 1.0), rd))
        E = vec(Matrix(CSV.read(testdata("CrossSectionalFactorPrior$(nm)ForecastMu.csv.gz"),
                                DataFrame)))
        @test length(E) == length(pr.mu)
        @test all(isfinite, E)
        # The oracle's own expected returns, over the same universe. The
        # split is the last step of the fit, so the stored vector pins the whole chain.
        # Measured maxabs 2.1e-17 against a largest entry of 0.048. A cell near zero carries
        # the round-off of the split, so the bound is absolute.
        @test maximum(abs, pr.mu - E) < 1e-14
        # The forecast the split consumed travels on the block, and its `mu` is the last
        # observation of its own history.
        @test pr.rr.forecast.mu == pr.rr.forecast.hist[end, :]
        @test !iszero(pr.rr.b)
        # `mu` is the loadings through the factor mean plus the orthogonal part, as it is
        # without a forecast.
        @test isapprox(pr.mu, pr.rr.M * pr.f_pr.mu + pr.rr.b; atol = 1e-15)
    end
end

# Test-local rules of the two families of `lambda` and `c` (issue #1481). No rule of either family
# ships yet, so the tests state their own. Each returns a stated number and records what the
# prior handed it, so a test reads back the key, the factor moments and the context.
struct CsfpProbeShrinkage <:
       PortfolioOptimisers.AbstractSpannedShrinkageCalibrationAlgorithm
    v::Float64
    seen::Vector{Any}
end
CsfpProbeShrinkage(v) = CsfpProbeShrinkage(v, Any[])
function (r::CsfpProbeShrinkage)(key, pr, w, slv, ctx)
    push!(r.seen, (; key = key, pr = pr, w = w, slv = slv, ctx = ctx))
    return r.v
end
struct CsfpProbeScale <:
       PortfolioOptimisers.AbstractOrthogonalForecastScaleCalibrationAlgorithm
    v::Float64
    seen::Vector{Any}
end
CsfpProbeScale(v) = CsfpProbeScale(v, Any[])
function (r::CsfpProbeScale)(key, pr, w, slv, ctx)
    push!(r.seen, (; key = key, pr = pr, w = w, slv = slv, ctx = ctx))
    return r.v
end
# A rule that reads the Return Forecast history declares it through the trait.
struct CsfpProbeHistoryScale <:
       PortfolioOptimisers.AbstractOrthogonalForecastScaleCalibrationAlgorithm
    seen::Vector{Any}
end
CsfpProbeHistoryScale() = CsfpProbeHistoryScale(Any[])
PortfolioOptimisers.reads_forecast_history(::CsfpProbeHistoryScale) = true
function (r::CsfpProbeHistoryScale)(key, pr, w, slv, ctx)
    push!(r.seen, ctx.cs.hist)
    return 1.0
end

@testset "lambda and c are Calibration Slots" begin
    PO = PortfolioOptimisers
    rd, factors = csfp_oracle_case()
    rfe = FixedWeightedReturnForecast(;
                                      scores = DescriptorScores(;
                                                                descriptors = [Passthrough(;
                                                                                           field = "signal")],
                                                                outlier = nothing,
                                                                scoring = nothing),
                                      scale = 0.02)
    csfp(; kwargs...) = CrossSectionalFactorPrior(; lambda = 1, factors = factors,
                                                  pe = EmpiricalPrior(), rfe = rfe,
                                                  kwargs...)
    @testset "A stated number passes through, and the block records it" begin
        # `csfp` states `lambda = 1`, the number the parity cases pin; the default is a rule.
        pe = csfp()
        @test pe.lambda == 1.0
        @test pe.c == 1.0
        @test PO.calibration_slots(pe) == (; lambda = 1.0, c = 1.0)
        pr = prior(pe, rd)
        @test pr.rr.lambda == 1.0
        @test pr.rr.c == 1.0
        # A prior with no Return Forecast records the two numbers too.
        pr0 = prior(CrossSectionalFactorPrior(; factors = factors, lambda = 0.25), rd)
        @test pr0.rr.lambda == 0.25
        @test pr0.rr.c == 1.0
    end
    @testset "A rule of each family and a plain function reach mu and the block" begin
        ref = prior(csfp(; lambda = 0.3, c = 1.5), rd)
        rl = CsfpProbeShrinkage(0.3)
        rc = CsfpProbeScale(1.5)
        pr = prior(csfp(; lambda = rl, c = rc), rd)
        # The rule returns the stated number, so the fit is the fit of that number, bit for
        # bit, and the block records the number the mean used.
        @test isequal(pr.mu, ref.mu)
        @test isequal(pr.rr.b, ref.rr.b)
        @test pr.rr.lambda == 0.3
        @test pr.rr.c == 1.5
        @test length(rl.seen) == 1
        @test length(rc.seen) == 1
        sl = only(rl.seen)
        sc = only(rc.seen)
        @test sl.key === :lambda
        @test sc.key === :c
        # The rule reads the factor moments of the nested factor prior, on the reduced factor
        # axis, its observation weights, no solver, and the fit of the prior in `ctx.cs`.
        @test isa(sl.pr, LowOrderPrior)
        # `f_pr.mu` is the factor mean after the blend, so the factor mean the rule reads is the
        # one a fit at `lambda = 1` states. No family is constrained, so the two axes agree.
        @test sl.pr.mu == prior(csfp(; lambda = 1.0, c = 1.5), rd).f_pr.mu
        @test sl.w === sl.pr.w
        @test isnothing(sl.slv)
        @test sl.ctx.cs.g == sc.ctx.cs.g
        @test length(sl.ctx.cs.g) == size(pr.rr.csr.f, 2)
        # The orthogonal part reaches the rule unscaled, and the block holds it scaled.
        @test isequal(1.5 * sc.ctx.cs.ap, pr.rr.b)
        @test isa(sc.ctx.cs.csfm, CrossSectionalFactorModel)
        @test iszero(sc.ctx.cs.csfm.b)
        # The variance history holds `NaN` in its warm-up rows.
        @test isequal(sc.ctx.cs.csfm.vs, pr.rr.vs)
        @test isequal(sc.ctx.cs.csfm.rw, pr.rr.rw)
        @test isnothing(sc.ctx.cs.hist)
        # A plain function of the same five arguments is a rule as well.
        prf = prior(csfp(; lambda = (k, p, w, s, x) -> 0.3, c = (k, p, w, s, x) -> 1.5), rd)
        @test isequal(prf.mu, ref.mu)
        @test prf.rr.lambda == 0.3
        @test prf.rr.c == 1.5
    end
    @testset "A rule of the other family, or of another quantity, is refused by the bound" begin
        @test_throws TypeError csfp(; lambda = CsfpProbeScale(0.5))
        @test_throws TypeError csfp(; c = CsfpProbeShrinkage(0.5))
        @test_throws TypeError csfp(; lambda = RateSignificance())
        @test_throws TypeError csfp(; c = RateSignificance())
    end
    @testset "c is a scale in [0, Inf), and lambda stays in [0, 1]" begin
        @test csfp(; c = 1.5).c == 1.5
        @test_throws DomainError csfp(; c = -0.1)
        @test_throws DomainError csfp(; c = Inf)
        @test_throws DomainError csfp(; c = NaN)
        @test_throws DomainError csfp(; lambda = 1.5)
        @test_throws DomainError csfp(; lambda = -0.1)
        # A rule is checked once it is resolved, so a number out of range is refused at the
        # fit, by the same check a stated number meets.
        @test_throws DomainError prior(csfp(; c = CsfpProbeScale(-0.2)), rd)
        @test_throws DomainError prior(csfp(; c = (k, p, w, s, x) -> Inf), rd)
        @test_throws DomainError prior(csfp(; lambda = CsfpProbeShrinkage(1.2)), rd)
        # A rule must resolve to a number.
        @test_throws TypeError prior(csfp(; lambda = (k, p, w, s, x) -> nothing), rd)
        # A scale above one scales the orthogonal part up.
        pr1 = prior(csfp(; c = 1.0), rd)
        pr2 = prior(csfp(; c = 2.0), rd)
        @test isapprox(pr2.rr.b, 2 * pr1.rr.b; rtol = 1e-15)
    end
    @testset "A rule that reads the Return Forecast history" begin
        @test !PO.reads_forecast_history(0.5)
        @test !PO.reads_forecast_history((k, p, w, s, x) -> 0.5)
        @test !PO.reads_forecast_history(CsfpProbeScale(0.5))
        @test PO.reads_forecast_history(CsfpProbeHistoryScale())
        # No Return Forecast, or a stated one, has no history, so the rule is refused where
        # the caller wrote it.
        @test_throws ArgumentError CrossSectionalFactorPrior(; lambda = 1,
                                                             factors = factors,
                                                             c = CsfpProbeHistoryScale())
        @test_throws ArgumentError CrossSectionalFactorPrior(; lambda = 1,
                                                             factors = factors,
                                                             rfe = CustomValueReturnForecast(;
                                                                                             mu = zeros(3)),
                                                             c = CsfpProbeHistoryScale())
        # A fitted forecast has one, and the rule gets it in the context. A member that
        # carries its own history answers with it.
        rh = CsfpProbeHistoryScale()
        pr = prior(csfp(; c = rh), rd)
        @test length(rh.seen) == 1
        @test only(rh.seen) == pr.rr.forecast.hist
        # A slot that reads the history hands it to the other slot as well, because the prior
        # makes it once.
        rl = CsfpProbeShrinkage(1.0)
        prior(csfp(; lambda = rl, c = CsfpProbeHistoryScale()), rd)
        @test only(rl.seen).ctx.cs.hist == pr.rr.forecast.hist
    end
end

@testset "The fit recovers the model the synthetic panel was drawn from" begin
    PO = PortfolioOptimisers
    res = csfp_panel(; n_assets = 150, n_observations = 500, seed = 725_002)
    rd, truth = res.rd, res.truth
    st(d) = CompositeExposure(; descriptors = [d], family = "style")
    factors = ["market" => CompositeExposure(; descriptors = [ExpWeightedMarketBeta()],
                                             outlier = nothing, scoring = nothing,
                                             family = "market"),
               "industry" => OneHotExposure(; field = "industry", family = "industry"),
               "size" => st(LogMarketCap()), "value" => st(BookToPrice()),
               "earnings_yield" => st(EarningsToPrice()),
               "profitability" => st(GrossProfitability()),
               "growth" => st(SalesGrowthRate(; lag = 60)),
               "investment" =>
                   st(PanelFieldRatio(; num = "capex_ttm", den = "total_assets")),
               "leverage" => st(MarketLeverage()),
               "dividend_yield" => st(DividendToPrice()),
               "liquidity" => st(ExpWeightedShareTurnover()),
               "volatility" => st(ExpWeightedVolatility())]
    # The industry block sums to one for every asset, so it is near-collinear with a market
    # factor whose exposure is a beta close to one. The zero-sum constraint is what
    # identifies the members of such a family, so the recovery is measured under it.
    pr = prior(CrossSectionalFactorPrior(; lambda = 1, factors = factors,
                                         families = ["industry" => nothing]), rd)
    rr = pr.rr
    @test rr.nf == truth.nf
    @test rr.fam == truth.fgrp
    act = findall(view(rd.pnl.amsk, size(rd.pnl.amsk, 1), :))
    @testset "The industry loadings are recovered exactly" begin
        ind = findall(isequal("industry"), rr.fam)
        @test rr.M[act, ind] == truth.B[act, ind]
    end
    @testset "Every other loading tracks the trait it was drawn from" begin
        for k in eachindex(rr.nf)
            a = view(rr.M, act, k)
            b = view(truth.B, act, k)
            ok = findall(isfinite, a)
            @test Statistics.cor(a[ok], b[ok]) > 0.6
        end
    end
    @testset "The systematic return of every pair is recovered" begin
        # The basis-invariant statement. A factor return alone is identified only up to the
        # basis the family constraint chose, but `Ms[t - lag] f_t` is the quantity the model
        # asserts about the asset, and it is comparable with the generator's own.
        T = size(rr.csr.eps, 1)
        tf = view(truth.f, (size(truth.f, 1) - T + 1):size(truth.f, 1), :)
        a = Float64[]
        b = Float64[]
        for t in 2:T, i in axes(rr.csr.eps, 2)
            u = LinearAlgebra.dot(view(rr.Ms, i, :, t - 1), view(pr.f_pr.X, t, :))
            v = LinearAlgebra.dot(view(truth.B, i, :), view(tf, t, :))
            if isfinite(u) && isfinite(v)
                push!(a, u)
                push!(b, v)
            end
        end
        @test length(a) > 40_000
        @test Statistics.cor(a, b) > 0.9
    end
    @testset "Every factor return tracks the series that generated it" begin
        T = size(rr.csr.f, 1)
        tf = view(truth.f, (size(truth.f, 1) - T + 1):size(truth.f, 1), :)
        c = [Statistics.cor(view(pr.f_pr.X, :, k), view(tf, :, k))
             for k in eachindex(rr.nf)]
        # A constrained member's realised return is a contrast against its own family, so it
        # cannot equal the generator's independent series even in the noiseless case.
        @test all(x -> x > 0.2, c)
        @test Statistics.median(c) > 0.55
        @test c[1] > 0.7
        @test c[findfirst(isequal("size"), rr.nf)] > 0.7
    end
    @testset "The idiosyncratic variances recover their level, not only their order" begin
        ev = rr.esigma
        ok = findall(isfinite, ev)
        @test length(ok) > 100
        @test Statistics.cor(ev[ok], truth.ivar[ok]) > 0.85
        @test Statistics.cor(log.(ev[ok]), log.(truth.ivar[ok])) > 0.8
        @test 0.8 < Statistics.median(ev[ok] ./ truth.ivar[ok]) < 1.5
    end
end

@testset "A window too short for the warm-ups it must cover gives the `NaN` estimate, and a warning names it (#956, #2601)" begin
    PO = PortfolioOptimisers
    # A Descriptor's warm-up and the factor prior's own warm-up are cumulative, and a
    # cross-validation fold hands the estimator its own rows alone, so a rolling train
    # window never grows to absorb either. Every band of a window too short for the sum
    # gives the `NaN` estimate, and a warning names the band (#2587, #2601).
    factors = csfp_factors()
    @testset "A covariance of one observation is not a number" begin
        # These Factor Exposures read levels, so they warm up over nothing and the whole
        # window reaches the regression. `lag` takes one observation, and what is left is
        # the factor-return history the factor prior reads.
        rd = csfp_panel(; n_observations = 3).rd
        pe = CrossSectionalFactorPrior(; lambda = 1, factors = factors, lag = 1)
        # One observation left. The window covers every asset, and the prior prices none of
        # them, so it gives the `NaN` estimate over the rows of the window, and a warning
        # names the factor prior's covariance (#2601). The previous release raised an
        # `ArgumentError` from the prior, so a solve and a `Pipeline` over the window raised,
        # and no fallback ran.
        rd2 = PO.port_opt_view(rd, [1, 2], :)
        pr2 = @test_logs((:warn, r"covariance of one observation is not a number"),
                         match_mode = :any, prior(pe, rd2))
        @test PO.prices_no_asset(pr2)
        @test isequal(pr2.X, rd2.X)
        # The early return comes after the check of the time stamps, so a short window still
        # refuses a `ts` of the wrong length.
        @test_throws DimensionMismatch prior(pe, rd2.X, nothing, rd2.pnl;
                                             ts = [Date(2020, 1, 1)])
        @test isnothing(pr2.rr) && isnothing(pr2.f_pr) && isnothing(pr2.w)
        # A direct call of the kernel keeps its named error.
        st2 = PO.cross_sectional_exposure_stage(pe, rd2.X, nothing, rd2.pnl)
        e = try
            PO.assert_cross_sectional_rows(st2, pe.lag)
        catch err
            err
        end
        @test isa(e, ArgumentError)
        @test e.msg == PO.cross_sectional_rows_message(st2, pe.lag)
        @test occursin("covariance of one observation is not a number",
                       PO.cross_sectional_lag_rows_message(2, 1))
        @test isnothing(PO.cross_sectional_lag_rows_message(3, 1))
        # So does the regression stage that the entropy pooling prior reads.
        @test_throws ArgumentError PO.cross_sectional_regression_stage(pe, rd2.X, nothing,
                                                                       rd2.pnl)
        @test_throws PO.IsNothingError PO.cross_sectional_regression_stage(pe, rd2.X,
                                                                           nothing, nothing)
        # The solve fails, and its fallback answers, in batch, in a `Pipeline` and online.
        slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                     check_sol = (; allow_local = true, allow_almost = true),
                     settings = Dict("verbose" => false))
        mrf = MeanRisk(; opt = JuMPOptimiser(; pe = pe, slv = slv), fb = EqualWeighted())
        res = with_logger(NullLogger()) do
            return optimise(mrf, rd2)
        end
        # The fallback weighs equally the assets that the window covers.
        @test sum(res.w) ≈ 1 && all(w -> iszero(w) || w ≈ maximum(res.w), res.w)
        @test isa(res.fb[1][2].retcode, OptimisationFailure)
        pl = Pipeline(;
                      steps = (pe,
                               MeanRisk(; opt = JuMPOptimiser(; slv = slv),
                                        fb = EqualWeighted())))
        resp = with_logger(NullLogger()) do
            return fit(pl, rd2)
        end
        @test resp.w ≈ res.w
        # The carry fold holds two rows after the warm-up and no fit, so its call with no
        # data gives the batch estimate.
        pef = CrossSectionalFactorPrior(; lambda = 1, factors = factors, lag = 1,
                                        carry = FoldOnly())
        pro = @test_logs((:warn, r"covariance of one observation is not a number"),
                         match_mode = :any, prior(partial_fit!(pef, rd2)))
        @test isequal(pro.mu, pr2.mu) && isequal(pro.sigma, pr2.sigma)
        reso = with_logger(NullLogger()) do
            return optimise(PO.partial_fit!(PO.update_online_estimator(MeanRisk(;
                                                                                opt = JuMPOptimiser(;
                                                                                                    pe = pef,
                                                                                                    slv = slv),
                                                                                fb = EqualWeighted())),
                                            rd2))
        end
        @test reso.w ≈ res.w
        # An entropy pooling prior over it counts every row of the window as a scenario, so
        # the prior probabilities of a caller fall on them.
        pre = with_logger(NullLogger()) do
            return prior(EntropyPoolingPrior(; pe = pe, w = pweights([0.25, 0.75])), rd2)
        end
        @test PO.prices_no_asset(pre)
        @test pre.w == [0.25, 0.75]
        # A lag longer than the window gives the estimate too, with the cause of the lag.
        pr3 = @test_logs((:warn, r"so a fit needs more than 2 observations"),
                         match_mode = :any,
                         prior(CrossSectionalFactorPrior(; lambda = 1, factors = factors,
                                                         lag = 2), rd2))
        @test PO.prices_no_asset(pr3)
        # The floor is exactly two, and no wider: at three observations the fit clears it
        # and stops at the NEXT warm-up in the chain. The default factor prior decays, so its
        # own warm-up is next, and it determines no asset, so the prior prices none (#2587). A
        # factor prior with no warm-up passes, and the idiosyncratic variance estimator's
        # warm-up then leaves no asset investable at the latest observation (#2582). Each
        # band gives the `NaN` estimate, and a warning names it.
        pr = @test_logs((:warn, r"so the moments of no asset are determined"),
                        match_mode = :any, prior(pe, rd))
        @test PO.prices_no_asset(pr)
        pr = @test_logs((:warn, r"no asset is investable at the latest observation"),
                        match_mode = :any,
                        prior(CrossSectionalFactorPrior(; lambda = 1, factors = factors,
                                                        lag = 1, pe = EmpiricalPrior()),
                              rd))
        @test PO.prices_no_asset(pr)
    end
    @testset "A factor prior that warms up over the factor returns" begin
        # A factor prior whose covariance estimator carries a warm-up longer than the
        # factor-return history left to it. A bare estimator answers `NaN` rather than
        # raising, so only a check on its answer catches it. The check gates each asset: an
        # asset whose loadings read only factors with a finite mean and variance keeps its
        # moments, and the fit refuses only when no asset is determined. Here every factor is
        # `NaN` and every asset loads on the market, so no asset is determined. The oracle
        # refuses the whole fit as soon as one factor moment is not finite.
        # These Factor Exposures warm up over nothing, so the whole window reaches the
        # factor prior and the `NaN` estimate below is its warm-up alone, not the
        # Descriptors'.
        rd = csfp_panel(; n_observations = 300).rd
        pe = CrossSectionalFactorPrior(; lambda = 1, factors = factors, lag = 1,
                                       pe = EmpiricalPrior(;
                                                           ce = ExpWeightedCovariance(;
                                                                                      min_obs = 500)))
        pr = @test_logs((:warn, r"so the moments of no asset are determined"),
                        match_mode = :any, prior(pe, rd))
        @test PO.prices_no_asset(pr)
        # The `NaN` estimate keeps the scenarios and the scenario weights, and holds no
        # factor block, as the `NaN` estimate of a time-series factor prior holds none.
        @test size(pr.X, 2) == size(rd.X, 2)
        @test isnothing(pr.rr)
        @test isnothing(pr.f_pr)
        # The same fit stands once the factor prior's warm-up fits inside the history, so
        # the refusal reads the warm-up and not merely the estimator.
        pe2 = CrossSectionalFactorPrior(; lambda = 1, factors = factors, lag = 1,
                                        pe = EmpiricalPrior(;
                                                            ce = ExpWeightedCovariance(;
                                                                                       min_obs = 40)))
        @test isa(prior(pe2, rd), LowOrderPrior)
    end
    @testset "The refusal reads the moments it was handed" begin
        # The verbs themselves, over bare arrays. A factor is ready when its mean and its
        # variance are finite, and an asset is determined when its loadings read only ready
        # factors. A gap in the mean or in the covariance takes its factor out.
        mu = [1.0, NaN, 3.0]
        sigma = [1.0 NaN 0.1; NaN NaN NaN; 0.1 NaN 2.0]
        rdy = PO.ready_factor_mask(mu, sigma)
        @test rdy == [true, false, true]
        @test PO.ready_factor_mask([1.0, 2.0, 3.0], sigma) == rdy
        @test PO.ready_factor_mask([1.0, NaN], [1.0 0.0; 0.0 1.0]) == [true, false]
        # Two ready factors with a covariance that is not finite state no covariance
        # matrix, so the block is refused by name.
        @test_throws PO.IsNonFiniteError PO.ready_factor_mask([1.0, 2.0], [1.0 NaN;
                                                                           NaN 1.0])
        @test_throws DimensionMismatch PO.ready_factor_mask([1.0], sigma)
        # Asset 2 has a zero loading on the factor that is not ready, so `0 * NaN` must not
        # reach it. Asset 3 loads on it, and asset 4 has a loading that is not finite.
        L = [1.0 0.5 0.2; 1.0 0.0 -0.3; 1.0 1e-12 0.0; NaN 0.0 1.0]
        @test PO.determined_asset_mask(L, rdy) == [false, true, false, false]
        @test_throws DimensionMismatch PO.determined_asset_mask(L, rdy[1:2])
    end
    @testset "A fold's own train window takes the same `NaN` estimate" begin
        # The scenario the issue names: the fold, not a hand-cut slice. The scheme's own
        # split supplies the train rows, and the prior refuses on them by name.
        rd = csfp_panel(; n_observations = 40).rd
        pe = CrossSectionalFactorPrior(; lambda = 1, factors = factors, lag = 1)
        cv = IndexWalkForward(2, 5)
        (; train_idx) = PO.split(cv, rd)
        @test length(first(train_idx)) == 2
        pr = with_logger(NullLogger()) do
            return prior(pe, PO.port_opt_view(rd, first(train_idx), :))
        end
        @test PO.prices_no_asset(pr)
    end
end

@testset "A solve whose prior prices no asset at the latest observation fails, and its fallback runs (#2582)" begin
    PO = PortfolioOptimisers
    # Every asset holds a finite return and an active listing at every row, so the window
    # covers every asset. Three observations leave the idiosyncratic variance in its warm-up,
    # so no asset is investable at the latest observation, and the prior prices no asset.
    # Before #2582 the prior raised an IsEmptyError, which the solve rethrew, so no fallback
    # ran.
    rd = csfp_panel(; n_observations = 3, late_listing_proba = 0, delisting_proba = 0,
                    missing_ratio = 0).rd
    pe = CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors(), lag = 1,
                                   pe = EmpiricalPrior())
    slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                 check_sol = (; allow_local = true, allow_almost = true),
                 settings = Dict("verbose" => false))
    opt = JuMPOptimiser(; pe = pe, slv = slv)
    N = size(rd.X, 2)
    @test all(PO.optimiser_coverage_flags(rd, MeanRisk(; opt = opt)))
    # The prior gives the `NaN` estimate, and a warning names the cause (#2587).
    pr = @test_logs((:warn, r"no asset is investable at the latest observation"),
                    match_mode = :any, prior(pe, rd))
    @test PO.prices_no_asset(pr)
    @test all(isnan, pr.mu) && all(isnan, pr.sigma) && length(pr.mu) == N
    res = with_logger(NullLogger()) do
        optimise(MeanRisk(; opt = opt), rd)
    end
    @test isa(res.retcode, OptimisationFailure)
    @test occursin("no asset of the prior result is investable", res.retcode.res)
    @test all(isnan, res.w)
    @test length(res.w) == N
    # The fallback answers.
    resf = with_logger(NullLogger()) do
        optimise(MeanRisk(; opt = opt, fb = EqualWeighted()), rd)
    end
    @test isa(resf.retcode, OptimisationSuccess)
    @test resf.w ≈ fill(inv(N), N)
    @test isa(resf.fb[1][2].retcode, OptimisationFailure)
    # The read-out of the carry over the same rows fails as the batch solve does. The read
    # gives the `NaN` estimate of the batch prior. Before #2582 the read raised outside the
    # solve, and no fallback ran.
    mro = PO.partial_fit!(PO.update_online_estimator(MeanRisk(; opt = opt,
                                                              fb = EqualWeighted())), rd)
    pzo = with_logger(NullLogger()) do
        prior(mro.opt.pe)
    end
    @test isequal(pzo.mu, pr.mu) && isequal(pzo.sigma, pr.sigma)
    rdo = PO.returns_result(mro.opt)
    pz = with_logger(NullLogger()) do
        PO.read_folded_prior(mro.opt.pe, rdo)
    end
    @test isa(pz, LowOrderPrior)
    @test all(isnan, pz.mu) && all(isnan, pz.sigma) && length(pz.mu) == N
    reso = with_logger(NullLogger()) do
        optimise(mro)
    end
    @test isa(reso.retcode, OptimisationSuccess)
    @test reso.w ≈ fill(inv(N), N)
    @test isa(reso.fb[1][2].retcode, OptimisationFailure)
    @test all(isnan,
              optimise(PO.partial_fit!(PO.update_online_estimator(MeanRisk(; opt = opt)),
                                       rd)).w)
end

@testset "A solve whose factor prior is in its warm-up fails, and its fallback runs (#2587)" begin
    PO = PortfolioOptimisers
    # Every asset holds a finite return and an active listing at every row, so the window
    # covers every asset. The default factor prior decays, and two observations leave it in
    # its warm-up, so it determines the moments of no asset, and the prior prices no asset.
    # Before #2587 the prior raised an IsNonFiniteError, which the solve rethrew, so no
    # fallback ran.
    rd = csfp_panel(; n_observations = 3, late_listing_proba = 0, delisting_proba = 0,
                    missing_ratio = 0).rd
    pe = CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors(), lag = 1)
    slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                 check_sol = (; allow_local = true, allow_almost = true),
                 settings = Dict("verbose" => false))
    opt = JuMPOptimiser(; pe = pe, slv = slv)
    N = size(rd.X, 2)
    @test all(PO.optimiser_coverage_flags(rd, MeanRisk(; opt = opt)))
    # The prior gives the `NaN` estimate, and a warning names the cause.
    pr = @test_logs((:warn, r"so the moments of no asset are determined"),
                    match_mode = :any, prior(pe, rd))
    @test PO.prices_no_asset(pr)
    # The fit from a state gives the same estimate and the same warning.
    pro = @test_logs((:warn, r"so the moments of no asset are determined"),
                     match_mode = :any, prior(partial_fit!(pe, rd)))
    @test isequal(pro.mu, pr.mu) && isequal(pro.sigma, pr.sigma)
    res = with_logger(NullLogger()) do
        optimise(MeanRisk(; opt = opt), rd)
    end
    @test isa(res.retcode, OptimisationFailure)
    @test occursin("no asset of the prior result is investable", res.retcode.res)
    @test all(isnan, res.w)
    # The fallback answers.
    resf = with_logger(NullLogger()) do
        optimise(MeanRisk(; opt = opt, fb = EqualWeighted()), rd)
    end
    @test isa(resf.retcode, OptimisationSuccess)
    @test resf.w ≈ fill(inv(N), N)
    # The solve over the fold fails as the batch solve does.
    reso = with_logger(NullLogger()) do
        optimise(partial_fit!(PO.update_online_estimator(MeanRisk(; opt = opt)), rd))
    end
    @test isa(reso.retcode, OptimisationFailure)
    @test all(isnan, reso.w)
end

@testset "A robust idiosyncratic scatter that needs more observations than the window holds gives the `NaN` estimate, and a solve falls back (#2608)" begin
    PO = PortfolioOptimisers
    # The prior fits `ce` over the standardised idiosyncratic returns. A robust scatter needs
    # more observations than assets, and the prior read no such limit there, so 19 rows of 30
    # assets raised the `DomainError` of the scatter from `prior`, from the fold and from
    # `optimise`, and no fallback ran. Each of the 19 rows lies in the warm-up of the default
    # `ve`. The correlation reads the variances before their warm-up mask, so the scatter
    # reads each of the 19 rows (#3006).
    rd = csfp_panel(; n_assets = 30, n_observations = 20, late_listing_proba = 0,
                    delisting_proba = 0, missing_ratio = 0).rd
    pe = CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors(), min_assets = 5,
                                   ce = ThresholdedCovariance(;
                                                              ce = MinimumCovarianceDeterminant(),
                                                              t = 0.5))
    msg = r"returns the `NaN` estimate: a robust scatter of p assets needs the number of observations to be larger than p, got the number of observations = 19 and p = 30"
    pr = @test_logs((:warn, msg), match_mode = :any, prior(pe, rd))
    @test PO.prices_no_asset(pr)
    @test size(pr.X) == (19, 30)
    # The fit from a state reads the same rows.
    pro = @test_logs((:warn, msg), match_mode = :any, prior(partial_fit!(pe, rd)))
    @test isequal(pro.mu, pr.mu) && isequal(pro.sigma, pr.sigma)
    slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                 check_sol = (; allow_local = true, allow_almost = true),
                 settings = Dict("verbose" => false))
    res = with_logger(NullLogger()) do
        optimise(MeanRisk(; opt = JuMPOptimiser(; pe = pe, slv = slv),
                          fb = EqualWeighted()), rd)
    end
    @test isa(res.retcode, OptimisationSuccess)
    @test isa(res.fb[1][2].retcode, OptimisationFailure)
    @test res.w ≈ fill(inv(30), 30)
    # The read follows the rows that the scatter reads, and a prior that reads no residual
    # reads no limit.
    S = fill(0.5, 19, 30)
    amsk = trues(19, 30)
    @test occursin("p = 30",
                   PO.cross_sectional_scatter_message(MinimumCovarianceDeterminant(),
                                                      FractionOf(0.5), S, amsk))
    @test isnothing(PO.cross_sectional_scatter_message(MinimumCovarianceDeterminant(),
                                                       FractionOf(0.5), nothing, amsk))
    @test isnothing(PO.cross_sectional_scatter_message(ExpWeightedCovariance(),
                                                       FractionOf(0.5), S, amsk))
    # A direct call of the scatter keeps its named error.
    @test_throws DomainError cov(MinimumCovarianceDeterminant(), S)
end

@testset "The idiosyncratic scatter under a finite fill reads no observation that holds no finite standardised return (#2637)" begin
    PO = PortfolioOptimisers
    # A `ce` with a finite fill value writes that value into each gap. A row with no finite
    # standardised return was then the origin, and the subset of a robust scatter chose such
    # rows. MCD, S and MM raised a `DomainError` from `prior` over 90 rows of 40 assets, above
    # the row limit, because the warm-up of the default `ve` made those rows. The scatter reads
    # only the rows with a finite standardised return, and the guard of #2608 counts those
    # rows. The rows of the warm-up are among them, because the correlation reads the variances
    # before their warm-up mask (#3006).
    slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                 check_sol = (; allow_local = true, allow_almost = true),
                 settings = Dict("verbose" => false))
    ces = (MinimumCovarianceDeterminant(), TylerCovariance(), SCovariance(), MMCovariance())
    rd = csfp_panel(; n_assets = 40, n_observations = 90, late_listing_proba = 0,
                    delisting_proba = 0, missing_ratio = 0).rd
    for ce in ces
        pe = CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors(),
                                       min_assets = 5,
                                       ce = ThresholdedCovariance(; ce = ce, t = 0.5))
        pr = prior(pe, rd)
        @test !PO.prices_no_asset(pr)
        i = csfp_investable(pr)
        @test !isempty(i) && all(isfinite, pr.sigma[i, i])
        @test isa(pr.rr.esigma, AbstractMatrix)
        # The fold reads the rows of the batch fit.
        pro = prior(partial_fit!(pe, rd))
        @test isequal(pro.sigma, pr.sigma) && isequal(pro.mu, pr.mu)
    end
    # Over 60 rows the scatter reads the 59 fitted rows, more than the assets. The rows after
    # the warm-up of `ve` alone are fewer than the assets, and the prior priced no asset.
    rd60 = csfp_panel(; n_assets = 40, n_observations = 60, late_listing_proba = 0,
                      delisting_proba = 0, missing_ratio = 0).rd
    for ce in ces
        pe = CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors(),
                                       min_assets = 5,
                                       ce = ThresholdedCovariance(; ce = ce, t = 0.5))
        pr = prior(pe, rd60)
        @test count(!isfinite, pr.rr.vs[:, 1]) > 19
        @test all(isfinite, pr.sigma)
    end
    # Over 40 rows the window holds fewer rows than assets, so the prior gives the `NaN`
    # estimate with the cause, and a solve falls back.
    rd40 = csfp_panel(; n_assets = 40, n_observations = 40, late_listing_proba = 0,
                      delisting_proba = 0, missing_ratio = 0).rd
    # Each scatter names its own count: the observations (MCD), the observations of positive
    # weight (Tyler) or the size of a start subset (S, MM). The joint location of Tyler needs
    # one observation more (#2994).
    msg = r"returns the `NaN` estimate: a robust scatter of p assets (with the joint location )?needs the .+ to be larger than p( \+ 1)?, got .+ and p = 40"
    for ce in ces
        pe = CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors(),
                                       min_assets = 5,
                                       ce = ThresholdedCovariance(; ce = ce, t = 0.5))
        pr = @test_logs((:warn, msg), match_mode = :any, prior(pe, rd40))
        @test PO.prices_no_asset(pr)
        pro = @test_logs((:warn, msg), match_mode = :any, prior(partial_fit!(pe, rd40)))
        @test isequal(pro.mu, pr.mu) && isequal(pro.sigma, pr.sigma)
        res = with_logger(NullLogger()) do
            optimise(MeanRisk(; opt = JuMPOptimiser(; pe = pe, slv = slv),
                              fb = EqualWeighted()), rd40)
        end
        @test isa(res.retcode, OptimisationSuccess)
        @test isa(res.fb[1][2].retcode, OptimisationFailure)
        @test res.w ≈ fill(inv(40), 40)
    end
    # The rows: under a finite fill, a row with no finite cell is left out, and each other
    # gap takes the fill value. A gap-aware `ce` reads the rows as they are, with the mask.
    S = [NaN NaN NaN; 0.5 NaN -1.0; NaN NaN NaN; 1.0 2.0 Inf]
    amsk = trues(4, 3)
    ce, X, kw = PO.cross_sectional_correlation_rows(Covariance(), FractionOf(0.5), S, amsk)
    @test X == [0.5 0.0 -1.0; 1.0 2.0 0.0]
    @test isempty(kw)
    _, X, _ = PO.cross_sectional_correlation_rows(Covariance(), FractionOf(0.5),
                                                  fill(NaN, 2, 3), trues(2, 3))
    @test size(X) == (0, 3)
    ew = ExpWeightedCovariance()
    ce, X, kw = PO.cross_sectional_correlation_rows(ew, FractionOf(0.5), S, amsk)
    @test ce === ew && X === S && kw.amsk === amsk
    # A fixed observation weight leaves with its row, as the gap of a Shared Series takes it,
    # so the estimator reads one weight for each row that it reads.
    ce, X, _ = PO.cross_sectional_correlation_rows(PO.factory(Covariance(),
                                                              StatsBase.aweights(1.0:4.0)),
                                                   FractionOf(0.5), S, amsk)
    @test size(X, 1) == 2
    @test cov(ce, X) == cov(PO.factory(Covariance(), StatsBase.aweights([2.0, 4.0])), X)
    # A step whose rows hold no finite standardised return folds nothing. Before the first
    # row that it keeps, the state carries no `ce`, and the call with no data estimates the
    # correlation over every fitted row, as the batch fit does. A plain `ce` folds, so the
    # fold and the batch fit agree to round-off.
    pc = CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors(), min_assets = 5,
                                   ce = ThresholdedCovariance(; ce = Covariance(), t = 0.5))
    cr = PO.cross_sectional_carry_correlation(pc.ce, pc.min_core, nothing, nothing,
                                              zeros(2, 3), fill(NaN, 2, 3), trues(2, 3))
    @test isnothing(cr.ce) && isnothing(cr.Sc)
    # Over 20 rows no asset has a published variance. The correlation reads those rows, so the
    # state carries the folded `ce` from the first step, and the prior prices no asset in the
    # fold and in the batch fit.
    st = partial_fit!(pc, PO.port_opt_view(rd, 1:20, :))
    @test PO.supports_partial_fit(st.cache.ce) && isnothing(st.cache.Sc)
    pb20, ps20 = with_logger(NullLogger()) do
        return prior(pc, PO.port_opt_view(rd, 1:20, :)), prior(st)
    end
    @test isequal(ps20.mu, pb20.mu) && isequal(ps20.sigma, pb20.sigma)
    st = partial_fit!(st, PO.port_opt_view(rd, 21:90, :))
    pb = prior(pc, rd)
    ps = prior(st)
    i = csfp_investable(pb)
    @test isapprox(ps.sigma[i, i], pb.sigma[i, i]; rtol = 1e-12)
end

@testset "A window whose idiosyncratic scatter keeps no observation gives the diagonal, and calls no estimator (#2637)" begin
    PO = PortfolioOptimisers
    # Under a finite fill, a window wholly in the warm-up of `ve` keeps no row. Over no row,
    # `SpearmanCovariance` and `MutualInformationCovariance` raise an `ArgumentError`, and the view
    # of a fixed observation weight is empty, which `Covariance` refuses with `IsEmptyError`.
    # The fill of zeros before #2637 gave each of them a correlation of no finite or no
    # nonzero entry, so the diagonal. The fit now reads no pair over no row: the block is the
    # diagonal of the published variances, and no estimator runs.
    S = fill(NaN, 5, 4)
    amsk = trues(5, 4)
    ev = [1.0, 2.0, 3.0, 4.0]
    cw = PO.factory(Covariance(), StatsBase.aweights(1.0:5.0))
    ces = (Covariance(), SpearmanCovariance(), MutualInformationCovariance(), cw)
    for ce in ces
        _, X, _ = PO.cross_sectional_correlation_rows(ce, FractionOf(0.5), S, amsk)
        @test size(X) == (0, 4)
        @test isnothing(PO.cross_sectional_scatter_message(ce, FractionOf(0.5), S, amsk))
        D = PO.cross_sectional_idiosyncratic_covariance(ThresholdedCovariance(; ce = ce,
                                                                              t = 0.5,
                                                                              pdm = PositiveDefinite()),
                                                        PortfolioOptimisers.DiagonalCompletion(),
                                                        FractionOf(0.5), S, ev, amsk)
        @test LinearAlgebra.isdiag(D) && LinearAlgebra.diag(D) ≈ ev
    end
    # A robust scatter keeps its row limit over no row, so the prior gives the `NaN` estimate.
    @test !isnothing(PO.cross_sectional_scatter_message(MinimumCovarianceDeterminant(),
                                                        FractionOf(0.5), S, amsk))
    # Through the prior: an `EmpiricalPrior` of the factors has no warm-up, so over 30 rows
    # the factors fit while no asset has a published variance. The prior prices no asset there,
    # and it raised before.
    rd = csfp_panel(; n_assets = 40, n_observations = 30, late_listing_proba = 0,
                    delisting_proba = 0, missing_ratio = 0).rd
    for ce in
        (SpearmanCovariance(), PO.factory(Covariance(), StatsBase.aweights(1.0:29.0)))
        pe = CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors(),
                                       min_assets = 5,
                                       ce = ThresholdedCovariance(; ce = ce, t = 0.5),
                                       pe = EmpiricalPrior())
        pr, pro = with_logger(NullLogger()) do
            return prior(pe, rd), prior(partial_fit!(pe, rd))
        end
        @test PO.prices_no_asset(pr)
        @test isequal(pro.mu, pr.mu) && isequal(pro.sigma, pr.sigma)
    end
end

@testset "A robust idiosyncratic scatter reads the assets that are active at every observation, and a late listing takes the diagonal (#2655)" begin
    PO = PortfolioOptimisers
    # A late listing has a gap before it lists and over the warm-up of its variance. Under a
    # finite fill its column held zero over a block of rows, so the rows lay on a hyperplane.
    # MCD, S and MM raised a `DomainError` from `prior` over 120 and 200 rows of 40 assets,
    # above the row limit, and the shrunk MCD and Tyler raised over 60 rows. The scatter now
    # reads the assets that the active mask keeps at every row, and each other asset takes
    # the diagonal of the published variances.
    function late_listing_fit(ce, rd)
        pe = CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors(),
                                       min_assets = 5,
                                       ce = ThresholdedCovariance(; ce = ce, t = 0.5))
        pr, pro = with_logger(NullLogger()) do
            return prior(pe, rd), prior(partial_fit!(pe, rd))
        end
        @test !PO.prices_no_asset(pr)
        i = csfp_investable(pr)
        @test !isempty(i) && all(isfinite, pr.sigma[i, i])
        # The fold reads the rows of the batch fit.
        @test isequal(pro.sigma, pr.sigma) && isequal(pro.mu, pr.mu)
        # An investable asset that lists inside the fitted rows correlates with no asset, up
        # to the round-off of the repair. The scatter reads the others, so some of them keep a
        # correlation above `t`.
        D = pr.rr.esigma
        R = D ./ sqrt.(LinearAlgebra.diag(D) * transpose(LinearAlgebra.diag(D)))
        amr = view(rd.pnl.amsk, fit_rows(rd, pr), :)
        read = [all(view(amr, :, j)) for j in axes(amr, 2)]
        late = filter(j -> !read[j], i)
        @test !isempty(late)
        @test all(abs(R[j, k]) < 1e-12 for j in late for k in i if k != j)
        @test any(abs(R[j, k]) > 0.5 for j in i for k in i if read[j] && read[k] && k != j)
        return nothing
    end
    for T in (120, 200)
        rd = csfp_panel(; n_assets = 40, n_observations = T, late_listing_proba = 0.3,
                        delisting_proba = 0, missing_ratio = 0).rd
        for ce in (MinimumCovarianceDeterminant(), SCovariance(), MMCovariance(),
                   PortfolioOptimisersCovariance(; ce = MinimumCovarianceDeterminant()))
            late_listing_fit(ce, rd)
        end
    end
    rd60 = csfp_panel(; n_assets = 40, n_observations = 60, late_listing_proba = 0.3,
                      delisting_proba = 0, missing_ratio = 0).rd
    for ce in
        (MinimumCovarianceDeterminant(; shr = MinimumCovarianceDeterminantShrinkage()),
         TylerCovariance(; shr = TylerShrinkage()))
        late_listing_fit(ce, rd60)
    end
    # A missing return of an asset that is active at every row is one cell, and the fill
    # keeps it, so a panel with no late listing reads every asset.
    rd = csfp_panel(; n_assets = 40, n_observations = 200, late_listing_proba = 0,
                    delisting_proba = 0, missing_ratio = 0).rd
    rng = StableRNG(2655)
    X = copy(rd.X)
    X[rand(rng, size(X)...) .< 0.01] .= NaN
    rdh = ReturnsResult(; nx = rd.nx, X = X, ts = rd.ts, pnl = rd.pnl)
    pe = CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors(), min_assets = 5,
                                   ce = ThresholdedCovariance(;
                                                              ce = MinimumCovarianceDeterminant(),
                                                              t = 0.5))
    pr, pro = with_logger(NullLogger()) do
        return prior(pe, rdh), prior(partial_fit!(pe, rdh))
    end
    @test isequal(pro.sigma, pr.sigma) && isequal(pro.mu, pr.mu)
    @test isnothing(PO.cross_sectional_scatter_assets(MinimumCovarianceDeterminant(),
                                                      FractionOf(0.5),
                                                      csfp_scatter_input(pe, pr, rdh)...))
    @test all(isfinite, pr.sigma[csfp_investable(pr), csfp_investable(pr)])
    # The rows: asset 1 lists at row 2, and assets 2 to 4 are active at every row, with one
    # missing return each. A robust scatter reads assets 2 to 4, with zero in each gap. A plain
    # `ce` reads every asset, as before. The guard counts the assets that the scatter reads.
    S = [NaN 0.5 1.0 0.3; 0.2 NaN -1.0 0.1; NaN 0.3 0.4 NaN; 0.1 0.2 NaN 0.7]
    amsk = Bool[0 1 1 1; 1 1 1 1; 0 1 1 1; 1 1 1 1]
    _, X, _, cmsk = PO.cross_sectional_correlation_rows(MinimumCovarianceDeterminant(),
                                                        FractionOf(0.5), S, amsk)
    @test cmsk == [false, true, true, true]
    @test X == [0.5 1.0 0.3; 0.0 -1.0 0.1; 0.3 0.4 0.0; 0.2 0.0 0.7]
    # A row whose finite cells all lie at assets that the scatter does not read is a row
    # with no finite cell for the scatter, so it leaves the row out, and writes no point of
    # zeros.
    _, X5, _, _ = PO.cross_sectional_correlation_rows(MinimumCovarianceDeterminant(),
                                                      FractionOf(0.5),
                                                      vcat(S, [0.4 NaN NaN NaN]),
                                                      vcat(amsk, trues(1, 4)))
    @test X5 == X
    _, X, _, cmsk = PO.cross_sectional_correlation_rows(Covariance(), FractionOf(0.5), S,
                                                        amsk)
    @test isnothing(cmsk) && size(X) == (4, 4)
    @test occursin("4 observations of 3 assets",
                   PO.cross_sectional_scatter_message(MinimumCovarianceDeterminant(),
                                                      FractionOf(0.5), S, amsk))
    # With no asset active at every row, the scatter reads no asset, so every asset takes
    # the diagonal and no estimator runs.
    ev = [1.0, 2.0, 3.0, 4.0]
    amsk0 = copy(amsk)
    amsk0[1, :] .= false
    @test PO.cross_sectional_scatter_assets(MinimumCovarianceDeterminant(), FractionOf(0.5),
                                            S, amsk0) == falses(4)
    @test isnothing(PO.cross_sectional_scatter_message(MinimumCovarianceDeterminant(),
                                                       FractionOf(0.5), S, amsk0))
    D = PO.cross_sectional_idiosyncratic_covariance(ThresholdedCovariance(;
                                                                          ce = MinimumCovarianceDeterminant(),
                                                                          t = 0.5,
                                                                          pdm = PositiveDefinite()),
                                                    PortfolioOptimisers.DiagonalCompletion(),
                                                    FractionOf(0.5), S, ev, amsk0)
    @test LinearAlgebra.isdiag(D) && LinearAlgebra.diag(D) ≈ ev
end

@testset "A robust idiosyncratic scatter leaves out an asset that is active at every observation and finite at no more than half of the kept rows (#2660)" begin
    PO = PortfolioOptimisers
    # An asset that is active at every row can still hold a block of gaps. One that lists
    # inside the warm-up of a Descriptor has no residual until that warm-up ends, and the
    # residual of a Leverage-One Pair is a gap at each row. The fill made the block one
    # value, so MCD, S, MM, Tyler and the shrunk scatters raised a `DomainError` from `prior`
    # on 10 to 12 of 12 seeds of each panel below. Such an asset now takes the diagonal.
    mom = vcat(csfp_factors(),
               ["mom" =>
                    CompositeExposure(; descriptors = [RollingLogReturn(; window = 60)],
                                      family = "style")])
    rd1 = csfp_panel(; n_assets = 40, n_observations = 150, late_listing_proba = 0.3,
                     delisting_proba = 0, missing_ratio = 0, seed = 1).rd
    rd2 = csfp_panel(; n_assets = 40, n_observations = 200, n_industries = 16,
                     late_listing_proba = 0, delisting_proba = 0, missing_ratio = 0,
                     seed = 1).rd
    ce4 = (MinimumCovarianceDeterminant(), SCovariance(), MMCovariance(), TylerCovariance())
    for (f, rd, ces) in ((mom, rd1,
                          (ce4...,
                           MinimumCovarianceDeterminant(; shr = MinimumCovarianceDeterminantShrinkage()),
                           TylerCovariance(; shr = TylerShrinkage()))), (csfp_factors(), rd2, ce4))
        for ce in ces
            pe = CrossSectionalFactorPrior(; lambda = 1, factors = f, min_assets = 5,
                                           ce = ThresholdedCovariance(; ce = ce, t = 0.5))
            pr, pro = with_logger(NullLogger()) do
                return prior(pe, rd), prior(partial_fit!(pe, rd))
            end
            @test !PO.prices_no_asset(pr)
            i = csfp_investable(pr)
            @test all(isfinite, pr.sigma[i, i])
            # The fold reads the rows of the batch fit.
            @test isequal(pro.sigma, pr.sigma) && isequal(pro.mu, pr.mu)
            # Some investable asset that is active at every row is left out, and it
            # covaries with no asset, up to the round-off of the repair. A Leverage-One Pair
            # can have no idiosyncratic variance, so the bound is on the covariance.
            S, amr = csfp_scatter_input(pe, pr, rd)
            cmsk = PO.cross_sectional_scatter_assets(ce, FractionOf(0.5), S, amr)
            out = filter(j -> all(view(amr, :, j)) && !cmsk[j], i)
            @test !isempty(out)
            D = pr.rr.esigma
            tol = 1e-12 * maximum(LinearAlgebra.diag(D)[i])
            @test all(abs(D[j, k]) <= tol for j in out for k in i if k != j)
        end
    end
    # The Core Bound reaches the batch fit and the carry fold. With no bound the scatter
    # reads the assets that are active at every row, and MCD cannot fit them on the second
    # panel, where the residual of a Leverage-One Pair is a gap at each row. The prior catches its `SingularFitError` and gives the `NaN` estimate, in the
    # batch fit and in the fold. `FractionOf(1)` asks for every kept row, as a count above the
    # kept rows does, and the fold reads the rows of the batch fit.
    function pb(b; factors = mom)
        return CrossSectionalFactorPrior(; lambda = 1, factors = factors, min_assets = 5,
                                         ce = ThresholdedCovariance(;
                                                                    ce = MinimumCovarianceDeterminant(),
                                                                    t = 0.5), min_core = b)
    end
    p0 = pb(nothing; factors = csfp_factors())
    for pn in (() -> prior(p0, rd2), () -> prior(partial_fit!(p0, rd2)))
        pr0 = @test_logs((:warn,
                          r"CrossSectionalFactorPrior prices no asset of the window, and returns the `NaN` estimate: column \d+ of the data is constant"),
                         match_mode = :any, pn())
        @test PO.prices_no_asset(pr0)
    end
    pv, pvo = with_logger(NullLogger()) do
        return prior(pb(FractionOf(1)), rd1), prior(partial_fit!(pb(FractionOf(1)), rd1))
    end
    @test isequal(pv.sigma, pvo.sigma)
    @test isequal(pv.sigma,
                  with_logger(() -> prior(pb(CountOf(10_000)), rd1), NullLogger()).sigma)
    S, amr = csfp_scatter_input(pb(FractionOf(1)), pv, rd1)
    @test count(PO.cross_sectional_scatter_assets(MinimumCovarianceDeterminant(),
                                                  FractionOf(1), S, amr)) <
          count(PO.cross_sectional_scatter_assets(MinimumCovarianceDeterminant(),
                                                  FractionOf(0.5), S, amr))
    # The rows: asset 1 has one missing return, asset 2 is finite at three of the six kept
    # rows, asset 3 at four of them, and asset 4 lists at row 2. Rows 7 and 8 hold a finite
    # cell at asset 4 alone, so the scatter keeps none of them, and they count for no asset.
    S = [0.1 NaN NaN NaN; 0.2 NaN NaN 0.5; NaN NaN 0.3 0.1; 0.4 0.1 0.2 0.3;
         0.5 0.6 -0.1 0.2;
         -0.3 0.2 0.7 0.4; NaN NaN NaN 0.9; NaN NaN NaN -0.2]
    amsk = trues(8, 4)
    amsk[1, 4] = false
    @test PO.cross_sectional_scatter_assets(MinimumCovarianceDeterminant(), FractionOf(0.5),
                                            S, amsk) == [true, false, true, false]
    _, X, _, _ = PO.cross_sectional_correlation_rows(MinimumCovarianceDeterminant(),
                                                     FractionOf(0.5), S, amsk)
    @test X == [0.1 0.0; 0.2 0.0; 0.0 0.3; 0.4 0.2; 0.5 -0.1; -0.3 0.7]
    # A plain `ce` reads every asset.
    @test isnothing(PO.cross_sectional_scatter_assets(Covariance(), FractionOf(0.5), S,
                                                      amsk))
    # With no kept row, half of the rows is no rule, so the scatter keeps the assets that are
    # active at every row, and the guard reads the row limit over no row.
    @test isnothing(PO.cross_sectional_scatter_assets(MinimumCovarianceDeterminant(),
                                                      FractionOf(0.5), fill(NaN, 3, 2),
                                                      trues(3, 2)))
    # The Core Bound `min_core` states the part of the six kept rows. Asset 1 is finite at 5
    # of them, asset 2 at 3 and asset 3 at 4. A fraction asks for more than its part, and
    # `FractionOf(1)` for every kept row; a count clamps to the kept rows; `nothing` is no
    # bound, and keeps each asset that is active at every row.
    core(b) = PO.cross_sectional_scatter_assets(MinimumCovarianceDeterminant(), b, S, amsk)
    @test core(nothing) == [true, true, true, false]
    @test core(CountOf(3)) == [true, true, true, false]
    @test core(FractionOf(0.6)) == [true, false, true, false]
    @test core(FractionOf(0.7)) == core(CountOf(5)) == [true, false, false, false]
    @test core(FractionOf(1)) == core(CountOf(40)) == falses(4)
    # A fraction that states a mode is the part itself, rounded by that mode: three of the six
    # rows at one half, where the strict bound asks for four, and 3.6 rows at 0.6 (#3018).
    cr(f, r) = core(FractionOf(f; rounding = r))
    for r in (RoundDown, RoundNearest, RoundNearestTiesUp, RoundUp)
        @test cr(0.5, r) == core(CountOf(3))
        @test cr(1, r) == core(CountOf(6))
    end
    @test cr(0.6, RoundDown) == core(CountOf(3)) == [true, true, true, false]
    @test cr(0.6, RoundUp) == core(CountOf(4)) == [true, false, true, false]
    crows(f, n, r) = PO.cross_sectional_core_rows(FractionOf(f; rounding = r), n)
    @test crows(0.5, 10, nothing) == 6 && crows(0.5, 10, RoundUp) == 5
    @test crows(0.5, 7, RoundDown) == 3 && crows(0.5, 7, RoundUp) == 4
    @test crows(0.01, 10, RoundDown) == 1 && crows(1, 10, RoundUp) == 10
    @test @inferred(PO.cross_sectional_core_rows(FractionOf(0.5), 10)) == 6
    @test @inferred(PO.cross_sectional_core_rows(FractionOf(0.5, RoundUp), 10)) == 5
    @test PO.cross_sectional_core_rows(nothing, 10) == 0
    @test PO.cross_sectional_core_rows(FractionOf(0.5), 10) == 6
    @test PO.cross_sectional_core_rows(FractionOf(0.5), 7) == 4
    @test PO.cross_sectional_core_rows(FractionOf(1), 10) == 10
    @test PO.cross_sectional_core_rows(CountOf(40), 10) == 10
    @test PO.cross_sectional_core_rows(CountOf(4), 10) == 4
    # The default gives the rule of #2660 bit for bit: an asset is kept when it is finite at
    # more than half of the kept rows.
    rng = StableRNG(2660)
    for _ in 1:200
        T, N = rand(rng, 1:12), rand(rng, 1:5)
        Sr = ifelse.(rand(rng, T, N) .< rand(rng), NaN, randn(rng, T, N))
        ar = rand(rng, T, N) .< 0.95
        flags = BitVector([all(view(ar, :, i)) for i in 1:N])
        n = count(t -> any(i -> flags[i] && isfinite(Sr[t, i]), 1:N), 1:T)
        if !iszero(n)
            flags .&= [2 * count(isfinite, view(Sr, :, i)) > n for i in 1:N]
        end
        h50 = all(flags) ? nothing : flags
        @test isequal(PO.cross_sectional_scatter_assets(MinimumCovarianceDeterminant(),
                                                        FractionOf(0.5), Sr, ar), h50)
    end
    # The field: a plain number is the shorthand, and the default is `FractionOf(0.5)`.
    f = csfp_factors()
    @test CrossSectionalFactorPrior(; factors = f).min_core === FractionOf(0.5)
    @test CrossSectionalFactorPrior(; factors = f, min_core = 0.75).min_core ===
          FractionOf(0.75)
    @test CrossSectionalFactorPrior(; factors = f, min_core = 20).min_core === CountOf(20)
    fu = FractionOf(0.5; rounding = RoundUp)
    @test CrossSectionalFactorPrior(; factors = f, min_core = fu).min_core === fu
    @test isnothing(CrossSectionalFactorPrior(; factors = f, min_core = nothing).min_core)
    @test_throws DomainError CrossSectionalFactorPrior(; factors = f, min_core = 1.0)
end

# A covariance estimator of a caller that needs data in general position and fits as
# `Covariance()`. Its fit logs `msg` at `level`, or raises `err` when it is not `nothing`, so
# it stands for a fit that does not converge or that refuses its rows.
struct CsfpLoggingScatter{E} <: PortfolioOptimisers.AbstractCovarianceEstimator
    level::Base.CoreLogging.LogLevel
    err::E
end
function PortfolioOptimisers.needs_general_position(::CsfpLoggingScatter)
    return true
end
function Statistics.cov(ce::CsfpLoggingScatter, X::PortfolioOptimisers.MatNum; kwargs...)
    if !(isnothing(ce.err))
        throw(ce.err)
    end
    @logmsg ce.level "the fit of the pair logs"
    return cov(Covariance(), X; kwargs...)
end

@testset "A Scatter Completion gives each pair that a robust idiosyncratic scatter leaves out a fit on the rows that the pair shares (#2661)" begin
    PO = PortfolioOptimisers
    @test_throws DomainError PairwiseCompletion(; min_obs = 0)
    @test_throws DomainError PairwiseCompletion(; min_obs = 1.0)
    # `min_obs` takes a count or a fraction of the kept rows, and a plain number is the
    # shorthand of `count_or_fraction` (#2661).
    @test PairwiseCompletion(3).min_obs === CountOf(3)
    @test PairwiseCompletion().min_obs === CountOf(30)
    @test PairwiseCompletion(; min_obs = 0.25).min_obs === FractionOf(0.25)
    @test PairwiseCompletion(; min_obs = FractionOf(1)).min_obs === FractionOf(1)
    # With no asset in the core, a fraction is a part of no row. It still asks for one shared
    # row, so a pair with no shared row is not fitted on no row, which would warn (#3018).
    @test PO.cross_sectional_least_count(FractionOf(0.5), 0) == 1
    Se = [0.1 NaN; NaN 0.2; 0.3 NaN; NaN 0.4]
    idio() = PO.cross_sectional_idiosyncratic_covariance(ThresholdedCovariance(;
                                                                               ce = MinimumCovarianceDeterminant(),
                                                                               t = 0.5,
                                                                               pdm = PositiveDefinite()),
                                                         PairwiseCompletion(;
                                                                            min_obs = 0.5),
                                                         FractionOf(1), Se, [1.0, 2.0],
                                                         trues(4, 2))
    De = @test_logs min_level = Base.CoreLogging.Warn idio()
    @test LinearAlgebra.isdiag(De) && LinearAlgebra.diag(De) ≈ [1.0, 2.0]
    # Under the default, an asset outside the core takes the diagonal. Under the pairwise
    # rule it correlates with the assets that it trades beside, the fold equals the batch
    # fit, and a window with no listing reads every asset, so the rule changes nothing.
    rd = csfp_panel(; n_assets = 40, n_observations = 200, late_listing_proba = 0.3,
                    delisting_proba = 0, missing_ratio = 0, seed = 1).rd
    rd0 = csfp_panel(; n_assets = 40, n_observations = 200, late_listing_proba = 0,
                     delisting_proba = 0, missing_ratio = 0, seed = 1).rd
    for ce in
        (MinimumCovarianceDeterminant(), SCovariance(), MMCovariance(), TylerCovariance(),
         Covariance())
        pa = CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors(),
                                       min_assets = 5,
                                       ce = ThresholdedCovariance(; ce = ce, t = 0.5))
        pp = CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors(),
                                       min_assets = 5,
                                       ce = ThresholdedCovariance(; ce = ce, t = 0.5),
                                       scomp = PairwiseCompletion())
        @test pa.scomp === DiagonalCompletion()
        pra, prp, pro, pa0, pp0 = with_logger(NullLogger()) do
            return prior(pa, rd), prior(pp, rd), prior(partial_fit!(pp, rd)),
                   prior(pa, rd0), prior(pp, rd0)
        end
        @test isequal(pp0.sigma, pa0.sigma)
        # A robust `ce` keeps its rows on the fold, so the fold equals the batch fit bitwise.
        # A plain `ce` folds its moments, so it agrees up to round-off.
        @test isapprox(pro.sigma, prp.sigma; rtol = 1e-12, nans = true) &&
              isequal(pro.mu, prp.mu)
        @test !PO.needs_general_position(ce) || isequal(pro.sigma, prp.sigma)
        st = partial_fit!(pp, PO.port_opt_view(rd, 1:120, :))
        st = partial_fit!(st, PO.port_opt_view(rd, 121:200, :))
        ps = with_logger(() -> prior(st), NullLogger())
        i = csfp_investable(prp)
        @test isapprox(ps.sigma[i, i], prp.sigma[i, i]; rtol = 1e-12)
        S, amr = csfp_scatter_input(pp, prp, rd)
        cmsk = PO.cross_sectional_scatter_assets(ce, FractionOf(0.5), S, amr)
        if isnothing(cmsk)
            # A plain `ce` reads every asset, so the rule changes nothing.
            @test isequal(prp.sigma, pra.sigma)
            continue
        end
        out = filter(j -> !cmsk[j], i)
        Da, Dp = pra.rr.esigma, prp.rr.esigma
        tol = 1e-12 * maximum(LinearAlgebra.diag(Da)[i])
        @test all(abs(Da[j, k]) <= tol for j in out for k in i if k != j)
        @test any(abs(Dp[j, k]) > tol for j in out for k in i if k != j)
        @test isapprox(LinearAlgebra.diag(Dp)[i], LinearAlgebra.diag(Da)[i])
        @test LinearAlgebra.isposdef(LinearAlgebra.Symmetric(Dp[i, i]))
    end
    # Asset 3 shares rows 1 to 6 with assets 1 and 2, and asset 4 shares three rows with each
    # asset. With `min_obs = 4` the pairs of asset 3 take the correlation of a fit on their
    # rows, the pairs of asset 4 keep `NaN`, and the core block is the correlation of `C`.
    S = [0.1 0.3 -0.2 NaN; 0.2 -0.1 0.4 NaN; -0.4 0.2 -0.3 NaN; 0.5 0.6 0.2 NaN;
         0.3 -0.5 0.1 NaN; -0.2 0.1 -0.6 0.7; 0.6 0.4 NaN -0.1; -0.1 -0.3 NaN 0.2]
    cmsk = BitVector([true, true, false, false])
    C = PO.expand_moment([2.0 0.5; 0.5 1.0], cmsk)
    pc = PairwiseCompletion(; min_obs = 4)
    @test PO.cross_sectional_complete_scatter(DiagonalCompletion(), Covariance(), C, S,
                                              cmsk) === C
    R = PO.cross_sectional_complete_scatter(pc, Covariance(), C, S, cmsk)
    @test R[1, 2] == R[2, 1] == 0.5 / sqrt(2.0)
    @test all(isone, LinearAlgebra.diag(R))
    for j in 1:2
        @test R[j, 3] == R[3, j] ≈ cor(S[1:6, j], S[1:6, 3])
        @test isnan(R[j, 4]) && isnan(R[4, j])
    end
    @test isnan(R[3, 4])
    # With `min_obs = 3` the three rows of asset 4 are enough, and the one row that it shares
    # with asset 3 is not.
    R3 = PO.cross_sectional_complete_scatter(PairwiseCompletion(; min_obs = 3),
                                             Covariance(), C, S, cmsk)
    @test R3[1, 4] ≈ cor(S[6:8, 1], S[6:8, 4]) && isnan(R3[3, 4])
    # A fraction is a part of the rows that the joint fit keeps, the rows with a finite cell
    # at an asset of the core, and it rounds up. Row 9 holds no finite cell of the core, so
    # the fit keeps 8 rows: `0.375` of them asks for 3 rows, as `min_obs = 3`, where 9 rows
    # would ask for 4. Half of them asks for 4, as `min_obs = 4`.
    S9 = vcat(S, [NaN NaN NaN 0.3])
    for (f, k) in ((0.375, 3), (FractionOf(0.5), 4))
        @test isequal(PO.cross_sectional_complete_scatter(PairwiseCompletion(; min_obs = f),
                                                          Covariance(), C, S9, cmsk),
                      PO.cross_sectional_complete_scatter(PairwiseCompletion(; min_obs = k),
                                                          Covariance(), C, S9, cmsk))
    end
    @test !isnan(PO.cross_sectional_complete_scatter(PairwiseCompletion(; min_obs = 0.375),
                                                     Covariance(), C, S9, cmsk)[1, 4])
    @test PO.cross_sectional_least_count(FractionOf(0.25), 10) == 3
    @test PO.cross_sectional_least_count(CountOf(30), 10) == 30
    # The mode of the fraction rounds the floor to at least one row. The pair of assets 1 and 4
    # shares three rows: `0.45` of the 8 rows asks for 4 under `RoundUp`, and for 3 under
    # `RoundDown` (#3018).
    least(f, r) = PO.cross_sectional_least_count(FractionOf(f; rounding = r), 10)
    @test least(0.25, RoundDown) == 2 && least(0.25, RoundNearestTiesUp) == 3
    @test least(0.01, RoundDown) == 1
    for (r, k) in ((RoundUp, 4), (RoundNearest, 4), (RoundDown, 3))
        pf = PairwiseCompletion(; min_obs = FractionOf(0.45; rounding = r))
        @test isequal(PO.cross_sectional_complete_scatter(pf, Covariance(), C, S9, cmsk),
                      PO.cross_sectional_complete_scatter(PairwiseCompletion(; min_obs = k),
                                                          Covariance(), C, S9, cmsk))
    end
    # A pair whose fit warns or refuses its rows keeps `NaN`, and one warning names each such
    # pair. A message below the level of a warning reaches the logger of the caller, and an
    # error of another kind passes through.
    for ce in (CsfpLoggingScatter(Base.CoreLogging.Warn, nothing),
               CsfpLoggingScatter(Base.CoreLogging.Info, DomainError(0.0, "a line")),
               CsfpLoggingScatter(Base.CoreLogging.Info, SingularFitError("a line")))
        R = @test_logs (:warn, r"\(1, 3\), \(2, 3\)") PO.cross_sectional_complete_scatter(pc,
                                                                                          ce,
                                                                                          C,
                                                                                          S,
                                                                                          cmsk)
        @test isnan(R[1, 3]) && isnan(R[2, 3]) && R[1, 2] == 0.5 / sqrt(2.0)
    end
    ce = CsfpLoggingScatter(Base.CoreLogging.Info, nothing)
    X13 = S[1:6, [1, 3]]
    r = @test_logs (:info, "the fit of the pair logs") PO.refit_correlation(ce, X13)
    @test r[1, 2] ≈ cor(S[1:6, 1], S[1:6, 3])
    ce = CsfpLoggingScatter(Base.CoreLogging.Info, ArgumentError("no"))
    @test_throws ArgumentError PO.refit_correlation(ce, X13)
    # The prior catches a `SingularFitError` of its idiosyncratic scatter alone, and an error
    # of another kind passes through it too.
    rdp = csfp_panel(; n_assets = 40, n_observations = 150, seed = 1).rd
    @test_throws ArgumentError with_logger(NullLogger()) do
        return prior(CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors(),
                                               ce = ThresholdedCovariance(;
                                                                          ce = CsfpLoggingScatter(Base.CoreLogging.Info,
                                                                                                  ArgumentError("no")),
                                                                          t = 0.5),
                                               min_assets = 5), rdp)
    end
    # The logger of the fit takes its exception rule from the logger of the caller.
    for c in (true, false)
        parent = Test.TestLogger(; catch_exceptions = c)
        @test Base.CoreLogging.catch_exceptions(PO.WarnFlagLogger(parent, Ref(false))) == c
    end
    # A Tyler fit of two assets, most of whose returns at one asset are zero, has no fixed
    # point, so it warns that it does not converge. The pair keeps `NaN`, and the warning of
    # the fit does not reach the caller.
    rng = StableRNG(2661)
    X = [hcat(randn(rng, 40), vcat(zeros(z), randn(rng, 40 - z))) for z in (20, 25)][2]
    R = @test_logs PO.refit_correlation(TylerCovariance(), X)
    @test all(isnan, R)
end

# A covariance estimator of a caller that folds through the `Covariance` that it holds, and
# that needs data in general position. Each trait is public, so a caller can state both.
struct CsfpGeneralPositionFold{T} <: PortfolioOptimisers.AbstractCovarianceEstimator
    ce::T
end
function PortfolioOptimisers.needs_general_position(::CsfpGeneralPositionFold)
    return true
end
function PortfolioOptimisers.supports_partial_fit(::CsfpGeneralPositionFold)
    return true
end
function Statistics.cov(ce::CsfpGeneralPositionFold, X::PortfolioOptimisers.MatNum;
                        kwargs...)
    return cov(ce.ce, X; kwargs...)
end
function Statistics.cov(ce::CsfpGeneralPositionFold)
    return cov(ce.ce)
end
function PortfolioOptimisers.partial_fit!(ce::CsfpGeneralPositionFold,
                                          X::PortfolioOptimisers.MatNum; kwargs...)
    return CsfpGeneralPositionFold(partial_fit!(ce.ce, X; kwargs...))
end

@testset "A scatter that folds and needs data in general position keeps its rows on the carry fold, so the fold reads the assets of the batch fit (#2655)" begin
    PO = PortfolioOptimisers
    # The batch fit reads the assets that are active at every fitted observation. A step
    # knows only its own rows, so a fold of the rows of each step read other assets at each
    # step, and the state held the covariance of those assets alone.
    rd = csfp_panel(; n_assets = 40, n_observations = 200, late_listing_proba = 0.3,
                    delisting_proba = 0, missing_ratio = 0).rd
    pe = CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors(), min_assets = 5,
                                   ce = ThresholdedCovariance(;
                                                              ce = CsfpGeneralPositionFold(Covariance()),
                                                              t = 0.5))
    st = partial_fit!(pe, PO.port_opt_view(rd, 1:120, :))
    st = partial_fit!(st, PO.port_opt_view(rd, 121:200, :))
    @test isnothing(st.cache.ce) && !isnothing(st.cache.Sc)
    pr, ps, po = with_logger(NullLogger()) do
        return prior(pe, rd), prior(st), prior(partial_fit!(pe, rd))
    end
    @test isequal(po.sigma, pr.sigma) && isequal(po.mu, pr.mu)
    i = csfp_investable(pr)
    @test isapprox(ps.sigma[i, i], pr.sigma[i, i]; rtol = 1e-12)
end

# A factor prior that states no moment for the factors in `k`, as a factor prior does whose
# warm-up is longer than the history of one factor. It writes `NaN` over the mean, the row
# and the column of each factor in `k` of the factor prior it wraps. It also writes `NaN` over
# the last `g` scenarios of each of them, the gap that a factor prior leaves in such a factor.
struct CsfpNaNFactorPrior{P} <: PortfolioOptimisers.AbstractLowOrderPriorEstimator_Asset
    pe::P
    k::Vector{Int}
    g::Int
end
CsfpNaNFactorPrior(pe, k) = CsfpNaNFactorPrior(pe, k, 0)
function PortfolioOptimisers.prior(pe::CsfpNaNFactorPrior, X::AbstractMatrix, args...;
                                   kwargs...)
    pr = prior(pe.pe, X, args...; kwargs...)
    mu = copy(pr.mu)
    sigma = copy(pr.sigma)
    mu[pe.k] .= NaN
    sigma[pe.k, :] .= NaN
    sigma[:, pe.k] .= NaN
    Xk = copy(pr.X)
    Xk[(end - pe.g + 1):end, pe.k] .= NaN
    return LowOrderPrior(; X = Xk, mu = mu, sigma = sigma, w = pr.w, ens = pr.ens,
                         kld = pr.kld, ow = pr.ow)
end

@testset "A factor prior that makes no promise is counted on the factor returns" begin
    PO = PortfolioOptimisers
    rd = csfp_panel(; n_assets = 20, n_observations = 60, n_industries = 3, seed = 782_001,
                    late_listing_proba = 0.0, delisting_proba = 0.0, missing_ratio = 0.0).rd
    pn = CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors(), min_assets = 5,
                                   pe = CsfpNaNFactorPrior(EmpiricalPrior(;
                                                                          max_scenarios = 30),
                                                           Int[]))
    @test isnothing(PO.kept_scenarios(pn.pe, 59))
    @test PO.scenario_count(pn, rd.X, nothing, rd.pnl) == size(prior(pn, rd).X, 1) == 30
end

@testset "A factor with no moment gates only the assets that load on it (#1510)" begin
    PO = PortfolioOptimisers
    # The prior states `mu_i = B_i' mu_f` and `sigma_ij = B_i' F B_j + D_ij`, so entry `i`
    # reads the factor moments only on the support of `B_i`. Factor 3 is one industry of the
    # one-hot block: the assets of that industry load on it, and every other asset has a
    # loading of exactly zero on it. `0 * NaN` is `NaN`, so a product over the whole factor
    # axis would make every asset `NaN`. The other assets must keep the moments of the fit
    # whose factor prior states every moment, and the assets of the industry must be `NaN`
    # and leave the Investable Mask. The oracle refuses the whole fit instead.
    # The two fits multiply loading matrices of different row counts, so BLAS sums the same
    # terms in another order: `sigma` agrees to round-off, about 1e-11 on one entry and 5e-12
    # on the norm of the block, and `rtol = 1e-10` holds it.
    rd = csfp_panel().rd
    factors = csfp_factors()
    function csfp_nan_pair(; kwargs...)
        pe0 = CrossSectionalFactorPrior(; factors = factors, lag = 1, kwargs...)
        pe1 = CrossSectionalFactorPrior(; factors = factors, lag = 1, kwargs...,
                                        pe = CsfpNaNFactorPrior(pe0.pe, [3]))
        return prior(pe0, rd), prior(pe1, rd)
    end
    @testset "The other assets keep the moments the model determines" begin
        pr0, pr1 = csfp_nan_pair(; lambda = 1)
        on = .!iszero.(pr0.rr.L[:, 3])
        @test 0 < count(on) < size(rd.X, 2)
        m0 = PO.investable_mask(pr0)
        m1 = PO.investable_mask(pr1)
        @test m1 == (m0 .& .!on)
        @test count(m1) > 40
        @test all(isnan, pr1.mu[on])
        @test all(isnan, pr1.sigma[on, :])
        @test all(isnan, pr1.chol[:, on])
        @test isapprox(pr1.mu[m1], pr0.mu[m1]; rtol = 1e-12)
        @test isapprox(pr1.sigma[m1, m1], pr0.sigma[m1, m1]; rtol = 1e-10)
        # The root reads the block of the ready factors, which is a different root from the
        # root of the whole factor covariance, so the identity is the check, not the entries.
        C = pr1.chol[:, m1]
        @test all(isfinite, C)
        @test isapprox(transpose(C) * C, pr1.sigma[m1, m1]; rtol = 1e-12)
        # The factor prior keeps its own `NaN`, and every other factor moment.
        @test isnan(pr1.f_pr.mu[3])
        @test all(isnan, pr1.f_pr.sigma[3, :])
        k = [1, 2, 4, 5, 6, 7]
        @test isapprox(pr1.f_pr.sigma[k, k], pr0.f_pr.sigma[k, k]; rtol = 1e-12)
        @test pr1.f_pr.mu[k] == pr0.f_pr.mu[k]
    end
    @testset "A gap of the factor reaches the scenarios of the assets that load on it alone (#3116)" begin
        pe0 = CrossSectionalFactorPrior(; factors = factors, lag = 1, lambda = 1)
        pe1 = CrossSectionalFactorPrior(; factors = factors, lag = 1, lambda = 1,
                                        pe = CsfpNaNFactorPrior(pe0.pe, [3], 5))
        pr0, pr1 = prior(pe0, rd), prior(pe1, rd)
        on = .!iszero.(pr0.rr.L[:, 3])
        m1 = PO.investable_mask(pr1)
        @test m1 == (PO.investable_mask(pr0) .& .!on)
        # An investable asset has a zero loading on the factor, so its scenarios are complete.
        @test count(m1) > 40
        @test all(isfinite, pr1.X[:, m1])
        @test isapprox(pr1.X[:, m1], pr0.X[:, m1]; rtol = 1e-12)
        # An asset that loads on the factor has no number that leaves the factor out.
        lo = PO.investable_mask(pr0) .& on
        @test any(lo)
        @test all(isnan, pr1.X[(end - 4):end, lo])
        @test isapprox(pr1.X[1:(end - 5), lo], pr0.X[1:(end - 5), lo]; rtol = 1e-12)
    end
    @testset "The default Spanned Shrinkage reads the ready factors alone" begin
        # `PrecisionBlend` reads the factor covariance through its pseudo-inverse, which a
        # `NaN` would poison. It reads the other estimated factors, and the moments of the
        # other assets are those of the full fit under the same `lambda`.
        _, pr1 = csfp_nan_pair()
        lambda = pr1.rr.lambda
        @test 0 <= lambda <= 1
        pr0 = prior(CrossSectionalFactorPrior(; factors = factors, lag = 1,
                                              lambda = lambda), rd)
        m1 = PO.investable_mask(pr1)
        @test count(m1) > 40
        @test isapprox(pr1.mu[m1], pr0.mu[m1]; rtol = 1e-12)
        @test isapprox(pr1.sigma[m1, m1], pr0.sigma[m1, m1]; rtol = 1e-10)
    end
    @testset "A constrained family gates the assets of its member alone (#3260)" begin
        # The factor prior reads each industry on the raw axis, so entry 3 is raw factor 3 for
        # every dropped member. That industry leaves the zero-sum condition of the moments,
        # and the other assets keep the moments of the whole fit, those of the dropped
        # industry too. The factor moments of the two fits differ, because they hold the
        # condition of other members.
        pr0, pr1 = csfp_nan_pair(; lambda = 1, families = ["industry" => nothing])
        good = setdiff(1:length(pr1.rr.nf), 3)
        @test !(3 in PO.dropped_factor_indices(pr1.rr.fcb))
        @test all(isnan, pr1.f_pr.sigma[3, :]) && isnan(pr1.f_pr.mu[3])
        @test all(isfinite, pr1.f_pr.sigma[good, good]) && all(isfinite, pr1.f_pr.mu[good])
        m0, m1 = PO.investable_mask(pr0), PO.investable_mask(pr1)
        @test m1 == (m0 .& iszero.(pr0.rr.M[:, 3]))
        @test count(m1) > 40
        @test isapprox(pr1.mu[m1], pr0.mu[m1]; rtol = 1e-10)
        @test isapprox(pr1.sigma[m1, m1], pr0.sigma[m1, m1]; rtol = 1e-10)
    end
    @testset "No determined asset gives the NaN estimate, and a warning counts the gaps" begin
        # Every asset loads on the market, so a market with no moment determines no asset.
        pe = CrossSectionalFactorPrior(; factors = factors, lag = 1, lambda = 1,
                                       pe = CsfpNaNFactorPrior(EmpiricalPrior(), [1]))
        pr = @test_logs((:warn,
                         r"stated 1 non-finite factor mean\(s\) and [1-9][0-9]* non-finite factor covariance"),
                        match_mode = :any, prior(pe, rd))
        @test PO.prices_no_asset(pr)
    end
end

@testset "The factor covariance takes its own matrix processing estimator" begin
    PO = PortfolioOptimisers
    # The asset covariance and the factor covariance are different matrices, so each takes
    # its own estimator: `mp` processes the asset block, `f_mp` the factor one. The factor
    # block is the one `cross_sectional_lift` factorises for the low-rank square root, and
    # it is estimated over a factor axis a constrained Family has already reduced, so it can
    # come back positive SEMI-definite -- the fixture below sits at a condition number of
    # about 1e16, and whether its smallest eigenvalue lands above or below zero depends on
    # the LAPACK build. Unprocessed, that is a `PosDefException` out of the Cholesky on one
    # machine and a fit on another.
    rd = csfp_panel(; n_observations = 300).rd
    factors = csfp_factors()
    base = CrossSectionalFactorPrior(; lambda = 1, factors = factors, lag = 1)
    # The default is the same estimator the asset block gets, and it is a no-op on a matrix
    # that is already positive definite, so an ordinary fit is untouched by its presence.
    @test isa(base.f_mp, MatrixProcessing)
    dt = CrossSectionalFactorPrior(; lambda = 1, factors = factors, lag = 1,
                                   f_mp = MatrixProcessing(; dt = Detone()))
    pa = prior(base, rd)
    pb = prior(dt, rd)
    @test isa(pa, LowOrderPrior)
    @test isa(pb, LowOrderPrior)
    # The estimator is read, and it is read on the FACTOR block: a detoned `f_mp` moves the
    # factor distribution the fit forwards.
    @test !isapprox(pa.f_pr.sigma, pb.f_pr.sigma; nans = true)
    # The asset block moves with it, because the lift is handed the PROCESSED factor
    # covariance rather than the raw one. That is what puts the repair before the Cholesky.
    @test !isapprox(pa.sigma, pb.sigma; nans = true)
    # `mp` still owns the asset block alone: it is the estimator the idiosyncratic
    # covariance and the lifted asset covariance are processed under.
    @test isa(base.mp, MatrixProcessing)
end

#=
Issue #829. The closed form that the `# Mathematical definition` of the returns-matrix `prior`
method states, computed from first principles and compared with the fit.

The oracle reads the Factor Exposures and the idiosyncratic covariance off the library, because
they are the INPUT of the definition: the Exposure Estimators and the variance estimator state
their own. The factor moments are an input for the same reason: the definition states them as the
moments the nested factor prior gives over the factor returns, so the oracle hands its own factor
returns to `pe.pe`. Everything the definition itself states is rebuilt here: the eligibility of
each pair, the weight `m^p` at the lagged market capitalisation, the weighted least squares of
every observation through a pseudo-inverse, the weighted least squares of the forecast on the
latest exposures, the blend, the investable set and the two lifted moments.

The three factors are independent, so every weighted design has full column rank. Under the
default four the factor covariance is singular in one direction, and whether its repair moves it
depends on the LAPACK build, as the testset above records.
=#
function csfp_oracle(pe, rd; alpha = nothing)
    PO = PortfolioOptimisers
    X = rd.X
    Tn, N = size(X)
    amsk, emsk = PO.cross_sectional_panel_masks(rd.pnl)
    mcap = PO.panel_field_values(rd, pe.mcap)
    # A missing return keeps the membership of the last row with a return.
    held = falses(Tn, N)
    for i in 1:N, t in 1:Tn
        held[t, i] = isfinite(X[t, i]) ? emsk[t, i] : t > 1 && amsk[t, i] && held[t - 1, i]
    end
    bmsk = held .& isfinite.(mcap)
    BW = PO.cross_sectional_cap_weights(pe.bp, mcap, bmsk)
    eh = PO.cross_sectional_exposure_history(pe.factors,
                                             PO.cross_sectional_benchmark_returns(rd, pe.bw,
                                                                                  BW))
    Z = eh.Ms
    ell = pe.lag
    ts = (PO.cross_sectional_warmup(X, Z, emsk, eh.nf) + ell + 1):Tn
    K = size(Z, 2)
    F = zeros(length(ts), K)
    Q = zeros(length(ts), N)
    for (u, t) in enumerate(ts)
        for i in 1:N
            if emsk[t, i] &&
               isfinite(X[t, i]) &&
               all(isfinite, view(Z, i, :, t - ell)) &&
               isfinite(mcap[t - ell, i])
                Q[u, i] = mcap[t - ell, i]^pe.wa.p
            end
        end
        e = findall(>(0), view(Q, u, :))
        s = sqrt.(Q[u, e])
        F[u, :] = LinearAlgebra.pinv(s .* Z[e, :, t - ell]) * (s .* X[t, e])
    end
    fp = prior(pe.pe, F)
    muf = fp.mu
    Sf = fp.sigma
    ZT = Z[:, :, Tn]
    g = zeros(K)
    b = zeros(N)
    if !isnothing(alpha)
        qT = [isfinite(alpha[i]) && all(isfinite, view(ZT, i, :)) ? Q[end, i] : 0.0
              for i in 1:N]
        e = findall(>(0), qT)
        s = sqrt.(qT[e])
        g = LinearAlgebra.pinv(s .* ZT[e, :]) * (s .* alpha[e])
        b = pe.c * (alpha - ZT * g)
    end
    mut = pe.lambda * muf + (1 - pe.lambda) * g
    return (; F, Q, muf, Sf, mut, ZT, b, amsk)
end

@testset "The prior against its mathematical definition, from first principles" begin
    PO = PortfolioOptimisers
    rd = csfp_panel().rd
    factors = ["market" => ConstantExposure(),
               "size" =>
                   CompositeExposure(; descriptors = [LogMarketCap()], family = "style"),
               "value" =>
                   CompositeExposure(; descriptors = [BookToPrice()], family = "style")]
    alpha = 0.01 * randn(StableRNG(829), size(rd.X, 2))
    alpha[3] = NaN
    cases = (("the defaults", CrossSectionalFactorPrior(; lambda = 1, factors = factors),
              nothing),
             ("a sample factor prior",
              CrossSectionalFactorPrior(; lambda = 1, factors = factors,
                                        pe = EmpiricalPrior()), nothing),
             ("a lag of three",
              CrossSectionalFactorPrior(; lambda = 1, factors = factors, lag = 3), nothing),
             ("a shrunk factor mean",
              CrossSectionalFactorPrior(; factors = factors, lambda = 0.4), nothing),
             ("a Return Forecast, lambda = 0.3 and c = 0.7",
              CrossSectionalFactorPrior(; factors = factors, lambda = 0.3, c = 0.7,
                                        rfe = CustomValueReturnForecast(; mu = alpha)),
              alpha))
    for (name, pe, a) in cases
        @testset "$name" begin
            pr = prior(pe, rd)
            o = csfp_oracle(pe, rd; alpha = a)
            rr = pr.rr
            D = rr.esigma
            @test o.Q == rr.rw
            @test isapprox(o.F, rr.csr.f; rtol = 1e-10, atol = 1e-15)
            @test isapprox(o.mut, pr.f_pr.mu; rtol = 1e-10)
            @test isapprox(o.Sf, pr.f_pr.sigma; rtol = 1e-10)
            I = findall(i -> o.amsk[end, i] &&
                             isfinite(D[i]) &&
                             all(isfinite, view(o.ZT, i, :)), eachindex(D))
            @test !isempty(setdiff(eachindex(D), I))
            mu = o.ZT[I, :] * o.mut + o.b[I]
            S = o.ZT[I, :] * o.Sf * transpose(o.ZT[I, :]) + LinearAlgebra.Diagonal(D[I])
            @test isapprox(mu, pr.mu[I]; rtol = 1e-10, nans = true)
            @test isapprox(S, pr.sigma[I, I]; rtol = 1e-10)
            # The model states the mean and the systematic covariances of every asset with
            # finite latest exposures, and a variance that is not finite reaches only the
            # diagonal (#1384). Every entry outside them is `NaN`.
            Sx = findall(i -> all(isfinite, view(o.ZT, i, :)), eachindex(D))
            @test all(i -> o.amsk[end, i], Sx)
            J = setdiff(eachindex(D), Sx)
            @test !isempty(J)
            mus = o.ZT[Sx, :] * o.mut + o.b[Sx]
            Ss = o.ZT[Sx, :] * o.Sf * transpose(o.ZT[Sx, :]) + LinearAlgebra.Diagonal(D[Sx])
            @test isapprox(mus, pr.mu[Sx]; rtol = 1e-10, nans = true)
            @test isapprox(Ss, pr.sigma[Sx, Sx]; rtol = 1e-10, nans = true)
            @test all(isnan, pr.mu[J])
            @test all(isnan, pr.sigma[J, :])
            @test all(isnan, pr.sigma[:, J])
        end
    end
    @testset "A sample factor prior states the sample moments of the factor returns" begin
        o = csfp_oracle(CrossSectionalFactorPrior(; lambda = 1, factors = factors,
                                                  pe = EmpiricalPrior()), rd)
        @test isapprox(o.muf, vec(Statistics.mean(o.F; dims = 1)); rtol = 1e-12)
        @test isapprox(o.Sf, Statistics.cov(o.F; dims = 1); rtol = 1e-12)
    end
    @testset "At lambda = 0 and c = 1 the expected return is the forecast" begin
        pe = CrossSectionalFactorPrior(; factors = factors, lambda = 0.0, c = 1.0,
                                       rfe = CustomValueReturnForecast(; mu = alpha))
        pr = prior(pe, rd)
        i = findall(PO.investable_mask(pr))
        @test !(3 in i)
        @test isapprox(pr.mu[i], alpha[i]; rtol = 1e-12)
    end
    @testset "A regression that fits an intercept is refused" begin
        # With a market factor in the design, the intercept takes a share of the common
        # return, and the moments, which read the factor returns alone, would drop it.
        pe = CrossSectionalFactorPrior(; lambda = 1, factors = factors,
                                       cre = CrossSectionalLinearRegression(;
                                                                            intercept = true))
        @test_throws ArgumentError prior(pe, rd)
    end
    @testset "Each period spends the parameters that its fit spent (#1900)" begin
        rdc = csfp_panel(; n_assets = 20, n_observations = 60, n_industries = 3,
                         seed = 1_900).rd
        mk(cre) = prior(CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors(),
                                                  min_assets = 5, cre = cre), rdc)
        pl = mk(CrossSectionalTargetRegression(; solve = DependentColumnDrop()))
        en = ElasticNet(; strength = FixedStrength(; gamma = 0.05))
        pn = mk(CrossSectionalTargetRegression(; target = en,
                                               solve = DependentColumnDrop()))
        cl, cn = pl.rr.csr, pn.rr.csr
        K = size(cl.f, 2)
        # The market column is the sum of the industry columns, so a least-squares period
        # spends K - 1 parameters, not the K columns that the count read before #1900.
        @test cl.n .- cl.edof == fill(K - 1, length(cl.n))
        # The linear member and a least-squares target spend the same.
        @test mk(CrossSectionalLinearRegression()).rr.csr.edof == cl.edof
        # The penalised fit spends less, and the prior scales the same count of its variance
        # estimator by the fraction of each fit, which `test_08j_cross_sectional_regression_sweep`
        # checks period by period against a refit.
        @test all(cn.edof .> cl.edof)
        @test pn.rr.edof ./ pl.rr.edof ≈
              fill((sum(cn.edof) / sum(cn.n)) / (sum(cl.edof) / sum(cl.n)),
                   length(pl.rr.edof))
    end
    @testset "A fit with no leverage check keeps the prior of a design with no pair to mark (#1971)" begin
        rdc = csfp_panel(; n_assets = 20, n_observations = 60, n_industries = 3,
                         seed = 1_971).rd
        mk(cre; leverage_one_mask = MaskedLeverageOne()) = prior(CrossSectionalFactorPrior(;
                                                                                           factors = csfp_factors(),
                                                                                           min_assets = 5,
                                                                                           cre = cre,
                                                                                           leverage_one_mask = leverage_one_mask),
                                                                 rdc)
        on = mk(CrossSectionalLinearRegression())
        @test !any(on.rr.csr.h1)
        # With no mark, both Leverage-One Masks read the same residuals, so the skip changes
        # no moment. The market column is the sum of the industry columns, so
        # `NormalEquationsSolve` gives every observation to the default and keeps it too.
        for cre in (CrossSectionalLinearRegression(; leverage = false),
                    CrossSectionalLinearRegression(; solve = NormalEquationsSolve(), leverage = false)),
            leverage_one_mask in (MaskedLeverageOne(), UnmaskedLeverageOne())

            off = mk(cre; leverage_one_mask = leverage_one_mask)
            @test isnothing(off.rr.csr.h1)
            @test isequal(off.mu, on.mu)
            @test isequal(off.sigma, on.sigma)
        end
    end
end

#=
Issue #828 swept `10_Base_CrossSectionalFactorPrior.jl`. Each testset below checks one closed form
that a docstring of that file states, against a loop that writes the form out. The fixtures are
small random arrays, so each check reads one helper alone.
=#
@testset "The docstrings of 10_Base_CrossSectionalFactorPrior.jl against numbers" begin
    PO = PortfolioOptimisers
    @testset "The eligibility mask, the warm-up and the investable set are their definitions" begin
        rng = StableRNG(828_101)
        nT, nN, nK = 12, 7, 3
        X = randn(rng, nT, nN)
        X[rand(rng, nT, nN) .< 0.15] .= NaN
        Ms = permutedims(randn(rng, nT, nN, nK), (2, 3, 1))
        Ms[permutedims(rand(rng, nT, nN, nK) .< 0.1, (2, 3, 1))] .= NaN
        Ms[:, 1, 1:3] .= NaN
        emsk = rand(rng, nT, nN) .< 0.8
        m = [emsk[t, i] && isfinite(X[t, i]) && all(isfinite, Ms[i, :, t])
             for t in 1:nT, i in 1:nN]
        @test PO.cross_sectional_eligible(X, Ms, emsk) == m
        nf = ["f$k" for k in 1:(nK + 2)]
        @test PO.cross_sectional_warmup(X, Ms, emsk, nf[1:nK]) ==
              findfirst(t -> any(m[t, :]), 1:nT) - 1
        @test PO.cross_sectional_warmup(X, Ms, emsk, nf[1:nK]) == 3
        # Issue #1970: an observed block that the caller holds apart reads as the history that
        # joins it, so the fit tests the two blocks with no copy. Its own generator keeps the
        # fixtures below unchanged.
        rz = StableRNG(1_970)
        Zo = permutedims(randn(rz, nT, nN, 2), (2, 3, 1))
        Zo[permutedims(rand(rz, nT, nN, 2) .< 0.1, (2, 3, 1))] .= NaN
        Zo[:, 2, 4] .= NaN
        J = cat(Ms, Zo; dims = 2)
        @test PO.cross_sectional_finite_exposures(J) ==
              [all(isfinite, J[i, :, t]) for t in 1:nT, i in 1:nN]
        @test PO.cross_sectional_eligible(X, Ms, emsk, Zo) ==
              PO.cross_sectional_eligible(X, J, emsk)
        @test PO.cross_sectional_warmup(X, Ms, emsk, nf, Zo) ==
              PO.cross_sectional_warmup(X, J, emsk, nf) >
              PO.cross_sectional_warmup(X, Ms, emsk, nf[1:nK])
        @test_throws DimensionMismatch PO.cross_sectional_eligible(X, Ms, emsk,
                                                                   Zo[:, :, 1:(end - 1)])
        amsk = rand(rng, nN) .< 0.7
        L = randn(rng, nN, nK)
        L[2, 3] = NaN
        ev = rand(rng, nN)
        ev[5] = NaN
        det = PO.determined_asset_mask(L, trues(nK))
        @test det == [all(isfinite, L[i, :]) for i in 1:nN]
        @test PO.cross_sectional_investable(amsk, ev, det) ==
              [i for i in 1:nN if amsk[i] && isfinite(ev[i]) && all(isfinite, L[i, :])]
    end
    @testset "The standardised residuals take the mean of their own observation at a gap" begin
        rng = StableRNG(828_102)
        nT, nN = 12, 7
        eps = randn(rng, nT, nN)
        eps[rand(rng, nT, nN) .< 0.2] .= NaN
        vs = rand(rng, nT, nN) .+ 0.1
        # A zero variance standardises to 0 / 0, and a row of NaN variances leaves no finite
        # entry, so the mean of that row is zero.
        vs[4, 2] = 0.0
        eps[4, 2] = 0.0
        vs[6, :] .= NaN
        amsk = rand(rng, nT, nN) .< 0.85
        z = [amsk[t, i] ? eps[t, i] / sqrt(vs[t, i]) : NaN for t in 1:nT, i in 1:nN]
        zbar = [sum(filter(isfinite, z[t, :]); init = 0.0) /
                max(count(isfinite, z[t, :]), 1) for t in 1:nT]
        # One rule covers an active pair and an inactive one (#3116).
        S = [isfinite(z[t, i]) ? z[t, i] : zbar[t] for t in 1:nT, i in 1:nN]
        rule = MeanResidualFill()
        Sm = PO.cross_sectional_standardised_residuals(eps, vs, amsk, rule)
        @test Sm ≈ S
        @test any(!, amsk) && all(isfinite, Sm)
        @test all(iszero, Sm[6, :])
        # With no fill, every cell that is not finite is `NaN`, the zero variance included,
        # and the correlation of the overlay reads that form (#1384).
        zn = [isfinite(x) ? x : NaN for x in z]
        @test isequal(PO.cross_sectional_standardised_residuals(eps, vs, amsk, nothing), zn)
        @test isnan(zn[4, 2])
        @test [PO.residual_fill_value(rule, zn, t) for t in 1:nT] ≈ zbar
        # The rule of zero moves the same cells, and no finite one.
        S0 = PO.cross_sectional_standardised_residuals(eps, vs, amsk, ZeroResidualFill())
        @test isequal(S0, [isfinite(x) ? x : 0.0 for x in z])
        @test PO.residual_fill_value(ZeroResidualFill(), zn, 1) === 0.0
    end
    @testset "The degrees of freedom charge each asset the fraction the fit leaves" begin
        rng = StableRNG(828_103)
        nT, nN, nK = 12, 7, 3
        n = rand(rng, 5:7, nT)
        cnt = PO.VarianceCount(10 .* rand(rng, nN), rand(rng, nN))
        # The fraction reads the residual count that the fit of each period records, a real
        # count for a penalised fit (#1900).
        nu = n .- nK .+ rand(rng, nT)
        csr = PO.CrossSectionalRegression(; f = randn(rng, nT, nK),
                                          eps = randn(rng, nT, nN), n = n, edof = nu)
        c = PO.cross_sectional_variance_counts(cnt, csr)
        @test c.edof ≈ (sum(nu) / sum(n)) .* cnt.n
        @test c.ediv == cnt.m
        # A fit that records no count, as one built by hand, states no degrees of freedom, as
        # a time-series block with no `edof` does.
        csr0 = PO.CrossSectionalRegression(; f = csr.f, eps = csr.eps, n = n)
        c0 = PO.cross_sectional_variance_counts(cnt, csr0)
        @test c0 isa PO.ResidualVarianceCounts
        @test isnothing(c0.edof) && c0.ediv == cnt.m
        cn = PO.cross_sectional_variance_counts(nothing, csr)
        @test isnothing(cn.edof) && isnothing(cn.ediv)
    end
    @testset "The scenarios pair the last rows of the two histories" begin
        rng = StableRNG(828_104)
        nN, nK = 9, 3
        Fs = randn(rng, 20, nK)
        S = randn(rng, 14, nN)
        L = randn(rng, nN, nK)
        ev = rand(rng, nN)
        @test PO.cross_sectional_scenarios(Fs, L, S, ev) ≈
              [dot(L[i, :], Fs[6 + s, :]) + sqrt(ev[i]) * S[s, i] for s in 1:14, i in 1:nN]
        @test PO.cross_sectional_scenarios(Fs[1:10, :], L, S, ev) ≈
              [dot(L[i, :], Fs[s, :]) + sqrt(ev[i]) * S[4 + s, i] for s in 1:10, i in 1:nN]
        # A factor prior leaves the gap of a factor that it cannot price. The gap reaches no
        # asset of zero loading on the factor, although `0 * NaN` is `NaN`, and it stays in the
        # scenario of each asset that loads on the factor (#3116).
        Lz = copy(L)
        Lz[1:4, 2] .= 0
        Fg = copy(Fs)
        Fg[8:9, 2] .= NaN
        Xg = PO.cross_sectional_scenarios(Fg, Lz, S, ev)
        Xz = PO.cross_sectional_scenarios(Fs, Lz, S, ev)
        @test Xg isa Matrix{Float64}
        # Rows 8 and 9 of the factor scenarios are rows 2 and 3 of the paired rows.
        @test isnan.(Xg) == [s in 2:3 && i > 4 for s in 1:14, i in 1:nN]
        @test Xg[:, 1:4] ≈ Xz[:, 1:4]
        @test Xg[[1; 4:14], 5:nN] ≈ Xz[[1; 4:14], 5:nN]
    end
    @testset "The split solves the weighted normal equations, and the intercept stays in ap" begin
        rng = StableRNG(828_105)
        nN, nK = 9, 3
        mu = randn(rng, nN)
        mu[2] = NaN
        L = randn(rng, nN, nK)
        L[4, 1] = NaN
        w = rand(rng, nN)
        w[7] = 0.0
        V = [i for i in 1:nN if isfinite(mu[i]) && all(isfinite, L[i, :]) && w[i] > 0]
        W = Diagonal(w[V])
        sp = PO.cross_sectional_alpha_split(CrossSectionalLinearRegression(), mu, L, w)
        @test sp.g ≈ (L[V, :]' * W * L[V, :]) \ (L[V, :]' * W * mu[V])
        @test sp.ap[V] ≈ mu[V] - L[V, :] * sp.g
        @test maximum(abs, L[V, :]' * W * sp.ap[V]) < 1e-14
        @test findall(isnan, sp.ap) == [2, 4]
        A = hcat(ones(length(V)), L[V, :])
        gb = (A' * W * A) \ (A' * W * mu[V])
        spi = PO.cross_sectional_alpha_split(CrossSectionalLinearRegression(;
                                                                            intercept = true),
                                             mu, L, w)
        @test spi.g ≈ gb[2:end]
        # `ap` is `mu - L * g`, not the residual of the fit, so its weighted mean is the
        # intercept.
        @test sum(w[V] .* spi.ap[V]) / sum(w[V]) ≈ gb[1]
        @test PO.cross_sectional_forecast_mu(0.3, [1.0, 2.0], nothing) ≈ [0.3, 0.6]
        @test PO.cross_sectional_forecast_mu(0.3, [1.0, 2.0], [10.0, -10.0]) ≈
              0.3 .* [1.0, 2.0] .+ 0.7 .* [10.0, -10.0]
        # At `lambda = 0` the blend reads no factor mean, so a factor mean that the factor
        # prior does not state reaches no entry. At any other `lambda` it does.
        @test PO.cross_sectional_forecast_mu(0.0, [1.0, NaN], [10.0, -10.0]) ==
              [10.0, -10.0]
        @test PO.cross_sectional_forecast_mu(0.0, [1.0, NaN], nothing) == [0.0, 0.0]
        mb = PO.cross_sectional_forecast_mu(0.3, [1.0, NaN], [10.0, -10.0])
        @test mb[1] ≈ 7.3
        @test isnan(mb[2])
    end
    @testset "The lift states every entry the model determines, and NaN elsewhere" begin
        rng = StableRNG(828_106)
        nN, nK = 8, 3
        L = randn(rng, nN, nK)
        # Asset 3 has a loading that is not finite, so the model states nothing of it. Asset 6
        # has finite loadings and no idiosyncratic variance, as in the warm-up of its variance.
        L[3, 2] = NaN
        A = randn(rng, nK, nK)
        Sf = A * A' + I
        muf = randn(rng, nK)
        ev = rand(rng, nN) .+ 0.1
        ev[6] = NaN
        B = randn(rng, nN, nN)
        D = B * B' + I
        D[6, :] .= NaN
        D[:, 6] .= NaN
        idx = [1, 2, 4, 5, 7, 8]
        Xs = randn(rng, 30, nN)
        mp = CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors()).mp
        Li = L[idx, :]
        Cf = cholesky(Sf).L
        for (es, Di) in ((ev, Diagonal(ev[idx])), (D, D[idx, idx]))
            lf = PO.cross_sectional_lift(nothing, mp, L, muf, Sf, es, idx, Xs)
            @test lf.mu[idx] ≈ Li * muf
            @test lf.sigma[idx, idx] ≈ Li * Sf * Li' + Di
            @test lf.chol[:, idx]' * lf.chol[:, idx] ≈ lf.sigma[idx, idx]
            @test size(lf.chol) == (nK + length(idx), nN)
            @test isnan(lf.mu[3])
            @test all(isnan, lf.sigma[3, :]) && all(isnan, lf.sigma[:, 3])
            @test all(isnan, lf.chol[:, 3])
            # Asset 6: its mean and its systematic root are finite, and its variance is not.
            # Under a diagonal block its covariances are systematic and finite; a block with
            # correlations reads its variance in each of them.
            @test lf.mu[6] ≈ dot(L[6, :], muf)
            @test isnan(lf.sigma[6, 6])
            if es isa AbstractVector
                @test lf.sigma[6, idx] ≈ Li * Sf * L[6, :]
                @test lf.sigma[idx, 6] == lf.sigma[6, idx]
            else
                @test all(isnan, lf.sigma[6, :]) && all(isnan, lf.sigma[:, 6])
            end
            @test lf.chol[1:nK, 6] ≈ transpose(Cf) * L[6, :]
            @test all(isnan, lf.chol[(nK + 1):end, 6])
            rb = PO.cross_sectional_residual_block(es, idx)
            @test rb.D ≈ Di
            @test rb.R * rb.R' ≈ Di
            @test istril(rb.R)
        end
        # `chol` factorises the factor model before `mp` processes it, so a detoning `mp`
        # moves `sigma` and leaves `chol` where it was.
        lf = PO.cross_sectional_lift(nothing, MatrixProcessing(; dt = Detone()), L, muf, Sf,
                                     ev, idx, Xs)
        @test lf.chol[:, idx]' * lf.chol[:, idx] ≈ Li * Sf * Li' + Diagonal(ev[idx])
        @test !isapprox(lf.chol[:, idx]' * lf.chol[:, idx], lf.sigma[idx, idx])
        # An asset with finite inputs that `idx` leaves out keeps a `NaN` variance, so the
        # Investable Mask of the answer is never wider than `idx`.
        idx2 = setdiff(idx, 8)
        lf = PO.cross_sectional_lift(nothing, mp, L, muf, Sf, ev, idx2, Xs)
        @test isfinite(lf.mu[8]) && isnan(lf.sigma[8, 8])
        @test findall(isfinite.(lf.mu) .& isfinite.(diag(lf.sigma))) == idx2
    end
    @testset "The Systematic Repair rule of the lift (#1576)" begin
        rng = StableRNG(828_107)
        nN, nK = 8, 3
        L = randn(rng, nN, nK)
        A = randn(rng, nK, nK)
        Sf = A * A' + I
        muf = randn(rng, nK)
        ev = rand(rng, nN) .+ 0.1
        idx = collect(1:nN)
        Xs = randn(rng, 30, nN)
        @test CrossSectionalFactorPrior(; factors = csfp_factors()).srep === nothing
        # The systematic block has rank 3 of 8, so `LinearAlgebra.isposdef` refuses it, and
        # the `:pdm` step runs the Newton repair on it.
        si = PO.support_product(L, Sf, L)
        D = PO.cross_sectional_residual_block(ev, idx).D
        @test rank(si) == nK && !isposdef(si)
        mp = MatrixProcessing()
        # `SystematicRepair` gives the lift before #1576, written out here step by step.
        old = matrix_processing!(mp, copy(si), Xs)
        old .+= D
        posdef!(mp.pdm, old)
        rep = PO.cross_sectional_lift(SystematicRepair(), mp, L, muf, Sf, ev, idx, Xs)
        @test rep.sigma == old
        # `srep = nothing` takes the symmetric part of the block under the default `mp`.
        # The product is symmetric only to rounding, and `isposdef` refuses a matrix that is
        # not exactly symmetric, so the repair of the sum would run its Newton step without
        # it. The symmetric sum is positive definite, so its repair changes nothing.
        no = PO.cross_sectional_lift(nothing, mp, L, muf, Sf, ev, idx, Xs)
        sym = (si + si') / 2
        @test !issymmetric(si) && issymmetric(sym)
        @test isposdef(sym + D)
        @test no.sigma == sym + D
        # Measured: the two rules differ by 7.8e-13 relative to the largest entry, the repair
        # of a block that is positive semidefinite to round-off.
        @test no.sigma != rep.sigma
        @test maximum(abs, no.sigma - rep.sigma) / maximum(abs, rep.sigma) < 1e-11
        @test no.mu == rep.mu && no.chol == rep.chol
        # `srep = nothing` skips the `:pdm` step alone: it equals `SystematicRepair` under
        # an `mp` whose order leaves `:pdm` out, and it still runs every other step.
        dt = MatrixProcessing(; dt = Detone(; n = 1))
        nopdm = MatrixProcessing(; dt = Detone(; n = 1), order = (:dn, :dt, :custom))
        a = PO.cross_sectional_lift(nothing, dt, L, muf, Sf, ev, idx, Xs)
        b = PO.cross_sectional_lift(SystematicRepair(), nopdm, L, muf, Sf, ev, idx, Xs)
        @test a.sigma == b.sigma
        @test a.sigma != no.sigma
        # The verb runs the steps in place, and returns the block.
        s = copy(si)
        @test PO.systematic_processing!(nothing, mp, s, Xs) === s
        @test s == sym
        s = copy(si)
        @test PO.systematic_processing!(SystematicRepair(), mp, s, Xs) === s
        @test s == matrix_processing!(mp, copy(si), Xs)
        # The default rule reads the steps of a `MatrixProcessing`, so the constructor refuses
        # another `mp` under it, where the fit would fail with a `MethodError`.
        cmp = CsfpCallerMatrixProcessing()
        @test_throws "srep = nothing runs the steps of mp one by one" CrossSectionalFactorPrior(;
                                                                                                factors = csfp_factors(),
                                                                                                mp = cmp)
        # Under `SystematicRepair` the lift still repairs the sum under the estimator that
        # `matrix_processing_posdef` gives, so the constructor refuses an `mp` that does not
        # state it, where the fit would fail with a `FieldError` (#1765).
        @test_throws "`matrix_processing_posdef` is not defined for `CsfpCallerMatrixProcessing`" CrossSectionalFactorPrior(;
                                                                                                                            factors = csfp_factors(),
                                                                                                                            mp = cmp,
                                                                                                                            srep = SystematicRepair())
        smp = CsfpPosdefMatrixProcessing()
        @test CrossSectionalFactorPrior(; factors = csfp_factors(), mp = smp,
                                        srep = SystematicRepair()).mp === smp
        @test PO.cross_sectional_lift(SystematicRepair(), smp, L, muf, Sf, ev, idx, Xs).sigma ==
              rep.sigma
        @test isnothing(PO.assert_systematic_repair(nothing, mp))
    end
    @testset "A non-investable asset carries NaN in every scenario" begin
        # Issue #1972 removed the integer case: integer data convert at the carrier.
        rd = csfp_panel(; n_assets = 40, n_observations = 80, n_industries = 3,
                        seed = 828_002).rd
        rdf = ReturnsResult(; nx = rd.nx,
                            X = map(x -> isfinite(x) ? round(100 * x) : 0.0, rd.X),
                            pnl = rd.pnl)
        pe = CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors(),
                                       min_assets = 5)
        pflt = prior(pe, rdf)
        # A non-investable asset carries NaN in every scenario, as it does on the diagonal of
        # sigma: its latest exposures or its latest idiosyncratic variance are NaN.
        j = setdiff(eachindex(pflt.mu), csfp_investable(pflt))
        @test !isempty(j)
        @test all(isnan, pflt.X[:, j])
    end
end

@testset "The executor changes no number and no refusal (#1407)" begin
    PO = PortfolioOptimisers
    # `basesize = 1` gives every entry a task of its own, so a suite at one thread still takes
    # the threaded path, with its tasks and the errors they wrap.
    tex = PO.FLoops.ThreadedEx(; basesize = 1)
    sex = PO.FLoops.SequentialEx()
    # The error a call raises, or `nothing`, so two refusals compare by type and by message.
    function csfp_error(f)
        try
            f()
            return nothing
        catch e
            return e
        end
    end
    rng = StableRNG(1407)
    Z = permutedims(randn(rng, 30, 20, 3), (2, 3, 1))
    X = randn(rng, 30, 20)
    W = rand(rng, 30, 20)
    # A pair with a non-finite entry must carry a zero weight, or the design check refuses it.
    X[3, 4] = NaN
    Z[6, 2, 5] = NaN
    W[3, 4] = 0.0
    W[5, 6] = 0.0
    @testset "Both regressions fit every observation alike" begin
        for mk in (ex -> CrossSectionalLinearRegression(; ex = ex),
                   ex -> CrossSectionalLinearRegression(; intercept = true, ex = ex),
                   ex -> CrossSectionalTargetRegression(; ex = ex),
                   ex -> CrossSectionalTargetRegression(; intercept = true, ex = ex))
            a = cross_sectional_regression(mk(tex), Z, X, W)
            b = cross_sectional_regression(mk(sex), Z, X, W)
            @test isequal(a.f, b.f)
            @test isequal(a.eps, b.eps)
            @test a.n == b.n
            @test isequal(a.b, b.b)
            @test a.h1 == b.h1
            @test isa(a.h1, BitMatrix)
        end
    end
    @testset "A refusal is the one of the first observation that fails, unwrapped" begin
        # Observations 7 and 12 carry two equal columns, so the refusal names observation 7.
        Zd = copy(Z)
        Zd[:, 3, 7] = Zd[:, 2, 7]
        Zd[:, 3, 12] = Zd[:, 2, 12]
        mk(ex) = CrossSectionalLinearRegression(; solve = RankDeficiencyRefusal(), ex = ex)
        et = csfp_error(() -> cross_sectional_regression(mk(tex), Zd, X, W))
        es = csfp_error(() -> cross_sectional_regression(mk(sex), Zd, X, W))
        @test isa(et, ArgumentError)
        @test isa(es, ArgumentError)
        @test sprint(showerror, et) == sprint(showerror, es)
        @test occursin("7", sprint(showerror, et))
    end
    rd = csfp_panel(; n_assets = 40, n_observations = 120, n_industries = 3).rd
    # The style composites read the benchmark weights, which the prior writes onto the panel
    # before it builds the exposure history.
    mcap = PO.panel_field_values(rd, "market_cap")
    msk = isfinite.(rd.X) .& rd.pnl.emsk
    PO.cross_sectional_cap_finite!(msk, mcap)
    rdb = PO.cross_sectional_benchmark_returns(rd, "benchmark_weights",
                                               PO.cross_sectional_cap_weights(1.0, mcap,
                                                                              msk))
    function csfp_executor_prior(ex)
        cre = CrossSectionalLinearRegression(; ex = ex)
        ds = DescriptorScores(; descriptors = [LogMarketCap(), BookToPrice()],
                              neutralise = "industry", cre = cre, ex = ex)
        # The derived member reads the size exposure, so the fit takes two layers.
        factors = [csfp_factors();
                   "size2" => DerivedExposure(; source = "size", f = x -> abs2.(x))]
        return CrossSectionalFactorPrior(; lambda = 1, factors = factors, cre = cre,
                                         min_assets = 5,
                                         rfe = FixedWeightedReturnForecast(; scores = ds,
                                                                           scale = 0.02),
                                         ex = ex)
    end
    @testset "The Descriptor scores are the same" begin
        pr = prior(csfp_executor_prior(sex), rd)
        ds(ex) = csfp_executor_prior(ex).rfe.scores
        a = descriptor_scores(ds(tex), rd, pr.rr)
        b = descriptor_scores(ds(sex), rd, pr.rr)
        @test isequal(a.S, b.S)
        @test a.rows == b.rows
    end
    @testset "The exposure history takes its layers alike, and refuses alike" begin
        f = csfp_executor_prior(sex).factors
        a = PO.cross_sectional_exposure_history(f, rdb, tex)
        b = PO.cross_sectional_exposure_history(f, rdb, sex)
        @test isequal(a.Ms, b.Ms)
        # Two members of the first layer fail, and the refusal is that of the first of them.
        g = [f;
             "bad1" => CompositeExposure(; descriptors = [Passthrough(; field = "nope1")]);
             "bad2" => CompositeExposure(; descriptors = [Passthrough(; field = "nope2")])]
        et = csfp_error(() -> PO.cross_sectional_exposure_history(g, rdb, tex))
        es = csfp_error(() -> PO.cross_sectional_exposure_history(g, rdb, sex))
        @test !isnothing(es)
        @test typeof(et) == typeof(es)
        @test sprint(showerror, et) == sprint(showerror, es)
        @test occursin("nope1", sprint(showerror, et))
    end
    @testset "The whole prior is the same" begin
        a = prior(csfp_executor_prior(tex), rd)
        b = prior(csfp_executor_prior(sex), rd)
        @test isequal(a.mu, b.mu)
        @test isequal(a.sigma, b.sigma)
        @test isequal(a.X, b.X)
        @test isequal(a.rr.Ms, b.rr.Ms)
        @test isequal(a.rr.csr.f, b.rr.csr.f)
        @test isequal(a.rr.forecast.hist, b.rr.forecast.hist)
        @test !iszero(a.rr.b)
    end
end

# A prior that counts its fits, so a test reads how many times a refit fits it.
struct CsfpFitCountPrior{T} <: PortfolioOptimisers.AbstractLowOrderPriorEstimator_Asset
    pe::T
    n::Base.RefValue{Int}
end
function PortfolioOptimisers.prior(pe::CsfpFitCountPrior, X::PortfolioOptimisers.MatNum,
                                   args...; dims::Int = 1, kwargs...)
    pe.n[] += 1
    return prior(pe.pe, X; dims = dims, kwargs...)
end
function PortfolioOptimisers.factory(pe::CsfpFitCountPrior, w)
    return CsfpFitCountPrior(PortfolioOptimisers.factory(pe.pe, w), pe.n)
end
PortfolioOptimisers.keeps_observations(::CsfpFitCountPrior) = true

#=
An entropy pooling prior holds the model of the prior it wraps, so its refit under the posterior
weights reads the regression, the scenarios and the Return Forecast of the fit that the views
read (ADR 0205). A fit with `cache_reg = true` stores what the refit needs on its block, and the
refit reads it from the result of that fit, so it runs no regression (#1751, ADR 0219).
=#
@testset "The refit under new scenario weights reads the cache of the fit (#1751)" begin
    PO = PortfolioOptimisers
    rd = csfp_panel(; n_assets = 20, n_observations = 60, n_industries = 3, seed = 782_001,
                    late_listing_proba = 0.0, delisting_proba = 0.0, missing_ratio = 0.0).rd
    rfe = FixedWeightedReturnForecast(;
                                      scores = DescriptorScores(;
                                                                descriptors = [Passthrough(;
                                                                                           field = "eps_ntm")],
                                                                outlier = nothing,
                                                                scoring = nothing),
                                      scale = 0.02)
    pes = (CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors(),
                                     min_assets = 5),
           CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors(), min_assets = 5,
                                     families = ["industry" => nothing]),
           CrossSectionalFactorPrior(; factors = csfp_factors(), min_assets = 5, rfe = rfe,
                                     lambda = PrecisionBlend(;
                                                             err = ForecastHistoryError()),
                                     c = ForecastCalibrationSlope(;
                                                                  warmup = ThresholdWarmup(;
                                                                                           min_obs = 2))))
    kw = (; ne = rd.ne, E = rd.E)
    for pe in pes
        pr = prior(pe, rd)
        prc = prior(pe, rd; cache_reg = true)
        # A plain fit stores no Return Forecast history, and the cache changes no number. The
        # block holds the active mask and the live factors of every fit.
        @test pr.rr.amr == prc.rr.amr
        @test isnothing(pr.rr.hist)
        @test pr.rr.csr.lv == prc.rr.csr.lv == trues(size(pr.rr.csr.f, 2))
        @test size(prc.rr.amr) == size(prc.rr.rw)
        @test isnothing(prc.rr.hist) == isnothing(pe.rfe)
        # An asset that the model does not determine is `NaN`, so the checks read `isequal`.
        @test isequal(prc.mu, pr.mu)
        @test isequal(prc.sigma, pr.sigma)
        @test isequal(prc.X, pr.X)
        # So the block of a plain fit serves a prior whose slots do not read that history.
        @test PO.cross_sectional_cached_block(pe, pr, rd.X) ===
              (isnothing(pe.rfe) ? pr.rr : nothing)
        @test isnothing(PO.cross_sectional_cached_block(pe, nothing, rd.X))
        @test PO.cross_sectional_cached_block(pe, prc, rd.X) === prc.rr
        # A cache of another asset universe is not read.
        @test isnothing(PO.cross_sectional_cached_block(pe, prc, rd.X[:, 1:5]))
        T = size(prc.X, 1)
        w = StatsBase.aweights(LinearAlgebra.normalize(rand(StableRNG(3), T) .+ 0.5, 1))
        full = PO.scenario_prior(pe, w, nothing, rd.X, nothing, rd.pnl; kw...)
        cached = PO.scenario_prior(pe, w, prc, rd.X, nothing, rd.pnl; kw...)
        for k in (:X, :o_X, :mu, :sigma, :w)
            @test isequal(getproperty(cached, k), getproperty(full, k))
        end
        @test isequal(cached.f_pr.mu, full.f_pr.mu)
        @test isequal(cached.f_pr.sigma, full.f_pr.sigma)
        @test isequal(cached.rr.b, full.rr.b)
        @test isequal(cached.rr.lambda, full.rr.lambda)
        @test isequal(cached.rr.c, full.rr.c)
        # The refit keeps the cache, so a later stage reads it too.
        @test PO.cross_sectional_cached_block(pe, cached, rd.X) === cached.rr
        # The cached refit runs no regression stage, so the full refit allocates about one
        # stage more than it. A ratio of the two refits fails each time the stage gets cheaper
        # (#1973), and this difference does not.
        f_full() = PO.scenario_prior(pe, w, nothing, rd.X, nothing, rd.pnl; kw...)
        f_cached() = PO.scenario_prior(pe, w, prc, rd.X, nothing, rd.pnl; kw...)
        f_stage() = PO.cross_sectional_regression_stage(pe, rd.X, nothing, rd.pnl; kw...)
        f_full()
        f_cached()
        f_stage()
        @test @allocated(f_full()) - @allocated(f_cached()) > @allocated(f_stage()) / 2
        # The estimator of the refit reads the same factor returns from the cache.
        a = PO.scenario_factory(pe, w, nothing, rd.X, nothing, rd.pnl; kw...)
        b = PO.scenario_factory(pe, w, prc, rd.X, nothing, rd.pnl; kw...)
        @test isequal(prior(a, rd).mu, prior(b, rd).mu)
    end
    # The entropy pooling prior fits its prior with the cache, and every refit reads it, so
    # the result is the one of the full refit.
    pe = first(pes)
    sets = UniverseSets(; dict = Dict("nx" => rd.nx))
    views = LinearConstraintEstimator(; val = "$(rd.nx[1]) == 0.002")
    s2 = prior(pe, rd).sigma[2, 2]
    sv = LinearConstraintEstimator(; val = "$(rd.nx[2]) == $(1.2 * s2)")
    for ep in
        (EntropyPoolingPrior(; pe = pe, sets = sets, mu_views = views, sigma_views = sv),
         MeucciEntropyPoolingPrior(; pe = pe, sets = sets, mu_views = views))
        pw = prior(ep, rd)
        @test !isnothing(pw.rr.amr)
        @test isapprox(LinearAlgebra.dot(pw.w, pw.X[:, 1]), 0.002; rtol = 1e-5)
    end
    # A caller's prior probabilities are put on the rows of the factor returns with the
    # exposure stage alone, and give the estimator of the regression stage.
    T = size(prior(pe, rd).X, 1)
    w0 = StatsBase.pweights(fill(inv(T), T))
    q = PO.prior_probability_factory(pe, w0, rd.X, nothing, rd.pnl; kw...)
    s, _, _ = PO.cross_sectional_factor_scenarios(pe, rd.X, nothing, rd.pnl; kw...)
    n = size(s.f, 1)
    @test n == T
    ref = PO.rebuild_struct(PO.factory(pe, PO.scenario_weights(w0, n)),
                            (; pe = PO.factory(pe.pe, PO.scenario_weights(w0, n))))
    @test isequal(prior(q, rd).mu, prior(ref, rd).mu)
    stage() = PO.cross_sectional_regression_stage(pe, rd.X, nothing, rd.pnl; kw...)
    ppf() = PO.prior_probability_factory(pe, w0, rd.X, nothing, rd.pnl; kw...)
    stage()
    ppf()
    @test @allocated(ppf()) < @allocated(stage())
    # A pool in the factor slot stores its cache on the factor prior of the result, and the
    # refit reads it from `f_pr`, so the opinions run once, for the fit alone.
    nfit = Ref(0)
    pool = OpinionPoolingPrior(;
                               pes = [EntropyPoolingPrior(;
                                                          pe = CsfpFitCountPrior(EmpiricalPrior(),
                                                                                 nfit))])
    pp = CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors(), min_assets = 5,
                                   pe = pool)
    @test isnothing(prior(pp, rd).f_pr.pc)
    @test !isnothing(prior(pp, rd; cache_reg = true).f_pr.pc)
    nfit[] = 0
    pw = prior(EntropyPoolingPrior(; pe = pp, sets = sets, mu_views = views), rd)
    @test nfit[] == 1
    @test isapprox(LinearAlgebra.dot(pw.w, pw.X[:, 1]), 0.002; rtol = 1e-5)
    # The refit keeps the cache on its factor prior, so the refit of an entropy pooling prior
    # around a nested one pools no opinion either.
    @test !isnothing(pw.f_pr.pc)
    nfit[] = 0
    inner = EntropyPoolingPrior(; pe = pp, sets = sets, mu_views = views)
    outer = LinearConstraintEstimator(; val = "$(rd.nx[1]) == 0.0021")
    pn = prior(EntropyPoolingPrior(; pe = inner, sets = sets, mu_views = outer), rd)
    @test nfit[] == 1
    @test isapprox(LinearAlgebra.dot(pn.w, pn.X[:, 1]), 0.0021; rtol = 1e-5)
end

@testset "The exposure history shares one backing with the observed exposures (#1973)" begin
    PO = PortfolioOptimisers
    Zo = permutedims(rand(StableRNG(197_301), 4, 3, 2), (2, 3, 1))
    h = PO.cross_sectional_history_backing(Float64, 4, 3, 5, Zo)
    @test h.Ms isa SubArray && h.Zo isa SubArray
    @test parent(h.Ms) === parent(h.Zo)
    @test size(h.Ms) == (3, 5, 4)
    @test h.Zo == Zo
    # The batch fit joins the rows it fitted, and the join of two views of the backing is a
    # view of it, with no copy.
    J = PO.cross_sectional_joined_exposures(view(h.Ms, :, :, 2:4), view(h.Zo, :, :, 2:4))
    @test parent(J) === parent(h.Ms)
    @test size(J) == (3, 7, 3)
    # A backing holds one element type, so observed exposures of another type keep their own
    # array, and the history keeps the type of its returns.
    Zf = Float32.(Zo)
    hf = PO.cross_sectional_history_backing(Float64, 4, 3, 5, Zf)
    @test hf.Ms isa Array{Float64, 3}
    @test hf.Zo === Zf
    # Two views of different arrays, and two arrays, join by a copy.
    Jv = PO.cross_sectional_joined_exposures(view(hf.Ms, :, :, 2:4), view(Zf, :, :, 2:4))
    @test !isa(Jv, SubArray)
    @test isequal(Jv, cat(hf.Ms[:, :, 2:4], Zf[:, :, 2:4]; dims = 2))
    @test isequal(PO.cross_sectional_joined_exposures(hf.Ms, Zf), cat(hf.Ms, Zf; dims = 2))
    h0 = PO.cross_sectional_history_backing(Float64, 4, 3, 5, nothing)
    @test h0.Ms isa Array{Float64, 3} && size(h0.Ms) == (3, 5, 4)
    @test isnothing(h0.Zo)
    @test_throws DimensionMismatch PO.cross_sectional_history_backing(Float64, 5, 3, 5, Zo)
    @test_throws DimensionMismatch PO.cross_sectional_history_backing(Float64, 4, 2, 5, Zf)
    # Weights of any other kind divide by their sum as analytic weights.
    w = PO.cross_sectional_scenario_weights(StatsBase.fweights([1, 2, 1]))
    @test w isa StatsBase.AnalyticWeights
    @test w ≈ [0.25, 0.5, 0.25]
end

@testset "the coverage error names an observed factor only where its return is NaN" begin
    PO = PortfolioOptimisers
    cb = PO.ObservedBlock([0.1 NaN; 0.2 0.3], nothing, nothing, ["mkt", "fx"], nothing)
    @test PO.cross_sectional_observed_gap(cb, 2) == ""
    @test occursin("[\"fx\"]", PO.cross_sectional_observed_gap(cb, 1))
    @test PO.cross_sectional_observed_gap(nothing, 1) == ""
end

@testset "The refit keeps the cache of a pool in the factor slot (#2097)" begin
    PO = PortfolioOptimisers
    fm(pc) = PO.FactorPriorMoments(zeros(2, 1), zeros(1), zeros(1, 1), nothing, nothing,
                                   nothing, (nothing, nothing), nothing, nothing, pc,
                                   nothing, nothing)
    # A factor prior that carries a cache keeps it, and the record passes through unchanged.
    kept = fm((; tag = 1))
    @test PO.cross_sectional_kept_cache(kept, nothing) === kept
    # A factor prior with no cache takes the one of the fit that the views read, through
    # `rebuild_struct`, and keeps every other field.
    none = fm(nothing)
    @test isnothing(PO.cross_sectional_kept_cache(none, nothing).pc)
    pf = PO.forward_prior(prior(EmpiricalPrior(), [0.01 0.02; -0.01 0.0; 0.02 -0.01]);
                          pc = (; X = nothing, w = fill(1 / 3, 3), pe = nothing))
    got = PO.cross_sectional_kept_cache(none, pf)
    @test got isa PO.FactorPriorMoments
    @test got.pc === pf.pc
    @test got.X === none.X && got.sigma === none.sigma
end

@testset "A ce whose centre or weights partial_fit! refuses does not fold in the carry (#2658)" begin
    PO = PortfolioOptimisers
    rd = csfp_panel(; n_assets = 40, n_observations = 200, late_listing_proba = 0,
                    delisting_proba = 0, missing_ratio = 0, seed = 1).rd
    for ce in (Covariance(; me = RobustExpectedReturns()),
               Covariance(; me = MedianExpectedReturns()))
        @test !PO.supports_partial_fit(ce)
        pe = CrossSectionalFactorPrior(; lambda = 1, factors = csfp_factors(),
                                       min_assets = 5,
                                       ce = ThresholdedCovariance(; ce = ce, t = 0.5))
        batch = prior(pe, rd)
        folded = prior(partial_fit!(pe, rd))
        @test isapprox(folded.sigma, batch.sigma; rtol = 1e-9)
    end
    @test PO.supports_partial_fit(Covariance())
end

@testset "A ce with a fixed w keeps its rows on the carry fold, which equals the batch fit (#2669)" begin
    PO = PortfolioOptimisers
    rd = csfp_panel(; n_assets = 40, n_observations = 200, late_listing_proba = 0,
                    delisting_proba = 0, missing_ratio = 0, seed = 1).rd
    kw = (; lambda = 1, factors = csfp_factors(), min_assets = 5)
    thr(ce) = ThresholdedCovariance(; ce = ce, t = 0.5)
    pr0 = with_logger(NullLogger()) do
        return prior(CrossSectionalFactorPrior(; kw..., ce = thr(Covariance())), rd)
    end
    # One weight for each fitted row, unequal, so the weights move the correlation.
    w = aweights(collect(range(0.5, 1.5; length = size(pr0.X, 1))))
    ce = Covariance(; ce = GeneralCovariance(; w = w))
    @test !PO.supports_partial_fit(ce)
    pe = CrossSectionalFactorPrior(; kw..., ce = thr(ce))
    batch, one, two = with_logger(NullLogger()) do
        st = partial_fit!(pe, PO.port_opt_view(rd, 1:120, :))
        st = partial_fit!(st, PO.port_opt_view(rd, 121:200, :))
        return prior(pe, rd), prior(partial_fit!(pe, rd)), prior(st)
    end
    @test !isapprox(batch.sigma, pr0.sigma; rtol = 1e-9)
    @test isequal(one.sigma, batch.sigma) && isequal(one.mu, batch.mu)
    @test isequal(two.sigma, batch.sigma)
    # The Carry Rule `FoldOnly` names the `ce` that does not fold at the constructor.
    err = try
        CrossSectionalFactorPrior(; kw..., ce = thr(ce), carry = FoldOnly())
        nothing
    catch e
        e
    end
    @test isa(err, ArgumentError) && occursin("`ce` (ThresholdedCovariance)", err.msg)
    @test isa(CrossSectionalFactorPrior(; kw..., ce = thr(Covariance()),
                                        carry = FoldOnly()), CrossSectionalFactorPrior)
    # A variance estimator `ve` with a fixed `w` does not fold either, so each step fits it over
    # every idiosyncratic return, as the batch fit does, and `FoldOnly` names it.
    ve = SimpleVariance(; w = w)
    @test !PO.supports_partial_fit(ve)
    pv = CrossSectionalFactorPrior(; kw..., ve = ve)
    vb, vf = with_logger(NullLogger()) do
        return prior(pv, rd), prior(partial_fit!(pv, rd))
    end
    @test isequal(vf.sigma, vb.sigma)
    @test_throws "`ve` (SimpleVariance)" CrossSectionalFactorPrior(; kw..., ve = ve,
                                                                   carry = FoldOnly())
end

@testset "An asset that was alone in its industry has a weight of its true residuals (#3165)" begin
    PO = PortfolioOptimisers
    # The weights, the residuals and the variances below come from a weighted fit, an expanding
    # sample variance and a blend that this testset writes itself. Asset 1 is alone in "A" from
    # the first row. Asset 2 is alone in "B" at rows 101 to 220. A sibling joins each of the two
    # at row 221. Row `t` of the fit reads the exposures of row `t` and the returns of `t + 1`.
    T, n, back = 400, 40, 221
    rng = StableRNG(1)
    lvl = repeat(permutedims([a == 1 ? "A" : a == 2 ? "B" : isodd(a) ? "C" : "D"
                              for a in 1:n]), T)
    lvl[1:100, 4] .= "B"
    lvl[back:T, 3] .= "A"
    lvl[back:T, 4] .= "B"
    X = 0.01 .* randn(rng, T, n)
    s1 = randn(rng, T, n)
    mcap = exp.(20 .+ 0.5 .* randn(rng, 1, n))
    function data(l)
        return ReturnsResult(; nx = ["a$a" for a in 1:n], X = X,
                             pnl = asset_panel([NumericPanelInput(; name = "market_cap",
                                                                  vals = repeat(mcap, T)),
                                                NumericPanelInput(; name = "s1", vals = s1),
                                                CategoricalPanelInput(; name = "industry",
                                                                      vals = l)]))
    end
    rd = data(lvl)
    style = CompositeExposure(; descriptors = [Passthrough(; field = "s1")],
                              outlier = nothing, scoring = nothing)
    fc = ["market" => ConstantExposure(), "s1" => style,
          "industry" => OneHotExposure(; field = "industry", family = "industry")]
    function est(wa, ve; kw...)
        return CrossSectionalFactorPrior(; min_assets = 5, wa = wa, ve = ve, factors = fc,
                                         families = ["industry" => nothing], kw...)
    end
    function blend(lambda, fill = CapitalisationInverseVarianceFill())
        return BlendedInverseVarianceWeights(; lambda = lambda,
                                             inverse_variance_fill = fill)
    end
    m = T - 1
    lone = falses(m, n)
    lone[1:(back - 1), 1] .= true
    lone[101:(back - 1), 2] .= true
    # The residuals and the return of the style of a weighted fit with the weights of `W`.
    function fit(W)
        E, f = similar(X, m, n), zeros(m)
        for t in 1:m
            D = hcat(s1[t, :], [lvl[t, j] == l for j in 1:n, l in ("A", "B", "C", "D")])
            r = sqrt.(W[t, :])
            b = (r .* D) \ (r .* X[t + 1, :])
            E[t, :] = X[t + 1, :] .- D * b
            f[t] = b[1]
        end
        return ifelse.(lone, 0.0, E), f
    end
    # The sample variance of the entries of each column up to a row, with no answer below two.
    function expanding(E)
        return [(u = filter(isfinite, E[1:t, i]); length(u) < 2 ? NaN : var(u))
                for t in 1:m, i in 1:n]
    end
    # The weights of the second pass: a lone asset takes its capitalisation share, and so does an
    # asset with no variance when `whole` is true. The others share the rest by the blend, where
    # an asset with no variance has no inverse variance part.
    function weights(g, V, lambda, whole)
        W = zeros(m, n)
        for t in 1:m
            v = t == 1 ? fill(NaN, n) : V[t - 1, :]
            mark = lone[t, :] .| (whole .& isnan.(v))
            iv = [i for i in 1:n if !mark[i] && !isnan(v[i])]
            W[t, :] = g
            if !isempty(iv)
                o = .!mark
                u = inv.(v[iv])
                u = clamp.(u, quantile(u, 0.025), quantile(u, 0.975))
                u = min.(u, 20 * median(u))
                x = zeros(n)
                x[iv] = u ./ sum(u) .* sum(g[o])
                W[t, o] = lambda .* x[o] .+ (1 - lambda) .* g[o]
            end
        end
        return W
    end
    share(W) = W ./ sum(W; dims = 2)
    g = vec(sqrt.(mcap) ./ sum(sqrt.(mcap)))
    sv = SimpleVariance(; cvg = CoveragePolicy())
    gap(E) = ifelse.(lone, NaN, E)
    E1, _ = fit(repeat(transpose(g), m))
    fills = (CapitalisationInverseVarianceFill(), ZeroInverseVarianceFill())
    for lambda in (0.5, 1.0), (whole, fill) in zip((true, false), fills)
        W = weights(g, expanding(gap(E1)), lambda, whole)
        # Asset 1 has its first true residual at row 221, so it has no variance at row 222.
        @test W[back:(back + 1), 1] ≈ (whole ? 1 : 1 - lambda) .* g[[1, 1]]
        E2, f = fit(W)
        for rule in (UnmaskedLeverageOne(), MaskedLeverageOne())
            rr = prior(est(blend(lambda, fill), sv; variance_leverage_one_mask = rule), rd).rr
            @test isapprox(share(rr.rw), W; rtol = 1e-8)
            @test isapprox(rr.csr.f[:, 2], f; rtol = 1e-8)
            # At `lambda = 1` the zero rule leaves asset 1 out of the fit while it has no
            # variance, so its sibling is alone in the second pass there.
            alone = copy(lone)
            alone[back:(back + 1), 3] .= iszero(W[back, 1])
            @test rr.csr.h1 == alone
            if alone != lone
                continue
            end
            V = expanding(isa(rule, MaskedLeverageOne) ? gap(E2) : E2)
            @test isnan.(rr.vs) == isnan.(V)
            @test isapprox(filter(!isnan, rr.vs), filter(!isnan, V); rtol = 1e-7)
        end
    end
    # The default variance needs more true residuals, so asset 1 keeps its share for longer.
    # The variance of asset 2 rests on the residuals before row 101.
    dflt = RegimeAdjustedExpWeightedVariance(; centring = PreCentred())
    for lambda in (0.5, 1.0)
        rr = prior(est(blend(lambda), dflt), rd).rr
        W = share(rr.rw)
        @test W[[back, back + 1, back + 20], 1] ≈ fill(g[1], 3) rtol = 1e-10
        @test W[1:back, 1] ≈ fill(g[1], back) rtol = 1e-10
        # The variance needs 40 residuals, so it arrives at the row 40 after the listing. The
        # step at `lambda = 1` is twice that at 0.5. The two rules agree from there.
        Z = share(prior(est(blend(lambda, ZeroInverseVarianceFill()), dflt), rd).rr.rw)
        @test Z[1:(back - 1), 1] ≈ fill(g[1], back - 1) rtol = 1e-10
        @test Z[back:(back + 39), 1] ≈ fill((1 - lambda) * g[1], 40) atol = 1e-12
        @test W[back:(back + 39), 1] ≈ fill(g[1], 40) rtol = 1e-10
        @test !isapprox(W[back + 40, 1], g[1]; rtol = 1e-3)
        @test Z[(back + 40):m, :] ≈ W[(back + 40):m, :] rtol = 1e-12
        @test all(<(2 * g[2]), W[back:(back + 40), 2])
        # The variance that the prior reports reads the zeros by default, and is too small.
        gp = prior(est(blend(lambda), dflt;
                       variance_leverage_one_mask = MaskedLeverageOne()), rd).rr
        @test gp.rw == rr.rw && gp.csr.f == rr.csr.f
        @test gp.vs[back + 1, 2] > 4 * rr.vs[back + 1, 2]
        @test iszero(rr.vs[back - 1, 1]) && isnan(gp.vs[back - 1, 1])
        # The readers leave out each default variance of a lone asset, and keep the others.
        @test isnan(PO.forecast_idiosyncratic_variances(rr)[back - 1, 2])
        @test PO.forecast_idiosyncratic_variances(gp) === gp.vs
    end
    # An asset with no true residual has no variance under the gap rule, so it is not
    # investable. It is after its variance has enough of them.
    early = PO.port_opt_view(rd, 1:back, :)
    for (rule, held) in ((UnmaskedLeverageOne(), true), (MaskedLeverageOne(), false))
        pe = est(MarketCapWeights(), sv; variance_leverage_one_mask = rule)
        @test isfinite(prior(pe, early).sigma[1, 1]) == held
        @test isfinite(prior(pe, rd).sigma[1, 1])
        @test all(isfinite, diag(prior(pe, early).sigma)[2:n])
    end
    # A plain estimator reads no gap. The refusal needs a lone asset and a series with a gap.
    plain = SimpleVariance()
    msg = "asset 1 is alone in a level of a factor at observation 1"
    @test_throws PO.IsNonFiniteError prior(est(blend(0.5), plain), rd)
    @test_throws msg prior(est(blend(0.5), plain), rd)
    @test_throws msg partial_fit!(est(blend(0.5), plain), rd)
    @test_throws msg prior(est(MarketCapWeights(), plain;
                               variance_leverage_one_mask = MaskedLeverageOne()), rd)
    @test isa(prior(est(MarketCapWeights(), plain), rd), LowOrderPrior)
    # The refusal of a step names the observation of the whole fit, as that of the batch does.
    # Asset 1 loses its sibling at row 101, which is a row of the second step.
    full = copy(lvl)
    full[:, 3] .= "A"
    full[:, 4] .= "B"
    late = copy(full)
    late[101:T, 3] .= "C"
    ld = data(late)
    msg = "asset 1 is alone in a level of a factor at observation 101 of the fit"
    for pe in (est(blend(0.5), plain),
               est(MarketCapWeights(), plain; variance_leverage_one_mask = MaskedLeverageOne()))
        @test_throws msg prior(pe, ld)
        st = partial_fit!(pe, PO.port_opt_view(ld, 1:90, :))
        @test_throws msg partial_fit!(st, PO.port_opt_view(ld, 91:110, :))
    end
    # A rule that writes no gap gives the residuals themselves, and the check reads none of
    # them. A scan of the marked pairs finds the entry that is not finite here, and raises.
    E = randn(rng, 3, 2)
    E[2, 1] = NaN
    for (rule, h1) in
        ((MaskedLeverageOne(), falses(3, 2)), (UnmaskedLeverageOne(), trues(3, 2)),
         (MaskedLeverageOne(), nothing))
        @test PO.leverage_one_variance_residuals(rule, plain, h1, E, 0) === E
    end
    # With no lone asset the rule changes nothing.
    a, b = (prior(est(blend(0.5), plain; variance_leverage_one_mask = rule), data(full))
            for rule in (UnmaskedLeverageOne(), MaskedLeverageOne()))
    @test !any(a.rr.csr.h1)
    # The variance of one residual is `NaN`, so the first row needs `isequal`.
    @test a.sigma == b.sigma && isequal(a.rr.vs, b.rr.vs) && a.rr.rw == b.rr.rw
end

@testset "A window of indices that reads a lone asset alone gives no weight and no error (#3166)" begin
    PO = PortfolioOptimisers
    T, n = 120, 12
    rng = StableRNG(3121)
    lvl = repeat(permutedims([a == 1 ? "A" : (a <= 3 ? "B" : "C") for a in 1:n]), T)
    lvl[61:T, 3] .= "A"
    X = 0.01 .* randn(rng, T, n)
    mcap = repeat(exp.(20 .+ randn(rng, 1, n)), T)
    rd = ReturnsResult(; nx = ["a$a" for a in 1:n], X = X,
                       pnl = asset_panel([NumericPanelInput(; name = "market_cap",
                                                            vals = mcap),
                                          CategoricalPanelInput(; name = "industry",
                                                                vals = lvl)]))
    g = sqrt(mcap[1, 1]) / sum(sqrt, mcap[1, :])
    sv = SimpleVariance(; cvg = CoveragePolicy())
    for lambda in (0.5, 1.0), rule in (UnmaskedLeverageOne(), MaskedLeverageOne())
        pe = CrossSectionalFactorPrior(; min_assets = 5, families = ["industry" => nothing],
                                       wa = BlendedInverseVarianceWeights(;
                                                                          lambda = lambda),
                                       ve = WindowedVariance(; ve = sv,
                                                             window = collect(1:50)),
                                       variance_leverage_one_mask = rule,
                                       factors = ["market" => ConstantExposure(),
                                                  "industry" =>
                                                      OneHotExposure(; field = "industry",
                                                                     family = "industry")])
        rr = prior(pe, rd).rr
        for t in (60, 61, 62, 100)
            @test rr.rw[t, 1] / sum(rr.rw[t, :]) ≈ g rtol = 1e-10
        end
        # Under the zero rule the asset has the share `1 - lambda` from the row of its sibling.
        zero_fill = BlendedInverseVarianceWeights(; lambda = lambda,
                                                  inverse_variance_fill = ZeroInverseVarianceFill())
        zw = prior(PO.rebuild_struct(pe, (; wa = zero_fill)), rd).rr.rw
        zw = zw[:, 1] ./ vec(sum(zw; dims = 2))
        @test zw[60] ≈ g rtol = 1e-10
        @test zw[[61, 62, 100]] ≈ fill((1 - lambda) * g, 3) atol = 1e-12
        # The zero of the default is no variance of the asset, so each reader leaves it out.
        @test isequal(rr.vs[100, 1], isa(rule, MaskedLeverageOne) ? NaN : 0.0)
        v = PO.forecast_idiosyncratic_variances(rr)
        # Asset 2 is alone in "B" from row 61, so the default leaves it out too.
        @test all(isnan, v[:, 1]) && all(isfinite, v[60:end, 3:n])
        @test isnan(v[100, 2]) == isa(rule, UnmaskedLeverageOne)
        @test all(isnan, PO.idio_diagnostic_data(rr)[2][:, 1])
        @test something(PO.leverage_one_assets(rr), falses(n))[1] ==
              isa(rule, UnmaskedLeverageOne)
    end
end
