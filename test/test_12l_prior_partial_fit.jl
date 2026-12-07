#=
The online step of the prior family, issue #968, against the decision of #704 and ADR 0136.

The distinction the file exists to pin is the one the ticket is named for: `EmpiricalPrior`
**folds and carries**, it does not refit. Its moments come off two exact folds and its `X`
comes off a buffer it never reads, so a read-out is `O(N^2)` in the assets and independent of
the observations folded. Test 2 pins that by construction — the read-out's `mu` and `sigma`
are the inner estimators' own folded read-outs, bit for bit — because a regression to
`prior(pe, sample_buffer(pe.cache))` would change no number and pass every parity test in the file.

The two caps are two different knobs and each has its own testset: `max_scenarios` cuts the
scenarios and leaves the moments over every observation, in batch and online alike, and has
no batch equal to assert; `Online`'s `max_history` windows the whole fit and therefore does.

Issue #1013 (deciding #1009) put the factor rows **inside** the one buffer and made
`needs_factor_returns` answer from the estimator tree, so the factor testsets at the foot of
the file pin the three answers against the batch verb over the same arguments, and the batch
defect the shallow `isa` door hid: a factor leaf under an optional-argument host met a
`MethodError` at the leaf instead of the named refusal.
=#
using PortfolioOptimisers, Statistics, LinearAlgebra, StatsBase
# A matrix processing algorithm of a caller's own, which is handed the whole sample. It must
# be declared here: a `struct` is not an expression, so it cannot live inside a `@testset`.
struct AlgProbe <: PortfolioOptimisers.AbstractMatrixProcessingAlgorithm end
# It reads the sample, which is the whole reason the fold refuses it: the scaling it applies
# is a function of the number of observations, which no moment and count could stand in for.
function PortfolioOptimisers.matrix_processing_algorithm!(::AlgProbe, sigma, X; kwargs...)
    sigma .*= size(X, 1)
    return sigma
end
# A matrix processing estimator of a caller's own. Its interface states `matrix_processing!` on
# the whole sample and no shape method, so the fold refuses it (#1765).
struct MatrixProcessingProbe <: PortfolioOptimisers.AbstractMatrixProcessingEstimator end
function PortfolioOptimisers.matrix_processing!(::MatrixProcessingProbe,
                                                sigma::PortfolioOptimisers.MatNum,
                                                X::PortfolioOptimisers.MatNum, args...;
                                                kwargs...)
    sigma .*= size(X, 1)
    return sigma
end
# An inner covariance estimator that folds and answers an **immutable** matrix. Nothing the
# library ships does, because every folded read-out builds a fresh `Matrix`, but the seam is
# open to a caller's own estimator and the composite's read-out writes its processing in
# place — so the copy guard beside it needs a subject.
struct ImmutableCovProbe{T} <: StatsBase.CovarianceEstimator
    cache::T
end
function ImmutableCovProbe(; cache = nothing)
    return ImmutableCovProbe(cache)
end
function PortfolioOptimisers.partial_fit!(ce::ImmutableCovProbe,
                                          x::PortfolioOptimisers.VecNum; kwargs...)
    return ImmutableCovProbe(partial_fit!(something(ce.cache,
                                                    PortfolioOptimisers.SampleBufferState()),
                                          x))
end
function Statistics.cov(ce::ImmutableCovProbe)
    return LinearAlgebra.Symmetric(Statistics.cov(PortfolioOptimisers.sample_buffer(ce.cache)))
end
function Statistics.cor(ce::ImmutableCovProbe)
    return LinearAlgebra.Symmetric(Statistics.cor(PortfolioOptimisers.sample_buffer(ce.cache)))
end
# A caller's own optional-argument prior that **reads** `F` when it is given and leaves
# `needs_factor_returns` at the `_AF` default, `nothing`: the fold must take what it is
# given, exactly as the batch verb does. It embeds nothing, so it defines no recursion.
struct OptionalFactorProbe{T} <: PortfolioOptimisers.AbstractLowOrderPriorEstimator_AF
    cache::T
end
function OptionalFactorProbe(; cache = nothing)
    return OptionalFactorProbe(cache)
end
function PortfolioOptimisers.prior(::OptionalFactorProbe, X::PortfolioOptimisers.MatNum,
                                   F::Union{Nothing, <:PortfolioOptimisers.MatNum} = nothing,
                                   ::Union{Nothing, <:PortfolioOptimisers.AssetPanel} = nothing;
                                   dims::Int = 1, kwargs...)
    # The mean is shifted by the factor mean when `F` is given, so the two fits differ and
    # the test can tell which arity the read-out ran.
    mu = vec(Statistics.mean(X; dims = 1))
    if !isnothing(F)
        mu = mu .+ Statistics.mean(F)
    end
    return LowOrderPrior(; X = X, mu = mu, sigma = Statistics.cov(X))
end
# A caller's own prior that reads a Panel Field and both masks, and refits from a buffer. It
# stands in for the Cross-Sectional Factor Prior, which gains its `cache` in #1468. Its mean
# moves with the field and with the estimation mask, so a read-out that lost either differs
# from the batch fit.
struct PanelFieldProbe{T1, T2} <: PortfolioOptimisers.AbstractLowOrderPriorEstimator_A
    fld::T1
    cache::T2
end
function PanelFieldProbe(; fld::AbstractString = "cap", cache = nothing)
    return PanelFieldProbe(fld, cache)
end
function PortfolioOptimisers.reads_panel_fields(::PanelFieldProbe)
    return true
end
function PortfolioOptimisers.prior(pe::PanelFieldProbe, X::PortfolioOptimisers.MatNum,
                                   ::Union{Nothing, <:PortfolioOptimisers.MatNum} = nothing,
                                   pnl::Union{Nothing, <:PortfolioOptimisers.AssetPanel} = nothing;
                                   dims::Int = 1, kwargs...)
    v = panel_field(pnl, pe.fld).vals
    mu = vec(Statistics.mean(X; dims = 1)) .+ vec(Statistics.mean(v; dims = 1)) .+
         vec(sum(pnl.emsk; dims = 1)) ./ 1000
    return LowOrderPrior(; X = Matrix(X), mu = mu, sigma = Statistics.cov(X) + I)
end
@testset "Prior partial fit: fold and carry, refit from a buffer" begin
    using Test, PortfolioOptimisers, Statistics, StableRNGs, StatsBase, LinearAlgebra
    pe = PortfolioOptimisers
    rng = StableRNG(987654321)
    X = randn(rng, 80, 6) ./ 100
    F = randn(rng, 80, 3) ./ 100
    fold(est, rows) = foldl(partial_fit!, eachrow(rows); init = est)
    fold_pair(est, rows, frows) = foldl((e, (x, f)) -> partial_fit!(e, x, f),
                                        zip(eachrow(rows), eachrow(frows)); init = est)

    @testset "The identity: a fold and a read-out answer the batch fit" begin
        for est in (EmpiricalPrior(), EmpiricalPrior(; horizon = 21))
            for t in (12, 40, 80)
                o = prior(fold(est, view(X, 1:t, :)))
                b = prior(est, X[1:t, :])
                @test isapprox(o.mu, b.mu; rtol = 1e-12)
                @test isapprox(o.sigma, b.sigma; rtol = 1e-12)
                @test o.X == b.X
            end
        end
        # A block fold reaches the same state as one observation at a time, which is the
        # associativity the buffer and both moment folds already promise separately.
        @test prior(partial_fit!(EmpiricalPrior(), X)).sigma ==
              prior(fold(EmpiricalPrior(), X)).sigma
        # Two blocks, folded in order, are the concatenated block.
        two = partial_fit!(partial_fit!(EmpiricalPrior(), view(X, 1:30, :)),
                           view(X, 31:80, :))
        @test prior(two).sigma == prior(partial_fit!(EmpiricalPrior(), X)).sigma
    end

    @testset "The step is O(N^2): the read-out reads the folds, not the rows" begin
        p = fold(EmpiricalPrior(), X)
        # Bit-exact against the inner estimators' own read-outs. A refit over the buffer
        # would agree to a tolerance and fail here, which is the point.
        @test prior(p).mu == vec(mean(p.me))
        @test prior(p).sigma == cov(p.ce)
        # The rows are carried, and the carried rows are not what the moments came from: the
        # buffer holds 80 observations and the state's own count says the same, so nothing
        # re-read them.
        @test pe.observation_count(p.me) == 80
        @test size(pe.sample_buffer(pe.partial_fit_cache(p)), 1) == 80
        # A second read-out answers the same thing, so the first did not consume the state.
        @test prior(p).sigma == prior(p).sigma
    end

    @testset "The carry is exact, and the Result owns its rows" begin
        p = fold(EmpiricalPrior(), X)
        pr = prior(p)
        @test pr.X == X
        # Materialised, not a view of the live buffer: a further fold must not reach back
        # into a Result already handed out.
        before = copy(pr.X)
        p2 = partial_fit!(p, view(X, 1, :))
        @test pr.X == before
        @test size(prior(p2).X, 1) == 81
    end

    @testset "max_scenarios: the moments keep every observation, `X` keeps the last w" begin
        w = 25
        capped = EmpiricalPrior(; max_scenarios = w)
        plain = prior(EmpiricalPrior(), X)
        b = prior(capped, X)
        @test size(b.X) == (w, 6)
        @test b.X == X[(end - w + 1):end, :]
        @test b.mu == plain.mu
        @test b.sigma == plain.sigma
        # The same knob, the same answer, online.
        o = prior(fold(capped, X))
        @test o.X == X[(end - w + 1):end, :]
        @test isapprox(o.mu, plain.mu; rtol = 1e-12)
        # A cap at or above the sample is a no-op.
        @test prior(EmpiricalPrior(; max_scenarios = 80), X).X == X
        @test prior(EmpiricalPrior(; max_scenarios = 500), X).X == X
        @test_throws DomainError EmpiricalPrior(; max_scenarios = 0)
        @test_throws DomainError EmpiricalPrior(; max_scenarios = -3)
    end

    @testset "Online's max_history windows the whole fit, and has a batch equal" begin
        w = 30
        o = fold(pe.update_online_estimator(pe.Online(EmpiricalPrior(); max_history = w)),
                 X)
        pr = prior(o)
        b = prior(EmpiricalPrior(), X[(end - w + 1):end, :])
        @test pr.X == b.X
        @test isapprox(pr.mu, b.mu; rtol = 1e-12)
        @test isapprox(pr.sigma, b.sigma; rtol = 1e-12)
        # The two caps nest: the moments over the window, the scenarios over its tail.
        n = fold(pe.update_online_estimator(pe.Online(EmpiricalPrior(; max_scenarios = 10);
                                                      max_history = w)), X)
        pn = prior(n)
        @test pn.X == X[(end - 9):end, :]
        @test isapprox(pn.mu, b.mu; rtol = 1e-12)
    end

    @testset "A wrapped prior takes the refit route, an unwrapped one the carry route" begin
        carried = fold(EmpiricalPrior(), X)
        wrapped = fold(pe.update_online_estimator(pe.Online(EmpiricalPrior())), X)
        @test isa(pe.partial_fit_cache(carried), pe.PriorCarryState)
        @test isa(pe.partial_fit_cache(wrapped), pe.SampleBufferState)
        @test isapprox(prior(carried).sigma, prior(wrapped).sigma; rtol = 1e-12)
    end

    @testset "A gapped panel folds to the batch Coverage Universe" begin
        cvg = CoveragePolicy(; min_coverage = 0.2)
        Xg = copy(X)
        Xg[1:30, 3] .= NaN      # lists at observation 31
        Xg[70:end, 5] .= NaN    # delists at observation 70
        Xg[1:75, 6] .= NaN      # never covers the floor
        est = EmpiricalPrior(; me = SimpleExpectedReturns(; cvg = cvg),
                             ce = PortfolioOptimisersCovariance(;
                                                                ce = Covariance(;
                                                                                cvg = cvg)),
                             fill_limit = 0.8)
        b = prior(est, Xg)
        o = prior(fold(est, Xg))
        @test isfinite.(b.mu) == isfinite.(o.mu)
        @test isfinite.(diag(b.sigma)) == isfinite.(diag(o.sigma))
        @test isapprox(o.mu[isfinite.(o.mu)], b.mu[isfinite.(b.mu)]; rtol = 1e-12)
        # The investable columns are finite in both, and the non-investable one keeps its gap.
        @test all(isfinite, o.X[:, isfinite.(o.mu)])
        @test !all(isfinite, o.X[:, .!isfinite.(o.mu)])
    end

    @testset "The fill is named once per asset, not once per step" begin
        cvg = CoveragePolicy(; min_coverage = 0.2)
        Xg = copy(X)
        Xg[1:30, 3] .= NaN
        est = EmpiricalPrior(; me = SimpleExpectedReturns(; cvg = cvg),
                             ce = PortfolioOptimisersCovariance(;
                                                                ce = Covariance(;
                                                                                cvg = cvg)),
                             fill_limit = 0.05)
        p = fold(est, Xg)
        # The first read-out names asset 3; the second says nothing, because the state
        # remembers. A batch fit, which remembers nothing, names it every time.
        @test_logs (:warn,) prior(p)
        @test_logs prior(p)
        @test 3 in pe.partial_fit_cache(p).named
        @test_logs (:warn,) prior(est, Xg)
        @test_logs (:warn,) prior(est, Xg)
        # `strict` still refuses the first fill, and refuses it whatever the set holds.
        @test_throws ArgumentError prior(p; strict = true)
        # A state copied before the read-out carries a memory of its own.
        q = fold(est, Xg)
        r = pe.partial_fit_cache(q)
        s = copy(r)
        push!(r.named, 3)
        @test isempty(s.named)
    end

    @testset "A refitting prior reaches the batch answer through its buffer" begin
        for est in
            (EntropyPoolingPrior(), OpinionPoolingPrior(; pes = [EntropyPoolingPrior()]))
            o = fold(pe.update_online_estimator(pe.Online(est)), X)
            @test isapprox(prior(o).mu, prior(est, X).mu; rtol = 1e-10)
            @test isapprox(prior(o).sigma, prior(est, X).sigma; rtol = 1e-10)
        end
        # A prior whose batch verb needs a factor matrix seeds the same buffer, and the
        # factor rows ride inside it (#1013).
        f = pe.update_online_estimator(pe.Online(FactorPrior()))
        @test isa(pe.partial_fit_cache(f), pe.SampleBufferState)
        for i in axes(X, 1)
            f = partial_fit!(f, view(X, i, :), view(F, i, :))
        end
        b = prior(FactorPrior(), X, F)
        @test isapprox(prior(f).mu, b.mu; rtol = 1e-10)
        @test isapprox(prior(f).sigma, b.sigma; rtol = 1e-10)
        @test prior(f).X == b.X
        @test pe.factor_buffer(pe.partial_fit_cache(f)) == F
        # The five `_F` priors, folded as a block, over the one buffer.
        fv = BlackLittermanViews(; P = [1.0 0 0], Q = [0.01])
        av = BlackLittermanViews(; P = [1.0 zeros(1, 5)], Q = [0.01])
        for est in (FactorPrior(), BayesianBlackLittermanPrior(; views = fv),
                    FactorBlackLittermanPrior(; views = fv),
                    AugmentedBlackLittermanPrior(; a_views = av, f_views = fv),
                    HighOrderFactorPriorEstimator())
            @test pe.needs_factor_returns(est) === true
            o = prior(partial_fit!(pe.update_online_estimator(pe.Online(est)), X, F))
            b = prior(est, X, F)
            @test isapprox(o.mu, b.mu; rtol = 1e-10)
            @test isapprox(o.sigma, b.sigma; rtol = 1e-10)
        end
    end

    @testset "A forwarding host folds through, and owns no buffer" begin
        for est in (HighOrderPriorEstimator(),
                    BlackLittermanPrior(; pe = EmpiricalPrior(),
                                        views = pe.BlackLittermanViews(; P = [1.0 zeros(1, 5)],
                                                                       Q = [0.01])))
            o = prior(fold(est, X))
            b = prior(est, X)
            @test isapprox(o.mu, b.mu; rtol = 1e-10)
            @test isapprox(o.sigma, b.sigma; rtol = 1e-10)
        end
        # No `cache` field: the rows live one level down, in the prior the host wraps.
        @test !hasfield(typeof(HighOrderPriorEstimator()), :cache)
        @test !hasfield(typeof(BlackLittermanPrior(;
                                                   views = pe.BlackLittermanViews(;
                                                                                  P = [1.0 zeros(1,
                                                                                                 5)],
                                                                                  Q = [0.01]))),
                        :cache)
        # A host may still declare the step for the prior it wraps, which then buffers.
        h = HighOrderPriorEstimator(; pe = pe.Online(EntropyPoolingPrior()))
        @test pe.online_fields(h) == (:pe,)
        o = prior(fold(pe.update_online_estimator(h), X))
        b = prior(HighOrderPriorEstimator(; pe = EntropyPoolingPrior()), X)
        @test isapprox(o.mu, b.mu; rtol = 1e-10)
        @test isapprox(o.kt, b.kt; rtol = 1e-10)
    end

    @testset "A mixed host folds what folds and refits the rest from its own rows" begin
        # A `SemiMoment` co-moment cannot fold; the host runs its batch verb over the rows
        # that the embedded prior folded.
        mixed = HighOrderPriorEstimator(; ske = Coskewness(; alg = SemiMoment()))
        @test !pe.supports_partial_fit(mixed.ske)
        @test pe.supports_partial_fit(mixed.kte)
        o = prior(fold(mixed, X))
        b = prior(mixed, X)
        @test isapprox(o.kt, b.kt; rtol = 1e-10)
        @test isapprox(o.sk, b.sk; rtol = 1e-12)
        # The same rule one layer down: a `SemiMoment` covariance inside an empirical prior.
        semi = EmpiricalPrior(;
                              ce = PortfolioOptimisersCovariance(;
                                                                 ce = Covariance(;
                                                                                 alg = SemiMoment())))
        @test !pe.supports_partial_fit(semi.ce)
        @test pe.supports_partial_fit(semi.me)
        os = prior(fold(semi, X))
        bs = prior(semi, X)
        @test isapprox(os.sigma, bs.sigma; rtol = 1e-12)
        @test isapprox(os.mu, bs.mu; rtol = 1e-12)
    end

    @testset "The composite covariance folds by composition" begin
        ce = PortfolioOptimisersCovariance()
        @test pe.supports_partial_fit(ce)
        c = fold(ce, X)
        @test isapprox(cov(c), cov(ce, X); rtol = 1e-12)
        @test isapprox(cor(c), cor(ce, X); rtol = 1e-12)
        @test pe.observation_count(c.ce) == 80
        # Denoising reads the effective sample ratio and nothing else, so the shape arm and
        # the matrix arm answer the same matrix. Detoning and the positive-definite repair
        # read `sigma` alone, so they are the matrix methods verbatim.
        dn = PortfolioOptimisersCovariance(; mp = MatrixProcessing(; dn = Denoise()))
        @test isapprox(cov(fold(dn, X)), cov(dn, X); rtol = 1e-12)
        dt = PortfolioOptimisersCovariance(; mp = MatrixProcessing(; dt = Detone()))
        @test isapprox(cov(fold(dt, X)), cov(dt, X); rtol = 1e-12)
        # An inner estimator answering an immutable matrix is copied before the processing
        # writes into it, which is the guard the matrix methods beside it carry.
        im = fold(PortfolioOptimisersCovariance(; ce = ImmutableCovProbe()), X)
        @test ismutable(cov(im))
        @test ismutable(cor(im))
        @test isapprox(cov(im), cov(X); rtol = 1e-10)
        @test isapprox(cor(im), cor(X); rtol = 1e-10)
        # A caller's own algorithm is handed the whole sample, and is refused by name.
        alg = PortfolioOptimisersCovariance(; mp = MatrixProcessing(; alg = AlgProbe()))
        @test !pe.supports_partial_fit(alg)
        @test_throws ArgumentError partial_fit!(alg, view(X, 1, :))
        @test_throws ArgumentError partial_fit!(alg, X)
        # Wrapping it is the route that works, and its read-out is the batch fit.
        w = fold(pe.update_online_estimator(pe.Online(alg)), X)
        @test pe.supports_partial_fit(w)
        @test isapprox(cov(w), cov(alg, X); rtol = 1e-12)
        # An estimator of a caller's own in `mp` is refused by name as well, where the check
        # read the field `alg` that its interface does not state (#1765).
        own = PortfolioOptimisersCovariance(; mp = MatrixProcessingProbe())
        @test !pe.supports_partial_fit(own)
        @test !pe.supports_shape_processing(own.mp)
        # The library cannot see what the estimator reads, so it states that it reads `T`.
        @test pe.matrix_processing_reads_count(own.mp)
        msg = "`MatrixProcessingProbe` is a matrix processing estimator of your own"
        @test_throws msg partial_fit!(own, view(X, 1, :))
        @test_throws msg partial_fit!(own, X)
        @test_throws msg matrix_processing!(own.mp, cov(X), size(X)...)
        w = fold(pe.update_online_estimator(pe.Online(own)), X)
        @test pe.supports_partial_fit(w)
        @test isapprox(cov(w), cov(own, X); rtol = 1e-12)
    end

    @testset "The carry state's interface" begin
        a = fold(EmpiricalPrior(), view(X, 1:30, :))
        b = fold(EmpiricalPrior(), view(X, 31:80, :))
        sa, sb = pe.partial_fit_cache(a), pe.partial_fit_cache(b)
        push!(sa.named, 2)
        push!(sb.named, 4)
        m = pe.merge_states(sa, sb)
        @test pe.sample_buffer(m) == X
        @test m.named == Set([2, 4])
        # A copy shares no array and no set.
        c = copy(m)
        push!(m.named, 6)
        @test c.named == Set([2, 4])
        @test c.buf.X !== m.buf.X
        # A slice renumbers the assets, and an asset already named keeps its silence.
        v = pe.port_opt_view(m, [2, 4, 6])
        @test pe.sample_buffer(v) == X[:, [2, 4, 6]]
        @test v.named == Set([1, 2, 3])
        # The observation axis drops it, because no slice of a state exists there.
        @test isnothing(pe.obs_weights_view(m, 1:10))
    end

    @testset "The factor rows ride in the one buffer" begin
        s = pe.SampleBufferState()
        for i in 1:20
            s = partial_fit!(s, view(X, i, :), view(F, i, :))
        end
        @test pe.sample_buffer(s) == X[1:20, :]
        @test pe.factor_buffer(s) == F[1:20, :]
        t = partial_fit!(pe.SampleBufferState(), view(X, 21:80, :), view(F, 21:80, :))
        m = pe.merge_states(s, t)
        @test pe.sample_buffer(m) == X
        @test pe.factor_buffer(m) == F
        c = copy(m)
        @test c.F !== m.F && c.F == m.F
        # The selection indexes assets, so the factor rows pass through untouched and are
        # copied rather than shared.
        v = pe.port_opt_view(m, [1, 3])
        @test pe.sample_buffer(v) == X[:, [1, 3]]
        @test pe.factor_buffer(v) == F
        @test v.F !== m.F
        # A cap windows the factor rows with the rest, on the fold and on the merge.
        w = partial_fit!(pe.SampleBufferState(; max_history = 10), X, F)
        @test pe.factor_buffer(w) == F[71:80, :]
        wm = pe.merge_states(partial_fit!(pe.SampleBufferState(; max_history = 10),
                                          view(X, 1:8, :), view(F, 1:8, :)),
                             partial_fit!(pe.SampleBufferState(; max_history = 10),
                                          view(X, 9:16, :), view(F, 9:16, :)))
        @test pe.factor_buffer(wm) == F[7:16, :]
        # A factor block whose rows are not the block's, and one whose width moves.
        @test_throws DimensionMismatch partial_fit!(pe.SampleBufferState(), X,
                                                    view(F, 1:79, :))
        @test_throws DimensionMismatch partial_fit!(s, view(X, 21, :), view(F, 21, 1:2))
        @test_throws DimensionMismatch pe.SampleBufferState(; n = 2, X = zeros(2, 3),
                                                            F = zeros(3, 2))
        # The mixture, refused both ways on the fold and on the merge; an empty buffer
        # records nothing and reseeds.
        @test_throws ArgumentError partial_fit!(s, view(X, 21, :))
        x_only = partial_fit!(pe.SampleBufferState(), view(X, 1:5, :))
        @test_throws ArgumentError partial_fit!(x_only, view(X, 6, :), view(F, 6, :))
        @test_throws ArgumentError pe.merge_states(s, x_only)
        with_width = pe.SampleBufferState(; X = zeros(0, 6), F = zeros(0, 3))
        @test isnothing(partial_fit!(with_width, view(X, 1, :)).F)
        @test pe.factor_buffer(partial_fit!(pe.SampleBufferState(; X = zeros(0, 6)),
                                            view(X, 2, :), view(F, 2, :))) == F[2:2, :]
        # The block arm through an estimator, beside the observation arm above, and a mask
        # rides beside the rows while the factor rows take no mask (#999's contract).
        amsk = trues(size(X))
        amsk[1:10, 2] .= false
        msk = partial_fit!(pe.update_online_estimator(pe.Online(FactorPrior())), X, F;
                           active_mask = amsk)
        st = pe.partial_fit_cache(msk)
        @test pe.sample_buffer(st) == X
        @test pe.factor_buffer(st) == F
        @test pe.sample_buffer_kwargs(st).active_mask == amsk
        # `show` renders the backing beside the rest.
        @test occursin("F", sprint(show, st))
    end

    @testset "The tree answers, and the fold mirrors the batch verb's arity" begin
        ep_f = EntropyPoolingPrior(; pe = FactorPrior())
        @test pe.needs_factor_returns(ep_f) === true
        @test pe.needs_factor_returns(EntropyPoolingPrior()) === false
        @test pe.needs_factor_returns(EmpiricalPrior()) === false
        @test pe.needs_factor_returns(OptionalFactorProbe()) === nothing
        @test pe.needs_factor_returns(pe.Online(ep_f)) === true
        views = BlackLittermanViews(; P = [1.0 zeros(1, 5)], Q = [0.01])
        @test pe.needs_factor_returns(BlackLittermanPrior(; pe = FactorPrior(),
                                                          views = views)) === true
        @test pe.needs_factor_returns(HighOrderPriorEstimator(; pe = ep_f)) === true
        @test pe.needs_factor_returns(MeucciEntropyPoolingPrior(; pe = FactorPrior())) ===
              true
        # Opinion pooling: any `true` wins, all `false` is `false`, else `nothing`.
        @test pe.needs_factor_returns(OpinionPoolingPrior(; pes = [EntropyPoolingPrior()],
                                                          pe2 = ep_f)) === true
        @test pe.needs_factor_returns(OpinionPoolingPrior(; pes = [EntropyPoolingPrior()])) ===
              false
        @test pe.needs_factor_returns(OpinionPoolingPrior(; pes = [EntropyPoolingPrior()],
                                                          pe1 = OptionalFactorProbe())) ===
              nothing
        # `true`: a factor leaf under an optional-argument host records `F`, and the
        # online fit equals the batch fit over the same arguments.
        o = pe.update_online_estimator(pe.Online(ep_f))
        for i in axes(X, 1)
            o = partial_fit!(o, view(X, i, :), view(F, i, :))
        end
        b = prior(ep_f, X, F)
        @test isapprox(prior(o).mu, b.mu; rtol = 1e-8)
        @test isapprox(prior(o).sigma, b.sigma; rtol = 1e-8)
        @test pe.factor_buffer(pe.partial_fit_cache(o)) == F
        # `true` and `x` alone: refused by name before any row is appended.
        o = pe.update_online_estimator(pe.Online(ep_f))
        @test_throws pe.IsNothingError partial_fit!(o, view(X, 1, :))
        @test_throws pe.IsNothingError partial_fit!(o, X)
        @test iszero(pe.partial_fit_cache(o).n)
        # `false`: a tree that never reads `F` drops it, records no factor rows, and equals
        # the fit without it.
        o = pe.update_online_estimator(pe.Online(EntropyPoolingPrior()))
        for i in axes(X, 1)
            o = partial_fit!(o, view(X, i, :), view(F, i, :))
        end
        @test isnothing(pe.partial_fit_cache(o).F)
        @test isapprox(prior(o).mu, prior(EntropyPoolingPrior(), X).mu; rtol = 1e-10)
        # The carry route takes and drops it too, mirroring `prior(EmpiricalPrior(), X, F)`.
        c = fold_pair(EmpiricalPrior(), X, F)
        @test isnothing(pe.partial_fit_cache(c).buf.F)
        @test prior(c).sigma == prior(fold(EmpiricalPrior(), X)).sigma
        # And a forwarding host hands `F` down its tree.
        h = HighOrderPriorEstimator(; pe = pe.Online(ep_f))
        h = partial_fit!(pe.update_online_estimator(h), X, F)
        @test isapprox(prior(h).kt, prior(HighOrderPriorEstimator(; pe = ep_f), X, F).kt;
                       rtol = 1e-8)
        # `nothing`: a caller's `_AF` with no method takes what it is given, both ways,
        # and equals its batch verb over the same arguments.
        with_f = fold_pair(pe.update_online_estimator(pe.Online(OptionalFactorProbe())), X,
                           F)
        without = fold(pe.update_online_estimator(pe.Online(OptionalFactorProbe())), X)
        @test isapprox(prior(with_f).mu, prior(OptionalFactorProbe(), X, F).mu;
                       rtol = 1e-12)
        @test isapprox(prior(without).mu, prior(OptionalFactorProbe(), X).mu; rtol = 1e-12)
        @test !isapprox(prior(with_f).mu, prior(without).mu; rtol = 1e-3)
        # The mixture through a prior, both ways, refused by name.
        @test_throws ArgumentError partial_fit!(with_f, view(X, 1, :))
        @test_throws ArgumentError partial_fit!(without, view(X, 1, :), view(F, 1, :))
    end

    @testset "The batch doors refuse a factor leaf under an optional host by name" begin
        ep_f = EntropyPoolingPrior(; pe = FactorPrior())
        nx = string.("A", 1:6)
        rd = ReturnsResult(; nx = nx, X = X)
        # Before #1013 the shallow `isa` test passed this through to the leaf's
        # `MethodError`.
        @test_throws pe.IsNothingError prior(ep_f, rd)
        @test_throws pe.IsNothingError prior(HighOrderPriorEstimator(; pe = ep_f), rd)
        for uc in (NormalUncertaintySet(; pe = ep_f), DeltaUncertaintySet(; pe = ep_f))
            @test_throws pe.IsNothingError pe.ucs(uc, rd)
            @test_throws pe.IsNothingError pe.mu_ucs(uc, rd)
            @test_throws pe.IsNothingError pe.sigma_ucs(uc, rd)
        end
        # And with `F` present every door fits.
        rdf = ReturnsResult(; nx = nx, X = X, nf = string.("F", 1:3), F = F)
        @test isapprox(prior(ep_f, rdf).mu, prior(ep_f, X, F).mu; rtol = 1e-10)
        @test !isnothing(pe.mu_ucs(NormalUncertaintySet(; pe = ep_f), rdf))
    end

    @testset "A capped buffer forgets the row positions of a high order prior, and an absent member folds to nothing (#1912)" begin
        # A fold that refits from a buffer with no cap keeps the positions of the rows of the
        # factor model, and a capped one cannot count the rows it dropped, so it keeps none.
        # Either way the moments are the batch fit over the rows the buffer holds.
        w = 50
        host(mh) = pe.Online(HighOrderFactorPriorEstimator(); max_history = mh)
        capped = prior(fold_pair(pe.update_online_estimator(host(w)), X, F))
        whole = prior(fold_pair(pe.update_online_estimator(host(nothing)), X, F))
        hb = HighOrderFactorPriorEstimator()
        b = prior(hb, X[(end - w + 1):end, :], F[(end - w + 1):end, :])
        @test capped isa pe.HighOrderPrior
        @test isnothing(capped.pr.rr.idx)
        @test !isnothing(whole.pr.rr.idx)
        @test isapprox(capped.pr.mu, b.pr.mu; rtol = 1e-10)
        @test isapprox(capped.pr.sigma, b.pr.sigma; rtol = 1e-10)
        @test isapprox(capped.kt, b.kt; rtol = 1e-10)
        @test isapprox(whole.kt, prior(hb, X, F).kt; rtol = 1e-10)
        # A co-moment the host does not hold folds to nothing, and the result has none.
        hn = HighOrderPriorEstimator(; ske = nothing)
        on = prior(fold(hn, X))
        @test isnothing(on.sk)
        @test isnothing(on.V)
        @test isapprox(on.kt, prior(hn, X).kt; rtol = 1e-10)
        @test isnothing(prior(HighOrderPriorEstimator(; kte = nothing), X).kt)
        @test isnothing(prior(fold(HighOrderPriorEstimator(; kte = nothing), X)).kt)
    end

    @testset "A read-out hands out no accumulator" begin
        # `mean` on a folded estimator copies the Welford accumulator. Before it did not, and
        # a prior that read its `mu` out and carried it into a Result found the Result
        # rewritten at the next observation.
        me = fold(SimpleExpectedReturns(), X)
        m1 = mean(me)
        kept = copy(m1)
        @test m1 !== pe.partial_fit_cache(me).mu
        me = partial_fit!(me, view(X, 1, :))
        @test m1 == kept
        @test mean(me) != kept
    end

    @testset "Rendering: `cache` never, `max_scenarios` only where it is set" begin
        # `x_src` names the returns that the prior reads since #1678.
        @test pe.show_fields(EmpiricalPrior()) == (:ce, :me, :horizon, :fill_limit, :x_src)
        @test pe.show_fields(EmpiricalPrior(; max_scenarios = 10)) ==
              (:ce, :me, :horizon, :fill_limit, :max_scenarios, :x_src)
        @test pe.show_fields(PortfolioOptimisersCovariance()) == (:ce, :mp)
        # `mtx_sqrt` holds the square root algorithm since #1410.
        @test pe.show_fields(FactorPrior()) == (:pe, :mp, :re, :ve, :rsd, :mtx_sqrt, :x_src)
        blv = pe.BlackLittermanViews(; P = [1.0 zeros(1, 5)], Q = [0.01])
        for est in (EmpiricalPrior(), PortfolioOptimisersCovariance(), FactorPrior(),
                    EntropyPoolingPrior(), OpinionPoolingPrior(; pes = [EntropyPoolingPrior()]),
                    MeucciEntropyPoolingPrior(), HighOrderFactorPriorEstimator(),
                    BayesianBlackLittermanPrior(; views = blv),
                    FactorBlackLittermanPrior(; views = blv),
                    AugmentedBlackLittermanPrior(; a_views = blv, f_views = blv))
            @test !(:cache in pe.show_fields(est))
            @test :cache in fieldnames(typeof(est))
        end
    end

    @testset "A wrapped prior folds under a Coverage Policy" begin
        # #999 gave the buffer the per-observation masks; a prior refitting from one
        # therefore answers what a batch fit over the same window under the same policy
        # answers, rather than refusing the mask.
        cvg = CoveragePolicy(; min_coverage = 0.2)
        Xg = copy(X)
        Xg[1:30, 3] .= NaN
        amsk = isfinite.(Xg)
        est = EmpiricalPrior(; me = SimpleExpectedReturns(; cvg = cvg),
                             ce = PortfolioOptimisersCovariance(;
                                                                ce = Covariance(;
                                                                                cvg = cvg)),
                             fill_limit = 0.8)
        w = pe.update_online_estimator(pe.Online(est))
        for i in axes(Xg, 1)
            w = partial_fit!(w, view(Xg, i, :); active_mask = view(amsk, i, :))
        end
        o = prior(w)
        b = prior(est, Xg; active_mask = amsk)
        @test isfinite.(o.mu) == isfinite.(b.mu)
        @test isapprox(o.mu[isfinite.(o.mu)], b.mu[isfinite.(b.mu)]; rtol = 1e-12)
    end

    @testset "The docstrings of 12_PriorPartialFit_a.jl and _b.jl against numbers" begin
        # `dims = 2` reaches the batch fit on both arms, and the carry state holds the rows
        # in the observation-by-row orientation.
        for est in (EmpiricalPrior(), EmpiricalPrior(; horizon = 21))
            o = prior(partial_fit!(est, permutedims(X); dims = 2))
            b = prior(est, X)
            @test isapprox(o.mu, b.mu; rtol = 1e-12)
            @test isapprox(o.sigma, b.sigma; rtol = 1e-12)
            @test o.X == b.X
        end
        @test pe.sample_buffer(partial_fit!(pe.PriorCarryState(), permutedims(X); dims = 2)) ==
              X
        # The identity holds for `eoc` under a Scenario Cap, on both arms: it reads the
        # number of observations folded, not the number of rows carried.
        for est in (EmpiricalPrior(; max_scenarios = 25),
                    EmpiricalPrior(; horizon = 21, max_scenarios = 25))
            o = prior(fold(est, X))
            b = prior(est, X)
            @test o.eoc == b.eoc == (80, 80)
            @test o.X == b.X
        end
        @test prior(fold(EmpiricalPrior(; max_scenarios = 500), X)).eoc ==
              (nothing, nothing)
        # The horizon arm refits a member that does not fold on the log rows it would have
        # folded, and carries the arithmetic rows.
        semi = EmpiricalPrior(; horizon = 21,
                              ce = PortfolioOptimisersCovariance(;
                                                                 ce = Covariance(;
                                                                                 alg = SemiMoment())))
        o = prior(fold(semi, X))
        b = prior(semi, X)
        @test isapprox(o.mu, b.mu; rtol = 1e-12)
        @test isapprox(o.sigma, b.sigma; rtol = 1e-12)
        @test o.X == X
        # The high order read-out refits a co-moment that does not fold over the rows that
        # the embedded prior folded, not over `pr.X`, which a Scenario Cap on the embedded
        # prior cuts. The batch method fits it over every row too (#1328), so the two agree
        # while `pr.X` keeps the last `w` rows.
        w = 25
        h = HighOrderPriorEstimator(; pe = EmpiricalPrior(; max_scenarios = w),
                                    ske = Coskewness(; alg = SemiMoment()))
        o = prior(fold(h, X))
        b = prior(h, X)
        @test isapprox(o.kt, b.kt; rtol = 1e-12)
        @test b.sk == coskewness(Coskewness(; alg = SemiMoment()), X)[1]
        @test isapprox(o.sk, b.sk; rtol = 1e-12)
        @test isapprox(o.V, b.V; rtol = 1e-12)
        @test o.X == b.X == X[(end - w + 1):end, :]
        # The scenario fill writes zeros into the rows of `pr.X` before an asset lists. The
        # refit reads the folded rows, `NaN` entries included, so it answers the batch fit,
        # and a refit over the filled zeros misses it by more than a quarter.
        cvg = CoveragePolicy(; min_coverage = 0.2)
        Xg = copy(X)
        Xg[1:30, 3] .= NaN
        skg = Coskewness(; alg = SemiMoment(), cvg = cvg)
        ktg = Cokurtosis(; cvg = cvg)
        hg = HighOrderPriorEstimator(;
                                     pe = EmpiricalPrior(;
                                                         me = SimpleExpectedReturns(;
                                                                                    cvg = cvg),
                                                         ce = PortfolioOptimisersCovariance(;
                                                                                            ce = Covariance(;
                                                                                                            cvg = cvg)),
                                                         fill_limit = 0.8), kte = ktg,
                                     ske = skg)
        @test !pe.supports_partial_fit(hg.ske)
        @test !pe.supports_partial_fit(hg.kte)
        og = prior(fold(hg, Xg))
        bg = prior(hg, Xg)
        @test iszero(og.X[1:30, 3])
        @test isapprox(og.sk, bg.sk; rtol = 1e-12)
        @test isapprox(og.kt, bg.kt; rtol = 1e-12)
        @test !isapprox(coskewness(skg, og.X)[1], bg.sk; rtol = 1e-1)
        @test !isapprox(cokurtosis(ktg, og.X), bg.kt; rtol = 1e-1)
        # An `Online` window: the buffer holds the last `m` rows, and the refit reads them,
        # which is the batch fit over the same window.
        m = 30
        ho = pe.update_online_estimator(HighOrderPriorEstimator(;
                                                                pe = pe.Online(EmpiricalPrior();
                                                                               max_history = m),
                                                                ske = Coskewness(;
                                                                                 alg = SemiMoment())))
        oo = prior(fold(ho, X))
        @test isapprox(oo.sk,
                       coskewness(Coskewness(; alg = SemiMoment()),
                                  X[(end - m + 1):end, :])[1]; rtol = 1e-12)
        # `combine_factor_answers` is Kleene's strong disjunction, `nothing` the unknown
        # value, over every tuple of one to three answers.
        kleene(a, b) =
            if a === true || b === true
                true
            elseif a === false && b === false
                false
            else
                nothing
            end
        vals = (true, false, nothing)
        for k in 1:3, c in Iterators.product(ntuple(_ -> vals, k)...)
            @test pe.combine_factor_answers(c) === foldl(kleene, c)
        end
        # A member that holds observation weights does not fold (#2658), so the fold keeps
        # its rows and the prior answers as the batch fit does.
        ww = eweights(1:80, inv(40); scale = true)
        pw = EmpiricalPrior(; me = SimpleExpectedReturns(; w = ww))
        @test !pe.supports_partial_fit(pw.me)
        @test isapprox(prior(fold(pw, X)).mu, prior(pw, X).mu; rtol = 1e-12)
        # The slice of a carry state takes a `Bool` mask and one index.
        s = pe.partial_fit_cache(fold(EmpiricalPrior(), X))
        push!(s.named, 2, 5)
        v = pe.port_opt_view(s, BitVector([0, 1, 0, 0, 1, 1]))
        @test v.named == Set([1, 2])
        @test pe.sample_buffer(v) == X[:, [2, 5, 6]]
        @test pe.port_opt_view(s, 5).named == Set([1])
        # A tree with no estimator in the slot needs no factor returns.
        @test pe.assert_factor_returns(nothing, nothing) === nothing
        # The refusal names both routes that give a factor matrix.
        msg = try
            pe.assert_factor_returns(EntropyPoolingPrior(; pe = FactorPrior()), nothing)
            ""
        catch e
            sprint(showerror, e)
        end
        @test occursin("ReturnsResult.F", msg)
        @test occursin("partial_fit!", msg)
    end

    @testset "A read-out before the first fold refuses by name" begin
        @test_throws ArgumentError prior(EmpiricalPrior())
        @test_throws ArgumentError prior(EntropyPoolingPrior())
        @test_throws ArgumentError cov(PortfolioOptimisersCovariance())
    end

    # Issue #1055: the `Online` docstring named `EmpiricalPrior(; ce = Online(…))`, which the
    # `ce` bound refuses. Only a `pe` slot admits a wrapper, because the prior owns the rows
    # once, at the bottom of its chain; a wrapper two levels down is what the wrapping
    # priors' own `update_online_estimator` method exists to seed.
    @testset "A wrapper lives in a `pe` slot, never in a moment slot" begin
        @test_throws TypeError EmpiricalPrior(;
                                              ce = pe.Online(PortfolioOptimisersCovariance()))
        @test_throws TypeError EmpiricalPrior(; me = pe.Online(SimpleExpectedReturns()))
        @test_throws TypeError HighOrderPriorEstimator(; ske = pe.Online(Coskewness()))
        @test_throws TypeError HighOrderPriorEstimator(; kte = pe.Online(Cokurtosis()))
        views = pe.BlackLittermanViews(; P = [1.0 zeros(1, 5)], Q = [0.01])
        h = HighOrderPriorEstimator(;
                                    pe = BlackLittermanPrior(;
                                                             pe = pe.Online(EmpiricalPrior()),
                                                             views = views))
        # The host's own fields hold no wrapper, so the generic scan finds none: the seeding
        # is the wrapping prior's recursion into `pe.pe`.
        @test pe.online_candidate_fields(h) == ()
        @test pe.online_fields(h.pe) == (:pe,)
        s = pe.update_online_estimator(h)
        @test s.pe.pe.cache isa pe.SampleBufferState
        o = prior(fold(s, X))
        b = prior(HighOrderPriorEstimator(;
                                          pe = BlackLittermanPrior(; pe = EmpiricalPrior(),
                                                                   views = views)), X)
        @test isapprox(o.mu, b.mu; rtol = 1e-10)
        @test isapprox(o.sigma, b.sigma; rtol = 1e-10)
    end
end
# Issue #1467 (ADR 0193): `partial_fit!(pe, rd)` is the fold of every prior, and it mirrors
# `prior(pe, rd)`. The route of the prior decides what the step honours: a refit records the
# estimation mask and the Panel Fields of a prior that reads them, the carry of
# `EmpiricalPrior` refuses what its exact folds cannot take, and a host forwards `rd`. Each
# refusal names its route.
@testset "The fold of every prior over a ReturnsResult, by route" begin
    using Test, PortfolioOptimisers, Statistics, StableRNGs, LinearAlgebra
    po = PortfolioOptimisers
    rng = StableRNG(14670930)
    T, N = 40, 4
    X = randn(rng, T, N) ./ 100
    M = trues(T, N)
    M[1:6, 2] .= false
    X[1:6, 2] .= NaN
    Em = copy(M)
    Em[1:12, 3] .= false
    nx = ["A$i" for i in 1:N]
    cap = NumericPanelField(; name = "cap", vals = randn(rng, T, N))
    masks = AssetPanel(; amsk = M, emsk = Em)
    full = AssetPanel(; pf = [cap], amsk = M, emsk = Em)
    same = AssetPanel(; amsk = M, emsk = copy(M))
    rd(pnl; kwargs...) = ReturnsResult(; nx = nx, X = X, pnl = pnl, kwargs...)
    rows(r, i) = po.port_opt_view(r, i, :)
    steps(est, r) = foldl((e, i) -> partial_fit!(e, rows(r, i:i)), 1:T; init = est)
    online(est; kwargs...) = po.update_online_estimator(Online(est; kwargs...))
    function message(f)
        return try
            f()
            ""
        catch err
            err.msg
        end
    end

    @testset "The refit equals the matrix form and honours the estimation mask" begin
        a = steps(online(EmpiricalPrior()), rd(masks))
        b = partial_fit!(online(EmpiricalPrior()), X; active_mask = M, estimation_mask = Em)
        @test po.sample_buffer_kwargs(a.cache).estimation_mask == Em
        @test isequal(prior(a).mu, prior(b).mu) && isequal(prior(a).sigma, prior(b).sigma)
        @test isequal(prior(a).sigma, prior(EmpiricalPrior(), rd(masks)).sigma)
        # The probe reads the estimation mask, so a refit that dropped it would differ.
        p = steps(online(PanelFieldProbe()), rd(full))
        @test isequal(prior(p).mu, prior(PanelFieldProbe(), rd(full)).mu)
        @test !isequal(prior(p).mu,
                       prior(PanelFieldProbe(),
                             rd(AssetPanel(; pf = [cap], amsk = M, emsk = copy(M)))).mu)
        # No panel and a static panel give no mask to record.
        static = AssetPanel(; pf = [NumericPanelField(; name = "cap", vals = ones(N))])
        @test isnothing(partial_fit!(online(EmpiricalPrior()), rd(static)).cache.A)
        @test isnothing(partial_fit!(online(EmpiricalPrior()), rd(nothing)).cache.A)
    end
    @testset "The masks of the assets do not reach a prior of the factors" begin
        # The refit gives the masks of the buffer as keywords. An augmented Black-Litterman
        # prior gave them to its factor prior on `F`, which refused an active mask of `N`
        # columns against `K` (R17 of #1630).
        # The factors explain the complete columns, so the stepwise regression keeps one.
        Fm = hcat(X[:, 1] .+ X[:, 3], X[:, 4] .- X[:, 1]) .+
             randn(StableRNG(1630), T, 2) ./ 1000
        fv = BlackLittermanViews(; P = [1.0 0.0], Q = [0.01])
        # A precomputed asset view is refused over a gapped universe, so the asset views of
        # the augmented prior are written in names.
        sets = UniverseSets(; xkey = "nx", dict = Dict("nx" => nx, "nf" => ["F1", "F2"]))
        abl = AugmentedBlackLittermanPrior(; sets = sets,
                                           a_views = LinearConstraintEstimator(;
                                                                               val = "A1 == 0.01"),
                                           f_views = LinearConstraintEstimator(;
                                                                               val = "F1 == 0.01"))
        for est in (FactorPrior(), FactorBlackLittermanPrior(; views = fv), abl)
            o = prior(steps(online(est), rd(masks; nf = ["F1", "F2"], F = Fm)))
            b = prior(est, rd(masks; nf = ["F1", "F2"], F = Fm))
            @test isapprox(o.mu, b.mu; rtol = 1e-10, nans = true)
            @test isapprox(o.sigma, b.sigma; rtol = 1e-10, nans = true)
        end
    end
    @testset "The Panel Fields reach only a prior that reads them" begin
        m = message(() -> partial_fit!(online(EmpiricalPrior()), rd(full)))
        @test occursin("the refit of `EmpiricalPrior` reads no Panel Field", m)
        @test occursin("1 Panel Field(s)", m)
        p = steps(online(PanelFieldProbe()), rd(full))
        @test isequal(po.panel_field_array(only(p.cache.P)), cap.vals)
        # A block fold is the same state as a fold row by row.
        @test isequal(prior(partial_fit!(online(PanelFieldProbe()), rd(full))).mu,
                      prior(p).mu)
        # A cap windows the Panel Fields with the rows, so the read-out is the batch fit over
        # the last rows. The two means differ in the last bit on a CI host since Julia 1.13.4
        # (run 43514736851), so they compare at 1e-12.
        w = 15
        pc = steps(online(PanelFieldProbe(); max_history = w), rd(full))
        @test isapprox(prior(pc).mu,
                       prior(PanelFieldProbe(), rows(rd(full), (T - w + 1):T)).mu;
                       rtol = 1e-12, nans = true)
    end
    @testset "The carry refuses what its exact folds cannot honour, by name" begin
        m = message(() -> partial_fit!(EmpiricalPrior(), rd(masks)))
        @test occursin("the carry of `EmpiricalPrior` folds its moments exactly", m)
        @test occursin("$(count(Em .!= M)) cell(s)", m)
        m = message(() -> partial_fit!(EmpiricalPrior(), rd(full)))
        @test occursin("the carry of `EmpiricalPrior` reads no Panel Field", m)
        # With equal masks the carry folds the active mask, as its matrix form does.
        a = partial_fit!(EmpiricalPrior(), rd(same))
        b = partial_fit!(EmpiricalPrior(), X; active_mask = M)
        @test isequal(a.cache.buf.A, b.cache.buf.A)
        @test isnothing(partial_fit!(EmpiricalPrior(), rd(nothing)).cache.buf.A)
        static = AssetPanel(; pf = [NumericPanelField(; name = "cap", vals = ones(N))])
        @test isnothing(partial_fit!(EmpiricalPrior(), rd(static)).cache.buf.A)
    end
    @testset "A host forwards the ReturnsResult to the prior it embeds" begin
        Xg = randn(rng, T, N) ./ 100
        rg = ReturnsResult(; nx = nx, X = Xg,
                           pnl = AssetPanel(; pf = [cap], amsk = trues(T, N),
                                            emsk = trues(T, N)))
        h = po.update_online_estimator(HighOrderPriorEstimator(;
                                                               pe = Online(PanelFieldProbe())))
        ho = prior(partial_fit!(h, rg))
        hb = prior(HighOrderPriorEstimator(; pe = PanelFieldProbe()), rg)
        # The read-out reads a view of the buffer and the batch fit reads a matrix, so the
        # means can differ in the last bit.
        @test isapprox(ho.mu, hb.mu; rtol = 1e-12)
        @test isapprox(ho.kt, hb.kt) && isapprox(ho.sk, hb.sk)
        views = po.BlackLittermanViews(; P = [1.0 zeros(1, N - 1)], Q = [0.01])
        bl = po.update_online_estimator(BlackLittermanPrior(;
                                                            pe = Online(PanelFieldProbe()),
                                                            views = views))
        @test isapprox(prior(partial_fit!(bl, rg)).mu,
                       prior(BlackLittermanPrior(; pe = PanelFieldProbe(), views = views),
                             rg).mu)
        # The host of a carry refuses what the carry refuses.
        m = message(() -> partial_fit!(HighOrderPriorEstimator(), rd(masks)))
        @test occursin("the carry of `EmpiricalPrior`", m)
    end
    @testset "The buffer records the implied volatilities beside the returns (#1632)" begin
        # The regression needs more than four windows of 20 rows, so the block is longer
        # than the shared fixture. Its returns are complete, so the gap of `ivg` in column
        # 2 is the surface's own.
        Xc = randn(rng, 3 * T, N) ./ 100
        ivm = 0.15 .+ 0.1 .* rand(rng, 3 * T, N)
        r = ReturnsResult(; nx = nx, X = Xc, iv = ivm, ivpa = 1.1)
        ivg = copy(ivm)
        ivg[3:5, 2] .= NaN
        rg = ReturnsResult(; nx = nx, X = Xc, iv = ivg, ivpa = 1.1)
        all_steps(est, r) = foldl((e, i) -> partial_fit!(e, rows(r, i:i)), 1:(3 * T);
                                  init = est)
        for ce in (ImpliedVolatility(; ppy = 252),
                   ImpliedVolatility(; ppy = 252, alg = ImpliedVolatilityPremium()))
            pb = prior(EmpiricalPrior(; ce = ce), r)
            # The refit gives the batch answer, and so does the carry on a complete surface.
            # The read-out reads a view of the buffer and the batch fit reads a matrix, so
            # the moments can differ in the last bit.
            @test isapprox(prior(all_steps(online(EmpiricalPrior(; ce = ce)), r)).sigma,
                           pb.sigma; rtol = 1e-12)
            @test isapprox(prior(all_steps(EmpiricalPrior(; ce = ce), r)).sigma, pb.sigma;
                           rtol = 1e-12)
            # A gap in the surface drops the asset from the Coverage Universe of the batch
            # fit. The refit and the carry read the same panel method (#1639).
            pg = prior(EmpiricalPrior(; ce = ce), rg)
            @test all(isnan, view(pg.sigma, 2, :))
            @test isapprox(prior(all_steps(online(EmpiricalPrior(; ce = ce)), rg)).sigma,
                           pg.sigma; rtol = 1e-12, nans = true)
            @test isapprox(prior(all_steps(EmpiricalPrior(; ce = ce), rg)).sigma, pg.sigma;
                           rtol = 1e-12, nans = true)
            # The plain method refuses the gap by name.
            m = message(() -> cov(ce, Xc; dims = 1, iv = ivg, ivpa = 1.1))
            @test occursin("all(isfinite, iv) must hold", m)
        end
        # The carry fold of a Cross-Sectional Factor Prior carries the surface in its rows
        # too: test_12zb_parity_cs_prior_carry_fold.jl (#1647).
    end
    @testset "The carry refits a member that does not fold over the panel of its buffer (#1639)" begin
        r0 = rd(nothing)
        # Asset 3 is inactive where its returns are finite, so a refit that drops the
        # panel reads rows that the batch fit does not read.
        A = copy(M)
        A[1:12, 3] .= false
        tv = AssetPanel(; amsk = A, emsk = copy(A))
        # The buffer gives the panel that it records, or nothing.
        @test isnothing(po.buffer_asset_panel(steps(EmpiricalPrior(), r0).cache.buf))
        p = po.buffer_asset_panel(steps(EmpiricalPrior(), rd(tv)).cache.buf)
        @test p.amsk == A && p.emsk == A && isnothing(p.pf)
        # A gapped sample: the plain method refuses it, the batch fit and the carry answer.
        for ce in (Covariance(; alg = SemiMoment()), StatsBase.SimpleCovariance()),
            horizon in (nothing, 5)

            est = EmpiricalPrior(; ce = ce, horizon = horizon)
            b = prior(est, r0)
            c = prior(steps(est, r0))
            @test isapprox(c.sigma, b.sigma; rtol = 1e-12, nans = true)
            @test isapprox(c.mu, b.mu; rtol = 1e-12, nans = true)
            @test isequal(c.X, b.X)
            @test isapprox(po.forecast_location(steps(est, r0)),
                           po.forecast_location(est, r0); rtol = 1e-12, nans = true)
        end
        h = HighOrderPriorEstimator(; kte = Cokurtosis(; alg = SemiMoment()),
                                    ske = Coskewness(; alg = SemiMoment()))
        hb = prior(h, r0)
        hc = prior(steps(h, r0))
        @test any(isnan, hb.kt)
        @test isapprox(hc.kt, hb.kt; rtol = 1e-12, nans = true)
        @test isapprox(hc.sk, hb.sk; rtol = 1e-12, nans = true)
        @test isapprox(hc.V, hb.V; rtol = 1e-12, nans = true)
        # A time-varying active mask: the refit reads it, as the batch fit does. The members
        # that fold read it under a Coverage Policy.
        cvg = CoveragePolicy(; min_coverage = 0.2)
        for ce in
            (Covariance(; alg = SemiMoment(), cvg = cvg), Covariance(; alg = SemiMoment()),
             StatsBase.SimpleCovariance())
            est = EmpiricalPrior(; me = SimpleExpectedReturns(; cvg = cvg), ce = ce)
            b = prior(est, rd(tv))
            c = prior(steps(est, rd(tv)))
            @test isapprox(c.sigma, b.sigma; rtol = 1e-12, nans = true)
            @test isapprox(c.mu, b.mu; rtol = 1e-12, nans = true)
            @test !isapprox(prior(est, r0).sigma, b.sigma; nans = true)
        end
        # The third and the fourth order under the same mask: `kte` and `ske` hold no state
        # under `SemiMoment`, so the carry refits them from its buffer (#1772).
        hb = prior(h, rd(tv))
        hc = prior(steps(h, rd(tv)))
        @test isnothing(steps(h, rd(tv)).kte.cache)
        @test isapprox(hc.kt, hb.kt; rtol = 1e-12, nans = true)
        @test isapprox(hc.sk, hb.sk; rtol = 1e-12, nans = true)
        @test isapprox(hc.V, hb.V; rtol = 1e-12, nans = true)
        @test !isapprox(prior(h, r0).kt, hb.kt; nans = true)
        est = EmpiricalPrior(; me = SimpleExpectedReturns(; cvg = cvg),
                             ce = Covariance(; alg = SemiMoment(), cvg = cvg))
        c = po.forecast_location(steps(est, rd(tv)))
        @test isequal(c, po.forecast_location(est, rd(tv)))
        @test !isequal(c, po.forecast_location(est, r0))
        # The location does not depend on the moment algorithm.
        @test isequal(c,
                      po.forecast_location(EmpiricalPrior(; me = est.me,
                                                          ce = Covariance(; cvg = cvg)),
                                           rd(tv)))
    end
    @testset "A plain estimator reads an inactive cell as a gap in every form (#1648)" begin
        # Asset 3 is inactive where its returns are finite. Asset 2 is a non-finite gap.
        A = copy(M)
        A[1:12, 3] .= false
        tv = AssetPanel(; amsk = A, emsk = copy(A))
        Xc = X[:, [1, 4]]
        Ac = trues(T, N)
        # The panel form, the keyword mask through the panel method, and the fold give one
        # Coverage Universe. The keyword form refuses the gap, as it refuses a NaN.
        # `std`, `cor` and the observations on the second axis too (#1772). Before #1772
        # `std` of a folded `SimpleVariance` threw a `MethodError`.
        for (est, f) in
            ((SimpleExpectedReturns(), Statistics.mean), (SimpleVariance(), Statistics.var),
             (Covariance(), Statistics.cov), (SimpleVariance(), Statistics.std),
             (Covariance(), Statistics.cor))
            b = f(est, X, tv)
            b2 = f(est, permutedims(X), tv; dims = 2)
            @test isapprox(vec(b2), vec(b); rtol = 1e-12, nans = true)
            @test isequal(f(est, permutedims(X), nothing; dims = 2,
                            active_mask = permutedims(A)), b2)
            o2 = f(partial_fit!(est, permutedims(X); dims = 2,
                                active_mask = permutedims(A)))
            @test isapprox(vec(o2), vec(b); rtol = 1e-12, nans = true)
            @test isnan(vec(b)[3]) && isfinite(vec(b)[1])
            @test isequal(f(est, X, nothing; active_mask = A), b)
            @test_throws IsNonFiniteError f(est, X[:, [1, 3, 4]];
                                            active_mask = A[:, [1, 3, 4]])
            @test isapprox(f(est, Xc; active_mask = Ac[:, [1, 4]]), f(est, Xc))
            @test_throws DimensionMismatch f(est, Xc; active_mask = Ac)
            o = f(partial_fit!(est, X; active_mask = A))
            @test isapprox(vec(o), vec(b); rtol = 1e-12, nans = true)
        end
        # The `SemiMoment` arm has no fold, and the buffer of an `Online` refits through the
        # keyword form, which refuses the gap. The panel form and the keyword mask agree.
        sce = Covariance(; alg = SemiMoment())
        for f in (Statistics.cov, Statistics.cor)
            b = f(sce, X, tv)
            @test isnan(b[3, 3]) && isfinite(b[1, 1])
            @test isequal(f(sce, X, nothing; active_mask = A), b)
            @test_throws IsNonFiniteError f(sce, X[:, [1, 3, 4]];
                                            active_mask = A[:, [1, 3, 4]])
            @test isapprox(f(sce, permutedims(X), tv; dims = 2), b; rtol = 1e-12,
                           nans = true)
        end
        # The third and the fourth order fold, and the panel form, read the mask too.
        ske = Coskewness()
        sb = coskewness(ske, X, tv)
        so = coskewness(partial_fit!(ske, X; active_mask = A))
        @test isapprox(so[1], sb[1]; rtol = 1e-12, nans = true)
        @test isapprox(so[2], sb[2]; rtol = 1e-12, nans = true)
        @test isapprox(cokurtosis(partial_fit!(Cokurtosis(), X; active_mask = A)),
                       cokurtosis(Cokurtosis(), X, tv); rtol = 1e-12, nans = true)
        @test_throws IsNonFiniteError coskewness(ske, X[:, [1, 3, 4]];
                                                 active_mask = A[:, [1, 3, 4]])
        @test_throws IsNonFiniteError cokurtosis(Cokurtosis(), X[:, [1, 3, 4]];
                                                 active_mask = A[:, [1, 3, 4]])
        # The batch fit, the carry and the refit of the default priors agree, and so does the
        # matrix form that gives the masks as keywords.
        for est in (EmpiricalPrior(), HighOrderPriorEstimator())
            b = prior(est, rd(tv))
            @test isnan(b.mu[3]) && isnan(b.mu[2]) && isfinite(b.mu[1])
            c = prior(steps(est, rd(tv)))
            @test isapprox(c.mu, b.mu; rtol = 1e-12, nans = true)
            @test isapprox(c.sigma, b.sigma; rtol = 1e-12, nans = true)
            k = prior(est, X; active_mask = A)
            @test isequal(k.mu, b.mu) && isequal(k.sigma, b.sigma)
        end
        b = prior(EmpiricalPrior(), rd(tv))
        r = prior(steps(online(EmpiricalPrior()), rd(tv)))
        @test isequal(r.mu, b.mu) && isequal(r.sigma, b.sigma)
        h = prior(steps(HighOrderPriorEstimator(), rd(tv)))
        hb = prior(HighOrderPriorEstimator(), rd(tv))
        @test isapprox(h.sk, hb.sk; rtol = 1e-12, nans = true)
        # The step and the batch fit sum the fourth moments in a different order: under the
        # flags of the CI test job the cell gap reaches 1.0003e-12 (G9 of #1630).
        @test isapprox(h.kt, hb.kt; rtol = 1e-11, nans = true)
    end
    @testset "A carry refuses a member that holds a state at its first step" begin
        # Found by R14 of #1630. The carried rows start empty, so a warm member folded the
        # new observations onto rows that no other part of the prior read: `mu` read all 100
        # rows, and `sigma` and `X` read the last 50, with no message. The fold loop refuses
        # such a prior at its entry, and a direct call did not, as in #1642.
        Xw = randn(StableRNG(1642), 100, 4) ./ 100
        warm = partial_fit!(SimpleExpectedReturns(), Xw[1:50, :])
        rdw = ReturnsResult(; nx = string.(1:4), X = Xw[51:100, :])
        for (pe, path) in ((EmpiricalPrior(; me = warm), "me.cache"),
                           (EmpiricalPrior(; me = warm, horizon = 5), "me.cache"),
                           (EmpiricalPrior(; ce = partial_fit!(Covariance(), Xw[1:50, :])), "ce.cache"),
                           (HighOrderPriorEstimator(; ske = partial_fit!(Coskewness(), Xw[1:50, :])),
                            "ske.cache"))
            for x in (Xw[51:100, :], Xw[51, :], rdw)
                isa(pe, HighOrderPriorEstimator) && isa(x, AbstractVector) && continue
                @test_throws "`$(path)`" partial_fit!(pe, x)
            end
        end
        # A cold prior folds, and the states that it folds pass the later steps.
        e = partial_fit!(partial_fit!(EmpiricalPrior(), Xw[1:50, :]), Xw[51:100, :])
        b = prior(EmpiricalPrior(), Xw)
        @test prior(e).mu ≈ b.mu && prior(e).sigma ≈ b.sigma
        h = partial_fit!(partial_fit!(HighOrderPriorEstimator(), Xw[1:50, :]),
                         Xw[51:100, :])
        hb = prior(HighOrderPriorEstimator(), Xw)
        @test prior(h).sk ≈ hb.sk && prior(h).kt ≈ hb.kt
    end
    @testset "The fold refuses what no state records" begin
        @test_throws IsNothingError partial_fit!(online(EmpiricalPrior()),
                                                 ReturnsResult(; nf = ["F1"],
                                                               F = randn(rng, T, 1)))
    end
    @testset "reads_panel_fields answers from the tree" begin
        @test po.reads_panel_fields(CrossSectionalFactorPrior(; lambda = 1,
                                                              factors = ["market" =>
                                                                             ConstantExposure()]))
        @test !po.reads_panel_fields(EmpiricalPrior())
        @test !po.reads_panel_fields(nothing)
        @test po.reads_panel_fields(Online(PanelFieldProbe()))
        @test po.reads_panel_fields(HighOrderPriorEstimator(; pe = PanelFieldProbe()))
        @test po.reads_panel_fields(EntropyPoolingPrior(; pe = PanelFieldProbe()))
        @test po.reads_panel_fields(MeucciEntropyPoolingPrior(; pe = PanelFieldProbe()))
        @test !po.reads_panel_fields(OpinionPoolingPrior(; pes = [EntropyPoolingPrior()]))
        @test po.reads_panel_fields(OpinionPoolingPrior(; pes = [EntropyPoolingPrior()],
                                                        pe1 = PanelFieldProbe()))
        # Every host that passes the panel and the series to the prior it embeds answers for
        # that prior: the augmented Black-Litterman prior through its asset prior, and the
        # hosts of a factor-axis prior through an embedding prior.
        blv = BlackLittermanViews(; P = [1.0 zeros(1, 5)], Q = [0.01])
        cs = CrossSectionalFactorPrior(; lambda = 1,
                                       factors = ["market" => ConstantExposure(),
                                                  "ccy" => CurrencyExposure()])
        for (inner, reads) in
            ((PanelFieldProbe(), po.reads_panel_fields), (cs, po.reads_exogenous_series))
            @test reads(AugmentedBlackLittermanPrior(; a_pe = inner, a_views = blv,
                                                     f_views = blv))
            @test !reads(AugmentedBlackLittermanPrior(; a_views = blv, f_views = blv))
            ep = EntropyPoolingPrior(; pe = inner)
            @test reads(BayesianBlackLittermanPrior(; pe = ep, views = blv))
            @test reads(HighOrderFactorPriorEstimator(; pe = ep))
        end
    end
    @testset "A pool pins its choice over the panel of its buffer (#1749)" begin
        # `pe1` reads a Panel Field and the estimation mask, so a pin that dropped the panel
        # raises, and a pin that dropped the mask runs another fit.
        Xp = randn(rng, T, N) ./ 100
        Fp = randn(rng, T, 3) ./ 100
        pnl = AssetPanel(; pf = [cap], amsk = trues(T, N), emsk = Em)
        rdp = ReturnsResult(; nx = nx, X = Xp, nf = string.("F", 1:3), F = Fp, pnl = pnl)
        sw(choice) = StepwiseRegression(; alg = ForwardSelection(), choice = choice)
        function pool(re)
            return OpinionPoolingPrior(; pes = [EntropyPoolingPrior()],
                                       pe1 = PanelFieldProbe(),
                                       pe2 = FactorPrior(; re = re))
        end
        r = rows(rdp, 1:20)
        s = partial_fit!(online(pool(sw(PinnedChoice()))), r)
        @test !po.pending_choice(s)
        # The pin gives `pe2` the weights that the batch fit pools over the panel. The probe
        # answers on the rows it reads, so the pool reads `r.X`.
        wp = first(po.opinion_pooling_weights(pool(sw(BatchChoice())), r.X, r.F, r.pnl))
        @test s.pe2.re.included ==
              po.pin_regression_choice(sw(PinnedChoice()), r.X, r.F, wp).included
        # So the stream is the batch fit over the same rows.
        b = prior(pool(sw(BatchChoice())), r)
        @test prior(s).mu ≈ b.mu && prior(s).sigma ≈ b.sigma
        # A later step keeps the choice, and reads out the batch fit of the pinned pool.
        s2 = partial_fit!(s, rows(rdp, 21:T))
        @test s2.pe2.re.included == s.pe2.re.included
        b2 = prior(pool(s.pe2.re), rdp)
        @test prior(s2).mu ≈ b2.mu && prior(s2).sigma ≈ b2.sigma
        # The batch fit of an entropy-pooling prior pins its pool over the same panel.
        ep = EntropyPoolingPrior(; pe = pool(sw(PinnedChoice())))
        pinned = po.pin_prior_choice(ep, Xp, Fp, nothing, pnl)
        @test !po.pending_choice(pinned)
        @test prior(ep, rdp).mu ≈ prior(pinned, rdp).mu
    end
end
@testset "A prior selects its method by the type of a field, never by a type parameter (#2666)" begin
    # A method that bounds a type parameter of a `@concrete` struct by its position stops
    # matching when a field is added before that parameter, and Julia then picks another
    # method with no error (#2662). So each method dispatches on the struct alone, and passes
    # the field to a method of the same verb that takes it. The tests pin the method of each
    # type of each field, and the route that it takes.
    using Test, PortfolioOptimisers, StableRNGs, StatsBase, Clarabel
    po = PortfolioOptimisers
    rng = StableRNG(2666)
    X = randn(rng, 60, 5) ./ 100
    rd = ReturnsResult(; nx = ["A$i" for i in 1:5], X = X)
    M, V, RR = Matrix{Float64}, Vector{Float64}, typeof(rd)
    # The declared type of argument `k` of the method that `f` selects for `T`.
    arg(f, T, k) = Base.unwrap_unionall(which(f, T).sig).parameters[k + 1]
    EP = EmpiricalPrior
    carry = po.Option{<:po.PriorCarryState}
    @testset "EmpiricalPrior: each verb dispatches on the prior alone" begin
        for ep in (EmpiricalPrior(), EmpiricalPrior(; horizon = 21))
            E = typeof(ep)
            @test arg(prior, Tuple{E, M}, 1) === EP
            @test arg(prior, Tuple{E}, 1) === EP
            @test arg(partial_fit!, Tuple{E, V}, 1) === EP
            @test arg(partial_fit!, Tuple{E, M}, 1) === EP
            @test arg(po.fold_prior_step, Tuple{E, RR, Nothing}, 1) === EP
            @test arg(po.carry_folds, Tuple{E}, 1) === EP
            @test arg(po.prior_forecast_location,
                      Tuple{E, LowOrderPrior, M, Nothing, Nothing}, 1) === EP
            @test arg(po.prior_state_location, Tuple{E, LowOrderPrior, po.PriorCarryState},
                      1) === EP
        end
    end
    @testset "EmpiricalPrior: the type of the horizon selects the method" begin
        @test arg(po.empirical_prior, Tuple{EP, M, Nothing, Nothing, Nothing}, 5) ===
              Nothing
        @test arg(po.empirical_prior, Tuple{EP, M, Nothing, Nothing, Int}, 5) === Number
        @test arg(po.empirical_prior, Tuple{EP, po.PriorCarryState, Nothing}, 3) === Nothing
        @test arg(po.empirical_prior, Tuple{EP, po.PriorCarryState, Int}, 3) === Number
        for H in (Nothing, Int)
            @test arg(po.empirical_partial_fit!,
                      Tuple{EP, V, Nothing, po.PriorCarryState, H}, 1) === EP
            @test arg(po.empirical_partial_fit!,
                      Tuple{EP, V, Nothing, po.PriorCarryState, H}, 5) ===
                  (H === Nothing ? Nothing : Number)
            @test arg(po.empirical_partial_fit!, Tuple{EP, M, Nothing, Nothing, H}, 2) <:
                  po.MatNum
        end
        @test arg(po.prior_forecast_location,
                  Tuple{EP, LowOrderPrior, M, Nothing, Nothing, Nothing}, 6) === Nothing
        @test arg(po.prior_forecast_location,
                  Tuple{EP, LowOrderPrior, M, Nothing, Nothing, Int}, 6) === Number
        @test arg(po.prior_state_location,
                  Tuple{EP, LowOrderPrior, po.PriorCarryState, Nothing}, 4) === Nothing
        @test arg(po.prior_state_location,
                  Tuple{EP, LowOrderPrior, po.PriorCarryState, Int}, 4) === Number
    end
    @testset "EmpiricalPrior: the type of the state selects the route" begin
        buffer = po.AbstractPartialFitState
        for H in (Nothing, Int)
            # No state and the carry state take the carry, and a buffer the refit.
            @test arg(po.empirical_partial_fit!, Tuple{EP, M, Nothing, Nothing, H}, 4) ==
                  carry
            @test arg(po.empirical_partial_fit!,
                      Tuple{EP, V, Nothing, po.PriorCarryState, H}, 4) == carry
            @test arg(po.empirical_partial_fit!,
                      Tuple{EP, M, Nothing, po.SampleBufferState, H}, 4) === buffer
            @test arg(po.empirical_prior, Tuple{EP, po.PriorCarryState, H}, 2) ===
                  po.PriorCarryState
            @test arg(po.empirical_prior, Tuple{EP, po.SampleBufferState, H}, 2) ==
                  po.Option{<:buffer}
            @test arg(po.empirical_prior, Tuple{EP, Nothing, H}, 2) == po.Option{<:buffer}
        end
        for (C, R) in
            ((Nothing, carry), (po.PriorCarryState, carry), (po.SampleBufferState, buffer))
            @test arg(po.fold_prior_step, Tuple{EP, C, RR, Nothing}, 2) == R
            @test arg(po.empirical_carry_folds, Tuple{EP, C}, 2) == R
        end
        # The routes: an unwrapped prior folds into its carry state, and a wrapped one into
        # its buffer, through the matrix, the vector and the returns data forms alike.
        for ep in (EmpiricalPrior(), EmpiricalPrior(; horizon = 21))
            c = partial_fit!(partial_fit!(partial_fit!(ep, X[1:40, :]), X[41, :]),
                             po.port_opt_view(rd, 42:60, :))
            @test isa(c.cache, po.PriorCarryState)
            @test po.carry_folds(ep) && po.carry_folds(c)
            o = po.update_online_estimator(Online(ep))
            o = partial_fit!(partial_fit!(partial_fit!(o, X[1:40, :]), X[41, :]),
                             po.port_opt_view(rd, 42:60, :))
            @test isa(o.cache, po.SampleBufferState)
            @test !po.carry_folds(o)
            # Both answer the batch fit over the same rows.
            b = prior(ep, X)
            @test prior(c).sigma ≈ b.sigma && prior(o).sigma ≈ b.sigma
            @test prior(c).mu ≈ b.mu && prior(o).mu ≈ b.mu
            # The call with no data refuses a prior with no state, on either route.
            @test_throws ArgumentError prior(ep)
        end
    end
    @testset "OpinionPoolingPrior: the type of `pe1` selects the method" begin
        op = OpinionPoolingPrior
        @test arg(po.prior_probability_factory, Tuple{op, V, M, Nothing, Nothing}, 1) === op
        @test arg(po.prior_probability_factory, Tuple{op, V, Int}, 1) === op
        @test arg(po.prior_probability_factory, Tuple{op, V, M, Nothing, Nothing, Nothing},
                  6) === Nothing
        @test arg(po.prior_probability_factory, Tuple{op, V, Int, Nothing}, 4) === Nothing
        @test arg(po.prior_probability_factory, Tuple{op, V, M, Nothing, Nothing, EP},
                  6) === po.AbstractPriorEstimator
        @test arg(po.prior_probability_factory, Tuple{op, V, Int, EP}, 4) ===
              po.AbstractPriorEstimator
        # A pool with no first prior is the factory of the pool, and a pool with one
        # reweights it too.
        w = StatsBase.pweights(fill(1 / 60, 60))
        bare = OpinionPoolingPrior(; pes = [EntropyPoolingPrior()])
        @test isnothing(po.prior_probability_factory(bare, w, X, nothing, nothing).pe1)
        @test isnothing(po.prior_probability_factory(bare, w, 60).pe1)
        nested = OpinionPoolingPrior(; pes = [EntropyPoolingPrior()],
                                     pe1 = EmpiricalPrior(; max_scenarios = 30))
        @test length(po.prior_probability_factory(nested, w, X, nothing, nothing).pe1.me.w) ==
              60
    end
    @testset "Entropy pooling: the type of `opt.alg` selects the method" begin
        D = Dict{Symbol, Any}
        for (A, f, T) in
            ((ExpEntropyPooling, po.entropy_pooling, (V, D, po.OptimEntropyPooling)),
             (LogEntropyPooling, po.entropy_pooling, (V, D, po.OptimEntropyPooling)),
             (ExpEntropyPooling, po.ep_jump_entropy_pooling,
              (V, D, po.VecEPTV, po.JuMPEntropyPooling)),
             (LogEntropyPooling, po.ep_jump_entropy_pooling,
              (V, D, po.VecEPTV, po.JuMPEntropyPooling)))
            n = length(T)
            @test Base.unwrap_unionall(arg(f, Tuple{T...}, n)) ===
                  Base.unwrap_unionall(last(T))
            @test arg(f, Tuple{T..., A}, n + 1) === A
        end
        # Both forms answer one posterior.
        w = fill(1 / 60, 60)
        A = permutedims(X[:, 1])
        epc = Dict{Symbol, Any}(:eq => (A, [0.5 * sum(X[:, 1]) / 60]))
        pe = po.entropy_pooling(w, epc, OptimEntropyPooling(; alg = ExpEntropyPooling()))
        pl = po.entropy_pooling(w, epc, OptimEntropyPooling(; alg = LogEntropyPooling()))
        @test isapprox(pe, pl; rtol = 1e-6)
        # Each method without the algorithm passes its own `opt.alg` on. The two arms differ
        # in the last bits, so the posterior of the entry is the one of the arm of its field,
        # and an entry that passes another algorithm fails here (review of #2694).
        tvs = po.AbstractEntropyPoolingTailView[]
        slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                     check_sol = (; allow_local = true, allow_almost = true),
                     settings = Dict("verbose" => false))
        for (alg, other) in ((ExpEntropyPooling(), LogEntropyPooling()),
                             (LogEntropyPooling(), ExpEntropyPooling()))
            opt = OptimEntropyPooling(; alg = alg)
            q = po.entropy_pooling(w, epc, opt)
            @test q == po.entropy_pooling(w, epc, opt, alg)
            @test q != po.entropy_pooling(w, epc, opt, other)
            jopt = JuMPEntropyPooling(; slv = slv, alg = alg)
            qj = po.ep_jump_entropy_pooling(w, epc, tvs, jopt)
            @test qj == po.ep_jump_entropy_pooling(w, epc, tvs, jopt, alg)
            @test qj != po.ep_jump_entropy_pooling(w, epc, tvs, jopt, other)
        end
    end
    @testset "EmpiricalPrior: each method without the horizon passes its own horizon on" begin
        # The arms of the two horizons give other moments, so the result of the entry is the
        # one of the arm of `pe.horizon` (review of #2694).
        ep = EmpiricalPrior(; horizon = 21)
        b = prior(ep, X)
        @test b.mu == po.empirical_prior(ep, X, nothing, nothing, 21).mu
        @test b.mu != po.empirical_prior(ep, X, nothing, nothing, nothing).mu
        @test po.prior_forecast_location(ep, b, X, nothing, nothing) ==
              po.prior_forecast_location(ep, b, X, nothing, nothing, 21)
        @test po.prior_forecast_location(ep, b, X, nothing, nothing) !=
              po.prior_forecast_location(ep, b, X, nothing, nothing, nothing)
        c = partial_fit!(ep, X)
        pc = prior(c)
        @test pc.mu == po.empirical_prior(c, c.cache, 21).mu
        @test po.prior_state_location(c, pc, c.cache) ==
              po.prior_state_location(c, pc, c.cache, 21)
        @test po.prior_state_location(c, pc, c.cache) !=
              po.prior_state_location(c, pc, c.cache, nothing)
    end
    @testset "EmpiricalPrior: a public verb takes no field of the prior as an argument" begin
        # A public call that passed a state or a horizon other than the field of `pe` would
        # return a wrong result with no error, so the arms of the fields take private names
        # and such a call has no method (ruling J4 of #2694).
        ep = EmpiricalPrior(; horizon = 21)
        c = partial_fit!(ep, X)
        @test_throws MethodError prior(ep, X, nothing, nothing, 21)
        @test_throws MethodError prior(ep, X, nothing, nothing, nothing)
        @test_throws MethodError prior(c, c.cache, 21)
        @test_throws MethodError prior(c, c.cache, nothing)
        @test_throws MethodError prior(ep, nothing, nothing)
        @test_throws MethodError partial_fit!(ep, X, nothing, nothing, 21)
        @test_throws MethodError partial_fit!(c, X, nothing, c.cache, nothing)
        @test_throws MethodError po.carry_folds(c, c.cache)
        @test_throws MethodError po.carry_folds(ep, nothing)
    end
    @testset "SteinShrinkage: the type of `alg` selects the method" begin
        S = SteinShrinkage
        args = (CrossSectionalFactorPrior, po.FactorPriorMoments,
                po.CrossSectionalFactorModel, po.SplitReturnForecast)
        @test arg(po.calibration_rows_message, Tuple{S, args...}, 1) === S
        @test arg(po.calibration_rows_message, Tuple{S, args..., BodnarOkhrinParolya},
                  6) === BodnarOkhrinParolya
        @test arg(po.calibration_rows_message, Tuple{S, args..., BayesStein}, 6) ===
              po.AbstractShrunkExpectedReturnsAlgorithm
        @test arg(po.calibration_rows_message, Tuple{Float64, args...}, 1) === Any
    end
end
