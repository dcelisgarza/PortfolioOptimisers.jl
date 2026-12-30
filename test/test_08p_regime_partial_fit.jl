#=
The checks of this subject are split over the files `test_08p_regime_partial_fit*.jl`, so that each file of the
suite runs in about the same time. This file holds one part of them.

The state of the regime-adjusted recursion now survives a call.

`RegimeAdjustedExpWeightedVariance` already held the whole recursion: a state struct, a mutating
verb over one observation, a read-out, and a forward pass that ties the three together. What it did
not hold was the state itself. The pass built the cache and dropped it, so no estimator was
incremental between calls. Issue #308 decided where the state lives, #699 built the root, and this
file covers the lift: the cache is a field on the estimator, `partial_fit!` folds observations into
it, and `var(ce)` reads it.

The promise the file tests is exactness. An incremental fit that does not reproduce the batch
answer to the last bit is a second estimator wearing the first one's name, so every comparison here
is `isequal` rather than a tolerance.

The last testset is the one negative result. This family does **not** merge two states, and the
testset measures why rather than asserting the refusal alone.
=#
using Test, PortfolioOptimisers, Statistics, StableRNGs, LinearAlgebra

const PO = PortfolioOptimisers

# The five configurations that reach every branch of the recursion: the default, a centred fit, a
# HAC fit, and the two regime methods that are not the default.
const RA_CONFIGS = (RegimeAdjustedExpWeightedVariance(; decay = 0.94, min_obs = 5,
                                                      regime_min_obs = 3),
                    RegimeAdjustedExpWeightedVariance(; decay = 0.9, min_obs = 4,
                                                      regime_min_obs = 2,
                                                      centring = PreCentred()),
                    RegimeAdjustedExpWeightedVariance(; decay = 0.94, min_obs = 5,
                                                      regime_min_obs = 3, hac_lags = 2),
                    RegimeAdjustedExpWeightedVariance(; decay = 0.94, min_obs = 5,
                                                      regime_min_obs = 3,
                                                      regime_method = PO.LogRegimeAdjusted()),
                    RegimeAdjustedExpWeightedVariance(; decay = 0.94, min_obs = 5,
                                                      regime_min_obs = 3,
                                                      regime_method = PO.RootMeanSquaredAdjusted()))

function ra_sample(seed::Integer = 6101)
    X = randn(StableRNG(seed), 60, 4) .* 0.02
    X[40:end, :] .*= 3.0        # a loud regime, so the regime multiplier is not one
    return X
end

@testset "one observation at a time is the fit over the whole sample" begin
    X = ra_sample()
    for ce in RA_CONFIGS
        rows = foldl((c, i) -> partial_fit!(c, view(X, i, :)), axes(X, 1); init = ce)
        # The recursion runs the same operations in the same order either way, so the two agree
        # bit for bit rather than to a tolerance.
        @test isequal(var(rows), var(ce, X))
        # One call over the matrix is the same fit as one call per row.
        @test isequal(var(partial_fit!(ce, X)), var(ce, X))
        # With the observations on the columns, the matrix method reads the other axis.
        @test isequal(var(partial_fit!(ce, permutedims(X); dims = 2)), var(ce, X))
    end
end

@testset "the state survives a call" begin
    X = ra_sample()
    for ce in RA_CONFIGS
        halves = partial_fit!(partial_fit!(ce, X[1:30, :]), X[31:60, :])
        @test isequal(var(halves), var(ce, X))

        # Three blocks of unequal length, so nothing rides on the split being the midpoint.
        thirds = partial_fit!(partial_fit!(partial_fit!(ce, X[1:7, :]), X[8:41, :]),
                              X[42:60, :])
        @test isequal(var(thirds), var(ce, X))

        # A row folded on its own continues a block folded as a matrix.
        mixed = partial_fit!(partial_fit!(ce, X[1:59, :]), view(X, 60, :))
        @test isequal(var(mixed), var(ce, X))
    end
end

#=
Each block that the online fold reads rebuilds the estimator through its keyword constructor
(`rebuild_struct`, #1807). A keyword annotation with bounded type variables inside it,
`Tuple{<:Number, <:Number}`, and the `Union{<:A, <:B, <:C}` of `assert_regime_debias`, made
Julia build the type again on each call: 624 bytes for each rebuild, and 352 bytes more on each
step than the `Accessors.@reset` route that the fold took before (R6 of #1817). The plain
spellings admit the same values, so the rebuild allocates nothing.

The inner constructor of `RegimeAdjustedExpWeightedCovariance` writes each argument of `new` out
(#3005). With `new{...}(fs...)` over a tuple of its 17 fields, a rebuild took 192 bytes, the size
of the object, also where the type parameters were written out. With the arguments written out it
takes none. The type was inferred in each form (#3055).
=#
@testset "A rebuild of the folded estimator allocates nothing" begin
    X = ra_sample()
    allocs(f, x) = (f(x); @allocated f(x))
    rebuild_cache(e) = PO.rebuild_struct(e, (; cache = e.cache))
    for T in (RegimeAdjustedExpWeightedVariance, RegimeAdjustedExpWeightedCovariance)
        e = partial_fit!(T(), X[1:30, :])
        @test allocs(rebuild_cache, e) == 0
        # The pair bound admits every pair of numbers and `nothing`, and refuses the rest.
        @test T(; regime_mult_bounds = (1, 2)).regime_mult_bounds === (1, 2)
        @test isnothing(T(; regime_mult_bounds = nothing).regime_mult_bounds)
        @test_throws TypeError T(; regime_mult_bounds = ("a", "b"))
    end
    debias_check(m) = PO.assert_regime_debias(m, ExactDebias(), :name)
    for m in (FirstMomentRegimeAdjusted(), RootMeanSquaredAdjusted(), LogRegimeAdjusted())
        @test allocs(debias_check, m) == 0
    end
end

#=
The incremental fit of the four second-order sample estimators, issue #700.

The four properties the seam owes, in the order the ticket states them: exactness against the
batch method, associativity of `merge_states`, the `NaN` a state with too few observations
reads, and the guarantee that `partial_fit!` leaves the caller's estimator untouched. The
refusals follow, one per configuration that the batch answer and the Welford accumulator
disagree on.

The last four testsets are the seam-wide rulings of #712, built by #714 and recorded in ADR
0107: each propagation channel does one thing with the state, the value form `partial_fit`
leaves a kept estimator alone, every state copies without aliasing, and a read-out refuses a
state its estimator no longer matches.
=#
@testset "Partial fit: Welford states for the second-order sample estimators" begin
    using Test, PortfolioOptimisers, Statistics, StableRNGs, StatsBase, LinearAlgebra, Dates
    pe = PortfolioOptimisers
    rng = StableRNG(987654321)
    X = randn(rng, 50, 4)
    # Mean 1000 with unit-scale spread is the case Chan, Golub and LeVeque (1983) show the
    # textbook formula loses, and the case prices rather than returns put the library in.
    Xp = X .+ 1000.0
    fold(est, rows) = foldl(partial_fit!, eachrow(rows); init = est)

    @testset "Exactness against the batch method" begin
        me = fold(SimpleExpectedReturns(), X)
        @test isapprox(mean(me), mean(SimpleExpectedReturns(), X; dims = 1); rtol = 1e-14)
        @test mean(me) == mean(SimpleExpectedReturns(), me.cache)

        ve = fold(SimpleVariance(), X)
        @test isapprox(var(ve), var(SimpleVariance(), X; dims = 1); rtol = 1e-13)
        vef = fold(SimpleVariance(; corrected = false), X)
        @test isapprox(var(vef), var(SimpleVariance(; corrected = false), X; dims = 1);
                       rtol = 1e-13)

        gc = fold(GeneralCovariance(), X)
        @test isapprox(cov(gc), cov(GeneralCovariance(), X); rtol = 1e-13)
        gcu = GeneralCovariance(; ce = StatsBase.SimpleCovariance(; corrected = false))
        @test isapprox(cov(fold(gcu, X)), cov(gcu, X); rtol = 1e-13)

        cv = fold(Covariance(), X)
        @test isapprox(cov(cv), cov(Covariance(), X); rtol = 1e-13)
        # A `Covariance` whose inner estimator is a bare `StatsBase.SimpleCovariance`, so the
        # wrapper walk of `partial_fit_corrected` reads the flag through one level fewer.
        cvb = Covariance(; ce = StatsBase.SimpleCovariance(; corrected = true))
        @test isapprox(cov(fold(cvb, X)), cov(cvb, X); rtol = 1e-13)

        # The badly-scaled case. The update about the running mean is what buys this, and
        # the textbook formula is what loses it.
        @test isapprox(cov(fold(Covariance(), Xp)), cov(Covariance(), Xp); rtol = 1e-9)
        @test maximum(abs, cov(fold(Covariance(), Xp)) - cov(Covariance(), Xp)) < 1e-12
        # The fold adds a scaled outer product of one deviation, so the accumulator is
        # exactly symmetric, as a Cholesky factor needs (#2523).
        @test issymmetric(cv.cache.M)
        @test issymmetric(fold(Covariance(), Xp).cache.M)
        @test issymmetric(fold(GeneralCovariance(), Xp).cache.M)
    end

    @testset "The block arm folds the same rows" begin
        # The seam takes two arms per family. A block must answer what the same rows answer
        # one at a time, and `dims = 2` must answer what the transpose answers.
        for (est, batch) in ((SimpleExpectedReturns(), mean), (SimpleVariance(), var),
                             (GeneralCovariance(), cov), (Covariance(), cov))
            @test batch(partial_fit!(est, X)) == batch(fold(est, X))
            @test batch(partial_fit!(est, permutedims(X); dims = 2)) == batch(fold(est, X))
        end
        # Two blocks in sequence answer what one block of both answers.
        two = partial_fit!(partial_fit!(Covariance(), X[1:20, :]), X[21:50, :])
        @test isapprox(cov(two), cov(partial_fit!(Covariance(), X)); rtol = 1e-12)
        @test_throws DomainError partial_fit!(Covariance(), X; dims = 3)
        @test_throws ArgumentError partial_fit!(Covariance(;
                                                           deviation = DownsideDeviation()),
                                                X)
    end

    @testset "Associativity of merge_states" begin
        a = fold(Covariance(), X[1:10, :]).cache
        b = fold(Covariance(), X[11:25, :]).cache
        c = fold(Covariance(), X[26:50, :]).cache
        lhs = pe.merge_states(pe.merge_states(a, b), c)
        rhs = pe.merge_states(a, pe.merge_states(b, c))
        @test lhs.n == rhs.n == 50
        @test isapprox(lhs.mu, rhs.mu; rtol = 1e-12)
        @test isapprox(lhs.M, rhs.M; rtol = 1e-12)
        # Both equal one sequential pass, which is the property that makes a blocked fit and
        # a streamed fit the same estimate.
        seq = fold(Covariance(), X).cache
        @test isapprox(lhs.mu, seq.mu; rtol = 1e-12)
        @test isapprox(lhs.M, seq.M; rtol = 1e-11)

        av = fold(SimpleVariance(), X[1:10, :]).cache
        bv = fold(SimpleVariance(), X[11:50, :]).cache
        mv = pe.merge_states(av, bv)
        seqv = fold(SimpleVariance(), X).cache
        @test mv.n == seqv.n
        @test isapprox(mv.mu, seqv.mu; rtol = 1e-12)
        @test isapprox(mv.M, seqv.M; rtol = 1e-11)

        am = fold(SimpleExpectedReturns(), X[1:10, :]).cache
        bm = fold(SimpleExpectedReturns(), X[11:50, :]).cache
        mm = pe.merge_states(am, bm)
        seqm = fold(SimpleExpectedReturns(), X).cache
        @test mm.n == seqm.n
        @test isapprox(mm.mu, seqm.mu; rtol = 1e-13)
    end

    @testset "Readiness reads NaN" begin
        @test all(isnan,
                  mean(SimpleExpectedReturns(),
                       pe.SimpleExpectedReturnsState(; mu = zeros(4))))
        @test all(isfinite, mean(partial_fit!(SimpleExpectedReturns(), X[1, :])))
        # One observation cannot answer a corrected variance, and answers zero uncorrected.
        @test all(isnan, var(partial_fit!(SimpleVariance(), X[1, :])))
        @test all(iszero, var(partial_fit!(SimpleVariance(; corrected = false), X[1, :])))
        @test all(isnan, cov(partial_fit!(Covariance(), X[1, :])))
        @test all(iszero,
                  cov(partial_fit!(GeneralCovariance(;
                                                     ce = StatsBase.SimpleCovariance(;
                                                                                     corrected = false)),
                                   X[1, :])))
    end

    @testset "The estimator does not change" begin
        base = SimpleVariance()
        one = partial_fit!(base, X[1, :])
        two = partial_fit!(base, X[2, :])
        @test isnothing(base.cache)
        @test one.cache.mu != two.cache.mu
        # Two states built from one estimator share no array, so folding into one cannot
        # move the other.
        @test one.cache.mu !== two.cache.mu
        @test one.cache.M !== two.cache.M

        basec = Covariance()
        onec = partial_fit!(basec, X[1, :])
        twoc = partial_fit!(basec, X[2, :])
        @test isnothing(basec.cache)
        @test onec.cache.mu !== twoc.cache.mu
        @test onec.cache.M !== twoc.cache.M
    end

    @testset "A composite over a fitted inner estimator" begin
        # A transform of a covariance writes no state of its own. It has no one-argument
        # read-out either, because `matrix_processing!` reads `X`, so the composite path
        # this ticket covers is the batch one: a fitted inner estimator must not move it.
        cv = fold(Covariance(), X)
        for outer in (DenoiseCovariance, DetoneCovariance, ProcessedCovariance)
            @test isapprox(cov(outer(; ce = cv), X), cov(outer(; ce = Covariance()), X))
        end
        @test isapprox(cov(PortfolioOptimisersCovariance(; ce = cv), X),
                       cov(PortfolioOptimisersCovariance(; ce = Covariance()), X))
        @test isapprox(cov(CorrelationCovariance(; ce = cv), X),
                       cov(CorrelationCovariance(; ce = Covariance()), X))
    end

    @testset "Refusals" begin
        w = StatsBase.Weights(fill(inv(50), 50))
        # Observation weights describe a fixed sample, so an incremental fit cannot read one.
        @test_throws ArgumentError partial_fit!(SimpleExpectedReturns(; w = w), X[1, :])
        @test_throws ArgumentError partial_fit!(SimpleVariance(; w = w), X[1, :])
        @test_throws ArgumentError partial_fit!(GeneralCovariance(; w = w), X[1, :])
        @test_throws ArgumentError partial_fit!(Covariance(; w = w), X[1, :])
        @test_throws ArgumentError partial_fit!(SimpleVariance(;
                                                               me = SimpleExpectedReturns(;
                                                                                          w = w)),
                                                X[1, :])
        # A centre an incremental fit does not reproduce.
        @test_throws ArgumentError partial_fit!(SimpleVariance(;
                                                               me = MedianExpectedReturns()),
                                                X[1, :])
        # The two refusals of `assert_partial_fittable` keep their own message.
        @test_throws "cannot be fitted incrementally while `w` is set" pe.assert_partial_fittable(SimpleExpectedReturns(),
                                                                                                  w,
                                                                                                  "Probe")
        @test_throws "cannot be fitted incrementally with `me = PortfolioOptimisers.MedianExpectedReturns" pe.assert_partial_fittable(MedianExpectedReturns(),
                                                                                                                                      nothing,
                                                                                                                                      "Probe")
        @test_throws "Set `me = SimpleExpectedReturns()`" pe.assert_partial_fittable(MedianExpectedReturns(),
                                                                                     nothing,
                                                                                     "Probe")
        @test isnothing(pe.assert_partial_fittable(SimpleExpectedReturns(), nothing,
                                                   "Probe"))
        @test isnothing(pe.assert_partial_fittable(nothing, nothing, "Probe"))
        # DownsideDeviation clamps before the covariance, and the clamp reads a whole-sample centre.
        @test_throws ArgumentError partial_fit!(Covariance(;
                                                           deviation = DownsideDeviation()),
                                                X[1, :])
        # Every covariance estimator but `StatsBase.SimpleCovariance`, read through the
        # wrapper walk.
        @test_throws ArgumentError partial_fit!(GeneralCovariance(;
                                                                  ce = Covariance(;
                                                                                  deviation = DownsideDeviation())),
                                                X[1, :])
        @test_throws ArgumentError partial_fit!(Covariance(;
                                                           ce = PortfolioOptimisersCovariance()),
                                                X[1, :])
        # The value form on an estimator with no fold of its own: the state walk finds
        # nothing to copy, and `partial_fit!` gives the refusal that names the wrapper.
        @test_throws ArgumentError partial_fit(MedianExpectedReturns(), X)
        # The one-argument read-out reached before the first fold.
        @test_throws ArgumentError mean(SimpleExpectedReturns())
        @test_throws ArgumentError var(SimpleVariance())
        @test_throws ArgumentError cov(Covariance())
        @test_throws ArgumentError cov(GeneralCovariance())
        # An observation whose length is not the number of assets the state describes.
        @test_throws DimensionMismatch partial_fit!(fold(Covariance(), X), X[1, 1:2])
        @test_throws DimensionMismatch partial_fit!(fold(SimpleVariance(), X), X[1, 1:2])
        @test_throws DimensionMismatch partial_fit!(fold(SimpleExpectedReturns(), X),
                                                    X[1, 1:2])
        # A merge of two states of different families, and of two states over different
        # numbers of assets.
        @test_throws ArgumentError pe.merge_states(fold(Covariance(), X).cache,
                                                   fold(SimpleVariance(), X).cache)
        @test_throws DimensionMismatch pe.merge_states(fold(Covariance(), X).cache,
                                                       fold(Covariance(), X[:, 1:2]).cache)
    end

    @testset "State constructors and validation" begin
        @test pe.SimpleExpectedReturnsState(; mu = zeros(3)).n == 0
        @test pe.SimpleVarianceState(; mu = zeros(3)).M == zeros(3)
        @test pe.CovarianceState(; mu = zeros(3)).M == zeros(3, 3)
        @test_throws DomainError pe.SimpleExpectedReturnsState(; n = -1, mu = zeros(3))
        @test_throws PortfolioOptimisers.IsEmptyError pe.SimpleVarianceState(;
                                                                             mu = Float64[])
        @test_throws PortfolioOptimisers.IsNonFiniteError pe.CovarianceState(;
                                                                             mu = [NaN,
                                                                                   0.0])
        @test_throws DimensionMismatch pe.SimpleVarianceState(; mu = zeros(3), M = zeros(2))
        @test_throws DimensionMismatch pe.CovarianceState(; mu = zeros(3), M = zeros(2, 2))
    end

    @testset "A cache is hidden, and each channel does one thing with it" begin
        cv = fold(Covariance(), X)
        ve = fold(SimpleVariance(), X)
        me = fold(SimpleExpectedReturns(), X)
        gc = fold(GeneralCovariance(), X)
        # The `show_fields` overload holds under the global switch the documentation sets,
        # so no rendered docstring gains a `cache` line. ADR 0105.
        pe.set_show_nothing_fields!(true)
        for est in (cv, ve, me, gc)
            @test !occursin("cache", sprint(show, est))
        end
        pe.set_show_nothing_fields!(false)
        for est in (cv, ve, me, gc)
            @test !occursin("cache", sprint(show, est))
        end
        # A per-name `true` entry overrides the overload in the direction of showing.
        pe.set_show_nothing_fields!(:Covariance, true)
        @test occursin("cache", sprint(show, cv))
        pe.set_show_nothing_fields!(:Covariance, nothing)

        # `cache` carries `@fprop @vprop`, so each channel does one thing with it, and
        # ADR 0107 states which. `factory` carries the state, `port_opt_view` slices it to
        # the selected assets, and `obs_weights_view` drops it.
        @test pe.factory(me).cache === me.cache
        @test isnothing(pe.obs_weights_view(ve, 1:10).cache)
        @test isnothing(pe.obs_weights_view(cv, 1:10).cache)
        @test isnothing(pe.obs_weights_view(me, 1:10).cache)
        @test isnothing(pe.obs_weights_view(gc, 1:10).cache)
        # A `@fprop` field opens the observation channel too (ADR 0107, amended for #1960),
        # so a type with composed children and no weights of its own drops its state and the
        # state of each child. Before #1960 the view was the identity on such a type (#1344).
        poc = fold(PortfolioOptimisersCovariance(), X)
        epr = fold(EmpiricalPrior(), X)
        @test !isnothing(poc.ce.cache) && !isnothing(epr.cache)
        @test isnothing(pe.obs_weights_view(poc, 1:10).ce.cache)
        @test isnothing(pe.obs_weights_view(epr, 1:10).cache)
        @test isnothing(pe.obs_weights_view(poc.ce, 1:10).cache)

        # The slice is exact: the viewed estimator reads what the same estimator reads when
        # it is fitted on the selected columns alone.
        i = [1, 3]
        @test isapprox(cov(pe.port_opt_view(cv, i)), cov(Covariance(), X[:, i]);
                       rtol = 1e-13)
        @test isapprox(var(pe.port_opt_view(ve, i)), var(SimpleVariance(), X[:, i]);
                       rtol = 1e-13)
        @test isapprox(mean(pe.port_opt_view(me, i)),
                       mean(SimpleExpectedReturns(), X[:, i]); rtol = 1e-13)
        @test isapprox(cov(pe.port_opt_view(gc, i)), cov(GeneralCovariance(), X[:, i]);
                       rtol = 1e-13)

        # The slice copies by index rather than viewing, so a fold on the viewed estimator
        # writes into arrays of its own and the estimator it was viewed from is untouched.
        vcv = pe.port_opt_view(cv, i)
        @test vcv.cache.mu !== view(cv.cache.mu, i)
        before = copy(cv.cache.M)
        partial_fit!(vcv, X[1, i])
        @test cv.cache.M == before
    end

    @testset "The value form folds a copy" begin
        # `partial_fit` copies the state and folds the copy, so a kept estimator reads what
        # it read before the call. ADR 0107.
        for (est, readout) in
            ((Covariance(), cov), (SimpleVariance(), var), (SimpleExpectedReturns(), mean),
             (GeneralCovariance(), cov))
            warm = fold(est, view(X, 1:30, :))
            kept = readout(warm)
            fitted = partial_fit(warm, view(X, 31:50, :))
            @test readout(warm) == kept
            @test warm.cache !== fitted.cache
            # The value form and the batch verb answer the same sample.
            @test isapprox(readout(fitted), readout(fold(est, X)); rtol = 1e-13)
        end
        # A cold estimator has no state to copy, and the fold seeds one of its own.
        cold = partial_fit(SimpleVariance(), X)
        @test isapprox(var(cold), var(fold(SimpleVariance(), X)); rtol = 1e-13)
    end

    @testset "The value form folds a copy of every member state" begin
        # A host with no `cache` of its own folds through the states of its members, and the
        # generic method copies the whole tree before the fold, so the kept host reads what
        # it read before the call. Issue #1053.
        rd = ReturnsResult(; nx = ["a", "b", "c", "d"], X = X,
                           ts = Date(2020, 1, 1) .+ Day.(0:49))
        head = ReturnsResult(; nx = rd.nx, X = X[1:30, :], ts = rd.ts[1:30])
        tail = ReturnsResult(; nx = rd.nx, X = X[31:50, :], ts = rd.ts[31:50])
        # A prior that folds `pe`, `ske` and `kte`.
        warm = partial_fit!(HighOrderPriorEstimator(), head)
        kept = prior(warm)
        fitted = partial_fit(warm, tail)
        @test prior(warm).mu == kept.mu
        @test prior(warm).sigma == kept.sigma
        @test size(prior(warm).X, 1) == 30
        @test warm.pe.cache !== fitted.pe.cache
        @test size(prior(fitted).X, 1) == 50
        full = prior(partial_fit!(HighOrderPriorEstimator(), rd))
        @test isapprox(prior(fitted).mu, full.mu; rtol = 1e-13)
        @test isapprox(prior(fitted).kt, full.kt; rtol = 1e-13)
        # Two folds from one warm host do not contaminate each other.
        twin = partial_fit(warm, tail)
        @test twin.pe.cache !== fitted.pe.cache
        @test size(prior(warm).X, 1) == 30
        # A wrapping prior that folds its embedded prior alone, two levels down.
        bl = BlackLittermanPrior(; pe = EmpiricalPrior(),
                                 views = LinearConstraintEstimator(; val = ["a == 0.0001"]),
                                 sets = UniverseSets(; dict = Dict("nx" => rd.nx)))
        warm = partial_fit!(HighOrderPriorEstimator(; pe = bl), head)
        fitted = partial_fit(warm, tail)
        @test size(prior(warm).X, 1) == 30
        @test size(prior(fitted).X, 1) == 50
        @test warm.pe.pe.cache !== fitted.pe.pe.cache
        # A hierarchical optimiser folds `opt.pe` and its own fold context under `opt.cache`.
        warm = partial_fit!(HierarchicalRiskParity(), head)
        fitted = partial_fit(warm, tail)
        @test warm.opt.cache !== fitted.opt.cache
        @test warm.opt.pe.cache !== fitted.opt.pe.cache
        @test size(prior(warm.opt.pe).X, 1) == 30
        @test size(prior(fitted.opt.pe).X, 1) == 50
    end

    @testset "Every state copies without aliasing" begin
        for est in (fold(Covariance(), X), fold(SimpleVariance(), X),
                    fold(SimpleExpectedReturns(), X), fold(GeneralCovariance(), X))
            state = est.cache
            twin = copy(state)
            @test typeof(twin) === typeof(state)
            @test twin !== state
            @test twin.n == state.n
            for name in fieldnames(typeof(state))
                a = getfield(state, name)
                b = getfield(twin, name)
                if isa(a, AbstractArray)
                    @test a == b
                    @test a !== b
                end
            end
        end
    end

    @testset "A read-out refuses a state its estimator no longer matches" begin
        # `factory` carries the state and replaces `w`, so the estimator says weighted and
        # holds a state fitted unweighted. Every read-out refuses. ADR 0107.
        w = StatsBase.Weights(fill(inv(50), 50))
        for (est, readout) in
            ((Covariance(), cov), (SimpleVariance(), var), (SimpleExpectedReturns(), mean),
             (GeneralCovariance(), cov))
            warm = fold(est, X)
            weighted = pe.factory(warm, w)
            @test !isnothing(weighted.cache)
            @test_throws ArgumentError readout(weighted)
        end
    end
end

#=
The incremental fit of the third and fourth co-moments, issue #703.

Four properties are asserted, and they are the four the ticket names: the per-row fit
reproduces the batch number to machine precision, the merge of two states is associative, the
`DownsideDeviation` arm refuses, and the state's element count is written down so a later change that
widens it is visible.

The last four testsets are the seam-wide rulings of #712, built by #714 and recorded in ADR
0107: every state copies without aliasing, the value form `partial_fit` leaves a kept estimator
alone, each propagation channel does one thing with the state, and a read-out refuses a state
its estimator no longer matches.
=#
using Statistics

# Issue 2233. A distance estimator and a distance algorithm of your own that read the
# correlation matrix alone. The `Opt` types add the opt-in, and the others do not. The types
# live at the top level, because a `struct` cannot sit inside a `@testset`.
struct RhoDist2233 <: PortfolioOptimisers.AbstractDistanceEstimator end
struct RhoDist2233Opt <: PortfolioOptimisers.AbstractDistanceEstimator end
struct RhoAlg2233 <: PortfolioOptimisers.AbstractDistanceAlgorithm end
struct RhoAlg2233Opt <: PortfolioOptimisers.AbstractDistanceAlgorithm end
rho_dist2233(rho) = sqrt.(max.((1 .- rho) ./ 2, 0))
function PortfolioOptimisers.distance(::Union{RhoDist2233, RhoDist2233Opt},
                                      rho::PortfolioOptimisers.MatNum, args...; kwargs...)
    return rho_dist2233(rho)
end
function PortfolioOptimisers.distance(::Distance{<:Any, <:Union{RhoAlg2233, RhoAlg2233Opt}},
                                      rho::PortfolioOptimisers.MatNum, args...; kwargs...)
    return rho_dist2233(rho)
end
PortfolioOptimisers.reads_sample_values(::RhoDist2233Opt) = false
PortfolioOptimisers.reads_sample_values(::RhoAlg2233Opt) = false

# Issue 2234. A matrix processing algorithm and a distance estimator of your own that read the
# values of `X` and answer `false` all the same. The library cannot check the answer, so the
# fold lets them through. Each one scales its result by the mean absolute value of `X`, so a
# stand-in of zeros gives a wrong matrix with no error.
struct WrongAlg2234 <: PortfolioOptimisers.AbstractMatrixProcessingAlgorithm end
struct WrongDist2234 <: PortfolioOptimisers.AbstractDistanceEstimator end
function PortfolioOptimisers.matrix_processing_algorithm!(::WrongAlg2234,
                                                          sigma::PortfolioOptimisers.MatNum,
                                                          X::PortfolioOptimisers.MatNum;
                                                          kwargs...)
    sigma .*= 1 + sum(abs, X) / length(X)
    return sigma
end
function PortfolioOptimisers.distance(::WrongDist2234, rho::PortfolioOptimisers.MatNum,
                                      X::PortfolioOptimisers.MatNum; kwargs...)
    return rho_dist2233(rho) .* (1 + sum(abs, X) / length(X))
end
PortfolioOptimisers.reads_sample_values(::WrongAlg2234) = false
PortfolioOptimisers.reads_sample_values(::WrongDist2234) = false

@testset "Higher-moment partial fit" begin
    PO = PortfolioOptimisers

    rng = StableRNG(987654321)
    X = randn(rng, 37, 3)
    N = size(X, 2)

    @testset "Exactness against the batch verb" begin
        cskew_b, V_b = coskewness(Coskewness(), X)
        ske = Coskewness()
        for i in axes(X, 1)
            ske = partial_fit!(ske, X[i:i, :])
        end
        cskew_i, V_i = coskewness(ske)
        @test isapprox(cskew_i, cskew_b; atol = 1e-14)
        @test isapprox(V_i, V_b; atol = 1e-14)
        @test ske.cache.n == size(X, 1)
        @test isapprox(ske.cache.mu, vec(mean(X; dims = 1)); atol = 1e-14)

        ckurt_b = cokurtosis(Cokurtosis(), X)
        kte = Cokurtosis()
        for i in axes(X, 1)
            kte = partial_fit!(kte, X[i:i, :])
        end
        @test isapprox(cokurtosis(kte), ckurt_b; atol = 1e-13)

        # One block is the same answer as one row at a time, and `dims = 2` orients the
        # transpose of the same block.
        @test isapprox(first(coskewness(partial_fit!(Coskewness(), X))), cskew_b;
                       atol = 1e-14)
        @test isapprox(cokurtosis(partial_fit!(Cokurtosis(), X)), ckurt_b; atol = 1e-13)
        @test isapprox(first(coskewness(partial_fit!(Coskewness(), transpose(X); dims = 2))),
                       cskew_b; atol = 1e-14)
        @test isapprox(cokurtosis(partial_fit!(Cokurtosis(), transpose(X); dims = 2)),
                       ckurt_b; atol = 1e-13)

        # The single-observation arm of the interface folds one row at a time.
        ske_v = Coskewness()
        kte_v = Cokurtosis()
        for i in axes(X, 1)
            ske_v = partial_fit!(ske_v, X[i, :])
            kte_v = partial_fit!(kte_v, X[i, :])
        end
        @test isapprox(first(coskewness(ske_v)), cskew_b; atol = 1e-14)
        @test isapprox(cokurtosis(kte_v), ckurt_b; atol = 1e-13)
        # The shift of the merge sums the terms that the entry `(j, i)` swaps in pairs, so
        # the fourth accumulator stays exactly symmetric after every fold (#2523).
        @test issymmetric(kte.cache.M4) && issymmetric(kte_v.cache.M4)
        @test issymmetric(partial_fit!(partial_fit!(Cokurtosis(), X[1:11, :]),
                                       X[12:end, :]).cache.M4)

        # The state read-out equals the read-out through the estimator's own field.
        ske2 = partial_fit!(Coskewness(), X)
        @test first(coskewness(ske2, ske2.cache)) == first(coskewness(ske2))
        kte2 = partial_fit!(Cokurtosis(), X)
        @test cokurtosis(kte2, kte2.cache) == cokurtosis(kte2)
    end

    @testset "Associativity of the merge" begin
        A = X[1:9, :]
        B = X[10:22, :]
        C = X[23:37, :]

        sa = partial_fit!(Coskewness(), A).cache
        sb = partial_fit!(Coskewness(), B).cache
        sc = partial_fit!(Coskewness(), C).cache
        lft = PO.merge_states(PO.merge_states(sa, sb), sc)
        rgt = PO.merge_states(sa, PO.merge_states(sb, sc))
        @test lft.n == rgt.n == size(X, 1)
        @test isapprox(lft.mu, rgt.mu; atol = 1e-14)
        @test isapprox(lft.M2, rgt.M2; atol = 1e-13)
        @test isapprox(lft.M3, rgt.M3; atol = 1e-13)
        @test isapprox(first(coskewness(Coskewness(), lft)),
                       first(coskewness(Coskewness(), X)); atol = 1e-14)

        ka = partial_fit!(Cokurtosis(), A).cache
        kb = partial_fit!(Cokurtosis(), B).cache
        kc = partial_fit!(Cokurtosis(), C).cache
        klft = PO.merge_states(PO.merge_states(ka, kb), kc)
        krgt = PO.merge_states(ka, PO.merge_states(kb, kc))
        @test klft.n == krgt.n == size(X, 1)
        @test isapprox(klft.M3, krgt.M3; atol = 1e-13)
        @test isapprox(klft.M4, krgt.M4; atol = 1e-12)
        @test isapprox(cokurtosis(Cokurtosis(), klft), cokurtosis(Cokurtosis(), X);
                       atol = 1e-13)

        # A merge is refused across families and across asset counts.
        @test_throws ArgumentError PO.merge_states(sa, ka)
        sn = partial_fit!(Coskewness(), X[:, 1:2]).cache
        @test_throws DimensionMismatch PO.merge_states(sa, sn)
    end

    @testset "The plain arms take the active mask, and a folded frame is repaired on its block (#874)" begin
        # A fold loop hands every member a host folds the Asset Panel's active mask. A plain
        # co-moment accepts the keyword, as the plain first order does; refusing it refused
        # the host. An all-active mask leaves the fold as it is, and an inactive cell reads as
        # a non-finite return (#1648).
        amsk = trues(size(X))
        @test cokurtosis(partial_fit!(Cokurtosis(), X; amsk = amsk)) ==
              cokurtosis(partial_fit!(Cokurtosis(), X))
        @test first(coskewness(partial_fit!(Coskewness(), X; amsk = amsk))) ==
              first(coskewness(partial_fit!(Coskewness(), X)))
        ske_m, kte_m, ske_v, kte_v = Coskewness(), Cokurtosis(), Coskewness(), Cokurtosis()
        for i in axes(X, 1)
            ske_m = partial_fit!(ske_m, X[i, :]; amsk = view(amsk, i, :))
            kte_m = partial_fit!(kte_m, X[i, :]; amsk = view(amsk, i, :))
            ske_v = partial_fit!(ske_v, X[i, :])
            kte_v = partial_fit!(kte_v, X[i, :])
        end
        @test first(coskewness(ske_m)) == first(coskewness(ske_v))
        @test cokurtosis(kte_m) == cokurtosis(kte_v)
        # A plain fold over a changing universe answers `NaN` at every cell naming an
        # asset outside the Coverage Universe. The read-out repairs the finite block and
        # leaves the frame, at both orders, rather than handing the frame to LAPACK: the
        # block is the batch verb over the covered columns alone.
        Xg = copy(X)
        Xg[1:5, 2] .= NaN
        keep = [1, 3]
        ckurt = cokurtosis(partial_fit!(Cokurtosis(), Xg))
        blk = isfinite.(LinearAlgebra.diag(ckurt))
        pairs = vec([i in keep && j in keep for i in 1:N, j in 1:N])
        @test blk == pairs
        @test all(isnan, ckurt[.!blk, :]) && all(isnan, ckurt[:, .!blk])
        @test isapprox(ckurt[blk, blk], cokurtosis(Cokurtosis(), Xg[:, keep]); atol = 1e-13)
        cskew, V = coskewness(partial_fit!(Coskewness(), Xg))
        cskew_b, V_b = coskewness(Coskewness(), Xg[:, keep])
        @test isapprox(V[keep, keep], V_b; atol = 1e-14)
        @test all(isnan, V[2, :]) && all(isnan, V[:, 2])
    end

    @testset "The DownsideDeviation arm refuses" begin
        for est in (Coskewness(; deviation = DownsideDeviation()),
                    Cokurtosis(; deviation = DownsideDeviation()))
            err = try
                partial_fit!(est, X)
                nothing
            catch e
                e
            end
            @test isa(err, ArgumentError)
            @test occursin("DownsideDeviation", err.msg)
            @test occursin("clip", err.msg)
        end
    end

    @testset "The configuration refusals" begin
        w = pweights(fill(1 / size(X, 1), size(X, 1)))
        @test_throws ArgumentError partial_fit!(Coskewness(; w = w), X)
        @test_throws ArgumentError partial_fit!(Cokurtosis(; w = w), X)
        @test_throws ArgumentError partial_fit!(Coskewness(;
                                                           me = SimpleExpectedReturns(;
                                                                                      w = w)),
                                                X)
        @test_throws ArgumentError partial_fit!(Cokurtosis(; me = MedianExpectedReturns()),
                                                X)
        # An estimator shown no observation has nothing to read out.
        @test_throws ArgumentError coskewness(Coskewness())
        @test_throws ArgumentError cokurtosis(Cokurtosis())
    end

    @testset "An mp that reads the sample refuses at the fold, and buffers under Online (#713)" begin
        # The read-out gives `mp` a matrix of zeros of the shape of the sample. `LoGo` under a
        # variation of information distance reads the values, so before #713 the batch verb
        # answered and the read-out raised a DomainError about a NaN distance.
        X10 = randn(StableRNG(713), 80, 10) .* 0.02
        mpl = MatrixProcessing(;
                               custom = LoGo(;
                                             de = Distance(;
                                                           transform = VariationOfInformationDistance())))
        ske = Coskewness(; mp = mpl)
        kte = Cokurtosis(; mp = mpl)
        for est in (ske, kte)
            for x in (X10, X10[1, :])
                err = try
                    partial_fit!(est, x)
                    nothing
                catch e
                    e
                end
                @test isa(err, ArgumentError)
                @test occursin("LoGo", err.msg)
                @test occursin("Online", err.msg)
            end
            @test !PO.supports_partial_fit(est)
        end
        @test PO.supports_partial_fit(Coskewness())
        @test PO.supports_partial_fit(Cokurtosis())
        # The answer reads the refusal of `partial_fit!` (#2658).
        wt = StatsBase.Weights(ones(10))
        for (T, kw) in ((Coskewness, (; me = RobustExpectedReturns())),
                        (Coskewness, (; me = SimpleExpectedReturns(; w = wt))),
                        (Coskewness, (; w = wt)), (Cokurtosis, (; me = MedianExpectedReturns())),
                        (Cokurtosis, (; w = wt)), (Covariance, (; me = RobustExpectedReturns())),
                        (Covariance, (; w = wt)), (GeneralCovariance, (; w = wt)))
            @test !PO.supports_partial_fit(T(; kw...))
        end
        @test !PO.supports_partial_fit(SimpleExpectedReturns(; w = wt))
        @test !PO.supports_partial_fit(SimpleVariance(; w = wt))
        @test !PO.supports_partial_fit(SimpleVariance(; me = RobustExpectedReturns()))
        @test PO.supports_partial_fit(SimpleExpectedReturns())
        @test PO.supports_partial_fit(SimpleVariance())
        @test PO.supports_partial_fit(GeneralCovariance())
        @test PO.supports_partial_fit(Covariance())
        @test PO.supports_partial_fit(Covariance(; me = SimpleExpectedReturns()))
        # `Online` keeps the rows, so the step runs and the estimate is the batch one.
        warm = PO.update_online_estimator(Online(ske))
        @test PO.supports_partial_fit(warm)
        @test isapprox(last(coskewness(partial_fit!(warm, X10))),
                       last(coskewness(ske, X10)); atol = 1e-14)
    end

    @testset "supports_partial_fit answers what partial_fit! accepts, under a fixed w and under a buffer (#2669)" begin
        # A reader takes the fold route when the answer is `true`, so an answer that
        # `partial_fit!` refuses raised later, at a call that named no field. A sample buffer
        # that `Online` seeds takes the buffer route, which refits with the weights, so the
        # answer is `true` there with `w` set too.
        X10 = randn(StableRNG(2669), 10, 3)
        w = pweights(fill(0.1, 10))
        accepts = function (est)
            return try
                partial_fit!(est, X10)
                true
            catch e
                isa(e, ArgumentError) || rethrow()
                false
            end
        end
        gcw = GeneralCovariance(; w = w)
        for (wtd, plain) in ((SimpleExpectedReturns(; w = w), SimpleExpectedReturns()),
                             (SimpleVariance(; w = w), SimpleVariance()),
                             (SimpleVariance(; me = SimpleExpectedReturns(; w = w)), SimpleVariance()),
                             (gcw, GeneralCovariance()), (Covariance(; w = w), Covariance()),
                             (Covariance(; ce = gcw), Covariance()),
                             (Covariance(; me = SimpleExpectedReturns(; w = w)), Covariance()),
                             (Coskewness(; w = w), Coskewness()), (Cokurtosis(; w = w), Cokurtosis()),
                             (PortfolioOptimisersCovariance(; ce = Covariance(; ce = gcw)),
                              PortfolioOptimisersCovariance()),
                             (GeodesicShrinkageCovariance(; ce = Covariance(; w = w)),
                              GeodesicShrinkageCovariance()),
                             (GraphicalLassoCovariance(; ce = Covariance(; w = w)), GraphicalLassoCovariance()))
            @test !PO.supports_partial_fit(wtd)
            @test !accepts(wtd)
            warm = PO.update_online_estimator(Online(wtd))
            @test PO.supports_partial_fit(warm)
            @test accepts(warm)
            @test PO.supports_partial_fit(plain)
            @test accepts(plain)
        end
        # A windowed estimator under a `SeedWindow` answers `true` with `w` set, and its fold
        # refuses the weights by name: a refit over the carried rows would cut the window again.
        sw = WindowedExpectedReturns(; window = 5, rule = SeedWindow(),
                                     w = pweights(fill(0.2, 5)))
        @test PO.supports_partial_fit(sw)
        @test_throws "observation weights" partial_fit!(sw, X10)
        # The forecaster of an online selection rule with a fixed `w` takes the refit arm over
        # the rows that the head holds. With `true`, the fold arm raised at the first row.
        mew = SimpleExpectedReturns(; w = pweights([1.0]))
        @test isnothing(PO.forecaster_seed(mew))
        x = 1 .+ X10[1, :]
        @test PO.forecast_relative(mew, PO.forecaster_seed(mew), x, nothing, nothing)[2] ≈ x
        @test isa(PO.forecaster_seed(SimpleExpectedReturns()), PO.ForecasterState)
    end

    @testset "An custom step that reads no value of the sample folds (#2231)" begin
        # The default `LoGo()` reads the correlation matrix alone, so the shape of the sample
        # is enough, and every fold gives the batch answer.
        X10 = randn(StableRNG(2231), 80, 10) .* 0.02
        mpl = MatrixProcessing(; custom = LoGo())
        @test !PO.reads_sample_values(nothing)
        @test !PO.reads_sample_values(LoGo())
        @test !PO.reads_sample_values(LoGo(;
                                           de = DistanceDistance(;
                                                                 transform = CanonicalDistance())))
        @test !PO.reads_sample_values(LoGo(; de = Distance(; transform = LogDistance())))
        @test PO.reads_sample_values(LoGo(;
                                          de = Distance(;
                                                        transform = VariationOfInformationDistance())))
        @test PO.reads_sample_values(LoGo(; de = FeatureDistance()))
        @test PO.supports_shape_processing(mpl)
        @test isnothing(PO.assert_shape_only_matrix_processing(mpl))
        ske = Coskewness(; mp = mpl)
        kte = Cokurtosis(; mp = mpl)
        @test PO.supports_partial_fit(ske)
        @test PO.supports_partial_fit(kte)
        sb, kb = coskewness(ske, X10), cokurtosis(kte, X10)
        s1 = partial_fit!(ske, X10)
        k1 = partial_fit!(kte, X10)
        @test isapprox(first(coskewness(s1)), first(sb); rtol = 1e-12)
        @test isapprox(last(coskewness(s1)), last(sb); rtol = 1e-12)
        @test isapprox(cokurtosis(k1), kb; rtol = 1e-12)
        sr, kr = ske, kte
        for t in axes(X10, 1)
            sr = partial_fit!(sr, X10[t, :])
            kr = partial_fit!(kr, X10[t, :])
        end
        @test isapprox(last(coskewness(sr)), last(sb); rtol = 1e-10)
        # The tensor of 80 row folds equals the batch tensor to 6.1e-16 relative, as it does
        # with no `custom`. `LoGo` inverts the clique blocks of a cokurtosis with a condition
        # number of 2.2e12, so the last bit grows to 4.5e-5 relative (measured 2026-11-21).
        @test isapprox(cokurtosis(kr), kb; rtol = 1e-3)
        # The composite folds the same step through the shape route, which runs the step
        # with no sample.
        ce = PortfolioOptimisersCovariance(; mp = mpl)
        @test PO.supports_partial_fit(ce)
        @test isapprox(cov(partial_fit!(ce, X10)), cov(ce, X10); rtol = 1e-12)
        cr = ce
        for t in axes(X10, 1)
            cr = partial_fit!(cr, X10[t, :])
        end
        @test isapprox(cov(cr), cov(ce, X10); rtol = 1e-12)
        @test isapprox(cor(cr), cor(ce, X10); rtol = 1e-12)
        @test PO.series_folds(PortfolioOptimisersCovariance(; ce = ExpWeightedCovariance(),
                                                            mp = mpl))
        # A step that reads the sample refuses at the composite fold too.
        cev = PortfolioOptimisersCovariance(;
                                            mp = MatrixProcessing(;
                                                                  custom = LoGo(;
                                                                                de = Distance(;
                                                                                              transform = VariationOfInformationDistance()))))
        @test !PO.supports_partial_fit(cev)
        @test !PO.series_folds(cev)
        @test_throws ArgumentError partial_fit!(cev, X10)
        # The variance of a step that reads no value of the sample rests on the observations
        # of `ce.ce`, so it keeps their count.
        vc, vb = PO.variance_count(ce, X10), PO.variance_count(Covariance(), X10)
        @test vc.n == vb.n
        @test vc.m == vb.m
        @test isnothing(PO.variance_count(cev, X10))
    end

    @testset "A distance of your own folds inside LoGo when it states that it reads no sample (#2233)" begin
        X10 = randn(StableRNG(2233), 80, 10) .* 0.02
        # The distance family gives the answer, and `LoGo` reads it from its distance.
        @test !PO.reads_sample_values(Distance(; transform = LogDistance()))
        @test !PO.reads_sample_values(DistanceDistance(; transform = LogDistance()))
        @test !PO.reads_sample_values(DistanceDistance(; transform = CanonicalDistance()))
        @test PO.reads_sample_values(Distance(;
                                              transform = VariationOfInformationDistance()))
        @test PO.reads_sample_values(DistanceDistance(;
                                                      transform = VariationOfInformationDistance()))
        @test PO.reads_sample_values(FeatureDistance())
        @test PO.reads_sample_values(RhoDist2233())
        @test PO.reads_sample_values(RhoAlg2233())
        @test PO.reads_sample_values(Distance(; transform = RhoAlg2233()))
        @test !PO.reads_sample_values(Distance(; transform = RhoAlg2233Opt()))
        @test !PO.reads_sample_values(DistanceDistance(; transform = RhoAlg2233Opt()))
        for (plain, opt) in ((RhoDist2233(), RhoDist2233Opt()),
                             (Distance(; transform = RhoAlg2233()), Distance(; transform = RhoAlg2233Opt())))
            # Without the opt-in, the library cannot see what the distance reads, so the
            # fold refuses and a call with no sample raises.
            mpp = MatrixProcessing(; custom = LoGo(; de = plain))
            @test PO.reads_sample_values(mpp.custom)
            @test_throws ArgumentError partial_fit!(Coskewness(; mp = mpp), X10)
            @test_throws ArgumentError partial_fit!(PortfolioOptimisersCovariance(;
                                                                                  mp = mpp),
                                                    X10)
            @test_throws IsNothingError PO.logo(mpp.custom, cov(X10))
            # With the opt-in, every family folds and gives the batch answer.
            mpo = MatrixProcessing(; custom = LoGo(; de = opt))
            @test !PO.reads_sample_values(mpo.custom)
            ske = Coskewness(; mp = mpo)
            kte = Cokurtosis(; mp = mpo)
            ce = PortfolioOptimisersCovariance(; mp = mpo)
            @test PO.supports_partial_fit(ske)
            @test PO.supports_partial_fit(kte)
            @test PO.supports_partial_fit(ce)
            @test isapprox(last(coskewness(partial_fit!(ske, X10))),
                           last(coskewness(ske, X10)); rtol = 1e-12)
            @test isapprox(cokurtosis(partial_fit!(kte, X10)), cokurtosis(kte, X10);
                           rtol = 1e-12)
            @test isapprox(cov(partial_fit!(ce, X10)), cov(ce, X10); rtol = 1e-12)
            @test isapprox(PO.logo(mpo.custom, cov(X10)),
                           PO.logo(mpo.custom, cov(X10), X10); rtol = 1e-12)
        end
    end

    @testset "A wrong opt-in raises at every read-out, and the shape routes equal the batch (#2234)" begin
        X10 = randn(StableRNG(2234), 80, 10) .* 0.02
        # Each read-out gives the `:custom` step no sample, so a type that reads `X` raises.
        # Before #2234 the higher-moment read-outs gave it zeros and returned a matrix.
        for mpw in (MatrixProcessing(; custom = WrongAlg2234()),
                    MatrixProcessing(; custom = LoGo(; de = WrongDist2234())))
            @test !PO.reads_sample_values(mpw.custom)
            ske = partial_fit!(Coskewness(; mp = mpw), X10)
            kte = partial_fit!(Cokurtosis(; mp = mpw), X10)
            ce = partial_fit!(PortfolioOptimisersCovariance(; mp = mpw), X10)
            @test_throws MethodError coskewness(ske)
            @test_throws MethodError cokurtosis(kte)
            @test_throws MethodError cov(ce)
            # The batch verbs have the sample, so they run the step.
            @test all(isfinite, last(coskewness(Coskewness(; mp = mpw), X10)))
            @test all(isfinite, cokurtosis(Cokurtosis(; mp = mpw), X10))
        end
        # The denoising step reads the ratio `T / N`. A complete fold equals the batch verb.
        mpd = MatrixProcessing(; dn = Denoise())
        ske = Coskewness(; mp = mpd)
        kte = Cokurtosis(; mp = mpd)
        @test isapprox(last(coskewness(partial_fit!(ske, X10))), last(coskewness(ske, X10));
                       rtol = 1e-12)
        @test isapprox(cokurtosis(partial_fit!(kte, X10)), cokurtosis(kte, X10);
                       rtol = 1e-12)
        # A fold over a changing universe gives a frame. The batch verb refuses such a sample
        # and names the route that reduces it to the covered columns, so the block of the
        # frame equals the batch verb over those columns, at every order (#2236). The frame
        # takes 300 rows: at the 80 rows of `X10`, the ratios `T / 10` and `T / 9` leave the
        # same eigenvalues under the edge of the denoising step, so no check could tell them
        # apart.
        Xg = randn(StableRNG(11), 300, 10)
        Xg[1:20, 4] .= NaN
        Tg, Ng = size(Xg)
        keep = setdiff(1:Ng, 4)
        Z = zeros(Tg, Ng)
        kraw = cokurtosis(partial_fit!(Cokurtosis(), Xg))
        kb = isfinite.(LinearAlgebra.diag(kraw))
        @test count(kb) == (Ng - 1)^2
        kfold = cokurtosis(partial_fit!(kte, Xg))
        @test isapprox(kfold[kb, kb], cokurtosis(kte, Xg[:, keep]); rtol = 1e-12)
        Vfold = last(coskewness(partial_fit!(ske, Xg)))
        vb = isfinite.(LinearAlgebra.diag(Vfold))
        @test isapprox(Vfold[vb, vb], last(coskewness(ske, Xg[:, keep])); rtol = 1e-12)
        cpo = PortfolioOptimisersCovariance(; mp = mpd)
        cfold = cov(partial_fit!(cpo, Xg))
        cb = isfinite.(LinearAlgebra.diag(cfold))
        @test isapprox(cfold[cb, cb], cov(cpo, Xg[:, keep]); rtol = 1e-12)
        # The shape and the matrix methods of the block read the same assets.
        @test isapprox(kfold, PO.matrix_processing_block!(mpd, copy(kraw), Z); rtol = 1e-12,
                       nans = true)
        @test isapprox(PO.matrix_processing_block!(mpd, copy(kraw), Tg, Ng),
                       PO.matrix_processing_block!(mpd, copy(kraw), Z); rtol = 1e-12,
                       nans = true)
        # Before #2236 both methods read all `Ng` assets on a cokurtosis frame, and before
        # #2234 the shape method read the `count(kb)` pairs. Both ratios give another matrix,
        # so the checks above tell the rules apart.
        for n in (Ng, count(kb))
            @test !isapprox(PO.matrix_processing!(mpd, kraw[kb, kb], Tg, n), kfold[kb, kb];
                            rtol = 1e-6)
        end
        sraw, Vraw = coskewness(partial_fit!(Coskewness(), Xg))
        @test isapprox(last(coskewness(partial_fit!(ske, Xg))),
                       PO.negative_spectral_coskewness(sraw, Z, mpd); rtol = 1e-12,
                       nans = true)
        # With no sample and no count, the count is `nothing`. A denoising step needs it and
        # raises an error that names it, and a step that reads no count runs.
        @test_throws ArgumentError PO.negative_spectral_coskewness(sraw, nothing, mpd)
        @test isequal(PO.negative_spectral_coskewness(sraw, nothing, nothing),
                      PO.negative_spectral_coskewness(sraw, Z, nothing))
        craw = cov(partial_fit!(PortfolioOptimisersCovariance(), Xg))
        @test isapprox(PO.matrix_processing_block!(mpd, copy(craw), Tg, Ng),
                       PO.matrix_processing_block!(mpd, copy(craw), Z); rtol = 1e-12,
                       nans = true)
        # `block_assets` reads the mask on the asset axis as it is, and the own pair of each
        # asset on the axis of pairs. A pair of two covered assets can be out of the block.
        @test PO.block_assets(BitVector([1, 0, 1]), 3) == BitVector([1, 0, 1])
        pb = trues(9)
        pb[[2, 4, 5, 6, 8]] .= false
        @test PO.block_assets(pb, 3) == BitVector([1, 0, 1])
        pb[3] = false
        @test PO.block_assets(pb, 3) == BitVector([1, 0, 1])
        @test PO.block_assets(kb, Ng) == BitVector(i != 4 for i in 1:Ng)
        @test_throws DimensionMismatch PO.block_assets(trues(4), 3)
    end

    @testset "For one series the merge is Proposition 2.1 of pebay2008" begin
        x = X[:, 1]
        a, b = x[1:15], x[16:end]
        na, nb = length(a), length(b)
        n = na + nb
        d = mean(b) - mean(a)
        Mp(v, p) = sum((v .- mean(v)) .^ p)
        function pebay(p)
            s = Mp(a, p) + Mp(b, p)
            for k in 1:(p - 2)
                s += binomial(p, k) *
                     ((-nb / n)^k * Mp(a, p - k) + (na / n)^k * Mp(b, p - k)) *
                     d^k
            end
            return s + (na * nb / n * d)^p * (1 / nb^(p - 1) - (-1 / na)^(p - 1))
        end
        ka = partial_fit!(Cokurtosis(), reshape(a, :, 1)).cache
        kb = partial_fit!(Cokurtosis(), reshape(b, :, 1)).cache
        m = PO.merge_states(ka, kb)
        @test isapprox(only(m.M3), pebay(3); atol = 1e-12)
        @test isapprox(only(m.M4), pebay(4); atol = 1e-12)
        @test isapprox(only(m.M3), Mp(x, 3); atol = 1e-12)
        @test isapprox(only(m.M4), Mp(x, 4); atol = 1e-12)
    end

    @testset "The state's element count" begin
        ske = partial_fit!(Coskewness(), X)
        kte = partial_fit!(Cokurtosis(), X)
        @test isa(ske.cache, PO.AbstractPartialFitState)
        @test isa(kte.cache, PO.AbstractPartialFitState)
        @test length(ske.cache.mu) == N
        @test length(ske.cache.M2) == N^2
        @test length(ske.cache.M3) == N^3
        @test sum(length, (ske.cache.mu, ske.cache.M2, ske.cache.M3)) == N + N^2 + N^3
        @test length(kte.cache.M4) == N^4
        @test sum(length, (kte.cache.mu, kte.cache.M2, kte.cache.M3, kte.cache.M4)) ==
              N + N^2 + N^3 + N^4
        # The state is the one Result an estimator holds, and it is hidden while it is unset.
        @test isnothing(Coskewness().cache)
        @test :cache ∉ PO.pretty_show_fields(Coskewness())
        @test :cache ∈ PO.pretty_show_fields(ske)
    end

    @testset "Every state copies without aliasing" begin
        ske = partial_fit!(Coskewness(), X)
        kte = partial_fit!(Cokurtosis(), X)
        for state in (ske.cache, kte.cache)
            twin = copy(state)
            @test typeof(twin) === typeof(state)
            @test twin !== state
            @test twin.n == state.n
            for name in fieldnames(typeof(state))
                a = getfield(state, name)
                b = getfield(twin, name)
                if isa(a, AbstractArray)
                    @test a == b
                    @test a !== b
                end
            end
        end
    end

    @testset "The value form leaves the kept estimator alone" begin
        # This family overrides `partial_fit`, because its fold builds a fresh state in
        # either verb, so the generic copy of `M4` buys nothing. ADR 0107.
        warm_ske = partial_fit!(Coskewness(), view(X, 1:20, :))
        warm_kte = partial_fit!(Cokurtosis(), view(X, 1:20, :))
        kept_ske = first(coskewness(warm_ske))
        kept_kte = cokurtosis(warm_kte)

        fitted_ske = partial_fit(warm_ske, X[21:end, :])
        fitted_kte = partial_fit(warm_kte, X[21:end, :])
        @test first(coskewness(warm_ske)) == kept_ske
        @test cokurtosis(warm_kte) == kept_kte
        @test warm_ske.cache !== fitted_ske.cache
        @test warm_kte.cache !== fitted_kte.cache
        # The value form answers the whole sample, to the precision the batch verb does.
        @test isapprox(first(coskewness(fitted_ske)), first(coskewness(Coskewness(), X));
                       atol = 1e-14)
        @test isapprox(cokurtosis(fitted_kte), cokurtosis(Cokurtosis(), X); atol = 1e-14)
        # A cold estimator has no state to copy, and the fold seeds one of its own.
        @test isapprox(cokurtosis(partial_fit(Cokurtosis(), X)),
                       cokurtosis(Cokurtosis(), X); atol = 1e-14)
    end

    @testset "Each channel does one thing with the state" begin
        ske = partial_fit!(Coskewness(), X)
        kte = partial_fit!(Cokurtosis(), X)
        # `factory` carries the state, and `obs_weights_view` drops it. ADR 0107.
        @test PO.factory(ske).cache === ske.cache
        @test PO.factory(kte).cache === kte.cache
        @test isnothing(PO.obs_weights_view(ske, 1:10).cache)
        @test isnothing(PO.obs_weights_view(kte, 1:10).cache)
        # The root drop answers for any state, so a family that adds one owes no method.
        @test isnothing(PO.obs_weights_view(ske.cache, 1:10))
        @test isnothing(PO.obs_weights_view(kte.cache, [2, 5]))

        # `port_opt_view` slices to the selected assets, and the slice is exact: the viewed
        # estimator reads what the same estimator reads over those columns alone.
        i = [1, 3]
        vske = PO.port_opt_view(ske, i)
        vkte = PO.port_opt_view(kte, i)
        @test isapprox(first(coskewness(vske)), first(coskewness(Coskewness(), X[:, i]));
                       atol = 1e-14)
        @test isapprox(cokurtosis(vkte), cokurtosis(Cokurtosis(), X[:, i]); atol = 1e-14)
        @test size(vske.cache.M3) == (length(i), length(i)^2)
        @test size(vkte.cache.M4) == (length(i)^2, length(i)^2)

        # The slice copies by index rather than viewing, so a fold on the viewed estimator
        # writes into arrays of its own.
        before = copy(kte.cache.M4)
        partial_fit!(vkte, X[1:1, i])
        @test kte.cache.M4 == before
    end

    @testset "A read-out refuses a state its estimator no longer matches" begin
        # `factory` carries the state and replaces `w`, so the estimator says weighted and
        # holds a state fitted unweighted. Both read-outs refuse. ADR 0107.
        w = pweights(fill(1 / size(X, 1), size(X, 1)))
        ske = PO.factory(partial_fit!(Coskewness(), X), w)
        kte = PO.factory(partial_fit!(Cokurtosis(), X), w)
        @test !isnothing(ske.cache)
        @test !isnothing(kte.cache)
        @test_throws ArgumentError coskewness(ske)
        @test_throws ArgumentError cokurtosis(kte)
    end

    @testset "The shift is the direct sum about the new centre, and a row fold holds two arrays of the size of M4 (#2228)" begin
        # The shifts add into `out`, so a nonzero `out` checks the add as well as the shift.
        a = randn(StableRNG(2228), N)
        n, mu, M2, M3, z = PO.comoment_block(X)
        M4 = transpose(z) * z
        Yd = X .- transpose(mu .+ a)
        o = ones(1, N)
        zd = kron(o, Yd) .* kron(Yd, o)
        M3d = transpose(Yd) * zd
        M4d = transpose(zd) * zd
        out3 = fill(0.5, size(M3))
        out4 = fill(0.5, size(M4))
        @test PO.shift_comoment3!(out3, n, a, M2, M3) === out3
        @test PO.shift_comoment4!(out4, n, a, M2, M3, M4) === out4
        @test isapprox(out3, M3d .+ 0.5; rtol = 1e-13)
        @test isapprox(out4, M4d .+ 0.5; rtol = 1e-13)

        # Ten terms built as full arrays held about 24 arrays of the size of `M4` per row. The
        # fold now holds the block's own `M4` and the merged one.
        Xw = randn(StableRNG(22), 20, 12)
        kw = partial_fit!(Cokurtosis(), Xw)
        x1 = Xw[1:1, :]
        fold_bytes(k, x) = @allocated partial_fit!(k, x)
        fold_bytes(kw, x1)
        @test fold_bytes(kw, x1) < 3 * sizeof(kw.cache.M4)
    end

    @testset "The shifts refuse an array of the wrong shape before the loop (#2232)" begin
        # The loops index under `@inbounds`, so a wrong shape read or wrote out of bounds.
        a = randn(StableRNG(2232), 3)
        M2, M3, M4 = zeros(3, 3), zeros(3, 9), zeros(9, 9)
        @test_throws DimensionMismatch PO.shift_comoment3!(zeros(3, 9), 2, a, zeros(3, 2),
                                                           M3)
        @test_throws DimensionMismatch PO.shift_comoment3!(zeros(3, 9), 2, a, M2,
                                                           zeros(3, 3))
        @test_throws DimensionMismatch PO.shift_comoment3!(zeros(3, 3), 2, a, M2, M3)
        @test_throws DimensionMismatch PO.shift_comoment4!(zeros(9, 9), 2, a, zeros(2, 2),
                                                           M3, M4)
        @test_throws DimensionMismatch PO.shift_comoment4!(zeros(9, 9), 2, a, M2,
                                                           zeros(3, 3), M4)
        @test_throws DimensionMismatch PO.shift_comoment4!(zeros(9, 9), 2, a, M2, M3,
                                                           zeros(3, 9))
        @test_throws DimensionMismatch PO.shift_comoment4!(zeros(3, 9), 2, a, M2, M3, M4)
        err = try
            PO.shift_comoment4!(zeros(9, 9), 2, a, M2, M3, zeros(3, 9))
        catch e
            e
        end
        @test occursin("size(M4) => (3, 9)", err.msg)
        @test isapprox(PO.shift_comoment3!(zeros(3, 9), 2, a, M2, M3),
                       -2 .* a .* reshape(kron(a, a), 1, 9); rtol = 1e-14)
        @test size(PO.shift_comoment4!(zeros(9, 9), 2, a, M2, M3, M4)) == (9, 9)
    end
end
