#=
A step of `partial_fit!` that throws leaves the estimator that it started from as it was (#3086).

Each part of the online step wrote into the arrays of the state that it got. When a later part of
the step then threw, the caller kept an estimator that was half updated: its next read gave wrong
numbers with no error, and a corrected retry counted the observation twice in one member and once
in the other.

A step now writes into no array that the estimator it started from reads. So each testset takes
one verb, steps it over a warm block and over single rows, and makes a late part of the next step
throw. It then compares three reads, bit for bit: the kept estimator with its read from before the
step, the corrected retry with a stream that never failed, and one more step after the retry.
=#
using PortfolioOptimisers, LinearAlgebra, StableRNGs, Statistics, StatsBase, Clarabel,
      Dates, Serialization, Test
include(joinpath(@__DIR__, "test06c_setup.jl"))

# Members that write their state as the library ones do, and then throw when the switch is on.
# The error is an interrupt, which no check before the fold can refuse.
const FAIL_LATE = Ref(false)
function fail_late(est)
    return FAIL_LATE[] ? throw(InterruptException()) : est
end
Base.@kwdef struct LateCovariance{C} <: PortfolioOptimisers.AbstractCovarianceEstimator
    ce::C = PortfolioOptimisersCovariance()
end
Base.@kwdef struct LateVariance{C} <: PortfolioOptimisers.AbstractVarianceEstimator
    ce::C = SimpleVariance()
end
Base.@kwdef struct LateCoskewness{C} <: PortfolioOptimisers.CoskewnessEstimator
    ce::C = Coskewness()
end
const LateMember = Union{LateCovariance, LateVariance, LateCoskewness}
PortfolioOptimisers.supports_partial_fit(::LateMember) = true
function PortfolioOptimisers.partial_fit!(c::LateMember,
                                          X::PortfolioOptimisers.VecNum_MatNum; kwargs...)
    return fail_late(PortfolioOptimisers.rebuild_struct(c,
                                                        (;
                                                         ce = partial_fit!(c.ce, X;
                                                                           kwargs...))))
end
Statistics.cov(c::LateCovariance; kwargs...) = cov(c.ce; kwargs...)
Statistics.cov(c::LateCovariance, X::AbstractMatrix; kwargs...) = cov(c.ce, X; kwargs...)
PortfolioOptimisers.coskewness(c::LateCoskewness; kwargs...) = coskewness(c.ce; kwargs...)

# A covariance of a caller that keeps its state outside a tree of library states: the state is
# its own type, and the fold writes it in place.
struct OwnState{M} <: PortfolioOptimisers.AbstractPartialFitState
    n::Int
    S::M
end
Base.copy(x::OwnState) = OwnState(x.n, copy(x.S))
Base.@kwdef struct OwnCovariance{C} <: PortfolioOptimisers.AbstractCovarianceEstimator
    cache::C = nothing
end
PortfolioOptimisers.supports_partial_fit(::OwnCovariance) = true
function PortfolioOptimisers.partial_fit!(c::OwnCovariance,
                                          X::PortfolioOptimisers.VecNum_MatNum; kwargs...)
    Y = X isa AbstractVector ? permutedims(X) : X
    st = something(c.cache, OwnState(0, zeros(size(Y, 2), size(Y, 2))))
    st.S .+= transpose(Y) * Y
    return fail_late(OwnCovariance(OwnState(st.n + size(Y, 1), st.S)))
end
Statistics.cov(c::OwnCovariance; kwargs...) = c.cache.S ./ c.cache.n

@testset "A failed step keeps the state of the estimator (#3086)" begin
    PO = PortfolioOptimisers
    T, N = 60, 3
    X = 0.01 .* randn(StableRNG(3_086), T, N) .+ 0.002
    nx = ["a", "b", "c"]
    ts = Date(2_024, 1, 1) .+ Day.(0:(T - 1))
    rd = ReturnsResult(; nx = nx, X = X, ts = ts)
    rows(r) = PO.port_opt_view(rd, r, :)
    # The first asset at the end and the last at the front: the Fold Context refuses the names.
    renamed(r) = ReturnsResult(; nx = nx[[3, 1, 2]], X = X[r, [3, 1, 2]], ts = ts[r])
    late(step) = est -> begin
        FAIL_LATE[] = true
        try
            step(est)
        finally
            FAIL_LATE[] = false
        end
    end
    moments(pe) = (pr = prior(pe); (pr.mu, pr.sigma, pr.X))
    weights(opt) = optimise(opt).w
    # `kept` took a warm block and four single rows, so its Spare State is filled.
    function holds(est, read, step, bad, err; warm = 46, more = 3)
        stream(k) = foldl((e, t) -> partial_fit!(e, step(t:t)), (warm + 1):k;
                          init = partial_fit!(est, step(1:warm)))
        same(a, b) = isequal(read(a), read(b))
        t = warm + more + 1
        kept = stream(t - 1)
        before = deepcopy(read(kept))
        @test_throws err bad(kept, t)
        @test isequal(read(kept), before)
        # A second failure from the same estimator, over a Spare State that the first one wrote.
        @test_throws err bad(kept, t)
        @test isequal(read(kept), before)
        again = partial_fit!(kept, step(t:t))
        @test isequal(read(kept), before)
        @test same(again, stream(t))
        @test same(partial_fit!(again, step((t + 1):(t + 1))), stream(t + 1))
        return kept
    end
    permuted(est, t) = partial_fit!(est, renamed(t:t))

    @testset "Optimiser" begin
        for pe in (EmpiricalPrior(), EmpiricalPrior(; horizon = 1),
                   EmpiricalPrior(; ce = Covariance()),
                   EmpiricalPrior(; me = PriorExpectedReturns(; rule = FoldOnStep())))
            holds(InverseVolatility(; pe = pe), weights, rows, permuted, ArgumentError)
        end
        # The mean and the covariance of the kept prior too, which the weights hide.
        holds(InverseVolatility(), o -> moments(o.pe), rows, permuted, ArgumentError)
    end

    @testset "Pipeline" begin
        holds(Pipeline(; steps = [EmpiricalPrior(), InverseVolatility()]),
              p -> fit(p).ctx.opt.w, rows, permuted, ArgumentError)
    end

    @testset "EmpiricalPrior, every family that writes its state in place" begin
        ces = (PortfolioOptimisersCovariance(), Covariance(), GeneralCovariance(),
               Covariance(; cvg = CoveragePolicy()), ExpWeightedCovariance(),
               RegimeAdjustedExpWeightedCovariance())
        mat(r) = X[r, :]
        bad = (pe, t) -> late(e -> partial_fit!(e, mat(t:t)))(pe)
        for ce in ces
            pe = EmpiricalPrior(; ce = LateCovariance(; ce = ce))
            kept = holds(pe, moments, mat, bad, InterruptException)
            @test isequal(prior(kept).sigma, cov(kept.ce.ce))
        end
        # The state of a caller, which the step copies.
        holds(EmpiricalPrior(; ce = OwnCovariance()), moments, mat, bad, InterruptException)
        # The mean families, before a covariance that throws.
        for me in
            (SimpleExpectedReturns(), SimpleExpectedReturns(; cvg = CoveragePolicy()),
             ExpWeightedExpectedReturns())
            holds(EmpiricalPrior(; me = me, ce = LateCovariance()), moments, mat, bad,
                  InterruptException)
        end
        # A single observation, and the logarithms of a horizon.
        for pe in (EmpiricalPrior(; ce = LateCovariance()),
                   EmpiricalPrior(; ce = LateCovariance(), horizon = 1))
            obs(r) = length(r) == 1 ? X[only(r), :] : X[r, :]
            holds(pe, moments, obs, (e, t) -> late(p -> partial_fit!(p, obs(t:t)))(e),
                  InterruptException)
        end
    end

    @testset "HighOrderPrior, a co-moment that throws" begin
        pe = HighOrderPriorEstimator(; ske = LateCoskewness())
        bad = (e, t) -> late(p -> partial_fit!(p, X[t:t, :]))(e)
        holds(pe, e -> (pr = prior(e); (pr.mu, pr.sigma, pr.kt, pr.sk)), r -> X[r, :], bad,
              InterruptException)
        bad = (e, t) -> late(p -> partial_fit!(p, rows(t:t)))(e)
        holds(pe, e -> (pr = prior(e); (pr.mu, pr.sigma, pr.kt, pr.sk)), rows, bad,
              InterruptException)
    end

    @testset "Blend, the second member throws" begin
        ms = [InverseVolatility(),
              InverseVolatility(; pe = EmpiricalPrior(; ce = LateCovariance()))]
        holds(Blend(; members = ms), weights, rows,
              (b, t) -> late(o -> partial_fit!(o, rows(t:t)))(b), InterruptException)
    end

    @testset "A finaliser with a prior of its own" begin
        slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer)
        cte = CentralityConstraint(; x_src = PriorSource())
        for (pe, fpe) in ((EmpiricalPrior(), EmpiricalPrior(; ce = LateCovariance())),
                          (EmpiricalPrior(; ce = LateCovariance()), EmpiricalPrior()))
            wf = JuMPWeightFinaliser(; slv = slv, cte = cte, pe = fpe)
            holds(InverseVolatility(; pe = pe, wf = wf),
                  o -> (moments(o.pe), moments(o.wf.pe)), rows,
                  (o, t) -> late(p -> partial_fit!(p, rows(t:t)))(o), InterruptException)
        end
    end

    @testset "Online selection head, a row of a block throws" begin
        # The second row of the block has a gap at an asset that the book holds.
        function gap(opt, t)
            G = X[t:(t + 2), :]
            G[2, 1] = NaN
            return partial_fit!(opt, ReturnsResult(; nx = nx, X = G, ts = ts[t:(t + 2)]))
        end
        fme = SimpleExpectedReturns()
        for alg in (ExponentiatedGradient(), NewtonStep(), TopK(; k = 2),
                    ForecastReversion(; me = fme), ExpectationMaximisation(),
                    ConfidenceWeightedMeanReversion(), AdaptiveSubgradient(),
                    FollowTheLeadingHistory(; alg = NewtonStep()),
                    ExpertMixture(; experts = [NewtonStep(), ForecastReversion(; me = fme)]))
            opt = OnlinePortfolioSelection(; alg = alg, strict = true)
            kept = holds(opt, weights, rows, gap, ArgumentError; warm = 4)
            @test PO.held_timestamps(kept) == ts[1:kept.cache.n]
        end
    end

    @testset "CrossSectionalFactorPrior, the last part throws" begin
        # The idiosyncratic correlation folds after the variance and after the factor prior.
        base = synthetic_asset_panel(; n_assets = 12, n_observations = 70, n_industries = 2,
                                     rng = StableRNG(3_063), late_listing_proba = 0.0,
                                     delisting_proba = 0.0, missing_ratio = 0.0).rd
        fac = ["size" =>
                   CompositeExposure(; descriptors = [LogMarketCap()], family = "style")]
        crows(r) = PO.port_opt_view(base, r, :)
        read(pe) = (pr = prior(pe); (pr.mu, pr.sigma))
        bad = (e, t) -> late(p -> partial_fit!(p, crows(t:t)))(e)
        for (ce, ve) in ((LateCovariance(; ce = Covariance()), SimpleVariance()),
                         (LateCovariance(; ce = Covariance()), ExpWeightedVariance()),
                         (Covariance(), LateVariance()))
            pe = CrossSectionalFactorPrior(; minra = 5, factors = fac, t = 0.2, ce = ce,
                                           ve = ve)
            holds(pe, read, crows, bad, InterruptException)
        end
    end

    @testset "A compaction under `max_history`" begin
        # A cap of 8 rows moves the rows of the buffer to the front every few steps. Every
        # estimator of the stream keeps its window until the step after its own.
        opt = InverseVolatility(; pe = Online(EmpiricalPrior(); max_history = 8))
        cap = PO.update_online_estimator(opt)
        window(o) = (b = o.pe.cache; (copy(PO.sample_buffer(b)), copy(o.cache.ts)))
        o = partial_fit!(cap, rows(1:10))
        n = 0
        for t in 11:50
            before = window(o)
            @test_throws ArgumentError permuted(o, t)
            o1 = partial_fit!(o, rows(t:t))
            @test isequal(window(o), before)
            @test window(o1) == (X[(t - 7):t, :], ts[(t - 7):t])
            n += o1.pe.cache.off < o.pe.cache.off
            o = o1
        end
        @test n > 2
        @test isequal(weights(o), weights(partial_fit!(cap, rows(43:50))))
    end

    @testset "The Spare State" begin
        mat(r) = X[r, :]
        steps(pe, r) = foldl((e, t) -> partial_fit!(e, mat(t:t)), r; init = pe)
        warm = partial_fit!(EmpiricalPrior(), mat(1:40))
        a, b = steps(warm, 41:44), steps(warm, 41:45)
        # The first steps do not change the type of the prior, so no step compiles again.
        @test typeof(warm) === typeof(a) === typeof(b)
        # Two sets of arrays swap roles.
        M(e) = e.ce.ce.cache.M
        c = partial_fit!(b, mat(46:46))
        @test M(partial_fit!(c, mat(47:47))) === M(b)
        @test M(c) !== M(b)
        @test all(!isnothing, c.cache.spare)
        # `copy`, `merge_states`, a view and the display act the same with and without it.
        bare = copy(c.cache)
        @test isnothing(bare.spare) && isequal(PO.sample_buffer(bare), X[1:46, :])
        @test isnothing(PO.copy_states(c).cache.spare)
        @test isequal(moments(PO.copy_states(c)), moments(c))
        v = PO.port_opt_view(c, [1, 3])
        @test isnothing(v.cache.spare)
        @test isequal(moments(partial_fit!(v, X[47:47, [1, 3]]))[1],
                      moments(partial_fit!(PO.port_opt_view(PO.copy_states(c), [1, 3]),
                                           X[47:47, [1, 3]]))[1])
        other = partial_fit!(EmpiricalPrior(), mat(47:50))
        m1 = PO.merge_states(c.cache, other.cache)
        m2 = PO.merge_states(bare, copy(other.cache))
        @test isnothing(m1.spare) && isnothing(m2.spare)
        @test isequal(PO.sample_buffer(m1), PO.sample_buffer(m2)) && m1.cmsk == m2.cmsk
        @test sprint(show, c.cache) == sprint(show, bare)
        # A saved state goes on as the state that it was saved from.
        for e in (c, PO.copy_states(c))
            io = IOBuffer()
            serialize(io, e)
            back = deserialize(seekstart(io))
            @test isequal(moments(back), moments(c))
            @test isequal(moments(partial_fit!(back, mat(47:47))),
                          moments(steps(warm, 41:47)))
        end
        # A member that a caller put back from another prior shares no array with the record.
        d = PO.rebuild_struct(c, (; ce = b.ce))
        before = deepcopy(moments(b))
        partial_fit!(d, mat(47:47))
        @test isequal(moments(b), before)
        # A prior that holds a prior keeps no chain of the earlier ones.
        inner = EmpiricalPrior(; me = PriorExpectedReturns(; rule = FoldOnStep()))
        p = foldl((e, t) -> partial_fit!(e, rows(t:t)), 41:45;
                  init = partial_fit!(inner, rows(1:40)))
        @test isnothing(p.cache.spare[1]) && !isnothing(p.cache.spare[2])
        # The other states of the library fold on their own arrays.
        for est in (Coskewness(), Cokurtosis())
            e = partial_fit!(est, mat(1:20))
            @test PO.spare_states(e, nothing) === e
        end
        @test PO.spare_states(1, nothing) == 1
        @test isnothing(PO.fold_member(nothing, nothing, mat(1:2)))
        # A fold of no row returns the estimator, and a step after it changes no array of it.
        ce = partial_fit!(Covariance(), mat(1:20))
        @test PO.fold_spare(ce, nothing, X[1:0, :]) === ce
        ref = deepcopy(cov(ce))
        ce1 = PO.fold_spare(ce, ce, mat(21:23))
        @test isequal(cov(ce), ref)
        @test isequal(cov(ce1), cov(partial_fit!(Covariance(), mat(1:23))))
        @test_throws DimensionMismatch PO.fold_spare(ce, nothing, X[1, 1:2])
        @test_throws DimensionMismatch PO.fold_spare(ce, nothing, mat(1:2);
                                                     active_mask = trues(1, N))
    end

    @testset "A steady stream makes no new accumulator" begin
        W = 0.01 .* randn(StableRNG(1), 90, 200)
        step(pe, t) = partial_fit!(pe, view(W, t:t, :))
        for ce in (PortfolioOptimisersCovariance(), Covariance(; cvg = CoveragePolicy()))
            pe = foldl(step, 61:65;
                       init = partial_fit!(EmpiricalPrior(; ce = ce), W[1:60, :]))
            bytes = minimum(66:85) do t
                r = @timed step(pe, t)
                pe = r.value
                return r.bytes
            end
            @test bytes < sizeof(Float64) * size(W, 2)^2 / 4
        end
    end
end
