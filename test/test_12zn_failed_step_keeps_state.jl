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

# A rule for a delisted asset that keeps its history, and counts the rows at which it runs.
const RULE_ROWS = Ref(0)
struct CountedRule <: PortfolioOptimisers.AbstractCoverageAlgorithm end
function PortfolioOptimisers.fold_inactive!(::CountedRule, state, ::AbstractVector{<:Bool})
    RULE_ROWS[] += 1
    return state
end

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
Base.@kwdef struct LateCoskewness{C} <: PortfolioOptimisers.AbstractCoskewnessEstimator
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
function Statistics.cov(c::LateCovariance, X::PortfolioOptimisers.MatNum; kwargs...)
    return cov(c.ce, X; kwargs...)
end
Statistics.var(c::LateVariance; kwargs...) = var(c.ce; kwargs...)
function Statistics.var(c::LateVariance, X::PortfolioOptimisers.MatNum; kwargs...)
    return var(c.ce, X; kwargs...)
end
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
    # The rows that a selection head keeps for a fallback with a schedule.
    function fallback_rows(opt)
        kept = PO.returns_result(opt.cache.fbr, opt.cache.fbr.X)
        return copy(kept.X), copy(kept.ts)
    end
    # `kept` took a warm block and `more` single rows, so its Spare State is filled. `again` is
    # `kept` after the retry. The step after `again` takes the arrays of `kept`.
    function holds(est, read, step, bad, err; warm = 46, more = 3,
                   fold = (e, r) -> partial_fit!(e, step(r)))
        stream(k) = foldl((e, t) -> fold(e, t:t), (warm + 1):k; init = fold(est, 1:warm))
        same(a, b) = isequal(read(a), read(b))
        t = warm + more + 1
        kept = stream(t - 1)
        before = deepcopy(read(kept))
        @test_throws err bad(kept, t)
        @test isequal(read(kept), before)
        # A second failure from the same estimator, over a Spare State that the first one wrote.
        @test_throws err bad(kept, t)
        @test isequal(read(kept), before)
        again = fold(kept, t:t)
        @test isequal(read(kept), before)
        @test same(again, stream(t))
        @test same(fold(again, (t + 1):(t + 1)), stream(t + 1))
        return (; kept, again)
    end
    permuted(est, t) = partial_fit!(est, renamed(t:t))

    @testset "Optimiser" begin
        for pe in (EmpiricalPrior(), EmpiricalPrior(; horizon = 1),
                   EmpiricalPrior(; ce = Covariance()),
                   EmpiricalPrior(; me = PriorExpectedReturns(; step_rule = FoldOnStep())))
            holds(InverseVolatility(; pe = pe), weights, rows, permuted, ArgumentError)
        end
        # The mean and the covariance of the kept prior too, which the weights hide.
        holds(InverseVolatility(), o -> moments(o.pe), rows, permuted, ArgumentError)
        # The estimator that a walk-forward with a scheduled prior gives back steps its entry.
        opt = InverseVolatility()
        holds(PO.ScheduledOnlineEstimator(; est = opt, entries = (), step = opt), weights,
              rows, permuted, ArgumentError)
        # Under a cap no co-moment folds, and each read fits both over the rows of the buffer.
        pe = HighOrderPriorEstimator(; pe = Online(EmpiricalPrior(); max_history = 20))
        holds(PO.update_online_estimator(InverseVolatility(; pe = pe)),
              o -> (pr = prior(o.pe); (pr.mu, pr.sigma, pr.kt, pr.sk)), rows, permuted,
              ArgumentError)
    end

    @testset "A covariance that reads a Panel Field" begin
        # The carry keeps the labels of each row, and asset 1 moves to another group at row 48.
        M = Matrix{Union{Missing, String}}(repeat(["x" "x" "y"], T))
        M[48:T, 1] .= "y"
        pnl = asset_panel([CategoricalPanelInput(; name = "issuer", vals = M,
                                                 fill = ForwardPanelFill(; val = "none"))];
                          amsk = trues(T, N), emsk = trues(T, N))
        rdp = ReturnsResult(; nx = nx, X = X, ts = ts, pnl = pnl)
        prows(r) = PO.port_opt_view(rdp, r, :)
        function pbad(opt, t)
            rd1 = prows(t:t)
            return partial_fit!(opt,
                                ReturnsResult(; nx = nx[[3, 1, 2]], X = rd1.X, ts = rd1.ts,
                                              pnl = rd1.pnl))
        end
        ce = BlockDiagonalCovariance(; group = "issuer", links = nothing,
                                     min_group_cor = nothing)
        (; kept) = holds(InverseVolatility(; pe = EmpiricalPrior(; ce = ce)),
                         o -> moments(o.pe), prows, pbad, ArgumentError)
        @test size(PO.sample_buffer(kept.pe.cache)) == (49, N)
    end

    @testset "Pipeline" begin
        holds(Pipeline(; steps = [EmpiricalPrior(), InverseVolatility()]),
              p -> fit(p).ctx.opt.w, rows, permuted, ArgumentError)
    end

    @testset "EmpiricalPrior, every family that writes its state in place" begin
        ces = (PortfolioOptimisersCovariance(), Covariance(), GeneralCovariance(),
               Covariance(; cvg = CoveragePolicy()), ExpWeightedCovariance(),
               RegimeAdjustedExpWeightedCovariance(), GeodesicShrinkageCovariance(),
               GraphicalLassoCovariance(), ThresholdedCovariance(; t = 0.1))
        mat(r) = X[r, :]
        bad = (pe, t) -> late(e -> partial_fit!(e, mat(t:t)))(pe)
        for ce in ces
            pe = EmpiricalPrior(; ce = LateCovariance(; ce = ce))
            (; again) = holds(pe, moments, mat, bad, InterruptException)
            @test isequal(prior(again).sigma, cov(again.ce.ce))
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

    @testset "The states that a gap makes" begin
        # The squares over the shared observations start at the first observation that splits the
        # assets. They lie in a `Ref`, and the lags of a HAC adjustment lie in buffers. `held`
        # gives every number of a state, those behind a `Ref` and in a buffer too.
        held(x::Union{AbstractArray{<:Number}, AbstractDict}) = x
        held(x::AbstractArray) = map(held, x)
        held(x::Base.RefValue) = held(x[])
        held(x) = ntuple(i -> held(getfield(x, i)), nfields(x))
        held(x::Union{Nothing, Number}) = x
        squares(c) =
            if c.cache isa PO.CovarianceState
                c.cache.cvg.shared[]
            else
                c.cache.shared[]
            end
        function read(pe)
            c = pe.ce.ce
            return held(pe.me.cache), held(c.cache), mean(pe.me), cov(c)
        end
        # Step 50 throws. Each stream gives the holidays as (row, asset), and the active mask.
        listed = trues(T, N)
        unlisted = trues(T, N)
        unlisted[1:15, 3] .= false
        delisted = copy(unlisted)
        delisted[50:T, 3] .= false
        streams = ((; holidays = [(50, 2)], active = listed, split = false),
                   (; holidays = [(20, 2), (48, 2), (50, 2)], active = unlisted,
                    split = true),
                   (; holidays = [(20, 2), (48, 2)], active = delisted, split = true))
        ew = (; decay = 0.9, min_obs = 3)
        ces = (Covariance(; cvg = CoveragePolicy(; delist = DecayCoverage())),
               Covariance(; cvg = CoveragePolicy(; delist = ResetCoverage())),
               ExpWeightedCovariance(; ew...),
               ExpWeightedCovariance(; ew..., holiday = ScaleHolidayPairs()),
               RegimeAdjustedExpWeightedCovariance(; ew..., hac_lags = 3,
                                                   regime_method = nothing),
               RegimeAdjustedExpWeightedCovariance(; ew..., hac_lags = 3, cor_decay = 0.95,
                                                   holiday = ScaleHolidayPairs(),
                                                   regime_method = nothing))
        for ce in ces, (; holidays, active, split) in streams
            G = ifelse.(active, X, NaN)
            for (t, i) in holidays
                G[t, i] = NaN
            end
            step(pe, r) = partial_fit!(pe, G[r, :]; amsk = active[r, :])
            pe = EmpiricalPrior(; me = SimpleExpectedReturns(; cvg = CoveragePolicy()),
                                ce = LateCovariance(; ce = ce))
            (; kept, again) = holds(pe, read, nothing, (e, t) -> late(p -> step(p, t:t))(e),
                                    InterruptException; fold = step)
            # In the first stream the step that throws is the one that makes the squares.
            @test isnothing(squares(kept.ce.ce)) == !split
            @test !isnothing(squares(again.ce.ce))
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
        # The first member keeps every row for a fallback with a schedule, and it steps before
        # the member that throws.
        fb = TimeDependent([InverseVolatility()]; default = EqualWeighted())
        ms = [OnlinePortfolioSelection(; rule = NewtonStep(), fb = fb), ms[2]]
        (; kept) = holds(Blend(; members = ms),
                         b -> (weights(b), fallback_rows(b.members[1])), rows,
                         (b, t) -> late(o -> partial_fit!(o, rows(t:t)))(b),
                         InterruptException)
        @test fallback_rows(kept.members[1]) == (X[1:49, :], ts[1:49])
    end

    @testset "A finaliser with a prior of its own" begin
        slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer)
        cte = CentralityConstraint(; x_src = PriorSource())
        # A step folds the prior of a finaliser only when that prior holds a state.
        cold(; kw...) = EmpiricalPrior(; cache = PO.PriorCarryState(), kw...)
        for (pe, fpe) in ((EmpiricalPrior(), cold(; ce = LateCovariance())),
                          (EmpiricalPrior(; ce = LateCovariance()), cold()))
            wf = JuMPWeightFinaliser(; slv = slv, cte = cte, pe = fpe)
            holds(InverseVolatility(; pe = pe, wf = wf),
                  o -> (moments(o.pe), moments(o.wf.pe)), rows,
                  (o, t) -> late(p -> partial_fit!(p, rows(t:t)))(o), InterruptException)
        end
    end

    @testset "Online selection head, a row of a block throws" begin
        # The second row of the block has a gap at every asset, so at each one that the book holds.
        function gap(opt, t)
            G = X[t:(t + 2), :]
            G[2, :] .= NaN
            return partial_fit!(opt, ReturnsResult(; nx = nx, X = G, ts = ts[t:(t + 2)]))
        end
        fme = SimpleExpectedReturns()
        for alg in (ExponentiatedGradient(), NewtonStep(), TopK(; k = 2),
                    ForecastReversion(; me = fme), ExpectationMaximisation(),
                    ConfidenceWeightedMeanReversion(), AdaptiveSubgradient(),
                    FollowTheLeadingHistory(; rule = NewtonStep()),
                    ExpertMixture(; experts = [NewtonStep(), ForecastReversion(; me = fme)]))
            opt = OnlinePortfolioSelection(; rule = alg, strict = true)
            (; kept) = holds(opt, weights, rows, gap, ArgumentError; warm = 4)
            @test PO.held_timestamps(kept) == ts[1:kept.cache.n]
        end
        # The head keeps every row for a fallback with a schedule.
        fb = TimeDependent([InverseVolatility()]; default = EqualWeighted())
        opt = OnlinePortfolioSelection(; rule = NewtonStep(), strict = true, fb = fb)
        (; kept) = holds(opt, o -> (weights(o), fallback_rows(o)), rows, gap, ArgumentError;
                         warm = 4)
        @test fallback_rows(kept) == (X[1:7, :], ts[1:7])
    end

    @testset "CrossSectionalFactorPrior, the last part throws" begin
        # The idiosyncratic correlation folds after the variance and after the factor prior.
        base = synthetic_asset_panel(; n_assets = 12, n_observations = 70, n_industries = 2,
                                     rng = StableRNG(3_063), late_listing_proba = 0.0,
                                     delisting_proba = 0.0, missing_ratio = 0.0).rd
        fac = ["size" =>
                   CompositeExposure(; descriptors = [LogMarketCap()], family = "style")]
        crows(r) = PO.port_opt_view(base, r, :)
        # The two variance histories of the state too, which the correlation can hide.
        function read(pe)
            pr = prior(pe)
            return pr.mu, pr.sigma, copy(pe.cache.vs), copy(pe.cache.vp)
        end
        bad = (e, t) -> late(p -> partial_fit!(p, crows(t:t)))(e)
        thr(ce) = ThresholdedCovariance(; ce = ce, t = 0.2)
        late_ce = LateCovariance(; ce = Covariance())
        # Under `PreCentred` the correlation reads the variance of the warm-up too.
        early = ExpWeightedVariance(; centring = PreCentred())
        for (ce, ve) in
            ((thr(late_ce), SimpleVariance()), (thr(late_ce), ExpWeightedVariance()),
             (late_ce, early), (thr(Covariance()), LateVariance()))
            pe = CrossSectionalFactorPrior(; min_assets = 5, factors = fac, ce = ce,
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
        for fails in (false, true)
            o = partial_fit!(cap, rows(1:10))
            n = 0
            for t in 11:50
                before = window(o)
                if fails
                    @test_throws ArgumentError permuted(o, t)
                end
                o1 = partial_fit!(o, rows(t:t))
                @test isequal(window(o), before)
                @test window(o1) == (X[(t - 7):t, :], ts[(t - 7):t])
                # The step that throws wrote its row, so each retry copies the window.
                @test !fails || o1.pe.cache.X !== o.pe.cache.X
                n += o1.pe.cache.off < o.pe.cache.off
                o = o1
            end
            @test fails || n > 2
            @test isequal(weights(o), weights(partial_fit!(cap, rows(43:50))))
        end
    end

    # Whether a call throws the error of an estimator whose arrays a later step wrote over.
    function refuses(f)
        err = try
            f()
        catch e
            e
        end
        return isa(err, ArgumentError) && occursin("wrote over the arrays", err.msg)
    end

    @testset "An estimator whose arrays a later step wrote over refuses each use" begin
        four(pe) = (pr = prior(pe); (pr.mu, pr.sigma, pr.kt, pr.sk))
        ms = [InverseVolatility(), InverseVolatility(; pe = EmpiricalPrior(; horizon = 1))]
        cases = ((EmpiricalPrior(), moments), (InverseVolatility(), weights),
                 (Pipeline(; steps = [EmpiricalPrior(), InverseVolatility()]),
                  p -> fit(p).ctx.opt.w), (Blend(; members = ms), weights),
                 (HighOrderPriorEstimator(), four),
                 (EmpiricalPrior(; me = PriorExpectedReturns(; step_rule = FoldOnStep())),
                  moments))
        for (est, read) in cases
            step(e, r) = partial_fit!(e, rows(r))
            stream(k) = foldl((e, t) -> step(e, t:t), 41:k; init = step(est, 1:40))
            same(e, k) = isequal(read(e), read(stream(k)))
            a = stream(44)
            b = step(a, 45:45)
            # The estimator from one step ago reads, copies and steps.
            @test same(a, 44) && same(b, 45)
            @test same(PO.copy_states(a), 44) && same(partial_fit(a, rows(45:45)), 45)
            # The second step from one estimator takes the arrays of the result of the first.
            b2 = step(a, 45:45)
            @test refuses(() -> read(b)) && same(a, 44) && same(b2, 45)
            c = step(b2, 46:46)
            @test same(b2, 45) && same(c, 46)
            # `a` is from two steps ago now. A refused step appends no row over one of `c`.
            for old in (a, b),
                use in (read, PO.copy_states, e -> step(e, 45:45),
                        e -> partial_fit(e, rows(45:45)))

                @test refuses(() -> use(old))
            end
            @test same(c, 46) && same(step(c, 47:47), 47)
        end
    end

    @testset "Two steps from one estimator keep their own rows" begin
        # The second step takes no member array here, so no result is refused. The rows lie in
        # the buffer of the prior, in the Fold Context and in the buffer of a selection head.
        refits = EmpiricalPrior(; me = MedianExpectedReturns(), ce = OwnCovariance())
        online(est) = PO.update_online_estimator(est)
        capped = online(Online(EmpiricalPrior(); max_history = 30))
        fb = TimeDependent([InverseVolatility()]; default = EqualWeighted())
        head = OnlinePortfolioSelection(; rule = NewtonStep(), fb = fb)
        host(o) = (weights(o), copy(PO.held_timestamps(o)))
        cases = ((refits, moments), (online(Online(EmpiricalPrior())), moments),
                 (capped, moments),
                 (online(InverseVolatility(; pe = Online(EmpiricalPrior()))), host),
                 (head, o -> (host(o), fallback_rows(o))), (EqualWeighted(), host))
        for (est, read) in cases
            step(e, r) = partial_fit!(e, rows(r))
            stream(k) = foldl((e, t) -> step(e, t:t), 41:k; init = step(est, 1:40))
            # After a stream, after a copy, and after a first block.
            for (a, t) in
                ((stream(44), 45), (PO.copy_states(stream(44)), 45), (stream(40), 41))
                before = deepcopy(read(a))
                right = deepcopy(read(stream(t)))
                b = step(a, t:t)
                d = step(b, (t + 1):(t + 1))
                last_d = deepcopy(read(d))
                # Other rows, so that a shared row shows, and the same row again.
                c = step(a, (t + 9):(t + 10))
                @test isequal(read(b), right) && isequal(read(d), last_d)
                @test isequal(read(a), before) && !isequal(read(c), right)
                @test isequal(read(step(a, t:t)), right)
            end
        end
        # The moments of the members and the rows are both right in the first steps of a prior.
        a = partial_fit!(EmpiricalPrior(), X[1:40, :])
        b = partial_fit!(a, X[41:41, :])
        c = partial_fit!(a, X[50:50, :])
        @test prior(b).X == X[1:41, :] && prior(c).X == X[[1:40; 50], :]
        # The newest buffer appends in place, and an older one copies.
        s = partial_fit!(partial_fit!(PO.SampleBufferState(), X[1:9, :]), X[10:10, :])
        n1 = partial_fit!(s, X[11:11, :])
        n2 = partial_fit!(s, X[12:12, :])
        @test n1.X === s.X && n1.tip === s.tip && n2.X !== s.X
        @test PO.sample_buffer(n1) == X[1:11, :] && PO.sample_buffer(n2) == X[[1:10; 12], :]
        @test partial_fit!(n1, X[12:12, :]).X === s.X
        @test !occursin("tip", sprint(show, MIME"text/plain"(), s))
        # A vector of the caller takes no entry.
        v = [1, 2]
        w = PO.fold_column(v, [3], nothing)
        @test w == 1:3 && v == 1:2
        @test PO.fold_column(w, [4], nothing) == 1:4 &&
              PO.fold_column(w, [5], nothing) == [1, 2, 3, 5]
    end

    @testset "What ends the lease on the arrays, and what does not" begin
        mat(r) = X[r, :]
        steps(pe, r) = foldl((e, t) -> partial_fit!(e, mat(t:t)), r; init = pe)
        warm(pe = EmpiricalPrior()) = partial_fit!(pe, mat(1:40))
        a = steps(warm(), 41:44)
        b = partial_fit!(a, mat(45:45))
        c = partial_fit!(b, mat(46:46))
        @test !any(PO.owns_arrays, a.cache.lease) && all(PO.owns_arrays, b.cache.lease)
        # The state alone. A refused fold appends no row over one that `b` holds.
        for use in (copy, s -> partial_fit!(s, mat(45:45)), s -> partial_fit!(s, X[45, :]),
                    s -> PO.merge_states(s, c.cache), s -> PO.merge_states(c.cache, s))
            @test refuses(() -> use(a.cache))
        end
        @test isequal(moments(b), moments(steps(warm(), 41:45)))
        # A view keeps the lease of a state that lost its arrays. A batch call reads no state.
        v = PO.port_opt_view(a, [1, 3])
        @test refuses(() -> prior(v))
        @test isequal(prior(v, X[:, [1, 3]]).sigma,
                      prior(EmpiricalPrior(), X[:, [1, 3]]).sigma)
        # A view of a state that owns its arrays has arrays of its own, which no step takes.
        v = PO.port_opt_view(b, [1, 3])
        before = deepcopy(moments(v))
        steps(c, 47:49)
        @test refuses(() -> prior(b)) && isequal(moments(v), before)
        # A step that throws took the arrays of the estimator from before the one it got.
        late_pe = EmpiricalPrior(; ce = LateCovariance())
        a = steps(warm(late_pe), 41:44)
        b = partial_fit!(a, mat(45:45))
        @test isequal(moments(a), moments(steps(warm(late_pe), 41:44)))
        @test_throws InterruptException late(e -> partial_fit!(e, mat(46:46)))(b)
        @test refuses(() -> prior(a))
        @test isequal(moments(steps(b, 46:47)), moments(steps(warm(late_pe), 41:47)))
        # Members that take no array of an earlier step leave each estimator of a stream right:
        # a mean that fits the rows again, and a covariance whose state the step copies.
        own = EmpiricalPrior(; me = MedianExpectedReturns(), ce = OwnCovariance())
        s = accumulate((e, t) -> partial_fit!(e, mat(t:t)), 41:46; init = warm(own))
        for (e, k) in zip(s, 41:46)
            @test isequal(moments(e), moments(steps(warm(own), 41:k)))
        end
        # A step whose rows all have a gap folds no row, so the covariance keeps its arrays and
        # both estimators read them. A later step takes them from both.
        fixed = EmpiricalPrior(; me = MedianExpectedReturns())
        a = steps(warm(fixed), 41:43)
        g = partial_fit!(a, mat(44:44); gaps = [true])
        @test g.ce === a.ce && g.cache.lease[2] === a.cache.lease[2]
        b = partial_fit!(g, mat(45:45))
        @test isequal(prior(a).sigma, prior(g).sigma)
        c = partial_fit!(b, mat(46:46))
        @test refuses(() -> prior(a)) && refuses(() -> prior(g))
        @test isequal(prior(b).sigma,
                      prior(partial_fit!(steps(warm(fixed), 41:43), mat(45:45))).sigma)
        # Two estimators that one file holds share the counter after the load.
        io = IOBuffer()
        serialize(io, (b, c))
        b1, c1 = deserialize(seekstart(io))
        @test isequal(moments(b1), moments(b)) && isequal(moments(c1), moments(c))
        d1 = partial_fit!(c1, mat(47:47))
        @test refuses(() -> prior(b1)) && all(PO.owns_arrays, b.cache.lease)
        @test isequal(moments(d1), moments(partial_fit!(c, mat(47:47))))
    end

    @testset "The Spare State" begin
        mat(r) = X[r, :]
        # Each stream starts from a copy, because the second step of a stream writes over the
        # arrays of the estimator that the stream started from.
        steps(pe, r) = foldl((e, t) -> partial_fit!(e, mat(t:t)), r;
                             init = PO.copy_states(pe))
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
        # The type of each leased field follows from its name, so a step builds no wrapper whose
        # type only the run knows.
        leased = PO.SpareArrays(c.ce, PO.ArrayLease())
        function accumulator(spare)
            field = PortfolioOptimisers.spare_field
            return field(field(field(spare, :ce), :cache), :M)
        end
        @test (@inferred accumulator(leased)).x === M(c)
        # The loops over the fields know the type of each field too. So a leased state costs no
        # more than the wrapper of each field and a new lease above a plain one.
        counted = partial_fit!(Covariance(; cvg = CoveragePolicy()), mat(1:40))
        plain = PO.copy_states(counted)
        held = PO.SpareArrays(PO.copy_states(counted), PO.ArrayLease())
        function bytes(spare)
            PO.spare_states(counted, spare)
            return minimum(_ -> @allocated(PO.spare_states(counted, spare)), 1:5)
        end
        @test bytes(held) <= bytes(plain) + 640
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
        # A caller can put a member of the record back into the prior. The step then has the
        # arrays of the member as the spare ones too, and it writes into new ones.
        d = PO.rebuild_struct(c, (; ce = c.cache.spare[2].x))
        before = deepcopy(moments(d))
        partial_fit!(d, mat(47:47))
        @test isequal(moments(d), before)
        # A prior that holds a prior keeps no chain of the earlier ones.
        inner = EmpiricalPrior(; me = PriorExpectedReturns(; step_rule = FoldOnStep()))
        p = foldl((e, t) -> partial_fit!(e, rows(t:t)), 41:45;
                  init = partial_fit!(inner, rows(1:40)))
        @test isnothing(p.cache.spare[1]) && !isnothing(p.cache.spare[2])
        # The other states of the library fold on their own arrays.
        for est in (Coskewness(), Cokurtosis())
            e = partial_fit!(est, mat(1:20))
            @test PO.spare_states(e, nothing) === e
        end
        # A buffer appends after the rows that it holds, and a prior keeps the promise itself.
        buf = partial_fit!(PO.SampleBufferState(), mat(1:5))
        me = PriorExpectedReturns()
        @test PO.spare_state(buf, nothing) === buf && PO.spare_states(me, nothing) === me
        @test PO.spare_states(1, nothing) == 1
        @test isnothing(PO.fold_comoment(nothing, PO.SampleBufferState(), mat(1:2)))
        # The tables of bias factors of a regime covariance go into the spare ones too.
        tables(store::AbstractVector) = (store,)
        tables(store) = filter(v -> isa(v, AbstractVector),
                               ntuple(i -> getfield(store, i), nfields(store)))
        for target in (PortfolioTarget(), MahalanobisTarget(), DiagonalTarget())
            ce = RegimeAdjustedExpWeightedCovariance(; decay = 0.9, cor_decay = 0.95,
                                                     min_obs = 3, regime_target = target)
            old = partial_fit!(ce, mat(1:48))
            now = partial_fit!(PO.copy_states(old), mat(49:49))
            before = deepcopy(tables(now.cache.bias))
            next = PO.fold_spare(now, old, mat(50:50))
            @test isequal(tables(now.cache.bias), before) && any(!isempty, before)
            @test all(splat(===), zip(tables(next.cache.bias), tables(old.cache.bias)))
            @test isequal(cov(next), cov(partial_fit!(ce, mat(1:50))))
        end
        # A fold of no row returns the estimator, and a step after it changes no array of it.
        ce = partial_fit!(Covariance(), mat(1:20))
        @test PO.fold_spare(ce, nothing, X[1:0, :]) === ce
        ref = deepcopy(cov(ce))
        ce1 = PO.fold_spare(ce, ce, mat(21:23))
        @test isequal(cov(ce), ref)
        @test isequal(cov(ce1), cov(partial_fit!(Covariance(), mat(1:23))))
        @test_throws DimensionMismatch PO.fold_spare(ce, nothing, X[1, 1:2])
        @test_throws DimensionMismatch PO.fold_spare(ce, nothing, mat(1:2);
                                                     amsk = trues(1, N))
    end

    @testset "A counted fold reads the old pairs and writes the spare ones" begin
        # The fold into the spare arrays takes each pair once, and a pair of a missing asset goes
        # over as it is. It copies the state only at a row where an asset leaves the universe. The
        # stream holds a row of each kind, a row with no valid asset, an asset that lists late, and
        # one that leaves and lists again. A loop takes many of 40 entries at once, and none of 6.
        fields(s) = (s.n, s.mu, s.M, s.cvg.nu, s.cvg.centre, s.cvg.active, s.cvg.stale,
                     isnothing(s.cvg.shared) ? nothing : s.cvg.shared[])
        R = 60
        for K in (6, 40)
            rng = StableRNG(30_861)
            Y = 0.01 .* randn(rng, R, K)
            Y[rand(rng, R, K) .< 0.1] .= NaN
            Y[20:25, :] = 0.01 .* randn(rng, 6, K)
            Y[30, :] .= NaN
            active = trues(R, K)
            active[1:8, 2] .= false
            active[35:42, 3] .= false
            for alg in (ResetCoverage(), DecayCoverage(), ExpireCoverage(5)),
                rule in (SharedRowVariance(), OwnRowVariance())

                ce = Covariance(;
                                cvg = CoveragePolicy(; delist = alg, pair_variance = rule))
                for amsk in (nothing, active), first_shared in (false, true)
                    # A stream that starts with full rows makes the shared squares later.
                    Z = first_shared ? Y : vcat(Y[20:25, :], Y[1:(R - 6), :])
                    kw(t) = isnothing(amsk) ? (;) : (; amsk = view(amsk, t, :))
                    one = partial_fit!(ce, view(Z, 1, :); kw(1)...)
                    alone, now, old = one, PO.copy_states(one), nothing
                    same, kept = true, true
                    for t in 2:R
                        before = deepcopy(fields(now.cache))
                        next = PO.fold_spare(now, old, view(Z, t, :); kw(t)...)
                        alone = partial_fit!(alone, view(Z, t, :); kw(t)...)
                        same &= isequal(fields(next.cache), fields(alone.cache))
                        kept &= isequal(fields(now.cache), before)
                        now, old = next, now
                    end
                    @test same
                    @test kept
                end
            end
        end
    end

    @testset "A row with a gap copies no state (#3222)" begin
        # The rule of a delisted asset writes into the state before the fold, so the step copies
        # the state for it. The rule runs only at the row where an asset leaves, and thus so does
        # the copy: not at a holiday, and not at the later rows of an inactive asset.
        X = 0.01 .* randn(StableRNG(3_222), 12, 5)
        X[3:4, 1] .= NaN
        active = trues(12, 5)
        active[7:9, 2] .= false
        ce = Covariance(; cvg = CoveragePolicy(; delist = CountedRule()))
        step((c, old), t) = (PO.fold_spare(c, old, X[t, :]; amsk = active[t, :]), c)
        pair = (partial_fit!(ce, X[1, :]; amsk = active[1, :]), nothing)
        RULE_ROWS[] = 0
        runs = map(2:12) do t
            pair = step(pair, t)
            return RULE_ROWS[]
        end
        @test runs == [t < 7 ? 0 : 1 for t in 2:12]
    end

    @testset "A steady stream makes no new accumulator" begin
        # An accumulator is one number for each pair of assets, so a step that makes a new one
        # costs the bytes of that matrix at least. The other arrays of a step hold one number for
        # each asset, or for each asset and lag. So the bound is the size of one accumulator.
        W = 0.01 .* randn(StableRNG(1), 90, 200)
        accumulator = sizeof(eltype(W)) * size(W, 2)^2
        # The gap splits the assets, so the state holds the squares over the shared observations.
        G = copy(W)
        G[50, 1:20] .= NaN
        # The least bytes of a step, which holds no compilation and no growth of a buffer.
        function least_bytes(step, est, rows)
            return minimum(rows) do t
                r = @timed step(est, t)
                est = r.value
                return r.bytes
            end
        end
        cvg = CoveragePolicy()
        for (ce, Y) in
            ((PortfolioOptimisersCovariance(), W), (GeodesicShrinkageCovariance(), W),
             (GraphicalLassoCovariance(), W),
             (ThresholdedCovariance(; ce = Covariance()), W), (Covariance(; cvg = cvg), W),
             (Covariance(; cvg = cvg), G))
            step(pe, t) = partial_fit!(pe, view(Y, t:t, :))
            me = SimpleExpectedReturns(; cvg = cvg)
            pe = foldl(step, 61:65;
                       init = partial_fit!(EmpiricalPrior(; me = me, ce = ce), Y[1:60, :]))
            @test least_bytes(step, pe, 66:85) < accumulator
        end
        # A fold of the exponentially weighted families makes matrices of its own. The Spare
        # State takes the arrays of the state, so it adds no matrix to those of a fold in place.
        # An asset lists late, one leaves the universe, and the gap is a holiday of the others.
        active = trues(size(G))
        active[1:30, 21] .= false
        active[55:90, 22] .= false
        ew = (; decay = 0.9, min_obs = 3)
        hac = (; ew..., hac_lags = 3, regime_method = nothing)
        for ce in (Covariance(; cvg = cvg), ExpWeightedCovariance(; ew...),
                   RegimeAdjustedExpWeightedCovariance(; ew...),
                   RegimeAdjustedExpWeightedCovariance(; hac...),
                   RegimeAdjustedExpWeightedCovariance(; hac..., cor_decay = 0.95,
                                                       holiday = ScaleHolidayPairs()))
            row(t) = (view(G, t, :), (; amsk = view(active, t, :)))
            in_place(c, t) = ((x, kw) = row(t); partial_fit!(c, x; kw...))
            # The pair holds the estimator and the one before it, which gives its arrays.
            spare((c, old), t) = ((x, kw) = row(t); (PO.fold_spare(c, old, x; kw...), c))
            warm = partial_fit!(ce, G[1:60, :]; amsk = active[1:60, :])
            both = foldl(spare, 61:65; init = (warm, nothing))
            alone = foldl(in_place, 61:65; init = PO.copy_states(warm))
            extra = least_bytes(spare, both, 66:85) - least_bytes(in_place, alone, 66:85)
            @test extra < accumulator
        end
    end
end
