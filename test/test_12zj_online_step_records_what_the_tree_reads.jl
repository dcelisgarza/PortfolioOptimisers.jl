#=
The online step of a prior records the data that its estimator tree reads (#3063, #3064).

`reads_panel_fields`, `reads_exogenous_series` and `reads_timestamps` answer from the tree. A
prior can hold a `CrossSectionalFactorPrior` in a slot of its own, or in its expected returns
through a `PriorExpectedReturns`. Each check here folds a stream in several steps and compares the
call with no data with the batch fit over the same rows.

The stream holds one observed factor, so the inner prior reads the Exogenous Series, and its
forecast cuts its calibration folds at dates, so it reads the timestamps too. It computes its
other factors from the Panel Fields.
=#
using PortfolioOptimisers, Dates, LinearAlgebra, Random, StableRNGs, Statistics, StatsBase,
      Test
include(joinpath(@__DIR__, "test06c_setup.jl"))

# Two priors of a caller. Each reads one part of the returns data that a matrix does not carry.
struct SeriesProbe{T} <: PortfolioOptimisers.AbstractLowOrderPriorEstimator_Asset
    cache::T
end
SeriesProbe(; cache = nothing) = SeriesProbe(cache)
function PortfolioOptimisers.reads_exogenous_series(::SeriesProbe,
                                                    ::Union{Nothing, ReturnsResult} = nothing)
    return true
end
struct TimestampProbe{T} <: PortfolioOptimisers.AbstractLowOrderPriorEstimator_Asset
    cache::T
end
TimestampProbe(; cache = nothing) = TimestampProbe(cache)
PortfolioOptimisers.reads_timestamps(::TimestampProbe) = true
# An expected returns estimator of a caller that holds its members in a vector.
struct PooledProbe{T1, T2} <: PortfolioOptimisers.AbstractExpectedReturnsEstimator
    mes::T1
    w::T2
end
# The bytes of the three questions on one prior.
function question_bytes(pe, rd)
    return @allocated (PortfolioOptimisers.reads_panel_fields(pe),
                       PortfolioOptimisers.reads_exogenous_series(pe, rd),
                       PortfolioOptimisers.reads_timestamps(pe))
end

@testset "The online step records what the estimator tree reads (#3063, #3064)" begin
    PO = PortfolioOptimisers
    T, N = 120, 12
    base = synthetic_asset_panel(; n_assets = N, n_observations = T, n_industries = 3,
                                 rng = StableRNG(3_063), late_listing_proba = 0.0,
                                 delisting_proba = 0.0, missing_ratio = 0.0).rd
    m = 0.004 .* randn(StableRNG(3_064), T)
    ts = collect(Date(2024, 1, 1):Day(1):(Date(2024, 1, 1) + Day(T - 1)))
    # The estimation mask is the active mask, as the carry of an `EmpiricalPrior` needs it.
    pnl = AssetPanel(; pf = base.pnl.pf, amsk = base.pnl.amsk, emsk = copy(base.pnl.amsk))
    full = PO.rebuild_struct(base,
                             (; X = base.X .+ m, ne = ["SPX"], E = reshape(m, :, 1),
                              ts = nothing, pnl = pnl))
    rdt = PO.rebuild_struct(full, (; ts = ts))
    factors = ["market" => ConstantExposure(),
               "size" =>
                   CompositeExposure(; descriptors = [LogMarketCap()], family = "style")]
    # The observed factor is the market factor, so the list has no estimated one.
    observed = [last(factors),
                "mkt" => ObservedExposure(; xe = ConstantExposure(), series = "SPX")]
    dates = TargetReturnForecast(;
                                 scores = DescriptorScores(;
                                                           descriptors = [Reversal(;
                                                                                   window = 5)]),
                                 half_life = 10.0,
                                 cv = DateWalkForward(2, 1; period = Week(1)))
    csfp(; k...) = CrossSectionalFactorPrior(; minra = 5, factors = observed, k...)
    dated = csfp(; rfe = dates)
    plain = csfp()
    sets = UniverseSets(; dict = Dict("nx" => rdt.nx))
    views = LinearConstraintEstimator(; val = "$(rdt.nx[1]) == 0.002")
    rows(rd, r) = PO.port_opt_view(rd, r, :)
    function folded(pe, rd = rdt; cuts = (1:100, 101:117, 118:118, 119:T))
        return foldl((e, r) -> partial_fit!(e, rows(rd, r)), cuts;
                     init = PO.update_online_estimator(pe))
    end
    function agrees(a, b; rtol = 1e-8)
        return all(isfinite, b.mu) &&
               isapprox(a.mu, b.mu; rtol = rtol) &&
               isapprox(a.sigma, b.sigma; rtol = rtol)
    end
    message(f) =
        try
            f()
            ""
        catch e
            sprint(showerror, e)
        end
    moment(p) = PriorExpectedReturns(; pe = p)
    windowed(p) = WindowedExpectedReturns(; me = moment(p), window = 90)

    @testset "A prior under Online keeps its timestamps" begin
        # A host that folds the prior that it holds takes the wrapper inside, and a host that
        # refits takes it outside.
        folds = (p -> BlackLittermanPrior(; pe = p, sets = sets, views = views),
                 p -> HighOrderPriorEstimator(; pe = p))
        refits = (identity,
                  p -> EntropyPoolingPrior(; pe = p, sets = sets, mu_views = views),
                  p -> MeucciEntropyPoolingPrior(; pe = p, sets = sets, mu_views = views),
                  p -> OpinionPoolingPrior(; pe1 = p,
                                           pes = [EntropyPoolingPrior(; sets = sets,
                                                                      mu_views = views)]))
        for host in (identity, folds...)
            @test agrees(prior(folded(host(Online(dated)))), prior(host(dated), rdt))
        end
        for host in refits
            @test agrees(prior(folded(Online(host(dated)))), prior(host(dated), rdt))
        end
        # The augmented prior reads the factor returns too, and needs the wrapper.
        rf = PO.rebuild_struct(rdt,
                               (; nf = ["f1", "f2"],
                                F = randn(StableRNG(3_066), T, 2) ./ 100))
        fsets = UniverseSets(; dict = Dict("nx" => rdt.nx, "nf" => ["f1", "f2"]))
        f_views = LinearConstraintEstimator(; val = "f1 == 0.001")
        pe = AugmentedBlackLittermanPrior(; a_pe = dated, a_views = views,
                                          f_views = f_views, sets = fsets,
                                          re = DimensionReductionRegression())
        @test agrees(prior(folded(Online(pe), rf)), prior(pe, rf))
        # The calibration read the dates, and the block carries them as the batch block does.
        b = prior(dated, rdt)
        q = prior(folded(Online(dated)))
        @test isfinite(b.rr.rf.calib) && q.rr.rf.calib ≈ b.rr.rf.calib
        @test q.rr.ts == b.rr.ts && !(q.rr.ts isa SubArray)
        # The next step does not change a result that the caller holds.
        o = folded(Online(dated), rdt; cuts = (1:100, 101:110))
        held = prior(o)
        kept = copy(held.rr.ts)
        partial_fit!(o, rows(rdt, 111:T))
        @test held.rr.ts == kept
    end
    @testset "The cap, the merge, the copy and the asset view" begin
        # The cap is a window over the last observations, and the block keeps their timestamps.
        late = rows(rdt, (T - 89):T)
        b = prior(dated, late)
        q = prior(folded(Online(dated; max_history = 90)))
        @test agrees(q, b)
        @test q.rr.ts == b.rr.ts && isnothing(q.rr.idx)
        st = folded(Online(dated)).cache
        a = folded(Online(dated), rdt; cuts = (1:70,)).cache
        z = folded(Online(dated), rdt; cuts = (71:T,)).cache
        pe = folded(Online(dated))
        answers(s) = prior(PO.rebuild_struct(pe, (; cache = s)))
        full_fit = prior(dated, rdt)
        @test agrees(answers(PO.merge_states(a, z)), full_fit)
        @test_throws ArgumentError PO.merge_states(z, a)
        c = copy(st)
        @test c.ts !== st.ts && agrees(answers(c), full_fit)
        # A view of the assets is the stream of these assets.
        i = 1:(N - 2)
        ri = PO.port_opt_view(rdt, :, i)
        v = PO.port_opt_view(folded(Online(dated), rdt; cuts = (1:100,)), i)
        @test agrees(prior(partial_fit!(v, rows(ri, 101:T))), prior(dated, ri))
    end
    @testset "A gap of a Shared Series drops the timestamp of its row" begin
        B = 0.5 .* m .+ 0.001 .* randn(StableRNG(3_065), T)
        B[[40, 105]] .= NaN
        rg = PO.rebuild_struct(rdt, (; nb = ["bench"], B = B))
        for pe in (csfp(; rfe = dates, x_src = ExcessSource()),
                   EmpiricalPrior(; me = moment(dated), x_src = ExcessSource()))
            b = prior(pe, rg)
            @test agrees(prior(folded(Online(pe), rg)), b)
            @test agrees(prior(folded(pe, rg)), b)
        end
        o = folded(Online(csfp(; rfe = dates, x_src = ExcessSource())), rg)
        @test PO.shared_series_buffer(o.cache).ts == ts[setdiff(1:T, (40, 105))]
    end
    @testset "An EmpiricalPrior whose expected returns hold a prior" begin
        # The prior reads the Panel Fields, the Exogenous Series, and the timestamps under
        # `dated`. The batch fit reads all of them, and the two online forms do too.
        for p in (plain, dated), me in (moment, windowed), horizon in (nothing, 5)
            pe = EmpiricalPrior(; me = me(p), horizon = horizon)
            b = prior(pe, rdt)
            for e in (pe, Online(pe))
                @test agrees(prior(folded(e)), b)
            end
        end
        pe = EmpiricalPrior(; me = moment(dated))
        o = folded(pe)
        # The covariance folds, and the carried rows hold the three parts beside `X`.
        @test !isnothing(o.ce.cache) || !isnothing(o.ce.ce.cache)
        buf = o.cache.buf
        @test length(buf.P) == length(rdt.pnl.pf)
        @test buf.ne == ["SPX"] && PO.exogenous_buffer_kwargs(buf).E == rdt.E
        @test PO.timestamp_buffer_kwargs(buf).ts == ts
        # A tree that reads one part records that part alone.
        buf = folded(EmpiricalPrior(; me = moment(plain))).cache.buf
        @test !isnothing(buf.P) && !isnothing(buf.E) && isnothing(buf.ts)
        # The cap of `Online` is a window of the whole fit.
        @test agrees(prior(folded(Online(pe; max_history = 90))),
                     prior(pe, rows(rdt, (T - 89):T)))
        # A host that folds the prior that it holds records them through it.
        ho = HighOrderPriorEstimator(; pe = pe)
        @test agrees(prior(folded(ho)), prior(ho, rdt))
        # The merge of the carry states of two blocks is the state of the stream.
        c1 = folded(pe, rdt; cuts = (1:70,)).cache
        c2 = folded(pe, rdt; cuts = (71:T,)).cache
        c = PO.merge_states(c1, c2)
        @test PO.timestamp_buffer_kwargs(c.buf).ts == ts
        @test PO.exogenous_buffer_kwargs(c.buf).E == rdt.E
        @test length(c.buf.P) == length(rdt.pnl.pf)
        @test agrees(prior(PO.rebuild_struct(o, (; cache = c))), prior(pe, rdt))
        @test_throws ArgumentError PO.merge_states(c2, c1)
        # A view of the assets.
        i = 1:(N - 2)
        ri = PO.port_opt_view(rdt, :, i)
        v = PO.port_opt_view(folded(pe, rdt; cuts = (1:100,)), i)
        @test agrees(prior(partial_fit!(v, rows(ri, 101:T))), prior(pe, ri))
        # The Asset Panel of a step still needs an estimation mask that equals the active one.
        emsk = copy(rdt.pnl.emsk)
        emsk[1:3, 1] .= false
        rn = PO.rebuild_struct(rdt,
                               (;
                                pnl = AssetPanel(; pf = rdt.pnl.pf, amsk = rdt.pnl.amsk,
                                                 emsk = emsk)))
        @test occursin("the exact folds of the moment layer",
                       message(() -> partial_fit!(pe, rn)))
        @test agrees(prior(folded(Online(pe), rn)), prior(pe, rn))
        # A step with no series is refused by name, as the batch fit refuses it.
        @test occursin("Exogenous Series",
                       message(() -> partial_fit!(pe,
                                                  PO.rebuild_struct(rdt,
                                                                    (; ne = nothing,
                                                                     E = nothing)))))
    end
    @testset "The weights and the decay of a prior in the expected returns" begin
        # The prior is fitted over every carried row, so a weight for each row of the stream
        # and a decay weigh the rows as the batch fit weighs them.
        w = StatsBase.pweights(collect(1.0:T))
        decay = ExpWeightedExpectedReturns(; decay = 0.9)
        for inner in (EmpiricalPrior(; me = SimpleExpectedReturns(; w = w)),
                      EmpiricalPrior(; me = decay), csfp(; pe = EmpiricalPrior(; me = decay)))
            for pe in (EmpiricalPrior(; me = moment(inner)),
                       EmpiricalPrior(; me = moment(inner), horizon = 5))
                rd = if inner isa EmpiricalPrior
                    PO.rebuild_struct(full, (; pnl = nothing))
                else
                    full
                end
                b = prior(pe, rd)
                @test !isapprox(b.mu, prior(EmpiricalPrior(; horizon = pe.horizon), rd).mu;
                                rtol = 1e-3)
                for e in (pe, Online(pe))
                    @test agrees(prior(folded(e, rd)), b)
                end
            end
        end
    end
    @testset "A solve with no returns data reads the recorded parts" begin
        for pe in (Online(dated), EmpiricalPrior(; me = moment(dated)))
            opt = PO.update_online_estimator(InverseVolatility(; pe = pe))
            opt = foldl((o, r) -> partial_fit!(o, rows(rdt, r)), (1:100, 101:T); init = opt)
            batch = pe isa Online ? dated : pe
            @test optimise(opt).w ≈ optimise(InverseVolatility(; pe = batch), rdt).w rtol = 1e-8
        end
    end
    @testset "A step that the fit cannot read is refused" begin
        for pe in (Online(dated), dated, EmpiricalPrior(; me = moment(dated)))
            o = folded(pe, rdt; cuts = (1:100,))
            # The timestamps increase from the first step to the last, and each is there once.
            for r in (100:T, 50:60)
                @test occursin("must come after",
                               message(() -> partial_fit!(o, rows(rdt, r))))
            end
            back = PO.rebuild_struct(rows(rdt, 101:T), (; ts = reverse(ts[101:T])))
            @test occursin("must increase", message(() -> partial_fit!(o, back)))
            # A step with no timestamps after one with them, and the reverse.
            @test occursin("timestamps", message(() -> partial_fit!(o, rows(full, 101:T))))
            n = folded(pe, full; cuts = (1:100,))
            @test occursin("timestamps", message(() -> partial_fit!(n, rows(rdt, 101:T))))
            # The refused steps left the state as it was.
            @test agrees(prior(partial_fit!(o, rows(rdt, 101:T))),
                         prior(pe isa Online ? dated : pe, rdt))
        end
        # The timestamp of an observation with a gap counts too, also when the step has no other.
        B = 0.5 .* m
        B[101] = NaN
        rg = PO.rebuild_struct(rdt, (; nb = ["bench"], B = B))
        for pe in (csfp(; rfe = dates, x_src = ExcessSource()),
                   Online(csfp(; rfe = dates, x_src = ExcessSource())))
            o = partial_fit!(folded(pe, rg; cuts = (1:100,)), rows(rg, 101:101))
            again = PO.rebuild_struct(rows(rg, 102:T), (; ts = ts[101:(T - 1)]))
            @test occursin("must come after", message(() -> partial_fit!(o, again)))
            @test agrees(prior(partial_fit!(o, rows(rg, 102:T))),
                         prior(csfp(; rfe = dates, x_src = ExcessSource()), rg))
        end
        # A prior that reads no timestamp has no rule for them.
        o = folded(Online(plain), rdt; cuts = (1:100,))
        @test isnothing(o.cache.ts)
        @test agrees(prior(partial_fit!(o, rows(full, 101:T))), prior(plain, full))
    end
    @testset "A refused step leaves the moments of an EmpiricalPrior as they were" begin
        # The first step fixes that the state records no implied volatilities.
        iv = fill(0.2, T, size(rdt.X, 2))
        for pe in (EmpiricalPrior(), EmpiricalPrior(; horizon = 5))
            for (step, vols) in
                ((rdt.X[101:T, :], iv[101:T, :]), (rdt.X[101, :], iv[101, :]))
                o = partial_fit!(PO.update_online_estimator(pe), rdt.X[1:100, :])
                a = prior(o)
                mu, sigma = copy(a.mu), copy(a.sigma)
                @test occursin("implied volatilities",
                               message(() -> partial_fit!(o, step; iv = vols, ivpa = 1.0)))
                b = prior(o)
                @test b.mu == mu && b.sigma == sigma
            end
        end
    end
    @testset "The matrix form refuses a prior that reads more than a matrix" begin
        p = CrossSectionalFactorPrior(; minra = 5, factors = factors)
        for pe in (EmpiricalPrior(; me = moment(p)),
                   EmpiricalPrior(; me = moment(p), horizon = 5),
                   PO.update_online_estimator(Online(p)))
            @test occursin("Panel Fields", message(() -> partial_fit!(pe, rdt.X)))
            @test occursin("Panel Fields", message(() -> partial_fit!(pe, rdt.X[1, :])))
        end
        # The two other answers, on a prior of a caller that reads that part alone.
        for (probe, part) in
            ((SeriesProbe(), "Exogenous Series"), (TimestampProbe(), "timestamps"))
            for pe in (EmpiricalPrior(; me = moment(probe)),
                       PO.update_online_estimator(Online(probe)))
                @test occursin(part, message(() -> partial_fit!(pe, rdt.X)))
            end
        end
    end
    @testset "The traits walk the moment estimators, and a plain prior pays nothing" begin
        for me in (moment, windowed, p -> ShrunkExpectedReturns(; me = moment(p)))
            pe = EmpiricalPrior(; me = me(dated))
            for host in (identity, Online, p -> HighOrderPriorEstimator(; pe = p))
                @test PO.reads_panel_fields(host(pe))
                @test PO.reads_exogenous_series(host(pe))
                @test PO.reads_exogenous_series(host(pe), rdt)
                @test PO.reads_timestamps(host(pe))
            end
        end
        # A vector of members answers for each one, and a vector of numbers for none.
        for (p, ans) in ((dated, true), (EmpiricalPrior(), false))
            est = PooledProbe([moment(p)], ones(3))
            @test PO.reads_panel_fields(est) == ans
            @test PO.reads_exogenous_series(est) == ans
            @test PO.reads_timestamps(est) == ans
        end
        weighted = EmpiricalPrior(;
                                  me = SimpleExpectedReturns(;
                                                             w = StatsBase.pweights(fill(inv(T),
                                                                                         T))))
        for pe in (EmpiricalPrior(), weighted)
            @test !@inferred(PO.reads_panel_fields(pe))
            @test !@inferred(PO.reads_exogenous_series(pe, rdt))
            @test !@inferred(PO.reads_timestamps(pe))
            question_bytes(pe, rdt)
            @test iszero(question_bytes(pe, rdt))
        end
        buf = folded(EmpiricalPrior(), PO.rebuild_struct(rdt, (; pnl = nothing))).cache.buf
        @test isnothing(buf.P) && isnothing(buf.E) && isnothing(buf.ts)
    end
end
