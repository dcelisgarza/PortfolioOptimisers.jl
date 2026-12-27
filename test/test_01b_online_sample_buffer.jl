#=
The sample buffer and the `Online` wrapper that seeds it, issue #967.

The foundation every layer above the moments folds through. `SampleBufferState` is the
partial-fit state a member with no exact incremental fold keeps its observations in, and
`Online` is the configuration that seeds one: it is transient, so it resolves at warm-up
and no wrapper survives into the run. Issue #865 settled the design, and its resolution
comment is the specification these tests read.

Two probe types stand in for the members the layers above will be. They are the shape those
members have: a `cache` field and a keyword constructor, which is all the seam and
`rebuild_struct` read.

Issue #997 then made the eleven shipped families subjects of their own. Each narrows the
`cache` type parameter of its own `partial_fit!` methods to the state its exact fold reads,
so a wrapped estimator falls through to the generic buffering method and answers every
read-out verb by running the batch verb over the buffer's rows. The last testset drives all
eleven, uncapped and capped.
=#
struct BufferProbe{T} <: PortfolioOptimisers.AbstractEstimator
    cache::T
end
function BufferProbe(; cache = nothing)
    return BufferProbe(cache)
end
struct HostProbe{T1, T2} <: PortfolioOptimisers.AbstractEstimator
    inner::T1
    cache::T2
end
function HostProbe(; inner = nothing, cache = nothing)
    return HostProbe(inner, cache)
end
struct NoCacheProbe{T} <: PortfolioOptimisers.AbstractEstimator
    val::T
end
struct SchedProbe{T1, T2, T3} <: PortfolioOptimisers.AbstractEstimator
    inner::T1
    sched::T2
    cache::T3
end
function SchedProbe(; inner = nothing, sched = nothing, cache = nothing)
    return SchedProbe(inner, sched, cache)
end
@testset "The sample buffer and the Online wrapper" begin
    using Test, PortfolioOptimisers, StableRNGs, Statistics
    po = PortfolioOptimisers
    rng = StableRNG(987654321)
    X = randn(rng, 20, 4)
    # A quote outside an asset's Listing Span is a `NaN` inside a fixed width, and the buffer
    # holds it verbatim. Every comparison below is `isequal`, because `==` is false on it.
    X[3, 2] = NaN
    buf = po.sample_buffer
    fold(state, rows) = foldl(partial_fit!, eachrow(rows); init = state)

    @testset "Append and read back" begin
        # One observation at a time holds exactly the rows a batch call would, in order.
        @test isequal(buf(fold(po.SampleBufferState(), X)), X)
        @test isnan(buf(fold(po.SampleBufferState(), X))[3, 2])
        @test isequal(buf(partial_fit!(po.SampleBufferState(), X)), X)
        # `dims = 2` answers what the transpose answers.
        @test isequal(buf(partial_fit!(po.SampleBufferState(), permutedims(X); dims = 2)),
                      X)
        # A block and then single rows is the warm-up followed by the steps, and it is the
        # same buffer.
        @test isequal(buf(fold(partial_fit!(po.SampleBufferState(), view(X, 1:5, :)),
                               view(X, 6:20, :))), X)
        # An empty block leaves the buffer alone.
        s = partial_fit!(po.SampleBufferState(), X)
        @test isequal(buf(partial_fit!(s, X[1:0, :])), X)
    end

    @testset "Growth" begin
        # The amortised path returns the buffer an exact-fit allocation returns.
        one_at_a_time = fold(po.SampleBufferState(), X)
        all_at_once = partial_fit!(po.SampleBufferState(), X)
        @test isequal(buf(one_at_a_time), buf(all_at_once))
        # An exact fit on the first call: a batch warm-up allocates the rows it is given and
        # no more.
        @test size(all_at_once.X, 1) == size(X, 1)
        # Geometric growth after it. Twenty appends reallocate a handful of times, not twenty.
        caps = Int[]
        s = partial_fit!(po.SampleBufferState(), view(X, 1:1, :))
        for i in 2:size(X, 1)
            s = partial_fit!(s, view(X, i, :))
            push!(caps, size(s.X, 1))
        end
        @test length(unique(caps)) <= 6
        @test s.n == size(X, 1)
        # A capped buffer never grows without bound, however many observations it is shown.
        c = po.SampleBufferState(; max_history = 3)
        for k in 1:200
            c = partial_fit!(c, view(X, mod1(k, 20), :))
        end
        @test c.n == 3
        # A cap of `w` costs at most `2w` rows, whatever the number of appends.
        @test size(c.X, 1) <= 2 * 3
        for k in 201:2000
            c = partial_fit!(c, view(X, mod1(k, 20), :))
        end
        @test size(c.X, 1) <= 2 * 3
        # A large batch append truncates the incoming rows before it copies them, so the
        # buffer never materialises the whole history.
        big = repeat(X, 500)
        @test size(big, 1) == 10_000
        b = partial_fit!(po.SampleBufferState(; max_history = 5), big)
        @test size(b.X, 1) == 5
        @test isequal(buf(b), big[(end - 4):end, :])
    end

    @testset "The width refusal" begin
        s = partial_fit!(po.SampleBufferState(), X)
        @test_throws DimensionMismatch partial_fit!(s, randn(rng, 3))
        @test_throws DimensionMismatch partial_fit!(s, randn(rng, 4, 5))
        # The message names both widths.
        msg = try
            partial_fit!(s, randn(rng, 3))
        catch e
            sprint(showerror, e)
        end
        @test occursin("4 assets", msg)
        @test occursin("3 columns", msg)
        # The seed fixes the width, so the first append of any width is accepted.
        @test size(partial_fit!(po.SampleBufferState(), randn(rng, 2, 7)).X, 2) == 7
    end

    @testset "merge_states is concatenation" begin
        a = partial_fit!(po.SampleBufferState(), view(X, 1:7, :))
        b = partial_fit!(po.SampleBufferState(), view(X, 8:20, :))
        @test isequal(buf(po.merge_states(a, b)), X)
        # Exactly, not to a tolerance: the buffer holds its rows verbatim.
        @test buf(po.merge_states(a, b))[[1:2; 4:20], :] == X[[1:2; 4:20], :]
        # A cap applies to the concatenation, which keeps its last `max_history` rows.
        ca = partial_fit!(po.SampleBufferState(; max_history = 5), view(X, 1:7, :))
        cb = partial_fit!(po.SampleBufferState(; max_history = 5), view(X, 8:20, :))
        @test isequal(buf(po.merge_states(ca, cb)), X[16:20, :])
        # Two buffers of different caps, and two over different universes, are refused.
        @test_throws ArgumentError po.merge_states(a, ca)
        wide = partial_fit!(po.SampleBufferState(), randn(rng, 3, 5))
        @test_throws DimensionMismatch po.merge_states(a, wide)
    end

    @testset "copy protects" begin
        a = partial_fit!(po.SampleBufferState(), view(X, 1:7, :))
        c = copy(a)
        partial_fit!(c, view(X, 8, :))
        @test isequal(buf(a), X[1:7, :])
        @test a.n == 7
        # The value form of the seam folds a copy, so the estimator handed over is untouched.
        warm = po.update_online_estimator(Online(BufferProbe()))
        warm = partial_fit!(warm, view(X, 1:7, :))
        cold = partial_fit(warm, view(X, 8, :))
        @test isequal(po.sample_buffer(warm.cache), X[1:7, :])
        @test isequal(po.sample_buffer(cold.cache), X[1:8, :])
    end

    @testset "port_opt_view slices, obs_weights_view drops" begin
        s = partial_fit!(po.SampleBufferState(), X)
        v = po.port_opt_view(s, [1, 3])
        @test isequal(buf(v), X[:, [1, 3]])
        # The slice copies by index, so a later fold on the view does not write through.
        partial_fit!(v, [1.0, 2.0])
        @test isequal(buf(s), X)
        # No slice of a state exists on the observation axis.
        @test po.obs_weights_view(s, 1:5) === nothing
    end

    @testset "The wrapper resolves away" begin
        o = Online(BufferProbe(); max_history = 5)
        @test o.max_history == 5
        r = po.update_online_estimator(o)
        # No `Online` survives, and the cache holds the state the route requires.
        @test isa(r, BufferProbe)
        @test isa(r.cache, po.SampleBufferState)
        @test r.cache.max_history == 5
        @test isempty(po.online_fields(r))
        # A host resolves the wrappers in its own fields, and rebuilds through its keyword
        # constructor.
        h = HostProbe(; inner = Online(BufferProbe(); max_history = 2))
        @test po.online_fields(h) == (:inner,)
        hr = po.update_online_estimator(h)
        @test isa(hr, HostProbe)
        @test isa(hr.inner, BufferProbe)
        @test hr.inner.cache.max_history == 2
        @test isempty(po.online_fields(hr))
        # A wrapper wrapping a host resolves the host's own wrappers too.
        n = Online(HostProbe(; inner = Online(BufferProbe(); max_history = 3)))
        nr = po.update_online_estimator(n)
        @test isa(nr, HostProbe)
        @test isa(nr.cache, po.SampleBufferState)
        @test isnothing(nr.cache.max_history)
        @test isa(nr.inner, BufferProbe)
        @test nr.inner.cache.max_history == 3
        # A host with no wrapper is returned unchanged, and costs no rebuild.
        plain = HostProbe(; inner = BufferProbe())
        @test po.update_online_estimator(plain) === plain
        @test po.online_candidate_fields(plain) == ()
        @test isnothing(po.update_online_estimator(nothing))
        # Wrappers do not nest, and a cap is a positive count.
        @test_throws ArgumentError Online(o)
        @test_throws DomainError Online(BufferProbe(); max_history = 0)
        # An estimator with nowhere to carry a buffer cannot be wrapped.
        @test_throws ArgumentError Online(NoCacheProbe(1))
    end

    @testset "The generic buffering fold" begin
        r = po.update_online_estimator(Online(BufferProbe()))
        r = partial_fit!(r, X)
        @test isequal(po.sample_buffer(r.cache), X)
        r = partial_fit!(r, view(X, 1, :))
        @test isequal(po.sample_buffer(r.cache), vcat(X, transpose(X[1, :])))
        # An estimator that was never wrapped meets a message naming the wrapper, not a
        # `MethodError`.
        @test_throws ArgumentError partial_fit!(BufferProbe(), X)
        msg = try
            partial_fit!(BufferProbe(), X)
        catch e
            sprint(showerror, e)
        end
        @test occursin("Online", msg)
        @test_throws ArgumentError po.assert_sample_buffer(BufferProbe())
        # The reader takes the state alone: the caller resolves the estimator (#2088).
        @test_throws MethodError po.sample_buffer(r)
        # A wrapper is not an estimator that folds: it must be resolved first.
        @test_throws ArgumentError po.assert_sample_buffer(Online(BufferProbe()))
        @test_throws ArgumentError partial_fit!(Online(BufferProbe()), X)
        # A buffer folds a block, in either orientation.
        s = partial_fit!(po.SampleBufferState(), X)
        @test isequal(po.sample_buffer(s), X)
        s = partial_fit!(s, permutedims(X[1:2, :]); dims = 2)
        @test isequal(po.sample_buffer(s), vcat(X, X[1:2, :]))
        # The count of a mean over a buffer reads the rows of the buffer, as it reads the sample.
        @test po.effective_observation_count(SimpleExpectedReturns(), s) ==
              po.effective_observation_count(SimpleExpectedReturns(),
                                             po.sample_buffer(s)) ==
              size(X, 1) + 2
        # A member that the outer estimator does not hold folds vacuously.
        @test po.supports_partial_fit(nothing)
    end

    @testset "A wrapper and a schedule compose in one direction" begin
        # A schedule is not one estimator, so a wrapper around it has nothing to buffer. An
        # entry of a schedule is one estimator, so it takes a wrapper.
        @test_throws "Wrap the entries" Online(TimeDependent([BufferProbe(), BufferProbe()]))
        tde = TimeDependent([Online(BufferProbe()), Online(BufferProbe())])
        @test all(x -> isa(x, Online), tde.val)
        @test isa(TimeDependent([1, 2]; default = Online(BufferProbe())).default, Online)
        op = Online(BufferProbe(); max_history = 4)
        tdc = TimeDependent(op)
        @test tdc.val(nothing) === op
        @test TimeDependent(; val = op).val(nothing) === op
        # A host may hold a wrapper in one field and a schedule in another. Each resolves at
        # its own time, and seeding leaves the schedule untouched.
        h = SchedProbe(; inner = Online(BufferProbe(); max_history = 5),
                       sched = TimeDependent([1, 2]))
        @test po.online_fields(h) == (:inner,)
        @test po.time_dependent_fields(h) == (:sched,)
        hr = po.update_online_estimator(h)
        @test isa(hr.inner.cache, po.SampleBufferState)
        @test hr.inner.cache.max_history == 5
        @test isa(hr.sched, TimeDependent)
        @test isempty(po.online_fields(hr))
        @test po.time_dependent_fields(hr) == (:sched,)
        # An estimator a wrapper wraps may hold schedules of its own, which survive the
        # seeding and resolve per fold afterwards.
        r = po.update_online_estimator(Online(SchedProbe(; sched = TimeDependent([1, 2]));
                                              max_history = 3))
        @test isa(r, SchedProbe)
        @test isa(r.cache, po.SampleBufferState)
        @test r.cache.max_history == 3
        @test po.time_dependent_fields(r) == (:sched,)
        # The two candidate scans are disjoint, so neither resolution reaches the other's
        # wrapper.
        @test po.online_candidate_fields(SchedProbe(; sched = TimeDependent([1, 2]))) == ()
        @test po.time_dependent_candidate_fields(SchedProbe(;
                                                            inner = Online(BufferProbe()))) ==
              ()
        # A schedule is an estimator, so its field is a candidate of the two walks, and the
        # `TimeDependent` methods of the walks answer `nothing` for it.
        sp = SchedProbe(; inner = BufferProbe(), sched = TimeDependent([1, 2]))
        @test po.estimator_fields(sp) == (:inner, :sched)
        @test isnothing(po.online_entry_state(sp))
        @test isnothing(po.online_wrapper_path(sp))
        # The two walks answer the dotted path from the root, and `nothing` for a value that
        # is not an estimator.
        warm = partial_fit!(po.update_online_estimator(Online(BufferProbe())), X)
        @test po.online_entry_state(warm) == "cache"
        @test po.online_entry_state(HostProbe(; inner = HostProbe(; inner = warm))) ==
              "inner.inner.cache"
        @test isnothing(po.online_entry_state(HostProbe(; inner = BufferProbe())))
        @test isnothing(po.online_entry_state(1))
        @test po.online_wrapper_path(Online(BufferProbe())) == ""
        @test po.online_wrapper_path(HostProbe(; inner = Online(BufferProbe()))) == "inner"
        @test po.online_wrapper_path(HostProbe(;
                                               inner = HostProbe(;
                                                                 inner = Online(BufferProbe())))) ==
              "inner.inner"
        @test isnothing(po.online_wrapper_path(HostProbe(; inner = BufferProbe())))
        @test isnothing(po.online_wrapper_path(1))
        # The walk reads each field by a constant name, so the batch entry of each call of
        # `optimise` allocates nothing. A loop over the names boxed each field (#2536).
        @test po.estimator_fields(typeof(sp)) == (:inner, :sched)
        walk(x) = PortfolioOptimisers.online_wrapper_path(x)
        iv = InverseVolatility()
        walk(iv)
        @test (@allocated walk(iv)) == 0
        # A *callable* schedule cannot be checked at construction, because its value does not
        # exist until the fold does. A wrapper it returns therefore reaches the fold
        # unresolved, and meets a message naming the warm-up rather than the generic one.
        td = TimeDependent(c -> Online(BufferProbe()))
        @test isa(td, TimeDependent)
        msg = try
            po.assert_sample_buffer(Online(BufferProbe()))
        catch e
            sprint(showerror, e)
        end
        @test occursin("reached a fold unresolved", msg)
        @test occursin("callable", msg)
        # The unwrapped case keeps its own message, which names the wrapper.
        msg = try
            po.assert_sample_buffer(BufferProbe())
        catch e
            sprint(showerror, e)
        end
        @test occursin("Wrap it in `Online`", msg)
    end

    @testset "The cap" begin
        # A capped buffer holds exactly the last `w` rows, fold by fold and in one block.
        for w in (1, 6, 19)
            s = fold(po.SampleBufferState(; max_history = w), X)
            @test s.n == w
            @test isequal(buf(s), X[(end - w + 1):end, :])
            @test isequal(buf(partial_fit!(po.SampleBufferState(; max_history = w), X)),
                          X[(end - w + 1):end, :])
        end
        # A cap wider than the sample keeps every row.
        @test isequal(buf(fold(po.SampleBufferState(; max_history = 100), X)), X)
        # The constructor refuses a state whose valid region leaves its backing matrix, and
        # one that holds more observations than its cap.
        @test_throws DimensionMismatch po.SampleBufferState(; n = 3, X = zeros(2, 2))
        @test_throws DimensionMismatch po.SampleBufferState(; n = 2, off = 1,
                                                            X = zeros(2, 2))
        @test_throws DimensionMismatch po.SampleBufferState(; n = 2, X = zeros(2, 2),
                                                            max_history = 1)
        @test_throws DomainError po.SampleBufferState(; X = zeros(2, 2), max_history = 0)
        @test_throws DomainError po.SampleBufferState(; n = -1, X = zeros(2, 2))
        @test_throws DomainError po.SampleBufferState(; off = -1, X = zeros(2, 2))
    end
    @testset "A buffer that holds no observations" begin
        # Issue #971. An empty buffer records nothing, so it merges as the identity on either
        # side, and the result shares no array with the buffer it copies.
        full = partial_fit!(po.SampleBufferState(), view(X, 1:5, :))
        for m in (po.merge_states(po.SampleBufferState(), full),
                  po.merge_states(full, po.SampleBufferState()))
            @test isequal(buf(m), X[1:5, :])
            @test m.X !== full.X
        end
        @test po.merge_states(po.SampleBufferState(), po.SampleBufferState()).n == 0
        # The cap is still checked first, so an empty buffer of another cap is refused.
        @test_throws ArgumentError po.merge_states(po.SampleBufferState(; max_history = 2),
                                                   full)
        # Its view is the empty seed with the same cap, and the view folds like a seed.
        v = po.port_opt_view(po.SampleBufferState(; max_history = 4), [1, 3])
        @test v.n == 0
        @test v.max_history == 4
        @test isequal(buf(partial_fit!(v, view(X, 1:6, [1, 3]))), X[3:6, [1, 3]])
        # The next fold seeds it again from its block, whatever width the backing had.
        e = po.SampleBufferState(; X = zeros(0, 7))
        @test isequal(buf(partial_fit!(e, X)), X)
        # The seed takes the element type of the block, not the element type of the backing.
        @test eltype(partial_fit!(po.SampleBufferState(; X = zeros(Float32, 0, 0)), X).X) ===
              Float64
    end
    @testset "Growth copies fewer rows than the last capacity" begin
        # A block longer than twice the capacity fits the matrix to the rows, and the next
        # append doubles it.
        s = partial_fit!(po.SampleBufferState(), view(X, 1:2, :))
        s = partial_fit!(s, view(X, 3:12, :))
        @test (s.n, size(s.X, 1)) == (12, 12)
        s = partial_fit!(s, view(X, 13, :))
        @test (s.n, size(s.X, 1)) == (13, 24)
        # Over random block sizes, the rows that all the growths copy stay below the last
        # capacity.
        Y = repeat(X, 20)
        for seed in 1:20
            g = StableRNG(seed)
            b = po.SampleBufferState()
            copied = 0
            i = 0
            while i < size(Y, 1) - 12
                rows = (i + 1):(i + rand(g, 1:12))
                i = last(rows)
                cap, n = size(b.X, 1), b.n
                b = partial_fit!(b, view(Y, rows, :))
                if size(b.X, 1) != cap && cap > 0
                    copied += n
                end
            end
            @test copied < size(b.X, 1)
            @test isequal(buf(b), Y[1:i, :])
        end
    end
    @testset "Online over every family that folds exactly" begin
        # Issue #997. A family that folds exactly narrows the `cache` type parameter of its
        # own `partial_fit!` methods, so a wrapped estimator never meets them: it buffers,
        # and every read-out verb answers by running the batch verb over the buffer's rows.
        # The cap is the window -- there is no special case for an estimator that would
        # otherwise fold.
        rng2 = StableRNG(135792468)
        Y = randn(rng2, 60, 4) ./ 100
        # Wider than the `min_obs` of the exponentially weighted families, which answer
        # `NaN` over a shorter window, and narrower than the sample, so the capped read-out
        # and the uncapped one are different numbers.
        w = 45
        families = ((; name = "SimpleExpectedReturns", est = SimpleExpectedReturns(),
                     readout = e -> Statistics.mean(e, po.partial_fit_cache(e)),
                     batch = (e, Z) -> Statistics.mean(e, Z), exact = true),
                    (; name = "SimpleVariance", est = SimpleVariance(),
                     readout = e -> Statistics.var(e, po.partial_fit_cache(e)),
                     batch = (e, Z) -> Statistics.var(e, Z), exact = true),
                    (; name = "GeneralCovariance", est = GeneralCovariance(),
                     readout = e -> Statistics.cov(e, po.partial_fit_cache(e)),
                     batch = (e, Z) -> Statistics.cov(e, Z), exact = true),
                    (; name = "Covariance", est = Covariance(),
                     readout = e -> Statistics.cov(e, po.partial_fit_cache(e)),
                     batch = (e, Z) -> Statistics.cov(e, Z), exact = true),
                    (; name = "Covariance/SemiMoment",
                     est = Covariance(; alg = SemiMoment()),
                     readout = e -> Statistics.cov(e, po.partial_fit_cache(e)),
                     batch = (e, Z) -> Statistics.cov(e, Z), exact = false),
                    (; name = "Coskewness", est = Coskewness(),
                     readout = e -> first(coskewness(e, po.partial_fit_cache(e))),
                     batch = (e, Z) -> first(coskewness(e, Z)), exact = true),
                    (; name = "Cokurtosis", est = Cokurtosis(),
                     readout = e -> cokurtosis(e, po.partial_fit_cache(e)),
                     batch = (e, Z) -> cokurtosis(e, Z), exact = true),
                    (; name = "ExpWeightedExpectedReturns",
                     est = ExpWeightedExpectedReturns(),
                     readout = e -> Statistics.mean(e, po.partial_fit_cache(e)),
                     batch = (e, Z) -> Statistics.mean(e, Z), exact = true),
                    (; name = "ExpWeightedVariance", est = ExpWeightedVariance(),
                     readout = e -> Statistics.var(e, po.partial_fit_cache(e)),
                     batch = (e, Z) -> Statistics.var(e, Z), exact = true),
                    (; name = "ExpWeightedCovariance", est = ExpWeightedCovariance(),
                     readout = e -> Statistics.cov(e, po.partial_fit_cache(e)),
                     batch = (e, Z) -> Statistics.cov(e, Z), exact = true),
                    (; name = "RegimeAdjustedExpWeightedVariance",
                     est = RegimeAdjustedExpWeightedVariance(),
                     readout = e -> Statistics.var(e, po.partial_fit_cache(e)),
                     batch = (e, Z) -> Statistics.var(e, Z), exact = true),
                    (; name = "RegimeAdjustedExpWeightedCovariance",
                     est = RegimeAdjustedExpWeightedCovariance(),
                     readout = e -> Statistics.cov(e, po.partial_fit_cache(e)),
                     batch = (e, Z) -> Statistics.cov(e, Z), exact = true))
        @testset "$(fam.name)" for fam in families
            # Wrapping seeds a buffer, and the fold reaches the generic buffering method
            # rather than the family's own, whether that method folds or refuses.
            wrapped = po.update_online_estimator(Online(fam.est))
            @test isa(wrapped.cache, po.SampleBufferState)
            folded = partial_fit!(wrapped, Y)
            @test isa(folded.cache, po.SampleBufferState)
            @test isequal(po.sample_buffer(folded.cache), Y)
            # An uncapped buffer answers what a batch fit over every observation answers.
            @test isapprox(fam.readout(folded), fam.batch(fam.est, Y))
            # The cap is the window: a capped buffer answers what a batch fit over the last
            # `max_history` observations answers, for a family that folds exactly too.
            capped = partial_fit!(po.update_online_estimator(Online(fam.est;
                                                                    max_history = w)), Y)
            @test isequal(po.sample_buffer(capped.cache), Y[(end - w + 1):end, :])
            @test isapprox(fam.readout(capped), fam.batch(fam.est, Y[(end - w + 1):end, :]))
            # An estimator left unwrapped is untouched: it still folds into its own family
            # state, and its own state is not a buffer.
            if fam.exact
                unwrapped = partial_fit!(fam.est, Y)
                @test !isa(unwrapped.cache, po.SampleBufferState)
                @test isa(unwrapped.cache, po.AbstractPartialFitState)
            else
                @test_throws ArgumentError partial_fit!(fam.est, Y)
            end
        end
        # Issue #999. A buffer records the per-observation masks beside the observations, so
        # a wrapped estimator takes a Coverage Policy mask rather than refusing one, and it
        # records it whether the fold is a block or one observation.
        wrapped = partial_fit!(po.update_online_estimator(Online(Covariance())), Y;
                               active_mask = trues(size(Y)))
        @test po.sample_buffer_kwargs(wrapped.cache).active_mask == trues(size(Y))
        one_by_one = po.update_online_estimator(Online(Covariance()))
        for t in axes(Y, 1)
            one_by_one = partial_fit!(one_by_one, view(Y, t, :);
                                      active_mask = trues(size(Y, 2)))
        end
        @test po.sample_buffer_kwargs(one_by_one.cache).active_mask == trues(size(Y))
        @test isnothing(wrapped.cache.M)
        # The estimation mask is carried on the same terms, and only the two regime-adjusted
        # families read it.
        regime = partial_fit!(po.update_online_estimator(Online(RegimeAdjustedExpWeightedCovariance())),
                              Y; estimation_mask = trues(size(Y)))
        @test po.sample_buffer_kwargs(regime.cache).estimation_mask == trues(size(Y))
        @test isnothing(regime.cache.A)
        # The one-argument read-out is bound to every moment algorithm, so a wrapped
        # `SemiMoment` covariance answers it and an unwrapped one that carries nothing meets
        # the named refusal rather than a `MethodError`.
        semi = Covariance(; alg = SemiMoment())
        @test isapprox(Statistics.cov(partial_fit!(po.update_online_estimator(Online(semi)),
                                                   Y)), Statistics.cov(semi, Y))
        @test_throws ArgumentError Statistics.cov(semi)
    end
end
#=
The per-observation masks the buffer carries, issue #999.

`SampleBufferState` holds the observations verbatim, and #999 made it hold the masks that
explain them on the same terms. A `CoveragePolicy` reads two facts out of an active mask
that the rows alone do not carry -- a cell that is finite but inactive is excluded, and an
asset active at one observation and inactive at the next is a delisting rather than a
holiday -- so before this the generic buffering arm refused a mask rather than dropping it
silently. It now records one, and a wrapped estimator folded under a policy matches a batch
fit over the same window exactly, as it already did without one. The estimation mask the two
regime-adjusted families read is carried on the same terms, because it has the same shape,
the same per-observation nature and the same silent failure.
=#
@testset "The sample buffer carries the per-observation masks" begin
    using Test, PortfolioOptimisers, StableRNGs, Statistics
    po = PortfolioOptimisers
    rng = StableRNG(19990101)
    T, N = 40, 4
    Y = randn(rng, T, N) ./ 100
    M = trues(T, N)
    # Asset 2 lists at observation 6, asset 4 delists at observation 31.
    M[1:5, 2] .= false
    M[31:end, 4] .= false
    Y[1:5, 2] .= NaN
    Y[31:end, 4] .= NaN
    cvg = CoveragePolicy(; min_coverage = 0.2)
    w = 25
    rows = (T - w + 1):T
    # The valid region of a mask, which is what a read-out sees: the backing matrix
    # carries spare capacity, and its spare rows hold no meaning.
    amask(s) = po.sample_buffer_kwargs(s).active_mask
    families = ((; name = "SimpleExpectedReturns", est = SimpleExpectedReturns(; cvg = cvg),
                 readout = e -> Statistics.mean(e, po.partial_fit_cache(e)),
                 batch = (e, Z, A) -> Statistics.mean(e, Z; active_mask = A)),
                (; name = "SimpleVariance", est = SimpleVariance(; cvg = cvg),
                 readout = e -> Statistics.var(e, po.partial_fit_cache(e)),
                 batch = (e, Z, A) -> Statistics.var(e, Z; active_mask = A)),
                (; name = "Covariance", est = Covariance(; cvg = cvg),
                 readout = e -> Statistics.cov(e, po.partial_fit_cache(e)),
                 batch = (e, Z, A) -> Statistics.cov(e, Z; active_mask = A)),
                (; name = "Covariance/SemiMoment",
                 est = Covariance(; alg = SemiMoment(), cvg = cvg),
                 readout = e -> Statistics.cov(e, po.partial_fit_cache(e)),
                 batch = (e, Z, A) -> Statistics.cov(e, Z; active_mask = A)),
                (; name = "Coskewness", est = Coskewness(; cvg = cvg),
                 readout = e -> first(coskewness(e, po.partial_fit_cache(e))),
                 batch = (e, Z, A) -> first(coskewness(e, Z; active_mask = A))),
                (; name = "Cokurtosis", est = Cokurtosis(; cvg = cvg),
                 readout = e -> cokurtosis(e, po.partial_fit_cache(e)),
                 batch = (e, Z, A) -> cokurtosis(e, Z; active_mask = A)))
    @testset "$(fam.name) wrapped under a policy equals the batch fit" for fam in families
        # A family that folds exactly and one that does not both reach the generic buffering
        # arm once wrapped, and both answer what the batch fit answers.
        block = partial_fit!(po.update_online_estimator(Online(fam.est)), Y;
                             active_mask = M)
        @test isequal(po.sample_buffer(block.cache), Y)
        @test amask(block.cache) == M
        @test isapprox(fam.readout(block), fam.batch(fam.est, Y, M); nans = true)
        # One observation at a time reaches the same buffer, the same mask and the same
        # answer.
        stepped = po.update_online_estimator(Online(fam.est))
        for t in axes(Y, 1)
            stepped = partial_fit!(stepped, view(Y, t, :); active_mask = view(M, t, :))
        end
        @test amask(stepped.cache) == M
        @test isapprox(fam.readout(stepped), fam.batch(fam.est, Y, M); nans = true)
        # The capped buffer evicts the mask rows with the observation rows they belong to,
        # so the cap is the window for the mask as much as for the observations.
        capped = po.update_online_estimator(Online(fam.est; max_history = w))
        for t in axes(Y, 1)
            capped = partial_fit!(capped, view(Y, t, :); active_mask = view(M, t, :))
        end
        @test isequal(po.sample_buffer(capped.cache), Y[rows, :])
        @test po.sample_buffer_kwargs(capped.cache).active_mask == M[rows, :]
        @test isapprox(fam.readout(capped), fam.batch(fam.est, Y[rows, :], M[rows, :]);
                       nans = true)
        # A block longer than the cap truncates the mask with the rows.
        one_block = partial_fit!(po.update_online_estimator(Online(fam.est;
                                                                   max_history = w)), Y;
                                 active_mask = M)
        @test isequal(po.sample_buffer(one_block.cache), Y[rows, :])
        @test isapprox(fam.readout(one_block), fam.batch(fam.est, Y[rows, :], M[rows, :]);
                       nans = true)
    end
    @testset "The Coverage Universe agrees wrapped and unwrapped" begin
        # A gapped panel with a listing and a delisting reaches the same Coverage Universe
        # through the buffer that it reaches through the estimator's own counts.
        est = Covariance(; cvg = cvg)
        wrapped = partial_fit!(po.update_online_estimator(Online(est)), Y; active_mask = M)
        unwrapped = partial_fit!(est, Y; active_mask = M)
        refused = Statistics.cov(est, po.partial_fit_cache(wrapped))
        @test isapprox(refused, Statistics.cov(est, po.partial_fit_cache(unwrapped));
                       nans = true)
        # The delisted asset is refused by both and the late-listed one is admitted by both,
        # so the two agree on the frame and not only on the numbers.
        @test all(isnan, view(refused, 4, :))
        @test all(isfinite, view(refused, 2, [1, 2, 3]))
        # Without the mask the same panel reads every gap as a holiday, so the delisted
        # asset survives -- the silent wrong answer the mask exists to prevent.
        no_mask = partial_fit!(po.update_online_estimator(Online(est)), Y)
        @test !isequal(Statistics.cov(est, po.partial_fit_cache(no_mask)), refused)
    end
    @testset "The estimation mask rides beside the active mask" begin
        # The two masks are carried on the same terms, and a family that reads both is
        # folded with both. `sample_buffer_kwargs` then names both, and the read-out is the
        # batch fit under both.
        E = trues(T, N)
        E[1:10, 1] .= false
        est = RegimeAdjustedExpWeightedCovariance()
        both = partial_fit!(po.update_online_estimator(Online(est)), Y; active_mask = M,
                            estimation_mask = E)
        kw = po.sample_buffer_kwargs(both.cache)
        @test keys(kw) == (:active_mask, :estimation_mask)
        @test kw.active_mask == M
        @test kw.estimation_mask == E
        @test isapprox(Statistics.cov(est, po.partial_fit_cache(both)),
                       Statistics.cov(est, Y; active_mask = M, estimation_mask = E);
                       nans = true)
        # The estimation mask alone is carried too, and it does not invent an active mask.
        alone = partial_fit!(po.update_online_estimator(Online(est)), Y;
                             estimation_mask = E)
        @test keys(po.sample_buffer_kwargs(alone.cache)) == (:estimation_mask,)
        @test isnothing(alone.cache.A)
    end
    @testset "The mixture is refused" begin
        # A side with no mask states the universe of the finiteness of its rows, so the fold
        # writes that universe for it, in both directions (#1882): an all-true active mask.
        with = partial_fit!(po.update_online_estimator(Online(Covariance())), Y;
                            active_mask = M)
        @test amask(partial_fit!(with, Y).cache) == vcat(M, trues(T, N))
        without = partial_fit!(po.update_online_estimator(Online(Covariance())), Y)
        @test amask(partial_fit!(without, Y; active_mask = M).cache) == vcat(trues(T, N), M)
        # A buffer whose activity is known for some rows and not for others answers neither
        # question, so a fold that gives one mask the buffer does not record, beside one it
        # does, is refused.
        @test_throws ArgumentError partial_fit!(with, Y; active_mask = M,
                                                estimation_mask = M)
        # A buffer holding no observations has nothing to disagree with, so it adopts.
        seed = po.update_online_estimator(Online(Covariance()))
        @test isnothing(seed.cache.A)
        @test amask(partial_fit!(seed, Y; active_mask = M).cache) == M
        # A mask that is not of the shape of the block is refused before anything is
        # recorded.
        @test_throws DimensionMismatch partial_fit!(seed, Y; active_mask = trues(T, N + 1))
        @test_throws DimensionMismatch po.SampleBufferState(; n = 1, X = zeros(1, 2),
                                                            A = trues(1, 3))
        @test_throws DimensionMismatch po.SampleBufferState(; n = 1, X = zeros(1, 2),
                                                            M = trues(2, 2))
    end
    @testset "Every channel carries the masks" begin
        # `dims = 2` orients the masks with the observations.
        by_column = partial_fit!(po.SampleBufferState(), permutedims(Y); dims = 2,
                                 active_mask = permutedims(M))
        @test isequal(po.sample_buffer(by_column), Y)
        @test amask(by_column) == M
        # `merge_states` concatenates the masks with the rows they explain. A buffer that
        # records no mask states the universe of its finiteness (#1882).
        a = partial_fit!(po.SampleBufferState(), view(Y, 1:10, :);
                         active_mask = view(M, 1:10, :))
        b = partial_fit!(po.SampleBufferState(), view(Y, 11:T, :);
                         active_mask = view(M, 11:T, :))
        merged = po.merge_states(a, b)
        @test isequal(po.sample_buffer(merged), Y)
        @test amask(merged) == M
        @test amask(po.merge_states(a,
                                    partial_fit!(po.SampleBufferState(), view(Y, 11:T, :)))) ==
              vcat(M[1:10, :], trues(T - 10, N))
        # A capped merge keeps the last rows of the mask with the last rows of the sample.
        ac = partial_fit!(po.SampleBufferState(; max_history = w), view(Y, 1:10, :);
                          active_mask = view(M, 1:10, :))
        bc = partial_fit!(po.SampleBufferState(; max_history = w), view(Y, 11:T, :);
                          active_mask = view(M, 11:T, :))
        merged_cap = po.merge_states(ac, bc)
        @test isequal(po.sample_buffer(merged_cap), Y[rows, :])
        @test po.sample_buffer_kwargs(merged_cap).active_mask == M[rows, :]
        # `copy` shares no array with the original, the masks included.
        dup = copy(merged)
        @test amask(dup) == M
        @test dup.A !== merged.A
        # `port_opt_view` slices the masks by the same indices as the observations, and
        # copies rather than views.
        sliced = po.port_opt_view(merged, [1, 3])
        @test isequal(po.sample_buffer(sliced), Y[:, [1, 3]])
        @test amask(sliced) == M[:, [1, 3]]
        @test !isa(sliced.A, SubArray)
        # `obs_weights_view` drops the state, masks and all.
        @test isnothing(po.obs_weights_view(merged, 1:5))
        # A buffer that records no mask hands the batch verb no keyword, which is the whole
        # of the behaviour before #999.
        plain = partial_fit!(po.SampleBufferState(), Y)
        @test isempty(po.sample_buffer_kwargs(plain))
        @test keys(po.sample_buffer_kwargs(merged)) == (:active_mask,)
    end
end
# Issue #1467 (ADR 0193): the buffer holds the Panel Fields of a time-varying Asset Panel in a
# slot `P`, for a prior whose tree reads them. `P` covers the valid region alone, so `n` and
# the cap index it and `off` does not. The fixture holds one field of each kind, so each
# check covers the three kinds of Panel Field.
@testset "The sample buffer carries the Panel Fields" begin
    using Test, PortfolioOptimisers, StableRNGs
    po = PortfolioOptimisers
    rng = StableRNG(1467)
    T, N, w = 12, 3, 4
    Y = randn(rng, T, N)
    M = trues(T, N)
    M[1:3, 2] .= false
    Em = copy(M)
    Em[1:5, 3] .= false
    pnl = AssetPanel(;
                     pf = [NumericPanelField(; name = "cap", vals = randn(rng, T, N)),
                           CategoricalPanelField(; name = "sector", levels = ["A", "B"],
                                                 codes = rand(rng, 1:2, T, N)),
                           TensorPanelField(; name = "expo", axis = "factor",
                                            labels = ["f1", "f2"],
                                            vals = permutedims(randn(rng, T, N, 2),
                                                               (2, 3, 1)))], amsk = M,
                     emsk = Em)
    fields_of(r, c = :) = po.port_opt_view(pnl, r, c).pf
    values_of(P) = [po.panel_field_array(f) for f in P]
    function blk(state, r; P = fields_of(r))
        return partial_fit!(state, Y[r, :]; active_mask = M[r, :],
                            estimation_mask = Em[r, :], panel_fields = P)
    end
    masked(state, r) = partial_fit!(state, Y[r, :]; active_mask = M[r, :],
                                    estimation_mask = Em[r, :])

    @testset "Append and read back" begin
        s = blk(blk(po.SampleBufferState(), 1:5), 6:T)
        @test isequal(values_of(s.P), values_of(fields_of(1:T)))
        # The rebuilt panel holds the Panel Fields and both masks, and each mask is a copy.
        rp = po.sample_buffer_panel(s)
        @test isequal(values_of(rp.pf), values_of(pnl.pf))
        @test rp.amsk == M && rp.emsk == Em
        @test !(rp.amsk isa SubArray)
        # A buffer that records no Panel Field rebuilds no panel.
        @test isnothing(po.sample_buffer_panel(masked(po.SampleBufferState(), 1:T)))
        # An empty block leaves the buffer as it was.
        @test partial_fit!(s, Y[1:0, :]; active_mask = M[1:0, :],
                           estimation_mask = Em[1:0, :], panel_fields = fields_of(1:1)) ===
              s
    end
    @testset "The cap keeps the last rows of the Panel Fields" begin
        # The buffer keeps part of its rows, none of its rows, and a block longer than the cap
        # is truncated before the seed.
        sc = blk(blk(po.SampleBufferState(; max_history = w), 1:5), 6:7)
        @test isequal(values_of(sc.P), values_of(fields_of(4:7)))
        sc2 = blk(sc, 8:11)
        @test isequal(values_of(sc2.P), values_of(fields_of(8:11)))
        sl = blk(po.SampleBufferState(; max_history = w), 1:T)
        @test isequal(values_of(sl.P), values_of(fields_of((T - w + 1):T)))
        @test isequal(po.sample_buffer(sl), Y[(T - w + 1):T, :])
    end
    @testset "The mixture and a bad block are refused" begin
        with = blk(po.SampleBufferState(), 1:5)
        without = masked(po.SampleBufferState(), 1:5)
        @test_throws ArgumentError masked(with, 6:7)
        @test_throws ArgumentError blk(without, 6:7)
        # A later block with other Panel Fields does not join the rows of the buffer.
        @test_throws ArgumentError blk(with, 6:7; P = fields_of(6:7)[1:2])
        # Panel Fields belong to a time-varying panel, which carries both masks.
        @test_throws ArgumentError partial_fit!(po.SampleBufferState(), Y[1:2, :];
                                                active_mask = M[1:2, :],
                                                panel_fields = fields_of(1:2))
        @test_throws DimensionMismatch blk(po.SampleBufferState(), 1:2; P = fields_of(1:3))
        @test_throws DimensionMismatch blk(po.SampleBufferState(), 1:2;
                                           P = [NumericPanelField(; name = "cap",
                                                                  vals = ones(N))])
        @test_throws IsEmptyError blk(po.SampleBufferState(), 1:2;
                                      P = po.AbstractPanelField[])
        # The keyword constructor checks that `P` covers the valid region.
        ok = po.SampleBufferState(; n = 2, X = Y[1:2, :], A = M[1:2, :], M = Em[1:2, :],
                                  P = fields_of(1:2))
        @test isequal(values_of(ok.P), values_of(fields_of(1:2)))
        @test_throws DimensionMismatch po.SampleBufferState(; n = 2, X = Y[1:3, :],
                                                            P = fields_of(1:3))
    end
    @testset "merge_states, copy and port_opt_view" begin
        a = blk(po.SampleBufferState(), 1:5)
        b = blk(po.SampleBufferState(), 6:T)
        @test isequal(values_of(po.merge_states(a, b).P), values_of(fields_of(1:T)))
        ac = blk(po.SampleBufferState(; max_history = w), 1:5)
        bc = blk(po.SampleBufferState(; max_history = w), 6:7)
        @test isequal(values_of(po.merge_states(ac, bc).P), values_of(fields_of(4:7)))
        @test_throws ArgumentError po.merge_states(a, masked(po.SampleBufferState(), 6:T))
        # The copy shares the Panel Fields, because nothing writes into them.
        s = po.merge_states(a, b)
        @test copy(s).P === s.P
        # The asset view views each Panel Field over the selected assets.
        v = po.port_opt_view(s, [1, 3])
        @test isequal(values_of(v.P), values_of(fields_of(1:T, [1, 3])))
        @test isnothing(po.port_opt_view(po.SampleBufferState(), [1]).P)
    end
end

@testset "The sample buffer carries the Exogenous Series (#1478)" begin
    po = PortfolioOptimisers
    rng = StableRNG(1478)
    T, N, K = 9, 3, 2
    Y = randn(rng, T, N)
    S = randn(rng, T, K)
    ne = ["EUR", "MACRO"]
    blk(st, r; names = ne) = partial_fit!(st, Y[r, :]; ne = names, E = S[r, :])
    rows(st) = po.exogenous_buffer_kwargs(st)
    @testset "Append, cap and read back" begin
        st = blk(blk(po.SampleBufferState(), 1:4), 5:T)
        @test rows(st).ne == ne && isequal(rows(st).E, S)
        # The series rows drop with the rows that a cap drops, through growth and compaction.
        st = po.SampleBufferState(; max_history = 3)
        for t in 1:T
            st = blk(st, t:t)
        end
        @test isequal(rows(st).E, S[(T - 2):T, :]) &&
              isequal(po.sample_buffer(st), Y[(T - 2):T, :])
        # A block longer than the cap keeps its last rows.
        @test isequal(rows(blk(po.SampleBufferState(; max_history = 2), 1:T)).E,
                      S[(T - 1):T, :])
        # One observation folds through the block form, and `dims = 2` transposes the series.
        st = partial_fit!(po.SampleBufferState(), Y[1, :]; ne = ne, E = S[1, :])
        @test isequal(rows(st).E, S[1:1, :])
        st = partial_fit!(po.SampleBufferState(), permutedims(Y[1:3, :]); dims = 2, ne = ne,
                          E = permutedims(S[1:3, :]))
        @test isequal(rows(st).E, S[1:3, :])
        # A buffer with no series reads out no keyword.
        @test rows(partial_fit!(po.SampleBufferState(), Y)) == (;)
    end
    @testset "Refusals" begin
        st = blk(po.SampleBufferState(), 1:4)
        @test_throws ArgumentError partial_fit!(st, Y[5:6, :])
        @test_throws ArgumentError blk(st, 5:6; names = ["EUR", "JPY"])
        @test_throws ArgumentError blk(partial_fit!(po.SampleBufferState(), Y[1:2, :]), 3:4)
        @test_throws ArgumentError partial_fit!(po.SampleBufferState(), Y[1:2, :];
                                                E = S[1:2, :])
        @test_throws ArgumentError partial_fit!(po.SampleBufferState(), Y[1:2, :]; ne = ne)
        @test_throws DimensionMismatch partial_fit!(po.SampleBufferState(), Y[1:2, :];
                                                    ne = ne, E = S[1:3, :])
        @test_throws DimensionMismatch partial_fit!(po.SampleBufferState(), Y[1:2, :];
                                                    ne = ["EUR"], E = S[1:2, :])
        @test_throws DimensionMismatch po.SampleBufferState(; n = 2, X = Y[1:2, :], ne = ne,
                                                            E = S[1:3, :])
        @test_throws ArgumentError po.SampleBufferState(; n = 2, X = Y[1:2, :], ne = ne)
    end
    @testset "merge_states, copy and port_opt_view" begin
        a = blk(po.SampleBufferState(), 1:4)
        b = blk(po.SampleBufferState(), 5:T)
        @test isequal(rows(po.merge_states(a, b)).E, S)
        ac = blk(po.SampleBufferState(; max_history = 3), 1:4)
        bc = blk(po.SampleBufferState(; max_history = 3), 5:6)
        @test isequal(rows(po.merge_states(ac, bc)).E, S[4:6, :])
        @test_throws ArgumentError po.merge_states(a,
                                                   partial_fit!(po.SampleBufferState(), Y))
        @test_throws ArgumentError po.merge_states(a,
                                                   blk(po.SampleBufferState(), 5:T;
                                                       names = ["EUR", "JPY"]))
        # The copy owns its series backing; the view keeps every series column.
        c = copy(a)
        @test c.E !== a.E && isequal(rows(c).E, rows(a).E) && c.ne == ne
        v = po.port_opt_view(a, [1, 3])
        @test size(po.sample_buffer(v)) == (4, 2) && isequal(rows(v).E, S[1:4, :])
    end
end

using InteractiveUtils: subtypes
@testset "The sample buffer carries the timestamps (#3063)" begin
    using Dates
    po = PortfolioOptimisers
    rng = StableRNG(3063)
    T, N = 9, 3
    Y = randn(rng, T, N)
    # The spacing is not regular, so a wrong row shows.
    ts = Date(2024, 1, 1) .+ Day.(cumsum(1:T))
    blk(st, r; t = ts[r], kw...) = partial_fit!(st, Y[r, :]; ts = t, kw...)
    held(st) = po.timestamp_buffer_kwargs(st).ts
    fresh(; kw...) = po.SampleBufferState(; kw...)
    @testset "Append, growth, cap and read back" begin
        st = blk(blk(fresh(), 1:4), 5:T)
        @test held(st) == ts && eltype(st.ts) == Date
        # The timestamps drop with the rows that a cap drops, through growth and compaction.
        st = fresh(; max_history = 3)
        for t in 1:T
            st = blk(st, t:t)
            @test held(st) == ts[max(1, t - 2):t]
            @test po.sample_buffer(st) == Y[max(1, t - 2):t, :]
        end
        # A block longer than the cap keeps its last rows, on an empty buffer and on a full one.
        @test held(blk(fresh(; max_history = 2), 1:T)) == ts[(T - 1):T]
        @test held(blk(blk(fresh(; max_history = 2), 1:3), 4:T)) == ts[(T - 1):T]
        # `dims = 2` transposes the returns and not the timestamps.
        st = partial_fit!(fresh(), permutedims(Y[1:4, :]); dims = 2, ts = ts[1:4])
        @test held(st) == ts[1:4] && po.sample_buffer(st) == Y[1:4, :]
        # The buffer owns its timestamps.
        own = ts[1:2]
        st = blk(fresh(), 1:2; t = own)
        own[1] = Date(1999)
        @test held(st) == ts[1:2]
        # A buffer with no timestamp reads out no keyword, and an empty block changes nothing.
        @test po.timestamp_buffer_kwargs(partial_fit!(fresh(), Y)) == (;)
        @test blk(st, 3:2) === st
        # The masks of the asset universe that a later step brings keep the timestamps.
        A = trues(2, N)
        A[2, 1] = false
        st = blk(blk(fresh(), 1:4), 5:6; active_mask = A, estimation_mask = A)
        @test held(st) == ts[1:6] && size(po.sample_buffer_kwargs(st).active_mask) == (6, N)
    end
    @testset "A gap of a Shared Series drops the timestamp of its row" begin
        marks = falses(5)
        marks[2] = true
        st = blk(blk(fresh(), 1:4), 5:T; gaps = marks)
        kept = setdiff(1:T, 6)
        @test held(st) == ts
        @test held(po.shared_series_buffer(st)) == ts[kept]
        @test po.sample_buffer(po.shared_series_buffer(st)) == Y[kept, :]
    end
    @testset "Refusals" begin
        st = blk(fresh(), 1:4)
        @test_throws ArgumentError partial_fit!(st, Y[5:6, :])
        @test_throws ArgumentError blk(partial_fit!(fresh(), Y[1:2, :]), 3:4)
        # The timestamps increase inside a block and from one block to the next.
        @test_throws ArgumentError blk(fresh(), 1:2; t = ts[[2, 1]])
        @test_throws ArgumentError blk(fresh(), 1:2; t = ts[[1, 1]])
        @test_throws ArgumentError blk(st, 4:5)
        @test_throws ArgumentError blk(st, 5:6; t = ts[1:2])
        # A cap does not hide a wrong order in the rows that it drops.
        @test_throws ArgumentError blk(fresh(; max_history = 1), 1:3; t = ts[[2, 1, 3]])
        @test held(st) == ts[1:4] && held(blk(st, 5:T)) == ts
        @test_throws DimensionMismatch blk(fresh(), 1:2; t = ts[1:3])
        @test_throws DimensionMismatch fresh(; n = 2, X = Y[1:2, :], ts = ts[1:3])
        @test held(fresh(; n = 1, off = 1, X = Y[1:2, :], ts = ts[1:2])) == ts[2:2]
    end
    @testset "A block of a wider type keeps its time of day" begin
        # `Date` and then `DateTime`, as the concatenation of the two blocks promotes them.
        late = DateTime(ts[4]) .+ Hour.(9:3:21)
        both = vcat(ts[1:4], late)
        for cap in (nothing, 7)
            st = blk(fresh(; max_history = cap), 1:4)
            wide = blk(blk(st, 5:6; t = late[1:2]), 7:T; t = late[3:5])
            @test held(wide) == last(both, something(cap, T))
            @test eltype(wide.ts) == DateTime
            # The state before the step keeps its type and its rows.
            @test held(st) == ts[1:4] && eltype(st.ts) == Date
            @test_throws ArgumentError blk(wide, 5:5; t = late[5:5])
        end
        # A block of a narrower type takes the type of the buffer.
        st = blk(blk(fresh(), 1:4; t = DateTime.(ts[1:4])), 5:T)
        @test held(st) == ts && eltype(st.ts) == DateTime
        st = blk(fresh(), 1:4)
        @test po.buffer_time_state(st, ts) === st
        @test po.buffer_time_state(st, nothing) === st
        @test held(po.merge_states(st, blk(fresh(), 5:T; t = late))) == both
    end
    @testset "merge_states, copy and port_opt_view" begin
        a = blk(fresh(), 1:4)
        b = blk(fresh(), 5:T)
        @test held(po.merge_states(a, b)) == ts
        ac = blk(fresh(; max_history = 3), 1:4)
        bc = blk(fresh(; max_history = 3), 5:6)
        @test held(po.merge_states(ac, bc)) == ts[4:6]
        @test_throws ArgumentError po.merge_states(b, a)
        @test_throws ArgumentError po.merge_states(a, partial_fit!(fresh(), Y))
        @test held(po.merge_states(fresh(), b)) == ts[5:T]
        # The copy owns its timestamps. The asset view keeps every one, and owns them too.
        for c in (copy(a), po.port_opt_view(a, [1, 3]))
            @test c.ts !== a.ts && held(c) == ts[1:4]
            @test held(partial_fit!(c, Y[5:5, axes(c.X, 2)]; ts = ts[5:5])) == ts[1:5]
            @test held(a) == ts[1:4]
        end
    end
end

@testset "Every covariance estimator of the library carries a buffer (#1653)" begin
    po = PortfolioOptimisers
    X = randn(StableRNG(1653), 120, 5) ./ 100
    # Each type answers the online step from a buffer of its own, so `Online` wraps it bare
    # and the read-out with no data is the batch fit over the rows the buffer holds.
    function stepped(e)
        o = partial_fit!(po.update_online_estimator(Online(e)), X[1:80, :])
        for t in 81:120
            o = partial_fit!(o, X[t, :])
        end
        return o
    end
    near(a, b) = isa(a, Tuple) ? all(map(near, a, b)) : isapprox(a, b; rtol = 1e-12)
    covs = (CorrelationCovariance(), DistanceCovariance(), GeodesicShrinkageCovariance(),
            LowerTailDependenceCovariance(), MutualInformationCovariance(),
            RankOneCovariance(), WindowedCovariance(; window = 60), GerberCovariance(),
            GerberIQCovariance(), SmythBrobyCovariance(), KendallCovariance(),
            SpearmanCovariance(), ThresholdedCovariance(; ce = GerberCovariance(), t = 0.2))
    @testset "$(nameof(typeof(e)))" for e in covs
        o = stepped(e)
        @test isa(o.cache, po.SampleBufferState) && po.supports_partial_fit(o)
        @test near(cov(o), cov(e, X)) && near(cor(o), cor(e, X))
        # The view slices the buffer, and the rendered estimator hides it.
        v = po.port_opt_view(o, [1, 3])
        @test size(po.sample_buffer(v.cache)) == (120, 2)
        @test near(cov(v), cov(e, X[:, [1, 3]]))
        @test !occursin("cache", sprint(show, MIME"text/plain"(), o))
    end
    wv = WindowedVariance(; window = 60)
    o = stepped(wv)
    @test near(var(o), var(wv, X)) && near(std(o), std(wv, X))
    for (e, f) in ((WindowedExpectedReturns(; window = 60), mean),
                   (WindowedCoskewness(; window = 60), coskewness),
                   (WindowedCokurtosis(; window = 60), cokurtosis))
        @test near(f(stepped(e)), f(e, X))
    end
    # An unwrapped estimator that folds by composition keeps its own route, and one that
    # does not fold names the missing state.
    g = partial_fit!(GeodesicShrinkageCovariance(), X)
    @test isnothing(g.cache) && near(cov(g), cov(GeodesicShrinkageCovariance(), X))
    @test_throws ArgumentError cov(GerberCovariance())
    # Every concrete covariance estimator of the library has a `cache` field.
    leaves(T) =
        if isabstracttype(T)
            reduce(vcat, leaves.(subtypes(T)); init = Any[])
        else
            Any[T]
        end
    found = filter(T -> parentmodule(T) === po, leaves(po.AbstractCovarianceEstimator))
    @test all(T -> hasfield(Base.unwrap_unionall(T), :cache), found)
    # Every one of them, at its defaults, steps through `Online` to its batch fit, so a new
    # estimator joins this check with no edit (#1772). `ImpliedVolatility` reads implied
    # volatilities that a matrix of returns does not carry, and test_12l steps it. Before
    # #1772 `cor` of a stepped `RegimeAdjustedExpWeightedCovariance` threw a `MethodError`.
    @testset "$(nameof(T)) at its defaults" for T in
                                                filter(!=(po.ImpliedVolatility), found)
        e = T()
        o = stepped(e)
        @test isa(o.cache, po.SampleBufferState)
        if isa(e, po.AbstractVarianceEstimator)
            @test near(var(o), var(e, X)) && near(std(o), std(e, X))
        else
            @test near(cov(o), cov(e, X)) && near(cor(o), cor(e, X))
        end
    end
end
