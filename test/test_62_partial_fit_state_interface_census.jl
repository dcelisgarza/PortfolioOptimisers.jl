#=
The partial-fit state interface: every state pays it, and a view reaches every cache.

ADR 0106 and ADR 0107 state an interface for every `AbstractPartialFitState`:

  - `merge_states(a::S, b::S)`: the fold, or a refusal naming the reason.
  - `Base.copy(x::S)`: a fresh state aliasing no array; `partial_fit` rests on it.
  - `port_opt_view(x::S, i, args...)`: an exact slice by index copy, for every state a view of
    its estimator can reach. A state with no exact slice refuses.

And they state the host side: the `cache` field of every propagatable estimator of the seam
carries `@fprop @vprop`, so that `port_opt_view` slices the state rather than carrying it. A
host that forgets the tag carries a state fitted on the whole universe into a view of a few
assets, which is the silent defect ADR 0107 removed, and the universal `port_opt_view`
fallback is what makes a state with no method of its own equally silent.

Issue #1054 found that nothing measured any of it. Each family's test file drives its own
methods, and `test_48` drives the root refusal on a probe type, but no walk of the family
asked whether the seventeenth state pays what the first sixteen paid by hand. This census is
that walk, in the closed polarity of ADR 0037: the rule names no state and no host, so a
state or a host added later is measured the day it is written, and every exemption names its
reason and is asserted to still hold.

The host side reads dispatch and lowered code rather than the tags, because the tag is one
mechanism and not the rule. Five hosts write `port_opt_view` by hand -- the three
meta-optimisers, `JuMPOptimiser` and `Pipeline` -- and the rule is the same for them: the
cache passes through `port_opt_view`, or the view refuses. `cache_travels` reads the method's
lowered body for a `port_opt_view` call whose argument is the host's `cache` field, which is
what the `@vprop` tag emits and what a hand-written method spells.

`test_60_partial_fit_cache_narrowing_census.jl` is the sibling: it measures the `cache`
narrowing of every `partial_fit!` method, which is how a fold reaches its own state. This
file measures what the state answers once it is reached.
=#
using Test, PortfolioOptimisers, StatsBase, InteractiveUtils, StableRNGs, Statistics, Dates

const po = PortfolioOptimisers

# ------------------------------------------------------------------- the two populations

# Every concrete subtype below `T`, through the abstract ones.
function concrete_leaves(T::Type)
    out = Type[]
    for S in subtypes(T)
        isabstracttype(S) ? append!(out, concrete_leaves(S)) : push!(out, S)
    end
    return out
end

# Every partial-fit state the library declares. `subtypes` sees every module in the process,
# so the filter keeps a probe type another test file declares out of this walk: `test_48`
# declares three that deliberately pay nothing.
const STATES = filter(S -> parentmodule(S) === po, subtypes(po.AbstractPartialFitState))

# Every estimator the library declares that carries a `cache` field. `StatsBase`'s surface
# joins the walk because the covariance estimators subtype it rather than the library's root.
const HOSTS = filter(
                     unique(vcat(concrete_leaves(po.AbstractEstimator),
                                 concrete_leaves(StatsBase.CovarianceEstimator)))) do T
    B = Base.unwrap_unionall(T)
    return parentmodule(T) === po &&
           hasfield(B, :cache) &&
           !(B <: po.AbstractPartialFitState)
end

# ----------------------------------------------------------------------------- the probes

# The method `f` dispatches to for `Tuple{S, rest...}`, or `nothing` when none applies. A
# `@concrete` state is a `UnionAll`, and `which` on one is exact here because every state
# method is declared on the bare name; a method that narrowed a type parameter would read as
# the fallback, which `test_08l` explains.
function dispatched(f, S::Type, rest::Type...)
    return try
        which(f, Tuple{S, rest...})
    catch
        nothing
    end
end

# The type the dispatched method declares its first argument at.
first_parameter(m::Method) = Base.unwrap_unionall(m.sig).parameters[2]

# `true` when `S` owns the method: it is the library's, and declared on `S` rather than on a
# supertype or on `Any`.
function owns(f, S::Type, rest::Type...)
    m = dispatched(f, S, rest...)
    if isnothing(m)
        return false
    end
    P = first_parameter(m)
    return m.module === po && Base.unwrap_unionall(P) === Base.unwrap_unionall(S)
end

# The `port_opt_view` method a view of a host `T` runs, or `nothing` when the host takes the
# identity a surface declares -- the case where no channel reaches its `cache` at all.
function view_method(T::Type)
    m = dispatched(po.port_opt_view, T, Vector{Int}, Matrix{Float64})
    if isnothing(m)
        return nothing
    end
    P = Base.unwrap_unionall(first_parameter(m))
    return (m.module === po && P.name === Base.unwrap_unionall(T).name) ? m : nothing
end

# What a host's `port_opt_view` does with its `cache`, read off the method's lowered body:
#
#   - `:slices`  -- some `port_opt_view` call takes the host's `cache` field as an argument.
#                   `@vprop` emits `view_child(x.cache, i, args...)`, which lowers to an
#                   `_apply_iterate` over a tuple holding `getproperty(x, :cache)`; a
#                   hand-written method spells `port_opt_view(opt.cache, i)`, a plain call.
#   - `:refuses` -- the body throws and never reads the cache.
#   - `:carries` -- neither: the cache passes through unchanged, which is the defect.
#
# A method with keyword arguments is a thin sorter whose body lives in the keyword body
# function, so that is the one read. `Base.uncompressed_ir` and `Base.bodyfunction` are the
# reflection every lowered-code reader in `Base` itself uses.
function cache_travels(m::Method)
    if !isempty(Base.kwarg_decl(m))
        m = only(methods(Base.bodyfunction(m)))
    end
    code = Base.uncompressed_ir(m).code
    stmt(x) = x isa Core.SSAValue ? code[x.id] : x
    is_call(x) = x isa Expr && x.head === :call
    # `port_opt_view` or `view_child` as a `GlobalRef`, or as
    # `getproperty(PortfolioOptimisers, name)`. `@vprop` emits `view_child`, which calls
    # `port_opt_view` on every value but a precomputed optimisation result, and a cache is
    # never one.
    view_names = (:port_opt_view, :view_child)
    function names_view(x)
        x = stmt(x)
        return (x isa GlobalRef && x.name in view_names) || (is_call(x) &&
                                                             length(x.args) == 3 &&
                                                             x.args[3] isa QuoteNode &&
                                                             x.args[3].value in view_names)
    end
    # `getproperty(x, :cache)`, or a tuple that holds one.
    function from_cache(x)
        x = stmt(x)
        if !(is_call(x))
            return false
        end
        f = stmt(x.args[1])
        return (length(x.args) == 3 && x.args[3] === QuoteNode(:cache)) ||
               (f isa GlobalRef && f.name === :tuple && any(from_cache, x.args[2:end]))
    end
    throws = false
    for st in code
        if st isa Expr && st.head === :(=)
            st = st.args[2]
        end
        if !(is_call(st))
            continue
        end
        f = stmt(st.args[1])
        throws |= f isa GlobalRef && f.name === :throw
        if names_view(f) && any(from_cache, st.args[2:end])
            return :slices
        end
        if f isa GlobalRef &&
           f.name === :_apply_iterate &&
           names_view(st.args[3]) &&
           any(from_cache, st.args[4:end])
            return :slices
        end
    end
    return throws ? :refuses : :carries
end

# ------------------------------------------------------------------------ the exemptions

#=
Hosts whose `port_opt_view` is the identity a surface declares, so no view reaches their
`cache`. Each is a `@concrete` struct rather than a `@propagatable` one, and each holds its
own family state, which a view therefore never meets. The day one of them becomes
`@propagatable` this list reds, and its state owes `port_opt_view` -- the exact slice for the
preprocessing steps and the rolling Descriptor, and the `nothing` refusal ADR 0107 names for
the two regime families, whose regime state reads the standardised innovation of every asset
in the universe and so has no exact slice. The exponentially weighted moments left the list
with #3219.
=#
const NO_VIEW_HOSTS = (RegimeAdjustedExpWeightedVariance,
                       RegimeAdjustedExpWeightedCovariance, PricesToReturns, PriceGapFill,
                       MissingDataFilter, PriceJumpFilter, RollingLogReturn,
                       ExpWeightedMean, ExpWeightedVolumeRatio, DaysToCover, GrowthRate,
                       ChangeToScale, ChangeInIntensity, ExpWeightedVolatility,
                       ExpWeightedResidualVolatility, ExpWeightedBeta,
                       ExpWeightedMacroSensitivity, ExpWeightedDownsideBeta)

# Hosts whose `port_opt_view` refuses outright, so a cache never travels a view of them. A
# `Pipeline`'s asset universe is fitted state, which ADR 0028 says a view cannot select. The
# refusal can sit on the family root: the one of `Pipeline` is declared on
# `AbstractPipelineEstimator` (#1890), so the census reads the method dispatch reaches.
const VIEW_REFUSING_HOSTS = (Pipeline,)

#=
States no view reaches, each paired with the host that holds it. A state is here because its
host is on `NO_VIEW_HOSTS`, and for no other reason: the pairing is what the census asserts,
so a state whose host gains a view channel is found by the host row and by this one. A state
that owns `port_opt_view` while it is listed has paid the exemption, and the row is deleted.
=#
const UNVIEWED_STATES = (po.RegimeAdjustedVarianceState =>
                             RegimeAdjustedExpWeightedVariance,
                         po.RegimeAdjustedCovarianceState =>
                             RegimeAdjustedExpWeightedCovariance,
                         po.PricesToReturnsState => PricesToReturns,
                         po.PriceGapFillState => PriceGapFill,
                         po.MissingDataFilterState => MissingDataFilter,
                         po.PriceJumpFilterState => PriceJumpFilter,
                         po.RollingLogReturnState => RollingLogReturn,
                         po.ExpWeightedMeanState => ExpWeightedMean,
                         po.LagDescriptorState => GrowthRate,
                         po.ExpWeightedVolatilityState => ExpWeightedVolatility,
                         po.ExpWeightedBetaState => ExpWeightedBeta,
                         po.ExpWeightedMacroSensitivityState => ExpWeightedMacroSensitivity,
                         po.ExpWeightedDownsideBetaState => ExpWeightedDownsideBeta)

# ------------------------------------------------------------------------------ the census

@testset "Partial-fit state census: every state pays the interface" begin
    # A walk that answered nothing would make every check below vacuously green.
    @test !isempty(STATES)
    @test !isempty(HOSTS)

    # ------------------------------------------- 1. merge_states and copy, below the root
    @testset "$(nameof(S)) answers merge_states and copy" for S in STATES
        # The root method is the refusal that names the method a family still owes, so a
        # state whose pair reaches it has not paid. The method is declared on `S` itself.
        @test owns(po.merge_states, S, S)
        @test owns(Base.copy, S)
    end

    # ---------------------------------------------- 2. a view of every host reaches its cache
    @testset "a view of $(nameof(T)) reaches its cache" for T in HOSTS
        m = view_method(T)
        if T in VIEW_REFUSING_HOSTS
            r = dispatched(po.port_opt_view, T, Vector{Int}, Matrix{Float64})
            @test !isnothing(r) && r.module === po && cache_travels(r) === :refuses
        elseif isnothing(m)
            # No channel reaches the cache, and the host says so on the list.
            @test T in NO_VIEW_HOSTS
        else
            # `:carries` is the defect: a state fitted on the whole universe travels into a
            # view of a few assets. Tag the field `@fprop @vprop`, or slice it by hand.
            @test cache_travels(m) === :slices
        end
    end

    # ---------------------------------- 3. every state a view can reach owns port_opt_view
    unviewed = Dict(UNVIEWED_STATES)
    @testset "$(nameof(S)) answers port_opt_view or is unreachable" for S in STATES
        if haskey(unviewed, S)
            host = unviewed[S]
            # The reason still holds: the host carries the state, and takes the identity.
            @test hasfield(Base.unwrap_unionall(host), :cache)
            @test host in NO_VIEW_HOSTS
            @test isnothing(view_method(host))
            # And the exemption is unpaid; a paid one is deleted, not kept.
            @test !owns(po.port_opt_view, S, Vector{Int}, Matrix{Float64})
        else
            @test owns(po.port_opt_view, S, Vector{Int}, Matrix{Float64})
        end
    end

    # ------------------------------------------------- 4. the exemptions name what exists
    # A row that names nothing the walk found is stale, and a host on the identity list that
    # has gained a view channel has paid its exemption.
    @testset "the exemption lists name what the walk found" begin
        for T in NO_VIEW_HOSTS
            @test T in HOSTS
            @test isnothing(view_method(T))
        end
        for T in VIEW_REFUSING_HOSTS
            @test T in HOSTS
        end
        for (S, host) in UNVIEWED_STATES
            @test S in STATES
            @test host in NO_VIEW_HOSTS
        end
    end
end

# ------------------------------------------------------------- the view at one integer

#=
Issue #3219: a view at one integer dropped the asset axis of the state, and the next step threw an
error that named no cause. Each state reads its index through `label_positions`, so one integer is
the range of that integer. The walk is closed: a state that a view reaches and that has no row here
reds, so a state added later states its instance the day it is written.
=#
const VIEW_R = 0.02 .* randn(StableRNG(3219), 30, 4)
const VIEW_RD = ReturnsResult(; nx = ["A", "B", "C", "D"], X = VIEW_R,
                              ts = Date(2020, 1, 1) .+ Day.(0:29),
                              nb = ["A", "B", "C", "D"], B = VIEW_R ./ 2)

# The first state of type `S` that the tree of a folded estimator holds.
find_state(x, S::Type) = nothing
function find_state(x::Union{po.AbstractEstimator, po.AbstractAlgorithm, po.AbstractResult,
                             StatsBase.CovarianceEstimator}, S::Type)
    if x isa S
        return x
    end
    for f in fieldnames(typeof(x))
        y = find_state(getfield(x, f), S)
        isnothing(y) || return y
    end
    return nothing
end

moment(est) = partial_fit!(est, VIEW_R)
returns(est) = partial_fit!(est, VIEW_RD)
rule(alg) = returns(OnlinePortfolioSelection(; rule = alg))
# Each folded tree that holds the state of the row.
const VIEWED = (po.SampleBufferState => () -> returns(EqualWeighted()),
                po.ReturnsBufferState => () -> returns(EqualWeighted()),
                po.SimpleExpectedReturnsState => () -> moment(SimpleExpectedReturns()),
                po.SimpleVarianceState => () -> moment(SimpleVariance()),
                po.CovarianceState => () -> moment(Covariance(; cvg = CoveragePolicy())),
                po.ExpWeightedExpectedReturnsState =>
                    () -> moment(ExpWeightedExpectedReturns()),
                po.ExpWeightedVarianceState => () -> moment(ExpWeightedVariance()),
                po.ExpWeightedCovarianceState => () -> moment(ExpWeightedCovariance()),
                po.CoskewnessPartialFitState => () -> moment(Coskewness()),
                po.CokurtosisPartialFitState => () -> moment(Cokurtosis()),
                po.PriceLevelForecastState =>
                    () -> moment(PriceLevelExpectedReturns(;
                                                           stat = ExponentialMovingAverage())),
                po.SpectralSeriationState =>
                    () -> po.SpectralSeriationState(; coordinates = [0.1, -0.4, -0.2, 0.3],
                                                    order = [2, 3, 1, 4]),
                po.PriorCarryState => () -> returns(EmpiricalPrior()),
                po.PipelineBufferState => () -> po.PipelineBufferState(; data = VIEW_RD),
                po.OnlinePortfolioSelectionState => () -> rule(NewtonStep()),
                po.AllocationIterateState => () -> rule(PassiveAggressiveMeanReversion()),
                po.NewtonStepState => () -> rule(NewtonStep()),
                po.ExpertMixtureState =>
                    () -> rule(ExpertMixture(;
                                             experts = [NewtonStep(),
                                                        ExponentiatedGradient()])),
                po.ConfidenceWeightedMeanReversionState =>
                    () -> rule(ConfidenceWeightedMeanReversion()),
                po.ExpectationMaximisationState => () -> rule(ExpectationMaximisation()),
                po.CumulativeWealthState => () -> rule(TopK(; k = 2)),
                po.MirrorDescentState => () -> rule(MAEG(; etas = [0.05, 0.1], window = 5)),
                po.FollowTheLeadingHistoryState => () -> rule(FollowTheLeadingHistory()),
                po.AdaptiveSubgradientState => () -> rule(AdaptiveSubgradient()),
                po.OptimisticMirrorDescentState =>
                    () -> rule(MirrorDescent(; predictor = LastGradient())),
                po.ForecasterState =>
                    () -> rule(ForecastReversion(; me = SimpleExpectedReturns())))

# The values of two states, field by field. An index of another type can change the type of an array.
function same_values(a::T, b) where {T}
    if a isa Union{Number, AbstractString, AbstractSet, AbstractDict} ||
       iszero(fieldcount(T))
        return isequal(a, b)
    end
    return nameof(T) === nameof(typeof(b)) &&
           all(f -> same_values(getfield(a, f), getfield(b, f)), fieldnames(T))
end
function same_values(a::AbstractArray, b::AbstractArray)
    return size(a) == size(b) && all(map(same_values, a, b))
end

@testset "A view at one integer is the view at the range of that integer" begin
    refused = (po.CrossSectionalCarryState,)
    @testset "$(nameof(S))" for S in STATES
        if haskey(Dict(UNVIEWED_STATES), S) || S in refused
            continue
        end
        k = findfirst(p -> first(p) === S, VIEWED)
        @test !isnothing(k)
        st = find_state(last(VIEWED[k])(), S)
        @test st isa S
        ref = po.port_opt_view(st, 3:3)
        @test same_values(po.port_opt_view(st, 3), ref)
        @test same_values(po.port_opt_view(st, [false, false, true, false]), ref)
        @test same_values(po.port_opt_view(st, :), po.port_opt_view(st, 1:4))
        # `true` is an `Integer`, and it names no asset.
        @test_throws ArgumentError po.port_opt_view(st, true)
    end
    @test_throws ArgumentError po.port_opt_view(po.CrossSectionalCarryState(), 3)
    x = VIEW_R[:, 3:3]
    for (est, read) in
        ((SimpleExpectedReturns(), mean), (SimpleVariance(), var), (Covariance(), cov),
         (ExpWeightedExpectedReturns(; min_obs = 5), mean),
         (ExpWeightedVariance(; min_obs = 5), var),
         (ExpWeightedCovariance(; min_obs = 5), cov),
         (Coskewness(), e -> first(coskewness(e))), (Cokurtosis(), cokurtosis))
        v = po.port_opt_view(partial_fit!(est, VIEW_R[1:20, :]), 3)
        @test read(partial_fit!(v, x[21:30, :])) ≈ read(partial_fit!(est, x)) rtol = 1e-10
    end
    # The pairs of an exponentially weighted covariance split at a late listing and at a holiday.
    G = copy(VIEW_R)
    G[1:8, 2] .= NaN
    G[15, 3] = NaN
    for kw in ((;), (; centring = PreCentred()), (; pair_variance = OwnRowVariance()),
               (; holiday = ScaleHolidayPairs())), i in ([2, 3], [1, 4], 2)

        est = ExpWeightedCovariance(; min_obs = 5, kw...)
        whole = partial_fit!(est, G[1:20, :])
        v = partial_fit!(po.port_opt_view(whole, i), G[21:30, vcat(i)])
        @test cov(v) ≈ cov(partial_fit!(est, G[:, vcat(i)])) rtol = 1e-10
        # The step of the view leaves the state that it came from.
        @test cov(whole) == cov(partial_fit!(est, G[1:20, :]))
    end
    one(r, i) = po.port_opt_view(r, i, 3:3)
    for pe in (EmpiricalPrior(), HighOrderPriorEstimator())
        v = po.port_opt_view(partial_fit!(pe, po.port_opt_view(VIEW_RD, 1:20, :)), 3)
        pr = prior(partial_fit!(v, one(VIEW_RD, 21:30)))
        ref = prior(pe, one(VIEW_RD, 1:30))
        @test pr.X == ref.X
        @test pr.mu ≈ ref.mu rtol = 1e-10
        @test pr.sigma ≈ ref.sigma rtol = 1e-10
    end
    for alg in (NewtonStep(), ConstantRebalancedPortfolio(; w = [0.4, 0.3, 0.2, 0.1]),
                ForecastReversion(; me = SimpleExpectedReturns()))
        opt = OnlinePortfolioSelection(; rule = alg, w0 = fill(0.25, 4))
        v = po.port_opt_view(partial_fit!(opt, po.port_opt_view(VIEW_RD, 1:20, :)), 3)
        @test optimise(partial_fit!(v, one(VIEW_RD, 21:30))).w ≈ [1.0]
    end
end
