@testset "Tools" begin
    using PortfolioOptimisers, Statistics, StatsBase, Test, LinearAlgebra
    A = [0, 1, 1, 2, 3, 4, 5, 8]
    B = [2, 3, 3, 5, 8, 10, 15, 21]
    C = 13
    W = fweights([3, 5, 9, 8, 12, 3, 5, 9])
    @test PortfolioOptimisers.:⊙(C, A) == C * A
    @test PortfolioOptimisers.:⊘(A, C) == A / C
    @test PortfolioOptimisers.:⊘(C, C) == C / C
    @test PortfolioOptimisers.:⊕(A, B) == A + B
    @test PortfolioOptimisers.:⊕(C, B) == C .+ B
    @test PortfolioOptimisers.dot_scalar(C, A) == C * sum(A)
    @test PortfolioOptimisers.dot_scalar(A, C) == C * sum(A)
    # A product over the support of each row: `0 * NaN` is `NaN`, so the plain product
    # spreads a gap to every row, and this one reaches only the rows that read it (#1510).
    Ls = [1.0 0.0 2.0; 0.5 1.0 0.0; 0.0 0.0 3.0]
    x = [1.0, NaN, 2.0]
    @test all(isnan, Ls * x)
    px = PortfolioOptimisers.support_product(Ls, x)
    @test px[[1, 3]] == [5.0, 6.0]
    @test isnan(px[2])
    @test PortfolioOptimisers.support_product(Ls, [1.0, 2.0, 3.0]) == Ls * [1.0, 2.0, 3.0]
    Sg = [2.0 NaN 0.5; NaN NaN NaN; 0.5 NaN 1.0]
    S0 = [2.0 0.0 0.5; 0.0 0.0 0.0; 0.5 0.0 1.0]
    Pq = PortfolioOptimisers.support_product(Ls, Sg, Ls)
    @test isnan.(Pq) == [false true false; true true true; false true false]
    @test Pq[[1, 3], [1, 3]] == (Ls * S0 * transpose(Ls))[[1, 3], [1, 3]]
    Sf = [2.0 0.1 0.5; 0.1 1.0 0.0; 0.5 0.0 1.0]
    @test PortfolioOptimisers.support_product(Ls, Sf, Ls) == Ls * Sf * transpose(Ls)
    # A non-finite coefficient of the left operand is in its support, as in the plain product.
    @test isnan(PortfolioOptimisers.support_product([NaN 0.0], [1.0, 2.0])[1])
    @test isnan(PortfolioOptimisers.support_product([NaN 0.0], [1.0, NaN])[1])
    @test PortfolioOptimisers.vector_to_scalar_measure(StandardDeviationValue(), A) ==
          std(A)
    @test PortfolioOptimisers.vector_to_scalar_measure(VarianceValue(), A) == var(A)
    @test PortfolioOptimisers.vector_to_scalar_measure(SumValue(), A) == sum(A)
    @test PortfolioOptimisers.vector_to_scalar_measure(ProductValue(), A) == prod(A)
    @test PortfolioOptimisers.vector_to_scalar_measure(ModeValue(), A) == mode(A)
    @test PortfolioOptimisers.vector_to_scalar_measure(MedianValue(), A) == median(A)
    @test PortfolioOptimisers.vector_to_scalar_measure(StandardisedValue(), A) ==
          mean(A) / std(A)
    # A single value has no corrected standard deviation. The denominator is one, so the
    # reduction gives the mean itself instead of a `NaN`.
    @test PortfolioOptimisers.vector_to_scalar_measure(StandardisedValue(), [0.37]) == 0.37
    @test PortfolioOptimisers.vector_to_scalar_measure(StandardisedValue(), (0.37,)) == 0.37
    # An exact-zero standard deviation keeps its own guard.
    @test PortfolioOptimisers.vector_to_scalar_measure(StandardisedValue(),
                                                       [2.0, 2.0, 2.0]) ==
          2 / sqrt(eps(Float64))
    msv = StandardisedValue()
    @test factory(msv) === msv
    msv = factory(StandardisedValue(), W)
    @test msv.mv.w === W
    @test msv.sv.w === W
    vv = factory(VarianceValue(), W)
    @test vv.w === W
    vv = factory(VarianceValue(), W)
    @test vv.w === W
    mdv = factory(MedianValue(), W)
    @test mdv.w === W
end
@testset "@propagatable contract" begin
    using PortfolioOptimisers, Test
    PO = PortfolioOptimisers
    # The shipped guarantee: every `@propagatable` declaration satisfies the contract behind
    # the generated `factory`/`port_opt_view` methods. This is what precompilation asserts.
    @test !isempty(PO.PROPAGATABLE_CONTRACTS)
    @test isnothing(PO.check_propagatable_contracts())
    # A type declared outside this package must join the factory propagation chain (ADR 0002,
    # decision 4 and its 2026-08-17 amendment). Every name the expansion emits is escaped into
    # the caller, so a bare one resolves in the *declaring* module. This probe imports the
    # macro and nothing else, which is the least a caller can write, and it catches a bare name
    # of either kind: a private one throws an `UndefVarError`, and an exported one is worse --
    # `using` binds it implicitly, so the method definition declares a function of the caller's
    # own and the declaration then compiles and registers while carrying no method at all.
    n_registered = length(PO.PROPAGATABLE_CONTRACTS)
    foreign = Module(:PropagatableForeignProbe)
    # The import lands in its own `eval`: a block is macro-expanded as a unit, so a
    # `@propagatable` written beside its own `using` is expanded before that `using` runs.
    Base.eval(foreign, :(using PortfolioOptimisers))
    Base.eval(foreign, :(using PortfolioOptimisers: @propagatable))
    Base.eval(foreign, quote
                  @propagatable struct ForeignProbe{T1}
                      inner::T1
                  end
                  ForeignProbe(; inner = nothing) = ForeignProbe(inner)
              end)
    @test length(PO.PROPAGATABLE_CONTRACTS) == n_registered + 1
    @test PO.PROPAGATABLE_CONTRACTS[end] == (foreign.ForeignProbe, ())
    # `factory` in the declaring module is still this package's, not a new one of the caller's.
    # This is the assertion a bare exported name fails, and it fails silently: the two lines
    # above pass either way, because the declaration compiles and registers regardless.
    @test getglobal(foreign, :factory) === PO.factory
    @test parentmodule(getglobal(foreign, :factory)) === PO
    # The generated method is owned by the declaring module and lives on this package's
    # function, so the new type dispatches through the shipped chain.
    @test count(m -> m.module === foreign, methods(PO.factory)) == 1
    foreign_probe = foreign.ForeignProbe(; inner = 7)
    @test PO.factory(foreign_probe) === foreign_probe
    # The declaration was throwaway, so drop it again and leave the checked registry as found.
    pop!(PO.PROPAGATABLE_CONTRACTS)
    @test length(PO.PROPAGATABLE_CONTRACTS) == n_registered
    # A `@vprop` field also gives an `asset_axis_fields` method on this package's function,
    # which names the tagged fields.
    Base.eval(foreign,
              quote
                  @propagatable struct ForeignAxisProbe{T1, T2}
                      @vprop sets::T1
                      other::T2
                  end
                  ForeignAxisProbe(; sets = nothing, other = nothing) = ForeignAxisProbe(sets,
                                                                                         other)
              end)
    @test count(m -> m.module === foreign, methods(PO.asset_axis_fields)) == 1
    @test PO.asset_axis_fields(foreign.ForeignAxisProbe(; sets = 1, other = 2)) == (:sets,)
    pop!(PO.PROPAGATABLE_CONTRACTS)
    @test length(PO.PROPAGATABLE_CONTRACTS) == n_registered
    pool = PO.prior_result_property_pool()
    # `HighOrderPrior` forwards the whole of its `pr`, so the low-order names are in the
    # pool without being its fields.
    @test issubset((:mu, :sigma, :w, :kt, :sk), pool)
    @test issubset(fieldnames(PO.LowOrderPrior), pool)
    @test issubset(fieldnames(PO.HighOrderPrior), pool)
    # Declared in a throwaway module so the checked registry stays clean.
    m = Module(:PropagatableContractProbe)
    Base.eval(m, quote
                  struct KwMismatch{T1, T2}
                      inner::T1
                      typo::T2
                  end
                  KwMismatch(; inner = nothing, typoo = 1) = KwMismatch(inner, typoo)
                  struct Slurped{T1}
                      inner::T1
                  end
                  Slurped(; kwargs...) = Slurped(get(kwargs, :inner, nothing))
                  struct Named{T1}
                      inner::T1
                  end
                  Named(; inner = nothing) = Named(inner)
              end)
    # A field the outer keyword constructor does not name, with its near-miss suggestion.
    kwmsgs = PO.propagatable_contract_violations(m.KwMismatch, (), pool)
    @test length(kwmsgs) == 1
    @test occursin("field `typo` is not a keyword", kwmsgs[1])
    @test occursin("did you mean `typoo`?", kwmsgs[1])
    # A `kwargs...` slurp accepts the keyword and discards it, so it must not satisfy the
    # contract.
    @test PO.propagatable_keywords(m.Slurped) == Symbol[]
    @test length(PO.propagatable_contract_violations(m.Slurped, (), pool)) == 1
    # A named keyword does satisfy it.
    @test PO.propagatable_keywords(m.Named) == [:inner]
    @test isempty(PO.propagatable_contract_violations(m.Named, (), pool))
    # An `@pprop` field absent from every prior result carrier.
    prmsgs = PO.propagatable_contract_violations(m.Named, (:sgima,), pool)
    @test length(prmsgs) == 1
    @test occursin("`@pprop` field `sgima` is not a property of a prior result", prmsgs[1])
    @test occursin("did you mean `sigma`?", prmsgs[1])
    # Every violation is reported, not just the first.
    allmsgs = PO.propagatable_contract_violations(m.KwMismatch, (:sgima, :muu), pool)
    @test length(allmsgs) == 3
end
@testset "propagation tag table" begin
    using PortfolioOptimisers, Test
    PO = PortfolioOptimisers
    # The shipped guarantee: every row of the tag table has a stub macro, a field transform
    # and a channel, so a tag cannot parse and then never propagate (ADR 0061).
    @test isnothing(PO.check_prop_tag_macros())
    @test PO.PROP_TAG_MACRO_NAMES == map(tag -> Symbol("@", tag), PO.PROP_TAG_NAMES)
    # A tag is looked up in the table, in both spellings a `:macrocall` head takes: a bare
    # `Symbol` in a hand-written struct body, and a `GlobalRef` once another macro expanded
    # around it.
    for tag in PO.PROP_TAG_NAMES
        @test PO.prop_tag(Symbol("@", tag)) === tag
        @test PO.prop_tag(GlobalRef(PO, Symbol("@", tag))) === tag
        @test PO.is_prop_tag_call(Expr(:macrocall, Symbol("@", tag), nothing, :a))
    end
    # A macro outside the table is not a tag. It used to fall through to `@wprop`, which
    # substituted observation weights into the field with no diagnostic.
    @test isnothing(PO.prop_tag(Symbol("@sixth")))
    @test isnothing(PO.prop_tag(:a))
    @test isnothing(PO.prop_tag(1))
    @test !PO.is_prop_tag_call(Expr(:macrocall, Symbol("@sixth"), nothing, :a))
    sixth = Expr(:macrocall, Symbol("@sixth"), nothing, :a)
    @test PO.peel_prop_tags(sixth) == (Set{Symbol}(), sixth)
    # Stacked tags peel in either order, and the whole stack is recorded.
    stacked = Expr(:macrocall, Symbol("@pprop"), nothing,
                   Expr(:macrocall, Symbol("@wprop"), nothing, :(w::T1)))
    @test PO.peel_prop_tags(stacked) == (Set([:pprop, :wprop]), :(w::T1))
    # The parser answers one entry per table row, and every declared field.
    tagged, all_fields, new_body = PO.propagatable_parse_body(quote
                                                                  @fprop @vprop a
                                                                  @pprop @wprop w
                                                                  @cprop slv
                                                                  plain
                                                              end)
    @test issetequal(keys(tagged), PO.PROP_TAG_NAMES)
    @test tagged[:fprop] == [:a]
    @test tagged[:vprop] == [:a]
    @test tagged[:pprop] == [:w]
    @test tagged[:wprop] == [:w]
    @test tagged[:cprop] == [:slv]
    @test all_fields == [:a, :w, :slv, :plain]
    @test !any(PO.is_prop_tag_call, new_body.args)
    # The gate decides whether a channel emits a method at all.
    @test PO.prop_channel_active(:factory, tagged)
    @test PO.prop_channel_active(:view, tagged)
    @test PO.prop_channel_active(:prior, tagged)
    untagged = Dict{Symbol, Vector{Symbol}}(tag => Symbol[] for tag in PO.PROP_TAG_NAMES)
    @test !PO.prop_channel_active(:factory, untagged)
    @test !PO.prop_channel_active(:view, untagged)
    @test !PO.prop_channel_active(:prior, untagged)
    @test PO.prop_channel_active(:obs, tagged)
    @test !PO.prop_channel_active(:obs, untagged)
    # `@wprop` alone opens the factory and observation channels, and neither of the others.
    wonly = merge(untagged, Dict(:wprop => [:w]))
    @test PO.prop_channel_active(:factory, wonly)
    @test PO.prop_channel_active(:obs, wonly)
    @test !PO.prop_channel_active(:view, wonly)
    @test !PO.prop_channel_active(:prior, wonly)
    # `@fprop` opens the observation channel too (#1960), so a cut of the observations
    # reaches the weights of a child at any depth, through a wrapper with no weights of its
    # own.
    fonly = merge(untagged, Dict(:fprop => [:a]))
    @test PO.prop_channel_active(:factory, fonly)
    @test PO.prop_channel_active(:obs, fonly)
    # `@oprop` opens the observation channel alone, and only that channel reads it.
    oonly = merge(untagged, Dict(:oprop => [:a]))
    @test PO.prop_channel_active(:obs, oonly)
    @test !PO.prop_channel_active(:factory, oonly)
    @test !PO.prop_channel_active(:view, oonly)
    @test !PO.prop_channel_active(:prior, oonly)
    @test only(PO.prop_channel_pairs(:obs, oonly, [:a], :x, PO, (:i,))).args[2] ==
          :($(PO).obs_weights_view(x.a, i))
    @test only(PO.prop_channel_pairs(:factory, oonly, [:a], :x, PO, ())).args[2] == :(x.a)
    # The precedence is data, and the prior channel puts `@pprop` above `@fprop` (ADR 0012).
    pairs = PO.prop_channel_pairs(:prior, tagged, all_fields, :xr, PO, (:pr,))
    @test [p.args[1] for p in pairs] == all_fields
    @test pairs[2].args[2] == :($(PO).sel(xr.w, getproperty(pr, :w)))
    @test pairs[3].args[2] == :($(PO).sel(xr.slv, $(PO)._ctx(args...)))
    @test pairs[4].args[2] == :(xr.plain)
    both = merge(untagged, Dict(:pprop => [:a], :fprop => [:a]))
    prior_pair = only(PO.prop_channel_pairs(:prior, both, [:a], :xr, PO, (:pr,)))
    @test prior_pair.args[2] == :($(PO).sel(xr.a, getproperty(pr, :a)))
    # The factory channel does not know `@pprop`, so the same field recurses there instead.
    factory_pair = only(PO.prop_channel_pairs(:factory, both, [:a], :x, PO, ()))
    @test factory_pair.args[2] == :($(PO).factory(x.a, args...; kwargs...))
    #=
    A tag means what its CHANNEL says it means. `@wprop` names the same field in the factory
    channel and in the observation channel, and the two transforms differ: `factory`
    REPLACES the field with an incoming `ObsWeights`, while `obs_weights_view` INDEXES the
    value already there. This is why `prop_tag_expr` takes the channel as well as the tag,
    and it is what lets a weights field join the observation-axis view with no second tag.
    =#
    obs_pairs = PO.prop_channel_pairs(:obs, tagged, all_fields, :x, PO, (:i,))
    @test [p.args[1] for p in obs_pairs] == all_fields
    # `@fprop` recurses, `@wprop` indexes, everything else is carried through.
    @test obs_pairs[1].args[2] == :($(PO).obs_weights_view(x.a, i))
    @test obs_pairs[2].args[2] == :($(PO).obs_weights_index(x.w, i))
    @test obs_pairs[4].args[2] == :(x.plain)
    # The same field, the same tag, a different channel, a different transform.
    factory_w = PO.prop_channel_pairs(:factory, wonly, [:w], :x, PO, ())[1].args[2]
    obs_w = PO.prop_channel_pairs(:obs, wonly, [:w], :x, PO, (:i,))[1].args[2]
    @test factory_w == :($(PO)._wprop(x.w, args...; kwargs...))
    @test obs_w == :($(PO).obs_weights_index(x.w, i))
    @test factory_w != obs_w
    # Indexing, not viewing: a `view` of an `AbstractWeights` is a `SubArray`, which the
    # weighted `Statistics.std` methods do not accept.
    aw = StatsBase.AnalyticWeights(collect(1.0:10.0))
    @test isa(PO.nothing_scalar_array_getindex(aw, 3:5), StatsBase.AnalyticWeights)
    # A table row with no field transform errors rather than taking another tag's transform.
    @test_throws ErrorException PO.prop_tag_expr(:factory, :sixth, :a, :(x.a), PO, ())
    # `@vprop` has no transform in the observation channel, and asking for one errors rather
    # than silently taking the view channel's.
    @test_throws ErrorException PO.prop_tag_expr(:obs, :vprop, :a, :(x.a), PO, (:i,))
    # Every row is complete in every channel that names it.
    @test isnothing(PO.check_prop_tag_macros())
end
@testset "AbstractVectorToScalarMeasure: each weighted branch carries its own denominator" begin
    using PortfolioOptimisers, Test, Statistics, StatsBase
    PO = PortfolioOptimisers
    #=
    Condition 2 of the sweep of `src/02_Tools.jl`, issue #441. Every number below is computed
    from the closed form the docstring states and compared with what the code returns. The
    weighted branch of every measure was uncovered before this testset, so the whole weighted
    half of the family shipped with no number pinned to it.

    The vector `[1.0, 2.0, 3.0, 4.0]` with the weights `[0.1, 0.2, 0.3, 0.4]` is the case the
    `MedianValue` docstring works, so the same pair drives every measure here.
    =#
    v = [1.0, 2.0, 3.0, 4.0]
    t = (1.0, 2.0, 3.0, 4.0)
    wv = [0.1, 0.2, 0.3, 0.4]
    # --- MeanValue: the weighted mean divides by the weight total, not by the length. ---
    wm = PO.vector_to_scalar_measure(MeanValue(; w = pweights(wv)), v)
    @test wm == sum(wv .* v) / sum(wv)
    @test wm == 3.0
    # The unweighted branch is the plain mean, so the weights move the answer by 0.5.
    @test PO.vector_to_scalar_measure(MeanValue(), v) == 2.5
    # The tuple method collects first, so it answers with the same number.
    @test PO.vector_to_scalar_measure(MeanValue(; w = pweights(wv)), t) == wm
    #=
    --- MedianValue: the weighted case INTERPOLATES. ---

    `Statistics.median(val, w)` is the weighted 0.5-quantile, not an order statistic, so the
    answer need not be an entry of the input. A test that assumes an order statistic passes on
    a symmetric input and fails on a real one, which is why the input here is asymmetric.
    =#
    wmed = PO.vector_to_scalar_measure(MedianValue(; w = weights(wv)), v)
    @test wmed == median(v, weights(wv))
    @test isapprox(wmed, 17 / 6; atol = 1e-15)
    @test wmed ∉ v
    # The order statistic the naive reading expects: the first value whose cumulative weight
    # reaches one half. It is 3.0, and it is wrong by 1/6.
    @test v[findfirst(>=(0.5), cumsum(wv))] == 3.0
    @test !isapprox(wmed, 3.0; atol = 1e-3)
    @test PO.vector_to_scalar_measure(MedianValue(), v) == 2.5
    @test PO.vector_to_scalar_measure(MedianValue(; w = weights(wv)), t) == wmed
    #=
    --- StandardDeviationValue and VarianceValue: `corrected` AND the weights TYPE pick the denominator. ---

    The uncorrected weighted variance is the weighted sum of the squared deviations from the
    weighted mean, divided by the weight total. Each corrected weights type then divides that
    same numerator by a different denominator, so the four answers below are four numbers.
    =#
    ss = sum(wv .* (v .- wm) .^ 2)
    @test ss == 1.0
    @test PO.vector_to_scalar_measure(VarianceValue(; w = weights(wv), corrected = false),
                                      v) == ss
    @test PO.vector_to_scalar_measure(StandardDeviationValue(; w = weights(wv),
                                                             corrected = false), v) ==
          sqrt(ss)
    # `AnalyticWeights`: the reliability correction, 1 - sum of the squared normalised weights.
    @test PO.vector_to_scalar_measure(VarianceValue(; w = aweights(wv), corrected = true),
                                      v) == ss / (1 - sum(abs2, wv))
    @test PO.vector_to_scalar_measure(VarianceValue(; w = aweights(wv), corrected = true),
                                      v) == 10 / 7
    # `FrequencyWeights`: the counts are repetitions, so the denominator is their sum less one.
    fw = [1.0, 2.0, 3.0, 4.0]
    @test PO.vector_to_scalar_measure(VarianceValue(; w = fweights([1, 2, 3, 4]),
                                                    corrected = true), v) ==
          sum(fw .* (v .- wm) .^ 2) / (sum(fw) - 1)
    @test PO.vector_to_scalar_measure(VarianceValue(; w = fweights([1, 2, 3, 4]),
                                                    corrected = true), v) == 10 / 9
    # `ProbabilityWeights`: n / ((n - 1) * weight total), with n the count of non-zero weights.
    @test PO.vector_to_scalar_measure(VarianceValue(; w = pweights(wv), corrected = true),
                                      v) == ss * 4 / (3 * sum(wv))
    @test PO.vector_to_scalar_measure(VarianceValue(; w = pweights(wv), corrected = true),
                                      v) == 4 / 3
    # The four denominators are four different numbers, so the weights type is half the choice.
    @test length(unique([10 / 7, 10 / 9, 4 / 3, ss])) == 4
    # The tuple methods of both measures collect first and answer with the same numbers.
    @test PO.vector_to_scalar_measure(VarianceValue(; w = aweights(wv), corrected = true),
                                      t) == 10 / 7
    @test PO.vector_to_scalar_measure(StandardDeviationValue(; w = aweights(wv),
                                                             corrected = true), t) ==
          sqrt(10 / 7)
    #=
    Issue #444, settled by ADR 0087. A plain `Weights` with the default `corrected = true`
    raises at the reduction, not at the constructor, and `factory` reaches the same state with
    no `StandardDeviationValue` in the caller's hand: it replaces the `w` of the default `sv = StandardDeviationValue()`
    and leaves `corrected` at `true`. This is the behaviour that ships. The library writes one
    bias-correction default rather than deferring to the callee's, because upstream carries no
    single default to defer to.
    =#
    @test_throws ArgumentError PO.vector_to_scalar_measure(StandardDeviationValue(;
                                                                                  w = weights(wv)),
                                                           v)
    @test_throws ArgumentError PO.vector_to_scalar_measure(VarianceValue(; w = weights(wv)),
                                                           v)
    @test_throws ArgumentError PO.vector_to_scalar_measure(factory(StandardisedValue(),
                                                                   weights(wv)), v)
    # The same call with a weights type that does support the correction answers a number.
    @test PO.vector_to_scalar_measure(factory(StandardisedValue(), aweights(wv)), v) ==
          wm / sqrt(10 / 7)
    # Issue 1954. A corrected weighted reduction of one entry has a divisor of zero. It is
    # `NaN`, as the unweighted reduction of one entry is, and not the `Inf` that the rounding of
    # the weighted mean gives. So the standardised value of one entry is the entry itself.
    for W in (aweights, pweights, fweights), x in (0.013, -0.37, 0.1)
        @test isnan(PO.vector_to_scalar_measure(StandardDeviationValue(; w = W([0.4])),
                                                [x]))
        @test isnan(PO.vector_to_scalar_measure(VarianceValue(; w = W([0.4])), (x,)))
        @test PO.vector_to_scalar_measure(factory(StandardisedValue(), W([0.4])), [x]) ≈ x
    end
    @test isnan(PO.vector_to_scalar_measure(StandardDeviationValue(), [0.013]))
    #=
    ADR 0087, the consistency the written default buys. The variance path and the covariance
    path answer the same number over the same data, on both branches, and they refuse a plain
    `Weights` together. `GeneralCovariance` reaches that agreement only because it writes
    `StatsBase.SimpleCovariance(; corrected = true)`: that estimator's own default is `false`,
    and under it the unweighted covariance would leave the unweighted variance.
    =#
    Xm = hcat(v, reverse(v))
    aw = aweights(wv)
    @test isapprox(var(SimpleVariance(), Xm)[1], cov(GeneralCovariance(), Xm)[1, 1])
    @test isapprox(var(factory(SimpleVariance(), aw), Xm)[1],
                   cov(factory(GeneralCovariance(), aw), Xm)[1, 1])
    @test_throws ArgumentError cov(factory(GeneralCovariance(), weights(wv)), Xm)
    @test_throws ArgumentError var(factory(SimpleVariance(), weights(wv)), Xm)
    #=
    ADR 0088. The comparison holds by hand as well as through `factory`. A `SimpleVariance`
    centres on the mean that its own `w` weights, and `GeneralCovariance` always centres on the
    weighted mean, so the two paths agree whether or not the caller spells the weights into
    `me`. Writing them into `me` changes nothing, because `ve.w` reaches the centre either way.
    =#
    @test isapprox(var(SimpleVariance(; me = SimpleExpectedReturns(; w = aw), w = aw), Xm)[1],
                   cov(GeneralCovariance(; w = aw), Xm)[1, 1])
    @test isapprox(var(SimpleVariance(; w = aw), Xm)[1],
                   cov(GeneralCovariance(; w = aw), Xm)[1, 1])
    #=
    The `mean` keyword is the escape hatch ADR 0088 leaves for a centre that the estimator's
    own weights do not describe. It reaches the unweighted centre, which is the number the
    matrix path answered before the ADR, and it leaves the covariance path again.
    =#
    @test !isapprox(var(SimpleVariance(; w = aw), Xm;
                        mean = Statistics.mean(SimpleExpectedReturns(), Xm; dims = 1))[1],
                    cov(GeneralCovariance(; w = aw), Xm)[1, 1])
    #=
    The estimator's own default is the one the library declines to inherit. Under it the
    unweighted covariance leaves the unweighted variance, which is why the written `true` in
    `GeneralCovariance` is load-bearing rather than redundant.
    =#
    @test StatsBase.SimpleCovariance().corrected == false
    @test !isapprox(cov(GeneralCovariance(; ce = StatsBase.SimpleCovariance()), Xm)[1, 1],
                    var(SimpleVariance(), Xm)[1])
    # --- The `Function` branch reduces with the function it is given. ---
    @test PO.vector_to_scalar_measure(sum, v) == 10.0
    @test PO.vector_to_scalar_measure(sum, t) == 10.0
    @test PO.vector_to_scalar_measure(maximum, v) == 4.0
end
# Two `AbstractDynamicWeights` probes for the test set below. The first resolves a vector to
# probability weights proportional to the position of each observation. The second has no
# method, so it reaches the fallback that raises.
using StatsBase: StatsBase
struct RampProbeWeights <: PortfolioOptimisers.AbstractDynamicWeights end
function PortfolioOptimisers.get_observation_weights(::RampProbeWeights, X::AbstractVector;
                                                     kwargs...)
    return StatsBase.pweights(collect(1.0:length(X)))
end
struct UnresolvedProbeWeights <: PortfolioOptimisers.AbstractDynamicWeights end
@testset "AbstractVectorToScalarMeasure: a weighted measure resolves dynamic weights against the data" begin
    using PortfolioOptimisers, Test, Statistics, StatsBase
    PO = PortfolioOptimisers
    #=
    Issue #1824. The weighted value measures gave their `w` to `Statistics` as it was. Their
    constructors take an `AbstractDynamicWeights`, and with one `median`, `std` and `var` raised
    a `MethodError`, and `mean` read the vector as a function. JET found it when the alias
    `ObsWeights` took the plain spelling, because it then split the union. Each measure now
    resolves its weights against the data with `get_observation_weights`.
    =#
    v = [1.0, 2.0, 3.0, 4.0]
    t = (1.0, 2.0, 3.0, 4.0)
    w = pweights([1.0, 2.0, 3.0, 4.0])
    for M in (MeanValue, MedianValue)
        @test PO.vector_to_scalar_measure(M(; w = RampProbeWeights()), v) ==
              PO.vector_to_scalar_measure(M(; w = w), v)
        @test PO.vector_to_scalar_measure(M(; w = RampProbeWeights()), t) ==
              PO.vector_to_scalar_measure(M(; w = w), v)
    end
    # The weighted mean of the ramp: (1 + 4 + 9 + 16) / (1 + 2 + 3 + 4).
    @test PO.vector_to_scalar_measure(MeanValue(; w = RampProbeWeights()), v) == 3.0
    for M in (StandardDeviationValue, VarianceValue), corrected in (true, false)
        @test PO.vector_to_scalar_measure(M(; w = RampProbeWeights(),
                                            corrected = corrected), v) ==
              PO.vector_to_scalar_measure(M(; w = w, corrected = corrected), v)
        @test PO.vector_to_scalar_measure(M(; w = RampProbeWeights(),
                                            corrected = corrected), t) ==
              PO.vector_to_scalar_measure(M(; w = w, corrected = corrected), v)
    end
    # A dynamic weight with no method for a vector raises the error that names the method.
    for M in (MeanValue, MedianValue, StandardDeviationValue, VarianceValue)
        @test_throws PO.ObservationWeightsError PO.vector_to_scalar_measure(M(;
                                                                              w = UnresolvedProbeWeights()),
                                                                            v)
    end
end
# An `AbstractDynamicWeights` that gives the weights that it holds.
struct StatedProbeWeights{T} <: PortfolioOptimisers.AbstractDynamicWeights
    w::T
end
function PortfolioOptimisers.get_observation_weights(d::StatedProbeWeights,
                                                     ::AbstractVector; kwargs...)
    return d.w
end
@testset "AbstractVectorToScalarMeasure: a dynamic weight type obeys the rule of the constructor (#3036)" begin
    using PortfolioOptimisers, Test, StatsBase
    PO = PortfolioOptimisers
    v = [0.2, 0.6, 0.7]
    measures = (MeanValue, MedianValue, StandardDeviationValue, VarianceValue)
    for M in measures
        # The constructor refuses fixed weights, and the reduction refuses the same dynamic ones.
        # The mean of the first weights is 1.1, and that of the second is in the range of `v`.
        # `aweights` refuses a weight that is not finite, because it checks the sum of the
        # weights. A stated sum passes that check, so these weights reach the check of the
        # library.
        for w in (aweights([-1.0, 1.0, 1.0]), aweights([1.0, -0.5, 3.0]),
                  Weights([1.0, NaN, 1.0], 2.0), Weights([1.0, Inf, 1.0], 2.0))
            @test_throws DomainError M(; w = w)
            @test_throws DomainError PO.vector_to_scalar_measure(M(;
                                                                   w = StatedProbeWeights(w)),
                                                                 v)
            @test_throws DomainError PO.vector_to_scalar_measure(M(;
                                                                   w = StatedProbeWeights(w)),
                                                                 Tuple(v))
        end
        w = aweights([1.0, 0.0, 3.0])
        @test PO.vector_to_scalar_measure(M(; w = StatedProbeWeights(w)), v) ==
              PO.vector_to_scalar_measure(M(; w = w), v)
    end
    # The error names the type, the position and the weight.
    w = StatedProbeWeights(aweights([1.0, -0.5, 3.0]))
    e = try
        PO.vector_to_scalar_measure(MeanValue(; w = w), v)
    catch err
        err
    end
    @test e isa DomainError && e.val == -0.5
    @test occursin("StatedProbeWeights gave a negative weight at position 2 of 3", e.msg)
    # `StandardisedValue` reads each of its two measures.
    negative = aweights([-1.0, 1.0, 1.0])
    for msv in (StandardisedValue(; mv = MeanValue(; w = StatedProbeWeights(negative))),
                StandardisedValue(; sv = StandardDeviationValue(; w = StatedProbeWeights(negative))))
        @test_throws DomainError PO.vector_to_scalar_measure(msv, v)
    end
    # Fixed weights are the stored object, with no check and no copy.
    w = aweights([1.0, 2.0, 3.0])
    @test PO.measure_weights(w, v) === w
end
@testset "finite_vec_to_real_measure skips the non-finite entries and their weights (#2004)" begin
    using PortfolioOptimisers, Test, Statistics, StatsBase
    PO = PortfolioOptimisers
    #=
    Issue #2004. The correlation with a constant column is NaN under a `ce` with no repair, so
    the summary of every column of the correlation matrix was NaN. The summary now reads the
    finite entries alone, and a weighted measure loses the weight of each skipped entry.
    =#
    v = [1.0, NaN, 3.0, Inf, 4.0]
    f = [1.0, 3.0, 4.0]
    fin = isfinite.(v)
    wv = [1.0, 5.0, 3.0, 7.0, 2.0]
    # A vector with every entry finite gives the value of the measure on the full vector.
    for M in
        (MeanValue(), MedianValue(), StandardDeviationValue(), MaximumValue(), sum, 0.5)
        @test PO.finite_vec_to_real_measure(M, f) == PO.vector_to_scalar_measure(M, f)
        @test PO.finite_vec_to_real_measure(M, v) == PO.vector_to_scalar_measure(M, f)
    end
    # The fixed weights of each weighted measure lose the weights of the skipped entries.
    for W in (aweights, pweights), M in (MeanValue, MedianValue)
        @test PO.finite_vec_to_real_measure(M(; w = W(wv)), v) ==
              PO.vector_to_scalar_measure(M(; w = W(wv[fin])), f)
    end
    for M in (StandardDeviationValue, VarianceValue), corrected in (true, false)
        @test PO.finite_vec_to_real_measure(M(; w = aweights(wv), corrected = corrected),
                                            v) ==
              PO.vector_to_scalar_measure(M(; w = aweights(wv[fin]), corrected = corrected),
                                          f)
    end
    # The weighted mean of the entries 1, 3 and 4 under the weights 1, 3 and 2.
    @test PO.finite_vec_to_real_measure(MeanValue(; w = aweights(wv)), v) ==
          (1 + 9 + 8) / (1 + 3 + 2)
    # A composed measure cuts the weights of each of its parts.
    @test PO.finite_vec_to_real_measure(factory(StandardisedValue(), aweights(wv)), v) ==
          PO.vector_to_scalar_measure(factory(StandardisedValue(), aweights(wv[fin])), f)
    # A dynamic weight stays, and resolves on the finite entries.
    @test PO.finite_vec_to_real_measure(MeanValue(; w = RampProbeWeights()), v) ==
          PO.vector_to_scalar_measure(MeanValue(; w = pweights([1.0, 2.0, 3.0])), f)
    # A vector with no finite entry has no entry to skip to, and the measure reads it whole.
    @test isnan(PO.finite_vec_to_real_measure(MeanValue(), [NaN, NaN]))
    @test PO.finite_vec_to_real_measure(0.5, [NaN, NaN]) == 0.5
    # A cut that keeps only entries of zero weight leaves no weighted sample, and each
    # weighted measure answers `NaN` (ADR 0229). The median raised an `ArgumentError` (#2708).
    wz = aweights([0.0, 1.0, 0.0])
    for M in (MeanValue, MedianValue, StandardDeviationValue, VarianceValue)
        @test isnan(PO.finite_vec_to_real_measure(M(; w = wz), [1.0, NaN, 3.0]))
    end
    @test isnan(PO.vector_to_scalar_measure(MedianValue(; w = aweights(zeros(2))),
                                            [1.0f0, 3.0f0]))
    @test PO.vector_to_scalar_measure(MedianValue(; w = aweights(zeros(2))),
                                      [1.0f0, 3.0f0]) isa Float32
end
@testset "The view and index seam selects the axis its verb names" begin
    using PortfolioOptimisers, Test, StatsBase, LinearAlgebra
    PO = PortfolioOptimisers
    #=
    Condition 2 of the sweep of `src/02_Tools.jl`, issue #441. The seam has two verbs of two
    shapes each: a VIEW verb and a GETINDEX verb, each with a square form and an odd-order
    form. The square form reads the SAME index on both axes, because its subject is a
    per-asset square matrix; the odd-order form reads two different indices, because its
    subject is an `N x N^k` co-moment matrix. Reading one for the other transposes the
    selection in silence, so both are pinned here against hand-written answers.
    =#
    S = [1.0 2.0 3.0; 4.0 5.0 6.0; 7.0 8.0 9.0]
    vs = VectorScalar([1.0, 2.0, 3.0], 4.2)
    # --- the passthrough Union: a value that carries no asset axis is returned itself ---
    for x in (nothing, 3.0, :a => 1, [:a => 1, :b => 2], Dict(:a => 1), UniformValues(),
              MeanValue(), MinimumValue())
        @test PO.nothing_scalar_array_view(x, 1:2) === x
    end
    #=
    The tenth member of that Union is `StatsBase.CovarianceEstimator`, and it is the reason
    the Union is longer than the getindex verb's. `SimpleVariance` is a
    `StatsBase.CovarianceEstimator` and it is NOT an `AbstractEstimator`, so it reaches the
    view verb through that member alone. The docstring of `nothing_scalar_array_view` omitted
    the member until #441 measured it.
    =#
    sve = SimpleVariance()
    @test sve isa StatsBase.CovarianceEstimator
    @test !(sve isa PO.AbstractEstimator)
    @test PO.nothing_scalar_array_view(sve, 1:2) === sve
    # The getindex verb's passthrough list is shorter, so the same value has no method there.
    @test_throws MethodError PO.nothing_scalar_array_getindex(sve, 1:2)
    # --- the view verb over each remaining shape ---
    @test PO.nothing_scalar_array_view([1.0, 2.0, 3.0], 2:3) == [2.0, 3.0]
    @test isa(PO.nothing_scalar_array_view([1.0, 2.0, 3.0], 2:3), SubArray)
    # A `VectorScalar` keeps its scalar part, which carries no asset axis, and views its vector.
    vsv = PO.nothing_scalar_array_view(vs, 2:3)
    @test isa(vsv, VectorScalar)
    @test vsv.v == [2.0, 3.0]
    @test vsv.s === 4.2
    # A matrix takes the SAME index on both axes.
    @test PO.nothing_scalar_array_view(S, [1, 3]) == [1.0 3.0; 7.0 9.0]
    # A vector of vectors, matrices or `VectorScalar`s applies the rule to each element, and the
    # outer vector keeps its own length: the index reaches the elements, never the vector.
    nested = PO.nothing_scalar_array_view([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], 2:3)
    @test length(nested) == 2
    @test nested[1] == [2.0, 3.0]
    @test nested[2] == [5.0, 6.0]
    nested_vs = PO.nothing_scalar_array_view([vs, vs], 1:2)
    @test length(nested_vs) == 2
    @test nested_vs[1].v == [1.0, 2.0]
    @test nested_vs[1].s === 4.2
    # --- the odd-order view verb reads TWO indices ---
    @test isnothing(PO.nothing_scalar_array_view_odd_order(nothing, 1:2, 1:2))
    @test PO.nothing_scalar_array_view_odd_order(S, [1, 3], [2]) ==
          reshape([2.0, 8.0], 2, 1)
    # The two indices are not interchangeable, so the square verb answers differently.
    @test PO.nothing_scalar_array_view_odd_order(S, [1, 3], [1, 3]) ==
          PO.nothing_scalar_array_view(S, [1, 3])
    @test PO.nothing_scalar_array_view_odd_order(S, [1, 3], [2, 3]) !=
          PO.nothing_scalar_array_view(S, [1, 3])
    # --- the getindex verb: the same rules, and a copy rather than a view ---
    @test PO.nothing_scalar_array_getindex(nothing, 1:2) === nothing
    @test PO.nothing_scalar_array_getindex([1.0, 2.0, 3.0], 2:3) == [2.0, 3.0]
    @test !isa(PO.nothing_scalar_array_getindex([1.0, 2.0, 3.0], 2:3), SubArray)
    gvs = PO.nothing_scalar_array_getindex(vs, [1, 3])
    @test isa(gvs, VectorScalar)
    @test gvs.v == [1.0, 3.0]
    @test gvs.s === 4.2
    @test PO.nothing_scalar_array_getindex(S, [1, 3]) == [1.0 3.0; 7.0 9.0]
    gnested = PO.nothing_scalar_array_getindex([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], 1:2)
    @test length(gnested) == 2
    @test gnested[1] == [1.0, 2.0]
    @test gnested[2] == [4.0, 5.0]
    gmat = PO.nothing_scalar_array_getindex([S, S], [1, 3])
    @test length(gmat) == 2
    @test gmat[1] == [1.0 3.0; 7.0 9.0]
    #=
    The element type is what selects the nested method, and it must be a subtype of the
    method's `Union`. A vector holding a vector AND a matrix has the element type
    `Array{Float64}`, which is a subtype of neither `AbstractVector` nor `AbstractMatrix`, so
    such a vector falls through to the plain vector method and the index selects ELEMENTS of
    the outer vector instead of assets. The library builds no such vector; this pins the
    boundary so a later change does not cross it without a test saying so.
    =#
    mixed = [[1.0, 2.0, 3.0], S]
    @test eltype(mixed) == Array{Float64}
    @test !(eltype(mixed) <: Union{<:AbstractVector, <:AbstractMatrix, <:VectorScalar})
    @test PO.nothing_scalar_array_getindex(mixed, 1:2) == mixed
    @test isnothing(PO.nothing_scalar_array_getindex_odd_order(nothing, 1:2, 1:2))
    @test PO.nothing_scalar_array_getindex_odd_order(S, [1, 3], [2]) ==
          reshape([2.0, 8.0], 2, 1)
    #=
    Indexing rather than viewing is the whole point of the getindex verb in the observation
    channel: it preserves the `AbstractWeights` subtype, which a `view` does not, and the
    weighted `Statistics.std` methods dispatch on that subtype.
    =#
    aw = aweights(collect(1.0:10.0))
    @test isa(PO.nothing_scalar_array_getindex(aw, 3:5), AnalyticWeights)
    @test PO.nothing_scalar_array_getindex(aw, 3:5) == [3.0, 4.0, 5.0]
    # --- port_opt_view: the leaf and the `VectorScalar` method agree ---
    @test isnothing(PO.port_opt_view(nothing, 1))
    @test isnothing(PO.port_opt_view(nothing, 1, S))
    @test PO.port_opt_view([1.0, 2.0, 3.0], 2:3) == [2.0, 3.0]
    # The `VectorScalar` method exists so a threaded tail resolves there; both routes agree.
    tailed = PO.port_opt_view(vs, 2:3, S)
    @test tailed.v == [2.0, 3.0]
    @test tailed.s === 4.2
    @test PO.port_opt_view(vs, 2:3).v == tailed.v
    # The vector method views each element and keeps the outer length.
    pov = PO.port_opt_view([MeanValue(), nothing], 1:2)
    @test length(pov) == 2
    @test pov[1] == MeanValue()
    @test isnothing(pov[2])
    # --- obs_weights_view: the universal fallback, and the vector method ---
    @test PO.obs_weights_view(MinimumValue(), 1:2) == MinimumValue()
    owv = PO.obs_weights_view([MeanValue(; w = aw), MedianValue(; w = aw)], 3:5)
    @test length(owv) == 2
    @test owv[1].w == [3.0, 4.0, 5.0]
    @test owv[2].w == [3.0, 4.0, 5.0]
    @test isa(owv[1].w, AnalyticWeights)
    # --- get_window: the window is a row selection, and `dims` is read ---
    X = [1.0 2.0 3.0; 4.0 5.0 6.0; 7.0 8.0 9.0; 10.0 11.0 12.0]
    @test PO.get_window(nothing, X) === Colon()
    @test PO.get_window(Colon(), X) === Colon()
    # A 4 x 3 matrix separates the two axes: the last two rows are 3:4, the last two columns 2:3.
    @test PO.get_window(2, X, 1) == 3:4
    @test PO.get_window(2, X, 2) == 2:3
    @test PO.get_window(2, [1.0, 2.0, 3.0]) == 2:3
    # A window longer than the axis is clamped to the whole axis rather than running past it.
    @test PO.get_window(99, X, 1) == 1:4
    # An explicit index vector is returned unchanged.
    @test PO.get_window([1, 3], X) == [1, 3]
    #=
    --- fourth_moment_index_generator ---

    `(c - 1) * N + r` is the column-major linear index of the pair `(r, c)`, and that pair is
    one axis of the SQUARE cokurtosis matrix, which is `N^2 x N^2`. For `N = 3` and the assets
    `[1, 3]` the four pairs are (1,1), (3,1), (1,3) and (3,3), whose linear indices are 1, 3,
    7 and 9.
    =#
    N = 3
    idx = PO.fourth_moment_index_generator(N, [1, 3])
    @test idx == [1, 3, 7, 9]
    @test idx == [(c - 1) * N + r for c in [1, 3] for r in [1, 3]]
    @test length(PO.fourth_moment_index_generator(N, [1, 2, 3])) == 9
    # --- traverse_concrete_subtypes ---
    #=
    A `subtypes` census run in a REPL shared with other sessions is contaminated by the types
    those sessions defined, so the result is filtered on the declaring module before it is
    counted.
    =#
    cts = PO.traverse_concrete_subtypes(PO.AbstractVectorToScalarMeasure)
    # A struct type is a `DataType` or a `UnionAll`, so the default array holds `Type` (#1979).
    @test cts isa Vector{Type}
    own = filter(T -> parentmodule(T) === PO, cts)
    @test !isempty(own)
    @test all(T -> T <: PO.AbstractVectorToScalarMeasure, own)
    @test MinimumValue ∈ own
    @test MaximumValue ∈ own
    @test length(own) == length(unique(own))
    #=
    What it collects is a STRUCT type, which is not the same as a concrete type. A parametric
    struct is reported as its `UnionAll`, and a `UnionAll` is not concrete. Of the ten
    measures, the five that carry no field are concrete and the five that carry one are not,
    so a caller that treats the answer as a list of concrete types is wrong for half of them.
    =#
    @test all(isstructtype, own)
    @test !all(isconcretetype, own)
    @test isconcretetype(MinimumValue)
    @test !isconcretetype(MeanValue)
    @test MeanValue ∈ own
    # The recursion opens an abstract type at any depth and never collects it.
    deep = PO.traverse_concrete_subtypes(PO.AbstractEstimator)
    @test all(isstructtype, filter(T -> parentmodule(T) === PO, deep))
    # --- concrete_typed_array ---
    @test eltype(concrete_typed_array(Any[1, 2.0])) == Union{Float64, Int64}
    @test concrete_typed_array(Any[1, 2.0]) == [1, 2.0]
    @test size(concrete_typed_array(Any[1 2.0; 3 4.0])) == (2, 2)
    # The union has one argument for each distinct type, so a long vector, such as the folds
    # of a prediction Result, narrows in linear time (R73 of #1817). A union of one argument
    # for each element took 2.4 s for these 50 000 entries, and the fix takes 8 ms.
    long = Any[isodd(i) ? i : Float64(i) for i in 1:50_000]
    @test eltype(concrete_typed_array(long)) == Union{Float64, Int64}
    @test minimum(@elapsed(concrete_typed_array(long)) for _ in 1:3) < 0.5
    # The narrowing is opt-in and it is skipped when the element type is already concrete.
    already = [1.0, 2.0]
    @test PO.concrete_typed_array_if_abstract(already) === already
    @test eltype(PO.concrete_typed_array_if_abstract(Any[1, 2.0])) == Union{Float64, Int64}
    # `isabstracttype` is false for a `Union` and for a `UnionAll`, so neither is narrowed (#440).
    mixed = Union{Float64, Int64}[1, 2.0]
    @test PO.concrete_typed_array_if_abstract(mixed) === mixed
    nested = Vector[[1], [2.0]]
    @test PO.concrete_typed_array_if_abstract(nested) === nested
    # --- narrow_mixed_vector: a keyword constructor accepts a mixed literal (#1939) ---
    @test PO.narrow_mixed_vector(already, Real, :x) === already
    @test eltype(PO.narrow_mixed_vector(Any[1, 2.0], Real, :x)) == Union{Float64, Int64}
    @test PO.narrow_mixed_vector(1.0, Real, :x) === 1.0
    # A matrix and an estimator infer `Any`, which the bound refuses and the function narrows.
    mats = [[1.0 0.0; 0.0 1.0], AssetSetsMatrixEstimator(; group = "a")]
    @test !(mats isa PO.VecMatNum_ASetMatE)
    @test PO.narrow_mixed_vector(mats, PO.MatNum_ASetMatE, :smtx) isa PO.VecMatNum_ASetMatE
    # A threshold vector may hold `nothing`, so its element type is an `Option`.
    w = fill(0.25, 4)
    thr = [Threshold(; val = 0.1), nothing, ThresholdEstimator(; val = Dict("A" => 0.1))]
    nthr = PO.narrow_mixed_vector(thr, PO.Option{<:PO.BtE_Bt}, :slt)
    @test nthr isa PO.VecOptBtE_Bt
    @test isequal(nthr, thr)
    @test_throws ArgumentError PO.narrow_mixed_vector(Any[1, "a"], Real, :x)
    msg = try
        PO.narrow_mixed_vector(Any[1, "a"], Real, :tn)
    catch e
        sprint(showerror, e)
    end
    @test occursin("tn", msg) && occursin("String", msg)
    # The keyword constructors take a mixed literal, which the positional bound refuses.
    slv = Solver(; solver = nothing)
    tnl = [Turnover(; w = w, val = 0.1), TurnoverEstimator(; w = w, val = Dict("A" => 0.1))]
    sets = UniverseSets(; dict = Dict("nx" => ["A", "B", "C", "D"]))
    jo = JuMPOptimiser(; slv = slv, tn = tnl, sets = sets)
    @test jo.tn isa PO.VecTnE_Tn
    @test ProgrammeAllocationSet(; slv = slv, tn = tnl, sets = sets).tn isa PO.VecTnE_Tn
    @test_throws ArgumentError JuMPOptimiser(; slv = slv, tn = Any[tnl[1], 1.0])
    # R31 of #1817: an empty vector is refused at construction, as `tn` and `cte` refuse it.
    # A typed empty vector failed late in `optimise`, and the narrowing let an empty literal
    # build no constraint with no error.
    for (k, typed) in
        ((:lcse, LinearConstraintEstimator[]), (:smtx, AssetSetsMatrixEstimator[]),
         (:sgmtx, AssetSetsMatrixEstimator[]), (:ple, SemiDefinitePhylogenyEstimator[])),
        v in (Any[], typed)

        for C in (JuMPOptimiser, ProgrammeAllocationSet)
            err = try
                C(; slv = slv, (k => v,)...)
                nothing
            catch e
                e
            end
            @test err isa IsEmptyError && occursin("$k cannot be empty", err.msg)
        end
    end
    for v in (Any[], SemiDefinitePhylogenyEstimator[])
        err = try
            FactorRiskContribution(; opt = JuMPOptimiser(; slv = slv), frc_ple = v)
            nothing
        catch e
            e
        end
        @test err isa IsEmptyError && occursin("frc_ple cannot be empty", err.msg)
    end
    # --- float_if_integer: an integer type takes its float type, every other type is kept ---
    @test PO.float_if_integer(Int) === Float64
    @test PO.float_if_integer(Int32) === Float64
    @test PO.float_if_integer(Bool) === Float64
    @test PO.float_if_integer(BigInt) === BigFloat
    @test PO.float_if_integer(Float32) === Float32
    @test PO.float_if_integer(BigFloat) === BigFloat
    @test PO.float_if_integer(Rational{Int}) === Rational{Int}
    @test PO.float_if_integer(Complex{Int}) === Complex{Int}
    # --- factory over an array: the traversal owns the identity on every leaf (#2109) ---
    @test factory([MeanValue(), nothing]) == [MeanValue(), nothing]
    fc = factory([MeanValue(), MedianValue()], aw)
    @test length(fc) == 2
    @test fc[1].w === aw
    @test fc[2].w === aw
    # An array of any shape keeps its shape, and a `nothing` element comes back.
    fm = factory(Union{Nothing, MeanValue}[MeanValue() nothing; nothing MeanValue()], aw)
    @test size(fm) == (2, 2)
    @test fm[1, 1].w === aw && fm[2, 2].w === aw
    @test isnothing(fm[1, 2]) && isnothing(fm[2, 1])
    # A leaf comes back with no change: `nothing`, a scalar, and a weights value, because only
    # `_wprop` replaces weights (#440). An array of data is a leaf, so no copy is made.
    @test factory(nothing, aw) === nothing
    @test factory(7, aw) === 7
    @test factory(aw, aw) === aw
    xd = [1.0, 2.0]
    @test factory(xd, aw) === xd
    # A covariance estimator of `StatsBase` holds no weights, so it is a leaf without them. With
    # them, a `GeneralCovariance` holds both (#3001). An array of covariance estimators takes the
    # weights element by element.
    sc = StatsBase.SimpleCovariance()
    @test factory(sc) === sc
    @test factory(sc, nothing) === sc
    for fsc in (factory(sc, aw), factory([sc, sc], aw)...)
        @test fsc isa GeneralCovariance
        @test fsc.ce === sc && fsc.w === aw
    end
    fcv = factory([Covariance(), Covariance()], aw)
    @test fcv isa Vector{<:Covariance}
    @test all(c -> c.w === aw, fcv)
    @test !isdefined(PO, :factory_child)
    # --- resolve_deferred_quantities takes a prior result, and owns no fallback (#2108) ---
    @test_throws MethodError PO.resolve_deferred_quantities(7, nothing)
    @test_throws MethodError PO.resolve_deferred_quantities(MinimumValue(), nothing)
    # --- the two examples that the /unslop pass of #440 wrote into the measure docstrings ---
    # An exact zero deviation takes the guard `sqrt(eps)`.
    @test PO.vector_to_scalar_measure(StandardisedValue(), [2.0, 2.0, 2.0]) ==
          2 / sqrt(eps(Float64))
    # A tie goes to the first value that reaches the highest count, not the first to appear.
    @test PO.vector_to_scalar_measure(ModeValue(), [3.0, 1.0, 1.0, 3.0]) == 1.0
end
@testset "The propagation machinery reports its own broken rows" begin
    using PortfolioOptimisers, Test
    PO = PortfolioOptimisers
    #=
    Condition 2 of the sweep of `src/02_Tools.jl`, issue #441. The two module self-checks and
    the AST helpers behind `@propagatable` and `@forward_properties` state what they reject.
    Before this testset every rejecting branch was uncovered, so each claim was read and never
    run. The three tables of `check_prop_tag_macros` and the registry of
    `check_propagatable_contracts` are arguments for exactly this reason: the shipped tables
    are complete, so a violation can only be driven by passing one that is not.
    =#
    # --- extract_field_name: a bare name, a typed field, and anything else ---
    @test PO.extract_field_name(:a) === :a
    @test PO.extract_field_name(:(a::Int)) === :a
    @test_throws ErrorException PO.extract_field_name(1)
    # The message names any tag, not `@fprop` alone (#440).
    @test_throws "a propagation tag must precede" PO.extract_field_name(1)
    # try_field_name tests the first argument of a `::` node as well as the head (#440).
    @test PO.try_field_name(:(a::Int)) === :a
    @test PO.try_field_name(:(a.b::Int)) === nothing
    # --- propagatable_bare_name: a name, a parametric name, a subtyped name ---
    @test PO.propagatable_bare_name(:A) === :A
    @test PO.propagatable_bare_name(:(A{T1})) === :A
    @test PO.propagatable_bare_name(:(A <: B)) === :A
    @test PO.propagatable_bare_name(:(A{T1} <: B)) === :A
    @test_throws ErrorException PO.propagatable_bare_name(1)
    # --- propagatable_find_struct: unwrap a macro chain, and reject anything else ---
    sd = :(struct Q
               a
           end)
    node, rebuild = PO.propagatable_find_struct(sd)
    @test node === sd
    @test rebuild(node) === sd
    # A macro chain is unwrapped to the struct and rebuilt around a replacement, which is what
    # lets `@propagatable` sit outside `@concrete`.
    wrapped = Expr(:macrocall, Symbol("@m"), nothing, sd)
    node2, rebuild2 = PO.propagatable_find_struct(wrapped)
    @test node2 === sd
    @test rebuild2(sd) == wrapped
    @test_throws ErrorException PO.propagatable_find_struct(1)
    @test_throws ErrorException PO.propagatable_find_struct(:(f(x)))
    #=
    --- propagatable_parse_body over a DOCUMENTED field ---

    A docstring in a struct body parses as a `Core.@doc` macrocall wrapping the field, so the
    tag sits one level in. The parser must reach through the doc node to record the tag, and
    it must rebuild the doc node with the tag stripped, or the struct keeps a macro call no
    macro defines. A documented field carrying no tag is carried through unchanged and still
    counted as a field.
    =#
    body = quote
        """
        the documented tagged field
        """
        @fprop a::T1
        """
        the documented plain field
        """
        plain::T2
        @vprop c
    end
    tagged, all_fields, new_body = PO.propagatable_parse_body(body)
    @test tagged[:fprop] == [:a]
    @test tagged[:vprop] == [:c]
    @test all_fields == [:a, :plain, :c]
    # The rebuilt body holds no tag call at any depth, and the doc nodes survive.
    @test !any(PO.is_prop_tag_call, new_body.args)
    docnodes = filter(x -> x isa Expr && x.head == :macrocall && PO.is_doc_macro(x.args[1]),
                      new_body.args)
    @test length(docnodes) == 2
    @test docnodes[1].args[end] == :(a::T1)
    @test docnodes[2].args[end] == :(plain::T2)
    #=
    --- check_prop_tag_macros: each of its three clauses ---

    The shipped tables report nothing, which is the guarantee the module's own call asserts.
    =#
    @test isnothing(PO.check_prop_tag_macros())
    # A tag with no stub macro, which no channel names either: two clauses at once.
    e1 = try
        PO.check_prop_tag_macros((:sixth,), (Symbol("@sixth"),))
        nothing
    catch err
        err
    end
    @test isa(e1, ArgumentError)
    @test occursin("`:sixth` declares no `@sixth` stub macro.", e1.msg)
    @test occursin("`:sixth` appears in no channel of `PROP_TAG_CHANNELS`.", e1.msg)
    # A tag a channel DOES name, and for which `prop_tag_expr` has no field transform. This is
    # the clause that catches a tag added to a second channel without a transform there.
    bad_channels = (factory = (gate = (:sixth,), precedence = (:sixth,)),)
    e2 = try
        PO.check_prop_tag_macros((:sixth,), (Symbol("@sixth"),), bad_channels)
        nothing
    catch err
        err
    end
    @test isa(e2, ArgumentError)
    @test occursin("`:sixth` has no field transform in channel `:factory`.", e2.msg)
    @test !occursin("appears in no channel", e2.msg)
    # Every violation is reported together, so one run names them all.
    @test count("`:sixth`", e1.msg) == 2
    #=
    --- check_propagatable_contracts: a broken registry is reported, not passed over ---

    The registry is an argument, so a broken contract is driven without registering a broken
    type in the shipped registry.
    =#
    @test isnothing(PO.check_propagatable_contracts())
    mc = Module(:ContractThrowProbe)
    Base.eval(mc, quote
                  struct KwGap{T1, T2}
                      inner::T1
                      typo::T2
                  end
                  KwGap(; inner = nothing, typoo = 1) = KwGap(inner, typoo)
              end)
    pool = PO.prior_result_property_pool()
    e3 = try
        PO.check_propagatable_contracts([(mc.KwGap, ())], pool)
        nothing
    catch err
        err
    end
    @test isa(e3, ArgumentError)
    @test occursin("1 broken contract(s)", e3.msg)
    @test occursin("field `typo` is not a keyword", e3.msg)
    # The count in the message is the count of messages, not the count of types.
    e4 = try
        PO.check_propagatable_contracts([(mc.KwGap, (:sgima,))], pool)
        nothing
    catch err
        err
    end
    @test occursin("2 broken contract(s)", e4.msg)
    #=
    --- the prior channel of @propagatable ---

    A struct with an `@pprop` field gains a `factory(x, pr::AbstractPriorResult, ...)` method,
    and no other channel emits one. `sel` keeps a value the caller already set and takes the
    prior's value when the field is unset, so the two cases below are the whole rule.
    =#
    n0 = length(PO.PROPAGATABLE_CONTRACTS)
    mp = Module(:PpropChannelProbe)
    Base.eval(mp, :(using PortfolioOptimisers))
    Base.eval(mp, :(using PortfolioOptimisers: @propagatable, @pprop))
    Base.eval(mp, quote
                  @propagatable struct PpropProbe{T1}
                      @pprop mu::T1
                  end
                  PpropProbe(; mu = nothing) = PpropProbe(mu)
              end)
    @test length(PO.PROPAGATABLE_CONTRACTS) == n0 + 1
    @test PO.PROPAGATABLE_CONTRACTS[end] == (mp.PpropProbe, (:mu,))
    pr = PO.LowOrderPrior(; X = [1.0 2.0; 3.0 4.0; 5.0 6.0], mu = [0.1, 0.2],
                          sigma = [1.0 0.0; 0.0 1.0])
    @test factory(mp.PpropProbe(; mu = nothing), pr).mu == [0.1, 0.2]
    @test factory(mp.PpropProbe(; mu = [9.9, 8.8]), pr).mu == [9.9, 8.8]
    # The declaration was throwaway, so leave the checked registry as it was found.
    pop!(PO.PROPAGATABLE_CONTRACTS)
    @test length(PO.PROPAGATABLE_CONTRACTS) == n0
    # --- forward_flatten_path: a bare name, a dotted path, and the two rejections ---
    @test PO.forward_flatten_path(:a) == [:a]
    @test PO.forward_flatten_path(:(a.b)) == [:a, :b]
    @test PO.forward_flatten_path(:(a.b.c)) == [:a, :b, :c]
    @test_throws ErrorException PO.forward_flatten_path(Expr(:., :a, 1))
    @test_throws ErrorException PO.forward_flatten_path(:(f(x)))
    #=
    --- the getproperty fallback of @forward_properties ---

    The generated `getproperty` tries the `swap` rules, then the struct's own fields, then the
    computed rules, and falls through to `getfield` for anything else. The fall-through is the
    branch that gives an unknown property the ordinary `FieldError` rather than a silent
    `nothing`.
    =#
    mf = Module(:ForwardFallbackProbe)
    Base.eval(mf, :(using PortfolioOptimisers))
    Base.eval(mf, :(using PortfolioOptimisers: @forward_properties))
    Base.eval(mf, quote
                  struct FwdProbe
                      a::Int
                      b::Int
                  end
                  @forward_properties FwdProbe begin
                      swap(a, b)
                  end
              end)
    fx = mf.FwdProbe(1, 2)
    # The `swap` rule wins over the field of the same name, and `getfield` still reaches it.
    @test fx.a == 2
    @test fx.b == 2
    @test getfield(fx, :a) == 1
    @test propertynames(fx) == (:a, :b)
    # The fall-through: a property that is neither a rule nor a field.
    @test_throws FieldError fx.zzz
    # The macro rejects a body that is not a block, and a rule that is not a call.
    @test_throws LoadError Base.eval(mf, :(@forward_properties FwdProbe 1))
    @test_throws LoadError Base.eval(mf, :(@forward_properties FwdProbe begin
                                               1
                                           end))
end
@testset "@forward_properties: every rule, and every rule it rejects" begin
    using PortfolioOptimisers, Test
    PO = PortfolioOptimisers
    #=
    Condition 2 of the sweep of `src/02_Tools.jl`, issue #441. The body of this macro runs at
    macro-expansion time, so the only way to reach it from a test is to write the rule. Every
    shipped call sits in `src/`, where the expansion happens during precompilation and no test
    process ever compiles the body. The rules below are therefore the first exercise this
    macro's own code gets, and each rejection states the message it gives.
    =#
    mb = Module(:ForwardRulesProbe)
    Base.eval(mb, :(using PortfolioOptimisers))
    Base.eval(mb, :(using PortfolioOptimisers: @forward_properties))
    Base.eval(mb, quote
                  struct Inner
                      w::Any
                      z::Any
                  end
                  struct OuterF
                      pa::Inner
                      n::Int
                  end
                  struct OuterFN
                      pa::Inner
                      n::Int
                  end
                  struct OuterA
                      sol::Inner
                      n::Int
                  end
                  struct OuterC
                      sol::Inner
                      n::Int
                  end
                  struct OuterS
                      sol::Inner
                      n::Int
                  end
                  @forward_properties OuterF begin
                      forward(pa)
                  end
                  @forward_properties OuterFN begin
                      forward(pa, w)
                  end
                  @forward_properties OuterA begin
                      alias(zz, sol.z)
                  end
                  @forward_properties OuterC begin
                      compute(cw, sol.w; broadcast)
                      compute(fn, x -> 42)
                  end
                  @forward_properties OuterS begin
                      swap(n, x -> 7)
                  end
              end)
    inn = mb.Inner([1.0, 2.0], "zed")
    #=
    `forward` with a locator alone is the catch-all: every property the receiver does not
    declare is read off the named child, and `propertynames` unions the child's names in.
    =#
    f = mb.OuterF(inn, 3)
    @test f.w == [1.0, 2.0]
    @test f.z == "zed"
    @test f.n == 3
    @test propertynames(f) == (:pa, :n, :w, :z)
    #=
    `forward` with names forwards those names ALONE, so a name outside the list keeps the
    ordinary `FieldError` rather than reaching the child.
    =#
    fn = mb.OuterFN(inn, 3)
    @test fn.w == [1.0, 2.0]
    @test_throws FieldError fn.z
    @test propertynames(fn) == (:pa, :n, :w)
    # `alias` exposes one name under another, through a dotted path.
    a = mb.OuterA(inn, 3)
    @test a.zz == "zed"
    @test propertynames(a) == (:sol, :n, :zz)
    # `compute` takes a dotted path or an anonymous function; `broadcast` is its only option.
    c = mb.OuterC(inn, 3)
    @test c.cw == [1.0, 2.0]
    @test c.fn == 42
    # `swap` in its function form replaces the field of the same name, and `getfield` still
    # reaches the value the struct really holds.
    sw = mb.OuterS(inn, 3)
    @test sw.n == 7
    @test getfield(sw, :n) == 3
    #=
    `hasproperty` gives the names of `propertynames` and no other name, for every rule. The
    `forward` rule asks it of the child, so it must agree with the tuple that it replaces.
    =#
    for o in (f, fn, a, c, sw)
        @test all(s -> hasproperty(o, s), propertynames(o))
        @test !hasproperty(o, :absent)
    end
    @test hasproperty(c, :cw) && hasproperty(c, :fn)
    #=
    A read through a chain of `forward` rules allocates nothing. The test was `sym in
    propertynames(child)`, and the `propertynames` of a decorated child removes its duplicate
    names with `unique` on each call: a read of `retcode` through `forward(rr)` and
    `forward(jr)` of a `FactorRiskContributionResult` allocated 6688 bytes.
    =#
    Base.eval(mb, quote
                  struct Mid
                      f::OuterF
                      k::Int
                  end
                  struct Top
                      g::Inner
                      m::Mid
                  end
                  @forward_properties Mid begin
                      forward(f)
                  end
                  @forward_properties Top begin
                      forward(g, w)
                      forward(m)
                  end
              end)
    top = mb.Top(inn, mb.Mid(f, 5))
    read_z(x) = x.z
    read_k(x) = x.k
    @test read_z(top) == "zed"
    @test read_k(top) == 5
    @test (@allocated read_z(top)) == 0
    @test (@allocated read_k(top)) == 0
    @test (@allocated hasproperty(top, :n)) == 0
    #=
    A signature with a free parameter, as `Regression{<:Any, Nothing, …}` is, builds a new
    `UnionAll` on each call when the methods read its `fieldnames`, and allocates. The methods
    read the names of the bare type name, a constant, so a read of a real field allocates
    nothing: `re.M` of a `Regression` allocated 2304 bytes.
    =#
    Base.eval(mb, quote
                  struct PSwap{A, B}
                      a::A
                      b::B
                  end
                  @forward_properties PSwap{<:Any, Nothing} begin
                      swap(b, a)
                  end
              end)
    ps = mb.PSwap([1.0], nothing)
    read_a(x) = x.a
    read_b(x) = x.b
    @test read_a(ps) == [1.0]
    @test read_b(ps) == [1.0]
    @test (@allocated read_a(ps)) == 0
    @test (@allocated read_b(ps)) == 0
    @test (@allocated hasproperty(ps, :a)) == 0
    #=
    Every rejection. The macro returns an `error` at expansion time, so `Base.eval` of the
    declaration raises a `LoadError` that wraps it. The message is asserted, because a rule
    that is rejected with the wrong message sends its author to the wrong line.
    =#
    function rule_error(rule)
        return try
            Base.eval(mb, :(@forward_properties OuterF begin
                                $rule
                            end))
            ""
        catch err
            sprint(showerror, err isa LoadError ? err.error : err)
        end
    end
    @test occursin("unknown option", rule_error(:(forward(pa; bogus))))
    # An option on a rule that it does not apply to is refused, never ignored (#2037).
    @test occursin("the option `broadcast` does not apply to `forward`, only to `compute` and `swap`",
                   rule_error(:(forward(pa; broadcast))))
    @test occursin("the option `settable` does not apply to `alias`, only to `forward`",
                   rule_error(:(alias(zz, sol.z; settable))))
    @test occursin("`forward` needs a locator", rule_error(:(forward())))
    @test occursin("`forward` names must be bare identifiers",
                   rule_error(:(forward(pa, 1))))
    @test occursin("`alias` takes `(exposed, locator)`", rule_error(:(alias(zz))))
    @test occursin("`alias` exposed name must be a bare identifier",
                   rule_error(:(alias(1, sol.z))))
    @test occursin("`compute` takes `(exposed, locator|fn)`", rule_error(:(compute(cw))))
    @test occursin("`compute` exposed name must be a bare identifier",
                   rule_error(:(compute(1, sol.w))))
    @test occursin("`broadcast` does not apply to the function form of `compute`",
                   rule_error(:(compute(cw, x -> x; broadcast))))
    @test occursin("`compute` source must be a dotted path", rule_error(:(compute(cw, 1))))
    @test occursin("`swap` takes `(field, locator|fn)`", rule_error(:(swap(n))))
    @test occursin("`swap` field name must be a bare identifier", rule_error(:(swap(1, n))))
    @test occursin("`broadcast` does not apply to the function form of `swap`",
                   rule_error(:(swap(n, x -> x; broadcast))))
    @test occursin("`swap` source must be a bare name", rule_error(:(swap(n, 1))))
    # A `derived` rule names one or more fields, and it takes no option (#2194).
    @test occursin("`derived` needs one or more field names", rule_error(:(derived())))
    @test occursin("`derived` names must be bare identifiers", rule_error(:(derived(1))))
    @test occursin("the option `broadcast` does not apply to `derived`",
                   rule_error(:(derived(n; broadcast))))
    @test occursin("unknown rule `elide`", rule_error(:(elide(n))))
    @test occursin("`swap`, or `derived`", rule_error(:(elide(n))))
    #=
    `forward_walk_expr` is the half that builds the property walk. A path of depth two or more
    guards each step with `forward_nonnothing`, so an unset intermediate names the whole
    locator rather than raising a bare `FieldError` from the middle of it.
    =#
    walk = PO.forward_walk_expr([:sol, :w], :OuterA, false)
    @test walk isa Expr
    @test walk.head === :let
    @test occursin("forward_nonnothing", string(walk))
    # A path of depth one needs no guard, because there is no intermediate to be unset.
    @test !occursin("forward_nonnothing",
                    string(PO.forward_walk_expr([:sol], :OuterA, false)))
    # The broadcast form is built only at the last step of the path.
    @test occursin("AbstractVector",
                   string(PO.forward_walk_expr([:sol, :w], :OuterA, true)))
    # `forward_nonnothing` names the whole locator and the node that was unset.
    @test PO.forward_nonnothing(3, Int, "sol.w", "sol") === 3
    err = try
        PO.forward_nonnothing(nothing, Int, "sol.w", "sol")
        nothing
    catch e
        e
    end
    @test isa(err, PO.PropertyPathError)
    msg = sprint(showerror, err)
    @test occursin("cannot descend path `sol.w`", msg)
    @test occursin("intermediate `sol` is `nothing`", msg)
end
# `Accessors.@set` expands when the test set is lowered, before a `using` inside it runs.
using Accessors: Accessors
@testset "@forward_properties: Accessors rebuilds a decorated type through its keyword constructor" begin
    using PortfolioOptimisers, Test
    #=
    Issue #1497. The macro generates `ConstructionBase.setproperties`, which `Accessors.set`
    calls to rebuild each struct on a lens path. The default refuses a type whose
    `propertynames` differ from its `fieldnames`. The method reads each field with
    `getfield`, so a `swap` never writes its value into the field it hides, and it calls the
    keyword constructor, so every guard runs again. A forwarded or computed name has no
    storage, so a patch that names one is refused, with the path to set when one exists.
    =#
    mk = Module(:ForwardSetProbe)
    Base.eval(mk, :(using PortfolioOptimisers: @forward_properties))
    Base.eval(mk, quote
                  Base.@kwdef struct KInner
                      w::Any = 1
                      z::Any = 2
                  end
                  struct KOuter
                      pa::KInner
                      sol::KInner
                      n::Int
                      function KOuter(; pa = KInner(), sol = KInner(), n = 0)
                          n >= 0 || throw(DomainError(n, "n must be non-negative"))
                          return new(pa, sol, n)
                      end
                  end
                  @forward_properties KOuter begin
                      forward(pa)
                      alias(zz, sol.z)
                      compute(cw, sol.w)
                      compute(fn, x -> 42)
                  end
                  struct KNamed
                      pa::KInner
                      n::Int
                      KNamed(; pa = KInner(), n = 0) = new(pa, n)
                  end
                  @forward_properties KNamed begin
                      forward(pa, w)
                  end
                  struct KSwap{T}
                      L::T
                      M::Int
                      KSwap(; L = nothing, M = 5) = new{typeof(L)}(L, M)
                  end
                  @forward_properties KSwap{Nothing} begin
                      swap(L, M)
                  end
              end)
    o = mk.KOuter(; n = 3)
    # A field is patched, and the others keep their values.
    o2 = Accessors.@set o.n = 4
    @test o2.n == 4
    @test o2.pa === o.pa
    @test o2.sol === o.sol
    # A lens through a field reaches the nested value.
    o3 = Accessors.@set o.sol.z = 9
    @test o3.zz == 9
    # The keyword constructor runs, so its guard refuses a bad value.
    @test_throws DomainError Accessors.@set o.n = -1
    function set_error(f)
        return try
            f()
            ""
        catch err
            sprint(showerror, err)
        end
    end
    # Each forwarded name is refused, and the message names the path that holds it.
    msg = set_error(() -> Accessors.@set o.w = 0)
    @test occursin("`w` cannot be set on a `KOuter`", msg)
    @test occursin("forwards from `pa.w`", msg)
    @test occursin("Set `pa.w` of the `KOuter` instead", msg)
    @test occursin("forwards from `sol.z`", set_error(() -> Accessors.@set o.zz = 0))
    @test occursin("forwards from `sol.w`", set_error(() -> Accessors.@set o.cw = 0))
    @test occursin("forwards from `pa.w`",
                   set_error(() -> Accessors.@set mk.KNamed().w = 0))
    # A name computed by a function has no path to set.
    msg = set_error(() -> Accessors.@set o.fn = 0)
    @test occursin("computes from its fields", msg)
    @test occursin("(:pa, :sol, :n)", msg)
    # A name that is neither a field nor a property is refused too.
    @test occursin("neither a field nor a property",
                   set_error(() -> Accessors.setproperties(o, (; bogus = 1))))
    #=
    `swap(L, M)` makes an unset `L` read as `M`. The rebuild reads `L` with `getfield`, so it
    stays unset, and setting `L` stores it, which leaves the specialisation the rule covers.
    =#
    s = mk.KSwap()
    @test s.L == 5
    s2 = Accessors.@set s.M = 6
    @test isnothing(getfield(s2, :L))
    @test s2.L == 6
    s3 = Accessors.@set s.L = 1.5
    @test getfield(s3, :L) == 1.5
    @test s3 isa mk.KSwap{Float64}
end
@testset "@forward_properties: a settable `forward` rule passes its names to the keyword constructor (#2037)" begin
    using PortfolioOptimisers, Test
    PO = PortfolioOptimisers
    #=
    Item 4 of the ruling of Decision 3 of map #1213. A search sets a slot of a nested part,
    such as `"opt.wb"`, through `Accessors.set`. A `forward` rule with the `settable` option
    lets a patch name a slot that it forwards. The patch passes the slot to the keyword
    constructor as a flat keyword, and the constructor replaces that slot of the part it is
    given. `rebuild_struct` calls the constructor in the same way.
    =#
    ms = Module(:ForwardSettableProbe)
    Base.eval(ms, :(using PortfolioOptimisers: @forward_properties))
    Base.eval(ms,
              quote
                  struct SInner
                      w::Any
                      z::Any
                  end
                  struct SNamed
                      pa::SInner
                      sol::SInner
                      n::Int
                  end
                  # The default `nothing` of `w` keeps the slot of the given `pa`.
                  function SNamed(; pa = SInner(1, 2), sol = SInner(3, 4), n = 0,
                                  w = nothing)
                      n >= 0 || throw(DomainError(n, "n must be non-negative"))
                      return SNamed(isnothing(w) ? pa : SInner(w, pa.z), sol, n)
                  end
                  @forward_properties SNamed begin
                      forward(pa, w; settable)
                      forward(sol, z)
                  end
                  struct SAll
                      pa::SInner
                  end
                  function SAll(; pa = SInner(1, 2), w = nothing, z = nothing)
                      return SAll(SInner(isnothing(w) ? pa.w : w, isnothing(z) ? pa.z : z))
                  end
                  @forward_properties SAll begin
                      forward(pa; settable)
                  end
                  struct SShadow
                      pa::SInner
                      sol::SInner
                  end
                  SShadow(; pa = SInner(1, 2), sol = SInner(3, 4), w = nothing) = SShadow(pa,
                                                                                          sol)
                  @forward_properties SShadow begin
                      forward(sol, w)
                      forward(pa, w; settable)
                  end
                  struct SHead
                      opt::SNamed
                      k::Int
                  end
              end)
    function set_error(f)
        return try
            f()
            ""
        catch err
            sprint(showerror, err)
        end
    end
    o = ms.SNamed(; n = 3)
    # The patch replaces the slot of the part, and every other value stays.
    o2 = Accessors.@set o.w = 9
    @test o2.w == 9
    @test o2.pa.w == 9
    @test o2.pa.z == 2
    @test o2.sol === o.sol
    @test o2.n == 3
    # A patch can name a field and a settable name together.
    o3 = Accessors.setproperties(o, (; n = 5, w = 7))
    @test (o3.n, o3.w) == (5, 7)
    # The keyword constructor runs, so its guard refuses a bad value.
    @test_throws DomainError Accessors.setproperties(o, (; n = -1, w = 7))
    # A name of a rule without the option keeps the refusal of today.
    @test occursin("forwards from `sol.z`", set_error(() -> Accessors.@set o.z = 0))
    # `rebuild_struct` passes a name that is not a field to the same constructor.
    @test PO.rebuild_struct(o, (; w = 9)) === o2
    #=
    A lens path of two levels. `Accessors.set` builds the head again with its default
    method, and it builds the decorated type again through the method of the macro.
    =#
    h = ms.SHead(o, 1)
    h2 = Accessors.set(h, PO.parse_lens("opt.w"), 11)
    @test h2.opt.w == 11
    @test h2.opt.pa.z == 2
    @test h2.k == 1
    @test h2.opt === PO.rebuild_struct(o, (; w = 11))
    # The option on the form that forwards every property makes each of them settable.
    a = ms.SAll()
    a2 = Accessors.@set a.z = 5
    @test (a2.w, a2.z) == (1, 5)
    @test occursin("neither a field nor a property",
                   set_error(() -> Accessors.setproperties(a, (; q = 1))))
    #=
    The rule that reads a name decides whether a patch can set it. `forward(sol, w)` reads
    `w` first, so the settable rule after it never reads `w`, and the patch stays refused.
    =#
    s = ms.SShadow()
    @test s.w == 3
    @test occursin("forwards from `sol.w`", set_error(() -> Accessors.@set s.w = 0))
end
@testset "@forward_properties: the refusal of a forwarded name names the path that stores it (#2129)" begin
    using PortfolioOptimisers, StableRNGs, Test
    PO = PortfolioOptimisers
    #=
    A rule names the path that it reads, and a hop of that path can be a forwarded or
    computed property of the value before it. The refusal follows the chain of rules, so the
    path that it names does not refuse the patch too.
    =#
    mc = Module(:ForwardChainProbe)
    Base.eval(mc, :(using PortfolioOptimisers: @forward_properties))
    Base.eval(mc, quote
                  struct CLeaf
                      a::Int
                  end
                  struct CMid
                      leaf::CLeaf
                  end
                  CMid(; leaf = CLeaf(1)) = CMid(leaf)
                  @forward_properties CMid begin
                      forward(leaf)
                      alias(al, leaf.a)
                      compute(c, x -> 1)
                  end
                  struct CTop
                      mid::CMid
                  end
                  CTop(; mid = CMid()) = CTop(mid)
                  @forward_properties CTop begin
                      forward(mid)
                      alias(m2, mid.c)
                  end
                  struct CHead
                      top::CTop
                  end
                  @forward_properties CHead begin
                      forward(top)
                  end
                  struct CMidS
                      leaf::CLeaf
                  end
                  CMidS(; leaf = CLeaf(1), a = nothing) = CMidS(if isnothing(a)
                                                                    leaf
                                                                else
                                                                    CLeaf(a)
                                                                end)
                  @forward_properties CMidS begin
                      forward(leaf; settable)
                  end
                  struct CTopS
                      mid::CMidS
                  end
                  CTopS(; mid = CMidS()) = CTopS(mid)
                  @forward_properties CTopS begin
                      forward(mid)
                  end
                  struct CTopN
                      mid::Union{Nothing, CMid}
                  end
                  @forward_properties CTopN begin
                      alias(x, mid.leaf.a)
                  end
              end)
    function set_error(f)
        return try
            f()
            ""
        catch err
            sprint(showerror, err)
        end
    end
    t = mc.CTop(mc.CMid(mc.CLeaf(1)))
    # A chain of `forward` and `alias` rules ends at the field that stores the value.
    msg = set_error(() -> Accessors.@set t.a = 0)
    @test occursin("forwards from `mid.a`", msg)
    @test occursin("Set `mid.leaf.a` of the `CTop` instead", msg)
    @test Accessors.set(t, PO.parse_lens("mid.leaf.a"), 5).a == 5
    @test occursin("Set `mid.leaf.a` of the `CTop` instead",
                   set_error(() -> Accessors.@set t.al = 0))
    # A chain that ends at a computed property names it, and the fields of its type.
    for (lens, path) in ((PO.parse_lens("c"), "mid.c"), (PO.parse_lens("m2"), "mid.c"))
        msg = set_error(() -> Accessors.set(t, lens, 0))
        @test occursin("forwards from `$(path)`", msg)
        @test occursin("`mid.c` is a property that `CMid` computes from its fields", msg)
        @test occursin("Set one of the fields (:leaf,) of `mid` of the `CTop` instead", msg)
    end
    # The walk follows a chain of any length, and a nested end at a computed property stops it.
    msg = set_error(() -> Accessors.setproperties(mc.CHead(t), (; c = 0)))
    @test occursin("forwards from `top.c`", msg)
    @test occursin("`top.mid.c` is a property that `CMid` computes from its fields", msg)
    @test occursin("of `top.mid` of the `CHead` instead", msg)
    @test occursin("Set `top.mid.leaf.a` of the `CHead` instead",
                   set_error(() -> Accessors.setproperties(mc.CHead(t), (; a = 0))))
    # A settable name of the nested value ends the chain, and its path sets the value.
    ts = mc.CTopS()
    @test occursin("Set `mid.a` of the `CTopS` instead",
                   set_error(() -> Accessors.@set ts.a = 0))
    @test Accessors.set(ts, PO.parse_lens("mid.a"), 7).a == 7
    # The walk reads nothing through a `nothing` node, and it keeps the rest of the path.
    @test occursin("Set `mid.leaf.a` of the `CTopN` instead",
                   set_error(() -> Accessors.setproperties(mc.CTopN(nothing), (; x = 0))))
    # The case of the issue: a `HighOrderPrior` forwards `f_mu` from a `LowOrderPrior`.
    rd = ReturnsResult(; nx = ["a", "b", "c", "d"], X = randn(StableRNG(1), 100, 4))
    hp = prior(HighOrderPriorEstimator(), rd)
    msg = set_error(() -> Accessors.setproperties(hp, (; f_mu = 1.0)))
    @test occursin("`pr.f_mu` is a property that `LowOrderPrior` computes from its fields",
                   msg)
    @test occursin("of `pr` of the `HighOrderPrior` instead", msg)
    @test occursin("Set `pr.mu` of the `HighOrderPrior` instead",
                   set_error(() -> Accessors.setproperties(hp, (; mu = 1.0))))
end
@testset "@forward_properties: a derived field is computed again, and a patch of it is refused (#2194)" begin
    using PortfolioOptimisers, StableRNGs, Test
    PO = PortfolioOptimisers
    #=
    `forward_setproperties` and `rebuild_struct` call the keyword constructor with every
    field. A field that the inner constructor computes from the others, such as `mrd` of a
    `MultiPeriodPredictionResult`, is not a keyword, so the call raised a `MethodError`. A
    `derived` rule leaves the field out of the call, and refuses a patch that names it.
    =#
    function set_error(f)
        return try
            f()
            ""
        catch err
            sprint(showerror, err)
        end
    end
    md = Module(:DerivedProbe)
    Base.eval(md, :(using PortfolioOptimisers: @forward_properties))
    Base.eval(md, quote
                  struct DSum
                      a::Int
                      b::Int
                      s::Int
                      DSum(a::Int, b::Int) = new(a, b, a + b)
                  end
                  DSum(; a::Int = 1, b::Int = 2) = DSum(a, b)
                  @forward_properties DSum begin
                      derived(s)
                  end
              end)
    @test PO.forward_derived(md.DSum) == (:s,)
    @test PO.forward_derived(Int) == ()
    d = md.DSum()
    # The rule adds no name, and a read of the field is a field read.
    @test propertynames(d) == (:a, :b, :s)
    @test d.s == 3
    # A patch of a field computes the derived field again.
    @test (Accessors.@set d.a = 5).s == 7
    @test PO.rebuild_struct(d, (; b = 10)).s == 11
    @test PO.rebuild_struct(d, NamedTuple()).s == 3
    # A patch of the derived field is refused, and the message names the fields to set.
    msg = set_error(() -> Accessors.@set d.s = 0)
    @test occursin("`s` cannot be set on a `DSum`: it is a derived field", msg)
    @test occursin("Set one of the fields (:a, :b) instead", msg)
    @test_throws ArgumentError PO.rebuild_struct(d, (; s = 0))
    @test isnothing(PO.assert_not_derived(d, (; a = 1)))
    # The case of the issue: `mrd` concatenates the folds of `pred`.
    rng = StableRNG(123)
    X = randn(rng, 120, 4) .* 0.01 .+ 0.0005
    rd = ReturnsResult(; nx = ["A", "B", "C", "D"], X = X)
    p = cross_val_predict(InverseVolatility(), rd, IndexWalkForward(30, 10))
    p2 = Accessors.@set p.pred = p.pred[1:3]
    @test p2.mrd.X == reduce(vcat, (q.rd.X for q in p.pred[1:3]))
    @test PO.rebuild_struct(p, (; id = 7)).mrd.X == p.mrd.X
    @test occursin("`mrd` cannot be set on a `MultiPeriodPredictionResult`",
                   set_error(() -> Accessors.@set p.mrd = p.mrd))
    # `PipelineResult` had no keyword constructor.
    pr = fit(Pipeline(; steps = (EmpiricalPrior(), InverseVolatility())), rd)
    pr2 = Accessors.@set pr.names = ("a", "b")
    @test pr2.names == ("a", "b")
    @test pr2.w == pr.w
    #=
    The census of the issue. For each `setproperties` method that the library makes, the
    keyword constructor of the type takes every field, except a derived field. Every
    derived name is a field. A new decorated type that breaks the contract of
    `forward_setproperties` turns this test red.
    =#
    ms = filter(m -> m.module === PO, methods(Accessors.setproperties))
    # 32 types on 2026-11-19, after R75 of #1817. A type can join the census, and none
    # leaves it.
    @test length(ms) >= 32
    for m in ms
        X = Base.rewrap_unionall(Base.unwrap_unionall(m.sig).parameters[2], m.sig)
        S = Base.unwrap_unionall(X).name.wrapper
        der = PO.forward_derived(X)
        need = setdiff(fieldnames(S), der)
        @test (S, issubset(der, fieldnames(S))) == (S, true)
        @test (S, any(c -> issubset(need, Base.kwarg_decl(c)), methods(S))) == (S, true)
    end
end
@testset "A lens write on an undecorated type with a derived field computes it again (R75 of #1817)" begin
    using PortfolioOptimisers, StableRNGs, Test
    PO = PortfolioOptimisers
    #=
    A type that `@forward_properties` does not decorate goes to the default `setproperties`
    of ConstructionBase, which calls the positional constructor with every field. When no
    hand-written constructor takes every field, the call reaches the generic constructor of
    `@concrete`, which skips the inner constructor. So a field that the inner constructor
    computes kept its old value, and no check ran. A search writes each candidate through
    `Accessors.set`, so a search over `gamma_shape` of a `LogRegimeAdjusted` scored the default `kappa`.
    =#
    function set_error(f)
        return try
            f()
            ""
        catch err
            sprint(showerror, err)
        end
    end
    la = PO.LogRegimeAdjusted()
    la2 = Accessors.@set la.gamma_shape = 3.0
    @test la2.kappa == PO.LogRegimeAdjusted(3.0, 2.0).kappa
    @test la2.kappa != la.kappa
    @test PO.rebuild_struct(la, (; gamma_scale = 3.0)).kappa ==
          PO.LogRegimeAdjusted(0.5, 3.0).kappa
    @test_throws DomainError Accessors.@set la.gamma_shape = -1.0
    @test occursin("`kappa` cannot be set on a `LogRegimeAdjusted`",
                   set_error(() -> Accessors.@set la.kappa = 0.0))
    nef = NormalEquationsFit(; XtX = [4.0 0.0; 0.0 16.0], Xty = [4.0, 8.0], n = 3)
    @test (Accessors.@set nef.Xty = [8.0, 8.0]).coef == [2.0, 0.5]
    @test occursin("`coef` cannot be set on a `NormalEquationsFit`",
                   set_error(() -> Accessors.@set nef.coef = [0.0, 0.0]))
    cv = PO.CustomValueReturnForecastResult([0.1, 0.2])
    @test (Accessors.@set cv.mu = [0.3, 0.4]).mu == [0.3, 0.4]
    @test_throws IsEmptyError Accessors.@set cv.mu = Float64[]
    @test occursin("`hist` cannot be set on a `CustomValueReturnForecastResult`",
                   set_error(() -> Accessors.@set cv.hist = 1))
    tr = PO.TargetReturnForecastResult(; mu = [0.1, 0.2], calib = 1.0)
    @test (Accessors.@set tr.calib = 2.0).calib == 2.0
    @test occursin("`hist` cannot be set on a `TargetReturnForecastResult`",
                   set_error(() -> Accessors.@set tr.hist = 1))
    # `Resume` reads `opt` from `res`.
    rng = StableRNG(123)
    X = randn(rng, 120, 4) .* 0.01 .+ 0.0005
    rd = ReturnsResult(; nx = ["A", "B", "C", "D"], X = X)
    o1 = cross_val_predict(InverseVolatility(), rd, OnlineIndexWalkForward(60, 20))
    o2 = cross_val_predict(InverseVolatility(), rd, OnlineIndexWalkForward(40, 20))
    rs = Resume(o1)
    @test (Accessors.@set rs.res = o2).opt === o2.opt
    @test PO.rebuild_struct(rs, NamedTuple()).opt === rs.opt
    b = cross_val_predict(InverseVolatility(), rd, IndexWalkForward(30, 10))
    @test_throws ArgumentError Accessors.@set rs.res = b
    @test occursin("`opt` cannot be set on a `Resume`",
                   set_error(() -> Accessors.@set rs.opt = o2.opt))
    #=
    The census. Each concrete type of the package that has a keyword constructor, and no
    hand-written constructor that takes every field positionally, names in a `derived` rule
    each field that no keyword constructor takes.
    =#
    generated(m) = occursin("ConcreteStructs", string(m.file))
    reached = Symbol[]
    for n in names(PO; all = true)
        isdefined(PO, n) || continue
        T = getfield(PO, n)
        T isa Type || continue
        S = Base.unwrap_unionall(T)
        (S isa DataType &&
         isstructtype(S) &&
         !isabstracttype(S) &&
         parentmodule(S) === PO &&
         S.name.wrapper === T) || continue
        nf = fieldcount(S)
        nf == 0 && continue
        ms = collect(methods(T))
        kws = [Base.kwarg_decl(m)
               for m in ms if m.nargs == 1 && !isempty(Base.kwarg_decl(m))]
        isempty(kws) && continue
        any(m -> !generated(m) && (m.nargs - 1 == nf || m.isva), ms) && continue
        push!(reached, n)
        free = setdiff(fieldnames(S), union(kws...))
        @test (n, issubset(free, PO.forward_derived(T))) == (n, true)
    end
    # 37 types on 2026-11-19. A type can join the census. A type leaves it only when it takes
    # a hand-written constructor of every field, which a lens write then reaches: the fix of
    # #2197 gave one to 11 types, so 26 remained.
    @test length(reached) >= 26
end
@testset "A lens write and a positional call run the checks of the keyword constructor (#2197)" begin
    using PortfolioOptimisers, Test
    PO = PortfolioOptimisers
    #=
    A lens write on an undecorated type calls the positional constructor with every field.
    The checks of `Pipeline` and of eleven states sat in the keyword constructor alone, so a
    lens write, a rebuild and a positional call built a value that the keyword constructor
    refuses. A search writes each candidate through `Accessors.set`, so a candidate that put
    an optimiser before a prior step fitted with no refusal.
    =#
    pipe = Pipeline(; steps = (EmpiricalPrior(), InverseVolatility()))
    @test_throws ArgumentError Accessors.@set pipe.steps = (InverseVolatility(),
                                                            EmpiricalPrior())
    @test_throws ArgumentError Pipeline(("a", "b"), (InverseVolatility(), EmpiricalPrior()))
    @test_throws ArgumentError PO.rebuild_struct(pipe,
                                                 (;
                                                  steps = (InverseVolatility(),
                                                           EmpiricalPrior())))
    @test_throws ArgumentError Pipeline(("a", "b"), (EqualWeighted(), PricesToReturns()))
    @test_throws ArgumentError Pipeline(("a", "b"), (EmpiricalPrior(), PricesToReturns()))
    @test_throws IsEmptyError Pipeline(; steps = ())
    pipe2 = Accessors.@set pipe.steps = (EmpiricalPrior(), EqualWeighted())
    @test pipe2.names == pipe.names
    @test isa(pipe2.steps[2], EqualWeighted)
    # A fold of a schedule puts a precomputed result in the place of the schedule, and the
    # inner constructor checks that fold, so the result states its slot.
    rd = ReturnsResult(; nx = ["A", "B"], X = [0.01 0.02; -0.01 0.0; 0.02 -0.01])
    res = optimise(EqualWeighted(), rd)
    # A dynamic call, because a direct call folds the constant and runs no line of it.
    @test Base.invokelatest(PO.pipe_writes, res) === :opt
    @test Base.invokelatest(PO.pipe_reads, res) == (:returns,)
    @test Pipeline(; steps = (EmpiricalPrior(), res)).names == ("prior", "opt")
    sb = PO.SampleBufferState(; max_history = 2)
    @test_throws DomainError Accessors.@set sb.max_history = 0
    @test_throws DomainError Accessors.@set sb.off = -1
    @test PO.SampleBufferState(; X = zeros(2, 2), G = falses(2)).G == [false, false]
    @test_throws DimensionMismatch PO.SampleBufferState(; X = zeros(2, 2), G = falses(3))
    @test_throws DomainError Accessors.@set PO.ReturnsBufferState().max_history = 0
    @test_throws DomainError Accessors.@set PO.PipelineBufferState().max_history = 0
    cs = PO.CovarianceState(; mu = zeros(3))
    @test_throws DomainError Accessors.@set cs.n = -1
    @test_throws DimensionMismatch Accessors.@set cs.M = zeros(2, 2)
    @test_throws IsNonFiniteError PO.CovarianceState(; mu = [NaN, 0.0])
    vs = PO.SimpleVarianceState(; mu = zeros(3))
    @test_throws DimensionMismatch Accessors.@set vs.M = zeros(2)
    @test_throws IsNonFiniteError PO.SimpleVarianceState(; mu = zeros(2), M = [Inf, 0.0])
    ms = PO.SimpleExpectedReturnsState(; mu = zeros(3))
    @test_throws DomainError Accessors.@set ms.n = -1
    @test_throws IsEmptyError Accessors.@set ms.mu = Float64[]
    @test_throws IsNonFiniteError PO.SimpleExpectedReturnsState(; mu = [NaN])
    mf = PO.MissingDataFilterState(; nx = [:a], miss = [0], n = 0)
    @test_throws DomainError Accessors.@set mf.n = -1
    @test_throws DimensionMismatch Accessors.@set mf.miss = [0, 1]
    pg = PO.PriceGapFillState(; nx = [:a], vals = [1.0], held = [true], ts_last = nothing)
    @test_throws DimensionMismatch Accessors.@set pg.vals = [1.0, 2.0]
    pr = PO.PriceGapFillResult(; nx = [:a], vals = [1.0], ts_last = nothing,
                               fill = CarriedPrice(), strict = false)
    @test_throws DimensionMismatch Accessors.@set pr.vals = [1.0, 2.0]
    # A carry refuses a buffer with a cap by every route (#2550).
    capbuf = PO.SampleBufferState(; max_history = 20)
    pcs = PO.PriorCarryState()
    @test_throws ArgumentError Accessors.@set pcs.buf = capbuf
    @test_throws ArgumentError PO.PriorCarryState(capbuf, Set{Int}(), BitVector())
    ops = PO.OnlinePortfolioSelectionState(; w = [0.5, 0.5])
    @test_throws DomainError Accessors.@set ops.n = -1
    @test_throws DimensionMismatch Accessors.@set ops.nx = ["A"]
    @test_throws DimensionMismatch Accessors.@set ops.amsk = [true]
    @test_throws ArgumentError PO.EntropyBudget(nothing)
    @test_throws ArgumentError PO.EntropyBudget()
    eb = PO.EntropyBudget(; target = -1.3)
    @test_throws ArgumentError Accessors.@set eb.target = nothing
    sr = StepwiseRegression()
    @test (Accessors.@set sr.crit = :aic).crit === Val(:aic)
    @test_throws ArgumentError Accessors.@set sr.crit = :none
    @test StepwiseRegression(; crit = :bic).crit === Val(:bic)
    #=
    The census. A keyword constructor of a struct of the package holds no check: the inner
    constructor holds it, so every route runs it. A keyword constructor that takes only
    keywords is read from the parsed source, because no reflection reads the body of a
    method. Each exception names its reason.
    =#
    KW_CHECK_EXCEPTIONS = Dict(:CovarianceState => "the scan for finite values costs as much as the fold of one observation, which builds the state through the positional constructor",
                               :SimpleVarianceState => "the scan for finite values, as for `CovarianceState`",
                               :SimpleExpectedReturnsState => "the scan for finite values, as for `CovarianceState`")
    function census_files(root)
        out = String[]
        for d in ("src", "ext"), (dir, _, fs) in walkdir(joinpath(root, d)), f in fs
            endswith(f, ".jl") && push!(out, joinpath(dir, f))
        end
        return out
    end
    function struct_names!(acc, x)
        x isa Expr || return acc
        if x.head === :struct
            h = x.args[2]
            h isa Expr && h.head === :(<:) && (h = h.args[1])
            h isa Expr && h.head === :curly && (h = h.args[1])
            h isa Symbol && push!(acc, h)
            return acc
        end
        foreach(a -> struct_names!(acc, a), x.args)
        return acc
    end
    function holds_check(x)
        x isa Expr || return false
        if x.head === :macrocall && string(x.args[1]) in ("@argcheck", "@assert")
            return true
        end
        if x.head === :call && x.args[1] isa Symbol
            s = string(x.args[1])
            (s in ("throw", "error") || startswith(s, "assert") || startswith(s, "check")) &&
                return true
        end
        return any(holds_check, x.args)
    end
    function strip_head(x)
        while x isa Expr && x.head in (:(::), :where)
            x = x.args[1]
        end
        return x
    end
    function keyword_checks!(acc, x, structs)
        (x isa Expr && x.head !== :struct) || return acc
        if x.head in (:function, :(=)) && length(x.args) == 2
            call = strip_head(x.args[1])
            if call isa Expr &&
               call.head === :call &&
               call.args[1] in structs &&
               length(call.args) == 2 &&
               call.args[2] isa Expr &&
               call.args[2].head === :parameters
                holds_check(x.args[2]) && push!(acc, call.args[1])
                return acc
            end
        end
        foreach(a -> keyword_checks!(acc, a, structs), x.args)
        return acc
    end
    parsed = [Meta.parseall(read(f, String); filename = f)
              for f in census_files(pkgdir(PortfolioOptimisers))]
    structs = Set{Symbol}()
    foreach(ex -> struct_names!(structs, ex), parsed)
    found = Set{Symbol}()
    foreach(ex -> keyword_checks!(found, ex, structs), parsed)
    @test length(structs) > 500
    @test found == Set(keys(KW_CHECK_EXCEPTIONS))
end
using Dates
@testset "A carrier converts integer data once, and fits as its float copy does (#1972)" begin
    # Integer data are supported only where an integer is the natural type. The carriers
    # that a user builds convert integer data at construction, so a continuous kernel
    # reads floating-point data and takes its type with `eltype`.
    PO = PortfolioOptimisers
    Xi = [1 -2; -1 3; 2 -1; 0 1]
    Xf = [1.0 -2.0; -1.0 3.0; 2.0 -1.0; 0.0 1.0]
    # The array method copies an integer array, and keeps every other array as it is.
    @test PO.float_if_integer(Xi) == Xf
    @test PO.float_if_integer(Xi) isa Matrix{Float64}
    @test PO.float_if_integer(Xf) === Xf
    v = view(Xf, :, 1:1)
    @test PO.float_if_integer(v) === v
    @test PO.float_if_integer(Float32.(Xf)) isa Matrix{Float32}
    @test PO.float_if_integer(Xi .// 2) isa Matrix{Rational{Int}}
    @test isnothing(PO.float_if_integer(nothing))
    # A lift converts its parent and stays lazy.
    R = PO.float_if_integer(PO.RepeatedObservations([1, 2], 3))
    @test R isa PO.RepeatedObservations{Float64}
    @test R == [1.0 2.0; 1.0 2.0; 1.0 2.0]
    # `ReturnsResult` converts every returns matrix, and a prior and an optimiser fit the
    # integer input as they fit its float copy.
    nx = ["A", "B"]
    rdi = ReturnsResult(; nx = nx, X = Xi, nf = ["f"], F = Xi[:, 1:1], B = Xi[:, 2],
                        ne = ["e"], E = Xi[:, 2:2], iv = abs.(Xi) .+ 1)
    rdf = ReturnsResult(; nx = nx, X = Xf, nf = ["f"], F = Xf[:, 1:1], B = Xf[:, 2],
                        ne = ["e"], E = Xf[:, 2:2], iv = abs.(Xf) .+ 1)
    @test all(x -> eltype(x) === Float64, (rdi.X, rdi.F, rdi.B, rdi.E, rdi.iv))
    pri = prior(EmpiricalPrior(), rdi)
    prf = prior(EmpiricalPrior(), rdf)
    @test isequal(pri.mu, prf.mu)
    @test isequal(pri.sigma, prf.sigma)
    @test optimise(InverseVolatility(), rdi).w == optimise(InverseVolatility(), rdf).w
    # A view of float returns stays a view.
    @test ReturnsResult(; nx = nx, X = view(Xf, :, :)).X isa SubArray
    # `PricesResult` converts its time arrays and keeps their columns.
    ts = Date(2020, 1, 1):Day(1):Date(2020, 1, 5)
    P = [10 20; 11 19; 12 21; 13 22; 12 20]
    ppi = PricesResult(; X = TimeArray(ts, P, [:A, :B]))
    ppf = PricesResult(; X = TimeArray(ts, P .+ 0.0, [:A, :B]))
    @test eltype(values(ppi.X)) === Float64
    @test colnames(ppi.X) == [:A, :B]
    @test isequal(prices_to_returns(ppi).X, prices_to_returns(ppf).X)
    # The numeric Panel Fields convert their values.
    fi = NumericPanelField(; name = "mc", vals = [1, 2])
    @test fi.vals == [1.0, 2.0]
    @test eltype(fi.vals) === Float64
    ti = TensorPanelField(; name = "t", axis = "f", labels = ["x"],
                          vals = reshape([1, 2], 2, 1))
    @test eltype(ti.vals) === Float64
    @test eltype(NumericPanelField(; name = "f32", vals = Float32[1, 2]).vals) === Float32
    # The codes of a categorical field are a natural integer, and they stay one.
    ci = CategoricalPanelField(; name = "sector", levels = ["a", "b"], codes = [1, 2, 1])
    @test ci.codes isa Vector{Int}
end
@testset "The searches of the unit interval (#2745)" begin
    using PortfolioOptimisers, Test
    PO = PortfolioOptimisers
    for n in (1, 3, 10, 14)
        calls = Ref(0)
        step(x) = (calls[] += 1; x >= 0.3 ? 2x : nothing)
        x, val = PO.bisect_unit_interval(step, -0.5, n)
        @test calls[] == n
        @test val == (0.3 <= x <= 0.3 + 2.0^-n ? 2x : missing)
        # The search reads the point zero first, when the lower end is negative.
        calls[] = 0
        @test PO.search_unit_interval(step, -0.5, n) == (x, val)
        @test calls[] == n + 1
        calls[] = 0
        @test PO.search_unit_interval(step, 0.0, n) == (x, val)
        @test calls[] == n
    end
    # The bisection never returns zero, and the search does when the step passes there.
    @test PO.bisect_unit_interval(x -> x + 1, -0.5, 3) == (0.125, 1.125)
    @test PO.search_unit_interval(x -> x + 1, -0.5, 3) == (0.0, 1.0)
    @test PO.search_unit_interval(x -> x + 1, 0.0, 3) == (0.125, 1.125)
    # With no passing step, the point is one, and the value is nothing.
    @test PO.bisect_unit_interval(x -> nothing, 0.0, 10) == (1, nothing)
    @test PO.search_unit_interval(x -> nothing, -0.5, 10) == (1, nothing)
    # An empty interval makes no call.
    @test PO.bisect_unit_interval(x -> error("a call"), 1.0, 10) == (1, nothing)
    # A bisection stops when no number lies between the ends of its interval.
    for T in (Float64, Float32)
        calls = Ref(0)
        step(x) = (calls[] += 1; x >= T(0.3) ? x : nothing)
        @test PO.bisect_unit_interval(step, zero(T), 10_000) === (T(0.3), T(0.3))
        @test calls[] < 60
    end
end
