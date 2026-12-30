#=
The condition 2 and 3 sweep of `src/01_Base/` (#439, child map 1 of #404).

Every claim below is computed and compared, never read. The file's other units are checked
where they are used: the equation and resource caps, the preference channel and the
suggestion threshold in `test_02_equation_parsing.jl`, and `failed_solve_msg` in
`test_01_structs.jl`. What is left is the compact-show contract, the `ScopedConfiguration` restore
path, the message builders, the iteration protocol, the norm seam and the partial-fit
state seam.
=#
using PortfolioOptimisers, Test, Clustering, JuMP, StableRNGs, StatsBase
using PortfolioOptimisers: @define_pretty_show, compact_show_budget,
                           pretty_show_vector_summary, pretty_show_vector_element,
                           pretty_show_vector_body, pretty_show_fields
import PortfolioOptimisers: has_pretty_show_method, show_fields

# `@define_pretty_show` escapes its whole body, so a caller outside the module must bring the
# six names the body uses into scope, and must `import` the one it adds a method to. These
# probes exercise the branches no shipped type reaches: an empty field list, a vector field of
# renderable elements, and a `DataType` field.
struct PSFieldless end
struct PSLeaf
    a::Int
end
struct PSProbe
    leaf::PSLeaf
    rs::Vector{PSLeaf}
    dt::DataType
    n::Nothing
end
@define_pretty_show(PSFieldless)
@define_pretty_show(PSLeaf)
@define_pretty_show(PSProbe)

# The `nothing`-field switch. `PSAllNothing` has fields and every one holds `nothing`, so the
# shipped default renders it as fieldless. `PSParent` holds it as its last field, so the
# parent's connector reads the child's RESOLVED field list, not its declared one. `PSHook`
# overloads `show_fields` and always hides `drop`, whatever `drop` holds.
struct PSAllNothing
    a::Nothing
    b::Nothing
end
# A parametric type whose every field is hidden prints its wrapper name, with no parameter.
struct PSParamNothing{T}
    a::T
end
@define_pretty_show(PSParamNothing)
struct PSParent
    child::PSAllNothing
end
struct PSHook
    keep::Int
    drop::Int
end
@define_pretty_show(PSAllNothing)
@define_pretty_show(PSParent)
@define_pretty_show(PSHook)
show_fields(::PSHook) = (:keep,)

# An `AbstractDynamicWeights` with no `get_observation_weights` method of its own. The whole
# point of the type is that the unimplemented shape raises rather than computing unweighted.
struct NoWeightsProbe <: PortfolioOptimisers.AbstractDynamicWeights end
# A decay that halves the weight of each older observation. It counts the observations that it
# reads, so on an observed sample it ages each observation by the observations that the fit reads.
struct HalvingWeightsProbe <: PortfolioOptimisers.AbstractDynamicWeights end
function PortfolioOptimisers.get_observation_weights(::HalvingWeightsProbe,
                                                     X::PortfolioOptimisers.VecNum;
                                                     kwargs...)
    return eweights(1:length(X), 0.5; scale = true)
end
function PortfolioOptimisers.get_observation_weights(::HalvingWeightsProbe,
                                                     X::PortfolioOptimisers.MatNum;
                                                     dims::Int = 1, kwargs...)
    return eweights(1:size(X, dims), 0.5; scale = true)
end

# Three partial-fit state probes. `PFSBare` implements nothing, so it reaches the generic
# `merge_states` that names the method its family owes. `PFSOther` is a second struct, so a pair
# drawn from both is a type mismatch. `PFSFull` implements the interface the way a shipped state
# will: it calls `assert_mergeable_states` first, refuses the mismatch its own family adds, and
# folds the triple with `chan_merge`.
struct PFSBare <: PortfolioOptimisers.AbstractPartialFitState
    n::Int
    mu::Vector{Float64}
    M::Vector{Float64}
end
struct PFSOther <: PortfolioOptimisers.AbstractPartialFitState
    n::Int
end
struct PFSFull <: PortfolioOptimisers.AbstractPartialFitState
    decay::Float64
    n::Int
    mu::Vector{Float64}
    M::Matrix{Float64}
end
function PortfolioOptimisers.merge_states(a::PFSFull, b::PFSFull)
    PortfolioOptimisers.assert_mergeable_states(a, b)
    if a.decay != b.decay
        throw(ArgumentError("two states of different decay cannot be merged, but `a` has $(a.decay) and `b` has $(b.decay)."))
    end
    n, mu, M = PortfolioOptimisers.chan_merge(a.n, a.mu, a.M, b.n, b.mu, b.M)
    return PFSFull(a.decay, n, mu, M)
end

# The batch state of `X`, so a merged state is compared against the state the whole block gives.
# `M` is the accumulator, not the covariance, so nothing is divided by a count.
function batch_state(X)
    n = size(X, 1)
    mu = vec(sum(X; dims = 1)) / n
    D = X .- transpose(mu)
    return n, mu, transpose(D) * D
end

render(f) = (io = IOBuffer(); f(io); String(take!(io)))

# A type declared in a test sandbox renders module-qualified, so the expected text is built
# from the names themselves. The layout, the connectors and the padding are still exact.
const LEAF = string(PSLeaf)
const PROBE = string(PSProbe)

@testset "@define_pretty_show renders every branch" begin
    pe = PortfolioOptimisers
    probe = PSProbe(PSLeaf(1), [PSLeaf(2), PSLeaf(3)], Float64, nothing)
    # An empty field list prints `T()` and returns, so no connector is drawn.
    @test render(io -> show(io, PSFieldless())) == "$(string(PSFieldless))()\n"
    # `:compact` and `:multiline` each print the type name alone.
    @test render(io -> show(IOContext(io, :compact => true), PSLeaf(1))) == "$(LEAF)\n"
    @test render(io -> show(IOContext(io, :multiline => true), PSLeaf(1))) == "$(LEAF)\n"
    # The full rendering, one line per field, each field through its own branch. The `n`
    # field holds `nothing`, so the shipped default hides it and the `┴` marker lands on the
    # last RENDERED field, `dt`. The documentation setting renders `n` as well.
    @test render(io -> show(io, probe)) ==
          join(["$(PROBE)", "  leaf ┼ $(LEAF)", "       │   a ┴ Int64: 1",
                "    rs ┼ 2-element Vector{$(LEAF)}", "       │ $(LEAF) ⋯",
                "       │ $(LEAF) ⋯", "    dt ┴ DataType: Float64", ""], '\n')
    full = pe.with_show_nothing_fields(true) do
        return render(io -> show(io, probe))
    end
    @test full == join(["$(PROBE)", "  leaf ┼ $(LEAF)", "       │   a ┴ Int64: 1",
                        "    rs ┼ 2-element Vector{$(LEAF)}", "       │ $(LEAF) ⋯",
                        "       │ $(LEAF) ⋯", "    dt ┼ DataType: Float64", "     n ┴ nothing", ""],
                       '\n')
    # A `DataType` field prints its type and the wrapper name of the value, so a parametrised
    # type reports the wrapper it instantiates.
    @test occursin("dt ┴ DataType: Array",
                   render(io -> show(io,
                                     PSProbe(PSLeaf(1), [PSLeaf(2)], Vector{Float64},
                                             nothing))))
    # `:po_compact` reaches the nested buffer, so the budget applies at every depth. At a
    # budget of one line the nested leaf collapses to `Name ⋯` and the vector loses its tail.
    @test render(io -> show(IOContext(io, :po_compact => 1), probe)) ==
          join(["$(PROBE)", "  leaf ┼ $(LEAF) ⋯", "    rs ┼ 2-element Vector{$(LEAF)}",
                "       │ $(LEAF) ⋯", "       │ ⋮", "    dt ┴ DataType: Float64", ""], '\n')
    # A budget the rendering fits under changes nothing.
    @test render(io -> show(IOContext(io, :po_compact => 3), probe)) ==
          render(io -> show(io, probe))
    # The macro reads the value with `getproperty`, so it is the flattened surface of
    # `@forward_properties` that stays out of `show`, not the swapped value of a real field.
    @test length(fieldnames(PSProbe)) == 4
    @test all(f -> hasfield(PSProbe, f), fieldnames(PSProbe))
end
@testset "The nothing-field switch and the show_fields hook" begin
    pe = PortfolioOptimisers
    probe = PSProbe(PSLeaf(1), [PSLeaf(2)], Float64, nothing)
    ALL = string(PSAllNothing)
    PARENT = string(PSParent)
    HOOK = string(PSHook)
    shown(x) = render(io -> show(io, x))
    has_n(x) = occursin("n ┴ nothing", shown(x))
    # The shipped default hides a `nothing` field, and the global setter renders it.
    @test pe.SHOW_NOTHING_FIELDS[].default === false
    @test isempty(pe.SHOW_NOTHING_FIELDS[].by_type)
    @test !has_n(probe)
    @test pe.set_show_nothing_fields!(true).default === true
    @test has_n(probe)
    pe.set_show_nothing_fields!(false)
    @test !has_n(probe)
    # A per-name entry beats the global switch, in both directions, and `nothing` removes it.
    pe.set_show_nothing_fields!(:PSProbe, true)
    @test has_n(probe)
    pe.set_show_nothing_fields!(true)
    pe.set_show_nothing_fields!(:PSProbe, false)
    @test !has_n(probe)
    @test pe.set_show_nothing_fields!(:PSProbe, nothing).by_type == Dict{Symbol, Bool}()
    @test has_n(probe)
    pe.set_show_nothing_fields!(false)
    @test !has_n(probe)
    # `with_show_nothing_fields` is scoped: the override holds inside, a task spawned inside
    # inherits it, the global default is untouched, and the previous value returns on exit,
    # including through an error.
    pe.with_show_nothing_fields(true) do
        @test has_n(probe)
        @test fetch(Threads.@spawn has_n(probe))
        @test (@atomic pe.SHOW_NOTHING_FIELDS.default).default === false
    end
    @test !has_n(probe)
    pe.with_show_nothing_fields(:PSProbe, true) do
        @test has_n(probe)
        # A nested override inherits the enclosing per-name entry, so the global `false`
        # inside does not hide `n`.
        pe.with_show_nothing_fields(false) do
            @test has_n(probe)
        end
        pe.with_show_nothing_fields(:PSProbe, nothing) do
            @test !has_n(probe)
        end
    end
    @test_throws ErrorException pe.with_show_nothing_fields(true) do
        @test has_n(probe)
        error("restore")
    end
    @test !has_n(probe)
    # A type whose every field is `nothing` still renders its name, with no empty body. As
    # the last field of a parent it prints on one line, so the parent's connector is `┴`.
    @test shown(PSAllNothing(nothing, nothing)) == "$(ALL)()\n"
    @test shown(PSParamNothing(nothing)) == "$(string(PSParamNothing))()\n"
    @test !occursin("{", shown(PSParamNothing(nothing)))
    @test shown(PSParent(PSAllNothing(nothing, nothing))) ==
          join(["$(PARENT)", "  child ┴ $(ALL)()", ""], '\n')
    pe.with_show_nothing_fields(true) do
        @test shown(PSAllNothing(nothing, nothing)) ==
              join(["$(ALL)", "  a ┼ nothing", "  b ┴ nothing", ""], '\n')
        @test shown(PSParent(PSAllNothing(nothing, nothing))) ==
              join(["$(PARENT)", "  child ┼ $(ALL)", "        │   a ┼ nothing",
                    "        │   b ┴ nothing", ""], '\n')
    end
    # A `show_fields` overload hides `drop` whatever it holds and whatever the global switch
    # says. A per-name `true` entry overrides the overload and renders every declared field,
    # and a per-name `false` entry keeps the overload's list.
    hook = PSHook(1, 2)
    @test pretty_show_fields(hook) == [:keep]
    @test shown(hook) == join(["$(HOOK)", "  keep ┴ Int64: 1", ""], '\n')
    pe.with_show_nothing_fields(true) do
        @test pretty_show_fields(hook) == (:keep,)
        @test shown(hook) == join(["$(HOOK)", "  keep ┴ Int64: 1", ""], '\n')
    end
    pe.with_show_nothing_fields(:PSHook, true) do
        @test pretty_show_fields(hook) == (:keep, :drop)
        @test shown(hook) ==
              join(["$(HOOK)", "  keep ┼ Int64: 1", "  drop ┴ Int64: 2", ""], '\n')
    end
    pe.with_show_nothing_fields(:PSHook, false) do
        @test pretty_show_fields(hook) == [:keep]
    end
    # The resolver returns the declared tuple when the switch is on, and a filtered vector
    # when it is off, whether or not a field was dropped.
    @test pretty_show_fields(PSLeaf(1)) == [:a]
    @test pretty_show_fields(probe) == [:leaf, :rs, :dt]
    pe.with_show_nothing_fields(true) do
        @test pretty_show_fields(PSLeaf(1)) == (:a,)
        @test pretty_show_fields(probe) == (:leaf, :rs, :dt, :n)
    end
    @test pe.SHOW_NOTHING_FIELDS[].default === false
    @test isempty(pe.SHOW_NOTHING_FIELDS[].by_type)
end
@testset "The vector rendering helpers" begin
    # The summary names the element type when every element shares a wrapper, and falls back
    # to the vector's own element type otherwise.
    @test pretty_show_vector_summary([PSLeaf(1), PSLeaf(2)]) == "2-element Vector{$(LEAF)}"
    @test pretty_show_vector_summary(Union{PSLeaf, PSFieldless}[PSLeaf(1), PSFieldless()]) ==
          "2-element Vector{Union{$(string(PSFieldless)), $(LEAF)}}"
    @test pretty_show_vector_summary([PSLeaf(1), PSFieldless()]) == "2-element Vector{Any}"
    # An element with fields is elided; a fieldless one has nothing to elide.
    @test pretty_show_vector_element(PSLeaf(1)) == "$(LEAF) ⋯"
    @test pretty_show_vector_element(PSFieldless()) == string(PSFieldless)
    # No budget, or a budget the vector fits under, returns the lines unchanged.
    lines = ["a", "b", "c", "d", "e"]
    @test pretty_show_vector_body(IOBuffer(), lines) === lines
    @test pretty_show_vector_body(IOContext(IOBuffer(), :po_compact => 5), lines) === lines
    # Over budget, the head keeps `cld(budget, 2)` lines and the tail keeps the rest, so an
    # odd budget spends its extra line on the head.
    @test pretty_show_vector_body(IOContext(IOBuffer(), :po_compact => 4), lines) ==
          ["a", "b", "⋮", "d", "e"]
    @test pretty_show_vector_body(IOContext(IOBuffer(), :po_compact => 3), lines) ==
          ["a", "b", "⋮", "e"]
    @test pretty_show_vector_body(IOContext(IOBuffer(), :po_compact => 2), lines) ==
          ["a", "⋮", "e"]
    @test pretty_show_vector_body(IOContext(IOBuffer(), :po_compact => 1), lines) ==
          ["a", "⋮"]
end
@testset "has_pretty_show_method covers the three foreign types" begin
    # A parent finds that a field renders through the macro by this predicate. The three
    # foreign types print their own way, and everything else answers `false`.
    @test has_pretty_show_method(JuMP.Model())
    @test has_pretty_show_method(hclust([0.0 1.0; 1.0 0.0]))
    @test has_pretty_show_method(kmeans(randn(StableRNG(123456789), 3, 20), 2))
    @test has_pretty_show_method(PSLeaf(1))
    @test !has_pretty_show_method(1)
    @test !has_pretty_show_method("a")
end
@testset "compact_show_budget resolves its five branches" begin
    pe = PortfolioOptimisers
    # Without `:po_compact`, collapsing applies only to height-limited output, so a plain
    # buffer, a `string` or a file write expands fully.
    @test isnothing(compact_show_budget(IOBuffer()))
    # Height-limited output reads the global setting. The automatic budget is four lines
    # under the terminal height, with a floor of eight.
    @test compact_show_budget(IOContext(IOBuffer(), :limit => true)) == 20
    @test displaysize(IOContext(IOBuffer(), :limit => true)) == (24, 80)
    @test compact_show_budget(IOContext(IOBuffer(), :limit => true,
                                        :displaysize => (30, 80))) == 26
    @test compact_show_budget(IOContext(IOBuffer(), :limit => true,
                                        :displaysize => (10, 80))) == 8
    # A per-call `:po_compact` overrides both, and skips the `:limit` test entirely.
    @test isnothing(compact_show_budget(IOContext(IOBuffer(), :po_compact => false)))
    @test compact_show_budget(IOContext(IOBuffer(), :po_compact => 7)) == 7
    @test compact_show_budget(IOContext(IOBuffer(), :po_compact => true)) == 20
    # The global setting takes the same three values, and the integer form is a fixed budget.
    pe.with_compact_show(false) do
        return @test isnothing(compact_show_budget(IOContext(IOBuffer(), :limit => true)))
    end
    pe.with_compact_show(5) do
        return @test compact_show_budget(IOContext(IOBuffer(), :limit => true)) == 5
    end
    @test pe.COMPACT_SHOW[] === true
end
@testset "ScopedConfiguration restores the previous value on a throw" begin
    pe = PortfolioOptimisers
    # The outer constructor takes the element type from the value; the inner one converts.
    cfg = pe.ScopedConfiguration(3)
    @test cfg isa pe.ScopedConfiguration{Int}
    @test cfg[] === 3
    @test pe.ScopedConfiguration{Float64}(3)[] === 3.0
    @test_throws InexactError pe.ScopedConfiguration{Int}(1.5)
    # `set_default!` converts before it stores and returns the stored value.
    @test pe.set_default!(cfg, 5) === 5
    @test cfg[] === 5
    @test pe.set_default!(pe.ScopedConfiguration{Float64}(0.0), 2) === 2.0
    # A scoped override is restored when the block returns and when it raises.
    @test pe.with_config(cfg, 7) do
        return cfg[]
    end == 7
    @test cfg[] === 5
    @test_throws ErrorException pe.with_config(cfg, 7) do
        @test cfg[] === 7
        return error("boom")
    end
    @test cfg[] === 5
    # The same on each of the four shipped verbs, which is the property a caller relies on
    # when it wraps an untrusted batch: a raise inside the block must not leak the override.
    @test_throws ErrorException pe.with_string_distance(; min_score = 1.5) do
        @test pe.STRING_DISTANCE[].min_score == 1.5
        return error("boom")
    end
    @test pe.STRING_DISTANCE[].min_score == 0.7
    @test_throws ErrorException pe.with_equation_limits(; max_length = 8) do
        @test pe.EQUATION_LIMITS[].max_length == 8
        return error("boom")
    end
    @test pe.EQUATION_LIMITS[].max_length == 4096
    @test_throws ErrorException pe.with_resource_limits(; max_bins = 3) do
        @test pe.RESOURCE_LIMITS[].max_bins == 3
        return error("boom")
    end
    @test pe.RESOURCE_LIMITS[].max_bins == 10_000
    @test_throws ErrorException pe.with_compact_show(4) do
        @test pe.COMPACT_SHOW[] === 4
        return error("boom")
    end
    @test pe.COMPACT_SHOW[] === true
end
@testset "A `with_*` inherits from the active value, a `set_*!` from the global" begin
    pe = PortfolioOptimisers
    # This is the fact each pair owes its reader. A nested `with_*` defaults an omitted
    # keyword from the enclosing override, so overrides compose; a `set_*!` defaults it from
    # the global default, so it cannot be used to amend an override.
    try
        pe.with_string_distance(; min_score = 0.9) do
            pe.with_string_distance(; dist = pe.StringDistances.DamerauLevenshtein()) do
                @test pe.STRING_DISTANCE[].min_score == 0.9
                return @test pe.STRING_DISTANCE[].dist isa
                             pe.StringDistances.DamerauLevenshtein
            end
            pe.set_string_distance!(; dist = pe.StringDistances.DamerauLevenshtein())
            # The global default now carries the shipped 0.7, not the active 0.9.
            return @test (@atomic pe.STRING_DISTANCE.default).min_score == 0.7
        end
    finally
        pe.set_string_distance!(; dist = pe.StringDistances.Levenshtein(), min_score = 0.7)
    end
    @test pe.STRING_DISTANCE[].min_score == 0.7
    @test pe.STRING_DISTANCE[].dist isa pe.StringDistances.Levenshtein
end
@testset "The suggestion admits by score and breaks a tie by position" begin
    pe = PortfolioOptimisers
    SD = pe.StringDistances
    # The normalised similarity is what the threshold gates. Both candidates score the same
    # against `APL`, so the collection's own order decides which one the message names.
    @test SD.compare("APL", "AAPL", SD.Levenshtein()) == 0.75
    @test SD.compare("APL", "APPL", SD.Levenshtein()) == 0.75
    @test SD.compare("APL", "MSFT", SD.Levenshtein()) == 0.0
    @test pe.did_you_mean("APL", ["MSFT", "APPL", "AAPL"]) == " (did you mean `APPL`?)"
    @test pe.did_you_mean("APL", ["AAPL", "APPL", "MSFT"]) == " (did you mean `AAPL`?)"
    # `suggest_declared_key` exists because the strict global default is dead code over short
    # keys. The docstring's own example: a transposition scores 0.5 under Levenshtein, below
    # the 0.7 threshold, and 0.75 under Damerau-Levenshtein, above the looser 0.5.
    @test SD.compare("nuon", "noun", SD.Levenshtein()) == 0.5
    @test SD.compare("nuon", "noun", SD.DamerauLevenshtein()) == 0.75
    @test pe.did_you_mean("nuon", ["noun", "axis"]) == ""
    @test pe.suggest_declared_key(:nuon, (:noun, :axis)) == " (did you mean `noun`?)"
    # The looser configuration is scoped, so it leaves the global default alone.
    @test pe.STRING_DISTANCE[].min_score == 0.7
    @test pe.STRING_DISTANCE[].dist isa SD.Levenshtein
    # Nothing close enough still draws no suggestion, at either threshold.
    @test pe.suggest_declared_key("zzzz", (:noun, :axis)) == ""
    @test pe.did_you_mean("APL", String[]) == ""
    # A caller passes its own configuration in `sd`, with no scope (#1839). The constructor
    # of the configuration is still the one check of the threshold.
    @test pe.did_you_mean("nuon", ["noun", "axis"];
                          sd = pe.StringDistanceConfiguration(SD.DamerauLevenshtein(), 0.5)) ==
          " (did you mean `noun`?)"
    @test_throws ArgumentError pe.did_you_mean("APL", ["AAPL"];
                                               sd = pe.StringDistanceConfiguration(SD.Levenshtein(),
                                                                                   0))
    # The declaration-key configuration overrides a scope of the caller, as the scoped
    # override did before #1839.
    pe.with_string_distance(; min_score = 1.5) do
        @test pe.did_you_mean("nuon", ["noun", "axis"]) == ""
        @test pe.suggest_declared_key(:nuon, (:noun, :axis)) == " (did you mean `noun`?)"
    end
end
@testset "The message builders name a size, never a universe" begin
    pe = PortfolioOptimisers
    nx = ["AAPL", "MSFT", "GOOG"]
    # `axis` names the universe the variable was written against, and it inflects the noun.
    m = pe.unknown_variable_msg("APL", nx, "nx"; axis = "factor")
    @test occursin("not in factor universe (3 factors under key `nx`)", m)
    @test occursin("did you mean `AAPL`?", m)
    # A wider candidate pool can name a mistyped group, and the reported size stays the
    # universe's, not the pool's.
    mg = pe.unknown_variable_msg("techh", nx, "nx"; candidates = vcat(nx, "tech"))
    @test occursin("(3 assets under key `nx`)", mg)
    @test occursin("did you mean `tech`?", mg)
    # A re-based row that resolved but projected to zero is a different failure from a row
    # whose names missed, so it gets its own text and names no typo.
    mp = pe.empty_projected_row_msg("f1 >= 0", ["f1", "f2"], "nf", 5)
    @test occursin("resolved against the factor universe (2 factors under key `nf`)", mp)
    @test occursin("projected to an all-zero row over 5 assets", mp)
    @test !occursin("did you mean", mp)
    @test occursin("view `",
                   pe.empty_projected_row_msg("f1 == 0", ["f1"], "nf", 2; noun = "view"))
    # A group that resolved but whose members did not: the member names are caller input and
    # do reach the text; the universe does not.
    mm = pe.missing_group_assets_msg("tech", ["APL"], nx, "nx")
    @test occursin("group `tech`: 1 member(s) not in asset universe", mm)
    @test occursin("(3 assets under key `nx`)", mm)
    @test occursin("[\"APL\"]", mm)
    @test occursin("did you mean `AAPL`?", mm)
    @test !occursin("GOOG", mm)
    # The gross budget message names the bound size and the failed predicate, never a bound
    # value. Scalar or absent bounds have no size, so the scope is named without a count.
    ms = pe.gross_budget_bounds_msg(nothing, nothing)
    @test occursin("Got weight bounds with no negative element in lb or ub.", ms)
    mv = pe.gross_budget_bounds_msg(zeros(3), ones(3))
    @test occursin("Got weight bounds over 3 assets with no negative element in lb or ub.",
                   mv)
    @test !occursin("0.0", mv)
    @test !occursin("1.0", mv)
    # The greater of the two lengths binds, so a scalar paired with a vector still reports.
    @test occursin("over 4 assets", pe.gross_budget_bounds_msg(0.0, ones(4)))
    @test occursin("over 4 assets", pe.gross_budget_bounds_msg(zeros(4), 1.0))
    # A misaligned universe has two shapes, and the message tells them apart. A length
    # mismatch names both counts; an order or a name mismatch names the first position
    # that differs.
    ml = pe.misaligned_axis_msg(["A", "B"], ["A", "B", "C"], "asset", "nx", :nx)
    @test occursin("2 assets are declared, but the data has 3", ml)
    @test occursin("Set `sets.dict[\"nx\"]` to `rd.nx`", ml)
    mo = pe.misaligned_axis_msg(["A", "B"], ["B", "A"], "asset", "nx", :nx)
    @test occursin("both have 2 assets but the order differs, first at position 1: `A` vs `B`",
                   mo)
    # Equal lengths with a name that the data does not have is not an order mismatch.
    mn = pe.misaligned_axis_msg(["A", "B"], ["A", "C"], "asset", "nx", :nx)
    @test occursin("both have 2 assets but the names differ, first at position 2: `B` vs `C`",
                   mn)
    mf = pe.misaligned_axis_msg(["f1"], ["f1", "f2"], "factor", "nf", :nf)
    @test occursin("the factor universe declared under key `nf`", mf)
    @test occursin("1 factors are declared, but the data has 2", mf)
end
@testset "strict_diagnostic branches on strict" begin
    pe = PortfolioOptimisers
    # One function owns the policy: the same text throws under `strict` and warns otherwise,
    # and in both cases the offending term is dropped.
    # A macro resolves its module when the testset expands, before `pe` is bound.
    id = PortfolioOptimisers.@log_id()
    @test_throws ArgumentError pe.strict_diagnostic("term dropped", true; id = id)
    err = try
        pe.strict_diagnostic("term dropped", true; id = id)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test err.msg == "term dropped"
    @test_logs (:warn, "term dropped") pe.strict_diagnostic("term dropped", false; id = id)
    @test isnothing(@test_logs (:warn, "term dropped") pe.strict_diagnostic("term dropped",
                                                                            false; id = id))
    # The caller states the `_id`: the default would be the line inside the helper, which
    # every caller shares, so a cap would hide the messages of every other caller.
    @test_throws UndefKeywordError pe.strict_diagnostic("term dropped", false)
    logs, = Test.collect_test_logs() do
        return pe.strict_diagnostic("term dropped", false; id = id)
    end
    @test only(logs).id == id
    # `consequence` goes on the warning alone: a strict error dropped nothing (#2719).
    err = try
        pe.strict_diagnostic("name `x` missing", true; id = id, consequence = "row dropped")
        nothing
    catch e
        e
    end
    @test err.msg == "name `x` missing"
    @test_logs (:warn, "name `x` missing; row dropped") pe.strict_diagnostic("name `x` missing",
                                                                             false; id = id,
                                                                             consequence = "row dropped")
end
@testset "Every log site of the library passes maxlog and _id (#1690)" begin
    #=
    A cross-validation, a walk-forward, an online selection and a meta-optimiser call the
    same verb many times, and a log site repeats its message on each call. Each site passes
    `maxlog = log_limit(level)`, so that the `max_warn`, `max_info` and `max_debug` caps of
    `LOG_LIMITS` reach it, and an `_id` from `@log_id` over the stable parts of its message,
    so that the cap counts each configuration on its own. The census reads the parsed
    source, because a new site copies its neighbour.
    =#
    root = normpath(joinpath(@__DIR__, ".."))
    levels = (Symbol("@warn"), Symbol("@info"), Symbol("@debug"), Symbol("@error"),
              Symbol("@logmsg"))
    sites = Tuple{String, Int, Bool, Bool}[]
    function walk!(x::Expr, path::AbstractString, line::Ref{Int})
        if x.head === :macrocall && x.args[1] in levels
            if x.args[2] isa LineNumberNode
                line[] = x.args[2].line
            end
            kws = [a.args[1] for a in x.args[3:end] if a isa Expr && a.head in (:(=), :kw)]
            push!(sites, (relpath(path, root), line[], :maxlog in kws, :_id in kws))
        end
        for a in x.args
            walk!(a, path, line)
        end
        return nothing
    end
    walk!(x::LineNumberNode, ::AbstractString, line::Ref{Int}) = (line[] = x.line; nothing)
    walk!(::Any, ::AbstractString, ::Ref{Int}) = nothing
    for dir in (joinpath(root, "src"), joinpath(root, "ext")), (dp, _, fns) in walkdir(dir)
        for fn in fns
            if endswith(fn, ".jl")
                path = joinpath(dp, fn)
                walk!(Meta.parseall(read(path, String); filename = path), path, Ref(0))
            end
        end
    end
    @test !isempty(sites)
    @test filter(s -> !(s[3] && s[4]), sites) == Tuple{String, Int, Bool, Bool}[]
end
@testset "first_error_line truncates the content, not the line" begin
    pe = PortfolioOptimisers
    # The cap counts the characters of the error, and the ellipsis is added on top, so a
    # truncated line is one character longer than the cap.
    long = pe.first_error_line(ErrorException("x"^500), 200)
    @test length(long) == 201
    @test long == "x"^200 * "…"
    # A line of exactly the cap is left alone; one character more is cut.
    @test pe.first_error_line(ErrorException("abcde"), 5) == "abcde"
    @test pe.first_error_line(ErrorException("abcde"), 4) == "abcd…"
    # Only the first line survives, so a multi-line payload cannot reach a log.
    @test pe.first_error_line(ErrorException("boom\nsecond line"), 200) == "boom"
    # A value that is not an exception is shown with `repr`.
    @test pe.first_error_line(:boom, 200) == ":boom"
    @test pe.first_error_line(42, 200) == "42"
    # A trial that recorded no stage is reported under the single stage `:trial`.
    @test pe.failed_solve_msg(Dict("s" => ErrorException("bang"))) ==
          "Model could not be solved satisfactorily (1 solver trial(s)).\n  s: trial → bang"
    # The keyword reaches `first_error_line`.
    @test occursin("s: optimize! → xxxx…",
                   pe.failed_solve_msg(Dict("s" =>
                                                Dict(:optimize! => ErrorException("x"^20)));
                                       max_line_length = 4))
end
@testset "An estimator, an algorithm and a result are one-element iterables" begin
    pe = PortfolioOptimisers
    # The protocol lets a caller write one estimator where the API takes a collection, so a
    # scalar and a one-element vector are the same input.
    for obj in (L1Norm(), pe.NoDefault(), pe.VectorScalar(; v = [1.0, 2.0], s = 3.0))
        @test length(obj) == 1
        @test only(collect(obj)) === obj
        @test first(obj) === obj
        @test obj[1] === obj
        @test iterate(obj) === (obj, 2)
        @test isnothing(iterate(obj, 2))
        @test_throws BoundsError obj[2]
        @test_throws BoundsError obj[0]
    end
end
@testset "A slot of a value or of a rule: one helper, and a check that is a method" begin
    pe = PortfolioOptimisers
    # A value comes back as it is, and a rule is called with the arguments of the slot.
    v = [1.0, 2.0]
    @test pe.resolve_value(3, 7) === 3
    @test pe.resolve_value(v, 7) === v
    @test pe.resolve_value(n -> 2n, 7) == 14
    @test pe.resolve_value(SquareRootClusterCeiling(), 50) == floor(Int, sqrt(50))
    # A check on the number of the slot checks nothing on a rule, which has no number yet.
    for rule in
        (identity, SquareRootClusterCeiling(), HalfLifeWarmup(), ScaledHalfLifeDecay())
        @test isnothing(pe.assert_gt0(rule, :x))
        @test isnothing(pe.assert_nonempty(rule, :x))
        @test isnothing(pe.assert_least_count(rule, 2, "x"))
        @test isnothing(pe.assert_resource_cap(rule, 1, :x, :max_x))
        @test !pe.states_zero(rule)
    end
    @test pe.states_zero(0) && pe.states_zero(0.0) && !pe.states_zero(0.5)
    # A `CountOf` states a count, so the checks read it, and a `FractionOf` has none yet.
    @test isnothing(pe.assert_least_count(CountOf(2), 2, "x"))
    @test_throws DomainError pe.assert_least_count(CountOf(1), 2, "x")
    @test isnothing(pe.assert_least_count(FractionOf(0.5), 2, "x"))
    @test isnothing(pe.assert_least_count(nothing, 2, "x"))
    @test_throws DomainError pe.assert_least_count(1, 2, "x")
    @test isnothing(pe.assert_resource_cap(CountOf(3), 3, :x, :max_x))
    @test_throws DomainError pe.assert_resource_cap(CountOf(4), 3, :x, :max_x)
    # A radius is a number, or the rule that sizes it. A `Bool` is neither.
    @test isnothing(pe.assert_radius_not_bool(0.0, :kappa))
    @test isnothing(pe.assert_radius_not_bool(VarianceFraction(), :kappa))
    @test_throws ArgumentError pe.assert_radius_not_bool(true, :kappa)
    # The range check of the constructors reads a number, and a rule has none yet.
    @test isnothing(pe.assert_nonempty_nonneg_finite_val(VarianceFraction(), :kappa))
    @test_throws DomainError OrthogonalUncertaintySet(; kappa = -1.0)
    @test_throws ArgumentError OrthogonalUncertaintySet(; kappa = true)
    @test_throws ArgumentError EllipsoidalUncertaintySet(; sigma = [1.0;;], k = true,
                                                         class = pe.MuUncertaintySetClass())
end
@testset "assert_gt0 over each of its five shapes" begin
    pe = PortfolioOptimisers
    # The guard is one verb over five containers, and each states the predicate it failed.
    @test isnothing(pe.assert_gt0(Dict(:a => 1.0, :b => 2.0)))
    @test_throws DomainError pe.assert_gt0(Dict(:a => 1.0, :b => 0.0))
    @test isnothing(pe.assert_gt0([:a => 1.0, :b => 2.0]))
    @test_throws DomainError pe.assert_gt0([:a => 1.0, :b => -1.0])
    @test isnothing(pe.assert_gt0(:a => 1.0))
    @test_throws DomainError pe.assert_gt0(:a => 0.0)
    @test isnothing(pe.assert_gt0([1.0, 2.0]))
    @test_throws DomainError pe.assert_gt0([1.0, 0.0])
    @test isnothing(pe.assert_gt0(1.0))
    @test_throws DomainError pe.assert_gt0(0.0)
    # The message names the symbol the caller passed, so the report points at the keyword.
    derr = try
        pe.assert_gt0(Dict(:a => 0.0), :n_sim)
        nothing
    catch e
        e
    end
    @test derr isa DomainError
    # The guard builds `DomainError(val, text)`, so the container is `.val` and the text
    # names the symbol and counts the entries that failed.
    @test derr.val == Dict(:a => 0.0)
    @test occursin("all(x -> 0 < x, values(n_sim)) must hold", derr.msg)
    @test occursin("count(x -> !(0 < x), values(n_sim)) => 1", derr.msg)
    perr = try
        pe.assert_gt0(:a => 0.0, :alpha)
        nothing
    catch e
        e
    end
    @test perr isa DomainError
    @test perr.val == 0.0
    @test occursin("0 < alpha[2] must hold", perr.msg)
    # The composed guards take a value of any of the five shapes. Their no-op method takes
    # an absent value or an Unresolved Value (#2108), and every other form is a
    # `MethodError`, so a form that a slot admits with no rule fails at construction.
    @test isnothing(pe.assert_nonempty_gt0_finite_val([1.0, 2.0]))
    @test_throws DomainError pe.assert_nonempty_gt0_finite_val([1.0, 0.0])
    for f in (pe.assert_nonempty_gt0_finite_val, pe.assert_nonempty_nonneg_finite_val,
              pe.assert_nonempty_finite_val)
        @test isnothing(f(nothing))
        @test isnothing(f(CountOf(5), :n))
        @test isnothing(f(EmpiricalPrior(), "pe"))
        @test isnothing(f(identity))
        @test_throws MethodError f("abc")
        @test_throws MethodError f(:a)
        @test_throws MethodError f(nothing, :a, :b)
    end
end
@testset "assert_finite refuses a container that carries one non-finite entry" begin
    pe = PortfolioOptimisers
    # The guard is named for what it demands of the whole container, so one bad cell fails
    # it. It used to be `any`, which let a matrix that is all but one cell `NaN` satisfy a
    # check named *finite*, and left an `Inf` admitted by every composite that calls it.
    @test isnothing(pe.assert_finite(Dict(:a => 1.0, :b => 2.0)))
    @test_throws DomainError pe.assert_finite(Dict(:a => 1.0, :b => NaN))
    @test_throws DomainError pe.assert_finite(Dict(:a => 1.0, :b => Inf))
    @test isnothing(pe.assert_finite([:a => 1.0, :b => 2.0]))
    @test_throws DomainError pe.assert_finite([:a => 1.0, :b => NaN])
    @test_throws DomainError pe.assert_finite([:a => 1.0, :b => Inf])
    @test isnothing(pe.assert_finite([1.0 2.0; 3.0 4.0]))
    @test_throws DomainError pe.assert_finite([1.0 2.0; NaN 4.0])
    @test_throws DomainError pe.assert_finite([1.0 2.0; Inf 4.0])
    # The scalar shapes were already strict, and stay so.
    @test isnothing(pe.assert_finite(:a => 1.0))
    @test_throws DomainError pe.assert_finite(:a => NaN)
    @test isnothing(pe.assert_finite(1.0))
    @test_throws DomainError pe.assert_finite(Inf)
    # The message names the predicate, so a refusal reports finiteness rather than the
    # non-negativity check that used to fire first on a `NaN` and never fired on an `Inf`.
    err = try
        pe.assert_nonempty_nonneg_finite_val([0.2 0.3; Inf 0.31], :iv)
        nothing
    catch e
        e
    end
    @test err isa DomainError
    @test err.val == [0.2 0.3; Inf 0.31]
    @test occursin("all(isfinite, iv) must hold", err.msg)
    @test occursin("count(!isfinite, iv) => 1", err.msg)
    err = try
        pe.assert_nonempty_nonneg_finite_val([0.2 0.3; NaN 0.31], :iv)
        nothing
    catch e
        e
    end
    @test err isa DomainError
    @test isequal(err.val, [0.2 0.3; NaN 0.31])
    @test occursin("all(isfinite, iv) must hold", err.msg)
    # `assert_all_finite` checks the same predicate over an array; it differs in the error
    # type it raises and in reporting where the breach is without quoting the data.
    @test isnothing(pe.assert_all_finite([1.0 2.0; 3.0 4.0]))
    @test_throws pe.IsNonFiniteError pe.assert_all_finite([1.0 2.0; NaN 4.0])
end
@testset "The two unit-interval guards differ only at the ends" begin
    pe = PortfolioOptimisers
    # The open guard refuses both ends; the closed one takes them. That is the whole of the
    # difference, and it is why a compression weight needs the second and a probability the
    # first.
    @test isnothing(pe.assert_unit_interval(0.5))
    @test isnothing(pe.assert_closed_unit_interval(0.5))
    @test_throws DomainError pe.assert_unit_interval(0.0)
    @test_throws DomainError pe.assert_unit_interval(1.0)
    @test isnothing(pe.assert_closed_unit_interval(0.0))
    @test isnothing(pe.assert_closed_unit_interval(1.0))
    @test_throws DomainError pe.assert_closed_unit_interval(-eps())
    @test_throws DomainError pe.assert_closed_unit_interval(1.0 + eps())
    # Each message states the predicate that failed and names the symbol the caller passed.
    oerr = try
        pe.assert_unit_interval(1.0, :alpha)
        nothing
    catch e
        e
    end
    cerr = try
        pe.assert_closed_unit_interval(1.5, :n7)
        nothing
    catch e
        e
    end
    @test oerr isa DomainError
    @test cerr isa DomainError
    # The guards build `DomainError(val, text)`, so the number is `.val` and the text is
    # `.msg`, and `showerror` prints one after the other.
    @test oerr.val == 1.0
    @test oerr.msg == "0 < alpha < 1 must hold. Got\nalpha => 1.0"
    @test cerr.val == 1.5
    @test cerr.msg == "0 <= n7 <= 1 must hold. Got\nn7 => 1.5"
    @test sprint(showerror, oerr) ==
          "DomainError with 1.0:\n0 < alpha < 1 must hold. Got\nalpha => 1.0"
    # Both carry the no-op method on `Option{<:UnresolvedValue}`, which is how a slot holding
    # a Calibration Rule passes a guard written for a number. Every other form, and every
    # other arity, is a `MethodError` (#2108).
    rule = CountOf(5)
    @test isnothing(pe.assert_unit_interval(nothing))
    @test isnothing(pe.assert_closed_unit_interval(nothing))
    @test isnothing(pe.assert_closed_unit_interval(rule, :n))
    @test isnothing(pe.assert_unit_interval(rule, "n"))
    @test isnothing(pe.assert_unit_interval(identity))
    @test_throws MethodError pe.assert_unit_interval([0.5])
    @test_throws MethodError pe.assert_closed_unit_interval([0.5], :n)
    @test_throws MethodError pe.assert_unit_interval(rule, :n, :m)
    @test pe.UnresolvedValue === Union{pe.AbstractEstimator, pe.AbstractAlgorithm, Function}
end
@testset "count_or_fraction returns a value that needs no repair unchanged" begin
    pe = PortfolioOptimisers
    # The repair owns the identity on `Option{<:UnresolvedValue}` (#2109), so the callers
    # call it with no `isnothing` branch, and any other type is a `MethodError`.
    @test isnothing(pe.count_or_fraction(nothing))
    @test pe.count_or_fraction(CountOf(2)) === CountOf(2)
    @test pe.count_or_fraction(FractionOf(0.5)) === FractionOf(0.5)
    @test pe.count_or_fraction(identity) === identity
    @test pe.count_or_fraction(3) === CountOf(3)
    @test pe.count_or_fraction(0.25) === FractionOf(0.25)
    @test_throws MethodError pe.count_or_fraction("3")
    @test_throws MethodError pe.count_or_fraction([1, 2])
end
@testset "A fraction states its rounding mode (#3018)" begin
    pe = PortfolioOptimisers
    up = FractionOf(0.2; rounding = RoundUp)
    # The three forms build one value, and no mode is the default.
    @test up === FractionOf(0.2, RoundUp) === FractionOf(; val = 0.2, rounding = RoundUp)
    @test FractionOf(0.2) === FractionOf(; val = 0.2) === FractionOf(0.2, nothing)
    @test isnothing(FractionOf(0.2).rounding) && up.rounding === RoundUp
    @test pe.count_or_fraction(0.2) === FractionOf(0.2)
    @test pe.count_or_fraction(up) === up && pe.cardinality_cap(up) === up
    @test_throws DomainError FractionOf(0; rounding = RoundUp)
    @test_throws DomainError FractionOf(1.5, RoundUp)
    @test_throws TypeError FractionOf(0.2; rounding = :up)
    @test_throws TypeError FractionOf(; val = 0.2, rounding = 1)
    @test_throws MethodError FractionOf(0.2, :up)
    @test_throws MethodError FractionOf(0.5 + 0im)
    # Two fractions are equal when their values and their modes are, and equal ones hash alike.
    @test up == FractionOf(0.2; rounding = RoundUp) && up != FractionOf(0.2)
    @test up != FractionOf(0.2; rounding = RoundDown)
    @test hash(up) == hash(FractionOf(0.2; rounding = RoundUp))
    @test hash(up) != hash(FractionOf(0.2))
    @test length(Set([up, FractionOf(0.2), FractionOf(0.2; rounding = RoundUp)])) == 2
    # A fraction with no mode prints its value alone, whatever the setting of the `nothing`
    # fields.
    for flag in (true, false)
        pe.with_show_nothing_fields(flag) do
            # The module of the caller decides the prefix of the type name, so the end of
            # the print is the claim.
            @test endswith(sprint(show, FractionOf(0.2)),
                           "FractionOf\n  val ┴ Float64: 0.2\n")
            @test endswith(sprint(show, up),
                           "FractionOf\n       val ┼ Float64: 0.2\n  rounding ┴ RoundingMode{:Up}: RoundingMode{:Up}()\n")
        end
    end
    # A rebuild by the fields keeps the mode, and can replace it.
    @test pe.rebuild_struct(up, (; val = 0.3)) === FractionOf(0.3; rounding = RoundUp)
    @test pe.rebuild_struct(up, (; rounding = nothing)) === FractionOf(0.2)
    # The one reader: the mode of the fraction wins, and `default` acts when it states none.
    # `0.2 * 18` is 3.6.
    for (r, k) in
        ((RoundDown, 3), (RoundToZero, 3), (RoundNearest, 4), (RoundNearestTiesUp, 4),
         (RoundUp, 4), (RoundFromZero, 4))
        @test pe.fraction_count(FractionOf(0.2), 18, r) == k
        @test pe.fraction_count(FractionOf(0.2; rounding = r), 18, RoundDown) == k
        @test pe.fraction_count(FractionOf(0.2; rounding = r), 18, RoundUp) == k
    end
    @test @inferred(pe.fraction_count(FractionOf(0.2), 18, RoundDown)) === 3
    @test @inferred(pe.fraction_count(up, 18, RoundDown)) === 4
    @test isconcretetype(typeof(up)) && isbits(up)
    @test @inferred(FractionOf(0.2, RoundUp)) === up
    # The default path allocates nothing.
    # The closure names the module, because a captured `pe` makes the call dynamic.
    f0 = FractionOf(0.2)
    count_down = f -> PortfolioOptimisers.fraction_count(f, 18, RoundDown)
    count_down(f0)
    @test iszero(@allocated count_down(f0))
end
@testset "A cardinality cap reads a count or a fraction of its set (#2305)" begin
    pe = PortfolioOptimisers
    # A plain `Integer` is the resolved cap, so the slot holds it unchanged.
    ints = [2, 1]
    @test pe.cardinality_cap(3) === 3 && pe.cardinality_cap(ints) === ints
    @test isnothing(pe.cardinality_cap(nothing))
    @test pe.cardinality_cap(CountOf(2)) === CountOf(2)
    @test pe.cardinality_cap(0.25) === FractionOf(0.25)
    @test_throws DomainError pe.cardinality_cap(1.0)
    @test_throws DomainError pe.cardinality_cap(3.0)
    mixed = pe.cardinality_cap(pe.Real_CountFraction[2, FractionOf(0.5), 0.25])
    @test mixed == [2, FractionOf(0.5), FractionOf(0.25)]
    @test eltype(mixed) === Union{Int, FractionOf{Float64, Nothing}}
    # The floor is exact where the product of the fraction and the size is not.
    @test 0.29 * 100 < 29
    @test all(k -> pe.fraction_floor(k / 100, 100) == k, 1:100)
    @test pe.fraction_floor(0.5, 7) == 3
    @test pe.fraction_floor(0.5, 1) == 0
    @test pe.fraction_floor(0.5, 0) == 0
    # The ceiling is the mirror of the floor, in each numeric type of the fraction.
    @test 0.07 * 100 > 7
    for f in (k -> k / 100, k -> Float32(k / 100), k -> k // 100), k in 1:100
        @test pe.fraction_floor(f(k), 100) == pe.fraction_ceil(f(k), 100) == k
    end
    @test pe.fraction_ceil(nextfloat(0.07), 100) == 8
    @test pe.fraction_floor(prevfloat(0.29), 100) == 28
    @test pe.fraction_ceil(0.5, 7) == 4
    # Issue #2876: the nearest count sends an exact half up, and finds a half that the product
    # rounds away (`0.575 * 100 == 57.49999999999999`).
    @test pe.fraction_round(0.5, 5, RoundNearestTiesUp) == 3
    @test pe.fraction_round(0.3, 5, RoundNearestTiesUp) == 2
    @test pe.fraction_round(0.575, 100, RoundNearestTiesUp) == 58
    @test round(Int, 0.575 * 100, RoundNearestTiesUp) == 57
    @test pe.fraction_round(0.5, 0, RoundNearestTiesUp) == 0
    @test pe.fraction_round(1 // 2, 7, RoundNearestTiesUp) == 4
    # Each mode against the exact rational answer: every `k / d` with `d <= 40`, of every set
    # of `n <= 60` members, as a `Float64` and as a `Rational`. A fraction of a set and its
    # size are not negative, so `RoundToZero` is the floor and `RoundFromZero` the ceiling.
    exact = Dict(RoundNearest => x -> round(Int, x, RoundNearest),
                 RoundNearestTiesUp => x -> round(Int, x, RoundNearestTiesUp),
                 RoundNearestTiesAway => x -> round(Int, x, RoundNearestTiesAway),
                 RoundDown => x -> floor(Int, x), RoundToZero => x -> floor(Int, x),
                 RoundUp => x -> ceil(Int, x), RoundFromZero => x -> ceil(Int, x))
    bad = Tuple{Any, Int, Int, Int}[]
    for (r, ref) in exact, d in 1:40, k in 0:d, n in 0:60
        want = ref(k * n // d)
        pe.fraction_round(k / d, n, r) == want || push!(bad, (r, k, d, n))
        pe.fraction_round(k // d, n, r) == want || push!(bad, (r, k, d, n))
    end
    @test isempty(bad)
    # A half of a set of halves: the pairs of `l1_active_pairs` round `f N / 2`.
    @test all(n -> pe.fraction_round(0.5, n / 2, RoundNearestTiesUp) ==
                   round(Int, n // 4, RoundNearestTiesUp), 0:60)
    @test pe.fraction_round(0.5, 5, RoundNearest) == 2
    @test pe.fraction_round(0.5, 7, RoundNearest) == 4
    @test pe.fraction_round(0.5, 5, RoundDown) == 2
    @test pe.fraction_round(0.5, 5, RoundUp) == 3
    @test @inferred(pe.fraction_round(0.575, 100, RoundNearest)) == 58
    @test pe.fraction_ceil(nextfloat(0.0), 100) == 1
    @test pe.fraction_ceil(0.5, 0) == 0
    # An empty set gives zero in each numeric type: a `Rational` raises on `0 // 0`.
    for f in (1 // 2, 0.5f0, big"0.5", 1)
        @test pe.fraction_floor(f, 0) == pe.fraction_ceil(f, 0) == 0
    end
    @test pe.fraction_ceil(1, 7) == pe.fraction_floor(1, 7) == 7
    # The cap is at least one, and a count above the set does not bind.
    @test pe.resolve_cardinality_cap(FractionOf(0.2), 18) == 3
    @test pe.resolve_cardinality_cap(FractionOf(0.2), 3) == 1
    @test pe.resolve_cardinality_cap(CountOf(30), 18) == 30
    @test pe.resolve_cardinality_cap(7, nothing) == 7
    @test pe.resolve_cardinality_cap(CountOf(7), nothing) == 7
    @test isnothing(pe.resolve_cardinality_cap(nothing, 3))
    @test_throws pe.IsNothingError pe.resolve_cardinality_cap(FractionOf(0.5), nothing)
    @test pe.resolve_cardinality_cap(ints, nothing) === ints
    @test pe.resolve_cardinality_cap(mixed, [9, 5, 8]) == [2, 2, 2]
    @test pe.resolve_cardinality_cap(FractionOf(0.5), [1, 3, 4]) == [1, 1, 2]
    # A sub-group that selects no asset is not a member of the set.
    S = [1 1 0 0; 0 0 1 1; 0 0 0 0; 0 0 0 0]
    @test pe.resolve_cardinality_cap(FractionOf(0.5), S) == 1
    @test pe.resolve_cardinality_cap([FractionOf(1), CountOf(4)], [S, S]) == [2, 4]
    # A set with no member gives zero for an exact fraction too, and the cap is then one.
    for f in (0.5, 1 // 2)
        @test pe.resolve_cardinality_cap(FractionOf(f), zeros(Int, 2, 3)) == 1
    end
    # The mode of the fraction rounds the 3.6 members of 18 and the 0.4 of two, to at least
    # one (#3018).
    for (r, k18) in ((nothing, 3), (RoundDown, 3), (RoundNearest, 4), (RoundUp, 4))
        @test pe.resolve_cardinality_cap(FractionOf(0.2; rounding = r), 18) == k18
        @test pe.resolve_cardinality_cap(FractionOf(0.2; rounding = r), 2) == 1
    end
    up(f) = FractionOf(f; rounding = RoundUp)
    @test pe.resolve_cardinality_cap(up(0.5), [1, 3, 4]) == [1, 2, 2]
    @test pe.resolve_cardinality_cap(FractionOf(0.6), S) == 1
    @test pe.resolve_cardinality_cap(up(0.6), S) == 2
    @test_throws pe.IsNothingError pe.resolve_cardinality_cap(up(0.5), nothing)
    # The entries of one vector can state different modes, and each keeps its own.
    modes = [FractionOf(0.5), up(0.5), FractionOf(0.5; rounding = RoundNearest)]
    @test modes isa pe.VecReal_CountFraction
    caps = pe.cardinality_cap(modes)
    @test caps == modes && eltype(caps) <: FractionOf{Float64}
    @test pe.resolve_cardinality_cap(caps, [5, 5, 7]) == [2, 3, 4]
    @test pe.resolve_cardinality_cap(pe.cardinality_cap(pe.Real_CountFraction[up(0.5), 2,
                                                                              0.5]),
                                     [5, 5, 5]) == [3, 2, 2]
    # The check of a slot goes entry by entry, and an empty vector is refused.
    gt0 = pe.assert_nonempty_gt0_finite_val
    @test isnothing(pe.assert_cardinality_cap(gt0, mixed, :scard))
    @test isnothing(pe.assert_cardinality_cap(gt0, FractionOf(0.5), :scard))
    @test_throws DomainError pe.assert_cardinality_cap(gt0, 0, :scard)
    @test_throws DomainError pe.assert_cardinality_cap(gt0, [0, FractionOf(0.5)], :scard)
    @test_throws pe.IsEmptyError pe.assert_cardinality_cap(gt0, Int[], :scard)
end
@testset "norm_factor and norm_error carry the units of the norm" begin
    pe = PortfolioOptimisers
    a, b = [0.5, 0.5], [0.2, 0.9]
    # With no observation count there is nothing to normalise by, whatever the alg.
    @test pe.norm_factor(nothing, nothing) == 1
    @test pe.norm_factor(L2Norm(), nothing) == 1
    @test pe.norm_factor(SquaredL2Norm(), nothing) == 1
    @test pe.norm_factor(L1Norm(), nothing) == 1
    @test pe.norm_factor(LpNorm(), nothing) == 1
    @test pe.norm_factor(LInfNorm(), nothing) == 1
    # `a - b` has norm 0.5 exactly, which separates the squaring alg from the plain one.
    @test pe.norm_error(L2Norm(), a, b) == 0.5
    @test pe.norm_error(SquaredL2Norm(), a, b) == 0.25
    # The single-argument arity is the same measure over `a` alone.
    @test pe.norm_error(SquaredL2Norm(), a - b) == 0.25
    @test pe.norm_error(L2Norm(), a - b) == 0.5
    @test pe.norm_error(nothing, a - b) == 0.5
    # The observation count divides, and each alg divides by its own factor. `L2Norm` takes
    # the square root and `SquaredL2Norm` does not, so the second is the square of the first.
    @test pe.norm_factor(L2Norm(; ddof = 1), 5) == 2.0
    @test pe.norm_factor(SquaredL2Norm(; ddof = 1), 5) == 4
    @test pe.norm_error(L2Norm(), a, b, 5) == 0.25
    @test pe.norm_error(SquaredL2Norm(), a, b, 5) == 0.0625
    @test pe.norm_error(SquaredL2Norm(), a - b, 5) == 0.0625
    @test pe.norm_error(SquaredL2Norm(), a, b, 5) == pe.norm_error(L2Norm(), a, b, 5)^2
    # The norm of order `p` divides by `(T - d)^(1/p)` (#1271). `L1Norm` takes `ddof` and
    # keeps the source's `T` at its default, `LpNorm` defaults to the `ddof` of `L2Norm`, so
    # the two agree at `p = 2`, and `LInfNorm` divides by the limit `1` at every `T`.
    @test pe.norm_factor(L1Norm(), 5) == 5
    @test pe.norm_factor(L1Norm(; ddof = 1), 5) == 4
    @test pe.norm_error(L1Norm(; ddof = 1), a, b, 5) ≈ 0.175
    @test pe.norm_factor(LpNorm(; p = 2), 5) == pe.norm_factor(L2Norm(), 5)
    @test pe.norm_error(LpNorm(; p = 2), a, b, 5) ≈ pe.norm_error(L2Norm(), a, b, 5)
    @test pe.norm_factor(LpNorm(; p = 3), 9) ≈ 2
    @test pe.norm_factor(LInfNorm(), 5) == 1
    @test pe.norm_factor(LInfNorm(), 252) == 1
    @test pe.norm_error(LInfNorm(), a, b, 252) == pe.norm_error(LInfNorm(), a, b)
    @test pe.norm_error(LInfNorm(), a, b, 252) ≈ 0.4
    @test_throws MethodError LInfNorm(; ddof = 0)
    @test_throws DomainError L1Norm(; ddof = -1)
end
@testset "An unimplemented observation-weight shape names the shape" begin
    pe = PortfolioOptimisers
    # The refusal names the arity that is missing, so the reader knows which method to write.
    # With no data argument at all there is no shape to name, and the text says so.
    err = try
        pe.get_observation_weights(NoWeightsProbe())
        nothing
    catch e
        e
    end
    @test err isa pe.ObservationWeightsError
    @test occursin("no `get_observation_weights` method for the given input", err.msg)
    @test occursin("NoWeightsProbe is an AbstractDynamicWeights", err.msg)
    merr = try
        pe.get_observation_weights(NoWeightsProbe(), ones(3, 10))
        nothing
    catch e
        e
    end
    @test merr isa pe.ObservationWeightsError
    @test occursin("for a 2-dimensional input of size (3, 10)", merr.msg)
    # The two shapes that need no method: nothing computes unweighted, and a plain vector is
    # already the weights.
    @test isnothing(pe.get_observation_weights(nothing, ones(3, 10)))
    @test pe.get_observation_weights([1.0, 2.0]) == [1.0, 2.0]
end
@testset "An observed sample drops each observation with its own weight (#1959)" begin
    pe = PortfolioOptimisers
    x = [0.01, NaN, -0.02, 0.03, 0.05]
    obs = isfinite.(x)
    v = [0.1, 0.2, 0.3, 0.15, 0.25]
    # Every weight type drops the observation and keeps its type, so `StatsBase` reads the
    # correction of that type on the observed sample. The weights are not scaled: the kept
    # frequency weights still count their copies.
    for (W, corrected) in
        ((weights, false), (aweights, true), (fweights, true), (pweights, true))
        x_obs, w_obs = pe.observed_sample(x, W(v), obs)
        @test x_obs == x[obs]
        @test typeof(w_obs) === typeof(W(v))
        @test w_obs == v[obs]
        @test var(x_obs, w_obs; corrected = corrected) ≈
              var(x[obs], W(v[obs]); corrected = corrected)
    end
    _, w_unit = pe.observed_sample(x, uweights(5), obs)
    @test w_unit isa UnitWeights
    @test length(w_unit) == 4
    @test isnothing(pe.observed_sample(x, nothing, obs)[2])
    @test pe.observed_sample(x, [1.0, 2.0, 3.0, 4.0, 5.0], obs)[2] == [1.0, 3.0, 4.0, 5.0]
    # A dynamic weight resolves on the observed sample: the observation before the gap is one
    # observed step older than its successor, not two.
    @test pe.observed_sample(x, HalvingWeightsProbe(), obs)[2] == [0.125, 0.25, 0.5, 1.0]
    # A matrix drops the observations along `dims`, and passes `dims` to a dynamic weight.
    X = [x 2 .* x]
    X1, w1 = pe.observed_sample(X, aweights(v), obs)
    X2, w2 = pe.observed_sample(permutedims(X), HalvingWeightsProbe(), obs; dims = 2)
    @test X1 == X[obs, :]
    @test X2 == permutedims(X1)
    @test w1 == v[obs]
    @test w2 == [0.125, 0.25, 0.5, 1.0]
    # With no mask, an observation is observed when every entry of it is finite.
    @test pe.observed_sample(x, aweights(v)) == pe.observed_sample(x, aweights(v), obs)
    Y = [1.0 Inf; 2.0 3.0; NaN 4.0; 5.0 6.0]
    Y1, wy1 = pe.observed_sample(Y, fweights([1, 2, 3, 4]))
    @test Y1 == Y[[2, 4], :]
    @test wy1 == [2, 4]
    Y2, wy2 = pe.observed_sample(permutedims(Y), HalvingWeightsProbe(); dims = 2)
    @test Y2 == permutedims(Y1)
    @test wy2 == [0.5, 1.0]
    @test_throws DomainError pe.observed_sample(Y, nothing; dims = 0)
    # A mask that keeps every observation returns the sample and the weights themselves.
    w = aweights(v)
    X_all, w_all = pe.observed_sample(X, w, trues(5))
    @test X_all === X
    @test w_all === w
    @test pe.observed_sample(x, w, trues(5))[1] === x
    # The checks name the mask and the weights.
    err = try
        pe.observed_sample(x, aweights(v[1:4]), obs)
    catch e
        e
    end
    @test err isa DimensionMismatch
    @test occursin("length(w) == length(obs)", err.msg)
    @test_throws DimensionMismatch pe.observed_sample(x, nothing, obs[1:4])
    @test_throws DimensionMismatch pe.observed_sample(X, nothing, obs; dims = 2)
    @test_throws DomainError pe.observed_sample(X, nothing, obs; dims = 3)
    # A sample with no observation of positive weight has no weighted value.
    @test pe.has_positive_weight(nothing, 3)
    @test !pe.has_positive_weight(nothing, 0)
    @test pe.has_positive_weight(uweights(2), 2)
    @test !pe.has_positive_weight(aweights([0.0, 0.0]), 2)
    # A weight vector of StatsBase reads its stored sum first, and its entries when the sum
    # is not above zero, because an entry below zero can offset an entry above zero.
    @test pe.has_positive_weight(pweights([zeros(5); 1.0]), 6)
    @test pe.has_positive_weight(aweights([-1.0, 2.0, -1.0]), 3)
    @test !pe.has_positive_weight(aweights([-1.0, 0.0]), 2)
    @test !pe.has_positive_weight(pe.observed_sample(x, fweights([0, 1, 0, 0, 0]), obs)[2],
                                  4)
    # A plain weight vector stores no sum, so the rule reads its entries alone. An entry above
    # zero answers `true` even when the sum is zero, and entries at or below zero answer
    # `false` (#2733).
    @test pe.has_positive_weight([-1.0, 2.0, -1.0], 3)
    @test pe.has_positive_weight([0, 1, 0], 3)
    @test !pe.has_positive_weight([0.0, 0.0], 2)
    @test !pe.has_positive_weight([-1.0, 0.0], 2)
    @test !pe.has_positive_weight(Float64[], 0)
end

@testset "A partial-fit state is a Result under its own root" begin
    pe = PortfolioOptimisers
    # The root buys the length-1 iteration protocol and the pretty show, so it sits under
    # `AbstractResult` and neither `Union` of the protocol moves.
    @test pe.AbstractPartialFitState <: pe.AbstractResult
    @test supertype(pe.RegimeAdjustedVarianceState) === pe.AbstractPartialFitState
    s = PFSOther(3)
    @test length(s) == 1
    @test s[1] === s
    @test collect(s) == [s]
    # The root is not exported. The seam's whole exported surface is the two verbs, so nothing
    # here reaches a caller by its bare name. The root, `merge_states`, and the two helpers
    # that a new state's merge calls are `public` (#1775), which `names` also lists, so those
    # read `Base.isexported`.
    @test :partial_fit! in names(PortfolioOptimisers)
    @test :partial_fit in names(PortfolioOptimisers)
    @test !Base.isexported(PortfolioOptimisers, :AbstractPartialFitState)
    @test !Base.isexported(PortfolioOptimisers, :merge_states)
    @test :chan_merge in names(PortfolioOptimisers)
    @test :assert_mergeable_states in names(PortfolioOptimisers)
    @test !Base.isexported(PortfolioOptimisers, :chan_merge)
    @test !Base.isexported(PortfolioOptimisers, :assert_mergeable_states)
end
@testset "A view drops a state on the observation axis, whatever the family" begin
    pe = PortfolioOptimisers
    # One root method is the drop, so a family that adds a state owes no method of its own.
    # `@fprop` routes the field through the verb, and the method returns `nothing`.
    # ADR 0107.
    for state in
        (PFSOther(3), PFSBare(1, [1.0], [0.0]), PFSFull(0.97, 2, [1.0], fill(0.5, 1, 1)))
        @test isnothing(pe.obs_weights_view(state, 1:5))
        @test isnothing(pe.obs_weights_view(state, [2, 4]))
        @test isnothing(pe.obs_weights_view(state, Colon()))
    end
    # The universal fallback still carries every value that is not a state.
    @test pe.obs_weights_view(3, 1:5) == 3
end
@testset "assert_mergeable_states names the mismatch it refuses" begin
    pe = PortfolioOptimisers
    a = PFSBare(2, [1.0, 2.0], [0.5, 0.5])
    # A pair of one struct over one asset count passes, and returns nothing.
    @test isnothing(pe.assert_mergeable_states(a, PFSBare(3, [2.0, 3.0], [1.0, 1.0])))
    # Two different structs. The message names both types, so the reader sees which pair was
    # handed over rather than only that a pair was refused.
    terr = try
        pe.assert_mergeable_states(a, PFSOther(1))
        nothing
    catch e
        e
    end
    @test terr isa ArgumentError
    @test occursin("different types cannot be merged", terr.msg)
    @test occursin("PFSBare", terr.msg)
    @test occursin("PFSOther", terr.msg)
    # One struct, two asset counts. The message names the field that disagrees and both shapes.
    derr = try
        pe.assert_mergeable_states(a, PFSBare(3, [1.0, 2.0, 3.0], [1.0, 1.0, 1.0]))
        nothing
    catch e
        e
    end
    @test derr isa DimensionMismatch
    @test occursin("different numbers of assets", derr.msg)
    @test occursin("`mu`", derr.msg)
    @test occursin("(2,)", derr.msg)
    @test occursin("(3,)", derr.msg)
end
@testset "chan_merge reproduces the batch state, and is associative" begin
    pe = PortfolioOptimisers
    rng = StableRNG(987654321)
    X = randn(rng, 30, 4)
    # The three shapes the merge takes. `M` is a matrix for a co-moment, a vector for a per-asset
    # moment, and a scalar for one series, and the outer product degenerates to a square each time.
    nA, muA, MA = batch_state(view(X, 1:12, :))
    nB, muB, MB = batch_state(view(X, 13:30, :))
    n, mu, M = pe.chan_merge(nA, muA, MA, nB, muB, MB)
    nX, muX, MX = batch_state(X)
    @test n == nX
    @test isapprox(mu, muX; rtol = 1e-12)
    @test isapprox(M, MX; rtol = 1e-12)
    # A per-asset accumulator is the diagonal of the co-moment one, so the vector method and the
    # matrix method answer the same numbers over the same blocks.
    nv, muv, Mv = pe.chan_merge(nA, muA, [MA[i, i] for i in axes(MA, 1)], nB, muB,
                                [MB[i, i] for i in axes(MB, 1)])
    @test nv == nX
    @test isapprox(muv, muX; rtol = 1e-12)
    @test isapprox(Mv, [MX[i, i] for i in axes(MX, 1)]; rtol = 1e-12)
    # One series. Every operand is a scalar and the merge stays scalar.
    x = view(X, :, 1)
    ns, mus, Ms = pe.chan_merge(12, StatsBase.mean(view(x, 1:12)),
                                sum(abs2, view(x, 1:12) .- StatsBase.mean(view(x, 1:12))),
                                18, StatsBase.mean(view(x, 13:30)),
                                sum(abs2, view(x, 13:30) .- StatsBase.mean(view(x, 13:30))))
    @test ns == 30
    @test isapprox(mus, StatsBase.mean(x); rtol = 1e-12)
    @test isapprox(Ms, sum(abs2, x .- StatsBase.mean(x)); rtol = 1e-12)
    # Associativity is the property that makes a parallel fit legal: three disjoint blocks give
    # one state whatever order they are folded in.
    s1 = batch_state(view(X, 1:7, :))
    s2 = batch_state(view(X, 8:19, :))
    s3 = batch_state(view(X, 20:30, :))
    l = pe.chan_merge(pe.chan_merge(s1..., s2...)..., s3...)
    r = pe.chan_merge(s1..., pe.chan_merge(s2..., s3...)...)
    @test l[1] == r[1]
    @test isapprox(l[2], r[2]; rtol = 1e-12)
    @test isapprox(l[3], r[3]; rtol = 1e-12)
    # The merge divides by the total count, so two empty blocks are refused rather than answered
    # with NaN. This is a domain check on a count, not a tolerance.
    @test_throws DomainError pe.chan_merge(0, [0.0], [0.0], 0, [0.0], [0.0])
    @test_throws DomainError pe.chan_merge(0, [0.0], zeros(1, 1), 0, [0.0], zeros(1, 1))
end
@testset "merge_states names the method a family still owes" begin
    pe = PortfolioOptimisers
    # The generic method is reached only by a pair no family answers. It refuses the pair that
    # cannot merge at all first, so a type mismatch reads as a type mismatch.
    terr = try
        pe.merge_states(PFSBare(1, [1.0], [0.0]), PFSOther(1))
        nothing
    catch e
        e
    end
    @test terr isa ArgumentError
    @test occursin("different types cannot be merged", terr.msg)
    # A mergeable pair whose family wrote no method names the method to write.
    merr = try
        pe.merge_states(PFSBare(1, [1.0], [0.0]), PFSBare(2, [2.0], [1.0]))
        nothing
    catch e
        e
    end
    @test merr isa ArgumentError
    @test occursin("PFSBare is an AbstractPartialFitState with no `merge_states` method",
                   merr.msg)
    @test occursin("merge_states(a::PFSBare, b::PFSBare)", merr.msg)
    # A family that implements the interface reaches its own method, and the generic one never
    # runs. The route is the one a shipped state takes: guard, family guard, fold.
    rng = StableRNG(24680)
    X = randn(rng, 20, 3)
    nA, muA, MA = batch_state(view(X, 1:8, :))
    nB, muB, MB = batch_state(view(X, 9:20, :))
    a = PFSFull(0.94, nA, muA, MA)
    b = PFSFull(0.94, nB, muB, MB)
    s = pe.merge_states(a, b)
    nX, muX, MX = batch_state(X)
    @test s isa PFSFull
    @test s.n == nX
    @test isapprox(s.mu, muX; rtol = 1e-12)
    @test isapprox(s.M, MX; rtol = 1e-12)
    # The decay refusal the family adds runs after the generic guard, so a decay mismatch over
    # one asset count is the message the family wrote.
    derr = try
        pe.merge_states(a, PFSFull(0.97, nB, muB, MB))
        nothing
    catch e
        e
    end
    @test derr isa ArgumentError
    @test occursin("different decay cannot be merged", derr.msg)
end
@testset "chan_merge is the merge in sums of Equation 2.1b, and is symmetric" begin
    pe = PortfolioOptimisers
    rng = StableRNG(13579)
    x = randn(rng, 25) .+ 3.0
    # The merge in sums of the Stanford report: S = S_A + S_B + n_A / (n_B n) (n_B / n_A T_A -
    # T_B)^2, with the block sums T. `chan_merge` writes the same term in means.
    nA, nB = 9, 16
    xa, xb = view(x, 1:nA), view(x, (nA + 1):(nA + nB))
    TA, TB = sum(xa), sum(xb)
    SA = sum(abs2, xa .- TA / nA)
    SB = sum(abs2, xb .- TB / nB)
    n, mu, M = pe.chan_merge(nA, TA / nA, SA, nB, TB / nB, SB)
    @test isapprox(M, SA + SB + nA / (nB * n) * (nB / nA * TA - TB)^2; rtol = 1e-14)
    @test isapprox(mu, (TA + TB) / n; rtol = 1e-14)
    # The two blocks enter the formula alike, so the order of the operands does not change the
    # state.
    X = randn(rng, 20, 3)
    a = batch_state(view(X, 1:6, :))
    b = batch_state(view(X, 7:20, :))
    ab = pe.chan_merge(a..., b...)
    ba = pe.chan_merge(b..., a...)
    @test ab[1] == ba[1]
    @test isapprox(ab[2], ba[2]; rtol = 1e-14)
    @test isapprox(ab[3], ba[3]; rtol = 1e-14)
    # One entry of the co-moment merge is Equation 3.1 of the Sandia report, the pairwise update
    # of the co-moment of two variables u and v.
    du = b[2][1] - a[2][1]
    dv = b[2][3] - a[2][3]
    @test isapprox(ab[3][1, 3], a[3][1, 3] + b[3][1, 3] + a[1] * b[1] / ab[1] * du * dv;
                   rtol = 1e-14)
end
@testset "A Welford fold stays inside the updating bound of Table 1" begin
    using Statistics
    pe = PortfolioOptimisers
    # The fixture of the partial-fit tests, shifted to a mean of 1000 and unit spread, so the
    # condition number of each column is about 1000.
    rng = StableRNG(987654321)
    X = randn(rng, 50, 4) .+ 1000.0
    N = size(X, 1)
    u = eps(Float64) / 2
    S = vec(sum(abs2, big.(X) .- mean(big.(X); dims = 1); dims = 1))
    exact = Float64.(S / (N - 1))
    # The condition number of Equation 2.1 of the American Statistician survey.
    kappa = Float64.(sqrt.(1 .+ vec(mean(big.(X); dims = 1)) .^ 2 .* N ./ S))
    @test all(>(500), kappa)
    fold(est) = foldl(partial_fit!, eachrow(X); init = est)
    relerr(v) = abs.(v .- exact) ./ exact
    @test all(relerr(vec(var(fold(SimpleVariance())))) .<= N .* kappa .* u)
    C = cov(fold(Covariance()))
    @test all(relerr([C[i, i] for i in axes(C, 1)]) .<= N .* kappa .* u)
end
@testset "assert_partial_fit_state refuses each quantity that cannot describe a sample" begin
    pe = PortfolioOptimisers
    @test isnothing(pe.assert_partial_fit_state(0, [1.0, 2.0]))
    @test isnothing(pe.assert_partial_fit_state(0, [1.0, 2.0], zeros(2)))
    @test isnothing(pe.assert_partial_fit_state(3, [1.0, 2.0], zeros(2, 2)))
    @test_throws DomainError pe.assert_partial_fit_state(-1, [1.0])
    @test_throws IsEmptyError pe.assert_partial_fit_state(1, Float64[])
    @test_throws DimensionMismatch pe.assert_partial_fit_state(1, [1.0, 2.0], zeros(3))
    @test_throws DimensionMismatch pe.assert_partial_fit_state(1, [1.0, 2.0], zeros(2, 3))
    # The O(1) checks leave a value that is not finite to `assert_partial_fit_values`, which
    # the keyword constructor alone runs, because the scan costs as much as a fold (#2197).
    @test isnothing(pe.assert_partial_fit_state(1, [NaN]))
    @test isnothing(pe.assert_partial_fit_state(1, [1.0], [Inf]))
    @test isnothing(pe.assert_partial_fit_values([1.0, 2.0]))
    @test isnothing(pe.assert_partial_fit_values([1.0, 2.0], zeros(2, 2)))
    @test_throws IsNonFiniteError pe.assert_partial_fit_values([NaN])
    @test_throws IsNonFiniteError pe.assert_partial_fit_values([1.0], [Inf])
    @test_throws IsNonFiniteError pe.SimpleExpectedReturnsState(; n = 1, mu = [NaN])
end
@testset "observation_count reads the folded rows, and names a state that has no count" begin
    using Statistics
    pe = PortfolioOptimisers
    rng = StableRNG(1)
    X = randn(rng, 10, 3)
    X[4, 2] = NaN
    # A row that holds a NaN is still a row of the sample, as `size(X, 1)` counts it.
    @test pe.observation_count(partial_fit!(Covariance(), X)) == 10
    @test pe.observation_count(partial_fit!(SimpleVariance(), X)) == 10
    @test pe.observation_count(partial_fit!(SimpleExpectedReturns(), X)) == 10
    @test_throws ArgumentError pe.observation_count(Covariance())
    # The two exponentially weighted covariance states count the rows in `rows`, because
    # `obs_count` counts each asset alone and a reset sets it to zero (#1851).
    @test pe.observation_count(partial_fit!(ExpWeightedCovariance(), X)) == 10
    @test pe.observation_count(partial_fit!(RegimeAdjustedExpWeightedCovariance(), X)) == 10
    act = trues(10, 3)
    act[5:6, 1] .= false
    ew = partial_fit!(ExpWeightedCovariance(), X; amsk = act)
    @test pe.observation_count(ew) == 10
    # A fold of the copy does not count in the original.
    st = copy(ew.cache)
    @test st.rows !== ew.cache.rows
    ew2 = partial_fit!(ExpWeightedCovariance(; cache = st), X)
    @test pe.observation_count(ew2) == 20
    @test pe.observation_count(ew) == 10
    ra = partial_fit!(RegimeAdjustedExpWeightedCovariance(), X)
    @test copy(ra.cache).rows !== ra.cache.rows
    # A state that records no count still meets the named refusal.
    err = try
        pe.observation_count(partial_fit!(ExpWeightedVariance(), X))
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("`ExpWeightedVarianceState` records no count", err.msg)
end
@testset "A folded PortfolioOptimisersCovariance reads the count of its inner state (#1851)" begin
    using Statistics
    pe = PortfolioOptimisers
    X = randn(StableRNG(1), 120, 3)
    dn = MatrixProcessing(; dn = Denoise())
    # The default `mp` repairs alone and reads no count. A denoiser reads `T = size(X, 1)` on
    # the batch route, and the fold reads the same rows.
    for ce in (ExpWeightedCovariance(), RegimeAdjustedExpWeightedCovariance(),
               GeodesicShrinkageCovariance(; ce = ExpWeightedCovariance()),
               GraphicalLassoCovariance(; ce = ExpWeightedCovariance()), ThresholdedCovariance()),
        mp in (MatrixProcessing(), dn)

        pcb = PortfolioOptimisersCovariance(; ce = ce, mp = mp)
        pc = partial_fit!(pcb, X)
        @test pe.observation_count(pc) == 120
        @test cov(pc) ≈ cov(pcb, X)
        @test cor(pc) ≈ cor(pcb, X)
    end
    # A seed window folds the rows that the window kept. The default `mp` reads no count, so
    # the fold equals the batch fit.
    sw = WindowedCovariance(; window = 50, rule = SeedWindow(), ce = Covariance())
    pc = partial_fit!(PortfolioOptimisersCovariance(; ce = sw), X)
    @test pe.observation_count(pc) == 50
    @test cov(pc) ≈ cov(PortfolioOptimisersCovariance(; ce = sw), X)
    @test cor(pc) ≈ cor(PortfolioOptimisersCovariance(; ce = sw), X)
    # `cor` and `std` with no data read the inner estimator too, as `cov` and `var` do.
    @test cor(pc.ce) ≈ cor(sw, X)
    wv = WindowedVariance(; window = 50, rule = SeedWindow())
    @test std(partial_fit!(wv, X)) ≈ std(wv, X)
    # A covariance estimator with no data gives the diagonal of its covariance (#2285).
    @test var(pc.ce) ≈ var(sw, X)
    @test std(pc) ≈ std(PortfolioOptimisersCovariance(; ce = sw), X)
    gc = GeneralCovariance()
    @test var(partial_fit!(gc, X)) ≈ var(gc, X)
    # `GeneralCovariance` folds an inactive cell as a `NaN`, as `Covariance` does.
    amsk = trues(size(X))
    amsk[60:end, 2] .= false
    fg = partial_fit!(gc, permutedims(X); dims = 2, amsk = permutedims(amsk))
    @test isapprox(cov(fg), cov(partial_fit!(Covariance(), X; amsk = amsk)); rtol = 1e-12,
                   nans = true)
    @test isnan(cov(fg)[2, 2]) && isfinite(cov(fg)[1, 3])
    @test_throws DimensionMismatch partial_fit!(gc, X; amsk = amsk[1:5, :])
    pnl = AssetPanel(; amsk = amsk, emsk = amsk)
    rd = ReturnsResult(; nx = ["a", "b", "c"], X = X, pnl = pnl)
    ep = EmpiricalPrior(; ce = gc)
    @test isapprox(prior(partial_fit!(ep, rd)).sigma, prior(ep, rd).sigma; rtol = 1e-10,
                   nans = true)
    pc = partial_fit!(pc, X[1:7, :])
    @test pe.observation_count(pc) == 57
    # The shape route reads no count where no step reads one, and a denoiser refuses a
    # missing count by name.
    @test !pe.matrix_processing_reads_count(MatrixProcessing())
    @test pe.matrix_processing_reads_count(dn)
    sigma = cov(X)
    @test pe.matrix_processing_block!(MatrixProcessing(), copy(sigma), nothing, 3) ≈
          pe.matrix_processing_block!(MatrixProcessing(), copy(sigma), 120, 3)
    @test_throws ArgumentError pe.matrix_processing_block!(dn, copy(sigma), nothing, 3)
end
@testset "A denoiser of a weighted moment reads the effective sample size (#1892)" begin
    using Statistics
    pe = PortfolioOptimisers
    rng = StableRNG(7)
    X = randn(rng, 200, 3) * randn(rng, 3, 25) .* 0.01 .+ randn(rng, 200, 25) .* 0.01
    T, N = size(X)
    dn = MatrixProcessing(; dn = Denoise())
    w = StatsBase.pweights(collect(range(0.2, 1.0; length = T)))
    kish = sum(w)^2 / sum(abs2, w)
    ew = ExpWeightedCovariance(; decay = 0.97)
    # The Kish count of the weights `0.97^(T - t)`. The estimated centring spends one
    # observation, as `variance_count(decay, X, centring)` states.
    lw = [0.97^k for k in 0:(T - 2)]
    Tew = sum(lw)^2 / sum(abs2, lw) + 1
    # The counts. An unweighted estimator keeps `size(X, 1)`.
    @test pe.effective_observation_count(Covariance(), X) === T
    @test pe.effective_observation_count(ew, X) ≈ Tew
    @test pe.effective_observation_count(Covariance(; w = w), X) ≈ kish
    @test pe.effective_observation_count(Covariance(; ce = GeneralCovariance(; w = w)), X) ≈
          kish
    @test pe.effective_observation_count(Covariance(; w = StatsBase.fweights(fill(2, T))),
                                         X) == 2T
    @test pe.effective_observation_count(DistanceCovariance(; w = w), X) ≈ kish
    @test pe.effective_observation_count(RegimeAdjustedExpWeightedCovariance(;
                                                                             decay = 0.97),
                                         X) ≈ Tew
    # A separate correlation decay reads the pre-centred law of the correlation.
    lc = [0.99^k for k in 0:(T - 1)]
    @test pe.effective_observation_count(RegimeAdjustedExpWeightedCovariance(; decay = 0.97,
                                                                             cor_decay = 0.99),
                                         X) ≈ sum(lc)^2 / sum(abs2, lc)
    wc = WindowedCovariance(; ce = ew, window = 50)
    @test pe.effective_observation_count(wc, X) ≈
          pe.effective_observation_count(ew, X[151:end, :])
    for ce in
        (PortfolioOptimisersCovariance(; ce = PortfolioOptimisersCovariance(; ce = ew)),
         CorrelationCovariance(; ce = ew), GeodesicShrinkageCovariance(; ce = ew),
         ThresholdedCovariance(; ce = ew), GraphicalLassoCovariance(; ce = ew),
         ImpliedVolatility(; ce = ew, ppy = 252))
        @test pe.effective_observation_count(ce, X) ≈ Tew
    end
    # The batch route denoises at the ratio of the count, and a weighted moment moves.
    S = Matrix(cov(ew, X))
    ref = pe.denoise!(Denoise(), pe.posdef!(PositiveDefinite(), copy(S)), Tew / N)
    pc = PortfolioOptimisersCovariance(; ce = ew, mp = dn)
    @test cov(pc, X) ≈ ref
    @test !isapprox(cov(pc, X),
                    pe.denoise!(Denoise(), pe.posdef!(PositiveDefinite(), copy(S)), T / N))
    @test cor(pc, X) ≈
          pe.denoise!(Denoise(), pe.posdef!(PositiveDefinite(), Matrix(cor(ew, X))),
                      Tew / N)
    @test cov(pc, X, nothing) ≈ ref
    # The fold reads the same count as the batch route.
    for ce in (ew, RegimeAdjustedExpWeightedCovariance(; decay = 0.97, cor_decay = 0.99),
               WindowedCovariance(; ce = ew, window = 50, rule = SeedWindow()),
               pe.update_online_estimator(Online(wc)))
        pcb = PortfolioOptimisersCovariance(; ce = ce, mp = dn)
        pcf = partial_fit!(pcb, X)
        @test pe.effective_observation_count(pcf) ≈ pe.processing_observation_count(pcb, X)
        @test cov(pcf) ≈ cov(pcb, X)
        @test cor(pcf) ≈ cor(pcb, X)
    end
    # A weighted cokurtosis and a weighted coskewness denoise at the count of their weights.
    X6 = X[:, 1:6]
    Y = X6 .- mean(X6, w; dims = 1)
    o = transpose(ones(6))
    z = kron(o, Y) .* kron(Y, o)
    kt = transpose(w .* z) * z / sum(w)
    @test cokurtosis(Cokurtosis(; w = w, mp = dn), X6) ≈
          pe.denoise!(Denoise(), pe.posdef!(PositiveDefinite(), kt), kish / 6)
    cs, V = coskewness(Coskewness(; w = w, mp = dn), X6)
    @test V ≈ pe.negative_spectral_coskewness(cs, X6, dn, kish)
    # A matrix processing estimator of the caller states only the sample form, so it gets `X`.
    sigma = cov(X)
    @test pe.sample_matrix_processing!(nothing, copy(sigma), X, kish) == sigma
    @test pe.matrix_processing_block!(dn, copy(sigma), X) ≈
          matrix_processing!(dn, copy(sigma), X)
    @test pe.matrix_processing_block!(dn, copy(sigma), X, kish) ≈
          pe.matrix_processing_block!(dn, copy(sigma), kish, N)
end
# Stand-ins for a member of each family that states no method of its own (#1893).
struct NoCountRule1893 <: PortfolioOptimisers.AbstractObservationCountAlgorithm end
struct PlainCoskewness1893 <: PortfolioOptimisers.AbstractCoskewnessEstimator end
struct PlainCokurtosis1893 <: PortfolioOptimisers.AbstractCokurtosisEstimator end
@testset "A Gerber IQ count rule, and the count of each moment of a prior (#1893)" begin
    using Statistics
    pe = PortfolioOptimisers
    rng = StableRNG(1893)
    X = randn(rng, 240, 3) * randn(rng, 3, 8) .* 0.01 .+ randn(rng, 240, 8) .* 0.01
    F = randn(rng, 240, 3) .* 0.01
    T, N = size(X)
    dn = MatrixProcessing(; dn = Denoise())
    wv = StatsBase.pweights(collect(range(0.2, 1.0; length = T)))
    kish = sum(wv)^2 / sum(abs2, wv)
    @testset "Case 1: the count rule of a Gerber IQ covariance" begin
        @test pe.weight_observation_count(KishObservationCount(), [1.0, 1.0, 0.0]) == 2.0
        @test_throws ArgumentError pe.weight_observation_count(NoCountRule1893(), [1.0])
        # Equation 5 of the source, with the default delay and rate of the library.
        e, y = round(Int, T - T / N), log(2) / N
        wd = [exp(-y * max(0, T - k - e)) for k in 1:T]
        Tk = sum(wd)^2 / sum(abs2, wd)
        g0 = GerberIQCovariance()
        g1 = GerberIQCovariance(; oc = KishObservationCount())
        @test pe.effective_observation_count(g0, X) === T
        @test pe.effective_observation_count(g1, X) ≈ Tk
        @test Tk < T
        # The rule changes the count alone, and not the matrix.
        @test cov(g1, X) == cov(g0, X)
        # A rule in the delay reads the centred returns, as the fit does.
        g2 = GerberIQCovariance(; decay = ExpGerberIQDecay(; e = Xc -> 100),
                                oc = KishObservationCount())
        w2 = [exp(-y * max(0, T - k - 100)) for k in 1:T]
        @test pe.effective_observation_count(g2, X) ≈ sum(w2)^2 / sum(abs2, w2)
        # The denoiser of the wrapper reads the count of the rule. A spectral denoiser reads
        # `T / N` only through the eigenvalues above its threshold, so the decay is strong
        # enough here to move the count from 240 to about 40.
        g3 = GerberIQCovariance(; decay = ExpGerberIQDecay(; e = 0, y = 0.05),
                                oc = KishObservationCount())
        T3 = pe.effective_observation_count(g3, X)
        @test T3 ≈ pe.exp_weighted_kish_count(exp(-0.05), T)
        pc = PortfolioOptimisersCovariance(; ce = g3, mp = dn)
        S = Matrix(cov(g3, X))
        @test cov(pc, X) ≈
              pe.denoise!(Denoise(), pe.posdef!(PositiveDefinite(), copy(S)), T3 / N)
        @test cov(pc, X) !=
              pe.denoise!(Denoise(), pe.posdef!(PositiveDefinite(), copy(S)), T / N)
    end
    ew = PortfolioOptimisersCovariance(; ce = ExpWeightedCovariance(; decay = 0.97))
    em = ExpWeightedExpectedReturns(; decay = 0.98)
    Ts = pe.effective_observation_count(ew, X)
    Tm = pe.effective_observation_count(em, X)
    @testset "Each moment estimator states its own count" begin
        @test Tm ≈ pe.exp_weighted_kish_count(0.98, T)
        @test pe.effective_observation_count(VarianceExpectedReturns(), X) === T
        @test pe.effective_observation_count(SimpleExpectedReturns(; w = wv), X) ≈ kish
        @test pe.effective_observation_count(MedianExpectedReturns(; w = wv), X) ≈ kish
        @test pe.effective_observation_count(ExcessExpectedReturns(; me = em, rf = 0.0),
                                             X) == Tm
        @test pe.effective_observation_count(ShrunkExpectedReturns(; me = em), X) == Tm
        @test pe.effective_observation_count(EquilibriumExpectedReturns(; ce = ew), X) == Ts
        # A mean read off a covariance is worth the count of that covariance (R16 of #1817).
        @test pe.effective_observation_count(VarianceExpectedReturns(; ce = ew), X) == Ts
        @test pe.effective_observation_count(StandardDeviationExpectedReturns(; ce = ew),
                                             X) == Ts
        @test pe.effective_observation_count(StandardDeviationExpectedReturns(), X) === T
        # Each forward takes the keywords of the fit (#1915).
        @test pe.effective_observation_count(VarianceExpectedReturns(; ce = ew), X;
                                             amsk = nothing) == Ts
        @test pe.effective_observation_count(StandardDeviationExpectedReturns(; ce = ew), X;
                                             amsk = nothing) == Ts
        @test pe.effective_observation_count(WindowedExpectedReturns(; me = em,
                                                                     window = 50), X) ≈
              pe.exp_weighted_kish_count(0.98, 50)
        @test pe.effective_observation_count(Coskewness(; w = wv), X) ≈ kish
        @test pe.effective_observation_count(Cokurtosis(; w = wv), X) ≈ kish
        @test pe.effective_observation_count(WindowedCoskewness(; window = 50), X) == 50
        @test pe.effective_observation_count(WindowedCokurtosis(; window = 50), X) == 50
        @test pe.effective_observation_count(PlainCoskewness1893(), X) === T
        @test pe.effective_observation_count(PlainCokurtosis1893(), X) === T
        @test pe.high_order_observation_count(nothing, nothing, X) === T
    end
    @testset "A prior states the count of each moment in `eoc`" begin
        pr = prior(EmpiricalPrior(; me = em, ce = ew), X)
        @test pr.eoc == (Tm, Ts)
        @test isnothing(pr.ens)
        @test pe.moment_observation_count(pr, 1) == Tm
        # The number of rows takes the type of a stated count (#2872).
        @test pe.moment_observation_count(prior(EmpiricalPrior(), X), 2) === float(T)
        @test pe.port_opt_view(pr, 1:3).eoc == pr.eoc
        @test_throws DomainError LowOrderPrior(; X = X, mu = pr.mu, sigma = pr.sigma,
                                               eoc = (0.0, nothing))
        # The type of `eoc` does not depend on which count is `nothing`. A stated and an
        # unstated count give one type, so the batch prior infers a result with no free type
        # parameter (#2186). The counts take the element type of the moments (#2697).
        p1 = LowOrderPrior(; X = X, mu = pr.mu, sigma = pr.sigma, eoc = (Tm, nothing))
        p2 = LowOrderPrior(; X = X, mu = pr.mu, sigma = pr.sigma)
        @test typeof(p1) === typeof(p2)
        @test p1.eoc == (Tm, nothing)
        p3 = LowOrderPrior(; X = X, mu = pr.mu, sigma = pr.sigma, eoc = (40, nothing))
        @test typeof(p3) === typeof(p2)
        @test p3.eoc[1] === 40.0
        # The marks of a Shared Series gap do not decide the type either, and a vector of
        # `Bool` is stored as a `BitVector`.
        g = vcat([true], fill(false, size(X, 1)))
        p4 = LowOrderPrior(; X = X, mu = pr.mu, sigma = pr.sigma, ss_gaps = g)
        @test typeof(p4) === typeof(p2)
        @test p4.ss_gaps isa BitVector
        @test p4.ss_gaps == g
        # A prior over `Float32` moments states its counts as `Float32`.
        p5 = LowOrderPrior(; X = Float32.(X), mu = Float32.(pr.mu),
                           sigma = Float32.(pr.sigma), eoc = (Tm, 40))
        @test p5.eoc isa Tuple{Float32, Float32}
        rt = only(Base.return_types(prior, (typeof(EmpiricalPrior()), typeof(X))))
        @test all(isconcretetype, Base.uniontypes(rt))
        # A high order prior states the counts of its two co-moments, and reads the four.
        hpe = HighOrderPriorEstimator(; pe = EmpiricalPrior(; me = em, ce = ew),
                                      kte = Cokurtosis(; w = wv),
                                      ske = Coskewness(; w = wv))
        hop = prior(hpe, X)
        @test getfield(hop, :eoc)[1] ≈ kish
        @test getfield(hop, :eoc)[2] ≈ kish
        @test fieldtype(typeof(hop), :eoc) === fieldtype(typeof(pr), :eoc)
        @test !isconcretetype(fieldtype(typeof(hop), :eoc))
        @test hop.eoc[1:2] == (Tm, Ts)
        @test pe.moment_observation_count(hop, 4) ≈ kish
        @test pe.port_opt_view(hop, 1:3).eoc == hop.eoc
        @test pe.reconstruct_prior(hop, (;)).eoc == hop.eoc
        # The weights bind the counts, because a pooling prior refits its moments under them.
        @test_throws PortfolioOptimisers.ConflictingArgumentError pe.forward_prior(pr;
                                                                                   w = wv)
        @test pe.forward_prior(prior(EmpiricalPrior(), X); w = wv).w == wv
        @test pe.field_states_nothing((nothing, nothing))
        @test !pe.field_states_nothing((nothing, 1.0))
        # A rule with no weights prices the smaller count.
        @test pe.effective_sample_size(pr, nothing) == min(Tm, Ts)
    end
    @testset "A matrix that a prior assembles is denoised at the count of its moments" begin
        # The factor lift reads the count of the factor covariance.
        prf = prior(FactorPrior(; pe = EmpiricalPrior(; ce = ew), mp = dn, rsd = false), X,
                    F)
        M = prf.rr.M
        Tf = pe.effective_observation_count(ew, F)
        @test prf.eoc == (nothing, Tf)
        @test prf.sigma ≈
              pe.sample_matrix_processing!(dn, M * prf.f_pr.sigma * transpose(M), prf.X, Tf)
        # The default `tau` of Black-Litterman is one over the count of the prior mean.
        sets = UniverseSets(; dict = Dict("nx" => ["A$i" for i in 1:N]))
        views = LinearConstraintEstimator(; val = "A1 == 0.002")
        blm = BlackLittermanPrior(; pe = EmpiricalPrior(; me = em), sets = sets,
                                  views = views)
        blt = BlackLittermanPrior(; pe = EmpiricalPrior(; me = em), sets = sets,
                                  views = views, tau = inv(Tm))
        @test prior(blm, X).mu ≈ prior(blt, X).mu
        # The systematic block of a cross-sectional lift reads the count that it is given.
        S = cov(X)
        @test pe.systematic_processing!(SystematicRepair(), dn, copy(S), X, kish) ≈
              pe.sample_matrix_processing!(dn, copy(S), X, kish)
        # The factor cokurtosis is lifted and denoised at the count of its estimator.
        kte = Cokurtosis(; w = wv, mp = dn)
        hf = prior(HighOrderFactorPriorEstimator(; pe = FactorPrior(; rsd = false),
                                                 kte = kte, ske = nothing, rsd = false), X,
                   F)
        kM = kron(hf.rr.M, hf.rr.M)
        @test getfield(hf, :eoc)[2] ≈ kish
        @test hf.kt ≈
              pe.sample_matrix_processing!(dn, kM * hf.f_pr.kt * transpose(kM), hf.X, kish)
    end
    @testset "A shrunk mean shrinks by the count of its mean (R16 of #1817)" begin
        # Frequency weights `f` on `X` are the unweighted fit on `X` with row `t` repeated
        # `f[t]` times, so the shrunk mean of the two must agree. Before the fix, the weighted
        # fit read `T = size(X, 1)` in place of `sum(f)`, and each of the four missed.
        f = rand(StableRNG(4), 1:3, T)
        fw = StatsBase.fweights(f)
        Xe = reduce(vcat, [repeat(X[t:t, :], f[t]) for t in 1:T])
        for alg in (JamesStein(), JamesStein(; target = MeanSquaredError()), BayesStein(),
                    BodnarOkhrinParolya())
            wme = ShrunkExpectedReturns(; me = SimpleExpectedReturns(; w = fw),
                                        ce = Covariance(; w = fw), shr = alg)
            ume = ShrunkExpectedReturns(; shr = alg)
            @test mean(wme, X) ≈ mean(ume, Xe) rtol = 1e-12
            @test vec(mean(wme, Matrix(transpose(X)); dims = 2)) ≈ vec(mean(wme, X)) rtol = 1e-14
        end
    end
end
# A stand-in prior that counts its batch fits, so a test can see how often a mean fits it.
struct CountingPrior1913 <: PortfolioOptimisers.AbstractLowOrderPriorEstimator
    pe::Any
    n::Base.RefValue{Int}
end
function PortfolioOptimisers.prior(pe::CountingPrior1913, X::PortfolioOptimisers.MatNum,
                                   F = nothing, pnl = nothing; kwargs...)
    pe.n[] += 1
    return prior(pe.pe, X, F, pnl; kwargs...)
end
PortfolioOptimisers.needs_factor_returns(::CountingPrior1913) = false
@testset "A mean that a prior fits states the count of the prior (#1913)" begin
    pe = PortfolioOptimisers
    rng = StableRNG(1913)
    X = randn(rng, 200, 4) .* 0.01
    T = size(X, 1)
    em = ExpWeightedExpectedReturns(; decay = 0.98)
    Tm = pe.effective_observation_count(em, X)
    inner = EmpiricalPrior(; me = em)
    me = PriorExpectedReturns(; pe = inner)
    @testset "The verb reads entry 1 of the eoc of the prior" begin
        @test Tm < T
        @test pe.effective_observation_count(me, X) ≈ Tm
        @test pe.effective_observation_count(ShrunkExpectedReturns(; me = me), X) ≈ Tm
        # The number of rows takes the type of a stated count (#2872).
        @test pe.effective_observation_count(PriorExpectedReturns(), X) === float(T)
        # The fold keeps every row it read, so the form with no data counts all of them.
        f = partial_fit!(partial_fit!(me, X[1:150, :]), X[151:end, :])
        @test pe.effective_observation_count(f) ≈ Tm
        @test pe.mean_with_count(f)[2] ≈ Tm
        @test pe.mean_with_count(f)[1] ≈ vec(mean(f))
    end
    @testset "An EmpiricalPrior states the count, and fits the inner prior once" begin
        @test pe.mean_with_count(em, X, nothing) == (vec(mean(em, X)), nothing)
        pr = prior(EmpiricalPrior(; me = me), X)
        @test pr.eoc[1] ≈ Tm
        @test isnothing(pr.eoc[2])
        @test pr.mu ≈ prior(inner, X).mu
        @test prior(EmpiricalPrior(; me = me, horizon = 2), X).eoc[1] ≈ Tm
        @test prior(EmpiricalPrior(; me = me, max_scenarios = 50), X).eoc == (Tm, T)
        @test prior(EmpiricalPrior(; me = PriorExpectedReturns()), X).eoc ==
              (nothing, nothing)
        # A pooling prior knows its count only after the fit: the Kish count of its weights.
        ep = EntropyPoolingPrior(;
                                 sets = UniverseSets(;
                                                     dict = Dict("nx" =>
                                                                     ["A", "B", "C", "D"])),
                                 mu_views = LinearConstraintEstimator(; val = "A == 0.002"))
        w = prior(ep, X).w
        kish = sum(w)^2 / sum(abs2, w)
        @test kish < T
        @test prior(EmpiricalPrior(; me = PriorExpectedReturns(; pe = ep)), X).eoc[1] ≈ kish
        n = Ref(0)
        cp = PriorExpectedReturns(; pe = CountingPrior1913(inner, n))
        @test prior(EmpiricalPrior(; me = cp), X).eoc[1] ≈ Tm
        @test n[] == 1
        # The carry route refits the mean from its buffer, and reads the count of that fit.
        fe = partial_fit!(partial_fit!(EmpiricalPrior(; me = cp), X[1:150, :]),
                          X[151:end, :])
        n[] = 0
        @test prior(fe).eoc[1] ≈ Tm
        @test n[] == 1
    end
end
# Weights with a half-life that the keywords of the fit set, so a count that drops the keywords
# reads other weights than the fit (#1915).
struct KeywordWeights1915 <: PortfolioOptimisers.AbstractDynamicWeights end
function PortfolioOptimisers.get_observation_weights(::KeywordWeights1915,
                                                     X::PortfolioOptimisers.MatNum;
                                                     dims::Int = 1, hl = 40, kwargs...)
    n = size(X, dims)
    return StatsBase.pweights([2.0^((t - n) / hl) for t in 1:n])
end
@testset "The count reads the keywords of the fit (#1915)" begin
    using Statistics
    pe = PortfolioOptimisers
    X = (randn(StableRNG(41), 150, 6) .+ 0.3 .* randn(StableRNG(42), 150)) .* 0.01
    T, N = size(X)
    m = fill(0.003, 1, N)
    dn = MatrixProcessing(; dn = Denoise())
    denoised(S, Te) = pe.denoise!(Denoise(), pe.posdef!(PositiveDefinite(), copy(S)),
                                  Te / N)
    @testset "A Gerber IQ count centres the returns on the mean of the caller" begin
        rule = Xc -> clamp(round(Int, 1e4 * abs(Xc[1, 1])), 0, 140)
        g = GerberIQCovariance(; decay = ExpGerberIQDecay(; e = rule),
                               oc = KishObservationCount())
        y = log(2) / N
        function kish(e)
            w = [exp(-y * max(0, T - k - e)) for k in 1:T]
            return sum(w)^2 / sum(abs2, w)
        end
        # The two centres give two delays, so a count on the wrong centre is another count.
        @test rule(X .- mean(X; dims = 1)) == 55
        @test rule(X .- m) == 93
        @test pe.effective_observation_count(g, X) ≈ kish(55)
        @test pe.effective_observation_count(g, X; mean = m) ≈ kish(93)
        pc = PortfolioOptimisersCovariance(; ce = g, mp = dn)
        @test pe.processing_observation_count(pc, X; mean = m) ≈ kish(93)
        S = Matrix(cov(g, X; mean = m))
        @test cov(pc, X; mean = m) ≈ denoised(S, kish(93))
        @test !(cov(pc, X; mean = m) ≈ denoised(S, kish(55)))
        R = Matrix(cor(g, X; mean = m))
        @test cor(pc, X; mean = m) ≈ denoised(R, kish(93))
        @test !(cor(pc, X; mean = m) ≈ denoised(R, kish(55)))
    end
    @testset "A count resolves the weights with the keywords of the fit" begin
        kw = KeywordWeights1915()
        function wcount(Y, hl)
            w = pe.get_observation_weights(kw, Y; hl = hl)
            return sum(w)^2 / sum(abs2, w)
        end
        @test !(wcount(X, 20) ≈ wcount(X, 40))
        for est in (Covariance(; w = kw), Covariance(; ce = GeneralCovariance(; w = kw)),
                    SimpleExpectedReturns(; w = kw), Coskewness(; w = kw), Cokurtosis(; w = kw),
                    PortfolioOptimisersCovariance(; ce = Covariance(; w = kw)))
            @test pe.effective_observation_count(est, X) ≈ wcount(X, 40)
            @test pe.effective_observation_count(est, X; hl = 20) ≈ wcount(X, 20)
        end
        # The fit takes `mean` and `amsk` by name, and the weights read the others.
        @test pe.effective_observation_count(Covariance(; w = kw), X; mean = m,
                                             amsk = trues(T, N), hl = 20) ≈ wcount(X, 20)
        # A window resolves its weights over the rows that it keeps, with the keywords.
        for est in (WindowedCovariance(; ce = Covariance(), w = kw, window = 100),
                    WindowedExpectedReturns(; me = SimpleExpectedReturns(), w = kw, window = 100),
                    WindowedCoskewness(; ske = Coskewness(), w = kw, window = 100),
                    WindowedCokurtosis(; kte = Cokurtosis(), w = kw, window = 100))
            @test pe.effective_observation_count(est, X; mean = m, hl = 20) ≈
                  wcount(X[51:end, :], 20)
        end
        # The denoiser of the wrapper reads the count of the weights that the fit reads.
        cw = Covariance(; w = kw)
        pc = PortfolioOptimisersCovariance(; ce = cw, mp = dn)
        S = Matrix(cov(cw, X; hl = 20))
        @test S ≈ cov(Covariance(; w = pe.get_observation_weights(kw, X; hl = 20)), X)
        @test cov(pc, X; hl = 20) ≈ denoised(S, wcount(X, 20))
        @test cov(pc, X; amsk = trues(T, N), hl = 20) ≈ denoised(S, wcount(X, 20))
        # A prior gives its keywords to the fits of its moments, and so to their counts.
        ep = EmpiricalPrior(; me = SimpleExpectedReturns(; w = kw),
                            ce = Covariance(; w = kw))
        @test all(prior(ep, X).eoc .≈ wcount(X, 40))
        @test all(prior(ep, X; hl = 20).eoc .≈ wcount(X, 20))
        me = PriorExpectedReturns(; pe = ep)
        @test pe.effective_observation_count(me, X; hl = 20) ≈ wcount(X, 20)
        hpe = HighOrderPriorEstimator(; pe = EmpiricalPrior(), kte = Cokurtosis(; w = kw),
                                      ske = Coskewness(; w = kw))
        @test all(getfield(prior(hpe, X; hl = 20), :eoc)[1:2] .≈ wcount(X, 20))
    end
    @testset "A fold reads its count with the keywords of the read" begin
        rule = Xc -> clamp(round(Int, 1e4 * abs(Xc[1, 1])), 0, 140)
        g = GerberIQCovariance(; decay = ExpGerberIQDecay(; e = rule),
                               oc = KishObservationCount())
        pc = PortfolioOptimisersCovariance(; ce = g, mp = dn)
        Tm = pe.effective_observation_count(g, X; mean = m)
        @test !(Tm ≈ pe.effective_observation_count(g, X))
        # The wrapper holds the buffer, and the read refits over it.
        fb = partial_fit!(pe.update_online_estimator(Online(pc)), X)
        @test isa(pe.partial_fit_cache(fb), pe.SampleBufferState)
        @test pe.effective_observation_count(fb; mean = m) ≈ Tm
        @test cov(fb; mean = m) ≈ cov(pc, X; mean = m)
        # The wrapper holds no state, and folds through the buffer of `ce.ce`.
        pcn = PortfolioOptimisersCovariance(; ce = pe.update_online_estimator(Online(g)),
                                            mp = dn)
        fn = partial_fit!(pcn, X)
        @test pe.effective_observation_count(fn; mean = m) ≈ Tm
        @test cov(fn; mean = m) ≈ cov(pc, X; mean = m)
        @test cor(fn; mean = m) ≈ cor(pc, X; mean = m)
        @test cov(fn) ≈ cov(pc, X)
    end
end
@testset "A rolling window has no fold, and a seed window folds" begin
    pe = PortfolioOptimisers
    rng = StableRNG(2)
    X = randn(rng, 12, 2)
    @test_throws ArgumentError partial_fit!(WindowedVariance(; window = 5,
                                                             rule = RollingWindow()), X)
    sw = partial_fit!(WindowedVariance(; window = 5, rule = SeedWindow()), X)
    @test sw isa WindowedVariance
    # The declaration of each windowed type sets the inner estimator as the first field.
    @test isnothing(pe.obs_weights_view(getfield(sw, 1).cache, 1:3))
end
