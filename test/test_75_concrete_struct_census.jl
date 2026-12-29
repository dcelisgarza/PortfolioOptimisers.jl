#=
`code_health/CodeHealth.jl` holds the one parser every census reads the source text with. The load
sits OUTSIDE the `@testset` on purpose: `include` defines methods, and a method defined inside one
top-level statement is not visible to a call in that same statement. The module wrapper keeps that
module's own names out of the worker module. `test_70_trivial_unit_census.jl` loads it the same way.
=#
module ConcreteStructCensusHealth
include(joinpath(@__DIR__, "..", "code_health", "CodeHealth.jl"))
end

@testset "Concrete struct census: a struct takes its type parameters from @concrete and its bounds from its constructors (#1359)" begin
    using PortfolioOptimisers, Test

    #=
    Issue #1359. `.github/instructions/julia-source-code.instructions.md` § *Type Definitions*
    states that a struct uses `@concrete`, and § *Constructor Pattern* states that the inner
    constructor holds the type bounds. Eighty structs did not follow the rule. Each declared its
    type parameters by hand, `struct Foo{T1 <: Real, T2 <: EntropicProjection}`, and most of
    them bound each parameter in the header. A bound in the header is a bound that every
    signature which names the type must satisfy, and inference can fail or take very long on
    it. The online portfolio selection family carried most of them.

    The census reads two shapes from the parsed source:

    1. a struct outside `@concrete` whose header declares type parameters, and
    2. a field line of a `@concrete` struct that uses the bounded form `field <: T`, which
       gives the generated type parameter a bound in the header.

    A flagged name is kept only by an entry below, with its reason. An entry whose name is no
    longer flagged is stale and fails, so each list can only shrink.
    =#
    CH = ConcreteStructCensusHealth.CodeHealth
    PO = PortfolioOptimisers
    root = normpath(joinpath(@__DIR__, ".."))

    #=
    A struct that cannot be written with `@concrete`. The macro gives each untyped field its
    own parameter, so it cannot pass a parameter to a parametric supertype, and it cannot let
    two fields share one parameter. Such a struct can bound its parameters in the header when
    the bound is better to have than not (#2432). An `AbstractArray{T}` bounds its parent
    `A <: AbstractArray{T}`, so no instance can state an element type that its parent does not
    hold. A bound is not better to have when it costs inference or compilation, as the
    parameters of the old `ClusterNode{tid, tl, tr, td, tcnt}` did: each held the type of a
    child, so each new dendrogram was a new type.
    =#
    hand_allowed = Dict(:ScopedConfiguration => "a `mutable` holder whose `@atomic` default and whose `ScopedValue{Union{Nothing, T}}` share one parameter",
                        :RepeatedObservations => "an `AbstractArray{T, N}`, whose supertype reads the element type and the rank",
                        :MarkedRelatives => "an `AbstractVector{T}`, whose supertype reads the element type, as `RepeatedObservations`",
                        :UniverseMatrix => "an `AbstractMatrix{T}`, whose supertype reads the element type",
                        :MinimumSquaredDistance => "the parameter is the one of its supertype `AbstractSquaredOrderedWeightsArrayAlgorithm{T}`",
                        :MinimumSumSquares => "the parameter is the one of its supertype `AbstractSquaredOrderedWeightsArrayAlgorithm{T}`",
                        :CountOf => "#2013: the positional form is the main form of the type, and `@concrete` appends a generic positional constructor that skips the check of the inner one, so `CountOf(5.0)` would hold a count that is not an `Integer`. The inner constructor is the only one, and it holds the bound",
                        :FractionOf => "#2013: as `CountOf`, so `FractionOf(0.5 + 0im)` is a `MethodError` and not a fraction",
                        :PerCandidate => "#2002: as `CountOf`, the positional form `PerCandidate(sca)` is the main form, so `PerCandidate(1.0)` is a `MethodError` and not a reduction of the measures",
                        :ClusterNode => "`left` and `right` hold a `ClusterNode{T, H}` of the parameters of the node itself. With `@concrete`, the type would hold the shape of the subtree, and each new dendrogram would compile again")
    #=
    ADR 0049 bounds the similarity of the first three fields in the header on purpose. `@concrete`
    also writes a generic positional constructor, and a bound in the header is what makes that
    constructor refuse a similarity that can go negative, so every construction route refuses
    one. The fourth entry uses the same mechanism for a Result: it has no keyword constructor, so
    only the header bound refuses a value of the wrong type on the positional route.

    A Result of an optimisation forwards each property that is not its own field to its core,
    `jr` or `hr` (#2528). `optimise` returns a Union, because a window with no covered asset
    fails. Inference widens that Union when its members have free parameters, and then it no
    longer knows the type of the core. A read such as `res.retcode` then reaches `getfield`, and
    JET reports a missing field. The bound keeps the type of the core in the widened Union. The
    inner constructor already refuses any other core, so the bound refuses no value that it
    accepts.
    =#
    core_reason = "#2528: the bound keeps the type of the core, to which every other property forwards, in a Union that inference widens"
    bounded_allowed = Dict(:MeanRiskResult => core_reason,
                           :FactorRiskContributionResult => core_reason,
                           :NearOptimalCentringResult => core_reason,
                           :RiskBudgetingResult => core_reason,
                           :RelaxedRiskBudgetingResult => core_reason,
                           :HierarchicalRiskParityResult => core_reason,
                           :HierarchicalEqualRiskContributionResult => core_reason,
                           :NetworkEstimator => "ADR 0049: `graph <: Tree_SimMat` refuses a similarity that can go negative on every construction route",
                           :LoGo => "ADR 0049: `sim <: AbstractNonNegativeSimilarityMatrixAlgorithm` refuses a similarity that can go negative on every construction route",
                           :DBHT => "ADR 0049: `sim <: AbstractNonNegativeSimilarityMatrixAlgorithm` refuses a similarity that can go negative on every construction route",
                           :CovarianceForecastEvaluationResult => "#1704: the Result has no keyword constructor, so `x_src <: AbstractReturnsSource` is the one check that refuses a positional `Bool` in the place of the source; test_24e asserts the refusal")

    files = String[]
    for d in ("src", "ext"), (r, _, fs) in walkdir(joinpath(root, d)), f in fs
        endswith(f, ".jl") && push!(files, joinpath(r, f))
    end
    sort!(files)

    function struct_head(s)
        h = s.args[2]
        if h isa Expr && h.head === :(<:)
            h = h.args[1]
        end
        return h isa Expr && h.head === :curly ? (h.args[1], true) : (h, false)
    end

    hand = Dict{Symbol, String}()
    bounded = Dict{Symbol, String}()
    n_concrete = 0
    for f in files
        rel = relpath(f, root)
        CH.walk_ast(CH.parse_file(f; root)) do ex
            if ex.head === :macrocall && ex.args[1] === Symbol("@concrete")
                s = ex.args[end]
                if s isa Expr && s.head === :struct
                    n_concrete += 1
                    name, _ = struct_head(s)
                    for line in s.args[3].args
                        if line isa Expr && line.head === :(<:)
                            bounded[name] = "$rel: $(line)"
                        end
                    end
                end
                return CH.PRUNE
            elseif ex.head === :struct
                name, has_params = struct_head(ex)
                if has_params
                    hand[name] = rel
                end
            end
        end
    end

    # A census that parses nothing passes on an empty set. 582 structs used `@concrete` when
    # the census was written.
    @test n_concrete >= 550

    # A new entry here is a struct that declares its own parameters. Write it with `@concrete`,
    # and bind its arguments in its inner constructor.
    @test sort!([string(n, " (", hand[n], ")")
                 for n in setdiff(keys(hand), keys(hand_allowed))]) == String[]
    @test sort!(collect(setdiff(keys(hand_allowed), keys(hand)))) == Symbol[]

    # A new entry here is a `@concrete` field bounded in the header. Drop the bound, and bind the
    # argument in the inner constructor.
    @test sort!([bounded[n] for n in setdiff(keys(bounded), keys(bounded_allowed))]) ==
          String[]
    @test sort!(collect(setdiff(keys(bounded_allowed), keys(bounded)))) == Symbol[]

    # An array on the hand-written list ties its parent to the element type of its supertype,
    # so the type cannot state an element type that the parent does not hold (#2432).
    @test_throws TypeError PO.RepeatedObservations{Int, 2, Vector{Float64}}
    @test_throws TypeError PO.UniverseMatrix{Int, Matrix{Float64}, Vector{Int}}
end
