#=
`code_health/CodeHealth.jl` holds the one parser that every census reads the source text with. The
load sits OUTSIDE the `@testset` on purpose: `include` defines methods, and a method defined inside
one top-level statement is not visible to a call in that same statement. The module wrapper keeps
that module's own names out of the worker module. `test_86_dead_abstract_type_census.jl` loads it
the same way.
=#
module TypeNameCensusHealth
include(joinpath(@__DIR__, "..", "code_health", "CodeHealth.jl"))
end

@testset "Type name census: a type name spells its words in full (#2769)" begin
    using PortfolioOptimisers, Test

    #=
    `.github/instructions/julia-source-code.instructions.md` § *A type name is spelled in full
    words* owns the rule, and #2769 renamed the 84 names that broke it. This census stops a new
    one.

    THE POPULATION. Every struct and abstract type that a file under `src/` or `ext/` declares,
    and every exported function whose name starts with a capital letter, such as the preset
    `ExpWeightedMomentum`. A function or a `const` of `src/23_Aliases.jl` is out of the
    population, because an alias is the one place where an acronym of the glossary names a type
    (ADR 0086). A `const` that names a `Union` is out of it too: the aliases of
    `src/01_Base/08_TypeAliases.jl`, such as `VecNum`, follow their own short form.

    THE WORDS. A name splits at each `_` and at each capital letter that starts a word, so
    `ExpWeightedMean` is `Exp`, `Weighted`, `Mean`, and `AbstractGerberIQEpsilonEstimator` is `Gerber`,
    `IQ`, `Epsilon`, `Estimator`. A name fails when one of its words is in `SHORT_FORMS`, the
    short forms that #2769 removed and the common ones of the same kind.

    THE KEEP LIST. The maintainer ruled that the published name of a method keeps its form (class
    B of #2769), and so does a name of the literature or of the mathematics (class C). Most of
    them hold no word of `SHORT_FORMS`: `MMCovariance`, `PCA`, `KFold`, `GerberIQCovariance`.
    The names below hold one, and each entry gives its reason. An entry that the census no
    longer flags is stale and fails, so the list can only shrink on its own.
    =#
    CH = TypeNameCensusHealth.CodeHealth
    PO = PortfolioOptimisers
    root = normpath(joinpath(@__DIR__, ".."))

    SHORT_FORMS = Set(split("""
        Abs Alg Algo Approx Arr Avg Buf Calc Cfg Clust Config Corr Cov Ctx Cvar Dens Desc Diag
        Dist Dof EW Eps Est Evar Expr Fn Func Glob Hi IC Idio Idx Ineq Info Init Iter Len Lin Lo
        Loc MCD Mat Max Mgr Min Mod Nb Neg Num Obs Opt Param Params Pct Pos Posdef Pr Prob Proc
        Prod Quad Rd Rel Res Ret Rk Rlvar Sd Seq Sim Spec Sq Stat Stats Std Tmp Tol Var Vec Wt
        Wts"""))

    #! format: off
    KEEP = Dict{String, String}(
        "DetMCD" => "class C, the deterministic minimum covariance determinant of the literature",
        "FastMCD" => "class C, the fast minimum covariance determinant of the literature",
        "AbstractUncertaintyEpsAlgorithm" => "class C, the symbol epsilon of an uncertainty set",
        "LoGo" => "class B, the published name of the local-global sparse inverse",
        "MaxReturn" => "the name of the lottery demand Descriptor of the literature, and `MaximumReturn` names an objective",
    )
    #! format: on

    words(n) = [m.match
                for m in eachmatch(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+", n)]
    short_words(n) = sort!([w for w in words(n) if w in SHORT_FORMS])

    @testset "the census can fail" begin
        @test short_words("EWMean") == ["EW"]
        @test short_words("MCDCovariance") == ["MCD"]
        @test short_words("AbstractLowOrderPriorEstimator_Factor") == String[]
        @test short_words("QuadRiskExpr") == ["Expr", "Quad"]
        @test short_words("ExpWeightedMean") == String[]
        @test short_words("MinimumCovarianceDeterminant") == String[]
    end

    files = String[]
    for d in ("src", "ext"), (r, _, fs) in walkdir(joinpath(root, d)), f in fs
        endswith(f, ".jl") && push!(files, relpath(joinpath(r, f), root))
    end
    sort!(files)
    population, abstract_types = Set{String}(), Set{String}()
    for f in files
        CH.walk_ast(CH.parse_file(f; root)) do e
            e.head in (:struct, :abstract) && push!(population, CH.definition_name(e))
            e.head === :abstract && push!(abstract_types, CH.definition_name(e))
            return nothing
        end
    end
    alias_text = read(joinpath(root, "src", "23_Aliases.jl"), String)
    aliases = Set(String(m.captures[1])
                  for m in eachmatch(r"^(?:const\s+|function\s+)([A-Za-z_][A-Za-z_0-9]*)"m,
                                     alias_text))
    for n in names(PO)
        s = String(n)
        (isuppercase(first(s)) && getfield(PO, n) isa Function && !(s in aliases)) &&
            push!(population, s)
    end
    @test length(population) > 1000

    flagged = Dict(n => short_words(n) for n in population if !isempty(short_words(n)))

    @testset "no name outside the keep list holds a short form" begin
        offenders = sort!([string(n, " holds ", join(w, ", "))
                           for (n, w) in flagged if !haskey(KEEP, n)])
        if !isempty(offenders)
            @warn """$(length(offenders)) type name(s) hold a short form. Spell each word in full,
                     with the long words that the library already uses for the same concept. An
                     acronym of the glossary can name the type through an alias in
                     `src/23_Aliases.jl`.""" offenders
        end
        @test offenders == String[]
    end

    # A reader takes `RiskMeasure` for a type to construct, so an abstract type states that it is
    # one (#2882). No name is exempt.
    @testset "the name of an abstract type starts with Abstract" begin
        @test length(abstract_types) > 200
        @test sort!([n for n in abstract_types if !startswith(n, "Abstract")]) == String[]
    end

    @testset "each entry of the keep list is still flagged" begin
        stale = sort!([n for n in keys(KEEP) if !haskey(flagged, n)])
        @test stale == String[]
    end
end
