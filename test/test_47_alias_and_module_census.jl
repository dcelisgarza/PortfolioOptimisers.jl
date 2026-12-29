#=
`code_health/CodeHealth.jl` is a module rather than a script, and it loads only `TOML`, which
`test/Project.toml` already carries. It holds the one parser every census in this repository reads
the source text with: `walk_ast`, `isdocstring` and `documented_units`.
`test_45_sweep_census.jl` states what those measure, and
`test_49_coverage_attribution_census.jl` loads `code_health/coverage.jl` the same way.

The load sits OUTSIDE the `@testset` on purpose. `include` defines methods, and a method defined
inside one top-level statement is not visible to a call in that same statement. The module wrapper
keeps that module's own names out of the worker module.
=#
module AliasCensusHealth
include(joinpath(@__DIR__, "..", "code_health", "CodeHealth.jl"))
end

@testset "Alias census: every alias of src/23_Aliases.jl keeps its claim" begin
    using Test, TOML

    #=
    `src/23_Aliases.jl` is 153 units, and it is the only file under
    `src/` that holds an ACRONYM alias or a FACTORY alias. ADR 0086 (issue #436) scopes both
    kinds to this file, and `test_26_docs.jl` gates the sections each kind may carry.

    Sections are not the claim. An alias makes ONE claim and it is exactly checkable, which
    is what this census checks. Issue #442 is the ticket, under child map 1 (#415) of the
    sweep map of maps (#404), and this file pays that map's condition 2 for the alias file:
    the code agrees with the documentation, checked by running it.

      - An ACRONYM alias claims an IDENTITY. `HRP === HierarchicalRiskParity` must hold, and
        the docstring must name the same binding the `const` points at. 131 of these, and
        one loop asserts both halves at once. 131 separate tests would state the same thing
        131 times and would go stale one alias at a time.
      - A FACTORY alias claims an EQUALITY. `FLM(; kwargs...)` must equal
        `LowOrderMoment(; kwargs..., moment = FirstLowerMoment())` for every keyword it
        forwards. 21 of these, and the equalities are written out below because the long form
        IS the claim: deriving it from the body would compare the code with itself.

    The docstring half of the acronym check reads the SOURCE TEXT, not the runtime docstring.
    A `const` binds its target at load time, so a docstring that names the wrong type still
    resolves; only the text can be wrong, and only the text is read here.

    `ZeroVarianceFilter` is the 21st factory and the only one whose body raises. Its two
    prose claims -- the exclusive bound, so `tol = 0` still drops an exactly-constant asset,
    and the `DomainError` on a negative tolerance -- are pinned by
    `test_30_pipeline_base.jl`, which owns the selector. They are not repeated here.
    =#

    PO = PortfolioOptimisers
    ROOT = normpath(joinpath(@__DIR__, ".."))
    ALIAS_FILE = joinpath(ROOT, "src", "23_Aliases.jl")

    # The two kinds this file holds. A new alias must land in one of them.
    ACRONYM_TOTAL = 131
    FACTORY_TOTAL = 22

    # ------------------------------------------------------------------ the parse

    # The same instrument `test_26_docs.jl` and `test_45_sweep_census.jl` read the file with:
    # one parse, no package needed, and a reading that cannot move under a reformat. It is
    # `CodeHealth`'s, so all three read one predicate.
    CH = AliasCensusHealth.CodeHealth
    isdocstring = CH.isdocstring

    # A docstring that interpolates parses to an `Expr(:string, ...)`; the literal pieces
    # carry every heading and every `@ref`. It is `CodeHealth`'s beside the predicate above,
    # so this census and `test_26_docs.jl` read one reader.
    docstring_text = CH.docstring_text

    # Every name a body CONSTRUCTS, which is what a factory alias's summary sentence must
    # name. `parentmodule` is the filter: `DomainError` is called by `ZeroVarianceFilter` and
    # is Base's, `zero` is not a constructor, and `@argcheck` is a macrocall and not a call.
    function constructed_names(node, acc = Set{Symbol}())
        node isa Expr || return acc
        if Meta.isexpr(node, :call) && !isempty(node.args)
            f = node.args[1]
            if f isa Symbol && isdefined(PO, f) && parentmodule(getfield(PO, f)) === PO
                push!(acc, f)
            end
        end
        for a in node.args
            constructed_names(a, acc)
        end
        return acc
    end

    # Each alias of the file: its name, its kind, its docstring text, and -- for a factory --
    # the names its body constructs. The body of the definition is read, never its signature,
    # so a keyword's default value is not mistaken for part of the composition.
    acronyms = Tuple{Symbol, Symbol, String}[]
    factories = Tuple{Symbol, String, Set{Symbol}}[]
    let
        # Only the top level: ADR 0086 scopes both kinds of alias to this file's top level.
        for node in CH.parse_file(ALIAS_FILE).args
            (isdocstring(node) && length(node.args) >= 4) || continue
            text, d = docstring_text(node), node.args[4]
            if Meta.isexpr(d, :const) && Meta.isexpr(d.args[1], :(=))
                lhs, rhs = d.args[1].args[1], d.args[1].args[2]
                (lhs isa Symbol && rhs isa Symbol) || continue
                push!(acronyms, (lhs, rhs, text))
            elseif Meta.isexpr(d, :function)
                sig = d.args[1]
                while Meta.isexpr(sig, :where) || Meta.isexpr(sig, :(::))
                    sig = sig.args[1]
                end
                Meta.isexpr(sig, :call) || continue
                push!(factories, (sig.args[1], text, constructed_names(d.args[2])))
            end
        end
    end

    @testset "the file holds the two kinds, and nothing else" begin
        @test length(acronyms) == ACRONYM_TOTAL
        @test length(factories) == FACTORY_TOTAL

        #= The same two counts are the record in three places: here, in the file's
        `code_health/sweep_manifest.toml` row, and in ADR 0086. The manifest row is the one of the
        three a test can read, so this ties the pair to it. Without the tie, an alias
        added to one kind and dropped from the other leaves both this file and the sweep
        census green while the two records disagree. `docs/adr/` is outside the citation
        census's scope, so the ADR stays a prose copy. =#
        manifest = TOML.parsefile(joinpath(ROOT, "code_health", "sweep_manifest.toml"))["file"]
        @test ACRONYM_TOTAL + FACTORY_TOTAL == manifest["src/23_Aliases.jl"]["units"]

        # A third kind would be a dispatch alias, which ADR 0086 permits in any file. It
        # carries `# Related`, and this file's sweep recorded none, so one arriving here
        # changes what `test_26_docs.jl` demands of the file.
        parsed = Set(vcat(first.(acronyms), first.(factories)))
        declared = Set{Symbol}()
        for m in eachmatch(r"^(?:const\s+|function\s+)([A-Za-z_][A-Za-z_0-9]*)"m,
                           read(ALIAS_FILE, String))
            push!(declared, Symbol(m.captures[1]))
        end
        @test setdiff(declared, parsed) == Set{Symbol}()
    end

    # ------------------------------------------------ 131 acronyms: one identity each

    # Every way one acronym alias can break its claim. It is a function and not a loop body
    # so that the loop below can be shown to be able to FAIL: a census whose per-item check
    # is unreachable passes on an empty list and states nothing.
    function acronym_offences(name, target, text)
        out = String[]
        isdefined(PO, name) || return push!(out, "$name  is not defined")
        isdefined(PO, target) ||
            return push!(out, "$name  names `$target`, which is not defined")
        getfield(PO, name) === getfield(PO, target) || push!(out, "$name  !== $target")
        Base.isexported(PO, name) || push!(out, "$name  is not exported")

        #=
        ADR 0086: the header line is the alias name alone, and the summary is exactly one
        sentence naming the target.

        THE INDENTATION IS PART OF THE CLAIM, so the lines are read raw. Julia strips a
        `"""` block's common indentation, which leaves the header inside its four-space
        signature block and the summary at column 0. `GAO` carried its sentence indented to
        four spaces, so the signature block swallowed it and the docstring rendered with no
        prose at all. Stripping each line first reads that defect as correct.
        =#
        lines = [rstrip(l) for l in split(text, '\n') if !isempty(strip(l))]
        length(lines) >= 2 || return push!(out, "$name  has no summary line")
        lines[1] == string("    ", name) ||
            push!(out, "$name  header line reads `$(lines[1])`")
        wanted = string("Alias for [`", target, "`](@ref).")
        lines[2] == wanted || push!(out, "$name  summary reads `$(lines[2])`")
        length(lines) == 2 ||
            push!(out, "$name  carries $(length(lines) - 2) line(s) past its summary")
        return out
    end

    @testset "an acronym alias is its target, and its docstring names its target" begin
        # Each breach is proved to be reported before the census below is trusted.
        good = "    HRP\n\nAlias for [`HierarchicalRiskParity`](@ref).\n"
        @test isempty(acronym_offences(:HRP, :HierarchicalRiskParity, good))
        # the `const` points elsewhere
        @test !isempty(acronym_offences(:HRP, :ValueatRisk, good))
        # the summary names another type
        @test !isempty(acronym_offences(:HRP, :HierarchicalRiskParity,
                                        "    HRP\n\nAlias for [`RiskBudgeting`](@ref).\n"))
        # the `GAO` shape: the sentence is indented into the signature block
        @test !isempty(acronym_offences(:HRP, :HierarchicalRiskParity,
                                        "    HRP\n\n    Alias for [`HierarchicalRiskParity`](@ref).\n"))
        # a section, which no acronym alias carries
        @test !isempty(acronym_offences(:HRP, :HierarchicalRiskParity,
                                        string(good, "\n# Related\n\n  - x\n")))

        offenders = String[]
        for (name, target, text) in acronyms
            append!(offenders, acronym_offences(name, target, text))
        end
        if !isempty(offenders)
            @warn """$(length(offenders)) acronym alias claim(s) in `src/23_Aliases.jl` do not
                     hold. An acronym alias and its target are the SAME object, and its
                     docstring is one sentence naming that object (ADR 0086). Correct the
                     `const`, or correct the sentence:\n  $(join(offenders, "\n  "))"""
        end
        @test isempty(offenders)
    end

    # ------------------------------------ 21 factories: the summary names what it builds

    function factory_offences(name, text, built)
        out = String[]
        for b in sort(collect(built))
            b === name && continue
            occursin(string("[`", b, "`](@ref)"), text) ||
                push!(out, "$name  builds `$b` and does not @ref it")
        end
        Base.isexported(PO, name) || push!(out, "$name  is not exported")
        return out
    end

    @testset "a factory alias's summary names every type it composes" begin
        @test isempty(factory_offences(:FLM, "Alias for [`LowOrderMoment`](@ref).",
                                       Set([:LowOrderMoment])))
        @test !isempty(factory_offences(:FLM, "Alias for [`LowOrderMoment`](@ref).",
                                        Set([:LowOrderMoment, :FirstLowerMoment])))

        offenders = String[]
        for (name, text, built) in factories
            append!(offenders, factory_offences(name, text, built))
        end
        if !isempty(offenders)
            @warn """$(length(offenders)) factory alias summary sentence(s) in
                     `src/23_Aliases.jl` omit a type the factory composes. The composition IS
                     the claim, so the sentence `@ref`s every type it builds (ADR
                     0086):\n  $(join(offenders, "\n  "))"""
        end
        @test isempty(offenders)
    end

    # --------------------------------------------- 21 factories: one equality each

    #=
    Two estimators built by two routes are two objects, and the library defines no `==` for
    them, so `==` is `===` and every equality below would fail. The comparison is structural:
    same type, and every field equal by the same rule. An empty field set bottoms out on
    `==`, which is what compares a number, a `Symbol` and an array; `===` catches `nothing`
    and a function such as `owa_gmd` before either.
    =#
    function alias_equal(a, b)
        a === b && return true
        typeof(a) === typeof(b) || return false
        if a isa AbstractArray
            axes(a) == axes(b) || return false
            return all(alias_equal(x, y) for (x, y) in zip(a, b))
        end
        fns = fieldnames(typeof(a))
        isempty(fns) && return a == b
        return all(alias_equal(getfield(a, f), getfield(b, f)) for f in fns)
    end

    @testset "a factory alias equals the long form it stands for" begin
        # Every keyword is given a NON-DEFAULT value, so a forward that drops a keyword or
        # sends it to the wrong slot separates the two sides. A run with the defaults alone
        # would pass whatever the body forwarded.
        st = RiskMeasureSettings(; scale = 2.5, ub = 0.3, rke = false)
        ow = pweights([0.25, 0.25, 0.5])
        mu = [0.01, 0.02, 0.03]
        ve = SimpleVariance(; me = nothing, corrected = false)
        sm = SOCRiskExpression()
        ex = ExactOrderedWeightsArray()

        # Moment risk measures: `LowOrderMoment` and `HighOrderMoment` with an `moment`.
        @test alias_equal(FLM(; settings = st, w = ow, mu = mu),
                          LowOrderMoment(; settings = st, w = ow, mu = mu,
                                         moment = FirstLowerMoment()))
        @test alias_equal(MAD(; settings = st, w = ow, mu = mu),
                          LowOrderMoment(; settings = st, w = ow, mu = mu,
                                         moment = MeanAbsoluteDeviation()))
        @test alias_equal(SCM(; settings = st, w = ow, mu = mu, ve = ve, formulation = sm),
                          LowOrderMoment(; settings = st, w = ow, mu = mu,
                                         moment = SecondMoment(; ve = ve,
                                                               deviation = FullDeviation(),
                                                               formulation = sm)))
        @test alias_equal(SLM(; settings = st, w = ow, mu = mu, ve = ve, formulation = sm),
                          LowOrderMoment(; settings = st, w = ow, mu = mu,
                                         moment = SecondMoment(; ve = ve,
                                                               deviation = DownsideDeviation(),
                                                               formulation = sm)))
        @test alias_equal(ECM(; settings = st, w = ow, mu = mu, p = 3, ddof = 1),
                          LowOrderMoment(; settings = st, w = ow, mu = mu,
                                         moment = EvenMoment(; p = 3, ddof = 1,
                                                             deviation = FullDeviation())))
        @test alias_equal(ELM(; settings = st, w = ow, mu = mu, p = 3, ddof = 1),
                          LowOrderMoment(; settings = st, w = ow, mu = mu,
                                         moment = EvenMoment(; p = 3, ddof = 1,
                                                             deviation = DownsideDeviation())))
        @test alias_equal(TLM(; settings = st, w = ow, mu = mu),
                          HighOrderMoment(; settings = st, w = ow, mu = mu,
                                          moment = ThirdLowerMoment()))
        @test alias_equal(SSK(; settings = st, w = ow, mu = mu, ve = ve),
                          HighOrderMoment(; settings = st, w = ow, mu = mu,
                                          moment = ThirdLowerMoment(), ve = ve))
        @test alias_equal(FTCM(; settings = st, w = ow, mu = mu),
                          HighOrderMoment(; settings = st, w = ow, mu = mu,
                                          moment = FourthMoment(;
                                                                deviation = FullDeviation())))
        @test alias_equal(FTLM(; settings = st, w = ow, mu = mu),
                          HighOrderMoment(; settings = st, w = ow, mu = mu,
                                          moment = FourthMoment(;
                                                                deviation = DownsideDeviation())))
        @test alias_equal(KT(; settings = st, w = ow, mu = mu, ve = ve),
                          HighOrderMoment(; settings = st, w = ow, mu = mu,
                                          moment = FourthMoment(;
                                                                deviation = FullDeviation()),
                                          ve = ve))
        @test alias_equal(SKT(; settings = st, w = ow, mu = mu, ve = ve),
                          HighOrderMoment(; settings = st, w = ow, mu = mu,
                                          moment = FourthMoment(;
                                                                deviation = DownsideDeviation()),
                                          ve = ve))

        # The eight OWA aliases. Five build an `OrderedWeightsArray` with a weight FUNCTION or
        # a weight ESTIMATOR in its `w` slot. The three range aliases build an
        # `OrderedWeightsArrayRange` with one per tail, the gain tail reversed.
        @test alias_equal(OWA_GMD(; settings = st, formulation = ex),
                          OrderedWeightsArray(; settings = st, owa = PO.owa_gmd,
                                              formulation = ex))
        @test alias_equal(OWA_WR(; settings = st, formulation = ex),
                          OrderedWeightsArray(; settings = st, owa = PO.owa_wr,
                                              formulation = ex))
        @test alias_equal(OWA_RG(; settings = st, formulation = ex),
                          OrderedWeightsArrayRange(; settings = st, owa_lo = PO.owa_wr,
                                                   owa_hi = reverse ∘ PO.owa_wr,
                                                   formulation = ex))
        @test alias_equal(OWA_CVaR(; settings = st, alpha = 0.1, formulation = ex),
                          OrderedWeightsArray(; settings = st,
                                              owa = OrderedWeightsArrayConditionalValueatRisk(;
                                                                                              alpha = 0.1),
                                              formulation = ex))
        @test alias_equal(OWA_CVaR_RG(; settings = st, alpha = 0.1, beta = 0.2,
                                      formulation = ex),
                          OrderedWeightsArrayRange(; settings = st,
                                                   owa_lo = OrderedWeightsArrayConditionalValueatRisk(;
                                                                                                      alpha = 0.1),
                                                   owa_hi = reverse ∘
                                                            OrderedWeightsArrayConditionalValueatRisk(;
                                                                                                      alpha = 0.2),
                                                   formulation = ex))
        @test alias_equal(OWA_TG(; settings = st, alpha_i = 1e-3, alpha = 0.1, a_sim = 50,
                                 formulation = ex),
                          OrderedWeightsArray(; settings = st,
                                              owa = OrderedWeightsArrayTailGini(;
                                                                                alpha_i = 1e-3,
                                                                                alpha = 0.1,
                                                                                a_sim = 50),
                                              formulation = ex))
        @test alias_equal(OWA_TG_RG(; settings = st, alpha_i = 1e-3, alpha = 0.1,
                                    a_sim = 50, beta_i = 2e-3, beta = 0.2, b_sim = 40,
                                    formulation = ex),
                          OrderedWeightsArrayRange(; settings = st,
                                                   owa_lo = OrderedWeightsArrayTailGini(;
                                                                                        alpha_i = 1e-3,
                                                                                        alpha = 0.1,
                                                                                        a_sim = 50),
                                                   owa_hi = reverse ∘
                                                            OrderedWeightsArrayTailGini(;
                                                                                        alpha_i = 2e-3,
                                                                                        alpha = 0.2,
                                                                                        a_sim = 40),
                                                   formulation = ex))
        @test alias_equal(OWA_LMoment(; settings = st,
                                      weighting = NormalisedConstantRelativeRiskAversion(;
                                                                                         g = 0.4),
                                      k = 4, fractional_count = RoundedCount(),
                                      formulation = ex),
                          OrderedWeightsArray(; settings = st,
                                              owa = LinearMoment(;
                                                                 weighting = NormalisedConstantRelativeRiskAversion(;
                                                                                                                    g = 0.4),
                                                                 k = 4,
                                                                 fractional_count = RoundedCount()),
                                              formulation = ex))

        # The 21st. Its `score` is `SCM()` and not `Variance`, which its docstring explains
        # and `test_30_pipeline_base.jl` proves by raising on `Variance`.
        @test alias_equal(ZeroVarianceFilter(; tol = 1e-8),
                          ScoreSelector(; score = SCM(),
                                        rule = ThresholdRule(; lb = nextfloat(1e-8))))

        #=
        The two RANGE keywords default to their lower twin, and a default that is written as
        the wrong twin's name reads correctly and forwards the wrong value. Passing one side
        alone is what separates them.
        =#
        @test alias_equal(OWA_CVaR_RG(; alpha = 0.1),
                          OWA_CVaR_RG(; alpha = 0.1, beta = 0.1))
        @test alias_equal(OWA_TG_RG(; alpha_i = 1e-3, alpha = 0.1, a_sim = 50),
                          OWA_TG_RG(; alpha_i = 1e-3, alpha = 0.1, a_sim = 50,
                                    beta_i = 1e-3, beta = 0.1, b_sim = 50))

        # `alias_equal` must be able to FAIL, or every assertion above is vacuous.
        @test !alias_equal(FLM(), MAD())
        @test !alias_equal(FLM(; settings = st), FLM())
        @test !alias_equal(ECM(; p = 3), ECM(; p = 2))
        @test !alias_equal(OWA_GMD(), OWA_WR())
    end
end

@testset "Module census: src/PortfolioOptimisers.jl reaches every source file" begin
    using Test

    CH = AliasCensusHealth.CodeHealth

    #=
    `src/PortfolioOptimisers.jl` is the module file, and it is the second file issue #442
    sweeps. It carries ONE documented unit, the module docstring, and ZERO executable lines,
    so it is coverage terminal by construction and its `# Algorithm` count is zero.

    Its claim is its include list. 301 `include` calls put every other file under `src/` into
    the module, in the order the declarations need, and NOTHING checked that list. A file
    added to `src/` and not included is dead: it carries a manifest row, so
    `test_45_sweep_census.jl` stays green; its types are never declared, so no other test can
    name them; and the omission surfaces only when a caller reaches for something that was
    never there. The library holds no other list of its own source files, so this check reads
    the directory.

    The list is read from the PARSE and not from a regex, so it cannot move under a reformat.
    =#

    ROOT = normpath(joinpath(@__DIR__, ".."))
    SRC = joinpath(ROOT, "src")
    MODULE_FILE = joinpath(SRC, "PortfolioOptimisers.jl")

    # Every path an `include` call names, in source order. The commented-out `walkdir` block
    # at the head of the file is inside a `#= =#`, so the parse never sees it.
    included = String[]
    CH.walk_ast(CH.parse_file(MODULE_FILE)) do x
        if Meta.isexpr(x, :call) &&
           length(x.args) == 2 &&
           x.args[1] === :include &&
           x.args[2] isa AbstractString
            push!(included, String(x.args[2]))
        end
        return nothing
    end

    # Every `.jl` file under `src/`, module file excluded, as a path relative to `src/`.
    on_disk = String[]
    for (root, _, files) in walkdir(SRC)
        for f in files
            endswith(f, ".jl") || continue
            p = relpath(joinpath(root, f), SRC)
            p == "PortfolioOptimisers.jl" && continue
            push!(on_disk, replace(p, '\\' => '/'))
        end
    end

    @testset "every source file is included, exactly once" begin
        missing_from_module = sort(setdiff(on_disk, included))
        if !isempty(missing_from_module)
            @warn """$(length(missing_from_module)) file(s) under `src/` are not `include`d by
                     `src/PortfolioOptimisers.jl`. Such a file is dead: its declarations never
                     run, and its `code_health/sweep_manifest.toml` row keeps
                     `test_45_sweep_census.jl` green. Add an `include` in declaration
                     order:\n  $(join(missing_from_module, "\n  "))"""
        end
        @test isempty(missing_from_module)

        # The other direction: an `include` that names no file raises at precompilation, so
        # this can only red on a source tree that does not load. It is here because the two
        # directions are one statement, and a rename that moves a file pays both at once.
        absent = sort(setdiff(included, on_disk))
        if !isempty(absent)
            @warn "`include` call(s) naming no file under `src/`: $(join(absent, ", "))"
        end
        @test isempty(absent)

        # A file included twice re-runs its declarations. The second run redefines every
        # method it holds, and the reader of the list sees no error.
        duplicated = sort([p for p in unique(included) if count(==(p), included) > 1])
        if !isempty(duplicated)
            @warn "File(s) `include`d more than once: $(join(duplicated, ", "))"
        end
        @test isempty(duplicated)
    end

    #=
    `.github/instructions/julia-source-code.instructions.md` § *Code Organization* states that
    a source file's numeric prefix is its load order. Two files under one number state no
    order, and the `include` list above loads them anyway, so nothing red when
    `21_FactorAttribution.jl` joined `21_ExpectedReturns.jl` at #782, and nothing red on the
    two `16_` pairs under `19_RiskMeasures/` and `20_RiskMeasureConstraints/` before it. Issue
    #1060 renumbered all three. This is the census that keeps them: every entry of every
    directory carries a distinct prefix, and the `include` list is the listing sorted by that
    prefix, so the number on the file IS the order the module loads it in.

    `docs/src/public_api/` and `docs/src/private_api/` each mirror `src/` and are numbered the
    same way, so both trees are held to the first claim too. The type hierarchy no longer lives
    in either: it moved to `docs/src/TypeHierarchy.md` (ADR 0128 § Amendment), a fixed name
    outside the numbered trees. `ext/` carries no prefixes today and is walked so a numbered
    file entering it is held to the rule on the day it arrives.
    =#
    @testset "a prefix is unique in its directory, and the include list is the prefix order" begin
        # `(number, name)` per path component: the number orders, and the name breaks a tie
        # that the first claim says cannot happen. An unnumbered entry sorts last.
        function prefix_key(entry)
            m = match(r"^(\d+)_", entry)
            return (m === nothing ? typemax(Int) : parse(Int, m.captures[1]), entry)
        end
        sort_key(path) = Tuple(prefix_key.(splitpath(path)))

        # A file cut near the size threshold keeps its number, and its parts carry the letter
        # suffixes `_a`, `_b`, … in load order (ADR 0178). The parts are one entry of the
        # directory, so the census reads the name without the suffix. A run must start at
        # `_a`, leave no letter out, and stand beside no unsuffixed file of the same name.
        letter_part(entry) = match(r"^(.+)_([a-z])\.(jl|md)$", entry)
        function entry_name(entry)
            m = letter_part(entry)
            return m === nothing ? entry : string(m.captures[1], ".", m.captures[3])
        end

        # One row per number claimed twice in one directory, over every tree in `tops`.
        function prefix_collisions(tops, base)
            collisions = String[]
            for top in tops
                for (root, dirs, files) in walkdir(top)
                    by_number = Dict{Int, Vector{String}}()
                    runs = Dict{String, Vector{Char}}()
                    # A coverage run leaves `<file>.jl.<pid>.cov` beside every source file,
                    # and each carries the source file's prefix. Only the sources and the
                    # pages are numbered, so the census reads those two extensions and
                    # every directory.
                    for entry in vcat(dirs, filter(f -> endswith(f, r"\.(jl|md)$"), files))
                        m = match(r"^(\d+)_", entry)
                        m === nothing && continue
                        name = entry_name(entry)
                        p = letter_part(entry)
                        if p !== nothing
                            push!(get!(runs, name, Char[]), only(p.captures[2]))
                        end
                        entries = get!(by_number, parse(Int, m.captures[1]), String[])
                        name in entries || push!(entries, name)
                    end
                    for (name, letters) in runs
                        sort!(letters)
                        if letters != collect('a':letters[end]) || name in files
                            push!(collisions,
                                  string(relpath(root, base), ": ", name,
                                         " has the letter parts ", join(letters, ", "),
                                         name in files ? " and an unsuffixed file" : ""))
                        end
                    end
                    for (number, entries) in by_number
                        length(entries) > 1 || continue
                        push!(collisions,
                              string(relpath(root, base), ": ", lpad(number, 2, '0'),
                                     "_ on ", join(sort(entries), ", ")))
                    end
                end
            end
            return collisions
        end
        # The census must not read a coverage artefact as a second claim on a prefix: at
        # `f5b5138e45` it did, and `Test.yml` went red on every file `--code-coverage`
        # touched while the same run was green locally.
        mktempdir() do d
            mkpath(joinpath(d, "src"))
            touch(joinpath(d, "src", "01_A.jl"))
            touch(joinpath(d, "src", "01_A.jl.4242.cov"))
            touch(joinpath(d, "src", "01_A.jl.4243.cov"))
            @test isempty(prefix_collisions((joinpath(d, "src"),), d))
            touch(joinpath(d, "src", "01_B.jl"))
            @test prefix_collisions((joinpath(d, "src"),), d) ==
                  ["src: 01_ on 01_A.jl, 01_B.jl"]
        end
        # Letter parts of one file share its number. A gap in the run, or an unsuffixed
        # file beside the parts, is refused.
        mktempdir() do d
            mkpath(joinpath(d, "src"))
            touch(joinpath(d, "src", "01_A_a.jl"))
            touch(joinpath(d, "src", "01_A_b.jl"))
            touch(joinpath(d, "src", "02_B.jl"))
            @test isempty(prefix_collisions((joinpath(d, "src"),), d))
            touch(joinpath(d, "src", "02_B_b.jl"))
            @test prefix_collisions((joinpath(d, "src"),), d) ==
                  ["src: 02_B.jl has the letter parts b and an unsuffixed file"]
        end

        collisions = prefix_collisions((SRC, joinpath(ROOT, "ext"),
                                        joinpath(ROOT, "docs", "src", "public_api"),
                                        joinpath(ROOT, "docs", "src", "private_api")), ROOT)
        if !isempty(collisions)
            @warn """$(length(collisions)) directory prefix collision(s). Two entries under one
                     number state no load order between them. Renumber the entries that follow
                     the one that loads first, and move every reference the census of
                     `test_45_sweep_census.jl` and the baselines under `code_health/`
                     carry:\n  $(join(sort(collisions), "\n  "))"""
        end
        @test isempty(collisions)

        # The include list, read from the parse above, against the listing sorted by prefix.
        # An entry included out of its numbered order is named with the position it holds and
        # the one its number gives it.
        expected = sort(on_disk; by = sort_key)
        out_of_order = String[]
        for (i, path) in enumerate(included)
            j = findfirst(==(path), expected)
            j === nothing && continue
            j == i || push!(out_of_order,
                            string(path, " is included at ", i, " and its prefix orders it at ", j))
        end
        if !isempty(out_of_order)
            @warn """$(length(out_of_order)) `include` call(s) out of prefix order. The number on
                     a file is its load order, so renumber the file or move the
                     call:\n  $(join(out_of_order, "\n  "))"""
        end
        @test isempty(out_of_order)
    end

    @testset "the module docstring is the README" begin
        # The docstring interpolates `DocStringExtensions.README`, so the file's own text
        # carries no prose and only the rendered string can say what a reader sees.
        rendered = string(Base.Docs.doc(Base.Docs.Binding(Main, :PortfolioOptimisers)))
        @test occursin("PortfolioOptimisers", rendered)
        @test length(rendered) > 70
    end
end
