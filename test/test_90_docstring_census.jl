#=
`.github/instructions/julia-docstrings.instructions.md` states how a docstring reads and how it is
built. Until ADR 0249, many of its rules held by review alone: the ASD-STE100 rule, the `/unslop`
pass, the summary sentence, the names and the order of the sections, and the rule that a field
description with two users comes from `field_dict`. The session that wrote a docstring also judged
it, and a later commit to a swept file got no pass at all. Swept files kept text that the standard
forbids.

This file is the gate for the part of those rules that a parser reads and that no other test reads.
`code_health/docstrings.jl` is the reader, and it is included and not copied, so a rewrite
session's scan and this census read the same counts. A rewrite session runs

    julia --project=code_health code_health/docstrings.jl scan <its files>

before and after its rewrite, and pastes the row that the scan prints.

The baseline has one row for each source file, and no library total. Rewrite tickets run in
parallel, and one session alone edits each row.

The rules that a parser cannot read hold by review: rules 10, 11, 27, 28 and 32 of the `unslop`
skill, the ASD-STE100 dictionary, a true sentence in the wrong section, and the self-audit that ends
a rewrite. This census makes no claim about them.

The include is OUTSIDE the `@testset`, for the reason that `test_49_coverage_attribution_census.jl`
gives: `include` defines methods, and a method defined inside one top-level statement is not
visible to a call in that same statement.
=#
module DocCensus
include(joinpath(@__DIR__, "..", "code_health", "docstrings.jl"))
end

@testset "Docstring census: every source file is at or below its row" begin
    using Test

    D = DocCensus
    root = normpath(joinpath(@__DIR__, ".."))

    # One docstring, written into a source file of its own and read back through the whole reader.
    function row_of(doc)
        mktempdir() do dir
            path = joinpath(dir, "probe.jl")
            write(path, "\"\"\"\n" * doc * "\n\"\"\"\nf(x) = x\n")
            return D.counts(path; root = dir)
        end
    end
    count_of(doc, column) = row_of(doc)[column]

    @testset "the reader reads the prose and nothing else" begin
        doc = """
            f(x; should = 1)

        Returns the value of `x`; it may be used directly.

        ```jldoctest
        julia> f(1; should = 1) # it may; it should
        1
        ```

        # Arguments

          - `x`: The value. It may be any number.

        !!! note

            The value may change.

        # References

          - A book that may be cited; once.
        """
        r = row_of(doc)
        # "may" in the summary, the bullet and the admonition. The signature, the code block, the
        # code span and the `# References` section are not read.
        @test r["modal"] == 3
        # The semicolon of the summary. The ones in the code block and the references are not read.
        @test r["semicolon"] == 1

        # A field docstring is read, and a `#` comment is not.
        mktempdir() do dir
            path = joinpath(dir, "probe.jl")
            write(path,
                  "struct A\n    \"\"\"\n    The value may be one.\n    \"\"\"\n    x::Int\nend\n" *
                  "# This comment may say anything.\n")
            @test D.counts(path; root = dir)["modal"] == 1
        end
    end

    @testset "a dictionary file is read value by value" begin
        mktempdir() do dir
            d = joinpath(dir, "src", "01_Base", "01_DocstringDictionaries")
            mkpath(d)
            write(joinpath(d, "02_Probe.jl"),
                  "const probe_dict = Dict(:a => \"`a`: A value that may be one.\")\n")
            write(joinpath(d, "13_References.jl"),
                  "const ref_dict = Dict(:k => \"Smith (2001). A book that may be read.\")\n")
            @test D.counts(joinpath(d, "02_Probe.jl"); root = dir)["modal"] == 1
            # The bibliography entries are not prose under the rule.
            @test D.counts(joinpath(d, "13_References.jl"); root = dir)[D.WORDS] == 0
        end
    end

    @testset "each column reads what its rule names" begin
        long = join(fill("word", 26), " ") * "."
        @test count_of(long, "long_sentence") == 1
        @test count_of(join(fill("word", 25), " ") * ".", "long_sentence") == 0
        # A code span is one word of the sentence.
        @test count_of(join(fill("word", 25), " ") * " `a b c`.", "long_sentence") == 1
        @test count_of(join(fill("One sentence.", 7), " "), "long_paragraph") == 1
        @test count_of(join(fill("One sentence.", 6), " "), "long_paragraph") == 0
        # A list item is not a paragraph, and seven items are seven units.
        @test count_of(join(fill("  - One sentence.", 7), "\n"), "long_paragraph") == 0
        # An abbreviation does not end a sentence.
        @test length(D.sentences("Use a rule, e.g. the first one. Then stop.")) == 2

        @test count_of("The rule reads the sample. So it needs a prior.", "so_opener") == 1
        @test count_of("Thus it stops. Hence it ends. Therefore it fails.", "so_opener") ==
              3
        @test count_of("The rule reads the sample, so it needs a prior.", "so_opener") == 0
        @test count_of("It is a second function, for two reasons.", "rationale") == 1
        @test count_of("The rule no longer reads the count.", "history") == 1
        @test count_of("The site states the count to the occupant of the slot.",
                       "private_word") == 2
        @test count_of("The slot owner gives the route.", "private_word") == 2
        @test count_of("**The site checks the rule.** The rest follows.", "bold_label") == 1
        @test count_of("  - **Label:** the value.", "bold_label") == 1
        # Bold emphasis of a word is not a label.
        @test count_of("The rule does **not** read the count.", "bold_label") == 0
        # The lexical `/unslop` columns take the pattern of the page census.
        @test count_of("The value — the count.", "emdash") == 1
        @test count_of("The rule is not just a count.", "notjust") == 1
    end

    # One source file of its own, read back through the whole reader.
    function file_row(code)
        mktempdir() do dir
            path = joinpath(dir, "probe.jl")
            write(path, code)
            return D.counts(path; root = dir)
        end
    end
    typedoc(doc) = "\"\"\"\n\$(DocStringExtensions.TYPEDEF)\n\n" *
                   doc *
                   "\n\"\"\"\nstruct A end\n"

    @testset "the structure columns read what the standard states" begin
        # The summary sentence of a type docstring.
        @test file_row(typedoc("Holds a value.\n\nSee [`f`](@ref)."))["summary_link"] == 0
        @test file_row(typedoc("Holds a value of [`f`](@ref)."))["summary_link"] == 1
        @test file_row(typedoc("Holds a value of [key](@cite)."))["summary_link"] == 1
        @test file_row(typedoc("Holds " * "a value " ^ 16 * "."))["summary_long"] == 1
        @test file_row(typedoc("Holds a value."))["summary_long"] == 0
        @test file_row(typedoc("A flexible container type for a value."))["summary_filler"] ==
              1
        @test file_row(typedoc("Holds a value in `PortfolioOptimisers.jl`."))["summary_filler"] ==
              1
        @test file_row(typedoc("Holds a value."))["no_typedef"] == 0
        # A hand-written header in place of `TYPEDEF` is not the summary sentence.
        r = file_row("\"\"\"\n    struct A end\n\nHolds a value of [`f`](@ref).\n\"\"\"\nstruct A end\n")
        @test r["no_typedef"] == 1
        @test r["summary_link"] == 1
        # A function docstring has no summary rule.
        @test count_of("Returns a value of [`f`](@ref).", "summary_link") == 0

        # The names and the order of the sections.
        @test count_of("Returns x.\n\n# Arguments\n\n# Returns\n\n# Related",
                       "section_order") == 0
        @test count_of("Returns x.\n\n# Returns\n\n# Arguments", "section_order") == 1
        @test count_of("Returns x.\n\n# Arguments\n\n# Algorithm", "section_order") == 1
        @test count_of("Returns x.\n\n# References\n\n# Related", "section_order") == 1
        @test count_of("Returns x.\n\n# Related\n\n# Interfaces", "section_order") == 1
        @test count_of("Returns x.\n\n# Functor\n\n# The rule is exact",
                       "unknown_section") == 2
        # A comment in a code block is not a heading.
        @test count_of("Returns x.\n\n```julia\n# Functor\n```", "unknown_section") == 0
        # A `# Related` bullet links its unit. A link to the docs of another package is a link.
        @test count_of("Returns x.\n\n# Related\n\n  - [`f`](@ref)\n  - `g`\n  - [`JuMP.Model`](https://jump.dev)",
                       "related_unlinked") == 1

        # A prose field description that two fields carry.
        r = file_row("struct A\n    \"The value of the thing.\"\n    x\n    \"The value of the thing.\"\n    y\n    \"Another value.\"\n    z\nend\n")
        @test r["field_prose_repeat"] == 2
    end

    #=
    The standard tells a session to read the Units of its table of reference docstrings, and a
    session copies the style of what it reads. So each Unit of that table is at zero on every
    counted rule.
    =#
    @testset "every reference docstring is at zero" begin
        std = read(joinpath(root, ".github", "instructions",
                            "julia-docstrings.instructions.md"), String)
        table = split(std, "## Reference docstrings")[end]
        rows = [(String(m.captures[1]), String(m.captures[2]))
                for m in eachmatch(r"\| `([^`]+)` \| \[`(src/[^`]+)`\]", table)]
        @test length(rows) >= 8
        index = D.field_index(D.sources(; root = root); root = root)
        CH = Main.CodeHealth
        for (unit, file) in rows
            found = false
            CH.walk_ast(Meta.parseall(read(joinpath(root, file), String))) do node
                if CH.isdocstring(node) && CH.unit_name(node.args[end]) == unit
                    found = true
                    row = D.empty_row()
                    text = CH.docstring_text(node)
                    D.count_text!(row, text)
                    D.count_structure!(row,
                                       [D.DocUnit(D.target_kind(node.args[end]),
                                                  D.opens_with_typedef(node), text)],
                                       String[], index)
                    b = D.binding(row)
                    isempty(b) ||
                        println("  The reference docstring $unit of $file breaks: $b")
                    @test isempty(b)
                end
                return nothing
            end
            @test found
        end
    end

    @testset "the ratchet and the row" begin
        row = Dict{String, Int}(c => 0 for c in D.COLUMNS)
        row["so_opener"] = 4
        row["modal"] = 1
        row[D.WORDS] = 900
        @test D.rises(row, Dict("so_opener" => 4, "modal" => 1)) ==
              Pair{String, Pair{Int, Int}}[]
        @test D.rises(row, Dict("so_opener" => 3, "modal" => 1)) ==
              ["so_opener" => (3 => 4)]
        # An absent column is a ceiling of zero.
        @test D.rises(row, Dict("so_opener" => 4)) == ["modal" => (0 => 1)]
        # `words` carries no limit.
        @test D.rises(row, Dict("so_opener" => 4, "modal" => 1, "words" => 1)) ==
              Pair{String, Pair{Int, Int}}[]
        @test D.row_text("src/x.jl", row) ==
              "\"src/x.jl\" = { modal = 1, so_opener = 4, words = 900 }"
        clean = Dict{String, Int}(c => 0 for c in D.COLUMNS)
        @test isempty(D.binding(clean))
    end

    #=
    The gate. Every source file is measured, and each count is held to its row. A count can fall
    and cannot rise, except at the turn push of a release (#2472). A file whose every counted rule
    is at zero carries no row, so a file that a rewrite takes to zero stays there. A row that names
    no file is a rename left behind.
    =#
    @testset "every source file is at or below its row" begin
        recorded = D.read_baseline(; root = root)
        measured = D.measure(; root = root)

        @test !isempty(measured)

        risen = String[]
        for file in sort!(collect(keys(measured)))
            row = measured[file]
            rs = D.rises(row, get(recorded, file, Dict{String, Int}()))
            if isempty(rs)
                continue
            end
            push!(risen, file)
            for (column, (old, now)) in rs
                println("  $file: $column rose to $now, over a ceiling of $old.")
            end
            println("  Paste this row into code_health/", D.NAME, ":")
            println("    ", D.row_text(file, row))
        end
        if !isempty(risen)
            println("A counted rule of .github/instructions/julia-docstrings.instructions.md ",
                    "rose in $(length(risen)) file(s). A count can fall and cannot rise. ",
                    "Rewrite the docstring. The turn push of a release is the one exception: ",
                    "it pastes the printed row of each file that its pull request changes, ",
                    "and it rewrites no docstring. Section *The prose follows ASD-STE100*, ",
                    "*The Gate*, of that file states the exception.")
        end
        @test risen == String[]

        dead = sort!([p for p in keys(recorded) if !haskey(measured, p)])
        if !isempty(dead)
            println("Rows in code_health/", D.NAME,
                    " that name no source file. Delete them:")
            foreach(p -> println("    ", p), dead)
        end
        @test dead == String[]

        spent = sort!([p
                       for p in keys(recorded)
                       if haskey(measured, p) && isempty(D.binding(measured[p]))])
        if !isempty(spent)
            println("Files whose every counted rule is now zero. Delete their rows from ",
                    "code_health/", D.NAME, ":")
            foreach(p -> println("    ", p), spent)
        end
        @test spent == String[]
    end
end
