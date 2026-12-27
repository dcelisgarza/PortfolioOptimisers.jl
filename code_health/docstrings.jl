#!/usr/bin/env julia
#
# The census of the docstring standard.
#
#     julia --project=code_health code_health/docstrings.jl scan src/11_UncertaintySets/06_CalibrationRules_a.jl
#     julia --project=code_health code_health/docstrings.jl scan
#     julia --project=code_health code_health/docstrings.jl refresh
#
# It reads every docstring of `src/` and `ext/`, field docstrings included, and every value of the
# docstring dictionaries. It counts the rules of
# `.github/instructions/julia-docstrings.instructions.md` that a parser can read and that no other
# test reads. The prose columns read the rules of ASD-STE100 that the section *The prose follows
# ASD-STE100* lists, the lexical rules of the `/unslop` pass, and the marks of a docstring that
# argues for its unit. The structure columns read the summary sentence of a type docstring, the
# names and the order of the sections, the links of `# Related`, and a prose field description that
# two fields repeat. ADR 0249 records the decision.
#
# The counts of one source file are its row in `code_health/docstrings_baseline.toml`. A count can
# fall and cannot rise. A file with a count above zero needs a row, and a file whose every counted
# rule is at zero carries no row. So a file that a rewrite takes to zero stays at zero. The turn
# push of a release is the one exception, and the docstring instructions, section *The prose
# follows ASD-STE100*, *The Gate*, state it (#2472).
#
# `test/test_90_docstring_census.jl` is the gate. It includes this file, so the suite and a
# rewrite session read the prose with one reader. `scan` is what a rewrite session runs on its own
# files before and after the rewrite. `refresh` writes the whole baseline, and only a release runs
# it. A rewrite session pastes the row that `scan` prints for its own files, because two sessions
# that each write the whole file lose one of the two writes.
#
# The script parses with `Meta.parseall` and loads only `TOML`. It loads no package under
# measurement.

if !(isdefined(Main, :CodeHealth))
    Main.include(joinpath(@__DIR__, "CodeHealth.jl"))
end

using Main.CodeHealth: walk_ast, isdocstring, docstring_text
using TOML

# The page census owns the patterns of the lexical `/unslop` rules. This census reads the same
# patterns, so a change to one pattern changes both censuses.
module PageProse
include(joinpath(@__DIR__, "prose.jl"))
end

const NAME = "docstrings_baseline.toml"
const DIR = @__DIR__
const REPO_ROOT = normpath(joinpath(DIR, ".."))
const DICTS = joinpath("src", "01_Base", "01_DocstringDictionaries")

# --- what a row counts -----------------------------------------------------

"""
The counted rules, in the order that a row prints them. The key is the column name. The value is
the rule that the column reads: a rule of ASD-STE100, a rule of the `unslop` skill, or a section of
`.github/instructions/julia-docstrings.instructions.md`.
"""
const COUNTED = ("long_sentence" => "ASD-STE100: a sentence of more than 25 words",
                 "long_paragraph" => "ASD-STE100: a paragraph of more than six sentences",
                 "modal" => "ASD-STE100: \"should\", \"shall\", \"may\", \"might\", \"could\" or \"would\"",
                 "semicolon" => "ASD-STE100: a semicolon that joins two thoughts",
                 "so_opener" => "a docstring states its unit: a sentence that opens with \"So\", \"Thus\", \"Hence\" or \"Therefore\"",
                 "rationale" => "a docstring states its unit: \"for two reasons\" and its kin",
                 "history" => "a docstring states its unit: \"previously\", \"no longer\" and their kin",
                 "private_word" => "a docstring defines each word: \"site\", \"occupant\", \"route\" or \"slot owner\"",
                 "emdash" => "unslop rule 13", "endash" => "unslop rule 13",
                 "curly" => "unslop rule 19", "notjust" => "unslop rule 9",
                 "aivocab" => "unslop rule 7", "fancy_is" => "unslop rule 8",
                 "filler" => "unslop rule 23", "metaphor" => "unslop rule 26",
                 "plainword" => "unslop rule 31", "bold_label" => "unslop rule 16",
                 "summary_link" => "the summary sentence: a link or a citation in the first sentence of a type docstring",
                 "summary_long" => "the summary sentence: a first sentence of more than 120 characters",
                 "summary_filler" => "the summary sentence: a filler opener or \"in `PortfolioOptimisers.jl`\"",
                 "no_typedef" => "the summary sentence: a type docstring that does not open with `TYPEDEF`",
                 "unknown_section" => "what each section holds: a top-level section that the standard does not name",
                 "section_order" => "a docstring whose sections are out of the order that the standard states",
                 "related_unlinked" => "what each section holds: a `# Related` bullet with no link",
                 "field_prose_repeat" => "documentation dictionaries: a prose field description that another field repeats")

"""
The column that records the prose word count. It carries no limit.
"""
const WORDS = "words"

const COLUMNS = (first.(COUNTED)..., WORDS)

"""
The longest descriptive sentence that ASD-STE100 permits, in words.
"""
const MAX_SENTENCE_WORDS = 25

"""
The most sentences that ASD-STE100 permits in one paragraph.
"""
const MAX_PARAGRAPH_SENTENCES = 6

# The columns that read a pattern over each prose line. The lexical `/unslop` columns take the
# pattern of the page census.
const LINE_PATTERNS = Dict("modal" => r"\b(?:should|shall|may|might|could|would)\b"i,
                           "semicolon" => r";",
                           "rationale" =>
                               r"\bfor (?:two|three|four|five|the same|this|that|these|those) reasons?\b|\bfor the reason that\b"i,
                           "history" =>
                               r"\b(?:previously|formerly|no longer|used to|any ?more)\b"i,
                           "private_word" =>
                               r"\b(?:sites?|occupants?|slot owners?|routes?)\b"i,
                           (k => PageProse.PATTERNS[k]
                            for k in ("emdash", "endash", "curly", "notjust", "aivocab",
                                      "fancy_is", "filler", "metaphor", "plainword"))...)

# A bold sentence that opens a paragraph or a list item and stands in for a heading. The page census
# counts a bold label that ends in a colon, and this pattern adds the one that ends in a full stop.
const BOLD_SENTENCE = r"^\s*(?:(?:[-*+]|\d+\.)\s+)?\*\*[^*\n]{1,300}?[.!?]\*\*"

const SO_OPENER = r"^[*_\"(]*(?:So|Thus|Hence|Therefore)\b"

# An abbreviation that ends in a full stop and does not end a sentence.
const ABBREVIATION = r"(?:^|[\s(])(?:e\.g|i\.e|et al|cf|vs|resp|approx|Eq|Eqs|Sec|Ch|Fig|Thm|Prop|No)\.$"i

# --- reading the prose of one file ------------------------------------------

# The literal text of a string, with each interpolation read as a space, or `nothing`.
function literal(x)
    if x isa AbstractString
        return String(x)
    end
    if Meta.isexpr(x, :string)
        return join(p isa AbstractString ? p : " " for p in x.args)
    end
    return nothing
end

"""
    is_dictionary(rel) -> Bool

Whether the repository path `rel` is a file of the docstring dictionaries. The census reads every
string literal of such a file, because each value is prose that many docstrings render.
"""
is_dictionary(rel::AbstractString) = startswith(rel, DICTS * "/")

"""
    texts(path; root = REPO_ROOT) -> Vector{String}

The prose texts of one source file. A file of the docstring dictionaries gives every string
literal, except `13_References.jl`, whose values are bibliography entries. Every other file gives
each docstring and each field docstring.
"""
function texts(path::AbstractString; root::AbstractString = REPO_ROOT)
    full = isabspath(path) ? path : joinpath(root, path)
    rel = relpath(full, root)
    ex = Meta.parseall(read(full, String); filename = rel)
    acc = String[]
    if is_dictionary(rel)
        if basename(rel) == "13_References.jl"
            return acc
        end
        function collect_values(x)
            t = literal(x)
            if !isnothing(t)
                push!(acc, t)
                return nothing
            end
            if x isa Expr
                foreach(collect_values, x.args)
            end
            return nothing
        end
        collect_values(ex)
        return acc
    end
    walk_ast(ex) do node
        if isdocstring(node)
            push!(acc, docstring_text(node))
        elseif Meta.isexpr(node, :struct)
            for a in node.args[3].args
                t = literal(a)
                if !isnothing(t)
                    push!(acc, t)
                end
            end
        end
        return nothing
    end
    return acc
end

# --- reading the structure of one file --------------------------------------

"""
The top-level sections that `.github/instructions/julia-docstrings.instructions.md` § *What each
section holds* names, with the rank of the order that the standard states. `# Mathematical definition`, `# Algorithm` and `# JuMP formulation` come in that order and before `# Fields` or
`# Arguments`. The templates give the rest, and `# References` is last. `# Interfaces` has no rank
of its own: it comes before `# Related`. `# Details` is abolished, and `test/test_26_docs.jl` owns
it, so this census reads it as a known name.
"""
const SECTION_RANK = Dict("Mathematical definition" => 1, "Algorithm" => 2,
                          "JuMP formulation" => 3, "Fields" => 4, "Arguments" => 4,
                          "Constructors" => 5, "Validation" => 6, "Returns" => 7,
                          "Examples" => 8, "Related" => 9, "References" => 10)

const KNOWN_SECTIONS = Set([keys(SECTION_RANK)..., "Interfaces", "Details"])

"""
The longest first sentence of a type docstring, in characters, that the summary sentence rule
permits.
"""
const MAX_SUMMARY_CHARS = 120

const SUMMARY_LINK = r"\]\(@(?:ref|cite|citet)\)"

const SUMMARY_FILLER = r"^(?:A|An)\s+(?:flexible|concrete|generic)\b|^(?:A|An)\s+(?:[\w-]+\s+){0,3}(?:type|struct|container)\s+(?:for|that|which|to)\b|in `PortfolioOptimisers\.jl`"

"""
    DocUnit

One docstring of a source file: the kind of its target, `:type` for a struct or an abstract type
and `:other` for every other unit, whether its first piece is the `TYPEDEF` interpolation, and its
literal text.
"""
struct DocUnit
    kind::Symbol
    typedef::Bool
    text::String
end

function target_kind(x)
    while Meta.isexpr(x, :macrocall)
        x = x.args[end]
    end
    return Meta.isexpr(x, :struct) || Meta.isexpr(x, :abstract) ? :type : :other
end

function opens_with_typedef(node)
    s = node.args[end - 1]
    return Meta.isexpr(s, :string) &&
           !isempty(s.args) &&
           !(s.args[1] isa AbstractString) &&
           occursin("TYPEDEF", string(s.args[1]))
end

"""
    units(path; root = REPO_ROOT) -> (Vector{DocUnit}, Vector{String})

The docstrings of one source file, and the literal text of each field docstring that interpolates
nothing. A file of the docstring dictionaries gives neither, because its values are not units.
"""
function units(path::AbstractString; root::AbstractString = REPO_ROOT)
    full = isabspath(path) ? path : joinpath(root, path)
    rel = relpath(full, root)
    docs, fields = DocUnit[], String[]
    if is_dictionary(rel)
        return docs, fields
    end
    ex = Meta.parseall(read(full, String); filename = rel)
    walk_ast(ex) do node
        if isdocstring(node)
            push!(docs,
                  DocUnit(target_kind(node.args[end]), opens_with_typedef(node),
                          docstring_text(node)))
        elseif Meta.isexpr(node, :struct)
            for a in node.args[3].args
                if a isa AbstractString
                    push!(fields, String(strip(a)))
                end
            end
        end
        return nothing
    end
    return docs, fields
end

"""
    field_index(paths; root = REPO_ROOT) -> Dict{String, Int}

The number of fields across `paths` whose docstring is each prose text. A text that more than one
field uses must come from `field_dict`.
"""
function field_index(paths; root::AbstractString = REPO_ROOT)
    index = Dict{String, Int}()
    for p in paths
        for t in last(units(p; root = root))
            index[t] = get(index, t, 0) + 1
        end
    end
    return index
end

"""
    summary_sentence(text) -> String

The first sentence of the summary paragraph of a type docstring: the first paragraph after the
header, cut at the first full stop that a space or the end of the paragraph follows.
"""
function summary_sentence(text::AbstractString)
    para = String[]
    for l in split(text, '\n')
        # A hand-written header is an indented code block before the summary paragraph.
        if isempty(para) && occursin(r"^ {4,}\S", l)
            continue
        end
        if isempty(strip(l))
            if isempty(para)
                continue
            end
            break
        end
        push!(para, strip(l))
    end
    p = join(para, " ")
    m = match(r"^(.*?[.!?])(?:\s|$)", p)
    return m === nothing ? p : String(m.captures[1])
end

"""
    headings(text) -> Vector{String}

The top-level section headings of one docstring, outside its fenced blocks.
"""
function headings(text::AbstractString)
    s = replace(text, r"```.*?```"s => "")
    return [String(m.captures[1]) for m in eachmatch(r"(?m)^# (\S.*?)\s*$", s)]
end

"""
    out_of_order(hs) -> Bool

Whether the known sections `hs` break the order that the standard states.
"""
function out_of_order(hs)
    ranks = [SECTION_RANK[h] for h in hs if haskey(SECTION_RANK, h)]
    if !issorted(ranks)
        return true
    end
    i = findfirst(==("Interfaces"), hs)
    return !isnothing(i) && any(h -> h in ("Related", "References"), hs[1:(i - 1)])
end

"""
    count_structure!(row, docs, fields, index)

Add the structural counts of one source file to `row`.
"""
function count_structure!(row, docs, fields, index)
    for d in docs
        hs = headings(d.text)
        row["unknown_section"] += count(h -> !(h in KNOWN_SECTIONS), hs)
        row["section_order"] += out_of_order(hs)
        m = match(r"(?ms)^# Related[ \t]*\n(.*?)(?=^# |\z)", d.text)
        if !isnothing(m)
            row["related_unlinked"] += count(l -> occursin(ITEM, l) && !occursin("](", l),
                                             split(m.captures[1], '\n'))
        end
        if d.kind === :type
            row["no_typedef"] += !d.typedef
            s = summary_sentence(d.text)
            row["summary_link"] += occursin(SUMMARY_LINK, s)
            row["summary_long"] += length(s) > MAX_SUMMARY_CHARS
            row["summary_filler"] += occursin(SUMMARY_FILLER, s)
        end
    end
    row["field_prose_repeat"] += count(t -> get(index, t, 0) > 1, fields)
    return row
end

"""
    ProseLine

One line of docstring prose, with its kind: `:para` for a line of a paragraph, `:item` for a list
item, and `:table` for a row of a table. A table row is read for words and patterns, and never for
sentences.
"""
struct ProseLine
    text::String
    kind::Symbol
end

const ITEM = r"^\s*(?:[-*+]|\d+\.)\s+"

"""
    prose_lines(text) -> Vector{Union{ProseLine, Nothing}}

The prose of one docstring, line by line, with what the rule does not read removed. `nothing`
marks a paragraph break. The rule does not read a fenced block, an inline LaTeX expression, a code
span, the target of a link, a heading, the `# References` section, or an indented code block. An
inline code span becomes one word, `X`, because a sentence that names an identifier counts it.
"""
function prose_lines(text::AbstractString)
    s = replace(text, r"```.*?```"s => "\n\n")
    s = replace(s, r"``.*?``"s => " ")
    s = replace(s, r"`[^`\n]*`" => " X ")
    s = replace(s, r"\]\([^)\n]*\)" => "]")
    out = Union{ProseLine, Nothing}[]
    in_references = false
    in_list = false
    in_admonition = false
    for raw in split(s, '\n')
        l = rstrip(raw)
        if isempty(strip(l))
            push!(out, nothing)
            continue
        end
        if occursin(r"^#{1,6}\s", l)
            in_references = occursin(r"^#\s+References\b", l)
            in_list = false
            in_admonition = false
            push!(out, nothing)
            continue
        end
        if in_references
            continue
        end
        indented = occursin(r"^ {4,}", l)
        if occursin(r"^\s*!!!\s", l)
            in_admonition = true
            in_list = false
            push!(out, ProseLine(replace(l, r"^\s*!!!\s+\w+\s*" => ""), :para))
            continue
        end
        if occursin(ITEM, l)
            in_list = true
            push!(out, ProseLine(String(l), :item))
            continue
        end
        if indented && !(in_list || in_admonition)
            # An indented code block: a signature or a `# Constructors` block.
            continue
        end
        if !indented
            in_list = false
            in_admonition = false
        end
        kind = occursin(r"^\s*\|", l) ? :table : :para
        push!(out, ProseLine(String(l), kind))
    end
    return out
end

"""
    sentences(text) -> Vector{String}

The sentences of one paragraph or one list item. A sentence ends at a full stop, a question mark or
an exclamation mark that a space or the end of the text follows, unless an abbreviation such as
"e.g." ends there.
"""
function sentences(text::AbstractString)
    t = replace(text, ITEM => "")
    parts = String[]
    buf = IOBuffer()
    cs = collect(t)
    for (i, c) in pairs(cs)
        print(buf, c)
        if c in ('.', '!', '?') && (i == length(cs) || isspace(cs[i + 1]))
            cur = String(take!(buf))
            if occursin(ABBREVIATION, cur)
                print(buf, cur)
                continue
            end
            push!(parts, cur)
        end
    end
    push!(parts, String(take!(buf)))
    return [String(strip(p)) for p in parts if PageProse.word_count(p) > 0]
end

matches(re::Regex, s::AbstractString) = count(_ -> true, eachmatch(re, s))

function empty_row()
    return Dict{String, Int}(k => 0 for k in COLUMNS)
end

"""
    count_sentences!(row, ss)

Add the sentence counts of one paragraph or one list item to `row`.
"""
function count_sentences!(row, ss)
    for s in ss
        if PageProse.word_count(s) > MAX_SENTENCE_WORDS
            row["long_sentence"] += 1
        end
        if occursin(SO_OPENER, s)
            row["so_opener"] += 1
        end
    end
    return row
end

"""
    count_text!(row, text)

Add the counts of one docstring or one dictionary value to `row`.
"""
function count_text!(row, text::AbstractString)
    paragraph = String[]
    function close_paragraph!()
        if !isempty(paragraph)
            ss = sentences(join(paragraph, " "))
            if length(ss) > MAX_PARAGRAPH_SENTENCES
                row["long_paragraph"] += 1
            end
            count_sentences!(row, ss)
            empty!(paragraph)
        end
        return nothing
    end
    for pl in prose_lines(text)
        if isnothing(pl)
            close_paragraph!()
            continue
        end
        l = pl.text
        row[WORDS] += PageProse.word_count(l)
        for (k, re) in LINE_PATTERNS
            row[k] += matches(re, l)
        end
        row["bold_label"] += matches(PageProse.PATTERNS["bold_label"], l) +
                             matches(BOLD_SENTENCE, l)
        if pl.kind === :para
            push!(paragraph, l)
        else
            close_paragraph!()
            if pl.kind === :item
                count_sentences!(row, sentences(l))
            end
        end
    end
    close_paragraph!()
    return row
end

"""
    counts(path; root = REPO_ROOT, index = nothing) -> Dict{String, Int}

The row of one source file: each counted rule, and the prose word count. `index` is the
[`field_index`](@ref) of the library. When it is `nothing`, the function builds it from the sources
under `root` and `path`.
"""
function counts(path::AbstractString; root::AbstractString = REPO_ROOT, index = nothing)
    if isnothing(index)
        index = field_index(unique([sources(; root = root); path]); root = root)
    end
    row = empty_row()
    for t in texts(path; root = root)
        count_text!(row, t)
    end
    docs, fields = units(path; root = root)
    count_structure!(row, docs, fields, index)
    return row
end

"""
    sources(; root = REPO_ROOT) -> Vector{String}

Every `.jl` file under `src/` and `ext/`, as a repository path.
"""
function sources(; root::AbstractString = REPO_ROOT)
    acc = String[]
    for dir in ("src", "ext")
        top = joinpath(root, dir)
        if !(isdir(top))
            continue
        end
        for (d, _, fs) in walkdir(top), f in fs
            if endswith(f, ".jl")
                push!(acc, relpath(joinpath(d, f), root))
            end
        end
    end
    return sort!(acc)
end

"""
    measure(; root = REPO_ROOT) -> Dict{String, Dict{String, Int}}

One row per source file, keyed by the path that the baseline names.
"""
function measure(; root::AbstractString = REPO_ROOT)
    ps = sources(; root = root)
    index = field_index(ps; root = root)
    return Dict(p => counts(p; root = root, index = index) for p in ps)
end

binding(row) = Dict(k => row[k] for k in first.(COUNTED) if row[k] > 0)

"""
    row_text(path, row) -> String

The baseline line for one file. A count at zero is absent from the line, and `words` always
prints.
"""
function row_text(path::AbstractString, row)
    parts = ["$k = $(row[k])" for k in first.(COUNTED) if row[k] > 0]
    push!(parts, "$WORDS = $(row[WORDS])")
    return "\"$path\" = { " * join(parts, ", ") * " }"
end

"""
    rises(row, recorded) -> Vector{Pair{String, Pair{Int, Int}}}

Every column of one file that stands above its recorded ceiling, as `column => recorded => now`.
An absent column is a ceiling of zero.
"""
function rises(row, recorded)
    acc = Pair{String, Pair{Int, Int}}[]
    for k in first.(COUNTED)
        old = get(recorded, k, 0)
        if row[k] > old
            push!(acc, k => (old => row[k]))
        end
    end
    return acc
end

"""
    read_baseline(; root = REPO_ROOT) -> Dict{String, Dict{String, Int}}

The `[file]` table of the baseline, or an empty table when the file is absent.
"""
function read_baseline(; root::AbstractString = REPO_ROOT)
    path = joinpath(root, "code_health", NAME)
    if !(isfile(path))
        return Dict{String, Dict{String, Int}}()
    end
    data = TOML.parsefile(path)
    files = get(data, "file", Dict{String, Any}())
    return Dict{String, Dict{String, Int}}(k => Dict{String, Int}(kk => Int(vv)
                                                                  for (kk, vv) in v)
                                           for (k, v) in files)
end

# --- the commands ----------------------------------------------------------

"""
    baseline_text(m; root = REPO_ROOT) -> String

The whole baseline file, with one row per source file whose counted rules are not all at zero.
"""
function baseline_text(m; root::AbstractString = REPO_ROOT)
    io = IOBuffer()
    println(io, "# Generated by code_health/docstrings.jl. Do not edit by hand.")
    println(io,
            "# One row per source file under src/ or ext/ whose docstrings still carry a")
    println(io,
            "# counted rule of .github/instructions/julia-docstrings.instructions.md. A")
    println(io,
            "# count can fall and cannot rise, and a file whose every count is zero carries")
    println(io,
            "# no row. An absent count is zero. `words` is context and carries no limit.")
    println(io, "# ADR 0249.")
    println(io)
    println(io, "[provenance]")
    println(io, "julia = \"", VERSION, "\"")
    println(io, "commit = \"", PageProse.git_short_commit(; root = root), "\"")
    println(io)
    println(io, "[file]")
    for p in sort!(collect(keys(m)))
        if isempty(binding(m[p]))
            continue
        end
        println(io, row_text(p, m[p]))
    end
    return String(take!(io))
end

"""
    scan(paths; root = REPO_ROOT)

Print the counts of each source file in `paths`, and the row that the baseline carries for it. A
rewrite session runs this on its own files, before and after the rewrite.
"""
function scan(paths; root::AbstractString = REPO_ROOT)
    index = field_index(sources(; root = root); root = root)
    for p in paths
        full = isabspath(p) ? p : joinpath(root, p)
        rel = relpath(full, root)
        row = counts(rel; root = root, index = index)
        b = binding(row)
        if isempty(b)
            println(rel, ": every counted rule is at zero, over ", row[WORDS],
                    " prose words. It needs no row.")
        else
            println(rel, ": ", row[WORDS], " prose words, ",
                    join(["$k = $(b[k])" for k in first.(COUNTED) if haskey(b, k)], ", "))
            println("  ", row_text(rel, row))
        end
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    verb = isempty(ARGS) ? "scan" : ARGS[1]
    if verb == "refresh"
        write(joinpath(DIR, NAME), baseline_text(measure()))
        println("Refreshed code_health/", NAME, ".")
    elseif verb == "scan"
        scan(length(ARGS) > 1 ? ARGS[2:end] : sources())
    else
        println(stderr, "Usage: docstrings.jl [scan [file...] | refresh]")
        exit(2)
    end
end
