#!/usr/bin/env julia
#
# The conformance half of the sweep of ADR 0084, run BEFORE the commit rather than after it.
#
#     julia --project=code_health code_health/sweep_check.jl
#     julia --project=code_health code_health/sweep_check.jl --base origin/main
#     julia --project=code_health code_health/sweep_check.jl --file src/26_New.jl --fetch
#     julia --project=code_health code_health/sweep_check.jl --all
#
# It takes the files a branch added or changed under `src/` and `ext/`, and reports every duty the
# sweep places on them: the manifest row, the unit count, the child map, the coverage entry, the
# `include` line, a row in each gate baseline, the room left under the size ceiling, and — when the
# tracker is read — the state of the child map and whether a sub-issue already names the path. It
# prints the exact line to paste and the exact command to run for each failure, and it exits
# non-zero when one stands.
#
# **It measures. It writes nothing, and it touches no tracker.** `code_health/sweep_triage.jl`
# plans and `code_health/sweep_issues.sh` applies; this one only says what is owed.
#
# It is a convenience, never an Authority. Every rule it reports is owned elsewhere, and the report
# names the owner on every line:
#
#   the row, the unit count, the unit names
#   of a swept row, the child map          `test/test_45_sweep_census.jl`
#   the coverage entry                      ADR 0082, `code_health/coverage.jl`
#   the `include` line                      `test/test_47_alias_and_module_census.jl`
#   the `algorithm` floor of a swept row    `test/test_26_docs.jl`
#   a row in each gate baseline             ADR 0074, `code_health/<gate>.jl check`
#   the size ceiling                        ADR 0101, `code_health/size.jl check`
#   the sub-issue and the reopened map      ADR 0084, `code_health/sweep_triage.jl`
#   an added `struct`, `abstract type`,     `test/test_26_docs.jl` and
#   `export` or `public` (a note naming     `test/test_61_interfaces_section_census.jl`, which
#   `code_health/census_preview.jl`)        need the package loaded, so this check never runs them
#
# So a green run here is not a green build. It is the four steps of `CLAUDE.md` § *Functionality you
# add*, checked while they can still be done in the commit that owes them.

include(joinpath(@__DIR__, "CodeHealth.jl"))

using .CodeHealth
using TOML

# The five names below and the two printers are `CodeHealth`'s. `code_health/sweep_triage.jl` reads
# the same two files and writes into the same tracker, so a value written down twice is a value the
# two jobs can disagree about.
using .CodeHealth: SWEEP_UMBRELLA as UMBRELLA, SWEEP_LABEL as LABEL,
                   SWEEP_PLAN_DIR as PLAN_DIR, MANIFEST_PATH,
                   COVERAGE_BASELINE_PATH as COVERAGE_PATH, row_line, candidate_maps

const ENTRY_PATH = joinpath(CodeHealth.REPO_ROOT, "src", "PortfolioOptimisers.jl")

# --- what is in scope ------------------------------------------------------

"""
    in_scope(path) -> Bool

The sweep measures `src/` and `ext/` and nothing else, which is ADR 0072's scope and ADR 0074's row
set. A change to a test, to a document or to `code_health/` owes this check nothing.
"""
function in_scope(path::AbstractString)
    return endswith(path, ".jl") && any(r -> startswith(path, r), CodeHealth.MEASURED_ROOTS)
end

"""
    git_lines(args...) -> Vector{String}

Run `git` in the repository root and split its output on newlines. An empty answer is an empty
vector, never a vector holding one empty string.
"""
function git_lines(args::Cmd)
    out = read(Cmd(args; dir = CodeHealth.REPO_ROOT), String)
    return String.(filter!(!isempty, split(out, '\n')))
end

"""
    changed_files(base) -> Vector{String}, String

Every file in scope that this branch touches: the ones it changed since its merge-base with `base`,
the ones staged or edited in the working tree, and the untracked ones.

The untracked half is the reason this cannot be a `git diff` alone. **A brand-new file is exactly
the case the sweep is aimed at**, and until it is added it appears in no diff at all.

`base` falls back when the ref does not resolve, so a fresh clone or a detached checkout still
reports something rather than throwing. The ref actually used is returned, so the report can name
it and the reader can tell a fallback from a choice.
"""
function changed_files(base::AbstractString)
    ref = resolve_base(base)
    # `branch_files` diffs from the merge-base. A sibling commit that landed on `base` after this
    # branch started is not a change of this branch, and a diff against `base` itself names it.
    return filter!(in_scope, CodeHealth.branch_files(ref)), ref
end

"""
    resolve_base(base) -> String

`base` when the ref resolves, and `HEAD` when it does not.
"""
function resolve_base(base::AbstractString)
    ok = try
        success(Cmd(`git rev-parse --verify --quiet $base`; dir = CodeHealth.REPO_ROOT))
    catch
        false
    end
    return ok ? String(base) : "HEAD"
end

"""
    merge_base(ref) -> String

The commit this branch shares with `ref`, which is where [`changed_files`](@ref) starts its diff.
"""
merge_base(ref::AbstractString) = only(git_lines(`git merge-base $ref HEAD`))

# --- the gate baselines ----------------------------------------------------

# `size.jl` owns the count of code lines and the ceiling, so the headroom printed here is the number
# the size ratchet reads. It shares the one `CodeHealth` module this script included.
module SizeGate
include(joinpath(@__DIR__, "size.jl"))
end

"""
    GATE_BASELINES

The generated baselines that name every file in scope. ADR 0074's set equality fails a gate whose
baseline has no row for a file, and a new file owes a row in each. CI meets them one gate at a
time, and JET last, so the check names them all before the first gate runs.
"""
const GATE_BASELINES = ["size" => "size_baseline.toml",
                        "complexity" => "complexity_baseline.toml",
                        "perf" => "perf_baseline.toml", "jet" => "jet_baseline.toml"]

"""
    gate_rows(name, table) -> Vector{Dict}

The row tables of one parsed baseline: `[file]`, or `[run.<run>.file]` for every run of JET.
"""
function gate_rows(name::AbstractString, table)
    if name == "jet"
        return [get(r, "file", Dict{String, Any}())
                for r in values(get(table, "run", Dict()))]
    end
    return [get(table, "file", Dict{String, Any}())]
end

"""
The headroom under which a file's size is a note rather than an all-clear: a split planned before
the edit costs less than a split found after the tests ran.
"""
const SIZE_MARGIN = 50

"""
    check_gates(path, baselines, limit) -> Vector{Finding}

The duties the code-health gates place on one file: a row in each of [`GATE_BASELINES`](@ref), and
code lines at or under the ceiling of the size ratchet. The size line always prints, with the
headroom, so a branch that will add units to the file sees the room it has before it writes them.
"""
function check_gates(path, baselines, limit::Integer)
    fs = Finding[]
    missing_in = [name
                  for (name, table) in baselines
                  if any(rows -> !(haskey(rows, path)), gate_rows(name, table))]
    if !(isempty(missing_in))
        # A gate measures the files `git ls-files` names, so an untracked file gets no row from a
        # refresh. Stage it first.
        push!(fs,
              Finding(:fail,
                      "no row in the $(join(missing_in, ", ")) baseline(s). Stage the file " *
                      "(`git add $path`), then record each row, JET last:",
                      ["julia --project=code_health code_health/$name.jl refresh --files $path"
                       for name in missing_in]))
    end
    code = SizeGate.line_counts(joinpath(CodeHealth.REPO_ROOT, path))["code"]
    size_row = get(only(gate_rows("size", Dict(baselines)["size"])), path, nothing)
    cap = SizeGate.ceiling(size_row, limit)
    if code > cap
        push!(fs,
              Finding(:fail,
                      "size: $code code lines, over the ceiling of $cap. The size ratchet fails.",
                      ["Split the file, and give the new file its own manifest and baseline rows."]))
    elseif cap - code < SIZE_MARGIN
        push!(fs,
              Finding(:note, "size: $code of $cap code lines, $(cap - code) to spare.",
                      ["Plan the split before you add units, not after the tests."]))
    else
        push!(fs, Finding(:ok, "size: $code of $cap code lines, $(cap - code) to spare."))
    end
    return fs
end

# --- the censuses that need the package loaded ------------------------------

"""
    PACKAGE_CENSUS_COMMAND

The command that runs, ahead of their test files, the two censuses that only the loaded package
can answer. `code_health/census_preview.jl` says why each one needs the module, and which code it
reuses for each.
"""
const PACKAGE_CENSUS_COMMAND = "julia -t 1 --project=test code_health/census_preview.jl"

"""
    DECLARATION_RES

An added line that declares what the two package-level censuses read: a `struct` (a new Choice for
the Capability Catalogue, and a concrete member that obliges its supertype to an `# Interfaces`
section), an `abstract type` (which owes the section once a concrete type subtypes it), and an
`export` or `public` line (which puts an existing concrete type on the Choice Surface).

A regular expression on the diff rather than a parse: the diff is what says the branch ADDED the
declaration, and this check only decides whether to name a command. The two test files keep the
verdict.
"""
const DECLARATION_RES = [r"^\+\s*(?:@\w+\s+)*(?:mutable\s+)?struct\s+([A-Za-z_]\w*)" => "struct",
                         r"^\+\s*abstract\s+type\s+([A-Za-z_]\w*)" => "abstract type",
                         r"^\+\s*(export|public)\s" => "line"]

"""
    declarations_in(diff_lines) -> Vector{String}

The declarations of [`DECLARATION_RES`](@ref) on the added lines of a unified diff, each named once,
as `struct Foo` or as an `export` line, with the backticks. A removed line, a context line and
the `+++` header name nothing.
"""
function declarations_in(diff_lines)
    out = String[]
    for l in diff_lines, (re, kind) in DECLARATION_RES
        if startswith(l, "+++")
            continue
        end
        m = match(re, l)
        if m !== nothing
            word = m.captures[1]
            push!(out, if kind == "line"
                      "$(word == "export" ? "an" : "a") `$word` line"
                  else
                      "`$kind $word`"
                  end)
        end
    end
    return unique!(out)
end

"""
    added_declarations(path, base) -> Vector{String}

[`declarations_in`](@ref) the lines this branch adds to one file since `base`, the merge-base: the
committed, staged and unstaged edits of a tracked file, and every line of an untracked one.
"""
function added_declarations(path::AbstractString, base::AbstractString)
    tracked = success(pipeline(Cmd(`git ls-files --error-unmatch -- $path`;
                                   dir = CodeHealth.REPO_ROOT); stdout = devnull,
                               stderr = devnull))
    if tracked
        return declarations_in(git_lines(`git diff --no-renames --unified=0 $base -- $path`))
    end
    return declarations_in("+" * l for l in eachline(joinpath(CodeHealth.REPO_ROOT, path)))
end

"""
    check_package_censuses(path, base) -> Vector{Finding}

A `:note` when the branch adds a declaration to `path` that `test/test_26_docs.jl` ("every choice
is catalogued") or `test/test_61_interfaces_section_census.jl` reads. Both need the package loaded,
which this check never does, so it names the command that runs the two of them. It costs the
package load and about 35 s more, where the two test files cost about 225 s. Nothing for a file
that adds none.
"""
function check_package_censuses(path::AbstractString, base::AbstractString)
    decls = added_declarations(path, base)
    if isempty(decls)
        return Finding[]
    end
    shown = length(decls) > 4 ? [decls[1:4]; "$(length(decls) - 4) more"] : decls
    return [Finding(:note,
                    "adds $(join(shown, ", ")), which two censuses read with the package loaded:",
                    ["`test/test_26_docs.jl` \"every choice is catalogued\", and",
                     "`test/test_61_interfaces_section_census.jl`. Run both before the tests:",
                     "  $PACKAGE_CENSUS_COMMAND"])]
end

# --- the tracker, when it was read -----------------------------------------

"""
    Tracker

What the two dumps say, reduced to what this check reads: the child maps by number, whether the
umbrella is open, and the sweep issues as number, open-flag and title.

`nothing` for the whole struct means the tracker was not read. That is a normal outcome, not a
failure: the manifest half of the check needs no network and must still run when `gh` is absent or
unauthenticated.
"""
struct Tracker
    maps::Dict{Int, Tuple{Int, Bool, String}}
    umbrella_open::Union{Bool, Nothing}
    issues::Vector{Tuple{Int, Bool, String}}
end

function read_tsv(path::AbstractString)
    out = Tuple{Int, Bool, String}[]
    if !(isfile(path))
        return out
    end
    for line in eachline(path)
        if isempty(strip(line))
            continue
        end
        parts = split(line, '\t')
        if !(length(parts) == 3)
            error("$path holds a line with $(length(parts)) fields, not 3: " * repr(line))
        end
        push!(out, (parse(Int, parts[1]), uppercase(parts[2]) == "OPEN", String(parts[3])))
    end
    return out
end

"""
    read_tracker(maps_path, existing_path) -> Union{Tracker, Nothing}

The two dumps `code_health/sweep_issues.sh dump` writes, read the way
`code_health/sweep_triage.jl` reads them: the child maps are the titles that read
`Child map <n>: <name>`, and the umbrella is read by number.

An absent maps dump returns `nothing`, so the caller reports the tracker as unread rather than
reporting every child map as missing.
"""
function read_tracker(maps_path::AbstractString, existing_path::AbstractString)
    if !(isfile(maps_path))
        return nothing
    end
    maps = Dict{Int, Tuple{Int, Bool, String}}()
    umbrella = nothing
    for (issue, isopen, title) in read_tsv(maps_path)
        if issue == UMBRELLA
            umbrella = isopen
            continue
        end
        m = match(r"^Child map (\d+): (.+)$", title)
        if m === nothing
            continue
        end
        maps[parse(Int, m.captures[1])] = (issue, isopen, String(m.captures[2]))
    end
    return Tracker(maps, umbrella, read_tsv(existing_path))
end

# --- the findings ----------------------------------------------------------

"""
    Finding

One line of the report: its level, its text, and the lines that follow it indented.

`:fail` is a duty the file owes and does not meet, and one of them makes the run exit non-zero.
`:note` is a duty the check cannot settle by itself — a coverage entry it has not measured, a
tracker it did not read — and it never fails the run. Reporting a duty the check cannot measure as
a failure would teach the reader to ignore the level.
"""
struct Finding
    level::Symbol
    text::String
    detail::Vector{String}
end

Finding(level, text) = Finding(level, text, String[])

const OWES = Dict(:fail => "[fail]", :note => "[note]", :ok => "[ ok ]")

function print_findings(io::IO, path, fs)
    println(io, path)
    for f in fs
        println(io, "  ", OWES[f.level], " ", f.text)
        for d in f.detail
            println(io, "         ", d)
        end
    end
    println(io)
    return nothing
end

"""
    SWEPT_ADDITION

What a unit added to, or replaced in, a file whose row reads `swept = true` owes, which is ADR 0148
§ *Amendment (2026-09-24)* and issue #1310: the commit sweeps the new units itself, and it files no
sub-issue. A sub-issue would record nothing that the commit does not, and
`code_health/sweep_triage.jl` refuses to plan a swept row.
"""
const SWEPT_ADDITION = ["The row keeps `swept = true`, so the new units meet the swept standard in",
                        "this commit, and no sub-issue is owed (ADR 0148). A commit that cannot",
                        "meet it sets `swept = false`, drops `algorithm` and `bindings`, and takes",
                        "steps 3 and 4 as an addition to an unswept file does."]

"""
    check_file(path, rows, map_names, coverage, entry, tracker, exempted, survey) -> Vector{Finding}

Every duty the sweep places on one file, in the order a person meets them.

 1. The row exists. Without it `test/test_45_sweep_census.jl` reds the build, and the whole rest of
    the check has nothing to read.
 2. The row's `units` matches the file. This is the check that catches the case the rule is really
    aimed at: a type or a function added to an EXISTING file, which already has a row. On a swept
    row the `bindings` list must match too, which catches a unit REPLACED one for one (#1065).
 3. The row's `map` is a child map that `[map]` lists, and the `swept` flag is a Bool.
 4. A swept row carries `algorithm`, which `test/test_26_docs.jl` holds as a floor, and `bindings`,
    which `test/test_45_sweep_census.jl` compares. An unswept row carries neither. The measured
    `# Algorithm` count may not fall below the floor, and a printed row carries the measured count,
    never the recorded one (#1491).
 5. The file has a coverage row, or it is new and enters under ADR 0082's rule.
 6. A file under `src/` is `include`d by `src/PortfolioOptimisers.jl` exactly once.
 7. The child map is open, and a sub-issue names the path. Both need the tracker.
"""
function check_file(path, rows, map_names, coverage, entry, tracker, exempted, survey)
    fs = Finding[]
    measured = CodeHealth.documented_units(joinpath(CodeHealth.REPO_ROOT, path))
    row = get(rows, path, nothing)

    if row === nothing
        cands = candidate_maps(rows, map_names, path)
        detail = String[]
        if length(cands) == 1
            m = only(cands)
            push!(detail, row_line(path, m, measured, false))
            push!(detail,
                  "map $m: $(map_names[string(m)]) — the only map this directory uses")
        else
            push!(detail, row_line(path, "?", measured, false))
            push!(detail, "The directory offers no single map. Choose by subject:")
            for m in cands
                push!(detail, "  map $m: $(map_names[string(m)])")
            end
        end
        push!(fs,
              Finding(:fail,
                      "no row in `code_health/sweep_manifest.toml`. Paste this one, and pick `map`:",
                      detail))
        # Everything below reads the row, so there is nothing more to say about this file until it
        # has one. Saying it anyway would bury the one thing the reader must do first.
        return fs
    end

    bindings = CodeHealth.documented_bindings(joinpath(CodeHealth.REPO_ROOT, path))
    swept = row["swept"] === true
    # The count `test/test_26_docs.jl` holds as a floor, measured by the same function. A row
    # printed with the recorded count would hide a section the addition brought (#1491).
    algorithm = if swept
        CodeHealth.algorithm_sections(joinpath(CodeHealth.REPO_ROOT, path))
    else
        nothing
    end
    if !(row["units"] == measured)
        push!(fs,
              Finding(:fail,
                      "the unit count moved: $(row["units"]) -> $measured. Record it:",
                      [row_line(path, row["map"], measured, row["swept"]; algorithm,
                                bindings = swept ? bindings : nothing);
                       if swept
                           SWEPT_ADDITION
                       else
                           ["A documented unit joined this file, so it joins the file's child map too."]
                       end]))
    elseif swept && haskey(row, "bindings") && !(sort(String.(row["bindings"])) == bindings)
        # The count sees an addition and a deletion, and not a REPLACEMENT: issue #1065. The
        # names do, and `test/test_45_sweep_census.jl` compares them on a swept row.
        push!(fs,
              Finding(:fail,
                      "the unit set moved under a swept row: $measured unit(s), and not the ones " *
                      "the row records. Record the new list:",
                      [row_line(path, row["map"], measured, true; algorithm, bindings);
                       SWEPT_ADDITION]))
    else
        push!(fs, Finding(:ok, "the row is current: $measured unit(s), map $(row["map"])."))
    end

    if !(haskey(map_names, string(row["map"])))
        push!(fs,
              Finding(:fail,
                      "the row names map $(row["map"]), which `[map]` does not list.",
                      String[]))
    end
    if !(row["swept"] isa Bool)
        push!(fs,
              Finding(:fail, "`swept` is not a Bool, so a later gate reads it as true."))
    end
    if swept && haskey(row, "algorithm") && algorithm < row["algorithm"]
        push!(fs,
              Finding(:fail,
                      "the `# Algorithm` count fell: $(row["algorithm"]) -> $algorithm.",
                      ["`test/test_26_docs.jl` holds the recorded count as a floor. Restore the",
                       "section, or lower the count in the commit that removes it:",
                       row_line(path, row["map"], measured, true; algorithm, bindings)]))
    end
    if swept && !(haskey(row, "algorithm"))
        push!(fs,
              Finding(:fail, "the row reads `swept = true` and carries no `algorithm` key.",
                      ["`test/test_26_docs.jl` holds that count as a floor and demands the key:",
                       row_line(path, row["map"], measured, true; algorithm, bindings)]))
    elseif swept && !(haskey(row, "bindings"))
        push!(fs,
              Finding(:fail, "the row reads `swept = true` and carries no `bindings` list.",
                      ["`test/test_45_sweep_census.jl` compares that list and demands it:",
                       row_line(path, row["map"], measured, true; algorithm, bindings)]))
    elseif !swept && haskey(row, "bindings")
        push!(fs,
              Finding(:fail, "the row reads `swept = false` and carries a `bindings` list.",
                      ["Only a swept row records one. `test/test_45_sweep_census.jl` refuses it:",
                       row_line(path, row["map"], measured, false)]))
    elseif swept
        raise = if algorithm > row["algorithm"]
            ["The measured count is above the floor. Raise the floor in this commit:",
             row_line(path, row["map"], measured, true; algorithm, bindings)]
        else
            String[]
        end
        push!(fs,
              Finding(:note,
                      "this file is SWEPT, so the addition meets the swept standard now.",
                      vcat(["`# Algorithm` floor: $(row["algorithm"]), measured: $algorithm.",
                            "A new unit that carries the section raises it, in this commit. No",
                            "`# Details` section, a `Where:` bullet interpolates `math_dict`, and a",
                            "dispatch alias carries `# Related`. `test/test_26_docs.jl` holds all four."],
                           raise)))
    end

    cov = get(coverage, path, nothing)
    if cov === nothing
        push!(fs,
              Finding(:note,
                      "no row in `code_health/coverage_baseline.toml`, so it is new to the gate.",
                      ["ADR 0082: an added file enters with EVERY line covered, or with a named",
                       "Coverage Exemption in `code_health/rulings.toml`."]))
    elseif cov["misses"] > 0 && !(path in exempted)
        push!(fs,
              Finding(:note,
                      "the baseline records $(cov["misses"]) miss(es) of $(cov["lines"]) line(s).",
                      ["The gate ratchets that number. An addition may not raise it."]))
    end

    # The entry file includes every OTHER file under `src/`, so it is the one path with no line of
    # its own to find. `test/test_47_alias_and_module_census.jl` draws the same exception.
    if startswith(path, "src/") && !(path == "src/PortfolioOptimisers.jl")
        n = count(l -> strip(l) == path_include(path), split(entry, '\n'))
        if !(n == 1)
            push!(fs,
                  Finding(:fail,
                          "`src/PortfolioOptimisers.jl` holds $n `include` line(s) for it, not 1.",
                          ["`test/test_47_alias_and_module_census.jl` demands exactly one.",
                           "Add `$(path_include(path))` in the load order the file needs."]))
        end
    end

    append!(fs, check_tracker(path, row, map_names, tracker, survey))
    return fs
end

"""
    path_include(path) -> String

The `include` call a file under `src/` is named by, as `src/PortfolioOptimisers.jl` writes it. The
entry file includes by a path relative to `src/`, so the `src/` prefix is dropped.
"""
function path_include(path::AbstractString)
    return string("include(\"", path[(length("src/") + 1):end], "\")")
end

"""
    check_tracker(path, row, map_names, tracker, survey) -> Vector{Finding}

Steps 3 and 4 of `CLAUDE.md` § *Functionality you add*, which no Julia test can reach: reopen the
child map and the umbrella, and open one sub-issue for the file.

An unread tracker is reported once as a `:note` naming the flag that reads it. A row that reads
`swept = true` owes no sub-issue, so nothing is reported for it. That holds after an addition too:
the commit that adds a unit to a swept file sweeps it in the same commit (ADR 0148).

**A missing sub-issue is a failure for a file the branch touched, and a note under `--all`.** The
rule of ADR 0084 is about a late addition: a file that joined the library after its child map was
charted. The default scope and `--file` hold exactly such files, because the caller is asserting
that this branch added or changed them. `--all` is a survey of the whole manifest, and there most
unswept files are the standing backlog of an open child map, which the sweeper files as the map
progresses and which owes no ticket of its own. Reporting that backlog as a failure would teach the
reader to ignore the level.

A CLOSED child map is a failure in every scope. That is ADR 0084's own trigger, and it does not
depend on how the file entered the manifest.
"""
function check_tracker(path, row, map_names, tracker, survey)
    if row["swept"] === true
        return Finding[]
    end
    if tracker === nothing
        return [Finding(:note, "the tracker was not read, so steps 3 and 4 are unchecked.",
                        ["Re-run with `--fetch` to read the child map's state and the",
                         "sub-issues that name this path."])]
    end
    m = get(tracker.maps, row["map"], nothing)
    if m === nothing
        return [Finding(:fail,
                        "the tracker holds no issue titled " *
                        "\"Child map $(row["map"]): $(get(map_names, string(row["map"]), "?"))\".",
                        ["`code_health/sweep_triage.jl` throws on this, and files nothing."])]
    end
    issue, isopen, _ = m
    fs = Finding[]
    if !(isopen)
        push!(fs,
              Finding(:fail, "child map #$issue is CLOSED, and this file joins it.",
                      ["Reopen #$issue and #$UMBRELLA, then file the sub-issue."]))
    end
    filed = any(e -> e[2] && CodeHealth.names_path(e[3], path), tracker.issues)
    if !(filed)
        push!(fs,
              Finding(survey ? :note : :fail, "no open `$LABEL` issue names this path.",
                      [if survey
                           "An addition owes one. The standing backlog of an open map does not."
                       else
                           "The branch touches this file, so file it now with the " *
                           "`sweep-file-issues` skill, even when the gap predates the branch:"
                       end, "  julia --project=code_health code_health/sweep_triage.jl \\",
                       "    --fetch --file $path",
                       "  code_health/sweep_issues.sh apply --dry-run",
                       "  code_health/sweep_issues.sh apply"]))
    else
        push!(fs, Finding(:ok, "an open `$LABEL` issue already names it."))
    end
    return fs
end

"""
    check_titles(tracker, paths, elsewhere, left) -> Vector{Finding}

One failure for each open sweep issue whose title names a `.jl` file that neither `paths` nor
`elsewhere` holds, which `CodeHealth.stale_titles` finds, and that `left` says this tree held: the
file moved or left, so the title is stale. A title of a path that `left` refuses is the ticket of a
file that never landed here, and one note lists them all (#2595). `left` defaults to `Returns(true)`,
and `main` passes `CodeHealth.held_in_history`. Such a title hides its file from `check_tracker` and from
`code_health/sweep_triage.jl`, so every answer about a missing sub-issue is in doubt until it is
retitled (#1755).

It is a failure in every scope, as a closed child map is. A stale title is a defect of the tracker,
not the standing backlog of a map.

One note for each branch or worktree of `elsewhere`, with the paths that `CodeHealth.rows_elsewhere`
found there. Such a title names a row that did not land here yet, so it is correct (#2261).
"""
function check_titles(tracker, paths, elsewhere = Dict{String, String}(),
                      left = Returns(true))
    if tracker === nothing
        return Finding[]
    end
    known = union(paths, keys(elsewhere))
    fs = Finding[]
    foreign = Pair{Int, String}[]
    for (n, title, bad) in CodeHealth.stale_titles(tracker.issues, known)
        if any(left, bad)
            push!(fs,
                  Finding(:fail,
                          "issue #$n names $(join(("`$t`" for t in bad), ", ")), " *
                          "which is not a path of the manifest.",
                          ["Its title: $title",
                           "Retitle it to name the current path of every file it sweeps. If a file",
                           "moved, this is its ticket: do not file a second one. If another branch",
                           "added the file, run `git fetch origin` and then this check again."]))
        else
            push!(foreign, n => join(("`$t`" for t in bad), ", "))
        end
    end
    if !(isempty(foreign))
        push!(fs,
              Finding(:note,
                      "$(length(foreign)) open `$LABEL` issue(s) name a path that no manifest holds " *
                      "and that this history never held.",
                      ["Each is the ticket of a file that did not land here, so this check does not " *
                       "refuse it (#2595). A shallow clone cannot tell a moved file from one that " *
                       "never landed.";
                       ["#$n: $t" for (n, t) in foreign]]))
    end
    for (place, held) in CodeHealth.by_place(elsewhere)
        push!(fs,
              Finding(:note,
                      "the open `$LABEL` issues name $(length(held)) row(s) of the $place.",
                      ["If one is the new path of a file of this checkout, file no second issue.";
                       held]))
    end
    return fs
end

# --- the command line ------------------------------------------------------

struct Options
    base::String
    files::Vector{String}
    all::Bool
    fetch::Bool
    out::String
end

const USAGE = """
usage: sweep_check.jl [--base <ref>] [--file <path>]... [--all] [--fetch] [--out <dir>]

  --base <ref>  the ref the branch is measured against. Default: the landing base of
                ADR 0240, which `code_health/gate_stamp.sh base` prints.
  --file <path> check this path, whatever the diff says. Repeatable.
  --all         check every file under `src/` and `ext/`.
  --fetch       read the tracker too, through `code_health/sweep_issues.sh dump`.
  --out <dir>   where the dumps are read and written. Default: code_health/_sweep.
"""

function parse_options(args)
    base = readchomp(Cmd(`bash $(joinpath(@__DIR__, "gate_stamp.sh")) base`;
                         dir = dirname(@__DIR__)))
    all, fetch, out = false, false, PLAN_DIR
    files = String[]
    i = 1
    while i <= length(args)
        a = args[i]
        if a == "--all"
            all = true
            i += 1
        elseif a == "--fetch"
            fetch = true
            i += 1
        elseif a in ("--base", "--file", "--out") && i < length(args)
            if a == "--base"
                (base = args[i + 1])
            elseif a == "--file"
                push!(files, args[i + 1])
            else
                (out = args[i + 1])
            end
            i += 2
        else
            error(USAGE)
        end
    end
    return Options(base, files, all, fetch, out)
end

"""
    coverage_exempted(rulings) -> Set{String}

The files that hold at least one Coverage Exemption. The check reports a standing miss count as a
note, and a file whose misses are all exempted has nothing to report at all.
"""
function coverage_exempted(rulings)
    out = Set{String}()
    for e in get(rulings, "coverage_exemption", Any[])
        if haskey(e, "path")
            push!(out, e["path"])
        end
    end
    return out
end

function main(args)
    opts = parse_options(args)

    manifest = CodeHealth.read_toml(MANIFEST_PATH)
    rows = get(manifest, "file", Dict{String, Any}())
    map_names = get(manifest, "map", Dict{String, Any}())
    coverage = get(CodeHealth.read_toml(COVERAGE_PATH), "file", Dict{String, Any}())
    exempted = coverage_exempted(CodeHealth.read_toml(CodeHealth.RULINGS_PATH))
    entry = read(ENTRY_PATH, String)

    # The tracker is read ONLY when this run fetched it. A dump left in the plan directory by an
    # earlier run answers every question with the state of that earlier day, and it answers it
    # silently. A stale answer about an open issue is worse than no answer.
    tracker = nothing
    if opts.fetch
        mkpath(opts.out)
        run(`bash $(joinpath(CodeHealth.DIR, "sweep_issues.sh")) dump --out $(opts.out)`)
        tracker = read_tracker(joinpath(opts.out, "maps.tsv"),
                               joinpath(opts.out, "existing.tsv"))
    end

    named = opts.all || !(isempty(opts.files))
    scope, ref = if opts.all
        sort(collect(keys(rows))), "the whole manifest"
    elseif !(isempty(opts.files))
        sort(opts.files), "the paths named"
    else
        changed_files(opts.base)
    end
    # A path named with `--file` is taken on trust, but a path that does not exist can only be a
    # typo, and measuring it would throw inside the unit counter with no useful message. A path
    # the *diff* reports and the checkout does not hold is a **deletion**, which is a legitimate
    # change: it owes its stale rows removed rather than its units counted, so it is named and
    # dropped from the scope rather than measured.
    gone = filter(f -> !(isfile(joinpath(CodeHealth.REPO_ROOT, f))), scope)
    if named
        for f in gone
            error("`$f` is not a file in this checkout.")
        end
    elseif !(isempty(gone))
        scope = filter(f -> !(f in gone), scope)
        println("Deleted, so not measured: ", join(gone, ", "), ".")
        println("A deleted file owes its row removed from `code_health/sweep_manifest.toml` and from the complexity, coverage, expansion, JET and size baselines.\n")
    end

    println("The sweep conformance check. ", length(scope), " file(s) in scope, against ",
            ref, ".")
    println("Rules: `CLAUDE.md` § Functionality you add, ADR 0084, ADR 0082.\n")

    if isempty(scope)
        println("No file under `src/` or `ext/` changed, so the sweep is owed nothing.")
        return 0
    end

    baselines = [name => CodeHealth.read_toml(joinpath(CodeHealth.DIR, file))
                 for (name, file) in GATE_BASELINES]
    limit = SizeGate.code_limit(CodeHealth.read_rulings())
    # A survey of the whole manifest asserts no addition, so it names no package census. Every
    # other scope reads what the branch added since its merge-base with `--base`.
    base = opts.all ? nothing : merge_base(resolve_base(opts.base))
    failures = 0
    censused = 0
    # Every `[fail]` with its path, repeated at the end: a reader who reads the tail of a long
    # report, as a session does, then still sees each one with its command.
    unmet = Pair{String, Finding}[]
    elsewhere = if tracker === nothing
        Dict{String, String}()
    else
        CodeHealth.rows_elsewhere(tracker.issues, keys(rows))
    end
    titles = check_titles(tracker, keys(rows), elsewhere, CodeHealth.held_in_history)
    if !(isempty(titles))
        stale = filter(x -> x.level === :fail, titles)
        failures += length(stale)
        append!(unmet, ["the open `$LABEL` issues" => s for s in stale])
        print_findings(stdout, "the open `$LABEL` issues", titles)
    end
    for f in scope
        fs = check_file(f, rows, map_names, coverage, entry, tracker, exempted, opts.all)
        append!(fs, check_gates(f, baselines, limit))
        if base !== nothing
            pc = check_package_censuses(f, base)
            censused += length(pc)
            append!(fs, pc)
        end
        failures += count(x -> x.level === :fail, fs)
        append!(unmet, [f => x for x in fs if x.level === :fail])
        print_findings(stdout, f, fs)
    end
    if censused > 0
        println("$censused file(s) add a declaration that `test/test_26_docs.jl` and")
        println("`test/test_61_interfaces_section_census.jl` read. Both need the package loaded, so this")
        println("check cannot answer them. Run them now, before the two test files (about 225 s):")
        println("  ", PACKAGE_CENSUS_COMMAND, "\n")
    end

    if failures == 0
        println("Every file in scope meets the four steps this check can measure.")
        if tracker === nothing
            println("The tracker was not read. `--fetch` checks steps 3 and 4.")
        end
        return 0
    end
    println(failures, " duty(ies) unmet. The four steps, from `CLAUDE.md`:\n")
    println("  1. Add or correct the file's row in `code_health/sweep_manifest.toml`, `swept = false`.")
    println("  2. Cover every line of a new file, or give it a Coverage Exemption (ADR 0082).")
    println("  3. Reopen the child map that owns the file, and reopen #", UMBRELLA, ".")
    println("  4. Open one sub-issue of that child map for the addition.")
    println("\nA row that reads `swept = true` owes steps 1 and 2 only. Its new units meet the")
    println("swept standard in the same commit (ADR 0148).")
    println("\nA new file also owes a row in the size, complexity, perf and JET baselines, and every")
    println("file stays under the ceiling of the size ratchet. Each `[fail]` above names the command.")
    println("\nSteps 3 and 4:  julia --project=code_health code_health/sweep_triage.jl \\")
    println("                  --fetch --file <path>")
    println("                code_health/sweep_issues.sh apply")
    println("\nThe unmet duties again, each with its command:\n")
    for (path, x) in unmet
        print_findings(stdout, path, [x])
    end
    println("UNMET: ", failures)
    return 1
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(main(ARGS))
end
