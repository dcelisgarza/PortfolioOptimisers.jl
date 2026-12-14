#!/usr/bin/env julia
#
# The deciding half of the scheduled sweep job of ADR 0084.
#
#     julia --project=code_health code_health/sweep_triage.jl --maps <tsv> --existing <tsv>
#     julia --project=code_health code_health/sweep_triage.jl --fetch
#     julia --project=code_health code_health/sweep_triage.jl --fetch --file src/26_New.jl
#
# It reconciles `code_health/sweep_manifest.toml` against the tracker, finds every file whose row still reads
# `swept = false` under a CLOSED child map of #404, and writes a plan: the maps to reopen and the
# sub-issues to open. **It opens nothing, it reopens nothing and it writes no row.** The tracker is
# read and written by `code_health/sweep_issues.sh`, so every decision this job makes lives here,
# in one place a person can run and read.
#
# Three ways to run it, and all three take the same code path to the same plan:
#
#   - The weekly job. `.github/workflows/Sweep.yml` dumps the tracker, runs this, and applies.
#   - By hand, whole. `--fetch` dumps the tracker itself, so no argument is needed at all. Follow
#     it with `code_health/sweep_issues.sh apply --dry-run`, then without the flag.
#   - By hand, one file. `--file <path>` plans that path whatever the state of its child map. This
#     is the one thing the weekly job cannot do, and the case it cannot reach: a forgotten step 4
#     under an OPEN child map. ADR 0084's amendment of 2026-08-31 records it.
#
# It is a sibling of `triage.jl`, not a fifth instrument. The four instruments measure the tree and
# hold a baseline; this one measures nothing. It reads two committed files and a dump of the
# tracker, so it needs no package instantiate: `CodeHealth.jl` loads only `TOML`, which is stdlib.
#
# There is no `READY` file here. `triage.jl` writes one because `--no-jet` succeeds while producing
# a plan that must not be filed. This job has no such half-measured state: it either reconciles the
# manifest against the tracker and writes a plan, or it throws and writes none.

include(joinpath(@__DIR__, "CodeHealth.jl"))

using .CodeHealth
using TOML

# The five names below are `CodeHealth`'s. `code_health/sweep_check.jl` runs the same reconciliation
# before the commit, so a value written down twice is a value the two jobs can disagree about.
using .CodeHealth: SWEEP_UMBRELLA as UMBRELLA, SWEEP_LABEL as LABEL,
                   SWEEP_PLAN_DIR as PLAN_DIR, MANIFEST_PATH,
                   COVERAGE_BASELINE_PATH as COVERAGE_PATH

# --- the tracker's side, as data -------------------------------------------

"""
    ChildMap

One child map of #404: the number the manifest's `[map]` table uses, the issue that carries it, its
state, and its name.

**The issue number is read from the tracker, not from a committed file.** The job must know whether
the map is open, and only the tracker holds that, so the dump is needed whatever else is written
down. Keying it by the number in the title costs nothing more, and it cannot go stale the way a
committed table of thirteen issue numbers can.
"""
struct ChildMap
    number::Int
    issue::Int
    open::Bool
    name::String
end

"""
    read_maps(path) -> Dict{String, ChildMap}, Union{Bool, Nothing}

The `wayfinder:map` issues the workflow dumped, one per line as
`number<TAB>state<TAB>title`. The thirteen child maps are the titles that read
`Child map <n>: <name>`; every other map in the tracker is skipped, and the umbrella is returned
separately as its own open flag.

The umbrella's state is read here rather than assumed, because `gh issue reopen` fails on an issue
that is already open. The plan lists a number only when reopening it is a real act.

`CodeHealth.read_tracker_dump` does the reading, which is where an absent file becomes an empty
tracker and where a line of the wrong width raises.
"""
function read_maps(path::AbstractString)
    out = Dict{String, ChildMap}()
    umbrella = nothing
    for (number, state, title) in CodeHealth.read_tracker_dump(path, 3)
        issue = parse(Int, number)
        isopen = uppercase(state) == "OPEN"
        if issue == UMBRELLA
            umbrella = isopen
            continue
        end
        m = match(r"^Child map (\d+): (.+)$", title)
        if m === nothing
            continue
        end
        n = parse(Int, m.captures[1])
        out[string(n)] = ChildMap(n, issue, isopen, String(m.captures[2]))
    end
    return out, umbrella
end

"""
    read_existing(path) -> Vector{Tuple{Int, Bool, String}}

The `sweep` issues the workflow dumped, one per line as `number<TAB>state<TAB>title`, reduced to
what the safeguard and `reconcile` read: the number, whether each is open, and its title. `CodeHealth.read_tracker_dump` does
the reading, so this job and `code_health/triage.jl` parse a dump the same way.
"""
function read_existing(path::AbstractString)
    return [(parse(Int, r[1]), uppercase(r[2]) == "OPEN", r[3])
            for r in CodeHealth.read_tracker_dump(path, 3)]
end

"""
    already_filed(existing, path) -> Bool

The safeguard of ADR 0084: skip a path that an **open** sweep issue already names. A closed one is
no match, because a sub-issue closed while the flag stays `false` is exactly the case the job's
self-healing property is there to refile.

The match is `CodeHealth.names_path`, so the path stands as a whole word and a title naming
`src/A.jl.orig` can never suppress `src/A.jl`.
"""
function already_filed(existing, path::AbstractString)
    return any(e -> e[2] && CodeHealth.names_path(e[3], path), existing)
end

# --- reconciliation --------------------------------------------------------

"""
    reconcile(rows, map_names, maps, existing, elsewhere) -> nothing

The manifest and the tracker must agree before a single issue is planned. Four ways they can
disagree, and each one throws:

 1. A child map the manifest names has no issue in the dump. The job cannot reopen what it cannot
    find, so it files nothing rather than filing under the wrong parent.
 2. An issue's name differs from the manifest's. One of the two was renamed alone, and the job has
    no way to tell which.
 3. A row names a map that `[map]` does not list. `test/test_45_sweep_census.jl` already reds the
    build on this, so reaching it here means the census was bypassed.
 4. An open sweep issue names a `.jl` file that has no row, which `CodeHealth.stale_titles` finds.
    The file moved, or the title names it by its bare name. `already_filed` cannot see that issue,
    so the job would file a duplicate of it (#1755). A path of `elsewhere`, which
    `CodeHealth.rows_elsewhere` finds, is a row of a branch or a worktree that did not land here,
    so it is no disagreement (#2261).

A loud refusal is the right outcome for all four. This job writes to a tracker, and a wrong parent
or a wrong title is work a person must undo by hand.
"""
function reconcile(rows, map_names, maps, existing, elsewhere = Dict{String, String}())
    bad = String[]
    for (key, name) in sort(collect(map_names); by = first)
        m = get(maps, key, nothing)
        if m === nothing
            push!(bad,
                  "child map $key (\"$name\") has no issue titled \"Child map $key: $name\"")
        elseif !(m.name == name)
            push!(bad,
                  "child map $key is \"$name\" in the manifest and \"$(m.name)\" on issue #$(m.issue)")
        end
    end
    for (path, row) in sort(collect(rows); by = first)
        if !(haskey(map_names, string(row["map"])))
            push!(bad, "`$path` names map $(row["map"]), which `[map]` does not list")
        end
    end
    known = union(keys(rows), keys(elsewhere))
    for (n, title, tokens) in CodeHealth.stale_titles(existing, known)
        push!(bad,
              "issue #$n names $(join(("`$t`" for t in tokens), ", ")), which has no row. " *
              "Retitle it to name the current path of every file it sweeps, or run " *
              "`git fetch origin` if another branch added the file: $(repr(title))")
    end
    if !(isempty(bad))
        error("The sweep manifest and the tracker disagree, so nothing is planned:\n  " *
              join(bad, "\n  "))
    end
    return nothing
end

# --- the candidates --------------------------------------------------------

"""
    Candidate

One file to file: its path, the child map that owns it, and the four generated numbers of the body.
`lines` and `misses` are `nothing` for a file that carries no coverage row, which ADR 0074's total
row set makes an anomaly rather than a normal state.
"""
struct Candidate
    path::String
    map::ChildMap
    units::Int
    lines::Union{Int, Nothing}
    misses::Union{Int, Nothing}
end

"""
    reopens(candidate) -> Bool

Whether filing this candidate reopens its child map. It is true for every candidate the weekly
trigger picks, because that trigger reads a closed map. It is false for a `--file` candidate under
a map that is already open, and the body says so rather than claiming a reopen that never happened.
"""
reopens(c::Candidate) = !(c.map.open)

"""
    candidates(rows, maps, coverage, existing, forced) -> Vector{Candidate}, Vector{Tuple{String, String}}

Every file the trigger fires on, and the files it fired on that the safeguard then skipped.

The trigger is the one condition of ADR 0084: a row that reads `swept = false` **and** a child map
that is **closed**. It is also the deduplication. Run 1 sees a closed map, reopens it and files;
run 2 sees an open map, so the trigger is false and nothing is filed. `already_filed` is a cheap
safeguard on top of it, never the mechanism.

**There is no cap.** `triage.jl` tops up to a five-open queue, because its candidates are a standing
backlog that the ratchet already holds still. These are not: each one is a file that entered the
library after its child map finished, and the first run is the only run that sees the trigger true.
Capping the run would drop the remainder for ever, because run 2 sees the map it just reopened.

`forced` holds the paths a person named with `--file`, and it **replaces the closed-map half of the
trigger for those paths alone**. Nothing else about them is relaxed: the row must exist, it must
read `swept = false`, and `already_filed` still skips a path an open sweep issue names. The weekly
job passes an empty set, so its trigger is exactly what ADR 0084 decided.
"""
function candidates(rows, maps, coverage, existing, forced = Set{String}())
    for path in sort(collect(forced))
        if !(haskey(rows, path))
            error("`$path` has no row in `code_health/sweep_manifest.toml`. Add the row first: " *
                  "`test/test_45_sweep_census.jl` prints the line to paste.")
        elseif rows[path]["swept"]
            error("`$path` reads `swept = true`, so it is already swept and there is " *
                  "nothing to file. Set it to `false` first if the sweep must run again.")
        end
    end
    chosen, skipped = Candidate[], Tuple{String, String}[]
    for (path, row) in sort(collect(rows); by = first)
        if row["swept"]
            continue
        end
        m = maps[string(row["map"])]
        if m.open && !(path in forced)
            continue
        end
        if already_filed(existing, path)
            push!(skipped, (path, "an open `$LABEL` issue already names it"))
            continue
        end
        cov = get(coverage, path, nothing)
        push!(chosen,
              Candidate(path, m, row["units"], cov === nothing ? nothing : cov["lines"],
                        cov === nothing ? nothing : cov["misses"]))
    end
    return chosen, skipped
end

# --- the issue -------------------------------------------------------------

"""
The `## Routing` block every sweep sub-issue carries, and the block back-filled by hand into the
tickets that were filed before it existed.

It names the map, the Authority of each rule the sweeper touches, and the glossary **directly**.
Before it existed the only route was one long hop: this body pointed at #404, and #404 named the
four files inside five thousand words. Three of the six open sweep tickets measured on 2026-08-24
named an Authority, and none named `CODING_STANDARDS.md`.

The block is constant text, so it costs the job no judgement, and it is never machine-read. #404
keeps the rules of this effort alone; every rule of the tree itself lives in a file that this
block names, or in a file that `CODING_STANDARDS.md` routes to.
"""
const ROUTING = """
## Routing

Read before you start:

- `CODING_STANDARDS.md` — which file owns the rule you are about to apply, and which check holds it.
- `.github/instructions/julia-docstrings.instructions.md` — the Authority for a docstring rule.
- `.github/instructions/julia-source-code.instructions.md` — the Authority for a rule about code
  under `src/` and `ext/`. Its § *A design is chosen by the standing test* decides between two
  forms of the code.
- `src/CLAUDE.md` — the design rules for library code, one line each, with a link to the owner.
- `GLOSSARY.md` — the domain vocabulary. Use its words, and add a word you introduce.

`CODING_STANDARDS.md` is the map. Open it first when you do not know which file governs the change.

A batch of the sweep tickets of one child map shares one branch from `main`,
`sweep-<map>-<name>`, and one pull request, as the `land-work` skill states.

A defect that you find in this file gets an issue of its own, with `**Lands on:** own branch`.
Keep its fix out of the sweep commit, because a sweep branch holds the sweep alone.
"""

function title_of(c::Candidate)
    return string("Sweep `", c.path, "` into child map ", c.map.number, ": ", c.map.name)
end

number_or_dash(x) = x === nothing ? "—" : string(x)

"""
    landing_of(path, after; root = CodeHealth.REPO_ROOT) -> String

The route of ADR 0240 for the sweep sub-issue of `path`. A sweep ticket lands on a branch from
`main`, which a batch of tickets of its child map can share. Its route is `own branch` when `main`
has the file.

A file that `main` does not have is on the branch of open work, and a session that takes the ticket
finds no file. The route is then `own branch after <after>`, with the pull request or the branch
that `--after` names. Twelve sub-issues of one day were filed with no wait for such a file. With no
`--after` the plan is refused. In a root that has no `origin/main`, such as a fixture tree, the
route is `own branch`.
"""
function landing_of(path::AbstractString, after::AbstractString;
                    root = CodeHealth.REPO_ROOT)
    holds(args...) = CodeHealth.git_output([args...]; root) !== nothing
    if !holds("rev-parse", "--verify", "origin/main") ||
       holds("cat-file", "-e", "origin/main:$path")
        return "own branch"
    end
    if isempty(after)
        error("`origin/main` has no `$path`, so its sweep ticket must wait for the work that ",
              "adds it. Run `git fetch origin`, and run this again. If it refuses again, run it ",
              "with `--after '#<pr>'`, or with `--after <branch>` while the branch has no pull ",
              "request.")
    end
    return "own branch after $after"
end

"""
    body_of(candidate, commit; landing = "own branch") -> String

The sub-issue of ADR 0084. It mirrors the child map that owns it, one file wide: the
`**Lands on:**` line of ADR 0240, the fixed `ROUTING` block, a Destination naming the file and its measured row, the six conditions of #404
restated compactly (condition 2 names the original source of a formulation and the standard note
of `.github/instructions/julia-docstrings.instructions.md` § *The original source*), the sentence that the committed files are the authority, and Notes that point
at #404 without copying a rule.

**Every field is generated**, so the job needs no judgement: the path, `map` and `units` from
`code_health/sweep_manifest.toml`, and `lines` and `misses` from `code_health/coverage_baseline.toml`. The
`ROUTING` block is constant, so it needs none either.

**Nothing here is ever machine-read.** The safeguard reads the title, and every other fact a later
run needs comes from a committed file or from the tracker's own metadata.
"""
function body_of(c::Candidate, commit::AbstractString;
                 landing::AbstractString = "own branch")
    io = IOBuffer()
    println(io, "**Lands on:** ", landing, "\n")
    println(io, ROUTING)
    println(io, "## Destination\n")
    if reopens(c)
        println(io, "This file is not swept yet. It joined child map ", c.map.number,
                " after that map closed, so the map and #", UMBRELLA, " were reopened.\n")
    else
        println(io, "This file is not swept yet. It joined child map ", c.map.number,
                " after that map was charted, and it is filed under it now.\n")
    end
    println(io, "| File | Units | Misses | Lines |")
    println(io, "| --- | ---: | ---: | ---: |")
    println(io, "| `", c.path, "` | ", c.units, " | ", number_or_dash(c.misses), " | ",
            number_or_dash(c.lines), " |\n")
    println(io, "Six conditions, from #", UMBRELLA, ":\n")
    println(io, "1. Its documentation states the mathematics.")
    println(io, "2. Its code agrees with that statement, checked with real numbers. Each ",
            "formulation is checked against its original source, the work that first states ",
            "it, and a formulation whose original was not found carries the standard note.")
    println(io, "3. Its lines are covered, or exempted with a reason.")
    println(io, "4. Its prose passes `/unslop`.")
    println(io, "5. Its code carries no performance trap: `code_health/perf.jl scan ",
            c.path, "` lists no Finding that a Dismissal does not cover.")
    println(io,
            "6. Its methods meet the wrapper standard and the rule for a returned named ",
            "tuple, which `.github/instructions/julia-source-code.instructions.md` owns in ",
            "§ *A wrapper is for convenience or for a dispatch problem* and § *A function ",
            "returns a defined type or a plain tuple, not a named tuple*: ",
            "`code_health/forward_survey.jl ", c.path,
            "` reports no candidate without a ruling.\n")
    println(io, "Take the numbers from `code_health/sweep_manifest.toml` and ",
            "`code_health/coverage_baseline.toml`, not from this table.\n")
    println(io, "## Notes\n")
    println(io, "Every rule for this effort lives on #", UMBRELLA,
            ". Read it first. This ticket closes when the file's row reads `swept = true`.\n")
    println(io, "---\n")
    println(io, "Filed by `code_health/sweep_triage.jl` against `", commit,
            "`, under child map #", c.map.issue, ".")
    return String(take!(io))
end

# --- the plan --------------------------------------------------------------

"""
    write_plan(dir, chosen, umbrella_open, commit; after = "") -> nothing

One title file and one body file per sub-issue to open, plus two tab-separated files the workflow
reads and nothing more.

  - `plan.tsv` — one row per issue, as `stem<TAB>path<TAB>parent issue`. It is not called
    `manifest.tsv`, as `triage.jl`'s is, because `code_health/sweep_manifest.toml` already owns that noun here.
  - `reopen.tsv` — the issues to reopen, one number per line, **each of them closed**. `gh issue reopen` fails on an issue that is already open, so an open map and an open umbrella are left out
    rather than reopened defensively. A `--file` candidate under an open map therefore contributes
    no line at all, and its plan row stands alone.

An empty plan writes an empty `plan.tsv` and an empty `reopen.tsv`, which is the first run's own
outcome: all thirteen child maps are open today.
"""
function write_plan(dir::AbstractString, chosen, umbrella_open, commit::AbstractString;
                    after::AbstractString = "")
    # Before the old plan is cleared, so a refusal leaves the old plan whole.
    landings = [landing_of(c.path, after) for c in chosen]
    mkpath(dir)
    # Only this job's own files are cleared. The workflow puts the tracker's two dumps in the same
    # directory, and a blanket `rm` of a path that arrives as an option would take them with it.
    for f in readdir(dir)
        if occursin(r"^\d\d\.(title|body)$", f) ||
           f in ("plan.tsv", "reopen.tsv", "summary.md")
            rm(joinpath(dir, f))
        end
    end
    plan = IOBuffer()
    for (i, c) in enumerate(chosen)
        stem = string(i; pad = 2)
        write(joinpath(dir, stem * ".title"), title_of(c))
        write(joinpath(dir, stem * ".body"), body_of(c, commit; landing = landings[i]))
        println(plan, stem, '\t', c.path, '\t', c.map.issue)
    end
    write(joinpath(dir, "plan.tsv"), String(take!(plan)))
    reopen = IOBuffer()
    closed = sort(unique(c.map.issue for c in chosen if reopens(c)))
    if !(isempty(closed))
        for issue in closed
            println(reopen, issue)
        end
        # The umbrella closes only when the last child map closes, so a child map that reopens
        # makes its terminal condition false again. A candidate under an OPEN map reopens no map,
        # so it cannot have closed the umbrella either.
        if umbrella_open === false
            println(reopen, UMBRELLA)
        end
    end
    write(joinpath(dir, "reopen.tsv"), String(take!(reopen)))
    return nothing
end

function summarise(io::IO, rows, chosen, skipped, maps, umbrella_open)
    closed_maps = sort([m.number for m in values(maps) if !(m.open)])
    unswept = count(r -> !(r["swept"]), values(rows))
    println(io, "### The sweep job\n")
    println(io, "| field | value |")
    println(io, "| --- | ---: |")
    println(io, "| files in the manifest | ", length(rows), " |")
    println(io, "| `swept = false` | ", unswept, " |")
    println(io, "| child maps closed | ",
            isempty(closed_maps) ? "none" : join(closed_maps, ", "), " |")
    println(io, "| umbrella #", UMBRELLA, " | ", if umbrella_open === nothing
                "**not in the dump**"
            else
                (umbrella_open ? "open" : "closed")
            end, " |")
    println(io, "| to open | ", length(chosen), " |")
    println(io)
    if !(isempty(chosen))
        println(io, "| file | child map | reopened | units | misses | lines |")
        println(io, "| --- | --- | --- | ---: | ---: | ---: |")
        for c in chosen
            println(io, "| `", c.path, "` | #", c.map.issue, " map ", c.map.number, " | ",
                    reopens(c) ? "yes" : "no, already open", " | ", c.units, " | ",
                    number_or_dash(c.misses), " | ", number_or_dash(c.lines), " |")
        end
        println(io)
    end
    if !(isempty(skipped))
        println(io, "<details><summary>", length(skipped),
                " candidate(s) skipped</summary>\n")
        for (path, reason) in skipped
            println(io, "- `", path, "` — ", reason)
        end
        println(io, "\n</details>")
    end
    return nothing
end

# --- the command line ------------------------------------------------------

struct Options
    maps::String
    existing::String
    out::String
    fetch::Bool
    files::Vector{String}
    after::String
end

"""
The `<target>` of `own branch after <target>`, as `code_health/lands_on.sh` reads it: `#<pr>`, or a
branch whose prefix is one of `BRANCH_PREFIXES` there. `test/test_76_gate_tooling.jl` compares the
two lists.
"""
const AFTER_TARGET = r"^(#\d+|(feat|fix|perf|docs|tool|sweep|map|dev)-[A-Za-z0-9][A-Za-z0-9._-]*)$"

const USAGE = """
usage: sweep_triage.jl --maps <tsv> [--existing <tsv>] [--out <dir>] [--file <path>]... [--after <target>]
       sweep_triage.jl --fetch [--out <dir>] [--file <path>]... [--after <target>]

  --maps <tsv>      the `wayfinder:map` dump. Required unless --fetch is given.
  --existing <tsv>  the `sweep` dump. Optional; an absent one reads as an empty tracker.
  --out <dir>       the plan directory. Default: code_health/_sweep.
  --fetch           run `code_health/sweep_issues.sh dump` first, and read what it wrote.
  --file <path>     plan this path whatever the state of its child map. Repeatable.
  --after <target>  `#<pr>` or a branch, the work that adds a file that `main` does not have.
                    The route of its ticket is then `own branch after <target>` (ADR 0240).
"""

"""
    parse_options(args) -> Options

The tracker's state is the only required input: without it no file can be a candidate, and an
absent dump would make every run vacuously empty rather than loud. It arrives either as `--maps`,
which is what the weekly job passes, or as `--fetch`, which reads it from the tracker directly.

`--file` is repeatable, and each path is taken exactly as `code_health/sweep_manifest.toml` spells it. A path
that has no row, or whose row reads `swept = true`, throws in `candidates` rather than here, so the
message can name the manifest and the census that prints the missing line.
"""
function parse_options(args)
    maps, existing, out, fetch, after = "", "", PLAN_DIR, false, ""
    files = String[]
    i = 1
    while i <= length(args)
        a = args[i]
        if a == "--fetch"
            fetch = true
            i += 1
        elseif a in ("--maps", "--existing", "--out", "--file", "--after") &&
               i < length(args)
            if a == "--maps"
                (maps = args[i + 1])
            elseif a == "--existing"
                (existing = args[i + 1])
            elseif a == "--file"
                push!(files, args[i + 1])
            elseif a == "--after"
                (after = args[i + 1])
            else
                (out = args[i + 1])
            end
            i += 2
        else
            error(USAGE)
        end
    end
    if isempty(maps) && !(fetch)
        error(USAGE)
    end
    if !(isempty(after)) && !(occursin(AFTER_TARGET, after))
        error("`--after` takes `#<pr>` or a branch, not `$after`.\n\n", USAGE)
    end
    return Options(maps, existing, out, fetch, files, after)
end

"""
    fetch_dumps(opts) -> Options

Run the tracker's own half and read back what it wrote. The two dumps land in the plan directory,
which is where the weekly job puts them too, so the code below cannot tell the two runs apart.

An explicit `--maps` wins over the fetched one. That combination is not useful, but silently
overwriting a path the caller named would be worse than honouring it.
"""
function fetch_dumps(opts::Options)
    script = joinpath(CodeHealth.DIR, "sweep_issues.sh")
    mkpath(opts.out)
    run(`bash $script dump --out $(opts.out)`)
    return Options(isempty(opts.maps) ? joinpath(opts.out, "maps.tsv") : opts.maps,
                   if isempty(opts.existing)
                       joinpath(opts.out, "existing.tsv")
                   else
                       opts.existing
                   end, opts.out, opts.fetch, opts.files, opts.after)
end

function main(args)
    opts = parse_options(args)
    if opts.fetch
        opts = fetch_dumps(opts)
    end
    manifest = CodeHealth.read_toml(MANIFEST_PATH)
    rows = get(manifest, "file", Dict{String, Any}())
    map_names = get(manifest, "map", Dict{String, Any}())
    coverage = get(CodeHealth.read_toml(COVERAGE_PATH), "file", Dict{String, Any}())
    maps, umbrella_open = read_maps(opts.maps)
    existing = read_existing(opts.existing)

    elsewhere = CodeHealth.rows_elsewhere(existing, keys(rows))
    reconcile(rows, map_names, maps, existing, elsewhere)
    chosen, skipped = candidates(rows, maps, coverage, existing, Set(opts.files))
    write_plan(opts.out, chosen, umbrella_open, CodeHealth.git_short_commit(); opts.after)

    println(length(rows), " file(s) in the manifest, ", count(m -> !(m.open), values(maps)),
            " child map(s) closed, ", length(chosen), " sub-issue(s) to open.")
    for (place, paths) in CodeHealth.by_place(elsewhere)
        println("  note: the open `$LABEL` issues name ", length(paths), " row(s) of the ",
                place, ". If one is the new path of a file of this checkout, ",
                "file no second issue.")
        for path in paths
            println("    ", path)
        end
    end
    for c in chosen
        println("  ", c.path, " — child map ", c.map.number, ", issue #", c.map.issue,
                reopens(c) ? " (closed, so it is reopened)" : " (already open)")
    end
    for (path, reason) in skipped
        println("  skipped ", path, " — ", reason)
    end
    if !(isempty(chosen))
        println("Apply the plan with `code_health/sweep_issues.sh apply --out ", opts.out,
                "`, or read it first with `--dry-run`.")
    end
    io = IOBuffer()
    summarise(io, rows, chosen, skipped, maps, umbrella_open)
    text = String(take!(io))
    CodeHealth.step_summary(text)
    write(joinpath(opts.out, "summary.md"), text)
    return 0
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(main(ARGS))
end
