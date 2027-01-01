#=
The tools a branch uses around the gates: the scope of a gate script, the gate stamps with their
push guard, and the test driver.

On a busy map, sibling commits land on `dev` while a branch runs its gates. Three costs followed.
A plain `check` reported rows that other commits raised, and a session could not tell them from its
own. A gate measured before a rebase was trusted after it, and a merged tree went out unmeasured.
Each session wrote its own driver for one test file, and one of those drivers left out the
`init_code` preamble. The three tools below answer the three costs, and this file is their fixture:

  - `code_health/CodeHealth.jl` takes `--against <ref>` and `--files <path>...`. A scoped run
    answers for the branch's rows, names every foreign row, and a scoped refresh keeps the
    foreign rows as the baseline has them.
  - `code_health/gate_stamp.sh` records the merge-base a gate measured, and its `check` is the
    pre-push guard of `.pre-commit-config.yaml`. The guard requires the stamps of the gates of a
    push that changes `src/`, leaves out the commits the worktree pushed itself, and stales a
    stamp on a shared ledger file only when its gate reads the file. The test holds the list of
    readers against the tests that name each ledger file.
  - `code_health/gate_reach.jl` names the class of a change, so the guard demands `jet` and
    `doctest` only of a change they can reach. The test checks each class on a fixture file, and
    the demand of the guard for each. `.github/version_check.sh` reads the same class, so a pull
    request that changes only docstring prose under src/ takes no version (#2459). The test runs
    it on a fixture repository with a stand-in `gh`.
  - `code_health/julia_slot.jl` is the machine-wide slot that a run which loads the package takes,
    and `code_health/manifest_provenance.jl` refuses a commit that moves an analyser in the
    Manifest without the refresh of its baselines.
  - `test/run_files.jl` runs named test files after the preamble and counts each one. It prunes
    a file to the test sets `--testset` selects, times the sets, bounds a file with a watchdog,
    and names a red that `test/known_red.toml` lists. It takes a file by a unique prefix, a case
    regex, a resume log, and the flags of CI, and it writes the PID of its root process beside the
    done file (#2442). `test/known_red.jl` holds the rows for it and for
    `test/runtests.jl`, whose filter passes a CI run when a row covers every failure (#1781).
  - `code_health/sweep_check.jl` names `code_health/census_preview.jl` when a branch adds a
    declaration that the two package-level censuses read. The test checks which diff lines name one.
  - `code_health/sweep_check.jl` and `code_health/sweep_triage.jl` refuse an open sweep issue whose
    title names a `.jl` file that has no row. The test checks the match, the report and the refusal.
    A row of another branch or worktree is a note (#2261), which a clone with a second worktree
    checks.
  - `test/suite_parts.jl` splits the suite over the jobs of `ReusableTest.yml`, and
    `test/suite_monitor.jl` writes the running files to the log of each job (#3110). The test checks
    that the parts hold each file once. `.github/suite_verdict.sh` names the result of each part for
    the required check, which the test runs with a stand-in `gh`, and `.github/join_lcov.jl` refuses
    a verdict of the coverage when a part gave no file.
  - `docs/doctest_files.jl` runs the doctests of the docstrings that named source files hold. The
    test checks its selection on a fixture module. The doctest run itself needs Documenter, which
    the test environment does not hold.

The git fixtures are small repositories in a temporary directory. CI runs on Ubuntu, where `git`
and `bash` are present. The loads sit OUTSIDE the `@testset`, for the reason
`test_49_coverage_attribution_census.jl` gives.
=#
module GateScopeSeam
include(joinpath(@__DIR__, "..", "code_health", "CodeHealth.jl"))
end

module DriverSeam
include(joinpath(@__DIR__, "run_files.jl"))
end

module DocFilesSeam
include(joinpath(@__DIR__, "..", "docs", "doctest_files.jl"))
end

module SweepCheckSeam
include(joinpath(@__DIR__, "..", "code_health", "sweep_check.jl"))
end

module SweepTriageSeam
include(joinpath(@__DIR__, "..", "code_health", "sweep_triage.jl"))
end

module ProvenanceSeam
include(joinpath(@__DIR__, "..", "code_health", "manifest_provenance.jl"))
end

module GateReachSeam
include(joinpath(@__DIR__, "..", "code_health", "gate_reach.jl"))
end

module SuiteSeam
include(joinpath(@__DIR__, "suite_parts.jl"))
include(joinpath(@__DIR__, "suite_monitor.jl"))
end

module JoinLcovSeam
include(joinpath(@__DIR__, "..", ".github", "join_lcov.jl"))
end

using Test

const GATE_STAMP = joinpath(@__DIR__, "..", "code_health", "gate_stamp.sh")

function git(dir::AbstractString, args...)
    cmd = `git -c user.name=fixture -c user.email=fixture@example.com -c commit.gpgsign=false $args`
    return readchomp(Cmd(cmd; dir))
end

function put(dir::AbstractString, path::AbstractString, text::AbstractString)
    mkpath(dirname(joinpath(dir, path)))
    write(joinpath(dir, path), text)
    return nothing
end

function commit(dir::AbstractString, msg::AbstractString)
    git(dir, "add", "-A")
    git(dir, "commit", "-q", "-m", msg)
    return git(dir, "rev-parse", "HEAD")
end

"""
A repository with a `trunk` branch that plays `origin/main`, and a `work` branch that changed
`src/a/one.jl` and holds the untracked `src/a/new.jl`.
"""
function fixture_repo()
    dir = mktempdir()
    git(dir, "init", "-q", "-b", "trunk")
    put(dir, "src/a/one.jl", "one = 1\n")
    put(dir, "src/b/two.jl", "two = 2\n")
    put(dir, "test/t.jl", "t = 0\n")
    c0 = commit(dir, "c0")
    git(dir, "checkout", "-q", "-b", "work")
    put(dir, "src/a/one.jl", "one = 11\n")
    c1 = commit(dir, "c1")
    git(dir, "checkout", "-q", "trunk")
    put(dir, "src/b/two.jl", "two = 22\n")
    c2 = commit(dir, "c2")
    git(dir, "checkout", "-q", "work")
    put(dir, "src/a/new.jl", "new = 0\n")
    return dir, c0, c1, c2
end

"""
Run `gate_stamp.sh` in `dir` and return the exit code and the output. `force` stands in for a
checkout that acts on GitHub Actions, or in a checkout that opts out. No gate is required unless `GATE_STAMP_REQUIRED` names one,
and no prose census unless `GATE_STAMP_CENSUS` is set.
"""
function stamp(dir::AbstractString, args...; force::Bool = true, env...)
    vars = Pair{String, String}["GATE_STAMP_REF" => "trunk", "GATE_STAMP_REQUIRED" => "",
                                "GATE_STAMP_CENSUS" => ""]
    if force
        push!(vars, "GATE_STAMP_FORCE" => "1")
    end
    for (k, v) in env
        push!(vars, string(k) => string(v))
    end
    io = IOBuffer()
    cmd = addenv(Cmd(`bash $GATE_STAMP $args`; dir), vars...)
    p = run(pipeline(ignorestatus(cmd); stdout = io, stderr = io))
    return p.exitcode, String(take!(io))
end

const Q3 = "\"\"\""

"""
A source file with a docstring that holds a `jldoctest` block, a field docstring, and a function
that returns a string. Each keyword changes one of them.
"""
function reach_text(; doc = "Doc of f.", out = "2", body = "x + 1", field = "field doc",
                    msg = "message")
    return """
           $Q3
               f(x)

           $doc

           ```jldoctest
           julia> f(1)
           $out
           ```
           $Q3
           f(x) = $body

           struct A
               $Q3$field$Q3
               a::Int
           end

           g() = "$msg"
           """
end

"""
A repository whose `trunk` holds `src/a/one.jl` as `reach_text()`, and whose `work` branch
commits `text` there.
"""
function reach_repo(text::AbstractString)
    dir = mktempdir()
    git(dir, "init", "-q", "-b", "trunk")
    put(dir, "src/a/one.jl", reach_text())
    c0 = commit(dir, "c0")
    git(dir, "checkout", "-q", "-b", "work")
    put(dir, "src/a/one.jl", text)
    c1 = commit(dir, "c1")
    return dir, c0, c1
end

const VERSION_CHECK = joinpath(@__DIR__, "..", ".github", "version_check.sh")

# A stand-in for `gh`: it reads `Project.toml` at a ref, and the files that the head changes from
# the merge base, out of the fixture repository.
const GH_STUB = raw"""
                #!/usr/bin/env bash
                for a in "$@"; do
                    case "$a" in
                    *contents/Project.toml\?ref=*) exec git show "${a#*ref=}:Project.toml" ;;
                    */pulls/*/files) exec git diff --name-only "$(git merge-base "$MAIN_REF" "$HEAD_SHA")" "$HEAD_SHA" ;;
                    esac
                done
                exit 1
                """

"""
A repository whose `trunk` holds version 0.1.0, `src/a/one.jl` as `reach_text()`, `src/CLAUDE.md`
and `src/r.js`. Its `work` branch sets `version` and writes each pair of `files`. Return the
directory and the head.
"""
function version_repo(files::Pair...; version::AbstractString = "0.1.0")
    dir = mktempdir()
    git(dir, "init", "-q", "-b", "trunk")
    put(dir, "Project.toml", "name = \"X\"\nversion = \"0.1.0\"\n")
    put(dir, "src/a/one.jl", reach_text())
    put(dir, "src/CLAUDE.md", "Rules.\n")
    put(dir, "src/r.js", "let a = 1;\n")
    commit(dir, "c0")
    git(dir, "checkout", "-q", "-b", "work")
    put(dir, "Project.toml", "name = \"X\"\nversion = \"$version\"\n")
    for (path, text) in files
        put(dir, path, text)
    end
    return dir, commit(dir, "c1")
end

"""
Run `.github/version_check.sh` in `dir` against the head `head`, with `trunk` as `main` and the
stand-in `gh` first on the `PATH`. Return the exit code and the output.
"""
function version_check(dir::AbstractString, head::AbstractString; body::AbstractString = "")
    bin = mktempdir()
    write(joinpath(bin, "gh"), GH_STUB)
    chmod(joinpath(bin, "gh"), 0o755)
    vars = ["NUMBER" => "1", "HEAD_SHA" => head, "GH_REPO" => "o/r", "MAIN_REF" => "trunk",
            "BODY" => body, "JULIA" => joinpath(Sys.BINDIR, Base.julia_exename()),
            "PATH" => bin * ":" * ENV["PATH"]]
    io = IOBuffer()
    cmd = addenv(Cmd(`bash $VERSION_CHECK`; dir), vars...)
    p = run(pipeline(ignorestatus(cmd); stdout = io, stderr = io))
    return p.exitcode, String(take!(io))
end

const SUITE_VERDICT = joinpath(@__DIR__, "..", ".github", "suite_verdict.sh")

"""
Run `.github/suite_verdict.sh` for the suite `S - push` of `n` parts on `result`, the result that
GitHub gives for the matrix. Each call of the stand-in `gh` prints the next string of `answers`, and
the last one again. It fails on `nothing`. Return the exit code, the output, the step summary and the
number of calls.
"""
function suite_verdict(result::AbstractString, answers...; n = 3, times = "parts = $n\n")
    dir = mktempdir()
    for (i, a) in enumerate(answers)
        a === nothing || write(joinpath(dir, "answer-$i"), a)
    end
    write(joinpath(dir, "gh"),
          """
          #!/usr/bin/env bash
          echo x >> '$dir/calls'
          i=\$(wc -l < '$dir/calls')
          exec cat "$dir/answer-\$((i < $(length(answers)) ? i : $(length(answers))))"
          """)
    chmod(joinpath(dir, "gh"), 0o755)
    put(dir, "times.toml", times)
    summary = joinpath(dir, "summary.md")
    touch(summary)
    vars = ["RESULT" => result, "SUITE" => "S - push", "RUN_ID" => "1", "GH_REPO" => "o/r",
            "TIMES" => joinpath(dir, "times.toml"), "PAUSES" => "0 0",
            "GITHUB_STEP_SUMMARY" => summary, "PATH" => dir * ":" * ENV["PATH"]]
    io = IOBuffer()
    cmd = addenv(`bash $SUITE_VERDICT`, vars...)
    p = run(pipeline(ignorestatus(cmd); stdout = io, stderr = io))
    calls = isfile(joinpath(dir, "calls")) ? countlines(joinpath(dir, "calls")) : 0
    return p.exitcode, String(take!(io)), read(summary, String), calls
end

@testset "Gate tooling: scope, stamps and driver" begin
    CH = GateScopeSeam.CodeHealth

    @testset "parse_command reads a scope after the verb" begin
        @test CH.parse_command(["check"]) == CH.Command(:check, false)
        c = CH.parse_command(["refresh", "--accept-rise", "--against", "origin/feat-x"])
        @test (c.verb, c.accept_rise, c.against, c.files) ==
              (:refresh, true, "origin/feat-x", nothing)
        c = CH.parse_command(["check", "--files", "src/a.jl", "src/b.jl"])
        @test c.files == ["src/a.jl", "src/b.jl"]
        c = CH.parse_command(["refresh", "--files", "src/a.jl", "--accept-rise"])
        @test (c.files, c.accept_rise) == (["src/a.jl"], true)
        for bad in ([], ["measure"], ["check", "--accept-rise"], ["check", "--against"],
                    ["check", "--files"], ["check", "--against", "x", "--files", "y"],
                    ["refresh", "--accept-rise", "--accept-rise"])
            @test_throws ErrorException CH.parse_command(bad)
        end
    end

    @testset "a scoped run drops foreign rows and names them" begin
        recorded = Dict("src/a.jl" => Dict("cyc" => 1), "src/b.jl" => Dict("cyc" => 1),
                        "@macro" => Dict("cyc" => 1))
        measured = Dict("src/a.jl" => Dict("cyc" => 2), "src/b.jl" => Dict("cyc" => 2),
                        "@macro" => Dict("cyc" => 2))
        CH.set_scope!(nothing)
        @test length(CH.rises(recorded, measured, ["cyc"])) == 3
        CH.set_scope!(["src/a.jl"])
        rs = CH.rises(recorded, measured, ["cyc"])
        # A key that is not a path under `src/` or `ext/` is always in scope.
        @test sort([r.key for r in rs]) == ["@macro", "src/a.jl"]
        @test CH.SCOPE.foreign == Set(["src/b.jl"])
        missing_rows, dead_rows = CH.set_differences(["src/a.jl", "src/c.jl", "ext/x.jl"],
                                                     ["src/a.jl", "src/d.jl"])
        @test (missing_rows, dead_rows) == (String[], String[])
        @test CH.SCOPE.foreign == Set(["src/b.jl", "src/c.jl", "src/d.jl", "ext/x.jl"])
        CH.set_scope!(["src/c.jl"])
        @test CH.set_differences(["src/a.jl", "src/c.jl"], ["src/a.jl"]) ==
              (["src/c.jl"], String[])
        CH.set_scope!(nothing)
        @test isempty(CH.SCOPE.foreign)
    end

    #=
    Issue #2714. A refresh records a fall, and a `check` does not fail on one (ADR 0073), so a row
    stood above the tree until someone ran `refresh`, and nothing said so. `falls` finds each such
    number, and `note_falls` names it with the refresh that records it, and fails nothing.
    =#
    @testset "a check names each number the baseline records above the tree" begin
        recorded = Dict("src/a.jl" => Dict("cyc" => 6, "cog" => 8),
                        "src/b.jl" => Dict("cyc" => 3, "cog" => 3),
                        "@macro" => Dict("cyc" => 4, "cog" => 4))
        measured = Dict("src/a.jl" => Dict("cyc" => 5, "cog" => 9),
                        "src/b.jl" => Dict("cyc" => 3, "cog" => 3),
                        "@macro" => Dict("cyc" => 2, "cog" => 4),
                        "src/new.jl" => Dict("cyc" => 1, "cog" => 1))
        CH.set_scope!(nothing)
        fs = CH.falls(recorded, measured, ["cyc", "cog"]; group = "main")
        @test [(f.key, f.metric, f.old, f.new) for f in fs] ==
              [("@macro", "cyc", 4, 2), ("src/a.jl", "cyc", 6, 5)]
        @test all(f -> f.group == "main", fs)
        # A rise is the business of `rises`, and a fall is not one.
        @test [(r.key, r.metric) for r in CH.rises(recorded, measured, ["cyc", "cog"])] ==
              [("src/a.jl", "cog")]
        # A scoped run answers for its own files and for a key that names no file. A fall fails
        # nothing, so the rows it drops are not foreign rows.
        CH.set_scope!(["src/b.jl"])
        @test [f.key for f in CH.falls(recorded, measured, ["cyc", "cog"])] == ["@macro"]
        @test isempty(CH.SCOPE.foreign)
        CH.set_scope!(nothing)

        # The note names each number and the refresh in the scope of the run.
        captured(f) = mktemp() do path, io
            redirect_stdout(f, io)
            close(io)
            return read(path, String)
        end
        out = withenv("GITHUB_ACTIONS" => nothing, "GITHUB_STEP_SUMMARY" => nothing) do
            return captured(() -> CH.note_falls(fs, "the refresh"))
        end
        @test occursin("  src/a.jl: cyc fell from 6 to 5 in run main, and the baseline still records 6.",
                       out)
        @test occursin("  @macro: cyc fell from 4 to 2 in run main", out)
        @test occursin("NOTE: the baseline records 2 number(s) above the tree.", out)
        @test occursin("\n  the refresh\n", out)
        # On CI a fall in a file is a notice on that file, never an error.
        ci = withenv("GITHUB_ACTIONS" => "true", "GITHUB_STEP_SUMMARY" => nothing) do
            return captured(() -> CH.note_falls(fs, "the refresh"))
        end
        @test occursin("::notice file=src/a.jl::src/a.jl: cyc fell from 6 to 5", ci)
        @test !occursin("::error", ci)
        @test !occursin("file=@macro", ci)
        @test captured(() -> CH.note_falls(CH.Move[], "x")) == ""

        base = "julia --project=code_health code_health/"
        @test CH.refresh_command("complexity_baseline.toml", CH.parse_command(["check"])) ==
              base * "complexity.jl refresh"
        @test CH.refresh_command("expansion_bound.toml",
                                 CH.parse_command(["check", "--against", "origin/main"])) ==
              base * "expansion.jl refresh --against origin/main"
        @test CH.refresh_command("size_baseline.toml",
                                 CH.parse_command(["check", "--files", "src/a.jl",
                                                   "src/b.jl"])) ==
              base * "size.jl refresh --files src/a.jl src/b.jl"
    end

    #=
    Every gate that runs through `CodeHealth.run_script` names its falls, so a gate added later
    cannot leave its baseline above the tree in silence (#2714).
    =#
    @testset "every entry script of a ratchet names its falls" begin
        dir = joinpath(@__DIR__, "..", "code_health")
        scripts = [f
                   for f in readdir(dir)
                   if endswith(f, ".jl") &&
            occursin("CodeHealth.run_script(ARGS", read(joinpath(dir, f), String))]
        @test sort(scripts) ==
              ["complexity.jl", "coverage.jl", "expansion.jl", "jet.jl", "perf.jl",
               "size.jl"]
        for f in scripts
            @test occursin("falls = recorded_falls", read(joinpath(dir, f), String))
        end
    end

    #=
    A red of the JET gate prints the reports behind its number, and the scheduled job writes them in
    an issue. No green run calls either function, so a read of a field that `Reviewed` does not
    have shows only on the first red. `jet.jl` loads JET and `triage.jl` loads each gate, so the
    test evaluates the definitions alone, taken out of the source.
    =#
    @testset "a JET report prints its run, line, kind and message" begin
        defname(e) = e
        function defname(e::Expr)
            e.head === :macrocall && return defname(e.args[end])
            e.head === :struct && return defname(e.args[2])
            e.head === :block && return nothing
            return isempty(e.args) ? nothing : defname(e.args[1])
        end
        seam = Module(:ReportSeam)
        Core.eval(seam, :(const CodeHealth = $(GateScopeSeam.CodeHealth)))
        for (file, names) in ("jet.jl" => [:print_reports],
                              "triage.jl" => [:REPORTS_SHOWN, :Breach, :Candidate, :report_table])
            text = read(joinpath(@__DIR__, "..", "code_health", file), String)
            defs = filter(e -> isa(e, Expr) && defname(e) in names,
                          Meta.parseall(text).args)
            @test length(defs) == length(names)
            foreach(e -> Core.eval(seam, e), defs)
        end
        r = GateScopeSeam.CodeHealth.Reviewed("main", "no matching method", "f(::Int)\n| x",
                                              7)
        out = tempname()
        redirect_stdio(; stdout = out) do
            return Core.eval(seam,
                             :(print_reports((; reviewed = Dict("src/a.jl" => [$r])),
                                             "main", "src/a.jl")))
        end
        @test read(out, String) == "    line 7: no matching method: f(::Int)\n      | x\n"
        table = Core.eval(seam,
                          :(report_table(Candidate("src/a.jl", [], [], [$r], [], 0.0))))
        @test endswith(table, "| main | 7 | `no matching method` | f(::Int) \\| x |\n")
    end

    #=
    `run_script` is the one flow of every gate, and it names the falls of a `check`. The note
    passes a green check and leaves the verdict of a red one as it is. A check whose provenance does
    not match names no fall, because the numbers came from the wrong tools. The stubs stand in for
    a gate, and a ref that does not exist keeps the gate stamp of the run out of the worktree.
    =#
    @testset "a check of run_script names its falls and keeps its verdict" begin
        mktempdir() do dir
            name = joinpath(dir, "fake_baseline.toml")
            write(name, "[file]\n\"src/a.jl\" = { cyc = 6 }\n")
            fall = [CH.Move("", "src/a.jl", "cyc", 6, 5)]
            function check_with(failures, provenance_ok)
                code = Ref(-1)
                out = mktemp() do path, io
                    withenv("GITHUB_ACTIONS" => nothing, "GITHUB_STEP_SUMMARY" => nothing,
                            "GATE_STAMP_REF" => "refs/heads/no-such-ref-2714") do
                        redirect_stdout(io) do
                            return code[] = CH.run_script(["check"]; name,
                                                          measure = () -> nothing,
                                                          verify = (_, _) -> (failures,
                                                                              provenance_ok),
                                                          render = (_, _, _) -> "",
                                                          publish = _ -> nothing,
                                                          falls = (_, _) -> fall)
                        end
                    end
                    close(io)
                    return read(path, String)
                end
                return code[], out
            end
            code, out = check_with(String[], true)
            @test code == 0
            @test occursin("  src/a.jl: cyc fell from 6 to 5, and the baseline still records 6.",
                           out)
            @test occursin("NOTE: the baseline records 1 number(s) above the tree.", out)
            @test occursin("julia --project=code_health code_health/fake.jl refresh\n", out)
            code, out = check_with(["The ratchet tripped."], true)
            @test code == 1
            @test occursin("NOTE: the baseline records 1 number(s) above the tree.", out)
            @test occursin("The ratchet tripped.", out)
            code, out = check_with(["The provenance differs."], false)
            @test code == 1
            @test !occursin("NOTE", out)
            @test !occursin("fell", out)
        end
        CH.set_scope!(nothing)
    end

    #=
    The push guard reads a stamp as a green run. `run_script` recorded the stamp after the
    measurement and before the verdict, so a red gate let the push through (#3272). The stubs stand
    in for a gate, and `root` puts the stamp in a temporary repository.
    =#
    @testset "run_script records a stamp of a green run alone (#3272)" begin
        dir, c0, _, _ = fixture_repo()
        stamps = joinpath(dir, ".git", "gate_stamps")
        name = joinpath(dir, "fake_baseline.toml")
        written = "[file]\n\"src/a.jl\" = { cyc = 6 }\n"
        seen = Ref{Any}(nothing)
        function stamped(verb; failures = String[], provenance_ok = true, refuse = false)
            rm(stamps; force = true)
            write(name, "[file]\n")
            render(_, _, _) = refuse ? throw(CH.RefreshRefused("refused")) : written
            code = withenv("GITHUB_ACTIONS" => nothing, "GITHUB_STEP_SUMMARY" => nothing,
                           "GATE_STAMP_FORCE" => "1", "GATE_STAMP_REF" => "trunk") do
                redirect_stdio(; stdout = devnull, stderr = devnull) do
                    verify(_, recorded) = (seen[] = recorded; (failures, provenance_ok))
                    return CH.run_script([verb]; name, root = dir, measure = () -> nothing,
                                         verify, render, publish = _ -> nothing)
                end
            end
            return code, isfile(stamps) ? readchomp(stamps) : ""
        end
        @test stamped("check") == (0, "fake\t$c0")
        @test stamped("check"; failures = ["The ratchet tripped."]) == (1, "")
        @test stamped("check"; failures = ["The provenance differs."],
                      provenance_ok = false) == (1, "")
        seen[] = nothing
        @test stamped("refresh") == (0, "fake\t$c0")
        # `verify` reads the file that the refresh wrote, not the baseline from before it.
        @test seen[] == CH.TOML.parse(written)
        @test stamped("refresh"; failures = ["The next check is red."]) == (0, "")
        @test isfile(name) && read(name, String) == written
        @test stamped("refresh"; refuse = true) == (1, "")
        CH.set_scope!(nothing)
    end

    @testset "a scoped refresh keeps every foreign row" begin
        old = """
        [run.main.file]
        "src/a.jl" = { reviewed = 1 }
        "src/b.jl" = { reviewed = 1 }
        "src/gone.jl" = { reviewed = 4 }

        [run.other.file]
        "src/a.jl" = { reviewed = 2 }
        "src/b.jl" = { reviewed = 2 }
        """
        new = """
        [run.main.file]
        "src/a.jl" = { reviewed = 5 }
        "src/b.jl" = { reviewed = 5 }
        "src/new.jl" = { reviewed = 0 }

        [run.other.file]
        "src/a.jl" = { reviewed = 6 }
        "src/b.jl" = { reviewed = 6 }
        """
        CH.set_scope!(["src/a.jl"])
        merged = CH.keep_foreign_rows(new, old)
        CH.set_scope!(nothing)
        @test merged == """
              [run.main.file]
              "src/a.jl" = { reviewed = 5 }
              "src/b.jl" = { reviewed = 1 }
              "src/new.jl" = { reviewed = 0 }

              [run.other.file]
              "src/a.jl" = { reviewed = 6 }
              "src/b.jl" = { reviewed = 2 }
              """
    end

    #=
    Issue #2189. A run that the baseline does not hold had no rows, so `jet.jl refresh` checked
    no file in it, and a file new to the tree entered that run with `reviewed > 0`.
    =#
    @testset "a new run checks the files new to the tree" begin
        equal(a, b) = a["raw"] == b["raw"]
        r(raw) = Dict("raw" => raw, "reviewed" => 0)
        files = ["ext/new.jl", "src/a.jl", "src/moved.jl"]
        recorded = Dict("main" => Dict("src/a.jl" => r(2), "src/gone.jl" => r(3)),
                        "other" => Dict("src/a.jl" => r(1), "src/gone.jl" => r(4)))
        measured = Dict("main" => Dict("src/a.jl" => r(2), "src/moved.jl" => r(3),
                                       "ext/new.jl" => r(1)),
                        "other" => Dict("src/a.jl" => r(1), "src/moved.jl" => r(4),
                                        "ext/new.jl" => r(0)),
                        "fresh" => Dict("src/a.jl" => r(5), "src/moved.jl" => r(6),
                                        "ext/new.jl" => r(7)))
        CH.set_scope!(nothing)
        e = CH.entries_by_run(files, recorded, measured, equal)
        @test e["main"].pairs == ["src/gone.jl" => "src/moved.jl"]
        @test e["other"].pairs == ["src/gone.jl" => "src/moved.jl"]
        @test e["main"].added == e["other"].added == ["ext/new.jl"]
        # The new run checks the file new to the tree. The tree held `src/a.jl`, and the move of
        # `src/gone.jl` is a rename, so both enter the new run with their measured numbers.
        @test isempty(e["fresh"].pairs)
        @test e["fresh"].added == ["ext/new.jl"]
        # A file that one held run pairs as a rename is not new to the tree.
        measured["other"]["src/moved.jl"] = r(9)
        e = CH.entries_by_run(files, recorded, measured, equal)
        @test e["other"].added == ["ext/new.jl", "src/moved.jl"]
        @test e["fresh"].added == ["ext/new.jl"]
        # With no run held, the refresh writes the first baseline, and no file is added.
        e = CH.entries_by_run(files, Dict{String, Any}(), measured, equal)
        @test sort(collect(keys(e))) == ["fresh", "main", "other"]
        @test all(v -> isempty(v.pairs) && isempty(v.added), values(e))
    end

    @testset "branch_files starts at the merge-base" begin
        dir, _, _, _ = fixture_repo()
        # `trunk` changed `src/b/two.jl` after `work` started. A diff against `trunk` itself
        # names it, and the merge-base does not.
        @test occursin("src/b/two.jl", git(dir, "diff", "--name-only", "trunk"))
        @test CH.branch_files("trunk"; root = dir) == ["src/a/new.jl", "src/a/one.jl"]
        @test CH.command_scope(CH.Command(:check, false, "trunk", nothing); root = dir) ==
              ["src/a/new.jl", "src/a/one.jl"]
        @test CH.command_scope(CH.Command(:check, false)) === nothing
    end

    @testset "the push guard refuses a gate the target moved under" begin
        dir, c0, c1, c2 = fixture_repo()
        stamps = joinpath(dir, ".git", "gate_stamps")

        # The guard acts in each checkout, also beside `main/` of a bare clone (#2774). A checkout
        # opts out when `gate-stamp.skipCheckout` names its top directory. GitHub Actions records
        # nothing.
        local_ = (; force = false, GITHUB_ACTIONS = "")
        @test stamp(dir, "record", "jet"; local_...) == (0, "")
        @test readchomp(stamps) == "jet\t$c0"
        rm(stamps)
        @test stamp(dir, "record", "jet"; force = false, GITHUB_ACTIONS = "true") == (0, "")
        @test !isfile(stamps)
        top = readchomp(Cmd(`git rev-parse --show-toplevel`; dir))
        git(dir, "config", "--add", "gate-stamp.skipCheckout", "/elsewhere")
        git(dir, "config", "--add", "gate-stamp.skipCheckout", top)
        @test stamp(dir, "record", "jet"; local_...) == (0, "")
        @test !isfile(stamps)
        # A worktree that the checkout makes shares the config, and the guard acts there: the
        # config names a path, which `git worktree add` cannot copy, as it copies a worktree config.
        linked = joinpath(mktempdir(), "linked")
        git(dir, "worktree", "add", "-q", "--detach", linked, "work")
        @test stamp(linked, "record", "jet"; local_...) == (0, "")
        @test isfile(joinpath(dir, ".git", "worktrees", "linked", "gate_stamps"))
        git(dir, "worktree", "remove", "--force", linked)
        git(dir, "config", "--unset-all", "gate-stamp.skipCheckout")

        @test first(stamp(dir, "record", "jet")) == 0
        @test readchomp(stamps) == "jet\t$c0"
        push = (; GATE_STAMP_REF = c2, PRE_COMMIT_TO_REF = c1,
                PRE_COMMIT_REMOTE_BRANCH = "refs/heads/dev-work")

        # `trunk` moved in `src/b/`, which the branch does not touch.
        @test first(stamp(dir, "check"; push...)) == 0
        # A push that changes no file under `src/` or `ext/` has no directory to compare.
        @test stamp(dir, "check"; push..., PRE_COMMIT_TO_REF = c0) == (0, "")

        # `trunk` adds a file in `src/a/`, the directory the branch changes.
        git(dir, "checkout", "-q", "trunk")
        put(dir, "src/a/three.jl", "three = 3\n")
        c3 = commit(dir, "c3")
        git(dir, "checkout", "-q", "work")
        code, out = stamp(dir, "check"; push..., GATE_STAMP_REF = c3)
        @test code == 1
        @test occursin("jet, measured on $(c0[1:10])", out)
        @test occursin("src/a/three.jl", out)
        @test !occursin("src/b/two.jl", out)

        # The guard protects the branches of ADR 0240 alone, and a plain run reads HEAD against
        # the ref. A `research-` branch is not one of them. A branch with the prefix `agents/`,
        # the rule until the amendment of 2026-11-23, still is.
        @test first(stamp(dir, "check"; push..., GATE_STAMP_REF = c3,
                          PRE_COMMIT_REMOTE_BRANCH = "refs/heads/other")) == 0
        @test first(stamp(dir, "check"; push..., GATE_STAMP_REF = c3,
                          PRE_COMMIT_REMOTE_BRANCH = "refs/heads/research-work")) == 0
        @test first(stamp(dir, "check"; push..., GATE_STAMP_REF = c3,
                          PRE_COMMIT_REMOTE_BRANCH = "refs/heads/agents/work")) == 1
        @test first(stamp(dir, "check")) == 1
        # The first push of a feature branch has no remote tip. The guard reads the tip of the
        # ref, so it checks that push too, at any depth of the branch name.
        @test first(stamp(dir, "check"; push..., GATE_STAMP_REF = c3,
                          PRE_COMMIT_FROM_REF = "0"^40,
                          PRE_COMMIT_REMOTE_BRANCH = "refs/heads/dev-2205/work")) == 1

        # A gate run again on the rebased tree is current.
        git(dir, "rebase", "-q", "trunk")
        @test first(stamp(dir, "record", "jet")) == 0
        head = git(dir, "rev-parse", "HEAD")
        @test first(stamp(dir, "check"; push..., GATE_STAMP_REF = c3,
                          PRE_COMMIT_TO_REF = head)) == 0

        # A file both sides change, outside `src/`, trips the guard too.
        put(dir, "test/t.jl", "t = 1\n")
        head = commit(dir, "c4 on work")
        @test first(stamp(dir, "record", "test/t.jl")) == 0
        git(dir, "checkout", "-q", "trunk")
        put(dir, "test/t.jl", "t = 2\n")
        c5 = commit(dir, "c5")
        git(dir, "checkout", "-q", "work")
        code, out = stamp(dir, "check"; push..., GATE_STAMP_REF = c5,
                          PRE_COMMIT_TO_REF = head)
        # Both gates measured `c3`, and the branch changes the file `c5` changed.
        @test code == 1
        @test occursin("test/t.jl, measured on $(c3[1:10])", out)
        @test occursin("jet, measured on $(c3[1:10])", out)

        # Recording a gate again replaces its line, and `drop` forgets a stamp.
        @test first(stamp(dir, "record", "jet")) == 0
        @test count(l -> startswith(l, "jet\t"), readlines(stamps)) == 1
        @test first(stamp(dir, "drop", "test/t.jl")) == 0
        @test last(stamp(dir, "list")) == "jet\t$c3\n"
        @test first(stamp(dir, "drop", "jet")) == 0
        @test last(stamp(dir, "list")) == ""
        @test first(stamp(dir, "check"; push..., GATE_STAMP_REF = c5,
                          PRE_COMMIT_TO_REF = head)) == 0
        @test first(stamp(dir, "bogus")) == 2
    end

    @testset "the push guard ends a refusal with the line that drops the stale stamps" begin
        dir, c0, c1, _ = fixture_repo()
        @test first(stamp(dir, "record", "jet", "size")) == 0
        git(dir, "checkout", "-q", "trunk")
        put(dir, "src/a/three.jl", "three = 3\n")
        c3 = commit(dir, "c3")
        git(dir, "checkout", "-q", "work")
        code, out = stamp(dir, "check"; GATE_STAMP_REF = c3, PRE_COMMIT_TO_REF = c1,
                          PRE_COMMIT_REMOTE_BRANCH = "refs/heads/dev-work")
        @test code == 1
        @test occursin("code_health/gate_stamp.sh drop jet size", out)
    end

    @testset "the landing base of ADR 0240 is stored once and guards each branch prefix" begin
        #=
        A session on the branch of a map measures its gates against that branch, not
        `origin/main`. `base <ref>` stores the landing base in the git directory, and every stamp and
        check reads it. The guard protects each prefix of `BRANCH_PREFIXES` in `lands_on.sh`, and
        `main` is the only long-lived branch (#2772). An empty `GATE_STAMP_REF` stands for a session
        that sets no override.
        =#
        dir, c0, c1, _ = fixture_repo()
        stored = (; GATE_STAMP_REF = "")
        @test stamp(dir, "base"; stored...) == (0, "origin/main\n")
        code, out = stamp(dir, "base", "origin/nowhere"; stored...)
        @test code == 2
        @test occursin("names no commit", out)
        @test stamp(dir, "base", "a", "b"; stored...)[1] == 2
        # The branch of a map plays the landing base.
        git(dir, "update-ref", "refs/remotes/origin/map-3-x", "trunk")
        @test first(stamp(dir, "base", "origin/map-3-x"; stored...)) == 0
        @test stamp(dir, "base"; stored...) == (0, "origin/map-3-x\n")
        # `GATE_STAMP_REF` still overrides the stored base.
        @test stamp(dir, "base") == (0, "trunk\n")
        @test first(stamp(dir, "record", "jet"; stored...)) == 0
        @test readchomp(joinpath(dir, ".git", "gate_stamps")) == "jet\t$c0"

        # The map branch moves in `src/a/`, the directory the push changes.
        git(dir, "checkout", "-q", "trunk")
        put(dir, "src/a/three.jl", "three = 3\n")
        c3 = commit(dir, "c3")
        git(dir, "checkout", "-q", "work")
        git(dir, "update-ref", "refs/remotes/origin/map-3-x", c3)
        shared = (; stored..., PRE_COMMIT_TO_REF = c1,
                  PRE_COMMIT_REMOTE_BRANCH = "refs/heads/map-3-x")
        code, out = stamp(dir, "check"; shared...)
        @test code == 1
        @test occursin("jet, measured on $(c0[1:10])", out)
        # Each prefix of a branch that runs the workflows is guarded, the old `dev-` too.
        for branch in
            ("feat-a", "fix-a", "perf-a", "docs-a", "tool-a", "sweep-1-a", "dev-a",
             "agents/1-a")
            @test first(stamp(dir, "check"; shared...,
                              PRE_COMMIT_REMOTE_BRANCH = "refs/heads/$branch")) == 1
        end
        # A research branch, a bot branch and the old shared branches are not.
        for branch in ("research-a", "auto-pre-commit-update", "dev", "dev2", "feat")
            @test first(stamp(dir, "check"; shared...,
                              PRE_COMMIT_REMOTE_BRANCH = "refs/heads/$branch")) == 0
        end
    end

    @testset "a push that changes src/ needs the required gates or a waiver" begin
        dir, c0, c1, c2 = fixture_repo()
        push = (; GATE_STAMP_REF = c2, PRE_COMMIT_TO_REF = c1,
                PRE_COMMIT_REMOTE_BRANCH = "refs/heads/dev-work",
                GATE_STAMP_REQUIRED = "jet doctest")
        # No stamp at all: both gates are absent.
        code, out = stamp(dir, "check"; push...)
        @test code == 1
        # The guard asks for the scoped doctest run, not the full one.
        @test occursin("no stamp records these gates: jet doctest-files\n", out)
        @test first(stamp(dir, "record", "jet")) == 0
        code, out = stamp(dir, "check"; push...)
        @test code == 1
        @test occursin("these gates: doctest-files\n", out)
        # A waiver carries its reason, and `list` shows it. A waiver of `doctest` covers the
        # scoped run.
        @test first(stamp(dir, "waive", "doctest", "no", "docstring", "changed")) == 0
        @test occursin("doctest\twaived: no docstring changed", last(stamp(dir, "list")))
        @test first(stamp(dir, "check"; push...)) == 0
        @test first(stamp(dir, "waive", "doctest")) == 2
        # A push that changes nothing under src/ or ext/ needs no gate.
        dir2, d0, _, d2 = fixture_repo()
        @test first(stamp(dir2, "check"; push..., GATE_STAMP_REF = d2,
                          PRE_COMMIT_TO_REF = d0)) == 0
    end

    @testset "gate_reach names the class of a change" begin
        R = GateReachSeam.GateReach
        old = reach_text()
        @test R.file_class("src/a.jl", old, reach_text(; doc = "Other prose.")) == "prose"
        @test R.file_class("src/a.jl", old, reach_text(; field = "other doc")) == "prose"
        @test R.file_class("src/a.jl", old, reach_text(; out = "3")) == "block"
        @test R.file_class("src/a.jl", old, reach_text(; msg = "other")) == "literal"
        @test R.file_class("src/a.jl", old, reach_text(; body = "x + 2")) == "code"
        @test R.file_class("src/a.jl", old, nothing) == "code"
        @test R.file_class("src/a.jl", old, "f(x) = (") == "code"
        # A string that a function returns is not a docstring.
        h(s) = "function h()\n    \"$s\"\nend\n"
        @test R.file_class("src/a.jl", h("a"), h("b")) == "literal"
        # A key or a value of a docstring dictionary feeds only docstrings.
        d(k, v) = "unique_key_dict!(arg_dict, :arg_dict, :$k => \"$v\")\n"
        dicts = "src/01_Base/01_DocstringDictionaries/02_X.jl"
        @test R.file_class(dicts, d("w", "a"), d("v", "b")) == "prose"
        @test R.file_class("src/b.jl", d("w", "a"), d("w", "b")) == "literal"
        @test R.file_class(dicts, d("w", "a"), d("w", "a") * "x = 1\n") == "code"
    end

    @testset "the check Version asks a version of a change of code alone (#2459)" begin
        one = "src/a/one.jl"
        # Docstring prose and a page under src/ need no version.
        code, out = version_check(version_repo(one => reach_text(; doc = "Other prose."))...)
        @test code == 0
        @test occursin("prose src/a/one.jl", out)
        @test occursin("only docstring prose", out)
        code, out = version_check(version_repo("src/CLAUDE.md" => "Other rules.\n")...)
        @test code == 0
        @test occursin("no code file", out)
        # Code, a `jldoctest` line and a file that is not Julia source need one.
        for (file, text) in
            (one => reach_text(; body = "x + 2"), one => reach_text(; out = "3"),
             "src/r.js" => "let a = 2;\n")
            code, out = version_check(version_repo(file => text)...)
            @test code == 1
            @test occursin("must be above 0.1.0", out)
            code, out = version_check(version_repo(file => text; version = "0.1.1")...)
            @test code == 0
            @test occursin("its version is above the one of main", out)
        end
        # Rule 2 still reads the release notes of a change of prose.
        dir, head = version_repo(one => reach_text(; doc = "Other prose."))
        code, out = version_check(dir, head;
                                  body = "Release notes:\n\nv0.1.1 is a patch.\n")
        @test code == 1
        @test occursin("name v0.1.1, but Project.toml holds 0.1.0", out)
    end

    @testset "the push guard demands only the gates a change reaches" begin
        guard(dir, from, to) = stamp(dir, "check"; GATE_STAMP_REF = from,
                                     PRE_COMMIT_TO_REF = to,
                                     PRE_COMMIT_REMOTE_BRANCH = "refs/heads/dev-work",
                                     GATE_STAMP_REQUIRED = "jet doctest coverage")
        demand(text) = guard(reach_repo(text)...)
        @test demand(reach_text(; doc = "Other prose.")) == (0, "")
        # A changed literal moves no counter, so it needs no `coverage` stamp (#1912).
        code, out = demand(reach_text(; msg = "other"))
        @test occursin("(literal), and no stamp records these gates: doctest-files\n", out)
        # A change to the code needs the scoped doctest run, as it needs a scoped run of JET.
        dir, c0, c1 = reach_repo(reach_text(; body = "x + 2"))
        code, out = guard(dir, c0, c1)
        @test occursin("(code), and no stamp records these gates: jet doctest-files coverage\n",
                       out)
        @test first(stamp(dir, "record", "jet", "doctest-files", "coverage")) == 0
        @test guard(dir, c0, c1) == (0, "")
        # A changed block needs the scoped run, and the full run covers it.
        dir, c0, c1 = reach_repo(reach_text(; out = "3"))
        code, out = guard(dir, c0, c1)
        @test code == 1
        @test occursin("(block), and no stamp records these gates: doctest-files\n", out)
        @test first(stamp(dir, "record", "doctest")) == 0
        @test guard(dir, c0, c1) == (0, "")
        # A file under src/ that is not Julia reaches no gate.
        put(dir, "src/CLAUDE.md", "rules\n")
        c2 = commit(dir, "c2")
        @test guard(dir, c1, c2) == (0, "")
        # `reach` reads the working tree against the ref, and names the gates.
        put(dir, "src/a/one.jl", reach_text(; doc = "Other prose."))
        code, out = stamp(dir, "reach"; GATE_STAMP_REQUIRED = "jet size doctest")
        @test code == 0
        @test occursin("prose src/a/one.jl\nreach prose\ngates size\n", out)
    end

    @testset "a push that changes prose needs a green run of each census that reads it" begin
        t(n) = "test/test_$(n).jl"
        c64, c71 = t("64_docs_page_metadata_census"), t("71_process_citation_census")
        c72, c74 = t("72_prose_census"), t("74_source_citation_census")
        c46 = t("46_standards_citation_census")
        c90 = t("90_docstring_census")
        any_repo = first(fixture_repo())
        read_by(path) = Set(split(last(stamp(any_repo, "censuses", path))))
        @test read_by("src/a/b.jl") == Set([c64, c71, c74, c90])
        @test read_by("ext/X.jl") == Set([c64, c71, c74, c90])
        @test read_by("code_health/docstrings_baseline.toml") == Set([c90])
        @test read_by("docs/src/migration.md") == Set([c64, c71, c72, c74])
        @test read_by("examples/01_x.jl") == Set([c64, c71, c72, c74])
        @test read_by("docs/src/contribute/3-code-health.md") == Set([c64])
        @test read_by("docs/paper/CLAUDE.md") == Set([c64, c46])
        @test read_by("GLOSSARY.md") == Set([c46, c72, c74])
        @test read_by(".github/instructions/a.md") == Set([c46])
        # `test_90` reads the table of reference docstrings in the standard, and the three
        # censuses include the patterns of `prose.jl`.
        @test read_by(".github/instructions/julia-docstrings.instructions.md") ==
              Set([c46, c90])
        @test read_by("code_health/prose.jl") == Set([c72, c74, c90])
        @test read_by("code_health/docstrings.jl") == Set([c90])
        @test isempty(read_by("test/x.jl"))
        # A change of docstring prose needs no gate of the code, and needs the censuses of the
        # library. The demand stands whatever the class of the change.
        guard(dir, from, to) = stamp(dir, "check"; GATE_STAMP_REF = from,
                                     PRE_COMMIT_TO_REF = to,
                                     PRE_COMMIT_REMOTE_BRANCH = "refs/heads/dev-work",
                                     GATE_STAMP_CENSUS = "on")
        dir, c0, c1 = reach_repo(reach_text(; doc = "Other prose."))
        code, out = guard(dir, c0, c1)
        @test code == 1
        @test occursin("no green run records\nthem: $c64 $c71 $c74 $c90\n", out)
        @test occursin("run_files.jl --done=<path> " *
                       "test_64_docs_page_metadata_census.jl test_71_process_citation_census.jl " *
                       "test_74_source_citation_census.jl test_90_docstring_census.jl\n",
                       out)
        @test first(stamp(dir, "record", c64, c71, c90)) == 0
        code, out = guard(dir, c0, c1)
        @test code == 1
        @test occursin("them: $c74\n", out)
        # A known red takes a waiver that names its issue.
        @test first(stamp(dir, "waive", c74, "#1")) == 0
        @test guard(dir, c0, c1) == (0, "")
        # A page outside the library needs its censuses with no change under src/.
        put(dir, "docs/src/migration.md", "a row\n")
        c2 = commit(dir, "c2")
        code, out = guard(dir, c1, c2)
        @test code == 1
        @test occursin("them: $c72\n", out)
        # `reach` names the censuses of the working tree against the ref, an untracked file too.
        put(dir, "GLOSSARY.md", "a term\n")
        code, out = stamp(dir, "reach"; GATE_STAMP_CENSUS = "on")
        @test code == 0
        @test occursin("censuses $c46 $c64 $c71 $c72 $c74 $c90\n", out)
    end

    @testset "a push that changes the code needs the censuses of positional parameters and boxes (#2695, #2895)" begin
        t(n) = "test/test_$(n).jl"
        c64, c71 = t("64_docs_page_metadata_census"), t("71_process_citation_census")
        c74, c90 = t("74_source_citation_census"), t("90_docstring_census")
        c91, c93 = t("91_positional_parameter_census"), t("93_boxed_capture_census")
        any_repo = first(fixture_repo())
        read_by(path) = Set(split(last(stamp(any_repo, "censuses", path))))
        @test read_by("code_health/positional_parameters.jl") == Set([c91, c93])
        @test read_by("code_health/positional_parameters_baseline.toml") == Set([c91, c93])
        @test strip(last(stamp(any_repo, "readers",
                               "code_health/positional_parameters_baseline.toml"))) ==
              "$c91 $c93"
        guard(dir, from, to) = stamp(dir, "check"; GATE_STAMP_REF = from,
                                     PRE_COMMIT_TO_REF = to,
                                     PRE_COMMIT_REMOTE_BRANCH = "refs/heads/dev-work",
                                     GATE_STAMP_CENSUS = "on")
        # A change of the code can move a field, add a reader or box a capture, so it needs both
        # censuses.
        dir, c0, c1 = reach_repo(reach_text(; body = "x + 2"))
        code, out = guard(dir, c0, c1)
        @test code == 1
        @test occursin("no green run records\nthem: $c64 $c71 $c74 $c90 $c91 $c93\n", out)
        @test first(stamp(dir, "record", c64, c71, c74, c90, c91, c93)) == 0
        @test guard(dir, c0, c1) == (0, "")
        # A changed literal and docstring prose move no field and no signature.
        for text in (reach_text(; msg = "other"), reach_text(; doc = "Other prose."))
            code, out = guard(reach_repo(text)...)
            @test code == 1
            @test !occursin(c91, out)
            @test !occursin(c93, out)
        end
        # `reach` names it for a change of the code in the working tree.
        put(dir, "src/a/one.jl", reach_text(; body = "x + 3"))
        code, out = stamp(dir, "reach"; GATE_STAMP_REF = c1, GATE_STAMP_CENSUS = "on")
        @test code == 0
        @test occursin("censuses $c64 $c71 $c74 $c90 $c91 $c93\n", out)
    end

    @testset "a stamp goes stale only on a change that can alter what the gate measured" begin
        # The branch changes the code of `src/a/one.jl` and a manual page, and records a stamp
        # of each kind of gate.
        dir, c0, _ = reach_repo(reach_text(; body = "x + 2"))
        put(dir, "docs/src/page.md", "work\n")
        head = commit(dir, "a page on work")
        gates = ("jet", "coverage", "doctest", "doctest-files", "size", "prose",
                 "test/t.jl")
        @test first(stamp(dir, "record", gates...)) == 0
        # The sibling commits `change` on `trunk`. Return the gates the guard names as stale.
        function stale_on(change)
            git(dir, "checkout", "-q", "trunk")
            git(dir, "reset", "-q", "--hard", c0)
            change()
            from = commit(dir, "a sibling change")
            git(dir, "checkout", "-q", "work")
            _, out = stamp(dir, "check"; GATE_STAMP_REF = from, PRE_COMMIT_TO_REF = head,
                           PRE_COMMIT_REMOTE_BRANCH = "refs/heads/dev-work")
            return Set(m.captures[1] for m in eachmatch(r"^  (\S+), measured on"m, out))
        end
        # A page of prose stales the prose gate, the test files and the full doctest run, and
        # no gate that measures the code.
        @test stale_on(() -> put(dir, "docs/src/page.md", "trunk\n")) ==
              Set(["prose", "test/t.jl", "doctest"])
        # A change to docstring prose in a file the branch changes stales neither JET, coverage
        # nor a doctest stamp.
        @test stale_on(() -> put(dir, "src/a/one.jl", reach_text(; doc = "Other prose."))) ==
              Set(["size", "prose", "test/t.jl"])
        # A changed block stales both doctest stamps, and neither JET nor coverage.
        @test stale_on(() -> put(dir, "src/a/one.jl", reach_text(; out = "3"))) ==
              Set(["doctest", "doctest-files", "size", "prose", "test/t.jl"])
        # A change to the code stales every gate.
        @test stale_on(() -> put(dir, "src/a/one.jl", reach_text(; body = "x + 3"))) ==
              Set(gates)
    end

    @testset "a commit this worktree pushed is not a sibling's change" begin
        dir, c0, c1, c2 = fixture_repo()
        @test first(stamp(dir, "record", "jet")) == 0
        # The guard lets the push of `c1` through and remembers it. `trunk` then holds `c1`.
        @test first(stamp(dir, "check"; GATE_STAMP_REF = c0, PRE_COMMIT_TO_REF = c1,
                          PRE_COMMIT_REMOTE_BRANCH = "refs/heads/dev-work")) == 0
        @test occursin(c1, read(joinpath(dir, ".git", "gate_pushed"), String))
        git(dir, "checkout", "-q", "trunk")
        git(dir, "reset", "-q", "--hard", c1)
        git(dir, "checkout", "-q", "work")
        put(dir, "src/a/one.jl", "one = 111\n")
        c6 = commit(dir, "c6 on work")
        push = (; GATE_STAMP_REF = c1, PRE_COMMIT_TO_REF = c6,
                PRE_COMMIT_REMOTE_BRANCH = "refs/heads/dev-work")
        # `trunk` moved from `c0` to `c1` in `src/a/one.jl`, the file `c6` changes, but the move is
        # this worktree's own push.
        @test first(stamp(dir, "check"; push...)) == 0
        rm(joinpath(dir, ".git", "gate_pushed"))
        @test first(stamp(dir, "check"; push...)) == 1
    end

    @testset "a shared ledger file stales only the gates that read it" begin
        dir, c0, _, _ = fixture_repo()
        put(dir, "GLOSSARY.md", "a\n")
        put(dir, "code_health/sweep_manifest.toml", "a = 1\n")
        head = commit(dir, "ledgers on work")
        @test first(stamp(dir, "record", "jet", "prose", "test/test_45_sweep_census.jl")) ==
              0
        git(dir, "checkout", "-q", "trunk")
        put(dir, "GLOSSARY.md", "b\n")
        put(dir, "code_health/sweep_manifest.toml", "a = 2\n")
        c7 = commit(dir, "ledgers on trunk")
        git(dir, "checkout", "-q", "work")
        code, out = stamp(dir, "check"; GATE_STAMP_REF = c7, PRE_COMMIT_TO_REF = head,
                          PRE_COMMIT_REMOTE_BRANCH = "refs/heads/dev-work")
        @test code == 1
        @test occursin("prose, measured on", out)
        @test occursin("test/test_45_sweep_census.jl, measured on", out)
        @test !occursin("jet, measured on", out)
        @test occursin("drop prose test/test_45_sweep_census.jl", out)
        @test strip(last(stamp(dir, "readers", "src/a/one.jl"))) == "*"
        @test strip(last(stamp(dir, "readers", "code_health/jet_baseline.toml"))) == "jet"
    end

    @testset "the ledger readers of the push guard cover every test that names the ledger" begin
        # A test file reads a ledger when its own text names it, or when it includes a
        # `code_health/` script whose text names it. `CodeHealth.jl` is left out: nearly every
        # census includes it, and it names the manifest only for `test_45`.
        root = joinpath(@__DIR__, "..")
        needles = ["code_health/sweep_manifest.toml" => ["sweep_manifest"],
                   "GLOSSARY.md" => ["GLOSSARY"],
                   "code_health/size_baseline.toml" => ["size_baseline"],
                   "code_health/prose_baseline.toml" => ["prose_baseline"],
                   "code_health/docstrings_baseline.toml" => ["docstrings_baseline"],
                   "code_health/positional_parameters_baseline.toml" =>
                       ["positional_parameters"],
                   "code_health/jet_baseline.toml" => ["jet_baseline"],
                   "code_health/complexity_baseline.toml" => ["complexity_baseline"],
                   "code_health/perf_baseline.toml" => ["perf_baseline"]]
        scripts = filter(f -> endswith(f, ".jl") && f != "CodeHealth.jl",
                         readdir(joinpath(root, "code_health")))
        script_text = Dict(f => read(joinpath(root, "code_health", f), String)
                           for f in scripts)
        for (ledger, words) in needles
            listed = split(strip(last(stamp(root, "readers", ledger; force = false))))
            for f in
                filter(f -> occursin(r"^test_.*\.jl$", f), readdir(joinpath(root, "test")))
                f == "test_76_gate_tooling.jl" && continue
                text = read(joinpath(root, "test", f), String)
                names_it = any(w -> occursin(w, text), words)
                via = any(s -> occursin("\"code_health\", \"$s\"", text) &&
                               any(w -> occursin(w, script_text[s]), words), scripts)
                if names_it || via
                    @test "test/$f" in listed
                end
            end
        end
    end

    @testset "run_files writes the PID of the root process beside the done file" begin
        RF = DriverSeam.RunFiles
        dir = mktempdir()
        done = joinpath(dir, "run.done")
        env = Dict{String, String}()
        @test RF.write_pid(["--done=$(done)", "test_04"]; env) == done * ".pid"
        @test readchomp(done * ".pid") == string(getpid())
        @test env["RUN_FILES_ROOT_PID"] == string(getpid())
        # A child of `--coverage` or `--ci` inherits the variable and keeps the file of the root.
        write(done * ".pid", "1\n")
        @test RF.write_pid(["--done=$(done)", "test_04"]; env) === nothing
        @test readchomp(done * ".pid") == "1"
        # A run with no `--done` writes no file.
        @test RF.write_pid(["test_04"]; env = Dict{String, String}()) === nothing
        @test readdir(dir) == ["run.done.pid"]
        # A new root removes the verdict of an earlier run at the same path (#2442).
        write(done, "DONE files=1 status=ok\n")
        @test RF.write_pid(["--done=$(done)", "test_04"]; env = Dict{String, String}()) ==
              done * ".pid"
        @test !isfile(done)
        # It keeps a done file that `--resume` reads.
        write(done, "RESULT test_04.jl pass=1\n")
        @test RF.write_pid(["--resume=$(done)", "--done=$(done)", "test_04"];
                           env = Dict{String, String}()) == done * ".pid"
        @test isfile(done)
        # Also when `--resume` spells the path in another form.
        other = joinpath(dir, ".", "run.done")
        @test RF.write_pid(["--resume=$(other)", "--done=$(done)", "test_04"];
                           env = Dict{String, String}()) == done * ".pid"
        @test isfile(done)
        # And through a link to its folder, which `abspath` does not resolve.
        link = joinpath(mktempdir(), "link")
        symlink(dir, link)
        @test RF.write_pid(["--resume=$(joinpath(link, "run.done"))", "--done=$(done)",
                            "test_04"]; env = Dict{String, String}()) == done * ".pid"
        @test isfile(done)
        # A `--resume` that names another file removes the verdict.
        @test RF.write_pid(["--resume=$(joinpath(dir, "other.done"))", "--done=$(done)",
                            "test_04"]; env = Dict{String, String}()) == done * ".pid"
        @test !isfile(done)
    end

    @testset "run_files counts each file after the preamble" begin
        RF = DriverSeam.RunFiles
        code = RF.init_code()
        @test code isa Expr && code.head === :block
        # The preamble defines `find_tol`, which a hand-copied `using` list leaves out.
        @test any(e -> e isa Expr && e.head === :function, code.args)

        path = joinpath(mktempdir(), "test_fixture.jl")
        write(path, """
              @testset "outer" begin
                  @test find_tol(1.0, 1.0) === nothing
                  # `@test_throws` returns the result that `record` returns (#1475).
                  r = @test_throws ErrorException error("x")
                  @test r.value isa ErrorException
                  @testset "inner" begin
                      @test 1 == 1
                      @test 1 == 2
                      @test_broken 1 == 2
                      # A failed `@test_logs` is a fail, not an error of the driver.
                      @test_logs (:warn, "never logged") nothing
                  end
                  @test error("boom")
              end
              """)
        RF.OUT[] = devnull
        ts, seconds = redirect_stdout(devnull) do
            return RF.run_file(path; code)
        end
        RF.OUT[] = stdout
        @test (ts.pass, ts.fail, ts.error, ts.broken) == (4, 2, 1, 1)
        @test seconds >= 0
        @test RF.result_line(ts, 1.0) ==
              "RESULT test_fixture.jl pass=4 fail=2 error=1 broken=1 seconds=1.0"
        @test RF.done_line([ts]) == "DONE files=1 pass=4 fail=2 error=1 broken=1 status=red"
        @test RF.resolve("test_76_gate_tooling.jl") ==
              joinpath(RF.TEST_DIR, "test_76_gate_tooling.jl")
        @test_throws ErrorException RF.resolve("test_no_such_file.jl")

        # The suite binds the module of each file in `Main`, so a census of a later file reads
        # the types of an earlier one through `subtypes`, as on a worker of CI (R59 of #1817).
        dir = mktempdir()
        first_file = joinpath(dir, "test_defines.jl")
        write(first_file, """
              struct RunFilesProbeLeaf <: Base.AbstractDisplay end
              @testset "bound" begin
                  @test getfield(Main, nameof(@__MODULE__)) === @__MODULE__
              end
              """)
        second_file = joinpath(dir, "test_reads.jl")
        write(second_file, """
              using InteractiveUtils
              @testset "reads" begin
                  @test any(T -> nameof(T) === :RunFilesProbeLeaf,
                            InteractiveUtils.subtypes(Base.AbstractDisplay))
              end
              """)
        RF.OUT[] = devnull
        ts1, ts2 = redirect_stdout(devnull) do
            return first(RF.run_file(first_file; code)),
                   first(RF.run_file(second_file; code))
        end
        RF.OUT[] = stdout
        @test (ts1.pass, ts1.fail, ts1.error) == (1, 0, 0)
        @test (ts2.pass, ts2.fail, ts2.error) == (1, 0, 0)

        cov = joinpath(mktempdir(), "x.jl.123.cov")
        write(cov,
              "        - function f(x)\n        3     y = x\n        0     z = 1\n" *
              "        - end\n")
        @test RF.coverage_lines(cov) == (2, [3])
        @test RF.coverage_tags(cov) == [nothing, 3, 0, nothing]

        # A `PATCH` line reads the added lines as CI does (#1912). A method that no test compiled
        # has no counter at all, and CI reads each line of its body as a miss.
        text = "function f(x)\n    y = x\n    return y\nend\ng(x)::Int = 2x\nconst c = 1\n"
        body = RF.function_body_lines(text)
        @test issubset(Set([2, 3, 5]), body)
        @test !(6 in body)
        @test RF.function_body_lines("h(x) where {T} = x\nk = 1\n") == Set([1])
        tags = [nothing, nothing, nothing, nothing, 3, nothing]
        @test RF.patch_misses(tags, Set([2, 3, 5]), 1:6) == [2, 3]
        @test RF.patch_misses(tags, Set([2, 3, 5]), [5, 6]) == Int[]
        @test RF.patch_misses([nothing, 1, 0], Set([2, 3]), [3]) == [3]
        # A file that no test loaded has no tags, so every body line it adds is a miss.
        @test RF.patch_misses(Union{Nothing, Int}[], Set([2, 3]), [1, 2]) == [2]
        # CoverageTools v1.4.2 amends a method only when no line of its body has a counter, and a
        # `->` closure is a method (R23 of #1817). The tags are those of a run that called `p`
        # and never called `h` or `q`: CI reads the lines of `h` as misses, and not those of `q`.
        text = "const h = x -> begin\n    y = 2x\n    return y\nend\nfunction p(x)\n" *
               "    q = y -> begin\n        z = 3y\n        return z\n    end\n" *
               "    return x\nend\n"
        tags = Union{Nothing, Int}[nothing, nothing, nothing, nothing, nothing, 1, nothing,
                                   nothing, nothing, 1, nothing]
        body = RF.function_body_lines(text, tags)
        @test body == Set([1, 2, 3])
        @test RF.patch_misses(tags, body, 1:11) == [1, 2, 3]
        # The body block of a `function` opens with a line node of its first line.
        @test RF.function_body_lines(text) == Set([1, 2, 3, 5, 6, 7, 8, 10])
        # The location of a macro call is not a statement of its own.
        @test RF.function_body_lines("f(x) = @inline g(x)\n") == Set([1])
        diff = "@@ -1,0 +2,3 @@\n+a\n+b\n+c\n@@ -10 +14 @@\n-x\n+y\n@@ -20,2 +22,0 @@\n-p\n-q\n"
        @test RF.added_lines(diff) == Set([2, 3, 4, 14])
        # Each of the two refusals of `--coverage` names its own cause.
        msg(f) =
            try
                f()
                ""
            catch e
                sprint(showerror, e)
            end
        @test occursin("absolute directory", msg(() -> RF.run_coverage("cov", String[])))
        missing_dir = joinpath(mktempdir(), "no_such_dir")
        @test occursin("a source directory that exists",
                       msg(() -> RF.run_coverage(missing_dir, String[])))
        # The child of a coverage run gives its output and its errors to the run, so a red
        # file shows its failure text in the log of the run, beside its `RESULT` line.
        out = IOBuffer()
        err = IOBuffer()
        p = RF.coverage_child(`$(Base.julia_cmd()) --startup-file=no -e 'println("RESULT x"); error("boom")'`;
                              out = out, err = err)
        wait(p)
        @test !success(p)
        @test occursin("RESULT x", String(take!(out)))
        @test occursin("boom", String(take!(err)))
    end

    @testset "run_files --testset prunes to the selected sets, --time-depth times them" begin
        RF = DriverSeam.RunFiles
        code = RF.init_code()
        dir = mktempdir()
        # An unselected body that ran would error, so a count of zero errors proves the pruning.
        write(joinpath(dir, "helper.jl"), """
              const FROM_HELPER = 3
              @testset "helper set" begin
                  error("an unselected set of an included file ran")
              end
              """)
        path = joinpath(dir, "test_fixture.jl")
        write(path, """
              include(joinpath(@__DIR__, "helper.jl"))
              const SETUP = 1
              @test error("a top-level assertion ran")
              @testset "outer" begin
                  x = SETUP + 1
                  @test error("an assertion on the path ran")
                  @testset "skip me" begin
                      error("an unselected body ran")
                  end
                  for k in 1:2
                      y = k
                      @testset "pick \$(k)" begin
                          @test y == k
                          @testset "inner" begin
                              @test x == 2
                              @test FROM_HELPER == 3
                          end
                      end
                      @testset "other" begin
                          error("an unselected body ran")
                      end
                  end
                  if true
                      @testset "pick in an if" begin
                          @test true
                      end
                  else
                      @testset "never" begin
                          error("an unselected body ran")
                      end
                  end
                  foreach(1:1) do _
                      @testset "pick in a do block" begin
                          @test true
                      end
                      @testset "skip in a do block" begin
                          error("an unselected body ran")
                      end
                  end
              end
              @testset "not on the path" begin
                  error("an unselected body ran")
              end
              """)
        sel = RF.Select(r"^pick")
        buf = IOBuffer()
        RF.OUT[] = buf
        ts, _ = redirect_stdout(devnull) do
            return RF.run_file(path; code, select = sel, time_depth = 2)
        end
        RF.OUT[] = stdout
        @test (ts.pass, ts.fail, ts.error, ts.broken) == (8, 0, 0, 0)
        @test sel.matched[] == 3
        @test ts.ran ==
              ["outer > pick 1 > inner", "outer > pick 1", "outer > pick 2 > inner",
               "outer > pick 2", "outer > pick in an if", "outer > pick in a do block",
               "outer"]
        # Depth 2 and above are timed, depth 3 is not, and each line ends with its seconds.
        times = filter(startswith("TIME "), split(String(take!(buf)), '\n'))
        @test length(times) == 5
        @test all(l -> startswith(l, "TIME test_fixture.jl outer"), times)
        @test all(l -> tryparse(Float64, last(split(l))) !== nothing, times)
        @test RF.result_line(ts, 1.0; selected = 3) ==
              "RESULT test_fixture.jl pass=8 fail=0 error=0 broken=0 seconds=1.0 selected=3"

        # A regex that selects nothing makes the file red: a run that tested nothing proves
        # nothing.
        RF.OUT[] = devnull
        ts, _ = redirect_stdout(devnull) do
            return RF.run_file(path; code, select = RF.Select(r"no such set"))
        end
        RF.OUT[] = stdout
        @test (ts.pass, ts.error) == (0, 1)

        @test RF.testset_label(Meta.parse("@testset \"a \$(b) c\" for b in 1:2 end")) ==
              "a \$(b) c"
        @test RF.testset_label(Meta.parse("@testset begin end")) == "test set"
        @test RF.is_testset(Meta.parse("Test.@testset \"a\" begin end"))
    end

    @testset "run_files reads test/known_red.toml and names a known red" begin
        RF = DriverSeam.RunFiles
        # Every row of the real file names a test file that exists.
        for r in RF.known_red()
            @test isfile(joinpath(RF.TEST_DIR, r.file))
            @test r.issue > 0 && !isempty(r.reason)
        end
        bad = joinpath(mktempdir(), "known_red.toml")
        write(bad,
              "[[red]]\nfile = \"test_x.jl\"\nissue = 1\nreason = \"r\"\ntestest = \"typo\"\n")
        @test_throws ErrorException RF.known_red(bad)
        write(bad, "[[red]]\nfile = \"test_x.jl\"\nissue = 1\n")
        @test_throws ErrorException RF.known_red(bad)
        @test RF.known_red(joinpath(mktempdir(), "absent.toml")) == RF.KnownRed[]

        function fixture_set(; failed, ran)
            ts = RF.Collect("test_x.jl"; top = true)
            ts.failed, ts.ran = failed, ran
            ts.fail = length(failed)
            return ts
        end
        rows = [RF.KnownRed("test_x.jl", "slow solve", 7, "a tolerance", "Linux"),
                RF.KnownRed("test_y.jl", nothing, 8, "other file", nothing)]
        ran = ["a > slow solve", "a > fast", "a"]
        # A red inside the row's test set is named, with the host note.
        note, stale = RF.known_red_notes(fixture_set(; failed = ["a > slow solve"], ran),
                                         rows)
        @test note == "known red, #7: a tolerance (Linux)"
        @test isempty(stale)
        # A red outside every row is named after the rows.
        note, stale = RF.known_red_notes(fixture_set(;
                                                     failed = ["a > slow solve",
                                                               "a > fast"], ran), rows)
        @test note ==
              "known red, #7: a tolerance (Linux); red outside known_red.toml: a > fast"
        # A red that no row covers has no note, so it reads as the session's own.
        note, stale = RF.known_red_notes(fixture_set(; failed = ["a > fast"], ran), rows)
        @test note == ""
        @test length(stale) == 1 && startswith(only(stale), "STALE test/known_red.toml")
        # A row whose test set passed is stale. Under --testset, a row whose set did not run is
        # not judged, nor is a row of a whole file.
        note, stale = RF.known_red_notes(fixture_set(; failed = String[], ran), rows)
        @test note == "" && length(stale) == 1
        @test occursin("#7", only(stale)) && occursin("Linux", only(stale))
        note, stale = RF.known_red_notes(fixture_set(; failed = String[],
                                                     ran = ["a > fast"]), rows;
                                         filtered = true)
        @test note == "" && isempty(stale)
        whole = [RF.KnownRed("test_x.jl", nothing, 9, "all of it", nothing)]
        note, stale = RF.known_red_notes(fixture_set(; failed = [""], ran = String[]),
                                         whole)
        @test note == "known red, #9: all of it"
        note, stale = RF.known_red_notes(fixture_set(; failed = String[], ran = String[]),
                                         whole; filtered = true)
        @test isempty(stale)
        @test length(last(RF.known_red_notes(fixture_set(; failed = String[],
                                                         ran = String[]), whole))) == 1
    end

    @testset "runtests passes a run whose every failure a known_red row covers (#1781)" begin
        KR = DriverSeam.RunFiles.KnownRedRows
        rows = [KR.KnownRed("test_x.jl", "slow solve", 7, "a tolerance", "Linux"),
                KR.KnownRed("test_y.jl", nothing, 8, "other file", nothing)]
        # `Test` prints the head of a block in bold when the log has colour.
        bold(s) = "\e[1m" * s * "\e[22m"
        function block(name, head, site)
            return "Error in testset $name:\n$(bold(head)) at $(bold(site))\n  Expression: a == b\n"
        end
        summary = "Test Summary: | Pass  Fail  Total\n  Overall     |    9     1     10\n"
        # A block that a test file prints comes before the summary, and is not a site.
        early = block("slow solve", "Test Failed", "/r/test/test_x.jl:1")
        text(blocks...) = early * summary * join(blocks)
        known = block("slow solve", "Test Failed", "/r/test/test_x.jl:12")
        whole = block("any set", "Error During Test", "/r/test/test_y.jl:4")
        @test KR.failure_sites(text(known, whole)) ==
              [KR.FailureSite("slow solve", "/r/test/test_x.jl", 12),
               KR.FailureSite("any set", "/r/test/test_y.jl", 4)]
        @test isempty(KR.failure_sites(text())) && isempty(KR.failure_sites(early))
        # Every failure is covered: the run passes, and each failure is named.
        lines, green = KR.verdict(text(known, whole), rows)
        @test green
        @test lines[1] ==
              "KNOWN RED /r/test/test_x.jl:12 in \"slow solve\": #7: a tolerance (Linux)"
        @test lines[2] == "KNOWN RED /r/test/test_y.jl:4 in \"any set\": #8: other file"
        @test startswith(lines[3], "KNOWN RED only")
        # A new red behind a known one keeps the run red, and is named.
        lines, green = KR.verdict(text(known,
                                       block("fast", "Test Failed", "/r/test/test_x.jl:30")),
                                  rows)
        @test !(green)
        @test lines[2] ==
              "RED /r/test/test_x.jl:30 in \"fast\": no row of test/known_red.toml covers it"
        # An interrupted file, the `none:1` of a crashed worker, and a run with no block to read
        # are red.
        @test !(last(KR.verdict(text("Error in testset test_x:\nInterrupted\n"), rows)))
        @test !(last(KR.verdict(text(block("slow solve", "Error During Test", "none:1")),
                                rows)))
        lines, green = KR.verdict(text(), rows)
        @test !(green) && startswith(only(lines), "RED the run failed")
        # The tee writes every byte to the stream and to the buffer.
        out, buffer = IOBuffer(), IOBuffer()
        t = IOContext(KR.Tee(out, buffer), :color => true)
        print(t, "ab", 'c')
        write(t, 0x64)
        @test String(take!(out)) == "abcd" && String(take!(buffer)) == "abcd"
    end

    @testset "the parts of the suite hold each test file once (#3110)" begin
        SP = SuiteSeam.SuiteParts
        names, times = SP.test_names(), SP.suite_times()
        # The real suite, in the parts that the workflow runs and in other numbers of parts.
        for n in (1, 3, 4, 7)
            parts, loads = SP.split_suite(names, times, n)
            @test sort!(reduce(vcat, parts)) == sort(names)
            # A part is at most one file above the one with the least time.
            @test maximum(loads) - minimum(loads) <= maximum(values(times))
        end
        # Each job lists the files in an order of its own, and all of them compute one split.
        @test SP.split_suite(reverse(names), times, 4) == SP.split_suite(names, times, 4)
        # The longest file that is left goes to the part with the least time.
        t = Dict("a" => 5.0, "b" => 4.0, "c" => 3.0, "d" => 2.0)
        @test SP.split_suite(["d", "c", "b", "a"], t, 2) ==
              ([["a", "d"], ["b", "c"]], [7.0, 7.0])
        # A file with no time counts as the mean, and a time with no file is not read.
        @test SP.split_suite(["a", "c", "new"], t, 1)[2] == [12.0]
        @test SP.split_suite(["x", "y"], t, 2) == ([["x"], ["y"]], [1.0, 1.0])

        @test SP.parse_part("2-of-4") == (2, 4)
        for text in ("2", "2-of-", "0-of-4", "5-of-4", "2/4", "-1-of-4", "nothing", "")
            @test_throws ArgumentError SP.parse_part(text)
        end

        suites = [Dict(k => :() for k in ("a", "b", "c", "d", "new")) for _ in 1:2]
        lines = [SP.keep_part!(suites[k], "$k-of-2"; times = t) for k in 1:2]
        @test isempty(intersect(keys(suites[1]), keys(suites[2])))
        @test sort!([keys(suites[1])..., keys(suites[2])...]) == ["a", "b", "c", "d", "new"]
        @test all(startswith(lines[k],
                             "PART $k-of-2: $(length(suites[k])) of 5 test files")
                  for k in 1:2)
        @test count(endswith("with no time there: new"), lines) == 1
    end

    @testset "the times of the suite come from the logs of its parts (#3110)" begin
        SP = SuiteSeam.SuiteParts
        row(name, s) = "2026-12-25T01:02:03Z \e[1m$name\e[22m   (2) │   $s │  1.02 │ 3.1 │\n"
        logs = [SP.log_times("noise\n" * row("test_a", "10.40") * row("test_b", "3.00")),
                SP.log_times(row("test_a", "20.00"))]
        @test logs == [Dict("test_a" => 10.4, "test_b" => 3.0), Dict("test_a" => 20.0)]
        text = SP.render_times(logs, Dict("test_old" => 7.0, "test_gone" => 9.0),
                               ["test_old", "test_new", "test_b", "test_a"], 5)
        # The mean over the logs, the old time of a file that no log holds, and no row for a file
        # that is gone or that has no time yet.
        path = joinpath(mktempdir(), "times.toml")
        write(path, text)
        @test SP.suite_times(path) ==
              Dict("test_a" => 15.0, "test_b" => 3.0, "test_old" => 7.0)
        @test SP.suite_part_count(path) == 5
        # The committed file is what the writer gives for its own content.
        times = SP.suite_times()
        @test SP.render_times([], times, keys(times), SP.suite_part_count()) ==
              read(SP.SUITE_TIMES, String)
    end

    @testset "the monitor names the files that run (#3110)" begin
        SM = SuiteSeam.SuiteMonitor
        m = SM.Monitor()
        gate = Channel{Nothing}(0)
        slow = @async (SM.note!(m, "test_slow"); take!(gate))
        wait(@async @test SM.note!(m, "test_done") === nothing)
        @test SM.running(m) == ["test_slow"]
        @test SM.line(m; free = 3 * 2^30, total = 16 * 2^30, load = 4.25) ==
              "MONITOR free 3.0 of 16.0 GiB, load 4.2, running: test_slow"
        io = Base.BufferStream()
        timer = SM.start(m, io; interval = 0.05)
        @test startswith(readline(io), "MONITOR free ")
        close(timer)
        put!(gate, nothing)
        wait(slow)
        @test isempty(SM.running(m))
    end

    @testset "the verdict of the suite is green only when each part is known to pass (#3110)" begin
        function job(name, result; attempt = 1)
            r = result === nothing ? "null" : "\"$result\""
            return "{\"name\":\"$name\",\"conclusion\":$r,\"status\":\"in_progress\"," *
                   "\"run_attempt\":$attempt,\"html_url\":\"https://x/$attempt\"}"
        end
        function part(k, result; n = 3, kwargs...)
            return job("test (1) / Part $k-of-$n - S - push", result; kwargs...)
        end
        page(jobs...) = "{\"jobs\":[" * join(jobs, ",") * "]}"
        others = (job("test (1) / S - push", nothing),
                  job("test (1) / Coverage ratchet", "failure"),
                  job("test (2) / Part 1-of-3 - T - push", "failure"))
        green = page(part(2, "success"), others..., part(1, "success"), part(3, "success"))
        code, out, summary, calls = suite_verdict("success", green)
        @test code == 0 && calls == 1 && !occursin("::error::", out)
        @test [m[1] for m in eachmatch(r"^Part (\S+): success"m, out)] ==
              ["1-of-3", "2-of-3", "3-of-3"]
        @test count("| success |", summary) == 3 && occursin("The suite passed", summary)
        # The API cannot overrule a red result of the matrix.
        for result in ("failure", "cancelled", "skipped", "")
            @test suite_verdict(result, green)[1] == 1
        end

        # Each word but `success` is red, for each part, whatever the matrix says. A lost runner reads
        # `failure`, and a job at its limit `cancelled` or `timed_out`. A result that did
        # not reach the API is red too, after each try. A red matrix gets one try.
        words = ("failure", "cancelled", "timed_out", "neutral", "skipped", "stale",
                 nothing)
        for k in 1:3, matrix in ("success", "failure"), word in words
            jobs = page((part(i, i == k ? word : "success") for i in 1:3)...)
            code, out, summary, calls = suite_verdict(matrix, jobs)
            name = something(word, "no-result")
            @test code == 1 && occursin("::error::Part $k-of-3 of the suite: $name.", out)
            @test occursin("| [$k-of-3](https://x/1) | $name |", summary)
            @test count("| success |", summary) == 2
            @test calls == (word === nothing && matrix == "success" ? 3 : 1)
        end
        # A part with no result is named beside a red part, and beside a missing one.
        code, out, _ = suite_verdict("success", page(part(1, nothing), part(2, "failure")))
        @test code == 1 && count("::error::", out) == 3
        @test occursin("::error::Part 1-of-3 of the suite: no-result.", out)
        # The waits end long before the limit of the job.
        waits = match(r"PAUSES-([0-9 ]+)\}", read(SUITE_VERDICT, String))[1]
        flow = read(joinpath(dirname(SUITE_VERDICT), "workflows", "ReusableTest.yml"),
                    String)
        limit = match(r"\n  verdict:.*?timeout-minutes: (\d+)"s, flow)[1]
        @test sum(parse.(Int, split(waits))) < 60 * parse(Int, limit) / 2

        # In a second attempt, a part with no result can hide its failure in the first one.
        for first in ("failure", "success")
            again = page(part(1, "success"), part(2, first), part(3, "success"),
                         part(2, nothing; attempt = 2))
            code, out, _ = suite_verdict("success", again)
            @test code == 1 &&
                  occursin("::error::Part 2-of-3 of the suite: no-result.", out)
        end

        # A part that no job runs is named: the first, a middle and the last, and all but one.
        for k in 1:3
            jobs = page((part(i, "success") for i in 1:3 if i != k)...)
            code, out, summary, _ = suite_verdict("success", jobs)
            @test code == 1 &&
                  occursin("::error::Part $k-of-3 of the suite is missing", out)
            @test count("::error::", out) == 1 && occursin("| $k-of-3 | missing |", summary)
        end
        @test count("is missing", suite_verdict("success", page(part(2, "success")))[2]) ==
              2
        # A part too many, and a matrix that counts other parts than the file does.
        code, out, _ = suite_verdict("success", page((part(k, "success") for k in 1:4)...))
        @test code == 1 && occursin("::error::Part 4-of-3 is not a part of the 3", out)
        code, out, _ = suite_verdict("success",
                                     page((part(k, "success"; n = 2) for k in 1:2)...))
        @test code == 1 && occursin("Part 2-of-2 is not a part of the 3", out)
        # The file must state the number.
        for times in ("", "parts = 0\n", "parts = \"3\"\n")
            @test suite_verdict("success", green; times)[1] == 1
        end

        # A run of the failed jobs again: the last attempt of each part counts, over two pages.
        first_try = page(part(1, "success"), part(2, "failure"), part(3, "success"))
        code, out, _ = suite_verdict("success",
                                     first_try * page(part(2, "success"; attempt = 2)))
        @test code == 0 && occursin("Part 2-of-3: success  https://x/2", out)
        # One of two red parts run again: the other one is still red.
        two_red = page(part(1, "success"), part(2, "failure"), part(3, "failure"))
        @test suite_verdict("success", two_red * page(part(2, "success"; attempt = 2)))[1] ==
              1

        # No answer, an answer that is no JSON or that is cut, and an answer with no part: red after
        # each try, and each part is named.
        for answer in (nothing, "", "no json", green[1:(end - 5)], "{}", "[]", page(),
                       page(others...))
            code, out, summary, calls = suite_verdict("success", answer)
            @test code == 1 && calls == 3 && count("is missing", out) == 3
            @test occursin("::error::The API named no part", out)
            @test count("| missing |", summary) == 3 &&
                  occursin("no green verdict", summary)
        end
        # An API that answers late is green, and so is a result that arrives late.
        for late in (nothing, "no json",
                     page(part(1, "success"), part(2, "success"), part(3, nothing)))
            code, _, _, calls = suite_verdict("success", late, green)
            @test code == 0 && calls == 2
        end
        # A red part is known at once, and a cancelled run does not hold the next push.
        @test suite_verdict("failure", first_try)[4] == 1
        @test suite_verdict("cancelled", page())[4] == 1
    end

    @testset "a part with no coverage is named, and there is no verdict (#3110)" begin
        JL = JoinLcovSeam
        script = joinpath(@__DIR__, "..", ".github", "join_lcov.jl")
        dir = mktempdir()
        # `actions/download-artifact` gives each artifact a directory of its own, and one alone none.
        put(dir, "lcov-1-of-3/lcov-1-of-3.info", "")
        put(dir, "lcov-3-of-3.info", "")
        put(dir, "lcov.info", "")
        files = JL.part_files(dir)
        @test sort!(collect(keys(files))) == ["1-of-3", "3-of-3"]
        @test files["1-of-3"] == joinpath(dir, "lcov-1-of-3", "lcov-1-of-3.info")
        @test JL.missing_parts(keys(files)) == ["2-of-3"]
        @test isempty(JL.missing_parts(["2-of-2", "1-of-2"]))
        @test_throws ErrorException JL.missing_parts(["1-of-2", "2-of-3"])
        # The script stops before it needs a package, and writes no file.
        out = joinpath(dir, "joined.info")
        for (from, text) in ((dir, "No coverage from part 2-of-3"),
                             (mktempdir(), "No part of the suite gave its coverage"),
                             (joinpath(dir, "absent"), "No part of the suite gave its coverage"))
            io = IOBuffer()
            cmd = `$(Base.julia_cmd()) --startup-file=no $script $from $out`
            p = run(pipeline(ignorestatus(cmd); stdout = io, stderr = io))
            @test p.exitcode == 1 && occursin("::error::" * text, String(take!(io)))
            @test !isfile(out)
        end
    end

    @testset "run_files parses its options and its watchdog kills on time" begin
        RF = DriverSeam.RunFiles
        o = RF.parse_args(["--testset=^a b\$", "--time-depth=2", "--timeout=30",
                           "--done=/x", "test_x.jl"])
        @test o.testset == r"^a b$" && o.time_depth == 2 && o.timeout == 30.0
        @test o.done == "/x" && o.names == ["test_x.jl"]
        o = RF.parse_args(["test_x.jl"])
        @test o.testset === nothing && o.time_depth == 0 && o.timeout === nothing
        @test_throws ErrorException RF.parse_args(["--time-depth=-1", "test_x.jl"])
        @test_throws ErrorException RF.parse_args(["--timeout=0", "test_x.jl"])
        @test_throws ErrorException RF.parse_args(["--timeout=soon", "test_x.jl"])
        @test_throws ErrorException RF.parse_args(["--bogus", "test_x.jl"])
        @test_throws ErrorException RF.parse_args(["--testset=a"])
        # `--timeout` kills the process that runs the driver, so a REPL may not pass it.
        @test_throws ErrorException RF.main(["--timeout=5", "test_x.jl"])

        # The watchdog kills a stand-in for the driver and writes the verdict after the lines
        # of the files that finished.
        dir = mktempdir()
        done = joinpath(dir, "done.txt")
        target = run(`sleep 60`; wait = false)
        dog = RF.start_watchdog(0.5, "test_x.jl", ["RESULT test_a.jl pass=1"], done;
                                pid = getpid(target), out = devnull)
        wait(target)
        wait(dog)
        @test target.termsignal == 9
        @test readlines(done) ==
              ["RESULT test_a.jl pass=1", "RESULT test_x.jl timeout seconds=0.5",
               "DONE files=2 status=timeout"]
        @test !isfile(done * ".partial")
        # A file that ends in time stops its watchdog, and nothing is killed or written.
        rm(done)
        target = run(`sleep 60`; wait = false)
        dog = RF.start_watchdog(30, "test_x.jl", String[], done; pid = getpid(target),
                                out = devnull)
        RF.stop_watchdog(dog, done)
        @test process_running(target)
        @test !isfile(done) && !isfile(done * ".partial")
        kill(target)
        wait(target)
    end

    @testset "run_files takes a prefix, a case, a resume log and the CI flags" begin
        RF = DriverSeam.RunFiles
        o = RF.parse_args(["--ci", "--case=^bl_", "--resume=/r", "test_x.jl"])
        @test o.ci && o.case == "^bl_" && o.resume == "/r"
        o = RF.parse_args(["test_x.jl"])
        @test !(o.ci) && o.case === nothing && o.resume === nothing
        @test_throws Exception RF.parse_args(["--case=(", "test_x.jl"])
        # `--ci` runs the tests in a grandchild that the coverage report does not read, so the
        # two options together would report each added line as a miss (#2475).
        for args in (["--ci", "--coverage=/src", "test_x.jl"],
                     ["--coverage=/src", "--ci", "test_x.jl"])
            err = try
                RF.parse_args(args)
                nothing
            catch e
                e
            end
            @test err isa ErrorException
            @test occursin("`--ci` and `--coverage` do not run together", err.msg)
        end
        @test RF.parse_args(["--coverage=/src", "test_x.jl"]).coverage == "/src"

        dir = mktempdir()
        for f in ("test_01_a.jl", "test_01b_b.jl", "test_02_c.jl")
            write(joinpath(dir, f), "")
        end
        @test RF.resolve("test_02"; dir) == joinpath(dir, "test_02_c.jl")
        @test RF.resolve("test_01b"; dir) == joinpath(dir, "test_01b_b.jl")
        # `test_01` names two files, and a miss lists the files of its number.
        err = try
            RF.resolve("test_01"; dir)
        catch e
            e
        end
        @test occursin("Candidates: test_01_a.jl, test_01b_b.jl", err.msg)
        err = try
            RF.resolve("test_02_wrong.jl"; dir)
        catch e
            e
        end
        @test occursin("Candidates: test_02_c.jl", err.msg)

        log = joinpath(dir, "log.txt")
        write(log, "noise\nRESULT test_01_a.jl pass=1 fail=0\nTIME test_02_c.jl x 1.0\n")
        @test RF.finished_files(log) == Set(["test_01_a.jl"])
        @test isempty(RF.finished_files(joinpath(dir, "absent.txt")))
    end

    @testset "a Manifest move without a baseline refresh is named" begin
        MP = ProvenanceSeam.ManifestProvenance
        dir = mktempdir()
        write(joinpath(dir, "Manifest.toml"), """
              julia_version = "1.13.2"
              [[deps.JET]]
              version = "0.12.3"
              [[deps.JuliaSyntax]]
              version = "1.0.2"
              """)
        write(joinpath(dir, "jet_baseline.toml"),
              "[provenance]\njulia = \"1.13.2\"\njet = \"0.12.1\"\nfilter = \"x\"\n")
        write(joinpath(dir, "size_baseline.toml"),
              "[provenance]\njulia = \"1.13.2\"\njulia_syntax = \"1.0.2\"\n")
        write(joinpath(dir, "expansion_bound.toml"),
              "[provenance]\njulia = \"1.13.1\"\ncode_complexity = \"0.2.0\"\n")
        @test MP.mismatches(dir) ==
              ["code_health/expansion_bound.toml: julia is \"1.13.1\", the Manifest holds \"1.13.2\"",
               "code_health/jet_baseline.toml: jet is \"0.12.1\", the Manifest holds \"0.12.3\""]
        # The live tree is consistent.
        @test isempty(MP.mismatches())
    end

    @testset "a Julia slot is taken once, waits for a holder, and frees a dead one" begin
        JS = GateScopeSeam.CodeHealth.JuliaSlot
        dir = mktempdir()
        path = joinpath(dir, "slot-1.pid")
        @test JS.try_take(path, "first")
        @test JS.holder(path) == (getpid(), "first")
        @test !(JS.try_take(path, "second"))
        # A slot whose holder has exited is free.
        p = run(`true`; wait = false)
        gone = getpid(p)
        wait(p)
        write(path, "$gone gone\n")
        @test JS.try_take(path, "third")
        JS.release(path)
        @test !isfile(path)
        # A slot of another live process is not released by this one.
        write(path, "1 init\n")
        JS.release(path)
        @test isfile(path)

        withenv("PO_JULIA_SLOT_DIR" => dir, "PO_JULIA_SLOTS" => "1",
                "PO_JULIA_MIN_FREE_GB" => "0", "PO_JULIA_RUN_GB" => "0", "CI" => nothing,
                "PO_JULIA_SLOT_HELD" => nothing) do
            rm(path)
            @test JS.active()
            @test JS.with_slot(() -> (ENV["PO_JULIA_SLOT_HELD"], isfile(path)), "probe") ==
                  (path, true)
            @test !isfile(path) && !haskey(ENV, "PO_JULIA_SLOT_HELD")
            # Under a holder, and on CI, the lock is off.
            withenv("PO_JULIA_SLOT_HELD" => path) do
                @test !(JS.active())
                @test JS.acquire("child") === nothing
            end
            withenv("CI" => "true") do
                @test !(JS.active())
            end
            # A busy slot makes the run wait and say so.
            write(path, "1 init\n")
            io = IOBuffer()
            t = @async JS.acquire("waiter"; poll = 0.05, io)
            sleep(0.3)
            @test !istaskdone(t)
            rm(path)
            @test fetch(t) == path
            @test occursin("SLOT wait: waiter", String(take!(io)))
            JS.release(path)
        end
        @test JS.mem_available_gb() > 0
    end

    @testset "the slots follow the machine: a cap from the threads, a reserve for each holder" begin
        JS = GateScopeSeam.CodeHealth.JuliaSlot
        dir = mktempdir()
        withenv("PO_JULIA_SLOTS" => nothing) do
            @test JS.slots() == max(1, Sys.CPU_THREADS ÷ 2)
        end
        withenv("PO_JULIA_SLOTS" => "3") do
            @test JS.slots() == 3
        end
        # A process that is gone holds nothing.
        p = run(`true`; wait = false)
        gone = getpid(p)
        wait(p)
        @test JS.rss_gb(gone) == 0
        # The parent PID of a `stat` text, whose name can hold spaces and a `)`. A process that
        # stopped after the listing of `/proc` gives an empty text, which raised a `MethodError`
        # in `rss_gb` and stopped the run that waited for a slot (#2186).
        @test JS.stat_parent("123 (a b) c) S 45 6 7") == 45
        if isfile("/proc/self/stat")
            @test JS.stat_parent(read("/proc/self/stat", String)) ==
                  ccall(:getppid, Cint, ())
        end
        @test JS.stat_parent("") === nothing
        @test JS.stat_parent("123 (x) S") === nothing
        # A holder is found whatever its slot index, and a dead one is not.
        write(joinpath(dir, "slot-7.pid"), "$(getpid()) self\n")
        write(joinpath(dir, "slot-2.pid"), "$gone gone\n")
        write(joinpath(dir, "admit.lock"), "not a slot\n")
        @test JS.holders(dir) == [(getpid(), "self")]
        withenv("PO_JULIA_SLOT_DIR" => dir, "PO_JULIA_SLOTS" => "1",
                "PO_JULIA_MIN_FREE_GB" => "0") do
            # A holder that holds all it can grow to is owed nothing.
            withenv("PO_JULIA_RUN_GB" => "0") do
                @test JS.reserve_gb(dir) == 0
                path = JS.admit(dir, "fits")
                @test path == joinpath(dir, "slot-1.pid")
                JS.release(path)
            end
            if Sys.islinux()
                # This process holds memory, and the reserve is what it can still grow into.
                @test 0 < JS.rss_gb(getpid()) < 1000
                withenv("PO_JULIA_RUN_GB" => "1000") do
                    @test JS.reserve_gb(dir) ≈ 1000 - JS.rss_gb(getpid()) atol = 0.5
                    # No machine has 1000 GB free, so the run waits and takes no slot.
                    @test JS.admit(dir, "too big") === nothing
                    @test !isfile(joinpath(dir, "slot-1.pid"))
                end
            end
        end
    end

    @testset "doctest_files selects the docstrings of the named files" begin
        DF = DocFilesSeam.DoctestFiles
        dir = mktempdir()
        a = joinpath(dir, "a.jl")
        b = joinpath(dir, "sub", "b.jl")
        block = "```jldoctest\njulia> 1 + 1\n2\n```"
        put(dir, "a.jl", """
            "f of an Int.\n\n$block\n"
            f(x::Int) = x
            "S.\n\n$block\n\n$block\n"
            struct S end
            """)
        put(dir, "sub/b.jl", """
            "f of a Float64.\n\n$block\n"
            f(x::Float64) = x
            "g, with no block."
            g() = 0
            """)
        fixture = Module(:DocFixture)
        Base.include(fixture, a)
        Base.include(fixture, b)
        binding(name) = Base.Docs.Binding(fixture, name)

        # A binding documented in two files keeps the methods of the named file alone.
        scope, docstrings, blocks, files = DF.scope_module(fixture, [a])
        meta = Base.Docs.meta(scope)
        @test Set(keys(meta)) == Set([binding(:f), binding(:S)])
        @test meta[binding(:f)].order == [Tuple{Int}]
        @test (docstrings, blocks, files) == (2, 3, Set([realpath(a)]))
        # The meta of the fixture is left as it was.
        @test length(Base.Docs.meta(fixture)[binding(:f)].order) == 2

        # A directory names every file below it.
        scope, docstrings, blocks, files = DF.scope_module(fixture, [joinpath(dir, "sub")])
        @test Set(keys(Base.Docs.meta(scope))) == Set([binding(:f), binding(:g)])
        @test (docstrings, blocks, files) == (2, 1, Set([realpath(b)]))
        @test DF.in_scope(b, [joinpath(dir, "sub", "..", "sub")])
        @test !(DF.in_scope(a, [joinpath(dir, "sub")]))
        @test !(DF.in_scope(joinpath(dir, "gone.jl"), [dir]))
        # A directory whose name is a prefix of another does not reach into it.
        put(dir, "subway/c.jl", "c = 0\n")
        @test !(DF.in_scope(joinpath(dir, "subway", "c.jl"), [joinpath(dir, "sub")]))

        c = DF.parse_command(["--fix", a, a])
        @test (c.paths, c.fix, c.all) == ([a], true, false)
        c = DF.parse_command(["--all"])
        @test c.all && isempty(c.paths)
        @test_throws ErrorException DF.parse_command(["--all", a])
        for bad in (["--against"], ["--bogus"], [joinpath(dir, "gone.jl")])
            @test_throws ErrorException DF.parse_command(bad)
        end
        repo, _, _, _ = fixture_repo()
        c = DF.parse_command(["--against", "trunk"]; root = repo)
        @test c.paths == [joinpath(repo, "src/a/new.jl"), joinpath(repo, "src/a/one.jl")]

        # The setup is the text of the CI job, without its last call.
        setup = DF.workflow_setup()
        @test occursin("DocMeta.setdocmeta!(PortfolioOptimisers, :DocTestSetup", setup)
        @test occursin("set_show_nothing_fields!(true)", setup)
        @test !(occursin("doctest(PortfolioOptimisers", setup))
        @test occursin("const DOCTEST_FILTERS", setup)
        @test_throws ErrorException DF.workflow_setup("jobs: {}\n")
        @test_throws ErrorException DF.workflow_setup("- name: Run doctest\n  run: julia --project=docs -e 'x = 1'\n")
    end

    @testset "doctest_files records the stamp of a green run with no block" begin
        # The push guard asks for `doctest-files` on every change to the code. A run over files
        # that hold no block printed `status=green` and returned before it recorded the stamp,
        # so no run could satisfy the guard (R33 of #1817).
        DF = DocFilesSeam.DoctestFiles
        dir = mktempdir()
        n = joinpath(dir, "n.jl")
        put(dir, "n.jl", "\"h, with no block.\"\nh() = 0\n")
        fixture = Module(:NoBlockFixture)
        Base.include(fixture, n)
        calls = Ref(0)
        count_call() = (calls[] += 1; nothing)
        code = redirect_stdout(devnull) do
            return DF.run_doctests(DF.parse_command([n]), fixture; record = count_call)
        end
        @test code == 0 && calls[] == 1
        # A run with `--fix` records no stamp, as a run with blocks does not.
        code = redirect_stdout(devnull) do
            return DF.run_doctests(DF.parse_command(["--fix", n]), fixture;
                                   record = count_call)
        end
        @test code == 0 && calls[] == 1
    end

    @testset "sweep_check names the declarations the package censuses read" begin
        #=
        `test/test_26_docs.jl` ("every choice is catalogued") and
        `test/test_61_interfaces_section_census.jl` need the package loaded, so an agent met them
        only after the targeted test files ran. `sweep_check.jl` reads the branch's diff, and an
        added `struct`, `abstract type`, `export` or `public` names the command that runs both.
        =#
        SC = SweepCheckSeam
        diff = ["+++ b/src/a.jl", "@@ -1,0 +1,9 @@",
                "+abstract type AbstractThing <: AbstractEstimator end",
                "+@kwdef struct Thing{T} <: AbstractThing", "+mutable struct State",
                "+    @concrete struct Inner <: AbstractThing", "+export Thing, State",
                "+public AbstractThing", "-struct Removed end", " struct Context end",
                "+    x::Int", "+export Thing"]
        @test SC.declarations_in(diff) ==
              ["`abstract type AbstractThing`", "`struct Thing`", "`struct State`",
               "`struct Inner`", "an `export` line", "a `public` line"]
        # A field, a call and a comment name nothing, and nor does a file with no addition.
        @test isempty(SC.declarations_in(["+    s::Int", "+structure(x) = x",
                                          "+# struct Foo", "+exported = 1"]))
        @test isempty(SC.declarations_in(String[]))
    end
    @testset "the body of a sweep sub-issue says the file is not swept yet" begin
        #=
        `code_health/sweep_triage.jl` files a file only when its row reads `swept = false`, and its
        body said "This file is swept." for every one of them. #1717 and the plans of #1752 carried
        the false sentence. The body states the state of the row, and only the arm the map takes.
        =#
        ST = SweepTriageSeam
        for open in (true, false)
            c = ST.Candidate("src/a.jl", ST.ChildMap(9, 423, open, "Risk measures"), 3, 10,
                             1)
            body = ST.body_of(c, "abc")
            # A sweep ticket states its route of ADR 0240 when the job files it. `main` is the
            # only long-lived branch, and a batch of one child map shares a branch (#2772).
            @test startswith(body, "**Lands on:** own branch\n")
            @test startswith(ST.body_of(c, "abc"; landing = "own branch after #7"),
                             "**Lands on:** own branch after #7\n")
            @test occursin("`sweep-<map>-<name>`, and one pull request", body)
            # A defect that the sweep finds gets its own branch (#2457).
            @test occursin("A defect that you find in this file gets an issue of its own, " *
                           "with `**Lands on:** own branch`.", body)
            @test occursin("This file is not swept yet.", body)
            @test !occursin("This file is swept.", body)
            @test occursin(open ? "after that map was charted" : "after that map closed",
                           body)
            # The sixth condition of #404 names the survey of the file (#2086), which also reads
            # a returned named tuple (#2113), and points to the file that owns each rule (#2115).
            @test occursin("6. Its methods meet the wrapper standard and the rule for a " *
                           "returned named tuple, which " *
                           "`.github/instructions/julia-source-code.instructions.md` owns",
                           body)
            @test occursin("`code_health/forward_survey.jl src/a.jl` reports no candidate " *
                           "without a ruling.", body)
        end
    end
    @testset "a sweep ticket of a file that only open work has waits for that work" begin
        #=
        Twelve sub-issues named `dev` for a file that `dev` did not have. The file was on the branch
        of an open pull request, so a session that took the ticket found no file.
        =#
        ST = SweepTriageSeam
        dir = mktempdir()
        git(dir, "init", "-q", "-b", "main")
        put(dir, "src/a.jl", "a = 1\n")
        c0 = commit(dir, "c0")
        # With no remote ref there is nothing to compare with.
        @test ST.landing_of("src/new.jl", ""; root = dir) == "own branch"
        git(dir, "update-ref", "refs/remotes/origin/main", c0)
        # A file of another branch alone waits for it: `main` is where a branch starts (#2772).
        put(dir, "src/new.jl", "n = 1\n")
        c1 = commit(dir, "c1")
        git(dir, "update-ref", "refs/remotes/origin/feat-x", c1)
        @test ST.landing_of("src/a.jl", ""; root = dir) == "own branch"
        @test ST.landing_of("src/a.jl", "#7"; root = dir) == "own branch"
        @test ST.landing_of("src/new.jl", "#7"; root = dir) == "own branch after #7"
        @test ST.landing_of("src/new.jl", "feat-x"; root = dir) == "own branch after feat-x"
        @test_throws ErrorException ST.landing_of("src/new.jl", ""; root = dir)
        @test ST.parse_options(["--fetch", "--after", "#7"]).after == "#7"
        @test ST.parse_options(["--fetch", "--after", "dev-x"]).after == "dev-x"
        @test ST.parse_options(["--fetch"]).after == ""
        @test_throws ErrorException ST.parse_options(["--fetch", "--after", "after #7"])
        @test_throws ErrorException ST.parse_options(["--fetch", "--after", "research-x"])
    end
    @testset "lands_on.sh reads one route of one line, and refuses free text" begin
        #=
        The line of ADR 0240 is the one fact that the session, the sweep job and the workflow
        `Route` read, and eight spellings of `own branch` were in the tracker.
        =#
        script = joinpath(@__DIR__, "..", "code_health", "lands_on.sh")
        function lands_on(body)
            out = IOBuffer()
            cmd = pipeline(ignorestatus(`bash $script parse`); stdin = IOBuffer(body),
                           stdout = out, stderr = devnull)
            return run(cmd).exitcode, String(take!(out))
        end
        line(x) = lands_on("text\n\n**Lands on:** $x\r\n\nThe reason is here.\n")
        for (value, route, target) in
            (("own branch", "own branch", ""), ("`own branch`", "own branch", ""),
             ("own branch after `dev-a-b`", "own branch", "dev-a-b"),
             ("own branch after #12", "own branch", "#12"),
             ("own branch after fix-a", "own branch", "fix-a"),
             ("same branch #12", "same branch", "#12"),
             ("same branch fix-robust-tail-support", "same branch",
              "fix-robust-tail-support"), ("stacked on #12", "stacked on", "#12"),
             ("stacked on dev-a.b", "stacked on", "dev-a.b"),
             ("stacked on feat-a.b", "stacked on", "feat-a.b"), ("map #3", "map", "#3"),
             ("one branch map-3-a", "one branch", "map-3-a"),
             ("one branch dev-a", "one branch", "dev-a"),
             ("each ticket", "each ticket", ""), ("no code", "no code", ""))
            @test line(value) == (0, "$route\t$target\n")
        end
        # `main` is the only long-lived branch (#2772): the shared routes `dev` and `sweep` are
        # gone, a target takes a prefix that names what its branch does, and the branch of a map
        # takes `map-`.
        for value in ("", "#12", "own branch (dev-a)", "dev-a", "dev after the merge",
                      "same branch main", "same branch research-a", "stacked on main", "map",
                      "dev, then main", "dev-sweep", "sweep the file", "dev", "dev after #12",
                      "sweep", "sweep after #12", "own branch after research-a",
                      "own branch after main", "one branch feat-a", "stacked on agents/a")
            @test line(value) == (1, "")
        end
        @test lands_on("no line\n") == (3, "")
        @test first(lands_on("**Lands on:** no code\n**Lands on:** own branch\n")) == 1
    end
    @testset "lands_on.sh checks a pull request against the route of its issue" begin
        #=
        The check reads the tracker through `target_state`, so the test sources the script and
        gives the state of each target.
        =#
        script = joinpath(@__DIR__, "..", "code_health", "lands_on.sh")
        bash = """
               source "\$1"
               target_state() { case "\$1" in
                   "#1") echo "open dev-one" ;;
                   "#2") echo "merged dev-two" ;;
                   dev-gone) echo "gone dev-gone" ;;
               esac; }
               shift
               pr_agrees "\$@" 2>/dev/null
               """
        agrees(args...) = success(`bash -c $bash _ $script $(collect(args))`)
        @test agrees("9", "dev-x", "main", "own branch", "")
        @test !agrees("9", "dev-x", "dev-one", "own branch", "")
        @test !agrees("9", "dev-x", "main", "own branch", "#1")
        @test agrees("9", "dev-x", "main", "own branch", "#2")
        @test agrees("9", "dev-x", "dev-one", "stacked on", "#1")
        @test !agrees("9", "dev-x", "main", "stacked on", "#1")
        @test agrees("9", "dev-x", "main", "stacked on", "#2")
        @test !agrees("9", "dev-x", "dev-two", "stacked on", "#2")
        @test agrees("9", "dev-x", "main", "stacked on", "dev-gone")
        @test agrees("9", "dev-x", "main", "same branch", "#9")
        @test !agrees("9", "dev-x", "main", "same branch", "#1")
        @test agrees("9", "dev-x", "main", "same branch", "dev-x")
        @test !agrees("9", "dev-x", "main", "same branch", "dev-y")
        @test agrees("9", "dev-x", "main", "map", "#3")
    end
    @testset "lands_on.sh reads the pull request of a branch before the branch" begin
        #=
        A merge does not delete the branch, so the state of `dev-robust-covariance` was `open` after
        its pull request merged, and work that waited for it waited forever. A failure of `gh` was
        also read as a body with no line, which the workflow lets pass.
        =#
        script = joinpath(@__DIR__, "..", "code_health", "lands_on.sh")
        function state(pull, ref)
            bash = """
                   source "\$1"
                   gh() { case "\$2" in
                       *pulls\\?state=all*head=*dev-x) printf '%s' "$pull" ;;
                       *matching-refs/heads/dev-x) printf '%s' "$ref" ;;
                       *) return 1 ;;
                   esac; }
                   target_state dev-x
                   """
            return readchomp(`bash -c $bash _ $script`)
        end
        @test state("merged dev-x", "refs/heads/dev-x") == "merged dev-x"
        @test state("open dev-x", "refs/heads/dev-x") == "open dev-x"
        @test state("", "refs/heads/dev-x") == "open dev-x"
        @test state("", "") == "gone dev-x"
        bash = """
               source "\$1"
               gh() { [[ \$* == *title* ]] && echo a title; }
               check_issue 1 2>/dev/null
               """
        @test run(ignorestatus(`bash -c $bash _ $script`)).exitcode == 1
        # `same branch <branch>` reads the state of the branch as `stacked on <branch>` does.
        function issue(route, branch, ref)
            bash = """
                   source "\$1"
                   gh() { case "\$*" in
                       *title*) echo a title ;;
                       *body*) printf '**Lands on:** $route $branch\\n' ;;
                       *pulls\\?state=all*) ;;
                       *matching-refs*) printf '%s' "$ref" ;;
                   esac; }
                   check_issue 1 2>&1
                   """
            out = IOBuffer()
            code = run(pipeline(ignorestatus(`bash -c $bash _ $script`); stdout = out)).exitcode
            return code, String(take!(out))
        end
        for route in ("same branch", "stacked on")
            @test issue(route, "fix-a", "refs/heads/fix-a") == (0, "$route\tfix-a\n")
            code, msg = issue(route, "fix-b", "")
            @test code == 1
            @test occursin("fix-b is gone", msg)
        end
    end
    @testset "each list of branch prefixes is the list of lands_on.sh" begin
        #=
        A branch whose prefix the push filter of a workflow does not name gets no push run, and the
        condition of ADR 0220 skips the run of its pull request only when it names the prefix too.
        A list that differs leaves a pull request with no check, or with two runs (#2772).
        =#
        root = joinpath(@__DIR__, "..")
        script = read(joinpath(root, "code_health", "lands_on.sh"), String)
        prefixes = split(match(r"^readonly BRANCH_PREFIXES='(.*)'$"m, script)[1])
        @test prefixes == ["feat", "fix", "perf", "docs", "tool", "sweep", "map", "dev"]
        filters = 0
        conditions = 0
        for file in readdir(joinpath(root, ".github", "workflows"); join = true)
            text = read(file, String)
            name = basename(file)
            # A run of filter lines, `- <prefix>-*`, holds each prefix in the same order.
            for m in eachmatch(r"(?:^ +- [a-z]+-\*\n)+"m, text)
                @test [x[1] for x in eachmatch(r"- ([a-z]+)-\*", m.match)] == prefixes
                filters += 1
            end
            for line in eachsplit(text, '\n')
                occursin("startsWith(github.head_ref, '", line) || continue
                found = [x[1]
                         for x in eachmatch(r"startsWith\(github\.head_ref, '([a-z]+)-'\)",
                                            line)]
                @test found == prefixes
                conditions += 1
            end
            # The old shared branches are gone.
            @test !occursin(r"- dev\*$"m, text)
            @test !occursin("dev-sweep", text)
        end
        # Nine workflows hold a push filter, three hold a filter of the base of a pull request,
        # and eight hold the condition of ADR 0220.
        @test filters == 12
        @test conditions == 8
        @test !isfile(joinpath(root, ".github", "workflows", "SyncDev.yml"))
        # The target of `sweep_triage.jl --after` reads the same prefixes.
        ST = SweepTriageSeam
        @test occursin("(" * join(prefixes, '|') * ")-", ST.AFTER_TARGET.pattern)
    end
    @testset "a release tag runs Docs alone" begin
        #=
        A tag names a commit of `main`, which has its own run of each push workflow. The second runs
        held the machines, and the tag of the next release waited for them (#3296). A `push` with no
        filter of branches runs on each tag too, so each `push` states its branches first.
        =#
        root = joinpath(@__DIR__, "..", ".github", "workflows")
        texts = [file => read(joinpath(root, file), String) for file in readdir(root)]
        names_tag = r"^[^#\n]*\btags(-ignore)?[\"']?[ \t]*:"m
        @test [f for (f, t) in texts if occursin(names_tag, t)] == ["Docs.yml"]
        @test !any(t -> occursin(r"^on:.*\bpush\b"m, last(t)), texts)
        pushes = [f for (f, t) in texts for _ in eachmatch(r"^  push:"m, t)]
        filtered = [f for (f, t) in texts
                    for _ in eachmatch(r"^  push:\n    branches:\n"m, t)]
        @test !isempty(pushes)
        @test pushes == filtered
        # In a shared group, the next push to `main` replaces a run that still waits. The tag has its
        # own run of `Docs`, and `JOSS` builds a draft of the paper that no release reads.
        own = r"^  group: .*github\.run_id"m
        gates = [f for (f, t) in texts if f in pushes && occursin("- feat-*\n", t)]
        @test [f for (f, t) in texts if f in gates && !occursin(own, t)] ==
              ["Docs.yml", "JOSS.yml"]
    end
    @testset "lands_on.sh refuses a sweep ticket on its own branch when main has no file" begin
        #=
        A sweep sub-issue starts its branch from `main` (#2772), so `main` must have the file that
        its title names. The title of another issue can name a file that the work adds.
        =#
        script = joinpath(@__DIR__, "..", "code_health", "lands_on.sh")
        dir = mktempdir()
        git(dir, "init", "-q", "-b", "main")
        put(dir, "src/a.jl", "a = 1\n")
        git(dir, "update-ref", "refs/remotes/origin/main", commit(dir, "c0"))
        function check(title)
            bash = """
                   source "\$1"
                   issue_title=\$2
                   gh() { case "\$*" in
                       *title*) echo "\$issue_title" ;;
                       *body*) echo '**Lands on:** own branch' ;;
                   esac; }
                   check_issue 1 2>/dev/null
                   """
            cmd = Cmd(ignorestatus(`bash -c $bash _ $script $title`); dir)
            return run(pipeline(cmd; stdout = devnull)).exitcode
        end
        @test check("Sweep `src/a.jl` into child map 1: Base") == 0
        @test check("Sweep `src/new.jl` into child map 1: Base") == 1
        @test check("Add `src/new.jl`, a new prior") == 0
    end
    @testset "review_stamp.sh stamps the head that was read, and carries its patch" begin
        #=
        The patch id came from `git diff`, whose text follows the `diff.*` settings, so a session and
        a runner gave two ids to one diff. `post` stamped the head of the moment, and not the head
        that the review read. A change of the base kept the status of the old diff.
        =#
        script = abspath(joinpath(@__DIR__, "..", "code_health", "review_stamp.sh"))
        origin, dir = mktempdir(), mktempdir()
        git(origin, "init", "-q", "-b", "main")
        put(origin, "a.txt", join(1:20, '\n'))
        put(origin, "old.md", "one\ntwo\nthree\n")
        write(joinpath(origin, "b.bin"), UInt8[0, 1, 2, 0])
        commit(origin, "c0")
        git(origin, "checkout", "-q", "-b", "lower")
        put(origin, "lower.txt", "lower\n")
        commit(origin, "c1")
        git(origin, "checkout", "-q", "-b", "upper")
        put(origin, "a.txt", join([1:9; 99; 11:20], '\n'))
        git(origin, "mv", "old.md", "new.md")
        write(joinpath(origin, "b.bin"), UInt8[0, 3, 4, 0])
        head = commit(origin, "c2")
        git(origin, "update-ref", "refs/pull/9/head", head)
        git(dir, "init", "-q", "-b", "main")
        git(dir, "remote", "add", "origin", origin)
        # The stub answers from `$BASE`, `$HEAD`, `$REVIEWS` and `$SEEN`, and logs each status.
        stub = """
               source "\$1"; shift
               gh() { case "\$*" in
                   *--jq\\ .base.ref*) echo "\$BASE" ;;
                   *--jq\\ .head.sha*) echo "\$HEAD" ;;
                   *statuses/*) echo "STATUS \$4 \$8" ;;
                   *--paginate*reviews*) printf '%s\\n' "\$REVIEWS" ;;
                   *event=COMMENT*) echo "REVIEW \$6" ;;
                   *commits/*/status*) printf '%s\\n' "\$SEEN" ;;
                   *) return 1 ;;
               esac; }
               main "\$@"
               """
        function stamp(args...; base = "lower", reviews = "", seen = "", config = ())
            env = ["BASE" => base, "HEAD" => head, "REVIEWS" => reviews, "SEEN" => seen,
                   "GIT_CONFIG_COUNT" => string(length(config))]
            for (i, (k, v)) in enumerate(config)
                push!(env, "GIT_CONFIG_KEY_$(i - 1)" => k, "GIT_CONFIG_VALUE_$(i - 1)" => v)
            end
            out = IOBuffer()
            cmd = addenv(Cmd(ignorestatus(`bash -c $stub _ $script $(collect(args))`); dir),
                         env...)
            p = run(pipeline(cmd; stdout = out, stderr = devnull))
            return p.exitcode, chomp(String(take!(out)))
        end
        rc, patch = stamp("patch", "9")
        @test rc == 0 && occursin(r"^[0-9a-f]{40}$", patch)
        for config in
            ("diff.context" => "5", "diff.noprefix" => "true", "diff.renames" => "false",
             "diff.external" => "false", "color.ui" => "always", "core.abbrev" => "12")
            @test stamp("patch", "9"; config = (config,)) == (0, patch)
        end
        @test last(stamp("patch", "9"; base = "main")) != patch

        body = joinpath(mktempdir(), "review.md")
        write(body, "No defect.\n")
        rc, out = stamp("post", "9", head[1:10], "success", body)
        @test rc == 0
        @test occursin("REVIEW commit_id=$head", out)
        @test occursin("STATUS state=success description=The review of patch $(patch[1:12])",
                       out)
        @test stamp("post", "9", "0"^40, "success", body) == (1, "")
        @test first(stamp("post", "9", "success", body)) == 2

        reviews = "<!-- review-patch $patch success -->"
        seen = "success The review of patch $(patch[1:12])"
        @test !occursin("STATUS", last(stamp("carry", "9")))
        @test occursin("STATUS state=success", last(stamp("carry", "9"; reviews)))
        @test !occursin("STATUS", last(stamp("carry", "9"; reviews, seen)))
        @test !occursin("STATUS", last(stamp("carry", "9"; reviews, base = "main")))
        @test occursin("STATUS state=pending",
                       last(stamp("carry", "9"; reviews, seen, base = "main")))
        @test occursin("STATUS state=success",
                       last(stamp("carry", "9"; reviews,
                                  seen = "pending The patch changed after the review")))
    end
    @testset "a sweep title that names no current path is reported and refused" begin
        #=
        Both sweep jobs find a sweep issue by the path its title names. Forty-nine tickets named a
        file by its bare name or by a path that #1058 moved, so the check reported their files as
        unfiled and the triage filed duplicates (#1755). A colon now ends a path, and a title
        whose `.jl` token names no row fails the check and stops the triage.
        =#
        CH = GateScopeSeam.CodeHealth
        @test CH.names_path("Sweep src/a.jl: 3 units", "src/a.jl")
        @test !(CH.names_path("Sweep src/a.jl.orig", "src/a.jl"))
        paths = Set(["src/a.jl", "src/b/c.jl"])
        issues = [(1, true, "Sweep `src/a.jl` into child map 9: Risk measures"),
                  (2, true, "Sweep the pair: `src/old/c.jl` and 02_D.jl, 3 units"),
                  (3, false, "Sweep `src/gone.jl`"),
                  (4, true, "Sweep the views of src/13_Prior: 19 new units")]
        @test CH.stale_titles(issues, paths) ==
              [(2, issues[2][3], ["src/old/c.jl", "02_D.jl"])]

        SC = SweepCheckSeam
        tracker = SC.Tracker(Dict{Int, Tuple{Int, Bool, String}}(), true, issues)
        fs = SC.check_titles(tracker, paths)
        @test length(fs) == 1
        @test fs[1].level === :fail
        @test occursin("issue #2", fs[1].text)
        @test isempty(SC.check_titles(nothing, paths))
        @test isempty(SC.check_titles(tracker, union(paths, ["src/old/c.jl", "02_D.jl"])))

        ST = SweepTriageSeam
        dir = mktempdir()
        write(joinpath(dir, "existing.tsv"),
              join(("$n\t$(open ? "OPEN" : "CLOSED")\t$t" for (n, open, t) in issues),
                   "\n"))
        existing = ST.read_existing(joinpath(dir, "existing.tsv"))
        @test existing == issues
        @test ST.already_filed(existing, "src/a.jl")
        @test !(ST.already_filed(existing, "src/gone.jl"))
        rows = Dict("src/a.jl" => Dict{String, Any}("map" => 9, "swept" => false),
                    "src/b/c.jl" => Dict{String, Any}("map" => 9, "swept" => true))
        map_names = Dict("9" => "Risk measures")
        maps = Dict("9" => ST.ChildMap(9, 423, true, "Risk measures"))
        @test ST.reconcile(rows, map_names, maps, existing[[1, 3, 4]]) === nothing
        err = try
            ST.reconcile(rows, map_names, maps, existing)
        catch e
            e
        end
        @test err isa ErrorException
        @test occursin("issue #2 names `src/old/c.jl`, `02_D.jl`", err.msg)
    end
    @testset "a title that names a row of unlanded work is a note (#2261)" begin
        #=
        A branch from `main` is older than `dev`, so twelve correct issues for files of `dev`
        stopped the triage in each worktree from `main`, and the issues of three unpushed worktrees
        stopped it everywhere else. The fixture is a clone with the pushed branch `dev` and a
        second worktree that committed nothing. `src/old.jl` left `HEAD`, and `origin/stale` still
        holds its row.
        =#
        CH = GateScopeSeam.CodeHealth
        function row(paths)
            return "[file]\n" *
                   join("\"$p\" = { map = 9, units = 0, swept = false }\n" for p in paths)
        end
        manifest = "code_health/sweep_manifest.toml"
        up = mktempdir()
        git(up, "init", "-q", "-b", "main")
        put(up, "src/old.jl", "old = 1\n")
        put(up, manifest, row(["src/old.jl"]))
        commit(up, "c0")
        git(up, "branch", "stale")
        git(up, "mv", "src/old.jl", "src/a.jl")
        put(up, manifest, row(["src/a.jl"]))
        commit(up, "c1")
        git(up, "checkout", "-q", "-b", "dev")
        put(up, "src/on_dev.jl", "x = 1\n")
        put(up, manifest, row(["src/a.jl", "src/on_dev.jl"]))
        commit(up, "c2")
        git(up, "checkout", "-q", "-b", "broken", "main")
        put(up, manifest, "[file\n")
        commit(up, "c3")
        git(up, "checkout", "-q", "--orphan", "bare")
        git(up, "rm", "-q", "-rf", ".")
        put(up, "page.html", "no manifest\n")
        commit(up, "c4")
        git(up, "checkout", "-q", "main")
        root = joinpath(mktempdir(), "clone")
        git(up, "clone", "-q", up, root)
        tree = joinpath(mktempdir(), "sibling")
        git(root, "worktree", "add", "-q", tree)
        put(tree, manifest, row(["src/a.jl", "src/unpushed.jl"]))
        gone = joinpath(mktempdir(), "gone")
        git(root, "worktree", "add", "-q", gone)
        rm(gone; recursive = true)

        paths = Set(["src/a.jl"])
        issues = [(1, true, "Sweep `src/a.jl` into child map 9: Risk measures"),
                  (2, true, "Sweep `src/on_dev.jl` into child map 9: Risk measures"),
                  (3, true, "Sweep `src/unpushed.jl` into child map 9: Risk measures"),
                  (4, true, "Sweep `src/old.jl` into child map 9: Risk measures"),
                  (5, true, "Sweep `src/nowhere.jl` and unpushed.jl"),
                  (6, false, "Sweep `src/closed.jl`")]
        elsewhere = CH.rows_elsewhere(issues, paths; root)
        @test elsewhere == Dict("src/on_dev.jl" => "branch `origin/dev`",
                                "src/unpushed.jl" => "worktree `sibling`")
        @test isempty(CH.rows_elsewhere(issues[1:1], paths; root))
        # `origin/HEAD`, the branch with no manifest and the deleted worktree are not listed.
        @test Set(first.(CH.other_manifests(; root))) ==
              Set(["branch `origin/broken`", "branch `origin/dev`", "branch `origin/main`",
                   "branch `origin/stale`", "worktree `sibling`"])
        @test last(CH.other_manifests(; root = tree)) ==
              ("worktree `clone`" => Set(["src/a.jl"]))
        # A shallow clone cannot find a file that moved, and a directory is no repository.
        shallow = joinpath(mktempdir(), "shallow")
        git(up, "clone", "-q", "--depth", "1", "--no-single-branch", "file://$up", shallow)
        @test isempty(CH.rows_elsewhere(issues, paths; root = shallow))
        @test isempty(CH.rows_elsewhere(issues, paths; root = mktempdir()))

        SC = SweepCheckSeam
        tracker = SC.Tracker(Dict{Int, Tuple{Int, Bool, String}}(), true, issues)
        fs = SC.check_titles(tracker, paths, elsewhere)
        @test [f.level for f in fs] == [:fail, :fail, :note, :note]
        @test occursin("issue #4 names `src/old.jl`", fs[1].text)
        @test occursin("issue #5 names `src/nowhere.jl`, `unpushed.jl`", fs[2].text)
        @test occursin("1 row(s) of the branch `origin/dev`", fs[3].text)
        @test last(fs[3].detail) == "src/on_dev.jl"
        # A path that this history never held is the ticket of an unlanded file: a note, not a
        # failure. A path that it held moved or left, so it stays a failure (#2595).
        @test CH.held_in_history("src/old.jl"; root)
        @test !(CH.held_in_history("src/nowhere.jl"; root))
        @test !(CH.held_in_history("src/old.jl"; root = shallow))
        @test !(CH.held_in_history("src/old.jl"; root = mktempdir()))
        held = p -> CH.held_in_history(p; root)
        fs = SC.check_titles(tracker, paths, elsewhere, held)
        @test [f.level for f in fs] == [:fail, :note, :note, :note]
        @test occursin("issue #4 names `src/old.jl`", fs[1].text)
        @test occursin("1 open", fs[2].text)
        @test fs[2].detail[end] == "#5: `src/nowhere.jl`, `unpushed.jl`"
        @test CH.by_place(Dict("b.jl" => "y", "c.jl" => "x", "a.jl" => "y")) ==
              ["x" => ["c.jl"], "y" => ["a.jl", "b.jl"]]

        ST = SweepTriageSeam
        rows = Dict("src/a.jl" => Dict{String, Any}("map" => 9, "swept" => false))
        map_names = Dict("9" => "Risk measures")
        maps = Dict("9" => ST.ChildMap(9, 423, true, "Risk measures"))
        @test ST.reconcile(rows, map_names, maps, issues[1:3], elsewhere) === nothing
        @test_throws r"issue #4 names `src/old.jl`" ST.reconcile(rows, map_names, maps,
                                                                 issues, elsewhere)
    end
    @testset "the routes of a tripped gate let the design pick the route (#2060)" begin
        #=
        The message put "Lower the number" first, in order, and stated no condition. In the work
        of #2043 a session removed an argument that the siblings of the helper take, and read a
        scoped value in its place, to pass the `arg` ratchet. Each route now states when it
        applies, and the last line forbids that change. The JET message keeps the Dismissal as
        route 2 and numbers the rise 3. The other messages number the rise 2.
        =#
        CH = GateScopeSeam.CodeHealth
        for (dismissal, rise) in ((true, "3"), (false, "2"))
            msg = CH.routes(; dismissal = dismissal)
            @test !occursin("in order", msg)
            @test occursin("The design picks the route, not the number.", msg)
            @test occursin("1. Lower the number, when the lower form is also the better design.",
                           msg)
            @test occursin("$rise. Record the rise, when the higher number comes from the correct form",
                           msg)
            @test occursin("Name the rise and its reason in", msg)
            @test occursin("Never change a signature, a type bound or the home of a function only to pass a ratchet.",
                           msg)
            @test occursin("Add a Dismissal", msg) == dismissal
            @test endswith(msg, "See docs/src/contribute/3-code-health.md.")
        end
    end
    @testset "retry prints the output of the run that succeeded alone" begin
        #=
        `sweep_issues.sh apply` reads the database id of a new issue through `retry`, because the
        read can answer 404 for a short time (#1713). A failed `gh api` prints the error body to
        stdout, and `retry` printed the output of every run, so after two 404s the id read
        `{…}{…}42` and the attach failed five times. The flaky command here fails twice with a
        404 body on stdout, and a command that always fails prints a body every time.
        =#
        script = """
                 source "\$1"
                 c="\$2/count"
                 echo 0 > "\$c"
                 flaky() {
                     local n=\$(( \$(cat "\$c") + 1 ))
                     echo "\$n" > "\$c"
                     if [ "\$n" -lt 3 ]; then
                         echo '{"message":"Not Found","status":"404"}'
                         return 1
                     fi
                     echo 42
                 }
                 broken() { echo '{"message":"Not Found","status":"404"}'; return 1; }
                 id=\$(retry flaky)
                 echo "id=[\$id] runs=\$(cat "\$c")"
                 if out=\$(retry broken); then echo "broken passed"; else echo "broken=[\$out]"; fi
                 """
        dir = mktempdir()
        sweep_issues = joinpath(@__DIR__, "..", "code_health", "sweep_issues.sh")
        out = read(`bash -c $script _ $sweep_issues $dir`, String)
        @test occursin("id=[42] runs=3", out)
        @test occursin("broken=[]", out)
    end
end
