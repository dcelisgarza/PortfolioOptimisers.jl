#=
The parts of the suite, one for each job of the matrix of `ReusableTest.yml` (#3110, ADR 0003).

`runtests.jl --part=2-of-4` runs the second of four parts. Each job reads the same list of test
files and the same `test/suite_times.toml`, so each job computes the same split, and together the
parts are the whole suite with each file in one part. The split gives the longest file that is left
to the part with the least time, so the longest files go to different runners.

A test file with no row in `suite_times.toml` counts as a file of the mean time, so a new file joins
a part with no edit. A row whose file is gone is not read. The rows only balance the parts, so they
can be old. To measure them again, save the log of each part of a green run and write the table:

    gh api --allow-escape-sequences repos/<owner>/<repo>/actions/jobs/<job id>/logs > part-1.log
    julia test/suite_parts.jl part-1.log part-2.log part-3.log part-4.log

This file is not a test: `test/runtests.jl` discovers only `test_*.jl`.
=#
module SuiteParts

using TOML

const SUITE_TIMES = joinpath(@__DIR__, "suite_times.toml")

"""
    suite_times(path = SUITE_TIMES) -> Dict{String, Float64}

The seconds that each test file took on a runner of CI, by the name of the file without `.jl`.
"""
function suite_times(path::AbstractString = SUITE_TIMES)
    return Dict{String, Float64}(TOML.parsefile(path)["seconds"])
end

"""
    suite_part_count(path = SUITE_TIMES) -> Int

The number of parts that CI runs.
"""
function suite_part_count(path::AbstractString = SUITE_TIMES)
    return Int(TOML.parsefile(path)["parts"])
end

"""
    parse_part(text) -> (k, n)

The part `k` and the number of parts `n` of a text such as `2-of-4`.
"""
function parse_part(text::AbstractString)
    m = match(r"^(\d+)-of-(\d+)$", text)
    if m === nothing
        throw(ArgumentError("a part has the form `2-of-4`, got `$text`"))
    end
    k, n = parse(Int, m[1]), parse(Int, m[2])
    if !(1 <= k <= n)
        throw(ArgumentError("there is no part $k of $n"))
    end
    return k, n
end

"""
    split_suite(tests, times, n) -> (parts, loads)

The names `tests` in `n` parts, and the seconds of each part. The longest name that is left goes to
the part with the least time. A name with no entry in `times` counts as the mean of the names that
have one. The order of `tests` does not change the result.
"""
function split_suite(tests, times::AbstractDict, n::Integer)
    known = [times[t] for t in sort!(collect(tests)) if haskey(times, t)]
    unknown = isempty(known) ? 1.0 : sum(known) / length(known)
    seconds(t) = get(times, t, unknown)
    parts, loads = [String[] for _ in 1:n], zeros(n)
    for t in sort!(collect(tests); by = t -> (-seconds(t), t))
        k = argmin(loads)
        push!(parts[k], t)
        loads[k] += seconds(t)
    end
    return parts, loads
end

"""
    keep_part!(testsuite, text; times = suite_times()) -> String

Remove from `testsuite` every file outside the part `text`, and return the line for the log.
"""
function keep_part!(testsuite::AbstractDict, text::AbstractString; times = suite_times())
    k, n = parse_part(text)
    total = length(testsuite)
    parts, loads = split_suite(keys(testsuite), times, n)
    mine = Set(parts[k])
    filter!(kv -> first(kv) in mine, testsuite)
    new = sort!([t for t in mine if !(haskey(times, t))])
    line = "PART $text: $(length(mine)) of $total test files, $(round(Int, loads[k] / 60)) " *
           "minutes by test/suite_times.toml, summed over its files and shared by the workers"
    return isempty(new) ? line : line * "; with no time there: $(join(new, ", "))"
end

const ANSI = r"\e\[[0-9;]*[A-Za-z]"
const RESULT_ROW = r"(test_\w+)\s+\(\d+\)\s+│\s+(\d+\.\d+)\s+│"

"""
    log_times(text) -> Dict{String, Float64}

The seconds of each test file in the table that ParallelTestRunner prints to the log of a job.
"""
function log_times(text::AbstractString)
    rows = eachmatch(RESULT_ROW, replace(text, ANSI => ""))
    return Dict{String, Float64}(m[1] => parse(Float64, m[2]) for m in rows)
end

"""
    render_times(logs, old, tests, n) -> String

The text of `suite_times.toml`: the number of parts `n`, the mean over `logs` for each name of `tests`, and the row of `old`
for a name that no log holds.
"""
function render_times(logs, old::AbstractDict, tests, n::Integer)
    io = IOBuffer()
    println(io,
            "# The seconds that each test file took on a runner of CI. `test/suite_parts.jl` reads")
    println(io,
            "# them to split the suite over the jobs of `ReusableTest.yml`, and it writes this file.")
    println(io, "#")
    println(io,
            "# `parts` is the number of parts. The matrix of `ReusableTest.yml` lists them, and")
    println(io, "# `.github/suite_verdict.sh` is red when a run does not hold each one.")
    println(io, "parts = ", n)
    println(io)
    println(io, "[seconds]")
    for t in sort!(collect(tests))
        found = [l[t] for l in logs if haskey(l, t)]
        if !(isempty(found))
            println(io, t, " = ", round(Int, sum(found) / length(found)))
        elseif haskey(old, t)
            println(io, t, " = ", round(Int, old[t]))
        end
    end
    return String(take!(io))
end

"""
    test_names(dir = @__DIR__) -> Vector{String}

The names that `runtests.jl` discovers in `dir`: every `test_*.jl`, without the extension.
"""
function test_names(dir::AbstractString = @__DIR__)
    return [first(splitext(f))
            for f in readdir(dir) if startswith(f, "test_") && endswith(f, ".jl")]
end

function main(args)
    logs = [log_times(read(f, String)) for f in args]
    if isempty(logs) || any(isempty, logs)
        error("usage: julia test/suite_parts.jl <log of a job>... Each log must hold a table of results.")
    end
    write(SUITE_TIMES, render_times(logs, suite_times(), test_names(), suite_part_count()))
    return nothing
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    SuiteParts.main(ARGS)
end
