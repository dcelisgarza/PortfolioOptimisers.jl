#!/usr/bin/env julia
#
# Join the coverage of the parts of the suite into one `lcov.info` (#3110, ADR 0082).
#
#     julia .github/join_lcov.jl <directory> <output>
#
# `<directory>` holds one `lcov-<k>-of-<n>.info` for each part of `ReusableTest.yml`. Run it from the
# root of the checkout, because the records name each source file from there.
#
# `CoverageTools` counts a line in two steps. It sums the counters of the `.cov` files, and then it
# gives zero to each line of a method body in which no line has a counter, which is a method that no
# test compiled. The second step is right only for the whole suite. A part that does not compile a
# method would give zero to the lines of it that have no counter in the other parts, and the ratchet
# would read them as misses. So each part writes its counters alone, under
# `DISABLE_AMEND_COVERAGE_FROM_SRC=yes`, and this script sums them and then does the second step once.
# These are the functions that `julia-actions/julia-processcoverage` calls, so the counts are those of
# one job that runs the whole suite.
#
# A part with no file gives no verdict: its lines read as misses. The script then names the part, and
# writes nothing. A red part does give its file.

"""
    part_files(dir) -> Dict{String, String}

The path of each `lcov-<k>-of-<n>.info` under `dir`, by its part.
"""
function part_files(dir::AbstractString)
    out = Dict{String, String}()
    for (root, _, files) in walkdir(dir), f in files
        m = match(r"^lcov-(\d+-of-\d+)\.info$", f)
        if m !== nothing
            out[m[1]] = joinpath(root, f)
        end
    end
    return out
end

"""
    missing_parts(parts) -> Vector{String}

The parts that `parts` does not hold. Each name states the number of parts, so the names that are
there tell which are not. It is an error when there is none, or when two names state two numbers.
"""
function missing_parts(parts)
    totals = unique(last(split(p, "-of-")) for p in parts)
    if length(totals) != 1
        error("the parts must state one number of parts, got: $(join(sort!(collect(parts)), ", "))")
    end
    n = parse(Int, only(totals))
    return setdiff(["$k-of-$n" for k in 1:n], parts)
end

if abspath(PROGRAM_FILE) == @__FILE__
    if !(isdir(ARGS[1]))
        println("::error::No part of the suite gave its coverage, so there is no verdict.")
        exit(1)
    end
    files = part_files(ARGS[1])
    if isempty(files)
        println("::error::No part of the suite gave its coverage, so there is no verdict.")
        exit(1)
    end
    lost = missing_parts(keys(files))
    if !(isempty(lost))
        println("::error::No coverage from part $(join(lost, ", ")), so there is no verdict. Run ",
                "the failed jobs again.")
        exit(1)
    end
    # The environment of `julia-actions/julia-processcoverage`.
    using Pkg
    Pkg.activate("coveragetempenv"; shared = true)
    Pkg.add("CoverageTools")
    using CoverageTools
    joined = merge_coverage_counts((LCOV.readfile(files[p])
                                    for p in sort!(collect(keys(files))))...)
    for fc in joined
        fc.source = read(fc.filename, String)
        amend_coverage_from_src!(fc)
    end
    LCOV.writefile(ARGS[2], joined)
    println("Joined $(length(files)) parts into $(ARGS[2]).")
end
