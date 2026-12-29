#!/usr/bin/env julia
#
# Check the index of the architecture decision records (ADR 0240, #3216).
#
#     julia --startup-file=no .github/adr_index.jl [<folder>]
#
# `<folder>` is `docs/adr/` of this checkout by default. The ADRs are on the branch
# `decisions-and-research` alone, so run it in a worktree of that branch, where
# `.github/workflows/DecisionRecords.yml` runs it too. It loads no package.
#
# The index is hand-written, and the page states its own rule: "Add a row here when you add an ADR."
# ADR 0097 shipped with no row and nothing turned red, because no test read the index (the P10 review
# of PR #625). The title of a row is not checked against the heading of its ADR. Many rows shorten
# the heading on purpose, and that is the index working as intended.

"""
    adr_index_problems(dir) -> Vector{String}

One line per defect of the index `README.md` of the ADRs in `dir`: an ADR with no row, a row with no
ADR, a row whose link is not the file of its number, a number written twice, and two rows out of
order. An index with no row is a defect too, because every other check then holds of nothing.
"""
function adr_index_problems(dir::AbstractString)
    # `NNNN-slug.md`, the name every numbered ADR carries. `README.md` and `examples-coverage.md` are
    # not ADRs and match nothing. Two ADRs can carry one number, when two sessions took it.
    files = Dict{String, Vector{String}}()
    for file in readdir(dir)
        m = match(r"^(\d{4})-.+\.md$", file)
        if m !== nothing
            push!(get!(files, m[1], String[]), file)
        end
    end
    # One row of the decisions table: the number, and the target of the linked title.
    rows = Tuple{String, String}[]
    for line in eachline(joinpath(dir, "README.md"))
        m = match(r"^\| (\d{4}) \| \[.+?\]\((.+?)\) \|", line)
        if m !== nothing
            push!(rows, (m[1], m[2]))
        end
    end
    numbers = first.(rows)
    out = String[]
    if isempty(rows)
        push!(out, "The index has no row.")
    end
    for n in sort!(collect(keys(files)))
        if length(files[n]) > 1
            push!(out, "Two ADRs carry the number $n: $(join(files[n], ", ")).")
        end
        if n ∉ numbers
            push!(out, "ADR $n has no row.")
        end
    end
    for (n, link) in rows
        if !haskey(files, n)
            push!(out, "The row $n has no ADR.")
        elseif link ∉ files[n]
            # A slug changes when a decision is reworded, and the link is the only place the index
            # states the file name.
            push!(out, "The row $n links $link, and the ADR is $(join(files[n], ", ")).")
        end
    end
    for (a, b) in zip(numbers, Iterators.drop(numbers, 1))
        if a == b
            push!(out, "The number $a has two rows.")
        elseif a > b
            push!(out, "The row $b stands after the row $a.")
        end
    end
    return out
end

function main(args)
    dir = isempty(args) ? joinpath(@__DIR__, "..", "docs", "adr") : only(args)
    if !isfile(joinpath(dir, "README.md"))
        println(stderr,
                "$dir has no README.md. The ADRs are on the branch `decisions-and-research`.")
        return 1
    end
    problems = adr_index_problems(dir)
    foreach(p -> println(stderr, p), problems)
    if isempty(problems)
        println("The index and the ADRs agree.")
    end
    return isempty(problems) ? 0 : 1
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(main(ARGS))
end
