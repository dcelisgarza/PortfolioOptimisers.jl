# The navigation of the two API trees, `docs/src/public_api/` and `docs/src/private_api/`, and
# the group pages that carry it (#2375). `docs/make.jl` includes this file after
# `docs/page_metadata.jl`, whose `SITE_NAME` and `PRIVATE_API_SUFFIX` it reads.
#
# Each page of the site repeats the whole sidebar. With one entry for each API page, the sidebar
# was 94 % of a page and 45 % of a build. So the sidebar lists only the first level of each tree.
# A page at that level stays an entry, and a directory is one entry that links its group page.
# `docs/make.jl` hides each entry below that level with `Documenter.hide`. Documenter shows a
# hidden entry only on the path to the page that the reader is on. The group page lists the
# pages of its directory, so the reader gets to each page from it.
#
# The build writes the group pages to `docs/src/api_groups/`, and git ignores them (ADR 0151).

# The directory of the group pages, relative to `docs/src`.
const API_GROUPS = "api_groups"
# The source that a group page names in its "Edit on GitHub" link.
const API_GROUPS_SOURCE = "https://github.com/dcelisgarza/PortfolioOptimisers.jl/blob/main/docs/generate_api_groups.jl"

# Display labels for the API groups whose directory name does not read as a title once its
# numeric prefix is dropped and its CamelCase is split on the lower-to-upper boundaries.
const API_GROUP_LABELS = Dict("InputData" => "Input Data",
                              "TimeSeriesRegression" => "Time-series Regression",
                              "CrossSectionalFactorModel" => "Cross-sectional Factor Model",
                              "DBHT" => "DBHT", "BlackLitterman" => "Black-Litterman",
                              "XatRisk" => "X-at-Risk", "JuMP" => "JuMP",
                              "JuMPConstraints" => "JuMP Constraints")

function api_group_label(dir)
    name = replace(dir, r"^\d+_" => "")
    return get(API_GROUP_LABELS, name, replace(name, r"(?<=[a-z])(?=[A-Z])" => " "))
end

"""
    api_pages(dir, rel; group = (label, rel, pages) -> label => pages) -> Vector{Any}

The API page tree mirrors `src/`: one page per source file at the same path, and a directory
of pages for every directory of files (ADR 0150). Files and directories share one numbering
at each level, so the listing sorted by name is the load order of `src/`. A page is its path
relative to `docs/src`. A directory is `group(label, rel, pages)`, where `rel` is its path
relative to `docs/src` and `pages` is the walk of its contents. Nothing here is positional: a
directory added under a walked root appears where its number puts it.

`group` applies to the directories of the first level alone. A deeper directory is
`label => pages`.
"""
function api_pages(dir::AbstractString, rel::AbstractString;
                   group = (label, rel, pages) -> label => pages)
    pages = Any[]
    for entry in sort(readdir(dir))
        path = joinpath(dir, entry)
        if isdir(path)
            sub = api_pages(path, joinpath(rel, entry))
            isempty(sub) ||
                push!(pages, group(api_group_label(entry), joinpath(rel, entry), sub))
        elseif endswith(entry, ".md")
            push!(pages, joinpath(rel, entry))
        end
    end
    return pages
end

"""
    group_page_text(rel, label, pages) -> String

The text of the group page of `rel`, a directory of an API tree such as `public_api/05_Moments`.
`pages` is the walk of `rel` by `api_pages`. A `@contents` block lists the pages of the
directory. Each subdirectory follows under a heading of its label, one level deeper for each
level of the tree.
"""
function group_page_text(rel::AbstractString, label::AbstractString, pages::AbstractVector)
    side, dirs = Iterators.peel(splitpath(rel))
    side = side == "private_api" ? :private : :public
    src = join(["src"; collect(dirs)], '/') * "/"
    title = side === :private ? label * PRIVATE_API_SUFFIX : label
    io = IOBuffer()
    print(io,
          """
          ```@meta
          Description = "$label, $side API of $SITE_NAME: the pages of the group, one for each file of $src."
          EditURL = "$API_GROUPS_SOURCE"
          ```

          # $title

          The sidebar lists only the first level of the $side API. This page lists
          each page of the group, one for each file of `$src`.
          """)
    group_contents!(io, pages, dirname(joinpath(API_GROUPS, rel)), 2)
    return String(take!(io))
end

# The pages of one directory, then each subdirectory under a heading of `level`. A `@contents`
# block with no `Pages` lists every page of the site, so a directory with no page of its own
# writes no block.
function group_contents!(io::IO, pages::AbstractVector, page_dir::AbstractString,
                         level::Int)
    leaves = [relpath(p, page_dir) for p in pages if p isa AbstractString]
    if !isempty(leaves)
        print(io, "\n```@contents\nPages = [", join(repr.(leaves), ", "),
              "]\nDepth = 1\n```\n")
    end
    for p in pages
        if p isa Pair
            print(io, "\n", "#"^level, " ", p.first, "\n")
            group_contents!(io, p.second, page_dir, level + 1)
        end
    end
    return io
end

"""
    write_group_page(src, rel, label, pages) -> String

Write the group page of `rel` under `joinpath(src, API_GROUPS)`, and return its path relative
to `src`, the `docs/src` directory.
"""
function write_group_page(src::AbstractString, rel::AbstractString, label::AbstractString,
                          pages::AbstractVector)
    page = joinpath(API_GROUPS, rel * ".md")
    path = joinpath(src, page)
    mkpath(dirname(path))
    write(path, group_page_text(rel, label, pages))
    return page
end
