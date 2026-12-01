# The group pages of the sidebar (#2375, #2463). `docs/make.jl` includes this file after
# `docs/page_metadata.jl`, whose `SITE_NAME`, `PRIVATE_API_SUFFIX` and `MIRROR_TREES` it reads.
#
# Each page of the site repeats the whole sidebar. With one entry for each API page, the sidebar
# was 94 % of a page and 45 % of a build. So the sidebar holds no long list of pages. A long list
# is one entry that links a group page, and the group page lists the pages. `docs/make.jl` hides
# each page of the list with `Documenter.hide`. Documenter shows a hidden entry only on the path to
# the page that the reader is on.
#
# - Each API tree, `docs/src/public_api/` and `docs/src/private_api/`, links its tree page. The
#   tree page lists the first level of the tree.
# - A directory of the first level of an API tree links its group page. The group page lists the
#   pages under the directory.
# - Each group of examples links its group page. The group page lists the examples of the group.
#
# In Documenter, a folded entry of the sidebar is not a link. So `docs/make.jl` folds no entry
# above the third level (`collapselevel = 3`, #2463), and each entry on the path to the page of the
# reader links its page.
#
# The build writes the pages of the API trees to `docs/src/api_groups/`, and the group page of
# `examples/<dir>/` to `docs/src/examples/<dir>.md`. Git ignores both paths (ADR 0151).

# The directory of the tree pages and of the group pages of the API, relative to `docs/src`.
const API_GROUPS = "api_groups"
# The source that a group page names in its "Edit on GitHub" link.
const GROUP_PAGES_SOURCE = "https://github.com/dcelisgarza/PortfolioOptimisers.jl/blob/main/docs/generate_group_pages.jl"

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

# Display labels for the pipeline-stage example groups (see ADR 0014). Subdirectories not
# listed here fall back to a derived title-case label.
const GROUP_LABELS = Dict("1_foundations" => "Foundations",
                          "2_moments_priors" => "Moments & Priors",
                          "3_optimisers" => "Optimisers",
                          "4_constraints_costs" => "Constraints & Costs",
                          "5_validation_tuning" => "Validation & Tuning",
                          "6_post_processing" => "Post-processing",
                          "7_putting_it_together" => "Putting It Together")

function group_label(dir)
    return get(GROUP_LABELS, dir,
               titlecase(replace(replace(dir, r"^\d+_" => ""), "_" => " ")))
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
    api_group_page(rel) -> String

The path, relative to `docs/src`, of the page that lists the directory `rel` of an API tree. For
a tree, such as `public_api`, it is the tree page. For a directory of the first level, such as
`public_api/05_Moments`, it is the group page.
"""
api_group_page(rel::AbstractString) = joinpath(API_GROUPS, rel * ".md")

"""
    example_group_page(rel) -> String

The path, relative to `docs/src`, of the group page of `rel`, a directory of examples such as
`examples/1_foundations`. The page is next to the directory.
"""
example_group_page(rel::AbstractString) = rel * ".md"

# A `@contents` block of `pages`, each a path relative to `docs/src`, for a page in `page_dir`.
# A `@contents` block with no `Pages` lists every page of the site, so an empty `pages` writes no
# block.
function contents_block!(io::IO, pages::AbstractVector, page_dir::AbstractString)
    if !isempty(pages)
        print(io, "\n```@contents\nPages = [",
              join(repr.([relpath(p, page_dir) for p in pages]), ", "),
              "]\nDepth = 1\n```\n")
    end
    return io
end

"""
    tree_page_text(side, label, pages) -> String

The text of the tree page of the API of `side`, `:public` or `:private`, with the title
`label`. `pages` is the first level of the tree: each page, and the group page of each
directory, as its path relative to `docs/src`. A `@contents` block lists them in the order of
the tree.
"""
function tree_page_text(side::Symbol, label::AbstractString, pages::AbstractVector)
    io = IOBuffer()
    print(io,
          """
          ```@meta
          Description = "$label of $SITE_NAME: the first level of the tree, one entry for each file and each directory of src/."
          EditURL = "$GROUP_PAGES_SOURCE"
          ```

          # $label

          The sidebar lists only this page for the $side API. This page lists the first
          level of the tree: a page for each file of `src/`, and a group for each directory.
          """)
    contents_block!(io, pages, dirname(api_group_page(MIRROR_TREES[side])))
    return String(take!(io))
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
          EditURL = "$GROUP_PAGES_SOURCE"
          ```

          # $title

          The sidebar lists only the first level of the $side API. This page lists
          each page of the group, one for each file of `$src`.
          """)
    group_contents!(io, pages, dirname(api_group_page(rel)), 2)
    return String(take!(io))
end

# The pages of one directory, then each subdirectory under a heading of `level`.
function group_contents!(io::IO, pages::AbstractVector, page_dir::AbstractString,
                         level::Int)
    contents_block!(io, filter(p -> p isa AbstractString, pages), page_dir)
    for p in pages
        if p isa Pair
            print(io, "\n", "#"^level, " ", p.first, "\n")
            group_contents!(io, p.second, page_dir, level + 1)
        end
    end
    return io
end

"""
    example_group_page_text(rel, label, pages) -> String

The text of the group page of `rel`, a directory of examples such as `examples/1_foundations`.
`pages` is the examples of the directory, each as its path relative to `docs/src`. A
`@contents` block lists them in the order of their files.
"""
function example_group_page_text(rel::AbstractString, label::AbstractString,
                                 pages::AbstractVector)
    io = IOBuffer()
    print(io,
          """
          ```@meta
          Description = "$label, examples of $SITE_NAME: the pages of the group, one for each example of $rel/."
          EditURL = "$GROUP_PAGES_SOURCE"
          ```

          # $label

          The sidebar lists only this page for the group. This page lists each example of
          the group, one for each file of `$rel/`.
          """)
    contents_block!(io, pages, dirname(example_group_page(rel)))
    return String(take!(io))
end

"""
    write_page(src, page, text) -> String

Write `text` to `page`, a path relative to `src`, the `docs/src` directory, and return `page`.
"""
function write_page(src::AbstractString, page::AbstractString, text::AbstractString)
    path = joinpath(src, page)
    mkpath(dirname(path))
    write(path, text)
    return page
end
