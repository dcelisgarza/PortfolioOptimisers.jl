using PortfolioOptimisers
using Documenter, DocumenterTools, DocumenterCitations, DocumenterCodeBlocks,
      DocumenterLandingPage, Literate, StatsPlots, GraphRecipes, Handcalcs, StatsBase,
      Dates, JuMP, StatsAPI, Random, DataFrames

f = x -> !contains(string(x), r"#|^eval$|^include$")
exported_symbols = filter!(f, names(PortfolioOptimisers))
all_symbols = filter!(f, names(PortfolioOptimisers; all = true))
private_symbols = setdiff(all_symbols, exported_symbols)
public_symbols = exported_symbols[findall(x->!Base.isexported(PortfolioOptimisers, x),
                                          exported_symbols)]
for sym in [private_symbols; public_symbols]
    eval(quote
             import PortfolioOptimisers: $(sym)
         end)
end

# Keep rendered docs and @example output fully expanded (no large-struct collapsing), and
# render every field, including one that holds `nothing`, so the docs show the complete type.
PortfolioOptimisers.set_compact_show!(false)
PortfolioOptimisers.set_show_nothing_fields!(true)

# `@example` output is captured into a plain `IOBuffer`, whose `displaysize` falls back to
# `Base.displaysize()` — i.e. `ENV["LINES"]`/`ENV["COLUMNS"]`, defaulting to 24×80. PrettyTables
# v3 fits tables to that size, so every `pretty_table` call in the guide and examples silently
# loses rows and columns. Widening the environment here fixes all of them at once, with no
# call-site options to keep in sync.
ENV["LINES"] = 100_000
ENV["COLUMNS"] = 100_000

DocMeta.setdocmeta!(PortfolioOptimisers, :DocTestSetup,
                    :(using PortfolioOptimisers, StatsBase, Statistics, LinearAlgebra,
                            Dates, Distributions, StableRNGs, TimeSeries;
                    PortfolioOptimisers.set_compact_show!(false);
                    PortfolioOptimisers.set_show_nothing_fields!(true)); recursive = true)

# utility function from `docs/make.jl` of the Convex.jl repository
function pre_process_content_md(content)
    return replace(content, r"\$\$(.*?)\$\$"s => s"```math\1```",
                   r"^#note # (.*)$"m => s"""
           # !!! note
           #     \1""", r"^#warning # (.*)$"m => s"""
                       # !!! warning
                       #     \1""", r"^#tip # (.*)$"m => s"""
                            # !!! tip
                            #     \1""", r"^#info # (.*)$"m => s"""
                                 # !!! info
                                 #     \1""")
end
function pre_process_content_nb(content)
    return replace(content, r"\$\$(.*?)\$\$"s => s"```math\1```",
                   r"^#note # (.*)$"m => s"""
           # > *note*
           # > \1""", r"^#warning # (.*)$"m => s"""
                # > *warning*
                # > \1""", r"^#tip # (.*)$"m => s"""
                   # > *tip*
                   # > \1""", r"^#info # (.*)$"m => s"""
                      # > *info*
                      # > \1""")
end

fix_suffix_md(filename) = replace(filename, ".jl" => ".md")
fix_suffix_nb(filename) = replace(filename, ".jl" => ".ipynb")

# Regenerate Literate outputs against the previous commit: resolve HEAD's parent and only
# rebuild the examples/guide whose sources changed since then. A shared-code change
# (src/ext/test) can alter every example's rendered output, so it forces a full rebuild.
# If the parent can't be resolved (initial commit or a shallow CI checkout), rebuild
# everything.
const DIFF_REF = try
    strip(String(read(`git rev-parse HEAD"~"1`)))
catch
    ""
end

# Build the Documenter page list for a narrative section (user guide or examples).
# Top-level `.jl` files become flat pages (e.g. the section intro); each subdirectory
# becomes `group(label, rel, pages)`, in directory-name order, where `rel` is its path
# relative to `docs/src`. Shared data files live in the section root and are copied into the
# build root so `@example` blocks in any subdirectory resolve `../<data>` at build time
# (ADR 0014).
function generate_files(source::String, build::String, diff_flag::Bool;
                        group = (label, rel, pages) -> label => pages)
    function postprocess(cont)
        return """
               The source files can be found in [$(build)](https://github.com/dcelisgarza/PortfolioOptimisers.jl/tree/main/$(build)).
               """ * cont
    end

    src_path = joinpath(@__DIR__, source)
    build_path = joinpath(@__DIR__, "src", build)
    mkpath(build_path)

    for file in readdir(src_path)
        if !(endswith(file, ".csv") || endswith(file, ".csv.gz"))
            continue
        end
        cp(joinpath(src_path, file), joinpath(build_path, file); force = true)
    end

    # Render one Literate source: markdown into the build dir, notebook next to the source.
    # Returns the page path relative to docs/src.
    function process(jl, src_dir_abs, out_build_abs, rel_build)
        jlp = joinpath(src_dir_abs, jl)
        md_out = joinpath(out_build_abs, fix_suffix_md(jl))
        nb_out = joinpath(src_dir_abs, fix_suffix_nb(jl))
        # The selective path asks only whether the SOURCE changed since `DIFF_REF`. A
        # missing output therefore has to force a rebuild on its own: otherwise a deleted
        # (or never generated) `.md` stays missing and `makedocs` fails on the absent page,
        # and a deleted `.ipynb` is never restored.
        unchanged = diff_flag && isempty(String(read(Cmd(`git diff $DIFF_REF -- $jlp`))))
        if !unchanged || !isfile(md_out) || !isfile(nb_out)
            Literate.markdown(jlp, out_build_abs; preprocess = pre_process_content_md,
                              postprocess = postprocess, documenter = true, credit = true)
            Literate.notebook(jlp, src_dir_abs; preprocess = pre_process_content_nb,
                              documenter = true, credit = true)
        end
        return joinpath(rel_build, fix_suffix_md(jl))
    end

    code_files(dir) = sort(filter(x -> endswith(x, ".jl"), readdir(dir)))

    pages = []
    for jl in code_files(src_path)
        push!(pages, process(jl, src_path, build_path, build))
    end
    for d in sort(filter(x -> isdir(joinpath(src_path, x)), readdir(src_path)))
        group_src = joinpath(src_path, d)
        group_build = joinpath(build_path, d)
        mkpath(group_build)
        group_pages = [process(jl, group_src, group_build, joinpath(build, d))
                       for jl in code_files(group_src)]
        if isempty(group_pages)
            continue
        end
        push!(pages, group(group_label(d), joinpath(build, d), group_pages))
    end

    return pages
end

# `diff_flag == true` enables selective per-file rebuilding (see `process`); we only enable
# it when the shared code is unchanged relative to the previous commit.
diff_flag = !isempty(DIFF_REF) &&
            isempty(String(read(Cmd(`git diff $DIFF_REF -- $(joinpath(@__DIR__, "../src/")) $(joinpath(@__DIR__, "../ext/")) $(joinpath(@__DIR__, "../test/"))`))))

include(joinpath(@__DIR__, "generate_type_hierarchy.jl"))
generate_type_hierarchy()

include(joinpath(@__DIR__, "generate_capability_catalogue.jl"))
generate_capability_catalogue()

# Root-level pages are named explicitly rather than picked positionally out of
# `readdir`. The previous form took `root_pages[end]` as the references page,
# which held only while `99_references.md` happened to sort last -- dropping any
# new root page silently repointed the "References" nav entry at it.
const HOME_PAGE = "index.md"
const REFERENCES_PAGE = "99_references.md"
const CATALOGUE_PAGE = "capability_catalogue.md"
const MIGRATION_PAGE = "migration.md"
# Re-homed out of `docs/src/api/` (ADR 0128): the introduction sits above both mirror
# trees rather than inside either, so it moved to `docs/src` alongside them.
const API_INTRO_PAGE = "00_API.md"
# Re-homed out of `docs/src/api/` for the same reason (ADR 0128 § Amendment): the tree links
# each type into whichever mirror holds it, so it spans both sides and sits beside them.
const TYPE_HIERARCHY_PAGE = "TypeHierarchy.md"
for page in (HOME_PAGE, REFERENCES_PAGE, CATALOGUE_PAGE, MIGRATION_PAGE, API_INTRO_PAGE,
             TYPE_HIERARCHY_PAGE)
    if !(isfile(joinpath(@__DIR__, "src", page)))
        error("docs/make.jl: expected root page `$page` is missing.")
    else
        true
    end
end
# The site-wide `<meta name="description">`, which Documenter writes into every page that
# states no `Description` of its own (#561). It is the landing page's own line, read off
# `index.md` so the two cannot drift, and the generated search page is the one page that
# always takes it. `test/test_64_docs_page_metadata_census.jl` checks that every other page
# states its own line, so a page that carries this one has slipped the gate.
include(joinpath(@__DIR__, "page_metadata.jl"))
const SITE_DESCRIPTION = meta_description(read(joinpath(@__DIR__, "src", HOME_PAGE),
                                               String))
if isnothing(SITE_DESCRIPTION)
    error("docs/make.jl: `$HOME_PAGE` states no `Description` in its `@meta` block.")
end

# The walk of the API trees and the group pages of the sidebar (#2375, #2463). It reads
# `page_metadata.jl`.
include(joinpath(@__DIR__, "generate_group_pages.jl"))

# The sidebar holds no long list of pages (#2375). An API tree and a group of examples are
# each one entry that links a page, and that page lists the entries that the sidebar hides.
# A page is hidden with `hide`. A hidden entry with children is the 4-tuple that
# `hide(root, children)` returns, with the flag false, because `hide` takes no nested
# children. Documenter hides each entry under a hidden entry, and shows a hidden entry only on
# the path to the page that the reader is on.
hidden(page::AbstractString) = hide(page)
hidden(entry::Tuple) = (false, entry[2], entry[3], entry[4])
const DOCS_SRC = joinpath(@__DIR__, "src")
# A directory of the first level of an API tree links its group page, which lists the pages
# under it. Its tree entry hides it, and so each entry under it.
function api_group_entry(label, rel, pages)
    page = write_page(DOCS_SRC, api_group_page(rel), group_page_text(rel, label, pages))
    return (true, label, page, pages)
end
# An API tree links its tree page, which lists the first level of the tree, and hides it.
function api_tree_entry(label, side, entries)
    pages = [entry isa Tuple ? entry[3] : entry for entry in entries]
    page = write_page(DOCS_SRC, api_group_page(MIRROR_TREES[side]),
                      tree_page_text(side, label, pages))
    return (true, label, page, map(hidden, entries))
end
# A group of examples links its group page, which lists the examples of the group, and hides
# them.
function example_group_entry(label, rel, pages)
    page = write_page(DOCS_SRC, example_group_page(rel),
                      example_group_page_text(rel, label, pages))
    return (true, label, page, map(hidden, pages))
end
# A group page of a removed directory would stay in the build, so start from no group page.
rm(joinpath(DOCS_SRC, API_GROUPS); force = true, recursive = true)

examples = generate_files("../examples/", "examples/", diff_flag;
                          group = example_group_entry)
user_guide = generate_files("../user_guide/", "user_guide/", diff_flag)

# `docs/src/public_api/` and `docs/src/private_api/` replace `docs/src/api/` outright
# (ADR 0128 § Decision): the two mirrored trees walk here instead of the single
# `docs/src/api/` this build used before. Created even before a migration ticket lands the
# first page, so the walk always has a directory to read and a migration ticket only ever
# adds content, never build wiring. The walk is the same either side (ADR 0128).
mkpath(joinpath(@__DIR__, "src/public_api"))
mkpath(joinpath(@__DIR__, "src/private_api"))
public_api = api_pages(joinpath(@__DIR__, "src/public_api"), "public_api";
                       group = api_group_entry)
private_api = api_pages(joinpath(@__DIR__, "src/private_api"), "private_api";
                        group = api_group_entry)
# The mirror trees are empty until a migration ticket lands their first page (ADR 0128), so
# "Public API"/"Private API" are added only once non-empty, the same rule `api_pages` applies
# to a nested directory of its own walk.
api_trees = [api_tree_entry(label, side, entries)
             for (label, side, entries) in (("Public API", :public, public_api),
                                            ("Private API", :private, private_api))
             if !isempty(entries)]
contribute = [joinpath("contribute", file)
              for file in readdir(joinpath(@__DIR__, "src/contribute"))
              if splitext(file)[2] == ".md"]

# The changes of the next release, one page for each change, which a release folds into the
# migration guide (`docs/fold_next_release.jl`). The directory is absent after a release.
include(joinpath(@__DIR__, "fold_next_release.jl"))
next_release = [joinpath("next_release", basename(p)) for p in fragment_paths()]
migration = if isempty(next_release)
    MIGRATION_PAGE
else
    [MIGRATION_PAGE, "In the next release" => next_release]
end

# The base URL of the deployed site. `Documenter.HTML` writes it into every page's
# `<link rel="canonical">`, and `generate_sitemap` roots every sitemap entry at it.
const CANONICAL_URL = "https://dcelisgarza.github.io/PortfolioOptimisers.jl/stable"

makedocs(; modules = [PortfolioOptimisers], doctest = false,
         authors = "Daniel Celis Garza <daniel.celis.garza@gmail.com>",
         repo = "https://github.com/dcelisgarza/PortfolioOptimisers.jl/blob/{commit}{path}#{line}",
         sitename = "PortfolioOptimisers.jl",
         # Bare Documenter HTML. `DocumenterCodeBlocks` and `DocumenterLandingPage` both
         # need the stock HTML writer: the first rewrites rendered code blocks, the second
         # injects its stylesheet into `HTML.assets`. Neither sees a Markdown build.
         format = Documenter.HTML(;
                                  # Always on, so the deployed and the local build agree. A
                                  # local build therefore needs a server, not `file://`:
                                  # `using LiveServer; serve(; dir = "docs/build")`.
                                  prettyurls = true,
                                  # The base URL of the deployed site.
                                  # `generate_sitemap` roots every sitemap
                                  # entry at the same constant, so the sitemap
                                  # and the canonical tags cannot disagree.
                                  canonical = CANONICAL_URL,
                                  # The fallback description; see `SITE_DESCRIPTION`.
                                  description = SITE_DESCRIPTION,
                                  # `repo` above is a String, so Documenter cannot
                                  # derive the navbar link. Name the remote explicitly.
                                  repolink = "https://github.com/dcelisgarza/PortfolioOptimisers.jl",
                                  # Landing-page customisation. Documenter emits
                                  # this BEFORE the plugin's own stylesheet, so read
                                  # the file's header before adding an override.
                                  # `generated-pages.css` styles the two generated
                                  # pages (capability catalogue, type hierarchy),
                                  # whose markup no stock theme covers.
                                  assets = ["assets/landing-overrides.css",
                                            "assets/generated-pages.css"],
                                  edit_link = "main",
                                  # In Documenter, a folded entry is not a link. So no
                                  # entry above the third level folds, and each entry on
                                  # the path to the page of the reader links its page
                                  # (#2463). The sidebar stays short because a long list
                                  # is one entry that links its group page (#2375).
                                  collapselevel = 3,
                                  # The API pages and the capability catalogue go
                                  # far past the 200 KiB default, so the size gate is
                                  # off and only the warning survives.
                                  size_threshold = nothing,
                                  size_threshold_warn = 400 * 2^10),
         # The landing page's label is its `<title>` and its sidebar entry, so it carries
         # the words a search ranks the site on, not "Home" (#561).
         pages = [["Portfolio optimisation library in Julia" => HOME_PAGE;
                   "Capability Catalogue" => CATALOGUE_PAGE;
                   "User Guide" => user_guide;
                   "Examples" => examples;
                   "API introduction" => API_INTRO_PAGE;
                   "Type hierarchy" => TYPE_HIERARCHY_PAGE];
                  api_trees;
                  ["Contribute" => contribute;
                   "Migration guide" => migration;
                   "References" => REFERENCES_PAGE]],
         plugins = [CitationBibliography(joinpath(@__DIR__, "src", "References.bib");
                                         style = :numeric), CodeBlocks(), LandingPage()])

# The sitemap is written from the pages `makedocs` actually built, so it must run after
# `makedocs`, and before `deploydocs` copies `docs/build` into the deployed tree.
include(joinpath(@__DIR__, "generate_sitemap.jl"))
generate_sitemap(joinpath(@__DIR__, "build"), CANONICAL_URL)

# Each pull request deploys a preview under `previews/PR<number>`, and
# `.github/workflows/DocPreviewCleanup.yml` deletes it when the pull request closes.
# `versions` stays at its default: it shapes only the version selector, and Documenter
# deletes no version from `gh-pages`. The cap on the versions that `gh-pages` keeps is in
# the same workflow.
#
# `gh-pages` has more than one writer: the deploy of each ref, and the cleanup workflow. The
# concurrency group of `Docs.yml` is per ref, so it does not serialise them. A push that
# loses the race fails with `cannot lock ref`, and the deploy of v0.34.17 failed so (#2403).
# Each call of `deploydocs` clones `gh-pages` again, so a retry pushes onto the new head. A
# failed push surfaces as a `ProcessFailedException`. Any other error is not retried.
const DEPLOY_ATTEMPTS = 4
for attempt in 1:DEPLOY_ATTEMPTS
    try
        deploydocs(; repo = "github.com/dcelisgarza/PortfolioOptimisers.jl",
                   target = "build", devbranch = "main", branch = "gh-pages",
                   push_preview = true)
        break
    catch err
        if !(err isa ProcessFailedException && attempt < DEPLOY_ATTEMPTS)
            rethrow()
        end
        @warn "The push to `gh-pages` failed. Attempt $(attempt + 1) of $(DEPLOY_ATTEMPTS) follows."
        sleep(20 * attempt)
    end
end

# ---------------------------------------------------------------------------------------
# Viewing the docs locally
# ---------------------------------------------------------------------------------------
#
# 1. Build, from the repository root:
#
#        julia --project=docs docs/make.jl
#
#    The first run precompiles the docs environment. Expect about 35 minutes in total:
#    Literate executes all 62 notebooks, and Documenter then runs every `@example` block.
#    `deploydocs` is inert outside CI, so a local build never touches `gh-pages`.
#
# 2. Serve `docs/build`. `prettyurls` is always on, so every page is `<name>/index.html`
#    and a `file://` open shows nothing. A server is required. Either of these works:
#
#        julia --project=docs -e 'using LiveServer; serve(; dir = "docs/build")'
#        python3 -m http.server 8000 --directory docs/build
#
#    Then open http://localhost:8000.
#
# A rebuild is only needed for a content change. To tune CSS, such as the landing-page
# glow, edit `docs/build/assets/landing-overrides.css` and reload the page. Copy the final
# value back into `docs/src/assets/landing-overrides.css`, because the next build
# overwrites everything under `docs/build`.
#
# Selective rebuilds: `process` re-renders a page when its source changed since `HEAD~1`,
# or when its `.md` or `.ipynb` output is missing. Delete an output to force one page.
