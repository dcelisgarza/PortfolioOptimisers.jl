#=
The docs sitemap (`docs/generate_sitemap.jl`, issue #568). Documenter writes no
`sitemap.xml` at any version, so `docs/make.jl` writes one between `makedocs` and
`deploydocs`, from the pages `makedocs` actually built.

The tests live here rather than in the docs build for the reason the capability-catalogue
tests give in `test_26_docs.jl`: a full docs build is slow and run by hand, so a defect
found only there is a defect found months late. The generator takes the build directory as
an argument precisely so it can be driven from a fixture, with no docs environment and no
build.
=#
using Test

include(joinpath(@__DIR__, "..", "docs", "generate_sitemap.jl"))

# A stand-in for `docs/build` after a `prettyurls = true` build: one page per directory
# that holds an `index.html`, the generated search page, and files that are not pages.
function make_fixture_build(dir)
    for page in
        ["", "capability_catalogue", "search", "00_API", joinpath("api", "01_Moments"),
         joinpath("examples", "1_foundations", "01_first")]
        mkpath(joinpath(dir, page))
        write(joinpath(dir, page, "index.html"), "<html></html>")
    end
    mkpath(joinpath(dir, "assets"))
    write(joinpath(dir, "assets", "logo.svg"), "<svg/>")
    write(joinpath(dir, "search_index.js"), "[]")
    write(joinpath(dir, "objects.inv"), "")
    return dir
end

@testset "Docs sitemap" begin
    base = "https://dcelisgarza.github.io/PortfolioOptimisers.jl/stable"

    @testset "URL set" begin
        mktempdir() do dir
            make_fixture_build(dir)
            urls = sitemap_page_urls(dir, base)

            # The build root is the home page, and every URL ends with a slash.
            @test urls[1] == "$base/"
            @test all(x -> startswith(x, "$base/"), urls)
            @test all(x -> endswith(x, "/"), urls)

            # Every page of the fixture is present, and only those pages.
            @test urls == ["$base/", "$base/00_API/", "$base/api/01_Moments/",
                           "$base/capability_catalogue/", "$base/examples/1_foundations/01_first/"]

            # The generated search page is excluded: its content is built in the browser.
            @test !("$base/search/" in urls)

            # A directory with no `index.html` is not a page.
            @test !any(x -> occursin("assets", x), urls)

            # The list is sorted and free of duplicates.
            @test issorted(urls)
            @test allunique(urls)

            # A trailing slash on the base changes nothing.
            @test sitemap_page_urls(dir, base * "/") == urls
        end
    end

    @testset "A new page needs no edit" begin
        mktempdir() do dir
            make_fixture_build(dir)
            before = sitemap_page_urls(dir, base)
            mkpath(joinpath(dir, "api", "99_New"))
            write(joinpath(dir, "api", "99_New", "index.html"), "<html></html>")
            after = sitemap_page_urls(dir, base)
            @test setdiff(after, before) == ["$base/api/99_New/"]
        end
    end

    @testset "XML document" begin
        urls = ["$base/", "$base/00_API/"]
        xml = sitemap_xml(urls)
        @test startswith(xml, "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n")
        @test occursin("<urlset xmlns=\"http://www.sitemaps.org/schemas/sitemap/0.9\">",
                       xml)
        @test endswith(xml, "</urlset>\n")
        @test count("<url>", xml) == length(urls)
        @test count("</url>", xml) == length(urls)
        for url in urls
            @test occursin("<loc>$url</loc>", xml)
        end
        # No `lastmod`, `changefreq` or `priority`: see the header of the generator.
        @test !occursin("lastmod", xml)
        @test !occursin("changefreq", xml)
        @test !occursin("priority", xml)
        # An empty build writes a well-formed, empty document rather than failing.
        @test sitemap_xml(String[]) ==
              "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<urlset xmlns=\"http://www.sitemaps.org/schemas/sitemap/0.9\">\n</urlset>\n"
    end

    @testset "XML escaping" begin
        @test xml_escape("a&b") == "a&amp;b"
        @test xml_escape("<a>") == "&lt;a&gt;"
        @test xml_escape("\"a\"") == "&quot;a&quot;"
        @test xml_escape("'a'") == "&apos;a&apos;"
        @test xml_escape("plain/path/") == "plain/path/"
        @test occursin("<loc>a&amp;b</loc>", sitemap_xml(["a&b"]))
    end

    @testset "Written file" begin
        mktempdir() do dir
            make_fixture_build(dir)
            out = generate_sitemap(dir, base)
            @test out == joinpath(dir, "sitemap.xml")
            @test isfile(out)
            @test read(out, String) == sitemap_xml(sitemap_page_urls(dir, base))
            # The writer only adds a file; it does not disturb the built pages.
            @test isfile(joinpath(dir, "index.html"))
            @test isfile(joinpath(dir, "search", "index.html"))
        end
    end
end

#=
The decision records and the research notes are on the branch `decisions-and-research` alone, which
follows `main`, so that `main` holds the library and its download stays small (ADR 0240, #3216). An
old habit, or a merge of that branch, would bring the folders back. The census reads the tracked
files, so a folder that git does not track does not fail it.
=#
@testset "main holds no decision record and no research note" begin
    root = joinpath(@__DIR__, "..")
    tracked = split(read(`git -C $root ls-files`, String), '\n'; keepempty = false)
    # An empty list would make the check below hold of nothing.
    @test "Project.toml" in tracked
    back = filter(p -> startswith(p, "docs/adr/") || startswith(p, "research/"), tracked)
    if !isempty(back)
        @warn "$(length(back)) file(s), $(first(back)) the first, belong on the branch `decisions-and-research`. The `land-work` skill § *A decision record* gives the steps."
    end
    @test isempty(back)
end

#=
`.github/adr_index.jl` checks the index of the ADRs on the branch `decisions-and-research`, where the
suite does not run. The suite of `main` runs it on a fixture.
=#
module AdrIndexSeam
include(joinpath(@__DIR__, "..", ".github", "adr_index.jl"))
end

@testset "The check of the ADR index names each defect" begin
    row(n, link) = "| $n | [A title]($link) | | What it settles. |\n"
    function problems(files, rows...)
        dir = mktempdir()
        foreach(f -> write(joinpath(dir, f), "# A title\n"), files)
        write(joinpath(dir, "README.md"),
              "| # | Decision | Am. | What it settles |\n| --- | --- | --- | --- |\n",
              rows...)
        return AdrIndexSeam.adr_index_problems(dir)
    end
    a, b = "0001-a-rule.md", "0002-another-rule.md"
    # A page that is not an ADR needs no row.
    @test isempty(problems([a, b, "examples-coverage.md"], row("0001", a), row("0002", b)))
    @test problems([a, b], row("0001", a)) == ["ADR 0002 has no row."]
    @test problems([a], row("0001", a), row("0002", b)) == ["The row 0002 has no ADR."]
    @test problems([a, b], row("0001", a), row("0002", "0002-old.md")) ==
          ["The row 0002 links 0002-old.md, and the ADR is $b."]
    @test problems([a, b], row("0002", b), row("0001", a)) ==
          ["The row 0001 stands after the row 0002."]
    @test problems([a], row("0001", a), row("0001", a)) == ["The number 0001 has two rows."]
    @test problems([a, "0001-b.md"], row("0001", a)) ==
          ["Two ADRs carry the number 0001: $a, 0001-b.md."]
    @test problems(["examples-coverage.md"]) == ["The index has no row."]

    script = joinpath(@__DIR__, "..", ".github", "adr_index.jl")
    dir = mktempdir()
    function code(dir)
        cmd = `$(Base.julia_cmd()) --startup-file=no $script $dir`
        return run(pipeline(ignorestatus(cmd); stdout = devnull, stderr = devnull)).exitcode
    end
    # A checkout of `main` holds no index.
    @test code(dir) == 1
    write(joinpath(dir, a), "# A title\n")
    write(joinpath(dir, "README.md"), "| 0001 | [A title]($a) | | What it settles. |\n")
    @test code(dir) == 0
end
