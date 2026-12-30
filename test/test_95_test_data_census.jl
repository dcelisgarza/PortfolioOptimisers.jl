#=
The pack script is a program, so it is a module here. The load sits OUTSIDE the `@testset` on
purpose: `include` defines methods, and a method defined inside one top-level statement is not
visible to a call in that same statement.
=#
module TestDataCensusPack
include(joinpath(@__DIR__, "pack_testdata.jl"))
end
using Pkg: Pkg

@testset "Test data census: the reference data live in the archive (#3218)" begin
    using Test, TOML

    #=
    `.github/instructions/julia-test-writing.instructions.md` § *Test Data* owns the rule. The
    reference data of the tests were 1,403 files of `test/assets/`, 15 MB of the 27 MB that an
    install of the package downloaded. They are a lazy artifact since #3218, and this census stops
    a new file in the repository and a read that does not go through `test/testdata.jl`.

    THE FILES. Every tracked file of `test/` is Julia code or a TOML table.

    THE READS. No file of `test/` joins its own folder to `assets`. Each name that a call of
    `testdata` or `exampledata` states in full is a file of the archive or of `examples/`, so a typo
    fails here and not in the one test that reads it. A name that a test composes at run time is
    checked by the helper itself, which refuses a name that has no file.

    THE ARCHIVE. It is flat, it holds `.csv.gz` files, and none of them is a file of `examples/`. Its
    entry is lazy, and its address names the tree hash, so two versions never share an address.
    =#
    PACK = TestDataCensusPack.PackTestData
    root = normpath(joinpath(@__DIR__, ".."))
    tracked = split(read(`git -C $root ls-files test`, String), '\n'; keepempty = false)
    sources = filter(f -> endswith(f, ".jl"), readdir(@__DIR__))
    self = basename(@__FILE__)

    # The folder `assets` beside the source, on one line or on two.
    old_path = r"@__DIR__\s*,\s*\"(\./)?(test/)?assets\b"
    # A call whose one argument is a string with no interpolation.
    literal(f) = Regex("\\b$f\\(\\s*\"([^\"\$]+)\"\\s*\\)")
    names(f, text) = [String(m[1]) for m in eachmatch(literal(f), text)]

    @testset "the matchers" begin
        @test occursin(old_path, "joinpath(@__DIR__, \"./assets/SP500.csv.gz\")")
        @test occursin(old_path, "joinpath(@__DIR__,\n         \"assets\", name)")
        @test !occursin(old_path, "mkpath(joinpath(dir, \"assets\"))")
        @test names("testdata", "CSV.read(testdata(\"a.csv.gz\"), DataFrame)") ==
              ["a.csv.gz"]
        @test isempty(names("testdata", "testdata(\"\$(name)_w.csv.gz\")"))
        @test isempty(names("testdata", "exampledata(\"a.csv.gz\")"))
    end

    @testset "no data file is tracked under test/" begin
        @test filter(f -> !endswith(f, ".jl") && !endswith(f, ".toml"), tracked) == String[]
    end

    @testset "each read goes through the helpers, and each stated name has its file" begin
        old, dead, reads = String[], String[], 0
        for f in filter(!=(self), sources)
            text = read(joinpath(@__DIR__, f), String)
            occursin(old_path, text) && push!(old, f)
            for (helper, dir) in
                (("testdata", testdata()), ("exampledata", joinpath(root, "examples")))
                for name in names(helper, text)
                    reads += 1
                    # `pack_testdata.jl` and `testdata.jl` name a file in their comments alone.
                    isfile(joinpath(dir, name)) || push!(dead, "$f: $helper(\"$name\")")
                end
            end
        end
        @test old == String[]
        @test dead == String[]
        # The matcher reads the calls: an empty list of dead names proves nothing without them.
        @test reads > 100
    end

    @testset "the helpers refuse a name with no file" begin
        @test isfile(testdata("covariance.csv.gz"))
        @test isfile(exampledata("SP500.csv.gz"))
        @test_throws ArgumentError testdata("no_such_file.csv.gz")
        @test_throws ArgumentError exampledata("no_such_file.csv.gz")
        # The price files are data of the examples, and the archive holds no second copy.
        @test_throws ArgumentError testdata("SP500.csv.gz")
    end

    @testset "the archive and its entry" begin
        @test PACK.data_files(testdata()) == sort(readdir(testdata()))
        entries = TOML.parsefile(PACK.ARTIFACTS_TOML)
        @test collect(keys(entries)) == [PACK.NAME]
        entry = entries[PACK.NAME]
        @test entry["lazy"] === true
        @test basename(testdata()) == entry["git-tree-sha1"]
        @test only(entry["download"])["url"] ==
              "https://github.com/$(PACK.REPO)/releases/download/$(PACK.RELEASE)/" *
              "$(PACK.NAME)-$(entry["git-tree-sha1"]).tar.gz"
        # `Pkg` reads the `Artifacts.toml` beside `Project.toml` at an install. This one is in
        # `test/`, so an install does not see it.
        @test !isfile(joinpath(root, "Artifacts.toml"))
    end

    @testset "the pack script" begin
        # The artifacts of this testset go to a scratch folder, not to the depot.
        mktempdir() do tmp
            Pkg.Artifacts.with_artifacts_directory(joinpath(tmp, "depot")) do
                redirect_stdout(devnull) do
                    toml = joinpath(tmp, "Artifacts.toml")
                    a, b = joinpath(tmp, "a", "data"), joinpath(tmp, "b", "data")
                    foreach(mkpath, (a, b))
                    write(joinpath(a, "x.csv.gz"), "x")
                    write(joinpath(a, "y.csv.gz"), "y")
                    # The same files in another order, with another mode.
                    write(joinpath(b, "y.csv.gz"), "y")
                    write(joinpath(b, "x.csv.gz"), "x")
                    chmod(joinpath(b, "x.csv.gz"), 0o755)
                    hash = PACK.pack(a; toml)
                    other = joinpath(tmp, "b", "Artifacts.toml")
                    @test PACK.pack(b; toml = other) == hash
                    @test read(other) == read(toml)
                    asset = "testdata-$hash.tar.gz"
                    @test read(joinpath(tmp, "a", asset)) == read(joinpath(tmp, "b", asset))
                    @test only(TOML.parsefile(toml)["testdata"]["download"])["sha256"] ==
                          bytes2hex(open(PACK.sha256, joinpath(tmp, "a", asset)))

                    # Data that did not change write no archive and no entry.
                    rm(joinpath(tmp, "a", asset))
                    before = read(toml)
                    @test PACK.pack(a; toml) == hash
                    @test !isfile(joinpath(tmp, "a", asset))
                    @test read(toml) == before

                    # An edit of the unpacked data, which is a new address.
                    c = PACK.unpack(joinpath(tmp, "c", "data"); toml)
                    @test readdir(c) == ["x.csv.gz", "y.csv.gz"]
                    @test_throws ErrorException PACK.unpack(c; toml)
                    write(joinpath(c, "x.csv.gz"), "x2")
                    write(joinpath(c, "z.csv.gz"), "z")
                    rm(joinpath(c, "y.csv.gz"))
                    @test PACK.changes(a, c) ==
                          (; added = ["z.csv.gz"], changed = ["x.csv.gz"],
                           removed = ["y.csv.gz"])
                    @test PACK.pack(c; toml) != hash
                    @test read(toml) != before

                    # What the archive does not take.
                    write(joinpath(c, "SP500.csv.gz"), "p")
                    @test_throws "exampledata" PACK.pack(c; toml)
                    rm(joinpath(c, "SP500.csv.gz"))
                    write(joinpath(c, "notes.txt"), "n")
                    @test_throws "not a `.csv.gz` file" PACK.pack(c; toml)
                    @test_throws "holds no file" PACK.pack(mkpath(joinpath(tmp, "d")); toml)
                    @test_throws "usage" PACK.main(String[])
                end
            end
        end
    end
end
