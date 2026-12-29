#=
The paths of the files that the tests read (#3218).

The reference data of the tests are not in the repository. They are one archive, a file of the
release `data/test` of this repository, and `test/Artifacts.toml` names it. The entry is lazy, so an
install of the package downloads nothing, and the first call of `testdata` downloads the archive
into the depot. `Pkg` checks the archive against the hash of the entry. `test/pack_testdata.jl`
unpacks the data for an edit, packs them again and writes the entry.

The three price files are data of the examples, so the tests read the copy in `examples/`.

`init_code` of `test/runtests.jl` includes this file before each test file. The file is here and not
in that block, because `artifact"…"` looks for `Artifacts.toml` from the folder of its source file,
and `test/run_files.jl` reads the block as text.

This file is not a test: `test/runtests.jl` discovers only `test_*.jl`.
=#
using LazyArtifacts: LazyArtifacts, @artifact_str

"""
    testdata() -> String
    testdata(name) -> String

The folder of the reference data, or the path of the file `name` in it, such as
`testdata("covariance.csv.gz")`. A name that the archive does not have is an error.
"""
testdata() = artifact"testdata"
function testdata(name::AbstractString)
    path = joinpath(testdata(), name)
    if !(isfile(path))
        throw(ArgumentError("the archive of the test data has no file `$name`. " *
                            "`test/pack_testdata.jl` states how to add one"))
    end
    return path
end

"""
    exampledata(name) -> String

The path of the data file `name` of `examples/`, such as `exampledata("SP500.csv.gz")`. A name that
the folder does not have is an error.
"""
function exampledata(name::AbstractString)
    path = joinpath(dirname(@__DIR__), "examples", name)
    if !(isfile(path))
        throw(ArgumentError("`examples/` has no file `$name`"))
    end
    return path
end
