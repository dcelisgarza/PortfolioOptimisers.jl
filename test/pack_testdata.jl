#!/usr/bin/env julia
#=
Edit the reference data of the tests (#3218). `test/testdata.jl` states where they live.

    julia test/pack_testdata.jl unpack [folder]
    julia test/pack_testdata.jl pack [folder]

The folder is `test/_testdata` by default, which git ignores. To change the data:

 1. `unpack` copies the files of the archive into the folder, which must be new or empty.
 2. Add, replace or delete files there. `parity_store` of `test/parity_harness.jl` writes one.
 3. `pack` prints the files that are new, changed and gone, writes the archive next to the folder,
    and writes the entry of `test/Artifacts.toml`. It also puts the data in the depot of this
    machine, so the tests read them before the upload.
 4. Run the tests that read the data, and commit `test/Artifacts.toml`.
 5. Upload the archive with the command that `pack` prints, before the push. A session with push
    rights uploads for its own pull request. The maintainer uploads for a pull request from a fork.

The name of an archive holds the tree hash of its files, so a change of the data is a new file of the
release `data/test`. Never delete or replace an old one: an old commit reads it.

The hash reads the names and the bytes of the files alone, so it is the same on each run and on each
machine. A `pack` of data that did not change writes no entry. The bytes of the archive depend on the
version of `gzip`, so two cases need the entry of git:

  - The data go back to an earlier state. Its archive is in the release already, so take the entry that
    `test/Artifacts.toml` had then, and upload nothing.
  - The archive is lost before its upload. Take the entry of `main` again, and `pack`.

This file is not a test: `test/runtests.jl` discovers only `test_*.jl`.
=#
module PackTestData

using Pkg.Artifacts: artifact_hash, artifact_path, bind_artifact!, create_artifact,
                     ensure_artifact_installed
using SHA: sha256
using Tar: Tar

const REPO = "dcelisgarza/PortfolioOptimisers.jl"
const RELEASE = "data/test"
const NAME = "testdata"
const ARTIFACTS_TOML = joinpath(@__DIR__, "Artifacts.toml")
const EXAMPLES = joinpath(dirname(@__DIR__), "examples")
const FOLDER = joinpath(@__DIR__, "_testdata")

"""
    data_files(folder; examples = EXAMPLES) -> Vector{String}

The sorted names of the data files of `folder`. The archive is flat and holds `.csv.gz` files, so
another file is an error, and so is a file that `examples/` holds, because the tests read that copy.
"""
function data_files(folder::AbstractString; examples::AbstractString = EXAMPLES)
    names = sort!(readdir(folder))
    if isempty(names)
        error("`$folder` holds no file.")
    end
    for name in names
        if !(endswith(name, ".csv.gz") && isfile(joinpath(folder, name)))
            error("`$name` is not a `.csv.gz` file. The archive holds no other file and no folder.")
        elseif isfile(joinpath(examples, name))
            error("`$name` is a file of `examples/`. A test reads it with `exampledata`.")
        end
    end
    return names
end

"""
    changes(old, new) -> NamedTuple

The names of the files of the folder `new` that the folder `old` does not hold, the names of the files
whose bytes differ, and the names that only `old` holds. With `old = nothing` each file is new.
"""
function changes(old::Union{Nothing, AbstractString}, new::AbstractString)
    before = old === nothing ? String[] : readdir(old)
    after = readdir(new)
    changed = filter(intersect(after, before)) do name
        return read(joinpath(old, name)) != read(joinpath(new, name))
    end
    return (; added = setdiff(after, before), changed, removed = setdiff(before, after))
end

"""
    archive(folder, path) -> String

Write the files of `folder` to the archive `path`, and return the SHA-256 of the archive. The bytes of
the archive hold no time and no owner, so two runs of one version of `gzip` write the same archive.
"""
function archive(folder::AbstractString, path::AbstractString)
    tar = Tar.create(folder)
    try
        open(path, "w") do io
            return run(pipeline(`gzip -9 -n -c`; stdin = tar, stdout = io))
        end
    finally
        rm(tar; force = true)
    end
    return bytes2hex(open(sha256, path))
end

"""
    installed(; toml = ARTIFACTS_TOML) -> Union{Nothing, String}

The folder of the data that `toml` names, which this downloads when the depot does not have it, or
`nothing` when there is no entry.
"""
function installed(; toml::AbstractString = ARTIFACTS_TOML)
    if artifact_hash(NAME, toml) === nothing
        return nothing
    end
    return ensure_artifact_installed(NAME, toml)
end

"""
    unpack(folder; toml = ARTIFACTS_TOML) -> folder

Copy the data that `toml` names into `folder`, with files that the caller can write.
"""
function unpack(folder::AbstractString = FOLDER; toml::AbstractString = ARTIFACTS_TOML)
    if isdir(folder) && !isempty(readdir(folder))
        error("`$folder` is not empty. Delete it first, and pack it before that when it holds an edit.")
    end
    data = something(installed(; toml))
    mkpath(folder)
    for name in readdir(data)
        write(joinpath(folder, name), read(joinpath(data, name)))
    end
    println("$(length(readdir(folder))) files in $folder")
    return folder
end

"""
    pack(folder; toml = ARTIFACTS_TOML, examples = EXAMPLES) -> String

Put the files of `folder` in the depot, write the archive next to `folder` and its entry to `toml`,
and return the tree hash. When the tree hash is the one that `toml` names, write neither.
"""
function pack(folder::AbstractString = FOLDER; toml::AbstractString = ARTIFACTS_TOML,
              examples::AbstractString = EXAMPLES)
    names = data_files(folder; examples)
    old = artifact_hash(NAME, toml)
    # One mode for each file, so neither the mode of a source file nor the machine is in the hash.
    new = create_artifact() do dir
        for name in names
            write(joinpath(dir, name), read(joinpath(folder, name)))
            chmod(joinpath(dir, name), 0o644)
        end
    end
    hash = bytes2hex(new.bytes)
    if new == old
        println("The data did not change: $(length(names)) files, tree hash $hash")
        return hash
    end
    diff = changes(installed(; toml), folder)
    for (kind, list) in pairs(diff)
        println("$kind: $(length(list))")
        foreach(name -> println("  ", name), first(list, 20))
        length(list) > 20 && println("  and $(length(list) - 20) more")
    end
    asset = "$NAME-$hash.tar.gz"
    path = joinpath(dirname(abspath(folder)), asset)
    sha = archive(artifact_path(new), path)
    url = "https://github.com/$REPO/releases/download/$RELEASE/$asset"
    bind_artifact!(toml, NAME, new; download_info = [(url, sha)], lazy = true, force = true)
    println("$(length(names)) files, tree hash $hash, archive $(filesize(path)) bytes")
    println("Upload it before the push: gh release upload $RELEASE $path --repo $REPO")
    return hash
end

function main(args::Vector{String})
    if length(args) == 1 || length(args) == 2
        folder = length(args) == 2 ? args[2] : FOLDER
        if args[1] == "unpack"
            return unpack(folder)
        elseif args[1] == "pack"
            return pack(folder)
        end
    end
    return error("usage: julia test/pack_testdata.jl <unpack | pack> [folder]")
end

end # module

if @__MODULE__() === Main && abspath(PROGRAM_FILE) == @__FILE__
    PackTestData.main(ARGS)
end
