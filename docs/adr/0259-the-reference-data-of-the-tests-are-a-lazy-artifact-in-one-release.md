---
status: accepted
---

# The reference data of the tests are a lazy artifact in one release

## Context

The tests compare results with stored outputs. At v0.84.0 they were 1,403 `.csv.gz` files in
`test/assets/`, 15.1 MB of the 27.2 MB that an install of the package downloads. A user of the package
reads none of them. A session adds or changes some of them about once in nine days: 13 commits did
between 2026-09-01 and 2026-12-29.

The maintainer ruled on 2026-12-29 (#3218) that the data leave the package, and settled the upload, the
place and the three price files.

## Decision

1. **The data are one archive**, which `Pkg` downloads as a lazy artifact at the first read. The names in it
   stay flat `.csv.gz` names, so a read changes its folder alone.
2. **`test/Artifacts.toml` holds the entry.** `artifact"…"` walks up from its source file and stops at the
   first folder with a `Project.toml`, so a file in the root is not found from `test/`. `Pkg` reads at an
   install only the file beside the `Project.toml` of the package, so it does not see this one.
3. **One release holds every archive.** Its tag is `data/test`, and it is never marked as latest. The filter
   `*` of the workflows does not match a tag with a `/`, so the tag starts no workflow. A release holds
   1,000 files.
4. **Each state of the data is a new file**, `testdata-<tree hash>.tar.gz`. An old file is never deleted or
   replaced, because an old commit reads it. The hash reads the names and the bytes of the files alone, so
   each machine finds the same one.
5. **The session of the pull request uploads**, before its push, when it has push rights. The maintainer
   uploads for a pull request from a fork.
6. **A test reads through a helper.** `testdata(name)` gives a file of the archive, and `exampledata(name)`
   a file of `examples/`. Both refuse a name that has no file. `SP500`, `Factors` and `SP500_idx` were in
   both folders, byte for byte, and the copy in `examples/` stays.
7. **A script packs.** `test/pack_testdata.jl` unpacks the data into a folder that git ignores, names what
   changed, and writes the archive and the entry. `test/test_95_test_data_census.jl` refuses a data file
   under `test/`.

## Options refused

- **One release for each state of the data.** The list of the releases then mixes data with versions.
- **Plain CSV in the archive.** Each read changes its name, and the depot holds 54 MB in place of 15 MB.
- **A local folder that the helper prefers over the archive.** A test is then green on the machine and red
  on CI when nobody packed the folder.
- **The three price files in the archive too.** Fourteen test files read no other data, and a download that
  fails would stop them.

## Consequences

- An install downloads 10.6 MB, and 25.6 MB before this change, measured with `git archive` and `gzip -9`
  after the ADRs and `research/` left `main` (ADR 0240). The history keeps the old files, so a clone does
  not get smaller.
- The first test run on a machine needs the network. CI keeps the artifact in the cache of
  `julia-actions/cache`.
- CI of a pull request is red until its archive is uploaded.
- Two branches that change the data conflict in `test/Artifacts.toml`. The second one takes the entry of
  `main` and packs its edit again.
- Zenodo archives each release that the repository publishes and gives it a DOI. The webhook
  was off for the minute in which the release `data/test` was made, so the data have no DOI of their own. A
  later file of the same release sends no such event.
