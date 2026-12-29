---
status: accepted
---

# The code-health gate is two workflows, pinned by one committed Manifest

## Context

[ADR 0076](0076-the-code-health-pass-rule-is-a-ratchet.md) fixes the pass rule and
[ADR 0073](0073-the-code-health-baseline-is-four-toml-files.md) sites the files it reads. Neither
says what runs them. Three generated files cost two orders of magnitude apart — the complexity
measurement takes about 5 seconds, the Expansion Bound about 80 seconds, and the JET measurement
5 minutes 46 seconds at 2.4 GiB peak — and they answer to different triggers.

A baseline is a claim about an analyser. It is comparable only against a fixed one, so the versions
must be pinned. `Aqua.yml` is the precedent for a quality gate here: it `Pkg.add`s its tool in the
workflow rather than taking a test dependency, and it triggers on push to `main`, `dev*` and
`agents/*`, on pull request, and on `workflow_dispatch`.

Two facts constrain where the code lives. The pre-commit `julia-formatter` hook excludes
`^\.github/`, while `FormatCheck.yml` runs `format(".")` over the whole tree. So a `.jl` file under
`.github/` turns CI red on a commit that was clean locally. And `.gitignore` line 7 is a bare
`Manifest.toml`, so no Manifest is committed anywhere in this repository today.

## Decision

### Two workflows, split on the trigger and not on world age

`Complexity.yml` takes `Aqua.yml`'s events with **no `paths:` filter**.
[ADR 0072](0072-the-complexity-gate-measures-src-and-ext.md) makes the coverage assertion read the
whole tree, so a `src/**` filter would never fire on a new `.jl` file elsewhere — the very commit
that breaks the rule would be the commit that skips the check. It runs `complexity.jl check` and
then `expansion.jl check`, both unconditionally, for about 85 seconds.

`JET.yml` takes the same events **plus** a filter over `src/`, `ext/`, `code_health/`,
`Project.toml` and itself. JET's number cannot change unless one of those changed, and this
repository produces a great many docs-only commits, so the filter skips most six-minute runs and
misses no code change.

World age forced nothing. Two `julia` invocations are two fresh processes whether they sit in one
job or two. What forces two workflows is the asymmetry of the triggers.

Both take `FormatCheck.yml`'s concurrency idiom, which cancels a superseded pull-request run and
never cancels a push to a protected branch.

### `code_health/Manifest.toml` is the single source of truth for every version

The tools install from **`code_health/Project.toml` plus a committed `code_health/Manifest.toml`**,
instantiated with `Pkg.instantiate()`. The Manifest is what makes the pin total.

Equality `[compat]` bounds were rejected because they bind direct dependencies only. CodeComplexity
**is** a `JuliaSyntax` parser, so its definition count can shift when `JuliaSyntax` moves under it,
and no bound on CodeComplexity sees that. Ordinary caret compat was rejected because a JET patch
release would then turn CI red with no source change, and the failure would read as a regression
the author caused.

The committed Manifest needs an explicit `!code_health/Manifest.toml` negation in `.gitignore`. It
is this repository's first committed Manifest, and a visible exception is the right shape for a
deliberate one. CompatHelper never edits a Manifest, so the pin holds whichever subdirectories
`CompatHelper.main()` walks.

### The Julia version is read from the Manifest, never written in the YAML

The pin is **Julia 1.12.7**, written once as the Manifest's `julia_version` and read by both
workflows. This inverts `Aqua.yml`'s order: checkout comes **before** `setup-julia`, because the
version must be read out of the checkout.

```bash
v=$(grep '^julia_version' code_health/Manifest.toml | cut -d'"' -f2)
```

`setup-julia@latest` stays floating, per [ADR 0056](0056-the-julia-setup-action-floats-on-latest.md).

After this decision there is no version in the YAML that could float, so the item asking for a note
explaining why it must not float became arithmetic instead of prose. The real hazard is a casual
`Pkg.update()` inside `code_health/`: the Manifest advances, the pin advances with it, and the
baseline is compared against a different analyser. ADR 0073's provenance comparison catches that,
and the failure text names the fix — refresh the baseline in the **same** commit that moves
`code_health/Manifest.toml`.

### One entry script per generated file, over a shared module

```text
code_health/
  Project.toml
  Manifest.toml
  CodeHealth.jl           # shared: TOML read and write, provenance comparison, rendering
  complexity.jl           # -> complexity_baseline.toml     ~5 s
  expansion.jl            # -> expansion_bound.toml         ~80 s
  jet.jl                  # -> jet_baseline.toml            5:46
```

Each script takes one of three commands.

```bash
julia --project=code_health code_health/<tool>.jl check
julia --project=code_health code_health/<tool>.jl refresh
julia --project=code_health code_health/<tool>.jl refresh --accept-rise
```

The directory is `code_health/`, snake case after the existing `user_guide/`, and it matches the
`code-health` issue label. `.github/` was rejected on the mechanical fact above: a `.jl` file there
escapes the pre-commit hook and is then reformatted by `FormatCheck.yml`.

### `jet.jl` asserts its environment before it measures

JET 0.12.1 needs Julia 1.12 and degrades **silently**: on an unsupported version it loads
`JETEmpty.jl`, whose stubs warn on load and throw on call. So `jet.jl` asserts `JET.JET_AVAILABLE`,
and it asserts that each run's recorded load set is loaded, before it measures anything. A gate that
stops measuring without failing is worse than no gate.

### What a run prints

A trip prints **one `::error` annotation per offending file**, not only the first, plus a table in
`$GITHUB_STEP_SUMMARY`. The annotation is absent when a Declaration Macro in another file is the
cause, because the offending line is not in the file that changed. A green run publishes provenance:
the versions, the load sets, the files measured and the totals. A run that trips publishes the
Refresh Artifact, per [ADR 0075](0075-a-run-that-trips-publishes-the-refresh-artifact.md).

## Consequences

- Every version the gate depends on moves in exactly one commit, and that commit must also refresh
  the baselines or the provenance comparison fails it.
- `JET.yml` carries a `paths:` filter, so it reports as skipped on a docs-only pull request. A
  skipped **required** check blocks a pull request. Nothing is a required check in this repository
  today, and whoever configures branch protection later must handle it. `Complexity.yml` carries no
  filter and is not exposed.
- The `code_health/` scripts are formatted by `FormatCheck.yml` and by the pre-commit hook, like
  every other `.jl` file in the repository.

## Amendment (2026-09-11)

The pin is **Julia 1.13.0**. The test, docs and format workflows float on `"1"` and reached 1.13.0
on 2026-09-10, and the gate followed: `code_health/Manifest.toml` was re-resolved under 1.13.0, so
its `julia_version` now reads `1.13.0`, and every baseline's `[provenance]` records the same. JET
stays at 0.12.1, which supports Julia 1.12 and 1.13, and CodeComplexity and JuliaSyntax stay at
their recorded versions, so the analysers under the numbers did not move.

The four generated baselines were refreshed under 1.13.0 in the commit that moved the Manifest, as
this ADR requires. The coverage baseline's provenance line was moved by hand: its `julia` field
names the process that runs `coverage.jl`, not the process that produced the `lcov.info`, and no
number in it is measured locally.

`ReusableTest.yml`'s coverage job and `Sweep.yml` read the pin the same way the two gate workflows
do, so the move reaches all five workflows through the one Manifest line, and no YAML changed.

## Amendment (2026-09-27)

The pin is **Julia 1.13.1**. The juliaup `release` channel moved from 1.13.0 to 1.13.1, so every
gate run on it refused to check against provenance that named 1.13.0. `code_health/Manifest.toml` was re-resolved under 1.13.1 with `Pkg.resolve`, which kept every
package version: only `julia_version`, the stdlib jll `LibSSH2_jll` and the path version of
`PortfolioOptimisers` moved. JET stays at 0.12.1, and CodeComplexity and JuliaSyntax stay at their
recorded versions.

The size, complexity, expansion, performance and prose baselines were refreshed under 1.13.1 in the
commit that moved the Manifest, and no binding number rose. Their other rows moved only because
`dev` carried drift under the threshold. JET needed `--accept-rise` for five rows whose `reviewed`
count rose under 1.13.1's inference: `01_PosdefMatrix.jl` and `06_CalibrationRules.jl` in the
`main` run, and `20_Base_Regression.jl`, `03_GraphTraversal.jl` and `03_EntropicXatRisk.jl` in the
`plots_ext` run. The same tree is JET-green under 1.13.0 with the old Manifest, so the rises are
the analyser's, not the code's. The coverage baseline's provenance line was moved by hand, for the
reason the first amendment gives.

## Amendment (2026-10-15)

The pin is **Julia 1.13.2**. The juliaup `release` channel moved from 1.13.1 to 1.13.2 and deleted
the 1.13.1 binary, so every local gate refused to check against provenance that named 1.13.1.
`code_health/Manifest.toml` was re-resolved under 1.13.2 with `Pkg.resolve`, which kept every
package version: only `julia_version` and six stdlib jlls moved (`LibCURL_jll`, `LibGit2_jll`,
`OpenSSL_jll`, `Zlib_jll`, `nghttp2_jll`, `p7zip_jll`). JET stays at 0.12.1, and CodeComplexity and
JuliaSyntax stay at their recorded versions.

The size, complexity, expansion, performance, prose and JET baselines were refreshed under 1.13.2
in the commit that moved the Manifest, and no binding number rose, so no row needed
`--accept-rise`. JET fell in seven rows of the `main` run, among them
`16_PanelDataFrame.jl` from 4 to 0 and `02_ConditionalXatRisk.jl` from 8 to 4. The other rows moved because sessions record only their own rows, so `dev`
carried drift under the thresholds, and a refresh imports it. The coverage baseline's provenance
line was moved by hand, for the reason the first amendment gives.

## Amendment (2026-10-21)

The push trigger of both workflows is `main`, `dev*` and `agents/**`. The `build` job of each
skips on a pull request from `dev*` or `agents/**` in this repository, because the push to that
branch already runs it (#1783). The flag of a new Rationale is the job `rationale` of
`Complexity.yml`, which runs on every pull request.
[ADR 0220](0220-a-pull-request-from-a-pushed-branch-skips-the-jobs-its-push-runs.md) records the
decision and its cost.

## Amendment (2026-10-26)

The pin is **Julia 1.13.3**, and JET is **0.13.1**. The juliaup `release` channel moved from
1.13.2 to 1.13.3 and deleted the 1.13.2 binary. The maintainer also updated JET.
`code_health/Manifest.toml` took `Pkg.update("JET")` under 1.13.3, with Pkg loaded from the
default environment. Only `julia_version`, JET (0.12.3 to 0.13.1) and two stdlib jlls
(`MozillaCACerts_jll`, `PCRE2_jll`) moved. CodeComplexity and JuliaSyntax keep their versions.

The size, complexity, expansion, performance, prose and JET baselines were refreshed under 1.13.3
in the commit that moved the Manifest. That commit changes no file under `src/` or `ext/`. No
binding number of the first five rose, and three complexity rows fell. JET needed `--accept-rise`
for ten rows. Seven rose in the `main` run, among them `20_Base_Regression.jl` from 9 to 22, and
three rose in the `plots_ext` run, among them `02_DimensionReductionRegression.jl` from 1 to 27.
Eight rows fell. With no source change in the commit, every rise is the analyser's. The coverage
baseline's provenance line was moved by hand, for the reason the first amendment gives.

## Amendment (2026-10-26, #1832)

The push trigger of `JET.yml` has no `paths:` filter. The pull-request trigger keeps it. The
ruleset of `main` now requires the checks `JET - push` and `Complexity - push` on the head of a
pull request into `main`. A filter that skips the push run leaves that check pending, and the
merge waits forever. This is the case that the second item of the Consequences warned about. From
2026-10-22 to 2026-10-26, the filter skipped 4 of 117 pushes to `dev`, so the removal costs little.
The `build` job of each workflow carries the event in its name, `JET - push` or
`Complexity - push`.
[ADR 0220](0220-a-pull-request-from-a-pushed-branch-skips-the-jobs-its-push-runs.md) records the
ruleset and the names.

## Amendment (2026-11-14)

The pin is **Julia 1.13.4**. The juliaup `release` channel moved from 1.13.3 to 1.13.4, so every
gate run on it refused to check against provenance that named 1.13.3. The maintainer asked to move
the pin and to remove the 1.13.3 binary. `code_health/Manifest.toml` took `Pkg.update()` under
1.13.4, with Pkg loaded from the default environment. Only `julia_version`, five dependencies of
the package (DiffRules, FillArrays, ForwardDiff, LogExpFunctions, StaticArrays) and three stdlib
jlls (`MozillaCACerts_jll`, `OpenBLAS_jll`, `p7zip_jll`) moved. JET stays at 0.13.1, and
CodeComplexity and JuliaSyntax keep their versions.

The size, complexity, expansion, performance, prose and JET baselines were refreshed under 1.13.4
in the commit that moved the Manifest. That commit changes no file under `src/` or `ext/`. No
binding number rose, so no row needed `--accept-rise`. JET fell in four rows by 13 reports each:
`20_Base_Regression.jl` and `02_DimensionReductionRegression.jl`, in the `main` run and in the
`plots_ext` run. These are the rows that rose under 1.13.3. Forty-eight binding complexity numbers
fell, in 28 files, because `dev` carried drift under the thresholds, and a refresh imports it. The coverage
baseline's provenance line was moved by hand, for the reason the first amendment gives.

## Amendment (2026-11-17)

JET is **0.13.3**, its newest release. The maintainer asked to update JET. The Julia pin stays
at 1.13.4. `code_health/Manifest.toml` took `Pkg.update("JET"; preserve = PRESERVE_ALL)`. Only
JET moved, from 0.13.1 to 0.13.3, and the entry of the package took the version of its path
source. CodeComplexity and JuliaSyntax keep their versions.

Only the JET baseline records the version of JET, so only it was refreshed, with
`--accept-rise`, in the commit that moved the Manifest. That commit changes no file under `src/`
or `ext/`. No row moved in any run. Only the provenance lines `jet` and `commit` changed.

## Amendment (2026-12-10)

The pin is **Julia 1.13.5**. The juliaup `release` channel moved from 1.13.4 to 1.13.5, so every
gate run on it refused to check against provenance that named 1.13.4. The maintainer asked to
update every dependency. `code_health/Manifest.toml` took `Pkg.update()` under 1.13.5. Only
`julia_version`, two packages (`GR`, `Gamma`) and eleven jlls moved. JET stays at 0.13.7, and
CodeComplexity and JuliaSyntax keep their versions. No compat bound of the package, of `test/` or
of `docs/` holds back a direct dependency that another package does not hold back too.

The size, complexity, expansion, performance, prose and JET baselines were refreshed under 1.13.5
in the commit that moved the Manifest. That commit changes no file under `src/` or `ext/`. Only
the size baseline moved rows, because `dev` carried drift under the threshold. The provenance
lines of the docstring and coverage baselines were moved by hand.

## Amendment (2026-12-28)

The pin is **Julia 1.13.6**. The juliaup `release` channel moved from 1.13.5 to 1.13.6, and the
maintainer asked to update every dependency. `code_health/Manifest.toml` took `Pkg.update()` under
1.13.6. JET stays at 0.13.7, CodeComplexity at 0.2.0 and JuliaSyntax at 1.0.2. No compat bound of
the package, of `test/` or of `docs/` holds back a direct dependency that another package does not
hold back too.

The JET and expansion baselines were refreshed under 1.13.6 in the commit that moved the Manifest.
That commit changes no file under `src/` or `ext/`. No reviewed count of JET rises, one falls, and
no row of the expansion bound moves. The size, complexity and performance baselines
were measured on one tree under both versions, and no row differs between them. The commit
therefore moves only the provenance line `julia` of these three, and of the docstring, prose and
coverage baselines. The rows keep the drift that `main` carries under the threshold, so that the
commit makes no conflict with an open branch.
