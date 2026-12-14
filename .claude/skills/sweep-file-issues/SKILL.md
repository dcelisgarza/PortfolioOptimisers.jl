---
name: sweep-file-issues
description: "Write, wire and reopen the sweep parent and sub-issues of #404 on the GitHub tracker for a file that joined the library without conforming. Reopen the closed child map and the umbrella, open one sub-issue per file, and parent it. Use when sweep-conform reports step 3 or step 4 unmet, or when an addition already landed unswept."
---

# Filing the sweep issues

Use this when a file under `src/` or `ext/` reads `swept = false` and owes steps 3 and 4 of
`CLAUDE.md` § *Functionality you add*: reopen the child map of #404 that owns it, reopen #404, and
open one sub-issue of that map for the file. ADR 0084 is the decision.

**This skill writes to the tracker.** Read the dry run before the apply, every time.

## The three commands

```bash
# 1. Plan. It reads the tracker and writes code_health/_sweep/. It opens nothing.
julia --project=code_health code_health/sweep_triage.jl --fetch --file src/26_New.jl

# 2. Read the plan.
code_health/sweep_issues.sh apply --dry-run

# 3. Apply it.
code_health/sweep_issues.sh apply
```

A sweep ticket lands on a branch from `main`, and its line says `own branch`. A batch of the
tickets of one child map shares one branch, `sweep-<map>-<name>`, as the `land-work` skill states.
When `main` does not have the file, the first command refuses. Add `--after '#<pr>'`, or
`--after <branch>` while the branch has no pull request. The ticket then says
`own branch after <target>`, so that no session takes it before the file is there.

Drop `--file` to plan every file the weekly job would file, which is every row that reads
`swept = false` under a **closed** child map. Repeat `--file` for more than one path.

`sweep_issues.sh` refuses any repository but `dcelisgarza/PortfolioOptimisers.jl`, and
`.github/workflows/Sweep.yml` calls the same script, so a run by hand and the weekly job cannot
differ.

## When `--file` is needed, and when it is not

The weekly job's trigger is one condition: a row that reads `swept = false` **and** a child map
that is **closed**. That trigger also prevents duplicates. Run 1 reopens the map, and run 2 then
sees an open map and files nothing.

So the job cannot reach a file that joined an **open** child map. ADR 0084 names this remaining
gap, and `--file` closes it. The triage plans a path named with `--file` whatever the state of its
map. Its sub-issue body says that the map was already open, and it does not claim a reopen that
never happened.

No other condition changes. The path must have a row, and the row must read `swept = false`. The
triage skips a path that an open `sweep` issue already names, and does not file it twice. A path
with no row throws an error, and the message sends you to the census that prints the line to
paste. **Fix the row first**, in the commit that owes it.

## What the plan holds

`code_health/_sweep/` after step 1:

| File | What it is |
| --- | --- |
| `maps.tsv` | every `wayfinder:map` issue, as `number<TAB>state<TAB>title` |
| `existing.tsv` | every `sweep` issue, the same shape |
| `reopen.tsv` | the issues to reopen, one number per line, **each of them closed** |
| `plan.tsv` | one row per sub-issue, as `stem<TAB>path<TAB>parent issue` |
| `NN.title`, `NN.body` | the text of each sub-issue |
| `summary.md` | the same plan as a table |

Read `NN.body` before the apply. The triage generates every field of it from
`code_health/sweep_manifest.toml` and `code_health/coverage_baseline.toml`. A wrong number there
comes from a committed file, not from the plan.

`reopen.tsv` lists only issues the dump reported closed, because `gh issue reopen` fails on an
issue that is already open.

## When it throws

The manifest and the tracker must agree before one issue is planned, and four disagreements each
throw with no plan written:

1. A child map the manifest names has no issue titled `Child map <n>: <name>`.
2. An issue's name differs from the manifest's, so someone renamed one of the two and not the
   other.
3. A row names a map that `[map]` does not list.
4. An open `sweep` issue names a `.jl` file that has no row. Its file moved, or the title names it
   by its bare name. Retitle the issue to name the current path of every file it sweeps, then run
   the triage again. Do not file a second ticket for a file that moved. A path with a row on
   another branch of `origin`, or in another worktree of this clone, is a note and not a refusal,
   unless the history of `HEAD` held that path. If another machine pushed the branch, run
   `git fetch origin` first.

The refusal is correct. A sub-issue under a wrong parent is work that somebody must undo by hand.

## After the apply

The sub-issue closes when the file's row reads `swept = true`. Name the issue in the commit that
finishes the sweep of that file. Close it yourself when the push of that commit reaches the remote
branch:

```bash
gh issue close <number> --comment "Swept in <commit> on <branch>."
```

Do not wait for the merge into `main` (`CLAUDE.md` § *Repo etiquette*). A closing keyword in the
commit message acts only when the commit reaches `main`.

## Before it

Run the `sweep-conform` skill first. Steps 1 and 2, the manifest row and the coverage entry, are
committed files. This skill does not assume a missing row, and it does not write one.
