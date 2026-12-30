# Working agreements for PortfolioOptimisers.jl

A Julia portfolio-optimisation library. Estimators are configuration, Results are data, and the
domain vocabulary is normative. Search `GLOSSARY.md` for the term before you touch anything that you
cannot already name. Do not read the whole file. It holds about 316k characters.

## Orientation

- **The standing test picks every design**: the form that improves the code most by
  architecture, performance, maintenance, testability, ergonomics and Julia idiom. In the order
  of importance, the axes are correctness, architecture, performance, maintenance, testability,
  ergonomics and Julia idiom. When a small gain on a higher axis costs a large loss of code
  quality on the lower axes, weigh the two, and table the choice as a judgement. Correctness is
  never traded. Make the better change even when it breaks an interface or replaces a past
  choice, and name the break in a page of its own,
  `docs/src/next_release/<feature>.md`.
  `.github/instructions/julia-source-code.instructions.md`
  § *A design is chosen by the standing test* owns the rule.
- **`CODING_STANDARDS.md` is the map.** It routes a subject, such as a docstring, an `export`, a
  constructor or a test, to the file that owns the rule and to the check that fails when the rule
  breaks. It carries no rules of its own. `/improve-standards` audits it.
- **`GLOSSARY.md` defines the domain language.** When you introduce or rename a concept, update it
  in the same change.
- **The decision records and the research notes are on the branch `decisions-and-research`**, in
  `docs/adr/` and `research/`. `main` holds neither folder (ADR 0240). The branch follows `main`.
  Read `ADR NNNN` with `git show "origin/decisions-and-research:docs/adr/<file>"`, and search with
  `git grep <words> origin/decisions-and-research -- docs/adr`. `docs/adr/README.md` there is the
  index, and it states when an ADR is amended and when it is rewritten in place. A skill that
  reads or writes an ADR, such as `domain-modeling`, does so on that branch: the `land-work` skill
  § *A decision record* gives the steps.
- **`src/CLAUDE.md` lists the design rules for library code**, one line each, with a link to the
  section that owns each rule. Read it, and the sections it links, before you change or plan a
  change to a file under `src/` or `ext/`.

## Parallel sessions

- **Land the work by the route that its issue states** (ADR 0240). Each issue holds one
  `**Lands on:**` line. Write it in each issue that you file, and in an issue that you take and that
  has none, before your first edit. The first true row picks the value, unless the maintainer names
  one.

  | | True when | `**Lands on:**` |
  | --- | --- | --- |
  | A | A decision, a measurement or a research ticket that lands nothing | `no code` |
  | B | Not a sweep sub-issue, not an issue that a sweep ticket or the review of a sweep branch found, and the review of an open pull request or the work on it found the issue, or that pull request is wrong or incomplete without the work, makes the defect, makes it worse or makes it reachable, or adds or changes what the work edits | `same branch #<pr>` |
  | C | The work needs code that only an open pull request has, it is a review of its own, and it starts now | `stacked on #<pr>` |
  | D | As row C, but the work can wait for the merge | `own branch after #<pr>` |
  | E | A ticket of a map whose tickets make sense on `main` only together | `map #<map>` |
  | F | Anything else that lands: a feature, a fix, a performance change, a docs change, a sweep sub-issue of #404, or an issue that a sweep ticket or the review of a merged pull request found | `own branch` |

  Write the name of the branch in place of `#<pr>` while that branch has no pull request. The value
  ends the line, and the reason goes below it. A map issue holds `one branch map-<map>-<name>` or
  `each ticket`. `bash code_health/lands_on.sh issue <number>` checks the line.
- **`main` is the only long-lived branch** (GitHub Flow, ADR 0240). Each issue, or each group of
  related issues, gets a short branch from `main` and one pull request. A release is a tag on
  `main`. The one exception is `decisions-and-research`, which takes each change of `main` and never
  merges into it.
- **One session can fix several issues whose files are related, on one branch**, when the fixes
  read better together. Issues that say `own branch` then share one pull request, which closes
  each of them. Two sessions on one branch work one after the other. A batch of the sweep tickets
  of one child map shares one branch and one pull request, so that the batch is one review.
- **Load the `land-work` skill before the first edit of work that lands**, and before you open,
  stack or review a pull request. It holds the branch, the base and the push of each route.
- **Never merge a pull request into `main`, and never turn on auto-merge.** Open it, and stop. The
  maintainer merges it after a review. The one exception is the session of a merge queue to which
  the maintainer gives the authority to merge, in words, in that session. Load the `merge-queue`
  skill when the maintainer hands you a queue.
- **Name a branch for its feature, with a prefix that says what the branch does**, for example
  `feat-concentration-limit`:

  | Prefix | The branch holds |
  | --- | --- |
  | `feat-` | a feature, or an ergonomics change |
  | `fix-` | the fix of a defect |
  | `perf-` | a performance change |
  | `docs-` | a change of the docs alone |
  | `tool-` | a change of CI, `code_health/`, a skill, `CLAUDE.md` or the landing rules |
  | `sweep-<map>-` | a batch of the sweep tickets of the child map `<map>` |
  | `map-<map>-` | the branch of a map |
  | `research-` | research alone, which runs no CI and does not merge |

  `BRANCH_PREFIXES` in `code_health/lands_on.sh` lists the prefixes that run CI, and the push filter
  of each workflow names them. A branch with another prefix gets no checks. A name holds no `/`. An
  open branch with the old prefix `dev-` keeps its name until it merges.
- **Work in your own worktree.** Create it with the `EnterWorktree` tool before your first edit, and
  reset it to the base of the route.
  Leave with `ExitWorktree` `remove`. When `git status --short` is empty and
  `git branch -r --contains HEAD` lists the remote branch that you pushed to, pass
  `discard_changes: true`.
- **Never force-push a branch that other sessions share**: the branch of a map, of a sweep batch,
  or of a pull request that a `same branch` issue joins. Only the session that owns a stack
  force-pushes its layers.
- **A change to `CLAUDE.md`, to a skill or to the landing rules lands on `own branch`**, with the
  prefix `tool-`. Sessions read these files from `main`.
- **Never commit a change you did not make.** Check `git status`, and stage the files you edited
  by name, never with `git add -A`.
- **Do not edit a file at the same time as another session.** The session that finishes last
  rebases onto the first, then adds its change to the current text. The `sweep-conform` skill
  lists the files that every sweep ticket shares, and the rule for a library-wide ratchet.
- **Do not spawn a fork subagent.** A fork copies the whole conversation and runs on the model of
  this session. Spawn the general-purpose or the Explore agent, give it the context it needs in the
  prompt, and choose its model for its task with the model parameter of the Agent tool: haiku for a
  lookup or a search with a known target, sonnet for reading code across files, a census of sites,
  a routine edit, or a run of tests and gates (the `gate-runner` agent of `.claude/agents/`), and
  opus for a design question, a review that must judge, or a hard defect.

## Running Julia

- **Go through the kaimon MCP tools** to explore and probe, not `julia` on Bash. Start a REPL for
  your own worktree with `start_session(project_path=…)`, and pass its session key to every `ex`
  call. A REPL that another session opened is not yours to restart.
- **Run single-threaded**, with `julia -t 1` and `BLAS.set_num_threads(1)`. Never start the full
  test suite or a docs build. Those are the maintainer's to run.
- **Load the `run-tests` skill before you run a test file, a coverage run or a gate.** It holds the
  machine slots, the targeted tests, the coverage rules and the stamps that the push guard reads.
- On a Revise world-age warning, **restart the session and cold-load**. If a session hangs, shut it
  down and start a new one.

## Editing

- **Only edit `.jl`.** The docs build writes these files, and git does not track them:
  `examples/**/*.ipynb`, `docs/src/examples/**`, `docs/src/user_guide/**`,
  `docs/src/capability_catalogue.md`, `docs/src/TypeHierarchy.md`, `docs/src/api_groups/**`.
  Their sources are `examples/**/*.jl`, `user_guide/*.jl`, `docs/capability_catalogue.jl`,
  `docs/generate_type_hierarchy.jl` and `docs/generate_group_pages.jl`.
  `docs/src/public_api/**` and `docs/src/private_api/**` are
  hand-written. Fix a broken link in a generated page at its `.jl` source alone (ADR 0151).
- **Edit a `.jl` file with the Edit tool.** A change at many sites goes through the kaimon edit
  tool with an absolute file path. A Python replace from a Bash heredoc halves a backslash.
- **Long string literals and docstring prose are exempt from the margin.** Code lines are not.
- **Doctests:** see the `run-doctests` skill.

## Defects you find

- **Fix a defect as soon as you find it when the fix is small, or when it belongs to the work in
  hand.** Cover it with a test, and name the fix in your report.
- **File an issue when the fix is large, or when it needs the maintainer's decision.** Give the
  reproduction, the file and the line, the cause, the fix you would make, and the reason you did
  not make it. Name the work that found it in the issue, and name the issue in the pull request,
  the commit or the report of that work. Write its `**Lands on:**` line (§ *Parallel sessions*).
  While a merge queue is open, add the issue to it (`land-work` § *The merge queue*).
- **A defect that you find on a sweep ticket gets an issue and its own branch, also when it is
  small.** A sweep branch holds the sweep alone, and a fix waits for no sweep batch. Keep the fix
  out of the sweep commit.
- **A name or an interface that a library precedent settles is not the maintainer's decision**,
  and a breaking change is not either (`.github/instructions/julia-source-code.instructions.md`
  § *A design is chosen by the standing test*). A case that the same mechanism reaches belongs to
  the fix in hand: list every such case in the plan before the first test run.

## Functionality you add

Every file under `src/` and `ext/` carries a row in `code_health/sweep_manifest.toml`, and an
addition joins the systematic audit of #404 in the same change, in four steps:

1. Add or correct the row of the file, with `swept = false` for a new file.
2. Cover every line of a new file, or give it a Coverage Exemption (ADR 0082).
3. Reopen the child map that owns the file, and reopen #404.
4. Open one sub-issue of that child map for the addition (ADR 0084).

Before the first commit that changes `src/` or `ext/`, load the `sweep-conform` skill. It
details each step, runs the check that reports them (`code_health/sweep_check.jl --fetch`), and
gives the order of the gates in its § *Land the branch*. The `sweep-file-issues` skill does
steps 3 and 4. Defer a feature whose design is not settled, as `sweep-conform` states.

## Repo etiquette

- **Never link to or post in repositories outside `dcelisgarza`'s.** Name external sources in
  prose. A page or a docstring can link the published docs site of an external package (#1794),
  or its JuliaHub page, `https://docs.juliahub.com/General/<Package>/stable/`, when it has no
  site. A bibliography entry in a `.bib` file can link the repository of the work it cites. A
  comment that cites a source file of another repository names the package, the commit and the
  path in prose. `test/test_64_docs_page_metadata_census.jl` fails on a link to an external
  repository.
- **A session that works an issue commits without being asked.** It commits and pushes by the
  route of its issue, as § *Parallel sessions* states. Any other session commits only when asked.
- **Assign the issue to your `gh` account before your first edit**, with
  `gh issue edit <number> --add-assignee @me`. An issue that you fix, close, or leave open with a
  part of the work done carries your account.
- **Close the issue when its fix is pushed, not when the pull request merges**, for every kind
  of issue and every route: a defect, a feature, a sweep sub-issue, a map. When the push that
  holds the last part of the work reaches the remote branch, close the issue with
  `gh issue close 493 --comment "Fixed in <sha> on <branch>."`. A map closes when its last ticket
  closes. Name the issue in the commit message, for example `Fix #493: …`. On your own branch,
  also write `Closes #493` in the body of the pull request, so that the pull request links the
  issue. A commit of a part of the work names `Part of #493: …`, with no closing keyword, and the
  issue stays open while a part of the work remains. A squash merge puts every commit message
  into `main`, and a `Fix #493` there closes a partial ticket that a later session reopened.
