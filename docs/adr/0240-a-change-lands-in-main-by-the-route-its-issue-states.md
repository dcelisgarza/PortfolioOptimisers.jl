---
status: accepted
---

# A change lands in `main` by the route that its issue states

## Context

Until this decision, every session pushed its work to `dev` as a fast-forward. One pull request
then took `dev` into `main` for a release. The release pull request #1817 opened on 2026-10-23.
On 2026-11-20 it held 567 commits that `main` did not have, and its review was at round 79.

This form has four costs:

- A finished feature waits for the whole bundle. A user of the registered package gets it weeks
  after its last commit.
- One review covers hundreds of unrelated changes, so the review of the bundle is slow.
- A closing keyword acts only when a commit reaches `main`. A `Fix #N` on `dev` closes issue `#N`
  only at the release merge, also when the work is partial.
- A revert of one feature from `main` is not possible. The squash commit of the release holds
  every feature of the bundle.

Not every change has these costs to the same degree. A standalone feature or an important
correctness fix loses value each day that it waits. A sweep ticket, an ergonomics change or a fix
of an unusual composition can wait for a batch with no loss. And the tickets of some maps make
sense on `main` only together: a half-landed interface break leaves `main` in a mixed state.

Three facts limit the choice:

- The test suite takes about three hours of wall time on one runner. On 2026-11-19, four green
  runs of `Test` on `dev` took from 2 h 42 min to 3 h 58 min, with the queue time.
- The plan runs at most 20 jobs at a time, and each pull request deploys a preview of the docs of
  about 0.26 GiB. GitHub Pages refuses a site above 10 GiB.
- The owner of the repository is a user account, not an organisation. GitHub gives a merge queue
  only to a repository of an organisation.

## Decision

Each change lands in `main` by one of three routes. The issue states its route when it is
created.

### The routes

| Route | Branch | For |
| ----- | ------ | --- |
| **Own branch** | `agents/<issue>-<slug>`, from `origin/main` | A standalone feature. An important correctness fix: a wrong result on a path that users take. A large performance fix. |
| **`dev-fixes`** | `dev-fixes`, one branch that many sessions share | A sweep sub-issue of #404. An ergonomics change. A small performance fix. A fix of an unusual composition. A docs fix. |
| **Map** | `agents/<map>-<slug>`, from `origin/main` | Each ticket of a map whose tickets make sense on `main` only together. |

A map whose tickets can land one at a time does not get a map branch. Each of its tickets takes
the route of its own kind. A sweep map of #404 is always of this kind, because its tickets are
independent and the map stays open for months.

### The issue states the route

1. **The line.** The body of each issue holds one line, `**Lands on:**`, with one of these
   values:
   - `own branch`;
   - `dev-fixes`;
   - `map #<map>`, for a ticket of a map with a map branch.

   The body of a map issue holds `**Lands on:** one branch, agents/<map>-<slug>`, or
   `**Lands on:** each ticket by its own route`.
2. **The call.** The author of the issue makes the call when they create the issue, from the
   table of § *The routes*. `code_health/sweep_issues.sh` writes `dev-fixes` in each sweep
   sub-issue.
3. **The maintainer's word wins.** A route that the maintainer names in the issue, or to the
   session, replaces the table.
4. **A missing line.** An issue with no line, such as one from an issue form, gets its line from
   the session that takes it. The session adds the line before its first edit.

### Own branch

1. **The branch.** A session cuts `agents/<issue>-<slug>` from `origin/main`, for example
   `agents/2205-ew-mean-restart`. A person uses the same prefix. A branch name with no issue
   uses a slug alone.
2. **The checks.** A push to the branch runs every workflow, as a push to `dev` did. The push
   trigger of the eight workflows of ADR 0220 already matches `agents/**`, and the condition of
   ADR 0220 skips the pull-request run of each job. The pull request shows the push checks of its
   head, so each commit of the branch keeps a run that a reader can trace.
3. **The pull request.** The session opens the pull request into `main` and turns on auto-merge
   with `gh pr merge <number> --auto --squash`. GitHub merges it when the required checks pass,
   and nobody waits for the three hours. A pull request that needs a ruling of the maintainer
   opens as a draft, with no auto-merge.

### `dev-fixes`

1. **The branch.** `dev-fixes` has no `agents/` prefix. The push filter `dev*` and the `dev`
   clause of the condition of ADR 0220 already match it, so its pushes run every workflow, and
   its pull request skips the duplicate runs.
2. **The work.** A session starts its worktree at `origin/dev-fixes`. It commits, rebases onto
   `origin/dev-fixes`, and pushes with `git push origin HEAD:dev-fixes` as a fast-forward, as
   sessions did on `dev`.
3. **The pull request.** One draft pull request takes `dev-fixes` into `main`. The session that
   creates the branch opens it. The maintainer marks it ready and merges it when they choose, so
   a batch lands at once.
4. **After the merge.** The merge deletes the branch. The next session that needs it creates it
   again from `main`, with `git push origin origin/main:refs/heads/dev-fixes`, and opens a new
   draft pull request. A session with commits on the old branch moves them with
   `git rebase --onto origin/dev-fixes <old base>`. The squash gives `main` the tree of the old
   branch, so the rebase has no conflict.

### Map

1. **The branch.** The first session on the map cuts `agents/<map>-<slug>` from `origin/main`
   and opens one draft pull request into `main`.
2. **The work.** Each ticket session works on the map branch as a session works on `dev-fixes`.
3. **The merge.** When the commit of the last ticket lands, the session that made it marks the
   pull request ready and turns on auto-merge.

### For every route

1. **The merge.** A pull request merges by squash. Each pull request is then one commit on
   `main`. Its subject ends with the number of its pull request, and its body holds the message
   of each commit of the branch (the settings `COMMIT_OR_PR_TITLE` and `COMMIT_MESSAGES`). One
   pull request can be reverted with one commit, and `git bisect` steps over pull requests.
2. **The base need not be current.** The ruleset "Protect Main" does not require that the head
   contains `main` (`strict_required_status_checks_policy = false`). GitHub refuses a merge with
   a textual conflict, and the branch then rebases. Two branches that pass alone can conflict in
   meaning. The push run on `main` after each merge finds such a conflict. Its fix is a new pull
   request, and that pull request comes before every other one.
3. **The issue.** A commit that resolves an issue names `Fix #N: …`. A squash copies every commit
   message into `main`, so the merge closes the issue. A pull request of the own-branch route
   also names `Closes #N` in its body. A commit of a part of the work names `Part of #N: …`, and
   the issue stays open.
4. **The release.** The maintainer can register any commit of `main` whose push checks are
   green. A release can follow each pull request, or a set of pull requests.

### The tools

`dev` retires when #1817 merges. A session measures its gates against the branch that it lands
on, its **landing base**. `bash code_health/gate_stamp.sh base <ref>` stores the landing base in
the git directory of the worktree, and `bash code_health/gate_stamp.sh base` prints it. With no
stored base, the landing base is `origin/main`.

| Tool | Change |
| ---- | ------ |
| `code_health/gate_stamp.sh` | The landing base is the ref of each stamp. `GATE_STAMP_REF` still overrides it. The guard acts on a push to `refs/heads/agents/*` and to `refs/heads/dev-fixes`, and it reads the tip of the landing base, not the remote tip of the pushed branch. The first push of a branch has no remote tip, and the guard checks it too. |
| `code_health/sweep_check.jl` | `--base` defaults to the landing base. |
| `docs/doctest_files.jl` | The skill names `--against $(bash code_health/gate_stamp.sh base)`. |
| `test/run_files.jl` | The `PATCH` lines diff against the merge-base with the landing base. |
| `CodeHealth.yml`, `Sweep.yml` | The scheduled job checks out the default branch, `main`. ADR 0078 is amended. |
| `~/.claude/hooks/worktree-setup.py` | A new worktree stays at `origin/main` when `origin` has no `dev` branch. A session on `dev-fixes` or a map branch resets its worktree to that branch before its first edit. |

## Considered options

- **One route, its own branch, for every change.** A sweep ticket or a small fix then costs a
  full CI run, a preview of the docs and a review of its own. Many such pull requests at a time
  fill the queue of 20 jobs and the 10 GiB of the site. The first form of this ADR chose it,
  and it was replaced on the same day. Rejected.
- **Keep `dev`, and open a smaller pull request from `dev` into `main` more often.** Each feature
  and each important fix still waits for the work that landed before it on `dev`. `dev-fixes`
  keeps this form only for work that can wait. Rejected for the rest.
- **A map branch for every map.** A sweep map stays open for months, and its finished tickets
  would wait for it. Rejected.
- **`agents/dev-fixes`.** The prefix puts every shared branch under one glob of the guard. The
  push filter `dev*` already matches `dev-fixes`, and the maintainer chose the shorter name.
  Rejected.
- **Require a current base.** Each merge into `main` makes every other open pull request rebase
  and run the three hours of CI again. With many sessions in parallel, the merges go one at a
  time. Rejected.
- **A merge queue.** It tests the merge of each pull request with the ones before it, and it
  removes the risk of a conflict in meaning. GitHub does not give it to a repository of a user
  account. Rejected. If the repository moves to an organisation, this option replaces item 2 of
  § *For every route*.
- **Merge by rebase.** It keeps each commit of the branch on `main`. The commits of a branch were
  never tested one at a time, and the revert of one feature becomes many commits. Rejected.
- **A new branch prefix, `feature/**`.** The prefix reads better for a person. It needs a change
  to the push trigger and to the condition of ADR 0220 in each of eight workflows, and `agents/**`
  already does the job. Rejected.

## Consequences

- A change on its own branch reaches `main` about one CI run after its last push. A change on
  `dev-fixes` reaches `main` when the maintainer merges the batch.
- The route is a fact on the issue, so a session reads it and does not guess it.
- Each push to a branch runs the full CI, as each push to `dev` did. A push that changes only
  prose runs it too, until #2226 lets such a push skip the long jobs. `Test.yml` has no concurrency group, so its cost does not change. A
  workflow with a concurrency group, such as `JET.yml` or `Docs.yml`, replaced a queued run on
  `dev` with the run of a newer push. On many branches, it runs once for each branch.
- About 35 open pull requests fill the site of the docs. `DocPreviewCleanup.yml` deletes a
  preview when its pull request closes. `dev-fixes` and the map branches keep the count low.
- `main` can go red after the merge of two pull requests that conflict in meaning. A release
  never comes from a red commit.
- A squash gives a new commit, so the commits that the guard records in `gate_pushed` never
  reach `main` by their own hash. On `dev-fixes` and a map branch, the record does its work: a
  session's own pushed commits are not a sibling's.
- A pull request that goes red after its session ended stays open with its checks. The next
  session on its issue takes the branch.
- A branch cut from `dev` before the switch moves with `git rebase --onto origin/main origin/dev`.
  The squash of #1817 gives `main` the tree of `dev`, so the rebase has no conflict.

## Amendment (2026-11-21)

The maintainer changed two parts of this decision.

1. **The shared branch is `dev`, not `dev-fixes`.** `dev` did not retire when #1817 merged. After
   the merge, `dev` moved to the squash commit on `main`, and the draft pull request #2227 takes
   it into `main` as a batch. Each text above that names `dev-fixes` now reads `dev`: the route
   value `**Lands on:** dev`, the push `git push origin HEAD:dev`, the landing base `origin/dev`,
   and the glob `refs/heads/dev` of the guard in `code_health/gate_stamp.sh`. The rejected option
   `agents/dev-fixes` is moot. After a batch merges, the maintainer moves `dev` to the squash
   commit on `main`. A session with commits on the old `dev` moves them with
   `git rebase --onto origin/dev <old base>`.
2. **An issue closes when its fix is pushed, not when the pull request merges.** This replaces
   item 3 of § *For every route*. When the push that holds the last part of the work reaches the
   remote branch, the session closes the issue with `gh issue close`, on every route. A commit of
   the work still names `Fix #N: …`, and a pull request of its own still names `Closes #N`, so
   that the issue links the work. A commit of a part of the work names `Part of #N: …`, and the
   issue stays open. The cost of § *Context* that a partial `Fix #N` closes an issue at the
   release merge stays: write `Part of #N` for a partial commit.

## Amendment (2026-11-23)

The maintainer changed the names of the branches.

1. **A branch takes the name `dev-<feature>`.** The prefix is `dev-`, and the rest names the
   feature, for example `dev-concentration-limit`. The name of a map branch is the feature of the
   map, and a release branch is `dev-release-x.y.z`. Each text above that names
   `agents/<issue>-<slug>` or `agents/<map>-<slug>` now reads `dev-<feature>`.
2. **A branch that holds research alone can take the prefix `research-`.** No push filter matches
   it, so a push runs no CI. The ruleset of `main` refuses its merge, because it has no push
   checks. Work that lands moves to a `dev-` branch.
3. **The tools.** The push filter `dev*` and the `dev` clause of the condition of ADR 0220 already
   match `dev-<feature>`, so no workflow changes. The guard of `code_health/gate_stamp.sh` acts on
   a push to `refs/heads/dev`, `refs/heads/dev-*` and `refs/heads/agents/*`.
4. **The old prefix.** No session makes a new `agents/` branch. A branch that has the prefix keeps
   its name until it merges, so the filter `agents/**` and the glob of the guard stay until then.

## Amendment (2026-11-23, issues from a review)

The maintainer ruled that an issue from the review of a pull request does not land on `dev`
without a check of what the issue belongs to. The table of § *The routes* sorts by the kind of
the change. A review of an open pull request often files a small fix of code that only the pull
request has. The table sends that fix to `dev`, and `dev` does not have the code. The pull request
then merges with a known defect, and its fix waits for the next batch.

1. **The fourth value.** The `**Lands on:**` line can hold `#<pr>`, the number of an open pull
   request. The work lands on the head branch of that pull request.
2. **The test.** An issue from the review of an open pull request is a part of that pull request
   when one of these is true:
   - The fix changes code, text or a test that the pull request adds or changes.
   - The pull request makes the defect, makes it worse, or makes it reachable.
   - The pull request is wrong or incomplete without the fix.

   Such an issue takes `#<pr>`, whatever its size and its kind.
3. **An independent issue.** An issue that passes none of the three takes `own branch`, also when
   its kind is in the `dev` row of the table. The fix starts from `origin/main`.
4. **The reason.** The author of the issue writes the reason for the route below the line. The
   maintainer's word still wins.
5. **The work.** The head branch is then a shared branch. A session resets its worktree to
   `origin/<head branch>`, stores that ref as its landing base, rebases, and pushes as a
   fast-forward. It never force-pushes. The issue closes at the push, as on every route.
6. **The merge.** The pull request does not merge while such an issue is open. The session that
   files the issue writes `Waits for #<issue>` in the body of the pull request, and turns off
   auto-merge with `gh pr merge <pr> --disable-auto`. A `Closes #<issue>` at that time would close
   the issue with no fix, when a person merges the pull request. The session that pushes the fix
   changes the words to `Closes #<issue>`. After the last one, it turns auto-merge on again, unless
   the pull request is a draft or the maintainer merges it.
7. **After the merge.** When the pull request merged before the fix, the code is on `main`, and
   the route becomes `own branch`. The session that takes the issue changes the line.
8. **The limits.** When the head branch of the pull request is `dev`, a part of it lands on `dev`.
   A sweep sub-issue of #404 keeps the route that `code_health/sweep_issues.sh` writes.

Two other forms were rejected. With `dev` for every small issue, the pull request merges without
its fix. With the pull request for every issue, it grows past its one feature, and a fix that
`main` needs waits for its review.

## Amendment (2026-11-24)

The `**Lands on:**` line could not say that work depends on an open pull request. Ten sweep tickets
of the files of #2281, and two of #2277, said `dev`, and `dev` had none of the files. #2297 said
`dev` and was blocked by #2277. #2307 needed code of #2308, and its line and its body named two
different events to wait for. The tracker had eight spellings of `own branch`. The maintainer ruled
that the line also states whether the work goes on a stacked pull request, on another branch, or on
the same branch.

1. **The ladder.** The table of § *The routes* sorts by the kind of the change. The place of the
   change comes first now. The first true row of the table in `CLAUDE.md` § *Parallel sessions*
   gives the value. The three tests of the amendment on issues from a review give `same branch`, and
   they hold for an issue that any work gives rise to. A sweep sub-issue edits the files that a pull
   request adds, so it is exempt. An independent issue from a review still takes `own branch`.
2. **The values.** `own branch`, `dev`, `same branch #<pr>`, `stacked on <target>`, `map #<map>` and
   `no code` for an issue. `own branch after <target>` and `dev after <target>` for work that waits.
   `one branch dev-<feature>` and `each ticket` for a map. A target is `#<pr>`, or `dev-<feature>`
   while the branch has no pull request. `same branch #<pr>` replaces `#<pr>`. The value ends the
   line. `code_health/lands_on.sh` owns the grammar, and it refuses free text.
3. **A sweep ticket.** `sweep_triage.jl` writes `dev` when `dev` or `main` has the file. When neither
   has it, the plan is refused without `--after`, which gives `dev after <target>`.
4. **A stack.** A pull request is standalone, with the base `main`, or it is a layer, with the branch
   of another pull request as its base. GitHub applies the rules of `main` to each layer, shows the
   diff of the layer alone, and merges from the bottom up, with one squash commit for each layer. A
   layer takes the name `dev-<feature>`, because the required checks are the push checks. A stack has
   three layers at most, because a push to a layer makes each layer above it run the CI again. One
   session owns a stack and force-pushes its layers. `dev` and a map branch are never force-pushed.
   The first stack is #2308 and #2311. Each push check ran on the upper layer, and GitHub marked that
   layer `behind` while the live ruleset asked for a current base. So a stack needs item 2 of § *For
   every route*, with `strict_required_status_checks_policy = false`.
5. **The review.** A session that is not the author reviews each pull request. GitHub refuses the
   approval of a pull request by its author, and one account does the work. So
   `code_health/review_stamp.sh` records a review of the kind comment, and the commit status `Review`
   on the head. The record holds the patch id of the diff against the base, so that the status goes to
   a new head when the diff did not change. No ruleset requires the status yet.
6. **The checks.** The workflow `Route` labels each issue with its route, compares a pull request
   with the routes of the issues that it closes, and carries the review. No merge waits for it.
7. **The steps.** The `land-work` skill owns the steps of each route. `CLAUDE.md` holds the ladder,
   and the `sweep-conform` skill holds the gates.

Two forms were rejected. With a label on the pull request alone, the session that files an issue
makes no choice. With one value for work that depends, a sweep ticket that can wait makes a layer,
and each layer costs a full run of the CI.

## Amendment (2026-11-25)

Sessions turned on auto-merge for #2323 and #2325, as § *Own branch* told them to. Both merged with no
review. The maintainer ruled that `main` takes no commit from a session.

1. **The merge.** The maintainer merges each pull request into `main`, whatever its route. A session
   opens the pull request and stops. It runs no `gh pr merge`, with or without `--auto`. This replaces
   the auto-merge of § *Own branch*, of § *Map*, and of the amendment on issues from a review.
2. **The review of a known head.** `review_stamp.sh post` takes the sha that the reviewer read, and it
   refuses another head. A change of the base of a pull request changes its diff and not its head, so
   the status `Review` then becomes `pending`.
3. **A target that is a branch.** A merge does not delete the branch now, so the state of a
   `dev-<feature>` target is that of its newest pull request.

## Amendment (2026-11-25, the runs of an old head)

The amendment of 2026-11-24 of ADR 0220 changes what happens to the runs of a branch. It replaces
two sentences of this decision, and it adds one step to the life of `dev`.

1. **Own branch.** Item 2 of § *Own branch* says that each commit of the branch keeps a run that a
   reader can trace. A newer push to a `dev-` branch now cancels the runs of the old head, so the new
   head alone keeps its runs. A map branch has the same prefix, and the same rule holds for it.
2. **The concurrency group.** § *Consequences* says that `Test.yml` has no concurrency group. It has
   one for each `dev-` branch now, and so has `Aqua.yml`. On `main` and `dev`, each commit keeps its
   run of both.
3. **`dev` follows `main`.** `SyncDev.yml` merges `main` into `dev` after each push to `main`, and it
   turns red on a conflict. A session on `dev` still rebases onto `origin/dev` and pushes a
   fast-forward. The maintainer can still move `dev` to the squash commit of a batch, as the amendment
   of 2026-11-21 says.

ADR 0220 owns the rules of the runs and of the sync, so this section does not repeat them.

## Amendment (2026-11-30)

The maintainer ruled on 2026-11-26, in the merge queue #2340, that each pull request is one release.
On 2026-11-30 the maintainer moved the work of the release into the review (#2436).

1. **The release.** This replaces item 4 of § *Decision*. Each pull request that changes a file
   under `src/` or `ext/` is one release: a patch when nothing breaks, and the next minor when it
   breaks. The merge queue #2340 holds its place and its version. A pull request that changes no
   such file, such as a change to CI, to a skill or to a page of the docs alone, takes no version
   (#2376). The check `Version` (#2442) holds both rules.
2. **No release branch.** The amendment of 2026-11-23 names a release branch `dev-release-x.y.z`. No
   session makes one now. The review of the pull request folds its migration notes and writes its
   release notes, and its turn push sets `version` in `Project.toml`.

The `land-work` skill § *Review* and `docs/src/contribute/2-developer.md` § *Making a new release*
own the steps, so this section does not repeat them.

## Amendment (2026-11-30, the sweep branch)

The maintainer ruled that the sweep tickets of #404 land on a shared branch of their own (#2457).
The map #2410 adds 13 tickets of about 10600 breaks. On `dev`, they hold back each small fix of the
batch, and each small fix holds back the sweep.

1. **The branch.** `dev-sweep` is a shared branch, as `dev` is. It holds the sweep sub-issues of
   #404 alone, the tickets of #2410 included. One draft pull request takes it into `main`, and the
   maintainer merges it as a batch. Nobody force-pushes it.
2. **The values.** The line of a sweep sub-issue holds `sweep`, or `sweep after <target>` when
   neither `dev-sweep` nor `main` has its file. This replaces `dev` and `dev after <target>` for a
   sweep sub-issue. `code_health/sweep_triage.jl` writes the new values. A pull request whose head
   is `dev-sweep` gives `sweep` where the ladder names the pull request.
3. **A defect that a sweep finds.** A session on a sweep ticket files each defect that it finds as
   an issue with `own branch`, also a small one, and keeps its fix out of the sweep commit. The fix
   waits for no sweep batch, and the sweep batch holds no fix to review.
4. **The tools.** `code_health/lands_on.sh` reads `sweep` and checks that its pull request has the
   head `dev-sweep`. The guard of `code_health/gate_stamp.sh` refuses a push to `dev-sweep` whose
   landing base is not `origin/dev-sweep`. `SyncDev.yml` merges `main` into `dev-sweep` too.
   `dev-sweep` matches the push filter `dev*` and the `dev-` concurrency groups, so a newer push
   cancels the runs of the old head, and no other workflow changes.
5. **The open tickets.** A sweep sub-issue that says `dev` or `dev after <target>` changes its line
   to `sweep` or `sweep after <target>` when this amendment is on `main`.

## Amendment (2026-11-30, a change of docstring prose)

Item 1 of the first amendment of 2026-11-30 makes each change of a file under `src/` or `ext/` a
release. The ruling of #2340 makes a change of docstring prose no release, and #2414 changed only
the prose of three docstrings. The check `Version` asked it for a version (#2459).

1. **A release changes code.** A pull request is one release when it changes the code of the
   package under `src/` or `ext/`. A change of a `.md` file there is no release. A change of a
   `.jl` file is no release when `code_health/gate_reach.jl` gives it the class `prose`: the
   parsed code is the same once the docstrings are removed, and no `jldoctest` line changed.
2. **A doctest line is a release.** The classes `block` and `literal` change no parsed code, but
   the class does not show whether the change corrects an output. The maintainer can rule
   otherwise.
3. **The check reads the class.** `.github/version_check.sh` runs `gate_reach.jl` from the merge
   base of `main` and the head, so `Version.yml` checks out the history and installs Julia. The
   script fails when a file of the pull request has no class. `test/test_76_gate_tooling.jl`
   tests it on a fixture repository.

`CLAUDE.md` § *Parallel sessions* holds the ladder, and the `land-work` skill holds the steps.

## Amendment (2026-12-02, an issue that a review finds)

The maintainer ruled on 2026-12-02, in the merge queue #2340, that an issue that the review of a
pull request finds lands on that pull request (#2506). The amendment on issues from a review sent
such an issue to `own branch` when it was independent of the pull request, and row F of the ladder
in `CLAUDE.md` § *Parallel sessions* held that rule. Since the amendment of 2026-11-30 each pull
request is one release. A fix on its own branch then adds a release and a turn of about three hours
of CI to the queue, while the pull request that found it is reviewed again anyway. The
issues #2484, #2502 and #2503 moved to `same branch #2358`, and #2495 to `same branch #2369`.

1. **An issue that a review finds.** An issue that the review of an open pull request, or the work
   on it, finds takes `same branch #<pr>` (row B), also when the pull request does not make the
   defect. The pull request waits for it, as item 6 of the amendment on issues from a review
   states. This replaces item 3 of that amendment, and the rejected form "the pull request for
   every issue" is chosen now: the extra review of a larger pull request costs less than one more
   release.
2. **The sweep keeps its rule.** A defect that a sweep ticket finds still takes `own branch`, as
   item 3 of the amendment on the sweep branch states. So does an issue that the review of the
   `dev-sweep` pull request finds, because `dev-sweep` holds the sweep alone.
3. **A merged pull request.** An issue that the review of a merged pull request finds takes
   `own branch`, because no open branch can take it, and row F gives it. An issue whose pull
   request merged before its fix changes its line to `own branch`, as item 7 of the amendment on
   issues from a review states.
4. **Several issues on one branch.** One session can fix several issues whose files are related,
   on one branch, when the fixes read better together. Issues that say `own branch` then share one
   pull request, which closes each of them. Two sessions on one branch work one after the other.
5. **The tools.** The values of the line do not change, so `code_health/lands_on.sh` does not
   change.

`CLAUDE.md` § *Parallel sessions* holds the ladder, and the `land-work` skill holds the steps.

## Amendment (2026-12-14, GitHub Flow)

The maintainer ruled on 2026-12-14, during the setup of a new machine, that sessions stop the use of
a `dev` checkout (#2772). The sessions on that machine have no `dev` checkout, and a new worktree
starts at `origin/main`. The shared branches kept the costs that § *Context* names, at a smaller
scale: a fix on `dev` waited for the batch, and the review of a batch covered unrelated changes.
`SyncDev.yml` merged `main` into each shared branch after each push to `main`, so that a session read
current rules there.

Of the strategies in the guide *Git Branching Strategies: A Comprehensive Guide* by Karm Patel,
three are near to the work of this repository:

| Strategy | Long-lived branches | A change lands by | Fit here |
| --- | --- | --- | --- |
| Git Flow | `main` and an integration branch | a feature branch into the integration branch, then a release branch into `main` | This was the `dev` route, with the costs of § *Context*. |
| GitHub Flow | `main` only | a short branch from `main`, a pull request, and a merge after review | Fits. Most rows of the ladder already worked this way. |
| Trunk-based | `main` only | small commits to `main`, or branches of one or two days, with feature toggles | Does not fit. A session never merges into `main`, and the library has no feature toggles. |

1. **One long-lived branch.** `main` is the only long-lived branch. Each issue, or each group of
   related issues, gets a short branch from `main` and one pull request. A release is a tag on
   `main`, which fits the registration of a Julia package. A stack and a map branch stay: they are
   short branches with a base.
2. **The values.** `dev`, `dev after <target>`, `sweep` and `sweep after <target>` are gone. Work of
   the old rows G and H takes `own branch`, or `own branch after <target>` when it waits. The ladder
   in `CLAUDE.md` § *Parallel sessions* has six rows now, and its last row gives `own branch`. A
   target is `#<pr>`, or the name of a branch while it has no pull request. A map issue holds
   `one branch map-<map>-<name>`.
3. **The sweep.** A sweep ticket of #404 lands on `own branch`. A batch of the tickets of one child
   map shares one branch, `sweep-<map>-<name>`, and one pull request, so that the batch stays one
   review. The branch holds the sweep alone, and a defect that a sweep finds still takes
   `own branch`. This replaces items 1, 2, 4 and 5 of the amendment on the sweep branch.
4. **The branch names.** The prefix of a branch name says what the branch does: `feat-`, `fix-`,
   `perf-`, `docs-`, `tool-`, `sweep-<map>-`, `map-<map>-`, and `research-` for research that does
   not merge. This replaces the prefix `dev-` of the first amendment of 2026-11-23. A prefix that says
   nothing about the branch is the cost that #2717 names. An open `dev-` branch keeps its name until
   it merges, so `dev-` stays in the lists until then.
5. **The tools.** `BRANCH_PREFIXES` in `code_health/lands_on.sh` lists the prefixes that run CI. The
   push filter of each workflow of ADR 0220, the filter of the base of a pull request, and the
   condition that skips the run of a pull request name the same list. `test/test_76_gate_tooling.jl`
   compares them. A bot pushes its branch with `GITHUB_TOKEN`, which starts no workflow, so a filter
   of each name would leave the pull request of a bot with no check. The guard of
   `code_health/gate_stamp.sh` protects each prefix, and it no longer refuses a push to `dev` or
   `dev-sweep` with another landing base. `code_health/sweep_triage.jl` and `code_health/triage.jl`
   write `own branch`. `SyncDev.yml` is removed. The concurrency group of a branch other than `main`
   cancels the runs of an old head, and `ClosedBranch.yml` cancels the runs of each branch whose
   pull request closes.
6. **The branches.** `origin/dev` held no change that `main` did not have, so it is deleted.
   `origin/dev-sweep` was already gone. Each open issue with an old value takes the new one.
7. **The guard in each checkout.** The new machine has a bare clone, and each checkout, the one of
   the maintainer included, is a linked worktree beside `main/`. The guard of `gate_stamp.sh` acted
   only under `.claude/worktrees/`, so it acted nowhere (#2774). It acts in each checkout now. The
   checkout of the maintainer opts out when `gate-stamp.skipCheckout` in the git config names its
   top directory. A flag in the worktree config was rejected, because `git worktree add` copies
   that config into each worktree that the checkout makes. A run of GitHub Actions still records
   nothing.

`CLAUDE.md` § *Parallel sessions* holds the ladder and the prefixes, and the `land-work` skill holds
the steps.

## Amendment (2026-12-15, a branch after `same branch`)

The build of #2782 found the defect #2819 on the branch `fix-robust-tail-support` before that branch
had a pull request. Row B of the ladder gave `same branch`, and `CLAUDE.md` § *Parallel sessions*
says to write the name of the branch in place of `#<pr>` while the branch has no pull request. The
line `same branch fix-robust-tail-support` was refused, because the amendment of 2026-11-24 gave
`same branch` the target `#<pr>` alone (#2821).

1. **The value.** `same branch <target>` replaces `same branch #<pr>` of item 2 of the amendment of
   2026-11-24. A target is `#<pr>`, or the name of a branch while that branch has no pull request,
   as for `stacked on <target>`. `map` keeps `#<map>`.
2. **The tools.** `code_health/lands_on.sh` reads the state of a branch target of `same branch` as
   it reads that of `stacked on`, and a branch that origin does not have fails the check. A pull
   request agrees with `same branch <target>` when it is `<target>`, or when its head branch is
   `<target>`.

## Amendment (2026-12-30, the branch of the decision records)

The maintainer ruled on 2026-12-29 that the decision records and the research notes leave `main`, so
that `main` holds the library alone and the download of the package is smaller (#3216). The two
folders were 1.5 MB of the 27.2 MB of the compressed tree at v0.84.0.

1. **The branch.** The permanent branch `decisions-and-research` holds the whole tree of `main`, and
   `docs/adr/` and `research/` beside it. `main` holds neither folder. This is the one exception to
   item 1 of the amendment of 2026-12-14, *One long-lived branch*. The branch never merges into
   `main`, and no work of the library lands on it.
2. **It follows `main`.** `DecisionRecords.yml` merges `main` into the branch on each push to `main`.
   `main` holds no file of the two folders, so the merge has no conflict. The relative links of an
   ADR to the source keep their targets.
3. **An ADR.** A new ADR or an amendment is a commit on this branch, pushed when the code is pushed.
   The body of the pull request of the code names the commit, because one commit no longer holds the
   decision and the code. The branch holds the drafts too: an ADR names its issue, and it is a draft
   until the pull request of that issue merges. When the pull request closes without a merge, the ADR
   is reverted.
4. **The links.** `ADR NNNN` in the code, the tests and the glossary keeps its text. A link from
   `main` to an ADR is the address of the file on the branch.
5. **The checks.** `DecisionRecords.yml` runs `.github/adr_index.jl`, which reads the index and loads
   no package, checks the links of the two folders to files, and refuses a change of any other file.
   No other workflow names the branch, so a push to it runs no CI of the package.
   `test/test_50_docs_sitemap.jl` refuses a file of the two folders on `main`. The ruleset
   `.github/rulesets/protect-decisions-and-research.json` refuses a delete and a force-push.

The rejected form is one issue with one comment for each ADR. A comment is too short for ADR 0045 and
for the index, each number of an issue in a text writes to that issue, and `git grep` does not read
a comment.

`CLAUDE.md` § *Orientation* states where the records are, and the `land-work` skill § *A decision
record* holds the steps.
