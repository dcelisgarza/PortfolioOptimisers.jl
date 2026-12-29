---
name: land-work
description: "Land a change of PortfolioOptimisers.jl by the route of its issue (ADR 0240): cut the branch, push, open a standalone or a stacked pull request, and review it. Use before the first edit of work that lands, when you open, stack or review a pull request, and when an issue waits for an open pull request."
---

# Landing work

The `**Lands on:**` line of the issue names the route. `CLAUDE.md` § *Parallel sessions* holds the
ladder that picks it, and `code_health/lands_on.sh` holds the grammar. Check the line first:

```bash
bash code_health/lands_on.sh issue <number>
```

Go on when it prints the route. When it refuses, correct the line. When it exits 3, write the line.

## Cut the branch

| Route | Start the worktree at | Landing base | Push to |
| --- | --- | --- | --- |
| `own branch` | `origin/main` | none to store | `<prefix>-<feature>` |
| `own branch after <target>` | `origin/main`, when `main` has `<target>` | none to store | `<prefix>-<feature>` |
| `stacked on <target>` | the head branch of `<target>` | `origin/<that branch>` | `<prefix>-<feature>` |
| `same branch <target>` | the head branch of `<target>` | `origin/<that branch>` | that branch |
| `map #<map>` | the branch that the map names | `origin/<that branch>` | that branch |

`main` is the only long-lived branch that takes work (GitHub Flow). `decisions-and-research` follows
it, and § *A decision record* below is its one use. A new worktree starts at `origin/main`. Reset
it to the second column before the first edit.
Store a landing base with `bash code_health/gate_stamp.sh base origin/<branch>`, so that the gates
measure against it. `CLAUDE.md` § *Parallel sessions* gives the `<prefix>` of a branch name. The
push filter of each workflow names the prefixes of `BRANCH_PREFIXES` in `code_health/lands_on.sh`
alone, and no name with a `/`. A branch with another name gets no push run, and its pull request
then gets no checks.

`same branch` and `map` are **shared branches**, and so is the branch of a sweep batch. Commit,
rebase onto the remote branch, and push as a fast-forward. An `own branch` is yours until its pull
request has a `same branch` issue.

## A sweep batch

A sweep ticket of #404 lands on `own branch`. A session that takes several tickets of one child map
puts them on one branch from `origin/main`, `sweep-<map>-<name>`, with one pull request that closes
each of them, so that the batch is one review. The branch holds the sweep alone. A defect that a
sweep session finds gets an issue with `own branch`, also when it is small, and its fix stays out of
the sweep commit.

## A decision record

The ADRs, `docs/adr/`, and the research notes, `research/`, are on the branch
`decisions-and-research` alone (ADR 0240). `DecisionRecords.yml` merges `main` into it, and it never
merges into `main`. A new ADR, an amendment and a kept research script take these steps:

1. Make a worktree of the branch, beside the worktree of the code:
   `git fetch origin && git worktree add --detach <path> origin/decisions-and-research`. The links to
   `src/` stay relative, because the branch holds the whole tree of `main`.
2. Write the ADR and its row in the index. `docs/adr/README.md` states when an ADR is amended and
   when it is rewritten. Take the next free number on the branch. Name the issue in the ADR: it is a
   draft until the pull request of that issue merges.
3. Check the index with `julia --startup-file=no .github/adr_index.jl`, stage the files by name, and
   commit. Change no file outside the two folders: the check of the branch refuses it.
4. Push with `git push origin HEAD:decisions-and-research`, at the time that you push the code. When
   the branch moved, run `git fetch origin && git rebase origin/decisions-and-research` and push
   again. Never force-push the branch.
5. Write the commit of the ADR in the body of the pull request of the code. A review reads both.
   When a pull request closes without a merge, revert its ADR on the branch.

A link from a file of `main` to an ADR is
`https://github.com/dcelisgarza/PortfolioOptimisers.jl/blob/decisions-and-research/docs/adr/<file>`.
A text or a comment that needs no link says `ADR NNNN`.

## Open the pull request

1. Push, and close the issue when the push holds the last part of its fix (`CLAUDE.md` § *Repo
   etiquette*).
2. Open one pull request, with the body of the `pr` skill and `Closes #<issue>`. The base is `main`,
   or the branch below in a stack. A `map` route has one draft pull request for the branch.
3. Check it with `bash code_health/lands_on.sh pr <number>`. The check `Route` runs the same script.
4. Keep the pull request to one feature or one fix. A pull request that needs a ruling of the
   maintainer stays a draft.

A pull request that changes the code under `src/` or `ext/` is one release. A change of docstring
prose or of a `.md` file there alone takes no version.
`docs/src/contribute/2-developer.md` § *Making a new release* states its version, its turn push and
the check `Version`. § *Review* below gives its fold and its release notes.

## The merge queue

ADR 0254, § *Amendment (2026-12-14, the rows of another session)*, owns these steps. A merge queue
is open when an open issue has a title that starts with `Merge queue:`. Find it with
`gh issue list --state open --search 'in:title "Merge queue:"' --json number,title --jq '.[] | select(.title | startswith("Merge queue:")) | .number'`.
The search alone also finds a title that holds the words in another place. While one is
open, each session adds its own work to *The queue* of that issue:

- each issue that it opens, at the time that it opens the issue, except a sweep ticket;
- each pull request that it opens, in the row of the issue that the pull request closes, or in a
  new row when that issue has none.

Read the body again right before the edit, and change only your own rows. Write `another session`
in *Held by*. *Kind* follows `docs/src/contribute/2-developer.md` § *Making a new release*. Leave
*Version* empty (`—`), because the turn push of the queue sets it. The `merge-queue` skill gives the
form of the row. The queue session orders the rows and takes each one at its review.

## A stack

A stack is a chain of pull requests. Each layer shows its own diff, and the rules of `main` hold for
each layer. Use one when the upper change needs the code of the lower change, and each is a review of
its own. Three layers are the most: a push to a layer runs the CI of each layer above it, and one
run takes about two hours.

1. Open the upper pull request with the head branch of the lower one as its base.
2. Make the two a stack, bottom first:
   `gh api repos/{owner}/{repo}/stacks -H "X-GitHub-Api-Version: 2026-03-10" -F "pull_requests[]=<lower>" -F "pull_requests[]=<upper>"`.
   The answer holds the number of the stack. `repos/{owner}/{repo}/stacks/<number>/add` adds a layer
   at the top, and `…/<number>/unstack` takes the stack apart. Neither moves a branch.
3. One session owns a stack. After a change to a lower layer, rebase each layer above it and push
   with `--force-with-lease=<branch>:<sha>`, where `<sha>` is the remote head that you rebased. All
   worktrees share `refs/remotes`, so the lease without the sha passes after a fetch by another
   session, and it deletes a `same branch` commit. Force-push a layer of your own stack alone, and
   never a branch that other sessions share.
4. Keep the history of a stack linear: rebase the bottom layer onto `main`, then each layer above it,
   and merge `main` into none. Each rebased layer runs the CI again, so rebase when a conflict or a
   review asks for it, and not at each move of `main`.
5. A stack merges from the bottom up. Merge the whole stack at once when each layer is green, so that
   no layer runs the CI again after a rebase.

A layer that gets no review of its own is not a layer. Put it on the `same branch`.

## Review

Another session than the author reviews a pull request before it merges. Give it the pull request
and `CODING_STANDARDS.md`, not the conclusion of the author. It does these steps:

1. Read the diff of the layer, each issue that it closes, and the commit of each ADR that its body
   names. Note the sha of the head.
2. Check each row of `CODING_STANDARDS.md` that says review. A row with a check in CI needs no
   reader.
3. Fix each defect on the branch, or file an issue. Leave none. An issue that the review finds
   takes row B of the ladder, `same branch #<pr>`, and the pull request waits for it. On the pull
   request of a sweep batch it takes `own branch`, by row F.
4. Fold the migration notes. First apply the bullet *A bug fix is not a break* of
   `.github/instructions/julia-source-code.instructions.md` § *A design is chosen by the standing
   test*: write a page of `docs/src/next_release/` for each bug fix that it gives a page, and
   delete the page of each other bug fix. Move each text of the pull request that is still in
   `docs/src/migration.md` to a page of `docs/src/next_release/`. Then run
   `julia docs/fold_next_release.jl <version before it> <its version>` and
   `julia --project=code_health code_health/prose.jl refresh`. The step is done when
   `docs/src/next_release/` holds no page of the pull request, and its text sits under
   *From v<version before it> to v<its version>*. When a merge queue is open, its issue gives
   both versions (the `merge-queue` skill). A pull request with no migration text or no
   version has nothing to fold.
5. Write the release notes in the description, in the form of the registration comment on #50.
   The registration comments of v0.34.20, v0.34.21 and v0.34.29 there are the model. Put the notes
   in one fenced block, so that the maintainer copies them with no edit. A pull request with no
   version has no release notes:

   ````text
   Release notes:

   v0.34.22 is a patch release. It has no section in the migration guide, because no call changes and no behaviour changes in a way that can disrupt you.

   ## Bug fixes

   - #2372: the bounds of an asset give the side of its held bit in a mixed-integer model. …

   ## Maintenance

   - No name is added, removed or renamed in the public API of v0.34.21, and no keyword changes.

   Closed issues: #2372.
   ````

   The first paragraph gives the kind of the release, `patch` or `breaking`. When step 4 folded a
   section, the paragraph names it: `The migration guide holds the details under *From v0.34.21 to
   v0.34.22*.` When step 4 folded none, the paragraph says so, as the model does. The headings
   come in this order, each one only when it has an item: *Breaking changes*, *New features*,
   *Bug fixes*, *Improvements*, *Results that move*, *Maintenance*. Each item names its issue. The step is done when each section of the folded text
   and each issue that the pull request closes has an item. The check `Version` reads the first
   `vX.Y.Z` after `Release notes:` as the version of the release, so the first paragraph names it
   first. The check stays red until the turn push sets that version in `Project.toml`.
6. Record the verdict on the sha that you read, or on your push of the fixes. The body states the
   defects, the fixes, and what the review did not read:
   `bash code_health/review_stamp.sh post <pr> <sha> <success|failure> <body file>`.

Name the registration "the registration on #50" in each text of a pull request, and write the name
of the registration bot with no `@`. The bot answers each mention in a pull request with a comment
that does nothing, and a mention in a comment of an issue starts a registration. Only the maintainer
writes the mention, in the registration comment on #50.

A test that compares floating-point results takes a tolerance, not exact bits
(`julia-test-writing.instructions.md`, § *A comparison of floating-point results takes a
tolerance*). Fix a CI red of the last bits only on the branch, and see ADR 0254,
§ *Amendment (2026-12-17, a red of the last bits)*, for the merge.

Check code that repairs a problem of low precision against
`julia-source-code.instructions.md`, § *Numeric types come from the data*.

A new push keeps the verdict when the diff did not change. When it changed, review what changed, and
record the verdict again.

For each open `same branch` issue, write `Waits for #<issue>` in the body of the pull request. Change
the words to `Closes #<issue>` when its fix is pushed. When the pull request merged first, the route
of the issue is `own branch`.

## Merge

The maintainer merges each pull request into `main`. Never run `gh pr merge`, with or without `--auto`,
and never push to `main`. Open the pull request, and stop. The one exception is the session of a
merge queue to which the maintainer gives the authority to merge, in words: the `merge-queue` skill
gives its steps, and ADR 0254 § 6 its criteria.

- **A standalone pull request.** A rebase is necessary only when GitHub shows a conflict.
- **A stack.** The maintainer merges it from the bottom up.
- **A map.** The session that lands the last ticket marks the pull request ready, and it is then a
  standalone pull request.

A required check that did not finish is a wait, not a reason to bypass.
