---
name: merge-queue
description: Keep the merge queue of PortfolioOptimisers.jl - the queue issue that orders the open releases, the turn push of each pull request, its merge and its registration when the maintainer gives that authority, the judgement queue, the subagents and the handover. Use when the maintainer hands a session a merge queue, at the takeover of a queue from a handover comment, or before you open a new queue issue.
---

# Keeping the merge queue

[ADR 0254](https://github.com/dcelisgarza/PortfolioOptimisers.jl/blob/decisions-and-research/docs/adr/0254-a-merge-queue-lands-one-release-at-a-time-by-the-rulings-of-the-maintainer.md)
owns each rule that this skill applies, and § *N* below names its sections. The `land-work` skill
owns the route, the review, the fold and the release notes of one pull request.
`docs/src/contribute/2-developer.md` § *Making a new release* owns the steps of a release.

## Start or take over

1. Read the last handover comment on the queue issue. It replaces every earlier one. With no queue
   issue, open one with the body of § *The body of the queue issue* below, and the route `no code`.
   Start its title with `Merge queue:`, because other sessions find the queue by that title
   (ADR 0254, § *Amendment (2026-12-14, the rows of another session)*).
2. Read the authority that the maintainer gave in words in this session: to merge, to register, to
   rule. With no words about the merge, the maintainer merges, and you stop at the turn push
   (ADR 0254 § 6.1).
3. Read the progress files and `git status` of the worktrees that the handover names. A subagent of
   the old session that still runs belongs to the old session (§ 7.3).
4. Do the census of the open issues (§ 4.5):
   `gh issue list --state open --limit 500 --json number,title,labels`. Compare each issue that is
   not a sweep ticket with the rows. Give each missing issue a row, or a line in *Not in the queue*
   when the maintainer ruled it out.
5. Write a comment on the queue issue that says that you hold the queue, and change the state line
   of the body.

## The body of the queue issue

Read the body again right before each edit (§ 1.3). Change only the rows that you hold.

```markdown
**Lands on:** no code

**State (<date> <time> UTC):** `main` = <sha> = v<version>. <one line: what runs, what is next>.

**Handover (<date> <time> UTC):** <link to the handover comment>. It replaces every earlier one.

The method is in the `merge-queue` skill and ADR 0254.

## The queue

| # | PR | Issue | Kind | Version | Head | Test | Review | Next step | Held by |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

## Judgement queue

| Judgement | Pull request | Issue | Option built | State |
| --- | --- | --- | --- | --- |

## Rulings

- **<subject> (maintainer, <date>):** <the ruling, one short clause>.

## Not in the queue

- #<issue>: <why, with the ruling of the maintainer>.
```

*Kind* is `patch`, `break` or `no version`. *Version* is a target until the turn push sets it
(§ 2.2). Order the rows in four groups (ADR 0254, § *Amendment (2026-12-17, the order of the
rows)*): the open pull requests, a ready one first (§ 2.3); the fixes that an open pull request
found or needs, the most severe first; the other fixes, the easiest first; the features, the
smallest pull request first. A ruling of the maintainer on one row wins.
Another session adds a row for each issue and pull request that it opens (ADR 0254,
§ *Amendment (2026-12-14, the rows of another session)*, and `land-work` § *The merge queue*), with
`another session` in *Held by*. Keep that row, put it in order, and take it at the review.

## The work on one pull request

Do the first step that is not done. Write a comment on the queue issue at each push (§ 1.4).

1. **Build.** Fix each issue that the build finds on the branch, with a test that fails without the
   fix (§ 4.1, § 4.2). File an issue that has no relation to the queued work, and leave it (§ 4.3).
   Table each judgement and build the favoured option (§ 5.1). Add the row of the judgement to
   *Judgement queue*, and write it into the description and the issue (§ 5.2).
2. **Review.** Do `land-work` § *Review*. The review folds the pages and writes the release notes.
   A subagent prepares the body of the stamp, and the session posts it (§ 6.7).
3. **Turn**, when the pull request before it merged (§ 3):
   1. Change the base of a stacked pull request to `main`.
   2. Merge `origin/main` into the branch. Keep the version of the pull request on a conflict of the
      `version` line, then set the next version after `main` (§ 2.1).
   3. Do step 3 of the developer guide § *Making a new release*: the heading of the folded section,
      the first paragraph of the notes, the prose refresh, the scan of the docstrings, `test_90`.
   4. Read the release notes against the public interface of the last release (§ 3.4).
   5. Run the gates that § 3.2 and § 3.3 name. Load the `run-tests` skill first.
   6. Push once, when § 3.1 lets you. Run `bash code_health/review_stamp.sh carry <pr>`. When it
      says that the patch changed, review what changed, and record the verdict again.
4. **Merge**, only with the authority of § 6.1 and the criteria of § 6.2. Else stop here, and say
   in the comment that the pull request is ready. The turn waiver also covers a parent that is red
   only on tests that a fix commit of the branch fixes. Those tests, and each test file that
   reaches the changed lines, must run green locally on the new head. See ADR 0254,
   § *Amendment (2026-12-14, a red that a fix commit fixes)*.
   A parent on `main` whose checks still run, with no red check, counts as green. Add the fix of a
   later red of `main` to the queue as a row at once. See ADR 0254,
   § *Amendment (2026-12-14, a pending parent)*.
   A parent that is red only on the last bits of a result, fixed on the branch by a tolerance or a
   portable premise, needs no new whole `Test` run. See ADR 0254,
   § *Amendment (2026-12-17, a red of the last bits)*.
   1. Write the squash body to a file: the release notes block, from `Release notes:` to
      `Closed issues: …`. For a pull request with no version, the commit messages (§ 6.3).
   2. `grep -n -i 'co-authored-by\|generated with' <file>` prints nothing.
   3. `gh pr merge <pr> --squash --admin --match-head-commit <sha> --subject "<title> (#<pr>)" --body-file <file>`.
      For the base of a stack, use the endpoint `merge-async` (§ 6.4):
      `gh api -X PUT repos/{owner}/{repo}/pulls/<pr>/merge-async -f merge_method=squash -f merge_action=direct_merge -F bypass_rules=true -f sha=<head> -f commit_title=<subject> -F commit_message=@<file>`,
      then read `…/merge-async/<uuid>` until it says `merged`.
5. **Register**, right after the merge, when the tag of the version before it exists (§ 6.5).
   Post the comment on #50 in the form of the earlier registration comments there: the register
   line, an empty line, then the text of the squash body. Write the handle of the bot in that
   comment alone (§ 6.6).
6. **Record** the merge and the registration in the row and in a comment. Then start the turn of
   the next row.

Do not watch a CI run (§ 7.4). Start other work, and read the run when it ends.

When a run or a subagent holds the next step, wait by § 7.5:

1. Do the next step that does not depend on it, in this order: a step of another row, the body of a
   review, a build that fits the computer (§ 8.1), the text of a handover.
2. With no step left, and a long wait, hand over. A wait is long when a run has more than one file
   left under coverage, a subagent has sent no report, or the maintainer must answer. Finish each
   merge, push and registration in flight, write the progress of each row to the queue issue, and do
   § *Hand over*. The next session then starts with a warm cache.
3. In a short wait, keep the turn open by the wait of the `run-tests` skill. In a long wait, do not
   wait and read the run again in a loop of calls. Hand over by item 2.

## Judgements

Keep each row in *Judgement queue* until the maintainer asks for the rows (§ 5.5). Do not ask with
AskUserQuestion during the run. When the maintainer asks:

1. Mark as decided each row that a precedent, a ruling or a measurement settles (§ 5.4). On an ask
   for every choice, ask those too (§ 5.6).
2. Ask each open row with the code before and after, and the cases that each option makes work or
   breaks. Order the options from your highest preference to your lowest. The first option is your
   recommendation: end its label with `(Recommended)`, and give the reason in one line. Name the
   option built, and say why when it is not the first (ADR 0254, *Amendment (2026-12-16, the
   order of the options)*). For each
   option, give one line for each axis that it changes, each with a short example: correctness
   first (an input and its result), then architecture, performance, maintenance, testability,
   ergonomics and Julia idiom (a call, a field, or a measured time or size). When a small gain on
   a higher axis costs a large loss of code quality on the lower axes, the option is a judgement:
   weigh the two, and say so. Correctness is never traded, and it is paramount: an option that is
   wrong or less exact in a case ranks below every correct option.
3. Move each ruled row to *Rulings*, with its date. Add the work that a ruling starts to *The queue*
   as a row (§ 5.7).

## Subagents

Read the computer before you start each subagent, and start it only when it fits (§ 8.1):

1. Run `nproc`, `grep MemAvailable /proc/meminfo` and `cat /tmp/po-julia-slots/slot-*.pid`
   (`PO_JULIA_SLOT_DIR` can name another folder). Each slot file whose PID is alive is a run of a
   session that loads the package now.
2. Start a heavy subagent, one that loads the package, when the runs are fewer than half of
   `nproc`, and when `MemAvailable` less 2.5 GB for each heavy subagent that runs stays at 5 GB or
   more.
3. Start a light subagent, one that loads no package, while `MemAvailable` is above 5 GB.

A count that the maintainer names for this session wins. Give the next ready merge the first slot.
Choose the model of each subagent by `CLAUDE.md` § *Parallel sessions*. Start a turn, a rerun of
gates or tests, and a takeover that finishes the listed steps of a progress file as
`subagent_type: gate-runner` (sonnet). Start a build that needs a design, and a review, as
`general-purpose` with `opus`.

Do not call `EnterWorktree` while a subagent runs. It blocks every subagent, also one in its own
worktree. Make the worktree of a subagent with `git worktree add` before you start it.

Each brief states (§ 8.2):

- the worktree, the branch and the base, and that the subagent leaves the worktree in place;
- rules § 4.1 to § 4.3 and § 5.1 to § 5.3, in words;
- no merge, no `review_stamp.sh post`, no CI watch, no handle of the registration bot, no
  `Co-Authored-By` line in a block of release notes, and no line of a commit message that starts
  with `#`;
- the progress file, `$CLAUDE_JOB_DIR/tmp/progress-<worktree>.md`, with one line after each step;
- the checkpoint (§ 8.3): after each step, run `python3 -I ~/.claude/hooks/usage-near-limit.py`
  when that script exists. On `CHECKPOINT`, write the measurements, the findings and the next step
  to the progress file, and make a local `WIP:` commit that it never pushes;
- the report: the commits, the push, what ran with its counts, what did not run and why, the
  issues filed or closed, the judgements for the maintainer or "none", and the next step.

When a subagent stops, start a new one on its worktree. Point it to the progress file, `git status`
and `git log`. Record the result of each subagent on the queue issue when it arrives (§ 8.3).

## Hand over

Hand over after one summary of the context, or after six hours on the queue (§ 7.2), or at a long
wait (§ 7.5). Wait for a point with no merge, push or registration in flight.

1. Post a handover comment on the queue issue:
   - the head of `main` and its version, and the state of the last registration;
   - a table of each open pull request: version, head, review, what it waits for;
   - the steps of each, in order, with each command and each file of notes;
   - each open issue of § 4.4, with its route and its state;
   - each judgement that the maintainer did not rule;
   - the rules of the session: the authority that the maintainer gave, and each count or limit
     that the maintainer named.
2. Point the handover line of the body to the comment.
3. End the turn with a `needs input:` line that asks the user for a new session.
4. After that, relay the reports of your running subagents alone. Tell them to stop at a safe point,
   commit locally and report. Take no judgement (§ 7.3).

## Close the queue

When the active pull requests merged (§ 1.5):

1. Check that the `Docs` run of `main` is green after the last merge.
2. Remove the worktrees of the merged pull requests. Read each before you remove it.
3. Close the queue issue with a comment that lists each issue that stays open on its own route.
