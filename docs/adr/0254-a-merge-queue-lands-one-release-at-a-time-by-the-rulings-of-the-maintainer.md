---
status: accepted
---

# A merge queue lands one release at a time by the rulings of the maintainer

## Context

Each pull request that changes the code of the package is one release (ADR 0240, § *Amendment
(2026-11-30)*). Each squash merge moves `version` on `main`, so the next pull request conflicts on
that line. It needs one merge of `main` and one `Test` run of about three hours after the pull
request before it merges. The releases are serial.

The issue #2340 held the order of the open releases from 2026-11-26 to 2026-12-11, from v0.34.15 to
v0.56.2. Many sessions worked it one after the other, and each handed the queue over to the next.
The maintainer gave the rules of the queue as rulings on that issue. The sessions recorded more
rulings outside the repository: the merge and the registration, the review stamp of a turn, the
count of the subagents, the handover. The body of the issue grew to 188 kB, and a ruling that one
session recorded did not always reach the next session.

On 2026-12-08 the maintainer asked to turn this way of work into a skill (#2717). A skill states no
rule of its own (`CODING_STANDARDS.md`, the row of the skills), so each rule needs an owner. This ADR
owns the rules of the queue. The `merge-queue` skill under `.claude/skills/` gives the order of the
work and links each step to a section here.

## Decision

### 1. The queue issue holds rows

1. **One issue.** The maintainer opens a queue issue when the open releases must merge in an order.
   Its route is `no code`. Its body holds the rows alone: a state line, the line of the last
   handover, the tables *The queue* and *Judgement queue*, the list *Rulings* and the list *Not in
   the queue*. This ADR and the skill hold the method, so the body repeats no rule.
2. **A row is held.** A session holds a row before it works on that pull request, and it names
   itself in the column *Held by*. It edits only the rows that it holds. Another session does not
   edit a branch that a live session holds.
3. **A body changes under you.** Read the body again right before each edit
   (`gh issue view <queue> --json body`). Another session can change it while you work.
4. **A push gets a comment.** At each push, write a comment on the queue issue: the pull request,
   the new head, what you did, and the next step.
5. **The end.** The queue issue closes when its active pull requests land (maintainer, 2026-12-10).
   An issue with no pull request stays open on its own route. A draft pull request does not hold
   the queue.

### 2. The order of the releases

1. **The version.** Each pull request holds its own version in `Project.toml`: the next patch after
   the version of `main`, or the next minor for a break. A bug fix is not a break
   (`.github/instructions/julia-source-code.instructions.md` § *A design is chosen by the standing
   test*). A child takes a version above the version of its base. On a conflict of the `version`
   line, keep the version of the pull request.
2. **The version comes in the turn push** (maintainer, 2026-11-26). The version of `main` moves at
   each merge, so a version that a pull request sets before its turn is wrong again at the next
   merge. A push of the version before the turn costs a CI run and gives nothing.
3. **A ready pull request merges first** (maintainer, 2026-12-05). A pull request with no open build
   and no open judgement merges before one that still waits, and the versions follow that order. A
   pull request that is not ready does not hold the queue (maintainer, 2026-12-03).
4. **Docs and examples land in a tagged version** (maintainer, 2026-12-08). The tagged docs must
   hold the new examples and the new guide entries. A pull request of examples or of guide entries
   takes the next patch and its registration, or it merges into the branch of a queued pull request
   whose release notes name its issues.
5. **A stacked pull request.** Do not press Merge on a pull request whose base is another branch.
   The merge goes into that branch.

### 3. The turn of a pull request

The turn starts when the pull request before it merged. The developer guide,
`docs/src/contribute/2-developer.md` § *Making a new release*, owns the steps of the release:
the fold, the release notes, the merge of `main`, the scan of the docstrings, and the registration.
This section owns what the queue adds.

1. **No hold before a push when the parents were green** (maintainer, 2026-11-30, the review of
   #2385 and the turn of #2429). The parents of a turn are the old head of the pull request and
   `main`. Of the runs of `main`, the last one that finished counts. When a run of the code of the
   head finished green, push the turn at once, also while a later run is pending. When no run of
   that code finished green yet, do not push: the push cancels the run, and a reviewed pull request
   then has no green run at all.
2. **The gates of a turn push** (maintainer, 2026-11-27: "why are you running so many tests?").
   When the merge of `main` changes no code of the branch, run the four fast gates (size,
   complexity, perf and expansion, as the `sweep-conform` skill runs them), `test_26` and the
   censuses that `code_health/gate_stamp.sh reach` names. Waive the JET, doctest and coverage
   stamps, and cite the green CI runs of the old head in the reason. A merge of `main` that brings
   no file under `src/`, `ext/`, `test/` and no prose runs no gate (maintainer, 2026-12-01).
3. **A merge of `main` that brings code.** When `main` gained code since the old merge base
   (`git diff --stat <old base> origin/main -- src ext test`), it is not prose alone. Run locally
   the files that failed before and the tests of the code that the merge brings, and state whether
   a `Test` run of the pull request itself finished green.
4. **The notes against the public interface.** At the turn, read the release notes against the
   public interface of the last release. A turn found a new interface method with no fallback on a
   type that the release before made public (#2367): a break that its notes did not name. Fix such a
   defect on the branch.
5. **A red `main`** (maintainer, 2026-12-05: "ci on main is red the fix can be part of another pr").
   The fix of a red `main` gets no pull request of its own. Its reviewed commit rides the next turn
   push, which runs a new `Test` in any case. Find the cause from the versions of the packages in
   the logs of the last green run and of the first red run of `main`.
6. **Known reds that are not a defect.** A red Docs preview with `! [rejected] HEAD -> gh-pages
   (fetch first)` after a green build is a race of two preview pushes. The `CLEAN` state of GitHub
   lags a merge into `main`, so test a conflict with `git merge-tree --write-tree origin/main <head>`.

### 4. What a review or a build finds

1. **It is fixed on the branch** (maintainer, 2026-12-03 and 2026-12-04). An issue that the review
   of a queued pull request, or the build of a queued feature, finds is fixed on that branch, by the
   session or subagent that found it. Its route is `same branch #<pr>` (ADR 0240, § *Amendment
   (2026-12-02, an issue that a review finds)*), or `map #<map>` for a map. The fix is a commit of its
   own, with a test that fails without the fix.
2. **A coverage fix tests behaviour** (maintainer, 2026-12-04, #2358). A test that only covers the
   lines does not count. The test checks the behaviour of the covered lines, so a wrong version of
   those lines makes it fail. Show it: change the line, and see the test fail.
3. **The scope** (maintainer, 2026-12-02: "i only want to fix the ones from the pr chain we are
   landing"). The queue fixes the issues that the reviews and the builds of its pull requests open,
   and each issue that the maintainer names. An issue with no relation to the queued work, such as
   a sweep ticket, is filed only.
4. **The list of open issues** (maintainer, 2026-12-03). The session keeps a current list of every
   open issue of the queue: the issue of each queued pull request, each open ticket of a map in the
   queue, and each issue that a review or a build found, with its route and its state. Sweep
   tickets are not in the list.
5. **A census at a takeover** (maintainer, 2026-12-08: "check the recent issues as some have fallen
   through"). An issue that a ruling or a review names is not a row. At a takeover, compare each
   open issue that is not a sweep ticket with the rows. Give each missing issue a row, or a line in
   *Not in the queue* when the maintainer ruled it out of the queue.

### 5. A judgement call

1. **It never blocks** (maintainer, 2026-12-04: "anything that needs a judgement should be evaluated
   based on our design axes and i can give judgement with your help later on"). The session or
   subagent compares each viable option on the axes of the standing test: architecture,
   maintenance, ergonomics, Julia idiom, and performance, measured when it can differ. Precedent
   comes first. It builds the option that the axes favour, and it records the question, the table,
   the option built and the cost of a change.
2. **It never holds a merge** (maintainer, 2026-12-05: "collect what i have to judge in their pr and
   the issue, i will judge the queue later"). A pull request merges with the favoured option built.
   A later ruling that differs is a later change. The judgement goes into the description of the
   pull request, into its issue, and into a row of *Judgement queue*.
3. **Only a design of source code goes to the maintainer** (maintainer, 2026-12-04). The session
   decides a choice about tests, docs, release notes or coverage on the same analysis, and reports
   it. Only a hard one of these goes to the maintainer.
4. **Filter first** (maintainer, 2026-12-07). A choice that a precedent, a ruling or a measurement
   settles is decided. It is recorded, not asked.
5. **Show the rows only when the maintainer asks** (maintainer, 2026-12-07: "keep future judgements
   in the queue until i tell you i can judge them"). Words of approval at a takeover, such as "can
   pass judgement", let the session make its own calls by item 1. They do not ask for the rows. A
   bare "i can judge" asks for them.
6. **The form of a question** (maintainer, 2026-12-07 and 2026-12-08). Each question gives a short
   example of the real code before and after, and the cases that each option makes work or breaks,
   not only the axes. When the maintainer asks for every choice, ask every choice that a build
   tabled, the ones that a precedent settles too, with the built option first.
7. **A ruling.** The row moves to *Rulings* with its date. The work that a ruling starts joins *The
   queue* as a row (maintainer, 2026-12-05: "keep new rulings in the queue").

### 6. The merge and the registration

1. **The authority.** The maintainer merges each pull request into `main` (`CLAUDE.md` § *Parallel
   sessions*). The maintainer can give the session of a queue the authority to merge and to
   register, in words, in that session (maintainer, 2026-12-02). That authority stands for the
   merges of that queue whose criteria below hold (maintainer, 2026-12-09: "i give you permission to
   merge as long as the necessary conditions and waivers are met"). It is no authority for other
   work.
2. **The criteria.** The `Review` status is success on the head, and each check is green. Three
   waivers alone let a merge go past a check that is not green:
   - **A turn push** (maintainer, 2026-12-06: "we can bypass ci if the parents were green or we
     know ci will be green deterministically"). Each parent is green, or red only on a known red that
     the merge fixes. The files that the merge changed run green locally. No check of the new head is
     red.
   - **A known flaky red** (maintainer, 2026-12-04, #2540 and 2026-12-05, #2610). The red is a test
     that `main` fails too and that the pull request does not reach. Ask the maintainer once, then
     merge.
   - **The coverage ratchet** (maintainer, 2026-12-07: "if the line is covered locally
     deterministically, we can assume it will be covered in ci"). A local `--coverage` run of the
     targeted files shows the line covered at the head.

   Never merge past another red check. Do not watch a full rerun to learn what the first run
   showed.
3. **No trailer of an agent reaches `main`** (maintainer, 2026-12-02 and 2026-12-14). The squash
   subject is `<title of the pull request> (#<pr>)`. The squash body of a release is the block of
   release notes of the description alone. The squash body of a pull request with no version is its
   commit messages, with each `Co-Authored-By:` line and each "Generated with Claude Code" line
   removed. A commit on a branch keeps its trailer.
4. **The base of a stack.** `gh pr merge` refuses a pull request that is part of a stack. The
   endpoint `merge-async` merges it, with each open pull request below it.
5. **The registration** (maintainer, 2026-12-02: "the julia registrator needs a version to be
   registered before it's able to register the next"). Register right after the merge, by the
   comment on #50 that the developer guide gives. The registry pull request of the version before
   it must be merged first: its tag exists. Until then, do not merge the next release, because the
   registration reads the head of `main` when it runs. A version that skips a version is refused.
6. **The name of the bot** (maintainer, 2026-11-30 and 2026-12-04). The handle of the registration
   bot goes only in the registration comment on #50. In each other text, write "the registration on
   #50". A mention in a pull request gets a reply that does nothing. A mention in a comment of an
   issue starts a registration: a handover of #2340 did so on 2026-12-04.
7. **The review stamp of a turn** (2026-12-08). The permission classifier of a session can refuse a
   stamp that a session posts on its own turn, as a review of its own work. A subagent prepares the
   body of the stamp and does not post it. The session posts it when the criteria hold. When the
   classifier refuses, the session asks the maintainer once, and does not post it by another route.

### 7. The session of the queue

1. **A takeover.** A new session starts from the last handover comment. It does the census of
   § 4.5, and it reads the progress files of the subagents of the old session.
2. **A handover** (maintainer, 2026-12-02: "make sure the handover knows when it's gone for too long
   and asks for a fresh session"). A session hands the queue over after one summary of its context,
   or after six hours of work on the queue. It hands over at a point with no merge, push or
   registration in flight. The handover comment replaces each earlier one, and the line of the last
   handover in the body points to it. It lists each open item with its next step, each open issue of
   § 4.4, each judgement that the maintainer did not rule, and the rules of the session. After a
   summary, each later step costs more context, and details of the earlier work get lost.
3. **The old session.** After the handover, the old session only relays the reports of its running
   subagents (maintainer, 2026-12-05). It takes no judgement. It sends an answer that it got to the
   new session.
4. **No CI watch** (maintainer, 2026-11-27 and 2026-12-01). The session and its subagents do not
   watch a CI run. They read the result of a run when it ends.

### 8. The subagents

1. **The count follows the computer** (maintainer, 2026-12-14: "it should use a heuristic by
   checking each computer's specs"). The queue gave fixed counts: three, then a fourth for light
   work, then two. Each fitted one host at one time, and no count fits each computer. Before the
   session starts a subagent, it reads the computer:
   - **A heavy subagent** loads the package: a test file, a JET run, a coverage run or a doctest
     run. It starts only when one more run fits the rule of `code_health/julia_slot.jl`. The runs
     of all sessions are fewer than the cap of the slots: half of the CPU threads, or
     `PO_JULIA_SLOTS`. `MemAvailable` less `PO_JULIA_RUN_GB` (2.5 GB) for each running heavy
     subagent stays at `PO_JULIA_MIN_FREE_GB` (5 GB) or more.
   - **A light subagent** loads no package: it reads code, edits prose, edits the tracker or runs a
     short probe. It starts while `MemAvailable` is above the floor of 5 GB.
   - **The maintainer can name a count** in words for one session. That count wins.

   The slot driver queues each run that loads the package, so a count that is too high makes a run
   wait, not fail. High usage does not cut the count (maintainer, 2026-12-06: "prioritise the
   merges that are ready"): the work of the next ready merge starts first.
2. **The brief.** Each brief of a build or a review states: the worktree, the rules of § 4 and § 5,
   no merge, no post of a review stamp, no CI watch, no handle of the bot, the checkpoint of item 3,
   and the form of the report. The report holds the commits, the push, what ran with its counts,
   what did not run, the issues filed or closed, and the judgements for the maintainer.
3. **A checkpoint** (maintainer, 2026-12-06: "i wouldn't like to lose progress"). Only what is on
   disk survives a stop at a usage limit. A subagent appends its state to a progress file after each
   step. Near the limit, it also writes its measurements and its next step, and it makes a local
   `WIP:` commit, which it never pushes. A stopped subagent is not resumed: a new subagent continues
   from its worktree and its progress file. The session records the result of each subagent on the
   queue issue when it arrives.

## Considered options

- **The method stays in the body of the queue issue.** Rejected. The body grew to 188 kB, every
  session edited it, and a rule that a session recorded outside it did not reach the next session.
  An issue has no review and no history of its rules beside the edits of its body.
- **The rules go into the skill.** Rejected. A skill gives the order of a procedure and links the
  owner of each rule (`CODING_STANDARDS.md`). A rule in a skill has no reason beside it.
- **An amendment of ADR 0240.** Rejected. ADR 0240 decides the route of one change. The queue
  decides the order of many releases and the work of the session that keeps it. ADR 0240 has eleven
  amendments.
- **The rules go into the developer guide.** Rejected. A contributor reads that guide to make a
  release. The queue is the work of the maintainer and of the sessions that the maintainer starts,
  and its rules come with dates and reasons. The guide keeps the steps of a release and points
  here.

## Consequences

- The `merge-queue` skill gives the order of the work of a queue session, and links here.
- A new queue issue holds rows alone. #2340 closed on 2026-12-11, and its body stays as history.
- `docs/src/contribute/2-developer.md` § *Making a new release* names the queue issue in place of
  #2340.
- `CLAUDE.md` keeps "Never merge a pull request into `main`", and points to § 6.1 for the one
  exception.
- A new ruling of the maintainer about the queue is an amendment of this ADR, and the skill changes
  in the same change.

## Amendment (2026-12-14, the rows of another session)

The maintainer asked on 2026-12-14, in the session of #2771, that each issue that a session opens
joins the open merge queue (#2786). Before, only the queue session added rows, at the census of
§ 4.5, so the work of another session reached the queue late, as "another session, no push yet".

1. **The title.** The title of a queue issue starts with `Merge queue:`. A session finds an open
   queue by that title.
2. **The rows of another session.** While a queue is open, a session that is not the queue session
   adds a row for each issue that it opens, at the time that it opens the issue. A sweep ticket
   gets no row (§ 4.4). When the session opens a pull request, it writes the pull request in the
   row of the issue that the pull request closes, or adds a row when that issue has none. It writes
   `another session` in *Held by*, and it changes only its own rows (§ 1.2, § 1.3). *Kind* follows
   `docs/src/contribute/2-developer.md` § *Making a new release*. *Version* stays empty (`—`),
   because the turn push sets it (§ 2.2).
3. **The queue session** keeps such a row, puts it in order by § 2.3, and takes it at its review.

The `land-work` skill, § *The merge queue*, gives the steps of another session, and the
`merge-queue` skill gives the steps of the queue session.

## Amendment (2026-12-14, the wait)

The queue session of #2780 waited in many calls of five minutes for a coverage run and for a JET
run, and it had no other work to start. A wait that long lets the prompt cache go cold, and each
later call then costs more. The maintainer ruled: "if it's waiting for too long on something it
should finish up what it can or do a handover". This adds § 7.5. § 7.2 and § 7.4 stay, and § 7.5
adds a third point of a handover to the two of § 7.2.

### 7.5 The wait

A **wait** is the time while the next step of a row needs the end of a test run, a JET run or a
subagent, or an answer of the maintainer.

1. **Fill the wait.** While a run or a subagent runs, the session does the next step that does not
   depend on it. The order is: a step of another row, the body of a review, a build that fits the
   computer (§ 8.1), the text of a handover.
2. **End a long wait with a handover.** When no such step is left and the wait is long, the session
   finishes each merge, push and registration in flight. It writes the progress of each row to the
   queue issue, and it hands over by § 7.2. The next session then starts with a warm cache. The old
   session relays the reports of its subagents by § 7.3. A wait is long when one of these is true:
   - A run has more than one file left under coverage.
   - A subagent has sent no report.
   - The next step needs an answer of the maintainer.
3. **A short wait keeps the turn open, and a long wait does not.** In a short wait, the session
   waits on its run by the rule of the `run-tests` skill, in calls of 270 seconds, so that the cache
   stays warm. In a long wait, a call that only waits and reads the run again is not a step. Each
   such call reads the whole context, and the handover of item 2 replaces it.

### Verification

The `merge-queue` skill, § *The work on one pull request*, gives the steps of § 7.5. The ADR has no
census.

## Amendment (2026-12-14, a red that a fix commit fixes)

The `Test` run of #2790 at da1fd592 was red on three censuses alone (#2803). The fix commits of the
branch fixed them, and the turn push came after them. The first waiver of § 6.2 covers a red that
the merge fixes, and here a commit of the branch fixed it. The maintainer ruled in the queue session
of #2780 (#2804). #2790 merges by the turn waiver when `main` is green and no check of its new head
is red.

**The turn waiver also covers a red that a fix commit fixes.** A parent of the branch can be red on
tests that a commit of the branch then fixes. The waiver holds when those tests, and each test file
that reaches the lines that the fix commits change, run green locally on the new head. The other
conditions of the waiver stay: the parent on `main` is green, and no check of the new head is red.

The `merge-queue` skill, § *The work on one pull request*, step 4, names the case.

## Amendment (2026-12-14, a pending parent)

The pull request #2793 was ready while the `Test` run of its parent on `main`, b8c1e88e, still ran.
`main` was the green 89a11d9e, then #2790, which merged by the turn waiver, and #2796, a change of
text alone. The maintainer ruled in the queue session of #2780 (#2805). #2793 merged before that
run ended.

**A pending parent with no red check counts as green.** For the turn waiver of § 6.2, a parent on
`main` is green when no check of it is red. This holds also while a check still runs. If a check of
`main` turns red later, the queue session adds a row for its fix at once (§ 1).

The `merge-queue` skill, § *The work on one pull request*, step 4, names the case.

## Amendment (2026-12-16, the order of the options)

**The options of a question go in the order of preference** (maintainer, 2026-12-16: "you are not
telling me what the recommendations are when giving me your judgements, please make sure to specify
them going forward", and "order them in order of highest level of preference to lowest"). This
replaces "with the built option first" in § 5.6.

1. The first option is the one that the session recommends. Its label ends with `(Recommended)`,
   and its description gives the reason in one line: the precedent, the ruling, the measurement or
   the axis that favours it.
2. The other options follow from the highest preference to the lowest.
3. The question names the option built. When the build chose another option than the one that the
   session now recommends, the question says both, and why they differ.
4. A row that a precedent decides (§ 5.4) names its precedent, and the recommendation is that
   precedent.
5. **Each option shows its result on the design axes** (maintainer, 2026-12-16: "i assume the
   options are still evaluated on the design axes, if those details can be included with short
   examples i'd appreciate it, that should also be a rule"). For each option, the question gives
   one line for each axis that the option changes, in the order of importance that the standing
   test gives: correctness, architecture, performance, maintenance, testability, ergonomics and
   Julia idiom. The order is not strict: a small gain on a higher axis that costs a large loss
   of code quality on the lower axes is weighed and tabled as a judgement, and correctness is
   never traded. Testability and the order joined the standing test on the same day. Each line has
   a short example: a call, a field, a type, an input and its result, or a measured time or size.
   Performance gives a measurement when the options can differ, else it says that they do not
   differ. An axis on which no option differs is named once, as equal. This replaces the list of
   axes in § 5.1.
6. **Correctness comes first, and it is paramount** (maintainer, 2026-12-16: "correctness as well,
   that is paramount"). The first line of each option is correctness: does it give the right
   result in every case, and is it exact? The example is an input and the result that the option
   gives. An option that gives a wrong result in a case that another option gets right, or a less
   exact result, ranks below every correct option, whatever its other axes. Only among options that
   are equally correct do the other axes set the order.

   For example, for an option that keeps a forward:

   - Correctness: equal. Both forms walk the same fields and give the same frames.
   - Architecture: one walk, with the specialised method in front of it.
   - Performance: 4.98 µs and 1,856 B for each walk, against 7.5 µs for the defaulted form.
   - Ergonomics: no change for a caller. `field_frames(x, path, refit)` stays.
   - Julia idiom: rule 5 of the forward survey asks for a defaulted argument, so the forward is an
     exception that the survey lists.

The `merge-queue` skill, § *Judgements*, step 2, names the order.

## Amendment (2026-12-17, a red of the last bits)

The `Test` run of #2866 (5 h 9 min) failed at one line, `test/test_08_moments.jl:3804`: an exact
assert that a mean rounds, which the last bits of a sum decide, and so a machine decides. The
maintainer ruled in the queue session of #2780 (#2898): "you can add a tolerance and be done with it".

**A red that is only a miss of the last bits needs no new whole `Test` run.** The waiver holds when
the branch fixes the red with a tolerance or with a premise that picks its data on the machine that
runs it, the test files that reach the fix run green locally on the new head, and no check of the new
head is red. The rule of the tolerance is in `.github/instructions/julia-test-writing.instructions.md`,
§ *A comparison of floating-point results takes a tolerance*.

The `merge-queue` skill, § *The work on one pull request*, step 4, names the case, and the
`land-work` skill, § *Review*, points to it.

## Amendment (2026-12-17, the order of the rows)

The maintainer asked on 2026-12-17, in the queue session of #2780 (#2915): "i think we should edit
the merge-queue skill to prioritise prs, superseded by fixes depending on the severity of the
problem, then new fixes unrelated to an existing pr based on how easy they are, and finally new
features based on how big a pr they would make". Before, § 2.3 ordered the rows by readiness
alone, and it gave no order to a row that has no pull request.

**The rows go in four groups, in this order.** A ruling of the maintainer on one row wins over the
group of the row.

1. **The open pull requests.** § 2.3 orders them: a ready pull request first.
2. **The fixes that an open pull request found or needs**, the most severe problem first. Such a fix
   has the route `same branch`, `stacked on` or `own branch after` a pull request of the queue.
3. **The new fixes with no relation to an open pull request**, the easiest first.
4. **The new features**, the smallest pull request first. An ergonomics change and a performance
   change that adds no defect fix go in this group.

A row moves to group 1 when its pull request opens. A tie in a group goes to the older issue.
This replaces the order by § 2.3 alone in § *Amendment (2026-12-14, the rows of another
session)*, item 3. § 4.3 still holds for the branch: a fix of group 3 or a feature of group 4
gets its own branch and pull request, and it does not ride the branch of another row.

**The measure of each order:**

- **Severity**, from the most severe:
  1. a wrong result with no error: a wrong number, a lost constraint, a solve that reports success
     on a wrong model;
  2. a raise, a crash or a refusal on a valid input;
  3. a cost: time, memory or allocations;
  4. a text: a docstring, a message, a page, a tool or a gate.

  In one level, a defect on a default path goes before a defect on an opt-in path.
- **Ease**: a settled design before one that needs a ruling, then the smallest expected diff.
- **Size**: the expected lines of the pull request, its source, tests and docs together.

The `merge-queue` skill, § *The body of the queue issue*, names the order.
