---
name: run-tests
description: Run PortfolioOptimisers.jl test files, coverage runs and gates the way CI and the push guard read them - the machine slots, the targeted tests, the coverage rules and the gate stamps. Use before running any test file, a coverage run or a code_health gate.
---

# Running tests, coverage and gates

`CLAUDE.md` § *Running Julia* points here. Test files, doctests and the `code_health/` gates run
in a fresh bare process, not in a kaimon REPL. The `run-doctests` skill owns the doctests, and the
`sweep-conform` skill gives the order of the gates before a push.

- **A run that loads the package queues for a machine slot.** The test, doctest, JET and
  Expansion Bound drivers wait for a free slot and free memory (`code_health/julia_slot.jl`), and a
  `SLOT wait` line names the holders. Shut down your own kaimon REPL before a full doctest run or a
  JET run. A probe that needs the test dependencies starts its REPL in the test folder of the
  worktree.
- Run **targeted** `test_*.jl` files for the area you changed with
  `julia -t 1 --project=test test/run_files.jl --done=<path> test_X.jl …`, as a background Bash
  command. It runs each file after the `init_code` preamble of `test/runtests.jl`,
  prints one `RESULT` line per file, and writes the verdict to `<path>` when it ends. The header of
  `test/run_files.jl` explains every option. Rerun a failure that only CI shows with `--ci`.
- **Run the targeted files in one call, once.** Put each targeted test file and each census in one
  `run_files.jl` call: each call loads the package again and waits for a slot. When the change
  adds code under `src/` or `ext/`, give that call `--coverage=<absolute dir>`. A coverage run
  records the stamp of each green file as a plain run does (`record_gate` in `test/run_files.jl`),
  and the `coverage` stamp too, so a plain run of the same files before it repeats the work.
- **Wait on a run by its PID file, and give each run a new `<path>`.** A wait that starts before
  the driver does reads the files of the earlier run at that path. The driver writes its PID to
  `<path>.pid` at the start, so keep the turn open with
  `timeout 270 tail --pid=$(cat <path>.pid) -f /dev/null`, and repeat the call until `<path>`
  exists.
- **A targeted test is one whose result the change can alter.** Trace from the changed code to the
  test files that assert a value passing through it, add the file of the new test, and add the
  censuses that read what the commit touched. `bash code_health/gate_stamp.sh reach` names the
  prose censuses that read the changed texts, docstrings and `.md` pages included. A change of the
  code under `src/` or `ext/` also needs `test_91_positional_parameter_census.jl`, which checks
  each method that reads a struct by the position of a type parameter, and
  `test_93_boxed_capture_census.jl`, which refuses a closure that boxes a captured variable. Both
  load the same packages, so put both in the one call. When `test_91` fails after a field
  or a parameter moved, follow `.github/instructions/julia-source-code.instructions.md`
  § *A bound on a type parameter by its position is guarded by a census*. The push guard
  refuses the push until a green run of each one records its stamp. A file that only names a changed type is not
  targeted. After a rebase, run `bash code_health/gate_stamp.sh check`. Rerun the files it names
  that your change reaches, and paste the `drop` line it prints for the rest.
- **Every line that your change adds to the code is covered before the push.** Run the targeted
  files with `--coverage=<absolute dir>`. Each `PATCH` line names an added line that CI reads as a
  miss, also in a method that no test calls. Test it, or exempt it (ADR 0082). The push guard asks
  for the `coverage` stamp that a clean run records (#1912).
- **A coverage run stands for every line that a later edit does not reach.** After an edit that
  follows a coverage run, such as the fix of a red file or a test for a `PATCH` line, rerun with
  `--coverage` only the test files that the edit reaches, scoped to the directory of the edited
  source file. Keep the verdicts of the earlier run for the other files. The driver records no
  stamp for a run that measures part of the change, so when the two runs together leave no
  `PATCH` miss, record it with `bash code_health/gate_stamp.sh waive coverage <reason>`, and
  name both runs in the reason.
- If a session hangs, shut it down and start a new one. Do not try to recover it.
