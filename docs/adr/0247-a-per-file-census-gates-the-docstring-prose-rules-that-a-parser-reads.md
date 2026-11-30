---
status: proposed
---

# A per-file census gates the docstring prose rules that a parser reads

## Context

[ADR 0169](0169-the-docstring-standard-gains-the-unslop-pass-and-a-swept-file-owes-it.md) made the
`/unslop` pass the fourth condition of the sweep of
[#404](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/404), and its decision 7 gave
the rule no Gate. The ASD-STE100 rule of the docstring standard came later, also with no Gate.
ADR 0169 rejected a lexical census "for now", and it said that the per-page census of
[#1220](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1220) "can widen to
docstrings once it exists". ADR 0171 built that census for the pages.

[#2410](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/2410) reports that docstrings
of swept files, for example those of `src/11_UncertaintySets/06_CalibrationRules.jl`, do not
conform to the standard. The sweep ticket of that file,
[#638](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/638), records an `/unslop`
pass and a self-audit. Three causes let the text through:

1. **The writer judged its own pass.** The session that wrote a docstring also did the pass and the
   self-audit. A review by the same session does not see the patterns of its own text.
2. **A later commit got no pass.** A commit that adds or changes a docstring in a swept file is
   not a sweep ticket, and nothing asked it for the pass.
3. **No part of either rule had a Gate.** A rule with no Gate holds only while every contributor
   remembers it.

Measured on `main` at `aeb0842e06`, the reader of this ADR counts 9,638 breaks in 412 of the source
files, 335 of them swept. `06_CalibrationRules.jl` holds 328 of them: 79 sentences that open with
"So", 135 uses of "site", "occupant", "route" and "slot owner", 63 sentences of more than 25 words,
30 bold sentences used as headings, and 9 defences of the design such as "for two reasons".

## Decision

**1. A census reads the docstring prose, one row per source file.**
`code_health/docprose.jl` reads every docstring and field docstring of `src/` and `ext/`, and every
value of the docstring dictionaries except `ref_dict`. `test/test_90_docstring_prose_census.jl` is
the Gate. The baseline is `code_health/docprose_baseline.toml`, with one row per file, as ADR 0171
chose for the pages: parallel rewrite tickets each edit their own row, and a library total is one
number that two sessions lower to two values.

**2. A count can fall and cannot rise. A file at zero carries no row.** So a file that a rewrite
takes to zero stays at zero, and a new docstring in it meets every counted rule. A row that names
no file fails, so a rename moves its row.

**3. The columns are the rules that a parser can read, and no more.**

- From ASD-STE100: a sentence of more than 25 words, a paragraph of more than six sentences, the
  modal verbs that the specification forbids, and a semicolon.
- From the `unslop` skill: the lexical rules 7, 8, 9, 13, 19, 23, 26 and 31, with the patterns of
  `code_health/prose.jl`, which the census includes. Rule 16 counts a bold label and a bold
  sentence that opens a paragraph.
- From a new section of the standard, *A docstring states its unit, and does not argue for it*: a
  sentence that opens with "So", "Thus", "Hence" or "Therefore", the phrase "for two reasons" and
  its kin, the words of a history, and the four private words "site", "occupant", "route" and
  "slot owner".

A count of 26 words is a mark that a reader can check, and the specification states it. A column
that reads a judgement, such as an `-ing` form, a passive verb or the phrase "and not", counts too
many correct sentences, and the census leaves it out.

**4. The four private words join the docstring census, not the `mechanism` pattern.** The
`mechanism` pattern of `code_health/prose.jl` holds at zero over every string literal of `src/`,
through `test/test_74_source_citation_census.jl`, with no baseline. The four words have 712 uses
today, so they take a column with a baseline.

**5. The rewrites are sub-issues of #2410, one for each child map of #404.** Each rewrite runs
`docprose.jl scan` on its files before and after, pastes the rows, and another session reviews the
prose. The census lands first, so each rewrite measures what it removed.

## Considered options

**A swept file at zero now.** Rejected for the reason of ADR 0169: 335 swept files carry a count
today, and the build would be red on the day the census lands. The ratchet gives the same end
state file by file.

**Widen `code_health/prose.jl` to a fifth corpus.** Rejected: the pages and the docstrings follow
two standards with different rules, ASD-STE100 reaches only the docstrings, and one baseline over
both would mix two kinds of row. The docstring census includes the page reader for its patterns, so
the two cannot drift.

**A census that reads the diff of a pull request.** Rejected: a diff census has no state that a
reader can open, and it misses text that a rebase moves. A per-file ratchet holds the same line.

## Consequences

**Every commit that changes a docstring runs one more census.** The full measure takes about five
seconds and loads no package. `code_health/gate_stamp.sh` names it for every change under `src/`
and `ext/`, and for a change to its baseline.

**A docstring that a later commit adds to a rewritten file meets the counted rules.** The second
cause of #2410 is closed for those rules. The rules that no parser reads still hold by review, and
the standard now states that another session reads the pass.

**The baseline empties as the rewrites land.** Its rows are the work list of the rewrite
sub-issues of #2410.
