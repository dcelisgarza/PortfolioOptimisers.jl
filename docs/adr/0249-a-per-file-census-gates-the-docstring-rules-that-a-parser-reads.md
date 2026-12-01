---
status: proposed
---

# A per-file census gates the docstring rules that a parser reads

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
conform to the standard, in their prose and in their structure. The sweep ticket of that file,
[#638](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/638), records an `/unslop`
pass and a self-audit. Five causes let the text through:

1. **Most rules had no Gate.** `test/test_26_docs.jl` checks that a section is present, the
   citations, the aliases and `math_dict`. Of the order of the sections, it checks only that
   `# Validation` comes before `# Returns`. It reads no rule of the summary sentence, no section
   name, no `# Related` link and no repeated field description. The prose rules had no Gate at all.
   A rule with no Gate holds only while every contributor remembers it.
2. **The writer judged its own pass.** The session that wrote a docstring also did the pass and the
   self-audit. A review by the same session does not see the patterns of its own text.
3. **A later commit got no pass.** A commit that adds a docstring to a swept file is not a sweep
   ticket, and nothing asked it for the pass.
4. **The examples broke the rules.** The abstract-type template of the standard wrote "should",
   "In order to" and "seamlessly". The reference docstrings, which the standard tells a session to
   read in place of a worked example, held 12 counted breaks, and the table said that "a Gate holds
   the target". A session copies the style of the text that it reads.
5. **The Authority of the patterns is absent.** The `unslop` skill that the standard cites is not
   installed ([#2413](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/2413)), so a
   session applied rules 27, 28 and 32 with no text of them.

Measured on `main` at `aeb0842e06`, the reader of this ADR counts 10,600 breaks in 414 of the source
files. `06_CalibrationRules.jl` holds 337 of them: 79 sentences that open with "So", 135 uses of
"site", "occupant", "route" and "slot owner", 63 sentences of more than 25 words, 30 bold sentences
used as headings, 9 defences of the design such as "for two reasons", and 9 breaks of structure.

## Decision

**1. A census reads the docstrings, one row per source file.** `code_health/docstrings.jl` reads
every docstring and field docstring of `src/` and `ext/`, and every value of the docstring
dictionaries except `ref_dict`. `test/test_90_docstring_census.jl` is the Gate. The baseline is
`code_health/docstrings_baseline.toml`, with one row per file, as ADR 0171 chose for the pages:
parallel rewrite tickets each edit their own row, and a library total is one number that two
sessions lower to two values.

**2. A count can fall and cannot rise. A file at zero carries no row.** A file that a rewrite takes
to zero stays at zero, and a new docstring in it meets every counted rule. A row that names no file
fails, so a rename moves its row.

**3. The columns are the rules that a parser can read and that no other test reads.**

- From ASD-STE100: a sentence of more than 25 words, a paragraph of more than six sentences, the
  modal verbs that the specification forbids, and a semicolon.
- From the `unslop` skill: the lexical rules 7, 8, 9, 13, 19, 23, 26 and 31, with the patterns of
  `code_health/prose.jl`, which the census includes. Rule 16 counts a bold label and a bold
  sentence that opens a paragraph.
- From a new section of the standard, *A docstring states its unit, and does not argue for it*: a
  sentence that opens with "So", "Thus", "Hence" or "Therefore", the phrase "for two reasons" and
  its kin, the words of a history, and the four private words "site", "occupant", "route" and
  "slot owner".
- From *The summary sentence*: a link or a citation in the first sentence of a type docstring, a
  first sentence of more than 120 characters, a filler opener, and a type docstring that does not
  open with `TYPEDEF`.
- From *What each section holds*: a top-level section that the standard does not name, a
  `# Related` bullet with no link, and a docstring whose sections break the order that the
  standard states.
- From *When a field description may be prose*: a prose field description that another field
  carries word for word.

A column that reads a judgement, such as an `-ing` form, a passive verb or the phrase "and not",
counts too many correct sentences, and the census leaves it out. The rules that `test_26`,
`test_41`, `test_61`, `test_71`, `test_74` and `test_83` read stay theirs.

**4. Each Unit of the table of reference docstrings is at zero.** The census reads the table from
the standard, so a new row is held from the commit that adds it. The template of the standard
follows its own rules.

**5. The four private words join the docstring census, not the `mechanism` pattern.** The
`mechanism` pattern of `code_health/prose.jl` holds at zero over every string literal of `src/`,
through `test/test_74_source_citation_census.jl`, with no baseline. The four words have 712 uses
today, so they take a column with a baseline.

**6. The rewrites are sub-issues of #2410, one for each child map of #404.** Each rewrite runs
`docstrings.jl scan` on its files before and after, pastes the rows, and another session reviews
the docstrings. The census lands first, so each rewrite measures what it removed.

## Considered options

**A swept file at zero now.** Rejected for the reason of ADR 0169: most swept files carry a count
today, and the build would be red on the day the census lands. The ratchet gives the same end state
file by file.

**Widen `code_health/prose.jl` to a fifth corpus.** Rejected: the pages and the docstrings follow
two standards with different rules, ASD-STE100 and the structure rules reach only the docstrings,
and one baseline over both would mix two kinds of row. The docstring census includes the page
reader for its patterns, so the two cannot drift.

**Add the structure columns to `test/test_26_docs.jl`.** Rejected: that file loads the package and
gates presence, and its ratchets are library-wide counts. A per-file row needs a reader that loads
no package, and one reader for one baseline keeps a rewrite session to one scan.

**A census that reads the diff of a pull request.** Rejected: a diff census has no state that a
reader can open, and it misses text that a rebase moves. A per-file ratchet holds the same line.

## Consequences

**Every commit that changes a docstring runs one more census.** The full measure takes about five
seconds and loads no package. `code_health/gate_stamp.sh` names it for every change under `src/`
and `ext/`, and for a change to its baseline, to its two readers `code_health/docstrings.jl` and
`code_health/prose.jl`, or to the docstring standard, which holds the table of reference
docstrings.

**A docstring that a later commit adds to a rewritten file meets the counted rules.** The third
cause of #2410 is closed for those rules. The rules that no parser reads still hold by review, and
the standard now states that another session reads the pass.

**The baseline empties as the rewrites land.** Its rows are the work list of the rewrite
sub-issues of #2410.

## Amendment (2026-12-01, the turn push of a release)

Decision 2 lets no change raise a row. Each pull request into `main` that changes `src/` or `ext/`
is one release (ADR 0240), and its turn push merges `main`. A docstring that the pull request
changes can then count more than its row, and the census turns red. The maintainer chose to paste
the row, not to rewrite the docstring at the turn push (#2340, #2472).

1. **The turn push of a release raises a row.** After the merge of `main`, it runs
   `julia --project=code_health code_health/docstrings.jl scan` on the files under `src/` and
   `ext/` that its pull request changes. It pastes each row that rose into
   `code_health/docstrings_baseline.toml`, and it runs `test/test_90_docstring_census.jl`.
2. **No other change raises a row.** The rewrite sub-issues of #2410 take the counts down later.

§ *The prose follows ASD-STE100*, *The Gate*, of
`.github/instructions/julia-docstrings.instructions.md` owns the rule. Step 3 of § *Making a new
release* in `docs/src/contribute/2-developer.md` points to it.
