---
status: accepted
---

# Enumerate the equation parser's callable functions instead of resolving names against `Base`

## Context

Constraint equations, Black-Litterman view strings, entropy-pooling view strings and asset-set
names are untrusted input: a config file, spreadsheet, or UI feeds them into a caller, and they all
funnel through the exported [`parse_equation`](../../src/09_ConstraintGeneration/02_LinearConstraintGeneration_b.jl).
That parser calls `Meta.parse` on the caller string and then evaluates the numeric parts of the
resulting expression in `eval_numeric_functions` — so `eval_numeric_functions` *is* the library's
trust boundary for string input.

Its original design gated call heads against a `Set` of allowed symbols and then dispatched with
`Base.invokelatest(getfield(Base, fname), args...)`. Two problems followed from that shape:

1. **The capability was the whole `Base` namespace.** The `Set` gated the *name*, but the sink still
   resolved that name against all of `Base`. Correctness of the boundary rested entirely on the
   allowlist staying perfectly in sync with the sink — two lists that had to agree.
2. **The two lists had already drifted.** `:prior` was a member of the `Set` (it is a structural
   marker naming assets/groups, expanded later by `replace_group_by_assets`) but has no `Base`
   binding. A string like `prior(2)` — all-numeric args — reached `getfield(Base, :prior)` and threw
   a raw `UndefVarError` from deep inside `Base`, rather than a typed parse error at the boundary.
   The allowlist's own docstring also omitted `:prior`, so the documented set, the enforced set, and
   the callable set were three different things.

A related defect sat at the same sink (finding 3 of the 2026-07-06 security review): numeric
literals were combined in machine `Int64` *before* the `datatype` (float) conversion downstream, so
`2^64` silently wrapped to `0`, `10^19` produced a negative bound, and `2^-1` raised a raw
`DomainError` instead of a parse error.

## Decision

**Replace the name-lookup-in-`Base` sink with an explicit `Symbol => Function` table, make that table
the single source of truth for what may be called, and handle `:prior` structurally.**

- `allowed_functions` becomes a `const Dict{Symbol, Function}` mapping each of the 16 permitted math
  functions (`+ - * / ^ sqrt cbrt exp exp2 exp10 log log2 log10 abs min max`) directly to its
  function object. Membership and dispatch are now the same list — the set of callable functions
  cannot drift from the set of allowed names, because they are literally the keys and values of one
  `Dict`.
- `eval_numeric_functions` looks the head up with `get(allowed_functions, fname, nothing)` and throws
  a typed `Meta.ParseError` when it is absent. It can only ever call those 16 functions; `getfield`
  and `invokelatest` are gone (the functions are statically known Base functions, so no world-age
  dance is needed).
- `:prior` is deliberately **absent** from the table and branched first: it stays symbolic for later
  structural expansion, and all-numeric arguments (`prior(2)`) throw a typed `Meta.ParseError`
  ("`prior(...)` takes asset/group names, not numbers") instead of the old `UndefVarError`.
- Numeric arguments are coerced to `datatype` at the point an allowlisted function is *evaluated*
  (all args numeric), so arithmetic happens in the optimiser's float domain: `2^64` →
  `1.8446744073709552e19`, `2^-1` → `0.5`. Literals that survive inside an unevaluated (nonlinear)
  subexpression are left untouched, so `2^z` still renders as `2 ^ z`.

## Considered options

- **Keep `getfield(Base, fname)`, add a guard rejecting names with no binding.** Rejected: it patches
  the `:prior` symptom but leaves the capability equal to all of `Base` and keeps two lists to sync.
- **Keep the `Set` as the gate and add a parallel dispatch `Dict`.** Rejected: it removes the
  `getfield` sink but reintroduces exactly the two-lists-must-agree drift that produced the `:prior`
  bug; one `Dict` whose keys *are* the allowlist makes drift impossible by construction.
- **Coerce every numeric leaf to `datatype` at the recursion base case** (rather than at the call
  boundary). Rejected: it re-renders integer literals inside symbolic subexpressions (`2^z` →
  `2.0 ^ z`), changing user-visible constraint strings and breaking an existing round-trip test, for
  no correctness gain — overflow only ever occurs where a function is actually evaluated, which is
  exactly where call-boundary coercion applies.

## Consequences

- Attack surface at the parser trust boundary shrinks from the whole `Base` namespace to 16
  enumerated functions; anything else fails closed with a typed `Meta.ParseError`.
- The doc/const/callable drift that produced the `prior(2)` `UndefVarError` is eliminated — there is
  one list.
- Overflowing and negative-exponent literals become correct floats instead of silently-wrong bounds
  or raw `DomainError`s. Domain crashes for genuinely undefined math (e.g. `sqrt(-1)`) are left as
  raw errors — out of scope for this change.
- The same log-hygiene fix (finding 4) reworded the "variable not found" / "row dropped" warnings in
  both `get_linear_constraints` and the drifted copy in
  [Black-Litterman views generation](../../src/10_Prior/05_BlackLitterman/01_BlackLittermanViewsGeneration.jl) to name a
  variable/equation and an asset count rather than dumping the whole universe or `ParsingResult`
  struct into logs.
- **Internal only** — no public signature changes; `parse_equation`'s contract is unchanged except
  that previously-raw crashes are now typed `Meta.ParseError`s. Carried over from item S1 of the
  2026-07-02 combined review. Regression coverage in
  [test_02_equation_parsing.jl](../../test/test_02_equation_parsing.jl).

## Amendment (2026-07-06): the fifth string→AST boundary

The original enumeration named four boundaries that all funnel through `parse_equation`. A later
review found a fifth, independent string→AST boundary the enumeration omitted:
[`parse_lens`/`expr_to_lens_chain`](../../src/17_Optimisation/02_CrossValidation/09_Base_SearchCrossValidation.jl),
which turns grid-/randomised-search hyperparameter key strings (e.g. `"opt.pe.ce"`) into
`Accessors.jl` lenses via `Meta.parse`. It does **not** share the `parse_equation` path — it is a
separate parser with a separate sink (`getproperty`/`set` on the estimator tree).

It is brought under the same discipline: the accepted expression heads are enumerated
(`.` property and `[]` index only) in `expr_to_lens_chain`, and every other head — plus a non-`Symbol`
path root — now fails closed with a typed `Meta.ParseError` instead of an untyped `error()`. Unlike
the equation parser there is no namespace lookup to shrink (the two heads are hard-coded branches, not
a `getfield`-style name resolution), so no allowlist `Dict` is warranted; the branch structure *is* the
allowlist. The echoed offending fragment (`$ex`) is caller-supplied input, not internal state, so it is
kept for debuggability and is **not** the universe/struct dump ADR 0026 warns about — a future review
should not re-flag it as a leak. Risk is boundary uniformity, not a reachable exploit: these keys are
developer-authored code, not config/UI input. Regression coverage in the `parse_lens fails closed`
testset of [test_24_cross_validation.jl](../../test/test_24_cross_validation.jl).

## Amendment (2026-12-23)

Issue #3010 lets the user write the precision of a number in the equation. Two rules join the
allowlist, and neither one runs a macro.

- **`//` reads as `/`**, so the table keeps its 16 names. The numbers are in `datatype` when the
  function runs, and `A//2` is the term `A / 2` with its coefficient. A name `//` in the table would
  evaluate `1//3` alone, and `A//2` would become the name of an asset.
- **A macro call is a literal or an error.** `Meta.parse` gives a macro call for `big"0.3"` and for an
  integer that does not fit in 64 bits. `read_literal_macro` reads the text of `@big_str`,
  `@int128_str` and `@uint128_str` with `tryparse`. Any other macro, a literal with a suffix, or a
  text that is no number, raises a `Meta.ParseError`. Before, the parser took each of them for the name of an asset.

A plain decimal stays a `Float64`, as in Julia, also under a wider `datatype`. **Rejected:** a field
`datatype` in the estimators, because the expression can state the precision by itself.

## Amendment (2026-12-24), from [#3030](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/3030)

An entropy pooling view can apply a function to prior values, such as `A == sqrt(prior(A))`. The
maintainer ruled the meaning on 2026-12-23: a view evaluates the prior, and then applies the function.
The table of this ADR is the only source of the functions, and nothing runs `eval`.

- **The parser keeps the function as the text of one term.** It cannot give a value, because it does not
  know the prior. `term_name` writes the numbers of the text, so that a second parse reads each one
  back exactly. `Int64`, `Float32` and `Float64` keep their own text, and every other type and `Inf`
  become a `big` literal. A `NaN` is refused, with an `ArgumentError` that names the view. Only a term that holds a `prior(...)` reference takes this form, so the text
  of every other term is as before.
- **`prior_term_form` reads the form, and `prior_term_value` gives the value.** The first writes
  reference `k` as `prior(k)`, because `Meta.parse` reads `prior(BTC-USD)` as a difference, and walks the
  tree. The second runs only for a row that is kept ([ADR 0125](0125-a-view-row-that-names-a-departed-asset-is-dropped-whole.md)).
  A leaf is a number or a reference, and a call is a name of the table with a count of arguments
  that the function takes. Any other tree raises an `ArgumentError` that names the view. `B*prior(A)` is
  such a tree: it holds a posterior term.
- **A group is summed before the function acts.** `prior(g)` is the sum over the members in a view with
  no function, so `sqrt(prior(g))` is the root of that sum. A reference to a pair of groups holds one
  value for each spanned pair ([ADR 0079](0079-a-group-pair-view-is-one-row-per-spanned-pair.md)), and
  the function acts on each value. Two references with different numbers of pairs raise, also when one
  of them holds one pair, because a group pair has one value for each of its positions.
- **The value of the full term is real and finite**, or a `DomainError` names the term, the view and the
  prior values. `log(prior(A))` at a negative prior value can only fail, so it does not depend on
  `strict`. A part of the term can be infinite, as in `min(1/prior(A), 2)` at zero.

| Alternative | Why not |
| --- | --- |
| Apply the function to each member of a group | `prior(g)` then means one thing alone and another thing inside a function. |
| Keep the refusal of #3016 | The user computes the prior a first time by hand to write the number, and the number goes stale with the data. |
| Give the parser the prior | The parser also serves the linear constraints and the Black-Litterman views, which have no prior value to read. They still refuse `prior(...)`. |
