---
applyTo: "src/**/*.jl, ext/**/*.jl"
---

# Julia Source Code Guidelines for PortfolioOptimisers.jl

This file owns the rules for the code under `src/` and `ext/`. [`src/CLAUDE.md`](../../src/CLAUDE.md)
lists the main ones, one line each, with a link to the section here that owns it.

## A design is chosen by the standing test

**The standing test.** Pick the form that improves the code most by architecture, performance,
maintenance, testability, ergonomics and Julia idiom, weighed in the order of importance below.
When the effect is not clear, a measurement decides. The maintainer ruled the test on
2026-11-13 (#2072), and it holds for every change and every addition. Each ruling of § *A wrapper is for convenience or for a dispatch
problem* and of § *A function returns a defined type or a plain tuple, not a named tuple* applies
it, and § *The simple form wins* applies it to a layer that a change adds.

**Testability is an axis of its own** (maintainer, 2026-12-16). A form is testable when a test can
reach each of its paths and fails when the path breaks. A unit that takes its inputs as arguments
is testable alone. A closure that captures a JuMP model, or a branch that only a whole pipeline
reaches, is not. Rank a form on testability apart from maintenance.

**The axes go in an order of importance** (maintainer, 2026-12-16): correctness, architecture,
performance, maintenance, testability, ergonomics, Julia idiom. When two axes pull apart, the axis
that comes first wins. The order is not strict (maintainer, 2026-12-16: "we want good, high
quality code"). When a small gain on a higher axis costs a large loss of code quality on the
lower axes, weigh the two, and table the choice as a judgement. Correctness is never traded.
Ergonomics and Julia idiom come last, because a better architecture improves them too.
§ *Correctness wins over convenience* below states the rule on correctness.

**Correctness wins over convenience.** The design that is mathematically and internally
consistent wins over the design that keeps an interface. Give a fix the form that the mathematics
and the precedents of the library state, and change with it every site that the same mechanism
reaches.

- **A break is not a cost.** A breaking change to an interface, a public verb among them, is the
  cost of the better form. It is not a reason to take a weaker design, and it is not by itself the
  maintainer's decision. Legacy and inertia are never a reason: a released spelling, a public
  name, the count of the callers or the size of the break does not keep a design that a better one
  replaces. A released number that moves is the same cost.
- **Name the break.** State it in the commit and in `docs/src/next_release/<feature>.md`, where a
  user reads it. The page is one change: a `@meta` block with its `Description` alone, one H1 with
  the label `(@id migration-next-<feature>)`, and the text, with no relative link and no footnote.
  It says "before" and "now", and names no version. A pull request that changes `version` folds the
  pages into `docs/src/migration.md`, and no other change adds to that guide. A correction of its
  text is permitted, such as a link that a rename moves. A docstring states the current behaviour
  alone.
- **A change with no effect on the functionality takes no page and no version.** A change of the
  CI, of the docs or of the tools is one. Its commit states it.
- **A bug fix is not a break.** A fix that makes the code do what its documentation states, such
  as an option that a path ignored or a number that was wrong, ships in a patch release and not
  in the next `v0.x`, also when it changes the API. The commit states it. It takes a page
  `docs/src/next_release/<feature>.md` only when it changes the API so that a call that worked
  before it now raises or needs another form, or when it changes a behaviour in a way that can
  disrupt the user, such as a number that moves in a way that a user acts on. A fix that only
  corrects a result takes no page, and the release notes of its version say that the release has
  no section in the migration guide. The maintainer ruled this on 2026-12-02 (#2490).
- **Forms that trade one advantage for another go behind types.** The rule holds for every kind of
  choice: a formulation of a risk measure, an estimator of a moment, an algorithm, a rule that
  computes a quantity. When two or more forms are each better on some case, such as a solver, a
  size, the robustness of a statistic, or the cost against the precision, the library offers each
  one behind a type of its own, and the user picks it. The most correct or exact form is the
  default. The precedents are `QuadraticRiskExpression` and `SOCRiskExpression` of `Variance`, the
  moment estimators, the families of algorithms of the risk measures, and the Exact Fit Rules of
  `AbstractExactFitRule`. The rulings of #2643, #2750 and #2799 apply the rule to forms that they
  add: a diagnostic Exact Fit Rule, the climb and the pilot of `OracleIntensity`, and the two forms
  of the exceedance row of the robust CVaR. A form that is worse on every case, or that restores a
  wrong old rule, is removed and is not kept behind a type. The maintainer ruled this on 2026-12-14
  (#2799, #2809).
- **An ADR binds by the reason that it states.** When that reason is a definition and not
  mathematics, correct the ADR with the fix, as `docs/adr/README.md` states. #1908 is the case:
  `RateRadius` and `RateSignificance` read the count of their siblings, against an amendment of
  ADR 0138.
- **Ask the maintainer only when the mathematics and the precedents leave two designs open.**
  #1900 is the case: both cross-sectional solve verbs return the residual count of their fit.

## Estimator, Algorithm, and Result Roles

These three abstract hierarchies are the base of the library. A correct design keeps their roles apart.

- **Estimators** (`<: AbstractEstimator`):
  - An estimator faces the user. It holds algorithms, other estimators, or both, as fields.
  - An estimator is the entry point of a computation. Every high-level API function accepts an estimator.
  - An estimator can read data, such as a returns matrix, and give results or transformed data.
  - **An estimator never holds a Result in a field.** The type bound of the field enforces the rule, not a check at run time. Put precomputed structure on the Result type. A Partial Fit State is the one exception: a Result that no consumer reads, held in a field bound to `Option{<:AbstractPartialFitState}`. That bound is the enforcement, and it still refuses every other Result ([ADR 0106](https://github.com/dcelisgarza/PortfolioOptimisers.jl/blob/decisions-and-research/docs/adr/0106-a-partial-fit-state-is-the-one-result-an-estimator-holds.md)).
  - Example: `Covariance`, `EmpiricalPrior`, `Denoise`.

- **Algorithms** (`<: AbstractAlgorithm`):
  - An algorithm is an internal dispatch mechanism. A user-facing API never calls it directly.
  - It changes or specialises the behaviour of the estimator that holds it.
  - It must not hold data. It holds only the parameters that tune its behaviour.
  - Example: `FullDeviation`, `DownsideDeviation`, `SpectralDenoise`, `Newton`.

- **Results** (`<: AbstractResult`):
  - A function that reads an estimator returns a result when the output needs a type of its own, for example when it holds several arrays or metadata.
  - A result can be the input of a later computation. Where this makes sense, a function must dispatch on both the estimator type and the result type, and the method on the result returns it unchanged, as § *Multiple Dispatch* shows.
  - A user-facing function never needs a result as an argument. A result is an optional shortcut in place of an estimator.
  - § *A function returns a defined type or a plain tuple, not a named tuple* states when a function returns a result, and how the result type is named.
  - Example: `LowOrderPrior`, `Clusters`, `AbstractOptimisationResult`.

## Type Definitions

- **Abstract types.**

  - Always prefix the name with `Abstract`, as in `AbstractCovarianceEstimator`.
  - Give each one a docstring that explains its role in the type hierarchy.
  - List related types in the `# Related` section.
  - When a subtype must implement specific methods, state them in an `# Interfaces` section, as the docstring guide says.

- **Struct types.**

  - Use `@concrete` from `ConcreteStructs.jl`. It writes the type parameters, so you do not write the `struct MyType{T1, T2}` boilerplate.
  - Do not bound a type parameter in the header of a struct that `@concrete` can write, neither as `struct MyType{T1 <: Real}` nor as a `@concrete` field `x <: Real`. Bound the argument of the inner constructor instead (see *Constructor Pattern*). A bound in the header is a bound that every signature that names the type must meet. Inference can fail on it, or take a long time. `test/test_75_concrete_struct_census.jl` gates the rule and holds each exception with its reason.
  - A struct that `@concrete` cannot write, because its parameters reach a parametric supertype or two fields share one, declares its parameters by hand. A recursive struct is such a case: a field that holds a node of the same type takes the parameters of the node itself, as `left::Union{Nothing, ClusterNode{T, H}}` does. With `@concrete`, the type of a node would hold the shape of its subtree, so each new tree would be a new type, and each method that reads a tree would compile again. Such a struct bounds a parameter in the header when the bound is better to have than not (#2432): an `AbstractArray{T}` bounds its parent as `A <: AbstractArray{T}`, so that no instance states an element type that its parent does not hold. The same census holds each such struct with its reason.
  - **The common instance of a struct wastes no padding (#1754).** Julia lays out the fields in the order of their declaration. It aligns each field to the alignment of its type, so a narrow field before a wider one gets padding. A `Bool` before an `Int` or a pointer costs seven bytes.
    The common instance is the one that the keyword constructor builds from its defaults. Put its 8-byte fields first, and put its narrow fields together after them: `Bool`, `Int32`, `Float32`, a small isbits struct. Julia rounds the size of a struct up to its largest alignment, so a struct with one narrow field loses the same bytes in every order, and its narrow field can go anywhere. A field that holds a singleton, such as `nothing`, takes no bytes and never breaks the alignment, so it can go anywhere too.
    In the order that wastes no byte, keep a field next to the fields it relates to, then next to the fields of its category. The positional constructor follows the field order, and a new order of the fields is not a breaking change. `test/test_80_struct_layout_census.jl` gates the rule on every struct that has a constructor with no arguments.
  - Use `DocStringExtensions.TYPEDEF` in the docstring header for struct types.
  - Document every field with an inline `"$(field_dict[:key])"` string. The `# Fields` section shows the fields through `$(DocStringExtensions.FIELDS)`.
  - Call `@define_pretty_show(TypeName)` directly after any new struct that the REPL must show in a readable form. Every estimator, algorithm and result is such a struct.
  - Declare each new name as § *A user-facing name is declared without approval* states.

## A type name is spelled in full words

A type name spells each of its words in full: `MinimumCovarianceDeterminant`, not
`MCDCovariance`, and `ExpWeightedMean`, not `EWMean`.
A function whose name starts with a capital letter and that builds a preset of a type, such as
`ExpWeightedMomentum`, takes the words of that type. A name takes the long words that the library
already uses for the same concept: `ValueatRisk`, `Maximum`, `Optimisation`, `Configuration`.
The Online Selection Rule of `GLOSSARY.md` is the precedent: its struct takes the full name of the
algorithm, and the acronym goes in the docstring (#2769).

Three kinds of short form stay:

- **The published name of a method.** `MMCovariance` (the MM-estimator of robust statistics),
  `SCovariance`, `FastS`, `DetS`, `PCA`, `PPCA`, `DBHT`, `LoGo`, `KFold`, the `ARCH` family, the
  norms `L1`, `L2`, `Lp` and `LInf`, the `JuMP` names, `PValue`, `KMeansAlgorithm`, the `MIP`
  names and `NaNWarmup`.
- **A name of the literature or of the mathematics that the maintainer ruled on.** `DetMCD`,
  `FastMCD`, `GerberIQ` (Informational Quality), the HAC names such as `HacState`,
  `OptimEntropyPooling`, `ExpEntropyPooling`, `H0_EntropyPooling` and its siblings, the `K`,
  `Eps` and `Mu` symbols of the uncertainty algorithms, `ROrder`, `PreorderTreeByID` and `TopK`.
- **The prefix `Exp` of `ExpWeightedMean` and its siblings**, the long form that the library
  uses for "exponentially weighted".

An acronym that `GLOSSARY.md` defines, such as `MCD`, `EW` or `IC`, names an exported type only
through a `const` alias in `src/23_Aliases.jl`, and the type keeps the long name. An alias can be
shorter than the name it replaced when it stays unambiguous, as `MCDCov` is. A `const` that names
a `Union` is not a type, and it keeps its short form: the aliases of
`src/01_Base/08_TypeAliases.jl`, such as `VecNum`, and a dispatch union such as
`QuadSecondMomentFormulations`. When it spells the name of a member, it takes the new name of that
member, as `Num_VecNum_VectorScalar` does.

`test/test_92_type_name_census.jl` gates the rule. It refuses a type name, or the name of an
exported function that starts with a capital letter, that holds a word of its `SHORT_FORMS` list
outside its keep list. It also refuses an abstract type whose name does not start with `Abstract`.

## A field name says the role of its value

A field takes the name of the role that its value plays in the struct, and two fields with the
same role have the same name. The type of the value already says that it is an algorithm, so the
name says what the algorithm decides: `deviation`, `norm`, `formulation`, `rule`, `stat`
(#2882, #2948). A keyword of a constructor or of a function follows the same rule.

- **A slot of a number or of a rule** takes the name of the quantity that the rule computes:
  `radius`, `intensity`, `max_k`, `strength`.
- **A rule for a case** takes the name of the case: `exact_fit`, `joint_fit`, `relist`.
- **`alg` stays** where the members compute the same quantity by another procedure, as `alg` of
  `sort` does, and for a clustering algorithm.
- **`val` or `vals` stays** where the struct holds one payload and its type names it, such as
  `Threshold(; val)`.
- **`args` and `kwargs` stay** where the struct forwards them to one external function.
- **A symbol of a formula stays** where the docstring states the formula: `r` and `l` of the
  robust measures, `c1` to `c3` of `SmythBrobyCovariance`.
- **`flag`, `kind` and `method` are not field names.** A choice between two rules is a type and
  not a `Bool`, and its field takes the name of the role.
- **A pair `x1`, `x2` of an exported struct** needs a reason of the same form: a symbol of a
  source, a norm or an order. In every other case each field takes the name of its own role.
- **A limit** takes the prefix `min_` or `max_`, and a pair of bounds takes `lb` and `ub`. A
  value that is equal to the limit is inside it, and a docstring states each exception. The suffixes "lo"
  and "hi" name a value that clips, or the ends of a search inside the code.

`test/test_94_field_name_census.jl` gates the rule, with a keep list for each generic name.

## A slot of a value or of a rule holds the rule by default

Where a slot takes a rule, or where its default comes from another field of the struct, the default is
a rule that the slot shows. It is not `nothing` with the formula in a branch or in a method on
`Nothing`, because a reader of the call then cannot see the rule or change its parameters (#2923).

- **The slot takes a value or a rule**, for example `max_k::Union{Integer, Function, SquareRootClusterCeiling}`.
  One private helper with two arms, `resolve_value(slot, args...)`, resolves it: a value comes back
  unchanged, and a rule is called with `args`. A slot with a family of rules, such as a scaler or a
  previous-weights source, keeps the verb of its family.
- **The default is a callable struct that owns its parameters**, such as
  `HalfLifeWarmup(; factor = 1, rounding = RoundNearestTiesUp)`. A parameter that only the rule
  reads is a field of the rule, and not a second field or a keyword of the owner.
- **The field keeps the rule**, as `PowerSubsetSize` does in `SubsetResampling`, and the reader
  resolves it. A later change of a field that the rule reads, such as one by a search, then moves
  the value too. Resolve in the constructor only where a kernel or an online step pays for the
  call, or where the resolved value is itself what the caller reads, as the tail weights of
  `OrderedWeightsArrayRange` are.
- **A check on the slot is a method.** A shared check, such as `assert_gt0` or
  `assert_nonempty`, has an arm for a rule that checks nothing. No constructor tests the slot with
  `isa`.
- **`nothing` stays** where it means that a step does not run or that the caller states no value:
  no clamp, no floor, no limit. It also stays on a slot that takes a number alone and is sized from
  the data of the call, such as `ohf` of `MaximumRatio`. ADR 0222 owns that rule.

Test the default against the formula that it states, to the bit, and test that a stated value still
wins. Review holds this rule: a signature does not show whether a `nothing` skips a step or hides a
formula, so a census cannot separate the two.

## Capability Catalogue (required for every new public-facing addition)

The **Capability Catalogue** lists every concrete type on the Choice Surface and every exported function. It is the user-facing inventory of what the package can do (see ADR 0040).

**When you add a new type or exported function, you must also place it in `docs/capability_catalogue.jl`.** This step is not optional. `test/test_26_docs.jl` fails if a name on the Choice Surface is absent, and CI runs that test on every PR that touches `src/`. A concrete type that the package declares is on the surface when it is a leaf subtype of `AbstractEstimator`, of `AbstractAlgorithm` or of `AbstractCovarianceEstimator`, or when it is an export under its own name. A Result and an error are not on the surface. `choice_surface_names` in `docs/generate_capability_catalogue.jl` states that rule once.

- **New type on the choice surface.** Add a `Cap(:YourType)` to its group. Pick the group by the *job it does*, not by the file that holds it.
- **New type that the library constructs for itself.** A marker or other internal type that no caller writes is not a choice. List it in `NOT_A_CHOICE` with the reason `:internal`, and do not catalogue it. It keeps its docstring and its API page.
- **New exported function.** Add a `Cap`, or name it in the `Prose` of a section, where a prose `@ref` counts as catalogued. If it is not a user-facing capability, list it in `NOT_A_FEATURE` with one of the reasons `:alias`, `:base_overload`, `:trait` or `:internal`.
- **Do not write a description.** At build time, the catalogue takes the one-line description of each entry from the first sentence of its docstring, so the repo holds exactly one description of each type. Pass `label` only where the docstring reads worse in a bullet, for example when all the children of a group repeat the same prefix.
- **An export or a type that you remove.** Remove its `NOT_A_FEATURE` or `NOT_A_CHOICE` entry too. Both checks run in both directions, so a stale exemption fails as well.

The descriptions come from the docstrings. So the convention for the summary line of a docstring decides the text of this page, as well as the text of the API reference.

## Constructor Pattern

The library uses a strict **inner/outer constructor split** for all structs:

- **Inner constructor** (positional arguments, type assertions, validation):
  - It takes concrete positional arguments and no keyword arguments.
  - It does all the validation, with `@argcheck` or the shared `assert_*` helpers.
  - It calls `new{typeof(arg1), typeof(arg2), ...}(arg1, arg2, ...)` explicitly.
  - It writes each value of `new` out, and it never splats the values, as `new{...}(fs...)` does (#3055). Julia counts the arguments of each `new` when it lowers the struct, and it counts a splat as no argument. It then takes the fields of the struct as possibly undefined. So it stores no value of a type with a pointer field inline: each value takes one allocation, also as a field of another struct. The type parameters can come from a tuple `fs` of the fields, as `new{map(typeof, fs)...}(arg1, arg2, ...)`. A struct with many fields, such as `CrossSectionalFactorPrior`, writes `new{fieldtypes(typeof(fs))...}`. `map` over a tuple that is long enough to be a `Base.Any32` is not inferred, and `fieldtypes` is. `test/test_80_struct_layout_census.jl` gates the values on every struct of `src/` and `ext/`.

- **Outer constructor** (keyword arguments, default values):
  - It takes keyword arguments with default values.
  - It does any more validation that compares several fields and that the inner constructor cannot do, because the struct does not exist yet.
  - It calls the inner constructor.

A lens write through `Accessors.set`, a `rebuild_struct` and a search candidate call the positional constructor, so a check in the keyword constructor alone does not run on them (#2197). A view that cannot break a rule of its source value can take an inner method of its own with no check, with the reason in a comment, as `UniverseSets(sets, dict)` does (#3139). A form that the keyword constructor converts, such as a `Symbol` that becomes a `Val`, takes an inner method of its own that converts and checks it. A check is kept out of the inner constructor only when the fold of one observation builds the type through it and the check costs as much as that fold, as the scan for finite values of a moment state does. The census in `test/test_05_tools.jl` reads each keyword constructor from the parsed source, and it names each such exception with its reason.

```julia
@concrete struct MyEstimator <: AbstractEstimator
    "$(field_dict[:ce])"
    ce
    "$(field_dict[:oow])"
    w
    function MyEstimator(ce::StatsBase.CovarianceEstimator, w::Option{<:ObsWeights})
        assert_nonempty_nonneg_finite_val(w, :w)      # shared validation helper
        return new{typeof(ce), typeof(w)}(ce, w)
    end
end
function MyEstimator(;
                     ce::StatsBase.CovarianceEstimator = StatsBase.SimpleCovariance(),
                     w::Option{<:ObsWeights} = nothing)
    return MyEstimator(ce, w)
end
```

- **Prefer shared validation helpers** over inline `@argcheck` where they exist:
  - `assert_nonempty_nonneg_finite_val(x, sym)` checks for a non-empty, non-negative and finite value.
  - `assert_nonempty_gt0_finite_val(x, sym)` checks for a non-empty, positive and finite value.
  - `assert_nonempty_finite_val(x, sym)` checks for a non-empty and finite value.
  - `assert_matrix_issquare(A, sym)` checks for a square matrix.

## Type Aliases and `Option{T}`

- **`Option{T}`.** The alias for `Union{Nothing, T}`. Use it for any field or argument that can be absent.

  ```julia
  function foo(x::Option{<:VecNum} = nothing) ...
  ```

  `nothing` spells a skipped procedure or a trivial default, never a data-less singleton type. [ADR 0222](https://github.com/dcelisgarza/PortfolioOptimisers.jl/blob/decisions-and-research/docs/adr/0222-a-type-is-kept-by-default-and-nothing-spells-a-skipped-procedure.md) owns that rule, and the rule that keeps every other type by default.

- **Absent data is `nothing`, not an empty object.** A slot that holds no data takes `nothing`, not a result or a carrier whose every field is `nothing`. A solve on a precomputed prior holds no returns data, so it passes `rd = nothing`, and its Resolved Constraint Block holds `rd = nothing` (#2823). A reader of the slot takes a method on `Nothing`, or the `Option` bound where it only passes the slot on. A reader of a field of the slot reads it through an accessor with a method on `Nothing`, such as `returns_matrix(rd)` or `returns_asset_names(rd)`, so it tests one value and not the slot and its field in one condition (#2888).

  The data slot of `factory` of a risk measure fitted from a prior result alone takes `nothing` too, so each reader below it sees one spelling of "no data" on every route (#2921). An attribution not asked for its standard errors holds `nothing` in place of an `AttributionErrorsResult`, and one helper with a method on `Nothing` reads it (#2921).

  **An empty object stays where it keeps the code downstream branchless.** A tuple or a struct whose every field is `nothing` stays in place of `nothing` when its readers read its fields with no branch and no dispatch, and `nothing` would add a branch or a method at each reader. The maintainer ruled this on 2026-12-15 (#2823), and the ruling is the precedent for each choice with the same consequence. The `eoc` field of `LowOrderPrior` is the case: it holds one count for each moment, `(nothing, nothing)` by default, so each reader takes the count of its moment with no branch. The cases that #2823 kept by this rule:

  | Empty object | The readers that it keeps branchless |
  | --- | --- |
  | `eoc = (nothing, nothing)` of `LowOrderPrior` | each reader of the count of a moment |
  | The seed of a Partial Fit State, such as `SampleBufferState()` | each fold, which writes into the state. The seed is an empty state, not absent data |

- **Common type aliases.** `src/01_Base/08_TypeAliases.jl` defines them. Always prefer an alias to the full union or abstract type that it names:

  | Alias | Meaning |
  | --- | --- |
  | `VecNum` | `AbstractVector{<:Union{Number, JuMP.AbstractJuMPScalar}}` |
  | `MatNum` | `AbstractMatrix{<:Union{Number, JuMP.AbstractJuMPScalar}}` |
  | `ArrNum` | `AbstractArray{<:Union{Number, JuMP.AbstractJuMPScalar}}` |
  | `VecInt` | `AbstractVector{<:Integer}` |
  | `Num_VecNum` | `Union{Number, VecNum}` |
  | `VecNum_MatNum` | `Union{VecNum, MatNum}` |
  | `ObsWeights` | `StatsBase.AbstractWeights` |
  | `Option{T}` | `Union{Nothing, T}` |

## A `Union` or a `Tuple` names its members without a bound

Write no `<:` before a member of a `Union{…}` or a parameter of a `Tuple{…}`. The rule holds for
every annotation in `src/` and `ext/`: a keyword argument, a positional argument, a `where`
bound, an `isa` test, a field, a type alias, and the `# Constructors` signature of a docstring.

| Spelling with a bound | Plain spelling, the same type |
| --- | --- |
| `x::Union{<:Real, <:AbstractLearningRateSchedule}` | `x::Union{Real, AbstractLearningRateSchedule}` |
| `x::Option{<:Tuple{<:Number, <:Number}}` | `x::Option{<:Tuple{Number, Number}}` |
| `isa(m, Union{<:A, <:B, <:C})` | `isa(m, Union{A, B, C})` |
| `const Num_VecNum = Union{<:Number, <:VecNum}` | `const Num_VecNum = Union{Number, VecNum}` |

Julia builds a type with a bounded member again on each call that evaluates it: a keyword
argument that the caller gives, and an `isa` test. `Union{<:Real, <:A}` costs 160 bytes on each
such call, and `Option{<:Tuple{<:Number, <:Number}}` costs 352. The plain spelling costs nothing,
and it is the same type (`==`), in an invariant position too: Julia normalises
`Vector{Union{<:Real, <:A}}` to `Vector{Union{Real, A}}`. A member that is a `UnionAll`, such as
`Online` or `VecNum`, covers all its parameters already, so a `<:` before it adds nothing.

A bound in any other type keeps its meaning and costs nothing: `Option{<:Integer}`,
`AbstractVector{<:Real}`, `Pair{<:Symbol, <:Real}`. Keep it. Do not rewrite
`NTuple{N, <:Number} where {N}` as `Tuple{Vararg{Number}}`. The diagonal rule makes the element
type of the first one concrete, so the two types differ.

`test/test_85_keyword_rebuild_allocation_census.jl` reads the source text of `src/` and `ext/`
for a bounded member, and it measures the keyword rebuild of each estimator against a positional
call (#1824).

## Numeric types come from the data

A numeric type is **derived**, never **coerced**. Read it off the arguments with `eltype`,
`typeof`, `real` and `promote_type`, and let the arithmetic widen it. The library must stay open to
number types that it has never seen, such as an automatic-differentiation dual, a quantity with a
unit, or an arbitrary-precision float. Each one arrives through the array of a caller, and never
through a change here. Every forced type closes the library to one of them.

```julia
Tf = eltype(X)                                  # the element type of one argument
Tf = promote_type(real(eltype(X)), typeof(p))   # the element type of several
```

**Integer data are supported only where an integer is the natural type of the data** (#1972).
An integer stays where it is the natural type: share counts and lot sizes of the finite
allocators, cardinalities, integer programming, `ddof`, counts and indices, the codes of a
`CategoricalPanelField`, `Bool` masks, the `Int` result of `phylogeny_matrix`, and the integer
count of a metric such as `Hamming`. An integer goes from the continuous kernels: returns, prices,
exposures, weights, moments, regressions, distances and their diagnostics. An integer there holds
no mean, variance, weight or `NaN`, so integer data make no sense in those kernels.

**Integer data enter at one place.** The carriers that a user builds convert an integer element
type once, at construction: `ReturnsResult`, `PricesResult`, `NumericPanelField`,
`TensorPanelField`, and the price ingestion layer. They call `float_if_integer` in
[`src/02_Tools/03_TypeUtilities.jl`](../../src/02_Tools/03_TypeUtilities.jl). It returns the
floating-point type of `T` when `T <: Integer`, and `T` itself for every other type, and its array
method returns a float copy of an integer array and every other array itself. So a `Float32` panel
stays in `Float32`, and a `Rational` panel stays exact. That function holds the one call of
`float` in `src/` and `ext/`.

**A continuous kernel does not repair an integer.** It takes the type of its data with `eltype`
and `promote_type`, and it does not call `float_if_integer`. A verb called with a bare integer
matrix is outside the supported domain, and it needs no guard. A verb that gives a wrong answer
silently for an integer input, rather than raise, takes a refusal in its constructor or at its
entry. A site whose integer is a natural type, such as the codes of a categorical field filled
with a fraction, still calls `float_if_integer` on that type.
`test/test_55_numeric_coercion_census.jl` holds the list of the files that call it, so a new call
is a decision that the reviewer sees.

**Do not repair an integer type with `float`.** `float(Int)` is `Float64`, so one integer
argument inside a `promote_type` widens the whole computation to `Float64`, and a `Float32` caller
loses its precision with no warning. The wrapper also decides for every type that needed no repair.
A `Rational` argument becomes inexact, and a number type that another package defines becomes
whatever `float` returns. `nextfloat` and `prevfloat` are different verbs. They step a value and
coerce nothing, so this rule does not reach them.

**Do not repair an integer type with the type of a division.** `typeof(one(T) / one(T))`,
`typeof(zero(T) / one(Int))` and `typeof(one(T) / 1)` are the same coercion in a different
spelling. A number type is free to define its division in a different type, so the spelling
decides for every type, and not for integers alone. Sessions wrote it to repair integer
returns after the census refused `float(`, and each such repair was reverted.

**Derive from the operation only when the operation leaves every type.** A square root of a
`Rational` is not a `Rational`, so a site that stores a square root takes
`typeof(sqrt(one(T)))`. A site that answers `NaN` for the other branch of a
real quotient `a / b` takes `oftype(one(a) / one(b), NaN)`, because that value is a quotient.
Neither is a repair of an integer input.

**A threshold comes from the type too.** A test of whether a value is negligible against another
takes its tolerance from the element type, never from a literal: the default tolerance of
`isapprox`, or a multiple of `eps(T)`. A literal tolerance has a type of its own. It widens a
narrower comparison, and it makes an exact one inexact.

**A problem that lower precision causes is documented, not repaired.** Examples are a rounding and
an overflow. The caller who computes in a narrow type takes that risk, and the code does not get
more complex for it. The element type states the rounding of the data. Read `eps(T)`, and do not
estimate a larger rounding from the values, for example for `Float32` values in a `Float64` array.
Before you build a repair, measure the case in the wider type: `Float64` for `Float32`, `BigFloat`
for `Float64`. Compute the data in the wider type from the start, because a conversion of a rounded
array keeps its rounding.

- When the wider type cures it, add no detection, no scale and no branch. The docstring states the
  problem and the solution, which is to compute in the wider type from the start. A correction that
  adds no complexity is permitted, and so is the promotion at one site that the best-effort rule of
  #1827 below describes.
- When the defect stays in the wider type, it is a defect of the code. Fix it.

**Admit a concrete type only when the code needs that type**, and then only when no method
converts internally. An index is the usual case.

- An index from a floating-point value takes the in-function conversion: `ceil(Int, x)`,
  `floor(Int, x)`, `round(Int, x)` and their siblings. Never write `Int(ceil(x))`, which rounds in
  one type and then converts in another.
- An index or a count from integer arithmetic keeps `eltype`, and divides with `÷` rather than
  with `/` followed by a conversion.

**Support a type narrower than `Float64` on a best-effort basis (#1827).** Make a narrower type
work when the fix costs the `Float64` default nothing. Do not make the default worse, and do not
make a compromise that gives nothing back, to hold a narrower type. When the narrower type cannot
hold the answer for that reason, promote it with `promote_type(typeof(x), Float64)` at the one
site. `Float64`, `BigFloat` and a dual on `Float64` keep their own type. Convert the result back
to the type of the input with `oftype` where the result holds in it. State the promotion in a
`!!! warning` admonition in the docstring of the type or function that the user calls, and add the
site to `RULED` in `test/test_55_numeric_coercion_census.jl`, which otherwise refuses that
spelling. A site that widens a computation that its narrower input already holds is not this
case. It is the breach of #1808.

**Keep a signature as wide as the body allows.** Prefer `VecNum`, `MatNum`, `ArrNum` and
`<:Number` over a narrower bound, so that a caller can bring a number type from another package. Narrow
to `<:Real` only where the body needs an order, and to a concrete type only where the body needs
that exact representation.

## A container takes the element type of its values

The element type of a container is **derived** from the values that it holds, and `Any` is the
last resort. The rule holds for every container: `Vector`, `Matrix`, `Array`, `Dict`, `Set`,
`Ref`, `Pair`, `Tuple`, and a type parameter of a struct that holds values. A container of `Any`
makes each read a dynamic dispatch, and it boxes each value. Inference then gives `Any` to every
value that leaves the container, so the instability spreads far from the container, and JET
cannot read past it.

- **Let the construction take the type.** A comprehension, `map` and a broadcast take the element
  type of their values. `identity.(v)` narrows a vector whose element type is wider than its
  values, such as the join of a part that was empty and took an inferred type.
- **A copy that takes values of two kinds promotes.** Write
  `Vector{promote_type(eltype(a), eltype(b))}(a)`, never `collect(Any, a)`. Base promotes a `Pair`
  and a `NamedTuple` field by field, so the result names the family of the values. When a
  conversion changes a value that must stay as it is, take `typejoin` or `Base.promote_typejoin`
  in its place: `promote_type(Vector{Symbol}, Vector{String})` is `Vector{Any}`, and the copy
  converts each list to it (#1979).
- **A container filled out of order is built in parts.** Build each part with a comprehension,
  and join the parts in order, for example `vcat(m1, m2)[invperm(vcat(i1, i2))]`. Do not
  preallocate `Vector{Any}(undef, n)` to fill it by index.
- **An abstract element type that names a family is correct** when the values vary across the
  family, such as `Vector{AbstractPriorEstimator}`. It is narrower than `Any`, and it tells the
  reader what the container holds.

Keep `Any` only where no narrower type exists, and write a comment beside it that states why. The
argument list of an `Expr` is the known case, because Julia defines `Expr.args` as a
`Vector{Any}`, so code generation that builds one keeps `Any[]`. A value of any type is the
other case, such as a value that `throw` takes or the value that a function step of a `Pipeline`
returns. `test/test_87_any_container_census.jl` gates the rule. It reads the parse tree of
`src/` and `ext/`, and its `ALLOWED` list names each definition that keeps `Any`, with the
reason.

## A divisor's correction is named by who makes it

The divisor of a spread is the number of observations, less a correction. Two keywords name that
correction, and each one names who makes it.

- **`ddof::Integer` where the library makes the correction itself.** The code subtracts the integer
  from the number of observations, `T - ddof`, and refuses a negative one. The members of
  `AbstractNormError` and `EvenMoment` take it.
- **`corrected::Bool` where `Statistics` or `StatsBase` makes it.** The code passes the flag on, to
  `Statistics.std`, `Statistics.var`, `StatsBase.SimpleCovariance` or `StatsBase.varcorrection`.
  `SimpleVariance`, `StandardDeviationValue` and `VarianceValue` take it. Under observation weights the flag selects a
  divisor for each weight type, and no integer states that divisor.

One definition never names both, and a definition that names `ddof` never calls an upstream
spread. Such a site states an integer but applies a flag, so `ddof = 2` either raises an error or
means `ddof = 1` with no warning. To offer an integer, subtract it yourself. To delegate, take
`corrected` and pass it on.

A partial fit that reproduces a correction that `StatsBase` makes on the batch path subtracts the
flag itself, as `n - corrected`. It keeps the name `corrected`, because it reads the field of an
estimator whose batch path delegates. One field cannot carry two names.

Each site writes the default of its keyword, and that default is the decision of the site.
[ADR 0087](https://github.com/dcelisgarza/PortfolioOptimisers.jl/blob/decisions-and-research/docs/adr/0087-one-written-bias-correction-default-not-the-upstream-one.md) fixes
`corrected = true`.

## A Returns Result drops no field that the mathematics lets it carry

Code that builds a `ReturnsResult` from another one, or from a buffer, a state or a window of one,
carries every field: `nx`, `X`, `nf`, `F`, `nb`, `B`, `ne`, `E`, `ts`, `iv`, `ivpa` and `pnl`. A
field that a consumer does not read today is carried too, because the next consumer cannot see
that it was dropped.

- **Drop a field only when it has no meaning on the new axis.** An asset-indexed field after a
  collapse to synthetic assets with no collapse rule is an example. State the reason in a comment
  or in the docstring at the site.
- **Subtract at the point of use rather than rebuild.** A field that changes the returns a reader
  fits on, such as `x_src`, never rebuilds the `ReturnsResult`. Each reader holds its own `x_src`
  field and reads `benchmark_relative_returns(rd, x_src)`, a matrix, so `rd` keeps its raw `X`
  and `B`, and no reader subtracts twice. A reader that a change adds holds an `x_src` field too
  ([ADR 0211](https://github.com/dcelisgarza/PortfolioOptimisers.jl/blob/decisions-and-research/docs/adr/0211-each-reader-of-the-returns-states-its-own-source.md)).
- **Refuse by name where a field cannot travel.** A fold that holds numbers alone refuses `iv` with
  an error that names it. A silent drop is never correct.
- **Refuse a source that needs a field the data does not carry.** `x_src = ExcessSource()` on
  returns with no `B` is an `ArgumentError`, not a pass-through.

[ADR 0204](https://github.com/dcelisgarza/PortfolioOptimisers.jl/blob/decisions-and-research/docs/adr/0204-a-returns-result-drops-no-field-that-the-mathematics-lets-it-carry.md)
owns the rule.

## Union Type Aliases and Dispatch Groups

When several abstract subtypes share an interface, define a `const` union alias and dispatch on it:

```julia
const AbstractLowOrderPriorEstimator_Asset_AssetFactor = Union{AbstractLowOrderPriorEstimator_Asset,
                                                              AbstractLowOrderPriorEstimator_AssetFactor}
```

The alias saves a copy of each method definition. Where the members are all the subtypes of one abstract type, dispatch on that abstract type instead, as [ADR 0222](https://github.com/dcelisgarza/PortfolioOptimisers.jl/blob/decisions-and-research/docs/adr/0222-a-type-is-kept-by-default-and-nothing-spells-a-skipped-procedure.md) § *An abstract type, not a `Union` of its members* states. A union alias is a **dispatch alias**, and its docstring states what the alias groups and why the group exists. [`julia-docstrings.instructions.md`](julia-docstrings.instructions.md) § *Section Structure for Aliases* states which sections that docstring carries, and it is the Authority for that rule.

## Docstrings

[`julia-docstrings.instructions.md`](julia-docstrings.instructions.md) is the Authority for every docstring rule. It states which sections each kind of unit carries, what each section holds, the dictionaries in `src/01_Base/01_DocstringDictionaries/` that a description interpolates from, the mathematical notation, and the `jldoctest` blocks. Read it before you write a docstring, and change a docstring rule there and nowhere else.

An **alias** is the case to check first. Its docstring carries a different set of sections from the unit that it names, and the set differs by kind of alias. `test/test_26_docs.jl` fails the file on a section outside that set. See § *Section Structure for Aliases*.

## Immutability and `Accessors.jl`

- The library **never uses mutable structs**. All types are immutable.
- To replace a field that the code names, call the keyword constructor, so every rule of
  construction runs again. `rebuild_struct` calls it for any type. Guard the call with `===`, so
  that the function returns the object itself when nothing changed:

  ```julia
  new_obj = new_value === obj.field ? obj : rebuild_struct(obj, (; field = new_value))
  ```

  Rule 6 of *The rulings of #2072*, in § *A wrapper is for convenience or for a dispatch
  problem*, states when a call by hand stays. The rule covers every form of
  `Accessors.jl` on a named field: `Accessors.@set`, `Accessors.@reset`, `Accessors.setproperties`,
  and `Accessors.set` with a literal lens such as `PropertyLens{:ucs}()`.
- Use `Accessors.jl` only when the code cannot know the field in advance. Tuning is the case: a key
  of a search names the field at run time, `parse_lens` turns the key into a lens, and
  `Accessors.set(opt, lens, val)` applies it. A lens whose field a type parameter names,
  `PropertyLens{target}()` in the pipe routing, is the same case.
- A Partial Fit State is the one exception. Every rebuild of a state, a subtype of
  `AbstractPartialFitState`, calls the positional constructor of the state by name, as the fold,
  `merge_states`, the seed functions and `copy` do. The exception holds for the type, not for a
  list of verbs, because the costs below are costs of the type (#2110). A state that the fold of
  a Partial Fit State steps, such as the `WindowedBestRateState` of a schedule, takes the same
  exception. The fold runs on every step, and the keyword constructor costs it three things
  (#1807):
  - It checks values that a fold writes by design. A fold under no Coverage Policy writes `NaN`
    into the cell of an inactive asset, and `assert_partial_fit_state` refuses it.
  - It reads every entry of the state. For a covariance state of 100 assets, it added 64 % to the
    cost of one step.
  - A field with a declared `Union` type, such as the gap marks of a `SampleBufferState`, puts a
    `Union` value into the `NamedTuple` of `rebuild_struct`. The type of that `NamedTuple` is
    then abstract, and the step dispatches at run time. A positional call splits the `Union` at
    the call site, so it stays concrete.

  The estimator that holds the state still takes `rebuild_struct`.

- Functions must be as pure as possible. Avoid side effects and global state.

## Input Validation

- **Validate with a shared `assert_*` helper where one fits, and with `@argcheck` otherwise.** § *Constructor Pattern* lists the helpers, and § *A `DomainError` carries the value and a message* routes a range guard through them. An inline check takes these forms:

    ```julia
    @argcheck !isempty(v) IsEmptyError("v cannot be empty")
    @argcheck all(isfinite, v) DomainError(v, "`v` holds a non-finite entry, and the estimator reads every entry, so state a finite vector.")
    @argcheck size(A, 1) == size(B, 1) DimensionMismatch("A and B must have same rows")
    ```

- **Common validation patterns.**

  - Empty checks: `@argcheck !isempty(x) IsEmptyError(...)`
  - Nothing checks: `@argcheck !isnothing(x) IsNothingError(...)`
  - Finite checks: `@argcheck all(isfinite, x) DomainError(x, ...)`
  - Dimension checks: `@argcheck size(A) == size(B) DimensionMismatch(...)`

### A `DomainError` carries the value and a message

The library raises a `DomainError` in one shape, `DomainError(value, message)`. The `value` is the
quantity that is out of range, so a caller who catches the error reads it from `.val`. A relation
between two quantities carries the pair as a tuple. The `message` names the field that the caller
wrote, the value it holds, what the code does with it, and the range it must lie in, so the caller
can act on the message alone.

```julia
@argcheck(m <= N,
          DomainError(m,
                      "`$key` keeps a floor of $m effective assets, and the universe of the prior result holds $N. No portfolio has more effective assets than the universe, so the ceiling admits none. State a count of at most $N, or a `FractionOf` of the universe."))
```

Two other spellings raise the same type and are refused:

- `DomainError("sentence")` puts the sentence in `.val` and leaves `.msg` empty, so `showerror`
  prints `DomainError with <sentence>:` and then nothing, and a caller who reads `.val` gets a
  string where a number was promised.
- A bare `DomainError` type makes `ArgCheck` write the message from the source expression, so
  the caller reads `one(fraction)` and `fraction <= one(fraction) must hold` where it needed a
  field name and a range.

Some guards fit one of the `assert_*` verbs of `src/01_Base/10_Assertions.jl`: `assert_gt0`,
`assert_nonneg`, `assert_finite`, `assert_unit_interval`, `assert_closed_unit_interval` and
their composites. Route such a guard through that verb, and do not write it inline. The verb
already carries the shape, and it names the symbol that the caller passed.
`test/test_63_domain_error_shape_census.jl` gates the rule over `src/` and `ext/`.

### A raise from a step that the caller configured is judged before it is fixed

A step of a configuration can refuse the input that a degenerate fit gives it. An example is the
positive definite repair of a `MatrixProcessing`, which refuses the `NaN` covariance of a fit on
one observation, such as row 1 of a variance series. Such a raise can be a defect, or it can be
the behaviour to document. Find which one it is before you change the code.

- **It is the behaviour to document** when the call that raises is outside the purpose of the
  type, or reaches the type only through a generalisation, and another configuration avoids the
  raise. Put a `!!! warning` in the docstring of the type whose call raises. The warning names the
  call, the condition, the error, and the configuration that avoids the raise. Do not add a
  method, a branch, a type bound or a trait that sends the call around the step. Such a route
  skips the step on every fit, not only on the degenerate fit. So the call no longer gives the
  value that the docstring of the type defines, and a step of the caller that changes the result
  no longer changes it.
- **It is a defect** when the call is the purpose of the type, or when no configuration avoids
  the raise. Fix it or file it, as `CLAUDE.md` § *Defects you find* states.
- **If you cannot find which one it is, file an issue.** Give the reproduction, the evidence for
  each reading, and the reading that you suspect. Do not change the code for the raise.

The example is `PortfolioOptimisersCovariance`. Its purpose is a covariance. Its variance is a
generalisation: the diagonal of the processed covariance. So the raise of its variance series on
row 1 is the behaviour to document, and `mp = MatrixProcessing(; pdm = nothing)` avoids it. #2211
added a route around `mp` for the variance, #2221 found that the route skips a step of the caller
that changes the diagonal, and the route was reverted for a warning.

A raise on data that the caller gives directly is a check of the input (§ *Input Validation*). A
correct computation that gives a degenerate value is a different case: the docstring states the
condition, and the code adds no `@warn` (#1282).

## Multiple Dispatch

- **Prefer multiple dispatch over conditionals** to select an algorithm or a method.
- Define one method for each combination of types, and do not branch with if/else on a type.
- Use abstract types and union aliases in method signatures, so that a method takes more types. § *Union Type Aliases and Dispatch Groups* states when an alias is correct.
- Functions that accept either an estimator or a result must dispatch on both:

  ```julia
  function prior(pe::AbstractPriorEstimator, X::MatNum, ...) ... end
  function prior(pr::AbstractPriorResult, args...; kwargs...) = pr  # passthrough
  ```

### A branch that a type decides is a method

An `if` on a type is usually an early exit, such as `isnothing(x) && return y`, or
`if !(r.sigma isa DeferredQuantity) return r end` with more statements after it. When the
condition only tests the type of a positional argument, or of a field of one, the definition is
two cases, and each case is a method. Split it by dispatch on that type:

- A `::Nothing` method beside the method for a value. It types every other argument like the
  method for a value. An `::Any` there takes calls that the method for a value refuses, and an
  `args...` can make a call ambiguous.
- One method for each type that the `isa` tests.
- For a field, a method that forwards the field as an argument, and one method for each type
  of the field:

  ```julia
  set_sdp_variance_risk!(model, i, r, pr) = set_sdp_variance_risk!(model, i, r, pr, r.ratio_formulation)
  function set_sdp_variance_risk!(model, i, r, pr, ::LinearRatio) ... end
  function set_sdp_variance_risk!(model, i, r, pr, ratio_formulation::AbstractRatioFormulation) ... end
  ```

Prefer the third form, a method that forwards the field as an argument, to a method that bounds a
type parameter of the struct by its position, such as `Variance{<:Any, <:DeferredQuantity}`. The
position of a parameter moves when a field is added, and two such bounds can intersect at
`Union{}`, which JET reports (#1759). Run the JET gate, `code_health/jet.jl`, scoped to the branch
after a split. A method that already bounds a parameter by its position stays, and § *A bound on a
type parameter by its position is guarded by a census* states how the census checks it.

When the type that the condition tests is an extension point, the method for the general case
takes the abstract type, and the method for the known case takes the concrete type. A user's
own subtype then reaches the general case, as it did through the branch. Above, a user's own
`AbstractRatioFormulation` implements only `sdp_objective_lift_flag`, which the general method reads.

The split changes the source, not the compiled code. The compiler knows the type of each
argument of a method, and it removes the dead arm of a branch on that type. Under `LinearRatio`,
the typed body of the early-return form of `set_sdp_variance_risk!` held no call to the lift of
the objective (#1752). The gain is that a method states one case, its signature names the case,
and the reader finds the case by dispatch, not inside the body of another case.

Inside a method, the type of each argument is known, and so is the type of a field that the
type of the argument carries as a parameter or as an entry of a `NamedTuple`. That holds also
when the caller holds a `Union`, because the call splits the union before it reaches the
method. Keep the branch when no dispatch can take it:

- A field that declares a `Union`, such as `SampleBufferState.G`, because one struct type holds
  a value of either type.
- A keyword argument, because a keyword does not dispatch.
- A local, or an argument that the body assigns again.

A condition that also tests a value, such as `isnothing(x) || isempty(x)`, is a run-time branch
and stays. An early exit on a value is not a breach of this rule. A mix of type tests that two
methods cannot state also stays, such as `isnothing(a) && !isa(b, T)` or
`isnothing(a) || isnothing(b)`. Such a mix needs a method for each combination, and more methods
to settle their ambiguities, which is harder to read than the branch.

`test/test_79_type_decided_early_return_census.jl` gates the rule over `src/` and `ext/`. Its
`RUN_TIME` list names each site of a field that declares a `Union`, with its reason, and every
other early exit on a type fails it.

### A bound on a type parameter by its position is guarded by a census

A method such as `prior(pe::EmpiricalPrior{<:Any, <:Any, Nothing}, X)` selects on the third type
parameter of `EmpiricalPrior`, which is the type of its field `horizon`. The library keeps this
dispatch: it is correct and fast, and the ruling of 2026-12-07 (#2695) keeps each such method.
The research ticket #2696 asks whether a method that forwards the field is worth a rewrite. Do not
rewrite one until it rules.

The dispatch breaks when a field moves. A field added before `horizon`, or a parameter moved or
removed, makes the method read another field. Julia gives no error at the definition, and the call
takes another method or none (#2662). `test/test_91_positional_parameter_census.jl` gates it:

- `code_health/positional_parameters_baseline.toml` holds one row for each struct that a method of
  the package or of a loaded extension reads by position. The row maps each parameter that a
  method reads to the fields whose declared type uses that parameter.
- A parameter is read by position when its bound is narrower than the bound that the struct
  declares, or when the signature or the body of the method uses its type variable again. The
  census reads the bound of an argument, of a typed keyword, of a closure and of a constructor such
  as `S{Nothing}(b)`. It also reads each bound that the body of a method makes, such as
  `isa(ucs, EllipsoidalUncertaintySet{<:Any, <:Any, <:MuUncertaintySetClass})`, a type assertion
  or an alias of `S{Nothing}`. A type, a `where` variable or a value of the run time in a position
  reads it there. The constructor that a struct definition writes, and the `new{...}` of a
  constructor, are not readers.
- The census fails when the map of a row changes, when a method reads a struct or a parameter that
  no row records, and when a row records one that no method reads. Each failure names every method
  that reads the struct, with its file and line. A closure that a macro writes with no line is
  named by the method that makes it.

When a change of a struct fails the census, make each method that it names read the field that it
means, then refresh the baseline:

```bash
julia -t 1 --project=test code_health/positional_parameters.jl refresh
```

The command with no argument prints the report of the test. A new method that reads a parameter
that a row already records changes no row.

## A unit that offers nothing but indirection is inlined

A unit is a dead-end when it has **one method**, a body that is **one depth-one forward**, and
**at most one reference** in `src/` and `ext/` outside its own definition (ADR 0168). A depth-one
forward is a bare argument, a literal, a field of an argument, or one call whose callee is a name
and whose arguments are each of those, a global name, a splat or a keyword forward. Such a unit
is only a name between a caller and the expression that it forwards to. Inline it at that caller.
A unit with no reference at all is dead, so delete it. The usual shape is one method, one caller,
and a body that only constructs the geometry token that the caller could construct itself.

A unit wider than that stays, because it reduces the complexity of its caller, keeps the inferred
type of the caller concrete, or names a rule that the caller would otherwise restate:

- **Two methods are dispatch when each arm does work.** A `Nothing`/value pair and a two-family
  pair save the caller an `isa` branch. A pair whose value arm only forwards to another function,
  and a set of methods that only sends each form of an input on to another function, are read as
  wrappers. § *A wrapper is for convenience or for a dispatch problem* below governs both. Its
  rule 2 of *The rulings of #2072* states when a `Nothing` arm moves to the callee, and when the
  pair stays (#2111).
- **A decision, an operator, an index, a nested call, a comprehension or a string template is
  logic the unit owns.** A ternary that picks a formulation, a message template, an accessor
  that slices, and a helper that names one rule all stay.
- **A public forward is public API.** The call of a user is a use that the census cannot see. So
  the census flags a public forward, an allow-list entry keeps it, and the list shows every public
  forward of the library. The entry names one of the two reasons of § *A wrapper is for
  convenience or for a dispatch problem*. That the name is public is not a reason by itself.

The type-level case is an abstract type with one concrete subtype that nothing codes against: no
dispatch on it, no field bound, no union alias. It stays when it has a realistic future
application, and the allow-list is where that application is named.

`test/test_70_trivial_unit_census.jl` is the census and the allow-list. A flagged name outside
the list fails the build. An entry whose name is no longer flagged is stale and fails too, so the
list can only shrink.

### A wrapper is for convenience or for a dispatch problem

Keep indirection to a minimum. Give each form of an input to the function that owns the job, as a
method of that function, and call that function. A wrapper is a function whose methods only send
their arguments on to another function, or hold a form that the other function could hold. To
pack an argument into a tuple, to move a keyword into a positional slot, or to reorder the
arguments is still only to send them on, so the method is a wrapper. #1998 is the case: a
one-method form of a score on a return series only packed the series into a tuple for a helper
of `oriented_score`. It went, and #2071 gave the series to `oriented_score` as a method. A
wrapper earns its place for two reasons only:

- **A convenience for the user.** A keyword constructor, a preset such as `BookToPrice`, or a
  short name for a call that users write often.
- **A dispatch problem that a method on the owning function cannot solve.** The owning function
  belongs to another module, so a new method is type piracy. Or a new method makes a method
  ambiguity that no narrower signature removes. Or a slot of a composite holds either of two
  forms, so no caller can pass the canonical form: the scalariser forms of `expected_risk` send a
  single measure to the method that takes the measure first, where the method of each type wins
  (#2100).

A new form of an input is a new method of its reader and of its check, not a new function in
front of them. #2005 is the case. A reader of the inputs of a scorer sent two of its four forms
to `descriptor_field_values` and held the other two, and its check did the same for
`assert_panel_terms`. Both wrappers went, and the generic functions took their methods.
`test/test_70_trivial_unit_census.jl` reads each method: a method whose body only forwards fails
the build unless its name is on an allow-list with reason (a) or (b). A helper that holds a part
of a job for several forms, and a `Nothing` arm, still hold by review.
`code_health/forward_survey.jl <file>` reads the shapes of the rulings below, and gives each
finding the verdict of its ruling. A swept file has no candidate without a ruling, the sixth
condition of #404.

The two reasons are the whole list. Each of these is a description of a wrapper, not a reason to
keep it:

- **The name is public, or a hub that callers reach through one name.** Give the hub the
  methods: each form of the input is a method of the public function. When the wrapper itself
  is the public name, remove it all the same. The break is the cost of the better form, and
  `docs/src/next_release/<feature>.md` names it, as § *A design is chosen by the standing test*
  states. A released spelling is never a reason by itself.
- **The target takes the slot as a keyword, by the precedent of its family.** Give the target a
  method for the form, and keep the keyword in that method.
- **Another arm of the function holds logic, or owns a fallback.** The arm that only forwards
  still moves. Rule 2 of *The rulings of #2072* below states where a `Nothing` arm goes (#2111).
- **The function only inserts a field to dispatch on it, or picks an arity by type.** The
  callers pass the field, or the owner takes the method for the type.
- **Several methods share one body.** Write one method on the abstract type, or on the `Union`
  of a mixed family. A `Union` joins the methods of one file, or of the parts `_a` and `_b` of a
  split file. Across files, each type keeps its method beside its definition: a `Union` in a
  late file takes the method away from each type, and a new member then edits a far file. The
  review of #2072 ruled this on 2026-11-15: the nine methods
  `obs_weights_view(x, i) = obs_weights_fields(x, i)` stay beside their nine types.

**One owner, one name, even at the cost of a second copy.** A helper that holds part of the job
of a function for several forms of input is a second name for that job. Give each form to the
owning function as a method, even when a short rule is then written once per form, such as the
reduction of a vector by the type of a scalariser. The `# Algorithm` section of the owner states
that the copies agree, and a test holds each copy. #2071 is the case: `reduce_member_scores`
held the reduction of `oriented_score` for a series and for a fitted result. It went, and
`oriented_score` holds the reduction in its methods, one set for each sample.

**The rulings of #2072.** The maintainer ruled these on 2026-11-13. They hold for every change
and every addition:

1. **The standing test.** § *A design is chosen by the standing test* owns it, and every ruling
   below applies it.
2. **A verb owns a default only when the default is a true answer for every caller.** A query
   trait owns `false`, as `needs_previous_weights` does. A structural traversal owns the
   identity on a leaf, as `copy_states(x) = x` and `factory(a, args...; kwargs...) = a` do,
   which is the idiom of `fmap` in Functors.jl and of Adapt.jl. A contract verb, which each type
   implements, owns no default, so a missing method stays a `MethodError`. A conversion such as
   `count_or_fraction` is a repair at a constructor, and it owns the identity on the forms that
   need no repair, which it names: `float_if_integer` names `AbstractArray`, `TimeArray` and
   `Nothing`, and `count_or_fraction` names `Option{<:UnresolvedValue}`. A repair takes no
   method on `::Any`. A choice that belongs to a container, such as
   which steps of a pipeline take the weights, stays in a function of the container, and that
   function is kept by reason (b). #2108 rules the untyped fallback that returns `nothing`:
   - **A contract verb takes a `::Nothing` method on the empty slot**, with the arity of its
     typed methods, as `set_turnover_fees!(::JuMP.Model, ::Nothing) = nothing`.
     § *A branch that a type decides is a method* states how it types its other arguments. A
     fallback on `args...` goes, because it takes every type and every arity.
   - **A value check takes a no-op method on the set that reaches it, never on `::Any`.** A
     value check tests a number, a container or a length against a rule. A slot that holds no
     value yet holds an **Unresolved Value**: an Estimator, an Algorithm or a function that
     computes the value, which `UnresolvedValue` names. A check that many slots share takes
     `assert_unit_interval(::Option{<:UnresolvedValue}, ::Sym_Str = :val) = nothing`. A check of
     one or two slots takes the bound of its slots, as
     `validate_bounds(::Option{<:Num_VecNum}, ::Option{<:Num_VecNum}) = nothing` does, beside
     the method that holds the rule. Any other type is a `MethodError`, as an unknown index is
     in `Base.checkindex`. So a form that a widened bound admits, and that has no rule, fails at
     construction and does not pass with no check. A query whose only reader is a value check,
     such as `net_budget_floor`, takes the same set.
   - **A refusal check keeps its open method.** It names the types or the pairs that it
     refuses, as `assert_rc_pl` and `assert_penalty_coefficient_role` do, and it permits every
     other type. So "no violation" is a true answer for every type that it does not name.
   - **A query owns `nothing`, the answer "none"**, as `returns_source(::Any) = nothing` does.
     A pass-through to a gate keeps the identity: `timestamp_positions(::Any, i) = i` sends
     every other index to `view`.
   - **Methods that share one body that answers every type become one untyped method**, as
     `online_unreached_path(opt)` does.

   #2109 rules the step function that returns a default in front of an owner:
   - **A walk owns its leaf answer.** A function that another of its methods calls walks a
     tree, and its fallback is the leaf: the identity (`resolve_step_schedules(::Any, est)`),
     or `nothing` for "not found" (`seed_window_path(::Any) = nothing`). A function that the walk calls is not its
     owner.
   - **The step function goes when its owner owns the default.** A query or a refusal check
     takes `nothing`, as `coverage_policy(::Any) = nothing` does, and a value check takes it on
     the set that reaches it. A traversal takes the identity, as `factory` does, and a repair
     takes it on the forms that need no repair, as `count_or_fraction` does. The callers call
     the owner.
   - **The step function stays as (b) in front of a constructor**, which owns no default, as
     `rewrap_step` does in front of `PipelineStep`, and when it holds a policy of a container,
     as `pipeline_step_factory` does.

   #2111 rules the `Nothing`/value pair whose callee takes no `nothing`:
   - **The callee takes a `::Nothing` method when no other caller of the callee must reject
     `nothing`**, with the leaf answer of its kind (case 2 of #2077). A caller that a static
     type stops before the call does not reject `nothing`, and a `MethodError` that no caller
     meets guards nothing. `reduce_exposures(::Nothing, Ms) = Ms` follows
     `cross_sectional_transform`, and `window_rows(::Nothing) = 0` follows `rows_needed`, which
     gives `0` for no row and `nothing` for every row.
   - **The callee takes the slot when the answer of the `Nothing` arm needs only arguments that
     the callee can take.** A callee whose only caller is the pair takes a new argument, as
     `clock_gap_cells` takes `n`. A callee that answers the question of both arms takes the slot
     that the pair dispatches on, as `coverage_inner_corrected(w, ce)` does.
   - **The pair stays as (b) when its `Nothing` arm holds a policy that the callee cannot
     own:** the arm throws in the context of its callers, its answer is an argument that the
     callee does not take, or it selects among sources. The pair also stays when a caller of
     the callee must reject `nothing` (case 3). `worst_case_risk` reads the series alone, so
     `linearised_risk` sends `nothing` to `expected_risk`, and `tail_worst_case_risk` stays. A
     pair in front of a constructor stays too, because a constructor owns no default (#2109).

   `code_health/forward_survey.jl` gives each of these its verdict, and its `RULED_DEFAULTS` and
   `RULED_NOTHING_PAIRS` hold the verdicts that the parse cannot read.
3. **An interface method is not a wrapper** when two or more methods share its callee, or when
   its callee is the constructor of a type. `reader_frames(x::T, path, ::Bool) =
   source_frames(x.x_src, path, true)` is the case. When the method is the only caller of its
   callee, the body of the callee moves into the method. A private function whose methods each
   only build one type is not an interface, whatever the number of its methods. It is a second
   name for the constructor, and it holds forms that the constructor can hold. Each form goes to
   the constructor as a method, and the function goes. A function whose other forms give
   another answer, such as a fraction that `count_or_fraction` passes through, dispatches over
   the forms and stays: a constructor returns its own type. #2112 is the case:
   `resolved_constraint_block(cbe, pr, rd, vals)` read the slots of a block that stage 2 does
   not resolve. It became `ResolvedConstraintBlock(cbe::ConstraintBlock; pr, rd, …)`, with a
   required keyword for each resolved value, as `FiniteAllocationInput(res; prices, …)` takes
   the fields of a result. The review of #2072 (2026-11-15) applies the rule to the two methods
   of a private function that each built `UniverseAxes`. They are the methods
   `UniverseAxes(rd::ReturnsResult)` and `UniverseAxes(ax::UniverseAxes, ::Val{:factor})` now.
   The review applies it also to the method of
   `fold_context` that builds `TimeDependentContext` beside a method of another job under the
   same name.
4. **A template hook is not a second name.** A hook that the `# Interfaces` section names, and
   that does one step of a driver, is part of the driver: `optimise_once` under `optimise`, as
   `__solve` under `solve` in SciML. A method of the verb that goes around the driver is a
   wrapper.
5. **A self-forward that drops an ignored argument** becomes one method with an ignored or
   defaulted positional slot. A conversion to the canonical form is reason (a) on a public
   verb. On a private function, the conversion goes, unless the slot of a composite holds
   either form, which is reason (b) above. #2116 rules the exception: **the leaf of
   a walk keeps its conversion.** When another method of the function recurses on a field,
   the function walks the composites. A composite passes an inner value, a leaf or another
   composite, so it cannot pass the canonical form. The leaf
   `observation_count(est) = observation_count(partial_fit_cache(est))` stays, as a walk owns
   its leaf answer (#2109), and `partial_fit_cache`, a callee of the walk, is not its owner. A
   step on a field, `x.f` or `getfield(x, k)`, is not a self-forward. A dropped or a filled
   slot still becomes one method in a walk. A walk is no private worker of the verb that calls
   it either: its composites call it, so its body does not move into that verb, as
   `observation_count` stays beside `effective_observation_count` (#2092).
6. **A rebuild by hand that copies every field but one or two** goes to
   `rebuild_struct(x, (; f = v))`, through the positional or the keyword constructor alike. A
   call that copies one field is as short as the rebuild, and it stays. A site stays by hand
   also on a measured loss of performance, and when the keyword constructor transforms an
   input, because a rebuild through it applies the transform twice. The keyword constructor of
   `JuMPOptimisationResult` expands `sol` through the investable mask, so `set_retcode` keeps
   the positional call as (b) (#2101, #2103). #2110 rules the other edges of the rule:
   - **A build from another type is no rebuild.** A call that copies fields of an estimator, a
     model or a `NamedTuple` into a struct of another type is a conversion, as
     `SmythBrobyKernel(ce.stat, mu, sd, ce.c1, …)` is.
   - **A type with no keyword constructor takes one.** Add the outer keyword constructor of
     § *Constructor Pattern*, as `AssetPanel(; pf, amsk, emsk)` has, and the site goes to
     `rebuild_struct`. Do not keep the site by hand for want of the constructor.
   - **A Partial Fit State keeps the positional constructor**, by the exception of
     § *Immutability and `Accessors.jl`*.

**A keyword wrapper is for a constructor or a user verb.** Keep a keyword wrapper only on a
keyword constructor, or on a verb of a workflow that a user calls in a script, such as `optimise`,
`prior` or `expected_risk`. Such a verb is a convenience for the user, so it is exported or
`public`. Every other verb takes its slot as a positional argument, as `oriented_score(sca, r, p)`
and `sort_by_measure(sca, ppred, r)` do. A verb that is neither exported nor `public` is internal,
and an internal keyword wrapper goes: its callers call the positional form. The reason is the
size of the interface, not speed. #1997 measured a keyword form against a positional form, and
the time, the allocations and the dispatches at run time were equal.

A wrapper that one of the two reasons keeps names that reason in the allow-list of
`test/test_70_trivial_unit_census.jl`.

### A function returns a defined type or a plain tuple, not a named tuple

A function that gives back more than one value returns a defined type or a plain tuple of the
values. A named tuple stays only where the caller uses its keys as keys. The maintainer ruled the
rule on 2026-11-13 and its cases on 2026-11-14 (#2113), by § *A design is chosen by the standing
test*.

A defined type names the values once, in one place that a docstring, a `show` method and a test
can reach. Its inner constructor checks the values, as § *Constructor Pattern* states, so a value
that is wrong fails where it is made. This matters most for a type that a user builds by hand or
reads directly. `(; a, b) = x` also works on a struct, so a caller that destructures by name does
not change. A struct of the same fields has the layout of the named tuple, so the type costs no
performance.

| Case | Form |
| --- | --- |
| The caller uses the keys as keys: it splats the bundle as keywords, merges it, walks it with `pairs` or `map` by key, or compares key sets. Or the keys are data, such as the names that a user gives | The named tuple stays. Julia keyword arguments are a named tuple, and a struct needs a conversion back at each splat |
| A bundle whose callers read fixed fields by name, as a record (`summary_options`) | A private defined type |
| A public verb that returns data | One `…Result <: AbstractResult` for each return shape, as `ForecastSummaryResult` is. A table also takes a `DataFrames.DataFrame` method, as `PerformanceSummaryResult` has |
| A public transform that also gives a count or an index | A plain tuple, as `findmax` returns: `pnl, n = panel_align_active(pnl, fields)` |
| An interface method that an extension implements | One `public` type for each return shape. The implementer builds it, so the type is the contract that the constructor checks |
| A private function with the shape of a public type | That public type |
| A private helper that is transient: every caller takes it apart at once, it has at most three values, and no two values have one type | A plain tuple, as `a, b = f(x)` takes it |
| Every other private helper: the value travels (it is returned whole, passed to a call, stored or collected), it has more than three values, two values have one type, or its shape is shared | A private defined type, one for each shape. A positional swap of two values of one type is silent |
| An accumulator that each step rebuilds by field (`(; acc..., pos = …)`), or a `merge` that adds or replaces a field of a record | The private type of the record. A replaced field goes through `rebuild_struct` (rule 6 of #2072). A hot loop is measured, and a measured loss keeps the named tuple |

**The name of a new type.**

| Kind | Name |
| --- | --- |
| Data, public or from an interface method | `…Result <: AbstractResult`, in `GLOSSARY.md` |
| Parts of a configuration, public | A noun with no `Result` and no supertype, as the type that `range_tails` returns holds two risk measures |
| A private record | A noun that names what it holds, with no supertype, as `CoverageCounts` |
| The result of one private fit or solve | `…Fit <: AbstractResult`, as `ElasticNetFit` |

A new type is never a `…State`, because that name belongs to a Partial Fit State (ADR 0106).

`code_health/forward_survey.jl <file>` reports each method that returns a named tuple, as a
finding of the shape `named tuple`, with the verdict of this table: `keep (keys)`, or `go` with
the form in its reason. `RULED_NAMED_TUPLES` holds the verdicts that the parse cannot read. A
`review` finding asks for the transient test, which needs the callers and the types of the values.
This is part of the sixth condition of #404. A finding that your change adds takes the form of
the table. A finding that you did not add belongs to the build ticket of its directory under
map #2072.

## The simple form wins

Write the simplest code that does the work. A layer, a closure, a type, a macro or a generated
method is a cost: the reader must follow it, and a test must reach it. Add one only when it buys
at least one of these gains:

- a useful abstraction for a known future development,
- performance,
- architecture,
- ergonomics,
- maintainability,
- usability.

A form that buys none of them is needless complexity. Replace it with the simple form. When you
review a complex form, name the gain that it buys. If you cannot name one, the simple form wins.
When two forms each buy a gain, § *A design is chosen by the standing test* picks between them.

**Prefer a method for each type over a new dependency** for work in the style of reflection.
Derive the field list, write the constructor name once for each type, and use the ordinary
keyword constructor.

### A function argument is passed only when the callee controls the call

A `do` block or a lambda passes a function, not a value. Pass a function only when the callee must
decide when the function runs, how many times it runs, or inside what it runs:

- **Zero times or once, by a decision of the callee.** A memoise verb such as `state_build!` runs
  the builder only when its key is not registered. `get!` builds a default only when the key is
  missing, and a lazy message is built only when the check fails.
- **Many times.** `map`, `sum`, `findall`, `stencil_table` and `finite_difference_gradient` call
  the function once for each item.
- **Between steps of the callee.** A hook such as the one of `frontier_sweep!` or
  `exp_weighted_pass!` runs inside a loop that the callee owns.
- **Inside a scope.** `with_config` sets a `ScopedValue` for the time that the function runs.

If the callee calls the function once, with no condition and with nothing around it, pass the
value. A scope that a caller opens only to give settings to one call is the same case. Give the
call a keyword instead. For example, `suggest_declared_key` passes its configuration to
`did_you_mean` in the keyword `sd`. It does not open a `with_string_distance` scope for that one
call (#1839). A value that the callees of one call read down a chain of calls is an argument of
each, not a scope. The online head passes the `ProjectionStep` of a row to the rule, and the rule
passes it to `project` (#2485).

A `do` block that a memoise verb takes is not a candidate. In
`state_build!(model, prefix, :W1_vr_sk_kt) do … end`, the value form builds the variables and the
`PSDCone` constraint before `state_build!` looks at the key. Each call that finds the key
registered then adds an unused copy to the model. The `do` block returns the registered entry and
builds nothing (ADR 0037).

The rule holds by review.

## Branches that share an outcome are one branch

When two branches do the same thing, write one branch whose condition joins theirs. Each branch
is a path that the reader must follow and that a test must reach, so a chain of branches with one
outcome costs more to read and to test than one branch. Merge these four shapes:

- **Two exits in a row with the same body**, which ends in `return`, `continue`, `break`, `throw`,
  `error` or `rethrow`. Join the conditions with `||`. The form `c || return x` exits when `c` is false,
  so its condition is `!c`.

  ```julia
  if n < 2 ||
     !isfinite(m) ||
     (!isnothing(mt.min_obs) && n < mt.min_obs) ||
     (!isnothing(mt.min_periods) && T / window < mt.min_periods)
      return false
  end
  ```

- **Two adjacent arms of an `if` chain with the same body.** Join the conditions with `||`, as in
  `elseif (i == k && j == l) || (i == l && j == k)`.
- **An `if` with no `else` whose body is only an `if` with no `else`.** Join the conditions with
  `&&`.
- **An `else` whose body is only an `if`**, a ternary included. Write it as an `elseif`.

The merge costs nothing at run time. `||` and `&&` evaluate from left to right and stop at the
first operand that decides the result, so the merged condition tests the same conditions in the
same order.

Keep the branches apart in two cases, because the merge makes the text harder to read:

- A later exit whose condition calls a function whose name ends in `!`. In a merged
  `posdef_accepts(pdm.alg, X) || zero_variance_block!(f, X)`, the change of `X` happens only
  when the first test fails, and the reader of the condition does not see that.
- An `else` whose `if` tests the same condition as the last `if` of the first arm. The two arms
  are a table of two rows and two columns, and the nesting shows the table.

`test/test_81_one_outcome_branch_census.jl` gates the rule over `src/` and `ext/`. A site whose
merge makes the text harder to read for a different reason goes on its `KEEP` list with that
reason.

## A hot path is measured, and its results stay bit-identical

A **hot path** is code whose time grows with the observations, the assets or the folds: a loop
over observations, a fit that a fold repeats, a kernel that each step of an online fold calls.
The static gate of ADR 0175 reads a trap from the text of one definition. These rules cover what
only a measurement shows. [`.github/prompts/performance-pass.prompt.md`](../prompts/performance-pass.prompt.md)
is the workflow that applies them.

- **The slice that a kernel reads is contiguous.** An array of rank three holds its observations
  on its last axis (ADR 0230), so `view(A, :, :, t)` is one block in memory and BLAS takes it
  directly. A matrix stays `observations × assets`, as `X` is. When a hot loop reads a strided
  slice, change the layout of the array that it reads, not the loop.
- **A stage reads a view of the history that the stage before it wrote.** A copy of a history
  costs its full size at each fit, and it was the largest saving of #1973.
- **A loop allocates its buffers once for each task.** A threaded loop over observations takes its
  buffers from `FLoops.@init`, sized for the largest observation, and writes each observation into
  them. A buffer takes the element type of the arrays that it holds, as the numeric rule above
  states.
- **Arrays that grow together share one backing.** Two histories that a fold appends to at the
  same rows are views of one array. An append writes into spare capacity that the backing holds,
  and the backing doubles when the capacity runs out. A `vcat` at each step copies every row that
  the history holds.
- **Each block of a result is computed once.** Do not form a product to read one block of it, and
  do not compute again a block that an earlier step holds.
- **A branch that a speed-up adds is a method.** The fast case and the general case dispatch on a
  type or a `Val`, as § *A branch that a type decides is a method* states, so the complexity gate
  stays green.
- **A speed-up keeps every output bit-identical.** A probe of the configurations that the change
  reaches, mixed element types among them, compares every output with the base bit for bit. One
  cause of a difference is accepted: a change of the order of a sum, or a BLAS call that now
  takes a contiguous slice, which moves the last few bits. The commit, the ADR of the change and
  `docs/src/next_release/<feature>.md` then state the largest relative change and its cause. Any
  other difference is a defect of the change.
- **A claim of speed is a measurement of one run.** The base and the change run in the same
  process order, single-threaded, as the median of five fits after a warm-up. A comparison with
  another library times that library in that same run.

## A closure captures no boxed variable

A closure captures each local variable of the function that it reads. Julia boxes a captured
variable that the function assigns more than once, or that the closure assigns (`Core.Box`).
Lowering makes this choice before inference, so the box holds a value of no known type, and each
read of it is a dynamic call. A comprehension, a generator, a `do` block, a local function and the
closure that a JuMP macro writes for a container are closures. A local function that calls itself
captures its own name. The boxes that #2871 removed made a call up to 26 times slower.

- **A value that replaces a captured variable takes a new name.** Write `L0` and then `L`, not `L`
  twice. A value that a branch picks is one expression, `x = flag ? a : b`, or a tuple of them.
- **A local function declares its own variables `local`**, or names them with a name that the
  function around it does not assign. A closure that assigns a name of the function around it
  writes that variable, which is a defect even where the order of the calls hides it.
- **A closure computes from its argument a value that the function would advance**, as
  `lam = decay^(k - 1)` in the closure of `map(1:K) do k`, and not `lam *= decay` on a variable
  of the function. A `Ref` is the form only where no closed form exists.
- **A local function that calls itself is a loop**, or a function of the module.
- **A capture that only a comparison reads is a `Base.Fix2`**: `findfirst(==(a), nx)`, not
  `findfirst(x -> x == a, nx)`.
- **`let x = x` binds a capture once** where a new name reads worse, as in a macro that parses its
  arguments into a variable.

`test/test_93_boxed_capture_census.jl` gates it. It reads the lowered body of each method of the
package and of its loaded extensions, the keyword bodies, the macros and the methods of an `@eval`
included, and fails on a box that its `KEEP` list does not name. `KEEP` holds each kept box with
its reason. It is empty.

## A JuMP model is built in the measured forms

Issue #2062 measured each choice that a builder of a JuMP model makes. The probes ran in a bare
process that loads JuMP, Clarabel and HiGHS only, on N = 100 assets and T = 1000 observations, as
the minimum of many builds after a warm-up. Each pair of forms gave the same row to MOI, unless the
rule says otherwise. These rules bind every builder under `src/` and `ext/`.

These rules choose between forms that give the same programme to the solver. Two forms that give
different programmes, whose cost moves in opposite directions on different solvers, fall under the
bullet *Forms that trade one advantage for another go behind types* of § *A design is chosen by the
standing test*: both stay, behind types.

A change to an existing site passes a stop rule. It saves at least 1 % of the build time or of the
bytes of the typical model that reaches the site, or it moves the solve time by at least 5 %. The
typical model is a `MeanRisk` on the same N and T. Its build costs 1.8 MiB for a variance, 44 MiB
for a conditional value at risk, and 309 MiB for an approximate ordered weights array before #2062.

**Every expression and every row stays registered.** A builder registers each entry with
`state_set!` under its prefix, or with a named macro. A user introspects the model, and a
report reads it, so no speed gain trades a registration away. A model that the library does not
return can hold anonymous entries: the model of a risk value, of a weight finaliser, of a
projection, of an entropy pooling posterior or of a path score. A named macro and an anonymous
macro that `state_set!` registers cost the same.

| Choice | Rule | Measurement |
| --- | --- | --- |
| Where the arithmetic is done | Do the arithmetic on JuMP expressions inside the macro of the row, or inside a registered `JuMP.@expression` | A vector on T built in a local before the macro: 35.1 MiB against 23.7 MiB in the macro. A scalar on N: 108 KiB against 92.5 KiB, below the stop rule, so both forms are correct for a scalar |
| A negated series | Write the minus inside the macro of the row, `-net_X - …` or `wr .- net_X`. When many builders read the negated series, build it once in a registered `JuMP.@expression` that each of them reads, as `risk_series` does for the gain tail (`gain_net_X`) and for the drawdown path (`neg_dd`) | A negated copy before the macro: 31.1 MiB against 24.7 MiB. A sign variable, `sg * net_X`, gains nothing, because the macro copies the product again |
| A sum over one axis | Write one `sum(view(A, :, j))`, or one `LinearAlgebra.dot(view(c, t, :), view(A, t, :))`, for each row or column. Never `sum(A; dims = d)`, `mean(A; dims = d)`, or a `reduce` or `mapreduce` with `dims` on a JuMP array | Base reduces over an axis with a plain `+`, which copies each partial sum. The robust conditional value at risk: 781 MiB against 107 MiB for each row, so its model built in 664 ms and 861 MiB, against 1954 ms and 2210 MiB. The column sums of the ordered weights array: 144 MiB against 1 MiB, so its approximate model built in 70 ms and 70 MiB, against 129 ms and 308 MiB |
| An expression built in a loop | `JuMP.add_to_expression!`, or a generator inside the macro. Never `+=`, `-=` or their broadcast forms `.+=` and `.-=` | 26.8 KiB and 28.4 KiB against 718 KiB on N terms |
| A dot product | `LinearAlgebra.dot(c, w)` or `transpose(c) * w`. Never `sum(c .* w)` | 13.2 KiB against 62.5 KiB |
| A shared expression | Register it once, and let each row read the entry | Five rows that read the entry: 116 KiB. The same rows with the expression inlined: 149 KiB |
| A vector of rows | One vector-valued row, with the comparison unbroadcast, for every model and every solver. Keep a container `[i = 1:N]` for a cone of each index | The form does not depend on the solver: JuMP converts each form to the other when a solver needs it. The probe added the JuMP build and the copy to Clarabel, SCS and HiGHS over a thousand rows. The vector row was cheaper at every size from 3 to 102 terms in each entry (31.8 ms against 35.5 ms at 3 terms, 347 ms against 361 ms at 102 terms). The JuMP build alone favours the vector row up to about 12 terms, and costs up to 25 % more for a dense row (47 ms against 35 ms at 102 terms). Clarabel and SCS copy the vector row 25 to 30 % faster, and HiGHS copies scalar rows faster. The rows of the discrete allocator hold 2 or 3 terms, and their vector form builds 13 % faster and copies faster or equal on all three solvers. The step rows of `path_budget_constraint!`, 3 terms for each asset, on a thousand periods and 100 assets: the build and the copy took 1438 ms against 1961 ms on Clarabel, and 559 ms against 763 ms on SCS (R51 of #1817). A site whose vector form fails the stop rule keeps its broadcast row in the `KEEP` list of the census, with the measurement |
| A bound on one variable | A variable bound, `lower_bound = 0`. A bound that scales with `k`, such as `w ⊖ k * lb`, stays a row | A thousand bounds: 179 KiB, against 767 KiB for one vector row and 963 KiB for a thousand rows. The solve is the same |
| The sense of a row | `expr >= 0` and `expr in MOI.GreaterThan(0)` are equal. Use the set when the caller passes it | The same row and the same bytes |
| The circled operators | Keep `⊖`, `⊕` and `⊙` on a rate that can be a scalar or a vector, because they keep the number types open | The same bytes as the plain operators, except `scalar ⊙ w`, which costs 49 KiB more on N terms, below the stop rule |
| String names | Keep `JuMP.set_string_names_on_creation(model, str_names)`, with `str_names = false` by default | A named `@variable` of a thousand entries with names is 2.6 times slower |
| The model | `JuMP.Model()`, with `JuMP.set_optimizer` at the solve | The only form that serves a list of solvers. A direct model of JuMP binds the model to one solver, so the next solver of the list cannot take it, and a solver that takes no change after the first copy refuses it (Clarabel refused the first variable). `add_bridges = false` refuses each row that the solver does not take in its own form (Clarabel refused the scalar equality rows). The build costs the same in `Model()` and in `Model(optimizer)` |
| Plural macros | One singular `@variable`, `@constraint` or `@expression` for each entry. Never `@variables`, `@constraints` or `@expressions` | A plural block builds the same model, with the same bytes and time, and the formatter aligns its lines far to the right |

`test/test_88_jump_build_form_census.jl` gates the plural macros, the sums over an axis, the
updates `+=` and `.+=`, the `sum(c .* w)` and the broadcast comparison of a row. The other rules
have no static form that a census can read, so a review reads them.

## Return Type Annotations

[`julia-return-types.instructions.md`](julia-return-types.instructions.md) owns the annotation of
a return type. § *A function returns a defined type or a plain tuple, not a named tuple* owns the
kind of value that a function returns.

## A problem is built in a fixed order

Build a solver problem, a stacked matrix, or a sum whose rounding the order can move from a sorted
key list, `sort!(collect(keys(d)))`, or from an ordered container. Do not take the iteration order
of a `Dict` or a `Set`. That order follows the insertion history and the rehashes of the container.
So one view set can stack its blocks in two orders, and two orders give two problems whose
solutions differ in the last digits. A test that compares such a solution then passes alone and fails beside
other test sets. The entropy pooling solve stacks its view blocks by sorted key since #1751.

## The caller owns the settings of a solver

The library does not write a tolerance, an iteration limit or any other setting of a solver. Each
setting comes from the `Solver` that the caller gives. A problem that needs a tighter solve to
hold its answer states that need, with the measured value, in the docstring that the caller
reads. The caller then sets it.

## Code Organization

- **File naming.** A numeric prefix on each source file states its load order, as in `src/01_Base/02_TypeRoots.jl`. A prefix is unique within its directory, and the `include` list of `src/PortfolioOptimisers.jl` is the listing of `src/` sorted by prefix, so the number on a file is the order it loads in. A new file takes the next free number of its directory, or renumbers the files that load after it. `docs/src/public_api/` and `docs/src/private_api/` are each numbered the same way, to read beside `src/`. `test/test_47_alias_and_module_census.jl` gates both claims (ADR 0147).
- **Letter parts.** Cut a file into letter parts when it is over the size threshold of ADR 0101 and holds one subject in a logical order. The parts add the suffixes `_a`, `_b`, and so on to its name. For example, `src/05_Moments/05_Gerber/03_GerberIQCovariance_a.jl` and `src/05_Moments/05_Gerber/03_GerberIQCovariance_b.jl` are the two parts of one file. The parts keep the number of the file, load in letter order, and count as one entry of the directory, so a run starts at `_a` and leaves no letter out. A cut falls before a documented definition, and each part takes as many definitions as fit under the threshold with room for its own `export` line. Do not cut a file that mixes subjects this way. It becomes a directory of files, one subject to a file (ADR 0179). `test/test_47_alias_and_module_census.jl` gates the run (ADR 0178).
- **Directories.** A family of files under one subject is a directory, numbered as one entry of its parent, and its files are numbered inside it. For example, `src/05_Moments/05_Gerber/` holds the three Gerber-family covariances, and `src/17_Optimisation/05_JuMP/` holds everything that builds the JuMP model. A file whose subject already has a directory goes into it. A family of two or more files at the top of a directory that reads as one subject takes a directory of its own (ADR 0150). `docs/src/public_api/` and `docs/src/private_api/` each carry one page per source file at the same path, so a directory in `src/` is a directory of pages on each mirror (ADR 0128).
- **Module structure.** Each submodule covers one domain, such as moments, risk or priors.
- **Type hierarchy.** Subtype the right abstract type: `AbstractEstimator`, `AbstractAlgorithm` or `AbstractResult`.
- **Declarations.** A source file ends with its `export` line and its `public` line, as the next section states. Do not declare internal helpers.

### A user-facing name is declared without approval

The maintainer ruled this in #1489. A name that users are meant to extend is `public`: an
abstract type that they subtype, and a verb that a subtype implements. A name that users are meant
to use directly is exported: a type that they construct, a function that they call. When a name is
plainly one of the two, declare it in the change that adds it. Ask the maintainer only when it is
not clear whether users extend or use the name at all.

- An `# Interfaces` section marks an extension point (ADR 0154), so its type and the verbs it
  names are `public`. A family whose concrete members are exported is an extension point.
- A helper that the section tells an implementer to call is `public` too. Name a caller or a
  check that the library runs in plain code, with no link. ADR 0154 states the rule, and
  `test/test_66_public_declaration_census.jl` gates it.
- Users extend an abstract type and do not use it, so it is `public`, not exported. Export one
  only when it is clear that users write it by name in their own code. Ask when it is not clear.
- Internal machinery stays undeclared. A name that only the library calls is neither.
- A keyword verb that is kept as a convenience for the user is exported or `public`, as
  § *A wrapper is for convenience or for a dispatch problem* states.

`test/test_43_exported_abstract_type_census.jl` holds every exported and every `public` abstract
type on an allow-list, so a change that declares an abstract type also edits that list. **Do not
restate the count of that list in any file.** The count changed four times, and each written copy
became out of date.

## Composability

- Design estimators and algorithms so that they compose.
- Accept other estimators and algorithms as parameters where it fits.
- Return a result type that holds the outcome, so that a later call can take it as input.
- Implement `factory(estimator, w::ObsWeights)` to propagate observation weights through composed estimators.
- Implement `port_opt_view(estimator, i)` and `obs_weights_view(estimator, i)` to support windowed or cross-validated slicing.

## Error Handling

- Use the custom exception types, each a subtype of `AbstractPortfolioOptimisersError`:

  - `IsEmptyError` for empty collections.
  - `IsNothingError` for unexpected `nothing` values.
  - `IsNonFiniteError` for non-finite numbers.

- Use the `Base` exception types for the other two cases. They are not subtypes of
  `AbstractPortfolioOptimisersError`:

  - `DimensionMismatch` for size mismatches.
  - `DomainError` for out-of-range values.
