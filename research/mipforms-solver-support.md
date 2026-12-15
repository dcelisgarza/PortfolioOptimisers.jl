# The MIP solvers and bridges for indicator, SOS1 and semicontinuous forms

Ticket: #2836, child of the map #2835. Date of the reading: 2026-12-15.

## Versions read

- The repo has no `test/Manifest.toml`. `test/Project.toml` and `Project.toml` pin `JuMP` to 1.30 to 1.33, `HiGHS` to 1.19 to 1.29, and `Pajarito` to 0.8.
- I read the Julia depot copies: `MathOptInterface` 1.56.1, `JuMP` 1.33.0 (and 1.32.1), `HiGHS.jl` 1.29.0 with `HiGHS_jll` 1.16.1, `Pajarito` 0.8.3.
- The newest releases that I saw on 2026-12-15: HiGHS 1.16.1 (2026-12-02), `HiGHS.jl` 1.29.1 (2026-12-14), `MathOptInterface` 1.56.1 (2026-12-08).
- The other wrappers I read at the head of their default branch on 2026-12-15, not at a tag. Their `Project.toml` versions are in the table.
- Nothing was run. Every claim is from source or from a docs page.

## Table 1: native support per solver

"Yes" means the wrapper has a `MOI.supports_constraint` method that returns true, so no bridge runs. "No" means that JuMP bridges the set, or fails.

| Solver (wrapper version) | Licence | Indicator | SOS1 | Semicontinuous |
| --- | --- | --- | --- | --- |
| HiGHS (`HiGHS.jl` 1.29.0 / `HiGHS_jll` 1.16.1) | MIT | No | No | Yes, with limits (see below) |
| Pajarito 0.8.3 | MPL-2 | No | Only if `solve_subproblems = false` and the OA solver has it | No |
| SCIP (`SCIP.jl` 0.12.8) | Apache | Yes, but only `ACTIVATE_ON_ONE` with `LessThan`. The default bridges turn the other forms into it. | Yes | No |
| Gurobi (`Gurobi.jl` 1.10.0) | Commercial | Yes, inner set `LessThan`, `GreaterThan` or `EqualTo`, both activation values | Yes | Yes |
| CPLEX (`CPLEX.jl` 1.2.0) | Commercial | Yes, inner set `LessThan`, `GreaterThan` or `EqualTo` | Yes | Yes |
| Xpress (`Xpress.jl` 0.18.3) | Commercial | Yes, inner set `LessThan`, `GreaterThan` or `EqualTo` | Yes | Yes |
| Mosek (`MosekTools.jl` 0.15.11) | Commercial | No | No | No |
| Cbc (`Cbc.jl` 1.4.0) | EPL | No | Yes | No |
| GLPK (`GLPK.jl` 1.3.0) | GPL | No | No | No |

Licences are from the JuMP installation page (https://jump.dev/JuMP.jl/stable/installation/).

Sources for the cells, by file (all read, none run):

- HiGHS: `HiGHS/5vTHU/src/MOI_wrapper.jl` in the depot. The only matches for `Indicator` or `SOS` are none. `supports_constraint` for `Semicontinuous{Float64}` and `Semiinteger` on `VariableIndex` returns true (section "Semicontinuous and Semiinteger", about line 3129).
- HiGHS core: in v1.16.1 the C API header `highs/interfaces/highs_c_api.h` has no indicator or SOS name. `highs/mip/HighsMipSolver.cpp` and `HighsMipSolverData.cpp` have no word `indicator`. A maintainer wrote on the HiGHS tracker (issue 2148, closed 2025-01-24) that HiGHS does not even convert SOS to MIP rows. Two pull requests named "Add indicator constraints" (2878) and "Original indicator constraints commit" (2880) merged on 2026-03-01 and 2026-03-02 into side branches. Their code is not in the v1.16.1 source that I read, and `HiGHS.jl` has no wrapper for it. So I count HiGHS as having no indicator.
- Pajarito: `Pajarito/mhMdw/src/MOI_wrapper.jl`, `supports_constraint` methods. It supports `Integer`, `Zeros`, `Nonnegatives` and its own OA cones. It supports `SOS1` and `SOS2` only when `!opt.solve_subproblems` and the OA solver supports them (default `solve_subproblems = true`, `src/optimizer.jl`). `src/MOI_copy_to.jl` throws `MOI.UnsupportedConstraint` for any other pair. `src/models.jl` re-adds the SOS sets to the OA model with `@constraint(oa_model, x in si)`. So Pajarito passes SOS to its MIP oracle, and refuses Indicator and Semicontinuous. JuMP bridges those before they reach it.
- SCIP: `src/MOI_wrapper/indicator_constraints.jl` (one `supports_constraint`, `Indicator{ACTIVATE_ON_ONE,LessThan{Float64}}`), `sos_constraints.jl` (`SOS1{Float64}`, `SOS2{Float64}`), and no `Semicontinuous` in `variable.jl`.
- Gurobi: `src/MOI_wrapper/MOI_indicator_constraint.jl` (`S<:_SUPPORTED_SCALAR_SETS`, defined as `GreaterThan`, `LessThan`, `EqualTo`), `MOI_wrapper.jl` (`SOS1`, `SOS2`, `SecondOrderCone` on `VectorOfVariables`; `Semicontinuous`, `Semiinteger` on `VariableIndex`).
- CPLEX: `src/MOI/indicator_constraint.jl` and `src/MOI/MOI_wrapper.jl`, same shape as Gurobi.
- Xpress: `src/MOI/MOI_wrapper.jl` (`Indicator{A,S}`, `SOS1`, `SOS2`, `SecondOrderCone`, `RotatedSecondOrderCone`, `Semicontinuous`, `Semiinteger`).
- Mosek: `MosekTools.jl` `src/constraint.jl` and `src/variable.jl` have no indicator, SOS or semi set.
- Cbc: `src/MOI_wrapper/MOI_wrapper.jl` (`SOS1`, `SOS2` on `VectorOfVariables`; variable sets stop at `Integer`).
- GLPK: `src/MOI_wrapper/MOI_wrapper.jl` has none of the three.
- Not read: COPT, KNITRO, cuOpt, and other commercial or niche wrappers.

### HiGHS semicontinuous limits (it is the one native form on HiGHS)

- The set must be on a variable that has no other bound. `add_constraint` calls `_throw_if_existing_lower` and `_throw_if_existing_upper` (`MOI_wrapper.jl`). The library declares `lw` and `sw` with `lower_bound = 0` (`src/17_Optimisation/05_JuMP/02_JuMPConstraints/04_WeightConstraints.jl`, lines 355 and 356). A `Semicontinuous` set on those variables would throw until they are declared bare.
- The lower value must not be negative, and the upper value is capped at `kMaxSemiVariableUpper = 1e5` (`highs/lp_data/HConst.h`). An upper above the cap is tightened with a warning when `1e5 > kLowerBoundMu * lower` fails to hold, and it is an error otherwise (`highs/lp_data/HighsLpUtils.cpp`, v1.16.1). So the upper must be finite and sane.

## Table 2: the MOI bridges

All read from `MathOptInterface/Hq9oq/src/Bridges/Constraint/bridges/` (1.56.1). All of them are in `add_all_bridges`, so `JuMP.Model(optimizer)` has them by default (`src/Bridges/Constraint/Constraint.jl`). The "first version" column is from `docs/src/changelog.md` of MOI. Pre-1.0 numbers are the changelog's own.

| Bridge | Source set to target | Needs | No bound: when and what | First MOI version |
| --- | --- | --- | --- | --- |
| `IndicatorToMILPBridge` | `Indicator{A,S}` on `VectorOfVariables` or `VectorAffineFunction` to one slack variable `y`, the row `f + y in S`, and a big-M row `y <= M*z` (or `y >= M*z`) | Finite bounds on every variable of the indicated function `f` (the second entry). The indicator variable must be in `ZeroOne`. `S` is `LessThan`, `GreaterThan` or `EqualTo`. | `final_touch` throws `Bridges.BridgeRequiresFiniteDomainError`. `final_touch` runs inside `optimize!` (`bridge_optimizer.jl`: `optimize!` calls `final_touch`), so the error comes at solve time, not when the row is added. A non-binary `z` throws `AddConstraintNotAllowed` in `final_touch`. | 1.22.0 (2023-11-06) |
| `IndicatorSOS1Bridge` | `ACTIVATE_ON_ONE` indicator on `VectorAffineFunction` to the row `f + y in S` and `SOS1([y, z])` | The solver takes `SOS1` with a continuous member. No bounds. | If the solver has no `SOS1`, the bridge is not picked. `supports_constraint` was fixed in 1.31.0. | 0.9.8 (2019-12-19) |
| `SOS1ToMILPBridge` | `SOS1` on `VectorOfVariables` or `VectorAffineFunction` to binaries `z_i`, rows `l_i z_i <= x_i <= u_i z_i`, and `sum z_i = 1` | Finite bounds on every `x_i`. | `final_touch` throws `BridgeRequiresFiniteDomainError`. | 1.22.0 |
| `SOS2ToMILPBridge` | the same for `SOS2` | The same. | The same. | 1.22.0 |
| `SemiToBinaryBridge` | `VariableIndex` in `Semicontinuous{T}` or `Semiinteger{T}` to a binary `z`, rows `x <= u z` and `x >= l z` (and `Integer` for the semi-integer) | The set holds the bounds, so no other bound is needed. Both ends must be finite, and the variable must have no other bound. | `bridge_constraint` throws `AddConstraintNotAllowed` for an open interval, at add time (fixed in 1.50.0). `final_touch` throws `LowerBoundAlreadySet` or `UpperBoundAlreadySet` if the variable also has an `EqualTo`, `GreaterThan`, `LessThan` or `Interval` bound. | 0.9.14 (2020-05-30) |
| `IndicatorActiveOnFalseBridge` | `ACTIVATE_ON_ZERO` indicator to `ACTIVATE_ON_ONE` on a new binary `y` with `z + y = 1` | Nothing. | No error of its own. | not named in the changelog that I read (it is in the default list in `Constraint.jl`) |
| `IndicatorGreaterToLessThanBridge`, `IndicatorLessToGreaterThanBridge` | flip the inner set of an indicator (for SCIP, which takes only `LessThan`) | Nothing. | No error of its own. | 1.7.0 (2022-08-16) |
| `SplitComplexIndicatorEqualToBridge` | complex `EqualTo` indicator to two real ones | Nothing. | No error of its own. | 1.49.0 (2026-01-30) |

How the bounds are read (`Utilities/variables.jl`, `get_bounds`): the function reads only the variable constraint indices `VariableIndex` in `Interval`, `EqualTo`, `Semicontinuous`, `Semiinteger`, `LessThan` and `GreaterThan`, and `ZeroOne` (clamped to [0, 1]). It never reads an affine row. For an affine function it sums `coefficient * bound` over its terms. A variable with an infinite end gives `nothing`, and the bridge throws. The MOI error message says it outright: a common mistake is to add variable bounds with `@constraint`, and the fix is `@variable(model, 0 <= x <= 1)` (`Bridges/Bridges.jl`, `showerror` of `BridgeRequiresFiniteDomainError`). It also warns not to add huge bounds, since the big-M comes from them.

Where the bounds are read from: the bridge reads the model below the bridge layer (`recursive_model`). For a solver with the incremental interface (HiGHS) this is the solver, which stores variable bounds. For a solver without it (Pajarito), `MOI.instantiate` puts a `CachingOptimizer` with a plain model under the bridge layer (`src/instantiate.jl`, lines 185 to 190), so the bounds are in that cache. I did not run this. The test must show it for Pajarito.

Which bridge MOI picks on HiGHS: HiGHS has neither `Indicator` nor `SOS1`, so `IndicatorSOS1Bridge` is not available. The route through `IndicatorToMILPBridge` is one hop. The other route, `IndicatorSOS1Bridge` then `SOS1ToMILPBridge`, would need a bound on the unbounded slack `y`, and would throw. I did not run which path `LazyBridgeOptimizer` picks. A test should call `MOI.Bridges.print_active_bridges`.

## Point 3: our case

What the library states (read in this worktree):

- `w` is a free variable: `JuMP.@variable(model, w[1:size(X, 2)])` in `src/17_Optimisation/05_JuMP/01_Base_JuMPOptimisation/05_JuMPModelSetup.jl` line 70. It has no variable bound.
- The weight bounds are rows, not variable bounds. `set_weight_constraints!` writes `sc * (x ⊖ k * b) >= 0` and `<= 0` as the keys `w_lb` and `w_ub` (`04_WeightConstraints.jl`, lines 218 to 229). When `k` is a variable, the bound is `k*b`, not a number.
- `declare_mip_gate!` (`01_MIPIndicators.jl`, line 893): the binary `z` is a true binary. When `k` is a variable, the gate `g` has `lower_bound = 0` and no upper bound. Its upper limits `g <= k` and `g <= M_s z` are rows. When `k` is a number, `g === z`.
- `mip_wb` (line 826) writes `w_mip_lb` and `w_mip_ub` as rows `wl - lb*gl >= 0` and `wu - ub*gu <= 0`.
- `set_mip_quantile_risk_constraints!` (`01_XatRiskConstraints.jl`, line 121): `risk` is a free variable (`JuMP.@variable(model)`), `z` is a binary vector, the exceedance row is `sc * ((series + b*z) .+ risk) >= 0`, and the cardinality row bounds `sum(z)`. `series` is affine in `w`. The big-M `b` comes from `mip_big_m` (line 539), which is `w_gross_ub * mip_series_spread(alg, X)` when the gross bound is known, else `1e3`.
- The only places where the library sets a variable bound by a call are `lower_bound = 0` on `lw`, `sw`, `wp`, `wn` and the gate `g`, and the temporary `set_lower_bound(v, 0)` and `set_upper_bound(v, 1)` in `linear_relaxation` (`04_WeightConstraints.jl`, lines 1271 and 1272), which acts on a copy.
- A search of `src/` for `MOI.Indicator`, `Semicontinuous`, `SOS1` and `=> {` finds nothing. The library uses none of these forms now.

Answer: no, a bridge would not find a bound for `w`, for the gate `g`, or for the exceedance row of `MIPValueatRisk`.

- `w`: free, so `get_bounds` gives `nothing`. The rows `w_lb` and `w_ub` are not read.
- the gate `g`: the interval is `(0, +Inf)`, which is open, so it gives `nothing`. The upper limit is in rows only.
- the exceedance row: the function inside an indicator would be `series_t + risk`. It holds every `w_i` and `risk`. `w` and `risk` are free. The binary `z` is fine (its bound comes from `ZeroOne`).
- So a model as written, with an indicator on HiGHS or Pajarito, builds and then throws `BridgeRequiresFiniteDomainError` at `optimize!`. A native indicator solver (Gurobi, CPLEX, Xpress, SCIP) needs no bound.

What the model must add so that a bridged form solves on HiGHS:

1. Finite variable bounds on every variable that appears in an indicated row. Write them as variable bounds (`JuMP.set_lower_bound` and `set_upper_bound`, or `@variable(..., lower_bound = , upper_bound = )`), never as `@constraint`. For `w_i`: use the finite entries of `wb.lb` and `wb.ub`. For an infinite entry, use a bound from the gross exposure bound (`|w_i| <= w_gross_ub`), as `mip_big_m` already does. When `k` is a variable, `w` scales with `k`, so the model also needs a finite upper bound on `k`, and the bound of `w_i` is that bound times the weight bound.
2. A finite interval for `risk`. `mip_big_m` already computes a magnitude `w_gross_ub * mip_series_spread`, which bounds `|series_t|`. The same number bounds `risk` as `[-U, U]` where the model keeps `risk` as the quantile of a series in that range.
3. For a gate row such as `z => {g == k}` and `!z => {g == 0}`: an upper bound on `g`, equal to the upper bound of `k`.
4. Keep the rows if the maintainers want them. The bounds are then a duplicate, so they add no solve cost, but they must be valid for every feasible point. A wrong tight bound cuts feasible solutions without a warning.
5. The resulting big-M is the interval arithmetic of the per-variable bounds, `M = max(0, lower(f) - bounds(f).lower)` (`IndicatorToMILPBridge.jl`, `_bound_slack`). For `series_t + risk` this sums `|X_ti| * bound(w_i)` over all assets and does not use the gross exposure budget. It is looser than the hand-written `b = w_gross_ub * spread`. A bridged form is correct, and its relaxation is weaker. The hand-written big-M rows stay the better form on HiGHS and Pajarito. The indicator form pays for itself only on a native solver.

Semicontinuous on HiGHS: the weight form `w_i = 0 or lb_i <= w_i <= ub_i` fits `Semicontinuous(lb, ub)` on `lw` and `sw`, if `lb >= 0` and `ub` is finite and at most 1e5. The variables must be declared with no lower bound, which differs from the library today. A free `k` makes the bound `k*b` a row, so semicontinuous covers only a numeric `k`.

## Point 4: vector syntax and registration

Read in `JuMP/mGS5p/src/indicator.jl`, `src/macros/@constraint.jl` and `test/test_constraint.jl` (JuMP 1.33.0; 1.32.1 has the same test).

- `@constraint(m, [i = 1:N], z[i] => {x[i] <= 0})` is the ordinary indexed form. The macro builds a container with `Containers.container_code` and registers it with `_finalize_macro(...; register_name = name)`. A name before the index set (`@constraint(m, name[i = 1:N], ...)`) registers one named container `m[:name]`. This is the same path as every other `@constraint`.
- `z .=> {x .<= 0}` parses. `parse_constraint_call` for `=>` and `⇒` takes a `vectorized` flag (a leading `.` is stripped by `_check_vectorized`). It builds `_build_indicator_constraint.(...)` and the macro then runs `add_constraint.(model, ..., name_expr)`. JuMP tests it as `@constraint(model, ![b, b] .=> {[2x + y, 2x + y] .≤ 1})`, and the result is a vector of constraint references. With a name, `@constraint(m, name, z .=> {x .<= 0})` registers that vector as `m[:name]`.
- Both sides must agree: a dotted left with an undotted right (or the reverse) is a parse-time error ("Inconsistent use of `.`").
- The indicator variable must be one variable (or a `!` or `¬` of one). An expression on the left is refused (JuMP manual, "Indicator constraints", https://jump.dev/JuMP.jl/stable/manual/constraints/#Indicator-constraints).
- Not verified: the string names of the elements of a vectorized unindexed form. The macro builds one name string for the whole broadcast, so the elements may share a name. The indexed form gives `name[i]`. The indexed form is the safer choice for registration. Whether `state_set!` accepts a `Vector{ConstraintRef}` of indicator rows is a library question that I did not check.
- A semicontinuous form is a variable form: `@variable(m, x[1:N] in Semicontinuous(l, u))` or `@variable(m, x in Semicontinuous(1.5, 3.5))` (JuMP manual, "Variables", https://jump.dev/JuMP.jl/stable/manual/variables/). It registers the variable container, not a constraint container. The set also exists as a constraint, `@constraint(m, z in Semicontinuous(1, 2))`.

## Point 5: conic MIPs

What each wrapper accepts beside indicator, SOS1 and semicontinuous sets (source: the same files as Table 1):

- Gurobi, CPLEX: `SecondOrderCone` on `VectorOfVariables`. No exponential cone. An indicator or SOS1 row is a separate row type, so it can sit in a model with SOC rows by wrapper support. Not checked in the solver manuals. Gurobi.jl documents SOC as `VectorOfVariables`, so other forms go through MOI bridges first.
- Xpress: `SecondOrderCone` and `RotatedSecondOrderCone` on `VectorOfVariables`, created at once (the wrapper comment says Xpress takes only disjoint SOC sets with no affine form). No exponential cone.
- Mosek: `SecondOrderCone`, `RotatedSecondOrderCone`, `PowerCone`, `ExponentialCone` and the dual cones, plus semidefinite (`MosekTools` `src/constraint.jl`, `VectorCone`). The wrapper has no indicator, SOS or semi set, so JuMP bridges them. The Mosek 11 overview lists mixed-integer problems with second-order, power, exponential and semidefinite cones (https://docs.mosek.com/11.0/intro/overview.html, read through a search summary, not in full; the 2018 ISMP slides at docs.mosek.com say the same for integer variables with the linear, quadratic, exponential and power cones).
- SCIP: no cone sets in `SCIP.jl`. It takes `ScalarQuadraticFunction` rows and nonlinear rows, so a cone needs a quadratic bridge that is not on by default. The indicator and SOS1 sets are native.
- Pajarito: it is the conic MIP solver (JuMP table: `(MI)NLP, (MI)SOCP, (MI)SDP`). It handles the cone by outer approximation and passes only linear rows and integer variables to the MIP oracle (HiGHS in our tests). Because Pajarito refuses `Indicator` and `Semicontinuous`, and refuses `SOS1` under the default `solve_subproblems = true`, the bridges must turn them into linear rows and binaries first. Then a bridged indicator, SOS1 or semicontinuous form stands beside an `SOC` or `ExponentialCone` row. The bridge output is linear, so the cone is untouched. The needs of Table 2 hold: bounds on every variable in the row.
- No wrapper above takes an indicator whose inner set is a cone. `MOI.Indicator{A,S}` takes a scalar set (`LessThan`, `GreaterThan` or `EqualTo` in all wrappers). So a cone row cannot be gated by an indicator in any of them. A cone that depends on a binary needs a big-M on the cone's argument, as the library does now.
- Not verified: whether Gurobi, CPLEX, Xpress and SCIP solve a model that mixes an indicator row with a second-order cone row with no limit. The wrappers do not forbid it. I did not read a solver manual for that.

## Answer for the map

- A bridged indicator solves on HiGHS only when every variable of the indicated row has a finite variable bound. The model as written has none (free `w`, free `risk`, a gate with only a lower bound). It would throw `BridgeRequiresFiniteDomainError` at `optimize!`.
- The model must add variable bounds on `w`, `risk`, the gate and `k`, as variable sets, and the bridge big-M is then the loose interval M, weaker than the hand-written one.
- HiGHS has native semicontinuous only (finite upper, at most 1e5, no lower below 0, no other bound on the variable).
- Native indicator and SOS1 need Gurobi, CPLEX or Xpress (commercial) or SCIP (Apache, indicator `LessThan` and `ACTIVATE_ON_ONE` only, the bridges do the rest). Cbc has SOS1 only.
