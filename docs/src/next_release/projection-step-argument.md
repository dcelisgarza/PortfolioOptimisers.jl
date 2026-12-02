```@meta
Description = "Migration notes: the step of an online head is an argument of each rule, and a programme set holds its strict flag."
```

# [The step of an online head is an argument](@id migration-next-projection-step-argument)

The head of an `OnlinePortfolioSelection` gives each rule the step of the row as an argument. The previous release put the step in a task-scoped value, which each reader of the step looked up. The lookup cost time and memory at each row with an inactive asset. No result moves. A rule, a schedule or a gradient predictor of your own changes its signature.

- **`online_update!` of a rule of your own** takes the step of the row as the slot after `set`, and the gradient point moves after it: `online_update!(alg, st, w, x, rows, set, step = nothing, point = nothing)`. The head and an `ExpertMixture` call the method with the step, so a method without the slot gives a `MethodError`. Pass `step` on to each call that takes it.
- **`PortfolioOptimisers.project` at a mask** takes the mask and the step as its last two arguments: `project(proj, set, q, w, imsk, step)`. Write `nothing` for the mask of a row with no inactive asset. A set of your own still adds the method `project(proj, set, q, w)`, and the six-argument form calls it.
- **The four-argument `project` onto a `BoundedAllocationSet`** returns the root of the projection, in each geometry with no programme: `EuclideanProjection`, `EntropicProjection`, `LogBarrierProjection`, `TsallisProjection` and `DiagonalProjection`. The six-argument form checks the budget of the root and holds the step when the root misses it. The previous release checked the budget in the four-argument form. A direct call of the four-argument form gives the root, also when its sum misses one, and no warning.
- **`rule_state_seed` of a rule that holds allocations of its own** takes the step as its fourth argument: `rule_state_seed(alg, w, set = nothing, step = nothing)`. It projects each allocation with `step`.
- **`schedule_update!` of a learning-rate schedule of your own** takes the step as its fifth argument: `schedule_update!(sched, s, w, x, step)`.
- **`predict_gradient!` of a gradient predictor of your own** takes the step as its last argument.
- **`PortfolioOptimisers.forecast_relative`** takes the step as its fifth argument, `forecast_relative(me, st, x, rows, step)`. With the step, it reads the rows in the frame of the head. Write `nothing` outside a fold.
- **`ProgrammeAllocationSet`** has the new keyword `strict`, `false` by default. Under `strict = true`, no distance reader of the set refuses an asset, and the prior of the set prices every asset that the head keeps. The online head that holds the set adds its own `strict` flag, so the head refuses as in the previous release. A set with `strict = true` now refuses outside an online head too, for example in the `blocks` of a JuMP head.
