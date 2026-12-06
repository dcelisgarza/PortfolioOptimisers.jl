```@meta
Description = "Migration notes: ConditionNumberIntensity takes a rule for a Tyler fit whose joint location fails at its intensity"
```

# [ConditionNumberIntensity takes a rule for a joint fit that fails](@id migration-next-condition-number-joint-rule)

`ConditionNumberIntensity` gains the field `joint_fit`. Its default, `ClimbJointFit()`, keeps each result of a call that does not name the field.

| Before | Now |
| --- | --- |
| With a `TylerShrinkage` and no fixed centre, when the fit with the joint location does not exist or does not converge at the intensity of the rule, the rule searches upward for an intensity at which that fit converges and meets `max_cond` | The field `joint_fit` holds the rule for that case. Its default, `ClimbJointFit()`, does the same search. `FixPilotCentre()` keeps the intensity and fits the shape at the pilot centre, the coordinatewise weighted median. `BisectJointFit()` reads the joint fit at each step of its search. `joint_fit = nothing` raises a `DomainError` that names the cause |
| The positional constructor of `ConditionNumberIntensity` takes `max_cond` | It takes `joint_fit` after `max_cond`. The keyword constructor takes it with its default |

A rule of your own subtypes `AbstractJointFitRule` and implements `joint_rule_fit`, which returns the intensity of the fit and the fit at that intensity, or `nothing` in place of the fit.

Before:

```julia
rule = ConditionNumberIntensity(50)
```

Now:

```julia
rule = ConditionNumberIntensity(50, ClimbJointFit())
rule = ConditionNumberIntensity(; joint_fit = FixPilotCentre())
```
