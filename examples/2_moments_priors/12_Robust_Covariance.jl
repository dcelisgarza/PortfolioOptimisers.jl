#=
```@meta
Description = "Robust covariance in PortfolioOptimisers.jl: MCD, S, MM and Tyler estimators on returns with bad days, the outlier flags, and what a failed fit does."
```

# [Robust covariance estimation](@id example-robust-covariance-estimation)

A few bad rows can decide the sample covariance. A robust estimator reads the bulk of the
observations and gives little or no weight to the rows far from it. The library has four
families.

  - [`MinimumCovarianceDeterminant`](@ref), the minimum covariance determinant, reads the subset of the rows whose
    covariance has the smallest determinant.
  - [`SCovariance`](@ref), the S estimate, minimises a robust scale of the distances of the rows.
  - [`MMCovariance`](@ref) starts from an S estimate and takes a second step that wastes less of
    a clean sample.
  - [`TylerCovariance`](@ref) reads the direction of each row from the centre, which resists heavy
    tails.

We add bad days to real returns, so that the sample covariance of the other days is a reference
that no bad day touched.

 1. A sample with bad days.
 2. The minimum covariance determinant and its outlier flags.
 3. S and MM estimates.
 4. Tyler's estimator, and a window with fewer observations than assets.
 5. Robust expected returns.
 6. A prior, a distance, an uncertainty set and two optimisers.
 7. A setting that changes from fold to fold.
 8. The rules for data that defeat a fit.
 9. The error of a fit that cannot answer, and the fallback of an optimiser.

!!! tip "When to reach for this"
    Reach for a robust estimator when the returns hold days that you do not want to price, such
    as data errors, flash crashes or a short episode that you do not expect again. Keep the
    sample covariance, or [denoise](@ref example-covariance-estimation) it, when the large days
    are the risk that you want to measure.
=#

using PortfolioOptimisers, CSV, TimeSeries, DataFrames, PrettyTables, LinearAlgebra,
      Statistics, Clarabel

numfmt = (v, i, j) -> begin
    return isa(v, AbstractFloat) ? round(v; sigdigits = 4) : v
end;
pctfmt = (v, i, j) -> begin
    return isa(v, AbstractFloat) ? "$(round(v * 100, digits = 2)) %" : v
end;

#=
## 1. A sample with bad days

We take the last 252 daily returns of 20 assets. On 12 of the days we add 8 % to every other asset
and take 8 % from the rest. Such a day breaks the correlations as well as the volatilities.
`clean` holds the other 240 days.
=#

prices = TimeArray(CSV.File(joinpath(@__DIR__, "..", "SP500.csv.gz")); timestamp = :Date)[(end - 252):end]
rd = prices_to_returns(prices)
T, N = size(rd.X)

bad = 20:20:240
Xb = copy(rd.X)
Xb[bad, 1:2:N] .+= 0.08
Xb[bad, 2:2:N] .-= 0.08
rdb = ReturnsResult(; nx = rd.nx, X = Xb, ts = rd.ts)

clean = setdiff(1:T, bad)
S_clean = cov(rd.X[clean, :])
relerr(S) = norm(S - S_clean) / norm(S_clean);

#=
## 2. The minimum covariance determinant

`cov` returns the covariance of a robust estimator, as for any other. `fit` returns more, a
[`RobustCovarianceResult`](@ref) with the location `mu`, the covariance `sigma`, and for each row
its squared distance `d2` from the fit, its weight `w` and the flag `outliers`.
=#

mcd = fit(MinimumCovarianceDeterminant(), Xb)

pretty_table(DataFrame("Covariance" => ["Sample", "MCD"],
                       "Relative error" => [relerr(cov(Xb)), relerr(mcd.sigma)]);
             formatters = [numfmt],
             title = "Distance from the covariance of the clean days")

pretty_table(DataFrame("Rows" => ["Bad days", "Other days"],
                       "Count" => [length(bad), length(clean)],
                       "Flagged" => [count(mcd.outliers[bad]), count(mcd.outliers[clean])],
                       "Smallest d2" => [minimum(mcd.d2[bad]), minimum(mcd.d2[clean])],
                       "Largest d2" => [maximum(mcd.d2[bad]), maximum(mcd.d2[clean])]);
             formatters = [numfmt], title = "Distances and flags of the MCD fit")

@assert all(mcd.outliers[bad])
@assert minimum(mcd.d2[bad]) > maximum(mcd.d2[clean])
@assert relerr(mcd.sigma) < relerr(cov(Xb)) / 4

#=
Every bad day is flagged, and its distance is far above that of any other day. The fit also flags
real days, because daily returns have heavier tails than the normal distribution that the cut-off
`q` of the estimator assumes.

The estimate has three parts that you can set.

  - The search `alg` finds the subset. [`DetMCD`](@ref), the default, runs from fixed starts, so two
    calls give the same answer. [`FastMCD`](@ref) draws random starts, and `seed` fixes the draw.
  - The correction `ssc`, a [`MinimumCovarianceDeterminantSmallSampleCorrection`](@ref), scales the covariance of the subset
    up for the bias of a finite sample.
  - The step `rw` fits the location and the covariance again. [`MinimumCovarianceDeterminantReweighting`](@ref), the default,
    gives each row a weight of one or zero. [`BisquareReweighting`](@ref) gives weights that fall
    smoothly with the distance, and `rw = nothing` keeps the raw fit of the subset.
=#

raw = fit(MinimumCovarianceDeterminant(; rw = nothing), Xb)
raw_nossc = fit(MinimumCovarianceDeterminant(; rw = nothing, ssc = nothing), Xb)
soft = fit(MinimumCovarianceDeterminant(; rw = BisquareReweighting()), Xb)
fast = fit(MinimumCovarianceDeterminant(; alg = FastMCD(; seed = 42)), Xb)

pretty_table(DataFrame("Fit" => ["DetMCD, reweighted", "FastMCD, reweighted", "Raw subset",
                                 "Raw subset, ssc = nothing", "Bisquare weights"],
                       "Relative error" =>
                           [relerr(r.sigma) for r in (mcd, fast, raw, raw_nossc, soft)],
                       "Bad days flagged" => [count(r.outliers[bad])
                                              for r in (mcd, fast, raw, raw_nossc, soft)]);
             formatters = [numfmt], title = "The parts of the MCD")

ssc_ratio = raw.sigma ./ raw_nossc.sigma
println("Factor of the small-sample correction: ", round.(extrema(ssc_ratio); digits = 4))

@assert fit(MinimumCovarianceDeterminant(), Xb).sigma == mcd.sigma
@assert fit(MinimumCovarianceDeterminant(; alg = FastMCD(; seed = 42)), Xb).sigma ==
        fast.sigma
@assert minimum(ssc_ratio) > 1 && maximum(ssc_ratio) - minimum(ssc_ratio) < 1e-10
@assert all(all(r.outliers[bad]) for r in (fast, raw, raw_nossc, soft))
@assert all(in((0, 1)), mcd.w)
@assert any(w -> 0 < w < 1, soft.w)

#=
The correction multiplies each entry of the raw covariance by one number above one, so it changes
the scale and leaves the correlations alone.

## 3. S and MM estimates

[`SCovariance`](@ref) minimises a scale of the distances under a function `rho` that stops growing
for a far row. Its default is [`BisquareRho`](@ref) with the search [`DetS`](@ref).
[`MMCovariance`](@ref) keeps the scale of that fit and reweights with a wider bisquare, tuned by
[`BisquareReweighting`](@ref) to the efficiency `eff`. The field `target` states which estimate
reaches that efficiency on normal data, the covariance with [`ShapeEfficiency`](@ref), the default,
or the location with [`LocationEfficiency`](@ref).

Three more choices change the S estimate.

  - [`RockeRho`](@ref) is for many assets. It gives weight zero to far rows, and also to rows
    unusually near the centre.
  - [`FastS`](@ref) searches from random starts.
  - [`RobustStartS`](@ref) searches from the fit of another robust estimator, an MCD by default.
=#

sfit = fit(SCovariance(), Xb)
mm = fit(MMCovariance(), Xb)
mm_loc = fit(MMCovariance(; rw = BisquareReweighting(; target = LocationEfficiency())), Xb)
s_fast = fit(SCovariance(; alg = FastS(; seed = 42)), Xb)
s_start = fit(SCovariance(; alg = RobustStartS()), Xb)
rocke = fit(SCovariance(; rho = RockeRho()), Xb)

fits = ["S, DetS" => sfit, "S, FastS" => s_fast, "S, RobustStartS" => s_start,
        "S, RockeRho" => rocke, "MM, ShapeEfficiency" => mm,
        "MM, LocationEfficiency" => mm_loc]

pretty_table(DataFrame("Fit" => first.(fits),
                       "Relative error" => [relerr(r.sigma) for (_, r) in fits],
                       "Bad days flagged" => [count(r.outliers[bad]) for (_, r) in fits],
                       "Sum of weights" => [sum(r.w) for (_, r) in fits]);
             formatters = [numfmt], title = "S and MM estimates")

near_zero(r) = count(t -> iszero(r.w[t]) && r.d2[t] < median(r.d2), 1:T)
println("Rows of weight zero nearer than the median distance, RockeRho: ", near_zero(rocke),
        ", BisquareRho: ", near_zero(sfit))

@assert all(all(r.outliers[bad]) for (_, r) in fits)
@assert all(relerr(r.sigma) < relerr(cov(Xb)) / 4 for (_, r) in fits)
@assert isapprox(sfit.sigma, s_fast.sigma; rtol = 1e-4)
@assert isapprox(sfit.sigma, s_start.sigma; rtol = 1e-4)
@assert near_zero(rocke) > 0 && near_zero(sfit) == 0
@assert sum(mm_loc.w) < sum(mm.w)

#=
The three searches of the bisquare fit reach the same minimum on this sample. The sum of the
weights is comparable between the two MM fits, whose weights come from the same function. The
location target gives the lower sum, so it rejects more.

## 4. Tyler's estimator, and a short window

[`TylerCovariance`](@ref) gives each row a weight that falls with its distance, so mostly its
direction enters. It resists heavy tails and scattered bad rows. A tight cluster of bad rows is
the case for the MCD.

With no shrinkage and a joint location, each estimator on this page needs more observations than
assets. The field `shr` shrinks the estimate to a target, and then a shorter window has a fit.
[`TylerCovariance`](@ref) takes a [`TylerShrinkage`](@ref), and [`MinimumCovarianceDeterminant`](@ref) takes an
[`MinimumCovarianceDeterminantShrinkage`](@ref).
=#

raises(f) =
    try
        f()
        nothing
    catch err
        err
    end

short = rd.X[(end - 14):end, :]
tyler = fit(TylerCovariance(), Xb)
tyler_short = fit(TylerCovariance(; shr = TylerShrinkage()), short)
mrcd_short = fit(MinimumCovarianceDeterminant(;
                                              shr = MinimumCovarianceDeterminantShrinkage()),
                 short)
unshrunk_error = raises(() -> cov(TylerCovariance(), short))

pretty_table(DataFrame("Covariance" => ["Sample", "Shrunk Tyler", "Shrunk MCD"],
                       "Rank" => [rank(cov(short)), rank(tyler_short.sigma),
                                  rank(mrcd_short.sigma)],
                       "Condition number" => [cond(cov(short)), cond(tyler_short.sigma),
                                              cond(mrcd_short.sigma)]);
             formatters = [numfmt], title = "15 observations of 20 assets")

println("Tyler's estimator with no shrinkage raises a ", nameof(typeof(unshrunk_error)))
println("Tyler on the sample with bad days, relative error: ",
        round(relerr(tyler.sigma); digits = 3))

@assert all(tyler.outliers[bad])
@assert unshrunk_error isa DomainError
@assert isposdef(tyler_short.sigma) && isposdef(mrcd_short.sigma)
@assert rank(cov(short)) < N

#=
## 5. Robust expected returns

The sample mean moves with the bad days too. [`RobustExpectedReturns`](@ref) takes the location of
a robust fit, an MCD by default, and fits the `me` slot of any estimator that takes an expected
returns estimator.
=#

mu_clean = vec(mean(rd.X[clean, :]; dims = 1))
means = ["Sample mean" => SimpleExpectedReturns(),
         "MCD location" => RobustExpectedReturns(),
         "MM location" => RobustExpectedReturns(; ce = MMCovariance())]
mean_errors = [norm(vec(mean(me, Xb)) - mu_clean) for (_, me) in means]

pretty_table(DataFrame("Expected returns" => first.(means),
                       "Error against the clean mean" => mean_errors);
             formatters = [numfmt], title = "Expected returns on the sample with bad days")

@assert maximum(mean_errors[2:end]) < mean_errors[1]
@assert vec(mean(RobustExpectedReturns(), Xb)) == mcd.mu

#=
## 6. Everything downstream reads a robust estimator

A robust estimator is a covariance estimator, so it goes wherever one goes. We put it in four
places.

  - The `ce` of an [`EmpiricalPrior`](@ref), under a minimum variance [`MeanRisk`](@ref).
  - A [`Distance`](@ref), which turns the correlations into distances for clustering.
  - The prior of a [`NormalUncertaintySet`](@ref).
  - The prior and the clustering of a [`HierarchicalRiskParity`](@ref).

For each we compare against the same call on the clean days.
=#

slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
             settings = Dict("verbose" => false),
             check_sol = (; allow_local = true, allow_almost = true))

rdc = ReturnsResult(; nx = rd.nx, X = rd.X[clean, :], ts = rd.ts[clean])
ces = ["Sample" => PortfolioOptimisersCovariance(), "MCD" => MinimumCovarianceDeterminant(),
       "MM" => MMCovariance(), "Tyler" => TylerCovariance()]

function minimum_variance(ce, data)
    return optimise(MeanRisk(; r = Variance(), obj = MinimumRisk(),
                             opt = JuMPOptimiser(; pe = EmpiricalPrior(; ce = ce),
                                                 slv = slv)), data).w
end
function hierarchical(ce, data)
    ser = HierarchicalSeriation(; cle = ClustersEstimator(; ce = ce))
    opt = HierarchicalOptimiser(; pe = EmpiricalPrior(; ce = ce))
    return optimise(HierarchicalRiskParity(; opt = opt, ser = ser), data).w
end
volatility(w) = sqrt(252 * dot(w, S_clean, w))
distances(ce, X) = distance(Distance(; transform = SimpleDistance()), ce, X)
D_clean = distances(PortfolioOptimisersCovariance(), rdc.X)

mv = [volatility(minimum_variance(ce, rdb)) for (_, ce) in ces]
hr = [volatility(hierarchical(ce, rdb)) for (_, ce) in ces]
dist_err = [norm(distances(ce, Xb) - D_clean) / norm(D_clean) for (_, ce) in ces]

pretty_table(DataFrame("ce" => first.(ces), "Minimum variance" => mv,
                       "Hierarchical risk parity" => hr, "Distance error" => dist_err);
             formatters = [pctfmt],
             title = "Fitted on the bad days, measured on the clean covariance")

println("Fitted on the clean days with the sample covariance: ",
        round(100 * volatility(minimum_variance(ces[1][2], rdc)); digits = 2), " % and ",
        round(100 * volatility(hierarchical(ces[1][2], rdc)); digits = 2), " %")

function box_midpoint_error(ce)
    box = sigma_ucs(NormalUncertaintySet(; pe = EmpiricalPrior(; ce = ce), seed = 1), rdb)
    return relerr((box.lb + box.ub) / 2)
end
box_errors = [box_midpoint_error(ce) for (_, ce) in ces]

pretty_table(DataFrame("ce" => first.(ces), "Relative error" => box_errors);
             formatters = [numfmt],
             title = "Centre of the box uncertainty set on the covariance")

@assert all(<(mv[1]), mv[2:end])
@assert all(<(hr[1]), hr[2:end])
@assert all(<(dist_err[1]), dist_err[2:end])
@assert all(<(box_errors[1]), box_errors[2:end])

#=
Every robust portfolio is less volatile on the clean covariance than the one fitted with the sample
covariance of the same data.

## 7. A setting that changes from fold to fold

Each setting of a robust estimator, such as the subset fraction `alpha` of the MCD, can hold a
[`TimeDependent`](@ref) schedule in place of a value. The fold loop of
[`cross_val_predict`](@ref) resolves it at each fold. A fit outside a fold loop takes the default
of the field.
=#

alphas = [0.5, 0.75, 0.9]
scheduled = MinimumCovarianceDeterminant(; alpha = TimeDependent(alphas))
walk = IndexWalkForward(126, 42)
folds = cross_val_predict(MeanRisk(; r = Variance(), obj = MinimumRisk(),
                                   opt = JuMPOptimiser(;
                                                       pe = EmpiricalPrior(;
                                                                           ce = scheduled),
                                                       slv = slv)), rdb, walk)
train = split(walk, rdb).train_idx

function static_gap(i, alpha)
    static = prior(EmpiricalPrior(; ce = MinimumCovarianceDeterminant(; alpha = alpha)),
                   Xb[train[i], :])
    return maximum(abs, folds.pred[i].res.pr.sigma - static.sigma)
end
gaps = [static_gap(i, alphas[i]) for i in eachindex(alphas)]
default_gaps = [static_gap(i, 0.5) for i in eachindex(alphas)]

pretty_table(DataFrame("Fold" => eachindex(alphas), "alpha" => alphas,
                       "Gap at this alpha" => gaps, "Gap at 0.5" => default_gaps);
             formatters = [numfmt], title = "The schedule, fold by fold")

@assert all(iszero, gaps)
@assert all(>(0), default_gaps[2:end])
@assert cov(scheduled, Xb) == cov(MinimumCovarianceDeterminant(), Xb)

#=
## 8. When the data defeat a fit

A robust fit needs rows in general position, which means that no large group of them lies on a
hyperplane. Ties and short windows break that. Each rule below states what the fit does then, and
the default answers where it can.

### An asset that does not trade

We set the return of one asset to zero on 220 of the 252 days, as a halted or stale price does.
The search of the MCD then finds a subset of rows with no variance in that asset, an exact fit.
Under `exact_fit = nothing` the fit raises. [`DropExactFit`](@ref), the default, keeps the best
subset that is not an exact fit.
=#

Xs = copy(rd.X)
Xs[1:220, 5] .= 0
exact_error = raises(() -> cov(MinimumCovarianceDeterminant(; exact_fit = nothing), Xs))
dropped = fit(MinimumCovarianceDeterminant(; exact_fit = DropExactFit()), Xs)

println("exact_fit = nothing raises a ", nameof(typeof(exact_error)))
println("Condition number under DropExactFit: ", round(cond(dropped.sigma); sigdigits = 3))

@assert exact_error isa SingularFitError
@assert isposdef(dropped.sigma)

#=
To find out what defeated the fit, take [`KeepExactFit`](@ref). It returns the exact fit with a
warning, and the field `hyperplane` of the result holds an [`ExactFitHyperplane`](@ref). Each column of
its `normal` is a combination of the assets that does not vary over the subset, and `offset` is the
return of that combination. A row that is not on the hyperplane has the distance `Inf`. Use this rule to
look at the data and not to feed an optimiser, because the covariance gives that combination no risk.
=#

kept_exact = fit(MinimumCovarianceDeterminant(; exact_fit = KeepExactFit()), Xs)
plane = kept_exact.hyperplane
stale = argmax(abs.(plane.normal[:, 1]))

pretty_table(DataFrame("Asset in the combination" => rd.nx[stale],
                       "Its weight" => abs(plane.normal[stale, 1]),
                       "Offset" => abs(plane.offset[1]),
                       "Days on the hyperplane" => count(isfinite, kept_exact.d2));
             formatters = [numfmt], title = "The hyperplane of the exact fit")

@assert stale == 5

#=
The field `exact_fit_test` decides when a subset counts as an exact fit. When two assets are almost
copies of each other, the default can call a regular subset exact. [`DeviationRankTest`](@ref) loses fewer
digits, so it keeps such a subset, and it costs a little more time.

### A start of the S search that collapses

[`RockeRho`](@ref) gives weight zero to many rows, so on a short window a start of the search can
keep too few rows to have a covariance. `degenerate = nothing` raises at the first such start.
[`DropDegenerateStart`](@ref), the default, drops it and keeps searching.
=#

window = rd.X[19:33, 1:5]
start_error = raises(() -> cov(SCovariance(; rho = RockeRho(), degenerate = nothing),
                               window))
kept = cov(SCovariance(; rho = RockeRho(), degenerate = DropDegenerateStart()), window)

println("degenerate = nothing raises a ", nameof(typeof(start_error)))
println("Condition number under DropDegenerateStart: ", round(cond(kept); sigdigits = 3))

@assert start_error isa SingularFitError
@assert isposdef(kept)

#=
When every start collapses, the default raises too. A longer window or [`BisquareRho`](@ref) avoids
that.

### The right side of the bisquare scale

The scale of an S estimate solves an equation whose right side depends on the share of the rows
that the fit can reject, the breakdown point `bdp`. [`FiniteSampleRightSide`](@ref), the default,
shrinks the right side by `1 - p/n` for `p` assets and `n` rows. [`AsymptoticRightSide`](@ref)
takes `bdp` itself, the value for a long sample. We fit both on 15 rows of 10 assets.
=#

window = rd.X[(end - 14):end, 1:10]
sides = ["FiniteSampleRightSide" => FiniteSampleRightSide(),
         "AsymptoticRightSide" => AsymptoticRightSide()]
side_fits = [cov(SCovariance(; rho = BisquareRho(; rhs = rhs)), window)
             for (_, rhs) in sides]
sample_gap = [norm(S - cov(window)) / norm(cov(window)) for S in side_fits]

pretty_table(DataFrame("rhs" => first.(sides), "Condition number" => cond.(side_fits),
                       "Distance from sample" => sample_gap); formatters = [numfmt],
             title = "15 observations of 10 assets")

@assert cond(side_fits[1]) < cond(side_fits[2])
@assert sample_gap[1] < sample_gap[2]

#=
On a window this short the default stays near the sample covariance, and the long-sample value gives
a matrix that is much nearer to singular.

### A shrunk Tyler fit whose joint location fails

With `me = nothing`, Tyler's estimator solves the location together with the shape. A
[`ConditionNumberIntensity`](@ref) first picks the shrinkage about a pilot centre, the median of
each asset, and on a very short window the joint fit can then fail at that shrinkage. The field
`joint_fit` states what happens next.

  - [`ClimbJointFit`](@ref), the default, raises the shrinkage until the joint fit converges.
  - [`FixPilotCentre`](@ref) keeps the shrinkage and the pilot centre.
  - [`BisectJointFit`](@ref) searches the shrinkage on the joint fit itself, from the start.
  - `nothing` raises.
=#

window = rd.X[1:5, 1:3]
function shrunk_tyler(joint_fit)
    intensity = ConditionNumberIntensity(; joint_fit = joint_fit)
    return TylerCovariance(;
                           shr = TylerShrinkage(; form = PenalisedShrinkage(),
                                                intensity = intensity))
end
joint_error = raises(() -> cov(shrunk_tyler(nothing), window))
rules = ["ClimbJointFit" => ClimbJointFit(), "FixPilotCentre" => FixPilotCentre(),
         "BisectJointFit" => BisectJointFit()]
joint = [fit(shrunk_tyler(rule), window) for (_, rule) in rules]
pilot = vec(median(window; dims = 1))

pretty_table(DataFrame("joint_fit" => first.(rules),
                       "Intensity" => [r.intensity for r in joint],
                       "mu from pilot" => [norm(r.mu - pilot) for r in joint],
                       "Condition number" => [cond(r.sigma) for r in joint]);
             formatters = [numfmt], title = "5 observations of 3 assets")

println("joint_fit = nothing raises a ", nameof(typeof(joint_error)))

@assert joint_error isa SingularFitError
@assert joint[2].mu == pilot
@assert joint[2].intensity < joint[1].intensity
@assert all(isposdef(r.sigma) for r in joint)

#=
### Equal rows about a fixed centre

A data feed that repeats its last row gives many equal rows. They all lie on one line through a fixed
centre, and Tyler's estimator has no solution when one line holds too many of them. By default the fit
does not look for such rows, and it can return a matrix that is almost singular. `share_test` makes it
look. [`LineShareTest`](@ref) finds equal and opposite rows, and [`SubspaceShareTest`](@ref) finds every
such case at a higher cost. Both raise a [`SingularFitError`](@ref), so a prior falls back.

With a shrinkage there is still an answer. [`OracleIntensity`](@ref) computes the shrinkage from the data,
and its field `fixed_fit` states what happens when that shrinkage is too small for such rows. The default
raises, and [`TakePilotIntensity`](@ref) takes a larger one that works. We repeat one row 60 times in a
sample of 10 assets, and fix the centre at zero.
=#

Xe = rd.X[:, 1:10]
Xe[1:60, :] .= Xe[61:61, :]
zero_centre = CustomValueExpectedReturns(; val = 0.0)

unchecked = fit(TylerCovariance(; me = zero_centre), Xe)
line_error = raises(() -> cov(TylerCovariance(; me = zero_centre,
                                              share_test = LineShareTest()), Xe))
function oracle_tyler(fixed_fit)
    shr = TylerShrinkage(; form = PenalisedShrinkage(),
                         intensity = OracleIntensity(; fixed_fit = fixed_fit))
    return TylerCovariance(; me = zero_centre, shr = shr)
end
oracle_error = raises(() -> cov(oracle_tyler(nothing), Xe))
pilot_fit = fit(oracle_tyler(TakePilotIntensity()), Xe)

pretty_table(DataFrame("Fit" => ["No test", "LineShareTest", "Oracle intensity",
                                 "Oracle intensity, TakePilotIntensity"],
                       "Outcome" => ["returns", string(nameof(typeof(line_error))),
                                     string(nameof(typeof(oracle_error))), "returns"],
                       "Condition number" =>
                           [cond(unchecked.sigma), missing, missing, cond(pilot_fit.sigma)]);
             formatters = [numfmt],
             title = "60 repeated rows in 252 observations of 10 assets")

@assert line_error isa SingularFitError
@assert oracle_error isa SingularFitError
@assert cond(pilot_fit.sigma) < cond(unchecked.sigma)

#=
## 9. The error of a fit that cannot answer

A robust fit that cannot answer for the values of its data raises a [`SingularFitError`](@ref). A
window with fewer rows than the estimator needs raises a `DomainError` instead, as section 4
shows. The stale asset of section 8 also defeats [`MMCovariance`](@ref).

A prior answers both cases in the same way. It checks the rows before the fit, and it catches the
error of the fit. It then returns `NaN` moments with a warning that names the cause. A solve over
that prior fails, so [`optimise`](@ref) runs the fallback `fb` of the optimiser.
=#

mm_error = raises(() -> cov(MMCovariance(), Xs))
rds = ReturnsResult(; nx = rd.nx, X = Xs, ts = rd.ts)
failed_prior = prior(EmpiricalPrior(; ce = MMCovariance()), rds)
short_prior = prior(EmpiricalPrior(; ce = TylerCovariance()), short)

function robust_mv(fb)
    return MeanRisk(; r = Variance(), obj = MinimumRisk(),
                    opt = JuMPOptimiser(; pe = EmpiricalPrior(; ce = MMCovariance()),
                                        slv = slv), fb = fb)
end
no_fallback = optimise(robust_mv(nothing), rds)
with_fallback = optimise(robust_mv(InverseVolatility()), rds)

pretty_table(DataFrame("Fallback" => ["nothing", "InverseVolatility()"],
                       "Return code" => [string(nameof(typeof(r.retcode)))
                                         for r in (no_fallback, with_fallback)],
                       "Sum of weights" => [sum(no_fallback.w), sum(with_fallback.w)]);
             formatters = [numfmt], title = "A minimum variance solve over a failed prior")

@assert mm_error isa SingularFitError
@assert all(isnan, failed_prior.sigma)
@assert all(isnan, short_prior.sigma)
@assert no_fallback.retcode isa OptimisationFailure
@assert with_fallback.retcode isa OptimisationSuccess

#=
In a walk-forward, a fold with such a window takes the weights of the fallback, and the run goes
on.

## What to take away

  - On this sample every robust fit of sections 2 to 4 with all 252 days flagged all 12 bad days.
    The portfolios of section 6 with a robust estimator were less volatile on the clean covariance
    than the ones with the sample covariance.
  - [`MinimumCovarianceDeterminant`](@ref) gives hard flags and resists a cluster of bad rows.
    [`MMCovariance`](@ref) and [`SCovariance`](@ref) give soft weights.
    [`TylerCovariance`](@ref) is for heavy tails, and with `shr` for a window shorter than the
    number of assets.
  - Read `d2`, `w` and `outliers` from `fit` before you trust the estimate, and look at the dates
    that it rejects.
  - Give an optimiser that holds a robust estimator a fallback.
=#
