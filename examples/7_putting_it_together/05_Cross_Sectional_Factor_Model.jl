#=
```@meta
Description = "A cross-sectional factor model in PortfolioOptimisers.jl, end to end: factor returns from lagged asset traits, uncertainty sets and a constrained book."
```

# [Cross-sectional factor model, end to end](@id example-cross-sectional-factor-model-end-to-end)

Apart from the three pages after this one, every factor example on this site fits a factor model
through time. It regresses each asset's return series on a set of observed factor series, one
regression per asset. This page
fits one across the cross-section instead. At each observation it regresses that day's returns of
every asset on the lagged traits of those assets, such as their size, their value and their
industry. The coefficients it recovers are the factor returns of that day. Nobody supplies a
factor series, because the fit produces one.

A point-in-time asset panel is what lets the fit run in that direction. A panel is a stack of named
fields, such as market capitalisation, book equity and an industry label, each indexed by
observation and asset. It comes with the returns as `rd.pnl`. Because the factor exposures come from
the panel, the model can include a factor that nobody publishes a series for.

We run the whole route on a synthetic panel drawn from a factor model we wrote, so you can check
every number below against an answer fixed before the estimator ran.

 1. Build the panel, and the traits it was drawn from.
 2. Fit a [`CrossSectionalFactorPrior`](@ref) on it.
 3. Measure what the fit recovered, and the three quantities it reproduces to machine precision.
 4. Hand the prior's own factor model to two orthogonal uncertainty sets, and watch the book leave
    the directions the factors do not span.
 5. Run the same optimiser through a [`WalkForward`](@ref) under a factor mandate.
 6. Compute a predicted and a realised factor attribution of the book.
 7. Set what the prior does where the data is thin or the assets are not independent: a factor with
    no asset, an asset with few returns, two share classes of one company, a late listing and an
    asset that is alone in its industry.

!!! tip "When to reach for this"
    Reach for a cross-sectional factor model when your view is about asset traits rather than
    factor series, so that you can say that cheap companies beat expensive ones but hold
    no published value-factor return to regress on. It is also the one route here that admits a
    universe whose membership changes, as assets list and delist. If you already hold factor
    series, [`FactorPrior`](@ref) is the simpler tool.
=#

using PortfolioOptimisers, StableRNGs, Statistics, LinearAlgebra, Dates, PrettyTables,
      DataFrames, Clarabel

numfmt = (v, i, j) -> begin
    return isa(v, AbstractFloat) ? round(v; sigdigits = 4) : v
end;

#=
## 1. A synthetic asset panel, and the model it was drawn from

The generator below draws nine factors, one market factor, four industries and four styles. It
gives every asset a fixed trait vector of a market beta, four industry columns and four style
loadings. The industry columns are 1 for the asset's own industry and 0 for the other three. An
asset's return is that trait vector through the factor returns, plus an idiosyncratic shock and a
small alpha of its own.

The fields are then built as noisy functions of the same traits. Log market capitalisation tracks
the size trait, book-to-price tracks the value trait, and so on for the rest. Because the truth is
fixed before the fit runs, you can name what the fit recovers rather than take the output on trust.

A fifth of the assets list late. The panel's active mask says which pair of an observation and an
asset is live. Here it is not all `true`, and the universe changes membership inside the sample.
=#

function synthetic_panel(; T = 500, N = 80, seed = 661_001)
    rng = StableRNG(seed)
    industries = ["Energy", "Financials", "Health Care", "Technology"]
    Kind = length(industries)
    ind = rand(rng, 1:Kind, N)
    beta = 1.0 .+ 0.35 .* randn(rng, N)
    Ltrue = randn(rng, N, 4)
    alpha = 0.0004 .* randn(rng, N)
    onehot = Float64[ind[i] == k for i in 1:N, k in 1:Kind]
    Btrue = hcat(beta, onehot, Ltrue)
    ftrue = hcat(0.009 .* randn(rng, T), 0.005 .* randn(rng, T, Kind),
                 0.004 .* randn(rng, T, 4))
    ivol = 0.008 .+ 0.012 .* rand(rng, N)
    X = ftrue * transpose(Btrue) + randn(rng, T, N) .* transpose(ivol) .+ transpose(alpha)
    logcap = 20.0 .+ 1.4 .* transpose(view(Ltrue, :, 1)) .+
             0.3 .* cumsum(randn(rng, T, N); dims = 1) ./ sqrt(T)
    mcap = exp.(logcap)
    shares = mcap ./ 50.0
    fields = ["market_cap" => mcap,
              "book_equity" =>
                  mcap .* exp.(-0.7 .+ 0.5 .* transpose(view(Ltrue, :, 2)) .+
                               0.05 .* randn(rng, T, N)),
              "net_income_ttm" =>
                  mcap .* (0.05 .+ 0.02 .* transpose(view(Ltrue, :, 3)) .+
                           0.004 .* randn(rng, T, N)), "adj_shares_outstanding" => shares,
              "adj_volume" =>
                  shares .* exp.(-4.5 .+ 0.6 .* transpose(view(Ltrue, :, 4)) .+
                                 0.15 .* randn(rng, T, N)),
              "signal" => transpose(alpha) .+ 0.0002 .* randn(rng, T, N)]
    listed = [i <= N ÷ 5 ? rand(rng, 20:120) : 1 for i in 1:N]
    amsk = [t >= listed[i] for t in 1:T, i in 1:N]
    for (_, a) in fields
        a[.!amsk] .= NaN
    end
    inputs = [[NumericPanelInput(; name = n, vals = a,
                                 fill = ForwardPanelFill(; val = 0.0)) for (n, a) in fields]
              CategoricalPanelInput(; name = "industry",
                                    vals = repeat(reshape(industries[ind], 1, N), T, 1),
                                    levels = industries)]
    days = filter(d -> Dates.dayofweek(d) <= 5,
                  Date(2015, 1, 1):Day(1):(Date(2015, 1, 1) + Day(2 * T + 10)))[1:T]
    rd = ReturnsResult(; nx = ["A" * lpad(i, 3, '0') for i in 1:N],
                       X = ifelse.(amsk, X, NaN), ts = days,
                       pnl = asset_panel(inputs; amsk = amsk, emsk = amsk))
    nf = vcat("market", ["industry=" * l for l in industries],
              ["size", "value", "earnings_yield", "liquidity"])
    return (; rd = rd, B = Btrue, f = ftrue, ivar = ivol .^ 2, nf = nf)
end

syn = synthetic_panel()
rd = syn.rd
T, N = size(rd.X)

#=
The panel comes with the returns. `rd.X` is the returns, `rd.pnl` is the panel, and
`rd.pnl.amsk` is the active mask.
=#

pretty_table(DataFrame("Assets" => N, "Observations" => T,
                       "Panel fields" => length(rd.pnl.pf),
                       "Share of active cells" => count(rd.pnl.amsk) / (T * N));
             formatters = [numfmt], title = "The synthetic asset panel")

#=
## 2. The prior

You specify a [`CrossSectionalFactorPrior`](@ref) by its factor exposures, one per factor, each
naming the family it belongs to. Six kinds ship: the three below, a [`DerivedExposure`](@ref), and
the observed [`ObservedExposure`](@ref) and [`CurrencyExposure`](@ref). The fit uses two of the
three below, `OneHotExposure` and `CompositeExposure`.

  - [`ConstantExposure`](@ref) is a column of ones, the market intercept. We use a
    [`CompositeExposure`](@ref) over [`ExpWeightedMarketBeta`](@ref) instead, so the market exposure is the
    asset's own estimated beta rather than one.
  - [`OneHotExposure`](@ref) turns a categorical field into a block of indicator columns, one per
    level.
  - [`CompositeExposure`](@ref) scores one or more descriptors across the cross-section. A
    descriptor is the trait itself, such as [`LogMarketCap`](@ref) or [`BookToPrice`](@ref), and
    the exposure standardises it.

Three further parts of the specification change the answer.

 1. `families = ["industry" => nothing]` constrains the industry factor returns, weighted by the
    benchmark weight of each industry, to sum to zero at every observation. An industry block
    sums to one for every asset, so it is close to collinear with a market factor whose exposure
    is a beta near one. Without the constraint the regression cannot separate the industry factor
    returns from the market factor return.
 2. `neutralise = ["style" => "industry"]` removes the benchmark-weighted overlap of the style
    family with the industry family, so a style factor return is not an industry bet under
    another name.
 3. `wa = BlendedInverseVarianceWeights(...)` makes the regression a two-pass fit. The first pass
    estimates the residual variances, and the second re-weights by them.

`rfe` supplies an alpha forecast. It scores the `signal` field, which no exposure uses. The prior
splits the forecast into the part the factors span and the part they do not. `lambda` shrinks the
fitted factor mean towards the spanned part, and at `lambda = 1.0` the prior keeps the fitted
factor mean. This example states `lambda = 1.0`. The default is `PrecisionBlend()`, a rule that
computes `lambda` from the fit and gives more weight to the estimate with the smaller error.
`c` scales the part the factors do not span. That part lands in `rr.b`, and it is
what the orthogonal sets of section 4 act on.
=#

style(d) = CompositeExposure(; descriptors = [d], family = "style")
factors = ["market" => CompositeExposure(; descriptors = [ExpWeightedMarketBeta()],
                                         outlier = nothing, scoring = nothing, family = "market"),
           "industry" => OneHotExposure(; field = "industry", family = "industry"),
           "size" => style(LogMarketCap()), "value" => style(BookToPrice()),
           "earnings_yield" => style(EarningsToPrice()),
           "liquidity" => style(ExpWeightedShareTurnover())]

forecast = FixedWeightedReturnForecast(;
                                       scores = DescriptorScores(;
                                                                 descriptors = [Passthrough(;
                                                                                            field = "signal")],
                                                                 outlier = nothing,
                                                                 scoring = nothing),
                                       scale = 1.0)

pe = CrossSectionalFactorPrior(; factors = factors, families = ["industry" => nothing],
                               neutralise = ["style" => "industry"],
                               wa = BlendedInverseVarianceWeights(; lambda = 0.5),
                               rfe = forecast, lambda = 1.0, c = 1.0)

pr = prior(pe, rd)
rr = pr.rr

pretty_table(DataFrame("Factor" => rr.nf, "Family" => rr.fam);
             title = "The nine factors the fit produced, and their families")

#=
The result is an ordinary [`LowOrderPrior`](@ref) over the whole asset universe, so every
optimiser and estimator that takes a prior takes this one unchanged. The new part is the field
`rr`. It is a
[`CrossSectionalFactorModel`](@ref), and it holds the exposure history `Ms`, `assets × factors × observations`, the realised factor
returns, the idiosyncratic returns and variances, the regression and benchmark weights, and the
family basis.

The fit keeps the tail of the observation axis, which is the window left after the warm-up of the
descriptors and the exposure lag.
=#

pretty_table(DataFrame("Fit rows" => size(pr.X, 1), "Warm-up rows" => T - size(pr.X, 1),
                       "Factors" => size(rr.Ms, 2),
                       "Investable assets" => count(isfinite, pr.mu));
             formatters = [numfmt], title = "What the fit kept")

#=
## 3. What the fit recovered, and what it reproduces exactly

The recovery is statistical. Because the fields are noisy functions of the traits, a fitted exposure
correlates with the truth rather than equalling it. The industry block is the exception. A one-hot
exposure of a known classification is the classification itself, and the fitted block and the true
block hold the same numbers.
=#

active = findall(view(rd.pnl.amsk, T, :))
loading_corr = [cor(view(rr.M, active, k), view(syn.B, active, k))
                for k in eachindex(rr.nf)]
industry_k = findall(isequal("industry"), rr.fam)

pretty_table(DataFrame("Factor" => rr.nf, "corr(fitted, true) loading" => loading_corr);
             formatters = [numfmt],
             title = "Correlation of each fitted loading with its true loading")

pretty_table(DataFrame("One-hot industry loadings recovered exactly" =>
                           rr.M[active, industry_k] == syn.B[active, industry_k]))

#=
The systematic return of one observation and one asset is the quantity the model states about
that asset. A single factor return is identified only up to the basis the family constraint chose,
and `Ms[t - lag] · f_t` does not depend on that basis, so you can compare it with the generator's
own.
=#

function systematic_pairs(pr, B, f)
    rr = pr.rr
    Tf = size(rr.csr.eps, 1)
    ftail = view(f, (size(f, 1) - Tf + 1):size(f, 1), :)
    fitted = Float64[]
    truth = Float64[]
    for t in (1 + rr.lag):Tf, i in axes(rr.csr.eps, 2)
        u = dot(view(rr.Ms, i, :, t - rr.lag), view(pr.f_pr.X, t, :))
        v = dot(view(B, i, :), view(ftail, t, :))
        if isfinite(u) && isfinite(v)
            push!(fitted, u)
            push!(truth, v)
        end
    end
    return fitted, truth
end

sys_fit, sys_true = systematic_pairs(pr, syn.B, syn.f)

idio_ok = findall(isfinite, rr.esigma)
pretty_table(DataFrame("corr(systematic return)" => cor(sys_fit, sys_true),
                       "Pairs" => length(sys_fit),
                       "corr(idio variance)" => cor(rr.esigma[idio_ok], syn.ivar[idio_ok]),
                       "median ratio" => median(rr.esigma[idio_ok] ./ syn.ivar[idio_ok]));
             formatters = [numfmt],
             title = "Fitted systematic returns and idiosyncratic variances against the true ones")

#=
The next three quantities are constructions rather than estimates, so the residual the cell prints
for each one is at the level of machine precision.

 1. The lagged exposures through the factor returns, plus the idiosyncratic return, reproduce the
    asset's return.
 2. The covariance square root reproduces the covariance.
 3. `mu` is the loadings through the factor mean, plus the orthogonal part of the alpha forecast.
=#

function reconciliation(pr, X)
    rr = pr.rr
    Tf = size(rr.csr.eps, 1)
    Xtail = view(X, (size(X, 1) - Tf + 1):size(X, 1), :)
    worst = 0.0
    n = 0
    for t in (1 + rr.lag):Tf, i in axes(rr.csr.eps, 2)
        v = dot(view(rr.Ms, i, :, t - rr.lag), view(pr.f_pr.X, t, :)) + rr.csr.eps[t, i]
        if isfinite(v) && isfinite(Xtail[t, i])
            worst = max(worst, abs(v - Xtail[t, i]))
            n += 1
        end
    end
    return worst, n
end

recon, recon_pairs = reconciliation(pr, rd.X)
inv_i = findall(isfinite, pr.mu)

pretty_table(DataFrame("max |Ms*f + eps - X|" => recon, "Pairs" => recon_pairs,
                       "max |chol'chol - S|" => maximum(abs,
                                                        transpose(pr.chol[:, inv_i]) * pr.chol[:, inv_i] -
                                                        pr.sigma[inv_i, inv_i]),
                       "max |mu - M*f - b|" => maximum(abs,
                                                       view(pr.mu, inv_i) - view(rr.M * pr.f_pr.mu + rr.b, inv_i)));
             formatters = [numfmt], title = "Three residuals of the fit")

#=
The zero-sum constraint on the industry factor returns is a construction as well. At every
observation we compute the weighted sum of the industry factor returns, relative to the size of its
own terms, and the cell prints the largest of those relative sums.
=#

function family_zero_sum(pr, family)
    rr = pr.rr
    worst = 0.0
    for u in axes(pr.f_pr.X, 1)
        #! The factor return of row u pairs with the exposures of row u - lag.
        t = u - rr.lag
        if t < 1
            continue
        end
        total = 0.0
        magnitude = 0.0
        for k in family
            c = 0.0
            for a in axes(rr.bw, 2)
                e = rr.Ms[a, k, t]
                isfinite(e) && (c += rr.bw[t, a] * e)
            end
            total += c * pr.f_pr.X[u, k]
            magnitude += abs(c * pr.f_pr.X[u, k])
        end
        worst = max(worst, abs(total) / max(magnitude, eps()))
    end
    return worst
end

zero_sum = family_zero_sum(pr, industry_k)

pretty_table(DataFrame("max relative benchmark-weighted industry return" => zero_sum);
             formatters = [numfmt],
             title = "Largest relative weighted sum of the industry factor returns")

#=
## 4. Two orthogonal uncertainty sets

The factor model splits the asset space in two. The loadings span one part, where the model has
something to say. The rest is the orthogonal subspace, the directions the loadings do not reach,
where the model says nothing. A portfolio that bets in the second part bets on estimation error.

[`OrthogonalUncertaintySet`](@ref) takes the factor model from the prior result of the optimisation
it runs in, and confines the uncertainty to that second part. One estimator gives two sets.

  - A low-rank norm ball on the mean. By default its radius is the square root of the 0.95
    quantile of a chi-squared distribution whose degrees of freedom are the dimension `r` of the
    orthogonal subspace.
  - A compact covariance set, `(κ, C, Q)`, whose worst-case variance is `w'Σw + κ·min_z ‖Cw − Qz‖²`.
    The optimiser writes the variance and the penalty with two second-order cone constraints and
    needs no semidefinite constraint. `Q` is an orthonormal basis of the subspace the penalty leaves
    alone, which is the weighted factor span.

We fit both from the prior we already have.
=#

mu_set = mu_ucs(OrthogonalUncertaintySet(), pr)
sigma_set = sigma_ucs(OrthogonalUncertaintySet(), pr)

pretty_table(DataFrame("Rank of the factor span" => size(sigma_set.Q, 2),
                       "Rank of the orthogonal subspace" => size(mu_set.L, 2),
                       "Mean-ball radius" => mu_set.kappa); formatters = [numfmt],
             title = "Ranks of the two subspaces and the radius of the mean set")

#=
The number that shows the effect of the set on a book is how much of the book lies outside the
subspace the penalty leaves alone. That number is `‖(I − QQᵀ)Cw‖ / ‖Cw‖`, and the two sweeps below
move it.
=#

universe = UniverseSets(; dict = Dict("nx" => rd.nx, "ncf" => rr.nf))

solver = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                check_sol = (; allow_local = true, allow_almost = true),
                settings = Dict("verbose" => false))

function orthogonal_share(w, set)
    v = set.C .* w
    return norm(v - set.Q * (transpose(set.Q) * v)) / norm(v)
end

function book(; radius = 0.0, kappa = 1.0, obj = MinimumRisk(), constraint = nothing,
              data = rd)
    u = OrthogonalUncertaintySet(; kappa = kappa, mu_radius = radius)
    return optimise(MeanRisk(; r = UncertaintySetVariance(; ucs = u), obj = obj,
                             opt = JuMPOptimiser(; pe = pe, slv = solver, bgt = 1.0,
                                                 wb = WeightBounds(; lb = 0.0, ub = 0.1),
                                                 sets = universe, lcse = constraint,
                                                 ret = ArithmeticReturn(; ucs = u))), data)
end

#=
### The covariance radius moves the book by degrees

`κ` scales a quadratic penalty on the orthogonal component, so raising it moves the book out of
the orthogonal subspace one step at a time. The minimum-risk book below starts with 89% of its
metric-scaled weight outside the factor span and ends with 0.15% of it.
=#

kappa_grid = [0.0, 1.0, 10.0, 100.0, 1_000.0, 10_000.0]
kappa_books = [book(; kappa = k) for k in kappa_grid]

pretty_table(DataFrame("kappa" => kappa_grid,
                       "Outside the span" =>
                           [orthogonal_share(r.w, sigma_set) for r in kappa_books],
                       "Volatility" =>
                           [sqrt(dot(r.w, pr.sigma * r.w)) for r in kappa_books],
                       "Expected return" => [dot(r.w, pr.mu) for r in kappa_books],
                       "Names" => [count(>(1e-6), r.w) for r in kappa_books]);
             formatters = [(v, i, j) -> if j == 2
                               "$(round(v * 100, digits = 2)) %"
                           elseif j == 3 || j == 4
                               "$(round(v * 10_000, digits = 2)) bp"
                           else
                               v
                           end], title = "The compact covariance radius")

#=
### Calibrating the covariance radius instead of stating it

The sweep above explores `κ` by hand, and the numbers in `kappa_grid` came from nowhere in the
data. You can size `κ` from the sample instead, by putting a rule of
[`AbstractCompactRadiusAlgorithm`](@ref) in the same field. The estimator resolves the rule inside
the fit, where the metric, the loadings and the factor span are all available, and the set it
returns has a plain number as its radius.

Two rules ship, and they answer two different questions.

  - [`ResidualInflation`](@ref) derives `κ` from a confidence level. The penalty acts on the
    idiosyncratic variance. The rule asks how far the estimate of that variance can be from the
    truth, and a variance has a chi-squared bound. Under this model's default metric the answer has
    no unit, because it is the relative inflation itself.
  - [`VarianceFraction`](@ref) treats `κ` as a magnitude with a unit. It sizes the penalty so that
    a reference portfolio pays a stated fraction of its nominal variance.
=#

calibrated = ["Stated" => 100.0, "ResidualInflation()" => ResidualInflation(),
              "ResidualInflation(; alpha = 0.01)" => ResidualInflation(; alpha = 0.01),
              "VarianceFraction(; f = 0.1)" => VarianceFraction(; f = 0.1),
              "VarianceFraction(; f = 0.5)" => VarianceFraction(; f = 0.5)]
calibrated_sets = [sigma_ucs(OrthogonalUncertaintySet(; kappa = k), rd, pr)
                   for (_, k) in calibrated]
calibrated_books = [book(; kappa = k) for (_, k) in calibrated]

pretty_table(DataFrame("kappa" => first.(calibrated),
                       "Resolved" => [s.kappa for s in calibrated_sets],
                       "Outside the span" =>
                           [orthogonal_share(r.w, sigma_set) for r in calibrated_books],
                       "Volatility" =>
                           [sqrt(dot(r.w, pr.sigma * r.w)) for r in calibrated_books],
                       "Names" => [count(>(1e-6), r.w) for r in calibrated_books]);
             formatters = [(v, i, j) -> if j == 2
                               round(v; sigdigits = 4)
                           elseif j == 3
                               "$(round(v * 100, digits = 2)) %"
                           elseif j == 4
                               "$(round(v * 10_000, digits = 2)) bp"
                           else
                               v
                           end],
             title = "Stated and calibrated covariance radii, and the books they give")

#=
The two rules give very different radii. Here
`ResidualInflation` returns about `0.43`, more than two orders of magnitude below the `100.0` the
sweep above needed to move the book. A
chi-squared bound on a residual variance measures estimation error, and over this sample that
error is small. The fit records how many observations each variance is worth, and the default
exponentially weighted variance is worth about 115 of them, not the 440 rows of the fit, so the
bound is wider than the row count suggests. A radius of that size still moves the book very
little, and the table shows about 87% of the metric-scaled weight still outside the factor span. Reach for `VarianceFraction` when you want the
book to move, because it is sized against the nominal variance rather than against the sampling
error. It is also linear in `f`, so the resolved radius of the `f = 0.5` row is five times that of
the `f = 0.1` row.

`ResidualInflation` sizes the radius from the sampling error of the residual variance.
`VarianceFraction` sizes it from the nominal variance. A stated `100.0` comes from neither, and it
stays the same on every fold.

`VarianceFraction` needs a reference portfolio. Its `w0` takes a weight vector, or any optimiser
that is not a finite allocation. The fit needs nothing more, because an optimiser has its own
solver. `nothing` uses the equal-weight book.

The two rules also apply to different factor models. `ResidualInflation` needs the idiosyncratic
variances in `rr.esigma`, and it raises an error on a factor model fitted without them. It also
needs the degrees of freedom behind them. It reads them from `rr.edof`, and it raises an error on a
block that records none unless its own `dof` states them.
`VarianceFraction` does not use them, but the set's default metric,
[`InverseIdiosyncraticVarianceMetric`](@ref), inverts them and raises the same error. On such a
model, give the set `weighting = nothing` as well, which weighs every asset equally. The `alpha` of
`ResidualInflation` defaults to the `alpha` of the `OrthogonalUncertaintySet`, so one confidence level
sizes both the mean set and the covariance set unless you set them apart. The two `alpha`s are tail
probabilities of different errors, and a smaller `alpha` gives a larger radius in both sets.
=#

vf_book = book(; kappa = VarianceFraction(; f = 0.1, w0 = InverseVolatility()))
pretty_table(DataFrame("Reference" => ["Equal weight (default)", "InverseVolatility()"],
                       "Outside the span" =>
                           [orthogonal_share(calibrated_books[4].w, sigma_set),
                            orthogonal_share(vf_book.w, sigma_set)]);
             formatters = [(v, i, j) -> j == 2 ? "$(round(v * 100, digits = 2)) %" : v],
             title = "Share outside the span under VarianceFraction(; f = 0.1), at two reference portfolios")

#=
### The radius is also searchable

You do not have to choose any of this in advance. `kappa` is a plain field, so a search grid can
range over it with the key `"r.ucs.kappa"` on the `strategy` optimiser of section 5, and one grid
can hold rules and numbers together. Each candidate is fitted per fold, and the walk-forward score
decides between them. That is the third route, after stating a size and after calibrating one.

```julia
grid = ["r.ucs.kappa" => [0.0, 1.0, 100.0, ResidualInflation(), VarianceFraction(; f = 0.1)]]
search_cross_validation(strategy, GridSearchCrossValidation(grid; cv = IndexWalkForward(252, 63)), rd)
```
=#

#=
### The mean radius has a threshold, and past it the radius changes nothing

The mean set behaves differently. Its penalty is the norm `−κ‖Lᵀw‖`, and a norm is not
differentiable at zero. Once the radius passes a threshold, the orthogonal component of the book is
exactly zero, and a larger radius changes nothing. On this sample the threshold is below `0.5`,
the first radius above zero in the grid. The maximum-return book below pays 6 bp of expected
return for it, and it goes from 10 names to 73.
=#

radius_grid = [0.0, 0.5, 1.0, 2.0, 4.0, mu_set.kappa]
radius_books = [book(; radius = rad, obj = MaximumReturn()) for rad in radius_grid]

pretty_table(DataFrame("Radius" => radius_grid,
                       "Outside the span" =>
                           [orthogonal_share(r.w, sigma_set) for r in radius_books],
                       "Volatility" =>
                           [sqrt(dot(r.w, pr.sigma * r.w)) for r in radius_books],
                       "Expected return" => [dot(r.w, pr.mu) for r in radius_books],
                       "Names" => [count(>(1e-6), r.w) for r in radius_books]);
             formatters = [(v, i, j) -> if j == 1
                               round(v; digits = 3)
                           elseif j == 2
                               "$(round(v * 100, digits = 4)) %"
                           elseif j == 3 || j == 4
                               "$(round(v * 10_000, digits = 2)) bp"
                           else
                               v
                           end], title = "The mean norm-ball radius")

#=
!!! note "The tangency objective and a mean uncertainty set"
    [`MaximumRatio`](@ref) solves a homogenised problem in a scaled variable `k`. A mean
    uncertainty set wide enough that no feasible portfolio's worst case beats `rf` leaves nothing
    to pin that scale. The objective is then non-positive along every ray, and its supremum is
    at the origin. `MaximumRatio` writes a floor `k >= min_k` for this case, so the constraints
    keep their meaning and the recovered weights keep the mandate. A `k` that comes back on the
    floor tells you that there was no tangency portfolio to find, and that the weights beside it
    maximise the return expression at that scale rather than the ratio. The books on this page use
    [`MinimumRisk`](@ref) and [`MaximumReturn`](@ref), whose scale is fixed at one, so the
    question does not arise for them.

## 5. A walk-forward, under a factor mandate

Everything above was fitted on one sample. A [`WalkForward`](@ref) refits all of it per fold. The
prior refits on the fold's own rows, the two uncertainty sets refit against that fold's factor
model, and a factor-exposure constraint written in a factor name uses the loadings that the fold
fitted.

The mandate below is one line of the constraint grammar, `"size >= 0.10"`, wrapped in an
[`ExposureConstraintEstimator`](@ref) that names the space the factor name lives in.
=#

mandate = ExposureConstraintEstimator(;
                                      lce = LinearConstraintEstimator(;
                                                                      val = "size >= 0.10"),
                                      space = FactorSpace())
ucs_wf = OrthogonalUncertaintySet(; kappa = 100.0)
strategy = MeanRisk(; r = UncertaintySetVariance(; ucs = ucs_wf), obj = MinimumRisk(),
                    opt = JuMPOptimiser(; pe = pe, slv = solver, bgt = 1.0,
                                        wb = WeightBounds(; lb = 0.0, ub = 0.1),
                                        sets = universe, lcse = mandate,
                                        ret = ArithmeticReturn(; ucs = ucs_wf)))

walk = IndexWalkForward(252, 63)
folds = cross_val_predict(strategy, rd, walk)

size_k = findfirst(isequal("size"), rr.nf)
fold_priors = [p.res.jor.pr for p in folds.pred]
fold_sets = [sigma_ucs(OrthogonalUncertaintySet(), prf) for prf in fold_priors]

pretty_table(DataFrame("Fold" => eachindex(folds.pred),
                       "Fit rows" => [size(prf.X, 1) for prf in fold_priors],
                       "Size exposure" =>
                           [(transpose(fold_priors[i].rr.M) * folds.pred[i].res.w)[size_k]
                            for i in eachindex(folds.pred)],
                       "norm(M_fold - M_full)" =>
                           [norm(prf.rr.M - rr.M) for prf in fold_priors],
                       "Outside the span" =>
                           [orthogonal_share(folds.pred[i].res.w, fold_sets[i])
                            for i in eachindex(folds.pred)],
                       "Names" => [count(>(1e-6), p.res.w) for p in folds.pred]);
             formatters = [numfmt], title = "The walk-forward book, fold by fold")

#=
The norm column is not zero, which shows that each fold refit its loadings. The size exposure is
`0.1` in every fold, which is the bound of the mandate. The share outside the span is measured
against the covariance set of each fold's own prior.

## 6. Factor attribution

The last question is where the book's risk and return came from. [`factor_attribution`](@ref)
answers it twice. The predicted decomposition uses the moments of the prior. The realised one
takes a return series and decomposes what happened.
=#

final = book(; kappa = 100.0, constraint = mandate)
predicted = factor_attribution(final.w, final.jor.pr; assets = true)

#=
The realised call needs returns. Our panel lists a fifth of its assets late, and a held asset can
have a non-finite return at an observation before it listed. Under `strict = false` the call warns
and zeroes those pairs, and under `strict = true` it raises. The warning names the assets and counts
the pairs, so you can see when the total is understated.
=#

realised = factor_attribution(final.w, final.jor.pr, rd.X; assets = true, strict = false)

#=
The cell below prints five residuals per decomposition. It measures the systematic, idiosyncratic
and unattributed parts against the portfolio's own volatility and return, and the per-factor
contributions against the systematic part. Each residual is at the level of machine precision.
=#

function attribution_residuals(a)
    return (a.sys.vol_contrib + a.idio.vol_contrib + a.unattr.vol_contrib -
            a.total.vol_contrib,
            a.sys.mu_contrib + a.idio.mu_contrib + a.unattr.mu_contrib - a.total.mu_contrib,
            a.sys.pct_var + a.idio.pct_var + a.unattr.pct_var - 1,
            sum(a.fbd.vol_contrib) - a.sys.vol_contrib,
            sum(a.fmbd.vol_contrib) - a.sys.vol_contrib)
end

residuals = [attribution_residuals(predicted), attribution_residuals(realised)]

pretty_table(DataFrame("Decomposition" => ["Predicted", "Realised"],
                       "sigma parts - sigma" => [r[1] for r in residuals],
                       "mu parts - mu" => [r[2] for r in residuals],
                       "variance shares - 1" => [r[3] for r in residuals],
                       "factors - systematic" => [r[4] for r in residuals],
                       "families - systematic" => [r[5] for r in residuals]);
             formatters = [numfmt], title = "Residuals of the two decompositions")

pretty_table(DataFrame("Component" =>
                           ["Systematic", "Idiosyncratic", "Unattributed", "Total"],
                       "Predicted sigma contribution" =>
                           [predicted.sys.vol_contrib, predicted.idio.vol_contrib,
                            predicted.unattr.vol_contrib, predicted.total.vol_contrib],
                       "Predicted % variance" =>
                           [predicted.sys.pct_var, predicted.idio.pct_var,
                            predicted.unattr.pct_var, 1.0],
                       "Realised sigma contribution" =>
                           [realised.sys.vol_contrib, realised.idio.vol_contrib,
                            realised.unattr.vol_contrib, realised.total.vol_contrib],
                       "Realised mu contribution" =>
                           [realised.sys.mu_contrib, realised.idio.mu_contrib,
                            realised.unattr.mu_contrib, realised.total.mu_contrib]);
             formatters = [numfmt], title = "Where the book's risk and return came from")

pretty_table(DataFrame("Family" => rr.fam, "Factor" => rr.nf,
                       "Predicted sigma contribution" => predicted.fbd.vol_contrib,
                       "Predicted % variance" => predicted.fbd.pct_var,
                       "Realised sigma contribution" => realised.fbd.vol_contrib);
             formatters = [numfmt], title = "By factor")

#=
## 7. Factors and assets with little data, and assets that share a company

The settings below state what the prior does where the panel is thin, and which assets have
correlated idiosyncratic returns. We build a variant of the estimator of section 2 that changes one
setting at a time.

### A factor with no asset

Suppose that no energy company lists before observation 351. Until then, the regression of each date
has no asset that loads on the energy factor, and the factor return it states for that date comes
from no data. `ufmask` says how the factor prior `pe` reads such a value.
[`MaskedUnfittedReturn`](@ref), the default, reads it as a gap, and
[`UnmaskedUnfittedReturn`](@ref) reads it as an observation of the factor.
=#

function variant(; kwargs...)
    return CrossSectionalFactorPrior(; factors = factors,
                                     families = ["industry" => nothing],
                                     neutralise = ["style" => "industry"],
                                     wa = BlendedInverseVarianceWeights(; lambda = 0.5),
                                     rfe = forecast, lambda = 1.0, c = 1.0, kwargs...)
end

energy = findall(isone, view(syn.B, :, findfirst(isequal("industry=Energy"), syn.nf)))
amsk_energy = copy(rd.pnl.amsk)
amsk_energy[1:350, energy] .= false
rd_energy = ReturnsResult(; nx = rd.nx, ts = rd.ts, X = ifelse.(amsk_energy, rd.X, NaN),
                          pnl = AssetPanel(; pf = rd.pnl.pf, amsk = amsk_energy,
                                           emsk = amsk_energy))

factor_prior = EmpiricalPrior(; me = ExpWeightedExpectedReturns(),
                              ce = ExpWeightedCovariance())
masked = prior(variant(; pe = factor_prior), rd_energy)
unmasked = prior(variant(; pe = factor_prior, ufmask = UnmaskedUnfittedReturn()), rd_energy)

energy_k = findfirst(isequal("industry=Energy"), masked.rr.nf)
unfitted = count(any, eachrow(masked.rr.csr.uf))
annual(p) = sqrt(252 * p.f_pr.sigma[energy_k, energy_k])

pretty_table(DataFrame("ufmask" => ["MaskedUnfittedReturn", "UnmaskedUnfittedReturn"],
                       "Dates with no data for a factor" => [unfitted, unfitted],
                       "Energy factor volatility" => [annual(masked), annual(unmasked)]);
             formatters = [numfmt], title = "The energy factor, which starts late")

strict_error = try
    prior(variant(; pe = factor_prior), rd_energy; strict = true)
catch err
    err
end
println(first(strict_error.msg, 160), " ...")

@assert unfitted > 0
@assert annual(masked) > annual(unmasked)
@assert strict_error isa ArgumentError && occursin("\"industry=Energy\"", strict_error.msg)

#=
The unmasked fit averages dates with no data into the volatility of the factor, and states less
risk than the dates with data show. Under the default, the factor prior fills each gap with zero in
its scenarios, so the scenarios of the energy assets read no move of the factor on those dates. It
warns, and names the factor and the cause, as it does for an asset that lists late. `strict = true`
refuses the fill.

### An asset with few returns under a robust estimator

The field `ce` of the prior estimates the correlations between idiosyncratic returns, and its default
`nothing` states that there are none. A [`ThresholdedCovariance`](@ref) keeps each correlation whose size is
above its threshold `t`. A robust estimator inside it, such as [`MinimumCovarianceDeterminant`](@ref), needs rows with
no block of filled gaps. It therefore reads a core of the assets, and two settings handle the rest.

  - `min_core` is the share or number of observations at which an asset must have a return to join
    the core. The default is `FractionOf(0.5)`, more than half. With a rounding mode, such as
    `FractionOf(0.5; rounding = RoundUp)`, exactly half is enough. A [`CountOf`](@ref) states a
    number of observations, and `nothing` sets no bound. An asset that is not active on every date
    stays outside the core.
  - `scomp` states the correlations of an asset outside the core. [`DiagonalCompletion`](@ref), the
    default, gives it none. [`PairwiseCompletion`](@ref) fits that estimator on each pair over the dates that
    the two share, when there are at least `min_obs` of them.

We remove three returns in five from one asset that is listed from the start, and take the last
asset to list as the second case.
=#

thin = N ÷ 5 + 1
late = argmax([findfirst(view(rd.pnl.amsk, :, i)) for i in 1:N])
X_thin = copy(rd.X)
X_thin[[t for t in 1:T if t % 5 < 3], thin] .= NaN
rd_thin = ReturnsResult(; nx = rd.nx, ts = rd.ts, X = X_thin, pnl = rd.pnl)

settings = ["min_core = FractionOf(0.5)" => (;),
            "min_core = nothing" => (; min_core = nothing),
            "min_core = CountOf(60)" => (; min_core = CountOf(60)),
            "scomp = PairwiseCompletion()" => (; scomp = PairwiseCompletion())]
robust_ce = ThresholdedCovariance(; ce = MinimumCovarianceDeterminant(), t = 0.05)
robust = [prior(variant(; ce = robust_ce, kw...), rd_thin) for (_, kw) in settings]

function partners(p, i)
    S = p.rr.esigma
    return count(j -> j != i && abs(S[i, j]) > 0.05 * sqrt(S[i, i] * S[j, j]), 1:N)
end

pretty_table(DataFrame("Setting" => first.(settings),
                       "Thin asset" => [partners(p, thin) for p in robust],
                       "Late asset" => [partners(p, late) for p in robust]);
             title = "Number of assets with an idiosyncratic correlation above 0.05")

@assert partners(robust[1], thin) == 0 && partners(robust[1], late) == 0
@assert partners(robust[2], thin) > 0 && partners(robust[3], thin) > 0
@assert partners(robust[2], late) == 0 && partners(robust[3], late) == 0
@assert partners(robust[4], thin) > 0 && partners(robust[4], late) > 0

#=
Under the default both assets stand alone in the idiosyncratic block. Lowering the bound brings the
thin asset into the core, but not the late one, which was not active on every date. Pairwise
completion reaches both.

### Two share classes of one company

The idiosyncratic returns of most assets are close to independent. Two share classes of one company
are the exception, because they share the news of that company. A diagonal block gives a long-short
position in the two too much risk. A [`BlockDiagonalCovariance`](@ref) in `ce` keeps the
correlations inside small blocks of assets and sets every other one to zero.

The blocks come from two places, and you can use both at once. `group` names a categorical field of
the panel, such as the company that issued the security. `links` finds the pairs with a large
correlation, and `links = nothing` switches that search off.

Our generator draws independent idiosyncratic returns, so we add one shared shock to two assets of the
panel, and a field `issuer` that gives them one company.
=#

twins = [N - 1, N]
shock = 0.015 .* randn(StableRNG(7), T)
X_twin = copy(rd.X)
X_twin[:, twins] .+= shock

issuers = ["Company " * lpad(min(i, N - 1), 3, '0') for i in 1:N]
issuer = asset_panel([CategoricalPanelInput(; name = "issuer",
                                            vals = repeat(reshape(issuers, 1, N), T, 1),
                                            levels = unique(issuers))]; amsk = rd.pnl.amsk,
                     emsk = rd.pnl.emsk)
rd_twin = ReturnsResult(; nx = rd.nx, ts = rd.ts, X = X_twin,
                        pnl = AssetPanel(; pf = [rd.pnl.pf; issuer.pf], amsk = rd.pnl.amsk,
                                         emsk = rd.pnl.emsk))

block_ces = ["nothing" => nothing, "BlockDiagonalCovariance()" => BlockDiagonalCovariance(),
             "BlockDiagonalCovariance(; group, links = nothing)" =>
                 BlockDiagonalCovariance(; group = "issuer", links = nothing)]
block_priors = [prior(variant(; ce = ce), rd_twin) for (_, ce) in block_ces]

function idiosyncratic(p)
    S = p.rr.esigma
    return S isa AbstractVector ? Matrix(Diagonal(S)) : S
end
function linked_pairs(p)
    S = idiosyncratic(p)
    return count(!iszero(S[i, j]) for j in 1:N for i in 1:(j - 1))
end
function idiosyncratic_correlation(p, (i, j))
    S = idiosyncratic(p)
    return S[i, j] / sqrt(S[i, i] * S[j, j])
end
function pair_volatility(p, (i, j))
    S = p.sigma
    return sqrt(252 * (S[i, i] + S[j, j] - 2 * S[i, j]))
end

pretty_table(DataFrame("ce" => first.(block_ces),
                       "Correlated pairs" => linked_pairs.(block_priors),
                       "Idiosyncratic correlation" =>
                           [idiosyncratic_correlation(p, twins) for p in block_priors],
                       "Volatility of long one, short the other" =>
                           [pair_volatility(p, twins) for p in block_priors]);
             formatters = [numfmt],
             title = "Two share classes under three idiosyncratic blocks")

@assert idiosyncratic_correlation(block_priors[1], twins) == 0
@assert idiosyncratic_correlation(block_priors[3], twins) > 0
@assert linked_pairs(block_priors[3]) == 1

#=
With `nothing` the prior gives the two assets no idiosyncratic correlation, and it overstates the
risk of the position that is long one and short the other. The default `BlockDiagonalCovariance()` gives
the same numbers, because its search links a pair only at a correlation of 0.5 or more, and this pair
has about 0.3. The `issuer` field gives the prior the one pair that shares a company.

The rule `bcor` states where the correlations inside a block come from.

  - [`PairwiseRows`](@ref), the default, fits each pair on the observations that the pair shares, so
    a gap of one asset does not touch two others.
  - [`JointRows`](@ref) fits a whole block on the observations that all its assets share.
  - [`CommonCorrelation`](@ref) gives every pair of a block one number, the mean of the fitted
    correlations. Use it for a block of alike assets with few observations.

A new share class shares too few observations with the older one for a fit. The field `unfitted` of
the first two rules states the correlation of such a pair. `unfitted = BlockAverageCorrelation()`
takes the mean of the fitted pairs of the block, and `unfitted = StatedCorrelation(; rho = 0.9)`
takes a number that you state for two assets of one company. [`covariance_blocks`](@ref) returns the
block of each asset.

### The scenarios of an asset that lists late

The prior also holds a scenario of every asset at every observation of the fit, which a tail measure
such as [`ConditionalValueatRisk`](@ref) reads. An asset that lists late has no return at the first
of them. Its factor exposures are known, so the prior computes the factor part of the scenario. The
field `residual_fill` states the idiosyncratic part. [`MeanResidualFill`](@ref), the default, takes
the mean of the standardised idiosyncratic returns of the other assets on that date.
[`ZeroResidualFill`](@ref) takes zero.
=#

fills = ["MeanResidualFill" => MeanResidualFill(), "ZeroResidualFill" => ZeroResidualFill()]
fill_priors = [prior(variant(; residual_fill = fill), rd) for (_, fill) in fills]
rows = (T - size(pr.X, 1) + 1):T
unlisted = findall(!, view(rd.pnl.amsk, rows, late))

pretty_table(DataFrame("residual_fill" => first.(fills),
                       "Dates before the listing" => length(unlisted),
                       "Finite scenarios on them" =>
                           [count(isfinite, view(p.X, unlisted, late)) for p in fill_priors],
                       "Volatility of these scenarios" =>
                           [std(view(p.X, unlisted, late)) for p in fill_priors]);
             formatters = [numfmt], title = "Scenarios of the last asset to list")

@assert all(p -> all(isfinite, view(p.X, unlisted, late)), fill_priors)

#=
Both rules give a finite scenario on every date, so the asset can enter a tail measure. These
scenarios are part of the model and not returns that the asset had.

### An asset that is alone in its industry

When one asset is the only member of its industry, the regression can set the return of the industry
to whatever makes the residual of that asset zero. The zero says nothing about the idiosyncratic risk of
the asset. The field `variance_leverage_one_mask` states whether the variance of the asset reads such
zeros. [`UnmaskedLeverageOne`](@ref), the default, reads them. The return of the industry already
holds the risk of the asset while it is alone, so the default does not count that risk twice.
[`MaskedLeverageOne`](@ref) leaves them out, so the variance rests on true residuals alone.

The difference shows after the industry gets a second member. We let all but one of the energy
companies list after observation 380. A market beta needs 60 returns, so they join the regression after
observation 440. The table compares the idiosyncratic volatility of the lone company at the end with the
one that the generator used. The constraint of `families` ties the industry returns to each other, so
the residual of a lone asset is then small but not zero. We fit without that constraint here.
=#

lone = energy[findfirst(i -> rd.pnl.amsk[1, i], energy)]
amsk_lone = copy(rd.pnl.amsk)
amsk_lone[1:380, setdiff(energy, lone)] .= false
rd_lone = ReturnsResult(; nx = rd.nx, ts = rd.ts, X = ifelse.(amsk_lone, rd.X, NaN),
                        pnl = AssetPanel(; pf = rd.pnl.pf, amsk = amsk_lone,
                                         emsk = amsk_lone))
masks = ["UnmaskedLeverageOne" => UnmaskedLeverageOne(),
         "MaskedLeverageOne" => MaskedLeverageOne()]
lone_priors = [prior(variant(; families = nothing, variance_leverage_one_mask = mask),
                     rd_lone) for (_, mask) in masks]

pretty_table(DataFrame("variance_leverage_one_mask" => first.(masks),
                       "Fitted idiosyncratic volatility" =>
                           [sqrt(p.rr.esigma[lone]) for p in lone_priors],
                       "True idiosyncratic volatility" => sqrt(syn.ivar[lone]));
             formatters = [numfmt],
             title = "The energy company that was alone until observation 440")

@assert lone_priors[1].rr.esigma[lone] < lone_priors[2].rr.esigma[lone]

#=
The default still remembers the zeros, so it states a volatility below the true one until enough new
observations arrive. Under `MaskedLeverageOne`, an asset that has always been alone has no variance,
and the prior then leaves it out of the investable assets.

Two more settings handle an asset whose own variance says nothing.

  - [`OrthogonalUncertaintySet`](@ref) gives an asset that is alone in its industry the mean variance
    of the other assets. `leverage_one_variance = ZeroLeverageOneVariance()` gives it a variance of
    zero.
  - [`BlendedInverseVarianceWeights`](@ref) gives an asset with no variance yet, such as a new
    listing, its capitalisation weight. `inverse_variance_fill = ZeroInverseVarianceFill()` gives it
    the fraction `1 - lambda` of that weight.

## Where to go next

  - [Cross-sectional factor model through a Pipeline](@ref example-cross-sectional-factor-model-through-a-pipeline)
    reaches the same weights with the panel passed into the pipeline as data.
  - [Reading a return forecast before an optimiser sees it](@ref example-reading-a-return-forecast-before-an-optimiser-sees-it) scores the
    `rfe` of section 2 out of sample, against what happened next, and compares it with another.
  - [Factor priors](@ref example-factor-priors) is the counterpart of section 2
    through time.
  - [Uncertainty sets](@ref example-uncertainty-sets) covers the box, ellipsoidal and
    norm-ball shapes that the orthogonal sets of section 4 specialise.
  - [Factor exposure constraints](@ref example-factor-exposure-constraints) is the
    full grammar behind the one-line mandate of section 5.
=#
