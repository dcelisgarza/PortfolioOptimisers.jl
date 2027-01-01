"""
$(DocStringExtensions.TYPEDEF)

Estimates a covariance matrix by an exponentially weighted recursion in which each pair of assets ages on its own common observations, and which resets on an inactive period.

An entry for a pair of assets steps only at an observation where both assets are valid. A holiday of one asset thus holds its variance and each of its covariances, because it carries no information about them. The state starts at zero, and a second state holds the weight that each pair has gained. The estimate divides each entry by that weight, so each entry is the exponentially weighted mean of the product over the common observations of its pair.

The variance of an asset reads every observation of that asset, and the cross product of a pair reads the common ones alone. After a late listing or a holiday the two cover different periods. A change of volatility between them then moves their ratio, although the correlation is the same.

The `pair_variance` field names the variances that the correlation of a pair divides by. [`SharedRowVariance`](@ref), the default, reads the squares of the common observations, and the covariance is that correlation times the two volatilities of the report. [`OwnRowVariance`](@ref) reports the weighted mean of the product as it is. Where every asset has the same valid observations, the two rules give one matrix.

A matrix whose entries each read their own observations need not be positive semidefinite. Where the assets do not share one history, for example after a holiday or a late listing, and the matrix is not positive semidefinite, the estimate clips the negative eigenvalues of its correlation to zero and keeps its variances. The congruence that held the correlation on a holiday is positive semidefinite by construction, but it shrinks every correlation of a pair with different histories towards zero, and a simulation measured the cost. Where every asset has the same valid observations, the two rules agree.

The `holiday` field acts on the state at each step, before any read. By default it is `nothing`, and the step holds each pair of an asset on a holiday. The state itself can then fail to be positive semidefinite, and only the read repairs it. [`ScaleHolidayPairs`](@ref) scales those pairs by the root of the decay where the state fails. A consumer of the state, such as a fit that goes on online, then reads a positive semidefinite state.

Under [`OwnRowVariance`](@ref) that rule shrinks the correlations of the scaled pairs. Under [`SharedRowVariance`](@ref) the squares of a pair take the same scale. The pair stays a correlation of its shared observations, and those before the holiday have less weight.

A young asset that stays investable has a cost for the prior. A prior fitted with this estimator fills the rows that the asset lacks with zeros through [`scenario_fill`](@ref), because every consumer of a Prior Result reads its returns matrix. A scenario-based measure then reads a zero return where the asset had none, and it understates the risk of that asset over those rows. The covariance stays the estimate that this recursion made from the rows it saw. The fill is silent at or below the `fill_limit` field of the fitting prior, which is a share of the observations of that asset. Above the limit it warns, and under `strict` it refuses every fill. `fill_limit` defaults to `nothing`, and this family has no `CoveragePolicy` to derive a limit from, so the prior names every fill.

The estimator has no window of its own. [`WindowedCovariance`](@ref) is its window: the wrapper keeps the last `window` observations of the returns and of the active mask, and the recursion starts cold at the first of them. The example below fits the covariance of an [`EmpiricalPrior`](@ref) on the last 500 observations.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ExpWeightedCovariance(;
        decay::Number = exp2(-inv(40.0)),
        min_obs::Int_Warmup = HalfLifeWarmup(),
        centring::AbstractCentring = EstimatedCentring(),
        holiday::Option{<:AbstractHolidayPairRule} = nothing,
        pair_variance::AbstractPairVarianceRule = SharedRowVariance(),
        cache::Option{<:AbstractPartialFitState} = nothing
    ) -> ExpWeightedCovariance

    ExpWeightedCovariance(decay::Number, min_obs::Int_Warmup,
                          centring::AbstractCentring,
                          holiday::Option{<:AbstractHolidayPairRule},
                          pair_variance::AbstractPairVarianceRule,
                          cache::Option{<:AbstractPartialFitState})

Keywords correspond to the struct's fields. The default `min_obs` is the half-life of `decay`, and [`HalfLifeWarmup`](@ref) states the rule and its rounding.

## Validation

  - $(val_dict[:decay])
  - $(val_dict[:min_obs])

## Propagated parameters

[`factory`](@ref) passes its arguments on to this `@fprop` field:

  - `cache`: Carried unchanged through [`factory`](@ref).

## View parameters

[`port_opt_view`](@ref) takes the view of this `@vprop` field at the selected indices:

  - `cache`: Sliced to the selected assets through [`port_opt_view`](@ref).

# Mathematical definition

```math
\\begin{align}
m_{t,\\,i} &= \\frac{\\sum_{u \\in \\mathcal{V}_i,\\, u < t} \\lambda^{c_i(u,\\, t)} x_{u,\\,i}}{\\sum_{u \\in \\mathcal{V}_i,\\, u < t} \\lambda^{c_i(u,\\, t)}}\\,, \\\\
e_{t,\\,i} &= x_{t,\\,i} - m_{t,\\,i}\\,, \\\\
S_{ij} &= (1 - \\lambda) \\sum_{t \\in \\mathcal{D}_i \\cap \\mathcal{D}_j} \\lambda^{c_{ij}(t)} \\frac{e_{t,\\,i} e_{t,\\,j}}{1 + q_{t,\\,ij}}\\,, \\\\
W_{ij} &= (1 - \\lambda) \\sum_{t \\in \\mathcal{D}_i \\cap \\mathcal{D}_j} \\lambda^{c_{ij}(t)} = 1 - \\lambda^{n_{ij}}\\,, \\\\
V_{i\\mid j} &= (1 - \\lambda) \\sum_{t \\in \\mathcal{D}_i \\cap \\mathcal{D}_j} \\lambda^{c_{ij}(t)} \\frac{e_{t,\\,i}^{2}}{1 + q_{t,\\,ii}}\\,, \\\\
\\hat{\\Sigma}_{ii} &= \\frac{S_{ii}}{W_{ii}}\\,, \\\\
\\hat{\\rho}_{ij} &= \\frac{S_{ij}}{\\sqrt{V_{i\\mid j} V_{j\\mid i}}}\\,, \\\\
\\hat{\\Sigma}_{ij} &= \\hat{\\rho}_{ij} \\sqrt{\\hat{\\Sigma}_{ii} \\hat{\\Sigma}_{jj}}\\,, \\quad i \\neq j\\,.
\\end{align}
```

Where:

  - $(math_dict[:lambda_ew])
  - $(math_dict[:x_ti_ret])
  - ``\\mathcal{V}_i``: Valid observations of asset ``i``. They are the observations after the last one at which the active mask excludes the asset, where the return of the asset is finite.
  - ``\\mathcal{D}_i``: The observations of ``\\mathcal{V}_i`` that give a deviation. Under [`EstimatedCentring`](@ref), the default, they are every one but the first, because the first has no location before it. Under [`PreCentred`](@ref) they are every one.
  - $(math_dict[:n_i_ew])
  - ``c_i(u,\\, t)``: Count of the observations of ``\\mathcal{V}_i`` that lie strictly between ``u`` and ``t``.
  - ``c_{ij}(t)``: Count of the observations of ``\\mathcal{D}_i \\cap \\mathcal{D}_j`` that lie after ``t``.
  - ``n_{ij}``: Count of the observations of ``\\mathcal{D}_i \\cap \\mathcal{D}_j``.
  - ``m_{t,\\,i}``: Location of asset ``i`` before the observation ``t``, the normalised exponentially weighted mean of its valid returns. It is zero under `PreCentred`.
  - ``e_{t,\\,i}``: Deviation of asset ``i`` at the observation ``t``.
  - ``q_{t,\\,ij}``: The overlap of the two locations, the sum over their common returns of the products of their normalised weights, so ``1 + q_{t,\\,ij}`` is the factor of [`centring_pair_factor`](@ref). It is zero under `PreCentred`.
  - ``S_{ij}``: Entry of the internal state.
  - ``W_{ij}``: Weight that the pair holds in ``S_{ij}``, the entry of the second state.
  - ``V_{i\\mid j}``: Squares of asset ``i`` over the common observations of the pair, at the weights of ``S_{ij}``.
  - ``\\hat{\\rho}_{ij}``: Correlation of the pair, clamped to ``[-1, 1]``. It is zero where one of the two squares is zero. Under `PreCentred` the Cauchy-Schwarz inequality holds it inside the bounds.
  - ``\\hat{\\Sigma}_{ij}``: Entry of the estimate, before the repair below. Under [`OwnRowVariance`](@ref) an entry off the diagonal is ``S_{ij} / W_{ij}``. It is `NaN` where asset ``i`` or asset ``j`` has fewer than `min_obs` valid observations, or no deviation, or where the active mask excludes it at the last observation.

For returns that are independent in time, ``\\mathbb{E}[e_{t,\\,i} e_{t,\\,j}] = \\sigma_{ij} (1 + q_{t,\\,ij})``, so each term of ``S_{ij}`` has the mean ``\\sigma_{ij}``, and ``S_{ij} / W_{ij}`` is unbiased from the second return of each asset, whatever the mean. Under `PreCentred` it is too large by the product of the two means. [`ZeroStartCentring`](@ref) keeps the uncorrected rule: ``\\mathcal{D}_i = \\mathcal{V}_i``, ``q_{t,\\,ij} = 0``, and the location is the recursion ``m \\leftarrow \\lambda m + (1 - \\lambda) x`` from zero, not divided by its weight.

The weights of ``S_{ij}`` sum to ``W_{ij}``, so ``S_{ij} / W_{ij}`` is a weighted mean of products whose weights sum to one, over the common observations of the pair. That mean holds the covariance of those observations. With ``\\bar{v}_{i\\mid j} = V_{i\\mid j} / W_{ij}``, the estimate is that mean times ``\\sqrt{(\\hat{\\Sigma}_{ii} / \\bar{v}_{i\\mid j}) (\\hat{\\Sigma}_{jj} / \\bar{v}_{j\\mid i})}``, which carries it from the variances of the common observations to those of the report. Take ``\\boldsymbol{x}_{t} = \\operatorname{diag}(s_{t}) \\boldsymbol{z}_{t}``, with one correlation for ``\\boldsymbol{z}_{t}`` and a volatility ``s_{t}`` that moves over time. Then ``\\hat{\\rho}_{ij}`` reads the volatilities of the observations that ``S_{ij}`` reads.

At each observation the recursion is ``S_{\\mathcal{V}\\mathcal{V}} \\leftarrow \\lambda S_{\\mathcal{V}\\mathcal{V}} + (1 - \\lambda) e_{\\mathcal{V}} e_{\\mathcal{V}}^\\intercal`` on the block of the valid assets, and ``W`` takes the same step with every product one. Every other entry holds.

Where every asset has the same valid observations, ``V_{i\\mid j} = S_{ii}`` and ``W_{ij} = \\sqrt{W_{ii} W_{jj}}``, so the estimate is the congruence ``D S D`` with ``D = \\operatorname{diag}(1 / \\sqrt{1 - \\lambda^{n_i}})``. ``S`` is then a sum of positive semidefinite outer products, and so is the estimate. Where the histories differ, ``n_{ij} \\le \\min(n_i, n_j)``, so ``W_{ij} \\le \\sqrt{W_{ii} W_{jj}}``, and the congruence would divide ``S_{ij}`` by more than its weight and shrink the correlation of the pair towards zero. The division by ``W_{ij}`` does not, but its matrix can fail to be positive semidefinite.

Under [`OwnRowVariance`](@ref), a variance that falls while the covariances of its asset hold can imply a correlation above one. Under [`SharedRowVariance`](@ref) no pair can, but three pairs that read different observations can still give a negative eigenvalue. Where the smallest eigenvalue of the correlation is below ``-n\\,\\varepsilon`` times its largest, the estimate clips the negative eigenvalues to zero, restores the unit diagonal, and keeps the variances.

# Examples

```jldoctest
julia> ce = ExpWeightedCovariance();

julia> ce.decay ≈ exp2(-inv(40.0))
true

julia> ce.min_obs(ce.decay)
40

julia> pe = EmpiricalPrior(; ce = WindowedCovariance(; ce = ce, window = 500));

julia> pe.ce.window
500
```

# Related

  - [`WindowedCovariance`](@ref)
  - [`AbstractCovarianceEstimator`](@ref)
  - [`ExpWeightedCovarianceState`](@ref)
  - [`HalfLifeWarmup`](@ref)
  - [`AbstractPairVarianceRule`](@ref)
  - [`AbstractHolidayPairRule`](@ref)
  - [`ExpWeightedExpectedReturns`](@ref)
  - [`ExpWeightedVariance`](@ref)
  - [`RegimeAdjustedExpWeightedCovariance`](@ref)
  - [`partial_fit!`](@ref)
  - [`scenario_fill`](@ref)
  - [`EmpiricalPrior`](@ref)
"""
@propagatable @concrete struct ExpWeightedCovariance <: AbstractCovarianceEstimator
    """
    $(field_dict[:decay])
    """
    decay
    """
    $(field_dict[:ew_min_obs])
    """
    min_obs
    """
    $(field_dict[:centring])
    """
    centring
    """
    $(field_dict[:ew_holiday])
    """
    holiday
    """
    $(field_dict[:ew_pair_variance])
    """
    pair_variance
    """
    $(field_dict[:ew_cache])
    """
    @fprop @vprop cache
    function ExpWeightedCovariance(decay::Number, min_obs::Int_Warmup,
                                   centring::AbstractCentring,
                                   holiday::Option{<:AbstractHolidayPairRule},
                                   pair_variance::AbstractPairVarianceRule,
                                   cache::Option{<:AbstractPartialFitState})
        assert_unit_interval(decay, :decay)
        assert_warmup(min_obs, :min_obs, decay)
        return new{typeof(decay), typeof(min_obs), typeof(centring), typeof(holiday),
                   typeof(pair_variance), typeof(cache)}(decay, min_obs, centring, holiday,
                                                         pair_variance, cache)
    end
end
function ExpWeightedCovariance(; decay::Number = exp2(-inv(40.0)),
                               min_obs::Int_Warmup = HalfLifeWarmup(),
                               centring::AbstractCentring = EstimatedCentring(),
                               holiday::Option{<:AbstractHolidayPairRule} = nothing,
                               pair_variance::AbstractPairVarianceRule = SharedRowVariance(),
                               cache::Option{<:AbstractPartialFitState} = nothing)::ExpWeightedCovariance
    return ExpWeightedCovariance(decay, min_obs, centring, holiday, pair_variance, cache)
end
"""
    warmup_count(ce::ExpWeightedCovariance) -> Integer
    warmup_count(ce::RegimeAdjustedExpWeightedCovariance) -> Integer

Fewest observations of an asset with a published variance, the `min_obs` of the estimator as a count.

[`resolve_value`](@ref) calls a rule with `decay`. An estimator with a `cor_decay` passes both decays.

# Related

  - [`HalfLifeWarmup`](@ref)
  - [`refit_estimator`](@ref)
"""
function warmup_count(ce::ExpWeightedCovariance)::Integer
    return resolve_value(ce.min_obs, ce.decay)
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the running state of an incremental exponentially weighted covariance fit.

The struct is immutable, and each of its fields is an array or a `Ref` that the recursion writes in place, or `nothing`. [`partial_fit!`](@ref) stores the state in the `cache` field of [`ExpWeightedCovariance`](@ref), and `cov(ce, state)` reads the estimate out of it.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`ExpWeightedCovariance`](@ref)
"""
@concrete struct ExpWeightedCovarianceState <: AbstractPartialFitState
    """
    $(field_dict[:ra_covariance])
    """
    covariance
    """
    $(field_dict[:ew_weight])
    """
    weight
    """
    $(field_dict[:ew_shared])
    """
    shared
    """
    $(field_dict[:ra_location])
    """
    location
    """
    $(field_dict[:ew_overlap])
    """
    overlap
    """
    $(field_dict[:obs_count])
    """
    obs_count
    """
    $(field_dict[:ra_active])
    """
    active
    """
    $(field_dict[:ew_rows])
    """
    rows
end
"""
$(DocStringExtensions.TYPEDEF)

Scales the held pairs of an exponentially weighted covariance by the root of the decay, where the state fails.

The rule acts where the state fails to be positive semidefinite after a step. The step moves the block of the assets that have a deviation, ``S_{\\mathcal{V}\\mathcal{V}} \\leftarrow \\lambda S_{\\mathcal{V}\\mathcal{V}} + (1 - \\lambda) e_{\\mathcal{V}} e_{\\mathcal{V}}^\\intercal``, and holds every other entry. An asset on a holiday thus holds its covariance with an asset whose variance decays, and the state can fail to be positive semidefinite. Where it does, the rule multiplies each entry between an asset that stepped and an asset that did not by ``\\sqrt{\\lambda}``. The state is then ``D S D`` of the state before the step plus the term of the step, with ``D = \\sqrt{\\lambda}`` on the assets that stepped and one elsewhere.

A congruence keeps a positive semidefinite matrix so, and the term of the step is a weighted outer product. The state is thus positive semidefinite where the state before the step is and where the term is.

The term is an outer product where the factors of [`centring_pair_factor`](@ref) are equal, as under [`PreCentred`](@ref). On the separate path of [`RegimeAdjustedExpWeightedCovariance`](@ref), the rule acts on the correlation state at `cor_decay`.

The weight state takes no scaling, because it counts the common observations of each pair. Under [`OwnRowVariance`](@ref) the read divides each pair by its weight, and it shrinks the correlation of each scaled pair by ``\\sqrt{\\lambda}``. Under [`SharedRowVariance`](@ref) the squares of the pair take the scale of its product. The read is then a weighted correlation of the shared observations, with no shrink, and the observations before the holiday have less weight in it. The rule keeps the state positive semidefinite where a consumer reads the state, and the read still repairs a report that is not positive semidefinite.

The state with HAC lags of [`RegimeAdjustedExpWeightedCovariance`](@ref) takes no test. The rule scales the pairs at each holiday, and it adds the product of the new deviation with the earlier deviations of the held asset. That state is then positive semidefinite at each step, and the read shrinks more pairs under [`OwnRowVariance`](@ref). A simulation took a true covariance of 0.6, three lags and a half-life of 4. With a holiday in a quarter of the cells, the mean of the read was 0.48 under that rule. Under [`SharedRowVariance`](@ref) the read takes the products of the shared observations alone, with no scale, so it is the read of a `holiday` of `nothing`.

The test is a Cholesky factor of the state with each variance ``S_{ii}`` raised to ``S_{ii} (1 + n \\varepsilon)``, where ``n`` is the count of assets. The raised variance has a floor at the least positive normal number of the type. The shift of ``n \\varepsilon`` on the scale of the correlation is the threshold of the eigenvalue test of [`restore_psd!`](@ref), so the two tests agree. The floor lets an asset with no history pass. The rule tests nothing, and holds the state, where every entry between the two sets of assets is zero.

# Constructors

    ScaleHolidayPairs() -> ScaleHolidayPairs

# Examples

```jldoctest
julia> ExpWeightedCovariance(; holiday = ScaleHolidayPairs()).holiday
ScaleHolidayPairs()
```

# Related

  - [`AbstractHolidayPairRule`](@ref)
  - [`holiday_step!`](@ref)
  - [`ExpWeightedCovariance`](@ref)
  - [`RegimeAdjustedExpWeightedCovariance`](@ref)
"""
struct ScaleHolidayPairs <: AbstractHolidayPairRule end
"""
    holiday_step!(::Nothing, S::MatNum, V::Option{<:Base.RefValue}, stepped::AbstractVector{<:Bool}, decay::Number)
    holiday_step!(::ScaleHolidayPairs, S::MatNum, V::Option{<:Base.RefValue}, stepped::AbstractVector{<:Bool}, decay::Number)

Repairs the state of an exponentially weighted covariance after a step, under the rule of the `holiday` field of the estimator.

# Algorithm

 1. Under `nothing`, return `S`.
 2. Under [`ScaleHolidayPairs`](@ref), return `S` where no asset stepped or where every asset stepped. Also return it where each entry between the two sets of assets is zero.
 3. Copy `S`, raise each diagonal entry to `max(S[i, i] * (1 + n * eps), floatmin)`, and return `S` where the copy has a Cholesky factor.
 4. Multiply each entry between an asset that stepped and an asset that did not by `sqrt(decay)`. Do it on both sides of the diagonal, so `S` stays exactly symmetric. Multiply the same entries of the squares of `V` with [`shared_row_scale!`](@ref), so a pair keeps the ratio of its product to its squares.

# Arguments

  - `S::MatNum`: The state after the step. The method writes it in place.
  - `V::Option{<:Base.RefValue}`: The squares over the shared observations of [`shared_row_squares`](@ref), after the step, or `nothing`. The method writes them in place.
  - `stepped::AbstractVector{<:Bool}`: Mask of the assets whose block the step moved.
  - `decay::Number`: Decay of the step.

# Returns

  - `S::MatNum`: The state. It is the same object as the argument.

# Related

  - [`AbstractHolidayPairRule`](@ref)
  - [`ScaleHolidayPairs`](@ref)
  - [`process_observation!`](@ref)
"""
function holiday_step!(::Nothing, S::MatNum, ::Option{<:Base.RefValue},
                       ::AbstractVector{<:Bool}, ::Number)
    return S
end
function holiday_step!(::ScaleHolidayPairs, S::MatNum, V::Option{<:Base.RefValue},
                       stepped::AbstractVector{<:Bool}, decay::Number)
    held = .!stepped
    if !any(stepped) || !any(held) || all(iszero, view(S, stepped, held))
        return S
    end
    T = eltype(S)
    A = copy(S)
    di = LinearAlgebra.diagind(A)
    view(A, di) .= max.(view(A, di) .* (one(T) + size(A, 1) * eps(T)), floatmin(T))
    if LinearAlgebra.issuccess(LinearAlgebra.cholesky(LinearAlgebra.Symmetric(A);
                                                      check = false))
        return S
    end
    r = sqrt(decay)
    view(S, stepped, held) .*= r
    view(S, held, stepped) .*= r
    shared_row_scale!(V, stepped, r)
    return S
end
"""
$(DocStringExtensions.TYPEDEF)

Normalises the cross product of each pair by the variances of the observations that both assets share. This is the default rule.

The correlation of a pair is that of a fit of the two assets on their shared observations. A change of volatility outside those observations does not move it. The covariance is the correlation times the two volatilities of the report, and each of those reads all the observations of its asset.

The rule holds the squares of each asset over the shared observations of each pair, one more `N × N` array, and two more with HAC lags. An available-case [`Covariance`](@ref) holds one more too. [`ScaleHolidayPairs`](@ref) with HAC lags holds a further one. The state makes that array at the first observation where the histories of two assets differ, so a sample with no gap has none.

The correlation is a ratio of three estimates, and it is not unbiased in a short sample. With one shared observation it is one in size, and with two under a mean that the pair fits. Nine simulations of an exponentially weighted covariance took late listings and holidays. The root-mean-square error of the correlations was below that of [`OwnRowVariance`](@ref) in each one, and far below it where the volatility fell after a listing.

The covariance reads the volatilities of the report. After a fall of the volatility those are too large, and in three of the simulations the covariance matrix had an error up to 10% above that of `OwnRowVariance`.

# Mathematical definition

```math
\\begin{align}
\\hat{\\rho}_{ij} &= \\frac{S_{ij}}{\\sqrt{V_{i\\mid j} V_{j\\mid i}}}\\,, \\\\
V_{i\\mid j} &\\leftarrow \\begin{cases} \\lambda V_{i\\mid j} + (1 - \\lambda) u_{i}^{2} & \\text{where } i \\text{ and } j \\text{ step}\\,, \\\\ V_{i\\mid j} & \\text{otherwise}\\,. \\end{cases}
\\end{align}
```

Where:

  - ``\\hat{\\rho}_{ij}``: Correlation of the pair.
  - ``S_{ij}``: Weighted sum of the cross product of the pair.
  - ``V_{i\\mid j}``: Weighted sum of the squares of asset ``i`` over the observations that it shares with asset ``j``.
  - $(math_dict[:lambda_ew])
  - ``u_{i}^{2}``: Squared deviation of asset ``i``, divided by its factor of [`centring_pair_factor`](@ref).

An available-case [`Covariance`](@ref) takes plain sums in place of the recursion, about the centre of the pair. With HAC lags the squares hold the lagged products of asset ``i`` too, and their weight is a sum of its own. A sum of squares that is not above zero gives a correlation of zero.

Under [`ScaleHolidayPairs`](@ref) the squares of a pair take the scale of its product, so that rule does not shrink the correlation. [`OwnRowVariance`](@ref) with `ScaleHolidayPairs` gives the correlation that shrinks at a holiday.

# Constructors

    SharedRowVariance() -> SharedRowVariance

# Examples

```jldoctest
julia> ExpWeightedCovariance().pair_variance
SharedRowVariance()
```

# Related

  - [`AbstractPairVarianceRule`](@ref)
  - [`OwnRowVariance`](@ref)
  - [`ExpWeightedCovariance`](@ref)
  - [`RegimeAdjustedExpWeightedCovariance`](@ref)
  - [`CoveragePolicy`](@ref)
"""
struct SharedRowVariance <: AbstractPairVarianceRule end
"""
$(DocStringExtensions.TYPEDEF)

Normalises the cross product of each pair by the variance of each asset over all its own observations.

The covariance of a pair is the weighted mean of the product over the shared observations, and the report divides it by nothing else. In an available-case [`Covariance`](@ref) it is the sample covariance of the pair. That mean is an unbiased estimate where the moments do not change over time. The correlation that it implies divides by variances of other observations. After a late listing or a holiday, a change of volatility then moves the correlation, although the true one did not change. The implied correlation can exceed one.

The rule holds no array beside the sum and the weight of each pair, so it costs less on a sample with gaps.

With [`ScaleHolidayPairs`](@ref) it gives a correlation that shrinks towards zero at a holiday, because the scale reaches the product and not the variances. Under [`SharedRowVariance`](@ref) the squares take the scale too, and the correlation does not shrink.

# Constructors

    OwnRowVariance() -> OwnRowVariance

# Examples

```jldoctest
julia> ExpWeightedCovariance(; pair_variance = OwnRowVariance()).pair_variance
OwnRowVariance()
```

# Related

  - [`AbstractPairVarianceRule`](@ref)
  - [`SharedRowVariance`](@ref)
  - [`ExpWeightedCovariance`](@ref)
  - [`RegimeAdjustedExpWeightedCovariance`](@ref)
  - [`CoveragePolicy`](@ref)
"""
struct OwnRowVariance <: AbstractPairVarianceRule end
"""
    shared_row_squares(::OwnRowVariance, ::Type{T})
    shared_row_squares(::SharedRowVariance, ::Type{T})

Makes the cold state of the squares of each asset over the observations that it shares with each other asset.

While every asset has the same observations, the squares of an asset are its entry on the diagonal of the state of the pairs. The state holds `nothing` until then, and [`shared_row_split!`](@ref) makes the matrix at the first observation that breaks it.

# Arguments

  - `T`: Element type of the state.

# Returns

  - `V::Option{<:Base.RefValue}`: `nothing` under [`OwnRowVariance`](@ref), which reads no shared observation. A `Ref` that holds `nothing` or an `N × N` matrix of `T` under [`SharedRowVariance`](@ref).

# Related

  - [`AbstractPairVarianceRule`](@ref)
  - [`shared_row_step!`](@ref)
  - [`shared_row_variance`](@ref)
  - [`CoverageCounts`](@ref)
"""
function shared_row_squares(::OwnRowVariance, ::Type)
    return nothing
end
function shared_row_squares(::SharedRowVariance, ::Type{T}) where {T}
    return Ref{Option{Matrix{T}}}(nothing)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the matrix of `V`, and makes it where `mask` splits the assets for the first time.

Until that observation every asset has the same history. The squares of asset `i` with every other asset are then the diagonal entry `S[i, i]`, so the matrix starts with that entry along row `i`.

The products of the pairs over their shared observations are then `S` itself, and they take `start = copy`.

# Arguments

  - `V::Base.RefValue`: The squares, or `nothing` inside the `Ref`. The method writes it in place.
  - `S::MatNum`: State of the pairs before the observation.
  - `mask::AbstractVector{<:Bool}`: Mask of the assets that the observation moves or resets.
  - `start`: Function that makes the first matrix from `S`. The default repeats the diagonal of `S` along each row.

# Returns

  - `A::Option{<:MatNum}`: The matrix of the squares, or `nothing` where the assets still have one history.

# Related

  - [`shared_row_squares`](@ref)
  - [`shared_row_step!`](@ref)
  - [`shared_row_reset!`](@ref)
"""
function shared_row_split!(V::Base.RefValue, S::MatNum, mask::AbstractVector{<:Bool};
                           start = A -> repeat(LinearAlgebra.diag(A), 1, size(A, 2)))
    if isnothing(V[]) && any(mask) && !all(mask)
        V[] = start(S)
    end
    return V[]
end
"""
    shared_row_step!(term, ::Nothing, S::ArrNum, stepped::AbstractVector{<:Bool}, decay::Number; kwargs...)
    shared_row_step!(term, V::Base.RefValue, S::MatNum, stepped::AbstractVector{<:Bool}, decay::Number; kwargs...)

Folds one observation into the squares of each asset over its shared observations.

The step moves the entry `[i, j]` only where asset `i` and asset `j` both step, as the state of the pairs does. The new term of the entry is the square of asset `i`. Call the method before `S` takes the observation, because the squares can start from `S`.

# Arguments

  - `term`: Function called as `term(idx)`, with `idx` the index of the assets that step. It returns the new square of each of those assets, one number for all of them, or the new product of each pair. The method calls it only where the squares have a matrix.
  - `V::Option{<:Base.RefValue}`: The squares of [`shared_row_squares`](@ref). The method writes them in place.
  - `S::ArrNum`: State of the pairs before the observation.
  - `stepped::AbstractVector{<:Bool}`: Mask of the assets that step.
  - `decay::Number`: Decay of the step.
  - `kwargs`: Passed to [`shared_row_split!`](@ref).

# Returns

  - `nothing`.

# Related

  - [`shared_row_squares`](@ref)
  - [`shared_row_split!`](@ref)
  - [`process_observation!`](@ref)
  - [`hac_step!`](@ref)
"""
function shared_row_step!(::Any, ::Nothing, ::ArrNum, ::AbstractVector{<:Bool}, ::Number;
                          kwargs...)
    return nothing
end
function shared_row_step!(term, V::Base.RefValue, S::MatNum,
                          stepped::AbstractVector{<:Bool}, decay::Number; kwargs...)
    A = shared_row_split!(V, S, stepped; kwargs...)
    if isnothing(A)
        return nothing
    end
    idx = findall(stepped)
    block = view(A, idx, idx)
    block .= decay .* block .+ term(idx)
    return nothing
end
"""
    shared_row_reset!(::Nothing, S::ArrNum, idx::AbstractVector{<:Bool})
    shared_row_reset!(V::Base.RefValue, S::MatNum, idx::AbstractVector{<:Bool})

Clears the squares over the shared observations of the assets that leave the active universe.

An asset that lists again shares no observation with any other asset, so its row and its column are zero. Call the method before the reset of `S`, because the squares can start from `S`.

# Arguments

  - `V`: The squares of [`shared_row_squares`](@ref). The method writes them in place.
  - `S`: State of the pairs before the reset.
  - `idx`: Mask of the assets to clear.

# Returns

  - `nothing`.

# Related

  - [`shared_row_squares`](@ref)
  - [`shared_row_split!`](@ref)
"""
function shared_row_reset!(::Nothing, ::ArrNum, ::AbstractVector{<:Bool})
    return nothing
end
function shared_row_reset!(V::Base.RefValue, S::MatNum, idx::AbstractVector{<:Bool})
    A = shared_row_split!(V, S, idx)
    if !isnothing(A)
        view(A, idx, :) .= zero(eltype(A))
        view(A, :, idx) .= zero(eltype(A))
    end
    return nothing
end
"""
    shared_row_scale!(::Nothing, stepped::AbstractVector{<:Bool}, r::Number)
    shared_row_scale!(V::Base.RefValue, stepped::AbstractVector{<:Bool}, r::Number)

Multiplies the squares of each pair of an asset that stepped and an asset that did not by `r`.

[`ScaleHolidayPairs`](@ref) multiplies the product of such a pair by `r`. The two squares of the pair take the same factor, so the correlation of the pair does not move.

# Arguments

  - `V`: The squares of [`shared_row_squares`](@ref). The method writes them in place.
  - `stepped`: Mask of the assets that stepped.
  - `r`: Factor of the held pairs.

# Returns

  - `nothing`.

# Related

  - [`holiday_step!`](@ref)
  - [`shared_row_squares`](@ref)
"""
function shared_row_scale!(::Nothing, ::AbstractVector{<:Bool}, ::Number)
    return nothing
end
function shared_row_scale!(V::Base.RefValue, stepped::AbstractVector{<:Bool}, r::Number)
    A = V[]
    if !isnothing(A)
        A .= ifelse.(stepped .== transpose(stepped), A, r .* A)
    end
    return nothing
end
"""
    pair_diagonal(F::Number, idx::Union{Colon, AbstractVector{<:Integer}})
    pair_diagonal(F::MatNum, idx::Union{Colon, AbstractVector{<:Integer}})

Entries of a pair quantity on the pairs of an asset with itself.

A quantity that is equal for every pair is one number, such as the factor of [`centring_pair_factor`](@ref) under [`PreCentred`](@ref), and the method returns it.

# Arguments

  - `F`: The quantity of each pair.
  - `idx`: Index of the assets to read.

# Returns

  - `f::Num_VecNum`: The entries `F[i, i]` of `idx`, or the number.

# Related

  - [`shared_row_step!`](@ref)
"""
function pair_diagonal(F::Number, ::Union{Colon, AbstractVector{<:Integer}})
    return F
end
function pair_diagonal(F::MatNum, idx::Union{Colon, AbstractVector{<:Integer}})
    return F[LinearAlgebra.diagind(F)[idx]]
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Folds one observation into the state of an exponentially weighted covariance fit.

An asset is valid when its return is finite and the active mask admits it. An active asset with a non-finite return is on a holiday. Its variance and each of its covariances keep their values, and so do their weights. An asset that leaves the active mask returns to the zero state, so its weights start again if it lists again.

# Algorithm

 1. Add one to `cache.rows`, because every row counts. Mark as `valid` each asset whose return in `X` is finite and that `amsk` admits.
 2. When `amsk` is not `nothing`, take `newly_inactive` as the assets that the mask excludes and that `cache.active` admits. Set their rows and columns of `cache.covariance`, `cache.weight`, `cache.shared` and `cache.overlap`, and their counts in `cache.obs_count`, to zero, and their entries of `cache.location` to `NaN`.
 3. Copy the mask into `cache.active`, or set every entry to `true` when the mask is `nothing`.
 4. Return `cache` when no asset is valid.
 5. Take the factor of each pair from the overlap and the counts before the observation with [`centring_pair_factor`](@ref). Take the deviations and the mask `dvalid` of the assets that give a deviation with [`centring_location!`](@ref), which also moves the location of each valid asset.
 6. Move the squares of `cache.shared` with [`shared_row_step!`](@ref) on the diagonal of the term below.
 7. Take `e` as the deviations of the assets of `dvalid`. On their block, move `cache.covariance` to `ce.decay * block + (1 - ce.decay) * (e * e') ./ F`, with `F` the block of the factors, and `cache.weight` to `ce.decay * block + (1 - ce.decay)`. Every other entry holds. An entry of `e * e'` is one product, and the block of the factors is symmetric, so the entries ``(i, j)`` and ``(j, i)`` of each state are one number, and each state stays exactly symmetric.
 8. Repair `cache.covariance` under the rule of `ce.holiday` with [`holiday_step!`](@ref), with `dvalid` as the assets that stepped.
 9. Fold the valid assets into the overlap with [`centring_overlap!`](@ref), and add one to the count of each valid asset in `cache.obs_count`.

# Arguments

  - `cache::ExpWeightedCovarianceState`: State of the fit. The method writes it in place.
  - `ce::ExpWeightedCovariance`: Exponentially weighted covariance estimator.
  - `X::VecNum`: Returns of one observation, one entry per asset.
  - `amsk::Option{<:AbstractVector{<:Bool}}`: Mask of the active assets at this observation. With `nothing` every asset is active, so a non-finite return is a holiday.

# Returns

  - `cache::ExpWeightedCovarianceState`: The state after the observation. It is the same object as the argument.

# Related

  - [`ExpWeightedCovarianceState`](@ref)
  - [`ExpWeightedCovariance`](@ref)
"""
function process_observation!(cache::ExpWeightedCovarianceState, ce::ExpWeightedCovariance,
                              X::VecNum, amsk::Option{<:AbstractVector{<:Bool}})
    # Every row counts, the rows with no valid asset too, as `size(X, 1)` counts them.
    cache.rows[] += 1
    finite_mask = isfinite.(X)
    valid = isnothing(amsk) ? finite_mask : (finite_mask .& amsk)

    if !isnothing(amsk)
        newly_inactive = .!amsk .& cache.active
        if any(newly_inactive)
            shared_row_reset!(cache.shared, cache.covariance, newly_inactive)
            cache.covariance[newly_inactive, :] .= zero(eltype(cache.covariance))
            cache.covariance[:, newly_inactive] .= zero(eltype(cache.covariance))
            cache.weight[newly_inactive, :] .= zero(eltype(cache.weight))
            cache.weight[:, newly_inactive] .= zero(eltype(cache.weight))
            cache.obs_count[newly_inactive] .= 0
            cache.location[newly_inactive] .= NaN
            centring_reset!(cache.overlap, newly_inactive)
        end
        cache.active .= amsk
    else
        cache.active .= true
    end

    if !any(valid)
        return cache
    end

    dvalid = centring_deviation_mask(ce.centring, valid, cache.obs_count)
    # Only the block of the assets that give a deviation steps, so each pair ages on its
    # common observations. The factor reads the overlap and the counts before this observation.
    idx = findall(dvalid)
    F = centring_pair_factor(cache.overlap, cache.obs_count, ce.decay, idx)
    dev, _ = centring_location!(ce.centring, cache.location, cache.obs_count, X, valid,
                                ce.decay)
    e = view(dev, idx)
    step = one(ce.decay) - ce.decay
    # The squares take the diagonal of the term, before the state that they start from moves.
    shared_row_step!(cache.shared, cache.covariance, dvalid, ce.decay) do i
        return step .* abs2.(view(dev, i)) ./ pair_diagonal(F, :)
    end
    block = view(cache.covariance, idx, idx)
    block .= ce.decay .* block .+ step .* (e * transpose(e)) ./ F
    wblock = view(cache.weight, idx, idx)
    wblock .= ce.decay .* wblock .+ step
    holiday_step!(ce.holiday, cache.covariance, cache.shared, dvalid, ce.decay)
    centring_overlap!(cache.overlap, valid, ce.decay)
    cache.obs_count[valid] .+= 1

    return cache
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Covariance method of [`exp_weighted_pass!`](@ref). Runs one forward pass of the covariance recursion over the observations of `X`, and calls `f` after each observation. A verb that needs only the last state passes `Returns(nothing)` as `f`.

# Algorithm

 1. Check `dims`, and check that `amsk` has the size of `X` when it is not `nothing`.
 2. Take `N` as the number of assets.
 3. When `state` is `nothing`, make a zero state of `N` assets in the type `T` of `X`. Its `covariance`, `weight` and `obs_count` are zero, its `shared` is [`shared_row_squares`](@ref) of `est.pair_variance`, its `active` entries are `true`, its `location` is `NaN`, its `rows` is a `Ref` of zero, and its `overlap` is [`centring_overlap`](@ref) of `est.centring`. When `state` is given, check that it holds `N` assets and take it as it is.
 4. For each observation `i`, fold the observation and its row of `amsk` into the state with [`process_observation!`](@ref), then call `f(i, cache)`.
 5. Return the state.

# Arguments

  - `f`: Function called as `f(i, cache)` after the observation `i`. Its return value is discarded.
  - `est::ExpWeightedCovariance`: Exponentially weighted covariance estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:dims])
  - `amsk::Option{<:AbstractMatrix{<:Bool}}`: Mask of the active assets, with the size of `X`. With `nothing` every asset is active.
  - `state::Option{<:ExpWeightedCovarianceState}`: State to continue. With `nothing` the pass starts from the zero state.

# Validation

  - $(val_dict[:dims])
  - If `amsk` is not `nothing`, `size(X) == size(amsk)`. A `DimensionMismatch` is thrown otherwise.
  - If `state` is not `nothing`, it holds as many assets as `X`. A `DimensionMismatch` is thrown otherwise.

# Returns

  - `cache::ExpWeightedCovarianceState`: The state after the last observation. A given `state` is the same object, written in place.

# Related

  - [`ExpWeightedCovariance`](@ref)
  - [`ExpWeightedCovarianceState`](@ref)
  - [`exp_weighted_pass!`](@ref)
"""
function exp_weighted_pass!(f, est::ExpWeightedCovariance, X::MatNum, dims::Int,
                            amsk::Option{<:AbstractMatrix{<:Bool}},
                            state::Option{<:ExpWeightedCovarianceState} = nothing)
    assert_dims(dims)
    itr, v = ifelse(isone(dims), (eachrow, (x, y) -> view(x, y, :)),
                    (eachcol, (x, y) -> view(x, :, y)))
    if !isnothing(amsk)
        @argcheck(size(X) == size(amsk),
                  DimensionMismatch("size(X) ($(size(X))) must match size(amsk) ($(size(amsk)))"))
    end
    amsk = excluding_mask(amsk)
    N = size(X, setdiff((1, 2), (dims,))[1])

    # The state takes the type of the returns, so a `Float32` panel keeps a `Float32` state.
    # The location starts as `NaN`, which marks an asset with no valid observation.
    T = eltype(X)
    cache = if isnothing(state)
        ExpWeightedCovarianceState(zeros(T, N, N), zeros(T, N, N),
                                   shared_row_squares(est.pair_variance, T),
                                   fill(convert(T, NaN), N),
                                   centring_overlap(est.centring, T, N), zeros(Int, N),
                                   trues(N), Ref(0))
    else
        @argcheck(size(state.covariance, 1) == N,
                  DimensionMismatch("the state holds $(size(state.covariance, 1)) assets, and `X` holds $N"))
        state
    end
    for (i, Xi) in enumerate(itr(X))
        ami = isnothing(amsk) ? nothing : v(amsk, i)
        cache = process_observation!(cache, est, Xi, ami)
        f(i, cache)
    end

    return cache
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Divides each entry of a block of an exponentially weighted state by the weight that its pair holds.

The weight state takes the step of `S` on a unit outer product, so `S[i, j] / W[i, j]` is the exponentially weighted mean of the product over the common observations of the pair. A pair that holds no weight has no common observation, and its entry is zero.

# Algorithm

 1. Take the block `S[idx, idx]` and the block `W[idx, idx]`.
 2. Divide each entry of the first by the entry of the second where that entry is above zero, and take zero elsewhere.

# Arguments

  - `S::MatNum`: Exponentially weighted state, seeded at zero.
  - `W::MatNum`: Weight that each pair holds in `S`.
  - `idx::AbstractVector{<:Integer}`: Index of the assets of the block.

# Returns

  - `block::MatNum`: The block of the weighted means.

# Related

  - [`restore_psd!`](@ref)
  - [`ExpWeightedCovarianceState`](@ref)
  - [`exp_weighted_moment`](@ref)
"""
function pair_weighted_block(S::MatNum, W::MatNum, idx::AbstractVector{<:Integer})
    Sb = S[idx, idx]
    Wb = view(W, idx, idx)
    return ifelse.(Wb .> zero(eltype(Wb)), Sb ./ Wb, zero(eltype(Sb)))
end
"""
    shared_row_variance(::OwnRowVariance, V::Option{<:Base.RefValue}, W::Option{<:Union{MatNum, Base.RefValue}}, idx::AbstractVector{<:Integer})
    shared_row_variance(::SharedRowVariance, V::Base.RefValue, W::MatNum, idx::AbstractVector{<:Integer})
    shared_row_variance(::SharedRowVariance, V::Base.RefValue, W::Base.RefValue, idx::AbstractVector{<:Integer})
    shared_row_variance(::SharedRowVariance, ::Nothing, W::Option{<:Union{MatNum, Base.RefValue}}, idx::AbstractVector{<:Integer})

The variances that normalise each pair of a block, under the rule of the estimator that reads the state.

A state of [`SharedRowVariance`](@ref) holds all that [`OwnRowVariance`](@ref) reads, so that rule reads either state. A state of `OwnRowVariance` holds no square of a shared observation, so `SharedRowVariance` refuses it.

# Arguments

  - `rule`: Rule of the estimator.
  - `V`: The squares of [`shared_row_squares`](@ref).
  - `W`: The weight of each entry of the squares. It is the weight of each pair where every term has a weight of one. An available-case fit takes the divisor of each pair, from [`coverage_pair_covariance`](@ref). A HAC moment takes the `Ref` of the field `shared_weight` of [`HacState`](@ref).
  - `idx`: Index of the assets of the block.

# Validation

  - Under [`SharedRowVariance`](@ref), `V` is not `nothing`. An `ArgumentError` is thrown otherwise.

# Returns

  - `D::Option{<:MatNum}`: The variances, with the entry `[i, j]` for asset `i` over the observations that it shares with asset `j`. It is `nothing` under [`OwnRowVariance`](@ref), and where `V` holds no matrix.

# Related

  - [`pair_covariance`](@ref)
  - [`coverage_pair_covariance`](@ref)
  - [`pair_weighted_correlation`](@ref)
  - [`pair_weighted_block`](@ref)
"""
function shared_row_variance(::OwnRowVariance, ::Option{<:Base.RefValue},
                             ::Option{<:Union{MatNum, Base.RefValue}},
                             ::AbstractVector{<:Integer})
    return nothing
end
function shared_row_variance(::SharedRowVariance, ::Nothing,
                             ::Option{<:Union{MatNum, Base.RefValue}},
                             ::AbstractVector{<:Integer})
    return throw(ArgumentError("the state holds no squares over the shared observations, because an estimator with `pair_variance = OwnRowVariance()` made it. Read it with that rule, or fold the observations again with `pair_variance = SharedRowVariance()`."))
end
function shared_row_variance(::SharedRowVariance, V::Base.RefValue, W::MatNum,
                             idx::AbstractVector{<:Integer})
    A = V[]
    return isnothing(A) ? nothing : pair_weighted_block(A, W, idx)
end
function shared_row_variance(rule::SharedRowVariance, V::Base.RefValue, W::Base.RefValue,
                             idx::AbstractVector{<:Integer})
    B = W[]
    return isnothing(B) ? nothing : shared_row_variance(rule, V, B, idx)
end
"""
    pair_covariance(C::MatNum, ::Nothing)
    pair_covariance(C::MatNum, D::MatNum)

The covariance block of a set of assets, with each pair normalised by the variances of its shared observations.

The method makes no repair. The matrix need not be positive semidefinite, and [`restore_psd!`](@ref) restores it.

# Mathematical definition

```math
\\begin{align}
\\Sigma_{ii} &= C_{ii}\\,, \\\\
\\Sigma_{ij} &= C_{ij} \\sqrt{\\frac{C_{ii}}{D_{ij}}} \\sqrt{\\frac{C_{jj}}{D_{ji}}}\\,, \\quad i \\neq j\\,.
\\end{align}
```

Where:

  - ``\\Sigma``: The covariance block.
  - ``C_{ij}``: Weighted mean of the product of the pair over its shared observations.
  - ``D_{ij}``: Variance of asset ``i`` over the observations that it shares with asset ``j``.

An entry off the diagonal is clamped to ``\\sqrt{C_{ii} C_{jj}}`` in size. It is zero where ``D_{ij}`` or ``D_{ji}`` is not above zero, because the shared observations then give no correlation. Where two assets have the same observations, ``D_{ij} = C_{ii}`` and ``\\Sigma_{ij} = C_{ij}``.

# Arguments

  - `C`: Block of the weighted means, from [`pair_weighted_block`](@ref).
  - `D`: Variances of [`shared_row_variance`](@ref), or `nothing`.

# Returns

  - `sigma::MatNum`: The covariance block. It is `C` itself where `D` is `nothing`.

# Related

  - [`shared_row_variance`](@ref)
  - [`SharedRowVariance`](@ref)
  - [`pair_weighted_correlation`](@ref)
"""
function pair_covariance(C::MatNum, ::Nothing)
    return C
end
function pair_covariance(C::MatNum, D::MatNum)
    T = eltype(C)
    d = LinearAlgebra.diag(C)
    v = max.(d, zero(T))
    R = ifelse.(D .> zero(T), sqrt.(max.(v ./ D, zero(T))), zero(T))
    b = sqrt.(v) .* transpose(sqrt.(v))
    sigma = clamp.(C .* (R .* transpose(R)), .-b, b)
    sigma[LinearAlgebra.diagind(sigma)] = d
    return sigma
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Restores a positive semidefinite matrix from a block whose pairs are each divided by their own weight, and keeps its diagonal.

Where every asset has the same valid observations, the division by the weight is a congruence of a sum of outer products, and the block is positive semidefinite. After a holiday it need not be, whatever the weights are: a weight that saturates at one does not show which observations its pair read. So the method tests the block itself. A correlation with a Cholesky factor is positive definite to working precision, and the block is returned unchanged with no eigen decomposition. Otherwise, where the correlation has an eigenvalue below `-n eps` times the largest, the method clips the negative eigenvalues to zero, which is the nearest positive semidefinite matrix in the Frobenius norm, and restores the unit diagonal and the variances. A smaller negative eigenvalue is round-off, and the block is returned unchanged.

The Cholesky tests run first because each costs a fraction of the decomposition. A singular positive semidefinite correlation has no plain factor. Fewer common observations than assets give one, and so do two equal assets. The second test thus factorises the correlation with its unit diagonal shifted by `n eps`, the threshold of the eigenvalue test. A correlation with that factor has no eigenvalue below `-n eps`. Its largest eigenvalue is at least one, and the eigenvalue test keeps it too.

The backward error of the factor is about `n^2 eps`. Each test thus accepts a correlation whose smallest eigenvalue is slightly below `-n eps` times the largest. Such an eigenvalue is round-off, and the block is kept as it is.

# Algorithm

 1. Take `s` as the root of the diagonal of `sigma`, floored at zero, and `pos` as the assets whose `s` is above zero. Return `sigma` when `pos` is empty.
 2. Take the correlation `R = sigma[pos, pos] ./ (s * s')`. Return `sigma` when `R` has a Cholesky factor, or when `R + n eps I` has one, with `n = length(pos)`.
 3. Take the eigen decomposition of `R`. Return `sigma` when the smallest eigenvalue is at least `-length(pos) * eps` times the largest magnitude.
 4. Rebuild `R` with its eigenvalues floored at zero, divide it by the root of its diagonal on both sides, clamp it to `[-1, 1]`, symmetrise it and set its diagonal to one.
 5. Write `R .* (s * s')` into `sigma[pos, pos]`, and return `sigma`.

# Arguments

  - `sigma::MatNum`: Block to repair, a covariance or a correlation. It is written in place.

# Returns

  - `sigma::MatNum`: The repaired block. It is the same object as the argument.

# Related

  - [`pair_weighted_block`](@ref)
  - [`exp_weighted_moment`](@ref)
  - [`ExpWeightedCovariance`](@ref)
"""
function restore_psd!(sigma::MatNum)
    T = eltype(sigma)
    s = sqrt.(max.(LinearAlgebra.diag(sigma), zero(T)))
    pos = findall(>(zero(T)), s)
    if isempty(pos)
        return sigma
    end
    sp = s[pos]
    R = sigma[pos, pos] ./ (sp .* transpose(sp))
    # A Cholesky factor costs a fraction of the decomposition, and a correlation that has one is
    # positive definite to working precision, so the test below would keep it (#1612).
    if LinearAlgebra.issuccess(LinearAlgebra.cholesky(LinearAlgebra.Symmetric(R);
                                                      check = false))
        return sigma
    end
    # A singular positive semidefinite correlation, of fewer common observations than assets
    # or of two equal assets, fails the plain factor on a zero pivot. The shift of its unit
    # diagonal by the threshold of the test below factorises it, so the read skips the
    # decomposition. The shift is a multiple of the spacing of the diagonal, so its removal
    # restores `R` exactly.
    shift = length(pos) * eps(T)
    di = LinearAlgebra.diagind(R)
    view(R, di) .+= shift
    if LinearAlgebra.issuccess(LinearAlgebra.cholesky(LinearAlgebra.Symmetric(R);
                                                      check = false))
        return sigma
    end
    view(R, di) .-= shift
    vals, vecs = LinearAlgebra.eigen(LinearAlgebra.Symmetric(R))
    if vals[1] >= -length(pos) * eps(T) * maximum(abs, vals)
        return sigma
    end
    R = vecs * LinearAlgebra.Diagonal(max.(vals, zero(T))) * transpose(vecs)
    d = inv.(sqrt.(LinearAlgebra.diag(R)))
    R .= clamp.(R .* (d .* transpose(d)), -one(T), one(T))
    R .= (R .+ transpose(R)) ./ 2
    R[LinearAlgebra.diagind(R)] .= one(T)
    sigma[pos, pos] = R .* (sp .* transpose(sp))
    return sigma
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Rescales a regime-adjusted covariance matrix to a unit diagonal.

An asset that the covariance blanks has a `NaN` variance, so its row, its column and its
diagonal entry stay `NaN`. An asset with a zero variance, a constant return, gets the same `NaN`
row: its correlation with every asset, itself included, is `0 / 0`. `Statistics.cor` writes one
on that diagonal entry, and the library writes `NaN`, see [`cov2cor_nan!`](@ref). A finite entry
outside `[-1, 1]` is round-off, and the function clamps it.

# Arguments

  - `sigma::MatNum`: Regime-adjusted covariance matrix.

# Returns

  - `rho::MatNum`: The correlation matrix of `sigma`.

# Related

  - [`regime_adjusted_covariance`](@ref)
  - [`RegimeAdjustedExpWeightedCovariance`](@ref)
  - [`cov2cor_nan!`](@ref)
"""
function regime_adjusted_correlation(sigma::MatNum)
    T = eltype(sigma)
    d = LinearAlgebra.diag(sigma)
    inv_vol = inv.(sqrt.(d))
    rho = clamp.(sigma .* (inv_vol .* transpose(inv_vol)), -one(T), one(T))
    rho[LinearAlgebra.diagind(rho)] .= ifelse.(isfinite.(d) .& .!iszero.(d), one(T), d ./ d)

    return rho
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Covariance method of [`exp_weighted_moment`](@ref). Reads the exponentially weighted covariance out of a state.

The method reads the state and does not write it, so a forward pass can call it after every observation. The struct docstring of [`ExpWeightedCovariance`](@ref) states the estimate that it computes.

# Algorithm

 1. Fill `sigma` with `NaN`, and take `ready` as the assets that `cache.active` admits and that [`centring_ready`](@ref) finds ready at `est.min_obs`.
 2. On the block of the ready assets, divide each entry of `cache.covariance` by its entry of `cache.weight` with [`pair_weighted_block`](@ref). The update keeps both states exactly symmetric, see [`process_observation!`](@ref), so the block is exactly symmetric and the read does not symmetrise it.
 3. Take the variances of the shared observations of each pair with [`shared_row_variance`](@ref), and normalise the pairs by them with [`pair_covariance`](@ref).
 4. Where `repair` is `true`, restore a positive semidefinite block with [`restore_psd!`](@ref). The repair keeps the diagonal.
 5. Write the block into `sigma`.

# Arguments

  - `cache::ExpWeightedCovarianceState`: State to read.
  - `est::ExpWeightedCovariance`: Exponentially weighted covariance estimator.
  - `repair::Bool`: Whether to restore a positive semidefinite matrix. A caller that reads the diagonal alone passes `false`.

# Returns

  - `sigma::MatNum`: Covariance matrix. The row and the column of an asset that is inactive, or that has fewer valid observations than the warm-up of `est.min_obs`, are `NaN`.

# Related

  - [`ExpWeightedCovarianceState`](@ref)
  - [`ExpWeightedCovariance`](@ref)
  - [`exp_weighted_moment`](@ref)
"""
function exp_weighted_moment(cache::ExpWeightedCovarianceState, est::ExpWeightedCovariance;
                             repair::Bool = true)
    T = eltype(cache.covariance)
    N = size(cache.covariance, 1)
    sigma = fill(T(NaN), N, N)
    ready = cache.active .&
            centring_ready.(Ref(est.centring), cache.obs_count, warmup_count(est))
    if any(ready)
        idx = findall(ready)
        block = pair_covariance(pair_weighted_block(cache.covariance, cache.weight, idx),
                                shared_row_variance(est.pair_variance, cache.shared,
                                                    cache.weight, idx))
        if repair
            restore_psd!(block)
        end
        sigma[idx, idx] = block
    end

    return sigma
end
"""
    Statistics.cov(
        ce::ExpWeightedCovariance,
        X::MatNum;
        dims::Int = 1,
        amsk::Option{<:AbstractMatrix{<:Bool}} = nothing,
        kwargs...
    ) -> MatNum

Compute the exponentially weighted covariance matrix.

The struct docstring of [`ExpWeightedCovariance`](@ref) states the estimate.

# Algorithm

 1. Run one forward pass over the observations of `X` from the zero state with [`exp_weighted_pass!`](@ref), giving the state `cache`.
 2. Read `sigma` out of `cache` with [`exp_weighted_moment`](@ref).

# Arguments

  - `ce`: Exponentially weighted covariance estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:dims])
  - `amsk`: Optional boolean matrix with the size of `X`. An asset whose entry is `false` is inactive at that observation. Its row and column return to the zero state, and its answer is `NaN` while it stays inactive. With `nothing` every asset is active, so a non-finite return is a holiday, and every entry of that asset keeps its value.
  - $(arg_dict[:ignkwargs])

# Validation

  - $(val_dict[:dims])
  - If `amsk` is not `nothing`, `size(X) == size(amsk)`. A `DimensionMismatch` is thrown otherwise.

# Returns

  - `sigma::MatNum`: Covariance matrix of size `assets × assets`. The row and the column of an asset are `NaN` when the asset has fewer than `ce.min_obs` valid observations, or when `amsk` excludes it at the last observation.

# Examples

```jldoctest
julia> X = [0.01 -0.02; -0.015 0.03; 0.02 -0.01; -0.005 0.012];

julia> ce = ExpWeightedCovariance(; decay = 0.9, min_obs = 2);

julia> size(cov(ce, X))
(2, 2)
```

# Related

  - [`ExpWeightedCovariance`](@ref)
  - [`ExpWeightedCovarianceState`](@ref)
  - [`Statistics.cor(ce::ExpWeightedCovariance, X::MatNum; dims::Int = 1, amsk::Option{<:AbstractMatrix{<:Bool}} = nothing, kwargs...)`](@ref)
"""
function Statistics.cov(ce::ExpWeightedCovariance, X::MatNum; dims::Int = 1,
                        amsk::Option{<:AbstractMatrix{<:Bool}} = nothing, kwargs...)
    cache = exp_weighted_pass!(Returns(nothing), ce, X, dims, amsk)
    return exp_weighted_moment(cache, ce)
end
"""
    gap_fill_value(ce::ExpWeightedCovariance) -> Float64

Answer `NaN`, so a gapped sample reaches the recursion with its gaps intact.

The recursion moves only the entries of the assets that are valid at an observation. A finite fill value would make a gapped asset valid, and the recursion would then move entries that a gap keeps. So the consumer passes the sample as it is, together with the active mask that explains each gap.

# Arguments

  - $(arg_dict[:ce])

# Returns

  - `fv::Float64`: `NaN`.

# Related

  - [`ExpWeightedCovariance`](@ref)
  - [`gap_fill_value`](@ref)
  - [`Statistics.cov(ce::ExpWeightedCovariance, X::MatNum; dims::Int = 1, amsk::Option{<:AbstractMatrix{<:Bool}} = nothing, kwargs...)`](@ref)
"""
function gap_fill_value(::ExpWeightedCovariance)
    return NaN
end
function reads_active_mask(::Union{ExpWeightedVariance, ExpWeightedCovariance})
    return true
end
function series_folds(ce::ExpWeightedCovariance)
    return isnothing(ce.cache)
end
"""
    Statistics.cor(
        ce::ExpWeightedCovariance,
        X::MatNum;
        dims::Int = 1,
        amsk::Option{<:AbstractMatrix{<:Bool}} = nothing,
        kwargs...
    ) -> MatNum

Compute the exponentially weighted correlation matrix.

This is the covariance of the same call, rescaled to a unit diagonal. That covariance normalises each pair by the rule of `ce.pair_variance`. It then restores a positive semidefinite matrix where the assets do not share one history, as the struct docstring of [`ExpWeightedCovariance`](@ref) states. The correlation is thus the correlation of the repaired covariance, and not the correlation of the internal state. The state need not be positive semidefinite after a holiday.

# Mathematical definition

```math
\\begin{align}
\\rho_{ij} &= \\max\\left(-1,\\, \\min\\left(1,\\, \\frac{\\Sigma_{ij}}{\\sqrt{\\Sigma_{ii} \\Sigma_{jj}}}\\right)\\right)\\,, \\quad i \\neq j\\,, \\\\
\\rho_{ii} &= 1\\,.
\\end{align}
```

Where:

  - ``\\rho_{ij}``: Entry of the correlation matrix.
  - ``\\Sigma_{ij}``: Entry of the covariance of the same call: the estimate ``\\hat{\\Sigma}_{ij}`` of the struct docstring, after the repair of [`restore_psd!`](@ref).

The repaired covariance is positive semidefinite, so every ratio lies in ``[-1, 1]`` up to round-off, and the clamp bounds what the repair leaves. A blanked asset has `NaN` in its row, in its column and on the diagonal.

# Arguments

  - `ce`: Exponentially weighted covariance estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:dims])
  - `amsk`: Optional boolean matrix with the same size as `X`.
  - $(arg_dict[:ignkwargs])

# Validation

  - The checks of the covariance of the same call.

# Returns

  - `rho::MatNum`: Correlation matrix of size `assets × assets`. The row and the column of an asset that is not ready are `NaN`, and so is its diagonal entry.

# Related

  - [`ExpWeightedCovariance`](@ref)
  - [`Statistics.cov(ce::ExpWeightedCovariance, X::MatNum; dims::Int = 1, amsk::Option{<:AbstractMatrix{<:Bool}} = nothing, kwargs...)`](@ref)
  - [`regime_adjusted_correlation`](@ref): the shared rescale, which keeps a blanked asset `NaN` on the diagonal.
"""
function Statistics.cor(ce::ExpWeightedCovariance, X::MatNum; dims::Int = 1,
                        amsk::Option{<:AbstractMatrix{<:Bool}} = nothing, kwargs...)
    return regime_adjusted_correlation(cov(ce, X; dims = dims, amsk = amsk, kwargs...))
end
"""
    variance_series(
        ce::ExpWeightedCovariance,
        X::MatNum;
        dims::Int = 1,
        amsk::Option{<:AbstractMatrix{<:Bool}} = nothing,
        kwargs...
    ) -> Matrix{<:Number}

Compute the point-in-time exponentially weighted variance series.

Row `t` holds the diagonal of what `cov` returns for the first `t` observations of `X`, so no row reads an observation after its own. The recursion folds one observation at a time, so this method replaces the expanding-window fallback with one forward pass that reads the state after each observation.

The fallback cannot serve this estimator. It slices `X` once per row and passes every keyword as it is, so a mask of the whole window meets a window of `t` observations, and the size check refuses the call.

# Algorithm

 1. Check `dims`, and allocate `val` with one row per observation and one column per asset.
 2. Run one forward pass over `X` with [`exp_weighted_pass!`](@ref) under [`OwnRowVariance`](@ref), because the diagonal is the same under each rule of the pairs. After the observation `i`, write the diagonal of [`exp_weighted_moment`](@ref) of the state into row `i` of `val`, with `repair = false`, because the repair keeps the diagonal.
 3. Return `val`, transposed when `dims == 2`.

# Arguments

  - `ce`: Exponentially weighted covariance estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:dims])
  - `amsk`: Optional boolean matrix with the same size as `X`.
  - $(arg_dict[:ignkwargs])

# Validation

  - $(val_dict[:dims])
  - If `amsk` is not `nothing`, `size(X) == size(amsk)`. A `DimensionMismatch` is thrown otherwise.

# Returns

  - `val::Matrix{<:Number}`: Variance series, shaped as `(T, N)` if `dims == 1` or `(N, T)` if
    `dims == 2`. An asset is `NaN` at row `t` when it has fewer than `ce.min_obs` valid observations up to `t`, or when `amsk` excludes it at `t`.

# Related

  - [`ExpWeightedCovariance`](@ref)
  - [`exp_weighted_moment(cache::ExpWeightedCovarianceState, est::ExpWeightedCovariance)`](@ref)
  - [`variance_series(ce::AbstractCovarianceEstimator, X::MatNum; dims::Int = 1, kwargs...)`](@ref)
"""
function variance_series(ce::ExpWeightedCovariance, X::MatNum; dims::Int = 1,
                         amsk::Option{<:AbstractMatrix{<:Bool}} = nothing, kwargs...)
    assert_dims(dims)
    val = Matrix{eltype(X)}(undef, size(X, dims), size(X, setdiff((1, 2), (dims,))[1]))
    # The diagonal reads no rule of the pairs, so the pass takes the one that holds no squares.
    own = rebuild_struct(ce, (; pair_variance = OwnRowVariance(), cache = nothing))
    exp_weighted_pass!(own, X, dims, amsk) do i, cache
        val[i, :] = LinearAlgebra.diag(exp_weighted_moment(cache, own; repair = false))
        return nothing
    end

    return isone(dims) ? val : permutedims(val)
end
"""
    Statistics.cov(
        ce::ExpWeightedCovariance,
        X::MatNum,
        pnl::Option{<:AssetPanel};
        dims::Int = 1,
        kwargs...
    ) -> MatNum

Compute the exponentially weighted covariance from a window of an Asset Panel.

This estimator reads an active mask, so it replaces the reduce-and-expand root of the verb and reads the active mask of the panel itself. The answer covers the whole universe, not only the Coverage Universe. A young asset that lists inside the window gets an estimate from the observations it has, and it is `NaN` only while its count stays below `ce.min_obs`.

# Arguments

  - `ce`: Exponentially weighted covariance estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:dims])
  - $(arg_dict[:ignkwargs])

# Validation

  - $(val_dict[:dims])
  - If `pnl` is not `nothing`, its active mask has the size of `X` after the orientation that `dims` sets. A `DimensionMismatch` is thrown otherwise.

# Returns

  - `sigma::MatNum`: Covariance matrix of size `assets × assets`.

# Related

  - [`ExpWeightedCovariance`](@ref)
  - [`active_mask_moment`](@ref)
  - [`Statistics.cov(ce::AbstractCovarianceEstimator, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)`](@ref)
"""
function Statistics.cov(ce::ExpWeightedCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                        dims::Int = 1, kwargs...)
    return active_mask_moment(Statistics.cov, ce, X, pnl; dims = dims, kwargs...)
end
"""
    Statistics.cor(
        ce::ExpWeightedCovariance,
        X::MatNum,
        pnl::Option{<:AssetPanel};
        dims::Int = 1,
        kwargs...
    ) -> MatNum

Compute the exponentially weighted correlation from a window of an Asset Panel.

This is the covariance of the same call, rescaled to a unit diagonal, and it reads the active mask of the panel in the same way.

# Arguments

  - `ce`: Exponentially weighted covariance estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:dims])
  - $(arg_dict[:ignkwargs])

# Validation

  - $(val_dict[:dims])
  - If `pnl` is not `nothing`, its active mask has the size of `X` after the orientation that `dims` sets. A `DimensionMismatch` is thrown otherwise.

# Returns

  - `rho::MatNum`: Correlation matrix of size `assets × assets`.

# Related

  - [`ExpWeightedCovariance`](@ref)
  - [`Statistics.cov(ce::ExpWeightedCovariance, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)`](@ref)
"""
function Statistics.cor(ce::ExpWeightedCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                        dims::Int = 1, kwargs...)
    return active_mask_moment(Statistics.cor, ce, X, pnl; dims = dims, kwargs...)
end
"""
    Statistics.var(
        ce::ExpWeightedCovariance,
        X::MatNum,
        pnl::Option{<:AssetPanel};
        dims::Int = 1,
        kwargs...
    ) -> MatNum

Compute the marginal exponentially weighted variance from a window of an Asset Panel.

This is the diagonal of the covariance of the same call, and it reads the active mask of the panel in the same way.

# Arguments

  - `ce`: Exponentially weighted covariance estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:dims])
  - $(arg_dict[:ignkwargs])

# Validation

  - $(val_dict[:dims])
  - If `pnl` is not `nothing`, its active mask has the size of `X` after the orientation that `dims` sets. A `DimensionMismatch` is thrown otherwise.

# Returns

  - `var::MatNum`: Marginal variance, as a row where `dims` is `1` and as a column otherwise.

# Related

  - [`ExpWeightedCovariance`](@ref)
  - [`Statistics.cov(ce::ExpWeightedCovariance, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)`](@ref)
"""
function Statistics.var(ce::ExpWeightedCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                        dims::Int = 1, kwargs...)
    return active_mask_moment(Statistics.var, ce, X, pnl; dims = dims, kwargs...)
end
"""
    Statistics.std(
        ce::ExpWeightedCovariance,
        X::MatNum,
        pnl::Option{<:AssetPanel};
        dims::Int = 1,
        kwargs...
    ) -> MatNum

Compute the marginal exponentially weighted volatility from a window of an Asset Panel.

This is the square root of the diagonal of the covariance of the same call, and it reads the active mask of the panel in the same way.

# Arguments

  - `ce`: Exponentially weighted covariance estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:dims])
  - $(arg_dict[:ignkwargs])

# Validation

  - $(val_dict[:dims])
  - If `pnl` is not `nothing`, its active mask has the size of `X` after the orientation that `dims` sets. A `DimensionMismatch` is thrown otherwise.

# Returns

  - `std::MatNum`: Marginal volatility, as a row where `dims` is `1` and as a column otherwise.

# Related

  - [`ExpWeightedCovariance`](@ref)
  - [`Statistics.var(ce::ExpWeightedCovariance, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)`](@ref)
"""
function Statistics.std(ce::ExpWeightedCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                        dims::Int = 1, kwargs...)
    return active_mask_moment(Statistics.std, ce, X, pnl; dims = dims, kwargs...)
end
"""
    variance_series(
        ce::ExpWeightedCovariance,
        X::MatNum,
        pnl::Option{<:AssetPanel};
        dims::Int = 1,
        kwargs...
    ) -> Matrix{<:Number}

Compute the point-in-time exponentially weighted variance series from a window of an Asset Panel.

This is the diagonal of the covariance of the same call, read after each observation, and it reads the active mask of the panel in the same way. A Descriptor that holds this estimator thus keeps a number for a young asset. The reduce-and-expand root would reduce every window and answer `NaN` for it.

# Arguments

  - `ce`: Exponentially weighted covariance estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:dims])
  - $(arg_dict[:ignkwargs])

# Validation

  - $(val_dict[:dims])
  - If `pnl` is not `nothing`, its active mask has the size of `X` after the orientation that `dims` sets. A `DimensionMismatch` is thrown otherwise.

# Returns

  - `val::Matrix{<:Number}`: Variance series on the full asset universe, shaped as `(T, N)` if
    `dims == 1` or `(N, T)` if `dims == 2`.

# Related

  - [`ExpWeightedCovariance`](@ref)
  - [`variance_series(ce::ExpWeightedCovariance, X::MatNum; dims::Int = 1, amsk::Option{<:AbstractMatrix{<:Bool}} = nothing, kwargs...)`](@ref)
  - [`variance_series(ce::AbstractCovarianceEstimator, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)`](@ref)
"""
function variance_series(ce::ExpWeightedCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                         dims::Int = 1, kwargs...)
    return active_mask_moment(variance_series, ce, X, pnl; dims = dims, kwargs...)
end
"""
    partial_fit!(
        ce::ExpWeightedCovariance,
        X::MatNum;
        dims::Int = 1,
        amsk::Option{<:AbstractMatrix{<:Bool}} = nothing,
        kwargs...
    ) -> ExpWeightedCovariance

Fold a block of observations into the state that the estimator holds.

The estimator keeps the state in its `cache` field, so a second call continues the recursion and does not restart it. A partial-fit state is the one Result that an estimator can hold.

# Algorithm

 1. Run one forward pass over `X` with [`exp_weighted_pass!`](@ref), from `ce.cache` or from the zero state when `ce.cache` is `nothing`, giving `cache`.
 2. Return a copy of `ce` whose `cache` field is `cache`.

# Arguments

  - `ce`: Exponentially weighted covariance estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:dims])
  - `amsk`: Optional boolean matrix with the same size as `X`.
  - $(arg_dict[:ignkwargs])

# Validation

  - $(val_dict[:dims])
  - If `amsk` is not `nothing`, `size(X) == size(amsk)`. A `DimensionMismatch` is thrown otherwise.
  - If `ce.cache` is not `nothing`, it holds as many assets as `X`. A `DimensionMismatch` is thrown otherwise.

# Returns

  - `ce::ExpWeightedCovariance`: A new estimator whose `cache` holds the state after the block. When `ce.cache` was a state, the pass wrote that state in place, so the two estimators share it.

# Related

  - [`ExpWeightedCovariance`](@ref)
  - [`ExpWeightedCovarianceState`](@ref)
  - [`Statistics.cov(ce::ExpWeightedCovariance; kwargs...)`](@ref)
"""
function partial_fit!(ce::ExpWeightedCovariance{<:Any, <:Any, <:Any, <:Any, <:Any,
                                                <:Option{<:ExpWeightedCovarianceState}},
                      X::MatNum; dims::Int = 1,
                      amsk::Option{<:AbstractMatrix{<:Bool}} = nothing, kwargs...)
    cache = exp_weighted_pass!(Returns(nothing), ce, X, dims, amsk, ce.cache)
    return cache === ce.cache ? ce : rebuild_struct(ce, (; cache = cache))
end
"""
    partial_fit!(
        ce::ExpWeightedCovariance,
        x::VecNum;
        amsk::Option{<:AbstractVector{<:Bool}} = nothing,
        kwargs...
    ) -> ExpWeightedCovariance

Fold one observation into the state that the estimator holds.

The entries of `x` are the assets of one observation, which is one row of the matrix method. A caller that receives the observations one by one has this shape. The method folds `x` as a matrix of one row.

# Arguments

  - `ce`: Exponentially weighted covariance estimator.
  - `x::VecNum`: One observation, with one entry per asset.
  - `amsk`: Optional boolean vector with the same length as `x`.
  - $(arg_dict[:ignkwargs])

# Validation

  - If `amsk` is not `nothing`, `length(x) == length(amsk)`.
  - If `ce.cache` is not `nothing`, it holds as many assets as `x`.

# Returns

  - `ce::ExpWeightedCovariance`: A new estimator whose `cache` holds the state after the observation.

# Examples

```jldoctest
julia> X = [0.01 -0.02; -0.015 0.03; 0.02 -0.01; -0.005 0.012];

julia> ce = ExpWeightedCovariance(; decay = 0.9, min_obs = 2);

julia> one_at_a_time = foldl((c, i) -> partial_fit!(c, view(X, i, :)), axes(X, 1); init = ce);

julia> isequal(cov(one_at_a_time), cov(ce, X))
true
```

# Related

  - [`partial_fit!(ce::ExpWeightedCovariance, X::MatNum; dims::Int = 1, amsk::Option{<:AbstractMatrix{<:Bool}} = nothing, kwargs...)`](@ref)
  - [`ExpWeightedCovariance`](@ref)
"""
function partial_fit!(ce::ExpWeightedCovariance{<:Any, <:Any, <:Any, <:Any, <:Any,
                                                <:Option{<:ExpWeightedCovarianceState}},
                      x::VecNum; amsk::Option{<:AbstractVector{<:Bool}} = nothing,
                      kwargs...)
    return partial_fit!(ce, permutedims(x); dims = 1, amsk = if isnothing(amsk)
                            nothing
                        else
                            permutedims(amsk)
                        end)
end
"""
    Statistics.cov(ce::ExpWeightedCovariance, state::ExpWeightedCovarianceState; kwargs...) -> MatNum

Read the exponentially weighted covariance out of a state that the caller holds.

# Arguments

  - `ce`: Exponentially weighted covariance estimator.
  - `state::ExpWeightedCovarianceState`: The state to read.
  - $(arg_dict[:ignkwargs])

# Returns

  - `sigma::MatNum`: Covariance matrix.

# Related

  - [`ExpWeightedCovarianceState`](@ref)
  - [`exp_weighted_moment`](@ref)
"""
function Statistics.cov(ce::ExpWeightedCovariance, state::ExpWeightedCovarianceState;
                        kwargs...)
    return exp_weighted_moment(state, ce)
end
"""
    Statistics.cov(ce::ExpWeightedCovariance; kwargs...) -> MatNum

Read the exponentially weighted covariance out of the state that the estimator holds.

The one-argument form reads the result of an incremental fit. [`partial_fit!`](@ref) leaves the state in the `cache` field, and this verb turns the state into the estimate. An estimator that has seen no observation has no state, so the call throws and does not answer zero.

# Arguments

  - `ce`: Exponentially weighted covariance estimator that holds a state.
  - $(arg_dict[:ignkwargs])

# Validation

  - `ce.cache` is not `nothing`. An `ArgumentError` is thrown otherwise.

# Returns

  - `sigma::MatNum`: Covariance matrix of size `assets × assets`.

# Examples

```jldoctest
julia> X = [0.01 -0.02; -0.015 0.03; 0.02 -0.01; -0.005 0.012];

julia> ce = partial_fit!(ExpWeightedCovariance(; decay = 0.9, min_obs = 2), X);

julia> size(cov(ce))
(2, 2)

julia> cov(ExpWeightedCovariance())
ERROR: ArgumentError: `ce` holds no partial-fit state, so there is nothing to read. Call `partial_fit!(ce, X)` first, or `cov(ce, X)` for a fit over a whole sample.
[...]
```

# Related

  - [`partial_fit!(ce::ExpWeightedCovariance, X::MatNum; dims::Int = 1, amsk::Option{<:AbstractMatrix{<:Bool}} = nothing, kwargs...)`](@ref)
  - [`Statistics.cov(ce::ExpWeightedCovariance, state::ExpWeightedCovarianceState; kwargs...)`](@ref)
"""
function Statistics.cov(ce::ExpWeightedCovariance; kwargs...)
    state = ce.cache
    @argcheck(!isnothing(state),
              ArgumentError("`ce` holds no partial-fit state, so there is nothing to read. Call `partial_fit!(ce, X)` first, or `cov(ce, X)` for a fit over a whole sample."))
    return cov(ce, state)
end
"""
    Statistics.cor(ce::ExpWeightedCovariance, state::ExpWeightedCovarianceState; kwargs...) -> MatNum

Read the exponentially weighted correlation out of a state that the caller holds.

# Arguments

  - `ce`: Exponentially weighted covariance estimator.
  - `state::ExpWeightedCovarianceState`: The state to read.
  - $(arg_dict[:ignkwargs])

# Returns

  - `rho::MatNum`: Correlation matrix.

# Related

  - [`ExpWeightedCovarianceState`](@ref)
  - [`Statistics.cov(ce::ExpWeightedCovariance, state::ExpWeightedCovarianceState; kwargs...)`](@ref)
"""
function Statistics.cor(ce::ExpWeightedCovariance, state::ExpWeightedCovarianceState;
                        kwargs...)
    return regime_adjusted_correlation(cov(ce, state; kwargs...))
end
"""
    Statistics.cor(ce::ExpWeightedCovariance; kwargs...) -> MatNum

Read the exponentially weighted correlation out of the state that the estimator holds.

# Arguments

  - `ce`: Exponentially weighted covariance estimator that holds a state.
  - $(arg_dict[:ignkwargs])

# Validation

  - `ce.cache` is not `nothing`. An `ArgumentError` is thrown otherwise.

# Returns

  - `rho::MatNum`: Correlation matrix of size `assets × assets`.

# Related

  - [`Statistics.cov(ce::ExpWeightedCovariance; kwargs...)`](@ref)
  - [`ExpWeightedCovarianceState`](@ref)
"""
function Statistics.cor(ce::ExpWeightedCovariance; kwargs...)
    return regime_adjusted_correlation(cov(ce; kwargs...))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Refuses to merge two [`ExpWeightedCovarianceState`](@ref).

The fold ``S = \\lambda^{n_b} S_a + S_b`` is exact only under [`PreCentred`](@ref) over a second block in which every asset is valid at every observation. Under [`EstimatedCentring`](@ref) a block reads the location and the overlap that the first block carries. A holiday makes the decay of an entry depend on the common valid observations of its two assets, and a reset discards the first block for its asset. The state records neither the holidays nor the resets, so a merge cannot tell the cases apart. Fold the second block into the first with `partial_fit!`.

# Arguments

  - `a`: State of the first block.
  - `b`: State of the second block.

# Validation

  - The method throws an `ArgumentError` for every pair.

# Related

  - [`ExpWeightedCovarianceState`](@ref)
  - [`merge_states`](@ref)
  - [`assert_mergeable_states`](@ref)
"""
function merge_states(a::ExpWeightedCovarianceState, b::ExpWeightedCovarianceState)
    assert_mergeable_states(a, b)
    return throw(ArgumentError("an `ExpWeightedCovarianceState` pair does not merge, because the state does not record whether an asset reset inside the second block. A reset zeroes the count that the fold would read, so the two histories are indistinguishable. Fold the second block into the first with `partial_fit!` instead."))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Copies an [`ExpWeightedCovarianceState`](@ref), so the copy shares no array with the original.

It is the `copy` method of the [`AbstractPartialFitState`](@ref) interface, which [`partial_fit`](@ref) calls before it folds. It copies each array, the squares inside the `Ref` of `shared` among them, and keeps a `shared` or an `overlap` of `nothing`. It puts the row count in a new `Ref`, so a fold of the copy does not count in the original.

# Arguments

  - `x`: The state to copy.

# Returns

  - `state::ExpWeightedCovarianceState`: A new state equal to `x`, with new arrays.

# Related

  - [`ExpWeightedCovarianceState`](@ref)
  - [`partial_fit`](@ref)
  - [`AbstractPartialFitState`](@ref)
"""
function Base.copy(x::ExpWeightedCovarianceState)
    return ExpWeightedCovarianceState(copy(x.covariance), copy(x.weight),
                                      deepcopy(x.shared), copy(x.location),
                                      isnothing(x.overlap) ? nothing : copy(x.overlap),
                                      copy(x.obs_count), copy(x.active), Ref(x.rows[]))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Slices an [`ExpWeightedCovarianceState`](@ref) to the selected assets.

The recursion of one pair of assets reads the returns of those two assets, and it reads no third asset. The slice of the state is the state of the sliced universe, entry for entry. All the assets share the row count, so the slice takes its value in a new `Ref`. The slice copies by index and does not use a `view`. With a `view`, a later [`partial_fit!`](@ref) on the viewed estimator writes into the arrays of the original estimator.

[`ScaleHolidayPairs`](@ref) is the exception, because its test reads the state of every asset. The state of the selected assets then keeps each scale that the whole universe asked for. A fit of those assets alone scales at the same observations or at fewer of them. Each principal block of a positive semidefinite matrix is positive semidefinite, so the slice is too.

# Arguments

  - `x`: The state to slice.
  - `i`: The index or the indices of the assets to keep.
  - `args...`: More positional arguments, which the method ignores.

# Returns

  - `state::ExpWeightedCovarianceState`: The state of the same sample over the selected assets.

# Related

  - [`ExpWeightedCovarianceState`](@ref)
  - [`port_opt_view`](@ref)
  - [`partial_fit!`](@ref)
"""
function port_opt_view(x::ExpWeightedCovarianceState, i, args...)
    i = label_positions(nothing, i, "asset")
    V = x.shared
    shared = if isnothing(V)
        nothing
    else
        A = V[]
        typeof(V)(isnothing(A) ? nothing : A[i, i])
    end
    return ExpWeightedCovarianceState(x.covariance[i, i], x.weight[i, i], shared,
                                      x.location[i],
                                      isnothing(x.overlap) ? nothing : x.overlap[i, i],
                                      x.obs_count[i], x.active[i], Ref(x.rows[]))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

[`ExpWeightedCovarianceState`](@ref) method of [`observation_count`](@ref).

The state counts the observations of each asset in `obs_count`, and a reset sets such a count to zero. So the method reads `rows`, the number of folded rows, which is the `size(X, 1)` of a batch fit over the same rows.

# Arguments

  - `state`: The state that holds the count.

# Returns

  - `n::Integer`: The number of observations folded so far.

# Related

  - [`observation_count`](@ref)
  - [`ExpWeightedCovarianceState`](@ref)
"""
function observation_count(state::ExpWeightedCovarianceState)
    return state.rows[]
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the effective number of observations of an exponentially weighted covariance over `n` rows.

It is the count of [`variance_count(decay::Number, X::MatNum, centring::AbstractCentring, amsk::Option{<:AbstractMatrix{<:Bool}})`](@ref) for one column of `n` finite rows. The covariance reads every row with the weight of its age, so the count reads all `n` rows, the rows with a `NaN` too, as `size(X, 1)` counts them. The count tends to ``(1 + \\lambda) / (1 - \\lambda)`` as `n` grows. Under equal weights it is `n`.

# Mathematical definition

```math
\\begin{align}
T_{e} &= \\kappa\\left(K\\right) + \\ell\\,, \\\\
K &= \\max\\left(n - \\ell, 0\\right)\\,.
\\end{align}
```

Where:

  - $(math_dict[:cal_T_e])
  - ``\\kappa(K)``: Kish count of ``K`` exponential weights, from [`exp_weighted_kish_count`](@ref).
  - ``n``: Number of rows.
  - ``\\ell``: The lag of the centring, from [`centring_lag`](@ref).

# Arguments

  - `decay`: Decay of the recursion.
  - `n`: Number of rows.
  - `centring`: The centring of the estimator.

# Returns

  - `T_e::Number`: The effective number of observations.

# Related

  - [`effective_observation_count`](@ref)
  - [`exp_weighted_kish_count`](@ref)
  - [`ExpWeightedCovariance`](@ref)
  - [`RegimeAdjustedExpWeightedCovariance`](@ref)
"""
function exp_weighted_covariance_count(decay::Number, n::Integer,
                                       centring::AbstractCentring)
    return exp_weighted_kish_count(decay, centring_terms(centring, n)) +
           centring_lag(centring)
end
function effective_observation_count(ce::ExpWeightedCovariance, X::MatNum; kwargs...)
    return exp_weighted_covariance_count(ce.decay, size(X, 1), ce.centring)
end
# The diagonal of the covariance is the variance of `ExpWeightedVariance` at the same decay and
# centring, so the two read one count.
function variance_count(ce::ExpWeightedCovariance, X::MatNum,
                        amsk::Option{<:AbstractMatrix{<:Bool}} = nothing)
    return variance_count(ce.decay, X, ce.centring, amsk)
end
function effective_observation_count(ce::ExpWeightedCovariance,
                                     state::ExpWeightedCovarianceState; kwargs...)
    return exp_weighted_covariance_count(ce.decay, observation_count(state), ce.centring)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the weights of `n` rows under an exponential decay, the newest row first.

# Mathematical definition

```math
\\begin{align}
w_{k} &= \\lambda^{k}\\,, \\quad k = 0, \\ldots, \\min\\left(n, \\left\\lceil \\log \\epsilon / \\log \\lambda \\right\\rceil\\right) - 1\\,.
\\end{align}
```

Where:

  - ``w_{k}``: Weight of the row that is ``k`` rows older than the newest one.
  - ``n``: Number of rows.
  - $(math_dict[:lambda_ew])
  - ``\\epsilon``: Precision of the number type of the decay.

A row with a smaller weight than ``\\epsilon`` changes no digit of the matrix. The vector then has a bounded length in a fold that never ends. The weights cover every row, also with a centring that has a lag. The reader of an Observation Law takes the row that the centre uses.

# Arguments

  - `decay`: Decay of the recursion.
  - `n`: Number of rows.

# Returns

  - `w::VecNum`: The weights, whose sum is not one.

# Related

  - [`observation_law`](@ref)
  - [`exp_weighted_covariance_count`](@ref)
"""
function exp_weighted_observation_law(decay::Number, n::Integer)
    l = log(decay)
    return decay .^ (0:(min(n, ceil(Int, log(eps(typeof(l))) / l)) - 1))
end
function observation_law(ce::ExpWeightedCovariance, X::MatNum; kwargs...)
    return exp_weighted_observation_law(ce.decay, size(X, 1))
end
function observation_law(ce::ExpWeightedCovariance, state::ExpWeightedCovarianceState;
                         kwargs...)
    return exp_weighted_observation_law(ce.decay, observation_count(state))
end

# An exponentially weighted recursion folds in every configuration (see
# [`supports_partial_fit`](@ref)).
function supports_partial_fit(::ExpWeightedCovariance)
    return true
end
export ExpWeightedCovariance, ScaleHolidayPairs, SharedRowVariance, OwnRowVariance
public holiday_step!, shared_row_squares, shared_row_variance
