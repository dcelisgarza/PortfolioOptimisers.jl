"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for all custom exception types.

All error types of `PortfolioOptimisers.jl` must subtype `AbstractPortfolioOptimisersError`.

# Related

  - [`IsNothingError`](@ref)
  - [`IsEmptyError`](@ref)
  - [`IsNonFiniteError`](@ref)
  - [`IsZeroError`](@ref)
  - [`ConflictingArgumentError`](@ref)
  - [`PropertyPathError`](@ref)
  - [`ObservationWeightsError`](@ref)
  - [`NonPositiveWealthError`](@ref)
  - [`PositiveDefiniteRepairError`](@ref)
  - [`DistanceReaderRefusalError`](@ref)
  - [`NoInvestableAssetError`](@ref)
  - [`SingularFitError`](@ref)
"""
abstract type AbstractPortfolioOptimisersError <: Exception end
"""
$(DocStringExtensions.TYPEDEF)

Exception type thrown when an argument or value is unexpectedly `nothing`.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    IsNothingError(msg) -> IsNothingError

Arguments correspond to the fields above.

# Examples

```jldoctest
julia> throw(IsNothingError("Input data must not be nothing"))
ERROR: IsNothingError: Input data must not be nothing
Stacktrace:
 [1] top-level scope
   @ none:1
```

# Related

  - [`AbstractPortfolioOptimisersError`](@ref)
  - [`IsEmptyError`](@ref)
  - [`IsNonFiniteError`](@ref)
  - [`ConflictingArgumentError`](@ref)
"""
@concrete struct IsNothingError <: AbstractPortfolioOptimisersError
    """
    $(field_dict[:msg])
    """
    msg
end
"""
$(DocStringExtensions.TYPEDEF)

Exception type thrown when an argument or value is unexpectedly empty.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    IsEmptyError(msg) -> IsEmptyError

Arguments correspond to the fields above.

# Examples

```jldoctest
julia> throw(IsEmptyError("Input array must not be empty"))
ERROR: IsEmptyError: Input array must not be empty
Stacktrace:
 [1] top-level scope
   @ none:1
```

# Related

  - [`AbstractPortfolioOptimisersError`](@ref)
  - [`IsNothingError`](@ref)
  - [`IsNonFiniteError`](@ref)
  - [`ConflictingArgumentError`](@ref)
"""
@concrete struct IsEmptyError <: AbstractPortfolioOptimisersError
    """
    $(field_dict[:msg])
    """
    msg
end
"""
$(DocStringExtensions.TYPEDEF)

Exception type thrown when an argument or value is unexpectedly non-finite, for example when it holds `NaN` or `Inf`.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    IsNonFiniteError(msg) -> IsNonFiniteError

Arguments correspond to the fields above.

# Examples

```jldoctest
julia> throw(IsNonFiniteError("Input array contains non-finite values"))
ERROR: IsNonFiniteError: Input array contains non-finite values
Stacktrace:
 [1] top-level scope
   @ none:1
```

# Related

  - [`AbstractPortfolioOptimisersError`](@ref)
  - [`IsNothingError`](@ref)
  - [`IsEmptyError`](@ref)
  - [`ConflictingArgumentError`](@ref)
"""
@concrete struct IsNonFiniteError <: AbstractPortfolioOptimisersError
    """
    $(field_dict[:msg])
    """
    msg
end
"""
$(DocStringExtensions.TYPEDEF)

Exception type thrown when an argument or value is unexpectedly zero, such as a constraint row whose coefficients are all zero.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    IsZeroError(msg) -> IsZeroError

Arguments correspond to the fields above.

# Examples

```jldoctest
julia> throw(IsZeroError("Constraint row must not be all zero"))
ERROR: IsZeroError: Constraint row must not be all zero
Stacktrace:
 [1] top-level scope
   @ none:1
```

# Related

  - [`AbstractPortfolioOptimisersError`](@ref)
  - [`IsNothingError`](@ref)
  - [`IsEmptyError`](@ref)
  - [`strict_diagnostic`](@ref)
"""
@concrete struct IsZeroError <: AbstractPortfolioOptimisersError
    """
    $(field_dict[:msg])
    """
    msg
end
"""
$(DocStringExtensions.TYPEDEF)

Exception type thrown when the caller gives two arguments that exclude each other. One argument must be `nothing` when the other is set, and the caller set both.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ConflictingArgumentError(msg) -> ConflictingArgumentError

Arguments correspond to the fields above.

# Examples

```jldoctest
julia> throw(ConflictingArgumentError("sbgt must be nothing when bgt is an AbstractBudgetCostEstimator"))
ERROR: ConflictingArgumentError: sbgt must be nothing when bgt is an AbstractBudgetCostEstimator
Stacktrace:
 [1] top-level scope
   @ none:1
```

# Related

  - [`AbstractPortfolioOptimisersError`](@ref)
  - [`IsNothingError`](@ref)
  - [`IsEmptyError`](@ref)
  - [`IsNonFiniteError`](@ref)
"""
@concrete struct ConflictingArgumentError <: AbstractPortfolioOptimisersError
    """
    $(field_dict[:msg])
    """
    msg
end
"""
$(DocStringExtensions.TYPEDEF)

Exception type thrown when [`@forward_properties`](@ref) cannot follow a nested path, because a node in the path is `nothing`.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    PropertyPathError(msg) -> PropertyPathError

Arguments correspond to the fields above.

# Examples

```jldoctest
julia> throw(PropertyPathError("cannot descend path `sol.w` on `JuMPOptimisationResult`: intermediate `sol` is `nothing`"))
ERROR: PropertyPathError: cannot descend path `sol.w` on `JuMPOptimisationResult`: intermediate `sol` is `nothing`
Stacktrace:
 [1] top-level scope
   @ none:1
```

# Related

  - [`AbstractPortfolioOptimisersError`](@ref)
  - [`@forward_properties`](@ref)
"""
@concrete struct PropertyPathError <: AbstractPortfolioOptimisersError
    """
    $(field_dict[:msg])
    """
    msg
end
"""
$(DocStringExtensions.TYPEDEF)

Exception type thrown when an [`AbstractDynamicWeights`](@ref) cannot resolve the observation weights for its data, because [`get_observation_weights`](@ref) has no method for the shape of that data.

A `nothing` from [`get_observation_weights`](@ref) means that the caller asked for no weights. It never means that the weights are not available. Each `isnothing` branch after it reads `nothing` in that way and computes an unweighted result. An `AbstractDynamicWeights` that resolves to `nothing` thus gives an unweighted answer that looks correct, with no message. The library raises this error instead.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ObservationWeightsError(msg) -> ObservationWeightsError

Arguments correspond to the fields above.

# Examples

```jldoctest
julia> throw(ObservationWeightsError("MyWeights has no `get_observation_weights` method for a 2-dimensional input of size (3, 10)"))
ERROR: ObservationWeightsError: MyWeights has no `get_observation_weights` method for a 2-dimensional input of size (3, 10)
Stacktrace:
 [1] top-level scope
   @ none:1
```

# Related

  - [`AbstractPortfolioOptimisersError`](@ref)
  - [`AbstractDynamicWeights`](@ref)
  - [`get_observation_weights`](@ref)
"""
@concrete struct ObservationWeightsError <: AbstractPortfolioOptimisersError
    """
    $(field_dict[:msg])
    """
    msg
end
"""
$(DocStringExtensions.TYPEDEF)

Exception type thrown when a drifted portfolio's wealth reaches zero or turns negative over the observations it is scored on.

A drifted series divides by the wealth of the previous observation, so a wealth of zero or below is outside the domain of the series rather than a large loss inside it. The check runs before any return is formed, so a ruined window gives no partial series. A negative wealth is **finite**, and every leg of the record flips its sign, so nothing downstream reads the failure from a `NaN`. That is why the drift raises rather than returning a value.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    NonPositiveWealthError(msg) -> NonPositiveWealthError

Arguments correspond to the fields above.

# Examples

```jldoctest
julia> throw(NonPositiveWealthError("the drifted wealth must satisfy `all(>(0), wealth)`, but the wealth is -0.3975 at row 2 of the window"))
ERROR: NonPositiveWealthError: the drifted wealth must satisfy `all(>(0), wealth)`, but the wealth is -0.3975 at row 2 of the window
Stacktrace:
 [1] top-level scope
   @ none:1
```

# Related

  - [`AbstractPortfolioOptimisersError`](@ref)
  - [`SelfFinancingDrift`](@ref)
  - [`assert_positive_wealth`](@ref)
  - [`non_positive_wealth_index`](@ref)
"""
@concrete struct NonPositiveWealthError <: AbstractPortfolioOptimisersError
    """
    $(field_dict[:msg])
    """
    msg
end
"""
$(DocStringExtensions.TYPEDEF)

Exception type thrown when a positive definite repair returns a matrix that is not positive semidefinite.

A consumer factorises the matrix that a repair returns, or optimises over it. A matrix with an eigenvalue below the round-off of a positive semidefinite matrix gives a negative variance in one direction. Each consumer then reads a wrong number, or gets a LAPACK error that does not name the cause. The repair thus raises this error, and does not return the matrix. A singular result that is positive semidefinite to round-off is a valid covariance, and the repair returns it with no message.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    PositiveDefiniteRepairError(msg) -> PositiveDefiniteRepairError

Arguments correspond to the fields above.

# Examples

```jldoctest
julia> throw(PositiveDefiniteRepairError("the repair of `Newton()` must give a matrix whose smallest eigenvalue is at least -8.881784197001252e-16, but it is -1.0"))
ERROR: PositiveDefiniteRepairError: the repair of `Newton()` must give a matrix whose smallest eigenvalue is at least -8.881784197001252e-16, but it is -1.0
Stacktrace:
 [1] top-level scope
   @ none:1
```

# Related

  - [`AbstractPortfolioOptimisersError`](@ref)
  - [`PositiveDefinite`](@ref)
  - [`posdef!`](@ref)
  - [`assert_posdef_repair`](@ref)
"""
@concrete struct PositiveDefiniteRepairError <: AbstractPortfolioOptimisersError
    """
    $(field_dict[:msg])
    """
    msg
end
"""
$(DocStringExtensions.TYPEDEF)

Exception type thrown when a distance reader cannot estimate the correlation of one or more assets.

A distance reader is the moment estimator and the distance estimator from which a clustering, a network or a phylogeny reads its distance matrix. It gives a `NaN` row and column, its diagonal entry included, for an asset whose correlation it cannot estimate. Two causes give such a row. An asset with zero variance has a correlation of `0 / 0` with every asset, itself included, see [`cov2cor_nan!`](@ref). An asset that the `CoveragePolicy` of a mask-aware reader refuses while the prior keeps it gives one too, because the policy of the reader asks for more observations than the policy of the prior. A graph verb raises this error before it builds the tree or the graph. The field `idx` names the columns, and the field `N` counts the columns that the reader read. With the two fields a fit can drop those assets from the Investable Mask and fit again, see [`distance_reader_refusal_mask`](@ref). A fit of a hierarchical optimiser or of [`NestedClustered`](@ref) does, and so do the `ple` and `cte` readers of a [`JuMPOptimiser`](@ref), and the readers of a [`ProgrammeAllocationSet`](@ref) in its projection programme and in the leader re-solve of a [`FollowTheLeader`](@ref) rule. Every other caller has no fit to drop the assets from, so the error reaches it: a direct call of a graph verb, the factor phylogeny of [`FactorRiskContribution`](@ref), a selection rule, and a step of a pipeline. A reader whose estimator defines the dependence of a constant, such as [`GerberCovariance`](@ref), gives an asset with zero variance a finite row, so it does not refuse it.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    DistanceReaderRefusalError(msg, idx, N) -> DistanceReaderRefusalError

Arguments correspond to the fields above.

# Examples

```jldoctest
julia> throw(DistanceReaderRefusalError("the distance reader cannot estimate the correlation of 1 asset(s), at the columns [3]",
                                        [3], 5))
ERROR: DistanceReaderRefusalError: the distance reader cannot estimate the correlation of 1 asset(s), at the columns [3]
Stacktrace:
 [1] top-level scope
   @ none:1
```

# Related

  - [`AbstractPortfolioOptimisersError`](@ref)
  - [`assert_distance_reader_rows`](@ref)
  - [`distance_reader_refusal_mask`](@ref)
  - [`CoveragePolicy`](@ref)
"""
@concrete struct DistanceReaderRefusalError <: AbstractPortfolioOptimisersError
    """
    $(field_dict[:msg])
    """
    msg
    """
    $(field_dict[:idx_refused])
    """
    idx
    """
    $(field_dict[:n_read])
    """
    N
end
"""
$(DocStringExtensions.TYPEDEF)

Exception type thrown when no asset of a prior result is investable.

An asset is investable when its expected return and its variance are finite, see [`investable_mask`](@ref). A prior result with no such asset prices no asset. A window of one row gives one, because its covariance has no finite entry. A window in the warm-up of a moment estimator gives one too.

A prior does not raise the error. A prior over such a window returns the `NaN` estimate, and a prior that wraps it returns the `NaN` estimate too, see [`prices_no_asset`](@ref). A [`FactorPrior`](@ref) over a factor prior in its warm-up and a [`CrossSectionalFactorPrior`](@ref) whose factor prior determines no asset are examples. Only a consumer that needs an asset raises the error. [`investable_mask`](@ref) is such a consumer. A fit whose reader refuses every asset that the prior kept is another, see [`graph_reader_mask`](@ref), [`distance_reader_refusal_mask`](@ref) and [`feature_readable_mask`](@ref).

A fit whose graph reader needs more observations than the window holds raises the error too, see [`graph_reader_rows_message`](@ref). A risk measure raises it when its Deferred Quantity needs more observations than the window holds. It also raises it when the prior estimator of that quantity prices no asset of the window, see [`fit_deferred_quantity`](@ref).

The window can cover every asset, so the refusal is not the refusal of a window that covers no asset. A solve of [`optimise`](@ref) catches this error, as it catches that refusal, and returns an [`OptimisationFailure`](@ref), so the fallback chain runs, see [`covered_solve`](@ref). A direct call of [`investable_mask`](@ref) gets the error.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    NoInvestableAssetError(msg) -> NoInvestableAssetError

Arguments correspond to the fields above.

# Examples

```jldoctest
julia> throw(NoInvestableAssetError("no asset of the prior result is investable"))
ERROR: NoInvestableAssetError: no asset of the prior result is investable
Stacktrace:
 [1] top-level scope
   @ none:1
```

# Related

  - [`AbstractPortfolioOptimisersError`](@ref)
  - [`investable_mask`](@ref)
  - [`prices_no_asset`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
  - [`distance_reader_refusal_mask`](@ref)
  - [`covered_solve`](@ref)
  - [`OptimisationFailure`](@ref)
"""
@concrete struct NoInvestableAssetError <: AbstractPortfolioOptimisersError
    """
    $(field_dict[:msg])
    """
    msg
end
"""
$(DocStringExtensions.TYPEDEF)

Exception type thrown when a fit or the evaluation of a risk measure has no value over the values of its window.

A robust scatter needs data in general position, see [`needs_general_position`](@ref). Its fit fails on some values, and the fit then does not exist. The observations can lie on a hyperplane, or a column can be constant. The location of the fit can approach an observation, or each start of a search can reach a singular scatter. A fixed centre can be `NaN`, see [`robust_centre`](@ref).

Ties, discrete returns and a window that is short against the number of assets give such values. The cause depends on the values, not on the number of observations, so [`fit_rows_message`](@ref) cannot read it before the fit. The message names the cause and the configuration that avoids it.

A weighted fit and a weighted risk measure divide by the sum of their observation weights. They have no value over a window where no observation weight is above zero, see [`fit_observation_weights`](@ref) and [`checked_observation_weights`](@ref). A view that cuts fixed weights to the observations of a window can give such weights, see [`shared_series_estimator`](@ref). An [`AbstractDynamicWeights`](@ref) that resolves to zeros on the window gives them too. The cause is a value of the window, not of the configuration. An estimator and a risk measure thus accept such weights at construction, and the fit or the evaluation raises.

A Wasserstein-robust tail measure has no value over a window whose scenarios lie farther outside the support of its ball than its radius, see [`robust_tail_support_distance`](@ref). The distance is a value of the window, so the evaluation and the JuMP build of the measure raise this error.

An estimator need not give a positive semidefinite covariance matrix, such as a `DistanceCovariance` on a short window. Such a matrix has no square root, and [`matrix_square_root`](@ref) raises this error. A solve that reads the square root, such as the cone of a [`Variance`](@ref), falls back. The value of a risk measure over such a matrix can be a negative variance, and [`checked_quadratic_form`](@ref) raises this error there too.

A prior catches this error from the fit of its moments. It returns the `NaN` estimate with a warning that names the cause, see [`warned_no_asset_prior`](@ref). A solve over that prior fails, and its fallback chain runs.

A solve of [`optimise`](@ref) catches the error from a reader of the fit too, such as the covariance of a clustering, see [`covered_solve`](@ref). It catches the error from a risk measure of the solve as well. It then returns an [`OptimisationFailure`](@ref), and its fallback chain runs. A direct call of `cov`, `mean` or `fit` on the estimator, or of the risk measure or of [`expected_risk`](@ref), gets the error.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    SingularFitError(msg) -> SingularFitError

Arguments correspond to the fields above.

# Examples

```jldoctest
julia> throw(SingularFitError("the scatter matrix is singular, so the observations that it reads lie on a hyperplane"))
ERROR: SingularFitError: the scatter matrix is singular, so the observations that it reads lie on a hyperplane
Stacktrace:
 [1] top-level scope
   @ none:1
```

# Related

  - [`AbstractPortfolioOptimisersError`](@ref)
  - [`needs_general_position`](@ref)
  - [`warned_no_asset_prior`](@ref)
  - [`fit_observation_weights`](@ref)
  - [`checked_observation_weights`](@ref)
  - [`covered_solve`](@ref)
  - [`matrix_square_root`](@ref)
  - [`checked_quadratic_form`](@ref)
  - [`robust_tail_support_distance`](@ref)
  - [`OptimisationFailure`](@ref)
  - [`TylerCovariance`](@ref)
  - [`MinimumCovarianceDeterminant`](@ref)
  - [`SCovariance`](@ref)
  - [`MMCovariance`](@ref)
"""
@concrete struct SingularFitError <: AbstractPortfolioOptimisersError
    """
    $(field_dict[:msg])
    """
    msg
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Print a subtype of `AbstractPortfolioOptimisersError` to `io` as its type name and its message, with no type parameters.

# Algorithm

 1. Take `name`, the string of the concrete type of `err`.
 2. Cut `name` at the first `{` or `(`, so that a parametric subtype prints with its wrapper name alone.
 3. Print `name`, a colon, and the `msg` field of `err`.

# Arguments

  - `io`: The stream that the function prints the message to.
  - `err`: The error to render.

# Returns

  - `nothing`.

# Related

  - [`AbstractPortfolioOptimisersError`](@ref)
  - [`first_error_line`](@ref)
"""
function Base.showerror(io::IO, err::AbstractPortfolioOptimisersError)
    name = string(typeof(err))
    name = name[1:(findfirst(x -> (x == '{' || x == '('), name) - 1)]
    return print(io, "$name: $(err.msg)")
end

export IsEmptyError, IsNothingError, IsNonFiniteError, IsZeroError,
       ConflictingArgumentError, PropertyPathError, ObservationWeightsError,
       NonPositiveWealthError, PositiveDefiniteRepairError, DistanceReaderRefusalError,
       NoInvestableAssetError, SingularFitError
