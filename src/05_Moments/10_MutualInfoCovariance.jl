"""
$(DocStringExtensions.TYPEDEF)

Measures codependence with mutual information, which detects a non-linear relationship that a correlation can miss.

The estimator computes the mutual information matrix of the returns with [`mutual_info`](@ref). When `normalise` is `true`, it divides each entry by the smaller of the two marginal entropies. It then scales the matrix by the marginal standard deviations from `ve` to get a covariance matrix.

Mutual information is non-negative, so every entry of the matrix is non-negative, and the matrix shows no pair as opposed. A strong negative linear relationship gives a large positive entry. When `normalise` is `false`, the correlation matrix has no upper bound, and its diagonal is the marginal entropy in nats, not one. It is then a codependence matrix, not a correlation matrix in the usual sense.

Section 12 of [shannon1948](@cite) defines the rate of transmission ``R = H(x) + H(y) - H(x,\\,y)``, which is the mutual information, with the entropies of Section 6. The estimate here replaces those entropies with histogram plug-in values. The division by the smaller marginal entropy is Equation 6.19 of [cajas2025](@cite). Equation 18 in Section 3 of [meila2007](@cite) proves ``I \\leq \\min(H(C),\\, H(C'))`` for clusterings, and this bound puts the quotient in ``[0,\\, 1]``. No work that first states this normalisation was found.

# Mathematical definition

```math
\\begin{align}
\\hat{\\boldsymbol{\\rho}}_{ij} &= \\mathrm{MI}(X_i,\\, X_j)\\,, \\\\
\\hat{\\mathbf{\\Sigma}}_{ij} &= \\begin{cases} \\hat{\\sigma}_i^2 & i = j \\\\ \\hat{\\boldsymbol{\\rho}}_{ij}\\,\\hat{\\sigma}_i\\,\\hat{\\sigma}_j & i \\neq j \\end{cases}\\,.
\\end{align}
```

Where:

  - ``\\hat{\\boldsymbol{\\rho}}_{ij}``: Mutual information-based correlation between assets ``i`` and ``j``.
  - ``\\hat{\\mathbf{\\Sigma}}_{ij}``: Covariance between assets ``i`` and ``j``.
  - ``\\mathrm{MI}(X_i, X_j)``: Mutual information between assets ``i`` and ``j``, computed by [`mutual_info`](@ref). When `normalise` is `true`, [`mutual_info`](@ref) divides it by ``\\min(H(X_i), H(X_j))``, which bounds it to ``[0,\\, 1]``.
  - ``\\hat{\\sigma}_i``: Marginal standard deviation of asset ``i`` from the variance estimator `ve`.

The diagonal of ``\\hat{\\mathbf{\\Sigma}}`` is the variance whatever value ``\\hat{\\boldsymbol{\\rho}}`` has there, so the two values of `normalise` give the same diagonal and differ only off it.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    MutualInformationCovariance(;
        ve::StatsBase.CovarianceEstimator = SimpleVariance(),
        bins::Int_Bin = HacineGharbiRavier(),
        normalise::Bool = true,
        cache::Option{<:AbstractPartialFitState} = nothing
    ) -> MutualInformationCovariance

Keywords correspond to the struct's fields.

## Validation

  - $(val_dict[:bins])

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `ve`: Recursively updated through [`factory`](@ref).
  - `cache`: Carried unchanged through [`factory`](@ref).

## View parameters

[`port_opt_view`](@ref) takes the view of these `@vprop` fields at the selected indices:

  - `ve`: Recursively viewed through [`port_opt_view`](@ref).
  - `cache`: Sliced to the selected assets through [`port_opt_view`](@ref).

# Examples

```jldoctest
julia> MutualInformationCovariance()
MutualInformationCovariance
         ve ┼ SimpleVariance
            │          me ┼ SimpleExpectedReturns
            │             │   w ┴ nothing
            │           w ┼ nothing
            │   corrected ┴ Bool: true
       bins ┼ HacineGharbiRavier
            │   rounding ┴ RoundingMode{:NearestTiesUp}: RoundingMode{:NearestTiesUp}()
  normalise ┴ Bool: true
```

# Related

  - [`AbstractVarianceEstimator`](@ref)
  - [`library_covariance_estimator`](@ref)
  - [`AbstractBins`](@ref)
  - [`mutual_info`](@ref)
  - [`factory`](@ref)
  - [`port_opt_view`](@ref)

# References

  - $(ref_dict[:shannon1948]) Section 12.
  - $(ref_dict[:meila2007]) Section 3, Equation 18.
  - $(ref_dict[:cajas2025]) Section 6.1.6, Equation 6.19. $(ref_dict[:no_original_source])
"""
@propagatable @concrete struct MutualInformationCovariance <: AbstractCovarianceEstimator
    """
    $(field_dict[:ve_slot])
    """
    @fprop @vprop ve
    """
    $(field_dict[:bins])
    """
    bins
    """
    $(field_dict[:normalise])
    """
    normalise
    """
    $(field_dict[:pfcache])
    """
    @fprop @vprop cache
    function MutualInformationCovariance(ve::StatsBase.CovarianceEstimator, bins::Int_Bin,
                                         normalise::Bool,
                                         cache::Option{<:AbstractPartialFitState})
        if isa(bins, Integer)
            @argcheck(zero(bins) < bins, DomainError(bins, "bins must be positive"))
            assert_resource_cap(bins, RESOURCE_LIMITS[].max_bins, :bins, :max_bins)
        end
        return new{typeof(ve), typeof(bins), typeof(normalise), typeof(cache)}(ve, bins,
                                                                               normalise,
                                                                               cache)
    end
end
function MutualInformationCovariance(; ve::StatsBase.CovarianceEstimator = SimpleVariance(),
                                     bins::Int_Bin = HacineGharbiRavier(),
                                     normalise::Bool = true,
                                     cache::Option{<:AbstractPartialFitState} = nothing)::MutualInformationCovariance
    return MutualInformationCovariance(ve, bins, normalise, cache)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Renders every field of a [`MutualInformationCovariance`](@ref) except `cache`.

A `cache` holds the state of an incremental fit. That state is not part of the configuration, and it prints under the estimator at each site that renders the estimator. Set `set_show_nothing_fields!(:MutualInformationCovariance, true)` to render it.

# Arguments

  - `::MutualInformationCovariance`: The mutual information covariance estimator. The method reads only its type.

# Returns

  - `fields::Tuple`: The field names to render, which is `(:ve, :bins, :normalise)`.

# Related

  - [`MutualInformationCovariance`](@ref)
  - [`show_fields`](@ref)
  - [`set_show_nothing_fields!`](@ref)
"""
show_fields(::MutualInformationCovariance) = (:ve, :bins, :normalise)
"""
    Statistics.cor(ce::MutualInformationCovariance, X::MatNum; dims::Int = 1, kwargs...)

Compute the mutual information correlation matrix with a [`MutualInformationCovariance`](@ref) estimator.

The method computes the mutual information of each pair of columns of `X` with [`mutual_info`](@ref), under the binning algorithm `ce.bins` and the flag `ce.normalise`. The mutual information detects a linear and a non-linear dependence, and the Pearson correlation detects only a linear one.

The result is in ``[0, 1]`` with a unit diagonal only when `ce.normalise` is `true`. When it is `false`, the entries are mutual information in nats, and the diagonal is the marginal entropy, as [`mutual_info`](@ref) states.

# Algorithm

 1. Orient `X` to `observations × assets` with [`dims_oriented`](@ref), which checks `dims` and transposes `X` when `dims` is `2`.
 2. Refuse a gapped sample with [`assert_finite_sample`](@ref).
 3. Get the observation weights `w` of the statistic from `ce.ve` with [`variance_observation_weights`](@ref).
 4. Return [`mutual_info`](@ref) of the oriented matrix, under the binning algorithm `ce.bins`, the flag `ce.normalise` and the weights `w`. Step 2 leaves no gap, so the method passes `nothing` for the gaps.

# Arguments

  - $(arg_dict[:ce])
  - $(arg_dict[:X])
  - $(arg_dict[:dims])
  - `kwargs...`: Keyword arguments for [`variance_observation_weights`](@ref).

# Validation

  - $(val_dict[:dims])

# Returns

  - $(ret_dict[:rho])

# Related

  - [`MutualInformationCovariance`](@ref)
  - [`mutual_info`](@ref)
  - [`Int_Bin`](@ref)
  - [`dims_oriented`](@ref)
  - [`cov(ce::AbstractCovarianceEstimator, X::MatNum; dims::Int = 1, kwargs...)`](@ref)
"""
function Statistics.cor(ce::MutualInformationCovariance, X::MatNum; dims::Int = 1,
                        kwargs...)
    X = dims_oriented(dims, X)
    assert_finite_sample(X)
    w = variance_observation_weights(ce.ve, X; kwargs...)
    return mutual_info(X, ce.bins, ce.normalise, nothing, w)
end

# The statistic reads the observation weights of `ve`, so its count reads them too.
function effective_observation_count(ce::MutualInformationCovariance, X::MatNum; kwargs...)
    return observation_weight_count(variance_observation_weights(ce.ve, X; kwargs...),
                                    size(X, 1))
end
export MutualInformationCovariance
