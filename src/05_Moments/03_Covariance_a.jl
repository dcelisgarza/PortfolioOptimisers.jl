"""
$(DocStringExtensions.TYPEDEF)

Adapts a `StatsBase.CovarianceEstimator` to the calling convention of the library, and holds its observation weights with it.

The estimator and the weights are in one object, so a caller passes one value. The `StatsBase` API takes an estimator and a separate weight vector at each call site. `ce` accepts all subtypes of `StatsBase.CovarianceEstimator`, so an estimator from another package, such as CovarianceEstimation.jl, gets to the library without change.

An estimator of CovarianceEstimation.jl reads its weights as counts. `StatsBase.FrequencyWeights` reach it unchanged, and the weights of every other kind reach it scaled to sum to their Kish count, see [`covariance_fit_weights`](@ref). A shrinkage intensity then reads the number of observations that the weights are worth.

The scale is an approximation, because one count stands for all the weights. It is exact for equal weights on some of the rows. To read each weight in a nonlinear shrinkage, denoise a [`Covariance`](@ref) with [`NonlinearShrinkage`](@ref) in place of `AnalyticalNonlinearShrinkage`.

A bare estimator of another package has no field for weights. When a prior or another caller passes weights to a slot that holds one, [`factory`](@ref) puts it in a `GeneralCovariance` that holds the weights.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    GeneralCovariance(;
        ce::StatsBase.CovarianceEstimator = StatsBase.SimpleCovariance(;
            corrected = true),
        w::Option{<:ObsWeights} = nothing,
        cache::Option{<:AbstractPartialFitState} = nothing
    ) -> GeneralCovariance

Keywords correspond to the struct's fields.

## Validation

  - $(val_dict[:ce_cov])
  - $(val_dict[:oow])

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `ce`: Recursively updated through [`factory`](@ref). An estimator of another package stays bare, because `w` holds its weights.
  - `w`: Replaced with the incoming [`ObsWeights`](@ref).
  - `cache`: Carried unchanged through [`factory`](@ref).

## View parameters

[`port_opt_view`](@ref) takes the view of these `@vprop` fields at the selected indices:

  - `ce`: Recursively viewed through [`port_opt_view`](@ref).
  - `cache`: Sliced to the selected assets through [`port_opt_view`](@ref).

## Observation weight parameters

[`obs_weights_view`](@ref) indexes these fields to the selected observations:

  - `ce`: Recursively indexed through [`obs_weights_view`](@ref).
  - `w`: Indexed to the selected observations through [`obs_weights_view`](@ref).
  - `cache`: Removed by [`obs_weights_view`](@ref), because a state has no slice on the observation axis.

# Examples

```jldoctest
julia> GeneralCovariance()
GeneralCovariance
  ce ┼ StatsBase.SimpleCovariance: StatsBase.SimpleCovariance(true)
   w ┴ nothing

julia> GeneralCovariance(; w = StatsBase.Weights([0.1, 0.2, 0.7]))
GeneralCovariance
  ce ┼ StatsBase.SimpleCovariance: StatsBase.SimpleCovariance(true)
   w ┴ StatsBase.Weights{Float64, Float64, Vector{Float64}}: [0.1, 0.2, 0.7]
```

# Related

  - [`AbstractCovarianceEstimator`](@ref)
  - [`Option`](@ref)
  - [`StatsBase.CovarianceEstimator`](https://juliastats.org/StatsBase.jl/stable/cov/#StatsBase.CovarianceEstimator)
  - [`StatsBase.AbstractWeights`](https://juliastats.org/StatsBase.jl/stable/weights/)
  - [`cov(ce::GeneralCovariance, X::MatNum; dims::Int = 1, mean = nothing, kwargs...)`](@ref)
  - [`CovarianceState`](@ref)
  - [`partial_fit!`](@ref)
  - [`factory`](@ref)
  - [`port_opt_view`](@ref)
  - [`obs_weights_view`](@ref)
"""
@propagatable @concrete struct GeneralCovariance <: AbstractCovarianceEstimator
    """
    $(field_dict[:ce])
    """
    @fprop @vprop ce
    """
    $(field_dict[:oow])
    """
    @wprop w
    """
    $(field_dict[:pfcache])
    """
    @fprop @vprop cache
    function GeneralCovariance(ce::StatsBase.CovarianceEstimator, w::Option{<:ObsWeights},
                               cache::Option{<:AbstractPartialFitState})
        assert_covariance_estimator(ce, :ce)
        assert_nonempty_nonneg_finite_val(w, :w)
        return new{typeof(ce), typeof(w), typeof(cache)}(ce, w, cache)
    end
end
function GeneralCovariance(;
                           ce::StatsBase.CovarianceEstimator = StatsBase.SimpleCovariance(;
                                                                                          corrected = true),
                           w::Option{<:ObsWeights} = nothing,
                           cache::Option{<:AbstractPartialFitState} = nothing)::GeneralCovariance
    return GeneralCovariance(ce, w, cache)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Renders every field of a [`GeneralCovariance`](@ref) except `cache`.

A `cache` holds the state of an incremental fit. That state is not part of the configuration, and it prints under the estimator at each site that renders the estimator. Set `set_show_nothing_fields!(:GeneralCovariance, true)` to render it.

# Arguments

  - `::GeneralCovariance`: The covariance estimator. The method reads only its type.

# Returns

  - `fields::Tuple`: The field names to render, which is `(:ce, :w)`.

# Related

  - [`GeneralCovariance`](@ref)
  - [`show_fields`](@ref)
  - [`set_show_nothing_fields!`](@ref)
"""
show_fields(::GeneralCovariance) = (:ce, :w)
"""
    factory(ce::StatsBase.CovarianceEstimator, args...; kwargs...) -> StatsBase.CovarianceEstimator
    factory(ce::GeneralCovariance, w::ObsWeights, args...; kwargs...) -> GeneralCovariance

Give observation weights to a covariance estimator of another package, which has no field for them.

A slot of an estimator, such as the `ce` of a [`PortfolioOptimisersCovariance`](@ref), can hold an estimator of another package with no wrapper. The weights that [`factory`](@ref) sends through the slot then need a field. A [`GeneralCovariance`](@ref) has one, and its fit gives the weights to the estimator. When the package has no weighted method, the fit raises an error, so no fit drops the weights without a message.

# Algorithm

 1. When the first argument is an [`ObsWeights`](@ref) and `ce` is not an [`AbstractCovarianceEstimator`](@ref), return a [`GeneralCovariance`](@ref) that holds `ce` and the weights.
 2. On a [`GeneralCovariance`](@ref), put the weights in its field `w`. Its field `ce` keeps an estimator of another package bare, so the weights enter the fit once.
 3. Otherwise, return `ce` unchanged. An estimator of the library takes the weights in the method that [`@propagatable`](@ref) generates for it.

# Arguments

  - $(arg_dict[:ce])
  - `w`: The observation weights.
  - `args...`: Positional arguments. The first method reads the first one alone.
  - `kwargs...`: Keyword arguments, which only an estimator of the library in a [`GeneralCovariance`](@ref) reads.

# Returns

  - `ce::StatsBase.CovarianceEstimator`: The estimator, which holds the weights when the call has them.

# Related

  - [`GeneralCovariance`](@ref)
  - [`library_covariance_estimator`](@ref)
  - [`covariance_fit_weights`](@ref)
  - [`ObsWeights`](@ref)
"""
function factory(ce::StatsBase.CovarianceEstimator, args...; kwargs...)
    w = _wprop(nothing, args...)
    # The types decide the branch. A library estimator with no fields to tag gets here too.
    return if isnothing(w) || isa(ce, AbstractCovarianceEstimator)
        ce
    else
        GeneralCovariance(; ce = ce, w = w)
    end
end
function factory(ce::GeneralCovariance, w::ObsWeights, args...; kwargs...)
    # A bare `ce` stays bare. The method above would put a second wrapper in this one.
    inner = if isa(ce.ce, AbstractCovarianceEstimator)
        factory(ce.ce, w, args...; kwargs...)
    else
        ce.ce
    end
    return GeneralCovariance(; ce = inner, w = w,
                             cache = factory(ce.cache, w, args...; kwargs...))
end
"""
    densify(X::MatNum) -> MatNum

Materialise a lazy or sparse observation matrix as a dense `Matrix`.

The weighted moment methods of `StatsBase` take a `DenseMatrix`. A `Transpose`, an `Adjoint`, a `SubArray` or a sparse matrix does not match them. Without a `mean`, the call raises a `MethodError`, and the caller can recover from it. With a `mean`, the caller cannot recover. `cov(::SimpleCovariance, X, w; mean = mu)` forwards four positional arguments as `covm(X, mu, w, dims)`. When the `DenseMatrix` method does not match, that call resolves to `Statistics.covm(x, xmean, y, ymean, vardim)`, which is the cross-covariance of `X` and the weight vector. It returns an `N × 1` matrix in place of an `N × N` matrix, and raises no error. [`robust_cov`](@ref) and [`robust_cor`](@ref) densify `X` before every weighted call, so neither failure can happen.

# Algorithm

 1. When `X` is a `DenseMatrix` of numbers or of `JuMP` scalars, return it unchanged.
 2. Otherwise return `Matrix(X)`, a dense copy.

# Arguments

  - $(arg_dict[:X])

# Returns

  - `X::MatNum`: `X` itself when it is already a dense `Matrix`, and `Matrix(X)` otherwise.

# Related

  - [`MatNum`](@ref)
  - [`robust_cov`](@ref)
  - [`robust_cor`](@ref)
"""
function densify(X::DenseMatrix{<:Union{Number, JuMP.AbstractJuMPScalar}})
    return X
end
function densify(X::MatNum)
    return Matrix(X)
end
"""
    compat_cov(
        ce::StatsBase.CovarianceEstimator,
        X::MatNum,
        [w::StatsBase.AbstractWeights];
        dims::Int = 1,
        mean = nothing,
        kwargs...
    ) -> MatNum

Compute the covariance matrix with the estimator `ce`, and pass the extra keyword arguments only when the method of `ce` accepts them.

# Algorithm

 1. When the caller passed extra keyword arguments, and `hasmethod` reports that `Statistics.cov` takes `dims`, `mean` and those keys for this estimator and these arguments, call `Statistics.cov` with all of them and return the result.
 2. When step 1 raises a `MethodError`, drop the extra keyword arguments and continue. A method whose signature ends in a `kwargs...` slurp satisfies `hasmethod` and can still reject a key further down its call chain. Any other error propagates to the caller.
 3. Call `Statistics.cov(ce, X, args...; dims = dims, mean = mean)`, and return the result.

# Arguments

  - $(arg_dict[:ce])
  - $(arg_dict[:X])
  - $(arg_dict[:oow])
  - $(arg_dict[:dims])
  - $(arg_dict[:omean])
  - `kwargs...`: More keyword arguments for `cov`.

# Returns

  - $(ret_dict[:sigma])

# Related

  - [`MatNum`](@ref)
  - [`robust_cov`](@ref)
  - [`compat_cor`](@ref)
  - [`Statistics.cov`](https://juliastats.org/StatsBase.jl/stable/cov/)
"""
function compat_cov(ce::StatsBase.CovarianceEstimator, X::AbstractMatrix, args...;
                    dims::Int = 1, mean = nothing, kwargs...)
    if !isempty(kwargs) &&
       hasmethod(Statistics.cov, Tuple{typeof(ce), typeof(X), typeof.(args)...},
                 (:dims, :mean, keys(kwargs)...))
        try
            return Statistics.cov(ce, X, args...; dims = dims, mean = mean, kwargs...)
        catch err
            # A method with a `kwargs...` slurp satisfies `hasmethod` but can still
            # reject the keyword arguments further down its call chain.
            if !(err isa MethodError)
                rethrow()
            end
        end
    end
    return Statistics.cov(ce, X, args...; dims = dims, mean = mean)
end
"""
    covariance_fit_weights(
        ce::StatsBase.CovarianceEstimator,
        w::StatsBase.AbstractWeights
    ) -> StatsBase.AbstractWeights

Return the observation weights in the form that the estimator `ce` reads.

The weighted methods of [`robust_cov`](@ref) and [`robust_cor`](@ref) call it on the weights of the rows that the fit reads. A window, a fold or a sample buffer cuts the weights before. The count of the scaled weights is then that of [`effective_observation_count`](@ref) in a batch fit and in an online fit.

CovarianceEstimation.jl has methods for `StatsBase.FrequencyWeights` alone, and it reads their sum as the number of observations. The extension of the library scales the other weights with [`kish_frequency_weights`](@ref).

# Interfaces

A covariance estimator of your own, or of another package, gets the weights unchanged. When it has methods for one kind of weights only, add a method that returns that kind:

  - `covariance_fit_weights(ce::MyEstimator, w::StatsBase.AbstractWeights) -> StatsBase.AbstractWeights`: The weights of the call `Statistics.cov(ce, X, w)`. Return `StatsBase.FrequencyWeights` unchanged, because the function can run twice in one fit.

# Algorithm

The method that Julia selects on the type of `ce` is the algorithm. `n` is the sum of the weights that the method returns.

 1. On a `LinearShrinkage`, an `AnalyticalNonlinearShrinkage` or a `WoodburyEstimator` of CovarianceEstimation.jl, return frequency weights unchanged, and scale the other weights to sum to their Kish count. When `n` differs from a whole number by rounding alone, `n` is that number. The comparison reads the count from sums that keep the rounding of each step. It holds in every process, also for a million rows of `Float32`. The tolerance is 8 units of rounding of the type of `n`. A `Rational` count is exact and gets no tolerance. `AnalyticalNonlinearShrinkage` rounds `n` down, so without this step equal weights can lose an observation.
 2. On a `BiweightMidcovariance` of CovarianceEstimation.jl, raise an `ArgumentError`. The package has no weighted form of it. [`TylerCovariance`](@ref) is a robust estimator that takes weights.
 3. On every other estimator, return `w`.

# Arguments

  - `ce`: The estimator that reads the weights.
  - `w`: The resolved observation weights, one for each row that the fit reads.

# Returns

  - `w::StatsBase.AbstractWeights`: The weights for `ce`.

# Related

  - [`assert_covariance_rows`](@ref)
  - [`kish_frequency_weights`](@ref)
  - [`robust_cov`](@ref)
  - [`robust_cor`](@ref)
  - [`GeneralCovariance`](@ref)
"""
function covariance_fit_weights(::StatsBase.CovarianceEstimator,
                                w::StatsBase.AbstractWeights)
    return w
end
"""
    assert_covariance_rows(
        ce::StatsBase.CovarianceEstimator,
        X::MatNum,
        w::Option{<:StatsBase.AbstractWeights},
        mean;
        dims::Int = 1
    )

Refuse a sample that has too few observations for the estimator `ce` of another package.

[`robust_cov`](@ref) and [`robust_cor`](@ref) call it before the fit, with and without weights. An estimator of another package can return a matrix that is wrong on such a sample, with no message. It can also raise an error that a prior does not catch. This function raises a [`SingularFitError`](@ref) in both cases. A prior then gives its `NaN` estimate, and a covariance forecast evaluation leaves the step without a score.

# Mathematical definition

A `WoodburyEstimator` of CovarianceEstimation.jl with no `σ²` estimates the common variance from the residuals of a fit of rank ``r``:

```math
\\hat{\\sigma}^2 = \\frac{\\lVert \\mathbf{E} \\rVert_{F}^{2}}{\\left(n - r\\right) N}\\,.
```

Where:

  - ``\\hat{\\sigma}^2``: Common variance of the assets.
  - ``\\mathbf{E}``: Centred and weighted returns less their best approximation of rank ``r``.
  - ``n``: The count of the weights, or the number of observations with no weights.
  - ``r``: The field `rank` of the estimator.
  - $(math_dict[:N])

At ``n < r`` the variance is negative, and just above ``r`` the divisor is almost zero. Centred at their own mean, ``T_{+}`` rows of positive weight have a rank of at most ``T_{+} - 1``. At ``T_{+} \\le r + 1`` the residuals are then zero.

# Interfaces

A covariance estimator of your own that is not an [`AbstractCovarianceEstimator`](@ref) passes every sample. When it needs a number of observations, add a method that raises a [`SingularFitError`](@ref) below that number:

  - `assert_covariance_rows(ce::MyEstimator, X, w, mean; dims::Int = 1) -> nothing`: `w` is the return of [`covariance_fit_weights`](@ref), or `nothing`.

# Arguments

  - $(arg_dict[:ce])
  - $(arg_dict[:X])
  - `w`: The weights that [`covariance_fit_weights`](@ref) returned, or `nothing`.
  - $(arg_dict[:omean])
  - $(arg_dict[:dims])

# Validation

A failed check raises a [`SingularFitError`](@ref).

  - On a `WoodburyEstimator` with no `σ²`, the count of the weights is at least `rank + 1`.
  - On the same estimator, the rows of positive weight are at least `rank + 1` about a given centre, and at least `rank + 2` about a fitted one. The centre that a [`Covariance`](@ref) takes from its `me` is fitted when [`centre_is_fitted`](@ref) answers `true`, whatever `ddof` holds. The centre that the package takes when `mean` is `nothing` is fitted too.
  - On an `AnalyticalNonlinearShrinkage`, the count is at least 12. With no weights, it is the number of observations. A fitted centre takes `ddof` degrees of freedom from the count. It does so when the assets outnumber the observations that then remain. There, `12 + ddof` observations are necessary, 13 for the default. With more assets than the count, the formula of the package has no real value below 12.

The checks of the `WoodburyEstimator` pass some weights that give a variance far too low. Four equal weights and a fifth of 0.01 at a rank of 3 pass, and give about 0.01 for a true variance of 1.

# Returns

  - `nothing`.

# Related

  - [`covariance_fit_weights`](@ref)
  - [`fitted_centre_estimator`](@ref)
  - [`fit_rows_message`](@ref)
  - [`SingularFitError`](@ref)
"""
function assert_covariance_rows(::StatsBase.CovarianceEstimator, ::Any, ::Any, ::Any;
                                dims::Int = 1)
    # The other arguments have no type, so a method of an estimator can bound them as it likes
    # and is not ambiguous with this one.
    return nothing
end
"""
    robust_cov(
        ce::StatsBase.CovarianceEstimator,
        X::MatNum,
        [w::StatsBase.AbstractWeights];
        dims::Int = 1,
        mean = nothing,
        kwargs...
    ) -> MatNum
    robust_cov(
        ce::StatsBase.SimpleCovariance,
        X::MatNum,
        w::StatsBase.AbstractWeights;
        dims::Int = 1,
        mean = nothing,
        kwargs...
    ) -> MatNum

Computes the weighted or unweighted covariance with [`compat_cov`](@ref) on dense observations. The unweighted method retries once with a densified `Matrix` after a `MethodError`. The weighted method calls [`densify`](@ref) before the estimator.

The library knows the divisor of the weighted `StatsBase.SimpleCovariance` alone, so its method takes the divisor of [`weighted_moment`](@ref). That divisor keeps its digits when one analytic weight holds almost all of the total. The covariance is `NaN` in each entry when the divisor is not positive. A corrected fit on one observation of positive weight is then `NaN`, as the unweighted fit is.

# Algorithm

 1. Refuse a sample that is too small for `ce` with [`assert_covariance_rows`](@ref). Take the centre with [`covariance_centre`](@ref), over the densified sample in step 3.
 2. Without `w`, call [`compat_cov`](@ref) on `X` as the caller gave it. When that call raises a `MethodError`, call [`compat_cov`](@ref) once more on `Matrix(X)`. Any other error propagates to the caller.
 3. With `w`, densify `X` with [`densify`](@ref), take the form of the weights that `ce` reads with [`covariance_fit_weights`](@ref), then call [`compat_cov`](@ref) once. The method does no retry, because [`densify`](@ref) already removes the only failure that the retry handles. A `StatsBase.SimpleCovariance` makes the call through [`weighted_moment`](@ref), with the bias correction that it asks for.
 4. Return the matrix that [`compat_cov`](@ref) returned.

# Arguments

  - $(arg_dict[:ce])
  - $(arg_dict[:X])
  - $(arg_dict[:oow])
  - $(arg_dict[:dims])
  - $(arg_dict[:omean])
  - `kwargs...`: More keyword arguments for `compat_cov`.

# Validation

  - $(val_dict[:dims])

# Returns

  - $(ret_dict[:sigma])

# Related

  - [`MatNum`](@ref)
  - [`densify`](@ref)
  - [`covariance_fit_weights`](@ref)
  - [`assert_covariance_rows`](@ref)
  - [`compat_cov`](@ref)
  - [`weighted_moment`](@ref)
  - [`Statistics.cov`](https://juliastats.org/StatsBase.jl/stable/cov/)
"""
function robust_cov(ce::StatsBase.CovarianceEstimator, X::MatNum; dims::Int = 1,
                    mean = nothing, kwargs...)
    assert_dims(dims)
    assert_covariance_rows(ce, X, nothing, mean; dims = dims)
    mu = covariance_centre(ce, X, nothing, mean; dims = dims)
    return try
        compat_cov(ce, X; dims = dims, mean = mu, kwargs...)
    catch err
        if !(err isa MethodError)
            rethrow()
        end
        compat_cov(ce, Matrix(X); dims = dims, mean = mu, kwargs...)
    end
end
function robust_cov(ce::StatsBase.CovarianceEstimator, X::MatNum,
                    w::StatsBase.AbstractWeights; dims::Int = 1, mean = nothing, kwargs...)
    assert_dims(dims)
    v = covariance_fit_weights(ce, w)
    assert_covariance_rows(ce, X, v, mean; dims = dims)
    return compat_cov(ce, densify(X), v; dims = dims, mean = mean, kwargs...)
end
function robust_cov(ce::StatsBase.SimpleCovariance, X::MatNum, w::StatsBase.AbstractWeights;
                    dims::Int = 1, mean = nothing, kwargs...)
    assert_dims(dims)
    Xd = densify(X)
    mu = covariance_centre(ce, Xd, w, mean; dims = dims)
    return weighted_moment(w, ce.corrected) do c
        return compat_cov(StatsBase.SimpleCovariance(; corrected = c), Xd, w; dims = dims,
                          mean = mu, kwargs...)
    end
end
"""
    compat_cor(
        ce::StatsBase.CovarianceEstimator,
        X::MatNum,
        [w::StatsBase.AbstractWeights];
        dims::Int = 1,
        mean = nothing,
        kwargs...
    ) -> MatNum

Compute the correlation matrix with the estimator `ce`, and fall back to its covariance matrix when `ce` has no `cor` method for these arguments.

# Algorithm

 1. When `hasmethod` reports that `Statistics.cor` takes `dims` and `mean` for this estimator and these arguments, take steps 2 and 3. Otherwise take step 4.
 2. When the caller passed extra keyword arguments, and `hasmethod` reports that `Statistics.cor` takes those keys too, call `Statistics.cor` with all of them and return the result. When that call raises a `MethodError`, drop the extra keyword arguments and continue. A method whose signature ends in a `kwargs...` slurp satisfies `hasmethod` and can still reject a key further down its call chain.
 3. Call `Statistics.cor(ce, X, args...; dims = dims, mean = mean)`, and return the result. When that call raises a `MethodError`, continue to step 4. Any other error propagates to the caller.
 4. The estimator has no `cor` method for these arguments, so compute the covariance matrix `sigma` with [`robust_cov`](@ref).
 5. When `sigma` is mutable, convert it to a correlation matrix in place with `StatsBase.cov2cor!` and the square roots of its own diagonal. Otherwise convert a dense copy with `StatsBase.cov2cor`.
 6. Return `sigma`.

# Arguments

  - $(arg_dict[:ce])
  - $(arg_dict[:X])
  - $(arg_dict[:oow])
  - $(arg_dict[:dims])
  - $(arg_dict[:omean])
  - `kwargs...`: More keyword arguments for `cor`.

# Returns

  - $(ret_dict[:rho])

# Related

  - [`MatNum`](@ref)
  - [`robust_cov`](@ref)
  - [`Statistics.cor`](https://juliastats.org/StatsBase.jl/stable/cov/)
"""
function compat_cor(ce::StatsBase.CovarianceEstimator, X::AbstractMatrix, args...;
                    dims::Int = 1, mean = nothing, kwargs...)
    if hasmethod(Statistics.cor, Tuple{typeof(ce), typeof(X), typeof.(args)...},
                 (:dims, :mean))
        if !isempty(kwargs) &&
           hasmethod(Statistics.cor, Tuple{typeof(ce), typeof(X), typeof.(args)...},
                     (:dims, :mean, keys(kwargs)...))
            try
                return Statistics.cor(ce, X, args...; dims = dims, mean = mean, kwargs...)
            catch err
                # A method with a `kwargs...` slurp satisfies `hasmethod` but can still
                # reject the keyword arguments further down its call chain.
                if !(err isa MethodError)
                    rethrow()
                end
            end
        end
        try
            return Statistics.cor(ce, X, args...; dims = dims, mean = mean)
        catch err
            if !(err isa MethodError)
                rethrow()
            end
        end
    end
    sigma = robust_cov(ce, X, args...; dims = dims, mean = mean, kwargs...)
    if ismutable(sigma)
        StatsBase.cov2cor!(sigma, sqrt.(LinearAlgebra.diag(sigma)))
    else
        sigma = StatsBase.cov2cor(Matrix(sigma))
    end
    return sigma
end
"""
    robust_cor(
        ce::StatsBase.CovarianceEstimator,
        X::MatNum,
        [w::StatsBase.AbstractWeights];
        dims::Int = 1,
        mean = nothing,
        kwargs...
    ) -> MatNum

Computes the weighted or unweighted correlation with [`compat_cor`](@ref) on dense observations. The unweighted method retries once with a densified `Matrix` after a `MethodError`. The weighted method calls [`densify`](@ref) before the estimator.

# Algorithm

 1. Refuse a sample that is too small for `ce` with [`assert_covariance_rows`](@ref).
 2. Without `w`, call [`compat_cor`](@ref) on `X` as the caller gave it. When that call raises a `MethodError`, call [`compat_cor`](@ref) once more on `Matrix(X)`. Any other error propagates to the caller.
 3. With `w`, densify `X` with [`densify`](@ref), take the form of the weights that `ce` reads with [`covariance_fit_weights`](@ref), then call [`compat_cor`](@ref) once. The method does no retry, because [`densify`](@ref) already removes the only failure that the retry handles.
 4. Return the matrix that [`compat_cor`](@ref) returned.

# Arguments

  - $(arg_dict[:ce])
  - $(arg_dict[:X])
  - $(arg_dict[:oow])
  - $(arg_dict[:dims])
  - $(arg_dict[:omean])
  - `kwargs...`: More keyword arguments for `compat_cor`.

# Validation

  - $(val_dict[:dims])

# Returns

  - $(ret_dict[:rho])

# Related

  - [`MatNum`](@ref)
  - [`densify`](@ref)
  - [`covariance_fit_weights`](@ref)
  - [`assert_covariance_rows`](@ref)
  - [`compat_cor`](@ref)
  - [`Statistics.cor`](https://juliastats.org/StatsBase.jl/stable/cov/)
"""
function robust_cor(ce::StatsBase.CovarianceEstimator, X::MatNum; dims::Int = 1,
                    mean = nothing, kwargs...)
    assert_dims(dims)
    assert_covariance_rows(ce, X, nothing, mean; dims = dims)
    return try
        compat_cor(ce, X; dims = dims, mean = mean, kwargs...)
    catch err
        if !(err isa MethodError)
            rethrow()
        end
        compat_cor(ce, Matrix(X); dims = dims, mean = mean, kwargs...)
    end
end
function robust_cor(ce::StatsBase.CovarianceEstimator, X::MatNum,
                    w::StatsBase.AbstractWeights; dims::Int = 1, mean = nothing, kwargs...)
    assert_dims(dims)
    v = covariance_fit_weights(ce, w)
    assert_covariance_rows(ce, X, v, mean; dims = dims)
    return compat_cor(ce, densify(X), v; dims = dims, mean = mean, kwargs...)
end
"""
    weighted_correlation_guard(ce::StatsBase.SimpleCovariance, rho::AbstractMatrix,
                               w::StatsBase.AbstractWeights) -> AbstractMatrix
    weighted_correlation_guard(ce::StatsBase.CovarianceEstimator, rho::AbstractMatrix,
                               w::StatsBase.AbstractWeights) -> AbstractMatrix

Return the weighted correlation matrix that `ce` computed, or `NaN` at every entry when the sample has fewer than two observations of positive weight.

The weighted mean of one observation can differ from it by one unit in the last place, so the deviations of a weighted fit on one observation are not zero. The unweighted fit on one observation has deviations of exactly zero. Its variances are zero, so each correlation is `0 / 0`, and the function gives the weighted fit the same `NaN`. Without the guard, the rounding gives an entry of `1` or `-1`. The library does not know the divisor of a `StatsBase.CovarianceEstimator` other than `StatsBase.SimpleCovariance`, so the fallback returns `rho` without change. The weighted covariance takes its guard in [`robust_cov`](@ref).

# Arguments

  - `ce`: The `StatsBase` estimator that computed the matrix.
  - `rho`: The matrix that `ce` computed with `w`. The `StatsBase.SimpleCovariance` method writes into it.
  - `w`: The resolved observation weights of the fit.

# Returns

  - `rho::AbstractMatrix`: The matrix, with `NaN` at every entry when it has no value.

# Related

  - [`weighted_correlation_estimator`](@ref)
  - [`weighted_moment_guard`](@ref)
  - [`cor(ce::GeneralCovariance, X::MatNum; dims::Int = 1, mean = nothing, kwargs...)`](@ref)
"""
function weighted_correlation_guard(::StatsBase.SimpleCovariance, rho::AbstractMatrix,
                                    w::StatsBase.AbstractWeights)
    if count(>(zero(eltype(w))), w) < 2
        rho .= convert(eltype(rho), NaN)
    end
    return rho
end
function weighted_correlation_guard(::StatsBase.CovarianceEstimator, rho::AbstractMatrix,
                                    ::StatsBase.AbstractWeights)
    return rho
end
"""
    Statistics.cov(
        ce::GeneralCovariance,
        X::MatNum;
        dims::Int = 1,
        mean = nothing,
        kwargs...
    ) -> MatNum

Compute the covariance matrix with a [`GeneralCovariance`](@ref) estimator.

The method calls [`robust_cov`](@ref) with or without observation weights, as `ce.w` sets. [`robust_cov`](@ref) computes the covariance matrix with `ce.ce`.

# Algorithm

 1. Refuse a gapped sample with [`assert_finite_sample`](@ref).
 2. Get the observation weights `w` from `ce.w` and `X`.
 3. Shape a `mean` that is a vector along the axis of the assets with [`asset_axis_moment`](@ref).
 4. When `w` is `nothing`, call [`robust_cov`](@ref) with `ce.ce` and `X` only.
 5. Otherwise call [`robust_cov`](@ref) with `ce.ce`, `X` and `w`. A `StatsBase.SimpleCovariance` takes the divisor of [`weighted_moment`](@ref) there, so a corrected fit on one observation of positive weight is `NaN`, as the unweighted fit is.

# Arguments

  - $(arg_dict[:ce])
  - $(arg_dict[:X])
  - $(arg_dict[:dims])
  - $(arg_dict[:omean])
  - `kwargs...`: More keyword arguments for [`robust_cov`](@ref) and for the observation weights.

# Validation

  - $(val_dict[:ofw])

# Returns

  - $(ret_dict[:sigma])

# Examples

```jldoctest
julia> X = [0.01 0.02; 0.03 0.04; 0.02 0.03];

julia> cov(GeneralCovariance(), X)
2×2 Matrix{Float64}:
 0.0001  0.0001
 0.0001  0.0001
```

# Related

  - [`MatNum`](@ref)
  - [`GeneralCovariance`](@ref)
  - [`robust_cov`](@ref)
  - [`asset_axis_moment`](@ref)
  - [`cor(ce::GeneralCovariance, X::MatNum; dims::Int = 1, mean = nothing, kwargs...)`](@ref)
"""
function Statistics.cov(ce::GeneralCovariance, X::MatNum; dims::Int = 1, mean = nothing,
                        kwargs...)
    assert_finite_sample(X)
    w = fit_observation_weights(ce.w, X; dims = dims, kwargs...)
    mu = asset_axis_moment(mean, dims)
    return if isnothing(w)
        robust_cov(ce.ce, X; dims = dims, mean = mu, kwargs...)
    else
        robust_cov(ce.ce, X, w; dims = dims, mean = mu, kwargs...)
    end
end
"""
    Statistics.cor(
        ce::GeneralCovariance,
        X::MatNum;
        dims::Int = 1,
        mean = nothing,
        kwargs...
    ) -> MatNum

Compute the correlation matrix with a [`GeneralCovariance`](@ref) estimator.

The method calls [`robust_cor`](@ref) with or without observation weights, as `ce.w` sets. [`robust_cor`](@ref) computes the correlation matrix with `ce.ce`.

# Algorithm

 1. Refuse a gapped sample with [`assert_finite_sample`](@ref).
 2. Get the observation weights `w` from `ce.w` and `X`.
 3. Shape a `mean` that is a vector along the axis of the assets with [`asset_axis_moment`](@ref).
 4. When `w` is `nothing`, call [`robust_cor`](@ref) with `ce.ce` and `X` only.
 5. Otherwise call [`robust_cor`](@ref) with the estimator of [`weighted_correlation_estimator`](@ref), `X` and `w`. Write `NaN` where the sample gives the correlation no value, with [`weighted_correlation_guard`](@ref). A `StatsBase.SimpleCovariance` on one observation of positive weight is then `NaN` at every entry, as the unweighted fit is.
 6. Give each constant return the `NaN` row and column of an undefined correlation with [`mark_constant_correlation!`](@ref). Under the Pearson estimator `StatsBase.SimpleCovariance`, it tests the data, because the variance of a constant can be about `1e-38` and not zero. Another estimator keeps its values, and only a zero variance in a matrix that holds a `NaN` gets a `NaN` diagonal entry.

# Arguments

  - $(arg_dict[:ce])
  - $(arg_dict[:X])
  - $(arg_dict[:dims])
  - $(arg_dict[:omean])
  - `kwargs...`: More keyword arguments for [`robust_cor`](@ref) and for the observation weights.

# Validation

  - $(val_dict[:ofw])

# Returns

  - $(ret_dict[:rho])

# Examples

```jldoctest
julia> X = [0.01 0.02; 0.03 0.04; 0.02 0.03];

julia> cor(GeneralCovariance(), X)
2×2 Matrix{Float64}:
 1.0  1.0
 1.0  1.0
```

# Related

  - [`MatNum`](@ref)
  - [`GeneralCovariance`](@ref)
  - [`robust_cor`](@ref)
  - [`asset_axis_moment`](@ref)
  - [`cov(ce::GeneralCovariance, X::MatNum; dims::Int = 1, mean = nothing, kwargs...)`](@ref)
"""
function Statistics.cor(ce::GeneralCovariance, X::MatNum; dims::Int = 1, mean = nothing,
                        kwargs...)
    assert_finite_sample(X)
    w = fit_observation_weights(ce.w, X; dims = dims, kwargs...)
    mu = asset_axis_moment(mean, dims)
    rho = if isnothing(w)
        robust_cor(ce.ce, X; dims = dims, mean = mu, kwargs...)
    else
        weighted_correlation_guard(ce.ce,
                                   robust_cor(weighted_correlation_estimator(ce.ce, w), X,
                                              w; dims = dims, mean = mu, kwargs...), w)
    end
    return mark_constant_correlation!(ce.ce, ce, rho, X, w; dims = dims, mean = mu,
                                      kwargs...)
end
"""
    library_covariance_estimator(ce::AbstractCovarianceEstimator) -> AbstractCovarianceEstimator
    library_covariance_estimator(ce::StatsBase.CovarianceEstimator) -> GeneralCovariance
    library_covariance_estimator(ce::StatsBase.CovarianceEstimator, w::Option{<:ObsWeights}) -> AbstractCovarianceEstimator

Returns a nested covariance estimator in a form that accepts all the calls that the library makes to a nested estimator.

A field bound to `StatsBase.CovarianceEstimator` accepts an estimator that the library does not own, such as `StatsBase.SimpleCovariance()`. The library calls a nested estimator in these three ways, and `StatsBase` has no method for any of them:

  - With its own keywords, such as `iv`, `ivpa` and `amsk`.
  - With an Asset Panel argument.
  - Through `Statistics.var` and `Statistics.std`.

Thus a verb that passes a call to a nested estimator calls it through this function. The two methods with no `w` select one branch each:

  - The function returns an [`AbstractCovarianceEstimator`](@ref) without change, so it still gets all the keywords.
  - The function wraps all other `StatsBase.CovarianceEstimator` types in a [`GeneralCovariance`](@ref) without weights. The wrapper is an [`AbstractCovarianceEstimator`](@ref), so the Asset Panel methods and the diagonal methods of `var` and `std` accept it. Its `cov` and `cor` go through [`robust_cov`](@ref) and [`robust_cor`](@ref). These call the wrapped estimator with only `dims` and `mean` when its method does not take the other keywords. The wrapper returns what the bare estimator returns for the same `dims` and `mean`.

An outer estimator with observation weights of its own passes them as `w`. They then reach `ce` through [`factory`](@ref), also when the library does not own it. With `nothing`, the function selects one of the two branches above.

# Arguments

  - $(arg_dict[:ce])
  - `w`: The observation weights of the outer estimator, or `nothing`.

# Returns

  - `ce`: `ce` without change or with the weights `w`, or a [`GeneralCovariance`](@ref) that holds `ce` and `w`.

# Related

  - [`GeneralCovariance`](@ref)
  - [`AbstractCovarianceEstimator`](@ref)
  - [`factory`](@ref)
  - [`robust_cov`](@ref)
  - [`robust_cor`](@ref)
  - [`Statistics.cov(ce::AbstractCovarianceEstimator, X::MatNum, pnl::Option{<:AssetPanel}; dims::Int = 1, kwargs...)`](@ref)
  - [`std(ce::AbstractCovarianceEstimator, X::MatNum; dims::Int = 1, kwargs...)`](@ref)
"""
function library_covariance_estimator(ce::AbstractCovarianceEstimator)
    return ce
end
function library_covariance_estimator(ce::StatsBase.CovarianceEstimator)
    return GeneralCovariance(; ce = ce)
end
function library_covariance_estimator(ce::StatsBase.CovarianceEstimator, ::Nothing)
    return library_covariance_estimator(ce)
end
function library_covariance_estimator(ce::StatsBase.CovarianceEstimator, w::ObsWeights)
    return library_covariance_estimator(factory(ce, w))
end
"""
$(DocStringExtensions.TYPEDEF)

Estimates the covariance matrix of asset returns from a centring estimator, a covariance estimator, and a moment algorithm.

`me` centres the data, `ce` computes the covariance matrix, and `deviation` selects the full moment or the semi-moment.

`w` weights the whole estimate, so it weights the centre and the deviations. The four methods send `me` and `ce` through [`factory`](@ref), which replaces the weights that each of them holds with `w`. Pass `mean` for a centre that `w` does not describe.

`ce` accepts all `StatsBase.CovarianceEstimator` types. A `ce` from another package, such as CovarianceEstimation.jl, holds no weights, and `w` reaches it through a [`GeneralCovariance`](@ref). That type states how such an estimator reads them. A `ce` whose package has no weighted method raises an error when `w` is not `nothing`.

The centre of `me` counts as an estimated mean for such a `ce`, and a `mean` of the caller as a known one, see [`fitted_centre_estimator`](@ref).

The centre of `me` replaces the centre that `ce` takes by itself. A robust `ce` can lose its robustness to it. `BiweightMidcovariance` of CovarianceEstimation.jl takes the median by itself, but the default `me` gives it the mean, which outliers move. Set `me = MedianExpectedReturns()` for such a `ce`, see [`MedianExpectedReturns`](@ref).

`ddof` is the number of degrees of freedom that a fitted centre takes from the sample of such a `ce`. It is one for each fitted centre: a mean, a weighted mean, a median or a shrunk mean.

`AnalyticalNonlinearShrinkage` of CovarianceEstimation.jl is the only estimator with a form that reads it. Its count of observations is `T - ddof`. With weights, it is their count less `ddof`: the sum of `StatsBase.FrequencyWeights`, or the Kish count of the other kinds, rounded down. The estimator reads the count only when more than `T - ddof` assets make the sample singular. Its field `corrected` sets the divisor of the sample covariance, and `ddof` does not.

A frequency weight above one repeats a row and adds no rank, and the default can then give a singular matrix. With at least as many assets as rows, set `ddof` to the sum of the weights less the number of rows, plus one. The count is then the rank of the sample.

Four cases do not read `ddof`:

  - A centre that is given and not fitted takes no degree of freedom, so the count is `T`. It is the `mean` of the caller, or a `me` for which [`centre_is_fitted`](@ref) answers `false`.
  - A [`DownsideDeviation`](@ref) fits its inner estimator about zero, which is a given centre.
  - The available-case arm of `cvg` counts the observations of each pair.
  - Each other `ce` sets its own divisor. `ddof` is not the divisor of the default `ce`, which its field `corrected` sets.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    Covariance(;
        me::AbstractExpectedReturnsEstimator = SimpleExpectedReturns(),
        ce::StatsBase.CovarianceEstimator = GeneralCovariance(),
        deviation::AbstractDeviationForm = FullDeviation(),
        w::Option{<:ObsWeights} = nothing,
        cvg::Option{<:CoveragePolicy} = nothing,
        ddof::Integer = 1,
        cache::Option{<:AbstractPartialFitState} = nothing
    ) -> Covariance

Keywords correspond to the struct's fields.

## Validation

  - $(val_dict[:ce_cov])
  - $(val_dict[:oow])
  - $(val_dict[:cvg_me])
  - $(val_dict[:cvg_ce])
  - `0 <= ddof`.

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `me`: Recursively updated through [`factory`](@ref).
  - `ce`: Recursively updated through [`factory`](@ref).
  - `w`: Replaced with the incoming [`ObsWeights`](@ref).
  - `cache`: Carried unchanged through [`factory`](@ref).

## View parameters

[`port_opt_view`](@ref) takes the view of these `@vprop` fields at the selected indices:

  - `me`: Recursively viewed through [`port_opt_view`](@ref).
  - `ce`: Recursively viewed through [`port_opt_view`](@ref).
  - `cache`: Sliced to the selected assets through [`port_opt_view`](@ref).

## Observation weight parameters

[`obs_weights_view`](@ref) indexes these fields to the selected observations:

  - `me`: Recursively indexed through [`obs_weights_view`](@ref).
  - `ce`: Recursively indexed through [`obs_weights_view`](@ref).
  - `w`: Indexed to the selected observations through [`obs_weights_view`](@ref).
  - `cache`: Removed by [`obs_weights_view`](@ref), because a state has no slice on the observation axis.

# Examples

```jldoctest
julia> Covariance()
Covariance
         me ┼ SimpleExpectedReturns
            │   w ┴ nothing
         ce ┼ GeneralCovariance
            │   ce ┼ StatsBase.SimpleCovariance: StatsBase.SimpleCovariance(true)
            │    w ┴ nothing
  deviation ┼ FullDeviation()
          w ┴ nothing

julia> Covariance(; w = StatsBase.AnalyticWeights([0.2, 0.3, 0.5]))
Covariance
         me ┼ SimpleExpectedReturns
            │   w ┴ nothing
         ce ┼ GeneralCovariance
            │   ce ┼ StatsBase.SimpleCovariance: StatsBase.SimpleCovariance(true)
            │    w ┴ nothing
  deviation ┼ FullDeviation()
          w ┴ StatsBase.AnalyticWeights{Float64, Float64, Vector{Float64}}: [0.2, 0.3, 0.5]
```

# Related

  - [`AbstractCovarianceEstimator`](@ref)
  - [`GeneralCovariance`](@ref)
  - [`SimpleExpectedReturns`](@ref)
  - [`FullDeviation`](@ref)
  - [`DownsideDeviation`](@ref)
  - [`Option`](@ref)
  - [`StatsBase.AbstractWeights`](https://juliastats.org/StatsBase.jl/stable/weights/)
  - [`covariance_centre_and_estimator`](@ref)
  - [`CovarianceState`](@ref)
  - [`partial_fit!`](@ref)
  - [`factory`](@ref)
  - [`port_opt_view`](@ref)
  - [`obs_weights_view`](@ref)
"""
@propagatable @concrete struct Covariance <: AbstractCovarianceEstimator
    """
    $(field_dict[:me])
    """
    @fprop @vprop me
    """
    $(field_dict[:ce])
    """
    @fprop @vprop ce
    """
    $(field_dict[:deviation_alg])
    """
    deviation
    """
    $(field_dict[:oow])
    """
    @wprop w
    """
    $(field_dict[:cvg])
    """
    cvg
    """
    $(field_dict[:ddof_centre])
    """
    ddof
    """
    $(field_dict[:pfcache])
    """
    @fprop @vprop cache
    function Covariance(me::AbstractExpectedReturnsEstimator,
                        ce::StatsBase.CovarianceEstimator, deviation::AbstractDeviationForm,
                        w::Option{<:ObsWeights}, cvg::Option{<:CoveragePolicy},
                        ddof::Integer, cache::Option{<:AbstractPartialFitState})
        assert_covariance_estimator(ce, :ce)
        assert_nonempty_nonneg_finite_val(w, :w)
        assert_coverage_fittable(cvg, me, w, "Covariance", ce)
        assert_nonempty_nonneg_finite_val(ddof, :ddof)
        return new{typeof(me), typeof(ce), typeof(deviation), typeof(w), typeof(cvg),
                   typeof(ddof), typeof(cache)}(me, ce, deviation, w, cvg, ddof, cache)
    end
end
function Covariance(; me::AbstractExpectedReturnsEstimator = SimpleExpectedReturns(),
                    ce::StatsBase.CovarianceEstimator = GeneralCovariance(),
                    deviation::AbstractDeviationForm = FullDeviation(),
                    w::Option{<:ObsWeights} = nothing,
                    cvg::Option{<:CoveragePolicy} = nothing, ddof::Integer = 1,
                    cache::Option{<:AbstractPartialFitState} = nothing)::Covariance
    return Covariance(me, ce, deviation, w, cvg, ddof, cache)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Renders every field of a [`Covariance`](@ref) except `cache`, `cvg` only where a policy is set, and `ddof` only where it is not one.

Most inner estimators do not read `ddof`, see [`Covariance`](@ref), so the default is not part of the output.

A `cache` holds the state of an incremental fit. That state is not part of the configuration, and it prints under the estimator at each site that renders the estimator. Set `set_show_nothing_fields!(:Covariance, true)` to render it. The method reads `cvg` from the instance and not from the type, as the method for [`SimpleExpectedReturns`](@ref) does. That method states the reason.

# Arguments

  - `ce`: The covariance estimator. The method reads only its `cvg` and `ddof` fields.

# Returns

  - `fields::Tuple`: The field names to render, which is `(:me, :ce, :deviation, :w)`, then `:cvg` with a policy, then `:ddof` with another value than one.

# Related

  - [`Covariance`](@ref)
  - [`CoveragePolicy`](@ref)
  - [`show_fields`](@ref)
  - [`set_show_nothing_fields!`](@ref)
"""
function show_fields(ce::Covariance)
    fields = if isnothing(ce.cvg)
        (:me, :ce, :deviation, :w)
    else
        (:me, :ce, :deviation, :w, :cvg)
    end
    return isone(ce.ddof) ? fields : (fields..., :ddof)
end
"""
    gap_fill_value(ce::Covariance{<:Any, <:Any, <:Any, <:Any, <:CoveragePolicy}) -> Float64

Return `NaN`, so that a gapped sample gets to the available-case arm of a [`Covariance`](@ref) with its gaps.

A [`Covariance`](@ref) with a [`CoveragePolicy`](@ref) fits each pair on the observations at which its two assets are finite and active. [`coverage_covariance`](@ref) states this. A finite fill value makes a gapped cell into an observation, and the pair then reads a return that the asset did not have. The consumer passes the sample without change, together with the active mask that explains each gap. A [`Covariance`](@ref) with no policy refuses a gap itself, so it keeps the fallback of zero.

A wrapper that passes the sample on, such as [`PortfolioOptimisersCovariance`](@ref), returns the same value as this method, so the wrapper reads a gapped sample when the `Covariance` in it holds a policy.

# Arguments

  - `ce`: The covariance estimator, with a [`CoveragePolicy`](@ref) in its `cvg` field.

# Returns

  - `fv::Float64`: `NaN`.

# Related

  - [`Covariance`](@ref)
  - [`CoveragePolicy`](@ref)
  - [`gap_fill_value`](@ref)
  - [`coverage_covariance`](@ref)
"""
function gap_fill_value(::Covariance{<:Any, <:Any, <:Any, <:Any, <:CoveragePolicy})
    return NaN
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Get the centring vector and the inner covariance estimator for a [`Covariance`](@ref) method.

The four methods of `Statistics.cov` and `Statistics.cor` that take a [`Covariance`](@ref) get one centre and one inner estimator from this function, so one rule applies `ce.w` to the centre and to the deviations.

# Algorithm

 1. Get the centre `mu` from `ce.me` and `ce.w` with [`weighted_centre`](@ref). It uses `mean` if the caller gave one. `ce.w` gets to `ce.me` through [`factory`](@ref), so the centre has the weights of the deviations.
 2. If `ce.w` is `nothing`, keep the weights of `ce.ce`, through [`library_covariance_estimator`](@ref).
 3. If `ce.w` is not `nothing`, give `ce.w` to `ce.ce`, through the same function. An estimator of the library takes the weights through [`factory`](@ref). A `StatsBase.CovarianceEstimator` that the library does not own has no field for them, so its [`GeneralCovariance`](@ref) wrapper holds them.

The wrapper also stops the keywords of the caller, such as `iv` and `ivpa`, before a `StatsBase` method that refuses them.

Step 2 is for performance and is not a second contract. `ce.w` is a field, so its type decides the branch. The step stops a windowed loop from a rebuild of the estimator tree of `ce` in each window. A `ce.ce` with its own weights keeps them when `ce.w` is `nothing`, and `ce.w` replaces them when it is not. [`factory`](@ref) does the same on all other paths.

# Arguments

  - $(arg_dict[:ce])
  - $(arg_dict[:X])
  - $(arg_dict[:dims])
  - $(arg_dict[:omean])
  - `kwargs...`: More keyword arguments for the mean estimator.

# Returns

  - `mu::Union{Number, ArrNum}`: The centring vector.
  - `cel::AbstractCovarianceEstimator`: The inner covariance estimator. It has the weights `ce.w` when `ce.w` is not `nothing`. It is in a [`GeneralCovariance`](@ref) wrapper when the library does not own it.

# Related

  - [`Covariance`](@ref)
  - [`weighted_centre`](@ref)
  - [`factory`](@ref)
"""
function covariance_centre_and_estimator(ce::Covariance, X::MatNum; dims::Int = 1,
                                         mean = nothing, kwargs...)
    mu = weighted_centre(X, ce.me, ce.w; dims = dims, mean = mean, kwargs...)
    return mu, library_covariance_estimator(ce.ce, ce.w)
end
# `ce.w` replaces the weights of `ce.ce` when it is set, as `covariance_centre_and_estimator`
# does, so only an unweighted `Covariance` reads the count of its inner estimator. The fit takes
# `mean` and `amsk` by name, and the weights read the other keywords.
function effective_observation_count(ce::Covariance, X::MatNum; mean = nothing,
                                     amsk = nothing, kwargs...)
    return if isnothing(ce.w)
        effective_observation_count(ce.ce, X; kwargs...)
    else
        observation_weight_count(get_observation_weights(ce.w, X; dims = 1, kwargs...),
                                 size(X, 1))
    end
end
function effective_observation_count(ce::GeneralCovariance, X::MatNum; mean = nothing,
                                     kwargs...)
    return observation_weight_count(get_observation_weights(ce.w, X; dims = 1, kwargs...),
                                    size(X, 1))
end
"""
    Statistics.cov(
        ce::Covariance,
        X::MatNum;
        dims::Int = 1,
        mean = nothing,
        kwargs...
    ) -> MatNum

Compute the covariance matrix with a [`Covariance`](@ref) estimator.

# Mathematical definition

FullDeviation covariance:

```math
\\begin{align}
\\hat{\\mathbf{\\Sigma}}_{ij} &= \\frac{1}{T-1} \\sum_{t=1}^{T} (r_{ti} - \\hat{\\mu}_i)(r_{tj} - \\hat{\\mu}_j)\\,.
\\end{align}
```

DownsideDeviation covariance, the downside covariance of the de-meaned returns clipped at zero:

```math
\\begin{align}
\\tilde{r}_{tj} &= \\min(r_{tj} - \\hat{\\mu}_j,\\, 0)\\,,\\\\
\\hat{\\mathbf{\\Sigma}}^{\\text{semi}}_{ij} &= \\frac{1}{T-1} \\sum_{t=1}^{T} \\tilde{r}_{ti} \\, \\tilde{r}_{tj}\\,.
\\end{align}
```

Where:

  - $(math_dict[:Sigma_hat_ij])
  - ``\\hat{\\mathbf{\\Sigma}}^{\\text{semi}}_{ij}``: The estimated semi-covariance between assets ``i`` and ``j``.
  - $(math_dict[:r_tj])
  - ``r_{ti}``: The return of asset ``i`` at time ``t``.
  - $(math_dict[:mu_hat_j])
  - ``\\hat{\\mu}_i``: The estimated mean of asset ``i``.
  - ``\\tilde{r}_{ti}``, ``\\tilde{r}_{tj}``: The de-meaned returns of assets ``i`` and ``j``, clipped at zero.
  - $(math_dict[:T])

The semi-covariance keeps the ``T-1`` divisor of the full moment, so it is not the covariance of the clipped returns about their own mean.

# Algorithm

 1. Get the centring vector `mu` and the inner estimator `cel` with [`covariance_centre_and_estimator`](@ref). When `mean` is `nothing`, `mu` comes from `ce.me`. Otherwise it comes from `mean`. When `ce.w` is not `nothing`, `ce.w` first gets to `ce.me` and `ce.ce` through [`factory`](@ref).
 2. Call `Statistics.cov(cel, X; dims = dims, mean = mu, kwargs...)`. Under [`DownsideDeviation`](@ref), first replace `X` with `min.(X .- mu, 0)`, and call the inner estimator with a zero mean.

[`coverage_covariance`](@ref) does these steps. It dispatches on the `deviation` and `cvg` fields of `ce`, so one method serves every moment algorithm.

# Arguments

  - $(arg_dict[:ce])
      + `ce.deviation::FullDeviation`: The [`FullDeviation`](@ref) moment algorithm gives the covariance matrix.
      + `ce.deviation::DownsideDeviation`: The [`DownsideDeviation`](@ref) moment algorithm gives the semi-covariance matrix.
  - $(arg_dict[:X])
  - $(arg_dict[:dims])
  - $(arg_dict[:omean]) If it is `nothing`, the method computes it with `ce.me`.
  - `kwargs...`: More keyword arguments for the mean estimator and for the inner covariance estimator.

# Returns

  - $(ret_dict[:sigma])

# Examples

```jldoctest
julia> X = [0.01 0.02; 0.03 0.04; 0.02 0.03];

julia> cov(Covariance(), X)
2×2 Matrix{Float64}:
 0.0001  0.0001
 0.0001  0.0001

julia> cov(Covariance(; deviation = DownsideDeviation()), X)
2×2 Matrix{Float64}:
 5.0e-5  5.0e-5
 5.0e-5  5.0e-5
```

# Related

  - [`Covariance`](@ref)
  - [`AbstractCovarianceEstimator`](@ref)
  - [`GeneralCovariance`](@ref)
  - [`FullDeviation`](@ref)
  - [`DownsideDeviation`](@ref)
  - [`cor(ce::Covariance, X::MatNum; dims::Int = 1, mean = nothing, kwargs...)`](@ref)
"""
function Statistics.cov(ce::Covariance, X::MatNum; dims::Int = 1, mean = nothing,
                        amsk::Option{<:AbstractMatrix{<:Bool}} = nothing, kwargs...)
    return coverage_covariance(Statistics.cov, ce, ce.cvg, X; dims = dims, mean = mean,
                               amsk = amsk, kwargs...)
end
"""
    coverage_covariance(f, ce, cvg, X; dims::Int = 1, mean = nothing,
                        amsk = nothing, kwargs...) -> MatNum

Routes a covariance or correlation fit to the Coverage Universe arm or to the available-case arm.

The `cvg` field of the estimator is the third argument, so dispatch on the policy selects the arm, not a branch on its value. [`coverage_mean`](@ref) does the same for a sample mean. `f` is `Statistics.cov` or `Statistics.cor`. The moment algorithm of `ce` selects the family of arms. The [`FullDeviation`](@ref) arms fold. The [`DownsideDeviation`](@ref) arms have no recursion, and they make two passes over the block.

# Arguments

  - `f`: `Statistics.cov` or `Statistics.cor`.
  - $(arg_dict[:ce])
  - `cvg`: The policy that the estimator holds. It selects the arm.
  - $(arg_dict[:X])
  - $(arg_dict[:dims])
  - `mean`: A precomputed centre, or `nothing`.
  - `amsk`: The active mask of the Asset Panel, `observations × assets`, or `nothing`. The Coverage Universe arms refuse an inactive cell, as they refuse a return that is not finite.
  - `kwargs...`: More keyword arguments for the centring estimator and for the inner covariance estimator.

# Returns

  - `sigma::MatNum`: The covariance or correlation matrix.

# Related

  - [`CoveragePolicy`](@ref)
  - [`Covariance`](@ref)
  - [`coverage_mean`](@ref)
  - [`coverage_valid_block`](@ref)
"""
function coverage_covariance end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

The `Nothing` method of the [`FullDeviation`](@ref) arm of [`coverage_covariance`](@ref) is the Coverage Universe arm. It gets the centre and the inner estimator with [`covariance_centre_and_estimator`](@ref), and then calls the inner estimator. Before the call, a robust inner estimator reads the row limit of the centre of `me` with [`assert_centre_rows`](@ref). The inner estimator gets that centre as a vector, and cannot read whether it lies in the affine hull of the observations. [`fitted_centre_estimator`](@ref) gives it the form that counts a fitted centre.

This is the body that the verb had before the `cvg` field existed. It refuses a gap and an inactive cell of `amsk` with [`assert_finite_sample`](@ref), because a plain estimator reads an inactive cell as a return that is not finite.

# Related

  - [`coverage_covariance`](@ref)
  - [`covariance_centre_and_estimator`](@ref)
  - [`fitted_centre_estimator`](@ref)
  - [`assert_centre_rows`](@ref)
"""
function coverage_covariance(f::F, ce::Covariance{<:Any, <:Any, <:FullDeviation}, ::Nothing,
                             X::MatNum; dims::Int = 1, mean = nothing,
                             amsk::Option{<:AbstractMatrix{<:Bool}} = nothing,
                             kwargs...) where {F}
    assert_finite_sample(X, amsk)
    mu, cel = covariance_centre_and_estimator(ce, X; dims = dims, mean = mean, kwargs...)
    # A robust inner estimator sees a vector; it reads the limit of the centre of `me` here.
    assert_centre_rows(cel, X, dims, covariance_centre_off_hull(ce, mean))
    return f(fitted_centre_estimator(cel, ce, mean), X; dims = dims, mean = mu, kwargs...)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

The [`CoveragePolicy`](@ref) method of the [`FullDeviation`](@ref) arm of [`coverage_covariance`](@ref) is the available-case arm. It fits each pair on the observations at which its two assets are finite and active. The batch result is the incremental result, because the arm folds the block through [`partial_fit!`](@ref) and then reads the state.

The centre of a pair is the mean of that pair, which a pairwise Welford recursion holds, so the diagonal is the ordinary available-case variance of each asset. An off-diagonal entry is centred on the observations that the pair shares. The `pair_variance` rule of the policy names the observations of the variances that normalise it. The arm refuses a `mean` from the caller. [`partial_fit_corrected`](@ref) refuses a `ce.ce`, a `ce.me` or a `ce.w` that an incremental fit cannot reproduce.

# Algorithm

 1. Refuse a `mean` from the caller.
 2. Read the Bessel correction, and refuse a configuration that no incremental fit can reproduce, with [`partial_fit_corrected`](@ref).
 3. Fold each row of `X` into a new state with [`partial_fit!`](@ref), together with its row of the active mask.
 4. Read the state with [`cov(ce::Covariance, state::CovarianceState)`](@ref). Rescale the result to a unit diagonal when the verb is `Statistics.cor`.

# Related

  - [`coverage_covariance`](@ref)
  - [`CoveragePolicy`](@ref)
  - [`coverage_correlation`](@ref)
  - [`partial_fit!`](@ref)
"""
function coverage_covariance(f::F, ce::Covariance{<:Any, <:Any, <:FullDeviation, Nothing},
                             cvg::CoveragePolicy, X::MatNum; dims::Int = 1, mean = nothing,
                             amsk::Option{<:AbstractMatrix{<:Bool}} = nothing,
                             strict::Bool = false, kwargs...) where {F}
    @argcheck(isnothing(mean),
              ArgumentError("an available-case covariance centres each pair on that pair's own observations, so it cannot take a centre fitted over the whole window. Pass `mean = nothing`, or clear `cvg`."))
    partial_fit_corrected(ce)
    ce = partial_fit!(Covariance(; me = ce.me, ce = ce.ce, deviation = ce.deviation,
                                 w = ce.w, cvg = cvg), X; dims = dims, amsk = amsk)
    return coverage_correlation(f, Statistics.cov(ce; strict = strict))
end
"""
    coverage_correlation(f::typeof(Statistics.cov), sigma::MatNum) -> MatNum
    coverage_correlation(f::typeof(Statistics.cor), sigma::MatNum) -> MatNum

Changes an available-case covariance to the result that the verb of the caller asks for.

An available-case fit makes a covariance for both verbs, because the state holds only a co-moment accumulator. The correlation is that covariance, rescaled by the square roots of its diagonal. The method dispatches on the verb and does not compare it, so the compiler makes the choice.

# Arguments

  - `f`: `Statistics.cov` or `Statistics.cor`.
  - `sigma`: The available-case covariance.

# Returns

  - `val::MatNum`: `sigma` without change, or `sigma` rescaled to a unit diagonal.

# Related

  - [`coverage_covariance`](@ref)
  - [`Covariance`](@ref)
"""
function coverage_correlation(::typeof(Statistics.cov), sigma::MatNum)
    return sigma
end
function coverage_correlation(::typeof(Statistics.cor), sigma::MatNum)
    s = sqrt.(LinearAlgebra.diag(sigma))
    return sigma ./ (s * transpose(s))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

The `Nothing` method of the [`DownsideDeviation`](@ref) arm of [`coverage_covariance`](@ref) is the Coverage Universe arm. It clips the de-meaned returns at zero before it computes the covariance or the correlation matrix, so the matrix holds only the downside co-movements. This is the body that the verb had before the `cvg` field existed. It refuses a gap and an inactive cell of `amsk` with [`assert_finite_sample`](@ref), because a plain estimator reads an inactive cell as a return that is not finite.

# Algorithm

 1. Refuse a gap and an inactive cell with [`assert_finite_sample`](@ref).
 2. Get the centring vector `mu` and the inner estimator `cel` with [`covariance_centre_and_estimator`](@ref).
 3. Replace `X` with `min.(X .- mu, 0)`, the de-meaned returns clipped at zero.
 4. Call `f(cel, X; dims = dims, mean = 0, kwargs...)`. The zero mean stops a second centring of the clipped returns.

# Related

  - [`coverage_covariance`](@ref)
  - [`DownsideDeviation`](@ref)
"""
function coverage_covariance(f::F, ce::Covariance{<:Any, <:Any, <:DownsideDeviation},
                             ::Nothing, X::MatNum; dims::Int = 1, mean = nothing,
                             amsk::Option{<:AbstractMatrix{<:Bool}} = nothing,
                             kwargs...) where {F}
    assert_finite_sample(X, amsk)
    mu, cel = covariance_centre_and_estimator(ce, X; dims = dims, mean = mean, kwargs...)
    X = min.(X .- mu, zero(eltype(X)))
    return f(cel, X; dims = dims, mean = zero(eltype(X)), kwargs...)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

The [`CoveragePolicy`](@ref) method of the [`DownsideDeviation`](@ref) arm of [`coverage_covariance`](@ref) is the available-case arm. It makes two passes over the block and does not fold, because a semi-covariance has no incremental recursion. The clip is about a centre that the whole window sets, so a new observation changes all the past terms.

The centre is the available-case mean of each asset, over only the finite and active observations of that asset. It is not the mean of the pair, which the [`FullDeviation`](@ref) arm uses. The plain path has the same asymmetry. It takes the clip about a centre, and the co-moment about zero.

# Algorithm

 1. Check `dims`. Refuse a `ce.me` or a `ce.w` that holds observation weights, with [`assert_partial_fittable`](@ref). Refuse a `mean` from the caller.
 2. Read the valid entries of the block with [`coverage_valid_block`](@ref).
 3. Centre each asset on its available-case mean. Clip the deviations at zero, and set the invalid entries to zero.
 4. Take the numerator as the cross product of the clipped block, and the denominator as the cross product of the valid mask, which counts the observations of each pair.
 5. Admit the assets with [`coverage_admission`](@ref). Then peel the assets of the undetermined pairs with [`coverage_peel`](@ref), which gives a warning, or refuses them under `strict`.
 6. Take the sum of the squares of each asset over the observations of each pair. Skip the step when every asset has the same observations, or when the `pair_variance` rule reads none of them.
 7. Divide and put the result in a frame with [`coverage_divide`](@ref). Normalise the pairs under the `pair_variance` rule with [`coverage_pair_covariance`](@ref).
 8. Rescale the result to a unit diagonal when the verb is `Statistics.cor`.

# Related

  - [`coverage_covariance`](@ref)
  - [`coverage_valid_block`](@ref)
  - [`coverage_divide`](@ref)
  - [`coverage_pair_covariance`](@ref)
"""
function coverage_covariance(f::F,
                             ce::Covariance{<:Any, <:Any, <:DownsideDeviation, Nothing},
                             cvg::CoveragePolicy, X::MatNum; dims::Int = 1, mean = nothing,
                             amsk::Option{<:AbstractMatrix{<:Bool}} = nothing,
                             strict::Bool = false, kwargs...) where {F}
    assert_dims(dims)
    assert_partial_fittable(ce.me, ce.w, "Covariance")
    @argcheck(isnothing(mean),
              ArgumentError("an available-case semi-covariance centres each asset on that asset's own observations, so it cannot take a centre fitted over the whole window. Pass `mean = nothing`, or clear `cvg`."))
    Xo, msk, mu, active, stale = coverage_valid_block(X, amsk, cvg.delist; dims = dims)
    Y = min.(Xo .- transpose(mu), zero(eltype(mu)))
    Y[.!msk] .= zero(eltype(Y))
    mski = Int.(msk)
    nu = transpose(mski) * mski
    corrected = partial_fit_corrected(ce.ce)
    cmsk = coverage_peel(cvg,
                         coverage_admission(cvg,
                                            CoverageCounts(nu, nothing, active, stale,
                                                           nothing), size(Xo, 1)), nu,
                         corrected, strict)
    M = transpose(Y) * Y
    V = shared_row_squares(cvg.pair_variance, eltype(M))
    # The counts are equal exactly where every asset has the same observations.
    if !isnothing(V) && !allequal(nu)
        V[] = own_row_entries!(transpose(abs2.(Y)) * mski, M, nu)
    end
    sigma = coverage_pair_covariance(n -> n - corrected, cvg.pair_variance,
                                     coverage_divide(M, nu, corrected, cmsk), V, nu)
    return coverage_correlation(f, sigma)
end
"""
    Statistics.cor(
        ce::Covariance,
        X::MatNum;
        dims::Int = 1,
        mean = nothing,
        kwargs...
    ) -> MatNum

Compute the correlation matrix with a [`Covariance`](@ref) estimator.

# Mathematical definition

```math
\\begin{align}
\\hat{\\mathbf{P}}_{ij} &= \\frac{\\hat{\\mathbf{\\Sigma}}_{ij}}{\\hat{\\sigma}_i \\hat{\\sigma}_j}\\,.
\\end{align}
```

Where:

  - ``\\hat{\\mathbf{P}}_{ij}``: The estimated correlation between assets ``i`` and ``j``.
  - $(math_dict[:Sigma_hat_ij])
  - $(math_dict[:sigma_hat_i])
  - ``\\hat{\\sigma}_j``: The estimated standard deviation of asset ``j``.

The `deviation` field of `ce` changes ``\\hat{\\mathbf{\\Sigma}}``. [`DownsideDeviation`](@ref) standardises the semi-covariance, so the diagonal is one and an off-diagonal entry is a downside correlation.

# Algorithm

 1. Get the centring vector `mu` and the inner estimator `cel` with [`covariance_centre_and_estimator`](@ref). When `mean` is `nothing`, `mu` comes from `ce.me`. Otherwise it comes from `mean`. When `ce.w` is not `nothing`, `ce.w` first gets to `ce.me` and `ce.ce` through [`factory`](@ref).
 2. Call `Statistics.cor(cel, X; dims = dims, mean = mu, kwargs...)`. Under [`DownsideDeviation`](@ref), first replace `X` with `min.(X .- mu, 0)`, and call the inner estimator with a zero mean.

[`coverage_covariance`](@ref) does these steps. It dispatches on the `deviation` and `cvg` fields of `ce`, so one method serves every moment algorithm.

# Arguments

  - $(arg_dict[:ce])

      + `ce.deviation::FullDeviation`: The [`FullDeviation`](@ref) moment algorithm gives the correlation matrix.
      + `ce.deviation::DownsideDeviation`: The [`DownsideDeviation`](@ref) moment algorithm gives the downside correlation matrix.

  - $(arg_dict[:X])

  - $(arg_dict[:dims])

  - $(arg_dict[:omean]) If it is `nothing`, the method computes it with `ce.me`.

  - `kwargs...`: More keyword arguments for the mean estimator and for the inner correlation estimator.

# Returns

  - $(ret_dict[:rho])

# Examples

```jldoctest
julia> X = [0.01 0.02; 0.03 0.04; 0.02 0.03];

julia> cor(Covariance(), X)
2×2 Matrix{Float64}:
 1.0  1.0
 1.0  1.0
```

# Related

  - [`Covariance`](@ref)
  - [`AbstractCovarianceEstimator`](@ref)
  - [`GeneralCovariance`](@ref)
  - [`FullDeviation`](@ref)
  - [`DownsideDeviation`](@ref)
  - [`cov(ce::Covariance, X::MatNum; dims::Int = 1, mean = nothing, kwargs...)`](@ref)
"""
function Statistics.cor(ce::Covariance, X::MatNum; dims::Int = 1, mean = nothing,
                        amsk::Option{<:AbstractMatrix{<:Bool}} = nothing, kwargs...)
    return coverage_covariance(Statistics.cor, ce, ce.cvg, X; dims = dims, mean = mean,
                               amsk = amsk, kwargs...)
end

export GeneralCovariance, Covariance
public covariance_fit_weights, assert_covariance_rows
