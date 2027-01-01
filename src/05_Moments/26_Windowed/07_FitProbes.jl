"""
    index_window_fields(x) -> Tuple
    index_window_fields(T::Type) -> Tuple

Return the names of the fields of `x`, or of the type `T`, that hold a window of indices or a mask.

A field is in the answer when it is the `window` of a windowed estimator and holds a vector. It is there too when it holds an estimator or an algorithm with such a field at any depth. The types of the fields decide the answer, because a `@concrete` type records the type of each value in a parameter. A generated function computes the tuple one time for each type, as [`estimator_fields`](@ref) does. A tree with no such window then costs nothing at run time. The walk does not enter a vector of estimators.

# Arguments

  - `x`: The estimator or the algorithm, or any other value, which gives the empty tuple.
  - `T`: The type of `x`.

# Returns

  - `fns::Tuple`: The names of the fields, in their order.

# Related

  - [`seen_windows`](@ref)
  - [`estimator_fields`](@ref)
"""
function index_window_fields(::Type{T}) where {T}
    if !(isconcretetype(T) &&
         T <: Union{AbstractEstimator, AbstractAlgorithm, StatsBase.CovarianceEstimator})
        return ()
    end
    return Tuple(f
                 for f in fieldnames(T)
                 if f === :window && fieldtype(T, f) <: VecInt ||
        !isempty(index_window_fields(fieldtype(T, f))))
end
@generated function index_window_fields(::T) where {T}
    return :($(index_window_fields(T)))
end
"""
    seen_windows(est, window::Option{<:Int_VecInt}, t::Integer, T::Integer; mean = nothing)

Cut each index window and each mask inside an estimator to the observations that one row of a variance series holds.

Row `t` of a variance series fits `est` on the observations of `window` among the first `t` of the `T` observations of the sample. An index window or a mask inside `est` states its observations by position. It can name an observation that the row does not hold yet. The function drops these positions. The fit of the row then reads the observations that the last row reads and that are seen. [`windowed_series_rows`](@ref) gives the same rule for `window`, the window of a windowed estimator at the root.

A window of a number of observations needs no cut. An estimator that holds no index window and no mask is returned as it is, with no work at run time. The last row holds each observation, so its estimator has no cut. It is thus the batch fit, with the error of the batch fit for a window that goes past the sample.

# Algorithm

 1. Find the fields to cut with [`index_window_fields`](@ref). When there is none, return `est`.
 2. Find the seen positions of the sample of `est` with [`seen_positions`](@ref), and cut `est` at them with [`cut_windows`](@ref). The row is a variance, so the walk starts from `Statistics.var`.

# Arguments

  - `est`: The estimator of the series.
  - $(arg_dict[:window]) `nothing` selects every observation.
  - `t`: The row of the series.
  - `T`: The number of observations of the sample.
  - `mean`: The `mean` keyword of the fit, or `nothing`.

# Returns

  - `est′`: The estimator of the row, `est` itself when nothing needs a cut, or `nothing` when a window that the fit reads holds no observation. The row has no fit then, and it is `NaN`.

# Related

  - [`cut_windows`](@ref)
  - [`index_window_fields`](@ref)
  - [`windowed_series_rows`](@ref)
  - [`variance_series(est, w::Option{<:ObsWeights}, window::Option{<:Int_VecInt}, X::MatNum, pnl::Option{<:AssetPanel})`](@ref)
"""
function seen_windows(est, window::Option{<:Int_VecInt}, t::Integer, T::Integer;
                      mean = nothing)
    return if isempty(index_window_fields(est))
        est
    else
        cut_windows(Statistics.var, est, seen_positions(window, 1:t),
                    length(windowed_series_rows(window, T)); mean = mean)
    end
end
"""
    seen_positions(window::Option{<:Integer}, seen::VecInt) -> UnitRange
    seen_positions(window::VecInt, seen::VecInt) -> VecInt
    seen_positions(window::AbstractVector{<:Bool}, seen::VecInt) -> UnitRange

Return the positions, in the sample that a window cuts, of the observations that one row of a variance series holds.

An estimator inside a windowed estimator reads the cut sample, so an index window of its own counts positions in that sample. An index window can be out of order. Take the window `[4, 1, 2]` at a row that has seen observations `1` and `2`. They are at the positions `2` and `3` of the cut sample of the last row.

# Algorithm

The method that Julia selects is the algorithm.

 1. `window` is `nothing` or an `Int`: the row keeps the last observations seen, and they fill the cut sample from its start. Return `1:n`, where `n` is the number that [`windowed_series_rows`](@ref) keeps.
 2. `window` is an index vector: return the positions of its entries that are in `seen`, in their order.
 3. `window` is a mask: the cut sample is in the order of the observations. Return `1:n`, where `n` is the number of `true` entries at `seen`.

# Arguments

  - $(arg_dict[:window]) `nothing` selects every observation.
  - `seen`: The positions that the row holds in the sample before the cut, in increasing order.

# Returns

  - `pos`: The positions in the cut sample, in increasing order.

# Related

  - [`seen_windows`](@ref)
  - [`cut_windows`](@ref)
"""
function seen_positions(window::Option{<:Integer}, seen::VecInt)
    return 1:length(windowed_series_rows(window, length(seen)))
end
function seen_positions(window::VecInt, seen::VecInt)
    return findall(p -> insorted(p, seen), window)
end
function seen_positions(window::AbstractVector{<:Bool}, seen::VecInt)
    return 1:count(view(window, seen))
end
"""
    cut_windows(verb, est, seen::VecInt, N::Integer; mean = nothing)
    cut_windows(verb, est::Union{WindowedExpectedReturns, WindowedCovariance, WindowedVariance,
                                 WindowedCoskewness, WindowedCokurtosis}, seen::VecInt,
                N::Integer; mean = nothing)

Cut each index window and each mask inside an estimator to the positions `seen` of its sample.

The row of the series holds the observations at `seen` alone, so the cut window counts positions among them.

# Algorithm

 1. Find the fields to cut with [`index_window_fields`](@ref). When there is none, or when `seen` holds all `N` positions, return `est`.
 2. A windowed estimator: find the positions of its cut sample that are seen with [`seen_positions`](@ref), and cut the inner estimator at them. Return the estimator with the cut inner estimator. In place of an index window or of a mask, it holds the numbers of its seen observations among `seen`. It keeps an integer window. Its fit takes `verb` of its inner estimator, so the walk passes `verb` on.
 3. Any other estimator: ask [`part_read`](@ref) for each field of step 1. Leave a field that the fit does not read as it is. Cut the value of each other field at `seen`, with the verb and the `mean` of the answer. Rebuild `est` with the cut values.
 4. Return `nothing` when a window that the fit reads holds no observation.

# Arguments

  - `verb`: The moment that the fit takes of `est`, see [`part_read`](@ref).
  - `est`: The estimator of the series, or the value of one of its fields.
  - `seen`: The positions that the row holds, among the `N` positions of the sample of `est`, in increasing order.
  - `N`: The number of observations that the last row gives to `est`.
  - `mean`: The `mean` keyword of the fit, or `nothing`.

# Returns

  - `est′`: The estimator of the row, `est` itself when nothing needs a cut, or `nothing` when the row has no fit.

# Related

  - [`seen_windows`](@ref)
  - [`seen_positions`](@ref)
  - [`part_read`](@ref)
"""
function cut_windows(verb::F, est, seen::VecInt, N::Integer; mean = nothing) where {F}
    fns = index_window_fields(est)
    if isempty(fns) || length(seen) == N
        return est
    end
    parts = map(fns) do f
        part = getfield(est, f)
        read = part_read(verb, est, f, mean)
        return if isnothing(read)
            part
        else
            cut_windows(first(read), part, seen, N; mean = last(read))
        end
    end
    return any(isnothing, parts) ? nothing : rebuild_struct(est, NamedTuple{fns}(parts))
end
function cut_windows(verb::F,
                     est::Union{WindowedExpectedReturns, WindowedCovariance,
                                WindowedVariance, WindowedCoskewness, WindowedCokurtosis},
                     seen::VecInt, N::Integer; mean = nothing) where {F}
    if isempty(index_window_fields(est)) || length(seen) == N
        return est
    end
    window = est.window
    pos = seen_positions(window, seen)
    inner = cut_windows(verb, getfield(est, 1), pos,
                        length(windowed_series_rows(window, N)); mean = mean)
    if isempty(pos) || isnothing(inner)
        return nothing
    end
    if isa(window, VecInt)
        # A mask gives its observations in their order, so the seen ones come first.
        window = searchsortedfirst.(Ref(seen), windowed_series_rows(window, N)[pos])
    end
    return rebuild_struct(est,
                          NamedTuple{(fieldname(typeof(est), 1), :window)}((inner, window)))
end
"""
    part_read(verb, est, name::Symbol, mean) -> Option{Tuple}
    part_read(verb, ce::Covariance, name::Symbol, mean) -> Option{Tuple}
    part_read(verb, ce::Union{GeneralCovariance, PortfolioOptimisersCovariance}, name::Symbol,
              mean) -> Option{Tuple}
    part_read(verb, ce::Union{CorrelationCovariance, ImpliedVolatility}, name::Symbol, mean)
        -> Option{Tuple}
    part_read(verb::typeof(Statistics.cor),
              ce::Union{AbstractRankCovarianceEstimator, LowerTailDependenceCovariance,
                        MutualInformationCovariance}, name::Symbol, mean) -> Option{Tuple}
    part_read(verb, me::Union{StandardDeviationExpectedReturns, VarianceExpectedReturns},
              name::Symbol, mean) -> Option{Tuple}
    part_read(verb, ce::TylerCovariance, name::Symbol, mean) -> Option{Tuple}
    part_read(verb, ce::SCovariance, name::Symbol, mean) -> Option{Tuple}

Answer how the fit of `verb` of an estimator reads one of its fields. The answer is the moment that the fit takes of the field, and the `mean` keyword that it gives to the field. It is `nothing` when the fit does not read the field.

It is the one rule of each walk over the parts of an estimator: [`parts_fit`](@ref), and [`cut_windows`](@ref) for a variance series. An estimator whose fit reads its parts in another way needs a method here alone.

The moment decides the answer. The covariance of a [`KendallCovariance`](@ref) reads the deviations of its `ve`. Its correlation reads the observation weights of `ve` and fits nothing of it. The estimator that takes that correlation can be far from it, with a [`WindowedCovariance`](@ref) or a [`PortfolioOptimisersCovariance`](@ref) between the two. Each walk thus carries the moment from an estimator to its field.

The walks read no value of the centre, only whether there is one. Zero thus stands for a centre that the fit computes.

# Algorithm

The method that Julia selects is the algorithm.

 1. Any other estimator: the fit gives the `mean` of the caller to each part. It takes the variance of a field `ve`, the mean of a field `me` and the covariance of each other field. It reads `me` when that `mean` is `nothing`, or when [`reads_me_beside_mean`](@ref) answers `true`. Its correlation is that of its covariance, so the two read the same fields.
 2. A [`Covariance`](@ref) reads `me` when the caller gives no `mean`. It gives its centre to `ce`. It takes the correlation of `ce` for a correlation, and the covariance otherwise.
 3. A [`GeneralCovariance`](@ref) or a [`PortfolioOptimisersCovariance`](@ref) takes the same moments of `ce`, with the `mean` of the caller.
 4. A [`CorrelationCovariance`](@ref) or an [`ImpliedVolatility`](@ref) takes the correlation of its `ce` for each moment. The regression in the `predictor` of an `ImpliedVolatility` fits short blocks of rows, and a window in it counts the rows of one block. A walk over the sample thus does not read the `predictor`.
 5. The correlation of a rank, lower tail or mutual information estimator does not read `ve`.
 6. A [`StandardDeviationExpectedReturns`](@ref) or a [`VarianceExpectedReturns`](@ref) takes the variance of its `ce`.
 7. A [`TylerCovariance`](@ref) reads `me` when the caller gives no `mean`. It gives no `mean` to `ve`, which then reads its own `me`.
 8. An [`SCovariance`](@ref) reads `me` when the caller gives no `mean`. It gives a fixed centre to the start in `alg`, from the caller or from `me`. With no fixed centre, it gives none.

A windowed estimator has no method, because each walk has a method of its own for it, which cuts the rows.

# Arguments

  - `verb`: The moment that the fit takes of `est`, which is `Statistics.var`, `Statistics.cov`, `Statistics.cor` or `Statistics.mean`.
  - `est`, `ce`, `me`: The estimator that holds the field.
  - `name`: The name of the field.
  - `mean`: The `mean` keyword that the caller gives, or `nothing`.

# Returns

  - `read::Option{Tuple}`: The moment that the fit takes of the field, and the `mean` keyword that the field gets. It is `nothing` when the fit does not read the field.

# Related

  - [`parts_fit`](@ref)
  - [`cut_windows`](@ref)
  - [`reads_me_beside_mean`](@ref)
"""
function part_read(::Any, est, name::Symbol, mean)
    return if name === :me
        isnothing(mean) || reads_me_beside_mean(est) ? (Statistics.mean, mean) : nothing
    else
        (name === :ve ? Statistics.var : Statistics.cov), mean
    end
end
function part_read(verb, ::Covariance, name::Symbol, mean)
    return if name === :me
        isnothing(mean) ? (Statistics.mean, nothing) : nothing
    else
        matrix_verb(verb), something(mean, 0)
    end
end
function part_read(verb, ::Union{GeneralCovariance, PortfolioOptimisersCovariance},
                   ::Symbol, mean)
    return matrix_verb(verb), mean
end
function part_read(::Any, ::Union{CorrelationCovariance, ImpliedVolatility}, name::Symbol,
                   mean)
    return name === :predictor ? nothing : (Statistics.cor, mean)
end
function part_read(::typeof(Statistics.cor),
                   ::Union{AbstractRankCovarianceEstimator, LowerTailDependenceCovariance,
                           MutualInformationCovariance}, name::Symbol, mean)
    return name === :ve ? nothing : (Statistics.cov, mean)
end
function part_read(::Any,
                   ::Union{StandardDeviationExpectedReturns, VarianceExpectedReturns},
                   ::Symbol, mean)
    return Statistics.var, mean
end
"""
    matrix_verb(verb) -> typeof(Statistics.cov)
    matrix_verb(verb::typeof(Statistics.cor)) -> typeof(Statistics.cor)

Return the matrix moment that an estimator takes of its inner estimator, when it passes its own matrix moment on.

The variance of such an estimator is the diagonal of its covariance, so each moment but a correlation takes the covariance.

# Arguments

  - `verb`: The moment that the fit takes of the outer estimator.

# Returns

  - `verb′`: `Statistics.cor` for a correlation, and `Statistics.cov` otherwise.

# Related

  - [`part_read`](@ref)
"""
function matrix_verb(::Any)
    return Statistics.cov
end
function matrix_verb(::typeof(Statistics.cor))
    return Statistics.cor
end
function covers_an_asset(est::Union{WindowedVariance, WindowedCovariance}, X::MatNum,
                         pnl::Option{<:AssetPanel}; dims::Int = 1,
                         iv::Option{<:MatNum} = nothing, kwargs...)
    return windowed_probe(covers_an_asset, est, X, pnl; dims = dims, iv = iv, kwargs...)
end
"""
    windowed_probe(probe, est::Union{WindowedVariance, WindowedCovariance}, X::MatNum,
                   pnl::Option{<:AssetPanel}; dims::Int = 1, iv::Option{<:MatNum} = nothing,
                   kwargs...) -> Bool

Ask a question about the fit of the inner estimator of a windowed estimator on the rows of its window.

The panel methods of `cov` and `var` cut the window before they call the inner estimator. The probe thus reads the rows that the inner fit reads.

# Arguments

  - `probe`: The question, [`covers_an_asset`](@ref), [`fits_a_variance`](@ref) or [`fits_a_correlation`](@ref).
  - `est`: The windowed estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:dims])
  - `iv`: Implied volatility surface of the sample, or `nothing`.
  - `kwargs...`: The other keywords of the fit.

# Returns

  - `flag::Bool`: The answer for the inner estimator.

# Related

  - [`covers_an_asset`](@ref)
  - [`fits_a_variance`](@ref)
  - [`fits_a_correlation`](@ref)
  - [`windowed_keywords`](@ref)
"""
function windowed_probe(probe, est::Union{WindowedVariance, WindowedCovariance}, X::MatNum,
                        pnl::Option{<:AssetPanel}; dims::Int = 1,
                        iv::Option{<:MatNum} = nothing, kwargs...)
    win = get_window(est.window, X, dims)
    return probe(getfield(est, 1), windowed_rows(X, win, dims),
                 windowed_panel(pnl, win, X, dims); dims = dims,
                 iv = windowed_rows(iv, win, dims),
                 windowed_keywords(win, dims; kwargs...)...)
end
"""
    covers_an_asset(est::StatsBase.CovarianceEstimator, X::MatNum, pnl::Option{<:AssetPanel};
                    dims::Int = 1, amsk::Option{<:AbstractMatrix{<:Bool}} = nothing,
                    kwargs...) -> Bool
    covers_an_asset(est::Union{WindowedVariance, WindowedCovariance}, X::MatNum,
                    pnl::Option{<:AssetPanel}; dims::Int = 1, iv::Option{<:MatNum} = nothing,
                    kwargs...) -> Bool
    covers_an_asset(est::Union{PortfolioOptimisersCovariance, ThresholdedCovariance,
                               GraphicalLassoCovariance},
                    X::MatNum, pnl::Option{<:AssetPanel}; kwargs...) -> Bool
    covers_an_asset(est::CorrelationCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                    kwargs...) -> Bool
    covers_an_asset(est::GeodesicShrinkageCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                    kwargs...) -> Bool
    covers_an_asset(est::ImpliedVolatility, X::MatNum, pnl::Option{<:AssetPanel};
                    dims::Int = 1, amsk::Option{<:AbstractMatrix{<:Bool}} = nothing,
                    kwargs...) -> Bool
    covers_an_asset(est::BlockDiagonalCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                    dims::Int = 1, amsk::Option{<:AbstractMatrix{<:Bool}} = nothing,
                    groups::Option{<:AbstractVecOrMat{<:Integer}} = nothing,
                    kwargs...) -> Bool

Answer whether the panel method of `Statistics.cov` of `est` can fit the window `X`, where a plain estimator refuses a window that covers no asset.

[`fits_a_variance`](@ref) reads the answer for a variance series, so the series writes a `NaN` row for such a window and does not raise. The answer follows the panel method of `cov`, so it is the rule of [`coverage_mask`](@ref) on the window that the innermost plain estimator fits:

  - A mask-aware estimator, by [`reads_active_mask`](@ref), reads the window itself, so the answer is `true`.
  - A plain estimator reads the window as [`coverage_keyword_reduction`](@ref) does. The answer is `true` when [`coverage_keyword_flags`](@ref) flags an asset. In a call with `groups`, each moment estimator that it holds and that the fit reads must also have a fit on those assets. [`parts_fit`](@ref) states the rule and its exceptions. A [`Covariance`](@ref), a [`GeneralCovariance`](@ref) and an [`ImpliedVolatility`](@ref) over a [`BlockDiagonalCovariance`](@ref) are examples.
  - A [`WindowedVariance`](@ref) or a [`WindowedCovariance`](@ref) cuts `X`, `pnl`, `iv` and the masks to its window, as its panel method of `cov` does, and asks its inner estimator.
  - A [`PortfolioOptimisersCovariance`](@ref), a [`GeodesicShrinkageCovariance`](@ref), a [`ThresholdedCovariance`](@ref) and a [`GraphicalLassoCovariance`](@ref) give the window to their inner estimator without change, so they ask it. A [`CorrelationCovariance`](@ref) takes the correlation of its inner estimator, so it asks [`fits_a_correlation`](@ref) of it.
  - An [`ImpliedVolatility`](@ref) is a plain estimator. Its inner estimator can read a Panel Field, by [`reads_panel_fields`](@ref). It then asks [`fits_a_correlation`](@ref) of that estimator on the covered assets, with their part of the panel.
  - A [`BlockDiagonalCovariance`](@ref) asks its inner estimator too. With `links = nothing`, the answer is `false` when no asset has a Known Group at the last observation, because the fit throws there.

# Arguments

  - `est`: The variance estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:dims])
  - $(arg_dict[:cvg_active_mask])
  - `iv`: Implied volatility surface of the window, or `nothing`.
  - $(arg_dict[:known_group_codes])
  - `kwargs...`: The other keywords of the fit.

# Returns

  - `flag::Bool`: `true` when the fit has an asset to fit.

# Related

  - [`fits_a_variance`](@ref)
  - [`fits_a_correlation`](@ref)
  - [`parts_fit`](@ref)
  - [`panel_series_row`](@ref)
  - [`coverage_flags`](@ref)
  - [`reads_active_mask`](@ref)
"""
function covers_an_asset(est::StatsBase.CovarianceEstimator, X::MatNum,
                         pnl::Option{<:AssetPanel}; dims::Int = 1,
                         amsk::Option{<:AbstractMatrix{<:Bool}} = nothing, kwargs...)
    return reads_active_mask(est) || parts_fit(Statistics.cov, est,
                                               coverage_keyword_flags(est, X, pnl, dims, amsk; kwargs...), X, dims;
                                               kwargs...)
end
"""
    fits_a_variance(est::StatsBase.CovarianceEstimator, X::MatNum, pnl::Option{<:AssetPanel};
                    kwargs...) -> Bool
    fits_a_variance(est::Union{WindowedVariance, WindowedCovariance}, X::MatNum,
                    pnl::Option{<:AssetPanel}; kwargs...) -> Bool
    fits_a_variance(est::Union{ThresholdedCovariance, OffDiagonalGraphicalLasso}, X::MatNum,
                    pnl::Option{<:AssetPanel}; kwargs...) -> Bool
    fits_a_variance(est::BlockDiagonalCovariance, X::MatNum, pnl::Option{<:AssetPanel};
                    groups = nothing, kwargs...) -> Bool

Answer whether `Statistics.var` of `est` has a fit on the window `X`.

[`covers_an_asset`](@ref) asks whether the covariance has one. The two answers differ where the variance is not read off that covariance. A [`BlockDiagonalCovariance`](@ref) with `links = nothing` has no covariance in a window with no Known Group, and its variances are those of its inner estimator. A variance series asks this question, so its last row is `var` of the same rows.

# Algorithm

The method that Julia selects is the algorithm.

 1. An estimator whose variance is the diagonal of its covariance, or a leaf: return [`covers_an_asset`](@ref).
 2. A windowed estimator, whose variance is that of its inner estimator: ask the inner estimator with [`windowed_probe`](@ref).
 3. A [`ThresholdedCovariance`](@ref) or an [`OffDiagonalGraphicalLasso`](@ref), whose variance is that of its inner estimator too: ask its inner estimator.
 4. A [`BlockDiagonalCovariance`](@ref): ask its inner estimator, with no `groups`.

# Arguments

  - `est`: The variance estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - `groups`: The codes of the Known Groups, which no variance reads.
  - `kwargs...`: Keywords of the fit, with `dims`.

# Returns

  - `flag::Bool`: `true` when the variance has an asset to fit.

# Related

  - [`covers_an_asset`](@ref)
  - [`wrapper_series_row`](@ref)
  - [`windowed_series_row`](@ref)
"""
function fits_a_variance(est::StatsBase.CovarianceEstimator, X::MatNum,
                         pnl::Option{<:AssetPanel}; kwargs...)
    return covers_an_asset(est, X, pnl; kwargs...)
end
function fits_a_variance(est::Union{WindowedVariance, WindowedCovariance}, X::MatNum,
                         pnl::Option{<:AssetPanel}; kwargs...)
    return windowed_probe(fits_a_variance, est, X, pnl; kwargs...)
end
"""
    fits_a_correlation(est::StatsBase.CovarianceEstimator, X::MatNum,
                       pnl::Option{<:AssetPanel}; kwargs...) -> Bool
    fits_a_correlation(est::Union{WindowedVariance, WindowedCovariance}, X::MatNum,
                       pnl::Option{<:AssetPanel}; kwargs...) -> Bool
    fits_a_correlation(est::PortfolioOptimisersCovariance, X::MatNum,
                       pnl::Option{<:AssetPanel}; kwargs...) -> Bool
    fits_a_correlation(est::Union{Covariance, GeneralCovariance,
                                  AbstractRankCovarianceEstimator,
                                  LowerTailDependenceCovariance,
                                  MutualInformationCovariance}, X::MatNum,
                       pnl::Option{<:AssetPanel}; dims::Int = 1,
                       amsk::Option{<:AbstractMatrix{<:Bool}} = nothing, kwargs...) -> Bool

Answer whether `Statistics.cor` of `est` has a fit on the window `X`.

[`covers_an_asset`](@ref) asks whether the covariance has one. The two answers differ where the correlation reads fewer parts than the covariance. The covariance of a [`KendallCovariance`](@ref) reads the deviations of its `ve`, and its correlation does not. A [`CorrelationCovariance`](@ref) or an [`ImpliedVolatility`](@ref) takes the correlation of its inner estimator, so it asks this question.

# Algorithm

The method that Julia selects is the algorithm.

 1. Any other estimator: its correlation is that of its covariance. Return [`covers_an_asset`](@ref).
 2. A windowed estimator: ask the inner estimator with [`windowed_probe`](@ref).
 3. A [`PortfolioOptimisersCovariance`](@ref): ask its inner estimator.
 4. A [`Covariance`](@ref), a [`GeneralCovariance`](@ref), or a rank, lower tail or mutual information estimator: ask each part that the correlation reads with [`parts_fit`](@ref). The probe is on the assets that [`coverage_keyword_flags`](@ref) flags.

# Arguments

  - `est`: The covariance estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:pnl_moment])
  - $(arg_dict[:dims])
  - $(arg_dict[:cvg_active_mask])
  - `kwargs...`: The other keywords of the fit.

# Returns

  - `flag::Bool`: `true` when the correlation has an asset to fit.

# Related

  - [`covers_an_asset`](@ref)
  - [`fits_a_variance`](@ref)
  - [`part_read`](@ref)
"""
function fits_a_correlation(est::StatsBase.CovarianceEstimator, X::MatNum,
                            pnl::Option{<:AssetPanel}; kwargs...)
    return covers_an_asset(est, X, pnl; kwargs...)
end
function fits_a_correlation(est::Union{WindowedVariance, WindowedCovariance}, X::MatNum,
                            pnl::Option{<:AssetPanel}; kwargs...)
    return windowed_probe(fits_a_correlation, est, X, pnl; kwargs...)
end
function fits_a_correlation(est::PortfolioOptimisersCovariance, X::MatNum,
                            pnl::Option{<:AssetPanel}; kwargs...)
    return fits_a_correlation(library_covariance_estimator(est.ce), X, pnl; kwargs...)
end
function fits_a_correlation(est::Union{Covariance, GeneralCovariance,
                                       AbstractRankCovarianceEstimator,
                                       LowerTailDependenceCovariance,
                                       MutualInformationCovariance}, X::MatNum,
                            pnl::Option{<:AssetPanel}; dims::Int = 1,
                            amsk::Option{<:AbstractMatrix{<:Bool}} = nothing, kwargs...)
    return reads_active_mask(est) || parts_fit(Statistics.cor, est,
                                               coverage_keyword_flags(est, X, pnl, dims, amsk; kwargs...), X, dims;
                                               kwargs...)
end
"""
    parts_fit(verb, est, flags::BitVector, X::MatNum, dims::Int; kwargs...) -> Bool
    parts_fit(verb, est, X::MatNum, dims::Int; kwargs...) -> Bool
    parts_fit(verb, me::WindowedExpectedReturns, X::MatNum, dims::Int;
              iv::Option{<:MatNum} = nothing, kwargs...) -> Bool

Answer whether a plain estimator, and each estimator that it holds, has a fit on the covered assets of a window.

A plain estimator gives the codes `groups` of the Known Groups to the estimators in its fields. One of them can be a [`BlockDiagonalCovariance`](@ref) with `links = nothing`, which has no covariance where no asset has a Known Group. The window then has no fit, although its returns are finite.

Only `groups` can give such a window. A call with no `groups` thus reads the flags alone, and it pays for no walk.

The question is on the fields that the fit of `verb` reads, and on the moment that it takes of each, by [`part_read`](@ref).

# Algorithm

 1. With `flags`: return `false` when no asset is covered. Return `true` when the call has no `groups`. Otherwise cut `X` and the keywords to the covered assets with [`coverage_keyword_columns`](@ref), and take step 2.
 2. With no `flags`: ask each field of `est` that the fit reads with [`part_fits`](@ref), with the moment and the `mean` that [`part_read`](@ref) gives.
 3. A [`WindowedExpectedReturns`](@ref) fits the rows of its window. Cut `X` and the keywords to them, and ask its `me`.

# Arguments

  - `verb`: The moment that the fit takes of `est`, see [`part_read`](@ref).
  - `est`, `me`: The estimator that holds the others.
  - `flags`: The flag of each covered asset, from [`coverage_keyword_flags`](@ref).
  - $(arg_dict[:X])
  - $(arg_dict[:dims])
  - `mean`: The centre that the caller gives, or `nothing`.
  - `iv`: Implied volatility surface of the window, or `nothing`.
  - `kwargs...`: The keywords of the fit.

# Returns

  - `flag::Bool`: `true` when the window has a fit.

# Related

  - [`covers_an_asset`](@ref)
  - [`part_fits`](@ref)
  - [`part_read`](@ref)
"""
function parts_fit(verb::F, est, flags::BitVector, X::MatNum, dims::Int;
                   kwargs...)::Bool where {F}
    # The names of the keywords are in their type, so the compiler decides the second test.
    return if !any(flags) || !haskey(kwargs, :groups)
        any(flags)
    else
        _, Xc, kw = coverage_keyword_columns(coverage_sentinel(flags), X, dims; kwargs...)
        parts_fit(verb, est, Xc, dims; kw...)
    end
end
function parts_fit(verb::F, est::T, X::MatNum, dims::Int; mean = nothing,
                   kwargs...)::Bool where {F, T}
    fits = ntuple(Val(fieldcount(T))) do i
        read = part_read(verb, est, fieldname(T, i), mean)
        return isnothing(read) ||
               part_fits(first(read), getfield(est, i), X, dims; mean = last(read),
                         kwargs...)
    end
    return all(fits)
end
function parts_fit(verb::F, me::WindowedExpectedReturns, X::MatNum, dims::Int;
                   iv::Option{<:MatNum} = nothing, kwargs...)::Bool where {F}
    win = get_window(me.window, X, dims)
    return part_fits(verb, me.me, windowed_rows(X, win, dims), dims;
                     iv = windowed_rows(iv, win, dims),
                     windowed_keywords(win, dims; kwargs...)...)
end
"""
    reads_me_beside_mean(est) -> Bool
    reads_me_beside_mean(ce::AbstractCovarianceEstimator) -> Bool
    reads_me_beside_mean(ce::SmythBrobyCovariance) -> Bool

Answer whether the fit of `est` reads its field `me` also when the caller gives a `mean`.

A covariance estimator fits at the `mean` of its caller and does not fit its `me`, so the answer is `false`. A [`SmythBrobyCovariance`](@ref) fits its `me` in each call. An expected returns estimator that holds another one fits it too, such as a [`ShrunkExpectedReturns`](@ref) or an [`ExcessExpectedReturns`](@ref).

# Arguments

  - `est`, `ce`: The estimator that holds the field `me`.

# Returns

  - `flag::Bool`: `true` when the fit always reads `me`.

# Related

  - [`part_read`](@ref)
"""
function reads_me_beside_mean(::Any)::Bool
    return true
end
function reads_me_beside_mean(::AbstractCovarianceEstimator)::Bool
    return false
end
function reads_me_beside_mean(::SmythBrobyCovariance)::Bool
    return true
end
"""
    part_fits(verb, ce::AbstractCovarianceEstimator, X::MatNum, dims::Int; kwargs...) -> Bool
    part_fits(verb::typeof(Statistics.var), ce::AbstractCovarianceEstimator, X::MatNum,
              dims::Int; kwargs...) -> Bool
    part_fits(verb::typeof(Statistics.cor), ce::AbstractCovarianceEstimator, X::MatNum,
              dims::Int; kwargs...) -> Bool
    part_fits(verb, me::AbstractExpectedReturnsEstimator, X::MatNum, dims::Int; kwargs...)
        -> Bool
    part_fits(verb, part, X::MatNum, dims::Int; kwargs...) -> Bool

Ask one field of a plain estimator whether its `verb` has a fit on the window `X`.

A covariance estimator of the library answers the question of the moment: [`fits_a_variance`](@ref) for a variance, [`fits_a_correlation`](@ref) for a correlation, and [`covers_an_asset`](@ref) for a covariance. An expected returns estimator asks its own fields with [`parts_fit`](@ref). Each other value is not asked, and the answer is `true`. An estimator of another package is such a value. The prior in a [`PriorExpectedReturns`](@ref) is one too, although it can hold a [`BlockDiagonalCovariance`](@ref). A row with no Known Group then raises the error of that fit.

# Arguments

  - `verb`: The moment that the fit takes of the field, see [`part_read`](@ref).
  - `ce`, `me`, `part`: The value of the field.
  - $(arg_dict[:X])
  - $(arg_dict[:dims])
  - `kwargs...`: The keywords of the fit.

# Returns

  - `flag::Bool`: `true` when the field has a fit.

# Related

  - [`parts_fit`](@ref)
"""
function part_fits(::Any, ce::AbstractCovarianceEstimator, X::MatNum, dims::Int;
                   kwargs...)::Bool
    return covers_an_asset(ce, X, nothing; dims = dims, kwargs...)
end
function part_fits(::typeof(Statistics.var), ce::AbstractCovarianceEstimator, X::MatNum,
                   dims::Int; kwargs...)::Bool
    return fits_a_variance(ce, X, nothing; dims = dims, kwargs...)
end
function part_fits(::typeof(Statistics.cor), ce::AbstractCovarianceEstimator, X::MatNum,
                   dims::Int; kwargs...)::Bool
    return fits_a_correlation(ce, X, nothing; dims = dims, kwargs...)
end
function part_fits(verb::F, me::AbstractExpectedReturnsEstimator, X::MatNum, dims::Int;
                   kwargs...)::Bool where {F}
    return parts_fit(verb, me, X, dims; kwargs...)
end
function part_fits(::Any, ::Any, ::MatNum, ::Int; kwargs...)::Bool
    return true
end
