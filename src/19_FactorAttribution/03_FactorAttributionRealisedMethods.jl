"""
    attribution_net_returns(w::VecNum, X::MatNum, fees::Option{<:Fees}, strict::Bool,
                            amsk::Option{<:AbstractMatrix{Bool}} = nothing;
                            nx::Option{<:Union{VecStr, VecInt}} = nothing)

Return the net portfolio return series over the finite entries of the asset returns.

A point-in-time panel carries a `NaN` at every `(observation, asset)` pair where the asset is inactive: before it lists, after it delists, and at a non-investable asset's whole column. `0 * NaN` is `NaN`, so a zero weight does not remove a `NaN` from the product `X * w`. The series is therefore formed over the finite entries.

A pair with a zero weight contributes nothing whatever it holds, and no message names it. A pair with a non-zero weight and a non-finite return splits by the active mask `amsk`. An active pair is a holiday: the asset is listed and its price does not move, so its return is exactly zero, and the pair fills zero with no message. An inactive pair is a holding with no return to earn. After a delisting its return can be as low as `-100 %`, so a zero there is an assumption the caller must see, and the pair takes the library's strictness policy through [`strict_diagnostic`](@ref). By default a warning names the observations and the assets, and the pair contributes zero. Under `strict`, an `ArgumentError` names them instead. Without a mask no pair is known to be a holiday, so every held pair with a non-finite return takes the policy. Under a walk-forward the held pairs after a delisting carry a zero weight already, so the default is silent there.

# Mathematical definition

```math
\\begin{align}
\\tilde{x}_{ti} &= \\begin{cases} x_{ti} & x_{ti} \\text{ finite}\\,, \\\\ 0 & \\text{otherwise}\\,. \\end{cases}
\\end{align}
```

The series is the net series [`calc_net_returns`](@ref) forms from ``\\tilde{\\mathbf{X}}`` and ``\\boldsymbol{w}``. A panel with no non-finite entry gives ``\\tilde{\\mathbf{X}} = \\mathbf{X}``.

Where:

  - ``x_{ti}``, ``\\tilde{x}_{ti}``: Return of asset ``i`` at observation ``t``, and its finite part, the entries of ``\\mathbf{X}`` and ``\\tilde{\\mathbf{X}}``.
  - $(math_dict[:w_port])

# Arguments

  - `w`: Portfolio weights.
  - `X`: Asset returns, `observations × assets`.
  - `fees`: Fees the net series is formed against, or `nothing`.
  - `strict`: Whether a non-finite return at an inactive held pair raises rather than warns.
  - `amsk`: The active mask of the asset returns, `observations × assets`, or `nothing` when the returns carry none.
  - `nx`: The name that the message gives to each column of `X`, a string or a position, or `nothing` for its position in `X`.

# Validation

  - Every inactive held pair of `X` is finite, else a warning naming the pairs is emitted, or an `ArgumentError` naming them is raised under `strict`. Without a mask the rule reads every held pair.

# Returns

  - `ret::VecNum`: The net portfolio return series, one entry per observation.

# Related

  - [`factor_attribution`](@ref)
  - [`attribution_investable_diagnostic`](@ref)
  - [`calc_net_returns`](@ref)
  - [`strict_diagnostic`](@ref)
  - [`held_gap_pairs`](@ref)
"""
function attribution_net_returns(w::VecNum, X::MatNum, fees::Option{<:Fees}, strict::Bool,
                                 amsk::Option{<:AbstractMatrix{Bool}} = nothing;
                                 nx::Option{<:Union{VecStr, VecInt}} = nothing)
    if all(isfinite, X)
        return calc_net_returns(w, X, fees)
    end
    held = filter(p -> isnothing(amsk) || !amsk[p[1], p[2]], held_gap_pairs(w, X))
    if !isempty(held)
        cols = unique(last.(held))
        assets = isnothing(nx) ? cols : nx[cols]
        strict_diagnostic("a factor attribution cannot decompose a holding that earns no return. Assets $(assets) carry a non-finite return at $(length(held)) held (observation, asset) pair(s) outside their active span, the first at observation $(first(held)[1]). Those pairs contribute zero to the net series, so the total understates the portfolio by whatever they earned. A pair inside the active span is a holiday and fills zero with no message, which only returns that carry an active mask can show. Pass `strict = true` to refuse instead, zero the weights over the observations the asset is inactive, or pass a weight history.",
                          strict; id = @log_id())
    end
    Y = attribution_finite(X)
    return calc_net_returns(w, Y, fees)
end
function factor_attribution(w::VecNum, pr::AbstractPriorResult, X::MatNum,
                            fees::Option{<:Fees} = nothing; strict::Bool = false,
                            nx::Option{<:Union{VecStr, VecInt}} = nothing,
                            kwargs...)::FactorAttributionResult
    assert_attribution_assets(w, length(pr.mu))
    ret = attribution_net_returns(w, X, fees, strict; nx = nx)
    return factor_attribution(w, pr, ret; strict = strict, nx = nx, kwargs...)
end
function factor_attribution(w::VecNum, pr::AbstractPriorResult, X::MatNum,
                            fees::Option{<:Fees}, window::Integer; strict::Bool = false,
                            nx::Option{<:Union{VecStr, VecInt}} = nothing, kwargs...)
    assert_attribution_assets(w, length(pr.mu))
    ret = attribution_net_returns(w, X, fees, strict; nx = nx)
    return factor_attribution(w, pr, ret, window; strict = strict, nx = nx, kwargs...)
end
function factor_attribution(w::VecNum, pr::AbstractPriorResult, X::MatNum, window::Integer;
                            kwargs...)
    return factor_attribution(w, pr, X, nothing, window; kwargs...)
end
function factor_attribution(w::VecNum, pr::AbstractPriorResult, rd::ReturnsResult,
                            fees::Option{<:Fees} = nothing; strict::Bool = false,
                            nx::Option{<:Union{VecStr, VecInt}} = nothing,
                            kwargs...)::FactorAttributionResult
    assert_attribution_assets(w, length(pr.mu))
    ret = attribution_net_returns(w, rd.X, fees, strict, panel_active_cells(rd.pnl);
                                  nx = nx)
    return factor_attribution(w, pr, ret; strict = strict, nx = nx, kwargs...)
end
function factor_attribution(w::VecNum, pr::AbstractPriorResult, rd::ReturnsResult,
                            fees::Option{<:Fees}, window::Integer; strict::Bool = false,
                            nx::Option{<:Union{VecStr, VecInt}} = nothing, kwargs...)
    assert_attribution_assets(w, length(pr.mu))
    ret = attribution_net_returns(w, rd.X, fees, strict, panel_active_cells(rd.pnl);
                                  nx = nx)
    return factor_attribution(w, pr, ret, window; strict = strict, nx = nx, kwargs...)
end
function factor_attribution(w::VecNum, pr::AbstractPriorResult, rd::ReturnsResult,
                            window::Integer; kwargs...)
    return factor_attribution(w, pr, rd, nothing, window; kwargs...)
end
function factor_attribution(res::AbstractOptimisationResult, pr::Option{<:Pr_RR},
                            rd::ReturnsResult;
                            nx::Option{<:Union{VecStr, VecInt}} = nothing,
                            kwargs...)::FactorAttributionResult
    # The caller's `rd` is on the universe of `res.w`, as a caller's `pr` is, so it takes
    # the same view the prior and the weights take, its Asset Panel with it. The view moves
    # each asset, so the names of a message take the same view.
    imsk, w, pr, fees, nx = result_investable_view(res, pr, nothing,
                                                   something(nx, eachindex(res.w)))
    return factor_attribution(w, pr, investable_returns_view(imsk, rd), fees; nx = nx,
                              kwargs...)
end
function factor_attribution(res::AbstractOptimisationResult, pr::Option{<:Pr_RR},
                            rd::ReturnsResult, window::Integer;
                            nx::Option{<:Union{VecStr, VecInt}} = nothing, kwargs...)
    imsk, w, pr, fees, nx = result_investable_view(res, pr, nothing,
                                                   something(nx, eachindex(res.w)))
    return factor_attribution(w, pr, investable_returns_view(imsk, rd), fees, window;
                              nx = nx, kwargs...)
end
function factor_attribution(W::VecNum_MatNum, pr::AbstractPriorResult, ret::VecNum;
                            strict::Bool = false,
                            nx::Option{<:Union{VecStr, VecInt}} = nothing,
                            kwargs...)::FactorAttributionResult
    rr, _ = attribution_prior_block(pr)
    attribution_investable_diagnostic(W, pr, strict; nx = nx)
    return attribution_realised_entry(W, attribution_block_arrays(rr, pr, nx), ret;
                                      kwargs...)
end
function factor_attribution(W::VecNum_MatNum, pr::AbstractPriorResult, ret::VecNum,
                            window::Integer; strict::Bool = false,
                            nx::Option{<:Union{VecStr, VecInt}} = nothing, kwargs...)
    rr, _ = attribution_prior_block(pr)
    attribution_investable_diagnostic(W, pr, strict; nx = nx)
    return attribution_rolling_entry(W, attribution_block_arrays(rr, pr, nx), ret, window;
                                     kwargs...)
end
function factor_attribution(pred::MultiPeriodPredictionResult, pr::AbstractPriorResult;
                            strict::Bool = false, kwargs...)::FactorAttributionResult
    W, ret = attribution_prediction_history(pred)
    rr, _ = attribution_prior_block(pr)
    attribution_investable_diagnostic(W, pr, strict)
    return attribution_realised_entry(W, attribution_block_arrays(rr, pr), ret;
                                      key = attribution_series_key(pred), kwargs...)
end
function factor_attribution(pred::MultiPeriodPredictionResult, pr::AbstractPriorResult,
                            window::Integer; strict::Bool = false, kwargs...)
    W, ret = attribution_prediction_history(pred)
    rr, _ = attribution_prior_block(pr)
    attribution_investable_diagnostic(W, pr, strict)
    return attribution_rolling_entry(W, attribution_block_arrays(rr, pr), ret, window;
                                     key = attribution_series_key(pred), kwargs...)
end
"""
$(DocStringExtensions.TYPEDEF)

The keywords of a realised bare-array method, split into those of the block and those of the decomposition.

This type is an implementation detail and is not intended for direct use. [`attribution_array_keywords`](@ref) makes it, and the realised bare-array methods of [`factor_attribution`](@ref) splat each field as keywords. The two bundles have one type, so a record names them.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`attribution_array_keywords`](@ref)
  - [`attribution_array_block`](@ref)
"""
@concrete struct ArrayKeywords
    """
    `blk`: The block keywords, which [`attribution_array_block`](@ref) takes.
    """
    blk
    """
    `entry`: The other keywords, which the entry of the decomposition takes.
    """
    entry
end
"""
    attribution_array_keywords(kwargs) -> ArrayKeywords

Split the keywords of a realised bare-array method into those of the block and those of the decomposition.

The block keywords describe the arrays, and [`attribution_array_block`](@ref) takes them. Every other keyword goes to [`attribution_realised_entry`](@ref) or [`attribution_rolling_entry`](@ref), whose keyword list is closed, so a misspelt keyword is refused there by name.

# Arguments

  - `kwargs`: The keywords the caller passed.

# Returns

  - `kw::ArrayKeywords`: The block keywords `blk`, among `lag`, `trim`, `rw`, `vs`, `fcb`, `unseen`, `observed`, `fam`, `h1` and `dc`, and the other keywords `entry`.

# Related

  - [`factor_attribution`](@ref)
  - [`attribution_array_block`](@ref)
"""
function attribution_array_keywords(kwargs)
    nt = values(kwargs)
    ks = filter(in((:lag, :trim, :rw, :vs, :fcb, :unseen, :observed, :fam, :h1, :dc)),
                keys(nt))
    return ArrayKeywords(NamedTuple{ks}(nt), Base.structdiff(nt, NamedTuple{ks}))
end
function factor_attribution(W::VecNum_MatNum, B::MatNum_Arr3Num, f::MatNum, eps::MatNum,
                            ret::VecNum; kwargs...)::FactorAttributionResult
    kw = attribution_array_keywords(kwargs)
    return attribution_realised_entry(W, attribution_array_block(B, f, eps; kw.blk...), ret;
                                      kw.entry...)
end
function factor_attribution(W::VecNum_MatNum, B::MatNum_Arr3Num, f::MatNum, eps::MatNum,
                            ret::VecNum, window::Integer; kwargs...)
    kw = attribution_array_keywords(kwargs)
    return attribution_rolling_entry(W, attribution_array_block(B, f, eps; kw.blk...), ret,
                                     window; kw.entry...)
end
"""
    attribution_prediction_history(pred::MultiPeriodPredictionResult)

Return the weight history and the net return series a cross-validation produced.

Each fold holds its own weights and its own net series, so the history is the folds stacked in order. A fold that recorded a Held Weights result carries its drifted path, and a fold that recorded none held its target weights for the whole fold.

# Arguments

  - `pred`: A multi-period prediction result.

# Returns

  - `W::MatNum`: The weight history, `observations × assets`.
  - `ret::VecNum`: The net portfolio return series.

# Related

  - [`factor_attribution`](@ref)
  - [`weight_path`](@ref)
  - [`MultiPeriodPredictionResult`](@ref)
"""
function attribution_prediction_history(pred::MultiPeriodPredictionResult)
    W = reduce(vcat, attribution_fold_weights(p) for p in pred.pred)
    ret = reduce(vcat, attribution_fold_returns(p) for p in pred.pred)
    return W, ret
end
"""
    attribution_fold_weights(pred::PredictionResult)

Return the weight history one fold of a cross-validation held.

A fold that recorded a Held Weights result returns its drifted path, and a fold that recorded none held its target weights over every observation of the fold.

# Arguments

  - `pred`: A single-fold prediction result.

# Returns

  - `W::MatNum`: The fold's weight history, `observations × assets`.

# Related

  - [`attribution_prediction_history`](@ref)
  - [`weight_path`](@ref)
"""
function attribution_fold_weights(pred::PredictionResult)
    return attribution_fold_weights(pred, pred.hw)
end
function attribution_fold_weights(pred::PredictionResult, hw::HeldWeightsResult)
    return weight_path(hw, pred.res.w)
end
function attribution_fold_weights(pred::PredictionResult, ::Nothing)
    return repeat(transpose(pred.res.w), length(attribution_fold_returns(pred)))
end
"""
    attribution_fold_returns(pred::PredictionResult)

Return the net return series one fold of a cross-validation produced.

# Arguments

  - `pred`: A single-fold prediction result.

# Returns

  - `ret::VecNum`: The fold's net portfolio return series.

# Related

  - [`attribution_prediction_history`](@ref)
  - [`PredictionResult`](@ref)
"""
function attribution_fold_returns(pred::PredictionResult)
    X = pred.rd.X
    return isa(X, VecVecNum) ? first(X) : X
end
"""
    attribution_unknown_kinds(rule::AbstractUnknownEntryRule) -> KindwiseUnknown
    attribution_unknown_kinds(rule::KindwiseUnknown) -> KindwiseUnknown

Return the rule of each kind of unknown entry.

A preset applies to every kind, so it is the rule of each kind, and the function puts it in both fields of a [`KindwiseUnknown`](@ref). A [`KindwiseUnknown`](@ref) holds the rule of each kind in a field already, so the function returns it.

# Arguments

  - `rule`: The rule for an unknown entry.

# Returns

  - `kinds::KindwiseUnknown`: The rule `unstated` for an entry the model does not state, and the rule `leverage` for the variance split of a Leverage-One Pair.

# Related

  - [`AbstractUnknownEntryRule`](@ref)
  - [`KindwiseUnknown`](@ref)
"""
function attribution_unknown_kinds(rule::AbstractUnknownEntryRule)
    return KindwiseUnknown(rule, rule)
end
function attribution_unknown_kinds(rule::KindwiseUnknown)
    return rule
end
"""
    attribution_block_arrays(rr::AbstractLoadingsRegressionResult, pr::AbstractPriorResult,
                             nx::Option{<:Union{VecStr, VecInt}} = nothing) -> AttributionBlock

Return a factor model block as the bare arrays a realised attribution reads.

The block states its histories through the reads of [`factor_attribution`](@ref), and this function takes each of them once, so a prior method and the bare-array method hand [`attribution_align`](@ref) the same fields.

# Arguments

  - `rr`: The factor model block.
  - `pr`: The prior result the block travels on, which carries the two return series of a block that stores none.
  - `nx`: The name of each asset in a message, a string or a position. `nothing` gives its position in the block.

# Returns

  - `blk::AttributionBlock`: The fields `B`, `f`, `eps`, `lag`, `rw`, `vs`, `fcb`, `unseen`, `no` and `fam`, from [`attribution_exposures`](@ref), [`attribution_factor_returns`](@ref), [`attribution_idiosyncratic_returns`](@ref), [`attribution_lag`](@ref), [`attribution_regression_weights`](@ref), [`attribution_idiosyncratic_variances`](@ref), [`attribution_family_basis`](@ref), [`attribution_unseen_rule`](@ref), [`attribution_observed_count`](@ref) and [`attribution_families`](@ref), the fields `h1` and `dc` from [`attribution_leverage_marks`](@ref) and [`attribution_dropped_columns`](@ref), and the row key `key` from [`attribution_row_key`](@ref). The field `nx` is the argument.

# Related

  - [`attribution_align`](@ref)
  - [`attribution_array_block`](@ref)
"""
function attribution_block_arrays(rr::AbstractLoadingsRegressionResult,
                                  pr::AbstractPriorResult,
                                  nx::Option{<:Union{VecStr, VecInt}} = nothing)
    return AttributionBlock(attribution_exposures(rr), attribution_factor_returns(rr, pr),
                            attribution_idiosyncratic_returns(rr, pr), attribution_lag(rr),
                            attribution_regression_weights(rr),
                            attribution_idiosyncratic_variances(rr),
                            attribution_family_basis(rr), attribution_unseen_rule(rr),
                            attribution_observed_count(rr), attribution_families(rr),
                            attribution_leverage_marks(rr), attribution_dropped_columns(rr),
                            attribution_row_key(rr), nx)
end
"""
    attribution_leverage_marks(rr::AbstractLoadingsRegressionResult) -> Nothing
    attribution_leverage_marks(rr::CrossSectionalFactorModel) -> Option{<:AbstractMatrix{Bool}}

Return the leverage-one mask of a factor model block, or `nothing`.

The mask is the `h1` field of the cross-sectional fit, `observations × assets`, on the rows of the idiosyncratic returns. A block that is not cross-sectional fits no design across the assets, so it marks no pair.

# Arguments

  - `rr`: The factor model block.

# Returns

  - `h1::Option{<:AbstractMatrix{Bool}}`: The leverage-one mask, or `nothing` when the block states none.

# Related

  - [`CrossSectionalRegression`](@ref)
  - [`attribution_leverage_split`](@ref)
"""
function attribution_leverage_marks(::AbstractLoadingsRegressionResult)::Nothing
    return nothing
end
function attribution_leverage_marks(rr::CrossSectionalFactorModel)
    return isnothing(rr.csr) ? nothing : rr.csr.h1
end
"""
    attribution_dropped_columns(rr::AbstractLoadingsRegressionResult) -> Nothing
    attribution_dropped_columns(rr::CrossSectionalFactorModel) -> Option{<:AbstractMatrix{Bool}}

Return the dropped-column mask of a factor model block, or `nothing`.

The mask is the `dc` field of the cross-sectional fit, `observations × estimated factors`, on the rows of the idiosyncratic returns. A block that is not cross-sectional fits no design across the assets, so it drops no column.

# Arguments

  - `rr`: The factor model block.

# Returns

  - `dc::Option{<:AbstractMatrix{Bool}}`: The dropped-column mask, or `nothing` when the block states none.

# Related

  - [`CrossSectionalRegression`](@ref)
  - [`attribution_error_pass`](@ref)
"""
function attribution_dropped_columns(::AbstractLoadingsRegressionResult)::Nothing
    return nothing
end
function attribution_dropped_columns(rr::CrossSectionalFactorModel)
    return isnothing(rr.csr) ? nothing : rr.csr.dc
end
"""
    attribution_marked_assets(h1::Nothing) -> Nothing
    attribution_marked_assets(h1::AbstractMatrix{Bool}) -> BitVector

Return the assets that the leverage-one mask marks at one row or more.

The predicted side reads one set of loadings and the moments of the whole fit. The factor covariance reads the factor returns of every row, and the factor return of a row where an asset is a Leverage-One Pair holds the own return of that asset. So the predicted split of an asset is not identified when the mask marks it at any row.

# Arguments

  - `h1`: The leverage-one mask, `observations × assets`, or `nothing`.

# Returns

  - `lev::Option{<:BitVector}`: `true` at every asset the mask marks at one row or more, or `nothing`.

# Related

  - [`attribution_leverage_marks`](@ref)
  - [`attribution_leverage_split`](@ref)
"""
function attribution_marked_assets(::Nothing)::Nothing
    return nothing
end
function attribution_marked_assets(h1::AbstractMatrix{Bool})
    return BitVector(vec(any(h1; dims = 1)))
end
"""
$(DocStringExtensions.TYPEDEF)

The marks of a rule for a Leverage-One Pair: the assets and the factors whose variance split an attribution does not identify.

[`attribution_leverage_split`](@ref) returns it, or `nothing` when the rule marks nothing. A rule for an unknown entry builds it in its own method of that verb, as the `# Interfaces` section of [`AbstractUnknownEntryRule`](@ref) states. So the type is the contract of the interface, and its constructor checks that the marks name an asset. [`attribution_leverage_nan`](@ref) reads it, and puts `NaN` in every variance number that the marks read. A caller reads the fields by name, as `lv.assets` or `(; assets, factors) = lv`.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    LeverageSplitResult(assets::AbstractVector{Bool}, factors::AbstractVector{Bool})
    LeverageSplitResult(; assets::AbstractVector{Bool}, factors::AbstractVector{Bool})

The positional constructor checks the values. The keyword constructor takes each field by name, with no default, and calls it.

## Validation

  - `assets` marks at least one asset. Otherwise, the constructor raises an `ArgumentError`, because a rule that marks nothing answers `nothing`.

# Examples

```jldoctest
julia> lv = PortfolioOptimisers.LeverageSplitResult(; assets = [false, true],
                                                    factors = [true, false, false]);

julia> (findall(lv.assets), findall(lv.factors))
([2], [1])

julia> PortfolioOptimisers.LeverageSplitResult([false, false], [true])
ERROR: ArgumentError: the marks of a Leverage-One Pair must name at least one asset: a rule that marks nothing answers `nothing`
[...]
```

# Related

  - [`attribution_leverage_split`](@ref)
  - [`attribution_leverage_nan`](@ref)
  - [`AbstractUnknownEntryRule`](@ref)
  - [`EntrywiseUnknown`](@ref)
"""
@concrete struct LeverageSplitResult <: AbstractResult
    """
    Whether the attribution marks each asset, `true` at every held asset whose variance split it does not identify.
    """
    assets
    """
    Whether the attribution marks each factor, `true` at every factor whose only member is a marked asset.
    """
    factors
    function LeverageSplitResult(assets::AbstractVector{Bool},
                                 factors::AbstractVector{Bool})
        @argcheck(any(assets),
                  ArgumentError("the marks of a Leverage-One Pair must name at least one asset: a rule that marks nothing answers `nothing`"))
        return new{typeof(assets), typeof(factors)}(assets, factors)
    end
end
function LeverageSplitResult(; assets::AbstractVector{Bool},
                             factors::AbstractVector{Bool})::LeverageSplitResult
    return LeverageSplitResult(assets, factors)
end
"""
    attribution_leverage_split(rule::ZeroUnknown, args...) -> Nothing
    attribution_leverage_split(rule::EntrywiseUnknown, lev::Nothing, args...) -> Nothing
    attribution_leverage_split(rule::EntrywiseUnknown, lev::AbstractVector{Bool}, w::VecNum,
                               M::MatNum) -> Option{<:LeverageSplitResult}
    attribution_leverage_split(rule::EntrywiseUnknown, h1::AbstractMatrix{Bool},
                               W::VecNum_MatNum, B::MatNum_Arr3Num)
        -> Option{<:LeverageSplitResult}

Return the assets and the factors whose variance split the attribution does not identify, or `nothing`.

A Leverage-One Pair has a direction of the design of its own. At its row the data identify only the sum of the factor return of that direction and the own return of the asset, so every own variance from zero upwards fits the data equally well. [`ZeroUnknown`](@ref) reads the split as fitted, so it marks nothing. [`EntrywiseUnknown`](@ref) marks every asset that the portfolio holds, by [`is_holding`](@ref) under its `tol`, at a row where the mask marks it, and every factor whose only member at that row is the asset.

The predicted method reads an asset mask and one set of loadings, through [`attribution_marked_assets`](@ref). The realised method reads the mask and the weights row by row.

# Arguments

  - `rule`: The rule for the variance split of a Leverage-One Pair.
  - `lev`: Assets the mask marks at one row or more.
  - `h1`: The leverage-one mask, `observations × assets`.
  - `w`: Portfolio weights.
  - `W`: Portfolio weights, or the weight history, `observations × assets`.
  - `M`: Loadings, `assets × factors`.
  - `B`: Loadings, or the exposure history, `assets × factors × observations`, zero at an inactive pair.

# Returns

  - `lv::Option{<:LeverageSplitResult}`: `nothing` when the portfolio holds no marked asset. Otherwise the asset mask `assets` and the factor mask `factors`.

# Related

  - [`KindwiseUnknown`](@ref)
  - [`attribution_sole_factors!`](@ref)
  - [`attribution_leverage_nan`](@ref)
"""
function attribution_leverage_split(::ZeroUnknown, args...)::Nothing
    return nothing
end
function attribution_leverage_split(::EntrywiseUnknown, ::Nothing, args...)::Nothing
    return nothing
end
function attribution_leverage_split(rule::EntrywiseUnknown, lev::AbstractVector{Bool},
                                    w::VecNum, M::MatNum)
    held = BitVector(lev .& is_holding.(w, rule.tol))
    if !any(held)
        return nothing
    end
    fac = falses(size(M, 2))
    for i in findall(held)
        attribution_sole_factors!(fac, M, i)
    end
    return LeverageSplitResult(held, fac)
end
function attribution_leverage_split(rule::EntrywiseUnknown, h1::AbstractMatrix{Bool},
                                    W::VecNum_MatNum, B::MatNum_Arr3Num)
    held = falses(size(h1, 2))
    fac = falses(size(B, 2))
    for t in axes(h1, 1)
        wt = attribution_weights(W, t)
        for i in findall(view(h1, t, :) .& is_holding.(wt, rule.tol))
            held[i] = true
            attribution_sole_factors!(fac, attribution_slice(B, t), i)
        end
    end
    return any(held) ? LeverageSplitResult(held, fac) : nothing
end
"""
    attribution_sole_factors!(fac::AbstractVector{Bool}, Bt::MatNum, i::Integer)

Mark every factor whose only member is asset `i`.

A member of a factor is an asset with a finite exposure to it that is not zero. A Leverage-One Pair of a one-hot family is the only member of its level, so the factor return of the level holds the own return of the asset.

# Arguments

  - `fac`: The factor mask, changed in place.
  - `Bt`: Exposures of one row, `assets × factors`.
  - `i`: The asset.

# Returns

  - `fac::AbstractVector{Bool}`: The factor mask.

# Related

  - [`attribution_leverage_split`](@ref)
"""
function attribution_sole_factors!(fac::AbstractVector{Bool}, Bt::MatNum, i::Integer)
    member(x) = isfinite(x) && !iszero(x)
    for k in axes(Bt, 2)
        if member(Bt[i, k]) && isone(count(member, view(Bt, :, k)))
            fac[k] = true
        end
    end
    return fac
end
"""
    attribution_leverage_nan(lv::Nothing, x) -> x
    attribution_leverage_nan(lv::LeverageSplitResult, x::Nothing) -> Nothing
    attribution_leverage_nan(lv::LeverageSplitResult, c::AttributionComponent)
        -> AttributionComponent
    attribution_leverage_nan(lv::LeverageSplitResult, bd::AttributionBreakdown)
        -> AttributionBreakdown
    attribution_leverage_nan(lv::LeverageSplitResult, abd::AssetAttributionBreakdown)
        -> AssetAttributionBreakdown
    attribution_leverage_nan(lv::LeverageSplitResult, afc::AssetFactorContribution)
        -> AssetFactorContribution

Return a part of an attribution with `NaN` in every variance number that reads the split of a held Leverage-One Pair.

The total return of the pair is identified, and the split between its systematic and its idiosyncratic part is not. A component of the portfolio loses its volatility, its volatility contribution, its variance share and its correlation. A factor row that `lv` marks loses its volatility contribution, its variance share and its correlation, and keeps the standalone volatility of the factor. An asset row that `lv` marks loses its systematic and its idiosyncratic volatility contribution, and keeps its total. Every mean keeps its value, because the own return has an expected value of zero, so the mean split is unbiased. `lv = nothing` changes nothing.

# Arguments

  - `lv`: The marks of [`attribution_leverage_split`](@ref), or `nothing`.
  - `x`, `c`, `bd`, `abd`, `afc`: The part of the attribution, or `nothing` for an axis the caller did not ask for.

# Returns

  - The part, with `NaN` in the numbers that read the split.

# Related

  - [`attribution_leverage_split`](@ref)
  - [`FactorAttributionResult`](@ref)
"""
function attribution_leverage_nan(::Nothing, x)
    return x
end
function attribution_leverage_nan(::LeverageSplitResult, ::Nothing)::Nothing
    return nothing
end
function attribution_leverage_nan(::LeverageSplitResult, c::AttributionComponent)
    nan = oftype(c.vol, NaN)
    return AttributionComponent(nan, nan, nan, c.mu_contrib, nan, c.mu_se)
end
function attribution_leverage_nan(lv::LeverageSplitResult, bd::AttributionBreakdown)
    m = lv.factors
    return AttributionBreakdown(bd.labels, bd.exposure, bd.exposure_std, bd.vol,
                                attribution_mask_nan(bd.corr, m),
                                attribution_mask_nan(bd.vol_contrib, m),
                                attribution_mask_nan(bd.pct_var, m), bd.mu, bd.mu_contrib,
                                bd.mu_se)
end
function attribution_leverage_nan(lv::LeverageSplitResult, abd::AssetAttributionBreakdown)
    m = lv.assets
    return rebuild_struct(abd,
                          (; sys_vol_contrib = attribution_mask_nan(abd.sys_vol_contrib, m),
                           idio_vol_contrib = attribution_mask_nan(abd.idio_vol_contrib, m)))
end
function attribution_leverage_nan(lv::LeverageSplitResult, afc::AssetFactorContribution)
    return AssetFactorContribution(attribution_mask_nan(afc.vol_contrib,
                                                        lv.assets .& transpose(lv.factors)),
                                   afc.mu_contrib)
end
"""
    attribution_mask_nan(A::AbstractArray, m::AbstractArray{Bool}) -> AbstractArray

Return `A` with `NaN` at every entry that `m` marks.

Each `NaN` takes the type of the entry it replaces.

# Arguments

  - `A`: The numbers.
  - `m`: The mask, the shape of `A`.

# Returns

  - `B::AbstractArray`: A copy of `A` with `NaN` at the marked entries.

# Related

  - [`attribution_leverage_nan`](@ref)
"""
function attribution_mask_nan(A::AbstractArray, m::AbstractArray{Bool})
    return map((x, b) -> b ? oftype(x, NaN) : x, A, m)
end
"""
    assert_attribution_variances(vs::AbstractMatrix, reg::AbstractMatrix{Bool},
                                 rw::AbstractMatrix, rows::AbstractVector{<:Integer},
                                 nx::Union{VecStr, VecInt}) -> nothing

Refuse a negative idiosyncratic variance that a standard error of a realised attribution reads.

A variance is not negative, so such an entry is a defect of the model that states it. The sandwich reads the variance of a pair of the regression whose weight is positive. Any other pair reads none, and a variance that the model does not state is `NaN`, so neither is refused.

# Arguments

  - `vs`: The aligned idiosyncratic variances, after the rule of the `unstated` kind.
  - `reg`: Whether each pair is in the regression: active, with a regression weight that is not zero.
  - `rw`: The aligned regression weights.
  - `rows`: The rows of the caller's return series that the aligned observations describe.
  - `nx`: The name of each asset. A method on an optimisation result gives the names of the assets that its Investable Mask keeps. The message then names the asset of the caller.

# Validation

  - `vs[t, i] >= 0` or `vs[t, i]` is `NaN` at every pair that the sandwich reads, else a `DomainError` names the observation of the return series and the asset.

# Returns

  - `nothing`.

# Related

  - [`attribution_standard_errors`](@ref)
  - [`attribution_error_pass`](@ref)
"""
function assert_attribution_variances(vs::AbstractMatrix, reg::AbstractMatrix{Bool},
                                      rw::AbstractMatrix, rows::AbstractVector{<:Integer},
                                      nx::Union{VecStr, VecInt})::Nothing
    for k in eachindex(IndexCartesian(), vs, reg, rw)
        v = vs[k]
        @argcheck(!(v < zero(v) && reg[k] && rw[k] > zero(rw[k])),
                  DomainError(v,
                              "the idiosyncratic variance at observation $(rows[k[1]]) of the return series and asset $(nx[k[2]]) is negative, and a standard error reads it. A variance is not negative: correct the entry, or state `NaN` where the variance is unknown."))
    end
    return nothing
end
"""
    attribution_error_pass(s2::AbstractMatrix, g::MatNum, al::AlignedAttributionBlock,
                           red::ErrorRegressionBasis, fam::Option{<:VecStr}, s1::Number)
        -> AttributionErrorsResult

Return the standard errors of the mean return contributions for one matrix of idiosyncratic variances.

The sandwich of each observation reads `s2`, and the function sums it over the observations through the portfolio exposure. It reads the return map ``\\mathbf{L}_{t}`` from [`attribution_return_map`](@ref) and applies the exposure to it, which gives the coefficient of the answer on each asset. The variance of the answer is the sum of the squared coefficients times the variances. A sum over two factors that nearly cancel keeps its digits, and the answer is not negative. The function takes no root of an entry of `s2`, because a root has no derivative at a variance of zero. It reduces each observation in turn, so it holds the map of one observation alone.

[`attribution_standard_errors`](@ref) calls it with the variances of the regression pairs. [`attribution_leverage_errors`](@ref) calls it with an indicator in place of the variances, so one reduction gives the answer and the weight that each output puts on a set of pairs. At an observation with an Unseen Member, [`attribution_changed_map`](@ref) carries the map of the changed design to the factor returns. At an observation where [`DependentColumnDrop`](@ref) dropped a column, [`attribution_dropped_observation`](@ref) takes the sandwich on the kept columns, so a dropped factor has no estimation error.

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{g}_{t}^{\\intercal} \\mathbf{V}_{t} \\boldsymbol{g}_{t} &= \\sum_{i} c_{ti}^{2}\\, \\Omega_{t,ii}\\,, \\quad \\boldsymbol{c}_{t} = \\mathbf{L}_{t}^{\\intercal} \\boldsymbol{g}_{t}\\,, \\\\
g_{tk}^{2}\\, V_{t,kk} &= g_{tk}^{2} \\sum_{i} L_{t,ki}^{2}\\, \\Omega_{t,ii}\\,.
\\end{align}
```

Where:

  - ``V_{t,kk}``, ``L_{t,ki}``, ``\\Omega_{t,ii}``: Entries of ``\\mathbf{V}_{t}``, ``\\mathbf{L}_{t}`` and ``\\boldsymbol{\\Omega}_{t}``, for factors ``k`` and assets ``i``.
  - ``\\boldsymbol{c}_{t}``: Coefficient of the systematic return on the return of each asset, one entry ``c_{ti}`` per asset.
  - $(math_dict[:g_t_att])
  - $(math_dict[:V_t_att])
  - $(math_dict[:L_t_att])
  - $(math_dict[:Omega_t_att])

# Arguments

  - `s2`: The idiosyncratic variance of each pair, `observations × assets`, zero outside the regression.
  - `g`: The per-observation portfolio exposure on the raw axis, `observations × factors`.
  - `al`: The aligned factor model history, with the regression weights `rw`.
  - `red`: The regression basis and the changes `P` of the observations with an Unseen Member, from [`attribution_reduce_for_errors`](@ref).
  - `fam`: The family label of each raw factor, or `nothing`.
  - `s1`: The factor a mean takes under the annualisation.

# Returns

  - `ses::AttributionErrorsResult`: The standard error `sys` of the systematic mean return contribution, the standard error `factor` of each factor's, `NaN` for an observed factor, and the standard error `family` of each family's, or `nothing`.

# Related

  - [`attribution_standard_errors`](@ref)
  - [`attribution_return_map`](@ref)
  - [`attribution_raw_map`](@ref)
  - [`attribution_family_terms`](@ref)
  - [`attribution_family_errors`](@ref)
"""
function attribution_error_pass(s2::AbstractMatrix, g::MatNum, al::AlignedAttributionBlock,
                                red::ErrorRegressionBasis, fam::Option{<:VecStr},
                                s1::Number)
    T, K = size(g)
    cur = attribution_observed_indices(al.no, K)
    keep = findall(!, red.observed)
    fidx = isnothing(fam) ? nothing : last(attribution_family_index(fam))
    se(v) = s1 * sqrt(v) / T
    # The variances of the systematic return, of each factor and of each family at `t`.
    function obs_terms(t)
        ob = attribution_dropped_observation(al.dc, view(red.B, :, :, t),
                                             unseen_member_change_at(red.P, t), keep,
                                             red.nr, t)
        Lc, idx = attribution_return_map(ob.B, view(al.rw, t, :), keep)
        L = attribution_changed_map(ob.P, Lc, keep)
        Lf = attribution_raw_map(al.fcb, L, keep, red.nr, t)
        S2 = LinearAlgebra.Diagonal(view(s2, t, idx))
        gt = view(g, t, :)
        # The variance of a return with the coefficient `c` on each asset.
        variance(c) = LinearAlgebra.dot(c, S2, c)
        return variance(transpose(L) * view(red.g, t, keep)),
               [abs2(gt[k]) * variance(view(Lf, k, :)) for k in 1:K],
               attribution_family_terms(fidx, gt, Lf, S2)
    end
    terms = [obs_terms(t) for t in 1:T]
    sys = se(sum(first, terms))
    factor = se.(sum(x -> x[2], terms))
    for k in cur
        factor[k] = oftype(factor[k], NaN)
    end
    return AttributionErrorsResult(sys, factor,
                                   attribution_family_errors(fidx,
                                                             Iterators.map(last, terms), se,
                                                             cur))
end
"""
    attribution_leverage_errors(rule::ZeroUnknown, h1, reg, ses, pass)
        -> AttributionErrorsResult
    attribution_leverage_errors(rule::EntrywiseUnknown, h1::Nothing, reg, ses, pass)
        -> AttributionErrorsResult
    attribution_leverage_errors(rule::EntrywiseUnknown, h1::AbstractMatrix{Bool},
                                reg::AbstractMatrix{Bool}, ses::AttributionErrorsResult,
                                pass) -> AttributionErrorsResult

Return the standard errors with `NaN` at every output whose sandwich reads a Leverage-One Pair.

The sandwich reads the idiosyncratic variance of a marked pair, and that variance is not identified: every own variance from zero upwards fits the data equally well. An output reads the pair when its sandwich gives the pair a coefficient that is not zero. The function runs the reduction of `pass` twice more, once with the indicator of the marked pairs and once with the indicator of every regression pair. The first sum is the leverage index of each output, and the second is its scale. An output is `NaN` when its leverage index exceeds ``\\varepsilon`` times its scale.

A coefficient of round-off gives a ratio far below ``\\varepsilon``, because each sum squares the coefficients themselves. The ratio is of the order of ``10^{-28}`` on a panel of 100 assets, also where two factors are collinear up to their storage precision. This is the case of an output that the fit separates from the pair, a style factor or a portfolio that holds no marked pair. A real coefficient, through the zero-sum constraint of a family or through a holding of the pair, gives a ratio far above ``\\varepsilon``, of the order of ``10^{-3}`` or more. The pair stays in the sandwich: without it the Gram matrix is singular in the direction of the level, and the pseudo-inverse gives a minimum-norm number that is not an error.

[`ZeroUnknown`](@ref) reads the plug-in variance of the pair, so it changes nothing. `h1 = nothing` marks no pair.

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{c}_{t} &= \\mathbf{Q}_{t} \\mathbf{B}_{t} \\mathbf{G}_{t}^{+} \\boldsymbol{g}_{t}\\,, \\\\
\\ell &= \\sum_{t=1}^{T} \\sum_{i=1}^{N} c_{ti}^{2}\\, h_{ti}\\,, \\\\
S &= \\sum_{t=1}^{T} \\sum_{i=1}^{N} c_{ti}^{2}\\, a_{ti}\\,.
\\end{align}
```

The output is `NaN` when ``\\ell > \\varepsilon\\, S``. The definition is that of the systematic error. A factor or a family takes the same sums with ``\\boldsymbol{g}_{t}`` restricted to its own entries.

Where:

  - ``\\boldsymbol{c}_{t}``: Coefficient of the output on each pair of observation ``t``, one entry ``c_{ti}`` per asset.
  - ``\\ell``, ``S``: Leverage index and scale of the output.
  - ``h_{ti}``: Whether pair ``(t, i)`` is a Leverage-One Pair in the regression.
  - ``a_{ti}``: Whether pair ``(t, i)`` is in the regression: active, with a regression weight that is not zero.
  - ``\\mathbf{G}_{t}^{+}``: Inverse of the Gram matrix of observation ``t``, or its pseudo-inverse, as [`attribution_return_map`](@ref) states it.
  - $(math_dict[:Q_t_att])
  - $(math_dict[:B_t_att])
  - $(math_dict[:g_t_att])
  - $(math_dict[:eps_machine])
  - $(math_dict[:N])
  - $(math_dict[:T])

# Arguments

  - `rule`: The rule for the variance of a Leverage-One Pair.
  - `h1`: The leverage-one mask, `observations × assets`, or `nothing`.
  - `reg`: Whether each pair is in the regression, `observations × assets`.
  - `ses`: The standard errors, from [`attribution_error_pass`](@ref).
  - `pass`: The reduction, a function of the matrix of variances.

# Returns

  - `ses::AttributionErrorsResult`: The standard errors, with `NaN` at every output that reads a marked pair.

# Related

  - [`attribution_standard_errors`](@ref)
  - [`attribution_leverage_split`](@ref)
  - [`KindwiseUnknown`](@ref)
"""
function attribution_leverage_errors(::ZeroUnknown, ::Any, ::Any,
                                     ses::AttributionErrorsResult, ::Any)
    return ses
end
function attribution_leverage_errors(::EntrywiseUnknown, ::Nothing, ::Any,
                                     ses::AttributionErrorsResult, ::Any)
    return ses
end
function attribution_leverage_errors(::EntrywiseUnknown, h1::AbstractMatrix{Bool},
                                     reg::AbstractMatrix{Bool},
                                     ses::AttributionErrorsResult, pass)
    mk = reg .& h1
    if !any(mk)
        return ses
    end
    l, s = pass(mk), pass(reg)
    return AttributionErrorsResult(attribution_leverage_error_nan(ses.sys, l.sys, s.sys),
                                   attribution_leverage_error_nan(ses.factor, l.factor,
                                                                  s.factor),
                                   attribution_leverage_error_nan(ses.family, l.family,
                                                                  s.family))
end
"""
    attribution_leverage_error_nan(x::Nothing, l::Nothing, s::Nothing) -> Nothing
    attribution_leverage_error_nan(x::Number, l::Number, s::Number) -> Number
    attribution_leverage_error_nan(x::AbstractVector, l::AbstractVector, s::AbstractVector)
        -> AbstractVector

Return a standard error, or `NaN` when its leverage index exceeds ``\\varepsilon`` times its scale.

The two indicator passes of [`attribution_leverage_errors`](@ref) return standard errors, which are the square roots of the two sums, so the test compares their squares. An output that the attribution states as `NaN` already, an observed factor for example, stays `NaN`. A family axis that the attribution does not have stays `nothing`.

# Arguments

  - `x`: The standard error.
  - `l`: The standard error of the indicator of the marked pairs.
  - `s`: The standard error of the indicator of every regression pair.

# Returns

  - `x`: The standard error, or `NaN`.

# Related

  - [`attribution_leverage_errors`](@ref)
"""
function attribution_leverage_error_nan(::Nothing, ::Nothing, ::Nothing)::Nothing
    return nothing
end
function attribution_leverage_error_nan(x::Number, l::Number, s::Number)
    return abs2(l) > eps(real(typeof(x))) * abs2(s) ? oftype(x, NaN) : x
end
function attribution_leverage_error_nan(x::AbstractVector, l::AbstractVector,
                                        s::AbstractVector)
    return attribution_leverage_error_nan.(x, l, s)
end
"""
    attribution_unknown_keep(rule::EntrywiseUnknown, w::VecNum)
    attribution_unknown_keep(rule::ZeroUnknown, w::VecNum)

Return the assets whose unknown entries stay unknown in a predicted attribution.

An entry of an asset that the portfolio does not hold adds nothing to a sum, so its value is irrelevant, and it is replaced by zero under either rule. [`EntrywiseUnknown`](@ref) keeps the unknown entries of every asset that [`is_holding`](@ref) finds under its `tol`, so a sum that reads one is `NaN`. [`ZeroUnknown`](@ref) keeps none.

# Arguments

  - `rule`: The rule for an unknown entry.
  - `w`: Portfolio weights.

# Returns

  - `keep::BitVector`: `true` at every asset whose unknown entries stay `NaN`.

# Related

  - [`AbstractUnknownEntryRule`](@ref)
  - [`attribution_unknown_rows`](@ref)
  - [`attribution_unknown_block`](@ref)
"""
function attribution_unknown_keep(rule::EntrywiseUnknown, w::VecNum)
    return is_holding.(w, rule.tol)
end
function attribution_unknown_keep(::ZeroUnknown, w::VecNum)
    return falses(length(w))
end
"""
    attribution_unknown_rows(A::AbstractArray, keep::AbstractVector{Bool})

Return the loadings, the intercept or the expected returns with every unknown entry outside the kept assets replaced by zero.

A finite entry stays as it is, so a held non-investable asset keeps its finite loadings, and the exposures that read them are exact. A non-finite entry of a kept asset stays too, so every number that reads it is `NaN`.

# Mathematical definition

```math
\\begin{align}
\\tilde{A}_{ik} &= \\begin{cases} A_{ik} & \\text{if } A_{ik} \\text{ is finite or } k_{i} = 1\\,, \\\\ 0 & \\text{otherwise}\\,. \\end{cases}
\\end{align}
```

Where:

  - ``A_{ik}``, ``\\tilde{A}_{ik}``: Entry of asset ``i`` in column ``k``, before and after the rule. A vector has one column.
  - ``k_{i}``: Whether asset ``i`` keeps its unknown entries, from [`attribution_unknown_keep`](@ref).

# Arguments

  - `A`: The loadings, `assets × factors`, or a vector with one entry per asset.
  - `keep`: Whether each asset keeps its unknown entries.

# Returns

  - `A::AbstractArray`: The array after the rule.

# Related

  - [`attribution_unknown_keep`](@ref)
  - [`attribution_unknown_block`](@ref)
  - [`predicted_attribution`](@ref)
"""
function attribution_unknown_rows(A::AbstractArray, keep::AbstractVector{Bool})
    return ifelse.(keep .| isfinite.(A), A, zero(eltype(A)))
end
"""
    attribution_unknown_block(E::VecNum_MatNum, keep::AbstractVector{Bool})

Return the idiosyncratic covariance with every unknown entry outside the kept pairs replaced by zero.

The covariance sibling of [`attribution_unknown_rows`](@ref). A diagonal covariance travels as a vector, and takes the rule of the rows. A full covariance keeps an unknown entry only when both of its assets keep their unknown entries, because the quadratic form `w' E w` reads the entry `(i, j)` with the weight `w_i w_j`.

# Mathematical definition

```math
\\begin{align}
\\tilde{E}_{ij} &= \\begin{cases} E_{ij} & \\text{if } E_{ij} \\text{ is finite, or } k_{i} = k_{j} = 1\\,, \\\\ 0 & \\text{otherwise}\\,. \\end{cases}
\\end{align}
```

Where:

  - ``E_{ij}``, ``\\tilde{E}_{ij}``: Idiosyncratic covariance of assets ``i`` and ``j``, before and after the rule.
  - ``k_{i}``: Whether asset ``i`` keeps its unknown entries, from [`attribution_unknown_keep`](@ref).

# Arguments

  - `E`: The idiosyncratic variances, one entry per asset, or the idiosyncratic covariance, `assets × assets`.
  - `keep`: Whether each asset keeps its unknown entries.

# Returns

  - `E::VecNum_MatNum`: The variances or the covariance after the rule.

# Related

  - [`attribution_unknown_rows`](@ref)
  - [`attribution_unknown_keep`](@ref)
  - [`attribution_idiosyncratic_matrix`](@ref)
"""
function attribution_unknown_block(e::VecNum, keep::AbstractVector{Bool})
    return attribution_unknown_rows(e, keep)
end
function attribution_unknown_block(E::MatNum, keep::AbstractVector{Bool})
    return ifelse.((keep .& transpose(keep)) .| isfinite.(E), E, zero(eltype(E)))
end
"""
    attribution_standalone(rule::EntrywiseUnknown, A::AbstractArray)
    attribution_standalone(rule::ZeroUnknown, A::AbstractArray)

Return the entries of the block that a number read off the block's own entries reads, after the rule for an unknown entry.

Two numbers read the block's own entries. The standalone volatility and mean of an asset are moments of the asset, not contributions, so they read the entries of the asset on the predicted asset axis. The standard errors of a realised attribution read the idiosyncratic variance of every pair of the regression. [`EntrywiseUnknown`](@ref) reads the entries as they are, so the model states no volatility for an asset whose idiosyncratic variance is unknown, and no standard error for a window that reads such a variance. [`ZeroUnknown`](@ref) reads every unknown entry as zero.

# Arguments

  - `rule`: The rule for an unknown entry.
  - `A`: The loadings, the factor-orthogonal mean, the idiosyncratic block, or the idiosyncratic variance history.

# Returns

  - `A::AbstractArray`: The entries the number reads.

# Related

  - [`AbstractUnknownEntryRule`](@ref)
  - [`predicted_attribution_assets`](@ref)
  - [`attribution_standard_errors`](@ref)
  - [`attribution_finite`](@ref)
"""
function attribution_standalone(::EntrywiseUnknown, A::AbstractArray)
    return A
end
function attribution_standalone(::ZeroUnknown, A::AbstractArray)
    return attribution_finite(A)
end
"""
    attribution_held_entries(X::AbstractArray, w::VecNum)

Return a per-asset contribution with every non-finite entry of an asset the portfolio does not hold replaced by zero.

A contribution of asset `i` is its weight times a number of the model, divided by the portfolio volatility where it is a share. An asset with a weight of zero contributes zero whatever that number is, because the number is finite in the model even where the attribution cannot state it. A held asset whose unknown entry reaches the number keeps its `NaN`. A finite entry stays as it is, so the sign of a zero is kept.

# Mathematical definition

```math
\\begin{align}
\\tilde{x}_{ik} &= \\begin{cases} 0 & \\text{if } w_{i} = 0 \\text{ and } x_{ik} \\text{ is not finite}\\,, \\\\ x_{ik} & \\text{otherwise}\\,. \\end{cases}
\\end{align}
```

Where:

  - ``x_{ik}``, ``\\tilde{x}_{ik}``: Contribution of asset ``i`` in column ``k``, before and after the rule. A vector has one column.
  - $(math_dict[:w_port])

# Arguments

  - `X`: The contributions, one row per asset.
  - `w`: Portfolio weights.

# Returns

  - `X::AbstractArray`: The contributions after the rule.

# Related

  - [`predicted_attribution_assets`](@ref)
  - [`attribution_unknown_keep`](@ref)
"""
function attribution_held_entries(X::AbstractArray, w::VecNum)
    return ifelse.(iszero.(w) .& .!isfinite.(X), zero(eltype(X)), X)
end
"""
    attribution_unknown_note(rule::EntrywiseUnknown)
    attribution_unknown_note(rule::ZeroUnknown)

Return the sentence a predicted attribution adds to the report of a held non-investable asset.

The report names the assets, and this sentence states what the rule did with their unknown entries, so the reader knows which numbers to trust.

# Arguments

  - `rule`: The rule for an unknown entry.

# Returns

  - `note::String`: The sentence.

# Related

  - [`attribution_investable_diagnostic`](@ref)
  - [`AbstractUnknownEntryRule`](@ref)
"""
function attribution_unknown_note(::EntrywiseUnknown)
    return "The entries the prior states for them stay in the decomposition, and every number that reads an entry it does not state is `NaN`: the idiosyncratic part, the total, the remainder and every share of the portfolio volatility. Pass `unknown = ZeroUnknown()` to read those entries as zero"
end
function attribution_unknown_note(::ZeroUnknown)
    return "Every entry the prior does not state for them reads as zero, so the idiosyncratic part and the total understate the variance of the portfolio"
end

public attribution_unknown_keep, attribution_standalone, attribution_standalone_pairs,
       attribution_unknown_note, attribution_leverage_split, attribution_leverage_errors,
       LeverageSplitResult
