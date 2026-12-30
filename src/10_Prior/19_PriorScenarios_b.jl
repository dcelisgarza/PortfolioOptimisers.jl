"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the returns matrix with the missing rows of every investable asset filled with zero, and say so above the fitting estimator's resolved `fill_limit`.

A mask-aware moment estimator answers a young asset from the observations it has, so the asset is investable and its returns column still carries a `NaN` at every row before it listed. Every consumer of a Prior Result reads that column — the JuMP model, the meta-optimisers and the value-level `expected_*` functions among them — so the fill is paid **once**, here, on the estimator's own pass, rather than at each of them.

A non-investable asset keeps its `NaN` column, so [`investable_mask`](@ref) is unchanged. `mu`, `sigma` and every other block are untouched, because the estimator computed them from the rows it saw.

**The share the fill tests is per asset**: the worst investable column's own count of filled entries over the number of observations. A matrix-wide denominator scales with the universe, so the column the notice exists to catch disappears inside it — one asset of a hundred whose column is seven-tenths invented is seven thousandths of the matrix, under any limit a caller would set. The matrix-wide share is reported in the message as context and trips nothing.

How much of the trade passes in silence is the fitting estimator's own answer, carried in its `fill_limit` field and resolved at the fit by [`resolve_fill_limit`](@ref) against the coverage floor of its arms — the share is a property of one fit, not of the session, so two priors in one program may answer differently. Under `strict = false` the trade is silent while the worst column's share stays at or below the resolved limit, and is named through [`strict_diagnostic`](@ref) above it. Under `strict = true` **any** fill refuses, whatever the limit holds.

Two mask-aware families reach this verb. The exponentially weighted family carries no [`CoveragePolicy`](@ref), so a `fill_limit` of `nothing` names every fill there. The plain family is mask-aware exactly where a policy is set, and a policy derives a limit that never fires, so an available-case fit names nothing while it does what it was configured to do. A plain estimator with no policy never reaches this verb at all: under the whole-window rule, an asset it could not cover leaves the Coverage Universe and is not investable.

# Algorithm

 1. Return `X` itself when every entry of `X` is finite, which is every fit over a complete window.
 2. Derive the Investable Mask from `mu` and the diagonal of `sigma`, as [`investable_mask`](@ref) does, and find the pairs to fill with [`scenario_fill_pairs`](@ref). Return `X` itself when there are none, which is a gap that belongs to a non-investable asset alone.
 3. Narrow the pairs to report with [`scenario_fill_report`](@ref), which drops the assets a carry state has already named and is the identity when nothing remembers. Under `strict` the narrowing is skipped, because `strict` refuses any fill and must not depend on how often the estimator has been read out.
 4. Count the reported pairs per asset, take the worst column's share of its own observations in the type of `fill_limit` with [`count_share`](@ref), and report through [`strict_diagnostic`](@ref) when `strict` holds, when `fill_limit` is `nothing`, or when that share exceeds `fill_limit`. The message of [`scenario_fill_msg`](@ref) reads `fill_labels`, so a fill of the factor prior of a [`CrossSectionalFactorPrior`](@ref) names factors. Record the assets just named with [`scenario_fill_remember!`](@ref).
 5. Return a copy of `X` with zero written at each of the filled pairs — every one of them, not just the reported ones — and the `NaN` of every non-investable asset left where it is.

# The notice fires once per asset, not once per step

`named` is what separates the batch call from the online one. A batch fit passes `nothing`, reports every fill it finds, and remembers nothing. A call of `prior(pe)` with no data on a folded prior passes the set its [`PriorCarryState`](@ref) carries, so a walk-forward names an asset at the step it lists and stays quiet afterwards instead of emitting the same notice at every one of two thousand steps. The **fill itself is unchanged**: every filled pair is written at every call, whatever the set holds. Under `strict = true` the first fill still throws.

# Arguments

  - `X`: Asset returns, `observations × assets`.
  - `mu`: The expected returns the estimator answered, `NaN` at a non-investable asset.
  - `sigma`: The covariance the estimator answered, `NaN` on the diagonal at a non-investable asset.
  - `strict`: If `true`, any fill raises an `ArgumentError`; if `false`, a fill above the share warns.
  - `fill_limit`: The share of an investable column the fitting estimator accepts in silence, after [`resolve_fill_limit`](@ref), or `nothing` when it accepts none.
  - `named`: The assets already named, written in place when a notice fires, or `nothing` when nothing remembers.
  - `fill_labels`: The names of the factors when `X` holds the factor returns of a [`CrossSectionalFactorPrior`](@ref), see [`FactorFillLabels`](@ref), or `nothing` for assets. Only the message reads it.

# Validation

  - The worst investable column's filled share is at or below `fill_limit`, else a warning naming the assets is emitted, or an `ArgumentError` naming them is raised under `strict`, which any fill raises. A `fill_limit` of `nothing` is at or below no share, so any fill is named.

# Returns

  - `X::MatNum`: The returns matrix whose investable columns are finite.

# Related

  - [`scenario_fill_pairs`](@ref)
  - [`scenario_fill_msg`](@ref)
  - [`scenario_fill_report`](@ref)
  - [`scenario_fill_remember!`](@ref)
  - [`scenario_window`](@ref)
  - [`resolve_fill_limit`](@ref)
  - [`count_share`](@ref)
  - [`EmpiricalPrior`](@ref)
  - [`investable_mask`](@ref)
  - [`strict_diagnostic`](@ref)
  - [`filter_held_gaps`](@ref)
"""
function scenario_fill(X::MatNum, mu::VecNum, sigma::MatNum, strict::Bool,
                       fill_limit::Option{<:Real},
                       named::Option{<:AbstractSet{<:Integer}} = nothing;
                       fill_labels::Option{<:FactorFillLabels} = nothing)
    if all(isfinite, X)
        return X
    end
    imsk = isfinite.(mu) .& isfinite.(LinearAlgebra.diag(sigma))
    filled = scenario_fill_pairs(X, imsk)
    if isempty(filled)
        return X
    end
    # `strict` refuses **any** fill, so it never reads the memory: an asset that a previous
    # call of `prior(pe)` with no data named is still a fill, and silencing it here would
    # make `strict` depend on how many times the estimator had been read out.
    report = strict ? filled : scenario_fill_report(filled, named)
    if !isempty(report)
        counts = zeros(Int, size(X, 2))
        for (_, i) in report
            counts[i] += 1
        end
        wi = argmax(counts)
        # The share takes the type of the limit, so a limit that states it exactly is met.
        worst = count_share(counts[wi], size(X, 1), something(fill_limit, 1))
        frac = length(filled) / length(X)
        if strict || isnothing(fill_limit) || worst > fill_limit
            strict_diagnostic(scenario_fill_msg(fill_labels, X, report, wi, worst, frac,
                                                fill_limit), strict; id = @log_id())
            scenario_fill_remember!(named, report)
        end
    end
    Xf = copy(X)
    for (t, i) in filled
        Xf[t, i] = zero(eltype(Xf))
    end
    return Xf
end
function scenario_fill_msg(::Nothing, ::MatNum,
                           filled::AbstractVector{<:Tuple{Integer, Integer}}, wi::Integer,
                           worst::Real, frac::Real, fill_limit::Option{<:Real})
    return scenario_fill_msg(filled, wi, worst, frac, fill_limit)
end
function scenario_fill_msg(labels::FactorFillLabels, X::MatNum,
                           filled::AbstractVector{<:Tuple{Integer, Integer}}, wi::Integer,
                           worst::Real, frac::Real, fill_limit::Option{<:Real})
    cols = findall(labels.lv)
    if length(cols) != size(X, 2)
        return scenario_fill_msg(filled, wi, worst, frac, fill_limit)
    end
    nf = cross_sectional_diagnostic_factor_names(labels.fcb, labels.nf)[cols]
    # The rows of `X` are the last rows of the mask, and the mask covers the estimated factors.
    uf = labels.uf
    off = isnothing(uf) ? 0 : size(uf, 1) - size(X, 1)
    own = if isnothing(uf)
        0
    else
        count(((t, i),) -> t + off >= 1 && cols[i] <= size(uf, 2) && uf[t + off, cols[i]],
              filled)
    end
    cause = (if own > 0
                 " At $(own) of them, the regression states the factor return with no data: no asset of positive weight loads on the factor at that observation, the factor is an Unseen Member, or `DependentColumnDrop` dropped its column, and the default `ufmask = MaskedUnfittedReturn()` reads such a return as a gap."
             else
                 ""
             end) * (if own < length(filled)
                         " Gaps of the factor returns themselves, such as an observed factor whose series starts late, make $(length(filled) - own) of them."
                     else
                         ""
                     end)
    against = if isnothing(fill_limit)
        "against `fill_limit = nothing`, which asks that every factor cover every observation"
    else
        "against a limit of $(fill_limit)"
    end
    return "the factor prior of a CrossSectionalFactorPrior estimated a factor from the observations it had, and the factor returns still carry the gap. The factors $(repr(unique(nf[last.(filled)]))) carry a non-finite return at $(length(filled)) (observation, factor) pair(s), the first at observation $(first(filled)[1]).$(cause) The worst factor is $(repr(nf[wi])), $(worst) of whose own observations are invented, measured $(against); the whole matrix is $(frac) invented, which is context and trips nothing. Those entries are filled with zero, and the scenarios of every asset that loads on the factor at the latest observation read that zero, so a scenario-based measure reads no move of the factor over the filled rows. `mu` and `sigma` are untouched, because the factor prior computed them from the rows it saw. Pass `ufmask = UnmaskedUnfittedReturn()` to read the stated returns as observations of the factor, accept a share of a factor in silence with the `fill_limit` of the factor prior `pe`, pass `strict = true` to refuse any fill, or fit over a window on which every factor has data."
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Rebuild the asset return scenarios of a Cross-Sectional Factor Prior.

The function maps the scenarios of the factor prior onto the assets through the latest loadings. It rescales the standardised idiosyncratic returns by the latest idiosyncratic volatilities, and adds the two. A scenario thus carries the factor risk and the idiosyncratic risk of the latest observation, whatever the risk of the observation it comes from. The two histories can differ in length, and the last rows of each pair up.

# Mathematical definition

```math
\\begin{align}
n &= \\min(S, T)\\,, \\\\
\\hat{x}_{si} &= \\sum_{k \\in \\mathcal{S}_{i}} B_{Tik} \\, f_{S - n + s,\\,k} + \\sqrt{v_{Ti}} \\, \\tilde{z}_{T - n + s,\\,i}\\,, \\quad s = 1, \\ldots, n\\,.
\\end{align}
```

Where:

  - ``n``: Number of asset return scenarios.
  - ``S``: Number of factor return scenarios.
  - ``\\hat{x}_{si}``: Return of asset ``i`` in scenario ``s``.
  - ``f_{sk}``: Return of factor ``k`` in factor return scenario ``s``, and `NaN` where the factor prior leaves a gap.
  - ``\\mathcal{S}_{i}``: Factors on which asset ``i`` loads, ``\\left\\{k : B_{Tik} \\neq 0\\right\\}``.
  - ``T``: Number of observations of the standardised idiosyncratic returns.
  - $(math_dict[:B_T_cs])
  - $(math_dict[:v_ti_idio])
  - $(math_dict[:ztilde_ti_idio])

An asset with a non-finite latest variance or a non-finite row of ``\\mathbf{B}_{T}`` is not investable, and its column is `NaN` in every scenario. The contract of [`factor_exposure`](@ref) writes `NaN` at every inactive cell, so this also holds for an asset that is inactive at the latest observation. The column of every other asset is finite, unless the asset loads on a factor that keeps a gap.

[`scenario_fill`](@ref) fills the gaps of a factor only when the factor prior states its mean and its variance. The other factors keep their gaps. [`support_product`](@ref) reads such a gap only for the assets that load on the factor. An asset with a zero loading on it is still investable, and its scenarios are finite, although ``0 \\cdot \\mathrm{NaN}`` is `NaN`. An asset that loads on it is not investable, because [`cross_sectional_lift`](@ref) states no variance for it. Its scenario is `NaN` at each gap of the factor, and no number leaves the factor out.

# Arguments

  - `Fs`: Factor return scenarios on the reduced axis, `scenarios × factors`.
  - `L`: The reduced loadings of the latest observation, `assets × factors`.
  - `S`: The standardised idiosyncratic returns, `observations × assets`.
  - `ev`: The latest idiosyncratic variances, one per asset.

# Validation

  - `L` matches `Fs` on the factor axis, and `S` and `ev` match `L` on the asset axis. Raises a `DimensionMismatch`.

# Returns

  - `Xs::Matrix{<:Real}`: The asset return scenarios, `scenarios × assets`.

# Related

  - [`cross_sectional_standardised_residuals`](@ref)
  - [`scenario_fill`](@ref)
  - [`support_product`](@ref)
  - [`cross_sectional_lift`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
"""
function cross_sectional_scenarios(Fs::MatNum, L::MatNum, S::MatNum, ev::VecNum)
    @argcheck(size(L, 2) == size(Fs, 2),
              DimensionMismatch("L ($(size(L, 2)) columns) must match Fs ($(size(Fs, 2)) columns)"))
    @argcheck(size(S, 2) == size(L, 1) == length(ev),
              DimensionMismatch("S ($(size(S, 2)) columns), L ($(size(L, 1)) rows) and ev ($(length(ev))) must agree on the asset axis"))
    n = min(size(Fs, 1), size(S, 1))
    Fn = view(Fs, (size(Fs, 1) - n + 1):size(Fs, 1), :)
    Sn = view(S, (size(S, 1) - n + 1):size(S, 1), :)
    # `0 * NaN` is `NaN`, so the plain product takes a gap of a factor to every asset. The
    # product on the support of the loadings takes it to the assets that load on it alone.
    B = if all_finite(Fn)
        Fn * transpose(L)
    else
        permutedims(support_product(L, transpose(Fn)))
    end
    return B .+ Sn .* transpose(sqrt.(ev))
end
"""
    prior_row_count(pr::Union{AbstractPriorResult, FactorPriorMoments}) -> Real

Return the number of rows of `pr.X`, in the numeric type that every count of the result takes.

The constructor of [`LowOrderPrior`](@ref) converts each count of `eoc` to the element type of the moments. An entry of `nothing` means the number of rows. A count thus has one type only when the number of rows takes that type too. The type is the promotion of the element types of `mu` and of `sigma` with `Int`. A `Float32` fit gives a `Float32` count. Integer moments of a narrow type give an `Int`, which holds every number of rows.

# Arguments

  - `pr`: Prior result, or the factor moments of a [`CrossSectionalFactorPrior`](@ref), which hold the same fields.

# Returns

  - `T::Real`: The number of rows of `pr.X`.

# Related

  - [`moment_observation_count`](@ref)
  - [`stated_sample_size`](@ref)
  - [`LowOrderPrior`](@ref)
  - [`FactorPriorMoments`](@ref)
"""
function prior_row_count(pr::Union{AbstractPriorResult, FactorPriorMoments})
    T = size(pr.X, 1)
    return convert(promote_type(eltype(pr.mu), eltype(pr.sigma), typeof(T)), T)
end
# The result of a cross-sectional factor prior reports the probabilities of its factor prior.
# `reweighting_prior` documents every method.
function reweighting_prior(pe::CrossSectionalFactorPrior)
    return reweighting_prior(pe.pe)
end
