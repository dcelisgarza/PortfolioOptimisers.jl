"""
    const Sd_Var = Union{StandardDeviation, Variance}

Groups the two risk measures that a Schur complement bundle accepts.

The allocation reads the risk of each half from the augmented covariance block of that half, so it accepts only a measure that is a function of a covariance matrix alone.

# Related

  - [`StandardDeviation`](@ref)
  - [`Variance`](@ref)
  - [`SchurComplementParameters`](@ref)
  - [`naive_portfolio_risk`](@ref): Computes the risk of a block under either measure.
"""
const Sd_Var = Union{StandardDeviation, Variance}
"""
$(DocStringExtensions.TYPEDEF)

Holds the weights of a Schur complement allocation, with the prior, the seriation and the parameters that produced them.

[`SchurComplementHierarchicalRiskParity`](@ref) returns it. It also holds the resolved weight bounds, the resolved fees, the resolved risk measure, the value of ``\\gamma`` the allocation ran at, the return code and the fallback.

The result belongs to [`AbstractHierarchicalOptimisationResult`](@ref), because its estimator holds a [`HierarchicalOptimiser`](@ref). It does not embed a [`HierarchicalResult`](@ref) as its two siblings do. It keeps a flat block of fields, because it also holds `gamma`.

The result holds no scalariser. [`SchurComplementParameters`](@ref) bounds its measure to [`Sd_Var`](@ref), so a bundle has one standard deviation or one variance and no vector of measures to combine.

!!! warning

    With a vector of bundles, `r` and `gamma` are vectors with one entry per bundle, and the allocation blends the portfolios of the bundles, not their risks. `expected_risk(res.r, res.w, res.pr)` then adds the scaled risk of each measure at the blended weights. The allocation never computes that number. With one bundle, which is the default, the same call returns the risk of the allocation under its measure.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    SchurComplementHierarchicalRiskParityResult(;
        pr::Option{<:AbstractPriorResult},
        wb::Option{<:WeightBounds},
        ser::AbstractSeriationResult,
        fees::Option{<:Fees},
        r::Union{Sd_Var, VecBaseRM},
        gamma::Union{Number, VecNum},
        retcode::AbstractOptimisationReturnCode,
        w::Option{<:VecNum},
        wl::Option{<:WeightLevels} = nothing,
        imsk::Option{<:BitVector} = nothing,
        fb::Option{<:OptE_Opt_FbChain}
    ) -> SchurComplementHierarchicalRiskParityResult

Keywords correspond to the struct's fields.

`optimise_once` builds the result with the keyword constructor alone, so that constructor expands the solved weights back onto the full asset universe with [`expand_investable_weights`](@ref). The positional constructor does not expand. A rebuild calls it, and a second expansion of expanded weights is wrong.

# Related

  - [`SchurComplementHierarchicalRiskParity`](@ref)
  - [`AbstractHierarchicalOptimisationResult`](@ref)
  - [`AbstractNonFiniteAllocationOptimisationResult`](@ref)
  - [`investable_reduction`](@ref)
  - [`expand_investable_weights`](@ref)
"""
@concrete struct SchurComplementHierarchicalRiskParityResult <:
                 AbstractHierarchicalOptimisationResult
    """
    $(field_dict[:pr])
    """
    pr
    """
    $(field_dict[:wb])
    """
    wb
    """
    $(field_dict[:ser_res])
    """
    ser
    """
    $(field_dict[:fees])
    """
    fees
    """
    $(field_dict[:r_res_schur])
    """
    r::Union{Sd_Var, VecBaseRM}
    """
    $(field_dict[:gamma_schur_res])
    """
    gamma
    """
    $(field_dict[:retcode])
    """
    retcode
    """
    $(field_dict[:pw])
    """
    w
    """
    $(field_dict[:wl])
    """
    wl::Option{WeightLevels}
    """
    $(field_dict[:imsk])
    """
    imsk
    """
    $(field_dict[:fb_res])
    """
    fb
    function SchurComplementHierarchicalRiskParityResult(pr::Option{<:AbstractPriorResult},
                                                         wb::Option{<:WeightBounds},
                                                         ser::AbstractSeriationResult,
                                                         fees::Option{<:Fees},
                                                         r::Union{Sd_Var, VecBaseRM},
                                                         gamma::Union{Number, VecNum},
                                                         retcode::AbstractOptimisationReturnCode,
                                                         w::Option{<:VecNum},
                                                         wl::Option{<:WeightLevels},
                                                         imsk::Option{<:BitVector},
                                                         fb::Option{<:OptE_Opt_FbChain})
        return new{typeof(pr), typeof(wb), typeof(ser), typeof(fees), typeof(gamma),
                   typeof(retcode), typeof(w), typeof(imsk), typeof(fb)}(pr, wb, ser, fees,
                                                                         r, gamma, retcode,
                                                                         w, wl, imsk, fb)
    end
end
function SchurComplementHierarchicalRiskParityResult(; pr::Option{<:AbstractPriorResult},
                                                     wb::Option{<:WeightBounds},
                                                     ser::AbstractSeriationResult,
                                                     fees::Option{<:Fees},
                                                     r::Union{Sd_Var, VecBaseRM},
                                                     gamma::Union{Number, VecNum},
                                                     retcode::AbstractOptimisationReturnCode,
                                                     w::Option{<:VecNum},
                                                     wl::Option{<:WeightLevels} = nothing,
                                                     imsk::Option{<:BitVector} = nothing,
                                                     fb::Option{<:OptE_Opt_FbChain})::SchurComplementHierarchicalRiskParityResult
    return SchurComplementHierarchicalRiskParityResult(pr, wb, ser, fees, r, gamma, retcode,
                                                       expand_investable_weights(imsk, w),
                                                       expand_investable_weights(imsk, wl),
                                                       imsk, fb)
end
# The Schur family carries the mask on the result itself, so the fold reads it directly.
function result_investable_mask(res::SchurComplementHierarchicalRiskParityResult)
    return res.imsk
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the algorithms that choose the Schur complement parameter ``\\gamma``.

A subtype decides whether [`SchurComplementParameters`](@ref)`.gamma` is the value to use or the upper end of a range to search.

# Interfaces

To implement a new way to choose ``\\gamma``, subtype `AbstractSchurComplementAlgorithm` and implement the first of the following methods. The second is optional:

## `schur_complement_weights`

  - `schur_complement_weights(pr::AbstractPriorResult, items::VecVecInt, wb::WeightBounds, params::SchurComplementParameters{<:Any, <:Any, <:Any, <:MySchurComplementAlgorithm}) -> Tuple`: The weights of the bundle `params`, at the value of ``\\gamma`` that the new algorithm chooses.

### Arguments

  - `pr`: Prior result.
  - `items`: The leaf orders to split, one entry that holds the whole leaf order of the dendrogram.
  - `wb`: Resolved weight bounds.
  - `params`: The bundle, whose `gamma_rule` field holds the new algorithm.

### Returns

  - `(w, gamma, r)::Tuple`: The weights, the value of ``\\gamma`` the allocation ran at, and the measure that [`factory`](@ref) resolved. `w` is `nothing` when the allocation fails. The usual implementation chooses ``\\gamma`` and calls the [`NonMonotonicSchurComplement`](@ref) method at it.

## `schur_repair_flag`, optional

  - `schur_repair_flag(alg::MySchurComplementAlgorithm, flag::Bool, gamma::Number) -> Option{Bool}`: Whether the [`NonMonotonicSchurComplement`](@ref) allocation repairs its augmented blocks when it has the weights of `alg`. That allocation runs at the value of ``\\gamma`` that `schur_complement_weights` returned. The default is `nothing`, and the zeros of the weights then hold no ratios. When a mix of books cuts an asset of zero risk, it shares the rest with no regard to the risks. An algorithm that calls the [`NonMonotonicSchurComplement`](@ref) method with the `pdm` of the bundle returns `flag`.

### Arguments

  - `alg`, `gamma`: The fields of the bundle. `gamma` is the value of the bundle, and not the one that the algorithm chose.
  - `flag`: Whether the bundle repairs its augmented blocks, `!isnothing(params.pdm)`.

### Returns

  - `flag::Option{Bool}`: Whether the allocation repairs its augmented blocks, or `nothing`.

## Examples

An algorithm that runs the allocation at half of `params.gamma`:

```jldoctest
julia> struct MyHalfGamma <: PortfolioOptimisers.AbstractSchurComplementAlgorithm end

julia> function PortfolioOptimisers.schur_complement_weights(pr::PortfolioOptimisers.AbstractPriorResult,
                                                             items::PortfolioOptimisers.VecVecInt,
                                                             wb::WeightBounds,
                                                             params::SchurComplementParameters{<:Any,
                                                                                               <:Any,
                                                                                               <:Any,
                                                                                               <:MyHalfGamma})
           nm = SchurComplementParameters(; r = params.r, gamma = params.gamma / 2,
                                          pdm = params.pdm,
                                          gamma_rule = NonMonotonicSchurComplement())
           return PortfolioOptimisers.schur_complement_weights(pr, items, wb, nm)
       end

julia> PortfolioOptimisers.schur_repair_flag(::MyHalfGamma, flag::Bool, ::Number) = flag

julia> pr = LowOrderPrior(; X = zeros(2, 4), mu = zeros(4),
                          sigma = [4.0 1 1 0; 1 3 0 1; 1 0 2 0; 0 1 0 1] / 100);

julia> w, gamma, _ = PortfolioOptimisers.schur_complement_weights(pr, [collect(1:4)],
                                                                  WeightBounds(; lb = zeros(4),
                                                                               ub = ones(4)),
                                                                  SchurComplementParameters(;
                                                                                            gamma = 0.8,
                                                                                            gamma_rule = MyHalfGamma()));

julia> gamma
0.4

julia> round.(w; digits = 4)
4-element Vector{Float64}:
 0.0872
 0.0956
 0.2616
 0.5557
```

# Related

  - [`SchurComplementParameters`](@ref)
  - [`NonMonotonicSchurComplement`](@ref)
  - [`MonotonicSchurComplement`](@ref)
  - [`schur_complement_weights`](@ref)
  - [`schur_repair_flag`](@ref)
"""
abstract type AbstractSchurComplementAlgorithm <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Selects the allocation at the value of ``\\gamma`` that the caller gives, with no search.

The augmentation uses [`SchurComplementParameters`](@ref)`.gamma` as it is. The portfolio variance is not monotonic in ``\\gamma``, so a larger value does not always give a portfolio of lower variance. [`MonotonicSchurComplement`](@ref) searches for a value that does.

# Related

  - [`AbstractSchurComplementAlgorithm`](@ref)
  - [`MonotonicSchurComplement`](@ref)
  - [`SchurComplementParameters`](@ref)
"""
struct NonMonotonicSchurComplement <: AbstractSchurComplementAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Caps ``\\gamma`` at the first turning point of the portfolio variance in ``[0, \\gamma]``.

The portfolio variance is not monotonic in the Schur complement parameter. It falls, then it can rise again. The allocation runs at the value that this tag finds, which is at most the [`SchurComplementParameters`](@ref)`.gamma` that the caller gives.

# Mathematical definition

```math
\\begin{align}
v(g) &= \\boldsymbol{w}(g)^\\intercal \\mathbf{\\Sigma} \\boldsymbol{w}(g)\\,,\\\\
\\gamma^{\\star} &= \\sup \\left\\{ g \\in [0, \\gamma] : v \\textrm{ is non-increasing on } [0, g] \\right\\}\\,.
\\end{align}
```

Where:

  - ``v(g)``: Portfolio variance of the allocation at ``g``. It is ``+\\infty`` when an augmented block at ``g`` is not positive definite.
  - ``\\boldsymbol{w}(g)``: Weights of the allocation at ``g``, with no repair of an augmented block.
  - ``\\mathbf{\\Sigma}``: Covariance matrix of the measure of the bundle. It is the covariance matrix of the prior unless the measure holds its own.
  - $(math_dict[:gamma_sch])
  - ``\\gamma^{\\star}``: The value that the allocation runs at.

``\\gamma^{\\star}`` is the first turning point, not the minimiser of ``v`` over ``[0, \\gamma]``. Past the turning point the variance can fall again to a lower value, but a monotone path from [`HierarchicalRiskParity`](@ref) does not reach a portfolio there.

The objective is the variance for both measures. A [`StandardDeviation`](@ref) measure changes the split factors of the allocation, but not the quantity that the search compares.

# Algorithm

The branch of [`schur_complement_weights`](@ref) that this tag selects runs these steps.

 1. When `gamma` is zero, run the allocation at zero with the `pdm` of the bundle, and return it.
 2. Make `nm_params`, a [`NonMonotonicSchurComplement`](@ref) copy of the bundle with `pdm = nothing`. The `objective` of a value runs the allocation of `nm_params` at that value and returns the weights and ``v``. A failed allocation scores the largest value of the weight type.
 3. Make `gammas`, `N` evenly spaced values from zero to `gamma`.
 4. Evaluate `objective` at each entry of `gammas` in order. At the first entry `gammas[i]` whose variance is not lower than the variance at `gammas[i - 1]`, bisect the bracket with [`schur_complement_binary_search`](@ref) and return its result. The bracket is `gammas[i - 2]` to `gammas[i]`, or `gammas[1]` to `gammas[2]` when `i` is 2.
 5. When the scan finds no rise, evaluate `objective` at `gamma - tol`, or reuse the variance at zero when `gamma <= tol`. If the variance at `gamma` is not higher, return `gamma` and its weights.
 6. Otherwise, bisect the bracket from `gammas[N - 1]` to `gamma`.

The scan sees a turning point only to the resolution of `gammas`. A rise and a fall again between two neighbouring entries stay unseen. Every value that the search evaluates is in ``[0, \\gamma]``, the range of the definition, so each probe of the slope from the left stops at zero.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    MonotonicSchurComplement(;
        N::Integer = 10,
        tol::Number = 1e-4,
        max_iters::Option{<:Integer} = nothing,
        strict::Bool = false
    ) -> MonotonicSchurComplement

Keywords correspond to the struct's fields. `max_iters` defaults to `nothing`, which means the bisection derives its own budget from the bracket and `tol`, as `max(1, ceil(Int, log2((hgamma - lgamma) / tol) * 2 + 1))`.

## Validation

  - `N > 1`. The scan needs both ends of the range.
  - `tol > 0`.
  - If `max_iters` is given: `max_iters > 0`.

# Related

  - [`AbstractSchurComplementAlgorithm`](@ref)
  - [`NonMonotonicSchurComplement`](@ref)
  - [`SchurComplementParameters`](@ref)
  - [`schur_complement_binary_search`](@ref)
"""
@concrete struct MonotonicSchurComplement <: AbstractSchurComplementAlgorithm
    """
    $(field_dict[:N_msc])
    """
    N
    """
    $(field_dict[:tol])
    """
    tol
    """
    $(field_dict[:iter])
    """
    max_iters
    """
    $(field_dict[:strict_conv])
    """
    strict
    function MonotonicSchurComplement(N::Integer, tol::Number, max_iters::Option{<:Integer},
                                      strict::Bool)
        @argcheck(N > 1, DomainError(N, "N must be > 1"))
        @argcheck(tol > 0, DomainError(tol, "tol must be > 0"))
        if !isnothing(max_iters)
            @argcheck(max_iters > 0, DomainError(max_iters, "max_iters must be > 0"))
        end
        return new{typeof(N), typeof(tol), typeof(max_iters), typeof(strict)}(N, tol,
                                                                              max_iters,
                                                                              strict)
    end
end
function MonotonicSchurComplement(; N::Integer = 10, tol::Number = 1e-4,
                                  max_iters::Option{<:Integer} = nothing,
                                  strict::Bool = false)::MonotonicSchurComplement
    return MonotonicSchurComplement(N, tol, max_iters, strict)
end
"""
$(DocStringExtensions.TYPEDEF)

Collects the risk measure, the interpolation parameter ``\\gamma`` and the two algorithms of one Schur complement bundle.

[`SchurComplementHierarchicalRiskParity`](@ref) holds one bundle or a vector of bundles. A vector runs one allocation per bundle, and blends the portfolios of the bundles in proportion to the `r.settings.scale` of each bundle.

The parameter ``\\gamma`` in ``[0, 1]`` sets how much of the cross-cluster covariance the augmentation uses. It is the parameter of Section 5 of [cotton2024](@cite), where ``\\gamma = 0`` is the hierarchical recursion, as in Table 2 of that work.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    SchurComplementParameters(;
        r::Sd_Var = Variance(),
        gamma::Number = 0.5,
        pdm::Option{<:AbstractPositiveDefiniteEstimator} = PositiveDefinite(),
        gamma_rule::AbstractSchurComplementAlgorithm = MonotonicSchurComplement()
    ) -> SchurComplementParameters

Keywords correspond to the struct's fields. [`Sd_Var`](@ref) bounds `r`, because the allocation reads the risk of a half from the augmented covariance block of that half.

## Validation

  - `0 <= gamma <= 1`.

# Related

  - [`SchurComplementHierarchicalRiskParity`](@ref)
  - [`AbstractSchurComplementAlgorithm`](@ref)
  - [`MonotonicSchurComplement`](@ref)
  - [`NonMonotonicSchurComplement`](@ref)
  - [`Sd_Var`](@ref)
  - [`port_opt_view`](@ref)

# References

  - $(ref_dict[:cotton2024]) Section 5, Table 2.
"""
@concrete struct SchurComplementParameters <: AbstractAlgorithm
    """
    $(field_dict[:r])
    """
    r
    """
    $(field_dict[:gamma_schur])
    """
    gamma
    """
    $(field_dict[:pdm_schur])
    """
    pdm
    """
    $(field_dict[:schalg])
    """
    gamma_rule
    function SchurComplementParameters(r::Sd_Var, gamma::Number,
                                       pdm::Option{<:AbstractPositiveDefiniteEstimator},
                                       gamma_rule::AbstractSchurComplementAlgorithm)
        @argcheck(one(gamma) >= gamma >= zero(gamma),
                  DomainError(gamma, "gamma must be in [0, 1]"))
        return new{typeof(r), typeof(gamma), typeof(pdm), typeof(gamma_rule)}(r, gamma, pdm,
                                                                              gamma_rule)
    end
end
function SchurComplementParameters(; r::Sd_Var = Variance(), gamma::Number = 0.5,
                                   pdm::Option{<:AbstractPositiveDefiniteEstimator} = PositiveDefinite(),
                                   gamma_rule::AbstractSchurComplementAlgorithm = MonotonicSchurComplement())::SchurComplementParameters
    return SchurComplementParameters(r, gamma, pdm, gamma_rule)
end
"""
    const VecScP = AbstractVector{<:SchurComplementParameters}

Groups the vectors of Schur complement bundles.

A vector of bundles runs one allocation per bundle and blends the portfolios. The alias is the vector half of [`ScP_VecScP`](@ref).

# Related

  - [`SchurComplementParameters`](@ref)
  - [`ScP_VecScP`](@ref)
  - [`SchurComplementHierarchicalRiskParity`](@ref)
"""
const VecScP = AbstractVector{<:SchurComplementParameters}
"""
    const ScP_VecScP = Union{SchurComplementParameters, VecScP}

Groups one Schur complement bundle and a vector of bundles.

The `params` field of the estimator takes either form, so its bound is this alias.

# Related

  - [`SchurComplementParameters`](@ref)
  - [`VecScP`](@ref)
"""
const ScP_VecScP = Union{SchurComplementParameters, VecScP}
"""
    port_opt_view(sp::SchurComplementParameters, i, X::MatNum, args...) -> SchurComplementParameters

Return the view of a Schur complement bundle on the assets `i`.

A view of the estimator on a subset of assets calls it, for example when an outer optimiser runs the estimator on one cluster. `gamma`, `pdm` and `gamma_rule` hold no per-asset data, so they pass through unchanged.

# Arguments

  - `sp`: Bundle to view.
  - `i`: Asset indices of the view.
  - `X`: Returns matrix, which the risk measure's own [`port_opt_view`](@ref) method reads.
  - `args`: Ignored.

# Returns

  - `sp::SchurComplementParameters`: The bundle with `r` replaced by its view.

# Related

  - [`SchurComplementParameters`](@ref)
  - [`SchurComplementHierarchicalRiskParity`](@ref)
"""
function port_opt_view(sp::SchurComplementParameters, i, X::MatNum, args...)
    return rebuild_struct(sp, (; r = port_opt_view(sp.r, i, X)))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the static defaults of the [`SchurComplementHierarchicalRiskParity`](@ref) fields that may hold a [`TimeDependent`](@ref).

The substitution check of the constructor, [`assert_time_dependent_substitution`](@ref), and [`time_dependent_field_defaults`](@ref) both read it, so the code declares the value of a field outside a fold once. The tuple leaves out a field whose static default is `nothing`.

# Related

  - [`SchurComplementHierarchicalRiskParity`](@ref)
  - [`time_dependent_field_defaults`](@ref)
  - [`assert_time_dependent_substitution`](@ref)
"""
function schur_complement_hrp_td_defaults()::NamedTuple
    return (; ser = HierarchicalSeriation(), params = SchurComplementParameters())
end
"""
$(DocStringExtensions.TYPEDEF)

Runs the hierarchical risk parity recursion on covariance blocks that a Schur complement augments with the information of the cross-cluster block.

The parameter ``\\gamma`` interpolates. At `gamma = 0` with a [`Variance`](@ref) measure, the allocation equals that of [`HierarchicalRiskParity`](@ref) with the same `opt` and a [`Variance`](@ref) measure. A larger value moves the allocation towards the minimum variance portfolio.

# Mathematical definition

The recursion is that of [`HierarchicalRiskParity`](@ref). It splits the dendrogram's leaf order in half, and divides the weight of the part between the two halves in inverse proportion to their risks. Schur changes only the covariance block that gives the risk of each half. Partition the covariance matrix of the part over its two halves ``C_1`` and ``C_2``:

```math
\\begin{align}
\\mathbf{\\Sigma} &= \\begin{pmatrix} \\mathbf{\\Sigma}_{11} & \\mathbf{\\Sigma}_{12} \\\\ \\mathbf{\\Sigma}_{21} & \\mathbf{\\Sigma}_{22} \\end{pmatrix}\\,,\\\\
\\mathbf{A} &= \\mathbf{\\Sigma}_{11} - \\gamma \\, \\mathbf{\\Sigma}_{12} \\mathbf{\\Sigma}_{22}^{+} \\mathbf{\\Sigma}_{21}\\,,\\\\
\\mathbf{R} &= \\mathbf{I} - \\gamma \\, \\mathbf{\\Sigma}_{12} \\mathbf{\\Sigma}_{22}^{+} \\mathbf{M}^\\intercal\\,,\\\\
\\hat{\\mathbf{\\Sigma}}_{11} &= \\frac{1}{2}\\left(\\mathbf{R}^{-1}\\mathbf{A} + \\left(\\mathbf{R}^{-1}\\mathbf{A}\\right)^\\intercal\\right)\\,.
\\end{align}
```

``\\hat{\\mathbf{\\Sigma}}_{22}`` follows when the two halves exchange their roles. The risk of a half then comes from its augmented block, with the naive risk parity weights of that block:

```math
\\begin{align}
\\tilde{w}_i &= \\frac{\\left(\\hat{\\mathbf{\\Sigma}}_{11}\\right)_{ii}^{-1}}{\\sum_{j} \\left(\\hat{\\mathbf{\\Sigma}}_{11}\\right)_{jj}^{-1}}\\,,\\\\
\\tilde{\\rho}(C_1) &= \\tilde{\\boldsymbol{w}}^\\intercal \\hat{\\mathbf{\\Sigma}}_{11} \\tilde{\\boldsymbol{w}}\\,,\\\\
\\alpha &= \\frac{\\tilde{\\rho}(C_2)}{\\tilde{\\rho}(C_1) + \\tilde{\\rho}(C_2)}\\,.
\\end{align}
```

Where:

  - $(math_dict[:C_halves_hier])
  - $(math_dict[:gamma_sch])
  - $(math_dict[:Sigma_blocks_sch])
  - $(math_dict[:Sigma22_pinv_sch])
  - $(math_dict[:A_sch])
  - $(math_dict[:M_step_up_sch])
  - $(math_dict[:I_identity])
  - $(math_dict[:R_sch])
  - $(math_dict[:Sigma_hat_sch])
  - $(math_dict[:w_naive_sch])
  - $(math_dict[:rho_naive_sch])
  - $(math_dict[:alpha_split_hier])

``\\mathbf{A}`` is the Schur complement with the parameter ``\\gamma`` of Equation 5.2 of [cotton2024](@cite), and ``\\gamma = 0`` is the hierarchical recursion, as in Table 2 of that work. Equation 4.2 of that work divides ``\\mathbf{A}`` entry by entry by ``\\boldsymbol{b} \\boldsymbol{b}^\\intercal``, where ``\\boldsymbol{b} = \\boldsymbol{1} - \\gamma \\, \\mathbf{\\Sigma}_{12} \\mathbf{\\Sigma}_{22}^{-1} \\boldsymbol{1}`` is Equation 5.3. This type does not. It builds ``\\hat{\\mathbf{\\Sigma}}_{11}`` from ``\\mathbf{R}`` and ``\\mathbf{M}``, which that work does not state. The closing remark of Appendix A of that work says that the code that accompanies it provides an alternative, and this type builds that alternative. The function `pseudo_schur_complement` of version 0.11.17 of that code, the Python package `precise`, computes ``\\mathbf{R}^{-1}\\mathbf{A}`` with the same ``\\mathbf{R}`` and ``\\mathbf{M}``. Its symmetric part equals ``\\hat{\\mathbf{\\Sigma}}_{11}`` to round-off, and that code does not augment a part with a half of one leaf either. The block of Equation 4.2 and this block differ for ``\\gamma > 0``. The risk of a half is the variance of its naive risk parity portfolio, so the allocation at ``\\gamma = 1`` is not the minimum variance portfolio of Table 2 of that work.

The weights are the inverse variances of the augmented block for both measures. So at ``\\gamma = 0`` a [`Variance`](@ref) measure gives the allocation of [`HierarchicalRiskParity`](@ref) under a [`Variance`](@ref) measure. A [`StandardDeviation`](@ref) measure gives a different allocation from [`HierarchicalRiskParity`](@ref) under a [`StandardDeviation`](@ref) measure, because that optimiser takes inverse volatility weights.

An asset of zero variance has a zero row in ``\\mathbf{\\Sigma}``, so ``\\mathbf{\\Sigma}_{22}`` can be singular. ``\\mathbf{A}`` is then the generalised Schur complement, with ``\\mathbf{\\Sigma}_{22}^{+}`` in place of the inverse, see [`positive_variance_solve`](@ref). The row and the column of the asset stay zero in ``\\hat{\\mathbf{\\Sigma}}_{11}``. The asset thus adds no information to the other half at any split.

This is a rule of its own, not the limit of a small variance. As the variance goes to zero, the limit depends on the path of the correlations of the asset. The covariance matrix gives no such path. The assets of zero variance share ``\\tilde{\\boldsymbol{w}}`` equally, see [`normalise_inverse_risks!`](@ref), and two halves of zero risk split at ``\\alpha = 1/2``, see [`risk_split_factor`](@ref). These equal shares are the limit when the risks go to zero at an equal rate.

A part of two or three leaves has a half ``C_1`` of one leaf, and the recursion augments neither of its halves. ``C_1`` and ``C_2`` receive ``\\alpha`` and ``1 - \\alpha`` of the weight of the part. The resolved weight bounds clamp these two weights, as in [`HierarchicalRiskParity`](@ref). The two sum to the weight of the part in every case, so the weights sum to one.

# Algorithm

The fit of [`optimise`](@ref) runs these steps.

 1. Resolve every [`TimeDependent`](@ref) field to its static default.
 2. Compute the prior `pr` with `opt.pe`, and the investable mask `imsk` of the prior.
 3. Resolve the fees `fees` on the full asset universe.
 4. Reduce `pr`, the estimator and `rd` to the investable universe.
 5. Order the assets of the reduced prior with `ser`, through [`seriate`](@ref), giving the seriation result `ser`. Its order `ser.order` is the input of the recursion.
 6. Resolve the weight bounds `wb` on the investable universe, with one bound per asset on each side.
 7. Run [`schur_complement_weights`](@ref) with `params`, giving the weights `w`, the value `gamma` it ran at, and the resolved measure `r`. When `params` is a vector, run it once per bundle, add the weights of each bundle times the `r.settings.scale` of the bundle into `w`, and divide `w` by its sum.
 8. Check that the recursion produced weights, with [`assert_schur_weights`](@ref).
 9. When a weight is zero, compute the levels `wl` of the book with [`schur_complement_levels`](@ref), and those of each book of a blend with [`schur_books`](@ref).
10. Apply the weight finaliser `opt.wf` to `w` with `wb`, giving the return code `retcode`, the final weights and their levels. One bundle calls [`finalise_levelled_weights`](@ref), and a blend calls [`finalise_mixed_weights`](@ref).
11. Build the result, which expands the weights back onto the full asset universe.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    SchurComplementHierarchicalRiskParity(;
        opt::HierarchicalOptimiser = HierarchicalOptimiser(),
        ser::TD{<:SerE_SerR} = HierarchicalSeriation(),
        params::TD{<:ScP_VecScP} = SchurComplementParameters(),
        fb::TDO_Option{<:OptE_Opt} = nothing
    ) -> SchurComplementHierarchicalRiskParity

Keywords correspond to the struct's fields. A field typed [`TD`](@ref) or [`TDO_Option`](@ref) can hold a [`TimeDependent`](@ref) schedule with one value per fold. The bundles and the fallback define the problem, so a cross-validation fold loop resolves them once per fold. A plain `optimise` with no fold runs each at its static default, which is `nothing` for `fb`.

## Validation

  - If `params` is a vector: `!isempty(params)`.
  - `fb` schedules: `bind !== :nearest`.
  - A reader that states no source and reads the raw returns data, beside a reader that states `x_src = ExcessSource()`, logs one warning that names its path, see [`warn_raw_readers`](@ref). The head then builds as configured.

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `opt`: Recursively updated through [`factory`](@ref).
  - `fb`: Recursively updated through [`factory`](@ref).

## View parameters

`SchurComplementHierarchicalRiskParity` defines its own [`port_opt_view`](@ref) method rather than deriving one from field tags.

  - The method reads the returns matrix `X` as its third argument. When `opt.pe` already holds a prior result, the method replaces `X` with `opt.pe.X`, so it views the children against the observations of the prior and not against the matrix of the caller.
  - `opt`, `ser` and `params` recurse through [`port_opt_view`](@ref) with that matrix. A [`FixedSeriationResult`](@ref) keeps the assets of the view in its order.
  - The method views `fb` through [`view_child`](@ref), which views an estimator fallback at `i` and keeps a precomputed result as it is.

## Observation weight parameters

[`obs_weights_view`](@ref) indexes these fields to the selected observations:

  - `ser`: Recursively indexed through [`obs_weights_view`](@ref).

# Examples

```jldoctest
julia> SchurComplementHierarchicalRiskParity()
SchurComplementHierarchicalRiskParity
     opt ┼ HierarchicalOptimiser
         │       pe ┼ EmpiricalPrior
         │          │           ce ┼ PortfolioOptimisersCovariance
         │          │              │   ce ┼ Covariance
         │          │              │      │          me ┼ SimpleExpectedReturns
         │          │              │      │             │   w ┴ nothing
         │          │              │      │          ce ┼ GeneralCovariance
         │          │              │      │             │   ce ┼ StatsBase.SimpleCovariance: StatsBase.SimpleCovariance(true)
         │          │              │      │             │    w ┴ nothing
         │          │              │      │   deviation ┼ FullDeviation()
         │          │              │      │           w ┴ nothing
         │          │              │   mp ┼ MatrixProcessing
         │          │              │      │      pdm ┼ PositiveDefinite
         │          │              │      │          │      alg ┼ UnionAll: NearestCorrelationMatrix.Newton
         │          │              │      │          │   kwargs ┴ @NamedTuple{}: NamedTuple()
         │          │              │      │       dn ┼ nothing
         │          │              │      │       dt ┼ nothing
         │          │              │      │   custom ┼ nothing
         │          │              │      │    order ┴ NTuple{4, Symbol}: (:pdm, :dn, :dt, :custom)
         │          │           me ┼ SimpleExpectedReturns
         │          │              │   w ┴ nothing
         │          │      horizon ┼ nothing
         │          │   fill_limit ┼ nothing
         │          │        x_src ┴ nothing
         │      slv ┼ nothing
         │       wb ┼ WeightBounds
         │          │   lb ┼ Float64: 0.0
         │          │   ub ┴ Float64: 1.0
         │     fees ┼ nothing
         │     sets ┼ nothing
         │       wf ┼ IterativeWeightFinaliser
         │          │   max_iters ┴ Int64: 100
         │   strict ┴ Bool: false
     ser ┼ HierarchicalSeriation
         │   cle ┼ ClustersEstimator
         │       │      ce ┼ PortfolioOptimisersCovariance
         │       │         │   ce ┼ Covariance
         │       │         │      │          me ┼ SimpleExpectedReturns
         │       │         │      │             │   w ┴ nothing
         │       │         │      │          ce ┼ GeneralCovariance
         │       │         │      │             │   ce ┼ StatsBase.SimpleCovariance: StatsBase.SimpleCovariance(true)
         │       │         │      │             │    w ┴ nothing
         │       │         │      │   deviation ┼ FullDeviation()
         │       │         │      │           w ┴ nothing
         │       │         │   mp ┼ MatrixProcessing
         │       │         │      │      pdm ┼ PositiveDefinite
         │       │         │      │          │      alg ┼ UnionAll: NearestCorrelationMatrix.Newton
         │       │         │      │          │   kwargs ┴ @NamedTuple{}: NamedTuple()
         │       │         │      │       dn ┼ nothing
         │       │         │      │       dt ┼ nothing
         │       │         │      │   custom ┼ nothing
         │       │         │      │    order ┴ NTuple{4, Symbol}: (:pdm, :dn, :dt, :custom)
         │       │      de ┼ Distance
         │       │         │       power ┼ nothing
         │       │         │   transform ┴ CanonicalDistance()
         │       │     alg ┼ HierarchicalClusteringAlgorithm
         │       │         │       linkage ┼ WardLinkage
         │       │         │               │   presquared ┴ Bool: false
         │       │         │   branchorder ┴ OptimalLeafOrder()
         │       │     onc ┼ OptimalNumberClusters
         │       │         │   max_k ┼ SquareRootClusterCeiling()
         │       │         │       k ┼ SecondOrderDifference
         │       │         │         │   measure ┼ StandardisedValue
         │       │         │         │           │   mv ┼ MeanValue
         │       │         │         │           │      │   w ┴ nothing
         │       │         │         │           │   sv ┼ StandardDeviationValue
         │       │         │         │           │      │           w ┼ nothing
         │       │         │         │           │      │   corrected ┴ Bool: true
         │       │         │         │   central ┴ Bool: false
         │       │   x_src ┴ nothing
  params ┼ SchurComplementParameters
         │            r ┼ Variance
         │              │            settings ┼ RiskMeasureSettings
         │              │                     │   scale ┼ Float64: 1.0
         │              │                     │      ub ┼ nothing
         │              │                     │     rke ┴ Bool: true
         │              │               sigma ┼ nothing
         │              │                chol ┼ nothing
         │              │                  rc ┼ nothing
         │              │         formulation ┼ SquaredSOCRiskExpression()
         │              │            mtx_sqrt ┼ EigenFallbackSquareRoot()
         │              │   ratio_formulation ┼ SquareRootRatio()
         │              │              corner ┴ nothing
         │        gamma ┼ Float64: 0.5
         │          pdm ┼ PositiveDefinite
         │              │      alg ┼ UnionAll: NearestCorrelationMatrix.Newton
         │              │   kwargs ┴ @NamedTuple{}: NamedTuple()
         │   gamma_rule ┼ MonotonicSchurComplement
         │              │           N ┼ Int64: 10
         │              │         tol ┼ Float64: 0.0001
         │              │   max_iters ┼ nothing
         │              │      strict ┴ Bool: false
      fb ┴ nothing
```

# Related

  - [`optimise`](@ref)
  - [`SchurComplementHierarchicalRiskParityResult`](@ref)
  - [`AbstractClusteringOptimisationEstimator`](@ref)
  - [`HierarchicalRiskParity`](@ref)
  - [`HierarchicalEqualRiskContribution`](@ref)
  - [`SchurComplementParameters`](@ref)
  - [`symmetric_step_up_matrix`](@ref)
  - [`schur_augmentation`](@ref)
  - [`naive_portfolio_risk`](@ref)
  - [`schur_complement_weights`](@ref): Runs the recursion of one bundle.
  - [`split_factor_weight_constraints`](@ref)
  - [`factory`](@ref)
  - [`port_opt_view`](@ref)
  - [`view_child`](@ref)

# References

  - $(ref_dict[:cotton2024]) Sections 4 and 5, Equations 4.2, 5.2 and 5.3, and Appendix A.
"""
@propagatable @concrete struct SchurComplementHierarchicalRiskParity <:
                               AbstractClusteringOptimisationEstimator
    """
    $(field_dict[:opt_hier])
    """
    @fprop opt
    """
    $(field_dict[:ser])
    """
    @oprop ser
    """
    $(field_dict[:params])
    """
    params
    """
    $(field_dict[:fb])
    """
    @fprop fb
    function SchurComplementHierarchicalRiskParity(opt::HierarchicalOptimiser,
                                                   ser::TD{<:SerE_SerR},
                                                   params::TD{<:ScP_VecScP},
                                                   fb::TDO_Option{<:OptE_Opt})
        assert_no_nearest_bind_optimiser_schedule(fb, :fb,
                                                  :SchurComplementHierarchicalRiskParity)
        if isa(params, AbstractVector)
            @argcheck(!isempty(params), IsEmptyError("params cannot be empty"))
        end
        assert_time_dependent_substitution(SchurComplementHierarchicalRiskParity,
                                           (; opt, ser, params, fb),
                                           schur_complement_hrp_td_defaults())
        est = new{typeof(opt), typeof(ser), typeof(params), typeof(fb)}(opt, ser, params,
                                                                        fb)
        warn_raw_readers(est)
        return est
    end
end
function SchurComplementHierarchicalRiskParity(;
                                               opt::HierarchicalOptimiser = HierarchicalOptimiser(),
                                               ser::TD{<:SerE_SerR} = HierarchicalSeriation(),
                                               params::TD{<:ScP_VecScP} = SchurComplementParameters(),
                                               fb::TDO_Option{<:OptE_Opt} = nothing)::SchurComplementHierarchicalRiskParity
    return SchurComplementHierarchicalRiskParity(opt, ser, params, fb)
end
function time_dependent_field_defaults(::SchurComplementHierarchicalRiskParity)::NamedTuple
    return schur_complement_hrp_td_defaults()
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return whether the [`SchurComplementHierarchicalRiskParity`](@ref) needs previous portfolio weights.

It needs them when a [`TimeDependent`](@ref) field, `opt` or `fb` needs them.

# Related

  - [`needs_previous_weights`](@ref)
  - [`SchurComplementHierarchicalRiskParity`](@ref)
"""
function needs_previous_weights(opt::SchurComplementHierarchicalRiskParity)
    return (any(f -> needs_previous_weights(getfield(opt, f)),
                time_dependent_fields(opt)) ||
            needs_previous_weights(opt.opt) ||
            needs_previous_weights(opt.fb))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return a view of [`SchurComplementHierarchicalRiskParity`](@ref) `sh` sliced to asset indices `i`.

# Related

  - [`SchurComplementHierarchicalRiskParity`](@ref)
  - [`port_opt_view`](@ref)
"""
function port_opt_view(sh::SchurComplementHierarchicalRiskParity, i, X::MatNum,
                       args...)::SchurComplementHierarchicalRiskParity
    X = isa(sh.opt.pe, AbstractPriorResult) ? sh.opt.pe.X : X
    opt = port_opt_view(sh.opt, i, X)
    params = port_opt_view(sh.params, i, X)
    return SchurComplementHierarchicalRiskParity(; opt = opt,
                                                 ser = port_opt_view(sh.ser, i, X),
                                                 params = params,
                                                 fb = view_child(sh.fb, i, X))
end
function non_investable_universe(sh::SchurComplementHierarchicalRiskParity, ni::VecStr)
    return rebuild_struct(sh, (; opt = non_investable_universe(sh.opt, ni)))
end
"""
    symmetric_step_up_matrix(n1::Integer, n2::Integer) -> AbstractMatrix

Build the matrix that carries a Schur complement between two halves of nearly equal size.

The augmentation subtracts a term that the other half shapes, so the result must come back to the size of the half that is augmented. This matrix is that map.

# Mathematical definition

```math
\\begin{align}
\\mathbf{M}_{n_1, n_2} &= \\begin{cases} \\mathbf{I}_{n_1} & n_1 = n_2\\,,\\\\ \\dfrac{1}{n_1} \\sum_{k=1}^{n_1} \\mathbf{E}_k & n_1 = n_2 + 1\\,,\\\\ \\dfrac{n_1}{n_2} \\mathbf{M}_{n_2, n_1}^\\intercal & n_1 = n_2 - 1\\,,\\end{cases}\\\\
\\mathbf{E}_k &= \\begin{pmatrix} \\boldsymbol{e}_1 & \\cdots & \\boldsymbol{e}_{k-1} & \\frac{1}{n_2} \\mathbf{1} & \\boldsymbol{e}_k & \\cdots & \\boldsymbol{e}_{n_2} \\end{pmatrix}^\\intercal\\,.
\\end{align}
```

Where:

  - ``\\mathbf{M}_{n_1, n_2}``: Symmetric step-up matrix of ``n_1`` rows and ``n_2`` columns.
  - ``n_1``, ``n_2``: Sizes of the half that is augmented and of the other half.
  - ``\\mathbf{E}_k``: The identity matrix of size ``n_2`` with a uniform row inserted at row ``k``.
  - ``\\boldsymbol{e}_j``: The ``j``-th unit vector of length ``n_2``.
  - ``\\mathbf{1}``: The vector of ``n_2`` ones.

``\\mathbf{M}_{n_1, n_2}`` averages the ``n_1`` positions that an extra uniform row can take. Every row of it sums to one in all three cases, so ``\\mathbf{M}_{n_1, n_2} \\mathbf{1} = \\mathbf{1}``.

# Arguments

  - `n1`: Size of the half that is augmented, and the number of rows.
  - `n2`: Size of the other half, and the number of columns.

# Validation

  - `abs(n1 - n2) <= 1`. A bisection makes halves that differ by at most one, so no other shape reaches this method from the recursion.

# Returns

  - `m::AbstractMatrix`: An `n1` by `n2` matrix. It is `LinearAlgebra.I(n1)` when `n1 == n2`.

# Related

  - [`schur_augmentation`](@ref)
  - [`SchurComplementHierarchicalRiskParity`](@ref)
"""
function symmetric_step_up_matrix(n1::Integer, n2::Integer)
    @argcheck(abs(n1 - n2) <= 1,
              DomainError((n1, n2),
                          "`n1` is $n1 and `n2` is $n2. A bisection produces halves that differ by at most one, so `abs(n1 - n2) <= 1` must hold."))

    if n1 == n2
        return LinearAlgebra.I(n1)
    elseif n1 < n2
        return transpose(symmetric_step_up_matrix(n2, n1)) * n1 / n2
    end

    m = zeros(n1, n2)
    row = fill(inv(n2), n2)
    e = LinearAlgebra.I(n2)
    for i in axes(m, 1)
        view(m, 1:(i - 1), :) .+= view(e, 1:(i - 1), :) ./ n1
        view(m, i, :) .+= row ./ n1
        view(m, (i + 1):n1, :) .+= view(e, i:n2, :) ./ n1
    end
    return m
end
"""
    positive_variance_solve(sigma::MatNum, M::MatNum, D::MatNum) -> MatNum

Solve `M \\ D` on the assets of the covariance block `sigma` that have a positive variance.

A block of a positive semidefinite matrix with a zero variance has a zero row and a zero column there, so it is singular. The row of the solution at that asset is zero. When `M` is `sigma` and the block of the other assets has an inverse, the solution is `pinv(sigma) * D`. This rule is not the limit of a small variance, because that limit depends on the path of the correlations of the asset. The test of a zero variance is exact and takes no tolerance.

# Arguments

  - `sigma`: Covariance block whose diagonal states the variances.
  - `M`: Square matrix of the system, of the size of `sigma`.
  - `D`: Right-hand side, with one row per asset of `sigma`.

# Returns

  - `X::MatNum`: The solution, of the size of `D`. It is `M \\ D` when every variance is positive.

# Related

  - [`schur_augmentation`](@ref)
  - [`positive_variance_isposdef`](@ref)
  - [`zero_variance_rows!`](@ref)
"""
function positive_variance_solve(sigma::MatNum, M::MatNum, D::MatNum)
    if !any(i -> iszero(sigma[i, i]), axes(sigma, 1))
        return M \ D
    end
    p = .!iszero.(LinearAlgebra.diag(sigma))
    X = zeros(promote_type(eltype(M), eltype(D)), size(D))
    X[p, :] = M[p, p] \ D[p, :]
    return X
end
"""
    positive_variance_isposdef(sigma::MatNum) -> Bool

Test whether a covariance block is positive definite on its assets of positive variance.

A constant asset has a variance of exactly zero, and no block that holds it is positive definite. The block is still valid when the row and the column of the asset are zero, and the rest of the block is positive definite. The allocation then reads the generalised inverse, see [`positive_variance_solve`](@ref).

# Arguments

  - `sigma`: Covariance block, usually the result of [`schur_augmentation`](@ref).

# Returns

  - `flag::Bool`: `true` when `sigma` is positive definite. `true` also when each asset of zero variance has a zero row, and the block of the other assets is positive definite.

# Related

  - [`positive_variance_solve`](@ref)
  - [`schur_complement_weights`](@ref)
  - [`posdef!`](@ref)
"""
function positive_variance_isposdef(sigma::MatNum)::Bool
    if LinearAlgebra.isposdef(sigma)
        return true
    end
    p = .!iszero.(LinearAlgebra.diag(sigma))
    return !all(p) &&
           all(iszero, view(sigma, .!p, :)) &&
           LinearAlgebra.isposdef(sigma[p, p])
end
"""
    schur_augmentation(A::MatNum, B::MatNum, C::MatNum, gamma::Number) -> MatNum

Augment the covariance block of one half with the information of the cross block.

The result is not always positive definite. [`schur_complement_weights`](@ref) repairs it or abandons the allocation, as [`SchurComplementParameters`](@ref)`.pdm` selects. When either half holds one asset, the function returns ``\\mathbf{\\Sigma}_{11}`` unchanged and does not apply the formula below.

An asset of zero variance has a zero row and a zero column in its block. In the other half, ``\\mathbf{\\Sigma}_{22}^{+}`` leaves it out, so it adds nothing to ``\\mathbf{A}`` or to ``\\mathbf{R}``. In the half that is augmented, its row and its column stay exactly zero, so the next split reads a variance of zero again.

# Mathematical definition

```math
\\begin{align}
\\mathbf{A} &= \\mathbf{\\Sigma}_{11} - \\gamma \\, \\mathbf{\\Sigma}_{12} \\mathbf{\\Sigma}_{22}^{+} \\mathbf{\\Sigma}_{21}\\,,\\\\
\\mathbf{R} &= \\mathbf{I} - \\gamma \\, \\mathbf{\\Sigma}_{12} \\mathbf{\\Sigma}_{22}^{+} \\mathbf{M}^\\intercal\\,,\\\\
\\hat{\\mathbf{\\Sigma}}_{11} &= \\frac{1}{2}\\left(\\mathbf{R}^{-1}\\mathbf{A} + \\left(\\mathbf{R}^{-1}\\mathbf{A}\\right)^\\intercal\\right)\\,.
\\end{align}
```

Where:

  - $(math_dict[:Sigma_blocks_sch])
  - $(math_dict[:Sigma22_pinv_sch])
  - $(math_dict[:gamma_sch])
  - $(math_dict[:A_sch])
  - $(math_dict[:M_step_up_sch])
  - $(math_dict[:I_identity])
  - $(math_dict[:R_sch])
  - $(math_dict[:Sigma_hat_sch])

# Algorithm

 1. When `gamma` is zero, or when `A` or `C` has one row, return `A` unchanged.
 2. Compute `A_aug`, the matrix ``\\mathbf{A}``, with a linear solve against `C`. Each solve goes through [`positive_variance_solve`](@ref), which leaves out the assets of zero variance.
 3. Build `m`, the [`symmetric_step_up_matrix`](@ref) of the sizes of `A` and `C`.
 4. Compute `r`, the matrix ``\\mathbf{R}``, with a linear solve against the transpose of `C`.
 5. Solve `r \\ A_aug`, and return the mean of the solution and its transpose.

# Arguments

  - `A`: Covariance block ``\\mathbf{\\Sigma}_{11}`` of the half that is augmented.
  - `B`: Cross block ``\\mathbf{\\Sigma}_{12}`` of the two halves, with the assets of `A` along the rows.
  - `C`: Covariance block ``\\mathbf{\\Sigma}_{22}`` of the other half.
  - `gamma`: Schur complement parameter in `[0, 1]`.

# Returns

  - `A_aug::MatNum`: The augmented block ``\\hat{\\mathbf{\\Sigma}}_{11}``. It is symmetric, and of the same size as `A`.

# Related

  - [`SchurComplementHierarchicalRiskParity`](@ref)
  - [`SchurComplementParameters`](@ref)
  - [`symmetric_step_up_matrix`](@ref)
  - [`naive_portfolio_risk`](@ref)
"""
function schur_augmentation(A::MatNum, B::MatNum, C::MatNum, gamma::Number)
    Na = size(A, 1)
    Nc = size(C, 1)
    if iszero(gamma) || isone(Na) || isone(Nc)
        return A
    end
    A_aug = A - gamma * B * positive_variance_solve(C, C, transpose(B))
    m = symmetric_step_up_matrix(Na, Nc)
    r = LinearAlgebra.I -
        gamma *
        transpose(positive_variance_solve(C, transpose(C), transpose(B))) *
        transpose(m)
    A_aug = positive_variance_solve(A, r, A_aug)
    return (A_aug + transpose(A_aug)) / 2
end
"""
    naive_portfolio_risk(r::Sd_Var, sigma::MatNum) -> Number

Compute the risk of the naive risk parity portfolio of a covariance block.

The weights are the inverse variances of the block for both measures, and the measure changes only what the function does with the quadratic form. So the weights match the naive weights of [`HierarchicalRiskParity`](@ref) under a [`Variance`](@ref) measure, and differ from its inverse volatility weights under a [`StandardDeviation`](@ref) measure. `sigma` is usually an augmented block, so its diagonal is not a plain asset variance. When the diagonal holds a zero, the weights follow the rule for a zero risk that [`normalise_inverse_risks!`](@ref) states.

# Mathematical definition

```math
\\begin{align}
\\tilde{w}_i &= \\frac{\\Sigma_{ii}^{-1}}{\\sum_{j} \\Sigma_{jj}^{-1}}\\,,\\\\
\\tilde{\\rho} &= \\begin{cases} \\tilde{\\boldsymbol{w}}^\\intercal \\mathbf{\\Sigma} \\tilde{\\boldsymbol{w}} & \\textrm{for a variance}\\,,\\\\ \\sqrt{\\tilde{\\boldsymbol{w}}^\\intercal \\mathbf{\\Sigma} \\tilde{\\boldsymbol{w}}} & \\textrm{for a standard deviation}\\,. \\end{cases}
\\end{align}
```

Where:

  - ``\\mathbf{\\Sigma}``: The block `sigma`, with entries ``\\Sigma_{ij}``.
  - $(math_dict[:w_naive_sch])
  - ``\\tilde{\\rho}``: The risk that the function returns, the ``\\tilde{\\rho}(C)`` of [`SchurComplementHierarchicalRiskParity`](@ref) when `sigma` is the augmented block of a half ``C``.

# Arguments

  - `r`: Risk measure, which selects the case of the definition.
  - `sigma`: Covariance block, usually the result of [`schur_augmentation`](@ref).

# Returns

  - `risk::Number`: The risk ``\\tilde{\\rho}`` under `r`.

# Related

  - [`Variance`](@ref)
  - [`StandardDeviation`](@ref)
  - [`Sd_Var`](@ref)
  - [`schur_augmentation`](@ref)
  - [`schur_complement_weights`](@ref)
"""
function naive_portfolio_risk(::Variance, sigma::MatNum)
    rk = LinearAlgebra.diag(sigma)
    w = normalise_inverse_risks!(inv.(rk), rk)
    return checked_quadratic_form(w, sigma)
end
function naive_portfolio_risk(::StandardDeviation, sigma::MatNum)
    rk = LinearAlgebra.diag(sigma)
    w = normalise_inverse_risks!(inv.(rk), rk)
    return sqrt(checked_quadratic_form(w, sigma))
end
"""
    schur_complement_weights(pr::AbstractPriorResult, items::VecVecInt,
                             wb::WeightBounds, params::SchurComplementParameters,
                             gamma::Option{<:Number} = nothing) -> Tuple

Run the Schur complement recursion at one value of ``\\gamma``.

This method takes a [`NonMonotonicSchurComplement`](@ref) bundle. The [`MonotonicSchurComplement`](@ref) method searches over ``\\gamma`` and calls this method at each value it tries. [`SchurComplementHierarchicalRiskParity`](@ref) states the mathematics.

# Algorithm

 1. Resolve the measure `r` of the bundle against `pr` with [`factory`](@ref).
 2. Take `gamma` from the argument, or from `params.gamma` when the argument is `nothing`.
 3. Run the recursive bisection with [`schur_split_weights`](@ref), giving `w`.

# Arguments

  - `pr`: Prior result. Its covariance matrix is the default of the measure, and its `X` gives the number of assets and the number type of the weights.
  - `items`: The leaf orders to split. The recursion starts from one entry, the whole leaf order of the dendrogram.
  - `wb`: Resolved weight bounds, which clamp the weights of the two halves at each split.
  - `params`: The bundle. The method reads `r`, `gamma` and `pdm`.
  - `gamma`: A value that overrides `params.gamma`, or `nothing` to use the field. The monotonic search passes each value it tries in this argument.

# Validation

  - When `params.pdm` is not `nothing`, a repair that fails on the values of a block is rethrown as a [`SingularFitError`](@ref) that names `gamma`, so a solve falls back. [`repair_augmented_blocks!`](@ref) states the errors that it rethrows.

# Returns

  - `(w, gamma, r)::Tuple`: The weights, the value of ``\\gamma`` the recursion ran at, and the measure that [`factory`](@ref) resolved. The weights sum to one. `w` is `nothing` when `params.pdm` is `nothing` and an augmented block is not positive definite. [`assert_schur_weights`](@ref) turns that `nothing` into an error for a caller that keeps the weights.

# Related

  - [`SchurComplementHierarchicalRiskParity`](@ref)
  - [`SchurComplementParameters`](@ref)
  - [`schur_augmentation`](@ref)
  - [`naive_portfolio_risk`](@ref)
  - [`split_factor_weight_constraints`](@ref)
  - [`repair_augmented_blocks!`](@ref)
  - [`assert_schur_weights`](@ref)
"""
function schur_complement_weights(pr::AbstractPriorResult, items::VecVecInt,
                                  wb::WeightBounds,
                                  params::SchurComplementParameters{<:Any, <:Any, <:Any,
                                                                    <:NonMonotonicSchurComplement},
                                  gamma::Option{<:Number} = nothing)
    r = factory(params.r, pr)
    gamma = isnothing(gamma) ? params.gamma : gamma
    w = schur_split_weights(pr, items, wb, r, gamma, params.pdm)
    # The resolved measure is threaded out beside `gamma`. It is computed here and was
    # discarded before, so the result had no way to name what it optimised.
    return w, gamma, r
end
"""
    schur_split_weights(pr::AbstractPriorResult, items::VecVecInt, wb::WeightBounds,
                        r::Sd_Var, gamma::Number,
                        pdm::Option{<:AbstractPositiveDefiniteEstimator},
                        wl::Option{<:WeightLevels} = nothing) -> Option{VecNum}

Runs the recursive bisection of the Schur complement allocation at one value of ``\\gamma``.

# Algorithm

 1. Copy the covariance matrix of `r` into `sigma`, and set every entry of the weights `w` to one.
 2. Split each entry of `items` of more than one leaf into its halves with [`bisected_parts`](@ref), giving the new `items`. Stop when no entry has more than one leaf.
 3. For each pair of halves `lc` and `rc`, read the blocks `A` and `C` of `sigma`. When `lc` holds more than one leaf, augment both blocks with [`schur_augmentation`](@ref). The results are `A_aug` and `C_aug`. Otherwise `A_aug` and `C_aug` are `A` and `C`.
 4. When `pdm` is not `nothing`, repair `A_aug` and `C_aug` with it through [`repair_augmented_blocks!`](@ref). When `pdm` is `nothing` and either block fails [`positive_variance_isposdef`](@ref), return `nothing`.
 5. Write `A_aug` and `C_aug` back into `sigma`. A later split then reads the augmented and repaired blocks.
 6. Compute the risks `lrisk` and `rrisk` of the two blocks with [`naive_portfolio_risk`](@ref), and share the weight of the part with [`split_part!`](@ref). Go back to step 2.

# Arguments

  - `pr`: Prior result. Its `X` gives the number of assets and the number type of the weights.
  - `items`: The leaf orders to split.
  - `wb`: Resolved weight bounds, one bound for each asset on each side.
  - `r`: The measure, with a covariance matrix.
  - `gamma`: The value of ``\\gamma``.
  - `pdm`: The positive-definite repair of an augmented block, or `nothing` for no repair.
  - `wl`: The levels that the walk fills, or `nothing`.

# Returns

  - `w::Option{VecNum}`: The weights, or `nothing` when `pdm` is `nothing` and an augmented block is not positive definite.

# Related

  - [`schur_complement_weights`](@ref)
  - [`schur_complement_levels`](@ref)
"""
function schur_split_weights(pr::AbstractPriorResult, items::VecVecInt, wb::WeightBounds,
                             r::Sd_Var, gamma::Number,
                             pdm::Option{<:AbstractPositiveDefiniteEstimator},
                             wl::Option{<:WeightLevels} = nothing)
    sigma = ismutable(r.sigma) ? copy(r.sigma) : Matrix(r.sigma)
    X = pr.X
    w = ones(eltype(X), size(X, 2))
    while length(items) > 0
        items = bisected_parts(items)
        for i in 1:2:length(items)
            lc = items[i]
            rc = items[i + 1]
            # Copies, not views: the write-backs into `sigma` below (and `posdef!`) must
            # not alias the blocks being augmented.
            A = sigma[lc, lc]
            C = sigma[rc, rc]
            if length(lc) <= 1
                A_aug = A
                C_aug = C
            else
                B = sigma[lc, rc]
                A_aug = schur_augmentation(A, B, C, gamma)
                C_aug = schur_augmentation(C, transpose(B), A, gamma)
            end
            if !isnothing(pdm)
                repair_augmented_blocks!(pdm, A_aug, C_aug, gamma)
            elseif !positive_variance_isposdef(A_aug) || !positive_variance_isposdef(C_aug)
                # The monotonic search treats `nothing` as an infinite risk.
                return nothing
            end
            # After the repair, so that a later split reads the repaired blocks.
            sigma[lc, lc] = A_aug
            sigma[rc, rc] = C_aug
            lrisk = naive_portfolio_risk(r, A_aug)
            rrisk = naive_portfolio_risk(r, C_aug)
            split_part!(w, wl, wb, lc, rc, lrisk, rrisk)
        end
    end
    return w
end
"""
    schur_complement_levels(pr::AbstractPriorResult, items::VecVecInt, wb::WeightBounds,
                            params::SchurComplementParameters, gamma::Number, r::Sd_Var)
        -> Option{WeightLevels}

Gives the coefficient and the level of each raw weight of a Schur complement allocation.

A second run of [`schur_split_weights`](@ref) at the value of ``\\gamma`` of the allocation fills them. A head calls it through [`zero_weight_levels`](@ref), so a book with no weight of zero runs no second walk. A book whose zeros all come from upper bounds of zero runs none.

# Arguments

  - `pr`, `items`, `wb`, `params`: The arguments of [`schur_complement_weights`](@ref).
  - `gamma`, `r`: The value of ``\\gamma`` and the measure that [`schur_complement_weights`](@ref) returned.

# Returns

  - `wl::Option{WeightLevels}`: The levels, or `nothing` when [`schur_repair_flag`](@ref) gives `nothing` for the algorithm.

# Related

  - [`split_part_levels!`](@ref)
  - [`mixed_weight_levels`](@ref)
"""
function schur_complement_levels(pr::AbstractPriorResult, items::VecVecInt,
                                 wb::WeightBounds, params::SchurComplementParameters,
                                 gamma::Number, r::Sd_Var)
    flag = schur_repair_flag(params.gamma_rule, !isnothing(params.pdm), params.gamma)
    if isnothing(flag)
        return nothing
    end
    N = size(pr.X, 2)
    wl = WeightLevels(ones(eltype(pr.X), N), zeros(Int, N))
    schur_split_weights(pr, items, wb, r, gamma, ifelse(flag, params.pdm, nothing), wl)
    return wl
end
"""
    schur_books(wis::VecVecNum, pr::AbstractPriorResult, items::VecVecInt, wb::WeightBounds,
                params::AbstractVector, gammas::AbstractVector, rs::AbstractVector)

Gives the books of the blend of a vector of bundles, for [`finalise_mixed_weights`](@ref).

A blend calls it only when it holds a weight of zero. The answer is lazy, so each allocation computes its levels when the mix reads them.

# Arguments

  - `wis`: The weights of each allocation.
  - `pr`, `items`, `wb`: The arguments of [`schur_complement_weights`](@ref).
  - `params`, `gammas`, `rs`: The bundles, and the value of ``\\gamma`` and the measure of each allocation.

# Returns

  - `books`: One entry `(idx, u, l)` for each allocation: the positions of its assets, its weights, and its levels or `nothing`.

# Related

  - [`schur_complement_levels`](@ref)
  - [`mixed_weight_levels`](@ref)
"""
function schur_books(wis::VecVecNum, pr::AbstractPriorResult, items::VecVecInt,
                     wb::WeightBounds, params::AbstractVector, gammas::AbstractVector,
                     rs::AbstractVector)
    return ((eachindex(wis[i]), wis[i],
             zero_weight_levels(wis[i], wb, schur_complement_levels, pr, items, wb,
                                params[i], gammas[i], rs[i])) for i in eachindex(wis))
end
"""
    schur_repair_flag(alg::AbstractSchurComplementAlgorithm, flag::Bool, gamma::Number)
        -> Option{Bool}

Tells whether a [`NonMonotonicSchurComplement`](@ref) allocation repairs its augmented blocks when it has the weights of `alg`, or gives `nothing`.

The allocation runs at the value of ``\\gamma`` that [`schur_complement_weights`](@ref) returned, with the other fields of the bundle. The library runs it again to find the ratios of the weights that are exactly zero, see [`schur_complement_levels`](@ref). With `nothing` it does not, and the zeros then hold no ratios.

# Algorithm

 1. `alg` is a [`NonMonotonicSchurComplement`](@ref): return `flag`.
 2. `alg` is a [`MonotonicSchurComplement`](@ref): its search runs with no repair, so return `false`. With `gamma` at zero there is no search, so return `flag`.
 3. `alg` is any other algorithm: return `nothing`. An algorithm of your own adds a method, see the Interfaces section of [`AbstractSchurComplementAlgorithm`](@ref).

# Arguments

  - `alg`, `gamma`: The fields of the bundle.
  - `flag`: Whether the bundle repairs its augmented blocks, `!isnothing(params.pdm)`.

# Returns

  - `flag::Option{Bool}`: Whether the allocation repairs its augmented blocks, or `nothing`.

# Related

  - [`AbstractSchurComplementAlgorithm`](@ref)
  - [`SchurComplementParameters`](@ref)
"""
function schur_repair_flag(::AbstractSchurComplementAlgorithm, ::Bool, ::Number)::Nothing
    return nothing
end
function schur_repair_flag(::NonMonotonicSchurComplement, flag::Bool, ::Number)::Bool
    return flag
end
function schur_repair_flag(::MonotonicSchurComplement, flag::Bool, gamma::Number)::Bool
    return iszero(gamma) && flag
end
"""
    schur_complement_binary_search(objective::Function, lgamma::Number, hgamma::Number,
                                   lrisk::Number, lw::Option{<:VecNum},
                                   tol::Number = 1e-4,
                                   max_iters::Option{<:Integer} = nothing,
                                   strict::Bool = false) -> Tuple

Bisect a bracket that holds the turning point of the portfolio variance in ``\\gamma``.

The scan of [`MonotonicSchurComplement`](@ref) gives a bracket in which the portfolio variance stops falling. This method halves the bracket until it is at most `tol` wide. The returned weights are always the weights of the returned value of ``\\gamma``, because a midpoint that the test rejects never replaces the weights of the incumbent.

# Algorithm

 1. When `max_iters` is `nothing`, derive the budget `max(1, ceil(Int, log2((hgamma - lgamma) / tol) * 2 + 1))`.
 2. Keep the first `lgamma` and `lrisk` as the start of the bracket.
 3. Evaluate `objective` at the midpoint `mgamma`, giving the weights `mw` and the variance `risk`.
 4. When `mw` exists and `risk` is not above `lrisk`, probe the slope. Evaluate `objective` at `max(0, mgamma - tol)`, or reuse the variance at the start when the probe is the start. When `risk` is not above that variance either, the variance still falls at the midpoint, so `mgamma`, `risk` and `mw` become the incumbent `lgamma`, `lrisk` and `lw`. Otherwise `mgamma` becomes `hgamma`.
 5. Stop when the incumbent is above the start, `mw` exists, and the bracket is at most `tol` wide. Otherwise go back to step 3, at most `max_iters` times.
 6. When the bracket is still wider than `tol`, report it through [`strict_diagnostic`](@ref). Return `lw` and `lgamma`.

Step 5 does not stop before a midpoint passes, so a narrow bracket still halves towards its start. A decrease of the variance just above the start is still a decrease, and a turning point below `tol` is found above the start. Step 5 also does not stop at a midpoint that fails, so the bisection moves to the largest value at which the allocation exists. When no midpoint passes the test of step 4, the answer is the first `lgamma`. The scan measured that the variance falls up to that value.

# Arguments

  - `objective`: Takes a value of ``\\gamma`` and returns `(w, risk)`. `w` is `nothing` and `risk` is the largest value of its type when the allocation fails.
  - `lgamma`: Lower end of the bracket, and the incumbent.
  - `hgamma`: Upper end of the bracket.
  - `lrisk`: The variance at `lgamma`, which a midpoint must not exceed.
  - `lw`: The weights at `lgamma`.
  - `tol`: Width at which the bracket is narrow enough, and the step of the one-sided slope test.
  - `max_iters`: Budget of bisections. `nothing` derives one from the bracket and `tol`.
  - `strict`: Whether a bracket that stays wider than `tol` throws instead of a warning.

# Validation

  - With `strict = true`, a bracket that stays wider than `tol` after `max_iters` bisections throws an `ArgumentError`. With `strict = false` it logs a warning. The derived budget always narrows the bracket, because each bisection halves it.

# Returns

  - `(w, gamma)::Tuple`: The lower end of the last bracket, and the weights at it.

# Related

  - [`MonotonicSchurComplement`](@ref)
  - [`schur_complement_weights`](@ref)
  - [`SchurComplementHierarchicalRiskParity`](@ref)
"""
function schur_complement_binary_search(objective::Function, lgamma::Number, hgamma::Number,
                                        lrisk::Number, lw::Option{<:VecNum},
                                        tol::Number = 1e-4,
                                        max_iters::Option{<:Integer} = nothing,
                                        strict::Bool = false)
    if isnothing(max_iters)
        # A bracket narrower than about `0.7 * tol` derives a budget below one.
        max_iters = max(1, ceil(Int, log2((hgamma - lgamma) / tol) * 2 + 1))
    end
    # The start of the bracket, where the scan measured the variance.
    sgamma, srisk = lgamma, lrisk
    for _ in 1:max_iters
        mgamma = (lgamma + hgamma) / 2
        mw, risk = objective(mgamma)
        # A midpoint that fails, or whose variance is higher, selects the lower half
        # without a probe of the slope.
        accept = !isnothing(mw) && risk <= lrisk
        if accept
            # The probe stays in [0, gamma]. At the start of the bracket it reuses the
            # variance of the scan.
            pgamma = max(zero(mgamma), mgamma - tol)
            accept = risk <= (pgamma == sgamma ? srisk : objective(pgamma)[2])
        end
        if accept
            # The variance still falls at the midpoint: it becomes the incumbent.
            lgamma, lrisk, lw = mgamma, risk, mw
        else
            # The turning point lies below the midpoint. The incumbent keeps its weights.
            hgamma = mgamma
        end
        # Until a midpoint passes, a narrow bracket still halves towards its start, because
        # a decrease just above the start is still a decrease. A midpoint that fails also
        # continues the halving, towards the value where the allocation starts to fail.
        if lgamma > sgamma && !isnothing(mw) && hgamma - lgamma <= tol
            break
        end
    end
    if hgamma - lgamma > tol
        msg = "Binary search did not converge within the specified tolerance: tol => $tol"
        strict_diagnostic(msg, strict; id = @log_id())
    end
    return lw, lgamma
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Search ``[0, \\gamma]`` for the turning point of the portfolio variance, then allocate at it.

[`MonotonicSchurComplement`](@ref) states the definition of the value that the search finds and the steps of this method. Every evaluation calls the [`NonMonotonicSchurComplement`](@ref) method with the repair off, so a value that fails scores the largest value of the weight type. The returned weights are always the weights at the returned value of ``\\gamma``. Each evaluation reads its variance through [`checked_quadratic_form`](@ref). A negative variance beyond rounding raises a [`SingularFitError`](@ref), and the solve falls back.

# Related

  - [`schur_complement_weights`](@ref)
  - [`MonotonicSchurComplement`](@ref)
  - [`SchurComplementHierarchicalRiskParity`](@ref)
"""
function schur_complement_weights(pr::AbstractPriorResult, items::VecVecInt,
                                  wb::WeightBounds,
                                  params::SchurComplementParameters{<:Any, <:Any, <:Any,
                                                                    <:MonotonicSchurComplement})
    max_gamma = params.gamma
    r = factory(params.r, pr)
    # The type of the weights, so a failed allocation scores the largest value of that type.
    T = eltype(pr.X)
    if iszero(max_gamma)
        nm_zero = SchurComplementParameters(; r = r, gamma = max_gamma, pdm = params.pdm,
                                            gamma_rule = NonMonotonicSchurComplement())
        wi, gi, _ = schur_complement_weights(pr, items, wb, nm_zero)
        return wi, gi, r
    end
    nm_params = SchurComplementParameters(; r = r, gamma = max_gamma, pdm = nothing,
                                          gamma_rule = NonMonotonicSchurComplement())
    # `wx`, not `w`: a closure that assigns a name the enclosing function also assigns
    # rebinds the enclosing variable, so each call would overwrite the scan's weights.
    function objective(x::Number)
        wx = schur_complement_weights(pr, items, wb, nm_params, x)[1]
        # A negative form beyond rounding has no value, so the scan does not pick it (#2740).
        risk = isnothing(wx) ? typemax(T) : checked_quadratic_form(wx, r.sigma)
        return wx, risk
    end
    (; tol, max_iters, strict) = params.gamma_rule
    gammas = range(zero(max_gamma), max_gamma; length = params.gamma_rule.N)
    # The two previous scan points, `i - 2` and `i - 1`, with their weights.
    w2, risk2 = w1, risk1 = objective(gammas[1])
    risk0 = risk1
    for i in 2:length(gammas)
        w, risk = objective(gammas[i])
        if risk >= risk1
            # The turning point lies in [gammas[i - 2], gammas[i]], or in
            # [gammas[1], gammas[2]] when the variance rises at the first step.
            lidx, lw, lrisk = i == 2 ? (1, w1, risk1) : (i - 2, w2, risk2)
            wi, gi = schur_complement_binary_search(objective, gammas[lidx], gammas[i],
                                                    lrisk, lw, tol, max_iters, strict)
            return wi, gi, r
        end
        w2, risk2 = w1, risk1
        w1, risk1 = w, risk
    end
    # No turning point in the scan: check the derivative at the last gamma. The probe stays
    # in [0, gamma], so a range narrower than `tol` reuses the variance at zero.
    if risk1 <= (max_gamma <= tol ? risk0 : objective(max_gamma - tol)[2])
        return w1, max_gamma, r
    end
    # The turning point lies between the last two gammas.
    wi, gi = schur_complement_binary_search(objective, gammas[end - 1], gammas[end], risk2,
                                            w2, tol, max_iters, strict)
    return wi, gi, r
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Repairs the two augmented blocks of one split of [`schur_complement_weights`](@ref) in place.

This function is an implementation detail and is not intended for direct use. The augmented blocks depend on the window as much as on `gamma`. A repair that fails on their values fails the solve with a [`SingularFitError`](@ref) that names `gamma`, and the solve falls back.

# Arguments

  - `pdm`: The positive-definite repair, `params.pdm`.
  - `A_aug`: The augmented block of the left cluster.
  - `C_aug`: The augmented block of the right cluster.
  - `gamma`: The value of `gamma` the allocation runs with.

# Validation

  - The repair of each block succeeds. A `DomainError`, a `LinearAlgebra.PosDefException` or a [`PositiveDefiniteRepairError`](@ref) of the repair is rethrown as a [`SingularFitError`](@ref). A negative diagonal entry gives a `DomainError`. [`posdef!`](@ref) raises a [`PositiveDefiniteRepairError`](@ref) on a result that is not positive semidefinite to round-off. Every other error is rethrown as it is.

# Returns

  - `nothing`.

# Related

  - [`schur_complement_weights`](@ref)
  - [`posdef!`](@ref)
  - [`assert_schur_weights`](@ref)
"""
function repair_augmented_blocks!(pdm::AbstractPositiveDefiniteEstimator, A_aug::MatNum,
                                  C_aug::MatNum, gamma::Number)::Nothing
    try
        posdef!(pdm, A_aug)
        posdef!(pdm, C_aug)
    catch e
        # The blocks depend on the window as much as on `gamma`, so a repair that fails on
        # their values fails the solve, and it falls back (#2748).
        if !(isa(e,
                 Union{DomainError, PositiveDefiniteRepairError,
                       LinearAlgebra.PosDefException}))
            rethrow()
        end
        throw(SingularFitError("Augmented matrix could not be made positive definite. Use `MonotonicSchurComplement()` or reduce gamma: $gamma. Original error: $(sprint(showerror, e))"))
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Assert that [`schur_complement_weights`](@ref) produced a weight vector.

A [`SchurComplementParameters`](@ref) with `pdm = nothing` does not repair an augmented block that is not positive definite. The recursion then abandons the allocation and returns `nothing`, which the monotonic search reads as a failure. A caller that keeps the weights gets the reason as an error instead.

# Arguments

  - `w`: Weight vector returned by [`schur_complement_weights`](@ref), or `nothing`.
  - `gamma`: The value of `gamma` the allocation ran with.

# Validation

  - `!isnothing(w)`. Otherwise it throws a [`SingularFitError`](@ref) that names `gamma` and the three remedies. The augmented block depends on the window as much as on `gamma`, so a solve falls back.

# Returns

  - `nothing`.

# Related

  - [`schur_complement_weights`](@ref)
  - [`SchurComplementParameters`](@ref)
"""
function assert_schur_weights(w::Option{<:VecNum}, gamma::Number)::Nothing
    # The augmented block depends on the window as much as on `gamma`, so the solve falls
    # back (#2748).
    @argcheck(!isnothing(w),
              SingularFitError("Augmented matrix is not positive definite at gamma = $gamma, and `pdm = nothing` disables the positive-definite repair. Set `pdm = PositiveDefinite()`, use `MonotonicSchurComplement()`, or reduce gamma."))
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Fit a Schur complement allocation with one bundle.

[`optimise`](@ref) calls this method. [`SchurComplementHierarchicalRiskParity`](@ref) states its steps under `# Algorithm`. The weights, their bounds and the fee take the element type of the returns, so a `Float32` matrix stays in `Float32`.

Recursive bisection splits the leaf order of the dendrogram, so that order is the input of the algorithm. The `branchorder` field of the clustering algorithm states it, see [`AbstractBranchOrder`](@ref).

# Arguments

  - `sh`: The Schur complement hierarchical risk parity optimiser.
  - $(arg_dict[:rd]) When `sh.opt.pe` is a prior result, the fit itself does not read `rd`, but the clustering and a fallback can read it.
  - `rmsk`: The mask of a fit again after a refusal, or `nothing` on the first fit.
  - `kwargs`: Absorbed and ignored.

# Related

  - [`SchurComplementHierarchicalRiskParity`](@ref)
  - [`optimise`](@ref)
  - [`optimise_once`](@ref)
"""
function optimise_once(sh::SchurComplementHierarchicalRiskParity{<:Any, <:Any, <:Any},
                       rd::Option{<:ReturnsResult} = nothing;
                       rmsk::Option{BitVector} = nothing, kwargs...)
    sh = reset_time_dependent_estimator(sh)
    pr = prior(sh.opt.pe, rd)
    # Resolve the fee on the caller's universe before `investable_reduction` narrows `sets`,
    # as `HierarchicalRiskParity` does. The allocation reads no fee: its measure is a
    # variance or a standard deviation, which a fee does not move. The result holds the
    # fee, and the net returns and a fold's forced exit read it there.
    # An asset that a `FeatureDistance` of the clustering cannot read in the window of its
    # Asset Panel departs with the non-investable assets (`feature_readable_mask`). So does
    # an asset with a gap in the rows that a plain graph reader reads (`graph_reader_mask`).
    # A fit again after a refusal of the distance reader passes its mask as `rmsk`.
    imsk = distance_reader_entry_mask((sh.ser, finaliser_readers(sh.opt.wf)...), pr, rd,
                                      sh.opt.strict; rmsk = rmsk)
    # A split factor is a quotient of two risks, so the weights, their bounds and the fee
    # take the type of the returns. A `Float32` sample stays in `Float32`.
    T = eltype(pr.X)
    fees = investable_fees_view(fees_constraints(sh.opt.fees, sh.opt.sets;
                                                 strict = sh.opt.strict, datatype = T),
                                imsk, pr.X)
    # The block of the weight finaliser resolves its names on the same universe, and follows
    # the mask as the fee does.
    wf = investable_finaliser(sh.opt.wf, sh.opt.sets, sh.opt.strict, imsk, pr.X)
    # The prior fits on the coverage universe and returns a result on the full asset
    # universe, where an asset it could not estimate carries `NaN`. Reduce once, here: the
    # augmented matrix the Schur complement builds is finite, and the leaf permutation
    # indexes the investable universe. The weights are expanded back in
    # `SchurComplementHierarchicalRiskParityResult`.
    sh0, pr0, rd0 = sh, pr, rd
    _, pr, sh, rd = investable_reduction(pr, sh, rd, imsk)
    X = pr.X
    # Recursive bisection splits the order of the seriation.
    # A distance reader that refuses an asset the prior kept raises before it orders. Fit
    # again from the same prior result, without that asset (`distance_reader_refusal_mask`).
    ser = distance_reader_call(seriate, sh.ser, pr; rd = rd,
                               implied_volatility_kwargs(rd)...)
    rwf = distance_reader_call(fit_finaliser_readers, wf, pr, rd, sh.opt.strict)
    if ser isa DistanceReaderRefusalError || rwf isa DistanceReaderRefusalError
        err = ser isa DistanceReaderRefusalError ? ser : rwf
        return optimise_once(rebuild_struct(sh0,
                                            (; opt = rebuild_struct(sh0.opt, (; pe = pr0)))),
                             rd0;
                             rmsk = distance_reader_refusal_mask(err, imsk, rd0,
                                                                 sh0.opt.strict), kwargs...)
    end
    assert_seriation_universe(ser, size(X, 2))
    items = [ser.order]
    wb = weight_bounds_constraints(sh.opt.wb, sh.opt.sets; rd = rd, N = size(X, 2),
                                   strict = sh.opt.strict, datatype = T)
    # The estimator method keeps a scalar or a `nothing` side. The split sums the bounds of
    # each half, so this call expands such a side to one bound per asset.
    wb = weight_bounds_constraints(wb; N = size(X, 2), datatype = T)
    w, gamma, r = schur_complement_weights(pr, items, wb, sh.params)
    assert_schur_weights(w, gamma)
    wl = zero_weight_levels(w, wb, schur_complement_levels, pr, items, wb, sh.params, gamma,
                            r)
    retcode, w, wl = finalise_levelled_weights(rwf, wb, w, wl, pr, rd, sh.opt.sets, fees,
                                               sh.opt.strict)
    return SchurComplementHierarchicalRiskParityResult(; pr = pr, wb = wb, ser = ser,
                                                       fees = fees, r = r, gamma = gamma,
                                                       retcode = retcode, w = w, wl = wl,
                                                       imsk = imsk, fb = nothing)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Fit a Schur complement allocation with a vector of bundles, and blend their portfolios.

[`optimise`](@ref) calls this method. It runs the steps of the single-bundle method, with step 7 of the `# Algorithm` of [`SchurComplementHierarchicalRiskParity`](@ref) once per bundle. The result holds one measure and one value of ``\\gamma`` per bundle.

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{w} &= \\frac{\\sum_{k=1}^{K} s_k \\boldsymbol{w}_k}{\\sum_{k=1}^{K} s_k}\\,.
\\end{align}
```

Where:

  - ``\\boldsymbol{w}``: Blended weights, before the weight finaliser.
  - ``K``: Number of bundles.
  - ``s_k``: Scale of the measure of bundle ``k``, its `r.settings.scale`.
  - ``\\boldsymbol{w}_k``: Weights of the allocation of bundle ``k``, which sum to one.

The denominator is the sum of the blended weights, because each ``\\boldsymbol{w}_k`` sums to one.

# Arguments

  - `sh`: The Schur complement hierarchical risk parity optimiser, with a vector of bundles.
  - $(arg_dict[:rd]) When `sh.opt.pe` is a prior result, the fit itself does not read `rd`, but the clustering and a fallback can read it.
  - `rmsk`: The mask of a fit again after a refusal, or `nothing` on the first fit.
  - `kwargs`: Absorbed and ignored.

# Related

  - [`SchurComplementHierarchicalRiskParity`](@ref)
  - [`optimise`](@ref)
  - [`optimise_once`](@ref)
"""
function optimise_once(sh::SchurComplementHierarchicalRiskParity{<:Any, <:Any,
                                                                 <:AbstractVector},
                       rd::Option{<:ReturnsResult} = nothing;
                       rmsk::Option{BitVector} = nothing, kwargs...)
    sh = reset_time_dependent_estimator(sh)
    pr = prior(sh.opt.pe, rd)
    # Resolve the fee on the caller's universe before `investable_reduction` narrows `sets`,
    # as `HierarchicalRiskParity` does. The allocation reads no fee: its measure is a
    # variance or a standard deviation, which a fee does not move. The result holds the
    # fee, and the net returns and a fold's forced exit read it there.
    # An asset that a `FeatureDistance` of the clustering cannot read in the window of its
    # Asset Panel departs with the non-investable assets (`feature_readable_mask`). So does
    # an asset with a gap in the rows that a plain graph reader reads (`graph_reader_mask`).
    # A fit again after a refusal of the distance reader passes its mask as `rmsk`.
    imsk = distance_reader_entry_mask((sh.ser, finaliser_readers(sh.opt.wf)...), pr, rd,
                                      sh.opt.strict; rmsk = rmsk)
    # A split factor is a quotient of two risks, so the weights, their bounds and the fee
    # take the type of the returns. A `Float32` sample stays in `Float32`.
    T = eltype(pr.X)
    fees = investable_fees_view(fees_constraints(sh.opt.fees, sh.opt.sets;
                                                 strict = sh.opt.strict, datatype = T),
                                imsk, pr.X)
    # The block of the weight finaliser resolves its names on the same universe, and follows
    # the mask as the fee does.
    wf = investable_finaliser(sh.opt.wf, sh.opt.sets, sh.opt.strict, imsk, pr.X)
    # The prior fits on the coverage universe and returns a result on the full asset
    # universe, where an asset it could not estimate carries `NaN`. Reduce once, here: the
    # augmented matrix the Schur complement builds is finite, and the leaf permutation
    # indexes the investable universe. The weights are expanded back in
    # `SchurComplementHierarchicalRiskParityResult`.
    sh0, pr0, rd0 = sh, pr, rd
    _, pr, sh, rd = investable_reduction(pr, sh, rd, imsk)
    X = pr.X
    # Recursive bisection splits the order of the seriation.
    # A distance reader that refuses an asset the prior kept raises before it orders. Fit
    # again from the same prior result, without that asset (`distance_reader_refusal_mask`).
    ser = distance_reader_call(seriate, sh.ser, pr; rd = rd,
                               implied_volatility_kwargs(rd)...)
    rwf = distance_reader_call(fit_finaliser_readers, wf, pr, rd, sh.opt.strict)
    if ser isa DistanceReaderRefusalError || rwf isa DistanceReaderRefusalError
        err = ser isa DistanceReaderRefusalError ? ser : rwf
        return optimise_once(rebuild_struct(sh0,
                                            (; opt = rebuild_struct(sh0.opt, (; pe = pr0)))),
                             rd0;
                             rmsk = distance_reader_refusal_mask(err, imsk, rd0,
                                                                 sh0.opt.strict), kwargs...)
    end
    assert_seriation_universe(ser, size(X, 2))
    items = [ser.order]
    wb = weight_bounds_constraints(sh.opt.wb, sh.opt.sets; rd = rd, N = size(X, 2),
                                   strict = sh.opt.strict, datatype = T)
    # As in the single-measure method: one bound per asset on each side.
    wb = weight_bounds_constraints(wb; N = size(X, 2), datatype = T)
    params = sh.params
    # Each bundle returns the `gamma` it ran at, of that bundle's own type. The vector
    # literal below promotes them to one type. The two vectors name the families that the
    # result admits (#1979).
    gammas = Vector{Number}(undef, length(params))
    rs = Vector{Sd_Var}(undef, length(params))
    w = zeros(T, size(X, 2))
    wis = Vector{Vector{T}}(undef, length(params))
    for (i, ps) in enumerate(params)
        wi, gamma, ri = schur_complement_weights(pr, items, wb, ps)
        assert_schur_weights(wi, gamma)
        w .+= ps.r.settings.scale * wi
        gammas[i] = gamma
        rs[i] = ri
        wis[i] = wi
    end
    s = sum(w)
    w /= s
    # A mix with no zero has no levels, so it builds neither the books nor their coefficients.
    d = any(iszero, w) ? map(ps -> ps.r.settings.scale / s, params) : nothing
    books = isnothing(d) ? nothing : schur_books(wis, pr, items, wb, params, gammas, rs)
    retcode, w, wl = finalise_mixed_weights(rwf, wb, w, d, nothing, books, pr, rd,
                                            sh.opt.sets, fees, sh.opt.strict)
    return SchurComplementHierarchicalRiskParityResult(; pr = pr, wb = wb, ser = ser,
                                                       fees = fees, r = [rs...],
                                                       gamma = [gammas...],
                                                       retcode = retcode, w = w, wl = wl,
                                                       imsk = imsk, fb = nothing)
end
function pipe_route(x::SchurComplementHierarchicalRiskParity, t::Val{:cle}, v)
    return Accessors.set(x, Accessors.PropertyLens{:ser}(), pipe_route(x.ser, t, v))
end
function pipe_accepts(x::SchurComplementHierarchicalRiskParity, t::Val{:cle})::Bool
    return pipe_accepts(x.ser, t)
end

export SchurComplementHierarchicalRiskParityResult, SchurComplementParameters,
       SchurComplementHierarchicalRiskParity, NonMonotonicSchurComplement,
       MonotonicSchurComplement
public AbstractSchurComplementAlgorithm, schur_complement_weights, schur_repair_flag
