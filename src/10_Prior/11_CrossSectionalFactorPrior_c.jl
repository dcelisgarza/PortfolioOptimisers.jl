"""
$(DocStringExtensions.TYPEDEF)

The latest cross-section of a Cross-Sectional Factor Prior with a constrained Factor Family.

This type is an implementation detail and is not intended for direct use. [`cross_sectional_prior_sample`](@ref) makes it, and [`family_projection`](@ref) reads it. A prior that constrains no Factor Family has none.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`family_projection`](@ref)
  - [`FactorPriorSample`](@ref)
"""
@concrete struct LatestCrossSection
    """
    `fcb`: The Factor Family Basis. Its last observation states the zero-sum condition of the moments.
    """
    fcb
    """
    `M`: The exposures of the latest observation on the raw factor axis, `assets × factors`.
    """
    M
    """
    `bw`: The benchmark weights of the latest observation.
    """
    bw
end
"""
$(DocStringExtensions.TYPEDEF)

The factor returns that the factor prior of a Cross-Sectional Factor Prior reads.

The batch fit, the carry fold and the refit under new scenario weights read their sample from [`cross_sectional_prior_sample`](@ref). The three read one mask. The factor axis is the raw one: each member of a constrained Factor Family has a column, also the member that the family drops. The observed factors are the last columns.

This type is an implementation detail and is not intended for direct use.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`cross_sectional_prior_sample`](@ref)
  - [`latest_condition_returns`](@ref)
  - [`cross_sectional_factor_moments`](@ref)
  - [`FactorFillLabels`](@ref)
"""
@concrete struct FactorPriorSample
    """
    `f`: The factor returns under the Unfitted Return Mask of the prior, `observations × factors`. With a constrained Factor Family, every observation holds the zero-sum condition of the latest one, see [`latest_condition_returns`](@ref).
    """
    f
    """
    `lv`: `true` at each factor that is not an Empty Factor.
    """
    lv
    """
    `labels`: The names of the factors that the factor prior reads, a [`FactorFillLabels`](@ref).
    """
    labels
    """
    `cs`: The [`LatestCrossSection`](@ref), or `nothing` without a constrained Factor Family.
    """
    cs
end
"""
$(DocStringExtensions.TYPEDEF)

The change from the raw factor axis to the reduced one that puts factor moments on the latest zero-sum condition.

The products of [`cross_sectional_factor_moments`](@ref) read `Q` and `B`, and [`latest_condition_returns`](@ref) reads `C` and `N`. This type is an implementation detail and is not intended for direct use. [`family_projection`](@ref) makes it and states its mathematics.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`family_projection`](@ref)
"""
@concrete struct FamilyProjection
    """
    `keep`: The raw-axis index of each factor of the processing basis.
    """
    keep
    """
    `C`: The weights of the latest zero-sum condition of each constrained Factor Family, `raw factors × families`. It is one at the member that the processing basis drops.
    """
    C
    """
    `N`: The direction of each family that moves no asset return, `raw factors × families`.
    """
    N
    """
    `Q`: The projection onto the processing basis, `factors of that basis × raw factors`.
    """
    Q
    """
    `B`: The change from the processing basis to the reduced axis of the prior, `reduced factors × factors of the processing basis`.
    """
    B
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Project the raw factor axis onto the zero-sum condition of the latest observation.

The factor prior reads every member of a constrained Factor Family, so its moments are on the raw axis. Each past observation holds its own condition, and the ratios move, so these moments hold the condition of no observation. The projection puts them on the latest one, which the reduced loadings read.

# Mathematical definition

```math
\\begin{align}
\\rho &= f_{d} + \\sum_{j \\in \\mathcal{P} \\setminus \\{d\\}} \\frac{c_{T}(j)}{c_{T}(d)} f_{j}\\,, \\\\
\\boldsymbol{z} &= \\mathbf{S}_{d}^{\\intercal} \\boldsymbol{f} + \\boldsymbol{g} \\rho\\,, \\\\
\\boldsymbol{g} &= \\underset{\\boldsymbol{x}}{\\arg\\min} \\sum_{i} \\bar{w}_{T,i} \\left(B_{T,id} - \\left(\\mathbf{B}_{T} \\mathbf{R}_{d} \\boldsymbol{x}\\right)_{i}\\right)^{2}\\,, \\\\
\\boldsymbol{f}^{\\star} &= \\mathbf{R}_{d} \\boldsymbol{z}\\,.
\\end{align}
```

``\\rho`` is the residual of the latest condition. The exposures of the dropped member carry it, and ``\\boldsymbol{g}`` states these exposures as a combination of the reduced ones. The product ``\\mathbf{B}_{T} \\boldsymbol{f}^{\\star}`` is the part of ``\\mathbf{B}_{T} \\boldsymbol{f}`` nearest to it under the benchmark weights.

The two are equal when another factor is the sum of the members, as a market is of the industries. The benchmark-weighted mean of the family then leaves each member and enters the market, and no asset return moves. With no such factor, the mean leaves the model. ``\\boldsymbol{f}^{\\star}`` does not depend on ``d``, or on the member that the prior drops.

The same change has the form ``\\boldsymbol{f}^{\\star} = \\boldsymbol{f} - \\boldsymbol{n} \\rho`` with ``\\boldsymbol{n} = \\boldsymbol{e}_{d} - \\mathbf{R}_{d} \\boldsymbol{g}``. This direction of the factor returns moves no asset return. `N` holds ``\\boldsymbol{n}``, and `C` holds the weights of ``\\rho``.

Where:

  - ``\\boldsymbol{f}``, ``\\boldsymbol{f}^{\\star}``: A vector on the raw axis, before and after the projection.
  - ``\\mathcal{P}``: The members of the family that the factor prior prices, which `out` does not mark.
  - ``d``: The member of ``\\mathcal{P}`` with the largest ``\\lvert c_{T}(j) \\rvert``.
  - $(math_dict[:c_tj_fcb])
  - ``\\mathbf{S}_{d}``, ``\\mathbf{R}_{d}``: The selection of the other factors, and the change of basis that drops ``d``.
  - ``\\mathbf{B}_{T}``, ``\\bar{w}_{T,i}``: The raw exposures and the benchmark weights of the latest observation.

# Algorithm

 1. Leave the members of `out` out of every condition, as the condition of an observation leaves out an Unseen Member. They have a return of zero in ``\\boldsymbol{f}^{\\star}``.
 2. In each family, drop the priced member ``d`` of the largest weight in the latest condition. This choice is the same for every member that the prior drops. It gives a covariance of full rank, which a matrix processing step needs. A family whose priced members have no weight keeps them all.
 3. Take ``\\boldsymbol{n}`` of each family from [`family_directions!`](@ref).
 4. Build `C` from the weights, `Q` from the second line, and `B` from the rows of ``\\mathbf{R}_{d}`` of the factors that the prior retains.

# Arguments

  - `cs`: The latest cross-section.
  - `out`: `true` at each factor of the raw axis with no moment, or with no observation.

# Returns

  - `fp::FamilyProjection`: The projection.

# Related

  - [`FamilyProjection`](@ref)
  - [`LatestCrossSection`](@ref)
  - [`latest_condition_returns`](@ref)
  - [`cross_sectional_factor_moments`](@ref)
  - [`reduce_factor_covariance`](@ref)
"""
function family_projection(cs::LatestCrossSection,
                           out::AbstractVector{Bool})::FamilyProjection
    (; fcb, M) = cs
    c = vec(zero_sum_weights(factor_basis_slice(fcb, size(fcb.ratios, 1))))
    T = promote_type(typeof(sqrt(one(real(eltype(M))))), eltype(c))
    K = Int(fcb.K)
    kept = trues(K)
    R = Matrix{T}(LinearAlgebra.I, K, K)
    C = zeros(T, K, length(fcb.fi))
    N = zeros(T, K, length(fcb.fi))
    gone = Int[]
    for (j, fi) in enumerate(fcb.fi)
        off = filter(k -> out[k], fi)
        append!(gone, off)
        kept[off] .= false
        on = filter(k -> !out[k], fi)
        d = isempty(on) ? 0 : on[argmax(map(k -> abs(c[k]), on))]
        if iszero(d) || iszero(c[d])
            continue
        end
        kept[d] = false
        C[on, j] = c[on] ./ c[d]
        N[d, j] = one(T)
        R[d, :] .= .-view(C, :, j)
    end
    keep = findall(kept)
    R = R[:, keep]
    family_directions!(N, R, cs, gone)
    Q = (LinearAlgebra.I - N * transpose(C))[keep, :]
    return FamilyProjection(keep, C, N, Q, R[retained_factor_indices(fcb), :])
end
"""
    zero_sum_weights(fcb::Nothing) -> Nothing
    zero_sum_weights(fcb::FactorFamilyBasis) -> MatNum

Return the weight of each raw factor in the zero-sum condition of each observation.

# Arguments

  - `fcb`: The Factor Family Basis, or `nothing` without a constrained Factor Family.

# Returns

  - `c::Option{<:MatNum}`: The weights, `observations × raw factors`. It is the ratio at each retained member, one at each dropped member, and zero at each factor outside the constrained families. `nothing` without a basis.

# Related

  - [`family_projection`](@ref)
  - [`cross_sectional_unfitted`](@ref)
  - [`family_retained_indices`](@ref)
"""
function zero_sum_weights(::Nothing)::Nothing
    return nothing
end
function zero_sum_weights(fcb::FactorFamilyBasis)::MatNum
    c = zeros(eltype(fcb.ratios), size(fcb.ratios, 1), fcb.K)
    for j in eachindex(fcb.fi)
        raw, _, col = family_retained_indices(fcb, j)
        c[:, raw] = view(fcb.ratios, :, col)
        c[:, fcb.fi[j][fcb.di[j]]] .= one(eltype(c))
    end
    return c
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Write the direction of each Factor Family that moves no asset return at the latest observation.

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{n} &= \\boldsymbol{e}_{d} - \\mathbf{R}_{d} \\boldsymbol{g}\\,, \\\\
\\boldsymbol{g} &= \\underset{\\boldsymbol{x}}{\\arg\\min} \\sum_{i} \\bar{w}_{T,i} \\left(B_{T,id} - \\left(\\mathbf{B}_{T} \\mathbf{R}_{d} \\boldsymbol{x}\\right)_{i}\\right)^{2}\\,.
\\end{align}
```

Where:

  - ``d``: The member that the processing basis drops.
  - ``\\mathbf{R}_{d}``: The change of basis that drops ``d``, the argument `R`.
  - ``\\mathbf{B}_{T}``, ``\\bar{w}_{T,i}``: The raw exposures and the benchmark weights of the latest observation.

# Algorithm

 1. Take the weight of each asset with a positive benchmark weight, finite exposures and no exposure to a factor of `gone`. Return when no asset has one: each direction stays the one of its member, so the mean of the family leaves the model.
 2. For each family that drops a member, solve the regression for ``\\boldsymbol{g}`` with [`cross_sectional_regression`](@ref), and subtract ``\\mathbf{R}_{d} \\boldsymbol{g}`` from its column of `N`. The regression takes the answer of least norm, so dependent exposures do not stop it.

# Arguments

  - `N`: The directions, `raw factors × families`, modified in place. Each column holds one at the member that the processing basis drops, or zeros alone.
  - `R`: The change of basis from the factors of the processing basis to the raw axis.
  - `cs`: The latest cross-section.
  - `gone`: The members that are out of the condition.

# Returns

  - `nothing`.

# Related

  - [`family_projection`](@ref)
  - [`cross_sectional_regression`](@ref)
"""
function family_directions!(N::MatNum, R::MatNum, cs::LatestCrossSection,
                            gone::AbstractVector{<:Integer})::Nothing
    (; M, bw) = cs
    w = map(axes(M, 1)) do i
        ok = bw[i] > zero(bw[i]) &&
             all(isfinite, view(M, i, :)) &&
             all(k -> iszero(M[i, k]), gone)
        return ok ? eltype(N)(bw[i]) : zero(eltype(N))
    end
    if all(iszero, w)
        return nothing
    end
    Z = reshape(M * R, size(M, 1), size(R, 2), 1)
    w = reshape(w, 1, :)
    for n in eachcol(N)
        d = findfirst(!iszero, n)
        if !isnothing(d)
            csr = cross_sectional_regression(CrossSectionalLinearRegression(), Z,
                                             reshape(M[:, d], 1, :), w)
            n .-= R * vec(csr.f)
        end
    end
    return nothing
end
"""
    latest_condition_returns(cs::Nothing, f::MatNum, lv::AbstractVector{Bool}) -> MatNum
    latest_condition_returns(cs::LatestCrossSection, f::MatNum,
                             lv::AbstractVector{Bool}) -> Matrix

Put each observation of the factor returns on the zero-sum condition of the latest observation.

Each observation holds the condition of its own benchmark weights. When the weights move, no one combination of the members is zero over the sample. The direction of the condition then has a small variance, which describes the move of the weights alone. An estimator that inverts the covariance, such as a [`MahalanobisTarget`](@ref), scores that direction. On one condition the direction has a variance of zero, so such an estimator finds it and leaves it out. The change moves no asset return, so it changes no moment that is linear in the pairs of an observation with no gap.

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{f}^{\\star}_{t} &= \\boldsymbol{f}_{t} - \\mathbf{N}_{t} \\left(\\mathbf{C}_{t}^{\\intercal} \\mathbf{N}_{t}\\right)^{-1} \\mathbf{C}_{t}^{\\intercal} \\boldsymbol{f}_{t}\\,.
\\end{align}
```

Where:

  - ``\\boldsymbol{f}_{t}``, ``\\boldsymbol{f}^{\\star}_{t}``: The factor returns of observation ``t`` before and after the change.
  - ``\\mathbf{C}_{t}``, ``\\mathbf{N}_{t}``: The `C` and `N` of [`FamilyProjection`](@ref), with a row of zeros at each factor with a gap at ``t``.

A member with a gap leaves the condition of its observation, and the others hold it between them. The gap does not move the returns of the other members. The combination that is zero at every observation stays one combination over the returns that are present.

# Algorithm

 1. Without a constrained Factor Family, return `f`.
 2. Take the projection of [`family_projection`](@ref), with each factor that is not live out of the condition.
 3. Change each observation by the equation, over the families whose members of the observation have a weight in the latest condition. A family with no such member keeps its returns there.

# Arguments

  - `cs`: The latest cross-section, or `nothing`.
  - `f`: The factor returns on the raw axis under the Unfitted Return Mask, `observations × factors`.
  - `lv`: `true` at each factor that is not an Empty Factor.

# Returns

  - `f::MatNum`: The factor returns on the latest condition, with the gaps of the input. The first method returns the input itself.

# Related

  - [`family_projection`](@ref)
  - [`cross_sectional_prior_sample`](@ref)
"""
function latest_condition_returns(::Nothing, f::MatNum, ::AbstractVector{Bool})::MatNum
    return f
end
function latest_condition_returns(cs::LatestCrossSection, f::MatNum,
                                  lv::AbstractVector{Bool})::Matrix
    (; C, N) = family_projection(cs, .!lv)
    z = Matrix{promote_type(eltype(f), eltype(N))}(f)
    for x in eachrow(z)
        on = isfinite.(x)
        Ct = C .* on
        Nt = N .* on
        A = transpose(Ct) * Nt
        j = findall(!iszero, LinearAlgebra.diag(A))
        LU = LinearAlgebra.lu(A[j, j]; check = false)
        if !isempty(j) && LinearAlgebra.issuccess(LU)
            rho = transpose(view(Ct, on, j)) * view(x, on)
            x[on] .-= view(Nt, on, j) * (LU \ rho)
        end
    end
    return z
end
"""
    latest_cross_section(fcb::Nothing, M::MatNum, bw::VecNum) -> Nothing
    latest_cross_section(fcb::FactorFamilyBasis, M::MatNum, bw::VecNum) -> LatestCrossSection

Return the cross-section that the projection of the factor moments reads, or `nothing` without a constrained Factor Family.

# Arguments

  - `fcb`: The Factor Family Basis whose last observation is the latest one, or `nothing`.
  - `M`: The exposures of the latest observation on the raw factor axis, `assets × factors`.
  - `bw`: The benchmark weights of the latest observation.

# Returns

  - `cs::Option{<:LatestCrossSection}`: The cross-section, or `nothing`.

# Related

  - [`LatestCrossSection`](@ref)
  - [`cross_sectional_prior_sample`](@ref)
"""
function latest_cross_section(::Nothing, ::MatNum, ::VecNum)::Nothing
    return nothing
end
function latest_cross_section(fcb::FactorFamilyBasis, M::MatNum, bw::VecNum)
    return LatestCrossSection(fcb, M, bw)
end
"""
    cross_sectional_live_sample(cs::Nothing, uf, lv::AbstractVector{Bool})
    cross_sectional_live_sample(cs, uf::AbstractMatrix{Bool}, lv) -> BitVector

Return the estimated factors that the factor prior reads.

An Empty Factor has no observation, so the factor prior does not read it. Without a constrained Factor Family, these are the factors that the regression does not find empty. Under one, the factor prior reads the raw axis. A member is then live when one observation sees it, also the member that the family drops.

# Arguments

  - `cs`: `nothing` without a constrained Factor Family, and a [`LatestCrossSection`](@ref) or a [`FactorFamilyBasis`](@ref) under one.
  - `uf`: The unfitted-return mask on the raw axis, `observations × estimated factors`.
  - `lv`: The live factors of the regression, on the reduced axis.

# Returns

  - `lv::AbstractVector{Bool}`: One entry per estimated factor, on the raw axis.

# Related

  - [`cross_sectional_prior_sample`](@ref)
  - [`cross_sectional_unfitted`](@ref)
"""
function cross_sectional_live_sample(::Nothing, ::Any, lv::AbstractVector{Bool})
    return lv
end
function cross_sectional_live_sample(::LatestCrossSection, uf::AbstractMatrix{Bool},
                                     ::Any)::BitVector
    return BitVector([any(!, view(uf, :, k)) for k in axes(uf, 2)])
end
"""
    cross_sectional_prior_sample(pe::CrossSectionalFactorPrior, ca::AppendedFactorModel,
                                 fit::NamedTuple, lv::AbstractVector{Bool})
    cross_sectional_prior_sample(pe::CrossSectionalFactorPrior,
                                 rr::CrossSectionalFactorModel)
    cross_sectional_prior_sample(ufmask::AbstractUnfittedReturnMask, uf, f::MatNum, lv, nf,
                                 cs) -> FactorPriorSample

Return the factor returns that the factor prior reads, on the raw axis.

The batch fit, the call with no data of the carry fold, and the refit under new scenario weights call it.

# Algorithm

 1. Take the factor returns on the raw axis, `fit.fr` or `rr.fr`. Without a constrained Factor Family the two axes are one, so take the returns of the regression.
 2. Read them under the Unfitted Return Mask with [`unfitted_factor_returns`](@ref).
 3. Take the live factors with [`cross_sectional_live_sample`](@ref). An Observed Factor carries the return that the caller observed, so it is always live.
 4. Take the latest cross-section with [`latest_cross_section`](@ref), and put each observation on its zero-sum condition with [`latest_condition_returns`](@ref).

# Arguments

  - `pe`: Cross-Sectional Factor Prior estimator.
  - `ca`: The fitted factor model with the observed factors appended.
  - `fit`: The regression `csr`, the raw factor returns `fr` and the benchmark weights `bwr` of the fitted observations.
  - `rr`: The block of a fit.
  - `ufmask`: The Unfitted Return Mask.
  - `uf`: The unfitted-return mask of the regression.
  - `f`: The factor returns that the regression states, `observations × factors`.
  - `lv`: The live factors of the regression.
  - `nf`: The name of each factor of `f`.
  - `cs`: The latest cross-section, or `nothing`.

# Returns

  - `s::FactorPriorSample`: The sample.

# Related

  - [`FactorPriorSample`](@ref)
  - [`cross_sectional_factor_moments`](@ref)
"""
function cross_sectional_prior_sample(pe::CrossSectionalFactorPrior,
                                      ca::AppendedFactorModel, fit::NamedTuple,
                                      lv::AbstractVector{Bool})
    (; csr, fr, bwr) = fit
    cs = latest_cross_section(ca.fcb, view(ca.Ms, :, :, size(ca.Ms, 3)),
                              view(bwr, size(bwr, 1), :))
    return cross_sectional_prior_sample(pe.ufmask, csr.uf, something(fr, ca.f), lv, ca.nf,
                                        cs)
end
function cross_sectional_prior_sample(pe::CrossSectionalFactorPrior,
                                      rr::CrossSectionalFactorModel)
    cs = latest_cross_section(rr.fcb, rr.M, view(rr.bw, size(rr.bw, 1), :))
    return cross_sectional_prior_sample(pe.ufmask, rr.csr.uf,
                                        something(rr.fr,
                                                  cross_sectional_factor_returns(rr)),
                                        rr.csr.lv, rr.nf, cs)
end
function cross_sectional_prior_sample(ufmask::AbstractUnfittedReturnMask,
                                      uf::AbstractMatrix{Bool}, f::MatNum,
                                      lv::AbstractVector{Bool}, nf::VecStr,
                                      cs::Option{<:LatestCrossSection})
    le = cross_sectional_live_sample(cs, uf, lv)
    la = vcat(le, trues(size(f, 2) - length(le)))
    z = latest_condition_returns(cs, unfitted_factor_returns(ufmask, uf, f), la)
    return FactorPriorSample(z, la, FactorFillLabels(uf, la, nf), cs)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the columns of a sample that the factor prior of a Cross-Sectional Factor Prior is fitted on.

# Arguments

  - `s`: The sample.

# Returns

  - `f::MatNum`: The factor returns of the factors that are not empty, under the Unfitted Return Mask. It is `s.f` itself when no factor is empty.

# Related

  - [`FactorPriorSample`](@ref)
  - [`cross_sectional_factor_moments`](@ref)
"""
function live_factor_returns(s::FactorPriorSample)::MatNum
    return all(s.lv) ? s.f : s.f[:, s.lv]
end
"""
$(DocStringExtensions.TYPEDEF)

The members of the constrained Factor Families that a factor prior reads and does not price.

A factor prior states no moment for a member in its warm-up, and a plain one states none for a member with a gap. [`factor_axis_moments`](@ref) leaves such a member out of the zero-sum condition, so the other members keep their moments. The assets that load on the member have no moments, whichever member the prior drops.

This type is an implementation detail and is not intended for direct use. [`factor_axis_moments`](@ref) makes it. [`unpriced_loadings`](@ref) and [`unpriced_moments`](@ref) read it. Each field is a mask on the raw factor axis.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`factor_axis_moments`](@ref)
  - [`FactorPriorMoments`](@ref)
"""
@concrete struct UnpricedMembers
    """
    `mu`: `true` at each member with no finite mean or no finite variance.
    """
    mu
    """
    `sigma`: `true` at each member with no finite variance.
    """
    sigma
end
"""
    factor_axis_moments(cs::Nothing, f_mp::AbstractMatrixProcessingEstimator,
                        s::FactorPriorSample, fm::FactorPriorMoments, T; kwargs...)
    factor_axis_moments(cs::LatestCrossSection, f_mp::AbstractMatrixProcessingEstimator,
                        s::FactorPriorSample, fm::FactorPriorMoments, T;
                        kwargs...) -> FactorPriorMoments

Take the moments of a factor prior from the raw factor axis to the one of the loadings, and process the covariance with `f_mp`.

A prior that constrains no Factor Family has one factor axis, so the first method processes the covariance and returns the moments. Under a constrained family, the loadings read the axis without the dropped members. The second method projects the moments onto the zero-sum condition of the latest observation with [`family_projection`](@ref), and states them on that axis.

The matrix processing reads the covariance between the two changes of axis, in a basis that no choice of the dropped member moves. A step that is not linear in the covariance, such as a denoising step, then gives one answer for each choice. The covariance has full rank in that basis.

The zero-sum condition holds for the returns of one period. With a `horizon`, the moments describe compounded returns, which do not hold it. The second method then projects the image of the moments over one period, and compounds the answer back. The matrix processing then reads the covariance over one period.

# Algorithm

 1. Without a constrained family, process `fm.sigma` and a stated `fm.one_period_sigma` in place with [`matrix_processing_block!`](@ref) over `s.f`, and return `fm`.
 2. With a horizon, take the mean and the covariance to one period with [`stated_compounded_moments`](@ref).
 3. Mark each live member of a family with no finite variance, and each one with no finite mean. Take the projection that leaves the first ones and the Empty Factors out. Take a second one for the mean when a member has a variance and no mean.
 4. Project the factor returns that the factor prior read, with a gap where the factor of the same column has one. Project and process each covariance over them with [`projected_covariance`](@ref).
 5. State the scenarios and the mean on the reduced axis. With a horizon, compound the mean and the covariance back.

# Arguments

  - `cs`: The latest cross-section, or `nothing` without a constrained Factor Family.
  - `f_mp`: Matrix processing estimator of the factor covariance.
  - `s`: The factor returns that the factor prior read.
  - `fm`: The moments of the factor prior on the raw axis. The first method writes its covariances.
  - `T`: The observation count of the covariance.
  - `kwargs...`: Additional keyword arguments passed to `matrix_processing!`.

# Validation

  - The rules of [`matrix_processing_block!`](@ref).

# Returns

  - `fm::FactorPriorMoments`: The moments on the factor axis of the loadings, and the members `un` that the factor prior does not price. Such a member has a return, a mean and a variance of zero in them.

# Related

  - [`cross_sectional_factor_moments`](@ref)
  - [`family_projection`](@ref)
  - [`UnpricedMembers`](@ref)
"""
function factor_axis_moments(::Nothing, f_mp::AbstractMatrixProcessingEstimator,
                             s::FactorPriorSample, fm::FactorPriorMoments, T::Number;
                             kwargs...)::FactorPriorMoments
    for sigma in filter(!isnothing, (fm.sigma, fm.one_period_sigma))
        matrix_processing_block!(f_mp, sigma, s.f, T; kwargs...)
    end
    return fm
end
function factor_axis_moments(cs::LatestCrossSection,
                             f_mp::AbstractMatrixProcessingEstimator, s::FactorPriorSample,
                             fm::FactorPriorMoments, T::Number;
                             kwargs...)::FactorPriorMoments
    k = one_period_exponent(CompoundedHorizonLift(), fm.horizon)
    mu, sigma = if isnothing(k)
        fm.mu, fm.sigma
    else
        stated_compounded_moments(fm.mu, fm.sigma, k)
    end
    fam = falses(length(mu))
    for fi in cs.fcb.fi
        fam[fi] .= true
    end
    empty = .!s.lv
    nv = fam .& .!isfinite.(LinearAlgebra.diag(sigma))
    nm = nv .| (fam .& .!isfinite.(mu))
    fp = family_projection(cs, nv .| empty)
    fq = nm == nv ? fp : family_projection(cs, nm .| empty)
    gap = .!isfinite.(s.f)
    f = ifelse.(gap, zero(eltype(s.f)), s.f) * transpose(fp.Q)
    f[view(gap, :, fp.keep)] .= NaN
    mu = support_product(fq.B * fq.Q, mu)
    sigma = projected_covariance(fp, sigma, f_mp, f, T; kwargs...)
    if !isnothing(k)
        mu, sigma = stated_compounded_moments(mu, sigma, fm.horizon)
    end
    return rebuild_struct(fm,
                          (;
                           X = permutedims(support_product(fp.B * fp.Q, permutedims(fm.X))),
                           mu = mu, sigma = sigma,
                           un = any(nm) ? UnpricedMembers(nm, nv) : nothing,
                           one_period_sigma = projected_covariance(fp, fm.one_period_sigma,
                                                                   f_mp, f, T; kwargs...)))
end
"""
    projected_covariance(fp::FamilyProjection, sigma::Nothing, args...; kwargs...) -> Nothing
    projected_covariance(fp::FamilyProjection, sigma::MatNum,
                         f_mp::AbstractMatrixProcessingEstimator, f::MatNum, T::Number;
                         kwargs...) -> Matrix

Project a factor covariance from the raw axis, process it, and state it on the reduced axis.

# Arguments

  - `fp`: The projection.
  - `sigma`: The covariance over one period on the raw axis, or `nothing`.
  - `f_mp`: Matrix processing estimator of the factor covariance.
  - `f`: The factor returns on the processing basis, which the steps of `f_mp` read.
  - `T`: The observation count of the covariance.
  - `kwargs...`: Additional keyword arguments passed to `matrix_processing!`.

# Returns

  - `S::Option{<:Matrix}`: The processed covariance on the reduced axis, or `nothing` for no covariance.

# Related

  - [`factor_axis_moments`](@ref)
  - [`FamilyProjection`](@ref)
  - [`matrix_processing_block!`](@ref)
"""
function projected_covariance(::FamilyProjection, ::Nothing, args...; kwargs...)::Nothing
    return nothing
end
function projected_covariance(fp::FamilyProjection, sigma::MatNum,
                              f_mp::AbstractMatrixProcessingEstimator, f::MatNum, T::Number;
                              kwargs...)
    # Each product is symmetric only to rounding, and a covariance is exactly symmetric.
    S = Matrix(LinearAlgebra.Symmetric(support_product(fp.Q, sigma, fp.Q)))
    matrix_processing_block!(f_mp, S, f, T; kwargs...)
    return Matrix(LinearAlgebra.Symmetric(support_product(fp.B, S, fp.B)))
end
"""
    lift_factor_moments(hl::AbstractHorizonLift, horizon::Option{<:Number},
                        cs::Option{<:LatestCrossSection}, f_pr::FactorPriorMoments,
                        T::Integer) -> FactorPriorMoments
    lift_factor_moments(hl::ScaledHorizonLift, horizon::Number, cs::LatestCrossSection,
                        f_pr::FactorPriorMoments, T::Integer) -> FactorPriorMoments

Return the factor moments that the lift of a Cross-Sectional Factor Prior reads, on the reduced axis.

[`CompoundedHorizonLift`](@ref) reads the moments over one period, and it compounds the moments of the assets. [`ScaledHorizonLift`](@ref) reads the moments over the horizon. Without a constrained Factor Family, these are the moments of `f_pr`.

Under a family, the members hold the zero-sum condition over one period, and their compounded returns do not. The compounded moments of the reduced axis thus depend on the member that the prior drops. The second method compounds the moments of each raw factor, and projects them onto the condition, which gives one answer. When another factor is the sum of the members, as a market is, this projection moves no asset moment. The assets then have the moments that the raw exposures give on the compounded raw moments. With no such factor, the weighted mean of the compounded members leaves the model, as [`family_projection`](@ref) states.

# Algorithm

 1. In the first method, take the one-period image of `f_pr` at the exponent of [`horizon_exponent`](@ref). Leave out the one-period covariance that a posterior states, because the lift compounds what it reads.
 2. In the second method, take the one-period image of `f_pr`, and expand it onto the raw axis.
 3. Compound the raw moments to the horizon with [`stated_compounded_moments`](@ref).
 4. Project the mean and the covariance with [`family_projection`](@ref), which leaves the members of `f_pr.un` out.

# Arguments

  - `hl`: The horizon lift of the prior.
  - `horizon`: The horizon of `f_pr`, or `nothing`.
  - `cs`: The latest cross-section, or `nothing` without a constrained Factor Family.
  - `f_pr`: The factor moments on the reduced axis.
  - `T`: The count of the fitted observations.

# Returns

  - `f_pr::FactorPriorMoments`: The moments that the lift reads.

# Related

  - [`factor_axis_moments`](@ref)
  - [`one_period_factor_moments`](@ref)
  - [`cross_sectional_moment_prior`](@ref)
"""
function lift_factor_moments(hl::AbstractHorizonLift, horizon::Option{<:Number},
                             ::Option{<:LatestCrossSection}, f_pr::FactorPriorMoments,
                             ::Integer)::FactorPriorMoments
    return one_period_factor_moments(rebuild_struct(f_pr, (; one_period_sigma = nothing)),
                                     horizon_exponent(hl, horizon))
end
function lift_factor_moments(::ScaledHorizonLift, horizon::Number, cs::LatestCrossSection,
                             f_pr::FactorPriorMoments, T::Integer)::FactorPriorMoments
    f_pr1 = lift_factor_moments(CompoundedHorizonLift(), horizon, cs, f_pr, T)
    ex = cross_sectional_expand(cs.fcb, 1:T, f_pr1.mu, f_pr1.sigma)
    mu, sigma = stated_compounded_moments(ex.mu, ex.sigma, horizon)
    un = something(f_pr.un, UnpricedMembers(falses(length(mu)), falses(length(mu))))
    fq, fp = family_projection(cs, un.mu), family_projection(cs, un.sigma)
    A = fp.B * fp.Q
    return rebuild_struct(f_pr,
                          (; mu = support_product(fq.B * fq.Q, mu),
                           sigma = Matrix(LinearAlgebra.Symmetric(support_product(A, sigma,
                                                                                  A)))))
end
"""
    unpriced_loadings(un::Nothing, wmu::Bool, L::MatNum, M::MatNum) -> MatNum
    unpriced_loadings(un::UnpricedMembers, wmu::Bool, L::MatNum, M::MatNum) -> MatNum

Return the loadings that state the moments of the assets, with no loading for an asset that the factor prior does not price.

The moments of an unpriced member are zero on the reduced axis, so that the other assets read none of it. An asset that loads on the member has no moments, so its row is `NaN`.

# Arguments

  - `un`: The members that the factor prior does not price, or `nothing`.
  - `wmu`: If `true`, the moments of the assets read the factor mean, so a member with no mean counts.
  - `L`: The loadings on the reduced factor axis, `assets × factors`.
  - `M`: The exposures on the raw factor axis, `assets × factors`.

# Returns

  - `L::MatNum`: `L` itself without an unpriced member. Otherwise, a copy with `NaN` in the row of each asset that loads on one.

# Related

  - [`UnpricedMembers`](@ref)
  - [`determined_asset_mask`](@ref)
  - [`cross_sectional_moment_prior`](@ref)
"""
function unpriced_loadings(::Nothing, ::Bool, L::MatNum, ::MatNum)
    return L
end
function unpriced_loadings(un::UnpricedMembers, wmu::Bool, L::MatNum, M::MatNum)
    k = findall(wmu ? un.mu : un.sigma)
    Ln = copy(L)
    for i in axes(M, 1)
        if any(j -> !iszero(M[i, j]), k)
            Ln[i, :] .= NaN
        end
    end
    return Ln
end
"""
    unpriced_moments(un::Nothing, wmu::Bool, ex::RawAxisMoments) -> RawAxisMoments
    unpriced_moments(un::UnpricedMembers, wmu::Bool, ex::RawAxisMoments) -> RawAxisMoments

Write `NaN` at the moments of each member that the factor prior does not price.

# Arguments

  - `un`: The members that the factor prior does not price, or `nothing`.
  - `wmu`: If `true`, the mean of `ex` reads the factor mean, so a member with no mean has none.
  - `ex`: The factor moments on the raw axis. The second method writes them.

# Returns

  - `ex::RawAxisMoments`: The moments that the prior publishes.

# Related

  - [`UnpricedMembers`](@ref)
  - [`RawAxisMoments`](@ref)
"""
function unpriced_moments(::Nothing, ::Bool, ex::RawAxisMoments)
    return ex
end
function unpriced_moments(un::UnpricedMembers, wmu::Bool, ex::RawAxisMoments)
    (; mu, sigma) = ex
    mu[wmu ? un.mu : un.sigma] .= NaN
    sigma[un.sigma, :] .= NaN
    sigma[:, un.sigma] .= NaN
    return ex
end
"""
    live_factor_entries(lv::AbstractVector{Bool}, x::Nothing, i::AbstractVector{Bool}...) -> Nothing
    live_factor_entries(lv::AbstractVector{Bool}, x::ArrNum, i::AbstractVector{Bool}...) -> ArrNum

Write a quantity of the live factors into zeros on the whole factor axis.

# Arguments

  - `lv`: `true` at each factor that is not an Empty Factor.
  - `x`: The quantity over the live factors, or `nothing`.
  - `i`: One mask for each axis of `x`, `true` at the entries of `x`. It is `lv` on a factor axis.

# Returns

  - `y::Option{<:ArrNum}`: `x` itself when every factor is live, and a new array otherwise. `nothing` stays `nothing`.

# Related

  - [`cross_sectional_factor_moments`](@ref)
"""
function live_factor_entries(::AbstractVector{Bool}, ::Nothing,
                             ::AbstractVector{Bool}...)::Nothing
    return nothing
end
function live_factor_entries(lv::AbstractVector{Bool}, x::ArrNum,
                             i::AbstractVector{Bool}...)
    if all(lv)
        return x
    end
    y = zeros(eltype(x), map(length, i))
    y[i...] = x
    return y
end
"""
    cross_sectional_factor_moments(pe::AbstractLowOrderPriorEstimator_Asset_AssetFactor,
                                   f_mp::AbstractMatrixProcessingEstimator,
                                   s::FactorPriorSample; strict::Bool = false,
                                   cache_reg::Bool = false, kwargs...)
    cross_sectional_factor_moments(pr::LowOrderPrior, f_mp::AbstractMatrixProcessingEstimator,
                                   s::FactorPriorSample; kwargs...) -> FactorPriorMoments

Fit the factor prior of a Cross-Sectional Factor Prior on its live factors, and state the moments on the factor axis of the loadings.

An Empty Factor has a return of zero at every fitted observation, from [`cross_sectional_live_regression`](@ref). A covariance estimator that turns the covariance into a correlation divides by the zero volatility of such a factor, and gives `NaN`. The function fits `pe` on the other factors only. It gives every Empty Factor a zero return in every scenario, a zero mean and a zero variance.

The factor prior reads the raw factor axis, and the loadings of a prior that constrains a Factor Family read the reduced one. [`factor_axis_moments`](@ref) takes the moments from the first axis to the second, and processes the covariance with `f_mp`.

The method over `pr` takes the factor prior already fitted on the factors that are not empty. The carry fold of a [`CrossSectionalFactorPrior`](@ref) gives it the Result of its folded factor prior. One code then processes and projects the moments of the batch fit and of the fold.

# Algorithm

 1. Fit `pe` on [`live_factor_returns`](@ref) of `s` with the labels of `s`, giving `pr`. The method over `pr` starts at step 2.
 2. Write the scenarios and the moments of `pr` at the live factors of the raw axis with [`live_factor_entries`](@ref), with zero elsewhere. When every factor is live, these are the moments of `pr`. Divide the scenario weights of `pr` by their sum with [`cross_sectional_scenario_weights`](@ref).
 3. Take them to the factor axis of the loadings with [`factor_axis_moments`](@ref), which processes the covariance with `f_mp`.

# Arguments

  - `pe`: The factor prior estimator.
  - `pr`: The factor prior that `pe` states over the live columns of `s`.
  - `f_mp`: Matrix processing estimator of the factor covariance.
  - `s`: The factor returns that `pe` and `f_mp` read, from [`cross_sectional_prior_sample`](@ref).
  - $(arg_dict[:strict]) It is forwarded to `pe`.
  - `cache_reg`: Forwarded to `pe`.
  - `kwargs...`: Additional keyword arguments passed to `matrix_processing!`.

# Validation

  - The covariance of `pr` is a new matrix, because step 3 can process it in place.
  - The rules of [`factor_axis_moments`](@ref) and [`cross_sectional_scenario_weights`](@ref).

# Returns

  - `fm::FactorPriorMoments`: The scenarios and the moments of `pr` on the factor axis of the loadings, with the processed covariance. The weights `w` are divided by their sum. The other fields are those of `pr`.
  - A mean that `pr` does not state is `NaN`, and so are the row and the column of a factor with no variance. `un` marks such a factor when it is a member of a constrained family, and its moments are zero.

# Related

  - [`FactorPriorMoments`](@ref)
  - [`FactorPriorSample`](@ref)
  - [`factor_axis_moments`](@ref)
  - [`cross_sectional_live_regression`](@ref)
  - [`cross_sectional_lift`](@ref)
  - [`CrossSectionalFactorPrior`](@ref)
"""
function cross_sectional_factor_moments(pe::AbstractLowOrderPriorEstimator_Asset_AssetFactor,
                                        f_mp::AbstractMatrixProcessingEstimator,
                                        s::FactorPriorSample; strict::Bool = false,
                                        cache_reg::Bool = false, kwargs...)
    return cross_sectional_factor_moments(prior(pe, live_factor_returns(s); strict = strict,
                                                cache_reg = cache_reg,
                                                fill_labels = s.labels), f_mp, s; kwargs...)
end
function cross_sectional_factor_moments(pr::LowOrderPrior,
                                        f_mp::AbstractMatrixProcessingEstimator,
                                        s::FactorPriorSample; kwargs...)
    lv = s.lv
    rows = trues(size(pr.X, 1))
    fm = FactorPriorMoments(; X = live_factor_entries(lv, pr.X, rows, lv),
                            mu = live_factor_entries(lv, pr.mu, lv),
                            sigma = live_factor_entries(lv, pr.sigma, lv, lv), un = nothing,
                            w = cross_sectional_scenario_weights(pr.w), ens = pr.ens,
                            eoc = pr.eoc, kld = pr.kld, ow = pr.ow,
                            pc = opinion_pooling_cache(pr), horizon = pr.horizon,
                            one_period_sigma = live_factor_entries(lv, pr.one_period_sigma,
                                                                   lv, lv))
    return factor_axis_moments(s.cs, f_mp, s, fm, moment_observation_count(pr, 2);
                               kwargs...)
end
