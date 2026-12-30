"""
    reduce_factor_names(fcb::FactorFamilyBasis, nf::VecStr)

Return the names of the reduced factor axis.

The reduced axis follows the raw order with the dropped factor of every constrained family removed, so a retained factor keeps its raw name and its economic meaning.

# Arguments

  - `fcb`: A Factor Family Basis.
  - `nf::VecStr`: Names of the raw factor axis, of length `fcb.K`.

# Validation

  - `length(nf) == fcb.K`.

# Returns

  - `nf::Vector{String}`: The retained names, in reduced-axis order.

# Examples

```jldoctest
julia> fcb = FactorFamilyBasis(; fnm = ["ind"], fi = [[2, 3]], di = [2],
                               ratios = reshape([0.5], 1, 1), K = 3);

julia> PortfolioOptimisers.reduce_factor_names(fcb, ["mkt", "ind=a", "ind=b"])
2-element Vector{String}:
 "mkt"
 "ind=a"
```

# Related

  - [`FactorFamilyBasis`](@ref)
  - [`dropped_factor_names`](@ref)
"""
function reduce_factor_names(fcb::FactorFamilyBasis, nf::VecStr)::Vector{String}
    assert_factor_axis_length(length(nf), fcb.K, :nf)
    return [String(nf[i]) for i in retained_factor_indices(fcb)]
end
"""
    reduce_exposures(fcb::Nothing, Ms::Arr3Num) -> Ms
    reduce_exposures(fcb::FactorFamilyBasis, Ms::Arr3Num)

Map an exposure history onto the reduced factor axis.

The function applies the ratios of each observation to the exposures of that observation. A fit that constrains no Factor Family has no basis, and its raw axis is the reduced one. So the method on `Nothing` gives `Ms` unchanged, as [`cross_sectional_transform`](@ref) gives its input unchanged under no transform.

# Mathematical definition

```math
\\begin{align}
\\mathbf{B}^{\\mathrm{red}}_{t} &= \\mathbf{B}_{t} \\mathbf{R}_{t}\\,, \\\\
\\mathbf{B}^{\\mathrm{red}}_{t} \\boldsymbol{f}^{\\mathrm{red}}_{t} &= \\mathbf{B}_{t} \\boldsymbol{f}^{\\mathrm{raw}}_{t} \\quad \\text{when} \\quad \\boldsymbol{f}^{\\mathrm{raw}}_{t} = \\mathbf{R}_{t} \\boldsymbol{f}^{\\mathrm{red}}_{t}\\,.
\\end{align}
```

The column of a retained member ``j`` of a family that drops ``k`` is the column of ``j`` less ``r_{t}(j)`` times the column of ``k``, and a factor outside every constrained family keeps its column. The second line follows from the first, so the two bases give the same fitted values.

Where:

  - $(math_dict[:B_t_att])
  - ``\\mathbf{B}^{\\mathrm{red}}_{t}``: Exposure slice of observation ``t`` on the reduced axis, ``N \\times K_{r}``.
  - $(math_dict[:R_t_fcb])
  - $(math_dict[:r_tj_fcb])
  - $(math_dict[:K_r_fcb])
  - $(math_dict[:f_t_fcb])

# Arguments

  - `fcb`: A Factor Family Basis, or `nothing`.
  - `Ms::Arr3Num`: Exposure history on the raw axis, `assets × factors × observations`.

# Validation

  - `size(Ms, 2) == fcb.K`, and `size(Ms, 3)` matches the observation axis of the basis, when `fcb` is a Factor Family Basis.

# Returns

  - `Ms::Arr3Num`: The exposure history on the reduced axis, `assets × reduced factors × observations`. It is a new `Array` under a basis, and `Ms` itself under `nothing`.

# Related

  - [`FactorFamilyBasis`](@ref)
  - [`reduce_loadings`](@ref)
"""
function reduce_exposures(::Nothing, Ms::Arr3Num)
    return Ms
end
function reduce_exposures(fcb::FactorFamilyBasis, Ms::Arr3Num)
    assert_factor_axis_length(size(Ms, 2), fcb.K, :Ms)
    assert_factor_basis_obs(size(Ms, 3), fcb, :Ms)
    Tf = promote_type(real(eltype(Ms)), real(eltype(fcb.ratios)))
    N, _, T = size(Ms)
    ret = retained_factor_indices(fcb)
    Y = Array{Tf, 3}(undef, N, length(ret), T)
    for t in 1:T, k in eachindex(ret), i in 1:N
        Y[i, k, t] = Tf(Ms[i, ret[k], t])
    end
    for j in eachindex(fcb.fnm)
        raw, red, col = family_retained_indices(fcb, j)
        d = fcb.fi[j][fcb.di[j]]
        for t in 1:T, p in eachindex(raw), i in 1:N
            Y[i, red[p], t] = Tf(Ms[i, raw[p], t]) -
                              Tf(fcb.ratios[t, col[p]]) * Tf(Ms[i, d, t])
        end
    end
    return Y
end
"""
    reduce_loadings(fcb::FactorFamilyBasis, M::MatNum, t::Integer = size(fcb.ratios, 1))

Map a point-in-time loading matrix onto the reduced factor axis.

This is [`reduce_exposures`](@ref) at one observation. It applies the ratios of observation `t` to a matrix of assets by raw factors. A stack of loading matrices, one slice per observation of the basis, is an exposure history, and [`reduce_exposures`](@ref) reduces it. Each of the two functions takes one rank of array, so a caller whose argument has no inferred type reaches one method.

# Mathematical definition

```math
\\begin{align}
\\mathbf{L} &= \\mathbf{M} \\mathbf{R}_{t}\\,.
\\end{align}
```

Where:

  - ``\\mathbf{M}``: Loading matrix on the raw axis, ``N \\times K``.
  - ``\\mathbf{L}``: Loading matrix on the reduced axis, ``N \\times K_{r}``.
  - $(math_dict[:R_t_fcb])
  - $(math_dict[:r_tj_fcb])
  - $(math_dict[:K_r_fcb])

# Arguments

  - `fcb`: A Factor Family Basis.
  - `M::MatNum`: Loading matrix on the raw axis, `assets × factors`.
  - `t::Integer`: Observation whose ratios the function applies to a matrix. It defaults to the last observation of the basis.

# Validation

  - The factor axis of `M` is `fcb.K`, and `t` indexes the observation axis of the basis.

# Returns

  - `L::Matrix{<:Real}`: The loading matrix on the reduced axis, `assets × reduced factors`.

# Related

  - [`FactorFamilyBasis`](@ref)
  - [`reduce_exposures`](@ref)
"""
function reduce_loadings(fcb::FactorFamilyBasis, M::MatNum,
                         t::Integer = size(fcb.ratios, 1))
    assert_factor_axis_length(size(M, 2), fcb.K, :M)
    assert_factor_basis_index(t, fcb)
    Tf = promote_type(real(eltype(M)), real(eltype(fcb.ratios)))
    N = size(M, 1)
    ret = retained_factor_indices(fcb)
    L = Matrix{Tf}(undef, N, length(ret))
    for k in eachindex(ret), i in 1:N
        L[i, k] = Tf(M[i, ret[k]])
    end
    for j in eachindex(fcb.fnm)
        raw, red, col = family_retained_indices(fcb, j)
        d = fcb.fi[j][fcb.di[j]]
        for p in eachindex(raw), i in 1:N
            L[i, red[p]] = Tf(M[i, raw[p]]) - Tf(fcb.ratios[t, col[p]]) * Tf(M[i, d])
        end
    end
    return L
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Refuse an observation index that does not lie on the observation axis of the basis.

# Arguments

  - `t::Integer`: Observation index.
  - `fcb`: A Factor Family Basis.

# Validation

  - `1 <= t <= size(fcb.ratios, 1)`.

# Returns

  - `nothing`.

# Related

  - [`FactorFamilyBasis`](@ref)
"""
function assert_factor_basis_index(t::Integer, fcb::FactorFamilyBasis)::Nothing
    T = size(fcb.ratios, 1)
    @argcheck(1 <= t <= T,
              DomainError(t,
                          "the observation index must lie in 1:$T, the observation axis of the basis"))
    return nothing
end
"""
    reduce_factor_returns(fcb::FactorFamilyBasis, f::MatNum)
    reduce_factor_returns(fcb::FactorFamilyBasis, f::VecNum)

Drop the redundant factor returns, giving the reduced-axis factor returns.

The reduction keeps the retained columns and applies no ratio. It undoes [`expand_factor_returns`](@ref), and the converse holds only for raw returns that satisfy the zero-sum condition of every constrained Factor Family.

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{f}^{\\mathrm{red}}_{t} &= \\mathbf{S}^{\\intercal} \\boldsymbol{f}^{\\mathrm{raw}}_{t}\\,, \\\\
\\mathbf{S}^{\\intercal} \\mathbf{R}_{t} &= \\mathbf{I}\\,.
\\end{align}
```

The second line follows from the definitions of ``\\mathbf{S}`` and ``\\mathbf{R}_{t}``.

Where:

  - $(math_dict[:f_t_fcb])
  - $(math_dict[:S_fcb])
  - $(math_dict[:R_t_fcb])
  - $(math_dict[:r_tj_fcb])
  - $(math_dict[:K_r_fcb])
  - $(math_dict[:I_identity])

# Arguments

  - `fcb`: A Factor Family Basis.
  - `f::VecNum_MatNum`: Factor returns on the raw axis, either one observation per row or one observation alone.

# Validation

  - The factor axis of `f` is `fcb.K`.

# Returns

  - `f::Array{<:Real}`: The factor returns on the reduced axis, of the same number of dimensions as the input.

# Related

  - [`FactorFamilyBasis`](@ref)
  - [`expand_factor_returns`](@ref)
"""
function reduce_factor_returns(fcb::FactorFamilyBasis, f::MatNum)
    assert_factor_axis_length(size(f, 2), fcb.K, :f)
    return f[:, retained_factor_indices(fcb)]
end
function reduce_factor_returns(fcb::FactorFamilyBasis, f::VecNum)
    assert_factor_axis_length(length(f), fcb.K, :f)
    return f[retained_factor_indices(fcb)]
end
"""
    reduce_factor_mu(fcb::FactorFamilyBasis, mu::VecNum)

Drop the redundant entries of a factor mean, giving the reduced-axis mean.

The reduction applies no ratio. It undoes [`expand_factor_returns`](@ref), and the converse holds only for a raw mean that satisfies the zero-sum condition of every constrained Factor Family.

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{\\mu}^{\\mathrm{red}} &= \\mathbf{S}^{\\intercal} \\boldsymbol{\\mu}^{\\mathrm{raw}}\\,, \\\\
\\mathbf{S}^{\\intercal} \\mathbf{R}_{t} &= \\mathbf{I}\\,.
\\end{align}
```

The second line follows from the definitions of ``\\mathbf{S}`` and ``\\mathbf{R}_{t}``.

Where:

  - $(math_dict[:mu_fcb])
  - $(math_dict[:S_fcb])
  - $(math_dict[:R_t_fcb])
  - $(math_dict[:r_tj_fcb])
  - $(math_dict[:K_r_fcb])
  - $(math_dict[:I_identity])

# Arguments

  - `fcb`: A Factor Family Basis.
  - `mu::VecNum`: Factor mean on the raw axis.

# Validation

  - `length(mu) == fcb.K`.

# Returns

  - `mu::Vector{<:Real}`: The factor mean on the reduced axis.

# Related

  - [`FactorFamilyBasis`](@ref)
  - [`expand_factor_returns`](@ref)
"""
function reduce_factor_mu(fcb::FactorFamilyBasis, mu::VecNum)
    assert_factor_axis_length(length(mu), fcb.K, :mu)
    return mu[retained_factor_indices(fcb)]
end
"""
    reduce_factor_covariance(fcb::FactorFamilyBasis, sigma::MatNum)
    reduce_factor_covariance(fcb::FactorFamilyBasis, sigma::Arr3Num)

Take the full-rank block of a factor covariance, giving the reduced-axis covariance.

The reduced factor returns are the retained raw ones, so the reduced covariance is the block of the retained factors and the reduction applies no ratio. It undoes [`expand_factor_covariance`](@ref), and the converse holds only for a raw covariance of the form ``\\mathbf{R}_{t} \\mathbf{\\Sigma}^{\\mathrm{red}} \\mathbf{R}_{t}^{\\intercal}``. A stack of covariances, one slice per observation, gives the stack of their blocks.

# Mathematical definition

```math
\\begin{align}
\\mathbf{\\Sigma}^{\\mathrm{red}} &= \\mathbf{S}^{\\intercal} \\mathbf{\\Sigma}^{\\mathrm{raw}} \\mathbf{S}\\,, \\\\
\\mathbf{S}^{\\intercal} \\mathbf{R}_{t} &= \\mathbf{I}\\,.
\\end{align}
```

The second line follows from the definitions of ``\\mathbf{S}`` and ``\\mathbf{R}_{t}``.

Where:

  - $(math_dict[:Sigma_fcb])
  - $(math_dict[:S_fcb])
  - $(math_dict[:R_t_fcb])
  - $(math_dict[:r_tj_fcb])
  - $(math_dict[:K_r_fcb])
  - $(math_dict[:I_identity])

# Arguments

  - `fcb`: A Factor Family Basis.
  - `sigma::MatNum_Arr3Num`: Factor covariance on the raw axis, `factors × factors`, or a stack of them, `factors × factors × observations`.

# Validation

  - Both factor axes of `sigma` are `fcb.K`.

# Returns

  - `sigma::Array{<:Real}`: The factor covariance on the reduced axis, of the same number of dimensions as the input.

# Related

  - [`FactorFamilyBasis`](@ref)
  - [`expand_factor_covariance`](@ref)
"""
function reduce_factor_covariance(fcb::FactorFamilyBasis, sigma::MatNum)
    assert_factor_axis_length(size(sigma, 1), fcb.K, :sigma)
    assert_factor_axis_length(size(sigma, 2), fcb.K, :sigma)
    ret = retained_factor_indices(fcb)
    return sigma[ret, ret]
end
function reduce_factor_covariance(fcb::FactorFamilyBasis, sigma::Arr3Num)
    assert_factor_axis_length(size(sigma, 1), fcb.K, :sigma)
    assert_factor_axis_length(size(sigma, 2), fcb.K, :sigma)
    ret = retained_factor_indices(fcb)
    return sigma[ret, ret, :]
end
"""
    dropped_factor_weights(fcb::FactorFamilyBasis, t::Integer)
    dropped_factor_weights(fcb::FactorFamilyBasis)

Return the reduced-axis weights that reconstruct the dropped factors at one observation.

Row `j` holds the coefficients of the zero-sum condition of family `j`, so the row applied to a reduced-axis vector gives the entry of the factor that family drops. The function builds these rows from the ratios and never forms the change of basis. Without `t`, it gives the weights of every observation of the basis, one slice per observation.

# Mathematical definition

```math
\\begin{align}
\\mathbf{W}_{t} &= \\mathbf{D}^{\\intercal} \\mathbf{R}_{t}\\,.
\\end{align}
```

The row of a family that drops ``k`` holds ``-r_{t}(j)`` in the column of each retained member ``j``, and zero in every other column.

Where:

  - $(math_dict[:W_t_fcb])
  - $(math_dict[:D_fcb])
  - $(math_dict[:R_t_fcb])
  - $(math_dict[:r_tj_fcb])
  - $(math_dict[:K_r_fcb])

# Arguments

  - `fcb`: A Factor Family Basis.
  - `t::Integer`: Observation whose ratios the function reads.

# Validation

  - `t` indexes the observation axis of the basis.

# Returns

  - `W::Array{<:Real}`: The reconstruction weights, `constrained families × reduced factors`, or without `t` the stack of them, `constrained families × reduced factors × observations`.

# Related

  - [`FactorFamilyBasis`](@ref)
  - [`expand_factor_covariance`](@ref)
"""
function dropped_factor_weights(fcb::FactorFamilyBasis, t::Integer)
    assert_factor_basis_index(t, fcb)
    Tf = real(eltype(fcb.ratios))
    W = zeros(Tf, length(fcb.fnm), reduced_factor_count(fcb))
    for j in eachindex(fcb.fnm)
        _, red, col = family_retained_indices(fcb, j)
        for p in eachindex(red)
            W[j, red[p]] = -Tf(fcb.ratios[t, col[p]])
        end
    end
    return W
end
function dropped_factor_weights(fcb::FactorFamilyBasis)
    T = size(fcb.ratios, 1)
    W = zeros(real(eltype(fcb.ratios)), length(fcb.fnm), reduced_factor_count(fcb), T)
    for t in 1:T
        W[:, :, t] = dropped_factor_weights(fcb, t)
    end
    return W
end
"""
    expand_factor_returns(fcb::FactorFamilyBasis, g::MatNum)
    expand_factor_returns(fcb::FactorFamilyBasis, mu::VecNum, t::Integer = size(fcb.ratios, 1))

Reconstruct the raw-axis factor returns, or a raw-axis factor mean, from the reduced-axis ones.

A vector is the returns of one observation, or a factor mean. The function expands it with the ratios of observation `t`, and [`reduce_factor_mu`](@ref) undoes it for a mean.

The retained returns pass through, and the zero-sum condition of each family gives the return of the factor it drops.

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{f}^{\\mathrm{raw}}_{t} &= \\mathbf{R}_{t} \\boldsymbol{f}^{\\mathrm{red}}_{t}\\,, \\\\
f^{\\mathrm{raw}}_{t,k} &= -\\sum_{j \\in \\mathcal{F} \\setminus \\{k\\}} r_{t}(j) \\, f^{\\mathrm{raw}}_{t,j}\\,.
\\end{align}
```

The second line follows from the first for every constrained Factor Family ``\\mathcal{F}`` that drops ``k``.

Where:

  - $(math_dict[:f_t_fcb])
  - $(math_dict[:R_t_fcb])
  - $(math_dict[:r_tj_fcb])
  - $(math_dict[:F_fam_att])
  - $(math_dict[:K_r_fcb])

# Arguments

  - `fcb`: A Factor Family Basis.
  - `g::MatNum`: Factor returns on the reduced axis, one observation per row, or one mean per observation. The function expands each row with the ratios of that row.
  - `mu::VecNum`: Factor returns of one observation, or a factor mean, on the reduced axis.
  - `t::Integer`: Observation whose ratios the function applies to a vector. It defaults to the last observation of the basis.

# Validation

  - The factor axis of `g` or `mu` is the reduced factor count, `t` indexes the observation axis of the basis, and a matrix matches that axis.

# Returns

  - `f::Array{<:Real}`: The factor returns on the raw axis, of the same number of dimensions as the input.

# Related

  - [`FactorFamilyBasis`](@ref)
  - [`reduce_factor_returns`](@ref)
  - [`reduce_factor_mu`](@ref)
"""
function expand_factor_returns(fcb::FactorFamilyBasis, g::MatNum)
    assert_factor_axis_length(size(g, 2), reduced_factor_count(fcb), :g)
    assert_factor_basis_obs(size(g, 1), fcb, :g)
    Tf = promote_type(real(eltype(g)), real(eltype(fcb.ratios)))
    T = size(g, 1)
    f = zeros(Tf, T, fcb.K)
    ret = retained_factor_indices(fcb)
    for k in eachindex(ret), t in 1:T
        f[t, ret[k]] = Tf(g[t, k])
    end
    for j in eachindex(fcb.fnm)
        _, red, col = family_retained_indices(fcb, j)
        d = fcb.fi[j][fcb.di[j]]
        for t in 1:T
            s = zero(Tf)
            for p in eachindex(red)
                s += Tf(fcb.ratios[t, col[p]]) * Tf(g[t, red[p]])
            end
            f[t, d] = -s
        end
    end
    return f
end
function expand_factor_returns(fcb::FactorFamilyBasis, mu::VecNum,
                               t::Integer = size(fcb.ratios, 1))
    assert_factor_axis_length(length(mu), reduced_factor_count(fcb), :mu)
    assert_factor_basis_index(t, fcb)
    Tf = promote_type(real(eltype(mu)), real(eltype(fcb.ratios)))
    f = zeros(Tf, fcb.K)
    ret = retained_factor_indices(fcb)
    for k in eachindex(ret)
        f[ret[k]] = Tf(mu[k])
    end
    for j in eachindex(fcb.fnm)
        _, red, col = family_retained_indices(fcb, j)
        d = fcb.fi[j][fcb.di[j]]
        s = zero(Tf)
        for p in eachindex(red)
            s += Tf(fcb.ratios[t, col[p]]) * Tf(mu[red[p]])
        end
        f[d] = -s
    end
    return f
end
"""
    expand_factor_covariance(fcb::FactorFamilyBasis, sigma::MatNum,
                             t::Integer = size(fcb.ratios, 1))
    expand_factor_covariance(fcb::FactorFamilyBasis, sigma::Arr3Num)
    expand_factor_covariance(fcb::Nothing, sigma::Arr3Num)

Reconstruct the raw-axis factor covariance from the reduced-axis one.

The answer is singular by construction, because the raw axis is a linear image of a smaller one. [`reduce_factor_covariance`](@ref) undoes it. A stack holds one covariance per observation of the basis, and the function expands slice `t` with the ratios of observation `t`. The standard errors of a realised attribution read such a stack, one covariance of the estimated factor returns per observation.

A fit with no family re-basis holds `nothing` in its basis slot, and its regression axis is the raw axis. The method on `Nothing` returns the stack unchanged, without a check, as [`cross_sectional_transform`](@ref) does for a skipped step.

# Mathematical definition

```math
\\begin{align}
\\mathbf{\\Sigma}^{\\mathrm{raw}} &= \\mathbf{R}_{t} \\mathbf{\\Sigma}^{\\mathrm{red}} \\mathbf{R}_{t}^{\\intercal}\\,, \\\\
\\mathbf{S}^{\\intercal} \\mathbf{\\Sigma}^{\\mathrm{raw}} \\mathbf{S} &= \\mathbf{\\Sigma}^{\\mathrm{red}}\\,, \\\\
\\mathbf{D}^{\\intercal} \\mathbf{\\Sigma}^{\\mathrm{raw}} \\mathbf{S} &= \\mathbf{W}_{t} \\mathbf{\\Sigma}^{\\mathrm{red}}\\,, \\\\
\\mathbf{D}^{\\intercal} \\mathbf{\\Sigma}^{\\mathrm{raw}} \\mathbf{D} &= \\mathbf{W}_{t} \\mathbf{\\Sigma}^{\\mathrm{red}} \\mathbf{W}_{t}^{\\intercal}\\,, \\\\
\\operatorname{rank} \\mathbf{\\Sigma}^{\\mathrm{raw}} &\\le K_{r} < K\\,.
\\end{align}
```

The last four lines follow from the first. The second, third and fourth give the retained block, the block of the dropped rows against the retained columns, and the dropped block.

Where:

  - $(math_dict[:Sigma_fcb])
  - $(math_dict[:R_t_fcb])
  - $(math_dict[:r_tj_fcb])
  - $(math_dict[:S_fcb])
  - $(math_dict[:D_fcb])
  - $(math_dict[:W_t_fcb])
  - $(math_dict[:K_r_fcb])
  - $(math_dict[:K])

# Algorithm

 1. Check that `sigma` is ``K_{r} \\times K_{r}``.
 2. Build the reconstruction weights `W` of observation `t` with [`dropped_factor_weights`](@ref).
 3. Multiply `W` by `sigma` with [`support_product`](@ref), giving `DR`, the block of the dropped rows against the retained columns. A `NaN` of `sigma` reaches only the dropped factors whose weight at it is not zero.
 4. Multiply `W`, `sigma` and the transpose of `W` with [`support_product`](@ref), giving `DD`, the dropped block.
 5. Write `sigma`, `DR`, the transpose of `DR` and `DD` into their blocks of the ``K \\times K`` answer `raw`.
 6. For a stack, check that it holds one slice per observation of the basis, and do steps 1 to 5 on slice `t` with the ratios of observation `t`.

# Arguments

  - `fcb`: A Factor Family Basis, or `nothing` for a stack on the raw axis.
  - `sigma::MatNum_Arr3Num`: Factor covariance on the reduced axis, `reduced factors × reduced factors`, or a stack of them, `reduced factors × reduced factors × observations`.
  - `t::Integer`: Observation whose ratios the function applies to a matrix. It defaults to the last observation of the basis.

# Validation

  - Both factor axes of `sigma` are the reduced factor count, `t` indexes the observation axis of the basis, and a stack matches that axis, when `fcb` is a Factor Family Basis.

# Returns

  - `sigma::Array{<:Real}`: The factor covariance on the raw axis, of the same number of dimensions as the input. It is a new `Array` under a basis, and `sigma` itself under `nothing`.

# Examples

```jldoctest
julia> fcb = FactorFamilyBasis(; fnm = ["ind"], fi = [[2, 3]], di = [2],
                               ratios = reshape([0.5, 2.0], 2, 1), K = 3);

julia> V = cat([1.0 0.0; 0.0 1.0], [1.0 0.0; 0.0 4.0]; dims = 3);

julia> S = PortfolioOptimisers.expand_factor_covariance(fcb, V);

julia> S[:, :, 1]
3×3 Matrix{Float64}:
 1.0   0.0   0.0
 0.0   1.0  -0.5
 0.0  -0.5   0.25

julia> S[:, :, 2] == PortfolioOptimisers.expand_factor_covariance(fcb, V[:, :, 2], 2)
true
```

# Related

  - [`FactorFamilyBasis`](@ref)
  - [`reduce_factor_covariance`](@ref)
  - [`dropped_factor_weights`](@ref)
  - [`support_product`](@ref)
"""
function expand_factor_covariance(fcb::FactorFamilyBasis, sigma::MatNum,
                                  t::Integer = size(fcb.ratios, 1))
    Kr = reduced_factor_count(fcb)
    assert_factor_axis_length(size(sigma, 1), Kr, :sigma)
    assert_factor_axis_length(size(sigma, 2), Kr, :sigma)
    W = dropped_factor_weights(fcb, t)
    Tf = promote_type(real(eltype(sigma)), eltype(W))
    ret = retained_factor_indices(fcb)
    drp = dropped_factor_indices(fcb)
    # A dropped factor reads the covariance of its own family alone, so a `NaN` of another
    # family must not reach it through a zero weight.
    DR = support_product(W, sigma)
    DD = support_product(W, sigma, W)
    raw = zeros(Tf, fcb.K, fcb.K)
    for b in eachindex(ret), a in eachindex(ret)
        raw[ret[a], ret[b]] = Tf(sigma[a, b])
    end
    for b in eachindex(ret), a in eachindex(drp)
        raw[drp[a], ret[b]] = Tf(DR[a, b])
        raw[ret[b], drp[a]] = Tf(DR[a, b])
    end
    for b in eachindex(drp), a in eachindex(drp)
        raw[drp[a], drp[b]] = Tf(DD[a, b])
    end
    return raw
end
function expand_factor_covariance(fcb::FactorFamilyBasis, sigma::Arr3Num)
    assert_factor_basis_obs(size(sigma, 3), fcb, :sigma)
    Tf = promote_type(real(eltype(sigma)), real(eltype(fcb.ratios)))
    T = size(sigma, 3)
    raw = Array{Tf, 3}(undef, fcb.K, fcb.K, T)
    for t in 1:T
        raw[:, :, t] = expand_factor_covariance(fcb, view(sigma, :, :, t), t)
    end
    return raw
end
function expand_factor_covariance(::Nothing, sigma::Arr3Num)
    return sigma
end
"""
    project_factor_coordinates(fcb::FactorFamilyBasis, x::MatNum)
    project_factor_coordinates(fcb::FactorFamilyBasis, x::VecNum)

Project raw factor-space coordinates into the reduced basis.

The map applies the transpose of the change of basis, so it is not a column selection. The coordinate of a dropped factor contributes to the retained coordinates of its family. The factor exposure of a portfolio is such a coordinate.

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{y} &= \\mathbf{R}_{t}^{\\intercal} \\boldsymbol{x}\\,, \\\\
\\mathbf{R}_{t}^{\\intercal} \\boldsymbol{g}_{t} &= (\\mathbf{B}_{t} \\mathbf{R}_{t})^{\\intercal} \\boldsymbol{w}_{t}\\,.
\\end{align}
```

The entry of a retained member ``j`` of a family that drops ``k`` is ``x_{j} - r_{t}(j) \\, x_{k}``, and the entry of a factor outside every constrained family is ``x_{j}``. The second line follows from the first, because ``\\boldsymbol{g}_{t} = \\mathbf{B}_{t}^{\\intercal} \\boldsymbol{w}_{t}``. The projected factor exposure of a portfolio is its exposure to the reduced factors of [`reduce_exposures`](@ref).

Where:

  - ``\\boldsymbol{x}``: Coordinates on the raw axis, ``K \\times 1``, with entry ``x_{j}`` for factor ``j``.
  - ``\\boldsymbol{y}``: Coordinates on the reduced axis, ``K_{r} \\times 1``.
  - $(math_dict[:R_t_fcb])
  - $(math_dict[:r_tj_fcb])
  - $(math_dict[:K_r_fcb])
  - $(math_dict[:g_t_att])
  - $(math_dict[:B_t_att])
  - $(math_dict[:w_t_att])

# Arguments

  - `fcb`: A Factor Family Basis.
  - `x::VecNum_MatNum`: Coordinates on the raw axis, either one observation per row or one observation alone. The function projects each row of a matrix with the ratios of that row, and a vector with the ratios of the last observation.

# Validation

  - The factor axis of `x` is `fcb.K`, and a matrix matches the observation axis of the basis.

# Returns

  - `y::Array{<:Real}`: The coordinates on the reduced axis, of the same number of dimensions as the input.

# Related

  - [`FactorFamilyBasis`](@ref)
  - [`reduce_factor_returns`](@ref)
"""
function project_factor_coordinates(fcb::FactorFamilyBasis, x::MatNum)
    assert_factor_axis_length(size(x, 2), fcb.K, :x)
    assert_factor_basis_obs(size(x, 1), fcb, :x)
    Tf = promote_type(real(eltype(x)), real(eltype(fcb.ratios)))
    T = size(x, 1)
    ret = retained_factor_indices(fcb)
    y = Matrix{Tf}(undef, T, length(ret))
    for k in eachindex(ret), t in 1:T
        y[t, k] = Tf(x[t, ret[k]])
    end
    for j in eachindex(fcb.fnm)
        raw, red, col = family_retained_indices(fcb, j)
        d = fcb.fi[j][fcb.di[j]]
        for p in eachindex(raw), t in 1:T
            y[t, red[p]] = Tf(x[t, raw[p]]) - Tf(fcb.ratios[t, col[p]]) * Tf(x[t, d])
        end
    end
    return y
end
function project_factor_coordinates(fcb::FactorFamilyBasis, x::VecNum)
    assert_factor_axis_length(length(x), fcb.K, :x)
    t = size(fcb.ratios, 1)
    Tf = promote_type(real(eltype(x)), real(eltype(fcb.ratios)))
    ret = retained_factor_indices(fcb)
    y = Vector{Tf}(undef, length(ret))
    for k in eachindex(ret)
        y[k] = Tf(x[ret[k]])
    end
    for j in eachindex(fcb.fnm)
        raw, red, col = family_retained_indices(fcb, j)
        d = fcb.fi[j][fcb.di[j]]
        for p in eachindex(raw)
            y[red[p]] = Tf(x[raw[p]]) - Tf(fcb.ratios[t, col[p]]) * Tf(x[d])
        end
    end
    return y
end
"""
$(DocStringExtensions.TYPEDEF)

The answer of an Unseen Member rule: the design that the regression of a [`CrossSectionalFactorPrior`](@ref) solves, and the change of each observation that maps its coefficients back to the reduced factor returns.

[`unseen_member_design`](@ref) returns it, and an Unseen Member rule of a caller builds it in its own method of that verb, as the `# Interfaces` section of [`AbstractUnseenMemberRule`](@ref) states. So the type is the contract of the interface, and its constructor checks each change against the design. The fit regresses on `Z`, and [`unseen_member_returns`](@ref) maps the coefficients of each observation in `P` back. A caller reads the fields by name, as `res.Z` or `(; Z, P) = res`.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    UnseenMemberDesignResult(Z::Arr3Num,
                             P::Union{Tuple{Vararg{Pair{<:Integer, <:AbstractMatrix}}}, AbstractVector{<:Pair{<:Integer, <:AbstractMatrix}}})
    UnseenMemberDesignResult(; Z::Arr3Num,
                             P::Union{Tuple{Vararg{Pair{<:Integer, <:AbstractMatrix}}}, AbstractVector{<:Pair{<:Integer, <:AbstractMatrix}}} = ())

The positional constructor checks the values. The keyword constructor takes `Z` by name, and `P` with the default `()`, a rule that changes no observation, and calls it.

## Validation

  - The observation `t` of each pair of `P` is an observation of `Z`, in `axes(Z, 3)`. Otherwise, the constructor raises a `DomainError`.
  - The change `P_t` of each pair of `P` is square on the factor axis of `Z`, `size(Z, 2) × size(Z, 2)`. Otherwise, the constructor raises a `DimensionMismatch`.

# Examples

```jldoctest
julia> res = PortfolioOptimisers.UnseenMemberDesignResult(; Z = ones(2, 2, 3),
                                                          P = [2 => [1.0 0.0; 0.0 0.0]]);

julia> (size(res.Z), first.(res.P))
((2, 2, 3), [2])

julia> PortfolioOptimisers.UnseenMemberDesignResult(ones(2, 2, 3), [4 => [1.0 0.0; 0.0 0.0]])
ERROR: DomainError with 4:
the observation of each change must be an observation of Z, in 1:3
[...]
```

# Related

  - [`unseen_member_design`](@ref)
  - [`AbstractUnseenMemberRule`](@ref)
  - [`ZeroUnseenMember`](@ref)
  - [`unseen_member_returns`](@ref)
"""
@concrete struct UnseenMemberDesignResult <: AbstractResult
    """
    The design to regress on, `assets × reduced factors × observations`.
    """
    Z
    """
    One `t => P_t` pair per observation that the rule changes, where `P_t` is `reduced factors × reduced factors`, and the factor returns of `t` are `P_t` times the coefficients of `t`. It is empty or `()` when the rule changes no observation.
    """
    P
    function UnseenMemberDesignResult(Z::Arr3Num,
                                      P::Union{Tuple{Vararg{Pair{<:Integer,
                                                                 <:AbstractMatrix}}},
                                               AbstractVector{<:Pair{<:Integer,
                                                                     <:AbstractMatrix}}})
        K = size(Z, 2)
        for (t, Pt) in P
            @argcheck(t in axes(Z, 3),
                      DomainError(t,
                                  "the observation of each change must be an observation of Z, in 1:$(size(Z, 3))"))
            @argcheck(size(Pt) == (K, K),
                      DimensionMismatch("the change of observation $t is $(size(Pt, 1))×$(size(Pt, 2)), and it must be $K×$K, square on the factor axis of Z"))
        end
        return new{typeof(Z), typeof(P)}(Z, P)
    end
end
function UnseenMemberDesignResult(; Z::Arr3Num,
                                  P::Union{Tuple{Vararg{Pair{<:Integer, <:AbstractMatrix}}},
                                           AbstractVector{<:Pair{<:Integer,
                                                                 <:AbstractMatrix}}} = ())::UnseenMemberDesignResult
    return UnseenMemberDesignResult(Z, P)
end
"""
    unseen_member_design(rule::AbstractUnseenMemberRule, fcb::Nothing, B::Arr3Num, Zl::Arr3Num,
                         W::MatNum) -> UnseenMemberDesignResult
    unseen_member_design(rule::SolvedUnseenMember, fcb::FactorFamilyBasis, B::Arr3Num,
                         Zl::Arr3Num, W::MatNum) -> UnseenMemberDesignResult
    unseen_member_design(rule::ZeroUnseenMember, fcb::FactorFamilyBasis, B::Arr3Num,
                         Zl::Arr3Num, W::MatNum) -> UnseenMemberDesignResult

Return the design that the regression of a [`CrossSectionalFactorPrior`](@ref) solves under an Unseen Member rule, and the change of each observation that maps its coefficients back.

Without a constrained Factor Family there is no Unseen Member. Under [`SolvedUnseenMember`](@ref) the regression solves the reduced design itself. In both cases the design is `Zl`, and no observation changes.

The exposures lag the returns, so the condition of an observation reads the benchmark weights of an earlier one. An asset that loads on a member there can leave the regression sample of the observation, for example when it delists. If no asset of the sample loads on the member, the data state nothing about its return, and its column of the raw design is zero. The member then fixes the condition by itself. The condition no longer identifies the other members of the family, so the reduced design is rank-deficient, and a pseudo-inverse answer depends on the member that the family drops.

Under [`ZeroUnseenMember`](@ref) the function gives the member a return of zero, as an Empty Factor has, and as the member has at an observation that gives it no benchmark weight. The condition then holds over the members that the sample sees, and over the whole family too, because the member adds a zero term to it. So the observation is identified again, and its answer does not depend on the dropped member. The residuals of the pairs of positive weight do not change when the members that the sample sees span the same fitted values, as a one-hot family does. The residual of an asset outside the sample reads the return of each Unseen Member that it loads on, which is zero.

# Mathematical definition

```math
\\begin{align}
\\mathcal{U}_{t} &= \\left\\{j \\in \\mathcal{F} : B_{tij} = 0 \\ \\forall i : u_{ti} > 0\\right\\}\\,, \\\\
f^{\\mathrm{raw}}_{t,j} &= 0\\,, \\quad j \\in \\mathcal{U}_{t}\\,, \\\\
\\sum_{j \\in \\mathcal{F} \\setminus \\mathcal{U}_{t}} c_{t}(j) \\, f^{\\mathrm{raw}}_{t,j} &= 0\\,, \\\\
\\boldsymbol{f}^{\\mathrm{red}}_{t} &= \\mathbf{P}_{t} \\boldsymbol{h}_{t}\\,, \\quad \\boldsymbol{h}_{t} = \\underset{\\boldsymbol{h}}{\\arg\\min} \\sum_{i} u_{ti} \\left(x_{t,\\,i} - \\mathbf{B}^{\\mathrm{red}}_{t,i} \\mathbf{P}_{t} \\boldsymbol{h}\\right)^{2}\\,.
\\end{align}
```

``\\mathbf{P}_{t}`` is the identity with a zero column at each retained member of ``\\mathcal{U}_{t}``. When the dropped member ``k`` is in ``\\mathcal{U}_{t}``, the condition moves onto the retained member ``q`` the sample sees with the largest ``|r_{t}(q)|``: the column of ``q`` is zero, and its row holds ``-r_{t}(j) / r_{t}(q)`` at each other retained member ``j`` the sample sees. So ``\\mathbf{B}^{\\mathrm{red}}_{t} \\mathbf{P}_{t} \\boldsymbol{h}_{t} = \\mathbf{B}^{\\mathrm{red}}_{t} \\boldsymbol{f}^{\\mathrm{red}}_{t}``. ``\\mathbf{P}_{t}`` is idempotent, ``\\mathbf{P}_{t} \\mathbf{P}_{t} = \\mathbf{P}_{t}``, so the changed design times the factor returns is the same product too, and a consumer that reads the changed design with the stored factor returns gets the fitted values of the fit. The covariance of the factor returns is ``\\mathbf{P}_{t} \\mathbf{V}_{h} \\mathbf{P}_{t}^{\\intercal}``, where ``\\mathbf{V}_{h}`` is the covariance of ``\\boldsymbol{h}_{t}``. So an Unseen Member has a variance of zero, as its return is stated, not estimated. And the expansion of ``\\boldsymbol{f}^{\\mathrm{red}}_{t}`` through ``\\mathbf{R}_{t}`` gives the raw returns above. Under [`ZeroUnseenMember`](@ref) the function changes no observation where every member of ``\\mathcal{U}_{t}`` has ``c_{t}(j) = 0`` and the sample sees ``k``, because there the zero column already states that answer.

Where:

  - $(math_dict[:F_fam_att])
  - ``\\mathcal{U}_{t}``: Members of ``\\mathcal{F}`` that no asset of positive weight at observation ``t`` loads on.
  - $(math_dict[:B_tik_cs])
  - $(math_dict[:u_ti_cs])
  - $(math_dict[:c_tj_fcb])
  - $(math_dict[:r_tj_fcb])
  - $(math_dict[:f_t_fcb])
  - ``\\mathbf{B}^{\\mathrm{red}}_{t,i}``: Reduced exposures of asset ``i`` at observation ``t``, ``1 \\times K_{r}``.
  - $(math_dict[:x_ti_ret])
  - ``\\mathbf{P}_{t}``: Change of the reduced design of observation ``t``, ``K_{r} \\times K_{r}``.
  - ``\\boldsymbol{h}_{t}``: Coefficients of the regression on the changed design, ``K_{r} \\times 1``.

# Arguments

  - `rule`: The Unseen Member rule.
  - `fcb`: The Factor Family Basis of the lagged exposures, one row per observation of `Zl`, or `nothing` without a constrained Factor Family.
  - `B`: Lagged exposures on the raw axis, `assets × factors × observations`.
  - `Zl`: Lagged exposures on the reduced axis, which `fcb` gives from `B`.
  - `W`: Cross-sectional weights matrix `observations × assets`. The pairs of positive weight are the sample of each observation, as [`cross_sectional_design_mask`](@ref) states it. The fit passes the weights it regresses with, and a consumer of a [`CrossSectionalFactorModel`](@ref) passes the stored weights `rw`.

# Validation

  - The factor axis of `B` is `fcb.K`, and `B` matches the observation axis of the basis.
  - `W` has the observations and the assets of `B`.

# Returns

  - `res::UnseenMemberDesignResult`: `Z`, the design to regress on, `Zl` with `Zl[:, :, t] * P_t` at each observation in `P`, and `P`, one `t => P_t` pair per observation that the function changes. `P` is empty when the function changes none, and `()` without a basis or under [`SolvedUnseenMember`](@ref).

# Related

  - [`UnseenMemberDesignResult`](@ref)
  - [`AbstractUnseenMemberRule`](@ref)
  - [`ZeroUnseenMember`](@ref)
  - [`SolvedUnseenMember`](@ref)
  - [`unseen_member_returns`](@ref)
  - [`reduce_exposures`](@ref)
  - [`cross_sectional_live_regression`](@ref)
"""
function unseen_member_design(::AbstractUnseenMemberRule, ::Nothing, ::Arr3Num, Zl::Arr3Num,
                              ::MatNum)::UnseenMemberDesignResult
    return UnseenMemberDesignResult(Zl, ())
end
function unseen_member_design(::SolvedUnseenMember, ::FactorFamilyBasis, ::Arr3Num,
                              Zl::Arr3Num, ::MatNum)::UnseenMemberDesignResult
    return UnseenMemberDesignResult(Zl, ())
end
function unseen_member_design(::ZeroUnseenMember, fcb::FactorFamilyBasis, B::Arr3Num,
                              Zl::Arr3Num, W::MatNum)::UnseenMemberDesignResult
    assert_factor_axis_length(size(B, 2), fcb.K, :B)
    assert_factor_basis_obs(size(B, 3), fcb, :B)
    @argcheck(size(W) == (size(B, 3), size(B, 1)),
              DimensionMismatch("W ($(size(W, 1))×$(size(W, 2))) must match B ($(size(B, 1))×$(size(B, 2))×$(size(B, 3))) on the observation and asset axes"))
    act = W .> zero(eltype(W))
    Tp = real(eltype(fcb.ratios))
    P = Pair{Int, Matrix{Tp}}[]
    for t in axes(B, 3)
        Pt = unseen_member_change(fcb, view(B, :, :, t), view(act, t, :), t)
        if !isnothing(Pt)
            push!(P, t => Pt)
        end
    end
    if isempty(P)
        return UnseenMemberDesignResult(Zl, P)
    end
    Z = similar(Zl, promote_type(eltype(Zl), Tp))
    copyto!(Z, Zl)
    # A product over views of an open element type is opaque to the analysis, so the rows that
    # change take a loop of scalar products.
    for (t, Pt) in P, k in axes(Pt, 2), i in axes(Z, 1)
        Z[i, k, t] = sum(j -> Zl[i, j, t] * Pt[j, k], axes(Pt, 1))
    end
    return UnseenMemberDesignResult(Z, P)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the change of the reduced design of one observation under [`ZeroUnseenMember`](@ref), or `nothing` when the observation needs none.

A family needs a change when the sample does not see its dropped member, or when it does not see a retained member that carries a ratio other than zero. [`unseen_member_design`](@ref) states the change and its mathematics.

# Arguments

  - `fcb`: The Factor Family Basis of the lagged exposures.
  - `Bt`: The lagged exposures of the observation on the raw axis, `assets × factors`.
  - `at`: `true` at each asset of positive weight at the observation.
  - `t`: The observation, a row of `fcb.ratios`.

# Returns

  - `Pt::Option{<:Matrix}`: The change, `reduced factors × reduced factors`, or `nothing`.

# Related

  - [`unseen_member_design`](@ref)
  - [`unseen_member_family!`](@ref)
"""
function unseen_member_change(fcb::FactorFamilyBasis, Bt::MatNum, at::AbstractVector{Bool},
                              t::Integer)
    Tp = real(eltype(fcb.ratios))
    seen(i) = any(n -> at[n] && !iszero(Bt[n, i]), eachindex(at))
    Pt = nothing
    for j in eachindex(fcb.fnm)
        raw, red, col = family_retained_indices(fcb, j)
        us = map(!seen, raw)
        ds = seen(fcb.fi[j][fcb.di[j]])
        r = view(fcb.ratios, t, col)
        if ds && all(iszero, view(r, us))
            continue
        end
        Pt = something(Pt,
                       Matrix{Tp}(LinearAlgebra.I, reduced_factor_count(fcb),
                                  reduced_factor_count(fcb)))
        unseen_member_family!(Pt, red, r, us, ds)
    end
    return Pt
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Write the change of one constrained Factor Family into the change of the reduced design of one observation.

The column of each retained member that the sample does not see becomes zero. When the sample does not see the dropped member either, the zero-sum condition moves onto the retained member `q` that the sample sees with the largest ``|r_{t}(q)|``: its column becomes zero, and its row holds ``-r_{t}(j) / r_{t}(q)`` at each other retained member ``j`` that the sample sees. A family whose members the sample sees carry no ratio other than zero keeps the other columns, because the condition then reads the dropped member alone.

# Arguments

  - `Pt`: The change of the observation, modified in place.
  - `red`: The reduced-axis index of each retained member of the family.
  - `r`: The ratio of each retained member at the observation.
  - `us`: `true` at each retained member that the sample does not see.
  - `ds`: Whether the sample sees the dropped member.

# Returns

  - `Pt::Matrix`: The change, modified in place.

# Related

  - [`unseen_member_change`](@ref)
  - [`unseen_member_design`](@ref)
"""
function unseen_member_family!(Pt::Matrix, red::AbstractVector{<:Integer}, r::VecNum,
                               us::AbstractVector{Bool}, ds::Bool)
    Pt[:, view(red, us)] .= zero(eltype(Pt))
    live = findall(!, us)
    if ds || isempty(live)
        return Pt
    end
    q = argmax(p -> abs(r[p]), live)
    if iszero(r[q])
        return Pt
    end
    for p in live
        Pt[red[q], red[p]] = -r[p] / r[q]
    end
    Pt[red[q], red[q]] = zero(eltype(Pt))
    return Pt
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Map the coefficients of a regression on the design of [`unseen_member_design`](@ref) back to the reduced factor returns.

The row of each changed observation `t` becomes `P_t` times the coefficients of that row. Every other row, the residuals, the counts, the intercept, the leverage-one mark and the dropped-column mask stay as the regression gives them. The mask names the columns of the changed design, so a diagnostic composes it with `P_t`. The design times the coefficients equals the reduced exposures times the factor returns, so the residuals are those of the factor returns.

# Arguments

  - `csr`: The regression on the changed design.
  - `P`: The `t => P_t` pairs of [`unseen_member_design`](@ref).

# Returns

  - `csr::CrossSectionalRegression`: The regression with the reduced factor returns in `f`. It is `csr` itself when `P` is empty.

# Related

  - [`unseen_member_design`](@ref)
"""
function unseen_member_returns(csr::CrossSectionalRegression, P)
    if isempty(P)
        return csr
    end
    f = copy(csr.f)
    for (t, Pt) in P
        LinearAlgebra.mul!(view(f, t, :), Pt, view(csr.f, t, :))
    end
    return rebuild_struct(csr, (; f = f))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the change of the reduced design of one observation from the pairs of [`unseen_member_design`](@ref), or `nothing` when the observation has none.

A consumer that rebuilds the design of each observation reads the change of that observation here, so an observation without a change takes its usual code.

# Arguments

  - `P`: The `t => P_t` pairs of [`unseen_member_design`](@ref).
  - `t`: The observation.

# Returns

  - `Pt::Option{<:AbstractMatrix}`: The change of observation `t`, or `nothing`.

# Related

  - [`unseen_member_design`](@ref)
  - [`cross_sectional_regression_t_stats`](@ref)
  - [`attribution_error_pass`](@ref)
"""
function unseen_member_change_at(P, t::Integer)
    for (s, Ps) in P
        if s == t
            return Ps
        end
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDEF)

The exposures of a design and the changes that go with them, after the rules that change the design.

This type is an implementation detail and is not intended for direct use. [`cross_sectional_dropped_design`](@ref) and [`cross_sectional_regression_design`](@ref) make it for the exposure history of a regression. [`attribution_dropped_observation`](@ref) makes it for one observation. [`cross_sectional_regression_t_stats`](@ref) reads it.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`cross_sectional_dropped_design`](@ref)
  - [`cross_sectional_regression_design`](@ref)
  - [`attribution_dropped_observation`](@ref)
  - [`unseen_member_design`](@ref)
"""
@concrete struct ChangedDesign
    """
    `B`: The exposures of the design. An exposure history `assets × factors × observations`, or the exposures of one observation `assets × factors`.
    """
    B
    """
    `P`: The changes of the design. The `t => P_t` pairs of [`unseen_member_design`](@ref), or the change `P_t` of one observation, or `nothing` or `()` when there is none.
    """
    P
end
"""
    cross_sectional_dropped_design(B::Arr3Num, P, dc::Nothing) -> ChangedDesign
    cross_sectional_dropped_design(B::Arr3Num, P, dc::AbstractMatrix{Bool}) -> ChangedDesign

Return the design and the changes that a diagnostic of the factor returns reads, after the columns that the fit dropped.

Under [`DependentColumnDrop`](@ref) the fit of an observation solves the columns that its rank test keeps, and gives every other factor a return of zero by the rule. So its factor returns are ``\\mathbf{P}_{t} \\mathbf{S}_{t}`` times the coefficients of the kept columns, where ``\\mathbf{S}_{t}`` is the identity with a zero column at each dropped factor, and ``\\mathbf{P}_{t}`` is the change of an Unseen Member, or the identity. The verb zeroes the dropped columns of the design and composes the two changes. So a dropped factor has a variance of zero, as an Unseen Member has, because the rule states its return, and the kept factors read the inverse Gram matrix of the kept columns, which the fit solved. Without the mask the diagnostic reads the pseudo-inverse of the whole design, which states no value for any factor of the dependent group.

# Arguments

  - `B`: The design of the regression, `assets × factors × observations`, from [`cross_sectional_regression_data`](@ref).
  - `P`: The `t => P_t` pairs on the rows of `B`.
  - `dc`: The dropped-column mask `observations × factors` on the rows of `B`, or `nothing`.

# Returns

  - `dd::ChangedDesign`: The design with a zero column at each dropped factor, and the composed changes. `B` and `P` themselves when the mask drops nothing.

# Related

  - [`ChangedDesign`](@ref)
  - [`cross_sectional_regression_data`](@ref)
  - [`cross_sectional_dropped_change`](@ref)
  - [`cross_sectional_regression_t_stats`](@ref)
  - [`CrossSectionalRegression`](@ref)
"""
function cross_sectional_dropped_design(B::Arr3Num, P, ::Nothing)
    return ChangedDesign(B, P)
end
function cross_sectional_dropped_design(B::Arr3Num, P, dc::AbstractMatrix{Bool})
    if !any(dc)
        return ChangedDesign(B, P)
    end
    K = size(B, 2)
    # A decomposition leaves a `Rational` type, as a square root does.
    Tp = typeof(sqrt(one(real(eltype(B)))))
    Bd = copy(B)
    Pd = Pair{Int, Matrix{Tp}}[]
    for t in axes(B, 3)
        Pt = unseen_member_change_at(P, t)
        d = view(dc, t, :)
        if any(d)
            Bd[:, d, t] .= zero(eltype(Bd))
            push!(Pd, t => cross_sectional_dropped_change(Pt, d, 1:K, K, Tp))
        elseif !isnothing(Pt)
            push!(Pd, t => Pt)
        end
    end
    return ChangedDesign(Bd, Pd)
end
"""
    cross_sectional_dropped_change(Pt::Option{<:AbstractMatrix}, d::AbstractVector{Bool},
                      cols::AbstractVector{<:Integer}, K::Integer, ::Type{T})

Return the change of one observation, composed with the selection of the columns that its fit kept.

The selection ``\\mathbf{S}_{t}`` is the identity of order `K` with a zero column at `cols[d]`, and the answer is ``\\mathbf{P}_{t} \\mathbf{S}_{t}``, or ``\\mathbf{S}_{t}`` when the observation has no change. [`cross_sectional_dropped_design`](@ref) states the rule.

# Arguments

  - `Pt`: The change of the observation, `K × K`, or `nothing`.
  - `d`: The dropped-column mask of the observation, one entry per entry of `cols`.
  - `cols`: The position on the axis of the change of each column of the mask.
  - `K`: The order of the change.
  - `T`: Element type of the selection.

# Returns

  - `Q::Matrix`: The composed change, `K × K`.

# Related

  - [`cross_sectional_dropped_design`](@ref)
  - [`attribution_error_pass`](@ref)
"""
function cross_sectional_dropped_change(Pt::Option{<:AbstractMatrix},
                                        d::AbstractVector{Bool},
                                        cols::AbstractVector{<:Integer}, K::Integer,
                                        ::Type{T}) where {T}
    S = Matrix{T}(LinearAlgebra.I, K, K)
    for j in view(cols, d)
        S[j, j] = zero(T)
    end
    return isnothing(Pt) ? S : Pt * S
end

public reduce_factor_names, reduce_exposures, reduce_loadings, reduce_factor_returns,
       reduce_factor_mu, reduce_factor_covariance, dropped_factor_weights,
       expand_factor_returns, expand_factor_covariance, project_factor_coordinates,
       UnseenMemberDesignResult, unseen_member_design
