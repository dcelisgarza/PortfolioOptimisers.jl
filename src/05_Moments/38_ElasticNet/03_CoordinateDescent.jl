"""
$(DocStringExtensions.TYPEDEF)

Solves an elastic net by cyclic coordinate descent, with an exact solve at the end of each sweep.

It serves every `theta` of [`ElasticNet`](@ref), and it is the default of its `alg` field.

When the columns are almost collinear, for example the levels of consecutive periods in [`KernelTrendPattern`](@ref), the coordinate sweeps converge slowly. Each sweep therefore ends with an exact solve on the sign pattern that it leaves, see [`elastic_net_polish`](@ref).

The sweeps must still find the sign pattern of the optimum. On the 4 × 5 window of the test fixture of [`KernelTrendPattern`](@ref) they find it after between 2000 and 5000 sweeps. There a cap of 1000 stops more than 0.5 from the optimum in one coefficient. When the sweeps stop at `tol` or at `iters` before that, the result is the last sweep. The fit then warns when the duality gap of that sweep is above the `gtol` of the target.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    CoordinateDescent(; iters::Integer = 10_000, tol::Real = 1e-10) -> CoordinateDescent

Keywords correspond to the struct's fields.

## Validation

  - `iters >= 1`. A `DomainError` is thrown otherwise.
  - `tol > 0`. A `DomainError` is thrown otherwise.

# Examples

```jldoctest
julia> CoordinateDescent()
CoordinateDescent
  iters ┼ Int64: 10000
    tol ┴ Float64: 1.0e-10
```

# Related

  - [`AbstractElasticNetAlgorithm`](@ref)
  - [`ElasticNet`](@ref)
  - [`elastic_net_solve`](@ref)
  - [`elastic_net_polish`](@ref)

# References

  - $(ref_dict[:friedman2010]) Equation (10).
"""
@concrete struct CoordinateDescent <: AbstractElasticNetAlgorithm
    """
    Maximum number of coordinate-descent sweeps. Each sweep ends with the exact solve on its sign pattern.
    """
    iters
    """
    Tolerance on the largest change of a coefficient over one sweep. The sweeps stop below it when no exact solve has given the optimum.
    """
    tol
    function CoordinateDescent(iters::Integer, tol::Real)
        @argcheck(iters >= 1, DomainError(iters, "iters must be at least 1"))
        @argcheck(tol > zero(tol), DomainError(tol, "tol must be positive"))
        return new{typeof(iters), typeof(tol)}(iters, tol)
    end
end
function CoordinateDescent(; iters::Integer = 10_000, tol::Real = 1e-10)::CoordinateDescent
    return CoordinateDescent(iters, tol)
end
"""
    elastic_net_solve(alg::CoordinateDescent, P::MatNum, Q::MatNum, y::VecNum, z::VecNum,
                      r::VecNum, nrm2::VecNum, a::VecNum, ridge::VecNum,
                      pen::AbstractVector{Bool}) -> VecNum

Return the coefficients of an [`ElasticNet`](@ref) at one strength, from the start point `z`.

[`CoordinateDescent`](@ref) sweeps the columns, with an exact solve at the end of each sweep. The `# Interfaces` section of [`AbstractElasticNetAlgorithm`](@ref) states the method that an algorithm of the caller adds.

# Mathematical definition

The minimiser of the objective of [`ElasticNet`](@ref) over one coefficient, with the others fixed, is

```math
\\begin{align}
z_k &= \\frac{S\\left(\\mathbf{P}_k^\\intercal \\mathbf{V} \\boldsymbol{r}_k,\\ a_k\\right)}{\\mathbf{P}_k^\\intercal \\mathbf{V} \\mathbf{P}_k + d_k}\\,,\\quad S(v, a) = \\operatorname{sign}(v) \\max(\\lvert v \\rvert - a, 0)\\,,\\\\
a_k &= \\gamma \\vartheta\\, \\mathbb{1}[k \\in \\mathcal{K}]\\,,\\quad d_k = \\gamma (1 - \\vartheta)\\, \\mathbb{1}[k \\in \\mathcal{K}]\\,.
\\end{align}
```

Where:

  - $(math_dict[:z_enet])
  - $(math_dict[:P_enet])
  - $(math_dict[:V_enet])
  - ``\\boldsymbol{r}_k``: Residual of the response ``\\boldsymbol{y}`` without the term of column ``k``.
  - ``S``: Soft threshold.
  - ``a_k``, ``d_k``: Threshold and ridge term of column ``k``, both zero at the intercept column.
  - $(math_dict[:gamma_enet])
  - $(math_dict[:theta_enet])
  - $(math_dict[:K_enet])

At the intercept column the update is the least-squares coefficient of that column on the residual.

# Algorithm

 1. Take `den`, the denominator of each coordinate update.
 2. Sweep the columns in order. For each column `k`, compute `rho`, the product of the column of `Q` with the residual without its own term. Apply the coordinate update, which gives `znew`. Update `r`, and record `delta`, the largest change of a coefficient in the sweep.
 3. Try the exact solve of [`elastic_net_polish`](@ref) on the sign pattern of `z`. When it gives the optimum, return it.
 4. Repeat steps 2 and 3 until `delta` is below `alg.tol` or `alg.iters` sweeps have run, and then return `z`.

# Arguments

  - `alg`: The algorithm, which gives `iters` and `tol`.
  - `P`: The standardised design, `observations × columns`.
  - `Q`: The weighted design, ``\\mathbf{V} \\mathbf{P}``.
  - `y`: The response.
  - `z`: The coefficients of the start point. The function changes them.
  - `r`: The residual of the start point. The function changes it.
  - `nrm2`: The weighted squared norm of each column.
  - `a`: The threshold of each column.
  - `ridge`: The ridge term of each column.
  - `pen`: Whether each column is penalised.

# Returns

  - `z::VecNum`: The coefficients on the columns of `P`.

# Related

  - [`AbstractElasticNetAlgorithm`](@ref)
  - [`CoordinateDescent`](@ref)
  - [`StatsAPI.fit(::ElasticNet, ::MatNum, ::VecNum)`](@ref)
  - [`elastic_net_polish`](@ref)
"""
function elastic_net_solve(alg::CoordinateDescent, P::MatNum, Q::MatNum, y::VecNum,
                           z::VecNum, r::VecNum, nrm2::VecNum, a::VecNum, ridge::VecNum,
                           pen::AbstractVector{Bool})
    den = nrm2 .+ ridge
    for _ in 1:(alg.iters)
        delta = zero(eltype(z))
        for k in eachindex(z)
            rho = LinearAlgebra.dot(view(Q, :, k), r) + nrm2[k] * z[k]
            znew = sign(rho) * max(abs(rho) - a[k], zero(a[k])) / den[k]
            if znew != z[k]
                r .-= (znew - z[k]) .* view(P, :, k)
                delta = max(delta, abs(znew - z[k]))
                z[k] = znew
            end
        end
        zp = elastic_net_polish(P, Q, y, z, a, ridge, pen)
        if !isnothing(zp)
            return zp
        end
        delta < alg.tol && break
    end
    return z
end
"""
    elastic_net_polish(P::MatNum, Q::MatNum, y::VecNum, z::VecNum, a::VecNum,
                       ridge::VecNum, pen::AbstractVector{Bool}) -> Option{VecNum}

Returns the exact elastic-net optimum on the sign pattern of `z` when that pattern is the pattern of the optimum, and `nothing` otherwise.

A point that meets the optimality conditions below minimises the objective of [`ElasticNet`](@ref), because the objective is convex. For `theta < 1` the objective is strictly convex in the penalised coefficients, and the point is its only minimiser. At `theta = 1` the objective is the lasso, and it can have more than one minimiser. Then the equations of the active columns are singular when the pattern holds more columns than there are observations. The function returns `nothing` for such a pattern. The intercept column is always active, and its sign is free.

# Mathematical definition

With ``\\mathcal{A}`` the active columns, the optimum on the sign pattern ``\\boldsymbol{s}`` solves

```math
\\begin{align}
\\left(\\mathbf{P}_{\\mathcal{A}}^\\intercal \\mathbf{V} \\mathbf{P}_{\\mathcal{A}} + \\gamma (1 - \\vartheta) \\mathbf{D}_{\\mathcal{A}}\\right) \\boldsymbol{z}_{\\mathcal{A}} &= \\mathbf{P}_{\\mathcal{A}}^\\intercal \\mathbf{V} \\boldsymbol{y} - \\gamma \\vartheta\\, \\boldsymbol{s}\\,,
\\end{align}
```

and it is the optimum of the objective when

```math
\\begin{align}
\\operatorname{sign}(z_k) &= s_k\\,,\\quad k \\in \\mathcal{A} \\cap \\mathcal{K}\\,,\\\\
\\lvert \\mathbf{P}_k^\\intercal \\mathbf{V} (\\boldsymbol{y} - \\mathbf{P}_{\\mathcal{A}} \\boldsymbol{z}_{\\mathcal{A}}) \\rvert &\\leq \\gamma \\vartheta\\,,\\quad k \\notin \\mathcal{A}\\,.
\\end{align}
```

Where:

  - ``\\mathcal{A}``: Active set, the columns whose coefficient in ``\\boldsymbol{z}`` is nonzero, and the intercept column.
  - ``\\mathbf{P}_{\\mathcal{A}}``, ``\\boldsymbol{z}_{\\mathcal{A}}``: Columns of the regressors and coefficients of the active set.
  - ``\\mathbf{D}_{\\mathcal{A}}``: Diagonal matrix with one for each penalised column of the active set and zero for the intercept column.
  - ``\\boldsymbol{s}``: Signs of the coefficients of the active set in ``\\boldsymbol{z}``, zero for the intercept column.
  - $(math_dict[:z_enet])
  - $(math_dict[:P_enet])
  - $(math_dict[:V_enet])
  - $(math_dict[:y_enet])
  - $(math_dict[:gamma_enet])
  - $(math_dict[:theta_enet])
  - $(math_dict[:K_enet])

# Algorithm

 1. Find `active`, the nonzero coefficients of `z` and the column that `pen` does not penalise, and their indices `A`. When `A` is empty, return `nothing`.
 2. Take `s`, the signs of the coefficients of `A`, zero at the intercept column. Factorise the matrix of the equations of the active columns, which gives `F`. When the matrix is singular, return `nothing`.
 3. Solve the equations with `F`, which gives `zA`. When a penalised coefficient of `zA` does not keep its sign in `s`, return `nothing`.
 4. Write `zA` into `zp`, zero elsewhere, and compute `corr`, the product of each column of `Q` with the residual.
 5. When an inactive column has `abs(corr[k]) > a[k]`, return `nothing`. Otherwise return `zp`.

# Arguments

  - `P`: The standardised design, `observations × columns`.
  - `Q`: The weighted design, ``\\mathbf{V} \\mathbf{P}``.
  - `y`: The response.
  - `z`: The coefficients whose sign pattern the function tries.
  - `a`: The threshold of each column, ``\\gamma \\vartheta`` or zero at the intercept column.
  - `ridge`: The ridge term of each column, ``\\gamma (1 - \\vartheta)`` or zero at the intercept column.
  - `pen`: Whether each column is penalised.

# Returns

  - `z'::Option{VecNum}`: The optimum, or `nothing`.

# Related

  - [`elastic_net_solve`](@ref)
  - [`ElasticNet`](@ref)
"""
function elastic_net_polish(P::MatNum, Q::MatNum, y::VecNum, z::VecNum, a::VecNum,
                            ridge::VecNum, pen::AbstractVector{Bool})
    active = [!iszero(z[k]) || !pen[k] for k in eachindex(z)]
    A = findall(active)
    if isempty(A)
        return nothing
    end
    PA = view(P, :, A)
    QA = view(Q, :, A)
    s = sign.(view(z, A)) .* view(pen, A)
    # At `theta = 1` the matrix is singular when the pattern holds more columns than
    # observations, and the pattern is then refused rather than solved.
    F = LinearAlgebra.lu(QA' * PA + LinearAlgebra.Diagonal(view(ridge, A)); check = false)
    if !LinearAlgebra.issuccess(F)
        return nothing
    end
    zA = F \ (QA' * y .- view(a, A) .* s)
    if any(j -> pen[A[j]] && zA[j] * s[j] <= zero(zA[j]), eachindex(zA))
        return nothing
    end
    zp = zero(z)
    zp[A] .= zA
    corr = Q' * (y .- P * zp)
    for k in eachindex(zp)
        if !active[k] && abs(corr[k]) > a[k]
            return nothing
        end
    end
    return zp
end

export CoordinateDescent
public elastic_net_solve
