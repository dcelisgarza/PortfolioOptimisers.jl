"""
$(DocStringExtensions.TYPEDEF)

Solves an elastic net by cyclic coordinate descent, with an exact solve at the end of each sweep.

It serves every `theta` of [`ElasticNet`](@ref), and it is the default of its `alg` field. At `theta = 1`, [`LeastAngleRegression`](@ref) is exact, and it is the default of [`Lasso`](@ref).

When the columns are almost collinear, for example the levels of consecutive periods in [`KernelTrendPattern`](@ref), the coordinate sweeps converge slowly. Each sweep therefore ends with an exact solve on the sign pattern that it leaves, see [`elastic_net_polish`](@ref).

The sweeps must still find the sign pattern of the optimum. On the 4 × 5 window of the test fixture of [`KernelTrendPattern`](@ref) they find it after between 2000 and 5000 sweeps. There a cap of 1000 stops more than 0.5 from the optimum in one coefficient. When the sweeps stop at `tol` or at `max_iters` before that, the result is the last sweep. The fit then warns when the duality gap of that sweep is above the `gap_tol` of the target.

The norm of each column must be in the range that [`LeastAngleRegression`](@ref) states for the element type.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    CoordinateDescent(; max_iters::Integer = 10_000, tol::Real = 1e-10) -> CoordinateDescent

Keywords correspond to the struct's fields.

## Validation

  - `max_iters >= 1`. A `DomainError` is thrown otherwise.
  - `tol > 0`. A `DomainError` is thrown otherwise.

# Examples

```jldoctest
julia> CoordinateDescent()
CoordinateDescent
  max_iters ┼ Int64: 10000
        tol ┴ Float64: 1.0e-10
```

# Related

  - [`AbstractElasticNetAlgorithm`](@ref)
  - [`ElasticNet`](@ref)
  - [`LeastAngleRegression`](@ref)
  - [`elastic_net_solve`](@ref)
  - [`elastic_net_polish`](@ref)

# References

  - $(ref_dict[:friedman2010]) Equation (10).
"""
@concrete struct CoordinateDescent <: AbstractElasticNetAlgorithm
    """
    Maximum number of coordinate-descent sweeps. Each sweep ends with the exact solve on its sign pattern.
    """
    max_iters
    """
    Tolerance on the largest change of a coefficient over one sweep. The sweeps stop below it when no exact solve has given the optimum.
    """
    tol
    function CoordinateDescent(max_iters::Integer, tol::Real)
        @argcheck(max_iters >= 1, DomainError(max_iters, "max_iters must be at least 1"))
        @argcheck(tol > zero(tol), DomainError(tol, "tol must be positive"))
        return new{typeof(max_iters), typeof(tol)}(max_iters, tol)
    end
end
function CoordinateDescent(; max_iters::Integer = 10_000,
                           tol::Real = 1e-10)::CoordinateDescent
    return CoordinateDescent(max_iters, tol)
end
"""
    elastic_net_solve(alg::CoordinateDescent, prob::ElasticNetProblem, a::VecNum, ridge::VecNum) -> VecNum
    elastic_net_solve(alg::LeastAngleRegression, prob::ElasticNetProblem, a::VecNum, ridge::VecNum) -> VecNum

Return the coefficients of an [`ElasticNet`](@ref) at one strength.

[`CoordinateDescent`](@ref) sweeps the columns from the start point `prob.z`, with an exact solve at the end of each sweep. [`LeastAngleRegression`](@ref) follows the path of the coefficients from the largest strength down to the strength of `a`. The `# Interfaces` section of [`AbstractElasticNetAlgorithm`](@ref) states the method that an algorithm of the caller adds.

# Mathematical definition

[`LeastAngleRegression`](@ref) states its path. For [`CoordinateDescent`](@ref), the minimiser of the objective of [`ElasticNet`](@ref) over one coefficient, with the others fixed, is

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

A column that is zero on every row of nonzero weight has the denominator zero at ``\\vartheta = 1``. Its coefficient adds only a penalty to the objective, so zero is its best value, and the coefficient keeps the zero of the start point.

# Algorithm

The steps of [`CoordinateDescent`](@ref) are:

 1. Take `den`, the denominator of each coordinate update, and `cols`, the columns whose `den` is not zero.
 2. Sweep `cols` in order. For each column `k`, compute `rho`, the product of the column of `Q` with the residual without its own term. Apply the coordinate update, which gives `znew`. Update `r`, and record `delta`, the largest change of a coefficient in the sweep.
 3. Try the exact solve of [`elastic_net_polish`](@ref) on the sign pattern of `z`. When it gives the optimum, return it.
 4. Repeat steps 2 and 3 until `delta` is below `alg.tol` or `alg.max_iters` sweeps have run, and then return `z`.

The step of [`LeastAngleRegression`](@ref) is:

 1. Return the last coefficients of [`lasso_path`](@ref) from the largest strength down to the largest entry of `a`.

# Arguments

  - `alg`: The algorithm.
  - `prob`: The problem. [`CoordinateDescent`](@ref) changes `prob.z` and `prob.r`.
  - `a`: The threshold of each column.
  - `ridge`: The ridge term of each column. [`LeastAngleRegression`](@ref) does not read it, because it is zero at `theta = 1`.

# Returns

  - `z::VecNum`: The coefficients on the columns of `prob.P`.

# Related

  - [`AbstractElasticNetAlgorithm`](@ref)
  - [`ElasticNetProblem`](@ref)
  - [`CoordinateDescent`](@ref)
  - [`LeastAngleRegression`](@ref)
  - [`StatsAPI.fit(::ElasticNet, ::MatNum, ::VecNum)`](@ref)
  - [`elastic_net_polish`](@ref)
"""
function elastic_net_solve(alg::CoordinateDescent, prob::ElasticNetProblem, a::VecNum,
                           ridge::VecNum)
    (; P, Q, y, z, r, nrm2, penalised) = prob
    den = nrm2 .+ ridge
    # A column of zeros has no coordinate update at `theta = 1`, because its denominator is
    # zero. Its coefficient changes the penalty alone, so it keeps the zero of the start.
    cols = findall(!iszero, den)
    for _ in 1:(alg.max_iters)
        delta = zero(eltype(z))
        for k in cols
            rho = LinearAlgebra.dot(view(Q, :, k), r) + nrm2[k] * z[k]
            znew = sign(rho) * max(abs(rho) - a[k], zero(a[k])) / den[k]
            if znew != z[k]
                r .-= (znew - z[k]) .* view(P, :, k)
                delta = max(delta, abs(znew - z[k]))
                z[k] = znew
            end
        end
        zp = elastic_net_polish(P, Q, y, z, a, ridge, penalised)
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

A column that is constant is a multiple of the intercept column, and the equations of the two together are singular too. Rounding can leave a small pivot in place of the zero in each singular pattern. The solution then has very large coefficients that cancel in the fitted values. The last condition below refuses it.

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

The product of the equations with ``\\boldsymbol{z}_{\\mathcal{A}}`` gives a condition that each exact solution meets, because the squared norm of the fitted values is not negative:

```math
\\begin{align}
\\boldsymbol{z}_{\\mathcal{A}}^\\intercal \\mathbf{P}_{\\mathcal{A}}^\\intercal \\mathbf{V} \\boldsymbol{y} &= \\lVert \\mathbf{V}^{1/2} \\mathbf{P}_{\\mathcal{A}} \\boldsymbol{z}_{\\mathcal{A}} \\rVert_{2}^{2} + \\gamma \\sum_{k \\in \\mathcal{A} \\cap \\mathcal{K}} \\left( \\vartheta \\lvert z_k \\rvert + (1 - \\vartheta) z_k^2 \\right) \\geq \\gamma \\sum_{k \\in \\mathcal{A} \\cap \\mathcal{K}} \\left( \\vartheta \\lvert z_k \\rvert + (1 - \\vartheta) z_k^2 \\right)\\,.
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
 4. Compute `pnl`, the penalty side of the last condition. Take `qy`, the product of the active columns of `Q` with the response. When the product of `qy` with `zA` is below `pnl`, the matrix is singular but for rounding, and the function returns `nothing`.
 5. Write `zA` into `zp`, zero elsewhere, and compute `corr`, the product of each column of `Q` with the residual.
 6. When an inactive column has `abs(corr[k]) > a[k]`, return `nothing`. Otherwise return `zp`.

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
    qy = QA' * y
    zA = F \ (qy .- view(a, A) .* s)
    if any(j -> pen[A[j]] && zA[j] * s[j] <= zero(zA[j]), eachindex(zA))
        return nothing
    end
    # Rounding can leave a small pivot in a singular matrix, for example that of a constant
    # column beside the intercept column. The coefficients are then very large and cancel in the
    # fitted values, but not in the penalty, which exceeds what an exact solution can have.
    pnl = sum(j -> (a[A[j]] * s[j] + ridge[A[j]] * zA[j]) * zA[j], eachindex(zA))
    if LinearAlgebra.dot(qy, zA) < pnl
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
