"""
$(DocStringExtensions.TYPEDEF)

Solves a lasso exactly, along the path of its coefficients from the largest strength.

It is the lasso form of least angle regression of [efron2004](@citet). [osborne2000](@citet) follow the same path with a homotopy method. It serves [`ElasticNet`](@ref) at `theta = 1`, and it is the `alg` of a [`Lasso`](@ref) by default. The constructor of [`ElasticNet`](@ref) refuses it at any other `theta`, because the path is linear between two knots at `theta = 1` alone. [`CoordinateDescent`](@ref) serves every `theta`.

The algorithm has no iteration limit and no tolerance to set. It is exact but for rounding. [`strength_path`](@ref) returns the fit at each knot.

Rounding sets one limit, for two columns that are almost equal. Divide the norm of their difference by the norm of a column. When this ratio is near the square root of the rounding unit of the element type, the algorithm can take a wrong active set. That size is about `3e-4` for `Float32` and `1e-8` for `Float64`.

The coefficients of the two columns can then be large with opposite signs, on a narrow range of strengths. The duality gap of such a fit is large, and the fit warns. A wider element type gives the exact path. Within the rounding of a knot, a smaller error of the same kind starts at a larger ratio. It falls with the square of the ratio.

The range of the element type sets another limit. The slope of a coefficient divides by a squared norm. The squared norm of each column and its inverse must therefore be in that range. The norm is then between about `1e-154` and `1e154` for `Float64`, and between about `1e-19` and `1e19` for `Float32`. Outside these bounds the coefficients can be infinite, or zero, and the fit warns. [`CoordinateDescent`](@ref) has the same limit, and it can also raise an error of LAPACK.

`Float64` cures both limits for `Float32` data, and `BigFloat` cures them for `Float64` data. A fit over `BigFloat` needs a package that adds a generic singular value decomposition, such as GenericLinearAlgebra, which Clarabel loads.

A lasso can have more than one minimiser, for example when two columns are equal, or when the design has more columns than observations. The algorithm returns a minimiser whose active columns are linearly independent. It has at most one nonzero coefficient for each observation. Of a set of equal columns, the first one alone gets a coefficient. [tibshirani2013](@citet) takes the minimiser of the smallest ``L_2`` norm in this case, which splits the coefficient over the equal columns.

# Mathematical definition

Let ``c_k(\\gamma) = \\mathbf{P}_k^\\intercal \\mathbf{V} (\\boldsymbol{y} - \\mathbf{P} \\boldsymbol{z}(\\gamma))``. A point is a minimiser at the strength ``\\gamma`` when

```math
\\begin{align}
c_k(\\gamma) &= \\gamma \\operatorname{sign}(z_k(\\gamma))\\,,\\quad k \\in \\mathcal{K}\\,,\\ z_k(\\gamma) \\neq 0\\,,\\\\
\\lvert c_k(\\gamma) \\rvert &\\leq \\gamma\\,,\\quad k \\in \\mathcal{K}\\,,\\ z_k(\\gamma) = 0\\,,\\\\
c_k(\\gamma) &= 0\\,,\\quad k \\notin \\mathcal{K}\\,.
\\end{align}
```

While the active set ``\\mathcal{A}`` and its signs ``\\boldsymbol{s}`` do not move, the coefficients and ``\\boldsymbol{c}`` are linear in the strength,

```math
\\begin{align}
\\boldsymbol{z}_{\\mathcal{A}}(\\gamma) &= \\boldsymbol{\\alpha} - \\gamma \\boldsymbol{\\beta}\\,,\\quad \\boldsymbol{\\alpha} = \\mathbf{G}^{-1} \\mathbf{P}_{\\mathcal{A}}^\\intercal \\mathbf{V} \\boldsymbol{y}\\,,\\quad \\boldsymbol{\\beta} = \\mathbf{G}^{-1} \\boldsymbol{s}\\,,\\\\
\\boldsymbol{c}(\\gamma) &= \\boldsymbol{p} + \\gamma \\boldsymbol{q}\\,,\\quad \\boldsymbol{p} = \\mathbf{P}^\\intercal \\mathbf{V} (\\boldsymbol{y} - \\mathbf{P}_{\\mathcal{A}} \\boldsymbol{\\alpha})\\,,\\quad \\boldsymbol{q} = \\mathbf{P}^\\intercal \\mathbf{V} \\mathbf{P}_{\\mathcal{A}} \\boldsymbol{\\beta}\\,.
\\end{align}
```

A knot is a strength at which the active set moves. A coefficient falls to zero at ``\\gamma_k^{0}``, and a column joins with the sign ``\\sigma \\in \\{-1, 1\\}`` at ``\\gamma_k^{\\sigma}``,

```math
\\begin{align}
\\gamma_k^{0} &= \\frac{\\alpha_k}{\\beta_k}\\,,\\quad k \\in \\mathcal{A} \\cap \\mathcal{K}\\,,\\ s_k \\beta_k < 0\\,,\\\\
\\gamma_k^{\\sigma} &= \\frac{\\sigma p_k}{1 - \\sigma q_k}\\,,\\quad k \\in \\mathcal{K} \\setminus \\mathcal{A}\\,,\\ \\sigma q_k < 1\\,.
\\end{align}
```

When more than one column moves at a knot, the active set below the knot is the support of the direction

```math
\\begin{align}
\\boldsymbol{\\beta} &= \\underset{\\boldsymbol{d}}{\\arg\\min}\\ \\frac{1}{2} \\lVert \\mathbf{V}^{1/2} \\mathbf{P} \\boldsymbol{d} \\rVert_{2}^{2} - \\boldsymbol{s}^\\intercal \\boldsymbol{d}\\,,\\quad s_k d_k \\geq 0 \\text{ when } z_k = 0\\,,
\\end{align}
```

over the columns with ``\\lvert c_k \\rvert = \\gamma`` and the intercept column.

Where:

  - ``c_k``: Product of column ``k`` with the weighted residual.
  - ``\\mathcal{A}``: Active set, the columns with a nonzero coefficient and the intercept column.
  - ``\\mathbf{P}_{\\mathcal{A}}``, ``\\boldsymbol{z}_{\\mathcal{A}}``: Columns of the regressors and coefficients of the active set.
  - ``\\mathbf{G}``: Gram matrix of the active set, ``\\mathbf{P}_{\\mathcal{A}}^\\intercal \\mathbf{V} \\mathbf{P}_{\\mathcal{A}}``.
  - ``\\boldsymbol{s}``: Signs of the coefficients of the active set, zero for the intercept column.
  - ``\\boldsymbol{\\alpha}``, ``\\boldsymbol{\\beta}``: Value and slope of the coefficients of the active set.
  - ``\\boldsymbol{p}``, ``\\boldsymbol{q}``: Value and slope of ``\\boldsymbol{c}``.
  - ``\\boldsymbol{d}``: Change of the coefficients as the strength falls by one unit.
  - $(math_dict[:z_enet])
  - $(math_dict[:P_enet])
  - $(math_dict[:V_enet])
  - $(math_dict[:y_enet])
  - $(math_dict[:gamma_enet])
  - $(math_dict[:K_enet])

The next knot is the largest of these strengths below the present one. A column that depends on the active columns never joins. Let ``\\mathbf{P}_j = \\mathbf{P}_{\\mathcal{A}} \\boldsymbol{g}`` with ``c_j = \\gamma s_j``. Then ``c_j = \\boldsymbol{g}^\\intercal \\boldsymbol{c}_{\\mathcal{A}} = \\gamma \\boldsymbol{g}^\\intercal \\boldsymbol{s}``, which gives ``q_j = \\boldsymbol{g}^\\intercal \\boldsymbol{s} = s_j``. The condition ``s_j q_j < 1`` of a join is then false.

# Validation

  - Each observation weight is non-negative. The fit throws a `DomainError` otherwise.

# Examples

```jldoctest
julia> LeastAngleRegression()
LeastAngleRegression()
```

# Related

  - [`AbstractElasticNetAlgorithm`](@ref)
  - [`CoordinateDescent`](@ref)
  - [`Lasso`](@ref)
  - [`strength_path`](@ref)
  - [`elastic_net_solve`](@ref)
  - [`elastic_net_knots`](@ref)

# References

  - $(ref_dict[:osborne2000])
  - $(ref_dict[:efron2004]) Section 3.1, Equations (3.4) to (3.6), and the end of Section 5 for columns that move at one knot.
  - $(ref_dict[:tibshirani2013]) Section 3.1, Equations (15) to (20).
"""
struct LeastAngleRegression <: AbstractElasticNetAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Holds the factor of the active columns that the exact path of a lasso updates at each knot.

This type is an implementation detail and is not intended for direct use. [`lasso_path_factor`](@ref) makes it. [`lasso_path_add!`](@ref) appends a column to the active set, and [`lasso_path_drop!`](@ref) deletes one. Both write into the arrays of the factor. The product of `Q` and `R` is the active columns of `X`.

With `n` active columns, the first `n` columns of `Q` and `W` and the first `n` entries of `b` hold values. The leading block of order `n` of `R` holds values too.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`LeastAngleRegression`](@ref)
  - [`lasso_path`](@ref)
  - [`lasso_path_factor`](@ref)
"""
@concrete struct LassoPathFactor
    """
    The design with each row multiplied by the square root of its weight, `observations × columns`.
    """
    X
    """
    The residual of the start point with each entry multiplied by the square root of its weight.
    """
    y
    """
    The product of the transpose of `X` with `y`.
    """
    g
    """
    The norm of each column of `X`.
    """
    nrm
    """
    The orthonormal basis of the active columns.
    """
    Q
    """
    The upper triangular factor of the active columns.
    """
    R
    """
    The product of the transpose of `X` with `Q`.
    """
    W
    """
    The product of the transpose of `Q` with `y`.
    """
    b
    """
    The indices of the active columns, in the order of the columns of `Q`.
    """
    A
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the active set of a lasso path and the direction of its coefficients.

This type is an implementation detail and is not intended for direct use. [`lasso_path_state`](@ref) makes it, and [`lasso_path_join!`](@ref) and [`lasso_path_leave!`](@ref) change it.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`LassoPathFactor`](@ref)
  - [`lasso_path`](@ref)
"""
@concrete struct LassoPathState
    """
    The factor of the active columns.
    """
    fct
    """
    The sign of each column of the design, zero outside the active set and at the intercept column.
    """
    s
    """
    The direction of each active column, the change of its coefficient as the strength falls by one unit.
    """
    d
    """
    Whether each column of the design joined at the present knot, so that its coefficient is zero there.
    """
    pin
    """
    Whether each column of the design cannot join.
    """
    out
    """
    Whether each column can never join: the intercept column, which is active from the start, and a column whose weighted squared norm is zero.
    """
    never
    """
    The rounding tolerance of a relative quantity, the rounding unit of the element type times the number of columns.
    """
    tol
    """
    The rounding of the norm of the response, `tol` times that norm.
    """
    eta
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the lines that the coefficients and the correlations of a lasso follow below one knot.

This type is an implementation detail and is not intended for direct use. [`lasso_path_line`](@ref) makes it. [`LeastAngleRegression`](@ref) states the lines.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`LeastAngleRegression`](@ref)
  - [`lasso_path_line`](@ref)
  - [`lasso_path_event`](@ref)
"""
@concrete struct LassoPathLine
    """
    The coefficient of each active column at a strength of zero.
    """
    alpha
    """
    The change of the coefficient of each active column as the strength falls by one unit.
    """
    beta
    """
    The product of each column with the residual at a strength of zero.
    """
    p
    """
    The change of the product of each column with the residual as the strength rises by one unit.
    """
    q
    """
    The norm of the change of the fitted response as the strength falls by one unit.
    """
    nu
end
"""
    lasso_path_factor(prob::ElasticNetProblem, tol::Number) -> LassoPathFactor

Return the factor of the active columns of a lasso at its start point.

The intercept column is the only active column there. When the design has none, the active set is empty.

# Algorithm

 1. Multiply each row of the design by the square root of its weight, which gives `X`. Do the same to the residual of the start point, which gives `y`.
 2. Compute `g`, the product of the transpose of `X` with `y`, and allocate the arrays of the factor.
 3. Add the intercept column with [`lasso_path_add!`](@ref).

# Arguments

  - `prob`: The problem.
  - `tol`: The rounding tolerance of [`lasso_path`](@ref).

# Returns

  - `fct::LassoPathFactor`: The factor.

# Related

  - [`LassoPathFactor`](@ref)
  - [`lasso_path`](@ref)
"""
function lasso_path_factor(prob::ElasticNetProblem, tol::Number)
    (; P, v, penalised, nrm2, r) = prob
    T, K = size(P)
    X = isnothing(v) ? P : sqrt.(v) .* P
    y = isnothing(v) ? r : sqrt.(v) .* r
    Tf = eltype(r)
    n = min(T, K)
    fct = LassoPathFactor(X, y, transpose(X) * y, sqrt.(nrm2), zeros(Tf, T, n),
                          zeros(Tf, n, n), zeros(Tf, K, n), zeros(Tf, n), Int[])
    for k in findall(!, penalised)
        lasso_path_add!(fct, k, tol)
    end
    return fct
end
"""
    lasso_path_add!(fct::LassoPathFactor, j::Integer, tol::Number) -> Bool

Append a column to the active set of a lasso path, unless the column depends on the active columns.

# Algorithm

 1. Remove the projection onto the basis from column `j` two times, which gives `x` and the coefficients `h` of the projection. The second pass removes the rounding of the first.
 2. When the norm `rho` of `x` is at or below `16 tol` times the norm of the column, the column depends on the active columns. When the basis has no column left, each column does. Return `false` in both cases.
 3. Append `x / rho` to the basis, and `h` and `rho` to the triangular factor. Append the products of the new basis vector with the design and with the residual. Return `true`.

# Arguments

  - `fct`: The factor, which the function changes.
  - `j`: The index of the column.
  - `tol`: The rounding tolerance of [`lasso_path`](@ref).

# Returns

  - `flag::Bool`: Whether the column joined the active set.

# Related

  - [`LassoPathFactor`](@ref)
  - [`lasso_path_drop!`](@ref)
"""
function lasso_path_add!(fct::LassoPathFactor, j::Integer, tol::Number)::Bool
    (; X, y, nrm, Q, R, W, b, A) = fct
    n = length(A) + 1
    Qa = view(Q, :, 1:(n - 1))
    h = W[j, 1:(n - 1)]
    x = view(X, :, j) - Qa * h
    h2 = transpose(Qa) * x
    x .-= Qa * h2
    rho = LinearAlgebra.norm(x)
    if n > size(Q, 2) || rho <= 16 * tol * nrm[j]
        return false
    end
    x ./= rho
    copyto!(view(Q, :, n), x)
    R[1:(n - 1), n] .= h .+ h2
    R[n, n] = rho
    LinearAlgebra.mul!(view(W, :, n), transpose(X), x)
    b[n] = LinearAlgebra.dot(x, y)
    push!(A, j)
    return true
end
"""
    lasso_path_drop!(fct::LassoPathFactor, k::Integer) -> Nothing

Delete a column from the active set of a lasso path.

# Algorithm

 1. Move each column of the triangular factor after column `k` one place to the left. The factor then has one nonzero entry below the diagonal in each moved column.
 2. Remove each such entry with a Givens rotation of two rows, and rotate the basis and its two products by the same rotation.
 3. Delete entry `k` from the indices of the active columns.

# Arguments

  - `fct`: The factor, which the function changes.
  - `k`: The position of the column in the active set.

# Returns

  - `nothing`.

# Related

  - [`LassoPathFactor`](@ref)
  - [`lasso_path_add!`](@ref)
"""
function lasso_path_drop!(fct::LassoPathFactor, k::Integer)::Nothing
    (; Q, R, W, b, A) = fct
    n = length(A)
    for i in k:(n - 1)
        view(R, :, i) .= view(R, :, i + 1)
    end
    for i in k:(n - 1)
        G, rho = LinearAlgebra.givens(R[i, i], R[i + 1, i], i, i + 1)
        LinearAlgebra.lmul!(G, view(R, :, i:(n - 1)))
        LinearAlgebra.lmul!(G, b)
        LinearAlgebra.rmul!(Q, G')
        LinearAlgebra.rmul!(W, G')
        # The rotation leaves the rounding of a zero below the diagonal.
        R[i, i] = rho
        R[i + 1, i] = zero(rho)
    end
    deleteat!(A, k)
    return nothing
end
"""
    lasso_path_state(prob::ElasticNetProblem) -> LassoPathState

Return the state of a lasso path at its start point.

# Algorithm

 1. Compute `tol` from the number of columns, and take the factor `fct` of the start point with [`lasso_path_factor`](@ref).
 2. Set each sign to zero, and the direction of the intercept column to zero. The intercept column cannot join, because it is active from the start. A column whose weighted squared norm is zero keeps a coefficient of zero, as it does with [`CoordinateDescent`](@ref). The square of a column near `1e-162` rounds to zero in `Float64`.
 3. Compute `eta` from the norm of the residual of the start point.

# Arguments

  - `prob`: The problem.

# Returns

  - `st::LassoPathState`: The state.

# Related

  - [`LassoPathState`](@ref)
  - [`lasso_path`](@ref)
"""
function lasso_path_state(prob::ElasticNetProblem)
    (; penalised, nrm2, z) = prob
    tol = length(z) * eps(eltype(z))
    fct = lasso_path_factor(prob, tol)
    never = .!penalised .| iszero.(nrm2)
    return LassoPathState(fct, zero(z), zeros(eltype(z), length(fct.A)),
                          fill(false, length(z)), copy(never), never, tol,
                          tol * LinearAlgebra.norm(fct.y))
end
"""
    lasso_path_join!(st::LassoPathState, j::Integer, sj::Number) -> Bool

Add a column to the active set of a lasso path with a coefficient of zero.

# Algorithm

 1. Append the column to the factor with [`lasso_path_add!`](@ref).
 2. When the column joined, record its sign, give it a direction of zero, and mark it in `pin`.
 3. When it depends on the active columns, mark it in `out`. It then stays out until a column leaves.

# Arguments

  - `st`: The state, which the function changes.
  - `j`: The index of the column.
  - `sj`: The sign of its coefficient below the knot.

# Returns

  - `flag::Bool`: Whether the column joined the active set.

# Related

  - [`LassoPathState`](@ref)
  - [`lasso_path_leave!`](@ref)
"""
function lasso_path_join!(st::LassoPathState, j::Integer, sj::Number)::Bool
    (; fct, s, d, pin, out, tol) = st
    flag = lasso_path_add!(fct, j, tol)
    if flag
        pin[j] = true
        s[j] = sj
        push!(d, zero(eltype(d)))
    else
        out[j] = true
    end
    return flag
end
"""
    lasso_path_leave!(st::LassoPathState, k::Integer) -> Nothing

Remove a column from the active set of a lasso path.

# Algorithm

 1. Set the sign of the column to zero, and delete the column from the factor with [`lasso_path_drop!`](@ref) and from the direction.
 2. Let each column join again but those of `never`. A column that depended on the active columns can now be independent of them.

# Arguments

  - `st`: The state, which the function changes.
  - `k`: The position of the column in the active set.

# Returns

  - `nothing`.

# Related

  - [`LassoPathState`](@ref)
  - [`lasso_path_join!`](@ref)
"""
function lasso_path_leave!(st::LassoPathState, k::Integer)::Nothing
    (; fct, s, d, out, never) = st
    s[fct.A[k]] = zero(eltype(s))
    lasso_path_drop!(fct, k)
    deleteat!(d, k)
    out .= never
    return nothing
end
"""
    lasso_path_move!(st::LassoPathState, j::Integer, sj::Number) -> Bool

Move a column into or out of the active set of a lasso path.

# Algorithm

 1. When `j` is in the active set, remove it with [`lasso_path_leave!`](@ref).
 2. Otherwise add it with [`lasso_path_join!`](@ref) and the sign `sj`.

# Arguments

  - `st`: The state, which the function changes.
  - `j`: The index of the column.
  - `sj`: The sign of its coefficient below the knot, zero when the column leaves.

# Returns

  - `flag::Bool`: Whether the active set moved. It does not when the column depends on the active columns.

# Related

  - [`lasso_path`](@ref)
  - [`lasso_path_join!`](@ref)
  - [`lasso_path_leave!`](@ref)
"""
function lasso_path_move!(st::LassoPathState, j::Integer, sj::Number)::Bool
    k = findfirst(==(j), st.fct.A)
    if isnothing(k)
        return lasso_path_join!(st, j, sj)
    end
    lasso_path_leave!(st, k)
    return true
end
"""
    lasso_path_line(st::LassoPathState) -> LassoPathLine

Return the lines that a lasso follows while its active set and its signs do not move.

[`LeastAngleRegression`](@ref) states the lines.

# Algorithm

 1. Solve the transpose of the triangular factor for the signs of the active columns. The solution `u` is the slope of the fitted response in the basis.
 2. Solve the triangular factor for `b` and for `u`, which gives the value `alpha` and the slope `beta` of the coefficients.
 3. Compute the value `p` and the slope `q` of the correlations from the products of the basis with the design.

# Arguments

  - `st`: The state of the path.

# Returns

  - `line::LassoPathLine`: The lines.

# Related

  - [`LassoPathLine`](@ref)
  - [`lasso_path_event`](@ref)
"""
function lasso_path_line(st::LassoPathState)
    (; g, R, W, b, A) = st.fct
    a = eachindex(A)
    U = LinearAlgebra.UpperTriangular(view(R, a, a))
    Wa = view(W, :, a)
    ba = view(b, a)
    u = transpose(U) \ st.s[A]
    return LassoPathLine(U \ ba, U \ u, g - Wa * ba, Wa * u, LinearAlgebra.norm(u))
end
"""
    lasso_path_turn!(st::LassoPathState, line::LassoPathLine, lam::Number) -> Integer

Move the direction of a lasso path toward the slope of its new line, and return the active column that stops the move.

A column whose coefficient is zero at the knot cannot move against its sign.

# Algorithm

 1. For each column that `pin` marks, compute the coefficient at the strength `lam` from its line. Clear the mark when the coefficient adds more than `eta` to the fitted response along its sign. Rounding makes such a coefficient when the column replaces an active column that is almost equal to it.
 2. For each column that keeps its mark and that moves against its sign, compute the share of the move at which its direction is zero. Take the smallest share `t` and its column `k`. Without such a column, `t` is one and `k` is zero.
 3. Move the direction by the share `t` of its distance to the slope.

# Arguments

  - `st`: The state of the path. The function changes its marks `pin` and its direction `d`.
  - `line`: The lines of the path, whose slope is the direction without the limits of the signs.
  - `lam`: The strength of the knot.

# Returns

  - `k::Integer`: The position of the column in the active set, or zero when no column stops the move.

# Related

  - [`LeastAngleRegression`](@ref)
  - [`lasso_path`](@ref)
"""
function lasso_path_turn!(st::LassoPathState, line::LassoPathLine, lam::Number)
    (; fct, s, d, pin, eta) = st
    (; alpha, beta) = line
    k = 0
    t = one(eltype(beta))
    for (i, j) in enumerate(fct.A)
        if pin[j]
            pin[j] = s[j] * (alpha[i] - lam * beta[i]) * fct.nrm[j] <= eta
            if pin[j] && s[j] * beta[i] < zero(t) && d[i] / (d[i] - beta[i]) < t
                k, t = i, d[i] / (d[i] - beta[i])
            end
        end
    end
    d .+= t .* (beta .- d)
    return k
end
"""
    lasso_path_event(st::LassoPathState, line::LassoPathLine) -> Tuple

Return the largest strength at which the active set of a lasso moves, with the column that moves and its new sign.

[`LeastAngleRegression`](@ref) states the strength at which a coefficient falls to zero, and the strength at which a column joins.

# Algorithm

 1. For each active column whose coefficient falls toward zero with the strength, compute the strength at which it is zero.
 2. For each other column and each sign, compute the strength at which the column joins. Skip a sign whose denominator is at or below its rounding, because the column then never leaves the bound.
 3. In both steps, skip a column whose value at a strength of zero is at or below its rounding, because its strength is then zero. A column joins before an event that came first only when its strength is above that one by more than its rounding. The first of two equal columns thus joins.
 4. Return the largest strength, its sign and its column. The sign is zero when the coefficient falls to zero.

# Arguments

  - `st`: The state of the path.
  - `line`: The lines of the path.

# Returns

  - `(h, sj, j)::Tuple`: The strength, the sign of the coefficient below it, and the index of the column. All are zero when the active set does not move at a positive strength.

# Related

  - [`lasso_path_line`](@ref)
  - [`lasso_path`](@ref)
"""
function lasso_path_event(st::LassoPathState, line::LassoPathLine)
    (; fct, s, out, tol, eta) = st
    (; alpha, beta, p, q, nu) = line
    h = sj = zero(eltype(p))
    j = 0
    for (i, k) in enumerate(fct.A)
        if s[k] * beta[i] < zero(h) &&
           abs(alpha[i]) * fct.nrm[k] > eta &&
           alpha[i] / beta[i] > h
            h, sj, j = alpha[i] / beta[i], zero(h), k
        end
    end
    for k in findall(iszero, s), sgn in (1, -1)
        den = one(h) - sgn * q[k]
        if !out[k] &&
           den > tol * (one(h) + fct.nrm[k] * nu) &&
           sgn * p[k] > h * den + eta * fct.nrm[k]
            h, sj, j = sgn * p[k] / den, oftype(h, sgn), k
        end
    end
    return h, sj, j
end
"""
    lasso_path_coefficients(st::LassoPathState, line::LassoPathLine, z0::VecNum, lam::Number) -> VecNum

Return the coefficients of a lasso at one strength of a segment of its path.

# Algorithm

 1. Compute the coefficient `x` of each active column at the strength `lam` from its line, and add it to the coefficient of the start point.
 2. Put zero in place of a penalised coefficient that adds at most `eta` to the fitted response. Do the same when the coefficient is at or below the rounding of its value `alpha` at a strength of zero. A coefficient that falls to zero at the strength has rounding of that size on either side of zero. When two columns are almost equal, `alpha` can be far above the coefficients of the path.

# Arguments

  - `st`: The state of the path.
  - `line`: The lines of the path.
  - `z0`: The coefficients of the start point, zero at each penalised column.
  - `lam`: The strength.

# Returns

  - `z::VecNum`: The coefficients on the columns of the design.

# Related

  - [`lasso_path_line`](@ref)
  - [`lasso_path`](@ref)
"""
function lasso_path_coefficients(st::LassoPathState, line::LassoPathLine, z0::VecNum,
                                 lam::Number)
    (; fct, tol, eta) = st
    (; alpha, beta) = line
    z = copy(z0)
    for (i, k) in enumerate(fct.A)
        x = alpha[i] - lam * beta[i]
        if !iszero(z0[k]) || abs(x) > max(eta / fct.nrm[k], tol * abs(alpha[i]))
            z[k] += x
        end
    end
    return z
end
"""
    lasso_path(prob::ElasticNetProblem, a::Number) -> Tuple

Return the knots of a lasso from its largest strength down to the strength `a`, and the coefficients at each knot.

[`LeastAngleRegression`](@ref) states the path. The function takes the least of the strengths that it returns to be `a`, whether the active set moves there or not. Each knot is the root of a line on the active set of its segment, so no rounding adds up along the path.

Two knots are one knot in the result when they are closer than the rounding of the correlation of the column that moves.

A response or a design with a `NaN` has no path, so each coefficient is `NaN`, as it is with [`CoordinateDescent`](@ref).

# Algorithm

 1. Take the state `st` of the start point with [`lasso_path_state`](@ref). When a product of a column with the response is not finite, return `NaN` for each coefficient at the strength `a`.
 2. Compute the lines of the active set with [`lasso_path_line`](@ref).
 3. Move the direction with [`lasso_path_turn!`](@ref). When a column stops the move, delete it from the active set with [`lasso_path_leave!`](@ref), and go to step 2.
 4. Take the next strength `h`, the column `j` that moves there and its new sign `sj` with [`lasso_path_event`](@ref). When `h` is not above `a`, record `a` with its coefficients from [`lasso_path_coefficients`](@ref), and return the knots.
 5. Compute the coefficients at `h`. When `h` is below the strength of the last move, clear the marks `pin`, because no coefficient of an active column is then zero. When more than one column moves at a knot, the strength does not fall between their events.
 6. Move the column `j` into or out of the active set with [`lasso_path_move!`](@ref). When the active set does not move, because the column depends on the active columns, `h` is not a knot, so go to step 2.
 7. When the strength fell in step 5, record `h` with its coefficients. Go to step 2.

# Arguments

  - `prob`: The problem.
  - `a`: The smallest strength of the path, zero for the whole path.

# Returns

  - `(gammas, Z)::Tuple`: The strengths in decreasing order, and a vector with the coefficients at each strength.

# Related

  - [`LeastAngleRegression`](@ref)
  - [`elastic_net_solve`](@ref)
  - [`elastic_net_knots`](@ref)
"""
function lasso_path(prob::ElasticNetProblem, a::Number)
    z = prob.z
    st = lasso_path_state(prob)
    (; fct, pin, eta) = st
    lam = typemax(eltype(z))
    gammas, Z = eltype(z)[], typeof(z)[]
    if !all(isfinite, fct.g)
        return push!(gammas, a), push!(Z, fill(convert(eltype(z), NaN), length(z)))
    end
    while true
        line = lasso_path_line(st)
        k = lasso_path_turn!(st, line, lam)
        if !iszero(k)
            lasso_path_leave!(st, k)
            continue
        end
        h, sj, j = lasso_path_event(st, line)
        if h <= a
            push!(gammas, a)
            push!(Z, lasso_path_coefficients(st, line, z, last(gammas)))
            return gammas, Z
        end
        zh = lasso_path_coefficients(st, line, z, h)
        if h < lam
            fill!(pin, false)
        end
        if !lasso_path_move!(st, j, sj)
            continue
        end
        if h < lam && (isempty(gammas) || last(gammas) - h > eta * fct.nrm[j])
            push!(gammas, h)
            push!(Z, zh)
        end
        lam = min(lam, h)
    end
end
function elastic_net_solve(::LeastAngleRegression, prob::ElasticNetProblem, a::VecNum,
                           ::VecNum)
    # A strength above the range of the element type is infinite in it, and `Inf * 0` is `NaN`.
    return last(lasso_path(prob, min(maximum(a), floatmax(eltype(prob.z))))[2])
end

export LeastAngleRegression
