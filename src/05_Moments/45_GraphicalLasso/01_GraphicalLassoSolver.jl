"""
$(DocStringExtensions.TYPEDEF)

Holds the solution of a graphical lasso at one strength.

[`graphical_lasso_solve`](@ref) builds it, and reads the solution at another strength as its start.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`graphical_lasso_solve`](@ref)
  - [`graphical_lasso_start`](@ref)
  - [`GraphicalLassoResult`](@ref)
"""
@concrete struct GraphicalLassoFit <: AbstractResult
    """
    The covariance matrix of the scaled assets.
    """
    W
    """
    The precision matrix of the scaled assets.
    """
    Th
    """
    The coefficients of the lasso of each column, one column for each asset, with a zero diagonal.
    """
    B
    """
    The strength of the penalty.
    """
    gamma
    """
    The duality gap of the solution.
    """
    gap
    """
    The largest duality gap that raises no warning.
    """
    lim
end
"""
    graphical_lasso_column!(alg::CoordinateDescent, W::MatNum, B::MatNum, S::MatNum,
                            g::Number, j::Integer, u::VecNum) -> Nothing

Update column `j` of the covariance matrix `W` of a graphical lasso, with the other columns held.

The column is the solution of a problem on a box. [friedman2008](@citet) solve its dual, a lasso on the block of `W` without row and column `j`. [`CoordinateDescent`](@ref) solves that lasso here, on the matrix of its products and not on a design.

# Mathematical definition

```math
\\begin{align}
\\hat{\\boldsymbol{\\beta}} &= \\underset{\\boldsymbol{\\beta}}{\\arg\\min}\\, \\frac{1}{2} \\boldsymbol{\\beta}^\\intercal \\mathbf{W}_{-j} \\boldsymbol{\\beta} - \\boldsymbol{s}_{j}^\\intercal \\boldsymbol{\\beta} + \\gamma \\lVert \\boldsymbol{\\beta} \\rVert_{1}\\,,\\\\
\\beta_{k} &= \\frac{\\operatorname{sign}(r_{k}) \\max(\\lvert r_{k} \\rvert - \\gamma, 0)}{W_{k k}}\\,,\\quad r_{k} = S_{k j} - \\sum_{l \\neq k, j} W_{k l} \\beta_{l}\\,,\\\\
w_{k} &= \\begin{cases} S_{k j} - \\gamma \\operatorname{sign}(\\hat{\\beta}_{k}) & \\hat{\\beta}_{k} \\neq 0\\,,\\\\ (\\mathbf{W}_{-j} \\hat{\\boldsymbol{\\beta}})_{k} & \\hat{\\beta}_{k} = 0\\,. \\end{cases}
\\end{align}
```

Where:

  - ``\\mathbf{W}_{-j}``: The matrix ``\\mathbf{W}`` without row and column ``j``.
  - ``\\boldsymbol{s}_{j}``: Column ``j`` of ``\\mathbf{S}`` without its entry ``j``.
  - ``\\boldsymbol{\\beta}``: Coefficients of the lasso, one for each other asset. The entries of column ``j`` of the precision matrix are ``-\\hat{\\beta}_{k} \\Theta_{j j}``.
  - ``r_{k}``: Partial residual of the update of one coefficient.
  - ``w_{k}``: New entry ``W_{k j}`` of the column.
  - $(math_dict[:S_glasso])
  - $(math_dict[:gamma_glasso])

# Algorithm

 1. Compute the product `u` of `W` and column `j` of `B`, the coefficients of the last pass. Entry `j` of the column is zero, so the product reads no entry of row `j`.
 2. Sweep the coefficients. Apply the coordinate update to each one, and add the change to `u`. Record in `moved` whether a coefficient changed its sign, zero included.
 3. Multiply the change of each coefficient by the deviation of its asset. Stop when the largest one is at most the tolerance times the deviation of asset `j`. The tolerance is `alg.tol`, or the rounding unit of the element type when that is larger.
 4. When the sweep changed no sign, call [`graphical_lasso_polish!`](@ref), which solves the equations of the sign pattern exactly. Stop when it accepts the pattern. The next call waits until the pattern changes.
 5. Repeat steps 2 to 4 at most `alg.max_iters` times.
 6. Write the column and the row of `W` with [`graphical_lasso_write_column!`](@ref).

# Arguments

  - `alg`: The algorithm of the column.
  - `W`: The covariance matrix. The function changes its row and its column `j`.
  - `B`: The coefficients, one column for each asset, with a zero diagonal. The function changes column `j`.
  - `S`: The matrix of the problem.
  - `g`: The strength, positive.
  - `j`: The index of the column.
  - `u`: Storage, one entry per asset.

# Returns

  - `nothing`.

# Related

  - [`graphical_lasso_block`](@ref)
  - [`graphical_lasso_polish!`](@ref)
  - [`CoordinateDescent`](@ref)

# References

  - $(ref_dict[:friedman2008]) Section 2.
"""
function graphical_lasso_column!(alg::CoordinateDescent, W::MatNum, B::MatNum, S::MatNum,
                                 g::Number, j::Integer, u::VecNum)::Nothing
    b = view(B, :, j)
    LinearAlgebra.mul!(u, W, b)
    lim = max(alg.tol, eps(eltype(W)))^2 * W[j, j]
    fresh = true
    for _ in 1:(alg.max_iters)
        delta, moved = graphical_lasso_sweep!(b, u, W, S, g, j)
        if delta <= lim
            break
        end
        fresh |= moved
        if fresh && !moved
            if graphical_lasso_polish!(b, u, W, S, g, j)
                break
            end
            fresh = false
        end
    end
    graphical_lasso_write_column!(W, b, S, g, j, u)
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Write column and row `j` of the covariance matrix of a graphical lasso from the coefficients of the column.

The entry of a coefficient that is not zero is on its bound. The function clamps each other entry to the bounds, because `u` has a rounding error.

# Arguments

  - `W`: The covariance matrix. The function changes its row and its column `j`.
  - `b`: The coefficients of the column.
  - `S`: The matrix of the problem.
  - `g`: The strength.
  - `j`: The index of the column.
  - `u`: The product of `W` and `b`.

# Returns

  - `nothing`.

# Related

  - [`graphical_lasso_column!`](@ref)
"""
function graphical_lasso_write_column!(W::MatNum, b::VecNum, S::MatNum, g::Number,
                                       j::Integer, u::VecNum)::Nothing
    for k in eachindex(b)
        if k == j
            continue
        end
        w = if iszero(b[k])
            clamp(u[k], S[k, j] - g, S[k, j] + g)
        else
            S[k, j] - g * sign(b[k])
        end
        W[k, j] = w
        W[j, k] = w
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Run one sweep of the coordinate updates of [`graphical_lasso_column!`](@ref) over a column.

# Arguments

  - `b`: The coefficients of the column. The function changes them.
  - `u`: The product of `W` and `b`. The function keeps it in step with `b`.
  - `W`: The covariance matrix.
  - `S`: The matrix of the problem.
  - `g`: The strength.
  - `j`: The index of the column.

# Returns

  - `delta::Number`: The largest squared change of a coefficient times the variance of its asset.
  - `moved::Bool`: Whether the sweep changed the sign of a coefficient, zero included.

# Related

  - [`graphical_lasso_column!`](@ref)
"""
function graphical_lasso_sweep!(b::VecNum, u::VecNum, W::MatNum, S::MatNum, g::Number,
                                j::Integer)
    delta = zero(eltype(W))
    moved = false
    for k in eachindex(b)
        if k == j
            continue
        end
        old = b[k]
        r = S[k, j] - (u[k] - W[k, k] * old)
        new = sign(r) * max(abs(r) - g, zero(r)) / W[k, k]
        if new != old
            LinearAlgebra.axpy!(new - old, view(W, :, k), u)
            b[k] = new
            moved |= sign(new) != sign(old)
            delta = max(delta, abs2(new - old) * W[k, k])
        end
    end
    return delta, moved
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Solve the equations of the sign pattern of a column, and keep the solution when it is the optimum of the column.

At the optimum, the coefficients that are not zero solve a linear system on their own rows. The function solves that system once, where the sweeps only approach its solution.

# Mathematical definition

```math
\\begin{align}
\\mathbf{W}_{\\mathcal{A} \\mathcal{A}}\\, \\boldsymbol{\\beta}_{\\mathcal{A}} &= \\boldsymbol{s}_{\\mathcal{A}} - \\gamma \\operatorname{sign}(\\boldsymbol{\\beta}_{\\mathcal{A}})\\,,\\\\
\\left\\lvert S_{k j} - (\\mathbf{W} \\boldsymbol{\\beta})_{k} \\right\\rvert &\\leq \\gamma\\,,\\quad k \\notin \\mathcal{A}\\,.
\\end{align}
```

Where:

  - ``\\mathcal{A}``: Assets whose coefficient is not zero.
  - ``\\boldsymbol{\\beta}``: Coefficients of the column.
  - ``\\boldsymbol{s}_{\\mathcal{A}}``: Entries of column ``j`` of ``\\mathbf{S}`` at ``\\mathcal{A}``.
  - $(math_dict[:S_glasso])
  - $(math_dict[:gamma_glasso])

# Algorithm

 1. Collect the active set `A` of `b`. Return `false` when it is empty.
 2. Factor the block of `W` at `A` by Cholesky, and solve the system for `x`. Return `false` when the factorisation fails.
 3. Return `false` when an entry of `x` does not have the sign of its coefficient.
 4. Compute the product `v` of `W` and the solution. Return `false` when an entry outside `A` breaks its bound.
 5. Write `x` into `b` and `v` into `u`, and return `true`.

# Arguments

  - `b`: The coefficients of the column. The function changes them when it accepts the solution.
  - `u`: The product of `W` and `b`. The function changes it when it accepts the solution.
  - `W`: The covariance matrix.
  - `S`: The matrix of the problem.
  - `g`: The strength.
  - `j`: The index of the column.

# Returns

  - `flag::Bool`: Whether the function accepted the solution.

# Related

  - [`graphical_lasso_column!`](@ref)
  - [`elastic_net_polish`](@ref)
"""
function graphical_lasso_polish!(b::VecNum, u::VecNum, W::MatNum, S::MatNum, g::Number,
                                 j::Integer)::Bool
    A = findall(!iszero, b)
    if isempty(A)
        return false
    end
    F = LinearAlgebra.cholesky!(LinearAlgebra.Symmetric(W[A, A]); check = false)
    if !LinearAlgebra.issuccess(F)
        return false
    end
    x = F \ [S[k, j] - g * sign(b[k]) for k in A]
    if any(i -> x[i] * b[A[i]] <= zero(x[i]), eachindex(x))
        return false
    end
    v = view(W, :, A) * x
    if any(k -> k != j && iszero(b[k]) && abs(S[k, j] - v[k]) > g, eachindex(b))
        return false
    end
    b[A] = x
    u .= v
    return true
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Write the precision matrix of a graphical lasso from the covariance matrix and the coefficients of its columns.

# Mathematical definition

```math
\\begin{align}
\\Theta_{j j} &= \\left(W_{j j} - \\boldsymbol{w}_{j}^\\intercal \\boldsymbol{\\beta}_{j}\\right)^{-1}\\,,\\\\
\\Theta_{k j} &= -\\beta_{k j}\\, \\Theta_{j j}\\,.
\\end{align}
```

Where:

  - ``\\mathbf{\\Theta}``: Precision matrix, the inverse of ``\\mathbf{W}``.
  - ``\\boldsymbol{w}_{j}``, ``\\boldsymbol{\\beta}_{j}``: Column ``j`` of ``\\mathbf{W}`` without its entry ``j``, and the coefficients of that column.

At the optimum, ``-\\beta_{k j} \\Theta_{j j}`` and ``-\\beta_{j k} \\Theta_{k k}`` are the same number.

# Algorithm

 1. Compute each entry of the diagonal.
 2. Compute each pair twice, from the coefficients of its two columns. Write the mean of the two values, or zero when one of them is zero.

# Arguments

  - `Th`: The precision matrix. The function writes into it.
  - `W`: The covariance matrix.
  - `B`: The coefficients, one column for each asset, with a zero diagonal.

# Returns

  - `Th::MatNum`: The input matrix.

# Related

  - [`graphical_lasso_block`](@ref)
  - [`graphical_lasso_gap`](@ref)

# References

  - $(ref_dict[:friedman2008]) Section 2.
"""
function graphical_lasso_precision!(Th::MatNum, W::MatNum, B::MatNum)
    for j in axes(W, 2)
        Th[j, j] = inv(W[j, j] - LinearAlgebra.dot(view(W, :, j), view(B, :, j)))
    end
    for j in axes(W, 2), k in (j + 1):size(W, 1)
        a = -B[k, j] * Th[j, j]
        c = -B[j, k] * Th[k, k]
        th = iszero(a) || iszero(c) ? zero(a) : (a + c) / 2
        Th[k, j] = th
        Th[j, k] = th
    end
    return Th
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the duality gap of a graphical lasso at a covariance matrix and a precision matrix.

The gap bounds how far the objective of the precision matrix is above its minimum. It is zero at the optimum alone.

# Mathematical definition

```math
\\begin{align}
\\operatorname{gap} &= \\sum_{i \\neq j} \\left(\\gamma \\lvert \\Theta_{i j} \\rvert - \\Theta_{i j} (W_{i j} - S_{i j})\\right) + \\operatorname{tr}(\\mathbf{W} \\mathbf{\\Theta}) - N - \\ln \\det \\mathbf{W} - \\ln \\det \\mathbf{\\Theta}\\,.
\\end{align}
```

Where:

  - ``\\mathbf{\\Theta}``: Precision matrix, positive definite.
  - ``\\mathbf{W}``: Covariance matrix, positive definite, with ``W_{i i} = S_{i i}`` and ``\\lvert W_{i j} - S_{i j} \\rvert \\leq \\gamma``.
  - $(math_dict[:S_glasso])
  - $(math_dict[:gamma_glasso])
  - $(math_dict[:N])

The gap is the objective of [`GraphicalLassoCovariance`](@ref) at ``\\mathbf{\\Theta}`` less the dual objective ``\\ln \\det \\mathbf{W} + N`` at ``\\mathbf{W}``. No term of the sum is negative, and neither is the rest.

# Arguments

  - `W`: The covariance matrix.
  - `Th`: The precision matrix.
  - `S`: The matrix of the problem.
  - `g`: The strength.

# Returns

  - `gap::Number`: The duality gap. It is `Inf` when `W` or `Th` is not positive definite.

# Related

  - [`graphical_lasso_block`](@ref)
  - [`graphical_lasso_rounding`](@ref)

# References

  - $(ref_dict[:banerjee2008]) Section 2.
"""
function graphical_lasso_gap(W::MatNum, Th::MatNum, S::MatNum, g::Number)
    T = eltype(W)
    Fw = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(W); check = false)
    Ft = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(Th); check = false)
    if !(LinearAlgebra.issuccess(Fw) && LinearAlgebra.issuccess(Ft))
        return T(Inf)
    end
    slack = zero(T)
    trace = -T(size(W, 1))
    for j in axes(W, 2), i in axes(W, 1)
        trace += W[i, j] * Th[i, j]
        if i != j
            slack += g * abs(Th[i, j]) - Th[i, j] * (W[i, j] - S[i, j])
        end
    end
    return slack + trace - LinearAlgebra.logdet(Fw) - LinearAlgebra.logdet(Ft)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return a bound on the rounding error of the duality gap of a graphical lasso.

The gap is a sum of terms that cancel at the optimum. The largest of them are the products of the entries of the two matrices. The bound follows the size of these products and the number type.

# Mathematical definition

```math
\\begin{align}
\\delta &= 16\\, \\epsilon \\sum_{i, j} \\lvert W_{i j} \\Theta_{i j} \\rvert\\,.
\\end{align}
```

Where:

  - ``\\delta``: Bound on the rounding error.
  - ``\\epsilon``: Machine epsilon of the element type of ``\\mathbf{W}``.
  - ``\\mathbf{W}``, ``\\mathbf{\\Theta}``: Covariance and precision matrices.

# Arguments

  - `W`: The covariance matrix.
  - `Th`: The precision matrix.

# Returns

  - `rnd::Number`: The bound.

# Related

  - [`graphical_lasso_gap`](@ref)
  - [`graphical_lasso_block`](@ref)
"""
function graphical_lasso_rounding(W::MatNum, Th::MatNum)
    return 16 * eps(eltype(W)) * sum(abs(w * th) for (w, th) in zip(W, Th))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Solve a graphical lasso on one connected block of its assets.

# Mathematical definition

```math
\\begin{align}
\\mathbf{W}^{(0)} &= (1 - t)\\, \\mathbf{S} + t\\, \\mathbf{W}_{0}\\,,\\quad t = \\min\\left(1, \\frac{\\gamma}{\\gamma_{0}}\\right)\\,.
\\end{align}
```

Where:

  - ``\\mathbf{W}^{(0)}``: Start of the passes. It is positive definite when ``\\mathbf{S}`` is positive semidefinite, and it obeys the bounds of strength ``\\gamma``.
  - ``\\mathbf{W}_{0}``: Covariance matrix of the solution at the strength ``\\gamma_{0}``.
  - $(math_dict[:S_glasso])
  - $(math_dict[:gamma_glasso])

# Algorithm

 1. At `g = 0` there is no penalty. Return `S`, its inverse, and a gap of zero.
 2. Move `W` to the start of the passes, and give it the diagonal of `S`.
 3. Refuse a start that is not positive definite.
 4. Update each column of `W` once with [`graphical_lasso_column!`](@ref).
 5. Write the precision matrix `Th` with [`graphical_lasso_precision!`](@ref), and compute `gap` with [`graphical_lasso_gap`](@ref).
 6. Repeat steps 4 and 5 until `gap` is at most `lim`, or `max_iters` times. The limit `lim` is `gap_tol` times the number of assets, plus the bound of [`graphical_lasso_rounding`](@ref).

# Arguments

  - `alg`: The algorithm of the columns.
  - `S`: The matrix of the block.
  - `g`: The strength.
  - `W`: The covariance matrix at the strength `g0`. The function writes into it.
  - `B`: The coefficients at the strength `g0`. The function writes into it.
  - `g0`: The strength of the solution that `W` and `B` hold, positive.
  - `gap_tol`: The largest duality gap per asset.
  - `max_iters`: The largest number of passes over the columns.

# Validation

  - The start is positive definite, and so is `S` when `g` is zero. A `DomainError` is thrown otherwise.

# Returns

  - `sol::GraphicalLassoFit`: The solution on the block.

# Related

  - [`graphical_lasso_solve`](@ref)
  - [`graphical_lasso_column!`](@ref)
"""
function graphical_lasso_block(alg::CoordinateDescent, S::MatNum, g::Number, W::MatNum,
                               B::MatNum, g0::Number, gap_tol::Number, max_iters::Integer)
    if iszero(g)
        Th = inv(graphical_lasso_cholesky(S, g))
        return GraphicalLassoFit(S, (Th + transpose(Th)) / 2, B, g, zero(g), zero(g))
    end
    t = min(one(g), g / g0)
    W .= (1 - t) .* S .+ t .* W
    for i in axes(S, 1)
        W[i, i] = S[i, i]
    end
    graphical_lasso_cholesky(W, g)
    u = similar(W, size(W, 1))
    Th = similar(W)
    gap = typemax(eltype(W))
    lim = zero(gap)
    for _ in 1:max_iters
        for j in axes(W, 2)
            graphical_lasso_column!(alg, W, B, S, g, j, u)
        end
        graphical_lasso_precision!(Th, W, B)
        gap = graphical_lasso_gap(W, Th, S, g)
        lim = size(W, 1) * gap_tol + graphical_lasso_rounding(W, Th)
        gap <= lim && break
    end
    return GraphicalLassoFit(W, Th, B, g, gap, lim)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Factor the start of a graphical lasso by Cholesky, and refuse a matrix that is not positive definite.

# Arguments

  - `W`: The start of the passes, or the matrix of the problem at a strength of zero.
  - `g`: The strength, for the message.

# Validation

  - `W` is positive definite. A `DomainError` is thrown otherwise.

# Returns

  - `F::LinearAlgebra.Cholesky`: The factorisation.

# Related

  - [`graphical_lasso_block`](@ref)
"""
function graphical_lasso_cholesky(W::MatNum, g::Number)
    F = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(W); check = false)
    @argcheck(LinearAlgebra.issuccess(F),
              DomainError(g,
                          "the graphical lasso has no positive definite start at this strength, because the covariance matrix that it reads is not positive semidefinite, or is singular at a strength near zero. An available-case covariance can be indefinite. Repair it with the `pdm` field of `GraphicalLassoCovariance`, which holds `PositiveDefinite()` by default, or raise the strength."))
    return F
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the solution of a graphical lasso at the smallest strength that removes every pair of assets.

The solution is the diagonal of `S`. It is the first start of [`graphical_lasso_solve`](@ref).

# Arguments

  - `S`: The matrix of the problem.

# Returns

  - `sol::GraphicalLassoFit`: The solution. Its `gamma` is the largest absolute entry of `S` off the diagonal.

# Related

  - [`graphical_lasso_solve`](@ref)
"""
function graphical_lasso_start(S::MatNum)
    v = LinearAlgebra.diag(S)
    gamma = maximum(abs, offdiagonal_entries(S); init = zero(eltype(S)))
    return GraphicalLassoFit(Matrix(LinearAlgebra.Diagonal(v)),
                             Matrix(LinearAlgebra.Diagonal(inv.(v))), zero(S), gamma,
                             zero(gamma), zero(gamma))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the entries of a symmetric matrix below its diagonal, one for each pair of assets.

# Arguments

  - `S`: The matrix.

# Returns

  - `g::VecNum`: The entries, column by column.

# Related

  - [`graphical_lasso_start`](@ref)
  - [`penalty_strength`](@ref)
"""
function offdiagonal_entries(S::MatNum)
    return [S[i, j] for j in axes(S, 2) for i in (j + 1):size(S, 1)]
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Solve a graphical lasso at one strength, from the solution at another one.

# Algorithm

 1. Find the connected components of the graph whose edges are the pairs with ``\\lvert S_{i j} \\rvert > \\gamma``, with [`correlation_components`](@ref). [witten2011](@citet) and [mazumder2012](@citet) show that the solution has no link between two of them.
 2. For an asset alone in its component, the variance is ``S_{i i}`` and the precision is its inverse.
 3. Solve each other component with [`graphical_lasso_block`](@ref), from the same block of `prev`.
 4. Add the gaps of the components, and their limits.

# Arguments

  - `alg`: The algorithm of the columns.
  - `S`: The matrix of the problem.
  - `g`: The strength, not negative.
  - `prev`: The solution at another strength, or the start of [`graphical_lasso_start`](@ref). The function does not change it.
  - `gap_tol`: The largest duality gap per asset.
  - `max_iters`: The largest number of passes over the columns.

# Returns

  - `sol::GraphicalLassoFit`: The solution.

# Related

  - [`graphical_lasso_block`](@ref)
  - [`graphical_lasso`](@ref)

# References

  - $(ref_dict[:witten2011]) Theorem 2.
  - $(ref_dict[:mazumder2012]) Theorem 1.
"""
function graphical_lasso_solve(alg::CoordinateDescent, S::MatNum, g::Number,
                               prev::GraphicalLassoFit, gap_tol::Number, max_iters::Integer)
    sol = graphical_lasso_start(S)
    gap_tol = convert(eltype(S), gap_tol)
    gap = zero(sol.gap)
    lim = zero(sol.lim)
    # The rule of the components takes a pair at the threshold as a link, and a pair at the
    # strength is none.
    for c in correlation_components(abs.(S), nextfloat(g))
        if length(c) > 1
            blk = graphical_lasso_block(alg, S[c, c], g, prev.W[c, c], prev.B[c, c],
                                        prev.gamma, gap_tol, max_iters)
            sol.W[c, c] = blk.W
            sol.Th[c, c] = blk.Th
            sol.B[c, c] = blk.B
            gap += blk.gap
            lim += blk.lim
        end
    end
    return GraphicalLassoFit(sol.W, sol.Th, sol.B, g, gap, lim)
end
