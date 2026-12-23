"""
    line_weight(Y::MatNum, v::VecNum, s::Option{<:VecNum} = nothing) -> Number

Returns the largest weight of a line through the centre, over the directions of the observations away from the centre.

The shape of Tyler reads the direction of each centred observation alone, and its sign does not matter. The observations of equal or opposite directions thus lie on one line through the centre, a subspace of dimension one. Equal rows have one direction. Positive and negative multiples of one centred row lie on its line too, such as the days on which one asset moves alone.

Two unit directions lie on one line when the squared gap between them is at most `4 eps`. The function reads the gap to the second direction and to its opposite, and takes the smaller. Their angle is then below `2 sqrt(eps)`, and the rank of [`tyler_intensity_bound`](@ref) reads them as one dimension. The weight of the line of a direction is the sum of the weights of the directions on it. The function returns the largest such sum.

The function sorts the directions by the absolute value of their projection on a fixed unit vector. Two directions on one line have projections within `2 sqrt(eps)`, plus a rounding error. The function thus reads the gap of each direction only to the directions whose projections lie within `4 sqrt(eps)` of its own. A sort costs ``O(k \\log k)`` for ``k`` directions, and in general position each direction then reads few others. A line of ``m`` directions costs ``O(m^2 p)``.

The function divides each row by its length where it reads the row, so it builds no matrix of the directions.

# Arguments

  - `Y`: The centred observations away from the centre, `observations × assets`.
  - `v`: The weight of each observation.
  - `s`: The length of each row of `Y`, or `nothing` when the rows have the length one.

# Returns

  - `wl::Number`: The largest weight of a line.

# Related

  - [`tyler_intensity_bound`](@ref)
  - [`line_intensity_bound`](@ref)
"""
function line_weight(Y::MatNum, v::VecNum, s::Option{<:VecNum} = nothing)
    T = real(eltype(Y))
    tol2 = 4 * eps(T)
    del = 2 * sqrt(tol2)
    # The entry `k` of the direction of row `i`, with no copy of the rows.
    z(k, i) = isnothing(s) ? Y[i, k] : Y[i, k] / s[i]
    # The vector has the entries `sqrt(j)`, which differ, so the directions of the axes have
    # distinct projections. Its squared norm is `p (p + 1)/2`.
    p = size(Y, 2)
    gn = sqrt(p * (p + 1) * one(T) / 2)
    t = [abs(sum(j -> z(j, i) * sqrt(j * one(T)), axes(Y, 2))) / gn for i in axes(Y, 1)]
    ord = sortperm(t)
    ts = view(t, ord)
    gap(i, j) = min(sum(k -> abs2(z(k, i) - z(k, j)), axes(Y, 2)),
                    sum(k -> abs2(z(k, i) + z(k, j)), axes(Y, 2)))
    return maximum(eachindex(ord)) do a
        i = ord[a]
        near = searchsortedfirst(ts, ts[a] - del):searchsortedlast(ts, ts[a] + del)
        return sum(b -> gap(i, ord[b]) <= tol2 ? v[ord[b]] : zero(eltype(v)), near)
    end
end
"""
    line_intensity_bound(W::MatNum, wt::VecNum) -> Number

Returns the intensity above which the shape of [`PenalisedShrinkage`](@ref) at the centre zero exists, read with the lines through the centre for every ``n``.

The bound is the one of [`tyler_intensity_bound`](@ref) about a centre off the hull. With more observations than assets, that bound reads no line. The function then also reads the largest weight ``w_L`` of a line through the centre, see [`line_weight`](@ref).

Let ``W'`` be the weight of the observations away from the centre. A line holds a subspace of dimension one, so Theorem 3 of [ollila2014](@cite) needs the intensity above ``1 - W'/(p \\, w_L)``. A run of equal rows away from the centre gives such a line, such as days with no return about a centre at the median. It needs an intensity above zero once it holds a share ``1/p`` of the weight. In general position each line holds one observation, and the bound is that of [`tyler_intensity_bound`](@ref).

Each rule of the intensity that reads a shape at the centre zero reads this bound. These are the pilot of [`OracleIntensity`](@ref), and the search of [`penalised_intensity`](@ref) for [`SphericityIntensity`](@ref) and [`AsymptoticIntensity`](@ref). The bound that refuses a fixed intensity is the one of [`tyler_intensity_bound`](@ref), or of the `share_test` of the fit, see [`subspace_intensity_bound`](@ref).

# Arguments

  - `W`: The centred data, `observations × assets`, with the centre of the fit at zero.
  - `wt`: The weight of each observation, see [`observation_weight_vector`](@ref).

# Returns

  - `lo::Number`: The bound, at most one.

# Related

  - [`tyler_intensity_bound`](@ref)
  - [`line_weight`](@ref)
  - [`tyler_intensity`](@ref)

# References

  - $(ref_dict[:ollila2014]) Section V, Theorem 3.
"""
function line_intensity_bound(W::MatNum, wt::VecNum)
    va = away_weights(W, wt)
    lo = tyler_intensity_bound(W, va)
    p = size(W, 2)
    away = findall(!iszero, va)
    if length(away) <= p
        return lo
    end
    nrm = vec(sum(abs2, W; dims = 2))
    nrm .= sqrt.(nrm)
    v = va[away]
    # The read of the lines takes views of the rows and their lengths, and copies no row.
    wl = line_weight(view(W, away, :), v, view(nrm, away))
    return max(lo, one(lo) - sum(v) / (p * wl))
end
"""
    subspace_intensity_bound(test::LineShareTest, W::MatNum, wt::VecNum, off_hull::Bool,
                             rho::Number) -> Number
    subspace_intensity_bound(test::SubspaceShareTest, W::MatNum, wt::VecNum, off_hull::Bool,
                             rho::Number) -> Number

Returns a bound on the intensity, read by `test`. At or below it, the data do not fix a Tyler shape at a fixed centre.

The bound is at least the one of [`tyler_intensity_bound`](@ref). The [`LineShareTest`](@ref) method adds the lines through the centre for every number of observations, see [`line_intensity_bound`](@ref).

The [`SubspaceShareTest`](@ref) method reads every subspace. It answers for the intensity `rho`: the shape exists when `rho` is above the returned value. Otherwise, the value is the exact bound. When the shape exists, the search stops as soon as it proves so, and the value can be below the exact bound.

At a positive intensity equal to the bound, the shape does not exist. At the intensity zero, equality can leave a shape that is not unique. The observations out of the subspace then lie in a complement of it, and the ratio of the scales of the two parts is free. The value refuses both cases.

# Mathematical definition

```math
\\begin{align}
\\rho^* &= 1 - \\frac{W'}{p \\, \\delta}\\,, & \\delta &= \\max_{S} \\frac{w(S)}{\\dim S}\\,.
\\end{align}
```

Where:

  - ``\\rho^*``: The exact bound of the intensity.
  - ``S``: A subspace through the centre of a dimension from one to ``p - 1``.
  - ``w(S)``: The weight of the observations in ``S``, less the ones at the centre.
  - ``W'``: The weight of the observations away from the centre.
  - ``p``: The number of assets.

# Arguments

  - `test`: The test of the subspaces.
  - `W`: The centred data, `observations × assets`, with the fixed centre at zero.
  - `wt`: The weight of each observation, see [`observation_weight_vector`](@ref).
  - `off_hull`: `true` for a centre that can lie off the affine hull of the observations, and `false` for a centre in it.
  - `rho`: The intensity of the fit, zero for a fit with no shrinkage.

# Returns

  - `lo::Number`: The bound, at most one.

# Related

  - [`AbstractSubspaceShareTest`](@ref)
  - [`largest_subspace_share`](@ref)
  - [`assert_tyler_intensity`](@ref)
  - [`assert_tyler_share`](@ref)

# References

  - $(ref_dict[:ollila2014]) Section V, Theorem 3.
"""
function subspace_intensity_bound(::LineShareTest, W::MatNum, wt::VecNum, off_hull::Bool,
                                  ::Number)
    lo = line_intensity_bound(W, wt)
    return off_hull ? lo : max(lo, tyler_intensity_bound(W, wt, off_hull))
end
function subspace_intensity_bound(::SubspaceShareTest, W::MatNum, wt::VecNum,
                                  off_hull::Bool, rho::Number)
    lo = tyler_intensity_bound(W, wt, off_hull)
    va = away_weights(W, wt)
    away = findall(!iszero, va)
    if isempty(away)
        return lo
    end
    nrm = vec(sum(abs2, W; dims = 2))
    nrm .= sqrt.(nrm)
    v = va[away]
    p = size(W, 2)
    share = sum(v) / p
    d, proper = largest_subspace_share(view(W, away, :) ./ view(nrm, away), v,
                                       share / (one(rho) - rho))
    return proper ? max(lo, one(lo) - share / d) : lo
end
"""
    assert_tyler_share(test::Option{<:AbstractSubspaceShareTest}, X::MatNum, wt::VecNum,
                       centre::VecNum, off_hull::Bool)

Refuses a window on which the Tyler shape with no shrinkage does not exist, or is not unique, about a fixed centre.

With no `test`, the function reads the bound of [`tyler_intensity_bound`](@ref) over the observations away from the centre. [`tyler_fit`](@ref) takes this path when only an observation at the centre can make room for the largest weight.

The function divides each centred column by its robust scale, see [`robust_column_scale`](@ref). A scale of a column does not change the subspaces that hold the observations, and the tolerance of the test then reads each asset alike.

# Arguments

  - `test`: The test of the subspaces, or `nothing`.
  - `X`: The data matrix, `observations × assets`.
  - `wt`: The weight of each observation.
  - `centre`: The fixed centre.
  - `off_hull`: Where the centre lies, see [`centre_off_hull`](@ref).

# Validation

  - The bound of [`subspace_intensity_bound`](@ref) at the intensity zero, or the one of [`tyler_intensity_bound`](@ref) with no `test`, is negative. Otherwise, the function raises a [`SingularFitError`](@ref).

# Returns

  - `nothing`.

# Related

  - [`tyler_fit`](@ref)
  - [`assert_tyler_intensity`](@ref)
"""
function assert_tyler_share(test::Option{<:AbstractSubspaceShareTest}, X::MatNum,
                            wt::VecNum, centre::VecNum, off_hull::Bool)
    D = X .- transpose(centre)
    s = map(robust_column_scale, eachcol(D))
    D ./= transpose(s)
    lo = if isnothing(test)
        tyler_intensity_bound(D, wt, off_hull)
    else
        subspace_intensity_bound(test, D, wt, off_hull, zero(eltype(D)))
    end
    @argcheck(lo < zero(lo),
              SingularFitError("the Tyler shape with no shrinkage does not exist or is not unique on this sample: a subspace through the fixed centre, such as the line of one heavy observation or of a run of equal rows, holds its share of the weight of the observations away from the centre or more. Use a shrinkage, such as `shr = TylerShrinkage()`, with an intensity above $lo for `PenalisedShrinkage`, or a longer window"))
    return nothing
end
"""
    largest_subspace_share(Y::MatNum, v::VecNum, lim::Number) -> Tuple{Number, Bool}

Returns the largest weight of a subspace over its dimension, and whether a subspace of a dimension below the number of assets reaches it.

The rows of `Y` are the unit directions of the observations. The number of subspaces that they span grows exponentially, but the function does not enumerate them. The rank of a set of rows is the rank function of a matroid. A convex problem over the base polytope of the matroid thus gives the largest ratio of the weight of a set to its rank.

A vertex of that polytope is a basis: ``r`` independent rows, for the rank ``r`` of `Y`. The function finds the point ``\\boldsymbol{x}`` of the polytope with the smallest ``\\sum_t x_t^2 / v_t``. The rows of the smallest ``x_t / v_t`` are the set of the largest ratio, by the theorem of [fujishige1980](@cite). The algorithm of [wolfe1976](@cite) finds that point in a finite number of steps, as a blend of bases.

Each point gives an upper bound. A set ``A`` has ``\\sum_{t \\in A} x_t \\le r(A)``, so no ratio is above ``\\max_t v_t / x_t``. Each set gives a lower bound, its own ratio. The function stops when the two agree, so the answer has a proof. It also stops when the upper bound is below `lim`. The caller then needs no more.

# Algorithm

 1. Take the basis of the rows of the largest weights with [`leading_basis`](@ref). Its length is the rank `r`. Start with that basis and with the full set, of the ratio ``\\sum_t v_t / r``.
 2. Sort the rows by ``x_t / v_t``, and take the first basis in that order with [`leading_basis`](@ref). The rows before the basis row `k + 1` span `k` dimensions. Take the largest ratio of these sets.
 3. Stop when the upper bound is below `lim`, or when it is the largest ratio, to the relative tolerance `sqrt(eps)`.
 4. Add the basis to the blend with [`push_basis!`](@ref), and find the point of the smallest norm over the blend with [`shrink_blend!`](@ref). Stop when the norm falls no further by the rounding. The norm moves with the square of the distance to its point, so the two bounds then agree to about `sqrt(eps)`. Otherwise, go to step 2.
 5. When only the full set of rank `p` reaches the ratio, and `lim` is that ratio, a subspace can still hold exactly its share. Read it with [`holds_exact_share`](@ref), at the upper bound of the last blend.

The cost of a step is a sort of the ``n`` rows, one basis, at most ``O(n p^2)`` and in general position ``O(p^3)``, and ``O(k^2 + k p)`` for a blend of ``k`` bases. In general position with equal weights, the first ``n / p`` bases are disjoint, and few steps follow them. With unequal weights the blend can hold a number of bases of the order of ``n``.

Two directions count as dependent at the relative tolerance `sqrt(eps)`, as in the rank of [`tyler_intensity_bound`](@ref).

# Arguments

  - `Y`: The unit directions of the observations, `observations × assets`.
  - `v`: The weight of each observation, positive.
  - `lim`: The ratio at which the shape stops to exist.

# Returns

  - `(d, proper)`: The largest ratio that the function found, and whether a subspace of a dimension below `p` reaches it.

# Related

  - [`subspace_intensity_bound`](@ref)
  - [`SubspaceShareTest`](@ref)

# References

  - $(ref_dict[:fujishige1980]) Not read.
  - $(ref_dict[:wolfe1976]) Not read.
"""
function largest_subspace_share(Y::MatNum, v::VecNum, lim::Number)
    T = promote_type(real(eltype(Y)), eltype(v))
    tol = sqrt(eps(T))
    p = size(Y, 2)
    # One rule of dependence gives the rank and every basis.
    b = leading_basis(Y, sortperm(v; rev = true), p, tol)
    r = length(b)
    d, proper = T(sum(v) / r), r < p
    bases, factor, lam = Vector{Int}[], Vector{T}[], T[]
    scratch = zeros(T, length(v))
    push_basis!(bases, factor, lam, scratch, b, v)
    z = zeros(T, length(v))
    blend_ratio!(z, bases, lam, v)
    nrm = sum(i -> v[i] * abs2(z[i]), eachindex(v, z))
    while true
        ord = sortperm(z)
        b = leading_basis(Y, ord, r, tol)
        dk = leading_share(ord, b, v)
        if dk > d * (1 + tol)
            d, proper = dk, true
        end
        up = inv(z[first(ord)])
        if up < lim * (1 - tol)
            return d, proper
        elseif up <= d * (1 + tol)
            break
        end
        if !push_basis!(bases, factor, lam, scratch, b, v)
            break
        end
        shrink_blend!(bases, factor, lam, scratch, v)
        blend_ratio!(z, bases, lam, v)
        new = sum(i -> v[i] * abs2(z[i]), eachindex(v, z))
        if !(new < nrm)
            break
        end
        nrm = new
    end
    if !proper && lim <= d * (1 + tol)
        proper = holds_exact_share(Y, v, bases, lam, d, inv(minimum(z)), tol)
    end
    return d, proper
end
"""
    leading_basis(Y::MatNum, ord::AbstractVector{<:Integer}, r::Integer, tol::Number) -> Vector{Int}

Returns the first independent rows of `Y` in the order `ord`, at most `r` of them.

The function takes each row less its projection on the rows that it holds, and holds the row when the rest is longer than `tol`. It projects twice, so the rounding of the first projection does not enter the rest.

# Arguments

  - `Y`: The unit directions, `observations × assets`.
  - `ord`: The order of the rows.
  - `r`: The rank of `Y`, or the number of assets when the rank is not known.
  - `tol`: The length at or below which a rest is zero.

# Returns

  - `b::Vector{Int}`: The positions of the rows, in the order `ord`.

# Related

  - [`largest_subspace_share`](@ref)
"""
function leading_basis(Y::MatNum, ord::AbstractVector{<:Integer}, r::Integer, tol::Number)
    p = size(Y, 2)
    Q = Matrix{eltype(Y)}(undef, p, r)
    b = sizehint!(Int[], r)
    c = Vector{eltype(Q)}(undef, r)
    for i in ord
        k = length(b)
        if k == r
            break
        end
        # The next column of `Q` holds the rest of the row, and stays when the row does.
        q, Qk, ck = view(Q, :, k + 1), view(Q, :, 1:k), view(c, 1:k)
        copyto!(q, view(Y, i, :))
        for _ in 1:2
            LinearAlgebra.mul!(ck, transpose(Qk), q)
            LinearAlgebra.mul!(q, Qk, ck, -1, 1)
        end
        s = LinearAlgebra.norm(q)
        if s > tol
            q ./= s
            push!(b, i)
        end
    end
    return b
end
"""
    leading_share(ord::AbstractVector{<:Integer}, b::AbstractVector{<:Integer}, v::VecNum) -> Number

Returns the largest weight over the dimension of the leading sets of the rows in the order `ord`.

The rows before the basis row `k + 1` of `b` lie in the span of the first `k` basis rows. That set is the largest one of the dimension `k` with this order. The function reads the dimensions from one to one below the rank.

# Arguments

  - `ord`: The order of the rows.
  - `b`: The basis of [`leading_basis`](@ref) in this order.
  - `v`: The weight of each row.

# Returns

  - `d::Number`: The largest ratio, or zero when the rank is one.

# Related

  - [`largest_subspace_share`](@ref)
"""
function leading_share(ord::AbstractVector{<:Integer}, b::AbstractVector{<:Integer},
                       v::VecNum)
    d = zero(eltype(v)) / 1
    s, k = zero(eltype(v)), 0
    for i in ord
        if i == b[k + 1]
            if k > 0
                d = max(d, s / k)
            end
            k += 1
        end
        if k == length(b)
            break
        end
        s += v[i]
    end
    return d
end
"""
    push_basis!(bases::AbstractVector, factor::AbstractVector, lam::VecNum, scratch::VecNum,
                b::AbstractVector{<:Integer}, v::VecNum) -> Bool

Adds the basis `b` with the weight zero to the blend of [`largest_subspace_share`](@ref), and returns whether the blend took it.

A basis is the vector with the entry `1 / sqrt(v[t])` at each of its rows. `factor` holds the columns of the upper Cholesky factor of the products of these vectors plus one. The matrix is positive definite exactly when no basis is an affine combination of the others. The function adds one column, so it does not factorise the matrix again.

# Arguments

  - `bases`: The bases of the blend.
  - `factor`: The columns of the Cholesky factor.
  - `lam`: The weight of each basis.
  - `scratch`: A vector of zeros, one for each row. The function returns it to zero.
  - `b`: The new basis.
  - `v`: The weight of each row.

# Returns

  - `added::Bool`: `false` when `b` is an affine combination of the other bases to the rounding. The blend is then unchanged.

# Related

  - [`shrink_blend!`](@ref)
"""
function push_basis!(bases::AbstractVector, factor::AbstractVector, lam::VecNum,
                     scratch::VecNum, b::AbstractVector{<:Integer}, v::VecNum)
    for i in b
        scratch[i] = inv(v[i])
    end
    col = [1 + sum(i -> scratch[i], bj) for bj in bases]
    a = 1 + sum(i -> scratch[i], b)
    scratch[b] .= 0
    forward_solve!(col, factor)
    s = a - sum(abs2, col; init = zero(a))
    if s <= (length(b) + length(bases)) * eps(typeof(a)) * a
        return false
    end
    push!(factor, push!(col, sqrt(s)))
    push!(bases, b)
    push!(lam, isone(length(bases)) ? one(eltype(lam)) : zero(eltype(lam)))
    return true
end
"""
    forward_solve!(y::VecNum, factor::AbstractVector) -> VecNum

Solves `transpose(R) * x = y` in place, for the upper triangular `R` whose columns are `factor`.

# Arguments

  - `y`: The right side. It can be shorter than `factor`, which reads the leading block.
  - `factor`: The columns of `R`, the column `j` with `j` entries.

# Returns

  - `y::VecNum`: The solution.

# Related

  - [`push_basis!`](@ref)
  - [`shrink_blend!`](@ref)
"""
function forward_solve!(y::VecNum, factor::AbstractVector)
    for j in eachindex(y)
        c = factor[j]
        y[j] = (y[j] - LinearAlgebra.dot(view(c, 1:(j - 1)), view(y, 1:(j - 1)))) / c[j]
    end
    return y
end
"""
    affine_weights(factor::AbstractVector, ::Type{T}) where {T} -> Vector{T}

Returns the weights of the point of the smallest norm over the affine hull of the bases of a blend.

The weights sum to one and can be negative. They solve the two triangular systems of `factor` with a right side of ones, up to their sum.

# Arguments

  - `factor`: The columns of the Cholesky factor of [`push_basis!`](@ref).
  - `T`: The type of the weights.

# Returns

  - `a::Vector{T}`: The weight of each basis.

# Related

  - [`shrink_blend!`](@ref)
  - [`forward_solve!`](@ref)
"""
function affine_weights(factor::AbstractVector, ::Type{T}) where {T}
    a = forward_solve!(ones(T, length(factor)), factor)
    for j in reverse(eachindex(a))
        a[j] /= factor[j][j]
        view(a, 1:(j - 1)) .-= a[j] .* view(factor[j], 1:(j - 1))
    end
    return a ./= sum(a)
end
"""
    shrink_blend!(bases::AbstractVector, factor::AbstractVector, lam::VecNum, scratch::VecNum,
                  v::VecNum) -> Nothing

Moves the blend of [`largest_subspace_share`](@ref) to the point of the smallest norm over the convex hull of its bases.

The function drops each basis of the weight zero.

# Algorithm

 1. Find the weights of the point of the smallest norm over the affine hull of the bases with [`affine_weights`](@ref).
 2. When each weight is positive, take them and stop. A weight of at most `eps^(3/4)` is a rounding, and counts as zero.
 3. Otherwise, move from the old weights to the new ones until the first weight is zero. Drop its basis, and go to step 1. The columns of `factor` before the first dropped basis stay, and [`push_basis!`](@ref) builds the others again.

# Arguments

  - `bases`, `factor`, `lam`, `scratch`, `v`: As in [`push_basis!`](@ref).

# Returns

  - `nothing`.

# Related

  - [`largest_subspace_share`](@ref)

# References

  - $(ref_dict[:wolfe1976]) Not read.
"""
function shrink_blend!(bases::AbstractVector, factor::AbstractVector, lam::VecNum,
                       scratch::VecNum, v::VecNum)
    # A weight of the size of the rounding would keep a basis that the point does not use.
    low = sqrt(eps(eltype(lam)))^(3 // 2)
    while true
        a = affine_weights(factor, eltype(lam))
        if all(>(low), a)
            copyto!(lam, a)
            return nothing
        end
        t = minimum(j -> a[j] > low ? one(a[j]) : lam[j] / (lam[j] - a[j]),
                    eachindex(lam, a))
        lam .+= t .* (a .- lam)
        # The step puts the first weight at zero, to the rounding.
        lam[argmin(lam)] = 0
        keep = findall(>(low), lam)
        k = something(findfirst(j -> keep[j] != j, eachindex(keep)), length(keep) + 1)
        tail, rest = bases[keep[k:end]], lam[keep[k:end]]
        resize!(bases, k - 1)
        resize!(factor, k - 1)
        resize!(lam, k - 1)
        for (b, l) in zip(tail, rest)
            if push_basis!(bases, factor, lam, scratch, b, v)
                lam[end] = l
            end
        end
        lam ./= sum(lam)
    end
end
"""
    blend_ratio!(z::VecNum, bases::AbstractVector, lam::VecNum, v::VecNum) -> VecNum

Writes the ratio ``x_t / v_t`` of the point of a blend of bases into `z`.

# Arguments

  - `z`: The ratio of each row.
  - `bases`: The bases of the blend.
  - `lam`: The weight of each basis.
  - `v`: The weight of each row.

# Returns

  - `z::VecNum`: The input vector.

# Related

  - [`largest_subspace_share`](@ref)
"""
function blend_ratio!(z::VecNum, bases::AbstractVector, lam::VecNum, v::VecNum)
    fill!(z, zero(eltype(z)))
    for (l, b) in zip(lam, bases), i in b
        z[i] += l
    end
    z ./= v
    return z
end
"""
    holds_exact_share(Y::MatNum, v::VecNum, bases::AbstractVector, lam::VecNum, d::Number,
                      up::Number, tol::Number) -> Bool

Answers whether a subspace of a dimension below `p` holds exactly its share of the weight, when none holds more.

The point of the blend `bases` then has one ratio at every row, `d`, up to the gap between `d` and the upper bound `up`. Let ``A`` be a set with its exact share. A basis of the blend that does not hold a basis of the span of ``A`` in ``A`` takes at least its weight off ``\\sum_{t \\in A} x_t``. That sum is below the rank of ``A`` by at most ``p (u / d - 1)``, where ``u`` is `up`. Each basis of a larger weight in the blend thus holds a basis of the span of ``A`` in ``A``. The function reads these bases alone.

Write a row in such a basis `b`. The row then needs each row of `b` whose coefficient is not zero. A set with its exact share thus holds each row that a row of it needs.

No such set exists, but the full one, when every row reaches every other one through these needs. The function finds the rows that the first row reaches, and the rows that do not reach it. Each of the two sets holds what its rows need. The answer is `true` when one of them has a dimension below `p` and a ratio of `d`, to the relative tolerance `tol`.

# Arguments

  - `Y`: The unit directions, `observations × assets`, of rank `p`.
  - `v`: The weight of each row.
  - `bases`: The bases of the blend, each of `p` rows.
  - `lam`: The weight of each basis.
  - `d`: The ratio of the full set, the largest one.
  - `up`: The upper bound of the ratios at the blend.
  - `tol`: The size at or below which a coefficient is zero.

# Returns

  - `flag::Bool`: `true` when such a subspace exists.

# Related

  - [`largest_subspace_share`](@ref)
"""
function holds_exact_share(Y::MatNum, v::VecNum, bases::AbstractVector, lam::VecNum,
                           d::Number, up::Number, tol::Number)
    n, p = size(Y)
    # The gap of the two bounds has the rounding of a sum of `n` weights at least.
    gap = p * max(up / d - one(d), n * eps(typeof(d)))
    held = view(bases, findall(>(gap), lam))
    needs = [abs.(Y / Y[b, :]) .> tol for b in held]
    from, to = falses(n), falses(n)
    from[1] = to[1] = true
    reached = 0
    # Each pass adds the rows one need away, until a pass adds none.
    while reached < count(from) + count(to)
        reached = count(from) + count(to)
        for (A, b) in zip(needs, held)
            from[b] .|= vec(any(view(A, from, :); dims = 1))
            to .|= vec(any(view(A, :, to[b]); dims = 2))
        end
    end
    return any((from, .!to)) do set
        rows = findall(set)
        k = length(leading_basis(Y, rows, p, tol))
        return 0 < k < p && sum(view(v, rows)) >= k * d * (1 - tol)
    end
end

public subspace_intensity_bound
