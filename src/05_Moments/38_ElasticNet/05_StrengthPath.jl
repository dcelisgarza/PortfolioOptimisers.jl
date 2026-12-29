"""
    elastic_net_knots(alg::AbstractElasticNetAlgorithm, prob::ElasticNetProblem) -> Tuple
    elastic_net_knots(alg::LeastAngleRegression, prob::ElasticNetProblem) -> Tuple

Return the strengths at which the active set of an [`ElasticNet`](@ref) moves, and the coefficients at each strength.

[`LeastAngleRegression`](@ref) states the knots. An algorithm that solves the problem at one strength at a time has no knots, and the method on the abstract type throws. The `# Interfaces` section of [`AbstractElasticNetAlgorithm`](@ref) states the method that an algorithm of the caller adds.

# Algorithm

The method that Julia selects is the algorithm.

 1. [`AbstractElasticNetAlgorithm`](@ref): throw an `ArgumentError`.
 2. [`LeastAngleRegression`](@ref): follow the whole path with [`lasso_path`](@ref).

# Arguments

  - `alg`: The algorithm.
  - `prob`: The problem.

# Validation

  - `alg` has a method that gives its knots. An `ArgumentError` is thrown otherwise.

# Returns

  - `(gammas, Z)::Tuple`: The strengths in decreasing order down to zero, and a vector with the coefficients at each strength.

# Related

  - [`strength_path`](@ref)
  - [`AbstractElasticNetAlgorithm`](@ref)
  - [`LeastAngleRegression`](@ref)
  - [`ElasticNetProblem`](@ref)
"""
function elastic_net_knots(alg::AbstractElasticNetAlgorithm, ::ElasticNetProblem)
    return throw(ArgumentError("$(nameof(typeof(alg))) solves an ElasticNet at one strength at a time, so it does not give the knots of the path. Use LeastAngleRegression at theta = 1, which is the default of a Lasso"))
end
function elastic_net_knots(::LeastAngleRegression, prob::ElasticNetProblem)
    return lasso_path(prob, zero(eltype(prob.z)))
end
"""
    strength_path(tgt::ElasticNet, X::MatNum, y::VecNum) -> Vector{<:ElasticNetFit}

Return the fit of a lasso at each strength where its active set moves, from the largest strength down to zero.

The coefficients are linear in the strength between two knots, and the fits of the knots then give every fit of the path. The first fit has a coefficient of zero at each penalised column. The last fit is a least-squares fit.

The function reads neither the strength rule nor the `sdiv` field of `tgt`. Each fit states its effective degrees of freedom at a fixed strength. An information criterion of `StatsAPI` reads it.

A fit at a small strength can warn although it is right. [`ElasticNet`](@ref) states the strength below which the rounding decides the gap. The path can have a knot there when a coefficient of the least-squares fit is zero but for rounding. That strength grows with the norm of the largest column. It is thus large when the units of the columns are many orders of magnitude apart. State a variance estimator in the `ve` field of `tgt`, which gives each penalised column the same scale.

A column whose squared norm rounds to zero keeps a coefficient of zero at each knot. The last fit is then the least-squares fit on the other columns, and it does not warn. [`LeastAngleRegression`](@ref) states the range of the norm of a column, and the element type that cures it.

# Algorithm

 1. Build the problem `prob`, the scale `s` of the columns and the limit `lim` of the duality gap with [`elastic_net_problem`](@ref).
 2. Compute the knots of the path and the coefficients at each knot with [`elastic_net_knots`](@ref).
 3. Compute the ridge term of each column at each knot. Return the fitted model at each knot with [`elastic_net_fit`](@ref), without the rule `sdiv`.

# Arguments

  - `tgt`: The regression target. Its algorithm must have a method of [`elastic_net_knots`](@ref), as the one of a [`Lasso`](@ref) has.
  - `X`: The design matrix `observations × regressors`.
  - `y`: The response vector.

# Validation

  - The algorithm of `tgt` gives the knots of the path. An `ArgumentError` is thrown otherwise.

# Returns

  - `ms::Vector{<:ElasticNetFit}`: The fitted models, one for each knot, in decreasing order of `gamma`.

# Examples

```jldoctest
julia> ms = strength_path(Lasso(), [1.0 0.0; 0.0 1.0], [3.0, 1.0]);

julia> [m.gamma for m in ms]
3-element Vector{Float64}:
 3.0
 1.0
 0.0

julia> [m.b for m in ms]
3-element Vector{Vector{Float64}}:
 [0.0, 0.0]
 [2.0, 0.0]
 [3.0, 1.0]
```

# Related

  - [`Lasso`](@ref)
  - [`LeastAngleRegression`](@ref)
  - [`ElasticNetFit`](@ref)
  - [`elastic_net_knots`](@ref)
  - [`StatsAPI.fit(::ElasticNet, ::MatNum, ::VecNum)`](@ref)

# References

  - $(ref_dict[:efron2004]) Section 3.1.
  - $(ref_dict[:tibshirani2013]) Section 3.1.
"""
function strength_path(tgt::ElasticNet, X::MatNum, y::VecNum)
    prob, s, lim = elastic_net_problem(tgt, X, y)
    gammas, Z = elastic_net_knots(tgt.alg, prob)
    fixed = rebuild_struct(tgt, (; sdiv = nothing))
    return map(gammas, Z) do lam, z
        ridge = (lam * (one(tgt.theta) - tgt.theta)) .* prob.penalised
        return elastic_net_fit(fixed, prob, s, z, lam, ridge, lim)
    end
end

export strength_path
public elastic_net_knots
