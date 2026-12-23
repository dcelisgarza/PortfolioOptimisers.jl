"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the estimators of the risk aversion coefficients of an L-moment OWA weight vector.

[`owa_l_moment_crm`](@ref) dispatches on the subtype. [`NormalisedConstantRelativeRiskAversion`](@ref) states the coefficients in closed form, and [`OWAJuMP`](@ref) solves a programme for them.

# Related

  - [`AbstractOrderedWeightsArrayAlgorithm`](@ref)
  - [`OWAJuMP`](@ref)
  - [`NormalisedConstantRelativeRiskAversion`](@ref)
  - [`owa_l_moment_crm`](@ref)

# References

  - $(ref_dict[:owa2])
"""
abstract type AbstractOrderedWeightsArrayEstimator <: AbstractEstimator end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the callable builders of an OWA weight vector.

A builder holds the parameters of one weight vector, such as a CVaR level, and computes the vector for a sample size when it is called. [`OrderedWeightsArray`](@ref) and [`OrderedWeightsArrayRange`](@ref) call it at the number of observations of the sample, so one builder serves a sample of any length.

# Interfaces

To implement a new weight builder, subtype `AbstractOrderedWeightsArrayFunction`. Put every parameter of the weight vector in a field, and implement the following method:

## Callable interface

  - `(r::MyOWAFunction)(T::Integer) -> VecNum`: Computes the OWA weight vector for `T` observations. A nondecreasing vector gives a convex risk measure, and [`SortingNetworkOrderedWeightsArray`](@ref) refuses any other vector. Under observation weights that differ, the piecewise linear function through the cumulative sums of the vector extends it to the weights. With `StatsBase.FrequencyWeights`, `T` is the sum of the weights.

### Arguments

  - `r`: Callable OWA weight function instance.
  - `T::Integer`: Number of observations.

### Returns

  - `w::VecNum`: OWA weight vector of length `T`.

### Examples

```jldoctest
julia> struct MyOWAFunction <: PortfolioOptimisers.AbstractOrderedWeightsArrayFunction end

julia> function (r::MyOWAFunction)(T::Integer)
           return fill(inv(T), T)
       end

julia> MyOWAFunction()(4)
4-element Vector{Float64}:
 0.25
 0.25
 0.25
 0.25
```

# Related

  - [`LinearMoment`](@ref)
  - [`OWA_Func_VecNum`](@ref)
  - [`OrderedWeightsArray`](@ref)
  - [`OrderedWeightsArrayRange`](@ref)

# References

  - $(ref_dict[:owaog])
  - $(ref_dict[:owa1])
  - $(ref_dict[:cajas2025]) Section 7.1.5.
"""
abstract type AbstractOrderedWeightsArrayFunction <: AbstractEstimator end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the objectives of the programme that [`OWAJuMP`](@ref) solves for an L-moment OWA weight vector.

Every subtype solves over the same feasible set, which [`owa_l_moment_crm`](@ref) states. The subtype selects the objective alone.

# Related

  - [`MaximumEntropy`](@ref)
  - [`MinimumSquaredDistance`](@ref)
  - [`MinimumSumSquares`](@ref)

# References

  - $(ref_dict[:owa2])
"""
abstract type AbstractOrderedWeightsArrayAlgorithm <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the conic encodings of the entropy objective of [`MaximumEntropy`](@ref).

The encoding changes the cones of the model, not the problem. [`owa_l_moment_crm_entropy`](@ref) states the rows of each encoding.

# Related

  - [`ExponentialConeEntropy`](@ref)
  - [`RelativeEntropy`](@ref)
  - [`MaximumEntropy`](@ref)

# References

  - $(ref_dict[:owa2])
"""
abstract type EntropyFormulation <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Encodes the entropy objective of [`MaximumEntropy`](@ref) with one exponential cone for each risk aversion coefficient.

It selects the branch of [`owa_l_moment_crm_entropy`](@ref) that writes `K - 1` exponential cones.

# Related

  - [`EntropyFormulation`](@ref)
  - [`RelativeEntropy`](@ref)
  - [`MaximumEntropy`](@ref)

# References

  - $(ref_dict[:owa2])
"""
struct ExponentialConeEntropy <: EntropyFormulation end
"""
$(DocStringExtensions.TYPEDEF)

Encodes the entropy objective of [`MaximumEntropy`](@ref) with one relative entropy cone.

It selects the branch of [`owa_l_moment_crm_entropy`](@ref) that writes one cone of dimension `2K - 1`. It is the default encoding.

# Related

  - [`EntropyFormulation`](@ref)
  - [`ExponentialConeEntropy`](@ref)
  - [`MaximumEntropy`](@ref)

# References

  - $(ref_dict[:owa2])
"""
struct RelativeEntropy <: EntropyFormulation end
"""
$(DocStringExtensions.TYPEDEF)

Selects the risk aversion coefficients of maximum entropy in the L-moment programme of [`OWAJuMP`](@ref).

The objective is the Shannon entropy of the coefficients ``\\boldsymbol{\\phi}``. The coefficients are a probability vector, so the objective spreads the weight over the L-moments as evenly as the rows let it. The objective is strictly concave, so the programme has one maximiser, and the OWA weights ``\\mathbf{W} \\boldsymbol{\\phi}`` are unique.

`alg` selects the conic encoding of the entropy, not the problem. [`RelativeEntropy`](@ref) writes one [`JuMP.MOI.RelativeEntropyCone`](https://jump.dev/JuMP.jl/stable/moi/reference/standard_form/#MathOptInterface.RelativeEntropyCone) of dimension `2K - 1`, and [`ExponentialConeEntropy`](@ref) writes `K - 1` [`JuMP.MOI.ExponentialCone`](https://jump.dev/JuMP.jl/stable/moi/reference/standard_form/#MathOptInterface.ExponentialCone) rows.

!!! warning

    Keep the objective scale `so` of [`OWAJuMP`](@ref) near `1e-3` for this objective. The default `so = nothing` gives `1e-3` through [`owa_objective_scale`](@ref). A stated `so = 1` makes the solver stop short of optimal, and [`owa_l_moment_crm`](@ref) then warns and returns the fallback weights. The steps of ``\\boldsymbol{\\theta}`` are of order ``1/T^{2}``, the entropy is of order one, and the maximiser touches the rows ``\\theta_{t+1} \\geq \\theta_{t}`` tangentially. With `max_phi = 0.75`, ``T`` from 30 to 5000 and the highest order from 4 to 10, Clarabel solved 8 of 39 programmes at `so = 1` and all 39 at `so = 1e-3`. On a grid of 20 of these programmes, `so = 1e-2` solved 17 or 18, by encoding, and `so = 1e-5` solved 19. The scale does not change the maximiser.

Equation 13 of [owa2](@cite) maximises ``\\sum_{t} \\ln \\psi_{t}`` over a vector ``\\boldsymbol{\\psi}`` subject to ``\\psi_{t} \\geq \\lvert \\theta_{t} \\rvert`` alone, and that objective has no maximum. Its intent, the entropy of the absolute OWA weights, does not select one vector either, and it is not a convex programme in the normalised form. The L-moment weight vector of order ``k`` has entries of absolute value at most ``1/T`` once ``T > k (k - 1) / 2``, measured for every order up to `10` and every ``T`` up to 600. So every feasible ``\\boldsymbol{\\theta}`` has ``\\lvert \\theta_{t} \\rvert \\leq 1/T``, and the uniform ``\\psi_{t} = 1/T`` bounds it. A probability vector ``\\boldsymbol{\\psi}`` that bounds ``\\lvert \\boldsymbol{\\theta} \\rvert`` from above then has the largest entropy ``\\log T`` at every feasible point. The library puts the entropy on the coefficients for this reason.

# Mathematical definition

```math
\\begin{align}
\\underset{\\boldsymbol{\\phi},\\, \\boldsymbol{\\theta}}{\\max} \\quad & -\\sum\\limits_{k=2}^{K} \\phi_{k} \\log \\phi_{k}\\\\
\\text{s.t.} \\quad & \\boldsymbol{\\theta} = \\mathbf{W} \\boldsymbol{\\phi}\\\\
 & \\sum\\limits_{k=2}^{K} \\phi_{k} = 1\\\\
 & 0 \\leq \\phi_{k} \\leq \\phi_{\\max} \\quad \\forall k = 2,\\, \\ldots,\\, K\\\\
 & \\phi_{k+1} \\leq \\phi_{k} \\quad \\forall k = 2,\\, \\ldots,\\, K - 1\\\\
 & \\theta_{t+1} \\geq \\theta_{t} \\quad \\forall t = 1,\\, \\ldots,\\, T - 1\\,.
\\end{align}
```

Where:

  - $(math_dict[:theta_owa])
  - $(math_dict[:W_lmom])
  - $(math_dict[:omega_ik_lmom])
  - $(math_dict[:phi_k_lmom])
  - $(math_dict[:phi_max_owa])
  - $(math_dict[:K_lmom])
  - $(math_dict[:T])

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    MaximumEntropy(;
        alg::EntropyFormulation = RelativeEntropy(),
    ) -> MaximumEntropy

Keywords correspond to the struct's fields.

# Examples

```jldoctest
julia> MaximumEntropy()
MaximumEntropy
  alg ┴ RelativeEntropy()
```

# Related

  - [`AbstractOrderedWeightsArrayAlgorithm`](@ref)
  - [`OWAJuMP`](@ref)
  - [`owa_l_moment_crm`](@ref)
  - [`owa_l_moment_crm_entropy`](@ref)

# References

  - $(ref_dict[:owa2]) Section 3.2, Equation 13.
"""
@concrete struct MaximumEntropy <: AbstractOrderedWeightsArrayAlgorithm
    """
    $(field_dict[:alg])
    """
    alg
    function MaximumEntropy(alg::EntropyFormulation)
        return new{typeof(alg)}(alg)
    end
end
function MaximumEntropy(; alg::EntropyFormulation = RelativeEntropy())::MaximumEntropy
    return MaximumEntropy(alg)
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the quadratic objectives of the L-moment programme of [`OWAJuMP`](@ref).

Each subtype minimises a sum of squares of the OWA weights. The parameter `T` is the type of the conic encoding of that sum, a second-order cone risk expression. [`owa_l_moment_crm_sumsq_obj`](@ref) dispatches on it.

# Related

  - [`AbstractOrderedWeightsArrayAlgorithm`](@ref)
  - [`MinimumSquaredDistance`](@ref)
  - [`MinimumSumSquares`](@ref)

# References

  - $(ref_dict[:owa2])
"""
abstract type SquaredOrderedWeightsArrayAlgorithm{T} <: AbstractOrderedWeightsArrayAlgorithm end
"""
    const UnionAllSOCRiskExpression = Union{SquaredSOCRiskExpression, RSOCRiskExpression, SOCRiskExpression}

The three conic encodings of the objective of a [`SquaredOrderedWeightsArrayAlgorithm`](@ref).

[`MinimumSquaredDistance`](@ref) and [`MinimumSumSquares`](@ref) accept each of them in `alg`. The three encodings give one minimiser, so the choice changes the model and not the OWA weights.

# Related

  - [`SquaredSOCRiskExpression`](@ref)
  - [`RSOCRiskExpression`](@ref)
  - [`SOCRiskExpression`](@ref)
  - [`UnionSOCRiskExpression`](@ref)
  - [`UnionRSOCSOCRiskExpression`](@ref)
"""
const UnionAllSOCRiskExpression = Union{SquaredSOCRiskExpression, RSOCRiskExpression,
                                        SOCRiskExpression}
"""
    const UnionSOCRiskExpression = Union{SquaredSOCRiskExpression, SOCRiskExpression}

The encodings that bound the objective norm with one second-order cone.

The methods of [`owa_l_moment_crm`](@ref) for these encodings write the row `t ≥ ‖v‖₂`. [`RSOCRiskExpression`](@ref) is not a member, because it writes a rotated cone.

# Related

  - [`SquaredSOCRiskExpression`](@ref)
  - [`SOCRiskExpression`](@ref)
  - [`UnionAllSOCRiskExpression`](@ref)
"""
const UnionSOCRiskExpression = Union{SquaredSOCRiskExpression, SOCRiskExpression}
"""
    const UnionRSOCSOCRiskExpression = Union{RSOCRiskExpression, SOCRiskExpression}

The encodings whose objective is linear in the cone variable `t`.

[`owa_l_moment_crm_sumsq_obj`](@ref) minimises `so * t` for these encodings. [`SquaredSOCRiskExpression`](@ref) is not a member, because it minimises `so * t^2`.

# Related

  - [`RSOCRiskExpression`](@ref)
  - [`SOCRiskExpression`](@ref)
  - [`UnionAllSOCRiskExpression`](@ref)
"""
const UnionRSOCSOCRiskExpression = Union{RSOCRiskExpression, SOCRiskExpression}
"""
$(DocStringExtensions.TYPEDEF)

Selects the smoothest OWA weights in the L-moment programme of [`OWAJuMP`](@ref).

The objective is the sum of the squared differences of adjacent OWA weights, so the weights change little from one order statistic to the next. Use [`MinimumSumSquares`](@ref) to keep the weights small instead.

`alg` selects the conic encoding of the objective, not the problem. [`SOCRiskExpression`](@ref) minimises ``\\lVert \\boldsymbol{\\theta}_{2:T} - \\boldsymbol{\\theta}_{1:T-1} \\rVert_{2}``, and [`SquaredSOCRiskExpression`](@ref) and [`RSOCRiskExpression`](@ref) minimise its square. The square root is strictly increasing, so the three encodings give one minimiser and return the same OWA weights to solver tolerance. In [`SecondMomentFormulation`](@ref), `alg` changes the units of the reported risk instead.

Equation 15 of [owa2](@cite) prints a maximum of this sum. The library minimises it, which is the convex problem that the name of the type states.

# Mathematical definition

```math
\\begin{align}
\\underset{\\boldsymbol{\\phi},\\, \\boldsymbol{\\theta}}{\\min} \\quad & \\sum\\limits_{t=1}^{T-1} \\left(\\theta_{t+1} - \\theta_{t}\\right)^{2}\\\\
\\text{s.t.} \\quad & \\boldsymbol{\\theta} = \\mathbf{W} \\boldsymbol{\\phi}\\\\
 & \\sum\\limits_{k=2}^{K} \\phi_{k} = 1\\\\
 & 0 \\leq \\phi_{k} \\leq \\phi_{\\max} \\quad \\forall k = 2,\\, \\ldots,\\, K\\\\
 & \\phi_{k+1} \\leq \\phi_{k} \\quad \\forall k = 2,\\, \\ldots,\\, K - 1\\\\
 & \\theta_{t+1} \\geq \\theta_{t} \\quad \\forall t = 1,\\, \\ldots,\\, T - 1\\,.
\\end{align}
```

Where:

  - $(math_dict[:theta_owa])
  - $(math_dict[:W_lmom])
  - $(math_dict[:omega_ik_lmom])
  - $(math_dict[:phi_k_lmom])
  - $(math_dict[:phi_max_owa])
  - $(math_dict[:K_lmom])
  - $(math_dict[:T])

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    MinimumSquaredDistance(;
        alg::UnionAllSOCRiskExpression = SOCRiskExpression(),
    ) -> MinimumSquaredDistance

Keywords correspond to the struct's fields.

# Examples

```jldoctest
julia> MinimumSquaredDistance()
MinimumSquaredDistance
  alg ┴ SOCRiskExpression()
```

# Related

  - [`SquaredOrderedWeightsArrayAlgorithm`](@ref)
  - [`OWAJuMP`](@ref)
  - [`owa_l_moment_crm`](@ref)
  - [`owa_l_moment_crm_sumsq_obj`](@ref)

# References

  - $(ref_dict[:owa2]) Section 3.2, Equation 15.
"""
struct MinimumSquaredDistance{__T_alg} <: SquaredOrderedWeightsArrayAlgorithm{__T_alg}
    """
    $(field_dict[:alg])
    """
    alg::__T_alg
    function MinimumSquaredDistance(alg::UnionAllSOCRiskExpression)
        return new{typeof(alg)}(alg)
    end
end
function MinimumSquaredDistance(;
                                alg::UnionAllSOCRiskExpression = SOCRiskExpression())::MinimumSquaredDistance
    return MinimumSquaredDistance(alg)
end
"""
$(DocStringExtensions.TYPEDEF)

Selects the OWA weights of least sum of squares in the L-moment programme of [`OWAJuMP`](@ref).

The objective is a ridge penalty on the OWA weights, so the solution spreads the weight mass over the order statistics and does not concentrate it. Use [`MinimumSquaredDistance`](@ref) to make the weights change smoothly instead.

`alg` selects the conic encoding of the objective, not the problem. [`SOCRiskExpression`](@ref) minimises ``\\lVert \\boldsymbol{\\theta} \\rVert_{2}``, and [`SquaredSOCRiskExpression`](@ref) and [`RSOCRiskExpression`](@ref) minimise its square. The square root is strictly increasing, so the three encodings give one minimiser and return the same OWA weights to solver tolerance. In [`SecondMomentFormulation`](@ref), `alg` changes the units of the reported risk instead.

# Mathematical definition

```math
\\begin{align}
\\underset{\\boldsymbol{\\phi},\\, \\boldsymbol{\\theta}}{\\min} \\quad & \\sum\\limits_{t=1}^{T} \\theta_{t}^{2}\\\\
\\text{s.t.} \\quad & \\boldsymbol{\\theta} = \\mathbf{W} \\boldsymbol{\\phi}\\\\
 & \\sum\\limits_{k=2}^{K} \\phi_{k} = 1\\\\
 & 0 \\leq \\phi_{k} \\leq \\phi_{\\max} \\quad \\forall k = 2,\\, \\ldots,\\, K\\\\
 & \\phi_{k+1} \\leq \\phi_{k} \\quad \\forall k = 2,\\, \\ldots,\\, K - 1\\\\
 & \\theta_{t+1} \\geq \\theta_{t} \\quad \\forall t = 1,\\, \\ldots,\\, T - 1\\,.
\\end{align}
```

Where:

  - $(math_dict[:theta_owa])
  - $(math_dict[:W_lmom])
  - $(math_dict[:omega_ik_lmom])
  - $(math_dict[:phi_k_lmom])
  - $(math_dict[:phi_max_owa])
  - $(math_dict[:K_lmom])
  - $(math_dict[:T])

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    MinimumSumSquares(;
        alg::UnionAllSOCRiskExpression = SOCRiskExpression(),
    ) -> MinimumSumSquares

Keywords correspond to the struct's fields.

# Examples

```jldoctest
julia> MinimumSumSquares()
MinimumSumSquares
  alg ┴ SOCRiskExpression()
```

# Related

  - [`SquaredOrderedWeightsArrayAlgorithm`](@ref)
  - [`OWAJuMP`](@ref)
  - [`owa_l_moment_crm`](@ref)
  - [`owa_l_moment_crm_sumsq_obj`](@ref)

# References

  - $(ref_dict[:owa2]) Section 3.2, Equation 14.
"""
struct MinimumSumSquares{__T_alg} <: SquaredOrderedWeightsArrayAlgorithm{__T_alg}
    """
    $(field_dict[:alg])
    """
    alg::__T_alg
    function MinimumSumSquares(alg::UnionAllSOCRiskExpression)
        return new{typeof(alg)}(alg)
    end
end
function MinimumSumSquares(;
                           alg::UnionAllSOCRiskExpression = SOCRiskExpression())::MinimumSumSquares
    return MinimumSumSquares(alg)
end
"""
$(DocStringExtensions.TYPEDEF)

Sets the risk aversion coefficients of an L-moment OWA weight vector to the normalised constant relative risk aversion coefficients of `g`.

Equation 12 of [owa2](@cite) states the coefficients. The library divides them by their sum, which that equation suggests. It also replaces each OWA weight by the largest weight up to its position, so the vector is nondecreasing and the risk measure is convex. [`ncrra_weights`](@ref) computes the vector, and [`OWAJuMP`](@ref) falls back to it with `g = 0.5` when its programme fails.

# Mathematical definition

```math
\\begin{align}
\\tilde{\\phi}_{k} &= \\dfrac{1}{k!} \\prod\\limits_{j=0}^{k-2} \\left(\\gamma + j\\right) \\quad \\forall k = 2,\\, \\ldots,\\, K\\\\
\\phi_{k} &= \\dfrac{\\tilde{\\phi}_{k}}{\\sum_{j=2}^{K} \\tilde{\\phi}_{j}}\\\\
\\boldsymbol{\\vartheta} &= \\mathbf{W} \\boldsymbol{\\phi}\\\\
\\eta_{t} &= \\max\\limits_{s \\leq t} \\vartheta_{s} \\quad \\forall t = 1,\\, \\ldots,\\, T\\,.
\\end{align}
```

Where:

  - $(math_dict[:gamma_crra])
  - ``\\tilde{\\phi}_{k}``: Coefficient of the ``k``-th L-moment before the normalisation.
  - $(math_dict[:phi_k_lmom])
  - $(math_dict[:W_lmom])
  - $(math_dict[:omega_ik_lmom])
  - ``\\boldsymbol{\\vartheta}``: Combination of the signed L-moment weights, ``T \\times 1``. It need not be nondecreasing.
  - $(math_dict[:eta_owa])
  - $(math_dict[:K_lmom])
  - $(math_dict[:T])

The coefficients sum to one, and the OWA weights do not. Each L-moment weight vector of order two or more sums to zero, so ``\\boldsymbol{\\vartheta}`` sums to zero, and the running maximum can only raise that sum.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    NormalisedConstantRelativeRiskAversion(;
        g::Number = 0.5,
    ) -> NormalisedConstantRelativeRiskAversion

Keywords correspond to the struct's fields.

## Validation

  - `0 < g < 1`.

# Examples

```jldoctest
julia> NormalisedConstantRelativeRiskAversion()
NormalisedConstantRelativeRiskAversion
  g ┴ Float64: 0.5
```

# Related

  - [`AbstractOrderedWeightsArrayEstimator`](@ref)
  - [`ncrra_weights`](@ref)
  - [`owa_l_moment_crm`](@ref)

# References

  - $(ref_dict[:owa2]) Section 3.2, Equation 12.
"""
@concrete struct NormalisedConstantRelativeRiskAversion <:
                 AbstractOrderedWeightsArrayEstimator
    """
    $(field_dict[:g_rm])
    """
    g
    function NormalisedConstantRelativeRiskAversion(g::Number)
        assert_unit_interval(g, :g)
        return new{typeof(g)}(g)
    end
end
function NormalisedConstantRelativeRiskAversion(;
                                                g::Number = 0.5)::NormalisedConstantRelativeRiskAversion
    return NormalisedConstantRelativeRiskAversion(g)
end
"""
$(DocStringExtensions.TYPEDEF)

Solves a programme for the risk aversion coefficients of an L-moment OWA weight vector.

`alg` selects the objective, and every objective solves over the same feasible set. [`owa_l_moment_crm`](@ref) states the programme. `sc` scales the rows and `so` scales the objective, and neither changes the solution. A stated scale wins. When a scale is `nothing`, the objective gives it through [`owa_constraint_scale`](@ref) and [`owa_objective_scale`](@ref). So the default `so` is `1e-3` under [`MaximumEntropy`](@ref), which needs a small `so` to solve, as its docstring states, and `1.0` under the other objectives.

When the solver fails, [`owa_model_solve`](@ref) warns and returns the weights of `NormalisedConstantRelativeRiskAversion(; g = 0.5)`. The programme is infeasible for some `max_phi` and some orders: the coefficients sum to one and each is at most `max_phi`, and the OWA weights must be nondecreasing. At `k = 2` it is always infeasible, because its one coefficient must equal one. The fallback then returns the weights of the second L-moment, which is the only answer whose coefficients sum to one. At `k = 3` with the default `max_phi = 0.5`, the rows leave the one choice ``\\boldsymbol{\\phi} = (0.5, 0.5)``, and its OWA weights decrease near the largest return, so the programme is infeasible too.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    OWAJuMP(;
        slv::Slv_VecSlv,
        max_phi::Number = 0.5,
        sc::Option{<:Number} = nothing,
        so::Option{<:Number} = nothing,
        alg::AbstractOrderedWeightsArrayAlgorithm = MaximumEntropy(),
    ) -> OWAJuMP

Keyword arguments correspond to the struct's fields.

## Validation

  - `!isempty(slv)`.
  - `0 < max_phi < 1`.
  - If `sc` is not `nothing`, `isfinite(sc)` and `sc > 0`.
  - If `so` is not `nothing`, `isfinite(so)` and `so > 0`.

# Examples

```jldoctest
julia> OWAJuMP(; slv = Solver(; solver = nothing))
OWAJuMP
      slv ┼ Solver
          │          name ┼ String: ""
          │        solver ┼ nothing
          │      settings ┼ nothing
          │     check_sol ┼ @NamedTuple{}: NamedTuple()
          │   add_bridges ┴ Bool: true
  max_phi ┼ Float64: 0.5
       sc ┼ nothing
       so ┼ nothing
      alg ┼ MaximumEntropy
          │   alg ┴ RelativeEntropy()
```

# Related

  - [`AbstractOrderedWeightsArrayEstimator`](@ref)
  - [`AbstractOrderedWeightsArrayAlgorithm`](@ref)
  - [`owa_l_moment_crm`](@ref)
  - [`owa_model_setup`](@ref)
  - [`owa_model_solve`](@ref)
  - [`Solver`](@ref)
  - [`Slv_VecSlv`](@ref)

# References

  - $(ref_dict[:owa2]) Section 3.2, Equations 13 to 15.
"""
@concrete struct OWAJuMP <: AbstractOrderedWeightsArrayEstimator
    """
    $(field_dict[:slv])
    """
    slv
    """
    $(field_dict[:max_phi])
    """
    max_phi
    """
    $(field_dict[:sc])
    """
    sc
    """
    $(field_dict[:so])
    """
    so
    """
    $(field_dict[:alg])
    """
    alg
    function OWAJuMP(slv::Slv_VecSlv, max_phi::Number, sc::Option{<:Number},
                     so::Option{<:Number}, alg::AbstractOrderedWeightsArrayAlgorithm)
        if isa(slv, VecSlv)
            @argcheck(!isempty(slv), IsEmptyError("slv cannot be empty"))
        end
        assert_unit_interval(max_phi, :max_phi)
        assert_nonempty_gt0_finite_val(sc, :sc)
        assert_nonempty_gt0_finite_val(so, :so)
        return new{typeof(slv), typeof(max_phi), typeof(sc), typeof(so), typeof(alg)}(slv,
                                                                                      max_phi,
                                                                                      sc,
                                                                                      so,
                                                                                      alg)
    end
end
function OWAJuMP(; slv::Slv_VecSlv, max_phi::Number = 0.5, sc::Option{<:Number} = nothing,
                 so::Option{<:Number} = nothing,
                 alg::AbstractOrderedWeightsArrayAlgorithm = MaximumEntropy())::OWAJuMP
    return OWAJuMP(slv, max_phi, sc, so, alg)
end
"""
    owa_constraint_scale(sc::Option{<:Number}, alg::AbstractOrderedWeightsArrayAlgorithm)

Return the constraint scale of the L-moment programme of [`OWAJuMP`](@ref).

A stated `sc` wins. When `sc` is `nothing`, the objective `alg` gives the scale, so each objective can set the value that its programme solves at. Every objective gives `1.0` now.

# Arguments

  - `sc`: The `sc` field of [`OWAJuMP`](@ref).
  - `alg`: The objective of the programme.

# Returns

  - `sc::Number`: The constraint scale.

# Examples

```jldoctest
julia> PortfolioOptimisers.owa_constraint_scale(nothing, MaximumEntropy())
1.0

julia> PortfolioOptimisers.owa_constraint_scale(2.0, MaximumEntropy())
2.0
```

# Related

  - [`OWAJuMP`](@ref)
  - [`AbstractOrderedWeightsArrayAlgorithm`](@ref)
  - [`owa_objective_scale`](@ref)
  - [`owa_model_setup`](@ref)
"""
function owa_constraint_scale(sc::Number, ::AbstractOrderedWeightsArrayAlgorithm)
    return sc
end
function owa_constraint_scale(::Nothing, ::AbstractOrderedWeightsArrayAlgorithm)
    return 1.0
end
"""
    owa_objective_scale(so::Option{<:Number}, alg::AbstractOrderedWeightsArrayAlgorithm)

Return the objective scale of the L-moment programme of [`OWAJuMP`](@ref).

A stated `so` wins. When `so` is `nothing`, the objective `alg` gives the scale, so each objective can set the value that its programme solves at. [`MaximumEntropy`](@ref) gives `1e-3`, and its docstring states why. The other objectives give `1.0`.

# Arguments

  - `so`: The `so` field of [`OWAJuMP`](@ref).
  - `alg`: The objective of the programme.

# Returns

  - `so::Number`: The objective scale.

# Examples

```jldoctest
julia> PortfolioOptimisers.owa_objective_scale(nothing, MaximumEntropy())
0.001

julia> PortfolioOptimisers.owa_objective_scale(nothing, MinimumSumSquares())
1.0

julia> PortfolioOptimisers.owa_objective_scale(2.0, MaximumEntropy())
2.0
```

# Related

  - [`OWAJuMP`](@ref)
  - [`AbstractOrderedWeightsArrayAlgorithm`](@ref)
  - [`MaximumEntropy`](@ref)
  - [`owa_constraint_scale`](@ref)
  - [`owa_l_moment_crm_entropy`](@ref)
  - [`owa_l_moment_crm_sumsq_obj`](@ref)
"""
function owa_objective_scale(so::Number, ::AbstractOrderedWeightsArrayAlgorithm)
    return so
end
function owa_objective_scale(::Nothing, ::AbstractOrderedWeightsArrayAlgorithm)
    return 1.0
end
function owa_objective_scale(::Nothing, ::MaximumEntropy)
    return 1e-3
end
"""
    ncrra_coefficients(F::Type, M::Integer, g::Number = 0.5)

Compute the `M` normalised constant relative risk aversion coefficients of `g`.

Coefficient `j` is that of the L-moment of order `j + 1`. The coefficients depend on `g` and `M` alone, and not on the number of observations. [`ncrra_weights`](@ref) states them.

# Arguments

  - `F`: Type of the coefficients.
  - `M`: Number of coefficients.
  - `g`: Relative risk aversion.

# Returns

  - `phis::VecNum`: The coefficients, which sum to one.

# Related

  - [`NormalisedConstantRelativeRiskAversion`](@ref)
  - [`ncrra_weights`](@ref)
  - [`owa_moment_coefficients`](@ref)

# References

  - $(ref_dict[:owa2]) Section 3.2, Equation 12.
"""
function ncrra_coefficients(F::Type, M::Integer, g::Number = 0.5)
    phis = Vector{F}(undef, M)
    e = 1
    for i in eachindex(phis)
        e *= g + i - 1
        phis[i] = e / factorial(i + 1)
    end
    phis ./= sum(phis)
    return phis
end
"""
    ncrra_weights(weights::MatNum, g::Number = 0.5)

Compute the OWA weight vector of the normalised constant relative risk aversion coefficients of `g`.

Column `j` of `weights` takes the coefficient of the L-moment of order `j + 1`, so the columns of the signed L-moment weight matrix give the vector that [`NormalisedConstantRelativeRiskAversion`](@ref) states. The coefficients sum to one, and the returned weights do not. The returned vector is the running maximum of a combination of the columns, so its sum is at least the same combination of the column sums.

# Mathematical definition

```math
\\begin{align}
\\tilde{\\phi}_{j} &= \\dfrac{1}{(j + 1)!} \\prod\\limits_{i=0}^{j-1} \\left(\\gamma + i\\right) \\quad \\forall j = 1,\\, \\ldots,\\, M\\\\
\\phi_{j} &= \\dfrac{\\tilde{\\phi}_{j}}{\\sum_{i=1}^{M} \\tilde{\\phi}_{i}}\\\\
\\boldsymbol{\\vartheta} &= \\mathbf{V} \\boldsymbol{\\phi}\\\\
\\eta_{t} &= \\max\\limits_{s \\leq t} \\vartheta_{s} \\quad \\forall t = 1,\\, \\ldots,\\, T\\,.
\\end{align}
```

Where:

  - $(math_dict[:gamma_crra])
  - ``\\mathbf{V}``: The matrix `weights`, ``T \\times M``.
  - ``\\tilde{\\phi}_{j}``, ``\\phi_{j}``: Coefficient of column ``j`` before and after the normalisation.
  - ``\\boldsymbol{\\vartheta}``: Combination of the columns of ``\\mathbf{V}``, ``T \\times 1``.
  - $(math_dict[:eta_owa])

# Algorithm

 1. Compute `phis`, one coefficient for each column of `weights`, with [`ncrra_coefficients`](@ref).
 2. Compute the combination `a = weights * phis`.
 3. Set `w[i]` to the largest entry of `a[1:i]`, for each `i`.

# Arguments

  - `weights`: Matrix ``T \\times M`` of signed L-moment weights, one column for each order from two up.
  - `g`: Relative risk aversion.

# Returns

  - `w::VecNum`: Nondecreasing vector of OWA weights of length `size(weights, 1)`.

# Examples

```jldoctest
julia> w = [1.0 0.5; 0.5 1.0]
2×2 Matrix{Float64}:
 1.0  0.5
 0.5  1.0

julia> PortfolioOptimisers.ncrra_weights(w, 0.5)
2-element Vector{Float64}:
 0.8333333333333333
 0.8333333333333333
```

# Related

  - [`NormalisedConstantRelativeRiskAversion`](@ref)
  - [`ncrra_coefficients`](@ref)
  - [`owa_l_moment_crm`](@ref)
  - [`MatNum`](@ref)

# References

  - $(ref_dict[:owa2]) Section 3.2, Equation 12.
"""
function ncrra_weights(weights::MatNum, g::Number = 0.5)
    a = weights * ncrra_coefficients(eltype(weights), size(weights, 2), g)
    w = similar(a)
    w[1] = a[1]
    for i in 2:length(a)
        w[i] = max(w[i - 1], a[i])
    end
    return w
end
"""
    owa_model_setup(method::OWAJuMP, weights::MatNum)

Build the feasible set of the L-moment programme of [`OWAJuMP`](@ref) in a new JuMP model.

The model holds the risk aversion coefficients `phi` and the OWA weights `theta`, and the rows that every objective of [`AbstractOrderedWeightsArrayAlgorithm`](@ref) shares. It has no objective and no optimiser. [`owa_l_moment_crm`](@ref) adds the objective, and [`owa_model_solve`](@ref) solves the model.

# JuMP formulation

## Variables

  - `theta`: Created, the OWA weights ``\\boldsymbol{\\theta}``, ``T \\times 1``.
  - `phi`: Created, the risk aversion coefficients ``\\boldsymbol{\\phi}``, ``(K - 1) \\times 1``.

## Constraints

Every row is registered under no name.

  - ``s_c \\boldsymbol{\\phi} \\geq 0``.
  - ``s_c (\\boldsymbol{\\phi} - \\phi_{\\max}) \\leq 0``.
  - ``s_c \\left(\\sum_{k=2}^{K} \\phi_{k} - 1\\right) = 0``.
  - ``s_c (\\boldsymbol{\\theta} - \\mathbf{W} \\boldsymbol{\\phi}) = 0``.
  - ``s_c (\\phi_{k+1} - \\phi_{k}) \\leq 0`` for ``k = 2, \\ldots, K - 1``.
  - ``s_c (\\theta_{t+1} - \\theta_{t}) \\geq 0`` for ``t = 1, \\ldots, T - 1``.

Where:

  - $(math_dict[:sc_scale]) [`owa_constraint_scale`](@ref) gives it from the `sc` field of `method`.
  - $(math_dict[:theta_owa])
  - $(math_dict[:phi_k_lmom])
  - $(math_dict[:phi_max_owa])
  - $(math_dict[:W_lmom]) It is the matrix `weights`.
  - $(math_dict[:omega_ik_lmom])
  - $(math_dict[:K_lmom])
  - $(math_dict[:T])

# Arguments

  - `method`: Programme of the coefficients. The function reads `max_phi`, `sc` and `alg`.
  - `weights`: Signed L-moment weight matrix ``T \\times (K - 1)``.

# Returns

  - `model::JuMP.Model`: The model of the feasible set.

# Related

  - [`OWAJuMP`](@ref)
  - [`MatNum`](@ref)
  - [`owa_l_moment_crm`](@ref)
  - [`owa_model_solve`](@ref)

# References

  - $(ref_dict[:owa2]) Section 3.2, Equations 13 to 15.
"""
function owa_model_setup(method::OWAJuMP, weights::MatNum)
    T, N = size(weights)
    model = JuMP.Model()
    max_phi = method.max_phi
    sc = owa_constraint_scale(method.sc, method.alg)
    JuMP.@variable(model, theta[1:T])
    JuMP.@variable(model, phi[1:N])
    JuMP.@constraint(model, sc * phi >= 0)
    JuMP.@constraint(model, sc * (phi .- max_phi) <= 0)
    JuMP.@constraint(model, sc * (sum(phi) - 1) == 0)
    JuMP.@constraint(model, sc * (theta - weights * phi) == 0)
    JuMP.@constraint(model, sc * (phi[2:end] - phi[1:(end - 1)]) <= 0)
    JuMP.@constraint(model, sc * (theta[2:end] - theta[1:(end - 1)]) >= 0)
    return model
end
"""
    owa_model_solve(model::JuMP.Model, method::OWAJuMP, weights::MatNum)

Solve the L-moment programme in `model`, and return its OWA weights.

The returned weights are the value of the variable `theta`, which [`owa_model_setup`](@ref) holds equal to `weights * phi`. The model holds the coefficients `phi` to a sum of one, not `theta`.

The programme is infeasible for some combinations of the sample size, the highest order and `max_phi`, and the function then returns the fallback. These are the cases with the default `max_phi = 0.5`, measured with a linear programme that maximises the smallest step of the OWA weights:

  - At the highest order `2` it is always infeasible, because the one coefficient must equal one, and `max_phi < 1`.
  - At the highest order `3` the rows leave the one choice ``\\boldsymbol{\\phi} = (0.5, 0.5)``, and its OWA weights decrease near the largest return. It is infeasible at every sample size measured: 3 to 300, 1000 and 5000 observations.
  - At the highest order `4` it is infeasible up to 21 observations, and feasible at every sample size measured from 22 to 80, 100 and 1000 observations.
  - At each highest order `k` from `5` to `8` it is feasible at every sample size measured, from `k` to 80 observations.

# Algorithm

 1. Optimise `model` with the solvers of `method.slv`, through [`optimise_JuMP_model!`](@ref).
 2. If the solve succeeds, return `w`, the value of `model[:theta]`.
 3. Otherwise, warn, and return `w = ncrra_weights(weights, 0.5)`.

# Arguments

  - `model`: Model of the programme, with its objective set.
  - `method`: Programme of the coefficients. The function reads `slv`.
  - `weights`: Signed L-moment weight matrix ``T \\times (K - 1)``, for the fallback.

# Returns

  - `w::VecNum`: Vector of OWA weights of length `size(weights, 1)`.

# Related

  - [`OWAJuMP`](@ref)
  - [`MatNum`](@ref)
  - [`owa_model_setup`](@ref)
  - [`ncrra_weights`](@ref)

# References

  - $(ref_dict[:owa2])
"""
function owa_model_solve(model::JuMP.Model, method::OWAJuMP, weights::MatNum)
    slv = method.slv
    return if optimise_JuMP_model!(model, slv).success
        w = JuMP.value.(model[:theta])
    else
        @warn("Type: $method\nReverting to ncrra_weights.", maxlog = log_limit(:warn),
              _id = @log_id(typeof(method)))
        w = ncrra_weights(weights, 0.5)
    end
end
"""
    owa_l_moment_crm(method::AbstractOrderedWeightsArrayEstimator, weights::MatNum)

Combine the columns of a signed L-moment weight matrix into one OWA weight vector, with the risk aversion coefficients that `method` finds.

[`NormalisedConstantRelativeRiskAversion`](@ref) states the coefficients in closed form, through [`ncrra_weights`](@ref). [`OWAJuMP`](@ref) builds the programme with [`owa_l_moment_model`](@ref), and solves it with [`owa_model_solve`](@ref). The docstrings of [`MaximumEntropy`](@ref), [`MinimumSquaredDistance`](@ref) and [`MinimumSumSquares`](@ref) state the three programmes.

# Algorithm

For an [`OWAJuMP`](@ref) `method`:

 1. Build `model`, the programme with its objective, with [`owa_l_moment_model`](@ref).
 2. Solve `model` and return its OWA weights, with [`owa_model_solve`](@ref).

# Arguments

  - `method`: Estimator of the risk aversion coefficients.
  - `weights`: Signed L-moment weight matrix ``T \\times (K - 1)``. Column `k - 1` holds the weights of the L-moment of order `k`, times ``(-1)^{k}``.

# Returns

  - `w::VecNum`: Vector of OWA weights of length `size(weights, 1)`.

# Related

  - [`NormalisedConstantRelativeRiskAversion`](@ref)
  - [`OWAJuMP`](@ref)
  - [`MaximumEntropy`](@ref)
  - [`MinimumSquaredDistance`](@ref)
  - [`MinimumSumSquares`](@ref)
  - [`MatNum`](@ref)
  - [`ncrra_weights`](@ref)
  - [`owa_l_moment_model`](@ref)
  - [`owa_model_solve`](@ref)

# References

  - $(ref_dict[:owa2]) Section 3.2, Equations 11 to 15.
"""
function owa_l_moment_crm(method::NormalisedConstantRelativeRiskAversion, weights::MatNum)
    return ncrra_weights(weights, method.g)
end
function owa_l_moment_crm(method::OWAJuMP, weights::MatNum)
    return owa_model_solve(owa_l_moment_model(method, weights), method, weights)
end
"""
    owa_l_moment_model(method::OWAJuMP, weights::MatNum)

Build the L-moment programme of [`OWAJuMP`](@ref), with its objective, in a new JuMP model.

[`owa_model_setup`](@ref) builds the feasible set. The method then adds the variables, the rows and the objective of `method.alg`, with [`owa_l_moment_crm_entropy`](@ref) for [`MaximumEntropy`](@ref), and with [`owa_l_moment_crm_sumsq_obj`](@ref) otherwise. It does not solve the model.

# JuMP formulation

## Variables

  - `theta`: Read, the OWA weights that [`owa_model_setup`](@ref) creates.
  - `t`: Created under [`MinimumSquaredDistance`](@ref) and [`MinimumSumSquares`](@ref), the scalar that the cone bounds. Under [`MaximumEntropy`](@ref), [`owa_l_moment_crm_entropy`](@ref) creates it.

## Constraints

Every row is registered under no name. Under [`MaximumEntropy`](@ref) the method adds no row, and [`owa_l_moment_crm_entropy`](@ref) adds the cone rows of the entropy.

  - Under [`MinimumSquaredDistance`](@ref) with [`SOCRiskExpression`](@ref) or [`SquaredSOCRiskExpression`](@ref): ``(s_c t,\\, s_c \\boldsymbol{d}) \\in \\mathcal{K}_{2}``, which states ``t \\geq \\lVert \\boldsymbol{d} \\rVert_{2}``.
  - Under [`MinimumSquaredDistance`](@ref) with [`RSOCRiskExpression`](@ref): ``(s_c t,\\, s_c / 2,\\, s_c \\boldsymbol{d}) \\in \\mathcal{Q}_{r}``, which states ``t \\geq \\lVert \\boldsymbol{d} \\rVert_{2}^{2}``.
  - Under [`MinimumSumSquares`](@ref) with [`SOCRiskExpression`](@ref) or [`SquaredSOCRiskExpression`](@ref): ``(s_c t,\\, s_c \\boldsymbol{\\theta}) \\in \\mathcal{K}_{2}``, which states ``t \\geq \\lVert \\boldsymbol{\\theta} \\rVert_{2}``.
  - Under [`MinimumSumSquares`](@ref) with [`RSOCRiskExpression`](@ref): ``(s_c t,\\, s_c / 2,\\, s_c \\boldsymbol{\\theta}) \\in \\mathcal{Q}_{r}``, which states ``t \\geq \\lVert \\boldsymbol{\\theta} \\rVert_{2}^{2}``.

Where:

  - $(math_dict[:sc_scale]) [`owa_constraint_scale`](@ref) gives it from the `sc` field of `method`.
  - $(math_dict[:theta_owa])
  - ``\\boldsymbol{d}``: Differences of adjacent OWA weights, ``d_{t} = \\theta_{t+1} - \\theta_{t}`` for ``t = 1, \\ldots, T - 1``.
  - $(math_dict[:K_q_norm])
  - ``\\mathcal{Q}_{r} = \\{(u, v, \\boldsymbol{z}) : 2 u v \\geq \\lVert \\boldsymbol{z} \\rVert_{2}^{2},\\, u, v \\geq 0\\}``: Rotated second-order cone.
  - $(math_dict[:T])

# Arguments

  - `method`: Programme of the coefficients.
  - `weights`: Signed L-moment weight matrix ``T \\times (K - 1)``. Column `k - 1` holds the weights of the L-moment of order `k`, times ``(-1)^{k}``.

# Returns

  - `model::JuMP.Model`: The model of the programme.

# Related

  - [`OWAJuMP`](@ref)
  - [`MatNum`](@ref)
  - [`owa_l_moment_crm`](@ref)
  - [`owa_model_setup`](@ref)
  - [`owa_moment_coefficients`](@ref)

# References

  - $(ref_dict[:owa2]) Section 3.2, Equations 13 to 15.
"""
function owa_l_moment_model(method::OWAJuMP{<:Any, <:Any, <:Any, <:Any, <:MaximumEntropy},
                            weights::MatNum)
    model = owa_model_setup(method, weights)
    owa_l_moment_crm_entropy(method, model)
    return model
end
"""
    owa_l_moment_crm_entropy(method::OWAJuMP{<:Any, <:Any, <:Any, <:Any, <:MaximumEntropy},
                             model::JuMP.Model)

Add the entropy objective of the [`MaximumEntropy`](@ref) programme to `model`.

The method dispatches on the [`EntropyFormulation`](@ref) in `method.alg.alg`. It reads the risk aversion coefficients `phi`, adds the variable and the cone rows that bound their entropy, and sets the objective. It does not solve the model.

The two encodings state one problem. Under [`ExponentialConeEntropy`](@ref) the objective is the entropy less ``\\log s_c``, because the cones hold ``s_c \\phi_{k}`` and the coefficients sum to one. So the objective values differ when ``s_c \\neq 1``, and the maximiser does not. [`MaximumEntropy`](@ref) states why the programme needs a small ``s_o``.

# JuMP formulation

## Variables

  - `phi`: Read, the risk aversion coefficients ``\\boldsymbol{\\phi}`` that [`owa_model_setup`](@ref) creates.
  - `t`: Created. Under [`RelativeEntropy`](@ref) it is a scalar, and under [`ExponentialConeEntropy`](@ref) it is a vector ``(K - 1) \\times 1``.

## Constraints

Every row is registered under no name.

  - Under [`RelativeEntropy`](@ref): ``(s_c t,\\, s_c \\boldsymbol{1},\\, s_c \\boldsymbol{\\phi}) \\in \\mathcal{K}_{\\mathrm{rel}}``, which states ``t \\geq \\sum_{k=2}^{K} \\phi_{k} \\log \\phi_{k}``.
  - Under [`ExponentialConeEntropy`](@ref): ``(s_c t_{k},\\, s_c \\phi_{k},\\, 1) \\in \\mathcal{K}_{\\exp}`` for each ``k``, which states ``t_{k} \\leq -\\phi_{k} \\log(s_c \\phi_{k})``.

## Objective

  - Under [`RelativeEntropy`](@ref): `Max` of ``-s_o t``.
  - Under [`ExponentialConeEntropy`](@ref): `Max` of ``s_o \\sum_{k=2}^{K} t_{k}``.

Where:

  - $(math_dict[:phi_k_lmom])
  - $(math_dict[:theta_owa])
  - $(math_dict[:sc_scale]) [`owa_constraint_scale`](@ref) gives it from the `sc` field of `method`.
  - $(math_dict[:so_scale]) [`owa_objective_scale`](@ref) gives it from the `so` field of `method`.
  - ``\\mathcal{K}_{\\mathrm{rel}} = \\{(u, \\boldsymbol{v}, \\boldsymbol{z}) : u \\geq \\sum_{i} z_{i} \\log(z_{i} / v_{i}),\\, \\boldsymbol{v}, \\boldsymbol{z} \\geq 0\\}``: Relative entropy cone.
  - $(math_dict[:K_exp])
  - $(math_dict[:K_lmom])
  - $(math_dict[:T])

# Arguments

  - `method`: Programme of the coefficients, whose `alg` is a [`MaximumEntropy`](@ref).
  - `model::JuMP.Model`: Model of [`owa_l_moment_crm`](@ref), which holds the variable `phi`.

# Returns

  - `nothing`. The function changes `model` in place.

# Related

  - [`MaximumEntropy`](@ref)
  - [`EntropyFormulation`](@ref)
  - [`owa_model_setup`](@ref)
  - [`owa_l_moment_crm`](@ref)
  - [`owa_l_moment_crm_sumsq_obj`](@ref)

# References

  - $(ref_dict[:owa2])
"""
function owa_l_moment_crm_entropy(method::OWAJuMP{<:Any, <:Any, <:Any, <:Any,
                                                  <:MaximumEntropy{<:RelativeEntropy}},
                                  model::JuMP.Model)
    sc = owa_constraint_scale(method.sc, method.alg)
    so = owa_objective_scale(method.so, method.alg)
    phi = model[:phi]
    N = length(phi)
    ovec = range(sc, sc; length = N)
    JuMP.@variable(model, t)
    JuMP.@constraint(model,
                     [sc * t; ovec; sc * phi] in JuMP.MOI.RelativeEntropyCone(2 * N + 1))
    JuMP.@objective(model, Max, -so * t)
    return nothing
end
function owa_l_moment_crm_entropy(method::OWAJuMP{<:Any, <:Any, <:Any, <:Any,
                                                  <:MaximumEntropy{<:ExponentialConeEntropy}},
                                  model::JuMP.Model)
    sc = owa_constraint_scale(method.sc, method.alg)
    so = owa_objective_scale(method.so, method.alg)
    phi = model[:phi]
    N = length(phi)
    JuMP.@variable(model, t[1:N])
    JuMP.@constraint(model, [i = 1:N],
                     [sc * t[i], sc * phi[i], 1] in JuMP.MOI.ExponentialCone())
    JuMP.@objective(model, Max, so * sum(t))
    return nothing
end
"""
    owa_l_moment_crm_sumsq_obj(method::OWAJuMP{<:Any, <:Any, <:Any, <:Any,
                                               <:SquaredOrderedWeightsArrayAlgorithm},
                               model::JuMP.Model)

Set the objective of a [`SquaredOrderedWeightsArrayAlgorithm`](@ref) programme on `model`.

[`owa_l_moment_crm`](@ref) adds the cone row that bounds the variable `t`. This method sets the objective alone, and it dispatches on the [`SecondMomentFormulation`](@ref) that parameterises `method.alg`. It does not solve the model. The three encodings give one minimiser, so they return the same OWA weights to solver tolerance.

# JuMP formulation

## Variables

  - `t`: Read, the scalar that the cone row of the caller bounds.

## Objective

  - Under [`SOCRiskExpression`](@ref) or [`RSOCRiskExpression`](@ref): `Min` of ``s_o t``.
  - Under [`SquaredSOCRiskExpression`](@ref): `Min` of ``s_o t^{2}``, because the cone row of the caller bounds ``t`` by a norm, not by its square.

Where:

  - $(math_dict[:so_scale]) [`owa_objective_scale`](@ref) gives it from the `so` field of `method`.

# Arguments

  - `method`: Programme of the coefficients, whose `alg` is a [`MinimumSquaredDistance`](@ref) or a [`MinimumSumSquares`](@ref).
  - `model::JuMP.Model`: Model of [`owa_l_moment_crm`](@ref), which holds the variable `t` and its cone row.

# Returns

  - The objective function that the method sets on `model`. The function changes `model` in place.

# Related

  - [`MinimumSquaredDistance`](@ref)
  - [`MinimumSumSquares`](@ref)
  - [`SquaredOrderedWeightsArrayAlgorithm`](@ref)
  - [`owa_model_setup`](@ref)
  - [`owa_l_moment_crm`](@ref)
  - [`owa_l_moment_crm_entropy`](@ref)

# References

  - $(ref_dict[:owa2])
"""
function owa_l_moment_crm_sumsq_obj(method::OWAJuMP{<:Any, <:Any, <:Any, <:Any,
                                                    <:SquaredOrderedWeightsArrayAlgorithm{<:UnionRSOCSOCRiskExpression}},
                                    model::JuMP.Model)
    so = owa_objective_scale(method.so, method.alg)
    t = model[:t]
    JuMP.@objective(model, Min, so * t)
end
function owa_l_moment_crm_sumsq_obj(method::OWAJuMP{<:Any, <:Any, <:Any, <:Any,
                                                    <:SquaredOrderedWeightsArrayAlgorithm{<:SquaredSOCRiskExpression}},
                                    model::JuMP.Model)
    so = owa_objective_scale(method.so, method.alg)
    t = model[:t]
    JuMP.@objective(model, Min, so * t^2)
end
function owa_l_moment_model(method::OWAJuMP{<:Any, <:Any, <:Any, <:Any,
                                            <:MinimumSquaredDistance{<:UnionSOCRiskExpression}},
                            weights::MatNum)
    sc = owa_constraint_scale(method.sc, method.alg)
    model = owa_model_setup(method, weights)
    theta = model[:theta]
    JuMP.@variable(model, t)
    JuMP.@constraint(model,
                     [sc * t; sc * (theta[2:end] - theta[1:(end - 1)])] in
                     JuMP.SecondOrderCone())
    owa_l_moment_crm_sumsq_obj(method, model)
    return model
end
function owa_l_moment_model(method::OWAJuMP{<:Any, <:Any, <:Any, <:Any,
                                            <:MinimumSquaredDistance{<:RSOCRiskExpression}},
                            weights::MatNum)
    sc = owa_constraint_scale(method.sc, method.alg)
    model = owa_model_setup(method, weights)
    theta = model[:theta]
    JuMP.@variable(model, t)
    JuMP.@constraint(model,
                     [sc * t; sc * 0.5; sc * (theta[2:end] - theta[1:(end - 1)])] in
                     JuMP.RotatedSecondOrderCone())
    owa_l_moment_crm_sumsq_obj(method, model)
    return model
end
function owa_l_moment_model(method::OWAJuMP{<:Any, <:Any, <:Any, <:Any,
                                            <:MinimumSumSquares{<:UnionSOCRiskExpression}},
                            weights::MatNum)
    sc = owa_constraint_scale(method.sc, method.alg)
    model = owa_model_setup(method, weights)
    theta = model[:theta]
    JuMP.@variable(model, t)
    JuMP.@constraint(model, [sc * t; sc * theta] in JuMP.SecondOrderCone())
    owa_l_moment_crm_sumsq_obj(method, model)
    return model
end
function owa_l_moment_model(method::OWAJuMP{<:Any, <:Any, <:Any, <:Any,
                                            <:MinimumSumSquares{<:RSOCRiskExpression}},
                            weights::MatNum)
    sc = owa_constraint_scale(method.sc, method.alg)
    model = owa_model_setup(method, weights)
    theta = model[:theta]
    JuMP.@variable(model, t)
    JuMP.@constraint(model, [sc * t; sc * 0.5; sc * theta] in JuMP.RotatedSecondOrderCone())
    owa_l_moment_crm_sumsq_obj(method, model)
    return model
end
"""
    owa_gmd(T::Integer)

Compute the OWA weight vector of the Gini mean difference.

The weights rise linearly with the rank and sum to zero, so the risk is a dispersion and does not depend on the mean of the returns. [gmd](@citet) states the Gini mean difference, and Section 2.1 of [owa3](@cite) states its OWA weights.

# Mathematical definition

```math
\\begin{align}
\\eta_{t} &= \\dfrac{2 \\left(2 t - 1 - T\\right)}{T \\left(T - 1\\right)} \\quad \\forall t = 1,\\, \\ldots,\\, T\\\\
\\sum\\limits_{t=1}^{T} \\eta_{t} x_{(t)} &= \\dfrac{1}{T \\left(T - 1\\right)} \\sum\\limits_{i=1}^{T} \\sum\\limits_{j=1}^{T} \\left\\lvert x_{i} - x_{j} \\right\\rvert\\,.
\\end{align}
```

Where:

  - $(math_dict[:eta_owa])
  - $(math_dict[:x_t_asc])
  - $(math_dict[:xret])
  - $(math_dict[:T])

# Arguments

  - `T`: Number of observations, `T >= 2`.

# Validation

  - `T >= 2`. Raises a `DomainError`. The mean difference averages over the pairs of distinct observations, and one observation has none.

# Returns

  - `w::VecNum`: Vector of OWA weights of length `T`. It is a lazy range, and its entries sum to zero.

# Related

  - [`owa_cvar`](@ref)
  - [`owa_tg`](@ref)
  - [`OrderedWeightsArray`](@ref)
  - [`VecNum`](@ref)

# References

  - $(ref_dict[:gmd])
  - $(ref_dict[:owa1])
  - $(ref_dict[:owa3])
  - $(ref_dict[:cajas2025]) Section 7.2.1.2.
"""
function owa_gmd(T::Integer)
    @argcheck(T >= 2,
              DomainError(T,
                          "`T` is $T. The Gini mean difference averages over the pairs of distinct observations, so `T >= 2` must hold."))
    return (4 * (1:T) .- 2 * (T + 1)) / (T * (T - 1))
end
"""
    owa_cvar(T::Integer, alpha::Number = 0.05)

Compute the OWA weight vector of the conditional value at risk.

The weights put the mass ``-1`` on the ``\\alpha T`` smallest returns, so the risk is the mean loss of the worst ``\\alpha`` share of the sample. When ``\\alpha T`` is not an integer, the order statistic at the boundary takes the remaining fraction. At ``\\alpha = 1`` every weight is ``-1/T``, so the risk is the mean loss. At ``\\alpha = 0`` the smallest return takes the whole mass, so the risk is the largest loss and the vector is that of [`owa_wr`](@ref). The vector is nondecreasing and sums to ``-1``, and it gives the value of [`ConditionalValueatRisk`](@ref) with no observation weights.

# Mathematical definition

```math
\\begin{align}
k &= \\lfloor \\alpha T \\rfloor\\\\
\\eta_{t} &= \\begin{cases}
-\\dfrac{1}{\\alpha T} & t \\leq k\\\\
-1 + \\dfrac{k}{\\alpha T} & t = k + 1\\\\
0 & t > k + 1
\\end{cases}\\\\
\\sum\\limits_{t=1}^{T} \\eta_{t} x_{(t)} &= -\\dfrac{1}{\\alpha T} \\left(\\sum\\limits_{t=1}^{k} x_{(t)} + \\left(\\alpha T - k\\right) x_{(k+1)}\\right)\\,.
\\end{align}
```

Where:

  - $(math_dict[:alpha_rm])
  - ``k``: Number of order statistics that the tail holds in full.
  - $(math_dict[:eta_owa])
  - $(math_dict[:x_t_asc])
  - $(math_dict[:xret])
  - $(math_dict[:T])

# Arguments

  - `T`: Number of observations.
  - `alpha`: Significance level, the share of the sample in the tail.

# Validation

  - `0 <= alpha <= 1`.

# Returns

  - `w::VecNum`: Vector of OWA weights of length `T`.

# Related

  - [`owa_wcvar`](@ref)
  - [`owa_tg`](@ref)
  - [`VecNum`](@ref)

# References

  - $(ref_dict[:cvar])
  - $(ref_dict[:owa1])
  - $(ref_dict[:cajas2025]) Section 7.2.2.4.
"""
function owa_cvar(T::Integer, alpha::Number = 0.05)
    assert_closed_unit_interval(alpha, :alpha)
    k = floor(Int, T * alpha)
    # The weight of an order statistic in the tail sets the element type, so an integer
    # level of one gives a vector of fractions.
    v = -one(alpha) / (T * alpha)
    w = zeros(typeof(v), T)
    w[1:k] .= v
    # At `alpha = 1` the tail holds the whole sample, and no order statistic takes the rest. At
    # `alpha = 0` no order statistic takes `v`, and the smallest return takes the whole mass.
    if k < T
        w[k + 1] = -one(alpha) - sum(@view(w[1:k]))
    end
    return w
end
"""
$(DocStringExtensions.TYPEDEF)

Builds the OWA weight vector of the conditional value at risk at level `alpha`.

Called as `r(T)`, it returns [`owa_cvar`](@ref)`(T, alpha)`, whose docstring states the closed form. A Calibration Rule in `alpha` resolves against the prior before the call.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    OrderedWeightsArrayConditionalValueatRisk(;
        alpha::Num_SigCal = 0.05
    ) -> OrderedWeightsArrayConditionalValueatRisk

Keywords correspond to the struct's fields.

## Validation

  - $(val_dict[:alpha_tail0])

# Examples

```jldoctest
julia> OrderedWeightsArrayConditionalValueatRisk()
OrderedWeightsArrayConditionalValueatRisk
  alpha ┴ Float64: 0.05
```

# Related

  - [`AbstractOrderedWeightsArrayFunction`](@ref)
  - [`owa_cvar`](@ref)
  - [`OWA_Func_VecNum`](@ref)

# References

  - $(ref_dict[:cvar])
  - $(ref_dict[:owa1])
  - $(ref_dict[:cajas2025]) Section 7.2.2.4.
"""
@concrete struct OrderedWeightsArrayConditionalValueatRisk <:
                 AbstractOrderedWeightsArrayFunction
    """
    $(field_dict[:alpha])
    """
    alpha
    function OrderedWeightsArrayConditionalValueatRisk(alpha::Num_SigCal)
        assert_closed_unit_interval(alpha, :alpha)
        return new{typeof(alpha)}(alpha)
    end
end
function OrderedWeightsArrayConditionalValueatRisk(; alpha::Num_SigCal = 0.05)
    return OrderedWeightsArrayConditionalValueatRisk(alpha)
end
# Calibration slots — see `calibration_slots`.
calibration_slots(x::OrderedWeightsArrayConditionalValueatRisk) = (; alpha = x.alpha)
function (r::OrderedWeightsArrayConditionalValueatRisk)(T::Integer)
    return owa_cvar(T, r.alpha)
end
"""
    owa_wcvar(T::Integer, alphas::VecNum, weights::VecNum)

Compute the OWA weight vector of a weighted sum of conditional values at risk.

The vector sums to minus the sum of `weights`. Section 2.1 of [owa3](@cite) states it with weights that sum to one, and the function does not check that sum. A negative weight can make the vector decrease, and the risk measure is then not convex.

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{\\eta} &= \\sum\\limits_{j=1}^{J} p_{j} \\boldsymbol{\\eta}^{\\mathrm{CVaR}}(\\alpha_{j})\\,.
\\end{align}
```

Where:

  - $(math_dict[:eta_owa])
  - $(math_dict[:eta_cvar])
  - ``\\alpha_{j}``, ``p_{j}``: The ``j``-th entries of `alphas` and `weights`.
  - ``J``: Number of levels, `length(alphas)`.

# Arguments

  - `T`: Number of observations.
  - `alphas`: Vector of significance levels, each in ``[0, 1]``.
  - `weights`: Vector of the weight of each level.

# Validation

  - `length(alphas) == length(weights)`. Raises a `DimensionMismatch`.
  - Each entry of `alphas` satisfies `0 <= alpha <= 1`, through [`owa_cvar`](@ref).

# Returns

  - `w::VecNum`: Vector of OWA weights of length `T`.

# Related

  - [`owa_cvar`](@ref)
  - [`owa_tg`](@ref)
  - [`VecNum`](@ref)

# References

  - $(ref_dict[:owa3]) Section 2.1.
"""
function owa_wcvar(T::Integer, alphas::VecNum, weights::VecNum)
    @argcheck(length(alphas) == length(weights),
              DimensionMismatch("`alphas` has $(length(alphas)) levels and `weights` has $(length(weights)) entries. Each level needs one weight."))
    w = zeros(promote_type(eltype(alphas), eltype(weights)), T)
    for (i, j) in zip(alphas, weights)
        w .+= owa_cvar(T, i) * j
    end
    return w
end
"""
    owa_tg(T::Integer; alpha_i::Number = 1e-4, alpha::Number = 0.05, a_sim::Integer = 100)

Compute the OWA weight vector of the tail Gini, as a weighted sum of conditional values at risk.

Section 2.1 of [owa3](@cite) states the tail Gini weights as this weighted sum, over a grid of levels from zero to `alpha`. The library starts the grid at `alpha_i`, which is positive by default. An `alpha_i` of zero starts it at the largest loss, with the quadrature weight zero. The quadrature weights sum to one, so the vector sums to ``-1``.

At `alpha = 0` the interval has no width. The tail Gini is then the largest loss, with the weights of [`owa_wr`](@ref), and the function does not read `alpha_i`. An `alpha` above zero and not above `alpha_i` raises, and `alpha = 0` does not.

# Mathematical definition

```math
\\begin{align}
\\alpha_{j} &= \\alpha_{i} + \\dfrac{j - 1}{m - 1} \\left(\\alpha - \\alpha_{i}\\right) \\quad \\forall j = 1,\\, \\ldots,\\, m\\\\
p_{1} &= \\dfrac{\\alpha_{1} \\alpha_{2}}{\\alpha_{m}^{2}}\\\\
p_{j} &= \\dfrac{\\left(\\alpha_{j+1} - \\alpha_{j-1}\\right) \\alpha_{j}}{\\alpha_{m}^{2}} \\quad \\forall j = 2,\\, \\ldots,\\, m - 1\\\\
p_{m} &= \\dfrac{\\alpha_{m} - \\alpha_{m-1}}{\\alpha_{m}}\\\\
\\boldsymbol{\\eta} &= \\sum\\limits_{j=1}^{m} p_{j} \\boldsymbol{\\eta}^{\\mathrm{CVaR}}(\\alpha_{j})\\,.
\\end{align}
```

Where:

  - ``\\alpha_{i}``, ``\\alpha``: The levels `alpha_i` and `alpha`, the two ends of the grid.
  - ``m``: Number of grid points, `a_sim`.
  - ``\\alpha_{j}``, ``p_{j}``: The ``j``-th level of the grid and its quadrature weight.
  - $(math_dict[:eta_owa])
  - $(math_dict[:eta_cvar])

# Arguments

  - `T`: Number of observations.
  - `alpha_i`: Inner level, the first point of the grid. Not read at `alpha = 0`.
  - `alpha`: Outer level, the last point of the grid.
  - `a_sim`: Number of grid points.

# Validation

  - `0 <= alpha_i < alpha <= 1`, or `alpha = 0`. Raises a `DomainError`.
  - `a_sim >= 2`. Raises a `DomainError`.

# Returns

  - `w::VecNum`: Vector of OWA weights of length `T`.

# Related

  - [`owa_cvar`](@ref)
  - [`owa_wcvar`](@ref)
  - [`VecNum`](@ref)

# References

  - $(ref_dict[:tgini])
  - $(ref_dict[:owa1])
  - $(ref_dict[:owa3]) Section 2.1.
  - $(ref_dict[:cajas2025]) Section 7.2.2.5.
"""
function owa_tg(T::Integer; alpha_i::Number = 1e-4, alpha::Number = 0.05,
                a_sim::Integer = 100)
    assert_tail_gini_levels(alpha_i, alpha)
    @argcheck(2 <= a_sim,
              DomainError(a_sim, "`a_sim` is $a_sim, and the grid needs `a_sim >= 2`."))
    return owa_wcvar(T, tail_gini_levels(alpha_i, alpha, a_sim)...)
end
"""
    assert_tail_gini_levels(alpha_i::Number, alpha::Number)
    assert_tail_gini_levels(alpha_i::Number, ::UnresolvedValue)

Assert that the tail Gini has a value at the inner level `alpha_i` and the outer level `alpha`.

A Calibration Rule in `alpha` states no value at construction. The second method then checks `alpha_i` alone, and the rebuild after the resolution checks the pair.

# Arguments

  - `alpha_i`: Inner level.
  - `alpha`: Outer level.

# Validation

  - `0 <= alpha_i < alpha <= 1`, or `alpha = 0`, where the measure does not read `alpha_i`. Otherwise a `DomainError` is raised.
  - `::UnresolvedValue`: `0 <= alpha_i < 1`. Otherwise a `DomainError` is raised.

# Returns

  - `nothing`.

# Related

  - [`owa_tg`](@ref)
  - [`OrderedWeightsArrayTailGini`](@ref)
"""
function assert_tail_gini_levels(alpha_i::Number, alpha::Number)::Nothing
    @argcheck(iszero(alpha) || zero(alpha_i) <= alpha_i < alpha <= one(alpha),
              DomainError((alpha_i, alpha),
                          "`alpha_i` is $alpha_i and `alpha` is $alpha. The tail Gini integrates the CVaR from the inner level `alpha_i` to the outer level `alpha`, so `0 <= alpha_i < alpha <= 1` must hold. At `alpha = 0` it is the largest loss, and `alpha_i` is not read."))
    return nothing
end
function assert_tail_gini_levels(alpha_i::Number, ::UnresolvedValue)::Nothing
    @argcheck(zero(alpha_i) <= alpha_i < one(alpha_i),
              DomainError(alpha_i, "0 <= alpha_i < 1 must hold. Got\nalpha_i => $alpha_i"))
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Compute the levels and the weights of the conditional values at risk whose sum is the tail Gini.

At `alpha = 0` the tail Gini is the largest loss, so the grid holds the level zero alone, with the weight one.

# Arguments

  - `alpha_i`: Inner level, where the grid starts. Not read at `alpha = 0`.
  - `alpha`: Outer level, where the grid ends.
  - `a_sim`: Number of levels of the grid.

# Returns

  - `alphas::VecNum`: Levels, in ascending order.
  - `w::VecNum`: Quadrature weight of each level. They sum to one.

# Related

  - [`owa_tg`](@ref)
  - [`owa_wcvar`](@ref)
  - [`owa_distortion`](@ref)
"""
function tail_gini_levels(alpha_i::Number, alpha::Number, a_sim::Integer)
    if iszero(alpha)
        # The type of the grid of a positive level, so that the return type does not change.
        a0 = zero(float(promote_type(typeof(alpha_i), typeof(alpha))))
        alphas = range(a0, a0; length = 1)
        return alphas, ones(eltype(alphas), 1)
    end
    alphas = range(alpha_i, alpha; length = a_sim)
    n = length(alphas)
    w = Vector{eltype(alphas)}(undef, n)
    w[1] = alphas[2] * alphas[1] / alphas[n]^2
    for i in 2:(n - 1)
        w[i] = (alphas[i + 1] - alphas[i - 1]) * alphas[i] / alphas[n]^2
    end
    w[n] = (alphas[n] - alphas[n - 1]) / alphas[n]
    return alphas, w
end
"""
$(DocStringExtensions.TYPEDEF)

Builds the OWA weight vector of the tail Gini at level `alpha`.

Called as `r(T)`, it returns [`owa_tg`](@ref)`(T; alpha_i, alpha, a_sim)`, whose docstring states the quadrature over the conditional values at risk. A Calibration Rule in `alpha` resolves against the prior before the call.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    OrderedWeightsArrayTailGini(;
        alpha_i::Number = 1e-4,
        alpha::Num_SigCal = 0.05,
        a_sim::Integer = 100
    ) -> OrderedWeightsArrayTailGini

Keywords correspond to the struct's fields.

## Validation

  - $(val_dict[:alpha_i_alpha])
  - $(val_dict[:a_sim_ge2])

# Examples

```jldoctest
julia> OrderedWeightsArrayTailGini()
OrderedWeightsArrayTailGini
  alpha_i ┼ Float64: 0.0001
    alpha ┼ Float64: 0.05
    a_sim ┴ Int64: 100
```

# Related

  - [`AbstractOrderedWeightsArrayFunction`](@ref)
  - [`owa_tg`](@ref)
  - [`OWA_Func_VecNum`](@ref)

# References

  - $(ref_dict[:tgini])
  - $(ref_dict[:owa1])
  - $(ref_dict[:owa3])
  - $(ref_dict[:cajas2025]) Section 7.2.2.5.
"""
@concrete struct OrderedWeightsArrayTailGini <: AbstractOrderedWeightsArrayFunction
    """
    $(field_dict[:alpha_i])
    """
    alpha_i
    """
    $(field_dict[:alpha])
    """
    alpha
    """
    $(field_dict[:a_sim])
    """
    a_sim
    function OrderedWeightsArrayTailGini(alpha_i::Number, alpha::Num_SigCal, a_sim::Integer)
        assert_tail_gini_levels(alpha_i, alpha)
        @argcheck(2 <= a_sim,
                  DomainError(a_sim, "`a_sim` is $a_sim, and the grid needs `a_sim >= 2`."))
        return new{typeof(alpha_i), typeof(alpha), typeof(a_sim)}(alpha_i, alpha, a_sim)
    end
end
function OrderedWeightsArrayTailGini(; alpha_i::Number = 1e-4, alpha::Num_SigCal = 0.05,
                                     a_sim::Integer = 100)
    return OrderedWeightsArrayTailGini(alpha_i, alpha, a_sim)
end
# Calibration slots — see `calibration_slots`. `alpha_i` is a starting point of the inner
# integration, not a quantity to estimate, so it is not one of them.
calibration_slots(x::OrderedWeightsArrayTailGini) = (; alpha = x.alpha)
function (r::OrderedWeightsArrayTailGini)(T::Integer)
    return owa_tg(T; alpha_i = r.alpha_i, alpha = r.alpha, a_sim = r.a_sim)
end
"""
    owa_wr(T::Integer)

Compute the OWA weight vector of the worst realisation.

The vector selects the smallest return with the weight ``-1``, so the risk is the largest loss of the sample. It gives the value of [`WorstRealisation`](@ref).

# Mathematical definition

```math
\\begin{align}
\\eta_{t} &= \\begin{cases}
-1 & t = 1\\\\
0 & t > 1
\\end{cases}\\\\
\\sum\\limits_{t=1}^{T} \\eta_{t} x_{(t)} &= -x_{(1)}\\,.
\\end{align}
```

Where:

  - $(math_dict[:eta_owa])
  - $(math_dict[:x_t_asc])
  - $(math_dict[:xret])
  - $(math_dict[:T])

# Arguments

  - `T`: Number of observations.

# Returns

  - `w::VecNum`: Vector of OWA weights of length `T`.

# Related

  - [`owa_rg`](@ref)
  - [`WorstRealisation`](@ref)
  - [`VecNum`](@ref)

# References

  - $(ref_dict[:owa3]) Section 2.1.
"""
function owa_wr(T::Integer)
    w = zeros(typeof(inv(T)), T)
    w[1] = -1
    return w
end
"""
    owa_rg(T::Integer)

Compute the OWA weight vector of the range of the returns.

The vector weights the largest return by ``1`` and the smallest by ``-1``, so the risk is the largest return less the smallest. It gives the value of [`Range`](@ref). A sample of one observation has a range of zero, and its vector is ``(0)``.

!!! note

    Under [`ApproximateOrderedWeightsArray`](@ref), an [`OrderedWeightsArray`](@ref) over this fused vector is a looser relaxation than the two tails of `OrderedWeightsArrayRange(; owa_lo = owa_wr)`, which [`OWA_RG`](@ref) builds. In a minimum-risk [`MeanRisk`](@ref) on seeded returns with ``T = 100`` and ``N = 8``, the fused optimum has an exact risk 9.6 % above the exact optimum, and the two tails reach the exact optimum. Under [`ExactOrderedWeightsArray`](@ref) and [`SortingNetworkOrderedWeightsArray`](@ref), the two spellings give the same model.

# Mathematical definition

```math
\\begin{align}
\\eta_{t} &= \\begin{cases}
-1 & t = 1\\\\
1 & t = T\\\\
0 & 1 < t < T
\\end{cases}\\\\
\\sum\\limits_{t=1}^{T} \\eta_{t} x_{(t)} &= x_{(T)} - x_{(1)}\\,.
\\end{align}
```

Where:

  - $(math_dict[:eta_owa])
  - $(math_dict[:x_t_asc])
  - $(math_dict[:xret])
  - $(math_dict[:T])

# Arguments

  - `T`: Number of observations.

# Returns

  - `w::VecNum`: Vector of OWA weights of length `T`.

# Related

  - [`owa_wr`](@ref)
  - [`Range`](@ref)
  - [`VecNum`](@ref)

# References

  - $(ref_dict[:owa3]) Section 2.1.
"""
function owa_rg(T::Integer)
    w = zeros(typeof(inv(T)), T)
    w[1] = -1
    # Add, so that one observation gives a zero weight and a zero range.
    w[T] += 1
    return w
end
"""
    owa_cvarrg(T::Integer; alpha::Number = 0.05, beta::Number = alpha)

Compute the OWA weight vector of the conditional value at risk range.

The vector is the loss-tail vector at level `alpha` less the reversed loss-tail vector at level `beta`. The reversal moves the second tail to the largest returns, and the subtraction makes its weights positive. So the risk is the conditional value at risk of the losses plus the mean of the `beta` share of the largest returns, a sum of the two tails. The vector sums to zero.

!!! note

    Under [`ApproximateOrderedWeightsArray`](@ref), an [`OrderedWeightsArray`](@ref) over this fused vector is a looser relaxation than the two tails of an [`OrderedWeightsArrayRange`](@ref), which [`OWA_CVaR_RG`](@ref) builds. In a minimum-risk [`MeanRisk`](@ref) on seeded returns with ``T = 100``, ``N = 8`` and ``\\alpha = \\beta = 0.05``, the fused optimum has an exact risk 4.6 % above the exact optimum, and the two tails reach the exact optimum. Under [`ExactOrderedWeightsArray`](@ref) and [`SortingNetworkOrderedWeightsArray`](@ref), the two spellings give the same model.

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{\\eta} &= \\boldsymbol{\\eta}^{\\mathrm{CVaR}}(\\alpha) - \\mathbf{A} \\boldsymbol{\\eta}^{\\mathrm{CVaR}}(\\beta)\\,.
\\end{align}
```

Where:

  - $(math_dict[:eta_owa])
  - $(math_dict[:eta_cvar])
  - $(math_dict[:A_rev])
  - ``\\alpha``, ``\\beta``: Significance levels of the loss tail and of the gain tail.

# Arguments

  - `T`: Number of observations.
  - `alpha`: Significance level of the loss tail.
  - `beta`: Significance level of the gain tail.

# Validation

  - `0 <= alpha <= 1` and `0 <= beta <= 1`, through [`owa_cvar`](@ref).

# Returns

  - `w::VecNum`: Vector of OWA weights of length `T`.

# Related

  - [`owa_cvar`](@ref)
  - [`owa_rg`](@ref)
  - [`VecNum`](@ref)

# References

  - $(ref_dict[:owa3]) Section 2.1.
"""
function owa_cvarrg(T::Integer; alpha::Number = 0.05, beta::Number = alpha)
    return owa_cvar(T, alpha) - reverse!(owa_cvar(T, beta))
end
"""
    owa_wcvarrg(T::Integer, alphas::VecNum, weights_a::VecNum,
                betas::VecNum = alphas,
                weights_b::VecNum = weights_a)

Compute the OWA weight vector of the range of two weighted sums of conditional values at risk.

The vector is the loss-tail vector of [`owa_wcvar`](@ref) at `alphas` and `weights_a`, less the reversed vector at `betas` and `weights_b`. As in [`owa_cvarrg`](@ref), the reversal and the subtraction make the risk a sum of the two tails.

!!! note

    Under [`ApproximateOrderedWeightsArray`](@ref), an [`OrderedWeightsArray`](@ref) over this fused vector is a looser relaxation than an [`OrderedWeightsArrayRange`](@ref) with `owa_lo = T -> owa_wcvar(T, alphas, weights_a)` and `owa_hi = reverse ∘ (T -> owa_wcvar(T, betas, weights_b))`. The note of [`owa_cvarrg`](@ref) gives the measured gap of the same mechanism. Under [`ExactOrderedWeightsArray`](@ref) and [`SortingNetworkOrderedWeightsArray`](@ref), the two spellings give the same model.

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{\\eta} &= \\sum\\limits_{j=1}^{J} p_{j} \\boldsymbol{\\eta}^{\\mathrm{CVaR}}(\\alpha_{j}) - \\mathbf{A} \\sum\\limits_{l=1}^{L} q_{l} \\boldsymbol{\\eta}^{\\mathrm{CVaR}}(\\beta_{l})\\,.
\\end{align}
```

Where:

  - $(math_dict[:eta_owa])
  - $(math_dict[:eta_cvar])
  - $(math_dict[:A_rev])
  - ``\\alpha_{j}``, ``p_{j}``: The ``j``-th entries of `alphas` and `weights_a`, and ``J`` their length.
  - ``\\beta_{l}``, ``q_{l}``: The ``l``-th entries of `betas` and `weights_b`, and ``L`` their length.

# Arguments

  - `T`: Number of observations.
  - `alphas`: Vector of significance levels of the loss tail.
  - `weights_a`: Vector of the weight of each level of the loss tail.
  - `betas`: Vector of significance levels of the gain tail.
  - `weights_b`: Vector of the weight of each level of the gain tail.

# Validation

  - `length(alphas) == length(weights_a)` and `length(betas) == length(weights_b)`, through [`owa_wcvar`](@ref). Raises a `DimensionMismatch`.
  - Each level is in ``[0, 1]``, through [`owa_cvar`](@ref).

# Returns

  - `w::VecNum`: Vector of OWA weights of length `T`.

# Related

  - [`owa_wcvar`](@ref)
  - [`owa_cvarrg`](@ref)
  - [`VecNum`](@ref)

# References

  - $(ref_dict[:owa3]) Section 2.1.
"""
function owa_wcvarrg(T::Integer, alphas::VecNum, weights_a::VecNum, betas::VecNum = alphas,
                     weights_b::VecNum = weights_a)
    w = owa_wcvar(T, alphas, weights_a) - reverse!(owa_wcvar(T, betas, weights_b))
    return w
end
"""
    owa_tgrg(T::Integer; alpha_i::Number = 0.0001, alpha::Number = 0.05, a_sim::Integer = 100,
             beta_i::Number = alpha_i, beta::Number = alpha, b_sim::Integer = a_sim)

Compute the OWA weight vector of the tail Gini range.

The vector is the tail Gini vector of [`owa_tg`](@ref) at `alpha_i`, `alpha` and `a_sim`, less the reversed tail Gini vector at `beta_i`, `beta` and `b_sim`. As in [`owa_cvarrg`](@ref), the reversal and the subtraction make the risk a sum of the two tails. The vector sums to zero.

!!! note

    Under [`ApproximateOrderedWeightsArray`](@ref), an [`OrderedWeightsArray`](@ref) over this fused vector is a looser relaxation than the two tails of an [`OrderedWeightsArrayRange`](@ref), which [`OWA_TG_RG`](@ref) builds. In a minimum-risk [`MeanRisk`](@ref) on seeded returns with ``T = 100``, ``N = 8`` and the default levels, the fused optimum has an exact risk 2.1 % above the exact optimum, and the two tails come to 0.2 % above it. Under [`ExactOrderedWeightsArray`](@ref) and [`SortingNetworkOrderedWeightsArray`](@ref), the two spellings give the same model.

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{\\eta} &= \\boldsymbol{\\eta}^{\\mathrm{TG}}(\\alpha_{i}, \\alpha, m_{a}) - \\mathbf{A} \\boldsymbol{\\eta}^{\\mathrm{TG}}(\\beta_{i}, \\beta, m_{b})\\,.
\\end{align}
```

Where:

  - $(math_dict[:eta_owa])
  - ``\\boldsymbol{\\eta}^{\\mathrm{TG}}(\\alpha_{i}, \\alpha, m)``: Tail Gini OWA weight vector, the value of [`owa_tg`](@ref)`(T; alpha_i, alpha, a_sim = m)`.
  - $(math_dict[:A_rev])
  - ``\\alpha_{i}``, ``\\alpha``, ``m_{a}``: Inner level, outer level and grid size of the loss tail.
  - ``\\beta_{i}``, ``\\beta``, ``m_{b}``: Inner level, outer level and grid size of the gain tail.

# Arguments

  - `T`: Number of observations.
  - `alpha_i`: Inner level of the loss tail.
  - `alpha`: Outer level of the loss tail.
  - `a_sim`: Number of grid points of the loss tail.
  - `beta_i`: Inner level of the gain tail.
  - `beta`: Outer level of the gain tail.
  - `b_sim`: Number of grid points of the gain tail.

# Validation

  - `0 <= alpha_i < alpha <= 1` or `alpha = 0`, and the same for `beta_i` and `beta`, through [`owa_tg`](@ref). Raises a `DomainError`.
  - `a_sim >= 2` and `b_sim >= 2`, through [`owa_tg`](@ref). Raises a `DomainError`.

# Returns

  - `w::VecNum`: Vector of OWA weights of length `T`.

# Related

  - [`owa_tg`](@ref)
  - [`owa_rg`](@ref)
  - [`VecNum`](@ref)

# References

  - $(ref_dict[:owa3]) Section 2.1.
"""
function owa_tgrg(T::Integer; alpha_i::Number = 0.0001, alpha::Number = 0.05,
                  a_sim::Integer = 100, beta_i::Number = alpha_i, beta::Number = alpha,
                  b_sim::Integer = a_sim)
    w = owa_tg(T; alpha_i = alpha_i, alpha = alpha, a_sim = a_sim) -
        reverse!(owa_tg(T; alpha_i = beta_i, alpha = beta, a_sim = b_sim))

    return w
end
"""
    owa_l_moment(T::Integer, k::Integer = 2)

Compute the OWA weight vector of the sample L-moment of order `k`.

The `k`-th sample L-moment is a weighted sum of the order statistics of the sample, so it is an OWA operator, and this function returns its weights. For `k >= 2` the weights sum to zero, and for `k = 1` they are ``1/T``, the weights of the mean.

The binomial coefficients that hold ``T`` are computed in the element type of the weights, because ``\\binom{T}{k}`` exceeds the largest `Int` at `T = 1000` and `k = 8`. On a `Float64` vector the weights agree with exact rational arithmetic to a relative error below `1e-14` up to `k = 10`.

# Mathematical definition

```math
\\begin{align}
\\omega_{i}^{k} &= \\dfrac{1}{k} \\binom{T}{k}^{-1} \\sum\\limits_{j=0}^{k-1} \\left(-1\\right)^{j} \\binom{k-1}{j} \\binom{i-1}{k-1-j} \\binom{T-i}{j}\\\\
\\lambda_{k} &= \\sum\\limits_{i=1}^{T} \\omega_{i}^{k} y_{[i]}\\,.
\\end{align}
```

Where:

  - $(math_dict[:omega_ik_lmom])
  - ``\\lambda_{k}``: The ``k``-th sample L-moment.
  - ``y_{[i]}``: The ``i``-th order statistic of the sample, in ascending order.
  - $(math_dict[:T])
  - ``k``: The order of the L-moment.

# Arguments

  - `T`: Number of observations.
  - `k`: Order of the L-moment.

# Validation

  - `1 <= k <= T`. Raises a `DomainError`.

# Returns

  - `w::VecNum`: Vector of OWA weights of length `T`. For `k >= 2` it sums to zero. Its first entry is ``(-1)^{k-1}/T`` and its last entry is ``1/T``.

# Related

  - [`owa_l_moment_crm`](@ref)
  - [`LinearMoment`](@ref)
  - [`VecNum`](@ref)

# References

  - $(ref_dict[:owa2]) Equation 3.
  - $(ref_dict[:cajas2025]) Section 3.1.5.
"""
function owa_l_moment(T::Integer, k::Integer = 2)
    @argcheck(1 <= k <= T,
              DomainError(k,
                          "`k` is $k and `T` is $T. The sample L-moment of order `k` weighs `k` order statistics at a time, so `1 <= k <= T` must hold."))
    T, k = promote(T, k)
    F = typeof(inv(T * k))
    w = Vector{F}(undef, T)
    # The binomials of `T` overflow an integer at a moderate size, `binomial(1000, 8)`
    # among them, so the sample-size binomials are computed in the type of the weights.
    d = k * binomial(convert(F, T), k)
    for i in eachindex(w)
        a = zero(F)
        for j in 0:(k - 1)
            a += (-1)^j *
                 binomial(k - 1, j) *
                 binomial(convert(F, i - 1), k - 1 - j) *
                 binomial(convert(F, T - i), j)
        end
        w[i] = a / d
    end
    return w
end
"""
    owa_l_moment_matrix(T::Integer, k::Integer)

Build the signed L-moment weight matrix of the orders `2` to `k`.

# Arguments

  - `T`: Number of observations.
  - `k`: Highest L-moment order.

# Validation

  - `k <= T`, through [`owa_l_moment`](@ref). Raises a `DomainError`.

# Returns

  - `weights::MatNum`: Matrix ``T \\times (k - 1)``. Its column `i - 1` is ``(-1)^{i}`` times [`owa_l_moment`](@ref)`(T, i)`.

# Related

  - [`owa_l_moment`](@ref)
  - [`owa_l_moment_crm`](@ref)
  - [`owa_moment_coefficients`](@ref)

# References

  - $(ref_dict[:owa2]) Equation 11.
"""
function owa_l_moment_matrix(T::Integer, k::Integer)
    weights = Matrix{typeof(inv(T * k))}(undef, T, length(2:k))
    for i in 2:k
        weights[:, i - 1] = (-1)^i * owa_l_moment(T, i)
    end
    return weights
end
"""
    owa_l_moment_crm(T::Integer,
                     method::AbstractOrderedWeightsArrayEstimator = NormalisedConstantRelativeRiskAversion();
                     k::Integer = 2)

Compute the OWA weight vector of the L-moment convex risk measure of the orders `2` to `k`.

The risk measure is a signed combination of the L-moments of the portfolio returns, with the risk aversion coefficients that `method` finds. The coefficients sum to one, and the OWA weights do not, because each L-moment weight vector of order two or more sums to zero.

Each signed L-moment weight vector starts at ``-1/T``, so the first OWA weight is ``-1/T`` at every order and for every `method`. A higher `k` moves the other entries. Under the default `method` on 60 observations, the largest move is ``0.61/T`` from `k = 2` to `k = 3`, and ``0.053/T`` from `k = 7` to `k = 8`.

# Mathematical definition

```math
\\begin{align}
\\rho(\\boldsymbol{w}) &= \\sum\\limits_{k=2}^{K} \\left(-1\\right)^{k} \\phi_{k} \\lambda_{k}\\left(\\hat{\\boldsymbol{r}}\\right)\\\\
&= \\sum\\limits_{i=1}^{T} \\eta_{i} \\hat{r}_{[i]}\\\\
\\eta_{i} &= \\sum\\limits_{k=2}^{K} \\left(-1\\right)^{k} \\phi_{k} \\omega_{i}^{k}\\,.
\\end{align}
```

Where:

  - ``\\rho(\\boldsymbol{w})``: L-moment convex risk measure of the portfolio.
  - ``\\lambda_{k}(\\hat{\\boldsymbol{r}})``: The ``k``-th sample L-moment of the net portfolio returns.
  - $(math_dict[:rhat_net_vec]) ``\\hat{r}_{[i]}`` is its ``i``-th smallest entry.
  - $(math_dict[:phi_k_lmom])
  - $(math_dict[:omega_ik_lmom])
  - $(math_dict[:eta_owa])
  - $(math_dict[:K_lmom])
  - $(math_dict[:T])

# Algorithm

 1. Check that `k >= 2`.
 2. Build `weights`, the signed L-moment weight matrix ``T \\times (k - 1)``, with [`owa_l_moment_matrix`](@ref).
 3. Return `owa_l_moment_crm(method, weights)`, which finds the coefficients and combines the columns.

# Arguments

  - `T`: Number of observations.
  - `method`: Estimator of the risk aversion coefficients.
  - `k`: Highest L-moment order.

# Validation

  - `k >= 2`. Raises a `DomainError`.
  - `k <= T`, through [`owa_l_moment`](@ref). Raises a `DomainError`.

# Returns

  - `w::VecNum`: Vector of OWA weights of length `T`.

# Related

  - [`owa_l_moment`](@ref)
  - [`LinearMoment`](@ref)
  - [`NormalisedConstantRelativeRiskAversion`](@ref)
  - [`OWAJuMP`](@ref)
  - [`VecNum`](@ref)

# References

  - $(ref_dict[:owa2]) Equation 11, Section 3.2.
  - $(ref_dict[:cajas2025]) Section 3.1.5.
"""
function owa_l_moment_crm(T::Integer,
                          method::AbstractOrderedWeightsArrayEstimator = NormalisedConstantRelativeRiskAversion();
                          k::Integer = 2)
    @argcheck(2 <= k,
              DomainError(k,
                          "`k` is $k, and the L-moment risk measure spans the orders `2:k`, so it needs at least the second. State an integer greater than or equal to `2`."))
    return owa_l_moment_crm(method, owa_l_moment_matrix(T, k))
end
"""
    owa_moment_coefficients(method::NormalisedConstantRelativeRiskAversion, n::Number, k::Integer)
    owa_moment_coefficients(method::OWAJuMP, T::Integer, k::Integer)
    owa_moment_coefficients(method::OWAJuMP, n::Number, k::Integer)

Return the risk aversion coefficients that `method` finds for the L-moments of the orders `2` to `k`.

[`NormalisedConstantRelativeRiskAversion`](@ref) states the coefficients for every count. The programme of [`OWAJuMP`](@ref) exists at a whole count alone. Another count takes the mean of the coefficients of its two neighbours, weighted as in [`owa_count_distortion`](@ref). [`PolynomialCount`](@ref) reads the function, so an estimator of your own needs a method for a number `n` there.

# Arguments

  - `method`: Estimator of the risk aversion coefficients.
  - `T`, `n`: Number of observations.
  - `k`: Highest L-moment order.

# Returns

  - `phi::VecNum`: The coefficients, one for each order. When the solve of [`OWAJuMP`](@ref) fails, the function warns, and returns those of `NormalisedConstantRelativeRiskAversion(; g = 0.5)`, as [`owa_model_solve`](@ref) does.

# Related

  - [`owa_moment_polynomial`](@ref)
  - [`owa_l_moment_model`](@ref)
  - [`ncrra_coefficients`](@ref)
  - [`owa_l_moment_matrix`](@ref)
"""
function owa_moment_coefficients(method::NormalisedConstantRelativeRiskAversion, n::Number,
                                 k::Integer)
    return ncrra_coefficients(typeof(inv(n)), k - 1, method.g)
end
function owa_moment_coefficients(method::OWAJuMP, T::Integer, k::Integer)
    weights = owa_l_moment_matrix(T, k)
    model = owa_l_moment_model(method, weights)
    if optimise_JuMP_model!(model, method.slv).success
        return JuMP.value.(model[:phi])
    end
    @warn("Type: $method\nReverting to ncrra_coefficients.", maxlog = log_limit(:warn),
          _id = @log_id(typeof(method)))
    return ncrra_coefficients(eltype(weights), k - 1, 0.5)
end
function owa_moment_coefficients(method::OWAJuMP, n::Number, k::Integer)
    m = round(Int, n)
    if isapprox(n, m)
        return owa_moment_coefficients(method, m, k)
    end
    m = floor(Int, n)
    t = n - m
    return (1 - t) * owa_moment_coefficients(method, m, k) +
           t * owa_moment_coefficients(method, m + 1, k)
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the rules that give the L-moments a distortion at a count of observations that is not whole.

The field `fractional_count` of [`LinearMoment`](@ref) holds the rule. Observation weights are worth a number of observations, which [`owa_moment_count`](@ref) gives. The weights of an L-moment exist at a whole number of observations alone, and the Kish count of `StatsBase.AnalyticWeights` is seldom whole. The rule states the value between two whole numbers.

| Rule                         | Distortion                                    | Programmes of an [`OWAJuMP`](@ref) | Moves with no jump | Linear programme |
|:---------------------------- |:--------------------------------------------- |:---------------------------------- |:------------------ |:---------------- |
| [`NeighbourMeanCount`](@ref) | The mean of those of the two whole neighbours | 2                                  | Yes                | Yes              |
| [`RoundedCount`](@ref)       | That of the count rounded to a whole number   | 1                                  | No                 | Yes              |
| [`PolynomialCount`](@ref)    | The polynomial of the L-moments in the count  | 2                                  | Yes                | No               |

A rule acts only at `k > 2`. At `k = 2` the distortion of [`owa_l_moment`](@ref) holds at every count, so the rules give one result. They also give one result with no observation weights, and with whole `StatsBase.FrequencyWeights`.

# Interfaces

To implement a new rule, subtype `AbstractFractionalCountRule` and implement the following method:

## fractional_count_distortion

  - `fractional_count_distortion(rule::MyRule, owa::LinearMoment, w::StatsBase.AbstractWeights, n::Number, sym::Symbol) -> OWA_Form`: The distortion of `owa` at the count `n`.

### Arguments

  - `rule`: The concrete subtype instance.
  - `owa`: The weight builder that holds the rule.
  - `w`: Observation weights.
  - `n`: Number of observations that `w` is worth, `owa.k` or more.
  - `sym`: The name of the slot, for the message of a check.

### Returns

  - `d`: The distortion, such as the [`owa_interpolant`](@ref) of a weight vector.

### Examples

```jldoctest
julia> struct FloorCount <: PortfolioOptimisers.AbstractFractionalCountRule end

julia> function PortfolioOptimisers.fractional_count_distortion(::FloorCount, owa::LinearMoment, w,
                                                                n::Number, sym::Symbol)
           return PortfolioOptimisers.owa_interpolant(owa(floor(Int, n)))
       end

julia> w = StatsBase.AnalyticWeights([1, 2, 1, 1, 1]);

julia> x = [0.02, -0.01, 0.03, -0.04, 0.01];

julia> r = OWA_LMoment(; k = 3, fractional_count = FloorCount(), w = w);

julia> s = OWA_LMoment(; k = 3, fractional_count = RoundedCount(), w = w);

julia> r(x) == s(x)
false
```

# Related

  - [`NeighbourMeanCount`](@ref)
  - [`RoundedCount`](@ref)
  - [`PolynomialCount`](@ref)
  - [`LinearMoment`](@ref)
  - [`fractional_count_distortion`](@ref)
"""
abstract type AbstractFractionalCountRule <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Takes the mean of the distortions of the two whole neighbours of the count.

The mean weighs each neighbour by the distance of the count to the other one. It is the default rule of [`LinearMoment`](@ref). The risk moves with no jump when the observation weights move. It is convex, so every formulation that takes observation weights takes the rule. An [`OWAJuMP`](@ref) solves one programme for each neighbour. [`owa_count_distortion`](@ref) states the formula.

# Examples

```jldoctest
julia> NeighbourMeanCount()
NeighbourMeanCount()
```

# Related

  - [`AbstractFractionalCountRule`](@ref)
  - [`RoundedCount`](@ref)
  - [`PolynomialCount`](@ref)
  - [`owa_count_distortion`](@ref)
"""
struct NeighbourMeanCount <: AbstractFractionalCountRule end
"""
$(DocStringExtensions.TYPEDEF)

Rounds the count to a whole number, and takes the distortion of that number.

The field `rounding` rounds the count. The default gives the nearest whole number, and an exact half rounds up, so the count 4.5 gives 5. A count that is a multiple of one half but for the rounding of the arithmetic is read as that multiple. A whole count thus stays as it is under each mode.

The test of an exact half has the tolerance of the number type of the weights. With `Float32` weights, a count of one hundred or more that is near a half can thus round to the other neighbour. `Float64` weights cure it.

An [`OWAJuMP`](@ref) solves one programme. The risk is convex. It has a jump where the rounded count changes, which is at each half under the default. A small change of the observation weights can then move it by the whole difference of the two neighbours.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    RoundedCount(; rounding::RoundingMode = RoundNearestTiesUp) -> RoundedCount
    RoundedCount(rounding::RoundingMode) -> RoundedCount

Keywords correspond to the struct's fields.

# Examples

```jldoctest
julia> RoundedCount()
RoundedCount
  rounding ┴ RoundingMode{:NearestTiesUp}: RoundingMode{:NearestTiesUp}()
```

# Related

  - [`AbstractFractionalCountRule`](@ref)
  - [`NeighbourMeanCount`](@ref)
  - [`PolynomialCount`](@ref)
  - [`fractional_count_distortion`](@ref)
"""
@concrete struct RoundedCount <: AbstractFractionalCountRule
    """
    $(field_dict[:rounding])
    """
    rounding
    function RoundedCount(rounding::RoundingMode)
        return new{typeof(rounding)}(rounding)
    end
end
function RoundedCount(; rounding::RoundingMode = RoundNearestTiesUp)::RoundedCount
    return RoundedCount(rounding)
end
"""
$(DocStringExtensions.TYPEDEF)

Takes the weights of the L-moments at the count itself.

The weights are ratios of polynomials in the number of observations, so they have a value at each count. The rule needs no neighbour, and the risk moves with no jump. [`owa_moment_polynomial`](@ref) states the formula. When each observation weight is worth a whole number of observations, the distortion is that of the other two rules, bit for bit.

The distortion has no linear programme at `k > 2`. The functor of the risk measure takes the rule, and thus [`expected_risk`](@ref) does. An optimisation raises an `ArgumentError`, see [`owa_model_form`](@ref), except where the distortion is that of the other two rules.

# Examples

```jldoctest
julia> PolynomialCount()
PolynomialCount()
```

# Related

  - [`AbstractFractionalCountRule`](@ref)
  - [`NeighbourMeanCount`](@ref)
  - [`RoundedCount`](@ref)
  - [`owa_moment_polynomial`](@ref)
"""
struct PolynomialCount <: AbstractFractionalCountRule end
"""
$(DocStringExtensions.TYPEDEF)

Builds the OWA weight vector of the L-moment convex risk measure of the orders `2` to `k`.

Called as `lm(T)`, it returns [`owa_l_moment_crm`](@ref)`(T, method; k)`, whose docstring states the measure. `method` finds the risk aversion coefficients of the L-moments.

Under observation weights, an [`OrderedWeightsArray`](@ref) calls it at the count of [`owa_moment_count`](@ref) and not at the number of rows. The weights must hold `k` observations or more. `fractional_count` states the distortion at a count that is not whole, see [`AbstractFractionalCountRule`](@ref).

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    LinearMoment(;
        method::AbstractOrderedWeightsArrayEstimator = NormalisedConstantRelativeRiskAversion(),
        k::Integer = 2,
        fractional_count::AbstractFractionalCountRule = NeighbourMeanCount()
    ) -> LinearMoment

Keywords correspond to the struct's fields.

## Validation

  - $(val_dict[:lm_k])

# Examples

```jldoctest
julia> LinearMoment()
LinearMoment
            method ┼ NormalisedConstantRelativeRiskAversion
                   │   g ┴ Float64: 0.5
                 k ┼ Int64: 2
  fractional_count ┴ NeighbourMeanCount()
```

# Related

  - [`AbstractOrderedWeightsArrayEstimator`](@ref)
  - [`NormalisedConstantRelativeRiskAversion`](@ref)
  - [`OWAJuMP`](@ref)
  - [`AbstractFractionalCountRule`](@ref)
  - [`owa_l_moment_crm`](@ref)
  - [`OWA_Func_VecNum`](@ref)

# References

  - $(ref_dict[:owa2])
  - $(ref_dict[:cajas2025]) Section 3.1.5.
"""
@concrete struct LinearMoment <: AbstractOrderedWeightsArrayFunction
    """
    $(field_dict[:owa_method])
    """
    method
    """
    $(field_dict[:lm_k])
    """
    k
    """
    $(field_dict[:fractional_count])
    """
    fractional_count
    function LinearMoment(method::AbstractOrderedWeightsArrayEstimator, k::Integer,
                          fractional_count::AbstractFractionalCountRule)
        @argcheck(2 <= k,
                  DomainError(k,
                              "`LinearMoment.k` is $k, and the L-moment risk measure spans the orders `2:k`, so it needs at least the second. State an integer greater than or equal to `2`."))
        return new{typeof(method), typeof(k), typeof(fractional_count)}(method, k,
                                                                        fractional_count)
    end
end
function LinearMoment(;
                      method::AbstractOrderedWeightsArrayEstimator = NormalisedConstantRelativeRiskAversion(),
                      k::Integer = 2,
                      fractional_count::AbstractFractionalCountRule = NeighbourMeanCount())
    return LinearMoment(method, k, fractional_count)
end
function (r::LinearMoment)(T::Integer)
    return owa_l_moment_crm(T, r.method; k = r.k)
end
"""
    const OWA_Func_VecNum = Union{Func_VecNum, AbstractOrderedWeightsArrayFunction}

The values that a weight slot of [`OrderedWeightsArray`](@ref) or [`OrderedWeightsArrayRange`](@ref) accepts.

A weight vector fixes the sample size. A function or an [`AbstractOrderedWeightsArrayFunction`](@ref) is called at the sample size, so one measure serves a sample of any length. Only a builder can hold a Calibration Rule.

# Related

  - [`Func_VecNum`](@ref)
  - [`AbstractOrderedWeightsArrayFunction`](@ref)
  - [`OrderedWeightsArray`](@ref)
  - [`OrderedWeightsArrayRange`](@ref)
"""
const OWA_Func_VecNum = Union{Func_VecNum, AbstractOrderedWeightsArrayFunction}
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the JuMP encodings of an OWA risk measure.

The OWA risk sorts the returns, and a convex programme cannot sort its variables. [`ExactOrderedWeightsArray`](@ref) and [`SortingNetworkOrderedWeightsArray`](@ref) encode the sort exactly, at two different costs. [`ApproximateOrderedWeightsArray`](@ref) drops the sort and gives an upper bound. The functor of the measure sorts the returns itself and does not read the formulation.

# Related

  - [`ExactOrderedWeightsArray`](@ref)
  - [`SortingNetworkOrderedWeightsArray`](@ref)
  - [`ApproximateOrderedWeightsArray`](@ref)
  - [`OrderedWeightsArray`](@ref)
  - [`OrderedWeightsArrayRange`](@ref)

# References

  - $(ref_dict[:owaog])
  - $(ref_dict[:owa1])
  - $(ref_dict[:owa3])
  - $(ref_dict[:cajas2025]) Section 7.1.5.
"""
abstract type OrderedWeightsArrayFormulation <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Encodes the exact OWA risk with the linear programme that sorts the sample.

The programme is the dual of the assignment problem that pairs each weight with an order statistic. So it sorts the sample inside the model, and the sort costs `T^2` rows. It adds two vector variables `a` and `b` of length `T` and the `T × T` block of rows ``y_{i} w_{j} \\leq a_{j} + b_{i}``, and the risk is ``\\sum_{t} (a_{t} + b_{t})``. The method of [`set_risk_constraints!`](@ref) for this formulation states the model. For a long sample, [`SortingNetworkOrderedWeightsArray`](@ref) gives the same exact risk at ``O(T \\log^{2} T)`` rows, and [`ApproximateOrderedWeightsArray`](@ref) gives an upper bound at a lower cost.

The programme pairs the largest weight with the largest sorted return, so it attains ``\\mathrm{sort}(\\boldsymbol{\\omega})^{\\intercal} \\mathrm{sort}(\\hat{\\boldsymbol{r}})``. This is the OWA risk when, and only when, the weight vector is nondecreasing, which is also the condition for the risk measure to be convex. Every weight builder in this package returns such a vector. The programme sorts a weight vector that is out of order, so the model and the functor then disagree.

Observation weights that differ keep the formulation exact. The programme is then the dual of a transport problem. Pair rows state the Gini mean difference, and a scalar bound states the worst or the best return. [`set_exact_owa!`](@ref) states it.

# Related

  - [`OrderedWeightsArrayFormulation`](@ref)
  - [`SortingNetworkOrderedWeightsArray`](@ref)
  - [`ApproximateOrderedWeightsArray`](@ref)
  - [`OrderedWeightsArray`](@ref)
  - [`set_risk_constraints!`](@ref)

# References

  - $(ref_dict[:owaog])
  - $(ref_dict[:owa1])
  - $(ref_dict[:cajas2025]) Section 7.1.5.
"""
struct ExactOrderedWeightsArray <: OrderedWeightsArrayFormulation end
"""
$(DocStringExtensions.TYPEDEF)

Encodes an upper bound on the OWA risk with one power cone block for each p-norm order in `p`.

It relaxes the dual representation of the OWA risk, and does not sort. It replaces the `T × T` block of [`ExactOrderedWeightsArray`](@ref) by one p-norm row for each entry of `p`. It keeps only the properties of the weight vector that a reordering leaves unchanged: the minimum, the maximum, the sum, and one p-norm for each entry of `p`. Every reordering of the weight vector meets those properties, so the model risk lies at or above the exact OWA risk of the same portfolio. The method of [`set_risk_constraints!`](@ref) for this formulation states the model and its `## Relaxation`.

The bound is exact when at most one entry of the weight vector lies strictly between its minimum and its maximum, as the vectors of [`owa_wr`](@ref) and of [`owa_cvar`](@ref) at every ``\\alpha`` do. The box and the sum then describe the convex hull of the reorderings, so the model omits the p-norm cones and is a linear programme. There the cones are redundant, and they put the optimum at the apex of every cone, where an interior point solver can stall. For other vectors the gap closes as the weight vector approaches a line. [owa3](@citet) studies the linear case. For the Gini mean difference and the tail Gini over samples of 500 to 10,000 observations, [owa3](@cite) reports the same objective value as the exact formulation, to the printed precision. Measured against the functor at `T = 100`, `N = 8` with the default `p`, the Gini mean difference is 0.06 % high, the tail Gini is 1.7e-5 % high, and the tail Gini range is 0.37 % high. A fourth-order L-moment weight vector, which is not linear, is 4.5 % high. This formulation is the fastest of the three. For a weight vector that is far from a line, prefer an exact formulation: [`SortingNetworkOrderedWeightsArray`](@ref) for a long sample, and [`ExactOrderedWeightsArray`](@ref) for a short one.

Under observation weights that differ, each observation has a box of its own, and the norms are those of the distortion. The risk stays at or above the exact one, as [`set_approximate_owa!`](@ref) states.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ApproximateOrderedWeightsArray(;
        p::VecNum = Float64[2, 3, 4, 10, 50]
    ) -> ApproximateOrderedWeightsArray

Keywords correspond to the struct's fields.

## Validation

  - $(val_dict[:p_owa])

# Examples

```jldoctest
julia> ApproximateOrderedWeightsArray()
ApproximateOrderedWeightsArray
  p ┴ Vector{Float64}: [2.0, 3.0, 4.0, 10.0, 50.0]
```

# Related

  - [`OrderedWeightsArrayFormulation`](@ref)
  - [`ExactOrderedWeightsArray`](@ref)
  - [`SortingNetworkOrderedWeightsArray`](@ref)
  - [`OrderedWeightsArray`](@ref)
  - [`set_risk_constraints!`](@ref)

# References

  - $(ref_dict[:owa3]) Sections 2.3 and 2.4, Equations 4 and 5.
  - $(ref_dict[:owa1])
  - $(ref_dict[:cajas2025]) Section 7.1.5.
"""
@concrete struct ApproximateOrderedWeightsArray <: OrderedWeightsArrayFormulation
    """
    $(field_dict[:p_owa])
    """
    p
    function ApproximateOrderedWeightsArray(p::VecNum)
        @argcheck(!isempty(p), IsEmptyError("p cannot be empty"))
        @argcheck(all(x -> x > one(x), p), DomainError(p, "all elements of p must be > 1"))
        return new{typeof(p)}(p)
    end
end
function ApproximateOrderedWeightsArray(; p::VecNum = Float64[2, 3, 4, 10, 50])
    return ApproximateOrderedWeightsArray(p)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Refuse an OWA weight vector `owa` that the formulation `alg` cannot optimise.

The exact and the approximate formulations accept every weight vector, so this method returns `nothing`. A formulation that needs a property of the vector adds a method that checks it.

# Arguments

  - `alg`: OWA formulation of the risk measure.
  - `owa`: OWA weight vector, after the range measure reverses its second vector.

# Returns

  - `nothing`.

# Related

  - [`OrderedWeightsArrayFormulation`](@ref)
  - [`OrderedWeightsArray`](@ref)
  - [`OrderedWeightsArrayRange`](@ref)
"""
assert_owa_formulation_weights(::OrderedWeightsArrayFormulation, ::VecNum) = nothing
"""
$(DocStringExtensions.TYPEDEF)

Measures risk as a weighted sum of the sorted portfolio returns, the ordered weights array (OWA) risk.

`owa` holds the OWA weights, as a vector, a function of the sample size or a weight builder. The weight builders of this library give the Gini mean difference, the conditional value at risk, the tail Gini, the worst realisation and the L-moment convex risk measure. A nondecreasing weight vector gives a convex risk measure. `alg` selects the JuMP encoding, and the functor does not read it.

`w` holds the observation weights. With `w = nothing`, or with weights that are all equal and are not frequency weights, each sorted return takes its OWA weight. Other weights go through a distortion ``G``, a function on ``[0,\\, 1]``. A return takes the difference of ``G`` between the cumulative observation weight below it and the one that includes it.

Each weight builder of the library has the distortion of the measure that it states. [`OrderedWeightsArrayConditionalValueatRisk`](@ref) thus gives the risk of [`ConditionalValueatRisk`](@ref) under the same `w`. A weight vector and a plain function state no distortion, and they take the piecewise linear function through their cumulative weights. [`owa_distortion`](@ref) lists them all.

A builder or a function gives the weights of a number of observations. With `StatsBase.FrequencyWeights` it takes the sum of the weights, and the risk is that of the sample with each observation repeated. A [`LinearMoment`](@ref) takes the number of observations that the type of the weights states, as the Gini mean difference does. A weight vector holds one weight for each row, so it cannot follow such a number.

# Mathematical definition

```math
\\begin{align}
\\mathrm{OWA}_{\\boldsymbol{\\omega}}(\\boldsymbol{x}) &= \\sum_{t=1}^{T} \\omega_{t} x_{(t)}\\,,\\\\
\\mathrm{OWA}_{G}(\\boldsymbol{x}) &= \\sum_{t=1}^{T} \\left(G(P_{t}) - G(P_{t-1})\\right) x_{(t)}\\,.
\\end{align}
```

Where:

  - ``\\mathrm{OWA}_{\\boldsymbol{\\omega}}(\\boldsymbol{x})``: Ordered weights array risk.
  - $(math_dict[:xret])
  - $(math_dict[:T])
  - ``\\boldsymbol{\\omega}``: OWA weight vector ``T \\times 1``, the field `owa` or its value at ``T``.
  - $(math_dict[:x_t_asc])
  - ``\\mathrm{OWA}_{G}(\\boldsymbol{x})``: Ordered weights array risk under observation weights that are not all equal.
  - ``G``: Distortion of `owa`, from [`owa_distortion`](@ref).
  - ``P_{t}``: Sum of the normalised observation weights of the ``t`` smallest returns, with ``P_{0} = 0``.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    OrderedWeightsArray(;
        settings::RiskMeasureSettings = RiskMeasureSettings(),
        owa::OWA_Func_VecNum = owa_gmd,
        w::Option{<:ObsWeights} = nothing,
        alg::OrderedWeightsArrayFormulation = ApproximateOrderedWeightsArray()
    ) -> OrderedWeightsArray

Keywords correspond to the struct's fields.

## Validation

  - If `owa` is a `VecNum`: `!isempty(owa)`. Raises an `IsEmptyError`.
  - $(val_dict[:oow_rm])
  - If `owa` is a `VecNum` and `alg` is a [`SortingNetworkOrderedWeightsArray`](@ref): `issorted(owa)`. Raises a `DomainError`. A callable `owa` is checked when the model is built.

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `w`: Replaced with the incoming [`ObsWeights`](@ref).

## Observation weight parameters

[`obs_weights_view`](@ref) indexes these fields to the selected observations:

  - `w`: Indexed to the selected observations through [`obs_weights_view`](@ref).

# Functor

    (r::OrderedWeightsArray)(x::VecNum)

Computes the OWA risk of a portfolio returns vector `x`. An `owa` that is a callable is evaluated at `length(x)` first, so the weight vector always matches the sample. Observation weights need one entry for each return.

## Arguments

  - `x::VecNum`: Portfolio returns vector.

# Examples

```jldoctest
julia> OrderedWeightsArray()
OrderedWeightsArray
  settings ┼ RiskMeasureSettings
           │   scale ┼ Float64: 1.0
           │      ub ┼ nothing
           │     rke ┴ Bool: true
       owa ┼ typeof(owa_gmd): PortfolioOptimisers.owa_gmd
         w ┼ nothing
       alg ┼ ApproximateOrderedWeightsArray
           │   p ┴ Vector{Float64}: [2.0, 3.0, 4.0, 10.0, 50.0]
```

# Related

  - [`OrderedWeightsArrayRange`](@ref)
  - [`OrderedWeightsArrayFormulation`](@ref)
  - [`ExactOrderedWeightsArray`](@ref)
  - [`SortingNetworkOrderedWeightsArray`](@ref)
  - [`ApproximateOrderedWeightsArray`](@ref)
  - [`RiskMeasureSettings`](@ref)

# References

  - $(ref_dict[:owaog])
  - $(ref_dict[:owa1])
  - $(ref_dict[:wowa])
  - $(ref_dict[:cajas2025]) Section 7.1.5.
"""
@propagatable @concrete struct OrderedWeightsArray <: RiskMeasure
    """
    $(field_dict[:settings_rm])
    """
    settings
    """
    $(field_dict[:owa_w])
    """
    owa
    """
    $(field_dict[:oow])
    """
    @pprop @wprop w
    """
    $(field_dict[:alg])
    """
    alg
    function OrderedWeightsArray(settings::RiskMeasureSettings, owa::OWA_Func_VecNum,
                                 w::Option{<:ObsWeights},
                                 alg::OrderedWeightsArrayFormulation)
        if isa(owa, VecNum)
            @argcheck(!isempty(owa), IsEmptyError("owa cannot be empty"))
            assert_owa_formulation_weights(alg, owa)
        end
        assert_nonempty_nonneg_finite_val(w, :w)
        return new{typeof(settings), typeof(owa), typeof(w), typeof(alg)}(settings, owa, w,
                                                                          alg)
    end
end
function OrderedWeightsArray(; settings::RiskMeasureSettings = RiskMeasureSettings(),
                             owa::OWA_Func_VecNum = owa_gmd,
                             w::Option{<:ObsWeights} = nothing,
                             alg::OrderedWeightsArrayFormulation = ApproximateOrderedWeightsArray())
    return OrderedWeightsArray(settings, owa, w, alg)
end
# Deferrable slots — see `deferred_slots`. The weight builder carries them, so both the
# check and the derived recursion in `resolve_deferred_quantities` reach a builder's own
# `alpha` through `owa`. A weight vector and a plain function defer nothing, so the recursion
# is the identity for them.
deferred_slots(r::OrderedWeightsArray) = (; owa = r.owa)
"""
    const OWA_RevFunc = ComposedFunction{typeof(reverse),
                                         <:AbstractOrderedWeightsArrayFunction}

The reversal of an ordered-weights builder, which is what [`OrderedWeightsArrayRange`](@ref) stores in `owa_hi` under the approximate formulation.

It is a `Function` and it computes no quantity, so it is the one occupant of a weight slot that a reader of the calibration channel must part from a **Calibration Rule**. The name is written once here, because the type is long and three sites read it.

# Related

  - [`OrderedWeightsArrayRange`](@ref)
  - [`OWA_CalOccupant`](@ref)
  - [`AbstractOrderedWeightsArrayFunction`](@ref)
"""
const OWA_RevFunc = ComposedFunction{typeof(reverse), <:AbstractOrderedWeightsArrayFunction}
"""
    const OWA_CalOccupant = Union{AbstractOrderedWeightsArrayFunction, OWA_RevFunc}

The occupants of an [`OrderedWeightsArray`](@ref) weight slot that carry a calibration slot of their own: a weight builder, and the reversal of one that the Range container builds.

The slot also takes a weight vector and a caller's own plain function, and neither carries a slot, so [`calibration_slots`](@ref) names neither. Everywhere else in the library, a plain function in a calibration slot is a Calibration Rule. The rule is what [`resolve_calibration_slot`](@ref) calls and what [`assert_calibrated_slots`](@ref) refuses, so a weight builder written as a plain function must not reach either.

# Related

  - [`OrderedWeightsArray`](@ref)
  - [`OrderedWeightsArrayRange`](@ref)
  - [`OWA_RevFunc`](@ref)
  - [`calibration_slots`](@ref)
"""
const OWA_CalOccupant = Union{AbstractOrderedWeightsArrayFunction, OWA_RevFunc}
# A reversed builder is a `Function` and computes no quantity, so it withdraws itself from
# the rule marker — see `is_calibration_rule`.
is_calibration_rule(::OWA_CalOccupant)::Bool = false
# Calibration slots — see `calibration_slots`. The container states no quantity of its own;
# it names the child, and the child names its own slots. Only a builder carries a slot, so
# only a builder is named: a weight vector and a caller's own plain function carry none, and
# a plain function standing in a calibration slot IS a rule everywhere else in the library.
# The occupant's type is a type parameter, so the branch folds.
function calibration_slots(r::OrderedWeightsArray)
    return isa(r.owa, OWA_CalOccupant) ? (; owa = r.owa) : (;)
end
function (r::OrderedWeightsArray)(x::VecNum)
    w = checked_observation_weights(r.w, x)
    return owa_risk(owa_form(r.owa, w, length(x), :owa), x, w)
end

export MaximumEntropy, ExponentialConeEntropy, RelativeEntropy, MinimumSquaredDistance,
       MinimumSumSquares, NormalisedConstantRelativeRiskAversion, OWAJuMP, owa_gmd,
       owa_cvar, owa_wcvar, owa_tg, owa_wr, owa_rg, owa_cvarrg, owa_wcvarrg, owa_tgrg,
       owa_l_moment, owa_l_moment_crm, ExactOrderedWeightsArray,
       ApproximateOrderedWeightsArray, OrderedWeightsArray, LinearMoment,
       OrderedWeightsArrayConditionalValueatRisk, OrderedWeightsArrayTailGini,
       NeighbourMeanCount, RoundedCount, PolynomialCount
public AbstractOrderedWeightsArrayFunction, AbstractFractionalCountRule
