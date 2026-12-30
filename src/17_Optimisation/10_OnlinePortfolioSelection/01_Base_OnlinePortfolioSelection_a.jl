"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the Online Selection Rules that an [`OnlinePortfolioSelection`](@ref) head holds in its `rule` field.

The rule is the only part of the online portfolio selection family that changes from one rule to the next. It is a struct of the parameters of the rule, a state that holds what the update accumulates, and one update method. The head owns the parts that every rule shares: the Allocation Set, the Causal Pass, the Block Step, the Recursion Result and the checks that refuse a bad input. A rule projects its raw step onto the head's Allocation Set in its own Projection Geometry, which it holds in its `proj` field. The type bound of that field names the geometries that the rule's theorem covers.

# Interfaces

To implement a new rule, subtype `AbstractOnlinePortfolioSelectionAlgorithm` with the parameters that the rule needs and a `proj` field, and implement the following methods:

  - `online_update!(alg::AbstractOnlinePortfolioSelectionAlgorithm, st, w::AbstractVector, x::AbstractVector, rows, set::AbstractAllocationSet, step::Option{<:ProjectionStep} = nothing, point::Option{<:AbstractVector} = nothing) -> Tuple`: The Online Update. It reads the state `st` of the rule, the allocation `w` held during the period, the price relative `x` of the period and the rows that the head holds through the period. It returns `(st', w')`, the state of the rule and the allocation for the next period. It may write `st` in place, and it always returns a new vector for `w'`. The slot after `set` is the [`ProjectionStep`](@ref) of the row. The rule passes it on to [`project`](@ref), so a programme set reads the head's rows and records a Held Step there. The last slot is the Gradient Point that an [`ExpertMixture`](@ref) gives its experts. A first-order rule evaluates its gradient there, and reads `nothing` as its own point. Every other rule ignores the slot, and it still takes it, because the mixture passes it to every expert.
  - `rule_state_seed(alg::AbstractOnlinePortfolioSelectionAlgorithm, w::AbstractVector, set::Option{<:AbstractAllocationSet} = nothing, step::Option{<:ProjectionStep} = nothing)`: The state of the rule before the first update, or `nothing` for a rule that keeps no state. `w` is the Start Allocation, and the state takes its length and its element type. The head calls the method with its Allocation Set and the step of its seed. A rule whose state reads only `w` ignores both slots. A rule that holds allocations of its own over the assets, as the experts of an [`ExpertMixture`](@ref) are, projects them onto `set` with `step`.
  - `rows_needed(alg::AbstractOnlinePortfolioSelectionAlgorithm) -> Union{Nothing, Integer}`: The number of rows that the rule reads at a step. It is `0` for a rule that reads none, and `nothing` for a rule that reads every row folded so far.
  - `projection_geometry(alg::AbstractOnlinePortfolioSelectionAlgorithm) -> AbstractProjectionGeometry`: The geometry in which the head projects the Start Allocation. It is the rule's `proj` field by default.

A rule whose state has a per-asset axis also implements `port_opt_view(st, i, args...)` on the type of its state, so that a view of the head slices the state. It also implements `Base.copy(st)`, so that the copy of the state that [`partial_fit`](@ref) makes shares no array with the original.

## Arguments

  - `alg`: The concrete rule.
  - `st`: The state of the rule: what the rule keeps from one update to the next, such as a Gram matrix, a belief covariance or the Rule States of its experts. It is `nothing` for a rule that keeps nothing.
  - `w`: The allocation held during the period. It covers the full pinned universe and sums to one.
  - `x`: The price relative of the period. It is `1 .+ r`, one at a gap of an active asset through [`price_relative`](@ref). At a row with an asset that the panel marks inactive, it is a [`MarkedRelatives`](@ref), which holds `NaN` at that asset. [`relative_mask`](@ref) of `x` is the mask of the active assets, or `nothing` when every asset is active, and it reads the type of `x` alone. A rule takes its step on the active assets and passes the mask to [`project`](@ref) as the last argument.
  - `rows`: The rows that the head holds through the period, or `nothing` when the rule reads no rows. It is a [`ReturnsResult`](@ref) whose `X` holds the rows of returns as they arrived, with `NaN` where there was no return, under the pinned names and the Asset Panel of the buffer. A statistic over it, such as the mean of a forecaster, a prior or a re-solve, reads it as the batch verb reads a Returns Result, and reduces to its own Coverage Universe. A kernel over the price relatives reads a gap as one through [`price_relative`](@ref).
  - `set`: The head's Allocation Set. The rule projects onto it through [`project`](@ref).
  - `step`: The [`ProjectionStep`](@ref) of the row, or `nothing` outside a fold. The rule passes it to [`project`](@ref) as the last argument, after the mask.

## Returns

  - `(st', w')::Tuple`: The state of the rule and the allocation for the next period.

# Examples

A rule that projects one fixed raw step at every period. Under a cap of `0.5`, the Euclidean projection moves the excess of the first asset to the other two assets in equal parts.

```jldoctest
julia> struct FixedTarget{T1, T2} <: PortfolioOptimisers.AbstractOnlinePortfolioSelectionAlgorithm
           q::T1
           proj::T2
       end

julia> function PortfolioOptimisers.online_update!(alg::FixedTarget, st, w::AbstractVector,
                                                   x::AbstractVector, rows,
                                                   set::PortfolioOptimisers.AbstractAllocationSet,
                                                   step = nothing,
                                                   ::PortfolioOptimisers.Option{<:AbstractVector} = nothing)
           wh = PortfolioOptimisers.price_adjusted_allocation(w, x)
           return st, PortfolioOptimisers.project(alg.proj, set, alg.q, wh, nothing, step)
       end

julia> rd = ReturnsResult(; nx = ["A", "B", "C"], X = [0.1 -0.1 0.0; 0.0 0.2 -0.05]);

julia> opt = OnlinePortfolioSelection(; rule = FixedTarget([0.8, 0.1, 0.1], EuclideanProjection()),
                                      set = BoundedAllocationSet(;
                                                                 wb = WeightBounds(; lb = 0,
                                                                                   ub = 0.5)));

julia> optimise(opt, rd).w
3-element Vector{Float64}:
 0.5
 0.25
 0.25
```

# Related

  - [`OnlinePortfolioSelection`](@ref)
  - [`online_update!`](@ref)
  - [`AbstractProjectionGeometry`](@ref)
  - [`AbstractAllocationSet`](@ref)
  - [`OnlinePortfolioSelectionState`](@ref)
"""
abstract type AbstractOnlinePortfolioSelectionAlgorithm <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the Projection Geometries in which an Online Selection Rule projects its raw step back onto the Allocation Set.

The geometry belongs to the theorem of the rule. The regret bound of exponentiated gradient is a relative-entropy argument, and its multiplicative update followed by normalisation is the exact Kullback–Leibler projection onto the simplex. The reversion rules are Euclidean, and their sparsity comes from the entries that the Euclidean projection sets to zero. The type bound of the `proj` field of every rule names the geometries that its theorem covers.

# Mathematical definition

A geometry is a potential ``\\Psi``. It projects the raw step onto the Allocation Set in the Bregman divergence of that potential.

```math
\\begin{align}
\\boldsymbol{w}^{+} &= \\underset{\\boldsymbol{w} \\in \\mathcal{W}}{\\arg\\min} \\; D_\\Psi(\\boldsymbol{w}, \\boldsymbol{q})\\,, \\\\
D_\\Psi(\\boldsymbol{w}, \\boldsymbol{q}) &= \\Psi(\\boldsymbol{w}) - \\Psi(\\boldsymbol{q}) - \\nabla \\Psi(\\boldsymbol{q})^\\intercal (\\boldsymbol{w} - \\boldsymbol{q})\\,.
\\end{align}
```

Where:

  - $(math_dict[:w_plus_proj])
  - $(math_dict[:W_aset])
  - $(math_dict[:D_Psi_breg])
  - $(math_dict[:Psi_pot])
  - $(math_dict[:q_raw])

# Interfaces

To implement a new geometry, subtype `AbstractProjectionGeometry` and implement the following method for every Allocation Set that it projects onto:

  - `project(proj::AbstractProjectionGeometry, set::AbstractAllocationSet, q::AbstractVector, w::AbstractVector) -> AbstractVector`: The projection of the raw step `q` onto `set` in this geometry, as a new vector. A rule does not call this method itself. It calls the entry `project(proj, set, q, w, imsk, step)`. The entry views the geometry and the set at the Investable Mask `imsk`, and calls this method. It then checks the budget of the answer, and an answer that misses the budget records a Held Step on the [`ProjectionStep`](@ref) `step`.

## Arguments

  - `proj`: The geometry.
  - `set`: The Allocation Set, with its bounds resolved to vectors.
  - `q`: The raw step of the rule, before the projection.
  - `w`: The Price-Adjusted Allocation from which the step trades. A turnover ceiling on a [`ProgrammeAllocationSet`](@ref) reads it as its reference, and a Held Step returns it. The bounded set reads it only on a Held Step.

## Returns

  - `w'::AbstractVector`: The projected allocation.

A geometry with no closed form on any set carries its own solver, as [`GramProjection`](@ref) does, and `projection_solver` reads that solver before the solver of the set.

# Examples

A geometry that projects in the norm of a fixed positive diagonal. The asset with the larger weight in the norm moves less.

```jldoctest
julia> struct FixedDiagonal{T} <: PortfolioOptimisers.AbstractProjectionGeometry
           h::T
       end

julia> function PortfolioOptimisers.project(proj::FixedDiagonal, set::BoundedAllocationSet,
                                            q::AbstractVector, w::AbstractVector)
           return PortfolioOptimisers.bounded_quadratic_projection(q, set.wb, proj.h)
       end

julia> set = PortfolioOptimisers.resolve_allocation_set(BoundedAllocationSet(), 2, false, Float64);

julia> PortfolioOptimisers.project(FixedDiagonal([1.0, 3.0]), set, [0.8, 0.8], [0.5, 0.5])
2-element Vector{Float64}:
 0.35
 0.65
```

# Related

  - [`EuclideanProjection`](@ref)
  - [`EntropicProjection`](@ref)
  - [`GramProjection`](@ref)
  - [`project`](@ref)
  - [`AbstractOnlinePortfolioSelectionAlgorithm`](@ref)
"""
abstract type AbstractProjectionGeometry <: AbstractAlgorithm end
"""
    const WfF_ProjG = Union{AbstractJuMPWeightFinaliserFormulation, AbstractProjectionGeometry}

The families of the objective of a [`JuMPWeightFinaliser`](@ref): a deviation from the input weights, or a Projection Geometry.

# Related

  - [`AbstractJuMPWeightFinaliserFormulation`](@ref)
  - [`AbstractProjectionGeometry`](@ref)
  - [`JuMPWeightFinaliser`](@ref)
"""
const WfF_ProjG = Union{AbstractJuMPWeightFinaliserFormulation, AbstractProjectionGeometry}
"""
$(DocStringExtensions.TYPEDEF)

Projects the raw step onto the Allocation Set in squared Euclidean distance.

On the simplex this projection is the sort of [duchi2008](@citet). It sets every entry below its threshold to zero, and that is the source of the sparsity of the reversion rules. It is the default geometry of most rules, among them the reversion and tracking rules, the constant rebalanced portfolio, buy-and-hold and the Newton step.

# Mathematical definition

```math
\\begin{align}
\\Psi(\\boldsymbol{w}) &= \\tfrac{1}{2} \\lVert \\boldsymbol{w} \\rVert_2^2\\,, \\\\
\\mathrm{Proj}_{\\mathcal{W}}(\\boldsymbol{q}) &= \\underset{\\boldsymbol{w} \\in \\mathcal{W}}{\\arg\\min} \\; \\tfrac{1}{2} \\lVert \\boldsymbol{w} - \\boldsymbol{q} \\rVert_2^2\\,, \\\\
w_i(\\theta) &= \\min\\left(\\max\\left(q_i - \\theta,\\, l_i\\right),\\, u_i\\right)\\,.
\\end{align}
```

Where:

  - $(math_dict[:Psi_pot])
  - $(math_dict[:Proj_W_euclid])
  - $(math_dict[:q_raw])
  - $(math_dict[:W_aset])
  - $(math_dict[:lu_i_aset])
  - $(math_dict[:theta_aset])

On a [`BoundedAllocationSet`](@ref) the projection is ``\\boldsymbol{w}(\\theta)`` at the root. The budget ``\\sum_i w_i(\\theta)`` does not increase in ``\\theta``, and it is linear between the kinks at ``q_i - u_i`` and ``q_i - l_i``. The geometry admits a negative lower bound.

# Examples

```jldoctest
julia> EuclideanProjection()
EuclideanProjection()
```

# Related

  - [`AbstractProjectionGeometry`](@ref)
  - [`EntropicProjection`](@ref)
  - [`project`](@ref)
  - [`project_simplex`](@ref)

# References

  - $(ref_dict[:duchi2008]) Section 3, Equations 3 to 6 and Figure 1.
"""
struct EuclideanProjection <: AbstractProjectionGeometry end
"""
$(DocStringExtensions.TYPEDEF)

Projects the raw step onto the Allocation Set in relative entropy.

On the simplex this projection is normalisation, `q / sum(q)`. So the multiplicative update of exponentiated gradient, followed by normalisation, is this projection. Under the simplex bounds the projection keeps every positive entry positive and every zero entry at zero, so a zero in the Start Allocation stays zero for the whole run. The projection refuses a raw step with a negative entry, because the logarithm of a negative number is not defined.

# Mathematical definition

```math
\\begin{align}
\\Psi(\\boldsymbol{w}) &= \\sum_i w_i \\log w_i\\,, \\\\
\\mathrm{Proj}^{\\mathrm{KL}}_{\\mathcal{W}}(\\boldsymbol{q}) &= \\underset{\\boldsymbol{w} \\in \\mathcal{W}}{\\arg\\min} \\; \\sum_i w_i \\log \\frac{w_i}{q_i}\\,, \\\\
w_i(\\theta) &= \\min\\left(\\max\\left(q_i e^{-\\theta},\\, l_i\\right),\\, u_i\\right)\\,.
\\end{align}
```

Where:

  - $(math_dict[:Psi_pot])
  - ``\\mathrm{Proj}^{\\mathrm{KL}}_{\\mathcal{W}}``: Projection onto ``\\mathcal{W}`` in relative entropy.
  - $(math_dict[:q_raw])
  - $(math_dict[:W_aset])
  - $(math_dict[:lu_i_aset])
  - $(math_dict[:theta_aset])

The Bregman divergence of ``\\Psi`` is ``\\sum_i w_i \\log (w_i / q_i) - \\sum_i w_i + \\sum_i q_i``, and on the budget its last two terms are constant. On a [`BoundedAllocationSet`](@ref) the projection is ``\\boldsymbol{w}(\\theta)`` at the root. Under the simplex bounds the root is ``e^{-\\theta} = 1 / \\sum_i q_i``. Under other bounds a floor ``l_i > 0`` lifts a zero entry to ``l_i``, and a cap ``u_i = 0`` sets a positive entry to zero. The budget ``\\sum_i w_i(\\theta)`` does not increase in ``\\theta``, and it is linear in ``e^{-\\theta}`` between the kinks at ``l_i / q_i`` and ``u_i / q_i``. The geometry refuses a negative lower bound. On a [`ProgrammeAllocationSet`](@ref) a constraint can force a weight to zero, and [`clip_at_zero`](@ref) reads it as zero, whatever the sign of the rounding of the solver. That weight then stays zero at every later step, and a step at which the set needs it is a Held Step.

# Examples

```jldoctest
julia> EntropicProjection()
EntropicProjection()
```

# Related

  - [`AbstractProjectionGeometry`](@ref)
  - [`EuclideanProjection`](@ref)
  - [`project`](@ref)

# References

  - $(ref_dict[:helmbold1998]) Section 3, Equations 3.2 and 3.3.
"""
struct EntropicProjection <: AbstractProjectionGeometry end
"""
$(DocStringExtensions.TYPEDEF)

Projects the raw step onto the Allocation Set in the norm of the rule's Gram matrix.

The online Newton step of [agarwal2006](@citet) has a logarithmic regret in this geometry. The projection has no closed form on any set, the bare simplex included, so the geometry carries its own solver and every projection in it is a programme. The rule owns the matrix. [`NewtonStep`](@ref) binds the Gram matrix of its state to the `A` field of the geometry at every step, through [`gram_geometry`](@ref). A geometry with no matrix refuses to project. The head projects the Start Allocation before the rule sees a gradient. The Gram matrix is the identity there, and the geometry is the Euclidean one, so [`projection_geometry`](@ref) returns [`EuclideanProjection`](@ref) for the Newton step.

# Mathematical definition

```math
\\begin{align}
\\Psi(\\boldsymbol{w}) &= \\tfrac{1}{2} \\boldsymbol{w}^\\intercal \\mathbf{A} \\boldsymbol{w}\\,, \\\\
\\mathrm{Proj}^{\\mathbf{A}}_{\\mathcal{W}}(\\boldsymbol{q}) &= \\underset{\\boldsymbol{w} \\in \\mathcal{W}}{\\arg\\min} \\; (\\boldsymbol{w} - \\boldsymbol{q})^\\intercal \\mathbf{A} (\\boldsymbol{w} - \\boldsymbol{q})\\,.
\\end{align}
```

Where:

  - $(math_dict[:Psi_pot])
  - ``\\mathbf{A}``: Gram matrix that the rule binds at the step, symmetric and positive definite.
  - ``\\mathrm{Proj}^{\\mathbf{A}}_{\\mathcal{W}}``: Projection onto ``\\mathcal{W}`` in the norm of ``\\mathbf{A}``.
  - $(math_dict[:q_raw])
  - $(math_dict[:W_aset])

At ``\\mathbf{A} = I`` the projection is the Euclidean one.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    GramProjection(;
        slv::Slv_VecSlv,
        A::Option{<:AbstractMatrix} = nothing
    ) -> GramProjection

Keywords correspond to the struct's fields. The rule binds `A` at each step, and a caller leaves it at `nothing`.

## Validation

  - If `A` is given: `size(A, 1) == size(A, 2)`. A `DimensionMismatch` is thrown otherwise.

# Examples

```jldoctest
julia> GramProjection(; slv = Solver(; solver = nothing))
GramProjection
  slv ┼ Solver
      │          name ┼ String: \"\"
      │        solver ┼ nothing
      │      settings ┼ nothing
      │     check_sol ┼ @NamedTuple{}: NamedTuple()
      │   add_bridges ┴ Bool: true
    A ┴ nothing
```

# Related

  - [`AbstractProjectionGeometry`](@ref)
  - [`EuclideanProjection`](@ref)
  - [`NewtonStep`](@ref)
  - [`project`](@ref)
  - [`gram_geometry`](@ref)

# References

  - $(ref_dict[:agarwal2006]) Section 3, Figure 1 and Theorem 1.
"""
@concrete struct GramProjection <: AbstractProjectionGeometry
    """
    $(field_dict[:slv])
    """
    slv
    """
    The Gram matrix in whose norm the geometry projects. The rule binds it at each step, and it is `nothing` before the rule binds one.
    """
    A
    function GramProjection(slv::Slv_VecSlv, A::Option{<:AbstractMatrix})
        if !isnothing(A)
            @argcheck(size(A, 1) == size(A, 2),
                      DimensionMismatch("the Gram matrix must be square, got $(size(A))"))
        end
        return new{typeof(slv), typeof(A)}(slv, A)
    end
end
function GramProjection(; slv::Slv_VecSlv,
                        A::Option{<:AbstractMatrix} = nothing)::GramProjection
    return GramProjection(slv, A)
end
# A view at the assets `i` is the geometry of weights that are zero at every other asset.
function port_opt_view(proj::GramProjection, i, args...)::GramProjection
    return GramProjection(proj.slv, nothing_scalar_array_view(proj.A, i))
end
"""
    gram_geometry(proj::AbstractProjectionGeometry, A::AbstractMatrix)
    gram_geometry(proj::GramProjection, A::AbstractMatrix)

Returns the geometry in which a rule with a Gram matrix projects at this step.

For a [`GramProjection`](@ref) it is a new geometry with the same solver and with the rule's current matrix `A` in its `A` field. Every other geometry comes back unchanged.

# Related

  - [`GramProjection`](@ref)
  - [`NewtonStep`](@ref)
"""
function gram_geometry(proj::AbstractProjectionGeometry, ::AbstractMatrix)
    return proj
end
function gram_geometry(proj::GramProjection, A::AbstractMatrix)
    return rebuild_struct(proj, (; A = A))
end
"""
$(DocStringExtensions.TYPEDEF)

Limits the allocation to the budget and to per-asset weight bounds, with closed-form projections and no solver.

The default, `BoundedAllocationSet()`, is the simplex. Under the simplex bounds the Euclidean projection is the sort of [duchi2008](@cite), and the entropic projection is normalisation. Under any other bound each projection clips the raw step at one scalar, the root of the budget, which [`breakpoint_root`](@ref) finds exactly from the kinks of the budget. The barrier geometries find their root by bisection. The Euclidean geometry admits a negative lower bound. The entropic and barrier geometries refuse it, because their potentials are not defined below zero.

# Mathematical definition

```math
\\begin{align}
\\mathcal{W} &= \\left\\lbrace \\boldsymbol{w} \\in \\mathbb{R}^N : \\boldsymbol{1}^\\intercal \\boldsymbol{w} = 1,\\; l_i \\leq w_i \\leq u_i \\right\\rbrace\\,.
\\end{align}
```

Where:

  - $(math_dict[:W_aset])
  - $(math_dict[:N])
  - $(math_dict[:lu_i_aset])

The set is not empty when ``\\sum_i l_i \\leq 1 \\leq \\sum_i u_i``. At ``l_i = 0`` and ``u_i = 1`` it is the probability simplex.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    BoundedAllocationSet(;
        wb::Option{<:NameWbE_Wb} = WeightBounds(),
        sets::Option{<:UniverseSets} = nothing
    ) -> BoundedAllocationSet

Keywords correspond to the struct's fields.

## Validation

  - If `wb` is a [`WeightBoundsEstimator`](@ref): `!isnothing(sets)`. An `IsNothingError` is thrown otherwise.
  - `wb` is a [`NameWbE_Wb`](@ref). A bound that reads the returns, such as a [`ScoreWeightBounds`](@ref), would read rows after each Online Update, so the field bound refuses it with a `TypeError`.

## View parameters

[`port_opt_view`](@ref) takes the view of these `@vprop` fields at the selected indices:

  - `wb`: Recursively viewed through [`port_opt_view`](@ref).
  - `sets`: Sliced to the selected indices through [`port_opt_view`](@ref).

# Examples

```jldoctest
julia> BoundedAllocationSet()
BoundedAllocationSet
    wb ┼ WeightBounds
       │   lb ┼ Float64: 0.0
       │   ub ┴ Float64: 1.0
  sets ┴ nothing
```

# Related

  - [`AbstractAllocationSet`](@ref)
  - [`project`](@ref)
  - [`OnlinePortfolioSelection`](@ref)
  - [`WeightBounds`](@ref)

# References

  - $(ref_dict[:duchi2008]) Section 3, Figure 1.
"""
@propagatable @concrete struct BoundedAllocationSet <: AbstractAllocationSet
    """
    $(field_dict[:wb])
    """
    @vprop wb
    """
    $(field_dict[:sets])
    """
    @vprop sets
    function BoundedAllocationSet(wb::Option{<:NameWbE_Wb}, sets::Option{<:UniverseSets})
        if isa(wb, WeightBoundsEstimator)
            @argcheck(!isnothing(sets),
                      IsNothingError("sets cannot be nothing when wb is a WeightBoundsEstimator"))
        end
        return new{typeof(wb), typeof(sets)}(wb, sets)
    end
end
function BoundedAllocationSet(; wb::Option{<:NameWbE_Wb} = WeightBounds(),
                              sets::Option{<:UniverseSets} = nothing)::BoundedAllocationSet
    return BoundedAllocationSet(wb, sets)
end
"""
    resolve_allocation_set(set::BoundedAllocationSet, N::Integer, strict::Bool, datatype::DataType)
    resolve_allocation_set(set::Nothing, N::Integer, strict::Bool, datatype::DataType)

Resolves the weight bounds of a [`BoundedAllocationSet`](@ref) to vectors over `N` assets.

[`weight_bounds_constraints`](@ref) does the work, with the set's `sets` for a bound that names assets. A [`WeightBoundsEstimator`](@ref) resolves a side that it states as a scalar to that scalar, and the projections read a bound at each asset. So a second call expands the resolved pair to `N` entries. The set that comes back keeps its `sets`.

The empty slot, `nothing`, resolves to the bare simplex over `N` assets, the resolved default `BoundedAllocationSet()`. An [`ExpertMixture`](@ref) that holds no Expert Set reads it.

# Related

  - [`BoundedAllocationSet`](@ref)
  - [`weight_bounds_constraints`](@ref)
"""
function resolve_allocation_set(set::BoundedAllocationSet, N::Integer, strict::Bool,
                                datatype::DataType)
    wb = weight_bounds_constraints(set.wb, set.sets; N = N, strict = strict,
                                   datatype = datatype)
    wb = weight_bounds_constraints(wb; N = N, datatype = datatype)
    return BoundedAllocationSet(; wb = wb, sets = set.sets)
end
function resolve_allocation_set(::Nothing, N::Integer, strict::Bool, datatype::DataType)
    return resolve_allocation_set(BoundedAllocationSet(), N, strict, datatype)
end
function rows_needed(::BoundedAllocationSet)
    return 0
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Checks whether a resolved bound is `(0, 1)` at every asset. The bound is then the simplex, and the projection is a sort or a normalisation, not a root.

# Related

  - [`project`](@ref)
  - [`BoundedAllocationSet`](@ref)
"""
function simplex_bounds(wb::WeightBounds)::Bool
    return all(iszero, wb.lb) && all(isone, wb.ub)
end
"""
    feasible_bounds(wb::WeightBounds)
    feasible_bounds(set::BoundedAllocationSet)
    feasible_bounds(set::AbstractAllocationSet)

Checks whether an allocation on the budget lies between the resolved bounds, `sum(wb.lb) <= 1 <= sum(wb.ub)` up to rounding.

Each side allows the rounding of its own sum, [`budget_rounding`](@ref). Ten caps of `0.1` sum to a number just below one, and nine floors of `1 / 9` sum to a number just above it. Each pair of bounds holds one allocation, the caps or the floors, and a projection returns it.

A side that is `nothing` states no bound, and its sum is `-Inf` for the lower side and `Inf` for the upper side. A [`ProgrammeAllocationSet`](@ref) keeps such a side as the caller gave it.

A [`BoundedAllocationSet`](@ref) answers for its own bounds. Any other set answers `true`, because its projection settles what it does on an infeasible set.

# Related

  - [`project`](@ref)
  - [`assert_feasible_bounds`](@ref)
  - [`budget_rounding`](@ref)
"""
function feasible_bounds(wb::WeightBounds)::Bool
    lb, ub = something(wb.lb, -Inf), something(wb.ub, Inf)
    sl, su = sum(lb), sum(ub)
    return sl - budget_rounding(typeof(sl), length(lb)) <=
           1 <=
           su + budget_rounding(typeof(su), length(ub))
end
function feasible_bounds(set::BoundedAllocationSet)::Bool
    return feasible_bounds(set.wb)
end
function feasible_bounds(::AbstractAllocationSet)::Bool
    return true
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Refuses a resolved bound that no allocation on the budget satisfies.

# Validation

  - `sum(wb.lb) <= 1 <= sum(wb.ub)` up to rounding, through [`feasible_bounds`](@ref). An `ArgumentError` is thrown otherwise.

# Related

  - [`project`](@ref)
  - [`BoundedAllocationSet`](@ref)
"""
function assert_feasible_bounds(wb::WeightBounds)::Nothing
    @argcheck(feasible_bounds(wb),
              ArgumentError("no allocation summing to one lies between the resolved bounds: `Σ lb = $(sum(something(wb.lb, -Inf)))` and `Σ ub = $(sum(something(wb.ub, Inf)))`, and the budget is one."))
    return nothing
end
"""
$(DocStringExtensions.TYPEDEF)

Records a Held Step, a projection of one row that did not give an allocation on the budget, so the step traded nothing.

A projection onto a [`ProgrammeAllocationSet`](@ref), or in a [`GramProjection`](@ref), is a programme, and a programme can fail. It is infeasible on a day when a turnover ceiling and a cap cannot both hold. It can also time out, stop a MIP at its limit, or meet a covariance cone with no finite data on its first rows. A closed-form root can also miss the budget in floating point, as [`budget_or_held_step`](@ref) states. The step then returns the Price-Adjusted Allocation that it got, the book that the fund already holds, so the fund trades nothing. The state of the rule still takes in the row. The head warns once with the timestamp of the row. Its Recursion Result carries the record of the last folded row inside an [`OptimisationSuccess`](@ref), so a fallback chain never runs on a hold. A step never throws on a failed solve, and never falls back to a weaker set, because a constraint that the step drops on the day it binds does not constrain.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`ProgrammeAllocationSet`](@ref)
  - [`project`](@ref)
  - [`OnlinePortfolioSelectionState`](@ref)
  - [`JuMPResult`](@ref)
"""
@concrete struct HeldStep
    """
    The timestamp of the row whose projection the step held. It is the index of the row in the fold when the rows have no timestamps, and `nothing` outside a fold.
    """
    ts
    """
    The projection of the row that the step held, and the reason.
    """
    reason
    """
    The solver trials of the failed programme, the `trials` of a [`JuMPResult`](@ref), or `nothing` when the projection built no programme.
    """
    trials
    function HeldStep(ts::T1, reason::T2, trials::T3) where {T1, T2 <: AbstractString, T3}
        return new{T1, T2, T3}(ts, reason, trials)
    end
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the context of one row for every projection of that row: the rows that the head holds, the timestamp of the row, the head's flags and the Held Steps recorded so far.

The head builds one step for each row, and passes it as an argument to [`online_update!`](@ref), [`rule_state_seed`](@ref) and [`project`](@ref). A rule passes it on to each projection and to each reader of the head's fields. Every projection of the row reads one set of rows and writes one log, also those of the experts of a mixture and that of its blend. The covariance cone and the tracking error of a programme set read the rows of the step. A projection that fails records its Held Step on the step. The rows are the ones that the update gets, a [`ReturnsResult`](@ref) of the rows as they arrived, under the pinned names and the Asset Panel of the buffer. So a programme set fits its prior through [`buffer_returns_result`](@ref), as a batch head does. The source `x_src` of the head's step goes on the step too. A reader of the rows inside a rule reads them in the frame of the head through [`head_frame_returns`](@ref), for example the refit of a forecaster or the row selector of a leader.

A call with a `nothing` step is a call outside a fold. Its projection reads no rows, reports a hold as a warning, and reads the defaults of [`OnlinePortfolioSelection`](@ref) for `relist`, `restart`, `unpriced` and `w0`. The `strict` flag of the head is not on the step. The head writes it into a [`ProgrammeAllocationSet`](@ref) when it resolves the set for a fold, and each reader of the set reads it from the set.

The step is an argument and not a value that a scope holds. Each reader then compiles for the concrete type of the step, and a read costs nothing.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

```julia
ProjectionStep(; rows::Option{<:ReturnsResult} = nothing, ts = nothing,
               x_src::Option{<:AbstractReturnsSource} = nothing, relist = ResumeRelisting(),
               restart = UniformRestart(), unpriced = DropUnpricedAsset(),
               amsk::Option{BitVector} = nothing, w0::Option{<:AbstractVector} = nothing,
               held::Vector{HeldStep} = HeldStep[])
```

Keywords correspond to the struct's fields. The defaults are those of [`OnlinePortfolioSelection`](@ref). The constructor of the head checks `relist` and `restart`, and this constructor does not check them.

# Examples

```jldoctest
julia> step = PortfolioOptimisers.ProjectionStep(; ts = 1);

julia> PortfolioOptimisers.record_held_step!(step, "a programme did not solve", nothing);

julia> only(step.held).reason
"a programme did not solve"
```

# Related

  - [`online_update!`](@ref)
  - [`record_held_step!`](@ref)
  - [`buffer_returns_result`](@ref)
  - [`head_frame_returns`](@ref)
  - [`HeldStep`](@ref)
  - [`project`](@ref)
"""
@concrete struct ProjectionStep
    """
    The rows that the head holds through the period, a [`ReturnsResult`](@ref) of the rows as they arrived, or `nothing`.
    """
    rows
    """
    The timestamp of the row, or the index of the row in the fold.
    """
    ts
    """
    The source of the head's step, `nothing` or an [`AbstractReturnsSource`](@ref). A rule that reads the returns of the rows reads them in excess of the benchmark when it is [`ExcessSource`](@ref), through [`head_frame_returns`](@ref).
    """
    x_src
    """
    The head's `relist` rule, an [`AbstractRelistingAlgorithm`](@ref). Every rule reads it through [`projection_step_relist`](@ref).
    """
    relist
    """
    The head's `restart` rule, an [`AbstractBookRestart`](@ref) or `nothing`. A step reads it through [`projection_step_restart`](@ref).
    """
    restart
    """
    The head's `unpriced` rule, an [`AbstractUnpricedAssetAlgorithm`](@ref). Every projection reads it through [`projection_step_unpriced`](@ref).
    """
    unpriced
    """
    The active mask of the row, which [`HoldWholeStep`](@ref) reads, from [`unpriced_row_mask`](@ref). It is `nothing` under [`DropUnpricedAsset`](@ref), and at a row with no inactive asset.
    """
    amsk
    """
    The head's Start Allocation `w0`, or `nothing` for the uniform start. A restart and a reset read it through [`projection_step_start`](@ref).
    """
    w0
    """
    The Held Steps recorded during this row, in the order in which their projections failed.
    """
    held::Vector{HeldStep}
end
function ProjectionStep(; rows::Option{<:ReturnsResult} = nothing, ts = nothing,
                        x_src::Option{<:AbstractReturnsSource} = nothing,
                        relist = ResumeRelisting(), restart = UniformRestart(),
                        unpriced = DropUnpricedAsset(), amsk::Option{BitVector} = nothing,
                        w0::Option{<:AbstractVector} = nothing,
                        held::Vector{HeldStep} = HeldStep[])
    return ProjectionStep(rows, ts, x_src, relist, restart, unpriced, amsk, w0, held)
end
"""
    record_held_step!(step::Nothing, reason::AbstractString, trials)
    record_held_step!(step::ProjectionStep, reason::AbstractString, trials)

Records a Held Step on the [`ProjectionStep`](@ref) `step`. Outside a fold, `step` is `nothing`, and the function warns at once and records nothing.

# Related

  - [`HeldStep`](@ref)
  - [`ProjectionStep`](@ref)
"""
function record_held_step!(::Nothing, reason::AbstractString, ::Any)
    @warn("Held Step outside an Online Update: $reason", maxlog = log_limit(:warn),
          _id = @log_id())
    return nothing
end
function record_held_step!(step::ProjectionStep, reason::AbstractString, trials)
    push!(step.held, HeldStep(step.ts, reason, trials))
    return nothing
end
"""
    projection_step_rows(step::Nothing)
    projection_step_rows(step::ProjectionStep)

Returns the rows that the [`ProjectionStep`](@ref) `step` holds, or `nothing` outside a fold.

# Related

  - [`ProjectionStep`](@ref)
  - [`set_allocation_set_constraints!`](@ref)
"""
function projection_step_rows(::Nothing)
    return nothing
end
function projection_step_rows(step::ProjectionStep)
    return step.rows
end
"""
    projection_step_source(step::Nothing)
    projection_step_source(step::ProjectionStep)

Returns the source `x_src` of the head that the [`ProjectionStep`](@ref) `step` holds, or `nothing` outside a fold.

The source gives the frame of the head, in which a rule reads the rows, see [`head_frame_returns`](@ref) and [`refit_rows`](@ref).

# Related

  - [`ProjectionStep`](@ref)
  - [`head_frame_returns`](@ref)
  - [`refit_rows`](@ref)
"""
function projection_step_source(::Nothing)
    return nothing
end
function projection_step_source(step::ProjectionStep)
    return step.x_src
end
"""
    head_frame_returns(rows::ReturnsResult, step::Option{<:ProjectionStep})

Returns the returns of the rows that a rule reads, in the frame of the head.

The returns are in excess of the benchmark when the head's `x_src` is [`ExcessSource`](@ref), and as they arrived otherwise.

The head's `x_src` comes from the [`ProjectionStep`](@ref) `step`, through [`projection_step_source`](@ref), and it is `nothing` outside a fold. The rows themselves stay raw, so a prior or a leader that reads them reads its own source. The function never builds a [`ReturnsResult`](@ref): it gives the matrix of [`benchmark_relative_returns`](@ref).

# Validation

  - The head's `x_src` is not [`ExcessSource`](@ref), or `rows` carries a benchmark. An `ArgumentError` is thrown otherwise, through [`benchmark_relative_returns`](@ref).
  - `rows` holds returns, which the rows of the head always do. A `TypeError` is thrown otherwise.

# Related

  - [`ProjectionStep`](@ref)
  - [`benchmark_relative_returns`](@ref)
  - [`OnlinePortfolioSelection`](@ref)
"""
function head_frame_returns(rows::ReturnsResult, step::Option{<:ProjectionStep})
    # The rows of the head always hold returns, so the frame is a matrix and never `nothing`.
    return benchmark_relative_returns(rows, projection_step_source(step))::MatNum
end
"""
    project(proj::EuclideanProjection, set::BoundedAllocationSet, q::AbstractVector, w::AbstractVector)
    project(proj::EntropicProjection, set::BoundedAllocationSet, q::AbstractVector, w::AbstractVector)

Projects a rule's raw step onto a [`BoundedAllocationSet`](@ref) in the Euclidean or the entropic geometry.

These are the closed-form arms of the Constrained Update. Under the simplex bounds the Euclidean arm is the sort of [`project_simplex`](@ref), and the entropic arm is normalisation. Under any other bound each arm finds the root of its budget exactly, from the kinks of the budget, through [`breakpoint_root`](@ref). The entry of a rule, [`project`](@ref) with a mask and a [`ProjectionStep`](@ref), checks the budget of the answer through [`budget_or_held_step`](@ref). A root whose allocation misses the budget in floating point gives the Held Step there.

# Mathematical definition

```math
\\begin{align}
w^{+}_i &= \\min\\left(\\max\\left(q_i - \\theta,\\, l_i\\right),\\, u_i\\right) \\quad \\text{(Euclidean)}\\,, \\\\
w^{+}_i &= \\min\\left(\\max\\left(q_i e^{-\\theta},\\, l_i\\right),\\, u_i\\right) \\quad \\text{(entropic)}\\,, \\\\
\\sum_i w^{+}_i &= 1\\,.
\\end{align}
```

Where:

  - $(math_dict[:w_plus_proj])
  - $(math_dict[:q_raw])
  - $(math_dict[:lu_i_aset])
  - $(math_dict[:theta_aset])

Each form is the KKT solution of the projection in its geometry, and ``\\theta`` is the multiplier of the budget. In the entropic form a zero entry stays at ``l_i`` for every ``\\theta``. So the entropic arm needs ``q_i \\geq 0``, ``\\sum_i q_i > 0``, ``l_i \\geq 0``, and ``\\sum_{q_i > 0} u_i + \\sum_{q_i = 0} l_i \\geq 1``.

# Algorithm

Under [`EuclideanProjection`](@ref):

 1. When the bounds are the simplex bounds, refuse a non-finite `q` with [`assert_finite_raw_step`](@ref), and return [`project_simplex`](@ref) of `q`.
 2. Otherwise, return the allocation at the root, with [`bounded_quadratic_projection`](@ref) at unit weights.

Under [`EntropicProjection`](@ref):

 1. Refuse a non-finite `q`, a `q` with a negative entry, and a `q` that sums to zero.
 2. Read an absent lower bound as zero with [`geometry_weight_bounds`](@ref). When the bounds are the simplex bounds, return `q ./ sum(q)`.
 3. Refuse a negative lower bound, and bounds that no allocation on the budget satisfies, with [`assert_feasible_bounds`](@ref).
 4. Refuse a `q` that cannot reach the budget, because its zeros stay at their floors and its positive entries stop at their caps. The test allows the rounding of the sum, [`budget_rounding`](@ref).
 5. Find the scale `t` at which `sum(clamp.(t .* q, lb, ub))` is one, with [`breakpoint_root`](@ref) over the kinks `lb ./ q` and `ub ./ q`. The search runs in `-t`, in which the budget does not increase.
 6. Return `clamp.(t .* q, lb, ub)`.

# Arguments

  - `proj`: The geometry.
  - `set`: The set, with its bounds resolved.
  - `q`: The raw step.
  - `w`: The Price-Adjusted Allocation from which the step trades. These arms do not read it.

# Validation

  - `all(isfinite, q)`. A `DomainError` is thrown otherwise.
  - `sum(lb) <= 1 <= sum(ub)` up to rounding over the resolved bounds, off the simplex bounds. An `ArgumentError` is thrown otherwise.
  - Under [`EntropicProjection`](@ref): `all(>=(0), q)`, `sum(q) > 0`, `all(>=(0), lb)` and `sum(ifelse.(q .> 0, ub, lb)) >= 1` up to rounding, with an absent lower bound at zero. A `DomainError` is thrown otherwise.

# Returns

  - `w'::Vector`: The projected allocation as a new vector.

# Related

  - [`AbstractProjectionGeometry`](@ref)
  - [`BoundedAllocationSet`](@ref)
  - [`project_simplex`](@ref)
  - [`bounded_quadratic_projection`](@ref)
  - [`breakpoint_root`](@ref)
  - [`budget_or_held_step`](@ref)
"""
function project(::EuclideanProjection, set::BoundedAllocationSet, q::AbstractVector,
                 ::AbstractVector)
    wb = set.wb
    if simplex_bounds(wb)
        assert_finite_raw_step(q)
        return project_simplex(q)
    end
    return bounded_quadratic_projection(q, wb)
end
function project(proj::EntropicProjection, set::BoundedAllocationSet, q::AbstractVector,
                 ::AbstractVector)
    assert_finite_raw_step(q)
    @argcheck(all(x -> x >= zero(x), q),
              DomainError(q,
                          "the entropic projection is defined on non-negative raw steps alone: `log w` is undefined below zero"))
    s = sum(q)
    @argcheck(s > zero(s),
              DomainError(q,
                          "the entropic projection needs a positive entry to normalise: a raw step of zeros has no projection onto the simplex"))
    wb = geometry_weight_bounds(proj, set.wb)
    if simplex_bounds(wb)
        return q ./ s
    end
    @argcheck(all(x -> x >= zero(x), wb.lb),
              DomainError(wb.lb,
                          "the entropic projection admits no negative lower bound: `log w` is undefined below zero"))
    assert_feasible_bounds(wb)
    # A zero entry sits at its floor at every scale, so the positive entries must reach the
    # budget at their caps.
    c = sum(i -> ifelse(q[i] > zero(s), wb.ub[i], wb.lb[i]), eachindex(q, wb.lb, wb.ub))
    @argcheck(c >= one(c) - budget_rounding(length(q), c, wb.lb, wb.ub),
              DomainError(q,
                          "the zeros of the raw step stay at their floors under the entropic projection, and the caps of the remaining assets do not reach the budget"))
    # `Σ clip(t q, lb, ub)` is piecewise linear and non-decreasing in the scale `t`, with its
    # kinks at `lb / q` and `ub / q`; the root is taken in `-t`, where it is non-increasing.
    t = -breakpoint_root(u -> sum(i -> clamp(-u * q[i], wb.lb[i], wb.ub[i]),
                                  eachindex(q, wb.lb, wb.ub)), [-wb.lb ./ q; -wb.ub ./ q])
    return clamp.(t .* q, wb.lb, wb.ub)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Refuses a raw step with a non-finite entry, because no projection of an infinite or undefined step lies on the budget.

# Validation

  - `all(isfinite, q)`. A `DomainError` is thrown otherwise.

# Related

  - [`project`](@ref)
  - [`bounded_quadratic_projection`](@ref)
"""
function assert_finite_raw_step(q::AbstractVector)::Nothing
    @argcheck(all(isfinite, q),
              DomainError(q,
                          "the projection is defined on finite raw steps alone: an infinite or `NaN` entry has no projection onto the budget"))
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the projected allocation `wn` when it meets the budget, and the Held Step otherwise.

A root found from the kinks is exact on every input whose kinks floating point can hold. The root of a barrier geometry can lose its budget to cancellation, when a base is far larger than the step it restores. This function catches that loss, so no allocation off the budget reaches the rule. The entry of a rule, [`project`](@ref) with a mask and a step, calls it on the answer of every geometry that has no programme. A geometry of a user gets the same check.

# Algorithm

 1. When `wn` meets the budget, by [`meets_budget`](@ref), return `wn`.
 2. Otherwise, record a Held Step on `step` with [`record_held_step!`](@ref). Its reason names the set, the geometry and the sum, and it has no solver trials.
 3. Return a copy of `w`, as a failed projection programme of [`project`](@ref) does.

# Arguments

  - `wn`: The projected allocation.
  - `w`: The Price-Adjusted Allocation the step trades from.
  - `proj`: The geometry, named in the record.
  - `set`: The set, named in the record.
  - `step`: The [`ProjectionStep`](@ref) of the row, or `nothing` outside a fold.

# Returns

  - `w'::Vector`: `wn`, or `w` copied on a Held Step.

# Related

  - [`project`](@ref)
  - [`meets_budget`](@ref)
  - [`HeldStep`](@ref)
"""
function budget_or_held_step(wn::AbstractVector, w::AbstractVector,
                             proj::AbstractProjectionGeometry, set::AbstractAllocationSet,
                             step::Option{<:ProjectionStep})
    if meets_budget(wn, proj, set)
        return wn
    end
    record_held_step!(step,
                      "the projection onto the `$(nameof(typeof(set)))` in the `$(nameof(typeof(proj)))` geometry did not meet the budget in floating point, its allocation sums to $(sum(wn)), and the step trades nothing",
                      nothing)
    return copy(w)
end
"""
    meets_budget(w::AbstractVector, proj::AbstractProjectionGeometry,
                 set::AbstractAllocationSet) -> Bool
    meets_budget(w::AbstractVector, proj::AbstractProjectionGeometry,
                 set::BoundedAllocationSet) -> Bool

Tests whether a projected allocation sums to the budget of one.

The tolerance is the default of `isapprox`, a relative error of `sqrt(eps)` of the type of the sum, `1.49e-8` for `Float64`.

A [`BoundedAllocationSet`](@ref) also takes the sum that its bounds hold, when they miss one by rounding alone. For example, 41 caps of `Float32(1 / 41)` sum to `1 - 3.7e-8`. [`feasible_bounds`](@ref) accepts these caps, and they are the one allocation of the set. In `Float64` their sum misses one by more than the tolerance above. A miss is an error of the projection when the bounds leave room for a sum of one. The function then returns `false`.

# Mathematical definition

```math
\\begin{align}
c &= \\sum_{i : w_i > l_i} u_i + \\sum_{i : w_i \\leq l_i} l_i\\,, \\\\
\\beta &= \\min\\left(\\max\\left(1,\\, \\sum_i l_i\\right),\\, c\\right)\\,.
\\end{align}
```

Where:

  - $(math_dict[:w_i_asset])
  - $(math_dict[:lu_i_aset]) They are the bounds that the projection reads, see [`geometry_weight_bounds`](@ref).
  - ``c``: The largest sum that the bounds permit. An asset at its floor counts at the floor. A zero entry of a raw step stays there in the entropic and the barrier geometries.
  - ``\\beta``: The sum nearest to one that the bounds permit.

# Algorithm

 1. Return `true` when the sum is one to the tolerance of `isapprox`.
 2. For any other set than a [`BoundedAllocationSet`](@ref), return `false`.
 3. Read the bounds of the set with [`geometry_weight_bounds`](@ref), in which an absent lower bound is zero under a geometry with no negative weight. Compute ``\\beta`` in the type of the sum. Return `false` when it misses one by more than [`budget_rounding`](@ref), for the types of the weights and the bounds.
 4. Return whether the sum is ``\\beta`` to the tolerance of `isapprox`.

# Arguments

  - `w`: The projected allocation.
  - `proj`: The geometry of the projection.
  - `set`: The set, with its bounds resolved.

# Returns

  - `flag::Bool`: `true` when the allocation meets the budget.

# Related

  - [`budget_or_held_step`](@ref)
  - [`feasible_bounds`](@ref)
  - [`geometry_weight_bounds`](@ref)
  - [`budget_rounding`](@ref)
"""
function meets_budget(w::AbstractVector, ::AbstractProjectionGeometry,
                      ::AbstractAllocationSet)::Bool
    s = sum(w)
    return isapprox(s, one(s))
end
function meets_budget(w::AbstractVector, proj::AbstractProjectionGeometry,
                      set::BoundedAllocationSet)::Bool
    s = sum(w)
    if isapprox(s, one(s))
        return true
    end
    (; lb, ub) = geometry_weight_bounds(proj, set.wb)
    # A sum in the type of the bounds rounds by more than the difference that the test reads.
    z = zero(s)
    c = sum(i -> z + ifelse(w[i] > lb[i], ub[i], lb[i]), eachindex(w, lb, ub))
    b = clamp(one(s), sum(x -> z + x, lb), c)
    return abs(b - one(s)) <= budget_rounding(length(w), s, lb, ub) && isapprox(s, b)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Projects a raw step onto a bounded set in the norm of a non-negative diagonal `h`, at the exact root of the budget.

At `h = 1`, the default, it is the Euclidean arm of [`project`](@ref) off the simplex bounds. With the gradient mass of [`AdaptiveSubgradient`](@ref) in `h`, it is the [`DiagonalProjection`](@ref) on every bound.

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{w}^{+} &= \\underset{\\boldsymbol{w} \\in \\mathcal{W}}{\\arg\\min} \\; \\tfrac{1}{2} \\sum_i h_i (w_i - q_i)^2\\,, \\\\
w_i(\\theta) &= \\min\\left(\\max\\left(q_i - \\theta / h_i,\\, l_i\\right),\\, u_i\\right)\\,.
\\end{align}
```

Where:

  - $(math_dict[:w_plus_proj])
  - $(math_dict[:W_aset])
  - $(math_dict[:h_diag_norm])
  - $(math_dict[:q_raw])
  - $(math_dict[:lu_i_aset])
  - $(math_dict[:theta_aset])

When every ``h_i`` is positive, the projection is ``\\boldsymbol{w}(\\theta)`` at the root. The budget ``\\sum_i w_i(\\theta)`` does not increase in ``\\theta``, and it is linear between the kinks at ``h_i (q_i - u_i)`` and ``h_i (q_i - l_i)``, so the line through the two kinks that bracket the root gives the root exactly.

When some ``h_i`` is zero, the norm is a seminorm. Let ``P = \\{i : h_i > 0\\}`` and ``Z = \\{i : h_i = 0\\}``. The objective is strictly convex in ``\\boldsymbol{w}_P``, so every minimiser has the same ``\\boldsymbol{w}_P``, and only ``\\boldsymbol{w}_Z`` is free. The function returns the limit of the projection in ``\\mathrm{diag}(\\boldsymbol{h} + \\delta \\boldsymbol{1})`` as ``\\delta \\to 0^{+}``. That limit is the minimiser nearest ``\\boldsymbol{q}`` in the Euclidean norm. Let ``r = 1 - \\sum_{i \\in P} \\min(\\max(q_i, l_i), u_i)``. Then:

  - If ``\\sum_{i \\in Z} l_i \\leq r \\leq \\sum_{i \\in Z} u_i``, each ``w_i`` with ``i \\in P`` is ``\\min(\\max(q_i, l_i), u_i)``, and ``\\boldsymbol{w}_Z`` is the Euclidean projection of ``\\boldsymbol{q}_Z`` onto its bounds at the budget ``r``.
  - If ``r > \\sum_{i \\in Z} u_i``, each ``w_i`` with ``i \\in Z`` is ``u_i``, and ``\\boldsymbol{w}_P`` is the projection of ``\\boldsymbol{q}_P`` in ``\\mathrm{diag}(\\boldsymbol{h}_P)`` at the budget ``1 - \\sum_{i \\in Z} u_i``.
  - If ``r < \\sum_{i \\in Z} l_i``, the same holds with ``l_i`` in place of ``u_i``.

With no positive ``h_i``, ``P`` is empty and the projection is the Euclidean one.

A ``\\boldsymbol{q}`` between its bounds whose sum ``s`` misses one by rounding alone is in the set already, and the projection renormalises it, as [`project_simplex`](@ref) does:

```math
\\begin{align}
w^{+}_i &= \\min\\left(\\max\\left(q_i / s,\\, l_i\\right),\\, u_i\\right) \\quad \\text{if } l_j \\leq q_j \\leq u_j \\text{ for every } j \\text{ and } \\lvert s - 1 \\rvert \\leq (N + 1) \\varepsilon\\,.
\\end{align}
```

Where:

  - ``w^{+}_i``: Entry of the projection for asset ``i``.
  - ``s``: Sum of the entries of ``\\boldsymbol{q}``.
  - $(math_dict[:N])
  - $(math_dict[:eps_machine])

The bound ``(N + 1) \\varepsilon`` is [`budget_rounding`](@ref). The root of such a step is a rounding, and when ``s < 1`` it lifts every entry at a zero lower bound to ``-\\theta / h_i > 0``. A rule that multiplies its allocation then compounds that residue as a real holding. The quotient keeps such an entry exactly zero, and the clip keeps every entry between its bounds.

# Algorithm

 1. Refuse a non-finite `q` with [`assert_finite_raw_step`](@ref), bounds that no allocation on the budget satisfies with [`assert_feasible_bounds`](@ref), and a negative or `NaN` entry of `h`.
 2. Sum `q`, giving `s`. When every entry of `q` is between its bounds and `abs(s - 1)` is at most [`budget_rounding`](@ref), return `clamp.(q ./ s, lb, ub)`. Stop.
 3. When every entry of `h` is positive, return the projection at the budget one with [`budget_root_projection`](@ref). Stop.
 4. When no entry of `h` is positive, return the projection at unit weights and the budget one with [`budget_root_projection`](@ref). Stop.
 5. Otherwise, split the assets into `pos`, where `h` is positive, and `zer`, where it is zero. Clip `q[pos]` to its bounds, and form `r`, the budget that the clipped entries leave.
 6. When `r` is above the sum of the upper bounds of `zer`, hold `zer` at those bounds, and project `q[pos]` at the budget that they leave with [`budget_root_projection`](@ref). Do the same with the lower bounds when `r` is below their sum.
 7. Otherwise, keep the clipped `q[pos]`, and project `q[zer]` at unit weights and the budget `r` with [`budget_root_projection`](@ref).
 8. Return the two parts as one vector.

# Arguments

  - `q`: The raw step.
  - `wb`: The resolved bounds.
  - `h`: The diagonal of the norm, non-negative.

# Validation

  - `all(isfinite, q)`. A `DomainError` is thrown otherwise.
  - `Σ lb ≤ 1 ≤ Σ ub` up to rounding over the resolved bounds. An `ArgumentError` is thrown otherwise.
  - `all(>= 0, h)`. A `DomainError` is thrown otherwise.

# Returns

  - `w'::Vector`: The projected allocation, a new vector.

# Related

  - [`project`](@ref)
  - [`budget_root_projection`](@ref)
  - [`breakpoint_root`](@ref)
  - [`budget_rounding`](@ref)
  - [`EuclideanProjection`](@ref)
  - [`DiagonalProjection`](@ref)
"""
function bounded_quadratic_projection(q::AbstractVector, wb::WeightBounds,
                                      h::AbstractVector = fill(one(eltype(q)), length(q)))
    assert_finite_raw_step(q)
    assert_feasible_bounds(wb)
    # An entry that is negative or `NaN` is in neither `pos` nor `zer` below.
    @argcheck(all(x -> x >= zero(x), h), DomainError(h, "h must be non-negative"))
    lb, ub = wb.lb, wb.ub
    s = sum(q)
    # A step already in the set: its root is a rounding that lifts a zero entry.
    if abs(s - one(s)) <= budget_rounding(typeof(s), length(q)) &&
       all(i -> lb[i] <= q[i] <= ub[i], eachindex(q, lb, ub))
        return clamp.(q ./ s, lb, ub)
    end
    pos = findall(x -> x > zero(x), h)
    if length(pos) == length(h)
        return budget_root_projection(q, lb, ub, h, one(eltype(q)))
    elseif isempty(pos)
        return budget_root_projection(q, lb, ub, fill(one(eltype(q)), length(q)),
                                      one(eltype(q)))
    end
    # The limit of the projection in `h + δ` as `δ → 0⁺`: the assets of the norm keep their
    # clipped step while the others can absorb the rest of the budget, and the others then
    # take their Euclidean projection. Otherwise the others sit at the bound they reach.
    zer = findall(iszero, h)
    wp = clamp.(q[pos], lb[pos], ub[pos])
    r = one(eltype(wp)) - sum(wp)
    lz, uz = sum(lb[zer]), sum(ub[zer])
    wz = if r > uz
        wp = budget_root_projection(q[pos], lb[pos], ub[pos], h[pos], one(uz) - uz)
        ub[zer]
    elseif r < lz
        wp = budget_root_projection(q[pos], lb[pos], ub[pos], h[pos], one(lz) - lz)
        lb[zer]
    else
        budget_root_projection(q[zer], lb[zer], ub[zer], fill(one(eltype(q)), length(zer)),
                               r)
    end
    wn = Vector{promote_type(eltype(wp), eltype(wz))}(undef, length(q))
    wn[pos] .= wp
    wn[zer] .= wz
    return wn
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Projects `q` onto its bounds at the budget `c`, in the norm of a positive diagonal `h`.

This is the scalar root of [`bounded_quadratic_projection`](@ref). The function finds the root `θ` of ``\\sum_i \\min(\\max(q_i - \\theta / h_i, l_i), u_i) = c`` with [`breakpoint_root`](@ref), over the kinks ``h_i (q_i - u_i)`` and ``h_i (q_i - l_i)``, and returns the clipped step at that root. It does not check that the bounds reach `c`. The caller passes a budget that they reach.

# Arguments

  - `q`: The raw step.
  - `lb`, `ub`: The lower and upper bounds, one entry for each entry of `q`.
  - `h`: The diagonal of the norm, positive.
  - `c`: The budget.

# Returns

  - `w'::Vector`: The projected vector, a new vector.

# Related

  - [`bounded_quadratic_projection`](@ref)
  - [`breakpoint_root`](@ref)
"""
function budget_root_projection(q::AbstractVector, lb::AbstractVector, ub::AbstractVector,
                                h::AbstractVector, c::Real)
    # `Σ clip(q − θ / h, lb, ub)` is piecewise linear and non-increasing in `θ`, with its
    # kinks at `h (q − ub)` and `h (q − lb)`.
    theta = breakpoint_root(t -> sum(i -> clamp(q[i] - t / h[i], lb[i], ub[i]),
                                     eachindex(q, h, lb, ub)),
                            [h .* (q .- ub); h .* (q .- lb)], c)
    return clamp.(q .- theta ./ h, lb, ub)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Finds, from its kinks `x`, the point at which a non-increasing, piecewise linear budget function `f` crosses the budget `c`, one by default.

The Euclidean, diagonal and entropic projections onto a bounded set each clip the raw step at one scalar. The budget is linear in that scalar between the kinks at which an asset reaches a bound, so the line through the two kinks that bracket the root gives the root exactly. The search reads the kinks and not the width of a bracket, so a raw step whose entries span hundreds of binades is as exact as a step near the simplex. A kink at an infinite bound is not a kink, and the budget is linear past the last finite kink.

# Algorithm

 1. Drop the non-finite kinks and sort the rest, giving `x`. When no kink is left, use the one kink `0`.
 2. Search the indices of `x` by bisection for `lo`, the last kink at which `f` is at least `c`, and `hi = lo + 1`. The index `0` stands for the linear tail below the first kink, and the index `length(x) + 1` for the tail above the last kink.
 3. Take the segment `(a, b)` that holds the root with [`breakpoint_segment`](@ref).
 4. When `f(a) == f(b)`, return `a`. Otherwise, return the point at which the line through `(a, f(a))` and `(b, f(b))` crosses `c`.

# Arguments

  - `f`: The budget as a function of the scalar, non-increasing and linear between kinks.
  - `x`: The kinks. The non-finite ones are dropped.
  - `c`: The budget that `f` crosses.

# Returns

  - `r`: The scalar at which `f` crosses `c`.

# Related

  - [`project`](@ref)
  - [`bounded_quadratic_projection`](@ref)
"""
function breakpoint_root(f, x::AbstractVector, c::Real = one(eltype(x)))
    x = sort!(filter(isfinite, x))
    if isempty(x)
        push!(x, zero(eltype(x)))
    end
    # The last kink at which the budget is still at least `c`, `0` and `n + 1` standing for
    # the linear tails below the first kink and above the last.
    lo, hi = 0, length(x) + 1
    while hi - lo > 1
        mid = (lo + hi) ÷ 2
        f(x[mid]) >= c ? (lo = mid) : (hi = mid)
    end
    a, b = breakpoint_segment(x, lo, hi)
    fa, fb = f(a), f(b)
    return fa == fb ? a : a + (fa - c) * (b - a) / (fa - fb)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the segment of the budget of [`breakpoint_root`](@ref) that holds the root, from the kinks `x[lo]` and `x[hi]`.

An index past either end of `x` stands for a linear tail. The second point on a tail lies beyond the outer kink by the magnitude of that kink, and by at least one.

# Algorithm

 1. When `lo == 0`, return `(x[1] - max(1, abs(x[1])), x[1])`.
 2. When `hi > length(x)`, return `(x[end], x[end] + max(1, abs(x[end])))`.
 3. Otherwise, return `(x[lo], x[hi])`.

# Related

  - [`breakpoint_root`](@ref)
"""
function breakpoint_segment(x::AbstractVector, lo::Integer, hi::Integer)
    if lo == 0
        return x[1] - max(one(x[1]), abs(x[1])), x[1]
    elseif hi > length(x)
        return x[end], x[end] + max(one(x[end]), abs(x[end]))
    end
    return x[lo], x[hi]
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Finds the point on `[lo, hi]` at which a non-increasing budget function `f` crosses one, by bisection until the bracket collapses to adjacent floating-point values.

The projection of a barrier geometry onto a bounded set clips the raw step at one scalar. The budget is monotone in that scalar but not linear, so the function bisects it. [`bisection_cap`](@ref) of the type of the bracket caps the number of halvings. The cap is not less than the number of halvings in which a bracket over the whole range of the type collapses, so no bracket stops before it reaches its resolution. The midpoint is `lo / 2 + hi / 2`, which does not overflow on a bracket near `floatmax`.

# Algorithm

 1. Take the midpoint `mid = lo / 2 + hi / 2`. Stop when `mid` equals `lo` or `hi`, because the bracket then holds two adjacent values.
 2. Set `lo = mid` when `f(mid) >= 1`, and `hi = mid` otherwise.
 3. Repeat steps 1 and 2, at most [`bisection_cap`](@ref) times.
 4. Return `lo / 2 + hi / 2`.

# Arguments

  - `f`: The budget as a function of the scalar, non-increasing.
  - `lo`, `hi`: A bracket with `f(lo) ≥ 1 ≥ f(hi)`.

# Returns

  - `x`: The scalar at which `f` crosses one.

# Related

  - [`project`](@ref)
  - [`BoundedAllocationSet`](@ref)
  - [`breakpoint_root`](@ref)
  - [`bisection_cap`](@ref)
"""
function bounded_root(f, lo, hi)
    # `(lo + hi) / 2` overflows to `Inf` when `lo + hi` passes `floatmax`; the halves do not,
    # and in the normal range the two midpoints are the same number.
    for _ in 1:bisection_cap(typeof(lo / 2 + hi / 2))
        mid = lo / 2 + hi / 2
        if mid == lo || mid == hi
            break
        end
        if f(mid) >= one(mid)
            lo = mid
        else
            hi = mid
        end
    end
    return lo / 2 + hi / 2
end
"""
    bisection_cap(::Type{T}) where {T <: AbstractFloat}
    bisection_cap(::Type)

Returns a number of halvings that is enough for any bisection bracket of type `T` to collapse to adjacent values of `T`.

# Mathematical definition

```math
\\begin{align}
c(T) &= e_{\\max}(T) - e_{\\min}(T) + 2 p(T)\\,.
\\end{align}
```

Where:

  - ``c(T)``: Cap on the halvings for the type ``T``.
  - ``e_{\\max}(T)``, ``e_{\\min}(T)``: Exponents of `floatmax(T)` and `floatmin(T)`. Their difference counts the normal binades of ``T``.
  - ``p(T)``: Precision of ``T`` in bits. Twice the precision covers the significand and the subnormal binades below `floatmin(T)`.

The cap is 2151 for `Float64`, 301 for `Float32` and 51 for `Float16`. The widest bracket, `[-floatmax(T), floatmax(T)]`, collapses at the smallest subnormal after 2099, 278 and 41 halvings, so the cap is an upper bound and not the exact count.

The cap only guards [`bounded_root`](@ref). On a floating-point type the collapse check stops the loop first. Any other type takes the cap of `Float64`, and the loop does not need a tight cap there. An AD dual and a quantity with units compare by their values, so the collapse check still stops the loop. A `Rational` bracket never collapses, so no cap comes from it, and a `Rational{Int}` bracket overflows its integers after about sixty halvings.

# Related

  - [`bounded_root`](@ref)
"""
function bisection_cap(::Type{T}) where {T <: AbstractFloat}
    return exponent(floatmax(T)) - exponent(floatmin(T)) + 2 * precision(T)
end
function bisection_cap(::Type)
    return bisection_cap(Float64)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Projects a vector onto the probability simplex in Euclidean distance, by a sort of its entries.

The sort is the algorithm of [duchi2008](@citet).

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{w}^{+} &= \\underset{\\boldsymbol{w} \\in \\Delta_N}{\\arg\\min} \\; \\tfrac{1}{2} \\lVert \\boldsymbol{w} - \\boldsymbol{v} \\rVert_2^2\\,, \\\\
w^{+}_i &= \\max(v_i - \\theta, 0)\\,, \\\\
\\rho &= \\max \\left\\lbrace j : u_j - \\frac{1}{j} \\left( \\sum_{k \\leq j} u_k - 1 \\right) > 0 \\right\\rbrace\\,, \\\\
\\theta &= \\frac{1}{\\rho} \\left( \\sum_{k \\leq \\rho} u_k - 1 \\right)\\,.
\\end{align}
```

Where:

  - $(math_dict[:w_plus_proj])
  - $(math_dict[:Delta_N_simplex])
  - ``\\boldsymbol{v}``: Vector to project.
  - $(math_dict[:theta_aset])
  - ``\\rho``: Number of positive entries of the projection.
  - ``\\boldsymbol{u}``: Entries of ``\\boldsymbol{v}`` in decreasing order.

The entries of ``\\boldsymbol{v}`` below ``\\theta`` become exactly zero. That is the sparsity of every rule under the Euclidean geometry.

A non-negative ``\\boldsymbol{v}`` whose sum misses one by rounding alone is on the simplex already, and the projection renormalises it:

```math
\\begin{align}
\\boldsymbol{w}^{+} &= \\frac{\\boldsymbol{v}}{s} \\quad \\text{if } \\boldsymbol{v} \\geq 0 \\text{ and } \\lvert s - 1 \\rvert \\leq (N + 1) \\varepsilon\\,,\\quad s = \\boldsymbol{1}^\\intercal \\boldsymbol{v}\\,.
\\end{align}
```

Where:

  - ``s``: Sum of the entries of ``\\boldsymbol{v}``.
  - $(math_dict[:eps_machine])

The bound ``(N + 1) \\varepsilon`` is [`budget_rounding`](@ref).

The exact projection of such a vector lifts every zero entry by ``(1 - s) / N`` when ``s < 1``, and a later step compounds that residue as a real holding. The quotient keeps a zero exactly zero. It differs from the exact projection by at most ``\\lVert \\boldsymbol{v} - \\boldsymbol{v} / s \\rVert``, because a projection is non-expansive and ``\\boldsymbol{v} / s`` is its own projection. That distance is within the rounding of ``\\boldsymbol{v}`` itself.

# Algorithm

 1. Sum `v`, giving `s`. When every entry of `v` is non-negative and `abs(s - 1)` is at most [`budget_rounding`](@ref), return `v ./ s`.
 2. Sort `v` in decreasing order, giving `u`.
 3. For each `j`, add `u[j]` to the running sum `css` and take `t = (css - 1) / j`. When `u[j] - t > 0`, set `rho = j` and `theta = t`.
 4. Return `max.(v .- theta, 0)`.

# Arguments

  - `v`: The vector to project.

# Returns

  - `w::Vector`: The projection, a new vector summing to one.

# Related

  - [`project`](@ref)
  - [`EuclideanProjection`](@ref)
  - [`budget_rounding`](@ref)

# References

  - $(ref_dict[:duchi2008]) Section 3, Equations 3 to 6 and Figure 1.
"""
function project_simplex(v::AbstractVector)
    s = sum(v)
    if all(x -> x >= zero(x), v) && abs(s - one(s)) <= budget_rounding(typeof(s), length(v))
        return v ./ s
    end
    u = sort(v; rev = true)
    css = zero(eltype(u))
    rho = 1
    theta = zero(css) / one(rho)
    for j in eachindex(u)
        css += u[j]
        t = (css - one(css)) / j
        if u[j] - t > zero(t)
            rho = j
            theta = t
        end
    end
    return max.(v .- theta, zero(theta))
end
"""
    budget_rounding(::Type{T}, n::Integer) where {T <: Union{Integer, Rational}}
    budget_rounding(::Type{T}, n::Integer)
    budget_rounding(n::Integer, xs...)

Returns the rounding bound on the sum of an `n`-vector of type `T` that sums to one in exact arithmetic.

The third method takes the numbers and the arrays `xs` that enter a comparison, and returns the bound of the least precise type among them. A floor in `Float32` carries the rounding of `Float32` into a sum in `Float64`. The zero of the element type gives the precision of an array. The zero of `Real` is an integer, and an array of `Real` numbers adds nothing to the bound. The zero of `AbstractFloat` is a `Float64`, and such an array adds the bound of `Float64`. A caller also gives the sum of an array with an abstract element type.

# Mathematical definition

```math
\\begin{align}
b(T, n) &= (n + 1) \\varepsilon\\,.
\\end{align}
```

Where:

  - ``b(T, n)``: Bound on ``\\lvert \\boldsymbol{1}^\\intercal \\boldsymbol{v} - 1 \\rvert`` for a computed ``\\boldsymbol{v}`` of ``n`` entries of type ``T``.
  - $(math_dict[:eps_machine])

The bound is deterministic, to first order in ``u``. The Price-Adjusted Allocation `w .* x ./ ⟨w, x⟩` sums to one in exact arithmetic whatever `Σ w` is. Each of its entries carries a relative error of at most ``(n + 2) u``: one rounding in the product, one in the quotient, and ``n`` in the dot product. The pairwise `sum` adds at most ``\\lceil \\log_2 n \\rceil u``. The total, ``(n + 2 + \\lceil \\log_2 n \\rceil) u``, is at most ``2 (n + 1) u = b(T, n)`` for every ``n \\geq 1``.

The probabilistic bound ``\\sqrt{n} \\varepsilon`` holds at one step with high probability, but not at every step of a long recursion. One miss leaves a residue that later steps compound. An integer or `Rational` type takes zero, because its sums carry no rounding. An AD dual takes the bound of its value type, through its own `eps`.

A comparison of a sum of weights or bounds with a limit reads the same bound. Each entry then carries one rounding of its own, which is less than the entries of an allocation carry.

# Related

  - [`project_simplex`](@ref)
  - [`price_adjusted_allocation`](@ref)
"""
function budget_rounding(::Type{T}, n::Integer) where {T <: Union{Integer, Rational}}
    return zero(T)
end
function budget_rounding(::Type{T}, n::Integer) where {T}
    return (n + 1) * eps(T)
end
function budget_rounding(n::Integer, xs...)
    # An abstract type has no `eps`, and its zero has a concrete type: an integer for `Real`, a
    # `Float64` for `AbstractFloat`.
    return max(map(x -> budget_rounding(typeof(zero(eltype(x))), n), xs)...)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Checks whether `s`, the sum of a part of the vector `v`, is zero up to the rounding of a sum over `v`.

A part with such a sum holds no mass that the arithmetic can tell from rounding, so it has no proportion. For an allocation on the budget, the bound is [`budget_rounding`](@ref). The bound scales with the mass of `v`, so a vector that does not sum to one, such as the belief variances of a [`ConfidenceWeightedMeanReversion`](@ref), keeps its proportion at any scale. An integer or `Rational` type takes an exact test, because its sums carry no rounding.

# Mathematical definition

```math
\\begin{align}
\\lvert s \\rvert &\\leq b(T, n) \\sum_{i = 1}^{n} \\lvert v_i \\rvert\\,.
\\end{align}
```

Where:

  - ``s``: Sum of the part.
  - ``v_i``: Entry ``i`` of the vector.
  - ``n``: Number of entries of the vector.
  - ``b(T, n)``: The bound of [`budget_rounding`](@ref) for the element type ``T`` of ``s``.

# Related

  - [`budget_rounding`](@ref)
  - [`renormalised_view`](@ref)
  - [`parked_iterate`](@ref)
"""
function below_rounding(s::Number, v::AbstractVector)::Bool
    return abs(s) <= budget_rounding(typeof(s), length(v)) * sum(abs, v)
end
export EuclideanProjection, EntropicProjection, GramProjection, BoundedAllocationSet
public AbstractOnlinePortfolioSelectionAlgorithm, AbstractProjectionGeometry,
       AbstractAllocationSet, project, resolve_allocation_set, ProjectionStep
