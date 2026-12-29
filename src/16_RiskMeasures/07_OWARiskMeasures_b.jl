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
abstract type AbstractOrderedWeightsArrayFormulation <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Encodes the exact OWA risk with the linear programme that sorts the sample.

The programme is the dual of the assignment problem that pairs each weight with an order statistic. So it sorts the sample inside the model, and the sort costs `T^2` rows. It adds two vector variables `a` and `b` of length `T` and the `T × T` block of rows ``y_{i} w_{j} \\leq a_{j} + b_{i}``, and the risk is ``\\sum_{t} (a_{t} + b_{t})``. The method of [`set_risk_constraints!`](@ref) for this formulation states the model. For a long sample, [`SortingNetworkOrderedWeightsArray`](@ref) gives the same exact risk at ``O(T \\log^{2} T)`` rows, and [`ApproximateOrderedWeightsArray`](@ref) gives an upper bound at a lower cost.

The programme pairs the largest weight with the largest sorted return, so it attains ``\\mathrm{sort}(\\boldsymbol{\\omega})^{\\intercal} \\mathrm{sort}(\\hat{\\boldsymbol{r}})``. This is the OWA risk when, and only when, the weight vector is nondecreasing, which is also the condition for the risk measure to be convex. Every weight builder in this package returns such a vector. The programme sorts a weight vector that is out of order, so the model and the functor then disagree.

Observation weights that differ keep the formulation exact. The programme is then the dual of a transport problem. Pair rows state the Gini mean difference, and a scalar bound states the worst or the best return. [`set_exact_owa!`](@ref) states it.

# Related

  - [`AbstractOrderedWeightsArrayFormulation`](@ref)
  - [`SortingNetworkOrderedWeightsArray`](@ref)
  - [`ApproximateOrderedWeightsArray`](@ref)
  - [`OrderedWeightsArray`](@ref)
  - [`set_risk_constraints!`](@ref)

# References

  - $(ref_dict[:owaog])
  - $(ref_dict[:owa1])
  - $(ref_dict[:cajas2025]) Section 7.1.5.
"""
struct ExactOrderedWeightsArray <: AbstractOrderedWeightsArrayFormulation end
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

  - [`AbstractOrderedWeightsArrayFormulation`](@ref)
  - [`ExactOrderedWeightsArray`](@ref)
  - [`SortingNetworkOrderedWeightsArray`](@ref)
  - [`OrderedWeightsArray`](@ref)
  - [`set_risk_constraints!`](@ref)

# References

  - $(ref_dict[:owa3]) Sections 2.3 and 2.4, Equations 4 and 5.
  - $(ref_dict[:owa1])
  - $(ref_dict[:cajas2025]) Section 7.1.5.
"""
@concrete struct ApproximateOrderedWeightsArray <: AbstractOrderedWeightsArrayFormulation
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

The exact and the approximate formulations accept every weight vector, so this method returns `nothing`. A callable has no vector before it reads the sample size, so no formulation refuses it here. A formulation that needs a property of the vector adds a method that checks it.

# Arguments

  - `alg`: OWA formulation of the risk measure.
  - `owa`: OWA weight vector, after the range measure reverses its second vector, or the callable that builds it.

# Returns

  - `nothing`.

# Related

  - [`AbstractOrderedWeightsArrayFormulation`](@ref)
  - [`OrderedWeightsArray`](@ref)
  - [`OrderedWeightsArrayRange`](@ref)
"""
function assert_owa_formulation_weights(::AbstractOrderedWeightsArrayFormulation,
                                        ::OWA_Func_VecNum)::Nothing
    return nothing
end
"""
$(DocStringExtensions.TYPEDEF)

Measures risk as a weighted sum of the sorted portfolio returns, the ordered weights array (OWA) risk.

`owa` holds the OWA weights, as a vector, a function of the sample size or a weight builder. The weight builders of this library give the Gini mean difference, the conditional value at risk, the tail Gini, the worst realisation and the L-moment convex risk measure. A nondecreasing weight vector gives a convex risk measure. `formulation` selects the JuMP encoding, and the functor does not read it.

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
        formulation::AbstractOrderedWeightsArrayFormulation = ApproximateOrderedWeightsArray()
    ) -> OrderedWeightsArray

Keywords correspond to the struct's fields.

## Validation

  - If `owa` is a `VecNum`: `!isempty(owa)`. Raises an `IsEmptyError`.
  - $(val_dict[:oow_rm])
  - If `owa` is a `VecNum` and `formulation` is a [`SortingNetworkOrderedWeightsArray`](@ref): `issorted(owa)`. Raises a `DomainError`. A callable `owa` is checked when the model is built.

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
  formulation ┼ ApproximateOrderedWeightsArray
              │   p ┴ Vector{Float64}: [2.0, 3.0, 4.0, 10.0, 50.0]
```

# Related

  - [`OrderedWeightsArrayRange`](@ref)
  - [`AbstractOrderedWeightsArrayFormulation`](@ref)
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
@propagatable @concrete struct OrderedWeightsArray <: AbstractRiskMeasure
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
    formulation
    function OrderedWeightsArray(settings::RiskMeasureSettings, owa::OWA_Func_VecNum,
                                 w::Option{<:ObsWeights},
                                 formulation::AbstractOrderedWeightsArrayFormulation)
        assert_nonempty(owa, :owa)
        assert_owa_formulation_weights(formulation, owa)
        assert_nonempty_nonneg_finite_val(w, :w)
        return new{typeof(settings), typeof(owa), typeof(w), typeof(formulation)}(settings,
                                                                                  owa, w,
                                                                                  formulation)
    end
end
function OrderedWeightsArray(; settings::RiskMeasureSettings = RiskMeasureSettings(),
                             owa::OWA_Func_VecNum = owa_gmd,
                             w::Option{<:ObsWeights} = nothing,
                             formulation::AbstractOrderedWeightsArrayFormulation = ApproximateOrderedWeightsArray())
    return OrderedWeightsArray(settings, owa, w, formulation)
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
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the sorting networks that [`SortingNetworkOrderedWeightsArray`](@ref) relaxes.

A sorting network is a fixed list of comparators. Each comparator reads two positions and writes the smaller value to the first position and the larger value to the second. [goemans2015](@citet) shows that the relaxation of any sorting network is an extended formulation of the permutahedron, so every subtype gives the exact OWA risk. The network sets the number of rows of the model and the cost of one solver iteration.

# Interfaces

To implement a new sorting network, subtype `AbstractSortingNetworkMerge` and implement the following method:

## `sorting_network`

  - `sorting_network(alg::MySortingNetworkMerge, T::Integer) -> Vector{Tuple{Int, Int}}`: Comparator list that sorts `T` values in ascending order.

### Arguments

  - `alg`: The concrete subtype instance.
  - `T`: Number of values to sort.

### Returns

  - `c::Vector{Tuple{Int, Int}}`: Comparators in the order of execution. A pair `(i, j)` puts the smaller value at position `i` and the larger value at position `j`. After the last comparator, the values are in ascending order for every input.

### Examples

```jldoctest
julia> struct MySortingNetworkMerge <: PortfolioOptimisers.AbstractSortingNetworkMerge end

julia> function PortfolioOptimisers.sorting_network(::MySortingNetworkMerge, T::Integer)
           return [(i, j) for j in 2:T for i in 1:(j - 1)]
       end

julia> PortfolioOptimisers.sorting_network(MySortingNetworkMerge(), 3)
3-element Vector{Tuple{Int64, Int64}}:
 (1, 2)
 (1, 3)
 (2, 3)
```

# Related

  - [`OddEvenMerge`](@ref)
  - [`BitonicMerge`](@ref)
  - [`SortingNetworkOrderedWeightsArray`](@ref)

# References

  - $(ref_dict[:goemans2015])
  - $(ref_dict[:batcher1968])
"""
abstract type AbstractSortingNetworkMerge <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Sorts with Batcher's odd-even merge network, which has the fewest comparators of the two merge networks.

[batcher1968](@citet) states the network for a power of two. The network here omits each comparator that reads a position past `T`, so it sorts every `T`. It has ``O(T \\log^{2} T)`` comparators: 3756 at `T = 250` and 9511 at `T = 500`.

# Examples

```jldoctest
julia> OddEvenMerge()
OddEvenMerge()
```

# Related

  - [`AbstractSortingNetworkMerge`](@ref)
  - [`BitonicMerge`](@ref)
  - [`SortingNetworkOrderedWeightsArray`](@ref)

# References

  - $(ref_dict[:batcher1968])
"""
struct OddEvenMerge <: AbstractSortingNetworkMerge end
"""
$(DocStringExtensions.TYPEDEF)

Sorts with Batcher's bitonic merge network, which QDLDL, the default linear solver of Clarabel, factorises with less work under its AMD order. Under a supernodal factorisation the two networks cost about the same.

[batcher1968](@citet) states the network for a power of two. The network here splits a sequence of any length `T` into a descending half and an ascending half, and merges the two halves with the largest power of two below the length as the comparator span. It has ``O(T \\log^{2} T)`` comparators: 4405 at `T = 250` and 11026 at `T = 500`, which is more than [`OddEvenMerge`](@ref).

# Examples

```jldoctest
julia> BitonicMerge()
BitonicMerge()
```

# Related

  - [`AbstractSortingNetworkMerge`](@ref)
  - [`OddEvenMerge`](@ref)
  - [`SortingNetworkOrderedWeightsArray`](@ref)

# References

  - $(ref_dict[:batcher1968])
"""
struct BitonicMerge <: AbstractSortingNetworkMerge end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the comparators of Batcher's odd-even merge network for `T` values.

# Algorithm

 1. Start with the empty comparator list `c` and the block half-size `p = 1`.
 2. While `p < T`, run the passes of the merge of the blocks of `2p` positions. For each distance `k` from `p` down to `1`, halved at each pass, append the comparators of the pass with [`odd_even_merge_pass!`](@ref).
 3. Double `p`, and repeat step 2.
 4. Return `c`.

# Arguments

  - `alg`: The odd-even merge network.
  - `T`: Number of values to sort.

# Returns

  - `c::Vector{Tuple{Int, Int}}`: Comparators in the order of execution. A pair `(i, j)` puts the smaller value at position `i` and the larger value at position `j`.

# Examples

```jldoctest
julia> PortfolioOptimisers.sorting_network(OddEvenMerge(), 4)
5-element Vector{Tuple{Int64, Int64}}:
 (1, 2)
 (3, 4)
 (1, 3)
 (2, 4)
 (2, 3)
```

# Related

  - [`OddEvenMerge`](@ref)
  - [`AbstractSortingNetworkMerge`](@ref)
  - [`odd_even_merge_pass!`](@ref)

# References

  - $(ref_dict[:batcher1968])
"""
function sorting_network(::OddEvenMerge, T::Integer)
    c = Tuple{Int, Int}[]
    p = 1
    while p < T
        k = p
        while k >= 1
            odd_even_merge_pass!(c, T, p, k)
            k = div(k, 2)
        end
        p *= 2
    end
    return c
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Append to `c` the comparators of one pass of Batcher's odd-even merge network.

The pass compares the positions that are `k` apart and that are in the same block of `2p` positions. A comparator that reads a position past `T` is omitted.

# Algorithm

 1. For each start `j` from `k % p` up to `T - k - 1`, in steps of `2k`, and for each offset `i` from `0` while `i + j + k < T` and `i < k`:
 2. Append the comparator `(i + j + 1, i + j + k + 1)` when the two zero-based positions `i + j` and `i + j + k` are in the same block of `2p` positions.
 3. Return `c`.

# Arguments

  - `c`: Comparator list, changed in place.
  - `T`: Number of values to sort.
  - `p`: Half the size of the blocks that the pass merges.
  - `k`: Distance between the two positions of each comparator.

# Returns

  - `c::Vector{Tuple{Int, Int}}`: The comparator list.

# Related

  - [`sorting_network`](@ref)
  - [`OddEvenMerge`](@ref)

# References

  - $(ref_dict[:batcher1968])
"""
function odd_even_merge_pass!(c::AbstractVector{Tuple{Int, Int}}, T::Integer, p::Integer,
                              k::Integer)
    for j in (k % p):(2 * k):(T - k - 1)
        for i in 0:(min(k, T - j - k) - 1)
            if div(i + j, 2 * p) == div(i + j + k, 2 * p)
                push!(c, (i + j + 1, i + j + k + 1))
            end
        end
    end
    return c
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the comparators of Batcher's bitonic merge network for `T` values.

# Arguments

  - `alg`: The bitonic merge network.
  - `T`: Number of values to sort.

# Returns

  - `c::Vector{Tuple{Int, Int}}`: Comparators in the order of execution. A pair `(i, j)` puts the smaller value at position `i` and the larger value at position `j`.

# Examples

```jldoctest
julia> PortfolioOptimisers.sorting_network(BitonicMerge(), 3)
3-element Vector{Tuple{Int64, Int64}}:
 (2, 3)
 (1, 3)
 (1, 2)
```

# Related

  - [`BitonicMerge`](@ref)
  - [`AbstractSortingNetworkMerge`](@ref)
  - [`bitonic_sort!`](@ref)

# References

  - $(ref_dict[:batcher1968])
"""
function sorting_network(::BitonicMerge, T::Integer)
    return bitonic_sort!(Tuple{Int, Int}[], 1, T, true)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Append to `c` the comparators that sort the `m` positions from `lo` with a bitonic merge network.

The first half is sorted in the opposite direction and the second half in the direction `up`, so the two halves make a bitonic sequence. [`bitonic_merge!`](@ref) then merges it.

# Algorithm

 1. If `m <= 1`, return `c` unchanged.
 2. Set the half length `h = div(m, 2)`.
 3. Append the comparators that sort the first `h` positions in the direction `!up`, by recursion.
 4. Append the comparators that sort the last `m - h` positions in the direction `up`, by recursion.
 5. Append the comparators that merge the `m` positions in the direction `up`, with [`bitonic_merge!`](@ref).

# Arguments

  - `c`: Comparator list, changed in place.
  - `lo`: First position of the sequence.
  - `m`: Length of the sequence.
  - `up`: If `true`, the sequence is sorted in ascending order. If `false`, in descending order.

# Returns

  - `c::Vector{Tuple{Int, Int}}`: The comparator list.

# Related

  - [`sorting_network`](@ref)
  - [`bitonic_merge!`](@ref)
  - [`BitonicMerge`](@ref)

# References

  - $(ref_dict[:batcher1968])
"""
function bitonic_sort!(c::AbstractVector{Tuple{Int, Int}}, lo::Integer, m::Integer,
                       up::Bool)
    if m > 1
        h = div(m, 2)
        bitonic_sort!(c, lo, h, !up)
        bitonic_sort!(c, lo + h, m - h, up)
        bitonic_merge!(c, lo, m, up)
    end
    return c
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Append to `c` the comparators that merge the bitonic sequence of `m` positions from `lo`.

The comparator span is the largest power of two below `m`, so the merge works for every length.

# Algorithm

 1. If `m <= 1`, return `c` unchanged.
 2. Set the span `p = prevpow(2, m - 1)`, the largest power of two below `m`.
 3. For each position `i` from `lo` to `lo + m - p - 1`, append the comparator of `i` and `i + p`. It puts the smaller value at `i` when `up` is `true`, and at `i + p` otherwise.
 4. Merge the first `p` positions and the last `m - p` positions in the direction `up`, by recursion.

# Arguments

  - `c`: Comparator list, changed in place.
  - `lo`: First position of the sequence.
  - `m`: Length of the sequence.
  - `up`: If `true`, the merge puts the smaller value first. If `false`, it puts the larger value first.

# Returns

  - `c::Vector{Tuple{Int, Int}}`: The comparator list.

# Related

  - [`bitonic_sort!`](@ref)
  - [`BitonicMerge`](@ref)

# References

  - $(ref_dict[:batcher1968])
"""
function bitonic_merge!(c::AbstractVector{Tuple{Int, Int}}, lo::Integer, m::Integer,
                        up::Bool)
    if m > 1
        p = prevpow(2, m - 1)
        for i in lo:(lo + m - p - 1)
            push!(c, up ? (i, i + p) : (i + p, i))
        end
        bitonic_merge!(c, lo, p, up)
        bitonic_merge!(c, lo + p, m - p, up)
    end
    return c
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the orders of the network variables of [`SortingNetworkOrderedWeightsArray`](@ref).

The order changes the columns of the model, not the risk. A solver that permutes the system before it factorises it gives the same cost for every order.

# Interfaces

To implement a new order of the network variables, subtype `AbstractSortingNetworkOrdering` and implement the following method:

## `sorting_network_columns`

  - `sorting_network_columns(alg::MySortingNetworkOrdering, c::AbstractVector{Tuple{Int, Int}}) -> Vector{Int}`: Column of each network value.

### Arguments

  - `alg`: The concrete subtype instance.
  - `c`: Comparators of the network, from [`sorting_network`](@ref).

### Returns

  - `cols::Vector{Int}`: A permutation of `1:(2 * length(c))`. Comparator `k` writes the values `2k - 1`, the smaller one, and `2k`, the larger one. Value `m` is the network variable `cols[m]`.

### Examples

```jldoctest
julia> struct MySortingNetworkOrdering <: PortfolioOptimisers.AbstractSortingNetworkOrdering end

julia> function PortfolioOptimisers.sorting_network_columns(::MySortingNetworkOrdering,
                                                            c::AbstractVector{Tuple{Int, Int}})
           return collect((2 * length(c)):-1:1)
       end

julia> PortfolioOptimisers.sorting_network_columns(MySortingNetworkOrdering(), [(1, 2)])
2-element Vector{Int64}:
 2
 1
```

# Related

  - [`ComparatorOrdering`](@ref)
  - [`WireOrdering`](@ref)
  - [`SortingNetworkOrderedWeightsArray`](@ref)
"""
abstract type AbstractSortingNetworkOrdering <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Puts the network variables in the order of the comparators that write them.

The two values of each comparator are adjacent, and the comparators follow the order of execution.

# Examples

```jldoctest
julia> ComparatorOrdering()
ComparatorOrdering()
```

# Related

  - [`AbstractSortingNetworkOrdering`](@ref)
  - [`WireOrdering`](@ref)
  - [`SortingNetworkOrderedWeightsArray`](@ref)
"""
struct ComparatorOrdering <: AbstractSortingNetworkOrdering end
"""
$(DocStringExtensions.TYPEDEF)

Puts the network variables in the order of the positions they hold, one position after the other.

The values that one position holds are adjacent, in the order that the network writes them.

# Examples

```jldoctest
julia> WireOrdering()
WireOrdering()
```

# Related

  - [`AbstractSortingNetworkOrdering`](@ref)
  - [`ComparatorOrdering`](@ref)
  - [`SortingNetworkOrderedWeightsArray`](@ref)
"""
struct WireOrdering <: AbstractSortingNetworkOrdering end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the columns of the network values in the order of the comparators that write them.

# Arguments

  - `alg`: The comparator order.
  - `c`: Comparators of the network.

# Returns

  - `cols::Vector{Int}`: `1:(2 * length(c))`, as a vector.

# Examples

```jldoctest
julia> PortfolioOptimisers.sorting_network_columns(ComparatorOrdering(), [(1, 2), (2, 3)])
4-element Vector{Int64}:
 1
 2
 3
 4
```

# Related

  - [`ComparatorOrdering`](@ref)
  - [`AbstractSortingNetworkOrdering`](@ref)
"""
function sorting_network_columns(::ComparatorOrdering, c::AbstractVector{Tuple{Int, Int}})
    return collect(1:(2 * length(c)))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the columns of the network values in the order of the positions they hold.

A stable sort of the values by their position keeps the values of one position in the order that the network writes them.

# Algorithm

 1. Build `wire`, the position of each network value. Comparator `k` writes value `2k - 1` to its first position and value `2k` to its second position.
 2. Sort the values by `wire` with a stable sort, which gives the permutation `sortperm(wire)`.
 3. Return its inverse, the column of each value.

# Arguments

  - `alg`: The position order.
  - `c`: Comparators of the network.

# Returns

  - `cols::Vector{Int}`: A permutation of `1:(2 * length(c))`.

# Examples

```jldoctest
julia> PortfolioOptimisers.sorting_network_columns(WireOrdering(), [(1, 2), (2, 3)])
4-element Vector{Int64}:
 1
 2
 3
 4

julia> PortfolioOptimisers.sorting_network_columns(WireOrdering(), [(2, 3), (1, 2)])
4-element Vector{Int64}:
 2
 4
 1
 3
```

# Related

  - [`WireOrdering`](@ref)
  - [`AbstractSortingNetworkOrdering`](@ref)
"""
function sorting_network_columns(::WireOrdering, c::AbstractVector{Tuple{Int, Int}})
    wire = Vector{Int}(undef, 2 * length(c))
    for (k, (i, j)) in enumerate(c)
        wire[2 * k - 1] = i
        wire[2 * k] = j
    end
    return invperm(sortperm(wire; alg = Base.Sort.DEFAULT_STABLE))
end
"""
$(DocStringExtensions.TYPEDEF)

OWA formulation that computes the exact OWA risk through a relaxed sorting network of ``O(T \\log^{2} T)`` linear rows.

The formulation runs the net portfolio returns through a sorting network, and relaxes each comparator to three linear rows. [goemans2015](@citet) shows that the relaxation of any sorting network is an extended formulation of the permutahedron. The formulation fixes the network inputs to the returns and leaves the outputs free. A relaxed comparator can only spread its two values apart, and a nondecreasing weight vector pays for each spread, so the minimum of the weighted network outputs is the OWA risk. So the risk is exact, as the risk of [`ExactOrderedWeightsArray`](@ref) is, but the model has ``O(T \\log^{2} T)`` rows in place of ``T^{2}``. It is the exact formulation for a long sample.

The formulation needs a nondecreasing weight vector, which is also the condition for the risk measure to be convex. On any other vector the relaxation is not exact: the model has no minimum, or its minimum falls below the OWA risk. So the constructor of the risk measure refuses such a vector.

The formulation takes no observation weights that differ. A network output holds the place of a return in the sorted sample, and the weight of the return is not known there. The model then raises an `ArgumentError`, and [`ExactOrderedWeightsArray`](@ref) and [`ApproximateOrderedWeightsArray`](@ref) take such weights.

The measures of one model that use the same `merge` and `ordering` share one network, and [`set_sorting_network_owa!`](@ref) states when. A second [`OrderedWeightsArray`](@ref), [`OrderedWeightsArrayRange`](@ref) or [`BrownianDistanceVariance`](@ref) adds no network rows.

One interior-point iteration costs one factorisation of the KKT matrix, and the fill of that factorisation sets the time of the solve, not the row count. QDLDL, the default linear solver of Clarabel, factorises the matrix one column at a time. A supernodal factorisation of the same matrix cuts the time of the solve: MKL Pardiso by 83 to 85 % at ``T = 500`` and by 90 % at ``T = 1000``, and Tulip by 76 to 79 % and by 87 %. The iterations and the risk do not change.

Two setups give a supernodal factorisation. The times below are for the minimum risk of the Gini mean difference weights, `owa_gmd`, on eight assets, with the default network, one thread and tolerances of `1e-9`.

  - Clarabel with the setting `direct_solve_method = :mkl` factorises with MKL Pardiso. It needs `using Pardiso`, and it runs on x86-64 only. It solved ``T = 500`` in 4.5 to 4.7 s against 26.5 to 30.5 s with QDLDL, and ``T = 1000`` in 28.4 s against 298.5 s.
  - Tulip with `KKT_System = Tulip.KKT.K1()` and `KKT_Backend = Tulip.KKT.TlpCholmod.Backend()` factorises the normal equations with the supernodal Cholesky factorisation of CHOLMOD. It needs no binary past CHOLMOD. It solved ``T = 500`` in 6.3 s and ``T = 1000`` in 39.9 s.

# Mathematical definition

```math
\\begin{align}
\\mathrm{OWA}(\\boldsymbol{w}) &= \\begin{cases}
\\underset{\\boldsymbol{z}}{\\min} & s\\, \\boldsymbol{\\omega}^{\\intercal} \\boldsymbol{z}_{\\mathrm{out}}\\\\
\\text{s.t.} & z_{l(k)} + z_{h(k)} = z_{a(k)} + z_{b(k)} \\quad \\forall k = 1,\\, \\ldots,\\, K\\\\
 & z_{h(k)} \\geq z_{a(k)},\\; z_{h(k)} \\geq z_{b(k)} \\quad \\forall k = 1,\\, \\ldots,\\, K\\\\
 & \\boldsymbol{z}_{\\mathrm{in}} = \\hat{\\boldsymbol{r}} / s\\,.
\\end{cases}
\\end{align}
```

Where:

  - ``\\boldsymbol{\\omega}``: Nondecreasing OWA weight vector ``T \\times 1``.
  - $(math_dict[:rhat_net_vec])
  - ``s``: Largest absolute asset return, which scales the network values towards one.
  - ``K``: Number of comparators of the network.
  - ``a(k),\\, b(k)``: The two values that comparator ``k`` reads.
  - ``l(k),\\, h(k)``: The smaller and the larger value that comparator ``k`` writes.
  - ``\\boldsymbol{z}_{\\mathrm{in}},\\, \\boldsymbol{z}_{\\mathrm{out}}``: The values that the network reads, and the last value that it writes to each position, in ascending order of position.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    SortingNetworkOrderedWeightsArray(;
        merge::AbstractSortingNetworkMerge = BitonicMerge(),
        ordering::AbstractSortingNetworkOrdering = ComparatorOrdering()
    ) -> SortingNetworkOrderedWeightsArray

Keywords correspond to the struct's fields.

# Examples

```jldoctest
julia> SortingNetworkOrderedWeightsArray()
SortingNetworkOrderedWeightsArray
     merge ┼ BitonicMerge()
  ordering ┴ ComparatorOrdering()
```

# Related

  - [`AbstractOrderedWeightsArrayFormulation`](@ref)
  - [`ExactOrderedWeightsArray`](@ref)
  - [`ApproximateOrderedWeightsArray`](@ref)
  - [`AbstractSortingNetworkMerge`](@ref)
  - [`AbstractSortingNetworkOrdering`](@ref)
  - [`OrderedWeightsArray`](@ref)
  - [`OrderedWeightsArrayRange`](@ref)

# References

  - $(ref_dict[:goemans2015])
  - $(ref_dict[:batcher1968])
"""
@concrete struct SortingNetworkOrderedWeightsArray <: AbstractOrderedWeightsArrayFormulation
    """
    $(field_dict[:merge_owa])
    """
    merge
    """
    $(field_dict[:ordering_owa])
    """
    ordering
    function SortingNetworkOrderedWeightsArray(merge::AbstractSortingNetworkMerge,
                                               ordering::AbstractSortingNetworkOrdering)
        return new{typeof(merge), typeof(ordering)}(merge, ordering)
    end
end
function SortingNetworkOrderedWeightsArray(;
                                           merge::AbstractSortingNetworkMerge = BitonicMerge(),
                                           ordering::AbstractSortingNetworkOrdering = ComparatorOrdering())
    return SortingNetworkOrderedWeightsArray(merge, ordering)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Refuse an OWA weight vector `owa` that is not nondecreasing.

The relaxed sorting network lets a comparator raise its larger value and lower its smaller value by the same amount. A weight vector that decreases between two positions can then lower the risk by such a spread. The model then has no minimum, or its minimum falls below the OWA risk.

# Arguments

  - `alg`: The sorting-network formulation.
  - `owa`: OWA weight vector, after the range measure reverses its second vector.

# Validation

  - `issorted(owa)`. Raises a `DomainError`.

# Returns

  - `nothing`.

# Related

  - [`SortingNetworkOrderedWeightsArray`](@ref)
  - [`OrderedWeightsArray`](@ref)
  - [`OrderedWeightsArrayRange`](@ref)
"""
function assert_owa_formulation_weights(::SortingNetworkOrderedWeightsArray, owa::VecNum)
    @argcheck(issorted(owa),
              DomainError(owa,
                          "SortingNetworkOrderedWeightsArray needs a nondecreasing weight vector. The relaxed sorting network is not exact for a weight vector that decreases."))
    return nothing
end
"""
$(DocStringExtensions.TYPEDEF)

Mirrors the loss tail of an ordered-weights range into its gain tail.

An instance is the default `owa_hi` of [`OrderedWeightsArrayRange`](@ref). A call with a weight vector gives its reversal in a new vector, and a call with a callable gives the callable `reverse ∘ owa_lo`. The constructor of the measure calls the rule once and stores the result. It does so because a callable in the slot already means the builder of a weight vector.

# Examples

```jldoctest
julia> ReversedOWAWeights()([-0.7, -0.3, 0.0])
3-element Vector{Float64}:
  0.0
 -0.3
 -0.7
```

# Related

  - [`OrderedWeightsArrayRange`](@ref)
"""
struct ReversedOWAWeights <: AbstractAlgorithm end
# The reversal of a vector allocates on purpose: `owa_lo` belongs to the caller, and an in-place
# reverse would corrupt their vector or the cached return value of their closure.
function (::ReversedOWAWeights)(owa_lo::VecNum)
    return reverse(owa_lo)
end
function (::ReversedOWAWeights)(owa_lo::Union{Function,
                                              AbstractOrderedWeightsArrayFunction})
    return reverse ∘ owa_lo
end
"""
    gain_tail_owa(owa_hi::OWA_Func_VecNum, owa_lo::OWA_Func_VecNum)
    gain_tail_owa(rule::ReversedOWAWeights, owa_lo::OWA_Func_VecNum)

Resolve the gain-tail slot of an [`OrderedWeightsArrayRange`](@ref) against its loss tail.

Weights that the caller states come back unchanged. The rule is called on `owa_lo`. [`resolve_value`](@ref) cannot serve this slot, because it calls every callable, and a callable here is a builder of weights.

# Arguments

  - `owa_hi`: The weights of the gain tail, held reversed, or the callable that builds them.
  - `rule`: The rule that mirrors the loss tail.
  - `owa_lo`: The weights of the loss tail, or the callable that builds them.

# Returns

  - `owa_hi::OWA_Func_VecNum`: The weights of the gain tail, or the callable that builds them.

# Related

  - [`OrderedWeightsArrayRange`](@ref)
  - [`ReversedOWAWeights`](@ref)
"""
function gain_tail_owa(owa_hi::OWA_Func_VecNum, ::OWA_Func_VecNum)
    return owa_hi
end
function gain_tail_owa(rule::ReversedOWAWeights, owa_lo::OWA_Func_VecNum)
    return rule(owa_lo)
end
"""
    assert_owa_range_weights(alg, owa_lo::VecNum, owa_hi::VecNum)
    assert_owa_range_weights(alg, owa_lo::OWA_Func_VecNum, owa_hi::OWA_Func_VecNum)

Check the two weight vectors of an [`OrderedWeightsArrayRange`](@ref) against each other and against the formulation `alg`.

A callable has no vector before it reads the sample size, so a pair with a callable is checked when the model is built.

# Arguments

  - `alg`: OWA formulation of the risk measure.
  - `owa_lo`: The weights of the loss tail, or the callable that builds them.
  - `owa_hi`: The weights of the gain tail, held reversed, or the callable that builds them.

# Validation

  - `length(owa_lo) == length(owa_hi)`. Raises a `DimensionMismatch`.
  - `owa_lo - owa_hi` meets [`assert_owa_formulation_weights`](@ref).

# Returns

  - `nothing`.

# Related

  - [`OrderedWeightsArrayRange`](@ref)
  - [`assert_owa_formulation_weights`](@ref)
"""
function assert_owa_range_weights(alg::AbstractOrderedWeightsArrayFormulation,
                                  owa_lo::VecNum, owa_hi::VecNum)::Nothing
    @argcheck(length(owa_lo) == length(owa_hi),
              DimensionMismatch("owa_lo ($(length(owa_lo))) must match owa_hi ($(length(owa_hi)))"))
    return assert_owa_formulation_weights(alg, owa_lo - owa_hi)
end
function assert_owa_range_weights(::AbstractOrderedWeightsArrayFormulation,
                                  ::OWA_Func_VecNum, ::OWA_Func_VecNum)::Nothing
    return nothing
end
"""
$(DocStringExtensions.TYPEDEF)

Measures risk as the sum of a loss tail and a gain tail of the sorted portfolio returns, each an OWA risk.

The risk is the sorted returns weighted by the difference of two OWA weight vectors, `owa_lo` for the loss tail and `owa_hi` for the gain tail.

`owa_hi` is held reversed. The reversal makes the difference of the two weight vectors a range. `owa_lo` weighs the lower tail of the sorted returns and the reversed `owa_hi` weighs the upper tail, so `owa_lo - owa_hi` adds the two tails and does not cancel them. It is the weight-space form of the convention [`ValueatRiskRange`](@ref) states on the returns themselves.

The default `owa_hi` is the rule [`ReversedOWAWeights`](@ref), which mirrors `owa_lo`. The constructor calls it, and stores `reverse(owa_lo)` for a vector and `reverse ∘ owa_lo` for a callable. An `owa_hi` that the caller gives is stored as given. The stored `owa_hi` is never the rule, so a rebuild from the fields of an instance reverses nothing a second time.

Under [`ApproximateOrderedWeightsArray`](@ref) this type approximates each tail on its own, and the relaxation is tighter than one [`OrderedWeightsArray`](@ref) over a fused vector such as [`owa_cvar_rg`](@ref). So a range of OWA tails is spelled with this type, and the aliases [`OWA_RG`](@ref), [`OWA_CVaR_RG`](@ref) and [`OWA_TG_RG`](@ref) build it.

`w` holds the observation weights of both tails, on the terms that [`OrderedWeightsArray`](@ref) states. Each tail has its own distortion, and the risk is that of their difference.

!!! warning

    An `owa_hi` that you give is stored as given, so you must give it already reversed: `reverse(v)` for a vector `v`, and `reverse ∘ f` for a callable `f`. The constructor does not check the orientation. An unreversed `owa_hi` weighs the same lower tail as `owa_lo`, so `owa_lo - owa_hi` cancels the two tails instead of adding them, and the measure is not a range. [`ApproximateOrderedWeightsArray`](@ref) builds each tail from properties of its weight vector that a reordering leaves unchanged, so its model still optimises the range. The functor and [`expected_risk`](@ref) read `owa_lo - owa_hi`, so the risk that they report then differs from the model.

# Mathematical definition

```math
\\begin{align}
\\mathrm{OWARange}_{\\boldsymbol{\\omega}_{\\mathrm{lo}},\\boldsymbol{\\omega}_{\\mathrm{hi}}}(\\boldsymbol{x}) &= \\sum_{t=1}^{T} \\left(\\omega_{\\mathrm{lo},\\, t} - \\omega_{\\mathrm{hi},\\, t}\\right) x_{(t)}\\,.
\\end{align}
```

Where:

  - ``\\mathrm{OWARange}_{\\boldsymbol{\\omega}_{\\mathrm{lo}},\\boldsymbol{\\omega}_{\\mathrm{hi}}}(\\boldsymbol{x})``: Ordered weights array range.
  - $(math_dict[:xret])
  - $(math_dict[:T])
  - ``\\boldsymbol{\\omega}_{\\mathrm{lo}}``: Lower-tail OWA weight vector ``T \\times 1``.
  - ``\\boldsymbol{\\omega}_{\\mathrm{hi}}``: Upper-tail OWA weight vector ``T \\times 1``, held reversed.
  - $(math_dict[:x_t_asc])

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    OrderedWeightsArrayRange(;
        settings::RiskMeasureSettings = RiskMeasureSettings(),
        owa_lo::OWA_Func_VecNum = owa_tg,
        owa_hi::Union{OWA_Func_VecNum, ReversedOWAWeights} = ReversedOWAWeights(),
        w::Option{<:ObsWeights} = nothing,
        formulation::AbstractOrderedWeightsArrayFormulation = ApproximateOrderedWeightsArray()
    ) -> OrderedWeightsArrayRange

Keywords correspond to the struct's fields. `owa_hi = ReversedOWAWeights()` stores the reversal of `owa_lo`.

## Validation

  - If `owa_lo` is a `VecNum`: `!isempty(owa_lo)`. Raises an `IsEmptyError`.
  - If `owa_hi` is a `VecNum`: `!isempty(owa_hi)`. Raises an `IsEmptyError`.
  - If both `owa_lo` and `owa_hi` are `VecNum`: `length(owa_lo) == length(owa_hi)`. Raises a `DimensionMismatch`.
  - $(val_dict[:oow_rm])
  - If both `owa_lo` and `owa_hi` are `VecNum` and `formulation` is a [`SortingNetworkOrderedWeightsArray`](@ref): `issorted(owa_lo - owa_hi)`, with `owa_hi` as stored. Raises a `DomainError`. A callable is checked when the model is built.

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `w`: Replaced with the incoming [`ObsWeights`](@ref).

## Observation weight parameters

[`obs_weights_view`](@ref) indexes these fields to the selected observations:

  - `w`: Indexed to the selected observations through [`obs_weights_view`](@ref).

# Functor

    (r::OrderedWeightsArrayRange)(x::VecNum)

Computes the OWA range of a portfolio returns vector `x`, as the sorted returns weighted by `owa_lo - owa_hi`. An `owa_lo` or `owa_hi` that is a callable is evaluated at `length(x)` first, so the weight vectors always match the sample.

## Arguments

  - `x::VecNum`: Portfolio returns vector.

# Examples

```jldoctest
julia> OrderedWeightsArrayRange()
OrderedWeightsArrayRange
     settings ┼ RiskMeasureSettings
              │   scale ┼ Float64: 1.0
              │      ub ┼ nothing
              │     rke ┴ Bool: true
       owa_lo ┼ typeof(owa_tg): PortfolioOptimisers.owa_tg
       owa_hi ┼ ComposedFunction{typeof(reverse), typeof(owa_tg)}: reverse ∘ PortfolioOptimisers.owa_tg
            w ┼ nothing
  formulation ┼ ApproximateOrderedWeightsArray
              │   p ┴ Vector{Float64}: [2.0, 3.0, 4.0, 10.0, 50.0]
```

The worst realisation, mirrored into the gain tail, gives the range of the returns.

```jldoctest
julia> x = [0.02, -0.01, 0.03, -0.04];

julia> OrderedWeightsArrayRange(; owa_lo = owa_wr)(x) ≈ maximum(x) - minimum(x)
true

julia> OrderedWeightsArrayRange(; owa_lo = owa_wr(4), owa_hi = reverse(owa_wr(4)))(x) ≈
       maximum(x) - minimum(x)
true
```

# Related

  - [`OWA_RG`](@ref)
  - [`OWA_CVaR_RG`](@ref)
  - [`OWA_TG_RG`](@ref)
  - [`OrderedWeightsArray`](@ref)
  - [`ReversedOWAWeights`](@ref)
  - [`AbstractOrderedWeightsArrayFormulation`](@ref)
  - [`ExactOrderedWeightsArray`](@ref)
  - [`SortingNetworkOrderedWeightsArray`](@ref)
  - [`ApproximateOrderedWeightsArray`](@ref)
  - [`RiskMeasureSettings`](@ref)

# References

  - $(ref_dict[:owaog])
  - $(ref_dict[:owa1])
  - $(ref_dict[:cajas2025]) Section 7.2.3.
"""
@propagatable @concrete struct OrderedWeightsArrayRange <: AbstractRangeRiskMeasure
    """
    $(field_dict[:settings_rm])
    """
    settings
    """
    $(field_dict[:owa_lo])
    """
    owa_lo
    """
    $(field_dict[:owa_hi])
    """
    owa_hi
    """
    $(field_dict[:oow])
    """
    @pprop @wprop w
    """
    $(field_dict[:alg])
    """
    formulation
    function OrderedWeightsArrayRange(settings::RiskMeasureSettings,
                                      owa_lo::OWA_Func_VecNum,
                                      owa_hi::Union{OWA_Func_VecNum, ReversedOWAWeights},
                                      w::Option{<:ObsWeights},
                                      formulation::AbstractOrderedWeightsArrayFormulation)
        assert_nonempty(owa_lo, :owa_lo)
        owa_hi = gain_tail_owa(owa_hi, owa_lo)
        assert_nonempty(owa_hi, :owa_hi)
        assert_owa_range_weights(formulation, owa_lo, owa_hi)
        assert_nonempty_nonneg_finite_val(w, :w)
        return new{typeof(settings), typeof(owa_lo), typeof(owa_hi), typeof(w),
                   typeof(formulation)}(settings, owa_lo, owa_hi, w, formulation)
    end
end
function OrderedWeightsArrayRange(; settings::RiskMeasureSettings = RiskMeasureSettings(),
                                  owa_lo::OWA_Func_VecNum = owa_tg,
                                  owa_hi::Union{OWA_Func_VecNum, ReversedOWAWeights} = ReversedOWAWeights(),
                                  w::Option{<:ObsWeights} = nothing,
                                  formulation::AbstractOrderedWeightsArrayFormulation = ApproximateOrderedWeightsArray())
    return OrderedWeightsArrayRange(settings, owa_lo, owa_hi, w, formulation)
end
# Deferrable slots — see `deferred_slots`. Both builders carry them. The stored `owa_hi` is never
# the default rule, so the positional rebuild of `rebuild_with_slots` stores it as given and
# reverses nothing a second time.
deferred_slots(r::OrderedWeightsArrayRange) = (; owa_lo = r.owa_lo, owa_hi = r.owa_hi)
# Calibration slots — see `calibration_slots`. The container names its two children, on the
# terms the single-builder container above states.
function calibration_slots(r::OrderedWeightsArrayRange)
    return merge(isa(r.owa_lo, OWA_CalOccupant) ? (; owa_lo = r.owa_lo) : (;),
                 isa(r.owa_hi, OWA_CalOccupant) ? (; owa_hi = r.owa_hi) : (;))
end
# A builder has no observation weights of its own, so the measure hands it those that it reads.
# A Calibration Rule in the builder then counts its scenarios under them, as the rule of a
# measure that holds its own level does (#2875).
function resolve_deferred_quantities(r::OrderedWeightsArray, pr::AbstractPriorResult,
                                     slv = nothing)
    owa = resolve_owa_builder(r.owa, pr, sel(r.w, pr.w), slv)
    return rebuild_with_slots(r, (; owa = owa))
end
function resolve_deferred_quantities(r::OrderedWeightsArrayRange, pr::AbstractPriorResult,
                                     slv = nothing)
    w = sel(r.w, pr.w)
    owa_lo = resolve_owa_builder(r.owa_lo, pr, w, slv)
    owa_hi = resolve_owa_builder(r.owa_hi, pr, w, slv)
    return rebuild_with_slots(r, (; owa_lo = owa_lo, owa_hi = owa_hi))
end
"""
    resolve_owa_builder(owa, pr::AbstractPriorResult, w, slv)
    resolve_owa_builder(owa::OWA_RevFunc, pr::AbstractPriorResult, w, slv)

Resolve the calibration slots of the weight builder `owa` against the prior result `pr` and the observation weights `w` of the measure that holds it.

The method of [`OWA_RevFunc`](@ref) resolves the builder inside the reversal, because the constructor of [`OrderedWeightsArrayRange`](@ref) stores `owa_hi` as `reverse ∘ owa_lo` under its default. A weight vector, a plain function and a builder that holds numbers come back unchanged.

# Arguments

  - `owa`: The weights of the slot: a vector, a function or a weight builder.
  - `pr`: Prior result that the rule reads.
  - `w`: The observation weights of the measure, or those of the prior, or `nothing`.
  - `slv`: Effective solver, or `nothing`.

# Returns

  - `owa`: The weights of the slot, with a number in each calibration slot.

# Related

  - [`OrderedWeightsArray`](@ref)
  - [`OrderedWeightsArrayRange`](@ref)
  - [`resolve_calibration_slot`](@ref)
  - [`resolve_deferred_quantities`](@ref)
"""
function resolve_owa_builder(owa, pr::AbstractPriorResult, w, slv)
    slots = calibration_slots(owa)::NamedTuple
    if isempty(slots)
        return owa
    end
    return rebuild_with_slots(owa,
                              map((key, slot) -> resolve_calibration_slot(slot, key, pr, w,
                                                                          slv),
                                  NamedTuple{keys(slots)}(keys(slots)), slots))
end
function resolve_owa_builder(owa::OWA_RevFunc, pr::AbstractPriorResult, w, slv)
    inner = resolve_owa_builder(owa.inner, pr, w, slv)
    return inner === owa.inner ? owa : reverse ∘ inner
end
# Calibration slots — see `calibration_slots`. The reversal states no quantity of its own,
# so it names the builder it wraps and that builder names its own slots.
calibration_slots(x::OWA_RevFunc) = (; inner = x.inner)
# Tail decomposition — see `range_tails`. Declared for the approximate formulation only: the
# exact one collapses both tails into a single constraint on `owa_lo - owa_hi`, so it fuses rather
# than duplicating. The stored `owa_hi` is the reversed gain tail, so each tail is an ordinary
# `OrderedWeightsArray` over its own weight vector.
function range_tails(r::OrderedWeightsArrayRange{<:Any, <:Any, <:Any, <:Any,
                                                 <:ApproximateOrderedWeightsArray})
    settings = RiskMeasureSettings(; rke = false)
    return RangeTails(OrderedWeightsArray(; settings = settings, owa = r.owa_lo, w = r.w,
                                          formulation = r.formulation),
                      OrderedWeightsArray(; settings = settings, owa = r.owa_hi, w = r.w,
                                          formulation = r.formulation))
end
function (r::OrderedWeightsArrayRange)(x::VecNum)
    w = checked_observation_weights(r.w, x)
    owa_lo = owa_form(r.owa_lo, w, length(x), :owa_lo)
    owa_hi = owa_form(r.owa_hi, w, length(x), :owa_hi)
    return owa_risk(owa_lo - owa_hi, x, w)
end

# Expected-risk input kind — see `risk_input_kind`.
risk_input_kind(::OrderedWeightsArray) = NetReturnsInput()
risk_input_kind(::OrderedWeightsArrayRange) = NetReturnsInput()

# The `# Interfaces`-marked type of #1137 (ADR 0154). Its section names only the callable
# shape, so no separate verb is promoted alongside it.

export ExactOrderedWeightsArray, ApproximateOrderedWeightsArray, OrderedWeightsArray,
       OrderedWeightsArrayRange, ReversedOWAWeights, OddEvenMerge, BitonicMerge,
       ComparatorOrdering, WireOrdering, SortingNetworkOrderedWeightsArray
public AbstractSortingNetworkMerge, sorting_network, AbstractSortingNetworkOrdering,
       sorting_network_columns
