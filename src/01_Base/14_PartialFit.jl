"""
    partial_fit!(est, X)

Folds observations into an estimator's partial-fit state, and returns the estimator.

An incremental fit reads each observation once. It keeps the data that the estimate needs in an [`AbstractPartialFitState`](@ref), so a later call starts from that state and does not read the sample again. The state is in the `cache` field of the estimator, which holds `nothing` until the first call. That field is the one Result that an estimator holds.

The states of the sample mean, variance, covariance, coskewness and cokurtosis also keep the accuracy of the estimate. Each one adds an observation by Welford's recursion and a block by [`chan_merge`](@ref), and both centre each increment on the running mean. The textbook one-pass formula subtracts two large sums instead. Table 1 of [chan1983](@cite) bounds the relative error of the variance by ``N \\kappa^2 u`` for the textbook formula, and by ``N \\kappa u`` for the updating formula. ``N`` is the number of observations, ``u`` is the unit roundoff, and ``\\kappa`` is about the mean divided by the standard deviation. So a price series whose mean is 1000 times its standard deviation gives the textbook formula a bound 1000 times larger.

Each family writes a method of this verb. The method writes into the array fields of the state where it can. It builds a new state with the new scalar fields through the positional constructor of the state. So it returns a **new** estimator, and the caller must rebind it.

A step can throw, for example at a row that a check refuses, or at an interrupt from the keyboard. The caller then has no new estimator, and goes on with the one that it passed.

A prior, an optimiser, a [`Pipeline`](@ref) and a [`Blend`](@ref) keep their values when their step throws. Such a step writes into no array that the estimator it started from reads. A read of that estimator then gives the numbers from before the step. A retry with corrected data gives the numbers of a stream that never failed, to the last bit.

That estimator keeps its values until the next step. A prior writes the new states of its members into the arrays of an earlier step, see [`PriorCarryState`](@ref). Two steps can write over the arrays of an estimator:

  - The second step after it. An estimator from one step ago is right, and an estimator from two steps ago has lost its arrays.
  - A second step from the estimator that it came from, when that estimator came from a step too. The result of the second step is right, and the result of the first step has lost its arrays. When the second step takes no array of the first result, both results are right. Each one has the rows of its own step, see [`SampleBufferState`](@ref).

A prior that lost its arrays throws an `ArgumentError` at each use of its state. An optimiser, a [`Pipeline`](@ref) or a [`Blend`](@ref) that holds such a prior throws it too. The uses are a call with no data, a step, [`partial_fit`](@ref), [`copy_states`](@ref), [`merge_states`](@ref) and [`Resume`](@ref). A batch call reads no state, and it still answers.

The other cases below can leave wrong numbers in an estimator, and no later call throws an error for them. The `!` in the name shows this.

  - A step on a moment estimator itself, such as `partial_fit!(ce, X)` on a covariance. The fold writes into the arrays of `ce`, and the new count goes into the result alone. After every step, also after one that succeeds, the old `ce` describes neither the old sample nor the new one. A row of a wrong length is refused before the first write. An interrupt, or a refusal at a later row of a block, leaves a part of the block in the arrays.
  - A member that a caller reads out of an old prior, such as `cov(pe.ce)`. The prior knows that it lost its arrays, and the member does not.
  - A member of a caller that keeps its state outside a `cache` field, for example in a mutable field or in a global. The library cannot see that state and cannot protect it.

The sign of such a fault is an estimate that a batch fit over the same observations does not give. The cure is to go back to a state that is right. [`partial_fit`](@ref) has none of these faults, because it folds a copy of each state. It leaves the estimator that it got as it was. A stream that needs the speed of `partial_fit!` can take a copy with [`copy_states`](@ref) before a step, and go back to that copy. An estimator that is already wrong has no repair: fit it again from the data.

A batch verb ignores the state. `var(ce, X)` fits `X` alone, so an estimator that holds a state still gives the estimate of any `X`.

A prior keeps the arrays of its members twice. For a covariance that is a second accumulator, 2 MB of `Float64` at 500 assets. A state that is saved goes to the file with the spare arrays of its prior. They change no number, and the first step after the load uses them again. `PortfolioOptimisers.copy_states(est)` gives an equal estimator with no spare arrays, which is the smaller file.

# Interfaces

A family that answers this verb implements two methods:

  - `partial_fit!(est, X::MatNum; dims::Int = 1, kwargs...) -> est`: Folds every observation of `X`, in order.
  - `partial_fit!(est, x::VecNum; kwargs...) -> est`: Folds one observation, whose entries are the assets.

A family that folds also states it through [`supports_partial_fit`](@ref):

  - `supports_partial_fit(est::MyEstimator) -> Bool`: Returns `true`.

The outer estimator keeps the promise of a step that throws for each member that follows two rules:

  - A moment estimator keeps its state in its `cache` field, or in the `cache` of an estimator that it holds. The state has a right `Base.copy`. The step gives the member a copy to fold. The rebuild of the member calls its keyword constructor with every field.
  - A prior or an optimiser that a caller writes makes its own step safe. It writes into no array that the estimator it got reads. The simplest form folds each member with [`partial_fit`](@ref) in place of `partial_fit!`, and appends to no array of its own `cache` in place.

The fallback returns `true` only for an estimator whose `cache` holds a [`SampleBufferState`](@ref). The carry fold of a [`CrossSectionalFactorPrior`](@ref) reads this answer. At each step, it fits a member that returns `false` again, over every row. Under [`FoldOnly`](@ref), the constructor of the prior refuses such a `ve`.

# Arguments

  - `est`: The estimator whose state the verb folds.
  - `X`: Observations to fold. A matrix holds one observation per row when `dims == 1`, and one per column when `dims == 2`. A vector is a single observation across the assets.

# Returns

  - `est`: The estimator, with its `cache` field rebound to the state after the last observation.

# Related

  - [`AbstractPartialFitState`](@ref)
  - [`partial_fit`](@ref)
  - [`copy_states`](@ref)
  - [`fold_member`](@ref)
  - [`merge_states`](@ref)
  - [`chan_merge`](@ref)

# References

  - $(ref_dict[:chan1983]) Table 1. $(ref_dict[:no_original_source])
"""
function partial_fit! end
"""
    partial_fit(est, args...; kwargs...)

Folds observations into a copy of the partial-fit state of an estimator, and returns the estimator that holds the copy.

This is the value form of [`partial_fit!`](@ref), as [`matrix_processing`](@ref) is the value form of [`matrix_processing!`](@ref). The verb does not change the estimator that it gets, or the state of that estimator. So two folds that start from one estimator do not change each other.

One generic method applies to every family of the `partial_fit!` interface, so a family writes no method for it. A family whose fold always builds a new state can add a method, to skip a copy that nothing reads. [`Coskewness`](@ref) and [`Cokurtosis`](@ref) add one.

# Interfaces

A family that overrides this verb implements the two methods the family already answers under [`partial_fit!`](@ref):

  - `partial_fit(est, X::MatNum; dims::Int = 1, kwargs...) -> est`: Folds every observation of `X`, in order.
  - `partial_fit(est, x::VecNum; kwargs...) -> est`: Folds one observation, whose entries are the assets.

# Arguments

  - `est`: The estimator whose state the verb folds.
  - `X`: Observations to fold. A matrix holds one observation per row when `dims == 1`, and one per column when `dims == 2`. A vector is a single observation across the assets.

# Returns

  - `est`: A new estimator, whose states hold the fold after the last observation.

# Related

  - [`AbstractPartialFitState`](@ref)
  - [`partial_fit!`](@ref)
  - [`copy_states`](@ref)
  - [`merge_states`](@ref)
"""
function partial_fit end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Generic method of [`partial_fit`](@ref). Copies every state that the estimator tree holds, and folds the observations into the copies.

Every family of the `partial_fit!` interface uses this method, because the copy and the fold are the same two steps for each state. The copy is [`copy_states`](@ref), which [`Resume`](@ref) also calls at entry. It copies the `cache` of the estimator when that field holds a state. It goes into every field that holds an estimator, and it rebuilds each outer estimator whose fields changed.

So the method also applies to an outer estimator that folds through the states of its members. A [`HighOrderPriorEstimator`](@ref) folds its `pe`, `ske` and `kte`, and a hierarchical optimiser folds its `opt.pe`. The states of the kept outer estimator do not change, as for a leaf. The cost is one copy of each state in the tree. For a second-order family, that copy costs as much as the fold of one observation.

An estimator with no incremental fit holds no state, so the walk returns it with no change. [`partial_fit!`](@ref) then refuses it, and the message names the type of the estimator.

# Algorithm

 1. Copy every state of the estimator tree with [`copy_states`](@ref), giving a rebuilt tree. A tree that holds no state comes back with no change, because the fold makes a new state.
 2. Fold the observations into the copies with [`partial_fit!`](@ref), and return the estimator that it gives.

# Arguments

  - `est`: The estimator whose state the verb folds.
  - `args...`: The observations, forwarded to [`partial_fit!`](@ref).
  - `kwargs...`: Additional keyword arguments, forwarded to [`partial_fit!`](@ref).

# Returns

  - `est`: A new estimator, whose states hold the fold after the last observation.

# Related

  - [`partial_fit`](@ref)
  - [`partial_fit!`](@ref)
  - [`copy_states`](@ref)
  - [`AbstractPartialFitState`](@ref)
"""
function partial_fit(est::Union{AbstractEstimator, StatsBase.CovarianceEstimator}, args...;
                     kwargs...)
    return partial_fit!(copy_states(est), args...; kwargs...)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Removes the partial-fit state from an estimator whose observations a view selects.

[`obs_weights_view`](@ref) selects observations, and a state describes the observations of its fit. A state has no slice on that axis, because no numerically stable operation removes an observation from a running accumulator. For the same reason, [`partial_fit!`](@ref) refuses an estimator under a [`RollingWindow`](@ref). So the method returns `nothing` in place of the state. The viewed estimator then refuses a call with no data, and it gives no estimate over observations that the view excluded.

The asset axis is different, and a state has a slice on it. [`port_opt_view`](@ref) keeps a subset of the assets. A family whose state has an exact sub-state over that subset returns it by an index copy.

# Arguments

  - `::AbstractPartialFitState`: The state the estimator carries, read for its type alone.
  - `::Any`: Index of the observations to keep, which no slice of a state reads.

# Returns

  - `nothing`.

# Related

  - [`AbstractPartialFitState`](@ref)
  - [`obs_weights_view`](@ref)
  - [`port_opt_view`](@ref)
  - [`partial_fit!`](@ref)
"""
obs_weights_view(::AbstractPartialFitState, ::Any) = nothing
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Refuses two partial-fit states that cannot be merged, naming the reason.

Two states merge only when they describe the same estimate over the same assets. So the two operands must be the same struct, and each array field must have the same shape in both. The check applies to a state whose array sizes depend on the assets alone. A [`SampleBufferState`](@ref) holds one row for each observation, so its merge does not call this check.

A family whose merge needs more adds a method that calls this check first. An exponentially weighted state is one. After this check, its method refuses every pair, because the state does not record a reset of an asset inside the second block.

# Algorithm

 1. Refuse the pair when the two operands are not the same struct, whatever their type parameters.
 2. Walk the fields of the pair in declaration order.
 3. Refuse the pair when a field holds an array in both operands and the two shapes differ.

# Arguments

  - `a`: The state of the first block of observations.
  - `b`: The state of the second block of observations.

# Validation

  - `a` and `b` are the same struct. The function throws an `ArgumentError` otherwise.
  - Every array field of `a` has the shape of its counterpart in `b`. The function throws a `DimensionMismatch` otherwise.

# Returns

  - `nothing`.

# Related

  - [`AbstractPartialFitState`](@ref)
  - [`merge_states`](@ref)
  - [`chan_merge`](@ref)
"""
function assert_mergeable_states(a::AbstractPartialFitState, b::AbstractPartialFitState)
    @argcheck(Base.typename(typeof(a)) === Base.typename(typeof(b)),
              ArgumentError("two partial-fit states of different types cannot be merged, but `a` is a `$(typeof(a))` and `b` is a `$(typeof(b))`."))
    for i in 1:nfields(a)
        fa = getfield(a, i)
        fb = getfield(b, i)
        if isa(fa, AbstractArray) && isa(fb, AbstractArray)
            @argcheck(size(fa) == size(fb),
                      DimensionMismatch("two partial-fit states over different numbers of assets cannot be merged, but field `$(fieldname(typeof(a), i))` has size $(size(fa)) in `a` and $(size(fb)) in `b`."))
        end
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Folds the observation count, the mean and the second-moment accumulator of two blocks into those of the concatenated block.

Equation 2.1 of [chan1979](@cite) states the merge for one series, and Equation 3.1 of [pebay2008](@cite) states it for a co-moment matrix. The merge is associative and symmetric in the two blocks. So any split of a sample into disjoint blocks gives the state of the whole sample, in any order of the merges. ``M`` is the sum of the products of the deviations, not the variance. So a caller divides it by the count, or by the count minus one, after the last merge.

# Mathematical definition

```math
\\begin{align}
n &= n_A + n_B\\\\
\\boldsymbol{\\delta} &= \\boldsymbol{\\mu}_B - \\boldsymbol{\\mu}_A\\\\
\\boldsymbol{\\mu} &= \\boldsymbol{\\mu}_A + \\boldsymbol{\\delta} \\frac{n_B}{n}\\\\
M &= M_A + M_B + \\boldsymbol{\\delta} \\boldsymbol{\\delta}^{\\intercal} \\frac{n_A n_B}{n}\\, .
\\end{align}
```

Where:

  - ``n_A``, ``n_B``: The observation counts of the two blocks.
  - ``\\boldsymbol{\\mu}_A``, ``\\boldsymbol{\\mu}_B``: The means of the two blocks.
  - ``M_A``, ``M_B``: The second-moment accumulators of the two blocks, each the sum of the products of the deviations from the mean of its block.
  - ``\\boldsymbol{\\delta}``: The difference of the two means.

When ``M`` holds one accumulator for each asset, and not a co-moment matrix, the outer product ``\\boldsymbol{\\delta} \\boldsymbol{\\delta}^{\\intercal}`` becomes its diagonal, the elementwise square ``\\boldsymbol{\\delta}^2``. For one series with the block sums ``T_A = n_A \\mu_A`` and ``T_B = n_B \\mu_B``, the last term equals ``\\frac{n_A}{n_B n} \\left( \\frac{n_B}{n_A} T_A - T_B \\right)^2``, which is the form of Equation 2.1b of [chan1979](@cite).

# Algorithm

 1. Add the two counts, giving `n`.
 2. Subtract the two means, giving `delta`.
 3. Move the first mean along `delta` by the share of the total that the second block holds, giving `mu`.
 4. Add the two accumulators, and add the outer product of `delta` scaled by `n_a * n_b / n`, giving `M`.

# Arguments

  - `n_a`: Observation count of the first block.
  - `mu_a`: Mean of the first block.
  - `M_a`: Second-moment accumulator of the first block.
  - `n_b`: Observation count of the second block.
  - `mu_b`: Mean of the second block.
  - `M_b`: Second-moment accumulator of the second block.

# Validation

  - `n_a + n_b > 0`. The function throws a `DomainError` otherwise, because the merge divides by the total count.

# Returns

  - `(n, mu, M)::Tuple`: The count, the mean and the accumulator of the concatenated block.

# Examples

```jldoctest
julia> PortfolioOptimisers.chan_merge(1, [1.0, 2.0], [0.0, 0.0], 1, [3.0, 6.0], [0.0, 0.0])
(2, [2.0, 4.0], [2.0, 8.0])
```

# Related

  - [`AbstractPartialFitState`](@ref)
  - [`merge_states`](@ref)

# References

  - $(ref_dict[:chan1979]) Equation 2.1, page 4.
  - $(ref_dict[:pebay2008]) Equation 3.1, page 12.
"""
function chan_merge(n_a::Number, mu_a::Union{Number, VecNum}, M_a::Union{Number, VecNum},
                    n_b::Number, mu_b::Union{Number, VecNum}, M_b::Union{Number, VecNum})
    n = n_a + n_b
    @argcheck(n > zero(n), DomainError(n, "n_a + n_b must be positive"))
    delta = mu_b .- mu_a
    mu = mu_a .+ delta .* (n_b / n)
    M = M_a .+ M_b .+ delta .^ 2 .* (n_a * n_b / n)
    return n, mu, M
end
function chan_merge(n_a::Number, mu_a::VecNum, M_a::MatNum, n_b::Number, mu_b::VecNum,
                    M_b::MatNum)
    n = n_a + n_b
    @argcheck(n > zero(n), DomainError(n, "n_a + n_b must be positive"))
    delta = mu_b .- mu_a
    mu = mu_a .+ delta .* (n_b / n)
    M = M_a .+ M_b .+ (delta * transpose(delta)) .* (n_a * n_b / n)
    return n, mu, M
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Combines two partial-fit states fitted on disjoint blocks of observations into the state of the concatenated block.

Each state family implements its own method, so a call reaches this generic method only for a pair that no family answers. The method refuses a pair that cannot merge, and it names the method that the family must implement. The verb is not `Base.merge`. On a `Dict` and on a `NamedTuple`, `Base.merge` keeps the value of the right operand when a key is in both, and this merge adds the two states.

# Algorithm

 1. Refuse the pair with [`assert_mergeable_states`](@ref), which names a type mismatch and a mismatch of the asset count.
 2. Throw an `ArgumentError` that names the `merge_states` method that the family of the state must implement.

# Arguments

  - `a`: The state of the first block of observations.
  - `b`: The state of the second block of observations.

# Validation

  - `a` and `b` pass [`assert_mergeable_states`](@ref).
  - The family of `a` implements `merge_states`. The function throws an `ArgumentError` otherwise.

# Returns

  - `state::AbstractPartialFitState`: The state that the fit of the two blocks as one block gives.

# Related

  - [`AbstractPartialFitState`](@ref)
  - [`assert_mergeable_states`](@ref)
  - [`chan_merge`](@ref)
"""
function merge_states(a::AbstractPartialFitState, b::AbstractPartialFitState)
    assert_mergeable_states(a, b)
    name = Base.typename(typeof(a)).name
    return throw(ArgumentError("$name is an AbstractPartialFitState with no `merge_states` method. Implement `merge_states(a::$name, b::$name)`, which calls `assert_mergeable_states` first, refuses any further mismatch of its own, and folds the two states with `chan_merge`. See the `AbstractPartialFitState` docstring for the interface."))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Refuses a partial-fit state whose count, mean or accumulator cannot describe a sample.

The states of the sample mean, variance and covariance hold the same three quantities, so one check applies to the three. The count must not be negative, and the mean must not be empty. Each axis of the accumulator must have the length of the mean. The accumulator holds one entry for each asset in a variance state, and it is a co-moment matrix in a covariance state. The axis rule reads both.

The inner constructor of each state calls this function, so a fold, a rebuild and a lens write run it. Each check costs `O(1)`. The scan for finite values costs `O(N²)` for a covariance state, which is as much as the fold of one observation, so the keyword constructor alone runs it, see [`assert_partial_fit_values`](@ref).

# Algorithm

 1. Refuse a negative `n`.
 2. Refuse an empty `mu`.
 3. Return when `M` is `nothing`, which is the mean-only state.
 4. Refuse an `M` whose any axis does not have the length of `mu`.

# Arguments

  - $(arg_dict[:pf_n])
  - $(arg_dict[:pf_mu])
  - `M`: The second-moment accumulator, or `nothing` for a state that holds a mean alone.

# Validation

  - `n >= 0`. The function throws a `DomainError` otherwise.
  - `!isempty(mu)`. The function throws an `IsEmptyError` otherwise.
  - Every axis of `M` has the length of `mu`. The function throws a `DimensionMismatch` otherwise.

# Returns

  - `nothing`.

# Related

  - [`AbstractPartialFitState`](@ref)
  - [`assert_partial_fit_values`](@ref)
  - [`merge_states`](@ref)
"""
function assert_partial_fit_state(n::Integer, mu::VecNum, M::Option{<:ArrNum} = nothing)
    assert_nonneg(n, :n)
    assert_nonempty(mu, :mu)
    if !isnothing(M)
        @argcheck(all(==(length(mu)), size(M)),
                  DimensionMismatch("every axis of `M` must have the length of `mu`, but `mu` has length $(length(mu)) and `M` has size $(size(M))."))
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Refuses a partial-fit state whose mean or accumulator holds a value that is not finite.

The keyword constructor of the states of the sample mean, variance and covariance calls this function on the values that a caller gives. The inner constructor does not, because the fold of one observation builds the state through it, and the scan of `M` costs as much as that fold. [`assert_partial_fit_state`](@ref) holds the checks that each route runs.

# Arguments

  - $(arg_dict[:pf_mu])
  - `M`: The second-moment accumulator, or `nothing` for a state that holds a mean alone.

# Validation

  - Every entry of `mu` is finite. The function throws an `IsNonFiniteError` otherwise.
  - Every entry of `M` is finite. The function throws an `IsNonFiniteError` otherwise.

# Returns

  - `nothing`.

# Related

  - [`AbstractPartialFitState`](@ref)
  - [`assert_partial_fit_state`](@ref)
"""
function assert_partial_fit_values(mu::VecNum, M::Option{<:ArrNum} = nothing)
    assert_all_finite(mu, :mu)
    if !isnothing(M)
        assert_all_finite(M, :M)
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the partial-fit state that an estimator holds, and refuses an estimator that holds none.

A batch verb with the estimator alone, and no data, reads the state from the `cache` field. That field holds `nothing` until the first fold. The refusal names the verb that fills the field, so the caller gets an instruction and not a `MethodError`. An estimator with no `cache` field gets the same refusal.

# Arguments

  - `est`: The estimator whose `cache` field holds the state.

# Validation

  - `est.cache` is not `nothing`. The function throws an `ArgumentError` otherwise.

# Returns

  - `state::AbstractPartialFitState`: The state that the estimator holds.

# Related

  - [`AbstractPartialFitState`](@ref)
  - [`partial_fit!`](@ref)
"""
function partial_fit_cache(est::Union{AbstractEstimator, StatsBase.CovarianceEstimator})
    # An estimator with no `cache` field at all reads as one carrying nothing, so a family
    # that implements no `partial_fit!` meets the same named refusal rather than a
    # `FieldError`.
    cache = hasfield(typeof(est), :cache) ? getfield(est, :cache) : nothing
    @argcheck(!isnothing(cache),
              ArgumentError("`$(typeof(est))` carries no partial-fit state, so there is nothing to read. Call `partial_fit!` on it first, or pass a state as the second argument."))
    return cache
end

"""
    observation_count(est::Union{AbstractEstimator, StatsBase.CovarianceEstimator}) -> Integer
    observation_count(state::AbstractPartialFitState) -> Integer

Returns the number of observations that an estimator folded into its partial-fit state.

The states of the sample moments and the sample buffer record this count in an `n` field. A call with no data that needs the sample size, and not the sample, reads the count from the state. [`Statistics.cov`](@ref) of a [`PortfolioOptimisersCovariance`](@ref) is one such call. Its matrix processing reads `size(X, 1)` alone in a batch fit, and the folded count is that number, with the rows that hold a `NaN`.

The estimator method reads the state from `est.cache`, and the state method reads the count. A state that keeps the count in another field adds its own state method. The two exponentially weighted covariance states do this. A composite that folds through an inner estimator, and keeps no state of its own, adds an estimator method that reads the inner estimator.

# Arguments

  - `est`: The estimator whose state holds the count.
  - `state`: The state that holds the count.

# Validation

  - `est.cache` is not `nothing`. The function throws an `ArgumentError` otherwise.
  - The state has an `n` field, or a method of its own. The function throws an `ArgumentError` otherwise.

# Returns

  - `n::Integer`: The number of observations folded so far.

# Related

  - [`partial_fit_cache`](@ref)
  - [`partial_fit!`](@ref)
  - [`AbstractPartialFitState`](@ref)
  - [`matrix_processing_reads_count`](@ref)
"""
function observation_count(est::Union{AbstractEstimator, StatsBase.CovarianceEstimator})
    return observation_count(partial_fit_cache(est))
end
function observation_count(state::AbstractPartialFitState)
    @argcheck(hasfield(typeof(state), :n),
              ArgumentError("`$(nameof(typeof(state)))` records no count of the observations that it folded, so a call with no data cannot read the sample size from it. Pass the observations, as in `cov(ce, X)`."))
    return getfield(state, :n)
end
"""
    shared_series_member_rows(X::MatNum, gaps::Nothing; kwargs...)
    shared_series_member_rows(X::MatNum, gaps::AbstractVector{Bool}; active_mask = nothing,
                              estimation_mask = nothing, kwargs...)

Returns the observations of a carry step that its members fold, and the keyword arguments of their fold.

A carry fold adds each observation to running moments. A batch fit drops an observation with a Shared Series gap, see [`shared_series_view`](@ref), so the running moments must not get it. The carried rows keep it, because the Fold Context of an optimiser holds one row for each observation. So the members fold the unmarked rows of `X` and the same rows of each mask. The carried rows keep every row and its mark.

# Algorithm

The method that Julia selects is the algorithm.

 1. When `gaps` is `nothing`, return `X` and the keyword arguments with no change.
 2. Otherwise, find the rows that `gaps` does not mark. Return the views of `X` and of each mask at those rows, and the other keyword arguments.

# Arguments

  - `X`: The observations of the step, `observations × assets`.
  - `gaps`: One mark for each observation, `true` at an observation with a Shared Series gap, or `nothing`.
  - $(arg_dict[:pf_active_mask])
  - $(arg_dict[:pf_estimation_mask])
  - `kwargs...`: The other keyword arguments of the fold of a member, unchanged.

# Returns

  - `(X, kwargs)::Tuple`: The observations that the members fold, and the keyword arguments of their fold.

# Related

  - [`fold_member`](@ref)
  - [`shared_series_gaps`](@ref)
  - [`fold_prior_step`](@ref)
"""
function shared_series_member_rows(X::MatNum, ::Nothing; kwargs...)
    return X, (; kwargs...)
end
function shared_series_member_rows(X::MatNum, gaps::AbstractVector{Bool};
                                   active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing,
                                   estimation_mask::Option{<:AbstractMatrix{<:Bool}} = nothing,
                                   kwargs...)
    rows = findall(!, gaps)
    active = isnothing(active_mask) ? (;) : (; active_mask = view(active_mask, rows, :))
    estimation = if isnothing(estimation_mask)
        (;)
    else
        (; estimation_mask = view(estimation_mask, rows, :))
    end
    return view(X, rows, :), (; active..., estimation..., kwargs...)
end
"""
    fold_rows(first_fold, est, X::MatNum, dims::Integer,
              active_mask::Option{<:AbstractMatrix{<:Bool}})

Folds every row of a block into an estimator, one observation at a time, together with its row of the active mask.

A Welford update reads one observation at a time, so the block arm of [`partial_fit!`](@ref) of each estimator that folds by it calls this function. The result equals the result of the same rows given one at a time.

A fold in place gives [`partial_fit!`](@ref) as the fold of the first row. [`fold_spare`](@ref) gives one that writes the state into other arrays, and the later rows fold in place in those arrays.

# Algorithm

 1. Orient `X` and `active_mask` to `observations × assets` with [`dims_oriented`](@ref), and check that their sizes agree. Take no mask when `active_mask` excludes no cell, by [`excluding_mask`](@ref).
 2. Fold the first row with `first_fold`. Rebind the estimator.
 3. Fold each later row in order with the single-observation arm of [`partial_fit!`](@ref). Rebind the estimator after each row.

# Arguments

  - `first_fold`: The fold of the first row, called as `first_fold(est, x; active_mask)`.
  - `est`: The estimator whose state the function folds.
  - $(arg_dict[:X])
  - $(arg_dict[:dims])
  - `active_mask`: The active mask of the Asset Panel, with the same size as `X`, or `nothing`.

# Validation

  - $(val_dict[:dims])
  - If `active_mask` is not `nothing`, its size is the size of `X`. A `DimensionMismatch` is thrown otherwise.

# Returns

  - `est`: The estimator that holds the state after the last row.

# Related

  - [`partial_fit!`](@ref)
  - [`fold_spare`](@ref)
"""
function fold_rows(first_fold, est, X::MatNum, dims::Integer,
                   active_mask::Option{<:AbstractMatrix{<:Bool}})
    X, active_mask = dims_oriented(dims, X, active_mask)
    if !isnothing(active_mask)
        @argcheck(size(active_mask) == size(X),
                  DimensionMismatch("size(X) ($(size(X))) must match size(active_mask) ($(size(active_mask)))"))
    end
    msk = excluding_mask(active_mask)
    row(i) = isnothing(msk) ? nothing : view(msk, i, :)
    rows = axes(X, 1)
    if isempty(rows)
        return est
    end
    est = first_fold(est, view(X, first(rows), :); active_mask = row(first(rows)))
    for i in Iterators.drop(rows, 1)
        est = partial_fit!(est, view(X, i, :); active_mask = row(i))
    end
    return est
end
"""
    spare_state(state::AbstractPartialFitState, spare)

Returns a state equal to `state` that a fold can write, so that the fold changes no array of `state`.

This is the state arm of [`spare_states`](@ref). Three kinds of state answer in three ways.

  - A state whose fold writes into its arrays takes the arrays of `spare`, through [`spare_fields`](@ref). The states of the library do this.
  - A state whose fold writes into no array that `state` reads comes back as it is. A [`SampleBufferState`](@ref) appends its rows after the rows that `state` reads. A [`CoskewnessPartialFitState`](@ref) makes new arrays at each fold.
  - Any other state, such as the state of a caller's estimator, comes back as its `copy`.

# Arguments

  - `state`: The state that must keep its values.
  - `spare`: A Spare State: an earlier state whose arrays the function can write over, or `nothing`.

# Returns

  - `state::AbstractPartialFitState`: The state to fold.

# Related

  - [`spare_states`](@ref)
  - [`spare_fields`](@ref)
  - [`fold_member`](@ref)
  - [`AbstractPartialFitState`](@ref)
"""
function spare_state(state::AbstractPartialFitState, ::Any)
    return copy(state)
end
"""
$(DocStringExtensions.TYPEDEF)

Records that a member of a prior owns its arrays, until a later step writes over them.

A step of an [`EmpiricalPrior`](@ref) writes the new state of a member into the arrays of an earlier one. All the members that held the same arrays share one counter. [`spare_array`](@ref) raises the counter before it gives an array to the step. The newest member that took the arrays holds the number of the counter, and [`owns_arrays`](@ref) answers `false` for each earlier one. A step that throws after it took the arrays raises the counter too, because it can have written into them.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ArrayLease(count::Base.RefValue{Int} = Ref(0)) -> ArrayLease

The lease takes the number that the counter holds at the call.

# Related

  - [`owns_arrays`](@ref)
  - [`SpareArrays`](@ref)
  - [`PriorCarryState`](@ref)
"""
struct ArrayLease
    """
    Counter of the arrays. Each write over them raises it, and every lease on them shares it.
    """
    count::Base.RefValue{Int}
    """
    Number of the counter when the member took the arrays.
    """
    n::Int
    function ArrayLease(count::Base.RefValue{Int} = Ref(0))
        return new(count, count[])
    end
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Answers whether no step wrote over the arrays of a lease since the member took them.

# Related

  - [`ArrayLease`](@ref)
  - [`assert_owns_arrays`](@ref)
"""
function owns_arrays(lease::ArrayLease)::Bool
    return lease.count[] == lease.n
end
"""
$(DocStringExtensions.TYPEDEF)

Holds a Spare State, or a part of it, with the lease on its arrays.

[`fold_spare`](@ref) takes it in the place of a plain Spare State. [`spare_as`](@ref) and [`spare_field`](@ref) pass the lease down to each part, so [`spare_array`](@ref) can record that a step takes an array.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`ArrayLease`](@ref)
  - [`carry_spare`](@ref)
  - [`fold_spare`](@ref)
"""
@concrete struct SpareArrays
    """
    The earlier member, or a field of it.
    """
    x
    """
    The [`ArrayLease`](@ref) of the member.
    """
    lease
end
"""
    spare_as(::Type{T}, spare)
    spare_as(::Type{T}, spare::SpareArrays)

Answers a Spare State when it holds a value of type `T`, and `nothing` otherwise.

# Related

  - [`spare_field`](@ref)
  - [`SpareArrays`](@ref)
"""
function spare_as(::Type{T}, spare) where {T}
    return isa(spare, T) ? spare : nothing
end
function spare_as(::Type{T}, spare::SpareArrays) where {T}
    return isa(spare.x, T) ? spare : nothing
end
"""
    spare_field(::Nothing, f)
    spare_field(spare, f)
    spare_field(spare::SpareArrays, f)

Reads field `f` of a Spare State, or answers `nothing` when there is none. The field of a [`SpareArrays`](@ref) keeps its lease.

The type of that field follows from the value of `f`. The method on a [`SpareArrays`](@ref) asks the compiler to propagate a constant `f`, and so does each loop over the fields of a state. Without it, only the run knows the type of the wrapper of a field. The fold of a covariance over 50 assets then takes twice the time.

# Related

  - [`spare_as`](@ref)
  - [`spare_fields`](@ref)
  - [`spare_states`](@ref)
"""
function spare_field(::Nothing, ::Any)
    return nothing
end
function spare_field(spare, f)
    return getfield(spare, f)
end
Base.@constprop :aggressive function spare_field(spare::SpareArrays, f)
    return SpareArrays(getfield(spare.x, f), spare.lease)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Rebuilds a state from its fields, with each array written into the array that `spare` holds in the same field.

`spare` gives its arrays only when it has the type of `x`. The fields go through [`spare_value`](@ref). A steady stream makes no new accumulator. A field that `spare_value` copies with `deepcopy` or into a new buffer is new at each step. The rows of the lags in a [`HacState`](@ref) are such a field.

# Arguments

  - `x`: The state, or the component of a state, whose values the result holds.
  - `spare`: The Spare State of `x`, or any other value, which gives no array.

# Returns

  - `y`: A value of the type of `x`, equal to it, which shares no array that a fold writes with it.

# Related

  - [`spare_state`](@ref)
  - [`spare_value`](@ref)
"""
function spare_fields(x::T, spare) where {T}
    y = spare_as(T, spare)
    vals = ntuple(Val(fieldcount(T))) do i
        # The compiler then knows the type of field `i`, see `spare_field`.
        Base.@constprop :aggressive
        return spare_value(getfield(x, i), spare_field(y, i))
    end
    return (Base.typename(T).wrapper)(vals...)::T
end
"""
    spare_array(x::AbstractArray, spare)
    spare_array(x::AbstractArray, spare::SpareArrays)

Returns an array that a fold can write in place of `x`: `spare` when it fits, and a new array otherwise.

The method on a [`SpareArrays`](@ref) raises the counter of its lease when it gives the array. The member that held the array then answers `false` to [`owns_arrays`](@ref), before the first write.

`spare` fits when it has the type and the size of `x` and is not `x` itself. A step that folds no row returns the arrays that it got, so the Spare State of the next step can hold `x`. A write into `x` changes the estimator that the step must keep. The entries of the result are not the entries of `x`.

# Related

  - [`ArrayLease`](@ref)
  - [`spare_value`](@ref)
  - [`fold_spare`](@ref)
"""
function spare_array(x::AbstractArray, spare)
    return if isa(spare, typeof(x)) && spare !== x && size(spare) == size(x)
        spare
    else
        similar(x)
    end
end
function spare_array(x::AbstractArray, spare::SpareArrays)
    y = spare_array(x, spare.x)
    if y === spare.x
        spare.lease.count[] += 1
    end
    return y
end
"""
    spare_value(x::Union{Array{<:Union{Number, Tuple{Vararg{Number}}}}, BitArray}, spare)
    spare_value(x::Base.RefValue{<:Option{<:MatNum}}, spare)
    spare_value(x::AbstractPartialFitState, spare)
    spare_value(x, spare)

Returns a value equal to `x`, which a fold can write. `x` is one field of a state, or the state that an online selection rule keeps.

# Algorithm

The method that Julia selects is the algorithm.

 1. An array of numbers, or of tuples of numbers: copy `x` into the array that [`spare_array`](@ref) gives.
 2. A `Ref` that holds a matrix or `nothing`, such as the squares of [`shared_row_squares`](@ref): a new `Ref`. Its matrix is a copy of the matrix of `x`, in the array that the `Ref` of `spare` holds.
 3. A state: [`spare_state`](@ref). A component of a state, such as [`CoverageCounts`](@ref), [`HacState`](@ref), [`PortfolioBiasStore`](@ref) or [`MahalanobisBiasStore`](@ref): [`spare_fields`](@ref).
 4. The buffer of the records of [`CentringLagRecord`](@ref): a new buffer, whose records copy the counts alone.
 5. Any other value: `deepcopy`, which returns a number and `nothing` as they are.

# Related

  - [`spare_fields`](@ref)
  - [`spare_array`](@ref)
"""
function spare_value(x::Union{Array{<:Union{Number, Tuple{Vararg{Number}}}}, BitArray},
                     spare)
    return copyto!(spare_array(x, spare), x)
end
function spare_value(x::T, spare) where {T <: Base.RefValue{<:Option{<:MatNum}}}
    return T(spare_value(x[], spare_field(spare_as(T, spare), :x)))
end
function spare_value(x::AbstractPartialFitState, spare)
    return spare_state(x, spare)
end
function spare_value(x, ::Any)
    return deepcopy(x)
end
"""
    spare_states(est, spare)

Returns a moment estimator equal to `est` whose states a fold can write, so that the fold changes no array of `est`.

[`copy_states`](@ref) gives the same promise with new arrays. This walk writes over the arrays of the Spare State instead, and it does not copy a row buffer, because a fold appends to one. Its cost is the copy of the states whose fold writes in place, and a steady stream makes no new accumulator. [`spare_fields`](@ref) names what is new at each step.

The walk returns a prior as it is. The step of a prior keeps the promise by itself, see [`partial_fit!`](@ref).

# Algorithm

 1. Drop `spare` unless it has the type of `est`.
 2. Take the state of the `cache` field through [`spare_state`](@ref), and each field that holds an estimator through this function, each with its counterpart in `spare`.
 3. Return `est` when nothing changed, and rebuild it through [`rebuild_struct`](@ref) otherwise.

# Arguments

  - `est`: The estimator, or any value that a field holds.
  - `spare`: The estimator that holds the Spare State, or `nothing`.

# Returns

  - `est`: The tree, equal to `est`.

# Related

  - [`spare_state`](@ref)
  - [`copy_states`](@ref)
  - [`fold_member`](@ref)
"""
function spare_states(est::T,
                      spare) where {T <:
                                    Union{AbstractEstimator, StatsBase.CovarianceEstimator}}
    old = spare_as(T, spare)
    fns = hasfield(T, :cache) ? (:cache, estimator_fields(est)...) : estimator_fields(est)
    vals = map(fns) do f
        # The compiler then knows the type of field `f`, see `spare_field`.
        Base.@constprop :aggressive
        return spare_states(getfield(est, f), spare_field(old, f))
    end
    repl = NamedTuple{fns}(vals)
    same = all(f -> getfield(repl, f) === getfield(est, f), fns)
    return same ? est : rebuild_struct(est, repl)
end
function spare_states(state::AbstractPartialFitState, spare)
    return spare_state(state, spare)
end
function spare_states(x, ::Any)
    return x
end
"""
    fold_spare(est, spare, X; kwargs...)

Folds observations into an estimator, and writes the new state into the arrays of a Spare State.

The generic method copies the state into the spare arrays with [`spare_states`](@ref), and folds the copy with [`partial_fit!`](@ref). The sample covariance has a method that folds from the old arrays into the spare ones. Each entry is read and written once, and this fold costs no more than a fold in place.

# Arguments

  - `est`: The estimator to fold. The function changes no array that it reads.
  - `spare`: The estimator that holds the Spare State, or `nothing`.
  - `X`: The observations, a matrix of rows or one observation.
  - `kwargs...`: Additional keyword arguments, forwarded to [`partial_fit!`](@ref).

# Returns

  - `est`: The estimator with the state after the last observation, equal to the result of [`partial_fit!`](@ref) to the last bit.

# Related

  - [`fold_member`](@ref)
  - [`spare_states`](@ref)
  - [`partial_fit!`](@ref)
"""
function fold_spare(est, spare, X; kwargs...)
    return partial_fit!(spare_states(est, spare), X; kwargs...)
end
export partial_fit!, partial_fit
public merge_states, assert_mergeable_states, chan_merge
