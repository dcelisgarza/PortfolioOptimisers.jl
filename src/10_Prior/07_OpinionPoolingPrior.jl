"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for opinion pooling algorithms.

A subtype of `AbstractOpinionPoolingAlgorithm` is the rule by which an [`OpinionPoolingPrior`](@ref) pools the scenario weights of its opinions into one consensus weight vector. [`compute_pooling`](@ref) dispatches on it.

# Interfaces

To add a pooling rule, subtype `AbstractOpinionPoolingAlgorithm` and implement the following method:

## Required method name

  - `compute_pooling(alg::AbstractOpinionPoolingAlgorithm, ow::VecNum, pw::MatNum) -> StatsBase.AnalyticWeights`: Aggregate the columns of `pw` into one consensus scenario-weight vector.

### Arguments

  - `alg`: The concrete subtype instance.
  - `ow`: ``K \\times 1`` vector of opinion probabilities, summing to 1.
  - `pw`: ``T \\times K`` matrix whose column `k` holds expert `k`'s scenario weights.

### Returns

  - `w::StatsBase.AnalyticWeights`: ``T \\times 1`` consensus scenario weights, summing to 1. The type of the weights sets the bias correction of the covariance of the refit, see [`ScenarioProbabilities`](@ref).

### Examples

```jldoctest
julia> struct MedianOpinionPooling <: PortfolioOptimisers.AbstractOpinionPoolingAlgorithm end

julia> function PortfolioOptimisers.compute_pooling(::MedianOpinionPooling, ow, pw)
           w = vec(mapslices(PortfolioOptimisers.Statistics.median, pw; dims = 2))
           return PortfolioOptimisers.StatsBase.aweights(w / sum(w))
       end

julia> PortfolioOptimisers.compute_pooling(MedianOpinionPooling(), [0.5, 0.5],
                                           [0.5 0.25; 0.25 0.25; 0.25 0.5])
3-element AnalyticWeights{Float64, Float64, Vector{Float64}}:
 0.375
 0.25
 0.375
```

# Related

  - [`LinearOpinionPooling`](@ref)
  - [`LogarithmicOpinionPooling`](@ref)
  - [`OpinionPoolingPrior`](@ref)
  - [`compute_pooling`](@ref)

# References

  - $(ref_dict[:dietrichlist2017]) Section 2. $(ref_dict[:no_original_source])
  - $(ref_dict[:dietrichlist2016]) Section 6. $(ref_dict[:no_original_source])
  - $(ref_dict[:martinisprenger2017]) Section 3, Theorem 2.
"""
abstract type AbstractOpinionPoolingAlgorithm <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Pools the opinions as a weighted arithmetic mean of their scenario weights.

The consensus weight of a scenario is the opinion-weighted average of the weights that the experts give it. So the pool keeps every scenario to which one expert gives a positive weight. The rule suits opinions that are independent and additive.

# Mathematical definition

```math
\\begin{align}
p_t^{*} &= \\sum_{k=1}^{K} \\alpha_k\\, p_{tk}\\,.
\\end{align}
```

Where:

  - ``p_t^{*}``: Pooled weight of scenario ``t``.
  - ``\\alpha_k``: Opinion probability of expert ``k``.
  - ``p_{tk}``: Scenario weight for scenario ``t`` from expert ``k``.
  - ``K``: Number of opinions.

A sum of non-negative terms is zero only when every term is zero. So ``p_t^{*} = 0`` only when **every** opinion of positive probability gives scenario ``t`` a zero weight. The pool is a mixture of the opinions, and the entropy is concave, so the entropy of the pool is at least the opinion-weighted mean of the entropies of the opinions. It can be less than the entropy of the most dispersed opinion.

# Related

  - [`AbstractOpinionPoolingAlgorithm`](@ref)
  - [`LogarithmicOpinionPooling`](@ref): the sibling rule, under which one opinion that gives a scenario a zero weight sets its pooled weight to zero.
  - [`OpinionPoolingPrior`](@ref)
  - [`compute_pooling`](@ref)

# References

  - $(ref_dict[:dietrichlist2017]) Section 2. $(ref_dict[:no_original_source])
"""
struct LinearOpinionPooling <: AbstractOpinionPoolingAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Pools the opinions as a weighted geometric mean of their scenario weights, renormalised.

The result is the distribution ``\\boldsymbol{q}`` that minimises ``\\sum_{k} \\alpha_k \\mathrm{KL}(\\boldsymbol{q} \\,\\|\\, \\boldsymbol{p}_k)``, the opinion-weighted Kullback-Leibler divergence from the pool to each opinion. The first-order condition of that problem gives the formula below. One opinion that gives a scenario a small weight makes the pooled weight of that scenario small, whatever weight the other opinions give it.

# Mathematical definition

```math
\\begin{align}
p_t^{*} &= \\frac{\\exp\\!\\left(\\sum_{k=1}^{K} \\alpha_k \\log p_{tk}\\right)}{\\sum_{s=1}^{T} \\exp\\!\\left(\\sum_{k=1}^{K} \\alpha_k \\log p_{sk}\\right)}\\,.
\\end{align}
```

Where:

  - ``p_t^{*}``: Pooled weight of scenario ``t``.
  - ``\\alpha_k``: Opinion probability of expert ``k``.
  - ``p_{tk}``: Scenario weight for scenario ``t`` from expert ``k``.
  - ``K``: Number of opinions.
  - $(math_dict[:T])

One ``\\log 0`` makes the exponent ``-\\infty``. So ``p_t^{*} = 0`` when **one** opinion of positive probability gives scenario ``t`` a zero weight. The product ``\\alpha_k \\log p_{tk}`` is zero when ``\\alpha_k = 0``, for a zero ``p_{tk}`` too, so an opinion of zero probability does not change the pool. The source defines the pool only for opinions that give every scenario a positive weight. The library also accepts a zero weight, with the result above.

# Related

  - [`AbstractOpinionPoolingAlgorithm`](@ref)
  - [`LinearOpinionPooling`](@ref): the sibling rule, under which the pooled weight of a scenario is zero only when every opinion gives it a zero weight.
  - [`OpinionPoolingPrior`](@ref)
  - [`compute_pooling`](@ref): its `# Validation` section states the case where the opinions share no scenario.

# References

  - $(ref_dict[:dietrichlist2016]) Section 6. $(ref_dict[:no_original_source])
  - $(ref_dict[:good1952])
"""
struct LogarithmicOpinionPooling <: AbstractOpinionPoolingAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Opinion pooling prior estimator for asset returns.

`OpinionPoolingPrior` is a low order prior estimator. Each estimator in `pes` is one opinion, and each opinion gives a vector of observation weights. The estimator pools these vectors into one consensus vector under `pool`, and fits `pe` under it.

The opinions contribute **observation weights** alone. Every moment of the result comes from the refit of `pe` under the pooled weights. So `pes` holds entropy pooling estimators, because their results carry a `w`. A `w` of `nothing` gives every opinion the probability `1/length(pes)`. A `pen` of `nothing` pools the opinion probabilities as given, and [`robust_probabilities`](@ref) does not penalise them.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    OpinionPoolingPrior(;
        pes::VecEP,
        data_pe::Option{<:AbstractLowOrderPriorEstimator_Asset_Factor_AssetFactor} = nothing,
        pe::AbstractLowOrderPriorEstimator_Asset_Factor_AssetFactor = EmpiricalPrior(),
        pen::Option{<:Number} = nothing,
        w::Option{<:VecNum} = nothing,
        pool::AbstractOpinionPoolingAlgorithm = LinearOpinionPooling(),
        ex::FLoops.Transducers.Executor = FLoops.Transducers.ThreadedEx(),
        cache::Option{<:AbstractPartialFitState} = nothing,
        x_src::Option{<:AbstractReturnsSource} = nothing
    ) -> OpinionPoolingPrior

Keywords correspond to the struct's fields. All arguments are validated for type and value consistency.

## Validation

  - `pes` must be a non-empty vector of prior estimators.
  - If `w` is not `nothing`, `!isempty(w)`, `length(w) == length(pes)`, `all(x -> 0 <= x <= 1, w)`, and `sum(w) <= 1` up to the rounding of the sum, [`budget_rounding`](@ref).
  - The last is an inequality on purpose. When `sum(w)` is below one by more than that rounding, [`prior`](@ref) gives the remaining weight to a uniform prior over the observations. That prior is one more opinion. It takes a column of `pw`, and the pool penalises and pools it with the other opinions.
  - If `pen` is not `nothing`, `pen > 0` and `isfinite(pen)`. The bound is strict, so `pen = 0` raises an error. Set `pen = nothing` for no penalty.
  - `x_src` is `nothing`, `DataSource()` or `ExcessSource()`, see [`assert_returns_source`](@ref).
  - The `x_src` of `pes`, `data_pe`, `pe` is `nothing`, because the prior picks the returns that it reads, see [`assert_inner_reader`](@ref).

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `pes`: Recursively updated through [`factory`](@ref).
  - `data_pe`: Recursively updated through [`factory`](@ref).
  - `pe`: Recursively updated through [`factory`](@ref).
  - `cache`: Carried unchanged through [`factory`](@ref).

## View parameters

[`port_opt_view`](@ref) takes the view of these `@vprop` fields at the selected indices:

  - `pes`: Recursively viewed through [`port_opt_view`](@ref).
  - `data_pe`: Recursively viewed through [`port_opt_view`](@ref).
  - `pe`: Recursively viewed through [`port_opt_view`](@ref).
  - `cache`: Sliced to the selected assets through [`port_opt_view`](@ref).

# Examples

```jldoctest
julia> sets = UniverseSets(; xkey = "nx", dict = Dict("nx" => ["A", "B", "C"]));

julia> OpinionPoolingPrior(;
                           pes = [EntropyPoolingPrior(; sets = sets,
                                                      mu_views = LinearConstraintEstimator(;
                                                                                           val = ["A == 0.03",
                                                                                                  "B + C == 0.04"])),
                                  EntropyPoolingPrior(; sets = sets,
                                                      mu_views = LinearConstraintEstimator(;
                                                                                           val = ["A == 0.05",
                                                                                                  "B + C >= 0.06"]))])
OpinionPoolingPrior
      pes ┼ 2-element Vector{EntropyPoolingPrior}
          │ EntropyPoolingPrior ⋯
          │ EntropyPoolingPrior ⋯
  data_pe ┼ nothing
       pe ┼ EmpiricalPrior
          │           ce ┼ PortfolioOptimisersCovariance
          │              │   ce ┼ Covariance
          │              │      │          me ┼ SimpleExpectedReturns
          │              │      │             │   w ┴ nothing
          │              │      │          ce ┼ GeneralCovariance
          │              │      │             │   ce ┼ StatsBase.SimpleCovariance: StatsBase.SimpleCovariance(true)
          │              │      │             │    w ┴ nothing
          │              │      │   deviation ┼ FullDeviation()
          │              │      │           w ┴ nothing
          │              │   mp ┼ MatrixProcessing
          │              │      │      pdm ┼ PositiveDefinite
          │              │      │          │      alg ┼ UnionAll: NearestCorrelationMatrix.Newton
          │              │      │          │   kwargs ┴ @NamedTuple{}: NamedTuple()
          │              │      │       dn ┼ nothing
          │              │      │       dt ┼ nothing
          │              │      │   custom ┼ nothing
          │              │      │    order ┴ NTuple{4, Symbol}: (:pdm, :dn, :dt, :custom)
          │           me ┼ SimpleExpectedReturns
          │              │   w ┴ nothing
          │      horizon ┼ nothing
          │   fill_limit ┼ nothing
          │        x_src ┴ nothing
      pen ┼ nothing
        w ┼ nothing
     pool ┼ LinearOpinionPooling()
       ex ┼ Transducers.ThreadedEx{@NamedTuple{}}: Transducers.ThreadedEx()
    x_src ┴ nothing
```

## The incremental fit

This prior has no exact incremental recursion, so it takes the online step by **refitting from a sample buffer**: [`Online`](@ref) seeds `cache`, [`partial_fit!`](@ref) appends each observation to it verbatim, and the one-argument [`prior`](@ref) runs this estimator's own batch verb over the rows the buffer kept. The answer is therefore exactly a batch fit over those rows, and a `max_history` on the wrapper windows the whole fit.

`cache` travels the three propagation channels as every partial-fit state does: [`factory`](@ref) carries it unchanged, [`port_opt_view`](@ref) slices it to the selected assets, and [`obs_weights_view`](@ref) drops it, because no slice of a state exists on the observation axis. It is not rendered, because a running buffer is not the configuration a reader looks the type up for.

# Related

  - [`AbstractOpinionPoolingAlgorithm`](@ref)
  - [`LinearOpinionPooling`](@ref)
  - [`LogarithmicOpinionPooling`](@ref)
  - [`prior`](@ref)
  - [`robust_probabilities`](@ref)
  - [`compute_pooling`](@ref)
  - [`factory`](@ref)
  - [`port_opt_view`](@ref)
  - [`obs_weights_view`](@ref)

# References

  - $(ref_dict[:dietrichlist2017]) Section 2. $(ref_dict[:no_original_source])
  - $(ref_dict[:dietrichlist2016]) Section 6. $(ref_dict[:no_original_source])
  - $(ref_dict[:martinisprenger2017]) Section 3, Theorem 2.
"""
@propagatable @concrete struct OpinionPoolingPrior <:
                               AbstractLowOrderPriorEstimator_AssetFactor
    """
    $(field_dict[:pes])
    """
    @fprop @vprop pes
    """
    $(field_dict[:pe1])
    """
    @fprop @vprop data_pe
    """
    $(field_dict[:pe2])
    """
    @fprop @vprop pe
    """
    $(field_dict[:p_pool])
    """
    pen
    """
    $(field_dict[:op_w_pe])
    """
    w
    """
    $(field_dict[:opalg])
    """
    pool
    """
    $(field_dict[:ex])
    """
    ex
    """
    $(field_dict[:pfcache])
    """
    @fprop @vprop cache
    """
    $(field_dict[:x_src_pe])
    """
    x_src
    function OpinionPoolingPrior(pes::VecEP,
                                 data_pe::Option{<:AbstractLowOrderPriorEstimator_Asset_Factor_AssetFactor},
                                 pe::AbstractLowOrderPriorEstimator_Asset_Factor_AssetFactor,
                                 pen::Option{<:Number}, w::Option{<:VecNum},
                                 pool::AbstractOpinionPoolingAlgorithm,
                                 ex::FLoops.Transducers.Executor,
                                 cache::Option{<:AbstractPartialFitState},
                                 x_src::Option{<:AbstractReturnsSource})
        assert_returns_source(x_src, DATA_RETURNS_SOURCES, :OpinionPoolingPrior)
        for pen in pes
            assert_inner_reader(pen, :pes, :OpinionPoolingPrior)
        end
        assert_inner_reader(data_pe, :data_pe, :OpinionPoolingPrior)
        assert_inner_reader(pe, :pe, :OpinionPoolingPrior)
        @argcheck(!isempty(pes), IsEmptyError("pes cannot be empty"))
        if !isnothing(pen)
            @argcheck(isfinite(pen) && pen > zero(pen),
                      DomainError(pen,
                                  "`OpinionPoolingPrior.pen` is $pen, and the penalty of robust pooling is above zero and finite. State `pen = nothing` for no penalty."))
        end
        if !isnothing(w)
            @argcheck(!isempty(w), IsEmptyError("w cannot be empty"))
            @argcheck(length(w) == length(pes),
                      DimensionMismatch("length(w) ($(length(w))) must match length(pes) ($(length(pes)))"))
            @argcheck(all(x -> zero(x) <= x <= one(x), w),
                      DomainError(w, "every entry of w must be in [0, 1]"))
            s = sum(w)
            @argcheck(s <= one(s) + budget_rounding(typeof(s), length(w)),
                      DomainError(s,
                                  "`OpinionPoolingPrior.w` sums to $s, and the weights of the pooled priors leave the remainder to the uniform prior, so they sum to at most one. State weights with `sum(w) <= 1`."))
        end
        return new{typeof(pes), typeof(data_pe), typeof(pe), typeof(pen), typeof(w),
                   typeof(pool), typeof(ex), typeof(cache), typeof(x_src)}(pes, data_pe, pe,
                                                                           pen, w, pool, ex,
                                                                           cache, x_src)
    end
end
function OpinionPoolingPrior(; pes::VecEP,
                             data_pe::Option{<:AbstractLowOrderPriorEstimator_Asset_Factor_AssetFactor} = nothing,
                             pe::AbstractLowOrderPriorEstimator_Asset_Factor_AssetFactor = EmpiricalPrior(),
                             pen::Option{<:Number} = nothing, w::Option{<:VecNum} = nothing,
                             pool::AbstractOpinionPoolingAlgorithm = LinearOpinionPooling(),
                             ex::FLoops.Transducers.Executor = FLoops.Transducers.ThreadedEx(),
                             cache::Option{<:AbstractPartialFitState} = nothing,
                             x_src::Option{<:AbstractReturnsSource} = nothing)::OpinionPoolingPrior
    return OpinionPoolingPrior(pes, data_pe, pe, pen, w, pool, ex, cache, x_src)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Renders every field of a [`OpinionPoolingPrior`](@ref) except `cache`.

The state a `cache` holds is the running detail of an incremental fit, not the configuration a reader looks the type up for, and it prints under the estimator at every site that renders one. Set `set_show_nothing_fields!(:OpinionPoolingPrior, true)` to render it.

# Arguments

  - `::OpinionPoolingPrior`: Prior estimator, read for its type alone.

# Returns

  - `fields::Tuple`: The field names to render, which is `(:pes, :data_pe, :pe, :pen, :w, :pool, :ex, :x_src)`.

# Related

  - [`OpinionPoolingPrior`](@ref)
  - [`show_fields`](@ref)
  - [`set_show_nothing_fields!`](@ref)
"""
show_fields(::OpinionPoolingPrior) = (:pes, :data_pe, :pe, :pen, :w, :pool, :ex, :x_src)
"""
    robust_probabilities(ow::VecNum, args...)
    robust_probabilities(ow::VecNum, pw::MatNum, p::Number)

Penalise each opinion probability by the divergence of its opinion from the consensus.

The three-argument method multiplies the probability of each opinion by ``\\exp(-\\rho D_k)``, where ``D_k`` is the Kullback-Leibler divergence of the opinion from the linear pool, and renormalises. An opinion far from the consensus loses probability. When `p` is `nothing`, the `args...` method returns `ow` as it is.

# Mathematical definition

```math
\\begin{align}
D_k &= \\sum_{t=1}^{T} p_{tk} \\log\\!\\frac{p_{tk}}{c_t}\\,, \\quad c_t = \\sum_{k=1}^{K} \\alpha_k p_{tk}\\,, \\\\
\\tilde{\\alpha}_k &= \\frac{\\alpha_k \\exp(-\\rho D_k)}{\\sum_{j=1}^{K} \\alpha_j \\exp(-\\rho D_j)}\\,.
\\end{align}
```

Where:

  - ``\\alpha_k``: Opinion probability of expert ``k``, the input `ow`.
  - ``p_{tk}``: Scenario weight for scenario ``t`` from expert ``k``, column ``k`` of `pw`.
  - ``c_t``: Consensus scenario weight.
  - ``D_k``: Kullback-Leibler divergence from expert ``k`` to the consensus.
  - ``\\rho``: Penalty parameter, the argument `p`.
  - $(math_dict[:T])

The consensus ``\\boldsymbol{c}`` is always the **linear** pool, whatever [`AbstractOpinionPoolingAlgorithm`](@ref) the caller selected. The divergence has a direction. It is ``D_k = \\mathrm{KL}(\\boldsymbol{p}_k \\,\\|\\, \\boldsymbol{c})``, from each opinion to the consensus. The `kld` field of the result of [`prior`](@ref) has the other direction, from the consensus to each opinion, so the two vectors hold different numbers.

An opinion whose probability ``\\alpha_k`` is zero keeps the probability zero, also when it gives a positive weight to a scenario that the consensus gives none.

``\\exp(-\\rho D_k)`` decreases in ``D_k``, so a larger ``\\rho`` moves the mass to the opinions nearest the consensus. As ``\\rho`` increases without bound, all the mass goes to the opinion of smallest divergence.

# Algorithm

The steps below are those of the three-argument method. The `args...` method takes no step and returns `ow`.

 1. Pool the opinions linearly into the consensus `c`.
 2. Compute `kldivs`, the Kullback-Leibler divergence of each column of `pw` from `c`.
 3. Compute the logarithm of each penalised probability, `log(ow) - p * kldivs`, into a **new** vector `lw`.
 4. Subtract `LogExpFunctions.logsumexp(lw)` from `lw`, and return the exponential of the difference. A large `p` underflows `exp(-p * kldivs)` for every opinion, and the logarithms keep the ratios of the opinions.

# Arguments

  - `ow`: Opinion probabilities, one entry per opinion.
  - `pw`: Scenario weights of the opinions, `observations × opinions`, one column per opinion.
  - `p`: Penalty, above zero and finite.

# Returns

  - `ow::VecNum`: The opinion probabilities to pool with, summing to 1. The three-argument method returns a **new** vector, and the `args...` method returns the argument itself. Neither method writes to the argument, because it can be the estimator's own `w` field, or the immutable `range` that [`opinion_pooling_weights`](@ref) makes when `w` is `nothing`.

# Related

  - [`OpinionPoolingPrior`](@ref): the estimator that calls this function, through [`opinion_pooling_weights`](@ref).
  - [`compute_pooling`](@ref)
"""
function robust_probabilities(ow::VecNum, args...)
    return ow
end
function robust_probabilities(ow::VecNum, pw::MatNum, p::Number)
    c = pw * ow
    kldivs = [StatsBase.kldivergence(view(pw, :, i), c) for i in axes(pw, 2)]
    # Build a new vector rather than writing into `ow`. `ow` is the caller's, and when the
    # opinion weights already sum to one it *is* `pe.w`, the estimator's own stored field: an
    # in-place `.*=` there left the estimator holding penalised weights that no longer sum to
    # one, so a second `prior` call pooled a uniform-prior remainder nobody asked for. The
    # uniform-weight branch of `prior` also hands in an immutable `range`, which `.*=` cannot
    # write to at all.
    #
    # The normalisation is in log space. A large `p` underflows `exp(-p * kldivs)` for every
    # opinion, and the quotient by the sum is then `0 / 0`.
    lw = log.(ow) .- p .* kldivs
    return exp.(lw .- LogExpFunctions.logsumexp(lw))
end
"""
    compute_pooling(::LinearOpinionPooling, ow::VecNum, pw::MatNum)
    compute_pooling(::LogarithmicOpinionPooling, ow::VecNum, pw::MatNum)

Pool the scenario weights of several opinions into one consensus weight vector.

Each column of `pw` holds the scenario weights of one opinion, and `ow` holds the probability of each opinion. The type of the first argument selects the pooling rule.

# Mathematical definition

Let ``\\boldsymbol{\\alpha}`` be the opinion probabilities and ``\\mathbf{P}`` the ``T \\times K`` matrix of scenario weights for ``K`` experts.

Linear (weighted arithmetic mean):

```math
\\begin{align}
\\boldsymbol{p}^* &= \\mathbf{P} \\boldsymbol{\\alpha}\\,.
\\end{align}
```

Logarithmic (weighted geometric mean, normalised):

```math
\\begin{align}
p_t^* &= \\frac{\\exp\\!\\left(\\sum_{k=1}^{K} \\alpha_k \\log p_{tk}\\right)}{\\sum_{s=1}^{T} \\exp\\!\\left(\\sum_{k=1}^{K} \\alpha_k \\log p_{sk}\\right)}\\,.
\\end{align}
```

Where:

  - ``\\boldsymbol{p}^*``: ``T \\times 1`` pooled posterior weight vector.
  - ``\\mathbf{P}``: ``T \\times K`` matrix of scenario weights for ``K`` experts.
  - ``\\boldsymbol{\\alpha}``: ``K \\times 1`` opinion probability vector, summing to 1.
  - ``p_{tk}``: Scenario weight for scenario ``t`` from expert ``k``.
  - $(math_dict[:T])

# Algorithm

Under [`LinearOpinionPooling`](@ref):

 1. Multiply `pw` by `ow` to get the consensus weights `w`.

Under [`LogarithmicOpinionPooling`](@ref):

 1. Sum `LogExpFunctions.xlogy.(transpose(ow), pw)` over the opinions to get the exponent vector `u`. A term is zero for an opinion probability of zero, for a zero scenario weight too.
 2. Compute `lse = LogExpFunctions.logsumexp(u)`. The function subtracts the maximum of `u` before it exponentiates, so a very negative exponent does not underflow to a vector of zeros.
 3. Exponentiate `u .- lse` to get the consensus weights `w`.

# Arguments

  - `alg`: Opinion pooling algorithm, [`LinearOpinionPooling`](@ref) or [`LogarithmicOpinionPooling`](@ref).
  - `ow`: Opinion probabilities, one entry per opinion.
  - `pw`: Scenario weights of the opinions, `observations × opinions`, one column per opinion.

# Validation

  - Under [`LogarithmicOpinionPooling`](@ref), at least one scenario has a positive weight under every opinion of positive probability. Otherwise every entry of `u` is `-Inf`, no pool exists, and the call raises an `ArgumentError`.
  - `StatsBase.aweights` checks that the result holds no `Inf` and no `NaN`.

# Returns

  - `w::StatsBase.AnalyticWeights`: Consensus scenario weights. The logarithmic rule renormalises them to sum to 1, and the linear rule gives a sum of 1 when `ow` and every column of `pw` sum to 1. Their bias correction is the one of reliability weights, see [`ScenarioProbabilities`](@ref).

# Related

  - [`OpinionPoolingPrior`](@ref): the estimator that calls this function, through [`opinion_pooling_weights`](@ref).
  - [`LinearOpinionPooling`](@ref)
  - [`LogarithmicOpinionPooling`](@ref)
"""
function compute_pooling(::LinearOpinionPooling, ow::VecNum, pw::MatNum)
    return StatsBase.aweights(pw * ow)
end
function compute_pooling(::LogarithmicOpinionPooling, ow::VecNum, pw::MatNum)
    # `0 * log(0)` is `NaN`, and `xlogy` gives its limit `0`, so an opinion of zero
    # probability does not change the pool.
    u = vec(sum(LogExpFunctions.xlogy.(transpose(ow), pw); dims = 2))
    @argcheck(any(isfinite, u),
              ArgumentError("The logarithmic pool gives a scenario a positive weight only when every opinion of positive probability does, and none of the $(length(u)) scenarios has one under all of them. Pool with `LinearOpinionPooling()`, or give the opinions prior probabilities that share a scenario."))
    lse = LogExpFunctions.logsumexp(u)
    return StatsBase.aweights(exp.(u .- lse))
end
"""
    prior(pe::OpinionPoolingPrior, X::MatNum, F::Option{<:MatNum} = nothing,
          pnl::Option{<:AssetPanel} = nothing;
          dims::Int = 1, strict::Bool = false, cache_reg::Bool = false, kwargs...)

Compute opinion pooling prior moments for asset returns.

`prior` fits every opinion of `pe.pes`, pools their observation weights into one consensus vector, and fits `pe.pe` under that vector.

`prior` changes no field of `pe`, so two calls on one estimator give the same answer. Every moment of the result comes from `pe.pe`. The opinions contribute observation weights alone.

# Algorithm

 1. Orient `X` and `F` by `dims`. Orient the keywords with [`dims_oriented_keywords`](@ref).
 2. When `pe.data_pe` is not `nothing`, take the returns of that estimator's prior as `X`. When they hold fewer rows, cut `F`, the panel and the keywords to the same observations. [`pool_sample`](@ref) does both.
 3. Pool the opinions of `pe.pes` over `X` with [`opinion_pooling_weights`](@ref), which returns the consensus weights `w`, the penalised opinion probabilities `ow` and the weights `pw` of each opinion.
 4. Refit `pe.pe` under `w` through [`factory`](@ref). The moments of the result come from this refit. Check that the refit answered on the observation axis of the pool, see `# Validation`.
 5. Compute `ens` as `exp` of the entropy of `w`, and `kld` as the divergence from `w` to each column of `pw`.
 6. When `cache_reg` is `true`, store `pc = (; X, w, pe)`. `X` holds the rows that the opinions read, or `nothing` when they read the `X` argument. `pe` holds the cache of the result of `pe.pe`. When `cache_reg` is `false`, `pc` is `nothing`.

The fit of `pe.pe` receives `cache_reg` too, so a prior there stores its own cache. The refit of an entropy pooling prior around the pool reads both caches, and runs no opinion and no `pe.data_pe`.

# Arguments

  - `pe`: Opinion pooling prior estimator.
  - `X`: Asset returns matrix, `observations × assets`.
  - `F`: Optional factor returns matrix.
  - $(arg_dict[:pnl_prior]) It goes to `pe.data_pe`, to every opinion in `pe.pes`, and to the refit `pe.pe`.
  - $(arg_dict[:dims])
  - `strict`: Passed to `pe.data_pe`, to every opinion and to `pe.pe`. If `true`, an opinion with a view that names an asset that its `sets` does not hold raises an error. If `false`, the opinion drops that view with a warning. Default is `false`.
  - $(arg_dict[:cache_reg])
  - `kwargs...`: More keyword arguments, passed to `pe.data_pe`, to every opinion and to `pe.pe`.

# Validation

  - `dims in (1, 2)`.
  - Every opinion answers on the observation axis of the pool. That axis is the rows of the result of `pe.data_pe` when `pe.data_pe` is set, and `X` when it is `nothing`. An opinion whose own wrapped estimator drops rows answers on a shorter axis, so its probabilities are over other scenarios. [`opinion_pooling_weights`](@ref) then raises a `DimensionMismatch`. The message names the opinion, both counts and the fix, which is to move the estimator that drops rows into `data_pe`.
  - The refit `pe.pe` answers on the observation axis of the pool too, because the pooled weights are over that axis. A `pe` that drops rows, such as one that holds a Scenario Cap, answers on a shorter axis. `prior` then raises a `DimensionMismatch` that names `pe`, both counts and the same fix.

# Returns

  - `pr::LowOrderPrior`: The moments of the refit `pe.pe`, with the consensus weights `w`, their diagnostics `ens`, `kld` and `ow`, and the cache `pc`.
  - `pr.ens`: `exp` of the entropy of the consensus weights. It is 1 when all the mass is on one observation, and `T` when the weights are uniform.
  - `pr.kld[i]`: ``\\mathrm{KL}(\\boldsymbol{w} \\,\\|\\, \\boldsymbol{p}_i)``, from the **consensus to** opinion `i`. [`robust_probabilities`](@ref) reads the divergence in the other direction, so the two vectors are different numbers.
  - `pr.ow`: The penalised opinion probabilities, one entry per column of `pw`. It is one entry longer than `pe.w` when the uniform-prior remainder took a column.

# Related

  - [`OpinionPoolingPrior`](@ref)
  - [`LinearOpinionPooling`](@ref)
  - [`LogarithmicOpinionPooling`](@ref)
  - [`robust_probabilities`](@ref)
  - [`compute_pooling`](@ref)
  - [`LowOrderPrior`](@ref)
"""
function prior(pe::OpinionPoolingPrior, X::MatNum, F::Option{<:MatNum} = nothing,
               pnl::Option{<:AssetPanel} = nothing; dims::Int = 1, strict::Bool = false,
               cache_reg::Bool = false, kwargs...)
    X, F = dims_oriented(dims, X, F)
    kwargs = dims_oriented_keywords(dims; kwargs...)
    X1 = if isnothing(pe.data_pe)
        nothing
    else
        prior(pe.data_pe, X, F, pnl; strict = strict, kwargs...).X
    end
    X, F, pnl, kwargs = pool_sample(X1, X, F, pnl; kwargs...)
    w, ow, pw = opinion_pooling_weights(pe, X, F, pnl; strict = strict, kwargs...)
    pe2 = factory(pe.pe, w)
    # The factor block is the refit prior's, forwarded whole rather than stamped with the
    # pooled weights — see the note at the same step in `03_EntropyPoolingPrior_c.jl`.
    pr2 = prior(pe2, X, F, pnl; strict = strict, kwargs..., cache_reg = cache_reg)
    # The refit of an entropy pooling prior around the pool reads the rows of the opinions
    # and the pooled weights from the cache, so no opinion runs again (#1751). The cache of
    # `pe2` rides inside it, because a `pe2` that is a pool reads its own pooled weights.
    pc = ifelse(cache_reg, (; X = X1, w = w, pe = opinion_pooling_cache(pr2)), nothing)
    # The pooled weights are over the pool's own observation axis, so the refit must answer
    # on it, as every opinion must. A `pe2` that drops rows, such as one that holds a
    # Scenario Cap, answers on a shorter axis, and the weights then name no row of its
    # result. See ADR 0116.
    @argcheck(size(pr2.X, 1) == length(w),
              DimensionMismatch("`pe`, a $(nameof(typeof(pe.pe))), answered on $(size(pr2.X, 1)) observations and the pool has $(length(w)). The pool refits `pe` under the pooled weights of its observations, so `pe` must answer on the pool's axis. Move the estimator that drops rows, such as a Scenario Cap, into `data_pe`, where it makes the scenario set for every opinion and for `pe`."))
    # The refit reads the pooled weights through its estimators, so its `eoc` is the count
    # of the moments under `w`.
    (; X, o_X, mu, sigma, chol, eoc, rr, f_pr, ss_gaps) = pr2
    ens = exp(StatsBase.entropy(w))
    kld = [StatsBase.kldivergence(w, view(pw, :, i)) for i in axes(pw, 2)]
    return LowOrderPrior(; X = X, o_X = o_X, mu = mu, sigma = sigma, chol = chol, w = w,
                         ens = ens, eoc = eoc, kld = kld, ow = ow, rr = rr, f_pr = f_pr,
                         ss_gaps = ss_gaps, pc = pc)
end
"""
    pool_sample(X1::Nothing, X::MatNum, F::Option{<:MatNum},
                pnl::Option{<:AssetPanel}; kwargs...)
    pool_sample(X1::MatNum, X::MatNum, F::Option{<:MatNum},
                pnl::Option{<:AssetPanel}; kwargs...)

Return the sample of an opinion pool: the returns that its opinions read, and everything that comes with them on the same observations.

The returns of `pe.data_pe` take the place of the returns of the caller. A prior that drops observations keeps the last ones. A Scenario Cap does so, and a [`CrossSectionalFactorPrior`](@ref) drops the first rows, over which its Descriptors warm up. The factor returns, the Asset Panel and the keywords with one row for each observation must then drop the same observations. Otherwise an opinion pairs a row of the returns with the mask or the factor return of another observation.

# Algorithm

 1. When `X1` is `nothing`, the pool has no `data_pe`. Return `X`, `F`, `pnl` and the keywords with no change.
 2. Otherwise take `t = size(X, 1)` and `s = size(X1, 1)`. When `s >= t`, `data_pe` dropped no observation. Return `X1` with `F`, `pnl` and the keywords with no change.
 3. Otherwise check the rows of the keywords with [`assert_keyword_rows`](@ref), and take the rows `(t - s + 1):t`. Return `X1`, the view of `F` over them, the cut of `pnl` from [`windowed_panel`](@ref) and the cut of the keywords from [`windowed_keywords`](@ref).

# Arguments

  - `X1`: The returns of the prior of `pe.data_pe`, or `nothing` when the pool has none.
  - `X`: The returns that the caller passed, `observations × assets`.
  - `F`: Optional factor returns matrix.
  - $(arg_dict[:pnl_prior])
  - `kwargs...`: The keywords of the call, with the observations on the rows.

# Validation

  - Each condition that [`assert_keyword_rows`](@ref) and [`assert_panel_rows`](@ref) refuse, when `X1` holds fewer rows than `X`.

# Returns

  - `(X, F, pnl, kwargs)::Tuple`: The returns, the factor returns, the panel and the keywords as a `NamedTuple`, over the observations of the pool.

# Related

  - [`OpinionPoolingPrior`](@ref)
  - [`opinion_pooling_weights`](@ref)
  - [`opinion_pooling_scenarios`](@ref)
  - [`scenario_rows`](@ref)
  - [`scenario_keywords`](@ref)
"""
function pool_sample(::Nothing, X::MatNum, F::Option{<:MatNum}, pnl::Option{<:AssetPanel};
                     kwargs...)
    return X, F, pnl, values(kwargs)
end
function pool_sample(X1::MatNum, X::MatNum, F::Option{<:MatNum}, pnl::Option{<:AssetPanel};
                     kwargs...)
    t = size(X, 1)
    s = size(X1, 1)
    if s >= t
        return X1, F, pnl, values(kwargs)
    end
    assert_keyword_rows(X, 1; kwargs...)
    win = (t - s + 1):t
    return X1, windowed_rows(F, win, 1), windowed_panel(pnl, win, X, 1),
           windowed_keywords(win, 1; kwargs...)
end
"""
    opinion_pooling_cache(pr::Option{<:AbstractPriorResult})
    opinion_pooling_cache(pr::LowOrderPrior)
    opinion_pooling_cache(res::Option{<:AbstractPriorResult}, pc::Option{<:NamedTuple})
    opinion_pooling_cache(res::LowOrderPrior, pc::Option{<:NamedTuple})

Read the cache of the opinion pool that answered `pr`, or write a cache onto a result.

A fit of an [`OpinionPoolingPrior`](@ref) with `cache_reg = true` stores the rows that its opinions read, its pooled weights and the cache of its `pe` in `pr.pc`. Its refits through [`scenario_prior`](@ref) and [`scenario_factory`](@ref) read them with the one-argument methods, so they run no opinion and no `data_pe`. A result with no cache gives `nothing`, and the refit then pools the opinions again.

The two-argument methods write a cache onto a result that can carry one. Only a [`LowOrderPrior`](@ref) has a field `pc`, so every other result gives `res` unchanged. A [`LowOrderPrior`](@ref) takes `pc` as it is, so `nothing` clears its cache. The refit writes the cache twice, and only when the result of the fit holds the cache of the pool:

  - The result of a pool carries the fields of the result of `pe`, and its own cache in `pc`. The refit of `pe` reads its cache from that result. A `pe` that is a pool, or an entropy pooling prior over one, would then read the pooled weights of the outer pool as its own. So the cache of the pool keeps the cache of `pe` in `pc.pe`, and the refit writes `pc.pe` onto the result before the refit of `pe`. A `pe` that stored no cache gets a result with no cache, and then pools its own opinions again.
  - The refit returns the result of `pe`, which carries no cache of the pool. The refit writes the cache of the pool onto it, so an entropy pooling prior around a nested one reads it too.

# Algorithm

The method that Julia selects is the algorithm.

 1. Read `pr.pc` of a [`LowOrderPrior`](@ref), and `nothing` for no result or a result of any other type.
 2. When the type of `res` has no field `pc`, return `res`.
 3. When `res` is a [`LowOrderPrior`](@ref), rebuild `res` with `pc` through [`forward_prior`](@ref), also when `pc` is `nothing`.

# Arguments

  - `pr`: The result of the fit that the views read, or `nothing`.
  - `res`: The result to write the cache onto, or `nothing`.
  - `pc`: The cache to write, or `nothing`.

# Returns

  - `pc::Option{<:NamedTuple}`: For the one-argument methods, `pr.pc` of a [`LowOrderPrior`](@ref), and `nothing` for no result or a result of any other type.
  - `res::Option{<:AbstractPriorResult}`: For the two-argument methods, the result with the cache where it can carry one.

# Related

  - [`OpinionPoolingPrior`](@ref)
  - [`opinion_pooling_scenarios`](@ref)
  - [`scenario_prior`](@ref)
  - [`forward_prior`](@ref)
  - [`LowOrderPrior`](@ref)
"""
function opinion_pooling_cache(::Option{<:AbstractPriorResult})::Nothing
    return nothing
end
function opinion_pooling_cache(pr::LowOrderPrior)
    return pr.pc
end
function opinion_pooling_cache(res::Option{<:AbstractPriorResult}, ::Option{<:NamedTuple})
    return res
end
function opinion_pooling_cache(res::LowOrderPrior, pc::Option{<:NamedTuple})
    return forward_prior(res; pc = pc)
end
"""
    opinion_pooling_weights(pe::OpinionPoolingPrior, X::MatNum, F::Option{<:MatNum},
                            pnl::Option{<:AssetPanel}; strict::Bool = false,
                            robust_fits::Option{<:RobustFitRecord} = nothing, kwargs...)

Pools the opinions of an [`OpinionPoolingPrior`](@ref) into the consensus weights of the observations.

[`prior`](@ref) refits `pe.pe` under these weights. The online step of the refit route reads them too, because [`pin_prior_choice`](@ref) pins the regression of `pe.pe` under the weights of its first fit.

# Algorithm

 1. Read the opinion probabilities `ow`, from `pe.w` when it is set and from a uniform `range` over `length(pe.pes)` when it is `nothing`.
 2. Compute the remainder `rw = 1 - sum(ow)`. When `rw` is more than the rounding of the sum, [`budget_rounding`](@ref), append it to `ow`. Then fill a last column of `pw` with `1/T`, the uniform prior over the observations.
 3. Fit every estimator of `pe.pes` with the executor `pe.ex`. Check that each one answered on the observation axis of the pool, and write its weights into a column of `pw`.
 4. Penalise `ow` through [`robust_probabilities`](@ref), which returns `ow` as it is when `pe.pen` is `nothing`.
 5. Pool the columns of `pw` under `pe.pool` through [`compute_pooling`](@ref) into the consensus weights `w`.

# Arguments

  - `pe`: Opinion pooling prior estimator.
  - `X`: The returns that the opinions read, `observations × assets`. These are the returns of `pe.data_pe` when it is set.
  - `F`: Optional factor returns matrix.
  - $(arg_dict[:pnl_prior])
  - `strict`: Passed to every opinion. If `true`, an opinion with a view that names an asset that its `sets` does not hold raises an error. If `false`, the opinion drops that view with a warning. Default is `false`.
  - `robust_fits`: The [`RobustFitRecord`](@ref) of the caller, or `nothing`. The method does not read it. The opinions can run in parallel, and a record takes one writer, so no opinion gets it.
  - `kwargs...`: More keyword arguments, passed to every opinion.

# Validation

  - Every opinion answers on the observation axis of `X`. If an opinion does not, the function raises a `DimensionMismatch` that names the opinion.

# Returns

  - `w::StatsBase.AnalyticWeights`: The consensus weights of the observations.
  - `ow::VecNum`: The penalised opinion probabilities, one entry per column of `pw`.
  - `pw::MatNum`: The weights of each opinion, one column per opinion.

# Related

  - [`OpinionPoolingPrior`](@ref)
  - [`compute_pooling`](@ref)
  - [`robust_probabilities`](@ref)
  - [`pin_prior_choice`](@ref)
"""
function opinion_pooling_weights(pe::OpinionPoolingPrior, X::MatNum, F::Option{<:MatNum},
                                 pnl::Option{<:AssetPanel}; strict::Bool = false,
                                 robust_fits::Option{<:RobustFitRecord} = nothing,
                                 kwargs...)
    T = size(X, 1)
    M = length(pe.pes)
    ow = isnothing(pe.w) ? range(inv(M), inv(M); length = M) : pe.w
    rw = one(eltype(ow)) - sum(ow)
    if rw > budget_rounding(typeof(rw), length(ow))
        pw = Matrix{eltype(X)}(undef, T, M + 1)
        # `ow` may alias the struct's `pe.w`; build a new vector instead of `push!`ing
        # into it so repeated `prior` calls do not grow the stored weights (and so the
        # uniform-weight `range` branch, which is immutable, also works).
        ow = vcat(ow, rw)
        pw[:, end] .= inv(T)
    else
        pw = Matrix{eltype(X)}(undef, T, M)
    end
    let X = X, F = F, pnl = pnl, pw = pw, T = T
        FLoops.@floop pe.ex for (i, pe) in enumerate(pe.pes)
            pr = prior(pe, X, F, pnl; strict = strict, kwargs...)
            # An opinion pool weights ONE scenario set, so every opinion must answer on the
            # pool's own observation axis. An opinion whose nested prior drops rows answers
            # on a shorter one, and its probabilities are then over other scenarios. That is
            # refused here rather than one line below, where the write states nothing. See
            # ADR 0116.
            @argcheck(length(pr.w) == T,
                      DimensionMismatch("opinion $i, a $(typeof(pe)), answered on $(length(pr.w)) observations and the pool has $T. An opinion pool weights one scenario set, so every opinion must answer on the pool's axis. Move the estimator that drops rows into `data_pe`, where it makes that scenario set for every opinion."))
            pw[:, i] = pr.w
        end
    end
    ow = robust_probabilities(ow, pw, pe.pen)
    w = compute_pooling(pe.pool, ow, pw)
    return w, ow, pw
end

function factor_residual_config(pe::OpinionPoolingPrior)
    # The pooled `pe.pes` contribute observation weights alone; every moment of the result
    # comes from the refit `pe.pe`, so the residual block is `pe.pe`'s and this estimator
    # forwards it (see [`factor_residual_config`](@ref)).
    return factor_residual_config(pe.pe)
end
# The pooled weights are the prior probabilities of a host that reweights the scenarios, so
# its refit holds the rows of `data_pe` and the model of `pe` under the pooled weights, and
# reweights only the scenarios of `pe` under the posterior weights (#1649). The cache of the
# fit gives the rows and the pooled weights, and otherwise the opinions run once more, for
# the pooled weights alone (#1751). The result keeps the cache, so a nested entropy pooling
# prior reads it too. `scenario_prior` documents every method.
function scenario_prior(pe::OpinionPoolingPrior, w, pr::Option{<:AbstractPriorResult},
                        X::MatNum, F::Option{<:MatNum}, pnl::Option{<:AssetPanel};
                        kwargs...)
    pc = opinion_pooling_cache(pr)
    (X, F, pnl, kwargs), wp = opinion_pooling_scenarios(pe, pc, X, F, pnl; kwargs...)
    res = scenario_prior(factory(pe.pe, wp), w,
                         isnothing(pc) ? pr : opinion_pooling_cache(pr, pc.pe), X, F, pnl;
                         kwargs...)
    return isnothing(pc) ? res : opinion_pooling_cache(res, pc)
end
# A pool that a factor prior or a Black-Litterman prior embeds is rebuilt as an estimator,
# not refitted, so it pools on the rows of the fit that the rebuild sees. Those are its own
# rows only when it holds no `data_pe`, which `assert_scenario_model` checks (#1652). The cache
# of the fit gives the pooled weights, so no opinion runs again (#1751).
function scenario_factory(pe::OpinionPoolingPrior, w, pr::Option{<:AbstractPriorResult},
                          X::MatNum, F::Option{<:MatNum}, pnl::Option{<:AssetPanel};
                          kwargs...)
    pc = opinion_pooling_cache(pr)
    wp = last(opinion_pooling_scenarios(pe, pc, X, F, pnl; kwargs...))
    return scenario_factory(factory(pe.pe, wp), w,
                            isnothing(pc) ? pr : opinion_pooling_cache(pr, pc.pe), X, F,
                            pnl; kwargs...)
end
"""
    opinion_pooling_scenarios(pe::OpinionPoolingPrior, pc::Nothing, X::MatNum,
                              F::Option{<:MatNum}, pnl::Option{<:AssetPanel}; kwargs...)
    opinion_pooling_scenarios(pe::OpinionPoolingPrior, pc::NamedTuple, X::MatNum,
                              F::Option{<:MatNum}, pnl::Option{<:AssetPanel}; kwargs...)

Return the sample that the opinions of a pool read and its pooled weights, for its refit under new scenario weights.

The refit of [`scenario_prior`](@ref) and [`scenario_factory`](@ref) fits `pe.pe` under the pooled weights, on the rows of `pe.data_pe` when it is set. The factor returns, the panel and the keywords of the refit take the same rows, as in the fit. A fit with `cache_reg = true` stores both in `pc`, so the refit reads them and runs no opinion and no `pe.data_pe`.

# Algorithm

The method that Julia selects is the algorithm.

 1. When `pc` is `nothing`, take the rows of `pe.data_pe` when it is set, and `X` when it is not, as the fit of the pool does. Make the sample of the pool on those rows with [`pool_sample`](@ref), and pool the opinions over it with [`opinion_pooling_weights`](@ref).
 2. When `pc` is a cache, make the sample from `pc.X`, which is `nothing` when the pool has no `data_pe`, and take `pc.w`.

# Arguments

  - `pe`: Opinion pooling prior estimator.
  - `pc`: The cache of the fit, or `nothing`.
  - $(arg_dict[:X])
  - `F`: Optional factor returns matrix.
  - $(arg_dict[:pnl_prior])
  - `kwargs...`: More keyword arguments, passed to `pe.data_pe` and to the opinions when no cache is given.

# Returns

  - `(smp, w)::Tuple`: The sample that the opinions read, `smp`, which is the tuple `(X, F, pnl, kwargs)` of [`pool_sample`](@ref), and the pooled weights, `w::StatsBase.AbstractWeights`.

# Related

  - [`pool_sample`](@ref)
  - [`opinion_pooling_cache`](@ref)
  - [`opinion_pooling_weights`](@ref)
"""
function opinion_pooling_scenarios(pe::OpinionPoolingPrior, ::Nothing, X::MatNum,
                                   F::Option{<:MatNum}, pnl::Option{<:AssetPanel};
                                   kwargs...)
    X1 = isnothing(pe.data_pe) ? nothing : prior(pe.data_pe, X, F, pnl; kwargs...).X
    smp = pool_sample(X1, X, F, pnl; kwargs...)
    return smp, first(opinion_pooling_weights(pe, smp[1], smp[2], smp[3]; smp[4]...))
end
function opinion_pooling_scenarios(::OpinionPoolingPrior, pc::NamedTuple, X::MatNum,
                                   F::Option{<:MatNum}, pnl::Option{<:AssetPanel};
                                   kwargs...)
    return pool_sample(pc.X, X, F, pnl; kwargs...), pc.w
end
# A caller's prior probabilities weigh the scenarios of the pool, the rows of `data_pe` when it
# is set. A Scenario Cap in `data_pe` keeps the last rows, so `data_pe` takes them on the rows that
# it reads, and the opinions and `pe` take them on the scenarios, as `factory` gives them.
function prior_probability_factory(pe::OpinionPoolingPrior, w, X::MatNum,
                                   F::Option{<:MatNum}, pnl::Option{<:AssetPanel};
                                   kwargs...)
    pool = factory(pe, w)
    pe1 = prior_probability_factory(pe.data_pe, w, X, F, pnl; kwargs...)
    return rebuild_struct(pool, (; data_pe = pe1))
end
function prior_probability_factory(pe::OpinionPoolingPrior, w, n::Integer)
    pool = factory(pe, w)
    return rebuild_struct(pool, (; data_pe = prior_probability_factory(pe.data_pe, w, n)))
end
# A pool with no first prior has nothing below it to reweight.
function prior_probability_factory(pe::OpinionPoolingPrior{<:Any, Nothing}, w, ::MatNum,
                                   ::Option{<:MatNum}, ::Option{<:AssetPanel}; kwargs...)
    return factory(pe, w)
end
function prior_probability_factory(pe::OpinionPoolingPrior{<:Any, Nothing}, w, ::Integer)
    return factory(pe, w)
end
function assert_scenario_model(pe::OpinionPoolingPrior)
    @argcheck(isnothing(pe.data_pe),
              ArgumentError("An entropy pooling prior refits the opinion pool inside a factor prior or a Black-Litterman prior under its posterior weights, on the rows that the wrapping prior gives the pool. A pool with `data_pe` reads the rows of `data_pe` instead, so the refit cannot state its model. Set `data_pe = nothing` in this pool, or give the pool to the entropy pooling prior directly as its `pe`."))
    return assert_scenario_model(pe.pe)
end
function assert_scenario_refit(pe::OpinionPoolingPrior)
    return assert_scenario_refit(pe.pe)
end

export LinearOpinionPooling, LogarithmicOpinionPooling, OpinionPoolingPrior
public AbstractOpinionPoolingAlgorithm, compute_pooling
