"""
$(DocStringExtensions.TYPEDEF)

Shrinks the learning rate with the square root of the period count, and needs no horizon.

The schedule reads the period count and nothing else. It is the schedule of Theorem 1 of [zinkevich2003](@cite) for online gradient descent, which gives an ``O(\\sqrt{T})`` regret under the Euclidean map. At ``c = \\sqrt{\\log N / (2 N)}`` it is the anytime Soft-Bayes rate of Theorem 10 of [orseau2017](@cite). That theorem states the rate for the Soft-Bayes step with the online correction of Equation 14 of [orseau2017](@cite).

Under the entropic map, Theorem 4.1 of [helmbold1998](@cite) tunes a fixed rate, ``\\eta = 2 r \\sqrt{2 \\log N / T}``. That rate needs the horizon ``T`` and a lower bound ``r`` on each price relative as a fraction of the largest one of its period. An online rule knows neither, so the library states that rate here and does not implement it as a schedule.

# Mathematical definition

```math
\\begin{align}
\\eta_t &= \\frac{c}{\\sqrt{t}}\\,.
\\end{align}
```

Where:

  - $(math_dict[:eta_t_lr])
  - ``c > 0``: Scale of the rate.
  - $(math_dict[:t_period])

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    InverseSquareRootRate(; c::Real = 1) -> InverseSquareRootRate

Keywords correspond to the struct's fields.

## Validation

  - `c > 0`. A `DomainError` is thrown otherwise.

# Examples

```jldoctest
julia> InverseSquareRootRate()
InverseSquareRootRate
  c ┴ Int64: 1
```

# Related

  - [`AbstractLearningRateSchedule`](@ref)
  - [`MirrorDescent`](@ref)

# References

  - $(ref_dict[:zinkevich2003]) Algorithm 1, Theorem 1.
  - $(ref_dict[:orseau2017]) Section 6, Equation 14, Theorem 10.
  - $(ref_dict[:helmbold1998]) Theorem 4.1.
"""
@concrete struct InverseSquareRootRate <: AbstractLearningRateSchedule
    """
    The scale of the rate, the numerator of ``c / \\sqrt{t}``.
    """
    c
    function InverseSquareRootRate(c::Real)
        @argcheck(c > zero(c), DomainError(c, "c must be positive"))
        return new{typeof(c)}(c)
    end
end
function InverseSquareRootRate(; c::Real = 1)::InverseSquareRootRate
    return InverseSquareRootRate(c)
end
function learning_rate(sched::InverseSquareRootRate, t::Integer, ::Any)
    return sched.c / sqrt(t)
end
"""
$(DocStringExtensions.TYPEDEF)

Runs the rule in stages of growing length, and restarts it at the Start Allocation after the last period of each stage.

This is the staged exponentiated gradient of Corollary 4.3 of [helmbold1998](@cite), with the uniform mix. It applies the doubling trick of Section 4.6 of [cesabianchi1997](@cite), which restarts the rule at a growing guess of the horizon. Each stage sets its uniform-mix share and its rate from its own length, as Theorem 4.2 of [helmbold1998](@cite) sets them from the horizon. The schedule sets both, so a [`MirrorDescent`](@ref) that holds it does not read its own `alpha`.

From the uniform Start Allocation, the staged rule is universal. For every sequence of non-negative price relatives, with no lower bound on them, its regret against every constant rebalanced portfolio over ``T`` periods is at most ``6 N^2 \\log N (1 + (T / (2 N^2 \\log N))^{3/4})``, which the proof of Corollary 4.3 of [helmbold1998](@cite) derives. The bound holds under the entropic map. Under another map the schedule restarts the rule and sets its rate, and no bound is known.

# Mathematical definition

```math
\\begin{align}
T_0 &= \\lceil 2 N^2 \\log N \\rceil\\,, \\\\
T_i &= \\lceil 2^i N^2 \\log N \\rceil\\,, \\quad i > 0\\,, \\\\
\\alpha_i &= \\left( \\frac{N^2 \\log N}{8 T_i} \\right)^{1/4}\\,, \\\\
\\eta_i &= \\sqrt{\\frac{8 \\alpha_i^2 \\log N}{N^2 T_i}}\\,.
\\end{align}
```

Where:

  - $(math_dict[:N])
  - ``i``: Stage index, counted from zero.
  - ``T_i``: Length of stage ``i``, in periods.
  - ``\\alpha_i``: Uniform-mix share of every period of stage ``i``.
  - ``\\eta_i``: Learning rate of every period of stage ``i``.

Stages ``0`` and ``1`` have the same length. At ``T_i \\geq 2 N^2 \\log N`` the share is at most ``1/2``, the range that Theorem 4.2 of [helmbold1998](@cite) needs.

# Algorithm

At period `t` the schedule runs these steps.

 1. Find the stage that holds `t` with [`doubling_stage`](@ref), giving its length `len` and its last period `fin`.
 2. Compute the stage's share ``\\alpha_i`` from `len`. The rule reads it in place of its own `alpha`.
 3. Compute the stage's rate ``\\eta_i`` from the share and `len`.
 4. When `t == fin`, name a restart. The rule's update of period `t` then returns the Start Allocation, and puts the state of the rule back at its seed. The period count stays, because the stages are cumulative.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    DoublingTrickRate(; N::Integer) -> DoublingTrickRate

Keywords correspond to the struct's fields. `N` is the number of assets the rule moves over, or the number of experts when the rule weights a mixture. It has no default, because the stage lengths depend on it.

## Validation

  - `N >= 2`. A `DomainError` is thrown otherwise, because ``\\log 1 = 0`` gives a stage of no periods.

# Examples

```jldoctest
julia> DoublingTrickRate(; N = 4)
DoublingTrickRate
  N ┴ Int64: 4
```

# Related

  - [`AbstractLearningRateSchedule`](@ref)
  - [`MirrorDescent`](@ref)
  - [`ExponentiatedGradient`](@ref)

# References

  - $(ref_dict[:helmbold1998]) Section 4, Theorem 4.2, Corollary 4.3.
  - $(ref_dict[:cesabianchi1997]) Section 4.6, Algorithm P*.
"""
@concrete struct DoublingTrickRate <: AbstractLearningRateSchedule
    """
    The number of assets. The stage lengths, the shares and the rates depend on it.
    """
    N
    function DoublingTrickRate(N::Integer)
        @argcheck(N >= 2, DomainError(N, "N must be at least 2"))
        return new{typeof(N)}(N)
    end
end
function DoublingTrickRate(; N::Integer)::DoublingTrickRate
    return DoublingTrickRate(N)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Finds the stage of a [`DoublingTrickRate`](@ref) that holds period `t`.

# Algorithm

 1. Compute `base = N^2 * log(N)`.
 2. Set the length `len` of stage 0 to `ceil(2 * base)`, and its last period `fin` to `len`.
 3. While `t > fin`, go to the next stage `i`. Set `len` to `ceil(2^i * base)`, and add `len` to `fin`.

# Returns

  - `(len, fin)::Tuple{Int, Int}`: The length of the stage that holds `t`, and its last period.

# Related

  - [`DoublingTrickRate`](@ref)
"""
function doubling_stage(sched::DoublingTrickRate, t::Integer)
    base = sched.N^2 * log(sched.N)
    len = ceil(Int, 2 * base)
    fin = len
    i = 0
    while t > fin
        i += 1
        len = ceil(Int, 2^i * base)
        fin += len
    end
    return len, fin
end
function learning_rate(sched::DoublingTrickRate, t::Integer, ::Any)
    len, _ = doubling_stage(sched, t)
    N = sched.N
    alpha = mixing_share(sched, t, zero(len))
    return sqrt(8 * alpha^2 * log(N) / (N^2 * len))
end
function mixing_share(sched::DoublingTrickRate, t::Integer, ::Real)
    len, _ = doubling_stage(sched, t)
    N = sched.N
    return (N^2 * log(N) / (8 * len))^(1 / 4)
end
function restart(sched::DoublingTrickRate, t::Integer)
    _, fin = doubling_stage(sched, t)
    return t == fin
end
"""
$(DocStringExtensions.TYPEDEF)

Reads the learning rate from the running excess of each period's best asset over the played allocation.

This is the self-confident rate of Theorem 6 of [orseau2017](@cite). The state of the rule keeps the excess for the schedule, beside ``\\log N``. The excess is measured at the allocation the rule played, so under a [`MirrorDescent`](@ref) with a positive `alpha` it reads the mix.

Theorem 6 of [orseau2017](@cite) bounds the regret of the Soft-Bayes step, [`ExpectationMaximisation`](@ref), against every constant rebalanced portfolio. At the fixed rate ``\\sqrt{2 \\log N / C_1}``, with ``C_1`` the excess of the whole run, the bound is ``\\min\\{C_1, \\sqrt{2 C_1 \\log N} + 2 T \\log N / C_1\\}``. It is small when one asset is the best predictor for long stretches. [orseau2017](@citet) note that the excess never falls, so the rate can be read online from the running excess. Remark 8 of [orseau2017](@cite) states no formal result for that online rate. Under a [`MirrorDescent`](@ref) the rate is read online in the same way, and no bound is known either.

Under the online form of the Soft-Bayes step, this rate caps the pull towards the Start Allocation at ``\\sqrt{t / (t + 1)}``, as Remark 8 of [orseau2017](@cite) advises ([`correction_ratio_cap`](@ref)). Without the cap, the rate stays almost constant while the mixture predicts well, and a weight can then decay exponentially.

The rate is capped at `eta_max`, because the excess is zero before the first row. The theorem needs a rate in ``(0, 1)``, and [orseau2017](@cite) states no cap, so the default cap is the end of that interval.

# Mathematical definition

```math
\\begin{align}
C_{1, t} &= \\sum_{s = 1}^{t} \\left( \\max_i \\frac{x_{s, i}}{\\langle \\boldsymbol{w}_s, \\boldsymbol{x}_s \\rangle} - 1 \\right)\\,, \\\\
\\eta_t &= \\min\\left( \\sqrt{\\frac{2 \\log N}{C_{1, t-1}}}, \\eta_{\\max} \\right)\\,.
\\end{align}
```

Where:

  - ``C_{1, t}``: First-order excess through period ``t``, zero at ``t = 0``.
  - ``x_{s, i}``: Price relative of asset ``i`` in period ``s``.
  - ``\\boldsymbol{x}_s``: Price relative vector of period ``s``.
  - ``\\boldsymbol{w}_s``: Allocation the rule played in period ``s``.
  - $(math_dict[:eta_t_lr])
  - ``\\eta_{\\max} > 0``: Cap on the rate.
  - $(math_dict[:N])

Each term of ``C_{1, t}`` is non-negative, because the largest price relative is at least their mean under ``\\boldsymbol{w}_s``. So the excess never falls, and the rate never rises. While the excess is zero, the rate is ``\\eta_{\\max}``.

# Algorithm

 1. Before the first row, seed the statistic `s = [0, log(N)]`.
 2. Read the rate of period `t` from `s`: `eta_max` while `s[1]` is not positive, and ``\\eta_t`` otherwise.
 3. After the rule's step of period `t`, add `maximum(x ./ dot(w, x)) - 1` to `s[1]`, with `w` the allocation the rule played in period `t` and `x` its price relative.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    SelfConfidentRate(; eta_max::Real = 1) -> SelfConfidentRate

Keywords correspond to the struct's fields.

## Validation

  - `eta_max > 0`. A `DomainError` is thrown otherwise.

# Examples

```jldoctest
julia> SelfConfidentRate()
SelfConfidentRate
  eta_max ┴ Int64: 1
```

# Related

  - [`AbstractLearningRateSchedule`](@ref)
  - [`MirrorDescent`](@ref)
  - [`ExpectationMaximisation`](@ref)
  - [`correction_ratio_cap`](@ref)

# References

  - $(ref_dict[:orseau2017]) Section 5, Theorem 6. Section 6, Remark 8.
"""
@concrete struct SelfConfidentRate <: AbstractLearningRateSchedule
    """
    The cap on the rate, answered while the running excess is zero and whenever the formula exceeds it.
    """
    eta_max
    function SelfConfidentRate(eta_max::Real)
        @argcheck(eta_max > zero(eta_max), DomainError(eta_max, "eta_max must be positive"))
        return new{typeof(eta_max)}(eta_max)
    end
end
function SelfConfidentRate(; eta_max::Real = 1)::SelfConfidentRate
    return SelfConfidentRate(eta_max)
end
function schedule_state_seed(::SelfConfidentRate, w::AbstractVector)
    # The statistic is the pair `[C₁, log N]`, so the rate reads the `s` of the state alone.
    s = zeros(eltype(w), 2)
    s[2] = log(length(w))
    return s
end
function schedule_update!(::SelfConfidentRate, s::AbstractVector, w::AbstractVector,
                          x::AbstractVector)
    s[1] += maximum(Base.Fix2(/, LinearAlgebra.dot(w, x)), x) - one(eltype(s))
    return s
end
function learning_rate(sched::SelfConfidentRate, ::Integer, st)
    c = st.s[1]
    if !(c > zero(c))
        return sched.eta_max
    end
    return min(sqrt(2 * st.s[2] / c), sched.eta_max)
end
function correction_ratio_cap(::SelfConfidentRate, t::Integer)
    return sqrt(t / (t + 1))
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the state of a [`WindowedBestRate`](@ref) inside the state of the rule.

The state holds one expert allocation per rate, each an exponentiated-gradient run, and a ring of the experts' log period returns. The schedule sums the ring over the window.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`WindowedBestRate`](@ref)
  - [`MirrorDescentState`](@ref)
"""
@concrete struct WindowedBestRateState
    """
    $(field_dict[:pf_n])
    """
    n
    """
    The experts' allocations, `assets × rates`. Column `k` is the exponentiated-gradient run at the `k`-th rate, from the Start Allocation.
    """
    B
    """
    The experts' log period returns, `window × rates`. The row of period `t` overwrites row `mod1(t, window)` of this ring. Under the whole history the matrix is `1 × rates` and holds a running sum.
    """
    L
end
function Base.copy(x::WindowedBestRateState)
    return WindowedBestRateState(x.n, copy(x.B), copy(x.L))
end
function schedule_state_view(s::WindowedBestRateState, i)
    B = s.B[i, :]
    for k in axes(B, 2)
        B[:, k] = renormalised_view(view(s.B, :, k), i)
    end
    return WindowedBestRateState(s.n, B, copy(s.L))
end
"""
$(DocStringExtensions.TYPEDEF)

Chooses the learning rate of each period from a set of rates, by the recent wealth of one exponentiated-gradient run per rate.

This is the moving-window adaptive rate of Equations 7 to 9 of [zhang2022maeg](@cite). Each rate in `etas` names an expert, the exponentiated gradient run at that rate from the Start Allocation. The rate of the period is the rate of the expert with the largest wealth over the last `window` periods. When `window` is `nothing`, the schedule compares the wealth over the whole history. [zhang2022maeg](@citet) call the first rule MAEG and the second AEG, which is Equation 11 of that work.

The experts are a statistic of the run, and the rule never plays them. Each expert takes the plain entropic step of Equation 10 of [zhang2022maeg](@cite) over the simplex, from the rule's Start Allocation, whatever the rule's own geometry, Allocation Set, uniform mix, Gradient Transform and objective. The rule applies the chosen rate to its own step. So on another geometry the schedule chooses the rate by a replay of the exponentiated gradient.

Section 5.2 of [zhang2022maeg](@cite) takes the rate set `0.001:0.001:0.2` from the practice of [helmbold1998](@citet), and chooses the window `30` over `7` on its data. Over windows from `2` to `50`, Section 5.4.2 of [zhang2022maeg](@cite) reports that the final wealth stays within a small range, and that the window must stay within a reasonable range. A period costs one entropic step per rate and one sum over the ring, which is `O((N + w) K)` at `K` rates. The online form of [`ExpectationMaximisation`](@ref) refuses this schedule by name, because that form also reads the rate of the next period.

# Mathematical definition

```math
\\begin{align}
t' &= \\max(1, t - w + 1)\\,, \\\\
S_t(\\eta) &= \\prod_{\\tau = t'}^{t} \\langle \\boldsymbol{b}_\\tau(\\eta), \\boldsymbol{x}_\\tau \\rangle\\,, \\\\
\\eta_t &= \\underset{\\eta \\in H}{\\arg\\max} \\; S_t(\\eta)\\,.
\\end{align}
```

Where:

  - ``H``: Set of rates, the field `etas`.
  - ``w``: Window, in periods. Under the whole history ``t' = 1``.
  - ``\\boldsymbol{b}_\\tau(\\eta)``: Allocation of the expert at rate ``\\eta`` in period ``\\tau``.
  - $(math_dict[:x_t_rel])
  - ``S_t(\\eta)``: Wealth of the expert at rate ``\\eta`` over the window that ends at period ``t``.
  - $(math_dict[:eta_t_lr])
  - $(math_dict[:t_period])

The rate of the update at period ``t`` reads ``\\boldsymbol{x}_t``. It is ``\\eta_{t+1}`` in [zhang2022maeg](@cite), which forms ``\\boldsymbol{b}_{t+1}`` from ``\\boldsymbol{b}_t`` and ``\\boldsymbol{x}_t``. At a tie the first rate of `etas` wins.

# Algorithm

 1. Before the first row, seed the state: every column of `B` is the Start Allocation, and `L` is zero, with `window` rows, or one row under the whole history.
 2. The schedule answers `true` to [`reads_period_row`](@ref), so the rule writes the state before it reads the rate. At period `n`, find the row `row` of `L` with [`ring_row`](@ref).
 3. For the expert `b` at each rate `eta`, compute its period return `r = dot(b, x)`. Write `log(r)` into `L[row, k]`: overwrite it under a window, and add it to the running sum under the whole history.
 4. Step `b` to `b .* exp.(eta .* x ./ r)`, and divide it by its sum.
 5. Sum each column of `L`, and take the rate of the column with the largest sum. The sum is in logs, so the comparison never overflows.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    WindowedBestRate(; etas::AbstractVector{<:Real} = 0.001:0.001:0.2, window::Option{<:Integer} = 30) -> WindowedBestRate

Keywords correspond to the struct's fields.

## Validation

  - `etas`: non-empty, and every element is positive and finite.
  - `window >= 1` when it is a number. A `DomainError` is thrown otherwise.

# Examples

```jldoctest
julia> WindowedBestRate()
WindowedBestRate
    etas ┼ 200-element StepRangeLen{Float64, Base.TwicePrecision{Float64}, Base.TwicePrecision{Float64}, Int64}
  window ┴ Int64: 30
```

# Related

  - [`AbstractLearningRateSchedule`](@ref)
  - [`WindowedBestRateState`](@ref)
  - [`MirrorDescent`](@ref)
  - [`MAEG`](@ref)
  - [`AEG`](@ref)

# References

  - $(ref_dict[:zhang2022maeg]) Section 4, Equations 7 to 11, Algorithm 2. Section 5.2. Section 5.4.2.
  - $(ref_dict[:helmbold1998]) Section 5.2, Table 5.3.
"""
@concrete struct WindowedBestRate <: AbstractLearningRateSchedule
    """
    The rates the experts run at, one exponentiated-gradient run each.
    """
    etas
    """
    The number of periods over which the schedule compares the experts' wealth. `nothing` compares the whole history.
    """
    window
    function WindowedBestRate(etas::AbstractVector{<:Real}, window::Option{<:Integer})
        assert_nonempty_gt0_finite_val(etas, :etas)
        if !isnothing(window)
            @argcheck(window >= 1, DomainError(window, "window must be at least 1"))
        end
        return new{typeof(etas), typeof(window)}(etas, window)
    end
end
function WindowedBestRate(; etas::AbstractVector{<:Real} = 0.001:0.001:0.2,
                          window::Option{<:Integer} = 30)::WindowedBestRate
    return WindowedBestRate(etas, window)
end
function reads_period_row(::WindowedBestRate)
    return true
end
function schedule_state_seed(sched::WindowedBestRate, w::AbstractVector)
    K = length(sched.etas)
    rows = isnothing(sched.window) ? 1 : sched.window
    return WindowedBestRateState(0, repeat(w, 1, K), zeros(eltype(w), rows, K))
end
"""
    ring_row(window::Nothing, n::Integer)
    ring_row(window::Integer, n::Integer)

Finds the row of a [`WindowedBestRateState`](@ref)'s ring that period `n` writes.

Under a window the row is `mod1(n, window)`. Under the whole history it is row `1`, the one row of the running sum.

# Related

  - [`WindowedBestRate`](@ref)
  - [`WindowedBestRateState`](@ref)
"""
function ring_row(::Nothing, ::Integer)
    return 1
end
function ring_row(window::Integer, n::Integer)
    return mod1(n, window)
end
function schedule_update!(sched::WindowedBestRate, s::WindowedBestRateState,
                          ::AbstractVector, x::AbstractVector)
    n = s.n + 1
    row = ring_row(sched.window, n)
    # A ring row is overwritten; the one row of the whole history accumulates.
    keep = isnothing(sched.window)
    for (k, eta) in enumerate(sched.etas)
        b = view(s.B, :, k)
        r = LinearAlgebra.dot(b, x)
        s.L[row, k] = ifelse(keep, s.L[row, k], zero(r)) + log(r)
        b .*= exp.(eta .* x ./ r)
        b ./= sum(b)
    end
    return WindowedBestRateState(n, s.B, s.L)
end
function learning_rate(sched::WindowedBestRate, ::Integer, st)
    return sched.etas[argmax(vec(sum(st.s.L; dims = 1)))]
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the Gradient Transforms, which change the gradient of a first-order rule before its mirror step.

A [`MirrorDescent`](@ref) rule applies its transform to the gradient of every period. Its default `grad = nothing` applies no transform, so the mirror step reads the gradient of the period as it is. The momentum transforms of Section 4.2 of [li2022egm](@cite) change the exponent of the multiplicative update, and do not change the form of the update.

Each moving average of the three momentum transforms starts at zero, and the `debias` field of the transform selects how the transform reads it. The default `debias = nothing` reads the average as it is, which is the form of Equations 7, 8 and 9 of [li2022egm](@cite). [`ZeroStartDebias`](@ref) divides each average by ``1 - \\gamma^k``, so each average is the weighted mean of the gradients that it read, which is the correction of Algorithm 1 of [kingma2015](@cite). The count ``k`` is shared by all assets, and a restart of the Learning-Rate Schedule reseeds it with the averages. So, up to ``\\epsilon``, the correction multiplies the step of the ``k``-th period since the seed by one scalar:

| Transform                        | Factor of the corrected step over the uncorrected step |
|:-------------------------------- |:------------------------------------------------------ |
| [`GradientMomentum`](@ref)       | ``1 / (1 - \\gamma_1^k)``                              |
| [`RootMeanSquareGradient`](@ref) | ``\\sqrt{1 - \\gamma_2^k}``                            |
| [`AdaptiveMomentGradient`](@ref) | ``\\sqrt{1 - \\gamma_2^k} / (1 - \\gamma_1^k)``        |

The undivided form starts slowly. At ``\\gamma_1 = 0.99`` and ``\\gamma_2 = 0``, the defaults of [li2022egm](@cite), the first uncorrected step is ``1 - \\gamma_1 = 0.01`` of the corrected step. It stays below one half of the corrected step for the first 68 periods, and it is ``0.63`` of it after ``1 / (1 - \\gamma_1) = 100`` periods. This shrinks the early steps, when the averages read few gradients. The divided form takes each step at its full size from the first period. At ``\\gamma_2 = 0`` the factor ``\\sqrt{1 - \\gamma_2^k}`` is one, so the correction does not change [`RootMeanSquareGradient`](@ref) at its default. At the rates ``\\gamma_1 = 0.9`` and ``\\gamma_2 = 0.999`` of [kingma2015](@cite), the uncorrected first step is about three times the corrected one, because the second average is small, and [kingma2015](@cite) corrects both averages for this reason. No Learning-Rate Schedule of the library gives these factors, so the field is the way to reach the divided form.

# Interfaces

In order to implement a new transform, subtype `AbstractGradientTransform` and implement:

  - `gradient_state_seed(grad::AbstractGradientTransform, w::AbstractVector)`: The state the transform keeps on the Rule State before the first row, such as a moving average of the gradient, or `nothing`, the default. `w` is the Start Allocation, and the state takes its length and its element type.
  - `transform_gradient!(grad::AbstractGradientTransform, gs, g::AbstractVector) -> Tuple`: Returns the state of the transform after the period, and the transformed gradient of the period, computed from the raw gradient `g`. It can write the arrays of the state `gs` in place. The rule keeps the returned state, so a state that holds a count returns a new value of it.

A transform whose state is not `nothing`, a vector, a pair of vectors or a [`GradientAverageState`](@ref) also implements:

  - `gradient_state_view(gs::MyGradientState, i) -> MyGradientState`: The state of the transform, sliced to the assets `i`, as a copy.
  - `copy_gradient_state(gs::MyGradientState) -> MyGradientState`: A copy of the state of the transform that shares no array with it.

The head's state already slices and copies a transform state of the other four shapes.

# Related

  - [`GradientMomentum`](@ref)
  - [`RootMeanSquareGradient`](@ref)
  - [`AdaptiveMomentGradient`](@ref)
  - [`GradientAverageState`](@ref)
  - [`MirrorDescent`](@ref)

# References

  - $(ref_dict[:li2022egm]) Section 4.2.
  - $(ref_dict[:kingma2015]) Algorithm 1.
"""
abstract type AbstractGradientTransform <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Replaces the gradient with its exponential moving average, which gives the step a momentum.

This is Equation 7 of [li2022egm](@cite). Under the entropic map it is the EGE of [li2022egm](@citet). Equation 13 of Theorem 1 of [li2022egm](@cite) bounds the regret by ``O(\\sqrt{T \\log N})``, as for the exponentiated gradient, with constants that depend on the ratio of the transformed gradient to the raw one.

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{v}_{t+1} &= \\gamma_1 \\boldsymbol{v}_t + (1 - \\gamma_1) \\boldsymbol{g}_t\\,, \\\\
\\hat{\\boldsymbol{g}}_t &= \\begin{cases} \\boldsymbol{v}_{t+1} & \\text{under } \\texttt{debias = nothing} \\\\ \\dfrac{\\boldsymbol{v}_{t+1}}{1 - \\gamma_1^{k}} & \\text{under } \\texttt{debias = ZeroStartDebias()} \\end{cases}\\,.
\\end{align}
```

Where:

  - $(math_dict[:v_t_mom])
  - $(math_dict[:gamma1_mom])
  - $(math_dict[:g_t_loss])
  - $(math_dict[:ghat_t])
  - $(math_dict[:k_mom])

The average starts at zero, so under the default `debias = nothing` the first transformed gradient is ``(1 - \\gamma_1) \\boldsymbol{g}_1``. [li2022egm](@citet) apply no bias correction, and the default follows them. [`ZeroStartDebias`](@ref) gives the corrected average, whose first value is ``\\boldsymbol{g}_1``. [`AbstractGradientTransform`](@ref) compares the two forms.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    GradientMomentum(; gamma1::Real = 0.99, debias::Option{<:AbstractZeroStartDebias} = nothing) -> GradientMomentum

Keywords correspond to the struct's fields. The default `gamma1` comes from Section 5.5.1 of [li2022egm](@cite), and the default `debias` is the undivided form of Equation 7.

## Validation

  - `0 <= gamma1 < 1`. A `DomainError` is thrown otherwise.

# Examples

```jldoctest
julia> GradientMomentum()
GradientMomentum
  gamma1 ┼ Float64: 0.99
  debias ┴ nothing
```

# Related

  - [`AbstractGradientTransform`](@ref)
  - [`AdaptiveMomentGradient`](@ref)
  - [`ZeroStartDebias`](@ref)
  - [`EGE`](@ref)

# References

  - $(ref_dict[:li2022egm]) Section 4.2.1, Equation 7. Section 4.3, Theorem 1. Section 5.5.1.
  - $(ref_dict[:kingma2015]) Algorithm 1.
"""
@concrete struct GradientMomentum <: AbstractGradientTransform
    """
    The decay of the moving average of the gradient, in `[0, 1)`.
    """
    gamma1
    """
    $(field_dict[:grad_debias])
    """
    debias
    function GradientMomentum(gamma1::Real, debias::Option{<:AbstractZeroStartDebias})
        @argcheck(zero(gamma1) <= gamma1 < one(gamma1),
                  DomainError(gamma1, "gamma1 must be in [0, 1)"))
        return new{typeof(gamma1), typeof(debias)}(gamma1, debias)
    end
end
function GradientMomentum(; gamma1::Real = 0.99,
                          debias::Option{<:AbstractZeroStartDebias} = nothing)::GradientMomentum
    return GradientMomentum(gamma1, debias)
end
"""
$(DocStringExtensions.TYPEDEF)

Divides the gradient by the root of a moving average of its square, per asset.

This is Equation 8 of [li2022egm](@cite). Under the entropic map it is the EGR of [li2022egm](@citet).

**At the default ``\\gamma_2 = 0``, which Section 5.5.1 of [li2022egm](@cite) recommends, the rule under [`LogWealth`](@ref) stays at its Start Allocation, up to the offset ``\\epsilon``.** At ``\\gamma_2 = 0`` the transformed gradient is the sign of the gradient, up to ``\\epsilon``. Every entry of the log-wealth gradient is negative, so the step moves every asset by the same amount, and the normalisation undoes it. The rule is then the constant rebalanced portfolio at its Start Allocation, not buy-and-hold. A positive ``\\gamma_2`` gives the average a memory, and the rule then moves.

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{m}_{t+1} &= \\gamma_2 \\boldsymbol{m}_t + (1 - \\gamma_2) \\boldsymbol{g}_t^2\\,, \\\\
\\hat{\\boldsymbol{m}}_{t+1} &= \\begin{cases} \\boldsymbol{m}_{t+1} & \\text{under } \\texttt{debias = nothing} \\\\ \\dfrac{\\boldsymbol{m}_{t+1}}{1 - \\gamma_2^{k}} & \\text{under } \\texttt{debias = ZeroStartDebias()} \\end{cases}\\,, \\\\
\\hat{\\boldsymbol{g}}_t &= \\frac{\\boldsymbol{g}_t}{\\sqrt{\\hat{\\boldsymbol{m}}_{t+1}} + \\epsilon}\\,.
\\end{align}
```

Where:

  - $(math_dict[:m_t_mom])
  - $(math_dict[:mhat_mom])
  - $(math_dict[:gamma2_mom])
  - $(math_dict[:g_t_loss])
  - $(math_dict[:ghat_t])
  - $(math_dict[:eps_mom])
  - $(math_dict[:k_mom])

The square, the root and the division are per asset. At ``\\gamma_2 = 0``, ``\\hat{\\boldsymbol{g}}_t = \\boldsymbol{g}_t / (\\lvert \\boldsymbol{g}_t \\rvert + \\epsilon)`` under both values of `debias`. [li2022egm](@citet) apply no bias correction, and the default `debias = nothing` follows them. [`AbstractGradientTransform`](@ref) compares the two forms.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    RootMeanSquareGradient(; gamma2::Real = 0, eps::Real = 1e-8, debias::Option{<:AbstractZeroStartDebias} = nothing) -> RootMeanSquareGradient

Keywords correspond to the struct's fields. The default `gamma2` comes from Section 5.5.1 of [li2022egm](@cite), the default `eps` from Section 4.2.2, and the default `debias` is the undivided form of Equation 8.

## Validation

  - `0 <= gamma2 < 1`, `eps > 0`. A `DomainError` is thrown otherwise.

# Examples

```jldoctest
julia> RootMeanSquareGradient()
RootMeanSquareGradient
  gamma2 ┼ Int64: 0
     eps ┼ Float64: 1.0e-8
  debias ┴ nothing
```

# Related

  - [`AbstractGradientTransform`](@ref)
  - [`AdaptiveMomentGradient`](@ref)
  - [`ZeroStartDebias`](@ref)
  - [`EGR`](@ref)

# References

  - $(ref_dict[:li2022egm]) Section 4.2.2, Equation 8. Section 5.5.1.
  - $(ref_dict[:kingma2015]) Algorithm 1.
"""
@concrete struct RootMeanSquareGradient <: AbstractGradientTransform
    """
    The decay of the moving average of the squared gradient, in `[0, 1)`.
    """
    gamma2
    """
    The constant added to the root of the average before the division.
    """
    eps
    """
    $(field_dict[:grad_debias])
    """
    debias
    function RootMeanSquareGradient(gamma2::Real, eps::Real,
                                    debias::Option{<:AbstractZeroStartDebias})
        @argcheck(zero(gamma2) <= gamma2 < one(gamma2),
                  DomainError(gamma2, "gamma2 must be in [0, 1)"))
        @argcheck(eps > zero(eps), DomainError(eps, "eps must be positive"))
        return new{typeof(gamma2), typeof(eps), typeof(debias)}(gamma2, eps, debias)
    end
end
function RootMeanSquareGradient(; gamma2::Real = 0, eps::Real = 1e-8,
                                debias::Option{<:AbstractZeroStartDebias} = nothing)::RootMeanSquareGradient
    return RootMeanSquareGradient(gamma2, eps, debias)
end
"""
$(DocStringExtensions.TYPEDEF)

Divides the moving average of the gradient by the root of the moving average of its square, per asset.

This is Equation 9 of [li2022egm](@cite), with both averages of [`GradientMomentum`](@ref) and [`RootMeanSquareGradient`](@ref). Under the entropic map it is the EGA of [li2022egm](@citet), which applies no bias correction, and the default `debias = nothing` follows it. Algorithm 1 of [kingma2015](@cite) divides both averages by their bias, with the decay rates ``\\beta_1 = 0.9`` and ``\\beta_2 = 0.999`` and the offset ``\\epsilon = 10^{-8}`` as defaults. `AdaptiveMomentGradient(; gamma1 = 0.9, gamma2 = 0.999, debias = ZeroStartDebias())` is that algorithm. The decay rates default to those of [li2022egm](@cite). [`AbstractGradientTransform`](@ref) compares the two forms.

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{v}_{t+1} &= \\gamma_1 \\boldsymbol{v}_t + (1 - \\gamma_1) \\boldsymbol{g}_t\\,, \\\\
\\boldsymbol{m}_{t+1} &= \\gamma_2 \\boldsymbol{m}_t + (1 - \\gamma_2) \\boldsymbol{g}_t^2\\,, \\\\
(\\hat{\\boldsymbol{v}}_{t+1}, \\hat{\\boldsymbol{m}}_{t+1}) &= \\begin{cases} (\\boldsymbol{v}_{t+1}, \\boldsymbol{m}_{t+1}) & \\text{under } \\texttt{debias = nothing} \\\\ \\left(\\dfrac{\\boldsymbol{v}_{t+1}}{1 - \\gamma_1^{k}}, \\dfrac{\\boldsymbol{m}_{t+1}}{1 - \\gamma_2^{k}}\\right) & \\text{under } \\texttt{debias = ZeroStartDebias()} \\end{cases}\\,, \\\\
\\hat{\\boldsymbol{g}}_t &= \\frac{\\hat{\\boldsymbol{v}}_{t+1}}{\\sqrt{\\hat{\\boldsymbol{m}}_{t+1}} + \\epsilon}\\,.
\\end{align}
```

Where:

  - $(math_dict[:v_t_mom])
  - $(math_dict[:m_t_mom])
  - $(math_dict[:vhat_mom])
  - $(math_dict[:mhat_mom])
  - $(math_dict[:gamma1_mom])
  - $(math_dict[:gamma2_mom])
  - $(math_dict[:g_t_loss])
  - $(math_dict[:ghat_t])
  - $(math_dict[:eps_mom])
  - $(math_dict[:k_mom])

At the default ``\\gamma_2 = 0``, which Section 5.5.1 of [li2022egm](@cite) recommends, the divisor is ``\\lvert \\boldsymbol{g}_t \\rvert + \\epsilon``. The step then reads the momentum in units of the size of the current gradient.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    AdaptiveMomentGradient(; gamma1::Real = 0.99, gamma2::Real = 0, eps::Real = 1e-8, debias::Option{<:AbstractZeroStartDebias} = nothing) -> AdaptiveMomentGradient

Keywords correspond to the struct's fields. The defaults of `gamma1`, `gamma2` and `eps` come from Sections 4.2.2 and 5.5.1 of [li2022egm](@cite), and the default `debias` is the undivided form of Equation 9.

## Validation

  - `0 <= gamma1 < 1`, `0 <= gamma2 < 1`, `eps > 0`. A `DomainError` is thrown otherwise.

# Examples

```jldoctest
julia> AdaptiveMomentGradient()
AdaptiveMomentGradient
  gamma1 ┼ Float64: 0.99
  gamma2 ┼ Int64: 0
     eps ┼ Float64: 1.0e-8
  debias ┴ nothing
```

# Related

  - [`AbstractGradientTransform`](@ref)
  - [`GradientMomentum`](@ref)
  - [`RootMeanSquareGradient`](@ref)
  - [`ZeroStartDebias`](@ref)
  - [`EGA`](@ref)

# References

  - $(ref_dict[:li2022egm]) Section 4.2.3, Equation 9. Section 5.5.1.
  - $(ref_dict[:kingma2015]) Algorithm 1.
"""
@concrete struct AdaptiveMomentGradient <: AbstractGradientTransform
    """
    The decay of the moving average of the gradient, in `[0, 1)`.
    """
    gamma1
    """
    The decay of the moving average of the squared gradient, in `[0, 1)`.
    """
    gamma2
    """
    The constant added to the root of the second average before the division.
    """
    eps
    """
    $(field_dict[:grad_debias])
    """
    debias
    function AdaptiveMomentGradient(gamma1::Real, gamma2::Real, eps::Real,
                                    debias::Option{<:AbstractZeroStartDebias})
        @argcheck(zero(gamma1) <= gamma1 < one(gamma1),
                  DomainError(gamma1, "gamma1 must be in [0, 1)"))
        @argcheck(zero(gamma2) <= gamma2 < one(gamma2),
                  DomainError(gamma2, "gamma2 must be in [0, 1)"))
        @argcheck(eps > zero(eps), DomainError(eps, "eps must be positive"))
        return new{typeof(gamma1), typeof(gamma2), typeof(eps), typeof(debias)}(gamma1,
                                                                                gamma2, eps,
                                                                                debias)
    end
end
function AdaptiveMomentGradient(; gamma1::Real = 0.99, gamma2::Real = 0, eps::Real = 1e-8,
                                debias::Option{<:AbstractZeroStartDebias} = nothing)::AdaptiveMomentGradient
    return AdaptiveMomentGradient(gamma1, gamma2, eps, debias)
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the moving averages of a momentum Gradient Transform, and the count of the steps since their seed.

[`GradientMomentum`](@ref) keeps the gradient average `v` alone, [`RootMeanSquareGradient`](@ref) keeps the squared-gradient average `m` alone, and [`AdaptiveMomentGradient`](@ref) keeps both. The transform writes each average in place, and returns a new state with the next count. A restart of the Learning-Rate Schedule seeds the state again, so the count restarts with the averages. The period count of the Rule State does not restart, so it cannot give the count. The `debias` field of the transform reads the count, and under `debias = nothing` no step reads it.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`AbstractGradientTransform`](@ref)
  - [`gradient_state_seed`](@ref)
  - [`ZeroStartDebias`](@ref)
"""
@concrete struct GradientAverageState
    """
    The count of the steps since the seed, zero at the seed.
    """
    k
    """
    The gradient average, or `nothing` for a transform that keeps none.
    """
    v
    """
    The squared-gradient average, or `nothing` for a transform that keeps none.
    """
    m
end
"""
    gradient_state_seed(grad::Option{<:AbstractGradientTransform}, w::AbstractVector)
    gradient_state_seed(grad::GradientMomentum, w::AbstractVector)
    gradient_state_seed(grad::RootMeanSquareGradient, w::AbstractVector)
    gradient_state_seed(grad::AdaptiveMomentGradient, w::AbstractVector)

Seeds the state that a Gradient Transform keeps on the Rule State before the first row.

The seed is `nothing` for no transform, `grad = nothing`, and for a transform that has no method of its own. For each momentum transform it is a [`GradientAverageState`](@ref) at the count zero, with a zero vector for each average that the transform keeps.

# Related

  - [`AbstractGradientTransform`](@ref)
  - [`transform_gradient!`](@ref)
"""
function gradient_state_seed(::Option{<:AbstractGradientTransform}, ::AbstractVector)
    return nothing
end
function gradient_state_seed(::GradientMomentum, w::AbstractVector)
    return GradientAverageState(0, zeros(eltype(w), length(w)), nothing)
end
function gradient_state_seed(::RootMeanSquareGradient, w::AbstractVector)
    return GradientAverageState(0, nothing, zeros(eltype(w), length(w)))
end
function gradient_state_seed(::AdaptiveMomentGradient, w::AbstractVector)
    return GradientAverageState(0, zeros(eltype(w), length(w)), zeros(eltype(w), length(w)))
end
"""
    transform_gradient!(::Nothing, ::Nothing, g::AbstractVector)
    transform_gradient!(grad::GradientMomentum, gs::GradientAverageState, g::AbstractVector)
    transform_gradient!(grad::RootMeanSquareGradient, gs::GradientAverageState, g::AbstractVector)
    transform_gradient!(grad::AdaptiveMomentGradient, gs::GradientAverageState, g::AbstractVector)

Returns the state of the transform after the period, and the transformed gradient of the period.

`grad = nothing` applies no transform, and returns `nothing` and `g` itself. Each momentum transform writes its averages in place, and returns a [`GradientAverageState`](@ref) with the next count. It multiplies each average by the mean that [`zero_start_mean`](@ref) reads out of a unit state under its `debias` field. The count is shared by all assets, so this is one scalar per average, and it is exactly one under `nothing`. [`GradientMomentum`](@ref) returns that gradient average as a new vector. [`RootMeanSquareGradient`](@ref) returns `g` over the root of that squared average, plus `eps`. [`AdaptiveMomentGradient`](@ref) returns that gradient average over the same root plus `eps`. The type docstrings state the formulas.

# Related

  - [`AbstractGradientTransform`](@ref)
  - [`gradient_state_seed`](@ref)
  - [`MirrorDescent`](@ref)
"""
function transform_gradient!(::Nothing, ::Nothing, g::AbstractVector)
    return nothing, g
end
function transform_gradient!(grad::GradientMomentum, gs::GradientAverageState,
                             g::AbstractVector)
    k, v = gs.k + 1, gs.v
    v .= grad.gamma1 .* v .+ (1 - grad.gamma1) .* g
    # The count is shared by all assets, so the scale of a unit state is one scalar, and it is
    # exactly one under `nothing`.
    cv = zero_start_mean(grad.debias, one(eltype(v)), grad.gamma1, k)
    return GradientAverageState(k, v, nothing), v .* cv
end
function transform_gradient!(grad::RootMeanSquareGradient, gs::GradientAverageState,
                             g::AbstractVector)
    k, m = gs.k + 1, gs.m
    m .= grad.gamma2 .* m .+ (1 - grad.gamma2) .* g .^ 2
    cm = zero_start_mean(grad.debias, one(eltype(m)), grad.gamma2, k)
    return GradientAverageState(k, nothing, m), g ./ (sqrt.(m .* cm) .+ grad.eps)
end
function transform_gradient!(grad::AdaptiveMomentGradient, gs::GradientAverageState,
                             g::AbstractVector)
    k, v, m = gs.k + 1, gs.v, gs.m
    v .= grad.gamma1 .* v .+ (1 - grad.gamma1) .* g
    m .= grad.gamma2 .* m .+ (1 - grad.gamma2) .* g .^ 2
    cv = zero_start_mean(grad.debias, one(eltype(v)), grad.gamma1, k)
    cm = zero_start_mean(grad.debias, one(eltype(m)), grad.gamma2, k)
    return GradientAverageState(k, v, m), (v .* cv) ./ (sqrt.(m .* cm) .+ grad.eps)
end
"""
    gradient_state_view(gs::Nothing, i)
    gradient_state_view(gs::AbstractVector, i)
    gradient_state_view(gs::Tuple, i)
    gradient_state_view(gs::GradientAverageState, i)

Slices the state of a Gradient Transform to the assets `i`, as a copy. A [`GradientAverageState`](@ref) keeps its count.

# Related

  - [`AbstractGradientTransform`](@ref)
  - [`MirrorDescentState`](@ref)
"""
function gradient_state_view(::Nothing, ::Any)
    return nothing
end
function gradient_state_view(gs::AbstractVector, i)
    return gs[i]
end
function gradient_state_view(gs::Tuple, i)
    return (gs[1][i], gs[2][i])
end
function gradient_state_view(gs::GradientAverageState, i)
    return GradientAverageState(gs.k, gradient_state_view(gs.v, i),
                                gradient_state_view(gs.m, i))
end
"""
    copy_gradient_state(gs::Nothing)
    copy_gradient_state(gs::AbstractVector)
    copy_gradient_state(gs::Tuple)
    copy_gradient_state(gs::GradientAverageState)

Copies the state of a Gradient Transform, so that the copy shares no array with it.

# Related

  - [`AbstractGradientTransform`](@ref)
  - [`MirrorDescentState`](@ref)
"""
function copy_gradient_state(::Nothing)
    return nothing
end
function copy_gradient_state(gs::AbstractVector)
    return copy(gs)
end
function copy_gradient_state(gs::Tuple)
    return (copy(gs[1]), copy(gs[2]))
end
function copy_gradient_state(gs::GradientAverageState)
    return GradientAverageState(gs.k, copy_gradient_state(gs.v), copy_gradient_state(gs.m))
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the objectives of a first-order Online Selection Rule.

The objective is the loss of each period. The mirror step reads the gradient of that loss at the iterate.

# Interfaces

In order to implement a new objective, subtype `AbstractOnlineObjective` and implement:

  - `loss_gradient(obj::AbstractOnlineObjective, u::AbstractVector, x::AbstractVector, rows) -> AbstractVector`: The gradient of the period's loss at the iterate `u`. It reads the period's price relative `x` and the rows the head holds, which are `nothing` when the objective reads no rows. It holds `NaN` at an asset that the objective cannot price. The rule then takes the step on the other assets, and gives that asset a zero weight.
  - `rows_needed(obj::AbstractOnlineObjective) -> Union{Nothing, Integer}`: The number of rows the objective reads at a step, `0` when it reads none. The rule that holds the objective answers this number as its own.

# Related

  - [`LogWealth`](@ref)
  - [`RiskLoss`](@ref)
  - [`MirrorDescent`](@ref)
"""
abstract type AbstractOnlineObjective <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Takes the negative log of the period's wealth as the loss of a first-order Online Selection Rule.

It reads the period's price relative and no rows. It is the default objective of [`MirrorDescent`](@ref), and the objective of every rule that the docstring of [`MirrorDescent`](@ref) cites.

# Mathematical definition

```math
\\begin{align}
\\ell_t(\\boldsymbol{w}) &= -\\log \\langle \\boldsymbol{w}, \\boldsymbol{x}_t \\rangle\\,, \\\\
\\boldsymbol{g}_t &= \\nabla \\ell_t(\\boldsymbol{w}_t) = -\\frac{\\boldsymbol{x}_t}{\\langle \\boldsymbol{w}_t, \\boldsymbol{x}_t \\rangle}\\,.
\\end{align}
```

Where:

  - ``\\ell_t``: Loss of period ``t``.
  - ``\\boldsymbol{w}``: Allocation at which the loss is evaluated.
  - $(math_dict[:x_t_rel])
  - $(math_dict[:w_t_iter])
  - $(math_dict[:g_t_loss])

# Examples

```jldoctest
julia> LogWealth()
LogWealth()
```

# Related

  - [`AbstractOnlineObjective`](@ref)
  - [`RiskLoss`](@ref)
  - [`MirrorDescent`](@ref)
"""
struct LogWealth <: AbstractOnlineObjective end
"""
$(DocStringExtensions.TYPEDEF)

Takes a risk measure over the last `window` rows the head holds as the loss of a first-order Online Selection Rule.

The Risk Loss replaces log wealth as the objective. `r` is one risk measure or a vector of them. The Risk Loss reads returns and not price relatives, because a risk measure reads returns. At every step the prior `pe` is fitted on the window, and the measure is resolved against that prior. So a [`Variance`](@ref) reads the covariance of the window, and a measure that holds its own matrix keeps it. The rule takes one step per period towards the minimiser of the measure, which it estimates again each period.

`sca` scalarises a vector of measures at the `settings.scale` of each measure. So `[MeanReturn(), Variance()]`, with a negative scale on the mean, gives one step on the mean-variance utility.

**When its prior states `x_src = ExcessSource()`, the loss reads the returns in excess of the benchmark.** The loss holds no source of its own. It gives the window to `pe`, and the prior fits it on `X - B`, which [`benchmark_relative_returns`](@ref) gives. So a [`Variance`](@ref) becomes the tracking variance against the benchmark `B` that the rows carry. The head's rows keep the raw returns and the benchmark, so the prior reads its own source, whatever the source of the head's step is. The prior joins the group of the head, see [`group_frames`](@ref). A [`DataBenchmarkTracking`](@ref) in `r` refuses a prior that states `ExcessSource()`, because it would subtract the benchmark twice.

A prior fitted on one row has no covariance. So the loss starts when the head holds two rows, and the step before that leaves the iterate unchanged. The loss reads the last `window` rows that the head holds, so the first `window - 1` steps read a shorter window. The head can hold more rows, because its Allocation Set or another rule can need more, and the loss does not read them.

**A risk gradient is small, so a rule on a Risk Loss needs a much larger rate than a log-wealth rule.** A variance gradient ``2 \\boldsymbol{\\Sigma} \\boldsymbol{w}`` has the size of one period's variance. Take 1000 periods of returns `randn(StableRNG(7), 1000, 4) .* [0.01 0.02 0.03 0.04]`, a window of 20 and the uniform allocation. Over every window, the log-wealth gradient is then between 1100 and 6400 times larger than the variance gradient. The entropic rule on [`Variance`](@ref) at the log-wealth default `eta = 0.05` ends 0.005 from its uniform start, and the minimum-variance allocation is 0.45 away. At `eta = 100` the rule ends within 0.06 of that allocation.

The prior is fitted on the window, a view of the rows that the head holds as a [`ReturnsResult`](@ref), as a batch prior is fitted on any returns data. The rows hold `NaN` where there was no return, and the active mask beside them. So under a time-varying panel the prior reduces to the Coverage Universe of the window, and answers `NaN` at an asset that the window does not cover. The loss reads its gradient on the Investable Mask of that result, and marks every other leg with `NaN`. The rule takes its step on the mask, and the book holds a zero at every other leg, as a batch head leaves out an asset that its prior cannot price. So on a panel with an asset that never lists, the book is the book of the same rule over the other assets. A plain `pe` therefore never meets a constant column. A leg unlisted for a part of the window is outside the Coverage Universe of a plain prior until the window clears that part. A mask-aware prior takes the leg in after its own warm-up. A leg that the window prices again comes back at the weight that the iterate of a [`MirrorDescent`](@ref) kept for it, and at zero under an [`AdaptiveSubgradient`](@ref), whose step can then buy it.

The regret theorems of the first-order rules need a convex loss. So they hold here for the measures that are convex in the weights: [`Variance`](@ref), [`StandardDeviation`](@ref), [`ConditionalValueatRisk`](@ref), [`EntropicValueatRisk`](@ref), [`WorstRealisation`](@ref), [`Range`](@ref), [`MaximumDrawdown`](@ref), [`AverageDrawdown`](@ref), [`ConditionalDrawdownatRisk`](@ref), [`EntropicDrawdownatRisk`](@ref), the low-order moment measures, and [`MeanReturn`](@ref), which is linear. A quantile measure such as [`ValueatRisk`](@ref) or [`DrawdownatRisk`](@ref), a kurtosis, a skewness and a ratio are not convex, and on them the step is a heuristic with no bound. At a kink of a convex measure, a finite-difference gradient is the chord across the kink, near a subgradient, as [`risk_gradient`](@ref) states.

# Mathematical definition

```math
\\begin{align}
\\ell_t(\\boldsymbol{w}) &= \\rho(\\boldsymbol{w}; \\mathbf{X}_t)\\,, \\\\
\\boldsymbol{g}_t &= \\nabla_{\\boldsymbol{w}} \\rho(\\boldsymbol{w}_t; \\mathbf{X}_t)\\,.
\\end{align}
```

Where:

  - ``\\ell_t``: Loss of period ``t``.
  - ``\\rho``: Risk measure, resolved against the prior fitted on ``\\mathbf{X}_t``. A vector of measures is their scalarisation.
  - ``\\mathbf{X}_t``: Returns of the last ``\\min(t, W)`` periods through period ``t``, with ``W`` the field `window`. When `pe` states `x_src = ExcessSource()` they are the returns in excess of the benchmark.
  - $(math_dict[:w_t_iter])
  - $(math_dict[:g_t_loss])

[`risk_gradient`](@ref) computes ``\\boldsymbol{g}_t``, in closed form where the library states one and by a finite difference otherwise. [`loss_gradient`](@ref) states the steps.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    RiskLoss(;
        r::BaseRM_VecBaseRM = Variance(),
        window::Integer = 20,
        sca::Option{<:Scalariser} = nothing,
        pe::AbstractPriorEstimator = EmpiricalPrior()
    ) -> RiskLoss

Keywords correspond to the struct's fields.

## Validation

  - `window >= 2`. A `DomainError` is thrown otherwise, because a prior fitted on one row has no covariance, and the loss never reads a window of one row.
  - No field of `r` holds a [`ReturnsTracking`](@ref). An `ArgumentError` that names the field is thrown otherwise, because the loss reads rows that change at every step, and a fixed series cannot follow them. A [`WeightsTracking`](@ref) benchmark reads the rows themselves and passes.
  - If `r` holds a [`DataBenchmarkTracking`](@ref): `pe` must not state `x_src = ExcessSource()`, see [`assert_data_benchmark_prior`](@ref).

# Examples

```jldoctest
julia> RiskLoss()
RiskLoss
       r ┼ Variance
         │    settings ┼ RiskMeasureSettings
         │             │   scale ┼ Float64: 1.0
         │             │      ub ┼ nothing
         │             │     rke ┴ Bool: true
         │       sigma ┼ nothing
         │        chol ┼ nothing
         │          rc ┼ nothing
         │         alg ┼ SquaredSOCRiskExpr()
         │    mtx_sqrt ┼ EigenFallbackSquareRoot()
         │   ratio_alg ┼ SquareRootRatio()
         │      corner ┴ nothing
  window ┼ Int64: 20
     sca ┼ nothing
      pe ┼ EmpiricalPrior
         │           ce ┼ PortfolioOptimisersCovariance
         │              │   ce ┼ Covariance
         │              │      │    me ┼ SimpleExpectedReturns
         │              │      │       │   w ┴ nothing
         │              │      │    ce ┼ GeneralCovariance
         │              │      │       │   ce ┼ StatsBase.SimpleCovariance: StatsBase.SimpleCovariance(true)
         │              │      │       │    w ┴ nothing
         │              │      │   alg ┼ FullMoment()
         │              │      │     w ┴ nothing
         │              │   mp ┼ MatrixProcessing
         │              │      │     pdm ┼ Posdef
         │              │      │         │      alg ┼ UnionAll: NearestCorrelationMatrix.Newton
         │              │      │         │   kwargs ┴ @NamedTuple{}: NamedTuple()
         │              │      │      dn ┼ nothing
         │              │      │      dt ┼ nothing
         │              │      │     alg ┼ nothing
         │              │      │   order ┴ NTuple{4, Symbol}: (:pdm, :dn, :dt, :alg)
         │           me ┼ SimpleExpectedReturns
         │              │   w ┴ nothing
         │      horizon ┼ nothing
         │   fill_limit ┼ nothing
         │        x_src ┴ nothing
```

# Related

  - [`AbstractOnlineObjective`](@ref)
  - [`LogWealth`](@ref)
  - [`MirrorDescent`](@ref)
  - [`risk_gradient`](@ref)
  - [`expected_risk`](@ref)
"""
@concrete struct RiskLoss <: AbstractOnlineObjective
    """
    $(field_dict[:r])
    """
    r
    """
    The number of rows of the head's returns buffer that the loss reads.
    """
    window
    """
    $(field_dict[:sca])
    """
    sca
    """
    $(field_dict[:pe])
    """
    pe
    function RiskLoss(r::T1, window::T2, sca::T3,
                      pe::T4) where {T1 <: BaseRM_VecBaseRM, T2 <: Integer,
                                     T3 <: Option{<:Scalariser},
                                     T4 <: AbstractPriorEstimator}
        @argcheck(window >= 2, DomainError(window, "window must be at least 2"))
        path = returns_tracking_path(r)
        @argcheck(isnothing(path),
                  ArgumentError("a `RiskLoss` holds a `ReturnsTracking` at `$(tree_path(:r, something(path, "")))`, and the loss reads the rows of the head's buffer, which change at every step. A fixed series cannot follow them. Track the benchmark that the rows carry with `DataBenchmarkTracking`, or a benchmark portfolio with `WeightsTracking`, which reads the rows themselves."))
        assert_data_benchmark_prior(r, pe, :r, :RiskLoss)
        return new{T1, T2, T3, T4}(r, window, sca, pe)
    end
end
function RiskLoss(; r::BaseRM_VecBaseRM = Variance(), window::Integer = 20,
                  sca::Option{<:Scalariser} = nothing,
                  pe::AbstractPriorEstimator = EmpiricalPrior())::RiskLoss
    return RiskLoss(r, window, sca, pe)
end
"""
    reader_frames(obj::RiskLoss, path::AbstractString, refit::Bool) -> ReturnsFrames

Walk the readers of a [`RiskLoss`](@ref) for the group of the head that holds it.

The loss holds no source of its own. Its prior `pe` is the outermost reader of the window, so the walk counts it, and the readers inside the measures `r`, such as the prior of an uncertainty set, count too. The walk reads the refit rule of the loss's own prior, because a regression reader inside the loss reads that prior, see [`refits_regression`](@ref).

# Arguments

  - `obj`: The loss.
  - $(arg_dict[:frame_path])
  - $(arg_dict[:frame_refit]) The loss ignores it and reads the rule of its own prior.

# Returns

  - `fr::ReturnsFrames`: The frames that the loss adds to the group.

# Related

  - [`field_frames`](@ref)
  - [`group_frames`](@ref)
"""
function reader_frames(obj::RiskLoss, path::AbstractString, ::Bool)
    return field_frames(obj, path, refits_regression(obj.pe))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return a [`RiskLoss`](@ref) whose measure takes the Price-Adjusted Allocation `w` of the step.

`factory(obj.r, w)` advances the measure. A [`WeightsTracking`](@ref) benchmark or a [`TurnoverRiskMeasure`](@ref) reference that is not fixed takes `w`, and every other measure stays as it is. A rule calls this method before it reads the gradient, so the loss reads the step's book, as the turnover and the tracking error of a [`ProgrammeAllocationSet`](@ref) do. `window`, `sca` and `pe` pass through unchanged.

# Related

  - [`RiskLoss`](@ref)
  - [`loss_gradient`](@ref)
  - [`factory`](@ref)
"""
function factory(obj::RiskLoss, w::VecNum)::RiskLoss
    return rebuild_struct(obj, (; r = factory(obj.r, w)))
end
"""
    rows_needed(obj::LogWealth)
    rows_needed(obj::RiskLoss)
    rows_needed(alg::MirrorDescent)

Answers the number of rows that a first-order rule's objective reads at a step.

The rule answers the number of its objective as its own. Log wealth reads no rows, so its number is `0`. A Risk Loss reads its `window`.

# Related

  - [`AbstractOnlineObjective`](@ref)
  - [`MirrorDescent`](@ref)
"""
function rows_needed(::LogWealth)
    return 0
end
function rows_needed(obj::RiskLoss)
    return obj.window
end
"""
    loss_gradient(obj::LogWealth, u::AbstractVector, x::AbstractVector, rows)
    loss_gradient(obj::RiskLoss, u::AbstractVector, x::AbstractVector, rows)

Computes the gradient of the period's loss at the iterate `u`.

For [`LogWealth`](@ref) the gradient reads the price relative `x` alone. For a [`RiskLoss`](@ref) it reads `rows`, the rows that the head holds as a [`ReturnsResult`](@ref). The type docstrings state the two losses and their gradients.

# Algorithm

The [`LogWealth`](@ref) method returns `-x ./ dot(u, x)`. The [`RiskLoss`](@ref) method runs these steps.

 1. When `rows` is `nothing`, or holds fewer than two rows, return the zero vector.
 2. View the last `min(window, n)` of the `n` rows of `rows` with [`loss_window`](@ref).
 3. Fit the prior `pr` of the loss on that view, as a batch prior is fitted, on its returns and its Asset Panel. The prior reads its own source, so under `x_src = ExcessSource()` it reads `X - B`. The prior answers `NaN` at an asset outside its Coverage Universe.
 4. Read the Investable Mask of `pr`.
 5. Compute the gradient of the measure on that mask with [`investable_risk_gradient`](@ref), against the rows of the view. It is `NaN` at every other leg.

# Related

  - [`AbstractOnlineObjective`](@ref)
  - [`MirrorDescent`](@ref)
  - [`risk_gradient`](@ref)
"""
function loss_gradient(::LogWealth, u::AbstractVector, x::AbstractVector, ::Any)
    return -x ./ LinearAlgebra.dot(u, x)
end
function loss_gradient(obj::RiskLoss, u::AbstractVector, ::AbstractVector,
                       rows::Option{<:ReturnsResult})
    window = loss_window(obj, rows)
    if isnothing(window)
        return zeros(eltype(u), length(u))
    end
    pr = prior(obj.pe, window)
    return investable_risk_gradient(obj, u, pr, investable_mask(pr), window)
end
"""
    investable_risk_gradient(obj::RiskLoss, u::AbstractVector, pr::AbstractPriorResult, imsk::Nothing, rd::ReturnsResult)
    investable_risk_gradient(obj::RiskLoss, u::AbstractVector, pr::AbstractPriorResult, imsk::BitVector, rd::ReturnsResult)

Computes the gradient of a Risk Loss on the Investable Mask of its prior result.

A leg that the window does not cover gets `NaN`, the mark of an asset that the loss cannot price. The rule then leaves it out of the step, see [`investable_gradient`](@ref).

# Algorithm

The measure reads the rows `rd` that the prior is fitted on: each [`DataBenchmarkTracking`](@ref) of the measure binds to their benchmark with [`bind_data_benchmark`](@ref), after the view at the mask. The constructor of the loss refuses a data benchmark under a prior that states `x_src = ExcessSource()`, so a data benchmark meets only a prior of the raw rows.

[`resolve_ucs_measure`](@ref) resolves the bound measure against the prior, and it fits the uncertainty set of an [`UncertaintySetVariance`](@ref) or of an [`ArithmeticReturn`](@ref) on the rows `rd`, so the gradient is that of the worst case. An estimator of a set that draws samples draws them again at each step, unless it states a seed.

When the mask is `nothing`, every asset is priced, and the method returns [`risk_gradient`](@ref) of the resolved measure at `u`. Otherwise it runs these steps.

 1. Make the [`InvestableIndex`](@ref) `idx` of the mask. It holds the positions `idx.idx` of the assets on the mask.
 2. Make the vector `g` of the length of `u`, `NaN` at each entry.
 3. View the measure at `idx` with [`port_opt_view`](@ref). The view cuts a benchmark, a turnover reference or a moment that the measure holds to the legs on the mask.
 4. Bind the viewed measure to the rows viewed at the positions `idx.idx`.
 5. Resolve the bound measure against the prior and the rows viewed at the positions `idx.idx`, with [`resolve_ucs_measure`](@ref).
 6. Write [`risk_gradient`](@ref) of the resolved measure at the slice of `u` at `idx`, renormalised to sum to one with [`renormalised_view`](@ref), on the returns of the viewed prior, into `g[idx]`. So the gradient reads the book that the fund holds on the mask.

# Related

  - [`loss_gradient`](@ref)
  - [`risk_gradient`](@ref)
  - [`investable_mask`](@ref)
"""
function investable_risk_gradient(obj::RiskLoss, u::AbstractVector, pr::AbstractPriorResult,
                                  ::Nothing, rd::ReturnsResult)
    r = resolve_ucs_measure(bind_data_benchmark(obj.r, rd), pr, nothing, rd)
    return risk_gradient(r, u, pr.X; sca = obj.sca)
end
function investable_risk_gradient(obj::RiskLoss, u::AbstractVector, pr::AbstractPriorResult,
                                  imsk::BitVector, rd::ReturnsResult)
    idx = InvestableIndex(imsk)
    r = port_opt_view(obj.r, idx, pr.X)
    rd, pr = port_opt_view(rd, idx.idx), port_opt_view(pr, idx.idx)
    r = resolve_ucs_measure(bind_data_benchmark(r, rd), pr, nothing, rd)
    gr = risk_gradient(r, renormalised_view(u, idx.idx), pr.X; sca = obj.sca)
    g = fill(convert(eltype(gr), NaN), length(u))
    g[idx.idx] .= gr
    return g
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the state of a [`MirrorDescent`](@ref) rule between its updates.

The state holds the unmixed iterate, the Start Allocation that a restart returns to, the statistic of the schedule and the averages of the Gradient Transform. The mirror step reads and writes the iterate. The head plays the uniform mix of the iterate when `alpha` is positive, and the iterate itself otherwise. After a step that the loss cannot price everywhere, the head plays the iterate on the priced assets, renormalised, and the iterate keeps its weight at every other asset, see [`parked_iterate`](@ref).

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`MirrorDescent`](@ref)
  - [`AbstractPartialFitState`](@ref)
"""
@concrete struct MirrorDescentState <: AbstractPartialFitState
    """
    $(field_dict[:pf_n])
    """
    n
    """
    The unmixed iterate ``\\boldsymbol{w}_t``, over the full pinned universe. It sums to one.
    """
    u
    """
    The Start Allocation projected onto the Allocation Set, which a restart returns to.
    """
    w0
    """
    The schedule's statistic, or `nothing`.
    """
    s
    """
    The state of the Gradient Transform, or `nothing`.
    """
    gs
end
function merge_states(::MirrorDescentState, ::MirrorDescentState)
    return throw(ArgumentError("a `MirrorDescentState` is not merged on its own: it holds an iterate that is order-dependent, so the head's state refuses the merge, and the state of the rule follows it."))
end
function Base.copy(x::MirrorDescentState)
    return MirrorDescentState(x.n, copy(x.u), copy(x.w0), copy_column(x.s),
                              copy_gradient_state(x.gs))
end
function port_opt_view(x::MirrorDescentState, i, args...)
    return MirrorDescentState(x.n, renormalised_view(x.u, i), renormalised_view(x.w0, i),
                              schedule_state_view(x.s, i), gradient_state_view(x.gs, i))
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the Gradient Predictors, which give the hint of an optimistic step for the gradient of the next period.

A [`MirrorDescent`](@ref) rule with a `predictor` takes its second half-step along the hint ``M_{t+1}``.

# Interfaces

To implement a new predictor, subtype `AbstractGradientPredictor` and implement:

  - `predictor_state_seed(pred::AbstractGradientPredictor, w::AbstractVector)`: Returns the state that the predictor keeps on the Rule State before the first row, `nothing` by default. `w` is the Start Allocation, whose length and element type the state takes.
  - `predict_gradient!(pred::AbstractGradientPredictor, ps, obj::AbstractOnlineObjective, g::AbstractVector, v::AbstractVector, x::AbstractVector, xm::AbstractVector, rows, t::Integer) -> Tuple`: Returns the state of the predictor after the period, and the hint. The arguments are the objective `obj` of the rule, the gradient `g` of the period at the played allocation, the secondary iterate `v` that the second half-step starts from, the price relative `x` of the period as traded, the same relative `xm` after the uniform mix of the rule, the rows that the head holds through the period, and the period count `t`. `g` reads `xm`, and `xm` is `x` where the rule does not mix. A predictor that reads the relative as a price folds `x`. A predictor that evaluates the loss of the rule again reads `xm`, so the hint sees the loss that `g` saw.
  - `rows_needed(pred::AbstractGradientPredictor)`: The rows the predictor reads at a step, `0` by default.

A predictor whose state is not `nothing`, a vector or a Partial Fit State also implements:

  - `predictor_state_view(ps::MyPredictorState, i) -> MyPredictorState`: The state of the predictor, sliced to the assets `i`, as a copy.
  - `copy_predictor_state(ps::MyPredictorState) -> MyPredictorState`: A copy of the state of the predictor that shares no array with it.

The head's state already slices and copies a predictor state of the other three shapes.

# Related

  - [`LastGradient`](@ref)
  - [`MeanGradient`](@ref)
  - [`ForecastGradient`](@ref)
  - [`MirrorDescent`](@ref)
  - [`OptimisticMirrorDescentState`](@ref)
"""
abstract type AbstractGradientPredictor <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Takes one mirror-descent step on the period's gradient, then projects the result back onto the Allocation Set.

This is the first-order Online Selection Rule of the family. The step and the projection both use the divergence of the rule's Projection Geometry.

Each geometry gives a published rule.

  - Under [`EntropicProjection`](@ref) the step is the multiplicative update of Equation 3.3 of [helmbold1998](@cite), the exponentiated gradient. Its regret is ``O(\\sqrt{T \\log N})`` at ``\\eta = 2 r \\sqrt{2 \\log N / T}``, when every price relative is at least ``r`` times the largest one of its period (Theorem 4.1 of [helmbold1998](@cite)).
  - Under [`EuclideanProjection`](@ref) the step is additive, and the projection onto the simplex follows it. This is the greedy projection of Algorithm 1 of [zinkevich2003](@cite), with regret ``O(\\sqrt{T})`` at ``\\eta_t = 1 / \\sqrt{t}`` (Theorem 1). It is also the gradient projection of Equation 5 of [helmbold1997](@cite), except that [helmbold1997](@citet) assume the projection and do not enforce it.
  - Under [`TsallisProjection`](@ref) and [`LogBarrierProjection`](@ref) the step is the barrier step of Section 3 of [abernethy2015](@cite), of Section 3.2 of [zimmertseldin2021](@cite) and of Section 7 of [orseau2017](@cite). On the default set each projection is a scalar root.

The Euclidean map admits every Allocation Set the head admits. The other three maps are defined on the positive orthant, so they refuse a set with a negative lower bound. The tuned rates of the theorems need the horizon, which an online rule does not know, so the library states them as formulas only. The anytime rates are [`InverseSquareRootRate`](@ref), [`SelfConfidentRate`](@ref) and [`DoublingTrickRate`](@ref), on `eta`.

`alpha` is the uniform mix of Theorem 4.2 of [helmbold1998](@cite). The update reads the mixed price relatives at the unmixed iterate, and the head plays the mix of the new iterate. [`mixed_relatives`](@ref) states how the mix scales to the price relatives of [helmbold1998](@cite), which have a period maximum of one. The state of the rule holds the unmixed iterate, so the rule never inverts the mix. At `alpha = 0` the played allocation is the iterate, and the rule is the plain step. The mix is a convex shift and not a projection, so every geometry admits it. The theorem, ``O(T^{3/4})`` regret at ``\\alpha = (N^2 \\log N / (8 T))^{1/4}`` with no lower bound on the price relatives, holds under the entropic map. The doubling trick of Corollary 4.3 of [helmbold1998](@cite) sets ``\\alpha`` and ``\\eta`` per stage, and its share takes precedence over `alpha`. The rule plays the Start Allocation unmixed in the first period, as every rule does.

The mix lies in the Allocation Set when the uniform allocation does. Otherwise [`reprojection`](@ref) projects it onto the set again, in the rule's geometry. A bounded set that excludes the uniform allocation, a turnover ceiling and a MIP kind are such sets. On the default set the reprojection costs nothing.

A schedule can name a restart. The update of that period then returns the Start Allocation, re-entered onto the set from the book the fund holds by [`reprojection`](@ref). The update puts the statistic of the schedule back at its seed, and the averages of the Gradient Transform restart with it. The period count stays, because the stages are cumulative.

The rule can also serve inside a mixture. As the weighting of an [`ExpertMixture`](@ref), it moves the weight over the experts on their period returns. As an expert of a mixture under [`BlendPoint`](@ref), the rule reads its gradient at the blend that the mixture played, and steps from its own iterate. The last slot of [`online_update!`](@ref) hands it that Gradient Point. This is the shared gradient of Algorithm 4 of [zhang2018ader](@cite). The meta-algorithm of [zhao2020sword](@cite) also reads the gradient at the blend, as the linearised loss of its Equation 13. Each of its experts reads the gradient at its own iterate. On the head, and under [`OwnPoint`](@ref), the point is the iterate.

`obj` is the loss. [`LogWealth`](@ref) is the loss of every rule above. A [`RiskLoss`](@ref) is a risk measure over the last `window` rows the head holds. The rule reads as many rows as its objective. Only the log-wealth gradient reads the mixed price relatives, because a risk measure reads returns and not price relatives. The mix of the played allocation applies under both. An objective can price a part of the universe alone, as a [`RiskLoss`](@ref) does under a time-varying panel. The step, the projection and the mix then run on the priced assets, and the book holds a zero at every other one.

`predictor` makes the step optimistic. With a Gradient Predictor, the rule is the optimistic mirror descent (OMD) of [rakhlin2013colt](@cite) and [rakhlin2013nips](@cite). With a fixed rate and the last gradient as the hint, it is the algorithm of [chiang2012](@citet). Each period then takes two half-steps in the rule's geometry, and the second one follows the predictor's hint for the gradient of the next period. The state of the rule is then an [`OptimisticMirrorDescentState`](@ref), which holds two iterates. The secondary iterate is where the step of the next period starts, and the played allocation is one hint step ahead of it. At `predictor = nothing` the rule takes the plain step, and its state is a [`MirrorDescentState`](@ref).

The optimistic step reads two gradients a period, so it applies no Gradient Transform, `grad = nothing`. A transform keeps a state that one gradient writes each period. The optimistic rule needs as many rows as the larger of the objective and the predictor. A schedule on `eta` counts the periods of the rule and reads its state, and [`HintResidualRate`](@ref) is the schedule that reads the hint residuals there.

# Mathematical definition

```math
\\begin{align}
\\tilde{\\boldsymbol{x}}_t &= \\left(1 - \\frac{\\alpha}{N}\\right) \\boldsymbol{x}_t + \\frac{\\alpha}{N} \\max_i x_{t, i} \\boldsymbol{1}\\,, \\\\
\\boldsymbol{w}_{t+1} &= \\underset{\\boldsymbol{w} \\in \\mathcal{W}}{\\arg\\min} \\; \\eta_t \\langle \\hat{\\boldsymbol{g}}_t, \\boldsymbol{w} \\rangle + D_\\Psi(\\boldsymbol{w}, \\boldsymbol{w}_t) = \\mathrm{Proj}_\\Psi\\left( \\nabla \\Psi^* \\left( \\nabla \\Psi(\\boldsymbol{w}_t) - \\eta_t \\hat{\\boldsymbol{g}}_t \\right) \\right)\\,, \\\\
\\tilde{\\boldsymbol{w}}_{t+1} &= (1 - \\alpha) \\boldsymbol{w}_{t+1} + \\frac{\\alpha}{N} \\boldsymbol{1}\\,.
\\end{align}
```

Where:

  - $(math_dict[:x_t_rel])
  - ``x_{t, i}``: Price relative of asset ``i`` in period ``t``.
  - ``\\tilde{\\boldsymbol{x}}_t``: Mixed price relative vector of period ``t``. The log-wealth gradient reads it in place of ``\\boldsymbol{x}_t``.
  - $(math_dict[:alpha_mix])
  - $(math_dict[:N])
  - ``\\boldsymbol{1}``: Vector of ones.
  - $(math_dict[:w_t_iter])
  - $(math_dict[:ghat_t]) It is the Gradient Transform of ``\\boldsymbol{g}_t``, the gradient of the loss.
  - $(math_dict[:eta_t_lr])
  - $(math_dict[:W_aset])
  - $(math_dict[:Psi_pot])
  - $(math_dict[:D_Psi_breg])
  - ``\\Psi^*``: Convex conjugate of ``\\Psi``.
  - ``\\mathrm{Proj}_\\Psi``: Projection onto ``\\mathcal{W}`` in the divergence ``D_\\Psi``.
  - ``\\tilde{\\boldsymbol{w}}_{t+1}``: Allocation the head plays in period ``t + 1``.

Under the entropic map the step is ``w_{t+1, i} \\propto w_{t, i} \\exp(-\\eta_t \\hat{g}_{t, i})``. Under the Euclidean map it is ``\\mathrm{Proj}_{\\mathcal{W}}(\\boldsymbol{w}_t - \\eta_t \\hat{\\boldsymbol{g}}_t)``. At ``\\alpha = 0``, ``\\tilde{\\boldsymbol{x}}_t = \\boldsymbol{x}_t`` and ``\\tilde{\\boldsymbol{w}}_{t+1} = \\boldsymbol{w}_{t+1}``.

With a `predictor`, the rule takes two half-steps each period.

```math
\\begin{align}
\\boldsymbol{v}_{t+1} &= \\underset{\\boldsymbol{v} \\in \\mathcal{W}}{\\arg\\min} \\; \\eta_t \\langle \\boldsymbol{g}_t, \\boldsymbol{v} \\rangle + D_\\Psi(\\boldsymbol{v}, \\boldsymbol{v}_t)\\,, \\\\
\\boldsymbol{w}_{t+1} &= \\underset{\\boldsymbol{w} \\in \\mathcal{W}}{\\arg\\min} \\; \\eta_{t+1} \\langle M_{t+1}, \\boldsymbol{w} \\rangle + D_\\Psi(\\boldsymbol{w}, \\boldsymbol{v}_{t+1})\\,.
\\end{align}
```

Where:

  - $(math_dict[:v_t_sec])
  - $(math_dict[:g_t_loss]) The rule takes it at ``\\boldsymbol{w}_t``. Under [`LogWealth`](@ref) it is ``-\\tilde{\\boldsymbol{x}}_t / \\langle \\boldsymbol{w}_t, \\tilde{\\boldsymbol{x}}_t \\rangle``.
  - $(math_dict[:M_t_hint])
  - $(math_dict[:t_period])
  - $(math_dict[:dual_norm_geo])

Here ``\\boldsymbol{w}_{t+1}`` is the played allocation before the uniform mix. The rates follow equation (1) of [rakhlin2013nips](@cite), which forms ``\\boldsymbol{w}_{t+1}`` at ``\\eta_{t+1}``. A fixed rate is one rate for both half-steps. Under the zero hint the second half-step returns ``\\boldsymbol{v}_{t+1}``, so the rule is the plain step.

For a fixed rate ``\\eta`` and a comparator ``\\boldsymbol{w}^*`` with ``D_\\Psi(\\boldsymbol{w}^*, \\boldsymbol{v}_1) \\leq R^2``, Lemma 1 of [rakhlin2013nips](@cite), with its equation (3) at ``\\rho = \\eta``, bounds the regret by ``\\eta^{-1} R^2 + \\tfrac{\\eta}{2} \\sum_t \\lVert \\boldsymbol{g}_t - M_t \\rVert_*^2``. At the rate tuned to the residual sum, the bound is ``O(\\sqrt{\\sum_t \\lVert \\boldsymbol{g}_t - M_t \\rVert_*^2})``. The residual sum is the path length of the gradients under [`LastGradient`](@ref), and the spread of the gradients about their mean bounds it under [`MeanGradient`](@ref). [rakhlin2013colt](@citet) state that a hint that misses keeps the bound of mirror descent up to a constant, for hints no larger than the gradients in the dual norm. [`HintResidualRate`](@ref) on `eta` is the adaptive rate of [rakhlin2013nips](@cite).

# Algorithm

[`online_update!`](@ref) runs these steps at the period's row `x`. The Gradient Point `point` is the iterate when it is `nothing`, the default. `st` is the state of the rule, the [`MirrorDescentState`](@ref) that the rule keeps from one update to the next.

 1. Set the period `t = st.n + 1`, and the Price-Adjusted Allocation `wh` of the book `w` after the row.
 2. When the schedule names a restart at `t`, re-enter the Start Allocation `st.w0` onto the set from `wh` with [`reprojection`](@ref), on the assets that the loss prices. Put the statistic of the schedule and the state of the Gradient Transform back at their seeds, keep `t`, and return that allocation. Stop.
 3. When the schedule reads the period's row, write its statistic from `w` and `x`.
 4. Read the rate `eta` and the share `alpha` of period `t`. A schedule's share takes precedence over the field `alpha`.
 5. Mix the price relatives into `xm` with [`mixed_relatives`](@ref).
 6. Resolve the loss against `wh` with [`factory`](@ref), so that a benchmark or a turnover reference of a [`RiskLoss`](@ref) that is not fixed takes `wh`. Take the gradient `g` of that loss at `point`, from `xm` and the head's `rows`, and its Investable Mask `imsk`, with [`investable_gradient`](@ref).
 7. Transform `g` with the Gradient Transform, which updates its state.
 8. Take the mirror step `q` from the iterate `st.u`, reduced to the mask with [`investable_book`](@ref), on `eta` times the transformed gradient.
 9. Project `q` onto the set from `wh` at the mask, which gives `u`. The new iterate is `u`, with the weight that `st.u` keeps at an asset outside the mask, through [`parked_iterate`](@ref).
10. When the schedule reads the past alone, write its statistic from `w` and `x`.
11. Form the played allocation from `u` with [`played_allocation`](@ref), on the mask. When `alpha` is positive, project it with [`reprojection`](@ref).
12. Return the new state and the played allocation.

With a `predictor`, the update runs these steps instead. The Gradient Point `point` is the unmixed played iterate `st.u` when it is `nothing`, the default. `st` is then an [`OptimisticMirrorDescentState`](@ref).

 1. Set the period `t = st.n + 1`, and form the Price-Adjusted Allocation `wh` of the book `w` after the row.
 2. When the schedule of `eta` names a restart at `t`, re-enter the Start Allocation `st.w0` onto the set from `wh` with [`reprojection`](@ref), on the assets that the loss prices. Put both iterates at that allocation, and the states of the schedule and the predictor at their seeds, keep `t`, and return that allocation. Stop.
 3. When the schedule reads the period's row before the rate, write its statistic from `w` and `x`.
 4. Read the rate `eta` and the share `alpha` of period `t`.
 5. Mix the price relatives into `xm` with [`mixed_relatives`](@ref).
 6. Resolve `obj` against `wh` with [`factory`](@ref). Take the gradient `g` of that objective at `point`, from `xm` and the head's `rows`, with [`loss_gradient`](@ref), and its Investable Mask `imsk`, with [`investable_gradient`](@ref).
 7. Take the first half-step from the secondary iterate `st.v` on `eta .* g` with [`half_step`](@ref), at the mask, which gives `v`. The new secondary iterate is `v`, with the weight that `st.v` keeps at an asset outside the mask, through [`parked_iterate`](@ref).
 8. Form the hint `m` and the state `ps` of the predictor with [`predict_gradient!`](@ref), from the resolved objective, `g`, `v`, `x` and `xm`. Put a zero in `m` at each asset that the hint cannot price, with [`investable_gradient`](@ref). The hint does not change the mask of the step, which stays `imsk`.
 9. Measure the residual `r` of `g` against the last hint `st.m` with [`hint_residual`](@ref), and shift the residual sums into `res`.
10. When the schedule reads the past alone, write its statistic `s` from `w` and `x`.
11. Read the rate of period `t + 1` from a state of the rule that holds the period's row. Take the second half-step from `v` on that rate times `m`, at `imsk`, which gives the unmixed played iterate `u`.
12. Form the played allocation from `u` with [`played_allocation`](@ref), on `imsk`. When `alpha` is positive, project it with [`reprojection`](@ref).
13. Return the new state and the played allocation.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    MirrorDescent(;
        eta::Union{Real, AbstractLearningRateSchedule} = 0.05,
        proj::Union{EuclideanProjection, EntropicProjection, TsallisProjection, LogBarrierProjection} = EntropicProjection(),
        alpha::Real = 0,
        obj::AbstractOnlineObjective = LogWealth(),
        grad::Option{<:AbstractGradientTransform} = nothing,
        predictor::Option{<:AbstractGradientPredictor} = nothing
    ) -> MirrorDescent

Keywords correspond to the struct's fields. The `proj` slot takes only the geometries whose projection onto the default set is a scalar root. [`ExponentiatedGradient`](@ref) fills it with the entropic map, and [`GradientProjection`](@ref) with the Euclidean map.

## Validation

  - If `eta` is a number: `eta > 0`. A `DomainError` is thrown otherwise.
  - `0 <= alpha < 1`. A `DomainError` is thrown otherwise.
  - If `predictor` is not `nothing`: `grad` is `nothing`. An `ArgumentError` is thrown otherwise.

## View parameters

[`port_opt_view`](@ref) takes the view of `predictor` at the selected assets and carries the rest unchanged.

# Examples

```jldoctest
julia> MirrorDescent()
MirrorDescent
        eta ┼ Float64: 0.05
       proj ┼ EntropicProjection()
      alpha ┼ Int64: 0
        obj ┼ LogWealth()
       grad ┼ nothing
  predictor ┴ nothing
```

# Related

  - [`AbstractOnlinePortfolioSelectionAlgorithm`](@ref)
  - [`OnlinePortfolioSelection`](@ref)
  - [`ExponentiatedGradient`](@ref)
  - [`GradientProjection`](@ref)
  - [`MirrorDescentState`](@ref)
  - [`OptimisticMirrorDescentState`](@ref)
  - [`AbstractLearningRateSchedule`](@ref)
  - [`AbstractGradientTransform`](@ref)
  - [`AbstractGradientPredictor`](@ref)
  - [`HintResidualRate`](@ref)
  - [`port_opt_view`](@ref)

# References

  - $(ref_dict[:helmbold1998]) Section 3, Equation 3.3. Section 4, Theorems 4.1 and 4.2, Corollary 4.3.
  - $(ref_dict[:helmbold1997]) Section 3, Equation 5.
  - $(ref_dict[:zinkevich2003]) Algorithm 1, Theorem 1.
  - $(ref_dict[:abernethy2015]) Section 3.
  - $(ref_dict[:zimmertseldin2021]) Section 3.2.
  - $(ref_dict[:orseau2017]) Section 7.
  - $(ref_dict[:zhang2018ader]) Section 3.4, Equation 12, Algorithms 3 and 4.
  - $(ref_dict[:zhao2020sword]) Section 2.3, Equation 13.
  - $(ref_dict[:rakhlin2013colt]) Section 2.2, Lemma 3.
  - $(ref_dict[:rakhlin2013nips]) Section 2, Equation 1, Lemma 1 and Corollary 2.
  - $(ref_dict[:chiang2012]) Algorithm 1 in Section 3.
"""
@concrete struct MirrorDescent <: AbstractOnlinePortfolioSelectionAlgorithm
    """
    The learning rate, a number or a Learning-Rate Schedule. A larger rate reacts faster and is less stable.
    """
    eta
    """
    $(field_dict[:proj])
    """
    proj
    """
    The uniform-mix share, in `[0, 1)`. At `0` the rule takes the plain step.
    """
    alpha
    """
    The objective whose gradient the rule reads, log wealth or a Risk Loss over the head's rows.
    """
    obj
    """
    The Gradient Transform applied before the mirror step, or `nothing` to apply none.
    """
    grad
    """
    The Gradient Predictor whose hint the second half-step of the optimistic step follows, or `nothing` for the plain step.
    """
    predictor
    function MirrorDescent(eta::T1, proj::T2, alpha::T3, obj::T4, grad::T5,
                           predictor::T6) where {T1 <:
                                                 Union{Real, AbstractLearningRateSchedule},
                                                 T2 <: Union{EuclideanProjection,
                                                             EntropicProjection,
                                                             TsallisProjection,
                                                             LogBarrierProjection},
                                                 T3 <: Real, T4 <: AbstractOnlineObjective,
                                                 T5 <: Option{<:AbstractGradientTransform},
                                                 T6 <: Option{<:AbstractGradientPredictor}}
        if isa(eta, Real)
            @argcheck(eta > zero(eta), DomainError(eta, "eta must be positive"))
        end
        @argcheck(zero(alpha) <= alpha < one(alpha),
                  DomainError(alpha, "alpha must be in [0, 1)"))
        if !isnothing(predictor)
            @argcheck(isnothing(grad),
                      ArgumentError("the optimistic step applies no Gradient Transform: a `$(typeof(grad).name.name)` keeps a state written once a period from one gradient, and the optimistic step reads two. Use `grad = nothing`, or `predictor = nothing`."))
        end
        return new{T1, T2, T3, T4, T5, T6}(eta, proj, alpha, obj, grad, predictor)
    end
end
function MirrorDescent(; eta::Union{Real, AbstractLearningRateSchedule} = 0.05,
                       proj::Union{EuclideanProjection, EntropicProjection,
                                   TsallisProjection, LogBarrierProjection} = EntropicProjection(),
                       alpha::Real = 0, obj::AbstractOnlineObjective = LogWealth(),
                       grad::Option{<:AbstractGradientTransform} = nothing,
                       predictor::Option{<:AbstractGradientPredictor} = nothing)::MirrorDescent
    return MirrorDescent(eta, proj, alpha, obj, grad, predictor)
end
function port_opt_view(alg::MirrorDescent, i, args...)
    return rebuild_struct(alg, (; predictor = port_opt_view(alg.predictor, i, args...)))
end
function rule_state_seed(alg::MirrorDescent, w::AbstractVector,
                         ::Option{<:AbstractAllocationSet} = nothing)
    return MirrorDescentState(0, copy(w), copy(w), schedule_state_seed(alg.eta, w),
                              gradient_state_seed(alg.grad, w))
end
"""
    played_allocation(u::AbstractVector, alpha::Real, imsk::Nothing = nothing)
    played_allocation(u::AbstractVector, alpha::Real, imsk::BitVector)

Forms the allocation that a [`MirrorDescent`](@ref) rule plays from its iterate.

At `alpha = 0` the function returns a copy of the iterate `u`. With an Investable Mask `imsk`, the uniform allocation is the one over the assets of the mask, and ``N`` is their number.

# Mathematical definition

```math
\\begin{align}
\\tilde{\\boldsymbol{w}} &= (1 - \\alpha) \\boldsymbol{w} + \\frac{\\alpha}{N} \\boldsymbol{1}\\,.
\\end{align}
```

Where:

  - ``\\tilde{\\boldsymbol{w}}``: Played allocation.
  - ``\\boldsymbol{w}``: Iterate of the rule.
  - $(math_dict[:alpha_mix])
  - $(math_dict[:N])
  - ``\\boldsymbol{1}``: Vector of ones.

# Related

  - [`MirrorDescent`](@ref)
"""
function played_allocation(u::AbstractVector, alpha::Real, ::Nothing = nothing)
    if iszero(alpha)
        return copy(u)
    end
    return (1 - alpha) .* u .+ alpha / length(u)
end
function played_allocation(u::AbstractVector, alpha::Real, imsk::BitVector)
    return (1 - alpha) .* u .+ (alpha / count(imsk)) .* imsk
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Mixes the price relatives that a [`MirrorDescent`](@ref) rule's update reads under the uniform mix `alpha`.

At `alpha = 0` the function returns `x` itself.

Theorem 4.2 of [helmbold1998](@cite) states the mix for price relatives with a period maximum of one, ``(1 - \\alpha / N) \\boldsymbol{x} / \\max_i x_i + (\\alpha / N) \\boldsymbol{1}``. Every reader of the mixed vector, the gradient of the log-wealth loss and the hint residual, gives the same result at every scale of the vector. So the function scales the floor to the period's maximum, and does not scale the price relatives down to one.

The mix of the raw price relatives with an unscaled floor is a different step, outside the proof of the theorem. Take the exponentiated gradient at the default rate and ``\\alpha = 0.2``, over the price relatives `1 .+ 0.02 .* randn(StableRNG(7), 60, 4)`. The two steps then give played allocations that differ by at most ``2.6 \\times 10^{-6}``. From the uniform allocation, over one period in which the first of four assets rises by half and the others stay flat, they differ by ``7.0 \\times 10^{-5}``.

# Mathematical definition

```math
\\begin{align}
\\tilde{\\boldsymbol{x}} &= \\left(1 - \\frac{\\alpha}{N}\\right) \\boldsymbol{x} + \\frac{\\alpha}{N} \\max_i x_i \\boldsymbol{1}\\,.
\\end{align}
```

Where:

  - ``\\tilde{\\boldsymbol{x}}``: Mixed price relative vector.
  - ``\\boldsymbol{x}``: Price relative vector of the period.
  - ``x_i``: Price relative of asset ``i``.
  - $(math_dict[:alpha_mix])
  - $(math_dict[:N])
  - ``\\boldsymbol{1}``: Vector of ones.

The result is ``\\max_i x_i`` times the mix of [helmbold1998](@cite).

# Related

  - [`MirrorDescent`](@ref)
  - [`played_allocation`](@ref)

# References

  - $(ref_dict[:helmbold1998]) Section 4, Theorem 4.2.
"""
function mixed_relatives(x::AbstractVector, alpha::Real)
    if iszero(alpha)
        return x
    end
    N = length(x)
    return (1 - alpha / N) .* x .+ (alpha / N) * maximum(x)
end
function rows_needed(alg::MirrorDescent)
    return rows_needed(alg.obj)
end
# The gradient is read at `point`: the rule's own unmixed iterate when it is `nothing`, on the
# head and under `OwnPoint`, and the mixture's played blend under `BlendPoint`.
function online_update!(alg::MirrorDescent, st::MirrorDescentState, w::AbstractVector,
                        x::AbstractVector, rows, set::AbstractAllocationSet,
                        point::Option{<:AbstractVector} = nothing)
    t = st.n + 1
    wh = price_adjusted_allocation(w, x)
    obj = factory(alg.obj, wh)
    if restart(alg.eta, t)
        # The period count survives the restart: the schedule's stages are cumulative. The
        # start re-enters the set from the book the fund holds, as it entered at the seed,
        # on the assets that the loss prices.
        imsk = loss_mask(obj, st.u, x, rows)
        u0 = reprojection(alg.proj, set, investable_book(st.w0, imsk), wh, imsk)
        return MirrorDescentState(t, parked_iterate(st.w0, u0, imsk), st.w0,
                                  schedule_state_seed(alg.eta, st.w0),
                                  gradient_state_seed(alg.grad, st.w0)), copy(u0)
    end
    # A schedule that chooses the rate from the period's row writes its statistic here, and
    # every other one after the step; the state that `learning_rate` reads holds the answer.
    st = MirrorDescentState(st.n, st.u, st.w0, statistic_before_rate(alg.eta, st.s, w, x),
                            st.gs)
    eta = learning_rate(alg.eta, t, st)
    alpha = mixing_share(alg.eta, t, alg.alpha)
    xm = mixed_relatives(x, alpha)
    g, imsk = investable_gradient(loss_gradient(obj, something(point, st.u), xm, rows))
    gs, gt = transform_gradient!(alg.grad, st.gs, g)::Tuple
    q = mirror_step(alg.proj, investable_book(st.u, imsk), eta .* gt)
    u = project(alg.proj, set, q, wh, imsk)
    s = statistic_after_step(alg.eta, st.s, w, x)
    played = played_allocation(u, alpha, imsk)
    return MirrorDescentState(t, parked_iterate(st.u, u, imsk), st.w0, s, gs),
           iszero(alpha) ? played : reprojection(alg.proj, set, played, wh, imsk)
end
"""
    reprojection(proj::AbstractProjectionGeometry, set::BoundedAllocationSet, q::AbstractVector, w::AbstractVector, imsk::Option{BitVector} = nothing)
    reprojection(proj::AbstractProjectionGeometry, set::AbstractAllocationSet, q::AbstractVector, w::AbstractVector, imsk::Option{BitVector} = nothing)

Projects onto the head's Allocation Set an allocation that a [`MirrorDescent`](@ref) rule plays without a step to it.

There are two such allocations. One is the uniform mix of the iterate under `alpha`. The other is the Start Allocation that a restart of a Learning-Rate Schedule returns to. Either can lie outside the set. The mix does when the set excludes the uniform allocation. The start does when a turnover ceiling or a MIP kind excludes it from the book the fund now holds. So the head projects them again, in the rule's own geometry, as an [`ExpertMixture`](@ref) projects its blend with [`blend_projection`](@ref).

On a [`BoundedAllocationSet`](@ref), the function returns an allocation inside the bounds unchanged, so the default set costs nothing. On every other set the projection is a programme, and a rule with a positive `alpha` solves two programmes per period. With an Investable Mask, the function projects `q` at the mask on every set.

# Arguments

  - `proj`: The rule's geometry.
  - `set`: The set, resolved.
  - `q`: The allocation to play.
  - `w`: The Price-Adjusted Allocation the step trades from.
  - `imsk`: The Investable Mask of the step, or `nothing`.

# Returns

  - `w'::AbstractVector`: `q` itself on a bounded set it lies in, its projection at the mask otherwise.

# Related

  - [`project`](@ref)
  - [`blend_projection`](@ref)
  - [`played_allocation`](@ref)
"""
function reprojection(proj::AbstractProjectionGeometry, set::BoundedAllocationSet,
                      q::AbstractVector, w::AbstractVector,
                      imsk::Option{BitVector} = nothing)
    wb = set.wb
    inside = isnothing(imsk) && all(wb.lb .<= q .<= wb.ub)
    return inside ? q : project(proj, set, q, w, imsk)
end
function reprojection(proj::AbstractProjectionGeometry, set::AbstractAllocationSet,
                      q::AbstractVector, w::AbstractVector,
                      imsk::Option{BitVector} = nothing)
    return project(proj, set, q, w, imsk)
end
"""
    ExponentiatedGradient(; eta::Union{Real, AbstractLearningRateSchedule} = 0.05, alpha::Real = 0, obj::AbstractOnlineObjective = LogWealth(), grad::Option{<:AbstractGradientTransform} = nothing, predictor::Option{<:AbstractGradientPredictor} = nothing)

Builds the exponentiated gradient, a [`MirrorDescent`](@ref) rule under [`EntropicProjection`](@ref) (EG). It is the rule of Equation 3.3 of [helmbold1998](@cite). [helmbold1997](@citet) derive the same update for mixture estimation, as Equation 6 of that work.

The rule moves weight towards the assets that just did well. Its regret is ``O(\\sqrt{T \\log N})`` at a rate tuned to the horizon (Theorem 4.1 of [helmbold1998](@cite)), and under the uniform mix `alpha` with the doubling trick it is universal (Corollary 4.3). The default rate is the rate ``0.05`` of [helmbold1998](@cite). In Section 5.2 of [helmbold1998](@cite), rates from ``0.01`` to ``0.15`` all do well, and a rate above one loses money on the two-stock example. As the weighting of an [`ExpertMixture`](@ref), the rule takes the online gradient step over the vector of expert returns.

With a `predictor`, the rule takes the optimistic step of [`MirrorDescent`](@ref). Under [`LastGradient`](@ref) it is the entropic form of the algorithm of [chiang2012](@citet).

# Mathematical definition

Under [`LogWealth`](@ref), at `alpha = 0` and with no Gradient Transform,

```math
\\begin{align}
w_{t+1, i} &= \\frac{w_{t, i} \\exp(\\eta_t x_{t, i} / \\langle \\boldsymbol{w}_t, \\boldsymbol{x}_t \\rangle)}{\\sum_j w_{t, j} \\exp(\\eta_t x_{t, j} / \\langle \\boldsymbol{w}_t, \\boldsymbol{x}_t \\rangle)}\\,.
\\end{align}
```

Where:

  - ``w_{t, i}``: Weight of asset ``i`` in the iterate of period ``t``.
  - ``x_{t, i}``: Price relative of asset ``i`` in period ``t``.
  - $(math_dict[:w_t_iter])
  - $(math_dict[:x_t_rel])
  - $(math_dict[:eta_t_lr])

The normalisation is the entropic projection onto the simplex.

# Examples

```jldoctest
julia> ExponentiatedGradient()
MirrorDescent
        eta ┼ Float64: 0.05
       proj ┼ EntropicProjection()
      alpha ┼ Int64: 0
        obj ┼ LogWealth()
       grad ┼ nothing
  predictor ┴ nothing
```

# Related

  - [`MirrorDescent`](@ref)
  - [`GradientProjection`](@ref)
  - [`EntropicProjection`](@ref)

# References

  - $(ref_dict[:helmbold1998]) Section 3, Equation 3.3. Section 4, Theorem 4.1, Corollary 4.3. Section 5.2.
  - $(ref_dict[:helmbold1997]) Section 3, Equation 6.
  - $(ref_dict[:chiang2012]) Algorithm 1 in Section 3, Section 4.2.
"""
function ExponentiatedGradient(; eta::Union{Real, AbstractLearningRateSchedule} = 0.05,
                               alpha::Real = 0, obj::AbstractOnlineObjective = LogWealth(),
                               grad::Option{<:AbstractGradientTransform} = nothing,
                               predictor::Option{<:AbstractGradientPredictor} = nothing)::MirrorDescent
    return MirrorDescent(; eta = eta, proj = EntropicProjection(), alpha = alpha, obj = obj,
                         grad = grad, predictor = predictor)
end
"""
    GradientProjection(; eta::Union{Real, AbstractLearningRateSchedule} = 0.05, alpha::Real = 0, obj::AbstractOnlineObjective = LogWealth(), grad::Option{<:AbstractGradientTransform} = nothing, predictor::Option{<:AbstractGradientPredictor} = nothing)

Builds the gradient projection, a [`MirrorDescent`](@ref) rule under [`EuclideanProjection`](@ref) (GP, OGD). It is the rule of Equation 5 of [helmbold1997](@cite).

On the simplex this is the greedy projection of Algorithm 1 of [zinkevich2003](@cite). [helmbold1997](@citet) subtract the mean of the gradient to keep the budget, and assume that the weights stay non-negative (Section 4.2). The projection keeps the budget and enforces the sign. The regret is ``O(\\sqrt{T})`` at ``\\eta_t = 1 / \\sqrt{t}`` (Theorem 1 of [zinkevich2003](@cite)), and [`InverseSquareRootRate`](@ref) is the anytime rate. Neither [helmbold1997](@cite) nor [zinkevich2003](@cite) states a rate for the portfolio problem, so the default is the rate of [`ExponentiatedGradient`](@ref).

With a `predictor`, the rule takes the optimistic step of [`MirrorDescent`](@ref). Under [`LastGradient`](@ref) it is the Euclidean form of the algorithm of [chiang2012](@citet).

# Mathematical definition

Under [`LogWealth`](@ref), at `alpha = 0` and with no Gradient Transform,

```math
\\begin{align}
\\boldsymbol{w}_{t+1} &= \\mathrm{Proj}_{\\mathcal{W}}\\left( \\boldsymbol{w}_t + \\eta_t \\frac{\\boldsymbol{x}_t}{\\langle \\boldsymbol{w}_t, \\boldsymbol{x}_t \\rangle} \\right)\\,.
\\end{align}
```

Where:

  - $(math_dict[:w_t_iter])
  - $(math_dict[:x_t_rel])
  - $(math_dict[:eta_t_lr])
  - $(math_dict[:Proj_W_euclid])

On the simplex, the projection sets to zero every entry that the step leaves below the projection's threshold.

# Examples

```jldoctest
julia> GradientProjection()
MirrorDescent
        eta ┼ Float64: 0.05
       proj ┼ EuclideanProjection()
      alpha ┼ Int64: 0
        obj ┼ LogWealth()
       grad ┼ nothing
  predictor ┴ nothing
```

# Related

  - [`MirrorDescent`](@ref)
  - [`ExponentiatedGradient`](@ref)
  - [`EuclideanProjection`](@ref)

# References

  - $(ref_dict[:helmbold1997]) Section 3, Equation 5. Section 4.2, Theorem 3.
  - $(ref_dict[:zinkevich2003]) Algorithm 1, Theorem 1.
  - $(ref_dict[:chiang2012]) Algorithm 1 in Section 3, Section 4.1.
"""
function GradientProjection(; eta::Union{Real, AbstractLearningRateSchedule} = 0.05,
                            alpha::Real = 0, obj::AbstractOnlineObjective = LogWealth(),
                            grad::Option{<:AbstractGradientTransform} = nothing,
                            predictor::Option{<:AbstractGradientPredictor} = nothing)::MirrorDescent
    return MirrorDescent(; eta = eta, proj = EuclideanProjection(), alpha = alpha,
                         obj = obj, grad = grad, predictor = predictor)
end
"""
    EGE(; eta::Union{Real, AbstractLearningRateSchedule} = 0.05, gamma1::Real = 0.99, debias::Option{<:AbstractZeroStartDebias} = nothing, alpha::Real = 0)

Builds the exponentiated gradient with the momentum of an exponential moving average, [`ExponentiatedGradient`](@ref) under [`GradientMomentum`](@ref) (EGE).

This is the EGE of Equation 7 of [li2022egm](@cite). Section 5.5.1 of [li2022egm](@cite) takes the rate ``2 r \\sqrt{2 \\log N / T}`` of Theorem 4.1 of [helmbold1998](@cite), with the doubling trick when the horizon is unknown. [`DoublingTrickRate`](@ref) on `eta` gives that trick. The default rate is the rate of [`ExponentiatedGradient`](@ref).

# Examples

```jldoctest
julia> EGE()
MirrorDescent
        eta ┼ Float64: 0.05
       proj ┼ EntropicProjection()
      alpha ┼ Int64: 0
        obj ┼ LogWealth()
       grad ┼ GradientMomentum
            │   gamma1 ┼ Float64: 0.99
            │   debias ┴ nothing
  predictor ┴ nothing
```

# Related

  - [`MirrorDescent`](@ref)
  - [`GradientMomentum`](@ref)
  - [`EGR`](@ref)
  - [`EGA`](@ref)

# References

  - $(ref_dict[:li2022egm]) Section 4.2.1, Equation 7. Section 5.5.1.
  - $(ref_dict[:helmbold1998]) Section 4, Theorem 4.1.
"""
function EGE(; eta::Union{Real, AbstractLearningRateSchedule} = 0.05, gamma1::Real = 0.99,
             debias::Option{<:AbstractZeroStartDebias} = nothing,
             alpha::Real = 0)::MirrorDescent
    return ExponentiatedGradient(; eta = eta, alpha = alpha,
                                 grad = GradientMomentum(; gamma1 = gamma1,
                                                         debias = debias))
end
"""
    EGR(; eta::Union{Real, AbstractLearningRateSchedule} = 0.05, gamma2::Real = 0, eps::Real = 1e-8, debias::Option{<:AbstractZeroStartDebias} = nothing, alpha::Real = 0)

Builds the exponentiated gradient with a root-mean-square scale on the gradient, [`ExponentiatedGradient`](@ref) under [`RootMeanSquareGradient`](@ref) (EGR).

This is the EGR of Equation 8 of [li2022egm](@cite). At the default `gamma2 = 0`, which Section 5.5.1 of [li2022egm](@cite) recommends, the rule stays at its Start Allocation, up to `eps`. The transformed gradient is then the sign of the gradient, the same at every asset, so the update moves nothing, and the rule is the constant rebalanced portfolio at its Start Allocation. [`RootMeanSquareGradient`](@ref) states why.

# Examples

```jldoctest
julia> EGR()
MirrorDescent
        eta ┼ Float64: 0.05
       proj ┼ EntropicProjection()
      alpha ┼ Int64: 0
        obj ┼ LogWealth()
       grad ┼ RootMeanSquareGradient
            │   gamma2 ┼ Int64: 0
            │      eps ┼ Float64: 1.0e-8
            │   debias ┴ nothing
  predictor ┴ nothing
```

# Related

  - [`MirrorDescent`](@ref)
  - [`RootMeanSquareGradient`](@ref)
  - [`EGE`](@ref)
  - [`EGA`](@ref)

# References

  - $(ref_dict[:li2022egm]) Section 4.2.2, Equation 8. Section 5.5.1.
"""
function EGR(; eta::Union{Real, AbstractLearningRateSchedule} = 0.05, gamma2::Real = 0,
             eps::Real = 1e-8, debias::Option{<:AbstractZeroStartDebias} = nothing,
             alpha::Real = 0)::MirrorDescent
    return ExponentiatedGradient(; eta = eta, alpha = alpha,
                                 grad = RootMeanSquareGradient(; gamma2 = gamma2, eps = eps,
                                                               debias = debias))
end
"""
    EGA(; eta::Union{Real, AbstractLearningRateSchedule} = 0.05, gamma1::Real = 0.99, gamma2::Real = 0, eps::Real = 1e-8, debias::Option{<:AbstractZeroStartDebias} = nothing, alpha::Real = 0)

Builds the exponentiated gradient with an adaptive-moment scale on the gradient, [`ExponentiatedGradient`](@ref) under [`AdaptiveMomentGradient`](@ref) (EGA).

This is the EGA of Equation 9 of [li2022egm](@cite). `EGA(; gamma1 = 0.9, gamma2 = 0.999, debias = ZeroStartDebias())` is the exponentiated gradient under the bias-corrected averages of Algorithm 1 of [kingma2015](@cite), as [`AdaptiveMomentGradient`](@ref) states.

# Examples

```jldoctest
julia> EGA()
MirrorDescent
        eta ┼ Float64: 0.05
       proj ┼ EntropicProjection()
      alpha ┼ Int64: 0
        obj ┼ LogWealth()
       grad ┼ AdaptiveMomentGradient
            │   gamma1 ┼ Float64: 0.99
            │   gamma2 ┼ Int64: 0
            │      eps ┼ Float64: 1.0e-8
            │   debias ┴ nothing
  predictor ┴ nothing
```

# Related

  - [`MirrorDescent`](@ref)
  - [`AdaptiveMomentGradient`](@ref)
  - [`EGE`](@ref)
  - [`EGR`](@ref)

# References

  - $(ref_dict[:li2022egm]) Section 4.2.3, Equation 9. Section 5.5.1.
"""
function EGA(; eta::Union{Real, AbstractLearningRateSchedule} = 0.05, gamma1::Real = 0.99,
             gamma2::Real = 0, eps::Real = 1e-8,
             debias::Option{<:AbstractZeroStartDebias} = nothing,
             alpha::Real = 0)::MirrorDescent
    return ExponentiatedGradient(; eta = eta, alpha = alpha,
                                 grad = AdaptiveMomentGradient(; gamma1 = gamma1,
                                                               gamma2 = gamma2, eps = eps,
                                                               debias = debias))
end
"""
    MAEG(; etas::AbstractVector{<:Real} = 0.001:0.001:0.2, window::Integer = 30, alpha::Real = 0)

Builds the moving-window adaptive exponential gradient, [`ExponentiatedGradient`](@ref) under a [`WindowedBestRate`](@ref) over `window` periods (MAEG).

This is the MAEG of Algorithm 2 of [zhang2022maeg](@cite). The defaults come from Section 5.2 of [zhang2022maeg](@cite). They are the rate set of [helmbold1998](@citet) and the window `30`, which that section chooses over `7`.

# Examples

```jldoctest
julia> MAEG(; etas = [0.05, 0.1], window = 5)
MirrorDescent
        eta ┼ WindowedBestRate
            │     etas ┼ Vector{Float64}: [0.05, 0.1]
            │   window ┴ Int64: 5
       proj ┼ EntropicProjection()
      alpha ┼ Int64: 0
        obj ┼ LogWealth()
       grad ┼ nothing
  predictor ┴ nothing
```

# Related

  - [`MirrorDescent`](@ref)
  - [`WindowedBestRate`](@ref)
  - [`AEG`](@ref)

# References

  - $(ref_dict[:zhang2022maeg]) Section 4, Equations 7 to 10, Algorithm 2. Section 5.2.
  - $(ref_dict[:helmbold1998]) Section 5.2, Table 5.3.
"""
function MAEG(; etas::AbstractVector{<:Real} = 0.001:0.001:0.2, window::Integer = 30,
              alpha::Real = 0)::MirrorDescent
    return ExponentiatedGradient(; eta = WindowedBestRate(; etas = etas, window = window),
                                 alpha = alpha)
end
"""
    AEG(; etas::AbstractVector{<:Real} = 0.001:0.001:0.2, alpha::Real = 0)

Builds the adaptive exponential gradient, [`ExponentiatedGradient`](@ref) under a [`WindowedBestRate`](@ref) over the whole history (AEG).

This is the AEG of Equation 11 of [zhang2022maeg](@cite), the special case of [`MAEG`](@ref) whose window is the horizon.

# Examples

```jldoctest
julia> AEG(; etas = [0.05, 0.1])
MirrorDescent
        eta ┼ WindowedBestRate
            │     etas ┼ Vector{Float64}: [0.05, 0.1]
            │   window ┴ nothing
       proj ┼ EntropicProjection()
      alpha ┼ Int64: 0
        obj ┼ LogWealth()
       grad ┼ nothing
  predictor ┴ nothing
```

# Related

  - [`MirrorDescent`](@ref)
  - [`WindowedBestRate`](@ref)
  - [`MAEG`](@ref)

# References

  - $(ref_dict[:zhang2022maeg]) Section 4, Equation 11.
"""
function AEG(; etas::AbstractVector{<:Real} = 0.001:0.001:0.2,
             alpha::Real = 0)::MirrorDescent
    return ExponentiatedGradient(; eta = WindowedBestRate(; etas = etas, window = nothing),
                                 alpha = alpha)
end
export MirrorDescent, ExponentiatedGradient, GradientProjection, EGE, EGR, EGA, LogWealth,
       RiskLoss, InverseSquareRootRate, DoublingTrickRate, SelfConfidentRate,
       WindowedBestRate, MAEG, AEG, GradientMomentum, RootMeanSquareGradient,
       AdaptiveMomentGradient
public AbstractGradientTransform, GradientAverageState, gradient_state_seed,
       transform_gradient!, gradient_state_view, copy_gradient_state,
       AbstractOnlineObjective, loss_gradient, AbstractGradientPredictor
