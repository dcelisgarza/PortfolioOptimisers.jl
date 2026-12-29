"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the forms of nonlinear shrinkage.

A form sits in the field `form` of [`NonlinearShrinkage`](@ref). It gives the shrunk value of each eigenvalue of a correlation matrix.

# Interfaces

A subtype implements one method:

  - `PortfolioOptimisers.shrink_eigenvalues(alg, vals::VecNum, law::ShrinkageLaw) -> VecNum`: Returns the shrunk values of the eigenvalues `vals`, which are in ascending order. Each shrunk value is positive. `law.v` holds the weights of the observations, with a sum of one, and `law.k` holds the number of observations of each weight. [`denoise!`](@ref) rescales the matrix to a diagonal of ones, so a common factor of the shrunk values has no effect.

# Related

  - [`ObservationLawShrinkage`](@ref)
  - [`QuadraticInverseShrinkage`](@ref)
  - [`NonlinearShrinkage`](@ref)
  - [`shrink_eigenvalues`](@ref)
"""
abstract type AbstractNonlinearShrinkageAlgorithm <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Shrinks each eigenvalue with the limit equation of a sample with the given weights.

This is the default form of [`NonlinearShrinkage`](@ref). It reads the weight of each observation, and it is exact for unequal weights in the limit of many assets and many observations. [`shrink_eigenvalues`](@ref) states the equation.

The equation of the weighted sample comes from the two limit equations of Oriol. The kernel does not. It is a derivation of this library with no published source. It cures the kernel of Ledoit and Wolf for a number of assets close to the number of observations. [`shrinkage_bandwidths`](@ref) and [`shrink_eigenvalues`](@ref) state it, and its evidence is simulation.

The form has these limits:

  - The shrunk values are sensitive to the estimate of the density when few observations hold the weight. That is a Kish count of less than about a fifth of the number of assets. [`QuadraticInverseShrinkage`](@ref) is better there, and its docstring compares the two.
  - The equation reads a sample that is centred on its own weighted mean. Each covariance estimator of the library centres it so by default. A sample with a known centre, such as a zero mean, holds one observation more than the equation counts. The simulations are of Normal returns of 30 to 200 assets over 100 observations. The count of one observation less changed the variance of the minimum variance portfolio by less than 1 %. It cost up to 4 % with a Kish count of less than a fifth of the number of assets.
  - An eigenvalue below the precision of the largest one is noise, and it takes the value of the null space. With `Float32` and weights that decay fast, that removes eigenvalues that `Float64` keeps, and the result is worse. Use `Float64` there.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    ObservationLawShrinkage(; neighbours::Number = 1) -> ObservationLawShrinkage

Keywords correspond to the struct's fields. The bandwidth of the kernel comes from the weights.

## Validation

  - `neighbours > 0`, and finite.

# Examples

```jldoctest
julia> ObservationLawShrinkage()
ObservationLawShrinkage
  neighbours ┴ Int64: 1
```

# Related

  - [`AbstractNonlinearShrinkageAlgorithm`](@ref)
  - [`QuadraticInverseShrinkage`](@ref)
  - [`NonlinearShrinkage`](@ref)
  - [`observation_law`](@ref)

# References

  - $(ref_dict[:oriol2024]) Theorems 2.1 to 2.4.
  - $(ref_dict[:ledoitwolf2020]) Sections 3 and 4.
"""
@concrete struct ObservationLawShrinkage <: AbstractNonlinearShrinkageAlgorithm
    """
    Number of neighbours that the bandwidth of the smallest eigenvalues reaches when the number of assets is close to the number of observations, `neighbours > 0`. The data do not give it. One is the smallest whole number that keeps the kernel from an eigenvalue alone. A larger number smooths more eigenvalues near zero.
    """
    neighbours
    function ObservationLawShrinkage(neighbours::Number)
        assert_nonempty_gt0_finite_val(neighbours, :neighbours)
        return new{typeof(neighbours)}(neighbours)
    end
end
function ObservationLawShrinkage(; neighbours::Number = 1)::ObservationLawShrinkage
    return ObservationLawShrinkage(neighbours)
end
"""
$(DocStringExtensions.TYPEDEF)

Shrinks the inverse of each eigenvalue with the quadratic formula of Ledoit and Wolf, at the Kish count of the weights.

The formula is derived for a sample of equal weights. This form reads the sample as one of equal weights, whose number is the Kish count of the centred sample. With no weights the count is the number of observations less one, and the shrunk values are those of the publication. With unequal weights the form is an approximation. [`shrink_eigenvalues`](@ref) states the formula.

The form has these limits:

  - This form is better than [`ObservationLawShrinkage`](@ref) when the Kish count is less than about a fifth of the number of assets. The measure is the variance of the minimum variance portfolio over the smallest possible variance. The simulations are of Normal returns of 100 assets with eigenvalues of three levels. With a half-life of 5 observations, a Kish count of 14, it gave 2.4 against 3.0. The true eigenvalues with the same eigenvectors gave 2.1. With a half-life of 10, a count of 28, it gave 2.3 against 2.0. On a spectrum with a few large eigenvalues, the two were equal at a count of 28.
  - The formula loses its accuracy when the number of assets is close to the count. With 98 assets and 100 observations of equal weight, the same measure gave 13 against 1.7 for [`ObservationLawShrinkage`](@ref). The smoothed spectrum of the formula then goes to zero with the smallest eigenvalue.
  - The formula takes as many positive eigenvalues as a sample of that count can have. With a weighted sample of more observations, the smaller eigenvalues take the value of the null space.
  - An asset that is an exact combination of others gives a zero eigenvalue also with many observations. The publication has no such case. Its shrunk value is that of an eigenvalue one bandwidth above zero, so it is positive and small.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    QuadraticInverseShrinkage(; bandwidth_exponent::Number = 0.35) -> QuadraticInverseShrinkage

Keywords correspond to the struct's fields.

## Validation

  - `0 < bandwidth_exponent < 2 / 5`. The theorem of the publication needs a bandwidth that goes to zero with many assets, and that is slower than this power.

# Examples

```jldoctest
julia> QuadraticInverseShrinkage()
QuadraticInverseShrinkage
  bandwidth_exponent ┴ Float64: 0.35
```

# Related

  - [`AbstractNonlinearShrinkageAlgorithm`](@ref)
  - [`ObservationLawShrinkage`](@ref)
  - [`NonlinearShrinkage`](@ref)
  - [`law_kish`](@ref)

# References

  - $(ref_dict[:ledoitwolf2022]) Sections 4.5, 5 and 6.3.
"""
@concrete struct QuadraticInverseShrinkage <: AbstractNonlinearShrinkageAlgorithm
    """
    Exponent of the bandwidth, `0 < bandwidth_exponent < 2 / 5`. The data do not give it. The default is the value that the publication found by simulation. A smaller value smooths more.
    """
    bandwidth_exponent
    function QuadraticInverseShrinkage(bandwidth_exponent::Number)
        @argcheck(zero(bandwidth_exponent) < bandwidth_exponent < 2 // 5,
                  DomainError(bandwidth_exponent,
                              "`bandwidth_exponent` must be in the open interval (0, 2 / 5)"))
        return new{typeof(bandwidth_exponent)}(bandwidth_exponent)
    end
end
function QuadraticInverseShrinkage(;
                                   bandwidth_exponent::Number = 0.35)::QuadraticInverseShrinkage
    return QuadraticInverseShrinkage(bandwidth_exponent)
end
"""
$(DocStringExtensions.TYPEDEF)

Denoises a matrix by nonlinear shrinkage, which moves each eigenvalue by its own amount.

It shrinks the eigenvalues of the correlation matrix and keeps the eigenvectors.

The shrunk value of an eigenvalue estimates the variance of the returns along its eigenvector. No other matrix with the same eigenvectors is closer to the true correlation matrix, in the limit of many assets and many observations. The field `form` selects the formula:

  - [`ObservationLawShrinkage`](@ref), the default, reads the weight of each observation. It is exact in the limit for unequal weights too, such as exponential ones.
  - [`QuadraticInverseShrinkage`](@ref) reads the Kish count of the weights. It is better when that count is less than about a fifth of the number of assets.

[`denoise!`](@ref) states the steps.

Both forms have these limits:

  - The formulas are a limit of many assets. With as few as three assets and three observations, the shrunk values can leave the order of the eigenvalues. A correlation can then change its sign.
  - The formulas hold for observations that differ in their weights alone. A shock that scales all the assets of one observation acts as one more weight, and the estimator does not know it. A multivariate Student distribution has such a shock. With 4 degrees of freedom the estimator kept the gain in the variance of the minimum variance portfolio. On a spectrum of three levels it gave about half of the possible gain in the squared error of the eigenvalues. For Normal returns it gave more than nine tenths.
  - The covariance counts each row of the sample, also a row with a gap. A matrix that is estimated pair by pair can be indefinite. The result is then positive definite, because each eigenvalue that is not positive takes the value of the null space. It is not more accurate, because no eigenvalue shows the size of the error. Fit such a sample over the rows that the assets share. For a sample with many gaps, use [`Denoise`](@ref) with [`ShrunkDenoise`](@ref). In a simulation of a factor model with gaps, a shrunk denoising was much more accurate than nonlinear shrinkage. It read the mean number of observations of a pair.
  - The formulas hold for the covariance of a weighted sample. A rank correlation, a co-movement statistic and a matrix that a prior assembles are not one. The estimator reads their effective number of observations as a number of equal weights.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    NonlinearShrinkage(;
        form::AbstractNonlinearShrinkageAlgorithm = ObservationLawShrinkage(),
    ) -> NonlinearShrinkage

Keywords correspond to the struct's fields. The weights come from the covariance estimator.

# Examples

```jldoctest
julia> NonlinearShrinkage()
NonlinearShrinkage
  form ┼ ObservationLawShrinkage
       │   neighbours ┴ Int64: 1
```

# Related

  - [`AbstractDenoiseEstimator`](@ref)
  - [`AbstractNonlinearShrinkageAlgorithm`](@ref)
  - [`Denoise`](@ref)
  - [`denoise!`](@ref)
  - [`observation_law`](@ref)
  - [`MatrixProcessing`](@ref)

# References

  - $(ref_dict[:oriol2024]) Theorems 2.1 to 2.4.
  - $(ref_dict[:ledoitwolf2020]) Sections 3 and 4.
  - $(ref_dict[:ledoitwolf2022]) Sections 4.5, 5 and 6.3.
"""
@concrete struct NonlinearShrinkage <: AbstractDenoiseEstimator
    """
    Form of the shrinkage, a subtype of [`AbstractNonlinearShrinkageAlgorithm`](@ref).
    """
    form
    function NonlinearShrinkage(form::AbstractNonlinearShrinkageAlgorithm)
        return new{typeof(form)}(form)
    end
end
function NonlinearShrinkage(;
                            form::AbstractNonlinearShrinkageAlgorithm = ObservationLawShrinkage())::NonlinearShrinkage
    return NonlinearShrinkage(form)
end
"""
$(DocStringExtensions.TYPEDEF)

Holds each weight of a sample one time, with the number of observations that hold it.

Each form of [`NonlinearShrinkage`](@ref) gets the weights in this type. [`shrinkage_law`](@ref) makes it, so a user reads its fields and does not build it.

# Related

  - [`AbstractNonlinearShrinkageAlgorithm`](@ref)
  - [`shrinkage_law`](@ref)
  - [`law_transform`](@ref)
  - [`law_rows`](@ref)
  - [`law_kish`](@ref)
"""
@concrete struct ShrinkageLaw
    """
    The weights. The sum of `k .* v` is one.
    """
    v
    """
    The number of observations that hold each weight.
    """
    k
end
"""
    shrinkage_law(T::Real, E::Type) -> ShrinkageLaw
    shrinkage_law(w::VecNum, E::Type) -> ShrinkageLaw

Return the weights of a sample as a [`ShrinkageLaw`](@ref) with elements of type `E`.

# Algorithm

The method that Julia selects is the algorithm.

 1. On a count `T`, return one weight `1 / T`, which `T` observations hold. `T` is a real number, because the effective count of a weighted moment is not a whole number.
 2. On a vector `w`, divide each weight by the sum, and skip each observation with no weight. Join the equal weights that are next to each other. An observation with a zero weight is not in the matrix.

# Arguments

  - `T`: The number of observations with equal weights.
  - `w`: The weights of the observations.
  - `E`: The element type of the matrix.

# Returns

  - `law::ShrinkageLaw`: The weights.

# Related

  - [`ShrinkageLaw`](@ref)
  - [`observation_law`](@ref)
"""
function shrinkage_law(T::Real, ::Type{E}) where {E}
    return ShrinkageLaw(E[inv(T)], E[T])
end
function shrinkage_law(w::VecNum, ::Type{E}) where {E}
    s = sum(w)
    v = E[]
    k = E[]
    for wi in w
        if !(wi > zero(wi))
            continue
        end
        vi = convert(E, wi / s)
        if !isempty(v) && last(v) == vi
            k[end] += one(E)
        else
            push!(v, vi)
            push!(k, one(E))
        end
    end
    return ShrinkageLaw(v, k)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the rank that a sample with the weights `law` can have: the number of its observations, less one for its centre.

# Arguments

  - `law`: The weights of the sample.

# Returns

  - `n::Number`: The number of observations.

# Related

  - [`ShrinkageLaw`](@ref)
"""
function law_rows(law::ShrinkageLaw)
    return sum(law.k) - 1
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the Kish count of the weights that a sample is worth after its centring.

# Mathematical definition

```math
\\begin{align}
T_{e} &= \\dfrac{\\left(1 - s_{2}\\right)^{2}}{s_{2} - 2 s_{3} + s_{2}^{2}}\\,, \\\\
s_{r} &= \\sum_{t} v_{t}^{r}\\,.
\\end{align}
```

Where:

  - ``T_{e}``: Kish count of the centred sample.
  - ``v_{t}``: Weight of observation ``t``, with a sum of one.

It is the Kish count of the eigenvalues of ``\\mathrm{diag}(\\boldsymbol{v}) - \\boldsymbol{v} \\boldsymbol{v}^\\intercal``, the weights of a centred sample. It is ``T - 1`` for ``T`` equal weights.

# Arguments

  - `law`: The weights of the sample.

# Returns

  - `T_e::Number`: The count.

# Related

  - [`ShrinkageLaw`](@ref)
  - [`weight_observation_count`](@ref)
"""
function law_kish(law::ShrinkageLaw)
    s2 = sum(k * v^2 for (k, v) in zip(law.k, law.v))
    s3 = sum(k * v^3 for (k, v) in zip(law.k, law.v))
    return (one(s2) - s2)^2 / (s2 - 2 * s3 + s2^2)
end
"""
    law_sums(law::ShrinkageLaw, u::Real) -> Tuple
    law_sums(law::ShrinkageLaw, u::Complex) -> Tuple

Return the three sums over the weights that [`law_transform`](@ref) reads.

# Mathematical definition

```math
\\begin{align}
g_{t} &= \\dfrac{v_{t} u}{1 + v_{t} u}\\,, \\\\
S_{1} &= \\sum_{t} g_{t}\\,, \\\\
S_{2} &= \\sum_{t} g_{t} \\left(1 - g_{t}\\right)\\,, \\\\
S_{3} &= \\sum_{t} g_{t}^{2} \\left(1 - g_{t}\\right)\\,.
\\end{align}
```

Where:

  - ``v_{t}``: Weight of observation ``t``, with a sum of one.
  - ``u``: The point.
  - ``g_{t}``: The part of observation ``t``. It has no unit, so no power of it leaves the range of the number type.

# Algorithm

The two methods hold the same sum. The complex method keeps the real and the imaginary parts apart, so that the loop uses vector instructions. It is about three times faster than the complex arithmetic of Julia.

# Arguments

  - `law`: The weights of the sample.
  - `u`: The point.

# Returns

  - `(a, b, c)`: The three sums.

# Related

  - [`law_transform`](@ref)
"""
function law_sums(law::ShrinkageLaw, u::Real)
    a = b = c = zero(u)
    @inbounds @simd for i in eachindex(law.v, law.k)
        p = law.v[i] * u
        h = inv(one(u) + p)
        g = p * h
        s = law.k[i] * g
        a += s
        s *= h
        b += s
        c += s * g
    end
    return a, b, c
end
function law_sums(law::ShrinkageLaw, u::Complex)
    x, y = reim(u)
    ar = ai = br = bi = cr = ci = zero(x)
    @inbounds @simd for i in eachindex(law.v, law.k)
        k = law.k[i]
        p = law.v[i] * x
        q = law.v[i] * y
        d = one(x) + p
        m = inv(d * d + q * q)
        # `h = 1 / (1 + v u)` and `g = 1 - h`.
        hr = d * m
        hi = -q * m
        gr = (p * d + q * q) * m
        gi = q * m
        sr = gr * hr - gi * hi
        si = gr * hi + gi * hr
        ar += k * gr
        ai += k * gi
        br += k * sr
        bi += k * si
        cr += k * (sr * gr - si * gi)
        ci += k * (sr * gi + si * gr)
    end
    return complex(ar, ai), complex(br, bi), complex(cr, ci)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the transform ``F`` of the weights of a sample at `u`, and its derivative.

# Mathematical definition

```math
\\begin{align}
F\\left(u\\right) &= S_{1} - 1 + \\dfrac{S_{2}}{S_{1}}\\,, \\\\
u F'\\left(u\\right) &= S_{2} + \\dfrac{1}{S_{1}} \\left(S_{2} - 2 S_{3} - \\dfrac{S_{2}^{2}}{S_{1}}\\right)\\,.
\\end{align}
```

Where:

  - ``S_{r}``: The sum of [`law_sums`](@ref).
  - ``u``: The point.

A sample that is centred on its own weighted mean has the matrix ``\\mathbf{X}^\\intercal (\\mathrm{diag}(\\boldsymbol{v}) - \\boldsymbol{v} \\boldsymbol{v}^\\intercal) \\mathbf{X}``. Its weights are the eigenvalues ``d_{k}`` of the matrix in the middle, and ``F(u) = \\sum_{k} d_{k} u / (1 + d_{k} u)``. The terms of ``F`` after ``S_{1}`` give that sum with no eigenvalue, from the determinant of a change of rank one.

# Arguments

  - `law`: The weights of the sample.
  - `u`: The point, a positive number or a number of the upper half plane.

# Returns

  - `(f, df)`: The value and the derivative.

# Related

  - [`law_sums`](@ref)
  - [`law_real_root`](@ref)
  - [`law_branch_root`](@ref)
"""
function law_transform(law::ShrinkageLaw, u::Number)
    a, b, c = law_sums(law, u)
    r = b / a
    return a - one(a) + r, (b + (b - 2 * c) / a - r * r) / u
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the positive root of ``F(u) = q`` for a real `q`, with ``F`` from [`law_transform`](@ref).

On the positive axis ``F`` increases from zero to [`law_rows`](@ref) and is concave, so the root is unique.

# Algorithm

 1. Take a Newton step from `u`. A step of more than half of `u` towards zero halves `u` in its place.
 2. Repeat until the step is less than the square root of the precision, relative to `u`. The error of the last step is then at the precision, because the convergence is quadratic.
 3. A Newton step on a concave increasing function stops below the root, so each later step increases `u`. A later step that decreases it is the rounding of ``F``, and it ends the iteration too. Without this rule, the iteration can cycle in `Float32`.

# Arguments

  - `law`: The weights of the sample.
  - `q`: The value, more than zero and less than `law_rows(law)`.
  - `u`: The positive start, such as the root of a value close to `q`.

# Returns

  - `u::Real`: The root.

# Related

  - [`law_transform`](@ref)
  - [`law_branch_root`](@ref)
"""
function law_real_root(law::ShrinkageLaw, q::Real, u::Real)
    tol = sqrt(eps(typeof(u)))
    step = u
    below = false
    while abs(step) > tol * u
        f, df = law_transform(law, u)
        step = (f - q) / df
        if below && step > zero(step)
            break
        end
        below |= 2 * step <= u
        u -= min(step, u / 2)
    end
    return u
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the root of ``F(u) = q`` for a complex `q`, on the branch that starts at a real root.

With weights that differ, each root of the equation is in the upper half plane, and there are as many roots as different weights. Only one of them is the limit of the sample. The root is unique on the positive axis. The limit moves from there without a jump, when the point of the spectrum moves through the upper half plane to the eigenvalue.

The function moves `q` along the segment from `q0` to `q` in its place, which needs no value of the spectrum between the two. The two paths gave the same root in each simulation with a Kish count of more than a fifth of the number of assets. With a smaller count they gave a different root for some of the eigenvalues, and the accuracy of the shrunk matrix was about the same. A Newton iteration from another start, such as the root of the next eigenvalue, can stop at a different root when the weights decay fast.

# Algorithm

 1. Start at the root `u0` of the real value `q0`, with a step of the whole segment.
 2. Take the value at the end of the step, and run a Newton iteration from the current root.
 3. Refuse the step when an iterate leaves the upper half plane or moves by more than half of its modulus. Refuse it also when ten iterates do not converge. Then halve the step, and go to 2.
 4. Accept the step otherwise, double the length of the next one, and go to 2 until the end of the segment. A length below the precision ends the function at the current root.

# Arguments

  - `law`: The weights of the sample.
  - `q0`: The real value at the start.
  - `u0`: The positive root of `q0`.
  - `q`: The value at the end, in the upper half plane.

# Returns

  - `u::Complex`: The root.

# Related

  - [`law_transform`](@ref)
  - [`law_real_root`](@ref)
"""
function law_branch_root(law::ShrinkageLaw, q0::Real, u0::Real, q::Complex)
    tol = sqrt(eps(typeof(u0)))
    u = complex(u0)
    t = zero(u0)
    dt = one(u0)
    while t < one(t) && dt > eps(typeof(t))
        t1 = min(one(t), t + dt)
        qt = q0 + t1 * (q - q0)
        x = u
        converged = false
        for _ in 1:10
            f, df = law_transform(law, x)
            step = (f - qt) / df
            if !(imag(x - step) > zero(t) && 2 * abs(step) <= abs(x))
                break
            end
            x -= step
            converged = abs(step) <= tol * abs(x)
            if converged
                break
            end
        end
        if converged
            u = x
            t = t1
            dt *= 2
        else
            dt /= 2
        end
    end
    return u
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the Stieltjes transform of the Epanechnikov kernel at `t`, as the limit from the upper half plane.

# Mathematical definition

```math
\\begin{align}
\\kappa\\left(t\\right) &= -\\dfrac{3 t}{10} + \\dfrac{3}{4 \\sqrt{5}} \\left(1 - \\dfrac{t^{2}}{5}\\right) \\log\\left\\lvert \\dfrac{\\sqrt{5} - t}{\\sqrt{5} + t} \\right\\rvert + \\dfrac{3 \\pi i}{4 \\sqrt{5}} \\max\\left(1 - \\dfrac{t^{2}}{5}, 0\\right)\\,, \\\\
\\Re \\kappa\\left(t\\right) &= -\\dfrac{3}{\\sqrt{5}} \\sum_{k = 1}^{\\infty} \\dfrac{1}{4 k^{2} - 1} \\left(\\dfrac{\\sqrt{5}}{t}\\right)^{2 k - 1}\\,, \\quad \\lvert t \\rvert > \\sqrt{5}\\,.
\\end{align}
```

Where:

  - ``t``: The distance to the centre of the kernel, in bandwidths.

The two terms of the closed form of ``\\Re \\kappa`` cancel for a large ``t``, so its error grows with ``t^{2}``. The function takes the series for ``\\lvert t \\rvert > 10``. There the twelve terms that it sums give the full precision of `Float64`.

# Arguments

  - `t`: The distance.

# Returns

  - `k::Complex`: The transform.

# Related

  - [`spectrum_transform`](@ref)
"""
function epanechnikov_transform(t::Real)
    s5 = sqrt(5 * one(t))
    if abs(t) > 10
        r = s5 / t
        return complex(-3 / s5 *
                       r *
                       evalpoly(r * r, ntuple(k -> one(t) / (4 * k^2 - 1), Val(12))),
                       zero(t))
    end
    p = one(t) - t * t / 5
    # The logarithm is infinite at the edge of the kernel, and its factor `p` is zero there.
    edge = abs(t) == s5
    lg = edge ? zero(t) : p * log(abs((s5 - t) / (s5 + t)))
    c = 3 / (4 * s5)
    return complex(-3 * t / 10 + c * lg, c * oftype(t, pi) * max(p, zero(t)))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the smoothed sum of ``\\lambda_{j} / (\\lambda_{j} - \\lambda) - 1`` over the eigenvalues ``\\lambda_{j}`` of a sample, at ``\\lambda = s^{2}``.

# Mathematical definition

```math
\\begin{align}
M\\left(s\\right) &= \\sum_{j} \\dfrac{\\lambda}{\\lambda_{j} - \\lambda} = \\dfrac{s}{2} \\sum_{j} \\left(\\dfrac{1}{s_{j} - s} + \\dfrac{1}{-s_{j} - s}\\right)\\,, \\\\
\\hat{M}\\left(s\\right) &= \\dfrac{s}{2} \\sum_{j} \\dfrac{1}{b_{j}} \\left(\\kappa\\left(\\dfrac{s - s_{j}}{b_{j}}\\right) + \\kappa\\left(\\dfrac{s + s_{j}}{b_{j}}\\right)\\right)\\,.
\\end{align}
```

Where:

  - ``s_{j}``: Square root of the eigenvalue ``\\lambda_{j}``.
  - ``b_{j}``: Bandwidth of ``s_{j}``, from [`shrinkage_bandwidths`](@ref).
  - ``\\kappa``: Transform of the kernel, from [`epanechnikov_transform`](@ref).

The sum over the eigenvalues is a sum over the square roots with both signs. With as many assets as observations, the density of the eigenvalues is infinite at zero. The density of the square roots with both signs is finite and smooth there. The kernel smooths the second one.

# Arguments

  - `s`: The square roots of the positive eigenvalues.
  - `b`: The bandwidths.
  - `x`: The square root of the eigenvalue at which to evaluate the sum.

# Returns

  - `m::Complex`: The smoothed sum.

# Related

  - [`epanechnikov_transform`](@ref)
  - [`shrinkage_bandwidths`](@ref)
  - [`shrink_eigenvalues`](@ref)
"""
function spectrum_transform(s::VecNum, b::VecNum, x::Real)
    m = zero(complex(x))
    for (sj, bj) in zip(s, b)
        m += (epanechnikov_transform((x - sj) / bj) + epanechnikov_transform((x + sj) / bj)) /
             bj
    end
    return x * m / 2
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the bandwidth of the square root of each eigenvalue.

The bound from below is a derivation of this library. It has no published source.

# Mathematical definition

```math
\\begin{align}
b_{j} &= \\dfrac{h}{2} \\max\\left(s_{j}, s_{J}\\right)\\,, \\\\
J &= \\min\\left(\\left\\lceil 2 k / h \\right\\rceil, r\\right)\\,, \\\\
h &= T_{e}^{-1/3}\\,.
\\end{align}
```

Where:

  - ``s_{j}``: Square root of the positive eigenvalue ``j``, in ascending order.
  - ``r``: Number of positive eigenvalues.
  - ``k``: Number of neighbours that the bandwidth reaches, the field `neighbours` of [`ObservationLawShrinkage`](@ref).
  - ``T_{e}``: Kish count of the centred sample, from [`law_kish`](@ref).

Ledoit and Wolf give each eigenvalue the bandwidth ``h \\lambda_{j}``, which is ``h s_{j} / 2`` on the square root. With about as many assets as observations, the smallest square roots are at about equal distances from each other. Then ``s_{j}`` is about ``j`` of those distances. The bandwidth is then less than ``k`` distances for each ``j < 2 k / h``. For a small ``j`` the kernel holds no neighbour. The shrunk value of the smallest eigenvalue is then proportional to that eigenvalue, which can be very near to zero.

Each eigenvalue below the rank ``J`` takes the bandwidth of the rank ``J``, the first one that reaches ``k`` neighbours. The simulations are of Normal returns of 98 assets over 100 observations. The variance of the minimum variance portfolio over the smallest possible one was 1.91, 1.79, 1.75 and 1.74 for ``k`` of 0.5, 1, 2 and 4. It was 6.3 with no bound. With many more observations than assets, the smallest square roots are close to each other, and the bound changes little.

# Arguments

  - `s`: The square roots of the positive eigenvalues, in ascending order.
  - `T`: The Kish count of the sample.
  - `k`: The number of neighbours.

# Returns

  - `b::VecNum`: The bandwidths.

# Related

  - [`spectrum_transform`](@ref)
  - [`shrink_eigenvalues`](@ref)

# References

  - $(ref_dict[:ledoitwolf2020]) Section 4.
"""
function shrinkage_bandwidths(s::VecNum, T::Real, k::Number)
    h = inv(cbrt(T))
    sJ = s[ceil(Int, min(2 * k / h, length(s)))]
    return h / 2 * max.(s, sJ)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the number of eigenvalues that a sample of rank `n` shows as positive.

An eigenvalue is positive above `k * eps * maximum(vals)`. The two forms take a different `k`:

  - [`ObservationLawShrinkage`](@ref) takes one, the precision of the largest eigenvalue. The usual bound for a rank removes true eigenvalues in `Float32` when the number of assets is close to the number of observations. An eigenvalue that is noise and passes this bound does no harm, because the form reads its equation no nearer to zero than one bandwidth.
  - [`QuadraticInverseShrinkage`](@ref) takes `length(vals)`, the usual bound for a rank. Its value for a very small eigenvalue is about that eigenvalue, so an eigenvalue that is noise must not pass.

# Arguments

  - `vals`: The eigenvalues of the matrix, in ascending order.
  - `n`: The largest rank that the sample can have.
  - `k`: The factor of the bound.

# Returns

  - `r::Integer`: The number of positive eigenvalues. They are the last `r` entries of `vals`.

# Related

  - [`shrink_eigenvalues`](@ref)
"""
function positive_eigenvalue_count(vals::VecNum, n::Integer, k::Integer)
    tol = k * eps(eltype(vals)) * last(vals)
    return min(count(>(tol), vals), n)
end
"""
    shrink_eigenvalues(alg::ObservationLawShrinkage, vals::VecNum, law::ShrinkageLaw) -> VecNum
    shrink_eigenvalues(alg::QuadraticInverseShrinkage, vals::VecNum, law::ShrinkageLaw) -> VecNum

Return the shrunk eigenvalues of the covariance or correlation matrix of a weighted sample.

# Mathematical definition

For [`ObservationLawShrinkage`](@ref):

```math
\\begin{align}
x_{i} &= \\max\\left(\\sqrt{\\lambda_{i}}, b_{i}\\right)\\,, \\\\
F\\left(u_{i}\\right) &= r + \\hat{M}\\left(x_{i}\\right)\\,, \\\\
\\hat{\\lambda}_{i} &= x_{i}^{2} \\dfrac{\\Im u_{i}}{\\Im \\hat{M}\\left(x_{i}\\right)}\\,, \\\\
F\\left(u_{0}\\right) &= \\sum_{j} \\dfrac{\\lambda_{j}}{\\lambda_{j} + b_{1}^{2}}\\,, \\\\
\\hat{\\lambda}_{0} &= \\dfrac{b_{1}^{2} u_{0}}{N - r}\\,.
\\end{align}
```

Where:

  - $(math_dict[:N])
  - ``\\lambda_{i}``: Positive eigenvalue ``i`` of the sample.
  - ``r``: Number of positive eigenvalues.
  - ``\\hat{\\lambda}_{i}``: Shrunk value of ``\\lambda_{i}``.
  - ``\\hat{\\lambda}_{0}``: Shrunk value of each zero eigenvalue.
  - ``F``: Transform of the weights, from [`law_transform`](@ref).
  - ``\\hat{M}``: Smoothed sum over the eigenvalues, from [`spectrum_transform`](@ref).
  - ``b_{i}``: Bandwidth of ``\\sqrt{\\lambda_{i}}``, from [`shrinkage_bandwidths`](@ref).
  - ``x_{i}``: Point at which the equation is read.

The equation for ``u_{i}`` joins the two limit equations of Oriol, and the spectrum of the population is not in it. With ``T`` equal weights, the shrunk value is the one of Ledoit and Wolf for ``T - 1`` observations and the kernel ``\\hat{M}``. The factor ``T / (T - 1)`` between the two is the divisor of the sample, and the scale of the correlation removes it.

The kernel, the point ``x_{i}`` and the point of the equation for ``u_{0}`` are derivations of this library. They have no published source.

The point ``x_{i}`` is the square root of the eigenvalue, unless the eigenvalue is nearer to zero than the bandwidth. The kernel cannot tell such an eigenvalue from another one at the same distance. With about as many assets as observations, it can be nearer to zero than any other by chance. The equation at the eigenvalue itself then gives a value near to zero.

The equation for ``u_{0}`` has no kernel. It holds at each negative point, where the sum of ``\\hat{\\lambda}_{j} / (\\lambda_{j} + b^{2})`` over all the eigenvalues is the root ``u_{0}``. The null space gives almost the whole of the sum at a point near zero. The point is ``-b_{1}^{2}`` and not zero, because at zero the smallest positive eigenvalue sets the result.

For [`QuadraticInverseShrinkage`](@ref):

```math
\\begin{align}
\\hat{\\lambda}\\left(\\lambda\\right) &= \\dfrac{\\lambda}{\\left(1 - \\frac{r}{n} + \\frac{r}{n} \\theta\\left(\\lambda\\right)\\right)^{2} + \\left(\\frac{r}{n} \\eta\\left(\\lambda\\right)\\right)^{2}}\\,, \\\\
\\theta\\left(\\lambda\\right) &= \\dfrac{1}{r} \\sum_{j} \\dfrac{1 - \\lambda_{j} / \\lambda}{\\left(1 - \\lambda_{j} / \\lambda\\right)^{2} + h^{2}}\\,, \\\\
\\eta\\left(\\lambda\\right) &= \\dfrac{1}{r} \\sum_{j} \\dfrac{h}{\\left(1 - \\lambda_{j} / \\lambda\\right)^{2} + h^{2}}\\,, \\\\
h &= \\left(\\dfrac{1}{N} \\min\\left(\\dfrac{N}{n}, \\dfrac{n}{N}\\right)^{2}\\right)^{a}\\,, \\\\
\\hat{\\lambda}_{0} &= \\begin{cases} \\dfrac{n^{2}}{\\left(N - r\\right) \\sum_{j} \\lambda_{j}^{-1}} & r = n \\\\ \\hat{\\lambda}\\left(h \\lambda_{1}\\right) & r < n \\end{cases}\\,.
\\end{align}
```

Where:

  - $(math_dict[:N])
  - ``\\lambda_{j}``: Positive eigenvalue ``j`` of the sample, in ascending order.
  - ``r``: Number of positive eigenvalues.
  - ``n``: Kish count of the centred sample, from [`law_kish`](@ref). When it is less than ``N``, it is the whole number below it, because it is then the rank of the sample.
  - ``\\hat{\\lambda}\\left(\\lambda\\right)``: Shrunk value of the eigenvalue ``\\lambda``.
  - ``\\hat{\\lambda}_{0}``: Shrunk value of each zero eigenvalue.
  - ``h``: Bandwidth.
  - ``a``: Field `bandwidth_exponent` of [`QuadraticInverseShrinkage`](@ref).

Ledoit and Wolf state the formula on the inverse eigenvalues. With ``r = N`` its square is their Equation 4.13, and with ``r = n`` it is their Equation 5.1. The ratios of the eigenvalues give the same numbers, and no power of an eigenvalue leaves the range of the number type.

The square holds for each other ``r`` too. The zero eigenvalues add nothing to the sums, so a sample of rank ``r`` has the formula of its ``r`` directions with ``n`` observations. The publication gives no value for a zero eigenvalue with ``r < n``. There the variance of the population is zero, and the value ``\\hat{\\lambda}(h \\lambda_{1})`` is a choice of this library that keeps the matrix positive definite.

The publication scales the result to the trace of the sample. The function does not, because [`denoise!`](@ref) scales the matrix to a diagonal of ones.

# Algorithm

[`positive_eigenvalue_count`](@ref) gives the positive eigenvalues. For [`ObservationLawShrinkage`](@ref):

 1. Keep as many positive eigenvalues as [`law_rows`](@ref) at most.
 2. Compute the bandwidths with [`shrinkage_bandwidths`](@ref) and the count of [`law_kish`](@ref).
 3. For each positive eigenvalue, compute the right side of the equation. Find the real root of the sum with no kernel at the point ``-x_{i}^{2}`` with [`law_real_root`](@ref). Follow it to the right side with [`law_branch_root`](@ref).
 4. Give each other eigenvalue the value of the null space.

For [`QuadraticInverseShrinkage`](@ref):

 1. Compute ``n``. A count that is a whole number to the precision of the number type is that number. Keep as many positive eigenvalues as ``n`` at most.
 2. Compute the bandwidth, and the shrunk value of each positive eigenvalue with [`quadratic_inverse_value`](@ref).
 3. Give each other eigenvalue the value of the null space.

# Arguments

  - `alg`: The form of the shrinkage.
  - `vals`: The eigenvalues of the matrix, in ascending order.
  - `law`: The weights of the sample.

# Returns

  - `d::VecNum`: The shrunk eigenvalues, each one positive, in the order of `vals`.

# Related

  - [`AbstractNonlinearShrinkageAlgorithm`](@ref)
  - [`NonlinearShrinkage`](@ref)
  - [`denoise!`](@ref)

# References

  - $(ref_dict[:oriol2024]) Theorems 2.1 to 2.4.
  - $(ref_dict[:ledoitwolf2020]) Sections 3 and 4.
  - $(ref_dict[:ledoitwolf2022]) Sections 4.5, 5 and 6.3.
"""
function shrink_eigenvalues(alg::ObservationLawShrinkage, vals::VecNum, law::ShrinkageLaw)
    N = length(vals)
    r = positive_eigenvalue_count(vals, floor(Int, law_rows(law)), 1)
    lam = view(vals, (N - r + 1):N)
    s = sqrt.(lam)
    b = shrinkage_bandwidths(s, law_kish(law), alg.neighbours)
    d = similar(vals)
    u = one(eltype(vals))
    for i in r:-1:1
        x = max(s[i], b[i])
        m = spectrum_transform(s, b, x)
        z = x^2
        q0 = sum(l -> l / (l + z), lam)
        u = law_real_root(law, q0, u)
        d[N - r + i] = z * imag(law_branch_root(law, q0, u, r + m)) / imag(m)
    end
    if r < N
        z0 = first(b)^2
        u = law_real_root(law, sum(l -> l / (l + z0), lam), u)
        d[1:(N - r)] .= z0 * u / (N - r)
    end
    return d
end
function shrink_eigenvalues(alg::QuadraticInverseShrinkage, vals::VecNum, law::ShrinkageLaw)
    N = length(vals)
    T = law_kish(law)
    # A count of equal weights is a whole number, and its rounding must not remove an eigenvalue.
    k = round(Int, T)
    m = T ≈ k ? k : floor(Int, T)
    r = positive_eigenvalue_count(vals, m, N)
    n = N <= m ? T : oftype(T, m)
    lam = view(vals, (N - r + 1):N)
    h = (min(N / n, n / N)^2 / N)^convert(eltype(vals), alg.bandwidth_exponent)
    c = r / n
    d = similar(vals)
    for i in 1:r
        d[N - r + i] = quadratic_inverse_value(lam, lam[i], c, h)
    end
    if r < N
        d[1:(N - r)] .= if r == m
            n^2 / ((N - r) * sum(inv, lam))
        else
            quadratic_inverse_value(lam, h * first(lam), c, h)
        end
    end
    return d
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the quadratic-inverse shrinkage of one eigenvalue. [`shrink_eigenvalues`](@ref) states the formula.

# Arguments

  - `lam`: The positive eigenvalues of the sample.
  - `x`: The eigenvalue to shrink. It does not need to be an entry of `lam`.
  - `c`: The number of positive eigenvalues over the count of the sample.
  - `h`: The bandwidth.

# Returns

  - `d::Number`: The shrunk value, which is positive.

# Related

  - [`QuadraticInverseShrinkage`](@ref)
  - [`shrink_eigenvalues`](@ref)
"""
function quadratic_inverse_value(lam::VecNum, x::Number, c::Number, h::Number)
    a = b = zero(x)
    @inbounds @simd for i in eachindex(lam)
        t = one(x) - lam[i] / x
        w = inv(t^2 + h^2)
        a += t * w
        b += h * w
    end
    r = length(lam)
    return x / ((one(c) - c + c * a / r)^2 + (c * b / r)^2)
end
"""
    denoise!(dn::NonlinearShrinkage, X::MatNum, T::Num_VecNum, N::Integer) -> MatNum
    denoise!(dn::NonlinearShrinkage, X::MatNum, q::Number) -> MatNum

Denoises a covariance or correlation matrix in place by nonlinear shrinkage.

When the diagonal of `X` is not all ones, the function converts `X` to a correlation matrix, shrinks it, and scales the result back. The diagonal of a covariance does not change.

# Algorithm

 1. Check that `X` is square, and that the sample has two observations or more.
 2. When `X` has a zero variance, set its row and column to zero. Shrink the block of the positive variances, as the method of [`Denoise`](@ref) does.
 3. When the diagonal is not all ones, convert `X` to a correlation matrix.
 4. Eigendecompose `X`, and shrink the eigenvalues with [`shrink_eigenvalues`](@ref).
 5. Rebuild `X`, and divide it by its diagonal, so that it is a correlation matrix. It is positive definite, because each shrunk eigenvalue is positive.
 6. When step 3 converted a covariance matrix, convert `X` back with the standard deviations of step 3.

The method with `q` reads `q * size(X, 1)` observations with equal weights.

# Arguments

  - `dn`: The nonlinear shrinkage. Its field `form` selects the formula.
  - $(arg_dict[:sigrhoX])
  - `T`: The Observation Law of the sample: the weights of its observations, or their number when the weights are equal.
  - `N`: The number of assets. The method does not read it.
  - `q`: The effective sample ratio `observations / assets`.

# Validation

  - [`assert_matrix_issquare`](@ref) checks that `X` is square.
  - The sample has two observations or more. Otherwise, the function raises an `ArgumentError`.

# Returns

  - `X::MatNum`: The input matrix `X`, modified in place.

# Examples

```jldoctest
julia> X = [1.0 0.8 0.1; 0.8 1.0 0.2; 0.1 0.2 1.0];

julia> Y = denoise(NonlinearShrinkage(), X, 0.9 .^ (0:19), 3);

julia> 0 < Y[1, 2] < X[1, 2]
true
```

# Related

  - [`NonlinearShrinkage`](@ref)
  - [`shrink_eigenvalues`](@ref)
  - [`zero_variance_block!`](@ref)
  - [`observation_law`](@ref)
"""
function denoise!(dn::NonlinearShrinkage, X::MatNum, T::Num_VecNum, N::Integer)
    assert_matrix_issquare(X, :X)
    law = shrinkage_law(T, eltype(X))
    @argcheck(law_rows(law) >= 1,
              ArgumentError("`NonlinearShrinkage` reads the spectrum of a sample, and the sample holds $(sum(law.k)) observations with a positive weight. It needs two, because the centre takes one."))
    if zero_variance_block!((block, n) -> denoise!(dn, block, T, n), X)
        return X
    end
    s = LinearAlgebra.diag(X)
    iscov = any(!isone, s)
    if iscov
        s .= sqrt.(s)
        StatsBase.cov2cor!(X, s)
    end
    vals, vecs = LinearAlgebra.eigen(LinearAlgebra.Symmetric(X))
    vecs .*= transpose(sqrt.(shrink_eigenvalues(dn.form, vals, law)))
    LinearAlgebra.mul!(X, vecs, transpose(vecs))
    StatsBase.cov2cor!(X, sqrt.(LinearAlgebra.diag(X)))
    if iscov
        StatsBase.cor2cov!(X, s)
    end
    return X
end
function denoise!(dn::NonlinearShrinkage, X::MatNum, q::Number)
    N = size(X, 1)
    return denoise!(dn, X, q * N, N)
end
function reads_observation_law(::NonlinearShrinkage)
    return true
end

export NonlinearShrinkage, ObservationLawShrinkage, QuadraticInverseShrinkage
public AbstractNonlinearShrinkageAlgorithm, ShrinkageLaw, shrink_eigenvalues
