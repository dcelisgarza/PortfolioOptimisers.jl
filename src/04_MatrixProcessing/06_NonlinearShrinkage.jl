"""
$(DocStringExtensions.TYPEDEF)

Denoises a matrix by nonlinear shrinkage: it moves each eigenvalue of the correlation matrix by its own amount, and keeps the eigenvectors.

The shrunk value of an eigenvalue estimates the variance of the returns along its eigenvector. No other matrix with the same eigenvectors is closer to the true correlation matrix, in the limit of many assets and many observations. The estimator reads the weights of the observations, not only their count, so it is exact in that limit for each observation weight, such as an exponential one.

[`denoise!`](@ref) states the equations and the steps.

# Constructors

    NonlinearShrinkage() -> NonlinearShrinkage

The estimator has no parameter. The weights come from the covariance estimator, and the bandwidth of the kernel from the weights.

# Limits of use

  - **Heavy weights on few observations.** When the Kish count of the weights is less than about a fifth of the number of assets, the shrunk values are sensitive to the estimate of the density. On Normal returns of 100 assets, a half-life of 5 observations gave a minimum variance portfolio with 2.5 times the smallest possible variance, and a half-life of 40 gave 1.5 times. The true eigenvalues with the same eigenvectors gave 1.8 and 1.5 times.
  - **A sample with gaps.** The covariance counts each row of the sample, also a row with a gap. A matrix that is estimated pair by pair can be indefinite. The result is then positive definite, because each eigenvalue that is not positive takes the value of the null space. It is not more accurate, because no eigenvalue shows the size of the error. Fit such a sample over the rows that the assets share.
  - **A known centre.** The equations read a sample that is centred on its own weighted mean, as each covariance estimator of the library centres it by default. A sample with a known centre, such as a zero mean, holds one observation more than the equations count. On Normal returns of 50, 99 and 100 assets over 100 observations, the count of one observation less was not worse.
  - **A matrix that is not a weighted covariance.** The equations hold for the covariance of a weighted sample. For a rank correlation, a co-movement statistic or a matrix that a prior assembles, the estimator reads the effective number of observations as a number of equal weights.

# Examples

```jldoctest
julia> NonlinearShrinkage()
NonlinearShrinkage()
```

# Related

  - [`AbstractDenoiseEstimator`](@ref)
  - [`Denoise`](@ref)
  - [`denoise!`](@ref)
  - [`observation_law`](@ref)
  - [`MatrixProcessing`](@ref)

# References

  - $(ref_dict[:oriol2024]) Theorems 2.1 to 2.4.
  - $(ref_dict[:ledoitwolf2020]) Sections 3 and 4.
"""
struct NonlinearShrinkage <: AbstractDenoiseEstimator end
"""
$(DocStringExtensions.TYPEDEF)

The weights of a sample in the form that [`NonlinearShrinkage`](@ref) reads: each weight one time, with the number of observations that hold it.

This type is an implementation detail and is not intended for direct use. [`shrinkage_law`](@ref) makes it.

# Related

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
 2. On a vector `w`, divide each weight by the sum, skip each observation with no weight, and join the equal weights that are next to each other. An observation with a zero weight is not in the matrix.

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

  - $(math_dict[:cal_T_e])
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
S_{r} &= \\sum_{t} \\left(\\dfrac{v_{t}}{1 + v_{t} u}\\right)^{r}\\,, \\quad r \\in \\{1, 2, 3\\}\\,.
\\end{align}
```

Where:

  - ``v_{t}``: Weight of observation ``t``, with a sum of one.
  - ``u``: The point.

# Algorithm

The two methods hold the same sum. The complex method keeps the real and the imaginary parts apart, so that the loop uses vector instructions. It is about three times faster than the complex arithmetic of Julia.

# Arguments

  - `law`: The weights of the sample.
  - `u`: The point.

# Returns

  - `(a, b, c)`: The sums of the powers one, two and three.

# Related

  - [`law_transform`](@ref)
"""
function law_sums(law::ShrinkageLaw, u::Real)
    a = b = c = zero(u)
    @inbounds @simd for i in eachindex(law.v, law.k)
        g = law.v[i] / (one(u) + law.v[i] * u)
        t = law.k[i] * g
        a += t
        t *= g
        b += t
        c += t * g
    end
    return a, b, c
end
function law_sums(law::ShrinkageLaw, u::Complex)
    x, y = reim(u)
    ar = ai = br = bi = cr = ci = zero(x)
    @inbounds @simd for i in eachindex(law.v, law.k)
        v = law.v[i]
        k = law.k[i]
        d = one(x) + v * x
        e = v * y
        m = v / (d * d + e * e)
        gr = d * m
        gi = -e * m
        hr = gr * gr - gi * gi
        hi = 2 * gr * gi
        ar += k * gr
        ai += k * gi
        br += k * hr
        bi += k * hi
        cr += k * (hr * gr - hi * gi)
        ci += k * (hr * gi + hi * gr)
    end
    return complex(ar, ai), complex(br, bi), complex(cr, ci)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the transform ``F`` of the weights of a sample at `u`, and its derivative.

# Mathematical definition

```math
\\begin{align}
F\\left(u\\right) &= u S_{1} - u \\dfrac{S_{2}}{S_{1}}\\,, \\\\
F'\\left(u\\right) &= S_{1} - u S_{2} - \\dfrac{S_{2}}{S_{1}} - u \\left(\\dfrac{S_{2}^{2}}{S_{1}^{2}} - 2 \\dfrac{S_{3}}{S_{1}}\\right)\\,.
\\end{align}
```

Where:

  - ``S_{r}``: The sum of [`law_sums`](@ref).
  - ``u``: The point.

A sample that is centred on its own weighted mean has the matrix ``\\mathbf{X}^\\intercal (\\mathrm{diag}(\\boldsymbol{v}) - \\boldsymbol{v} \\boldsymbol{v}^\\intercal) \\mathbf{X}``. So its weights are the eigenvalues ``d_{k}`` of the matrix in the middle, and ``F(u) = \\sum_{k} d_{k} u / (1 + d_{k} u)``. The second term of ``F`` gives that sum with no eigenvalue, from the determinant of a change of rank one.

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
    return u * (a - r), a - u * b - r - u * (r * r - 2 * c / a)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the positive root of ``F(u) = q`` for a real `q`, with ``F`` from [`law_transform`](@ref).

On the positive axis ``F`` increases from zero to [`law_rows`](@ref) and is concave, so the root is unique.

# Algorithm

 1. Take a Newton step from `u`. A step that leaves the positive axis halves `u` in its place.
 2. Repeat until the step is less than the square root of the precision, relative to `u`. The error of the last step is then at the precision, because the convergence is quadratic. A Newton step on a concave increasing function stops below the root, so each later step increases `u`, and the iteration ends.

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
    while abs(step) > tol * u
        f, df = law_transform(law, u)
        step = min((f - q) / df, u / 2)
        u -= step
    end
    return u
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the root of ``F(u) = q`` for a complex `q`, on the branch that starts at a real root.

With weights that differ, each root of the equation is in the upper half plane, and there are as many roots as weights. Only one of them is the limit of the sample. It is the root that moves without a jump from the positive axis, where the root is unique, when `q` moves along the segment from `q0` to `q`. A Newton iteration from another start, such as the root of the next eigenvalue, can stop at a different root when the weights decay fast.

# Algorithm

 1. Start at the root `u0` of the real value `q0`, with a step of the whole segment.
 2. Take the value at the end of the step, and run a Newton iteration from the current root.
 3. Refuse the step when an iterate leaves the upper half plane, or moves by more than half of its modulus, or when ten iterates do not converge. Then halve the step, and go to 2.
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

The sum over the eigenvalues is a sum over the square roots with both signs. With as many assets as observations, the density of the eigenvalues is infinite at zero, and the density of the square roots with both signs is finite and smooth there. So the kernel smooths the second one.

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

# Mathematical definition

```math
\\begin{align}
b_{j} &= \\dfrac{h}{2} \\max\\left(s_{j}, s_{J}\\right)\\,, \\\\
J &= \\min\\left(\\left\\lceil 2 / h \\right\\rceil, r\\right)\\,, \\\\
h &= T_{e}^{-1/3}\\,.
\\end{align}
```

Where:

  - ``s_{j}``: Square root of the positive eigenvalue ``j``, in ascending order.
  - ``r``: Number of positive eigenvalues.
  - $(math_dict[:cal_T_e]) It is the count of [`law_kish`](@ref).

Ledoit and Wolf give each eigenvalue the bandwidth ``h \\lambda_{j}``, which is ``h s_{j} / 2`` on the square root. When there are about as many assets as observations, the smallest square roots are at about equal distances from each other, so ``s_{j}`` is about ``j`` of those distances. The bandwidth is then less than one distance for each ``j < 2 / h``, and the kernel holds no neighbour. The shrunk value of the smallest eigenvalue is then proportional to that eigenvalue, which can be very near to zero. So each eigenvalue below the rank ``J`` takes the bandwidth of the rank ``J``, the first one whose kernel holds a neighbour. With many more observations than assets, the smallest square roots are close to each other, and the bound changes little.

# Arguments

  - `s`: The square roots of the positive eigenvalues, in ascending order.
  - `T`: The Kish count of the sample.

# Returns

  - `b::VecNum`: The bandwidths.

# Related

  - [`spectrum_transform`](@ref)
  - [`shrink_eigenvalues`](@ref)

# References

  - $(ref_dict[:ledoitwolf2020]) Section 4.
"""
function shrinkage_bandwidths(s::VecNum, T::Real)
    h = inv(cbrt(T))
    sJ = s[min(ceil(Int, 2 / h), length(s))]
    return h / 2 * max.(s, sJ)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the shrunk eigenvalues of the covariance or correlation matrix of a weighted sample.

# Mathematical definition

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

The first equation joins the two limit equations of Oriol, and the spectrum of the population is not in it. With ``T`` equal weights, the shrunk value is the one of Ledoit and Wolf for ``T - 1`` observations and the kernel ``\\hat{M}``.

The point ``x_{i}`` is the square root of the eigenvalue, unless the eigenvalue is nearer to zero than the bandwidth. The kernel cannot tell such an eigenvalue from another one at the same distance, and with about as many assets as observations it can be nearer to zero than any other by chance. The equation at the eigenvalue itself then gives a value near to zero.

The equation for ``u_{0}`` has no kernel. It holds at each negative point, where the sum of ``\\hat{\\lambda}_{j} / (\\lambda_{j} + b^{2})`` over all the eigenvalues is the root ``u_{0}``. The null space gives almost the whole of the sum at a point near zero. The point is ``-b_{1}^{2}`` and not zero, because at zero the smallest positive eigenvalue sets the result.

# Algorithm

 1. Take as positive the eigenvalues above the precision, `length(vals) * eps * maximum(vals)`. The sample has no more of them than [`law_rows`](@ref), so keep the largest ones up to that number.
 2. Compute the bandwidths, with the count of [`law_kish`](@ref).
 3. For each positive eigenvalue, compute the right side of the equation, find the real root of the sum with no kernel at the point ``-x_{i}^{2}`` with [`law_real_root`](@ref), and follow it to the right side with [`law_branch_root`](@ref).
 4. Give each other eigenvalue the value of the null space.

# Arguments

  - `vals`: The eigenvalues of the matrix, in ascending order.
  - `law`: The weights of the sample.

# Returns

  - `d::VecNum`: The shrunk eigenvalues, each one positive, in the order of `vals`.

# Related

  - [`NonlinearShrinkage`](@ref)
  - [`denoise!`](@ref)

# References

  - $(ref_dict[:oriol2024]) Theorems 2.1 to 2.4.
  - $(ref_dict[:ledoitwolf2020]) Sections 3 and 4.
"""
function shrink_eigenvalues(vals::VecNum, law::ShrinkageLaw)
    N = length(vals)
    tol = N * eps(eltype(vals)) * last(vals)
    r = min(count(>(tol), vals), floor(Int, law_rows(law)))
    lam = view(vals, (N - r + 1):N)
    s = sqrt.(lam)
    b = shrinkage_bandwidths(s, law_kish(law))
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
        z = first(b)^2
        u = law_real_root(law, sum(l -> l / (l + z), lam), u)
        d[1:(N - r)] .= z * u / (N - r)
    end
    return d
end
"""
    denoise!(dn::NonlinearShrinkage, X::MatNum, T::Num_VecNum, N::Integer) -> MatNum
    denoise!(dn::NonlinearShrinkage, X::MatNum, q::Number) -> MatNum

Denoises a covariance or correlation matrix in place by nonlinear shrinkage.

When the diagonal of `X` is not all ones, the function converts `X` to a correlation matrix, shrinks it, and scales the result back. The diagonal of a covariance does not change.

# Algorithm

 1. Check that `X` is square, and that the sample has two observations or more.
 2. When `X` has a zero variance, set its row and column to zero, and shrink the block of the positive variances, as the method of [`Denoise`](@ref) does.
 3. When the diagonal is not all ones, convert `X` to a correlation matrix.
 4. Eigendecompose `X`, and shrink the eigenvalues with [`shrink_eigenvalues`](@ref).
 5. Rebuild `X`, and divide it by its diagonal, so that it is a correlation matrix. It is positive definite, because each shrunk eigenvalue is positive.
 6. When step 3 converted a covariance matrix, convert `X` back with the standard deviations of step 3.

The method with `q` reads `q * size(X, 1)` observations with equal weights.

# Arguments

  - `dn`: The nonlinear shrinkage.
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

julia> if all(isone, [Y[1, 1], Y[2, 2], Y[3, 3]])
           0 < Y[1, 2] < X[1, 2]
       end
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
    vecs .*= transpose(sqrt.(shrink_eigenvalues(vals, law)))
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

export NonlinearShrinkage
