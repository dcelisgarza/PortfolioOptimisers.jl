"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the rules that give the cutoff of a Correlation Link from the number of observations of a pair.

An estimated correlation has an error that falls with the number of observations behind it. A rule of this family can ask for a larger correlation where the count is small. A plain number in the field `t` of [`CorrelationLinks`](@ref) is the rule that reads no count.

# Interfaces

[`CorrelationLinks`](@ref) holds a rule in its `t` field. To implement a new rule, subtype `AbstractLinkThreshold` and implement the following method:

## `link_cutoff`

  - `link_cutoff(t::MyLinkThreshold, n::Real) -> Real`: The cutoff of a pair.

### Arguments

  - `t`: The concrete subtype instance.
  - `n`: The effective count of the observations that the pair shares, `n >= 0`.

### Returns

  - `tau::Real`: The value that the absolute correlation of the pair must exceed. A value of `1` or more admits no link.

# Related

  - [`AdaptiveLinkThreshold`](@ref)
  - [`CorrelationLinks`](@ref)
  - [`link_cutoff`](@ref)
  - [`AbstractAlgorithm`](@ref)
"""
abstract type AbstractLinkThreshold <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Ask for a larger correlation where a pair shares few observations.

The error of an estimated correlation near zero is close to ``1 / \\sqrt{n}``. The second part of the cutoff is `c` of these errors, so chance alone seldom links two assets that do not correlate. The first part is the least correlation that the caller calls a link. With the defaults, the two parts are equal at 100 observations.

# Mathematical definition

```math
\\begin{align}
\\tau(n) &= \\max\\left(t,\\, \\frac{c}{\\sqrt{n}}\\right)\\,.
\\end{align}
```

Where:

  - ``\\tau(n)``: Cutoff of a pair that shares ``n`` observations.
  - ``n``: Effective count of the observations that the pair shares, see [`effective_observation_count`](@ref).
  - ``t``: Least cutoff.
  - ``c``: Number of standard errors.

# Fields

$(DocStringExtensions.TYPEDFIELDS)

# Constructors

    AdaptiveLinkThreshold(; t::Number = 0.5, c::Number = 5.0) -> AdaptiveLinkThreshold

## Validation

  - `0 <= t <= 1`.
  - `c` is finite and `c >= 0`.

# Examples

```jldoctest
julia> t = AdaptiveLinkThreshold(; t = 0.5, c = 4.0)
AdaptiveLinkThreshold
  t ┼ Float64: 0.5
  c ┴ Float64: 4.0

julia> PortfolioOptimisers.link_cutoff(t, 25), PortfolioOptimisers.link_cutoff(t, 400)
(0.8, 0.5)
```

# Related

  - [`AbstractLinkThreshold`](@ref)
  - [`CorrelationLinks`](@ref)
  - [`link_cutoff`](@ref)
"""
@concrete struct AdaptiveLinkThreshold <: AbstractLinkThreshold
    """
    Least cutoff, which a pair with many observations takes.
    """
    t
    """
    Number of standard errors of a zero correlation that a link must exceed.
    """
    c
    function AdaptiveLinkThreshold(t::Number, c::Number)
        assert_closed_unit_interval(t, :t)
        assert_nonempty_nonneg_finite_val(c, :c)
        return new{typeof(t), typeof(c)}(t, c)
    end
end
function AdaptiveLinkThreshold(; t::Number = 0.5, c::Number = 5.0)::AdaptiveLinkThreshold
    return AdaptiveLinkThreshold(t, c)
end
"""
    link_cutoff(t::AdaptiveLinkThreshold, n::Real) -> Real

Return the cutoff of a pair of assets that shares `n` observations.

A pair links where its absolute correlation exceeds the cutoff. A pair with no shared observation has an infinite cutoff under [`AdaptiveLinkThreshold`](@ref), so it links in no case. A rule with `c = 0` reads no count, and its cutoff is `t` for each pair.

# Arguments

  - `t`: The rule.
  - `n`: The effective count of the observations that the pair shares, `n >= 0`.

# Returns

  - `tau::Real`: The cutoff.

# Related

  - [`AbstractLinkThreshold`](@ref)
  - [`AdaptiveLinkThreshold`](@ref)
  - [`CorrelationLinks`](@ref)
"""
function link_cutoff(t::AdaptiveLinkThreshold, n::Real)
    e = t.c / sqrt(n)
    # `0 / 0` is a rule that reads no count, at a pair with no observation.
    return max(t.t, isnan(e) ? zero(e) : e)
end
"""
$(DocStringExtensions.TYPEDEF)

Infer the blocks of a block-diagonal covariance from the correlations of the assets.

Two assets link where their absolute correlation exceeds the cutoff `t`. A linkage then makes blocks from the links. The assets that a Known Group holds together are one unit, which no linkage splits.

Under [`CompleteLinkage`](@ref), the default, each pair of assets from two units of one block is a link. Another linkage gives no such guarantee. [`SingleLinkage`](@ref) needs one link between two blocks to join them, so its blocks are the connected components of the links. A chain of links can then hold two assets that do not correlate.

# Mathematical definition

```math
\\begin{align}
d_{ij} &= \\begin{cases}
    1 - \\lvert \\rho_{ij} \\rvert & \\lvert \\rho_{ij} \\rvert > \\tau_{ij}\\,, \\\\
    2 & \\text{otherwise}\\,,
\\end{cases} \\\\
D_{ab} &= \\max_{i \\in \\mathcal{U}_{a},\\, j \\in \\mathcal{U}_{b}} d_{ij}\\,.
\\end{align}
```

Where:

  - ``\\rho_{ij}``: Correlation of assets ``i`` and ``j``.
  - ``\\tau_{ij}``: Cutoff of the pair, from the field `t`.
  - ``d_{ij}``: Distance of the pair. It is below ``1`` for a link, and ``2`` for any other pair.
  - ``\\mathcal{U}_{a}``: Assets of unit ``a``, a Known Group or one asset.
  - ``D_{ab}``: Distance of two units. The blocks are the clusters of ``\\mathbf{D}`` at the height ``1``, see [`cut_dendrogram`](@ref).

A correlation equal to the cutoff is not a link, so `t = 1` admits no link, and `t = 0` admits each correlation that is not zero. A tie between two merges goes to the pair of units that comes first in the order of the assets. [`WardLinkage`](@ref), [`CentroidLinkage`](@ref) and [`MedianLinkage`](@ref) can give a merge a height that is not an average or an extreme of the distances. Their height ``1`` then does not separate the links from the other pairs.

# Fields

$(DocStringExtensions.TYPEDFIELDS)

# Constructors

    CorrelationLinks(;
        linkage::AbstractLinkage = CompleteLinkage(),
        t::Union{<:Number, <:AbstractLinkThreshold} = AdaptiveLinkThreshold()
    ) -> CorrelationLinks

## Validation

  - If `t` is a number, `0 <= t <= 1`.

# Examples

```jldoctest
julia> CorrelationLinks(; t = 0.7)
CorrelationLinks
  linkage ┼ CompleteLinkage()
        t ┴ Float64: 0.7
```

# Related

  - [`BlockDiagonalCovariance`](@ref)
  - [`AdaptiveLinkThreshold`](@ref)
  - [`AbstractLinkage`](@ref)
  - [`linked_blocks`](@ref)
"""
@concrete struct CorrelationLinks <: AbstractAlgorithm
    """
    Linkage that makes blocks from the links, a member of [`AbstractLinkage`](@ref).
    """
    linkage
    """
    Cutoff that the absolute correlation of a pair must exceed. A number is one cutoff for each pair, and an [`AbstractLinkThreshold`](@ref) reads the count of the observations that the pair shares.
    """
    t
    function CorrelationLinks(linkage::AbstractLinkage,
                              t::Union{Number, AbstractLinkThreshold})
        assert_link_threshold(t)
        return new{typeof(linkage), typeof(t)}(linkage, t)
    end
end
function CorrelationLinks(; linkage::AbstractLinkage = CompleteLinkage(),
                          t::Union{Number, AbstractLinkThreshold} = AdaptiveLinkThreshold())::CorrelationLinks
    return CorrelationLinks(linkage, t)
end
"""
    assert_link_threshold(t::Number) -> Nothing
    assert_link_threshold(t::AbstractLinkThreshold) -> Nothing

Refuse a cutoff of a Correlation Link that is not in the closed unit interval.

A rule of [`AbstractLinkThreshold`](@ref) checks its fields in its own constructor.

# Arguments

  - `t`: The cutoff, or the rule that gives it.

# Validation

  - `0 <= t <= 1` when `t` is a number. A `DomainError` is thrown otherwise.

# Returns

  - `nothing`.

# Related

  - [`CorrelationLinks`](@ref)
  - [`assert_closed_unit_interval`](@ref)
"""
function assert_link_threshold(t::Number)::Nothing
    return assert_closed_unit_interval(t, :t)
end
function assert_link_threshold(::AbstractLinkThreshold)::Nothing
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the distance of each pair of units, the largest distance over their pairs of assets.

[`CorrelationLinks`](@ref) defines the distance. One pair of assets that is not a link sets the distance of its two units to `2`.

# Algorithm

 1. Start from a distance of zero between each two units.
 2. For each pair of assets of two different units, take `1 - |ρ|` where `|ρ|` exceeds the cutoff of the pair, and `2` elsewhere. A correlation of `NaN` exceeds no cutoff. A correlation above one, from rounding, counts as one, also for the comparison.
 3. Raise the distance of the two units to that value where it is larger.

# Arguments

  - `R`: Correlation of the assets, `assets × assets`.
  - `tau`: Cutoff of each pair, `assets × assets`.
  - `unit`: The unit of each asset, over `1:U`.

# Returns

  - `D::Matrix{<:Number}`: The symmetric distance matrix, `U × U`, with a zero diagonal.

# Related

  - [`CorrelationLinks`](@ref)
  - [`linked_blocks`](@ref)
"""
function unit_distance(R::MatNum, tau::MatNum, unit::VecInt)
    T = eltype(R)
    U = maximum(unit; init = 0)
    D = zeros(T, U, U)
    for j in axes(R, 2), i in 1:(j - 1)
        a, b = unit[i], unit[j]
        if a == b
            continue
        end
        r = min(abs(R[i, j]), one(T))
        d = r > tau[i, j] ? one(T) - r : T(2)
        D[a, b] = D[b, a] = max(D[a, b], d)
    end
    return D
end
"""
    linked_blocks(links::Nothing, R::MatNum, tau, unit::VecInt) -> VecInt
    linked_blocks(links::CorrelationLinks, R::MatNum, tau::MatNum, unit::VecInt) -> VecInt

Return the block of each asset, from its unit and from the links of the correlations.

# Algorithm

The method that Julia selects is the algorithm.

 1. `links` is `nothing`: no correlation makes a link, so the blocks are the units.
 2. [`CorrelationLinks`](@ref):
     1. Take the distance of the units with [`unit_distance`](@ref). With fewer than two units, the blocks are the units.
     2. Cluster the units under `links.linkage` with [`branch_ordered_hclust`](@ref). The order of the leaves has no effect on the blocks.
     3. Cut the tree at the height `1` with [`cut_dendrogram`](@ref), and give each asset the label of its unit.

# Arguments

  - `links`: The rule of the inferred links, or `nothing`.
  - `R`: Correlation of the assets that decides each link, `assets × assets`.
  - `tau`: Cutoff of each pair, `assets × assets`, from [`link_cutoffs`](@ref).
  - `unit`: The unit of each asset, over `1:U`.

# Returns

  - `block::Vector{<:Integer}`: One label for each asset, over `1:B`.

# Related

  - [`CorrelationLinks`](@ref)
  - [`unit_distance`](@ref)
  - [`cut_dendrogram`](@ref)
  - [`BlockDiagonalCovariance`](@ref)
"""
function linked_blocks(::Nothing, ::MatNum, ::Any, unit::VecInt)
    return unit
end
function linked_blocks(links::CorrelationLinks, R::MatNum, tau::MatNum, unit::VecInt)
    D = unit_distance(R, tau, unit)
    if size(D, 1) < 2
        return unit
    end
    res = branch_ordered_hclust(D, links.linkage, nothing)
    return cut_dendrogram(res; h = 1)[unit]
end

export AdaptiveLinkThreshold, CorrelationLinks
public AbstractLinkThreshold, link_cutoff
