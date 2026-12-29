"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the two forms of the size of a part of a set: a [`CountOf`](@ref) of its members and a [`FractionOf`](@ref) of the set.

A field that takes a part of a set holds one of the two members, such as the assets that a subset draws, the rows of a window or the neighbours of a period. The type of the member selects the reading, and the type of the number inside it does not. Julia promotes the elements of a vector literal to one type, so a search grid can turn the plain count `3` into `3.0`. A `CountOf(3)` keeps its type in the same grid.

A member checks its value and does no rounding. The size of the set is known only to the reader, so each reader rounds a fraction of its own set, with [`fraction_count`](@ref). The field `rounding` of the [`FractionOf`](@ref) states the direction. By default it is `nothing`, and the reader then rounds by the rule of its source. So one fraction can give a different count at two sites. `RoundDown` keeps no more than the fraction, and `RoundUp` keeps no less.

A field of this kind also takes a plain number, through [`count_or_fraction`](@ref). An `Integer` is a count and any other real number is a fraction. The plain form is a shorthand, and the wrapper is the form to prefer. A plain `1.0` is refused, because a grid can promote the count `1` to it.

# Interfaces

The family is closed. Each reader dispatches on [`CountOf`](@ref) and on [`FractionOf`](@ref), and holds one method for each. A new member needs a method at every reader, so the library adds no member.

# Related

  - [`CountOf`](@ref)
  - [`FractionOf`](@ref)
  - [`count_or_fraction`](@ref)
  - [`fraction_count`](@ref)
"""
abstract type AbstractCountOrFraction <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

The size of a part of a set, stated as a number of its members.

The reader takes `val` members. It clamps `val` to the size of the set where the set can be smaller, and the docstring of each field states whether it clamps or refuses.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    CountOf(;
        val::Integer
    ) -> CountOf

Keywords correspond to the struct's fields. No count suits every set, so `val` has no default.

## Validation

  - `val >= 1`. A `DomainError` is thrown otherwise.

# Examples

```jldoctest
julia> CountOf(3)
CountOf
  val ┴ Int64: 3
```

# Related

  - [`AbstractCountOrFraction`](@ref)
  - [`FractionOf`](@ref)
  - [`count_or_fraction`](@ref)
"""
struct CountOf{T} <: AbstractCountOrFraction
    """
    The number of members of the set.
    """
    val::T
    # The struct is written by hand, and not with `@concrete`, because `@concrete` appends a
    # generic positional constructor that skips this one. `CountOf(5.0)` would then hold a
    # count that is not an `Integer`. The positional form is the main form of this type.
    function CountOf(val::Integer)
        @argcheck(val >= one(val),
                  DomainError(val,
                              "`CountOf.val` is $val, and a count of the members of a set is at least one. State a positive `Integer`, or state the part as a `FractionOf` of the set."))
        return new{typeof(val)}(val)
    end
end
function CountOf(; val::Integer)::CountOf
    return CountOf(val)
end
"""
$(DocStringExtensions.TYPEDEF)

The size of a part of a set, stated as a fraction of the size of the set.

The reader takes the part `val` of the size of its set. Where it needs a whole number of members, it rounds the part to a count with [`fraction_count`](@ref).

The field `rounding` states the `RoundingMode` of that count. The default `nothing` leaves the direction to the reader, and the docstring of each field that takes a fraction states it. A stated mode replaces the direction of the reader, and it does not replace a limit such as the least count of one member.

The mode acts only where the reader needs a whole number of the set. A reader that needs a real number does not read it. Examples are the significance level of a tail, the effective number of assets of a norm ceiling, the least share `min_solved` of a meta-optimiser, and the quantile of a [`PathLength`](@ref). A [`HopCount`](@ref) rounds its quantile to a number of hops. A hop is not a member of a set, so a `HopCount` reads its own `rounding` alone.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    FractionOf(;
        val::Real,
        rounding::Option{<:RoundingMode} = nothing
    ) -> FractionOf
    FractionOf(val::Real; rounding::Option{<:RoundingMode} = nothing) -> FractionOf
    FractionOf(val::Real, rounding::Option{<:RoundingMode}) -> FractionOf

Keywords correspond to the struct's fields. No fraction suits every set, so `val` has no default.

## Validation

  - `0 < val <= 1`. A `DomainError` is thrown otherwise. `val = 1` is the whole set.

# Examples

```jldoctest
julia> FractionOf(0.2)
FractionOf
  val ┴ Float64: 0.2

julia> FractionOf(0.2; rounding = RoundUp)
FractionOf
       val ┼ Float64: 0.2
  rounding ┴ RoundingMode{:Up}: RoundingMode{:Up}()
```

# Related

  - [`AbstractCountOrFraction`](@ref)
  - [`CountOf`](@ref)
  - [`count_or_fraction`](@ref)
  - [`fraction_count`](@ref)
  - [`fraction_round`](@ref)
"""
struct FractionOf{T, R} <: AbstractCountOrFraction
    """
    The fraction of the set, in `(0, 1]`.
    """
    val::T
    """
    The `RoundingMode` of the count that a reader takes from the fraction, or `nothing` for the direction of the reader.
    """
    rounding::R
    # Written by hand for the reason that `CountOf` states: the generic constructor of
    # `@concrete` would take `FractionOf(0.5 + 0im)`.
    function FractionOf(val::Real, rounding::Option{<:RoundingMode})
        @argcheck(zero(val) < val <= one(val),
                  DomainError(val,
                              "`FractionOf.val` is $val, and a fraction of a set is in `(0, 1]`. A value of one is the whole set. State a number of members as a `CountOf`."))
        return new{typeof(val), typeof(rounding)}(val, rounding)
    end
end
function FractionOf(val::Real; rounding::Option{<:RoundingMode} = nothing)::FractionOf
    return FractionOf(val, rounding)
end
function FractionOf(; val::Real, rounding::Option{<:RoundingMode} = nothing)::FractionOf
    return FractionOf(val, rounding)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Names the fields of a [`FractionOf`](@ref) that its `show` prints: `val`, and `rounding` when the fraction states a mode.

A fraction with no mode prints its value alone, because the direction is then the one of the reader.

# Arguments

  - `f`: The fraction. The method reads only its `rounding` field.

# Returns

  - `fields::Tuple`: The field names to render, which is `(:val,)` with no mode and `(:val, :rounding)` with one.

# Related

  - [`FractionOf`](@ref)
  - [`show_fields`](@ref)
"""
function show_fields(f::FractionOf)
    return isnothing(f.rounding) ? (:val,) : (:val, :rounding)
end
"""
    assert_least_count(n::Number, lo::Integer, what::Sym_Str) -> Nothing
    assert_least_count(n::CountOf, lo::Integer, what::Sym_Str) -> Nothing
    assert_least_count(::Option{<:UnresolvedValue}, ::Integer, ::Sym_Str) -> Nothing

Refuse a count that is smaller than its least value.

The check compares `n` with `lo`, and it does not subtract, because a difference of an unsigned count wraps to a large number and passes.

A [`FractionOf`](@ref) and an [`UnresolvedValue`](@ref) state no count at construction, so the third method checks nothing. The reader checks the count that it computes.

# Arguments

  - `n`: The count, as the caller or a callable gives it.
  - `lo`: The least value.
  - `what`: The name of the count in the message.

# Validation

  - `n` is finite, and `n >= lo`. Raises a `DomainError`.

# Returns

  - `nothing`.

# Related

  - [`CountOf`](@ref)
  - [`get_subset_size`](@ref)
  - [`window_row_count`](@ref)
  - [`get_n_subsets`](@ref)
  - [`OptimalNumberClusters`](@ref)
"""
function assert_least_count(n::Number, lo::Integer, what::Sym_Str)::Nothing
    assert_nonempty_finite_val(n, what)
    @argcheck(n >= lo, DomainError(n, "$what must be at least $lo, got $n"))
    return nothing
end
function assert_least_count(n::CountOf, lo::Integer, what::Sym_Str)::Nothing
    return assert_least_count(n.val, lo, what)
end
function assert_least_count(::Option{<:UnresolvedValue}, ::Integer, ::Sym_Str)::Nothing
    return nothing
end
function assert_resource_cap(val::CountOf, cap::Integer, sym::Sym_Str,
                             knob::Sym_Str)::Nothing
    return assert_resource_cap(val.val, cap, sym, knob)
end
"""
    count_or_fraction(x::Option{<:UnresolvedValue})
    count_or_fraction(x::Integer)
    count_or_fraction(x::Real)

Return the [`AbstractCountOrFraction`](@ref) that a field of a part of a set holds, or the value that the field holds in its place.

The constructor of each such field calls this function, so a plain number becomes a [`CountOf`](@ref) or a [`FractionOf`](@ref), and each reader dispatches on the two members alone. A plain number is the shorthand of [`AbstractCountOrFraction`](@ref): the type of the number selects the member.

The function is a repair at a constructor, so it returns unchanged each value that needs no repair: `nothing`, a member of the family, a rule or a function that computes the part, and a [`TimeDependent`](@ref) schedule. Each of these is an [`UnresolvedValue`](@ref) or `nothing`. Each other type is a `MethodError`.

# Algorithm

 1. Return `nothing`, a member of the family, or another [`UnresolvedValue`](@ref) unchanged.
 2. Return `CountOf(x)` for an `Integer`. `Bool` is an `Integer`, so `true` is a count of one.
 3. Refuse `x == 1` for any other real number. Return `FractionOf(x)` otherwise.

# Validation

  - A plain real number that is not an `Integer` and equals one throws a `DomainError`. A search grid promotes the count `1` to `1.0`, and the whole set is a different part. State `CountOf(1)` or `FractionOf(1.0)`.
  - The constructors of [`CountOf`](@ref) and [`FractionOf`](@ref) check the range.

# Returns

  - `x::Option{<:UnresolvedValue}`: A [`CountOf`](@ref) for an `Integer`, a [`FractionOf`](@ref) for each other real number, and `x` unchanged otherwise.

# Examples

```jldoctest
julia> PortfolioOptimisers.count_or_fraction(3)
CountOf
  val ┴ Int64: 3

julia> PortfolioOptimisers.count_or_fraction(0.2)
FractionOf
  val ┴ Float64: 0.2
```

# Related

  - [`AbstractCountOrFraction`](@ref)
  - [`CountOf`](@ref)
  - [`FractionOf`](@ref)
  - [`UnresolvedValue`](@ref)
"""
function count_or_fraction(x::Option{<:UnresolvedValue})
    return x
end
function count_or_fraction(x::Integer)::CountOf
    return CountOf(x)
end
function count_or_fraction(x::Real)::FractionOf
    @argcheck(x != one(x),
              DomainError(x,
                          "a plain `$x` is not read as a part of a set. A search grid promotes the count `1` to `1.0`, and the whole set is a different part, so the library refuses to guess. State `CountOf(1)` for one member or `FractionOf(1.0)` for the whole set."))
    return FractionOf(x)
end
"""
    const Real_CountFraction = Union{Real, AbstractCountOrFraction}

Alias for every value that a field of a part of a set accepts: a plain number, which [`count_or_fraction`](@ref) reads by its type, or a member of [`AbstractCountOrFraction`](@ref).

# Related

  - [`AbstractCountOrFraction`](@ref)
  - [`count_or_fraction`](@ref)
"""
const Real_CountFraction = Union{Real, AbstractCountOrFraction}
"""
    const VecReal_CountFraction = AbstractVector{<:Real_CountFraction}

Alias for a vector whose entries are each a [`Real_CountFraction`](@ref).

# Related

  - [`Real_CountFraction`](@ref)
  - [`Real_CountFraction_VecReal_CountFraction`](@ref)
"""
const VecReal_CountFraction = AbstractVector{<:Real_CountFraction}
"""
    const Real_CountFraction_VecReal_CountFraction = Union{Real_CountFraction,
                                                           VecReal_CountFraction}

Alias for one [`Real_CountFraction`](@ref), or a vector of them. A slot of cardinality caps takes this type, with one cap for each set.

# Related

  - [`Real_CountFraction`](@ref)
  - [`VecReal_CountFraction`](@ref)
  - [`cardinality_cap`](@ref)
"""
const Real_CountFraction_VecReal_CountFraction = Union{Real_CountFraction,
                                                       VecReal_CountFraction}
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the largest number of members whose share of a set of size `n` is at most `f`.

A plain `floor(f * n)` can be one too small, because the product can round below a whole number. The product of `0.29` and `100` is `28.999999999999996`. This function compares the share of the count with the fraction, so `0.29` of `100` members is `29`.

# Algorithm

 1. Round `f * n` to the nearest integer `c`.
 2. When `c` is positive and `c / n > f`, subtract one from `c`. A set with no member gives zero.
 3. Return `c`.

# Arguments

  - `f`: The fraction of the set, such as the `val` of a [`FractionOf`](@ref).
  - `n`: The size of the set, `n >= 0`.

# Returns

  - `c::Int`: The number of members. It is zero when the share of one member is more than the fraction.

# Examples

```jldoctest
julia> PortfolioOptimisers.fraction_floor(0.29, 100)
29

julia> PortfolioOptimisers.fraction_floor(0.5, 7)
3
```

# Related

  - [`FractionOf`](@ref)
  - [`fraction_ceil`](@ref)
  - [`fraction_round`](@ref)
  - [`mcd_subset_size`](@ref)
  - [`cross_sectional_core_rows`](@ref)
"""
function fraction_floor(f::Number, n::Real)::Int
    c = round(Int, f * n)
    # A count of zero is the floor already, and a set with no member has no share to compare.
    return c > 0 && c * one(f) / n > f ? c - 1 : c
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the smallest number of members whose share of a set of size `n` is at least `f`.

A plain `ceil(f * n)` can be one too large, because the product can round above a whole number. The product of `0.07` and `100` is `7.000000000000001`. This function compares the share of the count with the fraction, so `0.07` of `100` members is `7`.

# Algorithm

 1. Round `f * n` to the nearest integer `c`.
 2. When `n` is positive and `c / n < f`, add one to `c`. A set with no member gives zero.
 3. Return `c`.

# Arguments

  - `f`: The fraction of the set, such as the `val` of a [`FractionOf`](@ref) or a significance level.
  - `n`: The size of the set, `n >= 0`.

# Returns

  - `c::Int`: The number of members. It is at least one when `f` and `n` are positive.

# Examples

```jldoctest
julia> PortfolioOptimisers.fraction_ceil(0.07, 100)
7

julia> PortfolioOptimisers.fraction_ceil(0.5, 7)
4
```

# Related

  - [`FractionOf`](@ref)
  - [`fraction_floor`](@ref)
  - [`fraction_round`](@ref)
  - [`ep_sbar`](@ref)
  - [`lower_tail_dependence`](@ref)
  - [`HillTailDecay`](@ref)
  - [`RadialTailDecay`](@ref)
  - [`mcd_subset_size`](@ref)
"""
function fraction_ceil(f::Number, n::Real)::Int
    c = round(Int, f * n)
    # A set with no member has no share to compare.
    return n > 0 && c * one(f) / n < f ? c + 1 : c
end
"""
    fraction_round(f::Number, n::Real, r::RoundingMode{:Nearest})
    fraction_round(f::Number, n::Real, r::Union{RoundingMode{:NearestTiesUp}, RoundingMode{:NearestTiesAway}})
    fraction_round(f::Number, n::Real, r::Union{RoundingMode{:Down}, RoundingMode{:ToZero}})
    fraction_round(f::Number, n::Real, r::Union{RoundingMode{:Up}, RoundingMode{:FromZero}})

Returns the number of members of a set of size `n` that the fraction `f` gives, rounded by the mode `r`.

The result is `round(Int, f * n, r)` computed exactly. A plain `round(Int, f * n, r)` reads the product, which can land on the wrong side of a whole number or of a half. The product of `0.575` and `100` is `57.49999999999999`, so `round(Int, 0.575 * 100, RoundNearestTiesUp)` is `57` and not `58`. This function counts the members with [`fraction_floor`](@ref) and [`fraction_ceil`](@ref). Each compares the share of a count with the fraction, so it finds the whole number or the half that the product misses.

A fraction of a set and the size of the set are not negative, so `f n >= 0`. Over that domain, `RoundToZero` is `RoundDown`, `RoundFromZero` is `RoundUp`, and `RoundNearestTiesAway` is `RoundNearestTiesUp`. Each mode that `round(Int, x, r)` takes has a method.

# Algorithm

 1. For `RoundDown` or `RoundToZero`, return [`fraction_floor`](@ref)`(f, n)`.
 2. For `RoundUp` or `RoundFromZero`, return [`fraction_ceil`](@ref)`(f, n)`.
 3. For a nearest mode, take `h = fraction_floor(f, 2n)`, the number of half members.
 4. For `RoundNearestTiesUp` or `RoundNearestTiesAway`, return `(h + 1) ÷ 2`.
 5. For `RoundNearest`, `f n` is the exact half `h / 2` when `h` is odd and `fraction_ceil(f, 2n) == h`. Then return the even one of `(h - 1) / 2` and `(h + 1) / 2`. Otherwise, return `(h + 1) ÷ 2`.

# Arguments

  - `f`: The fraction of the set, such as the `val` of a [`FractionOf`](@ref).
  - `n`: The size of the set, `n >= 0`.
  - `r`: The `RoundingMode`.

# Returns

  - `c::Int`: The number of members, `f n` rounded by `r`.

# Examples

```jldoctest
julia> PortfolioOptimisers.fraction_round(0.5, 5, RoundNearestTiesUp)
3

julia> PortfolioOptimisers.fraction_round(0.5, 5, RoundNearest)
2

julia> PortfolioOptimisers.fraction_round(0.575, 100, RoundNearestTiesUp)
58

julia> PortfolioOptimisers.fraction_round(0.5, 5, RoundDown)
2
```

# Related

  - [`FractionOf`](@ref)
  - [`fraction_floor`](@ref)
  - [`fraction_ceil`](@ref)
  - [`fraction_count`](@ref)
"""
function fraction_round(f::Number, n::Real, ::RoundingMode{:Nearest})::Int
    h = fraction_floor(f, 2 * n)
    # An odd count of halves that is also the ceiling is an exact half, and it goes to the
    # even neighbour.
    if isodd(h) && fraction_ceil(f, 2 * n) == h
        m = div(h, 2)
        return m + isodd(m)
    end
    return div(h + 1, 2)
end
function fraction_round(f::Number, n::Real,
                        ::Union{RoundingMode{:NearestTiesUp},
                                RoundingMode{:NearestTiesAway}})::Int
    return div(fraction_floor(f, 2 * n) + 1, 2)
end
function fraction_round(f::Number, n::Real,
                        ::Union{RoundingMode{:Down}, RoundingMode{:ToZero}})::Int
    return fraction_floor(f, n)
end
function fraction_round(f::Number, n::Real,
                        ::Union{RoundingMode{:Up}, RoundingMode{:FromZero}})::Int
    return fraction_ceil(f, n)
end
"""
    round_count(x::Real, r::RoundingMode) -> Int
    round_count(x::Real, r::Union{RoundingMode{:NearestTiesUp}, RoundingMode{:NearestTiesAway}}) -> Int

Returns the real number `x`, at least zero, rounded to a count by the mode `r`.

The result is `round(Int, x, r)`, for each type of `x`. `BigFloat` has no `round` for the two modes that send a half up, and Base raises a `MethodError` there. `RoundNearestTiesUp` is the default mode of the library. This function thus gives each of those two modes a form that needs `floor` alone. Use [`fraction_round`](@ref) for a fraction of a set, because the product of the fraction and the size can hide a half.

# Algorithm

 1. For `RoundNearestTiesUp` or `RoundNearestTiesAway`, take the floor `c` of `x`. Return `c` when `x - c` is less than one half, and `c + 1` otherwise. The difference is exact, and the two modes agree because `x` is not negative.
 2. For each other mode, return `round(Int, x, r)`.

# Arguments

  - `x`: The number, `x >= 0`.
  - `r`: The `RoundingMode`.

# Returns

  - `c::Int`: The count.

# Examples

```jldoctest
julia> PortfolioOptimisers.round_count(6.5, RoundNearestTiesUp)
7

julia> PortfolioOptimisers.round_count(big"6.5", RoundNearestTiesUp)
7

julia> PortfolioOptimisers.round_count(big"6.5", RoundNearest)
6
```

# Related

  - [`fraction_round`](@ref)
  - [`bin_rounding`](@ref)
  - [`decay_half_life`](@ref)
"""
function round_count(x::Real, r::RoundingMode)::Int
    return round(Int, x, r)
end
function round_count(x::Real,
                     ::Union{RoundingMode{:NearestTiesUp}, RoundingMode{:NearestTiesAway}})::Int
    c = floor(Int, x)
    return 2 * (x - c) < 1 ? c : c + 1
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the number of members of a set of size `n` that the fraction `f` states.

This function picks the mode. A mode that the fraction states wins, and `default`, the direction of the reader, acts for a fraction that states none. A reader that needs a whole number calls this function, and applies its own limits to the result. The one exception is [`cross_sectional_core_rows`](@ref), which reads the mode itself. Its bound with no mode is strict, and no `default` gives a strict bound.

# Algorithm

 1. Take `f.rounding`, or `default` when it is `nothing`.
 2. Return [`fraction_round`](@ref)`(f.val, n, mode)`.

# Arguments

  - `f`: The fraction of the set.
  - `n`: The size of the set, `n >= 0`.
  - `default`: The `RoundingMode` of the reader.

# Returns

  - `c::Int`: The number of members. A mode that rounds down can give zero.

# Examples

```jldoctest
julia> PortfolioOptimisers.fraction_count(FractionOf(0.2), 18, RoundDown)
3

julia> PortfolioOptimisers.fraction_count(FractionOf(0.2; rounding = RoundUp), 18, RoundDown)
4
```

# Related

  - [`FractionOf`](@ref)
  - [`fraction_round`](@ref)
  - [`split_count`](@ref)
  - [`neighbour_count`](@ref)
  - [`rule_tail_count`](@ref)
  - [`resolve_cardinality_cap`](@ref)
  - [`cross_sectional_least_count`](@ref)
  - [`l1_active_count`](@ref)
  - [`get_subset_size`](@ref)
  - [`window_row_count`](@ref)
  - [`get_window_size`](@ref)
  - [`ep_sbar`](@ref)
"""
function fraction_count(f::FractionOf, n::Real, default::RoundingMode)::Int
    return fraction_round(f.val, n, something(f.rounding, default))
end
"""
    cardinality_cap(x::Option{<:Union{UnresolvedValue, Integer, VecInt}})
    cardinality_cap(x::Real)
    cardinality_cap(x::VecReal_CountFraction)

Return the value that a slot of cardinality caps holds.

A cap is the largest number of members of a set that a portfolio holds. A plain `Integer` is the resolved cap, so the slot holds it unchanged, and it reads as a [`CountOf`](@ref) of the same number. The Result of a fit holds the integer too, and a sub-problem writes it back to the slot. Any other plain number goes through [`count_or_fraction`](@ref), which reads it as a [`FractionOf`](@ref) and refuses `1.0`. A member of the family, a [`TimeDependent`](@ref) schedule and `nothing` need no repair, so the function returns them unchanged.

# Returns

  - `x`: The value of the slot. A vector that holds a value other than an `Integer` gives a vector of the repaired entries.

# Related

  - [`AbstractCountOrFraction`](@ref)
  - [`count_or_fraction`](@ref)
  - [`assert_cardinality_cap`](@ref)
  - [`resolve_cardinality_cap`](@ref)
"""
function cardinality_cap(x::Option{<:Union{UnresolvedValue, Integer, VecInt}})
    return x
end
function cardinality_cap(x::Real)
    return count_or_fraction(x)
end
function cardinality_cap(x::VecReal_CountFraction)
    return concrete_typed_array(map(cardinality_cap, x))
end
"""
    assert_cardinality_cap(check, cap, name::Symbol)
    assert_cardinality_cap(check, cap::AbstractVector, name::Symbol)

Check a slot of cardinality caps with `check`, entry by entry when the slot holds a vector.

`check` is the value check of the slot, [`assert_nonempty_gt0_finite_val`](@ref) or [`assert_nonempty_nonneg_finite_val`](@ref). It checks an `Integer`. It passes a member of [`AbstractCountOrFraction`](@ref), because the constructor of the member checked its value.

# Validation

  - `!isempty(cap)` for a vector. An [`IsEmptyError`](@ref) is thrown otherwise.
  - The rules of `check` for each `Integer`.

# Returns

  - `nothing`.

# Related

  - [`cardinality_cap`](@ref)
  - [`resolve_cardinality_cap`](@ref)
"""
function assert_cardinality_cap(check::F, cap, name::Symbol)::Nothing where {F}
    return check(cap, name)
end
function assert_cardinality_cap(check::F, cap::AbstractVector,
                                name::Symbol)::Nothing where {F}
    @argcheck(!isempty(cap), IsEmptyError("$name cannot be empty"))
    for c in cap
        check(c, name)
    end
    return nothing
end
"""
    resolve_cardinality_cap(cap::Option{<:Int_VecInt}, set)
    resolve_cardinality_cap(cap::CountOf, set)
    resolve_cardinality_cap(cap::FractionOf, n::Real)
    resolve_cardinality_cap(cap::FractionOf, ns::AbstractVector)
    resolve_cardinality_cap(cap::FractionOf, smtx::MatNum)
    resolve_cardinality_cap(cap::FractionOf, set::Nothing)
    resolve_cardinality_cap(caps::VecReal_CountFraction, sets)

Resolves a cardinality cap against its set, to the largest number of members that the portfolio holds.

Only a [`FractionOf`](@ref) reads the set. It rounds with [`fraction_count`](@ref), down by default, because a cap that rounds up can hold more than the stated fraction. A mode that the fraction states replaces that direction. The resolved number is at least one in each mode, so a small set keeps one member. A [`CountOf`](@ref) above the size of the set is a cap that does not bind, and it passes.

# Algorithm

 1. An `Integer`, a vector of them, and `nothing` need no resolution. Return `cap`.

 2. A [`CountOf`](@ref) gives its number.

 3. A [`FractionOf`](@ref) gives `max(fraction_count(cap, n, RoundDown), 1)`, with `n` the size of its set:

      + A number is the size itself.
      + A vector of sizes gives a vector, with one cap for each size.
      + A selection matrix of sub-groups has the size of its rows that select an asset. A sub-group that a view or the Investable Mask leaves with no asset is not a member of the set.

 4. A vector of caps resolves each entry against the entry of `sets` at the same position.

# Arguments

  - `cap`: The cap that the slot holds.
  - `set`, `sets`, `n`, `ns`, `smtx`: The set behind a fraction.

# Validation

  - A [`FractionOf`](@ref) with `set === nothing`, where the universe is not known. An [`IsNothingError`](@ref) is thrown.

# Returns

  - `cap::Option{<:Int_VecInt}`: The resolved cap, one cap for each set, or `nothing`.

# Examples

```jldoctest
julia> PortfolioOptimisers.resolve_cardinality_cap(FractionOf(0.2), 18)
3

julia> PortfolioOptimisers.resolve_cardinality_cap(FractionOf(0.2; rounding = RoundUp), 18)
4

julia> PortfolioOptimisers.resolve_cardinality_cap(CountOf(30), 18)
30

julia> PortfolioOptimisers.resolve_cardinality_cap(FractionOf(0.5), [1, 3, 4])
3-element Vector{Int64}:
 1
 1
 2
```

# Related

  - [`cardinality_cap`](@ref)
  - [`fraction_count`](@ref)
  - [`resolve_constraint_block`](@ref)
  - [`IntegerPhylogeny`](@ref)
"""
function resolve_cardinality_cap(cap::Option{<:Int_VecInt}, ::Any)
    return cap
end
function resolve_cardinality_cap(cap::CountOf, ::Any)
    return cap.val
end
function resolve_cardinality_cap(cap::FractionOf, n::Real)::Int
    return max(fraction_count(cap, n, RoundDown), 1)
end
function resolve_cardinality_cap(cap::FractionOf, ns::AbstractVector)
    return [resolve_cardinality_cap(cap, n) for n in ns]
end
function resolve_cardinality_cap(cap::FractionOf, smtx::MatNum)::Int
    n = count(row -> any(!iszero, row), eachrow(smtx))
    return max(fraction_count(cap, n, RoundDown), 1)
end
function resolve_cardinality_cap(cap::FractionOf, ::Nothing)
    return throw(IsNothingError("the cardinality cap $(cap.val) is a fraction of the assets, and the block resolves with no rows and no number of assets. State the cap as a `CountOf`, or resolve the block on its rows."))
end
function resolve_cardinality_cap(caps::VecReal_CountFraction, sets)
    return [resolve_cardinality_cap(cap, set) for (cap, set) in zip(caps, sets)]
end

export CountOf, FractionOf
public AbstractCountOrFraction
