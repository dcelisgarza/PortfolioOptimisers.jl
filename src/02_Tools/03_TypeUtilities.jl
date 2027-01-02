"""
    traverse_concrete_subtypes(t, ctarr::Option{<:AbstractVector} = nothing) -> AbstractVector

Collect every struct type below the abstract type `t` into `ctarr`, through a recursion over the subtypes of `t`.

A **struct type** is not the same as a concrete type. `InteractiveUtils.subtypes` gives a parametric struct as its `UnionAll`, and a `UnionAll` is not concrete. The function collects a parametric struct under its bare name, and `isconcretetype` is `false` for it. Every entry satisfies `isstructtype`. A caller that needs concrete types must set the parameters.

# Algorithm

 1. When `ctarr` is `nothing`, make it an empty `Vector{Type}`. A parametric struct is a `UnionAll` and any other struct is a `DataType`, and `Type` is the narrowest type that holds both. The recursion passes the same array down, so one array collects every branch.
 2. Read `sts`, the direct subtypes of `t`, with `InteractiveUtils.subtypes`.
 3. For each subtype `st` of `sts`, take one of two branches:
     1. `st` is not a struct type, so it is a further abstract type: call this function again on `st` with the same `ctarr`.
     2. `st` is a struct type: push `st` onto `ctarr`. The test is `isstructtype` and not `isconcretetype`, so the function collects a parametric struct.
 4. Return `ctarr`.

The recursion goes through the whole tree below `t`. It opens an abstract type at any depth and never collects it. The order of `ctarr` is the depth-first order of the tree, which follows the order that `InteractiveUtils.subtypes` gives.

# Arguments

  - `t`: The abstract type whose subtypes the function reads.
  - `ctarr`: Array that collects the struct types. If `nothing`, the function makes a new empty array.

# Returns

  - `types::AbstractVector`: An array holding every struct type that is a subtype, direct or indirect, of `t`. It is `ctarr`, or a new `Vector{Type}` when `ctarr` is `nothing`. A parametric struct appears as its `UnionAll`.

# Examples

```jldoctest
julia> abstract type MyAbstract end

julia> struct MyConcrete1 <: MyAbstract end

julia> struct MyConcrete2 <: MyAbstract end

julia> PortfolioOptimisers.traverse_concrete_subtypes(MyAbstract)
2-element Vector{Type}:
 MyConcrete1
 MyConcrete2
```

# Related

  - [`AbstractEstimator`](@ref)
  - [`AbstractAlgorithm`](@ref)
"""
function traverse_concrete_subtypes(t, ctarr::Option{<:AbstractVector} = nothing)
    if isnothing(ctarr)
        ctarr = Type[]
    end
    sts = InteractiveUtils.subtypes(t)
    for st in sts
        if !isstructtype(st)
            traverse_concrete_subtypes(st, ctarr)
        else
            push!(ctarr, st)
        end
    end
    return ctarr
end
"""
    concrete_typed_array(A::AbstractArray) -> Array{Union{...}}

Copy of `A` whose element type is the union of the types of its elements.

An array with an abstract element type, such as `Any`, costs a dynamic dispatch at each use of an element. The compiler can split a small union, so the copy can make later code faster.

The narrow type also costs compile time, because each new element type compiles again every method that takes the array or its holder. The split saves little where the code does much work for each element, such as a solve. So narrow a vector only where dispatch needs the narrow type, such as the turnover constraints of an estimator, or where the element type does not hold the type of an estimator. The folds of a [`MultiPeriodPredictionResult`](@ref) are of the second kind: the type of a [`PredictionResult`](@ref) does not hold the type of its optimiser, so the constructor narrows them. Do not narrow a vector of a Result that many verbs read when its element type holds the type of an estimator, or a vector of estimators, such as the `opti` of a [`Stacking`](@ref), which stores a `Vector{OptE_Opt_TD}`.

# Algorithm

 1. Read the concrete type of every element of `A` with `typeof.(A)`.
 2. Build the element type `Union{unique(typeof.(A))...}`, the union of only those types. A type that no element has is not in the union. Each type enters the union one time, so the time is linear in the length of `A`. A union of one argument for each element takes a time that is quadratic in the length.
 3. Splat `A` into a vector of that element type, which flattens `A` to one dimension.
 4. Reshape the vector to `size(A)`, and return it.

The function copies the elements into a new array, and each element keeps its type. The union comes from the values, so it is only as narrow as the contents of the array. For example, an `Any` array whose elements are all `Int64` becomes an array of `Int64`.

# Arguments

  - `A`: The input array.

# Returns

  - `A_new::Array{Union{...}}`: A new array with the shape of `A`. Its element type is the union of the types of the elements of `A`.

# Examples

```jldoctest
julia> A = Any[1, 2.0, 3];

julia> PortfolioOptimisers.concrete_typed_array(A)
3-element Vector{Union{Float64, Int64}}:
 1
 2.0
 3
```

# Related

  - [`ArrNum`](@ref)
"""
function concrete_typed_array(A::AbstractArray)
    # ADR 0067, amendments of 2026-11-02 and 2026-11-19, measure the compile cost of a narrow
    # type and list the library sites that narrow. `unique` keeps the union of one argument
    # for each distinct type: `Union{typeof.(A)...}` takes quadratic time in the length of `A`,
    # 0.4 s for 20 000 folds of one type (R73 of #1817). `map` and not the broadcast `typeof.(A)`,
    # at the same cost: JET follows the broadcast into a `BitVector` destination, which no
    # vector of types reaches, and reports a `convert` to `Bool` (#2400).
    return reshape(Union{unique(map(typeof, A))...}[A...], size(A))
end
"""
    concrete_typed_array_if_abstract(A::AbstractArray) -> AbstractArray

Narrow the element type of `A` with [`concrete_typed_array`](@ref), but only when that element type is abstract.

The generic vector methods of [`factory`](@ref) and [`port_opt_view`](@ref) rebuild a vector field one element at a time. A comprehension over a vector whose elements have different types can infer an abstract element type. Then each later use of an element costs a dynamic dispatch. A family that needs a narrow element type calls this function on the rebuilt vector.

# Algorithm

 1. Test `eltype(A)` with `isabstracttype`.
 2. The element type is abstract: return [`concrete_typed_array`](@ref) of `A`, which copies.
 3. The element type is not abstract: return `A`, which copies nothing. A concrete type, a `Union` and a `UnionAll` such as `Vector` all take this branch, because `isabstracttype` is `false` for each of them.

# Arguments

  - `A`: The rebuilt array.

# Returns

  - `A`: With no change if `eltype(A)` is not abstract, else [`concrete_typed_array`](@ref) of `A`.

# Examples

```jldoctest
julia> PortfolioOptimisers.concrete_typed_array_if_abstract([1, 2, 3])
3-element Vector{Int64}:
 1
 2
 3

julia> PortfolioOptimisers.concrete_typed_array_if_abstract(Any[1, 2.0])
2-element Vector{Union{Float64, Int64}}:
 1
 2.0
```

# Related

  - [`concrete_typed_array`](@ref)
  - [`factory`](@ref)
  - [`port_opt_view`](@ref)
"""
function concrete_typed_array_if_abstract(A::AbstractArray)
    return isabstracttype(eltype(A)) ? concrete_typed_array(A) : A
end
"""
    promoted_entries(A::AbstractArray) -> AbstractArray

Convert the numbers of `A` to one number type, when the element type of `A` does not state one.

[`realised_risk`](@ref) gives a `NaN` in the type of a series with a gap. The risk of a series with no gap can have the wider type of the measure. A vector of such risks then has an abstract element type. [`concrete_typed_array`](@ref) keeps the type of each entry in a `Union`. This function converts the entries to the promotion of their types.

# Algorithm

 1. `A` has no entry: return `A`.
 2. Otherwise take the type of [`panel_value_eltype`](@ref), and convert `A` to that element type. A concrete element type gives `A` itself, with no copy.

# Arguments

  - `A`: The numbers, or arrays of them.

# Returns

  - `A`: The same values, with one element type.

# Examples

```jldoctest
julia> PortfolioOptimisers.promoted_entries(Real[NaN32, 0.5])
2-element Vector{Float64}:
 NaN
   0.5
```

# Related

  - [`concrete_typed_array`](@ref)
  - [`panel_value_eltype`](@ref)
  - [`realised_risk`](@ref)
"""
function promoted_entries(A::AbstractArray)
    return isempty(A) ? A : convert(AbstractArray{panel_value_eltype(A)}, A)
end
"""
    narrow_mixed_vector(x, ::Type{T}, name::Symbol)

Narrow a vector whose elements are each a `T`, but whose element type is not a subtype of `T`, so that a keyword constructor accepts a literal that mixes the members of `T`.

A literal such as `[Turnover(…), TurnoverEstimator(…)]` infers the element type `Any`, because the two types share no supertype below it. A bound such as `AbstractVector{<:TnE_Tn}` refuses that vector, but it accepts each element. The keyword constructor of an estimator calls this function on such a field, so the caller writes the literal with no [`concrete_typed_array`](@ref). The function narrows the element type and does not erase it, because the methods that read such a field dispatch on its element type. [`concrete_typed_array_if_abstract`](@ref) checks no element, so a wrong element reaches the positional constructor, which raises a `MethodError` that names no field.

# Algorithm

 1. `x` is not a vector: return `x`.
 2. `eltype(x)` is a subtype of `T`: return `x`.
 3. Check that every element of `x` is a `T`.
 4. Return [`concrete_typed_array`](@ref) of `x`.

# Arguments

  - `x`: The value of the field.
  - `T`: The element type that the bound of the field accepts.
  - `name`: The name of the field, for the error message.

# Validation

  - Every element of a vector `x` that step 2 does not return is a `T`. The function throws an `ArgumentError` that names the field otherwise.

# Returns

  - `x`, or a copy of `x` whose element type is the union of the types of its elements.

# Examples

```jldoctest
julia> PortfolioOptimisers.narrow_mixed_vector(Any[1, 2.0], Real, :x)
2-element Vector{Union{Float64, Int64}}:
 1
 2.0

julia> PortfolioOptimisers.narrow_mixed_vector(1.0, Real, :x)
1.0
```

# Related

  - [`concrete_typed_array`](@ref)
  - [`concrete_typed_array_if_abstract`](@ref)
"""
function narrow_mixed_vector(x::AbstractVector, ::Type{T}, name::Symbol) where {T}
    if eltype(x) <: T
        return x
    end
    @argcheck(all(xi -> isa(xi, T), x),
              ArgumentError("every element of $name must be a $T, and an element of type $(typeof(x[findfirst(xi -> !isa(xi, T), x)])) is not"))
    return concrete_typed_array(x)
end
function narrow_mixed_vector(x, ::Type, ::Symbol)
    return x
end
"""
    float_if_integer(::Type{T}) -> Type
    float_if_integer(X::AbstractArray) -> AbstractArray
    float_if_integer(A::TimeSeries.TimeArray) -> TimeSeries.TimeArray
    float_if_integer(::Nothing) -> Nothing

Numeric type that holds the values of a computation over data of element type `T`, or the data `X` in that type. The type is the floating-point type that Base `float` gives for `T` when `T` is an `Integer`, and `T` for every other type.

This function is the one place where the library changes a numeric type to a floating-point type. An integer type cannot hold a mean, a variance, a weight or a `NaN`. Integer data are supported only where an integer is the natural type of the data, and a continuous kernel reads floating-point data. So the data types that a user builds convert integer data once, at construction, through the array method: [`ReturnsResult`](@ref), [`PricesResult`](@ref), [`NumericPanelField`](@ref) and [`TensorPanelField`](@ref). A kernel downstream takes the type of its data with `eltype` and does not call this function. A few sites still call the type method, where an integer is the natural type of their input: the price type of the ingestion layer, the integer codes of a [`CategoricalPanelField`](@ref) that a read fills with a fraction, and the `Bool` connection matrix of a graph traversal. `test/test_55_numeric_coercion_census.jl` holds the list of those sites.

The function keeps every other type. A `Float32` sample stays in `Float32`, and a `Rational` sample stays exact. The function does not convert an automatic-differentiation dual, or a number type from another package, to the type that `float` gives. A call of `float` on `T` does not make that distinction. The type of a division such as `one(T) / one(T)` does not make it either, because a number type can define the division in a different type.

# Algorithm

The method that Julia selects is the algorithm.

 1. `T` is a subtype of `Integer`, which includes `Bool`: return the floating-point type that Base `float` gives for `T`, for example `Float64` for `Int` and `BigFloat` for `BigInt`.
 2. `T` is any other type: return `T`.
 3. `X` has an `Integer` element type: return a copy of `X` in the type of step 1. A [`RepeatedObservations`](@ref) lift converts its parent and stays lazy.
 4. `X` has any other element type: return `X` itself, with no copy, so a view stays a view.
 5. A time array `A` with an `Integer` element type: return a time array with the same timestamps, column names and metadata, and its values converted as in step 3. A time array with any other element type: return `A` itself.
 6. `nothing`: return `nothing`, so an absent series of a [`ReturnsResult`](@ref) or a [`PricesResult`](@ref) passes through.

Dispatch makes the choice, which costs nothing at run time. Inference reads the returned type as a constant.

# Arguments

  - `T`: The element type of the data, usually `eltype` of an argument, or a `promote_type` of the element types of several arguments.
  - `X`: An array of data, or `nothing`.
  - `A`: A time array of data.

# Returns

  - `Tf::Type`: The floating-point type of `T` if `T <: Integer`, else `T`.
  - `Xf`: `X` or `A` in that type, or the argument itself.

# Examples

```jldoctest
julia> PortfolioOptimisers.float_if_integer(Int)
Float64

julia> PortfolioOptimisers.float_if_integer(Float32)
Float32

julia> PortfolioOptimisers.float_if_integer(Rational{Int})
Rational{Int64}

julia> PortfolioOptimisers.float_if_integer([1 2; 3 4])
2×2 Matrix{Float64}:
 1.0  2.0
 3.0  4.0

julia> X = [0.5 1.5];

julia> PortfolioOptimisers.float_if_integer(X) === X
true
```

# Related

  - [`concrete_typed_array`](@ref)
  - [`ReturnsResult`](@ref)
  - [`PricesResult`](@ref)
"""
float_if_integer(::Type{T}) where {T <: Integer} = float(T)
float_if_integer(::Type{T}) where {T} = T
function float_if_integer(X::AbstractArray{T}) where {T <: Integer}
    return convert(AbstractArray{float_if_integer(T)}, X)
end
float_if_integer(X::AbstractArray) = X
function float_if_integer(A::TimeSeries.TimeArray{T}) where {T <: Integer}
    return TimeSeries.TimeArray(TimeSeries.timestamp(A), float_if_integer(values(A)),
                                TimeSeries.colnames(A), TimeSeries.meta(A))
end
float_if_integer(A::TimeSeries.TimeArray) = A
float_if_integer(::Nothing) = nothing
"""
    widen_if_integer(::Type{T}) -> Type
    widen_if_integer(x::Number) -> Number
    widen_if_integer(X::AbstractArray) -> AbstractArray

Numeric type that holds the product of two sums of numbers of type `T`, or the number `x` or the array `X` in that type. The type is an exact, wider, signed integer type when `T` is an `Integer`, and `T` for every other type.

An integer that leaves its type wraps, and Julia gives no message. Observation weights keep the integer type of the user, because the sum of frequency weights is a count. A traded volume of each day as the weight reaches the sums below.

For `Int64` weights, a statistic that squares their sum, or sums their squares, wraps from a sum of about ``3 \\times 10^{9}``. A product of two pair weights, as in [`kendall_tau`](@ref), wraps from a sum of about ``8 \\times 10^{4}``. A narrower type wraps earlier, because the square of each weight stays in it. One `Int32` weight of 46341 is enough, or one `UInt8` weight of 16.

This function gives the type in which the statistic computes such a product. The type is signed because a statistic subtracts two of these products, and a negative difference wraps in an unsigned type.

The product stays an integer, so the statistic is exact until its first division. It then rounds once, to the bits of the narrower integer type wherever that type holds the product. [`float_if_integer`](@ref) is the function for data that a floating-point type must hold.

The sum of the weights itself must be in the range of `Int64`. `StatsBase` computes that sum when it builds the weights. A larger sum wraps, with no message.

# Algorithm

The method that Julia selects is the algorithm.

 1. `T` is a subtype of `Integer`: promote `T` with `Int`, the type in which Julia sums a narrower integer. Return the signed type of `widen` of the result. It is `Int128` for `Int32`, `Int64` and `UInt64`, and `BigInt` for `BigInt`.
 2. `T` is any other type: return `T`.
 3. `x` is a number: return `x` in the type of step 1 or 2. A number that is not an `Integer` returns itself.
 4. `X` is an array: when its element type is an `Integer`, return a new array. Each element is converted as in step 3. An array of an abstract element type, such as `Real`, does the same when it holds an `Integer`. Each other array returns itself, with no copy, and an empty array of an abstract element type does too.

# Arguments

  - `T`: The type of the numbers.
  - `x`: A number, such as the sum of the observation weights.
  - `X`: An array of numbers, such as the observation weights.

# Returns

  - `Tw::Type`: The wider integer type of `T` if `T <: Integer`, else `T`.
  - `xw`: `x` or `X` in that type, or the argument itself.

# Examples

```jldoctest
julia> PortfolioOptimisers.widen_if_integer(Int32)
Int128

julia> PortfolioOptimisers.widen_if_integer(UInt64)
Int128

julia> PortfolioOptimisers.widen_if_integer(Float32)
Float32

julia> 12_000_000_000^2
-3573952589676412928

julia> PortfolioOptimisers.widen_if_integer(12_000_000_000)^2
144000000000000000000
```

# Related

  - [`signed_if_integer`](@ref)
  - [`float_if_integer`](@ref)
  - [`weight_observation_count`](@ref)
  - [`kish_frequency_weights`](@ref)
  - [`kendall_tau`](@ref)
"""
function widen_if_integer(::Type{T}) where {T <: Integer}
    return signed(widen(promote_type(T, Int)))
end
widen_if_integer(::Type{T}) where {T} = T
widen_if_integer(x::Integer) = convert(widen_if_integer(typeof(x)), x)
widen_if_integer(x::Number) = x
function widen_if_integer(X::AbstractArray{T}) where {T <: Integer}
    return isconcretetype(T) || !isempty(X) ? widen_if_integer.(X) : X
end
function widen_if_integer(X::AbstractArray{T}) where {T}
    return isconcretetype(T) || !any(x -> isa(x, Integer), X) ? X : widen_if_integer.(X)
end
"""
    signed_if_integer(::Type{T}) -> Type
    signed_if_integer(x::Number) -> Number

Numeric type in which two sums of numbers of type `T` subtract, or the number `x` in that type. The type is a signed integer type that holds the sum when `T` is an `Integer`, and `T` for every other type.

Julia sums the unsigned integers in `UInt64`, and a negative difference of two such sums wraps with no message. A count of the weighted observations is such a sum, and a statistic subtracts one count from another. A signed integer keeps the type of its sum, so a count of `Int64` weights has no cost. Use [`widen_if_integer`](@ref) for a product of two sums.

# Algorithm

The method that Julia selects is the algorithm.

 1. `T` is `UInt64` or `UInt128`: return the type of [`widen_if_integer`](@ref). No signed type of the same size holds each number of `T`.
 2. `T` is any other subtype of `Integer`: promote `T` with `Int`. It is `Int64` for `Int32` and `UInt32`.
 3. `T` is any other type: return `T`.
 4. `x` is a number: return `x` in the type of its step. A number that is not an `Integer` returns itself.

# Arguments

  - `T`: The type of the numbers.
  - `x`: A number, such as the sum of the observation weights.

# Returns

  - `Ts::Type`: The signed integer type of `T` if `T <: Integer`, else `T`.
  - `xs::Number`: `x` in that type, or `x` itself.

# Examples

```jldoctest
julia> PortfolioOptimisers.signed_if_integer(UInt64)
Int128

julia> PortfolioOptimisers.signed_if_integer(Int32)
Int64

julia> PortfolioOptimisers.signed_if_integer(0.5)
0.5
```

# Related

  - [`widen_if_integer`](@ref)
  - [`observation_weight_count`](@ref)
  - [`replicated_observation_count`](@ref)
  - [`comovement_gram`](@ref)
  - [`gerber_comovement!`](@ref)
"""
signed_if_integer(::Type{T}) where {T <: Integer} = promote_type(T, Int)
signed_if_integer(::Type{T}) where {T <: Union{UInt64, UInt128}} = widen_if_integer(T)
signed_if_integer(::Type{T}) where {T} = T
signed_if_integer(x::Integer) = convert(signed_if_integer(typeof(x)), x)
signed_if_integer(x::Number) = x
"""
    holding_tolerance(::Type{T}) where {T} -> T
    holding_tolerance(::Type{T}) where {T <: Union{Integer, Rational}} -> T

Return the largest weight of type `T` that is no holding.

A solver stops near a zero weight and not on it. An interior-point solver stops when the product of each weight and its reduced cost is about the gap ``\\mu``. An asset that is near to its entry in the book has a reduced cost as small as its weight. It thus keeps a weight of about ``\\sqrt{\\mu}``.

The tolerance of the solver gives ``\\mu``, and the number type of the model does not. A usual tolerance is ``10^{-8}``, which is about ``\\sqrt{\\epsilon}`` of a `Float64`. A type with a coarser epsilon cannot reach that gap, and its own epsilon takes the place. The value does not grow with the number of assets. A solver with a looser tolerance leaves more, and this function does not see the solver.

The weights are shares of a capital of one. [`PreviousWeights`](@ref) asks about the whole book and compares the value with a share of the gross weight. [`is_holding`](@ref) asks about one asset and compares it with the weight.

# Algorithm

 1. `T` is a subtype of `Integer` or `Rational`: return `zero(T)`. These types do not round, and no solver gives them.
 2. `T` is any other type: take the larger of `eps(T)` and `sqrt(eps(Float64))`, and return its square root.

# Arguments

  - `T`: The number type of the weights.

# Returns

  - `tol::T`: The largest weight, a non-negative value of type `T`.

# Examples

```jldoctest
julia> PortfolioOptimisers.holding_tolerance(Float64)
0.0001220703125

julia> PortfolioOptimisers.holding_tolerance(Float32)
0.00034526698f0

julia> PortfolioOptimisers.holding_tolerance(Rational{Int})
0//1
```

# Related

  - [`is_holding`](@ref)
  - [`PreviousWeights`](@ref)
  - [`lost_holdings`](@ref)
  - [`weights_bound_tolerance`](@ref)
"""
holding_tolerance(::Type{T}) where {T} = sqrt(max(eps(T), convert(T, sqrt(eps(Float64)))))
holding_tolerance(::Type{T}) where {T <: Union{Integer, Rational}} = zero(T)
"""
    is_holding(w::Number, tol::Nothing) -> Bool
    is_holding(w::Number, tol::Number) -> Bool

Whether the weight `w` of an asset is a holding, or a rest that the solver left near zero.

Three parts of the library ask this question about a weight of a solver. They are the fixed terms of a [`Fees`](@ref), the report of a Held Gap, and the unknown entries of a factor attribution. A weight that the library sets to zero itself keeps the exact test.

The value is a share of the capital. It is no share of the gross weight, because a caller can hold a part of the weights alone. A weight that is `NaN` is a holding, because nothing states that it is none.

# Algorithm

 1. With a `tol` of `nothing`, take [`holding_tolerance`](@ref) of the type of `w`.
 2. Return `false` when the size of `w` is at most that value, and `true` otherwise.

# Arguments

  - `w`: The weight of one asset.
  - $(arg_dict[:tol_hold])

# Returns

  - `flag::Bool`: `true` when `w` is a holding.

# Examples

```jldoctest
julia> PortfolioOptimisers.is_holding(2.4e-7, nothing)
false

julia> PortfolioOptimisers.is_holding(2.4e-7, 0)
true

julia> PortfolioOptimisers.is_holding(-0.01, nothing)
true
```

# Related

  - [`holding_tolerance`](@ref)
  - [`assert_holding_tolerance`](@ref)
  - [`calc_fixed_fees`](@ref)
  - [`held_gap_pairs`](@ref)
"""
is_holding(w::Number, ::Nothing) = is_holding(w, holding_tolerance(typeof(w)))
is_holding(w::Number, tol::Number) = !(abs(w) <= tol)
"""
    assert_holding_tolerance(tol::Option{<:Number}) -> Nothing

Check the tolerance that decides when a weight is a holding.

# Arguments

  - $(arg_dict[:tol_hold])

# Validation

  - `0 <= tol < 1` when `tol` is not `nothing`, else a `DomainError`.

# Returns

  - `nothing`.

# Related

  - [`is_holding`](@ref)
  - [`Fees`](@ref)
  - [`PreviousWeights`](@ref)
"""
assert_holding_tolerance(::Nothing)::Nothing = nothing
function assert_holding_tolerance(tol::Number)::Nothing
    @argcheck(0 <= tol < 1, DomainError(tol, "0 <= tol < 1 must hold. Got\ntol => $tol"))
    return nothing
end

export concrete_typed_array
public traverse_concrete_subtypes
