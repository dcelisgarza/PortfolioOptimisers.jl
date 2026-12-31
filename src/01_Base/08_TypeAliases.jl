"""
    const VecNum = AbstractVector{<:Union{Number, JuMP.AbstractJuMPScalar}}

Alias for an abstract vector of numeric types or JuMP scalar types.

# Related

  - [`VecInt`](@ref)
  - [`MatNum`](@ref)
  - [`JuMP.AbstractJuMPScalar`](https://jump.dev/JuMP.jl/stable/api/JuMP/#JuMP.JuMP.AbstractJuMPScalar)
"""
const VecNum = AbstractVector{<:Union{Number, JuMP.AbstractJuMPScalar}}
"""
    const VecInt = AbstractVector{<:Integer}

Alias for an abstract vector of integer types.

# Related

  - [`VecNum`](@ref)
  - [`MatNum`](@ref)
  - [`ArrNum`](@ref)
"""
const VecInt = AbstractVector{<:Integer}
"""
    const MatNum = AbstractMatrix{<:Union{Number, JuMP.AbstractJuMPScalar}}

Alias for an abstract matrix of numeric types or JuMP scalar types.

# Related

  - [`VecNum`](@ref)
  - [`ArrNum`](@ref)
  - [`VecMatNum`](@ref)
"""
const MatNum = AbstractMatrix{<:Union{Number, JuMP.AbstractJuMPScalar}}
"""
    const ArrNum = AbstractArray{<:Union{Number, JuMP.AbstractJuMPScalar}}

Alias for an abstract array of numeric types or JuMP scalar types.

# Related

  - [`VecNum`](@ref)
  - [`MatNum`](@ref)
"""
const ArrNum = AbstractArray{<:Union{Number, JuMP.AbstractJuMPScalar}}
"""
    const Arr3Num = AbstractArray{<:Union{Number, JuMP.AbstractJuMPScalar}, 3}

Alias for an abstract 3-dimensional array of numeric types or JuMP scalar types.

It is [`ArrNum`](@ref) with the rank fixed at three, for data that is a stack of matrices and not one matrix. A window of time-varying features and an exposure history are such data. Every rank-3 array of the library holds its observations on its **last** axis, so the matrix of one observation, `view(A, :, :, t)`, is one contiguous block. A matrix over observations, such as the returns, holds them on its first axis. [`observation_axis`](@ref) states the rule. A method that dispatches on this alias keeps the 2-D and 3-D entry points apart with no `ndims` branch at run time.

# Related

  - [`VecNum`](@ref)
  - [`MatNum`](@ref)
  - [`ArrNum`](@ref)
  - [`observation_axis`](@ref)
"""
const Arr3Num = AbstractArray{<:Union{Number, JuMP.AbstractJuMPScalar}, 3}
"""
    const VecNum_MatNum = Union{VecNum, MatNum}

Alias for a union of an abstract vector of numeric types and an abstract matrix of numeric types.

# Related

  - [`VecNum`](@ref)
  - [`MatNum`](@ref)
"""
const VecNum_MatNum = Union{VecNum, MatNum}
"""
    const MatNum_Arr3Num = Union{MatNum, Arr3Num}

Alias for a union of an abstract matrix and an abstract 3-dimensional array of numeric types.

A Feature Matrix has one of two shapes. It is a static `assets × features` matrix, or a window of time-varying features, `assets × features × observations`, whose last axis holds the observations. [`PricesResult`](@ref) and [`ReturnsResult`](@ref) hold both shapes. [`FeatureDistance`](@ref) reads both, and it tells them apart by dispatch and not by an `ndims` branch.

# Related

  - [`MatNum`](@ref)
  - [`Arr3Num`](@ref)
"""
const MatNum_Arr3Num = Union{MatNum, Arr3Num}
"""
    const Num_VecNum = Union{Number, VecNum}

Alias for a union of a numeric type and an abstract vector of numeric types.

# Related

  - [`VecNum`](@ref)
  - [`ArrNum`](@ref)
"""
const Num_VecNum = Union{Number, VecNum}
"""
    const Func_VecNum = Union{Function, VecNum}

Alias for a union of a function and a vector of numeric types.

# Related

  - [`VecNum`](@ref)
  - [`Func_Num_VecNum`](@ref)
"""
const Func_VecNum = Union{Function, VecNum}
"""
    const Func_Num_VecNum = Union{Number, Func_VecNum}

Alias for a union of a function type, a numeric type and an abstract vector of numeric types.

# Related

  - [`Func_VecNum`](@ref)
"""
const Func_Num_VecNum = Union{Number, Func_VecNum}
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for custom value algorithms. A user writes a custom value algorithm to give an estimator a value that the library does not compute.

The methods that a subtype must implement depend on the estimator that reads it.

# Related

  - [`AbstractAlgorithm`](@ref)
  - [`CVal_Func_Num_VecNum`](@ref)
  - [`CustomValueExpectedReturns`](@ref)
"""
abstract type AbstractCustomValue <: AbstractAlgorithm end
"""
    const CVal_Func_Num_VecNum = Union{AbstractCustomValue, Func_Num_VecNum}

Alias for the two ways in which a caller gives a custom value. The caller gives an [`AbstractCustomValue`](@ref) algorithm, or one of the plain forms of [`Func_Num_VecNum`](@ref).

The `val` field of [`CustomValueExpectedReturns`](@ref) accepts both ways. One bound on that field keeps the two ways in agreement, so the alias exists.

# Related

  - [`AbstractCustomValue`](@ref)
  - [`Func_Num_VecNum`](@ref)
  - [`CustomValueExpectedReturns`](@ref)
"""
const CVal_Func_Num_VecNum = Union{AbstractCustomValue, Func_Num_VecNum}
"""
    const Num_ArrNum = Union{Number, ArrNum}

Alias for a union of a numeric type and an abstract array of numeric types.

# Related

  - [`ArrNum`](@ref)
  - [`VecNum`](@ref)
"""
const Num_ArrNum = Union{Number, ArrNum}
"""
    const PairStrNum = Pair{<:AbstractString, <:Number}

Alias for a pair of an abstract string and a numeric type.

# Related

  - [`DictStrNum`](@ref)
  - [`MultiEstValType`](@ref)
"""
const PairStrNum = Pair{<:AbstractString, <:Number}
"""
    const GSCVKey = Union{AbstractString, Expr, Symbol, ComposedFunction,
                          Accessors.PropertyLens, Accessors.IndexLens, Integer}

Alias for the type of a key of a grid search cross-validation. A key is an abstract string, an expression, a symbol, a composed function, an accessor lens, or an integer. An integer is the position of a step when the search tunes a `Pipeline`.

# Related

  - [`PairGSCV`](@ref)
  - [`DictGSCV`](@ref)
  - [`MultiGSCVValType`](@ref)
"""
const GSCVKey = Union{AbstractString, Expr, Symbol, ComposedFunction,
                      Accessors.PropertyLens, Accessors.IndexLens, Integer}
"""
    const RSCVVal = Union{AbstractVector, Distributions.Distribution}

Alias for the type of a value of a randomised search cross-validation. A value is an abstract vector or a distribution.

# Related

  - [`PairGSCV`](@ref)
  - [`DictGSCV`](@ref)
  - [`MultiGSCVValType`](@ref)
"""
const RSCVVal = Union{AbstractVector, Distributions.Distribution}
"""
    const PairGSCV = Pair{<:GSCVKey, <:AbstractVector}

Alias for a pair of a [`GSCVKey`](@ref) and an abstract vector.

# Related

  - [`DictGSCV`](@ref)
  - [`MultiGSCVValType`](@ref)
"""
const PairGSCV = Pair{<:GSCVKey, <:AbstractVector}
"""
    const DictStrNum = AbstractDict{<:AbstractString, <:Number}

Alias for an abstract dictionary with string keys and numeric values.

# Related

  - [`PairStrNum`](@ref)
  - [`MultiEstValType`](@ref)
"""
const DictStrNum = AbstractDict{<:AbstractString, <:Number}
"""
    const DictGSCV = AbstractDict{<:GSCVKey, <:AbstractVector}

Alias for an abstract dictionary with [`GSCVKey`](@ref) keys and abstract vector values.

# Related

  - [`PairGSCV`](@ref)
  - [`MultiGSCVValType`](@ref)
"""
const DictGSCV = AbstractDict{<:GSCVKey, <:AbstractVector}
"""
    const MultiEstValType = Union{DictStrNum, AbstractVector{<:PairStrNum}}

Alias for a union of a dictionary with string keys and numeric values, and a vector of string-number pairs.

# Related

  - [`DictStrNum`](@ref)
  - [`PairStrNum`](@ref)
  - [`EstValType`](@ref)
"""
const MultiEstValType = Union{DictStrNum, AbstractVector{<:PairStrNum}}
"""
    const MultiGSCVValType = Union{DictGSCV, AbstractVector{<:PairGSCV}}

Alias for a union of a [`DictGSCV`](@ref) and a vector of [`PairGSCV`](@ref) pairs.

# Related

  - [`DictGSCV`](@ref)
  - [`PairGSCV`](@ref)
  - [`VecMultiGSCVValType`](@ref)
  - [`MultiGSCVValType_VecMultiGSCVValType`](@ref)
"""
const MultiGSCVValType = Union{DictGSCV, AbstractVector{<:PairGSCV}}
"""
    const VecMultiGSCVValType = AbstractVector{<:MultiGSCVValType}

Alias for an abstract vector of `MultiGSCVValType` elements.

# Related

  - [`DictGSCV`](@ref)
  - [`PairGSCV`](@ref)
  - [`MultiGSCVValType`](@ref)
  - [`MultiGSCVValType_VecMultiGSCVValType`](@ref)
"""
const VecMultiGSCVValType = AbstractVector{<:MultiGSCVValType}
"""
    const MultiGSCVValType_VecMultiGSCVValType = Union{MultiGSCVValType,
                                                       VecMultiGSCVValType}

Alias for a union of a `MultiGSCVValType` and a `VecMultiGSCVValType`.

# Related

  - [`DictGSCV`](@ref)
  - [`PairGSCV`](@ref)
  - [`MultiGSCVValType`](@ref)
  - [`VecMultiGSCVValType`](@ref)
"""
const MultiGSCVValType_VecMultiGSCVValType = Union{MultiGSCVValType, VecMultiGSCVValType}
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for all estimator value algorithm types.

A subtype of `AbstractEstimatorValueAlgorithm` computes the value of a constraint or a bound over the universe, from the asset sets. An estimator slot that accepts a value can hold such an algorithm in the place of the value.

The family has branches by the shape of the value that the algorithm returns, because a slot accepts one shape and refuses the others. [`AbstractVectorEstimatorValueAlgorithm`](@ref) is the branch that returns a `Num_VecNum`, and [`VectorEstValType`](@ref) is the bound of a slot that accepts that branch. [`EstValType`](@ref) takes the branch as its type parameter. A slot that parses equations, such as the `val` of [`LinearConstraintEstimator`](@ref), takes an [`EqnType`](@ref), and no branch of this family is an `EqnType`.

# Interfaces

To implement a new estimator value algorithm, subtype the branch of `AbstractEstimatorValueAlgorithm` for the shape of the value that it returns, with a struct that holds its parameters. Then implement the method below.

  - `estimator_to_val(alg::AbstractEstimatorValueAlgorithm, sets::UniverseSets, val::Option{<:Number} = nothing, key::Option{<:AbstractString} = nothing; datatype::DataType = Float64, strict::Bool = false) -> Num_VecNum`: Computes a number, or a vector of numbers, over the universe. A usual method does these two steps:
      + `val = ifelse(isnothing(val), <default value use with datatype element type>, val)`: Computes the default value when `val` is `nothing`.
      + `nx = sets.dict[ifelse(isnothing(key), sets.xkey, key)]`: Gets the universe whose assets the values map to.

## Arguments

  - `alg`: A concrete subtype of a branch of `AbstractEstimatorValueAlgorithm`.
  - $(arg_dict[:sets])
  - $(arg_dict[:val])
  - $(arg_dict[:ekey])
  - $(arg_dict[:datatype])
  - $(arg_dict[:strict])

## Returns

  - `val::Num_VecNum`: The number, or the vector of numbers.

# Examples

A minimal estimator value algorithm:

```jldoctest
julia> struct MyIncreasingValue <: PortfolioOptimisers.AbstractVectorEstimatorValueAlgorithm end

julia> function PortfolioOptimisers.estimator_to_val(alg::MyIncreasingValue, sets::UniverseSets,
                                                     val::PortfolioOptimisers.Option{<:Number} = nothing,
                                                     key::PortfolioOptimisers.Option{<:AbstractString} = nothing;
                                                     datatype::DataType = Float64,
                                                     strict::Bool = false)
           val = ifelse(isnothing(val), zero(datatype), val)
           nx = sets.dict[ifelse(isnothing(key), sets.xkey, key)]
           arr = ((1 - val):(length(nx) - val))
           return arr
       end

julia> sets = UniverseSets(; dict = Dict("nx" => ["sha", "bis", "man"]))
UniverseSets
    xkey ┼ String: "nx"
   uxkey ┼ String: "ux"
   tfkey ┼ String: "nf"
  utfkey ┼ String: "uf"
   cfkey ┼ String: "ncf"
  ucfkey ┼ String: "ucf"
   nikey ┼ String: "ni"
    dict ┴ Dict{String, Vector{String}}: Dict("nx" => ["sha", "bis", "man"])

julia> estimator_to_val(MyIncreasingValue(), sets)
1.0:1.0:3.0
```

# Related

  - [`AbstractVectorEstimatorValueAlgorithm`](@ref)
  - [`VectorEstValType`](@ref)
  - [`EstValType`](@ref)
  - [`estimator_to_val`](@ref)
"""
abstract type AbstractEstimatorValueAlgorithm <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the estimator value algorithms that return a numeric or a vector of numeric value.

A slot that holds a number, or a vector of numbers, over the universe accepts this branch of [`AbstractEstimatorValueAlgorithm`](@ref) and no other. The slot writes that bound as [`VectorEstValType`](@ref), which also refuses a matrix. The branch and the shape that a slot accepts are thus part of the type of the slot, and not a check at the time when the library resolves the value.

# Interfaces

Subtype `AbstractVectorEstimatorValueAlgorithm`, and implement the `estimator_to_val` method that [`AbstractEstimatorValueAlgorithm`](@ref) documents. The method must return a `Num_VecNum`.

# Related

  - [`AbstractEstimatorValueAlgorithm`](@ref)
  - [`VectorEstValType`](@ref)
  - [`estimator_to_val`](@ref)
  - [`UniformValues`](@ref)
"""
abstract type AbstractVectorEstimatorValueAlgorithm <: AbstractEstimatorValueAlgorithm end
"""
    const EstValType{T <: AbstractEstimatorValueAlgorithm} = Union{Num_VecNum, MatNum,
                                                                   PairStrNum,
                                                                   MultiEstValType, T}

Alias for a union of a number, a vector of numbers, a matrix of numbers, a string-number pair, a multi-estimator value, and the branch `T` of [`AbstractEstimatorValueAlgorithm`](@ref) that computes such a value.

`T` names the branch that the slot accepts, so the type of a slot states which algorithms the slot can resolve. The alias with no parameter accepts every branch, and it is the widest bound of the family.

`T` does not change the shape of the plain value: every `EstValType` accepts a matrix. A slot that holds a number, or a vector of numbers, over the universe resolves no matrix, so it writes [`VectorEstValType`](@ref) instead.

# Related

  - [`Num_VecNum`](@ref)
  - [`MatNum`](@ref)
  - [`PairStrNum`](@ref)
  - [`MultiEstValType`](@ref)
  - [`VectorEstValType`](@ref)
  - [`AbstractEstimatorValueAlgorithm`](@ref)
  - [`AbstractVectorEstimatorValueAlgorithm`](@ref)
"""
const EstValType{T <: AbstractEstimatorValueAlgorithm} = Union{Num_VecNum, MatNum,
                                                               PairStrNum, MultiEstValType,
                                                               T}
"""
    const VectorEstValType = Union{Num_VecNum, PairStrNum, MultiEstValType,
                                   AbstractVectorEstimatorValueAlgorithm}

Alias for a union of a number, a vector of numbers, a string-number pair, a multi-estimator value, and an [`AbstractVectorEstimatorValueAlgorithm`](@ref).

A slot that holds a number, or a vector of numbers, over the universe takes this alias as its bound. Each shape that the alias accepts resolves to a `Num_VecNum` through [`estimator_to_val`](@ref). The alias refuses a matrix, which [`EstValType`](@ref) accepts, because the result of such a slot holds a `Num_VecNum` only. The constructor of the estimator thus refuses a matrix, and not the resolver.

# Related

  - [`Num_VecNum`](@ref)
  - [`PairStrNum`](@ref)
  - [`MultiEstValType`](@ref)
  - [`EstValType`](@ref)
  - [`AbstractVectorEstimatorValueAlgorithm`](@ref)
"""
const VectorEstValType = Union{Num_VecNum, PairStrNum, MultiEstValType,
                               AbstractVectorEstimatorValueAlgorithm}
"""
    const Str_Expr = Union{AbstractString, Expr}

Alias for a union of an abstract string and a Julia expression.

# Related

  - [`VecStr_Expr`](@ref)
  - [`EqnType`](@ref)
"""
const Str_Expr = Union{AbstractString, Expr}
"""
    const VecStr_Expr = AbstractVector{<:Str_Expr}

Alias for an abstract vector of strings or Julia expressions.

# Related

  - [`Str_Expr`](@ref)
  - [`EqnType`](@ref)
"""
const VecStr_Expr = AbstractVector{<:Str_Expr}
"""
    const EqnType = Union{AbstractString, Expr, VecStr_Expr}

Alias for a union of a string, a Julia expression, and a vector of strings and expressions.

Every consumer of this alias parses the value with [`parse_equation`](@ref), so the alias holds equation text and nothing more. No branch of [`AbstractEstimatorValueAlgorithm`](@ref) is an `EqnType`. An algorithm computes a value over the universe. A value has no comparison operator and no side, so the library cannot build a constraint row from it. A slot that accepts an algorithm is an [`EstValType`](@ref).

# Related

  - [`Str_Expr`](@ref)
  - [`VecStr_Expr`](@ref)
  - [`EstValType`](@ref)
  - [`parse_equation`](@ref)
"""
const EqnType = Union{AbstractString, Expr, VecStr_Expr}
"""
    const VecVecNum = AbstractVector{<:VecNum}

Alias for an abstract vector of numeric vectors.

# Related

  - [`VecNum`](@ref)
  - [`VecMatNum`](@ref)
"""
const VecVecNum = AbstractVector{<:VecNum}
"""
    const VecVecInt = AbstractVector{<:VecInt}

Alias for an abstract vector of integer vectors.

# Related

  - [`VecInt`](@ref)
"""
const VecVecInt = AbstractVector{<:VecInt}
"""
    const VecInt_VecVecInt = Union{VecInt, VecVecInt}

Alias for a union of an abstract vector of integers and an abstract vector of integer vectors.

# Related

  - [`VecInt`](@ref)
  - [`VecVecInt`](@ref)
"""
const VecInt_VecVecInt = Union{VecInt, VecVecInt}
"""
    const VecVecVecInt = AbstractVector{<:VecVecInt}

Alias for an abstract vector of abstract vectors of integer vectors.

# Related

  - [`VecVecInt`](@ref)
"""
const VecVecVecInt = AbstractVector{<:VecVecInt}
"""
    const VecMatNum = AbstractVector{<:MatNum}

Alias for an abstract vector of numeric matrices.

# Related

  - [`MatNum`](@ref)
  - [`VecNum`](@ref)
"""
const VecMatNum = AbstractVector{<:MatNum}
"""
    const VecStr = AbstractVector{<:AbstractString}

Alias for an abstract vector of strings.

# Related

  - [`Str_Expr`](@ref)
  - [`VecStr_Expr`](@ref)
"""
const VecStr = AbstractVector{<:AbstractString}
"""
    const VecStr_TupStr = Union{VecStr, Tuple{Vararg{AbstractString}}}

Alias for a list of names that a caller writes as a vector or as a tuple.

A group of a [`UniverseSets`](@ref) is such a list, and so is the list that the `key` of an estimator states. The library keeps the form of the caller.

# Related

  - [`VecStr`](@ref)
  - [`UniverseSets`](@ref)
"""
const VecStr_TupStr = Union{VecStr, Tuple{Vararg{AbstractString}}}
"""
    const VecPair = AbstractVector{<:Pair}

Alias for an abstract vector of pairs.

# Related

  - [`PairStrNum`](@ref)
"""
const VecPair = AbstractVector{<:Pair}
"""
    const VecJuMPScalar = Union{AbstractVector{<:JuMP.AbstractJuMPScalar}}

Alias for an abstract vector of JuMP scalar types.

# Related

  - [`VecNum`](@ref)
"""
const VecJuMPScalar = Union{AbstractVector{<:JuMP.AbstractJuMPScalar}}
"""
    const Option{T} = Union{Nothing, T}

Alias for an optional value of type `T`, which can be `nothing`.

# Related

  - [`EstValType`](@ref)
"""
const Option{T} = Union{Nothing, T}
"""
    const UnresolvedValue = Union{AbstractEstimator, AbstractAlgorithm, Function}

Alias for the form of a value slot that holds no value yet: an Estimator, an Algorithm or a function that computes the value. `GLOSSARY.md` names it the **Unresolved Value**.

A value check, such as [`assert_unit_interval`](@ref), has no number to test in an Unresolved Value. So its no-op method takes `Option{<:UnresolvedValue}`, the Unresolved Value or the empty slot, and a form with no rule and no Unresolved Value is a `MethodError`. A repair at a constructor, such as [`count_or_fraction`](@ref), returns such a value unchanged, because the value needs no repair. A Calibration Rule, a [`CountOf`](@ref) or a [`FractionOf`](@ref), a [`TimeDependent`](@ref) schedule and an [`AbstractDynamicWeights`](@ref) are Unresolved Values.

# Related

  - [`Option`](@ref)
  - [`resolve_value`](@ref)
  - [`assert_unit_interval`](@ref)
  - [`count_or_fraction`](@ref)
"""
const UnresolvedValue = Union{AbstractEstimator, AbstractAlgorithm, Function}
"""
    resolve_value(x::Union{Number, AbstractArray}, args...) -> Union{Number, AbstractArray}
    resolve_value(rule::UnresolvedValue, args...) -> Any

Take the value of a slot that holds a value or a rule.

A value that the user states comes back unchanged. A rule is called with the arguments that its slot documents. The method that Julia selects is the algorithm, so a slot needs no branch and no `nothing` arm.

# Arguments

  - `x`: The value of the slot.
  - `rule`: The rule of the slot, a callable struct or a function.
  - `args...`: The arguments of the rule.

# Returns

  - `v`: The value `x`, or `rule(args...)`.

# Examples

```jldoctest
julia> PortfolioOptimisers.resolve_value(5, 0.5)
5

julia> PortfolioOptimisers.resolve_value(HalfLifeWarmup(), 0.5)
1
```

# Related

  - [`UnresolvedValue`](@ref)
"""
function resolve_value(x::Union{Number, AbstractArray}, args...)
    return x
end
function resolve_value(rule::UnresolvedValue, args...)
    return rule(args...)
end
"""
$(DocStringExtensions.TYPEDEF)

Rule of a slot that takes the value of its counterpart, another slot of the same object.

Two slots of an object are independent. Where the default of a slot names another slot, the constructor copies the value one time. A later change of one slot leaves the other. The rule is an option that keeps the two equal, such as in the search of a cross-validation over one of them. An object keeps the rule in the field and reads the counterpart each time that it uses the slot. A search that moves the counterpart, or an `Accessors.set` of it, therefore moves both.

No slot has the rule as its default. [`counterpart`](@ref) names the counterpart of each slot that can take it:

  - In a risk measure of two tails, the slot of the other tail.
  - In [`PartialGerberIQ`](@ref) and [`FullGerberIQ`](@ref), the mirror about zero of a boundary or a weight.
  - In [`HierarchicalEqualRiskContribution`](@ref), the inner measure and scalariser for the outer ones.
  - In [`MMCovariance`](@ref), the quantile of the S estimator.
  - In [`WeightsToShares`](@ref), the `cash`.

The counterpart can hold another rule, such as a calibration rule. The slot then takes that rule, and not the number that the rule gives. The rule computes a value for each of the two slots.

Both slots of a risk measure of two tails can hold the rule. In each other type, the counterpart states a value. Where both slots hold the rule, both take the default of the measure, as [`counterpart_default`](@ref) states it. A search that sets one of them moves both.

# Examples

```jldoctest
julia> r = ConditionalValueatRiskRange(; alpha = 0.1, beta = SameAsCounterpart());

julia> PortfolioOptimisers.slot_value(r, Val(:beta))
0.1
```

# Related

  - [`counterpart`](@ref)
  - [`counterpart_default`](@ref)
  - [`slot_value`](@ref)
  - [`Counterpart_Option`](@ref)
"""
struct SameAsCounterpart <: AbstractAlgorithm end
"""
    const Counterpart_Option{T} = Union{T, SameAsCounterpart}

Alias for a slot that takes a value of type `T`, or the rule that reads the counterpart of the slot.

A slot with no counterpart does not use the alias. The keyword constructor of its owner then refuses the rule with a `TypeError` that names the slot.

# Related

  - [`SameAsCounterpart`](@ref)
  - [`counterpart`](@ref)
"""
const Counterpart_Option{T} = Union{T, SameAsCounterpart}
"""
    counterpart(::Type{<:T}, ::Val{slot}) -> Symbol

Name the slot whose value a slot of `T` takes under [`SameAsCounterpart`](@ref).

A type whose slots take the rule adds one method for each such slot. The method returns a constant, so a read of the slot infers.

# Related

  - [`SameAsCounterpart`](@ref)
  - [`counterpart_default`](@ref)
  - [`slot_value`](@ref)
"""
function counterpart end
"""
    counterpart_default(::Type{<:T}, ::Val{slot}) -> Any

Give the default that both slots of a pair take when both hold [`SameAsCounterpart`](@ref).

The value equals the default of the keyword constructor of `T`. Only a type where both slots of a pair take the rule adds a method.

# Related

  - [`SameAsCounterpart`](@ref)
  - [`counterpart`](@ref)
  - [`slot_value`](@ref)
"""
function counterpart_default end
"""
    slot_value(x, slot::Val) -> Any
    slot_value(v, x, slot::Val) -> Any
    slot_value(rule::SameAsCounterpart, x, slot::Val) -> Any

Read a slot of `x` that holds a value or a rule that reads other slots of `x`.

The first method reads the field that `slot` names and passes it on. The method that Julia then selects is the algorithm. A stated value comes back unchanged. A rule reads the other slots of `x`. The names are constants, so the read infers and allocates nothing.

# Arguments

  - `x`: The object that holds the slot.
  - `slot::Val`: The name of the slot.
  - `v`: The value of the slot.
  - `rule`: The rule of the slot.

# Returns

  - `v`: The stated value, or the value that the rule gives. Under [`SameAsCounterpart`](@ref) this is the value of the counterpart, or [`counterpart_default`](@ref) where the counterpart holds the same rule.

# Examples

```jldoctest
julia> r = PowerNormValueatRiskRange(; p_a = SameAsCounterpart(), p_b = SameAsCounterpart());

julia> PortfolioOptimisers.slot_value(r, Val(:p_a))
2.0
```

# Related

  - [`SameAsCounterpart`](@ref)
  - [`counterpart`](@ref)
  - [`counterpart_value`](@ref)
"""
function slot_value(x, slot::Val{S}) where {S}
    return slot_value(getfield(x, S), x, slot)
end
function slot_value(v, ::Any, ::Val)
    return v
end
function slot_value(::SameAsCounterpart, x, slot::Val)
    return counterpart_value(getfield(x, counterpart(typeof(x), slot)), x, slot)
end
"""
    counterpart_value(v, x, slot::Val) -> Any
    counterpart_value(::SameAsCounterpart, x, slot::Val) -> Any
    counterpart_value(v::Number, c::Number) -> Number
    counterpart_value(::SameAsCounterpart, c::Number) -> Number

Give the value that a slot of `x` takes from the value `v` of its counterpart.

The value is `v` itself. Where the counterpart holds [`SameAsCounterpart`](@ref) too, neither slot states a value, and the method returns [`counterpart_default`](@ref). A type whose slot takes a part of the counterpart, such as one field of it, adds a method.

The forms of two arguments serve the slots of numbers in a constructor, which holds no object yet. They give the value of the slot `v`, or the value `c` of the counterpart where `v` is the rule.

# Related

  - [`slot_value`](@ref)
  - [`SameAsCounterpart`](@ref)
"""
function counterpart_value(v, ::Any, ::Val)
    return v
end
function counterpart_value(::SameAsCounterpart, x, slot::Val)
    return counterpart_default(typeof(x), slot)
end
function counterpart_value(v::Number, ::Number)
    return v
end
function counterpart_value(::SameAsCounterpart, c::Number)
    return c
end
"""
    const MatNum_VecMatNum = Union{MatNum, VecMatNum}

Alias for a union of a numeric matrix and a vector of numeric matrices.

# Related

  - [`MatNum`](@ref)
  - [`VecMatNum`](@ref)
"""
const MatNum_VecMatNum = Union{MatNum, VecMatNum}
"""
    const Int_VecInt = Union{Integer, VecInt}

Alias for a union of an integer and a vector of integers.

# Related

  - [`VecInt`](@ref)
"""
const Int_VecInt = Union{Integer, VecInt}
"""
    const VecNum_VecVecNum = Union{VecNum, VecVecNum}

Alias for a union of a numeric vector and a vector of numeric vectors.

# Related

  - [`VecNum`](@ref)
  - [`VecVecNum`](@ref)
"""
const VecNum_VecVecNum = Union{VecNum, VecVecNum}
"""
    const VecDate = AbstractVector{<:Dates.AbstractTime}

Alias for an abstract vector of date or time types.

# Related

  - [`VecNum`](@ref)
  - [`VecStr`](@ref)
"""
const VecDate = AbstractVector{<:Dates.AbstractTime}
"""
    const Dict_Vec = Union{AbstractDict, AbstractVector}

Alias for a union of an abstract dictionary and an abstract vector.

# Related

  - [`DictStrNum`](@ref)
  - [`VecNum`](@ref)
"""
const Dict_Vec = Union{AbstractDict, AbstractVector}
"""
    const Sym_Str = Union{Symbol, AbstractString}

Alias for a union of a symbol and an abstract string.

# Related

  - [`VecStr`](@ref)
"""
const Sym_Str = Union{Symbol, AbstractString}
"""
    const Str_Vec = Union{AbstractString, AbstractVector}

Alias for a union of an abstract string and an abstract vector.

# Related

  - [`VecStr`](@ref)
  - [`Str_Expr`](@ref)
"""
const Str_Vec = Union{AbstractString, AbstractVector}
"""
    const PanelTermType = Union{AbstractString,
                                AbstractVector{<:Pair{<:AbstractString, <:Real}}, VecStr}

Alias for a Panel Field term: the name of one Panel Field, a vector of `name => coefficient` pairs read as their sum, or a vector of names read as their product.

[`descriptor_field_values`](@ref) reads each form, and [`assert_panel_terms`](@ref) checks it. A side of an [`ExpWeightedVolumeRatio`](@ref) is an `Option{<:PanelTermType}`, where `nothing` names the absolute returns. The `fields` of a [`PanelFieldScorer`](@ref) and of a [`PanelFieldTarget`](@ref) take a `PanelTermType` or a Descriptor Estimator.

# Related

  - [`VecStr`](@ref)
  - [`descriptor_field_values`](@ref)
  - [`assert_panel_terms`](@ref)
  - [`panel_term_names`](@ref)
"""
const PanelTermType = Union{AbstractString,
                            AbstractVector{<:Pair{<:AbstractString, <:Real}}, VecStr}
export SameAsCounterpart
public AbstractEstimatorValueAlgorithm, AbstractVectorEstimatorValueAlgorithm
