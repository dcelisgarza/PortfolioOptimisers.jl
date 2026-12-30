"""
$(DocStringExtensions.TYPEDEF)

A result that holds a vector and a scalar.

The moment risk measures read a `VectorScalar` as a target `mu`. The target of a portfolio with weights `w` is `dot(w, mu.v) + mu.s`.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    VectorScalar(;
        v::VecNum,
        s::Number
    ) -> VectorScalar

Each keyword sets the field of the same name.

## Validation

  - `v`: `!isempty(v)` and `all(isfinite, v)`.
  - `s`: `isfinite(s)`.

# Examples

```jldoctest
julia> VectorScalar([1.0, 2.0, 3.0], 4.2)
VectorScalar
  v ┼ Vector{Float64}: [1.0, 2.0, 3.0]
  s ┴ Float64: 4.2
```

# Related

  - [`AbstractResult`](@ref)
  - [`VecNum`](@ref)
"""
@concrete struct VectorScalar <: AbstractResult
    """
    The vector part.
    """
    v
    """
    The scalar part.
    """
    s
    function VectorScalar(v::VecNum, s::Number)
        assert_nonempty_finite_val(v, :v)
        assert_nonempty_finite_val(s, :s)
        return new{typeof(v), typeof(s)}(v, s)
    end
end
function VectorScalar(; v::VecNum, s::Number)
    return VectorScalar(v, s)
end
"""
    const Num_VecNum_VectorScalar = Union{Num_VecNum, VectorScalar}

Alias for a union of a numeric type, a vector of numeric types and a `VectorScalar` result.

# Related

  - [`Num_VecNum`](@ref)
  - [`VectorScalar`](@ref)
"""
const Num_VecNum_VectorScalar = Union{Num_VecNum, VectorScalar}
"""
    const Num_ArrNum_VectorScalar_DynWeights = Union{Num_ArrNum, VectorScalar, AbstractDynamicWeights}

Alias for a union of a numeric type, an array of numeric types, a `VectorScalar` result and an [`AbstractDynamicWeights`](@ref).

# Related

  - [`Num_ArrNum`](@ref)
  - [`VectorScalar`](@ref)
  - [`AbstractDynamicWeights`](@ref)
"""
const Num_ArrNum_VectorScalar_DynWeights = Union{Num_ArrNum, VectorScalar,
                                                 AbstractDynamicWeights}

export VectorScalar
