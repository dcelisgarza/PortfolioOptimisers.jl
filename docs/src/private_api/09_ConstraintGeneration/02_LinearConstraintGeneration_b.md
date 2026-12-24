```@meta
Description = "Linear constraint generation (b), private API of PortfolioOptimisers.jl: LcE_Lc, VecLcE, LcE_VecLcE, VecLcE_Lc, LcE_Lc_VecLcE_Lc, get_linear_constraints, …"
```

# Linear constraint generation (b): private API

```@docs
LcE_Lc
VecLcE
LcE_VecLcE
VecLcE_Lc
LcE_Lc_VecLcE_Lc
get_linear_constraints(lcs::PR_VecPR, sets::UniverseSets, key::Option{<:AbstractString} = nothing; datatype::DataType = Float64, strict::Bool = false, rr::Option{<:RowBasis} = nothing)
universe_axis
constraint_row_universe
constraint_row_length
constraint_row_term
add_constraint_row_term!
report_unresolved_names
pair_names_pattern
surviving_pair_positions
pair_group_term
expand_prior_term
zero_round_off_sum
_parse_equation
read_literal_macro
has_invalid_plus
_expr_depth_exceeds
prior_reference_pattern
prior_reference
holds_prior
prior_term_names
exact_literals
term_name
assert_investable_constraint_width
```
