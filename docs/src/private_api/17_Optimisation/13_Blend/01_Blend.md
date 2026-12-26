```@meta
Description = "Blend, private API of PortfolioOptimisers.jl: assert_blend_member, erase_blend_members, blend_td_defaults, assert_blend_weights_source, assert_blend_scale, …"
```

# Blend: private API

```@docs
assert_blend_member
erase_blend_members
blend_td_defaults
assert_blend_weights_source
assert_blend_scale
assert_blend_scale_length
blend_combination_weight
is_blend_member_active
is_time_dependent(bl::Blend)
blend_members
map_blend_members
update_time_dependent_estimator(bl::Blend, ctx::TimeDependentContext, all_binds::Bool = true)
reset_time_dependent_estimator(bl::Blend)
blend_member_view
blend_member_result
blend_member_output
blend_member_levels
placed_weight_levels
blend_member_weights
warn_blend_member_cash
PortfolioOptimisers.group_frames(::Blend)
```
