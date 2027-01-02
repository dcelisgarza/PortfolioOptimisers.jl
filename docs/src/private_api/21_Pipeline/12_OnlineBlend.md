```@meta
Description = "Online Blend, private API of PortfolioOptimisers.jl: assert_blend_member, step_blend_member, assert_blend_member_returns, blend_member_view, …"
```

# [Online Blend: private API](@id private-api-online-blend)

```@docs
assert_blend_member(o::Online)
step_blend_member
assert_blend_member_returns
blend_member_view(p::Pipeline, i, X::MatNum)
pipeline_member_view
fold_blend
member_schedule_error
read_out_blend
read_out_owner
read_out_blend_members
read_out_blend_member
returns_result(bl::Blend)
blend_returns_result
held_timestamps(bl::Blend)
online_state_seed(bl::Blend, max_history::Option{<:Integer})
update_online_estimator(bl::Blend)
copy_states(bl::Blend)
online_wrapper_path(bl::Blend)
blend_member_wrapper_path
step_online_cap(bl::Blend)
resolve_member_schedules
assert_online_entry(bl::Blend)
assert_online_blend_member
is_time_dependent(o::Online{<:Blend})
carry_fold_state(bl::Blend, res::BlendResult, umap::Option{<:Tuple{AbstractVector{<:Integer}, Integer}} = nothing)
carry_blend_member
```
