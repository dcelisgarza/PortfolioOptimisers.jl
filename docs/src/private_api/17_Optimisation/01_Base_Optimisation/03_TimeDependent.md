```@meta
Description = "Time-dependent, private API of PortfolioOptimisers.jl: TD_OptE_Opt, TDO_Option, OptE_TD, OptE_Opt_TD, VecOptE_Opt_TD, TD_VecOptE_Opt, TDO_OptE_Opt, …"
```

# Time-dependent: private API

```@docs
TD_OptE_Opt
TDO_Option
OptE_TD
OptE_Opt_TD
VecOptE_Opt_TD
TD_VecOptE_Opt
TDO_OptE_Opt
VecOptE_Opt
assert_special_nco_requirements(opt::VecOptE_Opt)
assert_nearest_optimiser_schedule
inner_fold_fields
time_dependent_value
typed_time_dependent_fields
time_dependent_candidate_fields
time_dependent_slot
time_dependent_fields
schedule_slot_resolves
resolve_schedule_slot
reset_schedule_slot
assert_schedule_slot_fold_count
time_dependent_entries
schedule_reads_previous_weights
schedule_tree_fields
map_schedule_values
time_dependent_reset_value
assert_time_dependent_optimiser
assert_time_dependent_fold_count(::OptE_Opt, ::Integer, ::Bool = true)
assert_time_dependent_fold_count(td::TDO_OptE_Opt, n::Integer, all_binds::Bool = true)
assert_time_dependent_fold_count(opt::VecOptE_Opt_TD, n::Integer, all_binds::Bool = true)
assert_time_dependent_fields_fold_count
rebuild_struct
is_time_dependent(::Any)
is_time_dependent(opt::VecOptE_Opt)
is_time_dependent(opt::AbstractBaseOptimisationEstimator)
is_time_dependent(::TimeDependent)
is_time_dependent(opt::VecOptE_Opt_TD)
update_time_dependent_estimator
update_time_dependent_fields
reset_time_dependent_estimator(opt::Union{AbstractPortfolioOptimiser, AbstractOptimisationResult})
reset_time_dependent_estimator(opt::AbstractBaseOptimisationEstimator)
reset_time_dependent_estimator(td::TD_OptE_Opt)
reset_time_dependent_fields
assert_no_nearest_bind_optimiser_schedule(x, field::Symbol, host::Symbol)
entitled
PortfolioOptimisers.reader_frames(::TimeDependent, ::AbstractString, ::Bool)
```
