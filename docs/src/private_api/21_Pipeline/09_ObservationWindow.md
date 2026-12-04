```@meta
Description = "Observation window, private API of PortfolioOptimisers.jl: assert_window_bounds, assert_window_schedules, window_fold_value, window_outside_values, …"
```

# Observation window: private API

## Construction

```@docs
assert_window_bounds
assert_window_schedules
window_fold_value
window_outside_values
window_outside_value
assert_window_position
assert_window_order
```

## The rows of a window

```@docs
window_row_count
window_span
assert_window_timestamps
window_ends
first_window_position
last_window_position
before_window_data
after_window_data
window_back
window_forward
window_count
window_anchor
min_window_rows
window_timestamp
```

## The step in a pipeline

```@docs
is_window_step
stops_pipeline
assert_window_step_position
assert_window_refit
empty_window_fit
failed_window_weights
empty_window_answer
is_time_dependent(w::ObservationWindow)
```
