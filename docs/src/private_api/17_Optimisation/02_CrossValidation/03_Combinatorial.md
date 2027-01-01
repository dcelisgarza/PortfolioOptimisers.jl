```@meta
Description = "Combinatorial, private API of PortfolioOptimisers.jl: CombCVER, test_set_index, get_path_ids, n_test_paths, average_train_size, training_fold_purge."
```

# Combinatorial: private API

```@docs
CombCVER
test_set_index(ccv::CombinatorialCrossValidation)
get_path_ids(ccv::CombinatorialCrossValidation, test_set_idx::VecVecInt = test_set_index(ccv))
n_test_paths
average_train_size
training_fold_purge
```
