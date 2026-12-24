```@meta
Description = "The results of the inverse-risk optimisers and of the optimisers that mix books hold their weight levels in the field wl, and a mix shares a cut weight by them."
```

# [The weight levels of a mix of books](@id migration-next-weight-levels-of-a-mix)

An asset of exactly zero risk takes the whole book of an inverse-risk optimiser, and the weight of each other asset is zero. When [`Stacking`](@ref), [`NestedClustered`](@ref), [`SubsetResampling`](@ref) or [`Blend`](@ref) mixes such a book and cuts that asset with an upper bound, the rest now goes to the other assets by their inverse risks. Before, each other asset got an equal share.

**These numbers move.** The weights of the four optimisers move when a member holds an asset of exactly zero risk and the finaliser changes the mix. So do the weights of [`HierarchicalRiskParity`](@ref) and [`SchurComplementHierarchicalRiskParity`](@ref) when a slot of a [`JuMPWeightFinaliser`](@ref) cuts such an asset. A book with no weight of exactly zero keeps every bit.

**The positional constructors of seven results take one argument more.** The results are [`NaiveOptimisationResult`](@ref), [`HierarchicalResult`](@ref), [`SchurComplementHierarchicalRiskParityResult`](@ref), [`NestedClusteredResult`](@ref), [`StackingResult`](@ref), [`SubsetResamplingResult`](@ref) and [`BlendResult`](@ref). The new argument `wl` comes directly after `w`, and `nothing` is the value of a book with no levels. A call with keywords needs no change:

```julia
NaiveOptimisationResult(pr, wb, fees, retcode, w, wl, imsk, fb)
```

A result that you saved with an earlier release does not load, because it has one field more.
