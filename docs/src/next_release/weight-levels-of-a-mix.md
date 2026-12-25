```@meta
Description = "The results of the inverse-risk optimisers and of the optimisers that mix books hold their weight levels in the field wl, and a mix shares a cut weight by them."
```

# [The weight levels of a mix of books](@id migration-next-weight-levels-of-a-mix)

An asset of exactly zero risk takes the whole book of an inverse-risk optimiser, and the weight of each other asset is zero. When [`Stacking`](@ref), [`NestedClustered`](@ref), [`SubsetResampling`](@ref) or [`Blend`](@ref) mixes such a book and cuts that asset with an upper bound, the rest now goes to the other assets by their inverse risks. Before, each other asset got an equal share.

**These numbers move.** The weights of the four optimisers move when a member holds an asset of exactly zero risk and the finaliser changes the mix. [`Stacking`](@ref) also moves with no bound, when its `scale` is zero on each member that the outer book holds: the outer weights `[1, 0]` with `scale = [0, 1]` gave a book of zeros, and they now give the second member. So do the weights of [`HierarchicalRiskParity`](@ref) and [`SchurComplementHierarchicalRiskParity`](@ref) when a slot of a [`JuMPWeightFinaliser`](@ref) cuts such an asset. A book with no weight of exactly zero keeps every bit.

**Four cases have a rule of their own.**

- Each risk of exactly zero counts as the same small number, in each member and under each measure. A mix of members with risks of a different degree, such as `InverseVolatility(sq = false)` and `InverseVolatility(sq = true)`, keeps this convention. The answer can then differ from the one at a very small variance.
- With a negative outer weight, the assets of positive weight share the rest where that is the limit of the loop of [`IterativeWeightFinaliser`](@ref): no lower bound is negative, and no positive lower bound holds an asset under its share. Another mix with a negative outer weight keeps its answer.
- A member that excludes an asset, with an upper bound of zero or a threshold, gives a mix its ratios when its finaliser is [`IterativeWeightFinaliser`](@ref), [`EntropicWeightFinaliser`](@ref), or a [`JuMPWeightFinaliser`](@ref) with a relative deviation, an entropic, a Tsallis or a log-barrier divergence, and no slot. With another finaliser the member keeps its answer, and the mix can give the excluded asset an equal share of the cut weight. State the bound of zero on the outer optimiser too.
- An algorithm of your own that subtypes [`SchurComplementAlgorithm`](@ref PortfolioOptimisers.SchurComplementAlgorithm) keeps its answer. Add one method of `PortfolioOptimisers.schur_repair_flag`, and a mix then shares by the ratios of its book:

```julia
PortfolioOptimisers.schur_repair_flag(::MyAlgorithm, flag::Bool, ::Number) = flag
```

**A slot of a [`JuMPWeightFinaliser`](@ref) can need a few solves.** The finaliser has one solve when the assets of zero risk can hold the book inside the slot. Otherwise it has up to two solves for each Weight Level above zero, and one more. A penalty under a norm that is not squared can add one solve. A floor above zero on an asset of positive risk beside such a penalty needs more than one solve in each case.

**A cardinality slot can miss the limit.** With an integer variable the sequence of solves is not always the limit when a slot cuts the assets of zero risk. The finaliser then logs a warning. The book respects the bounds and the slots, but another choice of the assets can be the limit. The docstring of [`solve_finaliser_programme!`](@ref PortfolioOptimisers.solve_finaliser_programme!) states the reason and the numbers. An entropic and a Tsallis divergence keep the exact limit. To state the choice, set an upper bound of zero on each asset that must hold nothing. Do not state it as a row of a linear constraint, because the L1 norm then counts the asset as one that can hold a weight.

**A penalty beside a slot has two forms.** They differ only when a slot cuts the assets of zero risk or a floor holds another asset, under a relative deviation and a norm that is not squared. The new field `pen` of [`ErrorWeightFinaliser`](@ref) picks the form:

- [`LimitPenaltyPlacement`](@ref), the default, gives the exact limit of the programme. The penalty comes before the deviation of the assets of zero risk. Its size has no effect, unless a level between has the order of the penalty and shares its stage.
- [`LevelZeroPenaltyPlacement`](@ref) adds the penalty to the deviation of these assets. The weights then move smoothly with the size of the penalty.

To state a place of your own, subtype [`AbstractPenaltyPlacement`](@ref PortfolioOptimisers.AbstractPenaltyPlacement) and add a method of [`penalty_level`](@ref PortfolioOptimisers.penalty_level).

Take a book that holds `[0.7, 0.3]` in two assets of zero risk. Two other assets have inverse risks in the ratio 1 to 2. A slot holds the first two assets at 0.4 together, and the block has an L2 penalty of 0.5. The default gives `[0.2, 0.2, 0.12, 0.48]`, and the second form gives `[0.19384, 0.20616, 0.12, 0.48]`:

```julia
JuMPWeightFinaliser(; slv = slv, l2 = L2Regularisation(; val = 0.5),
                    alg = ErrorWeightFinaliser(; alg = L2Norm(),
                                               pen = LevelZeroPenaltyPlacement()))
```

The default form adds a quadratic row when a custom objective term is quadratic, or when a quadratic L2 penalty stands beside a custom term or an integer variable. A solver that takes no such row then fails, and the warning names the second form.

**A positional call of [`ErrorWeightFinaliser`](@ref) breaks.** It takes `pen` as a third argument, and the old call raises a `MethodError`. A call with keywords needs no change.

**A positional call of the constructor of seven results breaks.** It takes one argument more, and the old call raises a `MethodError`. The results are [`NaiveOptimisationResult`](@ref), [`HierarchicalResult`](@ref), [`SchurComplementHierarchicalRiskParityResult`](@ref), [`NestedClusteredResult`](@ref), [`StackingResult`](@ref), [`SubsetResamplingResult`](@ref) and [`BlendResult`](@ref). The new argument `wl` comes directly after `w`, and `nothing` is the value of a book with no levels. A call with keywords needs no change:

```julia
NaiveOptimisationResult(pr, wb, fees, retcode, w, wl, imsk, fb)
```

**A result that you saved with an earlier release does not load**, because its type now has one field more. Run the optimisation again, or save the weights and not the result.
