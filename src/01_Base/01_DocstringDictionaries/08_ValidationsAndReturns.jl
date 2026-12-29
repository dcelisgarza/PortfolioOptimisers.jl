# `err_name_dict`, `val_dict` and `ret_dict`: the error names, the `# Validation`
# rules and the `# Returns` descriptions.
# `01_Tables.jl` declares the table. `unique_key_dict!` refuses a key that another
# entry holds with a different description, in this file or in another one.
unique_key_dict!(err_name_dict, :err_name_dict, :kt => "cokurtosis", :sk => "coskewness",
                 :V => "negative spectral coskewness", :D2 => "duplication matrix",
                 :L2 => "elimination matrix", :S2 => "summation matrix")
unique_key_dict!(val_dict, :val_dict, :oow => "If `w` is not `nothing`, `!isempty(w)`.",
                 :ofw => "The resolved observation weights hold an entry above zero over the window. Otherwise, the method raises the [`SingularFitError`](@ref) of [`fit_observation_weights`](@ref), and a prior that catches it gives the `NaN` estimate.",
                 :pfname => "If `name` is not `nothing`, `!isempty(name)`, else an [`IsEmptyError`](@ref), through [`assert_panel_field_name`](@ref). A string that equals the derived name is valid, because it gives the same field.",#
                 :cvg_me => "If `cvg` is a [`CoveragePolicy`](@ref), `me` is `nothing` or a [`SimpleExpectedReturns`](@ref), through [`assert_coverage_fittable`](@ref). The available-case fit centres each asset on the mean of its own observations, and on no other centre. With no `w`, the fit folds, so `me` holds no weights. With `w`, the fit centres on the weighted mean, and `w` replaces the weights of `me`. An `ArgumentError` is thrown otherwise.",#
                 :cvg_ce => "If `cvg` is a [`CoveragePolicy`](@ref), `ce` reads the sample as a `StatsBase.SimpleCovariance`, through [`assert_coverage_fittable`](@ref). With no `w`, the available-case fit folds a Welford accumulator, so `ce` holds no weights of its own. With `w`, the weights of `w` replace the weights of `ce`. An `ArgumentError` is thrown otherwise.",#
                 :ce_cov => "`ce` is not an [`AbstractVarianceEstimator`](@ref). A variance estimator has no `cov` or `cor`, so [`assert_covariance_estimator`](@ref) raises an `ArgumentError` that names `ce`.",#
                 :sigma_cov => "If `sigma` is an estimator, it is not an [`AbstractVarianceEstimator`](@ref). A variance estimator has no `cov`, so [`assert_covariance_estimator`](@ref) raises an `ArgumentError` that names `sigma`.",#
                 :oow_rm => "If `w` is a `StatsBase.AbstractWeights`, it is not empty, and each entry is finite and `>= 0`, through [`assert_nonempty_nonneg_finite_val`](@ref). An [`AbstractDynamicWeights`](@ref) holds no weights until it reads the data, so [`checked_observation_weights`](@ref) checks it at evaluation. That function also checks, for every form, that the weights have one entry for each observation. Weights that sum to zero over the window raise a [`SingularFitError`](@ref) there. A view can cut fixed weights to zeros, so the constructor accepts them.",#
                 :gerbt => "`0 <= t`.",#
                 :t => "`0 < t < 1`.",#
                 :c1 => "`0 <= c1`.",#
                 :c2 => "`0 <= c2`.",#
                 :c3 => "`0 <= c3`.",#
                 :c3c2 => "`c3 > c2`.",#
                 :sbn => "`0 <= n`. `Inf` is permitted and `NaN` is not.",#
                 :dims => "`dims in (1, 2)`.",#
                 :nan_frame => "When an asset is outside the Coverage Universe, the element type of the moment holds `NaN`. An `Integer` or a `Rational` element type raises an `ArgumentError`.",#
                 :nan_series_window => "When the window keeps no observation of the first row, the element type of the variance holds `NaN`. An `Integer` or a `Rational` element type raises an `ArgumentError`.",#
                 :fd_panel => "The panel resolves. [`asset_panel`](@ref) raises an [`IsNothingError`](@ref) that names the site when it does not.",#
                 :fd_strict => "Under `de.strict = true`, every entry of `de.sel` names a Panel Field, a level, a label or a group that the panel holds. Raises an `ArgumentError`. Under `de.strict = false`, such an entry warns, and the estimator drops it.",#
                 :alpha => "`0 < alpha < 1`.",#
                 :alpha_tail0 => "If `alpha` is a number: `0 <= alpha <= 1`. At `alpha = 0` the measure is the largest loss among the observations with positive weight, [`worst_positive_weight_loss`](@ref), and an observation with zero weight cannot set it. At `alpha = 1` the tail holds the whole sample, and the measure is the mean loss under the observation weights.",#
                 :counterpart_tails => "The two tails are independent. A default of the gain tail that names the loss tail is a copy that the constructor makes one time, so a later change of one tail, such as a search over `alpha`, leaves the other tail. To keep the two tails equal, put [`SameAsCounterpart`](@ref)`()` in the slot of either tail. The slot then reads the slot of the other tail each time that the measure is used. With the rule in both slots of a pair, each one takes the default of the first keyword of the pair.",#
                 :counterpart_copy => "The default is a copy that the constructor makes one time. The two fields are independent after that, and a search over one leaves the other. [`SameAsCounterpart`](@ref)`()` keeps this field equal to its counterpart.",#
                 :counterpart_opt => "The field is independent of its counterpart, and a search over one leaves the other. [`SameAsCounterpart`](@ref)`()` keeps this field equal to its counterpart.",#
                 :computed_default => "The constructor computes the default one time from the other keywords. A later change of another field, such as a search over it, leaves this field.",#
                 :alpha_beta_tail0 => "If `alpha` is a number: `0 <= alpha <= 1`. If `beta` is a number: `0 <= beta <= 1`. The two levels are independent, and each one obeys the rule of its own tail. At level zero a tail is the largest loss, or the largest gain, among the observations with positive weight. At level one it is the mean. The range is thus the largest return less the smallest one at `alpha = beta = 0`, and zero at `alpha = beta = 1`.",#
                 :alpha_quantile => "If `alpha` is a number: `0 <= alpha <= 1`. At `alpha = 0` the measure is the largest loss among the observations with positive weight, [`worst_positive_weight_loss`](@ref). At `alpha = 1` it is the smallest loss among them, [`best_positive_weight_loss`](@ref). An observation with zero weight sets neither value.",#
                 :kappa_rule_ends => "At level zero and at level one the measure does not read the deformation parameter of its tail. A rule in that slot runs all the same. At level zero the rules [`EntropyBudget`](@ref), [`HillTailDecay`](@ref) and [`RadialTailDecay`](@ref) have no value. The last two need an observation outside the tail, so they have none at level one either. They raise, and a solve falls back. State the parameter as a number there.",#
                 :beta => "`0 < beta < 1`.",#
                 :bins => "If `bins` is an integer, `0 < bins <= RESOURCE_LIMITS[].max_bins`. The joint histogram is `bins × bins`, and [`RESOURCE_LIMITS`](@ref) sets the cap.",#
                 :ep_gridK => "`isodd(K)` and `1 <= K <= RESOURCE_LIMITS[].max_ep_grid`. Each grid point is one binary variable of the mixed-integer program that an upper-bound or equality view builds, and [`RESOURCE_LIMITS`](@ref) sets the cap.",#
                 :ep_attainable_row => "The target of each row is strictly inside the band of its left-hand side over the scenarios at a positive prior probability. A target outside the band, or on its edge, raises a `DomainError` that names the view and the band, through [`ep_assert_attainable_rows`](@ref). An inequality row needs only the lower edge of the band. A left-hand side that is constant over those scenarios has no edge: its row passes when the prior meets it.",#
                 :dopower => "If `power` is not `nothing`, `power >= 1`.",#
                 :p_owa => "`!isempty(p)` and `all(x -> x > 1, p)`.",#
                 :settings => "If `settings` is a collection, `!isempty(settings)`, else an [`IsEmptyError`](@ref). If `settings` is not `nothing`, each key is a [`SlvKeys`](@ref), else an `ArgumentError`.",#
                 :S => "`!isempty(S)`.",#
                 :D => "`!isempty(D)`.",#
                 :ck => "`k >= 1`.",#
                 :lm_k => "`k >= 2`.",#
                 :alpha_i_alpha => "When `alpha` is a number: `0 <= alpha_i < alpha <= 1`, or `alpha = 0`. At `alpha = 0` the tail Gini is the largest loss among the observations with positive weight, and the constructor and the measure do not read `alpha_i`. An `alpha` above zero and not above `alpha_i` raises, and `alpha = 0` does not. When `alpha` holds a Calibration Rule only `0 <= alpha_i < 1` is checked here, and the joint bound is checked when the rebuild runs at fold time. A rule that returns a positive value at or below the stated `alpha_i` is refused there, and this joint bound is the whole of the ordering validation.",#
                 :a_sim_ge2 => "`a_sim >= 2`. The quadrature grid needs its two ends.",#
                 :S_D => "`size(S) == size(D)`.",#
                 :S_P => "If `P` is not `nothing`, `!isempty(P)` and `size(S) == size(P)`.",#
                 :max_k => "If `max_k` is an `Integer`, `max_k >= 1`. If `max_k` is a rule, the selection checks that `max_k(N)` is an `Integer` and that `max_k(N) >= 1`.",#
                 :kalg => "If `k` is an `Integer`, `k >= 1`.",#
                 :dbhtpower => "`power > 0`.",#
                 :dbhtcoef => "`isfinite(coef) && coef > 0`.",#
                 :Xe => "`!isempty(X)`.",#
                 :sdrate => "`isfinite(rate) && rate > 0`.",#
                 :sdpower => "`power > 0`.",#
                 :phX_Xv => "If `X` is a `MatNum`, `LinearAlgebra.issymmetric(X)` and `all(iszero, LinearAlgebra.diag(X))`. The constructor throws an `ArgumentError` otherwise.",#
                 :ntn => "A plain `n` passes [`count_or_fraction`](@ref). If `n` is a [`CountOf`](@ref), `n.val <= RESOURCE_LIMITS[].max_hop_count`. Three readers sum `A^i` over `i in 0:n.val`, so the compute cost is linear in `n.val`. See [`RESOURCE_LIMITS`](@ref). [`resolve_separation`](@ref) resolves a fraction or a rule, and the constructor does not check the value that it gives.",#
                 :sepdmax => "If `max_d` is a `Number`, `max_d > 0`. [`resolve_separation`](@ref) resolves a fraction or a rule, and the constructor does not check the value that it gives.",#
                 :ctargs_nomat => "No entry of `args` is an `AbstractMatrix`. The weights reach a centrality algorithm through the graph that [`centrality_graph`](@ref) builds for its [`centrality_polarity`](@ref), and never through `args`.",#
                 :treeargs_nochan => "No entry of `args` is an `AbstractMatrix` or an `AbstractVector`, and `kwargs` holds no `minimize` key. Each of those reaches a channel that re-weights or re-orients the graph that the [`NetworkEstimator`](@ref) built.",#
                 :A => "`!isempty(A)`.",#
                 :B => "`!isempty(B)`.",#
                 :A_B => "`size(A, 1) == length(B)`, one row of `A` per entry of `B`.",#
                 :eqineq => "Both `eq` and `ineq` cannot be `nothing` at the same time, `!(isnothing(ineq) && isnothing(eq))`.",
                 :decay => "`0 < decay < 1`.",#
                 :rf => "`isfinite(rf)`.",#
                 :bsr => "`isfinite(bsr)`.",#
                 :R_trials_finite => "No entry of `R` is infinite.",#
                 :R_trials_one => "At least one column of `R` has a Sharpe ratio: three entries that are not `NaN`, and a spread above their round-off.",#
                 :q_scorer => "`0 <= q <= 1`.",#
                 :unit => "If `unit` is a [`LotUnitEstimator`](@ref), `sets` is not `nothing`, else an [`IsNothingError`](@ref). [`LotUnit`](@ref) checks that a stated lot unit is positive and finite.",#
                 :katz_alpha => "`alpha > 0`.",#
                 :min_obs => "`min_obs > 0`.",#
                 :hac_lags => "If `hac_lags` is not `nothing`, `hac_lags > 0`.",#
                 :regime_decay => "`0 < regime_decay < 1`, for a number and for the result of a rule.",#
                 :regime_min_obs => "`regime_min_obs > 0`.",#
                 :regime_mult_bounds => "If `regime_mult_bounds` is not `nothing`, `0 < regime_mult_bounds[1] < regime_mult_bounds[2]`.",#
                 :ra_x => "`x > 0`, and `x` is finite.",#
                 :ra_y => "`gamma_scale > 0`, and `gamma_scale` is finite.",#
                 :relax => "The encoding is not exact: the entries below bound the quantity instead of reproducing it, and the bound is tight only under the condition stated here.",#
                 :count_fraction_grid => "!!! warning \"A search grid can turn a plain count into a fraction\"\n\n    A field that takes a [`CountOf`](@ref) or a [`FractionOf`](@ref) also takes a plain number, and [`count_or_fraction`](@ref) reads an `Integer` as a count and any other real number as a fraction. Julia promotes the elements of a vector literal to one type before the library reads them. So `[\"opt.ret.ucs.alg.method.active\" => [3, 5, 8], \"r.alpha\" => [0.05, 0.1]]` is a `Vector{Pair{String, Vector{Float64}}}`, and the counts arrive as `3.0`, `5.0` and `8.0`. The field then reads them as fractions, and the check of [`FractionOf`](@ref) refuses them. State the grid in the wrappers, such as `[CountOf(3), CountOf(5), FractionOf(0.2)]`. A wrapper keeps its type in every container.")
unique_key_dict!(ret_dict, :ret_dict,
                 :mu => "`mu::ArrNum`: Expected returns, `1 x assets` if `dims = 1` or if the method takes no `dims`, and `assets x 1` if `dims = 2`.",#
                 :sigma => "`sigma::MatNum`: Covariance matrix `assets x assets`.",#
                 :rho => "`rho::MatNum`: Correlation matrix `assets x assets`.",#
                 :Ddist => "`D::MatNum`: Distance matrix `assets x assets`, in the units the distance algorithm defines.",#
                 :nbins => "`nbins::Integer`: Number of histogram bins for the variable pair.",#
                 :dx => "`dx::Number`: Optimal histogram bin width.",#
                 :sigrho => "`sigrho::MatNum`: Covariance or correlation matrix, `assets × assets`.",#
                 :cskew => "`cskew::MatNum`: Coskewness tensor `assets x assets²`.",#
                 :cskewV => "`V::MatNum`: Negative spectral skewness matrix `assets x assets` of the coskewness tensor, after the matrix processing.",#
                 :ckurt => "`ckurt::MatNum`: Square cokurtosis matrix `assets² x assets²`.",#
                 :me => "`me`: New expected returns estimator of the same type as the argument, with the new weights applied.",#
                 :ce => "`ce`: New covariance estimator of the same type as the argument, with the new weights applied.",#
                 :ve => "`ve`: New variance estimator of the same type as the argument, with the new weights applied.",#
                 :skev => "`skev`: New coskewness estimator of the same type as the argument, for the new view.",#
                 :ktev => "`ktev`: New cokurtosis estimator of the same type as the argument, for the new view.",#
                 :stdvar => "`res::ArrNum`: Variance or standard deviation vector of `X`, with the shape that matches the dimension of the computation.",#
                 :stdvarnum => "`res::Number`: Variance or standard deviation of `X`.",#
                 :stdarr => "`sd::ArrNum`: Standard deviation vector of `X`, with the shape that matches the dimension of the computation.",
                 :vararr => "`vr::ArrNum`: Variance vector of `X`, with the shape that matches the dimension of the computation.",
                 :stdnum => "`sd::Number`: Standard deviation of `X`.",
                 :varnum => "`vr::Number`: Variance of `X`.")
