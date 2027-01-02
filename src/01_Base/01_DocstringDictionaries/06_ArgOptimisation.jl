# `arg_dict`: optimisers, solvers and JuMP models, their results, cross-validation,
# prediction, allocation and the online step.
# `01_Tables.jl` declares the table. `unique_key_dict!` refuses a key that another
# entry holds with a different description, in this file or in another one.
unique_key_dict!(arg_dict, :arg_dict,
                 # Risk aversion, the ratio problem and the return term it maximises.
                 :l => "`l`: Risk aversion parameter.",#
                 :ohf => "`ohf`: Objective homogenisation factor for the ratio problem, or `nothing` to size it from the resolved characteristic.",#
                 :min_k => "`min_k`: Floor on the ratio problem's homogenisation variable `k`: a number, or a rule that takes `ohf`, the characteristic and `rf` and returns the number. The default is a [`ScaleFloorEstimate`](@ref). `0` turns the floor off. It keeps the solver off the degenerate ray `k = 0`, on which every homogeneous constraint holds vacuously.",#
                 :rtol_kceil => "`rtol`: Relative tolerance of the ceiling of the ratio problem's homogenisation variable `k`, in `[0, 1)`. A least excess return of the relaxation of the rows at or below `rtol` times the largest counts as zero. The ceiling is then an estimate, and the solve checks its certificate. An exact ceiling takes the margin `1 + rtol` for the tolerance of the solver. `nothing` reads `1e-6` in the element type of the returns of the prior.",#
                 :kmin_rb => "`min_k`: Floor on the variable `k` that scales the risk budgeting weights: a number, or a rule that takes the size of the budget of `opt` and returns the number. The default is a [`ScaleFloorEstimate`](@ref). `0` turns the floor off. It keeps the solver off `k = 0`, where the weights `w = y / k` have no finite value. A `k` on the floor is the signal that no portfolio meets the budget in the orthant of the solve.",#
                 :i_ret_term => "`i`: Index of the return term to maximise.",#
                 # Errors
                 :msg => "`msg`: Error message that states the condition that caused the exception.",#
                 :idx_refused => "`idx`: The columns of the matrix that the distance reader read whose correlation is `NaN` on the diagonal, one for each asset that the reader refuses.",#
                 :n_read => "`N`: The number of columns of the matrix that the distance reader read. A fit with no Investable Mask reads every asset of its prior. `N` is then the width of the mask that drops the refused assets.",#
                 # Solver
                 :name => "`name`: The symbol or string that names the solver. [`optimise_JuMP_model!`](@ref) records a failure of the solver under this key in the `trials` of the [`JuMPResult`](@ref). Two solvers that share a name share one entry, and the later failure overwrites the earlier one. Give each solver of a vector its own name, because every solver has the default name `\"\"`.",#
                 :solver => "`solver`: The `optimizer_factory` argument of [`set_optimizer`](https://jump.dev/JuMP.jl/stable/api/JuMP/#JuMP.set_optimizer).",#
                 :settings => "`settings`: The solver attributes that [`set_solver_attributes`](@ref) sets with [`set_attribute`](https://jump.dev/JuMP.jl/stable/api/JuMP/#JuMP.set_attribute) after `JuMP.set_optimizer` attaches the solver. `nothing` sets no attribute.",#
                 :check_sol => "`check_sol`: The keyword arguments that [`assert_is_solved_and_feasible`](https://jump.dev/JuMP.jl/stable/api/JuMP/#JuMP.assert_is_solved_and_feasible) takes after each solve. They decide which solver statuses count as a solved model. The default `(;)` keeps the JuMP defaults, `allow_local = true` and `allow_almost = false`. The termination status must then be `OPTIMAL` or `LOCALLY_SOLVED`, and the primal status must be `FEASIBLE_POINT`. So the check refuses a solution that the solver itself reports as approximate, and [`optimise_JuMP_model!`](@ref) tries the next solver of the vector. `check_sol = (; allow_local = true, allow_almost = true)` also accepts `ALMOST_OPTIMAL`, `ALMOST_LOCALLY_SOLVED` and `NEARLY_FEASIBLE_POINT`. The examples, the user guide and the tests pass it, because a first-order solver that reaches its tolerance on a well-posed portfolio problem gives a usable solution. Set `allow_local = false` to refuse `LOCALLY_SOLVED`, and add `dual = true` to also require a feasible dual point.",#
                 :add_bridges => "`add_bridges`: The `add_bridges` keyword argument of [`set_optimizer`](https://jump.dev/JuMP.jl/stable/api/JuMP/#JuMP.set_optimizer). With `false`, JuMP adds no bridges, and a constraint that the solver does not support raises at `JuMP.optimize!`.",#
                 :solver_name => "`solver`: The `name` of the solver that solved the model.",#
                 # RNG
                 :rng => "`rng`: Random number generator.",#
                 :seed => "`seed`: Optional seed. If set, the draws come from a copy of `rng` seeded with it, so `rng` does not advance and every call draws the same values. If `nothing`, the draws come from `rng` itself.",
                 # JuMP Optimisation
                 :model => "`model::JuMP.Model`: The JuMP optimisation model.",
                 :prefix_kw => "`prefix::Symbol = Symbol(\"\")`: Model State namespace of the call. The builder reads the weights under it, and every entry that it registers takes it, so two calls under two prefixes add two sets of rows to one model. The empty default gives the bare names.",
                 :opt_rjumpe => "`opt::RiskConstraintOwner`: The owner of the risk constraint, a risk-based JuMP optimisation estimator or a programme Allocation Set.",
                 :ci => "`i`: Constraint index for unique variable and constraint naming.",
                 :wb_arg => "`wb::WeightBounds`: Weight bound specification containing lower and upper bounds.",
                 :ss_arg => "`big_m::Num_BoundBigM`: Big-M scaling constant. A number states it. A [`BoundBigM`](@ref) derives it from the weight bounds, [`get_mip_ss`](@ref). Under a variable ``k``, the rows that read the default wait for the last row of the model, [`big_m_rows!`](@ref).",
                 :lt_arg => "`lt::Option{<:Threshold}`: Long-side minimum-holding threshold.",
                 :st_arg => "`st::Option{<:Threshold}`: Short-side minimum-holding threshold.",
                 :lt_flag_arg => "`lt_flag::Bool`: Whether to apply the long-side threshold.",
                 :st_flag_arg => "`st_flag::Bool`: Whether to apply the short-side threshold.",
                 :xbgt_flag_arg => "`xbgt_flag::Bool`: Whether to pin the long/short decomposition, so the budgets built on `lw`/`sw` hold exactly (see [`set_exact_budget_constraints!`](@ref)).",
                 :smtx_arg => "`smtx::Option{<:MatNum}`: Selection matrix mapping assets to sub-groups.",
                 :r_risk => "`r`: Risk measure instance.",
                 :pr_X => "`pr::AbstractPriorResult`: Prior result containing the returns matrix `X`.",
                 :pr_sigma => "`pr::AbstractPriorResult`: Prior result containing the covariance matrix `sigma`.",
                 :pl_opt => "`pl`: Optional phylogeny constraints.",
                 :fees_opt => "`fees`: Optional fees structure.",
                 :b1_opt => "`b1::Option{<:MatNum} = nothing`: Basis of the decision vector of [`FactorRiskContribution`](@ref), which maps it to the asset weights: the pseudoinverse of the transposed loadings, followed by the off-factor basis when `off_factor` is not `nothing`. `nothing` for all other optimisers.",
                 :blocks_head => "`blocks::Tuple = ()`: The blocks after the block of the optimiser of the head, the keyword `blocks` of [`resolve_jump_optimiser`](@ref). The head adds the rows of every block to its model with [`assemble_jump_model!`](@ref). The fallback chain of [`optimise`](@ref) passes the keyword to each member, so a fallback solves on the same blocks.",
                 :optargs => "`args`: Additional positional arguments passed to the optimisation function.",
                 :optkwargs => "`kwargs`: Additional keyword arguments passed to the optimisation function.",
                 :ignargs => "`args`: More positional arguments, which the method ignores.",
                 :ignkwargs => "`kwargs`: More keyword arguments, which the method ignores.",
                 :rd => "`rd`: The returns result to use.",
                 :pnl_prior => "`pnl`: Optional [`AssetPanel`](@ref), the panel that the returns data held. A wrapping prior forwards it unchanged, so that it can compose an estimator that is fitted on a panel. An estimator that reads no panel ignores it.",
                 :pnl_moment => "`pnl`: Optional [`AssetPanel`](@ref). The Coverage Universe of the fit comes from its active mask. If it is `nothing`, the rule reads only the finiteness of the returns.",
                 :window => "`window`: Observation window. An integer selects the last `window` observations, and a vector of indices selects those observations. A mask, one `Bool` for each observation, selects its `true` entries.",
                 :window_rule => "`rule`: [`AbstractWindowRule`](@ref) that sets the observations that the window keeps on the online step. [`RollingWindow`](@ref) keeps the window at every fit, and [`SeedWindow`](@ref) keeps it at the first fit alone.",
                 # Frontier.
                 :N_fr => "`N`: Number of sweep points on the efficient frontier. The sweep solves the model `N` times, at `N` evenly spaced bound values.",#
                 :factor_fr => "`factor`: Multiplier applied to both ends of the sweep span after `bound` has transformed them. It carries a formulation's own correction factor, such as the `inv(1 / (T - ddof))` of a second-moment bound.",#
                 :bound_fr => "`bound`: [`AbstractFrontierBoundEstimator`](@ref) that converts a bound value into the units of the risk expression the bound is applied to. The sweep points are evenly spaced in **those** units, not in the units of the measure.",#
                 # Optimisation results.
                 :jor => "`jor`: The [`ResolvedJuMPOptimiser`](@ref) of the fit: its prior result, fees, return terms, scalariser, Investable Mask and the Resolved Constraint Block in `cbr`.",#
                 :cbr => "`cbr`: The Resolved Constraint Block of the fit, a [`ResolvedConstraintBlock`](@ref), or a vector of them.",#
                 :retcode => "`retcode`: Optimisation return code.",#
                 :sol => "`sol`: Optimisation solution.",#
                 :wl => "`wl`: The [`WeightLevels`](@ref) of `w`, on the assets of `w`, or `nothing` when each zero of `w` is a true zero. Beside a risk of exactly zero, each other weight is zero. An optimiser that mixes books reads the ratios of these weights here. On an efficient frontier it holds one entry for each point.",#
                 :imsk => "`imsk`: The Investable Mask the optimisation reduced on: `true` at every asset whose prior moments were finite. It is `nothing` when every asset was investable, and that sentinel is what skips both the reduction and the expansion. [`investable_mask`](@ref) derives it once from the full-universe prior result, and the result carries it, because the reduced prior can no longer yield it.",#
                 :fb => "`fb`: Fallback result or estimator.",#
                 :fb_res => "`fb`: The fallback chain that answered this result: the `(estimator, result)` pair of every attempt [`optimise`](@ref) made before this one, in the order they ran, or `nothing` when the estimator it was asked of answered (see [`FbChain`](@ref)).",#
                 # Optimiser fields.
                 :opt_jmp => "`opt`: `JuMP` optimiser configuration.",#
                 :r_opt => "`r`: Risk measure or vector of risk measures.",#
                 :r_res => "`r`: The risk measure the optimisation ran under, or a vector of them, stored resolved. Every Deferred Quantity in it is fitted, and every unstated slot holds the prior's field. A resolved measure is fitted state, not configuration, so it belongs on the Result. Pass it back as `expected_risk(res.r, res.w, res.pr; sca = res.sca)`. The type of `r` is not a type parameter of the Result, so the Results of two risk measures have one type, and a verb that reads them compiles one time.",#
                 :obj => "`obj`: Portfolio objective function.",#
                 :wi => "`w_ini`: Initial portfolio weights for warm-starting the solver.",#
                 :sca => "`sca`: AbstractScalariser for combining multiple risk measures. `nothing` gives the sum of [`SumScalariser`](@ref).",#
                 :sca_res => "`sca`: The scalariser the optimisation ran under, taken from `opt.sca`. Pass it back as `expected_risk(res.r, res.w, res.pr; sca = res.sca)` so the reported figure matches the optimised one. The type of `sca` is not a type parameter, so the Results of two scalarisers have one type, and a verb that reads them compiles one time.",#
                 :wb_jmp => "`wb`: Weight bounds estimator or weight bounds.",#
                 :bgt => "`bgt`: Net budget, `1ᵀw`. A number pins it, a [`BudgetRange`](@ref) bounds it. By default a budget *bounds* the realised exposure and does not pin it, see `xbgt`. With `sbgt`, it fixes the net and gross exposures only together. To constrain the gross exposure alone, see `gbgt`.",#
                 :sbgt => "`sbgt`: Short-side budget, `sum(sw)`. A number pins it, and a [`BudgetRange`](@ref) bounds it. The realised short exposure is only bounded by default, so `sbgt = 0.3` means *at most* 30% short unless `xbgt` pins the long/short decomposition. With `bgt`, it fixes the net and gross exposures only together. To constrain the gross exposure alone, see `gbgt`.",#
                 :gbgt => "`gbgt`: Gross budget (leverage) constraint, `sum(lw) + sum(sw)`. A number pins the gross exposure, and a [`BudgetRange`](@ref) bounds it. For example, `BudgetRange(; lb = nothing, ub = 2.0)` caps leverage at 2x. `bgt` and `sbgt` pin the net and gross exposures only *together*, but `gbgt` constrains the gross exposure alone and leaves the net exposure free. It needs weight bounds that admit short positions. The realised gross exposure is only bounded unless `xbgt` is set.",#
                 :xbgt => "`xbgt`: Whether to pin the long/short decomposition exactly. When `false` (the default), `lw` and `sw` are upper bounds on the positive and negative parts of `w`, so `bgt`, `sbgt` and `gbgt` bound the realised exposures and do not pin them. A short budget of `0.3` then means *at most* 30% short. When `true`, the long/short binary indicators force `lw == max(w, 0)` and `sw == max(-w, 0)`, so the budgets hold exactly, at the cost of turning the problem into a mixed-integer program. It reuses the indicators the cardinality, threshold and fee builders already create (see `short_mip_threshold_constraints`) rather than adding its own, and is ignored when the weight bounds admit no shorts.",#
                 :lt => "`lt`: Long-side minimum holding threshold.",#
                 :st => "`st`: Short-side minimum holding threshold.",#
                 :lcse => "`lcse`: Linear constraint set estimator(s). This is the one constraint slot that also admits an `ExposureConstraintEstimator`, so a row can name the members of another basis, such as factors. The generator writes the row again in asset space through the loadings of the prior. What reaches the model is an ordinary asset-space `LinearConstraint` either way. A `PositionConstraintEstimator` around any of these shapes applies its rows to the gross, long or short positions instead of the weights, and reaches the model as a `PositionConstraint`.",#
                 :gcarde => "`gcarde`: Grouped cardinality constraint estimator.",#
                 :sgcarde => "`sgcarde`: Sub-grouped cardinality constraint estimator(s).",#
                 :smtx => "`smtx`: Sub-group selection matrix or estimator.",#
                 :sgmtx => "`sgmtx`: Sub-grouped selection matrix or estimator.",#
                 :slt => "`slt`: Sub-group long threshold.",#
                 :sst => "`sst`: Sub-group short threshold.",#
                 :sglt => "`sglt`: Sub-grouped long threshold.",#
                 :sgst => "`sgst`: Sub-grouped short threshold.",#
                 :conc => "`conc`: Concentration limit(s), one rule or a vector of rules. Each rule caps each position and limits the sum of the positions over its threshold, as the UCITS 5/10/40 rule does.",#
                 :tn_jmp => "`tn`: Turnover constraint estimator(s).",#
                 :fees_jmp => "`fees`: Fee estimator or fee structure.",#
                 :tr_jmp => "`tr`: Tracking error constraint(s).",#
                 :ple_jmp => "`ple`: Phylogeny constraint estimator(s).",#
                 :lcsr => "`lcsr`: Processed linear constraint set result.",#
                 :gcardr => "`gcardr`: Processed grouped cardinality constraint result.",#
                 :sgcardr => "`sgcardr`: Processed sub-grouped cardinality constraint result.",#
                 :ret_jmp => "`ret`: Return term, or vector of return terms, for the `JuMP` model. Several terms are weighted-summed into the model's single scalar return expression, in the same way [`MeanRisk`](@ref)'s `r` takes several risk measures.",#
                 :ccnt => "`ccnt`: Custom `JuMP` constraint.",#
                 :cobj => "`cobj`: Custom `JuMP` objective.",#
                 :cbe => "`cbe`: Constraint Block that holds the feasible set of the weights and the terms of the Objective Penalty, see [`ConstraintBlock`](@ref). Its slots are flat keywords and properties of the owner.",#
                 :sc => "`sc`: Constraint scale factor.",#
                 :so => "`so`: Objective scale factor.",#
                 :leak => "`leak`: Optional action on a Gate Leak, a binary of a solved mixed-integer model that its gate does not follow, see [`AbstractGateLeakAction`](@ref). The actions are [`PolishGateLeak`](@ref), [`RefuseGateLeak`](@ref) and [`ResolveGateLeak`](@ref). `nothing` checks nothing. A model with no gate pays nothing under any value.",#
                 :kceil => "`kceil`: Optional action on a failed certificate of the ceiling of the scale `k`, see [`AbstractScaleCeilingAction`](@ref). The ceiling is an estimate that sizes the big-M constant of a ratio in the return form. The actions are [`RefuseScaleCeiling`](@ref) and [`RaiseScaleCeiling`](@ref). `nothing` warns and keeps the solve. A model with no certificate pays nothing under any value.",#
                 :ss => "`big_m`: Big-M constant of the mixed-integer rows. The default [`BoundBigM`](@ref) derives it from the weight bounds and the scale `k`, [`get_mip_ss`](@ref), and its field `fac` acts where a bound is infinite. Under [`MaximumRatio`](@ref) and in [`RiskBudgeting`](@ref) the rows keep `k` at or below it. The solve checks a ceiling of `k` that is an estimate, see [`AbstractScaleCeilingAction`](@ref). A stated number has no certificate, so the solve does not report a book that it cuts. State a larger number when a book that meets every constraint fails, or to check that the default cuts no better book.",#
                 :card => "`card`: Global cardinality cap, the largest number of assets that the portfolio holds. An `Integer` or a [`CountOf`](@ref) is the number itself, and a number above the number of assets does not bind. A [`FractionOf`](@ref) is a fraction of the investable assets, rounded down by default to at least one asset, so it keeps its meaning when a view, a resample or the Investable Mask reduces the universe. A plain number is read through [`cardinality_cap`](@ref).",#
                 :cardr => "`card`: Global cardinality cap, the largest number of assets that the portfolio holds.",#
                 :scard => "`scard`: Sub-group cardinality cap(s), the largest number of sub-groups of `smtx` that the portfolio holds. A vector states one cap for each matrix. An `Integer` or a [`CountOf`](@ref) is the number itself, and a number above the number of sub-groups does not bind. A [`FractionOf`](@ref) is a fraction of the sub-groups of its matrix that select an investable asset, rounded down by default to at least one sub-group. A plain number is read through [`cardinality_cap`](@ref).",#
                 :scardr => "`scard`: Sub-group cardinality cap(s), the largest number of sub-groups of `smtx` that the portfolio holds. A vector states one cap for each matrix.",#
                 :l2c => "`l2c`: 2-norm ceiling on the weights. It bounds `norm(w, 2) <= l2c * k`, where `k` is the homogenisation variable, so the ceiling holds on the weights the result reports and the budget does not scale it. Smaller `l2c` forces a more evenly spread portfolio. Used as a diversification floor via the reciprocal: `l2c = 1 / sqrt(m)` requires at least `m` effective assets (`inv(norm(w, 2)^2) >= m`). Norm-constraint family with `lpc` and `linfc`. The bound is [`Num_NormCeilCal`](@ref) under the time-dependent wrapper, so the slot takes the ceiling itself, an [`AbstractNormCeilingCalibrationAlgorithm`](@ref) that computes it from the prior result, or a plain function of the same five arguments.",#
                 :lpc => "`lpc`: p-norm ceiling(s) on the weights at an arbitrary norm order. Each [`LpRegularisation`](@ref) supplies a norm order `p` and a bound `val`, enforcing `norm(w, p) <= val * k`. Smaller `val` forces a more evenly spread portfolio. Used as a diversification floor via the reciprocal: `val = m^(1/p - 1)` requires at least `m` order-`p` effective assets (`sum(abs.(w) .^ p)^inv(1 - p) >= m`). On weights whose absolute values sum to one, this count is [`number_effective_assets`](@ref) taken to an arbitrary order. Norm-constraint family with `l2c` and `linfc`.",#
                 :linfc => "`linfc`: ∞-norm ceiling on the weights. It caps the largest absolute weight, `norm(w, Inf) <= linfc * k`. So `linfc = 0.2` caps the largest weight at 20% of a fully invested portfolio. Used as a diversification floor via the reciprocal: `linfc = 1 / m` spreads the portfolio across at least `m` assets. Norm-constraint family with `l2c` and `lpc`. The bound is [`Num_NormCeilCal`](@ref) under the time-dependent wrapper, so the slot takes the ceiling itself, an [`AbstractNormCeilingCalibrationAlgorithm`](@ref) that computes it from the prior result, or a plain function of the same five arguments.",#
                 :l1 => "`l1`: L1 regularisation coefficient. It is the ambiguity radius of a type-``\\infty`` Wasserstein ground metric, whose dual norm is the 1-norm, so the bound is [`Num_AmbRadCal`](@ref) under the time-dependent wrapper and the slot takes an [`AbstractAmbiguityRadiusCalibrationAlgorithm`](@ref) that computes it from the prior result, or a plain function of the same five arguments.",#
                 :l2 => "`l2`: L2 regularisation term(s).",#
                 :linf => "`linf`: L∞ regularisation coefficient. It is the ambiguity radius of a type-1 Wasserstein ground metric, whose dual norm is the ``\\infty``-norm, so the bound is [`Num_AmbRadCal`](@ref) under the time-dependent wrapper and the slot takes an [`AbstractAmbiguityRadiusCalibrationAlgorithm`](@ref) that computes it from the prior result, or a plain function of the same five arguments.",#
                 :lp => "`lp`: Lp regularisation specification(s).",#
                 :l2reg_val => "`val`: L2 regularisation penalty coefficient. It is the ambiguity radius of a type-2 Wasserstein ground metric, so the bound is [`Num_AmbRadCal`](@ref) and the slot takes an [`AbstractAmbiguityRadiusCalibrationAlgorithm`](@ref) that computes it from the prior result, or a plain function of the same five arguments. That reading holds only for the un-squared penalty of [`SOCRiskExpression`](@ref), so [`assert_ambiguity_radius_formulation`](@ref) refuses a rule beside a squared formulation.",#
                 :l2reg_alg => "`formulation`: Second-moment formulation used to express the L2 penalty.",#
                 :lpreg_p => "`p`: Norm order, `p > 1`.",#
                 :lpreg_val => "`val`: Penalty coefficient when the estimator is used as a regularisation term (the `lp` field of [`JuMPOptimiser`](@ref)), or the upper bound on the p-norm of the weights when it is used as a norm constraint (the `lpc` field). As a regularisation term it is the ambiguity radius of a type-``q`` Wasserstein ground metric with ``1/p + 1/q = 1``. As a norm constraint it is a ceiling, which is a different quantity. One field therefore carries two readings, so the bound is [`Num_AmbRadNormCeilCal`](@ref), which admits both rule families, and each of the two routes refuses the family that has no reading on it. It is the one slot that admits no plain function, because a function names no family and the two routes read the family.",#
                 # The source of the returns that a reader states, and the frame walk.
                 :x_src_read => "`x_src`: The source of the returns that the fit reads, `nothing` or an [`AbstractReturnsSource`](@ref). Only [`ExcessSource`](@ref) reads the benchmark: it subtracts `B` from the asset returns. An optimiser passes the source of its group, see [`group_source`](@ref).",#
                 :x_src_ops => "`x_src`: The source of the returns that the online step reads. `nothing` and [`DataSource`](@ref) read the returns of the rows as they arrived. [`ExcessSource`](@ref) reads the returns in excess of the benchmark, `X - B`, so the step reads the price relative `1 + r - b`. Each rule, and each reader of the rows inside a rule, reads the rows in the frame of the step, through [`head_frame_returns`](@ref). The rows buffer keeps the raw returns and the benchmark, so a prior, a leader and the fallback state their own source. The step reads no prior, so it refuses [`PriorSource`](@ref).",#
                 :x_src_cfe => "`x_src`: The source of the returns that the evaluation fits, steps and scores the forecast on. `nothing` and [`DataSource`](@ref) read the asset returns `rd.X`. [`ExcessSource`](@ref) reads the returns in excess of the benchmark, `rd.X - rd.B`, the Excess Frame, which is the covariance that a tracking-error portfolio reads. The evaluation reads no prior, so it refuses [`PriorSource`](@ref).",#
                 :x_src_cfer => "`x_src`: The source of the returns that the evaluation read, [`DataSource`](@ref) or [`ExcessSource`](@ref). An evaluation at `x_src = nothing` records `DataSource()`. The forecasts are forecasts of the returns in this frame, so [`covariance_forecast_portfolio`](@ref) reads its test rows in it.",#
                 :frame_x => "`x`: The value to walk: a reader of the returns, a value that holds readers, a vector of them, or any other value.",#
                 :frame_path => "`path`: The path of the value from the head, for example `\"pe\"`, `\"cle\"` or `\"r[2].pe\"`. A warning names a reader by its path.",#
                 :frame_refit => "`refit`: `true` when a regression reader at `x_src = nothing` in the group fits its regression on the raw returns data. [`refits_regression`](@ref) finds the value.",#
                 :frame_head => "`head`: The value whose group the walk reads: an optimiser, a `Pipeline` or an [`OnlinePortfolioSelection`](@ref).",#
                 :iv_x_src => "`iv`: Optional implied volatility matrix, `observations × assets`, read by an [`ImpliedVolatility`](@ref) estimator in the tree. The estimator receives the last rows of `iv`, one for each row of the picked `X`, through [`implied_volatility_picker`](@ref), so a prior that keeps fewer rows than the returns data still pairs each row of its `X` with the implied volatility of the same observation.",#
                 :wf => "`wf`: Weight finaliser.",#
                 :rkb => "`rkb`: Risk budget estimator or result.",#
                 :rba => "`rba`: Risk budget algorithm.",#
                 :resi => "`resi`: Inner optimisation results.",#
                 :reso => "`reso`: Outer optimisation results.",#
                 :opti => "`opti`: Inner optimiser.",#
                 :opto => "`opto`: Outer optimiser.",#
                 :min_solved => "`min_solved`: Number of sub-portfolios that must solve for the meta-optimiser to give an answer, as a [`CountOf`](@ref) or a [`FractionOf`](@ref) of its sub-portfolios. A count above their number asks for every one, and a fraction is the least share of them that solved, with no rounding. A plain number is read through [`count_or_fraction`](@ref). When enough sub-portfolios solve, the meta-optimiser drops the others. With fewer, its return code is an [`OptimisationFailure`](@ref), and its own fallback runs.",#
                 :pcol => "`pcol`: Rule of the panel collapse, an [`AbstractPanelCollapseAlgorithm`](@ref). It states how the collapse of the Asset Panel onto the sub-portfolios weighs a member at an observation where the member is outside the universe. [`RenormaliseActive`](@ref) divides by the weight of the active members, and [`InactiveAsCash`](@ref) reads the missing weight as cash with a zero feature.",#
                 # Cross-validation.
                 :n_folds => "`n_folds`: Number of folds.",#
                 :n_test_folds => "`n_test_folds`: Number of folds held out for testing in each combination. The remaining `n_folds - n_test_folds` folds train.",#
                 :purged_size => "`purged_size`: Number of observations to purge between train and test sets.",#
                 :embargo_size => "`embargo_size`: Number of observations to embargo after the test set.",#
                 :train_idx => "`train_idx`: Training set indices.",#
                 :test_idx => "`test_idx`: Test set indices.",#
                 :train_size => "`train_size`: Training window size.",#
                 :test_size => "`test_size`: Test window size.",#
                 :period => "`period`: Time period for date-based walk-forward cross-validation.",#
                 :period_offset => "`period_offset`: Offset added to each date of the walk forward, after the `adjuster`.",#
                 :adjuster => "`adjuster`: Function for adjusting walk-forward dates.",#
                 :previous => "`previous`: A date of the period grid that falls between two timestamps maps to the earlier timestamp if `true`, and to the later timestamp if `false`.",#
                 :expand_train => "`expand_train`: Whether to expand the training window over time. An Online Scheme sets it `true`, because a fold cannot un-fold an observation.",#
                 :reduce_test => "`reduce_test`: Whether to allow the last test window to be smaller.",#
                 :subset_size => "`subset_size`: Size of each random subset.",#
                 :n_subsets => "`n_subsets`: Number of random subsets.",#
                 :max_comb => "`max_comb`: Largest number of possible asset subsets, `binomial(N, subset_size)`, for which the draw takes ranks of the subsets. Above it, or above `typemax(Int)`, the draw takes the assets of each subset, and draws a repeated subset again. The subsets of one draw are distinct under both methods. It can be a `BigInt`.",#
                 :window_size => "`window_size`: Rolling window size for randomised cross-validation.",#
                 :n_iter => "`n_iter`: Trial count, the count of the candidates that the randomised search draws. Each trial sets every key of one parameter set. When every value is a vector and the space holds fewer points, the search takes each point once.",#
                 :cv => "`cv`: Cross-validation estimator.",#
                 :cv_res => "`cv_res`: The split of the data by `cv`, an [`AbstractCrossValidationResult`](@ref). The default splits the data argument by `cv`. A caller that runs many estimators over one scheme splits once and passes the split to each call. Then every estimator scores the same folds, and a scheme that draws at random draws once. The method still reads the evaluation settings and the fold predicates of `cv`.",#
                 :scorer => "`scorer`: Search scorer, a [`CrossValSearchScorer`](@ref), or a vector of them. Given the orientation-normalised score matrix (rows = CV splits, columns = parameter sets), it gives one value per parameter set, bigger is better, or the column index of the best parameter set. The matrix is normalised so that **higher is always better**, whatever the risk measure, so a scorer selects the largest aggregate score (see [`AbstractCrossValidationSearchScorer`](@ref)).",#
                 :s_sca => "`s_sca`: Reduction of the values of a vector of search scorers in `scorer` to one value per candidate, after the values of each scorer are multiplied by its [`scorer_scale`](@ref), a [`Sca_VecToScaM`](@ref), or `nothing` for the sum that [`SumScalariser`](@ref) gives. [`EachValue`](@ref) lets each scorer order the candidates alone, and gives one ranking per scorer. Inert when `scorer` holds one scorer.",#
                 :scale_scorer => "`scale`: Weight of this search scorer in a vector of search scorers, read through [`scorer_scale`](@ref). A negative scale is a negative weight. It is inert for one scorer.",#
                 :cv_meta => "`cv`: Inner cross-validation scheme of the sub-portfolios, an [`OptCVE_Onl`](@ref), or `nothing`. A scheme gives the outer optimiser the out-of-sample returns of each sub-portfolio. `nothing` gives it the returns of the solve over the full sample.",#
                 :scorer_meta => "`scorer`: Selects one path from the population of each sub-portfolio under a [`CombinatorialCrossValidation`](@ref), an [`AbstractPredictionScorer`](@ref) or a function, or `nothing`. `nothing` selects with [`NearestQuantilePrediction`](@ref). The constructor refuses a value that is not `nothing` when `cv` is not a `CombinatorialCrossValidation`.",#
                 :train_score => "`train_score`: Whether to also compute the training set score.",#
                 :rank_prediction => "`rank_prediction`: Whether the Result also keeps, in `rank_predictions`, the prediction that the search scored for each kept candidate. With `false`, the search stores no prediction.",#
                 :path_ids => "`path_ids`: Path identifiers for cross-validation splits.",#
                 :train_scores => "`train_scores`: Training set scores, in the shape of `test_scores`, or `nothing` when the search records none. Under a [`CombinatorialCrossValidation`](@ref), one matrix per path, and under a rule of [`AbstractSearchReduction`](@ref) in `r_sca` with a vector of measures, one of these per measure, so that `train_scores[k][p]` is path `p` of measure `k`.",#
                 :test_scores => "`test_scores`: Test set scores, one row per fold or path and one column per candidate, oriented so that a higher score is better. Under a rule of [`AbstractSearchReduction`](@ref) in `r_sca`, [`EachValue`](@ref) or [`PerCandidate`](@ref), with a vector of measures, one such matrix per measure, in the order of `r`.",#
                 :lens_grid => "`lens_grid`: Lenses of each candidate, one vector of lenses per column of the score matrices, in grid order.",#
                 :val_grid => "`val_grid`: Values of each candidate, one tuple per column of the score matrices, in the order of the lenses of that candidate.",#
                 :opt_cv => "`opt`: Optimal estimator found by cross-validation, `ranked[1]`. Under [`EachValue`](@ref), the winner of each value, or `nothing` for an empty entry.",#
                 :idx_cv => "`idx`: Index of the optimal parameter configuration, `rank_idx[1]`. Under [`EachValue`](@ref), the index of the winner of each value, or `nothing` for an empty entry.",#
                 :n_best => "`n_best`: Count of the best candidates that the search keeps in rank order. A count larger than the count of the candidates that finished every fold keeps those candidates alone. A scorer that gives the index of one winner keeps one candidate.",#
                 :ranked_cv => "`ranked`: The kept candidates as configurations, best first. Each one is built from the estimator that the search was given, through the lenses of its own grid point. The search keeps no fitted result. Under [`EachValue`](@ref), one such vector for each value.",#
                 :rank_idx_cv => "`rank_idx`: Column of the score matrices of each kept candidate, in the order of `ranked`. Under [`EachValue`](@ref), one such vector for each value.",#
                 :rank_scores_cv => "`rank_scores`: Value of [`candidate_values`](@ref) of each kept candidate, in the order of `ranked`, signed as `test_scores`: the value of one scorer, or the reduction through `s_sca` of a vector of scorers. Under [`PerCandidate`](@ref), the value of each scorer is the combination of its values over the measures. `nothing` when the scorer gives the index of one winner. Under [`EachValue`](@ref), one entry for each value.",#
                 :rank_predictions_cv => "`rank_predictions`: The prediction that the search scored for each kept candidate, in the order of `ranked`, the object that [`fit_and_predict`](@ref) gave, or `nothing` when the search has `rank_prediction = false`. Its type follows the scheme: a [`MultiPeriodPredictionResult`](@ref), or a [`PopulationPredictionResult`](@ref) under a [`MultipleRandomised`](@ref) or a [`CombinatorialCrossValidation`](@ref) scheme. Under [`EachValue`](@ref), one such vector for each value, and two rankings that keep the same candidate hold the same object.",#
                 :path_ids_search => "`path_ids`: Path of each row of `test_scores`: the path of each fold under a [`MultipleRandomised`](@ref) scheme, `1:M` under a [`CombinatorialCrossValidation`](@ref), whose rows are paths, and `nothing` for a scheme with one path.",#
                 :asset_idx => "`asset_idx`: Asset column indices per fold.",#
                 :q_scorer => "`q`: Quantile level of the population's risks that the selected path is nearest to.",#
                 :r_kwargs => "`r_kwargs`: Keyword arguments forwarded to [`oriented_score`](@ref). It must not contain `sca`, because the reduction of a vector of risk measures is `sca` itself.",#
                 :sca_path => "`sca`: Reduction of the oriented scores of a vector of risk measures in `r` to one score for each path, a [`Sca_VecToScaM`](@ref), or `nothing`, which gives the sum of [`SumScalariser`](@ref). Inert when `r` holds one measure.",#
                 :r_sca => "`r_sca`: Reduction of the oriented scores of a vector of risk measures in `r` to one score in each fold or path, a [`Sca_VecToScaM`](@ref), or `nothing` for the sum that [`SumScalariser`](@ref) gives. [`EachValue`](@ref) keeps one score matrix per measure, and gives one ranking per measure. [`PerCandidate`](@ref) keeps one score matrix per measure, and combines the measures once per candidate, after the search scorer. Inert when `r` holds one measure.",#
                 :sca_candidate => "`sca`: Reduction of the values of the risk measures of one candidate, each the value that the search scorer gives for the score matrix of the measure, a [`Sca_VecToScaM`](@ref), or `nothing` for the sum that [`SumScalariser`](@ref) gives.",#
                 :q_kwargs => "`q_kwargs`: Keyword arguments forwarded to `Statistics.quantile`, such as its `alpha` and `beta`.",#
                 :p_cv => "`grid`: Hyperparameter search grid.",#
                 :wd => "`wd`: Weight drift the fold's return series is read under, or `nothing` to read it at the target weights of the fold.",#
                 :fa_cv => "`fa`: Fee amortisation algorithm the fold's realised series charges the two fixed fee terms on, or `nothing` to inherit the clock the fee itself states. It overrides `Fees.fa` for that series alone, and it reaches the fit not at all.",#
                 :pws => "`pws`: Previous-weights source the fold loop threads into the next fold, or a rule that picks it. The default [`DriftDependentWeights`](@ref) follows `wd`. It gives the target weights of the previous fold when `wd` is `nothing`, and its drifted weights when `wd` is set. The table of [`AbstractPreviousWeightsSource`](@ref) gives the four settings of `wd` and `pws`.",#
                 :mws => "`mws`: Weights Source of each member: [`TargetWeights`](@ref) reads the weights of the optimisation step of a member, and [`RealisedWeights`](@ref) reads the weights that the share counts of its finite allocation realise. A finite allocation Result gives its realised weights under both.",#
                 :store_weight_path => "`store_weight_path`: If `true`, the fold stores the weight path it computed; if `false`, a reader rebuilds it on demand.",#
                 :cv_strict => "`strict`: If `true`, a Held Gap raises an `ArgumentError`; if `false`, it warns and the pair contributes zero. A Held Gap is an (observation, asset) pair at which the fold's weight is non-zero and the asset's return is missing, which is what a delisting inside a test window makes.",#
                 # The covariance forecast evaluation summary and its figures.
                 :cfe_step_weighting => "`step_weighting`: [`AbstractStepWeighting`](@ref) that weights each scored step in the mean of a calibration ratio and in its Gaussian band. [`DegreesOfFreedomStepWeighting`](@ref), the default, weights a step by the degrees of freedom of its ratio, and [`EqualStepWeighting`](@ref) gives every step the same weight.",#
                 :cfe_scored_steps => "`scored_steps`: If `false`, the window of a point is the last `window` steps of the walk-forward, and a step with no active asset adds nothing to it. If `true`, the window is the last `window` scored steps, so it stretches over a step with no active asset, and a point sits only at a scored step.",#
                 :cfe_whole_windows => "`whole_windows`: If `false`, the series covers every step of the evaluation, and a point with no whole window is `NaN` and drawn blank. If `true`, the series starts at its first whole window.",#
                 # Prediction result fields.
                 :pred_nx => "`nx`: Asset name vector.",#
                 :pred_nf => "`nf`: Factor name vector.",#
                 :pred_nb => "`nb`: Benchmark name vector.",#
                 :pred_B => "`B`: Benchmark returns.",#
                 :pred_ne => "`ne`: Exogenous Series name vector.",#
                 :pred_E => "`E`: Exogenous Series, `observations × series`, whose columns a consumer reads by name. `NaN` marks an absent value.",#
                 :ts => "`ts`: Timestamp vector.",#
                 :iv_ret => "`iv`: Implied volatilities.",#
                 :ivpa => "`ivpa`: Implied volatility risk premium adjustment.",#
                 :pred_res => "`res`: Optimisation result from the training fold.",#
                 :hw => "`hw`: Held-weights record of the fold, or `nothing` when the fold held its target weights on every observation.",#
                 :hw_X => "`X`: Asset returns of the fold, as the view the fold was scored over.",#
                 :hw_U => "`U`: Weight path, `observations × assets`, or `nothing` when it was not stored and is rebuilt on demand.",#
                 :hw_w => "`w`: Held weights after the last observation of the fold.",#
                 :hw_wd => "`wd`: Weight drift that produced the path and the held weights.",#
                 :pred => "`pred`: Collection of fold predictions.",#
                 :mrd => "`mrd`: Aggregated multi-period returns result.",#
                 :id_pred => "`id`: Path or fold identifier.",#
                 :opt_pred => "`opt`: The estimator the online arm of the fold loop threaded, folded through the last training end, or `nothing` on a batch run. [`Resume`](@ref) re-enters the loop from it.",#
                 # Allocation.
                 :shares => "`shares`: Number of shares allocated per asset.",#
                 :cost_alloc => "`cost`: Cost of the allocation.",#
                 :cash_alloc => "`cash`: Remaining uninvested cash after allocation, from the third method of the collateral algorithm of the input. It includes the cash that no side received, and it is negative when the book borrows.",#
                 :rtol_wr => "`rtol`: Relative tolerance of a held weight, in `[0, 1)`. An asset that can take the weight is held when its absolute weight is larger than `rtol` times the largest absolute weight of those assets. A solver leaves an asset that it does not hold at a weight near zero, not at zero. The rule gives such an asset no part. `0` reads each nonzero weight as held.",#
                 :fees_alloc => "`fees`: Fee the allocation paid over the whole horizon. It is the sum of the two sides' charges, and it is never signed.",#
                 :unit => "`unit`: Lot unit of each asset, the number of shares that one purchase buys. A [`LotUnit`](@ref) states it, and a [`LotUnitEstimator`](@ref) resolves it against `sets`. A share count is a non-negative integer multiple of the lot unit of its asset. The default `LotUnit(1)` buys whole shares.",#
                 :sets_alloc => "`sets`: Universe sets that a [`LotUnitEstimator`](@ref) in `unit` resolves against, or `nothing`. The universe must name the assets of the input in the order of `w`.",#
                 # Hierarchical and Schur complement optimisers.
                 :ri => "`ri`: Inner risk measure.",#
                 :ri_res => "`ri`: The intra-cluster risk measure the optimisation ran under, or a vector of them, stored resolved.",#
                 :ro_res => "`ro`: The inter-cluster risk measure the optimisation ran under, or a vector of them, stored resolved.",#
                 :hr_core => "`hr`: The [`HierarchicalResult`](@ref) that holds the fields every hierarchical result shares. Each of its properties reads through this result.",#
                 :ro => "`ro`: Outer risk measure.",#
                 :scai => "`scai`: Inner scalariser. `nothing` gives the sum of [`SumScalariser`](@ref).",#
                 :scao => "`scao`: Outer scalariser. `nothing` gives the sum of [`SumScalariser`](@ref).",#
                 :params => "`params`: Schur complement bundle, or a vector of bundles whose portfolios the allocation blends.",#
                 :gamma_schur => "`gamma`: Schur complement parameter, in `[0, 1]`. At `0` the recursion augments no block, and with a [`Variance`](@ref) measure the allocation equals that of [`HierarchicalRiskParity`](@ref) under a [`Variance`](@ref) measure. A larger value subtracts more of the cross-cluster block from the covariance block of each half, which moves the allocation towards the minimum variance portfolio. Under [`MonotonicSchurComplement`](@ref) it is the upper end of the searched range, not the value that the allocation runs at.",#
                 :gamma_schur_res => "`gamma`: The Schur complement parameter that the allocation ran at. It holds one value for one bundle, and one value per bundle for a vector of bundles. Under [`MonotonicSchurComplement`](@ref) it is the value that the search chose, which is at most the `gamma` of the bundle.",#
                 :pdm_schur => "`pdm`: Repair of an augmented covariance block that is not positive definite. A repair that throws raises an error. With `nothing` there is no repair, and the recursion abandons the allocation at such a block. The [`MonotonicSchurComplement`](@ref) search needs that, and a caller that keeps the weights gets an error that names the `gamma` that failed.",#
                 :r_res_schur => "`r`: The measure that the optimisation ran under, resolved by [`factory`](@ref). It holds one measure for one bundle, and one measure per bundle for a vector of bundles. The type of `r` is not a type parameter of the Result, so the Results of two measures have one type.",#
                 # Iterative solvers.
                 :tol => "`tol`: Convergence tolerance.",#
                 :lambda_sspo => "`lambda`: The weight of the ``L_1`` penalty of the short-term sparse portfolio.",#
                 :gamma_sspo => "`gamma`: The soft-threshold width. The ratio `lambda / gamma` is twice the weight of the quadratic coupling in Equation 13 of [lai2018sspo](@cite).",#
                 :iter => "`max_iters`: Maximum number of iterations.",#
                 # Near optimal centering.
                 :opt_w_noc => "`opt_w`: Anchor portfolio of the objective, or one for each point of a frontier sweep. If `nothing`, a sub-problem solves it.",#
                 :min_risk_w_noc => "`min_risk_w`: Anchor portfolio of minimum risk. If `nothing`, a sub-problem solves it.",#
                 :max_return_w_noc => "`max_return_w`: Anchor portfolio of maximum return. If `nothing`, a sub-problem solves it.",#
                 # Optimiser config.
                 :kwargs => "`kwargs`: More keyword arguments.",#
                 # Near optimal centering result fields.
                 :attrs_noc => "`attrs`: The resolved bundle of the inner JuMP optimiser, a [`ResolvedJuMPOptimiser`](@ref), which the Model Assembly reads.",#
                 :opt_w => "`opt_w`: Anchor portfolio of the objective, or a vector of them.",#
                 :max_return_w => "`max_return_w`: Anchor portfolio of maximum return.",#
                 :min_risk_w => "`min_risk_w`: Anchor portfolio of minimum risk.",#
                 :opt_w_ini => "`opt_w_ini`: Initial weights of the sub-problem of the objective.",#
                 :max_return_w_ini => "`max_return_w_ini`: Initial weights of the sub-problem of maximum return.",#
                 :min_risk_w_ini => "`min_risk_w_ini`: Initial weights of the sub-problem of minimum risk.",#
                 :opt_w_retcode => "`opt_w_retcode`: Return code of the sub-problem of the objective, or one for each point of a frontier sweep.",#
                 :max_return_w_retcode => "`max_return_w_retcode`: Return code of the sub-problem of maximum return.",#
                 :min_risk_w_retcode => "`min_risk_w_retcode`: Return code of the sub-problem of minimum risk.",#
                 :rt_opt => "`rt_opt`: Return floor ``\\epsilon_{1}`` of the near optimal region, or one for each point of a frontier sweep.",#
                 :max_return_rt => "`max_return_rt`: Return of the anchor of maximum return.",#
                 :min_risk_rt => "`min_risk_rt`: Return of the anchor of minimum risk.",#
                 :rt_ends => "`rt_ends`: The span of each return term that holds a [`Frontier`](@ref), as `i => (rt_min_i, rt_max_i)` pairs, or `nothing` when no return term holds one. The low end is the return of the term at the anchor of minimum risk. The high end is its return at the portfolio that maximises that term alone.",#
                 :rk_opt => "`rk_opt`: Risk ceiling ``\\epsilon_{2}`` of the near optimal region, or one for each point of a frontier sweep.",#
                 :rk_delta => "`rk_delta`: Width of the near optimal region in risk, the slack of the risk ceiling `rk_opt` at the anchor of the objective.",#
                 :rt_delta => "`rt_delta`: Width of the near optimal region in return, the slack of the return floor `rt_opt` at the anchor of the objective.",#
                 :noc_retcode => "`noc_retcode`: Return code of the centring solve, or one for each point of a frontier sweep.",#
                 # Discrete allocation result fields.
                 :l_model => "`l_model`: `JuMP` model for the long allocation.",#
                 :s_model => "`s_model`: `JuMP` model for the short allocation.",#
                 :l_retcode => "`l_retcode`: Return code for the long allocation sub-problem.",#
                 :s_retcode => "`s_retcode`: Return code for the short allocation sub-problem.",#
                 # Risk budgeting.
                 :rbr => "`rbr`: The resolved risk budget of the model, an [`AbstractResolvedRiskBudgeting`](@ref).",#
                 :l_wass => "`l`: Weight of the tail term in the Esfahani-Kuhn loss. The mean term is not scaled by it.",#
                 :r_wass => "`r`: Radius of the type-1 Wasserstein ambiguity ball. It multiplies a decision variable, so it is not a constant offset.",#
                 :g_rm => "`g`: Risk aversion parameter.",#
                 :max_phi => "`max_phi`: Maximum allowed value for any OWA weight.",#
                 :owa_lo => "`owa_lo`: OWA weights of the loss tail, a vector or a callable of the number of observations. They weigh the smallest returns.",#
                 :owa_hi => "`owa_hi`: OWA weights of the gain tail, held reversed, so that they weigh the largest returns. The constructor stores the reversal of `owa_lo` when it receives the rule [`ReversedOWAWeights`](@ref), and stores a given `owa_hi` as given.",#
                 :owa_w => "`owa`: OWA weights, a vector or a callable of the number of observations.",#
                 :owa_method => "`weighting`: OWA weight estimation method.",#
                 :lm_k => "`k`: L-moment order.",#
                 :fractional_count => "`fractional_count`: Rule for a count of observations that is not whole.",#
                 :alpha_i => "`alpha_i`: Lower integration bound for the tail Gini approximation.",#
                 :a_sim => "`a_sim`: Number of integration points for the tail Gini approximation.",#
                 # Portfolio summary statistics.
                 :ps_n_periods => "`n_periods`: Number of observations in the return series.",#
                 :ps_ppy => "`ppy`: Periods per year, the annualisation factor. 252 for daily, 52 for weekly, 12 for monthly returns, and 1 states each figure per period.",#
                 :ps_alpha => "`alpha`: Tail probability of the CVaR, ``\\alpha \\in [0, 1]``.",#
                 :ps_compound => "`compound`: `true` when the drawdown statistics read a compounded wealth path, and `false` when they read the cumulative sum of the returns.",#
                 :strict_held_gap => "`strict`: Whether a Held Gap of the returns raises an `ArgumentError`. With `false`, it warns and contributes zero. Only the methods that take weights, or an [`AbstractOptimisationResult`](@ref), read it.",#
                 :ps_ann_return => "`ann_return`: Annualised arithmetic mean return.",#
                 :ps_ann_volatility => "`ann_volatility`: Annualised sample standard deviation.",#
                 :ps_sharpe => "`sharpe`: Annualised Sharpe ratio, the excess of the mean return over the risk-free rate `rf`, divided by the volatility. It is `NaN` when the volatility is zero.",#
                 :ps_sharpe_stderr => "`sharpe_stderr`: Standard error of `sharpe`. It corrects for the skewness and the excess kurtosis of the returns, and **not** for their serial dependence. A series scored under a Weight Drift is serially dependent through the weights that it held, so on such a series this figure is less than the true standard error. The summary of a book of a forecast evaluation corrects it for the observations that the forward windows share, see [`forecast_book_summary`](@ref).",#
                 :ps_sortino => "`sortino`: Annualised Sortino ratio, the excess of the mean return over the risk-free rate `rf`, divided by the downside deviation below `rf`. It is `NaN` when the downside deviation is zero or only round-off.",#
                 :ps_calmar => "`calmar`: Annualised return divided by the absolute value of the maximum drawdown. It is `NaN` when the series has no drawdown, or one that is only round-off.",#
                 :ps_max_drawdown => "`max_drawdown`: Maximum drawdown, in return space, so it is not positive.",#
                 :ps_cvar => "`cvar`: Conditional Value-at-Risk at `alpha`, in return space, so a tail loss is negative.",#
                 # Inference on the Sharpe ratio of a return series.
                 :sr_x => "`x`: Periodic return series, or a matrix with one return series in each column. A `NaN` entry is an observation that is not available, and the function drops it.",#
                 :bsr => "`bsr`: Benchmark Sharpe ratio per period, in the frequency of `x`.",#
                 :R_trials => "`R`: Periodic returns of every trial of the search, observations × trials. A `NaN` entry is an observation that the trial does not have.",#
                 # The value-level verbs that reduce a prior to the Investable Mask.
                 :strict_inv => "`strict`: If `true`, a held asset outside the Investable Mask, or a Held Gap of the scenarios, raises an `ArgumentError` that names the assets. If `false`, a warning names the assets. The function then drops the weights of the assets outside the mask, and a Held Gap contributes zero.",#
                 # The fold context of the online step.
                 :cache_opt => "`cache`: Optional [`ReturnsBufferState`](@ref), the fold context of the online step. It is `nothing` until [`partial_fit!`](@ref) writes one, and `optimise(opt)` with no returns reads it. The returns themselves are carried by the prior, which owns the rows once; this holds every other column of the returns data and the context pinned at the first step. [`factory`](@ref) carries it unchanged and [`port_opt_view`](@ref) slices it to the selected assets.",#
                 :cache_rows => "`cache`: Optional [`ReturnsBufferState`](@ref), the fold context of the online step. It is `nothing` until [`partial_fit!`](@ref) writes one, and `optimise(opt)` with no returns reads it. This head holds no prior, so it is the bottom of the chain and its state carries the returns themselves, beside every other column of the returns data and the context pinned at the first step. [`factory`](@ref) carries it unchanged and [`port_opt_view`](@ref) slices it to the selected assets.",#
                 # The fold aggregations of an Asset Scorer.
                 :fold_alg => "`stat`: The [`AbstractFoldStatistic`](@ref) that each test window gives to each asset that it covers. [`Value`](@ref) keeps the raw value of the risk measure, and [`Rank`](@ref) keeps the rank of the asset in the window.",#
                 :fold_bib => "`bib`: The orientation of the values on a test window, from [`window_bigger_is_better`](@ref): the [`bigger_is_better`](@ref) flag of one risk measure, or `true` for a vector, whose values are oriented.")
