# `arg_dict`: the data, the moments and the matrices estimated from them, the
# regime-adjusted and exponentially weighted estimators, and the partial fit states.
# `01_Tables.jl` declares the table. `unique_key_dict!` refuses a key that another
# entry holds with a different description, in this file or in another one.
unique_key_dict!(arg_dict, :arg_dict,
                 # Weight vectors.
                 :pw => "`w`: Portfolio weights vector `assets × 1`.",#
                 :ow => "`w`: Observation weights vector `observations × 1`.",#
                 :oow => "`w`: Optional observation weights vector `observations × 1`, or a concrete subtype of [`AbstractDynamicWeights`](@ref). If `nothing`, the computation is unweighted.",#
                 :eqw => "`w`: Optional equilibrium weights vector `assets × 1`. If `nothing`, [`equilibrium_mu`](@ref) uses equal weights.",#
                 :dep_w => "`w`: The observation weights of the statistic, a vector `observations × 1` that [`variance_observation_weights`](@ref) resolves, or `nothing` for an unweighted statistic.",#
                 :w_pin => "`w`: The observation weights under which the batch fit makes the choice that the method pins, or `nothing` when that fit is unweighted.",#
                 # Matrix processing.
                 :pdm => "`pdm`: Positive definite matrix estimator.",
                 :opdm => "`pdm`: Optional positive definite matrix estimator.",
                 :dn => "`dn`: Matrix denoising estimator.",
                 :odn => "`dn`: Optional matrix denoising estimator.",
                 :dt => "`dt`: Matrix detoning estimator.",
                 :odt => "`dt`: Optional matrix detoning estimator.",
                 :mp => "`mp`: Matrix processing estimator.",
                 :omp => "`mp`: Optional matrix processing estimator.",
                 :mpa => "`mpa`: Matrix processing algorithm.",
                 # Moments.
                 :me => "`me`: Expected returns estimator.",
                 :ome => "`me`: Optional expected returns estimator. A vector method does not use it. If it is `nothing`, a matrix method uses a [`SimpleExpectedReturns`](@ref).",
                 :ce => "`ce`: Covariance estimator.",#
                 :ve => "`ve`: Variance estimator.",#
                 :ve_slot => "`ve`: Variance estimator, or a covariance estimator, of which the fit reads the variances alone. An estimator of another package, such as `StatsBase.SimpleCovariance()`, is a valid value. It has no field for observation weights, so [`factory`](@ref) puts it in a [`GeneralCovariance`](@ref) that holds them.",#
                 :ske => "`ske`: Coskewness estimator.",
                 :kte => "`kte`: Cokurtosis estimator.",
                 :de => "`de`: Distance matrix estimator.",
                 :malg => "`moment`: Moment algorithm.",
                 :deviation_alg => "`deviation`: The deviations that the moment reads: all of them, or those below the target alone.",
                 :pf_n => "`n`: Number of observations folded into the state.",
                 :pf_mu => "`mu`: Running mean of the observations folded into the state, `assets × 1`.",
                 :pf_M2 => "`M2`: Running second central co-moment accumulator, `assets × assets`. It is the sum over the observations and not the covariance, so the call with no data divides it by `n`.",
                 :pf_M3 => "`M3`: Running third central co-moment accumulator, `assets × assets²`. It is the sum over the observations and not the coskewness, so the call with no data divides it by `n`.",
                 :pfcache => "`cache`: Optional partial-fit state. It is `nothing` until [`partial_fit!`](@ref) writes one. When the caller gives no data matrix, the batch verb of the estimator reads it. Each propagation channel does one thing with it. [`factory`](@ref) keeps it unchanged, because a factory call resolves the configuration, not the sample. [`port_opt_view`](@ref) copies the entries of the selected assets into a new state, so the viewed estimator holds the state of those assets alone. [`obs_weights_view`](@ref) removes it, because a state has no slice on the observation axis. Only a type with an observation-weights field has that channel. A type with no such field falls through to the identity method, so it keeps its state. A family whose state has no exact asset slice removes it on both axes and names the reason.",
                 :cvg => "`cvg`: Optional [`CoveragePolicy`](@ref). `nothing` selects the reduce-and-expand path of the Coverage Universe. On that path, an asset that is not finite or not active at an observation of the window is `NaN` in all of the result. A policy replaces that path with available-case estimation. The fit of each cell reads the observations at which all the assets of that cell are finite and active, and each cell has its own denominator. An asset is in the result where [`admits`](@ref) admits it.",
                 :ddof_centre => "`ddof`: Degrees of freedom that a fitted centre takes from the sample of the inner estimator. A given centre takes none, and an inner estimator that does not read the count of an estimated mean does not read it.",#
                 :pf_cvg => "`cvg`: Optional [`CoverageCounts`](@ref), the per-cell denominators and the per-asset records of an available-case fold. It is `nothing` when the estimator holds no [`CoveragePolicy`](@ref), so the plain state costs nothing.",
                 :cvg_shared => "`shared`: Running sum of the squared deviations of each asset over the observations that it shares with each other asset. A `Ref` holds the matrix, and the fold writes it in place. The entry `[i, j]` holds the sum of asset `i` over the observations of the pair, about its mean over them. The `Ref` holds `nothing` while every asset has the same observations, because each entry is then the diagonal of the co-moment accumulator. The field is `nothing` under [`OwnRowVariance`](@ref), and in the state of a mean or a variance, which has no pairs.",
                 :corrected => "`corrected`: If `true`, the estimator applies the Bessel correction. `Statistics` or `StatsBase` applies it, with the divisor that each weight type defines.",#
                 :mutgt => "`target`: Shrinkage target.",#
                 :mu_intensity => "`intensity`: The rule that sets the interval of the shrinkage intensity. It is a member of [`AbstractShrunkExpectedReturnsIntensity`](@ref), or `nothing` for no clamp. `nothing` keeps the shrinkage and uses the raw intensity of the formula.",#
                 :me_shrink_alg => "`shr`: The shrinkage algorithm. It holds the shrinkage target.",#
                 :me_cval => "`val`: Custom expected returns value.\n\n  - If a scalar, every asset gets this value.\n  - If a vector, each element is the value of one asset.\n  - If a callable, the estimator calls it as `val(X; dims = dims, kwargs...)`, and it must return one value per asset.",#
                 :metric => "`metric`: The metric that `Distances.pairwise` applies to the observations of each series.",#
                 :metric_args => "`args`: More positional arguments, which `Distances.pairwise` takes after the series.",#
                 :metric_kwargs => "`kwargs`: More keyword arguments for `Distances.pairwise`.",#
                 :t => "`t`: Threshold value.",#
                 :oiv => "`iv`: Optional implied volatility matrix. The estimator reads it only when one of its inner covariance estimators is an [`ImpliedVolatility`](@ref).",#
                 ## Regression
                 :M => "`M`: Loadings matrix `assets × factors`.",#
                 :L => "`L`: Loadings matrix `assets × reduced_dimensions` in the reduced basis of a dimension reduction.",#
                 :b => "`b`: Regression intercept vector.",#
                 :esigma => "`esigma`: Idiosyncratic covariance. A vector holds the variances alone, and a matrix holds the full covariance.",#
                 :edof => "`edof`: Degrees of freedom of each residual series, one entry per asset. It is the effective count of the observations that measure the variance of the asset, less the parameters that the fit spent on the asset. A regression estimator writes it over equally weighted observations, and a prior that writes `esigma` restates it in the count of its variance estimator.",#
                 :ediv => "`ediv`: Divisor of each idiosyncratic variance, one entry per asset, in the effective count of `edof`. The variance is the weighted residual sum of squares in that count, divided by this entry. A prior that writes `esigma` writes it.",#
                 :rf_mu => "`mu`: The latest Return Forecast, one entry per asset of the coverage universe, in return units, `NaN` for an asset the member forecasts nothing for.",#
                 :rf_hist => "`hist`: Return Forecast history `observations × assets`, in return units, or `nothing` for a member that computes none.",#
                 :rf_scores => "`scores`: The recipe that turns the Descriptors into cross-sectional scores.",#
                 :rf_unit => "`unit`: The Forecast Unit the intermediate forecast is read in, before the member converts it to return units.",#
                 :rf_scale => "`scale`: Multiplicative scale applied to the Return Forecast after it reaches return units. It sets the strength of the forecast without moving the fitted coefficients.",#
                 :rf_horizon => "`horizon`: Number of forward observations the target of the fit averages over.",#
                 :rf_lag => "`lag`: Number of observations between the scored observation and the first return of its target window.",#
                 :fe_table_ppy => "`ppy`: Observations per year of the annualised columns of the table, whatever the horizon of a row is. It defaults to the `ppy` of the evaluation, so the table and the summary of one evaluation share their units. `1` gives the statistics per observation.",#
                 :cross_sectional_ties => "`ties`: Rule that ranks the equal values of a cross-section. `:average` gives each value of a tie the mean of the positions the tie takes, so a rank correlation does not read the order of the assets, and a constant cross-section has no rank correlation. `:ordinal` gives the values of a tie consecutive positions, in the order of the asset axis. The two rules give the same ranks to a cross-section with no tie.",#
                 :ic_assets => "`assets`: Number of assets that each coefficient reads. A coefficient is a quotient of sums over the assets, so its round-off grows with their number. It decides only which series is constant to round-off. `0` counts the round-off of the mean alone.",#
                 :cs_ic_rd => "`rd`: The returns data that the prior read, or `nothing` to reconstruct the asset returns from the fit of the block.",#
                 :idio_ahead => "`ahead`: Whether each idiosyncratic return is divided by the volatility estimated before it. `true` divides the return of observation ``t`` by the volatility of observation ``t - 1``, whose estimate has not read that return, so a variance forecast that is right gives standardised returns of unit variance, and the first observation has no standardised return. `false` divides the return by the volatility of its own observation, whose estimate has read it, which pulls every standardised return toward zero and caps its size.",#
                 :fd_nf => "`nf`: Name of each factor on the factor axis of the answer, or `nothing` when the block names no factor. The axis is the one that the verb answers on, raw or reduced.",#
                 :fd_fam => "`fam`: Family label of each factor on the factor axis of the answer, or `nothing` when the block labels no family. A view selects the factors of one family with a [`LabelGroup`](@ref).",#
                 :rf_whole_history => "`whole_history`: Whether the fit reads every observation of the returns data, with the block's histories placed into the rows they were fitted on, rather than the block's rows alone.",#
                 :crit => "`crit`: Factor selection criterion. A [`PValue`](@ref), or a `Val` of one symbol of [`STEPWISE_REGRESSION_CRITERIA`](@ref).",#
                 :r2variant => "`variant`: Name of the pseudo-``R^2`` variant a maximisation criterion reads, or `nothing` to take the default of the criterion.",#
                 :realg => "`direction`: Regression algorithm.",#
                 :target => "`target`: Regression model target.",#
                 :dretgt => "`target`: Regression model target.",#
                 :dr_target => "`dr_target`: Dimension reduction target.",#
                 :csrint => "`intercept`: Whether a per-observation intercept is fitted. When `false`, the regression runs through the origin of the cross-section.",
                 :csrlev => "`leverage`: Whether the fit marks the Leverage-One Pairs of each observation in the `h1` field of [`CrossSectionalRegression`](@ref), through [`cross_sectional_leverage_one`](@ref). When `false`, the fit runs no leverage check and `h1` is `nothing`, so every reader of the mask reads every residual as data.",
                 :csalg => "`solve`: Solve algorithm, an [`AbstractCrossSectionalSolveAlgorithm`](@ref). It decides what the fit does with a rank-deficient weighted design.",#
                 :mcap_p => "`p`: Exponent applied to the market capitalisation. A value of `0` needs no capitalisation matrix, because every eligible asset then takes the same weight.",#
                 ## Gerber
                 :gerbalg => "`stat`: Gerber covariance algorithm.",#
                 :gerbce => "`ce`: Gerber covariance estimator.",#
                 :stdarr => "`sd`: Standard deviation vector of `X`, shaped to be consistent with `X`.",#
                 :c1 => "`c1`: Confusion-zone threshold on the raw, uncentred return, in standard deviations of the asset. The confusion zone rejects an observation only when both assets are inside it.",#
                 :c2 => "`c2`: Indecision-zone threshold on the centred, standardised return, in standard deviations of the asset. The indecision zone rejects an observation when both assets are inside it. A centred return of exactly zero is inside the zone at every `c2`.",#
                 :c3 => "`c3`: Outer cut-off on the centred, standardised return, in standard deviations of the asset. The cut-off rejects an observation when either asset is above it.",#
                 :sbn => "`n`: Severity exponent of the Smyth-Broby contribution. The contribution of an observation is `kappa / (1 + gamma^n)`, where `gamma` is the divergence of the pair.",#
                 :sbalg => "`stat`: Smyth-Broby covariance algorithm.",#
                 ## Mutual and var info
                 :bins => "`bins`: Binning algorithm or fixed number of bins.",#
                 :normalise => "`normalise`: If `true`, the result is the normalised mutual information or the normalised variation of information.",#
                 :hist_gaps => "`gaps`: `nothing` when `X` has no gap, else the flag of a gap for each column of `X`. The default finds them with [`gapped_columns`](@ref). A caller who knows that `X` is finite can pass `nothing`, and the function then reads every row.",#
                 :xj => "`xj`: Data vector for variable `j`.",#
                 :xi => "`xi`: Data vector for variable `i`.",#
                 :jidx => "`j`: Index of variable `j`.",#
                 :iidx => "`i`: Index of variable `i`.",#
                 :Tobs => "`T`: Number of observations.",#
                 ## Distance
                 :dopower => "`power`: Optional integer exponent, which the distance algorithm applies entry by entry. [`Distance`](@ref) states which quantity it raises. `nothing` and `1` both give the base distance, so only `power >= 2` changes the result.",#
                 :dalg => "`transform`: The distance algorithm.",#
                 :dmetric => "`metric`: The metric that `Distances.pairwise` applies to the columns of the base distance matrix.",#
                 :dmetric_args => "`args`: More positional arguments, which `Distances.pairwise` takes after the base distance matrix.",#
                 :dmetric_kwargs => "`kwargs`: More keyword arguments for `Distances.pairwise`. A `dims` here replaces the default `dims = 2`.",#
                 :fdmetric => "`metric`: Distance metric applied to the rows of the feature matrix.",#
                 :fcalg => "`collapse`: Feature collapse algorithm, which reduces a window of time-varying features to one distance matrix. It has no effect on a 2-D feature matrix.",#
                 :calg => "`agg`: Collapse algorithm, the aggregator applied along the observation axis.",#
                 :fdpair => "`pair`: Rule for a pair of assets with no shared active row in the window.",#
                 :fdsim => "`sim`: Similarity matrix algorithm that computes the similarity matrix from the feature distance matrix. The constructor computes the default one time from `metric`, and a later change of `metric` leaves it.",#
                 :fdape => "`ape`: Asset Panel producer, or `nothing` to read the panel that the returns data holds. A producer is configuration. It builds a static panel at the point of use, from the prior result and the returns of the subproblem that runs it. So a view passes it through, and a fold refits it.",#
                 :fdsel => "`sel`: Feature Selector that names the Panel Fields that the Feature Matrix stacks, or `nothing` to stack the values of every field. An entry is a field name, a field paired with the levels or labels that it keeps, a field paired with one level or label, a tensor field paired with a [`LabelGroup`](@ref), or a field paired with `:observed`. The order of the vector is the order of the columns.",#
                 :fdstrict => "`strict`: Whether a `sel` entry throws when it names a field, a level, a label or a group that the Asset Panel does not hold. When `strict` is `false`, the entry warns, and the estimator drops it.",#
                 :fdrows => "`rows`: The observation rows a time-varying Asset Panel stacks, as positions or as a `Bool` mask, and `Colon()` for every row. A static panel has no observation axis and refuses any other value.",#
                 :fdplc => "`placeholder`: The value that the Feature Matrix holds at a value column's cell that holds the placeholder of a blank that no fill reached, or `nothing` to keep the stored placeholder. A cell that a fill policy wrote holds data, and the Feature Matrix keeps its value. The default `NaN` shows where no data exists, so no reader takes the placeholder as data.",#
                 :bddes => "`des`: The parts of the blend, a non-empty vector of distance estimators. Each part computes its own distance matrix from the same arguments.",#
                 :bdw => "`w`: The weight of each part, one entry for each part, or `nothing` for equal weights. The kernel divides the weights by their sum. A part with weight `0` computes nothing and drops no asset.",#
                 :bdalg => "`blend`: The blend rule, which joins the distance matrices of the parts into one.",#
                 :bdscale => "`scaler`: The scale rule that changes the units of the distance matrix of a part before the blend. One rule for every part, a vector with one rule or `nothing` for each part, or `nothing` to read each part in its own units.",#
                 :bdsim => "`sim`: Similarity matrix algorithm that computes the similarity matrix from the blended distance matrix. The constructor computes the default one time from the Descriptors and the blend, and a later change of one of them leaves it.",#
                 :bdp => "`p`: The exponent of the power mean, above `1` and not `2`, or `Inf` for the largest distance over the parts with a positive weight.",#
                 # Stats.
                 :sigma => "`sigma`: Covariance matrix `assets × assets`.",#
                 :mu => "`mu`: Expected returns vector `assets × 1`.",#
                 :rho => "`rho`: Correlation matrix `assets × assets`.",
                 :sigrho => "`sigma`: Covariance-like or correlation-like matrix `assets × assets`.",
                 :sigrhoX => "`X`: Covariance-like or correlation-like matrix `assets × assets`.",
                 :kt => "`kt`: Cokurtosis matrix `assets^2 × assets^2`.",#
                 :sk => "`sk`: Coskewness matrix `assets × assets^2`.",#
                 :V => "`V`: Sum of the negative spectral slices of the coskewness matrix `assets × assets`.",
                 :X => "`X`: Data matrix `observations × assets` if the `dims` keyword does not exist or `dims = 1`, `assets × observations` when `dims = 2`.",#
                 :o_X => "`o_X`: The returns matrix of the caller when the `X` of the prior result is a different matrix, and `nothing` otherwise. The estimators that lift a factor-axis prior onto the asset axis overwrite `X`, with the reconstruction `F * transpose(M) .+ transpose(b)` or with scenarios of the factor model. `o_X` holds the asset returns that they received, over the same observations and the same assets. Read it as `original_X`, which is always a matrix, and not as this field.",#
                 :F => "`F`: Data matrix `observations × factors` if the `dims` keyword does not exist or `dims = 1`, `factors × observations` when `dims = 2`.",#
                 :Xv => "`X`: Data vector `observations × 1`.",#
                 :X_sub => "`X`: Returns matrix of the subproblem, `observations × assets`.",#
                 :X_Xv => "`X`: Data matrix or vector.",#
                 :Z => "`Z`: Feature matrix, `assets × features` when `dims = 1` and `features × assets` when `dims = 2`. It can also be a 3-D array of time-varying features, whose last axis is always the observation axis: `assets × features × observations` when `dims = 1`, and `features × assets × observations` when `dims = 2`.",#
                 :plfe => "`pl`: Structure source, always an estimator so that it refits per fold: a network estimator (a graph, whose `sep` measures the separations `proximity` grades) or a clustering estimator (a partition, for which `proximity` is inert). A precomputed result is not accepted -- an Estimator does not hold a Result.",#
                 :plfalg => "`proximity`: Phylogeny feature algorithm: the rule turning the source's separations into feature values. Inert for a partition source, which has no separation to grade.",#
                 :pfname => "`name`: Name of the Panel Field that the producer builds, or `nothing` for the name that the producer derives. A non-empty string replaces the derived name. The Feature Selector `sel`, [`feature_labels`](@ref) and every message read the resolved name.",#
                 :dims => "`dims`: Dimension along which the computation runs.",#
                 :rounding => "`rounding`: The `RoundingMode` that turns a real number into a count. The default `RoundNearestTiesUp` gives the nearest integer, and an exact half rounds up. `RoundDown` gives the floor, `RoundUp` gives the ceiling, and `RoundNearest` sends an exact half to the even integer. A fraction of a set rounds exactly with [`fraction_round`](@ref), so a product such as `0.575 * 100 = 57.49999999999999` does not hide a half.",#
                 :dims_rd => "`dims`: Accepted and ignored. A `ReturnsResult` holds its observations along the rows, so the call passes `dims = 1`. The method takes no other keyword that it does not list: an unknown keyword raises the `MethodError` of the language, and no estimator swallows it.",#
                 :dims_chk => "`dims`: Dimension selector to check.",#
                 :sym_msg => "`sym`: Symbolic name used in the error message.",#
                 :omean => "`mean`: Optional precomputed centre of the data.",
                 :ex => "`ex`: Parallel execution strategy.",#
                 :alpha => "`alpha`: Quantile level for the lower tail. The bound is [`Num_SigCal`](@ref), so the slot takes the level itself, an [`AbstractSignificanceCalibrationAlgorithm`](@ref) that computes it from the prior result, or a plain function of the same five arguments.",#
                 :alpha_ltd => "`alpha`: The quantile level of the lower tail.",#
                 :beta => "`beta`: Quantile level for the upper tail. The bound is [`Num_SigCal`](@ref), so the slot takes the level itself, an [`AbstractSignificanceCalibrationAlgorithm`](@ref) that computes it from the prior result, or a plain function of the same five arguments.",#
                 # Risk-free rate.
                 :rf => "`rf`: Risk-free rate.",#
                 # Fields of the returns data and the price data.
                 :ivpa_iv => "`ivpa`: Implied volatility risk premium adjustment, a positive number that every asset shares, or a vector of positive numbers with one entry per asset.",#
                 :ng => "`ng`: Names of the Exogenous Graphs (graphs × 1). A consumer of a graph selects an entry of `G` by one of these names.",#
                 :G => "`G`: Exogenous Graphs (graphs × 1): one [`ExogenousGraph`](@ref) or one [`ExogenousGraphSeries`](@ref) for each name of `ng`. An integer key of a series is a row of the observation axis.",#
                 # Cross-sectional transforms.
                 :min_group_size => "`min_group_size`: Smallest estimation set a group may carry and still be estimated from. A group below it, and every asset that carries no group, takes the whole observation's statistics instead.",#
                 :atol_cs => "`atol`: Absolute tolerance below which a cross-sectional scale counts as zero. An observation at or below it carries no dispersion, so its finite cells score zero rather than dividing by that scale.",#
                 # Descriptors.
                 :mcap => "`mcap`: Name of the Panel Field that weights the market return, the market capitalisation of each asset.",#
                 :nonneg_pnl => "`nonneg`: Names of Panel Fields that must be non-negative wherever they are observed and active, or `nothing` for no check. A negative value raises a `DomainError`, because a volume, a share count, a price, a short interest, a dividend, a debt or a sales figure below zero is a data error and not a signal.",#
                 :gt0_pnl => "`gt0`: Names of Panel Fields that must be strictly positive wherever they are observed and active, or `nothing` for no check. A value at or below zero raises a `DomainError`, because a price, a market capitalisation, a share count or a total of assets at or below zero is a data error and not a state of the firm. A denominator that valid data can make zero or negative carries no such guard, and its ratio is `NaN`.",#
                 :agg_obs => "`agg_obs`: Number of consecutive observations aggregated into one update of the recursion. A value of one updates the recursion at every observation.",#
                 :group_ewb => "`group`: Name of the categorical Panel Field that the shrinkage groups the cross-section by, or `nothing` to leave every beta raw.",#
                 :min_group_size_ewb => "`min_group_size`: Smallest group, counted over the estimation set, that is shrunk toward its own mean. A smaller group is shrunk toward the mean of the whole estimation set, and an asset that carries no group keeps its raw beta.",#
                 :bounds_ewb => "`bounds`: `(lo, hi)` bounds on the weight that a shrunk beta keeps on its raw value. The bounds `(0, 1)` let the data set the weight alone.",#
                 :window_roll => "`window`: Number of observations in the window.",#
                 :skip_roll => "`skip`: Number of the most recent observations that the window excludes, so the window ends at observation `t - skip`.",#
                 :sign_roll => "`sign`: Multiplier of the window sum, `1` or `-1`. A sign of `1` reads the window as momentum, and a sign of `-1` reads it as reversal.",#
                 :roll_cache => "`cache`: The carried state of the cumulative sums, or `nothing` before the first call to [`partial_fit!`](@ref). It is the one Result this estimator holds, and its type bound is the enforcement of that exception. The batch call [`descriptor`](@ref) ignores it. The carry fold of a [`CrossSectionalFactorPrior`](@ref) reads the Descriptor of each new observation off it, with [`descriptor_step`](@ref).",#
                 :ew_desc_cache => "`cache`: The carried state of the exponentially weighted recursion, an [`ExpWeightedMeanState`](@ref), or `nothing` before the first call to [`partial_fit!`](@ref). It is the one Result this estimator holds, and its type bound is the enforcement of that exception. The batch call [`descriptor`](@ref) ignores it. The carry fold of a [`CrossSectionalFactorPrior`](@ref) reads the Descriptor of each new observation off it, with [`descriptor_step`](@ref).",#
                 :ew_vol_desc_cache => "`cache`: The carried state of the recursions of the volatility, an [`ExpWeightedVolatilityState`](@ref), or `nothing` before the first call to [`partial_fit!`](@ref). It is the one Result this estimator holds, and its type bound is the enforcement of that exception. The batch call [`descriptor`](@ref) ignores it. Only a `ce` that is a [`RegimeAdjustedExpWeightedVariance`](@ref) folds, so the state exists for that `ce` alone. The carry fold of a [`CrossSectionalFactorPrior`](@ref) reads the Descriptor of each new observation off it, with [`descriptor_step`](@ref).",#
                 :lag_desc_cache => "`cache`: The carried state of the lagged quantity of the last `lag` observations, a [`LagDescriptorState`](@ref), or `nothing` before the first call to [`partial_fit!`](@ref). It is the one Result this estimator holds, and its type bound is the enforcement of that exception. The batch call [`descriptor`](@ref) ignores it. The carry fold of a [`CrossSectionalFactorPrior`](@ref) reads the Descriptor of each new observation off it, with [`descriptor_step`](@ref).",#
                 :ew_beta_desc_cache => "`cache`: The carried state of the recursion, an [`ExpWeightedBetaState`](@ref) for an [`ExpWeightedBeta`](@ref), an [`ExpWeightedMacroSensitivityState`](@ref) for an [`ExpWeightedMacroSensitivity`](@ref) and an [`ExpWeightedDownsideBetaState`](@ref) for an [`ExpWeightedDownsideBeta`](@ref), or `nothing` before the first call to [`partial_fit!`](@ref). It is the one Result this estimator holds, and its type bound is the enforcement of that exception. The batch call [`descriptor`](@ref) ignores it. The carry fold of a [`CrossSectionalFactorPrior`](@ref) reads the Descriptor of each new observation off it, with [`descriptor_step`](@ref).",#
                 :exponentiate_roll => "`exponentiate`: Whether the Descriptor is the simple return `exp(sign * S) - 1` rather than the log return `sign * S`, where `S` is the sum of the log returns of the window.",#
                 # Regime adjusted estimators.
                 :decay => "`decay`: Exponential decay factor for the exponentially weighted estimator.",#
                 :min_obs => "`min_obs`: Minimum number of observations required before the estimator produces a valid result.",#
                 :ew_min_obs => "`min_obs`: Fewest valid observations of an asset with an estimate that is not `NaN`. It is a count, or a rule that takes the decay factors and returns the count. The default [`HalfLifeWarmup`](@ref) is the half-life of the decay.",#
                 :hac_lags => "`hac_lags`: Count of the lags of the Heteroskedasticity and Autocorrelation Consistent (HAC) estimate of the returned moment, or `nothing` for no lags. The lags change the moment that the estimator returns and not its regime multiplier, which reads the moment with no lags.",#
                 :hac_vol => "`hac_vol`: The volatility that standardises the deviations of the HAC correlation on the separate correlation path. [`OwnVolatility`](@ref), the default, divides each deviation by its own volatility, so the state is positive semidefinite where every asset has the same observations. [`VolatilityBeforeUpdate`](@ref) divides a row and its lags by the HAC volatility before the row, and its state need not be. It has no effect where `hac_lags` or `cor_decay` is `nothing`.",#
                 :hac_k => "`k`: Bartlett weight of each lag.",#
                 :hac_buffer => "`buffer`: Circular buffer of the lagged deviations, the oldest one first. Each entry holds zero where no deviation exists, and each one is damped by the root of the decay for each deviation of its asset since.",#
                 :hac_lagged => "`lagged`: Working array for the weighted sum of the lagged deviations.",#
                 :hac_total => "`total`: Running weighted sum of the HAC products, seeded at zero.",#
                 :hac_weight => "`weight`: Running total of the weights in `total`, in units of the true moment on returns with no autocorrelation. It takes the step of `total` on the exact factor of each product.",#
                 :ra_hac => "`hac`: The [`HacState`](@ref) of the returned variance, or `nothing` where `hac_lags` is `nothing`.",#
                 :ra_cov_hac => "`hac`: The [`HacState`](@ref) of the returned covariance, or of the returned correlation where `cor_decay` is set. It is `nothing` where `hac_lags` is `nothing`.",#
                 :ra_hac_variance => "`hac_variance`: The [`HacState`](@ref) of the returned variances on the separate correlation path, or `nothing` elsewhere.",#
                 :cor_vol => "`cor_vol`: The variance that standardises each product of the separate correlation path. The variance state is seeded at zero, so in the warm-up the raw state gives the first products of the correlation more weight than the bias tables of the regime statistic assume. [`BiasCorrectedVolatility`](@ref), the default, divides the state by its weight first. `nothing` reads the raw state, the rule of the oracle. The steady state is the same under both. It has no effect where `cor_decay` is `nothing`.",#
                 :regime_method => "`regime_method`: Regime adjustment method that computes the regime statistic of each observation, or `nothing` for no regime adjustment.",#
                 :regime_decay => "`regime_decay`: Exponential decay factor of the regime state, or a rule that takes `decay` and returns the factor. The default [`ScaledHalfLifeDecay`](@ref) has one half of the half-life of `decay`. A value above `2^(-1/138) ≈ 0.99499`, which is a regime half-life above 138 observations, makes the regime state slow to follow the variance that it corrects. After the variance changes level, the multiplier keeps correcting a mismatch that the variance has already absorbed, so it can overshoot and act erratically. The estimator gives no warning, and it computes the same recursion at every value in `(0, 1)`.",#
                 :regime_min_obs => "`regime_min_obs`: Count of regime observations that the estimator needs before it applies the regime multiplier, or a rule that takes `decay` and returns the count. The default [`HalfLifeWarmup`](@ref) is one half of the half-life of `decay`. Before that count the multiplier is one.",#
                 :regime_mult_bounds => "`regime_mult_bounds`: Optional `(lo, hi)` bounds of the regime multiplier. If `nothing`, no clamp runs.",#
                 :min_val => "`min_val`: Minimum threshold to prevent division by zero or degenerate estimates.",#
                 :centring => "`centring`: The location each deviation is taken from. [`EstimatedCentring`](@ref), the default, estimates the location of each asset and divides each term by the bias that the estimate puts in it, so the moment is unbiased from the second valid return whatever the mean. [`PreCentred`](@ref) takes the returns as deviations from a mean of zero. [`ZeroStartCentring`](@ref) takes the location of a recursion from zero that is not divided by its weight.",#
                 :zs_debias => "`debias`: How the mean is read out of the state of the recursion, which starts at zero. [`ZeroStartDebias`](@ref), the default, divides the state by the sum of its weights, `1 - decay^n`, so the mean of an asset with a short history is not biased toward zero. `nothing` keeps the undivided state, which shrinks that mean toward zero, by one half after one half-life.",#
                 :ra_debias => "`debias`: Whether the regime statistic corrects the bias of the estimate it reads. The inverse of an estimated variance is too large on average (Jensen's inequality). Under [`ExactDebias`](@ref), the default, the statistic skips an estimate of `n + 3` terms or fewer, for `n` directions. It divides the rest by the bias factor that its `regime_method` reads. The diagonal target also divides its sum by the factor of its law, which reads the correlation of the assets and the noise of each estimate, for the first-moment and the log methods. [`LawDebias`](@ref) divides by the law of the estimate alone, and takes the deviation as independent of the estimate. `nothing` scores the raw statistic.",#
                 :ra_lag_records => "`lag_records`: Circular buffer of the records of the recent observations, the counts, the valid assets and, for a covariance, the overlap of the locations before each one, which the exact factor of a HAC product reads. It is `nothing` under [`PreCentred`](@ref) or without HAC.",#
                 :ra_term_method => "`method`: Regime adjustment method whose moments of one term the table holds.",#
                 :ra_x => "`gamma_shape`: Shape parameter of the log regime adjustment.",#
                 :ra_y => "`gamma_scale`: Scale parameter of the log regime adjustment.",#
                 :ra_kappa => "`kappa`: Precomputed normalisation constant `digamma(x) + log(y)` for the log regime adjustment.",#
                 :ra_norm_x => "`kappa`: First-moment normalisation constant for the regime adjustment.",#
                 :ra_variance => "`variance`: Running per-asset variance vector.",#
                 :ra_X2 => "`X2`: Working array for the terms of the current observation, the squared deviations over their exact factors.",#
                 :ra_z2 => "`z2`: Standardised squared returns of the current observation, which the regime statistic reads.",#
                 :ra_location => "`location`: Exponentially smoothed location (mean) vector.",#
                 :obs_count => "`obs_count`: Per-asset count of observations processed.",#
                 :old_obs_count => "`old_obs_count`: Per-asset observation count from the previous step.",#
                 :ra_active => "`active`: Boolean mask of the assets that are active now.",#
                 :regime_state => "`regime_state`: Current smoothed regime state, or `nothing` before the first scored observation.",#
                 :n_regime_obs => "`n_regime_obs`: Count of the observations that advanced the regime state.",#
                 :ra_bias => "`bias`: Table of the bias factors of the regime statistic, one per count of observations, which grows as the counts grow. It is `nothing` where the estimator has `debias = nothing` or has no regime method, and a target that reads no such table leaves it empty.",#
                 :ra_cov_bias => "`bias`: Store of the bias factors of the regime statistic. A portfolio target keeps a table with one factor per count of observations, and the diagonal target a table with the moments of one term per count, and each table grows as the counts grow. The Mahalanobis target keeps the interpolation nodes of its factor over the count of observations, one set for each count of assets that it meets, in `nodes`, and in `kappa` and `spread` the tables of the factor of the variance noise on the separate correlation path, one entry per count. It is `nothing` where the estimator has `debias = nothing` or has no regime method, and a target that reads no store leaves it empty.",#
                 :fit_memory => "`memory`: The [`FitMemory`](@ref) in which the fits of this estimator keep their bias factors, or `nothing`. It is not configuration, and it changes no answer. An outer fit that fits the estimator again many times fills it with [`with_fit_memory`](@ref).",#
                 :cor_decay => "`cor_decay`: Exponential decay factor for the correlation smoother.",#
                 :regime_target => "`regime_target`: Regime-adjustment target, which names the regime statistic of one observation and so the part of the covariance that the multiplier calibrates.",#
                 :ra_w => "`w`: Optional portfolio weights for the portfolio target, as one vector over the assets or as a matrix whose rows are portfolios. If `nothing`, the target uses inverse-volatility weights, and it makes them again at each observation from the bias-corrected covariance block before it.",#
                 :ra_recursion => "`recursion`: The rule that computes the bias factor of the Mahalanobis statistic from the level recursion over its directions. [`MeanLevelRecursion`](@ref), the default, takes the mean log-determinant of each level inside the exponential, which reads 0.2 % to 1.3 % low near the gate. [`GaussianLevelRecursion`](@ref) carries the covariance of the log-determinant of each level too, which reads within the noise of a Monte Carlo of the pre-centred law. Its nodes cost 2 s to 5.4 s for each count of assets that a fit meets, where the default costs 0.3 s to 0.9 s, and it may be removed if its gain on the forecasts of the estimator does not pay that cost.",#
                 :ra_mahalanobis_indefinite => "`indefinite`: The rule for a covariance block that is not positive definite. Assets with different histories can give one. [`ScoreIndefiniteBlock`](@ref), the default, passes the block as it is to the ridges of `tries`. A block that no ridge factorises takes no regime update, and a small negative eigenvalue can score a large statistic. [`ClipIndefiniteBlock`](@ref) clips the eigenvalues of its correlation at zero and keeps the variances, as the report does. [`RefuseIndefiniteWarmup`](@ref) refuses a block with a negative eigenvalue while the block is young, which `ExactDebias()` already skips.",#
                 :ra_ridge_tries => "`tries`: Count of the ridges that the Cholesky factor of the block tries after the plain factor fails. The first ridge is `min_val` times the mean variance of the block, and each later ridge is `step` times the one before. A block that no ridge factorises takes no regime update.",#
                 :ra_ridge_step => "`step`: Factor of each ridge of the Cholesky factor of the block over the ridge before it, as the field `step` of [`RidgeCholeskySquareRoot`](@ref).",#
                 :ra_indefinite => "`indefinite`: The rule for a covariance block that is not positive definite. A block of assets with different histories need not be one, and a direction with a small positive variance on it scores a large statistic. [`RefuseIndefiniteWarmup`](@ref), the default, refuses a block with a negative eigenvalue while the block is young, and scores it once the gate that the Mahalanobis target reads under `ExactDebias()` opens for the same assets, under every `debias`. [`ClipIndefiniteBlock`](@ref) clips the eigenvalues of its correlation at zero and keeps the variances. [`ScoreIndefiniteBlock`](@ref) scores the block as it is.",#
                 :ra_covariance => "`covariance`: Running exponentially weighted covariance matrix, seeded at zero.",#
                 :ra_weight => "`weight`: Running total of the weights that each pair of assets holds in `covariance`. It takes the step of `covariance` on a unit outer product, so a pair gains weight only at an observation where both of its assets are valid. It is `nothing` where `cor_decay` carries the correlation in `cor_state`.",#
                 :ra_cor_state => "`cor_state`: Running exponentially weighted correlation state, or `nothing` where one decay governs both the variance and the correlation.",#
                 :ra_cor_weight => "`cor_weight`: Running total of the weights that each pair of assets holds in `cor_state`. It takes the step of `cor_state` on a unit outer product, so a pair gains weight only at an observation where both of its assets are valid. It is `nothing` where one decay governs both the variance and the correlation.",#
                 :ra_moment => "`moment`: Running exponentially weighted second moment of the deviations at `decay`, which the rank test of a [`MahalanobisTarget`](@ref) reads on the separate correlation path. It is `nothing` on the path with one decay, under every other target, and with no regime method.",#
                 :ra_gaps => "`gaps`: The [`RegimeGapMoment`](@ref) that the rank test of a [`MahalanobisTarget`](@ref) reads after the first missing return. It is empty before that return, and `nothing` under every other target and with no regime method.",#
                 :ra_XXt => "`XXt`: Working matrix for the products of the current deviations, each one over its exact factor.",#
                 :ra_Xi => "`Xi`: Working array for the current centred returns.",#
                 # Plain exponentially weighted estimators.
                 :ew_overlap => "`overlap`: Overlap of the locations of each pair of assets, the sum over their common valid returns of the products of the two unnormalised weights, which the factor of a pair reads. It is `nothing` under [`PreCentred`](@ref), which takes no location.",#
                 :ew_rows => "`rows`: Number of the observations folded so far, the rows that hold a `NaN` included, in a `Ref` that the fold writes in place. Unlike `obs_count`, an asset that leaves the active mask does not reset it, so it is the `size(X, 1)` of a batch fit over the same rows, which [`observation_count`](@ref) reads.",#
                 :ew_weight => "`weight`: Running total of the weights that each pair of assets holds in `covariance`. It takes the step of `covariance` on a unit outer product, so a pair gains weight only at an observation where both of its assets are valid.",#
                 :ew_holiday => "`holiday`: The rule that repairs the state after a step on which an asset with a history has no return. `nothing`, the default, repairs nothing: the pairs of the asset hold, the state can fail to be positive semidefinite, and the read restores the report. [`ScaleHolidayPairs`](@ref) scales those pairs by the root of the decay where the state fails a Cholesky test. The state then stays positive semidefinite. Under [`OwnRowVariance`](@ref) the read then shrinks the correlation of each scaled pair. A state with HAC lags scales them at each holiday, with no test.",#
                 :ew_pair_variance => "`pair_variance`: The rule that names the observations of the two variances that normalise the cross product of a pair. [`SharedRowVariance`](@ref), the default, reads the observations that both assets share, so a change of volatility outside them does not move the correlation. [`OwnRowVariance`](@ref) reads all the observations of each asset. The variances of the report are the same under both rules.",#
                 :ew_shared => "`shared`: Running squares of each asset over the observations that it shares with each other asset, in a `Ref` that the fold writes in place. The entry `[i, j]` holds the squares of asset `i` over the observations of the pair. The `Ref` holds `nothing` while every asset has the same observations, because each entry is then the variance of the state. The field is `nothing` under [`OwnRowVariance`](@ref).",#
                 :hac_shared => "`shared`: Running HAC squares of each asset over the observations that it shares with each other asset. The form is that of the field `shared` of [`ExpWeightedCovarianceState`](@ref). It is `nothing` for a variance and under [`OwnRowVariance`](@ref).",#
                 :hac_shared_weight => "`shared_weight`: Running total of the weights in `shared`, in the same form.",#
                 :hac_shared_total => "`shared_total`: Running HAC sum of each pair over the observations that both assets share, in the form of `shared`. The `Ref` holds `nothing` while `total` is that sum. A holiday under [`ScaleHolidayPairs`](@ref) parts the two.",#
                 :ew_cache => "`cache`: Running state of an incremental fit, or `nothing` before the first call to [`partial_fit!`](@ref). It is the one Result this estimator holds, and its type bound is the enforcement of that exception. A fit over a matrix ignores it.",#
                 :ew_mu => "`mu`: Running exponentially weighted mean vector, seeded at zero.",#
                 :sq => "`sq`: Whether to use variance instead of volatility in the inverse weighting.",#
                 :wfalg => "`obj`: Weight finaliser error formulation algorithm.",#
                 :wfnorm => "`norm`: Norm of the deviation from the target weights. The programme bounds the norm itself and does not divide it, so the `ddof` of the norm has no effect.",#
                 :wfdev => "`dev`: Whether the deviation is relative to the target weights or absolute.",#
                 :wfpen => "`placement`: Place of the Objective Penalty in the limit at a risk of exactly zero. The default gives the exact limit.",#
                 :res_retcode => "`res`: Optional result or message from the solver.",#
                 :N_msc => "`N`: Number of evenly spaced values of `gamma` the monotonic Schur complement scans for its turning point, both ends included.",#
                 :alpha_dirichlet => "`alpha`: Dirichlet concentration parameter.",#
                 :opt_hier => "`opt`: Base hierarchical optimiser configuration.",#
                 :strict_opt => "`strict`: Whether a constraint that names an asset or a group that `sets` does not hold raises an error. When it is `false`, the constraint generator warns and skips the entry.",#
                 :strict_conv => "`strict`: Whether to raise an error if convergence is not achieved.",#
                 :schalg => "`gamma_rule`: Algorithm that chooses the value of `gamma` that the allocation runs at.",#
                 # Partial fit states.
                 :pf_M => "`M`: Running second-moment accumulator of the observations folded into the state, about `mu`.",
                 :pf_max_history => "`max_history`: Optional cap on the number of observations the buffer keeps. `nothing` keeps every observation folded so far. A capped buffer drops its oldest observations as new ones arrive and holds the last `max_history` of them. The call with no data reads those rows only. The cap is the window of the fit. An estimator wrapped in [`Online`](@ref) returns the batch fit over the last `max_history` observations, also when its statistic has an exact update.",#
                 :pf_nx_pinned => "`nx`: The names of the asset columns, which the first block pins.",#
                 # The masks of a returns buffer.
                 :pf_buffer_A => "`A`: Backing matrix of the active mask, of the shape of `X`, or `nothing` when the buffer records no activity. Rows `off + 1` to `off + n` are the mask of the observations, cell for cell with them. It is fixed by the first append, and it is what lets the call with no data tell a delisting from a holiday.",#
                 :pf_buffer_M => "`M`: Backing matrix of the estimation mask, of the shape of `X`, or `nothing` when the buffer records none. It is the second per-observation mask the batch verbs take, it is carried on the same terms as `A`, and only the two regime-adjusted families read it.",#
                 :pf_active_mask => "`amsk`: The active mask of the block, of the shape of `X`, or `nothing`. A buffer records it for every observation it holds or for none of them.",#
                 :pf_estimation_mask => "`emsk`: The estimation mask of the block, of the shape of `X`, or `nothing`. It is carried on the same terms as `amsk`.",#
                 :cvg_active_mask => "`amsk`: The active mask of `X`, of the shape of `X`, or `nothing`. When it is not `nothing`, it takes the place of the active mask of `pnl`. When it is `nothing`, the call reads the active mask of `pnl`.",#
                 :robust_fits => "`robust_fits`: A [`RobustFitRecord`](@ref) that makes this call and the read of the location share one robust fit, or `nothing`.",#
                 # The price gap fill.
                 :strict_span => "`strict`: If `true`, a window with a gap from a `PricesResult` that states no Listing Span raises an `ArgumentError`. If `false`, it issues a warning.",#
                 # The price jumps.
                 :jump_factor => "`factor`: Largest move of a price that is not a Price Jump, as a ratio of two prices. It is greater than one. A move is a jump when the ratio of the later price to the earlier one is more than `factor` or less than `1 / factor`.",#
                 # The benchmark weights of a Factor Exposure.
                 :strict_bw => "`strict`: If `true`, a benchmark weight that is not finite on an active cell raises an `ArgumentError`. If `false`, it reads as zero, and a warning names the cells.",#
                 # The source of the returns of a factor regression.
                 :x_src_re => "`x_src`: The source of the loadings that the factor regression gives, `nothing` or an [`AbstractReturnsSource`](@ref). `nothing` takes the loadings of the Prior Result when it holds them, and otherwise fits the regression on the asset returns `rd.X`. [`DataSource`](@ref) always fits on `rd.X`. [`ExcessSource`](@ref) always fits on the returns in excess of the benchmark, `rd.X - rd.B`, the Excess Frame. [`PriorSource`](@ref) takes the loadings of the Prior Result only, and refuses a Prior Result that holds none. A regression inside a prior keeps `nothing`, and the prior states the source.",#
                 # The factor attribution.
                 :unknown_att => "`unknown`: Rule for an entry the factor model does not state, and for the variance split of a Leverage-One Pair, a subtype of [`AbstractUnknownEntryRule`](@ref). [`EntrywiseUnknown`](@ref) gives `NaN` for every number that reads one, [`ZeroUnknown`](@ref) reads it as zero, and [`KindwiseUnknown`](@ref) applies one rule to each kind.",#
                 :trim_att => "`trim`: Whether a static loadings matrix drops the first `lag` observations, as an exposure history with the same lag does. A static matrix reads every observation otherwise.",#
                 # The spread of a return series.
                 :constant_series => "`constant`: Rule that decides when a return series is constant to round-off, a subtype of [`AbstractConstantSeriesRule`](@ref). A constant series has a volatility of zero, so it has no Sharpe ratio. A ratio reads a risk of that size as zero. [`PriceRatioRoundOff`](@ref), the default, allows each return the round-off of one price ratio. [`EntryCountRoundOff`](@ref) allows that round-off times the number of entries.",#
                 # The robust covariance estimators.
                 :rob_me => "`me`: Optional expected returns estimator that fixes the centre of the robust fit. If `nothing`, the fit estimates its own robust location.",#
                 :rob_q => "`q`: Probability of the cut-off of the squared distance above which an observation is an outlier, `0 < q < 1`. See [`robust_outliers`](@ref).",#
                 :rob_ce => "`ce`: Robust covariance estimator whose location is the expected return.",#
                 :mcd_alg => "`alg`: Search algorithm of the subset of the minimum covariance determinant, a subtype of [`AbstractMinimumCovarianceDeterminantAlgorithm`](@ref).",#
                 :mcd_exact_fit => "`exact_fit`: Rule for an exact fit, a subset of `h` observations that lie on a hyperplane, a subtype of [`AbstractExactFitRule`](@ref). [`DropExactFit`](@ref), the default, keeps the best subset that is not an exact fit. [`KeepExactFit`](@ref) returns the exact fit, whose covariance is singular, with its hyperplane. If `nothing`, the fit raises a [`SingularFitError`](@ref) at the first exact fit.",#
                 :mcd_exact_fit_test => "`exact_fit_test`: Test that reads whether the scatter of a subset is an exact fit, a subtype of [`AbstractExactFitTest`](@ref). [`PivotShareTest`](@ref), the default, reads the Cholesky pivots of the scatter. [`DeviationRankTest`](@ref) reads the QR factorisation of the deviations of the observations.",#
                 :mcd_iters => "`max_iters`: Largest number of concentration steps from one start of the search, positive. When the steps from the best start do not converge in them, the fit keeps the last subset with a warning. It is not the `n_csteps` of [`FastMCD`](@ref), the number of steps before that search keeps its best starts.",#
                 :mcd_alpha => "`alpha`: Subset fraction of the minimum covariance determinant, `1/2 <= alpha <= 1`. The subset holds `h` observations, `h = (n + p + 1) ÷ 2` at `alpha = 1/2` and `h = n` at `alpha = 1`. With a shrinkage, `h = ⌈alpha n⌉` and at least `n ÷ 2 + 1`.",#
                 :mcd_ssc => "`ssc`: Optional small-sample correction of the covariance. If `nothing`, the covariance gets the consistency factor alone. It is `nothing` when the fit shrinks. The constructor chooses the default one time from `shr`, and a later change of `shr` leaves it.",#
                 :mcd_rw => "`rw`: Optional reweighting step that follows the raw fit, a subtype of [`AbstractRobustReweighting`](@ref). If `nothing`, the estimate is the raw fit.",#
                 :rw_q => "`q`: Probability of the cut-off of the squared distance below which the reweighting step keeps an observation, `0 < q < 1`.",#
                 :s_rho => "`rho`: Rho function of the M-scale of the S estimate, a subtype of [`AbstractSRho`](@ref).",#
                 :s_bdp => "`bdp`: Breakdown point of the S estimate, the largest share of outliers that cannot move it without bound, `0 < bdp <= 1/2`.",#
                 :s_alg => "`alg`: Search algorithm of the S estimate, a subtype of [`AbstractSAlgorithm`](@ref).",#
                 :s_degenerate => "`degenerate`: Rule for a start of the S search whose weights keep too few observations, a subtype of [`AbstractDegenerateStartRule`](@ref). [`DropDegenerateStart`](@ref), the default, drops such a start. If `nothing`, the search raises a [`SingularFitError`](@ref) at the first such start.",#
                 :s_iters => "`max_iters`: Largest number of I-steps from one start of the search, positive. When the steps from the best start do not converge in them, the fit returns their last iterate with a warning.",#
                 :max_scale_iters => "`max_scale_iters`: Largest number of steps of one M-scale of an [`SCovariance`](@ref), positive. When an M-scale that the search compares does not converge in them, the fit takes its last value with a warning. The M-scale ranks the starts of the search, so a small number can make the search keep another start.",#
                 :s_arp => "`arp`: Asymptotic rejection probability of the Rocke rho, the share of the observations of a normal sample that get the weight zero, `0 < arp < 1`.",#
                 :s_rhs => "`rhs`: Rule for the right side of the equation of the M-scale of the bisquare rho, a subtype of [`AbstractRightSideRule`](@ref). [`FiniteSampleRightSide`](@ref) takes `bdp * (1 - p/n)`, and [`AsymptoticRightSide`](@ref) takes `bdp`.",#
                 :s_n_refine => "`n_refine`: Number of I-steps from each start before the search keeps the best starts.",#
                 :s_start_ce => "`ce`: Robust covariance estimator whose fit is the start of the S search, a subtype of [`AbstractRobustCovarianceEstimator`](@ref).",#
                 :mm_target => "`target`: Part of the estimate whose efficiency `eff` tunes the constant of the M-step, a subtype of [`AbstractEfficiencyTarget`](@ref).",#
                 :mm_eff => "`eff`: Asymptotic efficiency of the shape of the M-step at the normal model, relative to the sample covariance, `0 < eff < 1`.",#
                 :mm_iters => "`max_iters`: Largest number of steps of the M-step, positive. An M-step that does not converge in them returns its last iterate with a warning.",#
                 :mm_s => "`s`: S estimator of the first part of the MM estimate, an [`SCovariance`](@ref). It gives the breakdown point and the scale.",#
                 :mm_rw => "`rw`: M-step of the second part of the MM estimate, a [`BisquareReweighting`](@ref). It gives the efficiency.",#
                 :mcd_n_starts => "`n_starts`: Number of random start subsets.",#
                 :mcd_n_csteps => "`n_csteps`: Number of concentration steps from each start before the search keeps the best starts.",#
                 :mcd_n_best => "`n_best`: Number of the best starts that the search iterates until their subsets do not change.",#
                 :tyler_ve => "`ve`: Optional variance estimator of the standard deviations of the covariance. If `nothing`, the scale of the shape matrix is the median of the squared distances in its metric, divided by the median of the ``\\chi^2_p`` distribution. The scale of a shrunk shape is then the sum of the robust variances of the assets.",#
                 :max_cond => "`max_cond`: Bound of the condition number of the scatter, `max_cond > 1`.",#
                 :cn_joint_fit => "`joint_fit`: Rule for a Tyler fit with no fixed centre whose joint location fails at the intensity, a subtype of [`AbstractJointFitRule`](@ref). That fit does not exist or does not converge there. [`ClimbJointFit`](@ref), the default, searches upward for an intensity at which that fit converges. If `nothing`, the fit raises a [`SingularFitError`](@ref) when that fit fails. [`MinimumCovarianceDeterminantShrinkage`](@ref) does not read it.",#
                 :oracle_fixed_fit => "`fixed_fit`: Rule for a fit at a fixed centre whose shape does not exist at the intensity, a subtype of [`AbstractFixedFitRule`](@ref). With [`PenalisedShrinkage`](@ref), the intensity is then at or below the bound of [`line_intensity_bound`](@ref). If `nothing`, the default, the fit raises a [`SingularFitError`](@ref) there. [`TakePilotIntensity`](@ref), the one rule, takes the intensity of the pilot.",#
                 :rob_intensity => "`intensity`: Shrinkage intensity, the weight of the target. A number in `[0, 1]`, or a rule that finds it from the data.",#
                 :tyler_shr_alg => "`form`: Form of the fixed point of the shrunk shape, a subtype of [`AbstractTylerShrinkageAlgorithm`](@ref). It states the scale on which `intensity` is read.",#
                 :mcd_shr => "`shr`: Optional shrinkage of the scatter of each subset, a [`MinimumCovarianceDeterminantShrinkage`](@ref). If `nothing`, the scatter is not shrunk.",#
                 :tyler_shr => "`shr`: Optional shrinkage of the shape, a [`TylerShrinkage`](@ref). If `nothing`, the shape is not shrunk.",#
                 :tyler_share_test => "`share_test`: Test that reads whether a subspace through a fixed centre holds too much weight for the shape, a subtype of [`AbstractSubspaceShareTest`](@ref). [`LineShareTest`](@ref) reads the lines, and [`SubspaceShareTest`](@ref) reads every subspace. If `nothing`, the default, the fit reads the bound of [`tyler_intensity_bound`](@ref) alone. The joint location does not read it.",#
                 :tyler_iters => "`max_iters`: Largest number of iterations of the fixed point of the shape, positive. A fit that does not converge in them returns its last iterate with a warning. With a joint location, a small number can also raise a [`SingularFitError`](@ref) where a larger one finds a fit. A step of a search of the shrinkage intensity whose fit does not converge can fail, which raises the intensity.",#
                 :tyler_n_steps => "`n_steps`: Number of bisection steps of a search of the shrinkage intensity, positive.",#
                 :bisect_n_steps => "`n_steps`: Number of bisection steps of the search, positive.",#
                 :rob_rho_fit => "`rho`: Shrinkage intensity of the fit, the weight of the target.",#
                 :mcd_c => "`c`: Factor of the scatter of the subset.",#
                 :mcd_tgt => "`target`: Target of the shrinkage, a positive definite matrix.",#
                 :mcd_X => "`X`: Data matrix in its own units, `observations × assets`.",#
                 :mcd_Z => "`Z`: Standardised data of the search, in the coordinates that turn the target into the identity matrix when the fit shrinks.",#
                 :mcd_Y => "`Y`: Data of the fit in the coordinates of the search, without the bound on the values of `Z`. It is `Z` itself when no value reaches the bound.",#
                 :mcd_loc => "`loc`: Origin of the coordinates of the search in the units of the data: the fixed centre, or the median of each column.",#
                 :mcd_scl => "`scl`: Matrix that takes the coordinates of the search to the units of the data. An observation `y` of `Y` is `loc + scl' * y` in the units of the data.",#
                 :mcd_smp_tgt => "`target`: Target of the shrinkage in the units of the data, or `nothing`.",#
                 :mcd_smp_intensity => "`intensity`: Shrinkage intensity or its rule, or `nothing`.",#
                 :mcd_centre => "`centre`: Fixed centre of the fit, or `nothing` for a joint location.",#
                 :rob_rho => "`intensity`: Shrinkage intensity of the fit, or `nothing` for a fit with no shrinkage.",#
                 :rob_mu => "`mu`: Robust location vector `assets × 1`.",#
                 :rob_sigma => "`sigma`: Robust covariance matrix `assets × assets`.",#
                 :rob_d2 => "`d2`: Squared robust distance of each observation from `mu` in the metric of `sigma`, `observations × 1`. In a shrunk MCD fit, the distance of an observation of the subset comes from the fit that leaves it out.",#
                 :rob_w => "`w`: Weight of each observation in the estimate of `sigma`, `observations × 1`.",#
                 :rob_outlier => "`outliers`: Outlier flag of each observation, `observations × 1`. An observation is an outlier when its squared distance is above the cut-off of the estimator.",#
                 :rob_hyperplane => "`hyperplane`: Hyperplane of an exact fit, an [`ExactFitHyperplane`](@ref), or `nothing` when `sigma` is not the covariance of an exact fit. [`KeepExactFit`](@ref) sets it.",#
                 :efh_normal => "`normal`: Unit normal of each hyperplane that holds the observations of the exact fit, in the units of the data, `assets × k`. Its columns are orthonormal, and `k` is the dimension of the null space of the covariance.",#
                 :efh_offset => "`offset`: Offset of each hyperplane, `k × 1`. An observation `x` of the exact fit has `transpose(normal) * x == offset`, to the rounding of the fit.")
