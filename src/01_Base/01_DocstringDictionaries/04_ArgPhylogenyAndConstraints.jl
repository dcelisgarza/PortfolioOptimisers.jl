# `arg_dict`: phylogeny and clustering, universe sets, constraints and their
# generation, weight bounds and preselection.
# `01_Tables.jl` declares the table. `unique_key_dict!` refuses a key that another
# entry holds with a different description, in this file or in another one.
unique_key_dict!(arg_dict, :arg_dict,
                 # Phylogeny.
                 :cle => "`cle`: Clusters estimator.",#
                 :clr => "`clr`: Clusters result.",#
                 :ser => "`ser`: The seriation that orders the assets for the bisection, a member of [`AbstractSeriationEstimator`](@ref) or a seriation result of [`AbstractSeriationResult`](@ref). A result is used as it is.",#
                 :ser_res => "`ser`: The seriation result whose order the bisection split, a member of [`AbstractSeriationResult`](@ref).",#
                 :known_group_codes => "`groups`: Codes of the Known Groups, one for each asset, or one for each observation and asset in the shape of `X`. A code of `0` is no group. The codes take the place of the Panel Field that `ce.group` names. `nothing` gives no codes.",#
                 :block_unfitted => "`unfitted`: The [`AbstractUnfittedPairRule`](@ref) that gives the correlation of a pair of a block with no refit.",#
                 :block_min_obs => "`min_obs`: The fewest shared observations for a refit, a [`CountOf`](@ref) of rows or a [`FractionOf`](@ref) of the rows of the sample. A fraction rounds up, unless it states a mode. A pair with fewer makes no inferred link.",#
                 :ser_order => "`order`: The assets in their order, a permutation of the assets.",#
                 :plr => "`plr`: Phylogeny result.",#
                 :nte => "`nte`: Network estimator.",#
                 :cte => "`cte`: Centrality estimator.",#
                 :cte_jmp => "`cte`: Centrality constraint(s). A `CentralityConstraint`, a vector of them, or an already-generated `LinearConstraint`. Resolved by `centrality_constraints` into the `ctr` slot of [`ResolvedJuMPOptimiser`](@ref).",#
                 :cta => "`ct`: Centrality algorithm.",#
                 :ctr => "`ctr`: Centrality constraint result. The `LinearConstraint` the centrality constraints resolve to.",#
                 :ctargs => "`args`: Positional arguments for the centrality function.",#
                 :ctkwargs => "`kwargs`: Keyword arguments for the centrality function.",#
                 :ctov => "`ov`: Polarity override. [`TopologyOnly`](@ref) asks for the centrality over the network's topology alone, so [`centrality_polarity`](@ref) answers `nothing` and [`centrality_graph`](@ref) builds the plain graph. `nothing` leaves the algorithm's declared polarity in force.",#
                 :treeargs => "`args`: Positional arguments for the spanning tree function. Every positional slot of those functions is a weight channel, so [`assert_tree_args`](@ref) refuses a matrix or a vector here. The weights come with the graph.",#
                 :treekwargs => "`kwargs`: Keyword arguments for the spanning tree function. [`assert_tree_args`](@ref) refuses `minimize`, because `minimize = false` inverts the minimisation that defines the tree branch.",#
                 :ntalg => "`graph`: Tree or similarity matrix algorithm. A similarity algorithm selects the network through a PMFG, so it must come from the non-negative family. The type bound refuses [`AngularSimilarity`](@ref) and [`ChordSimilarity`](@ref).",#
                 :ntsep => "`sep`: Separation algorithm. It states how to measure how far apart two assets are in the network, and the budget beyond which two assets count as unrelated.",#
                 :ntn => "`n`: Separation budget in hops. A pair whose shortest path has more than `n.val` edges is unrelated. A [`CountOf`](@ref) states the hops, and the library uses it as it is. A [`FractionOf`](@ref) states the share of the reachable pairs to relate, and [`resolve_separation`](@ref) turns it into a count of hops. A plain number is read through [`count_or_fraction`](@ref). An [`AbstractHopCountAlgorithm`](@ref) or a `Function` is a rule. [`resolve_separation`](@ref) calls it as `n(nte, X, g; dims = dims, kwargs...)`, where `g` is the structure that the consumer built, and the rule must return an `Integer`.",#
                 :sepdmax => "`max_d`: Separation budget, in the units of the separation. `nothing` means the observed diameter of the structure. A [`FractionOf`](@ref) states the share of the reachable pairs to relate, and [`resolve_separation`](@ref) turns it into a radius. A plain number is a radius, not a fraction. An [`AbstractPathLengthAlgorithm`](@ref) or a `Function` is a rule. [`resolve_separation`](@ref) calls it as `dmax(nte, X, g; dims = dims, kwargs...)`, where `g` is the structure that the consumer built, and the rule must return a `Number`.",#
                 :clres => "`res`: Clustering result.",#
                 :S => "`S`: Similarity matrix.",#
                 :D => "`D`: Distance matrix.",#
                 :ck => "`k`: Selected number of clusters.",#
                 :vsalg => "`measure`: Vector-to-scalar measure that the score applies at each candidate count.",#
                 :max_k => "`max_k`: Largest number of clusters that the selection considers. An `Integer` is the ceiling, and a rule of the number of assets `N` returns it. The selection lowers either one to `N` when it is larger. The default rule, [`SquareRootClusterCeiling`](@ref), gives `floor(Int, sqrt(N))`.",#
                 :sodcentre => "`central`: If `true`, each second-order difference names the centre count of its three counts. If `false`, it names the smallest of the three counts.",#
                 :kalg => "`k`: Algorithm that selects the number of clusters, or an `Integer` that states it.",#
                 :clalg => "`alg`: Clustering algorithm.",#
                 :onc => "`onc`: Estimator of the optimal number of clusters.",#
                 :phX_Xv => "`X`: Phylogeny matrix or vector.",#
                 :clP => "`P`: Pseudo-distance matrix that the clustering used, or `nothing` when the clustering used `D`. A [`NetworkClustersEstimator`](@ref) makes it from the structure of the network, see [`clusterise`](@ref).",#
                 :pler => "`pl`: Network estimator, phylogeny result, clustering estimator, or clustering result.",#
                 :plsrc => "`pl`: Network estimator or clustering estimator. The field refuses a precomputed `PhylogenyResult` or `Clusters`. It states how to build the phylogeny for the universe of each call, and a precomputed structure holds one fixed universe. To use a precomputed structure, pass the constraint result instead.",#
                 ## Separation and separation decay
                 :sdecay => "`decay`: Separation decay algorithm, the rule by which the score falls off as two assets get further apart, or `nothing` for a flat score of one. Distinct from the exponentially weighted moment estimators' `decay`, which is a smoothing constant over observations.",#
                 :sdrate => "`rate`: Rate of the exponential fall-off, `exp(-rate * d)`. A larger rate makes the score fall faster. The retention form `ratio^d` is the same function at `rate = -log(ratio)`.",#
                 :sdpower => "`power`: Exponent of the reciprocal fall-off, `inv((1 + d)^power)`. A larger power makes the score fall faster.",#
                 ## Walk Profile
                 :walk_ng => "`ng`: The Exogenous Graphs that the walk reads: `nothing` for the only graph of the returns data, one name, a [`GraphUnion`](@ref), or a vector whose entries are a name or a [`GraphUnion`](@ref). Each entry gives its own Panel Fields, and a union names them by its `name`.",#
                 :walk_sep => "`sep`: The hop budget of the walk, a [`HopCount`](@ref). A walk of `h` hops counts for `h` in `1:n`. A [`FractionOf`](@ref) or a rule resolves over the graph in force, through [`resolve_separation`](@ref). A [`PathLength`](@ref) has no meaning for a walk, so the field refuses it at dispatch.",#
                 :walk_decay => "`decay`: The weight `w(h)` of a walk of `h` hops, a separation decay algorithm of [`separation_decay`](@ref) at the separation `h` and the budget `n`, or `nothing` for a weight of one at each hop.",#
                 :walk_dir => "`dir`: The direction of the walk, a member of [`AbstractEdgeDirection`](@ref): along the out-edges, along the in-edges, or both as two Panel Fields.",#
                 :walk_nrm => "`nrm`: The normalisation of the edge weights before the walk, a member of [`AbstractEdgeNormalisation`](@ref), or `nothing` to walk the stored weights.",#
                 :walk_wgt => "`wgt`: The rule that reads the edge weights, a member of [`AbstractEdgeWeightRule`](@ref), or `nothing` to read the stored weights.",#
                 :walk_self => "`self`: Whether the profile of an asset holds the asset itself at the weight `w(0)`.",#
                 :walk_prefix => "`prefix`: The first part of the name of each Panel Field, or `nothing` for `\"walk\"`. Each field is `\"<prefix>_<dir>_<graph>\"`.",#
                 ## Exogenous Network
                 :xnet_ng => "`ng`: The Exogenous Graph that the network reads: `nothing` for the only graph of the returns data, one name, or a [`GraphUnion`](@ref).",#
                 :xnet_dir => "`dir`: The direction along which the network reads the edges, a member of [`AbstractEdgeDirection`](@ref). A consumer refuses a direction that has no meaning for it.",#
                 :xnet_scope => "`scope`: The nodes that the network holds, a member of [`AbstractNetworkScope`](@ref): [`AllNodes`](@ref) for every node of the graph, or [`AssetNodes`](@ref) for the assets of the fit.",#
                 :xnet_nrm => "`nrm`: The normalisation of the edge weights before their lengths, a member of [`AbstractEdgeNormalisation`](@ref), or `nothing` for the stored weights.",#
                 :xnet_len => "`len`: The length of an edge from its weight, a member of [`AbstractEdgeLength`](@ref), or `nothing` when the stored weights are lengths.",#
                 :xnet_strict => "`strict`: Whether an asset that is not a node of the graph in force raises an error. With `false`, one warning names the assets and the graph, and each is an isolated vertex that stays investable.",#
                 ## Graph Union
                 :gu_gs => "`gs`: The parts of the union, each an [`ExogenousGraph`](@ref) or an [`ExogenousGraphSeries`](@ref).",#
                 :gu_ng => "`ng`: The names of the Exogenous Graphs of the returns data that the union sums, one part for each name.",#
                 :gu_w => "`w`: The weight of each part, or `nothing` for a weight of one each, a plain sum. A part with the weight `0` is skipped. The union does not normalise the weights, because a raw edge weight is data.",#
                 :gu_nrm => "`nrm`: The normalisation of each part before the sum, a member of [`AbstractEdgeNormalisation`](@ref) along the direction of the consumer, or `nothing` to sum the stored weights.",#
                 :gu_dir => "`dir`: The single direction along which `nrm` normalises each part: [`OutEdges`](@ref) for a column sum of `At`, or [`InEdges`](@ref) for a row sum.",#
                 :degree_dir => "`dir`: The edges that the degree counts, a member of [`AbstractEdgeDirection`](@ref): [`AnyEdges`](@ref) for the total degree, [`InEdges`](@ref) for the in-degree, or [`OutEdges`](@ref) for the out-degree.",#
                 :gu_unknown => "`unknown`: The rule for a part with no graph in force, a member of [`AbstractUnknownEntryRule`](@ref). [`EntrywiseUnknown`](@ref) makes the union unknown, and [`ZeroUnknown`](@ref) reads the part as an empty graph.",#
                 :gu_name => "`name`: The name of the union in the Panel Fields and the messages of a consumer, or `nothing` for `join(ng, \"+\")`.",#
                 ## Dependency Exposure
                 :dexp_ng => "`ng`: The Exogenous Graph that the exposure reads: `nothing` for the only graph of the returns data, one name, or a [`GraphUnion`](@ref), built along each part of `dir`. A method that takes an explicit graph needs `nothing`.",#
                 :dexp_reach => "`reach`: The reach of each held asset over the graph, a member of [`AbstractDependencyReach`](@ref): [`ShortestHops`](@ref) for the shortest path, or [`WalkShares`](@ref) for the shares of the walks.",#
                 :dexp_dir => "`dir`: The direction of the reach, a member of [`AbstractEdgeDirection`](@ref): [`OutEdges`](@ref) for the nodes that an asset depends on, [`InEdges`](@ref) for the nodes that depend on the asset, [`BothEdges`](@ref) for the two directed reaches apart, or [`AnyEdges`](@ref) for the undirected reach.",#
                 :dexp_src => "`src`: The weights that the exposure reads from a prediction, a member of [`AbstractPreviousWeightsSource`](@ref) through [`exposure_weights`](@ref): [`TargetWeights`](@ref) for one row for each fold, or [`DriftedWeights`](@ref) for one row for each observation. A method on bare weights reads the weights as given.",#
                 :dexp_nodes => "`nodes`: The names of the nodes that the Result reports, or `nothing` for every node of the graphs in force, in the order of their first use. A path can go through a node that is not reported.",#
                 :dexp_strict => "`strict`: Whether a held asset that is not a node of its graph, or a row before the first key of a series, raises an error. With `false`, each gives one warning: the weight of the asset goes in the row `(none)`, and the row is `NaN`.",#
                 :dexp_sep => "`sep`: The hop budget of the reach, a [`HopCount`](@ref). A node at `h` hops counts for `h` in `1:n`. A [`FractionOf`](@ref) resolves over the hops of the pairs of a held asset and a node that the direction reaches, through [`resolve_separation`](@ref). A rule has no returns to read, so the constructor refuses it, and a [`PathLength`](@ref) fails at dispatch.",#
                 :dexp_decay => "`decay`: The weight `f(h)` of a node at `h` hops, a separation decay algorithm of [`separation_decay`](@ref) at the separation `h` and the budget `n`, or `nothing` for a weight of one, the indicator of the reach.",#
                 :dexp_res_nodes => "`nodes`: Names of the reported nodes (nodes × 1), with the row `(none)` last when a held asset is not a node of its graph.",#
                 :dexp_res_nx => "`nx`: Asset names of the columns of `W` and of each reach (assets × 1), the union of the names of the rows in the order of their first use.",#
                 :dexp_res_rows => "`rows`: Label of each row of weights (rows × 1): the timestamp or the position of its observation, or the key of a path of a population.",#
                 :dexp_res_W => "`W`: Weights of each row (rows × assets). A failed fold gives a row of `NaN`.",#
                 :dexp_res_L => "`L`: Long part of the exposure (rows × nodes × 3), from the positive weights: the `weight`, `direct` and `indirect` parts, in that order. A row with no graph in force, or with no weights, is `NaN`.",#
                 :dexp_res_S => "`S`: Short part of the exposure, from the negative weights, in the layout of `L`.",#
                 :dexp_res_R0 => "`R0`: The node of each asset in each distinct snapshot (nodes × assets each). The row `(none)` holds a one for each asset that is not a node.",#
                 :dexp_res_Rd => "`Rd`: The part of the reach at one hop in each distinct snapshot (nodes × assets each).",#
                 :dexp_res_Ri => "`Ri`: The part of the reach at two hops or more in each distinct snapshot (nodes × assets each).",#
                 :dexp_res_ridx => "`ridx`: Position in `R0`, `Rd` and `Ri` of the snapshot of each row (rows × 1), or `0` for a row with no single snapshot: no graph in force, or the mean of the rows of a path.",#
                 ## DBHT
                 :dbhtpower => "`power`: The exponent of each distance in the similarity transformation.",#
                 :dbhtcoef => "`coef`: The scale factor of the distance term in the similarity transformation.",#
                 :sim => "`sim`: Similarity matrix algorithm that maps the distance matrix to the weights of the PMFG. The PMFG cannot take a negative weight, so the field takes the non-negative family alone, and the constructor refuses [`AngularSimilarity`](@ref) and [`ChordSimilarity`](@ref).",#
                 :root => "`root`: The rule that makes one root of the clique hierarchy when the planar graph gives more than one root candidate, a member of [`AbstractDBHTRootMethod`](@ref).",#
                 :branchorder => "`branchorder`: The rule that flips the merges of the dendrogram to order its leaves, a member of [`AbstractBranchOrder`](@ref), [`OptimalLeafOrder`](@ref) by default. `nothing` skips the flip step and gives the tree order, see [`order_branches!`](@ref).",#
                 :x_src_graph => "`x_src`: The source of the returns that the clustering, phylogeny or centrality estimator reads, `nothing` or an [`AbstractReturnsSource`](@ref). `nothing` and [`DataSource`](@ref) read the asset returns `rd.X`, and `nothing` reads the `X` of the Prior Result when the call gives no returns data. [`ExcessSource`](@ref) reads the returns in excess of the benchmark, `rd.X - rd.B`, the Excess Frame. [`PriorSource`](@ref) reads the `X` of the Prior Result, in the frame that the prior fitted in. Under a factor prior that `X` is a reconstruction of the rank of the factors, and a scenario window cuts its rows. A stated source that the call cannot give, `DataSource()` or `ExcessSource()` with no returns data, or `PriorSource()` on returns data with no Prior Result, gives a warning, and the estimator reads the matrix that the call gives. A call on a bare matrix reads that matrix under every source. An estimator inside another graph estimator keeps `nothing`, and the outer estimator states the source.",#
                 # Universe sets and the values an estimator maps onto assets.
                 :sets => "`sets`: Sets used to map estimator values to assets.",#
                 :val => "`val`: Default value to use for the estimator. If `nothing`, the estimator provides the default value.",#
                 :ekey => "`key`: Key of the universe in `sets.dict` that names resolve against. If `nothing`, the caller reads the key from `sets.xkey`, or from the key of another declared axis when the caller is written against that axis.",#
                 :bl_axis => "`axis`: The field of `sets` that names the declared axis that the views resolve against: `:xkey` for the asset axis, `:tfkey` for the time-series factor axis, `:cfkey` for the cross-sectional factor axis. The function reads the key from `sets`, and only when `sets` is not `nothing`.",#
                 :sets_f => "`sets`: Universe sets. This estimator reads the **time-series factor** axis, `sets.dict[sets.tfkey]`. The views are written in the names of this axis, and the axis must name the columns of `F` in order. [`UniverseSets`](@ref) also needs the asset axis, and a view slices that axis. The factor entries come back from [`port_opt_view`](@ref) with no change.",#
                 :sets_frb => "`sets`: Universe sets. A **factor** axis is what this algorithm reads — [`factor_axis_key`](@ref) picks `sets.tfkey` or `sets.cfkey` off `re`, so the axis follows the loadings family rather than the caller. It is the universe the risk budget is written in, and it must name the columns of `rr.L` in order — the budget is over the factor weights `w1`, one per column of the loadings the risk decomposition uses. It is only read when `rkb` is a [`RiskBudgetEstimator`](@ref); a [`RiskBudget`](@ref) result carries its own vector and resolves no names. The asset axis is required by [`UniverseSets`](@ref) and is what a view slices — the factor entries come back from [`port_opt_view`](@ref) untouched.",#
                 :off_factor => "`off_factor`: Rule of the off-factor weights, the weights on the directions that the loadings do not span, an [`AbstractOffFactorAlgorithm`](@ref). [`FreeOffFactor`](@ref) lets the solve set them, and [`HedgedOffFactor`](@ref) fixes them at the minimum-variance hedge of the factor exposures. With `nothing` the model has none, and the asset weights stay in the column space of the loadings.",#
                 :datatype => "`datatype`: Data type of the result when `val` is `nothing`.",#
                 :strict => "`strict`: Whether to throw an error if `sets` does not contain the desired value in `sets.dict[key]`.",#
                 :ledger => "`ledger`: The Departure Ledger of the entry of the fit, or `nothing` when no caller collects the drops.",#
                 # Constraints
                 :A => "`A`: Linear constraint coefficient matrix.",#
                 :B => "`B`: Linear constraint response vector.",#
                 :eq => "`eq`: Optional equality constraints.",#
                 :ineq => "`ineq`: Optional inequality constraints.",#
                 # Constraint generation.
                 :dval => "`dval`: Default value of each entry that `val` does not name.",#
                 :dict => "`dict`: Dictionary mapping group identifiers to member labels.",#
                 :vars => "`vars`: Variable names in the parsed constraint expression.",#
                 :coef_c => "`coef`: Coefficients corresponding to the constraint variables.",#
                 :op => "`op`: Comparison operator (`==`, `<=`, or `>=`).",#
                 :rhs => "`rhs`: Right-hand side value of the constraint.",#
                 :rhs_rho => "`rhs`: Right-hand side of the constraint. A view over a single asset pair carries one value. A view over a pair of groups carries one value per spanned pair, in the order of `ij`.",#
                 :eqn => "`eqn`: Formatted string representation of the constraint equation.",#
                 :ij => "`ij`: One asset index pair for each term of a correlation or covariance view. A term over a pair of groups holds a pair of index vectors.",#
                 # Cluster node.
                 :id_node => "`id`: The identifier of the node.",#
                 :left_node => "`left`: The left child, or `nothing` for a leaf.",#
                 :right_node => "`right`: The right child, or `nothing` for a leaf.",#
                 :height_node => "`height`: The height of the node in the dendrogram.",#
                 :level_node => "`level`: The number of leaves in the subtree below the node, `1` for a leaf. It is the fourth column of a linkage matrix, and [`pre_order`](@ref) sizes its traversal stack from it.",#
                 # Default weight bounds.
                 :dlb => "`dlb`: Lower bound of an asset that a dictionary or a pair in `lb` does not name. `nothing` resolves to `zero(datatype)`.",#
                 :dub => "`dub`: Upper bound of an asset that a dictionary or a pair in `ub` does not name. `nothing` resolves to `one(datatype)`.",#
                 # Weight bounds.
                 :wb => "`wb`: Weight bounds.",#
                 # Score weight bounds.
                 :swb_score => "`score`: The risk measure or the Asset Scorer that gives the score of each asset on the returns of the fit, through [`asset_scores`](@ref).",#
                 :swb_val => "`val`: The multiple of the score that bounds the magnitude of each weight. A number is one multiple for every asset, and a vector holds one multiple per asset. A pair, a dictionary, a vector of pairs or an algorithmic rule names the multiples by asset or by group, and [`estimator_to_val`](@ref) resolves them against `sets`.",#
                 :swb_wb => "`wb`: The static weight bounds that the score bound tightens. `nothing` states no static bound.",#
                 :swb_symmetric => "`symmetric`: If `true`, the score bounds both sides of the weight, `-c <= w <= c`. If `false`, it bounds the upper side alone, `w <= c`.",#
                 :swb_nonfinite => "`nonfinite`: The bound `c` of an asset whose score is not finite. `0` admits no position in the asset. `nothing` states no bound from the score, so only `wb` bounds the asset.",#
                 # Constraint generation.
                 :rkb_val => "`val`: Vector of non-negative risk budgets, one for each entry of the axis that the budget is written against. The estimator method of [`risk_budget_constraints`](@ref) normalises the budget to sum to one. A budget built by hand keeps its own sum. The model reads the budget inside a logarithmic barrier, so only the relative entries change the solution.",#
                 :rkbe_val => "`val`: Map from names to risk budget values. A name can be an asset or a group, and a group gives its value to every asset in the group. A scalar resolves to `RiskBudget(1.0)` for every value of the scalar, so only a one-entry axis can use it. Write the uniform budget as `nothing`.",#
                 :us_xkey => "`xkey`: Key in `dict` identifying the primary asset list. Required, and the axis a view slices.",#
                 :us_uxkey => "`uxkey`: Key prefix for unique-entry asset group variants in `dict`. The order of such a group is free, and it is the order of the rows of [`asset_sets_matrix`](@ref).",#
                 :us_tfkey => "`tfkey`: Key in `dict` of the time-series factor list, the columns of `rd.F`, against which a time-series regression fits one loading vector per asset. Optional. A consumer that needs it and does not find it throws when it reads the axis.",#
                 :us_utfkey => "`utfkey`: Key prefix for unique-entry time-series factor group variants in `dict`. The constructor checks it, and a view never recomputes it.",#
                 :us_cfkey => "`cfkey`: Key in `dict` of the cross-sectional factor list, the exposures against which a cross-sectional regression fits one loading vector per observation. Optional, and the constructor checks it as it checks `tfkey`. It never checks the two axes against each other, so a problem can declare one, both or neither.",#
                 :us_ucfkey => "`ucfkey`: Key prefix for unique-entry cross-sectional factor group variants in `dict`. The constructor checks it, and a view never recomputes it.",#
                 :us_nikey => "`nikey`: Key in `dict` of the Non-Investable Axis, the names that the Investable Mask left out. Optional. The entry of a fit writes it, and a view drops it, so a `UniverseSets` that carries one was reduced by one entry of a fit for one problem. It names assets and has no prefixed partition, because its entries are unique by construction and a plain group already reaches it.",#
                 :p_phylo => "`pen`: Non-negative penalty factor on the trace of the semidefinite matrix variable. The model reads it only when the objective does not minimise a variance on the same weights. Such a variance is itself a trace against that variable, so it holds the variable down, and the model adds no second term. The penalty holds the matrix variable down to the outer product of the weights, which the relatedness rows need to bind the weights. The penalty term is also at least ``p \\lVert \\boldsymbol{w} \\rVert_2^2 / k``, so it spreads the weights, and a large `pen` can leave both assets of a related pair in the portfolio. The relatedness rows hold on the matrix variable for every `pen`.",#
                 :A_phylo => "`A`: Symmetric relatedness matrix with a zero diagonal. A network source gives the range connection matrix, and a clustering source gives the adjacency label matrix. The constructor stores it as given.",#
                 :A_iphylo => "`A`: Row set of the relatedness matrix. The constructor stores `unique(A + I; dims = 1)`, not the matrix passed in. The identity puts each asset in its own row, and `unique` drops the repeated rows. One row survives per distinct neighbourhood or cluster, so the stored matrix usually has fewer rows than columns.",#
                 :B_phylo => "`B`: Right-hand side of `A * z <= B`, where `z` is the held binary. Each entry is the largest number of assets that the portfolio can hold out of one row of `A`. A scalar applies to every row. A vector states one bound per row, so its length must match the row count of the stored `A`, not the number of assets. An `Integer` or a [`CountOf`](@ref) is the number itself, and a number above the sum of a row does not bind. A [`FractionOf`](@ref) is a fraction of the sum of each row, the number of its related assets with the asset itself, rounded down by default to at least one asset, and it resolves when the matrix is fitted. A plain number is read through [`cardinality_cap`](@ref). An estimator has no rows yet. It checks a vector only against the largest number of clusters that a clustering source can return.",#
                 :B_iphylo => "`B`: Right-hand side of `A * z <= B`, where `z` is the held binary. Each entry is the largest number of assets that the portfolio can hold out of one row of `A`. A scalar applies to every row. A vector states one bound per row, so its length must match the row count of the stored `A`, not the number of assets. The constructor resolves a [`CountOf`](@ref) to its number. It resolves a [`FractionOf`](@ref) to a fraction of the sum of each row, rounded down by default to at least one asset, so the field holds integers alone.",#
                 :cc_A => "`A`: Centrality estimator. Its centrality vector gives the coefficients of the generated row.",#
                 :cc_B => "`B`: Right-hand side of the constraint. A number is the threshold itself. An [`AbstractVectorToScalarMeasure`](@ref) derives the threshold from the centrality vector that `A` gives, so the threshold moves with the graph. The measure reads that vector, never the row after `comp` flips its sign, so `MinimumValue()` gives the smallest entry under `<=` and under `>=` alike.",#
                 :cc_comp => "`comp`: Comparison operator for the centrality constraint. `==` builds an equality row, every other operator an inequality row.",#
                 :lce_val => "`val`: Constraint equation(s) to parse.",#
                 :ece_lce => "`lce`: Wrapped linear constraint estimator, precomputed linear constraint, or vector of either, written in the names of the basis of the space. It takes every shape that `lcse` takes except this wrapper, so every such shape can take a re-basis.",#
                 :ece_space => "`space`: Basis in which the wrapped constraint is written. It has no default. A constraint over the assets needs no space, so use a bare `LinearConstraintEstimator` for it.",#
                 :dsp_reach => "`reach`: The reach of each asset over the graph, a member of [`AbstractDependencyReach`](@ref): [`ShortestHops`](@ref) for the shortest path, or [`WalkShares`](@ref) for the shares of the walks.",#
                 :dsp_ng => "`ng`: The Exogenous Graph of the basis: `nothing` for the only graph of the returns data, one name, or a [`GraphUnion`](@ref), built along each part of `dir`.",#
                 :cb_M => "`M`: The change of basis (assets × names of the basis).",#
                 :cb_nx => "`nx`: Names of the columns of `M` (names of the basis × 1).",#
                 :cb_axis => "`axis`: Word for one name of the basis, which a message quotes, such as `\"node\"`.",#
                 :cb_key => "`key`: Source of the names of the basis, which a message quotes, such as the name of a graph.",#
                 :fs_re => "`re`: Source of the loadings through which the rows are re-based, or `nothing` to read the `rr` of the prior. A precomputed `Regression` states the basis. An estimator fits the basis to the returns, so a factor mandate also works on a prior with no factor block. The precedence is the one of `resolve_factor_regression`. At `x_src = nothing`, a precomputed result comes first, then the `rr` of the prior, then a refit.",#
                 :asets_val => "`group`: Group name key for asset set membership matrix extraction.",#
                 :thr_val => "`val`: Minimum-holding thresholds, as a map from asset or group names to values, a scalar, a vector or an algorithmic rule.",#
                 :thr_res_val => "`val`: Minimum-holding thresholds of the portfolio weights, as one scalar for every asset or one value for each asset. A position is zero, or it is at least its threshold. The threshold bounds the held weight and not the trade, so no reference portfolio enters it.",#
                 :lu_val => "`val`: Lot unit of each asset, the number of shares in one lot, as a map from asset or group names to values, a scalar, a vector or an algorithmic rule.",#
                 :lu_res_val => "`val`: Lot unit of each asset, as one scalar for every asset or one value for each asset. A share count of an asset is a non-negative integer multiple of its lot unit. A lot unit below one buys fractional shares, and a lot unit above one buys board lots.",#
                 :lu_dval => "`dval`: Lot unit of each asset that `val` does not name. `nothing` gives `one(datatype)`, one whole share.",#
                 :asets_on => "`on`: Asset or group names of `sets.dict` whose assets give the rows of the matrix, or `nothing` for every asset. A group of the key that holds none of these assets gives no row.",#
                 :cnl_t => "`t`: Threshold of a large position. A position over `t` counts towards the sum limit `s`. The UCITS value is `0.05`.",#
                 :cnl_c => "`c`: Cap on each position. The UCITS value is `0.10`. It is a cap on the issuer when `smtx` groups the assets by issuer.",#
                 :cnl_s => "`s`: Limit of the sum of the positions over `t`. The UCITS value is `0.40`.",#
                 :cnl_set => "`smtx`: The positions that the rule reads. `nothing` makes each asset its own position. An `AssetSetsMatrixEstimator` or a membership matrix makes each row of the matrix one position, such as one issuer, so two share classes of one issuer are one position.",#
                 :cnl_res_set => "`smtx`: Membership matrix whose rows are the positions that the rule reads, or `nothing` to make each asset its own position.",#
                 :cnl_pos => "`pos`: Reading of a position with a short side: `GrossPosition()`, `NetPosition()`, `LongPosition()` or `ShortPosition()`. On a long-only book the first three readings are the weights, and the short reading is zero.",#
                 :pce_lce => "`lce`: Wrapped linear constraint. It takes every shape that `lcse` takes except this wrapper: a [`LinearConstraintEstimator`](@ref), a precomputed [`LinearConstraint`](@ref), an [`ExposureConstraintEstimator`](@ref), or a vector that can mix them.",#
                 :pce_pos => "`pos`: Reading of the weights that the rows apply to: `GrossPosition()`, `LongPosition()`, `ShortPosition()` or `NetPosition()`.",#
                 :pcr_lc => "`lc`: Linear constraint over the assets. Its rows apply to the reading of the weights, and not to the weights.",#
                 :cnl_alg => "`formulation`: Form of the rule: `ExactConcentration()`, the mixed-integer rule itself, or `SumLargestConcentration()`, a linear form that is stricter than the rule.",#
                 :cnm_x => "`position`: The position of each row of the rule, as `pos` and `set` read the weights.",#
                 :cnm_cap => "`cap`: The cap margin of each position, `x - c`. A margin `<= 0` passes.",#
                 :cnm_total => "`total`: The sum margin, the sum of the positions over `t` minus `s`. A margin `<= 0` passes.",#
                 # Preselection. `20_AssetSelection.jl` pairs two redundancy
                 # algorithms over one correlation matrix, and two selection
                 # rules over one taken set, so each of the five descriptions
                 # below is shared by two fields of that file.
                 :pre_ce_corr => "`ce`: The covariance estimator that gives the correlation matrix.",#
                 :pre_t_corr => "`t`: The correlation at or above which two assets are redundant.",#
                 :pre_absolute => "`absolute`: If `true`, the algorithm compares the absolute value of the correlation with `t`.",#
                 :pre_action => "`action`: `:keep` keeps the assets that the rule takes, and `:drop` keeps all the other assets.",#
                 :pre_measure => "`measure`: The measure that collapses the finite entries of each column of the correlation matrix into the fallback drop score. The correlation with a constant column is not defined, and the measure skips it. The algorithm ignores `measure` when the selector has a `score`.")
