# `math_dict`: entropy pooling, phylogeny, centrality, clusters, preselection and the compact
# covariance set.
# `01_Tables.jl` declares the table. `unique_key_dict!` refuses a key that another
# entry holds with a different description, in this file or in another one.
unique_key_dict!(math_dict, :math_dict,
                 # Entropy pooling tail views.
                 :cvar_stat => "``\\mathrm{CVaR}_{\\alpha}(X)``: Conditional value at risk of the loss series ``\\boldsymbol{x}`` at level ``\\alpha``.",#
                 :cvar_target => "``\\bar{c}``: Target conditional value at risk of the view.",#
                 :evar_stat => "``\\mathrm{EVaR}_{\\alpha}(X)``: Entropic value at risk of the loss series ``\\boldsymbol{x}`` at level ``\\alpha``.",#
                 :evar_target => "``\\bar{e}``: Target entropic value at risk of the view.",#
                 :ep_tail_nu => "``\\boldsymbol{\\nu}``: ``T \\times 1`` vector of weights that attains the risk measure, the variable of its dual representation.",#
                 # Entropy pooling.
                 :ep_prior_probs => "``\\boldsymbol{q}``: ``T \\times 1`` prior probabilities of the observations, summing to one.",#
                 :ep_post_probs => "``\\boldsymbol{p}``: ``T \\times 1`` posterior probabilities of the observations, summing to one. They are the unknown of the entropy pooling problem.",#
                 :ep_mu_prior_i => "``\\mu_{i}``: Prior mean of asset ``i``. It is a constant of the view, and a fixing row of [`fix_mu!`](@ref) holds the posterior mean at it.",#
                 :ep_sigma2_prior_i => "``\\sigma_{i}^{2}``: Prior variance of asset ``i``. It is a constant of the view, and a fixing row of [`fix_sigma!`](@ref) holds the posterior variance at it.",#
                 :ep_delta_i => "``\\delta_{i}``: Residual block variance of asset ``i``, which the prior covariance has and the scenarios do not, from [`scenario_residual_variances`](@ref). It is the idiosyncratic variance of a time-series factor prior with a residual block, and zero for any other prior. [`scenario_factory`](@ref) keeps it in the posterior.",#
                 :ep_sc1 => "``s_{c1}``: Constraint scale of the entropy pooling optimiser. It multiplies both sides of a row, so a positive value leaves the feasible set unchanged.",#
                 :ep_sc2 => "``s_{c2}``: Slack penalty of the fixed equality rows. It is the weight of the norm of the slack in the objective, so a larger value makes the slack smaller.",#
                 :ep_so => "``s_{o}``: Objective scale of the entropy pooling optimiser. It multiplies the objective, so a positive value leaves the argument of the optimum unchanged.",#
                 # The rows of a phylogeny, and the factor weights they can act on.
                 :A_iplg => "``\\mathbf{A}``: Row set of an [`IntegerPhylogeny`](@ref), one row for each distinct neighbourhood or cluster, with one column for each position that the MIP space gates.",#
                 :B_iplg => "``\\boldsymbol{B}``: Largest number of held positions in each row of ``\\mathbf{A}``. A scalar applies to every row.",#
                 :i_plg => "``i``: Position of the entry in `plgs`, or `1` for a single entry.",#
                 :B_loadings => "``\\mathbf{B}``: Loading matrix, of size ``N \\times N_{f}``.",#
                 :w_1_factor => "``\\boldsymbol{w}_1``: Factor weights of [`FactorRiskContribution`](@ref), one entry for each of the ``N_f`` factors. The asset weights are ``\\mathbf{B}_1 \\boldsymbol{w}_1``, with ``\\mathbf{B}_1`` the pseudoinverse of ``\\mathbf{B}^\\intercal``, plus an off-factor block when `off_factor` is not `nothing`.",#
                 :w_2_off_factor => "``\\boldsymbol{w}_2``: Off-factor weights, one entry for each direction of the null space of ``\\mathbf{B}^\\intercal``. There are ``N - N_f`` of them when ``\\mathbf{B}`` has full column rank.",#
                 :lu_factor => "``\\boldsymbol{\\ell}_{f}``, ``\\boldsymbol{u}_{f}``: Factor weight bounds, the lower and the upper, one entry for each factor. [`factor_weight_bounds`](@ref) derives them from the asset weight bounds.",#
                 # Separation decay. The four members of
                 # `AbstractSeparationDecayAlgorithm` each state a closed form over the
                 # same separation, so `01_Base_Phylogeny.jl` shares this symbol
                 # between four Units.
                 :d_sep => "``d``: Separation between two assets.",#
                 # The proximity matrix of a separation. `LinearDecay` reads the budget,
                 # and `Proximity` and `phylogeny_features` in
                 # `10_Prior/09_AssetPanelEstimators.jl` state the matrix over the four
                 # symbols below.
                 :dmax_sep => "``d_{\\mathrm{max}}``: Separation budget in scope.",#
                 :D_sep => "``\\mathbf{D}``: Separation matrix, of size ``N \\times N``. Entry ``D_{i,\\,k}`` is the separation of assets ``i`` and ``k`` in the structure, ``D_{i,\\,i} = 0``, and ``D_{i,\\,k} = +\\infty`` when no path joins the two assets.",#
                 :f_sep_decay => "``f``: Separation decay, the score that [`separation_decay`](@ref) gives a separation under the decay algorithm in scope.",#
                 :Mt_walk => "``\\tilde{\\mathbf{M}}``: Adjacency of the walk after the edge weight rule and the normalisation of the producer, with the start of each step in its columns.",#
                 :Z_prox => "``\\mathbf{Z}``: Proximity matrix, of size ``N \\times N``. Entry ``Z_{i,\\,k}`` scores how close asset ``k`` is to asset ``i``, and a larger entry means a closer pair.",#
                 # Network centrality. The eight members of
                 # `AbstractCentralityAlgorithm` each state a closed form over the
                 # same network, so `01_Centrality.jl` shares these symbols between
                 # eight Units.
                 :A_network => "``\\mathbf{A}``: Adjacency matrix of the network. It is binary on the unweighted route, and carries the edge weights of its own branch where the algorithm declares a polarity.",#
                 :n_network => "``n``: Number of assets, which is the number of vertices of the network.",#
                 :lambda_max_network => "``\\lambda_{\\mathrm{max}}``: Largest eigenvalue of ``\\mathbf{A}``.",#
                 :ell_ij_path => "``\\ell_{i,\\,j}``: Length of a shortest path between assets ``i`` and ``j``. It counts the edges on an unweighted network, and sums the edge weights on a weighted one.",#
                 :sigma_st_paths => "``\\sigma_{s,\\,t}``: Number of shortest paths between assets ``s`` and ``t``.",#
                 :sigma_st_i_paths => "``\\sigma_{s,\\,t}(i)``: Number of the shortest paths between assets ``s`` and ``t`` that pass through asset ``i``.",#
                 # Optimal number of clusters. The two members of
                 # `AbstractOptimalNumberClustersAlgorithm` each maximise a score over
                 # the same candidate counts, so `02_Clusters.jl` shares this symbol
                 # between two Units.
                 :c_star_clusters => "``c^{\\star}``: Selected number of clusters.",#
                 # Preselection. `20_AssetSelection.jl` states the admitted set of every
                 # selection rule and of every redundancy algorithm, so the five
                 # symbols below are each shared by two or more Units of that file.
                 :s_i_score => "``s_{i}``: The score of asset ``i``. It is the value of the risk measure on the return series of asset ``i`` alone.",#
                 :K_keep_set => "``\\mathcal{K}``: The set of the assets that a selector keeps.",#
                 :k_tail_count => "``k``: The number of assets that a rule takes from one end of the order of the scores.",#
                 :N_F_finite_count => "``N_{\\mathcal{F}}``: The number of assets with a finite score. A `NaN` or an infinite score does not count.",#
                 :t_corr_threshold => "``t``: The correlation at or above which two assets are redundant.",#
                 # The online step of the prior family. `12_PriorPartialFit_a.jl` states the
                 # result of `prior(pe)` with no data as the batch prior of the rows that
                 # `pe` folded.
                 :P_batch_prior => "``\\mathcal{P}(\\cdot)``: Batch prior, the result that the estimator's batch verb gives on the matrices in the parentheses.",#
                 :P_fold_prior => "``\\mathcal{P}_T``: Folded prior, the result that the estimator's batch verb gives with no data after the estimator folds the observations ``\\boldsymbol{x}_1, \\ldots, \\boldsymbol{x}_T`` in order, one at a time or in blocks of any size.",#
                 # The cross-sectional factor prior. Each symbol below is stated by two or
                 # more Units of `10_Prior/10_Base_CrossSectionalFactorPrior.jl`.
                 :a_ti_pnl => "``a_{ti}``: Panel activity of asset ``i`` at observation ``t``, ``1`` when the active mask of the Asset Panel activates the asset and ``0`` when it does not.",#
                 :ell_lag_cs => "``\\ell``: Exposure lag, the count of observations by which the exposures lag the returns.",#
                 :e_ti_pnl => "``e_{ti}``: Estimation flag of asset ``i`` at observation ``t``, ``1`` when the estimation mask of the Asset Panel holds the asset and ``0`` when it does not.",#
                 :ztilde_ti_idio => "``\\tilde{z}_{ti}``: Filled standardised idiosyncratic return of asset ``i`` at observation ``t``. It is ``z_{ti}`` where that is finite. Elsewhere, also before the listing of the asset, it is the value ``\\phi_{t}`` of the rule `residual_fill` of the prior.",#
                 :phi_t_idio => "``\\phi_{t}``: Residual fill value of observation ``t``, which the rule `residual_fill` of the prior states for each missing standardised idiosyncratic return.",#
                 :R_idio => "``\\mathbf{R}``: Idiosyncratic square root, lower triangular, with ``\\mathbf{R} \\mathbf{R}^{\\intercal} = \\mathbf{D}_{\\mathcal{I}\\mathcal{I}}``.",#
                 :zbar_t_idio => "``\\bar{z}_{t}``: Mean standardised idiosyncratic return of observation ``t``, the average of ``z_{ti}`` over ``\\mathcal{F}_{t}``, and ``0`` when ``\\mathcal{F}_{t}`` is empty.",#
                 :B_T_cs => "``\\mathbf{B}_{T}``: Latest Factor Exposures, ``N \\times K``, with entry ``B_{Tik}`` for asset ``i`` and factor ``k``.",#
                 :I_inv => "``\\mathcal{I}``: Investable set, the assets the prior states a finite moment for.",#
                 :alpha_perp => "``\\boldsymbol{\\alpha}^{\\perp}``: Orthogonal part of a Return Forecast, one entry per asset, `NaN` at an asset whose forecast or whose latest exposures are not finite.",#
                 :g_span => "``\\boldsymbol{g}``: Spanned coefficients of a Return Forecast, ``K \\times 1``, the coefficients of its regression on the latest Factor Exposures.",#
                 # The compact covariance set and the rules that size its radius.
                 # `10_CompactRadiusRules.jl` states both rules over these symbols, and
                 # `09_OrthogonalUncertaintySets.jl` builds the set from them.
                 :kappa_cpt => "``\\kappa \\geq 0``: Radius of the compact covariance set, the multiplier of its penalty.",#
                 :C_cpt => "``\\mathbf{C}``: Diagonal metric square root of the covariance set.",#
                 :Q_cpt => "``\\mathbf{Q}``: Orthonormal basis of the weighted factor span.",#
                 # The mean set of the orthogonal uncertainty sets and its two scalings.
                 # `09_OrthogonalUncertaintySets.jl` states the estimator, both scaling
                 # tags and their verb over these symbols.
                 :G_orth => "``\\mathbf{G}``: Basis of the Orthogonal Subspace, ``N \\times r``, with orthonormal columns.",#
                 :r_orth => "``r``: Dimension of the Orthogonal Subspace.",#
                 :Lambda_orth => "``\\mathbf{\\Lambda}``: Scaling of the mean set inside the Orthogonal Subspace, ``r \\times r``, symmetric and positive semi-definite.",#
                 :D_orth => "``\\mathbf{D}``: Covariance of the idiosyncratic returns that the loadings block carries, ``N \\times N``. It is diagonal when the block stores a variance vector.")
