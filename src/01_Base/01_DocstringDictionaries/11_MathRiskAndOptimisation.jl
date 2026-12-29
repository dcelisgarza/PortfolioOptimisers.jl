# `math_dict`: risk measures, their JuMP formulations, penalties, weight finalisation
# and meta-optimisers.
# `01_Tables.jl` declares the table. `unique_key_dict!` refuses a key that another
# entry holds with a different description, in this file or in another one.
unique_key_dict!(math_dict, :math_dict,
                 # Risk measure parameters.
                 :alpha_rm => "``\\alpha``: Significance level (left tail probability). The validation of each measure states its range.",#
                 :w_port => "``\\boldsymbol{w}``: Portfolio weights vector ``N \\times 1``.",#
                 :W_feas => "``\\mathcal{W}``: Feasible weight set, the portfolios that the constraints of the optimiser admit.",#
                 # The divergence Ambiguity Set reading, in the sense GLOSSARY.md
                 # gives the noun. `EntropicValueatRisk` is the Kullback-Leibler
                 # ball and `RelativisticValueatRisk` is its Kaniadakis
                 # counterpart, so the two state one set of symbols.
                 :amb_L_t => "``L_t = -x_t``: Loss at period ``t``.",#
                 :amb_P => "``P``: Sample distribution of the losses, whose ``t``-th probability is ``p_t``. It is uniform over the ``T`` observations, or the normalised observation weights when they are stated.",#
                 :amb_Q => "``Q``: Distribution in the ambiguity ball, whose ``t``-th probability is ``q_t``.",#
                 :amb_EQ_L => "``\\mathbb{E}_{Q}[L] = \\sum_{t=1}^{T} q_t L_t``: Expected loss under ``Q``.",#
                 # The Kaniadakis logarithm. `kappa_log` states it, and the
                 # relativistic risk measures, their JuMP constraint layer and the
                 # entropy pooling views all read the one symbol.
                 :ln_kappa => "``\\ln_{\\kappa}(u) = \\dfrac{u^{\\kappa} - u^{-\\kappa}}{2 \\kappa}``: Kaniadakis logarithm.",#
                 # The primal programme of the relativistic value at risk, whose
                 # per-observation power cones `ep_rlvar_tail` minimises out. The two
                 # entropy pooling view formulations and the three helpers around
                 # them state one programme, so they share these symbols.
                 :kappa_rm => "``\\kappa``: Kaniadakis deformation parameter, ``\\kappa \\in (0, 1)``.",#
                 :rlvar_loss => "``\\boldsymbol{x}``: ``T \\times 1`` loss series of one asset, the negated returns, whose ``j``-th entry is ``x_{j}``.",#
                 :rlvar_probs => "``\\boldsymbol{w}``: ``T \\times 1`` observation probabilities, which sum to one. In a view, they are the posterior probabilities that the model solves for.",#
                 :rlvar_stat => "``\\mathrm{RLVaR}_{\\alpha,\\kappa}(X)``: Relativistic value at risk of the loss series ``\\boldsymbol{x}`` at level ``\\alpha`` and deformation ``\\kappa``.",#
                 :rlvar_t => "``t``: Shift variable of the primal programme.",#
                 :rlvar_z => "``z > 0``: Dual variable of the primal programme.",#
                 :rlvar_u => "``u``: Shifted loss of one observation, ``t - x_{j}``.",#
                 :rlvar_sigma => "``\\sigma``: Square root of the discriminant of the stationarity condition of ``\\varphi_{\\kappa}``, a quadratic whose positive root ``(u + \\sigma) / 2`` is the minimiser.",#
                 :rlvar_phi => "``\\varphi_{\\kappa}(u, z)``: Smallest sum of the two tail variables that the pair of power cones of one observation allows.",#
                 :rlvar_target => "``\\bar{\\vartheta}``: Target relativistic value at risk of the view.",#
                 # The primal power-cone programme of `RelativisticValueatRisk`, which
                 # `RRM` builds and solves. The measure states it and `RRM` registers it.
                 :K_pow => "``\\mathcal{K}_{\\mathrm{pow}}(p) = \\{(a,b,c) : a^{p} b^{1-p} \\geq |c|,\\, a \\geq 0,\\, b \\geq 0\\}``: Power cone.",#
                 # The power cone programme of `PowerNormValueatRisk`, which `PRM` builds
                 # and solves. The measure states it and `PRM` registers it, and the two
                 # drawdown measures read the order.
                 :p_pnvar_order => "``p > 1``: Order of the power norm.",#
                 :pnvar_eta => "``\\eta``: Threshold of the losses.",#
                 :pnvar_t => "``t``: Power norm bound on ``\\boldsymbol{w}``.",#
                 :pnvar_w => "``w_i``: Excess loss of observation ``i`` above the threshold ``\\eta``.",#
                 :pnvar_v => "``v_i``: Power term bound of observation ``i``, a bound on ``w_i^{p} / t^{p-1}``.",#
                 # The exponential cone programme of `EntropicValueatRisk`, which `ERM`
                 # and the JuMP constraint layer build.
                 :K_exp => "``\\mathcal{K}_{\\exp} = \\mathrm{cl}\\,\\{(a,b,c) : b\\, e^{a/b} \\leq c,\\, b > 0\\}``: Exponential cone.",#
                 :rlvar_z_ge => "``z \\geq 0``: Scale variable of the primal power-cone programme.",#
                 :rlvar_aux => "``\\psi_i``, ``\\theta_i``, ``\\epsilon_i``, ``\\omega_i``: Auxiliary variables of observation ``i`` in the primal power-cone programme.",#
                 :p_i_obs => "``p_i``: Probability of observation ``i``. It is ``1/T`` without observation weights, and the ``i``-th observation weight divided by the sum of the weights with them.",#
                 # The observations whose rows the entropic and relativistic programmes
                 # hold. A row of zero weight does not change the optimum.
                 :I_pos_obs => "``\\mathcal{I}``: Set of the observations of positive weight. Without observation weights, it holds all ``T`` observations.",#
                 # Absolute drawdown series.
                 :ct => "``c_t``: Cumulative simple portfolio return at period ``t``.",#
                 :dtdd => "``d_t \\leq 0``: Absolute drawdown at period ``t``.",#
                 # Relative drawdown series.
                 :Ct => "``C_t``: Compound wealth process at period ``t``.",#
                 :rdt => "``rd_t \\leq 0``: Relative drawdown at period ``t``.",#
                 # The conditional tail family of `02_ConditionalXatRisk.jl`. The
                 # value-at-risk and drawdown measures share the tail average and its
                 # sorted form, and the two robust measures share the Esfahani-Kuhn loss.
                 :nu_ru => "``\\nu``: Rockafellar-Uryasev threshold, the variable the tail average is minimised over. The minimisers run from the lower to the upper ``\\alpha``-quantile of the series, which differ when ``\\alpha W_{T}`` is a cumulative weight. Minus the largest minimiser, the upper ``\\alpha``-quantile, is the Value-at-Risk.",#
                 :x_k_sorted => "``x_{(k)}``: ``k``-th smallest entry of the series, and ``w_{(k)}`` its observation weight.",#
                 :W_k_cum => "``W_{k} = \\sum_{j=1}^{k} w_{(j)}``: Cumulative weight of the ``k`` smallest entries, with ``W_{0} = 0``.",#
                 :k_star_tail => "``k^{\\star} = \\min\\{k : W_{k} > \\alpha W_{T}\\}``: Boundary index, the position of the one entry that the tail holds in part. It is the position of the upper ``\\alpha``-quantile of the series, the order statistic of the Value-at-Risk.",#
                 :W_T_total => "``W_{T} = \\sum_{t=1}^{T} w_{t}``: Total observation weight.",#
                 # The empirical quantile family of `01_XatRisk.jl`: the mixed-integer
                 # programme and the functors select one order statistic by one rule.
                 :s_mip_slack => "``s``: Cardinality slack of the mixed-integer quantile programme, ``s > 0``. It absorbs the rounding error of ``\\alpha W_{T}``.",#
                 :k_var_mip => "``k = \\min\\{k : W_{k} > (\\alpha + s) W_{T}\\}``: Quantile index, the position of the order statistic that the mixed-integer quantile programme selects.",#
                 :l_ek => "``l``: Tail-term weight of the Esfahani-Kuhn loss, ``l > 0``. It does not scale the mean term.",#
                 :tau_ek => "``\\tau``: Esfahani-Kuhn level, the variable the worst-case expected loss is minimised over.",#
                 :pos_part => "``(\\cdot)_{+} = \\max(\\cdot, 0)``: Positive part.",#
                 # The exceedance rows of the compact robust tail form, which an
                 # `AbstractRobustTailFormulation` writes.
                 :ab_rtf => "``a_{k}``, ``b_{k}``: The coefficients of piece ``k`` of the loss, as in [`DistributionallyRobustConditionalValueatRisk`](@ref).",#
                 :r_hat_rtf => "``\\hat{r}_{t}``: The value of the series at observation ``t``: the net portfolio return for the robust CVaR, the drawdown for the robust CDaR.",#
                 :A_t_rtf => "``\\boldsymbol{A}_{t}``: Row ``t`` of the ambiguity matrix, ``N \\times 1``.",#
                 :gamma_rtf => "``\\boldsymbol{\\gamma}_{1}``, ``\\boldsymbol{\\gamma}_{2}``: The dual vectors of the two pieces, ``N \\times 1`` each.",#
                 :e_rtf => "``e_{t}``: The exceedance of the second piece over the first at observation ``t``.",#
                 :tau_wb_tol => "``\\tau``: The tolerance that [`weights_bound_tolerance`](@ref) gives for the element type of ``\\boldsymbol{w}``, which is ``\\sqrt{\\epsilon}`` for a floating-point type and zero for an exact type such as `Rational`.",#
                 # JuMP optimisation variables.
                 :k_budget => "``k``: Variable that scales the budget in the homogenised problem.",#
                 :sc_scale => "``s_c``: Constraint scale. It multiplies both sides of a row, so a positive value leaves the feasible set unchanged.",#
                 # The second moment in a JuMP model: the matrix, its factor, its lift and the
                 # epigraph of its square root.
                 :Sigma_rm => "``\\mathbf{\\Sigma}``: Covariance matrix of the risk measure, ``N \\times N``. It is the measure's own matrix when the measure states one, and the prior's otherwise.",#
                 :G_cov_factor => "``\\mathbf{G}``: Covariance factor, with ``\\mathbf{G}^\\intercal \\mathbf{G} = \\mathbf{\\Sigma}``. It need not be square, and ``\\lVert \\mathbf{G} \\boldsymbol{w} \\rVert_{2}^{2} = \\boldsymbol{w}^\\intercal \\mathbf{\\Sigma} \\boldsymbol{w}``.",#
                 :W_lift => "``\\mathbf{W}``: Lifted weight matrix, symmetric ``N \\times N``. [`set_sdp_constraints!`](@ref) bounds it by ``\\mathbf{W} \\succeq \\boldsymbol{w} \\boldsymbol{w}^\\intercal / k``.",#
                 :sigma_epi => "``\\sigma``: Standard-deviation epigraph variable, ``\\sigma \\geq \\lVert \\mathbf{G} \\boldsymbol{w} \\rVert_{2}``.",#
                 # The fourth moment in a JuMP model: the matrix, its two decompositions and
                 # the epigraph of its square root.
                 :K_cokurt => "``\\mathbf{K}``: Cokurtosis matrix of the risk measure, ``N^2 \\times N^2``. It is the measure's own `kt` when the measure states one, and the prior's otherwise.",#
                 :m4_port => "``m_4(\\boldsymbol{w}) = (\\boldsymbol{w} \\otimes \\boldsymbol{w})^\\intercal \\mathbf{K} (\\boldsymbol{w} \\otimes \\boldsymbol{w})``: Fourth central moment of the portfolio returns, with ``\\otimes`` the Kronecker product.",#
                 :S_2_sum => "``\\mathbf{S}_2``: Summation matrix, ``N(N+1)/2 \\times N^2``, which [`dup_elim_sum_matrices`](@ref) builds. For a symmetric ``\\mathbf{A}``, ``\\mathbf{S}_2 \\mathrm{vec}(\\mathbf{A})`` holds each entry on and below the diagonal of ``\\mathbf{A}``, times the number of times it occurs in ``\\mathbf{A}``.",#
                 :L_2_elim => "``\\mathbf{L}_2``: Elimination matrix, ``N(N+1)/2 \\times N^2``, which [`dup_elim_sum_matrices`](@ref) builds. ``\\mathbf{L}_2 \\mathrm{vec}(\\mathbf{A})`` holds the entries on and below the diagonal of ``\\mathbf{A}``, column by column.",#
                 :G_kt_factor => "``\\mathbf{G}_{kt}``: Factor of the projected cokurtosis matrix, ``N(N+1)/2 \\times N(N+1)/2``, with ``\\mathbf{G}_{kt}^\\intercal \\mathbf{G}_{kt} = \\mathbf{S}_2 \\mathbf{K} \\mathbf{S}_2^\\intercal``. It is the transpose of the square root that [`matrix_square_root`](@ref) takes under the `mtx_sqrt` of the measure.",#
                 :B_i_kt => "``\\mathbf{B}_i``: ``N \\times N`` matrix of eigenpair ``i`` of the block vectorisation of ``\\mathbf{K}``, the reshaped ``\\sqrt{\\lambda_i}\\, \\boldsymbol{q}_i``. [`cokurtosis_spectrum`](@ref) gives the eigenvalue ``\\lambda_i``, clamped at zero, and the unit eigenvector ``\\boldsymbol{q}_i``. The index ``i`` counts down from the largest eigenvalue.",#
                 :g_kt_epi => "``g``: Epigraph variable of the square root of the kurtosis, ``g \\geq \\lVert \\boldsymbol{x}_{kt} \\rVert_{2}``.",#
                 :x_kt => "``\\boldsymbol{x}_{kt}``: Vector whose squared norm is the kurtosis expression. The exact formulation states ``\\mathbf{G}_{kt} \\mathbf{L}_2 \\mathrm{vec}(\\mathbf{W})``, and the approximate formulation states entry ``j`` as ``\\mathrm{Tr}(\\mathbf{B}_j \\mathbf{W})``.",#
                 # The third moment of the portfolio, read off the coskewness matrix.
                 :M3_cosk => "``\\mathbf{M}_3``: Coskewness matrix of the risk measure, ``N \\times N^2``. It is the measure's own `sk` when the measure states one, and the prior's otherwise.",#
                 :m3_port => "``m_3(\\boldsymbol{w}) = \\boldsymbol{w}^\\intercal \\mathbf{M}_3 (\\boldsymbol{w} \\otimes \\boldsymbol{w})``: Third central moment of the portfolio returns, with ``\\otimes`` the Kronecker product.",#
                 # The cones of a norm, and the diversification floor a norm ceiling states.
                 :K_q_norm => "``\\mathcal{K}_{q} = \\{(t, \\boldsymbol{x}) : t \\geq \\lVert \\boldsymbol{x} \\rVert_{q}\\}``: Norm cone of order ``q``. ``\\mathcal{K}_{2}`` is the second-order cone.",#
                 :P_alpha_power => "``\\mathcal{P}_{\\alpha} = \\{(x, y, z) : x^{\\alpha} y^{1 - \\alpha} \\geq \\lvert z \\rvert,\\ x \\geq 0,\\ y \\geq 0\\}``: Power cone of exponent ``\\alpha \\in (0, 1)``, in the argument order of `MOI.PowerCone`.",#
                 :ENA_p => "``\\mathrm{ENA}_{p}(\\boldsymbol{w}) = \\lVert \\boldsymbol{w} \\rVert_{p}^{p/(1 - p)}``: Effective number of assets of order ``p``, for weights that sum to one. It is ``m`` on ``m`` equal weights. ``\\mathrm{ENA}_{2}(\\boldsymbol{w}) = 1 / \\lVert \\boldsymbol{w} \\rVert_{2}^{2}`` is [`number_effective_assets`](@ref) on weights whose absolute values sum to one, and ``\\mathrm{ENA}_{\\infty}(\\boldsymbol{w}) = 1 / \\lVert \\boldsymbol{w} \\rVert_{\\infty}``.",#
                 :m_ena => "``m``: Floor on the effective number of assets.",#
                 :b_held => "``\\boldsymbol{b} \\in \\{0, 1\\}^{M}``: Held binary, one entry for each of the ``M`` assets, sub-groups or factors that a MIP space gates. A position can be non-zero only when its entry is one. Under the long-short bundle it is the sum of the long and the short binary, which are never both one.",#
                 :i_smtx => "``i``: Index of a sub-group selection matrix, its position in the vector of matrices, or `1` for a single matrix. [`mip_key`](@ref) writes it into the name of each sub-group row.",#
                 # The regularisation penalties.
                 :lambda_2_reg => "``\\lambda_2``: L2 penalty coefficient, the `val` field of an [`L2Regularisation`](@ref).",#
                 :q_l2_power => "``q``: Power of the L2 norm that the formulation penalises. It is ``1`` under [`SOCRiskExpression`](@ref), and ``2`` under [`SquaredSOCRiskExpression`](@ref), [`QuadraticRiskExpression`](@ref) and [`RSOCRiskExpression`](@ref).",#
                 :lambda_p_reg => "``\\lambda_p``: Lp penalty coefficient, the `val` field of an [`LpRegularisation`](@ref) in the `lp` field of [`JuMPOptimiser`](@ref).",#
                 :so_scale => "``s_o``: Objective scale. It multiplies the objective, so a positive value leaves the argument of the optimum unchanged.",#
                 :mu_er => "``\\boldsymbol{\\mu}``: Expected returns vector ``N \\times 1``.",#
                 :R_w => "``R(\\boldsymbol{w})``: Portfolio risk.",#
                 # The value level of a risk measure: a vector of measures, its
                 # scalariser, the homogeneity correction of a risk contribution and
                 # the rolling window.
                 :S_sca_vec => "``S``: AbstractScalariser that combines the scaled risks of a vector of risk measures into one number.",#
                 :s_k_scale => "``s_k``: `scale` of the ``k``-th risk measure of a vector, its weight in the combination.",#
                 :R_k_vec => "``R_k(\\boldsymbol{w})``: Element risk, the risk of the ``k``-th risk measure of a vector.",#
                 :p_k_chain => "``p_k``: Chain-rule weight of the ``k``-th risk measure of a vector, the partial derivative of ``S`` with respect to its ``k``-th argument at ``s_k R_k(\\boldsymbol{w})``.",#
                 :d_homog => "``d``: Degree of homogeneity of the risk measure, the ``d`` for which ``R(c \\boldsymbol{w}) = c^{d} R(\\boldsymbol{w})`` at every ``c > 0``.",#
                 :w_i_asset => "``w_i``: Weight of asset ``i``.",#
                 :n_rm_vec => "``n``: Size of the vector of risk measures.",#
                 :gamma_lse => "``\\gamma``: Smoothing parameter `gamma` of a [`LogSumExpScalariser`](@ref), positive.",#
                 :W_roll => "``W``: Rolling window size, in observations.",#
                 :R_t_roll => "``R_t``: Rolling risk, the risk of the window that ends at observation ``t``.",#
                 :R_w_rows => "``R(\\boldsymbol{w};\\, \\mathbf{X}_{a:b})``: Window risk, the risk of the portfolio on the rows ``a`` to ``b`` of the returns matrix.",#
                 # The risk measure layer of a JuMP model.
                 :R_i_riskvec => "``\\mathcal{R}_i``: Entry ``i`` of `risk_vec`, the risk expression of the ``i``-th risk measure times the `scale` of the measure.",#
                 :rhat_t_net => "``\\hat{r}_t``: Net portfolio return at observation ``t``, ``\\boldsymbol{x}_t^\\intercal \\boldsymbol{w}`` less the fees charged at ``t``.",#
                 :rhat_net_vec => "``\\hat{\\boldsymbol{r}}``: The net portfolio returns, ``T \\times 1``, with entries ``\\hat{r}_t``.",#
                 # The moment risk measures: the target, the deviations, the mean over the
                 # observations and the divisor of the variance estimator.
                 :tau_moment => "``\\tau``: Moment Target, the value from which the measure measures the deviations. It is ``\\mathbb{E}[\\hat{\\boldsymbol{r}}]`` when `mu` is `nothing`, ``\\boldsymbol{\\mu}^\\intercal \\boldsymbol{w} - \\bar{F}(\\boldsymbol{w})`` when `mu` is a vector ``\\boldsymbol{\\mu}``, ``\\boldsymbol{v}^\\intercal \\boldsymbol{w} + s - \\bar{F}(\\boldsymbol{w})`` when `mu` is a [`VectorScalar`](@ref) with fields ``\\boldsymbol{v}`` and ``s``, and `mu` itself when it is a number.",#
                 :Fbar_fee_mean => "``\\bar{F}(\\boldsymbol{w})``: Mean fee per period of the portfolio, zero when `fees` is `nothing`. See [`moment_target_fees`](@ref).",#
                 :d_t_moment => "``d_t = \\hat{r}_t - \\tau``: Moment deviation of observation ``t``.",#
                 :d_t_lower => "``d_t^{-} = \\min(d_t, 0)``: Lower part of the moment deviation of observation ``t``.",#
                 :E_obs_mean => "``\\mathbb{E}[z] = \\sum_{t=1}^{T} w_t z_t / \\sum_{t=1}^{T} w_t``: Observation mean of a series ``z_t``, with ``w_t = 1`` for every ``t`` when the measure holds no observation weights.",#
                 :f_ve_div => "``f``: Variance divisor of the estimator `ve`, `StatsBase.varcorrection` of ``T``, or of the observation weights when the measure holds them, at `ve.corrected`. With no observation weights it is ``1/(T-1)`` when `ve.corrected` is `true` and ``1/T`` otherwise.",#
                 # The two fee expressions of a JuMP model, and the clock of the second.
                 :f_r_fee => "``f_r``: Per period fee, the model's `:fees` expression. Each observation of the net return series pays it in full.",#
                 :f_o_fee => "``f_o``: One-off fee, the model's `:one_time_fees` expression. The holding period pays it one time.",#
                 :c_t_one_off => "``c_t``: Charge fraction of observation ``t``, the part of ``f_o`` that the observation pays. Under a `nothing` or [`FirstObservationFees`](@ref) clock ``c_1 = 1`` and ``c_t = 0`` for ``t > 1``. Under an [`AmortisedFees`](@ref) clock ``c_t = 1 / T``.",#
                 :dd_t_model => "``dd_t``: Drawdown variable of observation ``t``, with ``dd_0 = 0``. The rows hold it at or above the drawdown ``-d_t``.",#
                 :s_t_series => "``s_t``: Entry ``t`` of the series that a conic risk measure reduces. It carries the sign of a return, so a loss is a negative entry.",#
                 # The return layer of a JuMP model, and the objectives that read it.
                 :ret_model => "``\\mathrm{ret}``: Return expression of the model, the model's `:ret`. It is the sum of the scaled expressions of the return terms whose `rte` is `true`.",#
                 :ret_i_term => "``\\mathrm{ret}_i``: Expression of return term ``i``, the model's `:ret_i`, net of the charges that the term flags.",#
                 :s_i_ret => "``s_i``: Term scale, the `scale` of return term ``i``, which is its weight in the return expression.",#
                 :rhat_worst => "``\\hat{r}(\\boldsymbol{w})``: Worst-case expected return, the least value of ``\\boldsymbol{\\mu}^\\intercal \\boldsymbol{w}`` over the uncertainty set.",#
                 :mu_hat_ucs => "``\\hat{\\boldsymbol{\\mu}}``: Centre of the mean uncertainty set, ``N \\times 1``. It is the centre that the set carries, else the `mu` of the term, else the expected returns of the prior.",#
                 :r_f_ratio => "``r_f``: Risk-free rate of the ratio objective, the `rf` field of [`MaximumRatio`](@ref).",#
                 :ohf_ratio => "``\\mathrm{ohf}``: Normalisation factor of the ratio problem, the model's `:ohf`. It is positive.",#
                 :k_min => "``k_{\\min}``: Lower bound on the homogenisation variable ``k``, the field `min_k` of the optimiser or a size that the model derives. It is not negative, and zero turns the floor off.",#
                 :k_ceil => "``\\bar{k}``: Upper estimate of the homogenisation variable ``k``, the model's `:k_ceil`. It holds a margin, and it sizes the big-M constant of the mixed-integer rows.",#
                 :y_homog => "``\\boldsymbol{y} = k \\boldsymbol{w}``: Homogenised weights, the weight variable of the model under the ratio objective.",#
                 :l_utility => "``l``: Risk aversion of the utility objective, the `l` field of [`MaximumUtility`](@ref). It is non-negative.",#
                 :op_penalty => "``\\mathrm{op}``: Penalty term of the objective, the model's `:op`, which holds the Objective Penalty. The regularisation, soft-constraint and custom-term builders add to it, and it is zero when none of them does.",#
                 # Second-moment formulations.
                 :d_secmom => "``\\boldsymbol{d}``: Deviation vector ``T \\times 1`` that the formulation squares. The risk measure supplies it.",#
                 :c_secmom => "``c``: Correction factor that the risk measure supplies. It is ``1`` when the co-moment matrix already carries it.",#
                 :t_secmom => "``t``: Auxiliary model variable that the cone bounds.",#
                 # Weight finalisation.
                 :w_0_finaliser => "``\\boldsymbol{w}_{0}``: Portfolio weights vector ``N \\times 1`` that the optimisation produced, which the finaliser repairs.",#
                 :lb_ub_finaliser => "``\\boldsymbol{l}``, ``\\boldsymbol{u}``: Lower and upper weight bounds. An absent bound is dropped from the programme rather than set to an infinity.",#
                 # A finite allocation solves one integer programme per side of the book,
                 # so its symbols are those of one side. `DiscreteAllocation` and its
                 # model builders state one programme, and share these symbols.
                 :x_shares => "``\\boldsymbol{x}``: Share count vector of one side of a finite allocation, the model expression `x`. Each entry is a non-negative integer multiple of the lot unit of its asset.",#
                 :z_lots => "``\\boldsymbol{z} \\in \\mathbb{Z}_{\\geq 0}^{N}``: Lot count vector of one side of a finite allocation, the number of whole lots of each asset, the model variable `z`.",#
                 :l_lot_unit => "``\\boldsymbol{l}``: Lot unit of each asset of one side of a finite allocation, the number of shares in one lot. A scalar applies to every asset.",#
                 :p_prices => "``\\boldsymbol{p}``: Asset price vector of one side of a finite allocation.",#
                 :C_side_cash => "``C``: Side cash, the cash that one side of a finite allocation can spend.",#
                 :w_side_target => "``\\boldsymbol{w}``: Side target weights, the weights of one side of a finite allocation normalised to sum to one. The short side is negated first, so every entry is non-negative.",#
                 :u_alloc_err => "``u``: Allocation error bound, the model variable `u` that bounds the deviation of the book from its target.",#
                 :r_cash_left => "``r = C - \\boldsymbol{x}^{\\intercal} \\boldsymbol{p}``: Leftover cash of one side, before the fee.",#
                 :m_money => "``\\boldsymbol{m} = \\boldsymbol{x} \\odot \\boldsymbol{p}``: Position money vector, the money in each position of one side.",#
                 :F_side_fee => "``F(\\boldsymbol{x})``: Side fee, the fee that one side pays over the whole horizon. It is zero when the input states no fee.",#
                 # A finite allocation splits the book into a long and a short side, and
                 # charges each side's fee on money. `setup_alloc_optim`, the collateral
                 # algorithms and the fee helpers of `01_Base_FiniteAllocation.jl` share
                 # these symbols.
                 :C_tot_alloc => "``C_{\\text{tot}}``: Total cash of a finite allocation, the `cash` of [`FiniteAllocationInput`](@ref).",#
                 :b_alloc => "``b = \\sum_{i=1}^{N} w_i``: Total budget of a finite allocation, the sum of the target weights.",#
                 :b_L_alloc => "``b_L``: Long budget, the sum of the non-negative target weights.",#
                 :b_S_alloc => "``b_S``: Short budget, the negated sum of the negative target weights. It is non-negative.",#
                 :C_L_alloc => "``C_L = C_{\\text{tot}}\\, b_L``: Long target, the money of the long side at its target weights.",#
                 :C_S_alloc => "``C_S = C_{\\text{tot}}\\, b_S``: Short target, the money of the short side at its target weights.",#
                 :C_S_prime_alloc => "``C_S^{\\prime}``: Short cash, the cash that the short side can spend.",#
                 :C_L_prime_alloc => "``C_L^{\\prime}``: Long cash, the cash that the long side can spend after the short side trades.",#
                 :m_S_alloc => "``m_S``: Short money, the money of the shares that the short side sold. It is non-negative.",#
                 :F_S_alloc => "``F_S``: Short fee, the fee that the short side paid over the whole horizon.",#
                 :m_L_alloc => "``m_L``: Long money, the money of the shares that the long side bought. It is non-negative.",#
                 :F_L_alloc => "``F_L``: Long fee, the fee that the long side paid over the whole horizon.",#
                 :R_alloc => "``R``: Uninvested cash, the cash that the account holds after both sides trade, the `cash` of the allocation result. It is negative when the book borrows.",#
                 :T_alloc => "``T``: Allocation horizon, the number of periods over which a finite allocation charges its rates, the `horizon` of [`FiniteAllocationInput`](@ref).",#
                 :C_prev_alloc => "``C^{\\text{prev}}``: Previous cash, the cash that the portfolio held before the trade, the `prev_cash` of [`FiniteAllocationInput`](@ref).",#
                 :m_prev_alloc => "``\\boldsymbol{m}^{\\text{prev}}``: Previous money vector, the money in each position of one side before the trade.",#
                 :L_liq_alloc => "``L``: Forced-exit charge, the constant fee over the whole horizon for the assets that left the universe.",#
                 # The turnover family.
                 :Tn_turnover => "``\\mathrm{Turnover}(\\boldsymbol{w})``: Turnover of the portfolio, the sum over the assets of the absolute change of weight from the reference weights.",#
                 :w_0_turnover => "``\\boldsymbol{w}_{0}``: Reference portfolio weights vector ``N \\times 1``, the weights from which the turnover is measured.",#
                 # The risk tracking family.
                 :w_b_track => "``\\boldsymbol{w}_b``: Benchmark portfolio weights vector ``N \\times 1``, the `w` of the tracking specification `tr`.",#
                 :rho_track => "``\\rho``: Tracked risk measure, the `r` field. Its value at a weight vector is the risk of that vector as [`expected_risk`](@ref) reports it.",#
                 :X_returns => "``\\mathbf{X}``: Returns matrix ``T \\times N``.",#
                 :F_fee_series => "``F(\\boldsymbol{w})``: Fee series ``T \\times 1`` of the portfolio, zero when `fees` is `nothing`. See [`calc_net_returns`](@ref).",#
                 # The Worst-Case Distribution of a risk measure whose value is a root.
                 :q_wcd => "``\\boldsymbol{q}``: Worst-Case Distribution ``T \\times 1``, one probability for each observation. Its entries are not negative, and they sum to one.",#
                 :y_wcd => "``\\boldsymbol{y}(\\boldsymbol{x})``: Measured series ``T \\times 1``, the series that the risk measure reads. It is the returns, the absolute drawdowns or the relative drawdowns.",#
                 :Rtilde_wcd => "``\\tilde{R}``: Linearised risk, the expected loss of the measured series under a fixed Worst-Case Distribution.",#
                 # The Range convention (ADR 0057).
                 :negated_upper_tail => "The upper tail is the base measure applied to the negated returns ``-\\boldsymbol{x}``, so both tails are reported on the same sign convention and the range is their sum, not their difference.",#
                 # The ordered weights array family of `07_OWARiskMeasures_a.jl`: the
                 # weight builders, the L-moment weights and the programme that
                 # `OWAJuMP` solves for their risk aversion coefficients.
                 :eta_owa => "``\\boldsymbol{\\eta}``: OWA weight vector ``T \\times 1``. Its ``t``-th entry ``\\eta_{t}`` multiplies the ``t``-th smallest return.",#
                 :x_t_asc => "``x_{(t)}``: ``t``-th smallest entry of ``\\boldsymbol{x}``, so ``x_{(1)} \\leq \\dots \\leq x_{(T)}``.",#
                 :eta_cvar => "``\\boldsymbol{\\eta}^{\\mathrm{CVaR}}(\\alpha)``: CVaR OWA weight vector at level ``\\alpha``, the value of [`owa_cvar`](@ref)`(T, α)`.",#
                 :A_rev => "``\\mathbf{A}``: Reversal matrix ``T \\times T``, with ones on the anti-diagonal and zeros elsewhere, so ``(\\mathbf{A} \\boldsymbol{v})_{t} = v_{T + 1 - t}``.",#
                 :omega_ik_lmom => "``\\omega_{i}^{k}``: L-moment weight of the ``i``-th smallest observation in the ``k``-th sample L-moment, the ``i``-th entry of [`owa_l_moment`](@ref)`(T, k)`.",#
                 :K_lmom => "``K``: Highest L-moment order, the `k` of [`owa_l_moment_crm`](@ref).",#
                 :phi_k_lmom => "``\\phi_{k}``: Risk aversion coefficient of the ``k``-th L-moment, for ``k = 2, \\ldots, K``.",#
                 :W_lmom => "``\\mathbf{W}``: Signed L-moment weight matrix ``T \\times (K - 1)``. Its column ``k - 1`` is ``(-1)^{k} \\boldsymbol{\\omega}^{k}`` for ``k = 2, \\ldots, K``.",#
                 :phi_max_owa => "``\\phi_{\\max}``: Ceiling on each risk aversion coefficient, the `max_phi` field of [`OWAJuMP`](@ref).",#
                 :theta_owa => "``\\boldsymbol{\\theta}``: Solved OWA weight vector ``T \\times 1``, the model variable `theta`.",#
                 :gamma_crra => "``\\gamma``: Relative risk aversion `g` of the normalised constant relative risk aversion coefficients, ``\\gamma \\in (0, 1)``.",#
                 # A meta-optimiser's sub-portfolios, the synthetic assets of its outer
                 # problem, and the combination of the two solves.
                 :K_sub => "``K``: Sub-portfolio count of a meta-optimiser, which is also the number of synthetic assets of its outer problem.",#
                 :W_inner => "``\\mathbf{W}``: Inner weight matrix `assets × sub-portfolios`. Column ``k`` holds the weights of sub-portfolio ``k`` over all ``N`` assets, and zero at an asset outside the sub-portfolio.",#
                 :W_tilde_syn => "``\\tilde{\\mathbf{W}}``: Normalised inner weight matrix, ``\\tilde{W}_{ik} = |W_{ik}| / \\sum_{j=1}^{N} |W_{jk}|``. A column of zeros stays a column of zeros.",#
                 :m_active_panel => "``m_{ti}``: Active mask of the Asset Panel, ``1`` when asset ``i`` is in the universe at observation ``t`` and ``0`` otherwise.",#
                 :v_outer => "``\\boldsymbol{v}``: Outer weight vector, the weights that the outer optimiser gives the ``K`` synthetic assets.",#
                 :s_k_comb => "``s_k``: Combination Weight of sub-portfolio ``k``.",#
                 :c_k_comb => "``c_k``: Coefficient of sub-portfolio ``k`` in the combination.",#
                 # A search over a parameter grid. The two methods of the grid search score
                 # folds and paths, and both select the winner by one rule.
                 :Theta_grid => "``\\Theta``: Search grid, the sequence of grid points that [`lens_val_grid`](@ref) builds from `grid`. For a [`Pipeline`](@ref), [`pipeline_lens_val_grid`](@ref) builds it.",#
                 :V_j_grid => "``V_j``: Candidate values of the ``j``-th key of one parameter set, the value vector that the set gives the key.",#
                 :k_grid_keys => "``k``: Key count of one parameter set.",#
                 :Theta_l_grid => "``\\Theta^{(l)}``: Grid of the ``l``-th parameter set, by the first two equations.",#
                 :m_grid_sets => "``m``: Parameter set count, the count of the parameter sets that the search concatenates.",#
                 :Vert_concat => "``\\Vert``: Concatenation of two sequences.",#
                 :S_fi_search => "``S_{fi}``: Fold score, the test score of candidate ``i`` on fold ``f``, and the entry of the score matrix ``\\mathbf{S}``, ``F \\times |\\Theta|``.",#
                 :P_f_search => "``\\hat{P}_{f}(\\theta_i)``: Fold prediction, the returns over the test window of fold ``f`` of the weights that ``\\theta_i`` fits on the training window of the fold.",#
                 :F_folds_search => "``F``: Fold count, the count of the folds that `split` enumerates.",#
                 :S_pi_search => "``S_{pi}``: Path score, the test score of candidate ``i`` on path ``p``, and the entry of the score matrix ``\\mathbf{S}``, ``n_{p} \\times |\\Theta|``.",#
                 :P_p_search => "``\\hat{P}_{p}(\\theta_i)``: Path prediction, the predictions of candidate ``i`` for the test groups that path ``p`` holds, pooled into one series. The weights that ``\\theta_i`` fits on the training window of the fold that tests a group predict that group.",#
                 :n_p_search => "``n_{p}``: Path count, the greatest entry of `path_ids` of the split.",#
                 :S_C_search => "``\\mathbf{S}_{:,\\,\\mathcal{C}}``: Finished columns, the columns of ``\\mathbf{S}`` at the finished candidates, in grid order.",#
                 :c_j_search => "``c_j``: Finished candidate ``j``, the ``j``-th smallest entry of ``\\mathcal{C}``.",#
                 :theta_i_cand => "``\\theta_i``: Candidate ``i``, the estimator with each tuned parameter set to its value at grid point ``i``. Column ``i`` of every score matrix belongs to it.",#
                 :O_search => "``\\mathcal{O}``: Oriented score under `r`, from [`oriented_score`](@ref) with the reduction `r_sca` and the keyword arguments `r_kwargs`. Each measure is oriented so that a higher score is always better, and `r_sca` reduces a vector of measures to one score. For one measure, ``\\mathcal{O}`` is its expected risk, negated when a smaller value is better.",#
                 :C_finite_cand => "``\\mathcal{C}``: Finished candidates, the candidates with no `NaN` score. A failed fold scores `NaN`, so a candidate that failed one is not in ``\\mathcal{C}``. An infinite score is a true value.",#
                 :sigma_scorer => "``\\sigma``: Search scorer `scorer`, a map from a score matrix to the position of its best column. The default [`HighestMeanScore`](@ref) takes the column of greatest mean.",#
                 :v_cand_scores => "``v``: Value per candidate of the scorer, or of the vector of scorers reduced through `s_sca`, [`candidate_values`](@ref), one entry per column of the matrix that it receives, bigger is better.",#
                 :pi_cand_order => "``\\pi``: Candidate order, the permutation that sorts the values that are not `NaN` in descending order with a stable sort.",#
                 :r_k_rank => "``r_k``: Kept candidate of rank ``k``, the position in the grid of entry ``k`` of `rank_idx`.",#
                 :n_b_best => "``n_{b}``: Kept-candidate count `n_best`, the most candidates that the search keeps.",#
                 :i_star_cand => "``i^{\\star}``: Selected candidate, the position in the grid of the candidate that the search returns.",#
                 # The trials of a randomised search, which `make_p_grid` draws from the
                 # search space before the grid search scores them.
                 :Lambda_l_space => "``\\Lambda^{(l)}``: Space of the ``l``-th parameter set, the product of its value vectors.",#
                 :Lambda_space => "``\\Lambda``: Search space, the concatenation of the spaces of the parameter sets. It is the grid that [`GridSearchCrossValidation`](@ref) scores for the same `p`.",#
                 :Theta_trials => "``\\Theta``: Trial sequence, the points of the search space that [`make_p_grid`](@ref) draws. It is the grid that the grid search of the trials scores.",#
                 :n_iter_trials => "``n``: Trial count, the field `n_iter`.",#
                 :U_uniform_law => "``\\mathcal{U}``: Uniform law over a finite set.",#
                 :l_t_set => "``l_t``: Parameter set of trial ``t``.",#
                 :lambda_tj_value => "``\\lambda_{tj}``: Trial value, the value of the ``j``-th key at trial ``t``.",#
                 :D_j_law => "``D_j``: Law of the ``j``-th key of one parameter set. It is the distribution that the set gives the key, or the uniform law over the entries of its value vector.",#
                 :theta_t_trial => "``\\theta_t``: Trial ``t``, one value of every key of its parameter set.",#
                 # The recursive bisection that `HierarchicalRiskParity` and
                 # `SchurComplementHierarchicalRiskParity` share.
                 :C_halves_hier => "``C_1``, ``C_2``: Halves of a part of the dendrogram's leaf order. ``C_1`` holds the first ``\\lfloor n/2 \\rfloor`` of the part's ``n`` leaves, and ``C_2`` holds the rest.",#
                 :alpha_split_hier => "``\\alpha``: Split factor, the fraction of the part's weight that goes to ``C_1``. ``C_2`` receives ``1 - \\alpha``.",#
                 # The Schur complement augmentation of `SchurComplementHierarchicalRiskParity`.
                 :gamma_sch => "``\\gamma``: Schur complement parameter, in ``[0, 1]``. At ``\\gamma = 0`` every augmented block equals the plain block.",#
                 :Sigma_blocks_sch => "``\\mathbf{\\Sigma}_{11}``, ``\\mathbf{\\Sigma}_{12}``, ``\\mathbf{\\Sigma}_{21}``, ``\\mathbf{\\Sigma}_{22}``: Blocks of the covariance matrix of a part, with the rows and the columns of ``C_1`` first and those of ``C_2`` second.",#
                 :Sigma22_pinv_sch => "``\\mathbf{\\Sigma}_{22}^{+}``: Moore-Penrose inverse of ``\\mathbf{\\Sigma}_{22}``. It is the inverse when no asset of ``C_2`` has a variance of zero.",#
                 :M_step_up_sch => "``\\mathbf{M}``: Symmetric step-up matrix of size ``|C_1| \\times |C_2|``, see [`symmetric_step_up_matrix`](@ref).",#
                 :A_sch => "``\\mathbf{A}``: Scaled Schur complement of ``\\mathbf{\\Sigma}_{22}``. At ``\\gamma = 1`` it is the Schur complement of ``\\mathbf{\\Sigma}_{22}`` in the covariance matrix of the part.",#
                 :R_sch => "``\\mathbf{R}``: Step-up correction, the matrix that carries the augmentation back to the size of ``C_1``.",#
                 :Sigma_hat_sch => "``\\hat{\\mathbf{\\Sigma}}_{11}``: Augmented block of ``C_1``, made symmetric. ``\\hat{\\mathbf{\\Sigma}}_{22}`` follows when ``C_1`` and ``C_2`` exchange their roles.",#
                 :w_naive_sch => "``\\tilde{\\boldsymbol{w}}``: Naive risk parity weights of a block, the inverses of its diagonal entries divided by their sum.",#
                 :rho_naive_sch => "``\\tilde{\\rho}(C)``: Risk of the naive risk parity sub-portfolio of the augmented block of ``C``. A [`Variance`](@ref) measure takes the quadratic form, and a [`StandardDeviation`](@ref) measure takes its square root.",#
                 # The Dirichlet distribution that `RandomWeighted` draws from and
                 # `UniversalPortfolio` samples its experts from.
                 :alpha_dirichlet_conc => "``\\boldsymbol{\\alpha}``: Dirichlet concentration, one entry per asset.",#
                 # The predicted factor attribution of `19_FactorAttribution/`. Each symbol
                 # is stated by two or more Units of `01_FactorAttribution.jl`.
                 :B_patt => "``\\mathbf{B}``: Loadings the predicted attribution reads, ``N \\times K``, with entry ``B_{ik}`` for asset ``i`` and factor ``k``. Every non-finite entry and every row of a non-investable asset is zero.",#
                 :F_patt => "``\\mathbf{F}``: Factor covariance, ``K \\times K``, the covariance of the factor distribution that the prior result carries.",#
                 :mu_f_patt => "``\\boldsymbol{\\mu}_{f}``: Expected factor returns, ``K \\times 1``, the mean of the factor distribution that the prior result carries.",#
                 :D_patt => "``\\mathbf{D}``: Idiosyncratic covariance the predicted attribution reads, ``N \\times N``. It is diagonal when the block carries variances alone. Every non-finite entry, and every row and column of a non-investable asset, is zero.",#
                 :b_patt => "``\\boldsymbol{b}``: Intercept the predicted attribution reads, ``N \\times 1``, the expected return of each asset that the factors do not explain. Every non-finite entry and the entry of every non-investable asset is zero.",#
                 :g_patt => "``\\boldsymbol{g} = \\mathbf{B}^{\\intercal} \\boldsymbol{w}``: Predicted factor exposure of the portfolio, ``K \\times 1``, with entry ``g_{k}`` for factor ``k``. The loadings and the weights do not move, so one exposure holds for every period.",#
                 :sigma_P_patt => "``\\sigma_{P}``: Predicted portfolio volatility, the square root of the quadratic form of the weights in the covariance of the prior result.",#
                 :m_patt => "``\\boldsymbol{m} \\in \\{0, 1\\}^{N}``: Investable mask, one entry per asset. An entry is ``1`` when the prior could estimate the asset, and ``0`` otherwise.",#
                 # Inference on the Sharpe ratio. `probabilistic_sharpe_ratio`,
                 # `minimum_track_record_length`, `deflated_sharpe_ratio`,
                 # `expected_max_sharpe_ratio` and their helpers state one set of symbols.
                 :sr_hat => "``\\widehat{\\mathrm{SR}}``: Sample Sharpe ratio per period of ``\\boldsymbol{x}``, the excess of its sample mean over the risk-free rate `rf` divided by its corrected sample standard deviation.",#
                 :sr_star => "``\\mathrm{SR}^{*}``: Benchmark Sharpe ratio per period.",#
                 :gamma3_hat => "``\\hat{\\gamma}_{3}``: Sample skewness of ``\\boldsymbol{x}``, its third central moment divided by the cube of its biased sample standard deviation.",#
                 :gamma4_hat => "``\\hat{\\gamma}_{4}``: Sample kurtosis of ``\\boldsymbol{x}``, its fourth central moment divided by the square of its biased sample variance. It is ``3`` for a normal distribution.",#
                 :Phi_normal => "``\\Phi``: Distribution function of the standard normal distribution, and ``\\Phi^{-1}`` its quantile function.",#
                 :n_trials => "``N``: Number of independent trials of the search.",#
                 :M_trials => "``M``: Number of trials of the search. A trial that has no Sharpe ratio, such as a constant series, does not count.",#
                 :N_hat_trials => "``\\hat{N}``: Estimated number of independent trials.",#
                 :C_trials => "``\\mathbf{C}``: Correlation matrix of the trials, ``M \\times M``.",#
                 :rho_ij_trials => "``\\rho_{ij}``: Correlation of trials ``i`` and ``j``, entry ``(i, j)`` of ``\\mathbf{C}``.",#
                 :lambda_i_trials => "``\\lambda_{i}``: Eigenvalue ``i`` of ``\\mathbf{C}``.",#
                 :k_subset => "``k``: Number of assets in each subset.",#
                 :sigma_sr_trials => "``\\sigma``: Dispersion of the Sharpe ratios of the trials, their standard deviation.",#
                 :gamma_em => "``\\gamma``: Euler-Mascheroni constant, about ``0.5772``.")
