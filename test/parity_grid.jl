#=
The fixture and the configurations of the prior's configuration grid (#1385, map #1375),
shared by the parity tests that fit them. It has no `test_` prefix, so the runner does not
discover it. Include it after `parity_harness.jl`.
=#
# The fixture of the harness, with three more numeric Panel Fields: `macro_beta`, the loading of
# each asset on the macro series; `local_returns`, the local return of each asset; and `custom_mu`,
# a custom forecast. The base-currency form sets the USD Currency Excess Return to zero, as it is
# for an investor whose base currency is USD, and states the base returns again from the local ones.
function grid_fixture(fx; base_usd::Bool = false)
    rd = fx.rd
    T, N = size(rd.X)
    rng = StableRNG(1385)
    amsk = fx.amsk
    nanout(A) = ifelse.(amsk, A, NaN)
    beta = nanout(repeat(randn(rng, 1, N), T))
    cmu = nanout(0.001 .* randn(rng, T, N))
    R = copy(fx.R)
    if base_usd
        R[:, 3] .= 0.0
    end
    X = nanout(fx.loc .+ R[:, fx.code])
    h = fx.at.holiday
    X[h...] = NaN
    loc = nanout(fx.loc)
    loc[h...] = NaN
    extra = asset_panel([NumericPanelInput(; name = "macro_beta", vals = beta,
                                           fill = ForwardPanelFill(; val = 0.0)),
                         NumericPanelInput(; name = "local_returns", vals = loc,
                                           fill = ForwardPanelFill(; val = 0.0)),
                         NumericPanelInput(; name = "custom_mu", vals = cmu,
                                           fill = ForwardPanelFill(; val = 0.0))];
                        amsk = amsk, emsk = fx.emsk)
    pnl = AssetPanel(; pf = [rd.pnl.pf; extra.pf], amsk = rd.pnl.amsk, emsk = rd.pnl.emsk)
    E = copy(rd.E)
    E[:, 1:3] = R
    return ReturnsResult(; nx = rd.nx, X = base_usd ? X : rd.X, ne = rd.ne, E = E,
                         pnl = pnl)
end

function grid_pass(f; family = "style")
    return CompositeExposure(; descriptors = [Passthrough(; field = f)], outlier = nothing,
                             scoring = nothing, family = family)
end
function grid_scored(f)
    return CompositeExposure(; descriptors = [Passthrough(; field = f)], family = "style")
end

# The factor prior and the idiosyncratic variance at the oracle's defaults: the regime multiplier
# clips to (0.7, 1.6), and the regime statistic reads an asset only when its variance exceeds
# 1e-12. That threshold is `min_val`; `min_val = 0.0` differs only for a variance in (0, 1e-12],
# and the one-member industry of the fixture puts a round-off variance there (`FamOne`).
const GRID_PE = EmpiricalPrior(; me = ExpWeightedExpectedReturns(),
                               ce = RegimeAdjustedExpWeightedCovariance(;
                                                                        centring = PreCentred(),
                                                                        debias = nothing,
                                                                        regime_mult_bounds = (0.7,
                                                                                              1.6)))
const GRID_VE = RegimeAdjustedExpWeightedVariance(; centring = PreCentred(),
                                                  debias = nothing,
                                                  regime_mult_bounds = (0.7, 1.6),
                                                  min_val = 1e-12)

function grid_config(name::AbstractString, rd::ReturnsResult)
    base = ["market" => ConstantExposure(), "style1" => grid_pass("style1"),
            "style2" => grid_pass("style2")]
    ind = ["market" => ConstantExposure(),
           "industry" => OneHotExposure(; field = "industry", family = "industry"),
           "style1" => grid_pass("style1"), "style2" => grid_pass("style2")]
    ds = DescriptorScores(;
                          descriptors = [Passthrough(; field = "net_income_ttm"),
                                         Passthrough(; field = "sales_ttm")])
    fc = (; lambda = 0.4, c = 0.6)
    # The oracle keeps an Unseen Member in the zero-sum condition of its observation, and
    # solves the rank-deficient row by its pseudo-inverse, so every case states the solved
    # rule. The default rule differs at such a row alone (#1606), which test_12x checks.
    # The oracle hands its factor prior the return that the regression states for a factor
    # that no asset of the observation loads on, so every case states the unmasked rule. The
    # default reads that return as a gap (#2439), which test_12zh checks.
    kw = (; factors = base, min_assets = 5, pe = GRID_PE, ve = GRID_VE,
          unseen = SolvedUnseenMember(), ufmask = UnmaskedUnfittedReturn())
    cfg = if name == "Base"
        kw
    elseif name == "Lag2"
        (; kw..., lag = 2)
    elseif name == "Lag3"
        (; kw..., lag = 3)
    elseif name == "ScoredBp1"
        (; kw...,
         factors = ["market" => ConstantExposure(), "style1" => grid_scored("style1"),
                    "style2" => grid_scored("style2")])
    elseif name == "ScoredBp05"
        (; grid_config("ScoredBp1", rd)..., bp = 0.5)
    elseif name == "ScoredBp0"
        (; grid_config("ScoredBp1", rd)..., bp = 0.0)
    elseif name == "MinraNone"
        (; kw..., min_assets = nothing)
    elseif name == "Minra10"
        (; kw..., min_assets = 10)
    elseif name == "Minra11"
        (; kw..., min_assets = 11)
    elseif name == "Target"
        (; kw..., cre = CrossSectionalTargetRegression(; target = LinearModel()))
    elseif name == "Blend"
        (; kw...,
         wa = BlendedInverseVarianceWeights(; lambda = 0.5, ratio = 3.0,
                                            inverse_variance_fill = ZeroInverseVarianceFill()))
    elseif name == "Neutralised"
        (; kw...,
         factors = vcat(["market" => ConstantExposure(),
                         "size" => CompositeExposure(; descriptors = [LogMarketCap()],
                                                     outlier = nothing, family = "style")],
                        base[2:3]),
         neutralise = ["style1" => ["size"], "style2" => ["size", "style1"]])
    elseif name == "FamOne"
        (; kw..., factors = ind, families = ["industry" => nothing])
    elseif name == "FamStated"
        (; kw..., factors = ind, families = ["industry" => "industry=Banks"])
    elseif name == "FamTwo"
        (; kw...,
         factors = [ind;
                    "region" => OneHotExposure(; field = "currency", family = "region")],
         families = ["industry" => nothing, "region" => nothing])
    elseif name == "NeutFam"
        (; kw..., factors = ind, families = ["industry" => nothing],
         neutralise = ["style" => ["industry"]])
    elseif name == "FcFixed"
        (; kw..., fc..., rfe = FixedWeightedReturnForecast(; scores = ds, scale = 0.02))
    elseif name == "FcFixedSharpe"
        (; kw..., fc...,
         rfe = FixedWeightedReturnForecast(; scores = ds, scale = 0.2,
                                           unit = IdiosyncraticSharpeUnit()))
    elseif name == "FcEW"
        # A fitted member: the oracle reads it as it stands, so the case states the oracle's
        # Orthogonal Forecast Fit (#1486). The library's default neutralises its scores.
        (; kw..., fc..., ofit = UnadjustedForecast(),
         rfe = ExpWeightedReturnForecast(; scores = ds, half_life = 10.0))
    elseif name == "FcTarget"
        # The oracle calibrates the target member on the out-of-fold predictions of a 5-fold
        # split in its batch fit (#1418), so the case states `KFold()`: the default of the
        # library is prequential since #1575. The oracle fits no intercept here.
        (; kw..., fc..., ofit = UnadjustedForecast(),
         rfe = TargetReturnForecast(; scores = ds, half_life = 10.0, cv = KFold()))
    elseif name == "FcTargetIntercept"
        # The oracle's default target member, which fits an intercept (#1419), under the
        # k-fold calibration of its batch fit (#1575).
        (; kw..., fc..., ofit = UnadjustedForecast(),
         rfe = TargetReturnForecast(; scores = ds, half_life = 10.0, intercept = true,
                                    cv = KFold()))
    elseif name == "FcTargetRaw"
        # The same, uncalibrated, so the fitted model alone is compared.
        (; kw..., fc..., ofit = UnadjustedForecast(),
         rfe = TargetReturnForecast(; scores = ds, half_life = 10.0, intercept = true,
                                    calibrate = false))
    elseif name == "FcCustom"
        (; kw..., fc...,
         rfe = CustomValueReturnForecast(;
                                         mu = PortfolioOptimisers.panel_field_values(rd,
                                                                                     "custom_mu")[end,
                                                                                                  :]))
    elseif name == "FcFamily"
        (; kw..., fc..., factors = ind, families = ["industry" => nothing],
         rfe = FixedWeightedReturnForecast(; scores = ds, scale = 0.02))
    elseif name == "Currency"
        (; kw..., factors = [base; "ccy" => CurrencyExposure()])
    elseif name == "CurrencyLx"
        # The local returns stated as a Panel Field, rather than derived from the base returns.
        (; kw..., factors = [base; "ccy" => CurrencyExposure()], lx = "local_returns")
    elseif name == "CurrencyBase"
        # The oracle has no base currency, and it refuses the fit when the excess return of
        # the base currency, which is zero, is a factor. A factor whose return is zero adds zero
        # to `mu` and to `sigma`, so the model without it is the same model: `base` states it,
        # and the stored case is the oracle's own fit with the base column dropped. Better.
        (; kw..., factors = [base; "ccy" => CurrencyExposure(; base = "USD")])
    elseif name == "Macro"
        # The oracle's observed-factor path takes a one-hot member alone. The stored case runs
        # that path on the continuous loading `macro_beta` and the series `MACRO`, with the
        # returns net of the macro factor, which is the model `ObservedExposure` states.
        (; kw...,
         factors = [base;
                    "macro" =>
                        ObservedExposure(; xe = grid_pass("macro_beta"; family = "macro"),
                                         series = "MACRO", family = "macro")])
    else
        throw(ArgumentError(name))
    end
    return cfg
end
function grid_prior(name::AbstractString, rd::ReturnsResult)
    return CrossSectionalFactorPrior(; lambda = 1, grid_config(name, rd)...)
end

# The moments of the fit `pr`, whose factor prior is `fpe`, under the rule of the oracle for a constrained family. The
# oracle gives its factor prior the reduced axis, with no column for the dropped member, and
# writes the moments on the condition of the latest observation along the axis of that member. So
# its moments depend on the dropped member when the benchmark weights move. The library reads
# every member (#3260), and `test_12zt` checks its rule. The regression, the basis, the lift and
# the idiosyncratic part are the same, so this function changes the factor moments alone, and the
# comparison with the oracle reads the rest of the fit. A fit with no family comes back unchanged.
# A Return Forecast enters the factor mean beside the mean of `fpe`, which `p0` states: the same
# fit with no forecast. `fpe` reads the factor returns from the observation `first` on, which a
# seed window of the factor prior cuts at the first fit.
function oracle_moments(fpe, pr, p0 = pr; first::Integer = 1)
    PO = PortfolioOptimisers
    rr = pr.rr
    if isnothing(rr.fcb)
        return pr
    end
    # The observed factors follow the estimated ones, and no family constrains them.
    f = isnothing(rr.fx) ? rr.csr.f : hcat(rr.csr.f, rr.fx)
    lv = trues(size(f, 2))
    if !isnothing(rr.csr.lv)
        lv[eachindex(rr.csr.lv)] = rr.csr.lv
    end
    q = prior(fpe, f[first:end, lv])
    mu, sigma = zeros(length(lv)), zeros(length(lv), length(lv))
    mu[lv], sigma[lv, lv] = q.mu, q.sigma
    T = size(rr.fcb.ratios, 1)
    f_mu = rr.lambda .* PO.expand_factor_returns(rr.fcb, mu, T) .+
           (pr.f_pr.mu .- rr.lambda .* p0.f_pr.mu)
    f_sigma = PO.expand_factor_covariance(rr.fcb, sigma, T)
    M = rr.M
    f_pr = PO.rebuild_struct(pr.f_pr, (; X = rr.fr, mu = f_mu, sigma = f_sigma))
    return PO.rebuild_struct(pr,
                             (; mu = pr.mu .+ M * (f_mu .- pr.f_pr.mu),
                              sigma = pr.sigma .+
                                      M * (f_sigma .- pr.f_pr.sigma) * transpose(M),
                              chol = nothing, f_pr = f_pr))
end
