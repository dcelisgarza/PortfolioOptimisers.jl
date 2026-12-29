#=
Check `src/05_Moments/32_CrossSectionalFactorModel/07_ReturnForecasts/01_Base_ReturnForecast.jl`, `02_DescriptorScores.jl`,
`03_CustomValueReturnForecast.jl` and `04_FixedWeightedReturnForecast.jl` against the contract
their docstrings state, and against the stored oracle of map #643.
Issue #737.

FOUR CONVENTIONS SHAPE THE PROBES.

1. THE CROSS-SECTIONAL WEIGHT IS THE ESTIMATION MASK, not a benchmark weight. A Descriptor
   score is standardised over the estimation universe of its observation, so the family
   carries no `bw` field and a static Asset Panel is refused outright.

2. THE COMBINATION IS FINITE-AWARE, AND THE WEIGHTS ARE SIGNED. A Descriptor that is `NaN`
   on a cell contributes neither its score nor its absolute weight there. `min_coverage` is
   a threshold on the surviving **absolute** weight, and the weights are normalised by their
   absolute sum, so that threshold is a share of one.

3. `mu` IS ALWAYS IN RETURN UNITS. The Forecast Unit says what the Descriptors forecast, and
   the conversion is a method on the tag: the Sharpe unit multiplies the whole history by the
   idiosyncratic volatility of the same observation, so its last row is what `mu` reads.

4. THE STORED CASES ARE THE ORACLE'S OWN OUTPUT.
   `assets/FixedWeightedReturnForecast1.csv.gz` and `assets/FixedWeightedReturnForecast2.csv.gz`
   were produced by the oracle's fixed-weighted alpha estimator, driven on
   the synthetic panel the last testset rebuilds, with the same two raw Descriptors, the same
   weights, the same coverage threshold, the same two transforms, the same grouping and, for
   the second case, the same Neutralisation and the same Forecast Unit. The factor-model block
   is assembled by hand from the Factor Exposures of issue #721, because the prior of issue
   #725 has not landed.
=#
include(joinpath(@__DIR__, "test06c_setup.jl"))
include(joinpath(@__DIR__, "parity_harness.jl"))

# A small hand panel. Every numeric field takes a forward fill, so each earns an observed-mask
# column and a raw `NaN` reads back as `NaN` rather than as the fill value.
function forecast_hand_panel(fields::AbstractVector{<:Pair{String, <:AbstractMatrix}};
                             amsk::AbstractMatrix{Bool} = trues(size(fields[1][2])...),
                             emsk::AbstractMatrix{Bool} = amsk)
    inp = [NumericPanelInput(; name = f[1], vals = Matrix{Float64}(f[2]),
                             fill = ForwardPanelFill()) for f in fields]
    pnl = asset_panel(inp; amsk = amsk, emsk = emsk)
    nx = ["A$i" for i in axes(fields[1][2], 2)]
    return ReturnsResult(; nx = nx, X = zeros(size(fields[1][2])...), pnl = pnl)
end

function forecast_hand_block(N::Integer; vs = nothing, Ms = nothing, nf = nothing,
                             fam = nothing)
    return CrossSectionalFactorModel(; M = reshape(fill(1.0, N), N, 1), b = zeros(N),
                                     vs = vs, Ms = Ms, nf = nf, fam = fam)
end

@testset "The Forecast Unit converts, and the estimation mask weighs" begin
    PO = PortfolioOptimisers
    F = [1.0 2.0; 3.0 4.0]
    vs = [0.04 0.25; 0.09 0.01]

    @testset "The return unit returns the forecast unchanged" begin
        @test PO.forecast_return_units(IdiosyncraticReturnUnit(), F, nothing) === F
        @test PO.forecast_return_units(IdiosyncraticReturnUnit(), F, vs) === F
    end

    @testset "The Sharpe unit multiplies by the idiosyncratic volatility" begin
        @test PO.forecast_return_units(IdiosyncraticSharpeUnit(), F, vs) ≈ F .* sqrt.(vs)
        @test isnan(PO.forecast_return_units(IdiosyncraticSharpeUnit(), F,
                                             [NaN 0.25; 0.09 0.01])[1, 1])
    end

    @testset "The Sharpe unit refuses an absent and a mismatched variance history" begin
        @test_throws PO.IsNothingError PO.forecast_return_units(IdiosyncraticSharpeUnit(),
                                                                F, nothing)
        @test_throws DimensionMismatch PO.forecast_return_units(IdiosyncraticSharpeUnit(),
                                                                F, [0.04 0.25])
    end

    @testset "The weights are the estimation mask, and a static panel is refused" begin
        rd = forecast_hand_panel(["a" => [1.0 2.0; 3.0 4.0]];
                                 amsk = [true true; true false],
                                 emsk = [true false; true false])
        @test PO.return_forecast_weights(rd) == [1.0 0.0; 1.0 0.0]
        @test eltype(PO.return_forecast_weights(rd)) === Float64
        # The mask is read in the number type of the returns, so a `Float32` carrier is
        # weighed in `Float32` and its Descriptor scores stay there.
        a32 = Float32[1 2 3; 4 5 6; 7 8 9; 2 1 3]
        pnl32 = asset_panel([NumericPanelInput(; name = "a", vals = a32,
                                               fill = ForwardPanelFill())];
                            amsk = trues(4, 3), emsk = [true true false; trues(3, 3)])
        rd32 = ReturnsResult(; nx = ["A1", "A2", "A3"], X = zeros(Float32, 4, 3),
                             pnl = pnl32)
        w32 = PO.return_forecast_weights(rd32)
        @test eltype(w32) === Float32
        @test w32 == Float32[1 1 0; 1 1 1; 1 1 1; 1 1 1]
        csfm32 = CrossSectionalFactorModel(; M = reshape(ones(Float32, 3), 3, 1),
                                           b = zeros(Float32, 3))
        ds32 = DescriptorScores(; descriptors = [Passthrough(; field = "a")],
                                outlier = nothing,
                                scoring = CrossSectionalStandardiser(; min_group_size = 2,
                                                                     atol = 1.0f-6))
        @test eltype(descriptor_scores(ds32, rd32, csfm32).S) === Float32
        spnl = asset_panel([NumericPanelInput(; name = "a", vals = [1.0, 2.0])])
        srd = ReturnsResult(; nx = ["A1", "A2"], X = zeros(2, 2), pnl = spnl)
        @test_throws PO.IsNothingError PO.return_forecast_weights(srd)
        # #1882: returns with no panel read as the mask-only panel of their finiteness, so
        # every asset with a finite return enters the estimate.
        rdn = ReturnsResult(; nx = ["A1", "A2"], X = [0.0 NaN; 0.0 0.0])
        @test PO.return_forecast_weights(rdn) == [1.0 0.0; 1.0 1.0]
    end
end

@testset "DescriptorScores states the recipe and refuses a name that is not one" begin
    PO = PortfolioOptimisers

    @testset "The defaults are the two transforms and no Neutralisation" begin
        ds = DescriptorScores(; descriptors = [Passthrough(; field = "a")])
        @test isa(ds.outlier, CrossSectionalWinsoriser)
        @test isa(ds.scoring, CrossSectionalStandardiser)
        @test isnothing(ds.neutralise)
        @test isnothing(ds.group)
    end

    @testset "The constructor refuses an empty recipe" begin
        @test_throws PO.IsEmptyError DescriptorScores(;
                                                      descriptors = PO.AbstractDescriptorEstimator[])
        @test_throws PO.IsEmptyError DescriptorScores(;
                                                      descriptors = [Passthrough(;
                                                                                 field = "a")],
                                                      neutralise = "")
        @test_throws PO.IsEmptyError DescriptorScores(;
                                                      descriptors = [Passthrough(;
                                                                                 field = "a")],
                                                      neutralise = String[])
        @test_throws PO.IsEmptyError DescriptorScores(;
                                                      descriptors = [Passthrough(;
                                                                                 field = "a")],
                                                      neutralise = ["style", ""])
        @test_throws PO.IsEmptyError DescriptorScores(;
                                                      descriptors = [Passthrough(;
                                                                                 field = "a")],
                                                      group = "")
    end

    @testset "One name and a list of names are both accepted" begin
        @test PO.assert_neutralisation_names("style") === nothing
        @test PO.assert_neutralisation_names(["style", "industry"]) === nothing
    end
end

@testset "The scores are the Descriptors, transformed and stacked" begin
    PO = PortfolioOptimisers
    a = [1.0 2.0; 3.0 4.0]
    b = [5.0 6.0; 7.0 8.0]
    rd = forecast_hand_panel(["a" => a, "b" => b])
    csfm = forecast_hand_block(2)
    ds = DescriptorScores(;
                          descriptors = [Passthrough(; field = "a"),
                                         Passthrough(; field = "b")], outlier = nothing,
                          scoring = nothing)
    S = descriptor_scores(ds, rd, csfm).S

    @testset "The third axis is the Descriptor axis, in the written order" begin
        @test size(S) == (2, 2, 2)
        @test permutedims(S[:, 1, :]) == a
        @test permutedims(S[:, 2, :]) == b
    end

    @testset "A block with no factor axis refuses a Neutralisation" begin
        dsn = DescriptorScores(; descriptors = [Passthrough(; field = "a")],
                               neutralise = "style", outlier = nothing, scoring = nothing)
        @test_throws PO.IsNothingError descriptor_scores(dsn, rd, csfm)
        Ms = reshape([1.0 1.0; 1.0 1.0], 2, 1, 2)
        @test_throws PO.IsNothingError descriptor_scores(dsn, rd,
                                                         forecast_hand_block(2; Ms = Ms))
        @test_throws PO.IsNothingError descriptor_scores(dsn, rd,
                                                         forecast_hand_block(2; Ms = Ms,
                                                                             nf = ["style"]))
        @test_throws ArgumentError descriptor_scores(dsn, rd,
                                                     forecast_hand_block(2; Ms = Ms,
                                                                         nf = ["size"],
                                                                         fam = ["value"]))
    end

    @testset "A Neutralisation against a factor leaves the residual of that fit" begin
        # The one target is the score itself, so every residual is zero, with or without an
        # intercept.
        Ms = reshape(permutedims(Float64.(a)), 2, 1, 2)
        blk = forecast_hand_block(2; Ms = Ms, nf = ["style"], fam = ["style"])
        dsn = DescriptorScores(; descriptors = [Passthrough(; field = "a")],
                               neutralise = ["style"], outlier = nothing, scoring = nothing)
        Sn = descriptor_scores(dsn, rd, blk).S
        @test all(abs.(Sn) .< 1e-10)
    end

    @testset "`cre` decides whether the residual is merely orthogonal or uncorrelated (#950, #1521)" begin
        # A target exposure with a non-zero cross-sectional mean under equal weights, and a
        # score that is not a multiple of it, so the two fits disagree.
        x = reshape([1.0, 2.0, 6.0], 3, 1, 1)
        y = [1.0 3.0 2.0]
        rd3 = forecast_hand_panel(["a" => y])
        blk3 = forecast_hand_block(3; Ms = x, nf = ["style"], fam = ["style"])
        xv = vec(x)
        ds3(; kw...) = DescriptorScores(; descriptors = [Passthrough(; field = "a")],
                                        outlier = nothing, scoring = nothing, kw...)
        no_intercept = CrossSectionalLinearRegression(; intercept = false)

        @testset "The default fits an intercept, and the residual decorrelates" begin
            dsi = ds3(; neutralise = ["style"])
            @test isa(dsi.cre, CrossSectionalLinearRegression)
            @test dsi.cre.intercept
            epsi = vec(descriptor_scores(dsi, rd3, blk3).S)
            # The normal equations of the intercept and of the slope: the residual is
            # orthogonal to the constant and to `x`, so it is uncorrelated with `x`.
            @test sum(epsi) ≈ 0 atol = 1e-10
            @test dot(xv, epsi) ≈ 0 atol = 1e-10
            @test dot(xv .- mean(xv), epsi) ≈ 0 atol = 1e-10
        end

        @testset "`intercept = false` keeps the oracle's rule, and the residual stays correlated" begin
            eps0 = vec(descriptor_scores(ds3(; neutralise = ["style"], cre = no_intercept),
                                         rd3, blk3).S)
            # Orthogonal to the raw exposure...
            @test dot(xv, eps0) ≈ 0 atol = 1e-10
            # ...but not to its cross-sectional deviation from the mean, so a Pearson
            # correlation with `x` survives the Neutralisation.
            @test dot(xv .- mean(xv), eps0) ≈ -225 / 41 atol = 1e-8
        end

        @testset "Targets that span the constant give one residual under both rules" begin
            # A market column of ones beside `x`. The column space already holds the
            # constant, so the intercept adds nothing, and the residual is the one of the
            # fit of `y` on `[1 x]`: slope `Sxy / Sxx = 1 / 14` through `(x̄, ȳ) = (3, 2)`.
            Mm = cat(ones(3, 1, 1), x; dims = 2)
            blkm = CrossSectionalFactorModel(; M = Mm[:, :, end], b = zeros(3), Ms = Mm,
                                             nf = ["market", "style"],
                                             fam = ["market", "style"])
            nm = ["market", "style"]
            epsi = vec(descriptor_scores(ds3(; neutralise = nm), rd3, blkm).S)
            eps0 = vec(descriptor_scores(ds3(; neutralise = nm, cre = no_intercept), rd3,
                                         blkm).S)
            @test epsi ≈ [-6 / 7, 15 / 14, -3 / 14] atol = 1e-12
            @test eps0 ≈ epsi atol = 1e-12
        end
    end

    @testset "A group name partitions each observation" begin
        pf = [NumericPanelInput(; name = "a", vals = a, fill = ForwardPanelFill()),
              CategoricalPanelInput(; name = "g", vals = ["x" "y"; "x" "y"])]
        pnl = asset_panel(pf; amsk = trues(2, 2), emsk = trues(2, 2))
        rdg = ReturnsResult(; nx = ["A1", "A2"], X = zeros(2, 2), pnl = pnl)
        dsg = DescriptorScores(; descriptors = [Passthrough(; field = "a")],
                               outlier = nothing,
                               scoring = CrossSectionalStandardiser(; min_group_size = 2),
                               group = "g")
        @test size(descriptor_scores(dsg, rdg, csfm).S) == (2, 1, 2)
    end
end

@testset "The Descriptor Scores agree with their closed form" begin
    PO = PortfolioOptimisers
    # Asset 5 leaves the estimation universe at observation 3, the score `a` of asset 2 is
    # missing at observation 4, and asset 4 has no `size` exposure at the first row of the
    # block. The block is rows 2 to 4 of the carrier, so row 1 has no exposure.
    a = [1.0 2.0 4.0 0.5 3.0; 3.0 4.0 1.0 2.0 5.0; 2.0 5.0 3.0 1.0 4.0;
         4.0 NaN 2.0 3.0 1.0]
    b = [5.0 6.0 1.0 2.0 4.0; 7.0 8.0 2.0 1.0 3.0; 1.0 3.0 9.0 2.0 5.0;
         2.0 4.0 6.0 8.0 1.0]
    emsk = trues(4, 5)
    emsk[3, 5] = false
    rd = forecast_hand_panel(["a" => a, "b" => b]; emsk = emsk)
    Ms = zeros(5, 2, 3)
    Ms[:, 1, :] = permutedims([1.0 2.0 3.0 NaN 5.0; 2.0 1.0 4.0 3.0 1.0;
                               3.0 3.0 1.0 2.0 4.0])
    Ms[:, 2, :] = permutedims([0.5 -1.0 2.0 1.0 0.0; 1.5 0.5 -0.5 2.0 1.0;
                               -1.0 2.0 0.5 1.0 3.0])
    blk = CrossSectionalFactorModel(; M = ones(5, 2), b = zeros(5), Ms = Ms,
                                    nf = ["size", "value"], fam = ["style", "style"])

    # The standardiser, written out: the mean and the sample deviation over the assets of the
    # estimation universe with a finite value, applied to every asset.
    function zscore(x::AbstractVector, e::AbstractVector{Bool})
        E = findall(e .& isfinite.(x))
        return (x .- mean(x[E])) ./ std(x[E])
    end
    # The recipe, written out: score, fit the finite estimation assets on the exposures,
    # take the residual of every asset, and score the residual once more.
    function closed_form(D::AbstractMatrix, k::AbstractVector{<:Integer}, intercept::Bool)
        S = fill(NaN, size(D))
        for t in 2:4
            d = zscore(D[t, :], emsk[t, :])
            B = Ms[:, k, t - 1]
            X = intercept ? [ones(5) B] : B
            fit = emsk[t, :] .& isfinite.(d) .& vec(all(isfinite, B; dims = 2))
            coef = X[fit, :] \ d[fit]
            S[t, :] = zscore(d - X * coef, emsk[t, :])
        end
        return S
    end
    function agrees(S::AbstractMatrix, R::AbstractMatrix)
        f = .!isnan.(R)
        return isequal(isnan.(S), isnan.(R)) && isapprox(S[f], R[f]; rtol = 1e-12)
    end

    @testset "A factor name neutralises against that factor alone" begin
        for intercept in (false, true)
            ds = DescriptorScores(;
                                  descriptors = [Passthrough(; field = "a"),
                                                 Passthrough(; field = "b")],
                                  neutralise = "value",
                                  cre = CrossSectionalLinearRegression(;
                                                                       intercept = intercept),
                                  outlier = nothing)
            res = descriptor_scores(ds, rd, blk)
            @test res.rows == 2:4
            @test agrees(permutedims(res.S[:, 1, :]), closed_form(a, [2], intercept))
            @test agrees(permutedims(res.S[:, 2, :]), closed_form(b, [2], intercept))
        end
    end

    @testset "A Factor Family neutralises against each of its factors" begin
        ds = DescriptorScores(; descriptors = [Passthrough(; field = "a")],
                              neutralise = "style",
                              cre = CrossSectionalLinearRegression(; intercept = true),
                              outlier = nothing)
        R = closed_form(a, [1, 2], true)
        @test agrees(permutedims(descriptor_scores(ds, rd, blk).S[:, 1, :]), R)
        # The asset without a `size` exposure has no residual, and the others fit without it.
        @test isnan(R[2, 4]) && count(isfinite, R[2, :]) == 4
    end

    @testset "Without a Neutralisation every row carries the transformed Descriptor" begin
        ds = DescriptorScores(; descriptors = [Passthrough(; field = "b")],
                              outlier = nothing)
        S = descriptor_scores(ds, rd, blk).S
        @test all(isapprox(S[:, 1, t], zscore(b[t, :], emsk[t, :]); rtol = 1e-12)
                  for t in 1:4)
    end

    @testset "The number type of the scores is the promotion of every input" begin
        a3 = [1.0 2.0 4.0; 3.0 4.0 1.0; 2.0 5.0 3.0]
        b3 = [5.0 6.0 1.0; 7.0 8.0 2.0; 1.0 3.0 9.0] ./ 3
        panel(inp) = ReturnsResult(; nx = ["A", "B", "C"], X = zeros(Float32, 3, 3),
                                   pnl = asset_panel(inp; amsk = trues(3, 3),
                                                     emsk = trues(3, 3)))
        blk3 = forecast_hand_block(3)
        # A wider second Descriptor widens the stack, and its score keeps its precision.
        rdm = panel([NumericPanelInput(; name = "a", vals = Float32.(a3)),
                     NumericPanelInput(; name = "b", vals = big.(b3))])
        dsm = DescriptorScores(;
                               descriptors = [Passthrough(; field = "a"),
                                              Passthrough(; field = "b")],
                               outlier = nothing, scoring = nothing)
        Sm = descriptor_scores(dsm, rdm, blk3).S
        @test eltype(Sm) === BigFloat
        @test permutedims(Sm[:, 2, :]) == big.(b3)
        # A wider exposure history widens the residual under a Neutralisation.
        rdn = panel([NumericPanelInput(; name = "a", vals = a3)])
        x = big.(b3)
        blkn = forecast_hand_block(3; Ms = reshape(permutedims(x), 3, 1, 3), nf = ["s"],
                                   fam = ["s"])
        dsn = DescriptorScores(; descriptors = [Passthrough(; field = "a")],
                               neutralise = "s", outlier = nothing, scoring = nothing)
        Sn = descriptor_scores(dsn, rdn, blkn).S
        @test eltype(Sn) === BigFloat
        # The default fit has an intercept, so it runs through the centroid of the equal
        # weights of the estimation mask.
        for t in 1:3
            yc = big.(a3[t, :]) .- mean(big.(a3[t, :]))
            xc = x[t, :] .- mean(x[t, :])
            @test Sn[:, 1, t] ≈ yc - xc * (dot(xc, yc) / dot(xc, xc)) rtol = 1e-60
        end
        # A score type without `NaN` cannot mark the rows before a block that starts late.
        ar = Rational{Int}.(round.(Int, a3))
        rdr = panel([NumericPanelInput(; name = "a", vals = ar)])
        blkr = forecast_hand_block(3; Ms = reshape(permutedims(ar[2:3, :]), 3, 1, 2),
                                   nf = ["s"], fam = ["s"])
        @test_throws ArgumentError descriptor_scores(dsn, rdr, blkr)
    end
end

@testset "The stated member carries the caller's forecast" begin
    PO = PortfolioOptimisers
    rd = forecast_hand_panel(["a" => [1.0 2.0; 3.0 4.0]])
    csfm = forecast_hand_block(2)

    @testset "The forecast is returned, and there is no history" begin
        rf = return_forecast(CustomValueReturnForecast(; mu = [0.01, NaN]), rd, csfm)
        @test isa(rf, CustomValueReturnForecastResult)
        @test isequal(rf.mu, [0.01, NaN])
        @test isnothing(rf.hist)
    end

    @testset "An empty forecast and a wrong length are refused" begin
        @test_throws PO.IsEmptyError CustomValueReturnForecast(; mu = Float64[])
        @test_throws PO.IsEmptyError CustomValueReturnForecastResult(; mu = Float64[])
        @test_throws DimensionMismatch return_forecast(CustomValueReturnForecast(;
                                                                                 mu = [0.01]),
                                                       rd, csfm)
    end

    @testset "The forecast agrees with its closed form, alpha_Ti = m_i" begin
        m = [0.03, -0.02]
        rfe = CustomValueReturnForecast(; mu = m)
        rf = return_forecast(rfe, rd, csfm)
        for i in eachindex(m)
            @test rf.mu[i] == m[i]
        end
        # The Result holds the vector of the estimator, not a copy.
        @test rf.mu === rfe.mu
        # The member reads no Panel Field, so another carrier gives the same forecast.
        rd2 = forecast_hand_panel(["b" => [9.0 -1.0; 0.5 7.0]])
        @test return_forecast(rfe, rd2, csfm).mu == m
    end

    @testset "The number type of the stated vector is kept" begin
        for m in (Float32[0.01, NaN32], [1 // 100, -1 // 50], big.([0.01, 0.02]))
            rf = return_forecast(CustomValueReturnForecast(; mu = m), rd, csfm)
            @test eltype(rf.mu) === eltype(m)
            @test isequal(rf.mu, m)
        end
    end

    @testset "A view cuts the forecast to the selected assets" begin
        rf = CustomValueReturnForecastResult(; mu = [0.01, NaN, -0.03])
        v = PO.port_opt_view(rf, [1, 3])
        @test isa(v, CustomValueReturnForecastResult)
        @test v.mu == [0.01, -0.03]
        @test isnothing(v.hist)
    end
end

@testset "The fixed weighted member combines the scores under signed weights" begin
    PO = PortfolioOptimisers
    a = [1.0 2.0; 3.0 4.0]
    b = [5.0 6.0; 7.0 8.0]
    rd = forecast_hand_panel(["a" => a, "b" => b])
    csfm = forecast_hand_block(2)
    ds = DescriptorScores(;
                          descriptors = [Passthrough(; field = "a"),
                                         Passthrough(; field = "b")], outlier = nothing,
                          scoring = nothing)

    @testset "The weights normalise by their absolute sum" begin
        @test PO.signed_composite_weights(nothing, 4) == fill(0.25, 4)
        @test PO.signed_composite_weights([2.0, -2.0], 2) == [0.5, -0.5]
        @test PO.assert_signed_composite_weights(nothing, 3) === nothing
        @test_throws DimensionMismatch PO.assert_signed_composite_weights([1.0], 2)
        @test_throws PO.IsNonFiniteError PO.assert_signed_composite_weights([1.0, NaN], 2)
        @test_throws DomainError PO.assert_signed_composite_weights([1.0, -1.0, 0.0] .* 0.0,
                                                                    3)
    end

    @testset "Two Descriptors at plus and minus one give half their difference" begin
        rf = return_forecast(FixedWeightedReturnForecast(; scores = ds, scale = 1.0,
                                                         weights = [1.0, -1.0]), rd, csfm)
        @test rf.hist ≈ (a .- b) ./ 2
        @test rf.mu ≈ vec((a .- b)[end, :] ./ 2)
        @test rf.weights == [0.5, -0.5]
        @test isa(rf, FixedWeightedReturnForecastResult)
    end

    @testset "The scale multiplies the composite" begin
        rf = return_forecast(FixedWeightedReturnForecast(; scores = ds, scale = 3.0,
                                                         weights = [1.0, -1.0]), rd, csfm)
        @test rf.hist ≈ 3 .* (a .- b) ./ 2
    end

    @testset "A missing score leaves the coverage below the threshold" begin
        rdm = forecast_hand_panel(["a" => [NaN 2.0; 3.0 4.0], "b" => b])
        dsm = DescriptorScores(;
                               descriptors = [Passthrough(; field = "a"),
                                              Passthrough(; field = "b")],
                               outlier = nothing, scoring = nothing)
        r6 = return_forecast(FixedWeightedReturnForecast(; scores = dsm, scale = 1.0,
                                                         weights = [1.0, -1.0],
                                                         min_coverage = 0.6), rdm, csfm)
        @test isnan(r6.hist[1, 1])
        @test r6.hist[2, 1] ≈ (a[2, 1] - b[2, 1]) / 2
        r0 = return_forecast(FixedWeightedReturnForecast(; scores = dsm, scale = 1.0,
                                                         weights = [1.0, -1.0],
                                                         min_coverage = 0.0), rdm, csfm)
        @test r0.hist[1, 1] ≈ -b[1, 1]
    end

    @testset "The rounding of the weights refuses no cell (#3140)" begin
        function forecast(wv, mc; gap = 0)
            K = length(wv)
            fields = map(1:K) do k
                v = fill(Float64(k), 2, 2)
                k == gap && (v[1, 1] = NaN)
                return "d$k" => v
            end
            dsk = DescriptorScores(;
                                   descriptors = [Passthrough(; field = "d$k") for k in 1:K],
                                   outlier = nothing, scoring = nothing)
            rfe = FixedWeightedReturnForecast(; scores = dsk, scale = 1.0, weights = wv,
                                              min_coverage = mc)
            return return_forecast(rfe, forecast_hand_panel(fields), csfm).hist
        end
        @test forecast(ones(6), 1.0) ≈ fill(3.5, 2, 2)
        @test forecast([1, -1, 1, -1, 1, -1], 1.0) ≈ fill(-0.5, 2, 2)
        h = forecast([0.1, 0.2, 0.7], 0.8; gap = 2)
        @test h[1, 1] ≈ 2.75
        @test h[2, 1] ≈ 2.6
        h = forecast([1e-6, 1 - 1e-6], 1.0; gap = 1)
        @test isnan(h[1, 1]) && h[2, 1] ≈ 2 - 1e-6
    end

    @testset "One Descriptor takes no second scoring pass" begin
        ds1 = DescriptorScores(; descriptors = [Passthrough(; field = "a")],
                               outlier = nothing,
                               scoring = CrossSectionalStandardiser(; min_group_size = 2))
        rf = return_forecast(FixedWeightedReturnForecast(; scores = ds1, scale = 1.0), rd,
                             csfm)
        S = descriptor_scores(ds1, rd, csfm).S
        @test rf.hist ≈ permutedims(S[:, 1, :])
    end

    @testset "The Sharpe unit converts the whole history" begin
        vs = [0.04 0.25; 0.09 0.01]
        blk = forecast_hand_block(2; vs = vs)
        rf = return_forecast(FixedWeightedReturnForecast(; scores = ds, scale = 2.0,
                                                         weights = [1.0, -1.0],
                                                         unit = IdiosyncraticSharpeUnit()),
                             rd, blk)
        @test rf.hist ≈ 2 .* ((a .- b) ./ 2) .* sqrt.(vs)
        @test rf.mu ≈ rf.hist[end, :]
        @test_throws PO.IsNothingError return_forecast(FixedWeightedReturnForecast(;
                                                                                   scores = ds,
                                                                                   scale = 2.0,
                                                                                   unit = IdiosyncraticSharpeUnit()),
                                                       rd, csfm)
    end

    @testset "The constructor refuses a scale and a coverage that state nothing" begin
        @test_throws DomainError FixedWeightedReturnForecast(; scores = ds, scale = 0.0)
        @test_throws DomainError FixedWeightedReturnForecast(; scores = ds, scale = -1.0)
        @test_throws DomainError FixedWeightedReturnForecast(; scores = ds, scale = NaN)
        @test_throws DomainError FixedWeightedReturnForecast(; scores = ds, scale = 1.0,
                                                             min_coverage = 1.5)
        @test_throws DomainError FixedWeightedReturnForecast(; scores = ds, scale = 1.0,
                                                             min_coverage = NaN)
    end

    @testset "The Result checks its own shapes" begin
        @test_throws PO.IsEmptyError FixedWeightedReturnForecastResult(; mu = Float64[],
                                                                       hist = [1.0 2.0],
                                                                       weights = [1.0])
        @test_throws PO.IsEmptyError FixedWeightedReturnForecastResult(; mu = [1.0, 2.0],
                                                                       hist = Matrix{Float64}(undef,
                                                                                              0,
                                                                                              0),
                                                                       weights = [1.0])
        @test_throws PO.IsEmptyError FixedWeightedReturnForecastResult(; mu = [1.0, 2.0],
                                                                       hist = [1.0 2.0],
                                                                       weights = Float64[])
        @test_throws DimensionMismatch FixedWeightedReturnForecastResult(; mu = [1.0],
                                                                         hist = [1.0 2.0],
                                                                         weights = [1.0])
    end

    @testset "A signed weight accumulates its absolute value" begin
        num = zeros(1, 2)
        den = zeros(1, 2)
        PO.signed_composite_accumulate!(num, den, reshape([1.0, NaN], 2, 1, 1), [-0.5])
        @test num == [-0.5 0.0]
        @test den == [0.5 0.0]
    end
end

@testset "The fixed weighted member agrees with its closed form" begin
    PO = PortfolioOptimisers
    # Three Descriptors on a 5 x 4 panel. Cell (1, 4) carries only `c`, whose share of the
    # absolute weight is 1/7, below the threshold. Cell (2, 3) carries only `a`, whose share
    # is 4/7. Cell (4, 2) carries no Descriptor at all.
    a = [0.3 -1.2 0.8 NaN; 1.1 0.4 -0.9 -0.5; -0.7 0.2 1.5 0.6; 0.9 NaN -0.3 1.3;
         -0.4 0.7 0.1 -1.1]
    b = [1.4 0.5 -0.6 NaN; -0.2 NaN NaN 0.8; 0.3 -1.0 NaN 0.4; 1.2 NaN 0.7 -0.8;
         0.6 -0.3 1.1 0.2]
    c = [-0.5 0.9 0.2 0.7; 0.8 -0.4 NaN 1.0; NaN 0.6 -1.3 -0.2; -0.9 NaN 0.4 0.5;
         1.5 -0.7 -0.1 0.3]
    rd = forecast_hand_panel(["a" => a, "b" => b, "c" => c])
    T, N = size(a)
    vs = [0.01 + 0.002 * (t + i) for t in 1:T, i in 1:N]
    csfm = forecast_hand_block(N; vs = vs)
    descriptors = [Passthrough(; field = "a"), Passthrough(; field = "b"),
                   Passthrough(; field = "c")]
    omega = [2.0, -1.0, 0.5]
    gamma = 0.04
    mc = 0.3

    # The closed form of the docstring, one cell at a time.
    function closed_form(S, omega, mc)
        w = omega ./ sum(abs, omega)
        Z = fill(NaN, size(S, 3), size(S, 1))
        for t in axes(S, 3), i in axes(S, 1)
            V = [k for k in axes(S, 2) if isfinite(S[i, k, t])]
            W = sum(k -> abs(w[k]), V; init = 0.0)
            if W > 0 && W >= mc
                Z[t, i] = sum(k -> w[k] * S[i, k, t], V) / W
            end
        end
        return Z
    end

    @testset "Without a scoring transform the composite is the raw closed form" begin
        ds = DescriptorScores(; descriptors = descriptors, outlier = nothing,
                              scoring = nothing)
        Z = closed_form(permutedims(cat(a, b, c; dims = 3), (2, 3, 1)), omega, mc)
        @test isnan(Z[1, 4]) && isnan(Z[4, 2])
        @test Z[2, 3] ≈ a[2, 3]
        for (unit, g) in ((IdiosyncraticReturnUnit(), ones(T, N)),
                          (IdiosyncraticSharpeUnit(), sqrt.(vs)))
            rf = return_forecast(FixedWeightedReturnForecast(; scores = ds, scale = gamma,
                                                             weights = omega,
                                                             min_coverage = mc,
                                                             unit = unit), rd, csfm)
            E = gamma .* g .* Z
            @test isequal(isnan.(rf.hist), isnan.(E))
            @test rf.hist[isfinite.(E)] ≈ E[isfinite.(E)] rtol = 1e-12
            @test isequal(rf.mu, rf.hist[end, :])
            @test rf.weights ≈ [4, -2, 1] ./ 7
        end
    end

    @testset "With more than one Descriptor the scoring transform rescores the composite" begin
        ct = CrossSectionalStandardiser(; min_group_size = 2)
        ds = DescriptorScores(; descriptors = descriptors, outlier = nothing, scoring = ct)
        S = descriptor_scores(ds, rd, csfm).S
        Zt = PO.cross_sectional_transform(ct, closed_form(S, omega, mc);
                                          w = PO.return_forecast_weights(rd),
                                          groups = nothing)
        rf = return_forecast(FixedWeightedReturnForecast(; scores = ds, scale = gamma,
                                                         weights = omega, min_coverage = mc,
                                                         unit = IdiosyncraticSharpeUnit()),
                             rd, csfm)
        E = gamma .* sqrt.(vs) .* Zt
        @test isequal(isnan.(rf.hist), isnan.(E))
        @test rf.hist[isfinite.(E)] ≈ E[isfinite.(E)] rtol = 1e-12
        # The rescored composite differs from the composite of the scores.
        Z = gamma .* sqrt.(vs) .* closed_form(S, omega, mc)
        @test !(rf.hist[isfinite.(E)] ≈ Z[isfinite.(E)])
    end

    @testset "One Descriptor under a negative weight is its score with the sign turned" begin
        ct = CrossSectionalStandardiser(; min_group_size = 2)
        ds = DescriptorScores(; descriptors = descriptors[1:1], outlier = nothing,
                              scoring = ct)
        S = descriptor_scores(ds, rd, csfm).S
        rf = return_forecast(FixedWeightedReturnForecast(; scores = ds, scale = gamma,
                                                         weights = [-2.0]), rd, csfm)
        @test rf.weights == [-1.0]
        @test isequal(rf.hist, -gamma .* permutedims(S[:, 1, :]))
    end

    @testset "The number type comes from the scores, the weights and the scale" begin
        ds = DescriptorScores(; descriptors = descriptors, outlier = nothing,
                              scoring = nothing)
        rf = return_forecast(FixedWeightedReturnForecast(; scores = ds, scale = gamma,
                                                         weights = omega,
                                                         min_coverage = mc), rd, csfm)
        rq = return_forecast(FixedWeightedReturnForecast(; scores = ds, scale = gamma,
                                                         weights = [2 // 1, -1 // 1,
                                                                    1 // 2],
                                                         min_coverage = mc), rd, csfm)
        @test rq.weights == [4 // 7, -2 // 7, 1 // 7]
        @test isequal(isnan.(rq.hist), isnan.(rf.hist))
        @test rq.hist[isfinite.(rf.hist)] ≈ rf.hist[isfinite.(rf.hist)] rtol = 1e-14
        rb = return_forecast(FixedWeightedReturnForecast(; scores = ds, scale = big"0.04",
                                                         weights = omega,
                                                         min_coverage = mc), rd, csfm)
        @test eltype(rb.hist) === BigFloat
        @test rb.hist[isfinite.(rf.hist)] ≈ rf.hist[isfinite.(rf.hist)] rtol = 1e-12
    end
end

@testset "The member reproduces the stored oracle" begin
    sp = synthetic_asset_panel(; n_assets = 20, n_observations = 60, n_industries = 4,
                               late_listing_proba = 0.3, delisting_proba = 0.3,
                               missing_ratio = 0.08, rng = StableRNG(987654321))
    rd = sp.rd
    pnl = rd.pnl
    T, N = size(pnl.amsk)
    ct_out = CrossSectionalWinsoriser()
    ct_sco = CrossSectionalStandardiser(; min_group_size = 2)
    xc = CompositeExposure(;
                           descriptors = [Passthrough(; field = "book_equity"),
                                          Passthrough(; field = "market_cap")],
                           weights = [0.4, 0.6], min_coverage = 0.5, outlier = ct_out,
                           scoring = ct_sco, group = "industry", bw = "market_cap")
    Lo = factor_exposure(OneHotExposure(; field = "industry", family = "industry"), rd)
    K = 1 + size(Lo, 2)
    Ms = Array{Float64, 3}(undef, N, K, T)
    Ms[:, 1, :] = permutedims(factor_exposure(xc, rd))
    for k in 1:size(Lo, 2)
        Ms[:, k + 1, :] = Lo[:, k, :]
    end
    nf = ["style"; ["ind$k" for k in 1:size(Lo, 2)]]
    fam = ["style"; fill("industry", size(Lo, 2))]
    vs = [pnl.amsk[t, i] ? 0.0004 * (1.5 + sin(0.3 * t + 0.7 * i)) : NaN
          for t in 1:T, i in 1:N]
    csfm = CrossSectionalFactorModel(; M = Ms[:, :, end], b = zeros(N), Ms = Ms, vs = vs,
                                     nf = nf, fam = fam)
    descriptors = [Passthrough(; field = "book_equity"),
                   Passthrough(; field = "market_cap")]

    @testset "The signed composite matches the stored case cell by cell" begin
        ds = DescriptorScores(; descriptors = descriptors, outlier = ct_out,
                              scoring = ct_sco, group = "industry")
        H = return_forecast(FixedWeightedReturnForecast(; scores = ds, scale = 0.02,
                                                        weights = [0.4, -0.6],
                                                        min_coverage = 0.5), rd, csfm).hist
        E = Matrix(CSV.read(joinpath(@__DIR__,
                                     "assets/FixedWeightedReturnForecast1.csv.gz"),
                            DataFrame))
        @test size(H) == size(E)
        @test isequal(isnan.(H), isnan.(E))
        # Measured maxrel 5.4e-14, cell by cell (#1386).
        @test all(isapprox.(H[isfinite.(E)], E[isfinite.(E)]; rtol = 1e-12))
    end

    @testset "The neutralised Sharpe case matches the stored case cell by cell" begin
        ds = DescriptorScores(; descriptors = descriptors, neutralise = ["industry"],
                              outlier = ct_out, scoring = ct_sco, group = "industry")
        rf = return_forecast(FixedWeightedReturnForecast(; scores = ds, scale = 0.03,
                                                         unit = IdiosyncraticSharpeUnit()),
                             rd, csfm)
        E = Matrix(CSV.read(joinpath(@__DIR__,
                                     "assets/FixedWeightedReturnForecast2.csv.gz"),
                            DataFrame))
        @test size(rf.hist) == size(E)
        @test isequal(isnan.(rf.hist), isnan.(E))
        # A score neutralised against the one-hot industry family is a residual, and a
        # residual near zero comes from a cancellation, so the case compares against its
        # largest entry. Measured 2.0e-16 there, and 1.7 relative on a cell near zero (#1386).
        @test parity_compare(rf.hist[isfinite.(E)], E[isfinite.(E)]; scale = :array,
                             name = "FixedWeightedReturnForecast2").ok
        @test isequal(rf.mu, rf.hist[end, :])
    end
end

#=
Issue #738 continues the file: the two members that FIT their Descriptor weights.

FOUR MORE CONVENTIONS SHAPE THESE PROBES.

5. THE TARGET MATURES. The target of observation `t` is the mean of the idiosyncratic
   returns over `t + lag` to `t + lag + horizon - 1`, so the last `lag + horizon - 1`
   observations state no target and the fit never sees them. The forecast at `t` reads the
   coefficient row `t - (lag + horizon - 1)`, which is why the first rows of a history are
   `NaN` and why `mu` equals the last row of it.

6. THE FORECAST UNIT CHOOSES THE PAIR. In the return unit the target is the forward return
   and the weights are the inverse idiosyncratic variance. In the Sharpe unit the target
   carries the division and the weights are the estimation mask alone.

7. THE STORED CASES ARE THE ORACLE'S OWN OUTPUT, on the same synthetic
   panel the file already rebuilds, with the idiosyncratic returns and variances drawn from
   the two closed forms the last testset writes and exported to both sides.

8. THE DEFAULTS CALIBRATE ON PUBLISHED FORECASTS AND PUBLISH FROM THE FIRST OBSERVATION.
   - The default `cv = PrequentialCalibration()` calibrates on the forecast that each
     observation published, from the targets that had matured at it (#1575, ADR 0200).
     `cv = KFold()` calibrates on the out-of-fold predictions of five unshuffled folds
     (#1418), and the stored cases of the oracle state it. An in-sample prediction was fitted
     to the target the calibration regresses on it, so its slope is biased. `cv = nothing`
     calibrates in sample, and a hand block with fewer than ten valid samples states it.
   - The default `min_obs = 1` publishes from the first observation that advances the state
     (#1386). The coefficients after `n` observations are the weighted least squares of those
     observations, so a warm-up guards no bias. A stored case that sets `min_obs = 1` states
     the default it was made under.
=#

# A scheme of a caller that holds another one, and states its answers.
struct HeldScheme{T} <: PortfolioOptimisers.AbstractCrossValidationEstimator
    cv::T
end
Base.split(h::HeldScheme, rd::ReturnsResult) = split(h.cv, rd)
PortfolioOptimisers.n_splits(h::HeldScheme, rd::ReturnsResult) = n_splits(h.cv, rd)
PortfolioOptimisers.splits_by_date(h::HeldScheme) = PortfolioOptimisers.splits_by_date(h.cv)
function PortfolioOptimisers.calibrates_out_of_fold(h::HeldScheme, rd::ReturnsResult)
    return PortfolioOptimisers.calibrates_out_of_fold(h.cv, rd)
end

function forecast_fit_panel(a::AbstractMatrix, b::AbstractMatrix, eps::AbstractMatrix,
                            vs::AbstractMatrix; emsk = trues(size(a)...))
    T, N = size(a)
    inp = [NumericPanelInput(; name = "a", vals = Matrix{Float64}(a),
                             fill = ForwardPanelFill()),
           NumericPanelInput(; name = "b", vals = Matrix{Float64}(b),
                             fill = ForwardPanelFill())]
    pnl = asset_panel(inp; amsk = trues(T, N), emsk = emsk)
    rd = ReturnsResult(; nx = ["A$i" for i in 1:N], X = zeros(T, N), pnl = pnl)
    csr = CrossSectionalRegression(; f = zeros(T, 1), eps = Matrix{Float64}(eps),
                                   n = fill(N, T))
    csfm = CrossSectionalFactorModel(; M = reshape(fill(1.0, N), N, 1), b = zeros(N),
                                     csr = csr, vs = Matrix{Float64}(vs))
    ds = DescriptorScores(;
                          descriptors = [Passthrough(; field = "a"),
                                         Passthrough(; field = "b")], outlier = nothing,
                          scoring = nothing)
    return rd, csfm, ds
end

@testset "The forward target matures, and the unit converts it" begin
    PO = PortfolioOptimisers

    @testset "The forward mean is the mean of its window, and skips a NaN" begin
        @test isequal(PO.forward_mean_returns([1.0; 2.0; NaN; 4.0; 5.0;;], 2, 1),
                      [2.0; 4.0; 4.5; NaN; NaN;;])
        @test isequal(PO.forward_mean_returns([1.0; 2.0; 3.0;;], 1, 1), [2.0; 3.0; NaN;;])
        @test isequal(PO.forward_mean_returns([1.0; 2.0; 3.0;;], 1, 2), [3.0; NaN; NaN;;])
        @test isequal(PO.forward_mean_returns([1.0; NaN; NaN;;], 2, 1), [NaN; NaN; NaN;;])
        @test all(isnan, PO.forward_mean_returns([1.0; 2.0;;], 5, 1))
    end

    @testset "The unit converts the target, and the return unit reads no variance" begin
        y = [0.2 1.0]
        @test PO.forecast_unit_target(IdiosyncraticReturnUnit(), y, nothing) === y
        @test PO.forecast_unit_target(IdiosyncraticReturnUnit(), y, [0.04 0.25]) === y
        @test PO.forecast_unit_target(IdiosyncraticSharpeUnit(), y, [0.04 0.25]) ≈ [1.0 2.0]
    end

    @testset "The two block reads refuse what they need and do not have" begin
        blk = forecast_hand_block(2)
        @test_throws PO.IsNothingError PO.forecast_idiosyncratic_returns(blk)
        @test_throws PO.IsNothingError PO.forecast_idiosyncratic_variances(blk)
        csr = CrossSectionalRegression(; f = zeros(2, 1), eps = [0.1 0.2; 0.3 0.4],
                                       n = [2, 2])
        blk2 = CrossSectionalFactorModel(; M = reshape([1.0, 1.0], 2, 1), b = zeros(2),
                                         csr = csr, vs = [0.1 0.2; 0.3 0.0])
        @test PO.forecast_idiosyncratic_returns(blk2) == [0.1 0.2; 0.3 0.4]
        @test_throws DomainError PO.forecast_idiosyncratic_variances(blk2)
        blk3 = CrossSectionalFactorModel(; M = reshape([1.0, 1.0], 2, 1), b = zeros(2),
                                         csr = csr, vs = [0.1 0.2; 0.3 NaN])
        @test isequal(PO.forecast_idiosyncratic_variances(blk3), [0.1 0.2; 0.3 NaN])
        # A pair of leverage one is not an observation of the idiosyncratic return, so both
        # reads give it `NaN`, and its zero variance is no error (#1571). A zero at a pair
        # that `h1` does not mark is still a data error. The block does not change.
        h1 = BitMatrix([0 0; 0 1])
        csr1 = CrossSectionalRegression(; f = zeros(2, 1), eps = [0.1 0.2; 0.3 0.0],
                                        n = [2, 2], h1 = h1)
        blk4 = CrossSectionalFactorModel(; M = reshape([1.0, 1.0], 2, 1), b = zeros(2),
                                         csr = csr1, vs = [0.1 0.2; 0.3 0.0])
        @test isequal(PO.forecast_idiosyncratic_returns(blk4), [0.1 0.2; 0.3 NaN])
        @test isequal(PO.forecast_idiosyncratic_variances(blk4), [0.1 0.2; 0.3 NaN])
        @test blk4.csr.eps == [0.1 0.2; 0.3 0.0]
        @test blk4.vs == [0.1 0.2; 0.3 0.0]
        blk5 = CrossSectionalFactorModel(; M = reshape([1.0, 1.0], 2, 1), b = zeros(2),
                                         csr = csr1, vs = [0.0 0.2; 0.3 0.0])
        @test_throws DomainError PO.forecast_idiosyncratic_variances(blk5)
        # An active asset with no return keeps the variance of its last residual, and the fit
        # does not mark that row. The kept zero states nothing either (#3122).
        csrg = CrossSectionalRegression(; f = zeros(3, 1),
                                        eps = [0.1 0.2; 0.3 0.0; 0.1 NaN], n = [2, 2, 1],
                                        h1 = BitMatrix([0 0; 0 1; 0 0]))
        blkg = CrossSectionalFactorModel(; M = reshape([1.0, 1.0], 2, 1), b = zeros(2),
                                         csr = csrg, vs = [0.1 0.2; 0.3 0.0; 0.2 0.0])
        @test isequal(PO.forecast_idiosyncratic_variances(blkg),
                      [0.1 0.2; 0.3 NaN; 0.2 NaN])
        # A finite return of an inactive asset is no residual of its variance, so the kept zero
        # keeps its mark. With no active mask the return of row 3 is a true residual after the
        # mark. An exact zero is then the variance of a window of indices that holds the lone
        # row alone. The block holds no `ve`, so the zero reads `NaN` too (#3166). A zero at an
        # asset with no mark is still a data error, as `blk5` shows.
        csri = CrossSectionalRegression(; f = zeros(3, 1),
                                        eps = [0.1 0.2; 0.3 0.0; 0.1 0.013], n = [2, 2, 1],
                                        h1 = BitMatrix([0 0; 0 1; 0 0]))
        blki(amr) = CrossSectionalFactorModel(; M = reshape([1.0, 1.0], 2, 1), b = zeros(2),
                                              csr = csri, vs = [0.1 0.2; 0.3 0.0; 0.2 0.0],
                                              amr = amr)
        @test isequal(PO.forecast_idiosyncratic_variances(blki(BitMatrix([1 1; 1 1; 1 0]))),
                      [0.1 0.2; 0.3 NaN; 0.2 NaN])
        @test isequal(PO.forecast_idiosyncratic_variances(blki(nothing)),
                      [0.1 0.2; 0.3 NaN; 0.2 NaN])
        # The block of an online step marks the kept variance of row 3 too. The residual there
        # is the true return of an inactive asset, so the target reads it, as with the mask of
        # the fit. With no active mask each mark is that of a residual.
        blkv(amr) = CrossSectionalFactorModel(; M = reshape([1.0, 1.0], 2, 1), b = zeros(2),
                                              csr = CrossSectionalRegression(; f = csri.f,
                                                                             eps = csri.eps,
                                                                             n = csri.n,
                                                                             h1 = BitMatrix([0 0;
                                                                                             0 1;
                                                                                             0 1])),
                                              vs = [0.1 0.2; 0.3 0.0; 0.2 0.0], amr = amr)
        ami = BitMatrix([1 1; 1 1; 1 0])
        for blk in (blki(ami), blkv(ami))
            @test isequal(PO.forecast_idiosyncratic_returns(blk),
                          [0.1 0.2; 0.3 NaN; 0.1 0.013])
            @test isequal(PO.forecast_idiosyncratic_variances(blk),
                          [0.1 0.2; 0.3 NaN; 0.2 NaN])
        end
        @test isequal(PO.forecast_idiosyncratic_returns(blkv(nothing)),
                      [0.1 0.2; 0.3 NaN; 0.1 NaN])
        # A mask that marks no pair gives the history back as it is.
        csr0 = CrossSectionalRegression(; f = zeros(2, 1), eps = [0.1 0.2; 0.3 0.4],
                                        n = [2, 2], h1 = falses(2, 2))
        blk0 = CrossSectionalFactorModel(; M = reshape([1.0, 1.0], 2, 1), b = zeros(2),
                                         csr = csr0)
        @test PO.forecast_idiosyncratic_returns(blk0) === csr0.eps
        @test_throws DimensionMismatch PO.leverage_one_nan(h1, ones(3, 2))
        @test PO.leverage_one_nan(nothing, csr0.eps) === csr0.eps
    end
end

@testset "The shared helpers of the Return Forecast family agree with their closed form" begin
    PO = PortfolioOptimisers
    rng = StableRNG(824)
    X = randn(rng, 12, 4)
    X[3, 1] = NaN
    X[7, 2] = Inf
    X[5:8, 3] .= NaN
    # The forward mean written out from its docstring: the finite returns of the window
    # s ∈ {t + ℓ, …, t + ℓ + h - 1}, and NaN when the window leaves the history or is empty.
    function fwd_oracle(X, h, l)
        T = size(X, 1)
        Y = fill(NaN, size(X))
        for i in axes(X, 2), t in 1:T
            t + l + h - 1 <= T || continue
            v = filter(isfinite, X[(t + l):(t + l + h - 1), i])
            isempty(v) || (Y[t, i] = sum(v) / length(v))
        end
        return Y
    end

    @testset "The forward mean is the mean of the finite window" begin
        for (h, l) in ((1, 0), (1, 1), (3, 1), (2, 3), (4, 0))
            Y = PO.forward_mean_returns(X, h, l)
            E = fwd_oracle(X, h, l)
            @test isequal(isnan.(Y), isnan.(E))
            @test Y[isfinite.(E)] ≈ E[isfinite.(E)] rtol = 1e-12
            @test all(isnan, Y[(end - (l + h - 1) + 1):end, :])
        end
    end

    @testset "The forward mean keeps a float type, and refuses a Rational" begin
        # Issue #1972 removed the integer case: integer data convert at the carrier.
        Xi = [1 2; 3 4; 5 7; 6 1]
        @test eltype(PO.forward_mean_returns(Float32.(X), 3, 1)) === Float32
        Yb = PO.forward_mean_returns(big.(X), 3, 1)
        @test eltype(Yb) === BigFloat
        @test isequal(isnan.(Yb), isnan.(fwd_oracle(X, 3, 1)))
        @test_throws ArgumentError PO.forward_mean_returns(Rational{Int}.(Xi), 1, 0)
    end

    @testset "The unit conversions are the unit factor and its inverse" begin
        F = randn(rng, 5, 3)
        vs = rand(rng, 5, 3) .+ 0.01
        g = sqrt.(vs)
        @test PO.forecast_return_units(IdiosyncraticSharpeUnit(), F, vs) ≈ g .* F rtol = 1e-12
        @test PO.forecast_unit_target(IdiosyncraticSharpeUnit(), F, vs) ≈ F ./ g rtol = 1e-12
        @test PO.forecast_return_units(IdiosyncraticSharpeUnit(),
                                       PO.forecast_unit_target(IdiosyncraticSharpeUnit(), F,
                                                               vs), vs) ≈ F rtol = 1e-12
        @test PO.forecast_unit_target(IdiosyncraticSharpeUnit(), [1.0 2.0], [0.0 4.0]) ==
              [Inf 1.0]
        # A variance history of one row broadcast over the whole target before it was checked.
        @test_throws DimensionMismatch PO.forecast_unit_target(IdiosyncraticSharpeUnit(), F,
                                                               vs[1:1, :])
    end

    @testset "The block lives on the last rows of the carrier" begin
        rd = forecast_hand_panel(["a" => rand(rng, 6, 2)])
        @test PO.return_forecast_rows(rd, forecast_hand_block(2; vs = fill(0.1, 4, 2))) ==
              3:6
        @test PO.return_forecast_rows(rd, forecast_hand_block(2; vs = fill(0.1, 6, 2))) ==
              1:6
        @test PO.return_forecast_rows(rd, forecast_hand_block(2)) == 1:6
        exposed = forecast_hand_block(2; Ms = permutedims(rand(rng, 5, 2, 1), (2, 3, 1)))
        @test PO.return_forecast_block_observations(exposed) == 5
        long = forecast_hand_block(2; vs = fill(0.1, 7, 2))
        @test_throws DimensionMismatch PO.return_forecast_rows(rd, long)
    end

    @testset "A cut takes the block rows, and a pad puts NaN before them" begin
        A = rand(rng, 6, 2)
        A3 = permutedims(rand(rng, 6, 2, 3), (2, 3, 1))
        @test PO.return_forecast_cut(A, 3:6) == A[3:6, :]
        @test PO.return_forecast_cut(A3, 3:6) == A3[:, :, 3:6]
        @test isnothing(PO.return_forecast_cut(nothing, 3:6))
        B = PO.return_forecast_pad(A[3:6, :], 3:6, 6)
        @test all(isnan, B[1:2, :])
        @test B[3:6, :] == A[3:6, :]
        @test isnothing(PO.return_forecast_pad(nothing, 3:6, 6))
        @test eltype(PO.return_forecast_pad(Float32[1 2; 3 4], 2:3, 3)) === Float32
        @test_throws ArgumentError PO.return_forecast_pad(Rational{Int}[1 2; 3 4], 2:3, 3)
    end
end

@testset "The exponentially weighted member fits its Descriptor weights" begin
    PO = PortfolioOptimisers
    a = [1.0 2.0 3.0; 2.0 1.0 4.0]
    b = [4.0 1.0 2.0; 1.0 3.0 2.0]
    eps = [0.01 -0.02 0.03; -0.01 0.02 0.01]
    vs = [0.04 0.09 0.01; 0.02 0.05 0.03]
    rd, csfm, ds = forecast_fit_panel(a, b, eps, vs)

    @testset "One trainable observation is the plain weighted least squares" begin
        rf = return_forecast(ExpWeightedReturnForecast(; scores = ds, decay = 0.5,
                                                       min_obs = 1, ridge = 0.0), rd, csfm)
        S1 = [a[1, :] b[1, :]]
        w = inv.(vs[1, :])
        w ./= sum(w) / length(w)
        W = LinearAlgebra.Diagonal(w)
        coef = (transpose(S1) * W * S1) \ (transpose(S1) * W * eps[2, :])
        @test rf.coef ≈ coef
        @test rf.n == 1
        @test all(isnan, rf.hist[1, :])
        @test rf.hist[2, :] ≈ [a[2, :] b[2, :]] * coef
        @test isequal(rf.mu, rf.hist[end, :])
        @test isa(rf, ExpWeightedReturnForecastResult)
    end

    @testset "The accumulators are the state the recursion carries" begin
        rf = return_forecast(ExpWeightedReturnForecast(; scores = ds, decay = 0.5,
                                                       min_obs = 1, ridge = 0.0), rd, csfm)
        S1 = [a[1, :] b[1, :]]
        w = inv.(vs[1, :])
        w ./= sum(w) / length(w)
        Sw = S1 .* sqrt.(w)
        yw = eps[2, :] .* sqrt.(w)
        @test rf.A ≈ 0.5 * transpose(Sw) * Sw
        @test rf.c ≈ 0.5 * transpose(Sw) * yw
        @test size(rf.A) == (2, 2)
        @test length(rf.c) == 2
    end

    @testset "Without normalisation the weights enter as they stand" begin
        rf = return_forecast(ExpWeightedReturnForecast(; scores = ds, decay = 0.5,
                                                       min_obs = 1, ridge = 0.0,
                                                       normalise = false), rd, csfm)
        S1 = [a[1, :] b[1, :]]
        W = LinearAlgebra.Diagonal(inv.(vs[1, :]))
        @test rf.coef ≈ (transpose(S1) * W * S1) \ (transpose(S1) * W * eps[2, :])
    end

    @testset "The Sharpe unit divides the target and weighs by the mask alone" begin
        rf = return_forecast(ExpWeightedReturnForecast(; scores = ds, decay = 0.5,
                                                       min_obs = 1, ridge = 0.0,
                                                       unit = IdiosyncraticSharpeUnit()),
                             rd, csfm)
        S1 = [a[1, :] b[1, :]]
        # The target of an observation is divided by ITS OWN idiosyncratic volatility, not by
        # the volatility of the observation the forward return comes from.
        y = eps[2, :] ./ sqrt.(vs[1, :])
        coef = (transpose(S1) * S1) \ (transpose(S1) * y)
        @test rf.coef ≈ coef
        @test rf.hist[2, :] ≈ ([a[2, :] b[2, :]] * coef) .* sqrt.(vs[2, :])
    end

    @testset "Three observations follow the hand-written recursion" begin
        a3 = [1.0 2.0 3.0; 2.0 1.0 4.0; 3.0 2.0 1.0; 1.0 4.0 2.0]
        b3 = [4.0 1.0 2.0; 1.0 3.0 2.0; 2.0 1.0 3.0; 3.0 2.0 1.0]
        e3 = [0.01 -0.02 0.03; -0.01 0.02 0.01; 0.02 0.01 -0.03; 0.00 0.03 0.02]
        v3 = [0.04 0.09 0.01; 0.02 0.05 0.03; 0.06 0.01 0.02; 0.03 0.04 0.05]
        rd3, blk3, ds3 = forecast_fit_panel(a3, b3, e3, v3)
        lambda = 0.4
        rf = return_forecast(ExpWeightedReturnForecast(; scores = ds3, decay = lambda,
                                                       min_obs = 1, ridge = 0.0), rd3, blk3)
        A = zeros(2, 2)
        c = zeros(2)
        coefs = Matrix{Float64}(undef, 3, 2)
        for t in 1:3
            St = [a3[t, :] b3[t, :]]
            w = inv.(v3[t, :])
            w ./= sum(w) / length(w)
            Sw = St .* sqrt.(w)
            yw = e3[t + 1, :] .* sqrt.(w)
            A .= lambda .* A .+ (1 - lambda) .* (transpose(Sw) * Sw)
            c .= lambda .* c .+ (1 - lambda) .* (transpose(Sw) * yw)
            coefs[t, :] = A \ c
        end
        @test rf.A ≈ A
        @test rf.c ≈ c
        @test rf.coef ≈ coefs[3, :]
        @test rf.n == 3
        for t in 2:4
            @test rf.hist[t, :] ≈ [a3[t, :] b3[t, :]] * coefs[t - 1, :]
        end
        @test all(isnan, rf.hist[1, :])
    end

    @testset "min_obs holds the coefficients back until the warm-up ends" begin
        a3 = [1.0 2.0 3.0; 2.0 1.0 4.0; 3.0 2.0 1.0; 1.0 4.0 2.0]
        b3 = [4.0 1.0 2.0; 1.0 3.0 2.0; 2.0 1.0 3.0; 3.0 2.0 1.0]
        e3 = [0.01 -0.02 0.03; -0.01 0.02 0.01; 0.02 0.01 -0.03; 0.00 0.03 0.02]
        v3 = fill(0.02, 4, 3)
        rd3, blk3, ds3 = forecast_fit_panel(a3, b3, e3, v3)
        rf = return_forecast(ExpWeightedReturnForecast(; scores = ds3, decay = 0.5,
                                                       min_obs = 3), rd3, blk3)
        @test all(isnan, rf.hist[1:3, :])
        @test all(isfinite, rf.hist[4, :])
        rf9 = return_forecast(ExpWeightedReturnForecast(; scores = ds3, decay = 0.5,
                                                        min_obs = 9), rd3, blk3)
        @test all(isnan, rf9.hist)
        @test all(isnan, rf9.mu)
        # `min_obs` gates the PUBLICATION of a forecast, not the state of the recursion: the
        # Result still carries the coefficients an update seam would resume from.
        @test all(isfinite, rf9.coef)
        @test rf9.n == 3
    end

    @testset "A masked asset and a horizon that eats the sample" begin
        emsk = [true false true; true true true]
        rd2, blk2, ds2 = forecast_fit_panel(a, b, eps, vs; emsk = emsk)
        rf = return_forecast(ExpWeightedReturnForecast(; scores = ds2, decay = 0.5,
                                                       min_obs = 1, ridge = 0.0), rd2, blk2)
        S1 = [a[1, [1, 3]] b[1, [1, 3]]]
        w = inv.(vs[1, [1, 3]])
        w ./= sum(w) / length(w)
        W = LinearAlgebra.Diagonal(w)
        @test rf.coef ≈ (transpose(S1) * W * S1) \ (transpose(S1) * W * eps[2, [1, 3]])
        rfh = return_forecast(ExpWeightedReturnForecast(; scores = ds, decay = 0.5,
                                                        min_obs = 1, horizon = 4), rd, csfm)
        @test all(isnan, rfh.hist)
        @test rfh.n == 0
    end

    @testset "The helpers state the weights, the mask, the solve and the history" begin
        @test PO.ew_forecast_weights(IdiosyncraticReturnUnit(), [1.0 1.0], [0.5 0.25]) ==
              [2.0 4.0]
        w = [1.0 0.0]
        @test PO.ew_forecast_weights(IdiosyncraticSharpeUnit(), w, [0.5 0.25]) === w
        S = reshape([1.0, NaN, 2.0, 3.0], 2, 2, 1)
        @test PO.ew_forecast_valid(S, [0.1 0.2], [0.3 0.4], [1.0 1.0]) == [true false]
        @test PO.ew_forecast_valid(S, [0.1 0.2], [0.3 0.4], [0.0 1.0]) == [false false]
        @test PO.ew_forecast_valid(S, [NaN 0.2], [0.3 0.4], [1.0 1.0]) == [false false]
        @test PO.ew_forecast_valid(S, [0.1 0.2], [NaN 0.4], [1.0 1.0]) == [false false]
        # A zero variance would take an infinite weight. It is the variance of a pair that its
        # own level fits exactly, so the pair leaves the fit (#1423).
        @test PO.ew_forecast_valid(S, [0.1 0.2], [0.0 0.4], [1.0 1.0]) == [false false]
        a, y, wv = PO.target_forecast_calibration_design([1.0 2.0 3.0], [0.1 0.2 0.3],
                                                         [0.5 0.0 0.25], [1.0 1.0 1.0], 1)
        @test a == [1.0, 3.0]
        @test wv == [2.0, 4.0]
        @test PO.ew_forecast_solve([1.0 1.0; 1.0 1.0], [2.0, 2.0], 0.0, 1) ≈ [1.0, 1.0]
        @test PO.ew_forecast_solve([2.0 0.0; 0.0 4.0], [2.0, 4.0], 0.0, 1) ≈ [1.0, 1.0]
        @test PO.ew_forecast_solve([2.0 0.0; 0.0 2.0], [2.0, 2.0], 1.0, 1) ≈ [0.5, 0.5]
        H = PO.ew_forecast_history(permutedims(reshape([1.0, 2.0, 3.0, 4.0], 2, 2, 1),
                                               (2, 3, 1)), reshape([5.0], 1, 1), 1)
        @test isequal(H, [NaN NaN; 10.0 20.0])
    end

    @testset "The estimator and the Result refuse what states no fit" begin
        @test_throws DomainError ExpWeightedReturnForecast(; scores = ds, decay = 0.0)
        @test_throws DomainError ExpWeightedReturnForecast(; scores = ds, decay = 1.0)
        @test_throws DomainError ExpWeightedReturnForecast(; scores = ds, decay = 0.5,
                                                           min_obs = 0)
        @test_throws DomainError ExpWeightedReturnForecast(; scores = ds, decay = 0.5,
                                                           ridge = -1.0)
        @test_throws DomainError ExpWeightedReturnForecast(; scores = ds, decay = 0.5,
                                                           ridge = NaN)
        @test_throws DomainError ExpWeightedReturnForecast(; scores = ds, decay = 0.5,
                                                           horizon = 0)
        @test_throws DomainError ExpWeightedReturnForecast(; scores = ds, decay = 0.5,
                                                           lag = 0)
        @test_throws DomainError ExpWeightedReturnForecast(; scores = ds, decay = 0.5,
                                                           scale = 0.0)
        @test ExpWeightedReturnForecast(; scores = ds, half_life = 2).decay ≈
              PO.half_life_decay(2)
        # The half-life sets the decay alone. The coefficients after one observation are the
        # weighted least squares of that observation, so the default publishes them (#1386).
        @test ExpWeightedReturnForecast(; scores = ds, half_life = 2).min_obs == 1

        @test_throws PO.IsEmptyError ExpWeightedReturnForecastResult(; mu = Float64[],
                                                                     hist = [1.0 2.0],
                                                                     coef = [1.0],
                                                                     A = fill(1.0, 1, 1),
                                                                     c = [1.0], n = 1)
        @test_throws PO.IsEmptyError ExpWeightedReturnForecastResult(; mu = [1.0, 2.0],
                                                                     hist = Matrix{Float64}(undef,
                                                                                            0,
                                                                                            0),
                                                                     coef = [1.0],
                                                                     A = fill(1.0, 1, 1),
                                                                     c = [1.0], n = 1)
        @test_throws PO.IsEmptyError ExpWeightedReturnForecastResult(; mu = [1.0, 2.0],
                                                                     hist = [1.0 2.0],
                                                                     coef = Float64[],
                                                                     A = fill(1.0, 1, 1),
                                                                     c = [1.0], n = 1)
        @test_throws DimensionMismatch ExpWeightedReturnForecastResult(; mu = [1.0],
                                                                       hist = [1.0 2.0],
                                                                       coef = [1.0],
                                                                       A = fill(1.0, 1, 1),
                                                                       c = [1.0], n = 1)
        @test_throws DimensionMismatch ExpWeightedReturnForecastResult(; mu = [1.0, 2.0],
                                                                       hist = [1.0 2.0],
                                                                       coef = [1.0],
                                                                       A = fill(1.0, 2, 2),
                                                                       c = [1.0], n = 1)
        @test_throws DimensionMismatch ExpWeightedReturnForecastResult(; mu = [1.0, 2.0],
                                                                       hist = [1.0 2.0],
                                                                       coef = [1.0],
                                                                       A = fill(1.0, 1, 1),
                                                                       c = [1.0, 2.0],
                                                                       n = 1)
        @test_throws DomainError ExpWeightedReturnForecastResult(; mu = [1.0, 2.0],
                                                                 hist = [1.0 2.0],
                                                                 coef = [1.0],
                                                                 A = fill(1.0, 1, 1),
                                                                 c = [1.0], n = -1)
    end
end

@testset "The exponentially weighted member agrees with its closed form" begin
    PO = PortfolioOptimisers
    # Observation 2 carries no entering asset, so it advances nothing. The state must not
    # decay over it: a weight of `lambda^(t_n - t)` on the calendar index states different
    # coefficients. Observation 3 carries three of the four assets.
    a = [1.0 2.0 3.0 0.5; 2.0 1.0 4.0 1.5; 3.0 2.0 1.0 2.5; 1.0 4.0 2.0 3.0;
         2.0 2.0 3.0 1.0]
    b = [4.0 1.0 2.0 3.0; 1.0 3.0 2.0 2.0; 2.0 1.0 3.0 1.0; 3.0 2.0 1.0 4.0;
         1.0 1.0 2.0 2.0]
    er = [0.01 -0.02 0.03 0.00; -0.01 0.02 0.01 0.02; 0.02 0.01 -0.03 0.01;
          0.00 0.03 0.02 -0.01; 0.01 0.00 -0.01 0.02]
    vs = [0.04 0.09 0.01 0.02; 0.02 0.05 0.03 0.04; 0.06 0.01 0.02 0.03;
          0.03 0.04 0.05 0.02; 0.02 0.03 0.04 0.05]
    emsk = trues(5, 4)
    emsk[2, :] .= false
    emsk[3, 4] = false
    rd, csfm, ds = forecast_fit_panel(a, b, er, vs; emsk = emsk)
    lambda = 0.5
    rho = 1e-3
    gamma = 1.5

    # The closed form, written out: the sums over the observations t_1 < ... < t_n that
    # advance the state, the advance k weighted by lambda^(m - k), then the ridge with its
    # floor, then the forecast at t from the coefficients after m(t - 1) advances.
    function closed_form(sharpe::Bool, normalise::Bool, calendar::Bool)
        g = sharpe ? sqrt.(vs) : ones(size(vs))
        fwd = er[2:5, :]
        ts = [t for t in 1:4 if any(emsk[t, :])]
        beta = Vector{Vector{Float64}}(undef, length(ts))
        for m in eachindex(ts)
            A = zeros(2, 2)
            c = zeros(2)
            for k in 1:m
                t = ts[k]
                idx = findall(emsk[t, :])
                w = [g[t, i]^2 / vs[t, i] for i in idx]
                if normalise
                    w ./= sum(w) / length(w)
                end
                S = [a[t, idx] b[t, idx]]
                W = LinearAlgebra.Diagonal(w)
                p = calendar ? ts[m] - t : m - k
                A += (1 - lambda) * lambda^p * transpose(S) * W * S
                c += (1 - lambda) *
                     lambda^p *
                     transpose(S) *
                     W *
                     [fwd[t, i] / g[t, i] for i in idx]
            end
            r = rho * max(sum(abs, LinearAlgebra.diag(A)) / 2, eps(Float64))
            beta[m] = (A + r * LinearAlgebra.I) \ c
        end
        H = fill(NaN, 5, 4)
        for t in 2:5, i in 1:4
            m = count(<=(t - 1), ts)
            if m >= 1
                H[t, i] = gamma * g[t, i] * (a[t, i] * beta[m][1] + b[t, i] * beta[m][2])
            end
        end
        return H, beta[end]
    end

    for (unit, sharpe) in
        ((IdiosyncraticReturnUnit(), false), (IdiosyncraticSharpeUnit(), true)),
        normalise in (true, false)

        rf = return_forecast(ExpWeightedReturnForecast(; scores = ds, decay = lambda,
                                                       min_obs = 1, ridge = rho,
                                                       scale = gamma, normalise = normalise,
                                                       unit = unit), rd, csfm)
        H, beta = closed_form(sharpe, normalise, false)
        _, calendar = closed_form(sharpe, normalise, true)
        m = isfinite.(H)
        @test isequal(isnan.(rf.hist), isnan.(H))
        @test rf.hist[m] ≈ H[m] rtol = 1e-12
        @test rf.coef ≈ beta rtol = 1e-12
        @test rf.n == 3
        @test !isapprox(rf.coef, calendar; rtol = 1e-2)
    end

    @testset "min_obs counts the observations that advance the state" begin
        # Row 3 reads the state after observation 2, which one advance holds. A count of
        # the calendar observations would publish it.
        rf = return_forecast(ExpWeightedReturnForecast(; scores = ds, decay = lambda,
                                                       min_obs = 2, ridge = rho), rd, csfm)
        @test all(isnan, rf.hist[1:3, :])
        @test all(isfinite, rf.hist[4:5, :])
    end

    @testset "The ridge of an empty normal matrix takes the floor" begin
        @test PO.ew_forecast_solve(zeros(2, 2), [1.0, 1.0], 1.0, 1) ≈
              fill(1 / eps(Float64), 2)
        @test PO.ew_forecast_solve(zeros(2, 2), [1.0, 1.0], 0.0, 1) == [0.0, 0.0]
    end

    @testset "The state takes the type of the data and of the hyperparameters" begin
        T, N = size(a)
        inp = [NumericPanelInput(; name = "a", vals = Float32.(a),
                                 fill = ForwardPanelFill()),
               NumericPanelInput(; name = "b", vals = Float32.(b),
                                 fill = ForwardPanelFill())]
        pnl = asset_panel(inp; amsk = trues(T, N), emsk = emsk)
        rd32 = ReturnsResult(; nx = ["A$i" for i in 1:N], X = zeros(Float32, T, N),
                             pnl = pnl)
        csr = CrossSectionalRegression(; f = zeros(Float32, T, 1), eps = Float32.(er),
                                       n = fill(N, T))
        csfm32 = CrossSectionalFactorModel(; M = reshape(fill(1.0f0, N), N, 1),
                                           b = zeros(Float32, N), csr = csr,
                                           vs = Float32.(vs))
        H, _ = closed_form(false, true, false)
        rf = return_forecast(ExpWeightedReturnForecast(; scores = ds, decay = 0.5f0,
                                                       min_obs = 1, ridge = 1.0f-3,
                                                       scale = 1.5f0), rd32, csfm32)
        for x in (rf.A, rf.c, rf.coef, rf.hist, rf.mu)
            @test eltype(x) == Float32
        end
        @test rf.hist[isfinite.(H)] ≈ H[isfinite.(H)] rtol = 1e-5
        # A wider hyperparameter widens the state, and is not truncated to the data.
        rf = return_forecast(ExpWeightedReturnForecast(; scores = ds, decay = big"0.5",
                                                       min_obs = 1, ridge = big"1e-3"), rd,
                             csfm)
        for x in (rf.A, rf.c, rf.coef, rf.hist)
            @test eltype(x) == BigFloat
        end
    end
end

@testset "The target member fits a regression over every observation and asset" begin
    PO = PortfolioOptimisers
    a = [1.0 2.0 3.0; 2.0 1.0 4.0; 3.0 2.0 1.0; 1.0 4.0 2.0]
    b = [4.0 1.0 2.0; 1.0 3.0 2.0; 2.0 1.0 3.0; 3.0 2.0 1.0]
    eps = [0.01 -0.02 0.03; -0.01 0.02 0.01; 0.02 0.01 -0.03; 0.00 0.03 0.02]
    vs = [0.04 0.09 0.01; 0.02 0.05 0.03; 0.06 0.01 0.02; 0.03 0.04 0.05]
    rd, csfm, ds = forecast_fit_panel(a, b, eps, vs)

    @testset "Every valid pair is one sample of an ordinary least squares" begin
        rf = return_forecast(TargetReturnForecast(; scores = ds, target_outlier = nothing,
                                                  calibrate = false), rd, csfm)
        Sf = [vec(transpose(a[1:3, :])) vec(transpose(b[1:3, :]))]
        yf = vec(transpose(eps[2:4, :]))
        coef = Sf \ yf
        @test rf.mu ≈ [a[4, :] b[4, :]] * coef
        @test isnothing(rf.hist)
        @test isnan(rf.calib)
        @test isa(rf, TargetReturnForecastResult)
        @test PortfolioOptimisers.StatsAPI.coef(rf.model) ≈ coef
    end

    @testset "A longer horizon drops the observations whose target has not matured" begin
        rf = return_forecast(TargetReturnForecast(; scores = ds, target_outlier = nothing,
                                                  calibrate = false, horizon = 2), rd, csfm)
        Sf = [vec(transpose(a[1:2, :])) vec(transpose(b[1:2, :]))]
        yf = vec(transpose((eps[2:3, :] .+ eps[3:4, :]) ./ 2))
        @test rf.mu ≈ [a[4, :] b[4, :]] * (Sf \ yf)
    end

    @testset "The scale multiplies, and the calibration states its own coefficient" begin
        rf1 = return_forecast(TargetReturnForecast(; scores = ds, target_outlier = nothing,
                                                   calibrate = false), rd, csfm)
        rf = return_forecast(TargetReturnForecast(; scores = ds, target_outlier = nothing,
                                                  calibrate = false, scale = 3.0), rd, csfm)
        @test rf.mu ≈ 3 .* rf1.mu
        rfc = return_forecast(TargetReturnForecast(; scores = ds, target_outlier = nothing,
                                                   decay = 0.5, min_obs = 1, cv = nothing),
                              rd, csfm)
        @test isfinite(rfc.calib)
        @test rfc.mu ≈ rfc.calib .* rf1.mu
        rfw = return_forecast(TargetReturnForecast(; scores = ds, target_outlier = nothing,
                                                   decay = 0.5, min_obs = 9), rd, csfm)
        @test isnan(rfw.calib)
        @test all(isnan, rfw.mu)
    end

    @testset "The Sharpe unit divides the target and multiplies the forecast" begin
        rf = return_forecast(TargetReturnForecast(; scores = ds, target_outlier = nothing,
                                                  calibrate = false,
                                                  unit = IdiosyncraticSharpeUnit()), rd,
                             csfm)
        Sf = [vec(transpose(a[1:3, :])) vec(transpose(b[1:3, :]))]
        yf = vec(transpose(eps[2:4, :] ./ sqrt.(vs[1:3, :])))
        @test rf.mu ≈ ([a[4, :] b[4, :]] * (Sf \ yf)) .* sqrt.(vs[4, :])
    end

    @testset "An out of fold calibration below two samples per fold is in its warm-up" begin
        # `KFold()` calibrates out of fold on five folds (#1418), and nine valid samples are
        # fewer than ten, so no prediction is out of fold. The default is prequential since
        # #1575, and a testset below covers it.
        kw = (; scores = ds, target_outlier = nothing, decay = 0.5, min_obs = 1)
        rf = return_forecast(TargetReturnForecast(; kw..., cv = KFold(; n_folds = 3)), rd,
                             csfm)
        @test isfinite(rf.calib)
        for cv in (KFold(; n_folds = 7), KFold())
            rf = return_forecast(TargetReturnForecast(; kw..., cv = cv), rd, csfm)
            @test isnan(rf.calib)
            @test all(isnan, rf.mu)
        end
        Sf, yf, ok = PO.target_forecast_samples(permutedims(cat(a[1:3, :], b[1:3, :];
                                                                dims = 3), (2, 3, 1)),
                                                eps[2:4, :], ones(3, 3), 3)
        p = PO.target_forecast_uncalibrated(KFold(; n_folds = 7),
                                            TargetReturnForecast(; kw...), nothing, Sf, yf,
                                            ok, 3, nothing)
        @test length(p) == 9
        @test all(isnan, p)
        # The in-sample calibration stays one keyword away.
        @test isfinite(return_forecast(TargetReturnForecast(; kw..., cv = nothing), rd,
                                       csfm).calib)
    end

    @testset "InSampleWarmup reaches the oracle's in-sample fallback below the threshold" begin
        # R53 of #1416, built by #1512. Nine valid samples are fewer than the ten that five
        # folds need, so no prediction is out of fold. The oracle then calibrates on the
        # in-sample predictions of the fitted model. The stored oracle is its latest forecast
        # and its coefficient on this fixture, measured 1.0e-15 and 2.2e-16 relative. Under an
        # explicit splitter the oracle refuses the same fit; that refuses valid input, so no
        # keyword reproduces it, and ours does not refuse. The oracle calibrates out of fold in
        # its batch fit, so the case states `KFold()`, the default before #1575.
        kw = (; scores = ds, target_outlier = nothing, half_life = 10.0, cv = KFold())
        @test TargetReturnForecast(; scores = ds).warmup === NaNWarmup()
        nan = return_forecast(TargetReturnForecast(; kw...), rd, csfm)
        @test isnan(nan.calib) && all(isnan, nan.mu)
        ins = return_forecast(TargetReturnForecast(; kw..., warmup = InSampleWarmup()), rd,
                              csfm)
        @test isapprox(ins.calib, 1.9589560993595951; rtol = 1e-12)
        @test parity_compare(ins.mu,
                             [0.0084208520108218, 0.00886405474823346, 0.00443202737411673];
                             name = "InSampleWarmup mu").ok
        # The fallback is the calibration of `cv = nothing`, and an explicit splitter takes it.
        cvn = return_forecast(TargetReturnForecast(; kw..., cv = nothing), rd, csfm)
        xcv = return_forecast(TargetReturnForecast(; kw..., cv = KFold(; n_folds = 5),
                                                   warmup = InSampleWarmup()), rd, csfm)
        @test ins.calib == cvn.calib == xcv.calib
        @test isequal(ins.mu, cvn.mu) && isequal(xcv.mu, cvn.mu)
        # Above the threshold the warm-up does not act.
        k3 = (; kw..., cv = KFold(; n_folds = 3))
        @test return_forecast(TargetReturnForecast(; k3..., warmup = InSampleWarmup()), rd,
                              csfm).calib ==
              return_forecast(TargetReturnForecast(; k3...), rd, csfm).calib
        # Each method of the verb, on the flattened samples.
        Sf, yf, ok = PO.target_forecast_samples(permutedims(cat(a[1:3, :], b[1:3, :];
                                                                dims = 3), (2, 3, 1)),
                                                eps[2:4, :], ones(3, 3), 3)
        rfe = TargetReturnForecast(; kw...)
        model = PO.target_forecast_fit(rfe, Sf, yf, ok)
        @test all(isnan, PO.target_forecast_warmup(NaNWarmup(), rfe, model, Sf, yf, ok))
        @test PO.target_forecast_warmup(InSampleWarmup(), rfe, model, Sf, yf, ok) ≈
              Sf * (Sf \ yf)
    end

    @testset "The prequential calibration reads the forecast published at each observation (#1575)" begin
        @test TargetReturnForecast(; scores = ds).cv === PrequentialCalibration()
        # The panel: 4 observations, 3 assets, 2 Descriptors, and the target of each
        # observation matures one row later, so 3 observations matured. Observation 1 has no
        # matured row before it. Observation 2 reads the fit on observation 1, and
        # observation 3 the fit on observations 1 and 2.
        A = [vec(transpose(a[1:3, :])) vec(transpose(b[1:3, :]))]
        y = vec(transpose(eps[2:4, :]))
        Sf, yf, ok = PO.target_forecast_samples(permutedims(cat(a[1:3, :], b[1:3, :];
                                                                dims = 3), (2, 3, 1)),
                                                eps[2:4, :], ones(3, 3), 3)
        rfe = TargetReturnForecast(; scores = ds, target_outlier = nothing, decay = 0.5,
                                   min_obs = 1)
        p = PO.target_forecast_uncalibrated(rfe.cv, rfe, nothing, Sf, yf, ok, 3, nothing)
        @test all(isnan, p[1:3])
        # One observation of 3 samples fits 2 coefficients.
        @test p[4:6] ≈ A[4:6, :] * (A[1:3, :] \ y[1:3])
        @test p[7:9] ≈ A[7:9, :] * (A[1:6, :] \ y[1:6])
        # The calibration regresses on those predictions, and the forecast reads the model
        # fitted on every matured sample.
        rf = return_forecast(rfe, rd, csfm)
        P = permutedims(reshape(p, 3, 3))
        @test rf.calib ≈
              PO.target_forecast_calibration(P, PO.forward_mean_returns(eps, 1, 1), vs,
                                             ones(4, 3), 0.5, 1)
        @test isfinite(rf.calib)
        @test isa(rf.model, NormalEquationsFit)
        @test rf.mu ≈ rf.calib .* ([a[4, :] b[4, :]] * (A \ y))
    end

    @testset "A prequential prediction reads no later observation, and the fold equals the refit (#1575)" begin
        rng = StableRNG(1575)
        T, N, K = 40, 12, 3
        Sf = randn(rng, T * N, K)
        yf = Sf * [0.3, -0.2, 0.1] .+ randn(rng, T * N)
        ok = rand(rng, T * N) .> 0.1
        @testset "g = $(g)" for g in (1, 3)
            p = PO.target_forecast_prequential(LinearModel(), g, Sf, yf, ok, N)
            # Each observation t reads the least squares fit on the observations up to t - g.
            for t in (g + 1, 20, T)
                idx = findall(ok[1:((t - g) * N)])
                js = filter(j -> ok[j], PO.target_forecast_row(t, N))
                @test p[js] ≈ Sf[js, :] * (Sf[idx, :] \ yf[idx])
            end
            @test all(isnan, p[1:(g * N)])
            @test all(isnan, p[.!ok])
            @test all(isfinite, p[((g * N) + 1):end][ok[((g * N) + 1):end]])
            # A new observation leaves every earlier prediction as it stands, to the last bit.
            n = 25 * N
            @test isequal(PO.target_forecast_prequential(LinearModel(), g, Sf[1:n, :],
                                                         yf[1:n], ok[1:n], N), p[1:n])
            # The target of observation 30 matures at 30 + g, so a change of it moves no
            # prediction before 30 + g, and moves the prediction at 30 + g.
            y2 = copy(yf)
            y2[PO.target_forecast_row(30, N)] .+= 10
            p2 = PO.target_forecast_prequential(LinearModel(), g, Sf, y2, ok, N)
            m = (29 + g) * N
            @test isequal(p2[1:m], p[1:m])
            @test !isequal(p2[(m + 1):end], p[(m + 1):end])
            # Another regression target fits again at each observation, and agrees with the
            # fold.
            q = PO.target_forecast_prequential(LinearModel(;
                                                           kwargs = (;
                                                                     dropcollinear = true)),
                                               g, Sf, yf, ok, N)
            @test isequal(isnan.(q), isnan.(p))
            f = isfinite.(p)
            @test isapprox(q[f], p[f]; rtol = 1e-13, norm = x -> maximum(abs, x))
        end
        @testset "The model of the latest observation is the end of the fold" begin
            # The normal equations of every valid sample, added one sample at a time.
            function normal(S, y)
                XtX, Xty = zeros(size(S, 2), size(S, 2)), zeros(size(S, 2))
                n = PO.normal_equations_add!(XtX, Xty, S, y, ok, eachindex(ok))
                return NormalEquationsFit(XtX, Xty, n)
            end
            m = normal(Sf, yf)
            idx = findall(ok)
            @test m.n == length(idx)
            @test PO.StatsAPI.coef(m) ≈ Sf[idx, :] \ yf[idx]
            # One more observation, a copy of the first, reads the model of the whole fold.
            pe = PO.target_forecast_prequential(LinearModel(), 1, [Sf; Sf[1:N, :]],
                                                [yf; yf[1:N]], [ok; ok[1:N]], N)
            js = findall(ok[1:N])
            @test pe[T * N .+ js] ≈ PO.StatsAPI.predict(m, Sf[js, :])
            # A collinear column takes a zero coefficient, as GLM gives it.
            Sc = [Sf[:, 1:2] Sf[:, 1]]
            mc = normal(Sc, yf)
            gc = PO.StatsAPI.fit(LinearModel(), Sc[idx, :], yf[idx])
            @test PO.StatsAPI.coef(mc) ≈ PO.StatsAPI.coef(gc)
            @test iszero(PO.StatsAPI.coef(mc)[3])
            # The prequential rule with a LinearModel of no keyword argument folds its fit
            # (#1581). A target with keyword arguments, and another rule, fit through GLM.
            gk = LinearModel(; kwargs = (; dropcollinear = true))
            @test PO.target_forecast_folds(PrequentialCalibration(), LinearModel())
            @test !PO.target_forecast_folds(PrequentialCalibration(), gk)
            @test !PO.target_forecast_folds(KFold(), LinearModel())
        end
        @testset "The number type comes from the data" begin
            # The fold adds BigFloat samples to BigFloat sums (#1581).
            n = 5 * N
            XtX, Xty = zeros(BigFloat, K, K), zeros(BigFloat, K)
            m = PO.normal_equations_add!(XtX, Xty, big.(Sf[1:n, :]), big.(yf[1:n]), ok[1:n],
                                         1:n)
            @test eltype(PO.StatsAPI.coef(NormalEquationsFit(XtX, Xty, m))) == BigFloat
            mb = NormalEquationsFit(big.([2.0 0.0; 0.0 4.0]), big.([2.0, 2.0]), 3)
            @test eltype(PO.StatsAPI.coef(mb)) == BigFloat
        end
        @testset "The normal equations refuse a wrong shape and a negative count" begin
            @test_throws DimensionMismatch NormalEquationsFit(zeros(2, 3), zeros(2), 1)
            @test_throws DimensionMismatch NormalEquationsFit(zeros(2, 2), zeros(3), 1)
            @test_throws DomainError NormalEquationsFit(zeros(2, 2), zeros(2), -1)
            # No sample gives a zero rank and zero coefficients.
            @test iszero(PO.StatsAPI.coef(NormalEquationsFit(zeros(2, 2), zeros(2), 0)))
            @test PO.target_forecast_observations(trues(6), 0) == 0
        end
    end

    @testset "The intercept appends a column of ones to every design" begin
        # #1419: the fit, the out-of-fold fits and the latest prediction all read the constant.
        rf = return_forecast(TargetReturnForecast(; scores = ds, target_outlier = nothing,
                                                  calibrate = false, intercept = true), rd,
                             csfm)
        Sf = [vec(transpose(a[1:3, :])) vec(transpose(b[1:3, :])) ones(9)]
        yf = vec(transpose(eps[2:4, :]))
        coef = Sf \ yf
        @test PortfolioOptimisers.StatsAPI.coef(rf.model) ≈ coef
        @test rf.mu ≈ [a[4, :] b[4, :] ones(3)] * coef
        @test !TargetReturnForecast(; scores = ds).intercept
        rfc = return_forecast(TargetReturnForecast(; scores = ds, target_outlier = nothing,
                                                   decay = 0.5, min_obs = 1,
                                                   cv = KFold(; n_folds = 3),
                                                   intercept = true), rd, csfm)
        # The out-of-fold predictions of the first fold come from a model fitted on the other
        # two, and they read the constant too.
        p = PO.target_forecast_uncalibrated(KFold(; n_folds = 3),
                                            TargetReturnForecast(; scores = ds,
                                                                 intercept = true), nothing,
                                            Sf, yf, trues(9), 3, nothing)
        @test p[1:3] ≈ Sf[1:3, :] * (Sf[4:9, :] \ yf[4:9])
        @test isfinite(rfc.calib)
        @test rfc.mu ≈ rfc.calib .* rf.mu
        # #1886: every fit names the last column, the column of ones, to the target. An
        # elastic net at a strength that zeroes both slopes keeps the intercept at the mean of
        # the target it fits: in the fit of every sample, in the out-of-fold fits, and in the
        # prequential fits.
        big = ElasticNet(; strength = PO.FixedStrength(; gamma = 1e8))
        ebig = TargetReturnForecast(; scores = ds, target_outlier = nothing, target = big,
                                    calibrate = false, intercept = true)
        @test PO.target_forecast_target(ebig, Sf).intercept_col == 3
        @test PO.target_forecast_target(TargetReturnForecast(; scores = ds, target = big),
                                        Sf) === big
        re = return_forecast(ebig, rd, csfm)
        @test PortfolioOptimisers.StatsAPI.coef(re.model) ≈ [0, 0, mean(yf)]
        @test re.mu ≈ fill(mean(yf), 3)
        pk = PO.target_forecast_uncalibrated(KFold(; n_folds = 3), ebig, nothing, Sf, yf,
                                             trues(9), 3, nothing)
        @test pk[1:3] ≈ fill(mean(yf[4:9]), 3)
        pq = PO.target_forecast_uncalibrated(PrequentialCalibration(), ebig, nothing, Sf,
                                             yf, trues(9), 3, nothing)
        @test all(isnan, pq[1:3])
        @test pq[4:6] ≈ fill(mean(yf[1:3]), 3) && pq[7:9] ≈ fill(mean(yf[1:6]), 3)
    end

    @testset "A sample set with no valid pair fits nothing" begin
        rf = return_forecast(TargetReturnForecast(; scores = ds, target_outlier = nothing,
                                                  calibrate = false, horizon = 9), rd, csfm)
        @test isnothing(rf.model)
        @test all(isnan, rf.mu)
        @test isnan(rf.calib)
    end

    @testset "The helpers state the variances, the layout, the latest row and the scale" begin
        @test isnothing(PO.target_forecast_variances(IdiosyncraticReturnUnit(), csfm,
                                                     false))
        @test PO.target_forecast_variances(IdiosyncraticReturnUnit(), csfm, true) == vs
        @test PO.target_forecast_variances(IdiosyncraticSharpeUnit(), csfm, false) == vs
        @test PO.target_forecast_paths(PooledPathCalibration(), [1.0, 2.0, 3.0, 4.0], 2,
                                       2) == [1.0 2.0; 3.0 4.0]
        @test isnothing(PO.target_forecast_latest_variances(nothing))
        @test PO.target_forecast_latest_variances([1.0 2.0; 3.0 4.0]) == [3.0 4.0]
        @test all(isnan, PO.target_forecast_latest(nothing, reshape([1.0, 2.0], 2, 1, 1)))
        @test PO.target_forecast_multiplier(false, NaN) == 1
        @test PO.target_forecast_multiplier(true, 2.5) == 2.5
        S = reshape([1.0, NaN, 2.0, 3.0], 2, 2, 1)
        Sf, yf, ok = PO.target_forecast_samples(S, [0.1 0.2], [1.0 1.0], 1)
        @test ok == [true, false]
        @test isequal(Sf, [1.0 2.0; NaN 3.0])
        @test yf == [0.1, 0.2]
        @test isnothing(PO.target_forecast_fit(TargetReturnForecast(; scores = ds), Sf, yf,
                                               falses(2)))
    end

    @testset "A scheme that tests a sample more than once pools its test paths (#2967)" begin
        @test TargetReturnForecast(; scores = ds).paths === PooledPathCalibration()
        rng = StableRNG(2967)
        T, N, nt = 11, 4, 10
        A, B = randn(rng, T, N), randn(rng, T, N)
        E = 0.3 .* vcat(zeros(1, N), A[1:nt, :]) .+ 0.5 .* randn(rng, T, N)
        V = 0.02 .+ 0.05 .* rand(rng, T, N)
        rdp, blk, dsp = forecast_fit_panel(A, B, E, V)
        kw = (; scores = dsp, target_outlier = nothing, decay = 0.8, min_obs = 1)
        S = [vec(transpose(A[1:nt, :])) vec(transpose(B[1:nt, :]))]
        y = vec(transpose(E[2:T, :]))
        M = nt * N
        rdm = ReturnsResult(; nx = ["sample"], X = zeros(M, 1))
        # The predictions of each sample, one for each split that tests it, from the split
        # itself and a least squares solve. The helpers declare their locals, because the
        # test set around them holds `a` and `b`.
        function sample_predictions(cv)
            local fld, q, b
            fld = split(cv, rdm)
            q = [Float64[] for _ in 1:M]
            for (tr, te) in zip(fld.train_idx, fld.test_idx)
                b = S[tr, :] \ y[tr]
                for j in reduce(vcat, te)
                    push!(q[j], sum(S[j, :] .* b))
                end
            end
            return q
        end
        # The slope by the sums over every prediction, written out.
        function pooled_slope(q, g = ones(T, N))
            local a, c, es, s
            a, c = 0.0, 0.0
            for t in 1:nt
                es = [(i, x) for i in 1:N for x in q[(t - 1) * N + i]]
                if length(unique(first.(es))) < 2
                    continue
                end
                s = sum(1 / V[t, i] for (i, _) in es) / length(es)
                a = 0.8 * a + 0.2 * sum((g[t, i] * x)^2 / V[t, i] / s for (i, x) in es)
                c = 0.8 * c +
                    0.2 * sum(g[t, i] * x * E[t + 1, i] / V[t, i] / s for (i, x) in es)
            end
            return c / (a * (1 + 1e-6))
        end
        sorted_predictions(ps) = [sort(filter(!isnan, [p[j] for p in ps])) for j in 1:M]
        fit_uncalibrated(cv) = PO.target_forecast_uncalibrated(cv,
                                                               TargetReturnForecast(;
                                                                                    kw...),
                                                               nothing, S, y, trues(M), N,
                                                               nothing)
        # Each sample is tested on three paths.
        ccv = CombinatorialCrossValidation(; n_folds = 4, n_test_folds = 2)
        # Windows of 24 of the 40 samples overlap, so the count varies between the samples.
        mrc = MultipleRandomised(IndexWalkForward(8, 4); subset_size = 1, n_subsets = 5,
                                 window_size = 24, seed = 7)
        # The purge and the embargo take samples from the training folds alone.
        pcv = CombinatorialCrossValidation(; n_folds = 4, n_test_folds = 2, purged_size = 1,
                                           embargo_size = 1)
        @test all(==(3), length.(sample_predictions(pcv)))
        @test !isequal(fit_uncalibrated(pcv), fit_uncalibrated(ccv))
        @testset "$(nameof(typeof(cv))) $i" for (i, cv) in enumerate((ccv, pcv, mrc))
            q = sample_predictions(cv)
            @test maximum(length, q) > 1
            ps = fit_uncalibrated(cv)
            @test isa(ps, PO.VecVecNum)
            @test all(isapprox.(sorted_predictions(ps), sort.(q); rtol = 1e-8))
            rf = return_forecast(TargetReturnForecast(; kw..., cv = cv), rdp, blk)
            @test rf.calib ≈ pooled_slope(q) rtol = 1e-8
            @test rf.mu ≈ rf.calib .* ([A[T, :] B[T, :]] * (S \ y)) rtol = 1e-8
            # The mean rule reads each tested sample once.
            rm = return_forecast(TargetReturnForecast(; kw..., cv = cv,
                                                      paths = MeanPathCalibration()), rdp,
                                 blk)
            qm = [isempty(x) ? x : [mean(x)] for x in q]
            @test rm.calib ≈ pooled_slope(qm) rtol = 1e-8
            @test !isapprox(rm.calib, rf.calib; rtol = 1e-6)
        end
        q = sample_predictions(ccv)
        @test all(==(3), length.(q))

        @testset "Both rules on a scheme worked by hand" begin
            # One score `x`, two assets, three matured observations, and one fold for each
            # observation. Observation t has the target `t x`, so a model that trains on fold
            # t alone has the slope t. Each split trains on one fold and tests the other two:
            # observation 1 reads the slopes 3 and 2, observation 2 reads 3 and 1, and
            # observation 3 reads 2 and 1. The sums of `x^2` are 5, 5 and 2, and the decay of
            # one half weighs the observations 1 : 2 : 4.
            #   pooled: a = 5 * 13 + 2 * 5 * 10 + 4 * 2 * 5 = 205
            #           c = 5 * 1 * 5 + 2 * 5 * 2 * 4 + 4 * 2 * 3 * 3 = 177
            #   mean:   a = 5 * 2.5^2 + 2 * 5 * 2^2 + 4 * 2 * 1.5^2 = 89.25, c = 177 / 2
            x = [1.0 2.0; 2.0 1.0; 1.0 1.0; 1.0 1.0]
            e = [0.0 0.0; 1.0 2.0; 4.0 2.0; 3.0 3.0]
            rdh, bh, _ = forecast_fit_panel(x, x, e, ones(4, 2))
            dh = DescriptorScores(; descriptors = [Passthrough(; field = "a")],
                                  outlier = nothing, scoring = nothing)
            kh = (; scores = dh, target_outlier = nothing, decay = 0.5, min_obs = 1,
                  cv = CombinatorialCrossValidation(; n_folds = 3, n_test_folds = 2))
            for (rule, k) in ((PooledPathCalibration(), 177 / 205),
                              (MeanPathCalibration(), 88.5 / 89.25))
                rf = return_forecast(TargetReturnForecast(; kh..., paths = rule), rdh, bh)
                @test rf.calib ≈ k / (1 + 1e-6) rtol = 1e-10
                # The fit on every sample has the slope 21 / 12.
                @test rf.mu ≈ fill(rf.calib * 1.75, 2) rtol = 1e-10
            end
        end

        @testset "The slope on the mean is never the smaller one under equal counts" begin
            # The two rules share the cross product, and the square of a mean is at most the
            # mean of the squares. The slope of either sign keeps the order.
            for s in 1:20, sgn in (-1, 1)
                r = StableRNG(s)
                Ps = [randn(r, nt, N) for _ in 1:3]
                F = sgn .* sum(Ps) .+ randn(r, nt, N)
                flat = [vec(permutedims(P)) for P in Ps]
                k = [PO.target_forecast_calibration(PO.target_forecast_paths(rule, flat, nt,
                                                                             N), F, V,
                                                    ones(nt, N), 0.8, 1)
                     for rule in (PooledPathCalibration(), MeanPathCalibration())]
                @test sign(k[1]) == sign(k[2])
                @test abs(k[2]) >= abs(k[1])
            end
        end

        @testset "The mean reads the finite predictions of a sample alone" begin
            pa, pb = [1.0, NaN, NaN, Inf], [3.0, 2.0, NaN, 1.0]
            @test isequal(PO.target_forecast_paths(MeanPathCalibration(), [pa, pb], 2, 2),
                          [2.0 2.0; NaN 1.0])
            p32 = PO.target_forecast_paths(MeanPathCalibration(),
                                           [Float32[1, 2], Float32[2, 4]], 1, 2)
            @test p32 == Float32[1.5 3] && eltype(p32) == Float32
        end

        @testset "The Sharpe unit converts each path" begin
            g = sqrt.(V)
            y .= vec(transpose(E[2:T, :] ./ g[1:nt, :]))
            rf = return_forecast(TargetReturnForecast(; kw..., cv = ccv,
                                                      unit = IdiosyncraticSharpeUnit()),
                                 rdp, blk)
            @test rf.calib ≈ pooled_slope(sample_predictions(ccv), g) rtol = 1e-8
            y .= vec(transpose(E[2:T, :]))
        end

        @testset "A scheme that tests each sample once keeps its values to the last bit" begin
            # The loop of the release before #2967.
            function one_path(cv)
                local fld, p
                fld = split(cv, rdm)
                p = fill(NaN, M)
                for (tr, te) in zip(fld.train_idx, fld.test_idx)
                    p[te] = PO.StatsAPI.predict(PO.StatsAPI.fit(LinearModel(), S[tr, :],
                                                                y[tr]), S[te, :])
                end
                return p
            end
            for cv in (KFold(; n_folds = 5),
                       KFold(; n_folds = 4, purged_size = 1, embargo_size = 1),
                       IndexWalkForward(12, 4))
                p = fit_uncalibrated(cv)
                @test isa(p, Vector{Float64})
                @test isequal(p, one_path(cv))
                fits = [return_forecast(TargetReturnForecast(; kw..., cv = cv,
                                                             paths = rule), rdp, blk)
                        for rule in (PooledPathCalibration(), MeanPathCalibration())]
                @test isequal(fits[1].calib, fits[2].calib)
                @test isequal(fits[1].mu, fits[2].mu)
            end
            # One test fold for each split is a K-fold.
            c1 = CombinatorialCrossValidation(; n_folds = 5, n_test_folds = 1)
            @test isequal(fit_uncalibrated(c1), fit_uncalibrated(KFold(; n_folds = 5)))
            @test return_forecast(TargetReturnForecast(; kw..., cv = c1), rdp, blk).calib ==
                  return_forecast(TargetReturnForecast(; kw..., cv = KFold(; n_folds = 5)),
                                  rdp, blk).calib
        end

        @testset "The warm-up ends when the folds of the scheme fit the samples" begin
            samples(m) = ReturnsResult(; nx = ["sample"], X = zeros(m, 1))
            first_fit(cv) = findfirst(m -> PO.calibrates_out_of_fold(cv, samples(m)), 1:60)
            # The default scheme has 45 splits and 10 folds, so 40 samples are enough.
            dcv = CombinatorialCrossValidation()
            @test isfinite(return_forecast(TargetReturnForecast(; kw..., cv = dcv), rdp,
                                           blk).calib)
            # Nineteen samples are fewer than two for each of the ten folds.
            p = PO.target_forecast_uncalibrated(dcv, TargetReturnForecast(; kw...), nothing,
                                                S, y, [j <= 19 for j in 1:M], N, nothing)
            @test length(p) == M && all(isnan, p)
            half(rd) = max(2, div(size(rd.X, 1), 2))
            randomised(; w = nothing) = MultipleRandomised(IndexWalkForward(8, 4);
                                                           subset_size = 1, n_subsets = 2,
                                                           window_size = w, seed = 7)
            for (cv, m) in
                ((KFold(; n_folds = 5), 10), (KFold(; n_folds = 10, purged_size = 1), 20),
                 (KFold(; n_folds = 10, purged_size = 1, embargo_size = 1), 30), (ccv, 8),
                 (pcv, 12),
                 # A training fold between two test folds loses the purge on both sides.
                 (CombinatorialCrossValidation(; n_folds = 4, n_test_folds = 3,
                                               purged_size = 1), 12),
                 (IndexWalkForward(6, 1), 7), (IndexWalkForward(6, 4), 10),
                 (IndexWalkForward(6, 4; reduce_test = true), 7),
                 (OnlineIndexWalkForward(6, 4), 10), (HindsightSplit(; start = 5), 5),
                 (mrc, 24), (randomised(), 12), (randomised(; w = 0.5), 23),
                 (randomised(; w = half), 24))
                @test first_fit(cv) == m
                # The scheme splits at that count, and every fold trains on a sample.
                @test all(!isempty, split(cv, samples(m)).train_idx)
            end
            # A scheme of a caller with no method of its own needs two samples for each split.
            fallback(m) = invoke(PO.calibrates_out_of_fold,
                                 Tuple{PO.AbstractCrossValidationEstimator, ReturnsResult},
                                 HeldScheme(KFold(; n_folds = 5)), samples(m))
            @test !fallback(9) && fallback(10)
            # A window longer than the samples is a wait, and one too short to split is not.
            @test !PO.calibrates_out_of_fold(randomised(; w = rd -> 99), samples(40))
            @test_throws DomainError fit_uncalibrated(randomised(; w = 6))
            # No sample cures a function that asks for a window of one sample.
            @test_throws DomainError PO.calibrates_out_of_fold(randomised(; w = rd -> 1),
                                                               samples(40))
        end

        @testset "A purge that empties a training set gives no slope" begin
            # Three of the four folds test each split. The purge takes one sample at each end
            # of the training fold, so a fold of two samples leaves none to train on. The
            # folds hold two samples from 8 to 11 samples, and three from 12.
            cv = CombinatorialCrossValidation(; n_folds = 4, n_test_folds = 3,
                                              purged_size = 1)
            for (T4, finite) in ((5, false), (6, false), (7, true))
                x = [1.0 + mod(3t + 2i, 5) for t in 1:T4, i in 1:2]
                e = [0.3 * mod(t * i, 4) - 0.2 for t in 1:T4, i in 1:2]
                rd4, b4, _ = forecast_fit_panel(x, x, e, ones(T4, 2))
                d4 = DescriptorScores(; descriptors = [Passthrough(; field = "a")],
                                      outlier = nothing, scoring = nothing)
                fit4(c) = return_forecast(TargetReturnForecast(; scores = d4,
                                                               target_outlier = nothing,
                                                               decay = 0.5, min_obs = 1,
                                                               cv = c), rd4, b4).calib
                # The panel has `2 (T4 - 1)` samples: 8, 10 and 12.
                smp4 = ReturnsResult(; nx = ["sample"], X = zeros(2 * (T4 - 1), 1))
                @test any(isempty, split(cv, smp4).train_idx) == !finite
                @test isfinite(fit4(cv)) == finite
                # The same folds with no purge give a slope at every count.
                @test isfinite(fit4(CombinatorialCrossValidation(; n_folds = 4,
                                                                 n_test_folds = 3)))
            end
        end

        @testset "A walk-forward with a small test window worked by hand" begin
            # The hand panel above: observation t has the target `t x`. A window of two
            # samples trains, and the next sample is the test. The samples 3 to 6 read the
            # models of the samples 1:2, 2:3, 3:4 and 4:5, with the slopes 1, 3 / 2, 2 and
            # 5 / 2, so they predict 2, 1.5, 2 and 2.5. Their targets are 4, 2, 3 and 3.
            #   a = 2 * (2^2 + 1.5^2) + 4 * (2^2 + 2.5^2) = 53.5
            #   c = 2 * (2 * 4 + 1.5 * 2) + 4 * (2 * 3 + 2.5 * 3) = 76
            x = [1.0 2.0; 2.0 1.0; 1.0 1.0; 1.0 1.0]
            e = [0.0 0.0; 1.0 2.0; 4.0 2.0; 3.0 3.0]
            rdh, bh, _ = forecast_fit_panel(x, x, e, ones(4, 2))
            dh = DescriptorScores(; descriptors = [Passthrough(; field = "a")],
                                  outlier = nothing, scoring = nothing)
            kh = (; scores = dh, target_outlier = nothing, decay = 0.5, min_obs = 1)
            hand(cv; w = NaNWarmup()) = return_forecast(TargetReturnForecast(; kh...,
                                                                             cv = cv,
                                                                             warmup = w),
                                                        rdh, bh)
            rf = hand(IndexWalkForward(2, 1))
            @test rf.calib ≈ 76 / 53.5 / (1 + 1e-6) rtol = 1e-10
            @test rf.mu ≈ fill(rf.calib * 1.75, 2) rtol = 1e-10
            # A `MultipleRandomised` scheme can hold an online walk-forward, which expands.
            online = MultipleRandomised(OnlineIndexWalkForward(2, 1); subset_size = 1,
                                        n_subsets = 2)
            @test hand(online).calib ≈
                  hand(IndexWalkForward(2, 1; expand_train = true)).calib rtol = 1e-10
            # A window that the six samples do not fill is a warm-up and not an error.
            for tr in (6, 7)
                @test isnan(hand(IndexWalkForward(tr, 1)).calib)
                @test hand(IndexWalkForward(tr, 1); w = InSampleWarmup()).calib ==
                      hand(nothing).calib
            end
            # Under a scheme that cuts at dates, observation 2 reads the model of the two
            # samples of observation 1, and observation 3 the one of observation 2. The
            # slopes are 1 and 2, so the predictions are 2, 1, 2 and 2.
            #   a = 2 * (2^2 + 1^2) + 4 * (2^2 + 2^2) = 42
            #   c = 2 * (2 * 4 + 1 * 2) + 4 * (2 * 3 + 2 * 3) = 68
            days = collect(Date(2026, 1, 5):Day(1):Date(2026, 1, 8))
            rdt = PO.rebuild_struct(rdh, (; ts = days))
            dwf = DateWalkForward(1, 1; reduce_test = true)
            rf = return_forecast(TargetReturnForecast(; kh..., cv = dwf), rdt, bh)
            @test rf.calib ≈ 68 / 42 / (1 + 1e-6) rtol = 1e-10
            @test rf.mu ≈ fill(rf.calib * 1.75, 2) rtol = 1e-10
        end

        @testset "A scheme that cuts at dates cuts between the observations" begin
            days = collect(Date(2026, 1, 5):Day(1):Date(2026, 1, 15))
            dated(cv, ok = trues(M), ts = days) = PO.calibration_folds(cv, Float64, ok, N,
                                                                       ts)
            rdt = PO.rebuild_struct(rdp, (; ts = days))
            fit_dated(cv, rd = rdt) = return_forecast(TargetReturnForecast(; kw...,
                                                                           cv = cv), rd,
                                                      blk)
            daily(tr, te; k...) = DateWalkForward(tr, te; reduce_test = true, k...)
            # With every sample valid and one date for each day, the sizes and the purge of
            # `N` samples state the same folds.
            for (d, i) in ((daily(3, 2), IndexWalkForward(3N, 2N; reduce_test = true)),
                           (daily(4, 1; purged_size = 1),
                            IndexWalkForward(4N, N; reduce_test = true, purged_size = N)),
                           (daily(3, 2; expand_train = true),
                            IndexWalkForward(3N, 2N; reduce_test = true, expand_train = true)))
                rfd, rfi = fit_dated(d), fit_dated(i)
                @test isfinite(rfd.calib)
                @test rfd.calib ≈ rfi.calib rtol = 1e-12
                @test rfd.mu ≈ rfi.mu rtol = 1e-12
            end
            online = MultipleRandomised(OnlineDateWalkForward(3, 2; reduce_test = true);
                                        subset_size = 1, n_subsets = 2)
            @test fit_dated(online).calib ≈
                  fit_dated(daily(3, 2; expand_train = true)).calib rtol = 1e-10
            # The scheme of the samples reads no timestamp.
            i = IndexWalkForward(3N, 2N)
            @test fit_dated(i).calib == fit_dated(i, rdp).calib

            # Calendar weeks over dates with gaps. The weeks hold 3, 2, 4 and 1 of the ten
            # matured observations.
            weeks = Date(2026, 1, 5) .+ Day.([0, 1, 3, 7, 9, 14, 15, 16, 18, 21, 22])
            weekly = DateWalkForward(1, 1; period = Week(1), reduce_test = true)
            obs(r) = ((first(r) - 1) * N + 1):(last(r) * N)
            @test dated(weekly, trues(M), weeks) ==
                  (obs.([1:3, 4:5, 6:9]), obs.([4:5, 6:9, 10:10]))
            # An observation with no valid sample leaves its fold. The samples of
            # observations 1 to 3 are not valid, so the first fold trains on none, and only
            # one sample of observation 6 is.
            ok = [j > 3N && (j <= 5N + 1 || j > 6N) for j in 1:M]
            tr, te = dated(weekly, ok, weeks)
            pos = cumsum(ok)
            valid(r) = [pos[j] for j in obs(r) if ok[j]]
            @test tr == valid.([4:5, 6:9]) && te == valid.([6:9, 10:10])
            # No fold is left when no fold trains and tests on a valid sample.
            @test isnothing(dated(weekly, [j > 9N for j in 1:M], weeks))
            # Too few dates for one fold is a warm-up.
            @test isnothing(dated(daily(20, 1)))
            @test isnan(fit_dated(daily(20, 1)).calib)
            # A window on a random start holds whole observations.
            mrd = MultipleRandomised(daily(2, 1); subset_size = 1, n_subsets = 3,
                                     window_size = 6, seed = 7)
            tr, te = dated(mrd)
            @test all(r -> mod1(first(r), N) == 1 && mod(last(r), N) == 0, vcat(tr, te))
            @test isfinite(fit_dated(mrd).calib)

            # Timestamps out of order give no schedule, so the scheme refuses them.
            @test_throws ArgumentError dated(weekly, trues(M), reverse(weeks))

            # A scheme of a caller states that it cuts at dates.
            @test fit_dated(HeldScheme(daily(3, 2))).calib == fit_dated(daily(3, 2)).calib
            @test isnothing(dated(HeldScheme(daily(20, 1))))
            @test !PO.splits_by_date(KFold())

            # A closure of two weeks leaves the fold that tests the first week after it with
            # no training observation. A backtest refuses the fold. A calibration cannot,
            # because no later observation removes it, so it keeps the other folds.
            gap = Date(2026, 1, 5) .+ Day.([0, 1, 3, 7, 9, 28, 29, 31, 35, 36, 37])
            closed = ReturnsResult(; nx = ["sample"], X = zeros(10, 1), ts = gap[1:10])
            @test_throws PO.IsEmptyError split(weekly, closed)
            @test dated(weekly, trues(M), gap) == (obs.([1:3, 6:8]), obs.([4:5, 9:10]))
            @test isfinite(fit_dated(weekly, PO.rebuild_struct(rdp, (; ts = gap))).calib)
            # The slope does not go away on the first dates after the closure.
            @test [isnothing(dated(weekly, trues(t * N), gap)) for t in 2:10] ==
                  [t < 4 for t in 2:10]
            # A closure that leaves no fold is a wait. A purge that leaves none is an error,
            # because more dates do not cure it.
            @test isnothing(dated(weekly, trues(2N), gap[[1, 6]]))
            purged = DateWalkForward(1, 1; period = Week(1), reduce_test = true,
                                     purged_size = 9)
            @test_throws PO.IsEmptyError dated(purged, trues(M), weeks)
            purged = MultipleRandomised(OnlineDateWalkForward(1, 1; period = Week(1),
                                                              reduce_test = true,
                                                              purged_size = 9);
                                        subset_size = 1, n_subsets = 2)
            @test_throws PO.IsEmptyError dated(purged, trues(M), weeks)

            # A block that is shorter than the returns data reads the dates of its own rows.
            v = 5:T
            sub = PO.port_opt_view(PO.rebuild_struct(rdp, (; ts = weeks)), v, :)
            bs = CrossSectionalFactorModel(; M = blk.M, b = blk.b,
                                           csr = CrossSectionalRegression(;
                                                                          f = blk.csr.f[v,
                                                                                        :],
                                                                          eps = blk.csr.eps[v,
                                                                                            :],
                                                                          n = blk.csr.n[v]),
                                           vs = blk.vs[v, :])
            fb = TargetReturnForecast(; kw..., cv = weekly, whole_history = false)
            whole = return_forecast(fb, PO.rebuild_struct(rdp, (; ts = weeks)), bs)
            @test isfinite(whole.calib)
            @test whole.calib == return_forecast(fb, sub, bs).calib

            @test PO.forecast_timestamps(fb, weeks) === weeks
            for rfe in (TargetReturnForecast(; kw..., cv = weekly, calibrate = false),
                        TargetReturnForecast(; kw..., cv = i), TargetReturnForecast(; kw...),
                        nothing)
                @test isnothing(PO.forecast_timestamps(rfe, weeks))
            end
            err = try
                fit_dated(weekly, rdp)
            catch e
                e
            end
            @test isa(err, PO.IsNothingError)
            @test occursin("carries no timestamps `ts`", sprint(showerror, err))
        end

        @testset "A window of dates calibrates when one window has a fold" begin
            weeks = Date(2026, 1, 5) .+ Day.([0, 1, 3, 7, 9, 14, 15, 16, 18, 21, 22])
            smp = ReturnsResult(; nx = ["sample"], X = zeros(10, 1), ts = weeks[1:10])
            obs(r) = ((first(r) - 1) * N + 1):(last(r) * N)
            weekly(p) = DateWalkForward(1, 1; period = Week(1), reduce_test = true,
                                        purged_size = p)
            # Of the windows of four rows, those that start at the rows 6 and 7 hold one date
            # of the schedule and no fold. With a purge of two rows, the window that starts at
            # row 4 has an empty training window.
            window(s) = PO.port_opt_view(smp, s:(s + 3), :)
            @test [n_splits(weekly(0), window(s)) for s in 1:7] == [1, 1, 1, 1, 1, 0, 0]
            @test_throws PO.IsEmptyError n_splits(weekly(2), window(4))
            folds(cv, t = 10; ok = trues(t * N)) = PO.calibration_folds(cv, Float64, ok, N,
                                                                        weeks)
            function window_folds(p, s)
                f = split(weekly(p), window(s))
                return [obs(r .+ (s - 1)) for r in f.train_idx],
                       [obs(r .+ (s - 1)) for r in f.test_idx]
            end
            randomised(p, w, m = 2; k...) = MultipleRandomised(weekly(p); subset_size = 1,
                                                               n_subsets = m,
                                                               window_size = w, k...)
            # A count, a fraction and a function that give the same count are one scheme.
            for w in (4, FractionOf(0.4), rd -> 4), p in (0, 2)
                good = filter(s -> PO.calibrates_out_of_fold(weekly(p), window(s)), 1:7)
                @test good == (p == 0 ? [1, 2, 3, 4, 5] : [1, 2, 3, 5])
                fits = [window_folds(p, s) for s in good]
                seen = Set{Tuple{Bool, Bool}}()
                for seed in 1:100
                    # The draw does not read the walk-forward, so this scheme has its windows.
                    fld = split(MultipleRandomised(IndexWalkForward(1, 1); subset_size = 1,
                                                   n_subsets = 2, window_size = w,
                                                   seed = seed), smp)
                    starts = [first(fld.train_idx[findfirst(==(i), fld.path_ids)])
                              for i in 1:2]
                    cv = randomised(p, w; seed = seed)
                    @test PO.calibrates_out_of_fold(cv, smp)
                    tr, te = folds(cv)
                    paths = [([tr[i]], [te[i]]) for i in 1:2]
                    @test length(tr) == length(te) == 2 && all(in(fits), paths)
                    # A drawn window with a fold stays. Another one gives its place to a
                    # window that has a fold.
                    held = in.(starts, Ref(good))
                    push!(seen, (held...,))
                    if held[1]
                        @test paths[1] == window_folds(p, starts[1])
                    end
                    if all(held)
                        @test paths[2] == window_folds(p, starts[2])
                    end
                end
                @test length(seen) == 4
            end
            # Each window with a fold has the same probability, one in five.
            rng = StableRNG(2984)
            starts = [first(r) for _ in 1:1000
                      for r in folds(randomised(0, 4; rng = rng))[1]]
            @test sort(unique(starts)) == first.(obs.(1:5))
            @test all(s -> abs(count(==(s), starts) - 400) < 100, unique(starts))
            # Once a window has a fold, no draw takes the slope away on a longer history.
            for seed in 1:20
                cv = randomised(0, 4; seed = seed)
                @test [isnothing(folds(cv, t)) for t in 2:10] == [t < 4 for t in 2:10]
            end
            # The samples of the first four observations are not valid, so a window that
            # starts at row 1 or 2 has a fold that the calibration cannot use.
            ok = [j > 4N for j in 1:M]
            for seed in 1:20
                tr, te = folds(randomised(0, 4; seed = seed); ok = ok)
                @test all(!isempty, tr) && all(!isempty, te)
            end
            @test isnothing(folds(randomised(0, 4; seed = 1); ok = [j > 9N for j in 1:M]))
            # The purge takes every training row of every window.
            @test_throws PO.IsEmptyError folds(randomised(3, 4; seed = 1))
            # The question moves no generator, and the calibration draws as the split does.
            gen = Xoshiro(3)
            cv = randomised(0, 5; rng = gen)
            start = copy(gen)
            @test PO.calibrates_out_of_fold(cv, smp)
            @test gen == start
            sp = split(randomised(0, 5; rng = start), smp)
            tr, te = folds(cv)
            @test tr == obs.(sp.train_idx) && te == obs.(sp.test_idx)
            @test gen == start
            # A generator with no copy serves, because the calibration draws once.
            @test !isnothing(folds(randomised(0, 4; rng = RandomDevice())))
            # A backtest still raises on a drawn window with no fold.
            @test_throws PO.IsEmptyError split(randomised(0, 4, 40; seed = 1), smp)
        end

        @testset "The purge of a causal calibration under a longer horizon" begin
            days = collect(Date(2026, 1, 5):Day(1):Date(2026, 1, 15))
            rdt = PO.rebuild_struct(rdp, (; ts = days))
            lag, h = 1, 3
            # The panel has 11 observations, and the target of the last three has not matured.
            Mh = (T - lag - h + 1) * N
            folds(cv) = PO.calibration_folds(cv, Float64, trues(Mh), N, days)
            row(j) = cld(j, N)
            # The target of a training sample matures `lag + h - 1` rows after it.
            causal(cv) = all(((tr, te),) -> maximum(row, tr) + lag + h - 1 <=
                                            minimum(row, te), zip(folds(cv)...))
            dcv(p) = DateWalkForward(5, 1; reduce_test = true, purged_size = p)
            @test causal(dcv(lag + h - 2)) && !causal(dcv(lag + h - 3))
            # One sample tests each fold, so the folds cut at every position of an observation.
            icv(p) = IndexWalkForward(5N, 1; purged_size = p)
            pN = N * (lag + h - 1) - 1
            @test causal(icv(pN)) && !causal(icv(pN - 1))
            # Folds that are cut between observations need fewer samples.
            bcv = IndexWalkForward(5N, N; reduce_test = true,
                                   purged_size = N * (lag + h - 2))
            @test causal(bcv)
            fit_h(cv) = return_forecast(TargetReturnForecast(; kw..., horizon = h, cv = cv),
                                        rdt, blk)
            @test isfinite(fit_h(dcv(lag + h - 2)).calib)
            @test fit_h(dcv(lag + h - 2)).calib ≈ fit_h(bcv).calib rtol = 1e-12
            @test isfinite(fit_h(icv(pN)).calib)
        end

        @testset "Two predictions of one asset are not a cross-section" begin
            P1, P2 = [0.1 NaN], [0.2 NaN]
            fwd, v1, w1 = [0.3 0.4], [0.5 0.25], [1.0 1.0]
            a1, y1, u1 = PO.target_forecast_calibration_design([P1, P2], fwd, v1, w1, 1)
            @test isempty(a1) && isempty(y1) && isempty(u1)
            @test isnan(PO.target_forecast_calibration([P1, P2], fwd, v1, w1, 0.5, 1))
            # One asset on each path makes two assets.
            @test PO.target_forecast_calibration_design([P1, [NaN 0.2]], fwd, v1, w1, 1) ==
                  ([0.1, 0.2], [0.3, 0.4], [2.0, 4.0])
        end
    end

    @testset "The estimator and the Result refuse what states no fit" begin
        @test_throws DomainError TargetReturnForecast(; scores = ds, horizon = 0)
        @test_throws DomainError TargetReturnForecast(; scores = ds, lag = 0)
        @test_throws DomainError TargetReturnForecast(; scores = ds, scale = 0.0)
        @test_throws DomainError TargetReturnForecast(; scores = ds, decay = 1.0)
        @test_throws DomainError TargetReturnForecast(; scores = ds, min_obs = 0)
        # The half-life sets the decay alone, and the default calibrates from the first
        # observation that states a slope (#1386).
        @test TargetReturnForecast(; scores = ds, half_life = 2).min_obs == 1
        @test isa(TargetReturnForecast(; scores = ds).target_outlier,
                  CrossSectionalWinsoriser)
        @test isnothing(TargetReturnForecast(; scores = ds).target_scoring)
        @test_throws PO.IsEmptyError TargetReturnForecastResult(; mu = Float64[])
        r = TargetReturnForecastResult(; mu = [1.0])
        @test isnothing(r.hist)
        @test isnothing(r.model)
        @test isnan(r.calib)
    end
end

#=
A caller's own regression target (#1397). A Huber M-estimator fitted by iteratively reweighted
least squares, written on top of `StatsAPI` as the `# Interfaces` section of
`AbstractRegressionTarget` states: `factory` carries the observation weights, `fit` returns a
model, and `coef` and `predict` read it. The threshold `delta` is in the units of the response,
so the fit needs no scale estimate. The library ships no such target.
=#
struct HuberTestTarget{T, W} <: PortfolioOptimisers.AbstractUnpenalisedRegressionTarget
    delta::T
    w::W
end
HuberTestTarget(delta) = HuberTestTarget(delta, nothing)
struct HuberTestFit{V}
    coef::V
end
function PortfolioOptimisers.factory(tgt::HuberTestTarget, w::StatsBase.AbstractWeights)
    return HuberTestTarget(tgt.delta, w)
end
# The derivative of the Huber loss: the residual inside the threshold, clamped outside it.
huber_test_psi(r, delta) = clamp(r, -delta, delta)
function PortfolioOptimisers.StatsAPI.fit(tgt::HuberTestTarget, A::AbstractMatrix,
                                          y::AbstractVector)
    w = isnothing(tgt.w) ? ones(length(y)) : collect(tgt.w)
    sw = sqrt.(w)
    b = (sw .* A) \ (sw .* y)
    for _ in 1:1000
        r = y - A * b
        # The IRLS weight of a residual is psi(r) / r: one inside the threshold.
        u = [abs(ri) <= tgt.delta ? 1.0 : tgt.delta / abs(ri) for ri in r]
        su = sqrt.(w .* u)
        bn = (su .* A) \ (su .* y)
        done = maximum(abs, bn - b) <= 1e-15 * (1 + maximum(abs, b))
        b = bn
        done && break
    end
    return HuberTestFit(b)
end
PortfolioOptimisers.StatsAPI.coef(m::HuberTestFit) = m.coef
PortfolioOptimisers.StatsAPI.predict(m::HuberTestFit, A::AbstractMatrix) = A * m.coef
# A least-squares target that states no weight method.
struct UnweightedTestTarget <: PortfolioOptimisers.AbstractUnpenalisedRegressionTarget end
function PortfolioOptimisers.StatsAPI.fit(::UnweightedTestTarget, A::AbstractMatrix,
                                          y::AbstractVector)
    return HuberTestFit(A \ y)
end
# Both fits read the design through its residuals alone, so both are invariant to the basis,
# and `CrossSectionalTargetRegression` takes them under its default `PseudoInverseFallback()`
# (#1625).
function PortfolioOptimisers.is_basis_invariant(::Union{HuberTestTarget,
                                                        UnweightedTestTarget})
    return true
end

@testset "A caller's own regression target runs through both cross-sectional consumers" begin
    PO = PortfolioOptimisers
    rng = StableRNG(1397)
    T, N, K = 3, 15, 2
    Z = permutedims(randn(rng, T, N, K), (2, 3, 1))
    beta = randn(rng, T, K)
    X = permutedims(reduce(hcat, Z[:, :, t] * beta[t, :] for t in 1:T)) .+
        0.01 * randn(rng, T, N)
    # One gross outlier per observation, so the Huber threshold binds.
    X[:, 1] .+= 1.0
    W = 1.0 .+ rand(rng, T, N)

    @testset "The regression fits the target under the cross-sectional weights" begin
        # An infinite threshold makes the Huber fit a weighted least squares, so it equals the
        # closed form of the library, and differs from the unweighted fit. A target whose
        # weights were dropped would give the unweighted fit.
        f_inf = cross_sectional_regression(CrossSectionalTargetRegression(;
                                                                          target = HuberTestTarget(Inf)),
                                           Z, X, W).f
        f_wls = cross_sectional_regression(CrossSectionalLinearRegression(), Z, X, W).f
        f_ols = cross_sectional_regression(CrossSectionalLinearRegression(), Z, X,
                                           ones(T, N)).f
        # Measured: the two agree exactly, and the weights move the fit by 6.6%.
        @test f_inf ≈ f_wls rtol = 1e-12
        @test !isapprox(f_wls, f_ols; rtol = 1e-3)
        # A finite threshold: the residuals solve the weighted Huber score equation of each
        # observation, sum_i w_ti psi(eps_ti) z_ti = 0, and not the unweighted one.
        delta = 0.02
        csr = cross_sectional_regression(CrossSectionalTargetRegression(;
                                                                        target = HuberTestTarget(delta)),
                                         Z, X, W)
        @test isa(csr, CrossSectionalRegression)
        for t in 1:T
            psi = huber_test_psi.(csr.eps[t, :], delta)
            A = Z[:, :, t]
            scale = sum(W[t, :] .* abs.(psi) .* sum(abs, A; dims = 2))
            # Measured: at most 1.3e-14 of the scale weighted, and at least 1.8e-2 unweighted.
            @test maximum(abs, A' * (W[t, :] .* psi)) <= 1e-12 * scale
            @test maximum(abs, A' * psi) > 1e-3 * scale
            # The outlier sits outside the threshold, so the fit clamps it.
            @test abs(csr.eps[t, 1]) > delta
        end
        # The robust fit sits nearer the factor returns the panel was built from.
        @test norm(csr.f - beta) < norm(f_wls - beta)
    end

    @testset "A target with no weight method is refused where weights reach it" begin
        cre = CrossSectionalTargetRegression(; target = UnweightedTestTarget())
        @test_throws ArgumentError cross_sectional_regression(cre, Z, X, W)
        # The message names the method the target lacks.
        missing_method = "factory(::UnweightedTestTarget, ::AnalyticWeights)"
        @test_throws missing_method cross_sectional_regression(cre, Z, X, W)
        @test_throws ArgumentError factory(UnweightedTestTarget(),
                                           StatsBase.aweights(ones(3)))
        # A call with no weights reaches the generic factory, which returns the target.
        @test factory(UnweightedTestTarget()) === UnweightedTestTarget()
        # A target that states the method keeps it.
        w = StatsBase.aweights([1.0, 2.0])
        @test factory(HuberTestTarget(0.5), w).w === w
    end

    @testset "The forecast fits the target without weights, and reads its predict" begin
        a = [1.0 2.0 3.0; 2.0 1.0 4.0; 3.0 2.0 1.0; 1.0 4.0 2.0]
        b = [4.0 1.0 2.0; 1.0 3.0 2.0; 2.0 1.0 3.0; 3.0 2.0 1.0]
        eps = [0.01 -0.02 0.03; -0.01 0.02 0.01; 0.02 0.01 -0.03; 0.00 0.03 0.02]
        vs = [0.04 0.09 0.01; 0.02 0.05 0.03; 0.06 0.01 0.02; 0.03 0.04 0.05]
        rd, csfm, ds = forecast_fit_panel(a, b, eps, vs)
        kw = (; scores = ds, target_outlier = nothing, calibrate = false)
        mu_ols = return_forecast(TargetReturnForecast(; kw...), rd, csfm).mu
        # The forecast needs no weight method: the unweighted target runs, and so does the
        # Huber target at an infinite threshold, and both equal least squares.
        for tgt in (UnweightedTestTarget(), HuberTestTarget(Inf))
            rf = return_forecast(TargetReturnForecast(; kw..., target = tgt), rd, csfm)
            @test isa(rf.model, HuberTestFit)
            # Measured: 4.0e-16.
            @test rf.mu ≈ mu_ols rtol = 1e-12
        end
        # A finite threshold: the coefficients solve the unweighted Huber score equation of
        # the pooled samples, and the forecast is the target's own predict on the latest row.
        delta = 0.015
        rf = return_forecast(TargetReturnForecast(; kw..., target = HuberTestTarget(delta)),
                             rd, csfm)
        Sf = [vec(transpose(a[1:3, :])) vec(transpose(b[1:3, :]))]
        yf = vec(transpose(eps[2:4, :]))
        coef = PO.StatsAPI.coef(rf.model)
        psi = huber_test_psi.(yf - Sf * coef, delta)
        # Measured: 5.6e-15 of the scale, with three of the nine samples clamped.
        @test maximum(abs, Sf' * psi) <= 1e-12 * sum(abs.(psi) .* sum(abs, Sf; dims = 2))
        @test any(>(delta), abs.(yf - Sf * coef))
        @test !isapprox(rf.mu, mu_ols; rtol = 1e-3)
        @test rf.mu ≈ [a[4, :] b[4, :]] * coef rtol = 1e-12
    end
end

@testset "The two fitted members reproduce the stored oracle" begin
    sp = synthetic_asset_panel(; n_assets = 20, n_observations = 60, n_industries = 4,
                               late_listing_proba = 0.3, delisting_proba = 0.3,
                               missing_ratio = 0.08, rng = StableRNG(987654321))
    rd = sp.rd
    pnl = rd.pnl
    T, N = size(pnl.amsk)
    ct_out = CrossSectionalWinsoriser()
    ct_sco = CrossSectionalStandardiser(; min_group_size = 2)
    xc = CompositeExposure(;
                           descriptors = [Passthrough(; field = "book_equity"),
                                          Passthrough(; field = "market_cap")],
                           weights = [0.4, 0.6], min_coverage = 0.5, outlier = ct_out,
                           scoring = ct_sco, group = "industry", bw = "market_cap")
    Lo = factor_exposure(OneHotExposure(; field = "industry", family = "industry"), rd)
    K = 1 + size(Lo, 2)
    Ms = Array{Float64, 3}(undef, N, K, T)
    Ms[:, 1, :] = permutedims(factor_exposure(xc, rd))
    for k in 1:size(Lo, 2)
        Ms[:, k + 1, :] = Lo[:, k, :]
    end
    nf = ["style"; ["ind$k" for k in 1:size(Lo, 2)]]
    fam = ["style"; fill("industry", size(Lo, 2))]
    vs = [pnl.amsk[t, i] ? 0.0004 * (1.5 + sin(0.3 * t + 0.7 * i)) : NaN
          for t in 1:T, i in 1:N]
    eps = [if pnl.amsk[t, i]
               0.01 * sin(0.7 * t + 0.29 * i) + 0.004 * cos(0.11 * t * i)
           else
               NaN
           end
           for t in 1:T, i in 1:N]
    csr = CrossSectionalRegression(; f = zeros(T, K), eps = eps, n = fill(N, T))
    csfm = CrossSectionalFactorModel(; M = Ms[:, :, end], b = zeros(N), csr = csr, Ms = Ms,
                                     vs = vs, nf = nf, fam = fam)
    descriptors = [Passthrough(; field = "book_equity"),
                   Passthrough(; field = "market_cap")]
    ds1 = DescriptorScores(; descriptors = descriptors, outlier = ct_out, scoring = ct_sco,
                           group = "industry")
    stored(name) = Matrix(CSV.read(joinpath(@__DIR__, "assets/$name.csv.gz"), DataFrame))

    @testset "The return unit history matches the stored case cell by cell" begin
        rf = return_forecast(ExpWeightedReturnForecast(; scores = ds1, half_life = 10.0,
                                                       min_obs = 1, horizon = 2, lag = 1,
                                                       scale = 1.5), rd, csfm)
        E = stored("ExpWeightedReturnForecast1")
        @test size(rf.hist) == size(E)
        @test isequal(isnan.(rf.hist), isnan.(E))
        # Measured maxrel 2.6e-13, cell by cell (#1386).
        @test all(isapprox.(rf.hist[isfinite.(E)], E[isfinite.(E)]; rtol = 1e-12))
        @test isequal(rf.mu, rf.hist[end, :])
    end

    @testset "The neutralised Sharpe history matches the stored case cell by cell" begin
        ds2 = DescriptorScores(; descriptors = descriptors, neutralise = ["industry"],
                               outlier = ct_out, scoring = ct_sco, group = "industry")
        rf = return_forecast(ExpWeightedReturnForecast(; scores = ds2, half_life = 10.0,
                                                       min_obs = 1, horizon = 3, lag = 2,
                                                       unit = IdiosyncraticSharpeUnit()),
                             rd, csfm)
        E = stored("ExpWeightedReturnForecast2")
        @test size(rf.hist) == size(E)
        @test isequal(isnan.(rf.hist), isnan.(E))
        # A neutralised score is a residual, so a cell near zero comes from a cancellation,
        # and the case compares against its largest entry. Measured 9.9e-16 there (#1386).
        m = isfinite.(E)
        @test parity_compare(rf.hist[m], E[m]; scale = :array,
                             name = "ExpWeightedReturnForecast2").ok
    end

    @testset "The uncalibrated target forecast matches the stored case" begin
        rf = return_forecast(TargetReturnForecast(; scores = ds1, horizon = 2, lag = 1,
                                                  calibrate = false), rd, csfm)
        E = vec(stored("TargetReturnForecast1"))
        @test isequal(isnan.(rf.mu), isnan.(E))
        # Measured maxrel 1.8e-13 at most over the four stored cases, cell by cell (#1386).
        @test all(isapprox.(rf.mu[isfinite.(E)], E[isfinite.(E)]; rtol = 1e-12))
    end

    @testset "The out of fold calibrated forecast matches the stored case" begin
        rf = return_forecast(TargetReturnForecast(; scores = ds1, horizon = 2, lag = 1,
                                                  half_life = 10.0, min_obs = 1,
                                                  cv = KFold(; n_folds = 3)), rd, csfm)
        E = vec(stored("TargetReturnForecast2"))
        @test isequal(isnan.(rf.mu), isnan.(E))
        # Measured maxrel 1.8e-13 at most over the four stored cases, cell by cell (#1386).
        @test all(isapprox.(rf.mu[isfinite.(E)], E[isfinite.(E)]; rtol = 1e-12))
    end
end

@testset "The calibration skips an observation that states no slope" begin
    a = [1.0 2.0 3.0; 2.0 1.0 4.0; 3.0 2.0 1.0; 1.0 4.0 2.0]
    b = [4.0 1.0 2.0; 1.0 3.0 2.0; 2.0 1.0 3.0; 3.0 2.0 1.0]
    vs = [0.04 0.09 0.01; 0.02 0.05 0.03; 0.06 0.01 0.02; 0.03 0.04 0.05]

    @testset "An observation with one entering asset states no slope" begin
        eps = [0.01 -0.02 0.03; -0.01 0.02 0.01; 0.02 0.01 -0.03; 0.00 0.03 0.02]
        emsk = [true false false; true true true; true true true; true true true]
        rd, csfm, ds = forecast_fit_panel(a, b, eps, vs; emsk = emsk)
        rf = return_forecast(TargetReturnForecast(; scores = ds, target_outlier = nothing,
                                                  decay = 0.5, min_obs = 1, cv = nothing),
                             rd, csfm)
        # The first observation carries one asset, so it advances no accumulator; the rest do.
        @test isfinite(rf.calib)
    end

    @testset "A prediction that is identically zero states no slope either" begin
        eps = zeros(4, 3)
        rd, csfm, ds = forecast_fit_panel(a, b, eps, vs)
        rf = return_forecast(TargetReturnForecast(; scores = ds, target_outlier = nothing,
                                                  decay = 0.5, min_obs = 1), rd, csfm)
        # Every coefficient is zero, so the normal accumulator never leaves zero.
        @test isnan(rf.calib)
        @test all(isnan, rf.mu)
    end
end

@testset "The target member agrees with its closed form" begin
    PO = PortfolioOptimisers
    # Observation 2 carries one entering asset, so it states no slope. The accumulators must
    # not decay over it: a weight of `lambda^(-t)` on the calendar index states a different
    # coefficient.
    a = [1.0 2.0 3.0 0.5; 2.0 1.0 4.0 1.5; 3.0 2.0 1.0 2.5; 1.0 4.0 2.0 3.0;
         2.0 2.0 3.0 1.0]
    b = [4.0 1.0 2.0 3.0; 1.0 3.0 2.0 2.0; 2.0 1.0 3.0 1.0; 3.0 2.0 1.0 4.0;
         1.0 1.0 2.0 2.0]
    eps = [0.01 -0.02 0.03 0.00; -0.01 0.02 0.01 0.02; 0.02 0.01 -0.03 0.01;
           0.00 0.03 0.02 -0.01; 0.01 0.00 -0.01 0.02]
    vs = [0.04 0.09 0.01 0.02; 0.02 0.05 0.03 0.04; 0.06 0.01 0.02 0.03;
          0.03 0.04 0.05 0.02; 0.02 0.03 0.04 0.05]
    emsk = trues(5, 4)
    emsk[2, 2:4] .= false
    rd, csfm, ds = forecast_fit_panel(a, b, eps, vs; emsk = emsk)
    lambda = 0.5

    # The closed form, written out: an ordinary least squares on every valid pair, then the
    # recursion over the observations that advance the calibration, then the ridge.
    function closed_form(sharpe::Bool)
        g = sharpe ? sqrt.(vs) : ones(size(vs))
        fwd = eps[2:5, :]
        pairs = [(t, i) for t in 1:4 for i in 1:4 if emsk[t, i]]
        X = [[a[t, i] for (t, i) in pairs] [b[t, i] for (t, i) in pairs]]
        beta = X \ [fwd[t, i] / g[t, i] for (t, i) in pairs]
        p(t, i) = g[t, i] * (a[t, i] * beta[1] + b[t, i] * beta[2])
        A = 0.0
        C = 0.0
        num = 0.0
        den = 0.0
        for t in 1:4
            idx = [i for i in 1:4 if emsk[t, i]]
            if length(idx) < 2
                continue
            end
            om = [1 / vs[t, i] for i in idx]
            om ./= sum(om) / length(om)
            at = sum(om[k] * p(t, idx[k])^2 for k in eachindex(idx))
            ct = sum(om[k] * p(t, idx[k]) * fwd[t, idx[k]] for k in eachindex(idx))
            A = lambda * A + (1 - lambda) * at
            C = lambda * C + (1 - lambda) * ct
            num += lambda^(-t) * ct
            den += lambda^(-t) * at
        end
        kappa = C / ((1 + 1e-6) * A)
        return kappa, num / den, [kappa * p(5, i) for i in 1:4]
    end

    for (unit, sharpe) in
        ((IdiosyncraticReturnUnit(), false), (IdiosyncraticSharpeUnit(), true))
        rf = return_forecast(TargetReturnForecast(; scores = ds, target_outlier = nothing,
                                                  decay = lambda, min_obs = 1, unit = unit,
                                                  cv = nothing), rd, csfm)
        kappa, calendar, alpha = closed_form(sharpe)
        @test rf.calib ≈ kappa rtol = 1e-12
        @test rf.mu ≈ alpha rtol = 1e-12
        @test !isapprox(rf.calib, calendar; rtol = 1e-3)
    end

    @testset "The early coefficient takes the type of its inputs" begin
        rfe = TargetReturnForecast(; scores = ds, calibrate = false)
        c, P = PO.target_forecast_coefficient(rfe, nothing, zeros(Float32, 2, 2),
                                              zeros(Float32, 2), trues(2),
                                              zeros(Float32, 2, 2), nothing,
                                              ones(Float32, 2, 2), 1, nothing)
        @test isnothing(P)
        @test isa(c, Float32)
        @test isnan(c)
        @test isa(PO.target_forecast_multiplier(false, c), Float32)
    end
end

#=
Issue #835 finishes the file: the estimator scores the WHOLE carrier and answers on the
BLOCK's rows. ADR 0112.

THREE MORE CONVENTIONS SHAPE THESE PROBES.

 9. THE BLOCK IS A SUFFIX OF THE CARRIER, FOUND BY SIZE. The prior drops the leading
    observations its own Descriptors warm up over, so the block's histories are the trailing
    rows of the carrier and `return_forecast_rows` finds them from the two observation
    counts alone. A carrier of exactly the block's length gives the whole range, and a
    carrier shorter than the block is refused.

10. THE DESCRIPTORS OF THE FORECAST WARM UP OVER THE WHOLE CARRIER. A Descriptor with a
    warm-up would otherwise warm up a second time inside the block's window, which is the
    one design the oracle cannot express. Every member then cuts to the
    block's rows, so `hist` still lines up with `vs`, with `csr.eps` and with `pr.o_X`.

11. THE TARGET MEMBER KEEPS THE BOUNDARY BAND. Under `whole_history = true` the block's
    idiosyncratic returns are placed into the rows they were fitted on, so a signal row
    before the block whose forward window reaches into the block is a training row. There
    are exactly `lag + horizon - 1` such rows. Under `false` the fit trains on the block's
    rows alone, and the oracle has no such mode.

    `assets/FixedWeightedReturnForecast3.csv.gz`, `assets/TargetReturnForecast3.csv.gz` and
    `assets/TargetReturnForecast4.csv.gz` are the oracle's own output on
    the panel this testset rebuilds, with the block padded back onto the whole observation
    axis as the oracle's own prior pads it. Its momentum Descriptor carries a warm-up,
    which is what the earlier stored cases cannot see. The forecast agrees to a relative
    1.3e-14 and the calibration coefficient BIT FOR BIT.
=#

@testset "The estimator scores the whole carrier and answers on the block's rows" begin
    PO = PortfolioOptimisers
    sp = synthetic_asset_panel(; n_assets = 20, n_observations = 60, n_industries = 4,
                               late_listing_proba = 0.3, delisting_proba = 0.3,
                               missing_ratio = 0.08, rng = StableRNG(987654321))
    rd = sp.rd
    amsk = rd.pnl.amsk
    T, N = size(amsk)
    Tb = 40
    rows = (T - Tb + 1):T
    gap = 2
    vsw = [amsk[t, i] ? 0.0004 * (1.5 + sin(0.3 * t + 0.7 * i)) : NaN
           for t in 1:T, i in 1:N]
    epsw = [amsk[t, i] ? 0.01 * sin(0.7 * t + 0.29 * i) + 0.004 * cos(0.11 * t * i) : NaN
            for t in 1:T, i in 1:N]
    vs = vsw[rows, :]
    eps = epsw[rows, :]
    csr = CrossSectionalRegression(; f = zeros(Tb, 1), eps = eps, n = fill(N, Tb))
    csfm = CrossSectionalFactorModel(; M = ones(N, 1), b = zeros(N), csr = csr, vs = vs)
    ds = DescriptorScores(;
                          descriptors = [ExpWeightedMomentum(; half_life = 8.0, skip = 2,
                                                             debias = nothing),
                                         Passthrough(; field = "book_equity")],
                          outlier = CrossSectionalWinsoriser(),
                          scoring = CrossSectionalStandardiser(; min_group_size = 2),
                          group = "industry")

    @testset "The block is the trailing rows, and a shorter carrier is refused" begin
        @test PO.return_forecast_rows(rd, csfm) == rows
        # A carrier of exactly the block's length is the whole of it, which is the call a
        # caller makes when it hands the already narrowed carrier.
        @test PO.return_forecast_rows(PO.port_opt_view(rd, rows, :), csfm) == 1:Tb
        @test_throws DimensionMismatch PO.return_forecast_rows(PO.port_opt_view(rd,
                                                                                (first(rows) + 1):T,
                                                                                :), csfm)
        # A block that carries no history states no window.
        bare = CrossSectionalFactorModel(; M = ones(N, 1), b = zeros(N))
        @test PO.return_forecast_rows(rd, bare) == 1:T
        @test isnothing(PO.return_forecast_block_observations(bare))
        @test PO.return_forecast_block_observations(csfm) == Tb
    end

    @testset "The Descriptors warm up over the carrier, not inside the block" begin
        sc = descriptor_scores(ds, rd, csfm)
        S = sc.S
        @test size(S) == (N, 2, T)
        @test sc.rows == rows
        # The momentum reads a skip of two, so its first two rows read nothing at all.
        @test all(isnan, view(S, :, 1, 1:2))
        # The same recipe on the block alone warms up a second time, so it states fewer
        # scores over the very same rows.
        Sb = descriptor_scores(ds, PO.port_opt_view(rd, rows, :), csfm).S
        @test size(Sb) == (N, 2, Tb)
        @test count(isfinite, S[:, 1, rows]) > count(isfinite, Sb[:, 1, :])
    end

    @testset "A Neutralisation writes NaN on the rows before the block" begin
        # The block states an exposure only on its own rows, so a score before them has
        # nothing to neutralise against. That is also why a Neutralisation drops the
        # boundary band of the target member: the band's scores leave this step `NaN`.
        Ms = reshape(permutedims(descriptor(Passthrough(; field = "market_cap"), rd)[rows,
                                                                                     :]), N,
                     1, Tb)
        blk = CrossSectionalFactorModel(; M = ones(N, 1), b = zeros(N), csr = csr, vs = vs,
                                        Ms = Ms, nf = ["style"], fam = ["style"])
        dsn = DescriptorScores(; descriptors = [Passthrough(; field = "book_equity")],
                               neutralise = ["style"], outlier = nothing, scoring = nothing)
        sc = descriptor_scores(dsn, rd, blk)
        @test sc.rows == rows
        @test all(isnan, view(sc.S, :, 1, 1:(first(rows) - 1)))
        @test any(isfinite, view(sc.S, :, 1, rows))
    end

    @testset "The fixed weighted member matches the stored case on the block's rows" begin
        rf = return_forecast(FixedWeightedReturnForecast(; scores = ds, scale = 0.02,
                                                         weights = [0.4, -0.6],
                                                         min_coverage = 0.5), rd, csfm)
        E = Matrix(CSV.read(joinpath(@__DIR__,
                                     "assets/FixedWeightedReturnForecast3.csv.gz"),
                            DataFrame))
        @test size(E) == (T, N)
        @test size(rf.hist) == (Tb, N)
        B = E[rows, :]
        @test isequal(isnan.(rf.hist), isnan.(B))
        # Measured maxrel 1.2e-14, cell by cell (#1386). The oracle keeps the state of its
        # momentum undivided, which `debias = nothing` reads (#2134). The panel holds no
        # relisted asset, so the restart of an inactive asset moves no stored case.
        @test all(isapprox.(rf.hist[isfinite.(B)], B[isfinite.(B)]; rtol = 1e-12))
        @test isequal(rf.mu, rf.hist[end, :])
    end

    @testset "Every training row before the block lies in the boundary band" begin
        S = descriptor_scores(ds, rd, csfm).S
        w = PO.return_forecast_weights(rd)
        al = PO.target_forecast_alignment(true, S, eps, nothing, w,
                                          PO.cross_sectional_groups(rd.pnl, "industry"),
                                          rows)
        @test size(al.eps) == (T, N)
        @test all(isnan, view(al.eps, 1:(first(rows) - 1), :))
        fwd = PO.forward_mean_returns(al.eps, 2, 1)
        # A signal row states a target only where its forward window reaches into the block,
        # which is the band of `lag + horizon - 1` rows before it and nothing earlier.
        @test all(isnan, view(fwd, 1:(first(rows) - gap - 1), :))
        @test any(isfinite, view(fwd, (first(rows) - gap):(first(rows) - 1), :))
        # The cut alignment states the block's rows and nothing before them.
        cut = PO.target_forecast_alignment(false, S, eps, nothing, w, nothing, rows)
        @test size(cut.S) == (N, 2, Tb)
        @test isequal(cut.eps, eps)
        @test isnothing(cut.groups)
    end

    @testset "The target member in return units matches the stored case" begin
        rf = return_forecast(TargetReturnForecast(; scores = ds, horizon = 2, lag = 1,
                                                  calibrate = false), rd, csfm)
        E = vec(Matrix(CSV.read(joinpath(@__DIR__, "assets/TargetReturnForecast3.csv.gz"),
                                DataFrame)))
        @test isequal(isnan.(rf.mu), isnan.(E))
        # Measured maxrel 1.8e-13 at most over the four stored cases, cell by cell (#1386).
        @test all(isapprox.(rf.mu[isfinite.(E)], E[isfinite.(E)]; rtol = 1e-12))
        # The block's rows alone lose the boundary band, so the fit is a different one.
        rb = return_forecast(TargetReturnForecast(; scores = ds, horizon = 2, lag = 1,
                                                  calibrate = false, whole_history = false),
                             rd, csfm)
        @test isequal(isnan.(rb.mu), isnan.(E))
        @test !isapprox(rb.mu[isfinite.(E)], E[isfinite.(E)])
    end

    @testset "The calibration reads the variance at the signal row" begin
        rf = return_forecast(TargetReturnForecast(; scores = ds, horizon = 2, lag = 1,
                                                  calibrate = true, half_life = 10.0,
                                                  min_obs = 1, cv = KFold(; n_folds = 5)),
                             rd, csfm)
        E = vec(Matrix(CSV.read(joinpath(@__DIR__, "assets/TargetReturnForecast4.csv.gz"),
                                DataFrame)))
        # The oracle's own coefficient, which the padded rows never enter.
        # Bit-equal when measured (#1386).
        @test isapprox(rf.calib, -0.7730488894268933; rtol = 1e-14)
        # Measured maxrel 1.8e-13 at most over the four stored cases, cell by cell (#1386).
        @test all(isapprox.(rf.mu[isfinite.(E)], E[isfinite.(E)]; rtol = 1e-12))
    end

    @testset "In the Sharpe unit a row before the block trains nothing" begin
        # The Sharpe target divides by the idiosyncratic volatility at the signal row, and a
        # row before the block carries none, so the two windows fit one model.
        for cal in (false, true)
            kw = (; scores = ds, horizon = 2, lag = 1, calibrate = cal, half_life = 10.0,
                  min_obs = 1, unit = IdiosyncraticSharpeUnit())
            rw = return_forecast(TargetReturnForecast(; kw..., whole_history = true), rd,
                                 csfm)
            rc = return_forecast(TargetReturnForecast(; kw..., whole_history = false), rd,
                                 csfm)
            @test any(isfinite, rw.mu)
            @test isequal(rw.mu, rc.mu)
            @test isequal(rw.calib, rc.calib)
        end
    end
end
