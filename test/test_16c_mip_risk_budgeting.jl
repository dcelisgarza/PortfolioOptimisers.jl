include(joinpath(@__DIR__, "test16_setup.jl"))

# The exact risk budgeting portfolio of the budget `b`: damped Newton steps on
# `min y' Σ y / 2 - Σ b_i log(y_i)`, whose stationary point has the risk contribution
# `y_i (Σ y)_i = b_i`, then `w = y / sum(y)`. The step halves until `y` stays positive. On
# the data of this file it meets the budget `1:20` to 1e-13 (#2435).
function exact_risk_budget_weights(sigma::AbstractMatrix, b::AbstractVector)
    y = b ./ sqrt.(diag(sigma))
    for _ in 1:100
        g = sigma * y .- b ./ y
        if norm(g) <= 1e-13 * norm(b)
            break
        end
        d = -((sigma + Diagonal(b ./ y .^ 2)) \ g)
        t = 1.0
        while any(<=(0), y .+ t .* d)
            t /= 2
        end
        y = y .+ t .* d
    end
    return y ./ sum(y)
end

@testset "MIP Risk Budgeting" begin
    r = StandardDeviation()
    r = factory(r, pr, mip_slv)

    opt = JuMPOptimiser(; pe = pr, slv = mip_slv)
    rb = RiskBudgeting(; r = r, opt = opt,
                       rba = AssetRiskBudgeting(;
                                                formulation = MixedIntegerRiskBudgeting()))
    res = optimise(rb, rd)
    rkc = risk_contribution(r, res.w, pr.X)
    v1 = minimum(rkc)
    v2 = maximum(rkc)
    success = isapprox(v2 / v1, 1; rtol = 5e-4)
    if !success
        find_tol(v2 / v1, 1)
    end
    @test success
    @test isapprox(res.w,
                   [0.033127220559750765, 0.022769806963934144, 0.03980006959829777,
                    0.03244615241501114, 0.05173109281388823, 0.03970743751722664,
                    0.041819441368669594, 0.08221586980652329, 0.042607653818805415,
                    0.06254237111913212, 0.053763355951943745, 0.08026745642402928,
                    0.03515784043192167, 0.06306076653811903, 0.05566770018572234,
                    0.06352751462163037, 0.029346131719786624, 0.05375126385057467,
                    0.06560682427264843, 0.05108403002238485], rtol = 1e-4)

    rb = RiskBudgeting(; r = r, opt = opt,
                       rba = AssetRiskBudgeting(; formulation = MixedIntegerRiskBudgeting(),
                                                rkb = RiskBudget(; val = 1:20)))
    res = optimise(rb, rd)
    rkc = risk_contribution(r, res.w, pr.X)
    v1, m1 = findmin(rkc)
    v2, m2 = findmax(rkc)
    # 5e-4 on one of the two CI runner hosts, 1e-4 on the other.
    success = isapprox(v2 / v1, 20; rtol = 5e-4)
    if !success
        find_tol(v2 / v1, 20)
    end
    @test success
    @test m1 == 1
    @test m2 == 20
    # Pajarito stops at its gap, so a MIP solve lands within 3e-4 of the exact weights, and a
    # change of the model moves it inside that band (#2372). The old pin was one solve,
    # 1.3e-4 from the exact weights, and its `5e-5` was tighter than the solver.
    w_exact = exact_risk_budget_weights(pr.sigma, collect(1.0:20.0))
    @test isapprox(w_exact .* (pr.sigma * w_exact) ./ dot(w_exact, pr.sigma * w_exact),
                   (1:20) ./ 210; atol = 1e-12)
    @test isapprox(res.w, w_exact; rtol = 5e-4)

    rd2 = PortfolioOptimisers.port_opt_view(rd, 1:2:20)
    pr2 = prior(EmpiricalPrior(), rd2)
    r = factory(StandardDeviation(), pr2, mip_slv)

    opt = JuMPOptimiser(; pe = pr2, slv = mip_slv, sbgt = nothing, bgt = nothing,
                        wb = nothing)
    rb = RiskBudgeting(; r = r, opt = opt,
                       rba = AssetRiskBudgeting(;
                                                formulation = MixedIntegerRiskBudgeting()))
    res = optimise(rb, rd2)
    rkc = risk_contribution(r, res.w, pr2.X)
    v1 = minimum(rkc)
    v2 = maximum(rkc)
    @test isapprox(v2 / v1, 1; rtol = 5e-4)
    # `k >= 0`, so the sign of each weight is the sign of the unscaled weight (#1844).
    @test JuMP.lower_bound(res.model[:k]) == 0
    @test JuMP.value(res.model[:k]) > 0
    # With `bgt = nothing` no row fixes `k`, so the solver sets the scale of the weights.
    # The standard deviation is even, so the orthants `z` and `-z` hold the same risk, and
    # the search can return either. The pins below compare the weights divided by their
    # first entry. The recorded weights came from an older model, whose row `sum(y) >= k`
    # the sweep of #689 removed; they equal the new ones up to a factor, to a spread of
    # 1.3e-4. This solve was host-sensitive at `5e-4` (issue #518), so it keeps `1e-3`.
    w0 = [-11.9670204785192, -20.27855656466867, -9.031638570761155, -12.404198792206339,
          23.38560846510856, -11.411103386313773, 15.532421847999915, 11.074304614043934,
          5.235656319779921, 10.963933763939947]
    @test isapprox(res.w / res.w[1], w0 / w0[1], rtol = 1e-3)

    rb = RiskBudgeting(; r = r, opt = opt,
                       rba = AssetRiskBudgeting(;
                                                formulation = LogRiskBudgeting(z = [-1, -1,
                                                                                    -1, -1,
                                                                                    1, -1,
                                                                                    1, 1, 1,
                                                                                    1])))
    res1 = optimise(rb, rd2)
    idx = isone.(rb.rba.formulation.z)
    @test all(res1.w[idx] .>= 0)
    @test all(res1.w[.!idx] .< 0)
    # The orthant solves meet the budget to 9.1e-4 under the Clarabel settings of
    # `test16_setup.jl`.
    rkc1 = risk_contribution(r, res1.w, pr2.X)
    v1 = minimum(rkc1)
    v2 = maximum(rkc1)
    @test isapprox(v2 / v1, 1; rtol = 2e-3)
    @test isapprox(res.w/sum(res.w), res1.w/sum(res1.w), rtol = 1e-3)

    rb = RiskBudgeting(; r = r, opt = opt,
                       rba = AssetRiskBudgeting(;
                                                formulation = LogRiskBudgeting(z = [-1, 1,
                                                                                    -1, 1,
                                                                                    -1, 1,
                                                                                    -1, 1,
                                                                                    -1, 1])))
    res1 = optimise(rb, rd2)
    idx = isone.(rb.rba.formulation.z)
    @test all(res1.w[idx] .>= 0)
    @test all(res1.w[.!idx] .< 0)
    rkc1 = risk_contribution(r, res1.w, pr2.X)
    v1 = minimum(rkc1)
    v2 = maximum(rkc1)
    @test isapprox(v2 / v1, 1; rtol = 2e-3)

    rb = RiskBudgeting(; r = r, opt = opt,
                       rba = AssetRiskBudgeting(; formulation = MixedIntegerRiskBudgeting(),
                                                rkb = RiskBudget(; val = 1:10)))
    res = optimise(rb, rd2)
    rkc = risk_contribution(r, res.w, pr2.X)
    v1, m1 = findmin(rkc)
    v2, m2 = findmax(rkc)
    @test isapprox(v2 / v1, 10; rtol = 5e-4)
    @test m1 == 1
    @test m2 == 10
    w0 = [-2.4295346851425466, -4.782006626613654, -2.4181860407479356, -3.5475446827000723,
          5.25869258317521, -3.557616841873538, 3.737346772646009, 3.54749774747547,
          1.626855992937381, 3.665078207675533]
    @test isapprox(res.w / res.w[1], w0 / w0[1], rtol = 5e-4)

    rb = RiskBudgeting(; r = r, opt = opt,
                       rba = AssetRiskBudgeting(; rkb = RiskBudget(; val = 1:10),
                                                formulation = LogRiskBudgeting(z = [-1, -1,
                                                                                    -1, -1,
                                                                                    1, -1,
                                                                                    1, 1, 1,
                                                                                    1])))
    res1 = optimise(rb, rd2)
    @test isapprox(res.w/sum(res.w), res1.w/sum(res1.w), rtol = 5e-4)

    lt = [1000, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    st = [0, 0, 0, 0, 1000, 0, 0, 0, 0, 0]
    opt = JuMPOptimiser(; pe = pr2, slv = mip_slv, sbgt = nothing, bgt = nothing,
                        wb = nothing, lt = Threshold(; val = lt),
                        st = Threshold(; val = st))
    # A long weight is zero or at least `lt`, and a short weight is zero or at most `-st`.
    # The rows read `y >= lt * k` and `y <= -st * k`, which state that only for `k > 0`.
    # Before #1844 the solve returned `k < 0`, and asset 1 held a long weight of 0.005.
    meets_thresholds(w) = all(i -> (w[i] <= 1e-6 || w[i] >= lt[i] * (1 - 1e-6)) &&
                                   (w[i] >= -1e-6 || -w[i] >= st[i] * (1 - 1e-6)),
                              eachindex(w))
    rb = RiskBudgeting(; r = r, opt = opt,
                       rba = AssetRiskBudgeting(;
                                                formulation = MixedIntegerRiskBudgeting()))
    res = optimise(rb, rd2)
    rkc = risk_contribution(r, res.w, pr2.X)
    v1 = minimum(rkc)
    v2 = maximum(rkc)
    @test isapprox(v2 / v1, 1; rtol = 5e-4)
    @test meets_thresholds(res.w)
    # The recorded weights came from the model with `k < 0`, so they hold the same ratios.
    w0 = [0.005049243860991792, 0.00855665106568725, 0.003810322142750114,
          0.005233835537719221, -0.009867552804947562, 0.0048147567001987045,
          -0.006553717442072589, -0.004672617364069549, -0.002209020574956733,
          -0.0046259448171769154]
    @test isapprox(res.w / res.w[1], w0 / w0[1], rtol = 5e-4)

    rb = RiskBudgeting(; r = r, opt = opt,
                       rba = AssetRiskBudgeting(; formulation = MixedIntegerRiskBudgeting(),
                                                rkb = RiskBudget(; val = 1:10)))
    res = optimise(rb, rd2)
    rkc = risk_contribution(r, res.w, pr2.X)
    v1, m1 = findmin(rkc)
    v2, m2 = findmax(rkc)
    @test isapprox(v2 / v1, 10; rtol = 5e-4)
    @test m1 == 1
    @test m2 == 10
    @test meets_thresholds(res.w)
    w0 = [0.0038783685946485852, 0.0076341311932820125, 0.0038604291393048358,
          0.005663308711158661, -0.0083951759687286, 0.0056794244876683265,
          -0.005966226762046662, -0.005663164898664754, -0.0025971591991454266,
          -0.005850802364782971]
    @test isapprox(res.w / res.w[1], w0 / w0[1], rtol = 5e-4)
end
