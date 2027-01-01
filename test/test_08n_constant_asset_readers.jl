#=
A constant asset, such as cash, has a variance of exactly zero since #2869. This file tests the
readers of such an asset that each needed a rule of their own: the pool of the Hill estimate
(#2976), the time-series regressions (#2975), the slots that hold a radius or a penalty (#2974)
and the four Black-Litterman priors (#2973).
=#
using Test, PortfolioOptimisers, Statistics, StatsBase, StableRNGs, LinearAlgebra, Clarabel,
      JuMP, Logging
using PortfolioOptimisers.GLM: Gamma, LogLink, IdentityLink, Normal

const CAR = PortfolioOptimisers

# A rule with no method, so a step that reads it raises.
struct UnreadRule <: CAR.AbstractConstantViewRule end

# A prior that counts the fits of the prior that it holds. `K` says whether it states what its
# returns keep, as `keeps_series` does for the priors of the library.
struct FitCounter{K, P} <: CAR.AbstractLowOrderPriorEstimator_AssetFactor
    pe::P
    n::Base.RefValue{Int}
end
FitCounter(pe; keeps::Bool = false) = FitCounter{keeps, typeof(pe)}(pe, Ref(0))
function CAR.prior(pe::FitCounter, X::CAR.MatNum, F::Union{Nothing, <:CAR.MatNum} = nothing,
                   pnl::Union{Nothing, <:AssetPanel} = nothing; kwargs...)
    pe.n[] += 1
    return prior(pe.pe, X, F, pnl; kwargs...)
end
CAR.keeps_series(pe::FitCounter{true}, x::CAR.VecNum) = CAR.keeps_series(pe.pe, x)

# A regression of the caller that states its choice with no question about the rows. The pin
# writes the number of rows.
struct CallerRegression <: CAR.AbstractTimeSeriesRegressionEstimator
    pin::Union{Nothing, Int}
end
CAR.pending_choice(re::CallerRegression) = isnothing(re.pin)
function CAR.pin_regression_choice(::CallerRegression, ::CAR.MatNum, F::CAR.MatNum,
                                   ::CAR.Option{<:CAR.ObsWeights} = nothing)
    return CallerRegression(size(F, 1))
end

# A rule for a constant asset with no method of `constant_factor_set`.
struct UnreadConstantRule <: CAR.AbstractConstantChoiceRule end

# Returns with three factors, and the same returns with cash as asset 5.
function cash_fixture(; T = 250, N = 11, c = 0.0003)
    rng = StableRNG(2973)
    F = 0.008 .* randn(rng, T, 3)
    X = F * (0.5 .+ 0.5 .* randn(rng, 3, N)) .+ 0.01 .* randn(rng, T, N) .+ 0.0004
    return (; F, X, c, T, N, Xc = hcat(X[:, 1:4], fill(c, T), X[:, 5:end]),
            keep = setdiff(1:(N + 1), 5))
end

@testset "The Hill estimate leaves out a constant series (#2976)" begin
    (; X, Xc, T, N) = cash_fixture()
    pr, prk = prior(EmpiricalPrior(), Xc), prior(EmpiricalPrior(), X)
    rule = HillTailDecay(; min_k = 5)
    kappa(p, s, alpha = 0.1, key = :kappa) = rule(key, p, nothing, nothing,
                                                  CalibrationContext(; alpha = alpha,
                                                                     series = s))
    # The estimate is the one of the sample without cash, bit for bit: the pool holds the
    # same values in the same order, and the count reads its length.
    for s in (ReturnsSeries(), AbsoluteDrawdownSeries(), RelativeDrawdownSeries()),
        alpha in (0.05, 0.1)

        @test kappa(pr, s, alpha) === kappa(prk, s, alpha)
        @test CAR.hill_tail_pool(s, Xc, -1) == CAR.hill_tail_pool(s, X, -1)
    end
    @test kappa(pr, ReturnsSeries(), 0.1, :kappa_b) ===
          kappa(prk, ReturnsSeries(), 0.1, :kappa_b)
    @test length(CAR.hill_tail_pool(ReturnsSeries(), Xc, 1)) == T * N
    # The drawdown of a constant loss moves on a fixed path, which is no tail (#3136).
    Xl = hcat(X, fill(-0.001, T))
    prl = prior(EmpiricalPrior(), Xl)
    for s in (ReturnsSeries(), AbsoluteDrawdownSeries(), RelativeDrawdownSeries())
        @test CAR.hill_tail_pool(s, Xl, -1) == CAR.hill_tail_pool(s, X, -1)
        @test kappa(prl, s) === kappa(prk, s)
    end
    # The drawdown of an asset that never falls is constant, although its returns move.
    Xu = hcat(X, abs.(X[:, 1]))
    @test length(CAR.hill_tail_pool(AbsoluteDrawdownSeries(), Xu, -1)) == T * N
    # Constants alone have no tail. The error is one that a solve over the rule falls back on.
    p0 = prior(EmpiricalPrior(), repeat([0.01 0.02 0.03], T))
    for s in (ReturnsSeries(), AbsoluteDrawdownSeries())
        @test_throws CAR.SingularFitError kappa(p0, s)
        @test_throws r"is constant" kappa(p0, s)
    end
    pl0 = prior(EmpiricalPrior(), fill(-0.01, T, 2))
    @test_throws r"a constant return" kappa(pl0, AbsoluteDrawdownSeries())
end

@testset "The radial estimate leaves out a constant return (#3136)" begin
    (; X, T, N) = cash_fixture()
    kappa(p, s) = RadialTailDecay(; min_k = 5)(:kappa, p, nothing, nothing,
                                               CalibrationContext(; alpha = 0.1,
                                                                  series = s))
    @test isnothing(CAR.moving_return_mask(X))
    @test CAR.moving_return_mask([0.1 -0.2 0.3; 0.1 0.2 0.3]) == [false, true, false]
    # A gap is not a constant, so the reader of the column sees it.
    @test isnothing(CAR.moving_return_mask([NaN 0.1; NaN 0.2]))
    prk = prior(EmpiricalPrior(), X)
    # The drawdown of a constant loss moves on a fixed path, which is no tail.
    for c in (0.0003, 0.0, -0.0003),
        s in (AbsoluteDrawdownSeries(), RelativeDrawdownSeries())

        pr = prior(EmpiricalPrior(), hcat(X[:, 1:4], fill(c, T), X[:, 5:end]))
        @test kappa(pr, s) === kappa(prk, s)
        @test size(CAR.radial_series_inputs(s, pr)[1]) == (T, N)
    end
    p0 = prior(EmpiricalPrior(), repeat([0.01 -0.02 0.03], T))
    for s in (ReturnsSeries(), AbsoluteDrawdownSeries(), RelativeDrawdownSeries())
        @test_throws CAR.SingularFitError kappa(p0, s)
    end
    @test_throws r"has a constant return" kappa(p0, AbsoluteDrawdownSeries())
end

@testset "A regression fits a constant asset exactly (#2975)" begin
    (; F, X, Xc, c, T, N, keep) = cash_fixture()
    w = AnalyticWeights(collect(eweights(1:T, 0.02; scale = true)))
    offset = GeneralisedLinearModel(; kwargs = (; offset = fill(0.1, T)))
    @testset "The trait and the test of the response" begin
        ice = factory(ElasticNet(), InterceptColumn(1))
        for (tgt, flag) in ((LinearModel(), true), (GeneralisedLinearModel(), true),
                            (GeneralisedLinearModel(; args = (Gamma(), IdentityLink())), true),
                            (GeneralisedLinearModel(; args = (Gamma(), LogLink())), false),
                            (GeneralisedLinearModel(; args = (Gamma(),)), false),
                            (GeneralisedLinearModel(; args = ()), false), (offset, false),
                            (ElasticNet(), false), (ice, true))
            @test CAR.is_constant_preserving(tgt) === flag
            @test CAR.constant_response_row(tgt, Xc[:, 5]) === (flag ? 1 : nothing)
            @test isnothing(CAR.constant_response_row(tgt, Xc[:, 1]))
        end
        # An observation of weight zero does not count.
        w0 = AnalyticWeights([0.0; ones(T - 1)])
        x = [9.0; fill(c, T - 1)]
        @test CAR.constant_response_row(factory(LinearModel(), w0), x) == 2
        @test isnothing(CAR.constant_response_row(LinearModel(), x))
        params, nu = CAR.asset_fit_coefficients(factory(LinearModel(), w0), [ones(T) F], x,
                                                1)
        @test params == [c, 0, 0, 0] && nu == T - 1
    end
    enet = StepwiseRegression(; crit = :aic, target = ElasticNet())
    glm = GeneralisedLinearModel(; args = (Normal(), IdentityLink()))
    res = (StepwiseRegression(), StepwiseRegression(; direction = BackwardElimination()),
           StepwiseRegression(; crit = :aic), StepwiseRegression(; crit = :r2),
           StepwiseRegression(; crit = :bic, direction = BackwardElimination()), enet,
           StepwiseRegression(; crit = :aic, target = glm), DimensionReductionRegression(),
           DimensionReductionRegression(; target = ElasticNet()),
           DimensionReductionRegression(; target = glm), TargetRegression(),
           TargetRegression(; target = ElasticNet()))
    @testset "$(nameof(typeof(re))) $k, weights $(!isnothing(wt))" for (k, re) in
                                                                       pairs(res),
                                                                       wt in (nothing, w)

        re = isnothing(wt) ? re : factory(re, wt)
        r, rk = regression(re, Xc, F), regression(re, X, F)
        @test r.b[5] === c
        @test iszero(r.M[5, :]) && iszero(r.L[5, :])
        @test r.edof[5] == T - 1
        # No other asset moves.
        @test r.M[keep, :] == rk.M && r.b[keep] == rk.b && r.edof[keep] == rk.edof
        # The fit of a constant asset has nothing to warn about.
        @test_logs min_level = Logging.Warn regression(re, Xc[:, 5:5], F)
        # A listing: the constant holds on the observations of the asset alone.
        Xg = copy(Xc)
        Xg[1:50, 5] .= NaN
        rg = regression(re, Xg, F)
        @test rg.b[5] === c && iszero(rg.M[5, :]) && rg.edof[5] == T - 51
    end
    @testset "The factor prior gives a variance of zero" begin
        for re in (StepwiseRegression(), DimensionReductionRegression())
            pr = prior(FactorPrior(; re = re), Xc, F)
            prk = prior(FactorPrior(; re = re), X, F)
            @test pr.mu[5] === c
            @test iszero(pr.sigma[5, :]) && iszero(pr.sigma[:, 5])
            @test isapprox(pr.sigma[keep, keep], prk.sigma; rtol = 1e-10)
        end
    end
    @testset "A target that cannot give the constant back keeps its fit" begin
        # The answer of a link that is not the identity is the logarithm of the constant.
        tgt = GeneralisedLinearModel(; args = (Gamma(), LogLink()))
        params, _ = CAR.asset_fit_coefficients(tgt, [ones(T) F], Xc[:, 5], 5)
        @test isapprox(params[1], log(c); rtol = 1e-6)
        @test params == CAR.StatsAPI.coef(CAR.StatsAPI.fit(tgt, [ones(T) F], Xc[:, 5]))
    end
    @testset "A pinned choice waits for the asset to move" begin
        re = StepwiseRegression(; crit = :aic, choice = PinnedChoice())
        Xm = copy(Xc)
        Xm[101:end, 5] .+= F[101:end, 1]
        p1 = CAR.pin_regression_choice(re, Xm[1:100, :], F[1:100, :])
        @test isnothing(p1.included[5]) && !any(isnothing, p1.included[keep])
        @test iszero(regression(p1, Xm[1:100, :], F[1:100, :]).M[5, :])
        @test CAR.pending_choice(p1)
        p2 = CAR.pin_regression_choice(p1, Xm, F)
        @test 1 in p2.included[5] && p2.included[keep] == p1.included[keep]
        @test !CAR.pending_choice(p2)
        # The empty set of the other rule stays when the asset moves.
        ce = PinnedChoice(; constant = EmptyConstantChoice())
        re = StepwiseRegression(; crit = :aic, choice = ce)
        e1 = CAR.pin_regression_choice(re, Xm[1:100, :], F[1:100, :])
        @test e1.included[5] == Int[] && e1.included[keep] == p1.included[keep]
        @test !CAR.pending_choice(e1)
        rg = regression(e1, Xm[1:100, :], F[1:100, :])
        @test rg.b[5] === c && iszero(rg.M[5, :])
        e2 = CAR.pin_regression_choice(e1, Xm, F)
        @test e2.included == e1.included
        rg = regression(e2, Xm, F)
        @test iszero(rg.M[5, :]) && isapprox(rg.b[5], mean(Xm[:, 5]); rtol = 1e-10)
        # An asset with no complete returns gets its answer at the first fit that covers it.
        Xl = copy(Xc)
        Xl[1:50, 5] .= NaN
        l1 = CAR.pin_regression_choice(re, Xl[1:100, :], F[1:100, :])
        @test isnothing(l1.included[5]) && CAR.pending_choice(l1)
        @test CAR.pin_regression_choice(l1, Xl[51:T, :], F[51:T, :]).included[5] == Int[]
        # A batch fit reads neither rule.
        for r in (PendingConstantChoice(), EmptyConstantChoice())
            b = StepwiseRegression(; crit = :aic, choice = PinnedChoice(; constant = r))
            @test regression(b, Xm, F).M ==
                  regression(StepwiseRegression(; crit = :aic), Xm, F).M
        end
    end
    @testset "The rule for a constant asset on the online step, $name" for (name, wrap) in
                                                                           (("a factor prior",
                                                                             identity),
                                                                            ("an opinion pool",
                                                                             fp -> OpinionPoolingPrior(;
                                                                                                       pes = [EntropyPoolingPrior(;
                                                                                                                                  pe = fp)],
                                                                                                       data_pe = fp,
                                                                                                       pe = fp)))
        # `pe` searches under the pooled weights, so its set can differ from that of `data_pe`.
        sets(pe::FactorPrior) = [pe.re.included[5]]
        sets(pe::OpinionPoolingPrior) = [sets(pe.data_pe); sets(pe.pe)]
        loadings(pr) = pr.rr.M[5, :]
        Xm = copy(Xc)
        Xm[101:end, 5] .+= F[101:end, 1]
        for (rule, moves) in
            ((PendingConstantChoice(), true), (EmptyConstantChoice(), false))
            fp = FactorPrior(; pe = EmpiricalPrior(),
                             re = StepwiseRegression(; crit = :aic,
                                                     choice = PinnedChoice(;
                                                                           constant = rule)))
            on = CAR.update_online_estimator(Online(wrap(fp)))
            cash = partial_fit!(partial_fit!(on, Xc[1:100, :], F[1:100, :]), Xc[101:120, :],
                                F[101:120, :])
            @test CAR.pending_choice(cash) == moves
            on = CAR.update_online_estimator(Online(wrap(fp)))
            flat = partial_fit!(on, Xm[1:100, :], F[1:100, :])
            @test iszero(loadings(prior(flat)))
            moved = partial_fit!(flat, Xm[101:T, :], F[101:T, :])
            @test !CAR.pending_choice(moved)
            @test all(s -> (1 in s) == moves, sets(moved))
            @test iszero(loadings(prior(moved))) == !moves
        end
    end
    @testset "A step with the empty set pinned fits no prior again" begin
        fp(r) = FactorPrior(; pe = EmpiricalPrior(),
                            re = StepwiseRegression(; crit = :aic,
                                                    choice = PinnedChoice(; constant = r)))
        pool(r) = OpinionPoolingPrior(; pes = [EntropyPoolingPrior(; pe = fp(r))],
                                      data_pe = fp(r))
        on(r, Y) = partial_fit!(CAR.update_online_estimator(Online(pool(r))), Y, F)
        pin_bytes(e) = (CAR.pin_buffer_choice(e); @allocated CAR.pin_buffer_choice(e))
        empty, moving = on(EmptyConstantChoice(), Xc), on(PendingConstantChoice(), X)
        @test CAR.pin_buffer_choice(empty) === empty
        @test pin_bytes(empty) == pin_bytes(moving)
        # A step that waits for cash to move reads its returns, and fits no prior either. The
        # fit of `data_pe` alone takes more than 100 times the bytes of this bound.
        @test pin_bytes(on(PendingConstantChoice(), Xc)) < 20_000
    end
    @testset "A step of a pool fits a prior only when the fit can pin a choice (#3002)" begin
        function sw(r = PendingConstantChoice(); tgt = LinearModel(), crit = :aic)
            return StepwiseRegression(; crit = crit, target = tgt,
                                      choice = PinnedChoice(; constant = r))
        end
        dr() = DimensionReductionRegression(; choice = PinnedChoice())
        fp(re) = FactorPrior(; pe = EmpiricalPrior(), re = re)
        sets(re::StepwiseRegression) = re.included
        sets(re::DimensionReductionRegression) = re.proj
        function sets(pe::Union{FactorPrior, FactorBlackLittermanPrior,
                                AugmentedBlackLittermanPrior})
            return sets(pe.re)
        end
        sets(pe::Union{EntropyPoolingPrior, FitCounter}) = sets(pe.pe)
        sets(::Union{Nothing, EmpiricalPrior, TargetRegression}) = nothing
        sets(pe::OpinionPoolingPrior) = (sets(pe.data_pe), map(sets, pe.pes), sets(pe.pe))
        # The pin with no question about the rows: it fits `data_pe` and the opinions while a
        # choice is pending.
        function pin_all(pe, X, F, w = nothing, pnl = nothing)
            pin(p, Y, v) = CAR.pin_prior_choice(p, Y, F, v, pnl)
            pin(p::OpinionPoolingPrior, Y, v) = pin_all(p, Y, F, v, pnl)
            function pin(p::EntropyPoolingPrior, Y, v)
                q = pin(p.pe, Y, CAR.embedded_pin_weights(p, v))
                return CAR.rebuild_struct(p, (; pe = q))
            end
            pe1 = pin(pe.data_pe, X, w)
            q1 = isnothing(w) ? pe1 : CAR.factory(pe1, w)
            X1 = isnothing(q1) ? X : prior(q1, X, F, pnl).X
            # The pool reads the last rows of the factors when `data_pe` drops the first ones.
            F = F[(end - size(X1, 1) + 1):end, :]
            pe = CAR.rebuild_struct(pe,
                                    (; data_pe = pe1,
                                     pes = [pin(p, X1, w) for p in pe.pes]))
            if !CAR.pending_choice(pe.pe)
                return pe
            end
            pw = isnothing(w) ? pe : CAR.factory(pe, w)
            wp = first(CAR.opinion_pooling_weights(pw, X1, F, pnl))
            return CAR.rebuild_struct(pe, (; pe = pin(pe.pe, X1, wp)))
        end
        # The factor sets are equal. A projection of the same rows can differ in its last bits.
        agree(a, b) = isequal(a, b)
        agree(a::Matrix{Float64}, b::Matrix{Float64}) = isapprox(a, b; rtol = 1e-10)
        function agree(a::Union{Tuple, Vector}, b::Union{Tuple, Vector})
            return length(a) == length(b) && all(((x, y),) -> agree(x, y), zip(a, b))
        end
        # The two pins agree after each step of a stream of windows.
        function same_pins(pe, X, F, windows; w = _ -> nothing, pnl = _ -> nothing)
            a = b = pe
            for r in windows
                a = CAR.pin_prior_choice(a, X[r, :], F[r, :], w(r), pnl(r))
                b = pin_all(b, X[r, :], F[r, :], w(r), pnl(r))
                @test agree(sets(a), sets(b))
            end
            return a
        end
        k = 60
        grow = [1:t for t in (k - 1):(k + 6)]
        roll = [(t - k + 1):t for t in k:(k + 8)]
        # Each stream needs no more than the first rows, and one more asset than cash.
        Xs, Fs = Xc[1:80, 4:6], F[1:80, :]          # cash is asset 2
        Xm = copy(Xs)
        Xm[(k + 2):end, 2] .+= Fs[(k + 2):end, 1]   # cash moves at row `k + 2`
        Xg = copy(Xs)
        Xg[1:4, 2] .= NaN                           # cash lists at row 5
        Xl = copy(Xs)
        Xl[:, 2] .= 0.01 .* Fs[:, 1] .+ X[1:80, 9]
        Xl[1:4, 2] .= NaN                           # a moving asset lists at row 5
        pool(re; pe1 = fp(sw()), pe2 = EmpiricalPrior()) = OpinionPoolingPrior(;
                                                                               pes = [EntropyPoolingPrior(;
                                                                                                          pe = fp(re))],
                                                                               data_pe = pe1,
                                                                               pe = pe2)
        log_link = GeneralisedLinearModel(; args = (Gamma(), LogLink()))
        us = UniverseSets(;
                          dict = Dict("nx" => ["a", "b", "c"], "nf" => ["f1", "f2", "f3"]))
        av = LinearConstraintEstimator(; val = "a == 0.001")
        fv = LinearConstraintEstimator(; val = "f1 == 0.001")
        fbl(re) = FactorBlackLittermanPrior(; re = re, views = fv, sets = us)
        abl(a, re) = AugmentedBlackLittermanPrior(; a_pe = a, re = re, a_views = av,
                                                  f_views = fv, sets = us)
        @testset "The pins stay those of a fit at each step" begin
            # The asset moves, and `pe` waits with it.
            for pe1 in (nothing, fp(sw()), fp(TargetRegression()), fp(dr()), fbl(sw()),
                        abl(EmpiricalPrior(), sw()), EmpiricalPrior(; max_scenarios = 100))
                p = same_pins(pool(sw(); pe1 = pe1, pe2 = fp(sw())), Xm, Fs, grow)
                @test !CAR.pending_choice(p)
                @test CAR.pending_choice(same_pins(pool(sw(); pe1 = pe1, pe2 = fp(sw())),
                                                   Xs, Fs, grow))
            end
            # The rule gives a set for a constant asset.
            p = same_pins(pool(sw(EmptyConstantChoice())), Xs, Fs, grow)
            @test p.pes[1].pe.re.included[2] == Int[]
            # A target with a log link cannot give the constant back, in `data_pe` or in `pes`. Its
            # fit of a constant has no residual, so an information criterion is infinite.
            sl = sw(; tgt = log_link, crit = PValue())
            for (re, pe1) in
                ((sw(), fp(TargetRegression(; target = log_link))), (sl, nothing),
                 (sl, fp(sw())))
                @test !CAR.pending_choice(same_pins(pool(re; pe1 = pe1), 1 .+ Xs, 1 .+ Fs,
                                                    grow[1:3]).pes[1])
            end
            # A gap leaves the buffer, and the asset is constant or moves.
            for Y in (Xg, Xl), r in (PendingConstantChoice(), EmptyConstantChoice()),
                pe1 in (nothing, fp(sw(r)), fbl(sw(r)), abl(EmpiricalPrior(), sw(r)))

                p = same_pins(pool(sw(r); pe1 = pe1, pe2 = fp(sw(r))), Y, Fs, roll)
                @test CAR.pending_choice(p) == (Y === Xg && r === PendingConstantChoice())
            end
            # `data_pe` fills the gap, so the fit covers the asset while the gap is in `X`.
            cvg = CoveragePolicy()
            ep = EmpiricalPrior(; me = SimpleExpectedReturns(; cvg = cvg),
                                ce = Covariance(; cvg = cvg), fill_limit = 1)
            p = same_pins(pool(sw(); pe1 = ep), Xl, Fs, [1:t for t in k:(k + 2)])
            @test !CAR.pending_choice(p)
            # A Scenario Cap that cuts rows cuts those of the factors too, so the components are
            # those of the rows that the pool reads.
            cap = EmpiricalPrior(; max_scenarios = 50)
            @test !CAR.pending_choice(same_pins(pool(dr(); pe1 = cap), Xs, Fs, grow[1:2]))
            # A factor set reads the returns of its asset. The cap cuts the gap away, so the
            # step makes the fit, and it pins the set. A constant waits.
            q = pool(CAR.rebuild_struct(sw(), (; included = [[1], nothing, [1]]));
                     pe1 = cap)
            @test !CAR.pending_choice(same_pins(q, Xl, Fs, [1:k]))
            @test CAR.pending_choice(same_pins(q, Xs, Fs, grow[1:3]))
            # The panel marks the asset inactive on its first rows, whose prices are finite.
            amsk = trues(80, 3)
            amsk[1:4, 2] .= false
            Xa = copy(Xs)
            Xa[1:4, 2] .+= Fs[1:4, 1]
            same_pins(pool(sw(EmptyConstantChoice())), Xa, Fs, roll;
                      pnl = r -> AssetPanel(; amsk = amsk[r, :], emsk = amsk[r, :]))
            # The components are ready at the first fit.
            @test !CAR.pending_choice(same_pins(pool(dr()), Xs, Fs, grow[1:2]).pes[1])
            # Weights of zero pin nothing, and the first step that weighs a row pins.
            z = (r -> pweights(fill(last(r) > k ? 1.0 : 0.0, length(r))))
            p = same_pins(pool(sw(EmptyConstantChoice()); pe1 = nothing), Xs, Fs, grow;
                          w = z)
            @test !CAR.pending_choice(p)
            # A pool inside a pool, as an opinion and as the first prior.
            inner = pool(sw(); pe2 = fp(sw()))
            for q in (OpinionPoolingPrior(; pes = [EntropyPoolingPrior(; pe = inner)],
                                          data_pe = fp(sw())),
                      OpinionPoolingPrior(; pes = [EntropyPoolingPrior(; pe = fp(sw()))],
                                          data_pe = inner))
                @test !CAR.pending_choice(same_pins(q, Xm, Fs, grow))
                @test CAR.pending_choice(same_pins(q, Xs, Fs, grow[1:3]))
            end
        end
        @testset "A step that pins nothing fits nothing" begin
            function fits(pe, cnt, Y, windows)
                pe = CAR.pin_prior_choice(pe, Y[windows[1], :], Fs[windows[1], :])
                n1 = cnt.n[]
                for r in windows[2:end]
                    pe = CAR.pin_prior_choice(pe, Y[r, :], Fs[r, :])
                end
                return cnt.n[] - n1
            end
            m = length(grow) - 1
            # A prior of the caller, which does not state what it keeps, is fitted.
            for keeps in (true, false)
                cnt = FitCounter(fp(sw()); keeps = keeps)
                @test fits(pool(sw(); pe1 = cnt), cnt, Xs, grow) == (keeps ? 0 : m)
            end
            # A gap in the buffer, under either rule.
            for r in (PendingConstantChoice(), EmptyConstantChoice())
                cnt = FitCounter(fp(sw(r)); keeps = true)
                @test fits(pool(sw(r); pe1 = cnt), cnt, Xl, grow) == 0
            end
            # The step fits `data_pe` once, when cash moves.
            cnt = FitCounter(fp(sw()); keeps = true)
            @test fits(pool(sw(); pe1 = cnt), cnt, Xm, grow) == 1
            # A pending `pe` runs no opinion.
            cnt = FitCounter(EmpiricalPrior())
            q = OpinionPoolingPrior(; pes = [EntropyPoolingPrior(; pe = cnt)],
                                    pe = fp(sw()))
            @test fits(q, cnt, Xs, grow) == 0
            # A regression of the caller states no answer about the rows, so the step pins it, as
            # an opinion and in `pe`.
            caller = fp(CallerRegression(nothing))
            @test CAR.pending_choice(caller) && CAR.pending_choice(caller, Xs, ())
            q = CAR.pin_prior_choice(pool(caller.re), Xs[1:k, :], Fs[1:k, :])
            @test q.pes[1].pe.re.pin == k && !CAR.pending_choice(q.pes[1], Xs, ())
            # Weights of a caller, or of a `data_pe` that reweights, lose no such pin.
            v = pweights(range(1.0, 2.0; length = k))
            for (pe1, w) in
                ((nothing, v), (fp(sw()), v), (EntropyPoolingPrior(; w = v), nothing),
                 (EntropyPoolingPrior(), v))
                q = CAR.pin_prior_choice(pool(caller.re; pe1 = pe1), Xs[1:k, :], Fs[1:k, :],
                                         w)
                @test q.pes[1].pe.re.pin == k
            end
            q = OpinionPoolingPrior(; pes = [EntropyPoolingPrior()], pe = caller)
            @test CAR.pin_prior_choice(q, Xs[1:k, :], Fs[1:k, :]).pe.re.pin == k
            # The online step, one observation at a time.
            cnt = FitCounter(fp(sw()); keeps = true)
            on = CAR.update_online_estimator(Online(pool(sw(); pe1 = cnt)))
            on = partial_fit!(on, Xs[1:k, :], Fs[1:k, :])
            n0 = cnt.n[]
            for t in (k + 1):(k + 10)
                on = partial_fit!(on, Xs[t, :], Fs[t, :])
            end
            @test cnt.n[] == n0 && CAR.pending_choice(on)
            @test isapprox(prior(on).sigma,
                           prior(pool(sw()), Xs[1:(k + 10), :], Fs[1:(k + 10), :]).sigma;
                           rtol = 1e-10)
        end
        @testset "What the returns of a prior keep" begin
            const_x, gap_x = Xs[:, 2], Xg[:, 2]
            keeps(pe) = (CAR.keeps_series(pe, const_x), CAR.keeps_series(pe, gap_x))
            lin, lg = TargetRegression(), TargetRegression(; target = log_link)
            bl(pe) = BlackLittermanPrior(; pe = pe, views = av, sets = us)
            bbl(pe) = BayesianBlackLittermanPrior(; pe = pe, views = fv, sets = us)
            for (pe, ans) in ((nothing, (true, true)), (EmpiricalPrior(), (true, false)),
                              (LowDimensionEnsemblePrior(), (true, true)), (fp(lin), (true, true)),
                              (fp(sw()), (true, true)), (fp(dr()), (true, true)),
                              (fp(lg), (false, true)), (fbl(lin), (true, true)),
                              (fbl(lg), (false, true)), (abl(EmpiricalPrior(), lin), (true, false)),
                              (abl(EmpiricalPrior(), lg), (false, false)),
                              (abl(FitCounter(EmpiricalPrior()), lin), (false, false)),
                              (bl(fp(lin)), (true, true)), (bbl(fp(lin)), (true, true)),
                              (bbl(fp(lg)), (false, true)),
                              (EntropyPoolingPrior(; pe = EmpiricalPrior()), (true, false)),
                              (pool(sw(); pe1 = fp(lin), pe2 = EmpiricalPrior()), (true, false)),
                              (pool(sw(); pe1 = nothing, pe2 = fp(lin)), (true, true)),
                              (FitCounter(fp(lin)), (false, false)))
                @test keeps(pe) == ans
                # Where the answer is `true`, the returns of the fit hold what it states. The
                # log link needs returns above zero.
                column(Y) = isnothing(pe) ? Y[:, 2] : prior(pe, 1 .+ Y, Fs).X[:, 2]
                if first(ans)
                    y = column(Xs)
                    @test allequal(y) || !all(isfinite, y)
                end
                if last(ans)
                    @test !all(isfinite, column(Xg))
                end
            end
            # The intercept of an elastic net has a name in the fit.
            @test CAR.is_constant_preserving(TargetRegression(; target = ElasticNet()))
            # The first fit of a regression reads the rows, and so does a set of the wrong
            # length, which the pin refuses.
            re = CAR.rebuild_struct(sw(), (; included = [[1], nothing]))
            @test CAR.pending_choice(sw(), Xs, ()) && CAR.pending_choice(re, Xs, ())
            # Only a constant asset reads its rule.
            ru = CAR.rebuild_struct(sw(UnreadConstantRule()),
                                    (; included = [[1], nothing, [1]]))
            @test !CAR.pending_choice(ru, Xg, ()) && CAR.pending_choice(ru, Xm[k:80, :], ())
            @test_throws MethodError CAR.pending_choice(ru, Xs, ())
            @test_throws DimensionMismatch CAR.pin_prior_choice(pool(re; pe1 = nothing), Xs,
                                                                Fs)
        end
    end
end

@testset "A radius or a penalty of zero is the plain model (#2974)" begin
    (; X, N) = cash_fixture(; T = 120, N = 6)
    slv = [Solver(; name = name, solver = Clarabel.Optimizer,
                  check_sol = (; allow_local = true, allow_almost = true),
                  settings = Dict("verbose" => false, "max_step_fraction" => m))
           for (name, m) in ((:clarabel1, 0.95), (:clarabel2, 0.8))]
    pr, w0 = prior(EmpiricalPrior(), X), fill(inv(N), N)
    ow = pweights(collect(range(0.5, 1.5; length = 120)))
    # Two models of one optimum give weights that differ by up to 9.2e-5 at the default
    # tolerances of the solver, because the objective is flat there. A check of weights takes
    # 5e-4, five times that.
    has(res, k) = haskey(res.model, k)
    solve(r; pe = pr, obj = MinimumRisk(), kw...) = optimise(MeanRisk(; r = r, obj = obj,
                                                                      opt = JuMPOptimiser(;
                                                                                          pe = pe,
                                                                                          slv = slv,
                                                                                          kw...)))
    DRC, DRR, DRD = DistributionallyRobustConditionalValueatRisk,
                    DistributionallyRobustConditionalValueatRiskRange,
                    DistributionallyRobustConditionalDrawdownatRisk
    @testset "The constant universe of the issue" begin
        rd = ReturnsResult(; nx = ["a", "b", "c"], X = repeat([0.01 0.02 0.03], 60))
        for r in (DRC(; r = DualNormRadius()), DRD(; r = DualNormRadius()),
                  DRR(; r_a = DualNormRadius(), r_b = DualNormRadius()))
            res = optimise(MeanRisk(; r = r,
                                    opt = JuMPOptimiser(; pe = EmpiricalPrior(), slv = slv)),
                           rd)
            @test isa(res.retcode, OptimisationSuccess)
        end
        res = optimise(MeanRisk(; r = DRC(; r = DualNormRadius()),
                                opt = JuMPOptimiser(; pe = EmpiricalPrior(), slv = slv)),
                       rd)
        # The loss of a constant portfolio is its mean, and so is its conditional value at
        # risk, so the best asset takes all the weight and the value is twice its loss.
        @test isapprox(res.w, [0, 0, 1]; atol = 1e-6)
        @test isapprox(value(res.model[:risk]), -0.06; atol = 1e-8)
    end
    @testset "The robust tail is the mean loss plus the tail of the empirical measure" begin
        for l in (1.0, 2.5), wi in (nothing, ow)
            r = DRC(; alpha = 0.1, l = l, r = 0, w = wi)
            cvar(w) = ConditionalValueatRisk(; alpha = 0.1, w = wi)(X * w)
            mloss(w) = -(isnothing(wi) ? mean(X * w) : mean(X * w, wi))
            @test isapprox(expected_risk(r, w0, X), mloss(w0) + l * cvar(w0); rtol = 1e-10)
            res = solve(r)
            @test isapprox(value(res.model[:risk]), mloss(res.w) + l * cvar(res.w);
                           rtol = 1e-6)
            @test isapprox(value(res.model[:risk]), expected_risk(r, res.w, X); rtol = 1e-6)
            # The free bound and the dual vectors are not in the model.
            @test has(res, :tau_drcvar_1) && has(res, :ce_drcvar_1)
            @test !has(res, :lb_drcvar_1) && !has(res, :gu_drcvar_1)
            # The value is the limit of a small radius, and it is the least value.
            rs = solve(DRC(; alpha = 0.1, l = l, r = 1e-7, w = wi))
            @test has(rs, :lb_drcvar_1)
            @test isapprox(value(res.model[:risk]), value(rs.model[:risk]); atol = 5e-6)
            @test isapprox(res.w, rs.w; atol = 5e-4)
        end
        # The utility of the mean less the conditional risk has the same optimum.
        ru = solve(ConditionalValueatRisk(; alpha = 0.1); obj = MaximumUtility(; l = 1))
        rz = solve(DRC(; alpha = 0.1, r = 0))
        @test isapprox(rz.w, ru.w; atol = 5e-4)
    end
    @testset "The range, the drawdown and a sample outside the support" begin
        rr = DRR(; alpha = 0.1, beta = 0.2, r_a = 0, r_b = 0)
        res = solve(rr)
        x = X * res.w
        # The mean losses of the two tails cancel.
        rg = ConditionalValueatRisk(; alpha = 0.1)(x) +
             ConditionalValueatRisk(; alpha = 0.2)(-x)
        @test isapprox(expected_risk(rr, res.w, X), rg; rtol = 1e-8)
        @test isapprox(value(res.model[:risk]), rg; rtol = 1e-5)
        rd = DRD(; alpha = 0.1, r = 0)
        res = solve(rd)
        @test isapprox(value(res.model[:risk]), expected_risk(rd, res.w, X); rtol = 1e-5)
        @test !has(res, :lb_drcdar_1)
        # At the mean distance to the support, the ball about the projected sample has no
        # width, so the value is that of the projected sample.
        Xn = copy(X)
        Xn[5, 2] = -1.5
        dbar = CAR.robust_tail_support_distance(Inf, Xn .+ 1, nothing)
        r = DRC(; alpha = 0.1, r = dbar)
        res = solve(r; pe = prior(EmpiricalPrior(), Xn))
        @test has(res, :ps_drcvar_1) && !has(res, :lb_drcvar_1)
        Xp = max.(Xn, -1)
        xp = Xp * res.w
        @test isapprox(value(res.model[:risk]),
                       -mean(xp) + ConditionalValueatRisk(; alpha = 0.1)(xp); rtol = 1e-6)
        # Below that distance the ball holds no distribution, at zero too.
        @test_throws CAR.SingularFitError expected_risk(DRC(; r = 0), w0, Xn)
    end
    @testset "A penalty of zero adds nothing" begin
        plain = solve(Variance())
        n, m = num_variables(plain.model),
               num_constraints(plain.model; count_variable_in_set_constraints = true)
        zero_rule = (args...) -> 0.0
        for kw in ((; l1 = 0.0), (; linf = 0), (; l2 = L2Regularisation(; val = 0.0)),
                   (; l2 = L2Regularisation(; val = 0.0, formulation = SquaredSOCRiskExpression())),
                   (; l2 = L2Regularisation(; val = 0, formulation = QuadraticRiskExpression())),
                   (; l2 = L2Regularisation(; val = 0.0, formulation = RSOCRiskExpression())),
                   (; lp = LpRegularisation(; val = 0.0)), (; l1 = zero_rule),
                   (; linf = zero_rule), (; l2 = L2Regularisation(; val = zero_rule)))
            res = solve(Variance(); kw...)
            @test num_variables(res.model) == n
            @test num_constraints(res.model; count_variable_in_set_constraints = true) == m
            @test res.w == plain.w
        end
        # A term of zero beside a term that is not zero leaves the other term alone.
        l2 = L2Regularisation(; val = 1e-3)
        a = solve(Variance(); l2 = l2)
        b = solve(Variance(); l2 = [L2Regularisation(; val = 0.0), l2])
        @test num_variables(a.model) == num_variables(b.model) && isapprox(a.w, b.w)
        @test !has(b, :t_l2_1) && has(b, :t_l2_2)
        # A calibrated radius of zero passes the resolver, on a sample with no dispersion.
        p0 = prior(EmpiricalPrior(), repeat([0.01 0.02 0.03], 60))
        for key in (:l1, :linf, :r, :l2reg_val, :lpreg_val)
            # The norm of the Lp penalty needs the order that its site states.
            @test iszero(CAR.resolve_calibration_slot(DualNormRadius(), key, p0, p0.w,
                                                      nothing, CalibrationContext(; p = 3)))
        end
        for T in (L2Regularisation, LpRegularisation)
            @test iszero(CAR.factory(T(; val = DualNormRadius()), p0).val)
            @test_throws DomainError T(; val = -1e-9)
        end
    end
    @testset "A ceiling and a tail weight of zero are still refused" begin
        opt(; kw...) = JuMPOptimiser(; pe = pr, slv = slv, kw...)
        lp0 = LpRegularisation(; val = 0.0)
        @test_throws DomainError opt(; l2c = 0.0)
        @test_throws DomainError opt(; linfc = 0.0)
        @test_throws DomainError opt(; lpc = lp0)
        @test_throws DomainError opt(; lpc = [LpRegularisation(; val = 0.5), lp0])
        @test_throws DomainError CAR.norm_ceiling_factory(lp0, pr)
        @test_throws DomainError DRC(; l = 0.0)
        @test_throws DomainError DRC(; r = -1e-9)
        @test_throws DomainError DRR(; r_b = -1e-9)
        @test_throws DomainError DRD(; r = -1e-9)
    end
    @testset "An ellipsoid of radius zero is the nominal value" begin
        rdc = ReturnsResult(; nx = ["a", "b", "c"], X = repeat([0.01 0.02 0.03], 60))
        alg = EllipsoidalUncertaintySetAlgorithm(; radius = NormalKUncertaintyAlgorithm())
        ue = NormalUncertaintySet(; pe = EmpiricalPrior(), shape = alg, n_sim = 50,
                                  rng = StableRNG(1), seed = 7)
        m, s = mu_ucs(ue, rdc), sigma_ucs(ue, rdc)
        @test iszero(m.k) && iszero(s.k)
        ell(S, class) = EllipsoidalUncertaintySet(; sigma = S, k = 0.0, class = class)
        @test_throws DomainError EllipsoidalUncertaintySet(; sigma = [1.0;;], k = -1.0,
                                                           class = MuUncertaintySetClass())
        um = ell(Matrix(1.0I, N, N), MuUncertaintySetClass())
        us = ell(Matrix(1.0I, N^2, N^2), SigmaUncertaintySetClass())
        for obj in (MaximumUtility(; l = 8), MaximumRatio())
            a = solve(Variance(); obj = obj, ret = ArithmeticReturn(; ucs = um))
            b = solve(Variance(); obj = obj, ret = ArithmeticReturn())
            @test num_variables(a.model) == num_variables(b.model)
            @test a.w == b.w
        end
        a = solve(UncertaintySetVariance(; ucs = us))
        @test !any(k -> has(a, k), (:t_eucs1, :t_eucs_1, :E, :WpE))
        @test isapprox(a.w, solve(Variance()).w; atol = 5e-4)
    end
end

#=
The mean and the covariance term of the master equations in `BigFloat`, with each variance of
zero replaced by `t`, times its ratio in `r`. The limit as `t` goes to zero is the posterior
that the readers state.
=#
function view_limit(mu, S, P, Q, tau, conf, h = tau; t = big"1e-40", r = ones(length(mu)))
    S = Matrix{BigFloat}(S)
    for i in axes(S, 1)
        S[i, i] = iszero(S[i, i]) ? t * r[i] : S[i, i]
    end
    s = isnothing(conf) ? 1 : inv.(big.(conf)) .- 1
    V = P * S * transpose(P)
    G = h * S * transpose(P) / (h * V + Diagonal(tau .* s .* diag(V)))
    return mu + G * (Q - P * mu), h * S - G * P * (h * S)
end

@testset "A view on a constant gives the limit of its variance (#2973)" begin
    (; F, X, Xc, c, T, N) = cash_fixture(; T = 120, N = 6)
    n, tau, q = N + 1, 0.05, 0.001
    row(n, ps...) = [(k = findfirst(p -> first(p) == j, ps);
                      isnothing(k) ? 0.0 : last(ps[k])) for _ in 1:1, j in 1:n]
    views(P, Q) = BlackLittermanViews(; P = P, Q = Q)
    # The views over an axis whose variable `z` is constant.
    cases(n, z) = (; one = (row(n, z => 1.0), [q]), short = (row(n, z => -2.0), [-3 * q]),
                   mixed = (row(n, 1 => 1.0, z => -1.0), [q]),
                   both = ([row(n, 1 => 1.0, z => -1.0); row(n, z => 1.0)], [q, 2 * q]),
                   beside = ([row(n, z => 1.0); row(n, 1 => 1.0);
                              row(n, 1 => 1.0, 3 => -1.0)], [q, 0.002, 0.0005]),
                   agree = ([row(n, z => 1.0); row(n, z => 1.0)], [q, q]),
                   conflict = ([row(n, z => 1.0); row(n, z => 1.0)], [q, -q]))
    confs(Q) = (nothing, 0.75, [0.3, 0.9, 0.6][1:length(Q)])
    bl(P, Q, conf = nothing; tau = tau) = BlackLittermanPrior(; pe = EmpiricalPrior(),
                                                              views = views(P, Q),
                                                              views_conf = conf, tau = tau)
    ap = prior(EmpiricalPrior(), Xc)
    @testset "The numbers of the issue" begin
        P = row(n, 5 => 1.0)
        for tau in (nothing, 0.05, 1.0)
            @test isapprox(prior(bl(P, [q]; tau = tau), Xc).mu[5], 0.00065; rtol = 1e-12)
            @test isapprox(prior(bl(P, [q], 0.75; tau = tau), Xc).mu[5], 0.000825;
                           rtol = 1e-12)
        end
        pr = prior(bl(P, [q]), Xc)
        keep = setdiff(1:n, 5)
        @test pr.mu[keep] == ap.mu[keep]
        # The fit used a view, so the covariance keeps the term of estimation error.
        @test isapprox(pr.sigma, (1 + tau) * ap.sigma; rtol = 1e-10)
        # Two views that conflict with no confidence share the distance to the prior mean.
        P2 = [P; P]
        @test isapprox(prior(bl(P2, [q, -q]), Xc).mu[5], c / 3; rtol = 1e-10)
        # A name resolves as a precomputed row does.
        nx = ["a$i" for i in 1:n]
        named = BlackLittermanPrior(; pe = EmpiricalPrior(), tau = tau,
                                    views = LinearConstraintEstimator(; val = "a5 == $q"),
                                    sets = UniverseSets(; dict = Dict("nx" => nx)))
        @test prior(named, Xc).mu == pr.mu
    end
    @testset "Black-Litterman, view $k, confidence $j" for (k, (P, Q)) in
                                                           pairs(cases(n, 5)),
                                                           (j, conf) in enumerate(confs(Q))

        pr = prior(bl(P, Q, conf), Xc)
        m, S = view_limit(ap.mu, ap.sigma, P, Q, tau, conf)
        @test isapprox(pr.mu, m; rtol = 1e-10)
        @test isapprox(pr.sigma, ap.sigma + S; rtol = 1e-10)
        @test iszero(pr.sigma[5, :]) && iszero(pr.sigma[:, 5])
    end
    @testset "A view across two constants" begin
        X2 = hcat(Xc, fill(0.0001, T))
        ap2 = prior(EmpiricalPrior(), X2)
        P = [row(n + 1, 5 => 1.0, n + 1 => -1.0); row(n + 1, 2 => 1.0, n + 1 => 1.0)]
        for conf in confs([q, q])
            pr = prior(bl(P, [q, q], conf), X2)
            m, _ = view_limit(ap2.mu, ap2.sigma, P, [q, q], tau, conf)
            @test isapprox(pr.mu, m; rtol = 1e-10)
        end
    end
    @testset "The ends of the confidence" begin
        P = row(n, 5 => 1.0)
        for v in (0.0, 1.0)
            @test_throws DomainError bl(P, [q], v)
        end
        @test isapprox(prior(bl(P, [q], 1 - 1e-12), Xc).mu[5], q; rtol = 1e-10)
        @test isapprox(prior(bl(P, [q], 1e-12), Xc).mu[5], c; rtol = 1e-10)
        # Two sure views that conflict meet at their centre.
        @test isapprox(prior(bl([P; P], [q, 3 * q], 1 - 1e-9), Xc).mu[5], 2 * q;
                       rtol = 1e-6)
    end
    Fc = hcat(F[:, 1], fill(c, T), F[:, 3])
    fp = prior(EmpiricalPrior(), Fc)
    @testset "Factor priors, view $k, confidence $j" for (k, (P, Q)) in pairs(cases(3, 2)),
                                                         (j, conf) in enumerate(confs(Q))

        kw = (; views = views(P, Q), views_conf = conf, tau = tau)
        fb = prior(FactorBlackLittermanPrior(; pe = EmpiricalPrior(), kw...), X, Fc)
        m, S = view_limit(fp.mu, fp.sigma, P, Q, tau, conf)
        @test isapprox(fb.f_pr.mu, m; rtol = 1e-10)
        @test isapprox(fb.f_pr.sigma, fp.sigma + S; rtol = 1e-10)
        @test isapprox(fb.mu, fb.rr.M * fb.f_pr.mu + fb.rr.b; rtol = 1e-10)
        # The precision sum of this member reads the prior covariance with no `tau`.
        bb = prior(BayesianBlackLittermanPrior(; pe = FactorPrior(; pe = EmpiricalPrior()),
                                               kw...), X, Fc)
        m, S = view_limit(fp.mu, fp.sigma, P, Q, tau, conf, 1)
        @test isapprox(bb.f_pr.mu, m; rtol = 1e-8)
        @test isapprox(bb.f_pr.sigma, S; rtol = 1e-8)
        @test isapprox(bb.mu, bb.rr.M * bb.f_pr.mu + bb.rr.b; rtol = 1e-8)
    end
    @testset "The Bayesian posterior is the one of the inverse of the asset covariance" begin
        pe = BayesianBlackLittermanPrior(; pe = FactorPrior(; pe = EmpiricalPrior()),
                                         mp = MatrixProcessing(; pdm = nothing), tau = tau,
                                         views = views([1.0 0 0; 0 1 -1], [q, q]))
        fr, pr = prior(pe.pe, X, F), prior(pe, X, F)
        S, M, Sf = big.(fr.sigma), big.(fr.rr.M), big.(fr.f_pr.sigma)
        P, Om = pe.views.P, Diagonal(tau * diag(pe.views.P * Sf * pe.views.P'))
        H = inv(Sf) + P' * inv(Om) * P
        V = inv(H + M' * inv(S) * M)
        Sp = inv(inv(S) - inv(S) * M * V * M' * inv(S))
        theta = H \ (Sf \ fr.f_pr.mu + P' * (Om \ [q, q]))
        @test isapprox(pr.sigma, Sp; rtol = 1e-10)
        @test isapprox(pr.mu, Sp * (S \ M) * V * H * theta + fr.rr.b; rtol = 1e-10)
    end
    @testset "The equilibrium mean of a constant factor is the rate" begin
        fb = prior(FactorBlackLittermanPrior(; pe = EmpiricalPrior(), l = 2, rf = 0.0002,
                                             tau = tau,
                                             views = views(row(3, 2 => 1.0), [q])), X, Fc)
        @test isapprox(fb.f_pr.mu[2], (0.0002 + q) / 2; rtol = 1e-10)
    end
    @testset "The joint system, view $k" for k in keys(cases(n, 5))
        (Pa, Qa), (Pf, Qf) = cases(n, 5)[k], cases(3, 2)[k]
        for (ca, cf) in ((nothing, 0.6), (0.75, nothing), (0.75, last(confs(Qf))))
            pr = prior(AugmentedBlackLittermanPrior(; a_pe = EmpiricalPrior(),
                                                    f_pe = EmpiricalPrior(),
                                                    a_views = views(Pa, Qa),
                                                    f_views = views(Pf, Qf),
                                                    a_views_conf = ca, f_views_conf = cf,
                                                    tau = tau), Xc, Fc)
            M = pr.rr.M
            Sa, Sf = big.(ap.sigma), big.(fp.sigma)
            Sa[5, 5] = Sf[2, 2] = big"1e-40"
            S0 = [Sa M*Sf; Sf*M' Sf]
            P = [Pa zeros(size(Pa, 1), 3); zeros(size(Pf, 1), n) Pf]
            conf = vcat((isnothing(v) ? fill(0.5, length(Q)) : v .* ones(length(Q))
                         for (v, Q) in ((ca, Qa), (cf, Qf)))...)
            m, S = view_limit([ap.mu; fp.mu], S0, P, [Qa; Qf], tau, conf)
            @test isapprox(pr.mu, m[1:n]; rtol = 1e-8)
            @test isapprox(pr.f_pr.mu, m[(n + 1):end]; rtol = 1e-8)
            @test isapprox(pr.sigma, (S0 + S)[1:n, 1:n]; rtol = 1e-8)
        end
    end
    @testset "The step that the four members share" begin
        system(P, Q, S, conf) = CAR.bl_preroll(views(P, Q), nothing, conf, S, tau, T,
                                               Float64, false)
        mv = CAR.positive_variance_mask(ap.sigma)
        P, Q = cases(n, 5).beside
        blp = system(P, Q, ap.sigma, [0.2, 0.4, 0.6])
        # With no constant, no view, or no view on a constant alone, nothing changes.
        for (a, b) in ((nothing, blp), (mv, nothing),
                       (mv, system(cases(n, 5).mixed..., ap.sigma, nothing)))
            s, mu = CAR.constant_view_update(a, b, ap.mu, UnreadRule(), nothing)
            @test s === b && mu === ap.mu
        end
        mu0 = copy(ap.mu)
        s, mu = CAR.constant_view_update(mv, blp, ap.mu, UnreadRule(), nothing)
        @test ap.mu == mu0 && mu[5] != mu0[5]
        @test s.P == P[2:3, :] && s.Q == Q[2:3] && s.views_conf == [0.4, 0.6]
        @test s.omega == blp.omega[2:3, 2:3]
        # A row of zeros is not a view on a constant, and it still has no answer.
        z, _ = CAR.constant_view_update(mv, system(row(n), [q], ap.sigma, nothing), ap.mu,
                                        UnreadRule(), nothing)
        @test size(z.P, 1) == 1
        @test_throws SingularException prior(bl(row(n), [q]), Xc)
        # A factor with no moment drops its view, and the confidence of the view with it.
        Sn = copy(fp.sigma)
        Sn[1, :] .= Sn[:, 1] .= NaN
        r = CAR.bl_ready_preroll(views([1.0 0 0; 0 1 0], [q, q]), nothing, [0.2, 0.6], Sn,
                                 tau, T, Float64, false, BitVector([0, 1, 1]))
        @test r.views_conf == [0.6] && r.P == [1.0 0.0]
        # A loading on a constant factor takes the change of its mean to the asset.
        Sa, Sf, M = [4.0 1.0; 1.0 3.0], [2.0 0.0; 0.0 0.0], [0.5 1.5; -1.0 0.7]
        fs = system([0.0 1.0], [3.0], Sf, 0.75)
        pe = AugmentedBlackLittermanPrior(; a_views = views([1.0 0.0], [q]),
                                          f_views = views([0.0 1.0], [3.0]),
                                          a_constant = UnreadRule(),
                                          f_constant = UnreadRule())
        a, f, mu = CAR.joint_constant_view_update(pe, nothing, fs, [1.0, 2.0, 0.5, 1.0], Sa,
                                                  Sf, M)
        St = big.(Sf) + Diagonal([0, big"1e-40"])
        m, _ = view_limit([1.0, 2.0, 0.5, 1.0], [Sa M*St; St*M' St], [0.0 0.0 0.0 1.0],
                          [3.0], tau, 0.75)
        @test isapprox(mu, m; rtol = 1e-12)
        @test isnothing(a) && isempty(f.Q)
    end
end

@testset "A view across several constants reads a rule (#2973)" begin
    (; F, X, T) = cash_fixture(; T = 120, N = 6)
    c1, c2, q, tau = 0.0003, 0.0001, 0.001, 0.05
    Xc = hcat(X[:, 1:2], fill(c1, T), X[:, 3:6], fill(c2, T))
    n = size(Xc, 2)
    ap = prior(EmpiricalPrior(), Xc)
    nx, nf = ["a$i" for i in 1:n], ["f$i" for i in 1:4]
    sets = UniverseSets(; dict = Dict("nx" => nx, "nf" => nf, "cash" => ["a3", "a8"]))
    lce(v) = LinearConstraintEstimator(; val = v)
    bl(v = "a3 - a8 == $q"; kw...) = BlackLittermanPrior(; pe = EmpiricalPrior(), tau = tau,
                                                         views = lce(v), sets = sets, kw...)
    ratios(v; kw...) = VarianceRatioConstants(; val = v, kw...)
    r19 = [j == 8 ? 9 : 1 for j in 1:n]
    @testset "The numbers of the two forms" begin
        for kw in ((;), (; constant = EqualVarianceConstants()), (; constant = ratios(3)),
                   (; constant = ratios("cash" => 7)), (; constant = ratios(UniformValues())))
            mu = prior(bl(; kw...), Xc).mu
            @test isapprox(mu[[3, 8]], [0.0005, -0.0001]; rtol = 1e-10)
            @test mu[setdiff(1:n, [3, 8])] == ap.mu[setdiff(1:n, [3, 8])]
        end
        # Each form of a value for each asset gives the same ratio of one to nine.
        for r in (ratios(Dict("a3" => 1, "a8" => 9)), ratios(["a3" => 0.5, "a8" => 4.5]),
                  ratios("a8" => 9), ratios(["a3" => 2, "a1" => 50]; dval = 18), ratios(r19))
            mu = prior(bl(; constant = r), Xc).mu
            @test isapprox(mu[[3, 8]], [0.00034, -0.00026]; rtol = 1e-10)
            @test mu[setdiff(1:n, [3, 8])] == ap.mu[setdiff(1:n, [3, 8])]
        end
    end
    @testset "Black-Litterman, the limit at confidence $conf" for conf in (nothing, 0.75,
                                                                           [0.3, 0.9, 0.6])
        v = ["a3 - a8 == $q", "a3 + 2 * a8 == 0.002", "a1 - a8 == $q"]
        P, Q = zeros(3, n), [q, 0.002, q]
        P[1, [3, 8]], P[2, [3, 8]], P[3, [1, 8]] = [1, -1], [1, 2], [1, -1]
        for (rule, r) in ((EqualVarianceConstants(), ones(n)), (ratios(r19), r19))
            pr = prior(bl(v; views_conf = conf, constant = rule), Xc)
            m, S = view_limit(ap.mu, ap.sigma, P, Q, tau, conf; r = r)
            @test isapprox(pr.mu, m; rtol = 1e-10)
            @test isapprox(pr.sigma, ap.sigma + S; rtol = 1e-10)
        end
    end
    @testset "A view on one constant reads no rule" begin
        for v in ("a3 == $q", ["a3 == $q", "a8 == $q"], "a1 - a3 == $q", "a1 == $q")
            @test prior(bl(v; constant = UnreadRule()), Xc).mu == prior(bl(v), Xc).mu
        end
        @test_throws MethodError prior(bl(; constant = UnreadRule()), Xc)
    end
    @testset "The checks" begin
        for v in (0, -1.0, Inf, [1.0, 0.0], Dict("a3" => -1), "a3" => NaN)
            @test_throws DomainError ratios(v)
        end
        @test_throws CAR.IsEmptyError ratios(Float64[])
        @test_throws DomainError ratios(1; dval = 0)
        P = BlackLittermanViews(; P = [1.0 -1.0], Q = [q])
        for r in ("a3" => 2, UniformValues())
            @test_throws CAR.IsNothingError BlackLittermanPrior(; views = P,
                                                                constant = ratios(r))
        end
        @test BlackLittermanPrior(; views = P, constant = ratios([1, 2])).constant.val ==
              [1, 2]
        @test_throws DimensionMismatch prior(bl(; constant = ratios([1, 2])), Xc)
        # A name that does not resolve is reported as in every other value of an asset.
        bad = bl(; constant = ratios(["zz" => 2, "a8" => 9]))
        @test_throws ArgumentError prior(bad, Xc; strict = true)
        @test_logs (:warn, r"zz") match_mode = :any prior(bad, Xc)
        # The names need the axis that the views update.
        none = UniverseSets(; dict = Dict("nx" => nx))
        @test_throws DimensionMismatch CAR.constant_variance_ratios(ratios("f1" => 2), none,
                                                                    :tfkey, 4)
        @test CAR.constant_variance_ratios(ratios([1, 2]), none, :tfkey, 2) == [1, 2]
    end
    @testset "A subset of the assets keeps its ratios" begin
        i = [1, 3, 8]
        for r in (ratios(r19), ratios("a8" => 9))
            pv = CAR.port_opt_view(bl(; constant = r), i)
            @test isapprox(prior(pv, Xc[:, i]).mu[2:3], [0.00034, -0.00026]; rtol = 1e-10)
        end
        # An asset with no moment leaves the update, and each constant keeps its own ratio.
        Xg = copy(Xc)
        Xg[:, 2] .= NaN
        for r in (ratios(r19), ratios(["a2" => 5, "a8" => 9]))
            mu = prior(bl(; constant = r), Xg).mu
            @test isnan(mu[2])
            @test isapprox(mu[[3, 8]], [0.00034, -0.00026]; rtol = 1e-10)
        end
    end
    Fc = hcat(fill(c1, T), F[:, 1:2], fill(c2, T))
    fp = prior(EmpiricalPrior(), Fc)
    fr = [1, 1, 1, 9]
    Pf = [1.0 0 0 -1]
    @testset "The factor priors, $rule" for (rule, r) in
                                            ((EqualVarianceConstants(), ones(4)),
                                             (ratios(fr), fr), (ratios("f4" => 9), fr))
        kw = (; views = lce("f1 - f4 == $q"), sets = sets, tau = tau, constant = rule)
        for (pe, h) in ((FactorBlackLittermanPrior(; pe = EmpiricalPrior(), kw...), tau),
                        (BayesianBlackLittermanPrior(; pe = FactorPrior(; pe = EmpiricalPrior()), kw...), 1))
            pr = prior(pe, Xc, Fc)
            m, _ = view_limit(fp.mu, fp.sigma, Pf, [q], tau, nothing, h; r = r)
            @test isapprox(pr.f_pr.mu, m; rtol = 1e-8)
            @test isapprox(pr.mu, pr.rr.M * pr.f_pr.mu + pr.rr.b; rtol = 1e-8)
            # A constant asset loads on no factor, so its variance stays zero.
            @test iszero(pr.sigma[[3, 8], :]) && pr.mu[[3, 8]] == [c1, c2]
            # The ratios are those of the factors, so a view over the assets keeps them.
            @test CAR.port_opt_view(pe, 1:3).constant === rule
        end
    end
    @testset "The joint system reads one rule for each half" begin
        pe = AugmentedBlackLittermanPrior(; a_pe = EmpiricalPrior(),
                                          f_pe = EmpiricalPrior(),
                                          a_views = lce("a3 - a8 == $q"),
                                          f_views = lce("f1 - f4 == $q"), sets = sets,
                                          tau = tau, a_constant = ratios(r19),
                                          f_constant = ratios("f1" => 4))
        pr = prior(pe, Xc, Fc)
        @test isapprox(pr.mu[[3, 8]], [0.00034, -0.00026]; rtol = 1e-10)
        @test isapprox(pr.f_pr.mu[[1, 4]], [0.0003 + 0.0004 * 0.8, 0.0001 - 0.0004 * 0.2];
                       rtol = 1e-10)
        pv = CAR.port_opt_view(pe, [1, 3, 8])
        @test pv.a_constant.val == [1, 1, 9] && pv.f_constant === pe.f_constant
    end
    @testset "A factor with no moment leaves its ratio out" begin
        S, mu = copy(fp.sigma), copy(fp.mu)
        S[2, :] .= S[:, 2] .= mu[2] = NaN
        rdy = BitVector([1, 0, 1, 1])
        blp = CAR.bl_ready_preroll(lce("f1 - f4 == $q"), sets, nothing, S, tau, T, Float64,
                                   false, rdy)
        mv = CAR.positive_variance_mask(S[rdy, rdy])
        for r in (ratios(fr), ratios("f4" => 9))
            _, m = CAR.constant_view_update(mv, blp, mu[rdy], r, sets, :tfkey; msk = rdy)
            @test isapprox(m[[1, 3]], [0.00034, -0.00026]; rtol = 1e-10)
        end
    end
end

@testset "The Bayesian and the Factor priors print their rule (#2973)" begin
    sets = UniverseSets(; dict = Dict("nx" => ["f1", "f2"]))
    views = LinearConstraintEstimator(; val = "f1 == 0.001")
    # The lines of the outer struct hold no bar of a nested one. A field of `nothing` has
    # no line.
    printed(pe) = [m[1]
                   for m in eachmatch(r"(?m)^ *(\w+) [┼┴]",
                                      sprint(show, MIME"text/plain"(), pe))]
    for (T, names) in (BayesianBlackLittermanPrior =>
                           ["pe", "f_mp", "mp", "views", "sets", "views_conf", "constant", "rf", "tau",
                            "horizon_lift", "view_period"],
                       FactorBlackLittermanPrior =>
                           ["pe", "f_mp", "mp", "re", "ve", "rsd", "views", "sets", "views_conf",
                            "constant", "rf", "tau", "mtx_sqrt", "horizon_lift", "view_period"])
        pe = T(; sets = sets, views = views, views_conf = 0.5, tau = 0.05)
        @test printed(pe) == names
        # The name of the rule prints with or without its module.
        @test occursin(r"constant ┼ (PortfolioOptimisers\.)?EqualVarianceConstants\(\)",
                       sprint(show, MIME"text/plain"(), pe))
    end
end
