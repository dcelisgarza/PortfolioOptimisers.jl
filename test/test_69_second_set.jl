#=
The second algorithm set of the online portfolio selection family (issue #1177 on map #1148):
the confidence-weighted mean reversion, the anti-correlation rule, the expectation-maximisation
update in its Soft-Bayes online form, and the three weightings — the aggregating algorithm,
the top-k selection and the weak aggregating algorithm — with the constructor over
exponentiated-gradient experts.

Parity is measured against each paper's update written out by hand on the fixture, step for
step, and every rule takes the batch–online identity through the head at block sizes 10/7/1.
=#

# A rate that falls with the step, a probe for the online form's fixed-share pull: a
# Learning-Rate Schedule on the slot, and nothing else in the rule changes.
struct DecayRate <: PortfolioOptimisers.AbstractLearningRateSchedule
    eta0::Float64
end
function PortfolioOptimisers.learning_rate(r::DecayRate, t::Integer, ::Any)
    return r.eta0 / sqrt(t)
end

@testset "Online portfolio selection: the second set" begin
    using Test, PortfolioOptimisers, StableRNGs, LinearAlgebra, Statistics, Dates
    po = PortfolioOptimisers
    OPS = po.OnlinePortfolioSelection

    rng = StableRNG(11)
    T, N = 40, 4
    R = 0.02 .* randn(rng, T, N)
    X = 1 .+ R
    nx = ["A", "B", "C", "D"]
    ts = Date(2020, 1, 1) .+ Day.(0:(T - 1))
    rd = ReturnsResult(; nx = nx, X = R, ts = ts)
    rows(r, i) = po.port_opt_view(r, i, :)
    simplex = po.resolve_allocation_set(BoundedAllocationSet(), N, false, Float64)
    cap = po.resolve_allocation_set(BoundedAllocationSet(; wb = WeightBounds(0, 0.4)), N,
                                    false, Float64)

    # The library's path: W[t + 1, :] is the allocation after rows 1:t.
    function libpath(rule; kw...)
        opt = OPS(; rule = rule, kw...)
        W = zeros(T + 1, N)
        W[1, :] .= 1 / N
        for t in 1:T
            W[t + 1, :] .= optimise(opt, rows(rd, 1:t)).w
        end
        return W
    end
    # One raw call of the update on the bare simplex from a state seeded at w.
    function step(alg, w, x, rows = nothing)
        st = po.rule_state_seed(alg, w)
        return po.online_update!(alg, st, w, x, rows, simplex)
    end
    w0 = fill(1 / N, N)

    @testset "Confidence weighted mean reversion" begin
        # The 2013 paper's Algorithm 2, written out on full matrices. Its step 3 rescales the
        # covariance to trace 1 / N, the trace of the seed I / N².
        function cwmr_paper(X, phi, eps, var::Bool)
            nr, na = size(X)
            mu = fill(1 / na, na)
            S = Matrix(I, na, na) / na^2
            W = zeros(nr + 1, na)
            W[1, :] .= mu
            for t in 1:nr
                x = X[t, :]
                M = dot(mu, x)
                V = dot(x, S * x)
                Wt = dot(x, S * ones(na))
                xbar = dot(ones(na), S * x) / dot(ones(na), S * ones(na))
                if var
                    a = 2phi * V^2 - 2phi * xbar * V * Wt
                    b = 2phi * eps * V - 2phi * V * M + V - xbar * Wt
                    c = eps - M - phi * V
                else
                    a = (V - xbar * Wt + (phi^2 * V) / 2)^2 - (phi^4 * V^2) / 4
                    b = 2 * (eps - M) * (V - xbar * Wt + (phi^2 * V) / 2)
                    c = (eps - M)^2 - phi^2 * V
                end
                d = b^2 - 4a * c
                lam = d < 0 ? 0.0 : max(0.0, (-b + sqrt(d)) / (2a), (-b - sqrt(d)) / (2a))
                mu = po.project_simplex(mu - lam * S * (x - xbar * ones(na)))
                if var
                    S = inv(inv(S) + 2lam * phi * diagm(x .^ 2))
                else
                    u = (-lam * phi * V + sqrt(lam^2 * phi^2 * V^2 + 4V)) / 2
                    S = inv(inv(S) + lam * (phi / u) * diagm(x .^ 2))
                end
                S = S ./ (na * tr(S))
                W[t + 1, :] .= mu
            end
            return W
        end
        for (f, var) in ((VarianceUpdate(), true), (StandardDeviationUpdate(), false))
            Wl = libpath(ConfidenceWeightedMeanReversion(; formulation = f))
            @test isapprox(Wl, cwmr_paper(X, 2.0, 0.5, var); atol = 1e-10)
            @test all(isapprox.(sum(Wl; dims = 2), 1; atol = 1e-12))
        end
        # The two formulations differ from each other and both are passive when the
        # constraint already holds: a threshold above every return leaves the allocation
        # where it was, and the rescale keeps the belief at the trace 1 / N of its seed.
        @test !isapprox(libpath(ConfidenceWeightedMeanReversion()),
                        libpath(ConfidenceWeightedMeanReversion(;
                                                                formulation = StandardDeviationUpdate()));
                        atol = 1e-6)
        st = po.rule_state_seed(ConfidenceWeightedMeanReversion(), w0)
        @test st.sigma == fill(1 / N^2, N)
        stp, wp = step(ConfidenceWeightedMeanReversion(; eps = 2), w0, X[1, :])
        @test isapprox(wp, w0; atol = 1e-15)
        @test stp.sigma == fill(1 / N^2, N) && stp.n == 1
        # The belief's trace is rescaled to 1 / N after every step, and the step moves
        # the mean against the price relative.
        sta, wa = step(ConfidenceWeightedMeanReversion(), w0, X[1, :])
        @test isapprox(sum(sta.sigma), 1 / N; atol = 1e-15)
        @test !isapprox(wa, w0; atol = 1e-6)
        @test wa[argmax(X[1, :])] < w0[argmax(X[1, :])]
        # The quadratic's root: no real root, a line, both roots negative.
        @test po.nonneg_quadratic_root(1.0, 0.0, 1.0) == 0
        @test po.nonneg_quadratic_root(0.0, 2.0, -1.0) == 0.5
        @test po.nonneg_quadratic_root(0.0, 0.0, 1.0) == 0
        @test po.nonneg_quadratic_root(1.0, 3.0, 2.0) == 0
        @test po.nonneg_quadratic_root(1.0, -3.0, 2.0) == 2
        @test po.nonneg_quadratic_root(1.0, 0.0, 0.0) == 0
        # A small leading coefficient leaves the root of the line.
        @test po.nonneg_quadratic_root(1e-18, 0.05, -0.1) ≈ 2
        # The carrier: a view slices the diagonal, a copy aliases nothing, a merge refuses.
        v = po.port_opt_view(sta, [1, 3])
        @test v.sigma == sta.sigma[[1, 3]] && v.n == 1
        c = copy(sta)
        @test c.sigma == sta.sigma && c.sigma !== sta.sigma
        @test_throws ArgumentError po.merge_states(sta, c)
        @test_throws DomainError ConfidenceWeightedMeanReversion(; eps = -1)
        @test_throws DomainError ConfidenceWeightedMeanReversion(; phi = -1)
        @test_throws TypeError ConfidenceWeightedMeanReversion(;
                                                               proj = EntropicProjection())
        @test po.rows_needed(ConfidenceWeightedMeanReversion()) == 0
        # Under a cap the mean's projection is the Euclidean root.
        stc, wc = po.online_update!(ConfidenceWeightedMeanReversion(),
                                    po.rule_state_seed(ConfidenceWeightedMeanReversion(),
                                                       w0), w0, [1.5, 1.0, 0.8, 0.9],
                                    nothing, cap)
        @test all(wc .<= 0.4 + 1e-12) && isapprox(sum(wc), 1; atol = 1e-12)
    end

    @testset "Equal price relatives hold the book and the belief (#3254)" begin
        # The quotient of the weighted mean rounds, and the multiplier was then about 1e16.
        rng4 = StableRNG(3254)
        rel(T) = (one(T), T(1.01), T(0.97), T(1 + 1 / 3))
        for T in (Float64, Float32), f in (VarianceUpdate(), StandardDeviationUpdate()),
            c in rel(T), na in (3, 7, 20), _ in 1:20

            rule = ConfidenceWeightedMeanReversion(; formulation = f)
            u = rand(rng4, T, na)
            u ./= sum(u)
            set = po.resolve_allocation_set(BoundedAllocationSet(), na, false, T)
            s = rand(rng4, T, na)
            s ./= na * sum(s)
            upd(x) = po.online_update!(rule,
                                       po.ConfidenceWeightedMeanReversionState(1, copy(s),
                                                                               u), u, x,
                                       nothing, set)
            st, wn = upd(fill(c, na))
            @test wn ≈ u atol = 4 * eps(T)
            @test st.sigma ≈ s rtol = 4 * na * eps(T)
            @test po.belief_dispersion(s, fill(c, na)) === (c, zero(T))
            # An asset with no price relative takes no part, and the others hold.
            x = fill(c, na)
            x[2] = T(NaN)
            st, wn = upd(po.MarkedRelatives(x, .!isnan.(x)))
            keep = setdiff(1:na, 2)
            @test wn[keep] ≈ u[keep] ./ sum(u[keep]) atol = 8 * eps(T)
            @test iszero(wn[2])
            @test st.sigma ≈ s rtol = 8 * na * eps(T)
        end
        # Through the head: a market holiday and a day of one return hold the book.
        H = [-0.004 0.002 -0.007; 0.01 0.01 0.01; 0 0 0]
        fit(k) = optimise(OPS(; rule = ConfidenceWeightedMeanReversion()),
                          ReturnsResult(; nx = ["A", "B", "C"], X = H[1:k, :])).w
        @test fit(2) ≈ fit(1) atol = 1e-15
        @test fit(3) ≈ fit(1) atol = 1e-15
        # Almost equal relatives keep their digits. The reference is the formula of the paper
        # in `BigFloat`, and the last threshold makes the linear coefficient positive.
        setprecision(BigFloat, 512) do
            for f in (VarianceUpdate(), StandardDeviationUpdate()), e in (0.5, 1.02),
                spread in (1e-8, 1e-6, 1e-4, 1e-2), _ in 1:20

                na = 5
                x = 1 .+ spread .* randn(rng4, na)
                s = rand(rng4, na) ./ na^2
                u = rand(rng4, na)
                u ./= sum(u)
                bs, bx, bu = big.(s), big.(x), big.(u)
                V, W, M = dot(bs, bx .^ 2), dot(bs, bx), dot(bu, bx)
                h = V - W^2 / sum(bs)
                a, b, k = if f isa VarianceUpdate
                    4V * h, 4V * (e - M) + h, e - M - 2V
                else
                    h * (h + 4V), 2 * (e - M) * (h + 2V), (e - M)^2 - 4V
                end
                dd = b^2 - 4a * k
                lam = if dd < 0
                    big(0.0)
                else
                    max(0, (-b + sqrt(dd)) / (2a), (-b - sqrt(dd)) / (2a))
                end
                xb, d = po.belief_dispersion(s, x)
                @test d ≈ h rtol = 1e-6
                l = po.confidence_step(f, dot(s, x .^ 2), 2, d, dot(u, x), e)
                @test Float64(lam) ≈ l rtol = 1e-6 atol = 1e-12
            end
        end
    end

    @testset "Almost equal price relatives keep a finite belief (#3254)" begin
        # The gain of the standard deviation formulation was a quotient by the difference of
        # two almost equal numbers. It was `Inf`, and the belief was then `NaN`.
        rng5 = StableRNG(32541)
        fs = (VarianceUpdate(), StandardDeviationUpdate())
        for T in (Float64, Float32), f in fs, spread in (1e-8, 1e-6, 1e-4, 3e-4, 1e-2),
            na in (3, 10, 100), _ in 1:20

            x = T.(1 .+ spread .* randn(rng5, na))
            s = rand(rng5, T, na) .+ T(0.1)
            s ./= na * sum(s)
            u = rand(rng5, T, na)
            u ./= sum(u)
            rule = ConfidenceWeightedMeanReversion(; formulation = f)
            set = po.resolve_allocation_set(BoundedAllocationSet(), na, false, T)
            st, _ = po.online_update!(rule,
                                      po.ConfidenceWeightedMeanReversionState(1, copy(s),
                                                                              u), u, x,
                                      nothing, set)
            @test all(v -> isfinite(v) && v > 0, st.sigma)
            V = dot(s, x .^ 2)
            _, d = po.belief_dispersion(s, x)
            lam = po.confidence_step(f, V, 2, d, dot(u, x), T(0.5))
            # The gain of the paper in `BigFloat`.
            k = setprecision(BigFloat, 512) do
                l, bV, bx = big(lam), big(V), big.(x)
                g = if f isa VarianceUpdate
                    4 * l
                else
                    2 * l / ((-2 * l * bV + sqrt(4 * l^2 * bV^2 + 4 * bV)) / 2)
                end
                k = inv.(inv.(big.(s)) .+ g .* bx .^ 2)
                return T.(k ./ (na * sum(k)))
            end
            @test st.sigma ≈ k rtol = 64 * eps(T)
        end
        # A variance of zero gives no gain, as does a multiplier of zero.
        @test po.confidence_gain(StandardDeviationUpdate(), 0.0, 2, 0.0) === 0.0
        @test po.confidence_gain(StandardDeviationUpdate(), 0.0f0, 2, 0.5f0) === 0.0f0
    end

    @testset "Anti-correlation" begin
        # The paper's transfer written out with loops, on the last 2w rows of log relatives.
        # The helper's locals carry their own names: an assignment to `T` or `N` in a nested
        # function writes the testset's local.
        function anticor_paper(w, rows, wn)
            nr = size(rows, 1)
            L = log.(1 .+ rows[(nr - 2wn + 1):nr, :])
            L1, L2 = L[1:wn, :], L[(wn + 1):(2wn), :]
            na = length(w)
            mu1, mu2 = vec(mean(L1; dims = 1)), vec(mean(L2; dims = 1))
            s1, s2 = vec(std(L1; dims = 1)), vec(std(L2; dims = 1))
            cor = zeros(na, na)
            for i in 1:na, j in 1:na
                cv = sum((L1[:, i] .- mu1[i]) .* (L2[:, j] .- mu2[j])) / (wn - 1)
                cor[i, j] = (s1[i] == 0 || s2[j] == 0) ? 0.0 : cv / (s1[i] * s2[j])
            end
            claim = zeros(na, na)
            for i in 1:na, j in 1:na
                if i != j && mu2[i] >= mu2[j] && cor[i, j] > 0
                    claim[i, j] = cor[i, j] +
                                  (cor[i, i] < 0 ? abs(cor[i, i]) : 0.0) +
                                  (cor[j, j] < 0 ? abs(cor[j, j]) : 0.0)
                end
            end
            transfer = zeros(na, na)
            for i in 1:na
                s = sum(claim[i, :])
                if s > 0
                    transfer[i, :] .= w[i] .* claim[i, :] ./ s
                end
            end
            return [w[i] - sum(transfer[i, :]) + sum(transfer[:, i]) for i in 1:na]
        end
        # The paper's algorithm box: the transfers start from the wealth held at the end of
        # the period, `b̂_t = b_t ⊙ x_t / ⟨b_t, x_t⟩`, and before 2w rows the box returns it.
        Wbah = libpath(BuyAndHold())
        for wn in (2, 3, 5)
            alg = AntiCorrelation(; window = wn)
            @test po.rows_needed(alg) == 2wn
            W = libpath(alg)
            w = copy(w0)
            for t in 1:T
                wh = w .* X[t, :] ./ dot(w, X[t, :])
                q = t < 2wn ? wh : anticor_paper(wh, R[1:t, :], wn)
                @test isapprox(W[t + 1, :], q; atol = 1e-12)
                @test isapprox(sum(W[t + 1, :]), 1; atol = 1e-12)
                @test all(W[t + 1, :] .>= -1e-15)
                w = W[t + 1, :]
            end
            # The rule is buy-and-hold until 2w rows are held, and moves at the first full
            # window.
            @test isapprox(W[1:(2wn), :], Wbah[1:(2wn), :]; atol = 1e-14)
            @test !isapprox(W[2wn + 1, :], Wbah[2wn + 1, :]; atol = 1e-6)
            # The paper's prose starts the transfers from the allocation the period started
            # from, `b_t`, which is not the step taken: on the first full window the two
            # bases differ by the period's price drift.
            wt = W[2wn, :]
            @test !isapprox(W[2wn + 1, :], anticor_paper(wt, R[1:(2wn), :], wn);
                            atol = 1e-6)
        end
        # A hand window: asset 1's first-window column tracks asset 2's second-window
        # column, and asset 1 grew at least as much over the latest window, so wealth
        # moves from 1 to 2; a constant column has no correlation and takes part in no
        # claim.
        L = zeros(6, 3)
        L[1:3, 1] .= [0.01, 0.03, 0.02]
        L[4:6, 2] .= [0.01, 0.03, 0.02]
        L[4:6, 1] .= [0.05, 0.04, 0.06]
        cor, mu2 = po.lagged_window_correlation(L[1:3, :], L[4:6, :])
        @test isapprox(cor[1, 2], 1; atol = 1e-12)
        @test cor[:, 3] == zeros(3) && cor[3, :] == zeros(3)
        @test mu2 == vec(mean(L[4:6, :]; dims = 1))
        claim = po.anticorrelation_claims(cor, mu2)
        @test claim[1, 2] > 0 && claim[2, 1] == 0 && all(claim[:, 3] .== 0)
        q = po.wealth_transfer(fill(1 / 3, 3), claim)
        @test q[2] > 1 / 3 && q[1] < 1 / 3 && q[3] == 1 / 3
        @test isapprox(sum(q), 1; atol = 1e-15)
        # Through the update on returns whose log relatives are that window: the transfers
        # start from the wealth held after the last row, so the held allocation is adjusted
        # by that row's relative first.
        rows3 = expm1.(L)
        x3 = 1 .+ rows3[end, :]
        wh3 = fill(1 / 3, 3) .* x3 ./ dot(fill(1 / 3, 3), x3)
        _, w3 = step(AntiCorrelation(; window = 3), fill(1 / 3, 3), x3,
                     ReturnsResult(; nx = ["A", "B", "C"], X = rows3))
        @test isapprox(w3, po.wealth_transfer(wh3, claim); atol = 1e-12)
        @test !isapprox(w3, q; atol = 1e-6)
        # The logarithm of a price relative is `log1p` of the return. The correlation
        # cancels the mean of each window, so a small return that loses its precision in
        # `1 + r` moves the step: on this window the two kernels are 6e-11 apart, and the
        # rule takes the accurate one. A gap reads as a flat log return on that kernel.
        Rt = 1.0e-7 .* randn(StableRNG(1), 6, N)
        Rt[2, N] = NaN
        Lt = log1p.(ifelse.(isfinite.(Rt), Rt, zero(eltype(Rt))))
        cort, mu2t = po.lagged_window_correlation(view(Lt, 1:3, :), view(Lt, 4:6, :))
        xt = po.price_relative.(Rt[6, :])
        wht = po.price_adjusted_allocation(w0, xt)
        qt = po.wealth_transfer(wht, po.anticorrelation_claims(cort, mu2t))
        _, wt3 = step(AntiCorrelation(; window = 3), w0, xt,
                      ReturnsResult(; nx = nx, X = Rt))
        @test wt3 == po.project(EuclideanProjection(), simplex, qt, wht)
        Ll = log.(po.price_relative.(Rt))
        corl, mu2l = po.lagged_window_correlation(view(Ll, 1:3, :), view(Ll, 4:6, :))
        @test !isapprox(wt3,
                        po.project(EuclideanProjection(), simplex,
                                   po.wealth_transfer(wht,
                                                      po.anticorrelation_claims(corl, mu2l)),
                                   wht); atol = 1e-12)
        @test po.rule_state_seed(AntiCorrelation(), w0).u === w0
        @test_throws DomainError AntiCorrelation(; window = 1)
        @test_throws TypeError AntiCorrelation(; proj = EntropicProjection())
    end

    @testset "Expectation maximisation, Soft-Bayes" begin
        alg = ExpectationMaximisation(; eta = 0.3)
        x = X[1, :]
        st, w1 = step(alg, w0, x)
        g = x ./ dot(w0, x)
        # The step sums to one up to rounding, and the Euclidean projection renormalises
        # such a step (#1308), so the pin divides by the sum.
        q = w0 .* (1 - 0.3 .+ 0.3 .* g)
        @test w1 == q ./ sum(q)
        @test isapprox(sum(w1), 1; atol = 1e-15)
        @test st.n == 1 && st.w1 == w0
        # The convex combination of holding and Cover's posterior.
        @test isapprox(w1, 0.7 .* w0 .+ 0.3 .* w0 .* x ./ dot(w0, x); atol = 1e-15)
        # It is not the exponentiated gradient, and no weight grows by more than 1 + eta.
        _, we = step(ExponentiatedGradient(; eta = 0.3), w0, x)
        @test !isapprox(w1, we; atol = 1e-6)
        @test all(w1 ./ w0 .<= 1 + 0.3 + 1e-15)
        # The whole path is the plain recursion.
        W = libpath(alg)
        w = copy(w0)
        for t in 1:T
            w = w .* (1 - 0.3 .+ 0.3 .* X[t, :] ./ dot(w, X[t, :]))
            @test isapprox(W[t + 1, :], w; atol = 1e-14)
        end
        # A rate slot answers the same rate at every step, so the pull vanishes; a rate
        # that falls pulls towards the Start Allocation by the online form's fixed share.
        @test po.learning_rate(0.3, 7, nothing) == 0.3
        dalg = ExpectationMaximisation(; eta = DecayRate(0.3))
        wd = copy(w0)
        stt = po.rule_state_seed(dalg, w0)
        for t in 1:5
            stt, wn = po.online_update!(dalg, stt, wd, X[t, :], nothing, simplex)
            eta_t, eta_n = 0.3 / sqrt(t), 0.3 / sqrt(t + 1)
            plain = wd .* (1 - eta_t .+ eta_t .* X[t, :] ./ dot(wd, X[t, :]))
            @test isapprox(wn, plain .* (eta_n / eta_t) .+ (1 - eta_n / eta_t) .* w0;
                           atol = 1e-14)
            @test isapprox(sum(wn), 1; atol = 1e-14)
            wd = wn
        end
        # Under the self-confident rate the online form's pull is capped at √(t / (t + 1)),
        # the paper's ceiling for that rate. On the fixture the rate sits at its cap of one
        # over the whole run, so the plain form would pull nothing and every step would be
        # Cover's mixture; under the ceiling every weight keeps at least O(1/t) of its
        # start. The hand recursion reads the running excess C₁ at the played allocation.
        function softbayes_sc(X, max_eta; cap)
            nr, na = size(X)
            W = zeros(nr + 1, na)
            W[1, :] .= 1 / na
            C1 = 0.0
            rate(c) = c > 0 ? min(sqrt(2 * log(na) / c), max_eta) : max_eta
            for t in 1:nr
                w = W[t, :]
                x = X[t, :]
                eta_t = rate(C1)
                g = x ./ dot(w, x)
                q = w .* (1 - eta_t .+ eta_t .* g)
                C1 += maximum(g) - 1
                ratio = rate(C1) / eta_t
                if cap
                    ratio = min(ratio, sqrt(t / (t + 1)))
                end
                W[t + 1, :] .= ratio .* q .+ (1 - ratio) ./ na
            end
            return W
        end
        salg = ExpectationMaximisation(; eta = SelfConfidentRate())
        Ws = libpath(salg)
        @test isapprox(Ws, softbayes_sc(X, 1.0; cap = true); atol = 1e-14)
        @test !isapprox(Ws, softbayes_sc(X, 1.0; cap = false); atol = 1e-6)
        @test all(all(Ws[t + 1, :] .>= (1 - sqrt(t / (t + 1))) / N) for t in 1:T)
        @test po.correction_ratio_cap(SelfConfidentRate(), 3) == sqrt(3 / 4)
        @test po.correction_ratio_cap(0.3, 3) == 1
        @test po.correction_ratio_cap(DecayRate(0.3), 3) == 1
        # The falling regime: returns five times the fixture's take the running excess past
        # 2 log N, so the rate leaves its cap and falls, and the same recursion holds.
        R5 = 5 .* R
        X5 = 1 .+ R5
        rd5 = ReturnsResult(; nx = nx, X = R5, ts = ts)
        W5 = zeros(T + 1, N)
        W5[1, :] .= 1 / N
        for t in 1:T
            W5[t + 1, :] .= optimise(OPS(; rule = salg), rows(rd5, 1:t)).w
        end
        @test isapprox(W5, softbayes_sc(X5, 1.0; cap = true); atol = 1e-13)
        st5 = po.rule_state_seed(salg, w0)
        w5 = copy(w0)
        etas = Float64[]
        for t in 1:T
            push!(etas, po.learning_rate(salg.eta, t, st5))
            st5, w5 = po.online_update!(salg, st5, w5, X5[t, :], nothing, simplex)
        end
        @test etas[end] < 1 && issorted(etas; rev = true)
        @test_throws DomainError ExpectationMaximisation(; eta = 0)
        @test_throws DomainError ExpectationMaximisation(; eta = 1)
        @test_throws TypeError ExpectationMaximisation(; proj = EntropicProjection())
        # The carrier: a view renormalises the prior, a copy aliases nothing.
        v = po.port_opt_view(st, [1, 2])
        @test v.w1 == [0.5, 0.5] && v.n == 1
        c = copy(st)
        @test c.w1 == st.w1 && c.w1 !== st.w1
        @test_throws ArgumentError po.merge_states(st, c)
        # As a weighting over experts.
        mix = ExpertMixture(; experts = [BuyAndHold(), ExponentiatedGradient()],
                            weighting = ExpectationMaximisation(; eta = 0.5))
        r = optimise(OPS(; rule = mix), rd)
        @test isapprox(sum(r.w), 1; atol = 1e-12)
    end

    @testset "Aggregating algorithm" begin
        x = X[1, :]
        _, w1 = step(AggregatingAlgorithm(; eta = 0.5), w0, x)
        @test isapprox(w1, w0 .* x .^ 0.5 ./ sum(w0 .* x .^ 0.5); atol = 1e-15)
        # At eta = 1 it is buy-and-hold, on the head and on the mixture.
        @test isapprox(libpath(AggregatingAlgorithm()), libpath(BuyAndHold()); atol = 1e-14)
        up = UniversalPortfolio(; N = N, n_experts = 30, seed = 5)
        upa = UniversalPortfolio(; N = N, n_experts = 30, seed = 5,
                                 weighting = AggregatingAlgorithm())
        @test isapprox(libpath(up), libpath(upa); atol = 1e-14)
        # Below one it discounts the evidence: the weights sit between uniform and
        # buy-and-hold's.
        W = libpath(AggregatingAlgorithm(; eta = 0.5))
        Wb = libpath(BuyAndHold())
        @test all(abs.(W[end, :] .- 1 / N) .< abs.(Wb[end, :] .- 1 / N) .+ 1e-12)
        @test po.rule_state_seed(AggregatingAlgorithm(), w0).u == w0
        @test po.rows_needed(AggregatingAlgorithm()) == 0
        @test_throws DomainError AggregatingAlgorithm(; eta = 0)
        @test_throws TypeError AggregatingAlgorithm(; proj = EuclideanProjection())
    end

    @testset "Top-k selection" begin
        # The paper's CORN-K combination, its Equation 8 under Algorithm 3: a uniform q on
        # the top k, times each one's wealth, normalised.
        alg = TopK(; k = 2)
        W = libpath(alg)
        G = zeros(N)
        for t in 1:T
            G .+= log.(X[t, :])
            top = sortperm(G; rev = true)[1:2]
            q = zeros(N)
            q[top] .= 0.5 .* exp.(G[top])
            q ./= sum(q)
            @test isapprox(W[t + 1, :], q; atol = 1e-14)
            @test count(>(1e-12), W[t + 1, :]) == 2
        end
        # At k = N the rule weights every asset by its wealth from a unit start, which is
        # buy-and-hold from the uniform allocation.
        @test isapprox(libpath(TopK(; k = N)), libpath(BuyAndHold()); atol = 1e-14)
        # Equal wealth breaks ties by index.
        st = po.rule_state_seed(alg, w0)
        _, w1 = po.online_update!(alg, st, w0, ones(N), nothing, simplex)
        @test w1 == [0.5, 0.5, 0.0, 0.0]
        @test st.G == zeros(N) && st.p0 == w0
        # At k = 1 the mixture holds its best expert's next allocation.
        experts = [BuyAndHold(), ExponentiatedGradient(; eta = 0.5), NewtonStep()]
        mix = ExpertMixture(; experts = experts, weighting = TopK(; k = 1))
        o = po.partial_fit!(OPS(; rule = mix), rows(rd, 1:20))
        Se = [prod(dot(h, x)
                   for (h, x) in zip(eachrow(libpath(e)[1:20, :]), eachrow(X[1:20, :])))
              for e in experts]
        best = argmax(Se)
        @test optimise(o).w == libpath(experts[best])[21, :]
        @test_throws DomainError TopK(; k = 0)
        @test_throws DomainError optimise(OPS(; rule = TopK(; k = N + 1)), rd)
        @test_throws TypeError TopK(; proj = EntropicProjection())
        # The carrier: a view slices the wealth and renormalises the prior.
        st2, _ = po.online_update!(alg, po.rule_state_seed(alg, w0), w0, X[1, :], nothing,
                                   simplex)
        v = po.port_opt_view(st2, [2, 4])
        @test v.G == st2.G[[2, 4]] && v.p0 == [0.5, 0.5] && v.n == 1
        c = copy(st2)
        @test c.G == st2.G && c.G !== st2.G && c.p0 !== st2.p0
        @test_throws ArgumentError po.merge_states(st2, c)
        # Under a cap the selection is projected in the Euclidean geometry.
        _, wc = po.online_update!(TopK(; k = 1), po.rule_state_seed(TopK(; k = 1), w0), w0,
                                  X[1, :], nothing, cap)
        @test maximum(wc) <= 0.4 + 1e-12 && isapprox(sum(wc), 1; atol = 1e-12)
    end

    @testset "Weak aggregating algorithm and the exponentiated-gradient constructor" begin
        etas = [0.05, 0.1, 0.2]
        mix = AggregatingExponentialGradient(; etas = etas)
        @test isa(mix, ExpertMixture) && isa(mix.weighting, WeakAggregatingAlgorithm)
        @test [e.eta for e in mix.experts] == etas
        @test length(AggregatingExponentialGradient().experts) == 20
        # The papers' recursion by hand: experts' paths, cumulative log wealth, the weight
        # p0 exp(G_t / sqrt(t + 1)), the linear blend of the experts' next allocations.
        E = [libpath(ExponentiatedGradient(; eta = eta)) for eta in etas]
        W = libpath(mix)
        G = zeros(length(etas))
        @test W[1, :] == w0
        for t in 1:T
            for (k, e) in enumerate(E)
                G[k] += log(dot(e[t, :], X[t, :]))
            end
            p = exp.(G ./ sqrt(t + 1)) ./ 3
            p ./= sum(p)
            @test isapprox(W[t + 1, :], sum(p[k] .* E[k][t + 1, :] for k in 1:3);
                           atol = 1e-13)
        end
        # The decay distinguishes it from the wealth weighting and from the top expert:
        # after t rows the log-odds between two experts are their wealth gap over
        # sqrt(t + 1), not the gap itself.
        o = po.partial_fit!(OPS(; rule = mix), rows(rd, 1:T))
        p = o.cache.st.p
        @test isapprox(log(p[1] / p[3]), (G[1] - G[3]) / sqrt(T + 1); atol = 1e-12)
        ob = po.partial_fit!(OPS(; rule = ExpertMixture(; experts = mix.experts)),
                             rows(rd, 1:T))
        @test isapprox(log(ob.cache.st.p[1] / ob.cache.st.p[3]), G[1] - G[3]; atol = 1e-12)
        # The prior is the mixture's p0.
        mixp = ExpertMixture(; experts = mix.experts,
                             weighting = WeakAggregatingAlgorithm(), p0 = [0.5, 0.25, 0.25])
        op = po.partial_fit!(OPS(; rule = mixp), rows(rd, 1:T))
        pp = op.cache.st.p
        @test isapprox(log(pp[1] / pp[3]), log(2) + (G[1] - G[3]) / sqrt(T + 1);
                       atol = 1e-12)
        @test op.cache.st.pst.p0 == [0.5, 0.25, 0.25]
        # On the head it weights the assets by their wealth at the shrinking rate.
        Wh = libpath(WeakAggregatingAlgorithm())
        Gh = zeros(N)
        for t in 1:T
            Gh .+= log.(X[t, :])
            q = w0 .* exp.(Gh ./ sqrt(t + 1))
            @test isapprox(Wh[t + 1, :], q ./ sum(q); atol = 1e-14)
        end
        @test po.rows_needed(WeakAggregatingAlgorithm()) == 0
        @test_throws TypeError WeakAggregatingAlgorithm(; proj = EuclideanProjection())
        @test_throws Exception AggregatingExponentialGradient(; etas = Float64[])
        @test_throws Exception AggregatingExponentialGradient(; etas = [0.1, -0.1])
    end

    #=
    The claims the docstrings state, pinned with numbers when the file was swept (#1194).
    Each block names the docstring it checks.
    =#
    @testset "Swept claims" begin
        # `VarianceUpdate` and `StandardDeviationUpdate`: the root makes the constraint hold
        # with equality at the mean step and at the full rank-one update of the inverse
        # covariance, not at its diagonal; `sqrt(U_t)` is the standard deviation of that
        # update; and the multiplier is zero when the constraint holds at the current belief.
        rngc = StableRNG(3)
        for trial in 1:200
            xc = 1 .+ 0.05 .* randn(rngc, N)
            sc = 0.01 .+ 0.05 .* rand(rngc, N)
            wc = rand(rngc, N)
            wc ./= sum(wc)
            M, V, Wt = dot(wc, xc), dot(sc, xc .^ 2), dot(sc, xc)
            xbar, dc = po.belief_dispersion(sc, xc)
            @test xbar ≈ Wt / sum(sc)
            @test dc ≈ V - xbar * Wt rtol = 1e-9
            for (f, var) in ((VarianceUpdate(), true), (StandardDeviationUpdate(), false))
                spread(S) = var ? dot(xc, S * xc) : sqrt(dot(xc, S * xc))
                lam = po.confidence_step(f, V, 2.0, dc, M, 0.5)
                @test lam > 0
                gam = po.confidence_gain(f, lam, 2.0, V)
                mun = wc .- lam .* sc .* (xc .- xbar)
                Sf = inv(inv(Matrix(Diagonal(sc))) + gam * xc * xc')
                @test isapprox(dot(mun, xc) + 2.0 * spread(Sf), 0.5; atol = 1e-10)
                if !var
                    u = (-lam * 2.0 * V + sqrt(lam^2 * 4.0 * V^2 + 4 * V)) / 2
                    @test isapprox(u, sqrt(dot(xc, Sf * xc)); rtol = 1e-6)
                end
                # A threshold the current belief already meets moves nothing.
                epsh = M + 2.0 * spread(Diagonal(sc)) + 0.01
                @test po.confidence_step(f, V, 2.0, dc, M, epsh) == 0
            end
        end
        # `ExpectationMaximisation`: the step is a share `eta` of the way to the wealth held,
        # a weight rises by at most `eta` and falls to no less than `1 - eta` of itself, and a
        # small weight can grow by far more than the factor `1 + eta`.
        eta = 0.3
        for trial in 1:200
            we = rand(rngc, N)
            we ./= sum(we)
            xe = exp.(2 .* randn(rngc, N))
            st, wn = step(ExpectationMaximisation(; eta = eta), we, xe)
            @test isapprox(wn,
                           (1 - eta) .* we .+ eta .* po.price_adjusted_allocation(we, xe);
                           atol = 1e-14)
            @test all(wn .<= (1 - eta) .* we .+ eta .+ 1e-15)
            @test all(wn .>= (1 - eta) .* we .- 1e-15)
        end
        _, wg = step(ExpectationMaximisation(; eta = eta), [0.1, 0.9, 0.0, 0.0],
                     [10.0, 1.0, 1.0, 1.0])
        @test wg[1] / 0.1 > 1 + 4 * eta
        # `AggregatingAlgorithm`: the weight is the start weight times the wealth raised to
        # `eta`; a large rate gathers the weight on the wealthiest asset, which is `TopK` at
        # k = 1, and a small rate keeps the start.
        Gc = vec(sum(log.(X); dims = 1))
        for r in (0.5, 2.0)
            q = w0 .* exp.(r .* Gc)
            @test isapprox(libpath(AggregatingAlgorithm(; eta = r))[end, :], q ./ sum(q);
                           atol = 1e-12)
        end
        @test isapprox(libpath(AggregatingAlgorithm(; eta = 1.0e4))[end, :],
                       libpath(TopK(; k = 1))[end, :]; atol = 1e-12)
        @test isapprox(libpath(AggregatingAlgorithm(; eta = 1.0e-9))[end, :], w0;
                       atol = 1e-9)
        # `AntiCorrelation`: the transfers out of an asset sum to what it holds or to zero.
        wh = rand(rngc, N)
        wh ./= sum(wh)
        corr, mu2c = po.lagged_window_correlation(log1p.(R[1:5, :]), log1p.(R[6:10, :]))
        claimc = po.anticorrelation_claims(corr, mu2c)
        @test all(iszero, diag(claimc))
        for i in 1:N
            total = sum(claimc[i, :])
            out = total > 0 ? wh[i] : 0.0
            @test isapprox(sum(wh[i] .* claimc[i, :] ./ max(total, eps())), out;
                           atol = 1e-15)
        end
        # The paper's headline, the uniform buy-and-hold mixture over the windows, is the
        # default weighting and the default prior of `ExpertMixture`.
        anti = ExpertMixture(; experts = [AntiCorrelation(; window = wn) for wn in 2:4])
        @test isa(anti.weighting, BuyAndHold) && isnothing(anti.p0)
    end

    @testset "The batch-online identity is exact at every block size" begin
        for alg in (ConfidenceWeightedMeanReversion(),
                    ConfidenceWeightedMeanReversion(; formulation = StandardDeviationUpdate()),
                    AntiCorrelation(; window = 3), ExpectationMaximisation(),
                    AggregatingAlgorithm(; eta = 0.5), TopK(; k = 2), WeakAggregatingAlgorithm(),
                    AggregatingExponentialGradient(; etas = [0.05, 0.1]),
                    ExpertMixture(; experts = [BuyAndHold(), NewtonStep()], weighting = TopK(; k = 1)),
                    ExpertMixture(; experts = [BuyAndHold(), NewtonStep()],
                                  weighting = AggregatingAlgorithm(; eta = 0.5)),
                    ExpertMixture(; experts = [BuyAndHold(), NewtonStep()],
                                  weighting = ExpectationMaximisation()))
            opt = OPS(; rule = alg)
            o = po.partial_fit!(opt, rows(rd, 1:10))
            o = po.partial_fit!(o, rows(rd, 11:17))
            o = po.partial_fit!(o, rows(rd, 18:18))
            a = optimise(o)
            b = optimise(opt, rows(rd, 1:18))
            @test a.w == b.w
            @test isa(a.retcode, OptimisationSuccess)
            @test po.observation_count(o) == 18
            # A view of the stepped head slices every carrier of the tree.
            v = po.port_opt_view(o, [1, 3])
            @test length(optimise(v).w) == 2
        end
    end
end
