# The level of the returns cancels from a dispersion with no rounding (#3289). Each expected value
# is zero by the definition of the measure, or the definition in `BigFloat`.
using PortfolioOptimisers, StatsBase, Test, StableRNGs, LinearAlgebra
@testset "The level of the returns in a dispersion" begin
    PO = PortfolioOptimisers
    rng = StableRNG(3289)
    T = 252
    u = rand(rng, T)
    u[[3, 90, 91]] .= 0
    weights = (nothing, AnalyticWeights(fill(0.5, T)), AnalyticWeights(u),
               FrequencyWeights(rand(rng, 0:4, T)), FrequencyWeights(fill(3, T)))
    cvar(a, w) = ConditionalValueatRisk(; alpha = a, w = w)
    dispersions = (w -> OWA_GMD(; w = w),
                   w -> OrderedWeightsArray(; owa = owa_l_moment, w = w),
                   w -> OrderedWeightsArray(; owa = S -> owa_l_moment(S, 3), w = w),
                   w -> OrderedWeightsArray(; owa = LinearMoment(; k = 4), w = w),
                   w -> OrderedWeightsArray(;
                                            owa = LinearMoment(; k = 4,
                                                               fractional_count = PolynomialCount()),
                                            w = w), w -> OWA_RG(; w = w),
                   w -> OrderedWeightsArray(; owa = owa_cvar_rg, w = w),
                   w -> OrderedWeightsArray(; owa = owa_tg_rg, w = w),
                   w -> OWA_CVaR_RG(; alpha = 0.05, beta = 0.2, w = w),
                   w -> OWA_TG_RG(; alpha = 0.05, beta = 0.2, w = w),
                   # One tail is a distortion of its own, and the other one an interpolant.
                   w -> OrderedWeightsArrayRange(; owa_lo = owa_cvar,
                                                 owa_hi = reverse ∘
                                                          (S -> owa_cvar(S, 0.21)), w = w),
                   w -> ConditionalValueatRiskRange(; alpha = 0.05, beta = 0.2, w = w),
                   w -> GenericValueatRiskRange(; loss = cvar(0.05, w), gain = cvar(0.2, w)),
                   w -> GenericValueatRiskRange(; loss = ValueatRisk(; w = w),
                                                gain = cvar(0.2, w)))
    @testset "A constant series has no dispersion" begin
        for f in dispersions, w in weights, level in (1e-4, -3.7, 0.3f0)
            v = f(w)(fill(level, T))
            # The sign of the zero gives the sign of an infinite ratio.
            @test iszero(v) && !signbit(v)
        end
        # The conditional tail loss of a constant series is its loss.
        for w in weights, a in (0.05, 0.3, 1.0)
            @test cvar(a, w)(fill(1e-4, T)) == -1e-4
        end
    end
    @testset "The ratio of a portfolio of cash" begin
        X = fill(1e-4, T, 2)
        pr = LowOrderPrior(; X = X, mu = [1e-4, 1e-4], sigma = [1e-4 0; 0 1e-4])
        for f in dispersions, w in weights
            @test expected_ratio(f(w), ArithmeticReturn(), [0.5, 0.5], pr) == Inf
        end
    end
    @testset "A shift of the returns does not change a dispersion" begin
        # The returns are whole numbers of 2^-30 below 2^-10, so the shift is exact.
        x = rand(rng, (-2 ^ 20):(2 ^ 20), T) ./ 2^30
        for f in dispersions, w in weights
            r = f(w)
            @test r(x .+ 2^10) ≈ r(x) rtol = 1e-12
        end
    end
    @testset "Weights with a sum that is not zero keep their value" begin
        x = 1e-4 .+ 1e-2 .* randn(rng, T)
        big_owa(owa) = Float64(dot(big.(owa), sort(big.(x))))
        for owa in
            (randn(rng, T), owa_cvar(T), owa_tg(T), owa_wr(T), LinearMoment(; k = 3)(T),
             owa_gmd(T) .+ 1e-6, big.(owa_cvar(T)))
            @test OrderedWeightsArray(; owa = owa)(x) ≈ big_owa(owa) rtol = 1e-12
        end
        # An order of three meets the running maximum, so a constant series has a risk.
        lm = LinearMoment(; k = 3)
        for w in weights[1:3]
            v = OrderedWeightsArray(; owa = lm, w = w)(fill(1e-4, T))
            n = isnothing(w) || allequal(w) ? T : PO.owa_moment_count(w)
            s = isinteger(n) ? sum(lm(Int(n))) : PO.owa_count_distortion(lm, n, :owa).total
            @test v ≈ 1e-4 * s rtol = 1e-10
            @test v > 1e-8
        end
        # Exact numbers take an exact test of the sum.
        @test OrderedWeightsArray(; owa = [-1 // 2, 0 // 1, 1 // 2])([3 // 1, 1 // 1,
                                                                      2 // 1]) === 1 // 1
        # The total of each distortion is its value at one with its jumps.
        aw = weights[3]
        for f in
            (owa_gmd, owa_l_moment, LinearMoment(; k = 3), owa_cvar, owa_tg, owa_wr, owa_rg,
             owa_cvar_rg, owa_tg_rg, reverse ∘ owa_tg, S -> owa_cvar(S, 0.21))
            d = PO.owa_distortion(f, aw, T, :owa)
            for e in (d, -d, reverse(d), PO.arrange_distortion(d))
                @test e.total ≈ PO.distortion_value(e, 1.0) + e.lo + e.hi atol = 1e-10
            end
        end
        poly = PO.owa_distortion(LinearMoment(; k = 3,
                                              fractional_count = PolynomialCount()), aw, T,
                                 :owa)
        cv = PO.owa_distortion(owa_cvar, aw, T, :owa)
        @test poly.total > 0 && (poly - cv).total ≈ poly.total + 1
        @test (cv - poly).total ≈ -1 - poly.total && (poly - poly).total == 0
        @test reverse(poly).total == poly.total
    end
    @testset "A small range keeps its digits beside a large level" begin
        x = 1e-4 .+ 1e-10 .* randn(rng, T)
        # The difference of two near returns is exact.
        y = x .- x[1]
        for f in dispersions, w in weights
            r = f(w)
            @test r(x) ≈ r(y) rtol = 1e-12
        end
    end
    @testset "An observation of weight zero does not set the level" begin
        x = [0.02, -0.03, 0.01, 1e12, -0.01, -1e12]
        w = pweights([1.0, 2, 1, 0, 3, 0])
        for a in (0.2, 1 - 1e-12, 1.0)
            v = ConditionalValueatRisk(; alpha = a, w = w)(x)
            @test v ≈
                  ConditionalValueatRisk(; alpha = a, w = pweights(w[[1, 2, 3, 5]]))(x[[1,
                                                                                        2,
                                                                                        3,
                                                                                        5]]) rtol = 1e-12
        end
        @test ConditionalValueatRisk(; alpha = 1, w = w)(x) ≈ 0.06 / 7 rtol = 1e-12
    end
    @testset "An entry of very small weight far from the tail does not set the digits" begin
        # The entry after the tail takes the rest of the level, a mass near 1e-13 here.
        x = [0.01, 0.02, 0.03, 0.04, 1e6]
        w = pweights([1.0, 1, 1, 1, 1])
        ref = Float64(-(sum(big.(x[1:4])) + (big(0.8 + 1e-13) * 5 - 4) * big(1e6)) /
                      (big(0.8 + 1e-13) * 5))
        @test cvar(0.8 + 1e-13, w)(x) ≈ ref rtol = 1e-7
        @test cvar(0.8, w)(x) ≈ -0.025 rtol = 1e-12
        # A very small weight at the end of the sample, at the level one.
        u = pweights([1.0, 1, 1, 1, 1e-20])
        @test cvar(1.0, u)(x) ≈ -0.025 rtol = 1e-12
        # The weights of the worst return give the other returns no term.
        @test OWA_WR()([0.01, 1e12, 1e12, 1e12]) == -0.01
    end
    @testset "The value behind the risk contributions of a generic range" begin
        for w in weights
            r = GenericValueatRiskRange(; loss = cvar(0.05, w), gain = cvar(0.2, w))
            @test PO.worst_case_risk(r, fill(1e-4, T), (nothing, nothing)) == 0
        end
    end
    @testset "An infinite return keeps its path" begin
        x = [-Inf, 0.3, -Inf, 0.1, -Inf]
        @test OrderedWeightsArray(; owa = [0.0, 0, 0, -1, 1])(x) ≈ 0.2
        @test OrderedWeightsArray(; owa = [0.0, -1, 0, 1, 0])([0.1, -Inf, 0.2, Inf, 0.4]) ≈
              0.3
        @test OWA_GMD()(x) == Inf
        @test ConditionalValueatRiskRange(; alpha = 0.2, beta = 0.2)(x) == Inf
    end
end
