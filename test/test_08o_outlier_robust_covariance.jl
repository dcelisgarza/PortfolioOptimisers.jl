#=
The robust covariance estimators of #2025: the minimum covariance determinant
(`MinimumCovarianceDeterminant`, with the searches `DetMCD` and `FastMCD`) and Tyler's M-estimator
(`TylerCovariance`), with the location adapter `RobustExpectedReturns`.

The reference values come from R 4.5.3 with `robustbase` 0.99-7 (`covMcd` with
`nsamp = "deterministic"`, `Qn`) and `ICSNP` 1.1-3 (`tyler.shape` and `HR.Mest`, with a tight
tolerance). The other tests check the properties that define each estimator: the resistance
to outliers, the agreement with the sample covariance on clean data, the fixed points of the
C-step and of the Tyler equations, the closed forms of the factors, the determinism of the
searches and the refusals.
=#
using Test, PortfolioOptimisers, Statistics, StatsBase, LinearAlgebra, StableRNGs, Random

const POR = PortfolioOptimisers
const StatsAPI = PortfolioOptimisers.StatsAPI

function robust_test_sample(rng, n, p; nbad = 0, shift = 8)
    A = randn(rng, p, p)
    L = cholesky(A * A' + I).L
    X = Matrix((L * randn(rng, p, n))')
    clean = copy(X)
    bad = sort(randperm(rng, n)[1:nbad])
    X[bad, :] .= shift .+ randn(rng, nbad, p)
    return X, clean, bad
end
relerr(A, B) = norm(A - B) / norm(B)
# A mean of the user with no method of `centre_in_affine_hull`, and dynamic weights of the user.
struct HullUserMean <: POR.AbstractExpectedReturnsEstimator end
function Statistics.mean(::HullUserMean, X::AbstractMatrix; dims::Int = 1, kwargs...)
    return Statistics.mean(X; dims = dims)
end
struct HullUserWeights <: POR.AbstractDynamicWeights end
# Dynamic weights that resolve to equal weights, to compare with the static `Weights(ones(n))`.
struct HullOnesWeights <: POR.AbstractDynamicWeights end
function POR.get_observation_weights(::HullOnesWeights, X::POR.MatNum; dims::Int = 1,
                                     kwargs...)
    return StatsBase.Weights(ones(size(X, dims)))
end
# The samples that R read. The outliers are the first rows.
function r_parity_sample(seed, n, p, nbad)
    rng = StableRNG(seed)
    A = randn(rng, p, p)
    X = Matrix((cholesky(A * A' + I).L * randn(rng, p, n))')
    X[1:nbad, :] .= 8 .+ 0.5 .* randn(rng, nbad, p)
    return X
end
# An asset whose return is zero on a share of the days. A share above one half gives an exact
# fit: `h` days on the hyperplane of a zero return.
function exact_fit_sample(seed, share; n = 100, p = 4)
    rng = StableRNG(seed)
    X = randn(rng, n, p)
    X[rand(rng, n) .< share, p] .= 0
    return X
end
# A rule of the caller that drops each start that reaches an exact fit.
struct DropStartExactFit <: POR.AbstractExactFitRule end
POR.exact_fit_objective(::DropStartExactFit, prev::Number) = typemax(prev)
# A test of the caller that reads a pivot share of at most `sqrt(eps)` as zero.
struct RootEpsExactFitTest <: POR.AbstractExactFitTest end
function POR.scatter_factor(::RootEpsExactFitTest, S::AbstractMatrix, ::AbstractMatrix,
                            ::Integer, ::Any)
    C = cholesky(Symmetric(S); check = false)
    tol = sqrt(eps(eltype(S)))
    ok = issuccess(C) && all(j -> abs2(C.factors[j, j]) > tol * S[j, j], axes(S, 1))
    return ok ? C : nothing
end
function POR.exact_fit_spectrum(::RootEpsExactFitTest, S::AbstractMatrix, ::AbstractMatrix)
    E = eigen(Symmetric(S))
    return E.values, E.vectors, sqrt(eps(eltype(S))) * max(last(E.values), 0)
end

@testset "Robust covariance estimators (#2025)" begin
    @testset "Parity with R" begin
        X = r_parity_sample(11, 120, 3, 12)
        raw = StatsAPI.fit(MinimumCovarianceDeterminant(; rw = nothing), X)
        @test raw.mu ≈ [0.352054507387890514, -0.075191857287023711, 0.329141313421352999]
        @test raw.sigma ≈ [5.4742125785071618 2.2349347443650411 4.7046195841581495
                           2.2349347443650411 3.6824108285441408 3.3253952751535536
                           4.7046195841581504 3.3253952751535540 6.8925701452664683]
        @test cov(MinimumCovarianceDeterminant(; rw = nothing, ssc = nothing), X) ≈
              [5.0484860790926884 2.0611250993260497 4.3387439083570065
               2.0611250993260497 3.3960317650789866 3.0667811147866533
               4.3387439083570074 3.0667811147866542 6.3565387584997506]
        r = StatsAPI.fit(MinimumCovarianceDeterminant(), X)
        @test r.mu ≈ [0.1802475948173479781, -0.0044548433328605924, 0.1743586070336486660]
        @test r.sigma ≈ [5.1717619062118718 2.0737125297779788 5.0771151244300698
                         2.0737125297779788 3.0438061177501177 3.2061450946704912
                         5.0771151244300698 3.2061450946704912 7.6587564976802840]
        @test cov(MinimumCovarianceDeterminant(; ssc = nothing), X) ≈
              [5.1596263219182488 2.0717872727430215 4.9784124396987455
               2.0717872727430215 3.0618886024095451 3.1836323356261209
               4.9784124396987455 3.1836323356261209 7.3582957839725003]
        # A subset fraction between the two that the small-sample factors were simulated at.
        Y = r_parity_sample(16, 60, 4, 6)
        raw = StatsAPI.fit(MinimumCovarianceDeterminant(; alpha = 0.75, rw = nothing), Y)
        @test raw.sigma ≈
              [3.16671953242966975 -2.70165077070260606 -1.38588523212224768 -1.11958771161179449
               -2.70165077070260606 8.14000619909545087 4.66531443347527386 0.88349719114699732
               -1.38588523212224835 4.66531443347527564 12.25661501136657705 -0.91103865362331127
               -1.11958771161179449 0.88349719114699732 -0.91103865362331127 2.35829958805300066]
        r = StatsAPI.fit(MinimumCovarianceDeterminant(; alpha = 0.75), Y)
        @test r.mu ≈ [-0.121367381516236980, -0.177936158979843495, 0.069576080185424369,
                      -0.016113701108301088]
        @test r.sigma ≈
              [2.79514864506473648 -2.22131959020888514 -0.37693572791331581 -1.04759875659915047
               -2.22131959020888514 5.98272024931919066 2.47381824547427254 0.85774833668370942
               -0.37693572791331581 2.47381824547427254 10.63364148587304570 -1.10694445130068897
               -1.04759875659915047 0.85774833668370942 -1.10694445130068897 2.33570923377717943]
        # The shape of `ICSNP` has the determinant one. The stop rule of the library is
        # `sqrt(eps)` on a step, so the fit is near to the limit of the iteration by 1e-7.
        shape(V) = V / det(V)^(1 / size(V, 1))
        V = last(POR.tyler_fixed_point(X, nothing, vec(median(X; dims = 1)), nothing, 1000))
        @test isapprox(shape(V),
                       [1.88859915647789878 0.94601098862414912 1.74109641251885061
                        0.94601098862414912 1.24327631827079554 1.26499011224387026
                        1.74109641251885106 1.26499011224387026 2.49388847143658277];
                       rtol = 1e-6)
        mu, V = POR.tyler_fixed_point(X, nothing, nothing, nothing, 1000)
        @test isapprox(mu, [0.64721712353539251, 0.33552574391256379, 0.60611848121963507];
                       rtol = 1e-6)
        @test isapprox(shape(V),
                       [2.1813803005688044 1.1462099349900512 2.0445149617704170
                        1.1462099349900507 1.4050267122619411 1.4201641036756165
                        2.0445149617704166 1.4201641036756167 2.6363271826510792];
                       rtol = 1e-6)
        x7 = [0.918977371608218241, 0.782136300731067102, 0.074564983365190601,
              -1.989351695863372793, 0.619825747894710233, -0.056128739529000785,
              -0.155795506705329295]
        @test POR.qn_scale(x7) ≈ 0.570102480471806450
        x14 = [-0.54252003099165036, 1.20786780598317223, 1.16040261569495162,
               0.70021364951499820, 1.58683345454084557, 0.55848642556530392,
               -1.27659220845803656, -0.57326541423688626, -1.22461261489835582,
               -0.47340063643931157, -0.62036667722412420, 0.04211587314423524,
               -0.91092164855244551, 0.15802877240407498]
        @test POR.qn_scale(x14) ≈ 1.07265984690971816
    end
    @testset "Qn scale" begin
        rng = StableRNG(2025)
        function brute_qn(x)
            n = length(x)
            d = sort([abs(x[i] - x[j]) for i in 1:n for j in (i + 1):n])
            h = div(n, 2) + 1
            return d[div(h * (h - 1), 2)] * 2.21914 * POR.qn_finite_factor(n)
        end
        for _ in 1:300
            n = rand(rng, 2:70)
            x = rand(rng, Bool) ? randn(rng, n) : round.(randn(rng, n); digits = 1)
            @test POR.qn_scale(x) ≈ brute_qn(x)
        end
        @test iszero(POR.qn_scale([1.0]))
        # More than half of the values are equal: the quantile rule gives a positive scale.
        z = vcat(zeros(30), randn(rng, 10))
        @test iszero(POR.qn_scale(z))
        @test POR.robust_column_scale(z, 0.0) > 0
        @test POR.robust_column_scale(zeros(10), 0.0) == 1
        # The weighted high median against a sort, with tied values and a longer buffer.
        function sorted_high_median(a)
            s = sort(a; by = first)
            c = cumsum(last.(s))
            return first(s[findfirst(x -> 2 * x >= last(c), c)])
        end
        for _ in 1:300
            m = rand(rng, 1:40)
            v = rand(rng, Bool) ? randn(rng, m) : Float64.(rand(rng, 0:5, m))
            a = collect(zip(v, rand(rng, 1:9, m)))
            @test POR.weighted_high_median!([a; (-9.0, 99)], similar(a), m) ==
                  sorted_high_median(a)
        end
        # A trial allocates nothing, because it reads and writes the buffers alone.
        y = sort(randn(rng, 200))
        a = Vector{Tuple{Float64, Int}}(undef, 200)
        b = similar(a)
        L, R = zeros(Int, 200), collect(199:-1:0)
        trial_bytes(a, b, y, L, R) = @allocated POR.pairwise_trial_value!(a, b, y, L, R)
        trial_bytes(a, b, y, L, R)
        @test iszero(trial_bytes(a, b, y, L, R))
    end
    @testset "Dynamic weights keep the centre in the affine hull (ruling J-R3 j4)" begin
        # At n = p a fixed mean with dynamic weights lies in the hull as one with static weights
        # of equal values does, so both raise the same row cause.
        X = randn(StableRNG(12), 7, 6)
        Xp = X[1:6, :]
        Xl = randn(StableRNG(12), 10, 6)
        cause = "the number of observations to be larger than p, got the number of observations = 6 and p = 6"
        dyn = SimpleExpectedReturns(; w = HullOnesWeights())
        sta = SimpleExpectedReturns(; w = StatsBase.Weights(ones(6)))
        for (a, b) in ((dyn, sta),
                       (RobustExpectedReturns(; ce = TylerCovariance(; w = HullOnesWeights())),
                        RobustExpectedReturns(; ce = TylerCovariance(; w = StatsBase.Weights(ones(6))))))
            @test POR.centre_in_affine_hull(a)
            @test POR.centre_in_affine_hull(b)
            for me in (a, b)
                ce = MinimumCovarianceDeterminant(; me = me, ssc = nothing)
                @test_throws DomainError cov(ce, Xp)
                @test_throws cause cov(ce, Xp)
                @test occursin(cause, POR.fit_rows_message(ce, Xp))
            end
            # A longer window fits, with the dynamic weights. The joint location of the Tyler
            # fit needs more than one observation more (#2994).
            @test isposdef(cov(MinimumCovarianceDeterminant(; me = a, ssc = nothing), Xl))
        end
    end
    @testset "The row limit of an MCD subset reads whether the centre is fixed" begin
        # The scatter of h observations has rank h - 1 about their own mean, and rank h about
        # a fixed centre (#2672). With no shrinkage, h = n at n = p and at n = p + 1, so the
        # free centre needs n > p, and the fixed one n >= p.
        @test POR.mcd_subset_size(nothing, 0.5, 8, 8) == 8
        @test POR.mcd_subset_size(nothing, 0.5, 9, 8) == 9
        @test occursin("the number of observations = 8 and p = 8",
                       POR.mcd_rows_message(nothing, 0.5, 8, 8, nothing))
        @test isnothing(POR.mcd_rows_message(nothing, 0.5, 9, 8, nothing))
        @test isnothing(POR.mcd_rows_message(nothing, 0.5, 8, 8, true))
        @test occursin("needs the number of observations to be at least p, got the number of observations = 7 and p = 8",
                       POR.mcd_rows_message(nothing, 0.5, 7, 8, true))
        X = randn(StableRNG(4), 9, 8)
        med = MedianExpectedReturns()
        free = MinimumCovarianceDeterminant(; ssc = nothing)
        fixed = MinimumCovarianceDeterminant(; me = med, ssc = nothing)
        @test_throws "the number of observations = 8 and p = 8" cov(free, X[1:8, :])
        @test isposdef(cov(free, X))
        # About a fixed centre the subset of h = n = p rows is the sample, and each row lies
        # at the squared distance p from its scatter.
        res = StatsAPI.fit(MinimumCovarianceDeterminant(; me = med, ssc = nothing,
                                                        rw = nothing), X[1:8, :])
        @test all(isfinite, res.sigma)
        @test isposdef(res.sigma)
        @test res.d2 ≈ fill(8, 8)
        @test isposdef(cov(fixed, X[1:8, :]))
        # The `mean` keyword fixes the centre too.
        @test isposdef(cov(free, X[1:8, :]; mean = vec(median(X[1:8, :]; dims = 1))))
        @test_throws "the number of observations = 7 and p = 8" cov(fixed, X[1:7, :])
        # A prior reads the same limit, and gives the `NaN` estimate only when it refuses.
        for (ce, n, refused) in
            ((free, 8, true), (free, 9, false), (fixed, 8, false), (fixed, 7, true))
            msg = POR.fit_rows_message(ce, X[1:n, :])
            @test isnothing(msg) == !refused
            pr = if refused
                @test_logs((:warn,
                            Regex("prices no asset of the window.*observations = $n and p = 8")),
                           match_mode = :any, prior(EmpiricalPrior(; ce = ce), X[1:n, :]))
            else
                prior(EmpiricalPrior(; ce = ce), X[1:n, :])
            end
            @test POR.prices_no_asset(pr) == refused
        end
    end
    @testset "A fixed centre in the affine hull reads the limit of a free centre" begin
        # The scatter of n observations about a centre in their affine hull has rank n - 1, so
        # a fixed sample mean or MCD location needs n > p, as a free centre does, and a centre
        # off the hull, such as a median, needs n >= p (#2672). The type decides the answer.
        ser = SimpleExpectedReturns()
        med = MedianExpectedReturns()
        @test POR.centre_in_affine_hull(ser)
        @test POR.centre_in_affine_hull(SimpleExpectedReturns(;
                                                              w = StatsBase.Weights(ones(8))))
        # Dynamic weights give a weighted mean at the fit, as static weights do (ruling J-R3 j4).
        @test POR.centre_in_affine_hull(SimpleExpectedReturns(; w = HullUserWeights()))
        @test !POR.centre_in_affine_hull(SimpleExpectedReturns(; cvg = CoveragePolicy()))
        @test POR.centre_in_affine_hull(RobustExpectedReturns(;
                                                              ce = MinimumCovarianceDeterminant()))
        @test POR.centre_in_affine_hull(RobustExpectedReturns(;
                                                              ce = MinimumCovarianceDeterminant(;
                                                                                                me = ser)))
        @test !POR.centre_in_affine_hull(RobustExpectedReturns(;
                                                               ce = MinimumCovarianceDeterminant(;
                                                                                                 me = med)))
        @test POR.centre_in_affine_hull(RobustExpectedReturns(; ce = TylerCovariance()))
        for me in (med, ShrunkExpectedReturns(), HullUserMean(), zeros(8))
            @test !POR.centre_in_affine_hull(me)
        end
        @test isnothing(POR.centre_off_hull(nothing, nothing))
        @test POR.centre_off_hull(ser, nothing) === false
        @test POR.centre_off_hull(med, nothing) === true
        @test POR.centre_off_hull(ser, zeros(8)) === true
        @test POR.centre_off_hull(nothing, zeros(8)) === true
        @test @inferred(POR.centre_off_hull(ser, nothing)) === false
        X = randn(StableRNG(4), 9, 8)
        cause = "the number of observations to be larger than p, got the number of observations = 8 and p = 8"
        rob = RobustExpectedReturns(;
                                    ce = MinimumCovarianceDeterminant(;
                                                                      shr = MinimumCovarianceDeterminantShrinkage()))
        for me in (ser, rob)
            ce = MinimumCovarianceDeterminant(; me = me, ssc = nothing)
            @test_throws DomainError cov(ce, X[1:8, :])
            @test_throws cause cov(ce, X[1:8, :])
            @test occursin(cause, POR.fit_rows_message(ce, X[1:8, :]))
            pr = @test_logs((:warn,
                             Regex("prices no asset of the window.*observations = 8 and p = 8")),
                            match_mode = :any, prior(EmpiricalPrior(; ce = ce), X[1:8, :]))
            @test POR.prices_no_asset(pr)
            @test isposdef(cov(ce, X))
        end
        # A centre whose place the types do not decide keeps the limit of a centre off the
        # hull: a mean of the user with no method, and a `mean` vector. The scatter about the
        # sample mean at n = p is then singular on the values.
        user = MinimumCovarianceDeterminant(; me = HullUserMean(), ssc = nothing)
        @test isnothing(POR.fit_rows_message(user, X[1:8, :]))
        @test_throws SingularFitError cov(user, X[1:8, :])
        @test_throws SingularFitError cov(MinimumCovarianceDeterminant(; ssc = nothing),
                                          X[1:8, :]; mean = vec(mean(X[1:8, :]; dims = 1)))
        # At the intensity zero the subset of h rows reads the hull only when it is the sample:
        # 14 observations of 8 assets have h = p = 8 < n, which a fixed sample mean fits and a
        # free centre refuses.
        zshr = MinimumCovarianceDeterminantShrinkage(; intensity = 0)
        Y = randn(StableRNG(5), 14, 8)
        @test POR.mcd_subset_size(zshr, 0.5, 14, 8) == 8
        @test isnothing(POR.mcd_rows_message(zshr, 0.5, 14, 8, false))
        @test isnothing(POR.fit_rows_message(MinimumCovarianceDeterminant(; me = ser,
                                                                          shr = zshr), Y))
        @test isposdef(cov(MinimumCovarianceDeterminant(; me = ser, shr = zshr), Y))
        @test !isnothing(POR.fit_rows_message(MinimumCovarianceDeterminant(; shr = zshr),
                                              Y))
        @test occursin("intensity zero = 8 and p = 8",
                       POR.mcd_rows_message(zshr, 1, 8, 8, false))
        @test isnothing(POR.mcd_rows_message(zshr, 1, 8, 8, true))
        @test occursin("intensity zero = 8 and p = 8",
                       POR.fit_rows_message(MinimumCovarianceDeterminant(; me = ser,
                                                                         alpha = 1,
                                                                         shr = zshr),
                                            X[1:8, :]))
        # A `Covariance` fits its inner estimator at the centre of its own `me`, so the inner
        # limit reads that centre, through a `GeneralCovariance` or a
        # `PortfolioOptimisersCovariance` too, in the direct fit and in a prior.
        mcd = MinimumCovarianceDeterminant(; ssc = nothing)
        for ce in
            (Covariance(; ce = mcd), Covariance(; ce = GeneralCovariance(; ce = mcd)),
             Covariance(; ce = PortfolioOptimisersCovariance(; ce = mcd)),
             Covariance(; ce = MinimumCovarianceDeterminant(; me = med, ssc = nothing)))
            @test_throws cause cov(ce, X[1:8, :])
            @test_throws cause cor(ce, X[1:8, :])
            @test occursin(cause, POR.fit_rows_message(ce, X[1:8, :]))
            @test isposdef(cov(ce, X))
        end
        @test_throws cause cov(Covariance(; ce = mcd), permutedims(X[1:8, :]); dims = 2)
        # The limit of `me` comes first, as the fit reads the centre first.
        bop = ShrunkExpectedReturns(; shr = BodnarOkhrinParolya())
        @test startswith(POR.fit_rows_message(Covariance(; me = bop, ce = mcd), X[1:8, :]),
                         "the Bodnar-Okhrin-Parolya coefficients")
        # A median centre off the hull reads the limit of a fixed centre off it, also
        # through a wrapper whose inner estimator fits its own location.
        for ice in
            (mcd, GeneralCovariance(; ce = mcd), PortfolioOptimisersCovariance(; ce = mcd))
            cmed = Covariance(; me = med, ce = ice)
            @test isnothing(POR.fit_rows_message(cmed, X[1:8, :]))
            @test isposdef(cov(cmed, X[1:8, :]))
            mpr = prior(EmpiricalPrior(; ce = cmed), X[1:8, :])
            @test !POR.prices_no_asset(mpr)
            @test all(isfinite, mpr.sigma)
        end
        # A `Covariance` inside a `Covariance` fits its inner estimator at the outer centre,
        # which wins over its own `me`: under `FullDeviation` the outer centre decides the limit,
        # and under `DownsideDeviation` the centre zero of the clipped returns lies off their hull.
        for (ce, refused) in ((Covariance(; ce = Covariance(; ce = mcd)), true),
                              (Covariance(; ce = Covariance(; me = med, ce = mcd)), true),
                              (Covariance(; ce = PortfolioOptimisersCovariance(; ce = Covariance(; ce = mcd))),
                               true), (Covariance(; me = med, ce = Covariance(; ce = mcd)), false),
                              (Covariance(; ce = Covariance(; deviation = DownsideDeviation(), ce = mcd)),
                               false))
            @test isnothing(POR.fit_rows_message(ce, X[1:8, :])) == !refused
            if refused
                @test_throws cause cov(ce, X[1:8, :])
            else
                @test isposdef(cov(ce, X[1:8, :]))
            end
        end
        # The weights `w` of a `Covariance` replace those of `me` and `ce` in the fit, so the
        # limit reads them too: a weight of zero leaves 7 observations of 8 assets to Tyler.
        W = randn(StableRNG(4), 10, 8)
        wz = StatsBase.Weights([zeros(3); ones(7)])
        # The joint location of the second needs one observation more, and the cause names the
        # same count (#2994).
        tyler_cause = "observations of positive weight = 7 and p = 8"
        for ce in (Covariance(; w = wz, ce = TylerCovariance()),
                   Covariance(; me = RobustExpectedReturns(; ce = TylerCovariance()), w = wz))
            @test occursin(tyler_cause, POR.fit_rows_message(ce, W))
            @test_throws tyler_cause cov(ce, W)
            wpr = @test_logs((:warn,
                              Regex("prices no asset of the window.*$(tyler_cause)")),
                             match_mode = :any, prior(EmpiricalPrior(; ce = ce), W))
            @test POR.prices_no_asset(wpr)
        end
        @test isnothing(POR.fit_rows_message(Covariance(; w = wz, ce = mcd), W))
        # A `mean` of the caller and the clipped returns of `DownsideDeviation` are not decided by the
        # types. Dynamic weights give a weighted mean, which lies in the hull.
        @test !POR.covariance_centre_off_hull(Covariance(), nothing)
        @test POR.covariance_centre_off_hull(Covariance(), zeros(8))
        @test !POR.covariance_centre_off_hull(Covariance(; w = HullUserWeights()), nothing)
        @test POR.covariance_centre_off_hull(Covariance(; deviation = DownsideDeviation()),
                                             nothing)
        @test isnothing(POR.fit_rows_message(Covariance(; deviation = DownsideDeviation(),
                                                        ce = mcd), X[1:8, :]))
        @test_throws SingularFitError cov(Covariance(; ce = mcd), X[1:8, :];
                                          mean = vec(mean(X[1:8, :]; dims = 1)))
        # The check reads a robust estimator alone, and a centre off the hull reads nothing.
        @test isnothing(POR.assert_centre_rows(GeneralCovariance(), X[1:8, :], 1, false))
        @test isnothing(POR.assert_centre_rows(mcd, X[1:8, :], 1, true))
    end
    @testset "The S, MM and Tyler locations lie in the affine hull" begin
        # Each solves M-estimating equations, so it is a weighted mean of the observations,
        # unless the Joint Fit Rule `FixPilotCentre` keeps the coordinatewise median (#2672).
        hull(ce) = POR.centre_in_affine_hull(RobustExpectedReturns(; ce = ce))
        ser = SimpleExpectedReturns()
        med = MedianExpectedReturns()
        cn(rule) = TylerShrinkage(;
                                  intensity = ConditionNumberIntensity(; joint_fit = rule))
        for ce in
            (SCovariance(), SCovariance(; alg = RobustStartS()), SCovariance(; me = ser),
             MMCovariance(), MMCovariance(; s = SCovariance(; me = ser)),
             TylerCovariance(; shr = TylerShrinkage()), TylerCovariance(; me = ser),
             TylerCovariance(; shr = TylerShrinkage(; intensity = 0.5)),
             TylerCovariance(; w = StatsBase.Weights(ones(8))),
             TylerCovariance(; w = HullUserWeights()),
             TylerCovariance(; shr = cn(ClimbJointFit())),
             TylerCovariance(; shr = cn(BisectJointFit())),
             TylerCovariance(; shr = cn(nothing)))
            @test hull(ce)
        end
        for ce in (SCovariance(; me = med), MMCovariance(; s = SCovariance(; me = med)),
                   TylerCovariance(; me = med), TylerCovariance(; shr = cn(FixPilotCentre())))
            @test !hull(ce)
        end
        # A value that no method names, such as a schedule of a later fold, is not known.
        @test !POR.keeps_joint_location(:schedule)
        @test @inferred(hull(MMCovariance())) === true
        # At n = p the scatter about a joint Tyler location has rank p - 1, so a robust fit
        # about it refuses the window with the cause of the rows, where it raised a
        # `SingularFitError` of a singular scatter before, and a prior gives the `NaN`
        # estimate with that cause. One more observation fits.
        X = randn(StableRNG(11), 7, 6)
        cause = "the number of observations to be larger than p, got the number of observations = 6 and p = 6"
        for shr in (TylerShrinkage(), cn(ClimbJointFit()))
            rob = RobustExpectedReturns(; ce = TylerCovariance(; shr = shr))
            D = X[1:6, :] .- mean(rob, X[1:6, :])
            @test rank(transpose(D) * D; rtol = 1e-10) == 5
            for ce in (MinimumCovarianceDeterminant(; me = rob, ssc = nothing),
                       Covariance(; me = rob, ce = MinimumCovarianceDeterminant(; ssc = nothing)))
                @test_throws DomainError cov(ce, X[1:6, :])
                @test_throws cause cov(ce, X[1:6, :])
                @test occursin(cause, POR.fit_rows_message(ce, X[1:6, :]))
                pr = @test_logs((:warn, Regex("prices no asset of the window.*$(cause)")),
                                match_mode = :any,
                                prior(EmpiricalPrior(; ce = ce), X[1:6, :]))
                @test POR.prices_no_asset(pr)
                @test isposdef(cov(ce, X))
            end
            # The bound of a Tyler intensity about such a centre is the one of the joint fit.
            tce = TylerCovariance(; me = rob,
                                  shr = TylerShrinkage(; form = PenalisedShrinkage(),
                                                       intensity = 0.1))
            @test_throws "needs an intensity above 0.1666" cov(tce, X[1:6, :])
            tpr = @test_logs((:warn, r"prices no asset of the window.*intensity above"),
                             match_mode = :any,
                             prior(EmpiricalPrior(; ce = tce), X[1:6, :]))
            @test POR.prices_no_asset(tpr)
        end
        # Under `FixPilotCentre` a joint fit that does not converge leaves the pilot centre,
        # the coordinatewise median, off the hull: the scatter about it has full rank n.
        fix = RobustExpectedReturns(;
                                    ce = TylerCovariance(;
                                                         shr = TylerShrinkage(;
                                                                              form = PenalisedShrinkage(),
                                                                              intensity = ConditionNumberIntensity(;
                                                                                                                   joint_fit = FixPilotCentre()))))
        F = randn(StableRNG(11), 40, 6)[1:6, :]
        Dfix = F .- mean(fix, F)
        @test vec(mean(fix, F)) ≈ vec(median(F; dims = 1))
        @test rank(transpose(Dfix) * Dfix; rtol = 1e-10) == 6
        # The S and MM locations need n > p themselves, so at n = p a fit about them refuses
        # the window with the cause of the rows, as before.
        for rob in (RobustExpectedReturns(; ce = SCovariance()),
                    RobustExpectedReturns(; ce = MMCovariance()))
            ce = MinimumCovarianceDeterminant(; me = rob, ssc = nothing)
            @test_throws DomainError cov(ce, X[1:6, :])
            pr = @test_logs((:warn, r"prices no asset of the window.*p = 6"),
                            match_mode = :any, prior(EmpiricalPrior(; ce = ce), X[1:6, :]))
            @test POR.prices_no_asset(pr)
        end
    end
    @testset "A number as the centre of a robust fit" begin
        # The `DownsideDeviation` arm of a `Covariance` fits its inner estimator over the clipped
        # returns at the centre zero, a number, as `StatsBase` reads it (#2692).
        Z = randn(StableRNG(4), 60, 4)
        D = min.(Z .- mean(Z; dims = 1), 0)
        for ce in (MinimumCovarianceDeterminant(), TylerCovariance(), SCovariance(),
                   MMCovariance())
            semi = cov(Covariance(; deviation = DownsideDeviation(), ce = ce), Z)
            @test isposdef(semi)
            @test semi ≈ cov(ce, D; mean = zeros(4))
            @test cov(ce, Z; mean = 0) ≈ cov(ce, Z; mean = zeros(4))
        end
        @test POR.robust_centre(nothing, Z; mean = 0.5) == fill(0.5, 4)
    end
    @testset "Factors" begin
        # Croux-Haesbroeck at p = 2, a = 1/2 has a closed form: q = 2 log 2 and
        # F_{chi2_4}(q) = 1 - e^{-q/2} (1 + q/2).
        q = 2 * log(2)
        @test POR.mcd_consistency(2, 0.5) ≈ 0.5 / (1 - exp(-q / 2) * (1 + q / 2))
        @test POR.mcd_consistency(4, 1.0) == 1
        @test POR.mcd_subset_size(nothing, 0.5, 100, 5) == 53
        @test POR.mcd_subset_size(nothing, 1, 100, 5) == 100
        # One observation more than the assets is the smallest sample. Its subset is the whole
        # sample, in each numeric type of the fraction.
        @test POR.mcd_subset_size(nothing, 3 // 4, 6, 5) == 6
        @test occursin("the number of observations = 6 and p = 8",
                       POR.mcd_rows_message(nothing, 0.75, 6, 8, nothing))
        @test isnothing(POR.mcd_rows_message(nothing, 0.75, 6, 5, nothing))
        @test_throws "the number of observations = 6 and p = 8" cov(MinimumCovarianceDeterminant(;
                                                                                                 alpha = 0.75),
                                                                    randn(StableRNG(1), 6,
                                                                          8))
        # The floor is exact in the fraction that the decimal states. With 101 observations
        # of one asset, the floating-point product is one too small at 0.57 and at 0.58.
        @test all(50:100) do k
            return POR.mcd_subset_size(nothing, k / 100, 101, 1) ==
                   floor(Int, 1 + 100 * (k // 100))
        end
        for p in (1, 2, 5), kind in (:raw, :rew)
            f = POR.mcd_correction(MinimumCovarianceDeterminantSmallSampleCorrection(), p,
                                   60, 0.5, kind)
            @test f > 1
            @test POR.mcd_correction(MinimumCovarianceDeterminantSmallSampleCorrection(), p,
                                     60, 0.7, kind) > 1
            @test POR.mcd_correction(MinimumCovarianceDeterminantSmallSampleCorrection(), p,
                                     60, 1.0, kind) ≈ 1
            @test POR.mcd_correction(MinimumCovarianceDeterminantSmallSampleCorrection(), p,
                                     10^6, 0.5, kind) ≈ 1 atol = 1e-2
        end
        @test POR.mcd_correction(nothing, 3, 60, 0.5, :raw) == 1
    end
    @testset "Outliers" begin
        rng = StableRNG(1)
        X, clean, bad = robust_test_sample(rng, 400, 5; nbad = 20)
        S = cov(clean[setdiff(1:400, bad), :])
        @test relerr(cov(X), S) > 0.5
        for ce in (MinimumCovarianceDeterminant(),
                   MinimumCovarianceDeterminant(; alg = FastMCD(; seed = 3)),
                   MinimumCovarianceDeterminant(; rw = nothing), TylerCovariance())
            r = StatsAPI.fit(ce, X)
            @test relerr(r.sigma, S) < min(0.3, relerr(cov(X), S) / 3)
            @test bad ⊆ findall(r.outliers)
            @test cov(ce, X) == r.sigma
            @test cor(ce, X) ≈ cov2cor(r.sigma)
            @test vec(var(ce, X)) ≈ diag(r.sigma)
        end
        r = StatsAPI.fit(MinimumCovarianceDeterminant(), X)
        @test all(iszero, r.w[bad])
        @test sum(r.w) > 0.9 * 380
        raw = StatsAPI.fit(MinimumCovarianceDeterminant(; rw = nothing), X)
        @test sum(raw.w) == POR.mcd_subset_size(nothing, 0.5, 400, 5)
        rt = StatsAPI.fit(TylerCovariance(), X)
        @test rt.w ≈ 5 ./ rt.d2
        @test all(rt.w[bad] .< 0.2)
    end
    @testset "Clean data" begin
        X, = robust_test_sample(StableRNG(5), 600, 4)
        for ce in (MinimumCovarianceDeterminant(), TylerCovariance(),
                   MinimumCovarianceDeterminant(; ssc = nothing))
            @test relerr(cov(ce, X), cov(X)) < 0.1
            @test norm(mean(RobustExpectedReturns(; ce = ce), X) - mean(X; dims = 1)) < 0.15
        end
    end
    @testset "Searches" begin
        X, = robust_test_sample(StableRNG(7), 150, 3; nbad = 20, shift = 5)
        Z = first(POR.mcd_standardise(X, nothing))
        h = POR.mcd_subset_size(nothing, 0.5, 150, 3)
        idx = first(POR.mcd_search(DetMCD(), POR.mcd_sample(nothing, X, nothing), h, 1.0,
                                   200, nothing, PivotShareTest()))
        # The best subset of the search is a fixed point of the C-step.
        idx1, _, done1 = POR.mcd_csteps(Z, idx, h, false, nothing, 1, nothing,
                                        PivotShareTest())
        @test idx1 == idx
        @test done1
        # A C-step never raises the determinant.
        start = collect(1:h)
        _, o0, d0 = POR.mcd_csteps(Z, start, h, false, nothing, 0, nothing,
                                   PivotShareTest())
        _, o1, d1 = POR.mcd_csteps(Z, start, h, false, nothing, 1, nothing,
                                   PivotShareTest())
        _, o9, d9 = POR.mcd_csteps(Z, start, h, false, nothing, 200, nothing,
                                   PivotShareTest())
        @test o9 <= o1 <= o0
        @test (d0, d1, d9) == (false, false, true)
        # A seed makes FastMCD reproducible, and no seed draws from the generator.
        fm = MinimumCovarianceDeterminant(; alg = FastMCD(; n_starts = 50, seed = 11))
        @test cov(fm, X) == cov(fm, X)
        free = MinimumCovarianceDeterminant(;
                                            alg = FastMCD(; n_starts = 50,
                                                          rng = StableRNG(3)))
        @test isapprox(cov(free, X), cov(fm, X); rtol = 0.2)
        # A start that is singular grows until it is not: 40 % of the rows are one point.
        Y = randn(StableRNG(9), 100, 2)
        Y[1:40, :] .= 0.3
        @test all(isfinite,
                  cov(MinimumCovarianceDeterminant(; alg = FastMCD(; seed = 1)), Y))
        # The exact search of one variable, with a free and a fixed centre.
        x = X[:, 1:1]
        r1 = StatsAPI.fit(MinimumCovarianceDeterminant(; rw = nothing, ssc = nothing), x)
        hx = POR.mcd_subset_size(nothing, 0.5, 150, 1)
        sx = sort(vec(x))
        best = minimum(var(sx[k:(k + hx - 1)]) for k in 1:(150 - hx + 1))
        @test r1.sigma[1] ≈ best * POR.mcd_consistency(1, hx / 150)
        rf = StatsAPI.fit(MinimumCovarianceDeterminant(; me = MedianExpectedReturns(),
                                                       rw = nothing), x)
        @test rf.mu == vec(median(x; dims = 1))
        # alpha = 1 is the classical estimate.
        ra = StatsAPI.fit(MinimumCovarianceDeterminant(; alpha = 1, rw = nothing,
                                                       ssc = nothing), X)
        @test ra.sigma ≈ cov(X)
        @test ra.mu ≈ vec(mean(X; dims = 1))
        # Data on a hyperplane have no robust scatter.
        H = randn(StableRNG(4), 60, 3)
        H[:, 3] .= H[:, 1] .+ H[:, 2]
        @test_throws SingularFitError cov(MinimumCovarianceDeterminant(), H)
        # A random start can end at a subset whose covariance is singular in the arithmetic. Its
        # determinant is then zero, and the fit refuses it.
        for s in 1:40
            H = randn(StableRNG(s), 60, 4)
            H[:, 4] .= H[:, 1] .+ 0.3 .* H[:, 2] .- 1.7 .* H[:, 3]
            @test_throws "hyperplane" cov(MinimumCovarianceDeterminant(;
                                                                       alg = FastMCD(;
                                                                                     seed = 1,
                                                                                     n_starts = 10)),
                                          H)
        end
        @test isnothing(POR.scatter_cholesky([1.0 1.0; 1.0 1.0], 2))
        C = randn(StableRNG(4), 60, 3)
        C[:, 2] .= 0.7
        for ce in (MinimumCovarianceDeterminant(),
                   MinimumCovarianceDeterminant(; alg = FastMCD(; seed = 1)),
                   MinimumCovarianceDeterminant(; me = MedianExpectedReturns()))
            @test_throws "column 2 of the data is constant" cov(ce, C)
        end
        # The scale of a column with more than half of its values equal keeps the element type.
        F = Float32.(C)
        F[1:40, 2] .= 0.0f0
        F[41:60, 2] .= randn(StableRNG(6), Float32, 20)
        @test eltype(first(POR.mcd_standardise(F, nothing))) == Float32
    end
    @testset "The count of the concentration steps (#2756)" begin
        X, = robust_test_sample(StableRNG(7), 250, 8; nbad = 25, shift = 5)
        @test MinimumCovarianceDeterminant().max_iters == 200
        # The cases that the count reaches: each search, and a shrinkage.
        msg = r"concentration steps .* did not converge in 1 steps, the field `max_iters` of `MinimumCovarianceDeterminant`"
        for kw in ((;), (; alg = FastMCD(; seed = 1, n_starts = 20, n_csteps = 1)),
                   (; shr = MinimumCovarianceDeterminantShrinkage()))
            full = @test_logs StatsAPI.fit(MinimumCovarianceDeterminant(; kw...), X)
            few = @test_logs (:warn, msg) StatsAPI.fit(MinimumCovarianceDeterminant(;
                                                                                    max_iters = 1,
                                                                                    kw...),
                                                       X)
            # A count above the steps that the search does changes nothing.
            @test StatsAPI.fit(MinimumCovarianceDeterminant(; max_iters = 50, kw...), X).sigma ==
                  full.sigma
            @test few.sigma != full.sigma || haskey(kw, :shr)
        end
        # The fit keeps the subset of the last step.
        Z = first(POR.mcd_standardise(X, nothing))
        h = POR.mcd_subset_size(nothing, 0.5, 250, 8)
        starts = POR.mcd_starts(DetMCD(), Z, h, false, nothing)
        runs = [POR.mcd_csteps(Z, s, h, false, nothing, 1, nothing, PivotShareTest())
                for s in starts]
        raw = @test_logs (:warn, msg) StatsAPI.fit(MinimumCovarianceDeterminant(;
                                                                                max_iters = 1,
                                                                                rw = nothing),
                                                   X)
        @test findall(isone, raw.w) == runs[argmin(map(r -> r[2], runs))][1]
        # A schedule that no fold resolves reads the default, so this fit does not warn.
        td = @test_logs StatsAPI.fit(MinimumCovarianceDeterminant(;
                                                                  max_iters = TimeDependent([1])),
                                     X)
        @test td.sigma == StatsAPI.fit(MinimumCovarianceDeterminant(), X).sigma
        # One asset and a subset of every observation take no concentration step.
        @test_logs StatsAPI.fit(MinimumCovarianceDeterminant(; max_iters = 1), X[:, 1:1])
        @test_logs StatsAPI.fit(MinimumCovarianceDeterminant(; max_iters = 1, alpha = 1), X)
        # The M-step of the reweighting has its own count.
        bq = MinimumCovarianceDeterminant(; max_iters = 1, rw = BisquareReweighting())
        @test_logs (:warn, msg) StatsAPI.fit(bq, X)
        bq = MinimumCovarianceDeterminant(; rw = BisquareReweighting(; max_iters = 1))
        @test_logs (:warn, r"in 1 steps, the field `max_iters` of `BisquareReweighting`") StatsAPI.fit(bq,
                                                                                                       X)
        # A rebuild keeps the count.
        ce = MinimumCovarianceDeterminant(; max_iters = 7, me = MedianExpectedReturns())
        w = eweights(1:250, 0.05)
        @test POR.factory(ce, w).max_iters == 7
        @test POR.port_opt_view(ce, 1:2).max_iters == 7
        @test POR.update_online_estimator(Online(ce)).max_iters == 7
        @test_throws DomainError MinimumCovarianceDeterminant(; max_iters = 0)
        @test_throws TypeError MinimumCovarianceDeterminant(; max_iters = 1.5)
    end
    @testset "Exact fit" begin
        drop = MinimumCovarianceDeterminant(; exact_fit = DropExactFit())
        # The rule is the default, and `nothing` raises at an exact fit.
        @test MinimumCovarianceDeterminant().exact_fit === DropExactFit()
        raise = MinimumCovarianceDeterminant(; exact_fit = nothing)
        @test MinimumCovarianceDeterminant(nothing, DetMCD(), DropExactFit(),
                                           PivotShareTest(), 200, 0.5, nothing,
                                           MinimumCovarianceDeterminantSmallSampleCorrection(),
                                           MinimumCovarianceDeterminantReweighting(), 0.975,
                                           nothing).exact_fit === DropExactFit()
        # The rule changes nothing on data with no exact fit.
        Xc, = robust_test_sample(StableRNG(7), 150, 3; nbad = 20, shift = 5)
        @test cov(drop, Xc) == cov(raise, Xc)
        # The rule reads the factor that the fit computes anyway, so it costs no allocation.
        for rw in (MinimumCovarianceDeterminantReweighting(), BisquareReweighting())
            ce = MinimumCovarianceDeterminant(; rw = rw)
            ref = MinimumCovarianceDeterminant(; rw = rw, exact_fit = nothing)
            StatsAPI.fit(ce, Xc)
            StatsAPI.fit(ref, Xc)
            @test (@allocated StatsAPI.fit(ce, Xc)) == (@allocated StatsAPI.fit(ref, Xc))
        end
        @test !POR.exact_fit_stop(nothing, nothing)
        @test POR.exact_fit_stop(DropExactFit(), nothing)
        @test !POR.exact_fit_stop(DropExactFit(), cholesky([2.0 0.5; 0.5 1.0]))
        # 60 % of the returns of the last asset are zero, so the search reaches an exact fit.
        X = exact_fit_sample(1, 0.6)
        Z = first(POR.mcd_standardise(X, nothing))
        h = POR.mcd_subset_size(nothing, 0.5, 100, 4)
        for alg in (DetMCD(), FastMCD(; seed = 1, n_starts = 50))
            @test_throws "exact_fit = DropExactFit()" cov(MinimumCovarianceDeterminant(;
                                                                                       alg = alg,
                                                                                       exact_fit = nothing),
                                                          X)
            @test isposdef(cov(MinimumCovarianceDeterminant(; alg = alg), X))
        end
        # The steps from a regular start stop at the last subset that is not an exact fit, whose
        # objective is its own log-determinant. The next step is the exact fit.
        start = collect(1:h)
        idx, obj, done = POR.mcd_csteps(Z, start, h, false, nothing, 200, DropExactFit(),
                                        PivotShareTest())
        @test done
        m, S = POR.mcd_subset_fit(Z, idx, false)
        @test idx != start
        @test obj == logdet(cholesky(Symmetric(S)))
        nxt = POR.nearest_positions(POR.squared_distances(Z, m, S), h)
        @test isnothing(POR.scatter_cholesky(POR.mcd_subset_fit(Z, nxt, false)[2], h))
        @test_throws "exact fit" POR.mcd_csteps(Z, start, h, false, nothing, 200, nothing,
                                                PivotShareTest())
        # A rule of the caller gives the start an objective of its own.
        @test POR.mcd_csteps(Z, start, h, false, nothing, 200, DropStartExactFit(),
                             PivotShareTest()) == (idx, Inf, true)
        # A start that is an exact fit has no subset to keep.
        zs = findall(iszero, X[:, 4])[1:h]
        @test POR.mcd_csteps(Z, reverse(zs), h, false, nothing, 200, DropExactFit(),
                             PivotShareTest()) == (zs, Inf, true)
        @test_throws "exact fit" POR.mcd_csteps(Z, zs, h, false, nothing, 200, nothing,
                                                PivotShareTest())
        # The kept observations of the reweighting step are an exact fit, so the fit keeps the
        # raw fit, whose subset holds days of a return that is not zero.
        r = StatsAPI.fit(drop, X)
        raw = StatsAPI.fit(MinimumCovarianceDeterminant(; exact_fit = DropExactFit(),
                                                        rw = nothing), X)
        @test r.sigma == raw.sigma
        @test r.w == raw.w
        @test any(!iszero, X[raw.w .> 0, 4])
        @test all(iszero, X[.!POR.robust_outliers(nothing, raw.d2, 4, 0.975), 4])
        smp = POR.mcd_sample(nothing, X, nothing)
        zidx = findall(iszero, X[:, 4])
        @test_throws "hyperplane" POR.mcd_fit(drop, smp, zidx, 1.0, 1.0, nothing)
        @test POR.mcd_fit(drop, smp, zidx, 1.0, 1.0, nothing, DropExactFit(), raw) ===
              (raw, nothing)
        # A shrinkage makes the scatter of such kept observations regular, so the step fits
        # them.
        tiny = MinimumCovarianceDeterminantShrinkage(; intensity = 1e-4)
        raws = StatsAPI.fit(MinimumCovarianceDeterminant(; shr = tiny, rw = nothing), X)
        @test all(iszero, X[.!POR.robust_outliers(raws.intensity, raws.d2, 4, 0.975), 4])
        rs = StatsAPI.fit(MinimumCovarianceDeterminant(; shr = tiny,
                                                       exact_fit = DropExactFit()), X)
        @test rs.sigma ==
              cov(MinimumCovarianceDeterminant(; shr = tiny, exact_fit = nothing), X)
        @test rs.w != raws.w
        # The bisquare M-step stops at its last iterate before the weights of an exact fit.
        bq = MinimumCovarianceDeterminant(; exact_fit = DropExactFit(),
                                          rw = BisquareReweighting())
        @test_throws "hyperplane" POR.bisquare_mstep(BisquareReweighting(), X, raw.mu,
                                                     raw.sigma, cholesky(raw.sigma), false,
                                                     0.975, nothing, PivotShareTest())
        # The stop is no failure to converge, so the fit does not warn.
        rb = @test_logs StatsAPI.fit(bq, X)
        @test isposdef(rb.sigma)
        # A stop at the first step returns the raw covariance, which is symmetric in the
        # arithmetic. The product of its two triangular factors is not, from about 20 assets on.
        X20 = exact_fit_sample(1, 0.6; n = 400, p = 20)
        raw20 = StatsAPI.fit(MinimumCovarianceDeterminant(; exact_fit = DropExactFit(),
                                                          rw = nothing), X20)
        r20 = StatsAPI.fit(bq, X20)
        @test r20.mu ≈ raw20.mu rtol = 1e-12
        @test r20.sigma ./ r20.sigma[1, 1] ≈ raw20.sigma ./ raw20.sigma[1, 1] rtol = 1e-12
        @test issymmetric(r20.sigma)
        @test isposdef(r20.sigma)
        wfactor(w, mu, fixed) = POR.scatter_cholesky(POR.weighted_scatter(X, w, mu, fixed)[2],
                                                     size(X, 1))
        @test isnothing(wfactor(rb.w, rb.mu, false))
        @test_throws "hyperplane" POR.weighted_shape(X, rb.w, rb.mu, false)
        @test !isnothing(wfactor(raw.w, raw.mu, false))
        # The days of a zero return lie on a hyperplane through their mean, and not through a
        # fixed centre off it.
        zw = float.(iszero.(X[:, 4]))
        @test isnothing(wfactor(zw, [0, 0, 0, 0.5], false))
        @test !isnothing(wfactor(zw, [0, 0, 0, 0.5], true))
        # 80 % of zero returns make each start of the search an exact fit.
        X8 = exact_fit_sample(1, 0.8)
        @test_throws "each start of the search of the MCD is an exact fit" cov(drop, X8)
        # One variable: the best run of values that are not all equal, with a free centre, and
        # `h - 1` zeros with the least value that is not zero, with a fixed centre.
        x = X[:, 4:4]
        hx = POR.mcd_subset_size(nothing, 0.5, 100, 1)
        sx = sort(vec(x))
        best = minimum(var(sx[k:(k + hx - 1)])
                       for k in 1:(100 - hx + 1) if sx[k] != sx[k + hx - 1])
        @test_throws "exact fit" cov(MinimumCovarianceDeterminant(; rw = nothing,
                                                                  exact_fit = nothing), x)
        r1 = StatsAPI.fit(MinimumCovarianceDeterminant(; rw = nothing, ssc = nothing,
                                                       exact_fit = DropExactFit()), x)
        @test r1.sigma[1] ≈ best * POR.mcd_consistency(1, hx / 100)
        med = MedianExpectedReturns()
        @test_throws "exact fit" cov(MinimumCovarianceDeterminant(; me = med, rw = nothing,
                                                                  exact_fit = nothing), x)
        rf = StatsAPI.fit(MinimumCovarianceDeterminant(; me = med, rw = nothing,
                                                       ssc = nothing,
                                                       exact_fit = DropExactFit()), x)
        @test rf.mu == [0.0]
        @test rf.sigma[1] ≈
              minimum(abs2, filter(!iszero, vec(x))) / hx * POR.mcd_consistency(1, hx / 100)
        # A shrinkage makes the scatter of a run of zeros regular, so the run is no exact fit,
        # and the rule keeps it.
        shr = MinimumCovarianceDeterminantShrinkage(; intensity = 0.2)
        for me in (nothing, med)
            r0 = StatsAPI.fit(MinimumCovarianceDeterminant(; me = me, shr = shr,
                                                           rw = nothing,
                                                           exact_fit = nothing), x)
            @test all(iszero, x[r0.w .> 0, 1])
            @test r0.sigma ==
                  cov(MinimumCovarianceDeterminant(; me = me, shr = shr, rw = nothing,
                                                   exact_fit = DropExactFit()), x)
        end
    end
    @testset "An exact fit kept as a diagnostic (#2643)" begin
        keep(; kwargs...) = MinimumCovarianceDeterminant(; exact_fit = KeepExactFit(),
                                                         kwargs...)
        # The observations of `r` lie on the hyperplanes of the fit, to the rounding.
        function on_planes(X, r, rows)
            hp = r.hyperplane
            return maximum(abs, X[rows, :] * hp.normal .- transpose(hp.offset))
        end
        # The interface of the family.
        @test POR.exact_fit_objective(KeepExactFit(), -3.5) == -Inf
        @test POR.exact_fit_objective(KeepExactFit(), Inf) == -Inf
        @test POR.exact_fit_stop(KeepExactFit(), nothing)
        @test !POR.exact_fit_stop(KeepExactFit(), cholesky([2.0 0.5; 0.5 1.0]))
        # On data with no exact fit, the rule changes nothing and does not warn.
        Xc, = robust_test_sample(StableRNG(7), 150, 3; nbad = 20, shift = 5)
        rc = @test_logs StatsAPI.fit(keep(), Xc)
        dc = StatsAPI.fit(MinimumCovarianceDeterminant(), Xc)
        @test isnothing(rc.hyperplane)
        @test rc.sigma == dc.sigma
        @test rc.d2 == dc.d2
        # The default is unchanged: it drops the exact fit, and its fit has no hyperplane.
        X = exact_fit_sample(1, 0.6)
        n, p = size(X)
        h = POR.mcd_subset_size(nothing, 0.5, n, p)
        zero4 = iszero.(X[:, 4])
        d = StatsAPI.fit(MinimumCovarianceDeterminant(), X)
        @test isnothing(d.hyperplane)
        @test d.sigma ==
              StatsAPI.fit(MinimumCovarianceDeterminant(; exact_fit = DropExactFit()), X).sigma
        # The C-steps keep the exact fit that a step reaches, and a start that is one.
        Z = first(POR.mcd_standardise(X, nothing))
        start = collect(1:h)
        idx, obj, done = POR.mcd_csteps(Z, start, h, false, nothing, 200, KeepExactFit(),
                                        PivotShareTest())
        @test (obj, done) == (-Inf, true)
        @test isnothing(POR.scatter_cholesky(POR.mcd_subset_fit(Z, idx, false)[2], h))
        prev, = POR.mcd_csteps(Z, start, h, false, nothing, 200, DropExactFit(),
                               PivotShareTest())
        @test idx != prev
        zs = findall(zero4)[1:h]
        @test POR.mcd_csteps(Z, reverse(zs), h, false, nothing, 200, KeepExactFit(),
                             PivotShareTest()) == (zs, -Inf, true)
        # The raw exact fit: h days of a zero return of the last asset, on the hyperplane of
        # the normal e4 and the offset zero.
        for alg in (DetMCD(), FastMCD(; seed = 1, n_starts = 50))
            r = @test_logs (:warn, r"exact fit") StatsAPI.fit(keep(; alg = alg,
                                                                   rw = nothing), X)
            hp = r.hyperplane
            sub = r.w .> 0
            @test count(sub) == h
            @test all(zero4[sub])
            @test size(hp.normal) == (p, 1)
            @test abs.(vec(hp.normal)) ≈ [0, 0, 0, 1] atol = 1e-12
            @test abs(only(hp.offset)) <= 1e-15
            @test on_planes(X, r, sub) <= 1e-15
            @test rank(r.sigma) == p - 1
            @test r.mu[4] == 0
            # Each day of a zero return is on the hyperplane, and has the distance in the
            # pseudo-inverse of the covariance. Every other day is at the distance `Inf`.
            @test isfinite.(r.d2) == zero4
            D = X[zero4, :] .- transpose(r.mu)
            @test r.d2[zero4] ≈ vec(sum((D * pinv(r.sigma)) .* D; dims = 2)) rtol = 1e-8
            @test r.outliers[.!zero4] == trues(count(!, zero4))
            @test r.outliers[zero4] ==
                  (r.d2[zero4] .> quantile(POR.Distributions.Chisq(p - 1), 0.975))
            # The consistency factor reads the rank `p - 1` of the fit, in the raw fit and in
            # the reweighting step (#2643). The raw fit reads the share of the days on the
            # hyperplane that its subset holds (#2889).
            r0 = @test_logs (:warn, r"exact fit") StatsAPI.fit(keep(; alg = alg,
                                                                    rw = nothing,
                                                                    ssc = nothing), X)
            @test r0.sigma ≈
                  POR.mcd_consistency(p - 1, h / count(zero4)) * cov(X[r0.w .> 0, :]) rtol = 1e-12
            @test r.sigma ≈ r0.sigma * POR.mcd_correction(keep().ssc, p, n, 0.5, :raw) rtol = 1e-12
            w0 = @test_logs (:warn, r"exact fit") StatsAPI.fit(keep(; alg = alg,
                                                                    ssc = nothing), X)
            @test w0.sigma ≈ POR.mcd_consistency(p - 1, 0.975) * cov(X[w0.w .> 0, :]) rtol = 1e-12
            # The reweighting step keeps the days on the hyperplane, whose fit is an exact fit
            # too.
            rw = @test_logs (:warn, r"exact fit") StatsAPI.fit(keep(; alg = alg), X)
            @test all(zero4[rw.w .> 0])
            @test rank(rw.sigma) == p - 1
            @test on_planes(X, rw, rw.w .> 0) <= 1e-15
            # Its cut-off reads the rank `p - 1` of the raw fit, as the flags of the raw fit
            # do: it keeps the days inside the quantile of `p - 1` degrees of freedom. At the
            # median, some days lie between that quantile and the one of `p`.
            rh = @test_logs (:warn, r"exact fit") StatsAPI.fit(keep(; alg = alg,
                                                                    rw = MinimumCovarianceDeterminantReweighting(;
                                                                                                                 q = 0.5)),
                                                               X)
            qk = quantile(POR.Distributions.Chisq(p - 1), 0.5)
            @test any(qk .< r.d2 .<= quantile(POR.Distributions.Chisq(p), 0.5))
            @test (rh.w .> 0) == (r.d2 .<= qk)
            @test (rw.w .> 0) == (r.d2 .<= quantile(POR.Distributions.Chisq(p - 1), 0.975))
            # The bisquare M-step cannot scale an exact fit to the determinant one, so it
            # returns the raw exact fit.
            rb = StatsAPI.fit(keep(; alg = alg, rw = BisquareReweighting()), X)
            @test rb.sigma == r.sigma
            @test rb.hyperplane.normal == r.hyperplane.normal
            @test rb.d2 == r.d2
        end
        # A shrinkage of the intensity zero leaves the exact fit singular. Each day off the
        # hyperplane is at the distance `Inf`, an outlier, and the cut-off of the shrunk fit
        # reads the finite distances.
        d2i = [1.0, 2.0, Inf, 1.5, 0.5, 9.0]
        fin = isfinite.(d2i)
        oi = POR.robust_outliers(0.0, d2i, 2, 0.9)
        @test oi[3]
        @test oi[fin] == POR.robust_outliers(0.0, d2i[fin], 2, 0.9)
        zshr = MinimumCovarianceDeterminantShrinkage(; intensity = 0)
        for rw in (nothing, MinimumCovarianceDeterminantReweighting())
            ce = keep(; shr = zshr, rw = rw)
            rz = @test_logs (:warn, r"exact fit") match_mode = :any StatsAPI.fit(ce, X)
            @test size(rz.hyperplane.normal) == (p, 1)
            @test isfinite.(rz.d2) == zero4
            @test all(rz.outliers[.!zero4])
            @test rz.outliers[zero4] ==
                  POR.robust_outliers(rz.intensity, rz.d2[zero4], p - 1, ce.q)
        end
        # Two assets of a zero return on the same days give two hyperplanes. The search first
        # reaches the exact fit of `h - 1` of these days and one more day, on which the two
        # assets are proportional, an exact fit on one hyperplane (#2832).
        X2 = copy(X)
        X2[zero4, 3] .= 0
        rs = @test_logs (:warn, r"exact fit") StatsAPI.fit(keep(; rw = nothing), X2)
        @test count((rs.w .> 0) .& .!zero4) == 1
        @test size(rs.hyperplane.normal) == (p, 1)
        r2, C2 = POR.mcd_fit(keep(; rw = nothing), POR.mcd_sample(nothing, X2, nothing),
                             findall(zero4), 1.0, 1.0, nothing, KeepExactFit())
        @test isnothing(C2)
        @test size(r2.hyperplane.normal) == (p, 2)
        @test r2.hyperplane.normal' * r2.hyperplane.normal ≈ I atol = 1e-12
        @test norm(r2.hyperplane.normal[1:2, :]) <= 1e-12
        @test rank(r2.sigma) == p - 2
        @test POR.exact_fit_rank(r2.hyperplane, p) == p - 2
        @test POR.exact_fit_rank(nothing, p) == p
        @test POR.exact_fit_rank(r2.hyperplane, 2) == 1
        @test on_planes(X2, r2, zero4) <= 1e-15
        @test isfinite.(r2.d2) == zero4
        # A fixed centre: the hyperplane goes through it.
        med = MedianExpectedReturns()
        rf = StatsAPI.fit(keep(; me = med, rw = nothing), X)
        @test rf.mu == mean(med, X; dims = 1)[:]
        @test only(rf.hyperplane.offset) ≈ only(transpose(rf.hyperplane.normal) * rf.mu)
        @test on_planes(X, rf, rf.w .> 0) <= 1e-15
        # One variable: the run of `h` zeros has the variance zero, so the rank is zero, and
        # each day of a zero return is at the distance zero.
        x = X[:, 4:4]
        hx = POR.mcd_subset_size(nothing, 0.5, n, 1)
        r1 = StatsAPI.fit(keep(; rw = nothing, ssc = nothing), x)
        @test r1.sigma == zeros(1, 1)
        @test abs.(r1.hyperplane.normal) == ones(1, 1)
        @test r1.d2 == ifelse.(zero4, 0.0, Inf)
        @test r1.outliers == .!zero4
        @test count(r1.w .> 0) == hx
        # A hyperplane that is no axis, the subset of every observation: `alpha = 1`.
        rng = StableRNG(3)
        X3 = randn(rng, 50, 3)
        X3[:, 3] .= X3[:, 1] .+ 2 .* X3[:, 2]
        @test_throws "Use `exact_fit = KeepExactFit()`" cov(MinimumCovarianceDeterminant(;
                                                                                         alpha = 1,
                                                                                         ssc = nothing),
                                                            X3)
        r3 = StatsAPI.fit(keep(; alpha = 1, ssc = nothing, rw = nothing), X3)
        nrm = vec(r3.hyperplane.normal)
        @test abs.(nrm) ≈ [1, 2, 1] ./ sqrt(6) rtol = 1e-10
        @test on_planes(X3, r3, 1:50) <= 1e-12
        @test all(isfinite, r3.d2)
        # A raw subset of `h < n` observations that is an exact fit, such as one that holds a
        # value past the bound of the search, raises under `DropExactFit`, with no claim that it
        # holds every observation.
        smp = POR.mcd_sample(nothing, X, nothing)
        @test_throws "the observations of the raw fit of the MCD lie on a hyperplane" POR.exact_fit_result(DropExactFit(),
                                                                                                           MinimumCovarianceDeterminant(),
                                                                                                           smp,
                                                                                                           findall(zero4)[1:h],
                                                                                                           1.0,
                                                                                                           1.0,
                                                                                                           nothing,
                                                                                                           nothing)
        # The fields of the result.
        @test_throws DimensionMismatch ExactFitHyperplane(; normal = ones(2, 2),
                                                          offset = [0.0])
        hp = ExactFitHyperplane(; normal = reshape([0.0, 1.0], 2, 1), offset = [0.0])
        @test_throws DimensionMismatch RobustCovarianceResult(; mu = [0.0],
                                                              sigma = ones(1, 1),
                                                              d2 = [1.0], w = [1.0],
                                                              outliers = falses(1),
                                                              hyperplane = hp)
        @test isnothing(RobustCovarianceResult([0.0], ones(1, 1), [1.0], [1.0], falses(1),
                                               nothing).hyperplane)
    end
    @testset "The raw factor of an exact fit reads the share on its hyperplanes (#2889)" begin
        # The subset is a share of the days on the hyperplanes, which hold it.
        w = [1.0, 1.0, 0.0, 0.0, 0.0]
        @test POR.exact_fit_share(nothing, 0.4, w, [1.0, 2.0, 3.0, Inf, 4.0]) == 2 / 4
        @test POR.exact_fit_share(nothing, 0.4, w, [1.0, 2.0, Inf, Inf, Inf]) == 1
        # The reweighting step passes its raw fit, and keeps its own fraction.
        raw = RobustCovarianceResult([0.0], ones(1, 1), [1.0], [1.0], falses(1), nothing)
        @test POR.exact_fit_share(raw, 0.975, w, [1.0, 2.0, 3.0, Inf, 4.0]) == 0.975
        # 300 of 400 days are normal on the hyperplane x4 = 0, with the covariance `A` there.
        # The mean of the raw covariance over 40 samples is 1.016 times the one of `A`. At the
        # share `h / n` it was 1.36 times. The ratios of the samples have a standard deviation
        # of 0.059, so their mean has one of 0.009, and 0.05 is above five of them.
        A = [1.0 0.5 0.2; 0.5 2.0 0.3; 0.2 0.3 0.5]
        n, m = 400, 300
        ce = MinimumCovarianceDeterminant(; exact_fit = KeepExactFit(), rw = nothing,
                                          ssc = nothing)
        ratios = map(1:40) do seed
            rng = StableRNG(seed)
            X = hcat(randn(rng, n, 3) * cholesky(A).U, zeros(n))
            X[(m + 1):n, 4] .= randn(rng, n - m)
            r = @test_logs (:warn, r"exact fit") StatsAPI.fit(ce, X)
            @test count(isfinite, r.d2) == m
            return tr(A \ r.sigma[1:3, 1:3]) / 3
        end
        @test mean(ratios) ≈ 1 atol = 0.05
        h = POR.mcd_subset_size(nothing, 0.5, n, 4)
        # The reweighting step adds days on the hyperplane to the subset.
        rng = StableRNG(1)
        X = randn(rng, n, 4)
        X[1:m, 4] .= 0
        rw = @test_logs (:warn, r"exact fit") StatsAPI.fit(MinimumCovarianceDeterminant(;
                                                                                        exact_fit = KeepExactFit()),
                                                           X)
        @test h < count(rw.w .> 0) <= m
        @test all(iszero, X[rw.w .> 0, 4])
        @test POR.mcd_consistency(3, h / n) / POR.mcd_consistency(3, h / m) > 1.3
    end
    @testset "The days on the hyperplanes of an exact fit (#2958)" begin
        # 75 % of the days lie on the hyperplanes. The bound of the residual was the root of
        # `n * tau`: 0.4 standard deviations for 2000 days of Float32 at the default test.
        function plane_sample(kind, seed, n, T)
            rng = StableRNG(seed)
            X = randn(rng, n, 4)
            on = falses(n)
            on[randperm(rng, n)[1:(3 * n ÷ 4)]] .= true
            if kind == :lever
                # Three days on the hyperplane are far inside it.
                X[findall(on)[1:3], 1:2] .*= 1000
            end
            X = T.(X)
            z = X[:, 4]
            a, b = X[:, 1], X[:, 2]
            if kind == :zero
                X[:, 4] .= 0
            elseif kind == :far
                X[:, 4] .= a .+ b .+ 1000
            elseif kind == :two
                X[on, 3] .= a[on] .- 1
                X[:, 4] .= a .+ b
            else
                X[:, 4] .= T(0.3) .* a .- T(1.7) .* b .+ T(0.05)
            end
            # Each other day is at least 0.05 from the hyperplane, far above the rounding.
            X[.!on, 4] .+= (z .+ T(0.05) .* sign.(z))[.!on]
            return X, on
        end
        keep(test, rw = nothing) = MinimumCovarianceDeterminant(;
                                                                exact_fit = KeepExactFit(),
                                                                exact_fit_test = test,
                                                                ssc = nothing, rw = rw)
        fits(ce, X; kw...) = @test_logs (:warn, r"exact fit") match_mode = :any StatsAPI.fit(ce,
                                                                                             X;
                                                                                             kw...)
        # The case of the defect: about 80 of the 500 days off the hyperplane were on it, and
        # the reweighting step kept most of them.
        Xz, onz = plane_sample(:zero, 1, 2000, Float32)
        @test isfinite.(fits(keep(PivotShareTest()), Xz).d2) == onz
        rz = fits(keep(PivotShareTest(), MinimumCovarianceDeterminantReweighting()), Xz)
        @test all(onz[rz.w .> 0])
        # A subset of days on the hyperplanes finds each of them, and no other day.
        zero_centre = Dict(:zero => [0, 0, 0, 0], :lin => [0, 0, 0, 0.05],
                           :lever => [0, 0, 0, 0.05], :far => [0, 0, 0, 1000],
                           :two => [0, 0, -1, 0])
        for kind in (:zero, :lin, :lever, :far, :two), n in (100, 2000),
            T in (Float32, Float64), test in (PivotShareTest(), DeviationRankTest()),
            centre in (nothing, T.(zero_centre[kind]))

            X, on = plane_sample(kind, 3, n, T)
            idx = findall(on)[1:(n ÷ 2 + 3)]
            r = POR.exact_fit_result(KeepExactFit(), keep(test),
                                     POR.mcd_sample(nothing, X, centre), idx, one(T),
                                     T(0.5), nothing, nothing)
            @test all(isfinite, r.d2[idx])
            @test size(r.hyperplane.normal, 2) == 1 + (kind == :two)
            @test isfinite.(r.d2) == on
        end
        # Days near the hyperplane of a fit whose own days are near it: the bound reads their
        # spread, so the days outside the subset are on it too.
        rng = StableRNG(4)
        Xn, onn = plane_sample(:zero, 4, 500, Float64)
        Xn[onn, 4] .= Xn[onn, 1] .+ 1e-9 .* randn(rng, count(onn))
        @test isfinite.(fits(keep(PivotShareTest()), Xn).d2) == onn
        # In Float64, the old bound was about 4e-6 standard deviations for 500 days. A day at
        # 1e-6 is off the hyperplane, 1e9 times the rounding from it.
        Xc, onc = plane_sample(:zero, 5, 500, Float64)
        off = findfirst(!, onc)
        Xc[off, 4] = 1e-6
        @test isfinite.(fits(keep(PivotShareTest()), Xc).d2) == onc
    end
    @testset "The fit reads an exact fit as its search does (#2827)" begin
        # The last asset is 0.1 on 60 % of the days. The mean of `k` copies of 0.1 can differ
        # from 0.1 in the last bit, which gave its scatter the variance 2e-34, a regular fit.
        rng = StableRNG(1)
        X = randn(rng, 100, 4)
        on = rand(rng, 100) .< 0.6
        X[on, 4] .= 0.1
        @test iszero(POR.mcd_subset_fit(X, findall(on), false)[2][4, 4])
        @test iszero(POR.weighted_scatter(X, float.(on), zeros(4), false)[2][4, 4])
        @test first(POR.weighted_scatter(X, float.(on), zeros(4), false))[4] == 0.1
        # The days that the reweighting step keeps are an exact fit, so `DropExactFit` keeps the
        # raw fit, and `KeepExactFit` returns the exact fit with its hyperplane.
        raw = StatsAPI.fit(MinimumCovarianceDeterminant(; rw = nothing), X)
        r = StatsAPI.fit(MinimumCovarianceDeterminant(), X)
        @test r.sigma == raw.sigma
        @test r.sigma[4, 4] > 1e-5
        rk = @test_logs (:warn, r"exact fit") match_mode = :any StatsAPI.fit(MinimumCovarianceDeterminant(;
                                                                                                          exact_fit = KeepExactFit()),
                                                                             X)
        @test abs.(vec(rk.hyperplane.normal)) ≈ [0, 0, 0, 1]
        @test abs.(rk.hyperplane.offset) ≈ [0.1]
        # One variable, and the bisquare M-step, whose weights end on the days of 0.1.
        @test cov(MinimumCovarianceDeterminant(), X[:, 4:4])[1] > 1e-5
        rb = StatsAPI.fit(MinimumCovarianceDeterminant(; rw = BisquareReweighting()), X)
        @test rb.sigma[4, 4] > 1e-7
        # Of the 120 days, 65 % lie on a hyperplane. Each subset of `h` days on it is an exact fit
        # (#2832), so FastMCD returns a regular subset, and the fit reads it as the search does.
        rng = StableRNG(5)
        X5 = randn(rng, 120, 4)
        on5 = rand(rng, 120) .< 0.65
        X5[on5, 4] .= 0.3 .* X5[on5, 1] .- 1.7 .* X5[on5, 2] .+ 0.05
        ce5 = MinimumCovarianceDeterminant(; alg = FastMCD(; seed = 2, n_starts = 100))
        smp = POR.mcd_sample(nothing, X5, nothing)
        h = POR.mcd_subset_size(nothing, 0.5, 120, 4)
        c = POR.mcd_consistency(4, h / 120)
        idx, = POR.mcd_search(ce5.alg, smp, h, c, ce5.max_iters, DropExactFit(),
                              PivotShareTest())
        @test !isnothing(POR.scatter_cholesky(POR.mcd_subset_fit(smp.Z, idx, false)[2], h))
        @test first(POR.mcd_fit(ce5, smp, idx, c, h / 120, nothing)).w ==
              float.(in(idx).(1:120))
        @test all(isfinite, StatsAPI.fit(ce5, X5).sigma)
        # A value past the bound of the search enters the fit with its own value.
        Xo = randn(StableRNG(9), 80, 3)
        Xo[5, 1] = 1e6
        sub = collect(1:50)
        for (shr, rho) in ((nothing, nothing),
                           (MinimumCovarianceDeterminantShrinkage(; target = ConstantCorrelationTarget(),
                                                                  intensity = 0.3), 0.3))
            so = POR.mcd_sample(shr, Xo, nothing)
            @test so.Y !== so.Z
            @test so.Y[setdiff(1:80, 5), :] ≈ so.Z[setdiff(1:80, 5), :]
            ro, Co = POR.mcd_fit(MinimumCovarianceDeterminant(), so, sub, 1.0, 1.0, rho)
            # The factor is the one of the scatter in the coordinates of the search.
            @test (Co.U * so.scl)' * (Co.U * so.scl) ≈ ro.sigma rtol = 1e-10
            @test ro.mu ≈ vec(mean(Xo[sub, :]; dims = 1)) rtol = 1e-12
            ref = isnothing(rho) ? cov(Xo[sub, :]) : 0.7 * cov(Xo[sub, :]) + 0.3 * so.target
            @test ro.sigma ≈ ref rtol = 1e-10
            @test issymmetric(ro.sigma)
        end
        # With no value past the bound, the search and the fit share one matrix.
        @test smp.Y === smp.Z
        # A target of `Float64` moves the coordinates of the search to `Float64`, and the fit
        # in the units of the data keeps the type of the data, with a full and a diagonal root.
        X32 = Float32.(randn(StableRNG(3), 60, 4))
        for tgt in (nothing, ConstantCorrelationTarget(), Diagonal(collect(1.0:4.0)))
            shr = if isnothing(tgt)
                nothing
            else
                MinimumCovarianceDeterminantShrinkage(; target = tgt, intensity = 0.2f0)
            end
            r32 = StatsAPI.fit(MinimumCovarianceDeterminant(; shr = shr), X32)
            @test eltype(r32.mu) == Float32
            @test eltype(r32.sigma) == Float32
            @test issymmetric(r32.sigma)
            @test r32.sigma ≈
                  StatsAPI.fit(MinimumCovarianceDeterminant(; shr = shr), Float64.(X32)).sigma rtol = 1e-4
        end
        # The bisquare step reads a constant of `Float64`, and its fit keeps the type of the data.
        bq32 = MinimumCovarianceDeterminant(; rw = BisquareReweighting())
        r32 = StatsAPI.fit(bq32, X32)
        @test eltype(r32.mu) == Float32
        @test eltype(r32.sigma) == Float32
        @test issymmetric(r32.sigma)
        @test r32.sigma ≈ StatsAPI.fit(bq32, Float64.(X32)).sigma rtol = 1e-3
        # With a target of `Float32`, each test of an exact fit keeps the search in `Float32`.
        shr32 = MinimumCovarianceDeterminantShrinkage(; target = Diagonal(ones(Float32, 4)),
                                                      intensity = 0.2f0)
        for test in (PivotShareTest(), DeviationRankTest())
            r32 = StatsAPI.fit(MinimumCovarianceDeterminant(; shr = shr32,
                                                            exact_fit_test = test), X32)
            @test eltype(r32.d2) == Float32
            @test eltype(r32.sigma) == Float32
        end
    end
    @testset "The test of an exact fit covers the rounding of its scatter (#2832)" begin
        # Of the 120 days, 65 % lie on the hyperplane x4 = 0.3 x1 - 1.7 x2 + 0.05. The pivot
        # share of the exact fit of `h` of them read 1.3e-15, above the old tolerance `p * eps`,
        # so the fit returned a correlation of the least eigenvalue 7.1e-16.
        rng = StableRNG(5)
        X5 = randn(rng, 120, 4)
        on5 = rand(rng, 120) .< 0.65
        X5[on5, 4] .= 0.3 .* X5[on5, 1] .- 1.7 .* X5[on5, 2] .+ 0.05
        lce(r) = (d = sqrt.(diag(r.sigma));
                  eigmin(Symmetric(r.sigma ./ (d .* transpose(d)))))
        fast = FastMCD(; seed = 2, n_starts = 100)
        r = StatsAPI.fit(MinimumCovarianceDeterminant(; alg = fast), X5)
        @test lce(r) > 1e-8
        rd = StatsAPI.fit(MinimumCovarianceDeterminant(; alg = fast,
                                                       exact_fit_test = DeviationRankTest()),
                          X5)
        @test lce(rd) > 1e-8
        # Each test reads every subset of `h` days on the hyperplane as an exact fit. The old
        # rule read some of them as regular.
        Z = POR.mcd_sample(nothing, X5, nothing).Z
        h = POR.mcd_subset_size(nothing, 0.5, 120, 4)
        days = findall(on5)
        old = 0
        for _ in 1:300
            idx = sort(sample(rng, days, h; replace = false))
            _, S, D = POR.mcd_subset_fit(Z, idx, false)
            @test isnothing(POR.scatter_factor(PivotShareTest(), S, D, h - 1, nothing))
            @test isnothing(POR.scatter_factor(DeviationRankTest(), S, D, h - 1, nothing))
            C = cholesky(Symmetric(S); check = false)
            old += issuccess(C) &&
                   all(j -> abs2(C.factors[j, j]) > 4 * eps() * S[j, j], 1:4)
        end
        @test old > 0
        # The rank test of the deviations reads a nearly dependent asset as regular, where the
        # share test of the scatter reads an exact fit, and its factor is the Cholesky factor.
        Xn = randn(StableRNG(7), 60, 3)
        Xn[:, 3] .= Xn[:, 1] .+ 1e-9 .* randn(StableRNG(8), 60)
        _, S, D = POR.mcd_subset_fit(Xn, collect(1:60), false)
        @test isnothing(POR.scatter_factor(PivotShareTest(), S, D, 59, nothing))
        Cd = POR.scatter_factor(DeviationRankTest(), S, D, 59, nothing)
        @test Cd.U' * Cd.U ≈ S rtol = 1e-12
        @test all(>(0), diag(Cd.U))
        # With a shrinkage, the rows of the target join the deviations.
        reg = POR.SubsetShrinkage(0.25, 2.0, Diagonal(ones(3)))
        Sr = POR.shrink_scatter!(copy(S), reg)
        @test POR.scatter_factor(DeviationRankTest(), Sr, D, 59, reg).U ≈ cholesky(Sr).U
        @test POR.scatter_factor(PivotShareTest(), Sr, D, 59, reg).U ≈ cholesky(Sr).U
        # Fewer rows than assets are an exact fit.
        @test isnothing(POR.scatter_factor(DeviationRankTest(), D[1:2, :]' * D[1:2, :],
                                           D[1:2, :], 1, nothing))
        # The spectrum of the rank test pads the eigenvalues past the rows with zeros.
        lambda, V, tau = POR.exact_fit_spectrum(DeviationRankTest(), D[1:2, :]' * D[1:2, :],
                                                D[1:2, :])
        @test lambda[1] == 0
        @test issorted(lambda)
        @test V * Diagonal(lambda) * V' ≈ D[1:2, :]' * D[1:2, :]
        @test 0 < tau < 1e-20
        # A test of the caller: the fit reads its factor and its spectrum. It reads an asset
        # within 1e-6 of another as an exact fit, on the hyperplane x3 = x1, where the default
        # reads a regular fit.
        Xm = copy(Xn)
        Xm[:, 3] .= Xm[:, 1] .+ 1e-6 .* randn(StableRNG(9), 60)
        rq = @test_logs (:warn, r"exact fit") StatsAPI.fit(MinimumCovarianceDeterminant(;
                                                                                        exact_fit = KeepExactFit(),
                                                                                        exact_fit_test = RootEpsExactFitTest(),
                                                                                        rw = nothing),
                                                           Xm)
        @test abs.(vec(rq.hyperplane.normal)) ≈ [1, 0, 1] / sqrt(2) atol = 1e-6
        @test isnothing(StatsAPI.fit(MinimumCovarianceDeterminant(;
                                                                  exact_fit = KeepExactFit(),
                                                                  rw = nothing), Xm).hyperplane)
        # On regular data, the two tests give one fit: the search, one variable, a shrinkage and
        # the bisquare step.
        Xr = randn(StableRNG(11), 80, 3)
        for kw in ((;), (; alg = fast), (; rw = BisquareReweighting()),
                   (; shr = MinimumCovarianceDeterminantShrinkage()))
            ce = MinimumCovarianceDeterminant(; kw...)
            cr = MinimumCovarianceDeterminant(; kw..., exact_fit_test = DeviationRankTest())
            ra, rr = StatsAPI.fit(ce, Xr), StatsAPI.fit(cr, Xr)
            @test rr.w ≈ ra.w rtol = 1e-12
            @test rr.sigma ≈ ra.sigma rtol = 1e-10
            @test StatsAPI.fit(cr, Xr[:, 1:1]).sigma ≈ StatsAPI.fit(ce, Xr[:, 1:1]).sigma rtol = 1e-10
        end
        # The exact fit of the rank test has the hyperplane of the share test.
        keep(test) = MinimumCovarianceDeterminant(; exact_fit = KeepExactFit(),
                                                  exact_fit_test = test)
        ka = @test_logs (:warn, r"exact fit") match_mode = :any StatsAPI.fit(keep(PivotShareTest()),
                                                                             X5)
        kr = @test_logs (:warn, r"exact fit") match_mode = :any StatsAPI.fit(keep(DeviationRankTest()),
                                                                             X5)
        @test abs.(kr.hyperplane.normal) ≈ abs.(ka.hyperplane.normal)
        @test isfinite.(kr.d2) == isfinite.(ka.d2) == on5
    end
    @testset "The M-step of the bisquare reweighting reads the test of an exact fit" begin
        # An asset within 8e-8 of another on 400 days. The least pivot share of the raw
        # covariance, 34 eps, is above the rounding of its formation from the h = 202 rows,
        # about sqrt(h) eps, and below the tolerance of the share test, (h + p) eps = 205 eps.
        # The M-step read the raw covariance and each iterate at the share test, and raised.
        # Measured on 20 draws at this offset: the least computed share was 13 eps, at most
        # 9 eps from the exact share of the subset, and the share test raised on each draw.
        # On this draw the M-step runs down to the offset 4.5e-8, and the share test raises
        # up to 1.4e-7.
        Xb = randn(StableRNG(9), 400, 3)
        Xb[:, 3] .= Xb[:, 1] .+ 8e-8 .* randn(StableRNG(1009), 400)
        ce = MinimumCovarianceDeterminant(; exact_fit_test = DeviationRankTest(),
                                          rw = BisquareReweighting())
        rb = StatsAPI.fit(ce, Xb)
        @test isnothing(rb.hyperplane)
        @test all(isfinite, rb.d2)
        @test count(>(0), rb.w) > 350
        # The fit of the M-step is its own fixed point: its weights give its location.
        @test rb.mu ≈ vec(sum(rb.w .* Xb; dims = 1)) / sum(rb.w) rtol = 1e-6
        # The share test reads every day as on the hyperplane x3 = x1, and the search raises.
        @test_throws SingularFitError StatsAPI.fit(MinimumCovarianceDeterminant(;
                                                                                rw = BisquareReweighting()),
                                                   Xb)
        # An asset within 1e-8, and within 1e-9, of another. The least pivot share, about the
        # square of the offset, is below the rounding of the raw covariance, and the factor of
        # the raw fit keeps it. The M-step factorised the raw covariance. It raised, or gave
        # distances that were wrong by up to 80 % (#2860).
        Xc = randn(StableRNG(9), 400, 3)
        g = randn(StableRNG(1009), 400)
        for off in (1e-8, 1e-9)
            Xc[:, 3] .= Xc[:, 1] .+ off .* g
            rc = StatsAPI.fit(ce, Xc)
            @test isnothing(rc.hyperplane)
            @test all(isfinite, rc.d2)
            @test count(>(0), rc.w) > 350
            # The distances do not depend on the coordinates. The M-step with the difference in
            # place of the asset has no small pivot, and gives the same ones from the same
            # subset.
            raw = StatsAPI.fit(MinimumCovarianceDeterminant(;
                                                            exact_fit_test = DeviationRankTest(),
                                                            rw = nothing), Xc)
            Xg = [Xc[:, 1:2] (Xc[:, 3] .- Xc[:, 1]) ./ off]
            sub = Xg[raw.w .> 0, :]
            Sg = cov(sub) .* (raw.sigma[1, 1] / var(sub[:, 1]))
            rg = POR.bisquare_mstep(BisquareReweighting(), Xg, vec(mean(sub; dims = 1)), Sg,
                                    cholesky(Sg), false, 0.975, nothing, PivotShareTest())
            @test rc.outliers == rg.outliers
            @test rc.d2 ≈ rg.d2 rtol = 1e-5
            # A fixed centre stays at its value.
            @test StatsAPI.fit(ce, Xc; mean = [0.1 0.2 0.1]).mu == [0.1, 0.2, 0.1]
        end
    end
    @testset "The hyperplanes of an exact fit far from zero" begin
        # Two hyperplanes, x3 = x1 + 1000 and x4 = x2 + 1000, of exact data near 1000 and
        # 2000: each value is a multiple of 2^-40, so each sum is exact. The rounding of the
        # location, about 1e-13, was a shift of the deviations. The rank test read it as a
        # share above its tolerance, and found one hyperplane.
        rng = StableRNG(1)
        Xf = round.((1000 .+ randn(rng, 100, 4)) .* 2.0^40) ./ 2.0^40
        onf = rand(rng, 100) .< 0.7
        Xf[:, 3:4] .+= 1000
        Xf[onf, 3] .= Xf[onf, 1] .+ 1000
        Xf[onf, 4] .= Xf[onf, 2] .+ 1000
        idx = findall(onf)
        smp = POR.mcd_sample(nothing, Xf, nothing)
        for test in (PivotShareTest(), DeviationRankTest())
            ce = MinimumCovarianceDeterminant(; exact_fit = KeepExactFit(),
                                              exact_fit_test = test, rw = nothing)
            r = POR.exact_fit_result(KeepExactFit(), ce, smp, idx, 1.0, 0.5, nothing,
                                     nothing)
            @test size(r.hyperplane.normal, 2) == 2
            @test r.mu ≈ vec(mean(Xf[idx, :]; dims = 1)) rtol = 1e-15
            @test all(isfinite, r.d2[idx])
            @test maximum(abs, Xf[idx, :] * r.hyperplane.normal .- r.hyperplane.offset') <
                  1e-10
        end
        # With a fixed centre, the origin is the centre.
        o, m, S, D = POR.mcd_fit_frame(Xf, idx, fill(1500.0, 4))
        @test o == fill(1500.0, 4)
        @test iszero(m)
        @test S ≈ D' * D / length(idx)
    end
    @testset "The intensity of a fit gives its factor and its shrinkage" begin
        # With no shrinkage, the scatter of the fit is `c` times the scatter of the search.
        @test POR.mcd_fit_scale(nothing, 1.5, nothing) === (1.5, 1.5)
        # With a shrinkage, the blend holds the factor, with the target in the units of the data.
        T = Diagonal([2.0, 3.0])
        f, reg = POR.mcd_fit_scale(0.25, 1.5, T)
        @test f === 1.0
        @test (reg.rho, reg.c, reg.target) === (0.25, 1.5, T)
    end
    @testset "Outliers of any size" begin
        # A bad tick can be many orders of magnitude larger than a return.
        X = r_parity_sample(5, 300, 4, 0)
        S = cov(X[16:end, :])
        for m in (1e4, 1e8, 1e12)
            Y = copy(X)
            Y[1:15, :] .= m .+ randn(StableRNG(1), 15, 4)
            Y[1, 1] = -3 * m
            for ce in (MinimumCovarianceDeterminant(),
                       MinimumCovarianceDeterminant(; alg = FastMCD(; seed = 1, n_starts = 50)),
                       TylerCovariance())
                @test relerr(cov(ce, Y), S) < 0.2
            end
            # The subset of one variable does not depend on the size of an outlier.
            y = Y[:, 1:1]
            h = POR.mcd_subset_size(nothing, 0.5, 300, 1)
            sy = sort(vec(y))
            best = minimum(var(sy[k:(k + h - 1)]) for k in 1:(300 - h + 1))
            @test cov(MinimumCovarianceDeterminant(; rw = nothing, ssc = nothing), y)[1] ≈
                  best * POR.mcd_consistency(1, h / 300)
        end
    end
    @testset "Tyler" begin
        X, = robust_test_sample(StableRNG(5), 300, 4)
        X .+= [0.1 -0.2 0.3 0.0]
        mu, V = POR.tyler_fixed_point(X, nothing, nothing, nothing, 1000)
        D = X .- mu'
        d2 = POR.squared_distances(X, mu, V)
        Vfp = 4 * (D' * (D ./ d2)) / 300
        @test isapprox(Vfp, V; rtol = 1e-6)
        @test norm(vec(sum(D ./ sqrt.(d2); dims = 1))) < 1e-5
        # Integer weights are the rows repeated by their weights.
        Y = X[1:60, :]
        k = rand(StableRNG(2), 1:3, 60)
        Yr = reduce(vcat, [repeat(Y[i:i, :], k[i]) for i in 1:60])
        @test cov(TylerCovariance(; w = fweights(k)), Y) ≈ cov(TylerCovariance(), Yr)
        # Unit weights hold no vector of values, and they are the unweighted fit.
        @test cov(TylerCovariance(; w = uweights(60)), Y) ≈ cov(TylerCovariance(), Y)
        # A fixed centre, a variance estimator, and an observation at the centre.
        m0 = vec(median(X; dims = 1))
        @test StatsAPI.fit(TylerCovariance(; me = MedianExpectedReturns()), X).mu == m0
        @test StatsAPI.fit(TylerCovariance(), X; mean = m0').mu == m0
        tv = cov(TylerCovariance(; ve = SimpleVariance()), X)
        @test sqrt.(diag(tv)) ≈ vec(std(X; dims = 1))
        # An estimator of another package has no `std`, so the library reads its diagonal.
        @test cov(TylerCovariance(; ve = StatsBase.SimpleCovariance(; corrected = true)),
                  X) ≈ tv
        Xc = vcat(X, reshape(StatsAPI.fit(TylerCovariance(), X).mu, 1, :))
        @test all(isfinite, cov(TylerCovariance(), Xc))
        Xm = vcat(X, repeat(reshape(m0, 1, :), 3))
        rm = StatsAPI.fit(TylerCovariance(; me = MedianExpectedReturns()), Xm)
        # An observation at the centre leaves the fixed point, so its weight is zero.
        @test findall(iszero, rm.w) == 301:303
        @test all(isfinite, rm.w)
        # The shape is exactly symmetric, as `cholesky` needs it.
        @test issymmetric(cov(TylerCovariance(), X))
        @test isposdef(cov(TylerCovariance(; ve = SimpleVariance()), X))
        # A denoiser reads the count of the weights.
        ew = eweights(1:300, 0.05)
        count_of = POR.effective_observation_count
        @test count_of(TylerCovariance(), X) == 300
        @test count_of(TylerCovariance(; w = ew), X) ≈ sum(ew)^2 / sum(abs2, ew)
        @test count_of(RobustExpectedReturns(; ce = TylerCovariance(; w = ew)), X) ≈
              sum(ew)^2 / sum(abs2, ew)
        for ce in (MinimumCovarianceDeterminant(; me = MedianExpectedReturns(; w = ew)),
                   TylerCovariance(; me = MedianExpectedReturns(; w = ew)))
            @test count_of(RobustExpectedReturns(; ce = ce), X) ≈ sum(ew)^2 / sum(abs2, ew)
            @test count_of(ce, X) == 300
        end
        @test POR.observation_median([3.0, 1.0, 2.0], nothing) == 2.0
        # Half of the rows on a line through the centre: the shape does not exist, and the
        # iteration warns.
        Yb = vcat(hcat(randn(StableRNG(1), 10), zeros(10)), randn(StableRNG(2), 10, 2))
        @test_logs (:warn, r"did not converge") POR.tyler_fixed_point(Yb, nothing, zeros(2),
                                                                      nothing, 1000)
    end
    @testset "The joint Tyler fit is scale equivariant (#2652)" begin
        # The fit of `c X` is the fit of `X` with the location times `c` and the covariance
        # times `c^2`, and it raises when the fit of `X` raises. A power of two scales every
        # step of the iteration exactly, so the two fits agree bit for bit. On these short
        # windows the location moves slowly, and a stop test in the units of the data stopped
        # the two fits at other iterates, or let one of them reach an observation.
        c = 2.0^-6
        function fit_or_nothing(X)
            return try
                res = StatsAPI.fit(TylerCovariance(), X)
                (res.mu, res.sigma)
            catch err
                err isa SingularFitError || rethrow()
                nothing
            end
        end
        for (n, p) in ((5, 3), (9, 7), (12, 10)), seed in 1:8
            X = randn(StableRNG(seed), n, p)
            a = fit_or_nothing(X)
            b = fit_or_nothing(c .* X)
            @test isnothing(a) == isnothing(b)
            if !isnothing(a) && !isnothing(b)
                @test b[1] == c .* a[1]
                @test b[2] == c^2 .* a[2]
            end
        end
        # With observation weights, the scale of the test is the scale of the observations
        # that carry the weight. The fit stays scale equivariant.
        w = eweights(1:40, 0.3)
        X = randn(StableRNG(4), 40, 10)
        w60 = eweights(1:60, 0.1)
        X60 = randn(StableRNG(4), 60, 5)
        for (ce, Y) in ((TylerCovariance(; w = w60), X60),
                        (TylerCovariance(; w, shr = TylerShrinkage()), X))
            a = StatsAPI.fit(ce, Y)
            b = StatsAPI.fit(ce, c .* Y)
            @test b.mu == c .* a.mu
            @test b.sigma == c^2 .* a.sigma
        end
        # A shrunk fit reads data whitened by the weighted scales, so the scale of its test is near
        # one, and the fit keeps the intensity of the test in the units of the data. A scale of
        # all the observations, larger under these weights, loosened the test, and the joint fit
        # converged at the intensity 0.605. Up to #2632 the rule returned 0.6946, a fit on the
        # observation of the largest weight that the others do not hold in balance in the
        # metric of its shape. The rule now climbs above it, to a fit on no observation.
        res = StatsAPI.fit(TylerCovariance(; w, shr = TylerShrinkage()), X)
        @test isapprox(res.intensity, 0.7640459626373058; rtol = 1e-9)
        @test minimum(res.d2) > sqrt(eps()) * median(res.d2)
    end
    @testset "The step of the location reads the factor of the shape (#2653)" begin
        # With an observation at the centre, the step of the location reads the length of a
        # vector in the metric of the shape. On these windows the shape has a condition number
        # near `1/eps`: `scatter_cholesky` accepts it, and an LU factorisation of it finds a
        # zero pivot. The step reads the accepted Cholesky factor, so the fit raises no
        # `SingularException`: it fits, or it raises the named error. These weights give the
        # largest one too large a share for the joint fit with no shrinkage, so the estimator
        # refuses them before the fit, and the fixed point is called directly.
        for seed in (12, 36)
            X = 0.01 .* randn(StableRNG(seed), 12, 10)
            w = eweights(1:12, 0.1)
            @test_throws DomainError cov(TylerCovariance(; w), X)
            out = try
                POR.tyler_fixed_point(X, w, nothing, nothing, 1000)
            catch e
                e
            end
            @test out isa SingularFitError || isposdef(Symmetric(out[2]))
        end
        # The step equals the step that solves with the shape.
        X = randn(StableRNG(1), 20, 3)
        V = [2.0 0.3 0.1; 0.3 1.0 0.2; 0.1 0.2 0.5]
        mu = vec(median(X; dims = 1))
        d2 = POR.squared_distances(X, mu, V)
        pos = trues(20)
        pos[3] = false
        C = POR.scatter_cholesky(V, 20)
        wt = ones(20)
        step = POR.spatial_median_step(X, mu, C, d2, wt, pos)
        a = ifelse.(pos, wt ./ sqrt.(d2), 0.0)
        R = vec(transpose(X .- transpose(mu)) * a)
        r = sqrt(dot(R, V \ R))
        mt = vec(transpose(X) * a) / sum(a)
        @test step ≈ max(0, 1 - 1 / r) * mt + min(1, 1 / r) * mu
    end
    @testset "Element type, orientation and composition" begin
        X, = robust_test_sample(StableRNG(8), 200, 3)
        X32 = Float32.(X)
        for ce in (MinimumCovarianceDeterminant(), TylerCovariance(),
                   MinimumCovarianceDeterminant(; me = SimpleExpectedReturns()))
            @test eltype(cov(ce, X32)) == Float32
            @test cov(ce, Matrix(X'); dims = 2) ≈ cov(ce, X)
        end
        @test eltype(StatsAPI.fit(TylerCovariance(), X32).w) == Float32
        @test size(mean(RobustExpectedReturns(), X; dims = 1)) == (1, 3)
        @test size(mean(RobustExpectedReturns(), Matrix(X'); dims = 2)) == (3, 1)
        pr = prior(EmpiricalPrior(; me = RobustExpectedReturns(),
                                  ce = MinimumCovarianceDeterminant()), X)
        @test pr.mu ≈ vec(mean(RobustExpectedReturns(), X))
        @test pr.sigma ≈ cov(MinimumCovarianceDeterminant(), X)
        for ce in (MinimumCovarianceDeterminant(), TylerCovariance())
            on = partial_fit!(POR.update_online_estimator(Online(ce)), X[1:120, :])
            on = partial_fit!(on, X[121:end, :])
            @test cov(on) ≈ cov(ce, X)
            @test !POR.supports_partial_fit(ce)
        end
        # The weights of a factory call reach `me` of MCD and `w` of Tyler.
        @test POR.show_fields(MinimumCovarianceDeterminant()) ==
              (:me, :alg, :exact_fit, :exact_fit_test, :max_iters, :alpha, :shr, :ssc, :rw,
               :q)
        @test POR.show_fields(TylerCovariance()) ==
              (:me, :ve, :shr, :share_test, :max_iters, :w, :q)
        w = eweights(1:200, 0.05)
        @test POR.factory(MinimumCovarianceDeterminant(; me = MedianExpectedReturns()),
                          w).me.w === w
        @test POR.factory(TylerCovariance(), w).w === w
        @test POR.factory(RobustExpectedReturns(; ce = TylerCovariance()), w).ce.w === w
        v = POR.port_opt_view(TylerCovariance(; me = MedianExpectedReturns()), 1:2)
        @test v isa TylerCovariance
        # A robust fit needs data in general position, and an estimator that holds one
        # answers for it through its fields (#2655). A plain or a gap-aware estimator does
        # not.
        for ce in (MinimumCovarianceDeterminant(), TylerCovariance(), SCovariance(),
                   MMCovariance(),
                   PortfolioOptimisersCovariance(; ce = MinimumCovarianceDeterminant()),
                   POR.CorrelationCovariance(; ce = SCovariance()),
                   Covariance(; me = RobustExpectedReturns()), RobustExpectedReturns())
            @test POR.needs_general_position(ce)
        end
        for ce in (Covariance(), ExpWeightedCovariance(), SpearmanCovariance(),
                   PortfolioOptimisersCovariance(), StatsBase.SimpleCovariance(),
                   SimpleExpectedReturns(), nothing)
            @test !POR.needs_general_position(ce)
        end
    end
    @testset "A fit at the mean keyword reads no limit of its me (#2706)" begin
        # The `mean` keyword wins over `me`, so the row message of a fit at a centre of the
        # caller skips `me`. The limit of `me` here is the small-sample correction of its MCD.
        X = [sin(1.3i + 0.7j + 0.37i * j) / 100 + 0.001i * (j == 1) for i in 1:4, j in 1:3]
        rmcd = RobustExpectedReturns(; ce = MinimumCovarianceDeterminant())
        asy = BisquareRho(; rhs = AsymptoticRightSide())
        inner = MinimumCovarianceDeterminant(; me = rmcd, ssc = nothing)
        for ce in
            (inner, TylerCovariance(; me = rmcd), SCovariance(; me = rmcd, rho = asy),
             MMCovariance(; s = SCovariance(; me = rmcd, rho = asy)))
            @test occursin("small-sample correction", POR.fit_rows_message(ce, X))
            @test isnothing(POR.fixed_centre_rows_message(ce, X, nothing, nothing, true))
            @test isposdef(cov(ce, X; mean = zeros(3)))
        end
        # A `Covariance` and the start of an S estimate with a fixed centre fit their estimator
        # at that centre.
        for ce in (Covariance(; me = MedianExpectedReturns(), ce = inner),
                   SCovariance(; me = SimpleExpectedReturns(), rho = asy,
                               alg = RobustStartS(; ce = inner)))
            @test isnothing(POR.fit_rows_message(ce, X))
            @test isposdef(cov(ce, X))
            @test all(isfinite, prior(EmpiricalPrior(; ce = ce), X).sigma)
        end
    end
    @testset "A fit raises the row cause that a prior names (#2705)" begin
        # A fit reads the limits of its rows before it takes the centre of `me`, in the order
        # of `fit_rows_message`. The Tyler fit raised the limit of `me` first.
        robust_grid_sample(n, p) = [sin(1.3i + 0.7j + 0.37i * j) / 100 + 0.001i * (j == 1)
                                    for i in 1:n, j in 1:p]
        X = robust_grid_sample(3, 3)
        pen = TylerShrinkage(; form = PenalisedShrinkage(), intensity = 0.3)
        ce = TylerCovariance(;
                             me = RobustExpectedReturns(;
                                                        ce = MinimumCovarianceDeterminant()),
                             shr = pen)
        msg = POR.fit_rows_message(ce, X)
        @test startswith(msg, "`PenalisedShrinkage` needs an intensity above")
        @test_throws msg cov(ce, X)
        # Over a grid, the fit raises the row cause of the prior, or no `DomainError`. A
        # `SingularFitError` of `me` came before the small-sample limit of an MCD, alone or as
        # the start of an S estimate, at 8 observations of 6 assets.
        asy = BisquareRho(; rhs = AsymptoticRightSide())
        for p in (3, 6), n in (p - 1):(p + 2)
            Y = robust_grid_sample(n, p)
            for me in (nothing, SimpleExpectedReturns(), MedianExpectedReturns(),
                       RobustExpectedReturns(; ce = MinimumCovarianceDeterminant()),
                       RobustExpectedReturns(; ce = SCovariance()),
                       RobustExpectedReturns(; ce = TylerCovariance()))
                for ce in
                    (MinimumCovarianceDeterminant(; me = me), TylerCovariance(; me = me),
                     TylerCovariance(; me = me, shr = pen),
                     SCovariance(; me = me, rho = asy),
                     SCovariance(; me = me, rho = asy,
                                 alg = RobustStartS(; ce = MinimumCovarianceDeterminant())))
                    msg = POR.fit_rows_message(ce, Y)
                    err = try
                        cov(ce, Y)
                        nothing
                    catch e
                        e
                    end
                    if isnothing(msg)
                        @test !isa(err, DomainError)
                    else
                        @test isa(err, DomainError) && err.msg == msg
                    end
                end
            end
        end
    end
    @testset "Refusals" begin
        rng = StableRNG(3)
        @test_throws DomainError cov(MinimumCovarianceDeterminant(), randn(rng, 6, 8))
        @test_throws DomainError cov(TylerCovariance(), randn(rng, 8, 8))
        w = fweights(vcat(ones(8), zeros(20)))
        @test_throws DomainError cov(TylerCovariance(; w = w), randn(rng, 28, 8))
        @test_throws DimensionMismatch cov(TylerCovariance(; w = w), randn(rng, 30, 8))
        # The fitted small-sample factor has no positive value for a very small sample.
        Xs = randn(rng, 10, 5)
        @test_throws "ssc = nothing" cov(MinimumCovarianceDeterminant(), Xs)
        @test isposdef(cov(MinimumCovarianceDeterminant(; ssc = nothing), Xs))
        @test_throws DomainError MinimumCovarianceDeterminant(; alpha = 0.4)
        @test_throws DomainError MinimumCovarianceDeterminant(; q = 1.0)
        @test_throws DomainError MinimumCovarianceDeterminantReweighting(; q = 0.0)
        @test_throws DomainError TylerCovariance(; q = 1.5)
        @test_throws DomainError FastMCD(; n_starts = 0)
        @test_throws DomainError FastMCD(; n_starts = 5, n_best = 10)
        @test_throws DimensionMismatch RobustCovarianceResult(; mu = [0.0],
                                                              sigma = ones(2, 2),
                                                              d2 = [1.0], w = [1.0],
                                                              outliers = BitVector([0]))
        @test_throws DimensionMismatch RobustCovarianceResult(; mu = [0.0],
                                                              sigma = ones(1, 1),
                                                              d2 = [1.0, 2.0], w = [1.0],
                                                              outliers = BitVector([0]))
    end
end
