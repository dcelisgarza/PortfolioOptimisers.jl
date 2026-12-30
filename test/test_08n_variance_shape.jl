#=
Each `var` and `std` of the library has the shape of `Statistics.var(X; dims)` (#3167).

`ExpWeightedVariance` and `RegimeAdjustedExpWeightedVariance` returned a vector for both values of
`dims`, and so did the read of a folded `SimpleVariance` and of a folded covariance estimator. A
broadcast reads a vector as a column, so `X ./ std(ve, X)` threw, or divided by the wrong asset on
a sample with as many observations as assets.

The census of the shapes walks each variance estimator and each covariance estimator of the
library. The readers are compared on a square sample too, where a wrong axis gives no error. The
estimator of a user can still give a vector, so each reader takes that form as well.
=#
using Test, PortfolioOptimisers, Statistics, StatsBase, StableRNGs, LinearAlgebra

const VSH = PortfolioOptimisers

# `moment_families` gives each concrete variance and covariance estimator of the library.
include(joinpath(@__DIR__, "moment_family_setup.jl"))

# The estimator of a user that returns a vector for each verb, with a fold of its own.
struct VectorVariance{T} <: VSH.AbstractVarianceEstimator
    ve::T
end
function Statistics.var(ve::VectorVariance, X::VSH.MatNum; dims::Int = 1, kwargs...)
    return vec(var(ve.ve, X; dims = dims, kwargs...))
end
function Statistics.std(ve::VectorVariance, X::VSH.MatNum; dims::Int = 1, kwargs...)
    return vec(std(ve.ve, X; dims = dims, kwargs...))
end
function Statistics.var(ve::VectorVariance)
    return vec(var(ve.ve))
end
function PortfolioOptimisers.supports_partial_fit(ve::VectorVariance)
    return VSH.supports_partial_fit(ve.ve)
end
function PortfolioOptimisers.partial_fit!(ve::VectorVariance, X::VSH.MatNum; kwargs...)
    return VectorVariance(partial_fit!(ve.ve, X; kwargs...))
end

# The estimator of a user whose `var(ve)` returns the vector of its own state, which the next fold
# writes into.
struct StateVariance <: VSH.AbstractVarianceEstimator
    v::Vector{Float64}
    n::Base.RefValue{Int}
end
Statistics.var(ve::StateVariance) = ve.v
PortfolioOptimisers.supports_partial_fit(::StateVariance) = true
function PortfolioOptimisers.partial_fit!(ve::StateVariance, X::VSH.MatNum; kwargs...)
    for x in eachrow(X)
        ve.n[] += 1
        ve.v .+= (abs2.(x) .- ve.v) ./ ve.n[]
    end
    return ve
end

function variance_shape_sample(T, N)
    rng = StableRNG(3167)
    return 0.0005 .* (1:N)' .+ 0.008 .* randn(rng, T) .+
           0.01 .* (1:N)' .* randn(rng, T, N) ./ N
end
# Every variance estimator of the library. The census fails when a new one is not in the list.
function variance_shape_estimators()
    ew = ExpWeightedVariance(; min_obs = 2)
    ra = RegimeAdjustedExpWeightedVariance(; min_obs = 2, regime_min_obs = 2)
    return (SimpleVariance(), ew, ra, WindowedVariance(; window = 5),
            WindowedVariance(; ve = ew, window = 5),
            WindowedVariance(; ve = ra, window = 5))
end

@testset "Each variance has the shape of `Statistics.var(X; dims)` (#3167)" begin
    X = variance_shape_sample(40, 6)
    Xt = permutedims(X)
    row, col = size(var(X; dims = 1)), size(var(Xt; dims = 2))
    pnl = AssetPanel(; amsk = trues(size(X)), emsk = trues(size(X)))
    listed = variance_shape_estimators()
    @testset "Each estimator of the library is in the list" begin
        library = Set(nameof.(moment_families().ve))
        @test !isempty(library)
        @test Set(nameof(typeof(ve)) for ve in listed) == library
    end
    # The arms that a field selects: a Coverage Policy, observation weights, a seed window.
    _, ew, ra = listed
    w = AnalyticWeights(collect(eweights(1:size(X, 1), 0.1; scale = true)))
    cvg = CoveragePolicy(; min_coverage = 0.2)
    arms = (SimpleVariance(; w = w), SimpleVariance(; cvg = cvg),
            SimpleVariance(; cvg = cvg, w = w), SimpleVariance(; corrected = false),
            ExpWeightedVariance(; min_obs = 1, centring = PreCentred()),
            RegimeAdjustedExpWeightedVariance(; min_obs = 2, hac_lags = 2),
            WindowedVariance(; rule = SeedWindow()),
            WindowedVariance(; ve = ew, rule = SeedWindow()))
    # An `Online` estimator reads the rows of this buffer.
    online = VSH.update_online_estimator(Online(SimpleVariance()))
    buffer = VSH.partial_fit_cache(partial_fit!(online, X))
    folding = Set{Symbol}()
    for ve in (listed..., arms...), f in (var, std)
        @testset "$(nameof(typeof(ve))) $(nameof(f))" begin
            v = f(ve, X)
            @test v isa Matrix
            @test size(v) == row
            @test all(>(0), v)
            vt = f(ve, Xt; dims = 2)
            @test size(vt) == col
            @test isapprox(vt, permutedims(v); rtol = 1e-8)
            @test size(f(ve, X, pnl)) == row
            @test size(f(ve, Xt, pnl; dims = 2)) == col
            # A read with no data has the shape of the batch call, from a buffer or a fold.
            @test isapprox(f(ve, buffer), v; rtol = 1e-8)
            if VSH.supports_partial_fit(ve)
                push!(folding, nameof(typeof(ve)))
                @test isapprox(f(partial_fit!(ve, X)), v; rtol = 1e-8)
            end
        end
    end
    @test folding == Set(nameof(typeof(ve)) for ve in listed)
    # The state that a caller holds reads the same row, and so does the read before the warm-up.
    for ve in (SimpleVariance(), SimpleVariance(; cvg = cvg), ew, ra)
        folded = partial_fit!(ve, X)
        for f in (var, std)
            @test size(f(ve, folded.cache)) == row
            @test f(ve, folded.cache) == f(folded)
        end
        @test size(VSH.warmup_variance(folded)) == row
        @test isapprox(VSH.warmup_variance(folded), var(folded); rtol = 1e-12)
    end
    # A rolling window in an `Online` reads its buffer through the batch verb.
    for ve in
        (WindowedVariance(; ve = ew, window = 5), WindowedVariance(; ve = ra, window = 5))
        buffered = partial_fit!(VSH.update_online_estimator(Online(ve)), X)
        for f in (var, std)
            @test size(f(buffered)) == row
            @test isapprox(f(buffered), f(ve, X); rtol = 1e-10)
        end
    end
    # The shape costs no inference and no element type.
    for f in (var, std)
        @test (@inferred f(ew, X)) isa Matrix{Float64}
        @test (@inferred f(ew, partial_fit!(ew, X).cache)) isa Matrix{Float64}
        @test (@inferred f(partial_fit!(SimpleVariance(), X))) isa Matrix{Float64}
        @test eltype(f(ew, Float32.(X))) === Float32
    end
    for dims in (1, 2)
        @test (@inferred VSH.asset_axis_moment(diag(cov(X)), dims)) isa Matrix{Float64}
    end
    # The expression of the issue divides each asset by its own deviation.
    for ve in (ew, ra), Y in (X, variance_shape_sample(6, 6))
        @test Y ./ std(ve, Y) == Y ./ transpose(vec(std(ve, Y)))
        @test permutedims(Y) ./ std(ve, permutedims(Y); dims = 2) ≈
              permutedims(Y ./ std(ve, Y))
    end
end

@testset "`var` and `std` of a covariance estimator with no data are a row (#3167)" begin
    X = variance_shape_sample(120, 4)
    # Implied volatilities do not come with a matrix of returns, so that one is not in the walk.
    leaves = filter(S -> nameof(S) !== :ImpliedVolatility, moment_families().ce)
    @test length(leaves) > 10
    @testset "$(nameof(S))" for S in leaves
        ce = default_instance(S)
        folded = partial_fit!(VSH.update_online_estimator(Online(ce)), X)
        for f in (var, std)
            @test size(f(folded)) == size(f(ce, X)) == (1, 4)
            @test isapprox(f(folded), f(ce, X); rtol = 1e-8, nans = true)
        end
    end
    for ce in (Covariance(), GeneralCovariance(), ExpWeightedCovariance(; min_obs = 2),
               WindowedCovariance(; rule = SeedWindow()), PortfolioOptimisersCovariance())
        folded = partial_fit!(ce, X)
        @test size(var(folded)) == size(std(folded)) == (1, 4)
        @test isapprox(vec(var(folded)), diag(cov(folded)); rtol = 1e-10)
        @test std(folded) == sqrt.(var(folded))
        @test VSH.warmup_variance(folded) == var(folded)
    end
end

@testset "Each reader of a variance pairs it with its own asset (#3167)" begin
    tall, square = variance_shape_sample(120, 4), variance_shape_sample(6, 6)
    ew = ExpWeightedVariance(; min_obs = 2)
    ra = RegimeAdjustedExpWeightedVariance(; min_obs = 2, regime_min_obs = 2)
    @testset "The slots of a covariance" begin
        slots = (ve -> GerberCovariance(; ve = ve, pdm = nothing),
                 ve -> GerberIQCovariance(; ve = ve, pdm = nothing),
                 ve -> SmythBrobyCovariance(; ve = ve, pdm = nothing),
                 ve -> SpearmanCovariance(; ve = ve))
        for X in (tall, square), ve in (ew, ra), mk in slots
            C = cov(mk(ve), X)
            @test isapprox(diag(C), vec(var(ve, X)); rtol = 1e-10)
            @test isequal(C, cov(mk(VectorVariance(ve)), X))
            @test isapprox(cov(mk(ve), permutedims(X); dims = 2), C; rtol = 1e-10)
        end
    end
    @testset "The mean of a variance" begin
        for X in (tall, square), ve in (ew, ra)
            @test mean(VarianceExpectedReturns(; ce = ve), X) == var(ve, X)
            @test mean(StandardDeviationExpectedReturns(; ce = ve), X) == std(ve, X)
            @test mean(VarianceExpectedReturns(; ce = ve), permutedims(X); dims = 2) ==
                  var(ve, permutedims(X); dims = 2)
        end
        # The estimator of a user gives a vector, and its mean is still a row or a column.
        user = VectorVariance(SimpleVariance())
        for X in (tall, square),
            (E, f) in
            ((VarianceExpectedReturns, var), (StandardDeviationExpectedReturns, std))

            Xt = permutedims(X)
            @test f(user, X) isa Vector
            m, mt = mean(E(; ce = user), X), mean(E(; ce = user), Xt; dims = 2)
            @test size(m) == (1, size(X, 2))
            @test size(mt) == (size(X, 2), 1)
            @test isapprox(m, f(X; dims = 1); rtol = 1e-10)
            @test isapprox(mt, f(Xt; dims = 2); rtol = 1e-10)
        end
    end
    @testset "The realised volatility of each window" begin
        # Before #3167 the vectors stacked into one column, and the regression threw.
        T, N = size(tall)
        iv = 0.2 .+ 0.1 .* abs.(sin.((1:T) .* (1:N)'))
        for ve in (ew, ra), ws in (10, N)
            chunk = div(T, ws)
            rv = VSH.realised_vol(ve, tall, ws)
            @test size(rv) == (chunk, N)
            for c in 1:chunk
                rows = (T - chunk * ws + (c - 1) * ws + 1):(T - chunk * ws + c * ws)
                @test isapprox(rv[c, :], vec(std(ve, tall[rows, :])); rtol = 1e-12)
            end
            @test rv == VSH.realised_vol(VectorVariance(ve), tall, ws)
        end
        for ve in (ew, ra, VectorVariance(ew))
            alg = ImpliedVolatilityRegression(; ve = ve, window = 10)
            C = cov(ImpliedVolatility(; predictor = alg, ppy = 252), tall; iv = iv)
            sd = VSH.predict_realised_vols(alg, iv ./ sqrt(252), tall, nothing)
            @test all(isfinite, C)
            @test isapprox(sqrt.(diag(C)), sd; rtol = 1e-8)
        end
    end
    @testset "The fold of a cross-sectional prior" begin
        # Each row after the seed reads `var` of the fold with no data. `permutedims` of a row
        # would stack the assets on the observations.
        for X in (tall, square),
            ve in (ew, ra, SimpleVariance(), Covariance(), VectorVariance(ew))

            seen = trues(size(X))
            V, P, folded = VSH.cross_sectional_fold_variance(Covariance(), ve, X, seen,
                                                             seen, 3)
            @test size(V) == size(P) == size(X)
            @test isapprox(V, VSH.variance_series(ve, X); rtol = 1e-8, nans = true)
            # The variances of the correlation read a row of the state before its warm-up mask.
            _, Pb = VSH.cross_sectional_variance_history(Covariance(), ve, X, seen, seen)
            @test isapprox(P, Pb; rtol = 1e-8, nans = true)
            v0 = VSH.cross_sectional_previous_variance(folded)
            @test v0 isa Vector
            @test v0 == V[end, :]
            # The first row of the next block reads the variance of its own asset.
            IV = VSH.cross_sectional_lagged_inverse(V, seen, v0)
            @test IV[1, :] == inv.(v0)
        end
        # A row of the series does not share its memory with the state of the estimator.
        for X in (tall, square)
            seen = trues(size(X))
            ve = StateVariance(zeros(size(X, 2)), Ref(0))
            V, P, folded = VSH.cross_sectional_fold_variance(nothing, ve, X, seen, seen, 0)
            @test isnothing(P)
            @test isapprox(V, cumsum(abs2.(X); dims = 1) ./ (1:size(X, 1)); rtol = 1e-12)
            @test allunique(eachrow(V))
            v0 = VSH.cross_sectional_previous_variance(folded)
            partial_fit!(folded, X[1:1, :])
            @test v0 == V[end, :]
        end
    end
end
