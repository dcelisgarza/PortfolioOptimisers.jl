#=
A mean that is a vector is subtracted by asset (#3117), and each mean of the library has the shape
of `Statistics.mean(X; dims)` (#3163).

The estimator of a user and the `mean` keyword of a caller can give a vector. A broadcast reads a
vector as a column. A moment estimator with such a `me` then threw a `DimensionMismatch`, and on a
sample with as many observations as assets it subtracted the mean of one asset from one
observation of every asset, with no error. `ExpWeightedExpectedReturns` and
`EquilibriumExpectedReturns` returned such a vector until #3163, and the census of the shapes
below walks each expected returns estimator of the library.

Each test compares the slot against `CustomValueExpectedReturns` with the same values, which
returns a row or a column. A square sample is the case that gave a wrong number.
=#
using Test, PortfolioOptimisers, Statistics, StatsBase, StableRNGs, LinearAlgebra
using CovarianceEstimation: LinearShrinkage, DiagonalUnequalVariance

const VMC = PortfolioOptimisers

# `moment_families` gives each concrete expected returns estimator of the library.
include(joinpath(@__DIR__, "moment_family_setup.jl"))

# The estimator of a user that returns a vector. It is worth the count of the estimator it holds.
struct VectorMeanCentre{T} <: VMC.AbstractExpectedReturnsEstimator
    me::T
end
function Statistics.mean(me::VectorMeanCentre, X::VMC.MatNum; dims::Int = 1, kwargs...)
    return vec(mean(me.me, X; dims = dims, kwargs...))
end
function VMC.effective_observation_count(me::VectorMeanCentre, X::VMC.MatNum; kwargs...)
    return VMC.effective_observation_count(me.me, X; kwargs...)
end

function vector_mean_sample(T, N)
    rng = StableRNG(3117)
    return 0.0005 .* (1:N)' .+ 0.008 .* randn(rng, T) .+ 0.01 .* randn(rng, T, N)
end
# A shrinkage whose covariance has an inverse on a square sample too.
function vector_mean_shrunk(alg; me = SimpleExpectedReturns())
    return ShrunkExpectedReturns(; me = me, shr = alg,
                                 ce = LinearShrinkage(DiagonalUnequalVariance(), 0.5))
end
# Every expected returns estimator of the library. The ones that need more observations than
# assets are in the second list. The census of the shapes fails when a new estimator is in
# neither list.
function vector_mean_estimators()
    return (SimpleExpectedReturns(), CustomValueExpectedReturns(; val = 0.001),
            MedianExpectedReturns(), PriceLevelExpectedReturns(),
            ExcessExpectedReturns(; rf = 0.0002),
            ExcessExpectedReturns(; me = ExpWeightedExpectedReturns(; min_obs = 1),
                                  rf = 0.0002), StandardDeviationExpectedReturns(),
            VarianceExpectedReturns(),
            StandardDeviationExpectedReturns(; ce = ExpWeightedVariance(; min_obs = 1)),
            VarianceExpectedReturns(; ce = ExpWeightedVariance(; min_obs = 1)),
            vector_mean_shrunk(JamesStein()), vector_mean_shrunk(BayesStein()),
            PriorExpectedReturns(), EquilibriumExpectedReturns(),
            ExpWeightedExpectedReturns(; min_obs = 1),
            WindowedExpectedReturns(; window = 5),
            WindowedExpectedReturns(; me = ExpWeightedExpectedReturns(; min_obs = 1),
                                    window = 5), VectorMeanCentre(SimpleExpectedReturns()))
end
function vector_mean_tall_estimators()
    return (vector_mean_shrunk(BodnarOkhrinParolya()), RobustExpectedReturns())
end
# Every estimator that subtracts the result of a `me`, with the verb that reads it. The repair of a
# matrix that is not positive definite is off, so each result is the statistic alone.
function vector_mean_slots()
    mp = MatrixProcessing(; pdm = nothing)
    sk(e, X; kwargs...) = first(coskewness(e, X; kwargs...))
    return ((me -> Covariance(; me = me), cov),
            (me -> Covariance(; me = me, deviation = DownsideDeviation()), cov),
            (me -> SimpleVariance(; me = me), var),
            (me -> Coskewness(; me = me, mp = mp), sk),
            (me -> Coskewness(; me = me, mp = mp, deviation = DownsideDeviation()), sk),
            (me -> Cokurtosis(; me = me, mp = mp), cokurtosis),
            (me -> Cokurtosis(; me = me, mp = mp, deviation = DownsideDeviation()),
             cokurtosis), (me -> GerberCovariance(; me = me, pdm = nothing), cov),
            (me -> GerberCovariance(; ve = SimpleVariance(; me = me), pdm = nothing), cov),
            (me -> GerberIQCovariance(; me = me, pdm = nothing), cov),
            (me -> SmythBrobyCovariance(; me = me, pdm = nothing), cov))
end

@testset "Each mean has the shape of `Statistics.mean(X; dims)` (#3163)" begin
    X = vector_mean_sample(40, 6)
    Xt = permutedims(X)
    row, col = size(mean(X; dims = 1)), size(mean(Xt; dims = 2))
    pnl = AssetPanel(; amsk = trues(size(X)), emsk = trues(size(X)))
    listed = filter(me -> !isa(me, VectorMeanCentre),
                    (vector_mean_estimators()..., vector_mean_tall_estimators()...))
    @testset "Each estimator of the library is in a list" begin
        library = Set(nameof.(moment_families().er))
        @test !isempty(library)
        @test Set(nameof(typeof(me)) for me in listed) == library
    end
    # The arms that a field selects: a Coverage Policy, observation weights, a seed window.
    ew = ExpWeightedExpectedReturns(; min_obs = 1)
    w = AnalyticWeights(collect(eweights(1:size(X, 1), 0.1; scale = true)))
    cvg = CoveragePolicy(; min_coverage = 0.2)
    arms = (SimpleExpectedReturns(; w = w), SimpleExpectedReturns(; cvg = cvg),
            SimpleExpectedReturns(; cvg = cvg, w = w), MedianExpectedReturns(; w = w),
            EquilibriumExpectedReturns(; w = fill(0.2, 6), l = 2.5),
            PriceLevelExpectedReturns(; stat = ExponentialMovingAverage()),
            WindowedExpectedReturns(; me = ew, rule = SeedWindow()))
    # An `Online` estimator reads the rows of this buffer.
    online = VMC.update_online_estimator(Online(SimpleExpectedReturns()))
    buffer = VMC.partial_fit_cache(partial_fit!(online, X))
    folding = Set{Symbol}()
    for me in (listed..., arms...)
        @testset "$(nameof(typeof(me)))" begin
            mu = mean(me, X)
            @test mu isa Matrix
            @test size(mu) == row
            @test size(mean(me, Xt; dims = 2)) == col
            @test isapprox(mean(me, Xt; dims = 2), permutedims(mu); rtol = 1e-8)
            @test size(mean(me, X, pnl)) == row
            @test size(mean(me, Xt, pnl; dims = 2)) == col
            # A mean with no data has the shape of `mean(me, X)`, from a buffer or a fold.
            @test isapprox(mean(me, buffer), mu; rtol = 1e-8)
            if VMC.supports_partial_fit(me)
                push!(folding, nameof(typeof(me)))
                @test isapprox(mean(partial_fit!(me, X)), mu; rtol = 1e-8)
            end
        end
    end
    @test issubset((:SimpleExpectedReturns, :ExpWeightedExpectedReturns,
                    :PriceLevelExpectedReturns, :WindowedExpectedReturns), folding)
    # The state that a caller holds reads the same row.
    for me in (SimpleExpectedReturns(), SimpleExpectedReturns(; cvg = cvg), ew)
        state = partial_fit!(me, X).cache
        @test size(@inferred mean(me, state)) == row
        @test mean(me, state) == mean(partial_fit!(me, X))
    end
    # The helper of the Black-Litterman priors keeps its vector.
    @test VMC.equilibrium_mu(1, cov(X), nothing) isa Vector
    @test (@inferred mean(ew, X)) isa Matrix{Float64}
    @test eltype(mean(ew, Float32.(X))) === Float32
end

@testset "A mean that is a vector is subtracted by asset (#3117)" begin
    tall, square = vector_mean_sample(40, 6), vector_mean_sample(6, 6)
    @testset "The shape" begin
        v = [1.0, 2.0, 3.0]
        @test VMC.asset_axis_moment(v, 1) == [1.0 2.0 3.0]
        @test VMC.asset_axis_moment(v, 2) == reshape(v, 3, 1)
        row = [1.0 2.0 3.0]
        @test VMC.asset_axis_moment(row, 1) === row
        @test VMC.asset_axis_moment(0.5, 1) === 0.5
        @test isnothing(VMC.asset_axis_moment(nothing, 1))
        me = ExpWeightedExpectedReturns(; min_obs = 1)
        for X in (tall, square)
            Xt = permutedims(X)
            mu = vec(mean(me, X))
            for m in (me, VectorMeanCentre(me))
                @test (@inferred VMC.weighted_centre(X, m, nothing)) == transpose(mu)
                @test (@inferred VMC.weighted_centre(Xt, m, nothing; dims = 2)) ==
                      reshape(mu, :, 1)
                @test VMC.demean_returns(X, m) == X .- transpose(mu)
                @test VMC.demean_returns(Xt, m; dims = 2) == Xt .- mu
            end
        end
    end
    @testset "Each `me` in each slot" begin
        for X in (tall, square)
            Xt = permutedims(X)
            mes = vector_mean_estimators()
            if X === tall
                mes = (mes..., vector_mean_tall_estimators()...)
            end
            for me in mes
                ref = CustomValueExpectedReturns(; val = vec(mean(me, X)))
                for (slot, f) in vector_mean_slots()
                    @test isapprox(f(slot(me), X), f(slot(ref), X); rtol = 1e-8)
                    @test isapprox(f(slot(me), Xt; dims = 2), f(slot(ref), Xt; dims = 2);
                                   rtol = 1e-8)
                end
            end
        end
    end
    @testset "The verbs that share the centre" begin
        me = ExpWeightedExpectedReturns(; min_obs = 1)
        for X in (tall, square)
            ref = CustomValueExpectedReturns(; val = vec(mean(me, X)))
            for (slot, f) in
                ((me -> Covariance(; me = me), cor), (me -> SimpleVariance(; me = me), std),
                 (me -> GerberCovariance(; me = me), cor),
                 (me -> GerberIQCovariance(; me = me), cor))
                @test isapprox(f(slot(me), X), f(slot(ref), X); rtol = 1e-8)
            end
            # The location that a forecast evaluation reads.
            @test VMC.forecast_location(Covariance(; me = me), X) == ref.val
        end
    end
    @testset "A `me` that takes the weights of the slot" begin
        for X in (tall, square)
            w = AnalyticWeights(collect(eweights(1:size(X, 1), 0.1; scale = true)))
            me = EquilibriumExpectedReturns()
            ref = CustomValueExpectedReturns(; val = vec(mean(VMC.factory(me, w), X)))
            @test !isapprox(ref.val, vec(mean(me, X)))
            for (slot, f) in ((me -> Covariance(; me = me, w = w), cov),
                              (me -> SimpleVariance(; me = me, w = w), var),
                              (me -> Cokurtosis(; me = me, w = w), cokurtosis))
                @test isapprox(f(slot(me), X), f(slot(ref), X); rtol = 1e-8)
            end
        end
    end
    @testset "A `mean` of the caller that is a vector" begin
        for X in (tall, square)
            Xt = permutedims(X)
            v = 0.001 .* collect(1:size(X, 2))
            row, col = reshape(v, 1, :), reshape(v, :, 1)
            for (e, f) in
                ((Covariance(), cov), (Covariance(; deviation = DownsideDeviation()), cov),
                 (SimpleVariance(), var), (Cokurtosis(), cokurtosis),
                 (GerberCovariance(), cov), (GerberIQCovariance(), cov))
                @test f(e, X; mean = v) == f(e, X; mean = row)
            end
            w = AnalyticWeights(collect(eweights(1:size(X, 1), 0.1; scale = true)))
            # The estimators of another package read the centre through `GeneralCovariance`.
            general = (GeneralCovariance(), GeneralCovariance(; w = w),
                       GeneralCovariance(;
                                         ce = LinearShrinkage(DiagonalUnequalVariance(),
                                                              0.5)))
            for e in general, f in (cov, cor, var)
                @test f(e, X; mean = v) == f(e, X; mean = row)
                @test f(e, Xt; dims = 2, mean = v) == f(e, Xt; dims = 2, mean = col)
                @test f(e, X; mean = nothing) == f(e, X)
            end
            @test !isapprox(cov(GeneralCovariance(), X; mean = v),
                            cov(GeneralCovariance(), X))
            for (e, f) in ((Covariance(), cov), (SimpleVariance(), var))
                @test f(e, Xt; dims = 2, mean = v) == f(e, Xt; dims = 2, mean = col)
            end
        end
    end
    @testset "The sample mean of a shrinkage" begin
        for X in (tall, square),
            alg in (JamesStein(), BayesStein(), BodnarOkhrinParolya(),
                    JamesStein(; target = VolatilityWeighted()),
                    BayesStein(; target = MeanSquaredError()))

            if X === square && alg isa BodnarOkhrinParolya
                continue
            end
            Xt = permutedims(X)
            for me in (SimpleExpectedReturns(), ExpWeightedExpectedReturns(; min_obs = 1))
                a = mean(vector_mean_shrunk(alg; me = VectorMeanCentre(me)), X)
                b = mean(vector_mean_shrunk(alg; me = VectorMeanCentre(me)), Xt; dims = 2)
                @test size(a) == (1, size(X, 2))
                @test size(b) == (size(X, 2), 1)
                @test isapprox(vec(a), vec(b); rtol = 1e-8)
                @test a == mean(vector_mean_shrunk(alg; me = me), X)
            end
            s = vector_mean_shrunk(alg)
            v = vector_mean_shrunk(alg; me = VectorMeanCentre(SimpleExpectedReturns()))
            @test mean(v, X) == mean(s, X)
            @test mean(v, Xt; dims = 2) == mean(s, Xt; dims = 2)
        end
    end
    @testset "The standardisation of a dimension reduction" begin
        me = ExpWeightedExpectedReturns(; min_obs = 1)
        for F in (tall, square)
            K = size(F, 2)
            ref = CustomValueExpectedReturns(; val = vec(mean(me, F)))
            re(m) = DimensionReductionRegression(; ve = SimpleVariance(; me = m),
                                                 proj = Matrix(1.0 * I, K, 2))
            x1, _, mu, _ = VMC.prep_dim_red_reg(re(me), F)
            r1, _, rmu, _ = VMC.prep_dim_red_reg(re(ref), F)
            @test x1 == r1
            @test mu == rmu
        end
        ref = CustomValueExpectedReturns(; val = vec(mean(me, tall)))
        Y = tall * (0.5 .+ 0.1 .* (1:6) .* (1:3)')
        reg(m) = regression(DimensionReductionRegression(; ve = SimpleVariance(; me = m)),
                            Y, tall)
        a, b = reg(me), reg(ref)
        @test isapprox(a.M, b.M; rtol = 1e-8)
        @test isapprox(a.b, b.b; rtol = 1e-8)
    end
end
