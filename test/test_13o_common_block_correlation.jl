#=
One correlation for each block of a `BlockDiagonalCovariance` (#3036).

The reference of each check is a direct computation in this file: `Statistics.cor` over the shared
rows of a pair, and the mean or the median of these numbers.
=#
const CBC = PortfolioOptimisers

# The correlation of assets `i` and `j` over the rows that they share.
function cbc_pair(X, i, j)
    t = isfinite.(X[:, i]) .& isfinite.(X[:, j])
    return cor(X[t, i], X[t, j])
end
cbc_off(R) = [R[i, j] for j in axes(R, 2) for i in 1:(j - 1)]
# Returns of `N` assets whose true correlation is `rho` at each pair.
function cbc_returns(rng, T, N, rho)
    return 0.01 * (sqrt(rho) * randn(rng, T) .+ sqrt(1 - rho) * randn(rng, T, N))
end
# One Known Group, no link and no repair, so that a test reads the numbers of the rule.
function cbc_block(bcor; ce = Covariance(; cvg = CoveragePolicy()), pdm = nothing,
                   weak = nothing)
    return BlockDiagonalCovariance(; ce = ce, links = nothing, bcor = bcor, pdm = pdm,
                                   weak = weak)
end
# A covariance estimator that counts its fits.
struct CBCCounted <: CBC.AbstractCovarianceEstimator
    n::Base.RefValue{Int}
end
function Statistics.cov(ce::CBCCounted, X::AbstractMatrix; dims::Int = 1, kwargs...)
    ce.n[] += 1
    return cov(Covariance(; cvg = CoveragePolicy()), X; dims = dims, kwargs...)
end

@testset "1. The constructor" begin
    c = CommonCorrelation()
    @test c.rho === MeanValue() && c.bcor === PairwiseRows()
    @test CommonCorrelation(; rho = 1).rho === 1 && CommonCorrelation(; rho = -1).rho === -1
    @test isnothing(CommonCorrelation(; bcor = nothing).bcor)
    for rho in (-1.1, nextfloat(1.0), NaN)
        @test_throws DomainError CommonCorrelation(; rho = rho)
    end
    @test_throws ArgumentError CommonCorrelation(; bcor = c)
    # The rule passes a view and a factory with no change.
    ce = BlockDiagonalCovariance(; bcor = CommonCorrelation(; rho = 0.3))
    @test port_opt_view(ce, 1:2).bcor === ce.bcor
    @test factory(ce, StatsBase.AnalyticWeights(ones(4))).bcor === ce.bcor
    # The `min_obs` of a refit is that of the rule that measures.
    @test CBC.refit_min_obs(CommonCorrelation(; bcor = JointRows(; min_obs = 7))) ===
          CountOf(7)
    @test isnothing(CBC.refit_min_obs(CommonCorrelation(; bcor = nothing)))
end

@testset "2. One block with no gap" begin
    X = [1.0 2 1; 2 1 3; 3 4 2; 4 3 5]
    g = [1, 1, 1]
    r = [0.6, 5.5 / sqrt(43.75), 0.5 / sqrt(43.75)]
    @test cbc_off(cor(X)) ≈ r
    rows = PairwiseRows(; min_obs = 3)
    for bcor in (rows, JointRows(; min_obs = 3), nothing)
        c = cbc_block(CommonCorrelation(; bcor = bcor); ce = Covariance())
        S = cov(c, X; groups = g)
        @test cbc_off(cor(c, X; groups = g)) ≈ fill(sum(r) / 3, 3)
        @test diag(S) == diag(cov(Covariance(), X)) && issymmetric(S)
        # The same model as the shrinkage target of a whole matrix.
        @test S ≈ CBC.shrinkage_target(ConstantCorrelationTarget(), cov(Covariance(), X))
        c = cbc_block(CommonCorrelation(; rho = MedianValue(), bcor = bcor);
                      ce = Covariance())
        @test cbc_off(cor(c, X; groups = g)) ≈ fill(0.6, 3)
        c = cbc_block(CommonCorrelation(; rho = maximum, bcor = bcor); ce = Covariance())
        @test cbc_off(cor(c, X; groups = g)) ≈ fill(maximum(r), 3)
        c = cbc_block(CommonCorrelation(; rho = 0.1, bcor = bcor); ce = Covariance())
        @test cbc_off(cor(c, X; groups = g)) ≈ fill(0.1, 3)
        # A reduction outside the interval is no correlation.
        c = cbc_block(CommonCorrelation(; rho = SumValue(), bcor = bcor); ce = Covariance())
        @test_throws DomainError cov(c, X; groups = g)
    end
    # The check of `weak` reads the measured correlations. The pair (2, 3) has 0.08, and the mean
    # is above the limit. A stated number below the limit is no evidence.
    c = cbc_block(CommonCorrelation(; bcor = rows); ce = Covariance(), weak = 0.2)
    @test_logs (:warn, r"below 0.2: 1\.") cov(c, X; groups = g)
    c = cbc_block(CommonCorrelation(; rho = 0.1, bcor = rows); ce = Covariance(),
                  weak = 0.2)
    @test_logs cov(c, X; groups = g)
    # The numbers take the type of the returns.
    for rho in (MeanValue(), 0.1)
        c = cbc_block(CommonCorrelation(; rho = rho, bcor = rows); ce = Covariance())
        S = cov(c, Float32.(X); groups = g)
        @test eltype(S) === Float32
        @test S ≈ cov(c, X; groups = g) rtol = 1e-5
    end
    # A block of two assets has the numbers of the rule that measures, and an asset outside a
    # block has no covariance.
    h = [1, 1, 0]
    c = cbc_block(CommonCorrelation(; bcor = rows); ce = Covariance())
    @test cov(c, X; groups = h) == cov(cbc_block(rows; ce = Covariance()), X; groups = h)
    @test iszero(cov(c, X; groups = h)[3, 1:2])
end

@testset "3. An unfitted pair is left out, and takes the number of its block" begin
    X = [1.0 2 1 NaN; 2 1 3 NaN; 3 4 2 1; 4 3 5 3]
    g = [1, 1, 1, 1]
    m = (0.6 + 6 / sqrt(43.75)) / 3
    keep = cor(Covariance(; cvg = CoveragePolicy()), X)
    @test all(isfinite, keep)
    # The three older assets share four rows, and the fourth asset has two.
    for rule in (PairwiseRows, JointRows)
        c = cbc_block(CommonCorrelation(; bcor = rule(; min_obs = 3)))
        @test cbc_off(cor(c, X; groups = g)) ≈ fill(m, 6)
        @test abs(cor(cbc_block(rule(; min_obs = 3)), X; groups = g)[2, 4] - m) > 0.1
        # A block with no fitted pair takes the rule of `unfitted`.
        for u in (KeepInnerEntry(), StatedCorrelation(; rho = 0.9))
            few = rule(; min_obs = 5, unfitted = u)
            @test cov(cbc_block(CommonCorrelation(; bcor = few)), X; groups = g) ==
                  cov(cbc_block(few), X; groups = g)
        end
    end
    # The rule of `unfitted` reads whether the pair is in one Known Group.
    two = StatedCorrelation(; rho = 0.9, inferred = StatedCorrelation(; rho = 0.5))
    n = NaN
    P = CBC.write_unfitted!(PairwiseRows(; unfitted = two), [1 n n; n 1 0.2; n 0.2 1], n,
                            fill(0.3, 4, 4), [5, 0, 0, 5], [1, 4, 2])
    @test P == [1 0.9 0.5; 0.9 1 0.2; 0.5 0.2 1]
    # The joint fit of a block with a late asset that has enough rows.
    rng = StableRNG(3036)
    Y = cbc_returns(rng, 60, 4, 0.6)
    Y[1:40, 4] .= NaN
    c = cbc_block(CommonCorrelation(; bcor = JointRows()))
    @test cbc_off(cor(c, Y; groups = g)) ≈ fill(sum(cbc_off(cor(Y[41:60, :]))) / 6, 6)
    c = cbc_block(CommonCorrelation())
    r = [cbc_pair(Y, i, j) for j in 1:4 for i in 1:(j - 1)]
    @test cbc_off(cor(c, Y; groups = g)) ≈ fill(sum(r) / 6, 6)
    # With `bcor = nothing`, a pair with no finite entry is left out. Assets 1 and 2 share no row.
    Z = cbc_returns(rng, 40, 3, 0.6)
    Z[1:20, 1] .= NaN
    Z[21:40, 2] .= NaN
    ce = Covariance(; cvg = CoveragePolicy())
    S = cov(ce, Z)
    @test !isfinite(S[1, 2]) && isfinite(S[1, 3]) && isfinite(S[2, 3])
    a = (S[1, 3] / sqrt(S[1, 1] * S[3, 3]) + S[2, 3] / sqrt(S[2, 2] * S[3, 3])) / 2
    c = cbc_block(CommonCorrelation(; bcor = nothing))
    @test cbc_off(cor(c, Z; groups = [1, 1, 1])) ≈ fill(a, 3)
    @test iszero(cov(c, Z; groups = [1, 1, 0])[1, 2])
end

@testset "4. The repair of a number that no positive definite block has" begin
    # Three assets on three disjoint sets of rows. Each pair has a correlation near -1.
    x, y, n = [1.0, 2, 3, 4], [4.0, 3, 2, 1.5], fill(NaN, 4)
    X = [x y n; n x y; y n x]
    g = [1, 1, 1]
    r = cbc_pair(X, 1, 2)
    @test r ≈ cbc_pair(X, 1, 3) ≈ cbc_pair(X, 2, 3) && r < -0.98
    rule = CommonCorrelation(; bcor = PairwiseRows(; min_obs = 3))
    @test cbc_off(cor(cbc_block(rule), X; groups = g)) ≈ fill(r, 3)
    pdm = BlockDiagonalCovariance().pdm
    S = cor(cbc_block(rule; pdm = pdm), X; groups = g)
    @test cbc_off(S) ≈ fill(-0.5, 3) atol = 1e-6
    # A stated number below -1 / (N - 1) is repaired to that limit too.
    rng = StableRNG(4)
    for (N, rho) in ((3, -0.9), (10, -0.5))
        Y = cbc_returns(rng, 50, N, 0.2)
        rule = CommonCorrelation(; rho = rho)
        g = ones(Int, N)
        @test all(≈(rho), cbc_off(cor(cbc_block(rule), Y; groups = g)))
        R = cor(cbc_block(rule; pdm = pdm), Y; groups = g)
        @test all(v -> isapprox(v, -1 / (N - 1); atol = 1e-6), cbc_off(R))
        @test isposdef(Symmetric(R))
    end
end

@testset "5. The links are those of the rule that measures" begin
    rng = StableRNG(5)
    X = hcat(cbc_returns(rng, 200, 4, 0.9), cbc_returns(rng, 200, 3, 0.9))
    X[1:150, 2] .= NaN
    X[1:195, 7] .= NaN
    for bcor in (PairwiseRows(), JointRows(), nothing), rho in (MeanValue(), 0.4),
        g in (nothing, [0, 0, 0, 0, 3, 3, 3])

        ce = BlockDiagonalCovariance(; bcor = bcor, pdm = nothing, weak = nothing,
                                     ce = Covariance(; cvg = CoveragePolicy()))
        c = BlockDiagonalCovariance(; ce = ce.ce, pdm = nothing, weak = nothing,
                                    bcor = CommonCorrelation(; rho = rho, bcor = bcor))
        b = covariance_blocks(ce, X; groups = g)
        @test covariance_blocks(c, X; groups = g) == b
        @test b[1:6] == [1, 1, 1, 1, 2, 2]
        R = cor(c, X; groups = g)
        @test all(≈(R[1, 3]), cbc_off(R[1:4, 1:4])) && iszero(R[1:4, 5:7])
        @test rho === 0.4 ? R[1, 3] ≈ 0.4 : R[1, 3] > 0.7
    end
    # A stated number with no links needs no refit.
    fits = map((PairwiseRows(), CommonCorrelation(), CommonCorrelation(; rho = 0.9))) do bcor
        ce = CBCCounted(Ref(0))
        cov(cbc_block(bcor; ce = ce), X[:, 1:3]; groups = [1, 1, 1])
        ce.n[]
    end
    @test fits == (3, 3, 1)
end

@testset "6. The error against a correlation for each pair" begin
    # Ten assets with ten rows and one true correlation. The mean has the smaller error.
    rng = StableRNG(6)
    g = ones(Int, 10)
    pairwise = cbc_block(PairwiseRows(); ce = Covariance())
    common = cbc_block(CommonCorrelation(); ce = Covariance())
    e = zeros(2)
    for _ in 1:100
        X = cbc_returns(rng, 10, 10, 0.6)
        for (k, c) in enumerate((pairwise, common))
            e[k] += sum(abs2, cbc_off(cor(c, X; groups = g)) .- 0.6)
        end
    end
    # The simulation of ADR 0256 gives 0.243 and 0.142.
    rmse = sqrt.(e ./ 4500)
    @test 0.2 < rmse[1] < 0.29 && rmse[2] < 0.75 * rmse[1]
end
