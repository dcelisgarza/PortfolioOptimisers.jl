#=
`BlockDiagonalCovariance` (#3006): the variances of a covariance estimator, and its correlations
inside blocks alone.

The reference of each check is a direct computation in this file: the blocks from the definition
of the links, and each correlation from a fit of the inner estimator on the shared rows.
=#
using Clarabel, Statistics
const BDC = PortfolioOptimisers

# Returns of `length(load)` assets. Asset `i` holds the factor `load[i]` and noise of scale `e`.
function bdc_returns(rng, T, load; e = 0.3)
    F = randn(rng, T, maximum(load))
    return 0.01 * (F[:, load] .+ e * randn(rng, T, length(load)))
end
# The correlation of a fit of `ce` on the rows `rows` of the assets `cols`.
function bdc_refit(ce, X, rows, cols)
    C = cov(ce, X[rows, cols])
    s = sqrt.(diag(C))
    return C ./ (s .* s')
end
# The estimator `ce` with another rule of the correlation inside a block.
function rebuild_bdc(ce, bcor)
    return BlockDiagonalCovariance(; ce = ce.ce, group = ce.group, links = ce.links,
                                   bcor = bcor, pdm = ce.pdm,
                                   min_group_cor = ce.min_group_cor)
end
function bdc_shared(X, i, j)
    return findall(isfinite.(X[:, i]) .& isfinite.(X[:, j]))
end

struct BDCThreshold <: BDC.AbstractLinkThreshold end
# The least that an estimator of a user can define: `cov` of a matrix, with no keyword.
struct BDCMatrixOnly <: BDC.AbstractCovarianceEstimator end
Statistics.cov(::BDCMatrixOnly, X::BDC.MatNum) = cov(Matrix(X); dims = 1)
# A rule of a user for the variances of a pair, which divides each covariance by one number.
struct BDCStatedVariance <: BDC.AbstractPairVarianceRule
    val::Float64
end
BDC.shared_row_squares(::BDCStatedVariance, ::Type) = nothing
function BDC.shared_row_variance(rule::BDCStatedVariance, ::Any, ::Any,
                                 idx::AbstractVector{<:Integer})
    return fill(rule.val, length(idx), length(idx))
end
# An estimator of a user, which states nothing about an inactive row. It gives the pair of the first
# two assets no entry when `alone` is `false`, or when the call holds a third asset.
struct BDCGap <: BDC.AbstractCovarianceEstimator
    alone::Bool
end
function BDC.Statistics.cov(ce::BDCGap, X::BDC.MatNum; dims::Int = 1, kwargs...)
    S = cov(Covariance(; cvg = CoveragePolicy()), X; dims = dims)
    if !ce.alone || size(S, 1) > 2
        S[1, 2] = S[2, 1] = NaN
    end
    return S
end
struct BDCKeepHistory <: BDC.AbstractCoverageAlgorithm end
# An estimator of a user that records the keywords of its last fit, with each asset alone.
struct BDCRecord <: BDC.AbstractCovarianceEstimator
    kw::Base.RefValue{NamedTuple}
end
function BDC.Statistics.cov(ce::BDCRecord, X::BDC.MatNum,
                            ::BDC.Option{<:AssetPanel} = nothing; dims::Int = 1, kwargs...)
    ce.kw[] = values(kwargs)
    return Matrix(Diagonal(vec(var(X; dims = dims))))
end
function BDC.Statistics.cor(ce::BDCRecord, X::BDC.MatNum,
                            pnl::BDC.Option{<:AssetPanel} = nothing; dims::Int = 1,
                            kwargs...)
    ce.kw[] = values(kwargs)
    return Matrix{Float64}(I, size(X, 3 - dims), size(X, 3 - dims))
end

@testset "1. The cutoffs and the constructors" begin
    t = AdaptiveLinkThreshold(; t = 0.4, c = 3)
    @test BDC.link_cutoff(t, 25) == 0.6
    @test BDC.link_cutoff(t, 100) == 0.4
    @test BDC.link_cutoff(t, 0) == Inf
    # A rule with no standard error reads no count, at a pair with no observation too.
    @test BDC.link_cutoff(AdaptiveLinkThreshold(; t = 0.4, c = 0), 0) == 0.4
    @test AdaptiveLinkThreshold().count === SharedRowCount()
    # The two counts on assets with 60 and 50 own rows that share 10 of them, with no weights,
    # with a fixed weight on each row, and for an exponential decay.
    X = randn(StableRNG(1), 100, 3)
    X[61:100, 1] .= NaN
    X[1:50, 2] .= NaN
    X[:, 3] .= NaN
    smp = BDC.shared_row_sample(ExpWeightedCovariance(), X, nothing, nothing, (;))
    shared, own = SharedRowCount(), OwnRowCount()
    @test BDC.link_count(shared, Covariance(), smp, 1, 2) == 10
    @test BDC.link_count(own, Covariance(), smp, 1, 2) == 50
    @test BDC.link_count(own, Covariance(), smp, 2, 1) == 50
    @test BDC.link_count(shared, Covariance(), smp, 1, 3) == 0
    @test BDC.link_count(own, Covariance(), smp, 1, 3) == 0
    w = StatsBase.AnalyticWeights([fill(1.0, 60); fill(0.5, 40)])
    kish(v) = sum(v)^2 / sum(abs2, v)
    cw = Covariance(; w = w)
    # The ten shared rows and the 60 rows of asset 1 have a weight of one each.
    @test BDC.link_count(shared, cw, smp, 1, 2) ≈ 10
    @test kish(w[51:100]) == 45
    @test BDC.link_count(own, cw, smp, 1, 2) ≈ min(60, kish(w[51:100]))
    ew = ExpWeightedCovariance()
    @test BDC.link_count(shared, ew, smp, 1, 2) ==
          BDC.effective_observation_count(ew, X[51:60, 1:2])
    @test BDC.link_count(own, ew, smp, 1, 2) ==
          BDC.effective_observation_count(ew, X[51:100, 2:2]) >
          BDC.link_count(shared, ew, smp, 1, 2)
    # The threshold passes its rule on, and another threshold counts the shared rows.
    for rule in (shared, own)
        links = CorrelationLinks(; t = AdaptiveLinkThreshold(; count = rule))
        C = BDC.link_cutoffs(links, Covariance(), smp)
        @test C[1, 2] == C[2, 1] == max(0.5, 5 / sqrt(rule === own ? 50 : 10))
        @test C[1, 3] == C[3, 3] == Inf
    end
    @test BDC.link_count(BDCThreshold(), Covariance(), smp, 1, 2) == 10
    @test_throws DomainError AdaptiveLinkThreshold(; t = 1.1)
    @test_throws DomainError AdaptiveLinkThreshold(; c = -1)
    @test_throws DomainError AdaptiveLinkThreshold(; c = Inf)
    @test_throws DomainError CorrelationLinks(; t = -0.1)
    @test CorrelationLinks().linkage === CompleteLinkage()
    @test PairwiseRows(; min_obs = 0.1).min_obs === FractionOf(0.1)
    @test JointRows(; min_obs = 7, max_obs = 9).max_obs == 9
    @test_throws DomainError JointRows(; max_obs = 0)
    # A joint fit reads at most `max_obs` rows, so a larger `min_obs` could give no fit. The count of
    # a fraction is known at the fit alone.
    @test_throws DomainError JointRows(; max_obs = 9)
    @test_throws DomainError JointRows(; min_obs = 6, max_obs = 5)
    @test JointRows(; min_obs = 5, max_obs = 5).max_obs == 5
    @test JointRows(; min_obs = 0.5, max_obs = 5).min_obs === FractionOf(0.5)
    @test PairwiseRows().min_obs === CountOf(10) && JointRows().min_obs === CountOf(10)
    @test PairwiseRows().unfitted === JointRows().unfitted === KeepInnerEntry()
    @test StatedCorrelation(; rho = 0).rho === 0
    for rho in (-1.1, nextfloat(1.0), NaN)
        @test_throws DomainError StatedCorrelation(; rho = rho)
    end
    @test_throws UndefKeywordError StatedCorrelation()
    # The rule for the inferred pairs is one more rule, and no pair reads a third one.
    two = StatedCorrelation(; rho = 0.9, inferred = StatedCorrelation(; rho = 0.5))
    @test StatedCorrelation(; rho = 0.9).inferred === KeepInnerEntry()
    @test_throws ArgumentError StatedCorrelation(; rho = 0.9, inferred = two)
    @test_throws BDC.IsEmptyError BlockDiagonalCovariance(; group = "")
    @test_throws DomainError BlockDiagonalCovariance(; min_group_cor = 2)
    @test_throws ArgumentError BlockDiagonalCovariance(; ce = SimpleVariance())
    @test :cache ∉ BDC.show_fields(BlockDiagonalCovariance())
end

@testset "2. The units, the links and their edge cases" begin
    R = [1.0 0.9 0.1 0.8; 0.9 1.0 0.7 0.2; 0.1 0.7 1.0 0.6; 0.8 0.2 0.6 1.0]
    tau = fill(0.5, 4, 4)
    D = BDC.unit_distance(R, tau, 1:4)
    @test D ≈ [0 0.1 2 0.2; 0.1 0 0.3 2; 2 0.3 0 0.4; 0.2 2 0.4 0]
    @test issymmetric(D)
    # One pair that is no link sets the distance of two units.
    @test BDC.unit_distance(R, tau, [1, 1, 2, 3]) ≈ [0 2 2; 2 0 0.4; 2 0.4 0]
    # Complete linkage: 1 and 2 merge first, 3 and 4 then, and the two pairs hold a pair that
    # is no link. Single linkage joins each connected component.
    @test BDC.linked_blocks(CorrelationLinks(), R, tau, 1:4) == [1, 1, 2, 2]
    @test BDC.linked_blocks(CorrelationLinks(; linkage = SingleLinkage()), R, tau, 1:4) ==
          [1, 1, 1, 1]
    # A Known Group is not split, also where its own pair, (1, 3) here, is no link. Asset 2 links
    # to both members and joins the group. Asset 4 does too, but the pair (2, 4) is no link. With no
    # link of (2, 3), asset 2 stays outside, and asset 4 joins the group.
    @test BDC.linked_blocks(CorrelationLinks(), R, tau, [1, 2, 1, 3]) == [1, 1, 1, 2]
    high = copy(tau)
    high[2, 3] = high[3, 2] = 0.75
    @test BDC.linked_blocks(CorrelationLinks(), R, high, [1, 2, 1, 3]) == [1, 2, 1, 1]
    @test BDC.linked_blocks(nothing, R, nothing, [1, 2, 1, 3]) == [1, 2, 1, 3]
    @test BDC.linked_blocks(CorrelationLinks(), R, tau, [1, 1, 1, 1]) == [1, 1, 1, 1]
    # Equal distances, and a cutoff that differs between the pairs. The pairs (1, 2) and (1, 3)
    # tie, and the pair (2, 3) is no link, so one of the two merges. A cutoff above the pair
    # (1, 2) alone leaves the other one.
    E = [1.0 0.6 0.6; 0.6 1.0 0.1; 0.6 0.1 1.0]
    c = fill(0.5, 3, 3)
    @test BDC.linked_blocks(CorrelationLinks(), E, c, 1:3) == [1, 1, 2]
    c[1, 2] = c[2, 1] = 0.7
    @test BDC.linked_blocks(CorrelationLinks(), E, c, 1:3) == [1, 2, 1]
    # The comparison with the cutoff is strict, a correlation above one by rounding links at no
    # cutoff of one, a cutoff of zero admits each correlation that is not zero, and `NaN` is no
    # link.
    two(r, c) = BDC.linked_blocks(CorrelationLinks(), [1 r; r 1], fill(c, 2, 2), 1:2)
    @test two(0.5, 0.5) == [1, 2]
    @test two(nextfloat(0.5), 0.5) == [1, 1]
    @test two(-0.6, 0.5) == [1, 1]
    @test two(1.0, 1.0) == [1, 2]
    @test two(nextfloat(1.0), 1.0) == [1, 2]
    @test two(nextfloat(1.0), 0.5) == [1, 1]
    @test two(1e-20, 0.0) == [1, 1]
    @test two(0.0, 0.0) == [1, 2]
    @test two(NaN, 0.0) == [1, 2]
    # No link of a complete-linkage block is below its cutoff, on random matrices.
    rng = StableRNG(3006)
    for _ in 1:50
        S = cor(randn(rng, 12, 9))
        c = fill(0.3, 9, 9)
        b = BDC.linked_blocks(CorrelationLinks(), S, c, 1:9)
        @test all(b[i] != b[j] || i == j || abs(S[i, j]) > 0.3 for i in 1:9, j in 1:9)
    end
end

@testset "3. Inferred links with no gap" begin
    rng = StableRNG(1)
    X = bdc_returns(rng, 300, [1, 2, 1, 3, 2, 1])
    for inner in (ExpWeightedCovariance(), Covariance(), PortfolioOptimisersCovariance(),
                  RegimeAdjustedExpWeightedCovariance(), GerberCovariance())
        ce = BlockDiagonalCovariance(; ce = inner)
        S0 = cov(inner, X)
        S = cov(ce, X)
        b = covariance_blocks(ce, X)
        @test b == [1, 2, 1, 3, 2, 1]
        @test diag(S) == diag(S0)
        # With equal histories no refit runs, so each entry inside a block is that of the inner
        # estimator, to the last bit, and the rule that reads the inner entries gives the same.
        @test S == S0 .* (b .== b')
        @test S == cov(rebuild_bdc(ce, nothing), X) == cov(rebuild_bdc(ce, JointRows()), X)
        # No `Symmetric` wrapper: a square root of the library refuses a matrix whose two sides
        # differ in the last bit.
        @test issymmetric(S) && isposdef(S)
        @test cor(ce, X) ≈ StatsBase.cov2cor(S, sqrt.(diag(S)))
        # A lazy transpose of the returns, with enough observations for each estimator.
        @test all(isfinite, S) && cov(ce, transpose(collect(X'))) ≈ S
        @test cov(ce, collect(X'); dims = 2) ≈ S
        @test covariance_blocks(ce, collect(X'); dims = 2) == b
        # The variances are those of the inner estimator, in the shape that it gives.
        @test var(ce, X) == var(inner, X) && std(ce, X) == std(inner, X)
        @test vec(var(ce, X)) ≈ diag(S)
        @test isequal(BDC.variance_series(ce, X), BDC.variance_series(inner, X))
    end
    # Many blocks of many sizes are symmetric to the last bit too.
    for k in 1:20
        W = bdc_returns(StableRNG(k), 80, rand(StableRNG(100 + k), 1:4, 12))
        W .*= rand(StableRNG(200 + k), 1, 12)
        @test issymmetric(cov(BlockDiagonalCovariance(), W))
    end
    # `S` has the type of the returns.
    @test eltype(cov(BlockDiagonalCovariance(), Float32.(X))) === Float32
    # A cutoff above each correlation gives a diagonal matrix, and the order of the assets
    # moves no block.
    ce = BlockDiagonalCovariance(; links = CorrelationLinks(; t = 1))
    @test isdiag(cov(ce, X)) && covariance_blocks(ce, X) == 1:6
    p = [4, 6, 2, 1, 5, 3]
    @test cov(BlockDiagonalCovariance(), X[:, p]) ≈ cov(BlockDiagonalCovariance(), X)[p, p]
    # With no link and no Known Group, the call is refused, and codes alone are enough. Codes
    # that give no asset a group are no Known Group.
    ce = BlockDiagonalCovariance(; links = nothing)
    @test_throws ArgumentError cov(ce, X)
    @test_throws ArgumentError cov(ce, X; groups = zeros(Int, 6))
    @test covariance_blocks(ce, X; groups = [0, 9, 0, 0, 9, 0]) == [1, 2, 3, 4, 2, 5]
    # The mean of an outer `Covariance`, and the implied volatilities, reach a refit.
    Xg = copy(X)
    Xg[1:150, 3] .= NaN
    kw = BDC.asset_keywords(2; mean = ones(6, 1), iv = ones(6, 300), ivpa = 1:6,
                            strict = true)
    @test keys(kw) == (:mean, :iv, :ivpa) &&
          size(kw.iv) == (300, 6) &&
          size(kw.mean) == (1, 6)
    kv = BDC.refit_keywords(kw, 5:9, [2, 4])
    @test size(kv.iv) == (5, 2) && size(kv.mean) == (1, 2) && kv.ivpa == [2, 4]
    @test BDC.refit_keywords((; ivpa = 2.0), 1:2, 1:2) === (; ivpa = 2.0)
    @test BDC.refit_keywords((; mean = [1.0, 2.0, 3.0]), :, [1, 3]).mean == [1.0, 3.0]
end

@testset "4. Gaps: the shared rows of a pair, of a block, and the entries of `ce`" begin
    rng = StableRNG(2)
    T = 260
    X = bdc_returns(rng, T, [1, 1, 1, 2, 2, 3])
    X[1:170, 2] .= NaN                          # a late share class
    X[[12, 100, 201, 230], 3] .= NaN            # holidays
    X[[40, 210], 5] .= NaN
    X[1:235, 6] .= NaN                          # fewer rows than any floor
    want = [1, 1, 1, 2, 2, 0]
    pairs = [(1, 2), (1, 3), (2, 3), (4, 5)]
    for inner in
        (ExpWeightedCovariance(), ExpWeightedCovariance(; centring = PreCentred()),
         ExpWeightedCovariance(; centring = ZeroStartCentring()),
         Covariance(; cvg = CoveragePolicy()),
         Covariance(; cvg = CoveragePolicy(; pair_variance = OwnRowVariance())),
         RegimeAdjustedExpWeightedCovariance())
        S0 = cov(inner, X)
        R0 = S0 ./ sqrt.(diag(S0) .* diag(S0)')
        ce = BlockDiagonalCovariance(; ce = inner, pdm = nothing)
        R = cor(ce, X)
        b = covariance_blocks(ce, X)
        @test b[1:5] == want[1:5]
        for (i, j) in pairs
            @test R[i, j] ≈ bdc_refit(inner, X, bdc_shared(X, i, j), [i, j])[1, 2] rtol = 1e-8
        end
        # The joint fit of a block reads the rows that its members share.
        R = cor(rebuild_bdc(ce, JointRows()), X)
        rows = findall(t -> all(isfinite, view(X, t, 1:3)), 1:T)
        @test R[1:3, 1:3] ≈ bdc_refit(inner, X, rows, 1:3) rtol = 1e-8
        @test R[4, 5] ≈ bdc_refit(inner, X, bdc_shared(X, 4, 5), 4:5)[1, 2] rtol = 1e-8
        # `max_obs` keeps the last rows, also of a block with no gap.
        R = cor(rebuild_bdc(ce, JointRows(; max_obs = 50)), X)
        @test R[1:3, 1:3] ≈ bdc_refit(inner, X, rows[(end - 49):end], 1:3) rtol = 1e-8
        # `nothing` keeps the entries of the inner estimator.
        R = cor(rebuild_bdc(ce, nothing), X)
        @test all(((i, j),) -> R[i, j] ≈ R0[i, j], pairs)
        # So does a pair of a Known Group below `min_obs`. With no group, that pair makes no link.
        g = [1, 1, 1, 0, 0, 0]
        for bcor in (PairwiseRows(; min_obs = 89), PairwiseRows(; min_obs = 0.341))
            R = cor(rebuild_bdc(ce, bcor), X; groups = g)
            @test R[1, 2] ≈ bdc_refit(inner, X, bdc_shared(X, 1, 2), 1:2)[1, 2] rtol = 1e-8
            @test R[2, 3] ≈ R0[2, 3]
            b = covariance_blocks(rebuild_bdc(ce, bcor), X)
            @test b[2] != b[3] && b[4] == b[5]
        end
        few = rebuild_bdc(ce, JointRows(; min_obs = 100))
        @test cor(few, X; groups = g)[1:3, 1:3] ≈ R0[1:3, 1:3]
        b = covariance_blocks(few, X)
        @test b[1] == b[3] != b[2]
    end
    # The refit of a pair on three numbers is the fit of the estimator, with a caller's centring
    # through the fit itself.
    smp = BDC.shared_row_sample(ExpWeightedCovariance(), X, nothing, nothing, (;))
    rows = falses(T)
    @test BDC.shared_rows!(rows, smp, 1, 2) == 90
    @test BDC.shares_every_row(smp, 1, 4) && !BDC.shares_every_row(smp, 1, 2)
    @test isnan(BDC.shared_row_correlation(ExpWeightedCovariance(; min_obs = 91), smp, rows,
                                           1, 2))
    # A pair variance rule of a user takes the fit too. The fast recursion of a pair knows the
    # two rules of the library alone, which agree on rows that the pair shares.
    refit(rule) = cor(BlockDiagonalCovariance(;
                                              ce = ExpWeightedCovariance(;
                                                                         pair_variance = rule),
                                              links = nothing, min_group_cor = nothing,
                                              pdm = nothing), X;
                      groups = [1, 1, 0, 0, 0, 0])[1, 2]
    user = BDCStatedVariance(4e-4)
    r = bdc_refit(ExpWeightedCovariance(; pair_variance = user), X, bdc_shared(X, 1, 2),
                  1:2)[1, 2]
    @test refit(user) ≈ r rtol = 1e-8
    @test refit(SharedRowVariance()) ≈ refit(OwnRowVariance())
    @test 2 * abs(r) < refit(SharedRowVariance())
    # `Float32` returns with gaps keep their type through each rule.
    for bcor in (PairwiseRows(), JointRows(), nothing)
        ce = rebuild_bdc(BlockDiagonalCovariance(), bcor)
        S = cov(ce, Float32.(X))
        @test eltype(S) === Float32 && S[1:5, 1:5] == S[1:5, 1:5]'
        @test isapprox(S, cov(ce, X); rtol = 1e-3, nans = true)
    end
    # Two assets with one history keep the entry of `ce`, which carries the repair of its whole
    # matrix.
    Z = hcat(X[:, 1], X[:, 1] .+ 0.002 * randn(rng, T), X[:, 2])
    @test cor(BlockDiagonalCovariance(; pdm = nothing), Z)[1, 2] ≈
          cor(ExpWeightedCovariance(), Z)[1, 2]
    # An asset with a holiday changes no refit of two other assets.
    Y = copy(X)
    Y[150:2:240, 3] .= NaN
    @test cov(BlockDiagonalCovariance(; pdm = nothing), Y)[1, 2] ==
          cov(BlockDiagonalCovariance(; pdm = nothing), X)[1, 2]
end

@testset "5. The active mask" begin
    rng = StableRNG(5)
    X = bdc_returns(rng, 240, [1, 1, 2])
    A = trues(240, 3)
    A[1:20, 1] .= false
    A[90:110, 2] .= false
    ce = BlockDiagonalCovariance()
    ew = ExpWeightedCovariance()
    # The history of the pair starts after the last row at which one of the two is inactive.
    R = cor(ce, X; amsk = A)
    @test R[1, 2] ≈ bdc_refit(ew, X, 111:240, 1:2)[1, 2]
    @test diag(cov(ce, X; amsk = A)) == diag(cov(ew, X; amsk = A))
    pnl = AssetPanel(; amsk = A, emsk = A)
    @test cov(ce, X, pnl) == cov(ce, X; amsk = A)
    @test cov(ce, collect(X'), pnl; dims = 2) ≈ cov(ce, X, pnl)
    @test cov(ce, collect(X'); dims = 2, amsk = collect(A')) ≈ cov(ce, X, pnl)
    @test cor(ce, X, pnl) ≈ R
    @test covariance_blocks(ce, X, pnl) == [1, 1, 2]
    @test isequal(var(ce, X, pnl), var(ew, X, pnl)) &&
          isequal(std(ce, X, pnl), std(ew, X, pnl))
    @test isequal(BDC.variance_series(ce, X, pnl), BDC.variance_series(ew, X, pnl))
    # An asset that leaves has no variance, and no block.
    A[240, 3] = false
    @test covariance_blocks(ce, X; amsk = A) == [1, 1, 0]
    @test all(isnan, cov(ce, X; amsk = A)[3, :])
    # A plain estimator with a panel reads the Coverage Universe, the assets with no gap.
    A[:, 3] .= true
    A[:, 1] .= true
    @test covariance_blocks(BlockDiagonalCovariance(; ce = Covariance()), X,
                            AssetPanel(; amsk = A, emsk = A)) == [1, 0, 2]
    @test_throws DimensionMismatch BDC.shared_row_sample(ce, X, A[1:10, :], nothing, (;))
end

@testset "6. Known Groups from codes" begin
    rng = StableRNG(6)
    T = 200
    X = bdc_returns(rng, T, [1, 1, 2, 2, 3, 3])
    ew = ExpWeightedCovariance()
    only = BlockDiagonalCovariance(; links = nothing, min_group_cor = nothing)
    both = BlockDiagonalCovariance(; min_group_cor = nothing)
    # The labels join two assets that do not correlate, and the links join the rest.
    g = [0, 4, 4, 0, 0, 0]
    @test covariance_blocks(only, X; groups = g) == [1, 2, 2, 3, 4, 5]
    @test covariance_blocks(both, X; groups = g) == [1, 2, 2, 3, 4, 4]
    @test cor(only, X; groups = g)[2, 3] ≈ cor(ew, X)[2, 3]
    # A link joins an asset to a Known Group only where each pair links.
    @test covariance_blocks(both, X; groups = [3, 0, 0, 7, 7, 0]) == [1, 1, 2, 3, 3, 4]
    # Codes that change. The pair (1, 2) shares a label from row 121, and a rename at row 150 of
    # both codes ends no history. The pair (3, 4) shares its label at each row.
    G = zeros(Int, T, 6)
    G[:, 1] .= 1
    G[1:120, 2] .= 2
    G[121:end, 2] .= 1
    G[150:end, 1:2] .= 9
    G[:, 3:4] .= 5
    for c in (only, rebuild_bdc(only, JointRows()))
        R = cor(c, X; groups = G)
        @test R[1, 2] ≈ bdc_refit(ew, X, 121:T, 1:2)[1, 2]
        @test R[3, 4] ≈ cor(ew, X)[3, 4]
        @test cor(c, collect(X'); dims = 2, groups = collect(G')) ≈ R
    end
    # With links, the pairs of two units read their whole history.
    @test covariance_blocks(both, X; groups = G) == [1, 1, 2, 2, 3, 3]
    # A stretch with no label ends the history, and a group that ends leaves two units.
    G[180, 3] = 0
    @test BDC.known_group_start(BDC.KnownGroups(G, nothing), nothing, 3, 4) == 181
    # An inactive row of one asset, or of the two, holds no label, so it ends no stretch.
    let on = trues(T, 6), gr = BDC.KnownGroups(G, nothing)
        @test BDC.known_group_start(gr, on, 3, 4) == 181
        on[180, 4] = false
        @test BDC.known_group_start(gr, on, 3, 4) == 1
        # The labels of the pair (1, 2) differ up to row 120.
        on[118:122, 1] .= false
        @test BDC.known_group_start(gr, on, 1, 2) == 118
    end
    # The 20 rows are above the floor of the default, and the `min_obs` of `ce`, 40, does not
    # refuse the refit. Below its own floor the pair keeps the entry of `ce`.
    few = ExpWeightedCovariance(; min_obs = 10)
    @test cor(only, X; groups = G)[3, 4] ≈ bdc_refit(few, X, 181:T, 3:4)[1, 2]
    rg = RegimeAdjustedExpWeightedCovariance()
    @test cor(BlockDiagonalCovariance(; ce = rg, links = nothing, min_group_cor = nothing),
              X; groups = G)[3, 4] ≈
          bdc_refit(RegimeAdjustedExpWeightedCovariance(; min_obs = 10), X, 181:T, 3:4)[1,
                                                                                        2]
    @test cor(rebuild_bdc(only, PairwiseRows(; min_obs = 21)), X; groups = G)[3, 4] ≈
          cor(ew, X)[3, 4]
    # The estimator of a refit lowers `min_obs` and never raises it.
    @test BDC.refit_estimator(ew, 1:T, CountOf(10))[1].min_obs == 10
    @test BDC.refit_estimator(ew, 1:T, FractionOf(0.1))[1].min_obs == 20
    # A fraction rounds up, unless it states a mode.
    @test BDC.refit_estimator(ew, 1:205, FractionOf(0.1))[1].min_obs == 21
    @test BDC.refit_estimator(ew, 1:205, FractionOf(0.1; rounding = RoundDown))[1].min_obs ==
          20
    @test BDC.warmup_count(BDC.refit_estimator(ew, 1:T, CountOf(90))[1]) ==
          BDC.warmup_count(ew)
    @test BDC.refit_estimator(ew, 1:T, nothing)[1] === ew
    @test isnothing(BDC.refit_min_obs(nothing)) &&
          BDC.refit_min_obs(JointRows(; min_obs = 9)) === CountOf(9)
    fast = ExpWeightedCovariance(; min_obs = 5)
    @test cor(BlockDiagonalCovariance(; ce = fast, links = nothing, min_group_cor = nothing,
                                      bcor = PairwiseRows(; min_obs = 10)), X; groups = G)[3,
                                                                                           4] ≈
          bdc_refit(fast, X, 181:T, 3:4)[1, 2]
    G[T, 4] = 0
    @test covariance_blocks(only, X; groups = G)[3:4] == [2, 3]
    @test BDC.known_group_start(BDC.KnownGroups(G, nothing), nothing, 3, 4) == 1
    # Shapes and signs.
    @test_throws DimensionMismatch cov(only, X; groups = [1, 1])
    @test_throws DimensionMismatch cov(only, X; groups = G[1:5, :])
    @test_throws DomainError cov(only, X; groups = [1, 1, -1, 0, 0, 0])
    # A window cuts codes that change with the returns, and keeps codes that do not.
    w = WindowedCovariance(; ce = only, window = 150)
    @test cov(w, X; groups = G) ≈ cov(only, X[51:T, :]; groups = G[51:T, :])
    @test cov(w, X; groups = g) ≈ cov(only, X[51:T, :]; groups = g)
    # A wrapper that leaves an asset out of the fit cuts the codes with the returns, and one
    # that gives the panel to its inner estimator gives it the codes too.
    A = trues(T, 6)
    A[1:90, 1] .= false
    pnl = AssetPanel(; amsk = A, emsk = A)
    cv = Covariance(; ce = only)
    cc = CorrelationCovariance(; ce = only)
    for h in (g, G)
        hc = isa(h, AbstractVector) ? h[2:6] : h[:, 2:6]
        S = cov(cv, X, pnl; groups = h)
        @test all(isnan, S[1, :]) && S[2:6, 2:6] ≈ cov(cv, X[:, 2:6]; groups = hc)
        @test all(isfinite, cov(cc, X, pnl; groups = h))
        @test cov(cc, X, pnl; groups = h) == cor(only, X, pnl; groups = h)
    end
    # A wrapper that turns the returns turns codes that change, and keeps codes that do not.
    for wrap in (c -> PortfolioOptimisersCovariance(; ce = c),
                 c -> GeodesicShrinkageCovariance(; ce = c), c -> CorrelationCovariance(; ce = c),
                 c -> Covariance(; ce = c))
        ce = wrap(only)
        @test cov(ce, collect(X'); dims = 2, groups = collect(G')) ≈ cov(ce, X; groups = G)
        @test cov(ce, collect(X'); dims = 2, groups = g) ≈ cov(ce, X; groups = g)
    end
    # A row before the first code of a matrix has no fit with no link, so a series is `NaN`
    # there, also with a mask-aware inner estimator.
    H = copy(G)
    H[1:60, :] .= 0
    for wrap in (c -> PortfolioOptimisersCovariance(; ce = c),
                 c -> GeodesicShrinkageCovariance(; ce = c), c -> CorrelationCovariance(; ce = c)),
        inner in (ew, Covariance())

        ce = wrap(BlockDiagonalCovariance(; ce = inner, links = nothing,
                                          min_group_cor = nothing))
        Y, h = X[1:70, :], H[1:70, :]
        V = BDC.variance_series(ce, Y, nothing; groups = h)
        @test all(isnan, V[1:60, :])
        @test V[70, :] ≈ vec(var(ce, Y, nothing; groups = h))
        @test all(isfinite, V[70, :])
        # The matrix form gives the same rows, and turns the codes with the returns.
        @test isapprox(BDC.variance_series(ce, Y; groups = h), V; nans = true)
        @test isapprox(BDC.variance_series(ce, collect(Y'); dims = 2, groups = collect(h')),
                       V'; nans = true)
    end
    # The same route cuts the implied volatilities of an inner estimator.
    IV = 0.2 .+ 0.01 .* abs.(randn(StableRNG(66), T, 6))
    cv = Covariance(;
                    ce = ImpliedVolatility(; ppy = 252,
                                           predictor = ImpliedVolatilityPremium()))
    S = cov(cv, X, pnl; iv = IV, ivpa = 1.1)
    @test all(isnan, S[1, :])
    @test S[2:6, 2:6] ≈ cov(cv, X[:, 2:6]; iv = IV[:, 2:6], ivpa = 1.1)
    # An estimator that gives the codes to an inner estimator asks that estimator too. The inner
    # estimator is its `ce`, its `me`, or its `ve`, and a `ve` reads the variance alone.
    b, po = only, PortfolioOptimisersCovariance(; ce = only)
    eq = EquilibriumExpectedReturns(; ce = b)
    function fits(e, t; kw...)
        return BDC.fits_a_variance(e, X[1:t, :], nothing; groups = H[1:t, :], kw...)
    end
    for e in (Covariance(; ce = b), Covariance(; ce = b, deviation = DownsideDeviation()),
              Covariance(; ce = GeneralCovariance(; ce = b)), GeneralCovariance(; ce = b),
              GerberCovariance(; ve = po), Covariance(; me = eq),
              Covariance(; me = StandardDeviationExpectedReturns(; ce = po)),
              SimpleVariance(; me = ExcessExpectedReturns(; me = eq)))
        @test !fits(e, 60) && fits(e, 61)
        @test_throws ArgumentError var(e, X[1:60, :]; groups = H[1:60, :])
    end
    premium = ImpliedVolatility(; ce = b, ppy = 252, predictor = ImpliedVolatilityPremium())
    @test !fits(premium, 60) && fits(premium, 61)
    for e in (GerberCovariance(; ve = b),
              GerberCovariance(; ve = ThresholdedCovariance(; ce = b)),
              Covariance(; me = VarianceExpectedReturns(; ce = b)))
        @test fits(e, 60) && all(isfinite, var(e, X[1:60, :]; groups = H[1:60, :]))
    end
    # The correlation of a rank, lower tail or mutual information estimator does not read the
    # deviations of its `ve`, and its covariance does. Each wrapper passes the correlation on.
    for leaf in
        (KendallCovariance, LowerTailDependenceCovariance, MutualInformationCovariance),
        wrap in (identity, ce -> PortfolioOptimisersCovariance(; ce = ce),
                 ce -> Covariance(; ce = ce), ce -> GeneralCovariance(; ce = ce),
                 ce -> WindowedCovariance(; ce = ce, window = 50))

        inner = wrap(leaf(; ve = po))
        @test !fits(inner, 60) && fits(inner, 61)
        @test_throws ArgumentError var(inner, X[1:60, :]; groups = H[1:60, :])
        for (e, kw) in ((CorrelationCovariance(; ce = inner), (;)),
                        (ImpliedVolatility(; ce = inner, ppy = 252,
                                           predictor = ImpliedVolatilityPremium()),
                         (; iv = IV[1:60, :], ivpa = 1.1)))
            @test fits(e, 60; kw...)
            @test all(isfinite, var(e, X[1:60, :]; groups = H[1:60, :], kw...))
        end
    end
    # A fit at the `mean` of the caller reads no `me`, and `SmythBrobyCovariance` reads it anyway.
    # A `Covariance` gives its centre to its `ce`, so the `me` of that `ce` is not read.
    centre = (; mean = zeros(1, 6))
    for (e, kw) in ((Covariance(; me = eq), centre), (SimpleVariance(; me = eq), centre),
                    (GerberCovariance(; me = eq), centre),
                    (Covariance(; ce = Covariance(; me = eq)), (;)))
        @test fits(e, 60; kw...)
        @test all(isfinite, var(e, X[1:60, :]; groups = H[1:60, :], kw...))
    end
    # A `TylerCovariance` keeps the `mean` for its own centre, so its `ve` fits its own `me`.
    # The `me` gives a row, because a `SimpleVariance` cannot fit at the vector of an `eq`.
    ve = SimpleVariance(; me = StandardDeviationExpectedReturns(; ce = po))
    for (e, kw) in ((Covariance(; ce = TylerCovariance(; ve = ve)), (;)),
                    (TylerCovariance(; ve = ve), centre))
        @test !fits(e, 60; kw...) && fits(e, 61; kw...)
        @test_throws ArgumentError var(e, X[1:60, :]; groups = H[1:60, :], kw...)
        @test all(isfinite, var(e, X[1:61, :]; groups = H[1:61, :], kw...))
    end
    e = TylerCovariance(; me = eq)
    @test !fits(e, 60) && fits(e, 60; centre...)
    @test all(isfinite, var(e, X[1:60, :]; groups = H[1:60, :], centre...))
    V = BDC.variance_series(Covariance(; me = eq), X[1:70, :]; groups = H[1:70, :],
                            centre...)
    @test V[60, :] ≈
          vec(var(Covariance(; me = eq), X[1:60, :]; groups = H[1:60, :], centre...))
    e = SmythBrobyCovariance(; me = eq)
    @test !fits(e, 60; centre...) && fits(e, 61; centre...)
    @test_throws ArgumentError var(e, X[1:60, :]; groups = H[1:60, :], centre...)
    # A window of indices can end before the codes start, and the question reads its rows.
    e = Covariance(; me = WindowedExpectedReturns(; me = eq, window = collect(1:60)))
    @test !fits(e, 70)
    @test_throws ArgumentError var(e, X[1:70, :]; groups = H[1:70, :])
    @test fits(Covariance(;
                          me = WindowedExpectedReturns(; me = eq, window = collect(1:65))),
               70)
    Y, h, iv = X[1:70, :], H[1:70, :], IV[1:70, :]
    for (e, kw) in ((Covariance(; ce = b), (;)), (GeneralCovariance(; ce = b), (;)),
                    (premium, (; iv = iv, ivpa = 1.1)),
                    (PortfolioOptimisersCovariance(; ce = Covariance(; ce = b)), (;)),
                    (WindowedCovariance(; ce = Covariance(; ce = b), window = 65), (;)))
        V = BDC.variance_series(e, Y; groups = h, kw...)
        @test all(isnan, V[1:60, :]) && all(isfinite, V[70, :])
        @test V[70, :] ≈ vec(var(e, Y; groups = h, kw...))
    end
    # Over a panel, the wrapper leaves out the asset with no listing and cuts its codes.
    e = PortfolioOptimisersCovariance(; ce = Covariance(; ce = b))
    late = BDC.windowed_panel(pnl, 1:70)
    V = BDC.variance_series(e, Y, late; groups = h)
    @test all(isnan, V[1:60, :]) && all(isnan, V[:, 1]) && all(isfinite, V[70, 2:6])
    @test V[70, 2:6] ≈ vec(var(e, Y[:, 2:6]; groups = h[:, 2:6]))
    # A plain estimator does the same on its reduce-and-expand route, in the series and in one
    # fit. Asset 3 has a gap in the last rows too.
    Z = copy(Y)
    Z[68, 3] = NaN
    keep = [2, 4, 5, 6]
    for (e, kw, kwc) in
        ((Covariance(; ce = b), (;), (;)), (GeneralCovariance(; ce = b), (;), (;)),
         (premium, (; iv = iv, ivpa = 1.1), (; iv = iv[:, keep], ivpa = 1.1)))
        V = BDC.variance_series(e, Z, late; groups = h, kw...)
        @test all(isnan, V[1:60, :]) && all(isnan, V[:, 1]) && isnan(V[70, 3])
        @test all(isfinite, V[61:67, 2:6]) && all(isfinite, V[70, keep])
        @test V[70, keep] ≈ vec(var(e, Y[:, keep]; groups = h[:, keep], kwc...))
        for codes in (h, h[70, :])
            C = cov(e, Z, late; groups = codes, kw...)
            cut = isa(codes, Matrix) ? codes[:, keep] : codes[keep]
            @test C[keep, keep] ≈ cov(e, Y[:, keep]; groups = cut, kwc...)
            @test all(isnan, C[[1, 3], :])
        end
    end
    # An estimator of a user whose `cov` takes the matrix alone fits and refits.
    ce = BlockDiagonalCovariance(; ce = BDCMatrixOnly(), links = nothing,
                                 min_group_cor = nothing)
    R = cor(ce, X; groups = G)
    @test R[1, 2] ≈ cor(X[121:T, 1], X[121:T, 2]) && iszero(R[3, 4])
    @test cor(ce, collect(X'); dims = 2, groups = collect(G')) ≈ R
end

@testset "7. Known Groups from a Panel Field" begin
    rng = StableRNG(7)
    T = 120
    X = bdc_returns(rng, T, [1, 1, 2, 2])
    A = trues(T, 4)
    M = Matrix{Union{Missing, String}}(repeat(["b" "b" "a" "c"], T))
    function pnl(M, alg = ForwardPanelFill(; val = "none"))
        inp = CategoricalPanelInput(; name = "issuer", vals = M, fill = alg)
        return asset_panel([inp]; amsk = A, emsk = A)
    end
    ce = BlockDiagonalCovariance(; group = "issuer", links = nothing,
                                 min_group_cor = nothing)
    @test covariance_blocks(ce, X, pnl(M)) == [1, 1, 2, 3]
    @test cov(ce, X, pnl(M)) == cov(ce, X; groups = [1, 1, 2, 3])
    # The keyword takes the place of the field.
    @test covariance_blocks(ce, X, pnl(M); groups = [0, 1, 1, 0]) == [1, 2, 2, 3]
    # A label that a directional fill carries is a label. A placeholder and the constant of a
    # `ConstantPanelFill` are none, so two assets with no label share no block.
    S = copy(M)
    S[2:end, 1] .= missing                      # carried forward from row 1
    S[:, 3:4] .= missing                        # never observed
    @test covariance_blocks(ce, X, pnl(S)) == [1, 1, 2, 3]
    @test covariance_blocks(ce, X, pnl(S, ConstantPanelFill(; val = "none"))) ==
          [1, 2, 3, 4]
    S = copy(M)
    S[1:(end - 1), 1] .= missing
    f = BDC.panel_field(pnl(S, BackwardPanelFill(; val = "none")), "issuer")
    @test BDC.known_group_start(BDC.KnownGroups(BDC.panel_group_codes(f, A), f.levels), A,
                                1, 2) == 1
    # No label passes from one listing to the next, and an inactive cell holds none, also one
    # that reads as observed.
    omsk = trues(6, 1)
    omsk[2:6, 1] .= false
    act = trues(6, 1)
    act[3, 1] = false
    f = CategoricalPanelField(; name = "issuer", levels = ["a"], codes = ones(Int, 6, 1),
                              omsk = omsk)
    @test vec(BDC.panel_group_codes(f, nothing)) == ones(Int, 6)
    @test vec(BDC.panel_group_codes(f, act)) == [1, 1, 0, 0, 0, 0]
    omsk[3, 1] = true
    @test vec(BDC.panel_group_codes(f, act)) == [1, 1, 0, 0, 0, 0]
    f = CategoricalPanelField(; name = "issuer", levels = ["a"], codes = ones(Int, 6, 1))
    @test vec(BDC.panel_group_codes(f, act)) == [1, 1, 0, 1, 1, 1]
    # A static field.
    st = CategoricalPanelField(; name = "issuer", levels = ["a", "none"],
                               codes = [1, 1, 2, 2], omsk = Bool[1, 1, 0, 0])
    @test BDC.panel_group_codes(st, nothing) == [1, 1, 0, 0]
    @test covariance_blocks(ce, X, AssetPanel(; pf = [st])) == [1, 1, 2, 3]
    st = CategoricalPanelField(; name = "issuer", levels = ["a", "b"], codes = [1, 1, 2, 2])
    @test covariance_blocks(ce, X, AssetPanel(; pf = [st])) == [1, 1, 2, 2]
    # Refusals: no panel, another kind of field, and no such field.
    @test_throws ArgumentError cov(ce, X)
    @test_throws ArgumentError cov(ce, X, nothing)
    # An estimator that fits the covered assets alone passes no panel, and the error says so.
    for wrap in (Covariance(; ce = ce), GeneralCovariance(; ce = ce))
        @test_throws "gives none to the estimator that it holds" cov(wrap, X, pnl(M))
        @test cov(wrap, X, pnl(M); groups = [1, 1, 2, 3]) ≈
              cov(wrap, X; groups = [1, 1, 2, 3])
    end
    @test_throws ArgumentError cov(ce, X,
                                   asset_panel([NumericPanelInput(; name = "issuer",
                                                                  vals = ones(T, 4))];
                                               amsk = A, emsk = A))
    @test_throws KeyError cov(ce, X, AssetPanel(; amsk = A, emsk = A))
    # A window or a fold that starts after the observation of a carried label loses the label.
    # The fit warns with the asset. With no link, and no other asset with a group, it refuses.
    S = copy(M)
    S[2:end, 1:2] .= missing
    lost = r"2 asset\(s\).*\"issuer\".*column\(s\) 1, 2\."
    @test covariance_blocks(ce, X, pnl(S)) == [1, 1, 2, 3]
    @test_logs (:warn, lost) @test covariance_blocks(WindowedCovariance(; ce = ce,
                                                                        window = 100).ce,
                                                     X[21:T, :],
                                                     BDC.windowed_panel(pnl(S), 21:T)) ==
                                   [1, 2, 3, 4]
    w = WindowedCovariance(; ce = ce, window = 100)
    @test_logs (:warn, lost) @test isdiag(cov(w, X, pnl(S)))
    S[2:end, :] .= missing
    @test_logs (:warn, r"4 asset") @test_throws ArgumentError cov(w, X, pnl(S))
    # With links the same window needs no label, and an observed label or a Placeholder gives no
    # warning. The keyword `groups` reads no label.
    cl = BlockDiagonalCovariance(; group = "issuer", min_group_cor = nothing)
    @test_logs (:warn, r"4 asset") @test covariance_blocks(cl, X[21:T, :],
                                                           BDC.windowed_panel(pnl(S), 21:T)) ==
                                         [1, 1, 2, 2]
    @test_logs cov(w, X, pnl(M))
    @test_logs cov(w, X, pnl(S); groups = [1, 1, 2, 2])
    S = copy(M)
    S[:, 3:4] .= missing
    @test_logs cov(w, X, pnl(S))
    # An asset that is inactive at the last observation gives none either.
    st = CategoricalPanelField(; name = "issuer", levels = ["a", "b"], codes = [1, 1, 2, 2],
                               omsk = Bool[1, 1, 1, 0])
    B = trues(T, 4)
    @test_logs (:warn, r"column\(s\) 4\.") cov(ce, X, AssetPanel(; pf = [st]))
    B[T, 4] = false
    st = CategoricalPanelField(; name = "issuer", levels = ["a", "b"],
                               codes = repeat([1 1 2 2], T),
                               omsk = repeat(Bool[1 1 1 0], T))
    @test_logs cov(ce, X, AssetPanel(; pf = [st], amsk = B, emsk = B))
    # The estimator works in the wrapper of the library, in a window and in a prior.
    pce = PortfolioOptimisersCovariance(; ce = ce)
    @test cov(pce, X, pnl(M)) ≈ cov(ce, X, pnl(M))
    @test cov(WindowedCovariance(; ce = ce, window = 100), X, pnl(M)) ≈
          cov(ce, X[21:T, :]; groups = [1, 1, 2, 3])
    rd = ReturnsResult(; nx = ["A", "B", "C", "D"], X = X, pnl = pnl(M))
    @test prior(EmpiricalPrior(; ce = pce), rd).sigma ≈ cov(ce, X, pnl(M))
    # An `ImpliedVolatility` gives the estimator the panel of the covered assets, so the field
    # gives the matrix of the same codes.
    IV = 0.2 .+ 0.01 .* abs.(randn(StableRNG(77), T, 4))
    kw = (; iv = IV, ivpa = 1.1)
    ive = ImpliedVolatility(; ce = ce, ppy = 252, predictor = ImpliedVolatilityPremium())
    Z = copy(X)
    Z[50, 3] = NaN
    keep = [1, 2, 4]
    for f in (cov, cor, var, std)
        a = f(ive, Z, pnl(M); kw...)
        @test isequal(a, f(ive, Z, pnl(M); groups = [1, 1, 2, 3], kw...))
        @test all(isnan, a[:, 3])
    end
    C = cov(ive, Z, pnl(M); kw...)
    @test C[keep, keep] ≈
          cov(ive, X[:, keep]; groups = [1, 1, 3], iv = IV[:, keep], ivpa = 1.1)
    @test !iszero(C[1, 2]) && iszero(C[1, 4])
    @test isapprox(cov(ive, collect(Z'), pnl(M); dims = 2, iv = collect(IV'), ivpa = 1.1),
                   C; nans = true)
    # The keyword takes the place of the active mask of the panel, and a panel can be static.
    B = trues(T, 4)
    B[1:5, 4] .= false
    f = CategoricalPanelField(; name = "issuer", levels = ["a", "b", "c"],
                              codes = repeat([1 1 2 3], T))
    pb = AssetPanel(; pf = [f], amsk = B, emsk = B)
    @test all(isnan, cov(ive, X, pb; kw...)[:, 4])
    @test cov(ive, X, pb; amsk = trues(T, 4), kw...) ≈
          cov(ive, X; groups = [1, 1, 2, 3], kw...)
    st = CategoricalPanelField(; name = "issuer", levels = ["a", "b"], codes = [1, 1, 2, 2])
    @test isequal(cov(ive, Z, AssetPanel(; pf = [st]); kw...),
                  cov(ive, Z, nothing; groups = [1, 1, 2, 2], kw...))
    @test_throws ArgumentError cov(ive, X, nothing; kw...)
    # The series passes the field at each row, and a row before the first label is `NaN`.
    S = copy(M)
    S[1:60, :] .= missing
    for e in (ive, PortfolioOptimisersCovariance(; ce = ive))
        V = BDC.variance_series(e, Z, pnl(S); kw...)
        @test all(isnan, V[1:60, :]) && all(isnan, V[61:T, 3])
        @test all(isfinite, V[61:T, keep])
        @test isapprox(V[T, :], vec(var(e, Z, pnl(S); kw...)); nans = true)
    end
end

@testset "8. Zero variance, no variance, a flat pair, and the weak groups" begin
    rng = StableRNG(8)
    X = bdc_returns(rng, 150, [1, 1, 2, 2, 3])
    X[:, 2] .= 0.01                             # flat
    X[:, 5] .= NaN
    ce = BlockDiagonalCovariance(; min_group_cor = nothing)
    S = cov(ce, X; groups = [1, 1, 1, 0, 1])
    @test covariance_blocks(ce, X; groups = [1, 1, 1, 0, 1]) == [1, 2, 1, 3, 0]
    @test all(iszero, S[2, 1:4]) && all(iszero, S[1:4, 2])
    @test all(isnan, S[5, :]) && all(isnan, S[:, 5])
    # An asset that is flat over the shared rows gives no correlation of its own, so the pair
    # keeps the entry of `ce`.
    Y = bdc_returns(rng, 150, [1, 1, 2])
    Y[1:80, 1] .= NaN
    Y[81:end, 2] .= 0.0
    ew = ExpWeightedCovariance()
    c = BlockDiagonalCovariance(; links = nothing, min_group_cor = nothing, pdm = nothing)
    @test cor(c, Y; groups = [1, 1, 0])[1, 2] ≈ cor(ew, Y)[1, 2]
    @test cor(rebuild_bdc(c, JointRows()), Y; groups = [1, 1, 0])[1, 2] ≈ cor(ew, Y)[1, 2]
    # Each asset outside: no asset has a variance.
    @test covariance_blocks(ce, X[1:10, :]) == zeros(Int, 5)
    @test all(isnan, cov(ce, X[1:10, :]))
    # The check names a group once, with its label or its code, and `nothing` skips it.
    # The correlation of assets 3 and 4 is close to zero.
    Z = [bdc_returns(rng, 150, [1, 1]) 0.01 * sin.(1:150) 0.01 * cos.(1:150)]
    g = [6, 6, 7, 7]
    c = BlockDiagonalCovariance(; links = nothing)
    @test_logs (:warn, r"1 Known Group.*below 0.2: 7\.") cov(c, Z; groups = g)
    @test_logs cov(BlockDiagonalCovariance(; links = nothing, min_group_cor = nothing), Z;
                   groups = g)
    @test_logs cov(c, Z; groups = [1, 1, 0, 0])
    st = CategoricalPanelField(; name = "issuer", levels = ["x", "y"], codes = [1, 1, 2, 2])
    @test_logs (:warn, r"below 0.2: y\.") cov(BlockDiagonalCovariance(; group = "issuer",
                                                                      links = nothing), Z,
                                              AssetPanel(; pf = [st]))
end

@testset "9. The repair of a block" begin
    rng = StableRNG(9)
    # Three assets whose pairs read different rows, so that the pairwise block is not positive
    # definite: the pairs (1, 2) and (1, 3) move together, and the pair (2, 3) apart.
    T = 180
    f = randn(rng, T)
    X = 0.01 * hcat(f, f, f) .+ 1e-4 * randn(rng, T, 3)
    X[121:T, 3] .*= -1
    X[121:T, 1] .= NaN
    X[1:60, 2] .= NaN
    X[61:120, 3] .= NaN
    keep = Covariance(; cvg = CoveragePolicy())
    c = BlockDiagonalCovariance(; ce = keep, links = nothing, min_group_cor = nothing,
                                pdm = nothing, bcor = PairwiseRows(; min_obs = 20))
    g = [1, 1, 1]
    S = cov(c, X; groups = g)
    @test minimum(eigvals(Symmetric(S))) < 0
    r = BlockDiagonalCovariance(; ce = keep, links = nothing, min_group_cor = nothing,
                                bcor = PairwiseRows(; min_obs = 20))
    P = cov(r, X; groups = g)
    @test issymmetric(P) && isposdef(P)
    @test diag(P) == diag(S)
end

@testset "10. The answers of the inner estimator" begin
    rng = StableRNG(10)
    X = bdc_returns(rng, 100, [1, 1, 2])
    for inner in
        (ExpWeightedCovariance(), Covariance(; cvg = CoveragePolicy()), Covariance(),
         PortfolioOptimisersCovariance(; ce = ExpWeightedCovariance()))
        ce = BlockDiagonalCovariance(; ce = inner)
        @test isequal(BDC.gap_fill_value(ce), BDC.gap_fill_value(inner))
        @test BDC.reads_active_mask(ce) == BDC.reads_active_mask(inner)
        @test BDC.coverage_floor(ce) == BDC.coverage_floor(inner)
        @test BDC.effective_observation_count(ce, X) ==
              BDC.effective_observation_count(inner, X)
        @test BDC.observation_law(ce, X) == BDC.observation_law(inner, X)
        @test BDC.fold_mask_keywords(ce, trues(2, 2), trues(2, 2)) ==
              BDC.fold_mask_keywords(inner, trues(2, 2), trues(2, 2))
        c, d = BDC.variance_count(ce, X), BDC.variance_count(inner, X)
        @test typeof(c) === typeof(d) && (isnothing(c) || (c.n == d.n && c.m == d.m))
    end
    # A given centre takes no degree of freedom from the sample, at any depth.
    ce = BlockDiagonalCovariance(; ce = MutualInformationCovariance())
    @test BDC.fitted_centre_estimator(ce, 1) === ce
    ce = BlockDiagonalCovariance(; ce = GeneralCovariance())
    f = BDC.fitted_centre_estimator(ce, 1)
    @test typeof(f.ce) === typeof(BDC.fitted_centre_estimator(ce.ce, 1))
    # The weights of the inner estimator reach it through a view of the observations, and a view
    # of the assets keeps the configuration.
    w = StatsBase.AnalyticWeights(0.97 .^ (99:-1:0))
    ce = BlockDiagonalCovariance(; ce = Covariance(; w = w))
    Y = copy(X)
    Y[1:30, 2] .= NaN
    cg = BlockDiagonalCovariance(; ce = Covariance(; w = w, cvg = CoveragePolicy()),
                                 pdm = nothing)
    @test cor(cg, Y)[1, 2] ≈ bdc_refit(Covariance(; w = w[31:100]), Y, 31:100, 1:2)[1, 2]
    @test BDC.port_opt_view(ce, 1:2).links === ce.links
    @test BDC.factory(BlockDiagonalCovariance(; ce = Covariance()), w).ce.w == w
    # A wrapper answers for the scale, the mean and the row limit of its inner estimator.
    ce = BlockDiagonalCovariance(; ce = Covariance())
    @test BDC.standardisation_mean(ce, nothing) === ce.ce.me
    @test !BDC.fits_correlation(ce)
    cc = BlockDiagonalCovariance(; ce = CorrelationCovariance())
    @test BDC.fits_correlation(cc) &&
          BDC.fits_correlation(PortfolioOptimisersCovariance(; ce = cc))
    @test_throws ArgumentError ExpWeightedVolatility(; ce = cc)
    win(n) = BlockDiagonalCovariance(;
                                     ce = WindowedCovariance(; ce = Covariance(),
                                                             window = n))
    @test isnothing(BDC.assert_mask_aware_variance(win(30), 60))
    @test_throws ArgumentError BDC.assert_mask_aware_variance(ce, 60)
    rob = MinimumCovarianceDeterminant()
    Xs = X[1:3, :]
    msg = BDC.fixed_centre_rows_message(rob, Xs, nothing, nothing, false)
    @test !isnothing(msg)
    bl = BlockDiagonalCovariance(; ce = rob)
    @test BDC.fixed_centre_rows_message(bl, Xs, nothing, nothing, false) == msg
    @test_throws DomainError BDC.assert_centre_rows(bl, Xs, 1, false)
    @test_throws DomainError cov(Covariance(; ce = bl), Xs)
    # A centre of the caller reaches the fit and a refit with the observations on the columns.
    G = [ones(Int, 100, 2) zeros(Int, 100)]
    G[1:40, 2] .= 2
    m = [0.001 -0.002 0.003]
    gc = BlockDiagonalCovariance(; ce = GeneralCovariance(), links = nothing,
                                 min_group_cor = nothing)
    S = cov(gc, X; groups = G, mean = m)
    @test !(S ≈ cov(gc, X; groups = G))
    for mu in (m, vec(m), collect(m'))
        @test cov(gc, collect(X'); dims = 2, groups = collect(G'), mean = mu) ≈ S
    end
    # The estimator does not fold on its own. The buffer of `Online` refits it.
    @test !BDC.supports_partial_fit(BlockDiagonalCovariance())
    @test_throws ArgumentError partial_fit!(BlockDiagonalCovariance(), X)
    o = BDC.update_online_estimator(Online(BlockDiagonalCovariance()))
    o = partial_fit!(partial_fit!(o, X[1:60, :]), X[61:100, :])
    @test cov(o) ≈ cov(BlockDiagonalCovariance(), X)
end

@testset "11. A variance cone, and the variance series of the wrappers" begin
    rng = StableRNG(11)
    X = bdc_returns(rng, 200, [1, 1, 2, 2, 3]; e = 1.0)
    rd = ReturnsResult(; nx = string.('A':'E'), X = X)
    pe = EmpiricalPrior(;
                        ce = BlockDiagonalCovariance(; links = CorrelationLinks(; t = 0.3)))
    slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                 settings = Dict("verbose" => false))
    # The default square root of `Variance` refuses a matrix that is not symmetric.
    res = optimise(MeanRisk(; r = Variance(), obj = MinimumRisk(),
                            opt = JuMPOptimiser(; pe = pe, slv = slv)), rd)
    w = prior(pe, rd).sigma \ ones(5)
    @test isa(res.retcode, OptimisationSuccess)
    @test all(>(0), w)
    @test res.w ≈ w / sum(w) rtol = 1e-3
    # A row of the series is the variance of a fit on the rows so far. No block moves a variance.
    T = 60
    full = X[1:T, 1:4]
    gapped = copy(full)
    gapped[7, 2] = NaN
    A = trues(T, 4)
    M = Matrix{Union{Missing, String}}(repeat(["b" "b" "a" "a"], T))
    M[1:10, :] .= missing
    pnl = asset_panel([CategoricalPanelInput(; name = "issuer", vals = M,
                                             fill = ForwardPanelFill(; val = "none"))];
                      amsk = A, emsk = A)
    ew = ExpWeightedCovariance(; decay = 0.95, min_obs = 5)
    for (inner, X) in ((ew, gapped), (Covariance(), gapped),
                       (WindowedCovariance(; ce = ew, window = 30), full),
                       (WindowedCovariance(; ce = ew, window = 30), gapped))
        ref(t) = diag(cov(inner, X[1:t, :], BDC.windowed_panel(pnl, 1:t)))
        gr = BlockDiagonalCovariance(; ce = inner, group = "issuer",
                                     min_group_cor = nothing)
        no = BlockDiagonalCovariance(; ce = inner, min_group_cor = nothing)
        for (c, kw) in ((gr, (;)), (no, (; groups = [1, 1, 2, 2])),
                        (no, (; groups = repeat([1 1 2 2], T))), (no, (;))),
            wr in (PortfolioOptimisersCovariance(; ce = c), WindowedCovariance(; ce = c))

            V = BDC.variance_series(wr, X, pnl; dims = 1, kw...)
            @test all(t -> isapprox(V[t, :], ref(t); rtol = 1e-8, nans = true), 20:8:T)
            kt = if haskey(kw, :groups) && isa(kw.groups, AbstractMatrix)
                (; groups = collect(kw.groups'))
            else
                kw
            end
            @test isapprox(BDC.variance_series(wr, collect(X'), pnl; dims = 2, kt...), V';
                           rtol = 1e-8, nans = true)
        end
    end
    # With no link, a row before the first label has no fit, so it is `NaN`.
    X = gapped
    c = BlockDiagonalCovariance(; ce = ew, group = "issuer", links = nothing,
                                min_group_cor = nothing)
    V = BDC.variance_series(PortfolioOptimisersCovariance(; ce = c), X, pnl)
    @test all(isnan, V[1:10, :]) && all(isfinite, V[12:T, :])
    # The variance of a window over the block estimator is the variance of `ew`, which reads no
    # group. So its series has a number at those rows too, and the last row is `var`.
    ten = BDC.windowed_panel(pnl, 1:10)
    codes = repeat([1 1 2 2], T)
    codes[1:10, :] .= 0
    nog = BlockDiagonalCovariance(; ce = ew, links = nothing, min_group_cor = nothing)
    for wrap in (b -> WindowedCovariance(; ce = b, window = 30),
                 b -> WindowedCovariance(; ce = WindowedCovariance(; ce = b, window = 20), window = 30))
        w = wrap(c)
        V = BDC.variance_series(w, X, pnl)
        @test all(isfinite, V[10, :])
        @test V[10, :] ≈ vec(var(w, X[1:10, :], ten)) ≈ vec(var(wrap(ew), X[1:10, :], ten))
        @test V[T, :] ≈ vec(var(w, X, pnl))
        n = wrap(nog)
        @test isapprox(BDC.variance_series(n, X, pnl; groups = codes), V; nans = true)
        @test isapprox(BDC.variance_series(n, X; groups = codes), V; nans = true)
        # The composite reads the diagonal of the covariance, which has no fit there.
        po = PortfolioOptimisersCovariance(; ce = w)
        @test all(isnan, BDC.variance_series(po, X, pnl)[1:10, :])
    end
    # The codes of the panel reach the block estimator through each of these wrappers.
    for gs in (GeodesicShrinkageCovariance(; ce = c), CorrelationCovariance(; ce = c))
        @test BDC.reads_panel_fields(gs)
        V = BDC.variance_series(gs, X, pnl)
        @test all(isnan, V[1:10, :]) && V[T, :] ≈ vec(var(gs, X, pnl))
    end
    # A graphical lasso with a penalty of the diagonal fits each row, and each row reads its own
    # groups. The second asset leaves the plain estimator at its gap, and its code leaves too.
    lasso(c) = GraphicalLassoCovariance(; ce = c, penalty = FullMatrixPenalty())
    V = BDC.variance_series(lasso(c), X, pnl)
    @test all(isnan, V[1:10, :]) && V[T, :] ≈ vec(var(lasso(c), X, pnl))
    c = BlockDiagonalCovariance(; ce = Covariance(), min_group_cor = nothing)
    g = BlockDiagonalCovariance(; ce = Covariance(), group = "issuer",
                                min_group_cor = nothing)
    for (ce, kw) in ((lasso(c), (; groups = [1, 1, 2, 2])),
                     (lasso(c), (; groups = repeat([1 1 2 2], T))), (lasso(g), (;)),
                     (lasso(GeodesicShrinkageCovariance(; ce = g)), (;)))
        V = BDC.variance_series(ce, X, pnl; kw...)
        for t in (30, T)
            k = map(v -> isa(v, AbstractMatrix) ? v[1:t, :] : v, kw)
            @test isapprox(V[t, :],
                           vec(var(ce, X[1:t, :], BDC.windowed_panel(pnl, 1:t); k...));
                           nans = true)
        end
        @test isnan(V[T, 2]) && all(isfinite, V[T, [1, 3, 4]])
    end
end

@testset "12. The location of a forecast, and a window inside" begin
    rng = StableRNG(12)
    X = bdc_returns(rng, 260, [1, 1, 2]) .+ 0.004
    X[50, 3] = NaN
    pnl = AssetPanel(; amsk = trues(260, 3), emsk = trues(260, 3))
    for inner in
        (ExpWeightedCovariance(), ExpWeightedCovariance(; centring = PreCentred()),
         Covariance(; cvg = CoveragePolicy()), RegimeAdjustedExpWeightedCovariance(),
         PortfolioOptimisersCovariance(; ce = ExpWeightedCovariance()))
        ce = BlockDiagonalCovariance(; ce = inner)
        g = [1, 1, 2]
        @test BDC.forecast_location(ce, X; groups = g) == BDC.forecast_location(inner, X)
        @test BDC.forecast_location(ce, X, pnl; groups = g) ==
              BDC.forecast_location(inner, X, pnl)
        @test all(isfinite, BDC.forecast_location(ce, X, pnl))
        @test BDC.forecast_location(ce, collect(X'), pnl; dims = 2) ≈
              BDC.forecast_location(inner, X, pnl)
    end
    pre = BlockDiagonalCovariance(; ce = ExpWeightedCovariance(; centring = PreCentred()))
    @test all(iszero, BDC.forecast_location(pre, X))
    # A refit reads the shared rows inside the window of the inner estimator, whatever names it.
    X = bdc_returns(rng, 260, [1, 1, 2])
    X[1:170, 2] .= NaN
    X[[230, 240], 1] .= NaN
    ew = ExpWeightedCovariance(; min_obs = 20)
    full = findall(all.(isfinite, eachrow(X[:, 1:2])))
    for win in (60, 201:260, collect(181:250), vcat(175:200, 220:260)),
        wrap in (identity, c -> PortfolioOptimisersCovariance(; ce = c)),
        bcor in (PairwiseRows(; min_obs = 20), JointRows(; min_obs = 20))

        inner = wrap(WindowedCovariance(; ce = ew, window = win))
        ce = BlockDiagonalCovariance(; ce = inner, bcor = bcor, pdm = nothing)
        rows = intersect(isa(win, Integer) ? (201:260) : win, full)
        @test cor(ce, X, pnl)[1, 2] ≈ bdc_refit(ew, X, rows, 1:2)[1, 2] rtol = 1e-8
    end
    # Weights of the inner estimator follow the window.
    w = StatsBase.AnalyticWeights(0.97 .^ (259:-1:0))
    cv = Covariance(; w = w, cvg = CoveragePolicy())
    ce = BlockDiagonalCovariance(; ce = WindowedCovariance(; ce = cv, window = 201:260),
                                 pdm = nothing)
    rows = intersect(201:260, full)
    @test cor(ce, X)[1, 2] ≈ bdc_refit(Covariance(; w = w[rows]), X, rows, 1:2)[1, 2]
    # A label that a fill carried into the window from before it stays, because the labels are
    # read over the whole sample.
    M = Matrix{Union{Missing, String}}(repeat(["b" "b" "a"], 260))
    M[2:end, :] .= missing
    lab = asset_panel([CategoricalPanelInput(; name = "issuer", vals = M,
                                             fill = ForwardPanelFill(; val = "none"))];
                      amsk = trues(260, 3), emsk = trues(260, 3))
    ce = BlockDiagonalCovariance(; ce = WindowedCovariance(; ce = ew, window = 60),
                                 group = "issuer", links = nothing)
    @test_logs @test covariance_blocks(ce, X, lab) == [1, 1, 2]
end

@testset "13. A pair with too few shared rows" begin
    rng = StableRNG(13)
    T = 260
    X = bdc_returns(rng, T, [1, 1, 1, 2, 2])
    # The pair (1, 2) shares the last 5 rows and the row 100, the pair (4, 5) shares 4 rows, and
    # each asset has a variance.
    X[1:2:(T - 5), 1] .= NaN
    X[2:2:(T - 5), 2] .= NaN
    X[100, 2] = X[100, 1]
    X[1:2:(T - 4), 4] .= NaN
    X[2:2:(T - 4), 5] .= NaN
    # Large equal moves on the 4 rows give the inferred pair a large entry.
    X[(T - 3):T, 4] .*= 1.5
    X[(T - 3):T, 5] = X[(T - 3):T, 4]
    @test length(bdc_shared(X, 1, 2)) == 6 && length(bdc_shared(X, 4, 5)) == 4
    g = [3, 3, 3, 0, 0]
    ew = ExpWeightedCovariance()
    S0 = cov(ew, X)
    R0 = S0 ./ sqrt.(diag(S0) .* diag(S0)')
    @test all(isfinite, diag(S0)) && R0[4, 5] > 0.4
    loose = CorrelationLinks(; t = min(R0[4, 5], 1) / 2)
    for rule in (PairwiseRows, JointRows), rho in (0, 0.9, -1.0)
        st = rule(; unfitted = StatedCorrelation(; rho = rho))
        c = BlockDiagonalCovariance(; links = nothing, bcor = st, pdm = nothing)
        k = rebuild_bdc(c, rule())
        S = @test_logs cov(c, X; groups = g)
        K = cor(k, X; groups = g)
        R = S ./ sqrt.(diag(S) .* diag(S)')
        # The pair with too few rows holds the number, and `KeepInnerEntry` the entry of `ce`.
        @test R[1, 2] ≈ rho atol = 1e-14
        @test K[1, 2] ≈ clamp(R0[1, 2], -1, 1)
        # The other pairs of the group, and the variances, do not move.
        @test R[1, 3] ≈ K[1, 3] && R[2, 3] ≈ K[2, 3]
        @test diag(S) == diag(S0) && issymmetric(S)
        # The two units (4, 5) hold no Known Group: no number, no block.
        @test iszero(S[4, 5])
        # Four shared rows make no link, whatever the entry and the number are. With a `min_obs`
        # that admits them, the refit links the pair.
        l = BlockDiagonalCovariance(; links = loose, bcor = st, pdm = nothing,
                                    min_group_cor = nothing)
        b = covariance_blocks(l, X; groups = g)
        @test b[4] != b[5] && iszero(cov(l, X; groups = g)[4, 5])
        l = rebuild_bdc(l, rule(; min_obs = 4, unfitted = st.unfitted))
        @test cor(l, X; groups = g)[4, 5] ≈ 1
        tight = BlockDiagonalCovariance(; links = CorrelationLinks(; t = 1), bcor = st,
                                        pdm = nothing, min_group_cor = nothing)
        @test iszero(cov(tight, X; groups = g)[4, 5])
        # The repair of the block runs after the number.
        P = cov(BlockDiagonalCovariance(; links = nothing, bcor = st,
                                        min_group_cor = nothing), X; groups = g)
        @test issymmetric(P) && isposdef(P) && diag(P) == diag(S0)
    end
    # A pair with enough rows is fitted, whatever the number is.
    st = PairwiseRows(; min_obs = 6, unfitted = StatedCorrelation(; rho = 0))
    c = BlockDiagonalCovariance(; links = nothing, bcor = st, pdm = nothing)
    @test cor(c, X; groups = g)[1, 2] ≈
          bdc_refit(ExpWeightedCovariance(; min_obs = 6), X, bdc_shared(X, 1, 2), 1:2)[1, 2]
    # Two new listings with one history shorter than `min_obs` share each row, and take the number.
    Y = bdc_returns(rng, 30, [1, 1])
    Y[1:22, :] .= NaN
    fast = ExpWeightedCovariance(; min_obs = 4)
    for rule in (PairwiseRows, JointRows)
        c = BlockDiagonalCovariance(; ce = fast, links = nothing, pdm = nothing,
                                    bcor = rule(;
                                                unfitted = StatedCorrelation(; rho = 0.5)))
        @test cor(c, Y; groups = [1, 1])[1, 2] ≈ 0.5
        @test cor(rebuild_bdc(c, rule()), Y; groups = [1, 1])[1, 2] ≈ cor(fast, Y)[1, 2]
    end
    # A pair that is flat over its shared rows has no correlation of its own.
    Z = bdc_returns(rng, 150, [1, 1])
    Z[1:80, 1] .= NaN
    Z[81:end, 2] .= 0.0
    c = BlockDiagonalCovariance(; links = nothing, pdm = nothing,
                                bcor = PairwiseRows(;
                                                    unfitted = StatedCorrelation(;
                                                                                 rho = 0.7)))
    @test cor(c, Z; groups = [1, 1])[1, 2] ≈ 0.7
    @test cor(c, Float32.(Z); groups = [1, 1])[1, 2] ≈ 0.7f0
    # The check of `min_group_cor` reads a fitted pair, and no stated number.
    W = copy(X)
    W[:, 3] = 0.01 * randn(rng, T)
    c = BlockDiagonalCovariance(; links = nothing, pdm = nothing,
                                bcor = PairwiseRows(;
                                                    unfitted = StatedCorrelation(; rho = 0)))
    @test_logs (:warn, r"below 0.2: 3\.") cov(c, W; groups = g)
    # The number takes the type of the entry.
    @test BDC.unfitted_correlation(KeepInnerEntry(), 0.3, true) === 0.3
    @test BDC.unfitted_correlation(StatedCorrelation(; rho = 0.9), 0.3f0, true) === 0.9f0
    @test BDC.unfitted_correlation(StatedCorrelation(; rho = 0.9), 0.3, false) === 0.3
    two = StatedCorrelation(; rho = 0.9, inferred = StatedCorrelation(; rho = 0.5))
    @test BDC.unfitted_correlation(two, 0.3f0, true) === 0.9f0
    @test BDC.unfitted_correlation(two, 0.3f0, false) === 0.5f0
    @test BDC.stated_correlation(PairwiseRows(; unfitted = two)) === 0.9
    # Asset 2 has each row, and links assets 1, 3 and 4. Asset 3 shares 4 rows with assets 1 and 4.
    # Single linkage joins them with no link of the pair (1, 3), and (3, 4) is a Known Group.
    Z = bdc_returns(rng, T, [1, 1, 1, 1])
    Z[1:2:(T - 4), [1, 4]] .= NaN
    Z[2:2:(T - 4), 3] .= NaN
    g = [0, 0, 5, 5]
    S0 = cov(ew, Z)
    R0 = S0 ./ sqrt.(diag(S0) .* diag(S0)')
    @test length(bdc_shared(Z, 1, 3)) == 4 && abs(R0[1, 3]) < 1
    links = CorrelationLinks(; linkage = SingleLinkage(), t = 0.5)
    for rule in (PairwiseRows, JointRows)
        fit(u) = BlockDiagonalCovariance(; links = links, bcor = rule(; unfitted = u),
                                         pdm = nothing)
        keep = cor(fit(KeepInnerEntry()), Z; groups = g)
        @test covariance_blocks(fit(KeepInnerEntry()), Z; groups = g) == [1, 1, 1, 1]
        @test cov(fit(KeepInnerEntry()), Z; groups = g)[1, 3] == S0[1, 3]
        for (known, inferred, want) in
            ((0.9, KeepInnerEntry(), R0[1, 3]), (0.9, StatedCorrelation(; rho = 0.5), 0.5),
             (0.9, StatedCorrelation(; rho = 0.9), 0.9))
            c = fit(StatedCorrelation(; rho = known, inferred = inferred))
            # A number moves no link.
            @test covariance_blocks(c, Z; groups = g) == [1, 1, 1, 1]
            R = cor(c, Z; groups = g)
            @test R[3, 4] ≈ known && R[1, 3] ≈ want && issymmetric(R)
            # The other pairs do not move.
            @test all(((i, j),) -> R[i, j] ≈ keep[i, j], ((1, 2), (1, 4), (2, 3), (2, 4)))
        end
        # The default repair reads the number of each pair, also where the numbers disagree.
        far = StatedCorrelation(; rho = 0.9, inferred = StatedCorrelation(; rho = -0.9))
        for u in (KeepInnerEntry(), far)
            S = cov(BlockDiagonalCovariance(; links = links, bcor = rule(; unfitted = u)),
                    Z; groups = g)
            @test all(isfinite, S) && issymmetric(S) && isposdef(S) && diag(S) == diag(S0)
        end
        # Under complete linkage the pair (1, 3) keeps the units apart.
        c = BlockDiagonalCovariance(; links = CorrelationLinks(; t = 0.5),
                                    bcor = rule(; unfitted = two), pdm = nothing)
        b = covariance_blocks(c, Z; groups = g)
        @test b[1] != b[3] == b[4]
    end
end

@testset "14. An inferred pair against the rule that reads the entries of the inner estimator" begin
    ew = ExpWeightedCovariance()
    # The rules to compare with. Each divides the covariance over the shared rows by the variances
    # over the own rows, and takes its cutoff from the smaller count of own rows. `raw = false`
    # reads the entry of the inner estimator under `OwnRowVariance`. `raw = true` keeps the weights
    # of a recursion that starts at zero, so the sums of the shared weights and of the own weights
    # do not cancel.
    own_rows = ExpWeightedCovariance(; pair_variance = OwnRowVariance())
    function entry_link(X; raw = false)
        S = cov(own_rows, X)
        V = isfinite.(X)
        w(rows) = 1 - ew.decay^count(rows)
        f = raw ? w(V[:, 1] .& V[:, 2]) / sqrt(w(V[:, 1]) * w(V[:, 2])) : 1.0
        r = f * S[1, 2] / sqrt(S[1, 1] * S[2, 2])
        n = minimum(i -> BDC.effective_observation_count(ew, X[V[:, i], i:i]), 1:2)
        return r, abs(r) > max(0.5, 5 / sqrt(n))
    end
    function block_link(X; count = SharedRowCount())
        links = CorrelationLinks(; t = AdaptiveLinkThreshold(; count = count))
        ce = BlockDiagonalCovariance(; links = links)
        smp = BDC.shared_row_sample(ExpWeightedCovariance(), X, nothing, nothing, (;))
        R = BDC.scaled_correlation(cov(ew, X), sqrt.(diag(cov(ew, X))))
        inner, _ = BDC.refit_estimator(ew, axes(X, 1), ce.bcor.min_obs)
        L = BDC.link_correlation(ce.bcor, ce.links, inner, R, smp, 1:2)
        return L[1, 2], allequal(covariance_blocks(ce, X))
    end
    # Asset 2 lists `n` rows before the end. The volatility of both is `v` times the old one in
    # the last 60 rows.
    function listing(seed, rho, n, v)
        rng = StableRNG(seed)
        x = randn(rng, 400, 2)
        x[:, 2] = rho * x[:, 1] + sqrt(1 - rho^2) * x[:, 2]
        x[341:400, :] .*= v
        x[1:(400 - n), 2] .= NaN
        return 0.01 * x
    end
    for v in (1.0, 1 / 3), n in (40, 60, 120, 250)
        X = [listing(k, 0.95, n, v) for k in 1:20]
        b = block_link.(X)
        # Each true pair is linked, and its estimate is near the truth and nearer than the others.
        @test all(last, b)
        @test mean(first, b) ≈ 0.95 atol = 0.02
        # At 250 shared rows the three errors are near each other, so 20 draws do not rank them.
        for raw in (false, true)
            a = entry_link.(X; raw = raw)
            @test n == 250 || mean(abs2, first.(b) .- 0.95) < mean(abs2, first.(a) .- 0.95)
        end
    end
    # The other rules lose true pairs of a late listing: the raw one at 40 shared rows, and both
    # where the volatility fell after the start of the older asset.
    @test !any(k -> last(entry_link(listing(k, 0.95, 40, 1.0); raw = true)), 1:20)
    @test !any(k -> last(entry_link(listing(k, 0.95, 60, 1 / 3))), 1:20)
    # No false link at a true correlation of zero, and few at 0.3, where the cutoff is near 0.5.
    for v in (1.0, 3.0, 1 / 3), n in (40, 120)
        @test !any(k -> last(block_link(listing(k, 0.0, n, v))), 1:20)
        @test count(k -> last(block_link(listing(k, 0.3, n, v))), 1:20) <= 2
    end
    # Two calendars that share the last `n` rows alone, with about 200 own rows each. The default
    # cutoff counts the shared rows. It is one or more up to 25 of them, so no correlation makes a
    # link there. The rule that counts own rows has the cutoff 0.5 and can link the pair.
    function calendars(seed, rho, n; v = 1.0)
        X = listing(seed, rho, 400, v)
        X[2:2:(400 - 2n), 1] .= NaN
        X[1:2:(400 - 2n), 2] .= NaN
        X[(400 - 2n + 1):(400 - n), 1] .= NaN
        return X
    end
    X = calendars(1, 0.95, 20)
    @test length(bdc_shared(X, 1, 2)) == 20
    @test !last(block_link(X)) && last(block_link(calendars(1, 0.95, 60)))
    # With the count of own rows, no case has clearly fewer true links than the raw rule.
    own = OwnRowCount()
    for f in ((k, rho, n, v) -> calendars(k, rho, n; v = v), listing),
        v in (1.0, 3.0, 1 / 3)

        X = [f(k, 0.95, n, v) for k in 1:20, n in (40, 60)]
        @test all(x -> last(block_link(x; count = own)), X)
        # At 0.6 the draws of one count of rows are few, so the test takes the counts together.
        # In the closest case, a late listing after a rise of the volatility, the difference of
        # the two numbers of links is 1.7 on average over sets of 20 seeds, with a standard
        # deviation of 1.4. The margin of 3 links of 60 holds a set of seeds below the average.
        X = [f(k, 0.6, n, v) for k in 1:20, n in (40, 60, 120)]
        @test count(x -> last(block_link(x; count = own)), X) >=
              count(x -> last(entry_link(x; raw = true)), X) - 3
    end
    @test all(k -> last(block_link(calendars(k, 0.95, 20); count = own)), 1:20)
    # A late listing has no own rows outside the shared ones, so the two counts give one answer.
    X = listing(1, 0.6, 60, 1.0)
    @test block_link(X) == block_link(X; count = own)
    # The price is false links from few shared rows, where the default makes none.
    X = [calendars(k, 0.0, 10) for k in 1:40]
    @test count(x -> last(block_link(x; count = own)), X) > 0
    @test !any(last ∘ block_link, X)
    # Below `min_obs` shared rows a pair has no refit and makes no link, under the count of own
    # rows and under a fixed cutoff. The entry of the inner estimator alone links pairs with no
    # correlation at each count of rows, as `bcor = nothing` shows.
    few_rows(t) = BlockDiagonalCovariance(; links = CorrelationLinks(; t = t))
    cutoffs = (AdaptiveLinkThreshold(; count = own), 0.5)
    for n in 1:9, t in cutoffs
        X = [calendars(k, 0.0, n; v = v) for k in 1:20, v in (1.0, 3.0)]
        for bcor in (PairwiseRows(), JointRows())
            @test all(x -> covariance_blocks(rebuild_bdc(few_rows(t), bcor), x) == [1, 2],
                      X)
        end
        @test any(x -> allequal(covariance_blocks(rebuild_bdc(few_rows(t), nothing), x)), X)
    end
    # A smaller `min_obs` admits a true pair that shares 8 rows.
    for k in 1:20, t in cutoffs
        X = calendars(k, 0.95, 8)
        @test covariance_blocks(few_rows(t), X) == [1, 2]
        @test covariance_blocks(rebuild_bdc(few_rows(t), PairwiseRows(; min_obs = 5)), X) ==
              [1, 1]
    end
    # The same holds for two assets with the same 8 valid rows. From `min_obs` rows on, their entry
    # reads the rows of a refit, so they link and keep it.
    fast = ExpWeightedCovariance(; min_obs = 4)
    X = listing(1, 0.95, 8, 1.0)
    X[1:392, 1] .= NaN
    for rule in (PairwiseRows, JointRows)
        st = StatedCorrelation(; rho = -0.9, inferred = StatedCorrelation(; rho = 0.4))
        ce = BlockDiagonalCovariance(; ce = fast, links = CorrelationLinks(; t = 0.5),
                                     bcor = rule(; unfitted = st))
        @test covariance_blocks(ce, X) == [1, 2]
        ce = rebuild_bdc(ce, rule(; min_obs = 8, unfitted = st))
        @test covariance_blocks(ce, X) == [1, 1] && cov(ce, X) == cov(fast, X)
        # Inside a block, the 8 equal rows are an unfitted pair like any other.
        smp = BDC.shared_row_sample(ExpWeightedCovariance(), X, nothing, nothing, (;))
        R = cor(fast, X)
        inner, _ = BDC.refit_estimator(fast, 1:400, CountOf(10))
        L = BDC.link_correlation(rule(; unfitted = st), CorrelationLinks(), inner, R, smp,
                                 1:2)
        @test isnan(L[1, 2]) && isnan(L[2, 1])
        B = BDC.block_correlation(rule(; unfitted = st), inner, R, L, smp, 1:2)
        @test B == [1 0.4; 0.4 1]
    end
    # A pair whose own fit gives no correlation makes no link, also at a cutoff of zero.
    X = listing(1, 0.95, 80, 1.0)
    X[321:400, 1] .= 0.0
    @test !iszero(cov(ew, X)[1, 2])
    @test covariance_blocks(few_rows(0), X) == [1, 2]
    @test covariance_blocks(rebuild_bdc(few_rows(0), nothing), X) == [1, 1]
    # A third asset that links both brings the pair into one block, and the pair takes the rule of
    # the inferred pairs there.
    X = [X [X[1:320, 1]; X[321:400, 2]]]
    links = CorrelationLinks(; linkage = SingleLinkage(), t = 0.2)
    r = cor(ew, X)[1, 2]
    for (u, want) in ((KeepInnerEntry(), r), (StatedCorrelation(; rho = 0.9), r),
                      (StatedCorrelation(; rho = 0.9, inferred = StatedCorrelation(; rho = 0.5)), 0.5))
        ce = BlockDiagonalCovariance(; links = links, bcor = PairwiseRows(; unfitted = u),
                                     pdm = nothing)
        @test covariance_blocks(ce, X) == [1, 1, 1]
        @test cor(ce, X)[1, 2] ≈ want
    end
    # A chain of links can put a pair with 8 shared rows in one block. It takes the entry of the
    # inner estimator there, and no stated number. Complete linkage keeps the pair apart.
    X = calendars(2, 0.95, 8)
    X = [X 0.01 * sum(x -> ifelse(isnan(x), 0.0, x), 100 * X; dims = 2)]
    S0 = cov(ew, X)
    r = S0[1, 2] / sqrt(S0[1, 1] * S0[2, 2])
    for rule in (KeepInnerEntry(), StatedCorrelation(; rho = -0.5))
        links = CorrelationLinks(; linkage = SingleLinkage(), t = 0.5)
        ce = BlockDiagonalCovariance(; links = links,
                                     bcor = PairwiseRows(; unfitted = rule), pdm = nothing)
        @test covariance_blocks(ce, X) == [1, 1, 1]
        S = cov(ce, X)
        @test S[1, 2] / sqrt(S[1, 1] * S[2, 2]) ≈ clamp(r, -1, 1)
        @test issymmetric(S)
    end
    @test !allequal(covariance_blocks(few_rows(0.5), X)[1:2])
    # The entry that a pair with no refit keeps is the one that the inner estimator states, under
    # each rule of its variances. A refit reads shared rows alone, so the rule does not move it.
    X = calendars(1, 0.6, 8; v = 3.0)
    keep = map((ew, own_rows)) do inner
        local S0, ce, r
        S0 = cov(inner, X)
        ce = BlockDiagonalCovariance(; ce = inner, links = nothing, min_group_cor = nothing,
                                     pdm = nothing)
        r = cor(ce, X; groups = [1, 1])[1, 2]
        @test r ≈ clamp(S0[1, 2] / sqrt(S0[1, 1] * S0[2, 2]), -1, 1)
        return r
    end
    @test !isapprox(keep[1], keep[2]; atol = 0.01)
    Y = listing(1, 0.6, 45, 3.0)
    fits = map((ew, own_rows)) do inner
        return cor(BlockDiagonalCovariance(; ce = inner, links = nothing), Y;
                   groups = [1, 1])[1, 2]
    end
    @test fits[1] ≈ fits[2] ≈ bdc_refit(ew, Y, 356:400, 1:2)[1, 2]
    # Under `PreCentred` the default entry is a refit already. With an estimated location it is not.
    pre = ExpWeightedCovariance(; centring = PreCentred())
    @test cor(pre, Y)[1, 2] ≈ bdc_refit(pre, Y, 356:400, 1:2)[1, 2]
    @test !isapprox(cor(ew, Y)[1, 2], fits[1]; atol = 1e-4)
    # One shared row gives the default entry a size of one, and `StatedCorrelation` replaces it.
    X = calendars(1, 0.0, 1)
    @test abs(cor(ew, X)[1, 2]) ≈ 1 && abs(cor(own_rows, X)[1, 2]) < 0.9
    for (rule, want) in
        ((KeepInnerEntry(), cor(ew, X)[1, 2]), (StatedCorrelation(; rho = 0.3), 0.3))
        ce = BlockDiagonalCovariance(; links = nothing, min_group_cor = nothing,
                                     pdm = nothing, bcor = PairwiseRows(; unfitted = rule))
        @test cor(ce, X; groups = [1, 1])[1, 2] ≈ want
    end
    # In a Known Group the pair holds that entry to the last bit.
    X = calendars(1, 0.95, 8)
    X[393:400, 2] = 0.7 * X[393:400, 1]
    X[393:400, 1] .*= 0.7
    S0 = cov(ew, X)
    r = S0[1, 2] / sqrt(S0[1, 1] * S0[2, 2])
    @test length(bdc_shared(X, 1, 2)) == 8 && 0.05 < abs(r) < 1
    ce = few_rows(abs(r) / 2)
    @test covariance_blocks(ce, X) == [1, 2]
    @test cov(BlockDiagonalCovariance(; min_group_cor = nothing), X; groups = [1, 1]) == S0
end

@testset "15. The shared rows are rows that the inner estimator reads" begin
    decay = Covariance(; cvg = CoveragePolicy())
    expire = Covariance(; cvg = CoveragePolicy(; delist = ExpireCoverage(; after = 3)))
    reset = Covariance(; cvg = CoveragePolicy(; delist = ResetCoverage()))
    ew = ExpWeightedCovariance()
    for (ce, flag) in ((decay, false), (expire, false), (reset, true), (ew, true),
                       (RegimeAdjustedExpWeightedCovariance(), true), (Covariance(), true),
                       (BDCGap(true), true),
                       (Covariance(; cvg = CoveragePolicy(; delist = BDCKeepHistory())), true))
        # Each wrapper answers for its inner estimator, also at a second level.
        for w in (identity, c -> WindowedCovariance(; ce = c),
                  c -> PortfolioOptimisersCovariance(; ce = c),
                  c -> CorrelationCovariance(; ce = c), c -> GeneralCovariance(; ce = c),
                  c -> ImpliedVolatility(; ce = c, ppy = 252),
                  c -> GeodesicShrinkageCovariance(; ce = c),
                  c -> ThresholdedCovariance(; ce = c), c -> GraphicalLassoCovariance(; ce = c),
                  c -> BlockDiagonalCovariance(; ce = c),
                  c -> PortfolioOptimisersCovariance(; ce = WindowedCovariance(; ce = c)))
            @test BDC.restarts_history(w(ce)) === flag
        end
    end
    @test BDC.restarts_history(SimpleVariance(; cvg = CoveragePolicy())) === false
    @test BDC.restarts_history(WindowedVariance(; ve = SimpleVariance())) === true
    # An estimator of another package has no answer of its own.
    @test BDC.restarts_history(StatsBase.SimpleCovariance()) === true

    # Two assets that are inactive in the rows 101 to 110. They move together before, and are
    # independent after.
    rng = StableRNG(15)
    T = 200
    x = randn(rng, T)
    y = [x[1:110] .+ 0.3 * randn(rng, 110); randn(rng, 90)]
    X = 0.01 * [x y]
    A = trues(T, 2)
    A[101:110, :] .= false
    old, new = [1:100; 111:T], collect(111:T)
    @test cor(X[old, :])[1, 2] > cor(X[new, :])[1, 2] + 0.3
    wrap = (identity, c -> PortfolioOptimisersCovariance(; ce = c),
            c -> WindowedCovariance(; ce = c, window = 1:T))
    pnl = AssetPanel(; amsk = A, emsk = A)
    for (inner, rows) in ((decay, old), (expire, old), (reset, new), (ew, new)), w in wrap
        ce = BlockDiagonalCovariance(; ce = w(inner), links = nothing,
                                     min_group_cor = nothing, pdm = nothing)
        fit(Z, bcor) = cor(rebuild_bdc(ce, bcor), Z, pnl; groups = [1, 1])[1, 2]
        for bcor in (PairwiseRows(), JointRows(), nothing)
            @test fit(X, bcor) ≈ bdc_refit(inner, X, rows, 1:2)[1, 2]
        end
        # One holiday of one asset makes a refit, and takes that row alone.
        Y = copy(X)
        Y[150, 1] = NaN
        for bcor in (PairwiseRows(), JointRows())
            @test fit(Y, bcor) ≈ bdc_refit(inner, X, setdiff(rows, 150), 1:2)[1, 2]
        end
    end
    # The marks of the sample, and the count that a cutoff reads.
    smp = BDC.shared_row_sample(decay, X, A, nothing, (;))
    @test findall(smp.V[:, 1]) == old
    @test BDC.link_count(SharedRowCount(), decay, smp, 1, 2) == 190
    smp = BDC.shared_row_sample(reset, X, A, nothing, (;))
    @test findall(smp.V[:, 1]) == new
    @test BDC.link_count(SharedRowCount(), reset, smp, 1, 2) == 90

    # A Panel Field that changes with time has no label at an inactive cell. The rows of the pair
    # are still those of a vector of codes, and a label that differs at an active row cuts them.
    # `off` holds the inactive rows, and asset 2 has another label in the rows `1:b`.
    function field_panel(off, b)
        on = trues(T, 2)
        on[off, :] .= false
        codes = ones(Int, T, 2)
        codes[1:b, 2] .= 2
        f = CategoricalPanelField(; name = "issuer", levels = ["a", "b"], codes = codes)
        return AssetPanel(; pf = [f], amsk = on, emsk = on)
    end
    for (inner, keeps) in ((decay, true), (expire, true), (reset, false), (ew, false)),
        (off, b) in ((101:110, 0), (101:110, 50), (101:110, 100), (193:193, 0))

        # Seven rows after a restart are too few for a variance.
        if !keeps && off == 193:193
            continue
        end
        # The rows that the inner estimator reads, from the first one with the common label.
        rows = keeps ? setdiff(1:T, off) : collect((last(off) + 1):T)
        filter!(>(b), rows)
        r = bdc_refit(inner, X, rows, 1:2)[1, 2]
        p = field_panel(off, b)
        for w in wrap, rule in (PairwiseRows, JointRows)
            # An unfitted pair would take the stated number.
            ce = BlockDiagonalCovariance(; ce = w(inner), group = "issuer", links = nothing,
                                         min_group_cor = nothing, pdm = nothing,
                                         bcor = rule(;
                                                     unfitted = StatedCorrelation(;
                                                                                  rho = 0.9)))
            @test cor(ce, X, p)[1, 2] ≈ r
            # The codes of a caller with `0` at the inactive rows agree, and so does a vector of
            # codes where the label does not change.
            G = BDC.panel_group_codes(only(p.pf), p.amsk)
            @test cor(ce, X, p; groups = G)[1, 2] ≈ r
            @test b != 0 || cor(ce, X, p; groups = [1, 1])[1, 2] ≈ r
        end
    end
    # One inactive row near the end takes no shared row away but itself.
    p = field_panel(193:193, 0)
    smp = BDC.shared_row_sample(decay, X, p.amsk,
                                BDC.known_groups("issuer", nothing, p, p.amsk, T, 2), (;))
    @test BDC.shares_every_row(smp, 1, 2) && BDC.shared_rows!(falses(T), smp, 1, 2) == 199
end

@testset "16. A block with no joint fit judges each pair on its own shared rows" begin
    # Asset 1 has the last 12 rows, asset 3 is flat there, and asset 4 has 5 rows.
    rng = StableRNG(16)
    X = bdc_returns(rng, 100, [1, 1, 1, 1]; e = 0.8)
    X[1:88, 1] .= NaN
    X[89:100, 3] .= 0
    X[1:95, 4] .= NaN
    cv = Covariance(; cvg = CoveragePolicy())
    keep = cor(cv, X)
    @test abs(keep[1, 3]) < 1e-12
    st = StatedCorrelation(; rho = 0.9)
    block(rule, u; ce = cv, weak = 0.2, kw...) = BlockDiagonalCovariance(; ce = ce,
                                                                         links = nothing,
                                                                         min_group_cor = weak,
                                                                         pdm = nothing,
                                                                         bcor = rule(;
                                                                                     unfitted = u,
                                                                                     kw...))
    # The joint fit of three assets is not finite, and four assets share too few rows. In each
    # case the pair (1, 3) takes the number, and a pair with a fit of its own keeps its entry.
    for N in (3, 4)
        Y, g = X[:, 1:N], ones(Int, N)
        S = @test_logs cov(block(JointRows, st), Y; groups = g)
        R = S ./ sqrt.(diag(S) .* diag(S)')
        @test R[1, 3] ≈ 0.9
        @test R[1, 2] ≈ keep[1, 2] && R[2, 3] ≈ keep[2, 3]
        @test N == 3 || R[1:3, 4] ≈ fill(0.9, 3)
        # The rule of each pair gives the number to the same pairs.
        P = cor(block(PairwiseRows, st), Y; groups = g)
        @test P[1, 3] ≈ 0.9 && (N == 3 || P[1:3, 4] ≈ fill(0.9, 3))
        # `KeepInnerEntry` keeps the zero, and the check of `min_group_cor` names the group.
        K = @test_logs (:warn, r"below 0.2: 1\.") cov(block(JointRows, KeepInnerEntry()), Y;
                                                      groups = g)
        @test abs(K[1, 3]) < 1e-12
    end
    # A pair with no entry of the inner estimator is no measured zero.
    X = bdc_returns(rng, 50, [1, 1, 1]; e = 0.8)
    g = [1, 1, 1]
    for rule in (PairwiseRows, JointRows)
        # The estimator gives the pair no number in a refit either.
        R = @test_logs cor(block(rule, st; ce = BDCGap(false)), X[:, 1:2]; groups = [1, 1])
        @test R[1, 2] ≈ 0.9
        S = cov(block(rule, KeepInnerEntry(); ce = BDCGap(false), weak = nothing),
                X[:, 1:2]; groups = [1, 1])
        @test iszero(S[1, 2]) && all(isfinite, S)
    end
    # A refit of the pair alone gives its correlation, so no rule for an unfitted pair acts.
    for u in (st, KeepInnerEntry())
        R = cor(block(PairwiseRows, u; ce = BDCGap(true)), X; groups = g)
        @test R ≈ cor(X)
    end
    # The joint fit holds the pair with no entry again, so the pair takes the rule.
    R = cor(block(JointRows, st; ce = BDCGap(true)), X; groups = g)
    @test R[1, 2] ≈ 0.9 && R[1:2, 3] ≈ cor(X)[1:2, 3]
    # `bcor = nothing` runs no refit, so the pair takes zero.
    c = block(PairwiseRows, st; ce = BDCGap(true), weak = nothing)
    @test iszero(cov(rebuild_bdc(c, nothing), X; groups = g)[1, 2])
    # An estimator of the library: two assets that share one row have no covariance.
    X = bdc_returns(rng, 40, [1, 1])
    X[1:19, 1] .= NaN
    X[21:40, 2] .= NaN
    lone = Covariance(; cvg = CoveragePolicy(; peel = nothing))
    @test isnan(cov(lone, X)[1, 2]) && all(isfinite, diag(cov(lone, X)))
    for rule in (PairwiseRows, JointRows)
        c = block(rule, st; ce = lone, min_obs = 1)
        @test cor(c, X; groups = [1, 1])[1, 2] ≈ 0.9
        c = block(rule, KeepInnerEntry(); ce = lone, min_obs = 1, weak = nothing)
        @test iszero(cov(c, X; groups = [1, 1])[1, 2])
    end
end

@testset "17. The kept entry reads the shared rows, or the two whole histories" begin
    rng = StableRNG(17)
    T = 200
    X = bdc_returns(rng, T, [1, 1])
    # Asset 1 is three times more volatile before asset 2 lists.
    X[1:170, 1] .*= 3
    X[1:170, 2] .= NaN
    function entry(X, rule, alg = FullDeviation())
        inner = Covariance(; deviation = alg, cvg = CoveragePolicy(; pair_variance = rule))
        # 30 shared rows are fewer than `min_obs`, so the pair takes the rule `KeepInnerEntry()`.
        ce = BlockDiagonalCovariance(; ce = inner, links = nothing, min_group_cor = nothing,
                                     pdm = nothing, bcor = PairwiseRows(; min_obs = 31))
        return cor(ce, X; groups = [1, 1])[1, 2]
    end
    fit = cor(X[171:T, :])[1, 2]
    @test entry(X, SharedRowVariance()) ≈ fit
    @test entry(X, OwnRowVariance()) < fit - 0.3
    # A `DownsideDeviation` centres each asset on the mean of its own history, so its entry is not equal
    # to a refit, and it still reads no variance from before the listing.
    semi = Covariance(; deviation = DownsideDeviation(), cvg = CoveragePolicy())
    refit = bdc_refit(semi, X, 171:T, 1:2)[1, 2]
    r = entry(X, SharedRowVariance(), DownsideDeviation())
    @test !isapprox(r, refit; atol = 1e-8)
    @test abs(r - refit) < abs(entry(X, OwnRowVariance(), DownsideDeviation()) - refit)
    # Two shared rows give an entry of one in size.
    X = bdc_returns(rng, T, [1, 2])
    X[102:T, 1] .= NaN
    X[1:99, 2] .= NaN
    @test abs(entry(X, SharedRowVariance())) ≈ 1
    @test abs(entry(X, OwnRowVariance())) < 0.9
end

@testset "18. The labels read the active mask of the fit" begin
    rng = StableRNG(18)
    T = 200
    X = bdc_returns(rng, T, [1, 1])
    X[1:110, 2] .= 0.01 * randn(rng, 110)       # one factor after row 110 alone
    all_on, gap, shut = trues(T, 2), trues(T, 2), trues(T, 2)
    gap[101:110, :] .= false
    shut[T, :] .= false
    f = CategoricalPanelField(; name = "issuer", levels = ["a"], codes = ones(Int, T, 2))
    panel(on) = AssetPanel(; pf = [f], amsk = on, emsk = on)
    for inner in (Covariance(; cvg = CoveragePolicy()), ExpWeightedCovariance())
        ce = BlockDiagonalCovariance(; ce = inner, group = "issuer", links = nothing,
                                     min_group_cor = nothing, pdm = nothing)
        # The keyword opens the rows that the panel closes, so the pair has its 200 rows.
        S = cov(ce, X, panel(gap); amsk = all_on)
        @test S ≈ cov(ce, X; groups = [1, 1])
        @test !isapprox(cor(ce, X, panel(gap); amsk = all_on)[1, 2],
                        bdc_refit(inner, X, 111:T, 1:2)[1, 2]; atol = 1e-3)
        @test cov(ce, collect(X'), panel(gap); dims = 2, amsk = collect(all_on')) ≈ S
        # The keyword closes rows that the panel leaves open.
        @test cov(ce, X, panel(all_on); amsk = gap) ≈ cov(ce, X, panel(gap))
        # The keyword opens the last row, which is the one that states the groups.
        @test covariance_blocks(ce, X, panel(shut); amsk = all_on) == [1, 1]
        @test_throws ArgumentError covariance_blocks(ce, X, panel(all_on); amsk = shut)
        for (on, kw, ans) in ((shut, all_on, true), (all_on, shut, false)),
            (d, Z, K) in ((1, X, kw), (2, collect(X'), collect(kw')))

            @test BDC.covers_an_asset(ce, Z, panel(on); dims = d, amsk = K) == ans
        end
        # A row of a variance series asks for the groups under the same mask.
        w = PortfolioOptimisersCovariance(; ce = ce)
        V = BDC.variance_series(w, X, panel(shut); amsk = all_on)
        @test V[T, :] ≈ diag(cov(w, X, panel(shut); amsk = all_on))
    end
    # A label that no observation supports is lost at an open cell, and not at a closed one.
    f = CategoricalPanelField(; name = "issuer", levels = ["a"], codes = ones(Int, T, 2),
                              omsk = repeat(Bool[1 0], T))
    ce = BlockDiagonalCovariance(; group = "issuer", links = nothing,
                                 min_group_cor = nothing)
    @test_logs (:warn, r"1 asset\(s\).*column\(s\) 2\.") cov(ce, X, panel(shut);
                                                             amsk = all_on)
    shut[T, 1] = true
    @test_logs cov(ce, X, panel(all_on); amsk = shut)
    # A mask of another size is refused before a label reads it.
    @test_throws DimensionMismatch BDC.fit_active_mask(trues(T - 1, 2), panel(all_on),
                                                       (T, 2), 1)
    @test_throws DimensionMismatch BDC.covers_an_asset(ce, X, panel(all_on);
                                                       amsk = trues(T - 1, 2))
    @test_throws DimensionMismatch BDC.known_groups("issuer", nothing, panel(all_on),
                                                    trues(T - 1, 2), T - 1, 2)
end

@testset "19. `Online` over an estimator that names a group" begin
    rng = StableRNG(19)
    T = 120
    X = bdc_returns(rng, T, [1, 1, 2, 2])
    A = trues(T, 4)
    A[1:20, 3] .= false
    M = Matrix{Union{Missing, String}}(repeat(["b" "b" "a" "a"], T))
    M[1:50, 2] .= "c"                           # asset 2 joins the group of asset 1 at row 51
    pnl = asset_panel([CategoricalPanelInput(; name = "issuer", vals = M,
                                             fill = ForwardPanelFill(; val = "none"))];
                      amsk = A, emsk = A)
    nx = ["A", "B", "C", "D"]
    cut(rows) = BDC.windowed_panel(pnl, rows)
    data(rows) = ReturnsResult(; nx = nx, X = X[rows, :], pnl = cut(rows))
    ce = BlockDiagonalCovariance(; group = "issuer", links = nothing,
                                 min_group_cor = nothing)
    fold(o, steps...) = foldl((o, rows) -> partial_fit!(o, data(rows)), steps; init = o)
    lasso(s) = GraphicalLassoCovariance(; ce = ce, strength = s)
    for est in
        (ce, PortfolioOptimisersCovariance(; ce = ce), lasso(FixedStrength(; gamma = 0.1)),
         lasso(CrossValidatedStrength())), cap in (nothing, 80)

        o = BDC.update_online_estimator(Online(est; max_history = cap))
        o = fold(o, 1:60, 61:100, 101:T)
        rows = isnothing(cap) ? (1:T) : ((T - cap + 1):T)
        @test cov(o) ≈ cov(est, X[rows, :], cut(rows))
        @test cor(o) ≈ cor(est, X[rows, :], cut(rows))
        @test vec(var(o)) ≈ vec(var(est, X[rows, :], cut(rows)))
        # A cross-validated strength of a graphical lasso can remove the pair.
        if !isa(est, GraphicalLassoCovariance)
            @test !iszero(cov(o)[1, 2])
        end
        # The keyword takes the place of the field.
        @test cov(o; groups = [0, 1, 1, 0]) ≈
              cov(est, X[rows, :], cut(rows); groups = [0, 1, 1, 0])
    end
    # One observation is a panel of one row.
    o = fold(BDC.update_online_estimator(Online(ce)), 1:(T - 1))
    o = partial_fit!(o, X[T, :]; amsk = A[T, :], emsk = A[T, :], panel_fields = cut(T:T).pf)
    @test cov(o) ≈ cov(ce, X, pnl)
    # A prior over the estimator answers the batch fit too, from a buffer and from its carry.
    want = prior(EmpiricalPrior(; ce = ce), data(1:T)).sigma
    for pe in (BDC.update_online_estimator(Online(EmpiricalPrior(; ce = ce))),
               EmpiricalPrior(; ce = ce))
        @test prior(fold(pe, 1:60, 61:T)).sigma ≈ want
    end
    # The fold loop of an evaluation threads the fields, so its two schemes agree.
    b = covariance_forecast_evaluation(ce, data(1:T),
                                       IndexWalkForward(80, 10; expand_train = true))
    s = covariance_forecast_evaluation(Online(ce), data(1:T),
                                       OnlineIndexWalkForward(80, 10))
    @test b.n_valid == s.n_valid && b.qlike ≈ s.qlike && b.frobenius ≈ s.frobenius
    # An estimator that reads no field records none, and the step refuses the field.
    @test_throws ArgumentError fold(BDC.update_online_estimator(Online(ExpWeightedCovariance())),
                                    1:60)
    # With no panel, the codes of the caller give the groups.
    o = partial_fit!(BDC.update_online_estimator(Online(ce)), X)
    @test cov(o; groups = [1, 1, 2, 2]) ≈ cov(ce, X; groups = [1, 1, 2, 2])
    @test_throws ArgumentError cov(o)
    @test BDC.reads_panel_fields(ce) && !BDC.reads_panel_fields(BlockDiagonalCovariance())
    @test BDC.reads_panel_fields(GeodesicShrinkageCovariance(; ce = ce))
end

@testset "20. A series and a fold with Known Groups and no Asset Panel" begin
    rng = StableRNG(20)
    T = 120
    X = bdc_returns(rng, T, [1, 1, 2, 2])
    gapped = copy(X)
    gapped[1:5, 2] .= NaN
    ce = BlockDiagonalCovariance(; ce = Covariance(), links = nothing,
                                 min_group_cor = nothing)
    # A row of the series reduces to the Coverage Universe of its window, as `var` does.
    lasso = GraphicalLassoCovariance(; ce = ce, penalty = FullMatrixPenalty())
    H = repeat([1 1 2 2], T)
    for est in (lasso, GeodesicShrinkageCovariance(; ce = ce)), groups in ([1, 1, 2, 2], H)
        V = BDC.variance_series(est, gapped, nothing; groups = groups)
        for t in (30, T)
            g = isa(groups, AbstractMatrix) ? groups[1:t, :] : groups
            @test isapprox(V[t, :], vec(var(est, gapped[1:t, :], nothing; groups = g));
                           nans = true)
        end
        @test isnan(V[T, 2]) && all(isfinite, V[T, [1, 3, 4]])
        W = isa(groups, AbstractMatrix) ? collect(groups') : groups
        @test isapprox(BDC.variance_series(est, collect(gapped'), nothing; dims = 2,
                                           groups = W), V'; nans = true)
    end
    # The test part of the first fold ends at a row at which no asset has a group.
    H[40, :] .= 0
    cv = GraphicalLassoCovariance(; ce = ce,
                                  strength = CrossValidatedStrength(;
                                                                    cv = KFold(;
                                                                               n_folds = 3)))
    fit = BDC.graphical_lasso(cv, X; groups = H)
    on = AssetPanel(; amsk = trues(T, 4), emsk = trues(T, 4))
    @test fit.sigma ≈ BDC.graphical_lasso(cv, X, on; groups = H).sigma
end

@testset "21. A wrapper turns each matrix keyword of a call with `dims = 2`" begin
    rng = StableRNG(21)
    # A square sample, so a matrix that is not turned gives an answer of the wrong one.
    T = 40
    X = bdc_returns(rng, T, repeat([1, 2]; inner = 20))
    X = X[:, 1:T]
    H = [iseven(j) ? 1 : 2 for t in 1:T, j in 1:T]
    H[1:20, 3] .= 3
    A = trues(T, T)
    A[1:10, 5] .= false
    ce = BlockDiagonalCovariance(; ce = Covariance(; cvg = CoveragePolicy()),
                                 links = nothing, min_group_cor = nothing)
    on = AssetPanel(; amsk = trues(T, T), emsk = trues(T, T))
    iv = 0.1 .+ rand(rng, T, T)
    turn(k) = map(v -> isa(v, AbstractMatrix) ? permutedims(v) : v, k)
    for (est, kw) in ((PortfolioOptimisersCovariance(; ce = ce), (; groups = H, amsk = A)),
                      (GeodesicShrinkageCovariance(; ce = ce), (; groups = H, amsk = A)),
                      (ThresholdedCovariance(; ce = ce), (; groups = H, amsk = A)),
                      (GraphicalLassoCovariance(; ce = ce), (; groups = H, amsk = A)),
                      (ImpliedVolatility(; ce = ce, predictor = ImpliedVolatilityPremium(), ppy = 252),
                       (; groups = H, iv = iv, ivpa = 1.2)))
        Z = haskey(kw, :iv) ? X : ifelse.(A, X, NaN)
        for f in (cov, cor)
            @test isapprox(f(est, permutedims(Z); dims = 2, turn(kw)...), f(est, Z; kw...);
                           nans = true)
            S = f(est, Z, on; kw...)
            @test isapprox(f(est, permutedims(Z), on; dims = 2, turn(kw)...), S;
                           nans = true)
            # The codes separate the first two assets, and the turned codes join them.
            @test abs(S[1, 2]) < 1e-12
        end
        V = BDC.variance_series(est, Z, on; kw...)
        @test isapprox(BDC.variance_series(est, permutedims(Z), on; dims = 2, turn(kw)...),
                       permutedims(V); nans = true)
        @test isapprox(V[T, :], vec(var(est, Z, on; kw...)); nans = true)
    end
    # A centre that is not the mean of the sample, so the result reads it.
    m = randn(rng, 1, T) ./ 50
    ce = ImpliedVolatility(; ce = Covariance(), predictor = ImpliedVolatilityPremium(),
                           ppy = 252)
    for f in (cov, cor), p in ((), (on,))
        S = f(ce, X, p...; mean = m, iv = iv, ivpa = 1.2)
        @test f(ce, permutedims(X), p...; dims = 2, mean = permutedims(m),
                iv = permutedims(iv), ivpa = 1.2) ≈ S
        @test !(f(ce, X, p...; iv = iv, ivpa = 1.2) ≈ S)
    end
    # Each row of a series reads the centre in the orientation of the returns.
    Y, c = X[1:20, 1:4], m[:, 1:4]
    ce = Covariance()
    for est in (ce, PortfolioOptimisersCovariance(; ce = ce),
                GeodesicShrinkageCovariance(; ce = ce),
                GraphicalLassoCovariance(; ce = ce, penalty = FullMatrixPenalty(),
                                         strength = FixedStrength(; gamma = 0.1)))
        V = BDC.variance_series(est, Y, nothing; mean = c)
        @test V[20, :] ≈ vec(var(est, Y, nothing; mean = c))
        @test !(V[20, :] ≈ vec(var(est, Y, nothing)))
        for centre in (permutedims(c), vec(c))
            @test isapprox(BDC.variance_series(est, permutedims(Y), nothing; dims = 2,
                                               mean = centre), permutedims(V); nans = true)
        end
    end
end

@testset "22. An implied volatility over Known Groups with an asset outside the fit" begin
    rng = StableRNG(22)
    T = 120
    X = bdc_returns(rng, T, [1, 1, 2, 2])
    iv = 0.1 .+ rand(rng, T, 4)
    ivpa = [1.1, 1.2, 1.3, 1.4]
    keep = [1, 3, 4]
    Xg, ivg = copy(X), copy(iv)
    Xg[5, 2] = NaN
    ivg[7, 2] = NaN
    ce = BlockDiagonalCovariance(; ce = Covariance(), links = nothing,
                                 min_group_cor = nothing)
    ive = ImpliedVolatility(; ce = ce, predictor = ImpliedVolatilityPremium(), ppy = 252)
    H = repeat([1 1 2 2], T)
    H[1:60, 4] .= 3
    for est in (ive, PortfolioOptimisersCovariance(; ce = ive)),
        groups in ([1, 1, 2, 2], H), (Z, S) in ((Xg, iv), (X, ivg))

        cols(g, c) = isa(g, AbstractMatrix) ? g[:, c] : g[c]
        turn(g) = isa(g, AbstractMatrix) ? permutedims(g) : g
        for f in (cov, cor)
            want = f(est, X[:, keep]; groups = cols(groups, keep), iv = iv[:, keep],
                     ivpa = ivpa[keep])
            @test !iszero(want[2, 3]) && iszero(want[1, 2])
            got = f(est, Z, nothing; groups = groups, iv = S, ivpa = ivpa)
            @test got[keep, keep] ≈ want && all(isnan, got[2, :])
            @test isapprox(f(est, permutedims(Z), nothing; dims = 2, groups = turn(groups),
                             iv = permutedims(S), ivpa = ivpa), got; nans = true)
        end
        # The first row of a composite has no finite correlation, and it raises (#3031).
        if isa(est, PortfolioOptimisersCovariance)
            continue
        end
        # Each row of the series cuts the codes and the implied volatilities to its window.
        V = BDC.variance_series(est, Z, nothing; groups = groups, iv = S, ivpa = ivpa)
        for t in (100, T)
            g = isa(groups, AbstractMatrix) ? groups[1:t, :] : groups
            @test isapprox(V[t, :],
                           vec(var(est, Z[1:t, :], nothing; groups = g, iv = S[1:t, :],
                                   ivpa = ivpa)); nans = true)
        end
        @test isnan(V[T, 2]) && all(isfinite, V[T, keep])
    end
    # The series reads the implied volatilities with no codes too.
    est = ImpliedVolatility(; ce = Covariance(), predictor = ImpliedVolatilityPremium(),
                            ppy = 252)
    V = BDC.variance_series(est, Xg, nothing; iv = iv, ivpa = ivpa)
    @test V[T, keep] ≈ vec(var(est, X[:, keep]; iv = iv[:, keep], ivpa = ivpa[keep])) &&
          isnan(V[T, 2])
    # A regression needs 100 rows by default, so the first row of its series raises.
    est = ImpliedVolatility(; ce = Covariance(), ppy = 252)
    @test_throws DomainError BDC.variance_series(est, X, nothing; iv = iv)
end

@testset "23. A wrapper turns each keyword that has the axes of the returns" begin
    rng = StableRNG(23)
    # A square sample, so no check of a size can hide a keyword that is not turned.
    T = 12
    X = 0.01 * randn(rng, T, T)
    A, B = trues(T, T), trues(T, T)
    A[1:3, 5] .= false
    B[1:4, 2] .= false
    kw = (; amsk = A, emsk = B, iv = 0.1 .+ rand(rng, T, T), groups = rand(rng, 1:3, T, T),
          E = randn(rng, T, T), mean = randn(rng, 1, T))
    on = AssetPanel(; amsk = trues(T, T), emsk = trues(T, T))
    rec = BDCRecord(Ref{NamedTuple}((;)))
    for est in
        (PortfolioOptimisersCovariance(; ce = rec), GeodesicShrinkageCovariance(; ce = rec),
         GraphicalLassoCovariance(; ce = rec, strength = FixedStrength(; gamma = 0.1)),
         ImpliedVolatility(; ce = rec, predictor = ImpliedVolatilityPremium(), ppy = 252)),
        f in (cov, cor), p in ((), (on,)), centre in (permutedims(kw.mean), vec(kw.mean))

        # An `ImpliedVolatility` reads the mask itself beside a panel, and drops the asset.
        own = isa(est, ImpliedVolatility) && !isempty(p)
        want = own ? Base.structdiff(kw, NamedTuple{(:amsk,)}) : kw
        rec.kw[] = (;)
        f(est, permutedims(X), p...; dims = 2, ivpa = 1.2, map(permutedims, want)...,
          mean = centre)
        for k in keys(want)
            # The name is in the test, so a failure states the keyword.
            @test (k, get(rec.kw[], k, nothing)) == (k, want[k])
        end
    end
end

@testset "24. Codes that no part of the estimator reads" begin
    rng = StableRNG(24)
    T = 40
    X = bdc_returns(rng, T, [1, 1, 2, 2])
    X[1:5, 2] .= NaN
    on = AssetPanel(; amsk = isfinite.(X), emsk = isfinite.(X))
    ce = Covariance()
    # The first two composites fold, and the others refit each row.
    for est in (PortfolioOptimisersCovariance(; ce = Covariance(; cvg = CoveragePolicy())),
                PortfolioOptimisersCovariance(; ce = ExpWeightedCovariance(; min_obs = 5)),
                PortfolioOptimisersCovariance(; ce = ce), GeodesicShrinkageCovariance(; ce = ce),
                GraphicalLassoCovariance(; ce = ce, penalty = FullMatrixPenalty(),
                                         strength = FixedStrength(; gamma = 0.1))),
        groups in (nothing, [1, 1, 2, 2], repeat([1 1 2 2], T))

        V = BDC.variance_series(est, X, on)
        @test isapprox(BDC.variance_series(est, X, on; groups = groups), V; nans = true)
        @test isapprox(V[T, :], vec(var(est, X, on; groups = groups)); nans = true)
        if BDC.reads_active_mask(est)
            @test isapprox(BDC.variance_series(est, X; groups = groups),
                           BDC.variance_series(est, X); nans = true)
        end
    end
end
