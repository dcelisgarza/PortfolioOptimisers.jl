#=
The average correlation of a block for a pair with too few shared rows (#3065).

The reference of each check is a direct computation in this file: the mean or the median of the
correlations of the fitted pairs, each from `Statistics.cor` or from the rule `KeepInnerEntry`,
which moves no fitted pair.
=#
const BAC = PortfolioOptimisers

bac_off(R) = [R[i, j] for j in axes(R, 2) for i in 1:(j - 1)]
# Returns of `N` assets whose true correlation is `rho` at each pair.
function bac_returns(rng, T, N, rho)
    return 0.01 * (sqrt(rho) * randn(rng, T) .+ sqrt(1 - rho) * randn(rng, T, N))
end
# One Known Group, no link and no repair, so that a test reads the numbers of the rule.
function bac_block(bcor; ce = Covariance(; cvg = CoveragePolicy()), links = nothing,
                   weak = nothing, pdm = nothing)
    return BlockDiagonalCovariance(; ce = ce, links = links, bcor = bcor, pdm = pdm,
                                   min_group_cor = weak)
end

@testset "1. The constructor, and the verb of one pair" begin
    u = BlockAverageCorrelation()
    @test u.measure === MeanValue() && u.unfitted === KeepInnerEntry()
    @test_throws ArgumentError BlockAverageCorrelation(; unfitted = u)
    # A number is the rule `StatedCorrelation`.
    @test_throws TypeError BlockAverageCorrelation(; measure = 0.5)
    # The verb reads one pair, so it has no number for a rule that reads the block.
    st = StatedCorrelation(; rho = 0.9, inferred = u)
    for rule in (u, st), known in (true, false)
        @test BAC.unfitted_correlation(rule, 0.3f0, known) === NaN32
    end
    # With the average, each rule gives its number in the type of the entry.
    f = BAC.block_unfitted_correlation
    @test f(u, 0.4, 0.3f0, true) === f(u, 0.4, 0.3f0, false) === 0.4f0
    @test f(st, 0.4, 0.3f0, true) === 0.9f0 && f(st, 0.4, 0.3f0, false) === 0.4f0
    # Without one, the inner rule does.
    @test f(u, NaN, 0.3, true) === 0.3 && f(st, NaN, 0.3, false) === 0.3
    in9 = BlockAverageCorrelation(; unfitted = StatedCorrelation(; rho = 0.9))
    @test f(in9, NaN, 0.3, true) === 0.9 && f(in9, NaN, 0.3, false) === 0.3
    @test f(in9, 0.4, 0.3, true) === 0.4
    # No pair would read a second average, also inside a stated number.
    @test_throws ArgumentError BlockAverageCorrelation(; unfitted = st)
end

@testset "2. The unfitted pairs take the average, and the fitted pairs do not move" begin
    # The three older assets share four rows, and the fourth asset has two.
    X = [1.0 2 1 NaN; 2 1 3 NaN; 3 4 2 1; 4 3 5 3]
    g = [1, 1, 1, 1]
    r = [0.6, 5.5 / sqrt(43.75), 0.5 / sqrt(43.75)]
    @test bac_off(cor(X[:, 1:3])) ≈ r
    late = CartesianIndex.([1, 2, 3], 4)
    for rule in (PairwiseRows, JointRows)
        keep = cov(bac_block(rule(; min_obs = 3)), X; groups = g)
        for (rho, want) in
            ((MeanValue(), sum(r) / 3), (MedianValue(), 0.6), (maximum, r[2]))
            c = bac_block(rule(; min_obs = 3,
                               unfitted = BlockAverageCorrelation(; measure = rho)))
            S = cov(c, X; groups = g)
            @test S[1:3, 1:3] == keep[1:3, 1:3] && diag(S) == diag(keep)
            @test issymmetric(S)
            @test cor(c, X; groups = g)[late] ≈ fill(want, 3)
            F = cov(c, Float32.(X); groups = g)
            @test eltype(F) === Float32
            @test F ≈ S rtol = 1e-5
        end
        @test !(cor(bac_block(rule(; min_obs = 3)), X; groups = g)[late] ≈
                fill(sum(r) / 3, 3))
        # A reduction outside the interval is no correlation.
        c = bac_block(rule(; min_obs = 3,
                           unfitted = BlockAverageCorrelation(; measure = SumValue())))
        @test_throws DomainError cov(c, X; groups = g)
        # A block with no unfitted pair reduces nothing, and is that of the default.
        for h in (g[1:3], [1, 1, 0])
            @test cov(c, X[:, 1:3]; groups = h) ==
                  cov(bac_block(rule(; min_obs = 3)), X[:, 1:3]; groups = h)
        end
        # A block with no fitted pair takes the inner rule.
        for u in (KeepInnerEntry(), StatedCorrelation(; rho = 0.9))
            c = bac_block(rule(; min_obs = 5,
                               unfitted = BlockAverageCorrelation(; unfitted = u)))
            @test cov(c, X; groups = g) ==
                  cov(bac_block(rule(; min_obs = 5, unfitted = u)), X; groups = g)
        end
        # The default repair runs after the rule.
        c = BlockDiagonalCovariance(; ce = Covariance(; cvg = CoveragePolicy()),
                                    links = nothing, min_group_cor = nothing,
                                    bcor = rule(; min_obs = 3,
                                                unfitted = BlockAverageCorrelation()))
        P = cov(c, X; groups = g)
        @test issymmetric(P) && isposdef(P) && diag(P) == diag(keep)
        # The common correlation of a block reads the same pairs.
        a = CommonCorrelation(;
                              bcor = rule(; min_obs = 3,
                                          unfitted = BlockAverageCorrelation()))
        @test bac_off(cor(bac_block(a), X; groups = g)) ≈ fill(sum(r) / 3, 6)
    end
end

@testset "3. The check of `min_group_cor` reads the fitted pairs" begin
    # Two assets with a correlation of 0.08 over four rows.
    X = [2.0 1; 1 3; 4 2; 3 5]
    g = [1, 1]
    for rule in (PairwiseRows, JointRows)
        u = BlockAverageCorrelation()
        fit = bac_block(rule(; min_obs = 3, unfitted = u); weak = 0.2)
        @test_logs (:warn, r"below 0.2: 1\.") cov(fit, X; groups = g)
        few = bac_block(rule(; min_obs = 5); weak = 0.2)
        @test_logs (:warn, r"below 0.2: 1\.") cov(few, X; groups = g)
        # A block with no fitted pair has no average. The estimate is that of the default rule, so
        # the warning is too.
        few = bac_block(rule(; min_obs = 5, unfitted = u); weak = 0.2)
        @test_logs (:warn, r"below 0.2: 1\.") cov(few, X; groups = g)
        for bcor in (rule(; min_obs = 5), rule(; min_obs = 5, unfitted = u))
            few = bac_block(CommonCorrelation(; bcor = bcor); weak = 0.2)
            @test_logs (:warn, r"below 0.2: 1\.") cov(few, X; groups = g)
        end
        # A stated number is no evidence, at each place that can hold it.
        st = StatedCorrelation(; rho = 0.1)
        for v in (BlockAverageCorrelation(; unfitted = st),
                  StatedCorrelation(; rho = 0.1, inferred = u)),
            bcor in (rule(; min_obs = 5, unfitted = v),
                     CommonCorrelation(; bcor = rule(; min_obs = 5, unfitted = v)))

            few = bac_block(bcor; weak = 0.2)
            S = @test_logs cov(few, X; groups = g)
            @test S[1, 2] ≈ 0.1 * sqrt(S[1, 1] * S[2, 2])
        end
    end
    # The average of the fitted pairs says nothing about the label of an unfitted pair.
    Y = [1.0 2 1 NaN; 2 1 3 NaN; 3 4 2 1; 4 3 5 3]
    c = PairwiseRows(; min_obs = 3,
                     unfitted = BlockAverageCorrelation(; measure = v -> 0.01))
    @test_logs cov(bac_block(c; weak = 0.05), Y; groups = ones(Int, 4))
    @test_logs (:warn, r"below 0.2: 1\.") cov(bac_block(c; weak = 0.2), Y;
                                              groups = ones(Int, 4))
end

@testset "4. Known Groups, inferred pairs and stated numbers in one block" begin
    # Asset 2 has each row, and links assets 1, 3 and 4. Asset 3 shares 4 rows with assets 1 and
    # 4. Single linkage joins them with no link of the pair (1, 3), and (3, 4) is a Known Group.
    rng = StableRNG(3065)
    T = 260
    Z = bac_returns(rng, T, 4, 0.9)
    Z[1:2:(T - 4), [1, 4]] .= NaN
    Z[2:2:(T - 4), 3] .= NaN
    g = [0, 0, 5, 5]
    links = CorrelationLinks(; linkage = SingleLinkage(), t = 0.5)
    fitted = CartesianIndex.([1, 1, 2, 2], [2, 4, 3, 4])
    u = BlockAverageCorrelation()
    for rule in (PairwiseRows, JointRows),
        ce in (Covariance(; cvg = CoveragePolicy()), ExpWeightedCovariance())

        fit(v) = bac_block(rule(; unfitted = v); ce = ce, links = links)
        keep = cor(fit(KeepInnerEntry()), Z; groups = g)
        a = sum(keep[fitted]) / 4
        for (v, known, inferred) in
            ((u, a, a), (StatedCorrelation(; rho = 0.2, inferred = u), 0.2, a),
             (StatedCorrelation(; rho = 0.2), 0.2, keep[1, 3]))
            c = fit(v)
            # The rule moves no link.
            @test covariance_blocks(c, Z; groups = g) == [1, 1, 1, 1]
            R = cor(c, Z; groups = g)
            @test R[3, 4] ≈ known && R[1, 3] ≈ inferred && issymmetric(R)
            @test R[fitted] ≈ keep[fitted]
        end
        # Under complete linkage the pair (1, 3) keeps the units apart, under each rule.
        b = map((KeepInnerEntry(), u)) do v
            c = bac_block(rule(; unfitted = v); ce = ce,
                          links = CorrelationLinks(; t = 0.5))
            covariance_blocks(c, Z; groups = g)
        end
        @test b[1] == b[2] && b[2][1] != b[2][3] == b[2][4]
    end
end

@testset "5. The error at the pairs with few rows" begin
    # Ten assets with one true correlation. Five of them have five rows, and the others 400.
    rng = StableRNG(65)
    g = ones(Int, 10)
    rules = (KeepInnerEntry(), BlockAverageCorrelation())
    e = zeros(2)
    for _ in 1:20
        X = bac_returns(rng, 400, 10, 0.6)
        X[1:395, 6:10] .= NaN
        for (k, v) in enumerate(rules)
            R = cor(bac_block(PairwiseRows(; unfitted = v)), X; groups = g)
            e[k] += sum(abs2, bac_off(R) .- 0.6)
        end
    end
    # The simulation of ADR 0256 gives 0.344 and 0.024.
    rmse = sqrt.(e ./ 900)
    @test 0.2 < rmse[1] < 0.5 && rmse[2] < 0.06
end

@testset "6. A pair that no fit determines is unfitted" begin
    # Asset 1 has the last 12 rows, and asset 3 is flat there.
    X = bac_returns(StableRNG(4), 100, 4, 0.6)
    X[1:88, 1] .= NaN
    X[89:100, 3] .= 0
    X[1:95, 4] .= NaN
    keep = cor(Covariance(; cvg = CoveragePolicy()), X)
    @test abs(keep[1, 3]) < 1e-12 && keep[1, 2] > 0.2 && keep[2, 3] > 0.2
    average(rule) = rule(; unfitted = BlockAverageCorrelation())
    # The joint fit of the first three assets has 12 rows, and it is not finite. Each pair is then
    # judged on its own rows. The pair (2, 3) has 100 of them, so it keeps its correlation.
    Y, g = X[:, 1:3], ones(Int, 3)
    a = (keep[1, 2] + keep[2, 3]) / 2
    @test bac_off(cor(bac_block(JointRows()), Y; groups = g)) ≈ bac_off(keep[1:3, 1:3])
    @test bac_off(cor(bac_block(average(JointRows)), Y; groups = g)) ≈
          [keep[1, 2], a, keep[2, 3]]
    c = CommonCorrelation(; bcor = JointRows())
    @test bac_off(cor(bac_block(c), Y; groups = g)) ≈ fill(a, 3)
    # The default rule keeps the zero, and the check of `min_group_cor` warns on it. The average does not.
    @test_logs (:warn, r"below 0.2: 1\.") cov(bac_block(JointRows(); weak = 0.2), Y;
                                              groups = g)
    @test_logs cov(bac_block(average(JointRows); weak = 0.2), Y; groups = g)
    # The fourth asset has 5 rows, so no joint fit runs. The pair (1, 3) has 12 rows, and still
    # no correlation.
    g = ones(Int, 4)
    R = cor(bac_block(average(JointRows)), X; groups = g)
    @test bac_off(R) ≈ [keep[1, 2], a, keep[2, 3], a, a, a]
    @test bac_off(cor(bac_block(c), X; groups = g)) ≈ fill(a, 6)
    # The rule of each pair leaves out the same pairs.
    P = cor(bac_block(average(PairwiseRows)), X; groups = g)
    @test P[1, 3] ≈ P[1, 4] ≈ P[2, 4] ≈ P[3, 4] ≈ (P[1, 2] + P[2, 3]) / 2
    # A measured correlation of zero stays in the mean.
    x, y, w = repeat([1.0, -1, 1, -1], 5), repeat([1.0, 1, -1, -1], 5),
              repeat([1.0, -1, -1, 1], 5)
    O = [x y x + y + w [fill(NaN, 16); 1.0; 2; 4; 3]]
    for rule in (PairwiseRows, JointRows)
        R = cor(bac_block(average(rule)), O; groups = g)
        @test abs(R[1, 2]) < 1e-12 && R[1:3, 4] ≈ fill(2 / (3 * sqrt(3)), 3)
    end
end

@testset "7. A reduction with no weight at the fitted pairs has no value" begin
    # The pairs of the first three assets are fitted, and those of the fourth are not. The weights
    # go down the columns of the upper triangle.
    X = [1.0 2 1 NaN; 2 1 3 NaN; 3 4 2 1; 4 3 5 3]
    g = ones(Int, 4)
    w = aweights([0.0, 0, 0, 1, 1, 1])
    st = StatedCorrelation(; rho = 0.3)
    for rule in (PairwiseRows, JointRows),
        rho in (MeanValue(; w = w), MedianValue(; w = w)), v in (KeepInnerEntry(), st)

        # The block has the numbers of the inner rule alone.
        S = cov(bac_block(rule(; min_obs = 3, unfitted = v)), X; groups = g)
        @test all(isfinite, S)
        u = BlockAverageCorrelation(; measure = rho, unfitted = v)
        c = CommonCorrelation(; measure = rho, bcor = rule(; min_obs = 3, unfitted = v))
        for bcor in (rule(; min_obs = 3, unfitted = u), c)
            @test cov(bac_block(bcor), X; groups = g) == S
        end
    end
    # The check of `min_group_cor` reads the numbers that the unfitted pairs then take. Each fitted pair is
    # above the limit, and one entry of the fourth asset is not.
    Y = [1.0 1 1 NaN; 2 2 3 NaN; 3 4 2 1; 4 3 5 3; 5 6 4 2; 6 5 6 2]
    keep = cor(Covariance(; cvg = CoveragePolicy()), Y)
    @test minimum(bac_off(keep[1:3, 1:3])) > 0.5 > minimum(keep[1:3, 4])
    few(u) = PairwiseRows(; min_obs = 5, unfitted = u)
    for rho in (MeanValue(; w = w), MedianValue(; w = w)), v in (KeepInnerEntry(), st),
        bcor in (few(v), few(BlockAverageCorrelation(; measure = rho, unfitted = v)),
                 CommonCorrelation(; measure = rho, bcor = few(v)))

        ce = bac_block(bcor; weak = 0.5)
        if v === st
            @test_logs cov(ce, Y; groups = g)
        else
            @test_logs (:warn, r"below 0.5: 1\.") cov(ce, Y; groups = g)
        end
    end
    # A function has no such rule, so its `NaN` is refused.
    @test_throws DomainError BAC.common_correlation(v -> NaN, [1 0.9; 0.9 1])
    @test isnan(BAC.common_correlation(MeanValue(; w = aweights([0.0])), [1 0.9; 0.9 1]))
end

# A dynamic weight type that gives its own first weights.
struct BACWeights{T} <: PortfolioOptimisers.AbstractDynamicWeights
    w::T
end
function PortfolioOptimisers.get_observation_weights(d::BACWeights, x::AbstractVector;
                                                     kwargs...)
    return aweights(d.w[eachindex(x)])
end

@testset "8. A negative weight of a dynamic weight type is refused" begin
    P = [1 0.2 0.6; 0.2 1 0.7; 0.6 0.7 1]
    reduce_pairs(w) = BAC.common_correlation(MeanValue(; w = BACWeights(w)), P)
    # The mean of the first weights is 1.1, and that of the second is 0.3, which is a correlation.
    X = [1.0 2 1 NaN; 2 1 3 NaN; 3 4 2 1; 4 3 5 3]
    g = ones(Int, 4)
    for w in ([-1.0, 1, 1], [1.0, 1, -0.5])
        @test_throws DomainError reduce_pairs(w)
        rho = MeanValue(; w = BACWeights(w))
        for bcor in
            (CommonCorrelation(; measure = rho, bcor = PairwiseRows(; min_obs = 3)),
             PairwiseRows(; min_obs = 3,
                          unfitted = BlockAverageCorrelation(; measure = rho)))
            @test_throws DomainError cov(bac_block(bcor), X; groups = g)
        end
    end
    @test reduce_pairs([1.0, 2, 3]) ≈ (0.2 + 2 * 0.6 + 3 * 0.7) / 6
    @test reduce_pairs([0.0, 1, 1]) ≈ 0.65
    r = bac_off(cor(X[:, 1:3]))
    c = CommonCorrelation(; measure = MeanValue(; w = BACWeights([1.0, 2, 3])),
                          bcor = PairwiseRows(; min_obs = 3))
    @test bac_off(cor(bac_block(c), X; groups = g)) ≈
          fill((r[1] + 2 * r[2] + 3 * r[3]) / 6, 6)
end
