#=
The WPGMA, centroid and median linkages, and the cut in the cophenetic order (#2175, the decision
of #2170, map #2162).

Every stored case under `test/assets/Parity_<Member>_<Case>_<Output>.csv.gz` is an oracle output,
made by `graph2162/lnk2175/oracle_gen.py` and `ties_gen.py` in the parity folder, with SciPy
1.18.1 under the oracle at v1.13.0:

  - `Corr`: the returns of the recipe of #2164 (a 3-factor model, `T = 5n`), n = 7, 10, 20 with 40
    seeds (`Parity_Linkage_Corr_X`), and the oracle's distance `sqrt((1 - ρ) / 2)` at n = 50 with
    10 seeds (`Parity_Linkage_Corr50_D`). For each member: the linkage matrix `Z`, the labels of
    `fcluster(Z, k, "maxclust")` and of `cut_tree(Z)` for each `k` (`Fcluster`, `CutTree`), the
    oracle's number of clusters (`NClusters`), HRP at its defaults with its leaf order (`Hrp`),
    Schur on the same seriation (`Schur`), and HERC at `max_clusters = 2, 3, 5` (`Herc`).
  - `Ties`: SciPy on 80 distance matrices with many equal entries, integer distances in `1:3` and
    the distances of points on a 3 × 3 lattice (`Parity_Linkage_Ties_D`), and `Z` of each member.

Each output packs its cases into one matrix whose first columns are the keys `n` and `seed`,
padded with `NaN`.

The verdicts:

  - Parity: the tree of each member, its order of merges and its heights to 1.4e-15 relative
    (check 1); the ties (check 8); the partition of each cut where `fcluster` gives `k` clusters
    (check 3); HRP on the oracle's order to 2.5e-16, Schur on it, and HERC on WPGMA (check 5).
  - Better: the cut. `fcluster` maxclust gives fewer than `k` clusters on an inverted tree, in 512
    of 1980 centroid cuts and 594 of 1980 median cuts, and the library always gives `k`. The
    oracle's `cut_tree` orders the nodes by raw height, so it garbles 1180 centroid and 1241
    median cuts, and its number of clusters reads it (check 4). Each is `@test_broken`.
  - Better: `Clustering.cutree` throws a `BoundsError` on an inverted tree, and the library's
    cut does not (check 2).
  - Parity: NCO on Ward at `max_clusters = 2, 3`, n = 10, 20, seeds 0 to 4 (check 11,
    `Parity_Linkage_Corr_Nco`, made by `graph2162/nco2238/stage.py` and `stage_tight.py` under the
    oracle at v1.15.10). Both sides stop within 4.4e-4 of the exact optimum at the default
    tolerances of the solver. With the step fraction of the oracle's solver, about 0.85, ours
    meets it to 2.7e-5. At 1e-12, with the variance as a quadratic objective, ours meets it to
    1.1e-7 and the oracle to 3.0e-6, and the two differ by 3.0e-6 (#2238).
  - Parity: the oracle's automatic number of clusters (check 12, #2239), under
    `SecondOrderDifference(; measure = MeanValue(), central = true)` and the rule
    `max_k = N -> max(7, round(Int, sqrt(N)) - 1)`, on all seven linkages, n = 7, 10, 20 and
    50 as above and n = 77, 99 with 5 seeds (`Parity_OptimalNumberClusters_Corr_*`, made by
    `graph2162/onc2239/oracle_gen.py` under the oracle at v1.15.10). The count equals the
    oracle's in each case whose cuts the oracle's `cut_tree` does not garble, and HERC at the
    oracle's defaults equals it to 2.2e-16. The default rule of the library stays its own.
  - Parity: HERC and NCO at a stated count above `floor(sqrt(n))`, with `max_k` stated (check 14,
    #2526, `Parity_OptimalNumberClusters_Corr_HercK` and `_NcoK`, made by
    `graph2162/onc2526/oracle_gen.py` under the oracle at v1.15.10). HERC on all seven linkages
    to 3.3e-16, where the oracle's `fcluster` gives `k`, and NCO on Ward within 5.0e-6 of the
    oracle and 6.0e-8 of the exact optimum at 1e-12. At the default tolerances and the step
    fraction of the oracle's solver, ours is within 6.4e-5 of it and the oracle within 4.0e-4.
=#
using PortfolioOptimisers, Test, Clustering, LinearAlgebra, StableRNGs, Statistics, Clarabel
include(joinpath(@__DIR__, "parity_harness.jl"))

const LNK_MEMBERS = ("Weighted" => WeightedLinkage(), "Centroid" => CentroidLinkage(),
                     "Median" => MedianLinkage())
const LNK_CASES = vcat([(n, s) for n in (7, 10, 20) for s in 0:39], [(50, s) for s in 0:9])

# A linkage of a user, which runs in the default method of `linkage_merges` (check 10).
struct LnkMinimumLinkage <: PortfolioOptimisers.AbstractLinkage end
PortfolioOptimisers.linkage_symbol(::LnkMinimumLinkage) = :minimum
function PortfolioOptimisers.lance_williams_update(::LnkMinimumLinkage, dxi, dyi, args...)
    return min(dxi, dyi)
end

# The rows of the stored output `A` whose keys are `n` and `s`, without the keys.
lnk_rows(A, n, s, nkey = 2) = A[(A[:, 1] .== n) .& (A[:, 2] .== s), (nkey + 1):end]

# The distance of the case: ours from the stored returns at n <= 20, the oracle's at n = 50.
function lnk_distance(n, s, Xs, D50)
    if n == 50
        y = D50[D50[:, 1] .== s, 2:end][1, :]
        D = zeros(n, n)
        k = 0
        for j in 1:n, i in (j + 1):n
            k += 1
            D[i, j] = D[j, i] = y[k]
        end
        return D
    end
    X = lnk_rows(Xs, n, s)[:, 2:(1 + n)]
    return cor_and_dist(Distance(; transform = CanonicalDistance()),
                        PortfolioOptimisersCovariance(), X)[2]
end

# The assets below each merge: ours in the convention of `Clustering.Hclust`, the oracle's in the
# convention of SciPy, with the leaves `0:(n - 1)` and the merges after them.
function lnk_sets(merges::AbstractMatrix{<:Integer})
    S = Set{Int}[]
    for (a, b) in eachrow(merges)
        push!(S, union(a < 0 ? Set(-a) : S[a], b < 0 ? Set(-b) : S[b]))
    end
    return S
end
function lnk_sets(Z::AbstractMatrix{<:Real}, n::Integer)
    S = Set{Int}[]
    side(v) = v < n ? Set(Int(v) + 1) : S[Int(v) - n + 1]
    for r in eachrow(Z)
        push!(S, union(side(r[1]), side(r[2])))
    end
    return S
end

# The same partition, whatever the labels.
function lnk_same_partition(a, b)
    part(x) = Set(Set(findall(==(i), x)) for i in unique(x))
    return length(a) == length(b) && part(a) == part(b)
end

# The partition after the first `n - k` merges in their order, the definition of the cut.
function lnk_sequence_cut(res, k)
    n = length(res.order)
    mem = Vector{Vector{Int}}(undef, n - 1)
    lab = collect(1:n)
    for v in 1:(n - k)
        mem[v] = vcat([x < 0 ? [-x] : mem[x] for x in res.merges[v, :]]...)
        lab[mem[v]] .= minimum(mem[v])
    end
    return lab
end

# The rule of the oracle's `compute_optimal_n_clusters`, a reference that reads any cut. #2239
# states how it differs from the library's own rule.
function lnk_oracle_nclusters(D, cut)
    n = size(D, 1)
    if n == 2
        return 2
    end
    mc = min(n, max(8, round(Int, sqrt(n))))
    W = map(1:mc) do k
        lv = cut(k)
        s = 0.0
        for i in unique(lv)
            idx = findall(==(i), lv)
            if length(idx) < 2
                continue
            end
            s += mean(D[a, b] for b in idx for a in idx if a > b)
        end
        return s
    end
    gaps = W[3:end] .+ W[1:(end - 2)] .- 2 .* W[2:(end - 1)]
    return argmax(gaps) + 1
end

# The dendrogram of the library for a member on a distance, with the exact leaf order.
lnk_tree(l, D) = PortfolioOptimisers.branch_ordered_hclust(D, l, OptimalLeafOrder())

@testset "1. The tree of each member equals the oracle's, merge by merge" begin
    Xs = parity_load("Linkage", "Corr", "X")
    D50 = parity_load("Linkage", "Corr50", "D")
    for (m, l) in LNK_MEMBERS
        Zs = parity_load("$(m)Linkage", "Corr", "Z")
        same = 0
        worst = 0.0
        for (n, s) in LNK_CASES
            Z = lnk_rows(Zs, n, s)
            res = lnk_tree(l, lnk_distance(n, s, Xs, D50))
            # The branch order flips merges and moves none, so the rows keep the order of SciPy.
            same += lnk_sets(res.merges) == lnk_sets(Z, n)
            worst = max(worst, maximum(abs.(res.heights .- Z[:, 3]) ./ Z[:, 3]))
            @test res.linkage === PortfolioOptimisers.linkage_symbol(l)
        end
        @test same == length(LNK_CASES)
        # 1.32e-15 on 2026-11-23.
        @test worst <= 1e-12
    end
end

@testset "2. An inverted tree: raw heights, cophenetic heights, the cut and the branch orders" begin
    # n = 7, seed 0 of `Corr`. Merge 4 joins merge 3 at a lower height than merge 3.
    merges = [-2 -4; -6 -7; -3 2; -5 3; -1 1; 4 5]
    trees = ("centroid" => [0.46905348031694905, 0.5097267615157287, 0.5695317964040941,
                            0.5489078594022037, 0.5971776475685694, 0.647799597162296],
             "median" => [0.46905348031694905, 0.5097267615157287, 0.5695317964040941,
                          0.5499174323543102, 0.5971776475685694, 0.6511799496852014])
    for (name, h) in trees
        res = Clustering.Hclust(merges, h, [1, 2, 3, 4, 5, 6, 7], Symbol(name))
        @test !issorted(res.heights)
        c = cophenetic_heights(res)
        @test c == [h[1], h[2], h[3], h[3], h[5], h[6]]
        @test issorted(c)
        @test PortfolioOptimisers.cophenetic_order(res) == 1:6
        for k in 1:7
            idx = cut_dendrogram(res, k)
            @test maximum(idx) == k
            @test lnk_same_partition(idx, lnk_sequence_cut(res, k))
        end
        # A cut at a height does each merge whose cophenetic height is not above it. Merge 4
        # has a raw height below `h[3]`, and it waits for its child.
        # The cophenetic distance of each pair: the height of the merge that joins the two.
        G = zeros(7, 7)
        sets = Vector{Int}[]
        for (m, x) in pairs(c)
            a, b = (k < 0 ? [-k] : sets[k] for k in merges[m, :])
            G[a, b] .= x
            G[b, a] .= x
            push!(sets, vcat(a, b))
        end
        for t in (0.0, h[1], (h[3] + h[4]) / 2, h[3], prevfloat(h[6]), h[6], Inf)
            idx = cut_dendrogram(res; h = t)
            @test all((idx[i] == idx[j]) == (G[i, j] <= t) for i in 1:7, j in 1:7)
            @test sort(unique(idx)) == 1:maximum(idx)
        end
        @test maximum(cut_dendrogram(res; h = (h[3] + h[4]) / 2)) == 5
        @test_throws DomainError cut_dendrogram(res; h = NaN)
        # `Clustering.cutree` replays merge 4 before merge 3, its child.
        @test_throws BoundsError Clustering.cutree(res; k = 2)
        @test_throws DomainError cut_dendrogram(res, 0)
        @test_throws DomainError cut_dendrogram(res, 8)
        root, nodes = to_tree(res)
        @test root.level == 7
        @test sort(pre_order(root)) == 1:7
        # Every branch order keeps the merges and their heights, so every cut keeps its
        # partition, and the leaf order is a permutation.
        D = [abs(i - j) + 0.0 for i in 1:7, j in 1:7]
        for bo in (OptimalLeafOrder(), BarJosephOrder(), ROrder(), nothing)
            hmer = PortfolioOptimisers.hclust_merges(merges[:, 1], merges[:, 2], h)
            PortfolioOptimisers.order_branches!(hmer, D, bo)
            rb = Clustering.Hclust(hmer, Symbol(name))
            @test sort(rb.order) == 1:7
            @test sort(rb.heights) == sort(h)
            @test all(k -> lnk_same_partition(cut_dendrogram(rb, k), cut_dendrogram(res, k)),
                      1:7)
            @test sort(to_tree(rb)[1] |> pre_order) == 1:7
        end
        # An inversion alone rejects no cut.
        nodes = PortfolioOptimisers.tall_first_nodes(res)
        @test all(k -> PortfolioOptimisers.validate_k_value(res, nodes, k), 1:7)
    end
end

@testset "3. The cut against the oracle's `fcluster`" begin
    Xs = parity_load("Linkage", "Corr", "X")
    D50 = parity_load("Linkage", "Corr50", "D")
    # The cuts at which `fcluster` gives fewer than `k` clusters, on 2026-11-23.
    fewer_expected = Dict("Weighted" => 0, "Centroid" => 512, "Median" => 594)
    for (m, l) in LNK_MEMBERS
        F = parity_load("$(m)Linkage", "Corr", "Fcluster")
        equal = 0
        fewer = 0
        cuts = 0
        for (n, s) in LNK_CASES
            res = lnk_tree(l, lnk_distance(n, s, Xs, D50))
            Fr = lnk_rows(F, n, s)
            for k in 1:n
                ours = cut_dendrogram(res, k)
                fc = Int.(Fr[k, 2:(1 + n)])
                cuts += 1
                @test maximum(ours) == k
                if maximum(fc) < k
                    fewer += 1
                else
                    equal += lnk_same_partition(ours, fc)
                end
            end
        end
        @test fewer == fewer_expected[m]
        @test equal == cuts - fewer
        # The oracle's cut gives fewer than `k` clusters on an inverted tree.
        if iszero(fewer)
            @test iszero(fewer)
        else
            @test_broken iszero(fewer)
        end
    end
end

@testset "4. The cut against the oracle's `cut_tree` and its number of clusters" begin
    Xs = parity_load("Linkage", "Corr", "X")
    D50 = parity_load("Linkage", "Corr50", "D")
    garbled_expected = Dict("Weighted" => 0, "Centroid" => 1180, "Median" => 1241)
    for (m, l) in LNK_MEMBERS
        C = parity_load("$(m)Linkage", "Corr", "CutTree")
        NC = parity_load("$(m)Linkage", "Corr", "NClusters")
        garbled = 0
        on_clean = 0
        miss_on_garbled = 0
        for (n, s) in LNK_CASES
            D = lnk_distance(n, s, Xs, D50)
            res = lnk_tree(l, D)
            Cr = lnk_rows(C, n, s)
            theirs(k) = Int.(Cr[k, 2:(1 + n)])
            bad = [!lnk_same_partition(cut_dendrogram(res, k), theirs(k)) for k in 1:n]
            garbled += count(bad)
            ko = Int(lnk_rows(NC, n, s)[1, 1])
            # The reference reproduces the oracle's count from the oracle's own cut.
            @test lnk_oracle_nclusters(D, theirs) == ko
            kr = lnk_oracle_nclusters(D, k -> cut_dendrogram(res, k))
            if any(bad)
                miss_on_garbled += kr != ko
            else
                on_clean += 1
                @test kr == ko
            end
        end
        @test garbled == garbled_expected[m]
        if iszero(garbled)
            @test iszero(miss_on_garbled)
        else
            # The oracle orders the nodes of `cut_tree` by raw height.
            @test_broken iszero(garbled)
            @test_broken iszero(miss_on_garbled)
        end
    end
end

@testset "5. HRP and Schur on the oracle's order, and HERC through the cut" begin
    Xs = parity_load("Linkage", "Corr", "X")
    for (m, l) in LNK_MEMBERS
        H = parity_load("$(m)Linkage", "Corr", "Hrp")
        SC = parity_load("$(m)Linkage", "Corr", "Schur")
        HE = parity_load("$(m)Linkage", "Corr", "Herc")
        F = parity_load("$(m)Linkage", "Corr", "Fcluster")
        hrp = 0.0
        herc = 0.0
        herc_fewer = 0
        for (n, s) in LNK_CASES
            n > 20 && continue
            X = lnk_rows(Xs, n, s)[:, 2:(1 + n)]
            rd = ReturnsResult(; nx = ["a$i" for i in 1:n], X = X)
            cle = ClustersEstimator(; alg = HierarchicalClusteringAlgorithm(; linkage = l))
            clr = clusterise(cle, X)
            Hr = lnk_rows(H, n, s)[1, :]
            order = Int.(Hr[1:n])
            pin = Clusters(;
                           res = Clustering.Hclust(clr.res.merges, clr.res.heights, order,
                                                   clr.res.linkage), S = clr.S, D = clr.D,
                           k = clr.k)
            ser = HierarchicalSeriation(; cle = pin)
            w = optimise(HierarchicalRiskParity(; ser = ser), rd).w
            hrp = max(hrp, maximum(abs, w - Hr[(n + 1):(2n)]))
            ws = optimise(SchurComplementHierarchicalRiskParity(; ser = ser), rd).w
            wos = lnk_rows(SC, n, s)[1, 1:n]
            # The oracle's gamma search misses the first turning point here (#2176).
            if (n, s) == (10, 19) && m != "Weighted"
                @test_broken isapprox(ws, wos; atol = 2e-5)
            else
                # The gamma searches stop within 1.1e-5 of each other.
                @test isapprox(ws, wos; atol = 2e-5)
            end
            HEr = lnk_rows(HE, n, s)
            for (i, k) in pairs((2, 3, 5))
                clk = Clusters(; res = clr.res, S = clr.S, D = clr.D, k = k)
                wk = optimise(HierarchicalEqualRiskContribution(; cle = clk), rd).w
                if maximum(lnk_rows(F, n, s)[k, 2:(1 + n)]) < k
                    # The oracle's `fcluster` gives fewer than `k` clusters.
                    herc_fewer += 1
                else
                    herc = max(herc, maximum(abs, wk - HEr[i, 2:(1 + n)]))
                end
            end
        end
        # 2.50e-16 on 2026-11-23.
        @test hrp <= 1e-14
        @test herc <= 1e-14
        if m == "Weighted"
            @test iszero(herc_fewer)
        else
            @test_broken iszero(herc_fewer)
        end
    end
end

@testset "6. Each Clustering.jl member gives the tree that its Symbol gives Clustering.jl" begin
    rng = StableRNG(2175)
    X = randn(rng, 80, 12)
    _, D = cor_and_dist(Distance(; transform = CanonicalDistance()),
                        PortfolioOptimisersCovariance(), X)
    pairs_ = (SingleLinkage() => :single, CompleteLinkage() => :complete,
              AverageLinkage() => :average, WardLinkage() => :ward,
              WardLinkage(; presquared = true) => :ward_presquared)
    for (l, sym) in pairs_
        b = Clustering.hclust(D; linkage = sym, branchorder = :barjoseph)
        r = Clustering.hclust(D; linkage = sym, branchorder = :r)
        for bo in (OptimalLeafOrder(), BarJosephOrder(), ROrder(), nothing)
            a = PortfolioOptimisers.branch_ordered_hclust(D, l, bo)
            @test a.linkage === sym
            # A branch order flips merges, and the R order sorts them: the same tree.
            @test Set(lnk_sets(a.merges)) == Set(lnk_sets(b.merges))
            @test sort(a.heights) == sort(b.heights)
            # No inversion: the cut is the cut of Clustering.jl.
            @test all(k -> cut_dendrogram(a, k) == Clustering.cutree(a; k = k), 1:12)
            @test all(t -> cut_dendrogram(a; h = t) == Clustering.cutree(a; h = t),
                      a.heights)
        end
        @test PortfolioOptimisers.branch_ordered_hclust(D, l, BarJosephOrder()).merges ==
              b.merges
        @test PortfolioOptimisers.branch_ordered_hclust(D, l, ROrder()).order == r.order
    end
    # The R order sorts by the cophenetic height, which is the raw height on these trees, so it
    # is the order of Clustering.jl.
    for sym in (:single, :average, :ward)
        r = Clustering.hclust(D; linkage = sym, branchorder = :barjoseph)
        a = PortfolioOptimisers.hclust_merges(r.merges[:, 1], r.merges[:, 2], r.heights)
        b = PortfolioOptimisers.hclust_merges(r.merges[:, 1], r.merges[:, 2], r.heights)
        PortfolioOptimisers.order_branches!(a, D, ROrder())
        Clustering.orderbranches_r!(b)
        @test (a.mleft, a.mright, a.heights) == (b.mleft, b.mright, b.heights)
    end
    @test HierarchicalClusteringAlgorithm().linkage === WardLinkage()
    @test_throws TypeError HierarchicalClusteringAlgorithm(; linkage = :ward)
end

# A primitive Lance-Williams clustering, the O(N^3) reference of check 7: merge the closest pair,
# lower index first in a tie, and update by the rule of the member.
function lnk_primitive(l, D)
    n = size(D, 1)
    d = copy(D)
    live = trues(n)
    sz = ones(Int, n)
    mem = [Set([i]) for i in 1:n]
    out = Tuple{Set{Int}, Float64}[]
    for _ in 1:(n - 1)
        best = (Inf, 0, 0)
        for j in 1:n, i in 1:(j - 1)
            if live[i] && live[j] && d[i, j] < best[1]
                best = (d[i, j], i, j)
            end
        end
        h, x, y = best
        for z in 1:n
            if live[z] && z != x && z != y
                d[z, y] = d[y, z] = PortfolioOptimisers.lance_williams_update(l, d[z, x],
                                                                              d[z, y], h,
                                                                              sz[x], sz[y],
                                                                              sz[z])
            end
        end
        live[x] = false
        sz[y] += sz[x]
        mem[y] = union(mem[x], mem[y])
        push!(out, (copy(mem[y]), h))
    end
    return out
end

@testset "7. The kernel without the oracle" begin
    for seed in 1:30, kind in (:euclidean, :random), (_, l) in LNK_MEMBERS
        rng = StableRNG(seed)
        n = 6 + seed % 9
        D = if kind === :euclidean
            P = randn(rng, n, 3)
            [norm(P[i, :] - P[j, :]) for i in 1:n, j in 1:n]
        else
            A = rand(rng, n, n) .+ 0.1
            A = (A + A') / 2
            A[diagind(A)] .= 0
            A
        end
        hmer = PortfolioOptimisers.linkage_merges(l, D)
        ref = lnk_primitive(l, D)
        sets = lnk_sets(hcat(hmer.mleft, hmer.mright))
        @test Set(zip(sets, round.(hmer.heights; sigdigits = 12))) ==
              Set((s, round(h; sigdigits = 12)) for (s, h) in ref)
        if l isa WeightedLinkage
            g = PortfolioOptimisers.generic_linkage_merges(l, D)
            @test lnk_sets(hcat(g.mleft, g.mright)) == sets
            @test g.heights ≈ hmer.heights
        end
        # A merge comes after its children, and each row puts its older child first.
        for v in eachindex(hmer.mleft)
            a, b = hmer.mleft[v], hmer.mright[v]
            @test a < v && b < v
            @test PortfolioOptimisers.older_first(a, b) == (a, b)
        end
    end
    # A distance that is not Euclidean can make a negative square, which becomes zero.
    @test PortfolioOptimisers.lance_williams_update(MedianLinkage(), 0.1, 0.1, 1.0, 1, 1,
                                                    1) == 0.0
    @test PortfolioOptimisers.lance_williams_update(CentroidLinkage(), 0.1, 0.1, 1.0, 1, 1,
                                                    1) == 0.0
    # One leaf has no merge.
    @test isempty(PortfolioOptimisers.linkage_merges(CentroidLinkage(), zeros(1, 1)).heights)
    @test isempty(PortfolioOptimisers.linkage_merges(WeightedLinkage(), zeros(1, 1)).heights)
end

@testset "8. Ties: the tree of SciPy" begin
    Ds = parity_load("Linkage", "Ties", "D")
    for (m, l) in LNK_MEMBERS
        Zs = parity_load("$(m)Linkage", "Ties", "Z")
        for n in (5, 7, 10, 20), c in 0:19
            y = lnk_rows(Ds, n, c)[1, :]
            D = zeros(n, n)
            k = 0
            for j in 1:n, i in (j + 1):n
                k += 1
                D[i, j] = D[j, i] = y[k]
            end
            Z = lnk_rows(Zs, n, c)
            hmer = PortfolioOptimisers.linkage_merges(l, D)
            # The same rows in the same order, with the older child first, as SciPy writes them.
            ids(a) = a < 0 ? -a - 1 : n + a - 1
            @test [ids.(hmer.mleft) ids.(hmer.mright)] == Int.(Z[:, 1:2])
            @test isapprox(hmer.heights, Z[:, 3]; rtol = 1e-12)
        end
    end
end

@testset "9. An infinite distance: WPGMA merges at Inf, centroid and median refuse (#2399)" begin
    # The first two columns have a sample correlation of exactly zero, which `LogDistance`
    # maps to `Inf`.
    Xz = Float64[1 1 0.3; -1 1 -0.2; 1 -1 0.5; -1 -1 0.1; 1 1 -0.4; -1 1 0.7; 1 -1 -0.6;
                 -1 -1 0.2]
    @test cor(Xz)[1, 2] == 0
    cle(l) = ClustersEstimator(; de = Distance(; transform = LogDistance()),
                               alg = HierarchicalClusteringAlgorithm(; linkage = l))
    w = clusterise(cle(WeightedLinkage()), Xz)
    a = clusterise(cle(AverageLinkage()), Xz)
    # One finite merge, then the merge at `Inf`, as `Clustering.hclust` gives for UPGMA. The
    # first merge is the nearest pair under both rules.
    @test isfinite(w.res.heights[1]) && isinf(w.res.heights[2])
    @test w.res.heights == a.res.heights
    @test isperm(w.res.order)
    for l in (CentroidLinkage(), MedianLinkage())
        @test_throws DomainError clusterise(cle(l), Xz)
    end
    # Two blocks at `Inf` from each other: both algorithms of the kernel merge each block, then
    # the two blocks at `Inf`.
    D = [0 1 Inf Inf; 1 0 Inf Inf; Inf Inf 0 2; Inf Inf 2 0]
    for f in
        (PortfolioOptimisers.nn_chain_merges, PortfolioOptimisers.generic_linkage_merges)
        hmer = f(WeightedLinkage(), D)
        @test hmer.heights == [1, 2, Inf]
        @test Set(lnk_sets(hcat(hmer.mleft, hmer.mright))) ==
              Set(lnk_sets([-1 -2; -3 -4; 1 2]))
    end
    # Every distance at `Inf`: the lower indices merge first, as a tie does.
    Dinf = fill(Inf, 3, 3)
    Dinf[diagind(Dinf)] .= 0
    hinf = PortfolioOptimisers.linkage_merges(WeightedLinkage(), Dinf)
    @test all(isinf, hinf.heights)
    @test (hinf.mleft[1], hinf.mright[1]) == (-1, -2)
    @test PortfolioOptimisers.generic_linkage_merges(WeightedLinkage(), Dinf).heights ==
          hinf.heights
    @test_throws DomainError PortfolioOptimisers.linkage_merges(MedianLinkage(), Dinf)
end

@testset "10. A linkage of a user runs in the generic algorithm" begin
    # The minimum of the two distances is the rule of the single linkage, so the tree is the
    # tree of `Clustering.hclust` under `:single`.
    rng = StableRNG(2399)
    for n in (5, 9, 14)
        P = randn(rng, n, 3)
        D = [norm(P[i, :] - P[j, :]) for i in 1:n, j in 1:n]
        hmer = PortfolioOptimisers.linkage_merges(LnkMinimumLinkage(), D)
        ref = Clustering.hclust(D; linkage = :single)
        @test Set(lnk_sets(hcat(hmer.mleft, hmer.mright))) == Set(lnk_sets(ref.merges))
        @test hmer.heights ≈ sort(ref.heights)
        res = PortfolioOptimisers.branch_ordered_hclust(D, LnkMinimumLinkage(), nothing)
        @test res.linkage === :minimum
    end
    # The rule takes no square, so the default method merges at `Inf`.
    D = [0 1 Inf; 1 0 Inf; Inf Inf 0]
    @test PortfolioOptimisers.linkage_merges(LnkMinimumLinkage(), D).heights == [1, Inf]
end

# The minimum variance of `S` over the simplex, by an active-set loop on the KKT conditions. It
# gives the exact optimum that an interior-point solver approaches (check 11).
function lnk_min_variance(S::AbstractMatrix)
    n = size(S, 1)
    act = trues(n)
    while true
        idx = findall(act)
        z = S[idx, idx] \ ones(length(idx))
        w = zeros(n)
        w[idx] = z / sum(z)
        if any(<(0), w)
            act[idx[argmin(w[idx])]] = false
            continue
        end
        g = S * w .- dot(w, S * w)
        j = findall(i -> !act[i] && g[i] < -1e-15, 1:n)
        if isempty(j)
            return w
        end
        act[j[argmin(g[j])]] = true
    end
end
# The exact NCO of minimum variance inside and outside the clusters `a`.
function lnk_nco(X::AbstractMatrix, a::AbstractVector{<:Integer})
    S = cov(X)
    W = zeros(size(X, 2), maximum(a))
    for c in 1:maximum(a)
        idx = findall(==(c), a)
        W[idx, c] = length(idx) == 1 ? [1.0] : lnk_min_variance(S[idx, idx])
    end
    return W * lnk_min_variance(W' * S * W)
end

@testset "11. NCO on Ward: both sides solve the same problem to the tolerance of the solver (#2238)" begin
    # `Parity_Linkage_Corr_Nco`: the oracle's NCO weights, keys `n`, `s`, `k` and `tight`. The
    # inner and outer optimisers are minimum variance, `cv = "ignore"`, the clustering is Ward at
    # `max_clusters = k`. `tight = 0` solves at the default tolerances of Clarabel, `tight = 1`
    # at 1e-12 (gap and feasibility), `tol_ktratio = 1e-10`.
    Xs = parity_load("Linkage", "Corr", "X")
    NC = parity_load("Linkage", "Corr", "Nco")
    tset(t) = Dict("verbose" => false, "tol_gap_abs" => t, "tol_gap_rel" => t,
                   "tol_feas" => t, "tol_ktratio" => 100t, "max_iter" => 500)
    mrd = MeanRisk(;
                   opt = JuMPOptimiser(;
                                       slv = Solver(; solver = Clarabel.Optimizer,
                                                    settings = Dict("verbose" => false))))
    # The default solver with the step fraction of the oracle's solver, about 0.85. Clarabel
    # takes 0.99 by default.
    mrm = MeanRisk(;
                   opt = JuMPOptimiser(;
                                       slv = Solver(; solver = Clarabel.Optimizer,
                                                    settings = Dict("verbose" => false,
                                                                    "max_step_fraction" =>
                                                                        0.85))))
    # The strict solves state the variance as a quadratic objective. Under the default
    # `SquaredSOCRiskExpression`, Clarabel minimises the square of a cone variable: at 1e-12 it stops
    # 3.9e-6 from the exact optimum (7.7e-6 under the flags of CI), at 1e-13 1.9e-6, and at
    # 1e-14 it stalls at ALMOST_OPTIMAL in most solves, on 2026-12-04. Clarabel takes a
    # quadratic objective natively, and that form at 1e-12 meets the optimum to 1.1e-7, so the
    # check measures NCO and not the conditioning of the cone. The default solves keep the
    # default form under test.
    # A strict solve can stop at ALMOST_OPTIMAL, and which one depends on the compiled code
    # (`--check-bounds=yes --code-coverage=user` under CI). A refused point gives NaN weights,
    # which made the bounds below read NaN. So both solvers take an ALMOST_OPTIMAL point, and
    # the bounds against the exact optimum judge it.
    almost = (; allow_local = true, allow_almost = true)
    mrt = MeanRisk(; r = Variance(; formulation = QuadraticRiskExpression()),
                   opt = JuMPOptimiser(;
                                       slv = [Solver(; name = :t12,
                                                     solver = Clarabel.Optimizer,
                                                     settings = tset(1e-12),
                                                     check_sol = almost),
                                              Solver(; name = :t11,
                                                     solver = Clarabel.Optimizer,
                                                     settings = tset(1e-11),
                                                     check_sol = almost)]))
    ours_d = ours_t = ours_m = oracle_d = oracle_t = pair_d = pair_t = 0.0
    for n in (10, 20), s in 0:4, k in (2, 3)
        X = lnk_rows(Xs, n, s)[:, 2:(1 + n)]
        rd = ReturnsResult(; nx = ["a$i" for i in 1:n], X = X)
        cle = ClustersEstimator(;
                                alg = HierarchicalClusteringAlgorithm(;
                                                                      linkage = WardLinkage()),
                                onc = OptimalNumberClusters(; k = k))
        wd = optimise(NestedClustered(; cle = cle, opti = mrd, opto = mrd), rd)
        wt = optimise(NestedClustered(; cle = cle, opti = mrt, opto = mrt), rd)
        wm = optimise(NestedClustered(; cle = cle, opti = mrm, opto = mrm), rd)
        # A failed solve gives NaN weights, and `max` would carry the NaN into the bounds.
        @test all(isfinite, wt.w)
        we = lnk_nco(X, assignments(wd.clr))
        rows = NC[(NC[:, 1] .== n) .& (NC[:, 2] .== s) .& (NC[:, 3] .== k), :]
        od = rows[rows[:, 4] .== 0, 5:(4 + n)][1, :]
        ot = rows[rows[:, 4] .== 1, 5:(4 + n)][1, :]
        ours_d = max(ours_d, maximum(abs, wd.w - we))
        ours_t = max(ours_t, maximum(abs, wt.w - we))
        ours_m = max(ours_m, maximum(abs, wm.w - we))
        oracle_d = max(oracle_d, maximum(abs, od - we))
        oracle_t = max(oracle_t, maximum(abs, ot - we))
        pair_d = max(pair_d, maximum(abs, wd.w - od))
        pair_t = max(pair_t, maximum(abs, wt.w - ot))
    end
    # The variance of a weight error grows with its square, so a gap tolerance of 1e-8 leaves
    # the weights loose to about 1e-4. Most of the gap at the default tolerances is the step
    # fraction of the solver: Clarabel takes 0.99, and the oracle's solver about 0.85. The
    # largest distance to the exact optimum, on 2026-12-04, in a plain process and under the
    # flags of CI alike:
    #
    # | Solve                                        | ours   | the oracle |
    # | :------------------------------------------- | :----- | :--------- |
    # | default tolerances                           | 4.4e-4 | 3.7e-4     |
    # | default tolerances, `max_step_fraction` 0.85 | 2.7e-5 |            |
    # | 1e-12, variance as a quadratic objective     | 1.1e-7 | 3.0e-6     |
    #
    # The two sides differ by 4.1e-4 at the default tolerances and by 3.0e-6 at 1e-12.
    @test ours_d <= 1e-3
    @test oracle_d <= 1e-3
    @test pair_d <= 1e-3
    @test ours_t <= 1e-6
    @test oracle_t <= 1e-5
    @test pair_t <= 1e-5
    # At the step fraction of the oracle's solver, ours is at least as close as the oracle at
    # its default tolerances.
    @test ours_m <= oracle_d
    @test ours_m <= 2e-4
end

@testset "12. The automatic number of clusters: `central` and a rule in `max_k` (#2239)" begin
    #=
    `Parity_OptimalNumberClusters_Corr_NClusters`: keys `n`, `s` and the linkage `li` (1 single,
    2 complete, 3 average, 4 Ward, 5 WPGMA, 6 centroid, 7 median), then `clean`, the oracle's
    count and the count of its fitted clustering. `clean` is 1 when the oracle's `cut_tree` is
    the partition after the first `n - k` merges at every count that its rule reads.
    `..._Corr_D`: the oracle's distance at n = 77 and 99, seeds 0 to 4, where the rounded square
    root is above its floor. `..._Corr_Herc`: HERC at the oracle's defaults with each linkage,
    so with its automatic count, at n <= 20.
    =#
    Xs = parity_load("Linkage", "Corr", "X")
    D50 = parity_load("Linkage", "Corr50", "D")
    DL = parity_load("OptimalNumberClusters", "Corr", "D")
    NC = parity_load("OptimalNumberClusters", "Corr", "NClusters")
    HE = parity_load("OptimalNumberClusters", "Corr", "Herc")
    links = (SingleLinkage(), CompleteLinkage(), AverageLinkage(), WardLinkage(),
             WeightedLinkage(), CentroidLinkage(), MedianLinkage())
    # The oracle reads the cuts into 1 to `min(n, max(8, round(sqrt(n))))` clusters, so the
    # largest count that it names is one less.
    onc = OptimalNumberClusters(; max_k = N -> max(7, round(Int, sqrt(N)) - 1),
                                k = SecondOrderDifference(; measure = MeanValue(),
                                                          central = true))
    function onc_distance(n, s)
        n <= 50 && return lnk_distance(n, s, Xs, D50)
        y = lnk_rows(DL, n, s)[1, :]
        D = zeros(n, n)
        k = 0
        for j in 1:n, i in (j + 1):n
            k += 1
            D[i, j] = D[j, i] = y[k]
        end
        return D
    end
    cases = vcat(LNK_CASES, [(n, s) for n in (77, 99) for s in 0:4])
    # The cases where the oracle's `cut_tree` garbles a cut that its rule reads, on 2026-12-03.
    garbled_expected = (0, 0, 0, 0, 0, 124, 130)
    for (li, l) in enumerate(links)
        garbled = 0
        miss_on_garbled = 0
        herc = 0.0
        hercs = 0
        for (n, s) in cases
            D = onc_distance(n, s)
            res = lnk_tree(l, D)
            row = lnk_rows(NC, n, s)
            row = row[row[:, 1] .== li, :][1, :]
            ko = Int(row[3])
            k = PortfolioOptimisers.optimal_number_clusters(onc, res, D)
            # The reference port of the oracle's rule on the cut of the library.
            @test lnk_oracle_nclusters(D, c -> cut_dendrogram(res, c)) == k
            if isone(row[2])
                @test k == ko
            else
                garbled += 1
                miss_on_garbled += k != ko
                continue
            end
            n > 20 && continue
            X = lnk_rows(Xs, n, s)[:, 2:(1 + n)]
            rd = ReturnsResult(; nx = ["a$i" for i in 1:n], X = X)
            cle = ClustersEstimator(; alg = HierarchicalClusteringAlgorithm(; linkage = l),
                                    onc = onc)
            w = optimise(HierarchicalEqualRiskContribution(; cle = cle), rd).w
            wo = lnk_rows(HE, n, s)
            wo = wo[wo[:, 1] .== li, 2:(1 + n)][1, :]
            herc = max(herc, maximum(abs, w - wo))
            hercs += 1
        end
        @test garbled == garbled_expected[li]
        # 2.2e-16 on 2026-12-03.
        @test herc <= 1e-14
        @test hercs > 0
        if iszero(garbled)
            @test iszero(miss_on_garbled)
        else
            # The oracle orders the nodes of `cut_tree` by raw height (check 4).
            @test_broken iszero(garbled)
            @test_broken iszero(miss_on_garbled)
        end
    end
end

@testset "13. A given distance through the clustering entry point (#2515)" begin
    # The oracle's `fit(D)` of its hierarchical clustering is `clusterise` with a
    # `PrecomputedDistance`, on the oracle's distance at n = 50.
    D50 = parity_load("Linkage", "Corr50", "D")
    for (m, l) in LNK_MEMBERS
        Zs = parity_load("$(m)Linkage", "Corr", "Z")
        for s in 0:9
            D = lnk_distance(50, s, nothing, D50)
            cle = ClustersEstimator(; de = PrecomputedDistance(; D = D),
                                    alg = HierarchicalClusteringAlgorithm(; linkage = l))
            clr = clusterise(cle, D)
            Z = lnk_rows(Zs, 50, s)
            @test lnk_sets(clr.res.merges) == lnk_sets(Z, 50)
            @test maximum(abs.(clr.res.heights .- Z[:, 3]) ./ Z[:, 3]) <= 1e-12
            @test clr.D == D
        end
    end
    # The member: its checks, its similarity and its view.
    D = [0.0 0.2 0.9; 0.2 0.0 0.8; 0.9 0.8 0.0]
    @test_throws DimensionMismatch PrecomputedDistance(; D = D[:, 1:2])
    @test_throws DimensionMismatch PrecomputedDistance(; D = zeros(0, 0))
    @test_throws DimensionMismatch PrecomputedDistance(; D = D, S = ones(2, 2))
    de = PrecomputedDistance(; D = D)
    S, Dc = cor_and_dist(de, nothing, D)
    @test Dc == D && Dc !== de.D
    @test S == 1 .- D
    @test de.S === ComplementSimilarity()
    @test_throws TypeError PrecomputedDistance(; D = D, S = nothing)
    # An algorithm maps the distance of the call.
    dA = PrecomputedDistance(; D = D, S = ExponentialSimilarity())
    @test cor_and_dist(dA, nothing, D)[1] ==
          PortfolioOptimisers.distance_to_similarity(ExponentialSimilarity(); D = D)
    @test distance(de, nothing, D) == D
    @test distance(de, nothing, nothing) == D
    @test_throws DimensionMismatch distance(de, nothing, D[:, 1:2])
    @test_throws DimensionMismatch cor_and_dist(de, nothing, D[1:2, :]; dims = 2)
    dS = PrecomputedDistance(; D = D, S = 2 .* D)
    @test cor_and_dist(dS, nothing, D)[1] == 2 .* D
    v = PortfolioOptimisers.port_opt_view(dS, [1, 3])
    @test v.D == D[[1, 3], [1, 3]] && v.S == 2 .* D[[1, 3], [1, 3]]
    @test PortfolioOptimisers.port_opt_view(de, [2, 3]).S === ComplementSimilarity()
    @test !PortfolioOptimisers.reads_returns_matrix(de)
    @test !PortfolioOptimisers.reads_sample_values(de)
    # A fit drops an asset whose diagonal entry is `NaN`, for HERC and NCO too.
    Xs = parity_load("Linkage", "Corr", "X")
    X = lnk_rows(Xs, 10, 0)[:, 2:11]
    Dn = cor_and_dist(Distance(; transform = CanonicalDistance()),
                      PortfolioOptimisersCovariance(), X)[2]
    Dn[4, 4] = NaN
    idx = setdiff(1:10, 4)
    rd = ReturnsResult(; nx = ["a$i" for i in 1:10], X = X)
    rdi = ReturnsResult(; nx = rd.nx[idx], X = X[:, idx])
    cle(D) = ClustersEstimator(; de = PrecomputedDistance(; D = D),
                               onc = OptimalNumberClusters(; k = 3))
    for opt in (D -> HierarchicalEqualRiskContribution(; cle = cle(D)),
                D -> HierarchicalRiskParity(; ser = HierarchicalSeriation(; cle = cle(D))))
        w = optimise(opt(Dn), rd).w
        @test iszero(w[4])
        @test w[idx] ≈ optimise(opt(Dn[idx, idx]), rdi).w
    end
    @test_throws DistanceReaderRefusalError clusterise(cle(Dn), X)
end

@testset "14. HERC and NCO at a stated count above the square root, with `max_k` stated (#2526)" begin
    #=
    `Parity_OptimalNumberClusters_Corr_HercK`: keys `n`, `s`, the linkage `li` (as in check 12),
    `k` and `nfit`, the count of the oracle's fitted clustering, then HERC at `max_clusters = k`
    for each `k` above `floor(sqrt(n))`, n = 7, 10, 20, seeds 0 to 9.
    `..._Corr_NcoK`: keys `n`, `s`, `k` and `tight`, then NCO on Ward at `max_clusters = k`, as in
    check 11, n = 10, 20, seeds 0 to 4. Both are made by `graph2162/onc2526/oracle_gen.py` in the
    parity folder, under the oracle at v1.15.10. The oracle takes `k` as given, and the library
    takes it when `max_k` states a ceiling of at least `k`.
    =#
    Xs = parity_load("Linkage", "Corr", "X")
    HK = parity_load("OptimalNumberClusters", "Corr", "HercK")
    NK = parity_load("OptimalNumberClusters", "Corr", "NcoK")
    links = (SingleLinkage(), CompleteLinkage(), AverageLinkage(), WardLinkage(),
             WeightedLinkage(), CentroidLinkage(), MedianLinkage())
    stated(l, k) = ClustersEstimator(; alg = HierarchicalClusteringAlgorithm(; linkage = l),
                                     onc = OptimalNumberClusters(; max_k = k, k = k))
    herc = zeros(length(links))
    hercs = zeros(Int, length(links))
    fewer = zeros(Int, length(links))
    for r in eachrow(HK)
        n, s, li, k, nfit = Int.(r[1:5])
        X = lnk_rows(Xs, n, s)[:, 2:(1 + n)]
        cle = stated(links[li], k)
        @test k > floor(Int, sqrt(n))
        @test clusterise(cle, X).k == k
        if nfit < k
            # The oracle's `fcluster` gives fewer than `k` clusters on an inverted tree (check 3).
            fewer[li] += 1
            continue
        end
        rd = ReturnsResult(; nx = ["a$i" for i in 1:n], X = X)
        w = optimise(HierarchicalEqualRiskContribution(; cle = cle), rd).w
        herc[li] = max(herc[li], maximum(abs, w - r[6:(5 + n)]))
        hercs[li] += 1
    end
    # 3.3e-16 over 792 cases on 2026-12-03. The oracle's `fcluster` gives fewer than `k` in 23
    # centroid and 25 median cases.
    @test all(<=(1e-14), herc)
    @test hercs == [120, 120, 120, 120, 120, 97, 95]
    @test fewer == [0, 0, 0, 0, 0, 23, 25]
    tset(t) = Dict("verbose" => false, "tol_gap_abs" => t, "tol_gap_rel" => t,
                   "tol_feas" => t, "tol_ktratio" => 100t, "max_iter" => 500)
    mrd = MeanRisk(;
                   opt = JuMPOptimiser(;
                                       slv = Solver(; solver = Clarabel.Optimizer,
                                                    settings = Dict("verbose" => false))))
    # The default solver with the step fraction of the oracle's solver, about 0.85. Clarabel
    # takes 0.99 by default.
    mrm = MeanRisk(;
                   opt = JuMPOptimiser(;
                                       slv = Solver(; solver = Clarabel.Optimizer,
                                                    settings = Dict("verbose" => false,
                                                                    "max_step_fraction" =>
                                                                        0.85))))
    # The strict solves state the variance as a quadratic objective and take an ALMOST_OPTIMAL
    # point, as in check 11, which states why.
    almost = (; allow_local = true, allow_almost = true)
    mrt = MeanRisk(; r = Variance(; formulation = QuadraticRiskExpression()),
                   opt = JuMPOptimiser(;
                                       slv = [Solver(; name = :t12,
                                                     solver = Clarabel.Optimizer,
                                                     settings = tset(1e-12),
                                                     check_sol = almost),
                                              Solver(; name = :t11,
                                                     solver = Clarabel.Optimizer,
                                                     settings = tset(1e-11),
                                                     check_sol = almost)]))
    ours_d = ours_t = ours_m = oracle_d = oracle_t = pair_d = pair_t = 0.0
    for n in (10, 20), s in 0:4, k in (n == 10 ? (4, 6) : (5, 8))
        X = lnk_rows(Xs, n, s)[:, 2:(1 + n)]
        rd = ReturnsResult(; nx = ["a$i" for i in 1:n], X = X)
        cle = stated(WardLinkage(), k)
        wd = optimise(NestedClustered(; cle = cle, opti = mrd, opto = mrd), rd)
        wt = optimise(NestedClustered(; cle = cle, opti = mrt, opto = mrt), rd)
        wm = optimise(NestedClustered(; cle = cle, opti = mrm, opto = mrm), rd)
        @test maximum(assignments(wd.clr)) == k
        @test all(isfinite, wt.w)
        we = lnk_nco(X, assignments(wd.clr))
        rows = NK[(NK[:, 1] .== n) .& (NK[:, 2] .== s) .& (NK[:, 3] .== k), :]
        od = rows[rows[:, 4] .== 0, 5:(4 + n)][1, :]
        ot = rows[rows[:, 4] .== 1, 5:(4 + n)][1, :]
        ours_d = max(ours_d, maximum(abs, wd.w - we))
        ours_t = max(ours_t, maximum(abs, wt.w - we))
        ours_m = max(ours_m, maximum(abs, wm.w - we))
        oracle_d = max(oracle_d, maximum(abs, od - we))
        oracle_t = max(oracle_t, maximum(abs, ot - we))
        pair_d = max(pair_d, maximum(abs, wd.w - od))
        pair_t = max(pair_t, maximum(abs, wt.w - ot))
    end
    # The largest distance to the exact optimum, on 2026-12-04, in a plain process and under
    # the flags of CI alike (check 11 states why the default tolerances leave a gap):
    #
    # | Solve                                        | ours   | the oracle |
    # | :------------------------------------------- | :----- | :--------- |
    # | default tolerances                           | 1.2e-3 | 4.0e-4     |
    # | default tolerances, `max_step_fraction` 0.85 | 6.4e-5 |            |
    # | 1e-12, variance as a quadratic objective     | 6.0e-8 | 5.0e-6     |
    #
    # The two sides differ by 8.4e-4 at the default tolerances and by 5.0e-6 at 1e-12.
    @test ours_d <= 2e-3
    @test oracle_d <= 2e-3
    @test pair_d <= 2e-3
    @test ours_t <= 1e-6
    @test oracle_t <= 1e-5
    @test pair_t <= 1e-5
    # At the step fraction of the oracle's solver, ours is at least as close as the oracle at
    # its default tolerances, as in check 11.
    @test ours_m <= oracle_d
    @test ours_m <= 2e-4
end
