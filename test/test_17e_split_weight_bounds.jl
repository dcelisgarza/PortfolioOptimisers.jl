@testset "The weight bounds of a split hold the weights of the two halves (#2938)" begin
    using PortfolioOptimisers, Test, StableRNGs, LinearAlgebra
    PO = PortfolioOptimisers
    N = 8
    X = 0.01 .* randn(StableRNG(2938), 60, N)
    v = [20, 30, 17, 27, 14, 24, 11, 21] .// 100_000
    # The assets have no correlation, so the risk of a half is `1 / sum(1 ./ v)`, and the
    # recursion runs in exact arithmetic. A zero variance takes its limit.
    function exact(v, lb, ub)
        w = ones(Rational{BigInt}, N)
        parts = [collect(1:N)]
        risk(C) = any(iszero, v[C]) ? zero(eltype(v)) : inv(sum(inv, v[C]))
        while !isempty(parts)
            parts = [p for i in parts if length(i) > 1
                     for p in (i[1:(end ÷ 2)], i[(end ÷ 2 + 1):end])]
            for (L, R) in Iterators.partition(parts, 2)
                l, r = risk(L), risk(R)
                a = iszero(l + r) ? 1 // 2 : r // (l + r)
                c = w[L[1]]
                wl = min(sum(ub[L]), max(sum(lb[L]), a * c))
                wr = min(sum(ub[R]), max(sum(lb[R]), c - wl))
                w[L] .= c - wr
                w[R] .= wr
            end
        end
        return w
    end
    ser = FixedSeriationResult(; order = collect(1:N))
    params = SchurComplementParameters(; gamma = 0.0,
                                       gamma_rule = NonMonotonicSchurComplement())
    # The vector holds `Any`, so each solve is a dynamic call. The compiler then does not infer
    # `optimise` over types that it knows in part, which takes minutes in a fresh process.
    function heads(::Type{T}, v, lb, ub) where {T}
        pr = LowOrderPrior(; X = T.(X), mu = zeros(T, N), sigma = Matrix(Diagonal(T.(v))))
        opt = HierarchicalOptimiser(; pe = pr,
                                    wb = WeightBounds(; lb = T.(lb), ub = T.(ub)))
        return Any[HierarchicalRiskParity(; opt = opt, ser = ser),
                   HierarchicalRiskParity(; r = [Variance(), Variance()], opt = opt,
                                          ser = ser),
                   SchurComplementHierarchicalRiskParity(; opt = opt, ser = ser,
                                                         params = params)]
    end
    # The largest distance of a head to the exact weights, over the three heads.
    function gap(::Type{T}, v, lb, ub) where {T}
        w = exact(v, lb, ub)
        d = 0.0
        for head in heads(T, v, lb, ub)
            res = optimise(head)
            ok = isa(res.retcode, OptimisationSuccess) && eltype(res.w) == T
            d = max(d, ok ? Float64(maximum(abs, res.w - w)) : Inf)
        end
        return d
    end
    zs, os = fill(0 // 1, N), fill(1 // 1, N)
    at(x, i, y) = (x = copy(x); x[i] = y; x)

    @testset "One floor, on each asset" begin
        # The rounding of the weight of the parts beside the floor gave weights of order one.
        @test gap(Float64, v, at(zs, 3, 45 // 100), os) <= 1e-14
        for (T, tol) in ((Float64, 1e-14), (Float32, 1e-5))
            @test maximum(gap(T, v, at(zs, i, k // 20), os) for i in 1:N, k in 1:19) <= tol
        end
    end

    @testset "A split factor of exactly zero or one, under a floor" begin
        for i in 1:N, j in 1:N
            i == j && continue
            vz = at(v, i, 0 // 1)
            lb = at(zs, j, 1 // 10)
            w = exact(vz, lb, os)
            @test w[i] == 9 // 10 && w[j] == 1 // 10
            @test gap(Float64, vz, lb, os) <= 1e-14
        end
    end

    @testset "Caps, floors and forced shorts" begin
        ub = at(fill(3 // 10, N), 7, 1 // 20)
        @test gap(Float64, v, fill(1 // 50, N), ub) <= 1e-14
        for i in 1:N
            @test gap(Float64, v, fill(-1 // 1, N), at(os, i, -1 // 20)) <= 1e-14
        end
        # The part of assets 3 and 4 has a weight of zero, then a negative weight.
        for u in (1 // 20, 1 // 100)
            ub = at(at(os, 3, -1 // 20), 4, u)
            w = exact(v, fill(-1 // 1, N), ub)
            @test w[3] == -1 // 20 && w[4] == u
            @test gap(Float64, v, fill(-1 // 1, N), ub) <= 1e-14
        end
    end

    @testset "No raw weight of the Schur head leaves its bounds" begin
        S = Matrix(Diagonal(Float64.(v)))
        pr = LowOrderPrior(; X = X, mu = zeros(N), sigma = S)
        worst = 0.0
        for i in 1:N, f in 0.05:0.05:0.95
            wb = WeightBounds(; lb = f .* (1:N .== i), ub = ones(N))
            w = PO.schur_complement_weights(pr, [collect(1:N)], wb, params)[1]
            worst = max(worst, maximum(wb.lb .- w), maximum(w .- wb.ub), abs(sum(w) - 1))
        end
        @test worst <= 1e-15
    end

    @testset "The weights of the two halves" begin
        sf = PO.split_factor_weight_constraints
        free = WeightBounds(; lb = zeros(4), ub = ones(4))
        @test sf(0.25, free, fill(0.5, 4), [1, 2], [3, 4]) == (0.125, 0.375)
        # A rounding error in place of a zero stays a rounding error.
        l, r = sf(0.4, free, fill(-2e-17, 4), [1, 2], [3, 4])
        @test abs(l) <= 2e-17 && abs(r) <= 2e-17
        # The bounds of the right half hold when the two halves cannot both hold.
        cap = WeightBounds(; lb = zeros(4), ub = fill(0.1, 4))
        l, r = sf(0.5, cap, fill(0.5, 4), [1, 2], [3, 4])
        @test r == 0.2 && l ≈ 0.3
        floor = WeightBounds(; lb = fill(0.2, 4), ub = ones(4))
        l, r = sf(0.5, floor, fill(0.5, 4), [1, 2], [3, 4])
        @test r == 0.4 && l ≈ 0.1
        # A part of zero weight holds the bounds of its halves.
        short = WeightBounds(; lb = [-1.0, 0.1], ub = [1.0, 1.0])
        @test sf(0.4, short, zeros(2), [1], [2]) == (-0.1, 0.1)
        @test sf(0.4, free, zeros(4), [1, 2], [3, 4]) == (0, 0)
        # A part of negative weight, as a negative risk gives it, whose bounds do not bind.
        wide = WeightBounds(; lb = fill(-1.0, 2), ub = ones(2))
        l, r = sf(0.4, wide, fill(-0.5, 2), [1], [2])
        @test l ≈ -0.2 && r ≈ -0.3
        # A factor of `NaN` is a different fault, and it stays.
        @test all(isnan, sf(NaN, free, ones(4), [1, 2], [3, 4]))
    end

    @testset "Bounds that no book can hold are a failure" begin
        for head in heads(Float64, v, fill(1 // 5, N), os)
            @test isa(optimise(head).retcode, OptimisationFailure)
        end
    end
end
