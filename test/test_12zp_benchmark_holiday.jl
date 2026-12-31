#=
A missing return changes no benchmark weight of a Cross-Sectional Factor Prior (#3191).

The benchmark weights state what the market holds. An asset with a holiday keeps its place in the
market, so an active asset with no return keeps the membership of its last row with a return. The
exposures lag the returns, so the zero-sum condition of a day reads the weights of the day before.
Before the fix a holiday of a country took it out of the condition of the next day, where it trades.
=#

@testset "A holiday changes no benchmark weight (#3191)" begin
    PO = PortfolioOptimisers
    T, N, h = 80, 12, 40
    names = ["Banks", "Energy", "Software"]
    industry = [names[mod1(i, 3)] for i in 1:N]
    function holiday_data(closed = falses(N); rows = h:h, amsk = trues(T, N),
                          emsk = trues(T, N))
        rng = StableRNG(7)
        m = 0.01 .* randn(rng, T)
        g = 0.01 .* randn(rng, T, 3)
        X = [m[t] + g[t, mod1(i, 3)] for t in 1:T, i in 1:N] .+ 0.003 .* randn(rng, T, N)
        mcap = 1e9 .* exp.(0.5 .* randn(rng, 1, N)) .*
               exp.(cumsum(0.01 .* randn(rng, T, N); dims = 1))
        mcap[:, industry .== "Software"] .*= 3
        X[rows, closed] .= NaN
        pnl = asset_panel([NumericPanelInput(; name = "market_cap", vals = mcap),
                           CategoricalPanelInput(; name = "industry",
                                                 vals = repeat(permutedims(industry), T))];
                          amsk = amsk, emsk = emsk)
        return ReturnsResult(; nx = ["a$i" for i in 1:N], X = X, pnl = pnl)
    end
    est(drop; kw...) = CrossSectionalFactorPrior(;
                                                 factors = ["market" => ConstantExposure(),
                                                            "industry" => OneHotExposure(;
                                                                                         field = "industry",
                                                                                         family = "industry")],
                                                 families = ["industry" => drop],
                                                 min_assets = 4, pe = EmpiricalPrior(),
                                                 kw...)
    rows(rd, r) = PO.port_opt_view(rd, r, :)
    function stream(pe, rd, ends)
        a = 1
        for b in ends
            pe = partial_fit!(pe, rows(rd, a:b))
            a = b + 1
        end
        return prior(pe)
    end
    finite_mask(rd) = isfinite.(rd.X)

    @testset "The membership of a row is the one of the last row with a return" begin
        X = [1.0 1.0 NaN 1.0 1.0
             NaN NaN NaN NaN 1.0
             NaN NaN 1.0 NaN NaN
             1.0 1.0 NaN 1.0 1.0]
        amsk = trues(4, 5)
        # Asset 4 delists on row 3 and comes back on row 4.
        amsk[3, 4] = false
        # Asset 2 is excluded on row 1. Asset 5 is excluded on its gap of row 3 and after it.
        emsk = copy(amsk)
        emsk[1, 2] = false
        emsk[3:4, 5] .= false
        want = Bool[1 0 0 1 1
                    1 0 0 1 1
                    1 0 1 0 1
                    1 1 1 1 0]
        @test PO.cross_sectional_benchmark_members(X, amsk, emsk) == want
        # A panel of the ingestion layer states a gap as `false` in the estimation mask.
        @test PO.cross_sectional_benchmark_members(X, amsk, emsk .& isfinite.(X)) == want
        # The rows of a stream continue a gap that started before them.
        for k in 1:4
            kept = PO.cross_sectional_benchmark_members(X[1:k, :], amsk[1:k, :],
                                                        emsk[1:k, :])
            @test PO.cross_sectional_benchmark_members(X[k:4, :], amsk[k:4, :],
                                                       emsk[k:4, :], kept[k:k, :]) ==
                  want[k:4, :]
        end
    end

    @testset "The factor returns of the other days are those of the fit with no gap" begin
        # The return of row `t` is in row `t - 1` of the factor returns, because the lag is one.
        others = setdiff(1:(T - 1), h - 1)
        for drop in [nothing; "industry=" .* names]
            full = prior(est(drop), holiday_data()).f_pr.X
            @test full[h, :] ≈ [0.00108, 0.00893, -0.00237, -0.00165] atol = 1e-5
            for closed in names
                gap = holiday_data(industry .== closed)
                f = prior(est(drop), gap).f_pr.X
                @test f[others, :] ≈ full[others, :] rtol = 1e-12
                # The closed industry is an Unseen Member on the holiday itself.
                @test abs(f[h - 1, findfirst(==(closed), names) + 1]) < 1e-16
                masked = holiday_data(industry .== closed; emsk = finite_mask(gap))
                @test prior(est(drop), masked).f_pr.X == f
            end
        end
    end

    @testset "One missing return moves no exposure that reads the benchmark weights" begin
        style = "size" =>
            CompositeExposure(; descriptors = [LogMarketCap()], family = "style")
        pe = CrossSectionalFactorPrior(; factors = ["market" => ConstantExposure(), style],
                                       min_assets = 4, pe = EmpiricalPrior())
        one = (1:N) .== 3
        p = prior(pe, holiday_data())
        q = prior(pe, holiday_data(one))
        @test q.rr.Ms == p.rr.Ms && q.rr.bw == p.rr.bw
        @test q.f_pr.X[h, :] == p.f_pr.X[h, :]
        @test iszero(q.rr.rw[h - 1, 3]) && !iszero(p.rr.rw[h - 1, 3])
    end

    @testset "An asset that the user excludes stays out on its holiday" begin
        closed = industry .== "Energy"
        emsk = trues(T, N)
        emsk[:, 2] .= false
        rr = prior(est("industry=Banks"), holiday_data(closed; emsk = emsk)).rr
        @test all(iszero, rr.bw[:, 2])
        @test all(>(0), rr.bw[:, 5])
        # An exclusion on the gap itself acts from the next row with a return.
        late = trues(T, N)
        late[h:end, 2] .= false
        rr = prior(est("industry=Banks"), holiday_data(closed; emsk = late)).rr
        @test rr.bw[h - 1, 2] > 0 && all(iszero, rr.bw[h:end, 2])
    end

    @testset "A step that ends on a holiday gives the batch fit" begin
        ds = DescriptorScores(; descriptors = [LogMarketCap()])
        rfe = FixedWeightedReturnForecast(; scores = ds, scale = 0.02)
        # The scores leave an extreme asset out, so it has no mean in either fit. The long gap
        # starts before the rows that the state carries.
        for (gap_rows, closed) in ((h:h, 1:3:N), (h:(h + 5), 1:3:N), (h:(h + 5), 1:1)),
            kw in ((;), (; rfe = rfe, lambda = 0.5))

            g = in.(1:N, Ref(closed))
            gap = holiday_data(g; rows = gap_rows)
            for rd in (gap, holiday_data(g; rows = gap_rows, emsk = finite_mask(gap))),
                drop in (nothing, "industry=Banks"),
                ends in ((h - 1, h, h + 1, T), (h, T), [30; h:(h + 7); T])

                p = prior(est(drop; kw...), rd)
                q = stream(est(drop; kw...), rd, ends)
                @test q.f_pr.X ≈ p.f_pr.X rtol = 1e-10
                @test q.rr.bw == p.rr.bw
                @test q.mu ≈ p.mu rtol = 1e-10 nans = true
                @test q.sigma ≈ p.sigma rtol = 1e-10 nans = true
            end
        end
    end
end
