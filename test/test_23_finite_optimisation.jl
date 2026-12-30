@testset "Finite allocation" begin
    using PortfolioOptimisers, Clarabel, HiGHS, Test, CSV, TimeSeries, DataFrames,
          LinearAlgebra, StatsBase
    X = TimeArray(CSV.File(exampledata("SP500.csv.gz")); timestamp = :Date)[(end - 252):end]
    rd = prices_to_returns(X)
    slv = Solver(; name = :clarabel1, solver = Clarabel.Optimizer,
                 settings = Dict("verbose" => false),
                 check_sol = (; allow_local = true, allow_almost = true))
    mip_slv = Solver(; name = :highs1, solver = HiGHS.Optimizer,
                     settings = Dict("log_to_console" => false),
                     check_sol = (; allow_local = true, allow_almost = true))
    da = DiscreteAllocation(; slv = mip_slv)
    ga = GreedyAllocation(; unit = LotUnit(0.3))
    mr = MeanRisk(; obj = MaximumRatio(; rf = 4.2 / 252 / 100),
                  opt = JuMPOptimiser(; sbgt = 1, bgt = 0.5,
                                      wb = WeightBounds(; lb = -1, ub = 1), slv = slv))
    res = optimise(mr, rd)

    res_da = optimise(da,
                      FiniteAllocationInput(; w = res.w, prices = vec(values(X[end])),
                                            cash = 4206.9))
    @test isapprox(sum(res_da.cost), 4206.9 * 0.5, rtol = 5e-3)
    @test isapprox(sum(res.w[res.w .< 0]), -1, rtol = 1e-4)
    @test isapprox(res_da.shares .* vec(values(X[end])), res_da.cost)
    @test isapprox(rmsd(res.w, res_da.w), 0.01186776139758978, rtol = 5e-4)

    res_ga = optimise(ga,
                      FiniteAllocationInput(; w = res.w, prices = vec(values(X[end])),
                                            cash = 4206.9))
    @test isapprox(sum(res_ga.cost), 4206.9 * 0.5, rtol = 4e-2)
    @test isapprox(sum(res.w[res.w .< 0]), -1, rtol = 1e-4)
    @test isapprox(res_ga.shares .* vec(values(X[end])), res_ga.cost)
    # The first pass floors the lots of each target, where the old default rounded to whole
    # shares (#1966), so the book tracks its target closer than the 0.0105 of v0.33.
    @test isapprox(rmsd(res.w, res_ga.w), 0.004236803408908254, rtol = 2e-3)
    @test all(isapprox.(abs.(res_ga.shares) ./ 0.3, round.(abs.(res_ga.shares) ./ 0.3);
                        atol = 1e-8))

    mr = MeanRisk(; obj = MaximumRatio(; rf = 4.2 / 252 / 100),
                  opt = JuMPOptimiser(; sbgt = 1, bgt = 1.2,
                                      wb = WeightBounds(; lb = -1, ub = 1), slv = slv))
    res = optimise(mr, rd)

    res_da = optimise(da,
                      FiniteAllocationInput(; w = res.w, prices = vec(values(X[end])),
                                            cash = 4206.9))
    # Each side's targets sum to its cash, so the book spends the budget down to a leftover
    # that buys no further long share. The cash is what the account holds: a net budget of
    # 1.2 borrows 0.2 of the cash, so the leftover sits above `4206.9 * (1 - 1.2)`.
    @test isapprox(sum(res_da.cost) + res_da.cash, 4206.9)
    @test 0 <= res_da.cash - 4206.9 * (1 - 1.2) < minimum(vec(values(X[end]))[res.w .>= 0])
    @test isapprox(sum(res.w[res.w .< 0]), -1, rtol = 1e-3)
    @test isapprox(res_da.shares .* vec(values(X[end])), res_da.cost)
    @test isapprox(rmsd(res.w, res_da.w), 0.011295820717513184, rtol = 5e-4)

    res_ga = optimise(ga,
                      FiniteAllocationInput(; w = res.w, prices = vec(values(X[end])),
                                            cash = 4206.9))
    @test isapprox(sum(res_ga.cost), 4206.9 * 1.2, rtol = 1e-2)
    @test isapprox(sum(res.w[res.w .< 0]), -1, rtol = 1e-3)
    @test isapprox(res_ga.shares .* vec(values(X[end])), res_ga.cost)
    @test isapprox(rmsd(res.w, res_ga.w), 0.0035936195796180135, rtol = 5e-5)

    mr = MeanRisk(; obj = MaximumRatio(; rf = 4.2 / 252 / 100),
                  opt = JuMPOptimiser(; bgt = 0.8, slv = slv))
    res = optimise(mr, rd)

    res_da = optimise(da,
                      FiniteAllocationInput(; w = res.w, prices = vec(values(X[end])),
                                            cash = 4206.9))

    # A budget of 0.8 keeps 0.2 of the cash out of the book, and the cash reports it (#1961).
    @test isapprox(sum(res_da.cost) + res_da.cash, 4206.9)
    @test 0 <= res_da.cash - 4206.9 * (1 - 0.8) < minimum(vec(values(X[end]))[res.w .> 0])
    @test isapprox(res_da.shares .* vec(values(X[end])), res_da.cost)
    @test isapprox(rmsd(res.w, res_da.w), 0.001331170818965931, rtol = 5e-2)
    res_ga = optimise(ga,
                      FiniteAllocationInput(; w = res.w, prices = vec(values(X[end])),
                                            cash = 4206.9))
    @test isapprox(sum(res_ga.cost), 4206.9 * 0.8, rtol = 1e-2)
    @test isapprox(res_ga.shares .* vec(values(X[end])), res_ga.cost)
    @test isapprox(rmsd(res.w, res_ga.w), 0.00048462612411235027, rtol = 5e-3)
    @test all(isapprox.(abs.(res_ga.shares) ./ 0.3, round.(abs.(res_ga.shares) ./ 0.3);
                        atol = 1e-8))

    # `DiscreteAllocation` defaults `fb` to a `GreedyAllocation`, so every allocation
    # above walks the fallback chain of the generic `optimise`. An allocator with `fb =
    # nothing` goes through the same driver (issue #2103): the chain runs `optimise_once` once
    # and returns it unwrapped, with no fallback chain in its type.
    da_nofb = DiscreteAllocation(; slv = mip_slv, fb = nothing)
    fai = FiniteAllocationInput(; w = res.w, prices = vec(values(X[end])), cash = 4206.9)
    @test which(optimise, Tuple{typeof(da_nofb), typeof(fai)}) ==
          which(optimise, Tuple{typeof(da), typeof(fai)})
    # `fb` is the last field, so its type is the last parameter of the inferred type.
    @test all(T -> T <: DiscreteAllocationResult &&
                   last(Base.unwrap_unionall(T).parameters) === Nothing,
              Base.return_types(optimise, Tuple{typeof(da_nofb), typeof(fai)}))
    res_shortcut = optimise(da_nofb, fai)
    @test isa(res_shortcut, DiscreteAllocationResult)
    @test isnothing(res_shortcut.fb)
    @test isapprox(res_shortcut.shares .* vec(values(X[end])), res_shortcut.cost)

    # The greedy second pass buys `unit` shares at a time, so the affordability test must be
    # on `p[i] * unit`, not on `p[i]`. Testing one share alone overdrew the budget for every
    # `unit > 1` -- at `unit = 10` below it spent 15195.0 of a 10000.0 budget -- and refused
    # affordable buys for every `unit < 1`.
    w_ov = [0.35, 0.25, 0.20, 0.12, 0.08]
    p_ov = [131.7, 47.3, 903.5, 12.9, 268.4]
    cash_ov = 10_000.0
    for u in (0.3, 1, 2, 5, 10)
        r_ov = optimise(GreedyAllocation(; unit = LotUnit(u)),
                        FiniteAllocationInput(; w = w_ov, prices = p_ov, cash = cash_ov))
        spent = dot(collect(r_ov.shares), p_ov)
        @test spent <= cash_ov + eps(cash_ov)
        @test r_ov.cash >= 0
        @test isapprox(spent + r_ov.cash, cash_ov)
    end
    # `unit = 1` is the default and is unchanged by the fix: there, one share is one purchase.
    r_unit1 = optimise(GreedyAllocation(),
                       FiniteAllocationInput(; w = w_ov, prices = p_ov, cash = cash_ov))
    @test collect(r_unit1.shares) == [26.0, 52.0, 2.0, 93.0, 3.0]
    @test isapprox(r_unit1.cash, 304.30000000000075)
end
# Issue #900: a fee is a cost of the portfolio the allocator actually buys. It is priced
# on `x .* p`, the money in each position, and it is charged inside the allocation rather
# than deducted from the cash beforehand.
@testset "Finite allocation fees" begin
    using PortfolioOptimisers, HiGHS, Test, LinearAlgebra
    PO = PortfolioOptimisers
    mip_slv = Solver(; name = :highs1, solver = HiGHS.Optimizer,
                     settings = Dict("log_to_console" => false),
                     check_sol = (; allow_local = true, allow_almost = true))
    da = DiscreteAllocation(; slv = mip_slv, fb = nothing)
    ga = GreedyAllocation()

    # `prev_cash` defaults to `cash`, and it must be non-negative.
    fai = FiniteAllocationInput(; w = [0.6, 0.4], prices = [10.0, 20.0], cash = 1000.0)
    @test fai.prev_cash == fai.cash == 1000.0
    @test FiniteAllocationInput(; w = [0.6, 0.4], prices = [10.0, 20.0], cash = 1000.0,
                                prev_cash = 0.0).prev_cash == 0.0
    @test_throws DomainError FiniteAllocationInput(; w = [0.6, 0.4], prices = [10.0, 20.0],
                                                   cash = 1000.0, prev_cash = -1.0)

    # The charge is money, and it is the by-hand table of #898. On `w = [0.5, 0.5]`,
    # `p = [100.0, 200.0]`, `cash = 1e6`, `T = 252`, `l = 0.01` and `tn.val = 0.002`
    # against `w0 = [0, 0]`, a fully invested book owes `252 * 10_000` proportional,
    # `252 * 2_000` turnover and `2 * 5.0` fixed. The deleted price-carrying family
    # charged `rate * dot(w, p)`, which is `1.5` and `0.3` per period.
    fmoney = Fees(; l = 0.01, fl = 5.0, tn = Turnover(; w = [0.0, 0.0], val = 0.002))
    lsf, _ = PO.allocation_side_fees(fmoney, 252, 1e6, [true, true], Float64[], falses(2))
    @test PO.allocation_fee(lsf, [100.0, 200.0], [5000.0, 2500.0]) ==
          252 * 0.01 * 1e6 + 252 * 0.002 * 1e6 + 10.0
    # A side that states no fee is charged nothing, whatever it holds.
    @test iszero(PO.allocation_fee(nothing, [100.0, 200.0], [5000.0, 2500.0]))

    # The delta of one purchase agrees with the difference of two whole charges.
    sh0 = [3.0, 7.0]
    sh1 = [4.0, 7.0]
    @test isapprox(PO.greedy_fee_delta(lsf, [100.0, 200.0], sh0, 1, 1.0),
                   PO.allocation_fee(lsf, [100.0, 200.0], sh1) -
                   PO.allocation_fee(lsf, [100.0, 200.0], sh0))
    # A position that is opened by the purchase pays the fixed fee one time.
    @test PO.greedy_fee_delta(lsf, [100.0, 200.0], [0.0, 7.0], 1, 1.0) -
          PO.greedy_fee_delta(lsf, [100.0, 200.0], [3.0, 7.0], 1, 1.0) == 5.0

    # A long-only allocation pays the charge of the shares it bought, and the cash it
    # reports is what is left after both the shares and the fee.
    w = [0.6, 0.4]
    p = [10.0, 20.0]
    cash = 1000.0
    T = 12
    fee = Fees(; l = 0.001, fl = 2.0)
    for alloc in (da, ga)
        r = optimise(alloc,
                     FiniteAllocationInput(; w = w, prices = p, cash = cash, horizon = T,
                                           fees = fee))
        shares = collect(r.shares)
        cost = collect(r.cost)
        @test isapprox(r.fees, T * 0.001 * sum(cost) + 2.0 * count(!iszero, shares))
        @test isapprox(sum(cost) + r.cash + r.fees, cash)
        @test r.cash >= 0
        # The same book, priced by the shared verb, is the number the result reports.
        lsf2, _ = PO.allocation_side_fees(fee, T, cash, [true, true], Float64[], falses(2))
        @test isapprox(r.fees, PO.allocation_fee(lsf2, p, shares))
    end

    # A fee competes with a position, so a book that pays one buys no more than a book
    # that pays none, and the free book spends the whole budget.
    for alloc in (da, ga)
        r_free = optimise(alloc, FiniteAllocationInput(; w = w, prices = p, cash = cash))
        r_fee = optimise(alloc,
                         FiniteAllocationInput(; w = w, prices = p, cash = cash,
                                               horizon = T, fees = fee))
        @test iszero(r_free.fees)
        @test isapprox(sum(collect(r_free.cost)) + r_free.cash, cash)
        @test sum(collect(r_fee.cost)) <= sum(collect(r_free.cost))
    end

    # A fixed fee prices a small position out. The third asset is worth about 30 of the
    # 1000, and a fixed fee of 40 buys too little tracking to be worth holding.
    w3 = [0.5, 0.47, 0.03]
    p3 = [10.0, 20.0, 30.0]
    r_small = optimise(da,
                       FiniteAllocationInput(; w = w3, prices = p3, cash = 1000.0,
                                             horizon = 1, fees = Fees(; fl = 40.0)))
    @test iszero(collect(r_small.shares)[3])
    r_nofee = optimise(da, FiniteAllocationInput(; w = w3, prices = p3, cash = 1000.0))
    @test !iszero(collect(r_nofee.shares)[3])

    # `prev_cash` states the money held before the trade, so it moves the turnover fee.
    # A book that already held the target owes less than one that starts from nothing.
    ftn = Fees(; tn = Turnover(; w = [0.6, 0.4], val = 0.002))
    for alloc in (da, ga)
        r_held = optimise(alloc,
                          FiniteAllocationInput(; w = w, prices = p, cash = cash,
                                                prev_cash = cash, horizon = T, fees = ftn))
        r_fresh = optimise(alloc,
                           FiniteAllocationInput(; w = w, prices = p, cash = cash,
                                                 prev_cash = 0.0, horizon = T, fees = ftn))
        @test r_held.fees < r_fresh.fees
        # Selling out is a trade, so a book that held money and buys nothing still owes.
        # No share of a price of 1e6 is affordable out of 100, and the exit of the 1000
        # held before the trade costs `1 * 0.002 * 1000`, which 100 pays.
        r_none = optimise(alloc,
                          FiniteAllocationInput(; w = w, prices = [1e6, 1e6], cash = 100.0,
                                                prev_cash = cash, horizon = 1, fees = ftn))
        @test all(iszero, collect(r_none.shares))
        @test isapprox(r_none.fees, 0.002 * cash)
        @test isapprox(r_none.cash, 100.0 - 0.002 * cash)
    end

    # A fee larger than the cash makes the budget of the MIP infeasible. The model then
    # holds no finite value, so the book is read as empty and the return code carries the
    # failure rather than the read-back raising on the conversion to `Int`.
    r_broke = optimise(da,
                       FiniteAllocationInput(; w = w, prices = [1e6, 1e6], cash = 1.0,
                                             prev_cash = cash, horizon = T, fees = ftn))
    @test isa(r_broke.retcode, PortfolioOptimisers.OptimisationFailure)
    @test all(iszero, collect(r_broke.shares))
    @test isapprox(r_broke.fees, T * 0.002 * cash)
    # The greedy allocator has no budget constraint to break, so it answers the same book
    # and reports the debt as a negative leftover.
    r_broke_g = optimise(ga,
                         FiniteAllocationInput(; w = w, prices = [1e6, 1e6], cash = 1.0,
                                               prev_cash = cash, horizon = T, fees = ftn))
    @test all(iszero, collect(r_broke_g.shares))
    @test isapprox(r_broke_g.fees, T * 0.002 * cash)
    @test r_broke_g.cash < 0

    # A long-short book charges each side its own rates, and the reported fee is never
    # signed. `l` and `fl` reach the long side, `s` and `fs` the short one.
    wls = [0.7, -0.3]
    fls = Fees(; l = 0.001, s = 0.004, fl = 1.0, fs = 3.0)
    for alloc in (da, ga)
        rls = optimise(alloc,
                       FiniteAllocationInput(; w = wls, prices = p, cash = cash,
                                             horizon = T, fees = fls))
        money = collect(rls.shares) .* p
        @test rls.fees > 0
        @test isapprox(rls.fees,
                       T * (0.001 * money[1] - 0.004 * money[2]) +
                       1.0 * !iszero(money[1]) +
                       3.0 * !iszero(money[2]))
    end
    # #1518: a negative short rate is a credit, so the short side's fee falls as its money
    # grows. The fixed fee's binary needs a share bound, and the credit raises it to
    # `cash / (p (1 + T s))`.
    fcr = Fees(; l = 0.002, s = -0.002, fl = 1.0, fs = 3.0)
    for alloc in (da, ga)
        rcr = optimise(alloc,
                       FiniteAllocationInput(; w = wls, prices = p, cash = cash,
                                             horizon = T, fees = fcr))
        money = collect(rcr.shares) .* p
        @test !iszero(money[2])
        @test isapprox(rcr.fees,
                       T * (0.002 * money[1] + 0.002 * money[2]) +
                       1.0 * !iszero(money[1]) +
                       3.0 * !iszero(money[2]))
    end
    # A credit that pays the whole position over the horizon leaves the cash no bound on
    # the share count, so the binary of the fixed fee has none either.
    @test_throws DomainError optimise(da,
                                      FiniteAllocationInput(; w = wls, prices = p,
                                                            cash = cash, horizon = T,
                                                            fees = Fees(; l = 2 / T,
                                                                        s = -2 / T,
                                                                        fs = 3.0)))
end
# Issue #914: an optimisation that reduced to its Investable Mask hands the allocator a
# **two-axis** `Fees` beside a **full-length** `w`. The input carries the mask, the fee is
# lifted back onto the axis the weights live on, and ADR 0121's two liquidation carriers
# are charged inside the allocation's own model, on the money the forced exit sold.
@testset "Finite allocation over a reduced universe" begin
    using PortfolioOptimisers, HiGHS, Test, LinearAlgebra
    PO = PortfolioOptimisers
    mip_slv = Solver(; name = :highs1, solver = HiGHS.Optimizer,
                     settings = Dict("log_to_console" => false),
                     check_sol = (; allow_local = true, allow_almost = true))
    da = DiscreteAllocation(; slv = mip_slv, fb = nothing)
    ga = GreedyAllocation()

    @testset "`lift_fees` inverts the two-axis view" begin
        # Four assets, the second of which leaves the universe.
        Xf = ones(3, 4)
        imsk = BitVector([true, false, true, true])
        i = findall(imsk)
        full = Fees(;
                    tn = Turnover(; w = [0.1, 0.2, 0.3, 0.4],
                                  val = [0.001, 0.002, 0.003, 0.004]),
                    l = [0.01, 0.02, 0.03, 0.04], s = [0.05, 0.06, 0.07, 0.08],
                    fl = [1.0, 2.0, 3.0, 4.0], fs = [5.0, 6.0, 7.0, 8.0],
                    lq = Turnover(; w = [0.1, 0.2, 0.3, 0.4],
                                  val = [0.011, 0.012, 0.013, 0.014]),
                    flq = Turnover(; w = [0.1, 0.2, 0.3, 0.4],
                                   val = [9.0, 10.0, 11.0, 12.0]))
        red = PO.investable_fees_view(full, imsk, Xf)
        # The door reduces the five holding fields to the mask and the two carriers to its
        # complement, which is the pair of lengths #914 reported at the allocator's door,
        # and marks the fee with the mask it lifts at (#1067).
        @test length(red.l) == 3
        @test length(red.lq.w) == 1
        @test red.imsk == imsk
        lift = PO.lift_fees(red)
        @test isnothing(lift.imsk)
        # Every per-asset field comes back at the full width, zero where it says nothing.
        @test lift.l == [0.01, 0.0, 0.03, 0.04]
        @test lift.s == [0.05, 0.0, 0.07, 0.08]
        @test lift.fl == [1.0, 0.0, 3.0, 4.0]
        @test lift.fs == [5.0, 0.0, 7.0, 8.0]
        @test lift.tn.w == [0.1, 0.0, 0.3, 0.4]
        @test lift.tn.val == [0.001, 0.0, 0.003, 0.004]
        # The carriers lift at the complement, so they are non-zero exactly where the
        # holding fields are zero.
        @test lift.lq.w == [0.0, 0.2, 0.0, 0.0]
        @test lift.lq.val == [0.0, 0.012, 0.0, 0.0]
        @test lift.flq.w == [0.0, 0.2, 0.0, 0.0]
        @test lift.flq.val == [0.0, 10.0, 0.0, 0.0]
        # A lift charges what the reduced fee charged: the entries it added are zero.
        @test isapprox(PO.calc_liquidation_fees(red.lq), PO.calc_liquidation_fees(lift.lq))
        @test isapprox(PO.calc_fixed_liquidation_fees(red.flq, red.kwargs),
                       PO.calc_fixed_liquidation_fees(lift.flq, lift.kwargs))
        # A fee that states neither carrier owes no forced exit, and neither does a
        # `nothing` fee: the two methods answer a zero in the type the horizon and the
        # cash promote to.
        @test iszero(PO.allocation_liquidation_fee(nothing, 2, 1e4))
        @test iszero(PO.allocation_liquidation_fee(Fees(; l = 0.01), 2, 1e4))
        # An unmarked fee is on the full universe already, so it lifts nothing, and so
        # does a `nothing` fee. A scalar rate carries through a lift.
        @test PO.lift_fees(full) === full
        @test isnothing(PO.lift_fees(nothing))
        @test PO.lift_fees(Fees(; l = 0.01, imsk = imsk)).l == 0.01
        @test isnothing(PO.lift_fees(Fees(; l = 0.01, imsk = imsk)).lq)
    end

    # The reproduction of #914, in shape. `w` is on the full universe with a zero at the
    # asset that left, `l` is on the three investable assets, and the two carriers are on
    # the one that exited.
    w = [0.5, 0.0, 0.3, 0.2]
    prices = [10.0, 20.0, 30.0, 40.0]
    imsk = BitVector([true, false, true, true])
    cash = 1e4
    T = 2
    fees = Fees(; l = [0.001, 0.002, 0.003], lq = Turnover(; w = [0.25], val = [0.01]),
                flq = Turnover(; w = [0.25], val = [5.0]), imsk = imsk)
    # `prev_cash` defaults to `cash`, so the exit sold `1e4 * 0.25`. `lq` is a rate over
    # `T` periods and `flq` is a currency amount charged one time.
    liq = T * 0.01 * cash * 0.25 + 5.0
    lfull = [0.001, 0.0, 0.002, 0.003]

    @testset "the mask lets a reduced fee meet full-length weights" begin
        fai = FiniteAllocationInput(; w = w, prices = prices, cash = cash, horizon = T,
                                    fees = fees, imsk = imsk)
        @test fai.imsk === imsk
        # An unmarked fee is a statement over the whole universe, so the input refuses a
        # reduced fee that does not say so. That was the `BoundsError` of #914.
        for kw in ((;), (; imsk = imsk))
            @test_throws DimensionMismatch FiniteAllocationInput(; w = w, prices = prices,
                                                                 cash = cash, horizon = T,
                                                                 fees = PO.rebuild_struct(fees,
                                                                                          (;
                                                                                           imsk = nothing)),
                                                                 kw...)
        end
        for alloc in (da, ga)
            r = optimise(alloc, fai)
            cost = collect(r.cost)
            # The whole charge: the proportional rate on the money bought, plus the
            # constant forced exit.
            @test isapprox(r.fees, T * LinearAlgebra.dot(lfull, cost) + liq)
            # The money adds up: the shares, the cash left and the fee are the budget.
            @test isapprox(sum(cost) + r.cash + r.fees, cash)
            @test r.cash >= 0
        end
        # The greedy walk never buys an asset whose target weight is zero, so the asset
        # that left the universe holds nothing.
        @test iszero(collect(optimise(ga, fai).cost)[2])
    end

    @testset "the forced exit is charged whatever the book buys" begin
        # The exit is a constant, so a book with no cash to spend still owes it, and a
        # book that pays no other fee owes it alone.
        fai = FiniteAllocationInput(; w = w, prices = prices, cash = cash, horizon = T,
                                    fees = Fees(; lq = Turnover(; w = [0.25], val = [0.01]),
                                                flq = Turnover(; w = [0.25], val = [5.0]),
                                                imsk = imsk))
        for alloc in (da, ga)
            r = optimise(alloc, fai)
            @test isapprox(r.fees, liq)
            @test isapprox(sum(collect(r.cost)) + r.cash + r.fees, cash)
        end
        # A short book still pays the exit, which falls on its long side.
        fais = FiniteAllocationInput(; w = [-0.6, -0.4, 0.0], prices = [10.0, 20.0, 30.0],
                                     cash = cash, horizon = T,
                                     fees = Fees(;
                                                 lq = Turnover(; w = [0.25], val = [0.01]),
                                                 imsk = BitVector([1, 1, 0])))
        rs = optimise(ga, fais)
        @test isapprox(rs.fees, T * 0.01 * cash * 0.25)
        # A side with no asset still owes the charge that its `SideFees` states.
        sf = PO.SideFees(T, nothing, nothing, nothing, nothing, 25.0)
        for side in (PO.finite_sub_allocation!(Float64[], Float64[], 1, cash, 0.0, sf, ga),
                     PO.finite_sub_allocation(Float64[], Float64[], 1, cash, 0.0, sf, da))
            @test side[4] == cash - 25.0
            @test side[5] == 25.0
        end
    end

    @testset "the fee of the input takes the door of every fit" begin
        # The caller states every term over the whole universe, the exits included.
        full = Fees(; l = [0.001, 0.002, 0.003, 0.004],
                    tn = Turnover(; w = fill(0.25, 4), val = 0.001),
                    lq = Turnover(; w = fill(0.25, 4), val = [0.01, 0.02, 0.03, 0.04]),
                    flq = Turnover(; w = fill(0.25, 4), val = [1.0, 2.0, 3.0, 4.0]))
        mk(; kw...) = FiniteAllocationInput(; w = w, prices = prices, cash = cash,
                                            horizon = T, kw...)
        # No mask: no asset left, so no exit is charged. It was the whole book.
        fn = mk(; fees = full)
        @test isnothing(fn.fees.lq) && isnothing(fn.fees.flq)
        @test optimise(ga, fn).fees == optimise(ga,
                   mk(; fees = PO.rebuild_struct(full, (; lq = nothing, flq = nothing)))).fees
        # With a mask, the exit is that of the asset that left. It was a `DimensionMismatch`.
        fm = mk(; fees = full, imsk = imsk)
        @test fm.fees.imsk == imsk
        @test fm.fees.lq.val == [0.02] && fm.fees.flq.val == [2.0]
        @test optimise(ga, fm).fees ==
              optimise(ga, mk(; fees = PO.investable_fees_view(full, imsk, 4))).fees
        # A result with a mask takes a fee of the caller over the whole universe.
        res = PO.NaiveOptimisationResult(; pr = nothing, wb = nothing,
                                         retcode = PO.OptimisationSuccess(),
                                         w = [0.5, 0.3, 0.2], imsk = imsk, fb = nothing)
        @test FiniteAllocationInput(res; prices = prices, horizon = T, fees = full).fees.lq.val ==
              [0.02]
        # Each vector of the fee must be on the universe of `w`.
        for bad in
            (Fees(; l = [0.1, 0.2]), Fees(; s = [0.1, 0.2]), Fees(; fl = [0.1, 0.2]),
             Fees(; fs = [0.1, 0.2]), Fees(; tn = Turnover(; w = [0.5, 0.5])),
             Fees(; lq = Turnover(; w = [0.5, 0.5], val = 0.1)),
             Fees(; flq = Turnover(; w = [0.5, 0.5], val = [1.0, 2.0])))
            @test_throws DimensionMismatch mk(; fees = bad)
            @test_throws DimensionMismatch mk(; fees = bad, imsk = imsk)
        end
    end

    @testset "the input reads what a fitted optimisation carries" begin
        # `EqualWeighted` fits no prior estimator, so its result carries the window it saw
        # rather than a prior result, and it carries no fee at all.
        rd = ReturnsResult(; nx = ["a", "b", "c", "d"],
                           X = [0.01 0.02 0.03 0.04
                                -0.01 0.00 0.02 -0.02
                                0.02 0.01 -0.01 0.03])
        res = optimise(EqualWeighted(), rd)
        fai = FiniteAllocationInput(res; prices = prices, cash = cash)
        @test fai.w == res.w
        @test isnothing(fai.fees)
        @test fai.imsk == PO.result_investable_mask(res)
        # The horizon falls back to the observation count of what the result carries.
        @test fai.horizon == size(rd.X, 1) == 3
        # Every stated keyword wins over the result.
        @test FiniteAllocationInput(res; prices = prices, cash = cash, horizon = 7).horizon ==
              7
        @test FiniteAllocationInput(res; prices = prices, cash = cash, w = w).w == w
        faif = FiniteAllocationInput(res; prices = prices, cash = cash, horizon = T,
                                     fees = fees, imsk = imsk)
        # A marked fee stays as it is (#1067).
        @test faif.fees === fees
        @test faif.fees.imsk == imsk == faif.imsk
        # A marked fee supplies the mask the caller leaves out, and a marked fee beside a
        # different mask is refused, so the fee is the one source of the axes it is on.
        marked = faif.fees
        faim = FiniteAllocationInput(; w = faif.w, prices = prices, cash = cash,
                                     horizon = T, fees = marked)
        @test faim.fees === marked && faim.imsk == imsk
        @test_throws ArgumentError FiniteAllocationInput(; w = w, prices = prices,
                                                         cash = cash, horizon = T,
                                                         fees = marked,
                                                         imsk = BitVector([1, 1, 0, 1]))
        # A marked fee allocates as the hand-built input does.
        @test optimise(ga, faim).fees == optimise(ga, faif).fees
        # A result carrying no prior at all derives no horizon, and the input then takes
        # the caller's — and only a fee needs one.
        res0 = PO.NaiveOptimisationResult(; pr = nothing, wb = nothing,
                                          retcode = PO.OptimisationSuccess(),
                                          w = [0.5, 0.5], fb = nothing)
        @test isnothing(PO.allocation_horizon(res0))
        fai0 = FiniteAllocationInput(res0; prices = [10.0, 20.0], cash = 1000.0)
        @test fai0.w == [0.5, 0.5]
        @test isnothing(fai0.horizon)
        @test isnothing(fai0.fees)
        @test isnothing(fai0.imsk)
    end

    @testset "the input refuses a mask that cannot be its own" begin
        @test_throws DimensionMismatch FiniteAllocationInput(; w = w, prices = prices,
                                                             imsk = BitVector([true, true]))
        @test_throws PortfolioOptimisers.IsEmptyError FiniteAllocationInput(; w = w,
                                                                            prices = prices,
                                                                            imsk = falses(4))
    end
end
@testset "A finite allocation records the fallback chain that answered it (#1024)" begin
    using PortfolioOptimisers, Test
    PO = PortfolioOptimisers
    fai = FiniteAllocationInput(; w = [0.6, 0.4], prices = [10.0, 20.0], cash = 1000.0)
    # A solver-less discrete allocation fails, and the greedy default answers: the answer
    # carries the `(estimator, result)` pair of the failure.
    da = DiscreteAllocation(; slv = Solver(; name = :none, solver = nothing))
    res = optimise(da, fai)
    @test isa(res, GreedyAllocationResult)
    @test isa(res.retcode, OptimisationSuccess)
    @test isa(res.fb, PO.FbChain)
    @test length(res.fb) == 1
    @test res.fb[1][1] === da
    @test isa(res.fb[1][2], DiscreteAllocationResult)
    @test isa(res.fb[1][2].retcode, OptimisationFailure)
    @test isnothing(res.fb[1][2].fb)
    # A finite result's `fb` admits a finite fallback estimator, which is what the finite
    # rebuild takes; it was bound to the continuous alias before.
    @test PO.factory(res, GreedyAllocation()).fb == GreedyAllocation()
    @test isnothing(PO.factory(res, nothing).fb)
end
@testset "The docstrings of 03_GreedyFiniteAllocation.jl against numbers" begin
    using PortfolioOptimisers, Test, StableRNGs
    PO = PortfolioOptimisers

    # The two passes as the `# Mathematical definition` of `GreedyAllocation` states them,
    # on one long side. `F` is `allocation_fee`, and each `ΔF` is a difference of two
    # whole fees, so this checks `greedy_fee_delta` as well. `unit` is the lot unit, one
    # number for every asset or one value for each asset.
    function documented_greedy(w, p, C, unit, sf)
        N = length(w)
        o = sortperm(w; rev = true)
        w = w[o] / sum(w[o])
        p = p[o]
        l = isa(unit, Number) ? fill(unit, N) : unit[o]
        sfo = PO.permute_side_fees(sf, o)
        F = x -> PO.allocation_fee(sfo, p, x)
        x = zeros(N)
        r = C - F(x)
        for i in 1:N
            y = copy(x)
            y[i] = l[i] * floor(w[i] * C / (p[i] * l[i]))
            c = y[i] * p[i] + F(y) - F(x)
            if c > r
                break
            end
            r -= c
            x = y
        end
        while r > 0
            held = sum(x .* p)
            d = w - (iszero(held) ? zeros(N) : x .* p / held)
            best = 0
            for i in 1:N
                y = copy(x)
                y[i] += l[i]
                if p[i] * l[i] + F(y) - F(x) <= r &&
                   d[i] > 0 &&
                   (best == 0 || d[i] > d[best])
                    best = i
                end
            end
            if best == 0
                break
            end
            y = copy(x)
            y[best] += l[best]
            r -= p[best] * l[best] + F(y) - F(x)
            x = y
        end
        xo = similar(x)
        xo[o] = x
        return xo, C - sum(x .* p) - F(x)
    end
    rng = StableRNG(907)
    for _ in 1:200
        N = rand(rng, 2:7)
        w = rand(rng, N) .^ 2
        if rand(rng) < 0.3
            w[rand(rng, 1:N)] = 0.0
        end
        w ./= sum(w)
        p = round.(1 .+ 300 * rand(rng, N); digits = 2)
        C = round(100 + 20_000 * rand(rng); digits = 2)
        # A scalar lot unit, or one lot unit for each asset that mixes fractions and lots.
        unit = rand(rng, (1, 2, 5, 0.5, 0.001, :vector))
        if unit === :vector
            unit = [rand(rng, (0.001, 0.5, 1.0, 10.0)) for _ in 1:N]
        end
        T = rand(rng, (1, 3))
        w0 = rand(rng, N)
        w0 ./= sum(w0)
        fee = rand(rng,
                   (nothing, Fees(; l = 0.001),
                    Fees(; l = rand(rng, N) / 500, fl = 2.0,
                         tn = Turnover(; w = w0, val = rand(rng, N) / 200))))
        r = optimise(GreedyAllocation(; unit = LotUnit(unit)),
                     FiniteAllocationInput(; w = w, prices = p, cash = C, horizon = T,
                                           fees = fee))
        lsf, _ = PO.allocation_side_fees(fee, T, C, trues(N), Float64[], falses(N))
        x, cash = documented_greedy(w, p, C, unit, lsf)
        @test collect(r.shares) ≈ x
        @test isapprox(r.cash, cash; atol = 1e-8)
    end

    # When the first pass buys nothing, the realised weight is zero rather than 0 / 0, so
    # the deficit is the target and an asset with a zero target is never bought. The old
    # code bought one share of the second asset here, from a deficit of NaN.
    r0 = optimise(GreedyAllocation(),
                  FiniteAllocationInput(; w = [1.0, 0.0], prices = [200.0, 1.0],
                                        cash = 150.0))
    @test collect(r0.shares) == [0.0, 0.0]
    @test r0.cash == 150.0
    # A side whose target weights are all zero buys nothing. The long side of this short
    # book holds one zero weight, and the old code renormalised it to NaN.
    rz = optimise(GreedyAllocation(),
                  FiniteAllocationInput(; w = [-1.0, 0.0], prices = [10.0, 20.0],
                                        cash = 100.0))
    @test collect(rz.shares) == [-10.0, 0.0]
    @test collect(rz.w) == [-1.0, 0.0]
    # The short sale gives its 100 to the account, beside the cash of 100 (#1961).
    @test rz.cash == 200.0

    # `finite_sub_allocation!` changes none of its arguments.
    ga = GreedyAllocation()
    wv = [0.3, 0.5]
    PO.finite_sub_allocation!(view(wv, 1:2), [10.0, 20.0], 1, 1000.0, 1.0, nothing, ga)
    @test wv == [0.3, 0.5]
    # An empty side still pays the forced exit, out of its cash.
    sf = PO.SideFees(1, nothing, nothing, nothing, nothing, 7.0)
    re = PO.finite_sub_allocation!(Float64[], Float64[], 1, 100.0, 0.0, sf, ga)
    @test isempty(re[1]) && isempty(re[2]) && isempty(re[3])
    @test re[4] == 93.0
    @test re[5] == 7.0

    # The turnover term of `greedy_fee_delta` is negative when the purchase moves the
    # position towards the money it held before the trade, and the delta is still the
    # difference of two whole fees.
    f = Fees(; l = [0.01, 0.02], fl = [5.0, 3.0],
             tn = Turnover(; w = [0.4, 0.6], val = [0.002, 0.004]))
    lsf, _ = PO.allocation_side_fees(f, 12, 1e4, [true, true], Float64[], falses(2))
    p = [100.0, 200.0]
    sh = [10.0, 0.0]
    @test isapprox(PO.greedy_fee_delta(lsf, p, sh, 1, 2.0),
                   12 * 0.01 * 200 + 12 * 0.002 * (abs(1200 - 4000) - abs(1000 - 4000)))
    @test isapprox(PO.greedy_fee_delta(lsf, p, sh, 1, 2.0),
                   PO.allocation_fee(lsf, p, sh + [2.0, 0.0]) -
                   PO.allocation_fee(lsf, p, sh))
    @test isapprox(PO.greedy_fee_delta(lsf, p, sh, 2, 3.0),
                   PO.allocation_fee(lsf, p, sh + [0.0, 3.0]) -
                   PO.allocation_fee(lsf, p, sh))
    @test iszero(PO.greedy_fee_delta(nothing, p, sh, 1, 2.0))

    # A `GreedyAllocation` with or without a fallback goes through the one generic
    # `optimise` (issue #2103), and the greedy passes answer it.
    fai = FiniteAllocationInput(; w = [0.6, 0.4], prices = p, cash = 1e4)
    gfb = GreedyAllocation(; fb = GreedyAllocation())
    @test which(optimise, Tuple{typeof(gfb), typeof(fai)}) ==
          which(optimise, Tuple{typeof(ga), typeof(fai)})
    rfb = optimise(gfb, fai)
    @test isa(rfb, GreedyAllocationResult)
    @test collect(rfb.shares) == collect(optimise(ga, fai).shares)
end
# Issue #906: the sweep of `02_DiscreteFiniteAllocation.jl`. Each claim of the docstrings is
# checked with numbers: the four error formulations against an enumeration of every
# affordable book, the target money of a side, and the model entries of the fee.
# `JuMP` must be bound before the testset below expands its macros.
using JuMP
@testset "Discrete allocation: the programme, checked against enumeration (#906)" begin
    using PortfolioOptimisers, HiGHS, Clarabel, Pajarito, JuMP, Test, LinearAlgebra
    PO = PortfolioOptimisers
    mip_slv = Solver(; name = :highs1, solver = HiGHS.Optimizer,
                     settings = Dict("log_to_console" => false),
                     check_sol = (; allow_local = true, allow_almost = true))
    # HiGHS takes no cone, so the two `Squared` formulations need a conic MIP solver.
    conic_slv = Solver(; name = :pajarito,
                       solver = optimizer_with_attributes(Pajarito.Optimizer,
                                                          "verbose" => false,
                                                          "oa_solver" =>
                                                              optimizer_with_attributes(HiGHS.Optimizer,
                                                                                        JuMP.MOI.Silent() =>
                                                                                            true),
                                                          "conic_solver" =>
                                                              optimizer_with_attributes(Clarabel.Optimizer,
                                                                                        "verbose" =>
                                                                                            false)),
                       check_sol = (; allow_local = true, allow_almost = true))
    abs_dev = AbsoluteWeightDeviation()
    wfs = (ErrorWeightFinaliser(; dev = abs_dev),
           ErrorWeightFinaliser(; norm = L2Norm(), dev = abs_dev), ErrorWeightFinaliser(),
           ErrorWeightFinaliser(; norm = L2Norm()))
    da(wf) = DiscreteAllocation(; slv = conic_slv, wf = wf, fb = nothing)

    @testset "validation" begin
        @test_throws PO.IsEmptyError DiscreteAllocation(; slv = Solver[])
        @test_throws DomainError DiscreteAllocation(; slv = mip_slv, sc = 0)
        @test_throws DomainError DiscreteAllocation(; slv = mip_slv, so = -1)
        # An infinite scale put an infinite coefficient in each row or in the objective.
        @test_throws DomainError DiscreteAllocation(; slv = mip_slv, sc = Inf)
        @test_throws DomainError DiscreteAllocation(; slv = mip_slv, so = Inf)
    end

    @testset "each formulation solves the programme its docstring states" begin
        # The objective of the docstring, written out by hand: the error term `e` plus the
        # leftover cash, over every book the cash affords.
        function objective(wf, w, p, C, x)
            we = map(v -> iszero(v) ? eps(eltype(w)) : v, w)
            r = C - dot(x, p)
            q = isa(wf.norm, L1Norm) ? 1 : 2
            return r + if isa(wf.dev, AbsoluteWeightDeviation)
                norm(w * C - x .* p, q)
            else
                C * norm((x .* p) ./ (we * C) .- 1, q)
            end
        end
        function enumerate_best(wf, w, p, C)
            best = (Inf, Int[])
            ub = floor.(Int, C ./ p)
            for i in 0:ub[1], j in 0:ub[2], k in 0:ub[3]
                x = [i, j, k]
                dot(x, p) > C && continue
                o = objective(wf, w, p, C, x)
                o < best[1] && (best = (o, x))
            end
            return best
        end
        # The weights sum to 0.8, so the long side's cash is 0.8 of the cash, and the side's
        # own weights are normalised before they are multiplied by it.
        w = [0.36, 0.28, 0.16]
        p = [13.0, 29.0, 47.0]
        cash = 750.0
        C = 0.8 * cash
        for wf in wfs
            r = optimise(da(wf), FiniteAllocationInput(; w = w, prices = p, cash = cash))
            obj, x = enumerate_best(wf, w / sum(w), p, C)
            @test isa(r.retcode, OptimisationSuccess)
            @test collect(r.shares) == x
            @test isapprox(JuMP.objective_value(r.l_model), obj; rtol = 1e-6)
            # The objective is `e + r`: `u` under an absolute error, `C u` under a relative one.
            m = r.l_model
            e = JuMP.value(m[:u]) * (isa(wf.dev, RelativeWeightDeviation) ? C : 1)
            @test isapprox(JuMP.objective_value(m), e + JuMP.value(m[:r]); rtol = 1e-6)
            # The error row is registered as `cerr`, for every norm and deviation.
            @test haskey(m, :cerr)
        end
    end

    @testset "a side's targets sum to its cash" begin
        # A long-only book with a budget of 0.8 spends the whole side cash, 1000 of 1250,
        # and the exact book of the target is reachable. The 250 outside the budget is the
        # cash of the account (#1961).
        fai = FiniteAllocationInput(; w = [0.4, 0.4], prices = [10.0, 100.0], cash = 1250.0)
        for wf in wfs
            r = optimise(da(wf), fai)
            @test collect(r.shares) == [50.0, 5.0]
            @test r.cash == 250.0
            @test collect(r.w) == [0.4, 0.4]
        end
        # A long-short book: each side's targets sum to its own cash.
        rls = optimise(DiscreteAllocation(; slv = mip_slv, fb = nothing),
                       FiniteAllocationInput(; w = [0.9, 0.6, -0.5],
                                             prices = [9.0, 6.0, 5.0], cash = 900.0))
        @test collect(rls.shares) == [90.0, 90.0, -90.0]
        # A long side whose weights are all zero keeps them, and buys nothing.
        r0 = optimise(DiscreteAllocation(; slv = mip_slv, fb = nothing),
                      FiniteAllocationInput(; w = [0.0, -1.0], prices = [10.0, 20.0],
                                            cash = 1000.0))
        @test collect(r0.shares) == [0.0, -50.0]
    end

    @testset "a relative error is priced in money" begin
        # The 50/50 book is 71 and 5 shares with 3 left idle. A relative error with no unit
        # beside the idle cash gives up the tracking, 100 and 3 shares, to spend those 3.
        fai = FiniteAllocationInput(; w = [0.5, 0.5], prices = [7.0, 100.0], cash = 1000.0)
        for wf in wfs
            r = optimise(da(wf), fai)
            @test collect(r.shares) == [71.0, 5.0]
            @test isapprox(r.cash, 3.0)
        end
        # A zero target weight is replaced by `eps` on a copy, so the division is defined and
        # the caller's weights do not change.
        w = [0.5, 0.0, 0.5]
        wc = copy(w)
        for wf in wfs[3:4]
            r = optimise(da(wf),
                         FiniteAllocationInput(; w = w, prices = [10.0, 20.0, 100.0],
                                               cash = 1000.0))
            @test collect(r.shares) == [50.0, 0.0, 5.0]
        end
        @test w == wc
        model = JuMP.Model()
        JuMP.@expression(model, sc, 1)
        JuMP.@variables(model, begin
                            x[1:3] >= 0, Int
                            u
                        end)
        wv = [0.5, 0.0, 0.5]
        err = PO.set_discrete_error!(model, wv, [10.0, 20.0, 100.0], 1000.0,
                                     ErrorWeightFinaliser())
        @test wv == [0.5, 0.0, 0.5]
        @test isequal(err, 1000.0 * u)
    end

    @testset "the fee rows" begin
        w = [0.6, 0.4]
        p = [10.0, 20.0]
        fee = Fees(; tn = Turnover(; w = [0.6, 0.4], val = 0.002), fl = 2.0, l = 0.001)
        r = optimise(DiscreteAllocation(; slv = mip_slv, fb = nothing),
                     FiniteAllocationInput(; w = w, prices = p, cash = 1000.0,
                                           prev_cash = 500.0, horizon = 3, fees = fee))
        m = r.l_model
        for k in
            (:money, :fee_prop, :fee_tn, :fee_fixed, :fee, :t_ftn, :b, :cftn_ub, :cftn_lb,
             :cb_ub, :cb_lb, :cr, :r, :x, :u, :sc, :so, :cerr)
            @test haskey(m, k)
        end
        x = JuMP.value.(m[:x])
        money = x .* p
        # `b` is the indicator of a held position.
        @test JuMP.value.(m[:b]) ≈ Float64.(x .> 0.5)
        # `t_ftn` is an epigraph of the money traded, so it never lies below it.
        @test all(JuMP.value.(m[:t_ftn]) .>= abs.(money - 500.0 * w) .- 1e-6)
        # The model fee bounds the fee of the book, and the reported fee is the exact one:
        # 3 * 0.001 * 990 + 3 * 0.002 * 490 + 2 * 2 on this book.
        lsf, _ = PO.allocation_side_fees(fee, 3, 500.0, [true, true], Float64[], falses(2))
        @test JuMP.value(m[:fee]) >= r.fees - 1e-6
        @test r.fees == PO.allocation_fee(lsf, p, collect(r.shares))
        @test isapprox(r.fees, 3 * 0.001 * 990 + 3 * 0.002 * 490 + 2 * 2)
        # The budget row holds the fee inside the leftover cash.
        @test JuMP.value(m[:r]) >= r.fees - 1e-6
    end

    @testset "a failed side warns by name" begin
        # A solver-less allocation fails on both sides of a long-short book, and each side
        # warns in turn: the short side is solved first.
        fai = FiniteAllocationInput(; w = [0.7, -0.3], prices = [10.0, 20.0], cash = 1000.0)
        da0 = DiscreteAllocation(; slv = Solver(; name = :none, solver = nothing),
                                 fb = nothing)
        r = @test_logs((:warn, r"s_retcode"), (:warn, r"l_retcode"), match_mode = :any,
                       optimise(da0, fai))
        @test isa(r.retcode, OptimisationFailure)
        @test isa(r.s_retcode, OptimisationFailure)
        @test isa(r.l_retcode, OptimisationFailure)
        @test all(iszero, collect(r.shares))
    end
end
@testset "The docstrings of 01_Base_FiniteAllocation.jl against numbers" begin
    using PortfolioOptimisers, Test, StableRNGs
    PO = PortfolioOptimisers
    rng = StableRNG(905)

    # `setup_alloc_optim`: the two side budgets of its `# Mathematical definition`, and the
    # consequence it states.
    w = [0.5, -0.2, 0.0, 0.7]
    lbgt, sbgt, lidx, sidx = PO.setup_alloc_optim(w)
    @test (lbgt, sbgt) == (1.2, 0.2)
    @test lidx == [true, false, true, true]
    @test sidx == .!lidx
    @test sum(w) ≈ lbgt - sbgt
    lbgt, sbgt, lidx, sidx = PO.setup_alloc_optim([0.5, 0.0, 0.5])
    @test isempty(sidx) && all(lidx)
    @test (lbgt, sbgt) == (1.0, 0.0)

    # `allocation_turnover_money`: a position that changes side has a negative previous
    # money, and the short side's money is negated.
    tn = Turnover(; w = [-0.2, 1.2, 0.3, -0.3], val = [0.01, 0.02, 0.03, 0.04])
    lidx = [true, true, false, false]
    lv, lprev = PO.allocation_turnover_money(tn, 100.0, lidx, false)
    sv, sprev = PO.allocation_turnover_money(tn, 100.0, .!lidx, true)
    @test collect(lprev) ≈ [-20.0, 120.0]
    @test collect(sprev) ≈ [-30.0, 30.0]
    @test collect(lv) == [0.01, 0.02]
    @test collect(sv) == [0.03, 0.04]
    @test PO.allocation_turnover_money(nothing, 100.0, lidx, false) === (nothing, nothing)

    # `allocation_liquidation_fee` is `T F_lq + F_flq` of `Fees`, with the rate term in money.
    lq = Turnover(; w = [0.25, -0.4], val = [0.01, 0.02])
    flq = Turnover(; w = [0.25, -0.4, 0.0], val = [5.0, 7.0, 11.0])
    fees = Fees(; lq = lq, flq = flq)
    @test PO.allocation_liquidation_fee(fees, 3, 1e4) ≈
          3 * 1e4 * PO.calc_liquidation_fees(lq) +
          PO.calc_fixed_liquidation_fees(flq, fees.kwargs)
    @test PO.allocation_liquidation_fee(fees, 3, 1e4) ≈ 3 * 1e4 * (0.0025 + 0.008) + 12.0
    fees = Fees(; lq = Turnover(; w = [0.25, -0.4], val = 0.01))
    @test PO.allocation_liquidation_fee(fees, 3, 1e4) ≈ 3 * 1e4 * 0.01 * 0.65
    @test iszero(PO.allocation_liquidation_fee(nothing, 3, 1e4))

    # `allocation_fee` summed over the two sides is `C_prev T F_r(w) + F_o(w)` of `Fees`, on
    # the signed weights `w = m / C_prev` of the book.
    errs = map(1:200) do _
        N = 6
        Cp = 1e4
        T = rand(rng, 1:30)
        p = 1 .+ 99 .* rand(rng, N)
        x = round.(20 .* randn(rng, N))
        x[rand(rng, 1:N)] = 0
        m = x .* p
        fees = Fees(; l = 0.001 .* rand(rng, N), s = 0.002 .* rand(rng, N),
                    fl = 5 .* rand(rng, N), fs = 3 .* rand(rng, N),
                    tn = Turnover(; w = 0.2 .* randn(rng, N), val = 0.003 .* rand(rng, N)),
                    lq = Turnover(; w = [0.1, -0.2], val = [0.01, 0.02]),
                    flq = Turnover(; w = [0.1, -0.2], val = [4.0, 6.0]))
        lidx = x .>= 0
        sidx = .!lidx
        lsf, ssf = PO.allocation_side_fees(fees, T, Cp, lidx, sidx, falses(length(lidx)))
        F = PO.allocation_fee(lsf, p[lidx], x[lidx]) +
            PO.allocation_fee(ssf, p[sidx], -x[sidx])
        ref = Cp * T * PO.calc_periodic_fees(m / Cp, fees) +
              PO.calc_one_off_fees(m / Cp, fees)
        abs(F - ref) / abs(ref)
    end
    @test maximum(errs) < 1e-12
    @test PO.allocation_side_fees(nothing, 3, 1e4, lidx, .!lidx, falses(length(lidx))) ===
          (nothing, nothing)
    @test iszero(PO.allocation_fee(nothing, [1.0, 2.0], [3.0, 4.0]))
    # The empty book owes the sale of what the side held, and the forced exit.
    fees = Fees(; tn = Turnover(; w = [0.3, 0.7], val = 0.01),
                flq = Turnover(; w = [0.1], val = 4.0))
    lsf, _ = PO.allocation_side_fees(fees, 2, 1e3, [true, true], Float64[], falses(2))
    @test PO.allocation_fee(lsf, [10.0, 20.0], [0.0, 0.0]) ≈ 2 * 0.01 * 1e3 + 4.0

    # `permute_side_fees` does not change the fee.
    N = 5
    p = 1 .+ 9 .* rand(rng, N)
    x = round.(10 .* rand(rng, N))
    fees = Fees(; l = rand(rng, N) / 100, fl = rand(rng, N),
                tn = Turnover(; w = rand(rng, N) / N, val = 0.01),
                lq = Turnover(; w = [0.1], val = 0.02))
    lsf, _ = PO.allocation_side_fees(fees, 7, 1e3, trues(N), Float64[], falses(N))
    o = sortperm(rand(rng, N))
    @test PO.allocation_fee(PO.permute_side_fees(lsf, o), view(p, o), view(x, o)) ≈
          PO.allocation_fee(lsf, p, x)
    @test isnothing(PO.permute_side_fees(nothing, o))

    # `factory` keeps every field and replaces the last one, `fb`.
    fai = FiniteAllocationInput(; w = [0.6, 0.4], prices = [10.0, 20.0], cash = 1000.0)
    g = optimise(GreedyAllocation(), fai)
    chain = Tuple{PO.AbstractPortfolioOptimiser, PO.AbstractOptimisationResult}[(GreedyAllocation(),
                                                                                 g)]
    gf = PO.factory(g, chain)
    @test gf.fb === chain
    @test all(getfield(gf, i) === getfield(g, i) for i in 1:(fieldcount(typeof(g)) - 1))

    # `FOptE_FOpt`: a precomputed result is a fallback, and `optimise` returns it as it is.
    da = DiscreteAllocation(; slv = Solver(; name = :none, solver = nothing), fb = g)
    rfb = optimise(da, fai)
    @test isa(rfb, GreedyAllocationResult)
    @test collect(rfb.shares) == collect(g.shares)
    @test isa(rfb.fb, PO.FbChain) && rfb.fb[1][1] === da

    # `FiniteAllocationInput`: every raise of its `## Validation`.
    @test_throws PO.IsEmptyError FiniteAllocationInput(; w = Float64[], prices = [1.0])
    @test_throws PO.IsEmptyError FiniteAllocationInput(; w = [1.0], prices = Float64[])
    @test_throws DimensionMismatch FiniteAllocationInput(; w = [1.0], prices = [1.0, 2.0])
    @test_throws DomainError FiniteAllocationInput(; w = [1.0], prices = [1.0], cash = 0.0)
    @test_throws DomainError FiniteAllocationInput(; w = [1.0], prices = [1.0],
                                                   prev_cash = -1.0)
    @test_throws PO.IsNothingError FiniteAllocationInput(; w = [1.0], prices = [1.0],
                                                         fees = Fees(; l = 0.01))
    @test FiniteAllocationInput(; w = [1.0], prices = [1.0], cash = 5.0).prev_cash == 5.0
    # A price that is not positive is refused, and the error names the asset. A zero price
    # reached the greedy allocator, which raised an InexactError on Int64(Inf).
    for bad in (0.0, -2.0)
        err = try
            FiniteAllocationInput(; w = fill(0.25, 4), prices = [1.0, bad, 2.0, 3.0],
                                  cash = 1e4)
        catch e
            e
        end
        @test err isa DomainError && err.val == bad
        @test occursin("the price of asset 2", err.msg)
    end
    # A NaN price is an Unpriced Asset, and it passes.
    @test isa(FiniteAllocationInput(; w = fill(0.25, 4), prices = [1.0, NaN, 2.0, 3.0]),
              FiniteAllocationInput)
end
@testset "The collateral algorithms against their docstrings (#1337)" begin
    using PortfolioOptimisers, Test, StableRNGs, HiGHS
    PO = PortfolioOptimisers

    # The two methods of each algorithm against its `# Mathematical definition`. With
    # C = 100 and w = [1.2, -0.5]: b = 0.7, b_L = 1.2, b_S = 0.5, C_L = 120 and C_S = 50.
    w = [1.2, -0.5]
    p = [1.0, 1000.0]
    C = 100.0
    pc = ProceedsCollateral()
    @test pc(w, p, C) ≈ 50.0
    # The whole target sold with no fee gives the long target back.
    @test pc(w, p, C, 50.0, 0.0) ≈ 120.0
    @test pc(w, p, C, 30.0, 2.0) ≈ 70.0 + 30.0 - 2.0
    @test pc(w, p, C, 0.0, 0.0) ≈ 70.0
    # A book with b < 0 whose short side sells nothing buys nothing long.
    @test pc([0.2, -0.5], p, C, 0.0, 0.0) == 0.0
    # A long-only book: no short cash, and the long target.
    @test iszero(pc([0.5, 0.5], p, C))
    @test pc([0.5, 0.5], p, C, 0.0, 0.0) ≈ 100.0
    # The third method is the cash of the account, R = C + m_S - F_S - m_L - F_L (#1961).
    @test pc(w, p, C, 50.0, 0.0, 120.0, 0.0) ≈ 30.0
    @test pc(w, p, C, 30.0, 2.0, 90.0, 3.0) ≈ 100.0 + 30.0 - 2.0 - 90.0 - 3.0
    # A long side that spends more than the cash borrows.
    @test pc([1.5], [1.0], C, 0.0, 0.0, 150.0, 0.0) ≈ -50.0

    cc = CashCollateral()
    @test isnothing(cc.amount)
    @test cc(w, p, C) ≈ 50.0
    # K = C binds: min(C (b_L + b_S), K) = min(170, 100).
    @test cc(w, p, C, 0.0, 0.0) ≈ 100.0
    @test cc(w, p, C, 30.0, 2.0) ≈ 68.0
    # A large K: the long target plus the collateral that the short side did not use.
    ck = CashCollateral(; amount = 1000.0)
    @test ck(w, p, C, 0.0, 0.0) ≈ 120.0 + 50.0
    @test ck(w, p, C, 50.0, 0.0) ≈ 120.0
    # A small K caps the short side too, and the long side then gets nothing.
    cs = CashCollateral(; amount = 30.0)
    @test cs(w, p, C) ≈ 30.0
    @test iszero(cs(w, p, C, 30.0, 0.0))
    # A long-only book above a unit budget is capped at K.
    @test cc([0.9, 0.6], p, C, 0.0, 0.0) ≈ 100.0
    # The third method is the cash of the account, R = C - m_S - F_S - m_L - F_L (#1961).
    @test cc(w, p, C, 30.0, 2.0, 68.0, 0.0) ≈ 0.0 atol = 1e-12
    @test ck(w, p, C, 50.0, 0.0, 120.0, 0.0) ≈ -70.0
    @test cs(w, p, C, 30.0, 0.0, 0.0, 0.0) ≈ 70.0
    @test_throws DomainError CashCollateral(; amount = 0.0)
    @test_throws DomainError CashCollateral(; amount = -1)

    # The input holds the algorithm, and the default is `ProceedsCollateral`.
    fai = FiniteAllocationInput(; w = w, prices = p, cash = C)
    @test fai.ca === ProceedsCollateral()
    @test FiniteAllocationInput(; w = w, prices = p, cash = C, ca = cc).ca === cc

    # The rows of #1337. The short side cannot sell one share at a price of 1000, so it
    # leaves its whole cash. Under the default the long side spends `C b`, a continuous rule,
    # and under `CashCollateral()` it never spends more than the cash.
    mip = Solver(; name = :highs1337, solver = HiGHS.Optimizer,
                 settings = Dict("log_to_console" => false),
                 check_sol = (; allow_local = true, allow_almost = true))
    rows = [[1.3, -0.3], [0.5, -0.5], [1.2, -0.5], [0.9, -0.8], [1.0999, -0.1], [1.1, -0.1]]
    proceeds = [100.0, 0.0, 70.0, 10.0, 99.0, 100.0]
    for alg in (GreedyAllocation(), DiscreteAllocation(; slv = mip, fb = nothing))
        alloc(w, ca) = collect(optimise(alg,
                                        FiniteAllocationInput(; w = w, prices = p, cash = C,
                                                              ca = ca)).shares)
        for (w, n) in zip(rows, proceeds)
            @test alloc(w, ProceedsCollateral()) == [n, 0.0]
            @test alloc(w, CashCollateral()) == [100.0, 0.0]
        end
    end

    # The cash identity of each algorithm, on books whose short side sells and pays a fee.
    # `sum(cost)` is the long money less the short money, and `fees` holds both sides' fees.
    # The reported cash is what the account holds (#1961): the proceeds model credits the
    # short money, so the signed costs close the books, and the collateral model ties it
    # up, so the absolute costs close them.
    rng = StableRNG(1337)
    fees = Fees(; l = 0.002, s = 0.003, fl = 0.5, fs = 0.7)
    for _ in 1:20
        w = randn(rng, 6) / 3
        p = 5.0 .+ 50.0 * rand(rng, 6)
        C = 1000.0 + 5000.0 * rand(rng)
        for ga in (GreedyAllocation(), DiscreteAllocation(; slv = mip, fb = nothing))
            fai = FiniteAllocationInput(; w = w, prices = p, cash = C, horizon = 3,
                                        fees = fees)
            r = optimise(ga, fai)
            cost = collect(r.cost)
            @test r.cash ≈ C - sum(cost) - r.fees atol = 1e-8
            # The long side spends no more than its long cash.
            @test r.cash >= C * (1 - sum(w)) - 1e-8 || iszero(sum(c -> max(c, 0.0), cost))
            K = 0.9 * C
            fai = FiniteAllocationInput(; w = w, prices = p, cash = C, horizon = 3,
                                        fees = fees, ca = CashCollateral(; amount = K))
            r = optimise(ga, fai)
            cost = collect(r.cost)
            @test r.cash ≈ C - sum(abs, cost) - r.fees atol = 1e-8
            # The collateral that the book did not tie up stays in the account.
            @test r.cash >= C - K - 1e-8
            @test sum(abs, cost) + r.fees <= min(C * sum(abs, w), K) + 1e-8
        end
    end

    # A fallback chain reads one rule, because the input holds it. A solver-less head fails,
    # and its greedy fallback answers with the head's collateral algorithm.
    fai = FiniteAllocationInput(; w = [1.2, -0.5], prices = [1.0, 1000.0], cash = 100.0,
                                ca = CashCollateral())
    da0 = DiscreteAllocation(; slv = Solver(; name = :none, solver = nothing))
    r = @test_logs((:warn,), match_mode = :any, optimise(da0, fai))
    @test collect(r.shares) == collect(optimise(GreedyAllocation(), fai).shares)
    @test collect(r.shares) == [100.0, 0.0]

    # A plain function with the three methods of the family is a collateral algorithm, and
    # both allocators read it as they read the type it copies.
    cash_fun(w, prices, cash) = CashCollateral()(w, prices, cash)
    cash_fun(w, prices, cash, smoney, sfee) = CashCollateral()(w, prices, cash, smoney,
                                                               sfee)
    function cash_fun(w, prices, cash, smoney, sfee, lmoney, lfee)
        return CashCollateral()(w, prices, cash, smoney, sfee, lmoney, lfee)
    end
    ffun = FiniteAllocationInput(; w = [1.2, -0.5], prices = [1.0, 1000.0], cash = 100.0,
                                 ca = cash_fun)
    @test ffun.ca === cash_fun
    for alg in (GreedyAllocation(),
                DiscreteAllocation(;
                                   slv = Solver(; name = :highs1, solver = HiGHS.Optimizer,
                                                settings = Dict("log_to_console" => false))))
        @test collect(optimise(alg, ffun).shares) == collect(optimise(alg, fai).shares)
    end
end
# `Accessors.@set` expands when the test set is lowered, before a `using` inside it runs.
using Accessors: Accessors
@testset "A NaN price marks an Unpriced Asset, and both allocators read one rule (#1950)" begin
    using PortfolioOptimisers, Test, HiGHS
    PO = PortfolioOptimisers
    slv = Solver(; name = :highs1, solver = HiGHS.Optimizer,
                 settings = Dict("log_to_console" => false),
                 check_sol = (; allow_local = true, allow_almost = true))
    da = DiscreteAllocation(; slv = slv, fb = nothing)
    ga = GreedyAllocation()
    p = [10.0, 20.0, NaN]

    # Each allocator buys no Unpriced Asset, keeps every number finite, and agrees with the
    # other. The issue's two cases are one: a zero weight has no weight to move.
    expected = Dict((0.0, nothing) => [50.0, 25.0, 0.0],
                    (0.0, ProportionalRedistribution()) => [50.0, 25.0, 0.0],
                    (0.2, nothing) => [50.0, 15.0, 0.0],
                    (0.2, ProportionalRedistribution()) => [62.0, 19.0, 0.0],
                    (0.2, EvenRedistribution()) => [60.0, 20.0, 0.0],
                    (0.2, AssetRedistribution(; idx = 2)) => [50.0, 25.0, 0.0])
    for ((w3, wr), shares) in expected
        w = w3 == 0 ? [0.5, 0.5, 0.0] : [0.5, 0.3, 0.2]
        fai = FiniteAllocationInput(; w = w, prices = p, cash = 1000.0, wr = wr)
        for alg in (ga, da)
            r = optimise(alg, fai)
            @test isa(r.retcode, OptimisationSuccess)
            @test collect(r.shares) == shares
            @test all(isfinite, r.cost) && all(isfinite, r.w) && isfinite(r.cash)
            @test iszero(r.cost[3]) && iszero(r.w[3])
        end
    end

    # `nothing` reads the weight as a zero weight: the book of a zero weight at a finite price.
    a = optimise(ga,
                 FiniteAllocationInput(; w = [0.5, 0.3, 0.2], prices = p, cash = 1000.0))
    b = optimise(ga,
                 FiniteAllocationInput(; w = [0.5, 0.3, 0.0], prices = [10.0, 20.0, 7.0],
                                       cash = 1000.0))
    @test collect(a.shares) == collect(b.shares)
    @test a.cash == b.cash
    @test collect(a.w) == collect(b.w)

    # The rules against their `# Mathematical definition`: each side keeps its budget.
    w = [0.6, 0.3, 0.3, -0.1, -0.1]
    pls = [10.0, 20.0, NaN, 5.0, NaN]
    umsk = isnan.(pls)
    @test ProportionalRedistribution()(w, umsk) ≈ [0.8, 0.4, 0.0, -0.2, 0.0]
    @test EvenRedistribution()(w, umsk) ≈ [0.75, 0.45, 0.0, -0.2, 0.0]
    @test AssetRedistribution(; idx = [1, 4])(w, umsk) ≈ [0.9, 0.3, 0.0, -0.2, 0.0]
    # A side with no recipient keeps the weight as a zero weight.
    @test AssetRedistribution(; idx = 1)(w, umsk) ≈ [0.9, 0.3, 0.0, -0.1, 0.0]
    # One rule per side: each side reads only its own entries of its own rule.
    @test SideRedistribution(; l = ProportionalRedistribution())(w, umsk) ≈
          [0.8, 0.4, 0.0, -0.1, 0.0]
    @test SideRedistribution(; l = EvenRedistribution(),
                             s = AssetRedistribution(; idx = 4))(w, umsk) ≈
          [0.75, 0.45, 0.0, -0.2, 0.0]
    @test SideRedistribution()(w, umsk) == PO.redistribute_weights(nothing, w, umsk)
    # The rule of a side is checked as a whole rule is.
    @test_throws ArgumentError SideRedistribution(; s = (w, m) -> w)(w, umsk)
    # A nested SideRedistribution adds nothing, so the constructor refuses it on each side.
    @test_throws ArgumentError SideRedistribution(; l = SideRedistribution())
    @test_throws ArgumentError SideRedistribution(; s = SideRedistribution())
    for alg in (ga, da)
        r = optimise(alg,
                     FiniteAllocationInput(; w = w, prices = pls, cash = 1000.0,
                                           wr = SideRedistribution(;
                                                                   l = ProportionalRedistribution())))
        @test collect(r.shares) == [80.0, 20.0, 0.0, -20.0, 0.0]
    end
    @test EvenRedistribution()([0.5, 0.5, -0.2], [false, false, true]) ≈ [0.5, 0.5, 0.0]
    @test ProportionalRedistribution()([0.5, 0.5, -0.2], [false, false, true]) ≈
          [0.5, 0.5, 0.0]
    # A zero weight takes no part of an even split. Issue #1972 removed the integer-weight
    # case: the target weights are continuous.
    @test EvenRedistribution()([0.5, 0.3, 0.2, 0.0], [false, false, true, false]) ≈
          [0.6, 0.4, 0.0, 0.0]
    @test ProportionalRedistribution()([1.0, 1, 0, 2], [false, false, false, true]) ==
          [2.0, 2.0, 0.0, 0.0]
    @test PO.redistribute_weights(nothing, [1.0, 2], [false, true]) == [1.0, 0.0]
    for alg in (ga, da)
        r = optimise(alg,
                     FiniteAllocationInput(; w = w, prices = pls, cash = 1000.0,
                                           wr = ProportionalRedistribution()))
        @test collect(r.shares) == [80.0, 20.0, 0.0, -40.0, 0.0]
        @test all(isfinite, r.cost)
    end

    # A held Unpriced Asset ends with no money: its turnover fee is the sale of its old
    # position, 0.01 * 1000 * 0.3, and the price never enters.
    fees = Fees(; tn = Turnover(; w = [0.4, 0.3, 0.3], val = 0.01))
    f = FiniteAllocationInput(; w = [0.5, 0.3, 0.2], prices = p, cash = 1000.0, horizon = 1,
                              fees = fees)
    for alg in (ga, da)
        r = optimise(alg, f)
        sh = collect(r.shares)
        @test r.fees ≈ 0.01 * (abs(sh[1] * 10 - 400) + abs(sh[2] * 20 - 300) + 300)
        @test isfinite(r.cash)
    end

    # A plain function is a rule, and a rule must zero every Unpriced Asset.
    fun = FiniteAllocationInput(; w = [0.5, 0.5], prices = [1.0, NaN], cash = 10.0,
                                wr = (w, m) -> [1.0, 0.0])
    @test collect(optimise(ga, fun).shares) == [10.0, 0.0]
    bad = FiniteAllocationInput(; w = [0.5, 0.5], prices = [1.0, NaN], wr = (w, m) -> w)
    @test_throws ArgumentError optimise(ga, bad)

    # Validation.
    @test_throws DomainError FiniteAllocationInput(; w = [1.0], prices = [Inf])
    # A rule that moves the weight to no asset is `nothing`, so an empty `idx` is refused in
    # the inner constructor, and the keyword form, the positional form and a lens write all
    # run the check (#2566, #2197).
    @test_throws IsEmptyError AssetRedistribution(; idx = Int[])
    @test_throws IsEmptyError AssetRedistribution(Int[])
    ar = AssetRedistribution(; idx = 1)
    @test_throws IsEmptyError Accessors.@set ar.idx = Int[]
    @test_throws IsEmptyError PortfolioOptimisers.rebuild_struct(ar, (; idx = Int[]))
    @test_throws DomainError AssetRedistribution(; idx = 0)
    @test_throws BoundsError AssetRedistribution(; idx = 9)([0.5, 0.5], [false, true])
end
@testset "A rule for an Unpriced Asset names only assets of the book (#2341)" begin
    using PortfolioOptimisers, Test
    w = [0.5, 0.3, 0.2]
    # The check does not read the prices: a wrong position is refused on a date on which
    # every asset has a price too, and a correct one passes on both dates.
    for p in ([10.0, 20.0, 5.0], [10.0, 20.0, NaN])
        fai(wr) = FiniteAllocationInput(; w = w, prices = p, cash = 1e3, wr = wr)
        for idx in (4, 7, [1, 4], UInt8(4))
            bad = AssetRedistribution(; idx = idx)
            @test_throws DomainError fai(bad)
            @test_throws DomainError fai(SideRedistribution(; l = bad))
            @test_throws DomainError fai(SideRedistribution(; s = bad))
            @test_throws DomainError FiniteAllocationInput(w, p, 1e3, 1e3, nothing, nothing,
                                                           nothing, ProceedsCollateral(),
                                                           bad, nothing)
        end
        for wr in (nothing, ProportionalRedistribution(), EvenRedistribution(),
                   AssetRedistribution(; idx = 3), AssetRedistribution(; idx = 1:3),
                   SideRedistribution(; l = AssetRedistribution(; idx = [1, 3])),
                   (w, m) -> [0.5, 0.3, 0.0])
            @test isa(optimise(GreedyAllocation(), fai(wr)).retcode, OptimisationSuccess)
        end
    end
    # A mask is not a list of positions. An all-`true` mask has no entry below one, and it
    # failed only in the functor.
    @test_throws ArgumentError AssetRedistribution(; idx = true)
    @test_throws ArgumentError AssetRedistribution(; idx = [true, true, true])
    @test_throws ArgumentError AssetRedistribution(; idx = trues(3))
end
@testset "A weight that a solver left near zero is not held (#2691)" begin
    using PortfolioOptimisers, Test, HiGHS
    PO = PortfolioOptimisers
    # Assets 4 and 5 hold weights that a conic solver leaves at an asset it does not hold.
    w = [0.5, 0.3, 0.2, 1e-7, 3e-6]
    msk = [false, false, true, false, false]
    @test EvenRedistribution()(w, msk) ≈ [0.6, 0.4, 0.0, 1e-7, 3e-6]
    wp = ProportionalRedistribution()(w, msk)
    @test wp ≈ [0.625, 0.375, 0.0, 1e-7, 3e-6]
    @test wp[4:5] == w[4:5]
    # At `rtol = 0` each nonzero weight is held, as before #2691.
    @test EvenRedistribution(; rtol = 0)(w, msk) ≈ w .+ [0.05, 0.05, -0.2, 0.05, 0.05]
    @test ProportionalRedistribution(; rtol = 0)(w, msk)[5] > w[5]
    # A zero weight is not held at `rtol = 0` either.
    @test EvenRedistribution(; rtol = 0)([0.5, 0.3, 0.2, 0.0],
                                         [false, false, true, false]) ≈ [0.6, 0.4, 0.0, 0.0]
    # Each side reads its own largest receiver. Asset 4 holds 2e-3 times the largest
    # receiver of the short side, so it is held, though it is under 1e-4 times the long
    # weight.
    @test EvenRedistribution()([1.002, -0.001, -0.001, -2e-6],
                               [false, true, false, false]) ≈
          [1.002, 0.0, -0.0015, -0.000502]
    # The tolerance is relative to the largest receiver of the side, so a budget of 100
    # and the short side read the same assets as held.
    @test EvenRedistribution()(100 .* w, msk) ≈ 100 .* [0.6, 0.4, 0.0, 1e-7, 3e-6]
    ws = [0.9, 0.5, -0.2, -0.2, -1e-7]
    @test EvenRedistribution()(ws, [false, false, true, false, false]) ≈
          [0.9, 0.5, 0.0, -0.4, -1e-7]
    # A larger tolerance reads more assets as not held. The largest receiver stays held,
    # so a side whose receivers all lie near zero still takes the weight.
    @test EvenRedistribution(; rtol = 0.5)([0.5, 0.3, 0.2, 0.1],
                                           [false, false, true, false]) ≈
          [0.6, 0.4, 0.0, 0.1]
    @test EvenRedistribution()([0.9, 1e-7, 2e-7], [true, false, false]) ≈
          [0.0, 0.45 + 1e-7, 0.45 + 2e-7]
    # A Rational book stays Rational.
    wq = Rational{Int}[1 // 2, 3 // 10, 1 // 5, 1 // 10^7]
    wqe = EvenRedistribution()(wq, [false, false, true, false])
    @test eltype(wqe) == Rational{Int}
    @test wqe == Rational{Int}[3 // 5, 2 // 5, 0, 1 // 10^7]
    @test PO.held_receivers(trues(3), zeros(3), 1e-4) == falses(3)
    # Both allocators buy none of an asset near zero under the even rule.
    slv = Solver(; name = :highs1, solver = HiGHS.Optimizer,
                 settings = Dict("log_to_console" => false),
                 check_sol = (; allow_local = true, allow_almost = true))
    fai = FiniteAllocationInput(; w = [0.5, 0.3, 0.2, 2e-6],
                                prices = [10.0, 20.0, NaN, 1.0], cash = 1000.0,
                                wr = EvenRedistribution())
    for alg in (GreedyAllocation(), DiscreteAllocation(; slv = slv, fb = nothing))
        r = optimise(alg, fai)
        @test isa(r.retcode, OptimisationSuccess)
        @test collect(r.shares) == [60.0, 20.0, 0.0, 0.0]
    end
    # Validation: at `rtol = 1` no asset is held, so the rule would move nothing.
    for R in (EvenRedistribution, ProportionalRedistribution)
        @test_throws DomainError R(; rtol = -0.1)
        @test_throws DomainError R(; rtol = 1)
        @test_throws DomainError R(; rtol = NaN)
        @test_throws DomainError R(1.5)
        @test R(; rtol = 0).rtol == 0
        @test R().rtol == 1e-4
    end
end
@testset "The cash of a finite allocation is the cash that the account holds (#1961)" begin
    using PortfolioOptimisers, Test, HiGHS
    slv = Solver(; name = :highs1, solver = HiGHS.Optimizer,
                 settings = Dict("log_to_console" => false),
                 check_sol = (; allow_local = true, allow_almost = true))
    ga = GreedyAllocation()
    da = DiscreteAllocation(; slv = slv, fb = nothing)
    # The two books of the issue spend 700 of 1000. The weight of the Unpriced Asset under
    # `wr = nothing`, and the weight outside a budget of 0.7, are 300 that no side gets,
    # and the cash reports them.
    books = [FiniteAllocationInput(; w = [0.5, 0.3, 0.2], prices = [10.0, NaN, 20.0],
                                   cash = 1000.0),
             FiniteAllocationInput(; w = [0.5, 0.2], prices = [10.0, 20.0], cash = 1000.0)]
    for fai in books, alg in (ga, da)
        r = optimise(alg, fai)
        @test sum(collect(r.cost)) == 700.0
        @test r.cash == 300.0
        @test sum(collect(r.cost)) + r.cash + r.fees == 1000.0
    end
    # A rule that moves the weight spends it, so the cash holds only the leftover. The
    # greedy walk stops with one share of 10 unbought, because no asset has a deficit left.
    for alg in (ga, da)
        r = optimise(alg,
                     FiniteAllocationInput(; w = [0.5, 0.3, 0.2],
                                           prices = [10.0, NaN, 20.0], cash = 1000.0,
                                           wr = ProportionalRedistribution()))
        @test 0 <= r.cash <= 10.0
    end
    # Under `CashCollateral` the short money ties up cash, so the absolute costs close the
    # books, and the cash outside the gross budget of 0.8 stays in the account.
    for alg in (ga, da)
        r = optimise(alg,
                     FiniteAllocationInput(; w = [0.5, -0.3], prices = [10.0, 10.0],
                                           cash = 1000.0, ca = CashCollateral()))
        @test collect(r.shares) == [50.0, -30.0]
        @test r.cash == 200.0
        @test sum(abs, collect(r.cost)) + r.cash + r.fees == 1000.0
    end
end
# Issue #1966: a lot unit for each asset. A share count of an asset is a non-negative
# integer multiple of its lot unit, for fractional shares and for board lots, in both
# allocators. A `LotUnitEstimator` resolves the lot unit against `UniverseSets`.
@testset "Finite allocation lot units" begin
    using PortfolioOptimisers, HiGHS, Test
    PO = PortfolioOptimisers
    mip_slv = Solver(; name = :highs1, solver = HiGHS.Optimizer,
                     settings = Dict("log_to_console" => false),
                     check_sol = (; allow_local = true, allow_almost = true))
    sets = UniverseSets(; dict = Dict("nx" => ["A", "B", "C"]))
    w = [0.5, 0.3, 0.2]
    p = [33.0, 71.0, 129.0]
    fai = FiniteAllocationInput(; w = w, prices = p, cash = 1000.0)
    # A share count is a whole number of lots, to within one rounding of a product.
    is_lot_multiple(x, l) = all(isapprox.(x ./ l, round.(x ./ l); atol = 1e-9))

    @testset "the result and the estimator" begin
        @test LotUnit().val == 1
        @test LotUnit(; val = [0.001, 100]).val == [0.001, 100]
        @test_throws DomainError LotUnit(0)
        @test_throws DomainError LotUnit([1.0, -1.0])
        @test_throws DomainError LotUnit(Inf)
        @test_throws PO.IsEmptyError LotUnit(Float64[])
        @test_throws DomainError LotUnitEstimator(; val = Dict("A" => -1.0))
        @test_throws DomainError LotUnitEstimator(; val = 0.5, dval = 0)
        @test_throws PO.IsEmptyError LotUnitEstimator(; val = 0.5, key = "")
        lu = LotUnit(0.01)
        @test lot_unit_constraints(lu) === lu
        @test lot_unit_constraints(lu, sets) === lu
        # `nothing` fills one whole share, and a stated fill takes a fractional map value
        # even when it is an integer.
        @test lot_unit_constraints(LotUnitEstimator(;
                                                    val = Dict("A" => 0.001, "C" => 100.0)),
                                   sets).val == [0.001, 1.0, 100.0]
        @test lot_unit_constraints(LotUnitEstimator(; val = "B" => 0.5, dval = 2), sets).val ==
              [2.0, 0.5, 2.0]
        @test lot_unit_constraints(LotUnitEstimator(; val = 0.25), sets).val == 0.25
        @test_throws PO.IsNothingError lot_unit_constraints(LotUnitEstimator(; val = 0.25),
                                                            nothing)
        @test lot_unit_constraints(LotUnitEstimator(; val = Dict("A" => 0.001), dval = 1),
                                   sets).val == [0.001, 1.0, 1.0]
        @test_throws ArgumentError lot_unit_constraints(LotUnitEstimator(;
                                                                         val = Dict("Z" =>
                                                                                        0.1)),
                                                        sets; strict = true)
        # The shared resolver promoted an integer fill value for the threshold too.
        @test threshold_constraints(ThresholdEstimator(; val = "A" => 0.05, dval = 0),
                                    sets).val == [0.05, 0.0, 0.0]
        @test threshold_constraints(ThresholdEstimator(; val = Dict("A" => 0.05, "B" => 1)),
                                    sets).val == [0.05, 1.0, 0.0]
        # The family is not a pipeline step.
        @test PO.pipe_constraint_targets(LotUnitEstimator(; val = 0.5)) == ()
    end

    @testset "the allocators resolve and check the lot unit" begin
        @test_throws PO.IsNothingError GreedyAllocation(;
                                                        unit = LotUnitEstimator(;
                                                                                val = 0.1))
        @test_throws PO.IsNothingError DiscreteAllocation(; slv = mip_slv,
                                                          unit = LotUnitEstimator(;
                                                                                  val = 0.1))
        @test_throws DimensionMismatch optimise(GreedyAllocation(; unit = LotUnit([1, 2])),
                                                fai)
        @test_throws DimensionMismatch optimise(DiscreteAllocation(; slv = mip_slv,
                                                                   unit = LotUnit([1, 2]),
                                                                   fb = nothing), fai)
        @test PO.allocation_lot_unit(LotUnit(0.5), nothing, false, fai) == 0.5
        @test PO.allocation_lot_unit(LotUnitEstimator(; val = Dict("C" => 10.0)), sets,
                                     false, fai) == [1.0, 1.0, 10.0]
        # The default fallback of the discrete allocator buys the same lots.
        u = LotUnitEstimator(; val = Dict("C" => 10.0))
        da = DiscreteAllocation(; slv = mip_slv, unit = u, sets = sets, strict = true)
        @test da.fb.unit === u
        @test da.fb.sets === sets
        @test da.fb.strict
    end

    @testset "the greedy allocator buys whole lots" begin
        # The reproduction of the issue. The first pass floored the lot count of the third
        # asset, so it no longer rounds 1.5504 up to 2 shares and stops.
        r = optimise(GreedyAllocation(; unit = LotUnit(0.01)), fai)
        @test collect(r.shares) ≈ [15.15, 4.22, 1.55]
        @test is_lot_multiple(collect(r.shares), 0.01)
        @test r.cash >= 0
        # One lot unit for each asset, as a vector and through the estimator. A lot of ten
        # shares of the third asset costs more than the cash.
        l = [0.001, 1.0, 10.0]
        rv = optimise(GreedyAllocation(; unit = LotUnit(l)), fai)
        re = optimise(GreedyAllocation(;
                                       unit = LotUnitEstimator(;
                                                               val = Dict("A" => 0.001,
                                                                          "C" => 10.0)),
                                       sets = sets), fai)
        @test collect(rv.shares) == collect(re.shares)
        @test is_lot_multiple(collect(rv.shares), l)
        @test rv.shares[3] == 0
        # A long-short book views the lot unit with the mask of each side.
        fls = FiniteAllocationInput(; w = [0.8, -0.3, 0.5], prices = p, cash = 1000.0)
        rl = optimise(GreedyAllocation(; unit = LotUnit([0.5, 0.25, 1.0])), fls)
        @test collect(rl.shares) == [23.5, -4.0, 3.0]
        @test is_lot_multiple(collect(rl.shares), [0.5, 0.25, 1.0])
    end

    @testset "the discrete allocator buys whole lots" begin
        r = optimise(DiscreteAllocation(; slv = mip_slv, unit = LotUnit(0.001),
                                        fb = nothing), fai)
        @test isa(r.retcode, OptimisationSuccess)
        @test is_lot_multiple(collect(r.shares), 0.001)
        @test r.cash < 0.05
        @test r.cash >= -1e-8
        # The integer variable counts lots, so the integer whole shares are the default.
        r1 = optimise(DiscreteAllocation(; slv = mip_slv, fb = nothing), fai)
        @test eltype(r1.shares) <: Real
        @test collect(r1.shares) == round.(collect(r1.shares))
        # A board lot of ten shares of the third asset.
        rb = optimise(DiscreteAllocation(; slv = mip_slv, unit = LotUnit([1, 1, 10]),
                                         fb = nothing),
                      FiniteAllocationInput(; w = w, prices = p, cash = 10_000.0))
        @test is_lot_multiple(collect(rb.shares), [1, 1, 10])
        @test rb.shares[3] > 0
        # A held position of less than one share pays its fixed fee. The binary reads the
        # lot count, so the row does not refuse a position of one lot of 0.001 shares.
        ff = FiniteAllocationInput(; w = [1.0], prices = [500.0], cash = 100.0, horizon = 1,
                                   fees = Fees(; fl = 1.0))
        rf = optimise(DiscreteAllocation(; slv = mip_slv, unit = LotUnit(0.001),
                                         fb = nothing), ff)
        @test isa(rf.retcode, OptimisationSuccess)
        @test rf.shares[1] ≈ 0.198
        @test rf.fees == 1.0
        @test rf.cash >= -1e-8
        # A long-short book views the lot unit with the mask of each side.
        fls = FiniteAllocationInput(; w = [0.8, -0.3, 0.5], prices = p, cash = 1000.0)
        rl = optimise(DiscreteAllocation(; slv = mip_slv, unit = LotUnit([0.5, 0.25, 1.0]),
                                         fb = nothing), fls)
        @test isa(rl.retcode, OptimisationSuccess)
        @test is_lot_multiple(collect(rl.shares), [0.5, 0.25, 1.0])
        @test rl.shares[2] < 0
    end

    # A selection cuts the asset axis, and the allocator and its input follow it. The view
    # of an allocator is the view of every other estimator (#1991, #2348).
    @testset "a view of an allocator follows a cut of the assets" begin
        usets = UniverseSets(;
                             dict = Dict("nx" => ["A", "B", "C", "D"], "g" => ["A", "C"],
                                         "nx_isin" => ["a", "b", "c", "d"]))
        l = [100.0, 0.5, 1.0, 0.25]
        u = LotUnitEstimator(; val = Dict("B" => 0.5, "D" => 0.25))
        w4 = FiniteAllocationInput(; w = [0.0, 0.6, 0.0, 0.4],
                                   prices = [10.0, 71.0, 20.0, 129.0], cash = 1000.0)
        wc = FiniteAllocationInput(; w = [0.6, 0.4], prices = [71.0, 129.0], cash = 1000.0)
        ga = GreedyAllocation(; unit = u, sets = usets, strict = true)
        da = DiscreteAllocation(; slv = mip_slv, unit = u, sets = usets, strict = true)
        for i in ([2, 4], BitVector([0, 1, 0, 1]), 2:2:4)
            for a in (ga, da)
                v = PO.port_opt_view(a, i)
                @test v.sets.dict["nx"] == ["B", "D"]
                r = optimise(v, PO.port_opt_view(w4, i))
                @test r.shares ==
                      optimise(PO.rebuild_struct(a, (; unit = LotUnit(l[[2, 4]]))), wc).shares
                @test is_lot_multiple(collect(r.shares), [0.5, 0.25])
            end
        end
        # The fallback views the same assets.
        @test PO.port_opt_view(da, [2, 4]).fb.sets.dict["nx"] == ["B", "D"]
        # A name that the view left out is a name outside its universe, as in the view of a
        # constraint of any other optimiser: a refusal under `strict`, and a warning without.
        uc = LotUnitEstimator(; val = Dict("A" => 100, "B" => 0.5, "D" => 0.25))
        cut = PO.port_opt_view(GreedyAllocation(; unit = uc, sets = usets, strict = true),
                               [2, 4])
        @test_throws ArgumentError optimise(cut, wc)
        loose = PO.port_opt_view(GreedyAllocation(; unit = uc, sets = usets), [2, 4])
        @test (@test_logs (:warn,) optimise(loose, wc)).shares ==
              optimise(PO.port_opt_view(ga, [2, 4]), wc).shares
        # A resolved unit has no name left to resolve.
        whole = lot_unit_constraints(uc, usets; strict = true)
        vr = PO.port_opt_view(GreedyAllocation(; unit = whole), [2, 4])
        @test optimise(vr, wc).shares == optimise(PO.port_opt_view(ga, [2, 4]), wc).shares

        # A view of a view indexes the assets that the first view kept, in the stated order.
        gv = GreedyAllocation(; unit = LotUnit(l), sets = usets)
        v2 = PO.port_opt_view(PO.port_opt_view(gv, BitVector([1, 1, 0, 1])), [3, 1])
        @test PO.allocation_lot_unit(v2.unit, v2.sets, v2.strict, wc) == [0.25, 100.0]
        @test v2.sets.dict["nx"] == ["D", "A"]
        @test PO.port_opt_view(ga, :).sets.dict["nx"] == usets.dict["nx"]

        # The vector, the scalar and the keyed forms follow the view.
        lots(unit, i) =
            let v = PO.port_opt_view(GreedyAllocation(; unit = unit, sets = usets), i)
                PO.allocation_lot_unit(v.unit, v.sets, v.strict, wc)
            end
        @test lots(LotUnitEstimator(; val = l), [4, 1]) == [0.25, 100.0]
        @test lots(LotUnitEstimator(; val = 0.5), [4, 1]) == 0.5
        @test lots(LotUnitEstimator(; val = Dict("c" => 5.0, "d" => 2.0), key = "nx_isin"),
                   [3, 4]) == [5.0, 2.0]
        # A group keeps its members that the view kept. A member that the view left out is
        # outside the universe of the view, as in a group of any other viewed constraint: a
        # warning, and a refusal under `strict`.
        gu = LotUnitEstimator(; val = "g" => 10.0)
        @test (@test_logs (:warn,) lots(gu, [3, 4])) == [10.0, 1.0]
        gs = PO.port_opt_view(GreedyAllocation(; unit = gu, sets = usets, strict = true),
                              [3, 4])
        @test_throws ArgumentError PO.allocation_lot_unit(gs.unit, gs.sets, gs.strict, wc)
        # The number type comes from the input, as with no view.
        w32 = FiniteAllocationInput(; w = Float32[0.6, 0.4], prices = Float32[71, 129],
                                    cash = 1000.0f0)
        v32 = PO.port_opt_view(ga, [2, 4])
        @test eltype(PO.allocation_lot_unit(v32.unit, v32.sets, true, w32)) == Float32

        # A resolved lot unit is sliced, and a scalar one is kept.
        vu = PO.port_opt_view(DiscreteAllocation(; slv = mip_slv, unit = LotUnit(l)),
                              [2, 4])
        @test vu.unit.val == [0.5, 0.25]
        @test vu.fb.unit.val == [0.5, 0.25]
        @test PO.port_opt_view(GreedyAllocation(; unit = LotUnit(0.5)), [2, 4]).unit.val ==
              0.5
        # No fallback views to none, and a precomputed fallback stays as it is.
        @test isnothing(PO.port_opt_view(ga, [2, 4]).fb)
        rg = optimise(GreedyAllocation(),
                      FiniteAllocationInput(; w = fill(0.25, 4), prices = fill(1.0, 4),
                                            cash = 1000.0))
        @test PO.port_opt_view(GreedyAllocation(; fb = rg), [2, 4]).fb === rg
    end

    # A view of the input keeps each value of an asset with its asset (#2348).
    @testset "a view of the input" begin
        ga = GreedyAllocation()
        p4 = [10.0, 20.0, 30.0, 40.0]
        full = Fees(; l = [0.001, 0.002, 0.003, 0.004], fl = [1.0, 2.0, 3.0, 4.0],
                    tn = Turnover(; w = fill(0.25, 4), val = [0.001, 0.002, 0.003, 0.004]),
                    lq = Turnover(; w = fill(0.25, 4), val = [0.01, 0.02, 0.03, 0.04]),
                    flq = Turnover(; w = fill(0.25, 4), val = [1.0, 2.0, 3.0, 4.0]))
        # The charge of the exits of a book, and nothing else.
        exits(f) = PO.allocation_side_fees(f.fees, f.horizon, f.prev_cash,
                                           trues(length(f.w)), falses(length(f.w)),
                                           falses(length(f.w)))[1].liq
        imsk = BitVector([1, 0, 0, 1])
        fai = FiniteAllocationInput(; w = [0.6, 0.0, 0.0, 0.4], prices = p4, cash = 1e4,
                                    prev_cash = 2e4, horizon = 2, fees = full, imsk = imsk)
        # The exits of a partition of the book add to those of the book, also in another
        # order and in a view of a view. Each part used to charge them all (#2335).
        @test exits(fai) ≈ 2 * 2e4 * 0.25 * (0.02 + 0.03) + 2.0 + 3.0
        a = PO.port_opt_view(fai, [1, 2])
        b = PO.port_opt_view(fai, [4, 3])
        @test exits(a) ≈ 2 * 2e4 * 0.25 * 0.02 + 2.0
        @test exits(b) ≈ 2 * 2e4 * 0.25 * 0.03 + 3.0
        @test exits(a) + exits(b) ≈ exits(fai)
        @test exits(PO.port_opt_view(PO.port_opt_view(fai, [4, 3, 1]), [3, 1])) == 0
        @test exits(PO.port_opt_view(fai, imsk)) == 0
        @test b.w == [0.4, 0.0] && b.prices == [40.0, 30.0]
        @test b.imsk == BitVector([1, 0])
        @test b.fees.imsk == b.imsk
        @test b.fees.l == [0.004] && b.fees.tn.w == [0.25]
        @test b.fees.fl == [4.0]
        # The whole axis allocates the book, and the greedy allocator gives the same shares
        # in another order.
        for (alloc, is) in ((ga, (:, [4, 2, 1, 3], 1:4, trues(4))),
                            (DiscreteAllocation(; slv = mip_slv, fb = nothing), (:, 1:4)))
            r = optimise(alloc, fai)
            for i in is
                ri = optimise(alloc, PO.port_opt_view(fai, i))
                @test ri.shares ≈ r.shares[i]
                @test ri.fees ≈ r.fees
                @test ri.cash ≈ r.cash
            end
        end
        # The account keeps its values, and the cut weight stays in the cash.
        @test b.cash == 1e4 && b.prev_cash == 2e4 && b.horizon == 2
        @test b.ca === fai.ca
        # A book with no asset to trade is refused.
        @test_throws PO.IsEmptyError PO.port_opt_view(fai, [2, 3])
        # No fee and no mask, and a fee with no exit.
        f0 = PO.port_opt_view(FiniteAllocationInput(; w = fill(0.25, 4), prices = p4),
                              [2, 3])
        @test isnothing(f0.fees) && isnothing(f0.imsk)
        f1 = PO.port_opt_view(FiniteAllocationInput(; w = fill(0.25, 4), prices = p4,
                                                    horizon = 1, fees = full), [2, 3])
        @test f1.fees.l == [0.002, 0.003] && isnothing(f1.fees.lq) && isnothing(f1.imsk)
        # The rule of the unpriced assets reads the whole book, and its positions are those
        # of the book: the weight of asset 3 goes to asset 2, in each view.
        fu = FiniteAllocationInput(; w = [0.5, 0.3, 0.2], prices = [10.0, 20.0, NaN],
                                   cash = 1000.0, wr = AssetRedistribution(; idx = 2))
        @test PO.port_opt_view(fu, [2, 3]).w ≈ [0.5, 0.0]
        @test PO.port_opt_view(fu, [1, 3]).w ≈ [0.5, 0.0]
        @test PO.port_opt_view(fu, [2]).w ≈ [0.5]
        @test isnothing(PO.port_opt_view(fu, [2, 3]).wr)
        rule(w, umsk) = [w[1] + sum(w[umsk]); w[2]; 0.0]
        fr = FiniteAllocationInput(; w = [0.5, 0.3, 0.2], prices = [10.0, 20.0, NaN],
                                   cash = 1000.0, wr = rule)
        @test PO.port_opt_view(fr, [2, 1]).w ≈ [0.3, 0.7]
    end
end
@testset "A rule reads the levels of a book whose zero-risk asset has no price (#3081)" begin
    using PortfolioOptimisers, Test, LinearAlgebra, StableRNGs, HiGHS
    PO = PortfolioOptimisers
    #=
    The volatilities 1, 2 and 0 give the book [0, 0, 1], and the ratio 2 to 1 of the two
    other assets is in its levels. When the third asset has no price, its weight goes to
    them by that ratio, as at a small risk.
    =#
    slv = Solver(; name = :highs1, solver = HiGHS.Optimizer,
                 settings = Dict("log_to_console" => false),
                 check_sol = (; allow_local = true, allow_almost = true))
    ga, da = GreedyAllocation(), DiscreteAllocation(; slv = slv, fb = nothing)
    X = randn(StableRNG(3081), 20, 3)
    book(v) = optimise(InverseVolatility(;
                                         pe = LowOrderPrior(; X = X, mu = zeros(3),
                                                            sigma = diagm([1.0, 4, v^2]))))
    res = book(0.0)
    @test res.w == [0, 0, 1]
    p = [1.0, 1.0, NaN]
    fai(wr; res = res, kw...) = FiniteAllocationInput(res; prices = p, cash = 3000.0,
                                                      wr = wr, kw...)
    P, E = ProportionalRedistribution(), EvenRedistribution()
    for (wr, sh) in ((P, [2000, 1000, 0]), (E, [1500, 1500, 0]), (nothing, [0, 0, 0]),
                     (SideRedistribution(; l = P), [2000, 1000, 0]),
                     (AssetRedistribution(; idx = 2), [0, 3000, 0])), alg in (ga, da)

        @test collect(optimise(alg, fai(wr)).shares) ≈ sh
    end
    @test PO.prepare_finite_allocation(fai(P))[1] ≈
          PO.prepare_finite_allocation(fai(P; res = book(1e-9)))[1] atol = 1e-8
    # A view of the assets moves the weight first, and keeps no levels.
    v = PO.port_opt_view(fai(P), [1, 2])
    @test v.w ≈ [2 / 3, 1 / 3] && isnothing(v.wl) && isnothing(v.wr)
    # A stated `w` has no levels, so its zeros are true zeros.
    st = fai(P; w = [0.0, 0, 1])
    @test isnothing(st.wl) && iszero(PO.prepare_finite_allocation(st)[1])
    @test_throws DimensionMismatch FiniteAllocationInput(; w = [0.0, 1], prices = [1.0, 1],
                                                         wl = res.wl)

    # The rule alone gives the weights and their levels. The lowest level takes the mass.
    WL = PO.WeightLevels
    rl(wr, w, m, wl) = PO.redistribute_levelled_weights(wr, w, wl, m)
    lv(o) = isnothing(o[2]) ? nothing : (o[2].c, o[2].k)
    P0, E0 = ProportionalRedistribution(; rtol = 0), EvenRedistribution(; rtol = 0)
    w, m = [0.0, 0, 0, 1], [false, false, false, true]
    wl = WL([1.0, 2, 3, 1], [1, 1, 2, 0])
    o = rl(P, w, m, wl)
    @test o[1] ≈ [1 / 3, 2 / 3, 0, 0] && o[2].c[3] == 3 && o[2].k == [0, 0, 2, 0]
    # With `rtol = 0` the rule scales the asset of the higher level too.
    o = rl(P0, w, m, wl)
    @test o[1] ≈ [1 / 3, 2 / 3, 0, 0] && o[2].c[3] ≈ 1 && o[2].k == [0, 0, 1, 0]
    @test rl(E, w, m, wl)[1] ≈ [0.5, 0.5, 0, 0]
    @test rl(E0, w, m, wl) == ([1, 1, 1, 0] / 3, nothing)
    @test rl(P, w, [true, true, false, true], wl) == ([0, 0, 1, 0], nothing)
    @test rl(P, w, trues(4), wl) == (zeros(4), nothing)
    @test rl(E, w, trues(4), wl) == (zeros(4), nothing)
    # An asset under the tolerance of the rule is not held at its level.
    o = rl(P, w, m, WL([1.0, 1e-5, 1, 1], [1, 1, 1, 0]))
    @test o[1] == [0.5, 0, 0.5, 0] && o[2].c[2] == 1e-5 && o[2].k == [0, 1, 0, 0]
    # The sign of a coefficient gives the side.
    sw = [1.5, 0, 0, -0.5]
    @test rl(P, sw, m, WL([1.5, -1, -2, -0.5], [0, 1, 1, 0]))[1] ≈ [1.5, -1 / 6, -1 / 3, 0]
    o = rl(P, sw, m, WL([1.5, 1, 2, -0.5], [0, 1, 1, 0]))
    @test o[1] == [1.5, 0, 0, 0] && lv(o) == ([1.5, 1, 2, 0], [0, 1, 1, 0])
    # A held asset of the side takes the weight, as it does with no levels. An even split
    # with `rtol = 0` also reads the small weights as held.
    hw, hl = [0.5, 0, 0, 0.5], WL([0.5, 1, 2, 0.5], [0, 1, 1, 0])
    for wr in (P, P0, E, AssetRedistribution(; idx = 1))
        o = rl(wr, hw, m, hl)
        @test o[1] == PO.redistribute_weights(wr, hw, m) == [1, 0, 0, 0]
        @test lv(o) == ([1, (wr === P0 ? 2 : 1) * [1, 2]..., 0], [0, 1, 1, 0])
    end
    @test rl(E0, hw, m, hl)[1] ≈ [0.5 + 1 / 6, 1 / 6, 1 / 6, 0]
    # The mass of a small weight goes to the receivers at its own level.
    m2 = [false, true, false, false]
    @test lv(rl(P, hw, m2, hl)) == ([0.5, 0, 2, 0.5], [0, 0, 1, 0])
    @test lv(rl(AssetRedistribution(; idx = 3), hw, m2, hl)) ==
          ([0.5, 0, 3, 0.5], [0, 0, 1, 0])
    o = rl(P, sw, m2, WL([1.5, -1, -2, -0.5], [0, 1, 1, 0]))
    @test lv(o) == ([1.5, 0, -2, -0.5], [0, 0, 1, 0])
    # `nothing` and a function keep the small weights that they give no mass.
    f(w, m) = PO.redistribute_weights(nothing, w, m)
    g(w, m) = [0, sum(w[m]), 0, 0] .+ f(w, m)
    for wr in (nothing, f)
        @test lv(rl(wr, w, m, wl)) == ([1, 2, 3, 0], [1, 1, 2, 0])
    end
    @test rl(g, w, m, wl)[1] == [0, 1, 0, 0]
    @test lv(rl(g, w, m, wl)) == ([1, 1, 3, 0], [1, 0, 2, 0])
    @test rl(SideRedistribution(; l = E), w, m, wl)[1] == [0.5, 0.5, 0, 0]
    @test rl(SideRedistribution(; s = E), w, m, wl)[1] == zeros(4)
    # With no levels the answer is that of the rule, and a data type stays.
    @test rl(P, hw, m, nothing) == (PO.redistribute_weights(P, hw, m), nothing)
    for T in (Float32, Rational{Int}), wr in (P, E0)
        o = rl(wr, T[0, 0, 0, 1], m, WL(T[1, 2, 3, 1], [1, 1, 2, 0]))
        @test eltype(o[1]) == T && sum(o[1]) ≈ 1
    end
end
