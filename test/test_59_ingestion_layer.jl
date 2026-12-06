#=
The ingestion layer's emission, issue #973 of map #955.

`PriceIngestion` assembles raw price series into the carrier the conversion reads, and the
conversion hands the returns carrier an `AssetPanel` stating the universe. What the file pins
is the set of statements ADR 0129, 0131 and 0132 make about that path, each one asserted
rather than assumed:

  - The layer emits **one carrier**, and it **always** carries a panel. A gapless price table
    is not a special case that skips one; it is a panel whose masks are all true. So
    `pnl === nothing` on a returns carrier means one thing only: the carrier was not built by
    the layer.

  - Saying so costs nothing. A gapless ingestion's two masks are one `AllTrueMask`, which
    stores no cell, and a gapped one's active mask is the projected `ListingSpan`, two
    integers per asset. Both are ordinary `AbstractMatrix{Bool}`s to every reader.

  - `emsk` is a **snapshot** taken after the conversion, not a view over `X`. A value-level
    rewrite of the returns therefore does not move the estimation universe under a fold that
    was already scored against it.

  - The alignment guarantee has **split**. The asset axis is fixed before the split, so
    `assert_universe_aligned` narrows to a provenance check: `nx` equality, reaching only a
    carrier built outside the layer or a step that changes the asset set. The amendment of
    #1882 dropped the parity of panel presence.

  - An `AssetPanel` with **no Panel Field** is the layer's common case for gapped prices. A
    caller holding only prices has no market capitalisation and no sector, and the panel
    states a universe and nothing else. Its `pf` is `nothing`. A gapless table with no Panel
    Field gives no panel at all.

The closing test is the destination itself: a caller holding a gapped price table reaches a
walk-forward fold with no hand-built `ReturnsResult` and no hand-built mask.
=#
using Dates, Clarabel

# The fixture carries all three span cases in one table, because the Span Rule reads position.
# `a` is priced throughout, so no window's universe is ever empty.
T59, N59 = 40, 4
ts59 = Date(2020, 1, 1):Day(1):(Date(2020, 1, 1) + Day(T59 - 1))
nx59 = ["a", "b", "c", "d"]
P59 = 100.0 .+ cumsum(randn(StableRNG(973), T59, N59) ./ 10; dims = 1)
P59[1:8, 2] .= NaN             # b lists at observation 9: a LEADING run of gaps
P59[33:40, 3] .= NaN           # c delists at observation 33: a TRAILING run of gaps
P59[18:20, 4] .= NaN           # d is suspended and prices again: an INTERIOR gap
X59 = TimeArray(collect(ts59), P59, nx59)

# The same table with every gap spelled the other way, which is what a wide table built from a
# tidy one leaves.
Pm59 = Matrix{Union{Missing, Float64}}(P59)
Pm59[.!isfinite.(P59)] .= missing
Xm59 = TimeArray(collect(ts59), Pm59, nx59)

# A table with no gap at all, the case the layer emits no panel for when it holds no Panel
# Field (#1882).
Pg59 = 100.0 .+ cumsum(randn(StableRNG(9731), T59, N59) ./ 10; dims = 1)
Xg59 = TimeArray(collect(ts59), Pg59, nx59)

ptr59 = PricesToReturns()
rd59 = prices_to_returns(ptr59, price_ingestion(PriceIngestion(), X59))

@testset "PriceIngestion assembles the span-carrying price carrier" begin
    pr = price_ingestion(PriceIngestion(), X59)
    @test isa(pr, PricesResult)
    @test isa(pr.span, PortfolioOptimisers.ListingSpan)
    @test size(pr.span) == (T59, N59)

    # The Span Rule: leading and trailing runs fall outside the span, an interior one inside.
    expected = trues(T59, N59)
    expected[1:8, 2] .= false
    expected[33:40, 3] .= false
    @test Matrix(pr.span) == expected
    @test pr.span.first == [1, 9, 1, 1]
    @test pr.span.last == [40, 40, 32, 40]

    @testset "the two absent-price conventions unify, and unify to NaN" begin
        prm = price_ingestion(PriceIngestion(), Xm59)
        # A `missing` source and a `NaN` source give the same carrier and the same span.
        @test isa(values(prm.X), Matrix{Float64})
        @test Matrix(prm.span) == Matrix(pr.span)
        @test isequal(values(prm.X), values(pr.X))
        # The unification is what no deletion step reads, so the gaps survive the conversion.
        @test count(!isfinite, values(prm.X)) == count(!isfinite, P59)
        # A float table is already spelled that way and is returned untouched.
        @test PortfolioOptimisers.unify_gaps(X59) === X59
        @test !isa(PortfolioOptimisers.unify_gaps(Xm59), typeof(Xm59))
    end

    @testset "a caller's declaration replaces the Span Rule's answer outright" begin
        # A listing calendar that says `c` is listed to the end, against the gaps.
        own = trues(T59, N59)
        own[1:8, 2] .= false
        prd = price_ingestion(PriceIngestion(; span = own), X59)
        @test prd.span === own
        @test Matrix(prd.span) != Matrix(pr.span)
    end

    @testset "the join and the collapse move the clock, so they run here" begin
        # A factor priced on every second day. ADR 0135: the asset table states the clock,
        # so the default join keeps every asset observation and pads the factor at the
        # twenty it is silent at, and the layer names the padding.
        F = TimeArray(collect(ts59)[1:2:end], reshape(P59[1:2:end, 1], :, 1), ["f"])
        prj = @test_logs (:warn, r"`F` at 20 of 40 observations, in every column \(f\)") price_ingestion(PriceIngestion(),
                                                                                                         X59;
                                                                                                         F = F)
        @test TimeSeries.timestamp(prj.X) == TimeSeries.timestamp(prj.F)
        @test TimeSeries.timestamp(prj.X) == collect(ts59)
        @test size(values(prj.X)) == (T59, N59)
        @test size(prj.span) == (T59, N59)
        # Half the factor rows are gaps the join padded, and the asset span is unchanged.
        @test count(!isfinite, values(prj.F)) == T59 - length(1:2:T59)
        @test Matrix(prj.span) == Matrix(pr.span)
        # `strict` refuses with the same report.
        err = try
            price_ingestion(PriceIngestion(; strict = true), X59; F = F)
        catch e
            e
        end
        @test isa(err, ArgumentError)
        @test occursin("`F` at 20 of 40 observations", err.msg)

        # A shared benchmark joins on the same clock, and it is one column whatever the
        # asset count is. It covers the asset clock, so it pads nothing and reports nothing:
        # the factor is the only line.
        B = TimeArray(collect(ts59), reshape(P59[:, 1], :, 1), ["bm"])
        prb = @test_logs (:warn,
                          r"benchmark: `F` at 20 of 40 observations, in every column \(f\)\. Under") price_ingestion(PriceIngestion(),
                                                                                                                     X59;
                                                                                                                     F = F,
                                                                                                                     B = B)
        @test TimeSeries.timestamp(prb.B) == TimeSeries.timestamp(prb.X)
        @test size(values(prb.B), 2) == 1
        @test Matrix(prb.span) == Matrix(pr.span)
        @test all(isfinite, values(prb.B))
        # A covariate on the asset clock pads nothing, warns nothing, and passes `strict`.
        prq = @test_logs price_ingestion(PriceIngestion(; strict = true), X59; B = B)
        @test all(isfinite, values(prq.B))

        # `:outer` and `:inner` stay reachable. The union pads the ASSET table too, at the
        # observations only a covariate has, and the report names it — the Span Rule reads
        # those rows as listings and delistings, which is why it is not the default.
        tsl = collect(Date(2019, 12, 22):Day(1):(Date(2020, 1, 1) + Day(T59 - 1)))
        Bl = TimeArray(tsl, reshape(collect(200.0:(200.0 + length(tsl) - 1)), :, 1), ["bm"])
        pro = @test_logs (:warn,
                          r"`X` at 10 of 50 observations, in every column \(a, b, c, d\)") price_ingestion(PriceIngestion(;
                                                                                                                          join_method = :outer),
                                                                                                           X59;
                                                                                                           B = Bl)
        @test TimeSeries.timestamp(pro.X) == tsl
        @test count(!isfinite, values(pro.X)) == count(!isfinite, P59) + 10 * N59
        @test all(isfinite, values(pro.B))
        @test_throws ArgumentError price_ingestion(PriceIngestion(; join_method = :outer,
                                                                  strict = true), X59;
                                                   B = Bl)
        # The intersection drops the covariate's extra rows, pads nothing and reports
        # nothing.
        pri = @test_logs price_ingestion(PriceIngestion(; join_method = :inner,
                                                        strict = true), X59; B = Bl)
        @test TimeSeries.timestamp(pri.X) == collect(ts59)
        # And the default, `:left`, gives the same clock with the benchmark cut to it.
        prl = @test_logs price_ingestion(PriceIngestion(; strict = true), X59; B = Bl)
        @test TimeSeries.timestamp(prl.X) == collect(ts59)
        @test values(prl.B) == values(pri.B)

        # A weekly collapse renumbers every observation, and the span is derived after it.
        prc = price_ingestion(PriceIngestion(; collapse_args = (Dates.week, first, last)),
                              X59)
        @test size(values(prc.X), 1) < T59
        @test size(prc.span) == size(values(prc.X))
        # With no panel and no graph, the layer finds no row clock, so it pays for no second
        # collapse. A period function that raises shows that nothing calls it.
        noclock = (d -> error("the row clock ran"), last)
        @test PortfolioOptimisers.project_ingestion_clock(nothing, nothing, collect(ts59),
                                                          noclock, X59, collect(ts59)) ===
              (nothing, nothing)
    end

    @testset "implied volatilities are carried and clock-aligned, never converted" begin
        iv = TimeArray(collect(ts59), fill(0.2, T59, N59), nx59)
        pri = @test_logs price_ingestion(PriceIngestion(; strict = true), X59; iv = iv,
                                         ivpa = 1.5)
        @test TimeSeries.timestamp(pri.iv) == TimeSeries.timestamp(pri.X)
        @test all(values(pri.iv) .== 0.2)
        @test pri.ivpa == 1.5
        # ADR 0135: an implied volatility series is a carried series like the factors and
        # the benchmark. Silent at an observation of the emitted clock, it is padded `NaN`
        # there and the padding is named, rather than the ingestion being refused.
        ivs = iv[collect(ts59)[1:(T59 - 1)]]
        prs = @test_logs (:warn,
                          r"`iv` at 1 of 40 observations, in every column \(a, b, c, d\)") price_ingestion(PriceIngestion(),
                                                                                                           X59;
                                                                                                           iv = ivs)
        @test TimeSeries.timestamp(prs.iv) == collect(ts59)
        @test all(isnan, values(prs.iv)[T59, :])
        @test all(values(prs.iv)[1:(T59 - 1), :] .== 0.2)
        @test_throws ArgumentError price_ingestion(PriceIngestion(; strict = true), X59;
                                                   iv = ivs)
        # An implied volatility on a wider clock than the assets' is cut to theirs, and
        # that is not padding.
        ivw = TimeArray(collect(Date(2019, 12, 25):Day(1):(Date(2020, 1, 1) + Day(T59 - 1))),
                        fill(0.2, T59 + 7, N59), nx59)
        prw = @test_logs price_ingestion(PriceIngestion(; strict = true), X59; iv = ivw)
        @test TimeSeries.timestamp(prw.iv) == collect(ts59)
        @test all(values(prw.iv) .== 0.2)
    end

    @testset "ADR 0135's measured refusal stops firing" begin
        # A five-day panel, a five-day implied volatility on its clock, and a fifteen-day
        # benchmark. Under a symmetric join the benchmark moved the clock out from under
        # the implied volatilities, and the ingestion refused with `10 of the 15 emitted
        # observations are absent from iv`. Nothing is wrong with the data.
        ts5 = Date(2020, 1, 1):Day(1):Date(2020, 1, 5)
        X5 = TimeArray(ts5, [100.0 50.0; 101 51; 102 52; 103 53; 104 54], ["A", "B"])
        iv5 = TimeArray(ts5, fill(0.2, 5, 2), ["A", "B"])
        ts15 = Date(2019, 12, 27):Day(1):Date(2020, 1, 10)
        B15 = TimeArray(ts15, collect(200.0:214.0), ["BM"])
        pr5 = @test_logs price_ingestion(PriceIngestion(; strict = true), X5; iv = iv5,
                                         B = B15)
        @test size(values(pr5.X)) == (5, 2)
        @test TimeSeries.timestamp(pr5.X) == collect(ts5)
        @test all(isfinite, values(pr5.X))
        @test all(isfinite, values(pr5.B))
        @test all(values(pr5.iv) .== 0.2)
        # The invariant the default path gains: the emitted clock is the asset table's.
        @test TimeSeries.timestamp(pr5.X) == TimeSeries.timestamp(X5)
        rd5 = prices_to_returns(pr5)
        @test size(rd5.X) == (4, 2)
        @test all(isfinite, rd5.X)
        @test all(isfinite, rd5.B)
    end

    @testset "the value type is derived from the series, and a type that cannot spell an absence is refused by name" begin
        ts5 = Date(2020, 1, 1):Day(1):Date(2020, 1, 5)
        P5 = [100 50; 101 51; 102 52; 103 53; 104 54]
        F5 = TimeArray(ts5, reshape(collect(1.0:5.0), :, 1), ["f"])

        # A `Float32` panel stays `Float32`, and so does its span-carrying conversion.
        X32 = TimeArray(ts5, Float32.(P5), ["A", "B"])
        pr32 = price_ingestion(PriceIngestion(), X32)
        @test eltype(values(pr32.X)) === Float32
        @test values(pr32.X) == values(X32)
        @test eltype(prices_to_returns(pr32).X) === Float32

        # `Float32` beside `Float64` promotes and joins, where `TimeSeries.merge` alone
        # raises a `MethodError` on the two value types.
        @test_throws MethodError TimeSeries.merge(X32, F5; method = :left)
        prm = price_ingestion(PriceIngestion(), X32; F = F5)
        @test eltype(values(prm.X)) === Float64
        @test eltype(values(prm.F)) === Float64
        @test values(prm.X) == Float64.(P5)

        # An integer panel takes the floating-point type that represents it, derived from
        # the division a return performs rather than named. The ingestion layer is the
        # entry point of integer prices (#1972): the one test of that entry point.
        Xi = TimeArray(ts5, P5, ["A", "B"])
        pri = price_ingestion(PriceIngestion(), Xi)
        @test eltype(values(pri.X)) === typeof(one(Int) / one(Int))
        @test values(pri.X) == P5
        @test PortfolioOptimisers.absence_type(Int) === Float64
        @test PortfolioOptimisers.absence_type(Float32) === Float32
        @test PortfolioOptimisers.absence_type(BigInt) === BigFloat
        @test PortfolioOptimisers.absence_type(Rational{Int}) === Rational{Int}

        # A `Rational` panel with no gap is carried as it is: nothing is absent, so nothing
        # is spelled. One holding a gap is refused by name, and so is one a join must pad.
        Xr = TimeArray(ts5, Rational{Int}.(P5), ["A", "B"])
        prr = price_ingestion(PriceIngestion(), Xr)
        @test eltype(values(prr.X)) === Rational{Int}
        Prm = Matrix{Union{Missing, Rational{Int}}}(Rational{Int}.(P5))
        Prm[1, 2] = missing
        Xrm = TimeArray(ts5, Prm, ["A", "B"])
        err = try
            price_ingestion(PriceIngestion(), Xrm)
        catch e
            e
        end
        @test isa(err, DomainError)
        @test err.val === Rational{Int}
        @test occursin("cannot carry one", err.msg)
        Fr = TimeArray(ts5[1:3], Rational{Int}.(reshape(1:3, :, 1)), ["f"])
        @test_throws DomainError price_ingestion(PriceIngestion(), Xr; F = Fr)
        # An inner join pads nothing, so it asks for no absence.
        @test eltype(values(price_ingestion(PriceIngestion(; join_method = :inner), Xr;
                                            F = Fr).X)) === Rational{Int}

        # The single-argument `unify_gaps` derives the same target from the series alone,
        # which is what a carrier built by hand gets at the conversion.
        @test PortfolioOptimisers.unify_gaps(X32) === X32
        @test eltype(values(PortfolioOptimisers.unify_gaps(Xi))) === Float64
        Pm = Matrix{Union{Missing, Int}}(P5)
        Pm[2, 1] = missing
        um = PortfolioOptimisers.unify_gaps(TimeArray(ts5, Pm, ["A", "B"]))
        @test eltype(values(um)) === Float64
        @test isnan(values(um)[2, 1])
        @test values(um)[1, 1] == 100.0
        @test_throws DomainError PortfolioOptimisers.absent_value(Rational{Int})
        @test_throws DomainError PortfolioOptimisers.absent_value(Int)
        @test isnan(PortfolioOptimisers.absent_value(Float32))
        @test PortfolioOptimisers.series_value_type(nothing) === Union{}
        @test PortfolioOptimisers.series_value_type(Xrm) === Rational{Int}
    end

    @testset "a PricesResult is re-ingested through the same verb" begin
        pr2 = price_ingestion(PriceIngestion(), PricesResult(; X = X59))
        @test Matrix(pr2.span) == Matrix(pr.span)
        @test_throws PortfolioOptimisers.IsEmptyError price_ingestion(PriceIngestion(),
                                                                      X59[Date[]])
        # A span the carrier states is a declaration already made, and a declaration is
        # never second-guessed: re-ingesting keeps it, the estimator's own `span` overrides
        # it, and the Span Rule runs only where neither states one.
        cal = trues(T59, N59)
        cal[1:8, 2] .= false
        prc = price_ingestion(PriceIngestion(), PricesResult(; X = X59, span = cal))
        @test prc.span === cal
        own = trues(T59, N59)
        pro = price_ingestion(PriceIngestion(; span = own),
                              PricesResult(; X = X59, span = cal))
        @test pro.span === own
        # A declared span is on the clock the caller handed in, so a collapse that moves the
        # clock refuses it by shape at the carrier rather than carrying it onto the wrong one.
        @test_throws DimensionMismatch price_ingestion(PriceIngestion(;
                                                                      collapse_args = (week,
                                                                                       last)),
                                                       PricesResult(; X = X59, span = cal))
    end

    @testset "an infinite price is refused by name at the door" begin
        # The Span Rule reads a non-finite cell as unpriced and the conversion would read it
        # as a price, computing a finite `-100 %` return from the pair it forms; the layer
        # refuses the one value its pieces would read differently, where the spelling is fixed.
        Pi = copy(P59)
        Pi[25, 1] = Inf
        Xi = TimeArray(collect(ts59), Pi, nx59)
        @test_throws DomainError price_ingestion(PriceIngestion(), Xi)
        @test_throws DomainError prices_to_returns(PricesResult(; X = Xi))
        Pi[25, 1] = -Inf
        @test_throws DomainError price_ingestion(PriceIngestion(),
                                                 TimeArray(collect(ts59), Pi, nx59))
        # A factor or benchmark series takes the same rule, and a one-column series too.
        Bi = TimeArray(collect(ts59), [t == 3 ? Inf : 1.0 + t for t in 1:T59], ["bm"])
        @test_throws DomainError price_ingestion(PriceIngestion(), X59; B = Bi)
        err = try
            price_ingestion(PriceIngestion(), Xi)
        catch e
            e
        end
        @test isa(err, DomainError)
        @test occursin("column `a`", sprint(showerror, err))
        @test occursin(string(ts59[25]), sprint(showerror, err))
        # `NaN` and `missing` are the absences, and both pass.
        @test isa(price_ingestion(PriceIngestion(), X59), PricesResult)
        @test isa(price_ingestion(PriceIngestion(), Xm59), PricesResult)
    end
end

# Issue #990. A column name says which series a column came from, and both doors refuse a
# name that cannot do that job any more. The refusal is one function,
# `assert_distinct_series_names`, called by `price_ingestion` before it merges and by
# `prices_to_returns` before it does.
@testset "A shared column name is refused at both doors" begin
    one59(name) = TimeArray(collect(ts59), reshape(fill(10.0, T59), T59, 1), [name])
    cae = PortfolioOptimisers.ConflictingArgumentError

    # `b` is an asset name, so this factor table collides with the asset table.
    Fb = TimeArray(collect(ts59),
                   50.0 .+ cumsum(randn(StableRNG(9732), T59, 2) ./ 10; dims = 1),
                   ["f", "b"])
    Bc = one59("c")            # `c` is an asset name too
    Fg, Bg = one59("g"), one59("g")    # the factor and the benchmark collide with each other
    Ff = one59("f")            # no collision with anything

    # What the collision did before the refusal, asserted rather than recalled: `merge`
    # renames the SECOND of two columns that share a name, so `M[colnames(F)]` reads `X`'s
    # column and the factor block silently carried an asset's prices.
    M = TimeSeries.merge(X59, Fb; method = :outer)
    @test TimeSeries.colnames(M) == [:a, :b, :c, :d, :f, :b_1]
    @test isequal(values(M[TimeSeries.colnames(Fb)])[:, 2], values(X59[:b]))

    # All three pairs, at the ingestion door.
    @test_throws cae price_ingestion(PriceIngestion(), X59; F = Fb)
    @test_throws cae price_ingestion(PriceIngestion(), X59; B = Bc)
    @test_throws cae price_ingestion(PriceIngestion(), X59; F = Fg, B = Bg)

    # And at the conversion's own door, which is the form issue #990 reported. The
    # conversion takes a carrier, so the collision reaches it on one: a hand-built
    # `PricesResult` is the one route that does not pass the ingestion door first.
    @test_throws cae prices_to_returns(PricesResult(; X = X59, F = Fb))
    @test_throws cae prices_to_returns(PricesResult(; X = X59, B = Bc))
    @test_throws cae prices_to_returns(PricesResult(; X = X59, F = Fg, B = Bg))

    # The error names the shared column, because a caller has to know which one to rename.
    err = try
        price_ingestion(PriceIngestion(), X59; F = Fb)
    catch e
        e
    end
    @test occursin("[:b]", err.msg)
    @test occursin("`X`", err.msg)
    @test occursin("`F`", err.msg)

    # The clock's own name is the layer's. A series carrying it takes the place of the column
    # the `DataFrames.DataFrame` conversion writes, and the block holding it reads dates as
    # prices.
    Xts = TimeArray(collect(ts59), P59, ["timestamp", "b", "c", "d"])
    @test_throws cae price_ingestion(PriceIngestion(), Xts)
    @test_throws cae prices_to_returns(Xts)
    @test_throws cae PortfolioOptimisers.assert_distinct_series_names(X59,
                                                                      one59("timestamp"))
    @test_throws cae PortfolioOptimisers.assert_distinct_series_names(X59, nothing,
                                                                      one59("timestamp"))

    # A name list is read off a table, and an absent table names nothing.
    @test PortfolioOptimisers.series_names(nothing) == Symbol[]
    @test PortfolioOptimisers.series_names(X59) == Symbol.(nx59)
    @test isnothing(PortfolioOptimisers.assert_distinct_series_names(X59, Ff, one59("bmk")))
    @test isnothing(PortfolioOptimisers.assert_distinct_series_names(X59))

    # A table's own duplicates cannot reach the door: every `TimeArray` constructor renames
    # them, so the refusal has nothing left to say about them.
    @test TimeSeries.colnames(TimeArray(collect(ts59), P59, ["a", "a", "a", "a"])) ==
          [:a, :a_1, :a_2, :a_3]

    # The names the refusal guarantees are what lets the conversion name its blocks outright.
    # The clock is the `timestamp` column, typed, and never a `Vector{Any}` of interleaved
    # dates and prices.
    rd = prices_to_returns(price_ingestion(PriceIngestion(), X59; F = Ff, B = one59("bmk")))
    @test isa(rd.ts, Vector{Date})
    @test rd.nx == nx59
    @test rd.nf == ["f"]
    @test rd.nb == ["bmk"]
    @test size(rd.X) == (T59 - 1, N59)
end

@testset "The layer emits one carrier, and it always carries a panel" begin
    pr = price_ingestion(PriceIngestion(), X59)
    rd = prices_to_returns(ptr59, pr)
    @test isa(rd, ReturnsResult)
    @test !isnothing(rd.pnl)
    @test rd.nx == nx59

    # `padding = false`, so the returns clock is one observation shorter than the prices.
    m = T59 - 1
    @test size(rd.X) == (m, N59)

    @testset "the active mask is the projected span, and the estimation mask follows the values" begin
        # A return consumes the earlier price of its pair, so the unpadded projection is
        # [first, last - 1]: b's inception emits no Held Gap, and c's delisting is booked one
        # observation earlier than its last price.
        amsk = falses(m, N59)
        amsk[:, 1] .= true
        amsk[9:m, 2] .= true
        amsk[1:31, 3] .= true
        amsk[:, 4] .= true
        @test Matrix(rd.pnl.amsk) == amsk
        # The estimation mask is the active mask intersected with finiteness, by construction.
        @test Matrix(rd.pnl.emsk) == amsk .& isfinite.(rd.X)
        # d's interior gap of k = 3 prices leaves k + 1 = 4 non-finite returns, and those four
        # are active but not estimable: the Held Gap.
        @test count(view(amsk, :, 4) .& .!view(Matrix(rd.pnl.emsk), :, 4)) == 4
    end

    @testset "the compressions: two integers per asset, and none at all" begin
        # A gapped ingestion keeps ADR 0129's exact compression across the clock crossing.
        @test isa(rd.pnl.amsk, PortfolioOptimisers.ListingSpan)
        # A gapless one with a Panel Field says "all of them" in O(1) for both masks. With no
        # Panel Field it emits no panel at all (#1882).
        @test isnothing(prices_to_returns(ptr59, price_ingestion(PriceIngestion(), Xg59)).pnl)
        fld = NumericPanelField(; name = "m", vals = ones(N59))
        rdg = prices_to_returns(ptr59,
                                price_ingestion(PriceIngestion(), Xg59;
                                                pnl = AssetPanel(; pf = [fld])))
        @test isa(rdg.pnl.amsk, PortfolioOptimisers.AllTrueMask)
        @test rdg.pnl.emsk === rdg.pnl.amsk
        @test all(rdg.pnl.amsk)
        @test size(rdg.pnl.amsk) == (m, N59)
        # Both are ordinary matrices of booleans to every reader.
        @test isa(rdg.pnl.amsk, AbstractMatrix{Bool})
        @test Base.IndexStyle(typeof(rdg.pnl.amsk)) === IndexCartesian()
        @test sprint(show, rdg.pnl.amsk) == "AllTrueMask($m × $N59)"
        @test sprint(show, MIME"text/plain"(), rdg.pnl.amsk) == "AllTrueMask($m × $N59)"
        @test_throws DomainError PortfolioOptimisers.AllTrueMask(-1, 2)
        @test_throws BoundsError rdg.pnl.amsk[m + 1, 1]
    end

    @testset "the masks slice in step with the returns under port_opt_view" begin
        v = PortfolioOptimisers.port_opt_view(rd, 10:20, [1, 4])
        @test size(v.X) == (11, 2)
        @test size(v.pnl.amsk) == (11, 2)
        @test Matrix(v.pnl.amsk) == Matrix(rd.pnl.amsk)[10:20, [1, 4]]
        @test Matrix(v.pnl.emsk) == Matrix(rd.pnl.emsk)[10:20, [1, 4]]
        # A price carrier's span slices the same way, and it is viewed rather than re-derived:
        # `c`'s delisting still reads as a delisting inside a window that ends before it.
        pv = PortfolioOptimisers.port_opt_view(pr, 1:20, 1:N59)
        @test size(pv.span) == (20, N59)
        @test Matrix(pv.span) == Matrix(pr.span)[1:20, :]
        @test all(view(Matrix(pv.span), :, 3))
        # A contiguous window in clock order cuts every interval to an interval, so the two
        # integers per asset survive the cut, and the conversion's active mask keeps the
        # compression on a fold's window: ADR 0132's claim on the layer's own path.
        @test isa(pv.span, PortfolioOptimisers.ListingSpan)
        pv2 = PortfolioOptimisers.port_opt_view(pr, 10:30, [2, 4])
        @test isa(pv2.span, PortfolioOptimisers.ListingSpan)
        @test Matrix(pv2.span) == Matrix(pr.span)[10:30, [2, 4]]
        @test isa(prices_to_returns(ptr59, pv2).pnl.amsk, PortfolioOptimisers.ListingSpan)
        @test Matrix(prices_to_returns(ptr59, pv2).pnl.amsk) ==
              Matrix(rd.pnl.amsk)[10:29, [2, 4]]
        # A window that ends inside `d`'s suspension still reads `d` as listed there.
        pv3 = PortfolioOptimisers.port_opt_view(pr, 15:19, 1:N59)
        @test isa(pv3.span, PortfolioOptimisers.ListingSpan)
        @test all(view(Matrix(pv3.span), :, 4))
        # Keeping the whole clock in order is the same case.
        pw = PortfolioOptimisers.port_opt_view(pr, 1:T59, [1, 3])
        @test isa(pw.span, PortfolioOptimisers.ListingSpan)
        @test Matrix(pw.span) == Matrix(pr.span)[:, [1, 3]]
        # A row cut that is not contiguous can split an interval in half, which no interval
        # can say, so the cut span is an ordinary view of booleans.
        pn = PortfolioOptimisers.port_opt_view(pr, [1, 3, 5, 20, 21], 1:N59)
        @test !isa(pn.span, PortfolioOptimisers.ListingSpan)
        @test Matrix(pn.span) == Matrix(pr.span)[[1, 3, 5, 20, 21], :]

        # A caller's own declaration is any matrix of booleans, and it slices the same way.
        own = trues(T59, N59)
        own[1:8, 2] .= false
        pd = PortfolioOptimisers.port_opt_view(price_ingestion(PriceIngestion(; span = own),
                                                               X59), 5:25, [2, 4])
        @test Matrix(pd.span) == own[5:25, [2, 4]]

        # A price-level filter that drops rows and columns cuts the span with them, and one
        # that only fills leaves it alone.
        mdf = fit_preprocessing(MissingDataFilter(; row_thr = 0.2), pr)
        pf = apply_preprocessing(mdf, pr)
        @test size(pf.span) == size(values(pf.X))
        pgf = fit_preprocessing(PriceGapFill(), pr)
        @test apply_preprocessing(pgf, pr).span === pr.span
    end

    @testset "the estimation mask is a snapshot, not a view over the returns" begin
        # A value-level rewrite of every return leaves both masks exactly where they were.
        before_a = Matrix(rd.pnl.amsk)
        before_e = Matrix(rd.pnl.emsk)
        rd2 = ReturnsResult(; nx = rd.nx, X = fill(0.01, size(rd.X)), ts = rd.ts,
                            pnl = rd.pnl)
        @test Matrix(rd2.pnl.amsk) == before_a
        @test Matrix(rd2.pnl.emsk) == before_e
        # The snapshot still records the Held Gap the rewritten values no longer show.
        @test !all(rd2.pnl.emsk)
        @test all(isfinite, rd2.X)
    end

    @testset "a caller's Panel Fields are kept and only the masks are the layer's" begin
        # A static panel joins at the panel's observation count, lazily lifted.
        stat = AssetPanel(; pf = [NumericPanelField(; name = "mcap", vals = ones(N59))])
        prs = price_ingestion(PriceIngestion(), X59; pnl = stat)
        rds = prices_to_returns(ptr59, prs)
        @test length(rds.pnl.pf) == 1
        @test PortfolioOptimisers.panel_field(rds.pnl, "mcap") isa NumericPanelField
        @test size(PortfolioOptimisers.panel_field(rds.pnl, "mcap").vals) == (m, N59)
        @test Matrix(rds.pnl.amsk) == Matrix(rd.pnl.amsk)
        @test !PortfolioOptimisers.panel_is_static(rds.pnl)

        # A time-varying panel keeps its fields, and both its masks are replaced rather than
        # kept. The active mask cannot be a declaration at the door: a time-varying panel
        # carries one by construction, and `asset_panel` writes an all-true one when none is
        # stated, so an all-true `amsk` beside a time-varying field is indistinguishable from
        # a declared all-listed calendar (#1069). The estimation mask cannot survive either:
        # one marking a non-finite return estimable would put a `NaN` into a fit.
        tv = AssetPanel(; pf = [NumericPanelField(; name = "mcap", vals = ones(T59, N59))],
                        amsk = trues(T59, N59), emsk = trues(T59, N59))
        prt = price_ingestion(PriceIngestion(), X59; pnl = tv)
        rdt = prices_to_returns(ptr59, prt)
        @test length(rdt.pnl.pf) == 1
        @test !all(rdt.pnl.amsk)
        @test Matrix(rdt.pnl.amsk) == Matrix(rd.pnl.amsk)
        @test !all(rdt.pnl.emsk)
        @test Matrix(rdt.pnl.emsk) == Matrix(rd.pnl.emsk)
        # The builder's placeholder is the same all-true `amsk`, and it meets the same door.
        tvb = asset_panel([NumericPanelInput(; name = "mcap", vals = ones(T59, N59))])
        @test all(tvb.amsk)
        rdb = prices_to_returns(ptr59, price_ingestion(PriceIngestion(), X59; pnl = tvb))
        @test Matrix(rdb.pnl.amsk) == Matrix(rd.pnl.amsk)
        # A listing statement enters as `span`, and the panel's Panel Fields ride beside it.
        cal = trues(T59, N59)
        cal[1:8, 2] .= false
        cal[33:40, 3] .= false
        cal[:, 4] .= false            # `d` is declared never listed, which no gap says
        prc = price_ingestion(PriceIngestion(; span = cal), X59; pnl = tv)
        rdc = prices_to_returns(ptr59, prc)
        @test length(rdc.pnl.pf) == 1
        @test !any(view(Matrix(rdc.pnl.amsk), :, 4))
        @test Matrix(rdc.pnl.amsk)[:, 1:3] == Matrix(rd.pnl.amsk)[:, 1:3]
    end
end

@testset "The layer's span bounds the layer's fill" begin
    # `PriceGapFill` asks the carrier for its Listing Span rather than deriving one, and a
    # carrier the layer built answers. That is what keeps a fill off a window's edge: a
    # window-local derivation reads `d`'s suspension at the edge as an inception there.
    pr = price_ingestion(PriceIngestion(), X59)
    @test PortfolioOptimisers.prices_listing_span(pr) === pr.span
    @test isnothing(PortfolioOptimisers.prices_listing_span(PricesResult(; X = X59)))

    res = fit_preprocessing(PriceGapFill(), pr)
    pf = apply_preprocessing(res, pr)
    # The fill states a price and not a listing, so the span rides through untouched and the
    # Span Rule reads the same listing off the filled panel as off the raw one.
    @test pf.span === pr.span
    @test Matrix(listing_span(values(pf.X))) == Matrix(pr.span)
    # `d`'s interior gap is filled, and neither `b`'s inception nor `c`'s delisting is.
    @test all(isfinite, view(values(pf.X), 18:20, 4))
    @test all(!isfinite, view(values(pf.X), 1:8, 2))
    @test all(!isfinite, view(values(pf.X), 33:40, 3))

    # A filled Held Gap is estimable, because a caller who filled has said the asset traded.
    rdf = prices_to_returns(ptr59, pf)
    @test all(view(Matrix(rdf.pnl.emsk), :, 4))
    @test !all(view(Matrix(rd59.pnl.emsk), :, 4))
end

@testset "An Asset Panel with no Panel Field states a universe and nothing else" begin
    a = trues(5, 3)
    a[1, 1] = false
    e = copy(a)
    e[2, 2] = false
    pnl = AssetPanel(; amsk = a, emsk = e)
    # Its Panel Fields are `nothing`, never an empty vector (#1882).
    @test isnothing(pnl.pf)
    @test pnl isa AssetPanel{Nothing}
    @test PortfolioOptimisers.panel_axes(pnl) == (5, 3)
    @test !PortfolioOptimisers.panel_is_static(pnl)

    # It slices like any other panel, and the slice is still field-less.
    v = PortfolioOptimisers.port_opt_view(pnl, 2:4, [1, 3])
    @test isnothing(v.pf)
    @test size(v.amsk) == (3, 2)

    # It derives no Feature Matrix, because it holds no feature data.
    @test PortfolioOptimisers.panel_feature_matrix(pnl) === (nothing, nothing)
    @test isnothing(PortfolioOptimisers.panel_feature_names(pnl))
    @test_throws KeyError panel_field(pnl, "mcap")
    @test isempty(PortfolioOptimisers.each_panel_field(pnl))

    # A panel with neither a field nor a mask carries nothing at all and is refused, and so
    # is an empty vector of Panel Fields, with or without masks.
    @test_throws PortfolioOptimisers.IsEmptyError AssetPanel()
    @test_throws PortfolioOptimisers.IsEmptyError AssetPanel(;
                                                             pf = PortfolioOptimisers.AbstractPanelField[])
    @test_throws PortfolioOptimisers.IsEmptyError AssetPanel(;
                                                             pf = PortfolioOptimisers.AbstractPanelField[],
                                                             amsk = a, emsk = e)
    # A static panel still needs a field: nothing else would state its asset axis.
    @test PortfolioOptimisers.panel_axes([NumericPanelField(; name = "m", vals = ones(3))],
                                         nothing) == (3,)
end

@testset "A carrier the layer did not build states no universe" begin
    # No span and no gap: nothing to state, and no panel is emitted.
    @test isnothing(prices_to_returns(ptr59, PricesResult(; X = Xg59)).pnl)
    # A span and no gap: the masks are all true and state nothing that the finiteness of
    # the returns does not state, so no panel is emitted either (#1882). A Panel Field
    # keeps the panel, with all-true masks.
    @test isnothing(prices_to_returns(ptr59, price_ingestion(PriceIngestion(), Xg59)).pnl)
    @test isnothing(prices_to_returns(Xg59).pnl)
    fld = NumericPanelField(; name = "m", vals = ones(size(values(Xg59), 2)))
    rdk = prices_to_returns(ptr59,
                            price_ingestion(PriceIngestion(), Xg59;
                                            pnl = AssetPanel(; pf = [fld])))
    @test rdk.pnl.amsk isa PortfolioOptimisers.AllTrueMask
    @test length(rdk.pnl.pf) == 1

    # No span and gaps: still no universe, and still no panel. ADR 0133 deleted the
    # window-local derivation rather than rewording it -- a delisting straddling the window
    # end reads there as an asset that was never listed, so the branch answered a question it
    # could not answer correctly. The gaps are carried either way, and with no panel the
    # Coverage Universe reads finiteness alone.
    bare = PricesResult(; X = X59)
    rdw = prices_to_returns(ptr59, bare)
    @test isnothing(rdw.pnl)
    @test size(rdw.X) == (T59 - 1, N59)
    @test any(!isfinite, rdw.X)
    # The rule is total: two methods, and neither of them warns or refuses.
    @test PortfolioOptimisers.returns_universe_masks(nothing, rdw.X) === (nothing, nothing)
    @test length(methods(PortfolioOptimisers.returns_universe_masks)) == 2

    # The contradiction `assert_span_convertible` reported cannot be written any more: there
    # is no keyword that would delete the gaps a span describes.
    @test !isdefined(PortfolioOptimisers, :assert_span_convertible)
    pr = price_ingestion(PriceIngestion(), X59)
    rdn = prices_to_returns(PricesToReturns(), pr)
    @test !all(rdn.pnl.emsk)

    # A span that does not fit the price clock is refused outright.
    @test_throws DimensionMismatch PricesResult(; X = X59, span = trues(T59 + 1, N59))
    @test_throws DimensionMismatch PricesResult(; X = X59, span = trues(T59, N59 + 1))
    # The conversion checks the shape again, because a `span` reaches it on a carrier that
    # a caller may have rebuilt around a different price table.
    @test_throws DimensionMismatch PortfolioOptimisers.assert_span_shape(trues(T59,
                                                                               N59 + 1),
                                                                         T59, N59)
end

@testset "assert_universe_aligned narrows to a provenance check" begin
    pr = price_ingestion(PriceIngestion(), X59)
    pipe = Pipeline(; steps = (ptr59, EmpiricalPrior(), EqualWeighted()))
    res = fit(pipe, pr)
    rd = res.ctx.returns
    @test !isnothing(rd.pnl)
    @test PortfolioOptimisers.assert_universe_aligned(res, rd) === nothing

    # A window carrying a different asset set is still refused by name.
    other = ReturnsResult(; nx = nx59[1:3], X = rd.X[:, 1:3])
    @test_throws ArgumentError PortfolioOptimisers.assert_universe_aligned(res, other)

    # A window with no panel passes where the fitted context holds one. The layer emits no
    # panel for a gapless window, so a gapless test window and a gapped training window of
    # one ingestion differ in panel presence (#1882).
    stripped = ReturnsResult(; nx = rd.nx, X = rd.X, ts = rd.ts)
    @test PortfolioOptimisers.assert_universe_aligned(res, stripped) === nothing

    # A fitted context with no returns slot has nothing to compare against, so the check
    # is silent rather than guessing.
    price_only = fit(Pipeline(; steps = (MissingDataFilter(),)), pr)
    @test isnothing(price_only.ctx.returns)
    @test PortfolioOptimisers.assert_universe_aligned(price_only, rd) === nothing
end

@testset "A gapped price table reaches a walk-forward fold with nothing hand-built" begin
    # The destination of map #955: no hand-built ReturnsResult, and no hand-built mask.
    pr = price_ingestion(PriceIngestion(), X59)
    pipe = Pipeline(; steps = (ptr59, EmpiricalPrior(), EqualWeighted()))
    iwf = IndexWalkForward(20, 8)
    p = cross_val_predict(pipe, pr, iwf)
    @test length(p.pred) >= 2
    rd = prices_to_returns(ptr59, pr)
    cv = split(iwf, pr)
    for (k, f) in pairs(p.pred)
        # Reduce-and-expand answers on the full universe, and the panel the layer emitted is
        # what drove the reduction: no mask was written by hand anywhere on this path.
        @test length(f.res.w) == N59
        @test all(isfinite, f.res.w)
        @test !isnothing(f.res.pr.pnl)

        # The fold's Investable Mask is the Coverage Universe the ingested panel states, and
        # every asset outside it holds exactly zero rather than a small number.
        tr = cv.train_idx[k]
        rows = tr[1]:(last(tr) - 1)
        cm = PortfolioOptimisers.coverage_mask(view(rd.X, rows, :),
                                               PortfolioOptimisers.port_opt_view(rd.pnl,
                                                                                 rows,
                                                                                 1:N59))
        @test f.res.imsk == cm
        @test all(iszero, view(f.res.w, .!cm))
        @test isapprox(sum(f.res.w), 1; rtol = 1e-8)
    end

    # The universe each fold states is the panel-wide one cut to the window, never one
    # re-derived from it: `c` is still listed inside a window that ends before its delisting.
    for tr in split(iwf, rd).train_idx
        v = PortfolioOptimisers.port_opt_view(rd, tr, 1:N59)
        @test Matrix(v.pnl.amsk) == Matrix(rd.pnl.amsk)[tr, :]
    end
end

@testset "The conversion deletes nothing, and the universe is stated rather than survived" begin
    # Issue #985, ADR 0133. The evidence the ticket asks to reproduce, re-measured here.
    # A 40 x 4 table, one asset delisted after observation 30 and one suspended for three
    # observations, and no leading gap: the question is what the conversion does with them,
    # not what the Span Rule reads.
    T, N = 40, 4
    ts = collect(Date(2020, 1, 1):Day(1):(Date(2020, 1, 1) + Day(T - 1)))
    nx = ["a", "b", "c", "d"]
    P = 100.0 .+ cumsum(randn(StableRNG(985), T, N) ./ 10; dims = 1)
    P[31:40, 3] .= NaN          # c delists after observation 30
    P[18:20, 4] .= NaN          # d is suspended for three observations
    X = TimeArray(ts, P, nx)
    slv985 = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                    settings = Dict("verbose" => false),
                    check_sol = (; allow_local = true, allow_almost = true))

    # The conversion keeps the whole clock and the whole universe, and the gaps land where
    # the arithmetic puts them: 10 + 1 non-finite returns for the delisting and 3 + 1 for the
    # suspension, 14 in all.
    pr = price_ingestion(PriceIngestion(), X)
    rd = prices_to_returns(PricesToReturns(), pr)
    @test size(rd.X) == (T - 1, N)
    @test count(!isfinite, rd.X) == 14
    @test !isnothing(rd.pnl)

    # The universe the panel states excludes exactly the two assets the window cannot
    # estimate, and they hold zero rather than a small number.
    res = optimise(MeanRisk(; obj = MinimumRisk(),
                            opt = JuMPOptimiser(; pe = prior(EmpiricalPrior(), rd),
                                                slv = slv985)))
    @test res.imsk == Bool[1, 1, 0, 0]
    @test isapprox(res.w, [0.5217, 0.4783, 0.0, 0.0]; atol = 1e-4)
    @test iszero(res.w[3]) && iszero(res.w[4])

    # What the deleted path did, reproduced by hand: delete every observation row that holds
    # a gap and the table is 26 of 39 rows, and the two dead names take 43% of the book
    # because nothing is left to say they are dead. Ingestion is the only door, so the
    # universe is still stated -- and what it states is the falsehood the deletion
    # manufactured: every asset listed and estimable at every surviving observation. That
    # universe states nothing beyond finiteness, so the layer emits no panel (#1882).
    kept = [t for t in 1:T if all(isfinite, view(P, t, :))]
    rdd = prices_to_returns(TimeArray(ts[kept], P[kept, :], nx))
    @test size(rdd.X, 1) == 26
    @test isnothing(rdd.pnl)
    @test all(isfinite, rdd.X)
    resd = optimise(MeanRisk(; obj = MinimumRisk(),
                             opt = JuMPOptimiser(; pe = prior(EmpiricalPrior(), rdd),
                                                 slv = slv985)))
    @test resd.w[3] + resd.w[4] > 0.4

    # The two spellings are one gap, and with `impute_method` deleted there is no path left
    # on which they could differ.
    Pm = Matrix{Union{Missing, Float64}}(P)
    Pm[.!isfinite.(P)] .= missing
    rdm = prices_to_returns(PricesToReturns(),
                            price_ingestion(PriceIngestion(), TimeArray(ts, Pm, nx)))
    @test isequal(rdm.X, rd.X)
    @test Matrix(rdm.pnl.emsk) == Matrix(rd.pnl.emsk)
end

# Map #955, ADR 0133. The conversion takes a carrier, so the implied volatilities reach it as a
# field rather than as a keyword, and the one thing it does with them is project them onto the
# returns clock: a return costs the first observation unless `padding` keeps it.
@testset "the carrier's implied volatilities are cut to the returns clock" begin
    iv59 = TimeArray(collect(ts59), fill(0.2, T59, N59), nx59)
    pri = price_ingestion(PriceIngestion(), X59; iv = iv59, ivpa = 1.5)

    rd = prices_to_returns(pri)
    @test size(rd.iv) == (T59 - 1, N59)
    @test all(rd.iv .== 0.2)
    @test rd.ivpa == 1.5

    # Under `padding` the returns keep the price clock, so the implied volatilities do too.
    @test size(prices_to_returns(pri; padding = true).iv) == (T59, N59)

    # A per-asset adjustment is checked against the asset axis rather than carried blindly.
    prv = price_ingestion(PriceIngestion(), X59; iv = iv59, ivpa = fill(1.5, N59))
    @test length(prices_to_returns(prv).ivpa) == N59

    # A carrier built by hand can state implied volatilities that do not cover the returns
    # clock, and the conversion refuses rather than padding: only the door pads.
    short = PricesResult(; X = X59, iv = iv59[collect(ts59)[1:(T59 - 2)]])
    @test_throws ArgumentError prices_to_returns(short)
end

# Map #955, ADR 0135, issue #1002. An absence is carried on every axis the layer touches: an
# implied volatility the source is silent on is padded `NaN` at the door, both carriers admit
# one, and the estimator that reads the series is what excludes the asset — #995 built that
# narrowing on the keyword path, and this is the carried path reaching it.
@testset "an absent implied volatility is carried to the estimator that excludes it" begin
    using Statistics
    Tg, Ng = 12, 3
    tsg = Date(2020, 1, 1):Day(1):(Date(2020, 1, 1) + Day(Tg - 1))
    nxg = ["A", "B", "C"]
    Xg = TimeArray(collect(tsg), 100.0 .+ cumsum(randn(StableRNG(1002), Tg, Ng); dims = 1),
                   nxg)
    ivfull = fill(0.2, Tg, Ng)

    # `C`'s implied volatility starts three days after the assets. The source spells that
    # as three `NaN` cells on the full clock — a gap the source states rather than an
    # observation the layer pads, so nothing is reported — and the returns carrier holds
    # the two that survive the conversion.
    ivc = TimeArray(collect(tsg)[4:end], ivfull[4:end, 3:3], nxg[3:3])
    ivab = TimeArray(collect(tsg), ivfull[:, 1:2], nxg[1:2])
    ivr = TimeSeries.merge(ivab, ivc; method = :left)
    @test findall(isnan, values(ivr)[:, 3]) == [1, 2, 3]
    prg = @test_logs price_ingestion(PriceIngestion(; strict = true), Xg; iv = ivr,
                                     ivpa = 1.2)
    @test TimeSeries.timestamp(prg.iv) == collect(tsg)
    @test findall(isnan, values(prg.iv)[:, 3]) == [1, 2, 3]
    @test all(isfinite, values(prg.iv)[:, 1:2])
    rdg = prices_to_returns(prg)
    @test size(rdg.iv) == (Tg - 1, Ng)
    @test findall(isnan, rdg.iv[:, 3]) == [1, 2]
    @test rdg.ivpa == 1.2

    # The estimator narrows its Coverage Universe to the columns whose implied
    # volatilities are complete: `C` takes the `NaN` row and column an absent return takes,
    # and the surviving block is the fit on `A` and `B` alone.
    ce = ImpliedVolatility(; ppy = 252, alg = ImpliedVolatilityPremium())
    for f in (cov, cor)
        m = f(ce, rdg.X, rdg.pnl; iv = rdg.iv, ivpa = rdg.ivpa)
        @test all(isnan, view(m, 3, :))
        @test all(isnan, view(m, :, 3))
        @test all(isfinite, view(m, 1:2, 1:2))
        @test view(m, 1:2, 1:2) == f(ce, rdg.X[:, 1:2]; iv = rdg.iv[:, 1:2], ivpa = 1.2)
    end
    # And the same carrier reaches a prior, which is the path a Pipeline takes.
    pr = prior(EmpiricalPrior(; ce = ce), rdg)
    @test all(isnan, view(pr.sigma, 3, :))
    @test all(isfinite, view(pr.sigma, 1:2, 1:2))

    # A complete implied-volatility surface pads nothing and fits every column, so the
    # carried path and the hand-built path agree entry for entry.
    # The surface is built outside the `@test_logs`, whose log must hold the ingestion's
    # records alone: a `TimeArray` built from string column names warns a deprecation on
    # a current TimeSeries, and that warning is the constructor's, not the layer's.
    ivfulla = TimeArray(collect(tsg), ivfull, nxg)
    prf = @test_logs price_ingestion(PriceIngestion(; strict = true), Xg; iv = ivfulla,
                                     ivpa = 1.2)
    rdf = prices_to_returns(prf)
    @test all(isfinite, cov(ce, rdf.X, rdf.pnl; iv = rdf.iv, ivpa = rdf.ivpa))

    # The carriers' guard is non-negative WHERE A VALUE IS PRESENT. A `NaN` is an absence
    # and passes; so does a `missing`, the spelling a hand-built carrier may hold, which
    # the conversion unifies to `NaN` before any reader sees it; a negative value is
    # refused by both carriers, and an infinite one is a present value and passes.
    ivneg = copy(ivfull)
    ivneg[5, 2] = -0.1
    @test_throws DomainError PricesResult(; X = Xg,
                                          iv = TimeArray(collect(tsg), ivneg, nxg))
    @test_throws DomainError ReturnsResult(; nx = nxg, X = rdg.X, ts = rdg.ts,
                                           iv = ivneg[2:end, :], ivpa = 1.2)
    ivm = Matrix{Union{Missing, Float64}}(ivfull)
    ivm[6, 1] = missing
    prmis = PricesResult(; X = Xg, iv = TimeArray(collect(tsg), ivm, nxg), ivpa = 1.2)
    rdm = prices_to_returns(prmis)
    @test eltype(rdm.iv) === Float64
    @test findall(isnan, rdm.iv[:, 1]) == [5]
    ivmn = copy(ivm)
    ivmn[7, 3] = -1.0
    @test_throws DomainError PricesResult(; X = Xg, iv = TimeArray(collect(tsg), ivmn, nxg))
    # An infinity is neither a volatility nor the marker of an absence, so it is refused
    # on the same rule as an infinite return, at every carrier that reads the surface.
    ivinf = copy(ivfull)
    ivinf[5, 2] = Inf
    @test_throws DomainError PricesResult(; X = Xg,
                                          iv = TimeArray(collect(tsg), ivinf, nxg))
    @test_throws DomainError ReturnsResult(; nx = nxg, X = rdg.X, ts = rdg.ts,
                                           iv = ivinf[2:end, :], ivpa = 1.2)
    @test_throws DomainError PortfolioOptimisers.assert_nonneg_where_present([-1.0, NaN],
                                                                             :iv)
    @test_throws DomainError PortfolioOptimisers.assert_nonneg_where_present([Inf, NaN],
                                                                             :iv)
    @test_throws DomainError PortfolioOptimisers.assert_nonneg_where_present([-Inf, NaN],
                                                                             :iv)
    @test isnothing(PortfolioOptimisers.assert_nonneg_where_present([missing, NaN, 0.0,
                                                                     1.0], :iv))
    # A wrong-shaped surface reports its shape, before any value is read.
    @test_throws DimensionMismatch ReturnsResult(; nx = nxg, X = rdg.X, ts = rdg.ts,
                                                 iv = ivinf, ivpa = 1.2)
    # An empty surface is still refused, before the sign is read.
    @test_throws PortfolioOptimisers.IsEmptyError ReturnsResult(; nx = nxg, X = rdg.X,
                                                                ts = rdg.ts,
                                                                iv = zeros(0, Ng),
                                                                ivpa = 1.2)
end

# Issue #979, the sweep of `src/03_InputData/07_PriceIngestion.jl`. Each check computes the
# number the docstring states and compares it with the number the code returns.
@testset "The sweep of the ingestion file: the docstrings agree with the code" begin
    ts5 = Date(2020, 1, 1):Day(1):Date(2020, 1, 5)
    P5 = [100 50; 101 51; 102 52; 103 53; 104 54]
    X5 = TimeArray(ts5, Float64.(P5), ["A", "B"])

    # A table whose element type admits `missing` but that holds no `missing` spells no
    # absence, so a type that cannot hold one is not asked to. One `missing` is refused.
    Pu = Matrix{Union{Missing, Rational{Int}}}(Rational{Int}.(P5))
    pru = price_ingestion(PriceIngestion(), TimeArray(ts5, Pu, ["A", "B"]))
    @test eltype(values(pru.X)) === Rational{Int}
    @test values(pru.X) == Rational{Int}.(P5)
    Pu[1, 2] = missing
    @test_throws DomainError price_ingestion(PriceIngestion(),
                                             TimeArray(ts5, Pu, ["A", "B"]))
    Pf = Matrix{Union{Missing, Float64}}(Float64.(P5))
    @test eltype(values(PortfolioOptimisers.unify_gaps(TimeArray(ts5, Pf, ["A", "B"])))) ===
          Float64

    # An infinity is refused before the untouched return, which is step 1 of `unify_gaps`.
    Xinf = TimeArray(ts5, [1.0 2; 3 Inf; 4 5; 6 7; 8 9], ["A", "B"])
    @test_throws DomainError PortfolioOptimisers.unify_gaps(Xinf)
    @test_throws DomainError PortfolioOptimisers.unify_gaps(Xinf, Float64)

    # A table that holds `missing` alone gives no value type to derive, and the refusal
    # names the cause. Beside a priced table, it takes the priced table's type.
    Xm = TimeArray(ts5, Matrix{Missing}(missing, 5, 2), ["A", "B"])
    @test PortfolioOptimisers.series_value_type(Xm) === Union{}
    err = try
        price_ingestion(PriceIngestion(), Xm)
    catch e
        e
    end
    @test isa(err, DomainError)
    @test occursin("`missing` alone", err.msg)
    @test_throws DomainError PortfolioOptimisers.unify_gaps(Xm)
    @test_throws DomainError PortfolioOptimisers.absence_type(Union{})
    Bm = TimeArray(ts5, Vector{Missing}(missing, 5), ["bm"])
    prm = price_ingestion(PriceIngestion(), X5; B = Bm)
    @test eltype(values(prm.B)) === Float64
    @test all(isnan, values(prm.B))

    # `join_method` takes the three documented joins and nothing else.
    @test [PriceIngestion(; join_method = m).join_method for m in (:left, :outer, :inner)] ==
          [:left, :outer, :inner]
    @test_throws ArgumentError PriceIngestion(; join_method = :right)
    @test_throws ArgumentError PriceIngestion(; join_method = :lefft)

    # The alignment asks for an absence before it knows whether it pads, as a join that can
    # pad does: a `Rational` implied volatility on the full clock is refused by name.
    ivr = TimeArray(ts5, fill(1 // 5, 5, 2), ["A", "B"])
    @test_throws DomainError PortfolioOptimisers.align_series(ivr, collect(ts5))
    # A one-column series held as a vector aligns to a one-column table.
    ivv = TimeArray(collect(ts5)[2:4], [0.1, 0.2, 0.3], ["A"])
    a = PortfolioOptimisers.align_series(ivv, collect(ts5))
    @test isequal(values(a), reshape([NaN, 0.1, 0.2, 0.3, NaN], :, 1))
    @test PortfolioOptimisers.padded_observations(ivv, collect(ts5)) == 2
    @test PortfolioOptimisers.padded_observations(nothing, collect(ts5)) == 0
    @test PortfolioOptimisers.padding_report_line("iv", ivv, collect(ts5)) ==
          "`iv` at 2 of 5 observations, in every column (A)"

    # `TimeSeries.merge` pads with the same bits `absent_value` writes.
    X32 = TimeArray(ts5, Float32.(P5), ["A", "B"])
    F32 = TimeArray(collect(ts5)[1:3], Float32.(reshape(1:3, :, 1)), ["f"])
    M = TimeSeries.merge(X32, F32; method = :left)
    @test reinterpret(UInt32, values(M)[5, 3]) ===
          reinterpret(UInt32, PortfolioOptimisers.absent_value(Float32))

    # A collapse projects a time-varying Panel Field at the last row of each period, whatever
    # the timestamp function picks (#1329): a period's prices and Panel Field values come
    # from one day under `last` and under `first` with a `last` value function alike.
    T = 21
    tsd = collect(Date(2020, 1, 6):Day(1):(Date(2020, 1, 6) + Day(T - 1)))
    Xd = TimeArray(tsd, 100.0 .+ reshape(collect(1.0:(2T)), T, 2), ["A", "B"])
    pnl = AssetPanel(;
                     pf = [NumericPanelField(; name = "row",
                                             vals = repeat(collect(1.0:T), 1, 2))],
                     amsk = trues(T, 2), emsk = trues(T, 2))
    prl = price_ingestion(PriceIngestion(; collapse_args = (Dates.week, last)), Xd;
                          pnl = pnl)
    prf = price_ingestion(PriceIngestion(; collapse_args = (Dates.week, first, last)), Xd;
                          pnl = pnl)
    @test values(prl.X)[:, 1] == values(prf.X)[:, 1] == [107.0, 114.0, 121.0]
    @test PortfolioOptimisers.panel_field(prl.pnl, "row").vals[:, 1] == [7.0, 14.0, 21.0]
    @test PortfolioOptimisers.panel_field(prf.pnl, "row").vals[:, 1] == [7.0, 14.0, 21.0]
    # A timestamp function that makes timestamps `X` never had no longer refuses: the
    # projection reads the rows of each period, not the emitted timestamps.
    prn = price_ingestion(PriceIngestion(;
                                         collapse_args = (Dates.week, t -> last(t) + Day(1),
                                                          last)), Xd; pnl = pnl)
    @test TimeSeries.timestamp(prn.X) == tsd[[7, 14, 21]] .+ Day(1)
    @test PortfolioOptimisers.panel_field(prn.pnl, "row").vals[:, 1] == [7.0, 14.0, 21.0]
    # An inner join that drops the last day of a week reduces that week over the rows it
    # kept, and the Panel Field takes the last of those rows too.
    Bd = TimeArray(tsd[1:(T - 1)], collect(1.0:(T - 1)), ["bm"])
    pri = price_ingestion(PriceIngestion(; join_method = :inner,
                                         collapse_args = (Dates.week, first, last)), Xd;
                          B = Bd, pnl = pnl)
    @test values(pri.X)[:, 1] == [107.0, 114.0, 120.0]
    @test PortfolioOptimisers.panel_field(pri.pnl, "row").vals[:, 1] == [7.0, 14.0, 20.0]
    # An outer join that adds a row the asset table never had cannot project a
    # time-varying panel, and says so.
    tv5 = AssetPanel(;
                     pf = [NumericPanelField(; name = "mcap",
                                             vals = reshape(collect(1.0:10.0), 5, 2))],
                     amsk = trues(5, 2), emsk = trues(5, 2))
    Bl = TimeArray(Date(2019, 12, 30):Day(1):Date(2020, 1, 5), collect(1.0:7.0), ["bm"])
    @test_throws ArgumentError price_ingestion(PriceIngestion(; join_method = :outer), X5;
                                               B = Bl, pnl = tv5)

    # A contiguous window of a `ListingSpan` keeps two integers per asset and agrees with the
    # boolean view cell for cell, over random spans, windows and asset subsets.
    rng = StableRNG(979)
    nls = 0
    agree = true
    for _ in 1:500
        n = rand(rng, 1:12)
        na = rand(rng, 1:4)
        fst = rand(rng, 1:(n + 1), na)
        lst = [rand(rng, (f - 1):n) for f in fst]
        ls = PortfolioOptimisers.ListingSpan(fst, lst, n)
        ts = collect(Date(2020, 1, 1):Day(1):(Date(2020, 1, 1) + Day(n - 1)))
        lo = rand(rng, 1:n)
        sel = if rand(rng) < 0.7
            ts[lo:rand(rng, (lo - 1):n)]
        else
            sort(ts[unique(rand(rng, 1:n, rand(rng, 1:n)))])
        end
        j = rand(rng) < 0.5 ? Colon() : sort(unique(rand(rng, 1:na, rand(rng, 1:na))))
        v = PortfolioOptimisers.listing_span_view(ls, sel, ts, j)
        nls += isa(v, PortfolioOptimisers.ListingSpan)
        agree &= Matrix(v) == Matrix(ls)[indexin(sel, ts), j]
    end
    @test agree
    @test nls > 0
end

#=
The Exogenous Series (#1366, ADR 0184): named series that belong to no asset. A `PricesResult`
holds their levels, and `prices_to_returns` converts them with the return rule of the assets, so a
`ReturnsResult` holds their returns. Every view and every rebuild carries them, and they never add
or drop an observation of the assets.
=#
using Dates, Statistics

@testset "The Exogenous Series" begin
    PO = PortfolioOptimisers
    cae = PO.ConflictingArgumentError
    ts = Date(2020, 1, 1):Day(1):Date(2020, 1, 10)
    rng = StableRNG(1_366)
    Xp = TimeArray(ts, 100 .+ cumsum(randn(rng, 10, 3); dims = 1), ["A", "B", "C"])
    lv = 1 .+ 0.01 .* cumsum(randn(rng, 10, 2); dims = 1)
    E = TimeArray(ts, lv, ["EUR", "JPY"])
    simple(L) = L[2:end, :] ./ L[1:(end - 1), :] .- 1
    logr(L) = log.(L[2:end, :] ./ L[1:(end - 1), :])

    @testset "A PricesResult holds levels, and a ReturnsResult holds their returns" begin
        pr = PricesResult(; X = Xp, E = E)
        rs = prices_to_returns(pr)
        @test rs.ne == ["EUR", "JPY"]
        @test rs.E ≈ simple(lv)
        @test size(rs.E, 1) == size(rs.X, 1)
        @test prices_to_returns(pr; ret_method = :log).E ≈ logr(lv)
        # The padding of the assets reaches E too, so the two keep one row count.
        rp = prices_to_returns(pr; padding = true)
        @test size(rp.E) == (10, 2)
        @test all(isnan, rp.E[1, :])
        # Without E the conversion is unchanged.
        @test isnothing(prices_to_returns(PricesResult(; X = Xp)).E)
    end

    @testset "The ingestion aligns E by timestamp and never moves the clock of the assets" begin
        # E is silent on the 4th, and states a day the assets do not.
        tsE = [ts[1:3]; ts[5:10]; Date(2021, 1, 1)]
        Eg = TimeArray(tsE, vcat(lv[[1, 2, 3, 5, 6, 7, 8, 9, 10], :], [9.0 9.0]),
                       ["EUR", "JPY"])
        pr = @test_logs (:warn, r"`E` at 1 of 10 observations") min_level = Logging.Warn price_ingestion(PriceIngestion(),
                                                                                                         Xp;
                                                                                                         E = Eg)
        @test TimeSeries.timestamp(pr.E) == TimeSeries.timestamp(pr.X)
        @test all(isnan, values(pr.E)[4, :])
        rd = prices_to_returns(pr)
        @test size(rd.X, 1) == 9
        # A gap reaches the two returns that read it, and no other row.
        @test findall(isnan, rd.E[:, 1]) == [3, 4]
        @test isfinite(rd.E[5, 1])
        @test_throws ArgumentError price_ingestion(PriceIngestion(; strict = true), Xp;
                                                   E = Eg)
        # A missing level is an absence, as a missing price is.
        Em = TimeArray(ts,
                       Union{Missing, Float64}[lv[1:4, :]; missing missing; lv[6:10, :]],
                       ["EUR", "JPY"])
        rm = prices_to_returns(price_ingestion(PriceIngestion(), Xp; E = Em))
        @test findall(isnan, rm.E[:, 2]) == [4, 5]
        # The ingestion of a PricesResult carries its E.
        @test price_ingestion(PriceIngestion(), PricesResult(; X = Xp, E = E)).E == E
    end

    @testset "A name of E belongs to no other series" begin
        @test_throws cae price_ingestion(PriceIngestion(), Xp;
                                         E = TimeArray(ts, lv, ["A", "JPY"]))
        @test_throws cae prices_to_returns(PricesResult(; X = Xp,
                                                        F = TimeArray(ts, lv, ["EUR", "f"]),
                                                        E = E))
        # A PricesResult built by hand states one clock, and E must state it.
        @test_throws cae prices_to_returns(PricesResult(; X = Xp,
                                                        E = TimeArray(ts[2:10], lv[2:10, :],
                                                                      ["EUR", "JPY"])))
        @test_throws PO.IsEmptyError PricesResult(; X = Xp, E = E[[Date(2030, 1, 1)]])
    end

    @testset "The online conversion gives the batch E" begin
        tsE = [ts[1:3]; ts[5:10]]
        Eg = TimeArray(tsE, lv[[1, 2, 3, 5, 6, 7, 8, 9, 10], :], ["EUR", "JPY"])
        for pr in
            (PricesResult(; X = Xp, E = E), price_ingestion(PriceIngestion(), Xp; E = Eg)),
            alg in (nothing, CatchUpGapReturn()), m in (:simple, :log)

            ptr = PricesToReturns(; ret_method = m, gap_return_alg = alg)
            s1, r1 = PO.partial_fit_transform(ptr, PO.port_opt_view(pr, 1:4))
            s2, r2 = PO.partial_fit_transform(s1, PO.port_opt_view(pr, 5:10))
            @test isequal(vcat(r1.E, r2.E), prices_to_returns(ptr, pr).E)
            @test r2.ne == ["EUR", "JPY"]
        end
    end

    @testset "A view cuts E by rows, and an asset view passes it through" begin
        rd = prices_to_returns(PricesResult(; X = Xp, E = E))
        v = PO.port_opt_view(rd, 2:5, [1, 3])
        @test v.E == rd.E[2:5, :]
        @test v.ne == rd.ne
        va = PO.port_opt_view(rd, [2])
        @test va.E === rd.E
        pv = PO.port_opt_view(PricesResult(; X = Xp, E = E), 3:6, [2])
        @test values(pv.E) == lv[3:6, :]
        @test TimeSeries.colnames(pv.E) == [:EUR, :JPY]
    end

    @testset "The constructors check E against the other series" begin
        X = randn(StableRNG(2), 5, 2)
        @test_throws PO.IsNothingError ReturnsResult(; nx = ["a", "b"], X = X,
                                                     E = ones(5, 1))
        @test_throws DimensionMismatch ReturnsResult(; nx = ["a", "b"], X = X, ne = ["u"],
                                                     E = ones(4, 1))
        @test_throws DimensionMismatch ReturnsResult(; nx = ["a", "b"], X = X,
                                                     ne = ["u", "v"], E = ones(5, 1))
        @test_throws DimensionMismatch ReturnsResult(; nf = ["f"], F = ones(5, 1),
                                                     ne = ["u"], E = ones(4, 1))
        @test_throws DimensionMismatch ReturnsResult(; nx = ["a", "b"], X = X,
                                                     ts = collect(ts[1:5]), ne = ["u"],
                                                     E = ones(4, 1))
        rd = ReturnsResult(; nx = ["a", "b"], X = X, ne = ["u"], E = [1.0; NaN; 3; 4; 5;;])
        @test isnan(rd.E[2])
    end

    @testset "Every rebuild of the returns data carries E" begin
        X = randn(StableRNG(3), 6, 4) ./ 100
        Ed = randn(StableRNG(4), 6, 1) ./ 100
        rd = ReturnsResult(; nx = ["a", "b", "c", "d"], X = X, nb = ["m"], B = X[:, 1],
                           ne = ["u"], E = Ed)
        @test PO.prior_step_returns(rd, ExcessSource()).E === Ed
        rdv = PO.vcat_observations(PO.port_opt_view(rd, 1:3, :),
                                   PO.port_opt_view(rd, 4:6, :))
        @test rdv.E == Ed
        @test_throws ArgumentError PO.vcat_observations(PO.port_opt_view(rd, 1:3, :),
                                                        ReturnsResult(; nx = rd.nx,
                                                                      X = X[4:6, :],
                                                                      nb = ["m"],
                                                                      B = X[4:6, 1],
                                                                      ne = ["v"],
                                                                      E = Ed[4:6, :]))
        # The fold context of an optimiser keeps E, and gives it back.
        st = PO.partial_fit!(PO.ReturnsBufferState(), PO.port_opt_view(rd, 1:3, :);
                             own_returns = true)
        st = PO.partial_fit!(st, PO.port_opt_view(rd, 4:6, :); own_returns = true)
        @test PO.returns_result(st, st.X).E == Ed
        @test PO.returns_result(copy(st), st.X).ne == ["u"]
        @test PO.port_opt_view(st, [1, 2]).E.n == 6
        @test_throws ArgumentError PO.partial_fit!(st,
                                                   ReturnsResult(; nx = rd.nx,
                                                                 X = X[1:1, :], nb = ["m"],
                                                                 B = X[1:1, 1]);
                                                   own_returns = true)
        # The outer problem of a meta-optimiser carries E over its synthetic assets.
        pr = prior(EmpiricalPrior(), rd)
        cls = [[1, 2], [3, 4]]
        res = [optimise(EqualWeighted(), PO.port_opt_view(rd, cl)) for cl in cls]
        W = [0.5 0.0; 0.5 0.0; 0.0 0.5; 0.0 0.5]
        rdo = PO.predict_outer_returns(nothing, (; pcol = PO.RenormaliseActive()),
                                       PO.ClusterUniverse(cls), rd, pr, nothing, W, res)
        @test rdo.E === Ed
        @test rdo.ne == ["u"]
        # A prediction and its multi-period stack carry E.
        pred = PO.PredictionReturnsResult(; nx = ["p"], X = X[:, 1], ne = ["u"], E = Ed)
        @test pred.E === Ed
        @test_throws DimensionMismatch PO.PredictionReturnsResult(; nx = ["p"], X = X[:, 1],
                                                                  ne = ["u"],
                                                                  E = Ed[1:5, :])
        # A population carries one series per member, and E rides beside each of them.
        popu = PO.PredictionReturnsResult(; nx = ["p"], X = [X[:, 1], X[:, 2]], ne = ["u"],
                                          E = Ed, ts = collect(ts[1:6]))
        @test popu.E === Ed
        @test_throws DimensionMismatch PO.PredictionReturnsResult(; nx = ["p"],
                                                                  X = [X[:, 1], X[1:5, 2]],
                                                                  ne = ["u"], E = Ed)
        @test_throws DimensionMismatch PO.PredictionReturnsResult(; nf = ["f"], F = Ed,
                                                                  ne = ["u"], E = Ed,
                                                                  ts = collect(ts[1:5]))
    end

    @testset "currency_excess_index builds the textbook currency excess return" begin
        rngc = StableRNG(5)
        S = 1 .+ 0.01 .* cumsum(randn(rngc, 10, 2); dims = 1)
        rc = 0.001 .* rand(rngc, 10, 2)
        rb = 0.0005 .* rand(rngc, 10)
        K = cumprod(1 .+ rc; dims = 1)
        Kb = cumprod(1 .+ rb)
        fx = TimeArray(ts, S, ["EUR", "JPY"])
        # The cash indices come in another column order; the helper reads them by name.
        cash = TimeArray(ts, K[:, [2, 1]], ["JPY", "EUR"])
        base = TimeArray(ts, reshape(Kb, :, 1), ["USD"])
        I = currency_excess_index(fx, cash, base)
        @test TimeSeries.colnames(I) == [:EUR, :JPY]
        RS = S[2:end, :] ./ S[1:(end - 1), :] .- 1
        @test simple(values(I)) ≈ (1 .+ RS) .* (1 .+ rc[2:end, :]) ./ (1 .+ rb[2:end]) .- 1
        # With log returns the split of a base-currency excess return is exact.
        RL = 0.01 .* randn(rngc, 9)
        RB = (1 .+ RL) .* (1 .+ RS[:, 1]) .- 1
        @test log.(1 .+ RL) .- log.(1 .+ rc[2:end, 1]) .+ logr(values(I))[:, 1] ≈
              log.(1 .+ RB) .- log.(1 .+ rb[2:end])
        # With simple returns the remainder is the cross term of the asset and a term of the
        # currency alone, as the docstring states it.
        @test RB .- rb[2:end] .- (RL .- rc[2:end, 1]) .- simple(values(I))[:, 1] ≈
              RL .* RS[:, 1] .+
              (rb[2:end] .- rc[2:end, 1]) .* (RS[:, 1] .- rb[2:end]) ./ (1 .+ rb[2:end])
        # It converts as one more level series.
        rd = prices_to_returns(PricesResult(; X = Xp, E = I); ret_method = :log)
        @test rd.E ≈ logr(values(I))
        @test_throws cae currency_excess_index(fx, cash[ts[2:10]], base)
        @test_throws cae currency_excess_index(fx, cash, base[ts[2:10]])
        @test_throws ArgumentError currency_excess_index(fx, cash[:JPY], base)
        @test_throws DimensionMismatch currency_excess_index(fx, cash, cash)
    end

    @testset "currency_excess_index holds a cash index across a gap inside its span" begin
        S = [2.0 1.0; 2.5 1.1; 3.0 1.2; 2.8 1.3; 2.6 1.4]
        K = [1.0 NaN; 1.01 2.0; NaN 2.1; 1.03 NaN; 1.04 2.3]
        Kb = [1.0; NaN; NaN; 1.2; NaN;;]
        t5 = ts[1:5]
        fx = TimeArray(t5, S, ["EUR", "JPY"])
        cash = TimeArray(t5, K, ["EUR", "JPY"])
        base = TimeArray(t5, Kb, ["USD"])
        I = values(currency_excess_index(fx, cash, base))
        # Inside the span of each index a gap holds the last value, and the exchange rate keeps
        # the move of the day.
        Kc = [1.0 NaN; 1.01 2.0; 1.01 2.1; 1.03 2.1; 1.04 2.3]
        Kbc = [1.0, 1.0, 1.0, 1.2, NaN]
        @test isequal(I, S .* Kc ./ Kbc)
        # A gap before the first value or after the last value stays a gap.
        @test isnan(I[1, 2]) && all(isnan, I[5, :])
        # The compounded cash return across a gap is the ratio of the two published values.
        @test prod(Kbc[2:4] ./ Kbc[1:3]) ≈ Kb[4] / Kb[1]
        # A gap of an exchange rate stays a gap.
        fxg = TimeArray(t5, [2.0; NaN; 3.0; 2.8; 2.6;;], ["EUR"])
        Ig = values(currency_excess_index(fxg, cash[:EUR], base))
        @test isnan(Ig[2, 1]) && Ig[3, 1] == 3.0 * 1.01 / 1.0
        # The caller's arrays do not change, also when unify_gaps returns them as they are.
        @test isequal(values(base), Kb) && isequal(values(cash), K)
        # A gap written as `missing` carries the same way.
        basem = TimeArray(t5,
                          Union{Missing, Float64}[1.0; missing; missing; 1.2; missing;;],
                          ["USD"])
        @test isequal(values(currency_excess_index(fx, cash, basem)), I)
        @test size(PortfolioOptimisers.carry_cash_index(zeros(0, 1))) == (0, 1)
    end
end

@testset "A block with no panel joins a block with a mask-only panel (#1882)" begin
    PO59 = PortfolioOptimisers
    pr = price_ingestion(PriceIngestion(), X59)
    batch = prices_to_returns(ptr59, pr)

    # The online conversion decides "panel or nothing" for each block. Rows 22:32 hold no gap,
    # and the row before them is priced, so the middle block holds no panel. The concatenation
    # of the three blocks is the batch conversion, values and masks.
    est = ptr59
    outs = ReturnsResult[]
    for rows in (1:21, 22:32, 33:40)
        est, r = PO59.partial_fit_transform(est, PO59.port_opt_view(pr, rows))
        push!(outs, r)
    end
    @test map(o -> isnothing(o.pnl), outs) == [false, true, false]
    c = reduce(PO59.vcat_observations, outs)
    @test isequal(c.X, batch.X)
    @test Matrix(c.pnl.amsk) == Matrix(batch.pnl.amsk)
    @test Matrix(c.pnl.emsk) == Matrix(batch.pnl.emsk)
    n2 = size(outs[2].X, 1)
    @test isnothing(PO59.vcat_observations(PO59.port_opt_view(outs[2], 1:5, :),
                                           PO59.port_opt_view(outs[2], 6:n2, :)).pnl)

    # The sample buffer reads a block with no masks as the universe of its finiteness, in a
    # fold and in a merge, in both orders.
    g = outs[2]
    m = outs[1]
    kw = (; active_mask = Matrix(m.pnl.amsk), estimation_mask = Matrix(m.pnl.emsk))
    emsk = vcat(trues(size(g.X)), kw.estimation_mask)
    s = partial_fit!(partial_fit!(PO59.SampleBufferState(), g.X), m.X; kw...)
    @test PO59.sample_buffer_kwargs(s).estimation_mask == emsk
    @test PO59.sample_buffer_kwargs(s).active_mask == vcat(trues(size(g.X)), kw.active_mask)
    s = partial_fit!(partial_fit!(PO59.SampleBufferState(), m.X; kw...), g.X)
    @test PO59.sample_buffer_kwargs(s).estimation_mask ==
          vcat(kw.estimation_mask, trues(size(g.X)))
    sg = partial_fit!(PO59.SampleBufferState(), g.X)
    sm = partial_fit!(PO59.SampleBufferState(), m.X; kw...)
    @test PO59.sample_buffer_kwargs(PO59.merge_states(sg, sm)).estimation_mask == emsk
    @test PO59.sample_buffer_kwargs(PO59.merge_states(sm, sg)).estimation_mask ==
          vcat(kw.estimation_mask, trues(size(g.X)))
    # A side that states one mask and not the other is still refused.
    @test_throws ArgumentError partial_fit!(sm, g.X; active_mask = trues(size(g.X)))

    # An online pipeline over the gapped table, whose test blocks mix panel presence, gives
    # the weights of the expanding batch walk-forward.
    hrpo = HierarchicalRiskParity(;
                                  opt = HierarchicalOptimiser(;
                                                              pe = Online(EmpiricalPrior())))
    po = with_logger(NullLogger()) do
        return cross_val_predict(Pipeline(; steps = (ptr59, hrpo)), pr,
                                 OnlineIndexWalkForward(20, 4))
    end
    pb = with_logger(NullLogger()) do
        return cross_val_predict(Pipeline(; steps = (ptr59, HierarchicalRiskParity())), pr,
                                 IndexWalkForward(20, 4; expand_train = true))
    end
    @test [q.res.w for q in po.pred] == [q.res.w for q in pb.pred]

    # A reader of the masks reads the universe of finiteness when the data holds no panel.
    rdg = prices_to_returns(Xg59)
    @test isnothing(rdg.pnl)
    @test PO59.returns_with_universe(rdg).pnl.amsk isa PO59.AllTrueMask
    @test PO59.returns_with_universe(batch) === batch
    @test factor_exposure(ConstantExposure(), rdg) == ones(size(rdg.X))
end
