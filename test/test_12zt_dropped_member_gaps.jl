#=
The prior of a constrained family does not depend on the member that it drops (#3260).

The factor prior reads every member of the family on the raw axis, and a member with no return at
an observation is a gap alone. The moments then go onto the zero-sum condition of the latest
observation. Before, the factor prior read the axis without the dropped member. Each dropped
member gave other gaps, a holiday of the dropped member gave none, and a history whose ratios move
was written onto the latest condition along the axis of the dropped member.

The panel is the one of `test_12zq`. The market capitalisation moves, so the ratios of the family
move too, except where a test says that it does not.
=#

# A matrix processing step that records the sample it gets, so a test reads what `f_mp` reads.
struct SeenFamilySample <: PortfolioOptimisers.AbstractMatrixProcessingAlgorithm
    X::Base.RefValue{Matrix{Float64}}
end
function PortfolioOptimisers.matrix_processing_algorithm!(alg::SeenFamilySample,
                                                          sigma::AbstractMatrix,
                                                          X::AbstractMatrix; kwargs...)
    alg.X[] = copy(X)
    return sigma
end

@testset "The prior of a family does not depend on its dropped member (#3260)" begin
    PO = PortfolioOptimisers
    T, N = 80, 12
    names = ["Banks", "Energy", "Software"]
    drops = "industry=" .* names
    industry = [names[mod1(i, 3)] for i in 1:N]
    function gap_data(closed; constant::Bool = false, len::Integer = T, late = nothing => 0)
        rng = StableRNG(7)
        m = 0.01 .* randn(rng, len)
        g = 0.01 .* randn(rng, len, 3)
        X = [m[t] + g[t, mod1(i, 3)] for t in 1:len, i in 1:N] .+
            0.003 .* randn(rng, len, N)
        mcap = 1e9 .* exp.(0.5 .* randn(rng, 1, N)) .*
               exp.(cumsum(0.01 .* randn(rng, len, N); dims = 1))
        mcap[:, industry .== "Software"] .*= 3
        for (rows, k) in closed
            X[rows, industry .== k] .= NaN
        end
        if constant
            mcap .= mcap[len:len, :]
        end
        # The assets of the industry `first(late)` list at the row `last(late)`.
        amsk = trues(len, N)
        amsk[1:(last(late) - 1), findall(==(first(late)), industry)] .= false
        X[.!amsk] .= NaN
        pnl = asset_panel([NumericPanelInput(; name = "market_cap", vals = mcap),
                           CategoricalPanelInput(; name = "industry",
                                                 vals = repeat(permutedims(industry), len))];
                          amsk = amsk, emsk = copy(amsk))
        return ReturnsResult(; nx = ["a$i" for i in 1:N], X = X, pnl = pnl)
    end
    factors = ["market" => ConstantExposure(),
               "industry" => OneHotExposure(; field = "industry", family = "industry")]
    est(drop; kw...) = CrossSectionalFactorPrior(; factors = factors,
                                                 families = ["industry" => drop],
                                                 min_assets = 4, kw...)
    rows(rd, r) = PO.port_opt_view(rd, r, :)
    ew = EmpiricalPrior(; me = ExpWeightedExpectedReturns(), ce = ExpWeightedCovariance())
    shrunk = EmpiricalPrior(; me = ExpWeightedExpectedReturns(),
                            ce = PortfolioOptimisersCovariance(;
                                                               ce = ExpWeightedCovariance(),
                                                               mp = MatrixProcessing(;
                                                                                     dn = Denoise())))
    default_pe = est(nothing).pe
    # The holidays of two members. The fitted row of an observation is one less, the lag.
    holidays = [[40, 61] => "Banks", 55 => "Energy"]
    # The raw axis holds the market and the three members in the order of `names`.
    gaps = CartesianIndex.([39, 60, 54], [2, 2, 3])
    same(a, b; rtol = 1e-8) = isapprox(a, b; rtol = rtol, nans = true)
    function same_prior(a, b; kw...)
        return same(a.mu, b.mu; kw...) &&
               same(a.sigma, b.sigma; kw...) &&
               same(a.X, b.X; kw...) &&
               same(a.f_pr.mu, b.f_pr.mu; kw...) &&
               same(a.f_pr.sigma, b.f_pr.sigma; kw...) &&
               same(a.f_pr.X, b.f_pr.X; kw...)
    end

    @testset "The batch fit gives one mask and one prior" begin
        for closed in (holidays, [40 => "Banks"], [40 => "Energy"], [40 => "Software"], []),
            pe in (default_pe, ew, shrunk)

            rd = gap_data(closed)
            ps = [prior(est(d; pe = pe), rd) for d in drops]
            at = [CartesianIndex(t - 1, 1 + findfirst(==(k), names)) for (r, k) in closed
                  for t in r]
            for p in ps
                # The member is a gap alone, and the other members keep their observation.
                @test size(p.rr.csr.uf, 2) == 4
                @test issetequal(findall(p.rr.csr.uf), at)
                @test same_prior(p, ps[1])
                @test all(isfinite, p.mu) && LinearAlgebra.isposdef(p.sigma)
            end
        end
    end

    @testset "Every row of the sample holds the latest condition" begin
        rd = gap_data(holidays)
        for d in drops
            rr = prior(est(d), rd).rr
            s = PO.cross_sectional_prior_sample(est(d), rr)
            c = PO.zero_sum_weights(rr.fcb)[end, :]
            c[1] = 0
            z = replace(s.f, NaN => 0.0)
            # The members with a gap leave the condition of their row.
            @test maximum(abs, z * c) < 1e-15 * maximum(c)
            @test findall(isnan, s.f) == findall(rr.csr.uf)
            # The change moves no fitted return of an asset with a member that is present.
            fr = replace(ifelse.(rr.csr.uf, NaN, rr.fr), NaN => 0.0)
            there(t) = [!rr.csr.uf[t, 1 + findfirst(==(k), names)] for k in industry]
            for t in (1, 39, 54, 60, T - 1)
                i = there(t)
                @test (rr.M * z[t, :])[i] ≈ (rr.M * fr[t, :])[i] rtol = 1e-10
            end
        end
        # A row with no member of the latest condition keeps its returns.
        fcb = FactorFamilyBasis(; fnm = ["a"], fi = [[1, 2, 3]], di = [1],
                                ratios = [2.0 0.0], K = 3)
        cs = PO.LatestCrossSection(fcb, Matrix(1.0 * LinearAlgebra.I, 3, 3), ones(3))
        f = [0.1 0.2 0.3; NaN NaN 0.3]
        z = PO.latest_condition_returns(cs, f, trues(3))
        @test z[1, 1] + 2 * z[1, 2] ≈ 0 atol = 1e-16
        @test isequal(z[2, :], f[2, :])
        @test PO.latest_condition_returns(nothing, f, trues(3)) === f
    end

    @testset "One holiday does not move the regime multiplier" begin
        # The default factor covariance divides by the number of directions of the returns. The
        # raw axis has one direction less than columns, and a gap or a move of the ratios hid
        # it: one holiday of three members moved the covariance by 9 % in the mean.
        for constant in (true, false), d in drops
            full = prior(est(d), gap_data([]; constant = constant, len = 300))
            for k in names
                one = prior(est(d), gap_data([260 => k]; constant = constant, len = 300))
                @test same(one.sigma, full.sigma; rtol = 4e-2)
            end
            # Three columns have the three directions of the four.
            s = PO.cross_sectional_prior_sample(est(d), full.rr)
            S = prior(default_pe, s.f)
            @test same(S.sigma[2:3, 2:3], prior(default_pe, s.f[:, 1:3]).sigma[2:3, 2:3];
                       rtol = 1e-8)
        end
    end

    @testset "A holiday in a model with no constrained family" begin
        # The market is the sum of the industries, so the returns of least norm hold an exact
        # combination, and the regime step counted one direction too many after a gap. The model
        # is the one of the constrained family, so the two state one covariance with no gap. On a
        # holiday the two split the return of that row in another way, which is at most 1.2 %.
        free = CrossSectionalFactorPrior(; factors = factors, min_assets = 4)
        for constant in (true, false)
            rd = gap_data([]; constant = constant, len = 300)
            @test same(prior(free, rd).sigma, prior(est(nothing), rd).sigma; rtol = 1e-10)
            for k in names
                rd = gap_data([260 => k]; constant = constant, len = 300)
                @test same(prior(free, rd).sigma, prior(est(nothing), rd).sigma;
                           rtol = 2e-2)
            end
        end
    end

    @testset "The matrix processing of the factors gives one answer" begin
        for mp in (MatrixProcessing(; dn = Denoise()), MatrixProcessing(; dt = Detone()))
            ps = [prior(est(d; f_mp = mp), gap_data(holidays)) for d in drops]
            @test all(p -> same_prior(p, ps[1]), ps)
        end
    end

    @testset "A horizon gives one prior" begin
        # The condition holds over one period, and the compounded returns do not hold it.
        rd = gap_data(holidays)
        at(h) = EmpiricalPrior(; me = ew.me, ce = ew.ce, horizon = h)
        fit(d, h, hl) = prior(est(d; pe = at(h), horizon_lift = hl, lambda = 1.0), rd)
        one = fit(nothing, nothing, CompoundedHorizonLift())
        rr = one.rr
        # With no horizon, the two lifts are one.
        @test same_prior(fit(nothing, nothing, ScaledHorizonLift()), one; rtol = 0)
        # By hand: with a horizon, `pe` fits the log returns, and a horizon of one states its
        # moments of one period. They go onto the latest condition: the weighted mean of the
        # members leaves each of them and enters the market.
        raw = prior(at(1), PO.cross_sectional_prior_sample(est(nothing), rr).f)
        c = [0; PO.zero_sum_weights(rr.fcb)[end, 2:4]]
        P = LinearAlgebra.I + [1, -1, -1, -1] * transpose(c) / sum(c)
        m, S = P * raw.mu, P * raw.sigma * transpose(P)
        (; M, esigma) = rr
        for h in (21, 252)
            ps = [fit(d, h, CompoundedHorizonLift()) for d in drops]
            qs = [fit(d, h, ScaledHorizonLift()) for d in drops]
            for k in eachindex(drops)
                @test ps[k].horizon == qs[k].horizon == h
                @test same_prior(ps[k], ps[1]) && same_prior(qs[k], qs[1])
            end
            # The exact lift compounds the moments of the assets over one period.
            mu, sigma = PO.compounded_moments(M * m,
                                              M * S * M' + LinearAlgebra.Diagonal(esigma),
                                              h)
            @test ps[1].mu ≈ mu rtol = 1e-10
            @test ps[1].sigma ≈ sigma rtol = 1e-10
            # The scaled lift compounds the moments of the raw factors, and adds the
            # residual variances `h` times.
            fm, fS = PO.compounded_moments(m, S, h)
            @test qs[1].mu ≈ M * fm rtol = 1e-10
            @test qs[1].sigma ≈ M * fS * M' + h * LinearAlgebra.Diagonal(esigma) rtol = 1e-10
            # The published factor moments give those of the assets.
            @test qs[1].sigma ≈
                  M * qs[1].f_pr.sigma * M' + h * LinearAlgebra.Diagonal(esigma) rtol = 1e-10
            @test LinearAlgebra.isposdef(qs[1].sigma)
            # The carry fold and the members with no moment follow the same rule.
            q = partial_fit!(est(nothing; pe = at(h), horizon_lift = ScaledHorizonLift(),
                                 lambda = 1.0), rows(rd, 1:60))
            @test same_prior(prior(partial_fit!(q, rows(rd, 61:T))), qs[1])
            plain = [prior(est(d; pe = EmpiricalPrior(; horizon = h),
                               horizon_lift = ScaledHorizonLift()), rd) for d in drops]
            @test all(p -> same_prior(p, plain[1]), plain)
            @test findall(isfinite, plain[1].mu) == findall(==("Software"), industry)
        end
        # With no market, the mean of the family is no combination of the other factors. The
        # lifts still give one prior, and the published factor moments give its covariance.
        alone(d, hl) = prior(CrossSectionalFactorPrior(; factors = factors[2:2],
                                                       families = ["industry" => d],
                                                       min_assets = 4, pe = at(21),
                                                       horizon_lift = hl, lambda = 1.0), rd)
        for hl in (CompoundedHorizonLift(), ScaledHorizonLift())
            qs = [alone(d, hl) for d in drops]
            @test all(q -> same_prior(q, qs[1]), qs)
        end
        q = alone(nothing, ScaledHorizonLift())
        @test q.sigma ≈
              q.rr.M * q.f_pr.sigma * q.rr.M' + 21 * LinearAlgebra.Diagonal(q.rr.esigma) rtol = 1e-10
    end

    @testset "With no gap and constant ratios, a linear factor prior keeps its moments" begin
        # The reduced axis reads the same returns, so the moments of `pe` over it are those of
        # the prior.
        rd = gap_data([]; constant = true)
        for d in drops, pe in (EmpiricalPrior(), ew)
            p = prior(est(d; pe = pe, lambda = 1.0), rd)
            q = prior(pe, p.rr.csr.f)
            ret = PO.retained_factor_indices(p.rr.fcb)
            @test same(p.f_pr.sigma[ret, ret], q.sigma; rtol = 1e-10)
            @test same(p.f_pr.mu[ret], q.mu; rtol = 1e-10)
        end
    end

    @testset "The projection changes no return of an asset" begin
        # The market is the sum of the members, so the weighted mean of the family moves into
        # it, and the fitted returns of each past observation stay.
        rd = gap_data([])
        for d in drops
            p = prior(est(d), rd)
            rr = p.rr
            cs = PO.LatestCrossSection(rr.fcb, rr.M, rr.bw[end, :])
            fp = PO.family_projection(cs, falses(4))
            f = randn(StableRNG(3), 4)
            @test rr.L * (fp.B * (fp.Q * f)) ≈ rr.M * f rtol = 1e-10
            # The member with the largest weight leaves the processing basis for each choice.
            @test fp.keep == setdiff(1:4,
                                     argmax(abs.(PO.zero_sum_weights(rr.fcb)[end, :] .* [0, 1, 1, 1])))
            # A second projection changes nothing.
            R = PO.family_projection(cs, falses(4))
            z = fp.Q * f
            raw = zeros(4)
            raw[PO.retained_factor_indices(rr.fcb)] = fp.B * z
            c = PO.zero_sum_weights(rr.fcb)[end, :]
            c[1] = 0
            k = setdiff(2:4, PO.retained_factor_indices(rr.fcb))[1]
            raw[k] = -LinearAlgebra.dot(c, raw)
            @test R.Q * raw ≈ z rtol = 1e-10
        end
        # A family whose priced members have no weight keeps them all.
        fcb = FactorFamilyBasis(; fnm = ["a"], fi = [[1, 2, 3]], di = [1],
                                ratios = [0.0 0.0], K = 3)
        cs = PO.LatestCrossSection(fcb, Matrix(1.0 * LinearAlgebra.I, 3, 3), ones(3))
        fp = PO.family_projection(cs, [true, false, false])
        @test fp.keep == [2, 3] && fp.Q == [0 1 0; 0 0 1] && fp.B == [1 0; 0 1]
        # No asset states the exposures of the family, so the mean leaves the model.
        fcb = FactorFamilyBasis(; fnm = ["a"], fi = [[1, 2]], di = [1],
                                ratios = fill(1.0, 1, 1), K = 2)
        cs = PO.LatestCrossSection(fcb, [1.0 0.0; 0.0 1.0], zeros(2))
        @test PO.family_projection(cs, falses(2)).Q == [0.0 1.0]
    end

    @testset "A plain factor prior prices the members with no gap" begin
        rd = gap_data([40 => "Banks"])
        there = industry .!= "Banks"
        ps = [prior(est(d; pe = EmpiricalPrior()), rd) for d in drops]
        for p in ps
            @test isfinite.(p.mu) == there
            @test all(isfinite, p.sigma[there, there]) && all(isnan, p.sigma[.!there, :])
            @test isfinite.(p.f_pr.mu) == Bool[1, 0, 1, 1]
            @test isfinite.(LinearAlgebra.diag(p.f_pr.sigma)) == Bool[1, 0, 1, 1]
            @test same_prior(p, ps[1])
        end
    end

    @testset "A member that lists late takes no moment of another member" begin
        # Banks lists at row 60, inside the warm-up of the default factor prior.
        rd = gap_data([]; late = "Banks" => 60)
        there = industry .!= "Banks"
        ps = [prior(est(d), rd) for d in drops[2:3]]
        for p in ps
            @test isfinite.(LinearAlgebra.diag(p.sigma)) == there
            @test same_prior(p, ps[1])
        end
    end

    @testset "A member with a variance and no mean has assets at lambda = 0 alone" begin
        un = PO.UnpricedMembers(Bool[0, 1, 1], Bool[0, 0, 1])
        M = [1.0 0 0; 1 1 0; 1 0 1]
        L = M[:, 1:2]
        @test PO.unpriced_loadings(nothing, true, L, M) === L
        @test isfinite.(PO.unpriced_loadings(un, true, L, M)) == Bool[1 1; 0 0; 0 0]
        @test isfinite.(PO.unpriced_loadings(un, false, L, M)) == Bool[1 1; 1 1; 0 0]
        ex(wmu) = PO.unpriced_moments(un, wmu, PO.RawAxisMoments(zeros(3), zeros(3, 3)))
        @test isfinite.(ex(true).mu) == Bool[1, 0, 0]
        @test isfinite.(ex(false).mu) == Bool[1, 1, 0]
        @test isfinite.(ex(true).sigma) == Bool[1 1 0; 1 1 0; 0 0 0]
        # A factor prior that states a variance for each factor and no mean for Banks.
        fcb = FactorFamilyBasis(; fnm = ["a"], fi = [[2, 3, 4]], di = [1],
                                ratios = [0.5 0.5], K = 4)
        Me = [1.0 1 0 0; 1 0 1 0; 1 0 0 1; 1 1 0 0]
        cs = PO.LatestCrossSection(fcb, Me, ones(4))
        f = randn(StableRNG(1), 20, 4)
        s = PO.FactorPriorSample(f, trues(4), nothing, cs)
        fm = PO.FactorPriorMoments(; X = f, mu = [0.1, NaN, 0.2, 0.3], sigma = cov(f),
                                   un = nothing, w = nothing, ens = nothing,
                                   eoc = (nothing, nothing), kld = nothing, ow = nothing,
                                   pc = nothing, horizon = nothing,
                                   one_period_sigma = nothing)
        am = PO.factor_axis_moments(cs, MatrixProcessing(), s, fm, 20)
        @test am.un.mu == Bool[0, 1, 0, 0] && !any(am.un.sigma)
        @test all(isfinite, am.mu) && all(isfinite, am.sigma)
    end

    @testset "A member that no observation sees takes no moment of another member" begin
        # The member carries the condition of the others when the family drops it, so a design
        # with a zero column for the carrier gave the carrier a variance of zero.
        for k in names, pe in (EmpiricalPrior(), default_pe)
            rd = gap_data([2:T => k])
            there = industry .!= k
            ps = [prior(est(d; pe = pe), rd) for d in drops]
            j = 1 + findfirst(==(k), names)
            for p in ps
                @test all(isfinite, p.mu) && all(isfinite, p.sigma[there, there])
                @test same_prior(p, ps[1])
                v = LinearAlgebra.diag(p.f_pr.sigma)
                @test minimum(v[setdiff(1:4, j)]) > 1e-8 && abs(v[j]) < 1e-18
            end
        end
    end

    @testset "A suspended member keeps its variance" begin
        # Software, the largest member, has no return over the last 60 of 200 observations.
        rd = gap_data([141:200 => "Software"]; len = 200)
        # Its variance stays the one of its last observation, in the fit that ends there.
        before = prior(est(nothing), rows(rd, 1:140))
        i = findfirst(==("Software"), industry)
        vol(p) = sqrt(p.sigma[i, i])
        for d in drops
            p = prior(est(d), rd)
            @test isapprox(vol(p), vol(before); rtol = 0.05)
            # The stated zeros are observations under `UnmaskedUnfittedReturn()`.
            q = prior(est(d; ufmask = UnmaskedUnfittedReturn()), rd)
            @test vol(q) < 0.8 * vol(p)
        end
    end

    @testset "A view names the dropped member" begin
        rd = gap_data([])
        # The factor prior holds the four factors, so a view on the third one names Energy for
        # each choice.
        sets = UniverseSets(; dict = Dict("nx" => string.(1:4)))
        vw = LinearConstraintEstimator(; val = ["3 == 0.001"])
        pe = EntropyPoolingPrior(; pe = ew, sets = sets, mu_views = vw)
        ps = [prior(est(d; pe = pe), rd) for d in drops]
        @test all(p -> same_prior(p, ps[1]; rtol = 1e-5), ps)
    end

    @testset "The carry fold equals the batch fit" begin
        # Banks has no return before observation 61, and its market capitalisation is there. So
        # the fold sees it first at a step, and the default factor prior reads it from there.
        for (rd, steps) in
            ((gap_data([2:60 => "Banks"]; len = 120), (1:50, 51:60, 61:105, 106:120)),
             (gap_data(holidays), (1:30, 31:39, 40:40, 41:60, 61:61, 62:T))),
            pe in (default_pe, ew)

            for d in [drops; nothing]
                q = est(d; pe = pe)
                for r in steps
                    q = partial_fit!(q, rows(rd, r))
                    if last(r) >= 50
                        o, p = prior(q), prior(est(d; pe = pe), rows(rd, 1:last(r)))
                        @test o.rr.csr.uf == p.rr.csr.uf
                        @test same_prior(o, p)
                    end
                end
            end
        end
    end

    @testset "The carry fold keeps the bias factors of the regime step" begin
        memory(pe) = pe.ce.memory
        bias(pe) = last(@atomic memory(pe).record)
        sets = UniverseSets(; dict = Dict("nx" => string.(1:4)))
        vw = LinearConstraintEstimator(; val = ["3 == 0.001"])
        nested = EntropyPoolingPrior(; pe = default_pe, sets = sets, mu_views = vw)
        rd = gap_data(holidays)
        for (pe, inner) in ((default_pe, identity), (nested, x -> x.pe))
            q = partial_fit!(est(nothing; pe = pe), rows(rd, 1:60))
            @test isnothing((@atomic memory(inner(q.cache.pe)).record))
            o = prior(q)
            nodes = bias(inner(q.cache.pe)).nodes
            @test !isempty(nodes)
            q2 = partial_fit(q, rows(rd, 61:61))
            @test memory(inner(q2.cache.pe)) !== memory(inner(q.cache.pe))
            q = partial_fit!(q, rows(rd, 61:61))
            p = prior(q)
            # The next answer reads the nodes of the answer before it, and equals the batch fit.
            held = bias(inner(q.cache.pe)).nodes
            @test keys(held) == keys(nodes)
            @test all(k -> held[k].ratio == nodes[k].ratio, keys(nodes))
            b = prior(est(nothing; pe = pe), rows(rd, 1:61))
            @test p.sigma == b.sigma && p.mu == b.mu && prior(q2).sigma == b.sigma
            # The estimator of the caller holds no memory.
            @test isnothing(memory(inner(pe)))
        end
        # A prior with no bias factor comes back as it is, and so does a schedule.
        @test PO.with_fit_memory(ew) === ew
        td = TimeDependent([default_pe])
        @test PO.with_fit_memory(td) === td
        v = [ew, ew]
        @test PO.with_fit_memory(v) === v
        @test !isnothing(memory(PO.with_fit_memory([ew, default_pe])[2]))
        # A memory answers for the parameters that made it alone, and for one element type.
        ce = PO.with_fit_memory(default_pe).ce
        @test PO.with_fit_memory(ce) === ce
        X = randn(StableRNG(3), 150, 3)
        bare = PO.rebuild_struct(ce, (; memory = nothing))
        @test cov(ce, X) == cov(bare, X) == cov(ce, X)
        slow = PO.rebuild_struct(ce, (; decay = 0.99))
        @test slow.memory === ce.memory
        @test cov(slow, X) == cov(PO.rebuild_struct(slow, (; memory = nothing)), X)
        @test cov(ce, Float32.(X)) == cov(bare, Float32.(X))
        for target in (DiagonalTarget(), PortfolioTarget()), cd in (nothing, 0.97)
            c = RegimeAdjustedExpWeightedCovariance(; regime_target = target,
                                                    cor_decay = cd)
            k = PO.with_fit_memory(c)
            # The first fit makes the tables at their shortest length, and the third one reads
            # them for a shorter sample than the second.
            for r in (1:80, 1:150, 1:90)
                @test cov(k, X[r, :]) == cov(c, X[r, :])
            end
        end
        ve = PO.with_fit_memory(RegimeAdjustedExpWeightedVariance())
        @test var(ve, X) == var(ve, X) == var(RegimeAdjustedExpWeightedVariance(), X)
        @test !isempty(last(@atomic ve.memory.record))
        off = RegimeAdjustedExpWeightedCovariance(; debias = nothing)
        @test PO.with_fit_memory(off) === off
    end

    @testset "The refit and the matrix processing read the mask" begin
        rd = gap_data(holidays)
        seen = SeenFamilySample(Ref(zeros(0, 0)))
        out = map(drops) do d
            pe = est(d; f_mp = MatrixProcessing(; custom = seen))
            p = prior(pe, rd; cache_reg = true)
            g = copy(seen.X[])
            # The processing basis holds the market, Banks and Energy, and drops Software.
            @test findall(isnan, g) == sort(gaps)
            q = pe
            for r in (1:39, 40:40, 41:T)
                q = partial_fit!(q, rows(rd, r))
            end
            prior(q)
            @test same(seen.X[], g)
            # The refit under new scenario weights, from the cache of a fit and with no cache.
            w = StatsBase.pweights(collect(1.0:size(p.X, 1)))
            ss = map((p, nothing)) do pr
                s = PO.scenario_prior(pe, w, pr, rd.X, rd.F, rd.pnl)
                @test same(seen.X[], g)
                s
            end
            @test same_prior(ss[1], ss[2])
            (; g, s = ss[1])
        end
        @test all(o -> same(o.g, out[1].g) && same_prior(o.s, out[1].s), out)
    end
end
