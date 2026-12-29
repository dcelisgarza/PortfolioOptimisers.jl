using Test, PortfolioOptimisers, StatsBase, Clarabel, LinearAlgebra, StableRNGs
#=
At `alpha = 1` the CVaR, the EVaR and the RLVaR are all the mean loss, so a view at that level
is one row on the posterior probabilities (#2900). The references of the first testset are
exponential tilts of the prior, computed by a bisection in plain Python.
=#
const PO = PortfolioOptimisers
l1_X = [0.02 -0.01; -0.03 0.02; 0.01 0.03; 0.05 -0.02; -0.01 0.0]
l1_nx = ["A", "B"]
l1_rd = ReturnsResult(; nx = l1_nx, X = l1_X)
l1_sets = UniverseSets(; dict = Dict("nx" => l1_nx, "g" => l1_nx))
l1_slv = [Solver(; name = Symbol(:clarabel, k), solver = Clarabel.Optimizer,
                 check_sol = (; allow_local = true, allow_almost = true),
                 settings = Dict("verbose" => false, "max_step_fraction" => m))
          for (k, m) in enumerate((0.99, 0.95, 0.85))]
l1_opts = (OptimEntropyPooling(), JuMPEntropyPooling(; slv = l1_slv))
l1_lc(val) = LinearConstraintEstimator(; val = val)
l1_fields = ((ConditionalValueatRiskView, :cvar_views),
             (EntropicValueatRiskView, :evar_views),
             (RelativisticValueatRiskView, :rlvar_views))
l1_view(f, val; kw...) = f(; views = l1_lc(val), alpha = 1, kw...)
function l1_ep(f, key, val; sets = l1_sets, opt = OptimEntropyPooling(), alg = nothing,
               kw...)
    return EntropyPoolingPrior(; sets = sets, opt = opt, kw...,
                               NamedTuple{(key,)}((l1_view(f, val; formulation = alg),))...)
end
function l1_meucci(val; kw...)
    return MeucciEntropyPoolingPrior(; sets = l1_sets,
                                     cvar_views = l1_view(ConditionalValueatRiskView, val),
                                     kw...)
end
l1_loss(w, j, X = l1_X) = -dot(w, view(X, :, j)) / sum(w)

@testset "a tail view at level one is the row of the posterior mean loss (#2900)" begin
    hiA = ([0.1086750808, 0.4467929111, 0.1441867099, 0.0465311933, 0.2538141049],
           0.2382847622)
    loA = ([0.2204511247, 0.0974216385, 0.1872323727, 0.3598375262, 0.1350573379],
           0.0973586470)
    rel = ([0.1036959753, 0.3991974241, 0.2407980936, 0.0528504861, 0.2034580209],
           0.1856414298)
    grp = ([0.1718071719, 0.3397703015, 0.0617767560, 0.0868754690, 0.3397703015],
           0.1890039134)
    wtd = ([0.1446493504, 0.3688225912, 0.1518485656, 0.0, 0.3346794928], 0.0040303456)
    wp = pweights([1.0, 2.0, 1.0, 0.0, 2.0])
    # The last field is the mean view that states the same posterior.
    cases = (("A == 0.01", hiA, nothing, "A == -0.01"),
             ("A >= 0.01", hiA, nothing, "A <= -0.01"),
             ("A == -0.02", loA, nothing, "A == 0.02"),
             ("A <= -0.02", loA, nothing, "A >= 0.02"),
             ("-2*A == 0.04", loA, nothing, "A == 0.02"),
             ("A - B == 0.02", rel, nothing, "A - B == -0.02"),
             ("A + B == 0", grp, nothing, "A + B == 0"), ("g == 0", grp, nothing, "g == 0"),
             ("A == 0.01", wtd, wp, "A == -0.01"))
    for (val, (w, kld), w0, mval) in cases, opt in l1_opts
        prs = Any[prior(l1_ep(f, key, val; opt = opt, w = w0), l1_rd)
                  for (f, key) in l1_fields]
        push!(prs, prior(l1_meucci(val; opt = opt, w = w0), l1_rd))
        mu = prior(EntropyPoolingPrior(; sets = l1_sets, opt = opt, w = w0,
                                       mu_views = l1_lc(mval)), l1_rd)
        for pr in prs
            # The two optimisers stop within 2.2e-5 of the exact posterior.
            @test isapprox(pr.w, w; atol = 5e-5)
            @test isapprox(pr.kld, kld; rtol = 1e-4)
            @test isapprox(pr.w, mu.w; atol = 1e-5)
        end
    end
    # A view that the prior meets with slack moves nothing.
    for (f, key) in l1_fields, val in ("A >= -0.02", "A <= 0.02")
        @test prior(l1_ep(f, key, val; opt = l1_opts[2]), l1_rd).kld < 1e-6
    end
end

@testset "a tail view at level one reads no formulation" begin
    pr0 = prior(EmpiricalPrior(), l1_rd)
    w0 = pweights(fill(0.2, 5))
    function rows(v)
        epc = Dict{Symbol, Tuple{PO.MatNum, PO.VecNum}}()
        tvs = Vector{PO.AbstractEntropyPoolingTailView}(undef, 0)
        PO.ep_tail_views!(v, epc, tvs, pr0, l1_sets, w0)
        return epc, tvs
    end
    algs = ((nothing, LinearConditionalValueatRiskView(),
             IntegerConditionalValueatRiskView(), SequentialTailView()),
            (nothing, ConicEntropicValueatRiskView(), GridTailView(), SequentialTailView()),
            (nothing, ConicRelativisticValueatRiskView(), GridTailView(),
             SequentialTailView()))
    for (val, key, s) in (("A - B == 0.01", :eq, 1), ("A - B >= 0.01", :ineq, -1),
                          ("A - B <= 0.01", :ineq, 1))
        loss = l1_X[:, 2] - l1_X[:, 1]
        sc = norm(loss)
        for ((f, _), as) in zip(l1_fields, algs), alg in as
            epc, tvs = rows(l1_view(f, val; formulation = alg))
            @test isempty(tvs)
            @test collect(keys(epc)) == [key]
            @test isapprox(vec(epc[key][1]), s * loss / sc)
            @test isapprox(epc[key][2], [s * 0.01 / sc])
        end
    end
    # A left-hand side that is constant on the support binds nothing. The row of a zero one
    # has no norm to divide by, so it must not reach the constraint set.
    zrd = ReturnsResult(; nx = l1_nx, X = [zeros(5) l1_X[:, 2]])
    crd = ReturnsResult(; nx = l1_nx, X = [fill(0.001, 5) l1_X[:, 2]])
    trd = ReturnsResult(; nx = l1_nx, X = l1_X[:, [2, 2]])
    for (rdc, met, missed) in ((zrd, ("A == 0", "A >= 0", "A <= 0", "A <= 0.01"),
                                ("A == 0.01", "A >= 0.01", "A <= -0.01")),
                               (crd, ("A == -0.001", "A >= -0.001", "A <= 0"), ("A == 0", "A >= 0", "A <= -0.002")),
                               (trd, ("A - B == 0", "A - B >= -0.01"), ("A - B == 0.01", "A - B <= -0.01")))
        pr0 = prior(EmpiricalPrior(), rdc)
        for (f, _) in l1_fields
            for val in met
                epc, tvs = rows(l1_view(f, val))
                @test isempty(epc) && isempty(tvs)
            end
            for val in missed
                @test_throws DomainError rows(l1_view(f, val))
            end
        end
    end
    for pe in
        (l1_ep(ConditionalValueatRiskView, :cvar_views, "A == 0"), l1_meucci("A == 0"))
        pr = prior(pe, zrd)
        @test pr.w == fill(0.2, 5)
        @test iszero(pr.kld)
    end
end

@testset "a prior reference and a target at the edge at level one" begin
    wp = pweights([1.0, 2.0, 1.0, 0.0, 2.0])
    for w0 in (nothing, wp)
        wr = isnothing(w0) ? fill(0.2, 5) : w0
        tgt = l1_loss(wr, 2)
        pr0 = prior(EmpiricalPrior(), l1_rd)
        for key in (:cvar, :evar)
            @test isapprox(PO.get_pr_value(pr0, 2, Val(key), 1, w0), tgt; atol = 1e-14)
        end
        @test isapprox(PO.get_pr_value(pr0, 2, Val(:rlvar), 1, 0.3, w0), tgt; atol = 1e-14)
        pes = Any[l1_ep(f, key, "A == prior(B)"; w = w0) for (f, key) in l1_fields]
        push!(pes, l1_meucci("A == prior(B)"; w = w0))
        for pe in pes
            @test isapprox(l1_loss(prior(pe, l1_rd).w, 1), tgt; atol = 1e-6)
        end
    end
    # The band of the mean loss of A is (-0.05, 0.03), and (-0.02, 0.03) on the support of `wp`.
    for (val, w0) in
        (("A == 0.03", nothing), ("A >= 0.04", nothing), ("A == -0.05", nothing),
         ("A <= -0.05", nothing), ("A == -0.02", wp), ("A <= -0.03", wp))
        for (f, key) in l1_fields
            @test_throws DomainError prior(l1_ep(f, key, val; w = w0), l1_rd)
        end
        @test_throws DomainError prior(l1_meucci(val; w = w0), l1_rd)
    end
end

@testset "a level-one group beside other views" begin
    X = 0.01 .* randn(StableRNG(2900), 60, 2)
    rd = ReturnsResult(; nx = l1_nx, X = X)
    t1 = l1_loss(ones(60), 1, X) + 0.001
    v1 = l1_view(ConditionalValueatRiskView, "A == $t1")
    # Each stage keeps the row, so the fit equals the fit of the mean view.
    for alg in (H0_EntropyPooling(), H1_EntropyPooling(), H2_EntropyPooling()),
        EP in (EntropyPoolingPrior, MeucciEntropyPoolingPrior)

        kw = (; sets = l1_sets, opt = l1_opts[2], stages = alg,
              sigma_views = l1_lc("B == 1.1*prior(B)"), kt_views = l1_lc("B == 3.2"))
        pr = prior(EP(; cvar_views = v1, kw...), rd)
        mu = prior(EP(; mu_views = l1_lc("A == $(-t1)"), kw...), rd)
        @test isapprox(l1_loss(pr.w, 1, X), t1; atol = 1e-6)
        @test isapprox(pr.w, mu.w; atol = 1e-5)
    end
    # A group at 5 % keeps its own route beside a group at level one.
    cvar(w) = ConditionalValueatRisk(; alpha = 0.05, w = w)(X[:, 2])
    t2 = 1.05 * cvar(pweights(ones(60)))
    v2 = ConditionalValueatRiskView(; views = l1_lc("B == $t2"))
    for EP in (EntropyPoolingPrior, MeucciEntropyPoolingPrior), vs in ([v1, v2], [v2, v1])
        pr = prior(EP(; sets = l1_sets, opt = l1_opts[2], cvar_views = vs), rd)
        @test isapprox(l1_loss(pr.w, 1, X), t1; atol = 1e-6)
        @test isapprox(cvar(pr.w), t2; rtol = 1e-4)
    end
    # The row is in the constraint set, so the diagnosis reads it and names its field.
    for EP in (EntropyPoolingPrior, MeucciEntropyPoolingPrior),
        alg in (H0_EntropyPooling(), H1_EntropyPooling())

        pe = EP(; sets = l1_sets, stages = alg, diagnose = l1_slv, cvar_views = v1,
                mu_views = l1_lc("A == $(t1)"))
        @test_throws "`mu_views` and `cvar_views`" prior(pe, rd)
        pe = EP(; sets = l1_sets, stages = alg, diagnose = l1_slv, cvar_views = v1)
        @test isapprox(l1_loss(prior(pe, rd).w, 1, X), t1; atol = 1e-6)
    end
end

@testset "the levels that a view group accepts" begin
    v = l1_lc("A >= 0.01")
    for (f, _) in l1_fields
        @test isone(f(; views = v, alpha = 1).alpha)
        @test isone(f(; views = v, alpha = 1.0).alpha)
        for a in (0, 0.0, -eps(), nextfloat(1.0))
            @test_throws DomainError f(; views = v, alpha = a)
        end
    end
    # A value at risk at either end does not move with the posterior.
    for a in (0, 1)
        @test_throws DomainError ValueatRiskView(; views = v, alpha = a)
    end
    @test_throws DomainError RelativisticValueatRiskView(; views = v, alpha = 1, kappa = 1)
    # A level below one still needs auxiliary variables.
    cv(a) = ConditionalValueatRiskView(; views = v, alpha = a)
    @test isa(EntropyPoolingPrior(; sets = l1_sets, cvar_views = [cv(1), cv(1.0)]),
              EntropyPoolingPrior)
    for vs in (cv(prevfloat(1.0)), [cv(1), cv(0.05)])
        @test_throws ArgumentError EntropyPoolingPrior(; sets = l1_sets, cvar_views = vs)
    end
    # The recursive route refuses a formulation at every level.
    @test_throws ArgumentError prior(MeucciEntropyPoolingPrior(; sets = l1_sets,
                                                               cvar_views = l1_view(ConditionalValueatRiskView,
                                                                                    "A == 0.01";
                                                                                    formulation = LinearConditionalValueatRiskView())),
                                     l1_rd)
end
