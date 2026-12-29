#=
The views and the settings of a Black-Litterman or an entropy pooling prior take a schedule,
issue #2862.

A `TimeDependent` in one of these fields resolves at each fold, as one in a field of the
optimiser does. In batch, the oracle is the schedule of whole priors, `TimeDependent([prior_1,
prior_2, …])`, bit for bit. In the online arm it is the batch expanding walk-forward under the
same schedule. The views hold no state, so the step does not read them, and the loop folds each
row once.

The tests compare the moments of each fold and not the weights alone, because a change of `rf`
shifts every mean by one constant, which moves no weight.
=#
@testset "A schedule in a field of a Black-Litterman or an entropy pooling prior" begin
    using Test, PortfolioOptimisers, Clarabel, StableRNGs, LinearAlgebra
    po = PortfolioOptimisers
    T, N, K = 160, 4, 2
    rng = StableRNG(2862)
    F = randn(rng, T, K) ./ 100 .+ 0.0004
    X = F * [1.0 0.6 0.3 -0.2; 0.1 0.4 0.8 1.1] .+ randn(rng, T, N) ./ 150
    nx, nf = ["A", "B", "C", "D"], ["F1", "F2"]
    rd = ReturnsResult(; nx = nx, X = X, nf = nf, F = F)
    lc(v) = LinearConstraintEstimator(; val = v)
    # A group with two members and another group with the other two, under one name.
    universe(g, h) = UniverseSets(; dict = Dict("nx" => nx, "nf" => nf, "g" => g, "h" => h))
    sets = universe(nx[1:2], nf[1:1])
    sets2 = universe(nx[3:4], nf[2:2])
    slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                 check_sol = (; allow_local = true, allow_almost = true),
                 settings = "verbose" => false)
    jopt = JuMPEntropyPooling(; slv = slv)
    bl(; views = lc(["A == 0.002", "B == 0.001"]), sets = sets, kw...) = BlackLittermanPrior(;
                                                                                             views = views,
                                                                                             sets = sets,
                                                                                             kw...)
    bbl(; views = lc(["F1 == 0.002", "F2 == 0.001"]), sets = sets, kw...) = BayesianBlackLittermanPrior(;
                                                                                                        views = views,
                                                                                                        sets = sets,
                                                                                                        kw...)
    # The rate reaches the posterior of these two only with `l`.
    fbl(; views = lc(["F1 == 0.002", "F2 == 0.001"]), sets = sets, kw...) = FactorBlackLittermanPrior(;
                                                                                                      views = views,
                                                                                                      sets = sets,
                                                                                                      l = 2.0,
                                                                                                      kw...)
    abl(; a_views = lc("A == 0.002"), f_views = lc("F1 == 0.001"), sets = sets, kw...) = AugmentedBlackLittermanPrior(;
                                                                                                                      a_views = a_views,
                                                                                                                      f_views = f_views,
                                                                                                                      sets = sets,
                                                                                                                      l = 2.0,
                                                                                                                      kw...)
    ep(; sets = sets, kw...) = EntropyPoolingPrior(; sets = sets, kw...)
    mep(; sets = sets, kw...) = MeucciEntropyPoolingPrior(; sets = sets, kw...)
    vv(v) = ValueatRiskView(; views = lc(v))
    cv(v; kw...) = ConditionalValueatRiskView(; views = lc(v), kw...)
    ev(v) = EntropicValueatRiskView(; views = lc(v))
    rv(v) = RelativisticValueatRiskView(; views = lc(v))
    # One case for each field: a name, a builder of the prior from the value of the field, and
    # two values.
    cases = Any[]
    for (name, mk, g) in
        (("BlackLitterman", bl, "g"), ("Bayesian", bbl, "h"), ("Factor", fbl, "h"))
        a = name == "BlackLitterman" ? "A" : "F1"
        append!(cases,
                [("$name views", v -> mk(; views = v), lc("$a == 0.003"),
                  lc(["$a == -0.001"])),
                 ("$name sets", v -> mk(; views = lc("$g == 0.003"), sets = v), sets,
                  sets2), ("$name views_conf", v -> mk(; views_conf = v), 0.2, [0.9, 0.4]),
                 ("$name rf", v -> mk(; rf = v), 0.0001, 0.0002),
                 ("$name tau", v -> mk(; tau = v), nothing, 0.1)])
    end
    append!(cases,
            [("Augmented a_views", v -> abl(; a_views = v), lc("A == 0.003"),
              lc(["A == 0.001", "C == 0.002"])),
             ("Augmented f_views", v -> abl(; f_views = v), lc("F1 == 0.003"),
              lc("F2 == 0.001")),
             ("Augmented sets", v -> abl(; a_views = lc("g == 0.003"), sets = v), sets,
              sets2), ("Augmented a_views_conf", v -> abl(; a_views_conf = v), 0.2, [0.9]),
             ("Augmented f_views_conf", v -> abl(; f_views_conf = v), 0.2, nothing),
             ("Augmented rf", v -> abl(; rf = v), 0.0001, 0.0002),
             ("Augmented tau", v -> abl(; tau = v), nothing, 0.1)])
    for (name, mk) in (("EntropyPooling", ep), ("Meucci", mep))
        append!(cases,
                [("$name mu_views", v -> mk(; mu_views = v), lc("A == 0.001"),
                  lc("B == 0.0005")),
                 ("$name var_views", v -> mk(; var_views = v), vv("A >= 1.05*prior(A)"),
                  [vv("B >= 1.05*prior(B)")]),
                 ("$name sigma_views", v -> mk(; sigma_views = v), lc("A == 1.1*prior(A)"),
                  lc("A == 0.9*prior(A)")),
                 ("$name sk_views", v -> mk(; sk_views = v), lc("A == 0.1"),
                  lc("A == -0.1")),
                 ("$name kt_views", v -> mk(; kt_views = v), lc("A == 0.9*prior(A)"),
                  nothing),
                 ("$name cov_views", v -> mk(; cov_views = v),
                  lc("(A, B) == 1.1*prior(A, B)"), lc("(A, B) == 0.9*prior(A, B)")),
                 ("$name rho_views", v -> mk(; rho_views = v),
                  lc("(A, B) == 0.95*prior(A, B)"), nothing),
                 ("$name sets", v -> mk(; mu_views = lc("g == 0.001"), sets = v), sets,
                  sets2)])
    end
    append!(cases,
            [("EntropyPooling cvar_views", v -> ep(; cvar_views = v, opt = jopt),
              cv("A == 1.05*prior(A)"), [cv("B == 1.05*prior(B)")]),
             ("EntropyPooling evar_views", v -> ep(; evar_views = v, opt = jopt),
              ev("A >= 1.05*prior(A)"), nothing),
             ("EntropyPooling rlvar_views", v -> ep(; rlvar_views = v, opt = jopt),
              rv("A >= 1.05*prior(A)"), nothing),
             ("Meucci cvar_views", v -> mep(; cvar_views = v), cv("A == 1.05*prior(A)"),
              nothing)])
    # At level one the view is one row on the mean loss, which the dual formulation takes.
    for (name, mk) in (("EntropyPooling", ep), ("Meucci", mep))
        push!(cases,
              ("$name cvar_views at level one", v -> mk(; cvar_views = v),
               cv("A == -0.001"; alpha = 1), [cv("B == -0.0005"; alpha = 1)]))
    end

    host(pe) = InverseVolatility(; pe = pe)
    # A Black-Litterman prior steps its wrapped prior. The others refit from a sample buffer.
    online(pe::BlackLittermanPrior) = pe
    online(pe) = po.Online(pe)
    function fold(pe)
        o = po.update_online_estimator(online(pe))
        return po.needs_factor_returns(pe) ? partial_fit!(o, X, F) : partial_fit!(o, X)
    end
    online_cv = OnlineIndexWalkForward(80, 40)
    batch_cv = IndexWalkForward(80, 40; expand_train = true)
    @test n_splits(online_cv, rd) == n_splits(batch_cv, rd) == 2
    ctx(i) = TimeDependentContext(; i = i, n_folds = 2, rd = rd, train_idx = [1:80, 1:120],
                                  test_idx = [81:120, 121:160])
    folds(res) = [(q.res.w, q.res.pr.mu, q.res.pr.sigma) for q in res.pred]
    close(a, b; tol = 1e-8) = all(all(isapprox(x, y; rtol = tol) for (x, y) in zip(p, q))
                                  for (p, q) in zip(folds(a), folds(b)))
    function refusal(f)
        err = try
            f()
            nothing
        catch e
            e
        end
        @test !isnothing(err)
        return isnothing(err) ? "" : sprint(showerror, err)
    end
    infold(f) = Base.ScopedValues.with(f, po.IN_FOLD => true)

    @testset "In batch, a field schedule is the schedule of the prior: $name" for (name, mk,
                                                                                   a, b) in
                                                                                  cases

        res = cross_val_predict(host(mk(TimeDependent([a, b]))), rd, batch_cv)
        whole = cross_val_predict(host(TimeDependent([mk(a), mk(b)])), rd, batch_cv)
        @test folds(res) == folds(whole)
        # The second entry differs from the first, so the identity is not vacuous.
        flat = cross_val_predict(host(mk(a)), rd, batch_cv)
        @test folds(res)[1] == folds(flat)[1]
        @test folds(res)[2] != folds(flat)[2]
        # A function schedule gives the same run.
        fn = cross_val_predict(host(mk(TimeDependent(c -> c.i == 1 ? a : b))), rd, batch_cv)
        @test folds(fn) == folds(whole)
    end

    @testset "A fit with no fold, and a fit in a fold: $name" for (name, mk, a, b) in cases
        # The `default` of the schedule is the value outside every fold loop.
        sched = mk(TimeDependent([a, b]; default = b))
        r, s = prior(sched, rd), prior(mk(b), rd)
        @test r.mu == s.mu
        @test r.sigma == s.sigma
        @test occursin("reaches its fit inside a fold holding a `TimeDependent`",
                       refusal(() -> infold(() -> prior(sched, rd))))
        # The fit with no data resets the schedule too.
        @test isapprox(prior(fold(sched)).mu, s.mu; rtol = 1e-8)
    end

    @testset "A field with no static default asks for one" begin
        for pe in (bl(; views = TimeDependent([lc("A == 0.002")])),
                   bbl(; views = TimeDependent([lc("F1 == 0.002")])),
                   fbl(; views = TimeDependent([lc("F1 == 0.002")])),
                   abl(; a_views = TimeDependent([lc("A == 0.002")])),
                   abl(; f_views = TimeDependent([lc("F1 == 0.002")])),
                   bl(; sets = TimeDependent([sets])),
                   ep(; mu_views = lc("A == 0.001"), sets = TimeDependent([sets])),
                   mep(; mu_views = lc("A == 0.001"), sets = TimeDependent([sets])))
            @test_throws po.TimeDependentDefaultError prior(pe, rd)
        end
        # The other fields take the static default of the constructor.
        for (sched, plain) in ((bl(; rf = TimeDependent([0.1]), tau = TimeDependent([0.5]),
                                   views_conf = TimeDependent([0.3])), bl()),
                               (bbl(; rf = TimeDependent([0.1])), bbl()),
                               (fbl(; rf = TimeDependent([0.1])), fbl()),
                               (abl(; rf = TimeDependent([0.1])), abl()),
                               (ep(; mu_views = TimeDependent([lc("A == 0.001")])), ep()),
                               (mep(; mu_views = TimeDependent([lc("A == 0.001")])), mep()))
            @test prior(sched, rd).mu == prior(plain, rd).mu
        end
        # The recursive arm of a Black-Litterman prior resets at its own entry.
        sched = bl(; rf = TimeDependent([0.1]; default = 0.001))
        warm = partial_fit!(sched, X)
        @test isa(warm.rf, TimeDependent)
        @test isapprox(prior(warm).mu, prior(bl(; rf = 0.001), rd).mu; rtol = 1e-8)
        @test occursin("`rf`", refusal(() -> infold(() -> prior(warm))))
    end

    @testset "Online, a field schedule is the batch expanding walk-forward" begin
        for (_, mk, a, b) in cases
            td = TimeDependent([a, b])
            res = cross_val_predict(host(online(mk(td))), rd, online_cv)
            @test close(res, cross_val_predict(host(mk(td)), rd, batch_cv); tol = 1e-6)
        end
        # The recursion of the wrapped prior stays exact under new views.
        for (field, a, b) in
            ((:views, lc("A == 0.003"), lc("C == 0.001")), (:views_conf, 0.2, 0.9),
             (:rf, 0.0001, 0.0002), (:tau, nothing, 0.1), (:sets, sets, sets2))
            pe = bl(; (field => TimeDependent([a, b]),)...)
            res = cross_val_predict(host(pe), rd, online_cv)
            @test close(res, cross_val_predict(host(pe), rd, batch_cv))
            # The schedule holds no state, so it is not a Step Schedule, and the prior that
            # stepped still holds it.
            @test !isa(res.opt, po.ScheduledOnlineEstimator)
            @test isa(getfield(res.opt.pe, field), TimeDependent)
        end
        # Beside a Step Schedule, whose entries hold a schedule of their own.
        inner = bl(; views = TimeDependent([lc("A == 0.003"), lc("C == 0.001")]))
        both = host(TimeDependent([EmpiricalPrior(), inner]))
        res = cross_val_predict(both, rd, online_cv)
        @test isa(res.opt, po.ScheduledOnlineEstimator)
        @test close(res, cross_val_predict(both, rd, batch_cv))
        @test folds(cross_val_predict(both, rd, batch_cv))[2] ==
              folds(cross_val_predict(host(bl(; views = lc("C == 0.001"))), rd, batch_cv))[2]
    end

    @testset "Construction checks each entry" begin
        # The views and their confidences change together.
        views = TimeDependent([lc(["A == 0.002", "B == 0.001"]), lc("A == 0.002")])
        conf = TimeDependent([[0.2, 0.4], [0.3]])
        pe = bl(; views = views, views_conf = conf)
        res = cross_val_predict(host(pe), rd, batch_cv)
        @test folds(res)[2] == folds(cross_val_predict(host(bl(; views = lc("A == 0.002"),
                                                               views_conf = [0.3])), rd, batch_cv))[2]
        # One confidence for each view of its own fold.
        @test_throws Exception bl(; views = views, views_conf = [0.2, 0.4])
        @test_throws Exception bl(; views = views,
                                  views_conf = TimeDependent([[0.3], [0.2, 0.4]]))
        for mk in (bl, bbl, fbl, abl)
            @test_throws DomainError mk(; tau = TimeDependent([0.1, -0.1]))
            @test_throws DomainError mk(; tau = TimeDependent([0.1]; default = 0.0))
        end
        @test_throws Exception bl(; views_conf = TimeDependent([0.3, 1.5]))
        @test_throws Exception abl(; f_views_conf = TimeDependent([0.3, 1.5]))
        # A view that names assets needs a universe at each fold.
        @test_throws po.IsNothingError bl(; views = TimeDependent([lc("A == 0.002")]),
                                          sets = nothing)
        @test_throws po.IsNothingError bl(; sets = TimeDependent([sets, nothing]))
        @test isa(bl(;
                     views = TimeDependent([BlackLittermanViews(; P = [1.0 0 0 0],
                                                                Q = [0.01])]),
                     sets = nothing), BlackLittermanPrior)
        for mk in (ep, mep)
            @test_throws po.IsNothingError mk(;
                                              mu_views = TimeDependent([lc("A == 0.001")]),
                                              sets = nothing)
            @test_throws po.IsNothingError mk(; mu_views = lc("A == 0.001"),
                                              sets = TimeDependent([sets, nothing]))
            @test_throws po.IsEmptyError mk(;
                                            var_views = TimeDependent([[vv("A >= 0.01")][1:0]]))
            # A schedule of the universe beside a function schedule of the views.
            @test isa(mk(; mu_views = TimeDependent(c -> lc("A == 0.001")),
                         sets = TimeDependent([sets, sets2])).sets, TimeDependent)
            @test isa(mk(; mu_views = TimeDependent([lc("A == 0.001")]),
                         sets = TimeDependent(c -> sets)).sets, TimeDependent)
        end
        # The dual formulation takes a conditional value at risk view at level one alone, at
        # each fold and outside every fold.
        one_v, tail_v = cv("A == -0.001"; alpha = 1), cv("A == 0.02"; alpha = 0.05)
        for sch in (TimeDependent([tail_v]), TimeDependent([one_v, tail_v]),
                    TimeDependent([[one_v, tail_v]]), TimeDependent([one_v]; default = tail_v),
                    TimeDependent([cv("A == -0.001"; alpha = prevfloat(1.0))]))
            @test_throws ArgumentError ep(; cvar_views = sch)
            # The other formulation, and the recursive route, take each level.
            @test isa(ep(; cvar_views = sch, opt = jopt).cvar_views, TimeDependent)
            @test isa(mep(; cvar_views = sch).cvar_views, TimeDependent)
        end
        for sch in (TimeDependent([one_v, [one_v], nothing]),
                    TimeDependent([one_v]; default = one_v))
            @test isa(ep(; cvar_views = sch).cvar_views, TimeDependent)
        end
        # A function schedule has no entry to check, so the rebuild at its fold refuses it.
        late = ep(; cvar_views = TimeDependent(c -> c.i == 1 ? one_v : tail_v))
        @test po.update_time_dependent_estimator(late, ctx(1)).cvar_views === one_v
        @test_throws ArgumentError po.update_time_dependent_estimator(late, ctx(2))
        # A schedule with a wrong number of entries fails before the first fold.
        bad = host(bl(; tau = TimeDependent([0.1, 0.2, 0.3])))
        @test_throws DimensionMismatch cross_val_predict(bad, rd, batch_cv)
        @test_throws DimensionMismatch cross_val_predict(bad, rd, online_cv)
        # A function schedule in a required field has no value to check before its fold.
        @test isa(bl(; views = TimeDependent(c -> lc("A == 0.002")), tau = 0.1).views,
                  TimeDependent)
    end

    @testset "A view cuts the universe of each entry" begin
        # `cols` cuts the assets, and each universe of the schedule with them.
        sch = TimeDependent([sets, sets2]; default = sets)
        cut = po.port_opt_view(ep(; mu_views = lc("A == 0.001"), sets = sch), [1, 3], X)
        @test [s.dict["nx"] for s in cut.sets.val] == [["A", "C"], ["A", "C"]]
        @test cut.sets.default.dict["nx"] == ["A", "C"]
        # The view goes through an `Online`, bare or in an entry of a schedule, and keeps the
        # cap. Without it the prior fits two assets with the universe of four.
        pe = ep(; mu_views = lc("A == 0.001"))
        o = po.port_opt_view(po.Online(pe; max_history = 90), [1, 3], X)
        @test isa(o, po.Online) && o.max_history == 90
        @test o.est.sets.dict["nx"] == ["A", "C"]
        b = cross_val_predict(host(pe), rd, batch_cv; cols = [1, 3])
        for w in (po.Online(pe), TimeDependent([po.Online(pe), po.Online(pe)]))
            @test close(cross_val_predict(host(w), rd, online_cv; cols = [1, 3]), b)
        end
    end

    @testset "A prior with no schedule pays nothing" begin
        # `po` is a local of the testset, so a call through it boxes its answer.
        reset_bytes(pe) = @allocated PortfolioOptimisers.reset_time_dependent_fit(pe)
        for pe in (bl(), bbl(), fbl(), abl(), ep(; mu_views = lc("A == 0.001")),
                   mep(; mu_views = lc("A == 0.001")))
            @test po.time_dependent_candidate_fields(pe) === ()
            @test po.reset_time_dependent_fit(pe) === pe
            @test infold(() -> po.reset_time_dependent_fit(pe)) === pe
            reset_bytes(pe)
            @test reset_bytes(pe) == 0
        end
    end
end
