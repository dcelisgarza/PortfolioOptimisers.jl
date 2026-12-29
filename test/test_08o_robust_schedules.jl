#=
The per-fold schedules of the robust covariance estimators (#2644). Each configuration field of
`MinimumCovarianceDeterminant`, `TylerCovariance`, `SCovariance`, `MMCovariance`, `RobustExpectedReturns` and of
the rules that they hold takes a `TimeDependent`. The schedule sits below the fields of the
optimiser, in the prior, so the fold loop reaches it through the nested walk of
`nested_schedule_fields`. The tests resolve each scheduled field at two folds through an
optimiser, set it outside every fold loop, run a walk forward end to end, check the rules of
construction on each entry, and pin that an estimator with no schedule pays nothing. The walk
enters a vector of estimators, of one concrete type from the types and of several types at run
time, and a fit inside a fold refuses a schedule that no walk reaches (#2668).
=#
using Test, PortfolioOptimisers, LinearAlgebra, StableRNGs, Random, Statistics, StatsBase,
      Clarabel

const RSP = PortfolioOptimisers
const RSFit = PortfolioOptimisers.StatsAPI.fit

function rs_sample(n, p)
    rng = StableRNG(2644)
    A = randn(rng, p, p)
    X = Matrix((cholesky(A * A' + I).L * randn(rng, p, n))') ./ 100
    X[1:5, :] .+= 0.2
    return X
end
const RS_X = rs_sample(200, 4)
const RS_RD = ReturnsResult(; nx = ["a", "b", "c", "d"], X = RS_X)
function rs_ctx(i)
    return TimeDependentContext(; i = i, n_folds = 2, rd = RS_RD,
                                train_idx = [1:100, 1:150], test_idx = [101:150, 151:200])
end
# The optimiser reaches a robust covariance estimator through the prior and its covariance
# estimator, and a `RobustExpectedReturns` through the expected returns of the prior.
function rs_host(ce::RSP.AbstractRobustCovarianceEstimator)
    return InverseVolatility(;
                             pe = EmpiricalPrior(;
                                                 ce = PortfolioOptimisersCovariance(;
                                                                                    ce = ce)))
end
rs_host(me::RobustExpectedReturns) = InverseVolatility(; pe = EmpiricalPrior(; me = me))
rs_leaf(opt, ::RSP.AbstractRobustCovarianceEstimator) = opt.pe.ce.ce
rs_leaf(opt, ::RobustExpectedReturns) = opt.pe.me
# A function, so that `@allocated` measures the call and not a global of the test scope.
rs_reset_bytes(ce) = @allocated RSP.reset_time_dependent_fields(ce)
rs_fit_bytes(ce) = @allocated RSP.reset_time_dependent_fit(ce)

# One case per scheduled field: a name, a builder of the outer estimator from the value of the
# field, and the values of the two folds.
const RS_TGT = Matrix(Diagonal(fill(2.0e-4, 4)))
const RS_CASES = [("MCD me", v -> MinimumCovarianceDeterminant(; me = v), nothing,
                   SimpleExpectedReturns()),
                  ("MCD alg", v -> MinimumCovarianceDeterminant(; alg = v), DetMCD(),
                   FastMCD(; seed = 1)),
                  ("MCD exact_fit", v -> MinimumCovarianceDeterminant(; exact_fit = v),
                   DropExactFit(), nothing),
                  ("MCD max_iters", v -> MinimumCovarianceDeterminant(; max_iters = v), 200,
                   50),
                  ("MCD alpha", v -> MinimumCovarianceDeterminant(; alpha = v), 0.5, 0.75),
                  ("MCD shr", v -> MinimumCovarianceDeterminant(; shr = v, ssc = nothing),
                   nothing, MinimumCovarianceDeterminantShrinkage()),
                  ("MCD ssc", v -> MinimumCovarianceDeterminant(; ssc = v),
                   MinimumCovarianceDeterminantSmallSampleCorrection(), nothing),
                  ("MCD rw", v -> MinimumCovarianceDeterminant(; rw = v),
                   MinimumCovarianceDeterminantReweighting(), BisquareReweighting()),
                  ("MCD q", v -> MinimumCovarianceDeterminant(; q = v), 0.975, 0.9),
                  ("FastMCD n_starts",
                   v -> MinimumCovarianceDeterminant(;
                                                     alg = FastMCD(; n_starts = v,
                                                                   seed = 1)), 500, 100),
                  ("FastMCD n_csteps",
                   v -> MinimumCovarianceDeterminant(;
                                                     alg = FastMCD(; n_csteps = v,
                                                                   seed = 1)), 2, 3),
                  ("FastMCD n_best",
                   v -> MinimumCovarianceDeterminant(;
                                                     alg = FastMCD(; n_best = v, seed = 1)),
                   10, 5),
                  ("MinimumCovarianceDeterminantReweighting q",
                   v -> MinimumCovarianceDeterminant(;
                                                     rw = MinimumCovarianceDeterminantReweighting(;
                                                                                                  q = v)),
                   0.975, 0.95),
                  ("MinimumCovarianceDeterminantShrinkage target",
                   v -> MinimumCovarianceDeterminant(;
                                                     shr = MinimumCovarianceDeterminantShrinkage(;
                                                                                                 target = v),
                                                     ssc = nothing), DiagonalTarget(),
                   RS_TGT),
                  ("MinimumCovarianceDeterminantShrinkage intensity",
                   v -> MinimumCovarianceDeterminant(;
                                                     shr = MinimumCovarianceDeterminantShrinkage(;
                                                                                                 intensity = v),
                                                     ssc = nothing),
                   ConditionNumberIntensity(), 0.2),
                  ("ConditionNumberIntensity max_cond",
                   v -> MinimumCovarianceDeterminant(;
                                                     shr = MinimumCovarianceDeterminantShrinkage(;
                                                                                                 intensity = ConditionNumberIntensity(;
                                                                                                                                      max_cond = v)),
                                                     ssc = nothing), 50, 20),
                  ("ConditionNumberIntensity joint_fit",
                   v -> MinimumCovarianceDeterminant(;
                                                     shr = MinimumCovarianceDeterminantShrinkage(;
                                                                                                 intensity = ConditionNumberIntensity(;
                                                                                                                                      joint_fit = v)),
                                                     ssc = nothing), ClimbJointFit(),
                   nothing),
                  ("Tyler me", v -> TylerCovariance(; me = v), nothing,
                   MedianExpectedReturns()),
                  ("Tyler ve", v -> TylerCovariance(; ve = v), nothing, SimpleVariance()),
                  ("Tyler shr", v -> TylerCovariance(; shr = v), nothing, TylerShrinkage()),
                  ("Tyler share_test", v -> TylerCovariance(; share_test = v), nothing,
                   SubspaceShareTest()),
                  ("Tyler max_iters", v -> TylerCovariance(; max_iters = v), 1000, 500),
                  ("Tyler q", v -> TylerCovariance(; q = v), 0.975, 0.9),
                  ("TylerShrinkage form",
                   v -> TylerCovariance(; shr = TylerShrinkage(; form = v)),
                   TraceNormalisedShrinkage(), PenalisedShrinkage()),
                  ("TylerShrinkage target",
                   v -> TylerCovariance(; shr = TylerShrinkage(; target = v)),
                   DiagonalTarget(), RS_TGT),
                  ("TylerShrinkage intensity",
                   v -> TylerCovariance(; shr = TylerShrinkage(; intensity = v)),
                   OracleIntensity(), 0.3),
                  ("OracleIntensity fixed_fit",
                   v -> TylerCovariance(;
                                        shr = TylerShrinkage(;
                                                             intensity = OracleIntensity(;
                                                                                         fixed_fit = v))),
                   nothing, TakePilotIntensity()),
                  ("TylerShrinkage n_steps",
                   v -> TylerCovariance(; shr = TylerShrinkage(; n_steps = v)), 10, 6),
                  ("S me", v -> SCovariance(; me = v), nothing, MedianExpectedReturns()),
                  ("S rho", v -> SCovariance(; rho = v), BisquareRho(), RockeRho()),
                  ("S bdp", v -> SCovariance(; bdp = v), 0.5, 0.25),
                  ("S alg", v -> SCovariance(; alg = v), DetS(), FastS(; seed = 1)),
                  ("S degenerate", v -> SCovariance(; degenerate = v),
                   DropDegenerateStart(), nothing),
                  ("S max_iters", v -> SCovariance(; max_iters = v), 1000, 500),
                  ("S max_scale_iters", v -> SCovariance(; max_scale_iters = v), 1000, 500),
                  ("S q", v -> SCovariance(; q = v), 0.975, 0.9),
                  ("FastS n_starts",
                   v -> SCovariance(; alg = FastS(; n_starts = v, seed = 1)), 20, 10),
                  ("FastS n_refine",
                   v -> SCovariance(; alg = FastS(; n_refine = v, seed = 1)), 2, 3),
                  ("FastS n_best", v -> SCovariance(; alg = FastS(; n_best = v, seed = 1)),
                   5, 3),
                  ("RobustStartS ce", v -> SCovariance(; alg = RobustStartS(; ce = v)),
                   MinimumCovarianceDeterminant(), TylerCovariance()),
                  ("BisquareRho rhs", v -> SCovariance(; rho = BisquareRho(; rhs = v)),
                   FiniteSampleRightSide(), AsymptoticRightSide()),
                  ("RockeRho arp", v -> SCovariance(; rho = RockeRho(; arp = v)), 0.1,
                   0.05),
                  ("MM s", v -> MMCovariance(; s = v), SCovariance(),
                   SCovariance(; bdp = 0.25)),
                  ("MM rw", v -> MMCovariance(; rw = v), BisquareReweighting(),
                   BisquareReweighting(; eff = 0.9)),
                  ("MM q", v -> MMCovariance(; q = v), 0.975, 0.9),
                  ("BisquareReweighting eff",
                   v -> MMCovariance(; rw = BisquareReweighting(; eff = v)), 0.95, 0.9),
                  ("BisquareReweighting target",
                   v -> MMCovariance(; rw = BisquareReweighting(; target = v)),
                   ShapeEfficiency(), LocationEfficiency()),
                  ("BisquareReweighting max_iters",
                   v -> MMCovariance(; rw = BisquareReweighting(; max_iters = v)), 1000,
                   500),
                  ("RobustExpectedReturns ce", v -> RobustExpectedReturns(; ce = v),
                   MinimumCovarianceDeterminant(), TylerCovariance())]

@testset "Robust covariance schedules" begin
    @testset "Each field resolves at its fold through the optimiser: $name" for (name, mk,
                                                                                 a, b) in
                                                                                RS_CASES

        ce = mk(TimeDependent([a, b]))
        opt = rs_host(ce)
        @test RSP.time_dependent_fields(opt) == (:pe,)
        o1 = RSP.update_time_dependent_estimator(opt, rs_ctx(1))
        o2 = RSP.update_time_dependent_estimator(opt, rs_ctx(2))
        @test isequal(rs_leaf(o1, ce), mk(a))
        @test isequal(rs_leaf(o2, ce), mk(b))
        @test isempty(RSP.time_dependent_fields(o2))
        # Outside every fold loop, the field takes the `default` of its schedule.
        opt_d = rs_host(mk(TimeDependent([a, b]; default = b)))
        @test isequal(rs_leaf(RSP.reset_time_dependent_estimator(opt_d), ce), mk(b))
        @test isequal(RSP.reset_time_dependent_fields(mk(TimeDependent([a, b]; default = b))),
                      mk(b))
    end
    @testset "A fit with no fold reads the static default" begin
        X = RS_X
        for (sched, plain) in
            ((MinimumCovarianceDeterminant(; alpha = TimeDependent([0.75, 0.6])),
              MinimumCovarianceDeterminant()),
             (TylerCovariance(; q = TimeDependent([0.9])), TylerCovariance()),
             (TylerCovariance(; max_iters = TimeDependent([1]),
                              shr = TylerShrinkage(; form = PenalisedShrinkage(),
                                                   intensity = SphericityIntensity(),
                                                   n_steps = TimeDependent([1]))),
              TylerCovariance(;
                              shr = TylerShrinkage(; form = PenalisedShrinkage(),
                                                   intensity = SphericityIntensity()))),
             (SCovariance(; bdp = TimeDependent([0.25])), SCovariance()),
             (MinimumCovarianceDeterminant(; max_iters = TimeDependent([1])),
              MinimumCovarianceDeterminant()),
             (MMCovariance(; s = SCovariance(; max_iters = TimeDependent([1])),
                           rw = BisquareReweighting(; max_iters = TimeDependent([1]))),
              MMCovariance()),
             (MMCovariance(; rw = TimeDependent([BisquareReweighting(; eff = 0.9)])),
              MMCovariance()))
            r1 = RSFit(sched, X)
            r0 = RSFit(plain, X)
            @test r1.sigma == r0.sigma
            @test r1.mu == r0.mu
            @test cov(sched, X) == cov(plain, X)
        end
        # The `default` of a schedule wins over the static default.
        @test RSFit(MinimumCovarianceDeterminant(;
                                                 alpha = TimeDependent([0.5];
                                                                       default = 0.75)),
                    X).sigma == RSFit(MinimumCovarianceDeterminant(; alpha = 0.75), X).sigma
        # The default of a required field comes from another field.
        mm = MMCovariance(;
                          s = TimeDependent([SCovariance(; q = 0.9)];
                                            default = SCovariance(; q = 0.95)))
        @test mm.q == 0.95
        @test RSP.time_dependent_field_defaults(mm).q == 0.95
        @test RSP.time_dependent_field_defaults(MMCovariance(;
                                                             s = TimeDependent([SCovariance()]),
                                                             q = TimeDependent([0.9]))).q ==
              0.975
        @test RSP.reset_time_dependent_fields(MMCovariance(; q = TimeDependent([0.9]))).q ==
              0.975
        mcd = MinimumCovarianceDeterminant(;
                                           shr = TimeDependent([MinimumCovarianceDeterminantShrinkage()]),
                                           ssc = nothing)
        @test RSP.time_dependent_field_defaults(mcd).ssc isa
              MinimumCovarianceDeterminantSmallSampleCorrection
        mcd = MinimumCovarianceDeterminant(;
                                           shr = TimeDependent([nothing];
                                                               default = MinimumCovarianceDeterminantShrinkage()),
                                           ssc = TimeDependent([MinimumCovarianceDeterminantSmallSampleCorrection()]))
        @test isnothing(RSP.time_dependent_field_defaults(mcd).ssc)
        @test isnothing(RSP.reset_time_dependent_fields(mcd).ssc)
        # The mean of the adapter and the count of its observations read the default too.
        rer = RobustExpectedReturns(; ce = TimeDependent([TylerCovariance()]))
        @test mean(rer, X) == mean(RobustExpectedReturns(), X)
        @test RSP.effective_observation_count(rer, X) ==
              RSP.effective_observation_count(RobustExpectedReturns(), X)
        # A weighted centre is worth fewer observations than the sample.
        sw = SimpleExpectedReturns(; w = Weights(collect(range(0.1, 1.0; length = 200))))
        rer = RobustExpectedReturns(;
                                    ce = MinimumCovarianceDeterminant(;
                                                                      me = TimeDependent([nothing];
                                                                                         default = sw)))
        n_w = RSP.effective_observation_count(sw, X)
        @test n_w < size(X, 1)
        @test RSP.effective_observation_count(rer, X) == n_w
    end
    @testset "Walk forward end to end" begin
        cv = IndexWalkForward(100, 50)
        @test n_splits(cv, RS_RD) == 2
        sched = rs_host(MinimumCovarianceDeterminant(; alpha = TimeDependent([0.5, 0.9])))
        p = cross_val_predict(sched, RS_RD, cv)
        p1 = cross_val_predict(rs_host(MinimumCovarianceDeterminant(; alpha = 0.5)), RS_RD,
                               cv)
        p2 = cross_val_predict(rs_host(MinimumCovarianceDeterminant(; alpha = 0.9)), RS_RD,
                               cv)
        @test p.pred[1].res.w == p1.pred[1].res.w
        @test p.pred[2].res.w == p2.pred[2].res.w
        @test p.pred[2].res.w != p1.pred[2].res.w
        # A schedule of the wrong length fails before any fold runs.
        bad = rs_host(MinimumCovarianceDeterminant(;
                                                   alpha = TimeDependent([0.5, 0.6, 0.7])))
        @test_throws DimensionMismatch cross_val_predict(bad, RS_RD, cv)
        # An entry of a schedule is sized too, as the swap resolves it at the same fold.
        bad = rs_host(MinimumCovarianceDeterminant(;
                                                   alg = TimeDependent([FastMCD(;
                                                                                n_starts = TimeDependent([10,
                                                                                                          20,
                                                                                                          30]),
                                                                                seed = 1),
                                                                        DetMCD()])))
        @test_throws DimensionMismatch cross_val_predict(bad, RS_RD, cv)
        # A schedule in an entry of a schedule resolves at the same fold.
        nested = rs_host(MinimumCovarianceDeterminant(;
                                                      alg = TimeDependent([FastMCD(;
                                                                                   n_starts = TimeDependent([10,
                                                                                                             20]),
                                                                                   seed = 1),
                                                                           DetMCD()])))
        o1 = RSP.update_time_dependent_estimator(nested, rs_ctx(1))
        @test o1.pe.ce.ce.alg.n_starts == 10
        @test isempty(RSP.time_dependent_fields(o1))
        # Outside every fold loop, a `default` that holds a schedule takes its own default.
        nd = MinimumCovarianceDeterminant(;
                                          alg = TimeDependent([DetMCD()];
                                                              default = FastMCD(;
                                                                                n_starts = TimeDependent([10];
                                                                                                         default = 20),
                                                                                seed = 1)))
        @test RSP.reset_time_dependent_fields(nd).alg.n_starts == 20
        @test RSP.reset_time_dependent_estimator(rs_host(nd)).pe.ce.ce.alg.n_starts == 20
        # A schedule below the optimiser that reads the weights of the previous fold makes the
        # loop run in sequence, and fold 2 reads the weights of fold 1.
        pwf = TimeDependent(PreviousWeightsFunction(ctx -> isnothing(ctx.w_prev) ? 0.5 : 0.9))
        seq = rs_host(MinimumCovarianceDeterminant(; alpha = pwf))
        @test RSP.needs_previous_weights(seq)
        @test RSP.schedule_reads_previous_weights(seq.pe)
        @test !RSP.needs_previous_weights(rs_host(MinimumCovarianceDeterminant()))
        @test !RSP.schedule_reads_previous_weights(EmpiricalPrior())
        ps = cross_val_predict(seq, RS_RD, cv)
        @test ps.pred[1].res.w == p1.pred[1].res.w
        @test ps.pred[2].res.w == p2.pred[2].res.w
        # A JuMP optimiser walks into its prior and keeps its constraint block apart.
        slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                     check_sol = (; allow_local = true, allow_almost = true),
                     settings = "verbose" => false)
        mr = MeanRisk(;
                      opt = JuMPOptimiser(; slv = slv,
                                          pe = EmpiricalPrior(;
                                                              ce = PortfolioOptimisersCovariance(;
                                                                                                 ce = MinimumCovarianceDeterminant(;
                                                                                                                                   alpha = TimeDependent([0.5,
                                                                                                                                                          0.9])))),
                                          wb = TimeDependent([WeightBounds(),
                                                              WeightBounds(; ub = 0.5)])))
        @test Set(RSP.time_dependent_fields(mr.opt)) == Set((:pe, :wb))
        m2 = RSP.update_time_dependent_estimator(mr, rs_ctx(2))
        @test m2.opt.pe.ce.ce.alpha == 0.9
        @test m2.opt.wb.ub == 0.5
        mrp = MeanRisk(;
                       opt = JuMPOptimiser(; slv = slv,
                                           pe = EmpiricalPrior(;
                                                               ce = PortfolioOptimisersCovariance(;
                                                                                                  ce = MinimumCovarianceDeterminant(;
                                                                                                                                    alpha = pwf)))))
        @test RSP.needs_previous_weights(mrp)
    end
    @testset "A fold loop rooted at an estimator resolves its schedules" begin
        cv = IndexWalkForward(100, 50)
        mcd(alpha) = MinimumCovarianceDeterminant(; alpha = alpha)
        prior(ce) = EmpiricalPrior(; ce = PortfolioOptimisersCovariance(; ce = ce))
        sched = mcd(TimeDependent([0.5, 0.9]))
        @test RSP.is_time_dependent(sched)
        @test !RSP.is_time_dependent(MinimumCovarianceDeterminant())
        # The covariance forecast evaluation of a covariance estimator and of a prior: fold 2
        # reads the second entry, not the static default 0.5.
        for (s, a, b) in
            ((sched, mcd(0.5), mcd(0.9)), (prior(sched), prior(mcd(0.5)), prior(mcd(0.9))))
            r = covariance_forecast_evaluation(s, RS_RD, cv; store_forecasts = true)
            ra = covariance_forecast_evaluation(a, RS_RD, cv; store_forecasts = true)
            rb = covariance_forecast_evaluation(b, RS_RD, cv; store_forecasts = true)
            @test r.sigma[1] == ra.sigma[1]
            @test r.sigma[2] == rb.sigma[2]
            @test r.sigma[2] != ra.sigma[2]
        end
        # The online arm resolves the schedule of the threaded estimator at each fold.
        ocv = OnlineIndexWalkForward(100, 50)
        r = covariance_forecast_evaluation(Online(sched), RS_RD, ocv;
                                           store_forecasts = true)
        ra = covariance_forecast_evaluation(Online(mcd(0.5)), RS_RD, ocv;
                                            store_forecasts = true)
        rb = covariance_forecast_evaluation(Online(mcd(0.9)), RS_RD, ocv;
                                            store_forecasts = true)
        @test r.sigma[1] == ra.sigma[1]
        @test r.sigma[2] == rb.sigma[2]
        # A prior step of a pipeline.
        pipe(ce) = Pipeline(; steps = (prior(ce), InverseVolatility()))
        @test RSP.is_time_dependent(pipe(sched))
        p = cross_val_predict(pipe(sched), RS_RD, cv)
        pa = cross_val_predict(pipe(mcd(0.5)), RS_RD, cv)
        pb = cross_val_predict(pipe(mcd(0.9)), RS_RD, cv)
        @test p.pred[1].res.w == pa.pred[1].res.w
        @test p.pred[2].res.w == pb.pred[2].res.w
        @test p.pred[2].res.w != pa.pred[2].res.w
        # A schedule of the wrong length fails before any fold runs.
        bad = mcd(TimeDependent([0.5, 0.6, 0.7]))
        @test_throws DimensionMismatch covariance_forecast_evaluation(bad, RS_RD, cv)
        @test_throws DimensionMismatch cross_val_predict(pipe(bad), RS_RD, cv)
    end
    @testset "The walk enters a vector of estimators" begin
        cv = IndexWalkForward(100, 50)
        prior(ce) = EmpiricalPrior(; ce = PortfolioOptimisersCovariance(; ce = ce))
        pool(ces...) = OpinionPoolingPrior(;
                                           pes = [EntropyPoolingPrior(; pe = prior(ce))
                                                  for ce in ces])
        sched = MinimumCovarianceDeterminant(; alpha = TimeDependent([0.5, 0.9]))
        alphas(opt) = map(p -> p.pe.ce.ce.alpha, opt.pe.pes)
        # A vector of one concrete type: the types decide the walk.
        opt = InverseVolatility(; pe = pool(sched, sched))
        @test isconcretetype(eltype(opt.pe.pes))
        @test RSP.schedule_reachable(typeof(opt.pe.pes))
        @test RSP.time_dependent_fields(opt) == (:pe,)
        @test RSP.is_time_dependent(opt)
        @test alphas(RSP.update_time_dependent_estimator(opt, rs_ctx(2))) == [0.9, 0.9]
        @test alphas(RSP.reset_time_dependent_estimator(opt)) == [0.5, 0.5]
        # A vector of several types: the walk reads each element at run time.
        mix = InverseVolatility(;
                                pe = pool(sched,
                                          MinimumCovarianceDeterminant(; alpha = 0.75)))
        @test !isconcretetype(eltype(mix.pe.pes))
        @test RSP.schedule_reachable(typeof(mix.pe.pes))
        @test RSP.time_dependent_fields(mix) == (:pe,)
        @test alphas(RSP.update_time_dependent_estimator(mix, rs_ctx(2))) == [0.9, 0.75]
        @test alphas(RSP.reset_time_dependent_estimator(mix)) == [0.5, 0.75]
        # Each fold of the loop reads its own entry, through both vectors.
        for o in (opt, mix)
            a = RSP.fold_loop(fold -> first(alphas(fold.est)), o, 2,
                              RSP.FLoops.SequentialEx(), Float64; rd = RS_RD,
                              train_idx = [1:100, 1:150], test_idx = [101:150, 151:200])
            @test first(a) == [0.5, 0.9]
            @test length(cross_val_predict(o, RS_RD, cv).pred) == 2
        end
        # The fold count is checked before any fold runs, and the nearest loop resolves.
        bad = InverseVolatility(;
                                pe = pool(MinimumCovarianceDeterminant(;
                                                                       alpha = TimeDependent([0.5,
                                                                                              0.6,
                                                                                              0.7]))))
        @test_throws DimensionMismatch cross_val_predict(bad, RS_RD, cv)
        near = InverseVolatility(;
                                 pe = pool(MinimumCovarianceDeterminant(;
                                                                        alpha = TimeDependent([0.5,
                                                                                               0.9],
                                                                                              :nearest))))
        @test RSP.time_dependent_fields(near, false) === ()
        @test alphas(RSP.update_time_dependent_estimator(near, rs_ctx(2))) == [0.9]
        # A schedule below a vector that reads the previous weights runs the folds in order.
        pwf = TimeDependent(PreviousWeightsFunction(ctx -> isnothing(ctx.w_prev) ? 0.5 : 0.9))
        seq = InverseVolatility(; pe = pool(MinimumCovarianceDeterminant(; alpha = pwf)))
        @test RSP.needs_previous_weights(seq)
        @test RSP.schedule_reads_previous_weights(seq.pe)
        # A vector with no schedule pays nothing: the concrete case is decided by the types.
        plain = pool(MinimumCovarianceDeterminant(), MinimumCovarianceDeterminant())
        @test !RSP.schedule_reachable(typeof(plain.pes))
        @test RSP.time_dependent_candidate_fields(plain) === ()
        @test RSP.time_dependent_fields(InverseVolatility(; pe = plain)) === ()
        mixed = pool(MinimumCovarianceDeterminant(), TylerCovariance())
        @test RSP.time_dependent_candidate_fields(mixed) == (:pes,)
        @test RSP.time_dependent_fields(mixed) === ()
        v = [1.0, 2.0]
        @test !RSP.schedule_slot_resolves(v, true)
        @test RSP.resolve_schedule_slot(v, rs_ctx(1), true) === v
        @test RSP.reset_schedule_slot(v, (;), :x, nothing) === v
        @test isnothing(RSP.assert_schedule_slot_fold_count(v, 2, :x, true))
        @test !RSP.schedule_reads_previous_weights(v)
        @test RSP.resolve_schedule_slot(plain.pes, rs_ctx(1), true) === plain.pes
        @test RSP.reset_schedule_slot(plain.pes, (;), :x, nothing) === plain.pes
        # A vector of optimisers keeps its own family.
        @test !RSP.schedule_reachable(Vector{RSP.AbstractPortfolioOptimiser})
        # So does a vector of optimisers and schedules of optimisers. The `:nearest` entry
        # of the `opti` of a `Stacking` stays for its inner cross-validation, through the
        # reset of a solve and under an outer loop of another fold count.
        ew, iv = EqualWeighted(), InverseVolatility()
        st = Stacking(;
                      opti = [TimeDependent([ew, iv]; default = ew),
                              TimeDependent([iv, ew, iv], :nearest; default = ew), iv],
                      opto = iv, cv = KFold(; n_folds = 3), ex = RSP.FLoops.SequentialEx())
        @test !isconcretetype(eltype(st.opti))
        @test !RSP.schedule_reachable(typeof(st.opti))
        @test RSP.time_dependent_fields(st) === ()
        @test RSP.reset_time_dependent_estimator(st).opti[2] isa TimeDependent
        @test length(cross_val_predict(st, RS_RD, cv).pred) == 2
    end
    @testset "A fit inside a fold refuses a schedule that no fold loop reaches" begin
        # The callback fits an estimator that the loop does not hold, so the walk never
        # reaches its schedule, as for a tuple or a Pair.
        ce = MinimumCovarianceDeterminant(; alpha = TimeDependent([0.5, 0.9]))
        loop(f) = RSP.fold_loop(f, EqualWeighted(), 2, RSP.FLoops.SequentialEx(), Float64;
                                rd = RS_RD, train_idx = [1:100, 1:150],
                                test_idx = [101:150, 151:200])
        err = try
            loop(fold -> RSFit(ce, RS_X).sigma[1])
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("`MinimumCovarianceDeterminant` reaches its fit inside a fold holding a `TimeDependent` at `alpha`",
                       err.msg)
        deep = MinimumCovarianceDeterminant(;
                                            shr = MinimumCovarianceDeterminantShrinkage(;
                                                                                        intensity = ConditionNumberIntensity(;
                                                                                                                             max_cond = TimeDependent([50,
                                                                                                                                                       20]))),
                                            ssc = nothing)
        err = try
            loop(fold -> RSFit(deep, RS_X).sigma[1])
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("at `shr.intensity.max_cond`", err.msg)
        @test !RSP.IN_FOLD[]
        # Each fit that takes a schedule refuses it inside a fold, and accepts it outside.
        infold(f) = Base.ScopedValues.with(f, RSP.IN_FOLD => true)
        for ce in (MinimumCovarianceDeterminant(; q = TimeDependent([0.9, 0.95])),
                   TylerCovariance(; q = TimeDependent([0.9, 0.95])),
                   SCovariance(; q = TimeDependent([0.9, 0.95])),
                   MMCovariance(; q = TimeDependent([0.9, 0.95])))
            @test_throws ArgumentError infold(() -> RSFit(ce, RS_X))
            @test RSFit(ce, RS_X).sigma ==
                  RSFit(RSP.reset_time_dependent_fields(ce), RS_X).sigma
        end
        me = RobustExpectedReturns(;
                                   ce = TimeDependent([MinimumCovarianceDeterminant(),
                                                       TylerCovariance()]))
        @test_throws ArgumentError infold(() -> mean(me, RS_X))
        @test_throws ArgumentError infold(() -> RSP.effective_observation_count(me, RS_X))
        @test mean(me, RS_X) == mean(RobustExpectedReturns(), RS_X)
        @test RSP.effective_observation_count(me, RS_X) ==
              RSP.effective_observation_count(RobustExpectedReturns(), RS_X)
        # An estimator with no schedule passes unchanged inside a fold, at no cost.
        ce = MinimumCovarianceDeterminant()
        @test infold(() -> RSP.reset_time_dependent_fit(ce)) === ce
        rs_fit_bytes(ce)
        @test rs_fit_bytes(ce) == 0
    end
    @testset "The limit of a fit reads the estimator that the fit reads" begin
        # Four rows of four assets trip the limit of each robust fit, so each message is a
        # cause. A schedule takes its value outside every fold loop first, as in the fit.
        Xs = RS_X[1:4, :]
        infold(f) = Base.ScopedValues.with(f, RSP.IN_FOLD => true)
        for ce in (MinimumCovarianceDeterminant(; alpha = TimeDependent([0.75, 0.6])),
                   TylerCovariance(; q = TimeDependent([0.9])),
                   SCovariance(; rho = TimeDependent([RockeRho()])),
                   MMCovariance(; s = TimeDependent([SCovariance()])),
                   RobustExpectedReturns(;
                                         ce = TimeDependent([MinimumCovarianceDeterminant(),
                                                             TylerCovariance()])))
            msg = RSP.fit_rows_message(ce, Xs)
            @test !isnothing(msg)
            @test msg == RSP.fit_rows_message(RSP.reset_time_dependent_fields(ce), Xs)
            @test_throws ArgumentError infold(() -> RSP.fit_rows_message(ce, Xs))
        end
        # The limit about a fixed centre reads the resolved estimator too: the `mean` keyword
        # of a `Covariance` and the start of an S estimate take this path (#2672, #2706). Three
        # rows of four assets trip the limit of each centre. The fit reads the limits of the
        # rows before its centre (#2705), so a centre that is not finite raises the limit.
        X3 = RS_X[1:3, :]
        nan_centre = fill(NaN, 4)
        for ce in (MinimumCovarianceDeterminant(; alpha = TimeDependent([0.75, 0.6])),
                   TylerCovariance(; q = TimeDependent([0.9])),
                   SCovariance(; rho = TimeDependent([RockeRho()])),
                   MMCovariance(; s = TimeDependent([SCovariance()])))
            static = RSP.reset_time_dependent_fields(ce)
            for off_hull in (false, true)
                msg = RSP.fixed_centre_rows_message(ce, X3, nothing, nothing, off_hull)
                @test !isnothing(msg)
                @test msg ==
                      RSP.fixed_centre_rows_message(static, X3, nothing, nothing, off_hull)
                @test_throws ArgumentError infold(() -> RSP.fixed_centre_rows_message(ce,
                                                                                      X3,
                                                                                      nothing,
                                                                                      nothing,
                                                                                      off_hull))
            end
            @test_throws DomainError RSFit(ce, X3; mean = nan_centre)
            @test_throws DomainError cov(Covariance(; ce = ce), X3)
        end
        # A schedule in the field that fixes the centre answers that the hull is not known.
        sme = TimeDependent([SimpleExpectedReturns()])
        @test !RSP.centre_in_affine_hull(RobustExpectedReturns(;
                                                               ce = MinimumCovarianceDeterminant(;
                                                                                                 me = sme)))
        @test !RSP.centre_in_affine_hull(RobustExpectedReturns(;
                                                               ce = TylerCovariance(;
                                                                                    me = sme)))
        @test !RSP.centre_in_affine_hull(RobustExpectedReturns(;
                                                               ce = MMCovariance(;
                                                                                 s = TimeDependent([SCovariance()]))))
        @test RSP.centre_off_hull(SimpleExpectedReturns(), nothing) === false
        # A prior reads the limit before its fit.
        for ce in (MinimumCovarianceDeterminant(; alpha = TimeDependent([0.75, 0.6])),
                   TylerCovariance(; shr = TimeDependent([TylerShrinkage()])),
                   SCovariance(; rho = TimeDependent([RockeRho()])))
            pe(c) = EmpiricalPrior(; ce = PortfolioOptimisersCovariance(; ce = c))
            @test prior(pe(ce), RS_X).sigma ==
                  prior(pe(RSP.reset_time_dependent_fields(ce)), RS_X).sigma
        end
        # The adapter fits a robust scatter whatever its schedule holds.
        @test RSP.needs_general_position(RobustExpectedReturns(;
                                                               ce = TimeDependent([MinimumCovarianceDeterminant(),
                                                                                   TylerCovariance()])))
        @test RSP.needs_general_position(Covariance(; me = RobustExpectedReturns()))
    end
    @testset "Construction checks each entry" begin
        @test_throws DomainError MinimumCovarianceDeterminant(;
                                                              alpha = TimeDependent([0.5,
                                                                                     0.4]))
        @test_throws DomainError MinimumCovarianceDeterminant(;
                                                              q = TimeDependent([0.9, 1.0]))
        @test_throws DomainError MinimumCovarianceDeterminant(;
                                                              q = TimeDependent([0.9];
                                                                                default = 1.5))
        @test_throws DomainError MinimumCovarianceDeterminantReweighting(;
                                                                         q = TimeDependent([0.0]))
        @test_throws DomainError FastMCD(; n_starts = TimeDependent([5]))
        @test_throws DomainError FastMCD(; n_best = TimeDependent([0]))
        @test_throws DomainError FastS(; n_starts = TimeDependent([2]))
        @test_throws DomainError SCovariance(; bdp = TimeDependent([0.6]))
        @test_throws DomainError RockeRho(; arp = TimeDependent([1.0]))
        @test_throws DomainError MinimumCovarianceDeterminant(;
                                                              max_iters = TimeDependent([100,
                                                                                         0]))
        @test_throws DomainError SCovariance(; max_iters = TimeDependent([0]))
        @test_throws DomainError BisquareReweighting(; max_iters = TimeDependent([0]))
        @test_throws DomainError BisquareReweighting(; eff = TimeDependent([1.0]))
        @test_throws DomainError ConditionNumberIntensity(; max_cond = TimeDependent([1]))
        @test_throws DomainError MinimumCovarianceDeterminantShrinkage(;
                                                                       intensity = TimeDependent([1.5]))
        @test_throws DomainError TylerCovariance(; q = TimeDependent([0.0]))
        @test_throws DomainError MMCovariance(; q = TimeDependent([0.0]))
        @test_throws DimensionMismatch MinimumCovarianceDeterminantShrinkage(;
                                                                             target = TimeDependent([ones(2,
                                                                                                          3)]))
        @test_throws TypeError MinimumCovarianceDeterminant(;
                                                            alpha = TimeDependent([DetMCD()]))
        @test_throws TypeError RobustExpectedReturns(; ce = TimeDependent([0.5]))
        # A scheduled shrinkage with the default correction breaks the rule of one of the two.
        @test_throws ArgumentError MinimumCovarianceDeterminant(;
                                                                shr = TimeDependent([nothing,
                                                                                     MinimumCovarianceDeterminantShrinkage()]))
        @test_throws ArgumentError MinimumCovarianceDeterminant(;
                                                                shr = TimeDependent([MinimumCovarianceDeterminantShrinkage()]),
                                                                rw = BisquareReweighting(),
                                                                ssc = nothing)
        @test_throws ArgumentError MinimumCovarianceDeterminant(;
                                                                shr = MinimumCovarianceDeterminantShrinkage(),
                                                                ssc = nothing,
                                                                rw = TimeDependent([BisquareReweighting()]))
        # The entries of a vector schedule; a function schedule and a plain value hold none.
        @test RSP.schedule_entries(TimeDependent([1, 2])) == [1, 2]
        @test RSP.schedule_entries(TimeDependent(c -> 1)) === ()
        @test RSP.schedule_entries(1) === ()
        # Two coupled schedules of one length run in lockstep, in either order of the folds.
        @test MinimumCovarianceDeterminant(;
                                           shr = TimeDependent([MinimumCovarianceDeterminantShrinkage(),
                                                                nothing]),
                                           ssc = TimeDependent([nothing,
                                                                MinimumCovarianceDeterminantSmallSampleCorrection()])) isa
              MinimumCovarianceDeterminant
        @test MinimumCovarianceDeterminant(;
                                           shr = TimeDependent([nothing,
                                                                MinimumCovarianceDeterminantShrinkage()]),
                                           ssc = TimeDependent([MinimumCovarianceDeterminantSmallSampleCorrection(),
                                                                nothing])) isa
              MinimumCovarianceDeterminant
        # Lockstep pairs entry `i` with entry `i`, so a fold that breaks the rule still fails.
        @test_throws ArgumentError MinimumCovarianceDeterminant(;
                                                                shr = TimeDependent([nothing,
                                                                                     MinimumCovarianceDeterminantShrinkage()]),
                                                                ssc = TimeDependent([nothing,
                                                                                     MinimumCovarianceDeterminantSmallSampleCorrection()]))
        # The default of `ssc` that the check reads follows the `shr` of no fold.
        @test MinimumCovarianceDeterminant(;
                                           shr = TimeDependent([nothing];
                                                               default = MinimumCovarianceDeterminantShrinkage()),
                                           ssc = TimeDependent([MinimumCovarianceDeterminantSmallSampleCorrection()])) isa
              MinimumCovarianceDeterminant
        @test MMCovariance(;
                           s = TimeDependent([SCovariance(; q = 0.9)];
                                             default = SCovariance(; q = 0.95))).q == 0.95
    end
    @testset "A view slices each matrix of a target schedule" begin
        tgt = Matrix(Diagonal([1.0, 2.0, 3.0, 4.0]))
        for shr in (MinimumCovarianceDeterminantShrinkage(;
                                                          target = TimeDependent([DiagonalTarget(),
                                                                                  tgt];
                                                                                 default = tgt)),
                    TylerShrinkage(; target = TimeDependent([DiagonalTarget(), tgt])))
            v = RSP.port_opt_view(shr, [2, 4])
            @test v.target.val[1] isa DiagonalTarget
            @test v.target.val[2] == [2.0 0.0; 0.0 4.0]
        end
        v = RSP.port_opt_view(MinimumCovarianceDeterminantShrinkage(;
                                                                    target = TimeDependent([tgt];
                                                                                           default = tgt)),
                              [1, 3])
        @test v.target.default == [1.0 0.0; 0.0 3.0]
    end
    @testset "An estimator with no schedule pays nothing" begin
        for ce in (MinimumCovarianceDeterminant(), TylerCovariance(), SCovariance(),
                   MMCovariance(), RobustExpectedReturns(),
                   MinimumCovarianceDeterminant(; alg = FastMCD(; seed = 1),
                                                shr = MinimumCovarianceDeterminantShrinkage(),
                                                ssc = nothing))
            @test RSP.time_dependent_candidate_fields(ce) === ()
            @test RSP.reset_time_dependent_fields(ce) === ce
            rs_reset_bytes(ce)
            @test rs_reset_bytes(ce) == 0
        end
        opt = rs_host(MinimumCovarianceDeterminant())
        @test RSP.nested_schedule_fields(opt.pe) === ()
        @test RSP.time_dependent_fields(opt) === ()
        @test !RSP.schedule_reachable(Any)
        @test !RSP.schedule_reachable(typeof(opt))
        @test !RSP.schedule_reachable(typeof(TimeDependent([1])))
        @test RSP.schedule_reachable(typeof(rs_host(MinimumCovarianceDeterminant(;
                                                                                 alpha = TimeDependent([0.5]))).pe))
        @test RSP.fold_less_value(0.5, 0.7) == 0.5
        @test RSP.fold_less_value(TimeDependent([0.5]), 0.7) == 0.7
        @test RSP.fold_less_value(TimeDependent([0.5]; default = 0.6), 0.7) == 0.6
        @test RSP.time_dependent_field_defaults(MinimumCovarianceDeterminantReweighting) ==
              (; q = 0.975)
        @test RSP.time_dependent_field_defaults(EmpiricalPrior()) == (;)
    end
    @testset "Slot methods of an optimiser and of another value" begin
        ctx = rs_ctx(1)
        ew = EqualWeighted()
        @test !RSP.schedule_slot_resolves(ew, true)
        @test !RSP.schedule_slot_resolves(1.0, true)
        @test RSP.resolve_schedule_slot(ew, ctx, true) === ew
        @test RSP.resolve_schedule_slot(1.0, ctx, true) === 1.0
        @test RSP.reset_schedule_slot(ew, (;), :x, nothing) === ew
        @test RSP.reset_schedule_slot(1.0, (;), :x, nothing) === 1.0
        @test isnothing(RSP.assert_schedule_slot_fold_count(ew, 2, :x, true))
        @test isnothing(RSP.assert_schedule_slot_fold_count(1.0, 2, :x, true))
    end
end
