#=
A robust scatter that cannot fit the values of its data raises a `SingularFitError` (#2647). The
default `TylerCovariance()` raised a `DomainError` over a quarter to three quarters of short
Gaussian windows, such as 5 observations of 3 assets, and no prior caught it, so `optimise` with
a fallback raised too. Each fit of the robust family that fails on the values of its data now
raises the one typed error, a limit on the rows keeps its `DomainError`, and every reader that
gives the `NaN` estimate or a failed solve over a window that it cannot price catches the typed
error alone.
=#
using Test, PortfolioOptimisers, Statistics, StatsBase, LinearAlgebra, StableRNGs, Logging,
      Clarabel

const PO = PortfolioOptimisers
const StatsAPI = PortfolioOptimisers.StatsAPI

function singular_fit_raise(f)
    try
        f()
    catch err
        return err
    end
    return nothing
end
# A covariance estimator of the caller that raises the error it holds.
struct SingularFitStub{E} <: PortfolioOptimisers.AbstractCovarianceEstimator
    err::E
end
function Statistics.cov(ce::SingularFitStub, X::PortfolioOptimisers.MatNum; kwargs...)
    return throw(ce.err)
end

# A mean estimator of the caller that raises `err` on a sample of `p` columns, and fits any
# other.
struct WidthErrorMean{E} <: PortfolioOptimisers.AbstractExpectedReturnsEstimator
    p::Int
    err::E
end
function Statistics.mean(me::WidthErrorMean, X::PortfolioOptimisers.MatNum; dims::Int = 1,
                         kwargs...)
    if size(X, 2) == me.p
        throw(me.err)
    end
    return mean(X; dims = dims)
end

@testset "A robust fit that cannot fit the values of its data raises a SingularFitError (#2647)" begin
    X = randn(StableRNG(1), 5, 3) ./ 100
    pn = PenalisedShrinkage()
    tight(jf) = ConditionNumberIntensity(; max_cond = 1 + 1e-9, joint_fit = jf)
    W = X .- median(X; dims = 1)
    r0 = PO.tyler_intensity(ConditionNumberIntensity(), pn, W, nothing, zeros(3),
                            PO.TylerCounts(1000, 10))
    H = randn(StableRNG(1), 60, 4)
    H[:, 4] .= H[:, 1] .+ 0.3 .* H[:, 2] .- 1.7 .* H[:, 3]
    C = randn(StableRNG(4), 60, 3)
    C[:, 2] .= 0.7
    rng = StableRNG(1)
    X8 = randn(rng, 100, 4)
    X8[rand(rng, 100) .< 0.8, 4] .= 0
    Y = randn(StableRNG(1), 400, 3)
    Y[2:400, 3] .= 0
    joint_nothing = TylerCovariance(;
                                    shr = TylerShrinkage(; form = pn,
                                                         intensity = ConditionNumberIntensity(;
                                                                                              joint_fit = nothing)))
    # One call for each fit that raises, with a phrase of its cause.
    sites = (("the Tyler fixed point", () -> cov(TylerCovariance(), X),
              "the Tyler shape became singular in its fixed point"),
             ("an intensity below the bound of the span of the data (#2633)",
              () -> cov(TylerCovariance(; me = MedianExpectedReturns(),
                                        shr = TylerShrinkage(; form = pn, intensity = 0.5)),
                        X[1:2, :]), "span fewer dimensions than in general position"),
             ("the joint fit of `ClimbJointFit`",
              () -> PO.joint_fit_intensity(tight(ClimbJointFit()), pn, W, nothing, r0,
                                           PO.TylerCounts(1000, 10)),
              "finds no intensity below one"),
             ("the joint fit of `BisectJointFit`",
              () -> cov(TylerCovariance(;
                                        shr = TylerShrinkage(; form = pn,
                                                             intensity = tight(BisectJointFit()))),
                        X), "finds no intensity below one"),
             ("the joint fit of `joint_fit = nothing`",
              () -> cov(joint_nothing, randn(StableRNG(2), 5, 3) ./ 100),
              "does not exist or does not converge"),
             ("a singular MCD scatter",
              () -> cov(MinimumCovarianceDeterminant(;
                                                     alg = FastMCD(; seed = 1,
                                                                   n_starts = 10)), H),
              "the scatter matrix is singular"),
             ("every MCD start an exact fit",
              () -> cov(MinimumCovarianceDeterminant(; exact_fit = DropExactFit()), X8),
              "each start of the search of the MCD is an exact fit"),
             ("an exact fit under `exact_fit = nothing`",
              () -> cov(MinimumCovarianceDeterminant(; rw = nothing, exact_fit = nothing),
                        X8[:, 4:4]), "the search of the MCD reaches h observations"),
             ("a constant column", () -> cov(MinimumCovarianceDeterminant(), C),
              "column 2 of the data is constant"),
             ("a degenerate S start under `degenerate = nothing`",
              () -> cov(SCovariance(; rho = RockeRho(), degenerate = nothing),
                        randn(StableRNG(5111), 11, 5) ./ 100),
              "a start of the S search reaches weights"),
             ("every S start degenerate",
              () -> cov(SCovariance(; rho = RockeRho()), randn(StableRNG(1), 7, 5)),
              "every start of the S search reaches weights"),
             ("a singular weighted scatter of an MM fit", () -> cov(MMCovariance(), H),
              "the weighted scatter matrix is singular"),
             ("a shrinkage target that is not positive definite",
              () -> cov(MinimumCovarianceDeterminant(;
                                                     shr = MinimumCovarianceDeterminantShrinkage()),
                        Y), "no robust variance"))
    @testset "$(name)" for (name, f, phrase) in sites
        err = singular_fit_raise(() -> with_logger(f, NullLogger()))
        @test err isa SingularFitError
        @test err isa PO.AbstractPortfolioOptimisersError
        @test occursin(phrase, err.msg)
        @test occursin("SingularFitError: ", sprint(showerror, err))
    end
    # The robust mean reads the robust scatter, so it raises the same error.
    @test_throws SingularFitError mean(RobustExpectedReturns(; ce = TylerCovariance()), X)
    S0 = zeros(2, 2)
    @test_throws SingularFitError PO.unit_determinant!(S0, PO.scatter_cholesky(S0, 2))
    # A factorisation that failed is singular too. Its log-determinant is `-Inf`, and the
    # scaled matrix was `NaN`, with no raise.
    @test_throws SingularFitError PO.unit_determinant!(zeros(2, 2),
                                                       cholesky(Symmetric(zeros(2, 2));
                                                                check = false))
    # The M-step takes the factorisation of the raw covariance from its caller, with no test. On
    # a factorisation that failed, the log of its negative pivot raised a `DomainError`.
    @test_throws SingularFitError PO.bisquare_mstep(BisquareReweighting(),
                                                    randn(StableRNG(1), 20, 2), zeros(2),
                                                    [1.0 2.0; 2.0 1.0],
                                                    cholesky(Symmetric([1.0 2.0; 2.0 1.0]);
                                                             check = false), false, 0.975,
                                                    nothing, PivotShareTest())
    # A limit on the rows, which a prior reads before its fit, keeps its `DomainError`. So
    # does a fixed intensity at which the shape of the window does not exist.
    @test_throws DomainError cov(TylerCovariance(), randn(StableRNG(1), 3, 3))
    @test_throws DomainError cov(MinimumCovarianceDeterminant(), randn(StableRNG(1), 3, 3))
    @test_throws DomainError cov(TylerCovariance(;
                                                 shr = TylerShrinkage(; form = pn,
                                                                      intensity = 0.2)),
                                 randn(StableRNG(1), 4, 5))
end
@testset "A prior over a window whose values its robust estimator cannot fit gives the `NaN` estimate (#2647)" begin
    X = randn(StableRNG(1), 5, 3) ./ 100
    rd = ReturnsResult(; nx = ["a", "b", "c"], X = X)
    slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                 check_sol = (; allow_local = true, allow_almost = true),
                 settings = Dict("verbose" => false))
    tyl = TylerCovariance()
    rob = RobustExpectedReturns(; ce = tyl)
    cause = r"the Tyler shape became singular in its fixed point"
    cases = (("the covariance", EmpiricalPrior(; ce = tyl)),
             ("the covariance at a horizon", EmpiricalPrior(; ce = tyl, horizon = 1)),
             ("the mean", EmpiricalPrior(; me = rob)))
    @testset "$(name)" for (name, pe) in cases
        msg = Regex("EmpiricalPrior prices no asset of the window, and returns the `NaN` estimate: " *
                    cause.pattern)
        pr = @test_logs (:warn, msg) match_mode = :any prior(pe, rd)
        @test PO.prices_no_asset(pr)
        @test pr.X == X
        # The fit from a state over the same rows gives the batch answer.
        pro = @test_logs (:warn, msg) match_mode = :any prior(PO.partial_fit!(pe, rd))
        @test PO.prices_no_asset(pro)
        @test pro.X == X
        res = with_logger(NullLogger()) do
            return optimise(MeanRisk(; opt = JuMPOptimiser(; pe = pe, slv = slv),
                                     fb = EqualWeighted()), rd)
        end
        @test isa(res.retcode, OptimisationSuccess)
        @test isa(res.fb[1][2].retcode, OptimisationFailure)
        @test res.w ≈ fill(1 / 3, 3)
    end
    # A co-moment over a robust mean that cannot fit the window gives the `NaN` estimate.
    hop = @test_logs((:warn,
                      Regex("HighOrderPriorEstimator prices no asset of the window, and returns the `NaN` estimate: " *
                            cause.pattern)), match_mode = :any,
                     prior(HighOrderPriorEstimator(; kte = Cokurtosis(; me = rob),
                                                   ske = nothing), X))
    @test PO.prices_no_asset(hop.pr)
    @test isnothing(hop.kt)
    # The call with no data after a step fits the co-moment again, and gives the same (#3074).
    hpo = @test_logs((:warn,
                      Regex("HighOrderPriorEstimator prices no asset of the window, and returns the `NaN` estimate: " *
                            cause.pattern)), match_mode = :any,
                     prior(PO.partial_fit!(HighOrderPriorEstimator(;
                                                                   kte = Cokurtosis(;
                                                                                    me = rob),
                                                                   ske = nothing), X)))
    @test PO.prices_no_asset(hpo.pr)
    @test isnothing(hpo.kt)
    F = randn(StableRNG(1), 5, 3) ./ 100
    X4 = randn(StableRNG(2), 5, 4) ./ 100
    # Four assets on five observations are `p + 1` of them, which the joint location
    # refuses before its iterations (#2994).
    hof = @test_logs((:warn,
                      r"HighOrderFactorPriorEstimator prices no asset of the window, and returns the `NaN` estimate: a robust scatter of p assets with the joint location needs .* larger than p \+ 1"),
                     match_mode = :any,
                     prior(HighOrderFactorPriorEstimator(; kte = Cokurtosis(; me = rob),
                                                         ske = nothing), X4, F))
    @test PO.prices_no_asset(hof.pr)
    hos = @test_logs((:warn, r"HighOrderPriorEstimator prices no asset of the window"),
                     match_mode = :any,
                     prior(HighOrderPriorEstimator(; kte = nothing,
                                                   ske = Coskewness(; me = rob)), X))
    @test PO.prices_no_asset(hos.pr)
    # The residual co-moments of a factor prior read the mean of the residuals of the
    # assets, after the factor co-moments.
    Fl = randn(StableRNG(3), 64, 2) ./ 100
    Xl = Fl * [1.0 0.3 0.1; 0.5 -0.2 0.9] .+ randn(StableRNG(4), 64, 3) ./ 200
    for (kte, ske) in ((Cokurtosis(;
                                   me = WidthErrorMean(3,
                                                       SingularFitError("the mean of the residuals is singular"))),
                        nothing),
                       (nothing,
                        Coskewness(;
                                   me = WidthErrorMean(3,
                                                       SingularFitError("the mean of the residuals is singular")))))
        hor = @test_logs((:warn,
                          r"HighOrderFactorPriorEstimator prices no asset of the window, and returns the `NaN` estimate: the mean of the residuals is singular"),
                         match_mode = :any,
                         prior(HighOrderFactorPriorEstimator(; kte = kte, ske = ske,
                                                             rsd = true), Xl, Fl))
        @test PO.prices_no_asset(hor.pr)
    end
    # Another error of the fit reaches the caller, at each catch site.
    arg = ArgumentError("no")
    for pe in (EmpiricalPrior(; ce = SingularFitStub(arg)),
               EmpiricalPrior(; ce = SingularFitStub(arg), horizon = 1))
        @test_throws ArgumentError prior(pe, X)
        @test_throws ArgumentError prior(PO.partial_fit!(pe, rd))
    end
    @test_throws ArgumentError prior(HighOrderPriorEstimator(;
                                                             kte = Cokurtosis(;
                                                                              me = WidthErrorMean(3,
                                                                                                  arg)),
                                                             ske = nothing), X)
    @test_throws ArgumentError prior(PO.partial_fit!(HighOrderPriorEstimator(;
                                                                             kte = Cokurtosis(;
                                                                                              me = WidthErrorMean(3,
                                                                                                                  arg)),
                                                                             ske = nothing),
                                                     X))
    # The factor co-moments read 2 columns, and the residual co-moments 3.
    for p in (2, 3)
        @test_throws ArgumentError prior(HighOrderFactorPriorEstimator(;
                                                                       kte = Cokurtosis(;
                                                                                        me = WidthErrorMean(p,
                                                                                                            arg)),
                                                                       ske = nothing,
                                                                       rsd = true), Xl, Fl)
    end
    @test PO.prices_no_asset(with_logger(NullLogger()) do
                                 return prior(EmpiricalPrior(;
                                                             ce = SingularFitStub(SingularFitError("stub"))),
                                              X)
                             end)
end
@testset "A reader outside the prior that cannot fit the values of the window fails the solve (#2647)" begin
    X = randn(StableRNG(1), 5, 3) ./ 100
    rd = ReturnsResult(; nx = ["a", "b", "c"], X = X)
    slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                 check_sol = (; allow_local = true, allow_almost = true),
                 settings = Dict("verbose" => false))
    cle = ClustersEstimator(; ce = TylerCovariance())
    # A direct call of the graph verb keeps the error.
    @test_throws SingularFitError clusterise(cle, X)
    res = with_logger(NullLogger()) do
        return optimise(HierarchicalEqualRiskContribution(; cle = cle,
                                                          fb = EqualWeighted()), rd)
    end
    @test isa(res.retcode, OptimisationSuccess)
    @test isa(res.fb[1][2].retcode, OptimisationFailure)
    @test occursin("the Tyler shape became singular", res.fb[1][2].retcode.res)
    @test res.w ≈ fill(1 / 3, 3)
    # Another error of a reader reaches the caller of the solve.
    @test_throws ArgumentError optimise(HierarchicalEqualRiskContribution(;
                                                                          cle = ClustersEstimator(;
                                                                                                  ce = SingularFitStub(ArgumentError("no"))),
                                                                          fb = EqualWeighted()),
                                        rd)
    # A step of an Online Update whose Allocation Set holds such a reader holds its book.
    pr = prior(EmpiricalPrior(), rd)
    set = ProgrammeAllocationSet(; slv = slv,
                                 ple = SemiDefinitePhylogenyEstimator(;
                                                                      pl = NetworkEstimator(;
                                                                                            ce = TylerCovariance())))
    entry = @test_logs((:warn,
                        r"Held Step outside an Online Update: the Tyler shape became singular"),
                       PO.projection_entry(set, fill(1 / 3, 3), rd, nothing, pr, nothing))
    @test isnothing(entry)
    # A forecast rule whose mean cannot fit the rows reads a flat forecast.
    rob = RobustExpectedReturns(; ce = TylerCovariance())
    @test_throws SingularFitError mean(rob, X)
    st, q = PO.forecast_relative(rob, nothing, [1.01, 0.99, 1.0], rd, nothing)
    @test isnothing(st)
    @test q == ones(3)
    # Each method of the reader fit answers the error with its fallback, and passes another
    # error on.
    sing = () -> throw(SingularFitError("stub"))
    @test PO.covered_window_fit(sing, () -> :held, rd, EmpiricalPrior()) === :held
    @test PO.covered_window_fit(sing, () -> :held, X) === :held
    @test_throws ArgumentError PO.covered_window_fit(() -> throw(ArgumentError("no")),
                                                     () -> :held, X)
end
# Dynamic weights that resolve to zeros over every window.
struct ZeroSumWeights <: PortfolioOptimisers.AbstractDynamicWeights end
function PortfolioOptimisers.get_observation_weights(::ZeroSumWeights,
                                                     X::PortfolioOptimisers.MatNum;
                                                     dims::Int = 1, kwargs...)
    return StatsBase.Weights(zeros(size(X, dims)))
end
function PortfolioOptimisers.get_observation_weights(::ZeroSumWeights,
                                                     X::PortfolioOptimisers.VecNum;
                                                     kwargs...)
    return StatsBase.Weights(zeros(length(X)))
end
@testset "A robust fit about a centre that is not finite raises a SingularFitError (#2704)" begin
    X = [sin(1.3i + 0.7j + 0.37i * j) / 100 + 0.001i * (j == 1) for i in 1:7, j in 1:6]
    wz = StatsBase.Weights(zeros(7))
    # The two guards fail fast without their fix. The fits below then do not return, so they
    # run only when both guards pass. One infinity gives a finite scale without the refusal.
    qn = @test_throws DomainError PO.qn_scale([1.0, 2.0, Inf])
    centre = @test_throws SingularFitError PO.robust_centre(nothing, X; mean = fill(NaN, 6))
    if qn isa Test.Pass && centre isa Test.Pass
        @test_throws "the Qn scale needs finite values" PO.qn_scale(fill(NaN, 7))
        @test_throws DomainError PO.qn_scale([-Inf, 1.0, 2.0, 3.0])
        cause = "the centre of the robust fit is not finite, got 6 of its 6 entries"
        # Weights with no entry above zero raise in the fit of the mean (#2707).
        wcause = "the observation weights have no entry above zero over the window"
        @test_throws wcause PO.robust_centre(SimpleExpectedReturns(; w = ZeroSumWeights()),
                                             X)
        @test_throws SingularFitError PO.robust_centre(nothing, X; mean = fill(NaN, 1, 6))
        @test_throws SingularFitError PO.robust_centre(nothing, X; mean = Inf)
        @test isnothing(PO.robust_centre(nothing, X))
        rd = ReturnsResult(; nx = string.(1:6), X = X)
        slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                     check_sol = (; allow_local = true, allow_almost = true),
                     settings = Dict("verbose" => false))
        for w in (wz, ZeroSumWeights())
            me = SimpleExpectedReturns(; w = w)
            # A `Covariance` gives its weights to an inner Tyler fit too, whose row limit then
            # counts no observation of positive weight, so it is not a case here.
            for ce in (MinimumCovarianceDeterminant(; me = me, ssc = nothing),
                       TylerCovariance(; me = me), SCovariance(; me = me),
                       Covariance(; w = w, ce = MinimumCovarianceDeterminant(; ssc = nothing)))
                @test_throws wcause cov(ce, X)
                # No row limit states the cause, so a prior reads it from the fit.
                @test isnothing(PO.fit_rows_message(ce, X))
                pe = EmpiricalPrior(; ce = ce)
                pr = @test_logs((:warn,
                                 Regex("EmpiricalPrior prices no asset of the window, and returns the `NaN` estimate: $wcause")),
                                match_mode = :any, prior(pe, rd))
                @test PO.prices_no_asset(pr)
                @test all(isnan, pr.sigma)
                res = with_logger(NullLogger()) do
                    return optimise(MeanRisk(; opt = JuMPOptimiser(; pe = pe, slv = slv),
                                             fb = EqualWeighted()), rd)
                end
                @test isa(res.fb[1][2].retcode, OptimisationFailure)
                @test res.w ≈ fill(1 / 6, 6)
            end
        end
        # A `mean` keyword that is not finite gives the same cause, and a finite one fits.
        @test_throws cause cov(MinimumCovarianceDeterminant(; ssc = nothing), X;
                               mean = fill(NaN, 6))
        @test_throws SingularFitError cov(TylerCovariance(), X; mean = -Inf)
        @test isposdef(cov(MinimumCovarianceDeterminant(; ssc = nothing), X;
                           mean = vec(mean(X; dims = 1))))
    end
end
@testset "A weighted fit over a window with no positive weight raises a SingularFitError (#2707)" begin
    X = [sin(1.3i + 0.7j + 0.37i * j) / 100 + 0.001i * (j == 1) for i in 1:40, j in 1:4]
    x = X[:, 1]
    cause = "the observation weights have no entry above zero over the window"
    # The helper fails fast without its fix, so the cases below run only when it passes.
    guard = @test_throws cause PO.fit_observation_weights(ZeroSumWeights(), X; dims = 1)
    if guard isa Test.Pass
        @test isnothing(PO.fit_observation_weights(nothing, X))
        @test PO.fit_observation_weights(aweights([0.0, 1.0]), [1.0, 2.0]) ==
              aweights([0.0, 1.0])
        F = [cos(0.9i + 0.3j) / 100 for i in 1:40, j in 1:2]
        Xd = [ones(40) F]
        for w in (aweights(zeros(40)), ZeroSumWeights())
            @test_throws cause mean(SimpleExpectedReturns(; w = w), X)
            @test_throws cause mean(MedianExpectedReturns(; w = w), X)
            @test_throws cause cov(Covariance(; w = w), X)
            @test_throws cause cor(Covariance(; w = w), X)
            @test_throws cause var(SimpleVariance(; w = w), X)
            @test_throws cause var(SimpleVariance(; w = w), x)
            @test_throws cause cov(DistanceCovariance(; w = w), X)
            @test_throws cause cor(DistanceCovariance(; w = w), X)
            # A `mean` keyword skips the weighted centre, which raises the cause first.
            mu = zeros(1, 4)
            @test_throws cause cov(Covariance(; w = w), X; mean = mu)
            @test_throws cause cor(Covariance(; w = w), X; mean = mu)
            @test_throws cause var(SimpleVariance(; w = w), X; mean = mu)
            for alg in (FullDeviation(), DownsideDeviation())
                @test_throws cause PO.coskewness(Coskewness(; w = w, deviation = alg), X;
                                                 mean = mu)
                @test_throws cause PO.cokurtosis(Cokurtosis(; w = w, deviation = alg), X;
                                                 mean = mu)
            end
            @test_throws cause cov(WindowedCovariance(; w = w), X)
            @test_throws cause var(WindowedVariance(; w = w), x)
            for alg in (FullDeviation(), DownsideDeviation())
                @test_throws cause PO.coskewness(Coskewness(; w = w, deviation = alg), X)
                @test_throws cause PO.cokurtosis(Cokurtosis(; w = w, deviation = alg), X)
            end
            @test_throws cause StatsAPI.fit(PO.LinearModel(; kwargs = (; weights = w)), Xd,
                                            x)
            @test_throws cause PO.elastic_net_design(ElasticNet(; w = w), Xd)
        end
        # A window can cut valid fixed weights to zeros, and a view can too. Neither raises
        # before the fit.
        wl = aweights([ones(30); zeros(10)])
        @test_throws cause cov(WindowedCovariance(; w = wl, window = 10), X)
        @test_throws cause var(WindowedVariance(; w = wl, window = 10), x)
        cut = PO.obs_weights_view(Covariance(; w = wl), [falses(30); trues(10)])
        @test_throws cause cov(cut, X[31:40, :])
        @test isnan(PO.finite_vec_to_real_measure(MeanValue(;
                                                            w = aweights([0.0, 1.0, 0.0])),
                                                  [1.0, NaN, 3.0]))
        # A prior gives the `NaN` estimate with the cause, and a solve over it falls back.
        rd = ReturnsResult(; nx = string.(1:4), X = X)
        slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                     check_sol = (; allow_local = true, allow_almost = true),
                     settings = Dict("verbose" => false))
        for pe in (EmpiricalPrior(; me = SimpleExpectedReturns(; w = ZeroSumWeights())),
                   EmpiricalPrior(; ce = Covariance(; w = ZeroSumWeights())),
                   HighOrderPriorEstimator(; kte = Cokurtosis(; w = ZeroSumWeights())))
            name = nameof(typeof(pe))
            pr = @test_logs((:warn,
                             Regex("$name prices no asset of the window, and returns the `NaN` estimate: $cause")),
                            match_mode = :any, prior(pe, rd))
            @test PO.prices_no_asset(pr)
            @test all(isnan, pr.mu)
        end
        pe = EmpiricalPrior(; me = SimpleExpectedReturns(; w = ZeroSumWeights()))
        res = with_logger(NullLogger()) do
            return optimise(MeanRisk(; opt = JuMPOptimiser(; pe = pe, slv = slv),
                                     fb = EqualWeighted()), rd)
        end
        @test isa(res.fb[1][2].retcode, OptimisationFailure)
        @test res.w ≈ fill(1 / 4, 4)
    end
end
@testset "A consumer of a fit over no positive weight does not stop (review of #2673)" begin
    X = [sin(1.3i + 0.7j + 0.37i * j) / 100 + 0.001i * (j == 1) for i in 1:40, j in 1:4]
    rd = ReturnsResult(; nx = string.(1:4), X = X)
    cause = "the observation weights have no entry above zero over the window"
    # The location of the `NaN` estimate of a prior is its `mu`, also in the horizon arm. The
    # location of the fit raised the cause that the prior had caught.
    for horizon in (nothing, 5)
        pe = EmpiricalPrior(; ce = Covariance(; w = ZeroSumWeights()), horizon = horizon)
        c = with_logger(NullLogger()) do
            return PO.forecast_location(pe, rd)
        end
        @test length(c) == 4
        @test all(isnan, c)
    end
    # The data form of a bare estimator reads the weights that its fit reads.
    @test_throws cause PO.forecast_location(GeneralCovariance(; w = ZeroSumWeights()), X)
    @test_throws cause PO.forecast_location(Covariance(; w = ZeroSumWeights()), X)
    # An evaluation leaves each step unscored, over a prior, a bare estimator and the buffer
    # of an online estimator. It raised the cause, or the eoc `DomainError` of the prior.
    cv, ocv = IndexWalkForward(20, 5), OnlineIndexWalkForward(20, 5)
    for (est, f) in ((EmpiricalPrior(; ce = Covariance(; w = ZeroSumWeights())), cv),
                     (Covariance(; w = ZeroSumWeights()), cv),
                     (PO.Online(Covariance(; w = ZeroSumWeights()); max_history = 20), ocv))
        res = @test_logs((:warn, Regex(cause)), match_mode = :any,
                         covariance_forecast_evaluation(est, rd, f))
        @test length(res.n_valid) == 4
        @test all(iszero, res.n_valid)
        @test all(isnan, res.qlike)
    end
    @test_logs((:warn,
                Regex("^Covariance cannot fit the window of the fold, so the step is unscored: $cause")),
               match_mode = :any,
               covariance_forecast_evaluation(Covariance(; w = ZeroSumWeights()), rd, cv))
    # The forecast of a step that cannot fit takes the type of the data (#2728): `Float32`
    # stays `Float32`, and an integer `X` converts once, in the `ReturnsResult`.
    for (Xt, T) in ((Float32.(X), Float32), (round.(Int, 1000 .* X), Float64))
        rdt = ReturnsResult(; nx = string.(1:4), X = Xt)
        sigma, c = with_logger(NullLogger()) do
            return PO.forecast_moments(Covariance(; w = ZeroSumWeights()), rdt, 1:20)
        end
        @test isa(sigma, Matrix{T}) && size(sigma) == (4, 4) && all(isnan, sigma)
        @test isa(c, Vector{T}) && length(c) == 4 && all(isnan, c)
        res = with_logger(NullLogger()) do
            return covariance_forecast_evaluation(Covariance(; w = ZeroSumWeights()), rdt,
                                                  cv)
        end
        @test eltype(res.qlike) == T
        @test all(iszero, res.n_valid) && all(isnan, res.qlike)
    end
    # Another error still reaches the caller.
    @test_throws "stub" covariance_forecast_evaluation(SingularFitStub(DomainError(1,
                                                                                   "stub")),
                                                       rd, cv)
    @test_throws DomainError covariance_forecast_evaluation(PO.Online(MinimumCovarianceDeterminant();
                                                                      max_history = 4), rd,
                                                            ocv)
    # A selector that cannot fit the window keeps every asset of the Coverage Universe, as
    # with the `NaN` correlation of the previous release.
    for alg in (CorrelationComponents(; ce = Covariance(; w = ZeroSumWeights())),
                PairwiseCorrelation(; ce = Covariance(; w = ZeroSumWeights())))
        sel = RedundancySelector(; rule = alg, score = SCM())
        res = @test_logs((:warn,
                          Regex("^RedundancySelector cannot fit the training window, so it keeps every asset of the Coverage Universe: $cause")),
                         match_mode = :any, fit_preprocessing(sel, rd))
        @test res.nx == rd.nx
    end
    stub = RedundancySelector(;
                              rule = CorrelationComponents(;
                                                           ce = SingularFitStub(DomainError(1,
                                                                                            "stub"))))
    @test_throws "stub" fit_preprocessing(stub, rd)
end
# Dynamic weights that resolve to ones, the control of a dynamic weight with a positive entry.
struct OneSumWeights <: PortfolioOptimisers.AbstractDynamicWeights end
function PortfolioOptimisers.get_observation_weights(::OneSumWeights,
                                                     X::PortfolioOptimisers.MatNum;
                                                     dims::Int = 1, kwargs...)
    return StatsBase.aweights(ones(size(X, dims)))
end
function PortfolioOptimisers.get_observation_weights(::OneSumWeights,
                                                     X::PortfolioOptimisers.VecNum;
                                                     kwargs...)
    return StatsBase.aweights(ones(length(X)))
end
function zero_weight_fixture()
    X = [sin(1.3i + 0.7j + 0.37i * j) / 100 + 0.001 * (j == 1) for i in 1:40, j in 1:4]
    slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                 check_sol = (; allow_local = true, allow_almost = true),
                 settings = Dict("verbose" => false))
    return X, ReturnsResult(; nx = string.(1:4), X = X), slv
end
# The solve over a fit with no value falls back, and the failure names the cause.
function falls_back_with(est, rd, cause)
    res = with_logger(NullLogger()) do
        return optimise(est, rd)
    end
    return isa(res, NaiveOptimisationResult) &&
           isa(res.fb[1][2].retcode, OptimisationFailure) &&
           occursin(cause, string(res.fb[1][2].retcode.res))
end
# The bytes of the check of the weights of an available-case fit, after a first call compiles it.
function weighted_assets_bytes(X, msk, w)
    PO.assert_weighted_assets(X, msk, w)
    return @allocated PO.assert_weighted_assets(X, msk, w)
end
@testset "An available-case fit with no positive weight on any asset raises (#2715)" begin
    X, rd, slv = zero_weight_fixture()
    Xn = copy(X)
    Xn[1:5, 1] .= NaN
    rdn = ReturnsResult(; nx = string.(1:4), X = Xn)
    cvg = CoveragePolicy()
    cause = "the observation weights have no entry above zero on the valid observations of any asset"
    for w in (aweights(zeros(40)), fweights(zeros(Int, 40)), ZeroSumWeights())
        @test_throws cause mean(SimpleExpectedReturns(; w = w, cvg = cvg), Xn)
        @test_throws cause var(SimpleVariance(; w = w, cvg = cvg), Xn)
        @test_throws cause var(SimpleVariance(; w = w, cvg = cvg), Xn[:, 1])
        @test_throws cause std(SimpleVariance(; w = w, cvg = cvg), Xn)
        for alg in (FullDeviation(), DownsideDeviation())
            @test_throws cause cov(Covariance(; deviation = alg, w = w, cvg = cvg), Xn)
            @test_throws cause cor(Covariance(; deviation = alg, w = w, cvg = cvg), Xn)
            @test_throws cause PO.coskewness(Coskewness(; deviation = alg, w = w,
                                                        cvg = cvg), Xn)
            @test_throws cause PO.cokurtosis(Cokurtosis(; deviation = alg, w = w,
                                                        cvg = cvg), Xn)
        end
    end
    # A block with no valid entry is a matter of coverage, so the weights pass it.
    @test isnothing(PO.assert_weighted_assets(fill(NaN, 3, 2), falses(3, 2),
                                              aweights(zeros(3))))
    # Fixed weights are read in place, so the check of an ordinary fit copies no column. It
    # copied the sample and the weights of the first asset (review of #2736).
    msk = isfinite.(Xn)
    wf = aweights(range(0.5, 1.5; length = 40))
    @test isnothing(PO.assert_weighted_assets(Xn, msk, wf))
    @test weighted_assets_bytes(Xn, msk, wf) == 0
    # A positive weight counts only at a valid entry, for fixed and dynamic weights alike.
    msk[1:5, :] .= false
    @test !PO.has_weighted_asset(Xn, msk, aweights([ones(5); zeros(35)]))
    @test PO.has_weighted_asset(Xn, msk, aweights([ones(6); zeros(34)]))
    @test !PO.has_weighted_asset(Xn, msk, ZeroSumWeights())
    @test PO.has_weighted_asset(Xn, msk, OneSumWeights())
    # A vector of the wrong length raises the error of the cut, as the fit does.
    @test_throws DimensionMismatch PO.assert_weighted_assets(Xn, msk, aweights(ones(39)))
    # Each arm of a prior gives the `NaN` estimate with the cause. The prior raised the
    # `DomainError` of its count, and a solve and an online step stopped on it.
    me = SimpleExpectedReturns(; w = ZeroSumWeights(), cvg = cvg)
    ce = PortfolioOptimisersCovariance(; ce = Covariance(; w = ZeroSumWeights(), cvg = cvg))
    for pe in (EmpiricalPrior(; me = me), EmpiricalPrior(; ce = ce),
               EmpiricalPrior(; me = me, ce = ce))
        pr = @test_logs((:warn,
                         Regex("EmpiricalPrior prices no asset of the window, and returns the `NaN` estimate: $cause")),
                        match_mode = :any, prior(pe, rdn))
        @test PO.prices_no_asset(pr)
        # The solve over the `NaN` estimate fails on the prior, and the warning names the cause.
        @test falls_back_with(MeanRisk(; opt = JuMPOptimiser(; pe = pe, slv = slv),
                                       fb = EqualWeighted()), rdn, "")
    end
    # An online step falls back too.
    pe = EmpiricalPrior(; me = me, ce = ce)
    step = with_logger(NullLogger()) do
        est = PO.update_online_estimator(MeanRisk(;
                                                  opt = JuMPOptimiser(; pe = PO.Online(pe),
                                                                      slv = slv),
                                                  fb = EqualWeighted()))
        return optimise(PO.partial_fit!(est, rdn))
    end
    @test isa(step, NaiveOptimisationResult)
    # A deferred sigma of a risk measure falls back too. It raised a `PosDefException`.
    r = Variance(; sigma = Covariance(; w = ZeroSumWeights(), cvg = cvg))
    @test falls_back_with(MeanRisk(; r = r, opt = JuMPOptimiser(; slv = slv),
                                   fb = EqualWeighted()), rd, cause)
end
@testset "Entropy pooling over prior probabilities with no positive entry (#2715)" begin
    X, rd, slv = zero_weight_fixture()
    cause = "the observation weights have no entry above zero over the window"
    sets = UniverseSets(; dict = Dict("nx" => string.(1:4)))
    mv = LinearConstraintEstimator(; val = "1 >= 0.001")
    for EP in (EntropyPoolingPrior, MeucciEntropyPoolingPrior)
        # The constructor keeps such weights. It raised the `ArgumentError` of a `NaN` entry.
        pe = EP(; w = aweights(zeros(40)), mu_views = mv, sets = sets)
        @test pe.w == zeros(40)
        @test sum(EP(; w = aweights(fill(2.0, 40))).w) ≈ 1
        # A view that cuts the weights to zeros builds too.
        cut = PO.obs_weights_view(EP(; w = aweights([ones(20); zeros(20)])), 21:40)
        @test iszero(sum(cut.w))
        name = string(nameof(EP))
        pr = @test_logs((:warn,
                         Regex("$name prices no asset of the window, and returns the `NaN` estimate: $cause")),
                        match_mode = :any, prior(pe, rd))
        @test PO.prices_no_asset(pr)
        @test all(isnan, pr.mu)
        @test falls_back_with(MeanRisk(; opt = JuMPOptimiser(; pe = pe, slv = slv),
                                       fb = EqualWeighted()), rd, "")
    end
end
@testset "A calibration rule over weights with no positive entry raises (#2715)" begin
    X, rd, slv = zero_weight_fixture()
    pr = prior(EmpiricalPrior(), rd)
    cause = "the observation weights have no entry above zero over the window"
    for w in (aweights(zeros(40)), ZeroSumWeights())
        @test_throws cause PO.effective_sample_size(pr, w)
        @test_throws cause PO.scenario_sample_size(pr, w)
        # The rule named a mean-term scale of `NaN`, a wrong cause.
        @test_throws cause PO.resolve_calibration_slot(PO.TailTermParity(), :l, pr, w, slv,
                                                       PO.CalibrationContext(;
                                                                             alpha = 0.05))
        # Each measure raised a `DomainError` on a `NaN` slot, and the solve stopped.
        for r in (ConditionalValueatRisk(; alpha = PO.RateSignificance(), w = w),
                  ConditionalValueatRisk(; alpha = PO.CountOf(2), w = w),
                  DistributionallyRobustConditionalValueatRisk(; r = PO.RateRadius(), w = w),
                  DistributionallyRobustConditionalValueatRisk(; l = PO.TailTermParity(), w = w))
            @test falls_back_with(MeanRisk(; r = r, opt = JuMPOptimiser(; slv = slv),
                                           fb = EqualWeighted()), rd, cause)
        end
    end
    @test PO.effective_sample_size(pr, aweights(ones(40))) ≈ 40
end
@testset "A logarithmic return over weights with no positive entry (#2715)" begin
    X, rd, slv = zero_weight_fixture()
    pr = prior(EmpiricalPrior(), rd)
    w = fill(0.25, 4)
    cause = "the return expression of the model holds `NaN`"
    # Dynamic weights raised a `MethodError` in `expected_return`, also positive ones.
    @test expected_return(LogarithmicReturn(; w = OneSumWeights()), w, pr) ≈
          expected_return(LogarithmicReturn(), w, pr)
    for wz in (aweights(zeros(40)), ZeroSumWeights())
        # The value was `NaN` with no cause.
        @test_throws "the observation weights have no entry above zero" expected_return(LogarithmicReturn(;
                                                                                                          w = wz),
                                                                                        w,
                                                                                        pr)
        # A solve that reads the return falls back. The constant of the objective or the
        # bound was `NaN`, and JuMP stopped the solve.
        ret = LogarithmicReturn(; w = wz)
        for obj in
            (MaximumReturn(), MaximumRatio(), MaximumUtility(), PO.MaximumElementReturn(1))
            @test falls_back_with(MeanRisk(; obj = obj,
                                           opt = JuMPOptimiser(; slv = slv, ret = ret),
                                           fb = EqualWeighted()), rd, cause)
        end
        bound = LogarithmicReturn(; w = wz, settings = JuMPReturnsSettings(; lb = 0.0))
        @test falls_back_with(MeanRisk(; opt = JuMPOptimiser(; slv = slv, ret = bound),
                                       fb = EqualWeighted()), rd, cause)
        # A solve that does not read the return keeps its weights.
        res = optimise(MeanRisk(; opt = JuMPOptimiser(; slv = slv, ret = ret)), rd)
        ref = optimise(MeanRisk(;
                                opt = JuMPOptimiser(; slv = slv, ret = LogarithmicReturn())),
                       rd)
        @test isa(res.retcode, OptimisationSuccess)
        @test res.w ≈ ref.w
    end
    model = PO.JuMP.Model()
    PO.JuMP.@variable(model, x[1:2])
    nan_ret = PO.JuMP.@expression(model, Statistics.mean(x, aweights(zeros(2))))
    @test_throws cause PO.assert_return_value(nan_ret)
    @test_throws cause PO.set_return_bounds!(model, 1, nan_ret, [0.0, 0.1])
    ok_ret = PO.JuMP.@expression(model, sum(x))
    @test PO.assert_return_value(ok_ret) === ok_ret
end
@testset "A feature collapse over weights with no positive entry raises (#2715)" begin
    X, _, slv = zero_weight_fixture()
    cause = "the observation weights have no entry above zero over the window"
    V = [cos(0.3i + 0.17t * i) + 2 for t in 1:40, i in 1:4]
    mkrd(a) = ReturnsResult(; nx = string.(1:4), X = X,
                            pnl = AssetPanel(;
                                             pf = [NumericPanelField(; name = "a",
                                                                     vals = V)], amsk = a,
                                             emsk = a))
    de(alg) = FeatureDistance(; collapse = alg, metric = PO.Distances.Euclidean(),
                              sel = ["a"])
    herc(d; kw...) = HierarchicalEqualRiskContribution(; cle = ClustersEstimator(; de = d),
                                                       fb = EqualWeighted(), kw...)
    Z = randn(StableRNG(7), 4, 2, 40)
    @test_throws cause PO.collapse_weights(ZeroSumWeights(), Z)
    @test_throws DimensionMismatch PO.collapse_weights(aweights(zeros(5)), Z)
    @test PO.collapse_weights(aweights(ones(40)), Z) == aweights(ones(40))
    A = trues(40, 4)
    A[1:5, 1] .= false
    cvg = CoveragePolicy()
    pec = EmpiricalPrior(; me = SimpleExpectedReturns(; cvg = cvg),
                         ce = PortfolioOptimisersCovariance(;
                                                            ce = Covariance(;
                                                                            me = SimpleExpectedReturns(;
                                                                                                       cvg = cvg),
                                                                            cvg = cvg)))
    for w in (aweights(zeros(40)), ZeroSumWeights())
        # A mean collapse raised a `DomainError` on a `NaN` distance, a median collapse an
        # `ArgumentError`, and the active rows an `ArgumentError`. Each stopped the solve.
        for est in (herc(de(AggregateFeatures(; w = w))),
                    herc(de(AggregateFeatures(; w = w, agg = MedianCollapse()))),
                    herc(de(AggregateDistances(; w = w))))
            @test falls_back_with(est, mkrd(trues(40, 4)), cause)
        end
        @test falls_back_with(herc(de(AggregateDistances(; w = w));
                                   opt = HierarchicalOptimiser(; pe = pec)), mkrd(A), cause)
    end
end
# A regression of the caller that raises the error it holds.
struct RegressionErrorStub{E} <: PortfolioOptimisers.AbstractTimeSeriesRegressionEstimator
    err::E
end
function PortfolioOptimisers.regression(re::RegressionErrorStub,
                                        X::PortfolioOptimisers.MatNum,
                                        F::PortfolioOptimisers.MatNum; kwargs...)
    return throw(re.err)
end
# A variance estimator of another package that raises the error it holds.
struct VarianceErrorStub{E} <: StatsBase.CovarianceEstimator
    err::E
end
function StatsBase.cov(ve::VarianceErrorStub, X::AbstractMatrix; kwargs...)
    return throw(ve.err)
end
@testset "A factor prior whose regression cannot fit the window gives the `NaN` estimate (#2709)" begin
    X = [sin(1.3i + 0.7j + 0.37i * j) / 100 for i in 1:40, j in 1:4]
    F = [cos(0.9i + 0.3j) / 100 for i in 1:40, j in 1:2]
    rd = ReturnsResult(; nx = string.(1:4), X = X, nf = ["f1", "f2"], F = F)
    cause = "the observation weights have no entry above zero over the window"
    fv = BlackLittermanViews(; P = [1.0 0.0], Q = [0.001])
    av = BlackLittermanViews(; P = [1.0 0.0 0.0 0.0], Q = [0.001])
    priors(re) = (FactorPrior(; re = re), FactorBlackLittermanPrior(; re = re, views = fv),
                  AugmentedBlackLittermanPrior(; re = re, a_views = av, f_views = fv))
    lm = StepwiseRegression(;
                            target = PO.LinearModel(;
                                                    kwargs = (; weights = ZeroSumWeights())))
    en = StepwiseRegression(; crit = Val(:aic), target = ElasticNet(; w = ZeroSumWeights()))
    dr = DimensionReductionRegression(; ve = SimpleVariance(; w = ZeroSumWeights()))
    # The mean of the response of a dimension reduction reads the weights of its target too.
    dt = DimensionReductionRegression(;
                                      target = PO.LinearModel(;
                                                              kwargs = (;
                                                                        weights = ZeroSumWeights())))
    zv = SimpleVariance(; w = ZeroSumWeights())
    # The regression raises in each factor prior, and the residual variances under `rsd`
    # raise in the two that lift the factor moments.
    cases = (priors(lm)..., priors(en)..., priors(dr)..., priors(dt)...,
             FactorPrior(; ve = zv), FactorBlackLittermanPrior(; ve = zv, views = fv))
    for pe in cases
        name = nameof(typeof(pe))
        pr = @test_logs((:warn,
                         Regex("$name prices no asset of the window, and returns the `NaN` estimate: $cause")),
                        match_mode = :any, prior(pe, rd))
        @test PO.prices_no_asset(pr)
        @test all(isnan, pr.mu)
        @test all(isnan, pr.sigma)
        @test size(pr.X) == size(X)
    end
    # A prior over a factor prior forwards its `NaN` estimate.
    hof = with_logger(NullLogger()) do
        return prior(HighOrderFactorPriorEstimator(; pe = FactorPrior(; re = lm)), rd)
    end
    @test PO.prices_no_asset(hof.pr)
    bbl = with_logger(NullLogger()) do
        return prior(BayesianBlackLittermanPrior(; pe = FactorPrior(; re = lm), views = fv),
                     rd)
    end
    @test PO.prices_no_asset(bbl)
    # A solve over the prior falls back.
    slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                 check_sol = (; allow_local = true, allow_almost = true),
                 settings = Dict("verbose" => false))
    res = with_logger(NullLogger()) do
        return optimise(MeanRisk(;
                                 opt = JuMPOptimiser(; pe = FactorPrior(; re = lm),
                                                     slv = slv), fb = EqualWeighted()), rd)
    end
    @test isa(res.retcode, OptimisationSuccess)
    @test isa(res.fb[1][2].retcode, OptimisationFailure)
    @test res.w ≈ fill(1 / 4, 4)
    # Another error of the fit reaches the caller, at each catch site.
    arg = ArgumentError("no")
    for pe in
        (priors(RegressionErrorStub(arg))..., FactorPrior(; ve = VarianceErrorStub(arg)),
         FactorBlackLittermanPrior(; ve = VarianceErrorStub(arg), views = fv))
        @test_throws ArgumentError with_logger(() -> prior(pe, rd), NullLogger())
    end
    for pe in (priors(RegressionErrorStub(SingularFitError("stub")))...,
               FactorPrior(; ve = VarianceErrorStub(SingularFitError("stub"))))
        @test PO.prices_no_asset(with_logger(() -> prior(pe, rd), NullLogger()))
    end
end
# Dynamic weights that resolve to zeros over a window of fewer than 30 rows, and to ones over
# a longer window.
struct ShortZeroWeights <: PortfolioOptimisers.AbstractDynamicWeights end
function PortfolioOptimisers.get_observation_weights(::ShortZeroWeights,
                                                     X::PortfolioOptimisers.MatNum;
                                                     dims::Int = 1, kwargs...)
    return aweights(fill(size(X, dims) < 30 ? 0.0 : 1.0, size(X, dims)))
end
function PortfolioOptimisers.get_observation_weights(::ShortZeroWeights,
                                                     X::PortfolioOptimisers.VecNum;
                                                     kwargs...)
    return aweights(fill(length(X) < 30 ? 0.0 : 1.0, length(X)))
end
# Dynamic weights that raise another error when they resolve.
struct RaisingWeights <: PortfolioOptimisers.AbstractDynamicWeights end
function PortfolioOptimisers.get_observation_weights(::RaisingWeights,
                                                     X::PortfolioOptimisers.VecNum_MatNum;
                                                     kwargs...)
    return throw(ArgumentError("no"))
end
@testset "The online step of a factor prior whose regression cannot fit the buffer pins no choice (#2709)" begin
    X = [sin(1.3i + 0.7j + 0.37i * j) / 100 for i in 1:40, j in 1:4]
    F = [cos(0.9i + 0.3j) / 100 for i in 1:40, j in 1:2]
    rows(r) = ReturnsResult(; nx = string.(1:4), X = X[r, :], nf = ["f1", "f2"],
                            F = F[r, :])
    fv = BlackLittermanViews(; P = [1.0 0.0], Q = [0.001])
    av = BlackLittermanViews(; P = [1.0 0.0 0.0 0.0], Q = [0.001])
    priors(re) = (FactorPrior(; re = re), FactorBlackLittermanPrior(; re = re, views = fv),
                  AugmentedBlackLittermanPrior(; re = re, a_views = av, f_views = fv))
    lm = StepwiseRegression(; choice = PinnedChoice(),
                            target = PO.LinearModel(;
                                                    kwargs = (;
                                                              weights = ShortZeroWeights())))
    dr = DimensionReductionRegression(; choice = PinnedChoice(),
                                      ve = SimpleVariance(; w = ShortZeroWeights()))
    quiet(f) = with_logger(f, NullLogger())
    for re in (lm, dr), pe0 in priors(re)
        # The step over 20 rows raised the `SingularFitError` of the pin. It now leaves the
        # choice to pin, and the prior gives the `NaN` estimate of the batch fit.
        pe = PO.update_online_estimator(Online(pe0))
        pe = quiet(() -> partial_fit!(pe, rows(1:20)))
        @test PO.pending_choice(pe)
        @test PO.prices_no_asset(quiet(() -> prior(pe)))
        # The next step fits the rows, pins the choice, and gives the batch fit.
        pe = quiet(() -> partial_fit!(pe, rows(21:40)))
        @test !PO.pending_choice(pe)
        @test quiet(() -> prior(pe)).mu ≈ quiet(() -> prior(pe0, rows(1:40))).mu
    end
    # The bare pin of the regression raises over rows it cannot fit, as the regression does.
    # The pin of the prior catches that error alone, and pins nothing from the rows.
    Xs, Fs = X[1:20, :], F[1:20, :]
    for re in (lm, dr)
        @test_throws SingularFitError PO.pin_regression_choice(re, Xs, Fs)
        for pe0 in priors(re)
            @test PO.pin_prior_choice(pe0, Xs, Fs) === pe0
        end
    end
    lr = StepwiseRegression(; choice = PinnedChoice(),
                            target = PO.LinearModel(;
                                                    kwargs = (; weights = RaisingWeights())))
    drr = DimensionReductionRegression(; choice = PinnedChoice(),
                                       ve = SimpleVariance(; w = RaisingWeights()))
    for re in (lr, drr)
        @test_throws ArgumentError PO.pin_prior_choice(FactorPrior(; re = re), Xs, Fs)
    end
end
@testset "The lift of a factor prior gives `nothing` when its residual variances cannot fit the window (#2709)" begin
    X = [sin(1.3i + 0.7j + 0.37i * j) / 100 for i in 1:40, j in 1:4]
    F = [cos(0.9i + 0.3j) / 100 for i in 1:40, j in 1:2]
    pe = FactorPrior()
    f_pr = prior(pe.pe, F)
    rr, pX = PO.factor_reconstruction(pe.re, X, F)
    lift(ve, rsd) = PO.factor_lift(pe.mp, ve, rsd, rr, f_pr.mu, f_pr.sigma, X, pX,
                                   "FactorPrior", nothing)
    zv = SimpleVariance(; w = ZeroSumWeights())
    @test isnothing(@test_logs((:warn, r"FactorPrior prices no asset of the window"),
                               lift(zv, true)))
    # The residual variances run under `rsd` alone, and another error reaches the caller.
    @test isa(lift(zv, false), PO.LiftedFactorMoments)
    @test_throws ArgumentError lift(VarianceErrorStub(ArgumentError("no")), true)
end

@testset "A risk measure over an indefinite covariance matrix has no value, so it raises (#2740)" begin
    # The previous release raised a `DomainError` from the square root of a negative form,
    # and `Variance` returned the negative risk.
    S6 = [1.0 -0.65 -0.65 0.1 0.1 0.1; -0.65 1.0 -0.65 0.1 0.1 0.1;
          -0.65 -0.65 1.0 0.1 0.1 0.1; 0.1 0.1 0.1 1.0 -0.65 -0.65;
          0.1 0.1 0.1 -0.65 1.0 -0.65; 0.1 0.1 0.1 -0.65 -0.65 1.0] .* 1e-4
    X6 = randn(StableRNG(3), 40, 6) ./ 100
    pr6 = LowOrderPrior(; X = X6, mu = vec(sum(X6; dims = 1)) ./ 40, sigma = S6)
    w = [1, 1, 1, 0, 0, 0] ./ 3
    for r in (Variance(), StandardDeviation(), UncertaintySetVariance(),
              ValueatRisk(; formulation = DistributionValueatRisk(; mu = pr6.mu, sigma = S6)))
        err = try
            expected_risk(r, w, pr6)
        catch e
            e
        end
        @test err isa PO.SingularFitError
        @test occursin("below zero beyond rounding", err.msg)
        @test occursin("`PortfolioOptimisersCovariance` wrapper", err.msg)
    end
    # A positive form keeps its value, bitwise.
    v = [1, 0, 0, 1, 0, 0] ./ 2
    @test expected_risk(Variance(), v, pr6) == dot(v, S6, v)
    @test expected_risk(StandardDeviation(), v, pr6) == sqrt(dot(v, S6, v))
    # Equal weights sit on the singular direction of the matrix, and the form rounds to
    # -1.6e-22. The previous release raised a `DomainError` from the standard deviation; the
    # form is now the zero it rounds from.
    ve = fill(1 / 6, 6)
    @test dot(ve, S6, ve) < 0
    @test iszero(expected_risk(StandardDeviation(), ve, pr6))
    @test iszero(expected_risk(Variance(), ve, pr6))
    # The gradient of the standard deviation reads the same form.
    rsd = StandardDeviation(; sigma = S6)
    @test PO.measure_gradient(rsd, v, X6, nothing; delta = 1e-6) ≈
          S6 * v ./ sqrt(dot(v, S6, v))
    @test_throws PO.SingularFitError PO.measure_gradient(rsd, w, X6, nothing; delta = 1e-6)
    # A negative form within rounding is the zero of a singular matrix, and a form that is
    # not a number keeps its value.
    A = [1.0 1.0; 1.0 1.0 - 4e-16]
    @test dot([1.0, -1.0], A, [1.0, -1.0]) < 0
    @test iszero(PO.checked_quadratic_form([1.0, -1.0], A))
    @test_throws PO.SingularFitError PO.checked_quadratic_form([1.0, -1.0],
                                                               [1.0 1.0; 1.0 0.9])
    @test isnan(PO.checked_quadratic_form([NaN, 1.0], A))
    # The form of rational numbers is exact, so each negative one is beyond rounding (#3161).
    w = [1 // 1, -1 // 1]
    @test PO.checked_quadratic_form(w, [1//1 1//1; 1//1 1//1]) === 0 // 1
    @test_throws PO.SingularFitError PO.checked_quadratic_form(w, [1//1 2//1; 2//1 1//1])
end

@testset "The variance scan of a Schur complement and a variance-fraction radius read the checked form (#2740)" begin
    # The review of #2737 found two more forms of a covariance matrix. The scan of
    # `MonotonicSchurComplement` picked the weights of the lowest variance, a negative one
    # included, and returned it with no fallback. `VarianceFraction` gave a negative radius,
    # which the constructor of the set refused with a `DomainError`.
    S6 = [1.0 -0.65 -0.65 0.0 0.0 0.0; -0.65 1.0 -0.65 0.0 0.0 0.0;
          -0.65 -0.65 1.0 0.0 0.0 0.0; 0.0 0.0 0.0 1.0 -0.65 -0.65;
          0.0 0.0 0.0 -0.65 1.0 -0.65; 0.0 0.0 0.0 -0.65 -0.65 1.0] .* 1e-4
    X6 = randn(StableRNG(3), 40, 6) ./ 100
    pr6 = LowOrderPrior(; X = X6, mu = vec(sum(X6; dims = 1)) ./ 40, sigma = S6)
    rd6 = ReturnsResult(; nx = string.(1:6), X = X6)
    sch = SchurComplementHierarchicalRiskParity(;
                                                params = SchurComplementParameters(;
                                                                                   r = Variance(),
                                                                                   gamma_rule = MonotonicSchurComplement()),
                                                opt = HierarchicalOptimiser(; pe = pr6),
                                                fb = EqualWeighted())
    res = optimise(sch, rd6)
    @test isa(res.fb[1][2].retcode, OptimisationFailure)
    @test occursin("below zero beyond rounding", res.fb[1][2].retcode.res)

    rng = StableRNG(928)
    F = randn(rng, 260, 3) .* 0.01
    B = randn(rng, 7, 3)
    X = F * transpose(B) + randn(rng, 260, 7) .* 0.02
    rr = Regression(; M = B, b = zeros(7),
                    esigma = vec(var(X - F * transpose(B); dims = 1)), edof = fill(256, 7))
    f_pr = LowOrderPrior(; X = F, mu = vec(mean(F; dims = 1)), sigma = cov(F))
    S = cov(X)
    e = fill(1 / 7, 7)
    # Shift every entry so the equal-weight variance is negative.
    Sn = S .- 2 * dot(e, S, e)
    prn = LowOrderPrior(; X = X, mu = vec(mean(X; dims = 1)), sigma = Sn, rr = rr,
                        f_pr = f_pr)
    ue = OrthogonalUncertaintySet(; kappa = VarianceFraction(; f = 0.1))
    err = singular_fit_raise(() -> PO.sigma_ucs(ue, prn))
    @test isa(err, PO.SingularFitError)
    @test occursin("below zero beyond rounding", err.msg)
    @test PO.sigma_ucs(ue,
                       LowOrderPrior(; X = X, mu = prn.mu, sigma = S, rr = rr, f_pr = f_pr)).kappa >
          0
end
