# Literature acronym aliases. Each `const` points at the canonical long-form type, and each
# factory function builds a canonical type with a fixed algorithm. They are exported so a caller
# who knows the acronym finds it by autocomplete. An acronym is aliased only when GLOSSARY.md
# makes it unambiguous.

# ── Clustering / hierarchical optimisers ──────────────────────────────────────
"""
    HRP

Alias for [`HierarchicalRiskParity`](@ref).
"""
const HRP = HierarchicalRiskParity
"""
    HERC

Alias for [`HierarchicalEqualRiskContribution`](@ref).
"""
const HERC = HierarchicalEqualRiskContribution
"""
    SCHRP

Alias for [`SchurComplementHierarchicalRiskParity`](@ref).
"""
const SCHRP = SchurComplementHierarchicalRiskParity

# ── Meta-optimisers ───────────────────────────────────────────────────────────
"""
    NCO

Alias for [`NestedClustered`](@ref).
"""
const NCO = NestedClustered
"""
    STO

Alias for [`Stacking`](@ref).
"""
const STO = Stacking
"""
    SSR

Alias for [`SubsetResampling`](@ref).
"""
const SSR = SubsetResampling

# ── JuMP-based optimisers ─────────────────────────────────────────────────────
"""
    MR

Alias for [`MeanRisk`](@ref).
"""
const MR = MeanRisk
"""
    RB

Alias for [`RiskBudgeting`](@ref).
"""
const RB = RiskBudgeting
"""
    RRB

Alias for [`RelaxedRiskBudgeting`](@ref).
"""
const RRB = RelaxedRiskBudgeting
"""
    FRC

Alias for [`FactorRiskContribution`](@ref).
"""
const FRC = FactorRiskContribution
"""
    NOC

Alias for [`NearOptimalCentring`](@ref).
"""
const NOC = NearOptimalCentring
"""
    DAO

Alias for [`DiscreteAllocation`](@ref).
"""
const DAO = DiscreteAllocation
"""
    GAO

Alias for [`GreedyAllocation`](@ref).
"""
const GAO = GreedyAllocation
"""
    FAI

Alias for [`FiniteAllocationInput`](@ref).
"""
const FAI = FiniteAllocationInput

# ── Risk measures — Covariance-based ──────────────────────────────────────
"""
    SD

Alias for [`StandardDeviation`](@ref).
"""
const SD = StandardDeviation

"""
    UcVariance

Alias for [`UncertaintySetVariance`](@ref).
"""
const UcVariance = UncertaintySetVariance

# ── Risk measures — Moment risk measure family ──────────────────────────────────────
"""
    FLM(; settings::RiskMeasureSettings = RiskMeasureSettings(),
          w::Option{<:ObsWeights} = nothing,
          mu::Option{<:Num_VecNum_VectorScalar} = nothing) -> LowOrderMoment

Alias for the First Lower Moment (FLM) risk measure, a [`LowOrderMoment`](@ref) with [`FirstLowerMoment`](@ref).
"""
function FLM(; settings::RiskMeasureSettings = RiskMeasureSettings(),
             w::Option{<:ObsWeights} = nothing,
             mu::Option{<:Num_VecNum_VectorScalar} = nothing)::LowOrderMoment
    return LowOrderMoment(; settings = settings, w = w, mu = mu,
                          moment = FirstLowerMoment())
end
"""
    MAD(; settings::RiskMeasureSettings = RiskMeasureSettings(),
          w::Option{<:ObsWeights} = nothing,
          mu::Option{<:Num_VecNum_VectorScalar} = nothing) -> LowOrderMoment

Alias for the Mean Absolute Deviation (MAD) risk measure, a [`LowOrderMoment`](@ref) with [`MeanAbsoluteDeviation`](@ref). It does not build [`MedianAbsoluteDeviation`](@ref), which is a different risk measure.
"""
function MAD(; settings::RiskMeasureSettings = RiskMeasureSettings(),
             w::Option{<:ObsWeights} = nothing,
             mu::Option{<:Num_VecNum_VectorScalar} = nothing)::LowOrderMoment
    return LowOrderMoment(; settings = settings, w = w, mu = mu,
                          moment = MeanAbsoluteDeviation())
end
"""
    SCM(; settings::RiskMeasureSettings = RiskMeasureSettings(),
          w::Option{<:ObsWeights} = nothing,
          mu::Option{<:Num_VecNum_VectorScalar} = nothing,
          ve::AbstractVarianceEstimator = SimpleVariance(; me = nothing),
          formulation::AbstractSecondMomentFormulation = SquaredSOCRiskExpression()) -> LowOrderMoment

Alias for the Second Central Moment (SCM) risk measure, a [`LowOrderMoment`](@ref) with [`SecondMoment`](@ref) and [`FullDeviation`](@ref). It reports the variance of the portfolio returns over the scenarios, and their standard deviation when `formulation` is [`SOCRiskExpression`](@ref).
"""
function SCM(; settings::RiskMeasureSettings = RiskMeasureSettings(),
             w::Option{<:ObsWeights} = nothing,
             mu::Option{<:Num_VecNum_VectorScalar} = nothing,
             ve::AbstractVarianceEstimator = SimpleVariance(; me = nothing),
             formulation::AbstractSecondMomentFormulation = SquaredSOCRiskExpression())::LowOrderMoment
    return LowOrderMoment(; settings = settings, w = w, mu = mu,
                          moment = SecondMoment(; ve = ve, deviation = FullDeviation(),
                                                formulation = formulation))
end
"""
    SLM(; settings::RiskMeasureSettings = RiskMeasureSettings(),
          w::Option{<:ObsWeights} = nothing,
          mu::Option{<:Num_VecNum_VectorScalar} = nothing,
          ve::AbstractVarianceEstimator = SimpleVariance(; me = nothing),
          formulation::AbstractSecondMomentFormulation = SquaredSOCRiskExpression()) -> LowOrderMoment

Alias for the Second Lower Moment (SLM) risk measure, a [`LowOrderMoment`](@ref) with [`SecondMoment`](@ref) and [`DownsideDeviation`](@ref). It reports the semi-variance of the portfolio returns over the scenarios, and their semi-standard deviation when `formulation` is [`SOCRiskExpression`](@ref).
"""
function SLM(; settings::RiskMeasureSettings = RiskMeasureSettings(),
             w::Option{<:ObsWeights} = nothing,
             mu::Option{<:Num_VecNum_VectorScalar} = nothing,
             ve::AbstractVarianceEstimator = SimpleVariance(; me = nothing),
             formulation::AbstractSecondMomentFormulation = SquaredSOCRiskExpression())::LowOrderMoment
    return LowOrderMoment(; settings = settings, w = w, mu = mu,
                          moment = SecondMoment(; ve = ve, deviation = DownsideDeviation(),
                                                formulation = formulation))
end
"""
    ECM(; settings::RiskMeasureSettings = RiskMeasureSettings(),
          w::Option{<:ObsWeights} = nothing,
          mu::Option{<:Num_VecNum_VectorScalar} = nothing, p::Integer = 2,
          ddof::Integer = 0) -> LowOrderMoment

Alias for the `p`-th root of the central even moment of order `2p`, a [`LowOrderMoment`](@ref) with [`EvenMoment`](@ref) and [`FullDeviation`](@ref).
"""
function ECM(; settings::RiskMeasureSettings = RiskMeasureSettings(),
             w::Option{<:ObsWeights} = nothing,
             mu::Option{<:Num_VecNum_VectorScalar} = nothing, p::Integer = 2,
             ddof::Integer = 0)::LowOrderMoment
    return LowOrderMoment(; settings = settings, w = w, mu = mu,
                          moment = EvenMoment(; p = p, ddof = ddof,
                                              deviation = FullDeviation()))
end
"""
    ELM(; settings::RiskMeasureSettings = RiskMeasureSettings(),
          w::Option{<:ObsWeights} = nothing,
          mu::Option{<:Num_VecNum_VectorScalar} = nothing, p::Integer = 2,
          ddof::Integer = 0) -> LowOrderMoment

Alias for the `p`-th root of the lower even moment of order `2p`, a [`LowOrderMoment`](@ref) with [`EvenMoment`](@ref) and [`DownsideDeviation`](@ref).
"""
function ELM(; settings::RiskMeasureSettings = RiskMeasureSettings(),
             w::Option{<:ObsWeights} = nothing,
             mu::Option{<:Num_VecNum_VectorScalar} = nothing, p::Integer = 2,
             ddof::Integer = 0)::LowOrderMoment
    return LowOrderMoment(; settings = settings, w = w, mu = mu,
                          moment = EvenMoment(; p = p, ddof = ddof,
                                              deviation = DownsideDeviation()))
end
"""
    TLM(; settings::RiskMeasureSettings = RiskMeasureSettings(),
          w::Option{<:ObsWeights} = nothing,
          mu::Option{<:Num_VecNum_VectorScalar} = nothing) -> HighOrderMoment

Alias for the Third Lower Moment (TLM) risk measure, a [`HighOrderMoment`](@ref) with [`ThirdLowerMoment`](@ref).
"""
function TLM(; settings::RiskMeasureSettings = RiskMeasureSettings(),
             w::Option{<:ObsWeights} = nothing,
             mu::Option{<:Num_VecNum_VectorScalar} = nothing)::HighOrderMoment
    return HighOrderMoment(; settings = settings, w = w, mu = mu,
                           moment = ThirdLowerMoment())
end
"""
    SSK(; settings::RiskMeasureSettings = RiskMeasureSettings(),
          w::Option{<:ObsWeights} = nothing,
          mu::Option{<:Num_VecNum_VectorScalar} = nothing,
          ve::AbstractVarianceEstimator = SimpleVariance(; me = nothing)) -> HighOrderMoment

Alias for the Standardised Third Lower Moment (SSK) risk measure, a [`HighOrderMoment`](@ref) with [`ThirdLowerMoment`](@ref) and a variance estimator in `ve`. It is the semi-skewness of the portfolio returns over the scenarios.
"""
function SSK(; settings::RiskMeasureSettings = RiskMeasureSettings(),
             w::Option{<:ObsWeights} = nothing,
             mu::Option{<:Num_VecNum_VectorScalar} = nothing,
             ve::AbstractVarianceEstimator = SimpleVariance(; me = nothing))::HighOrderMoment
    return HighOrderMoment(; settings = settings, w = w, mu = mu,
                           moment = ThirdLowerMoment(), ve = ve)
end
"""
    FTCM(; settings::RiskMeasureSettings = RiskMeasureSettings(),
          w::Option{<:ObsWeights} = nothing,
          mu::Option{<:Num_VecNum_VectorScalar} = nothing) -> HighOrderMoment

Alias for the Fourth Central Moment (FTCM) risk measure, a [`HighOrderMoment`](@ref) with [`FourthMoment`](@ref) and [`FullDeviation`](@ref).
"""
function FTCM(; settings::RiskMeasureSettings = RiskMeasureSettings(),
              w::Option{<:ObsWeights} = nothing,
              mu::Option{<:Num_VecNum_VectorScalar} = nothing)::HighOrderMoment
    return HighOrderMoment(; settings = settings, w = w, mu = mu,
                           moment = FourthMoment(; deviation = FullDeviation()))
end
"""
    FTLM(; settings::RiskMeasureSettings = RiskMeasureSettings(),
          w::Option{<:ObsWeights} = nothing,
          mu::Option{<:Num_VecNum_VectorScalar} = nothing) -> HighOrderMoment

Alias for the Fourth Lower Moment (FTLM) risk measure, a [`HighOrderMoment`](@ref) with [`FourthMoment`](@ref) and [`DownsideDeviation`](@ref).
"""
function FTLM(; settings::RiskMeasureSettings = RiskMeasureSettings(),
              w::Option{<:ObsWeights} = nothing,
              mu::Option{<:Num_VecNum_VectorScalar} = nothing)::HighOrderMoment
    return HighOrderMoment(; settings = settings, w = w, mu = mu,
                           moment = FourthMoment(; deviation = DownsideDeviation()))
end
"""
    KT(; settings::RiskMeasureSettings = RiskMeasureSettings(),
         w::Option{<:ObsWeights} = nothing,
         mu::Option{<:Num_VecNum_VectorScalar} = nothing,
         ve::AbstractVarianceEstimator = SimpleVariance(; me = nothing)) -> HighOrderMoment

Alias for the Standardised Fourth Central Moment (KT) risk measure, a [`HighOrderMoment`](@ref) with [`FourthMoment`](@ref), [`FullDeviation`](@ref) and a variance estimator in `ve`. It is the kurtosis of the portfolio returns over the scenarios.
"""
function KT(; settings::RiskMeasureSettings = RiskMeasureSettings(),
            w::Option{<:ObsWeights} = nothing,
            mu::Option{<:Num_VecNum_VectorScalar} = nothing,
            ve::AbstractVarianceEstimator = SimpleVariance(; me = nothing))::HighOrderMoment
    return HighOrderMoment(; settings = settings, w = w, mu = mu,
                           moment = FourthMoment(; deviation = FullDeviation()), ve = ve)
end
"""
    SKT(; settings::RiskMeasureSettings = RiskMeasureSettings(),
          w::Option{<:ObsWeights} = nothing,
          mu::Option{<:Num_VecNum_VectorScalar} = nothing,
          ve::AbstractVarianceEstimator = SimpleVariance(; me = nothing)) -> HighOrderMoment

Alias for the Standardised Fourth Lower Moment (SKT) risk measure, a [`HighOrderMoment`](@ref) with [`FourthMoment`](@ref), [`DownsideDeviation`](@ref) and a variance estimator in `ve`. It is the semi-kurtosis of the portfolio returns over the scenarios.
"""
function SKT(; settings::RiskMeasureSettings = RiskMeasureSettings(),
             w::Option{<:ObsWeights} = nothing,
             mu::Option{<:Num_VecNum_VectorScalar} = nothing,
             ve::AbstractVarianceEstimator = SimpleVariance(; me = nothing))::HighOrderMoment
    return HighOrderMoment(; settings = settings, w = w, mu = mu,
                           moment = FourthMoment(; deviation = DownsideDeviation()),
                           ve = ve)
end

# ── Risk measures — Value-at-Risk family ──────────────────────────────────────
"""
    WR

Alias for [`WorstRealisation`](@ref).
"""
const WR = WorstRealisation
"""
    VaR

Alias for [`ValueatRisk`](@ref).
"""
const VaR = ValueatRisk
"""
    CVaR

Alias for [`ConditionalValueatRisk`](@ref).
"""
const CVaR = ConditionalValueatRisk
"""
    DRCVaR

Alias for [`DistributionallyRobustConditionalValueatRisk`](@ref).
"""
const DRCVaR = DistributionallyRobustConditionalValueatRisk
"""
    EVaR

Alias for [`EntropicValueatRisk`](@ref).
"""
const EVaR = EntropicValueatRisk
"""
    RLVaR

Alias for [`RelativisticValueatRisk`](@ref).
"""
const RLVaR = RelativisticValueatRisk
"""
    PNVaR

Alias for [`PowerNormValueatRisk`](@ref).
"""
const PNVaR = PowerNormValueatRisk

# ── Risk measures — Value-at-Risk Range family ──────────────────────────────────────
"""
    RG

Alias for [`Range`](@ref).
"""
const RG = Range
"""
    VaR_RG

Alias for [`ValueatRiskRange`](@ref).
"""
const VaR_RG = ValueatRiskRange
"""
    CVaR_RG

Alias for [`ConditionalValueatRiskRange`](@ref).
"""
const CVaR_RG = ConditionalValueatRiskRange
"""
    DRCVaR_RG

Alias for [`DistributionallyRobustConditionalValueatRiskRange`](@ref).
"""
const DRCVaR_RG = DistributionallyRobustConditionalValueatRiskRange
"""
    EVaR_RG

Alias for [`EntropicValueatRiskRange`](@ref).
"""
const EVaR_RG = EntropicValueatRiskRange
"""
    RLVaR_RG

Alias for [`RelativisticValueatRiskRange`](@ref).
"""
const RLVaR_RG = RelativisticValueatRiskRange
"""
    PNVaR_RG

Alias for [`PowerNormValueatRiskRange`](@ref).
"""
const PNVaR_RG = PowerNormValueatRiskRange
"""
    GVaR_RG

Alias for [`GenericValueatRiskRange`](@ref).
"""
const GVaR_RG = GenericValueatRiskRange

# ── Risk measures — Drawdown-at-Risk family ──────────────────────────────────────
"""
    DaR

Alias for [`DrawdownatRisk`](@ref).
"""
const DaR = DrawdownatRisk
"""
    CDaR

Alias for [`ConditionalDrawdownatRisk`](@ref).
"""
const CDaR = ConditionalDrawdownatRisk
"""
    DRCDaR

Alias for [`DistributionallyRobustConditionalDrawdownatRisk`](@ref).
"""
const DRCDaR = DistributionallyRobustConditionalDrawdownatRisk
"""
    EDaR

Alias for [`EntropicDrawdownatRisk`](@ref).
"""
const EDaR = EntropicDrawdownatRisk
"""
    RLDaR

Alias for [`RelativisticDrawdownatRisk`](@ref).
"""
const RLDaR = RelativisticDrawdownatRisk
"""
    PNDaR

Alias for [`PowerNormDrawdownatRisk`](@ref).
"""
const PNDaR = PowerNormDrawdownatRisk

"""
    R_DaR

Alias for [`RelativeDrawdownatRisk`](@ref).
"""
const R_DaR = RelativeDrawdownatRisk
"""
    R_CDaR

Alias for [`RelativeConditionalDrawdownatRisk`](@ref).
"""
const R_CDaR = RelativeConditionalDrawdownatRisk
"""
    R_EDaR

Alias for [`RelativeEntropicDrawdownatRisk`](@ref).
"""
const R_EDaR = RelativeEntropicDrawdownatRisk
"""
    R_RLDaR

Alias for [`RelativeRelativisticDrawdownatRisk`](@ref).
"""
const R_RLDaR = RelativeRelativisticDrawdownatRisk
"""
    R_PNDaR

Alias for [`RelativePowerNormDrawdownatRisk`](@ref).
"""
const R_PNDaR = RelativePowerNormDrawdownatRisk

# ── Risk measures — Ordered Weights Array family ──────────────────────────────────────
"""
    OWA

Alias for [`OrderedWeightsArray`](@ref).
"""
const OWA = OrderedWeightsArray

"""
    OWA_GMD(; settings::RiskMeasureSettings = RiskMeasureSettings(),
              w::Option{<:ObsWeights} = nothing,
              formulation::AbstractOrderedWeightsArrayFormulation = ApproximateOrderedWeightsArray()) -> OrderedWeightsArray

Alias for the Gini Mean Difference (GMD) [`OrderedWeightsArray`](@ref) risk measure with [`owa_gmd`](@ref) weights.
"""
function OWA_GMD(; settings::RiskMeasureSettings = RiskMeasureSettings(),
                 w::Option{<:ObsWeights} = nothing,
                 formulation::AbstractOrderedWeightsArrayFormulation = ApproximateOrderedWeightsArray())
    return OrderedWeightsArray(; settings = settings, owa = owa_gmd, w = w,
                               formulation = formulation)
end
"""
    OWA_CVaR(; settings::RiskMeasureSettings = RiskMeasureSettings(),
               alpha::Number = 0.05,
               w::Option{<:ObsWeights} = nothing,
               formulation::AbstractOrderedWeightsArrayFormulation = ApproximateOrderedWeightsArray()) -> OrderedWeightsArray

Alias for the Conditional Value at Risk (CVaR) [`OrderedWeightsArray`](@ref) risk measure with [`OrderedWeightsArrayConditionalValueatRisk`](@ref) weights at significance level `alpha`.
"""
function OWA_CVaR(; settings::RiskMeasureSettings = RiskMeasureSettings(),
                  alpha::Number = 0.05, w::Option{<:ObsWeights} = nothing,
                  formulation::AbstractOrderedWeightsArrayFormulation = ApproximateOrderedWeightsArray())
    return OrderedWeightsArray(; settings = settings,
                               owa = OrderedWeightsArrayConditionalValueatRisk(;
                                                                               alpha = alpha),
                               w = w, formulation = formulation)
end
"""
    OWA_TG(; settings::RiskMeasureSettings = RiskMeasureSettings(),
             alpha_i::Number = 1e-4,
             alpha::Number = 0.05,
             a_sim::Integer = 100,
             w::Option{<:ObsWeights} = nothing,
             formulation::AbstractOrderedWeightsArrayFormulation = ApproximateOrderedWeightsArray()) -> OrderedWeightsArray

Alias for the Tail Gini (TG) [`OrderedWeightsArray`](@ref) risk measure with [`OrderedWeightsArrayTailGini`](@ref) weights.
"""
function OWA_TG(; settings::RiskMeasureSettings = RiskMeasureSettings(),
                alpha_i::Number = 1e-4, alpha::Number = 0.05, a_sim::Integer = 100,
                w::Option{<:ObsWeights} = nothing,
                formulation::AbstractOrderedWeightsArrayFormulation = ApproximateOrderedWeightsArray())
    return OrderedWeightsArray(; settings = settings,
                               owa = OrderedWeightsArrayTailGini(; alpha_i = alpha_i,
                                                                 alpha = alpha,
                                                                 a_sim = a_sim), w = w,
                               formulation = formulation)
end
"""
    OWA_WR(; settings::RiskMeasureSettings = RiskMeasureSettings(),
             w::Option{<:ObsWeights} = nothing,
             formulation::AbstractOrderedWeightsArrayFormulation = ApproximateOrderedWeightsArray()) -> OrderedWeightsArray

Alias for the Worst Realisation (WR) [`OrderedWeightsArray`](@ref) risk measure with [`owa_wr`](@ref) weights.
"""
function OWA_WR(; settings::RiskMeasureSettings = RiskMeasureSettings(),
                w::Option{<:ObsWeights} = nothing,
                formulation::AbstractOrderedWeightsArrayFormulation = ApproximateOrderedWeightsArray())
    return OrderedWeightsArray(; settings = settings, owa = owa_wr, w = w,
                               formulation = formulation)
end
"""
    OWA_RG(; settings::RiskMeasureSettings = RiskMeasureSettings(),
             w::Option{<:ObsWeights} = nothing,
             formulation::AbstractOrderedWeightsArrayFormulation = ApproximateOrderedWeightsArray()) -> OrderedWeightsArrayRange

Alias for the Range (RG) [`OrderedWeightsArrayRange`](@ref) risk measure, with [`owa_wr`](@ref) weights in the loss tail and their reversal in the gain tail. Its value is that of [`owa_rg`](@ref).
"""
function OWA_RG(; settings::RiskMeasureSettings = RiskMeasureSettings(),
                w::Option{<:ObsWeights} = nothing,
                formulation::AbstractOrderedWeightsArrayFormulation = ApproximateOrderedWeightsArray())
    return OrderedWeightsArrayRange(; settings = settings, owa_lo = owa_wr, w = w,
                                    formulation = formulation)
end
"""
    OWA_CVaR_RG(; settings::RiskMeasureSettings = RiskMeasureSettings(),
                  alpha::Number = 0.05,
                  beta::Number = alpha,
                  w::Option{<:ObsWeights} = nothing,
                  formulation::AbstractOrderedWeightsArrayFormulation = ApproximateOrderedWeightsArray()) -> OrderedWeightsArrayRange

Alias for the Conditional Value at Risk Range (CVaR RG) [`OrderedWeightsArrayRange`](@ref) risk measure, with [`OrderedWeightsArrayConditionalValueatRisk`](@ref) weights at `alpha` in the loss tail and the reversed weights at `beta` in the gain tail. Its value is that of [`owa_cvar_rg`](@ref).
"""
function OWA_CVaR_RG(; settings::RiskMeasureSettings = RiskMeasureSettings(),
                     alpha::Number = 0.05, beta::Number = alpha,
                     w::Option{<:ObsWeights} = nothing,
                     formulation::AbstractOrderedWeightsArrayFormulation = ApproximateOrderedWeightsArray())
    return OrderedWeightsArrayRange(; settings = settings,
                                    owa_lo = OrderedWeightsArrayConditionalValueatRisk(;
                                                                                       alpha = alpha),
                                    owa_hi = reverse ∘
                                             OrderedWeightsArrayConditionalValueatRisk(;
                                                                                       alpha = beta),
                                    w = w, formulation = formulation)
end
"""
    OWA_TG_RG(; settings::RiskMeasureSettings = RiskMeasureSettings(),
                alpha_i::Number = 1e-4,
                alpha::Number = 0.05,
                a_sim::Integer = 100,
                beta_i::Number = alpha_i,
                beta::Number = alpha,
                b_sim::Integer = a_sim,
                w::Option{<:ObsWeights} = nothing,
                formulation::AbstractOrderedWeightsArrayFormulation = ApproximateOrderedWeightsArray()) -> OrderedWeightsArrayRange

Alias for the Tail Gini Range (TG RG) [`OrderedWeightsArrayRange`](@ref) risk measure, with [`OrderedWeightsArrayTailGini`](@ref) weights at `alpha_i`, `alpha` and `a_sim` in the loss tail and the reversed weights at `beta_i`, `beta` and `b_sim` in the gain tail. Its value is that of [`owa_tg_rg`](@ref).
"""
function OWA_TG_RG(; settings::RiskMeasureSettings = RiskMeasureSettings(),
                   alpha_i::Number = 1e-4, alpha::Number = 0.05, a_sim::Integer = 100,
                   beta_i::Number = alpha_i, beta::Number = alpha, b_sim::Integer = a_sim,
                   w::Option{<:ObsWeights} = nothing,
                   formulation::AbstractOrderedWeightsArrayFormulation = ApproximateOrderedWeightsArray())
    return OrderedWeightsArrayRange(; settings = settings,
                                    owa_lo = OrderedWeightsArrayTailGini(;
                                                                         alpha_i = alpha_i,
                                                                         alpha = alpha,
                                                                         a_sim = a_sim),
                                    owa_hi = reverse ∘
                                             OrderedWeightsArrayTailGini(; alpha_i = beta_i,
                                                                         alpha = beta,
                                                                         a_sim = b_sim),
                                    w = w, formulation = formulation)
end
"""
    OWA_LMoment(; settings::RiskMeasureSettings = RiskMeasureSettings(),
                  weighting::AbstractOrderedWeightsArrayEstimator = NormalisedConstantRelativeRiskAversion(),
                  k::Integer = 2,
                  fractional_count::AbstractFractionalCountRule = NeighbourMeanCount(),
                  w::Option{<:ObsWeights} = nothing,
                  formulation::AbstractOrderedWeightsArrayFormulation = ApproximateOrderedWeightsArray()) -> OrderedWeightsArray

Alias for the L-Moment [`OrderedWeightsArray`](@ref) risk measure with [`LinearMoment`](@ref) weights of order `k`. `fractional_count` is the rule for a count of observations that is not whole.
"""
function OWA_LMoment(; settings::RiskMeasureSettings = RiskMeasureSettings(),
                     weighting::AbstractOrderedWeightsArrayEstimator = NormalisedConstantRelativeRiskAversion(),
                     k::Integer = 2,
                     fractional_count::AbstractFractionalCountRule = NeighbourMeanCount(),
                     w::Option{<:ObsWeights} = nothing,
                     formulation::AbstractOrderedWeightsArrayFormulation = ApproximateOrderedWeightsArray())
    return OrderedWeightsArray(; settings = settings,
                               owa = LinearMoment(; weighting = weighting, k = k,
                                                  fractional_count = fractional_count),
                               w = w, formulation = formulation)
end

# ── Risk measures — Drawdown family ──────────────────────────────────────
"""
    ADD

Alias for [`AverageDrawdown`](@ref).
"""
const ADD = AverageDrawdown
"""
    R_ADD

Alias for [`RelativeAverageDrawdown`](@ref).
"""
const R_ADD = RelativeAverageDrawdown
"""
    UCI

Alias for [`UlcerIndex`](@ref).
"""
const UCI = UlcerIndex
"""
    R_UCI

Alias for [`RelativeUlcerIndex`](@ref).
"""
const R_UCI = RelativeUlcerIndex
"""
    MDD

Alias for [`MaximumDrawdown`](@ref).
"""
const MDD = MaximumDrawdown
"""
    R_MDD

Alias for [`RelativeMaximumDrawdown`](@ref).
"""
const R_MDD = RelativeMaximumDrawdown

# ── Risk measures — Nonlinear relationships ──────────────────────────────────────
"""
    BDVariance

Alias for [`BrownianDistanceVariance`](@ref).
"""
const BDVariance = BrownianDistanceVariance

# ── Risk measures — Tracking and turnover ──────────────────────────────────────
"""
    TrRM

Alias for [`TrackingRiskMeasure`](@ref).
"""
const TrRM = TrackingRiskMeasure
"""
    RkTrRM

Alias for [`RiskTrackingRiskMeasure`](@ref).
"""
const RkTrRM = RiskTrackingRiskMeasure
"""
    TnRM

Alias for [`TurnoverRiskMeasure`](@ref).
"""
const TnRM = TurnoverRiskMeasure

# ── Risk measures — Higher-order moments ──────────────────────────────────────
"""
    VSK

Alias for [`VarianceSkewKurtosis`](@ref).
"""
const VSK = VarianceSkewKurtosis

# ── Risk measures — Performance risk measures ──────────────────────────────────────
"""
    NonOptRkRatio

Alias for [`NonOptimisationRiskRatio`](@ref).
"""
const NonOptRkRatio = NonOptimisationRiskRatio

# ── Risk measures — Settings ──────────────────────────────────────
"""
    RkSet

Alias for [`RiskMeasureSettings`](@ref).
"""
const RkSet = RiskMeasureSettings
"""
    HRkSet

Alias for [`HierarchicalRiskMeasureSettings`](@ref).
"""
const HRkSet = HierarchicalRiskMeasureSettings

# ── Moments ──────────────────────────────────────

"""
    SmER

Alias for [`SimpleExpectedReturns`](@ref).
"""
const SmER = SimpleExpectedReturns
"""
    GCov

Alias for [`GeneralCovariance`](@ref).
"""
const GCov = GeneralCovariance
"""
    FMoment

Alias for [`FullDeviation`](@ref).
"""
const FMoment = FullDeviation
"""
    SMoment

Alias for [`DownsideDeviation`](@ref).
"""
const SMoment = DownsideDeviation
"""
    Cov

Alias for [`Covariance`](@ref).
"""
const Cov = Covariance
"""
    SVar

Alias for [`SimpleVariance`](@ref).
"""
const SVar = SimpleVariance
"""
    G0

Alias for [`Gerber0`](@ref).
"""
const G0 = Gerber0
"""
    G1

Alias for [`Gerber1`](@ref).
"""
const G1 = Gerber1
"""
    G2

Alias for [`Gerber2`](@ref).
"""
const G2 = Gerber2
"""
    GerberCov

Alias for [`GerberCovariance`](@ref).
"""
const GerberCov = GerberCovariance
"""
    SBCov

Alias for [`SmythBrobyCovariance`](@ref).
"""
const SBCov = SmythBrobyCovariance
"""
    SB0

Alias for [`SmythBroby0`](@ref).
"""
const SB0 = SmythBroby0
"""
    SB1

Alias for [`SmythBroby1`](@ref).
"""
const SB1 = SmythBroby1
"""
    SB2

Alias for [`SmythBroby2`](@ref).
"""
const SB2 = SmythBroby2
"""
    SBG0

Alias for [`SmythBrobyGerber0`](@ref).
"""
const SBG0 = SmythBrobyGerber0
"""
    SBG1

Alias for [`SmythBrobyGerber1`](@ref).
"""
const SBG1 = SmythBrobyGerber1
"""
    SBG2

Alias for [`SmythBrobyGerber2`](@ref).
"""
const SBG2 = SmythBrobyGerber2
"""
    SBC0

Alias for [`SmythBrobyCount0`](@ref).
"""
const SBC0 = SmythBrobyCount0
"""
    SBC1

Alias for [`SmythBrobyCount1`](@ref).
"""
const SBC1 = SmythBrobyCount1
"""
    SBC2

Alias for [`SmythBrobyCount2`](@ref).
"""
const SBC2 = SmythBrobyCount2
"""
    DCov

Alias for [`DistanceCovariance`](@ref).
"""
const DCov = DistanceCovariance
"""
    LTDCov

Alias for [`LowerTailDependenceCovariance`](@ref).
"""
const LTDCov = LowerTailDependenceCovariance
"""
    KCov

Alias for [`KendallCovariance`](@ref).
"""
const KCov = KendallCovariance
"""
    SCov

Alias for [`SpearmanCovariance`](@ref).
"""
const SCov = SpearmanCovariance
"""
    MICov

Alias for [`MutualInformationCovariance`](@ref).
"""
const MICov = MutualInformationCovariance
"""
    DnCov

Alias for [`DenoiseCovariance`](@ref).
"""
const DnCov = DenoiseCovariance
"""
    DtCov

Alias for [`DetoneCovariance`](@ref).
"""
const DtCov = DetoneCovariance
"""
    PrCov

Alias for [`ProcessedCovariance`](@ref).
"""
const PrCov = ProcessedCovariance
"""
    POCov

Alias for [`PortfolioOptimisersCovariance`](@ref).
"""
const POCov = PortfolioOptimisersCovariance
"""
    ShER

Alias for [`ShrunkExpectedReturns`](@ref).
"""
const ShER = ShrunkExpectedReturns
"""
    GM

Alias for [`GrandMean`](@ref).
"""
const GM = GrandMean
"""
    VW

Alias for [`VolatilityWeighted`](@ref).
"""
const VW = VolatilityWeighted
"""
    MSE

Alias for [`MeanSquaredError`](@ref).
"""
const MSE = MeanSquaredError
"""
    JS

Alias for [`JamesStein`](@ref).
"""
const JS = JamesStein
"""
    BS

Alias for [`BayesStein`](@ref).
"""
const BS = BayesStein
"""
    BOP

Alias for [`BodnarOkhrinParolya`](@ref).
"""
const BOP = BodnarOkhrinParolya
"""
    EqER

Alias for [`EquilibriumExpectedReturns`](@ref).
"""
const EqER = EquilibriumExpectedReturns
"""
    ExER

Alias for [`ExcessExpectedReturns`](@ref).
"""
const ExER = ExcessExpectedReturns
"""
    CoSk

Alias for [`Coskewness`](@ref).
"""
const CoSk = Coskewness
"""
    CoKt

Alias for [`Cokurtosis`](@ref).
"""
const CoKt = Cokurtosis
"""
    LinMod

Alias for [`LinearModel`](@ref).
"""
const LinMod = LinearModel
"""
    GLinMod

Alias for [`GeneralisedLinearModel`](@ref).
"""
const GLinMod = GeneralisedLinearModel
"""
    MCDCov

Alias for [`MinimumCovarianceDeterminant`](@ref).
"""
const MCDCov = MinimumCovarianceDeterminant
"""
    MCDReweighting

Alias for [`MinimumCovarianceDeterminantReweighting`](@ref).
"""
const MCDReweighting = MinimumCovarianceDeterminantReweighting
"""
    MCDSmallSampleCorrection

Alias for [`MinimumCovarianceDeterminantSmallSampleCorrection`](@ref).
"""
const MCDSmallSampleCorrection = MinimumCovarianceDeterminantSmallSampleCorrection
"""
    MCDShrinkage

Alias for [`MinimumCovarianceDeterminantShrinkage`](@ref).
"""
const MCDShrinkage = MinimumCovarianceDeterminantShrinkage

# ── Descriptors ──────────────────────────────────────
"""
    EWMean

Alias for [`ExpWeightedMean`](@ref).
"""
const EWMean = ExpWeightedMean
"""
    EWVolumeRatio

Alias for [`ExpWeightedVolumeRatio`](@ref).
"""
const EWVolumeRatio = ExpWeightedVolumeRatio
"""
    EWVolatility

Alias for [`ExpWeightedVolatility`](@ref).
"""
const EWVolatility = ExpWeightedVolatility
"""
    EWResidualVolatility

Alias for [`ExpWeightedResidualVolatility`](@ref).
"""
const EWResidualVolatility = ExpWeightedResidualVolatility
"""
    EWBeta

Alias for [`ExpWeightedBeta`](@ref).
"""
const EWBeta = ExpWeightedBeta
"""
    EWMacroSensitivity

Alias for [`ExpWeightedMacroSensitivity`](@ref).
"""
const EWMacroSensitivity = ExpWeightedMacroSensitivity
"""
    EWDownsideBeta

Alias for [`ExpWeightedDownsideBeta`](@ref).
"""
const EWDownsideBeta = ExpWeightedDownsideBeta
"""
    EWMomentum

Alias for [`ExpWeightedMomentum`](@ref).
"""
const EWMomentum = ExpWeightedMomentum
"""
    EWShareTurnover

Alias for [`ExpWeightedShareTurnover`](@ref).
"""
const EWShareTurnover = ExpWeightedShareTurnover
"""
    EWAmihudIlliquidity

Alias for [`ExpWeightedAmihudIlliquidity`](@ref).
"""
const EWAmihudIlliquidity = ExpWeightedAmihudIlliquidity
"""
    EWDownsideVolatility

Alias for [`ExpWeightedDownsideVolatility`](@ref).
"""
const EWDownsideVolatility = ExpWeightedDownsideVolatility
"""
    EWResidualDownsideVolatility

Alias for [`ExpWeightedResidualDownsideVolatility`](@ref).
"""
const EWResidualDownsideVolatility = ExpWeightedResidualDownsideVolatility
"""
    EWMarketBeta

Alias for [`ExpWeightedMarketBeta`](@ref).
"""
const EWMarketBeta = ExpWeightedMarketBeta

# ── Forecast evaluation ──────────────────────────────────────
"""
    ICSummaryResult

Alias for [`InformationCoefficientSummaryResult`](@ref).
"""
const ICSummaryResult = InformationCoefficientSummaryResult
"""
    ForecastICSummaryResult

Alias for [`ForecastInformationCoefficientSummaryResult`](@ref).
"""
const ForecastICSummaryResult = ForecastInformationCoefficientSummaryResult
"""
    ExposureICSummaryResult

Alias for [`ExposureInformationCoefficientSummaryResult`](@ref).
"""
const ExposureICSummaryResult = ExposureInformationCoefficientSummaryResult

# ── Filters ──────────────────────────────────────
"""
    ZeroVarianceFilter(; tol::Number = 1e-12) -> ScoreSelector

Alias for the zero-variance asset selector, a [`ScoreSelector`](@ref) that scores with [`SCM`](@ref) and selects with a [`ThresholdRule`](@ref).

It keeps the assets whose second central moment strictly exceeds `tol`, so it drops constant
and near-constant columns before they reach a prior or an optimiser. A
[`ThresholdRule`](@ref) includes its bound, so the filter passes the smallest float above `tol`, and
`tol = 0` still drops an exactly-constant asset. An integer and a rational `tol` are exact.

It scores with `SCM()` and not with [`Variance`](@ref). `Variance` is a [`WeightsInput`](@ref)
risk measure whose functor takes portfolio weights, so it cannot score the return series of one
asset.

# Validation

  - `tol >= 0`.
"""
function ZeroVarianceFilter(; tol::Number = 1e-12)::ScoreSelector
    @argcheck(tol >= zero(tol),
              DomainError(tol, "the tolerance of a ZeroVarianceFilter must be >= 0"))
    # An `Integer` and a `Rational` have no next float, so the bound is taken in the float of
    # `tol`. That float is the bound itself when it rounds up.
    lb = float(tol)
    lb = lb > tol ? lb : nextfloat(lb)
    return ScoreSelector(; score = SCM(), rule = ThresholdRule(; lb = lb))
end

# ── Distances ──────────────────────────────────────
"""
    WalkDistance(;
        ng::Option{<:Union{AbstractString, GraphUnion, AbstractVector}} = nothing,
        sep::HopCount = HopCount(; n = CountOf(2)),
        decay::Option{<:AbstractSeparationDecayAlgorithm} = ExponentialDecay(; rate = log(2)),
        dir::AbstractEdgeDirection = OutEdges(),
        nrm::Option{<:AbstractEdgeNormalisation} = WeightShare(),
        wgt::Option{<:AbstractEdgeWeightRule} = nothing,
        self::Bool = false,
        metric::Distances.SemiMetric = OrthantChordDistance()
    ) -> FeatureDistance

Alias for the distance between the Walk Profiles of the assets over an Exogenous Graph, a [`FeatureDistance`](@ref) that holds a [`WalkProfilePanel`](@ref).

It returns `FeatureDistance(; ape = WalkProfilePanel(; ng, sep, decay, dir, nrm, wgt, self), metric)`, and [`default_similarity`](@ref) gives the similarity of `metric`. The keywords of the walk are the fields of [`WalkProfilePanel`](@ref), so `ng` takes a [`GraphUnion`](@ref) too. The default [`OrthantChordDistance`](@ref) is the chord on the non-negative orthant, where each cosine of two profiles lies. A user who needs `sel`, `strict` or the `prefix` of the fields writes the full form.

# Validation

  - The rules of [`WalkProfilePanel`](@ref).
"""
function WalkDistance(;
                      ng::Option{<:Union{AbstractString, GraphUnion, AbstractVector}} = nothing,
                      sep::HopCount = HopCount(; n = CountOf(2)),
                      decay::Option{<:AbstractSeparationDecayAlgorithm} = ExponentialDecay(;
                                                                                           rate = log(2)),
                      dir::AbstractEdgeDirection = OutEdges(),
                      nrm::Option{<:AbstractEdgeNormalisation} = WeightShare(),
                      wgt::Option{<:AbstractEdgeWeightRule} = nothing, self::Bool = false,
                      metric::Distances.SemiMetric = OrthantChordDistance())::FeatureDistance
    return FeatureDistance(;
                           ape = WalkProfilePanel(; ng = ng, sep = sep, decay = decay,
                                                  dir = dir, nrm = nrm, wgt = wgt,
                                                  self = self), metric = metric)
end
"""
    TTS

Alias for [`TrainTestSplit`](@ref).
"""
const TTS = TrainTestSplit

# ── Constraints ──────────────────────────────────────
"""
    LCE

Alias for [`LinearConstraintEstimator`](@ref).
"""
const LCE = LinearConstraintEstimator
"""
    ECE

Alias for [`ExposureConstraintEstimator`](@ref).
"""
const ECE = ExposureConstraintEstimator
"""
    WBE

Alias for [`WeightBoundsEstimator`](@ref).
"""
const WBE = WeightBoundsEstimator
"""
    L2Reg

Alias for [`L2Regularisation`](@ref).
"""
const L2Reg = L2Regularisation
"""
    LpReg

Alias for [`LpRegularisation`](@ref).
"""
const LpReg = LpRegularisation

# ── Optimisers ──────────────────────────────────────
"""
    JuMPOpt

Alias for [`JuMPOptimiser`](@ref).
"""
const JuMPOpt = JuMPOptimiser
"""
    HOpt

Alias for [`HierarchicalOptimiser`](@ref).
"""
const HOpt = HierarchicalOptimiser

# ── Objectives ──────────────────────────────────────
"""
    MinRk

Alias for [`MinimumRisk`](@ref).
"""
const MinRk = MinimumRisk
"""
    MaxRt

Alias for [`MaximumReturn`](@ref).
"""
const MaxRt = MaximumReturn
"""
    MaxUt

Alias for [`MaximumUtility`](@ref).
"""
const MaxUt = MaximumUtility
"""
    MaxRa

Alias for [`MaximumRatio`](@ref).
"""
const MaxRa = MaximumRatio

export HRP, HERC, SCHRP, NCO, STO, SSR, MR, RB, RRB, FRC, NOC, DAO, GAO, FAI, SD,
       UcVariance, WR, VaR, CVaR, DRCVaR, EVaR, RLVaR, PNVaR, RG, VaR_RG, CVaR_RG,
       DRCVaR_RG, EVaR_RG, RLVaR_RG, PNVaR_RG, GVaR_RG, DaR, CDaR, DRCDaR, EDaR, RLDaR,
       PNDaR, R_DaR, R_CDaR, R_EDaR, R_RLDaR, R_PNDaR, OWA, ADD, R_ADD, UCI, R_UCI, MDD,
       R_MDD, BDVariance, TrRM, RkTrRM, TnRM, VSK, NonOptRkRatio, FLM, MAD, SCM, SLM, ECM,
       ELM, TLM, SSK, FTCM, FTLM, KT, SKT, OWA_GMD, OWA_CVaR, OWA_TG, OWA_WR, OWA_RG,
       OWA_CVaR_RG, OWA_TG_RG, OWA_LMoment, SmER, GCov, FMoment, SMoment, Cov, SVar, G0, G1,
       G2, GerberCov, SBCov, SB0, SB1, SB2, SBG0, SBG1, SBG2, SBC0, SBC1, SBC2, DCov,
       LTDCov, KCov, SCov, MICov, DnCov, DtCov, PrCov, POCov, ShER, GM, VW, MSE, JS, BS,
       BOP, EqER, ExER, CoSk, CoKt, LinMod, GLinMod, MCDCov, MCDReweighting,
       MCDSmallSampleCorrection, MCDShrinkage, EWMean, EWVolumeRatio, EWVolatility,
       EWResidualVolatility, EWBeta, EWMacroSensitivity, EWDownsideBeta, EWMomentum,
       EWShareTurnover, EWAmihudIlliquidity, EWDownsideVolatility,
       EWResidualDownsideVolatility, EWMarketBeta, ICSummaryResult, ForecastICSummaryResult,
       ExposureICSummaryResult, ZeroVarianceFilter, WalkDistance, TTS, LCE, ECE, WBE, RkSet,
       HRkSet, JuMPOpt, HOpt, MinRk, MaxRt, MaxUt, MaxRa, L2Reg, LpReg
