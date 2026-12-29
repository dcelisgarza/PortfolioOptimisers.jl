#=
`code_health/CodeHealth.jl` holds the one parser that every census reads the source text with. The
load sits OUTSIDE the `@testset` on purpose: `include` defines methods, and a method defined inside
one top-level statement is not visible to a call in that same statement. The module wrapper keeps
that module's own names out of the worker module. `test_92_type_name_census.jl` loads it the same
way.
=#
module FieldNameCensusHealth
include(joinpath(@__DIR__, "..", "code_health", "CodeHealth.jl"))
end

@testset "Field name census: a field name says the role of its value (#2882, #2948)" begin
    using PortfolioOptimisers, Test

    #=
    `.github/instructions/julia-source-code.instructions.md` § *A field name says the role of its
    value* owns the rule. #2882 renamed the fields `alg` of about 90 structs, and #2948 renamed
    the other names that state no role. This census stops a new one.

    THE POPULATION. Every field of every struct that a file under `src/` or `ext/` declares, as
    the parser reads it.

    THE NAMES. `flag`, `kind` and `method` have no correct use, so they have no keep list. A name
    that ends in `_alg` has none either: the first part of the name is the role. The other names
    have a correct use, and `KEEP` lists each struct that has it under its reason. A pair of
    fields `x1` and `x2` of an exported struct needs a reason too: a symbol of a paper, a norm or
    an order.

    An entry that names a struct without the field is stale and fails, so each list can only
    shrink on its own.
    =#
    CH = FieldNameCensusHealth.CodeHealth
    PO = PortfolioOptimisers
    root = normpath(joinpath(@__DIR__, ".."))

    REFUSED = Set(["flag", "kind", "method"])
    # Each entry holds the name of the field, the reason, and the structs that have the field for
    # that reason.
    #! format: off
    KEEP = [
        ("alg", "the members compute the same quantity by another procedure", """
            ElasticNet GraphicalLassoCovariance JuMPEntropyPooling
            MinimumCovarianceDeterminant OptimEntropyPooling PositiveDefinite SCovariance
            ShortTermSparsePortfolio WildBootstrapMeanTest"""),
        ("alg", "\"clustering algorithm\" is the term of the field", """
            ClustersEstimator NetworkClustersEstimator"""),
        ("args", "the struct forwards them to one external function", """
            BetweennessCentrality BoruvkaTree ClosenessCentrality
            ConditionalValueatRiskEntropyPooling Denoise DistanceCovariance DistanceDistance
            EntropicValueatRiskView GeneralisedLinearModel Knuth KruskalTree
            OptimEntropyPooling PrimTree RelativisticValueatRiskView
            SequentialEntropicValueatRiskViewConstraint
            SequentialRelativisticValueatRiskViewConstraint StressCentrality"""),
        ("kwargs", "the struct forwards them to one external function", """
            BetweennessCentrality BoruvkaTree ClosenessCentrality
            ConditionalValueatRiskEntropyPooling DegreeCentrality Denoise DistanceCovariance
            DistanceDistance EntropicValueatRiskView GeneralisedLinearModel KMeansAlgorithm
            Knuth KruskalTree LinearModel OptimEntropyPooling PCA PPCA PositiveDefinite
            RelativisticValueatRiskView SequentialEntropicValueatRiskViewConstraint
            SequentialRelativisticValueatRiskViewConstraint StressCentrality"""),
        ("kwargs", "empty, because `Graphs.prim_mst` takes no keyword; the other two trees forward it",
         "PrimTree"),
        ("kwargs", "they go to `isapprox`", "Fees FeesEstimator"),
        ("kwargs", "the keywords of the call of an inner fit", """
            GraphicalLassoSample SharedRowSample"""),
        ("val", "the one payload of a type that names it", """
            BackwardPanelFill ConstantPanelFill CountOf CustomValueExpectedReturns
            ForwardPanelFill FractionOf L2Regularisation LinearConstraintEstimator LotUnit
            LotUnitEstimator LpRegularisation RiskBudget RiskBudgetEstimator
            ScoreWeightBounds Threshold ThresholdEstimator TimeDependent Turnover
            TurnoverEstimator VarianceRatioConstants"""),
        ("v", "the vector of a `VectorScalar`", "VectorScalar"),
        ("v", "a value or a symbol inside a private struct", """
            CrossSectionalLoopBuffers OptimisticMirrorDescentState ReportCell SplitValues
            WindowStatistics"""),
        ("v", "a symbol of the formula, in a struct that a user's own algorithm reads", """
            ElasticNetProblem GradientAverageState ShrinkageLaw"""),
        ("x", "the loss series of a view constraint", """
            ConicEntropicValueatRiskViewConstraint
            ConicRelativisticValueatRiskViewConstraint GridEntropicValueatRiskViewConstraint
            GridRelativisticValueatRiskViewConstraint
            IntegerConditionalValueatRiskViewConstraint
            LinearConditionalValueatRiskViewConstraint"""),
        ("x", "the axis of a plot or of a lattice", """
            CovariancePlotSeries EstimatedBiasLattice"""),
        ("x", "the value that a private struct wraps", "MarkedRelatives SpareArrays"),
        ("p", "the order of a norm", """
            ApproximateOrderedWeightsArray BudgetedHindsightPath CalibrationContext LpNorm
            LpRegularisation NormBallUncertaintySet NormBallUncertaintySetAlgorithm
            PowerNormDrawdownatRisk PowerNormValueatRisk RelativePowerNormDrawdownatRisk"""),
        ("p", "an exponent", """
            BlendedInverseVarianceWeights MarketCapWeights PowerBlend PowerSubsetSize"""),
        ("p", "the symbol of the formula, for a moment of order `2p`", "EvenMoment"),
        ("p", "a vector of probabilities or of expert weights in a private struct", """
            ExpertMixtureState FollowTheLeadingHistoryState RobustTailDual"""),
        ("p", "the products of the columns with a residual in a private struct", """
            LassoPathLine"""),
    ]
    #! format: on
    PAIRS = Dict("AdaptiveMomentGradient" => "`gamma1` and `gamma2`, the decay rates of the source",
                 "ConstraintBlock" => "the L1 and the L2 norm",
                 "DoubleBootstrapResult" => "the errors of type 1 and of type 2",
                 "FullGerberIQ" => "`n1` to `n21` and the `d` constants, the symbols of the source",
                 "PartialGerberIQ" => "`n1` to `n10`, the symbols of the source",
                 "ResolvedConstraintBlock" => "as `ConstraintBlock`",
                 "SmythBrobyCovariance" => "`c1` to `c3`, the constants of the source")

    field_name(x) = nothing
    field_name(x::Symbol) = String(x)
    function field_name(x::Expr)
        if x.head in (:(::), :(<:), :const, :atomic)
            return field_name(x.args[1])
        elseif x.head === :macrocall
            return field_name(x.args[end])
        end
        return nothing
    end
    function struct_fields!(out, tree)
        CH.walk_ast(tree) do e
            if e isa Expr && e.head === :struct
                fs = [f for f in map(field_name, e.args[3].args) if !isnothing(f)]
                out[CH.defname(e.args[2])] = fs
            end
            return nothing
        end
        return out
    end

    refused(f) = f in REFUSED || endswith(f, "_alg")
    pairs_of(fs) = sort!([chop(f)
                          for f in fs if endswith(f, "1") && string(chop(f), "2") in fs])

    @testset "the census can fail" begin
        tree = Meta.parseall("""
                             \"\"\"
                             A documented struct.
                             \"\"\"
                             @concrete struct Fails <: AbstractAlgorithm
                                 "Its flag."
                                 flag
                                 @fprop ratio_alg
                                 c1::Int
                                 c2
                                 Fails(flag, r, c1, c2) = new{typeof(flag)}(flag, r, c1, c2)
                             end
                             """)
        fs = struct_fields!(Dict{String, Vector{String}}(), tree)["Fails"]
        @test fs == ["flag", "ratio_alg", "c1", "c2"]
        @test filter(refused, fs) == ["flag", "ratio_alg"]
        @test pairs_of(fs) == ["c"]
        @test !refused("algorithm")
    end

    fields = Dict{String, Vector{String}}()
    for f in CH.source_files(; root = root)
        struct_fields!(fields, CH.parse_file(f; root = root))
    end
    @test length(fields) > 900

    @testset "no field has a name that states no role" begin
        offenders = sort!([string(s, ".", f) for (s, fs) in fields
                           for f in fs if refused(f)])
        if !isempty(offenders)
            @warn """$(length(offenders)) field(s) have a name that states no role. Give the
                     field the name of what its value does in the struct: `deviation`, `norm`,
                     `formulation`, `rule`.""" offenders
        end
        @test offenders == String[]
    end

    @testset "a generic name is on the keep list" for name in unique(first.(KEEP))
        found = sort!([s for (s, fs) in fields if name in fs])
        kept = sort!(String[s for (n, _, structs) in KEEP if n == name
                            for s in split(structs)])
        added, stale = setdiff(found, kept), setdiff(kept, found)
        if !isempty(added)
            @warn """$(length(added)) struct(s) have a field `$name` and no entry in `KEEP`. Name
                     the role of the value, or add the struct under a reason.""" added
        end
        @test (name, added) == (name, String[])
        @test (name, stale) == (name, String[])
        @test allunique(kept)
    end

    @testset "a numbered pair of an exported struct has a reason" begin
        exported(s) = Base.isexported(PO, Symbol(s))
        found = sort!([s for (s, fs) in fields if exported(s) && !isempty(pairs_of(fs))])
        added = setdiff(found, keys(PAIRS))
        if !isempty(added)
            @warn """$(length(added)) exported struct(s) have two fields `x1` and `x2`. Name the
                     role of each, or give the reason in `PAIRS`.""" added
        end
        @test added == String[]
        @test sort!(collect(setdiff(keys(PAIRS), found))) == String[]
    end

    @testset "a reason that names a fact of the source is true" begin
        public_structs = [(n, s)
                          for (n, reason, structs) in KEEP
                          if occursin("private struct", reason)
                          for s in split(structs) if Base.ispublic(PO, Symbol(s))]
        @test isempty(public_structs)
        # A numbered name in the reason of a pair is a field of that struct.
        no_field = [(s, m[1]) for (s, reason) in PAIRS
                    for m in eachmatch(r"`([a-z]+\d+)`", reason)
                    if !(m[1] in get(fields, s, String[]))]
        @test isempty(no_field)
    end
end
