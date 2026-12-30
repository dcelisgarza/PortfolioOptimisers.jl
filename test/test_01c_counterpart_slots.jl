# `SameAsCounterpart` keeps a slot equal to its counterpart. The rule is an option: a default that names
# another slot stays a copy of the construction, so a lens on one slot leaves the other. With the rule, an
# estimator that a lens rebuilds equals, in every result, a new symmetric one.
using PortfolioOptimisers, Accessors, Clarabel, JuMP, Statistics, Test
@testset "A slot that follows its counterpart" begin
    PO = PortfolioOptimisers
    same = SameAsCounterpart()
    rng = StableRNG(3230)
    X = randn(rng, 120, 6) .* 0.01 .+ 0.0004
    nx = ["A$i" for i in axes(X, 2)]
    rd = ReturnsResult(; nx = nx, X = X)
    pr = prior(EmpiricalPrior(), rd)
    w = fill(1 / 6, 6)
    x = X * w
    wo = pweights(range(1, 2; length = 120))
    @testset "Range measures" begin
        # The slots of each pair, the measure, and a value for a slot of the pair.
        ab = (:alpha => 0.11, :beta => 0.11)
        cases = [(ValueatRiskRange, [ab]), (ConditionalValueatRiskRange, [ab]),
                 (EntropicValueatRiskRange, [ab]),
                 (RelativisticValueatRiskRange, [ab, (:kappa_a => 0.4, :kappa_b => 0.4)]),
                 (PowerNormValueatRiskRange, [ab, (:p_a => 3.0, :p_b => 3.0)]),
                 (DistributionallyRobustConditionalValueatRiskRange,
                  [ab, (:l_a => 1.5, :l_b => 1.5), (:r_a => 0.03, :r_b => 0.03)]),
                 ((; kwargs...) -> ValueatRiskRange(;
                                                    formulation = DistributionValueatRisk(;
                                                                                          mu = pr.mu,
                                                                                          sigma = pr.sigma),
                                                    kwargs...), [ab])]
        value(r) = expected_risk(r, w, X)
        tails(r) = collect(values(PO.calibration_slots(r)))
        for (R, pairs) in cases, (lo, hi) in pairs
            (a, va), (b, vb) = lo, hi
            new = R(; a => va, b => vb)
            # The rule in one slot reads the other one, in each direction.
            for r in (R(; a => va, b => same), R(; a => same, b => vb))
                @test value(r) === value(new)
                @test tails(r) == tails(new)
                @test tails(PO.resolve_deferred_quantities(r, pr)) == tails(new)
            end
            # A lens on the stated slot moves both.
            @test value(set(R(; b => same), PropertyLens(a), va)) === value(new)
            # Both slots hold the rule: the defaults of the measure, to the bit.
            both = R(; a => same, b => same)
            @test value(both) === value(R())
            @test tails(both) == tails(R())
            # `counterpart_default` states the number of the keyword default for each slot.
            for s in (a, b)
                @test PO.slot_value(both, Val(s)) === getproperty(R(), s)
            end
            @test value(set(both, PropertyLens(a), va)) === value(new)
            @test value(set(both, PropertyLens(b), vb)) === value(new)
            # The default stays a copy, so a lens on one tail moves that tail alone.
            @test getproperty(set(R(), PropertyLens(a), va), b) == getproperty(R(), b)
            @test (@inferred PO.slot_value(both, Val(:alpha))) == 0.05
        end
        # The weighted conditional measure has a functor of its own.
        @test ConditionalValueatRiskRange(; alpha = 0.1, beta = same, w = wo)(x) ===
              ConditionalValueatRiskRange(; alpha = 0.1, w = wo)(x)
        for R in (EntropicValueatRiskRange, RelativisticValueatRiskRange,
                  PowerNormValueatRiskRange)
            @test PO.worst_case_distribution(R(; alpha = 0.1, beta = same), x) ==
                  PO.worst_case_distribution(R(; alpha = 0.1), x)
        end
        # A calibration rule is copied as a rule, so it computes a level for the tail of its slot.
        rule = (key, args...) -> key === :alpha ? 0.1 : 0.2
        for R in
            (ValueatRiskRange, ConditionalValueatRiskRange, RelativisticValueatRiskRange,
             DistributionallyRobustConditionalValueatRiskRange)
            r = PO.resolve_deferred_quantities(R(; alpha = rule, beta = same), pr)
            @test (r.alpha, r.beta) == (0.1, 0.2)
            r = PO.resolve_deferred_quantities(R(; alpha = same, beta = rule), pr)
            @test (r.alpha, r.beta) == (0.1, 0.2)
        end
        # A slot with no counterpart refuses the rule and names the slot.
        @test_throws r"alpha" ConditionalValueatRisk(; alpha = same)
        @test_throws r"\bp\b" PowerNormValueatRisk(; p = same)
        @test_throws DomainError PowerNormValueatRiskRange(; p_a = 1.0)
        @test_throws DomainError PowerNormValueatRiskRange(; p_a = same, p_b = 0.5)
        # The local names `r` and `PO` hide their types, so a function that names the module
        # measures the read alone.
        slot_bytes(q) = @allocated PortfolioOptimisers.slot_value(q, Val(:beta))
        slot_bytes(ConditionalValueatRiskRange(; alpha = 0.1, beta = same))
        @test iszero(slot_bytes(ConditionalValueatRiskRange(; alpha = 0.1, beta = same)))
    end
    @testset "Range measures in a model" begin
        slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
                     settings = Dict("verbose" => false))
        solve(r) = optimise(MeanRisk(; r = r, opt = JuMPOptimiser(; pe = pr, slv = slv))).w
        for R in (ConditionalValueatRiskRange,
                  (; kwargs...) -> ValueatRiskRange(; formulation = DistributionValueatRisk(),
                                                    kwargs...))
            @test solve(R(; alpha = 0.1, beta = same)) == solve(R(; alpha = 0.1))
            @test solve(R(; alpha = same, beta = same)) == solve(R())
        end
    end
    @testset "Gerber templates" begin
        fields(k) = ntuple(i -> getfield(k, i), fieldcount(typeof(k)))
        numbers(k) = fields(PO.gerber_iq_template(k))
        partial = (:dcn => :dcp, :ddp => :dcp, :ddn => :ddp, :n2 => :n1, :n5 => :n4)
        full = (:dn1 => :dp1, :dn2 => :dp2, :n2 => :n1, :n5 => :n4, :n12 => :n11)
        for (K, pairs, start) in
            ((PartialGerberIQ, partial, (; dcp = 1.5, n1 = 0.4, n4 = 0.9)),
             (FullGerberIQ, full, (; dp1 = 1.8, dp2 = 1.2, n1 = 0.4, n4 = 0.7, n11 = 0.9)))
            # The pairing, stated by hand.
            for (slot, other) in pairs
                @test PO.counterpart(K, Val(slot)) === other
            end
            rules = (; (first(p) => same for p in pairs)...)
            sym = K(; start..., rules...)
            stated = (; (first(p) => PO.slot_value(sym, Val(first(p))) for p in pairs)...)
            new = K(; start..., stated...)
            @test numbers(sym) === fields(new)
            @test PO.gerber_iq_template(new) === new
            @test (@inferred PO.gerber_iq_template(sym)) === new
            cov_of(k) = cov(GerberIQCovariance(; template = k), X)
            @test cov_of(sym) == cov_of(new)
            # A lens on each stated slot moves its mirror under the rule, and leaves it by default.
            for (slot, other) in pairs
                haskey(start, other) || continue
                v = 0.95 * getfield(sym, other)
                moved = set(sym, PropertyLens(other), v)
                @test PO.slot_value(moved, Val(slot)) == v
                free = K(; start...)
                @test getfield(set(free, PropertyLens(other), v), slot) ==
                      getfield(free, slot)
            end
            # The clamp of the mixed weights acts on the numbers and keeps the rule in its slot.
            clamped(k) = GerberIQCovariance(; stat = Gerber2(), template = k).template
            high = clamped(K(; start..., rules..., n7 = 1.0))
            @test high.n7 < 1.0
            @test all(p -> getfield(high, first(p)) === same, pairs)
            @test numbers(high) === fields(clamped(K(; start..., stated..., n7 = 1.0)))
        end
        moved = set(PartialGerberIQ(; dcn = same, ddp = same, ddn = same),
                    PropertyLens(:dcp), 1.2)
        new = PartialGerberIQ(; dcp = 1.2)
        @test numbers(moved) === fields(new)
        @test cov(GerberIQCovariance(; template = moved), X) ==
              cov(GerberIQCovariance(; template = new), X)
        # `ddn` reads the mirror that is stated.
        @test PO.slot_value(PartialGerberIQ(; dcp = 1.5, ddp = 1.7, ddn = same),
                            Val(:ddn)) == 1.7
        # The boundaries of a sign come back in order when a lens moves one of them past the other.
        k = PO.gerber_iq_template(FullGerberIQ(; dp1 = 2.0, dp2 = 1.0, dn1 = same,
                                               dn2 = 3.0))
        @test (k.dn1, k.dn2) == (3.0, 2.0)
        # The noise threshold is compared with the numbers.
        @test_throws DomainError GerberIQCovariance(; c = 1.9,
                                                    template = PartialGerberIQ(; dcp = 1.5,
                                                                               dcn = same,
                                                                               ddp = 2.0,
                                                                               ddn = 2.0))
        # The first slot of each pair and the mixed weights refuse the rule and name the slot.
        for (K, slots) in ((PartialGerberIQ, (:dcp, :n1, :n4, :n3)),
                           (FullGerberIQ, (:dp1, :dp2, :n1, :n4, :n11, :n21))),
            slot in slots

            err = try
                K(; slot => same)
            catch e
                e
            end
            @test err isa TypeError && occursin(string(slot), sprint(showerror, err))
        end
    end
    @testset "MM covariance" begin
        se = SCovariance(; q = 0.9)
        ce = MMCovariance(; s = se, q = same)
        @test cov(ce, X) == cov(MMCovariance(; s = se), X)
        moved = Accessors.@set ce.s.q = 0.99
        @test PO.slot_value(moved, Val(:q)) == 0.99
        @test cov(moved, X) == cov(MMCovariance(; s = SCovariance(; q = 0.99)), X)
        free = MMCovariance(; s = se)
        @test (Accessors.@set free.s.q = 0.99).q == 0.9
        # A schedule of the S estimator keeps the rule for each fold.
        td = MMCovariance(; s = TimeDependent([se]; default = se), q = same)
        @test PO.reset_time_dependent_fields(td).q === same
        @test_throws TypeError SCovariance(; q = same)
    end
    @testset "Hierarchical equal risk contribution" begin
        opt = HierarchicalOptimiser(; pe = pr)
        herc(; kw...) = HierarchicalEqualRiskContribution(; opt = opt, kw...)
        weights(o) = optimise(o).w
        cvar = ConditionalValueatRisk(; alpha = 0.1)
        for ri in (cvar, [Variance(), cvar])
            @test weights(herc(; ri = ri, ro = same)) == weights(herc(; ri = ri))
        end
        est = herc(; ri = Variance(), ro = same)
        moved = Accessors.@set est.ri = cvar
        @test PO.slot_value(moved, Val(:ro)) === moved.ri
        @test weights(moved) == weights(herc(; ri = cvar))
        @test weights(moved) != weights(herc(; ri = cvar, ro = Variance()))
        free = herc(; ri = Variance())
        @test (Accessors.@set free.ri = cvar).ro === free.ri
        # The scalariser of the clusters, which the result records.
        two = [Variance(), cvar]
        est = herc(; ri = two, ro = same, scao = same)
        moved = Accessors.@set est.scai = MaximumScalariser()
        res = optimise(moved)
        ref = optimise(herc(; ri = two, scai = MaximumScalariser(),
                            scao = MaximumScalariser()))
        @test res.w == ref.w
        @test res.scao === MaximumScalariser()
        @test isnothing(optimise(est).scao)
        # The view of the assets keeps the rule.
        v = PO.port_opt_view(est, 1:3, X)
        @test v.ro === same && v.scao === same
        @test_throws r"ri" herc(; ri = same)
        @test_throws r"scai" herc(; scai = same)
        # A search over the inner measure moves the outer one in each candidate.
        grid = ["ri" => [Variance(), cvar]]
        search(o) = search_cross_validation(o,
                                            GridSearchCrossValidation(grid;
                                                                      cv = KFold(;
                                                                                 n_folds = 3),
                                                                      r = ConditionalValueatRisk()),
                                            rd)
        sym = search(HierarchicalEqualRiskContribution(; ro = same))
        copied = search(HierarchicalEqualRiskContribution())
        byhand = search_cross_validation(HierarchicalEqualRiskContribution(),
                                         GridSearchCrossValidation(["ri" => [cvar],
                                                                    "ro" => [cvar]];
                                                                   cv = KFold(;
                                                                              n_folds = 3),
                                                                   r = ConditionalValueatRisk()),
                                         rd)
        @test sym.test_scores[:, 1] == copied.test_scores[:, 1]
        @test sym.test_scores[:, 2] == byhand.test_scores[:, 1]
        @test sym.test_scores[:, 2] != copied.test_scores[:, 2]
    end
end
