#=
`code_health/CodeHealth.jl` holds the one parser every census reads the source text with. The load
sits OUTSIDE the `@testset` on purpose: `include` defines methods, and a method defined inside one
top-level statement is not visible to a call in that same statement. The module wrapper keeps that
module's own names out of the worker module. `test_61_interfaces_section_census.jl` loads it the
same way.
=#
module TrivialUnitCensusHealth
include(joinpath(@__DIR__, "..", "code_health", "CodeHealth.jl"))
end

@testset "Trivial unit census: a pure forward with one caller is inlined, a forward method of any shape is a wrapper, and a kept one is an allow-list entry (ADR 0168, #2071)" begin
    using PortfolioOptimisers, Test

    #=
    Issue #1208, decided by ADR 0168 and built by #1212. A unit that offers nothing but
    indirection is a dead-end: a name between a caller and the one expression it forwards
    to. `diagonal_geometry` was the shape, one method, one caller, and the body
    `DiagonalProjection(; h = h)`. The rule flags exactly that shape and nothing wider:

    1. **one method**, because two methods are dispatch, and a `Nothing`/value pair or a
       two-family pair saves its caller an `isa` branch and keeps the caller's inferred
       type concrete;
    2. a body that is **one depth-one forward**: a bare argument, a literal, a field of an
       argument, or one call (or constructor) whose callee is a name and whose arguments
       are each of those, a global name, a splat of one or a keyword forward. A decision,
       an operator, an index, a nested call, a comprehension or a string template is logic
       the unit owns, and a unit that reduces its caller's complexity earns its keep;
    3. **at most one reference** in `src/` and `ext/` outside its own definition. A
       reference in value position counts as a call does. A call from `test/`, `docs/` or
       `examples/` is not a use, and a name with no reference at all is dead.

    The type-level case is an abstract type with one concrete subtype that nothing codes
    against: no dispatch on it, no field bound, no union alias, so its only reference is the
    subtype's own declaration. An abstract type with a realistic future application stays,
    and the allow-list below is where that application is named.

    Two shapes are not candidates: a constructor method named after its type, the
    library's keyword-constructor idiom, and a method that extends another module's
    function, such as `Base.show`, which is an interface by definition.

    The census is the record. The source is parsed with the parser `code_health/CodeHealth.jl`
    holds (`Meta.parseall`, which is JuliaSyntax since Julia 1.10), docstrings, comments,
    `export`/`public` lines and symbols are not references, and a name is resolved against
    the LOADED module to tell a public binding from a private one and an owned function
    from an extended one. A flagged name is kept only by a hand-written entry below, with a
    one-line reason, and an entry whose name is no longer flagged is stale and fails, so
    the list can only shrink on its own.
    =#
    CH = TrivialUnitCensusHealth.CodeHealth
    PO = PortfolioOptimisers
    root = normpath(joinpath(@__DIR__, ".."))

    files = String[]
    for d in ("src", "ext"), (r, _, fs) in walkdir(joinpath(root, d)), f in fs
        endswith(f, ".jl") && push!(files, joinpath(r, f))
    end
    sort!(files)
    trees = Dict(f => CH.parse_file(f; root) for f in files)

    # ------------------------------------------------------------- definitions

    strip_lnn(args) = filter(a -> !(a isa LineNumberNode), args)

    # A leaf, `CH.forward_leaf`, is what a forward may pass on: a name, a literal, `nothing`, a
    # field chain on a name, a splat of one, a keyword forward or a tuple of leaves. One
    # depth-one forward, as rule 2 states it:
    function is_forward(e)
        CH.forward_leaf(e) && return true
        e isa Expr && e.head === :call || return false
        f = e.args[1]
        callee_ok = (f isa Symbol && !CH.is_operator_name(f)) || (f isa Expr &&
                                                                  f.head === :. &&
                                                                  f.args[end] isa QuoteNode &&
                                                                  CH.forward_leaf(f))
        return callee_ok && all(CH.forward_leaf, e.args[2:end])
    end
    function body_trivial(body)
        stmts = body isa Expr && body.head === :block ? strip_lnn(body.args) : Any[body]
        length(stmts) == 1 || return false
        s = stmts[1]
        if s isa Expr && s.head === :return
            isempty(s.args) && return true
            s = s.args[1]
        end
        return is_forward(s)
    end

    # name => [(file, line, trivial, qualified)], and the names of every declared struct.
    defs = Dict{Symbol, Vector{Tuple{String, Int, Bool, Bool}}}()
    structs = Set{Symbol}()
    function record_def!(e, file, line)
        if CH.isdocstring(e)
            e.args[2] isa LineNumberNode && (line = e.args[2].line)
            e = CH.unwrap(e)
        end
        e isa Expr || return nothing
        if e.head === :function || (e.head === :(=) && CH.is_signature(e.args[1]))
            length(e.args) >= 2 || return nothing
            name, qual = CH.signature_name(e.args[1])
            name === nothing && return nothing
            push!(get!(defs, name, Tuple{String, Int, Bool, Bool}[]),
                  (file, line, body_trivial(e.args[2]), qual))
        elseif e.head === :struct
            n = CH.defname(e.args[2])
            isempty(n) || push!(structs, Symbol(n))
        elseif e.head === :macrocall
            l = e.args[2] isa LineNumberNode ? e.args[2].line : line
            record_def!(e.args[end], file, l)
        elseif e.head === :module || e.head === :block || e.head === :toplevel
            for a in (e.head === :module ? e.args[end].args : e.args)
                a isa LineNumberNode && (line = a.line; continue)
                record_def!(a, file, line)
            end
        end
        return nothing
    end
    for f in files
        record_def!(trees[f], f, 0)
    end

    # ------------------------------------------------------------- references

    # `CH.reference_counts` states which positions are a reference. The dead abstract type
    # census, `test_86_dead_abstract_type_census.jl`, reads the same counts.
    refs = CH.reference_counts(trees[f] for f in files)

    # ------------------------------------------------------------- the function census

    function extends_other(name)
        isdefined(PO, name) || return false
        v = getfield(PO, name)
        return v isa Function && parentmodule(v) !== PO
    end
    flagged = Symbol[]
    for (name, ds) in defs
        name in structs && continue
        any(d -> d[4], ds) && continue
        extends_other(name) && continue
        length(ds) == 1 && ds[1][3] && get(refs, name, 0) <= 1 && push!(flagged, name)
    end
    sort!(flagged)

    #=
    The allow-list. A public name is public API, and a user's call is a use the census
    cannot see, so every public forward is listed by name and the list shows every one the
    library carries. A private name is listed with the reason it earns its keep.
    =#
    kept = Dict{Symbol, String}(#
                                # Public descriptor factories: one keyword call each, the
                                # user's door to a named exposure (ADR 0135).
                                :ReturnOnEquity => "public descriptor factory",
                                :LogMarketCap => "public descriptor factory",
                                :EbitdaToEnterpriseValue => "public descriptor factory",
                                :AssetsGrowthRate => "public descriptor factory",
                                :SalesGrowthRate => "public descriptor factory",
                                :IssuanceGrowthRate => "public descriptor factory",
                                :EarningsChangeToPrice => "public descriptor factory",
                                :CapexToAssetsChangeInIntensity => "public descriptor factory",
                                :ExpWeightedMomentum => "public descriptor factory",
                                :ExpWeightedShareTurnover => "public descriptor factory",
                                :ExpWeightedAmihudIlliquidity => "public descriptor factory",
                                :ExpWeightedMarketBeta => "public descriptor factory",
                                :RollingMomentum => "public descriptor factory",
                                :Reversal => "public descriptor factory",
                                :MaxReturn => "public descriptor factory",
                                # Public aliases of the ordered-weights risk measures.
                                :OWA_GMD => "public alias constructor",
                                :OWA_WR => "public alias constructor",
                                :OWA_RG => "public alias constructor",
                                # The value form of a public seam, `nothing` arm; the
                                # `# Interfaces` section of `matrix_processing_algorithm!`
                                # names it for a subtype to answer.
                                :matrix_processing_algorithm => "public seam, the out-of-place arm of an Open Family",
                                # Private names that are simple and convenient.
                                :cv_sequential_info => "the one message of the sequential fold loop, named beside the rule that sends a run there",
                                :adjacency => "public accessor: the adjacency of an Exogenous Graph with the sources in its rows, the convention of the reader, as a lazy transpose of the stored `At` (#2165)",
                                :graph_requirement_rule => "public interface verb of `AbstractGraphRequirement`: each requirement states its rule for the message of the entry check (#2171)",
                                :_expr_to_lens => "the base case of the lens-building recursion of `expr_to_lens_chain`",
                                :no_head_block => "the resolver of the block of a bare head, passed as a function value to `resolve_block_entry`, which takes `f` and its arguments and not a closure, so that no variable of the entry is boxed")

    # ------------------------------------------------------------- the forward census

    #=
    Issue #2071. The function census above flags one shape alone: one method, one reference.
    A wrapper has more shapes: a function whose methods all forward to one owner, a per-form
    forward that sends each form to a different function, a forward with two references, a
    public verb that renames a private helper, a keyword constructor under a name that is not
    its type, and a tuple pack inside a function whose other methods hold logic. So this
    census reads each METHOD, whatever the count of its methods and of its references.

    A method is a forward when its body is one call, at depth one, to a function or a type
    that the package defines, with arguments that are leaves (a name, a literal, a field
    chain, a splat, a keyword forward or a tuple of them), and at least one argument is an
    argument of the method or a field of one. A call that passes none of them returns a
    constant, a trait such as `WeightsInput()`, and sends nothing on. These are exempt:

    1. a constructor method named after its type, the keyword-constructor idiom, and a
       method with keywords alone that calls a positional method of its own name, as
       `DenoiseCovariance(; ce, dn, pdm) = DenoiseCovariance(ce, dn, pdm)` does;
    2. a method of a function of another module, an interface by definition;
    3. a method with a positional argument of type `Nothing`, the `Nothing` arm of a
       `Nothing`/value pair. Its value arm is still a method of its own, so a pair whose value
       arm only forwards is flagged on that arm;
    4. a method with positional arguments that are all untyped, the `Any` fallback of a
       family. A method with keywords alone is not a fallback, so it is read;
    5. a self-call that passes a field of an argument, a recursion on a field.

    The census keys a forward by the pair `(name, callee)`, because one name can hold a kept
    method and a wrapper: `expected_risk`, `factory` and `observed_weights` do. A flagged pair
    is kept only by a name in `kept` or in `interface_functions`, or by a pair in
    `kept_forwards` or in `pending_forwards`. `kept_forwards` names reason (a) or (b) of
    § *A wrapper is for convenience or for a dispatch problem*. `interface_functions` names
    the functions whose methods are interface methods by that section, a method whose callee
    two or more methods share, or the constructor of a type. `pending_forwards` is the debt
    that #2072 removes. An entry whose pair or name is no longer flagged is stale and fails,
    so the debt can only shrink, and a new wrapper of any shape fails the build.

    `CH.forward_methods` is the one reader of this rule. `code_health/forward_survey.jl` reads
    the source with it too and gives each forward a verdict, so the census and the survey agree
    on which method only forwards (#2086). The census passes the check of the loaded module
    for exemption 2.
    =#
    owned = Set(n for (n, ds) in defs if !all(d -> d[4], ds))
    methods = reduce(vcat, (CH.method_defs(relpath(f, root), trees[f]) for f in files))
    # (name, callee) => [(file, line)] of every forward method.
    forwards = CH.forward_methods(methods; owned, structs, foreign = extends_other)
    flagged_forwards = sort!(collect(keys(forwards)))

    #=
    The forwards kept after a check, with the reason. `kept` above holds the public presets,
    and the forward census reads it too.
    =#
    kept_forwards = Dict{Tuple{Symbol, Symbol}, String}(#
                                                        (:inner_index, :SurvivorIndex) => "(interface) the method of a public verb for the index of a selection: it builds the index again without the assets to sell, and the caller holds an index of any type",
                                                        (:precomputed_similarity, :precomputed_block) => "(b) the slot `S` of a `PrecomputedDistance` holds a matrix or an algorithm, so its caller cannot pass one form to one owner: the matrix arm reads the rows, and `distance_to_similarity` takes no matrix (#2923)",
                                                        (:precomputed_similarity, :distance_to_similarity) => "(b) the slot `S` of a `PrecomputedDistance` holds a matrix or an algorithm, so its caller cannot pass one form to one owner: the algorithm arm maps the distance, and `precomputed_block` takes no algorithm (#2923)",
                                                        (:warmup_count, :resolve_value) => "(interface) one method for each estimator: the arguments of the rule are the decays that the estimator holds, one or two, and many functions share `resolve_value` (rule 3, #2923)",
                                                        (:bigger_is_better, :resolve_value) => "(interface) the method of `PanelFieldScorer` for a public verb of an Open Family: its `bib` holds the answer or a function of the statistic, and many functions share `resolve_value` (rule 3, #2923)",
                                                        (:returns_result, :blend_returns_result) => "(b) the state of a `Blend` is one of its many type parameters, so the method passes the field to a function that dispatches on its type (#2536)",
                                                        (:set_clustering_weight_finaliser_alg!, :set_projection_objective!) => "public: the verb that a deviation of a `JuMPWeightFinaliser` implements; its method for a Projection Geometry is the objective of the projection programme, which the programme of an Allocation Set also writes (#2257)",
                                                        (:performance_summary, :summarise_input) => "(interface) the shared driver of the keyword methods of the exported verb: it takes their keyword bundle, and no one method can hold its body (rule 3, the review of #2072)",
                                                        (:performance_summary, :candidate_summary) => "(interface) the shared driver of the keyword methods of the exported verb that take candidates: it takes their keyword bundle, and no one method can hold its body (rule 3, the review of #2072)",
                                                        (:exposure_parts, :walk_parts) => "(interface) the fallback of a public interface method of `AbstractEdgeDirection`: a direction that the walk takes needs no method, and `AnyEdges`, which the walk refuses, owns its own (#2173)",
                                                        (:block_unfitted_correlation, :unfitted_correlation) => "(interface) the arm of each rule that reads one pair, a rule of a user among them: `unfitted_correlation` is a shared public verb with no slot for the average of the block, and the rules that read the average own their methods (rule 3, #3065)",
                                                        (:reach_weights, :directed_weights) => "(interface) the method of each part of a reach: the single directions read `directed_weights`, and `AnyEdges` holds the undirected sum, because `directed_weights` takes no `AnyEdges` method, so a normalised `GraphUnion` raises its `MethodError` (#2173)",
                                                        (:report_exposure_of, :dependency_exposure) => "(b) a dispatch problem: a pair of the keyword `dependency` holds a configuration or a tuple `(G, de)`, and the method of each spec puts it into the slots of the verb (#2173)",
                                                        (:assert_graph_entry, :assert_graph_walk) => "public: the entry of the user verb over the names and the graphs, which the methods of `ReturnsResult` and `PricesResult` call with their own fields; the walk is a function of its own because its composites call it (#2171)",
                                                        (:set_compact_show!, :set_default!) => "public: (a) a configuration verb that a user calls (#2071)",
                                                        (:with_compact_show, :with_config) => "public: (a) a configuration verb that a user calls (#2071)",
                                                        (:mip_indicators!, :declare_mip_indicators!) => "(b) its kind methods on `mip_indicators!` would be ambiguous with the `AssetMIPSpace` arm, so the generic arm calls `declare_mip_indicators!` (#2071)",
                                                        (:cross_sectional_weights_initial, :cross_sectional_cap_weights) => "public: the verb that a weight policy implements; the two capitalisation policies share `cross_sectional_cap_weights`, which the benchmark weights also read with another power (#2071)",
                                                        (:port_opt_view, :port_opt_view) => "public: (a) the one-index form `port_opt_view(pnl, i)` of the public verb selects the assets, and converts the call to the canonical form `(observations, assets, nx)`; the filled slot `:` comes before `i`, so no trailing default holds it (rule 5, #2090)",
                                                        (:panel_info, :panel_info) => "public: (a) the IO-first idiom of `show`: `panel_info(pnl)` writes to `stdout`, so the filled slot `io` comes first and no trailing default holds it (rule 5, #2090)",
                                                        (:panel_mask_lift, :RepeatedObservations) => "(b) a constructor owns no default, so the `Nothing` arm stays in front of `RepeatedObservations` (#2109, #2111)",
                                                        (:panel_field_placeholder, :rebuild_struct) => "(b) the `Nothing` arm holds a policy: `nothing` means that the fill wrote no placeholder, so the arm keeps the Panel Field as it was built, and `rebuild_struct(f, (; pmsk = nothing))` would rebuild it and drop a mask that a method of the public hook `panel_input_field` set. The two hooks stay apart, so an input type with no placeholder implements no mask (#2090, #2111, the review of #2072)",
                                                        (:obs_weights_view, :obs_weights_fields) => "(interface) a walk by fields: `obs_weights_fields` calls `obs_weights_view` on every field, and nine methods of the verb share it. Each method stays beside its type in its own file (rule 3, #2116, the review of #2072)",
                                                        # src/05_Moments/32_CrossSectionalFactorModel (#2093).
                                                        (:ew_volatility_state, :ExpWeightedVolatilityState) => "(b) a constructor owns no default, so the `Nothing` arm stays in front of `ExpWeightedVolatilityState` (#2109, #2111)",
                                                        (:cross_sectional_local_returns, :descriptor_field_values) => "(b) the `Nothing` arm derives the net returns from `cc`, `X`, `lag`, `kept` and `g0`, which `descriptor_field_values` does not take, and its own `Nothing` method gives `abs.(rd.X)`, another answer (#2111, #2093)",
                                                        (:cross_sectional_fold_all_factors, :with_fit_memory) => "(b) with no constrained Factor Family the `Nothing` arm folds the factor returns, which it builds from `csr`, `lv`, `cb` and `seed`, and `with_fit_memory` takes none of them (#3260)",
                                                        (:latest_cross_section, :LatestCrossSection) => "(b) a constructor owns no default, so the `Nothing` arm stays in front of `LatestCrossSection` (#3260)",
                                                        (:cross_sectional_observed_rebacked, :rebuild_struct) => "(b) the `Nothing` arm answers that no observed exposure replaces `Z`, so `cc` stands, and `rebuild_struct` is the generic rebuild of rule 6, where `nothing` names no replacement (#2111, #2093)",
                                                        (:cross_sectional_shared_qr, :cross_sectional_qr) => "(b) the `Nothing` arm answers that no reader needs a factorisation, from the two masks and the solve algorithm, which `cross_sectional_qr` does not take (#2111, #2093)",
                                                        (:idio_vol_ic, :idio_vol_dependence) => "public: (a) the keyword form of an exported diagnostic verb passes its keywords as slots of the positional form (#2093)",
                                                        (:idio_vol_residual_dependence, :idio_vol_dependence) => "public: (a) the keyword form of an exported diagnostic verb passes its keywords as slots of the positional form (#2093)",
                                                        # src/05_Moments (#2092).
                                                        (:release_moments, :release_moment_slots) => "(interface) a walk by fields, as `obs_weights_view`: `release_moment_slots` calls `release_moments` on every field, and the method of the return estimators stays beside its type, which loads later",
                                                        (:holds_moments, :holds_moment_slot) => "(interface) the question of the same walk by fields, see `(:release_moments, :release_moment_slots)`",
                                                        (:bound_term_measure, :rebuild_struct) => "(b) a dispatch problem: `Variance` alone holds the rows `rc`, and each other measure stays as it is",
                                                        (:view_prior, :one_period_prior) => "(b) the `Nothing` arm holds a policy: with no exponent the views describe the period of the prior, and `one_period_prior` takes each prior with a horizon to one period",
                                                        (:windowed_inner, :factory) => "(b) the `Nothing` arm holds a policy: the weights come from three sources, and `factory(est, nothing)` rebuilds the estimator (#2111, #2092)",
                                                        (:coverage_mask_source, :dims_oriented) => "(b) the `Nothing` arm holds a policy: its answer is the panel, and `dims_oriented(dims, nothing)` is `nothing` (#2111, #2092)",
                                                        (:windowed_series_row, :panel_series_row) => "(b) the `Nothing` arm holds a policy: it is the matrix route of the series, and `panel_series_row(…, nothing)` is the panel route, which reduces a plain estimator to the finite assets. The expanding series of a composite over a wrapper takes the panel route with `pnl = nothing` (#2224, #2225, R85 of #1817)",
                                                        (:covers_an_asset, :windowed_probe) => "(interface) a method of the question of each covariance estimator: `covers_an_asset` and `fits_a_variance` of a windowed estimator share the cut of `windowed_probe`, so no one method can hold it (rule 3, #3040)",
                                                        (:fits_a_variance, :windowed_probe) => "(interface) the second method that shares the cut of `windowed_probe`, see `(:covers_an_asset, :windowed_probe)` (rule 3, #3040)",
                                                        (:fits_a_variance, :covers_an_asset) => "(interface) the default of a question: the variance of an estimator is the diagonal of its covariance, and a `BlockDiagonalCovariance` and a windowed estimator answer with methods of their own (rule 3, #3040)",
                                                        (:part_fits, :parts_fit) => "(b) one method for each kind of value in a field: a covariance estimator answers the probe, a mean estimator asks its own fields, and each other value is not asked (#3031)",
                                                        (:part_fits, :covers_an_asset) => "(b) the method of a covariance estimator for each matrix moment, see `(:part_fits, :parts_fit)` (#3198)",
                                                        (:part_fits, :fits_a_variance) => "(b) the moment that the fit takes of the field selects the probe: the variance asks `fits_a_variance` (#3198)",
                                                        (:part_fits, :fits_a_correlation) => "(b) the moment that the fit takes of the field selects the probe: the correlation asks `fits_a_correlation` (#3198)",
                                                        (:fits_a_correlation, :covers_an_asset) => "(interface) the default of a question: the correlation of an estimator is that of its covariance, and an estimator that takes its correlation another way answers with a method of its own (rule 3, #3198)",
                                                        (:fits_a_correlation, :windowed_probe) => "(interface) the third method that shares the cut of `windowed_probe`, see `(:covers_an_asset, :windowed_probe)` (rule 3, #3198)",
                                                        (:fallback_result, :batch_optimise) => "(b) one method for each place of the rows of a fallback: its own state, the returns data that a `Pipeline` gives, and the buffer of a head that holds a Step Schedule (#3194)",
                                                        (:pipeline_returns_result, :returns_result) => "(b) one method for each holder of the rows of a `Pipeline`: a prior step, the Fold Context of an owner that keeps no rows, and the state of an optimiser (#3194)",
                                                        (:read_out_owner, :optimise) => "(b) the `Nothing` arm holds a policy: a group with no excess source drops no row, so the state of the owner gives the batch result (#3194)",
                                                        (:factory, :rebuild_struct) => "(interface) the methods of `factory` that replace one field rebuild the estimator or the result through `rebuild_struct`, which many functions share (rule 3, rule 6, #2092). The pair, not the name, is kept, because other pairs of `factory` are still pending",
                                                        (:pending_choice, :pending_choice) => "(interface) the 1-argument form is the verb that a regression of a caller states, and the generic method with the rows sends every type with that form alone to it, so the online step of a pool fits it while its choice is open (rule 3, #3002)",
                                                        (:variance_series, :variance_series) => "(interface) the 2-argument form is the verb that a family overrides, as the exponentially weighted estimators do, and its generic method sends every other estimator to the 5-argument kernel of the window, which the windowed methods share (rule 3, #2092, the review of #2072)",
                                                        (:observation_law, :effective_observation_count) => "(interface) the default of a public verb: an estimator that states no weights is a sample of equal weights, and `effective_observation_count` is a shared public verb (rule 3, ADR 0255)",
                                                        (:matrix_processing_reads_law, :reads_observation_law) => "(interface) a trait on the matrix processing estimator: `MatrixProcessing` asks its denoiser, and every other subtype answers `false`, so no caller can inline it (rule 3, ADR 0255)",
                                                        (:effective_observation_count, :observation_count) => "(interface) `observation_count` walks the composites by their fields, so its composites call it: it is a function of its own, not a worker of `effective_observation_count` (#2116, #2092)",
                                                        (:partial_fit!, :fold_rows) => "(interface) the block arms of `SimpleExpectedReturns`, `SimpleVariance`, `GeneralCovariance` and `Covariance` share the loop over the rows of a Welford update. No one method can hold it: the fallback method of `Covariance`, which refuses a moment algorithm, is ambiguous with a method on their union (rule 3, #2285)",
                                                        (:partial_fit, :partial_fit!) => "(b) a measured loss (rule 4): the overrides of `Coskewness` and `Cokurtosis` fold one row in 0.11 ms and 0.46 MiB, and 6.27 ms and 13.2 MiB, where the driver `partial_fit!(copy_states(est), x)` takes 0.13 ms and 0.67 MiB, and 6.86 ms and 19.6 MiB, at 30 assets (#2092, remeasured by #2228)",
                                                        (:centre_in_affine_hull, :keeps_joint_location) => "(interface) `keeps_joint_location` walks a `TylerShrinkage` to its intensity, so its composite method calls it too: two methods share the callee, and it is a function of its own, not a worker of the trait, as `observation_count` beside `effective_observation_count` (rule 3, rule 5 of #2116, ruling J-R3 j4 of #2673)",
                                                        (:fixed_centre_rows_message, :fit_rows_message) => "(interface) the generic method answers for an estimator whose limit does not read the centre, and a robust scatter adds a method that reads its limit with a fixed centre (#2672)",
                                                        (:fit_rows_message, :fields_rows_message) => "public: (a) the keyword form of a public verb passes `amsk` as a slot of the walk of the fields of an estimator, which `leaf_rows_message` shares (rule 3, #2604, #2613, #2627)",
                                                        (:geodesic_block_mask, :positive_variance_mask) => "(interface) one method for each shrinkage target: 8 other functions share the callee `positive_variance_mask` (rule 3, #2869)",
                                                        (:vector_to_scalar_measure, :sample_mean) => "(interface) one method for each measure of a public verb: many functions share the callee `sample_mean` (rule 3, #2869)",
                                                        (:coverage_panel_moment, :active_mask_moment) => "(interface) the `CoveragePolicy` arm of the panel reduction: the panel methods of the exponentially weighted estimators share the callee `active_mask_moment` (rule 3, #3090)",
                                                        (:variance_series, :active_mask_moment) => "(interface) the panel method of each exponentially weighted estimator: the panel methods of its moments share the callee `active_mask_moment` (rule 3, #3090)",
                                                        (:variance_series, :universe_mask_moment) => "(interface) the panel method of each regime-adjusted estimator: the panel methods of its moments share the callee `universe_mask_moment` (rule 3, #3090)",
                                                        (:forecast_location, :active_mask_moment) => "(interface) the method of the exponentially weighted estimators for the location of a forecast: their panel methods share the callee `active_mask_moment` (rule 3, #3090)",
                                                        # src/09_ConstraintGeneration (#2096).
                                                        (:rebase_linear_constraints, :project_linear_constraint) => "(interface) `project_linear_constraint` walks a `LinearConstraint` by its fields `ineq` and `eq`, so its composite method calls it: it is a function of its own, and its body does not move into `rebase_linear_constraints` (#2116, #2096)",
                                                        # src/11_UncertaintySets (#2098).
                                                        (:ucs_prior, :prior) => "(b) the `Nothing` arm throws a refusal of the uncertainty sets, and `prior(pe)` in `21_Pipeline/06_OnlinePipeline.jl` and the calls of a user keep the `MethodError` of `prior(nothing, X)` (case 3, #2111)",
                                                        # src/05_Moments.
                                                        (:partial_fit!, :covariance_step!) => "(interface) the fold of one observation into a state: it shares the callee `covariance_step!` with the step of a covariance, which writes into the arrays of an earlier state (rule 3, #3086)",
                                                        (:spare_state, :spare_fields) => "(interface) the arm of the states that a fold writes in place: it shares the callee `spare_fields` with the arm of `spare_value` for the components of a state (rule 3, #3086)",
                                                        (:spare_value, :spare_fields) => "(interface) the arm of the components of a state: it shares the callee `spare_fields` with the arm of `spare_state` for the states (rule 3, #3086)",
                                                        # src/01_Base.
                                                        (:spare_value, :spare_state) => "(interface) the arm of a state inside a state: it shares the callee `spare_state`, the verb that a family of states implements, with `spare_states` (rule 3, #3086)",
                                                        (:spare_states, :spare_state) => "(interface) the arm of a state in the walk over an estimator: it shares the callee `spare_state`, the verb that a family of states implements, with `spare_value` (rule 3, #3086)",
                                                        (:reported_variance, :hac_moment) => "(b) the `Nothing` arm reports the plain variance from `variance` and `correction`, which `hac_moment` does not take, and `hac_standardised_row` calls `hac_moment` on a state that must exist (#2929)",
                                                        # The portfolio quantities, src/13_Fees.jl to src/15_Tracking.jl (#2099).
                                                        (:override_fee_amortisation, :rebuild_struct) => "(b) a constructor owns no default, so the `Nothing` arms stay in front of `Fees` (#2109, #2111). The value arm copies every field but `fa`, so it calls `rebuild_struct` (rule 6), and the `Nothing` arms hold the policy of the fold: no fees, or no amortisation to override (#2111, #2099)",
                                                        # src/16_RiskMeasures (#2100).
                                                        (:calc_moment_target, :sample_mean) => "(interface) one method for each form of a target: many functions share the callee `sample_mean` (rule 3, #2869)",
                                                        (:round_root, :round_count) => "(interface) the fallback of `round_root` for a rounding mode of the user, which has no sign rule: many functions share the callee `round_count` (rule 3, #3053)",
                                                        (:risk_measure_nothing_scalar_array_view, :nothing_scalar_array_view) => "(b) a `Nothing` arm throws when both variables are `nothing`, and the other selects the prior variable: a policy of the risk measure (#2111)",
                                                        (:tail_worst_case_risk, :worst_case_risk) => "(b) case 3: `linearised_risk` and `difference_linearised_risk` reject `nothing`, because `worst_case_risk` reads the series alone and a measure of kind `WeightsInput` reads the weights (#2111)",
                                                        (:fractional_count_distortion, :owa_count_distortion) => "(interface) the type of the rule gives the answer: the default takes the mean of the two whole neighbours, which a plain function takes too, and the two other rules have a body of their own (#2875)",
                                                        (:owa_equal_weights, :owa_weights) => "(interface) the type of the observation weights gives the answer: equal frequency weights give the weights of the repeated sample, and every other type and a weight vector take the unweighted ones (#2875)",
                                                        (:factory, :resolve_deferred_quantities) => "(interface) 3 functions share the callee `resolve_deferred_quantities` (rule 3, #2100). The methods on `Kurtosis`, `NegativeSkewness` and `Skewness` share one body in three files, so each stays beside its type (the review of #2072). The pair, not the name, is kept, because other pairs of `factory` are still pending",
                                                        (:worst_case_distribution, :ERM_worst_case) => "(interface) four methods of `worst_case_distribution` share the kernel: the point measure, the two tails of the range and the two drawdown measures. It is the worst-case twin of `ERM`, which the functors share (rule 3, ruled by the maintainer in #2100)",
                                                        (:worst_case_distribution, :RRM_worst_case) => "(interface) four methods of `worst_case_distribution` share the kernel: the point measure, the two tails of the range and the two drawdown measures. It is the worst-case twin of `RRM`, which the functors share (rule 3, ruled by the maintainer in #2100)",
                                                        (:worst_case_distribution, :PRM_worst_case) => "(interface) four methods of `worst_case_distribution` share the kernel: the point measure, the two tails of the range and the two drawdown measures. It is the worst-case twin of `PRM`, which the functors share (rule 3, ruled by the maintainer in #2100)",
                                                        (:expected_risk, :expected_risk) => "public: (a) the keyword form of a workflow verb passes `sca` as a slot (rule 5). (b) a dispatch problem: the slot of a composite holds a measure or a vector, `BaseRM_VecBaseRM`, so the method that takes the scalariser sends a single measure to the measure-first method, where the method of each type wins. No caller can pass the canonical form, and a copy of the body would skip the methods of each type (#2100)",
                                                        (:expected_risk_from_returns, :expected_risk_from_returns) => "public: (a) the keyword form of a workflow verb passes `sca` as a slot (rule 5). (b) the method that takes the scalariser sends a single measure to the measure-first method, as `expected_risk` does (#2100)",
                                                        (:difference_risk, :difference_risk) => "(b) a dispatch problem: the slot of a composite holds a measure or a vector, `BaseRM_VecBaseRM`, so the method that takes the scalariser sends a single measure to the measure-first method, where the method of each type wins, as `expected_risk` does (#2100)",
                                                        (:linearised_risk, :linearised_risk) => "(b) a dispatch problem: the slot of a composite holds a measure or a vector, `BaseRM_VecBaseRM`, so the method that takes the scalariser sends a single measure to the measure-first method, where the method of each type wins, as `expected_risk` does (#2100)",
                                                        (:difference_linearised_risk, :difference_linearised_risk) => "(b) a dispatch problem: the slot of a composite holds a measure or a vector, `BaseRM_VecBaseRM`, so the method that takes the scalariser sends a single measure to the measure-first method, where the method of each type wins, as `expected_risk` does (#2100)",
                                                        (:risk_round_off, :risk_round_off) => "(b) a dispatch problem: the slot of a composite holds a measure or a vector, `BaseRM_VecBaseRM`, so the method that takes the scalariser sends a single measure to the measure-first method, where the method of each type wins, as `expected_risk` does (#3096)",
                                                        (:risk_round_off, :owa_round_off) => "(b) a dispatch problem: the `owa` field holds a weight vector or a builder, so the method of the measure sends the field to the method of its type (#3096)",
                                                        (:resolve_target_slot, :resolve_slot) => "(interface) the arm of every occupant but a prior estimator, whose mean the other method takes to one period: 6 functions share the callee `resolve_slot`, which reads any slot by its key (rule 3, #3249)",
                                                        # src/10_Prior (#2097).
                                                        (:opinion_pin_weights, :default_probabilities) => "(b) the types of the first two arguments hold a policy: the weights of a caller take the place of those of the opinions only when no prior of `data_pe` reweights the scenarios (#3185)",
                                                        (:pool_probability_factory, :rebuild_struct) => "(b) the type of the second argument holds a policy: the prior of `data_pe` reweights its scenarios, so it alone takes the weights of the caller, and `rebuild_struct` is the generic rebuild of rule 6 (#3185)",
                                                        (:reads_panel_fields, :any_member) => "(interface) the method of a moment estimator: the three questions of the online step share the callee `any_member`, the walk over its fields (rule 3, #3064)",
                                                        (:reads_timestamps, :any_member) => "(interface) the method of a moment estimator: the three questions of the online step share the callee `any_member`, the walk over its fields (rule 3, #3064)",
                                                        (:reads_estimation_mask, :any_member) => "(interface) the method of any other estimator: the questions of the online step share the callee `any_member`, the walk over its fields (rule 3, #3070)",
                                                        (:has_prior_member, :any_member) => "(interface) the method of any other estimator: it shares the callee `any_member`, the walk over its fields, with the questions of the online step (rule 3, #3086)",
                                                        (:choice_reads_weights, :any_member) => "(interface) the method of any other estimator: it shares the callee `any_member`, the walk over its fields, with the questions of the online step (rule 3, #3072)",
                                                        (:choice_reads_weights, :pending_choice) => "(interface) the method of a time series regression: its callee `pending_choice` is a shared public verb, and the generic method walks the fields instead (rule 3, #3072)",
                                                        (:reads_active_mask, :folds) => "(interface) the method of a price level mean: its callee `folds` is the public verb of a statistic, and many functions call it (rule 3, #3074)",
                                                        (:folds_unwrapped, :supports_partial_fit) => "(interface) the method of any other prior: its callee `supports_partial_fit` is a shared public verb (rule 3, #3074)",
                                                        (:partial_fit!, :fold_optimiser) => "(interface) `partial_fit!` is the public verb of the step, and its callee `fold_optimiser` takes `emsk`, which a head that holds another optimiser passes, so many methods and callers share it (rule 3, #3070)",
                                                        (:assert_scenario_refit, :assert_scenario_model) => "(interface) `assert_scenario_model` walks the composites by their fields `pe`, `a_pe` and `f_pe`, so its composites call it: it is a function of its own, and its body does not move into `assert_scenario_refit` (#2109, #2116, #2097)",
                                                        (:opinion_pooling_cache, :forward_prior) => "(b) a keyword does not dispatch, and `forward_prior` must throw on a field that the type does not have: the `LowOrderPrior` arm of the writer is the one result type with a field `pc` (#2075, #2097)",
                                                        (:record_returns_source, :reconstruct_prior) => "(b) a dispatch problem: the source sits in a field of a `LowOrderPrior`, in the result that a `HighOrderPrior` wraps, and nowhere in a result of another type, so the writer has one method for each, as `opinion_pooling_cache` has (#2697)",
                                                        (:variance_risk_bounds_val, :Frontier) => "(interface) a public interface verb with one method for each form of a bound: the frontier method rebuilds the sweep in the units of the formulation through the constructor `Frontier`, whose keyword constructor takes no `factor`, as the other methods convert a number or a vector (rule 3, #2101, the review of #2072)",
                                                        (:variance_risk_bounds_val, :TrackedRiskBound) => "(interface) the twin of the frontier methods of this interface verb: it rebuilds the request of a tracking builder with the conversion of the formulation (rule 3, #2283)",
                                                        (:set_allocation_set_constraints!, :set_allocation_set_constraints!) => "public: (a) the direct call on a `BoundedAllocationSet`, `(model, set, w, X, pr = nothing)`, converts to the canonical form `(model, set, nothing)`, as the direct call on a programme set resolves its step to `(model, set, cbr)` (rule 5, #2102)",
                                                        (:expert_weighting_step, :ProjectionStep) => "(b) a constructor owns no default, so the `Nothing` arm stays in front of `ProjectionStep`: outside a fold the weighting of an `ExpertMixture` has no step (#2109, #2485)",
                                                        # src/18_ExpectedReturns (#2104).
                                                        (:expected_risk, :expected_return) => "(interface) the method of `ExpectedReturn` calls `expected_return`, a shared public verb (rule 3, #2104). The pair, not the name, is kept, because another pair of `expected_risk` is still pending",
                                                        (:expected_risk, :expected_ratio) => "(interface) the method of `ExpectedReturnRiskRatio` calls `expected_ratio`, a shared public verb (rule 3, #2104). The pair, not the name, is kept, because another pair of `expected_risk` is still pending",
                                                        # src/17_Optimisation outside the JuMP and the online optimisers (#2103).
                                                        (:update_time_dependent_estimator, :update_time_dependent_fields) => "(interface) the methods of `update_time_dependent_estimator` share the kernel, one for each family of optimiser that holds a schedule: each resolves the fields of its own type with it, then recurses into the optimisers that it holds. The families are not subtypes of one another, so no method of the verb can hold the kernel for the others. It is the case of `ERM_worst_case`, which four methods of `worst_case_distribution` share (rule 3, #2100, #2103)",
                                                        (:resolve_schedule_slot, :update_time_dependent_fields) => "(interface) one method for each kind of value in a field that holds a schedule: an estimator or an algorithm below the optimiser rebuilds through the kernel that the methods of `update_time_dependent_estimator` share, and the schedule, the optimiser and every other value take methods of their own (rule 3, #2644)",
                                                        (:reset_schedule_slot, :reset_time_dependent_fields) => "(interface) one method for each kind of value in a field that holds a schedule: an estimator or an algorithm below the optimiser resets through the kernel that the methods of `reset_time_dependent_estimator` share, and the schedule, the optimiser and every other value take methods of their own (rule 3, #2644)",
                                                        (:reset_time_dependent_estimator, :reset_time_dependent_fields) => "(interface) the methods of `reset_time_dependent_estimator` share the kernel, one for each family of optimiser that holds a schedule: each resets the fields of its own type with it, and the naive, clustering and JuMP methods then recurse into the optimisers that they hold. Four of them have one body in four files, so each stays beside its type. It is the case of `ERM_worst_case` (rule 3, #2100, #2103, the review of #2072)",
                                                        (:fit_finaliser_prior, :prior) => "(b) the `Nothing` arm throws a refusal of the `JuMPWeightFinaliser` that `prior(pe, nothing)` does not give, and the arms of a Prior Result and of an `Online` do not fit (case 3, #2111)",
                                                        # src/21_Pipeline/09_ObservationWindow.jl (#2534, #2548).
                                                        (:window_count, :split_count) => "(interface) `window_count` is the verb of a window length: the method of `CountOf` returns its count and the method of `FractionOf` calls `split_count`, the kernel that the splitters of `src/21_Pipeline` share (rule 3, #2548)",
                                                        (:failed_window_weights, :failed_hold_weights) => "(interface) the methods of `failed_window_weights` for a returns result and for a prices result call `failed_hold_weights`, the kernel that the failed answer of `NaiveOptimisation` shares, each on the matrix of its own type (rule 3, #2548)",
                                                        (:reset_time_dependent_step, :reset_time_dependent_fields) => "(interface) the method of `ObservationWindow` calls `reset_time_dependent_fields`, the kernel that the reset of the optimisers of `src/17_Optimisation` shares (rule 3, #2548)",
                                                        (:fold_factor_returns, :investable_returns_view) => "(b) the `Nothing` arm holds a policy: it builds the returns of the fold from `pred`, an argument that the callee does not take, and the pair selects between the returns of the caller and of the fold. The `::Nothing` method of `investable_returns_view` is on the mask, not on the returns (#2111, #2103)",
                                                        (:factory, :SubsetResamplingResult) => "(b) the keyword constructor of `SubsetResamplingResult` expands `w` through the investable mask, so a rebuild through it expands the weights twice: the positional constructor keeps them (#2101, #2103)",
                                                        (:assert_link_threshold, :assert_closed_unit_interval) => "(b) one method for each occupant of a slot that holds a number or an `AbstractLinkThreshold`: a rule checks its own fields, so its method does nothing (#3006)",
                                                        (:cross_sectional_structured_covariance, :cross_sectional_rescaled_covariance) => "(interface) one method for each kind of covariance estimator in the slot `ce`: a plain estimator takes the rescale alone, and the two wrappers add their rule to it (rule 3, #3006)",
                                                        (:member_solved, :fold_solved) => "(interface) 3 functions share the callee `fold_solved`, and the other method of `member_solved` walks the folds of a path (rule 3, #2317)",
                                                        (:cross_val_predict, :fit_and_predict) => "(interface) 3 functions share the callee `fit_and_predict` (rule 3, #2103)",
                                                        (:expected_risk, :realised_risk) => "(interface) one method for each type of prediction: 4 functions share the callee `realised_risk`, which holds the rule of a series with a gap (rule 3, #2103, #3146)",
                                                        (:online_step_fold, :partial_fit!) => "(interface) `partial_fit!` is a shared public verb (rule 3, #2103)",
                                                        (:online_wrapper_path, :schedule_wrapper_path) => "(interface) the method of a schedule: 2 functions share its callee `schedule_wrapper_path`, which the walk of the members of a `Blend` calls too (rule 3, #2861)",
                                                        (:partial_fit!, :online_step_fold) => "(interface) the public verb of a `ScheduledOnlineEstimator`: 3 functions share its callee `online_step_fold` (rule 3, #2861)",
                                                        (:resolve_member_schedules, :resolve_schedule_value) => "(interface) the method of a schedule of members: 3 functions share its callee `resolve_schedule_value`, which takes the walk of the slot (rule 3, #2861)",
                                                        (:resolve_slot_schedules, :resolve_schedule_value) => "(interface) the method of a schedule in a field that the step reads: 3 functions share its callee `resolve_schedule_value`, which takes the walk of the slot (rule 3, #2992)",
                                                        # src/19_FactorAttribution (#2105).
                                                        (:factor_attribution, :factor_attribution) => "public: (a) the rolling method on asset returns with no fees, `(w, pr, X, window)` or `(w, pr, rd, window)`, converts the call to the canonical form `(w, pr, X, nothing, window)`; the filled slot `fees = nothing` comes before `window`, so no trailing default holds it (rule 5, #2090, #2105)",
                                                        # src/21_Pipeline (#2106).
                                                        (:pipeline_step_factory, :factory) => "(b) a policy of the pipeline: only the optimiser and a nested pipeline take the weights. Its other method calls `factory`, a shared public verb (#2074, #2109, #2106)",
                                                        (:reset_time_dependent_step, :reset_time_dependent_estimator) => "(b) its `TimeDependent` arm throws for a fit with no folds, a job that differs from the method of the owner. Four functions share the callee (#2074, #2109, #2106)",
                                                        (:rewrap_step, :rebuild_struct) => "(b) the owner is the constructor `PipelineStep`, which `rebuild_struct` calls and which owns no default. The bare form is a choice of the pipeline (#2109, #2106)",
                                                        # src/05_Moments/40_RobustCovariance (#2649).
                                                        (:bounded_joint_fit, :converged_joint_fit) => "(interface) the method for a rule with no bound of the condition number: the step of the climb of `joint_fit_intensity` dispatches on the rule, and the method of `ConditionNumberIntensity` adds the test of `max_cond`. 2 functions share the callee `converged_joint_fit`, whose first check of the joint fit asks convergence alone (rule 3, #2649)")
    # The functions whose forward methods are interface methods, with the check that shows
    # it. #2072 adds a name after a check of each one.
    interface_functions = Dict{Symbol, String}(#
                                               # src/08_Phylogeny (#2175).
                                               :linkage_merges => "the interface verb of `AbstractLinkage`: its default method and the `WeightedLinkage` method each call a public seam that its `# Interfaces` section names, `generic_linkage_merges` or `nn_chain_merges`, so a linkage of a user calls the same seam (rule 3, #2175)",
                                               # src/02_Tools (#2089).
                                               :port_opt_view => "the leaf of the view traversal: 12 functions share its callee `nothing_scalar_array_view` (rule 3, #2089)",
                                               :obs_weights_index => "its mask method shares the callee `observed_weights` with `observed_sample` (rule 3, #2089)",
                                               :observed_long_run_form => "one method for each long-run form: 3 functions share its callee `long_run_quadratic_form` (rule 3, #2089)",
                                               :mean_test_rng => "the method of the bootstrap test of an interface verb that `# Interfaces` names: `resolve_rng` is a public verb that many functions share, and the default `nothing` drives no hook (rule 3, #2089)",
                                               # src/03_InputData (#2090).
                                               :gap_fill_seed => "rule 3: its callee `vector_to_scalar_measure` is a shared public verb",
                                               :apply_preprocessing => "rule 3: its callee `prices_to_returns` is a shared public verb",
                                               :fit_preprocessing => "rule 3: its callees `train_test_split`, a shared public verb, and `rebuild_struct`, which many functions share",
                                               :merge_column => "rule 3: its callee `merge_states` is a shared public verb",
                                               :buffer_asset_panel => "rule 3: four functions share its callee `sample_buffer_panel`",
                                               :attach_universe_masks => "rule 3: the callee of its method for a panel with no Panel Field is the constructor `AssetPanel`",
                                               # src/01_Base and src/20_AssetSelection.jl (#2876).
                                               :fraction_round => "one method for each `RoundingMode`: the floor modes call `fraction_floor` and the ceiling modes call `fraction_ceil`, which many readers of a fraction share (rule 3, #2876)",
                                               :rule_tail_count => "one method for each form of a tail: the `FractionOf` method calls `fraction_count`, the one reader of a fraction and its mode (rule 3, #2876, #3018)",
                                               # src/01_Base (#2088).
                                               :observed_weights => "a per-form method sends an `AbstractDynamicWeights` to `get_observation_weights`, a shared public verb (rule 3, #2088)",
                                               :online_state_seed => "each form seeds a buffer through the constructor of its state type, `SampleBufferState`, `ReturnsBufferState` or `PipelineBufferState` (rule 3, #2088)",
                                               :seed_window_path => "its vector method walks the elements through `element_path`, which four walks share, and its method of a schedule calls `schedule_wrapper_path`, which three walks share (rule 3, #2088, #3164)",
                                               :refit_wrapper_path => "its method of a collection walks the elements through `element_path`, which the other walks share, and its method of a schedule calls `schedule_wrapper_path`, which the walks of a schedule share (rule 3, #3094)",
                                               :online_entry_state => "its vector method walks the elements through `element_path`, which four walks share (rule 3, #2088)",
                                               :count_or_fraction => "its `Integer` method calls the constructor of `CountOf` (rule 3, #2088)",
                                               :cardinality_cap => "one method for each form of a cap: its method on a real number that is not an `Integer` calls `count_or_fraction`, which the constructor of each field of a part of a set shares (rule 3, #2305)",
                                               :neighbour_count => "one method for each form of the count: its method on a fraction calls `fraction_count`, the one reader of a fraction and its mode (rule 3, #2307, #3018)",
                                               # src/04_MatrixProcessing (#2091).
                                               :sample_matrix_processing! => "its method on every estimator other than `MatrixProcessing` calls `matrix_processing!`, an exported verb (rule 3, #2091)",
                                               :matrix_processing_step! => "one method for each step of `mp.order`: each step calls the declared verb of its field, `posdef!`, `denoise!`, `detone!` or `matrix_processing_algorithm!` (rule 3, #2091)",
                                               # src/06_Distance (#2094).
                                               :collapse_rows => "a public verb with one method for each collapse rule: its `LastActiveRow` method calls `last_active_rows`, which `readable_window_rows` shares (rule 3, #2094)",
                                               :readable_window_rows => "one method for each form of the mask of readable cells: the matrix form calls `last_active_rows`, which two functions share, and every other form calls `collapse_rows`, a public verb (rule 3, #2094)",
                                               :blend_similarity => "one method for each blend rule: both methods call `default_similarity`, a shared public verb and the hook of a blend rule of a user, which a defaulted slot of that verb would no longer reach (rule 3, #2397)",
                                               # src/08_Phylogeny (#2095).
                                               :reader_frames => "the case that rule 3 names: one method for each reader, and each calls `source_frames`, a shared public verb, or `field_frames`, which two functions share. The methods that call `field_frames` have one body in six files, so each stays beside its type (rule 3, #2095, the review of #2072)",
                                               :calc_distance_weighted_graph => "one method for each branch: the tree branch already weights its edges with the distance, so it calls `calc_weighted_adjacency_graph`, which 5 functions share (rule 3, #2095)",
                                               :separation_graph => "one method for each separation: the `PathLength` form calls `calc_distance_weighted_graph`, which two functions share (rule 3, #2095)",
                                               :centrality_graph => "one method for each polarity: the distance form calls `calc_distance_weighted_graph`, which two functions share, and the similarity form calls `calc_weighted_adjacency_graph`, which 5 functions share (rule 3, #2095)",
                                               # src/05_Moments/32_CrossSectionalFactorModel (#2093).
                                               :cross_sectional_regression => "its method on the two estimators shares the callee `cross_sectional_block_regression` with the carry fold (rule 3, #2093)",
                                               :cross_sectional_block_regression => "its callee `cross_sectional_regression` is a shared public verb (rule 3, #2093)",
                                               :factor_axis_positions => "two functions share its callee `label_positions` (rule 3, #2093)",
                                               :cross_sectional_diagnostic_factor_names => "one method for each form of the factor axis: two functions share `cross_sectional_design_labels`, and `reduce_factor_names` is a shared public verb (rule 3, #2093)",
                                               :descriptor_field_values => "its method on a Descriptor calls `descriptor`, a shared public verb (rule 3, #2093)",
                                               :lookback => "two functions share its callee `lookback_max` (rule 3, #2093)",
                                               :carry_lookback => "two functions share its callee `lookback_max` (rule 3, #2093)",
                                               :ew_state_buffer => "five functions share its callee `rolling_state_buffer` (rule 3, #2093). Its `Nothing` arm stays in front of it, case 3 of #2111: the callers of `rolling_state_buffer` in the lag Descriptors read a field whose type the compiler does not fix, so they must reject `nothing`. A `::Nothing` method on the callee raised six JET reports there (the review of #2072)",
                                               :exposure_active_fill! => "eight functions share its callee `descriptor_active_fill!` (rule 3, #2093)",
                                               :target_forecast_warmup => "two functions share its callee `target_forecast_insample` (rule 3, #2093)",
                                               :target_forecast_variances => "two functions share its callee `forecast_idiosyncratic_variances` (rule 3, #2093)",
                                               :forecast_target_history => "four functions share its callee `forecast_idiosyncratic_returns` (rule 3, #2093)",
                                               :folds_forecast_rows => "the query trait of a member: its method on `TargetReturnForecast` reads `target_forecast_folds` of its fields, which two functions share (rule 3, #2093)",
                                               :exposure_coverage_weights => "its callee `cross_sectional_diagnostic_weights` is a shared public verb (rule 3, #2093)",
                                               :descriptor_carry => "the generic method, for an estimator that carries no state, calls the constructor of `CarriedEstimators`, and the other methods walk the Descriptors (rule 3, #2093)",
                                               :orthogonal_forecast_rescale => "an interface verb: its default, for a rule that keeps the orthogonal part, calls the constructor of `ForecastSplitResult`, the public type of its contract, and the method of `OrthogonalPartCalibration` scales the part (rule 3, #2093)",
                                               :unseen_member_design => "an interface verb: its methods that change no observation call the constructor of `UnseenMemberDesignResult`, the public type of its contract, and the method of `ZeroUnseenMember` builds each change (rule 3, #2093)",
                                               # src/05_Moments (#2092).
                                               :library_covariance_estimator => "its callee is the constructor of `GeneralCovariance` (rule 3, #2092)",
                                               :standardisation_mean => "a public verb that a variance estimator with a mean estimator of its own extends: its generic method calls the constructor of `SimpleExpectedReturns` (rule 3, #2282)",
                                               :comovement_finalise => "2 functions share its callee `comovement_ratio` (rule 3, #2092)",
                                               :adopt_pinned_choice => "its composite methods rebuild through `rebuild_struct`, which many functions share, and its fallback is the leaf of the walk (rule 3, #2109, #2092)",
                                               :windowed_panel => "its callee `port_opt_view` is a shared public verb (rule 3, #2092)",
                                               :coskewness => "its Coverage Universe method of a panel shares the callee `coverage_panel_moment` with 7 other functions (rule 3, #2092)",
                                               :coverage_inner_corrected => "3 functions share its callee `partial_fit_corrected` (rule 3, #2092)",
                                               :supports_partial_fit => "its callee `folds` is a shared public verb, and a driver of the hook must call it (rule 3, #2089, #2092)",
                                               :mcd_reweight_message => "3 functions share its callee `mcd_correction_message` (rule 3, #2612)",
                                               :variance_observation_weights => "one method for each variance estimator that states the observation weights of every row: a `SimpleVariance` and a `GeneralCovariance` resolve `ve.w`, and a `Covariance` with no weights reads its inner estimator. 15 functions share its callee `fit_observation_weights` (rule 3, #2803)",
                                               # src/09_ConstraintGeneration (#2297).
                                               :position_constraints => "one method for each form of a resolved constraint: the `LinearConstraint` form calls the constructor of `PositionConstraint`, and the `nothing` and vector forms give another answer (rule 3, #2297)",
                                               # src/11_UncertaintySets (#2098).
                                               :calibration_series_vec => "one method for each series marker: the drawdown forms call `absolute_drawdown_vec` and `relative_drawdown_vec`, which 3 functions share each (rule 3, #2098)",
                                               :calibration_series_matrix => "one method for each series marker: the drawdown forms call `absolute_drawdown_arr`, which 3 functions share, and `relative_drawdown_arr`, which 2 functions share (rule 3, #2098)",
                                               # The portfolio quantities, src/13_Fees.jl to src/15_Tracking.jl (#2099).
                                               :lift_fee_rate => "one method for each form of a fee rate: the vector and the `nothing` forms call `expand_investable_weights`, which 13 functions share (rule 3, #2099)",
                                               # src/16_RiskMeasures (#2100).
                                               :sel => "one method for each form of a slot: the uncertainty-set forms call `ucs_selector`, which 2 functions share, and the other forms call `nothing_scalar_array_selector` (rule 3, #2100)",
                                               :owa_l_moment_crm => "2 functions share its callee `ncrra_weights` (rule 3, #2100)",
                                               :scalarised_degree => "2 functions share its callee `homogeneity_degree` (rule 3, #2100)",
                                               :supports_precomputed_returns => "a moment measure answers through `weight_independent_target`, which 2 functions share (rule 3, #2100)",
                                               :range_tails => "an interface verb: each method builds `RangeTails`, the public type of its contract, and the method of `GenericValueatRiskRange` passes the two tails that the caller stated (rule 3, #2113, #2100)",
                                               # src/10_Prior (#2097).
                                               :dup_elim_sum_view => "4 functions share its callee `dup_elim_sum_matrices` (rule 3, #2097)",
                                               :scenario_factory => "its callee `factory` is a shared public verb (rule 3, #2097)",
                                               :regression_factor_names => "its callee `cross_sectional_diagnostic_factor_names` is a shared public verb (rule 3, #2097)",
                                               :leverage_one_residuals => "4 functions share its callee `leverage_one_nan` (rule 3, #2097)",
                                               :cross_sectional_no_asset_prior => "3 functions share its callee `warned_no_asset_prior` (rule 3, #2602)",
                                               :forget_row_positions => "3 functions share its callee `set_row_key` (rule 3, #2097)",
                                               :systematic_processing! => "a public contract verb: its `::Nothing` arm on the empty slot has a body of its own, and its `SystematicRepair` method calls `sample_matrix_processing!`, which other functions share (rule 3, #2108, #2111, #2097)",
                                               # src/17_Optimisation/05_JuMP (#2101).
                                               :assert_norm_ceiling_role => "one method for each occupant of a slot that holds a norm ceiling: its method on a number calls `assert_nonempty_gt0_finite_val`, which many constructors share (rule 3, #2974)",
                                               :mip_key => "one method for each MIP space: 13 functions share its callee `state_key` (rule 3, #2101)",
                                               :mip_bit_space => "its callee is the constructor of a type, `AssetMIPSpace` (rule 3, #2101)",
                                               :mip_ss_space => "one method for each MIP space: the asset and subset spaces own their big-M constant, and the factor and concentration forms call the constructor of a type, `AssetMIPSpace`, under the prefix of their call, so another form gives another key (rule 3, #2878)",
                                               :convex_budget => "one method for each form of the net budget: the `BudgetCosts` form calls `rebuild_struct`, which many functions share, with `xbgt = false` (rule 6). The forms with no MIP form, a number, a `BudgetRange`, a `BudgetMarketImpact` and `nothing`, are the identity, another answer than a constructor gives (rules 2 and 3, #2133)",
                                               :mip_wx! => "one method for each MIP space: the asset form calls `get_w`, a shared public verb, and the factor form calls `shared_get`, which 45 functions share (rule 3, #2101)",
                                               :set_retcode => "one method for each Result type: each calls `rebuild_struct`, which many functions share, or the constructor of `JuMPOptimisationResult`, whose keyword form would expand the weights twice (rule 3, #2101)",
                                               :ucs_expected_return => "one method for each shape of the mean set: the method of a set that is not fitted gives the nominal return through `dot_scalar`, which 11 functions share, so `resolved_expected_return` holds one body for every set (rule 3, #2185)",
                                               # The online optimisers, src/17_Optimisation/09_OnlineOptimisation_a.jl, 09_OnlineOptimisation_b.jl and 10_OnlinePortfolioSelection (#2102).
                                               :step_fallback => "its callee `partial_fit!` is a shared public verb (rule 3, #2102)",
                                               :gram_geometry => "one method for each geometry: the `GramProjection` method binds the matrix through `rebuild_struct`, which many functions share, and every other geometry comes back unchanged (rule 3, rule 6, #2102)",
                                               :held_sides => "one method for each indicator bundle: the `HeldIndicators` method sets the sides of the bounds of a call through `rebuild_struct`, which many functions share, and every other bundle carries its sign in its bits and comes back unchanged (rule 3, rule 6, #2372)",
                                               :raise_long_scale! => "one method for each indicator bundle: each names the binary of its long gate, `ib`, `ilb` or `xb`, and calls `raise_mip_gate_scale!`, which 3 functions share. `long_bin` cannot stand in, because the gate is found by its binary variable (rule 3, #2881)",
                                               :raise_short_scale! => "one method for each indicator bundle: each names the binary of its short gate, `ib`, `isb` or `xb`, and calls `raise_mip_gate_scale!`, which 3 functions share. `short_bin` of a sign bundle is the expression `1 - xb`, not the binary that registers the gate (rule 3, #2881)",
                                               :rule_state_view => "its callee `port_opt_view` is a shared public verb (rule 3, #2102)",
                                               :exposure_rows_needed => "one method for each entry of a linear-constraint slot: an exposure row answers through `rows_needed` of its space, a shared public verb (rule 3, #2588)",
                                               :exposure_fit_gaps => "one method for each entry of a linear-constraint slot: an exposure row answers through `space_fit_gaps` of its space, a public verb that a user space extends (rule 3, #2591)",
                                               :buffer_column_view => "19 functions share its callee `sample_buffer` (rule 3, #2102)",
                                               :rule_state_seed => "one method for each rule: the forecast-reading rules share one method on `ForecastReadingRule`, which calls `forecaster_seed`, a function of its own (rule 3, #2102, the review of #2072)",
                                               :predictor_state_seed => "2 functions share its callee `forecaster_seed` (rule 3, #2102)",
                                               :predictor_state_view => "its callee `port_opt_view` is a shared public verb, and no other method of `predictor_state_view` calls it, so no driver gives the same answer (rule 3, #2089, #2102)",
                                               :blend_member_view => "its callee `port_opt_view` is a shared public verb, and the method of a `Pipeline` member returns the member, where the verb refuses a `Pipeline` (rule 3, #2531)",
                                               :blend_member_result => "its callee `optimise` is a shared public verb, and the methods of a `Pipeline` and a `PipelineResult` member fit or return the member, where the verb refuses a `Pipeline` (rule 3, #2531)",
                                               :blend_prediction => "2 methods of `blend_prediction` share the callee `blend_fold`, one for a fold and one for each fold of a path, so no one method can hold its body (rule 3, #2535)",
                                               :step_blend_member => "one method for each kind of member: an estimator calls `partial_fit!`, a shared public verb, a `Pipeline` checks its input first, a Result is held, and a schedule or an unresolved `Online` is refused (rule 3, #2536)",
                                               :read_out_blend_member => "its callee `optimise` is a shared public verb, and the methods of a `Pipeline` and a Result member fit or return the member (rule 3, #2536)",
                                               :blend_member_wrapper_path => "5 functions share its callee `element_path`, and the method of a schedule answers `nothing` (rule 3, #2536)",
                                               :blend_returns_result => "one method for each state of a `Blend`: its callee `returns_result` is a shared verb, the buffer gives its data, and no state refuses (rule 3, #2536)",
                                               :assert_online_blend_member => "one method for each kind of member: 4 functions share its callee `assert_online_entry`, a `Pipeline` checks its input first, and a Result passes (rule 3, #2536)",
                                               :carry_blend_member => "one method for each kind of member: an estimator calls `carry_fold_state`, which 3 functions share, and a `Pipeline` maps the memory of its optimisation step to its input universe (rule 3, #2624)",
                                               :fold_context_names => "one method for each state of a row owner: a `Blend` forwards to its state, a returns buffer holds the names, and the buffer of `Online(blend)` reads the names of its data through `input_universe`, which 4 functions share (rule 3, #2624)",
                                               :reprojection => "its callee `project` is a shared public verb (rule 3, #2102)",
                                               :blend_projection => "its callee `project` is a shared public verb (rule 3, #2102)",
                                               :loss_mask => "one method for each objective: the `LogWealth` method calls `relative_mask`, a shared public verb, because log wealth prices every active asset (rule 3, #2405)",
                                               :beside_iterate! => "one method for each form of the forecaster state: a state of the type that the iterate state holds is written in place, a state of another type goes to the constructor of `AllocationIterateState`, and `nothing` keeps nothing. The write in place and the `nothing` are other answers than a new state, so the function dispatches over the forms and stays (rule 3, #2491)",
                                               :optimiser_coverage_flags => "one method for each kind of optimiser: an optimiser with no prior, or a result, calls `window_coverage_flags`, which 3 functions share, on the raw rows, and the other methods read the frame of the prior of the fit (rule 3, #2503)",
                                               # src/18_ExpectedReturns (#2104).
                                               :difference_risk => "its method of `ExpectedReturn` calls `resolved_expected_return`, which 5 functions share (rule 3, #2104)",
                                               # src/18_ExpectedReturns (#2990).
                                               :believed_true_count => "one method for each form of the belief: zero, a `CountOf` and a `FractionOf`, whose method calls `fraction_count`, the one reader of a fraction and its mode (rule 3, #2990)",
                                               # src/17_Optimisation outside the JuMP and the online optimisers (#2103).
                                               :moved_weight_levels => "the optional interface verb of `AbstractWeightFinaliser`: its default gives `nothing`, and the `IterativeWeightFinaliser` and `EntropicWeightFinaliser` methods each call a public seam that the `# Interfaces` section names, `bounded_weight_levels`, so a finaliser of a user calls the same seam (rule 3, #2985). The `EuclideanWeightFinaliser` method calls `euclidean_weight_levels`, which the `JuMPWeightFinaliser` method shares (rule 3, #3105)",
                                               :level_weights => "the optional interface verb of `AbstractWeightFinaliser`: its default gives the limit book, and the `IterativeWeightFinaliser` method calls `active_level_weights`, a public seam that the `EntropicWeightFinaliser` method also calls (rule 3, #2946)",
                                               :finaliser_moves_weights => "the optional interface verb of `AbstractWeightFinaliser`: its default calls `weights_break_bounds`, which `opt_weight_bounds` and `programme_finalised_weights` also read, and a finaliser that moves weights inside their bounds adds a method (rule 3, #2946)",
                                               :minimiser_levels => "one method for each norm and geometry: the `LpNorm` method and the method of the objectives with no power each call `powered_weight_levels`, with another power (rule 3, #2946)",
                                               :blend_member_levels => "one method for each kind of Weights Source and Result: its callee `weight_levels` is a shared public verb (rule 3, #2985)",
                                               :with_position_id => "its callee is the constructor of a type, `MultiPeriodPredictionResult` (rule 3, #2103)",
                                               :fold_evaluation => "one method for each scheme: each builds the record `FoldEvaluation`, the constructor of a type (rule 3, #2103)",
                                               :reader_coverage_flags => "one method for each form of a reader of a split: any reader calls `coverage_flags`, which 7 functions share, an optimiser calls `optimiser_coverage_flags`, which 4 functions share, and a vector of candidates intersects their flags (rule 3, #2503)",
                                               :scorer_ranking => "one method for each form of the return of a member under `s_sca = EachValue()`: a value vector is checked and scaled, an index keeps one candidate whatever `n_best` is, and any other form meets the refusal. Its callee `finite_candidate_order` is the verb of the order, which 2 functions share (rule 3, #2001)",
                                               # src/16_RiskMeasures (#2903).
                                               :assert_quantile_level => "one method for each formulation of the Value-at-Risk: the empirical quantile calls `assert_closed_unit_interval`, a formulation with no method of its own calls `assert_unit_interval`, and many constructors share both callees (rule 3, #2903)",
                                               # src/19_FactorAttribution (#2105).
                                               :attribution_idiosyncratic_covariance => "4 functions share its callee `assert_attribution_field`, the check of a field of the block (rule 3, #2105)",
                                               :attribution_lag => "3 functions share its callee `cross_sectional_regression_lag`: the exposure IC and the regression diagnostics read it too (rule 3, #2105)",
                                               :attribution_fold_weights => "3 functions share its callee `weight_path`: the net returns and the cross-validation read it too (rule 3, #2105)",
                                               :attribution_unknown_block => "2 functions share its callee `attribution_unknown_rows`: the predicted attribution reads it too (rule 3, #2105)",
                                               :attribution_standalone => "4 functions share its callee `attribution_finite`, the repair of a non-finite entry (rule 3, #2105)",
                                               :attribution_row_key => "one method for each kind of block: each builds the record `AttributionRowKey`, the constructor of a type (rule 3, #2113, #2105)",
                                               :attribution_key_pair => "one method for each pair of keys: the method on two vectors builds the record `RowKeyPair`, the constructor of a type (rule 3, #2113, #2105)",
                                               :attribution_unknown_kinds => "one method for each rule: a preset builds `KindwiseUnknown`, the public type of its shape, and a `KindwiseUnknown` is its own answer (rule 3, #2113, #2105)",
                                               # src/21_Pipeline (#2106).
                                               :group_returns_view => "10 functions share its callee `shared_series_fit` (rule 3, #2106)",
                                               :group_frames => "2 functions share its callee `pipeline_frames` (rule 3, #2106)",
                                               :maybe_inject_step => "2 functions share its callee `inject_context` (rule 3, #2106)",
                                               :universe_names => "one method for each state of a stepped Pipeline: the buffer of `Online(pipe)` reads the names of its data through `input_universe`, which 2 functions share, a returns buffer holds the names, and the fold route reads the Fold Context of the row owner (rule 3, #2477)",
                                               :apply_fitted_step => "one method for each kind of step and of data: each calls `apply_preprocessing`, a shared public verb, or `apply_fitted_steps`, which 2 functions share. #2074 keeps it as (b) (rule 3, #2106)",
                                               :fitted_step_keeps_observations => "its callee `keeps_observations` is a shared public verb (rule 3, #2106)",
                                               :pipeline_lens => "2 functions share its callee `parse_lens` (rule 3, #2106)",
                                               :step_online_member => "3 functions share its callee `pipeline_online_member` (rule 3, #2106)",
                                               :assert_online_owner => "3 functions share its callee `assert_online_entry` (rule 3, #2106)",
                                               :window_bigger_is_better => "its callee `bigger_is_better` is a shared public verb (rule 3, #2106)",
                                               :window_values => "its callee `asset_scores` is a shared public verb (rule 3, #2106)",
                                               :owner_coverage_flags => "one method for each owner of the rows of a pipeline: a prior reads its own frame, an optimiser calls `optimiser_coverage_flags`, which 4 functions share, and any other owner calls `coverage_flags`, which 7 functions share (rule 3, #2503)",
                                               :weight_mass_grid => "2 functions share its callee `pipeline_lens_val_grid` (rule 3, #2106)")
    # The debt that #2072 removes. Do not add a pair: fix the wrapper. #2107 removed the last
    # pair.
    pending_forwards = Set{Tuple{Symbol, Symbol}}()

    # ------------------------------------------------------------- the type census

    # An abstract type the package declares with exactly one concrete subtype and no
    # reference outside the declarations. `subtypes` is not used: the suite runs every
    # test file in one process, so it would also see the subtypes the tests declare.
    declared = CH.declared_types(PO)
    children = Dict{Symbol, Vector{Symbol}}()
    for (n, T) in declared
        S = supertype(T)
        S === Any && continue
        S0 = Base.unwrap_unionall(S)
        parentmodule(S0) === PO &&
            haskey(declared, nameof(S0)) &&
            push!(get!(children, nameof(S0), Symbol[]), n)
    end
    flagged_types = Symbol[]
    for (n, T) in declared
        isabstracttype(T) || continue
        kids = get(children, n, Symbol[])
        length(kids) == 1 &&
            !isabstracttype(declared[kids[1]]) &&
            get(refs, n, 0) == 0 &&
            push!(flagged_types, n)
    end
    sort!(flagged_types)

    #=
    The allow-list of abstract types. Each names the realistic future application the type
    is the seam for, or the `# Interfaces` section that already states its contract. A type
    that gains a second subtype, or a method that dispatches on it, is no longer flagged and
    its entry is stale.
    =#
    kept_types = Dict{Symbol, String}(#
                                      :AbstractCrossSectionalRegressionResult => "a second cross-sectional regression result, a robust or a constrained fit",
                                      :AbstractJuMPResult => "a second JuMP result carrier, one that keeps the model",
                                      :AbstractGraphRequirement => "carries an `# Interfaces` section: an Open Family, each consumer of an Exogenous Graph states its own requirements (#2165)",
                                      :AbstractPenalisedRegressionTarget => "carries an `# Interfaces` section: an Open Family",
                                      :AbstractSearchCrossValidationResult => "carries an `# Interfaces` section: an Open Family",
                                      :AbstractShrunkExpectedReturnsEstimator => "a second shrinkage estimator beside `ShrunkExpectedReturns`, kept by default by #1859 (ADR 0222)",
                                      :AbstractBaseGerberIQCovariance => "carries an `# Interfaces` section: an Open Family",
                                      :AbstractBaseHierarchicalOptimisationResult => "carries an `# Interfaces` section: an Open Family",
                                      :AbstractBaseJuMPOptimisationResult => "a second JuMP optimisation result beside `JuMPOptimisationResult`",
                                      :AbstractBaseSmythBrobyCovariance => "carries an `# Interfaces` section: an Open Family",
                                      :AbstractBootstrapUncertaintySetEstimator => "carries an `# Interfaces` section: an Open Family",
                                      :AbstractHierarchicalScalariser => "the max and sum scalarisers beside `MinimumScalariser`",
                                      :AbstractInverseMatrixSparsificationAlgorithm => "a second sparsification beside `LoGo`, a graphical lasso",
                                      :AbstractOptimisationModelResult => "carries an `# Interfaces` section: an Open Family")

    # ------------------------------------------------------------- the assertions

    # Floors on the census itself: a parser that quietly stopped matching would satisfy
    # every assertion below with an empty list. Measured 2026-09-21: 2765 names, of which
    # 34 flagged, and 19 flagged abstract types.
    @test length(defs) > 2000
    @test sum(values(refs)) > 50_000
    @test length(flagged) >= 20
    @test length(flagged_types) >= 10

    # A flagged name outside the allow-list is a pure forward with at most one caller, and
    # is inlined at that caller; a dead one is deleted. Both directions are named, so a
    # failure says which name moved and which way.
    unkept = [n for n in flagged if !haskey(kept, n)]
    stale = sort!([n for n in keys(kept) if !(n in flagged)])
    @test ("pure forwards with at most one caller, outside the allow-list", unkept) ==
          ("pure forwards with at most one caller, outside the allow-list", Symbol[])
    @test ("allow-list entries no longer flagged", stale) ==
          ("allow-list entries no longer flagged", Symbol[])
    unkept_types = [n for n in flagged_types if !haskey(kept_types, n)]
    stale_types = sort!([n for n in keys(kept_types) if !(n in flagged_types)])
    @test ("single-subtype abstract types nothing codes against, outside the allow-list",
           unkept_types) ==
          ("single-subtype abstract types nothing codes against, outside the allow-list",
           Symbol[])
    @test ("allow-list types no longer flagged", stale_types) ==
          ("allow-list types no longer flagged", Symbol[])

    # A public entry is public, and a private entry carries a reason. An entry that says
    # "public" for a name that is no longer declared so has lost its justification.
    for (n, why) in kept
        @test !isempty(why)
        if startswith(why, "public")
            @test (n, Base.ispublic(PO, n)) == (n, true)
        end
    end

    # The forward census (#2071). The floor guards the parser: measured 2026-11-13, 375
    # forward methods of 229 names.
    @test sum(length, values(forwards)) > 200
    forward_kept(pair) = haskey(kept, pair[1]) ||
                         haskey(interface_functions, pair[1]) ||
                         haskey(kept_forwards, pair) ||
                         pair in pending_forwards
    unkept_forwards = [(pair, forwards[pair])
                       for pair in flagged_forwards if !forward_kept(pair)]
    @test ("forwards outside the allow-lists: give each form to the owner",
           unkept_forwards) ==
          ("forwards outside the allow-lists: give each form to the owner",
           Tuple{Tuple{Symbol, Symbol}, Vector{Tuple{String, Int}}}[])
    stale_forwards = sort!([pair
                            for pair in union(keys(kept_forwards), pending_forwards)
                            if !haskey(forwards, pair)])
    @test ("forward entries no longer flagged: delete the entry", stale_forwards) ==
          ("forward entries no longer flagged: delete the entry", Tuple{Symbol, Symbol}[])
    flagged_names = Set(first.(flagged_forwards))
    stale_interfaces = sort!([n for n in keys(interface_functions) if !(n in flagged_names)])
    @test ("interface functions no longer flagged: delete the entry", stale_interfaces) ==
          ("interface functions no longer flagged: delete the entry", Symbol[])
    @test isempty(intersect(keys(kept_forwards), pending_forwards))
    for (pair, why) in kept_forwards
        @test !isempty(why)
        if startswith(why, "public")
            @test (pair, Base.ispublic(PO, pair[1])) == (pair, true)
        end
    end
    for (n, why) in interface_functions
        @test !isempty(why)
    end
    # Pinned on the wrappers that #2071 removed.
    for n in
        (:pipeline_data_view, :pipeline_asset_view, :windowed_estimator_suggest, :_Frontier,
         :declare_held_indicators!, :declare_long_short_indicators!,
         :declare_sign_indicators!, :_no_bounds_risk_measure,
         :_no_bounds_no_risk_expr_risk_measure, :exposure_transform,
         :expand_idiosyncratic_covariance, :expand_vector, :simple_variance_kernel,
         :expand_held_member, :expand_investable_columns, :reduce_member_scores,
         :weighted_coverage_covariance, :coverage_keyword_mask, :expand_factor_mu,
         :time_dependent_entry_needs_previous_weights)
        @test (n, isdefined(PO, n)) == (n, false)
    end
    # Pinned on the wrappers of the online optimisers that #2102 removed.
    for n in (:assert_stateless_prior, :context_timestamps, :projection_programme,
              :largest_forecast_split, :update_online_member, :expert_allocation_set,
              :scale_rows, :prior_investable_mask)
        @test (n, isdefined(PO, n)) == (n, false)
    end
    # Pinned on the wrappers and the builders of the performance summary that #2104 removed.
    for n in
        (:population_entries, :prediction_entries, :summarise_returns, :summary_options,
         :summary_entry)
        @test (n, isdefined(PO, n)) == (n, false)
    end
    # Pinned on the wrappers of the factor attribution that #2105 removed.
    for n in
        (:attribution_active_mask, :attribution_returns_entry, :attribution_trim_basis,
         :attribution_finite_rows, :attribution_window_basis, :attribution_expand_errors,
         :attribution_no_errors)
        @test (n, isdefined(PO, n)) == (n, false)
    end
    # Pinned on the wrappers of the pipeline that #2106 removed.
    for n in
        (:run_uncertainty_step, :run_constraint_step, :pipeline_step_is_time_dependent,
         :update_time_dependent_step, :pipeline_cross_val_predict, :merge_held_data,
         :update_online_step, :copy_step_states, :pipeline_held_timestamps, :fold_pipeline)
        @test (n, isdefined(PO, n)) == (n, false)
    end
    # Pinned on the wrapper of the plotting extension that #2107 removed. The census does not
    # load the extension, so the pin reads the source text.
    for n in ("risk_contribution_figure",)
        @test (n, filter(f -> occursin(n, read(f, String)), files)) == (n, String[])
    end

    # Pinned on the three units ADR 0168 named and the one dead-end the build removed.
    @test !isdefined(PO, :diagonal_geometry)
    @test !isdefined(PO, :assert_diagonal_bound)
    @test !isdefined(PO, :resolve_turnover)
    @test !isdefined(PO, :set_budget_costs!)
    @test !hasfield(AdaptiveSubgradient, :proj)
    @test !Base.ispublic(PO, :DiagonalProjection)
end
