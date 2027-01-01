@testset "Numeric coercion census: a numeric type is derived, never coerced" begin
    using Test

    #=
    Issue #876. A numeric type must be read off the arguments with `eltype`, `typeof`,
    `real` and `promote_type`, and the arithmetic must widen it. The Authority is
    `.github/instructions/julia-source-code.instructions.md` § *Numeric types come from
    the data*.

    Before the commit that added this file, the library wrapped a derived type in `float`
    at sites spread over more than thirty files. The wrapper reads as a harmless
    defensive measure and is not one: `float(Int)` is `Float64`, so ONE integer argument
    inside a `promote_type` widened the whole computation to `Float64`, and a `Float32`
    caller lost its precision with no error and no warning. The same wrapper decided for
    every number type the library has never seen.

    Nothing enforced the rule, and the idiom spread by copy: a new file took the line from
    its neighbour. This census stops that. It reads the source as text rather than through
    dispatch, because the breach is a spelling and a spelling is what a reader copies.

    `nextfloat` and `prevfloat` step a value and coerce nothing, so the pattern below
    refuses a match that carries an identifier character before it.

    Issue #994. `float(` is not the only spelling of the breach: naming a concrete float
    type directly decides the same thing, and for the same reasons. `NAMED_FLOAT` reads
    that spelling. Two readings of a concrete type name are legitimate and it must let
    both past. A **type parameter or annotation** converts nothing, so the lookbehind
    refuses a `{` and the missing `(` refuses `::Float64` and `Float64[]`. A **literal**
    of that type states a constant rather than converting a derived one, so the pattern
    requires an identifier character after the parenthesis.

    Issue #1061. Two more spellings of the same breach passed the two patterns above.
    `NAMED_FLOAT_BROADCAST` reads the broadcast form of a named type, `Float64.(x)`,
    which `NAMED_FLOAT` missed because the dot sits between the name and the
    parenthesis. `FILL_LITERAL` reads a `NaN` or `Inf` literal filled into an array,
    `fill(NaN, n)`: the literal is `Float64`, so the array is `Float64` whatever the data,
    and the eight sites that stood in `src/` were each a breach with the data in hand — a
    Welford state has `X`, a graph traversal has the connection matrix, a JuMP model has
    its value type, and the free weight bounds take the `datatype` every caller already
    passed. A constant filled in a derived type is spelled `fill(convert(T, NaN), n)`.

    2026-09-26. Sessions repaired an integer input over and over, first with `float(` and
    then, once this census refused that spelling, with a type derived from a division:
    `typeof(one(T) / one(T))`, `typeof(zero(T) / one(Int))`. Both decide for a type that
    needed no repair. `float` turns a `Rational` into a `Float64`, and a division lands in
    whatever type a number type defines for it. The maintainer ruled that a site takes the
    type of its data and repairs an integer only, through ONE guard:
    `float_if_integer` in `src/02_Tools/03_TypeUtilities.jl`. `GUARD` is the one line
    that may call `float`, and `DIVISION_TYPE` reads the division spelling. A type derived
    from an operation that leaves every type, such as `typeof(sqrt(one(Tf)))` or a division
    by a square root, is not a repair, so the pattern reads a division of a bare `one`,
    `zero` or `oneunit` by another of them or by a literal only.

    Issue #1808. `AngularDistance` took its working type from
    `promote_type(eltype(a), eltype(b), Float64)`, and its `Distances.result_type` from
    `promote_type(a, b, Float64)`. A concrete float type as an argument of `promote_type`
    sets a floor on the width: a `Float32` feature matrix gave a `Float64` distance matrix
    under every collapse of the default `FeatureDistance`. No pattern above read that
    spelling. `PROMOTE_FLOAT` reads it. A type parameter such as `Vector{Float64}` names a
    container and sets no floor, so the lookbehind refuses a `{` as `NAMED_FLOAT` does.

    Issue #1972. The maintainer ruled on 2026-11-03 that integer data are supported only
    where an integer is the natural type of the data. A continuous kernel reads returns,
    prices, exposures, weights, moments, regressions or distances, and it no longer repairs
    an integer type: before the ruling, `float_if_integer` had about 144 call sites in 61
    files, and the worst of them copied and converted the data on every observation. The
    carriers that a user builds now convert integer data once, at construction, and a
    kernel downstream takes the type of its data with `eltype`. `ENTRY` lists every file
    that may call `float_if_integer`, with the count of its calls. A new call is a new
    entry point, or a site whose integer is a natural type, and each is a decision that a
    reviewer must see. The file that defines the function is out of the count.

    What the census does not read is what carries no `(`: `zeros(Float64, n)` and its
    siblings name a concrete type for an allocation, and `convert(Float64, x)` names one
    for a conversion. Neither spelling stands in `src/` or `ext/` today. Add the pattern
    with the site, not before it, so that the census is never a rule with no reader.

    Issue #2397. The census reads a spelling, and it cannot read a type that a value brings
    at run time. Three sites widened a `Float32` blend and a `Float32` walk to `Float64` and
    named no float type: `inv(n)` of an `Int` count of parts, `.^ inv(p)` of an `Int`
    exponent, and the `Float64` rate of a default decay in `promote_type(eltype(M),
    eltype(ws))`. The text `inv(n)` is the same for an `Int` and for a float, so a pattern
    for it reds on correct sites. A `Float32` case in the test file of the kernel catches
    this class, and each of the three sites has one.
    =#

    ROOT = normpath(joinpath(@__DIR__, ".."))
    SCOPE = [joinpath(ROOT, "src"), joinpath(ROOT, "ext")]

    files = String[]
    for dir in SCOPE
        for (dp, _, fns) in walkdir(dir)
            for fn in fns
                if endswith(fn, ".jl")
                    push!(files, joinpath(dp, fn))
                end
            end
        end
    end
    @test !isempty(files)

    # A coercion of a type or a value into a float, spelled as a call or as a broadcast.
    COERCE = r"(?<![\w.])float\.?\("
    # An index rounded in one type and converted in another, which `ceil(Int, x)` and its
    # siblings do in one step and in one type.
    ROUND_THEN_CONVERT = r"\b(?:Int|Int8|Int16|Int32|Int64|Int128|UInt|UInt8|UInt16|UInt32|UInt64|UInt128)\(\s*(?:ceil|floor|round|trunc)\("
    # A concrete float type used as a converter, which decides the width the arguments
    # were going to derive. The lookbehind lets a type parameter past, and the trailing
    # identifier character lets a literal past.
    NAMED_FLOAT = r"(?<![\w.{])(?:Float16|Float32|Float64|BigFloat|ComplexF16|ComplexF32|ComplexF64)\(\s*[A-Za-z_]"
    # A concrete float type used as a broadcast converter, which decides the same thing
    # for every element.
    NAMED_FLOAT_BROADCAST = r"(?<![\w.{])(?:Float16|Float32|Float64|BigFloat|ComplexF16|ComplexF32|ComplexF64)\.\(\s*[A-Za-z_]"
    # A float literal filled into an array, whose element type is then the literal's.
    FILL_LITERAL = r"\bfill\(\s*-?(?:NaN|Inf)\b"
    # A working type read off a division of constants, which repairs an integer input by
    # deciding the type of every input.
    DIVISION_TYPE = r"\btypeof\(\s*(?:one|zero|oneunit)\(.*?\)\s*/\s*(?:(?:one|zero|oneunit)\(|\d)"
    # A concrete float type as an argument of `promote_type`, which sets a floor on the
    # width of every input. The argument list may hold two levels of nested calls.
    PROMOTE_FLOAT = r"\bpromote_type\((?:[^()]|\((?:[^()]|\([^()]*\))*\))*?(?<![\w.{])(?:Float16|Float32|Float64|BigFloat|ComplexF16|ComplexF32|ComplexF64)\b"
    # The one line that may call `float`: the guard that repairs an integer type and keeps
    # every other type.
    GUARD = ("src/02_Tools/03_TypeUtilities.jl",
             "float_if_integer(::Type{T}) where {T <: Integer} = float(T)")
    # A call of the guard. A backtick or a dot before it is prose or a qualified name in a
    # docstring, not a call in the code.
    REPAIR = r"(?<![\w.`])float_if_integer\("
    #=
    Every file that may call `float_if_integer`, with the count of its calls (#1972).

      - The four carriers that a user builds convert integer data at construction: the
        Panel Fields (and the lazy lift `RepeatedObservations`), `PricesResult` and
        `ReturnsResult`.
      - The price ingestion layer floats an integer price type in `absence_type`.
      - `panel_read_eltype` reads the integer codes of a `CategoricalPanelField`, which a
        read can fill with a fraction.
      - A feature distance averages the integer count of a metric such as `Hamming`.
      - A forecast can be an integer score. The bound of a flat cross-section of a forecast
        book reads the precision of the forecast type (#3096).
      - A graph traversal reads a `Bool` or integer connection matrix, and its distances
        must hold `Inf`.
      - `dependency_exposure` takes bare weights from the user, and a row with no graph in
        force must hold `NaN` (#2173).
      - The sums of integer weights stay exact integers, wider than a machine integer. The
        quotient of two of them takes the floating-point type of the narrow sum, and not a
        `BigFloat` (#3044).
    =#
    ENTRY = Dict("src/01_Base/09_ObservationWeights.jl" => 3,
                 "src/03_InputData/01_AssetPanel.jl" => 2,
                 "src/03_InputData/02_AssetPanelBuilder.jl" => 2,
                 "src/03_InputData/05_ExogenousGraph/01_ExogenousGraph.jl" => 1,
                 "src/03_InputData/06_PricesResult.jl" => 5,
                 "src/03_InputData/07_PriceIngestion.jl" => 1,
                 "src/03_InputData/10_ReturnsResult.jl" => 5,
                 "src/03_InputData/20_PanelFieldValues.jl" => 1,
                 "src/05_Moments/09_Histogram.jl" => 3,
                 "src/05_Moments/32_CrossSectionalFactorModel/07_ReturnForecasts/10_ForecastPortfolios.jl" =>
                     1, "src/06_Distance/05_FeatureDistance.jl" => 1,
                 "src/06_Distance/06_FeatureDistanceActiveRows.jl" => 2,
                 "src/08_Phylogeny/06_DBHT/03_GraphTraversal.jl" => 1,
                 "src/24_Report/08_DependencyExposureMethods.jl" => 2)
    repairs = Dict{String, Vector{String}}()

    #=
    A site the rule owns and another ticket ships. Each entry maps a file to the fragment
    of the one line the census forgives there, and the census asserts that the fragment is
    still found, so the entry reds the build when its ticket lands and it is not removed.
    The dictionary is empty: the last entry, `unify_gaps` naming `Float64` as the
    unification target of a price panel, was shipped by issue #1002 under ADR 0135, which
    derives the target from the series.
    =#
    EXEMPT = Dict{String, String}()

    #=
    Issue #1827. The maintainer ruled that the library supports a type narrower than
    `Float64` on a best-effort basis. Where that type cannot hold the answer, and a fix
    would make the `Float64` default worse or cost a compromise that gives nothing back,
    the site promotes the type with `promote_type(typeof(x), Float64)`, and a `!!! warning`
    admonition in the docstring states it. This is not the breach of #1808: that site
    widened a computation that `Float32` holds. Each entry maps a file to the fragment of
    the one line the census admits there. The census asserts that the fragment is still
    found and that the file still holds a warning, so a stale entry reds the build.
    =#
    RULED = Dict("src/05_Moments/30_RegimeAdjusted/09_MahalanobisLevelClosure.jl" => "promote_type(typeof(decay), Float64)")

    #=
    Issue #3221. A tolerance is a threshold that the user states, and not data, so its type
    is the user's own: `0`, `1 // 4`, `1.0f-12` and `big"1e-30"` each state one. A step to
    the next float needs a float, and `float_if_integer` keeps a `Rational`, which has no
    next float. Each entry maps a file to the one line that takes the float of such a
    threshold. The census asserts that the line is still found.
    =#
    STATED = Dict("src/23_Aliases.jl" => "lb = float(tol)")

    coerced = String[]
    stated = String[]
    rounded = String[]
    named = String[]
    broadcast = String[]
    filled = String[]
    divided = String[]
    promoted = String[]
    admitted = String[]
    forgiven = String[]
    guarded = String[]
    for f in files
        rel = relpath(f, ROOT)
        exempt = get(EXEMPT, replace(rel, '\\' => '/'), nothing)
        ruled = get(RULED, replace(rel, '\\' => '/'), nothing)
        for (i, line) in enumerate(eachline(f))
            if occursin(COERCE, line)
                if replace(rel, '\\' => '/') == GUARD[1] && strip(line) == GUARD[2]
                    push!(guarded, "$rel:$i: $(strip(line))")
                elseif get(STATED, replace(rel, '\\' => '/'), nothing) == strip(line)
                    push!(stated, "$rel:$i: $(strip(line))")
                else
                    push!(coerced, "$rel:$i: $(strip(line))")
                end
            end
            if occursin(REPAIR, line) && replace(rel, '\\' => '/') != GUARD[1]
                push!(get!(repairs, replace(rel, '\\' => '/'), String[]),
                      "$rel:$i: $(strip(line))")
            end
            if occursin(DIVISION_TYPE, line)
                push!(divided, "$rel:$i: $(strip(line))")
            end
            if occursin(PROMOTE_FLOAT, line)
                if !isnothing(ruled) && occursin(ruled, line)
                    push!(admitted, "$rel:$i: $(strip(line))")
                else
                    push!(promoted, "$rel:$i: $(strip(line))")
                end
            end
            if occursin(ROUND_THEN_CONVERT, line)
                push!(rounded, "$rel:$i: $(strip(line))")
            end
            if occursin(NAMED_FLOAT, line)
                if !isnothing(exempt) && occursin(exempt, line)
                    push!(forgiven, "$rel:$i: $(strip(line))")
                else
                    push!(named, "$rel:$i: $(strip(line))")
                end
            end
            if occursin(NAMED_FLOAT_BROADCAST, line)
                push!(broadcast, "$rel:$i: $(strip(line))")
            end
            if occursin(FILL_LITERAL, line)
                push!(filled, "$rel:$i: $(strip(line))")
            end
        end
    end

    if !isempty(coerced)
        @info "Sites that coerce a numeric type with `float`:\n" * join(coerced, "\n")
    end
    @test isempty(coerced)

    if !isempty(rounded)
        @info "Sites that round an index and then convert it:\n" * join(rounded, "\n")
    end
    @test isempty(rounded)

    if !isempty(named)
        @info "Sites that name a concrete float type as a converter:\n" * join(named, "\n")
    end
    @test isempty(named)

    if !isempty(broadcast)
        @info "Sites that name a concrete float type as a broadcast converter:\n" *
              join(broadcast, "\n")
    end
    @test isempty(broadcast)

    if !isempty(filled)
        @info "Sites that fill an array with a float literal:\n" * join(filled, "\n")
    end
    @test isempty(filled)

    if !isempty(divided)
        @info "Sites that read a working type off a division; take the type of the data with `eltype`:\n" *
              join(divided, "\n")
    end
    @test isempty(divided)

    if !isempty(promoted)
        @info "Sites that promote with a concrete float type; derive the type off the operation that widens it, such as `typeof(acos(one(T)))`:\n" *
              join(promoted, "\n")
    end
    @test isempty(promoted)
    # The pattern reads the spelling that #1808 removed, and it lets a type parameter past.
    @test occursin(PROMOTE_FLOAT, "T = promote_type(eltype(a), eltype(b), Float64)")
    @test occursin(PROMOTE_FLOAT, "promote_type(a, b, Float64)")
    @test !occursin(PROMOTE_FLOAT, "promote_type(Vector{Float64}, typeof(x))")
    @test !occursin(PROMOTE_FLOAT, "typeof(acos(one(promote_type(a, b))))")

    # Every ruled promotion is still a site, and its file still warns of it.
    @test length(admitted) == length(RULED)
    for f in keys(RULED)
        @test occursin("!!! warning", read(joinpath(ROOT, f), String))
    end

    # The guard is still where the census looks for it, so its one allowance is not stale.
    @test length(guarded) == 1
    # Every threshold that takes its float is still a site.
    @test length(stated) == length(STATED)

    # Only the entry points and the sites of a natural integer repair an integer type, and
    # each holds the count of calls that `ENTRY` states. A count that falls is a stale entry.
    unlisted = String[]
    for (f, hits) in repairs
        if get(ENTRY, f, 0) != length(hits)
            append!(unlisted, hits)
        end
    end
    if !isempty(unlisted)
        @info "Sites that repair an integer type outside the entry points of integer data. A continuous kernel takes the type of its data with `eltype`, and the carrier converts integer data at construction (#1972). A new entry point, or a site whose integer is a natural type, goes into `ENTRY`:\n" *
              join(sort!(unlisted), "\n")
    end
    @test isempty(unlisted)
    @test Set(keys(repairs)) == Set(keys(ENTRY))
    @test occursin(REPAIR, "Tf = float_if_integer(eltype(X))")
    @test !occursin(REPAIR, "the type `float_if_integer(T)` of the data")
    @test !occursin(REPAIR, "PortfolioOptimisers.float_if_integer(Int)")

    # Every exemption is still a site. One that is not has been shipped, and the entry that
    # forgives it must go with it.
    @test length(forgiven) == length(EXEMPT)
end
