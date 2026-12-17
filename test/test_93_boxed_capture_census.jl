#=
`.github/instructions/julia-source-code.instructions.md` § *A closure captures no boxed variable*
states the rule, and this file is its gate (#2871).

Julia boxes a local variable that a closure captures when the function assigns it more than once,
or when the closure assigns it (`Core.Box`). Lowering makes this choice before inference, so the
box holds a value of no known type, and each read of it is a dynamic call. The lowered body of the
method that makes the closure holds the box, as `x = Core.Box()` or `x = Core.Box(v)`.

The census reads the lowered body of each method of the package and of its loaded extensions:
the keyword bodies, the macros, the methods that an `@eval` writes and the closures that a JuMP
macro writes for a container included. A box that `KEEP` does not name fails it. A method that a
test file adds to a module of the package has its file under `test/`, so the census does not read
it.

`code_health/positional_parameters.jl` is the one reader of the method table, which Julia has from
1.12 on, so the file skips the census on an older Julia. The extension packages load here, so the
census reads the methods of both extensions whichever test files ran before this one in the same
worker. The fixture module and the include sit OUTSIDE the `@testset` for the reasons that
`test_91_positional_parameter_census.jl` gives.
=#
module BoxedCaptureCensus
include(joinpath(@__DIR__, "..", "code_health", "positional_parameters.jl"))
end

# Each shape that boxes a capture, and each form that does not.
module BoxedCaptureFixture
# The argument is assigned again after the closure captures it.
function rebound(x)
    f = () -> x
    x = x + 1
    return f()
end
# The closure assigns a variable of the function.
function counted(xs)
    n = 0
    foreach(_ -> (n += 1), xs)
    return n
end
# A local function that calls itself captures its own name.
function recursive(n)
    fact(k) = k <= 1 ? 1 : k * fact(k - 1)
    return fact(n)
end
# A comprehension is a closure, and a branch assigns its capture a second time.
function branched(x, flag)
    y = x
    if flag
        y = 2x
    end
    return [y + i for i in 1:2]
end
# The forms that remove the box: a `Ref`, a new name, `let`, `local` and a loop.
function counted_ref(xs)
    n = Ref(0)
    foreach(_ -> (n[] += 1), xs)
    return n[]
end
function renamed(x)
    y = x + 1
    f = () -> y
    return f()
end
function let_bound(x, flag)
    y = x
    if flag
        y = 2x
    end
    return let y = y
        [y + i for i in 1:2]
    end
end
function shadowed(x)
    g() = (local x = 1; x)
    x = 2
    return g() + x
end
end

@testset "Boxed capture census: a closure captures no boxed variable (#2871)" begin
    using PortfolioOptimisers, StatsPlots, GraphRecipes, Test

    PP = BoxedCaptureCensus.PositionalParameters
    BOX = GlobalRef(Core, :Box)

    # The name of the function of the source that wrote `m`. Julia names a keyword body
    # `#f#12` and a closure `#f##0`.
    function source_name(m::Method)
        s = String(m.name)
        return startswith(s, "#") ? String(first(split(s[2:end], "#"))) : s
    end
    # The names of the variables that the lowered body of `m` boxes, in the order of the body.
    function boxed(m::Method)
        ci = PP.lowered(m)
        out = String[]
        ci === nothing && return out
        for st in ci.code
            if Meta.isexpr(st, :(=)) &&
               st.args[1] isa Core.SlotNumber &&
               Meta.isexpr(st.args[2], :call) &&
               st.args[2].args[1] == BOX
                push!(out, String(ci.slotnames[st.args[1].id]))
            end
        end
        return out
    end
    # Every box of the methods `ms` whose file `place` maps to a key, as `key => [line, names]`.
    function boxes(ms, place)
        found = Dict{Tuple{String, String}, Vector{Tuple{Int, Vector{String}}}}()
        for m in ms
            file = place(String(m.file))
            file === nothing && continue
            names = boxed(m)
            isempty(names) && continue
            push!(get!(found, (file, source_name(m)), Tuple{Int, Vector{String}}[]),
                  (Int(m.line), names))
        end
        return found
    end

    if VERSION < v"1.12"
        @test_skip "the census walks the method table, which Julia has from 1.12 on"
    else
        @testset "the reader finds each shape that boxes a capture" begin
            ms = PP.library_methods([BoxedCaptureFixture])
            found = boxes(ms, f -> f)
            names = Dict(k[2] => sort!(unique(reduce(vcat, last.(v)))) for (k, v) in found)
            @test names ==
                  Dict("rebound" => ["x"], "counted" => ["n"], "recursive" => ["fact"],
                       "branched" => ["y"])
            @test BoxedCaptureFixture.counted_ref(1:3) == BoxedCaptureFixture.counted(1:3)
            @test BoxedCaptureFixture.let_bound(1, true) ==
                  BoxedCaptureFixture.branched(1, true)
        end

        mods = PP.library_modules(PortfolioOptimisers)
        # Both extensions load above, so a box in either one is in reach.
        @test length(mods) == 3
        root = pkgdir(PortfolioOptimisers)
        # The path of a file of the package under `src/` or `ext/`, or `nothing`.
        function place(file)
            rel = isabspath(file) ? relpath(file, root) : file
            return startswith(rel, "src/") || startswith(rel, "ext/") ? rel : nothing
        end
        found = boxes(PP.library_methods(mods), place)

        #=
        Each function that keeps a box, keyed by `file => function`, with the boxed names and the
        reason. A closure that must assign a variable of the function holds it in a `Ref`, so no
        entry is expected here.
        =#
        KEEP = Dict{Tuple{String, String}, Tuple{Vector{String}, String}}()

        unlisted = String[]
        for (key, hits) in found
            names = sort!(unique(reduce(vcat, last.(hits))))
            if get(KEEP, key, (String[], ""))[1] != names
                for (line, ns) in hits
                    push!(unlisted, "$(key[1]):$line ($(key[2])): $(join(ns, ", "))")
                end
            end
        end
        if !isempty(unlisted)
            @info "Closures that box a captured variable. Give a value that replaces a captured variable a new name, or make it one expression; declare `local` the own variables of a local function; hold a value that the closure advances in a `Ref`; write a local function that calls itself as a loop. A box that must stay goes into `KEEP` with its reason:\n" *
                  join(sort!(unlisted), "\n")
        end
        @test isempty(unlisted)
        stale = sort!([k for k in keys(KEEP) if !haskey(found, k)])
        if !isempty(stale)
            @info "Entries of `KEEP` that no longer name a box:\n" *
                  join(string.(stale), "\n")
        end
        @test isempty(stale)
        @test all(v -> !isempty(v[2]), values(KEEP))
    end
end
