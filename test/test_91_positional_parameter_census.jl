#=
`.github/instructions/julia-source-code.instructions.md` § *A bound on a type parameter by its
position is guarded by a census* states the rule, and this file is its gate (#2695).

A method such as `prior(pe::EmpiricalPrior{<:Any, <:Any, Nothing}, X)` selects on the third type
parameter of `EmpiricalPrior`, the type of its field `horizon`. A field added before `horizon`
makes the method read another field, with no error at the definition. `fold_prior_step` of
`CrossSectionalFactorPrior` broke this way once (#2662). The maintainer kept the dispatch on
2026-12-07, and asked for this census in place of a rewrite of the methods.

`code_health/positional_parameters.jl` is the reader, and it is included and not copied, so the
refresh command and this census read the same map. `code_health/positional_parameters_baseline.toml`
holds one row for each struct that a method reads by position: each read parameter, and the fields
whose declared type uses it. The census fails when a row changes, when a struct or a parameter is
read with no row, and when a row records one that no method reads. Each failure names the methods
that read the struct.

The extension packages load here, so the census reads the methods of every extension whichever
test files ran before this one in the same worker. The census walks the global method table, which
Julia has from 1.12 on, so the file skips the census on an older Julia.

The fixture modules sit OUTSIDE the `@testset`, because a struct is declared only at the top
level, and the include sits there for the reason that `test_49_coverage_attribution_census.jl`
gives.
=#
module PositionalParameterCensus
include(joinpath(@__DIR__, "..", "code_health", "positional_parameters.jl"))
end

# A struct, and each kind of method that the reader must tell apart.
module PositionalFixtureBefore
struct S{A, B <: Real}
    a::A
    b::Vector{B}
end
struct Free{A}
    a::A
end
free(x::Free) = x.a
loose(x::S{<:Any, <:Real}) = x.a
reads_type(x::S{Nothing}) = x.b
reads_bound(x::S{<:Any, <:Integer}) = x.a
reads_body(x::S{<:Any, B}) where {B} = B
reads_twice(x::S{A}, y::A) where {A} = y
reads_nested(x::Vector{<:S{<:Any, Int}}) = x
(s::S{Int})(y) = s.a + y
# Julia writes the body of a method with keywords, and the declared type of each keyword, into a
# keyword body whose name starts with `#`, and a closure has a signature of its own.
reads_kw_body(x::S{<:Any, B}; k = 1) where {B} = B(k)
reads_kw_type(; s::S{Nothing} = S(nothing, [1])) = s
reads_closure(xs) = map((x::S{<:Any, Int}) -> x.a, xs)
reads_inner(x::Vector{S{T, T} where {T <: Real}}) = x
# The members of a `Union` are alternatives, so `T` relates no two positions here.
reads_union(x::Union{S{T, Int}, S{T, Float64}}) where {T} = x
# `@eval` of an expression with no line writes each method at `none:0`.
for (f, T) in ((:no_line_int, Int), (:no_line_float, Float64))
    @eval $(Expr(:(=), Expr(:call, f, Expr(:(::), :x, :(S{<:Any, $T}))), :x))
end
# A macro that drops the lines writes its closure at `none:0`, and the census names the method
# that makes the closure.
macro noline(ex)
    return esc(Base.remove_linenums!(ex))
end
closure_in_macro(xs) = @noline map((x::S{<:Any, Int}) -> x.a, xs)
# A constructor for some of the parameters reads them in its first slot.
S{Nothing}(b::Vector{B}) where {B} = S(nothing, b)
# A bound that the body makes reads as one in the signature does. An application that a
# constructor hands to `new`, a free bound and a call of the bare name do not.
const SNothing = S{Nothing}
loose_in_body(x) = isa(x, S{<:Any, <:Real}) ? S(x.a, x.b) : x
reads_in_isa(x) = isa(x, S{<:Any, <:Integer})
reads_in_assert(x) = x::S{Nothing}
reads_in_alias(x) = x isa SNothing
reads_in_where(x::S{A}) where {A} = x isa S{A, Int}
reads_at_run_time(x, y) = x isa S{typeof(y)}
# The body of a generated function is a closure with no line, named by the generated method.
@generated reads_in_generator(x) = :(x isa $(S{Nothing}))
struct OnlyBody{A, B}
    a::A
    b::B
    OnlyBody(a::A, b::B) where {A, B} = new{A, B}(a, b)
end
in_body(x) = isa(x, OnlyBody{<:Any, Nothing})
end

# The same structs with a field added before `b`, and the same methods.
module PositionalFixtureAfter
struct S{Z, A, B <: Real}
    z::Z
    a::A
    b::Vector{B}
end
loose(x::S{<:Any, <:Any, <:Real}) = x.a
reads_type(x::S{Nothing}) = x.b
struct OnlyBody{Z, A, B}
    z::Z
    a::A
    b::B
end
in_body(x) = isa(x, OnlyBody{<:Any, Nothing})
end

@testset "Positional parameter census: a moved field is checked against each method that reads it (#2695)" begin
    using PortfolioOptimisers, StatsPlots, GraphRecipes, CovarianceEstimation, Test
    P = PositionalParameterCensus.PositionalParameters

    if VERSION < v"1.12"
        @test_skip "the census walks Core.methodtable, which Julia has from 1.12 on"
    else
        @testset "the reader tells a bound by position from a free parameter" begin
            F = PositionalFixtureBefore
            c = P.census([F])
            # `Free` has no reader, and `loose` and `loose_in_body` read no parameter of `S`.
            # The constructor that the struct definition writes is not a reader. A keyword body
            # and a closure are named by the definition that holds them.
            @test sort!(collect(keys(c.fields))) == ["OnlyBody", "S"]
            constructor(m) = m.sig <: Tuple{Type, Vararg}
            readers = Dict(string(m.name) => ps
                           for (m, ps) in c.readers["S"] if !(constructor(m)))
            @test readers ==
                  Dict("reads_type" => [1], "reads_bound" => [2], "reads_body" => [2],
                       "reads_twice" => [1], "reads_nested" => [2], "S" => [1],
                       "reads_kw_body" => [2], "reads_kw_type" => [1],
                       "reads_closure" => [2], "reads_inner" => [1, 2],
                       "reads_union" => [2], "no_line_int" => [2], "no_line_float" => [2],
                       "closure_in_macro" => [2], "reads_in_isa" => [2],
                       "reads_in_assert" => [1], "reads_in_alias" => [1],
                       "reads_in_where" => [1, 2], "reads_at_run_time" => [1],
                       "reads_in_generator" => [1])
            # `S{Nothing}(b)` is the one constructor that reads.
            @test [ps for (m, ps) in c.readers["S"] if constructor(m)] == [[1]]
            # A struct that only a body reads has its row, and `new{A, B}` is no reader.
            @test [string(m.name) => ps for (m, ps) in c.readers["OnlyBody"]] ==
                  ["in_body" => [2]]
            @test c.fields["OnlyBody"] == Dict(2 => ["b"])
            @test c.fields["S"] == Dict(1 => ["a"], 2 => ["b"])
            @test P.row_text("S", c.fields["S"]) == "S = { 1 = [\"a\"], 2 = [\"b\"] }"
            # A struct of an extension has a module in its key, which TOML must not split.
            @test P.row_text("Ext.S", c.fields["S"]) ==
                  "\"Ext.S\" = { 1 = [\"a\"], 2 = [\"b\"] }"
            @test isempty(P.problems(c, c.fields))
        end

        @testset "a field added before a read parameter fails and names the methods" begin
            before = P.census([PositionalFixtureBefore]).fields
            after = P.census([PositionalFixtureAfter])
            ps = P.problems(after, before)
            @test length(ps) == 2
            @test occursin("S parameter 1 was the type of a, and it is now the type of z.",
                           ps[2])
            @test occursin(r"test_91_positional_parameter_census\.jl:\d+ reads 1: reads_type\(::",
                           ps[2])
            @test occursin("A field or a parameter moved.", ps[2])
            # A struct that only an `isa` in a body reads fails the same way, and the failure
            # names the method that holds the `isa`.
            @test occursin("OnlyBody parameter 2 was the type of b, and it is now the type of a.",
                           ps[1])
            @test occursin(r"test_91_positional_parameter_census\.jl:\d+ reads 2: in_body\(::",
                           ps[1])
            # A struct with no row, and a row with no reader, fail too.
            @test all(p -> occursin("has no row", p), P.problems(after, Dict()))
            stale = P.problems(P.Census(Dict(), Dict()), before)
            @test length(stale) == 2
            @test all(p -> occursin("no method reads it by position", p), stale)
        end

        @testset "every struct that a method reads by position has its row" begin
            po = PortfolioOptimisers
            mods = P.library_modules(po)
            # Every extension is loaded, so their methods are read too.
            @test length(mods) == 4
            c = P.census(mods)
            # Floors on the census itself, measured on 2026-12-08: a reader that matched
            # nothing would pass with an empty baseline.
            @test length(c.fields) > 100
            @test c.fields["EmpiricalPrior"][3] == ["horizon"]
            ps = P.problems(c, P.read_baseline())
            if !isempty(ps)
                println("Positional parameter census:\n\n", join(ps, "\n\n"))
                println("\nA field or a parameter of a struct moved, or a method reads a struct ",
                        "by position that the baseline does not record. Make each method above ",
                        "read the field it means, then run\n    julia -t 1 --project=test ",
                        "code_health/positional_parameters.jl refresh")
            end
            @test isempty(ps)
        end
    end
end
