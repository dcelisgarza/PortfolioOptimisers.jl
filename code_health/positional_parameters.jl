#!/usr/bin/env julia
#
# The census of the methods that select on a type parameter of a struct by its position.
#
#     julia -t 1 --project=test code_health/positional_parameters.jl
#     julia -t 1 --project=test code_health/positional_parameters.jl refresh
#
# A method such as `prior(pe::EmpiricalPrior{<:Any, <:Any, Nothing}, X)` selects on the third type
# parameter of `EmpiricalPrior`, which is the type of the field `horizon`. A field added before
# `horizon`, or a parameter moved, makes the method read another field. Julia gives no error at the
# definition, and the call takes another method or none (#2662). The library keeps this dispatch
# (the ruling of 2026-12-07, #2695), and this census guards it.
#
# The census walks every method that the package and its loaded extensions define, the keyword
# bodies and the closures included, and every struct of theirs that an argument of a method names
# with a bound on a parameter. A parameter is read by position when the bound is not the one of the
# struct: a type in place of a type variable, a type variable with a narrower bound, or a type
# variable that the signature or the body of the method uses again. The census reads each bound
# that the lowered body of a method makes in the same way, such as the one of an `isa` test or a
# type assertion. It then maps each read parameter to the fields whose declared type uses it.
#
# `code_health/positional_parameters_baseline.toml` holds that map, one row per struct, for the
# parameters that some method reads. `test/test_91_positional_parameter_census.jl` is the gate: it
# includes this file, and it fails when the map of a row changes, when a method reads a struct or a
# parameter that no row records, and when a row records one that no method reads. Each failure
# names the methods that read the struct. The methods are not in the baseline: the census finds
# them in the loaded code at each run, so a new method that reads a recorded parameter changes no
# row.
#
# The bare command prints what the gate would report. `refresh` writes the baseline after the
# methods that a failure names read the fields they mean. The script loads the package and the two
# packages of its extensions, so it runs in the test environment.

module PositionalParameters

using TOML

const ROOT = normpath(joinpath(@__DIR__, ".."))
const NAME = "positional_parameters_baseline.toml"

"""
    walk_type(f, x)

Call `f` on each `DataType` inside the type `x`: the parameters of a `DataType`, the members of a
`Union`, the bounds and the body of a `UnionAll`, and the element of a `Vararg`. A type variable is
not entered here, because the `UnionAll` that binds it walks its bounds once.
"""
function walk_type(f, x)
    if x isa DataType
        f(x)
        foreach(p -> walk_type(f, p), x.parameters)
    elseif x isa Union
        walk_type(f, x.a)
        walk_type(f, x.b)
    elseif x isa UnionAll
        walk_type(f, x.var.lb)
        walk_type(f, x.var.ub)
        walk_type(f, x.body)
    elseif x isa Core.TypeofVararg
        isdefined(x, :T) && walk_type(f, x.T)
    end
    return nothing
end

"""
    count_vars!(counts, x)

Add to `counts` one use of each type variable that the type `x` names as a parameter, a `Union`
member, a bound or a `Vararg` element. The members of a `Union` are alternatives, and a value
matches one of them, so a variable counts as many uses as the member that uses it most. In
`LoHiOrderMoment{<:Any, Nothing}`, which is
`Union{LowOrderMoment{T, Nothing}, HighOrderMoment{T, Nothing}} where T`, `T` is used once.
"""
function count_vars!(counts::IdDict{TypeVar, Int}, x)
    if x isa TypeVar
        counts[x] = get(counts, x, 0) + 1
    elseif x isa DataType
        foreach(p -> count_vars!(counts, p), x.parameters)
    elseif x isa Union
        a = count_vars!(IdDict{TypeVar, Int}(), x.a)
        b = count_vars!(IdDict{TypeVar, Int}(), x.b)
        for v in union(keys(a), keys(b))
            counts[v] = get(counts, v, 0) + max(get(a, v, 0), get(b, v, 0))
        end
    elseif x isa UnionAll
        count_vars!(counts, x.var.lb)
        count_vars!(counts, x.var.ub)
        count_vars!(counts, x.body)
    elseif x isa Core.TypeofVararg
        if isdefined(x, :T)
            count_vars!(counts, x.T)
        end
        isdefined(x, :N) && count_vars!(counts, x.N)
    end
    return counts
end

"""
    mentions(x, v::TypeVar) -> Bool

Whether the type `x` uses the type variable `v`. A `UnionAll` that binds a variable of its own
under the same object hides `v` in its body.
"""
function mentions(x, v::TypeVar)
    if x === v
        return true
    elseif x isa TypeVar
        return mentions(x.lb, v) || mentions(x.ub, v)
    elseif x isa DataType
        return any(p -> mentions(p, v), x.parameters)
    elseif x isa Union
        return mentions(x.a, v) || mentions(x.b, v)
    elseif x isa UnionAll
        return mentions(x.var.lb, v) ||
               mentions(x.var.ub, v) ||
               (x.var !== v && mentions(x.body, v))
    elseif x isa Core.TypeofVararg
        return (isdefined(x, :T) && mentions(x.T, v)) ||
               (isdefined(x, :N) && mentions(x.N, v))
    end
    return false
end

"""
    lowered(m::Method) -> Union{Nothing, Core.CodeInfo}

The lowered body of `m`, or `nothing` when it is not available, as for a generated function.
"""
function lowered(m::Method)
    try
        return Base.uncompressed_ast(m)
    catch
        return nothing
    end
end

"""
    sparams_in_body(ci) -> Union{Nothing, Set{Int}}

The indices of the static parameters that the lowered body `ci` reads, or `nothing` when the
body is not available, which the census reads as a use of each one.
"""
function sparams_in_body(ci::Union{Nothing, Core.CodeInfo})
    if ci === nothing
        return nothing
    end
    used = Set{Int}()
    function visit(x)
        if x isa Expr
            if x.head === :static_parameter
                push!(used, x.args[1])
            else
                foreach(visit, x.args)
            end
        end
        return nothing
    end
    foreach(visit, ci.code)
    return used
end

"""
    library_struct(T::DataType, mods) -> Bool

Whether `T` is a struct with type parameters that one of the modules `mods` declares. A closure and
a generated name start with `#`, and the census leaves them out.
"""
function library_struct(T::DataType, mods)
    if !(parentmodule(T) in mods)
        return false
    end
    if !(isstructtype(T))
        return false
    end
    if isempty(T.parameters)
        return false
    end
    return !startswith(string(nameof(T)), '#')
end

"""
    struct_key(T::DataType, mods) -> String

The name of the row of `T`: its own name in the package, and `Module.Name` in an extension.
"""
function struct_key(T::DataType, mods)
    M = parentmodule(T)
    return M === first(mods) ? string(nameof(T)) : string(nameof(M), '.', nameof(T))
end

"""
    parameter_fields(T::DataType) -> Vector{Vector{String}}

For each type parameter of the struct `T`, by position, the fields whose declared type uses it.
"""
function parameter_fields(T::DataType)
    body = Base.unwrap_unionall(T.name.wrapper)
    names = fieldnames(body)
    return [String[string(names[j]) for j in eachindex(names) if mentions(body.types[j], p)]
            for p in body.parameters]
end

"""
    narrows(d::TypeVar, p::TypeVar) -> Bool

Whether the type variable `p` of a signature bounds a parameter more narrowly than `d`, the
parameter that the struct declares. A bound that names another type variable relates two
positions, and it counts as narrower.
"""
function narrows(d::TypeVar, p::TypeVar)
    if !(all(b -> b isa Type, (d.lb, d.ub, p.lb, p.ub)))
        return true
    end
    return !(d.ub <: p.ub) || !(p.lb <: d.lb)
end

"""
    Constant(x)

A constant that a lowered body names, such as a global or a literal. Its one field holds `Any`,
so a body that names a thousand functions compiles one method, where `Some(x)` would compile one
for the type of each.
"""
struct Constant
    x::Any
end

"""
    BodyVar(lb, ub)

A type variable that the lowered body makes, such as the one of `<:Integer` in
`isa(x, S{<:Any, <:Integer})`. Each bound is a [`Constant`](@ref), or `nothing` when the census
cannot read it.
"""
struct BodyVar
    lb::Union{Nothing, Constant}
    ub::Union{Nothing, Constant}
end

"""
    StaticParameter()

A static parameter of the method, a `where` variable, as the body reads it.
"""
struct StaticParameter end

"""
    body_value(x, ssa, slots)

What the census knows of the argument `x` of a statement of a lowered body: a
[`Constant`](@ref), a [`BodyVar`](@ref), a [`StaticParameter`](@ref), or `nothing` for a value that
only the run time knows.
"""
function body_value(x, ssa::Vector{Any}, slots::Dict{Int, Any})
    if x isa Core.SSAValue
        return ssa[x.id]
    elseif x isa Core.SlotNumber
        return get(slots, x.id, nothing)
    elseif x isa GlobalRef
        return isconst(x.mod, x.name) ? Constant(getglobal(x.mod, x.name)) : nothing
    elseif x isa QuoteNode
        return Constant(x.value)
    elseif x isa Expr
        return x.head === :static_parameter ? StaticParameter() : nothing
    end
    return Constant(x)
end

"""
    constant_type(v) -> Union{Nothing, Type}

The type that the value `v` of [`body_value`](@ref) holds, or `nothing`.
"""
constant_type(v) = v isa Constant && v.x isa Type ? v.x : nothing

"""
    bound(v) -> Union{Nothing, Constant}

The bound of a type variable that a body makes, from the value `v` of [`body_value`](@ref).
"""
bound(v) = v isa Constant ? v : nothing

"""
    narrows(d::TypeVar, v::BodyVar) -> Bool

Whether the type variable `v` that a body makes bounds a parameter more narrowly than `d`, the
parameter that the struct declares. A bound that the census cannot read counts as narrower.
"""
function narrows(d::TypeVar, v::BodyVar)
    lb = constant_type(v.lb)
    ub = constant_type(v.ub)
    if !(all(b -> b isa Type, (d.lb, d.ub, lb, ub)))
        return true
    end
    return !(d.ub <: ub) || !(lb <: d.lb)
end

"""
    applied_positions(W::UnionAll) -> Tuple{DataType, Vector{Union{Nothing, Int}}}

The struct that `W{...}` applies, and for each argument of the application, the position of the
struct that it fills. `W` is the name of the struct, or an alias that fills some positions already.
"""
function applied_positions(W::UnionAll)
    D = Base.unwrap_unionall(W)
    pos = Union{Nothing, Int}[]
    x = W
    while x isa UnionAll
        v = x.var
        push!(pos, D isa DataType ? findfirst(p -> p === v, D.parameters) : nothing)
        x = x.body
    end
    return D, pos
end

"""
    body_bounds!(visit, read, ci::Core.CodeInfo, mods)

Read each bound on a parameter of a struct of `mods` that the lowered body `ci` makes, such as
`isa(ucs, EllipsoidalUncertaintySet{<:Any, <:Any, <:MuUncertaintySetClass})`. The lowering makes
`S{...}` a call of `Core.apply_type`, and `<:T` a call of `Core.TypeVar`. A position of the
application is read when its argument is a type, a static parameter, a type variable with a narrower
bound than the struct declares, or a value that only the run time knows. `read(D, i)` records it.
The application that a constructor hands to `new` is no read. `visit` walks each constant type that
the body names, such as an alias of `S{Nothing}`.
"""
function body_bounds!(visit, read, ci::Core.CodeInfo, mods)
    code = ci.code
    news = Set{Int}()
    for st in code
        e = st isa Expr && st.head === :(=) ? st.args[2] : st
        if e isa Expr && e.head in (:new, :splatnew) && e.args[1] isa Core.SSAValue
            push!(news, e.args[1].id)
        end
    end
    ssa = Any[nothing for _ in code]
    slots = Dict{Int, Any}()
    function constant(v)
        T = constant_type(v)
        if T !== nothing
            walk_type(visit, T)
        end
        return nothing
    end
    for (j, st) in enumerate(code)
        target, e = if st isa Expr && st.head === :(=)
            (st.args[1], st.args[2])
        else
            (nothing, st)
        end
        v = nothing
        if e isa Expr && e.head === :call
            vals = Any[body_value(a, ssa, slots) for a in e.args]
            foreach(constant, vals)
            f = vals[1] isa Constant ? vals[1].x : nothing
            if f === Core.TypeVar && length(vals) in (2, 3, 4)
                v = if length(vals) == 2
                    BodyVar(Constant(Union{}), Constant(Any))
                elseif length(vals) == 3
                    BodyVar(Constant(Union{}), bound(vals[3]))
                else
                    BodyVar(bound(vals[3]), bound(vals[4]))
                end
            elseif f === Core.apply_type && !(j in news) && length(vals) >= 3
                apply_bounds!(read, vals[2], view(vals, 3:length(vals)), mods)
            end
        elseif !(e isa Expr)
            v = body_value(e, ssa, slots)
            constant(v)
        end
        ssa[j] = v
        if target isa Core.SlotNumber
            slots[target.id] = v
        end
    end
    return nothing
end

"""
    apply_bounds!(read, W, args, mods)

Call `read(D, i)` for each position `i` of the struct `D` that `W{args...}` reads, as
[`body_bounds!`](@ref) states.
"""
function apply_bounds!(read, W, args, mods)
    if !(W isa Constant && W.x isa UnionAll)
        return nothing
    end
    D, pos = applied_positions(W.x)
    if !(D isa DataType && library_struct(D, mods))
        return nothing
    end
    decl = Base.unwrap_unionall(D.name.wrapper).parameters
    for (k, a) in enumerate(args)
        i = get(pos, k, nothing)
        if i === nothing
            continue
        end
        if !(a isa BodyVar) || narrows(decl[i], a)
            read(D, i)
        end
    end
    return nothing
end

"""
    positions_read(m::Method, mods) -> Vector{Pair{DataType, Int}}

Each struct of `mods` that an argument of `m` bounds by position, with the position of each
parameter that the bound reads. The first slot of a signature is the function. It counts when it is
a struct that the method makes callable. When it is `Type{...}`, a constructor, a type variable in
it that only the body uses is no read: the constructor `S{A, B}(a, b)` that the struct definition
writes hands its type variables to `new`. A type or a narrower bound there reads, as in the
constructor `S{Nothing}(b)`, and so does a type variable that the signature uses again. Each bound
that the body makes is read too, as [`body_bounds!`](@ref) states.
"""
function positions_read(m::Method, mods)
    sig = m.sig
    vars = TypeVar[]
    while sig isa UnionAll
        push!(vars, sig.var)
        sig = sig.body
    end
    counts = IdDict{TypeVar, Int}()
    count_vars!(counts, sig)
    for v in vars
        count_vars!(counts, v.lb)
        count_vars!(counts, v.ub)
    end
    ci = lowered(m)
    body_uses = nothing
    function used_in_body(p::TypeVar)
        k = findfirst(v -> v === p, vars)
        if k === nothing
            return false
        end
        if body_uses === nothing
            body_uses = something(sparams_in_body(ci), Set(eachindex(vars)))
        end
        return k in body_uses
    end
    out = Pair{DataType, Int}[]
    function visit(D::DataType, body::Bool)
        if !(library_struct(D, mods))
            return nothing
        end
        decl = Base.unwrap_unionall(D.name.wrapper).parameters
        for (i, p) in enumerate(D.parameters)
            d = decl[i]
            read = if p === d
                # The bare name of the struct, such as `::EmpiricalPrior`, holds the type
                # variables of its own declaration. The same objects appear at each use of the
                # name, so they are not counted.
                false
            elseif p isa TypeVar
                # A type variable of a `where` inside an argument, as in
                # `Vector{S{T, T} where T}`, relates two positions too.
                narrows(d, p) || get(counts, p, 0) >= 2 || (body && used_in_body(p))
            else
                true
            end
            read && push!(out, D => i)
        end
        return nothing
    end
    args = collect(sig.parameters)
    if !isempty(args) && args[1] isa DataType && args[1] <: Type
        walk_type(D -> visit(D, false), popfirst!(args))
    end
    foreach(a -> walk_type(D -> visit(D, true), a), args)
    foreach(v -> (walk_type(D -> visit(D, true), v.lb);
                  walk_type(D -> visit(D, true), v.ub)), vars)
    if ci !== nothing
        body_bounds!(D -> visit(D, false), (D, i) -> push!(out, D => i), ci, mods)
    end
    return unique!(out)
end

"""
    library_methods(mods) -> Vector{Method}

Every method that one of the modules `mods` defines, without the keyword sorter that Julia writes
beside a method with keywords: it repeats the positional signature. The methods that Julia writes
under a name that starts with `#` are read. The keyword body holds the body of a method with
keywords and the declared type of each keyword, and a closure has a signature and a body of its
own.
"""
function library_methods(mods)
    out = Method[]
    Base.visit(Core.methodtable) do m
        if m.module in mods && !keyword_sorter(m)
            push!(out, m)
        end
    end
    return out
end

"""
    shown_before(m::Method, old::Method) -> Bool

Whether the census names a definition by `m` in place of `old`, two methods at one line. A method
whose name has no `#` comes first, so a keyword body is named by the method that a caller calls,
and then the method with more arguments, so a definition with default arguments is named by its
longest method.
"""
function shown_before(m::Method, old::Method)
    hidden(x) = startswith(string(x.name), '#')
    if hidden(m) != hidden(old)
        return hidden(old)
    end
    return m.nargs > old.nargs
end

function keyword_sorter(m::Method)
    sig = Base.unwrap_unionall(m.sig)
    return !isempty(sig.parameters) && sig.parameters[1] === typeof(Core.kwcall)
end

"""
    Census

The census of the loaded code. `fields` maps each struct that a method reads by position to its
read parameters, and each parameter to the fields that use it. `readers` maps each struct to the
methods that read it, with the positions that each one reads.
"""
struct Census
    fields::Dict{String, Dict{Int, Vector{String}}}
    readers::Dict{String, Vector{Pair{Method, Vector{Int}}}}
end

"""
    closure_name(m::Method) -> Union{Nothing, Core.TypeName}

The name of the closure type whose call `m` is, or `nothing` when `m` is no closure.
"""
function closure_name(m::Method)
    sig = Base.unwrap_unionall(m.sig)
    if isempty(sig.parameters)
        return nothing
    end
    T = Base.unwrap_unionall(sig.parameters[1])
    return T isa DataType && startswith(string(T.name.name), '#') ? T.name : nothing
end

"""
    closure_makers(ms, mods) -> Dict{Core.TypeName, Method}

For each closure type of `mods`, the method of `ms` whose lowered body names it, that is the
method that makes the closure, and the generated method whose body it is.
"""
function closure_makers(ms, mods)
    out = Dict{Core.TypeName, Method}()
    for m in ms
        # The body of a generated function is a closure that the method holds.
        if isdefined(m, :generator) && m.generator isa Core.GeneratedFunctionStub
            out[typeof(m.generator.gen).name] = m
        end
        ci = lowered(m)
        if ci === nothing
            continue
        end
        function visit(x)
            if x isa Expr
                foreach(visit, x.args)
            elseif x isa GlobalRef &&
                   startswith(string(x.name), '#') &&
                   isconst(x.mod, x.name)
                T = Base.unwrap_unionall(getglobal(x.mod, x.name))
                if T isa DataType && parentmodule(T) in mods
                    out[T.name] = m
                end
            end
            return nothing
        end
        foreach(visit, ci.code)
    end
    return out
end

"""
    located(m::Method, makers) -> Method

The method that names where `m` is: `m` itself, or for a closure with no line, the method that
makes it, as `makers` maps them.
"""
function located(m::Method, makers::AbstractDict)
    for _ in 1:8
        if m.line > 0
            return m
        end
        T = closure_name(m)
        maker = T === nothing ? nothing : get(makers, T, nothing)
        if maker === nothing
            return m
        end
        m = maker
    end
    return m
end

"""
    census(mods) -> Census

The census of the methods of the modules `mods`. The first module is the package, and the others
are its loaded extensions.
"""
function census(mods)
    fields = Dict{String, Dict{Int, Vector{String}}}()
    # A definition with default arguments writes one method per arity at one line, and a
    # definition with keywords writes its keyword body there too. The census names the
    # definition once, by the method that `shown_before` picks. A method that `@eval` or a
    # macro writes with no line sits at `none:0`. A closure there is named by the method that
    # makes it, and any other such method by itself.
    defs = Dict{String, Dict{Tuple{Symbol, Int32, UInt}, Vector{Int}}}()
    shown = Dict{Tuple{Symbol, Int32, UInt}, Method}()
    ms = library_methods(mods)
    reads = filter!(r -> !isempty(r.second), [m => positions_read(m, mods) for m in ms])
    # The makers cost a read of every body, so the census finds them only for a reader that
    # needs one.
    makers = if any(r -> r.first.line <= 0 && closure_name(r.first) !== nothing, reads)
        closure_makers(ms, mods)
    else
        Dict{Core.TypeName, Method}()
    end
    location(m) = (m.file, m.line, m.line > 0 ? zero(UInt) : objectid(m))
    for m in ms
        src = located(m, makers)
        at = location(src)
        old = get(shown, at, nothing)
        if old === nothing || shown_before(src, old)
            shown[at] = src
        end
    end
    for (m, rs) in reads
        at = location(located(m, makers))
        for (D, i) in rs
            key = struct_key(D, mods)
            map = get!(() -> Dict{Int, Vector{String}}(), fields, key)
            map[i] = parameter_fields(D)[i]
            byline = get!(() -> Dict{Tuple{Symbol, Int32, UInt}, Vector{Int}}(), defs, key)
            ps = get!(() -> Int[], byline, at)
            if !(i in ps)
                push!(ps, i)
                sort!(ps)
            end
        end
    end
    readers = Dict{String, Vector{Pair{Method, Vector{Int}}}}()
    for (key, byline) in defs
        readers[key] = [shown[at] => ps for (at, ps) in byline]
    end
    return Census(fields, readers)
end

"""
    library_modules(po::Module) -> Vector{Module}

The package and each of its extensions that is loaded.
"""
function library_modules(po::Module)
    mods = Module[po]
    for name in (:PortfolioOptimisersPlotsExt, :PortfolioOptimisersGraphRecipesExt,
                 :PortfolioOptimisersCovarianceEstimationExt)
        ext = Base.get_extension(po, name)
        ext === nothing || push!(mods, ext)
    end
    return mods
end

"""
    read_baseline(; root = ROOT) -> Dict{String, Dict{Int, Vector{String}}}

The `[struct]` table of the baseline, or an empty table when the file is absent.
"""
function read_baseline(; root::AbstractString = ROOT)
    path = joinpath(root, "code_health", NAME)
    out = Dict{String, Dict{Int, Vector{String}}}()
    if !(isfile(path))
        return out
    end
    for (key, row) in get(TOML.parsefile(path), "struct", Dict{String, Any}())
        out[key] = Dict{Int, Vector{String}}(parse(Int, i) => String.(f) for (i, f) in row)
    end
    return out
end

"""
    row_text(key, map) -> String

The baseline row of one struct: its read parameters by position, each with its fields. A key with
a module, such as that of a struct of an extension, is quoted. TOML reads an unquoted dot as a
nested table.
"""
function row_text(key::AbstractString, map::AbstractDict)
    cells = ["$i = [" * join(("\"$f\"" for f in map[i]), ", ") * "]"
             for i in sort!(collect(keys(map)))]
    name = occursin('.', key) ? repr(String(key)) : key
    return string(name, " = { ", join(cells, ", "), " }")
end

"""
    baseline_text(c::Census) -> String

The whole baseline file, with one row per struct that a method reads by position.
"""
function baseline_text(c::Census)
    io = IOBuffer()
    println(io,
            "# Generated by code_health/positional_parameters.jl refresh. Do not edit by hand.")
    println(io,
            "# One row per struct that a method of the package or of a loaded extension reads")
    println(io,
            "# by the position of a type parameter: each read position, and the fields whose")
    println(io,
            "# declared type uses that parameter. test/test_91_positional_parameter_census.jl")
    println(io,
            "# fails when a row changes, and names the methods that read the struct (#2695).")
    println(io)
    println(io, "[struct]")
    for key in sort!(collect(keys(c.fields)))
        println(io, row_text(key, c.fields[key]))
    end
    return String(take!(io))
end

"""
    method_text(m::Method, ps; root = ROOT) -> String

One method that reads a struct by position: its file and line under `root`, the positions it
reads, and its signature.
"""
function method_text(m::Method, ps; root::AbstractString = ROOT)
    file = String(m.file)
    file = startswith(file, root) ? relpath(file, root) : file
    sig = sprint(Base.show_tuple_as_call, m.name, m.sig)
    return string(file, ":", m.line, " reads ", join(ps, ", "), ": ", sig)
end

"""
    problems(c::Census, recorded; root = ROOT) -> Vector{String}

One message for each struct whose row and census differ. A message names the change and each
method that reads the struct.
"""
function problems(c::Census, recorded::AbstractDict; root::AbstractString = ROOT)
    out = String[]
    for key in sort!(collect(union(keys(c.fields), keys(recorded))))
        now = get(c.fields, key, nothing)
        was = get(recorded, key, nothing)
        lines = String[]
        if now === nothing
            push!(lines,
                  "$key has a row, and no method reads it by position. Refresh the baseline.")
        elseif was === nothing
            push!(lines,
                  "$key is read by position and has no row. Check that each method below reads the field it means, then refresh the baseline.")
        else
            for i in sort!(collect(union(keys(now), keys(was))))
                a, b = get(was, i, nothing), get(now, i, nothing)
                if a == b
                    continue
                end
                if b === nothing
                    push!(lines,
                          "$key parameter $i ($(join(a, ", "))) has a row, and no method reads it.")
                elseif a === nothing
                    push!(lines,
                          "$key parameter $i ($(join(b, ", "))) is read and has no row.")
                else
                    push!(lines,
                          "$key parameter $i was the type of $(join(a, ", ")), and it is now the type of $(isempty(b) ? "no field" : join(b, ", ")).")
                end
            end
            if isempty(lines)
                continue
            end
            push!(lines,
                  "A field or a parameter moved. Make each method below read the field it means, then refresh the baseline.")
        end
        for (m, ps) in sort(get(c.readers, key, Pair{Method, Vector{Int}}[]);
                            by = x -> (String(x.first.file), x.first.line))
            push!(lines, "    " * method_text(m, ps; root))
        end
        push!(out, join(lines, "\n"))
    end
    return out
end

"""
    main(args, po::Module; root = ROOT, io = stdout) -> Int

The bare command prints each problem and returns 1 when there is one. `refresh` writes the
baseline.
"""
function main(args, po::Module; root::AbstractString = ROOT, io::IO = stdout)
    t = @elapsed c = census(library_modules(po))
    println(io, "The census took ", round(t; digits = 2), " s.")
    if isempty(args)
        ps = problems(c, read_baseline(; root); root)
        foreach(p -> println(io, p, "\n"), ps)
        defs = unique((r.first.file, r.first.line) for rs in values(c.readers) for r in rs)
        println(io, length(c.fields), " structs read by position, ",
                sum(length, values(c.fields); init = 0), " parameters, ", length(defs),
                " method definitions, ", length(ps), " problems.")
        return isempty(ps) ? 0 : 1
    elseif args == ["refresh"]
        write(joinpath(root, "code_health", NAME), baseline_text(c))
        println(io, "Refreshed code_health/", NAME, ": ", length(c.fields), " structs.")
        return 0
    end
    println(stderr, "Usage: positional_parameters.jl [refresh]")
    return 2
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    # The slot and the package load inside one top-level `if`, so each name they define is read
    # through `invokelatest`, in the world after its definition.
    include(joinpath(@__DIR__, "julia_slot.jl"))
    function run_census()
        @eval Main using PortfolioOptimisers, StatsPlots, GraphRecipes, CovarianceEstimation
        po = Base.invokelatest(getglobal, Main, :PortfolioOptimisers)
        return Base.invokelatest(PositionalParameters.main, ARGS, po)
    end
    slot = Base.invokelatest(getglobal, @__MODULE__, :JuliaSlot)
    exit(Base.invokelatest(Base.invokelatest(getglobal, slot, :with_slot), run_census,
                           "positional_parameters.jl $(join(ARGS, ' '))"))
end
