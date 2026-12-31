"""
    CodeHealth

Shared machinery for the code-health entry scripts, `complexity.jl`, `expansion.jl`, `jet.jl`,
`coverage.jl`, `size.jl` and `perf.jl`. It reads and writes the generated TOML files, compares
provenance, applies the ratchet, pairs renames, and renders a failure for a terminal and for GitHub
Actions.

The decisions this module implements are recorded in ADRs 0071 to 0077, ADR 0082 and ADR 0175
of the branch `decisions-and-research`. The maintenance procedure that calls it is
`docs/src/contribute/3-code-health.md`.
"""
module CodeHealth

using TOML

# The machine-wide slot that a gate which loads the package (JET, the Expansion Bound) and the
# doctest driver hold for their run.
include("julia_slot.jl")

export Definition, Reviewed, Finding, Move, RefreshRefused, run_script

# --- what one measurement says about one definition -------------------------
#
# The two record types below are the vocabulary the measuring scripts and the scheduled job share.
# They live here rather than in the script that fills them because `code_health/triage.jl` reads
# both, and a type is only one type when one module defines it.

"""
    Definition

One definition, as `code_health/complexity.jl` measures it and the scheduled job reports it. ADR
0078 asks the issue body for the worst definitions **by name and line**, so the line is carried
through the measurement rather than measured a second time. Nothing here reaches a baseline file: a
row records the maximum alone.
"""
struct Definition
    name::String
    value::Int
    line::Int
end

"""
    Reviewed

One JET report that survived the Dismissals, as `code_health/jet.jl` measures it and the scheduled
job reports it: the run it came from, its kind, its message, and the line of the frame the
attribution chose.

ADR 0078 asks the issue body for the reports **by kind and site**. The line is a reader's
convenience and is never part of the Report Fingerprint, which ADR 0071 keys on the file, the kind
and the message alone.
"""
struct Reviewed
    run::String
    kind::String
    message::String
    line::Int
end

"""
    Finding

One performance trap, as `code_health/perf.jl` measures it and the scheduled job reports it: the
file and line, the rule, the definition that holds it, the code of the flagged expression as
`string` prints it, and the replacement `perf.jl scan` offers.

The Performance Fingerprint is `(file, rule, definition, code)`. It carries no line, so a Dismissal
survives an edit above it, and `code` is the printed `Expr`, so it survives a reformat. ADR 0175.
"""
struct Finding
    file::String
    line::Int
    rule::String
    definition::String
    code::String
    hint::String
end

# --- paths and scope -------------------------------------------------------

const DIR = @__DIR__

"""
The tree every measurement reads, and the **default** of the `root` keyword each reader below
carries. It is not the only value the readers accept.

A gate that reached this constant directly admitted one adapter, the live checkout, so its counting
was checked only by CI running the real script against the real repository. Every function here that
reads a file, and every `measure` in the four entry scripts, therefore takes `root` and a `files`
list. The live values are the defaults, so the scripts call them unchanged, and a test drives the
same code over a fixture tree. `docs/generate_sitemap.jl` and `test/test_50_docs_sitemap.jl` are the
same pair of adapters at the same kind of seam.
"""
const REPO_ROOT = normpath(joinpath(DIR, ".."))
const RULINGS_PATH = joinpath(DIR, "rulings.toml")
const ARTIFACT_DIR = joinpath(DIR, "_refresh")

"""
The measured roots of ADR 0072. A tracked `.jl` file outside them must be a named Unmeasured Path.
"""
const MEASURED_ROOTS = ("src/", "ext/")

"""
The files that declare a Declaration Macro, per ADR 0072. `src/02_Tools.jl` and
`src/17_Optimisation/01_Base_Optimisation.jl` became directories (ADR 0179), so each names the
part that holds its macros.
"""
const DECLARING_FILES = ("src/01_Base/03_PrettyShow.jl", "src/02_Tools/05_Propagatable.jl",
                         "src/02_Tools/06_ForwardProperties.jl",
                         "src/05_Moments/01_Base_Moments.jl",
                         "src/17_Optimisation/01_Base_Optimisation/02_PipeRouting.jl")

in_scope(path::AbstractString) = any(r -> startswith(path, r), MEASURED_ROOTS)

is_ci() = haskey(ENV, "GITHUB_ACTIONS")

# --- reading source text ---------------------------------------------------
#
# Every census in this repository reads the SOURCE TEXT rather than a loaded binding: one parse per
# file, no package loaded, and a reading that cannot move under a reformat. The recursion and the
# docstring predicate are written once here. `code_health/`, `test/test_26_docs.jl`,
# `test/test_41_constructor_docstring_drift.jl`, `test/test_45_sweep_census.jl` and
# `test/test_47_alias_and_module_census.jl` all cross this seam to reach them.
#
# This module loads only `TOML`, which is stdlib and which `test/Project.toml` already carries, so
# a test file includes this one file at no dependency cost. `test/test_49_coverage_attribution_
# census.jl` loads `code_health/coverage.jl` the same way.

"""
    parse_file(file; root = REPO_ROOT) -> Expr

Parse one file with `Meta.parseall`. A relative `file` is read from `root`, which defaults to the
repository root. An absolute one is read as it stands, which is what a test file under `test/`
passes.
"""
function parse_file(file; root = REPO_ROOT)
    return Meta.parseall(read(joinpath(root, file), String); filename = file)
end

"""
    Prune

The one value a [`walk_ast`](@ref) visitor returns to stop the descent below the node it was given.
It is a type of its own rather than `false`, because a visitor's last expression is whatever its
body happened to leave behind, and a stray `false` must never prune the walk.
"""
struct Prune end

"""
The single [`Prune`](@ref).
"""
const PRUNE = Prune()

"""
    walk_ast(f, node)

Apply `f` to `node` and to every `Expr` under it, parents before children and in source order. A
non-`Expr` is skipped, so a visitor never sees a `Symbol`, a literal or a `LineNumberNode`.

Return [`PRUNE`](@ref) from `f` to leave the subtree below that node unvisited. Every other return
value is ignored.
"""
function walk_ast(f, node)
    if !(node isa Expr)
        return nothing
    end
    if f(node) === PRUNE
        return nothing
    end
    for a in node.args
        walk_ast(f, a)
    end
    return nothing
end

"""
The `Core.@doc` macro, as the parser writes it. A docstring at the top level of a file parses to
this `GlobalRef`. One inside a `module` block parses to the bare `Symbol`.
"""
const DOC_MACRO = GlobalRef(Core, Symbol("@doc"))

"""
    isdocstring(x) -> Bool

Whether `x` is the macrocall a docstring parses to. A FIELD docstring is not one: inside a struct
body a docstring parses as a bare string literal, so it never answers `true` here.
"""
function isdocstring(x)
    return Meta.isexpr(x, :macrocall) &&
           !(isempty(x.args)) &&
           (x.args[1] === DOC_MACRO || x.args[1] === Symbol("@doc"))
end

"""
    docstring_text(x) -> String

The literal prose of the docstring `x`, or `""` when it carries none.

**This is the one reader.** `test/test_26_docs.jl` reads a section heading with it and
`test/test_47_alias_and_module_census.jl` reads a summary sentence and an `@ref` with it, so the
rule for what counts as prose moves in one edit.

A docstring that interpolates parses to an `Expr(:string, ...)` rather than to a `String`, and a
section heading is a literal line inside it. So the literal pieces alone carry every heading and
every `@ref`, and an interpolated piece is replaced by a space rather than dropped.
"""
function docstring_text(x)
    for a in x.args[2:end]
        if a isa AbstractString
            return String(a)
        end
        Meta.isexpr(a, :string) &&
            return join(p isa AbstractString ? p : " " for p in a.args)
    end
    return ""
end

# --- the `# Interfaces` docstring section ------------------------------------
#
# **This is the one section reader.** `test/test_61_interfaces_section_census.jl` validates the
# prose inside a `# Interfaces` section, and `test/test_66_public_declaration_census.jl` (ADR
# 0154) gates the `public`/`export` declaration the section's existence obliges, so the two
# censuses read the section boundary through the same function and can never disagree about where
# it starts and ends.

"""
    interfaces_section(text::AbstractString) -> Union{Nothing, Vector{String}}

The lines of a docstring's `# Interfaces` section, up to the next top-level heading, with every
fenced block dropped — a `jldoctest` inside the section is an implementation, not a contract, and
its lines are never a heading or a bullet. `nothing` when `text` carries no `# Interfaces` heading.
"""
function interfaces_section(text::AbstractString)
    lines = split(text, '\n')
    i = findfirst(l -> strip(l) == "# Interfaces", lines)
    if i === nothing
        return nothing
    end
    out = String[]
    fenced = false
    for l in lines[(i + 1):end]
        if startswith(l, "# ")
            break
        end
        if startswith(strip(l), "```")
            fenced = !fenced
            continue
        end
        fenced || push!(out, String(l))
    end
    return out
end

const INTERFACES_HEADING_RE = r"^## `([^`]+)`"
const INTERFACES_BULLET_RE = r"^\s*-\s+`([^`]+)`"
const INTERFACES_CALL_RE = r"^[A-Za-z_][\w!]*(\.[A-Za-z_][\w!]*)*\("

"""
    interfaces_verbs(section::AbstractVector{<:AbstractString}) -> Vector{Symbol}

The bare verb names an `# Interfaces` section (as [`interfaces_section`](@ref) returns it) names:
a level-two verb heading, and the callee of a call-shaped bullet under it or standalone. A
foreign-qualified name (`Base.copy`) is skipped: the census this feeds asks whether the package's
own declaration covers the verb, and a foreign name is never one. A self-qualified name
(`PortfolioOptimisers.foo`) is the package's own, spelled the way a caller reaches an unexported
name, so it counts as the bare `foo`.
"""
function interfaces_verbs(section)
    out = Symbol[]
    for l in section
        m = match(INTERFACES_HEADING_RE, l)
        if m !== nothing
            v = try
                Meta.parse(m.captures[1])
            catch
                continue
            end
            v = own_name(v)
            if isa(v, Symbol)
                push!(out, v)
            end
            continue
        elseif startswith(l, "## ")
            continue
        end
        m = match(INTERFACES_BULLET_RE, l)
        if m === nothing
            continue
        end
        code = m.captures[1]
        if !(occursin(INTERFACES_CALL_RE, code))
            continue
        end
        ex = try
            Meta.parse(code)
        catch
            continue
        end
        if Meta.isexpr(ex, :->)
            (ex = ex.args[1])
        end
        while Meta.isexpr(ex, :where)
            ex = ex.args[1]
        end
        if Meta.isexpr(ex, :(::), 2)
            (ex = ex.args[1])
        end
        if !(Meta.isexpr(ex, :call))
            continue
        end
        verb = own_name(ex.args[1])
        isa(verb, Symbol) && push!(out, verb)
    end
    return unique(out)
end

# The bare name of a symbol or of a `PortfolioOptimisers.`-qualified one; any other expression
# (a foreign-qualified name, a call) is returned as is, so the caller's `isa(_, Symbol)` skips it.
function own_name(ex)
    if Meta.isexpr(ex, :., 2) &&
       ex.args[1] === :PortfolioOptimisers &&
       isa(ex.args[2], QuoteNode) &&
       isa(ex.args[2].value, Symbol)
        return ex.args[2].value
    end
    return ex
end

const INTERFACES_LINK_RE = r"\[`([^`]+)`\]\(@ref\)"

"""
    interfaces_links(section::AbstractVector{<:AbstractString}) -> Vector{Symbol}

The bare names an `# Interfaces` section (as [`interfaces_section`](@ref) returns it) links with
``[`name`](@ref)`` anywhere in its lines, prose included. [`interfaces_verbs`](@ref) reads only a
verb heading and a call-shaped bullet, so a section that names its verbs in prose alone gives it no
verb (#1764); this reader sees those names too. A foreign-qualified name is skipped and a
self-qualified one counts as the bare name, as in [`interfaces_verbs`](@ref).
"""
function interfaces_links(section)
    out = Symbol[]
    for l in section, m in eachmatch(INTERFACES_LINK_RE, l)
        v = try
            Meta.parse(m.captures[1])
        catch
            continue
        end
        v = own_name(v)
        isa(v, Symbol) && push!(out, v)
    end
    return unique(out)
end

# --- every type a module declares --------------------------------------------

"""
    declared_types(mod::Module) -> Dict{Symbol, DataType}

Every type `mod` defines, keyed by the name it was declared under. A parametric type is a
`UnionAll` at the binding, so it is unwrapped before it is classified; an alias binds a name to
another type's own name and is skipped, because it does not carry the name it is bound to.
"""
function declared_types(mod::Module)
    declared = Dict{Symbol, DataType}()
    for n in names(mod; all = true)
        if !(isdefined(mod, n))
            continue
        end
        T = getfield(mod, n)
        if !(isa(T, Type))
            continue
        end
        T0 = Base.unwrap_unionall(T)
        if isa(T0, DataType) && parentmodule(T0) === mod && nameof(T0) === n
            declared[n] = T0
        end
    end
    return declared
end

# --- the references to a name ------------------------------------------------
#
# **This is the one reference counter.** `test/test_70_trivial_unit_census.jl` finds a pure forward
# with at most one caller with it, and `test/test_86_dead_abstract_type_census.jl` finds an abstract
# type that nothing codes against with it, so the two censuses agree on what a use is.

"""
    signature_name(sig) -> Tuple{Union{Nothing, Symbol}, Bool}

The name under a method signature, and whether it is module-qualified (`Base.show`). A functor
`(r::T)(x)` has no name, so it gives `(nothing, false)`.
"""
function signature_name(sig)
    while sig isa Expr && sig.head in (:where, :(::))
        sig = sig.args[1]
    end
    if !(sig isa Expr && sig.head === :call)
        return (nothing, false)
    end
    f = sig.args[1]
    if f isa Symbol
        return (f, false)
    end
    if f isa Expr && f.head === :. && f.args[end] isa QuoteNode
        return (f.args[end].value, true)
    end
    if f isa Expr && f.head === :curly
        return signature_name(Expr(:call, f.args[1]))
    end
    return (nothing, false)
end

"""
    reference_counts(trees) -> Dict{Symbol, Int}

Every `Symbol` in reference position in the parsed files `trees`, counted once per occurrence.

These positions are not references: the prose of a docstring, an `export`, `public`, `import` or
`using` line, the name and the argument names of a definition, the name of a keyword, the left side
of an assignment, the name that `x::T` binds, the field names and the supertype of a struct, the
name and the supertype of an abstract type, and the name of a function inside its own body.
`Mod.name` counts `name`, and so does `x.field`, because the parser cannot tell the two apart. This
errs on the side of a use. The bounds of the type parameters of a struct or of an abstract type
count, because they are uses of the types that they name.
"""
function reference_counts(trees)
    refs = Dict{Symbol, Int}()
    for t in trees
        count_refs!(refs, t, nothing)
    end
    return refs
end

count_ref!(refs, s::Symbol) = (refs[s] = get(refs, s, 0) + 1)

function count_refs!(refs, e, self)
    if e isa Symbol
        if !(e === self)
            count_ref!(refs, e)
        end
        return nothing
    end
    if !(e isa Expr)
        return nothing
    end
    h = e.head
    if h === :macrocall && isdocstring(e)
        count_refs!(refs, e.args[end], self)
    elseif h in (:export, :public, :import, :using, :inert)
        nothing
    elseif h === :abstract
        count_head_bounds!(refs, e.args[1])
    elseif h === :const
        count_refs!(refs, e.args[1].args[end], self)
    elseif h === :function || (h === :(=) && is_signature(e.args[1]))
        name, _ = signature_name(e.args[1])
        count_sig_refs!(refs, e.args[1], name)
        length(e.args) >= 2 && count_refs!(refs, e.args[2], name)
    elseif h === :struct
        count_struct_refs!(refs, e)
    elseif h === :kw
        count_refs!(refs, e.args[2], self)
    elseif h === :(=) &&
           (e.args[1] isa Symbol || (e.args[1] isa Expr && e.args[1].head === :tuple))
        count_refs!(refs, e.args[2], self)
    elseif h === :(::) && length(e.args) == 2 && e.args[1] isa Symbol
        count_refs!(refs, e.args[2], self)
    elseif h === :.
        count_refs!(refs, e.args[1], self)
        if length(e.args) == 2
            if e.args[2] isa QuoteNode
                e.args[2].value isa Symbol && count_refs!(refs, e.args[2].value, self)
            else
                # A broadcast call `f.(args...)`: the tuple holds the arguments.
                count_refs!(refs, e.args[2], self)
            end
        end
    elseif h === :macrocall
        foreach(a -> count_refs!(refs, a, self), e.args[2:end])
    else
        foreach(a -> count_refs!(refs, a, self), e.args)
    end
    return nothing
end

function count_sig_refs!(refs, sig, self)
    while sig isa Expr && sig.head in (:where, :(::))
        if sig.head === :(::)
            count_refs!(refs, sig.args[end], self)
        else
            foreach(w -> count_refs!(refs, w, self), sig.args[2:end])
        end
        sig = sig.args[1]
    end
    if !(sig isa Expr && sig.head === :call)
        return nothing
    end
    foreach(a -> count_arg_refs!(refs, a, self), sig.args[2:end])
    return nothing
end

function count_arg_refs!(refs, a, self)
    if a isa Symbol
        nothing
    elseif a isa Expr && a.head === :parameters
        foreach(x -> count_arg_refs!(refs, x, self), a.args)
    elseif a isa Expr && a.head === :kw
        count_arg_refs!(refs, a.args[1], self)
        count_refs!(refs, a.args[2], self)
    elseif a isa Expr && a.head === :(...)
        count_arg_refs!(refs, a.args[1], self)
    elseif a isa Expr && a.head === :(::)
        count_refs!(refs, a.args[end], self)
    else
        count_refs!(refs, a, self)
    end
    return nothing
end

# The bounds of the type parameters in the head `T{A <: B} <: S` of a struct or an abstract type.
# The name `T` and the supertype `S` are not references.
function count_head_bounds!(refs, head)
    if head isa Expr && head.head === :<:
        (head = head.args[1])
    end
    if head isa Expr && head.head === :curly
        for a in head.args[2:end]
            a isa Expr && a.head === :<: && count_refs!(refs, a.args[end], nothing)
        end
    end
    return nothing
end

function count_struct_refs!(refs, e)
    count_head_bounds!(refs, e.args[2])
    for a in e.args[3].args
        if !(a isa Expr)
            continue
        end
        if a.head === :(::)
            count_refs!(refs, a.args[end], nothing)
        elseif a.head === :function ||
               (a.head === :(=) && is_signature(a.args[1])) ||
               a.head === :macrocall
            count_refs!(refs, a, nothing)
        end
    end
    return nothing
end

# --- the name a definition binds --------------------------------------------
#
# **This is the one resolver.** `code_health/coverage.jl` writes the `definition` key of a
# Coverage Exemption with it, and `test/test_26_docs.jl` keys a docstring by the name it
# binds with it. Issue #521 corrected the `::` branch in one of the two copies that used to
# stand here, and the other kept naming a functor method after its receiver VARIABLE, so
# every functor with the same receiver collapsed onto one key.
# `test/test_49_coverage_attribution_census.jl` is the differential oracle over this code.

"""
    is_signature(e) -> Bool

Whether an expression is the left side of a **definition** rather than the left side of an
assignment. `f(x)`, `f(x) where {T}` and `f(x)::T` are signatures. `x` and `x::T` are not.

A return type is what makes the two hard to tell apart, and telling them apart is the whole of issue
#521. `f(x)::T` and the receiver slot `r::T` of a functor method are the same `Expr` head, so the
side that carries the name differs between them, and `x::T = 1` is an assignment that looks like
both.
"""
function is_signature(e)
    if !(e isa Expr)
        return false
    end
    if e.head === :call || e.head === :where
        return true
    end
    if e.head === :(::)
        return is_signature(e.args[1])
    end
    return false
end

defname(x::Symbol) = String(x)
defname(x::QuoteNode) = defname(x.value)
# A docstring parses to `Expr(:macrocall, GlobalRef(Core, Symbol("@doc")), …)`, and a `GlobalRef`
# is neither a `Symbol` nor an `Expr`. Without this method every documented definition in the
# library falls to the empty default and is attributed to `<toplevel>`.
defname(x::GlobalRef) = defname(x.name)
function defname(e::Expr)
    if isempty(e.args)
        return ""
    end
    if e.head === :call
        return defname(e.args[1])
    end
    if e.head === :where
        return defname(e.args[1])
    end
    if e.head === :(<:)
        return defname(e.args[1])
    end
    if e.head === :(::)
        # The two shapes a `::` node arrives in are named from opposite sides. A signature with a
        # declared return type, `f(x)::T`, is named `f`, because `T` names no method and one file
        # holds many methods that return the same type. A receiver slot, `(r::T)(x)`, is named `T`,
        # because that is what a reader calls the functor method. Issue #521.
        return defname(is_signature(e.args[1]) ? e.args[1] : e.args[end])
    end
    if e.head === :curly
        return defname(e.args[1])
    end
    if e.head === :.
        return defname(e.args[end])
    end
    if e.head === :macrocall
        return defname(e.args[1])
    end
    return ""
end
defname(x) = ""

"""
    unwrap(e) -> Expr

A docstring parses as a `Core.@doc` macro call wrapping the definition, so a documented definition
would otherwise be named after the doc macro. Nearly every definition in this library is documented,
so dropping the wrapper is not a corner case.
"""
function unwrap(e)
    if isdocstring(e)
        return unwrap(e.args[end])
    end
    return e
end

"""
    definition_name(e) -> String

The name a Coverage Exemption row writes for one top-level expression, or `""` when the expression
declares nothing a reader would name.
"""
function definition_name(e0)
    e = unwrap(e0)
    if !(e isa Expr)
        return ""
    end
    if e.head in (:function, :macro)
        return defname(e.args[1])
    elseif e.head === :(=) && is_signature(e.args[1])
        # A short form that declares a return type, `f(x)::Bool = true`, is a definition and not an
        # assignment. Reading it as an assignment attributed its lines to `<toplevel>`, which is the
        # second face of issue #521: a Coverage Exemption could name neither method.
        return defname(e.args[1])
    elseif e.head === :struct
        # `Expr(:struct, mutable, name, body)`.
        return length(e.args) >= 2 ? defname(e.args[2]) : ""
    elseif e.head in (:abstract, :primitive)
        # `Expr(:abstract, :(T <: S))` carries one argument, not the three a struct carries.
        return isempty(e.args) ? "" : defname(e.args[1])
    elseif e.head === :const
        return e.args[1] isa Expr ? defname(e.args[1].args[1]) : defname(e.args[1])
    elseif e.head === :macrocall
        # A Declaration Macro wraps the definition it declares, so name the definition. Naming the
        # macro instead would collapse every `@concrete` call in a file onto one ambiguous key.
        # A macro that declares nothing, such as `@define_pretty_show T`, keeps its own name.
        inner = definition_name(e.args[end])
        return isempty(inner) ? defname(e.args[1]) : inner
    end
    return ""
end

# --- the forward reader ------------------------------------------------------
#
# **This is the one reader of a forward.** The forward census of
# `test/test_70_trivial_unit_census.jl` keys a forward method with it, and
# `code_health/forward_survey.jl` gives each forward a verdict with it. So the census and the
# survey cannot disagree about which method only forwards. Issues #2071 and #2086. The comment
# of the forward census in `test_70` states the rule and its five exemptions.

"""
    MethodDef

One method definition, as [`method_defs`](@ref) reads it: the name, the file and line of the
definition (of its docstring, when it has one), the signature, the body, and whether the name is
module-qualified (`Base.show`). A qualified name extends the function of another module, or of the
package from an extension.
"""
struct MethodDef
    name::Symbol
    file::String
    line::Int
    sig::Any
    body::Any
    qualified::Bool
end

"""
    method_defs(file, tree) -> Vector{MethodDef}

Every named method that `tree`, the parse of `file`, defines at its top level, inside a `module`
or a `begin` block, or under a macro such as `@inline`. A method inside a `struct` body, an inner
constructor, is not read, and nor is a functor method `(r::T)(x)`, which has no name.
"""
function method_defs(file::AbstractString, tree)
    out = MethodDef[]
    collect_methods!(out, tree, String(file), 0)
    return out
end

function collect_methods!(out, e, file, line)
    if isdocstring(e)
        if e.args[2] isa LineNumberNode
            (line = e.args[2].line)
        end
        e = unwrap(e)
    end
    if !(e isa Expr)
        return nothing
    end
    if e.head === :function || (e.head === :(=) && is_signature(e.args[1]))
        if !(length(e.args) >= 2)
            return nothing
        end
        name, qual = signature_name(e.args[1])
        if name === nothing
            return nothing
        end
        push!(out, MethodDef(name, file, line, e.args[1], e.args[2], qual))
    elseif e.head === :macrocall
        l = e.args[2] isa LineNumberNode ? e.args[2].line : line
        collect_methods!(out, e.args[end], file, l)
    elseif e.head === :module || e.head === :block || e.head === :toplevel
        for a in (e.head === :module ? e.args[end].args : e.args)
            if a isa LineNumberNode
                (line = a.line; continue)
            end
            collect_methods!(out, a, file, line)
        end
    end
    return nothing
end

"""
    forward_leaf(e) -> Bool

Whether a forward may pass `e` on: a name, a literal, `nothing`, a field chain on a name, a splat
of one, a keyword forward, or a tuple of these.
"""
function forward_leaf(e)
    if e isa Symbol
        return true
    end
    if !(e isa Expr)
        return true
    end
    if e.head === :. && length(e.args) == 2 && e.args[2] isa QuoteNode
        return forward_leaf(e.args[1])
    elseif e.head === :(...) || e.head === :kw
        return forward_leaf(e.args[end])
    elseif e.head === :parameters || e.head === :tuple
        return all(forward_leaf, e.args)
    end
    return false
end

"""
    is_operator_name(f) -> Bool

Whether `f` is the name of an operator, such as `+` or `=>`. A call of an operator is logic that
the method owns, never a forward.
"""
is_operator_name(f) = f isa Symbol && Base.isoperator(f)

"""
    single_call(body) -> Union{Nothing, Expr}

The call of a body that is one call to a function named by a `Symbol`, with or without `return`,
or `nothing`. The arguments of the call can be any expression.
"""
function single_call(body)
    stmts = if body isa Expr && body.head === :block
        filter(a -> !(a isa LineNumberNode), body.args)
    else
        Any[body]
    end
    if !(length(stmts) == 1)
        return nothing
    end
    s = stmts[1]
    if s isa Expr && s.head === :return
        if isempty(s.args)
            return nothing
        end
        s = s.args[1]
    end
    if !(s isa Expr && s.head === :call)
        return nothing
    end
    f = s.args[1]
    if !(f isa Symbol && !is_operator_name(f))
        return nothing
    end
    return s
end

"""
    forward_call(body) -> Union{Nothing, Expr}

The call of a body that is one depth-one forward: a [`single_call`](@ref) whose arguments are each
a [`forward_leaf`](@ref). `nothing` for any other body.
"""
function forward_call(body)
    s = single_call(body)
    if s === nothing
        return nothing
    end
    if !(all(forward_leaf, s.args[2:end]))
        return nothing
    end
    return s
end

"""
    call_signature(sig) -> Any

The `f(args...)` call of a signature, with `where` clauses and a return type removed.
"""
function call_signature(sig)
    while sig isa Expr && (sig.head === :where || (sig.head === :(::) &&
                                                   sig.args[1] isa Expr &&
                                                   sig.args[1].head in (:call, :where)))
        sig = sig.args[1]
    end
    return sig
end

"""
    forward_signature(sig) -> Tuple{Set{Symbol}, Bool, Bool}

The names that a signature binds, whether a positional argument is typed, and whether one is typed
`Nothing`. A positional argument typed `Any` is untyped. A method with keywords alone, `f(; a, b)`,
counts as typed, because it is no `Any` fallback.
"""
function forward_signature(sig)
    sig = call_signature(sig)
    names = Set{Symbol}()
    typed = false
    nothing_arm = false
    if !(sig isa Expr && sig.head === :call)
        return names, typed, nothing_arm
    end
    function bind!(a, positional)
        if a isa Symbol
            push!(names, a)
        elseif a isa Expr && a.head === :parameters
            foreach(x -> bind!(x, false), a.args)
        elseif a isa Expr && a.head in (:kw, :(...))
            bind!(a.args[1], positional)
        elseif a isa Expr && a.head === :(::)
            if length(a.args) == 2 && a.args[1] isa Symbol
                push!(names, a.args[1])
            end
            if positional
                if !(a.args[end] === :Any)
                    (typed = true)
                end
                a.args[end] === :Nothing && (nothing_arm = true)
            end
        end
        return nothing
    end
    foreach(a -> bind!(a, true), sig.args[2:end])
    positional = filter(a -> !(a isa Expr && a.head === :parameters), sig.args[2:end])
    if isempty(positional)
        (typed = true)
    end
    return names, typed, nothing_arm
end

"""
    keywords_alone(sig) -> Bool

Whether a method takes keywords alone, `f(; a, b)`.
"""
function keywords_alone(sig)
    sig = call_signature(sig)
    if !(sig isa Expr && sig.head === :call)
        return false
    end
    return all(a -> a isa Expr && a.head === :parameters, sig.args[2:end])
end

# The name at the root of a leaf: `x` of `x.a.b`, of `x...` and of `k = x`.
function forward_root(e)
    if e isa Symbol
        return e
    elseif e isa Expr && e.head === :.
        return forward_root(e.args[1])
    elseif e isa Expr && e.head in (:(...), :kw)
        return forward_root(e.args[end])
    end
    return nothing
end

"""
    forward_passes(e, names) -> Bool

Whether the leaf `e` passes one of `names`, or a field of one.
"""
function forward_passes(e, names)
    if e isa Expr && e.head in (:parameters, :tuple)
        return any(a -> forward_passes(a, names), e.args)
    end
    r = forward_root(e)
    return r !== nothing && r in names
end

"""
    forward_has_field(e) -> Bool

Whether the leaf `e` passes a field of a name.
"""
function forward_has_field(e)
    return e isa Expr && (e.head === :. ||
                          (e.head in (:(...), :kw, :parameters, :tuple) && any(forward_has_field, e.args)))
end

"""
    forward_methods(defs; owned, structs, foreign = _ -> false)
        -> Dict{Tuple{Symbol, Symbol}, Vector{Tuple{String, Int}}}

Every forward method of `defs`, keyed by `(name, callee)`, with the file and line of each. A
method is a forward when its body is a [`forward_call`](@ref) to a name in `owned` (a function
that the package defines) or in `structs` (a type that it declares), and the call passes an
argument of the method or a field of one. The five exemptions of the forward census apply: a
method named after a type, a qualified method or a name for which `foreign` is true, a method with
a positional argument typed `Nothing`, a method whose positional arguments are all untyped, and a
self-call that passes a field or that a method with keywords alone makes.

`foreign` is the one input that can need the loaded module. `test_70` passes the check against the
loaded package. The survey passes the default: the package extends a function of another module
only by a qualified name, and the qualified methods are exempt already.
"""
function forward_methods(defs; owned, structs, foreign = _ -> false)
    out = Dict{Tuple{Symbol, Symbol}, Vector{Tuple{String, Int}}}()
    for d in defs
        if (d.qualified || d.name in structs || foreign(d.name))
            continue
        end
        call = forward_call(d.body)
        if call === nothing
            continue
        end
        callee = call.args[1]
        if !(callee in owned || callee in structs)
            continue
        end
        names, typed, nothing_arm = forward_signature(d.sig)
        if !(typed && !nothing_arm)
            continue
        end
        if !(any(a -> forward_passes(a, names), call.args[2:end]))
            continue
        end
        if callee === d.name && any(forward_has_field, call.args[2:end])
            continue
        end
        if callee === d.name && keywords_alone(d.sig)
            continue
        end
        push!(get!(out, (d.name, callee), Tuple{String, Int}[]), (d.file, d.line))
    end
    return out
end

# --- Declaration Macros ----------------------------------------------------
#
# Found by parsing alone, so `complexity.jl` stays a pure parser and loads no package.

macro_name(x::Symbol) = String(x)
macro_name(x::Expr) = x.head === :. ? macro_name(x.args[end]) : ""
macro_name(x::QuoteNode) = macro_name(x.value)
macro_name(x) = ""

"""
    declared_macros(file; root = REPO_ROOT) -> Vector{String}

The macros a file declares.
"""
function declared_macros(file; root = REPO_ROOT)
    names = String[]
    walk_ast(parse_file(file; root)) do e
        if e.head === :macro
            sig = e.args[1]
            n = sig isa Expr ? sig.args[1] : sig
            if n isa Symbol
                push!(names, "@" * String(n))
            end
        end
        return nothing
    end
    return names
end

"""
    macro_call_sites(file; root = REPO_ROOT) -> Vector{Tuple{String, Expr}}

Every macro call a file makes outside a struct body, with the name and the call expression. The
six field-prefix macros — `@fprop`, `@vprop`, `@pprop`, `@cprop`, `@wprop` and `@oprop` — declare nothing of
their own and appear only inside a struct body, so this is what separates them from the seven
Declaration Macros of ADR 0072.
"""
function macro_call_sites(file; root = REPO_ROOT)
    found = Tuple{String, Expr}[]
    walk_ast(parse_file(file; root)) do e
        if e.head === :struct
            return PRUNE
        end
        if e.head === :macrocall
            n = macro_name(e.args[1])
            if !(isempty(n))
                push!(found, (n, e))
            end
        end
        return nothing
    end
    return found
end

function called_macros(file; root = REPO_ROOT)
    return Set(n for (n, _) in macro_call_sites(file; root))
end

"""
    declaration_macros(files; root = REPO_ROOT, declaring = DECLARING_FILES) -> Vector{String}

A **Declaration Macro** turns a declaration into definitions the parser cannot see. ADR 0072 names
seven of them and sites all seven in four declaring files. The list is derived rather than written
down, so a new one is found on the day it is declared and called, which is what ADR 0074's rule for
the Expansion Bound's key set needs.

`declaring` is the set of files searched for a declaration. It is a parameter for the same reason
`root` is: a fixture tree holds no `src/01_Base.jl`, so a hard-coded list admits only the live
checkout. The default is `DECLARING_FILES`: ADR 0072's four files, with the two that became
directories named by the part that holds their macros.
"""
function declaration_macros(files; root = REPO_ROOT, declaring = DECLARING_FILES)
    declared = Set{String}()
    for f in declaring
        union!(declared, declared_macros(f; root))
    end
    called = Set{String}()
    for f in files
        union!(called, called_macros(f; root))
    end
    return sort!(collect(intersect(declared, called)))
end

"""
    title_tokens(title) -> Vector{SubString{String}}

The words of an issue title, split at every character that cannot continue a path. `names_path`
and `stale_titles` read a title through it, so the path one of them finds is the path the other
checks.

A colon is a separator because a path holds none. A title that reads `Sweep src/A.jl: 23 units`
names `src/A.jl` (#1755).
"""
function title_tokens(title::AbstractString)
    return split(title, r"[\s`,;:()\[\]]+"; keepempty = false)
end

"""
    names_path(title, path) -> Bool

Whether an issue title names `path` as a whole word. Both scheduled jobs search the titles they
already hold rather than asking the tracker a second time, so the search happens here.

The test is a token match rather than a substring: a substring test would let a title naming
`src/A.jl.orig` skip `src/A.jl` for ever. ADR 0078 states it for the code-health job and ADR 0084
reuses it for the sweep job, so it is defined once.
"""
function names_path(title::AbstractString, path::AbstractString)
    return any(==(path), title_tokens(title))
end

"""
    stale_titles(issues, paths) -> Vector{Tuple{Int, String, Vector{String}}}

Every open issue of `issues`, given as `(number, isopen, title)`, whose title names a `.jl` file
that is not in `paths`, with the tokens that name no file.

`names_path` finds a sweep issue by the path its title names, so a title whose path moved, or that
names a file by its bare name, hides its file from both sweep jobs. The check then reports the file
as unfiled and the triage files a duplicate (#1755). A move of the tree makes every such title
stale at once, so the jobs refuse a stale title rather than read past it.

Both jobs call it twice. The first call finds the tokens that the manifest of the checkout does not
hold, and `rows_elsewhere` finds which of them are rows of work that did not land here yet. The
second call adds those rows to `paths`, so it returns the titles that are stale everywhere (#2261).
"""
function stale_titles(issues, paths)
    out = Tuple{Int, String, Vector{String}}[]
    for (number, isopen, title) in issues
        if !(isopen)
            continue
        end
        bad = String[t
                     for t in title_tokens(title)
                     if occursin(r"\.jl\b", t) && !(t in paths)]
        if !(isempty(bad))
            push!(out, (number, title, bad))
        end
    end
    return out
end

# --- git -------------------------------------------------------------------

"""
    tracked_jl_files(; root = REPO_ROOT) -> Vector{String}

Every tracked `.jl` file of `root`, as a path relative to it. ADR 0072's coverage assertion
and ADR 0074's set equality both read this list. `git ls-files` is used rather than `walkdir`
because `measure_directory` ignores `.gitignore` and picks up the untracked `NOTRACK_*` scratch
files (issue #336). A path with a merge conflict sits in the index at stages 1, 2 and 3, so `git ls-files` names it three times. The list is deduplicated, so a gate writes one row for it (issue
#2496).
"""
function tracked_jl_files(; root = REPO_ROOT)
    out = read(Cmd(`git ls-files -z -- '*.jl'`; dir = root), String)
    return sort!(unique!(String[f for f in split(out, '\0') if !isempty(f)]))
end

"""
    source_files(; root = REPO_ROOT) -> Vector{String}

Every tracked `.jl` file under the measured roots, as a path relative to `root`. This is ADR 0074's
expected row set for `code_health/sweep_manifest.toml`, and `test/test_45_sweep_census.jl` compares it against
the rows the manifest holds. It is also the default `files` list of all four gates.
"""
function source_files(; root = REPO_ROOT)
    return String[f for f in tracked_jl_files(; root) if in_scope(f)]
end

function git_short_commit(; root = REPO_ROOT)
    try
        # A root that is not a repository, which a fixture tree is not, answers on stderr. The
        # answer here is "unknown", so the message would be noise in a test log.
        cmd = pipeline(Cmd(`git rev-parse --short HEAD`; dir = root); stderr = devnull)
        return strip(read(cmd, String))
    catch
        return "unknown"
    end
end

# --- the rows of the work that did not land here ---------------------------

"""
    git_output(args; root = REPO_ROOT) -> Union{String, Nothing}

What `git` printed for `args` in `root`, or `nothing` when it failed. A ref that holds no manifest
and a root that is not a repository both fail, and neither is an error of the caller.
"""
function git_output(args; root = REPO_ROOT)
    io = IOBuffer()
    cmd = pipeline(ignorestatus(Cmd(`git $args`; dir = root)); stdout = io,
                   stderr = devnull)
    return success(run(cmd)) ? String(take!(io)) : nothing
end

"""
    manifest_paths(text) -> Set{String}

The paths of the `[file]` table of a sweep manifest. A text that does not parse gives an empty set,
because the manifest of another worktree can be in the middle of an edit or a rebase.
"""
function manifest_paths(text::AbstractString)
    manifest = TOML.tryparse(text)
    if manifest isa TOML.ParserError
        return Set{String}()
    end
    return Set{String}(keys(get(manifest, "file", Dict{String, Any}())))
end

"""
    other_manifests(; root = REPO_ROOT) -> Vector{Pair{String, Set{String}}}

The name and the paths of each sweep manifest that stands beside the one of `root`: the manifest of
each branch of `origin` that this clone fetched, and the one in the working tree of each other
worktree of the clone.

A worktree is read from the disk, not from its branch, because a session files the sweep issue of a
new file before it commits that file. Nothing is fetched, so a branch that another machine pushed
is read after `git fetch origin`.
"""
function other_manifests(; root = REPO_ROOT)
    out = Pair{String, Set{String}}[]
    refs = something(git_output(["for-each-ref", "--format=%(refname:lstrip=2)",
                                 "refs/remotes/origin"]; root), "")
    for ref in eachsplit(refs, '\n'; keepempty = false)
        # `origin/HEAD` is a second name of the default branch.
        if ref == "origin/HEAD"
            continue
        end
        text = git_output(["show", "$ref:code_health/sweep_manifest.toml"]; root)
        if text !== nothing
            push!(out, "branch `$ref`" => manifest_paths(text))
        end
    end
    trees = something(git_output(["worktree", "list", "--porcelain"]; root), "")
    for line in eachsplit(trees, '\n'; keepempty = false)
        if !(startswith(line, "worktree "))
            continue
        end
        dir = chopprefix(line, "worktree ")
        path = joinpath(dir, "code_health", "sweep_manifest.toml")
        if isfile(path) && !(samefile(dir, root))
            push!(out, "worktree `$(basename(dir))`" => manifest_paths(read(path, String)))
        end
    end
    return out
end

"""
    rows_elsewhere(issues, paths; root = REPO_ROOT) -> Dict{String, String}

Each path that an open issue of `issues` names, that is not in `paths`, and that is a row of work
that did not land in `root` yet, with the branch or the worktree that holds the row.

Each of two open branches holds work that the other does not, so an issue that one branch filed
for its new file names no row of the other branch. Such a title is
correct, and a refusal of it stopped every session but one (#2261).

**A path that the history of `HEAD` held is not returned.** The file moved or left here, so the
title is stale, and the row of an older branch or a forgotten worktree does not make it current.
The check needs the history, so in a shallow clone this returns nothing and every title that names
no row stays refused.
"""
function rows_elsewhere(issues, paths; root = REPO_ROOT)
    out = Dict{String, String}()
    missed = unique!(String[t for (_, _, bad) in stale_titles(issues, paths) for t in bad])
    if isempty(missed) ||
       !(git_output(["rev-parse", "--is-shallow-repository"]; root) == "false\n")
        return out
    end
    for (place, held) in other_manifests(; root), path in missed
        if haskey(out, path) || !(path in held)
            continue
        end
        if git_output(["log", "-1", "--format=%h", "HEAD", "--", path]; root) == ""
            out[path] = place
        end
    end
    return out
end

"""
    held_in_history(path; root = REPO_ROOT) -> Bool

Whether the history of `HEAD` of `root` ever held `path`. A title that names such a path, and that
no manifest holds, names a file that moved or left this tree, so the title is stale. A title that
names a path the history never held names a file of work that did not land here, and that no
manifest of a branch or a worktree holds either: the ticket of another session's unlanded file, not
a defect of this checkout (#2595).

In a shallow clone, and in a directory that is no repository, the history cannot answer, so this
returns `false`.
"""
function held_in_history(path::AbstractString; root = REPO_ROOT)
    if git_output(["rev-parse", "--is-shallow-repository"]; root) != "false\n"
        return false
    end
    return git_output(["log", "-1", "--format=%h", "HEAD", "--", path]; root) != ""
end

"""
    by_place(elsewhere) -> Vector{Pair{String, Vector{String}}}

The paths of `rows_elsewhere`, grouped by the branch or the worktree that holds their rows. Both
sweep jobs print one note for each group.
"""
function by_place(elsewhere)
    groups = Dict{String, Vector{String}}()
    for (path, place) in elsewhere
        push!(get!(Vector{String}, groups, place), path)
    end
    return sort!([place => sort!(paths) for (place, paths) in groups]; by = first)
end

# --- the sweep manifest ----------------------------------------------------

"""
    documented_units(path; root = REPO_ROOT) -> Int

The file's count of documented units: a docstring that attaches to a binding, counted from the
source text by parsing with `Meta.parseall` and counting the `Core.@doc` macrocalls at any depth.
It is the `units` key of a `code_health/sweep_manifest.toml` row.

**This is the one definition.** `test/test_45_sweep_census.jl` states what a unit is and why, and
`code_health/sweep_check.jl` measures the same number before the commit. Both call this function,
so the rule moves in one edit.

A field docstring is NOT a unit: inside a struct body a docstring parses as a bare string literal
rather than as a macrocall, so it never reaches this count.
"""
function documented_units(path::AbstractString; root = REPO_ROOT)
    n = 0
    walk_ast(parse_file(path; root)) do node
        if isdocstring(node)
            (n += 1)
        end
        return nothing
    end
    return n
end

"""
    documented_bindings(path; root = REPO_ROOT) -> Vector{String}

The name of the binding each documented unit of the file attaches to, sorted, one entry per unit.
It is the `bindings` key of a swept `code_health/sweep_manifest.toml` row, and its length is the
row's `units`.

**This is the one definition.** A unit is what [`documented_units`](@ref) counts, and this walks
the same macrocalls. The name is [`unit_name`](@ref)'s, so a method docstring names its function
and a Declaration Macro names the type it declares. A documented method appears once per
docstring, so a function with three documented methods is listed three times: the list is a
multiset, not a set.

The count alone cannot see a unit REPLACED one for one, which is issue #1065: a file's estimator
and entry points were rewritten while its count stood still, and its `swept = true` row survived
untouched. The names see it, and `test/test_45_sweep_census.jl` compares them.
"""
function documented_bindings(path::AbstractString; root = REPO_ROOT)
    names = String[]
    walk_ast(parse_file(path; root)) do node
        if isdocstring(node)
            push!(names, unit_name(node.args[end]))
        end
        return nothing
    end
    return sort!(names)
end

"""
    count_section(text, name) -> Int

The count of top-level `# name` headings in the docstring prose `text`.

Julia strips the indentation of a `\"\"\"` block, so a section heading sits at column 0. The count,
not the flag, is the primitive: one string block can document several methods, separated by
horizontal rules, and then carries one heading per method that holds the section. `port_opt_view`
in `src/03_InputData/10_ReturnsResult.jl` is such a block.
"""
function count_section(text::AbstractString, name::AbstractString)
    return count(==(string("# ", name)), rstrip.(split(text, '\n')))
end

"""
    algorithm_sections(path; root = REPO_ROOT) -> Int

The count of the file's documented units whose docstring carries a `# Algorithm` section. It is
the `algorithm` key of a swept `code_health/sweep_manifest.toml` row.

**This is the one definition.** `test/test_26_docs.jl` holds the recorded count as a floor, and
`code_health/sweep_check.jl` measures the same number before the commit. Both call this function,
so the two readings cannot drift. Issue #1491: the check printed the recorded count, and a session
counted the sections by hand.

A docstring counts once however many headings it holds. A docstring whose target names nothing,
by [`definition_name`](@ref), does not count: the floor reads the units a reader names, as the
other section checks of `test/test_26_docs.jl` do.
"""
function algorithm_sections(path::AbstractString; root = REPO_ROOT)
    n = 0
    walk_ast(parse_file(path; root)) do node
        if isdocstring(node) &&
           length(node.args) >= 4 &&
           !isempty(definition_name(node.args[4])) &&
           count_section(docstring_text(node), "Algorithm") > 0
            (n += 1)
        end
        return nothing
    end
    return n
end

"""
    unit_name(e) -> String

The binding a documented unit's definition declares, for [`documented_bindings`](@ref). It is
[`definition_name`](@ref) with one more case, a `module`, which that resolver leaves unnamed so
that a coverage row never attributes a module's lines to the module. It never answers `""`: a
docstring whose target names nothing a reader would call is recorded as `<anonymous>`, so a row's
`bindings` always holds one entry per unit.
"""
function unit_name(e)
    if Meta.isexpr(e, :module) && length(e.args) >= 2
        return defname(e.args[2])
    end
    n = definition_name(e)
    return isempty(n) ? "<anonymous>" : n
end

"""
    row_line(f, m, u, s; algorithm, bindings) -> String

The `code_health/sweep_manifest.toml` line a person pastes back. A swept row also carries the
`algorithm` key that `test/test_26_docs.jl` ratchets and the `bindings` list that
`test/test_45_sweep_census.jl` compares, so the printer takes both: a line pasted without the key
would delete the ratchet's floor, a line pasted without the list would delete the record of the
swept text, and either deletion would read as a correction. An unswept row has neither, and a file
that has no row at all is never swept.

`test/test_45_sweep_census.jl`, `test/test_26_docs.jl` and `code_health/sweep_check.jl` all print
this line, before the commit and after it, so the three printers are one printer.
"""
function row_line(f, m, u, s; algorithm = nothing, bindings = nothing)
    a = isnothing(algorithm) ? "" : string(", algorithm = ", algorithm)
    b = if isnothing(bindings)
        ""
    else
        string(", bindings = [", join((string("\"", n, "\"") for n in bindings), ", "), "]")
    end
    return string("\"", f, "\" = { map = ", m, ", units = ", u, a, ", swept = ", s, b, " }")
end

"""
    candidate_maps(rows, map_names, f) -> Vector{Int}

The child maps a file's own directory already uses. **A `map` is not derivable from a path**, so the
census prints the candidates and a person chooses by subject. Every subdirectory of `src/` and
`ext/` uses exactly one map, and there the answer is an answer. The top level of `src/` holds
files of five maps, and the numeric prefix does not rescue the lookup: the blocks are not
contiguous. `10_` sits between map 2 and map 8, and `25_` returns to map 1. #428 measured this.

A file in a brand-new directory has no sibling row, and then every map is a candidate.
"""
function candidate_maps(rows, map_names, f::AbstractString)
    d = dirname(f)
    ms = sort(unique(r["map"] for (g, r) in rows if dirname(g) == d))
    return isempty(ms) ? sort(parse.(Int, collect(keys(map_names)))) : ms
end

# --- the sweep, as the two scheduled jobs name it ---------------------------
#
# `code_health/sweep_check.jl` runs before the commit and `code_health/sweep_triage.jl` runs on a
# schedule. They read the same two files and write into the same tracker, so the five names below
# are stated here once and aliased into each script.

"""
The umbrella of the map of maps. It is reopened with every child map either job reopens, because a
child map that reopens makes the umbrella's own terminal condition false again.
"""
const SWEEP_UMBRELLA = 404

"""
The label ADR 0084 puts on every sweep issue. Both jobs search the titles that carry it.
"""
const SWEEP_LABEL = "sweep"

"""
Where the sweep jobs write their plan.
"""
const SWEEP_PLAN_DIR = joinpath(DIR, "_sweep")

"""
The sweep manifest of ADR 0074: one row per file under the measured roots.
"""
const MANIFEST_PATH = joinpath(REPO_ROOT, "code_health", "sweep_manifest.toml")

"""
The coverage baseline of ADR 0082, which both sweep jobs read for a file's coverage row.
"""
const COVERAGE_BASELINE_PATH = joinpath(DIR, "coverage_baseline.toml")

# --- the tracker dump ------------------------------------------------------

"""
    read_tracker_dump(path, fields) -> Vector{Vector{String}}

The issues a workflow dumped, one per line, as `fields` tab-separated columns. An absent file means
an empty tracker, which is what the first run sees. A blank line is skipped, and a line of the
wrong width raises with its number, because a short line would otherwise be read as a missing issue
and the job would file a duplicate.

`code_health/triage.jl` dumps four columns and `code_health/sweep_triage.jl` dumps three, so the
width is an argument. The parse is the same parse.
"""
function read_tracker_dump(path::AbstractString, fields::Integer)
    out = Vector{String}[]
    if !(isfile(path))
        return out
    end
    for (i, line) in enumerate(eachline(path))
        if isempty(strip(line))
            continue
        end
        parts = split(line, '\t')
        if !(length(parts) == fields)
            error("$path line $i has $(length(parts)) fields, not $fields: " * repr(line))
        end
        push!(out, String.(parts))
    end
    return out
end

# --- TOML rendering --------------------------------------------------------
#
# ADR 0073 rules that the generator prints the lines itself. `TOML.print` emits one line per key in
# hash order, which makes every regeneration a whole-file diff.

toml_scalar(x::Integer) = string(x)
toml_scalar(x::AbstractString) = "\"" * escape_string(x) * "\""
toml_scalar(x::Bool) = x ? "true" : "false"
toml_scalar(x::AbstractVector) = "[" * join(map(toml_scalar, x), ", ") * "]"

"""
    inline_table(pairs) -> String

Render `pairs` as a TOML inline table, keeping the order given. The stdlib parser accepts an inline
table; `TOML.print` cannot write one.
"""
function inline_table(pairs)
    body = join(("$k = $(toml_scalar(v))" for (k, v) in pairs), ", ")
    return "{ " * body * " }"
end

toml_key(k::AbstractString) = "\"" * escape_string(k) * "\""

"""
    emit_section(io, header, entries)

Write one TOML table whose every entry is a keyed inline table, sorted by key.
"""
function emit_section(io::IO, header::AbstractString, entries)
    println(io, "[", header, "]")
    for (k, v) in sort(collect(entries); by = first)
        println(io, toml_key(k), " = ", inline_table(v))
    end
    return nothing
end

function emit_provenance(io::IO, entries)
    println(io, "[provenance]")
    for (k, v) in entries
        println(io, k, " = ", toml_scalar(v))
    end
    return nothing
end

read_toml(path::AbstractString) = isfile(path) ? TOML.parsefile(path) : Dict{String, Any}()

# --- rulings ---------------------------------------------------------------

"""
    read_rulings() -> Dict

The hand-written file of ADR 0073: the thresholds, the Unmeasured Paths, the Exemptions, the
Rationales and the Dismissals. Nothing in it is measured.
"""
function read_rulings()
    if !(isfile(RULINGS_PATH))
        error("code_health/rulings.toml is missing. The gate cannot read its thresholds.")
    end
    return TOML.parsefile(RULINGS_PATH)
end

thresholds(rulings) = rulings["thresholds"]

"""
    unmeasured_paths(rulings) -> Vector{String}

The path prefixes ADR 0072 names as never measured.
"""
unmeasured_paths(rulings) = String[e["path"] for e in get(rulings, "unmeasured_path", [])]

"""
    exempt_definitions(rulings, metric) -> Set{Tuple{String, String}}

The Exemptions for one metric, keyed `(path, definition)`. ADR 0072 and issue #356 bind an
Exemption to candidacy alone. It is dropped before the file's maximum is taken for the candidacy
test, and it never touches the baseline.
"""
function exempt_definitions(rulings, metric::AbstractString)
    keys = Set{Tuple{String, String}}()
    for e in get(rulings, "exemption", [])
        if e["metric"] == metric
            push!(keys, (e["path"], e["definition"]))
        end
    end
    return keys
end

"""
    check_rationale_citations(rulings)

Every Dismissal, every Exemption and every Coverage Exemption must cite a Rationale that the file
defines. ADR 0071 makes a new Rationale the maintainer's act, so an unknown citation is a broken
record, not a new claim.
"""
function check_rationale_citations(rulings)
    known = Set(keys(get(rulings, "rationale", Dict{String, Any}())))
    bad = String[]
    for (kind, entries) in (("dismissal", get(rulings, "dismissal", [])),
                            ("perf_dismissal", get(rulings, "perf_dismissal", [])),
                            ("exemption", get(rulings, "exemption", [])),
                            ("coverage_exemption", get(rulings, "coverage_exemption", [])))
        for e in entries
            r = get(e, "rationale", nothing)
            if r === nothing || !(r in known)
                push!(bad, "$kind entry cites unknown rationale $(repr(r))")
            end
        end
    end
    return bad
end

# --- coverage --------------------------------------------------------------

"""
    coverage_failures(rulings) -> Vector{String}

ADR 0072's total-coverage assertion. Every tracked `.jl` file is measured or is matched by an
Unmeasured Path. A file that is neither turns the gate red, so a new top-level directory cannot
fall through unmeasured and silent.
"""
function coverage_failures(rulings)
    prefixes = unmeasured_paths(rulings)
    bad = String[]
    for f in tracked_jl_files()
        if in_scope(f)
            continue
        end
        if any(p -> startswith(f, p), prefixes)
            continue
        end
        push!(bad, f)
    end
    return bad
end

# --- provenance ------------------------------------------------------------

"""
    provenance_failures(recorded, measured) -> Vector{String}

ADR 0073 compares every provenance field except `commit`, and any mismatch fails. The baseline is
always older than the tree, so the commit is context for a reader and never binds.
"""
function provenance_failures(recorded, measured)
    bad = String[]
    for (k, v) in measured
        if k == "commit"
            continue
        end
        r = get(recorded, k, nothing)
        if r != v
            push!(bad, "  $k: baseline $(repr(r)), now $(repr(v))")
        end
    end
    return bad
end

function provenance_message(bad)
    io = IOBuffer()
    println(io, "The analyser moved under the baseline.")
    for line in bad
        println(io, line)
    end
    print(io,
          "Refresh the baseline in the SAME commit that moves code_health/Manifest.toml. Keep ",
          "the new Manifest: do not restore the old one. In a commit that changes nothing under ",
          "src/ or ext/, run `julia -t 1 --project=code_health code_health/<gate>.jl refresh ",
          "--accept-rise` for each gate named above. Each rise then belongs to the analyser, ",
          "not to the code.")
    return String(take!(io))
end

# --- the ratchet -----------------------------------------------------------

"""
    Move

One number of the tree that differs from the number the baseline records for it. [`rises`](@ref)
returns the numbers that stand above their row, and [`falls`](@ref) the numbers that stand below
it. `group` names the JET run, or is empty where the generated file has no runs.
"""
struct Move
    group::String
    key::String
    metric::String
    old::Int
    new::Int
end

"""
    rises(recorded, measured, metrics; group = "") -> Vector{Move}

ADR 0076's pass rule, applied per key and per metric. The comparison is never per total, so a fall
in one file cannot pay for a rise in another. Keys absent from either side are the business of
ADR 0074's set equality and are skipped here. A rise outside the [`GateScope`](@ref) of a scoped
run is counted as foreign and dropped.
"""
function rises(recorded, measured, metrics; group::AbstractString = "")
    out = moves(>, recorded, measured, metrics, group)
    filter!(r -> scoped(r.key), out)
    return out
end

"""
    falls(recorded, measured, metrics; group = "") -> Vector{Move}

Every number that the baseline records above the tree, per key and per metric. ADR 0073 records a
fall only when someone runs `refresh`, so a row stands above the tree from the commit that lowered
the number until the next refresh, and `check` passes it. A fall never fails a run: the gate names
it, and the refresh records it (#2714). A fall outside the [`GateScope`](@ref) of a scoped run is
dropped and is not counted as foreign, because it fails nothing.
"""
function falls(recorded, measured, metrics; group::AbstractString = "")
    out = moves(<, recorded, measured, metrics, group)
    filter!(r -> answers_for(r.key), out)
    return out
end

"""
    moves(cmp, recorded, measured, metrics, group) -> Vector{Move}

Every number of `measured` for which `cmp(new, old)` holds against its row in `recorded`, sorted.
Keys absent from either side are the business of ADR 0074's set equality and are skipped.
"""
function moves(cmp, recorded, measured, metrics, group::AbstractString)
    out = Move[]
    for (key, new) in measured
        old = get(recorded, key, nothing)
        if old === nothing
            continue
        end
        for m in metrics
            if cmp(new[m], old[m])
                push!(out, Move(group, key, m, old[m], new[m]))
            end
        end
    end
    return sort!(out; by = r -> (r.group, r.key, r.metric))
end

# --- set equality and rename pairing ---------------------------------------

"""
    set_differences(expected, recorded) -> (missing_rows, dead_rows)

ADR 0074's rule. `missing_rows` are in-scope keys the generated file does not name, and `dead_rows`
are rows that name nothing. Both are the same failure, and the gate never invents a number. A row
outside the [`GateScope`](@ref) of a scoped run is counted as foreign and dropped from both.
"""
function set_differences(expected, recorded)
    exp_set, rec_set = Set(expected), Set(recorded)
    return sort!(filter!(scoped, collect(setdiff(exp_set, rec_set)))),
           sort!(filter!(scoped, collect(setdiff(rec_set, exp_set))))
end

"""
    pair_renames(dead, added, recorded, measured, equal) -> (pairs, unpaired_dead, unpaired_added)

ADR 0074 pairs a dead row with an unnamed file when `equal` holds between the recorded row and the
measured one, and carries the row across with no flag. The pairing is safe by arithmetic: when the
numbers are equal it does not matter which dead row takes which new path, so the multiset of
recorded numbers cannot rise.
"""
function pair_renames(dead, added, recorded, measured, equal)
    pairs = Pair{String, String}[]
    left, right = copy(dead), copy(added)
    for d in dead
        i = findfirst(a -> equal(recorded[d], measured[a]), right)
        if i === nothing
            continue
        end
        a = right[i]
        push!(pairs, d => a)
        deleteat!(right, i)
        deleteat!(left, findfirst(==(d), left))
    end
    return pairs, left, right
end

"""
    entries_by_run(files, recorded, measured, equal) -> Dict{String, NamedTuple}

ADR 0074 over a baseline keyed by run. `recorded` and `measured` map each run to its rows, and the
result maps each run of `measured` to `(; pairs, added)`.

A run that the baseline holds pairs its renames with [`pair_renames`](@ref), and `added` holds the
files that stay unpaired. A run that the baseline does not hold has no rows to pair with, so its
`added` holds the files that every held run counts as added: the files new to the tree. A file that
the tree held before enters the new run with its measured number. With no run held, the refresh
writes the first baseline, and no file is added. Issue #2189.
"""
function entries_by_run(files, recorded, measured, equal)
    out = Dict{String,
               @NamedTuple{pairs::Vector{Pair{String, String}}, added::Vector{String}}}()
    held = [run for run in keys(measured) if !isempty(get(recorded, run, Dict()))]
    for run in held
        rec = recorded[run]
        missing_rows, dead_rows = set_differences(files, collect(keys(rec)))
        pairs, _, added = pair_renames(dead_rows, missing_rows, rec, measured[run], equal)
        out[run] = (; pairs, added)
    end
    new = if isempty(held)
        String[]
    else
        sort!(collect(reduce(intersect, (out[r].added for r in held))))
    end
    for run in keys(measured)
        if !haskey(out, run)
            out[run] = (; pairs = Pair{String, String}[], added = copy(new))
        end
    end
    return out
end

# --- refusing a refresh ----------------------------------------------------

"""
    RefreshRefused

A refresh that must not write a file. ADR 0075 makes the Refresh Artifact whatever the refresh
wrote, so a refused refresh publishes nothing.
"""
struct RefreshRefused <: Exception
    message::String
end

Base.showerror(io::IO, e::RefreshRefused) = print(io, e.message)

"""
    refuse_rise(kind, rises)

ADR 0073's refresh contract. A bare refresh lowers a number, so its diff is always an improvement
and it is safe to run without thought. Recording a rise is a second, named act.
"""
function refuse_rise(kind::AbstractString, rs::Vector{Move})
    io = IOBuffer()
    for r in rs
        g = isempty(r.group) ? "" : "[$(r.group)] "
        println(io, "ERROR: $g$(r.key) $(r.metric) rose $(r.old) -> $(r.new).")
    end
    print(io, "Re-run with --accept-rise to record ", length(rs), " rise(s) in $kind.")
    return throw(RefreshRefused(String(take!(io))))
end

# --- reporting -------------------------------------------------------------

"""
    annotate(path, message; level = "error")

One `::error` annotation per offending file, per ADR 0077, or one of another `level`, such as the
`notice` of [`note_falls`](@ref). Outside CI the annotation syntax is
dropped and the same text is printed plainly. The message repeats the path: GitHub moves `file=`
into the metadata of the annotation, so the log of a failed run (`gh run view --log-failed`)
would show the message with no file.
"""
function annotate(path::AbstractString, message::AbstractString;
                  level::AbstractString = "error")
    if is_ci()
        println("::", level, " file=", path, "::", path, ": ", message)
    else
        println("  ", path, ": ", message)
    end
    return nothing
end

function step_summary(text::AbstractString)
    path = get(ENV, "GITHUB_STEP_SUMMARY", "")
    if !(isempty(path))
        open(io -> println(io, text), path, "a")
    end
    return nothing
end

"""
    move_table(moves) -> String

The markdown table ADR 0077 writes to the step summary. It names every offending file, including
one whose number rose because a Declaration Macro in another file changed, since such a file is
absent from the diff and gets no annotation. [`note_falls`](@ref) writes the same table for the
numbers that fell.
"""
function move_table(rs::Vector{Move})
    io = IOBuffer()
    grouped = any(r -> !isempty(r.group), rs)
    println(io, if grouped
                "| run | file | metric | baseline | now |"
            else
                "| file | metric | baseline | now |"
            end)
    println(io, grouped ? "| --- | --- | --- | --- | --- |" : "| --- | --- | --- | --- |")
    for r in rs
        if grouped
            println(io, "| ", r.group, " | ", r.key, " | ", r.metric, " | ", r.old, " | ",
                    r.new, " |")
        else
            println(io, "| ", r.key, " | ", r.metric, " | ", r.old, " | ", r.new, " |")
        end
    end
    return String(take!(io))
end

"""
    routes(; dismissal) -> String

ADR 0075's one message for everyone, in its three routes. Route 2 is named in CI rather than left
to the documentation, because a new Rationale needs the maintainer and that is the one route a
contributor without write access cannot finish alone. The complexity message drops it, because a
Dismissal is a JET-only instrument.

The design picks the route, not the number (ADR 0075, amendment of 2026-11-12, #2060). Route 1
applies when the lower form is also the better design. The record of the rise applies when the
higher number comes from the correct form. The last line forbids the change of a signature, a type
bound or the home of a function only to pass a ratchet.
"""
function routes(; dismissal::Bool)
    io = IOBuffer()
    println(io,
            "A refresh by reflex is not the fix. The design picks the route, not the number.")
    println(io, "  1. Lower the number, when the lower form is also the better design.")
    rise = if dismissal
        println(io,
                "  2. Add a Dismissal to code_health/rulings.toml citing an approved Rationale.")
        println(io,
                "     Say so in the pull request if the Rationale is new: a new one needs the maintainer.")
        3
    else
        2
    end
    println(io,
            "  $rise. Record the rise, when the higher number comes from the correct form: the precedent")
    println(io,
            "     of the library, a testable signature, the right file for the subject. The number must")
    println(io,
            "     stay within its threshold in code_health/rulings.toml. Name the rise and its reason in")
    println(io,
            "     the commit. Download the Refresh Artifact from this run, put the file at its committed")
    println(io, "     path under code_health/, and commit it. Locally the same act is")
    println(io,
            "     `julia --project=code_health code_health/<tool>.jl refresh --accept-rise`.")
    println(io,
            "Never change a signature, a type bound or the home of a function only to pass a ratchet.")
    print(io, "See docs/src/contribute/3-code-health.md.")
    return String(take!(io))
end

"""
    note_falls(fs, command)

Name each number that the baseline records above the tree, and the `command` that records the
falls. The note never fails a run. A fall is the work of the branch that lowered the number, so
the note reaches its author on that branch: in the output of a local `check`, and on CI as a
`notice` annotation on the file and a table in the step summary (#2714). A key that names no file,
such as a macro of the Expansion Bound, prints without an annotation.
"""
function note_falls(fs::Vector{Move}, command::AbstractString)
    if isempty(fs)
        return nothing
    end
    for f in fs
        run = isempty(f.group) ? "" : " in run $(f.group)"
        message = "$(f.metric) fell from $(f.old) to $(f.new)$run, and the baseline still " *
                  "records $(f.old)."
        if in_scope(f.key)
            annotate(f.key, message; level = "notice")
        else
            println("  ", f.key, ": ", message)
        end
    end
    println("NOTE: the baseline records ", length(fs),
            " number(s) above the tree. A refresh records each fall, and commit it with the change:")
    println("  ", command)
    step_summary("### Recorded above the tree\n\nA refresh records each fall: `$command`.\n\n" *
                 move_table(fs))
    return nothing
end

# --- the branch scope ------------------------------------------------------

"""
    GateScope

The rows one run of a gate answers for. `files` is `nothing` for the whole tree, which is the
default and the only value CI uses. `--against <ref>` or `--files <path>...` sets it to the files a
branch touches, and [`rises`](@ref) and [`set_differences`](@ref) then keep a row only when its key
is in the set. Every row they drop is named in `foreign`.

A key outside [`MEASURED_ROOTS`](@ref), such as a macro name of `code_health/expansion.jl`, is
always in scope. A scoped run never hides a row it cannot attribute to a file.

The scope serves a branch on a busy map, where a baseline lags `origin/main` and a plain `check`
reports rows that other commits raised. It is not a verdict. A rise in a file the branch did not
touch can still be the branch's own: a JET report moves to a caller in another file, and a
Declaration Macro raises the files that call it. So a scoped run prints every foreign row by name,
and the plain `check` on CI stays the gate.
"""
mutable struct GateScope
    files::Union{Nothing, Set{String}}
    foreign::Set{String}
end

"""
The scope of the running script. Each entry script is one process with one command line, so one
value serves it. [`run_script`](@ref) sets it before it measures.
"""
const SCOPE = GateScope(nothing, Set{String}())

"""
    scoped(key) -> Bool

Whether a row keyed by `key` is in the [`GateScope`](@ref). A row outside it is recorded in
`SCOPE.foreign`.
"""
function scoped(key::AbstractString)
    if answers_for(key)
        return true
    end
    push!(SCOPE.foreign, key)
    return false
end

"""
    answers_for(key) -> Bool

Whether the run answers for a row keyed by `key`: every row of a run over the whole tree, a key
that names no file, and a file of the [`GateScope`](@ref). It records nothing, where
[`scoped`](@ref) records a foreign row.
"""
function answers_for(key::AbstractString)
    return SCOPE.files === nothing || !(in_scope(key)) || key in SCOPE.files
end

"""
    set_scope!(files)

Set the [`GateScope`](@ref) to `files`, or to the whole tree when `files` is `nothing`, and forget
the foreign rows of an earlier run.
"""
function set_scope!(files)
    SCOPE.files = files === nothing ? nothing : Set{String}(files)
    empty!(SCOPE.foreign)
    return SCOPE
end

"""
    branch_files(ref; root = REPO_ROOT) -> Vector{String}

Every path the branch changes against `ref`: the commits since the merge-base, the staged and
unstaged edits, and the untracked files. A deleted or renamed file is named by its old path too.

The diff starts at the merge-base, not at `ref`. A sibling ticket that lands on `origin/main` after
this branch started moves `ref`, and a diff against `ref` itself names every file the sibling
changed as a change of this branch.
"""
function branch_files(ref::AbstractString; root = REPO_ROOT)
    lines(c) = String.(filter!(!isempty, split(read(Cmd(c; dir = root), String), '\n')))
    base = only(lines(`git merge-base $ref HEAD`))
    files = String[]
    append!(files, lines(`git diff --name-only --no-renames $base --`))
    append!(files, lines(`git diff --name-only --no-renames --cached $base --`))
    append!(files, lines(`git ls-files --others --exclude-standard`))
    return sort!(unique!(files))
end

"""
    ROW_RE

The key of one row of a generated baseline: a quoted path at the start of the line. Every
generated file writes one row to one line, under a section header such as `[file]` or
`[run.main.file]`.
"""
const ROW_RE = r"^\"([^\"]+)\" = "

"""
    keep_foreign_rows(new_text, old_text) -> String

The refresh of a scoped run. Each row of `new_text` outside the [`GateScope`](@ref) takes its
line from `old_text` under the same section, so the refresh records the branch's rows and leaves
every other row as the baseline had it. A foreign row that `old_text` does not hold keeps its new
line, because ADR 0074's set equality needs a row for every file in scope. A row of `old_text` whose
file is gone is dropped for the same reason.
"""
function keep_foreign_rows(new_text::AbstractString, old_text::AbstractString)
    old = Dict{Tuple{String, String}, String}()
    section = ""
    for line in split(old_text, '\n')
        if startswith(line, "[")
            section = line
        elseif (m = match(ROW_RE, line)) !== nothing
            old[(section, m[1])] = line
        end
    end
    out = String[]
    section = ""
    for line in split(new_text, '\n')
        if startswith(line, "[")
            section = line
        elseif (m = match(ROW_RE, line)) !== nothing && !(answers_for(m[1]))
            line = get(old, (section, m[1]), line)
        end
        push!(out, line)
    end
    return join(out, '\n')
end

"""
    print_foreign(io = stdout)

Name the rows a scoped run dropped. Silence would read as a clean tree, and the plain `check`
still fails on these rows.
"""
function print_foreign(io::IO = stdout)
    if SCOPE.files === nothing
        return nothing
    end
    println(io, "Scoped to ", length(SCOPE.files), " file(s) this branch touches.")
    if !(isempty(SCOPE.foreign))
        println(io, length(SCOPE.foreign),
                " row(s) outside that scope also differ from the baseline, and a plain `check` reports them:")
        for f in sort!(collect(SCOPE.foreign))
            println(io, "  ", f)
        end
    end
    return nothing
end

"""
    record_gate(name; root = REPO_ROOT)

Record that the gate of the baseline `name` passed on this tree, for the push guard of
`code_health/gate_stamp.sh`. The guard reads a stamp as a green run, so [`run_script`](@ref)
calls this only after a green `check`, or after a `refresh` whose written file verifies green. The guard also
refuses a push when `origin/main` changed a file of the branch after a gate measured it, because
that gate measured a tree nobody will ship.

The stamp is a convenience of a local worktree. A failure to write it, on CI or with no `git`,
must never turn a gate red, so it is ignored.
"""
function record_gate(name::AbstractString; root = REPO_ROOT)
    gate = gate_name(name)
    try
        cmd = Cmd(`bash $(joinpath(DIR, "gate_stamp.sh")) record $gate`; dir = root)
        run(pipeline(cmd; stdout = devnull, stderr = devnull))
    catch
    end
    return nothing
end

"""
    gate_name(name) -> String

The gate of the baseline file `name`, which is also the name of its entry script:
`complexity_baseline.toml` is the gate `complexity` of `code_health/complexity.jl`, and
`expansion_bound.toml` the gate `expansion`.
"""
function gate_name(name::AbstractString)
    return replace(first(splitext(basename(name))), r"_(baseline|bound)$" => "")
end

# --- the command line ------------------------------------------------------

"""
    Command

One command line of an entry script. `against` is the ref of `--against`, and `files` the paths of
`--files`. At most one of the two is set, and neither is set for a run over the whole tree.
"""
struct Command
    verb::Symbol
    accept_rise::Bool
    against::Union{Nothing, String}
    files::Union{Nothing, Vector{String}}
end

Command(verb::Symbol, accept_rise::Bool) = Command(verb, accept_rise, nothing, nothing)

"""
    refresh_command(name, cmd) -> String

The refresh that records the falls a `check` named, in the scope of that `check`, so a scoped run
names a refresh that keeps every foreign row as the baseline has it.
"""
function refresh_command(name::AbstractString, cmd::Command)
    scope = if cmd.against !== nothing
        " --against " * cmd.against
    elseif cmd.files !== nothing
        " --files " * join(cmd.files, ' ')
    else
        ""
    end
    return "julia --project=code_health code_health/$(gate_name(name)).jl refresh" * scope
end

const USAGE = """
usage: <tool>.jl check | refresh | refresh --accept-rise
       ... [--against <ref> | --files <path>...]

  --against <ref>      answer only for the files this branch changes since its merge-base with
                       <ref>, such as origin/main. Every other row is named and does not fail.
  --files <path>...    answer only for the paths named.

A scoped refresh records the rows in scope and keeps every other row as the baseline has it."""

function parse_command(args)
    if isempty(args) || !(args[1] in ("check", "refresh"))
        error(USAGE)
    end
    verb = Symbol(args[1])
    accept_rise, against, files = false, nothing, nothing
    i = 2
    while i <= length(args)
        a = args[i]
        if a == "--accept-rise" && verb === :refresh && !accept_rise
            accept_rise = true
            i += 1
        elseif a == "--against" &&
               against === nothing &&
               files === nothing &&
               i < length(args)
            against = args[i + 1]
            i += 2
        elseif a == "--files" && against === nothing && files === nothing
            j = something(findnext(x -> startswith(x, "--"), args, i + 1), length(args) + 1)
            files = String.(args[(i + 1):(j - 1)])
            if isempty(files)
                error(USAGE)
            end
            i = j
        else
            error(USAGE)
        end
    end
    return Command(verb, accept_rise, against, files)
end

"""
    command_scope(cmd; root = REPO_ROOT) -> Union{Nothing, Vector{String}}

The files a command answers for: the branch's files for `--against`, the named paths for
`--files`, and `nothing` for the whole tree.
"""
function command_scope(cmd::Command; root = REPO_ROOT)
    if cmd.against !== nothing
        return branch_files(cmd.against; root)
    end
    return cmd.files
end

"""
    write_artifact(name, text)

Stage the Refresh Artifact of ADR 0075: the generated baseline as `refresh --accept-rise` would
write it, uploaded from the failing run. The contributor puts the file at its committed path and
commits it, and needs no Julia at all.
"""
function write_artifact(name::AbstractString, text::AbstractString)
    mkpath(ARTIFACT_DIR)
    path = joinpath(ARTIFACT_DIR, name)
    write(path, text)
    println("Wrote the Refresh Artifact to code_health/_refresh/", name, ".")
    return path
end

"""
    run_script(args; name, measure, render, verify, publish, falls, root = REPO_ROOT)

The one flow the entry scripts share.

`measure` returns the measurement. `render(measurement, recorded, accept_rise)` returns the text
the refresh would write, or throws `RefreshRefused`. `verify(measurement, recorded)` returns the
failure text of a check, empty when the check is green, and a flag saying whether provenance
matched. A provenance mismatch publishes nothing, because the numbers came from the wrong tools.
`falls(measurement, recorded)` returns each binding number that the baseline records above the
tree, and a `check` whose provenance matched names them with [`note_falls`](@ref) and passes.

`--against <ref>` and `--files <path>...` set the [`GateScope`](@ref) before the measurement.

A green `check` records a gate stamp with [`record_gate`](@ref). A `refresh` reads back the file it
wrote and calls `verify` on it, with the measurement it already has. It records the stamp when that
returns no failure. A red `check`, a refused `refresh` and a `refresh` whose file verifies red
record none. The last one prints the failures and returns 0, because it wrote its file. A `check`
whose provenance does not match is red, so it records none. `root` is the repository whose stamps
the run writes, and whose branch `--against` reads.
"""
function run_script(args; name::AbstractString, measure, verify, render, publish,
                    falls = (_, _) -> Move[], root::AbstractString = REPO_ROOT)
    cmd = parse_command(args)
    set_scope!(command_scope(cmd; root))
    path = joinpath(DIR, name)
    recorded = read_toml(path)
    measurement = measure()
    # A scoped refresh keeps every foreign row as the baseline has it. The whole-tree refresh
    # writes the text as rendered.
    function scoped_text(text)
        if isfile(path) && SCOPE.files !== nothing
            return keep_foreign_rows(text, read(path, String))
        end
        return text
    end
    if cmd.verb === :refresh
        local text
        try
            text = scoped_text(render(measurement, recorded, cmd.accept_rise))
        catch e
            # A refused refresh is an ordinary answer, not a crash. ADR 0073 fixes the text, and a
            # Julia stacktrace on top of it would bury the one line that says what to do.
            if !(e isa RefreshRefused)
                rethrow()
            end
            println(stderr, e.message)
            return 1
        end
        write(path, text)
        println("Refreshed code_health/", name, ".")
        # A refresh can write a file that the next check refuses, such as under a Coverage
        # Exemption that no line meets, so the file is verified before the stamp.
        failures, _ = verify(measurement, read_toml(path))
        print_foreign()
        if isempty(failures)
            record_gate(name; root)
        else
            println("A `check` of this file is red, so this refresh records no gate stamp:")
            foreach(println, failures)
        end
        return 0
    end
    failures, provenance_ok = verify(measurement, recorded)
    if provenance_ok
        note_falls(falls(measurement, recorded), refresh_command(name, cmd))
    end
    print_foreign()
    if isempty(failures)
        publish(measurement)
        record_gate(name; root)
        return 0
    end
    for f in failures
        println(f)
    end
    if provenance_ok
        try
            write_artifact(name, scoped_text(render(measurement, recorded, true)))
        catch e
            if !(e isa RefreshRefused)
                rethrow()
            end
            println("No Refresh Artifact: ", e.message)
        end
    else
        println("No Refresh Artifact: the provenance does not match.")
    end
    return 1
end

end # module
