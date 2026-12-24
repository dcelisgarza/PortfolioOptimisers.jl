"""
    zero_round_off_sum(s::Number, a::Number, n::Integer) -> Number

Return zero when a sum is round-off of its terms, and the sum itself in every other case.

Terms that cancel in exact arithmetic leave a sum of the size of their rounding, such as `0.1 + 0.2 - 0.3`, which is `5.6e-17`. No digit of that sum is correct. The bound comes from the terms, so a small sum of small terms keeps its value.

# Mathematical definition

```math
\\begin{align}
\\lvert s \\rvert &< n\\, u \\sum_{j = 1}^{n} \\lvert c_{j} \\rvert\\,.
\\end{align}
```

Where:

  - ``s``: The computed sum of the terms.
  - ``c_{j}``: Term ``j`` of the sum.
  - ``n``: Number of terms.
  - ``u``: The [`round_off_unit`](@ref) of the type of ``s``.

A sum of one term never meets the bound, and neither does a sum of an exact type.

# Arguments

  - `s`: The sum.
  - `a`: The sum of the absolute values of the terms.
  - `n`: The number of terms.

# Returns

  - `s::Number`: The sum, or zero when it meets the bound.

# Related

  - [`round_off_unit`](@ref)
  - [`add_constraint_row_term!`](@ref)
  - [`_parse_equation`](@ref)
  - [`get_linear_constraints`](@ref)
  - [`get_black_litterman_views`](@ref)
  - [`project_linear_constraint`](@ref)
"""
function zero_round_off_sum(s::Number, a::Number, n::Integer)
    return abs(s) < n * round_off_unit(typeof(s)) * a ? zero(s) : s
end
"""
    _parse_equation(lhs, opstr::AbstractString, rhs, datatype::DataType = Float64)

Parse and canonicalise a linear constraint equation from Julia expressions.

The function takes both sides of an equation as expressions, and the comparison operator as a string. It evaluates the numeric calls, moves every term to the left-hand side, sums the coefficient of each variable, and returns the equation in canonical form as a [`ParsingResult`](@ref).

# Algorithm

 1. Fold the constant subexpressions of both sides with [`eval_numeric_functions`](@ref), giving `lexpr` and `rexpr`, and check each with [`rethrow_parse_error`](@ref).
 2. Build `diff_expr`, the expression `lexpr - (rexpr)`. This moves every term of the equation to the left-hand side.
 3. Walk `diff_expr` with [`_collect_terms`](@ref), giving `terms`, one `(coefficient, variable)` pair per term.
 4. Accumulate `terms` into `varmap`, which holds the sum of the coefficients of each variable name, the sum of their absolute values and their count. Accumulate the coefficients that carry no variable into `constant`.
 5. Read `variables` and `coefficients` off `varmap`. A coefficient that is round-off of its terms is zero, as [`zero_round_off_sum`](@ref) states, so `0.1*A + 0.2*A - 0.3*A` gives the coefficient zero. Take `rhs_val` as the negated `constant`. This moves the constant to the right-hand side.
 6. Render each pair with [`format_term`](@ref), join the renderings with `+`, and fold `+ -` into `-`, giving the canonical string `formatted`.
 7. Return the [`ParsingResult`](@ref) built from `variables`, `coefficients`, `opstr`, `rhs_val` and `formatted`.

# Arguments

  - `lhs`: Left-hand side of the equation as a Julia expression.
  - `opstr`: Comparison operator as a string.
  - `rhs`: Right-hand side of the equation as a Julia expression.
  - `datatype`: Numeric type for coefficients and right-hand side.

# Returns

  - `res::ParsingResult`: The variables, coefficients, operator, right-hand side and formatted string of the equation in canonical form. The order of `vars` is the order the variable map iterates in, and it is not the order the equation was written in.

# Related

  - [`ParsingResult`](@ref)
  - [`parse_equation`](@ref)
  - [`eval_numeric_functions`](@ref)
  - [`_collect_terms`](@ref)
  - [`zero_round_off_sum`](@ref)
  - [`format_term`](@ref)
"""
function _parse_equation(lhs, opstr::AbstractString, rhs,
                         datatype::DataType = Float64)::ParsingResult
    # 3. Evaluate numeric functions on both sides
    lexpr = eval_numeric_functions(lhs, datatype)
    rethrow_parse_error(lexpr, :lhs)
    rexpr = eval_numeric_functions(rhs, datatype)
    rethrow_parse_error(rexpr, :rhs)

    # 4. Move all terms to LHS: lhs - rhs == 0
    diff_expr = :($lexpr - ($rexpr))

    # 5. Expand and collect like terms
    terms = _collect_terms(diff_expr, datatype)

    # 6. Separate variables and constant
    # The sum of the coefficients of each variable, the sum of their absolute values, and
    # their count: only the terms know the rounding of a coefficient that cancels (#2997).
    varmap = Dict{String, Tuple{datatype, datatype, Int}}()
    constant = zero(datatype)
    for (coeff, var) in terms
        if isnothing(var)
            constant += coeff
        else
            c, a, n = get(varmap, var, (zero(datatype), zero(datatype), 0))
            varmap[var] = (c + coeff, a + abs(coeff), n + 1)
        end
    end

    # 7. Move constant to RHS, variables to LHS
    variables = collect(keys(varmap))
    coefficients = [zero_round_off_sum(varmap[v]...) for v in variables]
    rhs_val = -constant

    # 8. Format the simplified expression
    lhs_str = join([format_term(coeff, var)
                    for (coeff, var) in zip(coefficients, variables)], " + ")
    lhs_str = replace(lhs_str, "+ -" => "-", "  " => " ")
    rhs_str = string(rhs_val)
    formatted = strip("$lhs_str $opstr $rhs_str")
    return ParsingResult(variables, coefficients, opstr, rhs_val, formatted)
end
"""
    parse_equation(eqn::EqnType;
                   ops1::Tuple = ("==", "<=", ">="), ops2::Tuple = (:call, :(==), :(<=), :(>=)),
                   datatype::DataType = Float64, kwargs...)

Parse a linear constraint equation from a string into a structured [`ParsingResult`](@ref).

An equation string can come from outside the program, so both forms of input meet a limit of `EQUATION_LIMITS[]` before any recursive walk. The function caps the length of the string form before `Meta.parse` runs, and no length limit applies to the `Expr` form. It then caps the depth of the expression tree of both forms, so one number bounds the recursion for either form.

Julia parses the equation, so the number syntax of Julia applies. `2e1` is the number `20.0` and `2f1` is the number `20.0f0`, and neither is a coefficient times a variable `e1` or `f1`. Write `2*f1` for a variable whose name starts like an exponent.

A decimal such as `0.3` is a `Float64` in Julia, also when `datatype` is wider. Write `3//10`, `3 / 10` or `big"0.3"` for the full precision of a wider `datatype`. A Julia string needs a `\\` before each quote of a `big` literal, and a fraction needs none. Each coefficient has the type `datatype` in the result.

# Algorithm

The method that Julia selects is the algorithm, and one method handles each shape of `eqn`.

 1. When `eqn` is a vector, apply this function to each element, and return the vector of results.
 2. When `eqn` is a string, check its length against `EQUATION_LIMITS[].max_length`, and refuse the pattern `++`.
 3. Find the first operator of `ops1` that occurs in the string, giving `opstr`, and split the string on it into `lhs` and `rhs`.
 4. Parse both parts with `Meta.parse`, giving `lexpr` and `rexpr`, check each with [`rethrow_parse_error`](@ref), and check the depth of each against `EQUATION_LIMITS[].max_depth` with [`_expr_depth_exceeds`](@ref).
 5. When `eqn` is an `Expr`, check its depth against `EQUATION_LIMITS[].max_depth` with [`_expr_depth_exceeds`](@ref), and refuse a `++` pattern with [`has_invalid_plus`](@ref).
 6. Check that the head of the expression is a call and is exactly one operator of `ops2`, giving `opstr`, and read `lhs` and `rhs` off the arguments of the call.
 7. Give `opstr` and the two sides to [`_parse_equation`](@ref), which puts them in canonical form and builds the [`ParsingResult`](@ref).

# Arguments

  - `eqn`: The equation string to parse.

      + `eqn::AbstractVector`: Each element needs to meet the criteria below.

      + `eqn::AbstractString`: Must contain exactly one comparison operator from `ops1`.

          * `ops1`: Tuple of valid comparison operators as strings.

      + `eqn::Expr`: Must contain exactly one comparison operator from `ops2`.

          * `ops2`: Tuple of valid comparison operator expressions.

  - `datatype`: The numeric type to use for coefficients and right-hand side.

  - `kwargs...`: Additional keyword arguments, ignored.

# Validation

  - `length(eqn) <= EQUATION_LIMITS[].max_length`, for the string form. A `Meta.ParseError` naming both lengths is thrown otherwise.
  - The expression tree of `eqn` is no deeper than `EQUATION_LIMITS[].max_depth`, for both forms. The string form is checked after `Meta.parse`, on each side of the operator. A `Meta.ParseError` naming the limit is thrown otherwise.
  - `eqn` holds no `++` pattern.
  - `eqn` holds exactly one comparison operator, from `ops1` for the string form and from `ops2` for the `Expr` form.
  - The head of the `Expr` form is a call.
  - A macro call in `eqn` is a literal that [`read_literal_macro`](@ref) reads.
  - Neither side of the equation is empty or incomplete, which [`rethrow_parse_error`](@ref) checks.

# Returns

  - If `eqn::Str_Expr`:

      + `res::ParsingResult`: Structured parsing result.

  - If `eqn::AbstractVector`:

      + `res::Vector{ParsingResult}`: Vector of structured parsing results.

# Examples

```jldoctest
julia> parse_equation("w_A + 2w_B <= 1")
ParsingResult
  vars ┼ Vector{String}: ["w_A", "w_B"]
  coef ┼ Vector{Float64}: [1.0, 2.0]
    op ┼ String: "<="
   rhs ┼ Float64: 1.0
   eqn ┴ SubString{String}: "w_A + 2.0*w_B <= 1.0"

julia> parse_equation("1//4*w_A + big\\"0.5\\"*w_B <= 1").eqn
"0.25*w_A + 0.5*w_B <= 1.0"
```

# Related

  - [`ParsingResult`](@ref)
  - [`_parse_equation`](@ref)
  - [`rethrow_parse_error`](@ref)
  - [`has_invalid_plus`](@ref)
  - [`read_literal_macro`](@ref)
  - [`_expr_depth_exceeds`](@ref)
  - [`replace_group_by_assets`](@ref)
"""
function parse_equation(eqn::AbstractString; ops1::Tuple = ("==", "<=", ">="),
                        datatype::DataType = Float64, kwargs...)::ParsingResult
    # Trust boundary: cap the untrusted string length before `Meta.parse`, so a deeply
    # nested string cannot exhaust the stack. The length bounds the achievable AST depth
    # at about half the character count, which is looser than `max_depth`, so the parsed
    # tree meets the depth cap directly, as the `Expr` form does.
    lim = EQUATION_LIMITS[]
    @argcheck(length(eqn) <= lim.max_length,
              Meta.ParseError("Equation string is too long ($(length(eqn)) > $(lim.max_length) characters)."))
    @argcheck(!occursin("++", eqn),
              Meta.ParseError("Invalid operator '++' detected in equation."))
    # 1. Identify the comparison operator
    op = findfirst(op -> occursin(op, eqn), ops1)
    @argcheck(!isnothing(op),
              Meta.ParseError("Equation must contain a valid comparison operator $(join(ops1,", ")) .\n$(eqn)"))
    opstr = ops1[op]
    parts = split(eqn, opstr)
    @argcheck(length(parts) == 2,
              Meta.ParseError("Equation must have exactly one comparison operator.\n$(eqn)"))
    lhs, rhs = strip.(parts)
    # 2. Parse both sides into Julia expressions
    lexpr = Meta.parse(lhs)
    rethrow_parse_error(lexpr, :lhs)
    rexpr = Meta.parse(rhs)
    rethrow_parse_error(rexpr, :rhs)
    # 3. Hold the parsed tree to the depth cap, before the recursive walks below run.
    @argcheck(!(_expr_depth_exceeds(lexpr, lim.max_depth) ||
                _expr_depth_exceeds(rexpr, lim.max_depth)),
              Meta.ParseError("Equation expression is too deeply nested (exceeds depth $(lim.max_depth))."))
    return _parse_equation(lexpr, opstr, rexpr, datatype)
end
"""
    read_literal_macro(expr::Expr) -> Union{BigInt, BigFloat}

Return the number of a literal that Julia parses as a macro call.

`Meta.parse` gives a macro call for `big"0.3"`, and for an integer that does not fit in 64 bits. An equation string can come from outside the program, so this function reads the text of the literal and never runs a macro.

# Algorithm

 1. Take the name of the macro and the text of the literal off `expr`. A `GlobalRef` counts as the name that it holds.
 2. Remove each `_` from the text.
 3. Read the text as a `BigInt`. When it is no integer, read it as a `BigFloat`, at the precision in force.

# Arguments

  - `expr`: The macro call, an `Expr` whose head is `:macrocall`.

# Validation

  - The macro is `@big_str`, `@int128_str` or `@uint128_str`, its one argument is a `String`, and the text is a number other than `NaN`. A `Meta.ParseError` naming `expr` is thrown otherwise.

# Returns

  - The number, a `BigInt` or a `BigFloat`. The caller converts it to the number type of the equation.

# Related

  - [`eval_numeric_functions`](@ref)
  - [`parse_equation`](@ref)
"""
function read_literal_macro(expr::Expr)::Union{BigInt, BigFloat}
    name, text = expr.args[1], expr.args[end]
    literals = (Symbol("@big_str"), Symbol("@int128_str"), Symbol("@uint128_str"))
    if isa(name, GlobalRef)
        name = name.name
    end
    # A suffix, as in `big"0.3"A`, is a fourth argument.
    if name in literals && length(expr.args) == 3 && isa(text, String)
        text = replace(text, "_" => "")
        x = something(tryparse(BigInt, text), tryparse(BigFloat, text), Some(nothing))
        if !(isnothing(x) || isnan(x))
            return x
        end
    end
    return throw(Meta.ParseError("`$(expr)` is not a number that an equation can hold. Write a number, or a `big` literal of one."))
end
"""
    has_invalid_plus(expr)

Check whether a Julia expression contains the operator `++` anywhere in its tree.

It is the `Expr` counterpart of the `++` check that the string form of [`parse_equation`](@ref) runs on the raw text.

# Algorithm

 1. Return `false` when `expr` is not a call, because only a call can carry the head this function refuses.
 2. Return `true` when the head of the call is the `++` operator.
 3. Apply this function to every argument of the call that is itself an expression, and return `true` when any of them does.

# Arguments

  - `expr`: Julia expression to check.

# Returns

  - `Bool`: `true` if the tree holds a `++` call, `false` otherwise.

# Related

  - [`parse_equation`](@ref)
  - [`_expr_depth_exceeds`](@ref)
"""
function has_invalid_plus(expr)::Bool
    if !(isa(expr, Expr) && expr.head == :call)
        return false
    end
    # A `++` call anywhere in the tree is refused, as the string form refuses the text.
    if expr.args[1] == :++
        return true
    end
    # Recurse into sub-expressions
    return any(has_invalid_plus(arg) for arg in expr.args[2:end] if isa(arg, Expr))
end
"""
    _expr_depth_exceeds(x, limit::Integer) -> Bool

Return `true` if the expression tree `x` is deeper than `limit`.

It protects the `Expr` form of [`parse_equation`](@ref) from a deeply nested tree that no
string length limit covers. The depth counts the levels of `Expr` along the deepest path, so
`:(a + b)` has depth one. The check recurses at most `limit + 1` frames deep and stops at the
first branch that passes the limit, so it cannot use up the stack that it protects.

# Algorithm

 1. Return `true` when `limit` is negative, because the walk has already gone one level past the cap.
 2. Return `false` when `x` is not an expression, because a leaf adds no depth.
 3. Apply this function to every argument of `x`, with `limit` lowered by one, and return `true` when any of them does. The scan stops at the first argument that answers `true`.

# Arguments

  - `x`: The expression tree to measure.
  - `limit`: The greatest depth the tree may have.

# Returns

  - `Bool`: `true` when the tree is deeper than `limit`, `false` otherwise.

# Related

  - [`parse_equation`](@ref)
  - [`has_invalid_plus`](@ref)
"""
function _expr_depth_exceeds(x, limit::Integer)::Bool
    if limit < 0
        return true
    end
    return isa(x, Expr) && any(_expr_depth_exceeds(a, limit - 1) for a in x.args)
end
function parse_equation(expr::Expr; ops2::Tuple = (:call, :(==), :(<=), :(>=)),
                        datatype::DataType = Float64, kwargs...)::ParsingResult
    # Trust-boundary defence for the pre-built-AST form (no string length cap applies):
    # reject an over-deep tree before the recursive walks below can exhaust the stack.
    lim = EQUATION_LIMITS[]
    @argcheck(!_expr_depth_exceeds(expr, lim.max_depth),
              Meta.ParseError("Equation expression is too deeply nested (exceeds depth $(lim.max_depth))."))
    # Recursively check for invalid "++" pattern in the expression tree
    @argcheck(!has_invalid_plus(expr),
              Meta.ParseError("Invalid operator pattern '++' detected in equation expression:\n$expr"))
    # Ensure the expression is a call to a valid comparison operator
    @argcheck(expr.head == :call,
              Meta.ParseError("Expression must be a function call (comparison operator expected):\n$expr"))
    # Count how many valid operators are present
    op_count = count(op -> expr.args[1] == op, Iterators.drop(ops2, 1))
    @argcheck(op_count == 1,
              Meta.ParseError("Expression must contain a valid comparison operator $(join(ops2[2:end], ", ")) .\n$expr"))
    opstr = string(expr.args[1])
    lhs, rhs = expr.args[2], expr.args[3]
    return _parse_equation(lhs, opstr, rhs, datatype)
end
function parse_equation(eqn::VecStr_Expr; ops1::Tuple = ("==", "<=", ">="),
                        ops2::Tuple = (:call, :(==), :(<=), :(>=)),
                        datatype::DataType = Float64)
    return parse_equation.(eqn; ops1 = ops1, ops2 = ops2, datatype = datatype)
end
"""
    prior_reference_pattern = r"\\bprior\\(([^()]*)\\)"

Matches each `prior(...)` reference in the name of a term. Its capture is the name, the group or the pair that the reference holds.

The text between the parentheses holds no other parentheses, so `prior(sqrt(A))` has no match.

# Related

  - [`prior_reference`](@ref)
  - [`prior_term_names`](@ref)
  - [`expand_prior_term`](@ref)
  - [`prior_term_value`](@ref)
"""
const prior_reference_pattern = r"\bprior\(([^()]*)\)"
"""
    prior_reference(v::AbstractString) -> Option{<:AbstractString}

Return the text between the parentheses of a name that is one `prior(...)` reference, or `nothing` for any other name.

A view is linear in its terms, so the parser gives the coefficient of `0.5*prior(A)`, of `prior(A)/2` and of `-prior(A)` apart from the name `prior(A)`. It keeps any other expression as one name, such as `sqrt(prior(A))`, `prior(A)^2` or `prior(A)*prior(B)`. Such a name is a function of prior values and not a reference, so the function returns `nothing`. [`holds_prior`](@ref) tells it from the name of an asset.

# Arguments

  - `v`: The name of a term of a [`ParsingResult`](@ref).

# Returns

  - `ref::Option{<:AbstractString}`: The name, the group or the pair that the reference names, or `nothing`.

# Related

  - [`holds_prior`](@ref)
  - [`replace_group_by_assets`](@ref)
  - [`replace_prior_views`](@ref)
  - [`replace_coprior_views`](@ref)
"""
function prior_reference(v::AbstractString)
    m = match(r"^prior\(([^()]*)\)$", v)
    return isnothing(m) ? nothing : m.captures[1]
end
"""
    holds_prior(v::AbstractString) -> Bool

Return `true` when the name of a term holds `prior(`, alone or inside a function.

# Arguments

  - `v`: The name of a term of a [`ParsingResult`](@ref).

# Returns

  - `flag::Bool`: `true` for `prior(A)`, for `sqrt(prior(A))` and for `B * prior(A)`. `false` for `A` and for `myprior(A)`.

# Related

  - [`prior_reference`](@ref)
  - [`prior_term_names`](@ref)
"""
function holds_prior(v::AbstractString)::Bool
    return occursin(r"\bprior\(", v)
end
"""
    prior_term_names(v::AbstractString) -> Vector{<:AbstractString}

Return the names that a term of a view reads.

A view drops as a whole when the universe does not hold one of its names. A function of prior values gives the name inside each of its references, and not the name of the function.

# Algorithm

 1. Return `v` alone when it holds no `prior(...)`, as [`holds_prior`](@ref) states.
 2. Return the text inside each reference of `v` in every other case, in the order of the text. Leave out the empty group `prior()`, which [`expand_prior_term`](@ref) writes and which holds no name.

# Arguments

  - `v`: The name of a term of a [`ParsingResult`](@ref).

# Returns

  - `names::Vector{<:AbstractString}`: The names, or the pairs of a covariance or correlation view.

# Related

  - [`replace_prior_views`](@ref)
  - [`report_dropped_pair_view`](@ref)
"""
function prior_term_names(v::AbstractString)
    if !holds_prior(v)
        return [v]
    end
    names = [something(m.captures[1]) for m in eachmatch(prior_reference_pattern, v)]
    return filter!(!isempty, names)
end
"""
    exact_literals(x)

Write each number of an expression in a form that `Meta.parse` reads back with no change.

An `Int`, a `Float32` and a `Float64` read back as they print, unless they are not finite. A `BigFloat` reads back as a `Float64`, and a `Float16` reads back as a call. The function writes each of them as a `big` literal, which [`read_literal_macro`](@ref) reads. A `NaN` takes that form too, and [`prior_term_form`](@ref) then refuses the term.

# Algorithm

 1. For an `Expr`, apply the function to each argument, and build the `Expr` again.
 2. For a finite `Int`, `Float32` or `Float64`, return the number.
 3. For any other real number, return the macro call of its `big` literal.
 4. Return anything else unchanged.

# Arguments

  - `x`: An expression that [`eval_numeric_functions`](@ref) returned, or one of its leaves.

# Returns

  - The expression, or the leaf.

# Related

  - [`term_name`](@ref)
  - [`read_literal_macro`](@ref)
"""
function exact_literals(x)
    return if isa(x, Expr)
        Expr(x.head, (exact_literals(a) for a in x.args)...)
    elseif isa(x, Union{Int, Float32, Float64}) && isfinite(x)
        x
    elseif isa(x, Union{AbstractFloat, Integer, Rational, AbstractIrrational})
        Expr(:macrocall, Symbol("@big_str"), nothing, string(one(BigFloat) * x))
    else
        x
    end
end
"""
    term_name(expr::Expr) -> String

Return the name of a term that the parser keeps whole, which is the text of its expression.

[`prior_term_form`](@ref) reads the text of a function of prior values a second time. The numbers of such a text take the form of [`exact_literals`](@ref), so the second reading gives the same numbers. Any other text is a reference or the name of a variable, and it prints as Julia prints it.

# Arguments

  - `expr`: The expression, such as `:(sqrt(prior(A)))`.

# Returns

  - `name::String`: The text.

# Related

  - [`collect_terms!`](@ref)
  - [`exact_literals`](@ref)
"""
function term_name(expr::Expr)::String
    name = string(expr)
    is_function = expr.args[1] !== :prior && holds_prior(name)
    return is_function ? string(exact_literals(expr)) : name
end
"""
    pair_names_pattern

Matches each pair of names `(a, b)` or `prior(a, b)` in the name of a term. Its two captures are the names, each one an asset or a group.

# Related

  - [`surviving_pair_positions`](@ref)
  - [`replace_group_by_assets`](@ref)
"""
const pair_names_pattern = r"(?:prior)?\(\s*([A-Za-z0-9_]+)\s*,\s*([A-Za-z0-9_]+)\s*\)"
"""
    surviving_pair_positions(res::ParsingResult, sets::UniverseSets, other::VecStr,
                             ledger::Option{<:AbstractVector},
                             rho_flag::Bool) -> Option{Vector{Bool}}

Find the positions that survive in every pair of groups of a covariance or correlation view.

The pairs of groups of one view match by position. In `(p, q) == prior(r, s)`, row `i` constrains the pair `(p[i], q[i])` and reads the prior value of `(r[i], s[i])`. A position is thus one statement. It goes from each pair of groups when a departed asset is at that position in any of them. A shed of each pair alone can leave lists of the same length whose positions do not match. A row then reads the reference of another row.

# Algorithm

 1. Return `nothing` when `rho_flag` is `false`, because a view over single assets holds no pair. Do the same when `other` is empty, because no asset departed.
 2. Find each pair of groups in the names of `res.vars` with [`pair_names_pattern`](@ref), also a pair inside a function of prior values. Leave out a pair of groups that hold no member. Leave out two groups of different lengths too, which [`pair_group_term`](@ref) refuses.
 3. For each pair of groups, mark the positions at which one of the two names is on `other`. Record their count in the ledger with [`record_group_shed!`](@ref). Each pair records what it lost itself.
 4. Return `nothing` when no position is marked.
 5. Return the positions that no pair marks.

# Arguments

  - `res`: Parsed view, whose names can be groups.
  - `sets`: Universe sets that hold the groups.
  - `other`: The names of the counterpart axis, from [`counterpart_axis_names`](@ref).
  - $(arg_dict[:ledger])
  - `rho_flag`: If `true`, the view is over pairs.

# Validation

  - When a position is marked, all the pairs of groups have the same number of members. Raises a `DimensionMismatch` otherwise. A view with no departed asset gets the same error from [`replace_coprior_views`](@ref) or from the verb that reads its rows.

# Returns

  - `keep::Option{Vector{Bool}}`: One flag for each position, `true` for a position that survives in every pair, or `nothing` when each position does.

# Related

  - [`replace_group_by_assets`](@ref)
  - [`shed_departed_members`](@ref)
  - [`pair_group_term`](@ref)
"""
function surviving_pair_positions(res::ParsingResult, sets::UniverseSets, other::VecStr,
                                  ledger::Option{<:AbstractVector},
                                  rho_flag::Bool)::Option{Vector{Bool}}
    if !rho_flag || isempty(other)
        return nothing
    end
    marks = Vector{Bool}[]
    for v in res.vars, n in eachmatch(pair_names_pattern, v)
        ga = get(sets.dict, something(n.captures[1]), nothing)
        gb = get(sets.dict, something(n.captures[2]), nothing)
        if isnothing(ga) || isnothing(gb) || isempty(ga) || length(ga) != length(gb)
            continue
        end
        mark = Bool[a in other || b in other for (a, b) in zip(ga, gb)]
        record_group_shed!(ledger, n.match, count(mark), count(!, mark), res.eqn)
        push!(marks, mark)
    end
    if !any(any, marks)
        return nothing
    end
    @argcheck(allequal(length, marks),
              DimensionMismatch("The view `$(res.eqn)` holds pairs of groups with different numbers of pairs."))
    return [!any(mark -> mark[i], marks) for i in eachindex(first(marks))]
end
"""
    pair_group_term(head::AbstractString, n::RegexMatch, eqn::AbstractString,
                    sets::UniverseSets, other::VecStr, ledger::Option{<:AbstractVector},
                    keep::Option{<:AbstractVector{Bool}}) -> Option{String}

Write the members of a pair of groups into one term of a correlation or covariance view.

[`replace_group_by_assets`](@ref) calls it for a pair `(a, b)`, and [`expand_prior_term`](@ref) for a reference `prior(a, b)`.

# Algorithm

 1. Look up both names of the pair in `sets.dict`. Return `nothing` when neither is a group.
 2. When one name is a group and the other is not, raise when the other is an asset. When it is a name that no axis holds, write the group as its surviving members and keep the name. [`replace_coprior_views`](@ref) then reports the name and drops the view.
 3. When both names are groups, cut the two lists to the positions of `keep` with [`shed_departed_members`](@ref), and write both lists.

# Arguments

  - `head`: The text before the pair, `""` or `"prior"`.
  - `n`: The match of the pair. Its two captures are the names.
  - `eqn`: The equation of the view, for the ledger.
  - `sets`: Universe sets that hold the groups.
  - `other`: The names of the counterpart axis, from [`counterpart_axis_names`](@ref).
  - $(arg_dict[:ledger])
  - `keep`: The answer of [`surviving_pair_positions`](@ref) for the view.

# Validation

  - A group does not pair with an asset. Such a pair raises an [`IsNothingError`](@ref).
  - The two groups have the same number of members.

# Returns

  - `term::Option{String}`: The term, such as `"([A, B], [C, D])"`, or `nothing` when the pair names no group.

# Related

  - [`replace_group_by_assets`](@ref)
  - [`replace_coprior_views`](@ref)
  - [`shed_departed_members`](@ref)
  - [`surviving_pair_positions`](@ref)
"""
function pair_group_term(head::AbstractString, n::RegexMatch, eqn::AbstractString,
                         sets::UniverseSets, other::VecStr,
                         ledger::Option{<:AbstractVector},
                         keep::Option{<:AbstractVector{Bool}})::Option{String}
    a, b = something(n.captures[1]), something(n.captures[2])
    ga, gb = get(sets.dict, a, nothing), get(sets.dict, b, nothing)
    if isnothing(ga) && isnothing(gb)
        return nothing
    end
    if isnothing(ga) || isnothing(gb)
        name, group = isnothing(ga) ? (a, b) : (b, a)
        @argcheck(name ∉ sets.dict[sets.xkey] && name ∉ other,
                  IsNothingError("A pair names two assets or two groups. Got\npair => $(head)($(a), $(b))\nasset => $(name)\ngroup => $(group)"))
        g = shed_departed_members(something(ga, gb), other, ledger, group, eqn)
        members = "[$(join(g, ", "))]"
        return isnothing(ga) ? "$(head)($(a), $(members))" : "$(head)($(members), $(b))"
    end
    @argcheck(length(ga) == length(gb), DimensionMismatch)
    ga, gb = shed_departed_members(ga, gb, keep)
    return "$(head)([$(join(ga, ", "))], [$(join(gb, ", "))])"
end
"""
    expand_prior_term(v::AbstractString, eqn::AbstractString, sets::UniverseSets,
                      other::VecStr, ledger::Option{<:AbstractVector}, rho_flag::Bool,
                      keep::Option{<:AbstractVector{Bool}}) -> Option{Vector{String}}

Write each group of a `prior(...)` term as its members.

The value of `prior(g)` is the sum of the prior values of the members of `g`. A function acts on that sum, so `sqrt(prior(g))` over the members `A` and `B` is `sqrt((prior(A) + prior(B)))`.

# Algorithm

 1. When `v` is a function of prior values, apply this function to each `prior(...)` reference in its text. Write one term as it is, and more terms as one sum between parentheses. Write a group with no member as `prior()`, whose value is zero. The parser refuses `prior()` in an equation, so no user writes it. Return the new text as one term, or `nothing` when no reference names a group.
 2. When `v` is a reference to one name, look the name up in `sets.dict`. Return `nothing` when it is no group. Shed the departed members with [`shed_departed_members`](@ref), and return one `prior(...)` for each other member.
 3. When `v` is a reference to a pair, return the one term that [`pair_group_term`](@ref) writes, or `nothing` when the pair names no group.

# Arguments

  - `v`: The name of the term, a reference or a function of references.
  - `eqn`: The equation of the view, for the ledger.
  - `sets`: Universe sets that hold the groups.
  - `other`: The names of the counterpart axis, from [`counterpart_axis_names`](@ref).
  - $(arg_dict[:ledger])
  - `rho_flag`: If `true`, the view is over pairs, and each reference is a pair.
  - `keep`: The answer of [`surviving_pair_positions`](@ref) for the view, or `nothing` for a view over single assets.

# Validation

  - A reference to a pair is only for a view over pairs. It raises an `ArgumentError` when `rho_flag` is `false`.
  - A reference in a view over pairs has the form `prior(a, b)`. Any other form raises an `ArgumentError`.

# Returns

  - `terms::Option{Vector{String}}`: The terms that replace `v`, or `nothing` when `v` stays.

# Related

  - [`replace_group_by_assets`](@ref)
  - [`prior_reference_pattern`](@ref)
  - [`prior_term_value`](@ref)
"""
function expand_prior_term(v::AbstractString, eqn::AbstractString, sets::UniverseSets,
                           other::VecStr, ledger::Option{<:AbstractVector}, rho_flag::Bool,
                           keep::Option{<:AbstractVector{Bool}})::Option{Vector{String}}
    name = prior_reference(v)
    if isnothing(name)
        text = replace(v,
                       prior_reference_pattern =>
                           ref -> begin
                               terms = expand_prior_term(ref, eqn, sets, other, ledger,
                                                         rho_flag, keep)
                               if isnothing(terms)
                                   ref
                               elseif isempty(terms)
                                   "prior()"
                               elseif isone(length(terms))
                                   only(terms)
                               else
                                   "($(join(terms, " + ")))"
                               end
                           end)
        return text == v ? nothing : [text]
    end
    n = match(r"^\s*([A-Za-z0-9_]+)\s*,\s*([A-Za-z0-9_]+)\s*$", name)
    if isnothing(n) && !rho_flag
        members = get(sets.dict, name, nothing)
        if isnothing(members)
            return nothing
        end
        members = shed_departed_members(members, other, ledger, name, eqn)
        return ["prior($a)" for a in members]
    end
    @argcheck(rho_flag,
              ArgumentError("The pattern 'prior(a, b)' can only be used for rho_views (rho_flag is true) in entropy pooling (ep_flag is true). Got\nv => $(v)\nrho_flag => $(rho_flag)."))
    @argcheck(!isnothing(n),
              ArgumentError("Correlation views prior can only be of the form 'prior(a, b)'. Got\nv => $v"))
    term = pair_group_term("prior", n, eqn, sets, other, ledger, keep)
    return isnothing(term) ? nothing : [term]
end
"""
    replace_group_by_assets(res::PR_VecPR, sets::UniverseSets, bl_flag::Bool = false,
                            ep_flag::Bool = false, rho_flag::Bool = false;
                            ledger::Option{<:AbstractVector} = nothing)

Expand group or special variable references in a [`ParsingResult`](@ref) to their corresponding asset names.

A variable name of `res` can be a group name, a `prior(...)` expression or a correlation view such as `(A, B)`. The function replaces each of them with the asset names that the [`UniverseSets`](@ref) holds. It gives the Black-Litterman mean expansion, the `prior(...)` views of entropy pooling and the correlation views. A vector of results gives a vector, one result per element.

# Mathematical definition

```math
\\begin{align}
c\\, g &\\to \\sum_{j=1}^{k} c\\, m_j\\,, \\\\
c\\, g &\\to \\sum_{j=1}^{k} \\frac{c}{k}\\, m_j\\,.
\\end{align}
```

Where:

  - ``g``: A group name written in the equation.
  - ``m_j``: The ``j``-th member of the group ``g``.
  - ``k``: The number of members of the group ``g``.
  - ``c``: The coefficient the group name carries.

The two lines are different operations. The first repeats the coefficient on every member, so the expanded row constrains the sum over the group. The second divides the coefficient by the member count, so the expanded row constrains the mean over the group. A group of one member is the only case in which the two agree.

# Algorithm

 1. Copy `res.vars` and `res.coef` into `variables_new` and `coeffs_new`, and open the empty accumulators `variables_tmp`, `coeffs_tmp` and `idx_rm`.
 2. For each variable name of `res.vars`, test whether it holds `prior(...)`, with [`holds_prior`](@ref), and match a name that does not against the correlation pattern `(a, b)`. A name that holds the correlation pattern and something else raises. The result selects one of steps 3 to 5.
 3. A name matching neither pattern, with `rho_flag` false, is a plain name. Look it up in `sets.dict`, and leave it where it stands when the dictionary does not hold it, because a name that is not a group is already the name of one column. A group name sheds its departed members with [`shed_departed_members`](@ref), then expands to what survived, each member carrying the coefficient the mathematics above gives over the surviving count, and the index of the group joins `idx_rm`. A group that shed every member keeps its first member, so the row names a departed asset, and [`get_linear_constraints`](@ref) drops that row in silence. A group that holds no member expands to nothing, and its index joins `idx_rm` all the same.
 4. A name matching the correlation pattern expands to one entry naming the two member lists, and that entry carries the coefficient of the view unchanged. A correlation view is one row over a pair of universes, so no coefficient is spread over members. [`pair_group_term`](@ref) writes the entry. Every pair of groups of the view sheds the positions that departed in any of them. Each row thus still reads its own reference. [`surviving_pair_positions`](@ref) states the rule.
 5. A name that holds `prior(...)` expands through [`expand_prior_term`](@ref), and each term that it gives carries the coefficient of the name. A reference sheds and expands as steps 3 and 4 do, and wraps each member, or the two member lists, in `prior(...)`. A function of references stays one entry, and each group inside it becomes the sum of its members.
 6. Return `res` unchanged when nothing was struck, so an equation written in asset names costs no allocation.
 7. Delete the entries at `idx_rm` from `variables_new` and `coeffs_new`, append the two accumulators to them, and render the expanded equation string.
 8. Return the [`ParsingResult`](@ref) built from the new names and coefficients, together with the operator and the right-hand side of `res`, which the expansion leaves untouched.

# Arguments

  - `res`: A [`ParsingResult`](@ref) object containing variables and coefficients to be expanded.
  - `sets`: A [`UniverseSets`](@ref) object specifying the asset universe and groupings.
  - `bl_flag`: Selects which of the two expansions above runs. `false` takes the first, which constrains the sum over the group. `true` takes the second, the Black-Litterman-style expansion, which constrains the mean.
  - `ep_flag`: If `true`, the function expands `prior(...)` expressions, for entropy pooling.
  - `rho_flag`: If `true`, the function expands correlation views `(A, B)`, for entropy pooling.
  - $(arg_dict[:ledger]) A shed group is recorded into it through [`record_group_shed!`](@ref).

# Validation

The three flags are not independent, and five guards hold the grammar they describe.

  - `bl_flag` can only be `true` if both `ep_flag` and `rho_flag` are `false`.
  - `rho_flag` can only be `true` if `ep_flag` is also `true`.
  - The pattern `(a, b)` can only be used when `ep_flag` and `rho_flag` are both `true`.
  - The pattern `prior(a)` can only be used when `ep_flag` is `true`.
  - The pattern `prior(a, b)` can only be used when `rho_flag` is `true`.

The last two patterns can be inside a function, such as `sqrt(prior(a))`. The function expands the groups of such a term and does not read the function. [`prior_term_form`](@ref) refuses a term that also holds a name of the posterior, and [`prior_term_value`](@ref) calculates the value of every other one.

Two further guards hold the shape of a correlation view.

  - A correlation view is written `(a, b)`, and a correlation view prior is written `prior(a, b)`. The whole term has that form, so a function of a pair, such as `abs((a, b))` or `max(a, b)`, raises an `ArgumentError`.
  - Both sides of a correlation view name a group that `sets.dict` holds, and the two groups have the same number of members. A view whose two sides are both absent from `sets.dict` is skipped instead of raised on. A group beside a name that the universe does not hold is no error here. [`replace_coprior_views`](@ref) reports that name and drops the view.

# Returns

  - `res::ParsingResult`: A new [`ParsingResult`](@ref) with all group and special variable references expanded to asset names.

# Examples

```jldoctest
julia> sets = UniverseSets(; xkey = "nx",
                           dict = Dict("nx" => ["A", "B", "C"], "group1" => ["A", "B"]));

julia> res = parse_equation("group1 + 2C == 1")
ParsingResult
  vars ┼ Vector{String}: ["group1", "C"]
  coef ┼ Vector{Float64}: [1.0, 2.0]
    op ┼ String: "=="
   rhs ┼ Float64: 1.0
   eqn ┴ SubString{String}: "group1 + 2.0*C == 1.0"

julia> replace_group_by_assets(res, sets)
ParsingResult
  vars ┼ Vector{String}: ["C", "A", "B"]
  coef ┼ Vector{Float64}: [2.0, 1.0, 1.0]
    op ┼ String: "=="
   rhs ┼ Float64: 1.0
   eqn ┴ String: "2.0*C + A + B == 1.0"
```

# Related

  - [`UniverseSets`](@ref)
  - [`ParsingResult`](@ref)
  - [`parse_equation`](@ref)
  - [`get_linear_constraints`](@ref)
  - [`linear_constraints`](@ref)
  - [`holds_prior`](@ref)
  - [`expand_prior_term`](@ref)
  - [`pair_group_term`](@ref)
  - [`shed_departed_members`](@ref)
  - [`surviving_pair_positions`](@ref)
  - [`record_group_shed!`](@ref)
"""
function replace_group_by_assets(res::ParsingResult, sets::UniverseSets,
                                 bl_flag::Bool = false, ep_flag::Bool = false,
                                 rho_flag::Bool = false;
                                 ledger::Option{<:AbstractVector} = nothing)::ParsingResult
    @argcheck(!(bl_flag && (rho_flag || ep_flag)),
              ArgumentError("bl_flag can only be true if ep_flag and rho_flag are false. Got\nbl_flag => $(bl_flag)\nep_flag => $(ep_flag)\nrho_flag => $(rho_flag)."))
    @argcheck(!(rho_flag && !ep_flag),
              ArgumentError("rho_flag can only be true if ep_flag is also true. Got\nrho_flag => $rho_flag\nep_flag => $ep_flag"))
    # A group is a description the data resolves, so it sheds the members that left the
    # Investable Mask *before* the coefficient is spread: the mean then divides by the
    # surviving count, and the row still computes what its right-hand side asserts. A name
    # written out in the equation is the caller pointing at one asset, and that one takes
    # its row with it later, in `get_linear_constraints`. See ADR 0125.
    other = counterpart_axis_names(sets, sets.xkey)
    keep = surviving_pair_positions(res, sets, other, ledger, rho_flag)
    variables, coeffs = res.vars, res.coef
    variables_new, coeffs_new = copy(variables), copy(coeffs)
    variables_tmp = Vector{eltype(variables)}(undef, 0)
    coeffs_tmp = Vector{eltype(coeffs)}(undef, 0)
    idx_rm = Vector{Int}(undef, 0)
    for (i, (v, c)) in enumerate(zip(variables, coeffs))
        if !holds_prior(v)
            n = match(pair_names_pattern, v)
            if isnothing(n) && !rho_flag
                asset = get(sets.dict, v, nothing)
                if isnothing(asset)
                    continue
                end
                asset = shed_departed_members(asset, other, ledger, v, res.eqn)
                push!(idx_rm, i)
                c = !bl_flag ? coeffs[i] : coeffs[i] / length(asset)
                append!(variables_tmp, asset)
                append!(coeffs_tmp, Iterators.repeated(c, length(asset)))
            else
                @argcheck(ep_flag && rho_flag,
                          ArgumentError("The pattern '(a, b)' can only be used for rho_views (rho_flag is true) in entropy pooling (ep_flag is true). Got\nep_flag => $(ep_flag)\nrho_flag => $(rho_flag)."))
                # The pair is the whole term: `abs((a, b))` and `max(a, b)` hold one too (#3016).
                @argcheck(!isnothing(n) && n.match == v,
                          ArgumentError("Correlation views can only be of the form '(a, b)'. Got\nv => $v"))
                term = pair_group_term("", n, res.eqn, sets, other, ledger, keep)
                if isnothing(term)
                    continue
                end
                push!(idx_rm, i)
                push!(variables_tmp, term)
                push!(coeffs_tmp, coeffs[i])
            end
        else
            @argcheck(ep_flag,
                      ArgumentError("The pattern 'prior(a)' can only be used in entropy pooling (ep_flag is true). Got\nep_flag => $(ep_flag)."))
            terms = expand_prior_term(v, res.eqn, sets, other, ledger, rho_flag, keep)
            if isnothing(terms)
                continue
            end
            push!(idx_rm, i)
            append!(variables_tmp, terms)
            append!(coeffs_tmp, Iterators.repeated(c, length(terms)))
        end
    end
    # `idx_rm`, not `variables_tmp`: a group that holds no member expands to nothing
    # and leaves the second accumulator empty, and returning `res` there would put the
    # group name back into a row that no longer names anything.
    if isempty(idx_rm)
        return res
    end
    deleteat!(variables_new, idx_rm)
    deleteat!(coeffs_new, idx_rm)
    append!(variables_new, variables_tmp)
    append!(coeffs_new, coeffs_tmp)
    # Render through the same `format_term` the unexpanded string uses, so one constraint
    # prints one way whether or not a group expanded.
    eqn = replace(join(format_term.(coeffs_new, variables_new), " + "), "+ -" => "-",
                  "  " => " ")
    return ParsingResult(variables_new, coeffs_new, res.op, res.rhs,
                         "$(eqn) $(res.op) $(res.rhs)")
end
function replace_group_by_assets(res::VecPR, sets::UniverseSets, args...; kwargs...)
    return [replace_group_by_assets(resi, sets, args...; kwargs...) for resi in res]
end
"""
    universe_axis(sets::UniverseSets, key::AbstractString) -> String

Return the name of the axis of the universe under `key`, read from the key itself.

A key that starts with `tfkey` or `cfkey` gives `"factor"`, and any other key gives `"asset"`. [`unknown_variable_msg`](@ref) and [`empty_row_msg`](@ref) read it to name the axis that the user wrote in.

Both callers resolve names against `sets.dict[key]` alone, so the axis of that universe is the axis where a lookup failed, and the key is the right source. [`get_black_litterman_views`](@ref) takes the key from the estimator that owns the views, and [`get_linear_constraints`](@ref) takes it from the constraint space. [`FactorSpace`](@ref) resolves at the factor axis that [`factor_axis_key`](@ref) reads from the loadings, `sets.tfkey` for the time-series family and `sets.cfkey` for the cross-sectional family. The re-basis is the wrong source. A wrapped estimator with its own `key` replaces the key of the space, so a re-based row can resolve against a universe that the loadings do not use, and the message must name the universe that the lookup searched.

The test is on the prefix and not on equality, so a factor group key such as `"nf_sector"` or `"ncf_sector"` also gives the factor axis. [`UniverseSets`](@ref) refuses a key prefix that starts with another, so the answer is unique.

# Algorithm

 1. Return `"factor"` when `key` starts with `sets.tfkey` or with `sets.cfkey`.
 2. Return `"asset"` in every other case.

# Arguments

  - `sets`: The [`UniverseSets`](@ref) whose `tfkey` and `cfkey` name the two factor axes.
  - `key`: The key the names were resolved against.

# Returns

  - `axis::String`: `"factor"` or `"asset"`, the word a diagnostic message uses to name the axis.

# Related

  - [`get_linear_constraints`](@ref)
  - [`get_black_litterman_views`](@ref)
  - [`UniverseSets`](@ref)
  - [`factor_axis_key`](@ref)
"""
function universe_axis(sets::UniverseSets, key::AbstractString)::String
    return startswith(key, sets.tfkey) || startswith(key, sets.cfkey) ? "factor" : "asset"
end
"""
    constraint_row_universe(rr::Option{<:AbstractLoadingsRegressionResult}, sets::UniverseSets,
                            key::Option{<:AbstractString}) -> Tuple
    constraint_row_universe(rr::ConstraintBasis, sets::UniverseSets,
                            key::Option{<:AbstractString}) -> Tuple

Return the universe that the names of a constraint row resolve against.

# Algorithm

The method that Julia selects is the algorithm, and the re-basis selects it.

 1. When `rr` is `nothing` or a regression result, read the universe from `sets.dict` under `key`, or under `sets.xkey` when `key` is `nothing`. Name its axis with [`universe_axis`](@ref), and read its counterpart axis with [`counterpart_axis_names`](@ref).
 2. When `rr` is a [`ConstraintBasis`](@ref), return the names that it holds, with no counterpart axis. The method reads neither `sets` nor `key`.

# Arguments

  - `rr`: Loadings or basis to re-base through, or `nothing` for an ordinary asset-space row.
  - `sets`: The declared universe.
  - `key`: The key of `sets.dict`, or `nothing`.

# Returns

  - `(key, nx, axis, other)`: The key that a message quotes, the names, the word for one name, and the names of the counterpart axis.

# Related

  - [`get_linear_constraints`](@ref)
  - [`universe_axis`](@ref)
  - [`counterpart_axis_names`](@ref)
  - [`ConstraintBasis`](@ref)
"""
function constraint_row_universe(::Option{<:AbstractLoadingsRegressionResult},
                                 sets::UniverseSets, key::Option{<:AbstractString})
    k = something(key, sets.xkey)
    return k, sets.dict[k], universe_axis(sets, k), counterpart_axis_names(sets, k)
end
function constraint_row_universe(rr::ConstraintBasis, ::UniverseSets,
                                 ::Option{<:AbstractString})
    return rr.key, rr.nx, rr.axis, String[]
end
"""
    constraint_row_length(rr, nx::VecStr) -> Int

Return the length of an assembled constraint row.

Without a re-basis, the length is the size of the universe that the names resolve against. With a re-basis, it is the number of assets that the loadings project onto, because the assembly of the row applies the projection and gives an ordinary asset-space row.

# Algorithm

The method that Julia selects is the algorithm, and the re-basis selects it.

 1. When `rr` is `nothing`, return the length of `nx`, the universe the names resolve against.
 2. When `rr` is a [`RowBasis`](@ref), return the number of rows of `rr.M`, which is the number of assets the basis projects onto.

# Arguments

  - `rr`: Loadings to re-base through, or `nothing` for an ordinary asset-space row.
  - `nx`: The universe the names resolve against.

# Returns

  - `N::Int`: The number of entries one assembled row has.

# Related

  - [`get_linear_constraints`](@ref)
  - [`constraint_row_term`](@ref)
"""
function constraint_row_length(::Nothing, nx::VecStr)::Int
    return length(nx)
end
function constraint_row_length(rr::RowBasis, ::VecStr)::Int
    return size(rr.M, 1)
end
"""
    constraint_row_term(::Nothing, Ai, c)
    constraint_row_term(rr::RowBasis, Ai, c)

Return the contribution of one matched variable to a constraint row.

Without a re-basis, the contribution is the indicator `Ai` times the coefficient `c`. With a re-basis, it is the sum of the columns of the loadings that `Ai` selects, times `c`. The function sums the columns and does not take only the first match, so a duplicated name in a factor universe contributes every column with that name, as a duplicated asset name does on the asset path.

The function reads `rr.M` and never `rr.L`. The columns of `M` are the named original factors, and a constraint must use names that a user can write in an equation. Risk decomposition reads `L` instead.

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{a}^\\intercal \\boldsymbol{w}_f &= \\boldsymbol{a}^\\intercal \\mathbf{M}^\\intercal \\boldsymbol{w}_a = (\\mathbf{M} \\boldsymbol{a})^\\intercal \\boldsymbol{w}_a\\,.
\\end{align}
```

Where:

  - ``\\boldsymbol{a}``: A constraint row written in factor names.
  - ``\\boldsymbol{w}_f``: The factor weights that row is written against.
  - ``\\boldsymbol{w}_a``: The asset weights the optimiser holds.
  - ``\\mathbf{M}``: The factor loadings, one column per named factor and one row per asset.

The identity lets a row written in factor names bind the asset weights with no change of variables. The re-based row is an ordinary asset-space row over ``\\boldsymbol{w}_a``.

# Algorithm

The method that Julia selects is the algorithm, and the re-basis selects it.

 1. When `rr` is `nothing`, return `Ai` times `c`, one entry per name of the universe.
 2. When `rr` is a [`RowBasis`](@ref), sum the columns of `rr.M` that `Ai` selects, multiply the sum by `c`, and return it. The value has one entry per asset, whatever names the row uses.

# Arguments

  - `rr`: Loadings to re-base through, or `nothing` for an ordinary asset-space row.
  - `Ai`: The indicator of the matched name over the universe the names resolve against.
  - `c`: The coefficient the matched name carries.

# Returns

  - The contribution of this term to the row, of the length [`constraint_row_length`](@ref) gives.

# Related

  - [`get_linear_constraints`](@ref)
  - [`ExposureConstraintEstimator`](@ref)
  - [`constraint_row_length`](@ref)
"""
function constraint_row_term(::Nothing, Ai, c)
    return Ai * c
end
function constraint_row_term(rr::RowBasis, Ai, c)
    return vec(sum(view(rr.M, :, Ai); dims = 2)) * c
end
"""
    add_constraint_row_term!(At::VecNum, Sa::VecNum, nt::VecInt, term::VecNum) -> Nothing

Add one term to a constraint row, with the two values that show whether an entry is round-off.

[`zero_round_off_sum`](@ref) reads the two values after the last term, and sets an entry whose terms cancel to zero. A row holds many zeros in each term, so the function skips them.

# Arguments

  - `At`: The row, the sum of the terms.
  - `Sa`: The sum of the absolute values of the terms of each entry.
  - `nt`: The number of nonzero terms of each entry.
  - `term`: The term, one entry for each entry of the row.

# Returns

  - `nothing`: The function changes `At`, `Sa` and `nt` in place.

# Related

  - [`constraint_row_term`](@ref)
  - [`zero_round_off_sum`](@ref)
  - [`get_linear_constraints`](@ref)
  - [`get_black_litterman_views`](@ref)
"""
function add_constraint_row_term!(At::VecNum, Sa::VecNum, nt::VecInt, term::VecNum)::Nothing
    for (i, x) in pairs(term)
        if !iszero(x)
            At[i] += x
            Sa[i] += abs(x)
            nt[i] += 1
        end
    end
    return nothing
end
"""
    report_unresolved_names(names::VecStr, row::AbstractString, universe::Tuple,
                            strict::Bool, ledger::Option{<:AbstractVector}) -> Nothing

Report the names that drop one row of a constraint or of a view.

A name on the counterpart axis goes in silence. It was correct over the universe that the caller had, and the data moved it. A name on neither axis is a typo. The row is the unit that goes. The function thus reports a typo that the row holds two times once, and it records the row once.

The function records the row for a departed name also when the row holds a typo. The order of the names thus does not change the ledger.

# Algorithm

 1. Take the names that `universe` does not hold, once each, in the order of `names`.
 2. Report each one that is not on the counterpart axis through [`strict_diagnostic`](@ref).
 3. When one is on that axis, record `row` in the Departure Ledger with [`record_non_investable_drop!`](@ref).

# Arguments

  - `names`: The names of the row.
  - `row`: A noun phrase that names the row, for the ledger.
  - `universe`: The key, the names, the word for one name and the counterpart axis, as [`constraint_row_universe`](@ref) returns them.
  - `strict`: If `true`, raise an error for a name on neither axis. If `false`, warn.
  - $(arg_dict[:ledger])

# Validation

  - Under `strict = true`, a name on neither axis raises an `ArgumentError`.

# Returns

  - `nothing`.

# Related

  - [`get_linear_constraints`](@ref)
  - [`get_black_litterman_views`](@ref)
  - [`report_dropped_pair_view`](@ref)
  - [`unknown_variable_msg`](@ref)
"""
function report_unresolved_names(names::VecStr, row::AbstractString, universe::Tuple,
                                 strict::Bool, ledger::Option{<:AbstractVector})::Nothing
    k, nx, axis, other = universe
    lost = filter!(!in(nx), unique(names))
    for v in lost
        if v ∉ other
            strict_diagnostic(unknown_variable_msg(v, nx, k; axis = axis), strict;
                              id = @log_id(v, k), consequence = "row dropped")
        end
    end
    if any(in(other), lost)
        record_non_investable_drop!(ledger, row)
    end
    return nothing
end
"""
    get_linear_constraints(lcs::PR_VecPR, sets::UniverseSets,
                           key::Option{<:AbstractString} = nothing;
                           datatype::DataType = Float64, strict::Bool = false,
                           rr::Option{<:RowBasis} = nothing,
                           ledger::Option{<:AbstractVector} = nothing)

Convert parsed linear constraint equations into a `LinearConstraint` object.

The function resolves the variable names of one or more [`ParsingResult`](@ref)s, as [`parse_equation`](@ref) returns them, against the universe of the [`UniverseSets`](@ref). It assembles the coefficient matrices and the right-hand sides, and returns a [`LinearConstraint`](@ref) that holds the equality rows and the inequality rows.

A row takes one of two shapes. Without `rr`, it runs over the universe that the names resolve against. With `rr`, it runs over the assets, because the loadings re-base each term during the assembly and the result is an ordinary asset-space row.

The function drops whole rows and never single terms. A row is one statement over several names with one right-hand side, so a name that the function cannot resolve drops the whole row. `a + c == 0.05` without `c` fits `a == 0.05`, which is a different and stronger statement than the caller wrote. The cause of the failure decides only whether the function reports the drop. The function drops a row that names the counterpart axis in silence, whatever `strict` is. [`counterpart_axis_names`](@ref) reads that axis, which in practice is the Non-Investable Axis that the entry of a fit wrote. The name was correct over the universe that the caller had, and the data moved it, so the entry of the fit reports the departure once. A name on neither axis is a typo, and the function reports it.

# Algorithm

 1. Read the key `k`, the universe `nx`, the name of its axis and its counterpart axis with [`constraint_row_universe`](@ref).
 2. Take `N`, the row length, from [`constraint_row_length`](@ref), and allocate the working row `At` of that length, with `Sa` and `nt` beside it. `Sa` holds the sum of the absolute values of the terms of each entry, and `nt` holds their count.
 3. Zero the three for each parsing result, and start that result not dropped.
 4. Build the indicator of each variable name of the result over `nx`. A name that matches no entry marks the row dropped, and ends the reading of the row.
 5. Add the contribution that [`constraint_row_term`](@ref) gives for the name and its coefficient to `At`. With `rr` the contribution is already projected, so `At` has one entry per asset. [`add_constraint_row_term!`](@ref) adds it, and updates `Sa` and `nt`.
 6. When the row was marked dropped, report its names with [`report_unresolved_names`](@ref), and move to the next result. Otherwise, set each entry of `At` that is round-off of its terms to zero, with [`zero_round_off_sum`](@ref).
 7. Report the row through [`strict_diagnostic`](@ref) and drop it when `At` is still zero. Every name resolved before this step, so the message says that the row sums to zero, because of the loadings under `rr` or because its coefficients cancel, or that the row holds constants alone, because it has no variable. A view of `prior(...)` references alone is such a row after [`replace_prior_views`](@ref). It never says that a name has a typo.
 8. Read the sign and the inequality flag of the operator from [`comparison_sign_ineq_flag`](@ref), and scale the row and its right-hand side by the sign. That negates a `>=` row, so both senses of an inequality are written in the `<=` sense, which is the convention [`LinearConstraint`](@ref) states.
 9. Append the row to the inequality accumulator when the flag is `true`, and to the equality accumulator when it is `false`.
10. Reshape each accumulator that holds a row into a matrix of `N` columns, and build the [`PartialLinearConstraint`](@ref) of that half.
11. Return the [`LinearConstraint`](@ref) holding the halves that were built, or `nothing` when neither half holds a row.

# Arguments

  - `lcs`: A single [`ParsingResult`](@ref) or a vector of such objects, representing parsed constraint equations.
  - `sets`: A [`UniverseSets`](@ref) object specifying the universes and groupings.
  - `key`: Key naming the universe the variables resolve against. Defaults to `sets.xkey`; a re-based constraint passes the factor axis key that [`factor_axis_key`](@ref) reads off the loadings.
  - `datatype`: Numeric type for coefficients and right-hand side.
  - `strict`: If `true`, a variable name that the universe does not hold throws. If `false`, it warns.
  - `rr`: Loadings or a [`ConstraintBasis`](@ref) to re-base through, or `nothing` for an ordinary asset-space constraint. Callers do not pass it directly, and [`ExposureConstraintEstimator`](@ref) passes it.
  - $(arg_dict[:ledger]) A row dropped for a name on the counterpart axis is recorded into it through [`report_unresolved_names`](@ref).

# Validation

  - `lcs` is non-empty, when it is a vector.
  - A variable name that matches no entry of the universe and none of the counterpart axis raises when `strict` is `true`, and issues a warning otherwise. The row is dropped either way.
  - A variable name on the counterpart axis drops its row in silence, under both settings of `strict`.
  - A row whose terms all fall away raises an [`IsZeroError`](@ref) when `strict` is `true`, and issues a warning otherwise. The row is dropped either way.
  - Each `op` is one of `"=="`, `"<="` or `">="`, which [`comparison_sign_ineq_flag`](@ref) enforces.

# Returns

  - `lcs::LinearConstraint`: An object containing the assembled equality and inequality constraints, or `nothing` if no constraints are present.

# Related

  - [`ParsingResult`](@ref)
  - [`LinearConstraint`](@ref)
  - [`parse_equation`](@ref)
  - [`replace_group_by_assets`](@ref)
  - [`constraint_row_term`](@ref)
  - [`add_constraint_row_term!`](@ref)
  - [`constraint_row_length`](@ref)
  - [`constraint_row_universe`](@ref)
  - [`report_unresolved_names`](@ref)
  - [`zero_round_off_sum`](@ref)
  - [`comparison_sign_ineq_flag`](@ref)
  - [`counterpart_axis_names`](@ref)
  - [`shed_departed_members`](@ref)
"""
function get_linear_constraints(lcs::PR_VecPR, sets::UniverseSets,
                                key::Option{<:AbstractString} = nothing;
                                datatype::DataType = Float64, strict::Bool = false,
                                rr::Option{<:RowBasis} = nothing,
                                ledger::Option{<:AbstractVector} = nothing)
    if isa(lcs, AbstractVector)
        @argcheck(!isempty(lcs), IsEmptyError)
    end
    A_ineq = Vector{datatype}(undef, 0)
    B_ineq = Vector{datatype}(undef, 0)
    A_eq = Vector{datatype}(undef, 0)
    B_eq = Vector{datatype}(undef, 0)
    universe = constraint_row_universe(rr, sets, key)
    k, nx, axis = universe
    N = constraint_row_length(rr, nx)
    At = Vector{datatype}(undef, N)
    Sa = similar(At)
    nt = Vector{Int}(undef, N)
    for lc in lcs
        fill!(At, zero(eltype(At)))
        fill!(Sa, zero(eltype(Sa)))
        fill!(nt, 0)
        dropped = false
        for (v, c) in zip(lc.vars, lc.coef)
            Ai = (nx .== v)
            if !any(isone, Ai)
                # A view is a **row**: `a + c == 0.05` fitted without `c` asserts
                # `a == 0.05`, which is a different and stronger claim than the caller
                # wrote. So the row goes whole, whatever the name's failure was. See ADR 0125.
                dropped = true
                break
            end
            add_constraint_row_term!(At, Sa, nt, constraint_row_term(rr, Ai, c))
        end
        if dropped
            report_unresolved_names(lc.vars, "the row `$(lc.eqn)`", universe, strict,
                                    ledger)
            continue
        end
        # Terms that cancel after a group became its assets leave their rounding (#2997).
        At .= zero_round_off_sum.(At, Sa, nt)
        if !any(!iszero, At)
            # Every name of the row resolved — one that did not took the row with it above —
            # so what is left here is a row that resolved and still summed to zero: the
            # loadings annihilated it, its own coefficients cancelled, or it holds constants
            # alone. Reporting a typo for one of them would send a user hunting for one that
            # is not there.
            msg = if !isnothing(rr)
                empty_projected_row_msg(lc.eqn, nx, k, N; axis = axis)
            else
                empty_row_msg(lc.eqn, nx, k; axis = axis, constant = isempty(lc.vars))
            end
            strict_diagnostic(msg, strict; id = @log_id(lc.eqn, k), exception = IsZeroError,
                              consequence = "row dropped")
            continue
        end
        d, flag = comparison_sign_ineq_flag(lc.op)
        A = At .* d
        B = lc.rhs * d
        if flag
            append!(A_ineq, A)
            append!(B_ineq, B)
        else
            append!(A_eq, A)
            append!(B_eq, B)
        end
    end
    ineq_flag = !isempty(A_ineq)
    eq_flag = !isempty(A_eq)
    ineq = nothing
    eq = nothing
    if ineq_flag
        A_ineq = transpose(reshape(A_ineq, N, :))
        ineq = PartialLinearConstraint(; A = A_ineq, B = B_ineq)
    end
    if eq_flag
        A_eq = transpose(reshape(A_eq, N, :))
        eq = PartialLinearConstraint(; A = A_eq, B = B_eq)
    end
    return if ineq_flag || eq_flag
        LinearConstraint(; ineq = ineq, eq = eq)
    else
        nothing
    end
end
"""
$(DocStringExtensions.TYPEDEF)

Holds the linear constraint equations to parse, and the universe key their names resolve against.

[`linear_constraints`](@ref) parses `val` and assembles the coefficient matrices of a [`LinearConstraint`](@ref) from it.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    LinearConstraintEstimator(;
        val::EqnType,
        key::Option{<:AbstractString} = nothing
    ) -> LinearConstraintEstimator

Keywords correspond to the struct's fields.

## Validation

  - `!isempty(val)`, when `val` is a string or a vector.
  - `!isempty(key)`, when `key` is not `nothing`.

# Examples

```jldoctest
julia> lce = LinearConstraintEstimator(; val = ["w_A + w_B == 1", "w_A >= 0.1"]);

julia> sets = UniverseSets(; xkey = "nx", dict = Dict("nx" => ["w_A", "w_B"]));

julia> linear_constraints(lce, sets)
LinearConstraint
  ineq ┼ PartialLinearConstraint
       │   A ┼ 1×2 LinearAlgebra.Transpose{Float64, Matrix{Float64}}
       │   B ┴ Vector{Float64}: [-0.1]
    eq ┼ PartialLinearConstraint
       │   A ┼ 1×2 LinearAlgebra.Transpose{Float64, Matrix{Float64}}
       │   B ┴ Vector{Float64}: [1.0]
```

# Related

  - [`LinearConstraint`](@ref)
  - [`PartialLinearConstraint`](@ref)
  - [`parse_equation`](@ref)
  - [`linear_constraints`](@ref)

# References

  - $(ref_dict[:markowitz1955]) Section 0.1, Equations 1 and 2.
  - $(ref_dict[:cajas2025]) Section 9.1, Equations 9.2 to 9.5. It adds the rows written over groups of assets and the relative rows between two assets or groups.
"""
@concrete struct LinearConstraintEstimator <: AbstractConstraintEstimator
    """
    $(field_dict[:lce_val])
    """
    val
    """
    $(field_dict[:ekey])
    """
    key
    function LinearConstraintEstimator(val::EqnType,
                                       key::Option{<:AbstractString} = nothing)::LinearConstraintEstimator
        if isa(val, Str_Vec)
            @argcheck(!isempty(val), IsEmptyError("val cannot be empty"))
        end
        if !isnothing(key)
            @argcheck(!isempty(key), IsEmptyError("key cannot be empty"))
        end
        return new{typeof(val), typeof(key)}(val, key)
    end
end
function LinearConstraintEstimator(; val::EqnType,
                                   key::Option{<:AbstractString} = nothing)::LinearConstraintEstimator
    return LinearConstraintEstimator(val, key)
end
"""
    const LcE_Lc = Union{LinearConstraintEstimator, LinearConstraint}

An unparsed [`LinearConstraintEstimator`](@ref), or an assembled [`LinearConstraint`](@ref). The group exists because a constraint slot accepts both. [`linear_constraints`](@ref) parses the first and returns the second unchanged, so a caller can give equations or a block that it built earlier.

# Related

  - [`LinearConstraintEstimator`](@ref)
  - [`LinearConstraint`](@ref)
  - [`linear_constraints`](@ref)
"""
const LcE_Lc = Union{LinearConstraintEstimator, LinearConstraint}
"""
    const VecLcE_Lc = AbstractVector{<:LcE_Lc}

Every abstract vector whose elements are [`LcE_Lc`](@ref)s. The group exists so that one slot may hold a mixed list of equations still to parse and constraints already assembled.

# Related

  - [`LcE_Lc`](@ref)
  - [`LcE_Lc_VecLcE_Lc`](@ref)
  - [`linear_constraints`](@ref)
"""
const VecLcE_Lc = AbstractVector{<:LcE_Lc}
"""
    const VecLcE = AbstractVector{<:LinearConstraintEstimator}

Every abstract vector whose elements are [`LinearConstraintEstimator`](@ref)s. The group is narrower than [`VecLcE_Lc`](@ref), because every element must still be parsed. [`linear_constraints`](@ref) maps over it and gives one constraint per element.

# Related

  - [`LinearConstraintEstimator`](@ref)
  - [`LcE_VecLcE`](@ref)
  - [`VecLcE_Lc`](@ref)
  - [`linear_constraints`](@ref)
"""
const VecLcE = AbstractVector{<:LinearConstraintEstimator}
"""
    const LcE_Lc_VecLcE_Lc = Union{LcE_Lc, VecLcE_Lc}

One [`LcE_Lc`](@ref), or a vector of them. It is the widest linear-constraint group that the library declares. It names every shape that a user can write into a linear-constraint field, so the type bound of that field uses it.

# Related

  - [`LcE_Lc`](@ref)
  - [`VecLcE_Lc`](@ref)
  - [`linear_constraints`](@ref)
"""
const LcE_Lc_VecLcE_Lc = Union{LcE_Lc, VecLcE_Lc}
"""
    const LcE_VecLcE = Union{LinearConstraintEstimator, VecLcE}

One [`LinearConstraintEstimator`](@ref), or a vector of them. The group excludes an assembled [`LinearConstraint`](@ref), so a method that dispatches on it knows that every element still carries equations to parse.

# Related

  - [`LinearConstraintEstimator`](@ref)
  - [`VecLcE`](@ref)
  - [`LcE_Lc`](@ref)
  - [`linear_constraints`](@ref)
"""
const LcE_VecLcE = Union{LinearConstraintEstimator, VecLcE}
"""
    linear_constraints(lcs::Option{<:LinearConstraint}, args...; kwargs...)
    linear_constraints(lcs::AbstractVector{<:LinearConstraint}, ::Nothing; kwargs...)

Return an assembled `LinearConstraint`, `nothing`, or a vector of assembled constraints unchanged.

A constraint slot can hold equations or an assembled [`LinearConstraint`](@ref), so a caller can call [`linear_constraints`](@ref) on the slot with no check of its type.

The vector method takes a `nothing` universe and no other. A vector of assembled constraints needs no [`UniverseSets`](@ref), and a [`Pipeline`](@ref) gives an optimiser this shape when more than one constraint step ran. With a real `UniverseSets`, a wider vector method takes the call and applies this method to each element.

# Algorithm

 1. Return `lcs`. Neither method reads its further positional arguments or its keywords.

# Arguments

  - `lcs`: An existing [`LinearConstraint`](@ref) object, `nothing`, or a vector of constraints.
  - `args...`: Additional positional arguments (ignored).
  - `kwargs...`: Additional keyword arguments (ignored).

# Returns

  - `lcs`: The input, unchanged.

# Related

  - [`LinearConstraint`](@ref)
  - [`PartialLinearConstraint`](@ref)
  - [`linear_constraints`](@ref)
"""
function linear_constraints(lcs::Option{<:LinearConstraint}, args...;
                            kwargs...)::Option{<:LinearConstraint}
    return lcs
end
"""
    port_opt_view(lc::LinearConstraint, i, args...) -> LinearConstraint

Return a precomputed [`LinearConstraint`](@ref) unchanged under an asset sub-selection.

A row over the full universe does not mean the same thing over a subset. The method returns the constraint unchanged all the same, because a slice of `A` changes what each row states, and a matrix holds no names that a view can re-resolve. A [`NestedClustered`](@ref) inner solve refuses a bare precomputed constraint for this reason. [`Stacking`](@ref) and [`SubsetResampling`](@ref) have no such guard.

A constraint that reaches a meta-optimiser through an [`ExposureConstraintEstimator`](@ref) is a different case. Its `A` has one column per factor, and the optimiser projects it again against the loadings of the viewed prior, so the view applies to the basis and not to the row.

# Algorithm

 1. Return `lc`. The method reads neither the index nor the tail that follows it.

# Arguments

  - `lc`: The precomputed [`LinearConstraint`](@ref).
  - `::Any`: The asset index selection (ignored).
  - `args...`: Additional positional arguments (ignored).

# Returns

  - `lc::LinearConstraint`: The input, unchanged.

# Related

  - [`port_opt_view`](@ref)
  - [`LinearConstraint`](@ref)
  - [`ExposureConstraintEstimator`](@ref)
"""
function port_opt_view(lc::LinearConstraint, ::Any, args...)::LinearConstraint
    return lc
end
"""
    assert_investable_constraint_width(lcs::Nothing, N::Integer, slot::AbstractString)
    assert_investable_constraint_width(lc::LinearConstraint, N::Integer,
                                       slot::AbstractString)
    assert_investable_constraint_width(pc::PositionConstraint, N::Integer,
                                       slot::AbstractString)
    assert_investable_constraint_width(lcs::AbstractVector, N::Integer,
                                       slot::AbstractString)

Refuse a precomputed [`LinearConstraint`](@ref) whose rows are wider than the investable universe, with a message that states why.

A name-keyed estimator stays valid after a reduction to the Investable Mask. It resolves against the [`UniverseSets`](@ref) that the entry of the fit gives it, and a name that left resolves on the Non-Investable Axis and is not refused. A precomputed constraint cannot do this. Its `A` is a matrix, and the position is the only link between a column and an asset, so there is no name to resolve again and no correct way to narrow the matrix. A dropped column changes what `Ax ≤ B` means, and for that reason [`port_opt_view`](@ref)`(::LinearConstraint, i)` is the identity.

The row therefore passes the entry of the fit at its original width and meets a shorter weight vector. Without this check, the model raises a bare `DimensionMismatch` between two numbers, and nothing links either number to the asset that delisted. This function raises once, before the model, and its message states what the caller did and what the caller can do instead.

The repair is always the same. State the constraint as a [`LinearConstraintEstimator`](@ref), which resolves its names again over the universe that the entry of the fit leaves.

# Algorithm

 1. Return when there is nothing to check, which is a `nothing` slot or a `nothing` half of a [`LinearConstraint`](@ref). Check the wrapped constraint of a [`PositionConstraint`](@ref), and each element of a vector.
 2. Otherwise compare `size(A, 2)` of each half against `N` and throw a `DimensionMismatch` naming the slot, the two widths and the repair when they disagree.

# Arguments

  - `lcs`: The resolved constraint, a vector of them, or `nothing`.
  - `N`: The number of investable assets the optimisation runs over.
  - `slot`: Names the field the constraint came from in the message, for example `"lcse"`.

# Validation

  - Every half of every precomputed constraint has one column per investable asset.

# Returns

  - `nothing`.

# Related

  - [`LinearConstraint`](@ref)
  - [`LinearConstraintEstimator`](@ref)
  - [`port_opt_view`](@ref)
  - [`non_investable_sets`](@ref)
"""
function assert_investable_constraint_width(::Nothing, ::Integer, ::AbstractString)::Nothing
    return nothing
end
function assert_investable_constraint_width(lc::LinearConstraint, N::Integer,
                                            slot::AbstractString)::Nothing
    for half in (lc.ineq, lc.eq)
        if isnothing(half)
            continue
        end
        @argcheck(size(half.A, 2) == N,
                  DimensionMismatch("the precomputed linear constraint in `$slot` is written over $(size(half.A, 2)) assets, but this optimisation runs over $N. An asset left the investable universe, and a precomputed constraint cannot follow it: its `A` is bound to its columns by position, so no column can be dropped without changing what the constraint means. State it as a LinearConstraintEstimator, which is resolved by name against whatever universe the entry of the optimisation leaves."))
    end
    return nothing
end
function assert_investable_constraint_width(lcs::AbstractVector, N::Integer,
                                            slot::AbstractString)::Nothing
    for lc in lcs
        assert_investable_constraint_width(lc, N, slot)
    end
    return nothing
end
function linear_constraints(lcs::AbstractVector{<:LinearConstraint}, ::Nothing;
                            kwargs...)::AbstractVector{<:LinearConstraint}
    return lcs
end
"""
    linear_constraints(eqn::EqnType, sets::UniverseSets,
                       key::Option{<:AbstractString} = nothing;
                       ops1::Tuple = ("==", "<=", ">="),
                       ops2::Tuple = (:call, :(==), :(<=), :(>=)), datatype::DataType = Float64,
                       strict::Bool = false, bl_flag::Bool = false,
                       rr::Option{<:RowBasis} = nothing)

Parse and convert one or more linear constraint equations into a [`LinearConstraint`](@ref) object.

The function parses one or more equations, given as strings, as expressions or as a vector of them. It expands the group names through the [`UniverseSets`](@ref), builds the coefficient matrices, and returns a [`LinearConstraint`](@ref) that holds the equality rows and the inequality rows.

# Algorithm

This method is the whole pipeline, and each step names the stage that owns it.

 1. Parse `eqn` with [`parse_equation`](@ref), giving `lcs`, one [`ParsingResult`](@ref) per equation. Each result carries the equation in canonical form.
 2. Expand every group name of `lcs` into its members with [`replace_group_by_assets`](@ref), giving results written in names of the universe. `bl_flag` selects which of the two expansions runs.
 3. Assemble the coefficient matrices and the right-hand sides from `lcs` with [`get_linear_constraints`](@ref), which resolves each name against the universe `key` names and separates the equality rows from the inequality rows.
 4. Return what [`get_linear_constraints`](@ref) gives, which is a [`LinearConstraint`](@ref), or `nothing` when no row survived.

# Arguments

  - `eqn`: A single constraint equation (as `AbstractString` or `Expr`), or a vector of such equations.
  - `sets`: A [`UniverseSets`](@ref) object specifying the asset universe and groupings.
  - `ops1`: Tuple of valid comparison operators as strings.
  - `ops2`: Tuple of valid comparison operators as expression heads.
  - `datatype`: Numeric type for coefficients and right-hand side.
  - `strict`: If `true`, a variable name that the universe does not hold throws. If `false`, it warns.
  - `bl_flag`: If `true`, a group expands to the mean over its members, as the Black-Litterman views need. If `false`, it expands to the sum.
  - `key`: Key naming the universe the variables resolve against. Defaults to `sets.xkey`.
  - `rr`: Loadings or a [`ConstraintBasis`](@ref) to re-base through, or `nothing` for an ordinary asset-space constraint.

# Validation

  - Every stage validates its own input: [`parse_equation`](@ref) the equation text, [`replace_group_by_assets`](@ref) the flag grammar, and [`get_linear_constraints`](@ref) the names against the universe.

# Returns

  - `lcs::LinearConstraint`: An object containing the assembled equality and inequality constraints, or `nothing` if no constraints are present.

# Examples

```jldoctest
julia> sets = UniverseSets(; xkey = "nx", dict = Dict("nx" => ["w_A", "w_B", "w_C"]));

julia> linear_constraints(["w_A + w_B == 1", "w_A >= 0.1"], sets)
LinearConstraint
  ineq ┼ PartialLinearConstraint
       │   A ┼ 1×3 LinearAlgebra.Transpose{Float64, Matrix{Float64}}
       │   B ┴ Vector{Float64}: [-0.1]
    eq ┼ PartialLinearConstraint
       │   A ┼ 1×3 LinearAlgebra.Transpose{Float64, Matrix{Float64}}
       │   B ┴ Vector{Float64}: [1.0]
```

# Related

  - [`parse_equation`](@ref)
  - [`replace_group_by_assets`](@ref)
  - [`PartialLinearConstraint`](@ref)
  - [`LinearConstraint`](@ref)
  - [`UniverseSets`](@ref)
  - [`linear_constraints`](@ref)
"""
function linear_constraints(eqn::EqnType, sets::UniverseSets,
                            key::Option{<:AbstractString} = nothing;
                            ops1::Tuple = ("==", "<=", ">="),
                            ops2::Tuple = (:call, :(==), :(<=), :(>=)),
                            datatype::DataType = Float64, strict::Bool = false,
                            bl_flag::Bool = false,
                            rr::Option{<:RowBasis} = nothing)::Option{<:LinearConstraint}
    lcs = parse_equation(eqn; ops1 = ops1, ops2 = ops2, datatype = datatype)
    lcs = replace_group_by_assets(lcs, sets, bl_flag)
    return get_linear_constraints(lcs, sets, key; datatype = datatype, strict = strict,
                                  rr = rr)
end
"""
    linear_constraints(lcs::LinearConstraintEstimator, sets::UniverseSets;
                       datatype::DataType = Float64, strict::Bool = false,
                       bl_flag::Bool = false,
                       rr::Option{<:AbstractLoadingsRegressionResult} = nothing,
                       rd::Option{<:ReturnsResult} = nothing)
    linear_constraints(lcs::VecLcE, sets::UniverseSets;
                       datatype::DataType = Float64, strict::Bool = false,
                       bl_flag::Bool = false,
                       rr::Option{<:AbstractLoadingsRegressionResult} = nothing,
                       rd::Option{<:ReturnsResult} = nothing)

Parse the equations a [`LinearConstraintEstimator`](@ref) carries, against the universe key that estimator names.

The method reads `val` and `key` from the estimator and gives both to the equation method, so a single estimator and a vector of estimators have one interface. A vector gives a vector of the same length, one result per element.

The method takes `rr`, so that a caller that holds loadings, such as [`resolve_jump_optimiser`](@ref), can pass them to the value of `lcse` with no check of its type. A bare [`LinearConstraintEstimator`](@ref) ignores them. The asset frame is the absence of a re-basis, and an estimator that re-based itself because loadings were available makes the space depend on the prior and not on what the user wrote. Only a wrapper [`ExposureConstraintEstimator`](@ref) asks for a re-basis. The method takes `rd` for the same reason and ignores it for a stronger one. Only a constraint space can ask for a refit, and a bare estimator has no space.

# Algorithm

 1. Read `val` and `key` from `lcs`.
 2. Ignore `rr` and `rd`, for the reason that the paragraph above gives.
 3. Return the [`LinearConstraint`](@ref) that the equation method builds from `val`, `sets` and `key`.
 4. Apply steps 1 to 3 to each element, and return the vector of results, when `lcs` is a vector. `rr` and `rd` reach every element, and every element ignores them.

# Arguments

  - `lcs`: The [`LinearConstraintEstimator`](@ref) to parse, or a vector of them.
  - `sets`: A [`UniverseSets`](@ref) object specifying the asset universe and groupings.
  - `datatype`: Numeric type for coefficients and right-hand side.
  - `strict`: If `true`, a variable name that the universe does not hold throws. If `false`, it warns.
  - `bl_flag`: If `true`, a group expands to the mean over its members, as the Black-Litterman views need. If `false`, it expands to the sum.
  - `rr`: Accepted and dropped. A bare estimator never re-bases.
  - `rd`: Accepted and dropped. A bare estimator never asks for a refit.

# Returns

  - `lcs::Option{<:LinearConstraint}`: The assembled constraint, or `nothing` when no row survived. A vector input gives one such value per element.

# Related

  - [`linear_constraints`](@ref)
  - [`ExposureConstraintEstimator`](@ref)
  - [`LinearConstraintEstimator`](@ref)
  - [`UniverseSets`](@ref)
"""
function linear_constraints(lcs::LinearConstraintEstimator, sets::UniverseSets;
                            datatype::DataType = Float64, strict::Bool = false,
                            bl_flag::Bool = false,
                            rr::Option{<:AbstractLoadingsRegressionResult} = nothing,
                            rd::Option{<:ReturnsResult} = nothing)::Option{<:LinearConstraint}
    return linear_constraints(lcs.val, sets, lcs.key; datatype = datatype, strict = strict,
                              bl_flag = bl_flag)
end
function linear_constraints(lcs::VecLcE, sets::UniverseSets; datatype::DataType = Float64,
                            strict::Bool = false, bl_flag::Bool = false,
                            rr::Option{<:AbstractLoadingsRegressionResult} = nothing,
                            rd::Option{<:ReturnsResult} = nothing)
    return [linear_constraints(lc, sets; datatype = datatype, strict = strict,
                               bl_flag = bl_flag, rr = rr, rd = rd) for lc in lcs]
end

export LinearConstraintEstimator, parse_equation, replace_group_by_assets,
       linear_constraints
