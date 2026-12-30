"""
    set_initial_w!(w::VecNum, wi::VecNum)
    set_initial_w!(w::VecNum, ::Option{<:VecVecNum})

Set the start values of the weight variables of the JuMP model.

The method for two vectors sets the start value of each weight variable to the matching entry of `wi`. `nothing` sets no start value. A vector of weight vectors, the anchors of a [`NearOptimalCentring`](@ref) sweep, sets no start value either. Any other type or arity is a `MethodError`.

# Arguments

  - `w::VecNum`: Vector of JuMP weight variables.
  - `wi`: Vector of start values, `nothing`, or a vector of weight vectors.

# Validation

  - `length(wi) == length(w)`. Otherwise a `DimensionMismatch` names both lengths.

# Returns

  - `nothing`.

# Related

  - [`set_w!`](@ref)
  - [`JuMPOptimiser`](@ref)
"""
function set_initial_w!(::VecNum, ::Option{<:VecVecNum})
    return nothing
end
function set_initial_w!(w::VecNum, wi::VecNum)
    @argcheck(length(wi) == length(w),
              DimensionMismatch("wi ($(length(wi))) must match w ($(length(w)))"))
    JuMP.set_start_value.(w, wi)
    return nothing
end
"""
    set_w!(model::JuMP.Model, X::MatNum, wi::Option{<:VecNum_VecVecNum})

Register the portfolio weight variables in the JuMP model, and set their start values from `wi`.

A vector `wi` sets one start value for each weight through [`set_initial_w!`](@ref). A vector of weight vectors, which a [`NearOptimalCentring`](@ref) sweep passes as its anchors, and `nothing` set no start value.

# JuMP formulation

## Variables

  - `w`: ``\\boldsymbol{w}``, created free, with one entry for each column of `X`.

Where:

  - $(math_dict[:w_port])

# Arguments

  - `model::JuMP.Model`: JuMP optimisation model.
  - `X::MatNum`: Asset returns matrix, ``T \\times N``. The function reads only its number of columns.
  - `wi`: Start values of the weights, or `nothing`.

# Returns

  - `nothing`.

# Related

  - [`set_initial_w!`](@ref)
  - [`get_w`](@ref)
  - [`JuMPOptimiser`](@ref)
"""
function set_w!(model::JuMP.Model, X::MatNum, wi::Option{<:VecNum_VecVecNum})
    JuMP.@variable(model, w[1:size(X, 2)])
    set_initial_w!(w, wi)
    return nothing
end
"""
    register_long_only_row!(model::JuMP.Model, w::AbstractVector)

Register that a risk measure holds the weights `w` at zero or above by a row of the model.

[`set_robust_worst_loss!`](@ref) calls it after it writes that row, because its measure has no finite value for a short position. A solver meets a row only to its tolerance, so [`solved_weights`](@ref) reads the entry after the solve.

# JuMP formulation

## Expressions

  - `long_only_w`: the weights of every such row, one after the other, so ``N`` entries for each row.

# Arguments

  - $(arg_dict[:model])
  - `w::AbstractVector`: The weights that the row holds, ``N \\times 1``. They are the weights of the model, or those weights less a benchmark times ``k``.

# Returns

  - `nothing`.

# Related

  - [`solved_weights`](@ref)
  - [`set_robust_worst_loss!`](@ref)
"""
function register_long_only_row!(model::JuMP.Model, w::AbstractVector)
    if shared_has(model, :long_only_w)
        w = vcat(shared_get(model, :long_only_w), w)
    end
    shared_set!(model, :long_only_w, w)
    return nothing
end
"""
    solved_weights(model::JuMP.Model)

Read the weights `w` of a solved model, with the violation of its long-only rows taken out.

A solver meets a row to its feasibility tolerance. A weight that the model holds at zero can therefore solve to `-1e-7`. The measure that wrote the row is infinite there, although the model has a finite value. The function raises each weight by the violation of the rows that [`register_long_only_row!`](@ref) registered. A model with no such row gives the values of the solver as they are.

The raise moves the sum of the weights by the same amount. There is no cap on it. The function does not redistribute it over the other weights, because that can break a row of an active weight.

# Mathematical definition

```math
\\begin{align}
w'_{i} &= w_{i} - \\min\\left(0,\\, \\underset{m}{\\min}\\, v_{m,i}\\right)\\,.
\\end{align}
```

Where:

  - ``w'_{i}``: Entry ``i`` of the answer.
  - ``w_{i}``: Solved value of weight ``i``.
  - ``v_{m,i}``: Solved value of entry ``i`` of long-only row ``m``, which is ``w_{i}`` or ``w_{i}`` less the benchmark.

# Arguments

  - `model::JuMP.Model`: The solved model.

# Returns

  - `w::Vector`: The weights, on the scale of the model, with no division by ``k``.

# Related

  - [`register_long_only_row!`](@ref)
  - [`process_model`](@ref)
  - [`solve_projection_programme!`](@ref)
  - [`solve_finaliser_programme!`](@ref)
"""
function solved_weights(model::JuMP.Model)
    w = JuMP.value.(get_w(model))
    if !shared_has(model, :long_only_w)
        return w
    end
    v = reshape(JuMP.value.(shared_get(model, :long_only_w)), length(w), :)
    low = vec(minimum(v; dims = 2))
    return w .- min.(low, zero(eltype(low)))
end
"""
    process_model(model::JuMP.Model, retcode::OptimisationSuccess)
    process_model(model::JuMP.Model, retcode::OptimisationFailure)

Read the portfolio weights of a solved JuMP model into a [`JuMPOptimisationSolution`](@ref).

After a success the weights are the `w` of [`solved_weights`](@ref) divided by the solved `k`. A ratio objective solves for ``k \\boldsymbol{w}``, so the division gives weights on the scale of the budget. When `k` solves to zero the weights are that `w` unchanged. After a failure the weights are a vector of `NaN`, one for each weight, in the value type of the model.

# Arguments

  - `model::JuMP.Model`: The optimised JuMP model.
  - `retcode`: The return code, [`OptimisationSuccess`](@ref) or [`OptimisationFailure`](@ref), that selects the method.

# Returns

  - `sol::JuMPOptimisationSolution`: The solution that holds the weights.

# Related

  - [`solved_weights`](@ref)
  - [`optimise_JuMP_model!`](@ref)
  - [`OptimisationSuccess`](@ref)
  - [`OptimisationFailure`](@ref)
"""
function process_model(model::JuMP.Model, ::OptimisationSuccess)
    k = JuMP.value(model[:k])
    ik = !iszero(k) ? inv(k) : 1
    w = solved_weights(model) * ik
    return JuMPOptimisationSolution(; w = w)
end
function process_model(model::JuMP.Model, ::OptimisationFailure)
    return JuMPOptimisationSolution(;
                                    w = fill(convert(JuMP.value_type(typeof(model)), NaN),
                                             length(model[:w])))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Solve the JuMP model with each solver of `opt.opt.slv` in turn, until one gives an acceptable solution.

A solution is acceptable when JuMP reports it solved and feasible under the `check_sol` keywords of the solver, every weight is finite, and at least one weight is not zero. The fallback of the optimiser is not tried here.

# Algorithm

 1. For each solver of `opt.opt.slv`, in order:
     1. Attach the solver to `model`. When that raises, record the error under the name of the solver and go to the next solver.
     2. Set the attributes of the solver from its `settings`.
     3. Solve. When that raises, record the error and go to the next solver.
     4. Check the solution with `JuMP.assert_is_solved_and_feasible`, and read the weights. When every weight is finite and one weight is not zero, stop the loop.
     5. Otherwise record the settings, the error of the check if there is one, the termination status and the solution summary under the name of the solver.
 2. When a solver stopped the loop, the return code is an [`OptimisationSuccess`](@ref). Otherwise it is an [`OptimisationFailure`](@ref). A warning from [`failed_solve_msg`](@ref) gives one line for each failed stage of each solver, and states in words a status that makes the problem infeasible or unbounded. It points to `res` for the full data. A failure returns here, with the weights of [`process_model`](@ref).
 3. Check the gates of a solved mixed-integer model with [`gate_leak_action!`](@ref), under the action of the field `leak` of [`JuMPOptimiser`](@ref), in [`check_solved_model!`](@ref). The default `nothing` checks nothing. An action can turn the success into a failure, or solve a polished copy of the model, whose weights the next steps read.
 4. On the model of step 3, check a ratio whose ceiling of ``k`` is an estimate with [`scale_ceiling_certificate!`](@ref). The field `kceil` of [`JuMPOptimiser`](@ref) names the action. The default `nothing` warns when the ceiling can cut a better book. [`RefuseScaleCeiling`](@ref) turns the success into a failure.
 5. Read the weights of the model of step 3 with [`process_model`](@ref).

# Validation

  - The model holds no big-M row that waits for the ceiling of ``k``, [`assert_no_waiting_big_m_rows`](@ref).

# Returns

  - `(retcode, sol)`: The return code and the [`JuMPOptimisationSolution`](@ref). The `res` field of the return code is a `Dict` from the name of each solver that failed to what went wrong. The solver that succeeds adds no entry, so the `res` of a success on the first solver is empty. The checks of steps 3 and 4 add the entries `:gate_leak` and `:scale_ceiling`, each a `NamedTuple`. Each names its solver under `:solver`. `:gate_leak` names the solver of a polish or a re-solve under `:resolver`, and the failures of that second loop of solvers under `:retrials`.

# Related

  - [`AbstractJuMPOptimisationEstimator`](@ref)
  - [`JuMPOptimisationSolution`](@ref)
  - [`OptimisationSuccess`](@ref)
  - [`OptimisationFailure`](@ref)
  - [`process_model`](@ref)
"""
function optimise_JuMP_model!(model::JuMP.Model, opt::AbstractJuMPOptimisationEstimator)
    assert_no_waiting_big_m_rows(model)
    # A solver has a `Sym_Str` name, and each trial is a dictionary of its stages (#1979). The
    # entries `:gate_leak` and `:scale_ceiling` of the checks after the solve are records of
    # fixed keys, so each is a `NamedTuple`.
    trials = Dict{Sym_Str, Union{AbstractDict{Symbol}, NamedTuple}}()
    success = false
    # The name of the solver that solved the model, which the records of the checks hold.
    solved_by = nothing
    for solver in opt.opt.slv
        try
            JuMP.set_optimizer(model, solver.solver; add_bridges = solver.add_bridges)
        catch err
            trials[solver.name] = Dict(:set_optimizer => err)
            continue
        end
        set_solver_attributes(model, solver.settings)
        try
            JuMP.optimize!(model)
        catch err
            trials[solver.name] = Dict(:optimize! => err)
            continue
        end
        # `Any` is the last resort (#1979): a trial holds values of unrelated types, the
        # settings, an exception, a termination status and a solution summary.
        trial = Dict{Symbol, Any}(:settings => solver.settings)
        try
            JuMP.assert_is_solved_and_feasible(model; solver.check_sol...)
            if usable_weights(model)
                success = true
                solved_by = solver.name
                break
            end
        catch err
            trial[:assert_is_solved_and_feasible] = err
        end
        trial[:termination_status] = JuMP.termination_status(model)
        trial[:err] = JuMP.solution_summary(model)
        trials[solver.name] = trial
    end
    if !success
        @warn(failed_solve_msg(trials) *
              "\nCheck `result.retcode.res` on the returned result for per-solver diagnostics.",
              maxlog = log_limit(:warn), _id = @log_id(Set(keys(trials))))
        retcode = OptimisationFailure(; res = trials)
        return retcode, process_model(model, retcode)
    end
    retcode, solved = check_solved_model!(model, opt.opt,
                                          OptimisationSuccess(; res = trials), solved_by)
    return retcode, process_model(solved, retcode)
end
"""
    check_solved_model!(model::JuMP.Model, opt::AbstractBaseJuMPOptimisationEstimator, retcode::OptimisationSuccess, solver) -> Tuple

Check a successful solve of `model`: first the gates, then the ceiling of ``k``, on the model whose weights the result reads.

[`optimise_JuMP_model!`](@ref) calls it after a solver solved the model. [`gate_leak_action!`](@ref) takes the action of the field `leak` of `opt` on a Gate Leak. It can solve a polished copy of the model, or solve the model again, and it returns the model whose weights the result reads. [`scale_ceiling_certificate!`](@ref) then checks that model against the floor of the ceiling of ``k``, under the action of the field `kceil`. The certificate thus reads the book that the result reports.

The records of the two checks name the solvers. The solver of the first solve is `solver`. The gate action returns the name of the solver that solved the model it returns. After a polish or a re-solve, that is the solver that solved again. The certificate reads that model, and its entry names that solver.

# Arguments

  - $(arg_dict[:model])
  - `opt`: The [`JuMPOptimiser`](@ref) of the head, which holds `leak`, `kceil` and the solvers `slv`.
  - `retcode`: The return code of the solve.
  - $(arg_dict[:solver_name])

# Returns

  - `(retcode, solved)::Tuple`: The return code after both checks, and the model whose weights the result reads.

# Related

  - [`optimise_JuMP_model!`](@ref)
  - [`gate_leak_action!`](@ref)
  - [`scale_ceiling_certificate!`](@ref)
"""
function check_solved_model!(model::JuMP.Model, opt::AbstractBaseJuMPOptimisationEstimator,
                             retcode::OptimisationSuccess, solver)::Tuple
    retcode, solved, solved_by = gate_leak_action!(model, opt.leak, opt.slv, retcode,
                                                   solver)
    return scale_ceiling_certificate!(model, solved, opt.kceil, retcode, solved_by), solved
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the actions on a Gate Leak, a binary of a solved model that its gate does not follow.

A solver holds a binary to its integrality tolerance, not to zero or one. Take a gate ``g = b k`` of a variable ``k``, with the big-M rows ``g \\leq M b`` and ``g \\geq k - M (1 - b)``. At a binary ``b = 10^{-6}``, the rows let ``g`` reach ``10^{-6} M``. With a large ``M``, an asset whose binary rounds to zero then holds weight. A book under a cardinality can then hold more assets than the cardinality. The `leak` field of [`JuMPOptimiser`](@ref) takes an action.

After a successful solve of a model with gates, [`gate_leak`](@ref) compares each gate over ``k`` with its rounded binary. It scales the difference by the largest coefficient of a row that reads the gate. The leak is then the term that the row lets through, in the units of the reported weights.

The check reads every binary that the library declares. These are the gates of [`declare_mip_gate!`](@ref), the sign bits of [`SignIndicators`](@ref), and the binaries of a mixed-integer [`ValueatRisk`](@ref) or [`DrawdownatRisk`](@ref). A custom constraint joins the check when it declares its binaries with [`declare_mip_gate!`](@ref). The action deals with a difference above its tolerance.

`nothing`, the default, checks nothing and keeps the solve as it is. Each action is a trade-off, so the user picks one:

  - [`PolishGateLeak`](@ref): fix each binary that the check reads at its rounded value and solve the model again. The book meets the rounded binaries exactly, at the cost of a second solve, and it can fail when the rounded binaries meet no book.
  - [`RefuseGateLeak`](@ref): return an [`OptimisationFailure`](@ref) that names the leak, so the fallback of the optimiser runs.
  - [`ResolveGateLeak`](@ref): solve the model again with solvers whose integrality tolerance is tighter, which the action holds.

# Interfaces

To add an action, subtype `AbstractGateLeakAction` with a field `tol`, the largest leaked term that is not a leak. Then implement the method below. The verb is `public` and not exported, so define the method on the qualified name, `PortfolioOptimisers.take_gate_leak_action!`.

## `take_gate_leak_action!`

  - `take_gate_leak_action!(model::JuMP.Model, leak::MyAction, slv, trials, found::Tuple, solver) -> Tuple`: Deal with the leak `found` of the solved `model`. Return `(retcode, solved, solved_by)`: the return code, the model whose weights the result reads, and the `name` of the solver that solved that model. It is `nothing` when no solver solved it. `slv` holds the solvers of the optimiser, and `trials` the `res` of the return code of the solve, which a new return code can hold. `solver` is the `name` of the solver that solved `model`. To solve a model again, call [`solve_with_any!`](@ref). It returns the `name` of the solver that solved, or `nothing`, and the record of the solvers that failed. Write the entry `:gate_leak` with [`gate_leak_entry`](@ref).

# Related

  - [`PolishGateLeak`](@ref)
  - [`RefuseGateLeak`](@ref)
  - [`ResolveGateLeak`](@ref)
  - [`gate_leak`](@ref)
  - [`declare_mip_gate!`](@ref)
"""
abstract type AbstractGateLeakAction <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Fix each binary of a leaking model at its rounded value, and solve the continuous model again.

The action solves a copy of the model, with each binary that [`gate_leak`](@ref) reads fixed, with the solvers of the optimiser. Those are every binary that the library declares. A binary that a custom constraint declares with its own `JuMP.@variable`, and not with [`declare_mip_gate!`](@ref), stays binary, so the copy is then still mixed-integer. The model that the result holds keeps the solve that leaked, and the weights come from the copy. A copy that no solver solves gives an [`OptimisationFailure`](@ref) that names the leak.

The entry `:gate_leak` names the solver of the leaking solve under `:solver`. It names the solver that solved the copy under `:resolver`, or holds `nothing` when no solver solved it. It holds the solvers that failed on the copy under `:retrials`. The certificate of the ceiling of ``k`` reads the copy, so its entry names the solver of the copy.

# Fields

  - `tol::Number`: The largest leaked term that is not a leak, in the units of the reported weights ([`gate_leak`](@ref)).

# Constructors

    PolishGateLeak(; tol::Number = 1e-6) -> PolishGateLeak

Keywords correspond to the struct's fields.

## Validation

  - `tol` is non-negative and finite.

# Related

  - [`AbstractGateLeakAction`](@ref)
  - [`RefuseGateLeak`](@ref)
  - [`ResolveGateLeak`](@ref)
"""
@concrete struct PolishGateLeak <: AbstractGateLeakAction
    tol
    function PolishGateLeak(tol::Number)
        assert_nonempty_nonneg_finite_val(tol, :tol)
        return new{typeof(tol)}(tol)
    end
end
function PolishGateLeak(; tol::Number = 1e-6)
    return PolishGateLeak(tol)
end
"""
$(DocStringExtensions.TYPEDEF)

Refuse a leaking solve, and return a failure that names the leak.

The return code is an [`OptimisationFailure`](@ref). The `res` of the return code holds the entry `:gate_leak`. It names the key of the gate, the index of the entry, the value of the binary and the value of the gate over ``k``.

The entry names the solver of the leaking solve under `:solver`. It holds `nothing` under `:resolver` and `:retrials`, because the action solves no second model. A warning names the leak. The fallback of the optimiser then runs, as after any failed solve.

# Fields

  - `tol::Number`: The largest leaked term that is not a leak, in the units of the reported weights ([`gate_leak`](@ref)).

# Constructors

    RefuseGateLeak(; tol::Number = 1e-6) -> RefuseGateLeak

Keywords correspond to the struct's fields.

## Validation

  - `tol` is non-negative and finite.

# Related

  - [`AbstractGateLeakAction`](@ref)
  - [`PolishGateLeak`](@ref)
  - [`ResolveGateLeak`](@ref)
"""
@concrete struct RefuseGateLeak <: AbstractGateLeakAction
    tol
    function RefuseGateLeak(tol::Number)
        assert_nonempty_nonneg_finite_val(tol, :tol)
        return new{typeof(tol)}(tol)
    end
end
function RefuseGateLeak(; tol::Number = 1e-6)
    return RefuseGateLeak(tol)
end
"""
$(DocStringExtensions.TYPEDEF)

Solve a leaking model again with solvers whose integrality tolerance is tighter.

The caller owns the settings of a solver, so the action holds the solvers of the second solve. Each states its own tighter tolerance in its `settings`, by the name that its solver gives the setting. HiGHS names it `"mip_feasibility_tolerance"`, Gurobi `"IntFeasTol"` and CPLEX `"CPX_PARAM_EPINT"`. Pajarito and another outer approximation take the setting of the mixed-integer solver inside them. The model keeps its rows and its big-M constants, and the solvers replace the solver of the first solve. A second solve that fails, or that still leaks, gives an [`OptimisationFailure`](@ref) that names the leak.

The entry `:gate_leak` names the solver of the first solve under `:solver`. It names the solver of the second solve under `:resolver`, or holds `nothing` when no solver of `slv` solved. It holds the solvers of `slv` that failed under `:retrials`. A second solve that still leaks names its own leak, and `:resolver` then names its solver. The certificate of the ceiling of ``k`` reads the model of the second solve, so its entry names that solver.

# Fields

  - `tol::Number`: The largest leaked term that is not a leak, in the units of the reported weights ([`gate_leak`](@ref)).
  - `slv`: The solvers of the second solve, a [`Solver`](@ref) or a vector of them, tried in order.

# Constructors

    ResolveGateLeak(; slv::Slv_VecSlv, tol::Number = 1e-6) -> ResolveGateLeak

Keywords correspond to the struct's fields.

## Validation

  - `tol` is non-negative and finite.
  - `slv` is not empty.

# Related

  - [`AbstractGateLeakAction`](@ref)
  - [`PolishGateLeak`](@ref)
  - [`RefuseGateLeak`](@ref)
"""
@concrete struct ResolveGateLeak <: AbstractGateLeakAction
    tol
    slv
    function ResolveGateLeak(tol::Number, slv::Slv_VecSlv)
        assert_nonempty_nonneg_finite_val(tol, :tol)
        if isa(slv, VecSlv)
            @argcheck(!isempty(slv), IsEmptyError("slv cannot be empty"))
        end
        return new{typeof(tol), typeof(slv)}(tol, slv)
    end
end
function ResolveGateLeak(; slv::Slv_VecSlv, tol::Number = 1e-6)
    return ResolveGateLeak(tol, slv)
end
"""
$(DocStringExtensions.TYPEDEF)

The binaries, the gates and the scales of one call that declares gates, for the check of a Gate Leak.

[`declare_mip_gate!`](@ref) keeps one for each call under the Model State entry `:mip_gates`. A model with no gate keeps none. [`gate_leak`](@ref) reads them after the solve.

A row that reads a gate lets its gated term leak in proportion to the coefficient of the gate. The row ``w_i \\leq u_i g_i`` lets the weight reach ``u_i`` times the distance of the gate from its rounded binary. Each gate holds the largest coefficient of a row that reads it, and each such row raises it with [`raise_mip_gate_scale!`](@ref).

A threshold and the pin of the decomposition read the binary of a gate of ``k`` with a big-M constant. They raise the scale of the binary. A row between binaries, such as a cardinality, gates no term and raises nothing.

# Fields

  - `key::Symbol`: The Model State key of the gates.
  - `z::Vector{JuMP.VariableRef}`: The binaries.
  - `g::Vector{JuMP.VariableRef}`: The gates. A binary that ``k`` does not scale is its own gate. Every binary is its own gate when ``k`` is a number. The sign bits of [`SignIndicators`](@ref) and the binaries of a mixed-integer [`ValueatRisk`](@ref) or [`DrawdownatRisk`](@ref) are their own gates too.
  - `sg::Vector{Float64}`: The scale of each gate, the largest coefficient of a row on the gate. For a gate of ``k``, both sides of such a row scale with ``k``, so the coefficient is in the units of the reported weights. For a binary that is its own gate, the rows read it in the units of the model, and [`gate_leak`](@ref) divides the scale by ``k``.
  - `sz::Vector{Float64}`: The scale of each binary, the largest coefficient of a row on the binary itself, in the units of the model. [`gate_leak`](@ref) divides it by ``k``.

# Related

  - [`gate_leak`](@ref)
  - [`register_mip_gate!`](@ref)
  - [`raise_mip_gate_scale!`](@ref)
  - [`declare_mip_gate!`](@ref)
"""
struct MIPGate
    key::Symbol
    z::Vector{JuMP.VariableRef}
    g::Vector{JuMP.VariableRef}
    sg::Vector{Float64}
    sz::Vector{Float64}
end
"""
    register_mip_gate!(model::JuMP.Model, key::Symbol, z::AbstractVector, g::AbstractVector, sg::Num_VecNum, sz::Num_VecNum) -> Nothing

Keep the binaries `z`, their gates `g` and their scales under the Model State entry `:mip_gates`, for the check of a Gate Leak.

Each builder that declares binaries calls it: [`declare_mip_gate!`](@ref), the sign bits of [`SignIndicators`](@ref), and the binaries of a mixed-integer [`ValueatRisk`](@ref) or [`DrawdownatRisk`](@ref). A binary that is not scaled by ``k`` passes itself as its gate. A builder passes the coefficients of the rows that it writes, and a row that a later builder writes raises them with [`raise_mip_gate_scale!`](@ref).

# Arguments

  - $(arg_dict[:model])
  - `key`: The Model State key of the gates.
  - `z`: The binaries.
  - `g`: The gates.
  - `sg`: The scale of the gates, a number for each gate or one vector entry for each, as [`MIPGate`](@ref) states.
  - `sz`: The scale of the binaries, as [`MIPGate`](@ref) states.

# Returns

  - `nothing`.

# Related

  - [`MIPGate`](@ref)
  - [`raise_mip_gate_scale!`](@ref)
  - [`gate_leak`](@ref)
"""
function register_mip_gate!(model::JuMP.Model, key::Symbol, z::AbstractVector,
                            g::AbstractVector, sg::Num_VecNum, sz::Num_VecNum)::Nothing
    gates = if shared_has(model, :mip_gates)
        shared_get(model, :mip_gates)
    else
        shared_set!(model, :mip_gates, MIPGate[])
    end
    # One vector for each scale, filled from a number or a vector with no temporary.
    N = length(z)
    sgv = Vector{Float64}(undef, N)
    szv = Vector{Float64}(undef, N)
    sgv .= abs.(sg)
    szv .= abs.(sz)
    push!(gates, MIPGate(key, z, g, sgv, szv))
    return nothing
end
"""
    raise_mip_gate_scale!(model::JuMP.Model, z::AbstractVector, sg::Num_VecNum, sz::Num_VecNum, j = Colon()) -> Nothing

Raise the scales of the gates of the binaries `z` at the entries `j` to the coefficients of a row that reads them.

Each builder that writes a row on a gate or on a binary calls it after the row. Each scale of [`MIPGate`](@ref) is then the largest coefficient of a row that reads it. The function finds the gates whose binaries are `z`, the vector that the declaration returned.

# Arguments

  - $(arg_dict[:model])
  - `z`: The binaries, as the declaration returned them.
  - `sg`: The coefficient of the row on the gates, a number or one entry for each entry of `j`.
  - `sz`: The coefficient of the row on the binaries, in the units of the model.
  - `j`: The entries of `z` that the row reads.

# Validation

  - `z` is the vector of binaries of a registered [`MIPGate`](@ref). Otherwise `ArgumentError`.

# Returns

  - `nothing`.

# Related

  - [`MIPGate`](@ref)
  - [`register_mip_gate!`](@ref)
  - [`gate_leak`](@ref)
"""
function raise_mip_gate_scale!(model::JuMP.Model, z::AbstractVector, sg::Num_VecNum,
                               sz::Num_VecNum, j = Colon())::Nothing
    gates = shared_get(model, :mip_gates)
    i = findfirst(gate -> gate.z === z, gates)
    @argcheck(!isnothing(i),
              ArgumentError("the binaries are not the binaries of a registered gate; declare them with `declare_mip_gate!`"))
    gate = gates[i]
    vg = view(gate.sg, j)
    vg .= max.(vg, abs.(sg))
    vz = view(gate.sz, j)
    vz .= max.(vz, abs.(sz))
    return nothing
end
"""
    gate_leak(model::JuMP.Model, tol::Number) -> Option{<:Tuple}

Return the largest Gate Leak of a solved model, or `nothing` when no gate leaks.

A solver holds a binary to its integrality tolerance. A row that reads a gate then lets its gated term leak. The term is the coefficient of the gate times the distance of the gate from its rounded binary. The leak of a gate is the largest such term, in the units of the reported weights. The gate leaks when its leak is above `tol`. The scales of [`MIPGate`](@ref) hold the coefficients.

A gate ``g_i = b_i k`` is read as ``g_i / k``. A binary that is its own gate is read as itself. Every binary is its own gate when ``k`` is a number, and so are a sign bit and a binary of a risk measure. A row on a binary is in the units of the model, and its scale is divided by ``k``. The function reads each [`MIPGate`](@ref) of `:mip_gates`, so a model with no gate returns `nothing` at once.

# Mathematical definition

```math
\\begin{align}
\\delta_i &= \\begin{cases}
\\dfrac{\\max\\left(s^{g}_i,\\, s^{z}_i\\right)}{k} \\left\\lvert b_i - \\operatorname{round}(b_i) \\right\\rvert & \\text{if the binary is its own gate}\\,, \\\\
\\max\\left(s^{g}_i \\left\\lvert \\dfrac{g_i}{k} - \\operatorname{round}(b_i) \\right\\rvert,\\, \\dfrac{s^{z}_i}{k} \\left\\lvert b_i - \\operatorname{round}(b_i) \\right\\rvert\\right) & \\text{otherwise}\\,.
\\end{cases}
\\end{align}
```

Where:

  - ``\\delta_i``: The leak of gate ``i``, the largest term that a row lets leak. The largest one above `tol` is returned.
  - ``g_i``, ``b_i``: The solved values of gate ``i`` and of its binary.
  - ``s^{g}_i``: The largest coefficient of a row on gate ``i``. A row ``w_j \\leq u_j g_i`` gives the weight bound ``u_j``. Both sides of the row scale with ``k``, and ``u_j`` holds for a number ``k`` and for a variable ``k``.
  - ``s^{z}_i``: The largest coefficient of a row on binary ``i``, in the units of the model. It is the big-M constant of a threshold, of the pin of the decomposition or of a risk measure.
  - $(math_dict[:k_budget])

# Arguments

  - $(arg_dict[:model])
  - `tol`: The largest leaked term that is not a leak, in the units of the reported weights.

# Returns

  - `leak::Option{<:Tuple}`: `(key, i, b, gk, d)`, or `nothing`. These are the key of the gates, the index, the binary, the gate over ``k`` and the leak ``\\delta_i``.

# Related

  - [`AbstractGateLeakAction`](@ref)
  - [`MIPGate`](@ref)
"""
function gate_leak(model::JuMP.Model, tol::Number)
    if !shared_has(model, :mip_gates)
        return nothing
    end
    k = JuMP.value(get_k(model))
    leak = nothing
    worst = tol
    for gate in shared_get(model, :mip_gates)
        for i in eachindex(gate.z)
            b, gk, d = gate_term_leak(gate, i, k)
            if d > worst
                worst = d
                leak = (gate.key, i, b, gk, d)
            end
        end
    end
    return leak
end
"""
    gate_term_leak(gate::MIPGate, i::Integer, k::Number) -> Tuple

Return the leak of entry `i` of a solved gate, the largest term that a row that reads it lets leak, as [`gate_leak`](@ref) defines it.

# Arguments

  - `gate`: The gates and their scales.
  - `i`: The entry.
  - `k`: The solved value of ``k``.

# Returns

  - `(b, gk, d)::Tuple`: The binary, the gate over ``k`` and the leak.

# Related

  - [`gate_leak`](@ref)
  - [`MIPGate`](@ref)
"""
function gate_term_leak(gate::MIPGate, i::Integer, k::Number)::Tuple
    b = JuMP.value(gate.z[i])
    r = round(b)
    dz = abs(b - r)
    # A binary that is its own gate is not scaled by `k`. A row on a binary is in the units
    # of the model, which scale with `k`, and a row on a gate of `k` scales with `k` on both
    # sides.
    if gate.g === gate.z
        return b, b, max(gate.sg[i], gate.sz[i]) * dz / k
    end
    gk = JuMP.value(gate.g[i]) / k
    return b, gk, max(gate.sg[i] * abs(gk - r), gate.sz[i] * dz / k)
end
"""
    quiet_copy_model(model::JuMP.Model; kwargs...) -> Tuple

Copy a JuMP model with `JuMP.copy_model`, with no message for the entries of Model State that JuMP does not copy.

The copy keeps the variables, the rows and every registered reference. JuMP does not copy an entry that is not a reference, such as an indicator bundle or a list of [`MIPGate`](@ref). It warns about each one. The callers read the copy through its reference map, so the warning says nothing to the user, and the function silences it.

# Arguments

  - $(arg_dict[:model])
  - `kwargs...`: Passed to `JuMP.copy_model`, such as `filter_constraints`.

# Returns

  - `(copy, map)::Tuple`: The copy and its reference map.

# Related

  - [`relaxation_excess_range`](@ref)
  - [`PolishGateLeak`](@ref)
"""
function quiet_copy_model(model::JuMP.Model; kwargs...)::Tuple
    return Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
        return JuMP.copy_model(model; kwargs...)
    end
end
"""
    gate_leak_action!(model::JuMP.Model, leak::Nothing, slv, retcode, solver)
    gate_leak_action!(model::JuMP.Model, leak::AbstractGateLeakAction, slv, retcode::OptimisationFailure, solver)
    gate_leak_action!(model::JuMP.Model, leak::AbstractGateLeakAction, slv, retcode::OptimisationSuccess, solver)

Check a solved model for a Gate Leak, and take the action `leak` on one.

[`check_solved_model!`](@ref) calls it after a successful solve, before the certificate of the ceiling of ``k``. `nothing` and a failed solve return the solve as it is, and so does a model whose gates do not leak ([`gate_leak`](@ref)).

On a leak, [`PolishGateLeak`](@ref) solves a copy of the model with each binary fixed at its rounded value. [`RefuseGateLeak`](@ref) returns an [`OptimisationFailure`](@ref). [`ResolveGateLeak`](@ref) solves the model again with its own solvers. The `res` of the return code then holds the entry `:gate_leak`. It names the leak, the action and the solvers ([`gate_leak_entry`](@ref)). A failure warns.

# Arguments

  - `model`: The solved model.
  - `leak`: The action, the `leak` field of [`JuMPOptimiser`](@ref).
  - `slv`: The solvers of the optimiser, which the polish uses.
  - `retcode`: The return code of the solve.
  - $(arg_dict[:solver_name])

# Returns

  - `(retcode, solved, solved_by)::Tuple`: The return code, the model whose weights the result reads, and the `name` of its solver. `solved` is `model` or the polished copy. `solved_by` is the solver whose solve `solved` holds. It is `solver` when the action solves no model again. It is `nothing` when the model of a re-solve holds a failed solve.

# Related

  - [`AbstractGateLeakAction`](@ref)
  - [`gate_leak`](@ref)
  - [`process_model`](@ref)
  - [`optimise_JuMP_model!`](@ref)
"""
function gate_leak_action!(model::JuMP.Model, ::Nothing, ::Any, retcode, solver)::Tuple
    return retcode, model, solver
end
function gate_leak_action!(model::JuMP.Model, ::AbstractGateLeakAction, ::Any,
                           retcode::OptimisationFailure, solver)::Tuple
    return retcode, model, solver
end
function gate_leak_action!(model::JuMP.Model, leak::AbstractGateLeakAction, slv,
                           retcode::OptimisationSuccess, solver)::Tuple
    found = gate_leak(model, leak.tol)
    if isnothing(found)
        return retcode, model, solver
    end
    return take_gate_leak_action!(model, leak, slv, retcode.res, found, solver)
end
"""
    take_gate_leak_action!(model::JuMP.Model, leak::AbstractGateLeakAction, slv, trials, found::Tuple, solver) -> Tuple

Take the action `leak` on the Gate Leak `found` of a solved model.

[`gate_leak_action!`](@ref) calls it on a leak, and states each action.

# Arguments

  - `model`: The solved model.
  - `leak`: The action.
  - `slv`: The solvers of the optimiser.
  - `trials`: The `res` of the return code of the solve.
  - `found`: The leak, from [`gate_leak`](@ref).
  - $(arg_dict[:solver_name])

# Returns

  - `(retcode, solved, solved_by)::Tuple`: As [`gate_leak_action!`](@ref) states.

# Related

  - [`gate_leak_action!`](@ref)
"""
function take_gate_leak_action!(model::JuMP.Model, ::RefuseGateLeak, ::Any, trials,
                                found::Tuple, solver)::Tuple
    entry = gate_leak_entry(found, :refuse, solver, nothing, nothing)
    return refuse_gate_leak(trials, entry), model, solver
end
function take_gate_leak_action!(model::JuMP.Model, leak::PolishGateLeak, slv, trials,
                                found::Tuple, solver)::Tuple
    polished, rmap = quiet_copy_model(model)
    for gate in shared_get(model, :mip_gates), z in gate.z
        b = rmap[z]
        JuMP.unset_binary(b)
        JuMP.fix(b, round(JuMP.value(z)); force = true)
    end
    resolver, retrials = solve_with_any!(polished, slv)
    entry = gate_leak_entry(found, :polish, solver, resolver, retrials)
    if !isnothing(resolver)
        trials[:gate_leak] = entry
        return OptimisationSuccess(; res = trials), polished, resolver
    end
    # The model that the result holds keeps the solve that leaked.
    return refuse_gate_leak(trials, entry), model, solver
end
function take_gate_leak_action!(model::JuMP.Model, leak::ResolveGateLeak, ::Any, trials,
                                found::Tuple, solver)::Tuple
    resolver, retrials = solve_with_any!(model, leak.slv)
    if !isnothing(resolver)
        again = gate_leak(model, leak.tol)
        if isnothing(again)
            trials[:gate_leak] = gate_leak_entry(found, :resolve, solver, resolver,
                                                 retrials)
            return OptimisationSuccess(; res = trials), model, resolver
        end
        # The entry names the leak of the second solve, and `resolver` names its solver.
        found = again
    end
    entry = gate_leak_entry(found, :resolve, solver, resolver, retrials)
    return refuse_gate_leak(trials, entry), model, resolver
end
"""
    solve_with_any!(model::JuMP.Model, slv::Slv_VecSlv) -> Tuple

Solve `model` with each solver of `slv` in turn. Return the `name` of the solver that solved it, or `nothing`, and the record of the solvers that failed.

A solver solves the model when `JuMP.assert_is_solved_and_feasible` accepts the solve under its `check_sol` keywords. A solve whose weights are not finite, or are all zero, also fails, as in [`optimise_JuMP_model!`](@ref). A solver that fails is skipped, and the record holds its failure under its `name`. The record has the form of a failure in the `res` of [`optimise_JuMP_model!`](@ref): a `Dict` from each stage to what went wrong. A raise names its stage, `:set_optimizer`, `:set_solver_attributes` or `:optimize!`. A solve that the check refuses holds `:settings`, `:assert_is_solved_and_feasible`, `:termination_status` and `:err`.

A solve that the check accepts and whose weights are unusable has no `:assert_is_solved_and_feasible` key.

A custom [`AbstractGateLeakAction`](@ref) calls it to solve a model again, and writes the record into its entry with [`gate_leak_entry`](@ref).

# Arguments

  - $(arg_dict[:model])
  - `slv`: The solvers, tried in order.

# Returns

  - `(name, retrials)::Tuple`: The `name` of the first solver that solved the model, or `nothing`, and the record of the solvers that failed. The record is a `Dict` from the `name` of each failed solver to its stages. It is empty when the first solver solves. The name tells the solvers apart only when each solver of `slv` has its own.

# Related

  - [`take_gate_leak_action!`](@ref)
  - [`gate_leak_entry`](@ref)
  - [`optimise_JuMP_model!`](@ref)
"""
function solve_with_any!(model::JuMP.Model, slv::Slv_VecSlv)::Tuple
    retrials = Dict{Sym_Str, AbstractDict{Symbol}}()
    for solver in slv
        stage = :set_optimizer
        try
            JuMP.set_optimizer(model, solver.solver; add_bridges = solver.add_bridges)
            stage = :set_solver_attributes
            set_solver_attributes(model, solver.settings)
            stage = :optimize!
            JuMP.optimize!(model)
        catch err
            retrials[solver.name] = Dict(stage => err)
            continue
        end
        # `Any` is the last resort (#1979), as for a trial of the first solve.
        trial = Dict{Symbol, Any}(:settings => solver.settings)
        try
            JuMP.assert_is_solved_and_feasible(model; solver.check_sol...)
            if usable_weights(model)
                return solver.name, retrials
            end
        catch err
            trial[:assert_is_solved_and_feasible] = err
        end
        trial[:termination_status] = JuMP.termination_status(model)
        trial[:err] = JuMP.solution_summary(model)
        retrials[solver.name] = trial
    end
    return nothing, retrials
end
"""
    usable_weights(model::JuMP.Model) -> Bool

Return `true` when every weight of the solved `model` is finite and not every weight is zero.

[`optimise_JuMP_model!`](@ref) and [`solve_with_any!`](@ref) call it, so a solve that gives a book of `NaN`, `Inf` or only zeros fails in both loops of solvers.

# Arguments

  - $(arg_dict[:model])

# Returns

  - `usable::Bool`: `true` when the weights are usable.

# Related

  - [`optimise_JuMP_model!`](@ref)
  - [`solve_with_any!`](@ref)
"""
function usable_weights(model::JuMP.Model)::Bool
    wv = JuMP.value.(model[:w])
    return all(isfinite, wv) && !all(iszero, wv)
end
"""
    gate_leak_entry(found::Tuple, action::Symbol, solver, resolver, retrials) -> NamedTuple

Return the entry `:gate_leak` of the `res` of a return code.

The entry holds the leak `found` of [`gate_leak`](@ref), the action, the solvers, and the failed solvers of a second solve. The `res` of a return code holds a failure of a solver under its `name`, and no success. The entry names the solver of the leaking solve and the solver that solved again. It holds the failures of the second loop of solvers apart from those of the first, because one solver can be in both loops. A custom [`AbstractGateLeakAction`](@ref) writes its entry with this function.

# Arguments

  - `found`: `(key, i, b, gk, d)`.
  - `action`: `:polish`, `:refuse`, `:resolve`, or the name of a custom action.
  - `solver`: The `name` of the solver of the first solve.
  - `resolver`: The `name` of the solver that solved again. It is `nothing` when the action solves no model, as [`RefuseGateLeak`](@ref), or when no solver solved.
  - `retrials`: The failures of the second loop of solvers, from [`solve_with_any!`](@ref). It is empty when the first solver of the loop solved, and `nothing` when the action solves no model.

# Returns

  - `entry::NamedTuple`: The keys `:gate`, `:index`, `:binary`, `:gate_over_k`, `:leak`, `:action`, `:solver`, `:resolver` and `:retrials`.

# Related

  - [`gate_leak_action!`](@ref)
  - [`take_gate_leak_action!`](@ref)
  - [`solve_with_any!`](@ref)
"""
function gate_leak_entry(found::Tuple, action::Symbol, solver, resolver,
                         retrials)::NamedTuple
    return (; gate = found[1], index = found[2], binary = found[3], gate_over_k = found[4],
            leak = found[5], action = action, solver = solver, resolver = resolver,
            retrials = retrials)
end
"""
    refuse_gate_leak(trials, entry::NamedTuple) -> OptimisationFailure

Return the [`OptimisationFailure`](@ref) of a Gate Leak, and warn.

# Arguments

  - `trials`: The `res` of the return code of the solve.
  - `entry`: The entry `:gate_leak`, from [`gate_leak_entry`](@ref).

# Returns

  - `retcode::OptimisationFailure`: Its `res` holds `trials` and the entry `:gate_leak`.

# Related

  - [`gate_leak_action!`](@ref)
  - [`RefuseGateLeak`](@ref)
"""
function refuse_gate_leak(trials, entry::NamedTuple)::OptimisationFailure
    trials[:gate_leak] = entry
    @warn("Gate leak: entry $(entry.index) of the gates `$(entry.gate)` is $(entry.gate_over_k) of the scale `k`, but its binary $(entry.binary) rounds to $(round(entry.binary)). A row that reads it lets a term of $(entry.leak) leak. The action $(entry.action) did not remove it, so the solve is a failure.\nCheck `result.retcode.res[:gate_leak]` on the returned result.",
          maxlog = log_limit(:warn), _id = @log_id(entry.gate, entry.action))
    return OptimisationFailure(; res = trials)
end
"""
    set_portfolio_returns!(model::JuMP.Model, X::MatNum; prefix::Symbol = Symbol(""))

Register the portfolio return series ``\\mathbf{X} \\boldsymbol{w}`` in the JuMP model, and return it.

A second call returns the registered series and builds nothing.

# JuMP formulation

## Variables

  - `w`: ``\\boldsymbol{w}``, read under `prefix` with [`get_w`](@ref).

## Expressions

  - `X` under `prefix`: ``\\mathbf{X} \\boldsymbol{w}``, a ``T \\times 1`` vector.

Where:

  - $(math_dict[:X_returns])
  - $(math_dict[:w_port])

# Arguments

  - `model::JuMP.Model`: JuMP optimisation model.
  - `X::MatNum`: Asset returns matrix.
  - `prefix::Symbol`: Model State namespace of the build. The empty default gives the bare key.

# Returns

  - The portfolio return series.

# Related

  - [`set_net_portfolio_returns!`](@ref)
  - [`JuMPOptimiser`](@ref)
"""
function set_portfolio_returns!(model::JuMP.Model, X::MatNum; prefix::Symbol = Symbol(""))
    if haskey(model, Symbol(prefix, :X))
        return model[Symbol(prefix, :X)]
    end
    w = get_w(model, prefix)
    return state_set!(model, prefix, :X, JuMP.@expression(model, X * w))
end
"""
    set_net_portfolio_returns!(model::JuMP.Model, X::MatNum; prefix::Symbol = Symbol(""))

Register the portfolio return series net of fees in the JuMP model, and return it.

The model's `:fees` expression holds the per period terms `l`, `s`, `tn` and `lq`. They are rates for each period, so each observation pays them. The model's `:one_time_fees` expression holds the one-off terms `fl`, `fs` and `flq`, which the holding period pays one time, and `:fee_fa` names the clock they fall on. A `nothing` or [`FirstObservationFees`](@ref) clock takes them from the first observation alone, and an [`AmortisedFees`](@ref) clock spreads them evenly over the observation count of the fit. [`charge_fees`](@ref) states the same rule for values, and [`charge_one_time_fees`](@ref) applies it here. A second call returns the registered series and builds nothing. `:fees` and `:one_time_fees` are shared entries, so a nested build reads them under the bare key.

# Algorithm

 1. When the series is registered under `prefix`, return it.
 2. Build the portfolio return series with [`set_portfolio_returns!`](@ref), giving `Xe`.
 3. When the model holds neither `:fees` nor `:one_time_fees`, register `Xe` as the net series and return it.
 4. Subtract `:fees`, or zero when the model holds none, from each entry of `Xe`, giving `net`.
 5. When the model holds `:one_time_fees` and `net` is not empty, charge them on the clock `:fee_fa` with [`charge_one_time_fees`](@ref), over the count [`get_T`](@ref).
 6. Register `net` and return it.

# JuMP formulation

## Expressions

  - `net_X` under `prefix`: ``\\hat{r}_t = \\boldsymbol{x}_t^\\intercal \\boldsymbol{w} - f_r - c_t f_o``.

Where:

  - $(math_dict[:x_t_obs])
  - $(math_dict[:w_port])
  - $(math_dict[:f_r_fee]) It is zero when the model holds none.
  - $(math_dict[:f_o_fee]) It is zero when the model holds none.
  - $(math_dict[:c_t_one_off])
  - $(math_dict[:T])

# Arguments

  - `model::JuMP.Model`: JuMP optimisation model.
  - `X::MatNum`: Asset returns matrix.
  - `prefix::Symbol`: Model State namespace of the build. The empty default gives the bare key.

# Returns

  - The net portfolio return series.

# Related

  - [`set_portfolio_returns!`](@ref)
  - [`get_net_X`](@ref)
  - [`JuMPOptimiser`](@ref)
"""
function set_net_portfolio_returns!(model::JuMP.Model, X::MatNum;
                                    prefix::Symbol = Symbol(""))
    if haskey(model, Symbol(prefix, :net_X))
        return model[Symbol(prefix, :net_X)]
    end
    Xe = set_portfolio_returns!(model, X; prefix = prefix)
    # `:fees` and `:one_time_fees` are shared and not recreated by a nested build, so both
    # are read bare.
    if !haskey(model, :fees) && !haskey(model, :one_time_fees)
        return state_set!(model, prefix, :net_X, JuMP.@expression(model, Xe))
    end
    # A fee with fixed terms alone registers `:one_time_fees` and no `:fees`. The broadcast
    # still builds new expressions, so the charge below never writes into `Xe`.
    fees = haskey(model, :fees) ? model[:fees] : zero(eltype(Xe))
    net = JuMP.@expression(model, Xe .- fees)
    if haskey(model, :one_time_fees) && !isempty(net)
        # The clock the fee states decides where the two fixed terms land, exactly as
        # `charge_fees` decides it at the value level.
        net = charge_one_time_fees(model, net, model[:one_time_fees], get_T(model),
                                   model[:fee_fa])
    end
    return state_set!(model, prefix, :net_X, net)
end
"""
    set_asset_returns_plus_one!(model::JuMP.Model, X::MatNum; prefix::Symbol = Symbol(""))

Register the gross asset returns ``\\mathbf{X} + 1`` in the JuMP model, and return them.

The value is the constant matrix `X .+ 1`, not a JuMP expression. The distributionally robust conditional value at risk measures the transport cost of its Wasserstein ambiguity ball against it. The gain side of that measure passes `-X` under a prefix of its own. A second call returns the registered matrix and builds nothing.

# JuMP formulation

## Expressions

  - `Xap1` under `prefix`: ``\\mathbf{X} + 1``, entry by entry.

Where:

  - $(math_dict[:X_returns])

# Arguments

  - `model::JuMP.Model`: JuMP optimisation model.
  - `X::MatNum`: Asset returns matrix.
  - `prefix::Symbol`: Model State namespace of the build. The empty default gives the bare key.

# Returns

  - The gross asset returns matrix.

# Related

  - [`set_portfolio_drawdowns_plus_one!`](@ref)
"""
function set_asset_returns_plus_one!(model::JuMP.Model, X::MatNum;
                                     prefix::Symbol = Symbol(""))
    if haskey(model, Symbol(prefix, :Xap1))
        return model[Symbol(prefix, :Xap1)]
    end
    return state_set!(model, prefix, :Xap1, JuMP.@expression(model, X .+ one(eltype(X))))
end
"""
    set_portfolio_drawdowns_plus_one!(model::JuMP.Model, X::MatNum; prefix::Symbol = Symbol(""))

Register the drawdowns of each asset plus one in the JuMP model, and return them.

[`absolute_drawdown_arr`](@ref) takes the drawdown of each column of `X` on the cumulative sum of its returns, with the running peak seeded at zero. The value is a constant matrix, not a JuMP expression. The distributionally robust conditional drawdown at risk measures the transport cost of its Wasserstein ambiguity ball against it. A second call returns the registered matrix and builds nothing.

# Mathematical definition

```math
\\begin{align}
c_{t,i} &= \\sum_{s=1}^{t} x_{s,i}\\,, \\\\
D_{t,i} &= 1 + c_{t,i} - \\max\\left(0,\\, \\max_{s \\leq t} c_{s,i}\\right)\\,.
\\end{align}
```

Where:

  - ``x_{s,i}``: The return of asset ``i`` at observation ``s``, an entry of `X`.
  - ``c_{t,i}``: The cumulative sum of the returns of asset ``i`` up to observation ``t``.
  - ``D_{t,i}``: The drawdown of asset ``i`` at observation ``t``, plus one. It is at most one.

# JuMP formulation

## Expressions

  - `ddap1` under `prefix`: the matrix of ``D_{t,i}``, ``T \\times N``.

Where:

  - $(math_dict[:T])
  - $(math_dict[:N])

# Arguments

  - `model::JuMP.Model`: JuMP optimisation model.
  - `X::MatNum`: Asset returns matrix, ``T \\times N``.
  - `prefix::Symbol`: Model State namespace of the build. The empty default gives the bare key.

# Returns

  - The matrix of asset drawdowns plus one.

# Related

  - [`absolute_drawdown_arr`](@ref)
  - [`set_asset_returns_plus_one!`](@ref)
"""
function set_portfolio_drawdowns_plus_one!(model::JuMP.Model, X::MatNum;
                                           prefix::Symbol = Symbol(""))
    if haskey(model, Symbol(prefix, :ddap1))
        return model[Symbol(prefix, :ddap1)]
    end
    _ddap1 = absolute_drawdown_arr(X) .+ one(eltype(X))
    return state_set!(model, prefix, :ddap1, JuMP.@expression(model, _ddap1))
end
"""
    scalarise_risk_expression!(model::JuMP.Model, sca)

Reduce the entries of `model[:risk_vec]` to the one risk expression `model[:risk]`.

This is the declaration of the generic function. Each scalariser defines a method in the file of the risk constraints.

# Related

  - [`SumScalariser`](@ref)
  - [`get_risk`](@ref)
  - [`set_risk_constraints!`](@ref)
"""
function scalarise_risk_expression! end
"""
    set_risk_constraints!(model::JuMP.Model, i, r, opt, pr, args...; kwargs...)

Add the variables, expressions and rows of the risk measure `r` to the JuMP model.

This is the declaration of the generic function. Each risk measure defines a method in the file of its constraints. `i` is the index of the measure in its vector, and it keeps the entries of two measures of one type apart.

# Related

  - [`scalarise_risk_expression!`](@ref)
  - [`AbstractJuMPOptimisationEstimator`](@ref)
"""
function set_risk_constraints! end

export PolishGateLeak, RefuseGateLeak, ResolveGateLeak
public AbstractGateLeakAction, take_gate_leak_action!, gate_leak_entry, solve_with_any!
