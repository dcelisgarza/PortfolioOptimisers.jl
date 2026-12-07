@testset "Partial-fit cache census: an estimator method narrows the cache it reads" begin
    using Test

    #=
    Issue #997. `Online` seeds a `SampleBufferState` into the `cache` field of the estimator
    it wraps, and the state's type is the whole route: a buffer means the batch verb over
    the buffer's rows, and a family state means that family's exact fold. Dispatch is what
    carries the route, so every `partial_fit!` method whose first argument is an estimator
    must narrow the `cache` type parameter of that estimator to the state it reads. A method
    that does not narrow wins over the generic buffering one and reads a buffer as its own
    state, which is the `MethodError` #997 reported.

    The narrowing is positional -- `cache` is the last type parameter of every family, and a
    signature names it by counting `<:Any` up to it. Julia leaves trailing parameters free
    on a partial instantiation, so a field added ahead of `cache` shifts every position and
    the narrowing silently binds the new field instead, leaving `cache` unbound. Nothing
    about that is a conflict a merge would surface: the field lives in the struct's file and
    the signature in the fold's. This census is what makes it a red build.

    It reads dispatch rather than source text, because the breach is a position rather than
    a spelling, and only the resolved signature knows which position `cache` is at.

    Issue #2666 gave the better form, which no position reaches. The method dispatches on the
    estimator alone and passes `pe.cache` to a private function that takes the state as an
    argument, one method for each type of the state, as § *A branch that a type decides is a
    method* of the source-code instructions states. The function is private, so no public call
    passes a state that differs from the field (ruling J4 of #2694). `EmpiricalPrior` takes
    this form, with `empirical_partial_fit!`, and `ARMS` lists that function. The census reads
    such a family by its methods that take the state: a method that admits a
    buffer is the refit arm, and a buffer must reach it, so a wrapped estimator still falls
    through to the generic buffering route. A method that takes no state and does not narrow
    must have such a refit arm. `test_12l` pins the route of each state of `EmpiricalPrior`.
    =#

    po = PortfolioOptimisers

    # Every `partial_fit!` method whose first argument is a concrete estimator carrying a
    # `cache` field. A state-first method carries no `cache`, and the generic buffering
    # method's first argument is a `Union` rather than a struct, so both fall out here.
    # The census reads the library's methods alone. A test file that runs earlier in the same
    # process may define its own `partial_fit!` on a probe estimator whose `cache` field is
    # unbounded, and that probe is the test's business, not the library's.
    # The private functions that take the state of a family that passes `pe.cache` on.
    ARMS = (po.empirical_partial_fit!,)
    checked = Tuple{Method, Any, Int}[]
    routed = Tuple{Method, Any, Any}[]
    for f in (partial_fit!, ARMS...), m in methods(f)
        m.module === po || continue
        sig = Base.unwrap_unionall(m.sig)
        length(sig.parameters) >= 2 || continue
        T = sig.parameters[2]
        B = Base.unwrap_unionall(T)
        isa(B, DataType) && isstructtype(B) || continue
        fns = fieldnames(B)
        :cache in fns || continue
        i = findfirst(==(:cache), fns)
        # A `@concrete` struct records one type parameter per field, in field order, so the
        # `cache` field's position is the `cache` parameter's position. A struct that broke
        # that would make every narrowing below meaningless, so it is asserted, not assumed.
        @test length(B.parameters) == fieldcount(B)
        p = B.parameters[i]
        # A method on the estimator with no type parameter takes its state from the field.
        if isa(p, TypeVar) && p.ub === Any
            push!(routed, (m, B, f))
        elseif f === partial_fit!
            push!(checked, (m, B, i))
        end
    end

    # A census that matches nothing passes vacuously. Eleven families declare two methods
    # each, and three of them declare a refusal beside the fold.
    @test length(checked) >= 22

    @testset "$(Base.typename(B).name) at $(basename(String(m.file))):$(m.line)" for (m, B,
                                                                                      i) in
                                                                                     checked

        p = B.parameters[i]
        bound = isa(p, TypeVar) ? p.ub : p
        # The method reads a family state, so it must admit one, and `nothing` beside it:
        # a fold seeds its own state on the first call.
        @test bound <: po.Option{<:po.AbstractPartialFitState}
        # And it must refuse a buffer, so a wrapped estimator falls through to the generic
        # buffering method rather than reading a buffer as its own state.
        @test !(po.SampleBufferState <: bound)
    end

    # The positional argument of a method that takes the state of the estimator, or `nothing`.
    function state_slot(m::Method)
        P = Base.unwrap_unionall(m.sig).parameters
        return findfirst(j -> j > 2 &&
                              P[j] !== Any &&
                              P[j] !== Union{} &&
                              P[j] <: po.Option{<:po.AbstractPartialFitState} &&
                              !(Nothing <: P[j] && P[j] <: Nothing), eachindex(P))
    end
    @testset "$(Base.typename(B).name), state from the field, at $(basename(String(m.file))):$(m.line)" for (m,
                                                                                                             B,
                                                                                                             f) in
                                                                                                            routed

        j = state_slot(m)
        P = Base.unwrap_unionall(m.sig).parameters
        if isnothing(j)
            # The method passes `pe.cache` on, so its family has a refit arm that admits a
            # buffer: a method of the same estimator with a state argument that a
            # `SampleBufferState` meets.
            arms = filter(r -> r[2] === B && !isnothing(state_slot(r[1])), routed)
            @test any(r -> po.SampleBufferState <:
                           Base.unwrap_unionall(r[1].sig).parameters[state_slot(r[1])],
                      arms)
        elseif po.SampleBufferState <: P[j]
            # The refit arm: a buffer at the state argument reaches it, and no family arm
            # takes the buffer first.
            T = Tuple{(k == j ? po.SampleBufferState : Base.unwrap_unionall(P[k])
                       for k in eachindex(P) if k > 1)...}
            @test which(f, T) == m
        else
            # A family arm admits a state and refuses a buffer.
            @test P[j] <: po.Option{<:po.AbstractPartialFitState}
        end
    end
    # Every family that takes its state from the field is read: `EmpiricalPrior`.
    @test any(r -> r[2] === Base.unwrap_unionall(EmpiricalPrior), routed)
end
