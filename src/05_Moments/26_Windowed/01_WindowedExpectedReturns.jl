@windowed_estimator WindowedExpectedReturns <: AbstractExpectedReturnsEstimator begin
    me::AbstractExpectedReturnsEstimator = SimpleExpectedReturns()
    noun = "Expected returns"
    forward = [Statistics.mean(::MatNum) => :mu]
    doctest = """
    julia> WindowedExpectedReturns()
    WindowedExpectedReturns
          me ┼ SimpleExpectedReturns
             │   w ┴ nothing
           w ┼ nothing
      window ┼ nothing
        rule ┴ RollingWindow()
    """
end
function effective_observation_count(me::WindowedExpectedReturns, X::MatNum; kwargs...)
    inner, Xw, iv, kw = windowed_preamble(me.me, me.w, me.window, X; kwargs...)
    return effective_observation_count(inner, Xw; iv = iv, kw...)
end
function mean_with_count(me::WindowedExpectedReturns, X::MatNum, pnl::Option{<:AssetPanel};
                         dims::Int = 1, kwargs...)
    pnl = windowed_panel(pnl, get_window(me.window, X, dims), X, dims)
    inner, X, iv, kw = windowed_preamble(me.me, me.w, me.window, X; dims = dims, kwargs...)
    return mean_with_count(inner, X, pnl; dims = dims, iv = iv, kw...)
end
