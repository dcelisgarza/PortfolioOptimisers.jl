@windowed_estimator WindowedCoskewness <: AbstractCoskewnessEstimator begin
    ske::AbstractCoskewnessEstimator = Coskewness()
    noun = "Coskewness"
    forward = [coskewness(::MatNum; mean) => (:cskew, :cskewV)]
    doctest = """
    julia> WindowedCoskewness()
    WindowedCoskewness
         ske ┼ Coskewness
             │          me ┼ SimpleExpectedReturns
             │             │   w ┴ nothing
             │          mp ┼ MatrixProcessing
             │             │      pdm ┼ PositiveDefinite
             │             │          │      alg ┼ UnionAll: NearestCorrelationMatrix.Newton
             │             │          │   kwargs ┴ @NamedTuple{}: NamedTuple()
             │             │       dn ┼ nothing
             │             │       dt ┼ nothing
             │             │   custom ┼ nothing
             │             │    order ┴ NTuple{4, Symbol}: (:pdm, :dn, :dt, :custom)
             │   deviation ┼ FullDeviation()
             │           w ┼ nothing
             │       cache ┴ nothing
           w ┼ nothing
      window ┼ nothing
        rule ┴ RollingWindow()
    """
end
function effective_observation_count(ske::WindowedCoskewness, X::MatNum; mean = nothing,
                                     kwargs...)
    inner, Xw, iv, kw = windowed_preamble(ske.ske, ske.w, ske.window, X; kwargs...)
    return effective_observation_count(inner, Xw; mean = mean, iv = iv, kw...)
end
