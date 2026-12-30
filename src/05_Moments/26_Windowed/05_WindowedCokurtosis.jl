@windowed_estimator WindowedCokurtosis <: AbstractCokurtosisEstimator begin
    kte::AbstractCokurtosisEstimator = Cokurtosis()
    noun = "Cokurtosis"
    forward = [cokurtosis(::MatNum; mean) => :ckurt]
    doctest = """
    julia> WindowedCokurtosis()
    WindowedCokurtosis
         kte ┼ Cokurtosis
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
function effective_observation_count(kte::WindowedCokurtosis, X::MatNum; mean = nothing,
                                     kwargs...)
    inner, Xw, iv, kw = windowed_preamble(kte.kte, kte.w, kte.window, X; kwargs...)
    return effective_observation_count(inner, Xw; mean = mean, iv = iv, kw...)
end
