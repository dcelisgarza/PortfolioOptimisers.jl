using PortfolioOptimisers
using ParallelTestRunner
using Test: Test

#=
Tests run in parallel via ParallelTestRunner.jl: every `test_*.jl` file is
auto-discovered and executed in its own isolated worker module. Don't add
`include`s here — create a new `test_*.jl` file instead.

`init_code` runs in each test file's sandbox module before the file, so shared
setup (the common `using` core and `find_tol`) lives here once rather than being
duplicated per file. Files still `using` their own rare/heavy deps (StatsPlots,
GraphRecipes, Pajarito, HiGHS, SCS, Clustering, AverageShiftedHistograms, FLoops).
See docs/adr/0003-parallelise-test-suite.md.
=#
const init_code = quote
    using Test, PortfolioOptimisers
    using Logging
    using CSV, TimeSeries, DataFrames, StableRNGs, StatsBase, LinearAlgebra

    # `testdata(name)` and `exampledata(name)`, the paths of the files that the tests read. The
    # path is absolute, because `test/run_files.jl` evaluates this block with no source file.
    include(joinpath(pkgdir(PortfolioOptimisers), "test", "testdata.jl"))

    # Drop `@info` and `@warn` from the default logger, and keep `@error` and above.
    #
    # The suite deliberately drives the failure and fallback paths -- an unsolvable model, a
    # variable outside the universe, a view that matches no asset -- so those records are the
    # expected output of a passing run, not a signal. On CI they were about a third of the
    # job log, which buries the one line a reader is looking for.
    #
    # This is safe for every test that asserts on a log record: `@test_logs` and
    # `with_logger` install their own logger for the duration of the block, so they still see
    # everything. A test that needs the default logger loud can wrap its body in
    # `with_logger(ConsoleLogger(stderr, Logging.Debug))`.
    global_logger(ConsoleLogger(stderr, Logging.Error))

    # Headless GR for plotting tests; respect an externally set value.
    ENV["GKSwstype"] = get(ENV, "GKSwstype", "100")

    # Suggests the tightest passing rtol/atol for a failing comparison. Debug aid.
    function find_tol(a1, a2; name1 = :lhs, name2 = :rhs)
        for rtol in
            [1e-10, 5e-10, 1e-9, 5e-9, 1e-8, 5e-8, 1e-7, 5e-7, 1e-6, 5e-6, 1e-5, 5e-5, 1e-4,
             5e-4, 1e-3, 5e-3, 1e-2, 5e-2, 1e-1, 2.5e-1, 5e-1, 1e0, 1.1e0, 1.2e0, 1.3e0,
             1.4e0, 1.5e0, 1.6e0, 1.7e0, 1.8e0, 1.9e0, 2e0, 2.5e0]
            if isapprox(a1, a2; rtol = rtol)
                println("isapprox($name1, $name2, rtol = $(rtol))")
                break
            end
        end
        for atol in
            [1e-10, 5e-10, 1e-9, 5e-9, 1e-8, 5e-8, 1e-7, 5e-7, 1e-6, 5e-6, 1e-5, 5e-5, 1e-4,
             5e-4, 1e-3, 5e-3, 1e-2, 5e-2, 1e-1, 2.5e-1, 5e-1, 1e0, 1.1e0, 1.2e0, 1.3e0,
             1.4e0, 1.5e0, 1.6e0, 1.7e0, 1.8e0, 1.9e0, 2e0, 2.5e0]
            if isapprox(a1, a2; atol = atol)
                println("isapprox($name1, $name2, atol = $(atol))")
                break
            end
        end
    end
end

# Discover only `test_*.jl` as test files. Other `.jl` files (e.g. `test18_setup.jl`,
# shared fixtures `include`d by split files) are intentionally excluded from the run.
testsuite = find_tests(@__DIR__)
filter!(kv -> startswith(basename(first(kv)), "test_"), testsuite)

# Each job of CI runs one part of the suite, `--part=<k>-of-<n>` (#3110). `test/suite_parts.jl` says
# which files a part holds. A run with no `--part`, as `Pkg.test()` starts it, runs every file.
include(joinpath(@__DIR__, "suite_parts.jl"))
include(joinpath(@__DIR__, "suite_monitor.jl"))
args = parse_args(ARGS; custom = ["part"])
part = args.custom["part"]
if part !== nothing
    println(SuiteParts.keep_part!(testsuite, string(something(part))))
end

# A failure that a row of `test/known_red.toml` covers does not turn the run red, so a new red
# behind a known one stays visible (#1781). `test/known_red.jl` explains the filter. A terminal
# keeps the live status lines of the runner, which it draws only on a `TTY`, and the old verdict.
include(joinpath(@__DIR__, "known_red.jl"))
if stdout isa Base.TTY
    runtests(PortfolioOptimisers, args; init_code, testsuite)
else
    buffer = IOBuffer()
    io = IOContext(KnownRedRows.Tee(stdout, buffer), :color => get(stdout, :color, false))
    # The log of a part gets a line a minute with the free memory and the running files. The line
    # goes to `stdout` and not through the tee, because `KnownRedRows` reads what the tee holds.
    monitor = SuiteMonitor.Monitor()
    timer = part === nothing ? nothing : SuiteMonitor.start(monitor, stdout)
    try
        runtests(PortfolioOptimisers, args; init_code, testsuite, stdout = io,
                 test_worker = name -> SuiteMonitor.note!(monitor, name))
    catch e
        if !(e isa Test.FallbackTestSetException)
            rethrow()
        end
        lines, green = KnownRedRows.verdict(String(take!(buffer)), KnownRedRows.known_red())
        foreach(println, lines)
        if !(green)
            rethrow()
        end
    finally
        if timer !== nothing
            close(timer)
        end
    end
end
