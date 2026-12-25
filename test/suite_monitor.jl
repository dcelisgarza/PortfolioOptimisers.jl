#=
One line a minute with the free memory and the running test files (#3110, ADR 0003).

A hosted runner that starves for memory or processor time stops with no result, and the log names no
file. `test/runtests.jl` starts the monitor when it writes to a log.

ParallelTestRunner does not publish the running files. It calls its hook `test_worker(name)` in the
task that runs the file, and that task ends with the file, so a file runs while its task is not done.

This file is not a test: `test/runtests.jl` discovers only `test_*.jl`.
=#
module SuiteMonitor

"""
    Monitor()

The task of each test file that started. Pass [`note!`](@ref) as the `test_worker` of
`ParallelTestRunner.runtests`.
"""
struct Monitor
    tasks::Dict{String, Task}
    lock::ReentrantLock
end
Monitor() = Monitor(Dict{String, Task}(), ReentrantLock())

"""
    note!(m, name) -> nothing

Record that the current task runs `name`. The `nothing` tells ParallelTestRunner to take a worker of
its own pool.
"""
function note!(m::Monitor, name::AbstractString)
    @lock m.lock m.tasks[name] = current_task()
    return nothing
end

"""
    running(m) -> Vector{String}

The names whose task is not done.
"""
function running(m::Monitor)
    return @lock m.lock sort!([n for (n, t) in m.tasks if !(istaskdone(t))])
end

gib(bytes) = string(round(bytes / 2^30; digits = 1))

"""
    line(m; free, total, load) -> String

The line of the log.
"""
function line(m::Monitor; free = Sys.free_memory(), total = Sys.total_memory(),
              load = first(Sys.loadavg()))
    return "MONITOR free $(gib(free)) of $(gib(total)) GiB, load $(round(load; digits = 1)), " *
           "running: $(join(running(m), ", "))"
end

"""
    start(m, io; interval = 60) -> Timer

Write [`line`](@ref) to `io` every `interval` seconds, until the timer is closed.
"""
function start(m::Monitor, io::IO; interval::Real = 60)
    return Timer(interval; interval) do _
        println(io, line(m))
        return flush(io)
    end
end

end # module
