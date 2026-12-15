# rspool

One set of worker threads that several libraries share, and parallel sections that go exactly as wide as their work is worth on them.

A host lends a pool once; every parallel section in the code it calls, whatever library it lives in, runs on that pool. How many threads a section takes is decided per section and per machine: the caller's estimate of its work (ops at a constant cost per op, `Rate`, or ns, `Work`) against **what a section costs** the pool on `k` threads, measured when the pool starts (`Dispatch`). A section goes as wide as that model makes it shortest, if that saves a fixed fraction of its serial time (`GAIN`).

A section that is not worth a second thread runs on the calling thread without touching the pool. A section on `k` threads leaves its pieces' own sections their share of the pool, so nesting never oversubscribes it. Results never depend on how a section was scheduled.

![Four threads give the shortest estimated time for one section. Two concurrent outer pieces each have a share of two threads.](figures/sections.svg)

The outer pieces A and B each run a nested section with four 3-microsecond tasks. With `Dispatch::assumed(4)`, one section takes an estimated 8 microseconds alone or 9 microseconds alongside the other. Both estimates exclude the outer dispatch.

Without a lent pool, sections run serially. Time comes from the clock of rsprobe; on targets without a clock (wasm32) and without a host clock, nothing is timed.

Long work that must not hold up the sections (a compile, say) runs as background jobs on threads of their own (`rspool::background`).

A task carries its issuer's [rsprobe](https://github.com/milanofthe/rsprobe) scope, and every section counts its width there at level DEBUG, and on `Workers` the caller's wait for its helpers.
rspool depends on rsprobe without features; a binary that wants a record enables `rsprobe/on` itself.

## License

MIT
