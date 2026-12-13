# seeded Bayesian draws

`run_probability_analysis` now draws from a generator of its own for each call, seeded with the
call's `seed`. Without a `seed`, it first draws one from the engine's generator. An engine created
with a seed is still deterministic over a sequence of calls, but its numbers differ from earlier
releases: re-pin any exact Bayesian values you compare against a fixed seed. Before, a seed
reproduced only the first call on an engine.
