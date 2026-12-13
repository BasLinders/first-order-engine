# mSPRT futility conclusion no longer rules out smaller effects

`SequentialEngine.generate_sequential_conclusion` said a variant that crossed the lower
(futility) boundary was "highly unlikely to result in a positive impact". The boundary does not
support that: it means the data favour no difference over a difference of the size the test was
set up to detect (the MDE). In simulation, with a true gain of a quarter of the MDE, up to 40% of
tests stop at this boundary first. The text now says that a smaller effect is not ruled out.

The status code `loser` and the boundary itself are unchanged. Callers that match on the old
sentence should match on the `Futility Reached` prefix or on the status instead.

The mSPRT's false-positive rate is now checked on every build: across 180 settings (base rates
1–20%, 20 to 2,000 visitors a day, 14 and 56 daily looks, uneven splits, three challengers,
one-sample tests) it stays at or below 2.3% at a nominal 5%.
