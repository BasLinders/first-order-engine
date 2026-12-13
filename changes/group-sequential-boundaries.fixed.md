# group-sequential boundaries

`GSDEngine.process_test_trajectory` overstated significance. Each look was tested at the
cumulative alpha spent so far, which counts the early alpha again at every later look. At a
nominal 5% the false-positive rate was 5.9% (O'Brien–Fleming-type) and 9.0% (Pocock-type) with
four looks, and 7.9% and 14.9% with 28 daily looks. Each look's boundary now spends only the
alpha added since the previous look, given that no earlier look crossed, so the rate is 5% however
many looks there are.

**What changes for the same call:**

- `marginal_z_bound` is the corrected boundary. It is unchanged at the first look; later looks
  need a larger |z|.
- The two-sided O'Brien–Fleming-type spending is now the published two-sided form: the one-sided
  function at alpha / 2 on each side. It spends less early (0.0031 instead of 0.0056 by half the
  information) and changes the first look's boundary too. Pocock-type spending is unchanged.
- With more than one challenger, each is tested at the Šidák level 1 − (1 − alpha)^(1/m), as in
  the fixed-horizon engine. Before, each was tested at the full alpha (12.4% family-wise
  false positives with three challengers).
- `status` is final: once a look is `significant`, later rows stay `significant`. The first row
  that reaches `max_visitors` is the final look; later rows repeat it.
- A row whose information grew by less than 0.1% since the last look is not a new look and
  repeats the last look's values. Cumulative counts that decrease now raise `ValueError`.

Re-run any group-sequential analysis whose conclusion matters: a `significant` from an earlier
release may not hold.
