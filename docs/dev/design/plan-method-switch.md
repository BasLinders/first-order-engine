# A method switched after stopping early (roadmap item C1.19)

Status: **implemented 2026-12-19**; decisions in §8.

The analysis plan (C1.2, [design note](analysis-plan.md)) holds a fixed or exact primary at
`continue_collecting_data` when the analysis comes before the planned sample (decision 9), and
keeps every other plan deviation diagnostic (decision 6). Each rule is sound alone, but together
they leave a path open. Stop a fixed-horizon plan early and run another method: the method
switch is only a caveat, and the early stop holds only a fixed or exact primary. The other
method's action stands, including `ship`. This is the path pre-registration exists to block: a
method chosen after the data, at a sample the plan did not allow.

## 1. Finding

One challenger, 10,000 visitors and 300 against 420 conversions per arm (20,000 of 40,000 planned
visitors), `analyze(..., plan=..., method=..., recommend=True)`:

| Planned | Used | Flags | Action |
|---|---|---|---|
| fixed | fixed | `stopped_before_plan` | `continue_collecting_data` |
| fixed | bayesian | `method_changed`, `stopped_before_plan` | **ship** |
| fixed | sequential (mSPRT, τ = 10⁻³, four looks) | `method_changed` | **ship** |
| fixed | group_sequential (80,000 visitors, four looks) | `method_changed` | **ship** |
| exact | bayesian, sequential, group_sequential | as for fixed | **ship** |
| bayesian | fixed | `method_changed`, `stopped_before_plan` | `continue_collecting_data` |
| bayesian | bayesian | `stopped_before_plan` | ship (decision 9: Bayesian keeps its action) |
| bayesian | sequential, group_sequential | `method_changed` | ship |

The exact test itself was not run at this size (Boschloo's limit of 1,000 visitors per arm); its
rule is the fixed test's. The finding is wider than the Bayesian switch:

1. **The hold follows the method used, not the method planned.** `recommend` holds only when the
   result's own method is fixed or exact (`foe/analysis/recommend.py`).
2. **A switch to a sequential method is not flagged as an early stop at all.** `check` raises
   `stopped_before_plan` only when the method used is fixed, exact or Bayesian
   (`foe/analysis/plan.py`, `method in FIXED_HORIZON`). A sequential method is built to stop
   early, but only when it was planned: its τ, cap or horizon chosen after the data is not one.

### 1.1 What the switch does to the error rate

The strategy: plan the fixed test at 20,000 visitors per arm (base rate 3%, equal rates, so every
`ship` is a false positive), look at 10,000 per arm with the Bayesian method, ship if it says
ship, otherwise run the planned fixed test at 20,000. 10,000 simulated experiments through
`analyze` (`recommend=True`), seeded:

| Strategy | Share that ships | MC SE |
|---|---|---|
| plan followed: fixed test at 20,000 per arm | 2.6% | 0.16% |
| Bayesian at 10,000 per arm alone | 4.8% | 0.21% |
| switch at 10,000 if Bayesian ships, else the fixed test at 20,000 | **6.1%** | 0.24% |

The plan promised 2.6%: the fixed two-sided test at 5% ships on the upper tail. The switch more
than doubles it. It also exceeds what either method gives alone at a single analysis.

At the full sample (another 10,000 experiments), the fixed test ships 2.4% (MC SE 0.15%) and the
Bayesian method 5.1% (0.22%). Shipping if either ships also gives 5.1%: in these experiments
every fixed `ship` was also a Bayesian `ship`. A switch at the planned sample therefore trades the
plan's level for the Bayesian rule's 5%. That is a deviation from the plan, and decision 6 keeps
it diagnostic (§5).

## 2. Fix

Decide the hold by the plan, not by the call:

1. **`stopped_before_plan`** is raised when the analysed visitors are fewer than
   `planned_visitors` and either the planned or the used method is fixed, exact or Bayesian. That
   makes the flag appear on a sequential switch. The visitors are the arms' totals at the last
   look, the same count `analyze()` passes now.
2. **The hold** in `recommend`: when `stopped_before_plan` is raised and the plan's method or the
   used method is fixed or exact, every challenger is `continue_collecting_data`, whatever method
   produced the result. The rationale names the planned method, the method used and the
   visitors, then the used method's reading: "b: the plan's fixed test is valid only at its
   planned sample (20,000 of the planned 40,000 visitors), and a bayesian analysis chosen after
   the data does not change that; keep collecting data and analyse at the planned sample with
   the planned method. The bayesian result, for the record: P(beat control) > 99.9%, at least
   the level 0.95." A Bayesian plan run as a fixed or exact test names the plan's method in the
   fixed rule's sentence.
3. **Unchanged:**
   - a Bayesian plan run as Bayesian keeps its action (decision 9);
   - `method_changed` stays diagnostic (decision 6);
   - results without a plan, and results that follow it, get the same actions as now.

`recommend` reads the planned method from `result.plan_check.plan`, so it stays a pure function
of the result, also of one read back from JSON. The rule changes, so `rule_version` becomes "3".

The fix fits decision 6: the hold comes from stopping before the plan, which is what decision 9
acts on, not from the switch. It extends decision 9 from the method used to the method planned.
That is what pre-registration asks of a fixed-horizon plan: its error rate holds only at the
planned sample.

## 3. Paths after the fix

| Planned | Used | Early | Action |
|---|---|---|---|
| fixed or exact | any | yes | `continue_collecting_data` |
| fixed or exact | any | no | the used method's rule, `method_changed` a caveat |
| bayesian | fixed or exact | yes | `continue_collecting_data` (as now) |
| bayesian | bayesian, sequential, group_sequential | yes | the used method's rule, `stopped_before_plan` (and `method_changed`) caveats |
| sequential, group_sequential | any | — | no `planned_visitors` in the plan; unchanged |

The Bayesian rows follow decision 9: a Bayesian primary keeps its action when stopped early. A
Bayesian plan run as a sequential method at an early stop now carries `stopped_before_plan`,
which it did not before (fix 1), and keeps its action, as a Bayesian plan does.

## 4. Edge cases

- **A harmful challenger at an early stop.** A switched sequential method can say
  `stop_and_rollback`. The hold makes it `continue_collecting_data`, as the fixed rule already
  does with a significant lower rate at an early stop. The rationale keeps the evidence, and
  rolling back stays the caller's decision (A2: the action is advice). See decision 4.
- **Several challengers:** the hold applies to every challenger, as it does now.
- **A plan with `planned_visitors` above the visitors and a `look_id`:** both rules give
  `continue_collecting_data`; the rationale gives the `look_id` sentence, which `recommend`
  checks first, as now.
- **Results from before this change** read back from JSON carry `rule_version` "2"; `recommend`
  on them applies rule "3".

## 5. What this does not fix

A method switched at or after the planned sample is still only `method_changed` (decision 6).
Choosing between two methods after the data raises false positives too: from 2.4% to 5.1% at the
full sample (§1.1).
That is a deviation from the plan, not an invalid sample, and decision 6 keeps it diagnostic.
The fix closes the early-stop path, where the planned test is not valid at all.

## 6. Output changes

- `stopped_before_plan` also on a sequential or group-sequential result when the plan is fixed,
  exact or Bayesian and the visitors are fewer than planned.
- `recommend`: the hold of §2; the rationale sentence names the planned and the used method when
  they differ; `rule_version` "3".
- `docs/risk-flags.md`: the `stopped_before_plan` row ("same (fixed, exact, bayesian)") names
  the planned method; `method_changed` unchanged.
- Fragment `plan-method-switch.changed.md` (a different action for the same call).
- No new field or flag; `schema_version` unchanged.

## 7. Tests

- Every row of §3's table in `tests/test_analysis_plan.py`, the action and the flags.
- The rationale names both methods when they differ, and the visitors.
- `rule_version` "3"; the same call without a plan gets the action it gets now.
- A result read back from JSON gets the same recommendation.
- The §1.1 simulation is evidence for this note, not a test (it takes about 3 minutes).

## 8. Decisions

Each decision states what was chosen and why; the alternative follows.

1. **The hold follows the planned method** (§2, fix 2): a fixed or exact plan stopped early is
   held whatever method ran. Alternatives:
   - hold only when `method_changed` and `stopped_before_plan` occur together, which is the
     same set of results described by the symptom rather than the cause;
   - make `method_changed` gating, which decision 6 rejects: the data are fine, and
     `investigate_data_quality` is the wrong action.
2. **`stopped_before_plan` by the planned method too** (§2, fix 1), so that a switch to a
   sequential method at an early stop is flagged and held. Alternative: hold sequential switches
   without the flag, from `method_changed` and the visitor count. The flag is then missing from a
   result that needs it.
3. **A Bayesian plan keeps decision 9:** stopped early, it keeps the action of the method used
   unless that method is fixed or exact. Alternative: hold every early stop of a plan with
   `planned_visitors`, Bayesian plans too. That reverses decision 9's Bayesian half. The C1.2
   note (§6) records that the Bayesian rules are calibrated at a fixed sample, so an early stop
   moves their error rates too; this item does not reopen that choice.
4. **The hold covers a harmful challenger too:** `stop_and_rollback` from a switched sequential
   method at an early stop becomes `continue_collecting_data`, as the fixed rule does with harm.
   Alternative: let `stop_and_rollback` through the hold, so a harm signal is never held back.
   That is safer for users, but it reopens the switch for harm claims.
5. **`rule_version` "3"**, released as a change in behaviour (`changed` fragment), not a fix.
   Alternative: a `fixed` fragment, since the old behaviour defeats the plan's purpose.
