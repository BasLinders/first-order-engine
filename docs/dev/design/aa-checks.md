# A/A checks and unit-level integrity (roadmap items A7 and A8)

Status: decided 2026-12-30; decisions in §9. **All work packages (§8) are implemented**:
`analyze(validate_only=True)`, `check_units`, `check_unit_counts` with the GA4 query, and `aa_check`.
Settled during implementation of `check_units`:

- **An exact test for few missing outcomes.** With 20,000 and 1,000 units and 2 to 10 missing values
  expected, the chi-square test rejects 2.4–3.9% at its nominal 1%, too much for a flag that gates.
  When an expected count is below 5, Boschloo's exact test of each arm against the rest replaces it
  (Bonferroni with three or more arms).
- **Boschloo's test rather than Fisher's.** Both hold 1%. Fisher's is further below it, and finds
  fewer real faults. Exact size and power at 1%, by enumeration:

  | Units | Missing, expected | Size, Fisher / Boschloo | Power at 8 times the rate in the smaller arm |
  |---|---|---|---|
  | 2,000 / 2,000 | 10 | 0.3% / 0.6% | 34.8% / 44.7% |
  | 20,000 / 1,000 | 10 | 0.3% / 0.8% | 41.7% / 52.1% |
  | 2,000 / 500 | 10 | 0.4% / 0.7% | 67.7% / 73.3% |

  `BoschlooEngine` takes at most 1,000 visitors per arm by default. Here the events are few and
  the arms large, so `foe.stats.boschloo_rare` sums only over counts that can occur, with the common
  rate in a 99.99% confidence interval and 0.0001 added to the p-value (Berger & Boos 1994).
- **Units in several arms are left out of the missing-outcome test**, as their arm is not clear.
- **An outcome column must be one where missing means unknown.** Revenue after a left join is missing
  for users without an order, and there the test would report a real effect as a fault.
- **What counts cannot tell is None**, not 0: rows, repeated units and missing ids.
- **The GA4 query** returns the variants as a JSON array in text, because not every warehouse groups
  by an array. A device or country filter takes the user's first exposure, as the exports do. It
  was run in DuckDB, translated, on a made-up GA4 table with 24 settings, against a plain count.
- **Placeholder ids** ("undefined" on thousands of rows) are not guessed at: `largest_unit_rows`
  shows them.

Settled during implementation of `aa_check`:

- **Totals per unit.** A unit's value is the sum over its rows. A metric whose every total is 0 or 1
  takes the score test, any other `mean_test_from_sums` with its own choice of route.
- **The caller says what a missing value means.** In a metric named in `zero_if_missing` nothing
  happened, and it counts as 0. In the others the value is unknown: the metric is checked for values
  missing more often in one arm, and the unit is left out of that metric's test.
- **Units in several arms are left out** of the SRM check and the metrics, as their arm is not clear.
  If units are assigned anew on a second visit and the split is unequal, leaving them out can itself
  cause a mismatch.
- **One family for Holm**: every metric and challenger. The intervals are at alpha divided by their
  number, so they hold together.
- **The smallest detectable loss** follows from the noncentrality of the chi-square test. Without a
  share L of its units, an arm with planned share q gives λ = N q (1 − q) (L / (1 − qL))². The result
  states the largest L over the arms.
- **`resample_per="row"`** tests the rows as if independent, while units are still assigned with all
  their rows. It shows what a wrong unit of analysis costs (§5.1).

Rates of the whole function, 4,000 simulated tests of 4,000 users each with three metrics
(`tests/calibration/test_aa_check_rates.py`):

| Setup | Problem found | A metric differs |
|---|---|---|
| correct, two arms | 2.0% | 4.3% |
| correct, three arms | 1.6% | 4.4% |
| correct, split 1:4 | 1.9% | 4.4% |
| orders of one arm sent twice | 1.9% | 71.9% |
| four users in both arms | 100% | not gated |

`problem_found` has two tests at 1% each, so up to 2% is expected. A loss equal to the stated smallest
detectable loss was found in 79.3% of the tests, against the 80% it is defined by.

## 1. Goal

Before a team trusts a testing setup it wants to know three things:

1. **Is the tool implemented correctly?** Users are assigned in the planned shares, each user sees
   one variant, and nothing is lost or counted twice.
2. **Were the arms alike to begin with?** The assignment did not favour one kind of user.
3. **Does the test keep its error rate on this metric?** Published rates are for simulated spend; a
   shop's own revenue has its own tail, its own repeat buyers and its own unit of analysis.

A live A/A test answers the first, data from before the experiment the second, and resampling the
third. FOE has the SRM check but nothing on user rows, so a user who saw both variants is
invisible: the extraction keeps the first exposure and says nothing.

## 2. What is checked, on which data

| | Live A/A test | Pre-period data |
|---|---|---|
| Source | two identical variants run by the tool, which pushes the experiment ID and variant as for any experiment | the users of a real experiment, with what they did before it |
| Finds | wrong shares, users in two variants, lost or doubled tracking, a redirect that slows one arm | arms that differed at the start |
| Misses | faults that the A/A setup does not share with later experiments | everything that goes wrong after the start |
| Resampling | yes | yes |

FOE does not assign users or push an ID: the tool does. An A/A experiment is then extracted like any
other, on its variant strings, so FOE needs nothing new to read one.

Both columns run the same computation. A difference in revenue between the arms is a failed A/A test
in the first and an imbalance in the second. So one function serves both, and the caller says which
data it holds, for the wording of the conclusion only.

## 3. Interface

```python
check = check_units(rows, unit_col="user_id", variant_col="variant", outcome_cols=["revenue"])

aa = aa_check(
    rows,                          # one row per user, or per order with unit_col
    variant_col="variant",
    metrics=["revenue", "converted"],
    unit_col="user_id",
    expected_split=[1, 1],
    period="experiment",           # or "pre_period"
    zero_if_missing=["revenue"],   # no order: 0, not unknown
    resamples=2000, seed=1,        # resamples=0 (default): no resampling
)
```

`aa_check` runs four parts and returns them in one `AACheck` model:

1. **Unit integrity**: `check_units` (§4).
2. **SRM**: `SRMEngine`, on units, at its level of 0.01.
3. **Metrics**: each metric's arms compared by FOE's own fixed test: the score test for a 0/1
   metric, `mean_test_from_sums` otherwise. Holm over the metrics and challengers.
4. **Resampling**, on request (§5).

`check_units` is public on its own, for the rows of any experiment.

## 4. Unit-level integrity (A8)

| Finding | Meaning | Reported | Flag |
|---|---|---|---|
| cross-arm units | a unit appears in two or more arms | number, share, and the share per arm | `cross_arm_units` |
| duplicate units | a unit has several rows in one arm where one was expected | number and share | `duplicate_units` |
| blank unit ids | rows without an id, which cannot be assigned to anyone | number and share per arm | `blank_unit_ids` |
| blank outcomes | the share of units with a missing outcome differs between arms | 2×K chi-square or exact p-value per outcome | `blank_outcome_imbalance` |

- **A cross-arm unit is a fault in an A/A test and common in practice elsewhere**: a cleared cookie,
  a changed split or a second device can cause it. It dilutes the effect: with a share c of the
  units exposed to both, analysed by their first variant, up to that share of the effect is lost.
  FOE reports the number and removes no one, because removing them can itself bias the arms.
- **Duplicate rows are expected in order data.** The flag is raised only when the caller says that
  there is one row per unit (`one_row_per_unit=True`).
- **Missing outcomes that differ between arms** mean that the arms are no longer comparable, however
  small the share, so this one gates the result, as SRM does.

### 4.1 Any source of data

`check_units` reads a DataFrame with a unit, a variant and outcomes under names the caller gives. It
does not know which analytics tool or warehouse the rows are from.

Rows are not always practical: a large site would download every user to count a few. So the counts
have a neutral form too, `VariantsSeen`: a combination of variants and its number of units, one record
per combination. `check_units` reports it, and work package 3 adds a function that takes it. Any
warehouse can compute it with one grouped query, and everything after the query is shared. A new
source needs a query with this result and nothing else in FOE.

### 4.2 The query for GA4 in BigQuery

GA4 is the source FOE extracts from today, so its query comes first. The experiment queries number each user's exposures and keep the first. A new, separate query counts
the users per set of variants seen: users of A only, B only, and both. It is
separate so that the columns of the existing exports do not change and nobody pays for a second scan
unasked. It returns `VariantsSeen` records and no GA4 names. `analyze()` takes counts and cannot see any of this; the query's result is what a caller
with counts uses.

## 5. Resampling

The arm labels are ignored. All units are assigned again at random in the planned shares, many
times, and the test runs on each reassignment. Every difference is then chance, so the share of
rejections estimates the test's false-positive rate on this metric. A unit is reassigned with all its
rows, so repeat buyers stay together.

### 5.1 Does one dataset show the true rate?

Welch's test of revenue per visitor at a nominal 5%, 5% buyers. "True" is the rate over fresh
datasets (4,000, or 2,000 at 200,000 visitors: a standard error of 0.3–0.6 points). "Resampled" is the
rate over 2,000 reassignments of one dataset: the mean and the range over 12 datasets.

| Spend | Visitors | Split | True | Resampled, mean | Range |
|---|---|---|---|---|---|
| lognormal σ 1 | 4,000 | 1:1 | 4.5% | 4.6% | 3.5–5.3% |
| | 4,000 | 1:4 | 7.3% | 6.6% | 5.9–7.4% |
| | 20,000 | 1:1 | 4.8% | 5.0% | 4.0–5.9% |
| | 20,000 | 1:4 | 5.8% | 5.4% | 4.6–6.2% |
| | 200,000 | 1:1 | 4.6% | 5.3% | 4.7–5.9% |
| | 200,000 | 1:4 | 5.8% | 5.1% | 3.8–6.1% |
| lognormal σ 1.5 | 4,000 | 1:1 | 3.7% | 4.1% | 0.4–5.9% |
| | 4,000 | 1:4 | 8.0% | 7.2% | 2.3–10.0% |
| | 20,000 | 1:1 | 4.2% | 4.5% | 3.8–5.1% |
| | 20,000 | 1:4 | 6.7% | 6.9% | 5.6–9.0% |
| | 200,000 | 1:1 | 4.6% | 5.0% | 4.4–5.4% |
| | 200,000 | 1:4 | 5.9% | 5.5% | 4.2–6.9% |
| Lomax ξ 0.4 | 4,000 | 1:1 | 4.2% | 4.9% | 4.4–5.8% |
| | 4,000 | 1:4 | 7.7% | 7.1% | 6.0–8.6% |
| | 20,000 | 1:1 | 5.0% | 4.9% | 3.7–5.3% |
| | 20,000 | 1:4 | 6.4% | 6.2% | 5.3–7.4% |
| | 200,000 | 1:1 | 5.1% | 4.8% | 3.4–5.8% |
| | 200,000 | 1:4 | 5.6% | 5.1% | 4.4–6.2% |

- **The mean over datasets is within 0.8 points of the true rate**, and an unequal split's excess
  shows. One dataset with a few hundred buyers and a heavy tail can be far off: 0.4–5.9% at σ 1.5.
- **It finds a wrong unit of analysis.** Orders of 2,000 users, reassigned by user but tested as
  independent rows, reject in 22.7% (20.0–25.2% over 12 datasets).

### 5.2 What it cannot show

- **Arms whose tails differ.** Every reassignment draws both arms from the same users. The error
  that appears when a change alters the shape of spend (up to 10.6% with equal arms for the
  group-sequential test) is not in it.
- **Anything about the tool.** The labels are ignored, so a good rate says that the test suits the
  metric, not that the setup is right.
- **A small deviation.** The rate has a Monte Carlo error: at 2,000 reassignments a standard error
  of 0.5 points at 5%. The result carries the Wilson interval, and the exact binomial test
  against alpha is of the rate on this dataset.

### 5.3 Cost

2,000 reassignments of 200,000 visitors take 0.3 s with Welch's test, on sums, as only the visitors
with a non-zero total are drawn one by one. The lognormal route draws a Monte Carlo sample per
test, about 20 ms, so 2,000 take about 40 s. The first version therefore resamples Welch's test for a mean and the score
test for a rate, and the result names the test.

## 6. Reading a live A/A test

- **One test says little about the error rate.** A correct setup shows a significant difference in 5%
  of A/A tests per metric. The result says so whenever a metric differs.
- **No difference is not proof.** The SRM check has power only against losses that are large for the
  sample. With two equal arms, at 0.01 and 80% power:

  | Share of one arm's users lost | Visitors needed, both arms |
  |---|---|
  | 5% | 18,000 |
  | 2% | 114,000 |
  | 1% | 462,000 |

  `aa_check` reports the smallest loss that its sample would have found with 80% power, so that
  "no mismatch" is read with its limit.
- **The checks on assignment are the stronger evidence.** A user in both variants, or the wrong
  shares, points at the setup directly; a difference in revenue may be chance.

## 7. The conclusion

`AACheck.status` has three values:

| Status | When | Reading |
|---|---|---|
| `problem_found` | SRM, or blank outcomes that differ between arms, or in a live test any cross-arm unit | fix the setup and repeat |
| `difference_found` | none of these, but a metric differs after Holm | chance in 5% of correct setups; repeat before acting |
| `no_problem_found` | otherwise | with the smallest loss that would have been found |

The resampled rate does not change the status: it is about the test, not the setup. It is flagged
separately when its exact binomial test rejects at 0.01 and the rate is above alpha.

## 8. Work packages

1. `analyze(validate_only=True)`: ☑, before this note. The analysis runs and its outcomes are left out,
   because some input is refused only by an engine, a guardrail or the ROPE.
2. `check_units` and its flags: ☑.
3. The check from `VariantsSeen` counts, and the GA4 query that supplies them: ☑.
4. `aa_check`, with resampling: ☑.

**Validation**: the integrity counts against a plain pandas version on random data; false alarms of
the whole `aa_check` on correct setups, and its power on simulated faults (lost users, users in two
arms, doubled orders), as a calibration module of a few minutes; the resampled rate against §5.1; an
R notebook for the chi-square, Boschloo, Wilson and exact binomial values.

## 9. Decisions

1. **One function for live and pre-period data** (§2). Alternative: two functions with the same
   content.
2. **`check_units` is separate and `analyze()` stays on counts** (§3). Alternative: row input in
   `analyze()`, a second way to give it data.
3. **Cross-arm units are reported and flagged as diagnostic, and never removed** (§4); only in a
   live A/A test do they decide the status. Alternative: a gating flag above a fixed share, for
   which there is no natural value.
4. **Blank outcomes that differ between arms gate the result**, at the SRM level of 0.01 (§4).
5. **A separate extraction query** (§4.2). Alternative: a column in the existing exports, which
   changes them for every user.
6. **The checks do not depend on the source** (§4.1): rows under the caller's column names, or counts
   in a neutral form. GA4 is the first source, and others are to follow.
7. **Resampling is off by default**, with 2,000 reassignments when asked for as the documented choice,
   on Welch's test and the score test (§5).
8. **Three statuses**, with a metric's difference kept apart from a fault in the setup (§7).
   Alternative: pass or fail, which would fail 5% of the correct setups.
