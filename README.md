# First Order Engine

**First Order Engine (FOE)** is an inference engine for A/B/n testing, causal inference and hypothesis testing. It aims to be best in class by being trustworthy first: every number is calibrated, validated against an independent implementation, comes with diagnostics that gate the conclusion, and is honest about its uncertainty. Frequentist, Bayesian and sequential methods return one result contract that people and automated callers can both act on. What is built and what is planned is in the [roadmap](https://baslinders.github.io/first-order-engine/dev/roadmap/).

By default, FOE is a pure **Python library** that you import and call from your own code. Loading data, storing results, and providing infrastructure are the responsibility of the calling application. The one deliberate exception is `foe.data` (see [Data Extraction](#data-extraction-opt-in) below) — isolated, opt-in, and never imported by any stats engine.

**Documentation:** [baslinders.github.io/first-order-engine](https://baslinders.github.io/first-order-engine/), with the API reference, the [risk flags](https://baslinders.github.io/first-order-engine/risk-flags/), the [stability promises and JSON encoding](https://baslinders.github.io/first-order-engine/stability/), and the [changelog](https://baslinders.github.io/first-order-engine/changelog/).

---

## The Anatomy of the Name

* **First Order:** Refers to **First-Order Logic** and **First-Order Principles**. It signifies that the engine performs foundational, predicate-based reasoning on raw data, stripping away marketing noise to find the fundamental mathematical truth of an effect.
* **Engine:** Built for **Stateless Automation and Scale**. A high-performance computational layer designed to replace fragile spreadsheets with rigorous, repeatable, platform-agnostic code.

---

## How FOE Is Used

FOE is distributed as a library. Install it pinned to a release tag and call the engines like any other Python package. The calling application supplies the input data and handles the results. The stats engines (`foe.frequentist`, `foe.bayesian`, `foe.sequential`, etc.) are independent of the data source. For data in BigQuery/GA4, the optional `foe.data.DataEngine` converts it into the format the engines accept; no engine depends on it.

```bash
pip install git+https://github.com/BasLinders/first-order-engine.git@v3.10.0
```

```mermaid
graph LR
    subgraph "Caller (app, pipeline, notebook)"
        SRC[(Data source)] --> T[Counts or row-level data]
        T --> FOE
        FOE -->|models / JSON| OUT[Report, dashboard, decision]
    end

    subgraph "first-order-engine (this repo)"
        FOE[foe.analyze\nfoe.frequentist\nfoe.bayesian\nfoe.sequential\n...]
    end
```

That way FOE fits into any platform: a Streamlit dashboard (its main consumer is one), a Django
app, a scheduled pipeline or a Jupyter notebook. Every result is a Pydantic model that serializes
to JSON with a published schema, so results can also cross a network boundary. The
[`first-order-pipeline`](https://github.com/BasLinders/first-order-pipeline) repository, an
earlier ETL design from BigQuery to Airtable, is not in use and does not import FOE.

---

## Repository Structure

```text
first-order-engine/
│
├── pyproject.toml               # Build config, dependencies, pytest & coverage settings
├── README.md
├── CHANGELOG.md
├── mkdocs.yml                   # Documentation site (built with zensical)
├── .flake8
├── .github/
│   └── workflows/
│       ├── test.yml             # Lint, unit tests on Python 3.11–3.14, minimum versions, calibration
│       ├── pull-request.yml     # Conventional PR title and a changelog fragment
│       └── docs.yml             # Builds and publishes the documentation site
│
├── foe/                         # The importable package
│   ├── __init__.py              # Exposes analyze (loaded on first use)
│   ├── schemas.py               # JSON schemas of every input and output; to_json / from_json
│   ├── analysis/                # Import from foe.analysis (or `from foe import analyze`)
│   │   ├── facade.py            # analyze(): SRM check plus one method, one AnalysisResult
│   │   ├── plan.py              # An analyze() call checked against its analysis plan
│   │   ├── recommend.py         # recommend(): the action an AnalysisResult supports
│   │   └── sensitivity.py       # Verdicts of sensitivity checks at the primary's level
│   ├── core/
│   │   ├── models/              # Pydantic input/output models; import from foe.core.models
│   │   │   ├── base.py          # FoeModel base (JSON encoding), SCHEMA_VERSION
│   │   │   ├── analysis.py      # AnalysisResult
│   │   │   ├── options.py       # analyze() options, one model per method
│   │   │   ├── plan.py          # AnalysisPlan, its hash, PlanCheck
│   │   │   ├── recommendation.py  # Recommendation, its action codes and evidence
│   │   │   ├── sensitivity.py   # Verdicts of sensitivity checks
│   │   │   ├── methods.py       # AnalysisMethod, FIXED_HORIZON, DEFAULT_ALPHA
│   │   │   ├── settings.py      # AnalysisSettings (the settings echo) and prior settings
│   │   │   ├── flags.py         # RiskFlag codes and severities
│   │   │   ├── rows.py          # Row results: Lin, SRM and interaction rows
│   │   │   ├── trajectory.py    # Sequential and group-sequential trajectories
│   │   │   ├── sequential_options.py  # Spending functions and trajectory statuses
│   │   │   ├── common.py        # AlternativeHypothesis, ExperimentInput, BusinessCaseInput
│   │   │   ├── frequentist.py   # Frequentist, Boschloo and decision-risk results
│   │   │   ├── bayesian.py      # BayesianResult
│   │   │   ├── continuous.py    # Continuous metric config and results
│   │   │   ├── continuous_options.py  # Continuous approaches and analysis units
│   │   │   ├── sequential.py    # Sequential config and data points
│   │   │   ├── forecasting.py   # Forecasting config and results
│   │   │   ├── extraction.py    # BigQuery/GA4 connection, filters, KPIs, experiment extraction params
│   │   │   ├── event_log.py     # Event log (process mining) extraction params
│   │   │   └── timeseries.py    # Time-series extraction params
│   │   ├── validators.py        # Cross-field validation logic
│   │   ├── input_hash.py        # input_hash: fingerprint of the data a call read
│   │   ├── settings_echo.py     # Builds analysis_settings for ExperimentInput engines
│   │   ├── wording.py           # Number formatting shared by the conclusion texts
│   │   ├── version.py           # __version__
│   │   └── priors.py            # get_informed_beta_prior (deprecated; use history=)
│   ├── stats/                   # Native statistics on NumPy and SciPy's numerical primitives
│   │   ├── distributions.py     # norm, chi2, f, beta, gamma, t, binom
│   │   ├── proportions.py       # Wilson and Newcombe intervals
│   │   ├── score.py             # Skewness-corrected score test and intervals (Laud 2017)
│   │   ├── regression_score.py  # Skewness-corrected score for Lin's adjustment on binary outcomes
│   │   ├── sample_tests.py      # One-sample and paired tests (score, exact, mid-p, Tango, lognormal)
│   │   ├── exact_unconditional.py  # Exact unconditional score intervals (Boschloo)
│   │   ├── group_sequential.py  # Group-sequential boundaries (recursive integration)
│   │   ├── ratio.py             # Fieller and MOVER intervals for ratios
│   │   ├── ratio_metric.py      # Ratio of totals and its delta-method variance from unit sums
│   │   ├── adjusted_mean.py     # Lin's covariate-adjusted difference in means from unit sums
│   │   ├── regression.py        # OLS with HC3 standard errors
│   │   ├── oneway.py            # One-way ANOVA and residuals
│   │   ├── glm.py               # Binomial GLM (IRLS)
│   │   ├── mle.py               # Gamma and Negative Binomial maximum likelihood
│   │   ├── goodness_of_fit.py   # Kolmogorov-Smirnov test
│   │   └── multiple_testing.py  # Benjamini-Hochberg
│   ├── frequentist/             # Import from foe.frequentist
│   │   ├── engine.py            # FrequentistEngine facade, run_synthesis
│   │   ├── inference.py         # Šidák adjustment, z-test
│   │   ├── adjustment.py        # CUPED, Lin adjustment (several covariates), aggregate overdispersion (φ)
│   │   ├── covariates.py        # Lin's covariates: missingness indicators, imbalance and leakage checks
│   │   ├── power.py             # Analytical and bootstrap power at a pre-specified MDE
│   │   ├── decision_risk.py     # FPR / FNDR wired to run_synthesis's alpha and power
│   │   ├── monetary.py          # Deterministic monetary impact
│   │   ├── conclusions.py       # Conclusion text
│   │   ├── risk.py              # False-positive risk (incl. at observed p) and FNDR maths
│   │   ├── confidence.py        # Intervals for the difference and the relative lift, non-inferiority
│   │   ├── flags.py             # Risk-flag checks shared by the frequentist engines
│   │   └── boschloo.py          # BoschlooEngine (exact test)
│   ├── bayesian/                # Import from foe.bayesian
│   │   ├── engine.py            # BayesianEngine (Beta-Binomial, means, lift prior, monetary projection)
│   │   ├── conclusions.py       # Conclusion texts and their decision-rule labels
│   │   ├── draws.py             # Seeded posterior draws, lift-prior weights, draw top-up
│   │   ├── mean_analysis.py     # run_mean_analysis(_from_sums): input, settings, results
│   │   ├── means.py             # Bayesian model for means: routes, posteriors, weighted draws
│   │   └── priors.py            # Beta, lift and Normal-Inverse-χ² priors, history
│   ├── hypothesis/              # Import from foe.hypothesis
│   │   └── sample.py            # test_rate, test_mean, test_paired_rates, test_paired_means
│   ├── sequential/              # Import from foe.sequential
│   │   ├── engine.py            # SequentialEngine (LLR bounds, trajectory processing)
│   │   ├── gsd_engine.py        # GSDEngine (group-sequential designs)
│   │   ├── means.py             # Both tests for means, ratio metrics and adjusted means (sums)
│   │   ├── inference.py         # Always-valid and repeated p-values and intervals
│   │   └── frames.py            # Cumulative frames per challenger and the input hash
│   ├── pretest/                 # Import from foe.pretest
│   │   ├── engine.py            # PretestEngine facade
│   │   ├── core.py              # Critical values; moment-based MDE, sample size and power maths
│   │   ├── mde.py               # MDE tables and seasonal MDE from a traffic forecast
│   │   ├── sample_size.py       # Fixed-horizon sample size
│   │   ├── power.py             # Power
│   │   ├── conclusions.py       # Conclusion text
│   │   └── forecasting.py       # TrafficForecastingEngine: Prophet-based traffic forecasting (loaded lazily)
│   ├── forecasting/             # Import from foe.forecasting
│   │   ├── engine.py            # ForecastingEngine (conversions/revenue, holidays, covariates; loaded lazily)
│   │   └── mock_data.py         # Synthetic forecasting data for demos and tests
│   ├── srm/                     # Import from foe.srm
│   │   └── engine.py            # SRMEngine (chi-squared traffic checks)
│   ├── interaction/             # Import from foe.interaction
│   │   ├── engine.py            # InteractionEngine (factorial binomial GLM + pairwise interaction screen)
│   │   └── design.py            # Treatment-coded factorial design matrix
│   ├── behavioral/              # Import from foe.behavioral
│   │   └── engine.py            # BehavioralEngine (funnel & segment analysis)
│   ├── continuous/              # Import from foe.continuous
│   │   ├── engine.py            # ContinuousMetricEngine facade, run_comparison_suite
│   │   ├── paths.py             # Gamma, heuristic and Negative Binomial analysis paths
│   │   ├── posthoc.py           # Welch ANOVA, Tukey HSD, Games-Howell, Dunn
│   │   ├── gamma.py             # Gamma / two-part hurdle fits and LRT post-hoc
│   │   ├── gamma_means.py       # Gamma route test of means (Wald), post-hoc, goodness of fit
│   │   ├── two_part.py          # Conversion and spend-per-buyer breakdown of zero-inflated KPIs
│   │   ├── lognormal.py         # Lognormal test of means (generalized variable)
│   │   ├── ratio.py             # Ratio of totals per transaction with the delta method (unit_col)
│   │   ├── negbin.py            # Count-KPI gate, NB2 fit and LRT post-hoc
│   │   ├── outliers.py          # Outlier detection and winsorizing
│   │   ├── monetary.py          # Business case projection
│   │   └── _types.py            # NegBinFitResult and internal result carriers
│   ├── viz/                     # Import from foe.viz
│   │   └── engine.py            # VizEngine (JSON-ready chart coordinates)
│   └── data/                    # Opt-in I/O exception — requires `pip install foe[bigquery]`
│       ├── engine.py            # DataEngine (OAuth, BQ client, execution, extraction recipes)
│       └── sql/
│           ├── ga4.py           # Shared GA4 events_* primitives (table ref, date filter, escaping)
│           ├── experiments/     # Experiment SQL builders; import from foe.data.sql.experiments
│           │   ├── baseline.py  # Pre-experiment baselines (aggregate, daily, per-user)
│           │   ├── binomial.py
│           │   ├── continuous.py
│           │   ├── shared_scan.py # One-pass events_* scan backing binomial + continuous
│           │   ├── sequential.py
│           │   ├── interaction.py
│           │   ├── autodetect.py  # Variant, event-name and KPI probes
│           │   └── _helpers.py  # Escaping aliases, exposure segment, variant CASE block
│           ├── event_log.py     # Process-mining event-log extraction
│           └── timeseries.py    # Daily time-series extraction, feeds ForecastingEngine
│
├── docs/                        # Documentation site sources
│   ├── reference/               # API reference pages (generated from docstrings)
│   ├── schemas/                 # Committed JSON schema of every public type
│   ├── risk-flags.md            # Every risk-flag code, its trigger and what to do
│   ├── sample-tests.md          # Tests on one sample and on paired samples, measured error rates
│   ├── stability.md             # What each release may change; JSON encoding
│   ├── changelog.md             # The changelog on the documentation site
│   └── dev/                     # Roadmap, design notes and derivations
│
├── changes/                     # Changelog fragments, one per pull request (see README.md there)
│
├── tools/
│   ├── changelog.py             # Checks fragments; builds a release section of CHANGELOG.md
│   ├── check_docstrings.py      # Fails on docstrings the API docs cannot parse
│   ├── griffe_facades.py        # Docs-build extension: renders the engines' facade methods
│   └── export_schemas.py        # Writes docs/schemas/ from foe.schemas
│
├── r_validation/                # Checks FOE's statistics against independent R implementations
│   ├── README.md                # Scope, tolerances, findings, setup and running instructions
│   ├── install_r_packages.R     # Installs the R packages the notebooks use
│   ├── validation_helpers.py    # Checks class: pass/fail table, raises on any mismatch
│   ├── 01_frequentist_ztest.ipynb         # FrequentistEngine vs independent R implementations
│   ├── 02_boschloo_exact.ipynb            # BoschlooEngine vs an independent exact test
│   ├── 03_bayesian_beta_binomial.ipynb    # BayesianEngine vs exact numerical integration
│   ├── 04_continuous_metrics.ipynb        # ContinuousMetricEngine vs independent R implementations
│   ├── 05_pretest_planning.ipynb          # PretestEngine vs independent power formulas
│   ├── 06_sequential_msprt.ipynb          # SequentialEngine vs integrated mixture LR
│   ├── 07_interaction_glm.ipynb           # InteractionEngine vs binomial glm
│   ├── 08_relative_lift_intervals.ipynb   # Relative-lift intervals vs a numerical test inversion
│   └── 09–24_*.ipynb                      # Group-sequential boundaries, score statistics, the
│                                          # calibration slices' exact rates, Boschloo intervals,
│                                          # Lin's score, the Bayesian priors and reliability, tail
│                                          # sample sizes, sample tests, the lift prior from past
│                                          # experiments, ratio metrics and sequential tests of
│                                          # means (see its README)
│
└── tests/                       # pytest suite: one test_<area>.py per engine or module,
    │                            # plus the public-API pin, the dependency boundary,
    │                            # interval-coverage checks and the schema snapshot
    ├── properties/              # Property tests: invariance, symmetry, monotonicity and
    │                            # degenerate inputs for every engine (in the default suite)
    └── calibration/             # Calibration gate: false-positive rates and coverage per
                                 # engine (pytest -m calibration; its own CI job)
```

---

<!-- --8<-- [start:getting-started] -->
## Quick Start

```python
from foe.core.models import ExperimentInput
from foe.frequentist import FrequentistEngine
from foe.bayesian import BayesianEngine, get_beta_prior, get_lift_prior

# --- Frequentist ---
data = ExperimentInput(
    visitors=[2000, 2000],
    conversions=[200, 260],
    labels=["Control", "Challenger"],
)

freq_results = FrequentistEngine().run_synthesis(data)
for r in freq_results:
    print(r.conclusion)
    print(f"Relative lift {r.uplift:+.1%}, 95% CI {r.ci_relative[0]:+.1%} to {r.ci_relative[1]:+.1%}")
    print("Risk flags:", [f.value for f in r.risk_flags])

# --- Bayesian ---
bayes_results = BayesianEngine().run_probability_analysis(
    data=data,
    beta_prior=get_beta_prior(),
    # Width "narrow" | "medium" | "wide"; the old names "skeptical" |
    # "moderate" | "uninformative" still work as aliases.
    lift_prior=get_lift_prior(0.0, "wide"),
)
for r in bayes_results:
    print(f"{r.variant_label}: {r.prob_being_best:.1%} probability of being best")
```

**One call for an experiment.** `analyze()` runs the sample ratio mismatch check and then one
method (`fixed`, `exact`, `bayesian`, `sequential` or `group_sequential`), and returns one
`AnalysisResult` with every challenger's comparison, the union of the risk flags and the settings:

```python
from foe import analyze

result = analyze(
    variants=["Control", "Challenger"],
    visitors=[2000, 2000],
    conversions=[200, 260],
    method="fixed",            # options=FixedOptions(alternative="greater"), ...
    recommend=True,            # optional: fill result.recommendation
    sensitivity=["bayesian"],  # optional: other methods as checks, never the primary
)
print([f.value for f in result.risk_flags])   # e.g. ["srm_detected"] gates the rest
print(result.comparisons[0].conclusion)
arrays = result.to_arrays()                    # one NumPy array per numeric field
print(result.recommendation.action.value)      # e.g. "ship", with variants and evidence
```

**A lift prior from your past experiments.** The probabilities are only as good as the lift prior.
`estimate_lift_prior` fits one to your past experiments on the same metric (rows of counts;
pass them all, not only the winners):

```python
import numpy as np
from foe.bayesian import estimate_lift_prior

# One row per past challenger-control comparison: (control conversions, control visitors,
# challenger conversions, challenger visitors). Simulated here: 40 past experiments of 20,000
# visitors an arm whose true lifts spread about ±10%.
rng = np.random.default_rng(7)
n = np.full(40, 20_000)
past = np.column_stack([rng.binomial(n, 0.10), n,
                        rng.binomial(n, 0.10 * np.exp(rng.normal(0, 0.10, 40))), n])
prior = estimate_lift_prior(past)    # at least 10 rows; 30 or more describe the spread well
for r in BayesianEngine().run_probability_analysis(data, lift_prior=prior):
    print(f"{r.variant_label}: {r.prob_beat_control:.1%} probability of beating the control")
```

**A test on existing data**, outside an experiment (`foe.hypothesis`: one rate, one mean, paired
rates, paired means):

```python
from foe.hypothesis import test_rate

r = test_rate(events=48, n=1200, null_value=0.05)   # is this rate different from 5%?
print(r.conclusion)
```

**Installation**, pinned to a release:
```bash
pip install git+https://github.com/BasLinders/first-order-engine.git@v3.10.0
```

---

## Using Results in Other Programs

Every result is built to be read by a program as well as by a person.

- **Risk flags.** Each result carries `risk_flags`: stable, machine-readable codes for conditions that change how it should be read, such as `srm_detected` (gating: resolve it before reading anything else), `sparse_conversions` or `relative_interval_unbounded`. The `conclusion` and `warning` texts stay for people. Every code is listed on the [risk flags](https://baslinders.github.io/first-order-engine/risk-flags/) page.
- **JSON that round-trips.** Models serialize with `model_dump_json()` and validate back with `model_validate_json()`. Infinite and NaN values are written as `"Infinity"`, `"-Infinity"` and `"NaN"`, so the output is valid JSON. For a list of results, use `foe.schemas.to_json` and `foe.schemas.from_json`.
- **Recommendation, on request.** `analyze(..., recommend=True)` (or `foe.analysis.recommend(result)`) adds one action from a fixed set (`ship`, `continue_collecting_data`, `do_not_ship`, `stop_and_rollback`, `investigate_data_quality`), the challengers it applies to, and per challenger the evidence it rests on, each value naming the result field it was copied from. Its error rates are measured in the calibration suite.
- **One primary analysis.** The method you pass to `analyze()` is the result. `sensitivity=[...]` runs other methods on the same data next to it, never in its place, and adds `methods_disagree` when one of them reaches a different conclusion at the same level.
- **Secondary and guardrail metrics.** `analyze(..., secondary={"aov": aov_result}, guardrails={"refunds": refund_result}, metrics=[MetricSpec(name="refunds", role="guardrail", margin=0.05, direction="lower_is_better")])` takes other metrics' results from any engine. The secondaries are corrected as one family over metrics and challengers (Holm by default; Benjamini-Hochberg, Benjamini-Yekutieli or e-BH on request). By default they are tested only when the primary rejects for every challenger (`metric_gate="serial"`), which keeps the familywise error over the primary and the secondaries at alpha. Each guardrail is `non_inferior`, `regressed` or `inconclusive` against its margin, and with `recommend=True` a challenger ships only when every guardrail is non-inferior.
- **Revenue per visitor as the primary.** `analyze(variants, visitors, buyers, values=[{"sum": 51200.0, "sum_sq": 5.9e6}, ...])` decides on the mean per visitor instead of the conversion rate, from sums per variant, with the same recommendation, sensitivity checks, ROPE, guardrails and plan. With four sums of logs per variant `fixed` and `bayesian` take the lognormal test or model when the revenue looks lognormal; without them, or otherwise, the normal one (Welch's test). `sequential` and `group_sequential` take the sums per look and always use Welch's variance. See [revenue per visitor from sums](https://baslinders.github.io/first-order-engine/risk-flags/#revenue-per-visitor-from-sums).
- **Dry run.** `analyze(..., validate_only=True)` checks a call without showing its outcome: the counts, options and plan are accepted or refused exactly as in the analysis, and the sample-ratio check, the deviations from the plan and the flags on the data are reported, with no rate, effect or p-value. Use it to test a data pipeline or to watch the split while an experiment runs.
- **Unit-level checks.** `check_units(rows, "user_id", "variant", outcome_cols=["score"])` reads an experiment's rows, from any analytics tool or warehouse, and counts the users seen in several variants (per combination), users with several rows and rows without an id, and tests whether an outcome is missing more often in one variant. It removes nothing. `check_unit_counts` finds the users in several variants from counts per combination, so that the rows stay in the warehouse; `DataEngine.extract_variants_seen` supplies them for GA4.
- **A/A checks.** `aa_check(rows, "variant", ["revenue", "converted"], "user_id", zero_if_missing=["revenue"])` reads a test of two identical variants, or the period before an experiment: users in several variants, the sizes of the variants, and every metric between them. It keeps a fault in the setup apart from a difference that chance explains, and states the smallest loss of users it could have found. With `resamples=2000` it also assigns the users at random again and again, to estimate how often the test on each metric finds a difference that is not there. See [checking the setup with an A/A test](https://baslinders.github.io/first-order-engine/risk-flags/#checking-the-setup-with-an-aa-test).
- **Region of practical equivalence.** `analyze(..., rope=RopeSettings(low=-0.02, high=0.02))` says whether each challenger's interval lies above, below or inside the effects too small to matter, for every method (the Bayesian one on its equal-tailed posterior interval). With `recommend=True` a result inside the ROPE is not shipped, and a non-significant one inside it is reported as practically equivalent rather than "no benefit shown".
- **Effect on the exposed users.** When only some assigned users meet the change, `analyze(..., exposure=Exposure(exposed=[0, 4000], exposed_conversions=[0, 300]))` estimates the effect on the users who received it (the complier average causal effect, with assignment as the instrument), absolute and relative, with intervals that stay valid when few users are exposed: they become unbounded and the result is flagged `weak_instrument` rather than reporting a range the data cannot support. The test of no effect stays the test of all assigned users, so the decision does not change.
- **Triggered analysis, reported site-wide.** Analyse only the users who reached the changed part of the product, then give the assigned users' counts: `analyze(variants, triggered_visitors, triggered_conversions, dilution=Dilution(visitors=[10000, 10000], conversions=[600, 640]))` reports the effect on all assigned users (the triggered users' difference times the share triggered), absolute and relative, with intervals. The sample-ratio check runs on the assigned users, a challenger that changes who triggers is flagged `trigger_imbalance` and gates the result, and a difference among the untriggered users is flagged `trigger_complement_effect`.
- **Regression adjustment with several covariates.** `FrequentistEngine.run_lin_adjustment(df, "converted", ["pre_orders", "pre_sessions", "predicted"], control_label="control")` fits Lin's interacted regression on user-level rows, with an HC3 standard error that covers the effect in the population, and a skewness-corrected score test on binary outcomes. Users without a pre-period value stay in through a missingness indicator. A covariate the change moved is flagged `covariate_imbalance` and one that leaks the outcome `covariate_leakage_suspected` (both gating); `variance_ratio` shows what the adjustment gained.
- **Machine-learning adjustment.** `FrequentistEngine.run_ml_adjustment(df, "revenue", ["pre_revenue", "pre_sessions", "tenure"], control_label="control")` predicts each user's outcome with models that never trained on that user and adjusts for the prediction, so curves and interactions in the covariates also reduce the noise. Built-in boosted trees and ridge regression, or any object with `fit` and `predict`. `prediction_r2` and `variance_ratio` show what it gained; with a relation close to linear, `run_lin_adjustment` does as well.
- **An analysis plan, written before the data.** `AnalysisPlan` records the primary metric, the variants and split, the method with its alpha and options, the sensitivity methods and the planned visitors. Record `plan.plan_hash()` somewhere dated before the data arrive. `analyze(..., plan=plan, plan_hash=recorded)` takes its choices from the plan, raises if the plan has changed since, and lists every difference in `result.plan_check` with a flag (`alpha_changed`, `options_changed`, `stopped_before_plan`, ...). A fixed or exact test analysed before the planned visitors is recommended `continue_collecting_data`. FOE cannot prove when the plan was written; your dated record of the hash can.
- **Published schemas.** `foe.schemas.all_schemas()` gives the JSON schema of every input and output; a copy of each is committed in `docs/schemas/` and served with the docs. Every result carries `schema_version`.
- **Stability.** Field names and flag codes change only in a major release. See [stability and JSON](https://baslinders.github.io/first-order-engine/stability/).

```python
from foe import schemas

text = schemas.to_json(freq_results)                    # a JSON string
again = schemas.from_json("FrequentistResult", text)    # back to models
assert again == freq_results
```

---

## Data Extraction (opt-in)

`foe.data.DataEngine` connects to BigQuery/GA4 and builds the SQL to extract
data — experiment exports for `PretestEngine`/the frequentist and Bayesian
engines, raw event logs for process mining, and daily time series for
`ForecastingEngine`. It is the one deliberate exception to "no I/O" above:
isolated in its own subpackage, gated behind an extra, and never imported by
any stats engine — installing plain `foe` never pulls in `google-cloud-bigquery`.

```bash
pip install "foe[bigquery] @ git+https://github.com/BasLinders/first-order-engine.git@v3.10.0"
```

```python
from datetime import date
from foe.core.models import BQConnectionConfig, DateRange, TimeSeriesExtractionParams, TimeSeriesMetric
from foe.data import DataEngine

engine = DataEngine.from_credentials(my_google_credentials, project="my-gcp-project")

params = TimeSeriesExtractionParams(
    connection=BQConnectionConfig(project="my-gcp-project", dataset="analytics_123456789"),
    date_range=DateRange(start_date=date(2026, 1, 1), end_date=date(2026, 6, 30)),
    metrics=[TimeSeriesMetric.VISITORS, TimeSeriesMetric.CONVERSIONS, TimeSeriesMetric.REVENUE],
)
daily_df = engine.extract_timeseries(params)  # -> straight into ForecastingEngine
```

`DataEngine.build_auth_url`/`exchange_code` handle Google's OAuth dance without
assuming any particular web framework — a caller (Streamlit, Flask, a CLI)
decides how the auth URL is served and how the resulting `Credentials` are
persisted between requests; DataEngine only knows about Google's OAuth/BigQuery
APIs. See `foe/data/engine.py` and `foe/core/models/extraction.py`,
`event_log.py` and `timeseries.py` for the full surface.

<!-- --8<-- [end:getting-started] -->

---

## Core Algorithmic Pillars

### 1. Hybrid Inference (Bayesian & Frequentist)
FOE calculates both traditional **p-values** for significance thresholds and **Bayesian Posterior Probabilities** to provide intuitive "Probability of Being Best" metrics for stakeholders. The fixed-horizon test of conversion rates is the skewness-corrected score test, which keeps its false-positive rate with uneven traffic splits. Relative lift comes with its own confidence interval (the score interval for the ratio; Fieller's interval for Lin's adjustment; an exact unconditional score interval for Boschloo's test): dividing the absolute interval by the control rate understates the uncertainty for gains.

`BayesianEngine.run_mean_analysis` (rows) and `run_mean_analysis_from_sums` (per-arm sums) give the same probabilities for revenue per visitor or per order. When every arm's positive values look lognormal, a hurdle model on their logs is used; it keeps both tails of P(beat control) at about 5% on lognormal revenue with unequal arms. Otherwise the values are modelled as normal, which holds with equal arms but can reach 7–10% on one side on heavy tails with a 1:4 split. The result's `route` says which model was used.

### 2. Sequential Analysis
Two ways to look at a running test more than once:

- **Always valid (mSPRT):** a mixture likelihood ratio that may be checked after every visitor, with no planned sample size. Its false-positive guarantee is approximate, because the binomial variance is plugged in; the calibration suite measured at most 2.3% at a nominal 5%. The futility boundary, from $\beta$, is FOE's own addition and has no error guarantee for effects below the MDE.
- **Group-sequential (alpha spending):** O'Brien–Fleming-type or Pocock-type boundaries for a planned number of visitors. Each look spends only its increment of alpha, given that no earlier look crossed (Lan–DeMets), so the planned alpha holds over all looks.

Both report p-values and confidence intervals that stay valid after repeated looks, so the fixed-horizon numbers of the counts so far are not needed (and would be wrong). The mSPRT gives an always-valid p-value and interval for the difference at every look; the group-sequential test gives a repeated p-value per challenger and a repeated interval at every look, for the difference and the relative lift. Each p-value is at or below its level exactly when the test crosses, and each interval then excludes 0. The calibration suite measured the p-values' false-positive rates at or below their levels from 0.001 to 0.2, and the intervals' non-coverage over all looks at most 2.1% (mSPRT) and 5.3% (group-sequential) at a nominal 5%.

Both tests also take **revenue and other continuous metrics** (`process_mean_trajectory` on either engine), from cumulative sums per arm and date: a mean per visitor (`units`, `sum`, `sum_sq`, the squares over each unit's total to date), a ratio of totals such as revenue per order (plus the denominator sums, with B1's delta-method variance), or a mean adjusted for a pre-period covariate such as revenue before the test (plus the covariate sums, Lin's estimator with each arm's own slope). The variance is Welch's per arm, not pooled, because the arms' spreads can differ; the adjustment keeps the rates and lowers the variance when past revenue predicts test revenue. With equal arms and equal tails the calibration suite measured at most 2.4% (mSPRT) and 5.4% (group-sequential) at a nominal 5% on lognormal and Pareto-tailed revenue. No test of a mean holds on every heavy-tailed distribution. With equal arms, equal means and a heavier lognormal tail in one arm the rates reach 7.6% and 10.6%; with unequal arms they rise further, up to 27% when the smaller arm has the heavier tail. Plan revenue tests with equal splits. The [risk flags](https://baslinders.github.io/first-order-engine/risk-flags/) page lists the rates.

### 3. Automated SRM Detection
Sample Ratio Mismatch (SRM) is the "silent killer" of experiments. The engine monitors traffic distributions using Chi-Squared goodness-of-fit tests to flag data quality issues before they corrupt results. A mismatch raises the gating risk flag `srm_detected`.

### 4. Interaction & Interference Analysis
FOE identifies how Test 1 affects Test $N$. It quantifies interaction effects in overlapping segments, ensuring that hidden correlations don't lead to false conclusions in complex testing environments.

Two methods:
- `run_interaction_analysis`: full-factorial logistic regression for a deep dive into up to `MAX_TESTS` (4) tests, including higher-order terms.
- `screen_pairwise_interactions`: the screen large experimentation platforms run over overlapping tests. For every pair of tests it computes the closed-form interaction from the pair's table (summed over the other tests), with a joint Wald test per pair and Benjamini-Hochberg FDR control across all terms. It has no limit on the number of tests. With two tests it gives the same result as the factorial model.

### 5. Automated Decision Trees
Not all data is Normal. The engine automatically evaluates data distribution (normality, variance) to choose the mathematically correct test — **ANOVA** with Tukey HSD for normal data with equal variances, and otherwise **Welch's ANOVA** with Games-Howell, which still tests means on non-normal data. Non-normal data whose log values look normal get a **lognormal test of means** (Krishnamoorthy and Mathew's generalized variable). A rank test (Mann-Whitney / Kruskal-Wallis) is reported alongside as a distribution test, and takes over, with Dunn's post-hoc, only when there are too few rows to test normality or Welch's ANOVA can't be computed. Discrete count KPIs get Welch's test on the counts, with a **Negative Binomial** fit reported for their dispersion, and zero-inflated per-visitor KPIs get a two-part breakdown (conversion and spend per buyer). Per transaction, pass the user id as `unit_col` and the engine tests the **ratio of totals** (average order value) with the **delta method**, so a buyer's repeat orders are not counted as independent evidence. On heavy tails that are not lognormal no test of means keeps its error rate at every sample size; [risk flags](https://baslinders.github.io/first-order-engine/risk-flags/) lists the measured rates.

### 6. Advanced Test Planning
Integrated duration calculators ensure every experiment is sized correctly for the expected MDE (Minimum Detectable Effect), with analytical and bootstrap-based power estimates.

### 7. Decision Risk and Plain-Language Conclusions
Each engine turns its numbers into a **natural language conclusion** for stakeholders, and into risk flags for programs. The decision-risk module adds the **false-positive risk** of a significant result, including at the observed p-value, so a "win" at p = 0.04 is not read as certain.

---

## Technical Overview

* **Sequential Logic:** mSPRT bounds from $\alpha$ (with Bonferroni across challengers) and $\beta$; group-sequential boundaries from a Lan-DeMets spending function (with Šidák across challengers).
* **Multiple Comparisons:** with more than two variants the fixed-horizon score test and Lin's adjustment apply Dunnett's test automatically (it uses the correlation between comparisons that share the control, so it is less conservative than Šidák), the exact and group-sequential tests apply Šidák, and the mSPRT applies Bonferroni. The Bayesian probabilities are not corrected, and their conclusions say so. The pairwise interaction screen controls the false discovery rate (Benjamini-Hochberg).
* **Monetary Projection:** Beta-Binomial posterior combined with log-normal AOV sampling to produce expected uplift, risk, and net contribution over a configurable projection horizon.
* **Safeguards:** SRM checks, outlier detection and winsorizing, an exact test (Boschloo) for small counts, and structured risk flags on every result.
* **Native statistics:** `foe.stats` implements the methods on NumPy and SciPy's numerical primitives (`scipy.special`, `scipy.optimize`). A few engines still call `scipy.stats` directly until their native replacements land.

---

## Why First Order Engine?

Most tools tell you whether a result is significant. The First Order Engine also tells you **where the effect comes from** (which segments, which part of the funnel, how tests interact), what it's worth in money with honest uncertainty, and lets you monitor a running test with a sequential method built for repeated looks. Its statistics are validated against independent R implementations, a calibration suite in CI measures every engine's false-positive rate and interval coverage by simulation or exact enumeration, and its results come with machine-readable risk flags and published JSON schemas, so another program can act on them safely.

---

*Developed for high-stakes experimentation and strategic growth analysis.*
