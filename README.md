# First Order Engine

**First Order Engine (FOE)** is a high-fidelity statistical framework designed for end-to-end experimentation analysis. It moves beyond basic A/B testing by synthesizing multiple statistical methodologies — Bayesian, Frequentist, and Sequential — into a single, unified source of truth for agency-grade decision-making.

FOE is, by default, a **pure Python library**. It has no opinion about where your data comes from, where your results go, or what infrastructure you run it on. It is imported and called; everything else is someone else's job. The one deliberate exception is `foe.data` (see [Data Extraction](#data-extraction-opt-in) below) — isolated, opt-in, and never imported by any stats engine.

**Documentation:** [baslinders.github.io/first-order-engine](https://baslinders.github.io/first-order-engine/), with the API reference, the [risk flags](https://baslinders.github.io/first-order-engine/risk-flags/), the [stability promises and JSON encoding](https://baslinders.github.io/first-order-engine/stability/), and the [changelog](https://baslinders.github.io/first-order-engine/changelog/).

---

## The Anatomy of the Name

* **First Order:** Refers to **First-Order Logic** and **First-Order Principles**. It signifies that the engine performs foundational, predicate-based reasoning on raw data, stripping away marketing noise to find the fundamental mathematical truth of an effect.
* **Engine:** Built for **Stateless Automation and Scale**. A high-performance computational layer designed to replace fragile spreadsheets with rigorous, repeatable, platform-agnostic code.

---

## Two-Repository Architecture

FOE is one half of a two-repository system. The separation of concerns is deliberate:

| Repository | Role |
|---|---|
| **`first-order-engine`** *(this repo)* | Pure Python library. Statistical computation only, plus one opt-in exception: `foe.data` (BigQuery/GA4 extraction — see below), gated behind an extra and never imported by the stats engines. |
| [`first-order-pipeline`](https://github.com/BasLinders/first-order-pipeline) | ETL pipeline. Fetches data from BigQuery, imports FOE, runs the engines, pushes results to Airtable (DEFERRED). |

The pipeline repo installs FOE as a dependency, pinned to a release tag (`pip install git+https://github.com/BasLinders/first-order-engine.git@v3.3.0`), and calls it like any other Python package. The stats engines (`foe.frequentist`, `foe.bayesian`, `foe.sequential`, etc.) never know or care that BigQuery or Airtable exist — `foe.data.DataEngine` is how a caller *gets* data into a shape those engines accept, not something the engines depend on.

```mermaid
graph LR
    subgraph "first-order-pipeline"
        BQ[(BigQuery)] -->|fetch_bigquery_data| T[Transform to ExperimentInput]
        T --> FOE
        FOE -->|statistical results| AT[Report]
    end

    subgraph "first-order-engine (this repo)"
        FOE[foe.frequentist\nfoe.bayesian\nfoe.sequential\n...]
    end
```

This design means FOE can be integrated into any other platform — a Django app, a Streamlit dashboard, a Jupyter notebook, a different cloud provider — simply by importing it. Results are Pydantic models, or plain dicts and DataFrames for a few engines; the models and dicts serialize to JSON with a published schema, so they can also cross a network boundary. The pipeline is an illustrative, production-ready reference implementation of one such integration.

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
│       ├── test.yml             # Lint + unit tests across Python 3.11–3.14
│       └── docs.yml             # Builds and publishes the documentation site
│
├── foe/                         # The importable package
│   ├── __init__.py
│   ├── schemas.py               # JSON schemas of every input and output; to_json / from_json
│   ├── core/
│   │   ├── models/              # Pydantic input/output models; import from foe.core.models
│   │   │   ├── base.py          # FoeModel base (JSON encoding), SCHEMA_VERSION
│   │   │   ├── flags.py         # RiskFlag codes and severities
│   │   │   ├── rows.py          # Row results: Lin, SRM and interaction rows
│   │   │   ├── trajectory.py    # Sequential and group-sequential trajectories
│   │   │   ├── sequential_options.py  # Spending functions and trajectory statuses
│   │   │   ├── common.py        # AlternativeHypothesis, ExperimentInput, BusinessCaseInput
│   │   │   ├── frequentist.py   # Frequentist, Boschloo and decision-risk results
│   │   │   ├── bayesian.py      # BayesianResult
│   │   │   ├── continuous.py    # Continuous metric config and results
│   │   │   ├── sequential.py    # Sequential config and data points
│   │   │   ├── forecasting.py   # Forecasting config and results
│   │   │   ├── extraction.py    # BigQuery/GA4 connection, filters, KPIs, experiment extraction params
│   │   │   ├── event_log.py     # Event log (process mining) extraction params
│   │   │   └── timeseries.py    # Time-series extraction params
│   │   ├── validators.py        # Cross-field validation logic
│   │   └── priors.py            # Informed Beta prior construction
│   ├── stats/                   # Native statistics on NumPy and SciPy's numerical primitives
│   │   ├── distributions.py     # norm, chi2, f, beta, gamma
│   │   ├── proportions.py       # Wilson and Newcombe intervals
│   │   ├── ratio.py             # Fieller and MOVER intervals for ratios
│   │   ├── regression.py        # OLS with HC3 standard errors
│   │   ├── oneway.py            # One-way ANOVA and residuals
│   │   ├── glm.py               # Binomial GLM (IRLS)
│   │   ├── mle.py               # Gamma and Negative Binomial maximum likelihood
│   │   ├── goodness_of_fit.py   # Kolmogorov-Smirnov test
│   │   └── multiple_testing.py  # Benjamini-Hochberg
│   ├── frequentist/             # Import from foe.frequentist
│   │   ├── engine.py            # FrequentistEngine facade, run_synthesis
│   │   ├── inference.py         # Šidák adjustment, z-test
│   │   ├── adjustment.py        # CUPED, Lin adjustment, aggregate overdispersion (φ)
│   │   ├── power.py             # Analytical and bootstrap power at a pre-specified MDE
│   │   ├── decision_risk.py     # FPR / FNDR wired to run_synthesis's alpha and power
│   │   ├── monetary.py          # Deterministic monetary impact
│   │   ├── conclusions.py       # Conclusion text
│   │   ├── risk.py              # False-positive risk (incl. at observed p) and FNDR maths
│   │   ├── confidence.py        # Intervals for the difference and the relative lift, non-inferiority
│   │   ├── flags.py             # Risk-flag checks shared by the frequentist engines
│   │   └── boschloo.py          # BoschlooEngine (exact test)
│   ├── bayesian/                # Import from foe.bayesian
│   │   └── engine.py            # BayesianEngine (Beta-Binomial, lift prior, monetary projection)
│   ├── sequential/              # Import from foe.sequential
│   │   ├── engine.py            # SequentialEngine (LLR bounds, trajectory processing)
│   │   └── gsd_engine.py        # GSDEngine (group-sequential designs)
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
│   ├── stability.md             # What each release may change; JSON encoding
│   └── dev/                     # Roadmap, design notes and derivations
│
├── tools/
│   ├── check_docstrings.py      # Fails on docstrings the API docs cannot parse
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
│   └── 08_relative_lift_intervals.ipynb   # Relative-lift intervals vs a numerical test inversion
│
└── tests/                       # pytest suite: one test_<area>.py per engine or module,
                                 # plus the public-API pin, the dependency boundary,
                                 # coverage calibration and the schema snapshot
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
)
print([f.value for f in result.risk_flags])   # e.g. ["srm_detected"] gates the rest
print(result.comparisons[0].conclusion)
arrays = result.to_arrays()                    # one NumPy array per numeric field
```

**Installation**, pinned to a release:
```bash
pip install git+https://github.com/BasLinders/first-order-engine.git@v3.3.0
```

---

## Using Results in Other Programs

Every result is built to be read by a program as well as by a person.

- **Risk flags.** Each result carries `risk_flags`: stable, machine-readable codes for conditions that change how it should be read, such as `srm_detected` (gating: resolve it before reading anything else), `sparse_conversions` or `relative_interval_unbounded`. The `conclusion` and `warning` texts stay for people. Every code is listed on the [risk flags](https://baslinders.github.io/first-order-engine/risk-flags/) page.
- **JSON that round-trips.** Models serialize with `model_dump_json()` and validate back with `model_validate_json()`. Infinite and NaN values are written as `"Infinity"`, `"-Infinity"` and `"NaN"`, so the output is valid JSON. For the engines that return plain dicts, use `foe.schemas.to_json`.
- **Published schemas.** `foe.schemas.all_schemas()` gives the JSON schema of every input and output; a copy of each is committed in `docs/schemas/` and served with the docs. Every result carries `schema_version`.
- **Stability.** Field names, dict keys and flag codes change only in a major release. See [stability and JSON](https://baslinders.github.io/first-order-engine/stability/).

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
pip install "foe[bigquery] @ git+https://github.com/BasLinders/first-order-engine.git@v3.3.0"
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
FOE calculates both traditional **p-values** for significance thresholds and **Bayesian Posterior Probabilities** to provide intuitive "Probability of Being Best" metrics for stakeholders. The fixed-horizon test of conversion rates is the skewness-corrected score test, which keeps its false-positive rate with uneven traffic splits. Relative lift comes with its own confidence interval (the score interval for the ratio; Fieller's interval for Lin's adjustment; MOVER with Wilson limits for Boschloo's test): dividing the absolute interval by the control rate understates the uncertainty for gains.

### 2. "Always Valid" Sequential Analysis
Unlike traditional alpha-spending models, FOE employs an **Always Valid** sequential method. By utilizing **Log-Likelihood Ratios (LLR)** and dynamic upper/lower bounds based on $\alpha$ and $\beta$, the engine allows for continuous monitoring and early-exit functionality without inflating Type I error or requiring a fixed sample size.

### 3. Automated SRM Detection
Sample Ratio Mismatch (SRM) is the "silent killer" of experiments. The engine monitors traffic distributions using Chi-Squared goodness-of-fit tests to flag data quality issues before they corrupt results. A mismatch raises the gating risk flag `srm_detected`.

### 4. Interaction & Interference Analysis
FOE identifies how Test 1 affects Test $N$. It quantifies interaction effects in overlapping segments, ensuring that hidden correlations don't lead to false conclusions in complex testing environments.

Two methods:
- `run_interaction_analysis`: full-factorial logistic regression for a deep dive into up to `MAX_TESTS` (4) tests, including higher-order terms.
- `screen_pairwise_interactions`: the screen large experimentation platforms run over overlapping tests. For every pair of tests it computes the closed-form interaction from the pair's table (summed over the other tests), with a joint Wald test per pair and Benjamini-Hochberg FDR control across all terms. It has no limit on the number of tests. With two tests it gives the same result as the factorial model.

### 5. Automated Decision Trees
Not all data is Normal. The engine automatically evaluates data distribution (normality, variance) to choose the mathematically correct test — **ANOVA** with Tukey HSD for normal data with equal variances, and otherwise **Welch's ANOVA** with Games-Howell, which still tests means on non-normal data. A rank test (Mann-Whitney / Kruskal-Wallis) is reported alongside as a distribution test, and takes over, with Dunn's post-hoc, only when there are too few rows to test normality or Welch's ANOVA can't be computed. Discrete count KPIs are routed to **Negative Binomial** regression, and zero-inflated per-visitor KPIs get a two-part breakdown (conversion and spend per buyer).

### 6. Advanced Test Planning
Integrated duration calculators ensure every experiment is sized correctly for the expected MDE (Minimum Detectable Effect), with analytical and bootstrap-based power estimates.

### 7. Decision Risk and Plain-Language Conclusions
Each engine turns its numbers into a **natural language conclusion** for stakeholders, and into risk flags for programs. The decision-risk module adds the **false-positive risk** of a significant result, including at the observed p-value, so a "win" at p = 0.04 is not read as certain.

---

## Technical Overview

* **Sequential Logic:** LLR-based bounds derived from $\alpha$ (Type I error) and $\beta$ (Type II error), ensuring validity at any sample size ($n$).
* **Multiple Comparisons:** Šidák correction applied automatically when more than two variants are present; Benjamini-Hochberg FDR control in the pairwise interaction screen.
* **Monetary Projection:** Beta-Binomial posterior combined with log-normal AOV sampling to produce expected uplift, risk, and net contribution over a configurable projection horizon.
* **Safeguards:** SRM checks, outlier detection and winsorizing, an exact test (Boschloo) for small counts, and structured risk flags on every result.
* **Native statistics:** `foe.stats` implements the methods on NumPy and SciPy's numerical primitives (`scipy.special`, `scipy.optimize`). A few engines still call `scipy.stats` directly until their native replacements land.

---

## Why First Order Engine?

Most tools tell you whether a result is significant. The First Order Engine also tells you **where the effect comes from** (which segments, which part of the funnel, how tests interact), what it's worth in money with honest uncertainty, and lets you monitor a test continuously without inflating false positives. Its statistics are validated against independent R implementations, and its results come with machine-readable risk flags and published JSON schemas, so another program can act on them safely.

---

*Developed for high-stakes experimentation and strategic growth analysis.*
