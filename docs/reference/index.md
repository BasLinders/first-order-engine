# API reference

FOE's public API is what each package exports in its `__all__`. Import from
the package (`from foe.frequentist import FrequentistEngine`); the modules
inside a package are an implementation detail and can change between minor
versions. `tests/test_public_api.py` pins this surface, so removing a name
listed here is a breaking change.

| Package | What it does |
|---|---|
| [`foe.analysis`](analysis.md) | `analyze()`: the SRM check and one method in one result (also `from foe import analyze`) |
| [`foe.core.models`](core-models.md) | Pydantic input and result models shared by the engines |
| [`foe.frequentist`](frequentist.md) | z-test synthesis, variance reduction, power, decision risk, Boschloo's exact test |
| [`foe.bayesian`](bayesian.md) | Beta-Binomial analysis, lift priors, monetary projection |
| [`foe.sequential`](sequential.md) | mSPRT and group-sequential designs |
| [`foe.pretest`](pretest.md) | Sample size, MDE, power, traffic forecasts |
| [`foe.continuous`](continuous.md) | Revenue, profit and quantity metrics |
| [`foe.interaction`](interaction.md) | Interaction between concurrent experiments |
| [`foe.srm`](srm.md) | Sample Ratio Mismatch checks |
| [`foe.behavioral`](behavioral.md) | Funnel and segment analysis |
| [`foe.forecasting`](forecasting.md) | Prophet-based conversion and revenue forecasts |
| [`foe.hypothesis`](hypothesis.md) | Tests of one rate or mean against a stated value, and of paired measurements, on existing data |
| [`foe.viz`](viz.md) | JSON-ready chart coordinates |
| [`foe.schemas`](schemas.md) | JSON schemas of every input and output, and JSON helpers |
| [`foe.data`](data.md) | BigQuery/GA4 extraction (optional extra) |
