# machine-learning adjustment for user-level outcomes

`FrequentistEngine.run_ml_adjustment` reduces noise with everything a prediction model can learn from
your pre-period data, including curves and interactions that `run_lin_adjustment` cannot use.

```python
rows = FrequentistEngine.run_ml_adjustment(
    df, "revenue", ["pre_revenue", "pre_sessions", "tenure"], control_label="control"
)
```

- **How it works:** the users are split into folds, and each fold's outcomes are predicted by a model
  trained on the other folds. The test then adjusts for the prediction. No user is predicted by a model
  that trained on them; otherwise the adjustment could remove a real effect, so this cannot be turned off.
- **Models:** boosted trees (default) and ridge regression are built in and need no extra package. Any
  object with `fit` and `predict` works too.
- **Result:** the fields of `run_lin_adjustment`, plus `model_inputs` and `prediction_r2`, the share of the
  outcome the model explains for users it has not seen.
- **Reproducible:** the same data and `seed` (default 0) give the same result. By default the predictions
  are averaged over five random splits, so that the seed matters less.
- **When to use it:** with many covariates or a curved relation, and enough users. In simulations with a
  curved relation and 500 users the variance was 0.59 of the unadjusted test's, against 0.68 with linear
  adjustment. With a relation close to linear, `run_lin_adjustment` does as well and is much faster. Choose
  before you look at the results.
- **Time:** about 2 minutes for 200,000 users and 10 covariates with the defaults, 2 seconds with ridge. Lower `repeats` to
  save time.

`AnalysisSettings` gains the optional fields `learner`, `folds` and `repeats`.
