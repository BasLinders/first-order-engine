# Cross-fitted machine-learning adjustment (roadmap item C3.2)

Status: **implemented 2027-01-01; decisions in §9**, settled details in §10. Sources checked at the
tiers listed in §8. Prototype in §6.

`run_lin_adjustment` removes the part of the outcome that is *linear* in the covariates. C3.2 lets a
model predict each user's outcome from many covariates, with curves and interactions, and adjusts for
that prediction. A model trained on the experiment's own data must not have seen the user it predicts;
cross-fitting arranges that.

## 1. What is missing today

- A prediction column trained on earlier data already works as a covariate (CUPAC,
  [regression-adjustment.md](regression-adjustment.md) §8). It needs a history of the same metric and
  a model kept outside FOE.
- Training on the experiment's data is not supported, and doing it by hand goes wrong easily. With the
  model's predictions for its own training rows as covariate, an overfitting model in the prototype
  explains the treatment effect away: the 95% interval misses the true effect in 100% of experiments.

## 2. The estimator

Guo et al. (2021), Algorithm 1:

1. Split the rows at random into K folds.
2. For each fold k, train a model on all rows outside it, on (x_i, y_i) *without* the variant.
   g_i is the prediction of the model that did not train on row i.
3. Fit Lin's interacted regression with g as the covariate. Each challenger's coefficient at the mean
   of g is its effect.

The third step is `run_lin_adjustment` with one covariate. With several challengers the model trains
on the rows of every arm.

**What the source proves** (Theorem 2.1, Corollary 2.1). The estimate has the same limit distribution
as with the fixed function g₀ the models converge to, so the usual interval is valid. The models need
not be right, nor converge at a given rate; they must converge to *some* function (Assumption 2.1 iv).
For two arms the asymptotic variance is never above the unadjusted one's.

**Why the regression step stays.** It rescales the prediction. Subtracting predictions directly has no
such guarantee when they are badly calibrated (Guo et al. §4; Cohen & Fogarty, abstract).

## 3. Inference

As `run_lin_adjustment`, with g in place of x:

- **Continuous outcomes:** HC3 plus the variance of the covariate mean. The source's own variance
  (eq. (2.11)) is asymptotically the same and slightly too small in small samples: 5.4% against 5.3%
  on a nonlinear outcome, 6.9% against 6.2% on revenue with a 10/90 split.
- **Binary outcomes:** the corrected score of C3.1b. The source proves nothing for it. To first order
  it depends on the same regression, and the prototype holds its level (4.2–5.8%, MC SE 0.5).

## 4. Folds and the random split

- **Number of folds.** It does not change the limit (Remark 2.4). At 500 rows 2, 5 and 10 folds give a
  variance of 0.61 times the unadjusted one. More folds make the result depend less on the split.
- **Folds are drawn within each arm,** so every model trains on the same mix of variants.
- **The split is random, so the result is too.** Another seed moves the estimate by (share of its
  standard error, 28 data sets each):

| Outcome, rows | 2 folds | 5 folds | 10 folds |
|---|---|---|---|
| nonlinear, 500 | 29% | 20% | 16% |
| nonlinear, 5,000 | 17% | 11% | 10% |
| revenue, 5,000 | 11% | 8% | 6% |
| conversion 5%, 5,000 | 9% | 7% | 5% |

A result near the threshold can change side with the seed, and a seed can be searched for. Chernozhukov
et al. (2018, §3.4) repeat the split S times and report the median estimate with a variance that adds
the spread (eq. (3.14)). That does not fit a score test. FOE can instead **average the predictions**:
ḡ_i = mean over s of g_i^(s), then one regression. This is our own step. Every g_i^(s) comes from a model
that did not see row i, and the remainder that must vanish in the source's proof is, at the limiting
slopes, linear in g, so it vanishes for the average when it does for each split.

**The predictions are centred within each fold before averaging** (found after the prototype of §6).
A fold's rows are missing from its training set. A fold whose outcomes are high by chance therefore gets
a low mean prediction, and the prediction explains that part of the outcomes from the outcomes
themselves. With a model that finds something this is negligible; with one that predicts the mean it is
all there is, and averaging splits adds to it. Rejection rate at a nominal 5% under no effect, useless
covariates, 5 splits averaged (4,200 experiments each, MC SE 0.34%):

| Rows, folds | Mean as the model | centred | Ridge | centred |
|---|---|---|---|---|
| 40, 5 | 11.6% | 5.0% | 6.5% | 4.7% |
| 40, 20 | 40.1% | 4.4% | 15.7% | 4.5% |
| 100, 5 | 7.0% | 4.9% | 5.9% | 4.9% |
| 100, 20 | 16.2% | 4.8% | 9.7% | 4.7% |
| 400, 5 | 5.6% | 5.1% | 5.3% | 5.0% |
| 400, 20 | 8.1% | 4.7% | 6.1% | 4.5% |

Each centred prediction differs from the source's by a constant per fold that vanishes as the fold grows,
so the limit does not change.

| Outcome, rows (5 folds) | 1 split | 2 | 5 | 10 |
|---|---|---|---|---|
| nonlinear, 500 | 20% | 15% | 9% | 5% |
| nonlinear, 5,000 | 11% | 9% | 6% | 3% |
| conversion 20%, 1,000 | 12% | 9% | 7% | 4% |

Error rate with one split and with five averaged, not centred (2,016 experiments each, MC SE 0.49%):

| Outcome | Rows, split | 1 split | 5 averaged | Variance, 5 over 1 |
|---|---|---|---|---|
| nonlinear | 500, 50/50 | 3.92% | 4.46% | 0.957 |
| no relation | 500, 20/80 | 5.8% | 5.9% | 1.00 |
| conversion 20% | 500, 50/50 | 5.75% | 5.56% | 0.99 |
| conversion 5%, no relation | 1,000, 10/90 | 4.81% | 4.56% | 1.01 |

Averaging does not change the error rate beyond the simulation error. The second and third designs are
1.1 to 1.9 standard errors above 5% either way; the calibration module repeats them with more
experiments. Averaging five splits instead of using one changes the verdict in 0.45% to 1.54% of
these experiments.

**Row order.** Folds assigned by position would make the result depend on the order of the rows. The
rows are sorted by arm, outcome and covariates before the seeded draw, as the input hash does.

## 5. Learners

Any object with `fit(X, y)` and `predict(X)`; for a binary outcome `predict_proba(X)` when it has one.
Each fold trains a fresh copy. FOE brings two of its own in NumPy, so the core gains no dependency:

- **Gradient boosting** of small trees on binned covariates, squared loss, or logistic loss for 0/1
  outcomes (Chen & Guestrin 2016: leaf values by eq. (5), splits by eq. (7) without a cost per leaf,
  split points at the percentiles by algorithm 2, shrinkage by §2.3). 60 trees of depth 3, learning rate
  0.1, 32 bins, at least 20 rows a leaf, penalty 1.
- **Ridge regression** on standardised covariates, the penalty minimising the generalised
  cross-validation score (Golub, Heath & Wahba 1979, eq. (1.4)) over a grid from 1e-4 to 1e3.

They are kept small on purpose: a default that works without a new dependency. Whoever wants a stronger
model passes it in.

Time on one core with 10 covariates: 3.4 s to fit 160,000 rows with squared loss and 5.0 s with logistic
loss. End to end with the default settings, 200,000 users took 91 s on a continuous outcome and 131 s on a
0/1 outcome; with ridge regression 2 s.

## 6. Prototype

2,000 experiments a design, two-sided 5% (MC SE 0.49%), 5 folds, one split, not centred. "Overfit" is a boosting
model with deep trees, leaves of 2 rows and almost no shrinkage. 10 covariates, 20 in the noise rows.

### 6.1 Error rate

| Outcome | Rows, split | Unadjusted | Linear | Boosting | Overfit |
|---|---|---|---|---|---|
| no relation | 500, 50/50 | 4.8% | 4.0% | 4.8% | 4.9% |
| no relation | 2,000, 10/90 | 4.8% | 3.8% | 5.0% | 4.7% |
| nonlinear, effect varies | 500, 50/50 | 4.9% | 4.7% | 4.8% | |
| nonlinear, effect varies | 2,000, 10/90 | 5.0% | 4.9% | 5.3% | 5.0% |
| linear | 1,000, 50/50 | 5.8% | 5.3% | 5.0% | |
| revenue | 3,000, 50/50 | 5.7% | 5.7% | 5.8% | |
| revenue | 3,000, 10/90 | 6.6% | 6.0% | 6.2% | |
| conversion 2% | 5,000, 10/90 | 4.8% | 4.2% | 4.8% | |
| conversion 5% | 2,000, 50/50 | 5.2% | 4.9% | 5.1% | |
| conversion 5%, no relation | 2,000, 10/90 | 5.4% | 5.5% | 5.3% | |
| conversion 20% | 1,000, 50/50 | 4.6% | 4.5% | 4.2% | |
| conversion 20% | 2,000, 10/90 | 4.9% | 4.6% | 4.6% | 5.0% |

Revenue with a 10/90 split exceeds 5% with every method, the unadjusted one included: the known limit
of tests of means with skewed outcomes.

### 6.2 What it gains

Variance of the estimate over the unadjusted one's (lower is better):

| Outcome | Rows, split | Linear | Prediction | Prediction + all covariates |
|---|---|---|---|---|
| nonlinear | 2,000, 10/90 | 0.63 | **0.54** | 0.58 |
| nonlinear | 500, 50/50 | 0.63 | 0.61 | 0.60 |
| linear | 1,000, 50/50 | 0.48 | 0.51 | 0.48 |
| revenue | 3,000, 50/50 | 0.93 | 0.94 | 0.93 |
| conversion 20% | 2,000, 10/90 | 0.94 | 0.91 | 0.93 |
| conversion 20% | 1,000, 50/50 | 0.91 | 0.92 | 0.91 |
| conversion 2–5% | 2,000–5,000 | 0.99 | 0.99–1.00 | 0.99–1.00 |
| no relation, 20 covariates | 2,000, 10/90 | 1.09 | 1.00 | 1.10 |

- The gain over linear adjustment is real where the relation is curved and there are enough rows. On
  these simulated conversion and revenue outcomes it is close to nothing.
- The prediction alone costs nothing when the covariates are useless, where 20 linear covariates cost
  9%. Its estimated variance is also closer: linear adjustment's was 1.22 there, against a true 1.09.
- On 48 real metrics of about 400,000 users each, the source reports 19% less variance on average than
  linear adjustment for the pre-period metric alone (§3). That compares many covariates with one.

### 6.3 Variants

- **Centring the predictions within each fold** changes no error rate by more than 0.2 points here and no
  variance ratio. These designs are too large to show what it is for (§4).
- **All covariates next to the prediction** is asymptotically at least as good as either alone (Cohen &
  Fogarty, Corollary A.1, for models without cross-fitting). In these samples it helps when the relation
  is linear and costs precision with many weak covariates.

## 7. Checks

- **Imbalance:** the Mahalanobis check of C3.1 on the model's inputs, not on the prediction.
- **Leakage:** an input equal to the outcome within an arm, or a prediction that explains 99% of the
  control's outcome.
- **Repeated users:** a user with two rows can be in the training rows and the predicted fold. One row
  per user is assumed, as in every user-level test; `check_units` finds the others.

## 8. Sources

| Source | Tier | Read |
|---|---|---|
| Guo, Coey, Konutgan, Li, Schoener & Goldman (2021), *Machine learning for variance reduction in online experiments*, NeurIPS; arXiv:2106.07263v3 | 1 | §1–§5: Algorithm 1, Assumption 2.1, Theorem 2.1, Corollary 2.1, eq. (2.11), Remarks 2.1–2.4 |
| Chernozhukov et al. (2018), *Double/debiased machine learning for treatment and structural parameters*, Econometrics Journal; arXiv:1608.00060 | 1 | §3.4 only: repeated splits, eqs. (3.13)–(3.14), Corollary 3.3 |
| Cohen & Fogarty, *No-harm calibration for generalized Oaxaca-Blinder estimators*, arXiv:2012.09246v3 | 1 | Abstract, §3, supplement A.1: Theorem A.1, Corollary A.1 |
| Chen & Guestrin (2016), KDD; arXiv:1603.02754 | 1 | §2–§3.2: regularised tree boosting, eqs. (3)–(7), algorithms 1 and 2, shrinkage |
| Golub, Heath & Wahba (1979), *Generalized cross-validation as a method for choosing a good ridge parameter*, Technometrics 21(2); author's copy | 1 | §1: eqs. (1.2)–(1.5) |

## 9. Decisions

Made 2027-01-01: the first option in each. The alternatives are listed for the record.

1. **Estimator: the cross-fitted prediction as the covariate of Lin's regression** (§2).
   Alternatives: augmented inverse-probability weighting, which is C3.3; models per arm.
2. **Raw covariates next to the prediction: none by default, an optional short list**
   `linear_covariates` (typically the pre-period metric). Alternatives: always all of them (§6.3);
   never.
3. **Inference as `run_lin_adjustment`**: HC3 with the covariate mean's variance, the corrected score
   for 0/1 outcomes. Alternative: the source's eq. (2.11), slightly too small in small samples.
4. **Five folds, drawn within arms, from a seed that is echoed in the settings** and does not depend on
   the row order. Alternative: two folds as in the source, cheaper and more dependent on the seed.
5. **Average the predictions, centred within folds, over `repeats` splits, 5 by default** (§4); five times the fitting time (§5). Alternatives: one split by
   default; the median over splits.
6. **Learners: any object with `fit` and `predict`; boosting by default, ridge as the other built-in.**
   Alternatives: no default, the caller always names one; ridge as the default.
7. **No option to switch cross-fitting off.** The prototype shows what it does, and a model trained
   elsewhere already has a route as a covariate. The roadmap foresaw an explicit opt-out with a flag
   `no_cross_fitting`. Alternative: that opt-out, with the flag gating.
8. **Missing covariate values as in C3.1:** filled with 0 plus an indicator, so that a learner never
   sees a gap.
9. **A new method `run_ml_adjustment`** with its own row: the fields of `LinAdjustmentRow`, the model's
   inputs and its out-of-fold R². `AnalysisSettings` gains `folds`, `repeats`, `seed` where missing, and
   the learner's name. Alternative: an argument `learner` on `run_lin_adjustment`.
10. **Scope: user-level data in this method only.** An entry in `analyze()` with the covariates in the
    `AnalysisPlan` is a follow-up, for the linear adjustment as well.
11. **Validation:** a calibration module of about ten designs in a few minutes (both learners, an
    overfitting one, low rates, unequal arms, varying effects); an R notebook that repeats the
    regression on FOE's predictions and rebuilds both learners in base R on small data.

## 10. Settled during implementation

- **API.** `FrequentistEngine.run_ml_adjustment(df, target_kpi, covariates, learner="boosting", ...,
  linear_covariates=None, folds=5, repeats=5, seed=0)` returns one `MLAdjustmentRow` per challenger: the
  fields of `LinAdjustmentRow` plus `model_inputs` and `prediction_r2`. `covariates` holds "prediction" and
  the linear covariates. `linear_covariates` must be among `covariates`.
- **The seed defaults to 0** instead of being drawn when omitted. The same data then give the same
  p-value on every call, and rerunning does not become a way to look for a better one.
- **Code.** `foe/stats/learners.py` (both models), `foe/stats/cross_fitting.py` (folds, centring,
  averaging), `foe/frequentist/ml_adjustment.py`. The regression is a call of `run_lin_adjustment` on
  the prediction, so the two cannot drift apart.
- **The learner** is copied with `deepcopy` for every fit and gets the covariates less their means, missing
  values as 0 with an indicator. A training set with one outcome value is not fitted. Predictions of the
  wrong shape or not finite are refused.
- **A model without any variation in its predictions** gives the unadjusted comparison.
- **Settings.** `learner` ("boosting", "ridge" or the object's class name), `folds`, `repeats` and `seed` are
  echoed. `input_hash` equals `run_lin_adjustment`'s for the same columns.
- **Refused:** fewer than two complete rows per fold, a class instead of an object, folds below 2.
- **Default settings end to end** (centred, 2,016 experiments each): non-coverage 5.0% on the nonlinear
  outcome with 500 rows (variance ratio 0.59, linear 0.68); size 4.5% without any relation, 300 rows
  20/80 and 20 covariates (1.04, linear 2.12); 5.2% at a 20% conversion rate with 500 rows (0.94, linear
  0.93).
- **Calibration module** `test_ml_adjustment_rates`: 12 designs, 2,000 to 4,000 experiments each, about 2 minutes
  on 12 processes. Error rates 4.2–5.7%, among them 60 and 100 rows with 10 folds (4.65% and 4.75%), an
  overfitting model (4.85%) and three challengers (family-wise 4.65%).
- **R notebook 33:** 228 checks in base R, about 2 s. Ridge regression by the normal equations, boosting
  by recursion over every split point, and the whole method on FOE's folds.
