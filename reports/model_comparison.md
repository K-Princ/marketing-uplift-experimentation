
# Uplift Model Comparison: Logistic Regression vs Random Forest

## 1. Objective

Compare two T-Learner implementations for estimating heterogeneous treatment effects in the Hillstrom email marketing experiment.

The models evaluated are:

1. Logistic Regression T-Learner
2. Random Forest T-Learner

The objective is to determine whether either model can rank customers by their incremental response to the Mens E-Mail treatment.

## 2. Experimental setup

Both models use the same experimental population and evaluation procedure.

| Setting | Value |
|---|---|
| Dataset | Hillstrom Email Marketing Dataset |
| Treatment | Mens E-Mail |
| Control | No E-Mail |
| Primary outcome | Conversion |
| Total customers | 42,613 |
| Training customers | 34,090 |
| Test customers | 8,523 |
| Train/test split | 80/20 |
| Random state | 42 |
| Original features | 8 |
| Transformed features | 18 |

The preprocessing pipeline is fitted on training data only and applied to the test data.

Both models use the same test customers.

## 3. Model configurations

### Logistic Regression T-Learner

Two independent Logistic Regression models are trained:

- Treatment model: estimates conversion probability under treatment.
- Control model: estimates conversion probability under control.

Configuration:

- max_iter: 1000
- random_state: 42

Predicted uplift:

`mu1(X) - mu0(X)`

### Random Forest T-Learner

Two independent Random Forest classifiers are trained:

- Treatment model
- Control model

Configuration:

| Parameter | Value |
|---|---:|
| n_estimators | 300 |
| min_samples_leaf | 20 |
| max_features | sqrt |
| random_state | 42 |
| n_jobs | -1 |

Predicted uplift:

`mu1(X) - mu0(X)`

## 4. Overall uplift evaluation

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| AUUC | 14.355272 | 16.791051 |
| Qini coefficient | 0.858557 | 3.294336 |
| Mean predicted uplift | 0.007019 | 0.007121 |
| Median predicted uplift | 0.005082 | 0.004876 |
| Minimum predicted uplift | -0.001909 | -0.029213 |
| Maximum predicted uplift | 0.045940 | 0.069622 |
| Positive predictions | 8,498 | 6,720 |
| Negative predictions | 25 | 1,803 |

Random Forest has higher AUUC and Qini values in this evaluation.

These metrics suggest better aggregate ranking performance under the current implementation. They do not establish statistical significance or guarantee improved campaign performance.

## 5. Decile evaluation

### Logistic Regression

Observed uplift by decile:

| Decile | Observed uplift |
|---:|---:|
| 1 | 0.2303% |
| 2 | -0.6418% |
| 3 | 0.6714% |
| 4 | 1.3499% |
| 5 | 0.7081% |
| 6 | 1.1737% |
| 7 | 0.3161% |
| 8 | 1.2746% |
| 9 | 0.0530% |
| 10 | 1.1320% |

The observed uplift does not consistently decrease from the highest predicted-uplift decile to the lowest.

### Random Forest

Observed uplift by decile:

| Decile | Observed uplift |
|---:|---:|
| 1 | 0.4772% |
| 2 | 0.6856% |
| 3 | 1.3660% |
| 4 | 1.8128% |
| 5 | 0.8624% |
| 6 | 0.0309% |
| 7 | 0.1964% |
| 8 | 0.2565% |
| 9 | 0.2502% |
| 10 | 0.4153% |

Random Forest shows stronger observed uplift in several upper-ranked deciles, particularly deciles 3–5.

However, the first decile is not the strongest. The decile pattern is not perfectly monotonic.

Decile estimates are noisy because conversion is a rare outcome and each decile contains relatively few conversions.

## 6. Targeting policy comparison

Estimated incremental conversions from model-based targeting versus the average of 1,000 random targeting simulations:

| Targeting | Logistic Regression | Random Forest | Random average |
|---:|---:|---:|---:|
| 10% | 1.999 | 3.998 | 5.174 |
| 20% | -2.005 | 9.995 | 10.368 |
| 30% | 3.993 | 21.992 | 16.120 |
| 40% | 13.990 | 37.989 | 21.528 |
| 50% | 19.988 | 45.988 | 26.706 |
| 60% | 29.987 | 45.987 | 31.972 |
| 70% | 31.985 | 47.986 | 37.898 |
| 80% | 43.984 | 49.985 | 43.662 |
| 90% | 43.982 | 51.984 | 48.900 |
| 100% | 53.981 | 53.981 | 53.981 |

Random Forest has higher point estimates than random targeting between 30% and 90% targeting.

Its largest estimated advantage is at 50% targeting:

- Random Forest: 45.988 incremental conversions
- Random targeting average: 26.706
- Estimated difference: 19.282 incremental conversions

At 10% and 20%, Random Forest does not outperform the random-targeting average.

At 100%, both policies select everyone and therefore produce the same estimate.

These are point estimates, not proof of statistically significant policy improvement.

## 7. Interpretation

The Random Forest T-Learner is the stronger candidate in this initial comparison.

Evidence supporting this conclusion:

1. Higher AUUC.
2. Higher Qini coefficient.
3. More negative uplift predictions, allowing greater differentiation between customers predicted to benefit and those predicted not to benefit.
4. Better point estimates than random targeting at several targeting percentages.
5. Stronger observed uplift in several upper-ranked deciles.

However, important limitations remain:

- The test set contains relatively few conversions.
- Decile-level estimates are noisy.
- Policy estimates have uncertainty that must be quantified.
- Random-targeting simulation percentiles are not confidence intervals for model policy value.
- The Random Forest configuration has not yet been systematically tuned.
- One train/test split does not establish performance stability.
- A positive predicted uplift is not proof of an individual customer's true treatment effect.

## 8. Current conclusion

Random Forest T-Learner outperforms Logistic Regression T-Learner on the current held-out evaluation metrics and provides more promising targeting policy estimates.

It will remain the leading candidate for further investigation.

We should not yet describe it as a production-ready uplift model or claim a statistically significant business improvement.

## 9. Next steps

1. Quantify uncertainty in model-based policy estimates.
2. Evaluate ranking stability across repeated or alternative data splits.
3. Investigate hyperparameter sensitivity.
4. Compare against additional uplift modeling approaches.
5. Establish a final model selection procedure.
6. Document business assumptions and deployment limitations.
