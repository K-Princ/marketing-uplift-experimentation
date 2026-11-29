
# Baseline Causal Effect Analysis

## 1. Executive Summary

This analysis estimates the average treatment effect (ATE) of the Mens E-Mail marketing campaign compared with the No E-Mail control group using the Hillstrom Email Marketing Dataset.

The experiment includes 42,613 customers:

- Treatment group (Mens E-Mail): 21,307 customers
- Control group (No E-Mail): 21,306 customers

The primary outcome is customer conversion. Website visits and customer spend are treated as secondary outcomes.

The results show positive and statistically significant differences for all three outcomes. These findings remain statistically significant after applying the Bonferroni correction for multiple hypothesis testing.

The baseline analysis provides an overall treatment-effect benchmark before developing machine learning uplift models.

## 2. Experiment Definition

### 2.1 Treatment and Control

The original dataset contains three campaign groups:

- Mens E-Mail
- Womens E-Mail
- No E-Mail

For this initial binary experiment:

| Group | Definition | Treatment indicator |
|---|---|---:|
| Mens E-Mail | Customers assigned to the men's email campaign | 1 |
| No E-Mail | Customers assigned to receive no email | 0 |

The Womens E-Mail group is excluded from this initial comparison.

### 2.2 Outcomes

| Outcome | Type | Role |
|---|---|---|
| conversion | Binary (0/1) | Primary |
| visit | Binary (0/1) | Secondary |
| spend | Continuous | Secondary |

The primary business objective is to understand whether sending the marketing email increases customer conversion compared with sending no email.

### 2.3 Sample Sizes

| Group | Customers |
|---|---:|
| Treatment | 21,307 |
| Control | 21,306 |
| Total | 42,613 |

The treatment and control groups have nearly identical sample sizes.

## 3. Statistical Methodology

### 3.1 Average Treatment Effect

The baseline treatment effect is estimated using the difference in average outcomes between the treatment and control groups:

ATE = E[Y | T=1] - E[Y | T=0]

Where:

- Y represents the outcome.
- T=1 represents the treatment group.
- T=0 represents the control group.

A positive ATE indicates that the treatment group has a higher average outcome than the control group.

### 3.2 Binary Outcomes

Conversion and visit are binary outcomes.

The analysis uses:

- Difference in proportions to estimate the ATE.
- Newcombe confidence interval for the difference in proportions.
- Two-proportion z-test to evaluate statistical significance.

The null hypothesis is:

H0: p_treatment - p_control = 0

The alternative hypothesis is:

H1: p_treatment - p_control != 0

### 3.3 Continuous Outcome

Customer spend is a continuous outcome.

The analysis uses:

- Difference in group means to estimate the ATE.
- Welch-Satterthwaite confidence interval.
- Welch's independent two-sample t-test.

Welch's test does not assume equal population variances between the two groups.

### 3.4 Multiple Hypothesis Testing

Three outcomes are tested. Conducting multiple statistical tests increases the chance of obtaining at least one false-positive result.

To address this issue, the analysis applies the Bonferroni correction.

The family-wise significance level is:

alpha = 0.05

The per-test significance threshold is:

alpha_adjusted = 0.05 / 3 = 0.016667

Adjusted p-values are calculated as:

p_adjusted = min(p_raw * number_of_tests, 1)

A result is considered statistically significant after correction when:

p_adjusted < 0.05

The confidence intervals reported below are unadjusted 95% confidence intervals. The Bonferroni correction in this analysis is applied to the p-values and significance decisions.

## 4. Baseline Treatment Effect Results

### 4.1 Conversion

| Metric | Result |
|---|---:|
| Treatment conversion rate | 1.2531% |
| Control conversion rate | 0.5726% |
| ATE | +0.6805 percentage points |
| 95% confidence interval | [0.5014, 0.8641] percentage points |
| Raw p-value | 1.523224e-13 |
| Adjusted p-value | 4.569671e-13 |
| Statistical test | Two-proportion z-test |

Interpretation:

The Mens E-Mail treatment group had a conversion rate approximately 0.68 percentage points higher than the No E-Mail control group.

The confidence interval is entirely above zero, and the Bonferroni-adjusted p-value is below 0.05.

The conversion result is statistically significant after multiple-testing correction.

### 4.2 Website Visit

| Metric | Result |
|---|---:|
| Treatment visit rate | 18.2757% |
| Control visit rate | 10.6167% |
| ATE | +7.6590 percentage points |
| 95% confidence interval | [6.9953, 8.3227] percentage points |
| Raw p-value | 5.685165e-112 |
| Adjusted p-value | 1.705550e-111 |
| Statistical test | Two-proportion z-test |

Interpretation:

The treatment group had a website visit rate approximately 7.66 percentage points higher than the control group.

The result remains statistically significant after Bonferroni correction.

This suggests that the email campaign was associated with a substantial increase in customer visits.

### 4.3 Customer Spend

| Metric | Result |
|---|---:|
| Treatment average spend | $1.422617 |
| Control average spend | $0.652789 |
| ATE | +$0.769827 per customer |
| 95% confidence interval | [$0.485140, $1.054515] |
| Raw p-value | 1.163815e-07 |
| Adjusted p-value | 3.491445e-07 |
| Statistical test | Welch's t-test |

Interpretation:

The treatment group spent approximately $0.77 more per customer on average than the control group.

The confidence interval is entirely above zero, and the Bonferroni-adjusted p-value is below 0.05.

The result remains statistically significant after multiple-testing correction.

Customer spend is highly right-skewed and contains many zero values. The mean is therefore sensitive to high-spending customers. The result should be interpreted as a difference in average spend, not a typical customer's spending increase.

## 5. Consolidated Results

| Outcome | ATE | Raw p-value | Adjusted p-value | Significant after correction? |
|---|---:|---:|---:|---|
| Conversion | +0.6805 pp | 1.523224e-13 | 4.569671e-13 | Yes |
| Visit | +7.6590 pp | 5.685165e-112 | 1.705550e-111 | Yes |
| Spend | +$0.769827 | 1.163815e-07 | 3.491445e-07 | Yes |

All three outcomes remain statistically significant after applying the Bonferroni correction at a family-wise significance level of 0.05.

## 6. Business Interpretation

The baseline results indicate that the Mens E-Mail campaign performed better than the No E-Mail control group across the three measured outcomes.

Key observations:

1. The campaign was associated with a higher customer conversion rate.
2. The campaign was associated with a higher website visit rate.
3. Average customer spend was higher in the treatment group.
4. All three statistical results remained significant after multiple-testing correction.

However, these are overall average treatment effects.

They do not tell us which individual customers are most likely to respond incrementally to the campaign.

For example, a customer who is already highly likely to purchase without receiving an email may not be the best customer to target.

The next stage of this project will investigate heterogeneous treatment effects and estimate customer-level uplift.

## 7. Limitations and Assumptions

### 7.1 Historical Experiment

The analysis uses a historical marketing experiment dataset.

The causal interpretation depends on the original treatment assignment process and the assumptions of the experiment.

### 7.2 Average Effects Only

The baseline analysis estimates overall average treatment effects.

It does not identify individual treatment effects or customer-level conditional average treatment effects.

### 7.3 Spend Distribution

Customer spend is right-skewed and zero-heavy.

The Welch t-test estimates a difference in means, but the distribution should be considered when interpreting the result. The earlier exploratory analysis also used bootstrap inference as a complementary check.

### 7.4 Multiple Testing

Bonferroni correction was applied to the three outcome p-values.

The confidence intervals shown in this report are unadjusted 95% intervals and should not be interpreted as simultaneous family-wise confidence intervals.

### 7.5 Causal Assumptions

Causal interpretation requires appropriate treatment assignment, consistency, positivity, and no interference between customers.

Statistical significance alone does not prove that these assumptions hold.

## 8. Conclusion

The baseline analysis estimates positive average treatment effects for conversion, website visits, and customer spend.

All three outcomes remain statistically significant after Bonferroni correction.

These results establish a useful benchmark for the next stage of the project: developing machine learning models that estimate heterogeneous treatment effects and identify customers who are likely to generate incremental value from marketing campaigns.

The central objective is to move from:

"Who is likely to purchase?"

to:

"Whose purchasing behavior is most likely to change because of the marketing treatment?"
