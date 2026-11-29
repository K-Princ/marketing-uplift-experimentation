# Causal Inference Foundations

## 1. Business Problem

The business wants to understand whether sending a marketing email causes an increase in customer purchases.

A customer who receives an email may purchase, but that does not automatically mean the email caused the purchase. The customer might have purchased even without receiving the email.

The goal of uplift modeling is to estimate the incremental impact of a marketing intervention on customer behavior.

## 2. Experiment Definition

This project uses the Hillstrom Email Marketing Dataset.

The dataset contains three experimental groups:

- **Mens E-Mail:** Customers assigned to the men's email campaign.
- **Womens E-Mail:** Customers assigned to the women's email campaign.
- **No E-Mail:** Customers assigned to the no-email control group.

For the initial binary treatment-effect analysis:

- Treatment group: Mens E-Mail
- Control group: No E-Mail
- Excluded initially: Womens E-Mail

Treatment indicator:

- `T = 1`: Customer received Mens E-Mail.
- `T = 0`: Customer received No E-Mail.

Primary outcome:

- `conversion`: Whether the customer made a purchase.

Secondary outcomes:

- `visit`: Whether the customer visited the website.
- `spend`: Customer spending.

## 3. Potential Outcomes Framework

Causal inference uses the potential outcomes framework.

For each customer, we define two potential outcomes:

- `Y(1)`: Outcome if the customer receives the marketing email.
- `Y(0)`: Outcome if the customer does not receive the marketing email.

Only one potential outcome can be observed for each customer.

If a customer receives the email, we observe `Y(1)`, but cannot directly observe `Y(0)` for that same customer.

This is known as the fundamental problem of causal inference.

## 4. Individual Treatment Effect (ITE)

The Individual Treatment Effect is:

`ITE = Y(1) - Y(0)`

It represents the treatment's effect on an individual customer.

However, because we cannot observe both potential outcomes for the same customer, the true individual treatment effect cannot be directly calculated.

Uplift models estimate treatment effects using information from groups of customers.

## 5. Average Treatment Effect (ATE)

The Average Treatment Effect measures the average impact of treatment across the population.

Mathematically:

`ATE = E[Y(1) - Y(0)]`

In our project, ATE represents the average incremental effect of sending the Mens E-Mail campaign compared with sending no email.

For example:

- Treatment conversion rate: 1.25%
- Control conversion rate: 0.57%
- Approximate difference: +0.68 percentage points.

This is an observed experimental group difference. Its causal interpretation depends on the experiment design and assumptions.

## 6. Conditional Average Treatment Effect (CATE)

The Conditional Average Treatment Effect measures the average treatment effect for customers with particular characteristics.

Mathematically:

`CATE(X) = E[Y(1) - Y(0) | X]`

Here, `X` represents pre-treatment customer characteristics.

For example:

- New customers may respond differently to marketing emails than returning customers.
- Customers with high historical spending may respond differently from low-spending customers.

CATE helps identify customer segments that may benefit more or less from a marketing campaign.

## 7. Propensity Modeling vs. Uplift Modeling

These are different predictive problems.

### Propensity Modeling

Propensity modeling estimates the probability that a customer will purchase.

Example:

A customer has a 90% predicted probability of purchasing.

However, this does not tell us whether sending a marketing email will change that customer's behavior.

### Uplift Modeling

Uplift modeling estimates the incremental effect of treatment on a customer's expected outcome.

Example:

| Customer | Purchase probability with email | Purchase probability without email | Estimated uplift |
|---|---:|---:|---:|
| A | 90% | 85% | +5 percentage points |
| B | 30% | 10% | +20 percentage points |

Customer B has greater estimated uplift, even though Customer A has a higher purchase probability.

If campaign costs and customer values are equal, Customer B may be the better marketing target.

## 8. Four Conceptual Uplift Segments

Customers can be conceptually divided into four groups based on their potential responses to treatment.

### 1. Persuadables

Customers who are unlikely to purchase without treatment but likely to purchase with treatment.

They have positive uplift and are attractive marketing targets.

### 2. Sure Things

Customers who are likely to purchase whether or not they receive treatment.

They have little incremental benefit from the campaign.

### 3. Lost Causes

Customers who are unlikely to purchase regardless of treatment.

Marketing emails may have little effect on their behavior.

### 4. Sleeping Dogs

Customers who are less likely to purchase when they receive treatment.

They have negative uplift and may