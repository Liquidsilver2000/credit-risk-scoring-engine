# Data dictionary

All records are fictional. Monetary values are expressed in USD only to make units concrete; they do not represent real people or accounts.

| Field | Type / units | Description | Model role |
|---|---|---|---|
| `application_id` | string | Unique synthetic application identifier, `APP-000001` onward | Identifier only |
| `household_id` | string | Unique synthetic household identifier; one row per household | Identifier only |
| `annual_income` | integer USD/year | Bounded lognormal annual household income, $18,000–$250,000 | Numeric predictor |
| `income_band` | category | Under $40k, $40k–$70k, $70k–$100k, or $100k+; left-closed bands | Descriptive only |
| `credit_utilization` | ratio, 0.01–1.25 | Used credit divided by available credit; values above 1 represent over-limit use | Numeric predictor |
| `arrears_24m` | integer count, 0–12 | Simulated arrears events during the prior 24 months | Numeric predictor |
| `on_time_payment_rate` | ratio, 0.55–1.00 | Simulated share of payments made on time | Numeric predictor |
| `history_length_months` | integer months, 1–360 | Length of the synthetic credit history | Numeric predictor |
| `debt_to_income` | ratio, 0.02–1.20 | Simulated recurring debt payments divided by income | Numeric predictor |
| `outcome_12m` | binary, 0/1 | Simulated default during the following 12 months; 1 means default | Target |
| `split` | category | Train, validation, or test partition | Partition label |
| `logistic_probability` | probability, 0–1 | Fixed logistic-scorecard estimate of `outcome_12m = 1` | Derived score |
| `boosting_probability` | probability, 0–1 | Fixed gradient-boosting estimate for the same outcome | Derived score |
| `baseline_probability` | probability, 0–1 | Training default rate assigned to every row in a partition | Naive reference |
| `predicted_risk` | probability, 0–1 | Currently selected model's probability in the app | Decision input |
| `approved` | Boolean | `predicted_risk <= current cutoff` | Decision output |

## Generation assumptions

- Income follows a clipped lognormal distribution with median parameter $65,000 and multiplicative spread.
- Utilization follows a beta distribution. Arrears depend partly on utilization; on-time rate falls with arrears and very high utilization.
- History length follows a clipped gamma distribution. Debt-to-income depends on utilization, arrears, income, and Gaussian noise.
- The latent default log-odds combine all six predictors and an unobserved Gaussian household shock with standard deviation 0.70. The shock and latent probability are not included in the dataset.
- Outcomes are independent Bernoulli draws conditional on each latent probability. This guarantees noisy, imperfect prediction.

## Missingness, noise, and edge cases

The default generator creates **no missing values**. Numeric transformations reject missing or infinite inputs rather than silently imputing them. Bounded controls allow seeds 1–999,999 and 6,000–24,000 rows in the app; the generator supports 500–100,000 rows for tests.

WOE smoothing handles bins with zero events or non-events. Training quantile edges remain frozen for validation and test values, including extreme values. An empty accepted group produces N/A for accepted bad rate. Empty exports retain the CSV header. Invalid seeds, sample sizes, targets, and cutoffs raise explicit errors.
