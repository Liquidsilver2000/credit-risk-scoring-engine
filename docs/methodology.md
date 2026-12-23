# Methodology

## Question and scope

The project explores one decision: **what maximum predicted 12-month default risk should a fictional lender accept?** It is an educational simulation, not a deployed credit policy, financial advice, or evidence about real customers. All households and outcomes are fictional.

## Synthetic population

`data/generate_data.py` uses NumPy's PCG64 random generator with a user-controlled seed. The default run creates 12,000 applications, one per household. Annual income, credit utilization, arrears, on-time payment rate, history length, and debt-to-income ratio are generated with bounded parametric distributions and documented noise. A latent logistic equation combines these variables with an unobserved household shock. A Bernoulli draw creates the 12-month outcome. The latent probability and shock are never exported as predictors.

The generator introduces nonlinear relationships, additive noise, clipping, and imperfect information. It contains no dates, protected attributes, missing values, fraud labels, macroeconomic scenarios, or reject-inference process. Income bands are descriptive and are not model inputs.

## Partitions and leakage controls

Applications are split before fitting transformations:

| Partition | Share | Purpose |
|---|---:|---|
| Train | 60% | WOE edges, WOE estimates, and model fitting |
| Validation | 20% | Development-time model comparison |
| Test | 20% | Reported simulation results and guided decisions |

Both splits are stratified by outcome. Application and household identifiers are unique, so entity leakage cannot occur through duplicate households. There is no temporal leakage claim because the simulation has no time index.

## Logistic WOE scorecard

Each numeric predictor receives up to six quantile bins learned from training data. Duplicate edges are removed. Values outside the training range use the frozen outer bins.

For bin \(b\), smoothed weight of evidence is:

\[
WOE_b = \log\frac{(G_b+\alpha)/(G+\alpha B)}{(D_b+\alpha)/(D+\alpha B)}
\]

where \(G_b\) and \(D_b\) are non-defaults and defaults in the bin, \(G\) and \(D\) are their training totals, \(B\) is the number of observed bins, and \(\alpha=0.5\). This keeps zero-event and zero-non-event bins finite.

Logistic regression is fitted to the transformed training predictors. For applicant \(i\):

\[
\operatorname{logit}(p_i)=\beta_0+\sum_j\beta_j WOE_{ij},\qquad p_i=\frac{1}{1+e^{-\operatorname{logit}(p_i)}}
\]

The Analysis view exposes every \(\beta_j WOE_{ij}\) term. Positive contributions increase default log-odds; negative contributions decrease them. The scorecard assumes additivity on this transformed scale and may miss interactions.

## Comparison models

- **Histogram gradient boosting:** 180 iterations, learning rate 0.06, 15 maximum leaf nodes, minimum 40 samples per leaf, and L2 regularization 1.0. It receives the same raw predictors and partitions.
- **Naive baseline:** every application receives the training event rate. It anchors Brier score and has ROC AUC 0.5.

Hyperparameters are fixed in source rather than optimized on the test set. Model fitting is cached by seed and dataset size; cutoff and filter changes reuse fixed predictions.

## Metrics and decisions

- **Brier score:** mean squared error between predicted probability and observed 0/1 outcome. Lower is better.
- **ROC AUC:** probability that a randomly chosen default receives a higher score than a randomly chosen non-default. It measures ranking, not calibration.
- **Approval:** predicted risk less than or equal to the cutoff.
- **Accepted observed bad rate:** observed defaults among accepted applications divided by accepted applications. It is **N/A** when the accepted group is empty.
- **Missed defaults:** observed defaults in the rejected group.
- **Missed-default share:** rejected observed defaults divided by all observed defaults.
- **Calibration bins:** ten equal-count groups ordered by predicted risk, comparing mean prediction with observed default rate.

Brier score and ROC AUC do not change when only the decision cutoff changes. Approval counts are monotonic: raising the cutoff cannot remove an approval on fixed scores.

## Default measured findings

Seed 42, 12,000 applications, logistic scorecard, reserved test partition of 2,400:

| Setting or model | Accepted | Accepted observed bad rate | Brier | ROC AUC |
|---|---:|---:|---:|---:|
| 10% maximum predicted risk | 2,092 | 3.68% | 0.0453 | 0.7692 |
| 20% maximum predicted risk | 2,324 | 4.43% | 0.0453 | 0.7692 |
| Gradient boosting (probability metrics) | — | — | 0.0458 | 0.7449 |
| Naive baseline (probability metrics) | — | — | 0.0482 | 0.5000 |

Moving from 10% to 20% adds 232 acceptances and reduces rejected observed defaults from 45 to 19, while the accepted bad rate rises. These are synthetic measurements, not profit, loss, or production-impact estimates.

## Failure illustration and limitations

The Evaluation view includes a separate fictional stress shift. Existing defaults remain defaults and additional defaults are drawn, with greater added risk where the model expected safety. Scores stay frozen. Default seed 42 increases the stress-scenario default rate to about 31.8% and worsens Brier score substantially, illustrating calibration failure under distribution shift. Stress outcomes never replace the reported test outcome.

Real lending requires temporal validation, fairness and privacy review, reject inference, monetary decision analysis, monitoring, governance, and legal review. This project intentionally does not claim those capabilities.
