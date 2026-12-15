---
name: ml-experiment-design
description: Use when designing train/validation/test splits, baselines, repeated runs, ablations, or hyperparameter experiments
---

# ML experiment design

- Write down the research question and primary metric before tuning.
- Establish a transparent baseline (for example, Logistic Regression or Random Forest) before claiming value from an MLP.
- Define the split according to how data was collected. Prevent capture/session/host leakage; use chronological splits if the intended deployment predicts future traffic.
- Keep the final test set untouched until model and threshold decisions are complete. Use validation or cross-validation for selection.
- Stratify only where statistically and operationally appropriate; grouped splitting takes precedence when groups must remain isolated.
- Fix and record random seeds, package versions, feature list/order, target mapping, split IDs, and all hyperparameters.
- Keep preprocessing inside a fitted pipeline or save the fitted preprocessing state alongside the model.
- Use comparable data, splits, and evaluation protocols across baselines and neural models.
- Perform repeated seeds or cross-validation where feasible; report mean and spread rather than selecting the best run silently.
- Track compute budget and early-stopping criteria. Avoid unnecessary wide hyperparameter searches.
- Save compact experiment configuration and results to `reports/experiments/`; save model checkpoints to `models/checkpoints/`.
