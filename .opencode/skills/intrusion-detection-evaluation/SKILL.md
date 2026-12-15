---
name: intrusion-detection-evaluation
description: Use when evaluating a binary or multiclass intrusion-detection model, choosing thresholds, or reporting false alarms and missed attacks
---

# Evaluation for intrusion detection

- Report the confusion matrix and per-class precision, recall, and F1.
- Include macro and weighted averages; explain which average is primary and why.
- For binary detection, report false-positive rate and false-negative rate at the chosen threshold. Distinguish false alarm burden from overall accuracy.
- For multiclass classification, state whether metrics use one-vs-rest and how undefined values are handled.
- For imbalanced classes, include PR-AUC where appropriate; ROC-AUC may be reported but must not replace class-wise metrics.
- Choose decision thresholds on validation data, not the held-out test set. State the operating point.
- Compare against a baseline and, where useful, a simple rule-based reference.
- Inspect errors by class and relevant traffic conditions; do not hide poorly detected attack families in aggregate metrics.
- Ensure predictions and labels use the same class mapping and order.
- Include sample counts and confidence/variability information where feasible. Never infer real-world operational performance from one convenient split.
