---
name: dataset-audit
description: Use before using a new dataset or changing labels, feature columns, preprocessing, or train/test split strategy
---

# Dataset audit for network intrusion detection

Before training, inspect and document:

1. Source, version/date, license, terms of use, provenance, and checksum.
2. Unit of observation: packet, flow, session, window, or aggregate row.
3. Whether IPv6 is genuinely present and how it is identified. Do not assume an IPv4/IPv6 mixed dataset is IPv6-specific.
4. Target label column, label definitions, label granularity, unknown/missing labels, and mapping from labels to attack families.
5. Feature names, types, units, missingness, cardinality, suspicious identifiers, and features that may encode the label or capture source.
6. Class counts and imbalance; duplicate rows and near-duplicates; correlations between rows from one host/capture/session.
7. Potential leakage fields such as source file, timestamp, capture ID, host ID, flow ID, or labels encoded in filenames/paths.

Split before fitting preprocessing. Fit imputation, scaling, encoding, feature selection, and resampling on training data only. Prefer group-aware or time-aware splits when related rows share capture/session/host context. Use stratification only when it does not break the intended independence of the evaluation.

Produce a concise audit report and a machine-readable schema summary. Do not drop columns just because they look unusual; explain why. Do not publish raw IP addresses or sensitive packet identifiers. Do not proceed to model claims until IPv6 coverage and label semantics are confirmed.
