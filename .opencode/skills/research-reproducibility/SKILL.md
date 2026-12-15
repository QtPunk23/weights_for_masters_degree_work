---
name: research-reproducibility
description: Use when running experiments or preparing scientific tables, methods, plots, and reproducibility records for the thesis
---

# Research reproducibility and reporting

For each experiment, save a compact record with:

- experiment ID and date;
- research question and hypothesis;
- dataset name/version, source, license, and checksum;
- exact feature list/order and target-label mapping;
- split strategy and split/group identifiers;
- preprocessing and class-imbalance treatment;
- model architecture and hyperparameters;
- random seed and repeat number;
- Python/library/hardware versions;
- Git commit hash and checkpoint path/hash;
- metrics with sample counts and any uncertainty estimates.

For thesis-ready outputs:

- generate tables and plots from saved machine-readable results, not manually retyped values;
- label axes, units, class names, split, and metric definitions;
- explain why the metric is relevant for intrusion detection;
- distinguish observed results from interpretation and limitations;
- never invent sources, citations, experiment results, or statistical significance;
- state when a result comes from a public benchmark rather than the user's own lab capture.

A colleague should be able to identify the exact code, data version, configuration, and checkpoint behind every reported number.
