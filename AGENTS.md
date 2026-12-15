# Project instructions — IPv6 intrusion detection research

## Project goal

Develop and experimentally evaluate a machine-learning / neural-network pipeline for detecting suspicious activity in IPv6 network traffic. The work is a research prototype, not a production IDS. Do not claim that a method detects IPv6 attacks unless the dataset schema and experiments support that claim.

## Runtime split: local OpenCode vs Google Colab

- OpenCode runs locally on Windows/PowerShell and edits the Git working tree.
- Google Colab is the execution environment for training and GPU-heavy experiments.
- Do not assume a local GPU or local Colab runtime. Do not start long training jobs from local shell.
- Put reusable Python logic in `src/ipv6_ids/`; keep notebooks in `notebooks/` short and orchestration-focused.
- Notebooks should import project modules instead of containing the only copy of core algorithms.
- Make notebooks restartable from a clean Colab runtime. Include setup, data-location assumptions, configuration, and output paths.

## Research integrity and ML methodology

- Never invent dataset fields, label meanings, attack types, citations, experimental metrics, or results.
- Audit the dataset before choosing a model. Confirm that IPv6 is actually represented and determine whether labels map to the stated attack classes.
- Record dataset source, version/date, license, feature schema, label mapping, and preprocessing decisions.
- Prevent leakage: split before fitting preprocessors; fit scaling/encoding/imputation only on training data; do not use test data for model selection or threshold tuning.
- Choose the split strategy based on the data-generating process. If flows/packets from the same capture, host, or session are correlated, evaluate grouped or time-aware splitting rather than relying blindly on random row splitting.
- Report per-class precision, recall and F1, macro and weighted averages, confusion matrix, and relevant false-positive measures. For imbalance, do not report accuracy alone.
- Compare against at least one transparent baseline before arguing that a neural network is useful.
- Record seeds, split identifiers, configuration, code commit, library versions, and metrics for each experiment. Report variability when repeated runs are performed.

## Code quality

- Use type hints for public functions and meaningful docstrings for non-obvious logic.
- Keep functions small and deterministic where practical. Separate parsing, feature engineering, training, evaluation, and reporting.
- Add or update tests for preprocessing, feature extraction, label mapping, split logic, and metric calculations.
- Run `uv run ruff check .` and `uv run pytest` when relevant and available locally.
- Do not report a test as passed unless it was actually executed. Clearly distinguish local checks from Colab-only checks.
- Do not silently swallow exceptions or replace failed computations with fabricated defaults.

## Network and data safety

- Only process traffic captured in an authorized lab or datasets that may legally be used for research.
- Packet generation, active probing, and attack simulation belong only on the user's own isolated lab network.
- Do not run flood/DoS generation, unauthorized scans, or active network attacks from Google Colab. Use Colab for offline analysis/training of prepared data only.
- Do not commit raw PCAPs, private datasets, real IP/person identifiers, credentials, or confidential logs unless the user explicitly confirms that they are safe and licensed to publish.
- Prefer derived, minimized feature tables with identifiers anonymized or pseudonymized where this does not invalidate the experiment.

## GitHub and model artifacts

- Commit source code, configuration, small reports, documentation, and notebooks without bulky cell outputs.
- Store model checkpoints under `models/checkpoints/`; `.gitattributes` routes supported model formats through Git LFS.
- Keep large/raw datasets out of the repository unless there is a clear license and a reason to publish them.
- Never put PATs, OAuth tokens, API keys, passwords, private URLs, or secrets in source code, notebooks, `.env.example`, logs, or commit messages.
- Never echo secrets or print credential-bearing remotes.
- Ask before `git push`, force-push, destructive reset/clean, deleting files, rewriting history, or changing repository visibility/settings.
- Before committing, inspect `git status` and the staged diff; verify that no credentials, raw captures, or unintended outputs are included.

## Collaboration protocol

- For substantial changes, first summarize the goal, assumptions, files to change, and acceptance criteria.
- If a material detail is unknown (for example, target column or dataset license), inspect available metadata and ask one focused question only when implementation cannot safely proceed.
- Do not redesign the entire project for a small request.
- Delegate architecture review, dataset audit, implementation, and code review to the matching subagents when it adds value.
- A reviewer must return concrete findings with file/line references and severity; no vague approval such as "looks good".
