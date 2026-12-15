---
name: colab-github-workflow
description: Use when preparing Colab notebooks, transferring code between local OpenCode and Colab, or saving checkpoints/results to GitHub
---

# Google Colab + GitHub workflow

## Separation of responsibilities

- OpenCode edits the local Git working tree.
- Colab clones/pulls the repository and executes notebook cells, training, evaluation, and inference.
- Core code lives in `src/ipv6_ids/`; notebooks import the package and orchestrate runs.
- Do not assume Colab's VM persists after a session. Persist checkpoints and results deliberately.

## Notebook practices

- Make setup repeatable from a fresh runtime. Detect Python/CUDA and print relevant versions.
- Use `pip install -e .` (and the optional `ml` extra when needed) rather than copying source code into notebook cells.
- Keep paths rooted at the cloned repository; avoid personal Drive paths in committed notebooks.
- Parameterize dataset path, target column, feature list, split seed, and experiment config. Do not guess missing schema.
- Clear large outputs before committing notebooks; never save secrets in cells or outputs.

## GitHub authentication

- Use a Colab Secret named `GITHUB_TOKEN` for HTTPS push access. Grant only `Contents: Read and write` to the required repository.
- Read it from `google.colab.userdata`; never paste the token in the notebook, source, shell command, URL, output, or Git remote.
- Use a temporary `GIT_ASKPASS` helper with the token passed through the process environment. Do not print the environment or credential-bearing remote.
- Inspect `git status` and staged files before commit. Push only after explicit user approval.

## Model files

- `.gitattributes` routes model formats to Git LFS. Install Git LFS in the Colab runtime before adding checkpoints.
- Save checkpoints under `models/checkpoints/`; save metrics/config/metadata under `reports/experiments/`.
- Track model metadata: architecture, features/order, preprocessing, label map, dataset/split IDs, seed, metrics, code commit, and library versions.
- Do not add PCAPs, source datasets, caches, intermediate tensors, or credentials to Git.
- Check LFS storage/bandwidth quotas before repeatedly pushing large checkpoints. If artifact size or churn becomes excessive, propose GitHub Releases or object storage instead of silently exhausting quota.

Colab must be used for offline data analysis and model training only. Do not use managed Colab runtimes for flood/DoS generation or unauthorized network activity.
