---
name: python-quality
description: Use when writing or refactoring Python modules, APIs, tests, packaging, or project structure
---

# Python engineering quality

- Put reusable logic in `src/ipv6_ids/`; avoid burying core logic in notebooks.
- Use type hints for public functions and clear names for feature columns, labels, and configuration values.
- Keep parsing, feature engineering, data splitting, training, evaluation, and visualization in separate modules where this improves clarity.
- Validate input shape, required columns, nulls, dtypes, and label consistency at module boundaries. Raise informative errors rather than silently coercing unknown data.
- Prefer deterministic functions and explicit parameters over hidden global state.
- Use `pathlib.Path`, structured logging, and configuration objects/files rather than hard-coded machine-specific paths.
- Avoid broad `except Exception` unless re-raising with meaningful context is necessary.
- Add tests for normal cases, boundary cases, invalid input, and regression-prone behavior.
- Use Ruff formatting/linting and Pytest. Do not treat formatting as a substitute for correctness.
- Keep dependencies minimal and do not downgrade Colab's preinstalled CUDA-enabled PyTorch without a reason.
