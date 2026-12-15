# Colab notebooks

Keep notebooks thin: environment setup, data access, configuration, calls into `src/`, and
visualization. Put reusable algorithms and feature engineering in the Python package.

Before committing a notebook, clear large execution outputs and verify that no secrets, private
paths, raw PCAPs, or sensitive packet identifiers are embedded in cell outputs.
