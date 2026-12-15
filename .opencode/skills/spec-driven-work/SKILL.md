---
name: spec-driven-work
description: Use before substantial coding tasks to clarify requirements, define a small plan, and make changes verifiable
---

# Spec-driven work

1. Read `AGENTS.md` and inspect the relevant code before proposing changes.
2. Restate the goal in one or two sentences. Separate known facts from assumptions.
3. Identify the smallest set of files/modules that should change.
4. Define observable acceptance criteria: tests, expected outputs, metrics, or manual Colab checks.
5. Check whether a material prerequisite is missing (dataset schema, label column, license, split key, expected input format). Do not fabricate it.
6. For a substantial change, present a short implementation plan before editing. For a small, unambiguous change, proceed directly.
7. Implement one coherent slice at a time; update tests and documentation alongside code.
8. Finish with files changed, commands actually executed, results, unresolved risks, and any Colab-only verification needed.

Do not create layers of abstraction without a demonstrated need. Do not claim a test or experiment passed unless it ran.
