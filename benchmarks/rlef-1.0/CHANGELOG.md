# Changelog

## 1.0 — 2026-12-04

- Package the supplied `ref` 0.7.2 source as `rlef`, with RLEF branding and version 1.0.
- Add standard Python packaging, CLI entry points and installation self-checks.
- Add MIT licensing for Longfei Hu and software citation metadata.
- Add English/Chinese guides, workflow examples and portable regression tests.
- Use RLEF cache/result names and allow `RLEF_FEFF6L` to specify a compatible executable.
- Expose CLI figure-font and DPI choices; retain Arial as the explicit default.
- Align CLI σ² lower default (previously 0.001) with the existing 0.003 Å² configuration and shell prior.
- Use bottom/left ticks and a complete frame in generated publication figures.
- Translate batch report labels to English for the public package.

Numerical parameterization, complete-first-shell selection, PPO update rules,
candidate search, variable projection and final-fitting selection logic are
retained. This is not a rerun of the model-comparison benchmark.
