# Selected original scientific tests

This directory contains a **curated copy of original archived test source files** used in the TESS astrometric/photometric contamination project. No test assertions or numerical expectations have been modified to prepare this public portfolio.

## Coverage and motivation

- `test_aperture_integration.py`: aperture overlap, numerical sums, edge cases and invalid input handling.
- `test_placement.py`: PRF placement, pixel-grid orientation, support boundaries and flux preservation.
- `test_contamination_engine.py`: combining target and neighboring-source light, magnitude scaling, accounting and validation errors.
- `test_detector_interpolation.py`: calibration-node recovery, interpolation weights and absence of silent normalization.
- `version2_1/test_astrometry.py`: Gaia astrometric authority, parallax and proper-motion propagation edge cases.
- `version2_1/test_phase_selection.py`: frozen Policy M phase selection and pixel-anchor boundary behavior.
- `version2_1/test_scene_incompleteness.py`: Tier C upper bounds, deterministic accumulation, and constrained calibrated PRF placements.
- `version2_1/test_version2_1.py`: incomplete-scene result handling, canonical serialization, and invalid scientific domains.
- `version2_1/test_coordinate_provenance_integration.py`: source-specific coordinate provenance and synthetic multi-source integration.

## Running the selected tests

From the **repository root**, with dependencies (notably NumPy and Astropy) installed:

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
```

These test files retain their original imports and path assumptions; they were authored in a larger research tree with `src/photometric_contamination`. The public code package currently lives at the repository root as `photometric_contamination/`. Running from the repository root is necessary for that package to remain importable without changing scientific files. Some dependencies and environment versions may differ from the original frozen research environment.

**Verification during portfolio preparation:** All selected files passed `ast.parse` syntax checks. The tests have **not** been executed successfully in the review environment because `astropy` was not installed there. Do not interpret this package as a verified, passing full research test suite.

This public collection is **not the entire validation record**. It omits external run-artifact dependent tests, original full-population runners, archival inputs, and real-target replay manifests. Frozen scientific results and their recorded internal validation are documented separately; publishing these tests does not constitute an independent end-to-end reproduction.

## Provenance

Original code and assertions are copied byte for byte from the researcher's uploaded `tests` archive. MacOS Finder metadata, Python bytecode caches, and tests requiring unavailable research modules or private staging artifacts were excluded from this curated package. The documentation in this file was produced solely for the public portfolio.
