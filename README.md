# Astrometrically Informed TESS Photometric Contamination

**Independent computational astrophysics research | Vivien Chen | 2026**

**Research question:** How does propagating stellar catalog positions to the actual TESS observation epoch change modeled photometric contamination, and how much additional uncertainty comes from neighboring stars with incomplete astrometry?

This project models the influence of stellar astrometry and crowded detector scenes on the light fractions measured within archived TESS photometric apertures. The primary analysis compared **reference-epoch versus observation-epoch** coordinates while holding the underlying stellar inventories, brightness measurements, apertures, and photometric response modeling fixed. A separate deterministic bounding procedure accounted for cataloged stars whose positions could not be defensibly propagated.

## At a glance

| Research element | Result or scope |
|---|---|
| Predefined TESS host-sector observations | 3,372 |
| Accepted hosts after frozen validation | 3,332 |
| Eligible deterministic replays | 33/33 passed |
| Preregistered Spearman association | ρ = −0.0968, two-sided p ≈ 2.16 × 10⁻⁸ |
| Median absolute change in known-scene target-light fraction | 2.39 × 10⁻⁵ |
| Median width of deterministic incomplete-scene bounds | 0.07354 |
| Median conditional known-scene radius-correction factor | 1.13214 |
| Follow-up exploratory geometry study | 10 systems in 5 frozen comparison pairs |

**Interpretation:** The measured correlation was *weak and negative*, contrary to the anticipated positive direction. The exploratory geometry study yielded mixed evidence and did not identify a causal mechanism. The radius factors are **conditional model calculations**, not corrections applied to published planet radii. No transit light curves were refitted or planetary radii independently remeasured.

## Computational approach

1. **Deterministic host/observation selection:** Identify transit-host records, require exact TIC target identities and eligible archived SPOC 120-second target-pixel files, and select one eligible sector per host.
2. **Aperture and catalog scene construction:** Preserve the archived selected-pixel mask, query neighboring TIC sources, retain documented incomplete records, and freeze the source inventory before comparing conditions.
3. **Astrometric propagation:** Use authoritative Gaia DR2 five-parameter solutions (with one prespecified catalog exception) to propagate sources from the catalog reference epoch to each observation midpoint; do not invent positions for Tier C sources.
4. **Detector-level forward modeling:** Project coordinates using WCS, evaluate calibrated TESS pixel response functions (PRFs), and integrate modeled source contributions over the same SPOC aperture for both epoch conditions.
5. **Incomplete-scene uncertainty:** Bound possible additional contaminating flux from insufficiently positioned sources using the frozen model's permitted PRF placements, rather than assuming zero motion.
6. **Statistical analysis and audit:** Calculate paired target-light-fraction changes, the preregistered Spearman association and bootstrap interval, validation checks, and deterministic replay checks.

For the scientific constraints and interpretation, see [Methodology](docs/METHODOLOGY.md), [Results and limitations](docs/RESULTS_AND_LIMITATIONS.md), and [Validation](validation/README.md).

## Research artifacts in this portfolio

### Source Code and Testing
- [Original Python modeling modules](photometric_contamination/) — 18 modules implementing astrometry, PRF modeling, aperture integration, contamination calculations, and deterministic uncertainty bounds.
- [Scientific validation tests](tests/) — 9 selected original test scripts covering numerical calculations, placement conventions, and Version 2.1 safeguards.
- [Validation documentation](validation/README.md) — computational consistency checks and deterministic replay results.

### Primary Research Figures
- [Astrometric Displacement vs. Contamination Change](figures/figure_01_astrometric_displacement_vs_abs_delta_f.png)
- [Scene-Incompleteness Bound Widths](figures/figure_02_scene_incompleteness_width_distribution.png)
- [Conditional Radius-Correction Factors](figures/figure_03_radius_correction_distribution.png)

### Exploratory Research
- [Five-Pair Geometry Comparison](figures/system_descriptor_comparison.png)
- [Exploratory Case-Series Results](docs/EXPLORATORY_GEOMETRY_CASE_SERIES_RESULTS.md)
- [Scientific Interpretation](docs/EXPLORATORY_GEOMETRY_SCIENTIFIC_INTERPRETATION.md)

### Methodology and Interpretation
- [Computational Methodology](docs/METHODOLOGY.md)
- [Results and Limitations](docs/RESULTS_AND_LIMITATIONS.md)
  
**Repository status:** This repository contains the original 18-module Python package used for the photometric contamination modeling component of the research, along with selected methodology, scientific results, and validation documentation. The full population-processing pipeline, external astronomical datasets, and complete test suite are not included in this curated release. The original scientific source files have been preserved without modifications.

**Source code:** [View the Python modules](photometric_contamination/).

## Source code and reproducibility
The computational modeling software was developed in Python using Astropy, Astroquery, NumPy, pandas, and SciPy. The original 18 Python modules are available in the [photometric_contamination](photometric_contamination/) directory. This curated release includes the core modeling components and selected scientific documentation; the full population-processing pipeline, external datasets, and complete test suite are not included.

## Authorship and acknowledgments

Research and primary software development: **Vivien Chen**. The project received guidance from school and external research mentors and assistance from AI-based coding tools during development. The final public release should describe the actual division of implementation, debugging, and validation work precisely; see [Authorship notes](docs/AUTHORSHIP.md).

## Scope and provenance

All scientific results reflect the frozen Version 2.1 analysis and the separately identified, post-primary exploratory geometry extension. The exploratory study was outcome-informed and was not a preregistered population-level hypothesis test. Hash and replay checks establish internal computational consistency, **not** independent astronomical validation.

**Data origins:** NASA Exoplanet Archive; MAST/SPOC archived TESS target-pixel files and pixel masks; TESS Input Catalog; Gaia DR2; official TESS PRF calibration assets. Refer to the associated research manuscript for full scientific references and methodological definitions.
