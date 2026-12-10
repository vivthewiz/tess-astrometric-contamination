# Exploratory Geometry Case-Series Results

## Status

**EXPLORATORY GEOMETRY CASE SERIES COMPLETE — SCIENTIFIC REVIEW READY**

All ten frozen systems and all five frozen comparison pairs completed. Every design, target-artifact, TPF, aperture, WCS, Version 2.1 module, and PRF authority hash passed. Target reference/observation coordinates reconciled to immutable branch records within the frozen `1e-12` pixel/degree tolerance. Source identities, row order, Tier counts, branch eligibility counts, canonical modeled-source order, endpoint identities, paired non-astrometric identity, and deterministic serialization passed.

No PRF flux calculation was rerun for this extension. Existing `T`, `K`, `U`, target fractions, astrometric differences, and radius-factor identities were validated as immutable outcomes only. None was used to construct an independent geometric descriptor.

## Prespecified summaries

| Pair | Role | Host | Eligible neighbors | Aperture-relevant | Transitions | Min boundary distance (px) | Max boundary-zone brightness | Σ brightness-weighted inward motion (px) | |Δf astrometry| |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| P01 | case | Kepler-1419 | 824 | 430 | 0 | 0.204011 | 0.333273 | 0.335881 | 0.0529465 |
| P01 | comparison | Kepler-1727 | 596 | 343 | 0 | 0.0186229 | 0.444386 | 0.136228 | 8.12781e-06 |
| P02 | case | K2-27 | 39 | 19 | 0 | 0.774685 | missing | 0.0122518 | 0.0497461 |
| P02 | comparison | K2-12 | 29 | 15 | 0 | 0.218972 | 0.000570847 | 0.00016127 | 4.69324e-08 |
| P03 | case | TOI-6002 | 3851 | 1882 | 0 | 0.00526998 | 0.133696 | 0.0330475 | 0.0419759 |
| P03 | comparison | TOI-1899 | 2011 | 1036 | 0 | 0.0181837 | 0.0390949 | 0.0258416 | 0.00858726 |
| P04 | case | K2-139 | 1434 | 727 | 0 | 0.0208109 | 0.00684983 | 0.0114223 | 0.0379283 |
| P04 | comparison | WASP-67 | 621 | 335 | 0 | 0.0127235 | 0.0238232 | 0.0115222 | 4.48119e-07 |
| P05 | case | Kepler-1140 | 225 | 108 | 0 | 0.576231 | missing | 1.04177 | 0.0354102 |
| P05 | comparison | K2-325 | 31 | 13 | 0 | 0.856498 | missing | 0.67018 | 0.00415011 |

The source-level table retains all 11,411 registry rows. Tier C coordinates remain missing, with their frozen reasons. The geometric-neighbor universe, aperture-relevant subset, boundary statuses, transitions, Policy M provenance, and exclusions are explicit per row.

## Fixed descriptive pair directions

- Large-change cases had more centroid transitions in **0/5** pairs.
- Large-change cases had a smaller minimum true-boundary distance in **2/5** pairs.
- Large-change cases had a brighter neighbor in the fixed half-pixel boundary zone in **1/3** pairs where both values were available; one or both values were missing in the other pairs because no eligible neighbor occupied the prespecified zone.
- Large-change cases had larger summed brightness-weighted inward motion in **4/5** pairs.

These are fixed descriptive direction counts, not significance tests, fitted scores, or population estimates.

## Figures

1. `aperture_geometry_pairs`: actual SPOC selected pixel cells, exposed union boundary, target positions, and aperture-relevant neighbor reference-to-observation segments for every frozen system. Motion is not amplified; hollow markers are reference epoch and filled markers are observation epoch.
2. `system_descriptor_comparison`: the four prespecified system summaries for all five frozen pairs. It contains no fitted line or optimized threshold.
3. `brightness_boundary_distance`: source-level relative brightness versus absolute true-boundary distance, faceted by frozen pair and epoch. The 0.5-pixel line is the prespecified geometric zone.

## Scope

This is an additive, outcome-informed exploratory case series. It does not revise the preregistered H1 result, provide independent observational validation, remeasure planetary radii, or establish a population mechanism.
