# Computational methodology overview

This description is based on the completed research manuscript and does not replace the frozen Version 2.1 source, acceptance rules, calibration assets, and archived audit records.

## Paired-epoch design

A deterministic selection produced 3,372 eligible host-sector units. Exactly one earliest eligible TESS 120-second SPOC target pixel file was chosen per host, using eligibility criteria defined without reference to modeled outcomes. The original SPOC selected-pixel aperture was retained. Source inventories from TIC queries were frozen before the paired calculations.

Only **astrometric coordinate treatment** differed between the two model branches: authoritative reference-epoch stellar positions versus those propagated to the archived observation midpoint. Brightness measurements, source inventory, aperture, PRF assets, placement policy, and numerical ordering remained unchanged. The signed response was

`delta_f_astrometry = f_known,obs - f_known,ref`, where `f_known = T/(T+K)`.

`T` is modeled captured target flux and `K` is modeled captured flux from placed neighboring stars with sufficient astrometric information. The preregistered statistical test used the **absolute value** of this signed difference.

## Catalog authority

Gaia DR2 exact source IDs were used where applicable; positional replacements were not used. Tier A required authoritative, complete five-parameter solutions; Tier B was a prespecified special original-catalog state for GJ 273; Tier C sources lacked the astrometry needed for defensible placement. Missing Tier C proper motions were **not** assigned zero and no coordinates were invented for them.

For positionable sources, Astropy's `SkyCoord.apply_space_motion()` was used in the workflow before the WCS transformation to the archived detector coordinates.

## PRF and deterministic bounds

Official TESS PRF calibration FITS files and the frozen Policy M placement convention were used to integrate modeled contributions over the **original, unmodified aperture**. Tier C sources entered an upper bound on additional possible contaminating flux, rather than a predicted detector placement.

For source brightness relative to the target, `q_i = 10^[-0.4(m_i - m_target)]`. Let `U` denote the deterministic upper possible captured contribution from Tier C sources. Then:

- `f_lower = T/(T+K+U)`
- `f_upper = T/(T+K)`
- `W_scene = f_upper - f_lower`

These widths are model-based deterministic bounds, **not statistical confidence intervals**. The conditional radius multiplier under the target-host, untransited-neighbor assumption is `C_R = 1/sqrt(f_target)`; correspondingly `1/sqrt(f_upper) <= C_R <= 1/sqrt(f_lower)`.

**Do not modify the underlying source code to match or improve this description.** If a source module's behavior differs, reconcile against the original frozen scientific records first.
