# Results and scientific limitations

## Confirmatory population analysis

- **3,372** scheduled host-sector units; **3,332** accepted after the frozen validation process; **40** documented terminal exclusions (38 astrometric-authority and two exact-TPF retrieval failures).
- **33/33** eligible predetermined deterministic replays passed.
- Preregistered two-sided Spearman correlation between target detector displacement and `|delta_f_astrometry|`: **ρ = −0.0968**, **p ≈ 2.16 × 10⁻⁸**, host-bootstrap 95% CI **[−0.1298, −0.0625]**.
- Median target displacement: **0.00524 pixels**.
- Median `|delta_f_astrometry|`: **2.39 × 10⁻⁵**, IQR **1.33 × 10⁻⁶ to 2.31 × 10⁻⁴**.
- Paired signed changes: **1,652 positive**, **1,680 negative**.

**Scientific interpretation:** The association is statistically distinguishable from zero but very small and opposite the predicted positive direction. Target displacement alone is not a direct test of the full neighboring-star/aperture-boundary geometry.

## Scene incompleteness and conditional radii

- Median deterministic scene-bound width: **0.07354**, IQR **0.02171–0.16947**.
- Median conditional known-scene radius factor: **1.13214**.
- Proportions with conditional radius multipliers greater than **1.01**, **1.05**, and **1.10**: **79.92%**, **63.60%**, and **54.05%**, respectively.

These factors express conditional effects under the simplified target-host transit assumption, not observed changes to published planet radii.

## Post-primary exploratory extension

Ten frozen systems in five pairs were examined with additional reconstructed geometric descriptors. There were **11,411 source records**, **9,661 eligible geometric neighbors**, and **4,908 aperture-relevant neighbors**. No modeled neighbor centroid changed aperture membership. Higher-change cases had a smaller minimum boundary distance in **2/5** pairs and higher summed brightness-weighted inward motion in **4/5** pairs. Brightness within the prespecified half-pixel zone favored cases in **1/3** comparable pairs. These comparisons are *descriptive, outcome-informed, and not confirmatory*.

See the original [case-series results](EXPLORATORY_GEOMETRY_CASE_SERIES_RESULTS.md) for the frozen per-system values and [scientific interpretation](EXPLORATORY_GEOMETRY_SCIENTIFIC_INTERPRETATION.md) for the limitations.

## Limitations

- A deterministic TIC source inventory can omit uncataloged stars or be affected by catalog errors.
- The model does not fully propagate uncertainties from WCS, stellar parameters, PRF applicability, saturation, or the choice of host star.
- Tier C bounding permits simultaneous worst-case placements that may not be physically realized.
- One sector per host was used in the primary analysis; excluded targets may differ from accepted targets.
- Replay and hash checks show internal consistency but do not independently establish astronomical accuracy.
- No independent high-resolution observations were used to validate actual source-level fluxes, and published planetary radii were not remeasured.
