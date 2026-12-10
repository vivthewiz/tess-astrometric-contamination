"""Validated Version 1 catalog and SPOC-reference calculations."""

import numpy as np


def predicted_neighbor_to_host_flux_ratio(delta_tmag):
    """Estimate a catalog neighbor/host flux ratio from delta Tmag.

    Scientific purpose: reproduce the Version 1 magnitude-to-flux conversion.
    Parameter: ``delta_tmag`` is neighbor Tmag minus host Tmag. Returns
    ``10 ** (-0.4 * delta_tmag)`` as a float. Assumptions: the Tmag difference
    is finite and represents the catalog magnitude contrast; negative values
    legitimately produce ratios above one. Missing or non-finite input returns
    ``numpy.nan`` and is not converted to zero. Provenance: copied without
    algorithm changes from ``predicted_flux_ratio`` in
    ``code/34_run_full_hwc_tpf_geometry.py``.
    """
    if not np.isfinite(delta_tmag):
        return np.nan
    return float(10 ** (-0.4 * delta_tmag))


def sum_applicable_neighbor_flux_ratios(flux_ratios, in_aperture):
    """Sum finite neighbor flux ratios whose centroids map to the aperture.

    Scientific purpose: reproduce the Version 1 in-aperture catalog flux sum.
    Parameters: ``flux_ratios`` and ``in_aperture`` are equally sized iterables
    in neighbor-processing order. Returns the floating-point sum when at least
    one finite ratio is applicable; otherwise returns ``numpy.nan``. Assumptions:
    applicability is the validated nearest-pixel aperture boolean. Missing or
    non-finite ratios are ignored, not replaced with zero. A zero-neighbor input
    therefore returns NaN. Provenance: extracted without algorithm changes from
    the ``ratio_sum_in_aperture`` accumulation in
    ``code/34_run_full_hwc_tpf_geometry.py``.
    """
    ratio_sum = 0.0
    ratio_available = False
    for flux_ratio, applicable in zip(flux_ratios, in_aperture):
        if np.isfinite(flux_ratio) and applicable:
            ratio_sum += flux_ratio
            ratio_available = True
    return ratio_sum if ratio_available else np.nan


def catalog_predicted_target_fraction(summed_in_aperture_flux_ratio):
    """Calculate the catalog-predicted target fraction.

    Scientific purpose: preserve the Version 1 conversion from summed catalog
    neighbor/host flux ratio to target fraction. Parameter:
    ``summed_in_aperture_flux_ratio`` is the finite applicable-neighbor sum.
    Returns ``1 / (1 + sum)`` as a float. Assumptions: no clipping or fallback
    is applied. Missing/non-finite input returns ``numpy.nan``; consequently the
    zero-neighbor missing-metric behavior is preserved. Provenance: extracted
    without algorithm changes from ``predicted_target_fraction`` assembly in
    ``code/34_run_full_hwc_tpf_geometry.py``.
    """
    if not np.isfinite(summed_in_aperture_flux_ratio):
        return np.nan
    return 1.0 / (1.0 + summed_in_aperture_flux_ratio)


def crowdsap_non_target_fraction(crowdsap):
    """Calculate one minus the SPOC model-based CROWDSAP reference estimate.

    Scientific purpose: preserve the Version 1 derived SPOC reference quantity.
    Parameter: ``crowdsap`` is the SPOC model-based reference estimate. Returns
    ``1 - crowdsap`` as a float. Assumptions: CROWDSAP is not ground truth or an
    independent contamination measurement; no clipping is applied. Missing or
    non-finite input returns ``numpy.nan`` rather than zero. Provenance:
    extracted without algorithm changes from ``pipeline_non_target_fraction``
    assembly in ``code/34_run_full_hwc_tpf_geometry.py``.
    """
    if not np.isfinite(crowdsap):
        return np.nan
    return 1.0 - crowdsap
