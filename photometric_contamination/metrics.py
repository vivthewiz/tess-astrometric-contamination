"""Assembly of validated Version 1 contamination indicators."""

import numpy as np

from .contamination import (
    catalog_predicted_target_fraction,
    sum_applicable_neighbor_flux_ratios,
)


def assemble_contamination_indicators(
    neighbor_tic_ids,
    neighbor_flux_ratios,
    neighbor_inside_stamp,
    neighbor_in_aperture,
    neighbor_aperture_distances,
):
    """Assemble the validated host-level catalog contamination indicators.

    Scientific purpose: reproduce script 34's neighbor-loop aggregation.
    Parameters are equally sized iterables, in catalog-neighbor order, of TIC
    IDs, predicted neighbor/host flux ratios, inside-stamp booleans,
    nearest-pixel aperture booleans, and distances to aperture-pixel centers.
    Returns a dictionary using the Version 1 geometry CSV field names.
    Assumptions: the brightest ratio is selected across all finite catalog
    neighbors, while the summed ratio includes only finite ratios marked inside
    the aperture. Minimum distance uses all finite distances. Missing ratios and
    distances are ignored, never converted to zero. Zero neighbors or no finite
    applicable ratios preserve NaN flux metrics and predicted target fraction.
    No interpretation, threshold, classification, or risk score is produced.
    Provenance: extracted without algorithm changes from the neighbor-processing
    and ``geometry_rows`` assembly in
    ``code/34_run_full_hwc_tpf_geometry.py``.
    """
    tic_ids = list(neighbor_tic_ids)
    flux_ratios = list(neighbor_flux_ratios)
    inside_stamp = list(neighbor_inside_stamp)
    in_aperture = list(neighbor_in_aperture)
    aperture_distances = list(neighbor_aperture_distances)
    brightest_ratio = np.nan
    brightest_tic = ""
    minimum_aperture_distance = np.nan
    for tic_id, flux_ratio, aperture_distance in zip(
        tic_ids, flux_ratios, aperture_distances
    ):
        if np.isfinite(flux_ratio) and (
            not np.isfinite(brightest_ratio) or flux_ratio > brightest_ratio
        ):
            brightest_ratio = flux_ratio
            brightest_tic = tic_id
        if np.isfinite(aperture_distance) and (
            not np.isfinite(minimum_aperture_distance)
            or aperture_distance < minimum_aperture_distance
        ):
            minimum_aperture_distance = aperture_distance

    ratio_sum = sum_applicable_neighbor_flux_ratios(flux_ratios, in_aperture)
    target_fraction = catalog_predicted_target_fraction(ratio_sum)
    return {
        "catalog_neighbors_tested": len(tic_ids),
        "neighbors_with_centroids_inside_stamp": int(sum(inside_stamp)),
        "neighbors_with_nearest_pixel_in_aperture": int(sum(in_aperture)),
        "minimum_neighbor_distance_to_aperture_pixels": (
            minimum_aperture_distance
        ),
        "brightest_neighbor_tic_id": brightest_tic,
        "brightest_neighbor_to_host_flux_ratio": brightest_ratio,
        "sum_predicted_flux_ratio_for_centroids_in_aperture": ratio_sum,
        "predicted_target_fraction_from_catalog_neighbors": target_fraction,
    }
