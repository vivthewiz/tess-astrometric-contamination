"""Mission-neutral namespace for validated photometric-contamination science.

Phase 2 contains only pure scientific computations extracted from the
validated TESS/SPOC Version 1 workflow. It does not provide orchestration,
archive access, reporting, configuration, or a user interface.
"""

from .contamination import (
    catalog_predicted_target_fraction,
    crowdsap_non_target_fraction,
    predicted_neighbor_to_host_flux_ratio,
    sum_applicable_neighbor_flux_ratios,
)
from .coordinates import safe_finite_float, world_to_local_pixel
from .geometry import (
    aperture_pixel_count,
    minimum_distance_to_aperture_pixel_centers,
    nearest_pixel_in_aperture,
    position_inside_stamp,
)
from .metrics import assemble_contamination_indicators


CROWDSAP_DESCRIPTION = "SPOC model-based reference estimate"

__all__ = [
    "CROWDSAP_DESCRIPTION",
    "aperture_pixel_count",
    "assemble_contamination_indicators",
    "catalog_predicted_target_fraction",
    "crowdsap_non_target_fraction",
    "minimum_distance_to_aperture_pixel_centers",
    "nearest_pixel_in_aperture",
    "position_inside_stamp",
    "predicted_neighbor_to_host_flux_ratio",
    "safe_finite_float",
    "sum_applicable_neighbor_flux_ratios",
    "world_to_local_pixel",
]
