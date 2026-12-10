"""Version 2.1 scene-integration provenance adapter.

The frozen Version 2 contamination engine treats ``coordinate_provenance`` as
one scene-wide coordinate convention and intentionally requires exact equality
across sources.  Policy M source coordinates and anchors remain available in
the enclosing :class:`DetectorPhaseSelection`; they are not part of that
shared convention string.

This module changes metadata representation only.  It does not alter a PRF,
coordinate, phase, anchor, placement array, aperture value, or flux value.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import numpy as np

from .phase_selection import (
    DetectorPhaseSelection,
    PolicyMPlacementResult,
    place_policy_m_prf,
)


SHARED_COORDINATE_CONVENTION = (
    "authoritative observation-epoch ICRS astrometry -> archived TPF WCS "
    "zero-based local coordinates (x=column, y=row) -> detector coordinates "
    "(row=TPF origin row + local y, column=TPF origin column + local x) -> "
    "NumPy [row,column] array ordering -> Version 2.1 Policy M nearest stored "
    "phase with physical +1 integer-anchor periodic completion -> official "
    "TESS PRF physical detector coordinates"
)


class CoordinateProvenanceIntegrationError(ValueError):
    """Raised when the Version 2.1 scene adapter receives inconsistent metadata."""


@dataclass(frozen=True)
class SourceSpecificPlacementProvenance:
    """Complete source-specific astrometric and Policy M placement provenance."""

    source_identifier: str
    authority_tier: Literal["A", "B"]
    astrometric_source_identity: str
    reference_epoch_jyear: float
    preserved_parallax_mas: float
    physical_distance_used: bool
    reference_ra_deg: float
    reference_dec_deg: float
    propagated_ra_deg: float
    propagated_dec_deg: float
    local_x: float
    local_y: float
    astrometric_displacement_pixels: float | None
    policy_m_selection: DetectorPhaseSelection
    detector_interpolation_weights: tuple[float, ...]
    detector_contributing_coordinates: tuple[tuple[float, float], ...]
    detector_source_paths: tuple[Path, ...]
    astrometric_provenance: str


@dataclass(frozen=True)
class SceneSourcePlacement:
    """Scene-ready placement plus its unchanged source-specific provenance."""

    policy_m_placement: PolicyMPlacementResult
    source_provenance: SourceSpecificPlacementProvenance
    shared_coordinate_convention: str


def place_policy_m_scene_source(
    prf_array: np.ndarray,
    selection: DetectorPhaseSelection,
    *,
    source_provenance: SourceSpecificPlacementProvenance,
    output_origin_row: int,
    output_origin_column: int,
    output_shape: tuple[int, int],
    destination_domain: str,
    camera: int,
    ccd: int,
    model_start_sector: int,
    version: str,
    nsamp: int,
    prf_resolution: float,
    detector_interpolation_weights: tuple[float, ...],
    detector_contributing_coordinates: tuple[tuple[float, float], ...],
    detector_source_paths: tuple[Path, ...],
    coordinate_convention: str = SHARED_COORDINATE_CONVENTION,
) -> SceneSourcePlacement:
    """Place one Policy M source with scene-invariant convention metadata.

    ``place_policy_m_prf`` retains all source coordinates, fractions, phases,
    and anchors in its structured ``selection`` result.  Its historical
    placement-input string also appends those values.  This integration adapter
    restores the placement input's documented scene-wide semantics by replacing
    only that string with ``coordinate_convention``.  Every numerical array and
    every structured source-specific field is preserved unchanged.
    """

    if not isinstance(source_provenance, SourceSpecificPlacementProvenance):
        raise CoordinateProvenanceIntegrationError(
            "source_provenance must be SourceSpecificPlacementProvenance."
        )
    if source_provenance.policy_m_selection != selection:
        raise CoordinateProvenanceIntegrationError(
            "source_provenance Policy M selection must equal the placement selection."
        )
    if not isinstance(coordinate_convention, str) or not coordinate_convention.strip():
        raise CoordinateProvenanceIntegrationError(
            "coordinate_convention must be a nonblank shared-convention string."
        )

    policy_m = place_policy_m_prf(
        prf_array,
        selection,
        output_origin_row=output_origin_row,
        output_origin_column=output_origin_column,
        output_shape=output_shape,
        destination_domain=destination_domain,
        camera=camera,
        ccd=ccd,
        model_start_sector=model_start_sector,
        version=version,
        nsamp=nsamp,
        prf_resolution=prf_resolution,
        detector_interpolation_weights=detector_interpolation_weights,
        detector_contributing_coordinates=detector_contributing_coordinates,
        detector_source_paths=detector_source_paths,
        coordinate_provenance=coordinate_convention,
    )

    placement_input = replace(
        policy_m.placement.placement_input,
        coordinate_provenance=coordinate_convention,
    )
    placement = replace(policy_m.placement, placement_input=placement_input)
    scene_policy_m = replace(policy_m, placement=placement)
    return SceneSourcePlacement(
        policy_m_placement=scene_policy_m,
        source_provenance=source_provenance,
        shared_coordinate_convention=coordinate_convention,
    )
