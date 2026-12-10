"""Frozen Version 2.1 nearest-stored-phase Policy M.

Phase selection is independent on detector row and column.  The final
half-cell is completed physically at the next integer anchor; it is never
represented by Python index ``-1``.  No phase interpolation, residual shift,
resampling, convolution, normalization, or clipping occurs here.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from pathlib import Path

import numpy as np

from .placement import PlacementInput, PlacementResult, place_prf


class PhaseSelectionError(ValueError):
    """Raised when a Version 2.1 phase-selection request is invalid."""


@dataclass(frozen=True)
class AxisPhaseSelection:
    """Complete provenance for one independent Policy M detector axis."""

    original_fraction: float
    scaled_sample_coordinate: float
    rounded_sample: int
    stored_phase: int
    anchor_offset: int
    periodic_completion: bool
    rounding_rule: str = "round-to-nearest-even"


@dataclass(frozen=True)
class DetectorPhaseSelection:
    """Policy M selection and physical base/effective integer anchors."""

    source_detector_row: float
    source_detector_column: float
    base_anchor_row: int
    base_anchor_column: int
    row: AxisPhaseSelection
    column: AxisPhaseSelection
    effective_anchor_row: int
    effective_anchor_column: int
    nsamp: int = 9
    policy: str = "Version 2.1 Policy M periodic nearest stored phase"


@dataclass(frozen=True)
class PolicyMPlacementResult:
    """Frozen placement result plus original Policy M coordinate provenance."""

    selection: DetectorPhaseSelection
    effective_anchor_row: int
    effective_anchor_column: int
    placement: PlacementResult


def _finite_nonboolean(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise PhaseSelectionError(f"{name} must be a finite real value; found {value!r}.")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise PhaseSelectionError(f"{name} must be a finite real value; found {value!r}.")
    return numeric


def nearest_stored_phase(fraction: float, *, nsamp: int = 9) -> AxisPhaseSelection:
    """Apply the exact nearest-even Policy M rule to one fraction in ``[0,1)``."""

    if isinstance(nsamp, bool) or not isinstance(nsamp, int) or nsamp != 9:
        raise PhaseSelectionError("Frozen Version 2.1 Policy M requires NSAMP=9.")
    f = _finite_nonboolean(fraction, "fraction")
    if not 0.0 <= f < 1.0:
        raise PhaseSelectionError(f"fraction must lie in [0, 1); found {fraction!r}.")
    scaled = nsamp * f
    rounded = int(round(scaled))
    if rounded < nsamp:
        phase, offset = nsamp - 1 - rounded, 0
    elif rounded == nsamp:
        phase, offset = nsamp - 1, 1
    else:  # defensive: impossible on the validated domain
        raise PhaseSelectionError(f"Rounded sample {rounded} is outside the Policy M domain.")
    return AxisPhaseSelection(
        f, scaled, rounded, phase, offset, offset == 1,
    )


def detector_phase_selection(
    detector_row: float, detector_column: float, *, nsamp: int = 9,
) -> DetectorPhaseSelection:
    """Split detector coordinates by mathematical floor and apply Policy M."""

    row = _finite_nonboolean(detector_row, "detector_row")
    column = _finite_nonboolean(detector_column, "detector_column")
    base_row, base_column = math.floor(row), math.floor(column)
    row_selection = nearest_stored_phase(row - base_row, nsamp=nsamp)
    column_selection = nearest_stored_phase(column - base_column, nsamp=nsamp)
    return DetectorPhaseSelection(
        row, column, base_row, base_column, row_selection, column_selection,
        base_row + row_selection.anchor_offset,
        base_column + column_selection.anchor_offset, nsamp,
    )


def select_phase_array(
    phase_prfs: np.ndarray, selection: DetectorPhaseSelection,
) -> np.ndarray:
    """Return an exact copy of the single stored phase selected by Policy M."""

    if not isinstance(phase_prfs, np.ndarray) or phase_prfs.shape != (9, 9, 13, 13):
        raise PhaseSelectionError(
            f"phase_prfs must have shape (9, 9, 13, 13); found {getattr(phase_prfs, 'shape', None)}."
        )
    if not np.issubdtype(phase_prfs.dtype, np.number) or np.iscomplexobj(phase_prfs):
        raise PhaseSelectionError("phase_prfs must have a real numeric dtype.")
    if not np.all(np.isfinite(phase_prfs)):
        raise PhaseSelectionError("phase_prfs must contain only finite values.")
    return np.array(
        phase_prfs[selection.row.stored_phase, selection.column.stored_phase],
        copy=True,
    )


def _expand_provenance(values: tuple, name: str) -> tuple:
    if len(values) == 1:
        return (values[0],) * 4
    if len(values) != 4:
        raise PhaseSelectionError(f"{name} must contain one or four entries.")
    return values


def place_policy_m_prf(
    prf_array: np.ndarray, selection: DetectorPhaseSelection, *,
    output_origin_row: int, output_origin_column: int,
    output_shape: tuple[int, int], destination_domain: str,
    camera: int, ccd: int, model_start_sector: int, version: str,
    nsamp: int, prf_resolution: float,
    detector_interpolation_weights: tuple[float, ...],
    detector_contributing_coordinates: tuple[tuple[float, float], ...],
    detector_source_paths: tuple[Path, ...], coordinate_provenance: str,
) -> PolicyMPlacementResult:
    """Place one selected PRF at Policy M's physical effective integer anchor."""

    weights = tuple(float(value) for value in detector_interpolation_weights)
    coordinates = _expand_provenance(tuple(detector_contributing_coordinates), "detector coordinates")
    paths = _expand_provenance(tuple(Path(path) for path in detector_source_paths), "detector paths")
    if len(weights) == 1:
        weights = (weights[0], 0.0, 0.0, 0.0)
    elif len(weights) != 4:
        raise PhaseSelectionError("detector interpolation weights must contain one or four entries.")
    # The frozen Version 2 placement API validates its own continuous reversed
    # phase-coordinate provenance against the coordinate it receives.  Policy
    # M has already selected the phase and physically advanced the anchor, so
    # the placement adapter presents that effective anchor as an exact phase-8
    # node.  The actual selected phases and both anchor offsets remain, without
    # reinterpretation, in the enclosing DetectorPhaseSelection provenance.
    placement_phase_index = (8, 8)
    request = PlacementInput(
        prf_array=prf_array,
        source_detector_row=float(selection.effective_anchor_row),
        source_detector_column=float(selection.effective_anchor_column),
        anchor_row=selection.effective_anchor_row,
        anchor_column=selection.effective_anchor_column,
        fractional_row=0.0, fractional_column=0.0,
        coordinate_tolerance=0.0,
        phase_row_coordinate=8.0,
        phase_column_coordinate=8.0,
        phase_interpolation_weights=(1.0, 0.0, 0.0, 0.0),
        phase_contributing_indices=(placement_phase_index,) * 4,
        phase_wrapped=False,
        detector_interpolation_weights=weights,
        detector_contributing_coordinates=coordinates,
        detector_source_paths=paths,
        camera=camera, ccd=ccd, model_start_sector=model_start_sector,
        version=version, nsamp=nsamp, prf_resolution=prf_resolution,
        coordinate_provenance=(
            f"{coordinate_provenance}; Version 2.1 Policy M original detector "
            f"coordinate=({selection.source_detector_row!r}, {selection.source_detector_column!r}), "
            f"base anchor=({selection.base_anchor_row}, {selection.base_anchor_column}), "
            f"effective anchor=({selection.effective_anchor_row}, {selection.effective_anchor_column})"
        ),
        output_origin_row=output_origin_row,
        output_origin_column=output_origin_column, output_shape=output_shape,
        destination_domain=destination_domain,
    )
    return PolicyMPlacementResult(
        selection, selection.effective_anchor_row, selection.effective_anchor_column,
        place_prf(request),
    )
