"""Integer placement of an already interpolated TESS PRF.

This Version 2 module begins with an already detector-interpolated,
phase-resolved 13-by-13 PRF. It maps those values directly onto an integer
detector-pixel grid. It does not load or interpolate PRFs, convert detector
coordinates, resample, convolve, normalize, integrate apertures, perform
photometry, calculate contamination, or analyze targets.

Coordinate convention
---------------------
NumPy arrays use ``array[row, column]`` ordering. Under the frozen directly
represented phase convention, the integer detector anchor is the mathematical
floor of the source coordinate. PRF index ``(6, 6)`` maps to that anchor, and
``prf_array[i, j]`` maps to detector pixel center
``(anchor_row + i - 6, anchor_column + j - 6)``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real
from pathlib import Path
from typing import Literal

import numpy as np


PRF_SHAPE = (13, 13)
PRF_CENTER_INDEX = 6
LIGHT_SENSITIVE_ROW_BOUNDS = (1, 2048)
LIGHT_SENSITIVE_COLUMN_BOUNDS = (45, 2092)

DestinationDomain = Literal[
    "output",
    "light_sensitive_detector_and_output",
]

Bounds = tuple[int, int, int, int]
ArraySlices = tuple[slice, slice]
PhaseIndices = tuple[tuple[int, int], ...]
DetectorCoordinates = tuple[tuple[float, float], ...]


class PRFPlacementError(ValueError):
    """Base exception for invalid PRF placement requests."""


class PlacementArrayError(PRFPlacementError):
    """Raised when the input PRF array cannot be placed safely."""


class PlacementCoordinateError(PRFPlacementError):
    """Raised when source, anchor, fraction, origin, or shape is invalid."""


class WrappedPhaseNotSupportedError(PRFPlacementError):
    """Raised when phase provenance requires unresolved periodic wrapping."""


class PlacementMetadataError(PRFPlacementError):
    """Raised when upstream PRF metadata or provenance is inconsistent."""


@dataclass(frozen=True)
class PlacementInput:
    """Complete request and provenance for direct integer PRF placement.

    The phase and detector interpolation fields are provenance only; placement
    never recomputes either interpolation. ``coordinate_tolerance`` is a
    caller-supplied absolute tolerance used only to verify
    ``source_coordinate == anchor + fractional_coordinate``. Requiring it
    explicitly avoids embedding an unresolved hidden tolerance.
    """

    prf_array: np.ndarray
    source_detector_row: float
    source_detector_column: float
    anchor_row: int
    anchor_column: int
    fractional_row: float
    fractional_column: float
    coordinate_tolerance: float
    phase_row_coordinate: float
    phase_column_coordinate: float
    phase_interpolation_weights: tuple[float, ...]
    phase_contributing_indices: PhaseIndices
    phase_wrapped: bool
    detector_interpolation_weights: tuple[float, ...]
    detector_contributing_coordinates: DetectorCoordinates
    detector_source_paths: tuple[Path, ...]
    camera: int
    ccd: int
    model_start_sector: int
    version: str
    nsamp: int
    prf_resolution: float
    coordinate_provenance: str
    output_origin_row: int
    output_origin_column: int
    output_shape: tuple[int, int]
    destination_domain: DestinationDomain


@dataclass(frozen=True)
class PlacementResult:
    """Placed image, geometry, flux accounting, and immutable provenance.

    Bounds use inclusive detector-pixel centers in fixed order
    ``(row_min, row_max, column_min, column_max)``. Slices use normal
    half-open NumPy semantics and are ``None`` when no overlap exists.
    """

    output_array: np.ndarray
    overlap: bool
    clipping_occurred: bool
    detector_clipping_occurred: bool
    full_virtual_support_bounds: Bounds
    output_bounds: Bounds
    effective_destination_bounds: Bounds | None
    overlap_bounds: Bounds | None
    prf_slices: ArraySlices | None
    output_slices: ArraySlices | None
    complete_flux_sum: float
    placed_flux_sum: float
    omitted_flux_sum: float
    light_sensitive_detector_flux_sum: float
    outside_light_sensitive_detector_flux_sum: float
    placement_input: PlacementInput


def _finite_real(value: object, name: str) -> float:
    """Return a finite non-boolean real value."""

    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise PlacementCoordinateError(
            f"{name} must be a finite real number; found {value!r}."
        )
    numeric = float(value)
    if not math.isfinite(numeric):
        raise PlacementCoordinateError(
            f"{name} must be a finite real number; found {value!r}."
        )
    return numeric


def _integer(value: object, name: str) -> int:
    """Return a non-boolean integer value."""

    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (Integral, np.integer)
    ):
        raise PlacementCoordinateError(
            f"{name} must be an integer; found {value!r}."
        )
    return int(value)


def _positive_integer(value: object, name: str) -> int:
    """Return a positive integer value."""

    integer = _integer(value, name)
    if integer <= 0:
        raise PlacementCoordinateError(
            f"{name} must be positive; found {value!r}."
        )
    return integer


def _validate_prf_array(prf_array: object) -> np.ndarray:
    """Validate the frozen 13-by-13 finite numeric PRF contract."""

    if not isinstance(prf_array, np.ndarray):
        raise PlacementArrayError(
            f"prf_array must be a NumPy array; found "
            f"{type(prf_array).__name__}."
        )
    if prf_array.shape != PRF_SHAPE:
        raise PlacementArrayError(
            f"prf_array must have shape {PRF_SHAPE}; found {prf_array.shape}."
        )
    if (
        not np.issubdtype(prf_array.dtype, np.number)
        or np.issubdtype(prf_array.dtype, np.complexfloating)
    ):
        raise PlacementArrayError(
            f"prf_array must have a real numeric dtype; found "
            f"{prf_array.dtype}."
        )
    if not np.all(np.isfinite(prf_array)):
        raise PlacementArrayError("prf_array must contain only finite values.")
    return prf_array


def _validate_weights(
    weights: object,
    name: str,
    *,
    expected_length: int = 4,
) -> tuple[float, ...]:
    """Validate frozen interpolation-weight provenance."""

    if not isinstance(weights, tuple) or len(weights) != expected_length:
        raise PlacementMetadataError(
            f"{name} must be a tuple of {expected_length} weights."
        )
    numeric_weights = []
    for index, weight in enumerate(weights):
        if isinstance(weight, (bool, np.bool_)) or not isinstance(weight, Real):
            raise PlacementMetadataError(
                f"{name}[{index}] must be a finite real number; "
                f"found {weight!r}."
            )
        numeric = float(weight)
        if not math.isfinite(numeric) or numeric < 0.0 or numeric > 1.0:
            raise PlacementMetadataError(
                f"{name}[{index}] must lie in [0, 1]; found {weight!r}."
            )
        numeric_weights.append(numeric)
    if not math.isclose(
        math.fsum(numeric_weights), 1.0, rel_tol=0.0, abs_tol=1e-12
    ):
        raise PlacementMetadataError(
            f"{name} must sum to one within absolute tolerance 1e-12; "
            f"found {math.fsum(numeric_weights):.17g}."
        )
    return tuple(numeric_weights)


def _validate_metadata(request: PlacementInput) -> None:
    """Validate upstream interpolation and model provenance."""

    for name, value in (("camera", request.camera), ("CCD", request.ccd)):
        identifier = _metadata_positive_integer(value, name)
        if identifier > 4:
            raise PlacementMetadataError(
                f"{name} must be an integer from 1 through 4; found {value!r}."
            )
    _metadata_positive_integer(
        request.model_start_sector, "model_start_sector"
    )
    nsamp = _metadata_positive_integer(request.nsamp, "NSAMP")
    if nsamp <= 1:
        raise PlacementMetadataError(
            f"NSAMP must be greater than one; found {request.nsamp!r}."
        )
    if not isinstance(request.version, str) or not request.version.strip():
        raise PlacementMetadataError("version must be a nonblank string.")
    if (
        not isinstance(request.coordinate_provenance, str)
        or not request.coordinate_provenance.strip()
    ):
        raise PlacementMetadataError(
            "coordinate_provenance must be a nonblank string."
        )

    resolution = _metadata_finite_real(
        request.prf_resolution, "prf_resolution"
    )
    if resolution <= 0.0:
        raise PlacementMetadataError(
            f"prf_resolution must be positive; found "
            f"{request.prf_resolution!r}."
        )
    _metadata_finite_real(
        request.phase_row_coordinate, "phase_row_coordinate"
    )
    _metadata_finite_real(
        request.phase_column_coordinate, "phase_column_coordinate"
    )
    _validate_weights(
        request.phase_interpolation_weights,
        "phase_interpolation_weights",
    )
    _validate_weights(
        request.detector_interpolation_weights,
        "detector_interpolation_weights",
    )

    if (
        not isinstance(request.phase_contributing_indices, tuple)
        or len(request.phase_contributing_indices) != 4
    ):
        raise PlacementMetadataError(
            "phase_contributing_indices must contain exactly four "
            "(row_phase, column_phase) pairs."
        )
    for pair in request.phase_contributing_indices:
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise PlacementMetadataError(
                "Every phase contributor must be a "
                "(row_phase, column_phase) pair."
            )
        row_phase = _metadata_integer(pair[0], "row phase index")
        column_phase = _metadata_integer(pair[1], "column phase index")
        if not (0 <= row_phase < nsamp and 0 <= column_phase < nsamp):
            raise PlacementMetadataError(
                f"Phase contributor {pair!r} lies outside "
                f"[0, {nsamp - 1}] on one or both axes."
            )

    if (
        not isinstance(request.detector_contributing_coordinates, tuple)
        or len(request.detector_contributing_coordinates) != 4
    ):
        raise PlacementMetadataError(
            "detector_contributing_coordinates must contain exactly four "
            "(detector_row, detector_column) pairs."
        )
    for pair in request.detector_contributing_coordinates:
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise PlacementMetadataError(
                "Every detector contributor must be a "
                "(detector_row, detector_column) pair."
            )
        _metadata_finite_real(pair[0], "contributing detector row")
        _metadata_finite_real(pair[1], "contributing detector column")

    if (
        not isinstance(request.detector_source_paths, tuple)
        or len(request.detector_source_paths) != 4
        or not all(
            isinstance(path, Path) for path in request.detector_source_paths
        )
    ):
        raise PlacementMetadataError(
            "detector_source_paths must contain exactly four pathlib.Path "
            "objects aligned with detector contributors."
        )


def _metadata_finite_real(value: object, name: str) -> float:
    """Validate finite metadata while raising the metadata exception type."""

    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise PlacementMetadataError(
            f"{name} must be a finite real number; found {value!r}."
        )
    numeric = float(value)
    if not math.isfinite(numeric):
        raise PlacementMetadataError(
            f"{name} must be a finite real number; found {value!r}."
        )
    return numeric


def _metadata_integer(value: object, name: str) -> int:
    """Validate integer metadata while raising the metadata exception type."""

    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (Integral, np.integer)
    ):
        raise PlacementMetadataError(
            f"{name} must be an integer; found {value!r}."
        )
    return int(value)


def _metadata_positive_integer(value: object, name: str) -> int:
    """Validate positive integer metadata."""

    integer = _metadata_integer(value, name)
    if integer <= 0:
        raise PlacementMetadataError(
            f"{name} must be positive; found {value!r}."
        )
    return integer


def _validate_geometry(
    request: PlacementInput,
) -> tuple[float, float, int, int, int, int]:
    """Validate coordinate, anchor, fraction, output, and wrapping contracts."""

    source_row = _finite_real(
        request.source_detector_row, "source_detector_row"
    )
    source_column = _finite_real(
        request.source_detector_column, "source_detector_column"
    )
    anchor_row = _integer(request.anchor_row, "anchor_row")
    anchor_column = _integer(request.anchor_column, "anchor_column")
    fraction_row = _finite_real(request.fractional_row, "fractional_row")
    fraction_column = _finite_real(
        request.fractional_column, "fractional_column"
    )
    tolerance = _finite_real(
        request.coordinate_tolerance, "coordinate_tolerance"
    )
    if tolerance < 0.0:
        raise PlacementCoordinateError(
            f"coordinate_tolerance must be nonnegative; found {tolerance!r}."
        )
    for name, fraction in (
        ("fractional_row", fraction_row),
        ("fractional_column", fraction_column),
    ):
        if fraction < 0.0 or fraction >= 1.0:
            raise PlacementCoordinateError(
                f"{name} must lie in [0, 1); found {fraction!r}."
            )

    maximum_direct_fraction = (request.nsamp - 1) / request.nsamp
    if (
        fraction_row > maximum_direct_fraction
        or fraction_column > maximum_direct_fraction
    ):
        raise WrappedPhaseNotSupportedError(
            "The fractional detector coordinate requires periodic phase "
            "wrapping and integer-pixel alignment, which are intentionally "
            "unimplemented."
        )

    if anchor_row != math.floor(source_row):
        raise PlacementCoordinateError(
            f"anchor_row={anchor_row} is inconsistent with the frozen "
            f"floor-based anchor floor({source_row!r})={math.floor(source_row)}."
        )
    if anchor_column != math.floor(source_column):
        raise PlacementCoordinateError(
            f"anchor_column={anchor_column} is inconsistent with the frozen "
            f"floor-based anchor floor({source_column!r})="
            f"{math.floor(source_column)}."
        )
    if abs(source_row - (anchor_row + fraction_row)) > tolerance:
        raise PlacementCoordinateError(
            "source_detector_row is inconsistent with "
            "anchor_row + fractional_row within the supplied absolute "
            f"tolerance {tolerance:.17g}."
        )
    if abs(source_column - (anchor_column + fraction_column)) > tolerance:
        raise PlacementCoordinateError(
            "source_detector_column is inconsistent with "
            "anchor_column + fractional_column within the supplied absolute "
            f"tolerance {tolerance:.17g}."
        )

    expected_phase_row = (
        request.nsamp - 1
    ) - request.nsamp * fraction_row
    expected_phase_column = (
        request.nsamp - 1
    ) - request.nsamp * fraction_column
    phase_tolerance = request.nsamp * tolerance
    if abs(request.phase_row_coordinate - expected_phase_row) > phase_tolerance:
        raise PlacementCoordinateError(
            "phase_row_coordinate is inconsistent with fractional_row under "
            "the frozen reversed phase mapping within the supplied coordinate "
            "tolerance."
        )
    if (
        abs(request.phase_column_coordinate - expected_phase_column)
        > phase_tolerance
    ):
        raise PlacementCoordinateError(
            "phase_column_coordinate is inconsistent with fractional_column "
            "under the frozen reversed phase mapping within the supplied "
            "coordinate tolerance."
        )

    if not isinstance(request.phase_wrapped, (bool, np.bool_)):
        raise PlacementMetadataError(
            f"phase_wrapped must be boolean; found {request.phase_wrapped!r}."
        )
    if bool(request.phase_wrapped):
        raise WrappedPhaseNotSupportedError(
            "Periodic phase wrapping and its required integer-pixel alignment "
            "are intentionally unimplemented."
        )

    origin_row = _integer(request.output_origin_row, "output_origin_row")
    origin_column = _integer(
        request.output_origin_column, "output_origin_column"
    )
    if not isinstance(request.output_shape, tuple) or len(request.output_shape) != 2:
        raise PlacementCoordinateError(
            "output_shape must be a (rows, columns) tuple."
        )
    output_rows = _positive_integer(request.output_shape[0], "output rows")
    output_columns = _positive_integer(
        request.output_shape[1], "output columns"
    )
    if request.destination_domain not in (
        "output",
        "light_sensitive_detector_and_output",
    ):
        raise PlacementCoordinateError(
            "destination_domain must be 'output' or "
            "'light_sensitive_detector_and_output'; found "
            f"{request.destination_domain!r}."
        )
    return (
        source_row,
        source_column,
        anchor_row,
        anchor_column,
        output_rows,
        output_columns,
    )


def _intersection(first: Bounds, second: Bounds) -> Bounds | None:
    """Return the inclusive rectangular intersection of two bounds."""

    row_min = max(first[0], second[0])
    row_max = min(first[1], second[1])
    column_min = max(first[2], second[2])
    column_max = min(first[3], second[3])
    if row_min > row_max or column_min > column_max:
        return None
    return row_min, row_max, column_min, column_max


def _sum_for_bounds(
    prf_array: np.ndarray,
    virtual_bounds: Bounds,
    selected_bounds: Bounds | None,
) -> float:
    """Sum PRF cells mapping into one selected detector rectangle."""

    if selected_bounds is None:
        return 0.0
    row_start = selected_bounds[0] - virtual_bounds[0]
    row_stop = selected_bounds[1] - virtual_bounds[0] + 1
    column_start = selected_bounds[2] - virtual_bounds[2]
    column_stop = selected_bounds[3] - virtual_bounds[2] + 1
    return float(
        np.sum(
            prf_array[row_start:row_stop, column_start:column_stop],
            dtype=np.float64,
        )
    )


def place_prf(request: PlacementInput) -> PlacementResult:
    """Place one phase-resolved 13-by-13 PRF by direct integer index mapping.

    The input values are copied exactly into their overlapping output cells.
    No interpolation, resampling, convolution, translation beyond integer
    placement, or normalization is performed. A request with no overlap returns
    a zero output and explicit empty-overlap metadata.
    """

    if not isinstance(request, PlacementInput):
        raise TypeError(
            f"request must be a PlacementInput; found "
            f"{type(request).__name__}."
        )
    prf_array = _validate_prf_array(request.prf_array)
    _validate_metadata(request)
    (
        _source_row,
        _source_column,
        anchor_row,
        anchor_column,
        output_rows,
        output_columns,
    ) = _validate_geometry(request)

    virtual_bounds: Bounds = (
        anchor_row - PRF_CENTER_INDEX,
        anchor_row + PRF_CENTER_INDEX,
        anchor_column - PRF_CENTER_INDEX,
        anchor_column + PRF_CENTER_INDEX,
    )
    output_bounds: Bounds = (
        request.output_origin_row,
        request.output_origin_row + output_rows - 1,
        request.output_origin_column,
        request.output_origin_column + output_columns - 1,
    )
    detector_bounds: Bounds = (
        LIGHT_SENSITIVE_ROW_BOUNDS[0],
        LIGHT_SENSITIVE_ROW_BOUNDS[1],
        LIGHT_SENSITIVE_COLUMN_BOUNDS[0],
        LIGHT_SENSITIVE_COLUMN_BOUNDS[1],
    )

    detector_overlap = _intersection(virtual_bounds, detector_bounds)
    if request.destination_domain == "light_sensitive_detector_and_output":
        effective_destination = _intersection(output_bounds, detector_bounds)
    else:
        effective_destination = output_bounds
    overlap_bounds = (
        None
        if effective_destination is None
        else _intersection(virtual_bounds, effective_destination)
    )

    output = np.zeros((output_rows, output_columns), dtype=prf_array.dtype)
    prf_slices: ArraySlices | None = None
    output_slices: ArraySlices | None = None
    if overlap_bounds is not None:
        prf_slices = (
            slice(
                overlap_bounds[0] - virtual_bounds[0],
                overlap_bounds[1] - virtual_bounds[0] + 1,
            ),
            slice(
                overlap_bounds[2] - virtual_bounds[2],
                overlap_bounds[3] - virtual_bounds[2] + 1,
            ),
        )
        output_slices = (
            slice(
                overlap_bounds[0] - output_bounds[0],
                overlap_bounds[1] - output_bounds[0] + 1,
            ),
            slice(
                overlap_bounds[2] - output_bounds[2],
                overlap_bounds[3] - output_bounds[2] + 1,
            ),
        )
        output[output_slices] = prf_array[prf_slices]

    complete_sum = float(np.sum(prf_array, dtype=np.float64))
    placed_sum = float(np.sum(output, dtype=np.float64))
    detector_sum = _sum_for_bounds(
        prf_array, virtual_bounds, detector_overlap
    )
    omitted_sum = complete_sum - placed_sum
    outside_detector_sum = complete_sum - detector_sum

    full_overlap = overlap_bounds == virtual_bounds
    detector_full_overlap = detector_overlap == virtual_bounds
    return PlacementResult(
        output_array=output,
        overlap=overlap_bounds is not None,
        clipping_occurred=not full_overlap,
        detector_clipping_occurred=not detector_full_overlap,
        full_virtual_support_bounds=virtual_bounds,
        output_bounds=output_bounds,
        effective_destination_bounds=effective_destination,
        overlap_bounds=overlap_bounds,
        prf_slices=prf_slices,
        output_slices=output_slices,
        complete_flux_sum=complete_sum,
        placed_flux_sum=placed_sum,
        omitted_flux_sum=omitted_sum,
        light_sensitive_detector_flux_sum=detector_sum,
        outside_light_sensitive_detector_flux_sum=outside_detector_sum,
        placement_input=request,
    )
