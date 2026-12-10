"""Binary aperture integration for one already placed TESS PRF.

This Version 2 module aligns a :class:`~photometric_contamination.placement.
PlacementResult` and a static binary aperture through integer detector
coordinates, then directly sums selected placed-source pixels.  It performs no
interpolation, resampling, weighting, background subtraction, normalization,
multi-source combination, or contamination calculation.

Arrays use NumPy ``array[row, column]`` ordering.  Index ``(0, 0)`` maps to the
integer detector origin supplied for that array.  Inclusive bounds are stored
as ``(row_min, row_max, column_min, column_max)``; NumPy slices are half-open.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real
from typing import Literal

import numpy as np

from .placement import (
    LIGHT_SENSITIVE_COLUMN_BOUNDS,
    LIGHT_SENSITIVE_ROW_BOUNDS,
    PRF_CENTER_INDEX,
    PlacementResult,
)


BOOLEAN_REPRESENTATION = "boolean"
SPOC_REPRESENTATION = "spoc_tpf_bitmask"
BOOLEAN_SELECTION_RULE = "True"
SPOC_SELECTION_RULE = "(mask & 2) != 0"
FLUX_ACCOUNTING_ABSOLUTE_TOLERANCE = 1e-12

ApertureRepresentation = Literal["boolean", "spoc_tpf_bitmask"]
SourceRole = Literal["target", "neighbor"]
Bounds = tuple[int, int, int, int]
ArraySlices = tuple[slice, slice]
DetectorPixelCoordinates = tuple[tuple[int, int], ...]


class ApertureIntegrationError(ValueError):
    """Base exception for an invalid aperture-integration request."""


class ApertureArrayError(ApertureIntegrationError):
    """Raised for invalid source or aperture arrays."""


class ApertureCoordinateError(ApertureIntegrationError):
    """Raised for invalid origins, shapes, or detector coordinates."""


class ApertureMetadataError(ApertureIntegrationError):
    """Raised when supplied product or mask metadata is inconsistent."""


class UnsupportedApertureRepresentationError(ApertureIntegrationError):
    """Raised when an aperture is not a supported binary representation."""


class SelectedPixelOutsideDetectorError(ApertureIntegrationError):
    """Raised when a selected pixel is outside the light-sensitive detector."""


class SelectedPixelNotCollectedError(ApertureIntegrationError):
    """Raised when a SPOC optimal-aperture pixel was not collected."""


class IncompletePlacedSupportError(ApertureIntegrationError):
    """Raised when selected flux was clipped from the placed PRF output."""


class FluxAccountingError(ApertureIntegrationError):
    """Raised when placement or integration flux provenance is inconsistent."""


@dataclass(frozen=True)
class ApertureIntegrationInput:
    """Complete single-source aperture-integration request.

    ``placed_source_array``, its origin, and shape intentionally duplicate the
    placement result and must match it exactly.  This guards against detached
    or misregistered arrays.  Optional archive metadata remains ``None`` when
    unavailable; missing values are never converted to zero.
    """

    placement_result: PlacementResult
    placed_source_array: np.ndarray
    placed_origin_row: int
    placed_origin_column: int
    placed_output_shape: tuple[int, int]
    aperture_mask: np.ndarray
    aperture_origin_row: int
    aperture_origin_column: int
    aperture_shape: tuple[int, int]
    aperture_representation: ApertureRepresentation
    aperture_source: str
    aperture_type: str
    mask_selection_rule: str
    source_identifier: str
    source_role: SourceRole
    camera: int
    ccd: int
    sector: int
    product_type: str | None = None
    cadence_type: str | None = None
    exposure_time_seconds: float | None = None
    tic_id: int | None = None
    product_identifier: str | None = None
    file_version: str | None = None
    pipeline_version: str | None = None
    data_release: int | None = None
    npixsap: int | None = None
    npixmiss: int | None = None


@dataclass(frozen=True)
class ApertureIntegrationResult:
    """Fluxes, geometry, diagnostics, and complete immutable provenance."""

    aperture_selected_source_flux: float
    complete_input_prf_flux: float
    on_detector_source_flux: float
    placed_output_source_flux: float
    placement_omitted_source_flux: float
    outside_aperture_placed_source_flux: float
    capture_fraction_of_complete_prf: float | None
    capture_fraction_of_on_detector_flux: float | None
    capture_fraction_of_placed_output_flux: float | None
    selected_aperture_pixel_count_total: int
    selected_aperture_pixel_count_in_placed_output: int
    selected_aperture_pixel_count_outside_prf_support: int
    selected_uncollected_pixel_count: int
    array_overlap_bounds: Bounds | None
    source_aperture_overlap_bounds: Bounds | None
    placed_overlap_slices: ArraySlices | None
    mask_overlap_slices: ArraySlices | None
    aligned_boolean_mask_on_placed_grid: np.ndarray
    selected_detector_pixel_coordinates: DetectorPixelCoordinates
    empty_aperture: bool
    array_overlap_empty: bool
    no_source_aperture_overlap: bool
    placement_clipped: bool
    detector_clipped: bool
    aperture_extends_beyond_placed_output: bool
    aperture_extends_beyond_detector: bool
    contains_negative_source_values: bool
    complete_negative_value_count: int
    selected_negative_value_count: int
    minimum_complete_source_value: float | None
    minimum_selected_source_value: float | None
    placed_flux_conservation_residual: float
    complete_flux_conservation_residual: float
    placement_complete_omitted_residual: float
    placement_detector_residual: float
    integration_input: ApertureIntegrationInput
    placement_provenance: PlacementResult
    original_aperture_mask: np.ndarray
    original_aperture_mask_dtype: str
    decoded_selected_mask: np.ndarray
    decoded_collected_mask: np.ndarray | None
    mask_bit_values_present: tuple[int, ...]
    selected_uncollected_detector_coordinates: DetectorPixelCoordinates
    npixsap_matches_decoded_count: bool | None
    npixmiss_matches_decoded_count: bool | None


def _integer(value: object, name: str, *, positive: bool = False) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (Integral, np.integer)
    ):
        raise ApertureCoordinateError(f"{name} must be an integer; found {value!r}.")
    integer = int(value)
    if positive and integer <= 0:
        raise ApertureCoordinateError(f"{name} must be positive; found {value!r}.")
    return integer


def _metadata_integer(
    value: object, name: str, *, positive: bool = False
) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (Integral, np.integer)
    ):
        raise ApertureMetadataError(f"{name} must be an integer; found {value!r}.")
    integer = int(value)
    if positive and integer <= 0:
        raise ApertureMetadataError(f"{name} must be positive; found {value!r}.")
    return integer


def _shape(value: object, name: str) -> tuple[int, int]:
    if not isinstance(value, tuple) or len(value) != 2:
        raise ApertureCoordinateError(f"{name} must be a (rows, columns) tuple.")
    return (
        _integer(value[0], f"{name} rows", positive=True),
        _integer(value[1], f"{name} columns", positive=True),
    )


def _finite_source_array(value: object) -> np.ndarray:
    if not isinstance(value, np.ndarray) or value.ndim != 2:
        raise ApertureArrayError("placed_source_array must be a two-dimensional NumPy array.")
    if (
        not np.issubdtype(value.dtype, np.number)
        or np.issubdtype(value.dtype, np.complexfloating)
    ):
        raise ApertureArrayError("placed_source_array must have a real numeric dtype.")
    if not np.all(np.isfinite(value)):
        raise ApertureArrayError("placed_source_array must contain only finite values.")
    return value


def _bounds(origin_row: int, origin_column: int, shape: tuple[int, int]) -> Bounds:
    return (
        origin_row,
        origin_row + shape[0] - 1,
        origin_column,
        origin_column + shape[1] - 1,
    )


def _intersection(first: Bounds, second: Bounds) -> Bounds | None:
    result = (
        max(first[0], second[0]),
        min(first[1], second[1]),
        max(first[2], second[2]),
        min(first[3], second[3]),
    )
    return None if result[0] > result[1] or result[2] > result[3] else result


def _slices(overlap: Bounds, bounds: Bounds) -> ArraySlices:
    return (
        slice(overlap[0] - bounds[0], overlap[1] - bounds[0] + 1),
        slice(overlap[2] - bounds[2], overlap[3] - bounds[2] + 1),
    )


def _inside(coordinate: tuple[int, int], bounds: Bounds) -> bool:
    return (
        bounds[0] <= coordinate[0] <= bounds[1]
        and bounds[2] <= coordinate[1] <= bounds[3]
    )


def _validate_optional_text(value: object, name: str) -> None:
    if value is not None and (not isinstance(value, str) or not value.strip()):
        raise ApertureMetadataError(f"{name} must be None or a nonblank string.")


def _decode_aperture(
    request: ApertureIntegrationInput,
) -> tuple[np.ndarray, np.ndarray | None, tuple[int, ...]]:
    mask = request.aperture_mask
    if not isinstance(mask, np.ndarray) or mask.ndim != 2:
        raise ApertureArrayError("aperture_mask must be a two-dimensional NumPy array.")

    if request.aperture_representation == BOOLEAN_REPRESENTATION:
        if mask.dtype != np.dtype(bool):
            raise UnsupportedApertureRepresentationError(
                "The boolean representation requires exact NumPy Boolean dtype."
            )
        if request.aperture_type != "custom_binary":
            raise ApertureMetadataError(
                "The boolean representation requires aperture_type='custom_binary'."
            )
        if request.mask_selection_rule != BOOLEAN_SELECTION_RULE:
            raise ApertureMetadataError(
                f"The boolean representation requires mask_selection_rule={BOOLEAN_SELECTION_RULE!r}."
            )
        return mask.copy(), None, ()

    if request.aperture_representation == SPOC_REPRESENTATION:
        if np.issubdtype(mask.dtype, np.bool_) or not np.issubdtype(
            mask.dtype, np.integer
        ):
            raise UnsupportedApertureRepresentationError(
                "The SPOC representation requires a non-Boolean integer dtype."
            )
        if np.any(mask < 0):
            raise ApertureArrayError("SPOC aperture-mask values must be nonnegative.")
        if request.aperture_type != "spoc_optimal":
            raise ApertureMetadataError(
                "The SPOC representation requires aperture_type='spoc_optimal'."
            )
        if request.mask_selection_rule != SPOC_SELECTION_RULE:
            raise ApertureMetadataError(
                f"The SPOC representation requires mask_selection_rule={SPOC_SELECTION_RULE!r}."
            )
        selected = (mask & 2) != 0
        collected = (mask & 1) != 0
        return selected, collected, tuple(int(v) for v in np.unique(mask))

    raise UnsupportedApertureRepresentationError(
        f"Unsupported aperture representation {request.aperture_representation!r}."
    )


def _validate_request(
    request: ApertureIntegrationInput,
) -> tuple[np.ndarray, tuple[int, int], tuple[int, int], np.ndarray, np.ndarray | None, tuple[int, ...]]:
    if not isinstance(request.placement_result, PlacementResult):
        raise ApertureMetadataError("placement_result must be a PlacementResult.")
    placed = _finite_source_array(request.placed_source_array)
    placed_shape = _shape(request.placed_output_shape, "placed_output_shape")
    aperture_shape = _shape(request.aperture_shape, "aperture_shape")
    placed_origin_row = _integer(request.placed_origin_row, "placed_origin_row")
    placed_origin_column = _integer(request.placed_origin_column, "placed_origin_column")
    _integer(request.aperture_origin_row, "aperture_origin_row")
    _integer(request.aperture_origin_column, "aperture_origin_column")

    placement = request.placement_result
    if placed.shape != placed_shape or placement.output_array.shape != placed_shape:
        raise ApertureCoordinateError("placed_output_shape does not match placed array provenance.")
    if not np.array_equal(placed, placement.output_array):
        raise ApertureArrayError("placed_source_array does not exactly match placement_result.output_array.")
    if (
        placed_origin_row != placement.placement_input.output_origin_row
        or placed_origin_column != placement.placement_input.output_origin_column
    ):
        raise ApertureCoordinateError("Placed origin does not match placement provenance.")
    if placed_shape != placement.placement_input.output_shape:
        raise ApertureCoordinateError("Placed shape does not match placement provenance.")
    expected_output_bounds = _bounds(
        placed_origin_row, placed_origin_column, placed_shape
    )
    if placement.output_bounds != expected_output_bounds:
        raise ApertureCoordinateError(
            "placement_result.output_bounds does not match its origin and shape."
        )
    expected_virtual_bounds: Bounds = (
        placement.placement_input.anchor_row - PRF_CENTER_INDEX,
        placement.placement_input.anchor_row + PRF_CENTER_INDEX,
        placement.placement_input.anchor_column - PRF_CENTER_INDEX,
        placement.placement_input.anchor_column + PRF_CENTER_INDEX,
    )
    if placement.full_virtual_support_bounds != expected_virtual_bounds:
        raise ApertureCoordinateError(
            "Full virtual PRF support does not match placement anchor provenance."
        )
    if not isinstance(request.aperture_mask, np.ndarray) or request.aperture_mask.shape != aperture_shape:
        raise ApertureArrayError("aperture_shape does not match aperture_mask.shape.")

    camera = _metadata_integer(request.camera, "camera", positive=True)
    ccd = _metadata_integer(request.ccd, "CCD", positive=True)
    if camera > 4 or ccd > 4:
        raise ApertureMetadataError("camera and CCD must each be integers from 1 through 4.")
    if (
        camera != placement.placement_input.camera
        or ccd != placement.placement_input.ccd
    ):
        raise ApertureMetadataError("Camera/CCD context does not match placement provenance.")
    _metadata_integer(request.sector, "sector", positive=True)
    if request.source_role not in ("target", "neighbor"):
        raise ApertureMetadataError("source_role must be 'target' or 'neighbor'.")
    for name in ("aperture_source", "source_identifier"):
        _validate_optional_text(getattr(request, name), name)
        if getattr(request, name) is None:
            raise ApertureMetadataError(f"{name} must be a nonblank string.")
    for name in (
        "product_type", "cadence_type", "product_identifier", "file_version",
        "pipeline_version",
    ):
        _validate_optional_text(getattr(request, name), name)
    if request.exposure_time_seconds is not None:
        value = request.exposure_time_seconds
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise ApertureMetadataError("exposure_time_seconds must be a positive finite real.")
        if not math.isfinite(float(value)) or float(value) <= 0:
            raise ApertureMetadataError("exposure_time_seconds must be a positive finite real.")
    for name in ("tic_id", "data_release"):
        value = getattr(request, name)
        if value is not None:
            _metadata_integer(value, name, positive=True)
    for name in ("npixsap", "npixmiss"):
        value = getattr(request, name)
        if value is not None:
            parsed = _metadata_integer(value, name)
            if parsed < 0:
                raise ApertureMetadataError(f"{name} must be nonnegative.")

    selected, collected, bit_values = _decode_aperture(request)
    selected_count = int(np.count_nonzero(selected))
    missing_count = (
        0 if collected is None else int(np.count_nonzero(selected & ~collected))
    )
    if request.npixsap is not None and request.npixsap != selected_count:
        raise ApertureMetadataError("NPIXSAP does not match the decoded optimal-pixel count.")
    if request.npixmiss is not None and request.npixmiss != missing_count:
        raise ApertureMetadataError("NPIXMISS does not match the decoded selected-but-uncollected count.")
    return placed, placed_shape, aperture_shape, selected, collected, bit_values


def _validate_flux_provenance(placement: PlacementResult) -> tuple[float, float]:
    values = (
        placement.complete_flux_sum,
        placement.placed_flux_sum,
        placement.omitted_flux_sum,
        placement.light_sensitive_detector_flux_sum,
        placement.outside_light_sensitive_detector_flux_sum,
    )
    if not all(math.isfinite(float(value)) for value in values):
        raise FluxAccountingError("Placement flux provenance must be finite.")
    complete_residual = float(
        placement.complete_flux_sum
        - placement.placed_flux_sum
        - placement.omitted_flux_sum
    )
    detector_residual = float(
        placement.complete_flux_sum
        - placement.light_sensitive_detector_flux_sum
        - placement.outside_light_sensitive_detector_flux_sum
    )
    for name, residual in (
        ("complete/placed/omitted", complete_residual),
        ("complete/on-detector/off-detector", detector_residual),
    ):
        if not math.isclose(
            residual, 0.0, rel_tol=0.0,
            abs_tol=FLUX_ACCOUNTING_ABSOLUTE_TOLERANCE,
        ):
            raise FluxAccountingError(
                f"Placement {name} flux identity is inconsistent; residual={residual:.17g}."
            )
    array_sum = float(np.sum(placement.output_array, dtype=np.float64))
    if not math.isclose(
        array_sum, placement.placed_flux_sum, rel_tol=0.0,
        abs_tol=FLUX_ACCOUNTING_ABSOLUTE_TOLERANCE,
    ):
        raise FluxAccountingError("Placement output array does not reconstruct placed_flux_sum.")

    complete_array_sum = float(
        np.sum(placement.placement_input.prf_array, dtype=np.float64)
    )
    if not math.isclose(
        complete_array_sum, placement.complete_flux_sum, rel_tol=0.0,
        abs_tol=FLUX_ACCOUNTING_ABSOLUTE_TOLERANCE,
    ):
        raise FluxAccountingError(
            "Placement input PRF does not reconstruct complete_flux_sum."
        )

    detector_bounds: Bounds = (
        LIGHT_SENSITIVE_ROW_BOUNDS[0], LIGHT_SENSITIVE_ROW_BOUNDS[1],
        LIGHT_SENSITIVE_COLUMN_BOUNDS[0], LIGHT_SENSITIVE_COLUMN_BOUNDS[1],
    )
    detector_overlap = _intersection(
        placement.full_virtual_support_bounds, detector_bounds
    )
    if detector_overlap is None:
        reconstructed_detector_sum = 0.0
    else:
        reconstructed_detector_sum = float(
            np.sum(
                placement.placement_input.prf_array[
                    _slices(detector_overlap, placement.full_virtual_support_bounds)
                ],
                dtype=np.float64,
            )
        )
    if not math.isclose(
        reconstructed_detector_sum,
        placement.light_sensitive_detector_flux_sum,
        rel_tol=0.0,
        abs_tol=FLUX_ACCOUNTING_ABSOLUTE_TOLERANCE,
    ):
        raise FluxAccountingError(
            "Placement input PRF and detector geometry do not reconstruct "
            "light_sensitive_detector_flux_sum."
        )
    return complete_residual, detector_residual


def _capture(numerator: float, denominator: float) -> float | None:
    return None if denominator == 0.0 else numerator / denominator


def integrate_aperture(
    request: ApertureIntegrationInput,
) -> ApertureIntegrationResult:
    """Directly sum one placed source over an aligned binary aperture.

    Selected pixels outside the finite 13-by-13 virtual support contribute
    modeled zero.  A selected pixel inside that support but absent from the
    placed output raises :class:`IncompletePlacedSupportError`.  No-overlap and
    empty-aperture requests are valid zero-flux results.
    """

    if not isinstance(request, ApertureIntegrationInput):
        raise TypeError(
            f"request must be an ApertureIntegrationInput; found {type(request).__name__}."
        )
    (
        placed, placed_shape, aperture_shape, selected, collected, bit_values
    ) = _validate_request(request)
    placement = request.placement_result
    placement_complete_residual, placement_detector_residual = (
        _validate_flux_provenance(placement)
    )

    placed_bounds = _bounds(
        request.placed_origin_row, request.placed_origin_column, placed_shape
    )
    aperture_bounds = _bounds(
        request.aperture_origin_row, request.aperture_origin_column, aperture_shape
    )
    detector_bounds: Bounds = (
        LIGHT_SENSITIVE_ROW_BOUNDS[0], LIGHT_SENSITIVE_ROW_BOUNDS[1],
        LIGHT_SENSITIVE_COLUMN_BOUNDS[0], LIGHT_SENSITIVE_COLUMN_BOUNDS[1],
    )
    array_overlap = _intersection(placed_bounds, aperture_bounds)
    placed_slices = None if array_overlap is None else _slices(array_overlap, placed_bounds)
    mask_slices = None if array_overlap is None else _slices(array_overlap, aperture_bounds)

    selected_indices = np.argwhere(selected)
    selected_coordinates: DetectorPixelCoordinates = tuple(
        (
            request.aperture_origin_row + int(index[0]),
            request.aperture_origin_column + int(index[1]),
        )
        for index in selected_indices
    )
    outside_detector = tuple(
        coordinate for coordinate in selected_coordinates
        if not _inside(coordinate, detector_bounds)
    )
    if outside_detector:
        raise SelectedPixelOutsideDetectorError(
            f"{len(outside_detector)} selected aperture pixel(s) lie outside "
            f"the light-sensitive detector; first={outside_detector[0]!r}."
        )

    selected_uncollected: DetectorPixelCoordinates = ()
    if collected is not None:
        missing_indices = np.argwhere(selected & ~collected)
        selected_uncollected = tuple(
            (
                request.aperture_origin_row + int(index[0]),
                request.aperture_origin_column + int(index[1]),
            )
            for index in missing_indices
        )
        if selected_uncollected:
            raise SelectedPixelNotCollectedError(
                f"{len(selected_uncollected)} SPOC optimal-aperture pixel(s) "
                f"lack the collected bit; first={selected_uncollected[0]!r}."
            )

    virtual_bounds = placement.full_virtual_support_bounds
    selected_inside_support = tuple(
        coordinate for coordinate in selected_coordinates
        if _inside(coordinate, virtual_bounds)
    )
    omitted_required = tuple(
        coordinate for coordinate in selected_inside_support
        if not _inside(coordinate, placed_bounds)
    )
    if omitted_required:
        raise IncompletePlacedSupportError(
            f"{len(omitted_required)} selected pixel(s) require virtual PRF "
            f"support omitted from the placed output; first={omitted_required[0]!r}."
        )

    aligned = np.zeros(placed_shape, dtype=bool)
    if array_overlap is not None:
        aligned[placed_slices] = selected[mask_slices]
    selected_values = placed[aligned]
    aperture_flux = float(np.sum(selected_values, dtype=np.float64))
    placed_flux = float(placement.placed_flux_sum)
    outside_aperture_flux = float(placed_flux - aperture_flux)
    placed_residual = float(
        placed_flux - aperture_flux - outside_aperture_flux
    )
    complete_residual = float(
        placement.complete_flux_sum
        - aperture_flux
        - outside_aperture_flux
        - placement.omitted_flux_sum
    )
    for name, residual in (
        ("placed integration", placed_residual),
        ("complete integration", complete_residual),
    ):
        if not math.isclose(
            residual, 0.0, rel_tol=0.0,
            abs_tol=FLUX_ACCOUNTING_ABSOLUTE_TOLERANCE,
        ):
            raise FluxAccountingError(
                f"{name} flux identity is inconsistent; residual={residual:.17g}."
            )

    complete_prf = placement.placement_input.prf_array
    selected_in_output_count = int(np.count_nonzero(aligned))
    selected_outside_support_count = sum(
        not _inside(coordinate, virtual_bounds)
        for coordinate in selected_coordinates
    )
    source_aperture_overlap = (
        None
        if not selected_inside_support
        else (
            min(value[0] for value in selected_inside_support),
            max(value[0] for value in selected_inside_support),
            min(value[1] for value in selected_inside_support),
            max(value[1] for value in selected_inside_support),
        )
    )
    aperture_extends_beyond_placed = not (
        aperture_bounds[0] >= placed_bounds[0]
        and aperture_bounds[1] <= placed_bounds[1]
        and aperture_bounds[2] >= placed_bounds[2]
        and aperture_bounds[3] <= placed_bounds[3]
    )
    aperture_extends_beyond_detector = not (
        aperture_bounds[0] >= detector_bounds[0]
        and aperture_bounds[1] <= detector_bounds[1]
        and aperture_bounds[2] >= detector_bounds[2]
        and aperture_bounds[3] <= detector_bounds[3]
    )
    complete_negative_count = int(np.count_nonzero(complete_prf < 0))
    selected_negative_count = int(np.count_nonzero(selected_values < 0))

    return ApertureIntegrationResult(
        aperture_selected_source_flux=aperture_flux,
        complete_input_prf_flux=float(placement.complete_flux_sum),
        on_detector_source_flux=float(placement.light_sensitive_detector_flux_sum),
        placed_output_source_flux=placed_flux,
        placement_omitted_source_flux=float(placement.omitted_flux_sum),
        outside_aperture_placed_source_flux=outside_aperture_flux,
        capture_fraction_of_complete_prf=_capture(
            aperture_flux, float(placement.complete_flux_sum)
        ),
        capture_fraction_of_on_detector_flux=_capture(
            aperture_flux, float(placement.light_sensitive_detector_flux_sum)
        ),
        capture_fraction_of_placed_output_flux=_capture(aperture_flux, placed_flux),
        selected_aperture_pixel_count_total=len(selected_coordinates),
        selected_aperture_pixel_count_in_placed_output=selected_in_output_count,
        selected_aperture_pixel_count_outside_prf_support=int(selected_outside_support_count),
        selected_uncollected_pixel_count=len(selected_uncollected),
        array_overlap_bounds=array_overlap,
        source_aperture_overlap_bounds=source_aperture_overlap,
        placed_overlap_slices=placed_slices,
        mask_overlap_slices=mask_slices,
        aligned_boolean_mask_on_placed_grid=aligned,
        selected_detector_pixel_coordinates=selected_coordinates,
        empty_aperture=len(selected_coordinates) == 0,
        array_overlap_empty=array_overlap is None,
        no_source_aperture_overlap=len(selected_inside_support) == 0,
        placement_clipped=bool(placement.clipping_occurred),
        detector_clipped=bool(placement.detector_clipping_occurred),
        aperture_extends_beyond_placed_output=aperture_extends_beyond_placed,
        aperture_extends_beyond_detector=aperture_extends_beyond_detector,
        contains_negative_source_values=complete_negative_count > 0,
        complete_negative_value_count=complete_negative_count,
        selected_negative_value_count=selected_negative_count,
        minimum_complete_source_value=float(np.min(complete_prf)),
        minimum_selected_source_value=(
            None if selected_values.size == 0 else float(np.min(selected_values))
        ),
        placed_flux_conservation_residual=placed_residual,
        complete_flux_conservation_residual=complete_residual,
        placement_complete_omitted_residual=placement_complete_residual,
        placement_detector_residual=placement_detector_residual,
        integration_input=request,
        placement_provenance=placement,
        original_aperture_mask=request.aperture_mask,
        original_aperture_mask_dtype=str(request.aperture_mask.dtype),
        decoded_selected_mask=selected,
        decoded_collected_mask=collected,
        mask_bit_values_present=bit_values,
        selected_uncollected_detector_coordinates=selected_uncollected,
        npixsap_matches_decoded_count=(
            None if request.npixsap is None else True
        ),
        npixmiss_matches_decoded_count=(
            None if request.npixmiss is None else True
        ),
    )
