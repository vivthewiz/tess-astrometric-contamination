"""Interpolation among the standard 5-by-5 TESS detector-grid PRFs.

This Version 2 module implements only detector-position interpolation for
already prepared, same-phase 13-by-13 PRFs. Detector coordinates must already
use the physical coordinate system of the official PRF ``CCD_RREF`` and
``CCD_CREF`` metadata. The module does not convert TPF/FFI coordinates, select
or interpolate subpixel phases, normalize, place, shift, or integrate PRFs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


STANDARD_DETECTOR_ROWS = (1.0, 513.0, 1025.0, 1536.0, 2048.0)
STANDARD_DETECTOR_COLUMNS = (45.0, 557.0, 1069.0, 1580.0, 2092.0)
STANDARD_PRF_SHAPE = (13, 13)


class DetectorInterpolationError(ValueError):
    """Base error for invalid detector-grid interpolation inputs."""


class UnsupportedDetectorCoordinateError(DetectorInterpolationError):
    """Raised when a coordinate is outside the calibrated detector rectangle."""


class IncompleteDetectorGridError(DetectorInterpolationError):
    """Raised when the standard 5-by-5 detector grid is incomplete."""


class InconsistentDetectorGridError(DetectorInterpolationError):
    """Raised when detector-grid node metadata or arrays are inconsistent."""


@dataclass(frozen=True)
class DetectorPRFNode:
    """One same-phase PRF at an official detector calibration location.

    Parameters are the unplaced 13-by-13 PRF, its physical detector reference
    row and column, common model metadata, and its source FITS path. The array
    is not normalized or otherwise altered by this container.
    """

    prf_array: np.ndarray
    detector_reference_row: float
    detector_reference_column: float
    camera: int
    ccd: int
    version: str
    nsamp: int
    prf_resolution: float
    source_path: Path


@dataclass(frozen=True)
class DetectorPRFGrid:
    """A complete standard 5-by-5 grid of same-phase detector PRFs."""

    nodes: tuple[DetectorPRFNode, ...]

    @classmethod
    def from_nodes(cls, nodes: Iterable[DetectorPRFNode]) -> DetectorPRFGrid:
        """Materialize detector nodes into an immutable grid container."""

        return cls(nodes=tuple(nodes))


@dataclass(frozen=True)
class InterpolatedDetectorPRF:
    """Interpolated PRF and complete detector-node provenance.

    Weights, coordinates, and paths use fixed order ``(r0,c0), (r0,c1),
    (r1,c0), (r1,c1)``. Degenerate node or grid-line cases repeat coordinates
    and paths, with unused contributors assigned zero weight.
    """

    prf_array: np.ndarray
    weights: tuple[float, float, float, float]
    contributing_detector_coordinates: tuple[
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
    ]
    contributing_source_paths: tuple[Path, Path, Path, Path]
    detector_row: float
    detector_column: float
    camera: int
    ccd: int
    version: str
    nsamp: int
    prf_resolution: float


def _finite_coordinate(value: object, name: str) -> float:
    """Return one finite detector coordinate or raise an informative error."""

    try:
        coordinate = float(value)
    except (TypeError, ValueError) as exc:
        raise UnsupportedDetectorCoordinateError(
            f"{name} must be a finite numeric value; found {value!r}."
        ) from exc
    if not np.isfinite(coordinate):
        raise UnsupportedDetectorCoordinateError(
            f"{name} must be a finite numeric value; found {value!r}."
        )
    return coordinate


def _enclosing_coordinates(
    coordinate: float,
    calibration_coordinates: tuple[float, ...],
    name: str,
) -> tuple[float, float, float]:
    """Return lower node, upper node, and within-cell fraction."""

    minimum = calibration_coordinates[0]
    maximum = calibration_coordinates[-1]
    if coordinate < minimum or coordinate > maximum:
        raise UnsupportedDetectorCoordinateError(
            f"{name}={coordinate!r} is outside the calibrated detector "
            f"range [{minimum:g}, {maximum:g}]. Extrapolation and clamping "
            "are intentionally unsupported."
        )

    index = int(np.searchsorted(calibration_coordinates, coordinate, side="left"))
    if (
        index < len(calibration_coordinates)
        and coordinate == calibration_coordinates[index]
    ):
        exact = calibration_coordinates[index]
        return exact, exact, 0.0

    lower = calibration_coordinates[index - 1]
    upper = calibration_coordinates[index]
    fraction = (coordinate - lower) / (upper - lower)
    return lower, upper, fraction


def _validated_node_lookup(
    grid: DetectorPRFGrid,
) -> dict[tuple[float, float], DetectorPRFNode]:
    """Validate one complete standard grid and return its coordinate lookup."""

    if not isinstance(grid, DetectorPRFGrid):
        raise TypeError(
            f"grid must be a DetectorPRFGrid; found {type(grid).__name__}."
        )

    expected_coordinates = {
        (row, column)
        for row in STANDARD_DETECTOR_ROWS
        for column in STANDARD_DETECTOR_COLUMNS
    }
    if len(grid.nodes) != len(expected_coordinates):
        raise IncompleteDetectorGridError(
            "The standard detector grid requires exactly 25 nodes; "
            f"found {len(grid.nodes)}."
        )

    lookup: dict[tuple[float, float], DetectorPRFNode] = {}
    for index, node in enumerate(grid.nodes):
        if not isinstance(node, DetectorPRFNode):
            raise InconsistentDetectorGridError(
                f"Grid entry {index} must be a DetectorPRFNode; "
                f"found {type(node).__name__}."
            )
        row = _finite_node_metadata(
            node.detector_reference_row, "detector_reference_row", index
        )
        column = _finite_node_metadata(
            node.detector_reference_column,
            "detector_reference_column",
            index,
        )
        coordinate = (row, column)
        if coordinate not in expected_coordinates:
            raise InconsistentDetectorGridError(
                f"Node {index} has nonstandard detector coordinate "
                f"{coordinate}; only the official 5-by-5 grid is supported."
            )
        if coordinate in lookup:
            raise IncompleteDetectorGridError(
                f"Detector coordinate {coordinate} is duplicated, leaving "
                "the standard 5-by-5 grid incomplete."
            )
        lookup[coordinate] = node

    missing = expected_coordinates.difference(lookup)
    if missing:
        raise IncompleteDetectorGridError(
            "The standard detector grid is missing calibration coordinates: "
            f"{sorted(missing)}."
        )

    reference = grid.nodes[0]
    _validate_common_metadata(reference, lookup)
    return lookup


def _finite_node_metadata(value: object, name: str, index: int) -> float:
    """Validate finite numeric node metadata without changing its meaning."""

    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise InconsistentDetectorGridError(
            f"Node {index} has nonnumeric {name}={value!r}."
        ) from exc
    if not np.isfinite(numeric):
        raise InconsistentDetectorGridError(
            f"Node {index} has non-finite {name}={value!r}."
        )
    return numeric


def _validate_common_metadata(
    reference: DetectorPRFNode,
    lookup: dict[tuple[float, float], DetectorPRFNode],
) -> None:
    """Require the metadata and array contract frozen in the design."""

    camera = _standard_detector_identifier(reference.camera, "camera")
    ccd = _standard_detector_identifier(reference.ccd, "CCD")
    if not isinstance(reference.version, str) or not reference.version.strip():
        raise InconsistentDetectorGridError(
            "Detector-grid version must be a nonblank string."
        )
    if not isinstance(reference.source_path, Path):
        raise InconsistentDetectorGridError(
            "Detector-node source_path values must be pathlib.Path objects."
        )
    if not isinstance(reference.nsamp, (int, np.integer)) or reference.nsamp <= 0:
        raise InconsistentDetectorGridError(
            f"Detector-grid NSAMP must be a positive integer; "
            f"found {reference.nsamp!r}."
        )
    resolution = _finite_node_metadata(
        reference.prf_resolution, "prf_resolution", 0
    )
    common = (
        camera,
        ccd,
        reference.version,
        int(reference.nsamp),
        resolution,
    )

    for coordinate, node in lookup.items():
        if not isinstance(node.source_path, Path):
            raise InconsistentDetectorGridError(
                f"Node {coordinate} source_path must be a pathlib.Path object."
            )
        if not isinstance(node.nsamp, (int, np.integer)) or node.nsamp <= 0:
            raise InconsistentDetectorGridError(
                f"Node {coordinate} NSAMP must be a positive integer; "
                f"found {node.nsamp!r}."
            )
        node_camera = _standard_detector_identifier(node.camera, "camera")
        node_ccd = _standard_detector_identifier(node.ccd, "CCD")
        if not isinstance(node.version, str) or not node.version.strip():
            raise InconsistentDetectorGridError(
                f"Node {coordinate} version must be a nonblank string."
            )
        node_resolution = _finite_node_metadata(
            node.prf_resolution, "prf_resolution", 0
        )
        node_common = (
            node_camera,
            node_ccd,
            node.version,
            int(node.nsamp),
            node_resolution,
        )
        if node_common != common:
            raise InconsistentDetectorGridError(
                f"Node {coordinate} metadata {node_common!r} does not match "
                f"the grid metadata {common!r}."
            )
        if not isinstance(node.prf_array, np.ndarray):
            raise InconsistentDetectorGridError(
                f"Node {coordinate} PRF must be a NumPy array."
            )
        if node.prf_array.shape != STANDARD_PRF_SHAPE:
            raise InconsistentDetectorGridError(
                f"Node {coordinate} PRF shape {node.prf_array.shape} does not "
                f"match the required same-phase shape {STANDARD_PRF_SHAPE}."
            )
        if not np.issubdtype(node.prf_array.dtype, np.number):
            raise InconsistentDetectorGridError(
                f"Node {coordinate} PRF dtype {node.prf_array.dtype} "
                "must be numeric."
            )
        if not np.all(np.isfinite(node.prf_array)):
            raise InconsistentDetectorGridError(
                f"Node {coordinate} PRF contains non-finite values."
            )


def _standard_detector_identifier(value: object, name: str) -> int:
    """Validate an official TESS camera or CCD identifier."""

    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, np.integer)
    ):
        raise InconsistentDetectorGridError(
            f"Detector-grid {name} must be an integer from 1 through 4; "
            f"found {value!r}."
        )
    identifier = int(value)
    if identifier not in (1, 2, 3, 4):
        raise InconsistentDetectorGridError(
            f"Detector-grid {name} must be an integer from 1 through 4; "
            f"found {value!r}."
        )
    return identifier


def interpolate_detector_prf(
    grid: DetectorPRFGrid,
    detector_row: float,
    detector_column: float,
) -> InterpolatedDetectorPRF:
    """Interpolate a same-phase PRF across the standard detector grid.

    Exact nodes return exact array copies. Points on detector grid lines use
    one-dimensional linear interpolation. Interior points use element-wise
    bilinear interpolation with weights ordered as ``(r0,c0), (r0,c1),
    (r1,c0), (r1,c1)``. Coordinates outside the calibrated rectangle raise
    :class:`UnsupportedDetectorCoordinateError`.

    No normalization is applied. Consequently unit input sums are conserved
    by the interpolation weights, while unequal input sums remain unequal in
    the raw weighted result.
    """

    row = _finite_coordinate(detector_row, "detector_row")
    column = _finite_coordinate(detector_column, "detector_column")
    lookup = _validated_node_lookup(grid)

    r0, r1, row_fraction = _enclosing_coordinates(
        row, STANDARD_DETECTOR_ROWS, "detector_row"
    )
    c0, c1, column_fraction = _enclosing_coordinates(
        column, STANDARD_DETECTOR_COLUMNS, "detector_column"
    )

    coordinates = ((r0, c0), (r0, c1), (r1, c0), (r1, c1))
    contributors = tuple(lookup[coordinate] for coordinate in coordinates)
    weights = (
        (1.0 - column_fraction) * (1.0 - row_fraction),
        column_fraction * (1.0 - row_fraction),
        (1.0 - column_fraction) * row_fraction,
        column_fraction * row_fraction,
    )

    if r0 == r1 and c0 == c1:
        interpolated = np.array(contributors[0].prf_array, copy=True)
    else:
        output_dtype = np.result_type(
            *(node.prf_array.dtype for node in contributors), np.float64
        )
        interpolated = np.zeros(STANDARD_PRF_SHAPE, dtype=output_dtype)
        for weight, node in zip(weights, contributors, strict=True):
            interpolated += weight * node.prf_array

    reference = grid.nodes[0]
    return InterpolatedDetectorPRF(
        prf_array=interpolated,
        weights=weights,
        contributing_detector_coordinates=coordinates,
        contributing_source_paths=tuple(
            node.source_path for node in contributors
        ),
        detector_row=row,
        detector_column=column,
        camera=reference.camera,
        ccd=reference.ccd,
        version=reference.version,
        nsamp=int(reference.nsamp),
        prf_resolution=float(reference.prf_resolution),
    )
