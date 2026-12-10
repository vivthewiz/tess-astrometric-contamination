"""Coordinate-free Tier C scene-incompleteness bound for Version 2.1.

The aperture/PRF envelope enumerates every standard detector node, stored
phase, and calibrated integer anchor whose 13-by-13 support overlaps the exact
archived SPOC aperture.  Raw finite values are neither normalized nor clipped.
Tier C source records deliberately contain no coordinate fields.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real
from pathlib import Path
from typing import Iterable

import numpy as np

from .detector_interpolation import STANDARD_DETECTOR_COLUMNS, STANDARD_DETECTOR_ROWS


NSAMP = 9
PRF_SHAPE = (13, 13)
PRF_CENTER_INDEX = 6
ROW_ANCHOR_BOUNDS = (1, 2048)
COLUMN_ANCHOR_BOUNDS = (45, 2092)


class FluxEnvelopeError(ValueError):
    """Raised when a frozen Tier C bound invariant is violated."""


@dataclass(frozen=True)
class PRFNodePhases:
    """All 81 raw stored phases at one standard detector calibration node."""

    detector_reference_row: float
    detector_reference_column: float
    phase_prfs: np.ndarray
    source_path: Path


@dataclass(frozen=True)
class PRFFamily:
    """One complete start_s0004 camera/CCD family of 25 detector nodes."""

    camera: int
    ccd: int
    model_start_sector: int
    nodes: tuple[PRFNodePhases, ...]


@dataclass(frozen=True)
class EnvelopeExtremumProvenance:
    """Detector node, stored phase, and physical anchor for one extremum."""

    detector_reference_row: float
    detector_reference_column: float
    source_path: Path
    phase_row_index: int
    phase_column_index: int
    anchor_row: int
    anchor_column: int


@dataclass(frozen=True)
class ApertureFluxEnvelope:
    """Frozen coordinate-free raw-PRF aperture envelope and provenance."""

    m_signed_max: float
    m_signed_min: float
    m_abs_max: float
    signed_max_provenance: EnvelopeExtremumProvenance
    signed_min_provenance: EnvelopeExtremumProvenance
    absolute_max_provenance: EnvelopeExtremumProvenance
    permitted_anchor_count: int
    detector_node_count: int
    stored_phase_count_per_node: int
    enumerated_combination_count: int
    camera: int
    ccd: int
    model_start_sector: int


@dataclass(frozen=True)
class TierCSourceMagnitude:
    """Only the identity/magnitude/provenance fields permitted by the bound."""

    source_identifier: str
    source_tmag: float
    target_tmag: float
    registry_path: str
    registry_row_number: int


@dataclass(frozen=True)
class TierCSourceBound:
    """Per-source Version 2.1 coordinate-free upper-bound provenance."""

    source: TierCSourceMagnitude
    delta_tmag: float
    brightness_ratio: float
    m_signed_max: float
    m_abs_max: float
    upper_signed_contribution: float
    absolute_contribution_diagnostic: float
    coordinate_fields_used: tuple[str, ...] = ()


@dataclass(frozen=True)
class TierCSceneBound:
    """Deterministically accumulated Tier C upper bound and source records."""

    source_bounds: tuple[TierCSourceBound, ...]
    total_upper_bound: float
    total_absolute_diagnostic: float
    source_count: int
    accumulation_rule: str = "canonical source order followed by math.fsum"


def _finite(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise FluxEnvelopeError(f"{name} must be a finite real value; found {value!r}.")
    result = float(value)
    if not math.isfinite(result):
        raise FluxEnvelopeError(f"{name} must be a finite real value; found {value!r}.")
    return result


def _integer(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (Integral, np.integer)):
        raise FluxEnvelopeError(f"{name} must be an integer; found {value!r}.")
    return int(value)


def enumerate_aperture_overlapping_anchors(
    selected_mask: np.ndarray, origin_row: int, origin_column: int,
) -> tuple[tuple[int, int], ...]:
    """Enumerate every calibrated integer anchor whose support overlaps aperture."""

    if (not isinstance(selected_mask, np.ndarray) or selected_mask.ndim != 2
            or selected_mask.dtype != np.bool_):
        raise FluxEnvelopeError("selected_mask must be a two-dimensional Boolean NumPy array.")
    if not np.any(selected_mask):
        raise FluxEnvelopeError("The exact archived aperture must contain at least one selected pixel.")
    row0, col0 = _integer(origin_row, "origin_row"), _integer(origin_column, "origin_column")
    anchors: set[tuple[int, int]] = set()
    for local_row, local_column in np.argwhere(selected_mask):
        detector_row = row0 + int(local_row)
        detector_column = col0 + int(local_column)
        for anchor_row in range(detector_row - 6, detector_row + 7):
            if not ROW_ANCHOR_BOUNDS[0] <= anchor_row <= ROW_ANCHOR_BOUNDS[1]:
                continue
            for anchor_column in range(detector_column - 6, detector_column + 7):
                if COLUMN_ANCHOR_BOUNDS[0] <= anchor_column <= COLUMN_ANCHOR_BOUNDS[1]:
                    anchors.add((anchor_row, anchor_column))
    if not anchors:
        raise FluxEnvelopeError("No aperture-overlapping calibrated anchor exists.")
    return tuple(sorted(anchors))


def accumulate_aperture_sums(
    flattened_prfs: np.ndarray,
    selected_detector_pixels: Iterable[tuple[int, int]],
    anchors: tuple[tuple[int, int], ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Accumulate raw signed and absolute aperture sums without clipping."""

    if (not isinstance(flattened_prfs, np.ndarray) or flattened_prfs.ndim != 2
            or flattened_prfs.shape[1] != 169 or not np.issubdtype(flattened_prfs.dtype, np.number)
            or np.iscomplexobj(flattened_prfs) or not np.all(np.isfinite(flattened_prfs))):
        raise FluxEnvelopeError("flattened_prfs must be a finite real array with 169 columns.")
    if not anchors:
        raise FluxEnvelopeError("At least one anchor is required.")
    pixels = tuple(sorted((_integer(r, "detector row"), _integer(c, "detector column"))
                          for r, c in selected_detector_pixels))
    if not pixels:
        raise FluxEnvelopeError("At least one selected detector pixel is required.")
    signed = np.zeros((flattened_prfs.shape[0], len(anchors)), dtype=np.float64)
    absolute = np.zeros_like(signed)
    anchor_rows = np.asarray([item[0] for item in anchors], dtype=np.int64)
    anchor_columns = np.asarray([item[1] for item in anchors], dtype=np.int64)
    for detector_row, detector_column in pixels:
        prf_rows = detector_row - anchor_rows + PRF_CENTER_INDEX
        prf_columns = detector_column - anchor_columns + PRF_CENTER_INDEX
        valid = ((0 <= prf_rows) & (prf_rows < 13)
                 & (0 <= prf_columns) & (prf_columns < 13))
        columns = np.flatnonzero(valid)
        indices = prf_rows[columns] * 13 + prf_columns[columns]
        selected = flattened_prfs[:, indices]
        signed[:, columns] += selected
        absolute[:, columns] += np.abs(selected)
    return signed, absolute


def _validated_family(family: PRFFamily) -> tuple[PRFNodePhases, ...]:
    if not isinstance(family, PRFFamily):
        raise FluxEnvelopeError("family must be a PRFFamily.")
    if family.model_start_sector != 4:
        raise FluxEnvelopeError("Version 2.1 bound requires the start_s0004 family.")
    if family.camera not in range(1, 5) or family.ccd not in range(1, 5):
        raise FluxEnvelopeError("camera and CCD must each lie in 1..4.")
    if len(family.nodes) != 25:
        raise FluxEnvelopeError(f"A standard detector family requires exactly 25 nodes; found {len(family.nodes)}.")
    expected = {(float(r), float(c)) for r in STANDARD_DETECTOR_ROWS for c in STANDARD_DETECTOR_COLUMNS}
    actual = {(float(node.detector_reference_row), float(node.detector_reference_column)) for node in family.nodes}
    if actual != expected or len(actual) != 25:
        raise FluxEnvelopeError("Detector nodes must exactly cover the standard 5x5 grid once.")
    ordered = tuple(sorted(family.nodes, key=lambda node: (node.detector_reference_row, node.detector_reference_column)))
    for node in ordered:
        array = node.phase_prfs
        if (not isinstance(array, np.ndarray) or array.shape != (9, 9, 13, 13)
                or not np.issubdtype(array.dtype, np.number) or np.iscomplexobj(array)
                or not np.all(np.isfinite(array))):
            raise FluxEnvelopeError(f"Node {node.source_path} must contain a finite real (9,9,13,13) array.")
    return ordered


def build_flux_envelope(
    family: PRFFamily, selected_mask: np.ndarray,
    origin_row: int, origin_column: int,
) -> ApertureFluxEnvelope:
    """Build the exact raw node/phase/anchor aperture envelope."""

    nodes = _validated_family(family)
    anchors = enumerate_aperture_overlapping_anchors(selected_mask, origin_row, origin_column)
    pixels = tuple((origin_row + int(r), origin_column + int(c)) for r, c in np.argwhere(selected_mask))
    stacked = np.stack([node.phase_prfs.reshape(81, 13, 13) for node in nodes])
    flattened = stacked.reshape(25 * 81, 169)
    signed, absolute = accumulate_aperture_sums(flattened, pixels, anchors)

    def provenance(flat_index: int, array: np.ndarray) -> EnvelopeExtremumProvenance:
        model_index, anchor_index = np.unravel_index(flat_index, array.shape)
        node_index, phase_index = divmod(int(model_index), 81)
        phase_row, phase_column = divmod(phase_index, 9)
        node = nodes[node_index]
        return EnvelopeExtremumProvenance(
            float(node.detector_reference_row), float(node.detector_reference_column),
            Path(node.source_path), phase_row, phase_column,
            anchors[anchor_index][0], anchors[anchor_index][1],
        )

    maximum = int(np.argmax(signed)); minimum = int(np.argmin(signed)); absolute_maximum = int(np.argmax(absolute))
    combinations = 25 * 81 * len(anchors)
    return ApertureFluxEnvelope(
        float(signed.flat[maximum]), float(signed.flat[minimum]),
        float(absolute.flat[absolute_maximum]),
        provenance(maximum, signed), provenance(minimum, signed),
        provenance(absolute_maximum, absolute), len(anchors), 25, 81,
        combinations, family.camera, family.ccd, family.model_start_sector,
    )


def build_source_bound(
    source: TierCSourceMagnitude, m_signed_max: float, m_abs_max: float,
) -> TierCSourceBound:
    """Apply the exact target-referenced TESS-magnitude Tier C equations."""

    if not isinstance(source, TierCSourceMagnitude):
        raise FluxEnvelopeError("source must be a coordinate-free TierCSourceMagnitude.")
    if not isinstance(source.source_identifier, str) or not source.source_identifier.strip():
        raise FluxEnvelopeError("source_identifier must be nonblank.")
    if not isinstance(source.registry_path, str) or not source.registry_path.strip():
        raise FluxEnvelopeError("registry_path must be nonblank.")
    _integer(source.registry_row_number, "registry_row_number")
    source_tmag = _finite(source.source_tmag, "source_tmag")
    target_tmag = _finite(source.target_tmag, "target_tmag")
    signed_max = _finite(m_signed_max, "M_signed_max")
    absolute_max = _finite(m_abs_max, "M_abs_max")
    if absolute_max < 0.0:
        raise FluxEnvelopeError("M_abs_max must be nonnegative.")
    delta = source_tmag - target_tmag
    ratio = 10.0 ** (-0.4 * delta)
    if not math.isfinite(ratio):
        raise FluxEnvelopeError("The target-referenced brightness ratio is non-finite.")
    return TierCSourceBound(
        source, delta, ratio, signed_max, absolute_max,
        ratio * max(0.0, signed_max), ratio * absolute_max,
    )


def build_scene_bound(
    sources: Iterable[TierCSourceMagnitude], m_signed_max: float,
    m_abs_max: float,
) -> TierCSceneBound:
    """Build and deterministically sum canonical per-source Tier C bounds."""

    source_tuple = tuple(sources)
    keys = [(item.registry_path, item.registry_row_number, item.source_identifier) for item in source_tuple]
    if len(set(keys)) != len(keys):
        raise FluxEnvelopeError("Duplicate Tier C source provenance is not permitted.")
    ordered = tuple(sorted(source_tuple, key=lambda item: (item.registry_path, item.registry_row_number, item.source_identifier)))
    bounds = tuple(build_source_bound(item, m_signed_max, m_abs_max) for item in ordered)
    return TierCSceneBound(
        bounds,
        math.fsum(item.upper_signed_contribution for item in bounds),
        math.fsum(item.absolute_contribution_diagnostic for item in bounds),
        len(bounds),
    )


def detector_weights_are_convex(
    row_fraction: float, column_fraction: float,
) -> tuple[float, float, float, float]:
    """Return the frozen bilinear convexity fixture weights for validation."""

    row = _finite(row_fraction, "row_fraction")
    column = _finite(column_fraction, "column_fraction")
    if not 0.0 <= row <= 1.0 or not 0.0 <= column <= 1.0:
        raise FluxEnvelopeError("Detector interpolation fractions must lie in [0,1].")
    return ((1-row)*(1-column), (1-row)*column, row*(1-column), row*column)
