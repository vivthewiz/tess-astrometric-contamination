"""Interior bilinear interpolation among stored TESS phase-specific PRFs.

This Version 2 module interpolates only within the closed stored phase domain.
It does not perform detector-position interpolation, periodic wrapping,
shifting, placement, normalization, aperture integration, or target analysis.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .prf_coordinates import enclosing_phase_indices, phase_cell_fraction
from .prf_phase import PhasePRFGrid


class PhaseInterpolationError(ValueError):
    """Raised when a phase grid cannot support bilinear interpolation."""


@dataclass(frozen=True)
class InterpolatedPhasePRF:
    """Result and provenance of one interior phase interpolation.

    ``weights`` and ``contributing_phase_indices`` use the fixed order
    ``(r0,c0), (r0,c1), (r1,c0), (r1,c1)``. At an exact node or along one
    phase-grid axis, indices may repeat and the corresponding unused weights
    are zero.
    """

    prf_array: np.ndarray
    weights: tuple[float, float, float, float]
    contributing_phase_indices: tuple[
        tuple[int, int],
        tuple[int, int],
        tuple[int, int],
        tuple[int, int],
    ]


def interpolate_phase_prf(
    grid: PhasePRFGrid,
    row_phase_coordinate: float,
    column_phase_coordinate: float,
) -> InterpolatedPhasePRF:
    """Bilinearly interpolate a PRF within the stored phase grid.

    Parameters
    ----------
    grid
        Extracted phase-specific PRFs with axis order ``(row_phase,
        column_phase, physical_row, physical_column)``.
    row_phase_coordinate, column_phase_coordinate
        Continuous coordinates in the closed stored phase domain
        ``[0, grid.nsamp-1]``. Coordinates outside that domain propagate
        :class:`~photometric_contamination.prf_coordinates.PhaseWrappingNotImplementedError`.

    Returns
    -------
    InterpolatedPhasePRF
        The element-by-element bilinear result, four weights, and four
        contributing ``(row_phase, column_phase)`` index pairs.

    Notes
    -----
    The function neither clamps nor wraps coordinates. It applies no
    post-interpolation normalization. At an exact stored node it returns an
    exact copy of that stored PRF without floating-point arithmetic.
    """

    if not isinstance(grid, PhasePRFGrid):
        raise TypeError(
            f"grid must be a PhasePRFGrid; found {type(grid).__name__}."
        )
    if grid.phase_prfs.ndim != 4:
        raise PhaseInterpolationError(
            "Phase PRF array must have four axes "
            "(row_phase, column_phase, physical_row, physical_column); "
            f"found shape {grid.phase_prfs.shape}."
        )
    if grid.phase_prfs.shape[:2] != (grid.nsamp, grid.nsamp):
        raise PhaseInterpolationError(
            f"Phase-grid axes {grid.phase_prfs.shape[:2]} do not match "
            f"NSAMP={grid.nsamp}."
        )

    row_lower, row_upper = enclosing_phase_indices(
        row_phase_coordinate, nsamp=grid.nsamp
    )
    column_lower, column_upper = enclosing_phase_indices(
        column_phase_coordinate, nsamp=grid.nsamp
    )
    row_fraction = phase_cell_fraction(
        row_phase_coordinate, nsamp=grid.nsamp
    )
    column_fraction = phase_cell_fraction(
        column_phase_coordinate, nsamp=grid.nsamp
    )

    weights = (
        (1.0 - row_fraction) * (1.0 - column_fraction),
        (1.0 - row_fraction) * column_fraction,
        row_fraction * (1.0 - column_fraction),
        row_fraction * column_fraction,
    )
    contributing_indices = (
        (row_lower, column_lower),
        (row_lower, column_upper),
        (row_upper, column_lower),
        (row_upper, column_upper),
    )

    if row_lower == row_upper and column_lower == column_upper:
        interpolated = np.array(
            grid.phase_prfs[row_lower, column_lower], copy=True
        )
    else:
        output_dtype = np.result_type(grid.phase_prfs.dtype, np.float64)
        interpolated = np.zeros(
            grid.phase_prfs.shape[-2:], dtype=output_dtype
        )
        for weight, (row_phase, column_phase) in zip(
            weights, contributing_indices, strict=True
        ):
            interpolated += (
                weight * grid.phase_prfs[row_phase, column_phase]
            )

    return InterpolatedPhasePRF(
        prf_array=interpolated,
        weights=weights,
        contributing_phase_indices=contributing_indices,
    )
