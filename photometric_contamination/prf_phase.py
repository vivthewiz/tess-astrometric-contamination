"""Extraction of stored subpixel-phase PRFs from a loaded TESS PRF model.

This Version 2 module partitions the native detector-grid array only. It does
not interpolate, normalize, shift, place, or integrate a PRF.

The loaded FITS image follows NumPy ``array[row, column]`` ordering. Phase-grid
axes follow the same convention: ``phase_prfs[row_phase, column_phase,
physical_row, physical_column]``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .prf import PRFModel


class PhasePRFError(ValueError):
    """Raised when a loaded PRF cannot be partitioned into a phase grid."""


@dataclass(frozen=True)
class PhasePRFGrid:
    """Raw phase-specific PRFs and detector metadata from one loaded model.

    ``phase_prfs`` has axis order ``(row_phase, column_phase, physical_row,
    physical_column)``. The array contains exact copies of the stored values;
    no scaling or scientific calculation is applied.
    """

    nsamp: int
    phase_prfs: np.ndarray
    detector_reference_row: float
    detector_reference_column: float
    camera: int
    ccd: int
    version: str


def extract_phase_prfs(model: PRFModel) -> PhasePRFGrid:
    """Extract every interleaved phase-specific PRF from a loaded model.

    Parameters
    ----------
    model
        A raw detector-grid PRF loaded by
        :func:`photometric_contamination.prf.load_prf_model`.

    Returns
    -------
    PhasePRFGrid
        A grid whose first two axes are row and column phase and whose final
        two axes are physical PRF row and column. For the official
        ``NSAMP=9``, 117-by-117 products this shape is ``(9, 9, 13, 13)``.

    Raises
    ------
    PhasePRFError
        If ``NSAMP`` is not a positive integer, the source array is not
        two-dimensional, its dimensions are not divisible by ``NSAMP``, or
        extraction does not produce identical nonempty phase-array shapes.

    Notes
    -----
    Extraction uses ``model.prf_array[row_phase::nsamp,
    column_phase::nsamp]``. Each slice is copied into the returned array with
    the source dtype unchanged. There is no interpolation, normalization,
    shifting, coordinate conversion, placement, or integration.
    """

    try:
        numeric_nsamp = float(model.nsamp)
    except (TypeError, ValueError) as exc:
        raise PhasePRFError(
            f"PRF NSAMP must be a positive integer; found {model.nsamp!r}."
        ) from exc
    if (
        not np.isfinite(numeric_nsamp)
        or not numeric_nsamp.is_integer()
        or numeric_nsamp <= 0
    ):
        raise PhasePRFError(
            f"PRF NSAMP must be a positive integer; found {model.nsamp!r}."
        )
    nsamp = int(numeric_nsamp)

    source = model.prf_array
    if source.ndim != 2:
        raise PhasePRFError(
            "PRF array must be two-dimensional in array[row, column] order; "
            f"found shape {source.shape}."
        )
    rows, columns = source.shape
    if rows % nsamp != 0 or columns % nsamp != 0:
        raise PhasePRFError(
            f"PRF array dimensions {source.shape} must both be divisible by "
            f"NSAMP={nsamp}."
        )

    extracted = [
        source[row_phase::nsamp, column_phase::nsamp]
        for row_phase in range(nsamp)
        for column_phase in range(nsamp)
    ]
    shapes = {phase_prf.shape for phase_prf in extracted}
    if len(shapes) != 1:
        raise PhasePRFError(
            "All extracted phase-specific PRFs must have identical shapes; "
            f"found {sorted(shapes)}."
        )
    phase_shape = next(iter(shapes))
    if 0 in phase_shape:
        raise PhasePRFError(
            f"Extracted phase-specific PRFs must be nonempty; found {phase_shape}."
        )

    phase_prfs = np.empty(
        (nsamp, nsamp, phase_shape[0], phase_shape[1]),
        dtype=source.dtype,
    )
    for row_phase in range(nsamp):
        for column_phase in range(nsamp):
            phase_prfs[row_phase, column_phase] = source[
                row_phase::nsamp, column_phase::nsamp
            ]

    return PhasePRFGrid(
        nsamp=nsamp,
        phase_prfs=phase_prfs,
        detector_reference_row=model.detector_reference_row,
        detector_reference_column=model.detector_reference_column,
        camera=model.camera,
        ccd=model.ccd,
        version=model.version,
    )
