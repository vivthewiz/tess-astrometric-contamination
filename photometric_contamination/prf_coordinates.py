"""Coordinate conversion for stored TESS PRF subpixel phases.

This module converts one detector-coordinate axis at a time. It does not load,
interpolate, shift, place, or integrate PRFs.

The stored phase ordering is reversed relative to detector fractional position:
for ``NSAMP=9``, fractions ``0/9, 1/9, ..., 8/9`` map to continuous stored
phase coordinates ``8, 7, ..., 0``. Fractions above ``8/9`` require periodic
phase wrapping coupled to an integer-pixel placement convention; that behavior
is intentionally unsupported here.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real


class PRFCoordinateError(ValueError):
    """Raised when a detector or phase coordinate is invalid."""


class PhaseWrappingNotImplementedError(PRFCoordinateError):
    """Raised when conversion would require unimplemented periodic wrapping."""


@dataclass(frozen=True)
class DetectorCoordinateParts:
    """Integer detector pixel and fractional position within that pixel.

    ``integer_pixel`` is the mathematical floor of the input coordinate.
    ``fractional_position`` is in the half-open interval ``[0, 1)``. This
    convention also applies to negative coordinates; for example, ``-0.25``
    becomes integer pixel ``-1`` and fractional position ``0.75``.
    """

    integer_pixel: int
    fractional_position: float


def _finite_real(value: Real, name: str) -> float:
    """Validate and return one finite, non-boolean real value."""

    if isinstance(value, bool) or not isinstance(value, Real):
        raise PRFCoordinateError(
            f"{name} must be a finite real number; found {value!r}."
        )
    numeric_value = float(value)
    if not math.isfinite(numeric_value):
        raise PRFCoordinateError(
            f"{name} must be a finite real number; found {value!r}."
        )
    return numeric_value


def _validated_nsamp(nsamp: int) -> int:
    """Validate a phase-grid sampling count."""

    if isinstance(nsamp, bool) or not isinstance(nsamp, Real):
        raise PRFCoordinateError(
            f"NSAMP must be an integer greater than one; found {nsamp!r}."
        )
    numeric_nsamp = float(nsamp)
    if (
        not math.isfinite(numeric_nsamp)
        or not numeric_nsamp.is_integer()
        or numeric_nsamp <= 1
    ):
        raise PRFCoordinateError(
            f"NSAMP must be an integer greater than one; found {nsamp!r}."
        )
    return int(numeric_nsamp)


def split_detector_coordinate(coordinate: Real) -> DetectorCoordinateParts:
    """Separate a detector coordinate into integer-pixel and fractional parts.

    Parameters
    ----------
    coordinate
        Finite detector row or column coordinate.

    Returns
    -------
    DetectorCoordinateParts
        The floor-defined integer pixel and fractional position in ``[0, 1)``.

    Notes
    -----
    This function is axis-independent and performs no conversion between TPF
    and PRF detector conventions.
    """

    numeric_coordinate = _finite_real(coordinate, "Detector coordinate")
    integer_pixel = math.floor(numeric_coordinate)
    fractional_position = numeric_coordinate - integer_pixel
    return DetectorCoordinateParts(
        integer_pixel=integer_pixel,
        fractional_position=fractional_position,
    )


def fractional_to_phase_coordinate(
    fractional_position: Real, nsamp: int = 9
) -> float:
    """Convert a detector fractional position to stored phase-grid coordinate.

    The supported mapping is ``phase = (NSAMP - 1) - NSAMP * fraction``.
    It reproduces the reversed phase ordering documented by the official MAST
    FITS tutorial.

    Fractions must lie in the directly represented closed interval
    ``[0, (NSAMP-1)/NSAMP]``. Larger fractions would cross the phase-grid
    boundary and require periodic wrapping plus an integer-pixel placement
    convention; this function raises rather than assuming that behavior.
    """

    validated_nsamp = _validated_nsamp(nsamp)
    fraction = _finite_real(fractional_position, "Fractional detector position")
    if fraction < 0.0 or fraction >= 1.0:
        raise PRFCoordinateError(
            "Fractional detector position must lie in the half-open interval "
            f"[0, 1); found {fractional_position!r}."
        )

    maximum_supported_fraction = (validated_nsamp - 1) / validated_nsamp
    if fraction > maximum_supported_fraction:
        raise PhaseWrappingNotImplementedError(
            f"Fractional detector position {fraction:.17g} exceeds the directly "
            f"represented limit {maximum_supported_fraction:.17g} for "
            f"NSAMP={validated_nsamp}. Periodic phase wrapping is intentionally "
            "unimplemented because it requires a validated integer-pixel "
            "placement convention."
        )

    return (validated_nsamp - 1) - validated_nsamp * fraction


def enclosing_phase_indices(
    phase_coordinate: Real, nsamp: int = 9
) -> tuple[int, int]:
    """Identify the lower and upper stored phases enclosing one coordinate.

    Exact stored nodes return the same index twice. Non-node interior
    coordinates return adjacent indices. Coordinates outside the closed stored
    domain ``[0, NSAMP-1]`` raise an explicit wrapping error.
    """

    validated_nsamp = _validated_nsamp(nsamp)
    phase = _finite_real(phase_coordinate, "Phase-grid coordinate")
    maximum_phase = validated_nsamp - 1
    if phase < 0.0 or phase > maximum_phase:
        raise PhaseWrappingNotImplementedError(
            f"Phase-grid coordinate {phase:.17g} lies outside the supported "
            f"interior domain [0, {maximum_phase}]. Periodic phase wrapping is "
            "intentionally unimplemented."
        )

    lower_phase = math.floor(phase)
    if phase == lower_phase:
        return lower_phase, lower_phase
    return lower_phase, lower_phase + 1


def phase_cell_fraction(phase_coordinate: Real, nsamp: int = 9) -> float:
    """Return the interpolation fraction within the enclosing phase cell.

    Returns zero at an exact stored node. For an interior coordinate between
    adjacent phases, returns ``phase_coordinate - lower_phase`` in ``(0, 1)``.
    This function computes a coordinate fraction only; it does not interpolate
    PRF values.
    """

    phase = _finite_real(phase_coordinate, "Phase-grid coordinate")
    lower_phase, upper_phase = enclosing_phase_indices(phase, nsamp=nsamp)
    if lower_phase == upper_phase:
        return 0.0
    return phase - lower_phase
