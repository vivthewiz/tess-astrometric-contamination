"""Validated Version 1 coordinate conversion helpers."""

import astropy.units as u
from astropy.coordinates import SkyCoord
import numpy as np


def safe_finite_float(value):
    """Convert a scalar to a finite float while preserving missingness.

    Scientific purpose: normalize WCS and metadata scalars used by Version 1.
    Parameter: any scalar-like ``value``. Returns a finite Python float or
    ``numpy.nan``. Assumptions: infinities are invalid. Failed conversion,
    missing values, NaN, and infinities return NaN rather than zero or a
    fallback. Provenance: copied without algorithm changes from ``safe_float``
    in ``code/34_run_full_hwc_tpf_geometry.py``.
    """
    try:
        result = float(value)
        if np.isfinite(result):
            return result
    except (TypeError, ValueError):
        pass
    return np.nan


def world_to_local_pixel(tpf, ra_deg, dec_deg):
    """Project a world coordinate into local TPF pixel coordinates.

    Scientific purpose: apply the TPF WCS used by Version 1. Parameters:
    ``tpf`` supplies ``tpf.wcs.world_to_pixel`` and ``ra_deg``, ``dec_deg`` are
    ICRS-like coordinates in degrees. Returns ``(x_local, y_local)`` as finite
    floats or NaNs. Assumptions: Astropy ``SkyCoord`` with degree units and the
    TPF's own WCS; no rounding, clipping, epoch correction, or offset is added.
    Non-finite input coordinates return ``(nan, nan)``. Non-finite WCS outputs
    are converted to NaN. Provenance: copied without algorithm changes from
    ``world_to_local_pixel`` in ``code/34_run_full_hwc_tpf_geometry.py``.
    """
    if not np.isfinite(ra_deg) or not np.isfinite(dec_deg):
        return np.nan, np.nan
    coordinate = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg)
    x_pixel, y_pixel = tpf.wcs.world_to_pixel(coordinate)
    return safe_finite_float(x_pixel), safe_finite_float(y_pixel)
