"""Validated Version 1 aperture-geometry computations."""

import numpy as np


def position_inside_stamp(x_pixel, y_pixel, shape):
    """Determine whether a projected coordinate falls inside a TPF stamp.

    Scientific purpose: apply the Version 1 local-pixel stamp boundary test.
    Parameters: ``x_pixel`` and ``y_pixel`` are local TPF coordinates; ``shape``
    is ``(rows, columns)``. Returns a Python boolean. Assumptions: pixel-center
    bounds extend from -0.5 through size-0.5, inclusively. Missing/non-finite
    coordinates return ``False``. Provenance: copied without algorithm changes
    from ``position_inside_stamp`` in ``code/34_run_full_hwc_tpf_geometry.py``.
    """
    rows, columns = shape
    return bool(
        np.isfinite(x_pixel)
        and np.isfinite(y_pixel)
        and -0.5 <= x_pixel <= columns - 0.5
        and -0.5 <= y_pixel <= rows - 0.5
    )


def nearest_pixel_in_aperture(mask, x_pixel, y_pixel):
    """Test whether the nearest integer pixel belongs to the aperture.

    Scientific purpose: reproduce Version 1 centroid-to-aperture membership.
    Parameters: ``mask`` is a two-dimensional boolean-like aperture mask and
    ``x_pixel``, ``y_pixel`` are local coordinates. Returns a Python boolean.
    Assumptions: coordinates are rounded with ``numpy.round`` and indexed as
    ``mask[row, column]``. Non-finite or out-of-mask coordinates return
    ``False``; missing values are never converted to an aperture hit.
    Provenance: copied without algorithm changes from ``nearest_pixel_in_mask``
    in ``code/34_run_full_hwc_tpf_geometry.py``.
    """
    if not np.isfinite(x_pixel) or not np.isfinite(y_pixel):
        return False
    column = int(np.round(x_pixel))
    row = int(np.round(y_pixel))
    if row < 0 or row >= mask.shape[0] or column < 0 or column >= mask.shape[1]:
        return False
    return bool(mask[row, column])


def minimum_distance_to_aperture_pixel_centers(mask, x_pixel, y_pixel):
    """Calculate centroid distance to the nearest aperture-pixel center.

    Scientific purpose: preserve the Version 1 Euclidean local-pixel distance.
    Parameters: ``mask`` is a two-dimensional aperture mask and ``x_pixel``,
    ``y_pixel`` are local coordinates. Returns a float in pixels. Assumptions:
    distance is measured to selected pixel centers, not aperture edges or a PRF
    footprint. An empty mask or non-finite coordinate returns ``numpy.nan``.
    Provenance: copied without algorithm changes from
    ``minimum_distance_to_mask_pixels`` in
    ``code/34_run_full_hwc_tpf_geometry.py``.
    """
    selected_rows, selected_columns = np.where(mask)
    if (
        len(selected_rows) == 0
        or not np.isfinite(x_pixel)
        or not np.isfinite(y_pixel)
    ):
        return np.nan
    distances = np.hypot(selected_columns - x_pixel, selected_rows - y_pixel)
    return float(np.nanmin(distances))


def aperture_pixel_count(mask):
    """Count selected pixels in an aperture mask.

    Scientific purpose: assemble the Version 1 pipeline-aperture size metric.
    Parameter: ``mask`` is a boolean-like aperture mask. Returns a Python
    integer. Assumptions: truth-valued elements are selected pixels, matching
    ``int(np.sum(pipeline_mask))`` in script 34. Missing mask elements receive
    no special filling or reinterpretation. Provenance: extracted from the
    geometry-row assembly in ``code/34_run_full_hwc_tpf_geometry.py``.
    """
    return int(np.sum(mask))
