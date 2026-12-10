"""Raw loader for one official TESS detector-grid PRF FITS product.

This Version 2 module performs file-format validation only. It does not
interpolate, normalize, shift, place, or integrate a PRF.

Coordinate convention
---------------------
Official detector-grid files store image axis 1 as detector column/x (RAWX)
and image axis 2 as detector row/y (RAWY). Astropy exposes a two-dimensional
FITS image in NumPy order as ``array[row, column]`` or ``array[y, x]``.
``detector_reference_row`` and ``detector_reference_column`` retain the
one-based physical CCD reference coordinates recorded by ``CCD_RREF`` and
``CCD_CREF``; this loader performs no coordinate conversion.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits


REQUIRED_PRIMARY_KEYWORDS = (
    "DATATYPE",
    "CCD_RREF",
    "CCD_CREF",
    "NSAMP",
    "VERSION",
    "CAM",
    "CCD",
    "PRF_RES",
)


class PRFFormatError(ValueError):
    """Raised when a FITS file is not a supported detector-grid PRF product."""


@dataclass(frozen=True)
class PRFModel:
    """Raw contents and metadata from one detector-grid PRF FITS file.

    Arrays are copied directly from the FITS HDUs with FITS image scaling
    disabled. No normalization, unit conversion, axis transposition, shifting,
    interpolation, or integration is performed.
    """

    source_path: Path
    prf_array: np.ndarray
    uncertainty_array: np.ndarray
    header: fits.Header
    detector_reference_row: float
    detector_reference_column: float
    nsamp: float
    version: str
    camera: int
    ccd: int
    prf_resolution: float
    array_shape: tuple[int, int]


def _required_header_value(header: fits.Header, keyword: str, path: Path) -> Any:
    """Return a required nonblank header value or raise an informative error."""

    if keyword not in header:
        raise PRFFormatError(
            f"PRF FITS file {path} is missing required primary-header "
            f"keyword {keyword!r}."
        )
    value = header[keyword]
    if value is None or (isinstance(value, str) and not value.strip()):
        raise PRFFormatError(
            f"PRF FITS file {path} has an empty required primary-header "
            f"keyword {keyword!r}."
        )
    return value


def _integer_metadata(value: Any, keyword: str, path: Path) -> int:
    """Validate an integer-valued FITS metadata field."""

    try:
        numeric_value = float(value)
    except (TypeError, ValueError) as exc:
        raise PRFFormatError(
            f"PRF FITS file {path} has non-numeric {keyword}={value!r}."
        ) from exc
    if not np.isfinite(numeric_value) or not numeric_value.is_integer():
        raise PRFFormatError(
            f"PRF FITS file {path} requires integer-valued {keyword}; "
            f"found {value!r}."
        )
    return int(numeric_value)


def _finite_float_metadata(value: Any, keyword: str, path: Path) -> float:
    """Validate a finite floating-point FITS metadata field."""

    try:
        numeric_value = float(value)
    except (TypeError, ValueError) as exc:
        raise PRFFormatError(
            f"PRF FITS file {path} has non-numeric {keyword}={value!r}."
        ) from exc
    if not np.isfinite(numeric_value):
        raise PRFFormatError(
            f"PRF FITS file {path} has non-finite {keyword}={value!r}."
        )
    return numeric_value


def load_prf_model(path: str | Path) -> PRFModel:
    """Load one official TESS detector-grid PRF FITS file without altering it.

    Parameters
    ----------
    path
        Local path to an official detector-grid FITS PRF product.

    Returns
    -------
    PRFModel
        A structured copy of the native PRF image, uncertainty image, primary
        header, detector reference metadata, sampling metadata, camera/CCD,
        version, PRF resolution, and two-dimensional array shape.

    Raises
    ------
    PRFFormatError
        If required keywords are absent or empty, metadata values are invalid,
        the file does not contain exactly a primary PRF image and one
        uncertainty image, either image is not two-dimensional, image shapes
        differ, or the HDUs do not identify the expected data types.
    OSError
        If Astropy cannot open or read the local FITS file.

    Notes
    -----
    FITS image scaling is disabled, and both arrays are copied before the file
    closes. Axis ordering remains native NumPy ordering:
    ``array[row, column]`` = ``array[y, x]``. Detector reference coordinates
    from ``CCD_RREF`` and ``CCD_CREF`` are returned exactly as numeric metadata;
    they are not converted to zero-based coordinates.
    """

    resolved_path = Path(path).expanduser().resolve()
    with fits.open(
        resolved_path,
        mode="readonly",
        memmap=False,
        do_not_scale_image_data=True,
        uint=False,
    ) as hdul:
        if len(hdul) != 2:
            raise PRFFormatError(
                f"PRF FITS file {resolved_path} must contain exactly two HDUs "
                f"(primary PRF and uncertainty image); found {len(hdul)}."
            )
        if not isinstance(hdul[0], fits.PrimaryHDU):
            raise PRFFormatError(
                f"PRF FITS file {resolved_path} HDU 0 must be a PrimaryHDU."
            )
        if not isinstance(hdul[1], fits.ImageHDU):
            raise PRFFormatError(
                f"PRF FITS file {resolved_path} HDU 1 must be an ImageHDU "
                "containing uncertainties."
            )
        if hdul[0].data is None or hdul[1].data is None:
            raise PRFFormatError(
                f"PRF FITS file {resolved_path} must contain data arrays in "
                "both HDU 0 and HDU 1."
            )

        header = hdul[0].header.copy()
        metadata = {
            keyword: _required_header_value(header, keyword, resolved_path)
            for keyword in REQUIRED_PRIMARY_KEYWORDS
        }
        primary_datatype = str(metadata["DATATYPE"]).strip().lower()
        if primary_datatype != "prf":
            raise PRFFormatError(
                f"PRF FITS file {resolved_path} HDU 0 must have DATATYPE='PRF'; "
                f"found {metadata['DATATYPE']!r}."
            )
        uncertainty_datatype = str(hdul[1].header.get("DATATYPE", "")).strip().lower()
        if uncertainty_datatype != "uncertainties":
            raise PRFFormatError(
                f"PRF FITS file {resolved_path} HDU 1 must have "
                "DATATYPE='Uncertainties'; found "
                f"{hdul[1].header.get('DATATYPE')!r}."
            )

        prf_array = np.array(hdul[0].data, copy=True)
        uncertainty_array = np.array(hdul[1].data, copy=True)

    if prf_array.ndim != 2 or uncertainty_array.ndim != 2:
        raise PRFFormatError(
            f"PRF FITS file {resolved_path} requires two-dimensional PRF and "
            f"uncertainty arrays; found {prf_array.shape} and "
            f"{uncertainty_array.shape}."
        )
    if prf_array.shape != uncertainty_array.shape:
        raise PRFFormatError(
            f"PRF FITS file {resolved_path} PRF and uncertainty shapes differ: "
            f"{prf_array.shape} versus {uncertainty_array.shape}."
        )

    return PRFModel(
        source_path=resolved_path,
        prf_array=prf_array,
        uncertainty_array=uncertainty_array,
        header=header,
        detector_reference_row=_finite_float_metadata(
            metadata["CCD_RREF"], "CCD_RREF", resolved_path
        ),
        detector_reference_column=_finite_float_metadata(
            metadata["CCD_CREF"], "CCD_CREF", resolved_path
        ),
        nsamp=_finite_float_metadata(metadata["NSAMP"], "NSAMP", resolved_path),
        version=str(metadata["VERSION"]).strip(),
        camera=_integer_metadata(metadata["CAM"], "CAM", resolved_path),
        ccd=_integer_metadata(metadata["CCD"], "CCD", resolved_path),
        prf_resolution=_finite_float_metadata(
            metadata["PRF_RES"], "PRF_RES", resolved_path
        ),
        array_shape=prf_array.shape,
    )
