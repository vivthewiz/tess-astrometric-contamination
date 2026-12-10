"""Frozen Version 2.1 astrometric authority and propagation.

This additive module implements the authority hierarchy locked in
``research/version2_1_design/astrometry_authority_lock.md``.  It does not
query catalogs, select sources, inspect apertures, or consult SPOC crowding
quantities.  NumPy/WCS pixel ordering is reported as local ``x`` (column) and
``y`` (row), matching the archived TPF WCS API.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real
from typing import Any, Literal

import numpy as np
from astropy import units as u
from astropy.coordinates import Distance, SkyCoord
from astropy.time import Time


AuthorityTier = Literal["A", "B", "C"]


class AstrometryError(ValueError):
    """Base exception for invalid Version 2.1 astrometry requests."""


class AstrometryAuthorityError(AstrometryError):
    """Raised when an alleged authority record violates its locked contract."""


class UnsupportedAstrometryError(AstrometryError):
    """Raised when coordinate-dependent work is requested for Tier C."""


class AstrometryPropagationError(AstrometryError):
    """Raised when an authoritative state cannot be propagated safely."""


@dataclass(frozen=True)
class AuthoritativeAstrometry:
    """One complete Tier A or registered Tier B ICRS astrometric state."""

    authority_tier: Literal["A", "B"]
    source_id: str
    authority_catalog: str
    astrometric_params_solved: int | None
    ra_deg: float
    dec_deg: float
    parallax_mas: float
    pmra_mas_per_year: float
    pmdec_mas_per_year: float
    reference_epoch_jyear: float
    reference_epoch_scale: str
    radial_velocity_km_s: float | None
    radial_velocity_available: bool
    radial_velocity_propagation_policy: str
    frame: str = "ICRS"
    proper_motion_ra_convention: str = "pm_ra_cosdec"
    provenance: str = ""


@dataclass(frozen=True)
class UnsupportedAstrometry:
    """Structured Tier C state containing no coordinate-like fields."""

    authority_tier: Literal["C"]
    source_identifier: str
    reason: str
    coordinate_dependent_placement_supported: bool = False
    provenance: str = "Version 2.1 frozen authority hierarchy"


AstrometryAuthority = AuthoritativeAstrometry | UnsupportedAstrometry


@dataclass(frozen=True)
class ObservationMidpoint:
    """Exact arithmetic midpoint of archived DATE-OBS and DATE-END UTC JDs."""

    date_obs: str
    date_end: str
    utc_jd: float
    utc_isot: str
    rule: str = "arithmetic midpoint of DATE-OBS and DATE-END in UTC Julian Date"


@dataclass(frozen=True)
class PropagatedAstrometry:
    """Authoritative ICRS coordinate propagated to one TPF midpoint."""

    authority: AuthoritativeAstrometry
    midpoint: ObservationMidpoint
    ra_deg: float
    dec_deg: float
    radial_velocity_available: bool
    radial_velocity_propagation_policy: str


@dataclass(frozen=True)
class WCSProjection:
    """Exact archived-WCS projection in local TPF column/row coordinates."""

    local_x: float
    local_y: float
    ra_deg: float
    dec_deg: float
    coordinate_provenance: str


def _finite(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise AstrometryAuthorityError(f"{name} must be a finite real value; found {value!r}.")
    result = float(value)
    if not math.isfinite(result):
        raise AstrometryAuthorityError(f"{name} must be a finite real value; found {value!r}.")
    return result


def _required_identifier(value: object, name: str) -> str:
    if isinstance(value, bool) or not isinstance(value, (str, Integral)):
        raise AstrometryAuthorityError(f"{name} must be an exact nonblank identifier.")
    result = str(value).strip()
    if not result:
        raise AstrometryAuthorityError(f"{name} must be an exact nonblank identifier.")
    return result


def build_gaia_dr2_authority(
    *, source_id: str | int, authority_catalog: str,
    astrometric_params_solved: int, ra_deg: float, dec_deg: float,
    parallax_mas: float, pmra_mas_per_year: float,
    pmdec_mas_per_year: float, reference_epoch_jyear: float,
    radial_velocity_km_s: float | None,
) -> AuthoritativeAstrometry:
    """Validate and preserve one exact Gaia DR2 five-parameter authority row."""

    identifier = _required_identifier(source_id, "Gaia DR2 source_id")
    if not identifier.isdigit():
        raise AstrometryAuthorityError(
            "Gaia DR2 source_id must be the exact decimal archive identifier."
        )
    if authority_catalog != "gaiadr2.gaia_source":
        raise AstrometryAuthorityError(
            "Tier A requires the exact gaiadr2.gaia_source authority record."
        )
    if isinstance(astrometric_params_solved, bool) or astrometric_params_solved != 31:
        raise AstrometryAuthorityError("Tier A requires astrometric_params_solved == 31.")
    ra = _finite(ra_deg, "RA")
    dec = _finite(dec_deg, "Dec")
    parallax = _finite(parallax_mas, "parallax")
    pmra = _finite(pmra_mas_per_year, "pmRA")
    pmdec = _finite(pmdec_mas_per_year, "pmDec")
    epoch = _finite(reference_epoch_jyear, "reference epoch")
    if not 0.0 <= ra < 360.0 or not -90.0 <= dec <= 90.0:
        raise AstrometryAuthorityError("RA/Dec lie outside the ICRS angular domain.")
    rv = None if radial_velocity_km_s is None else _finite(radial_velocity_km_s, "radial velocity")
    return AuthoritativeAstrometry(
        authority_tier="A", source_id=identifier,
        authority_catalog="gaiadr2.gaia_source", astrometric_params_solved=31,
        ra_deg=ra, dec_deg=dec, parallax_mas=parallax,
        pmra_mas_per_year=pmra, pmdec_mas_per_year=pmdec,
        reference_epoch_jyear=epoch, reference_epoch_scale="tcb",
        radial_velocity_km_s=rv, radial_velocity_available=rv is not None,
        radial_velocity_propagation_policy=(
            "measured radial velocity preserved" if rv is not None else
            "radial velocity missing in authority; Astropy apply_space_motion uses zero radial velocity without fabricating a measurement"
        ),
        provenance="exact gaiadr2.gaia_source five-parameter solution",
    )


def gj273_hipparcos2_authority() -> AuthoritativeAstrometry:
    """Return the sole frozen Tier B registration: GJ 273 / HIP 36208."""

    return AuthoritativeAstrometry(
        authority_tier="B", source_id="HIP 36208",
        authority_catalog="Hipparcos, the New Reduction (I/311/hip2)",
        astrometric_params_solved=None, ra_deg=111.85068496,
        dec_deg=5.23476427, parallax_mas=262.98,
        pmra_mas_per_year=572.51, pmdec_mas_per_year=-3693.51,
        reference_epoch_jyear=1991.25, reference_epoch_scale="tt",
        radial_velocity_km_s=None, radial_velocity_available=False,
        radial_velocity_propagation_policy=(
            "radial velocity missing in authority; Astropy apply_space_motion uses zero radial velocity without fabricating a measurement"
        ), provenance="frozen GJ 273/HIP 36208 Hipparcos-2 J1991.25 registration",
    )


def tier_c_authority(*, source_identifier: str, reason: str) -> UnsupportedAstrometry:
    """Return coordinate-free Tier C provenance without inventing astrometry."""

    identifier = _required_identifier(source_identifier, "source_identifier")
    if not isinstance(reason, str) or not reason.strip():
        raise AstrometryAuthorityError("Tier C reason must be a nonblank string.")
    return UnsupportedAstrometry("C", identifier, reason.strip())


def observation_midpoint(date_obs: str, date_end: str) -> ObservationMidpoint:
    """Calculate the exact archived TPF observation midpoint in UTC JD."""

    try:
        start = Time(date_obs, format="isot", scale="utc")
        end = Time(date_end, format="isot", scale="utc")
    except Exception as exc:
        raise AstrometryPropagationError("DATE-OBS and DATE-END must be valid UTC ISO times.") from exc
    if end.jd < start.jd:
        raise AstrometryPropagationError("DATE-END must not precede DATE-OBS.")
    midpoint = Time((start.jd + end.jd) / 2.0, format="jd", scale="utc")
    return ObservationMidpoint(str(date_obs), str(date_end), float(midpoint.jd), midpoint.isot)


def _skycoord(authority: AuthoritativeAstrometry) -> SkyCoord:
    epoch = Time(
        authority.reference_epoch_jyear, format="jyear",
        scale=authority.reference_epoch_scale,
    )
    kwargs: dict[str, Any] = dict(
        ra=authority.ra_deg * u.deg, dec=authority.dec_deg * u.deg,
        pm_ra_cosdec=authority.pmra_mas_per_year * u.mas / u.yr,
        pm_dec=authority.pmdec_mas_per_year * u.mas / u.yr,
        obstime=epoch, frame="icrs",
    )
    if authority.parallax_mas > 0.0:
        kwargs["distance"] = Distance(parallax=authority.parallax_mas * u.mas)
    if authority.radial_velocity_km_s is not None:
        kwargs["radial_velocity"] = authority.radial_velocity_km_s * u.km / u.s
    return SkyCoord(**kwargs)


def propagate_astrometry(
    authority: AstrometryAuthority, date_obs: str, date_end: str,
) -> PropagatedAstrometry:
    """Propagate a Tier A/B authority state to the exact archived midpoint."""

    if isinstance(authority, UnsupportedAstrometry):
        raise UnsupportedAstrometryError(
            f"Tier C source {authority.source_identifier!r} is unsupported for coordinate-dependent placement: {authority.reason}."
        )
    if not isinstance(authority, AuthoritativeAstrometry):
        raise AstrometryAuthorityError("authority must be a registered Version 2.1 authority state.")
    midpoint = observation_midpoint(date_obs, date_end)
    try:
        propagated = _skycoord(authority).apply_space_motion(
            new_obstime=Time(midpoint.utc_jd, format="jd", scale="utc")
        )
    except Exception as exc:
        raise AstrometryPropagationError(
            f"Astropy could not propagate authority {authority.source_id!r}."
        ) from exc
    return PropagatedAstrometry(
        authority=authority, midpoint=midpoint,
        ra_deg=float(propagated.icrs.ra.deg), dec_deg=float(propagated.icrs.dec.deg),
        radial_velocity_available=authority.radial_velocity_available,
        radial_velocity_propagation_policy=authority.radial_velocity_propagation_policy,
    )


def project_astrometry_to_wcs(propagated: PropagatedAstrometry, wcs: Any) -> WCSProjection:
    """Project a propagated ICRS coordinate through the exact supplied TPF WCS."""

    if not isinstance(propagated, PropagatedAstrometry):
        raise AstrometryPropagationError("A propagated authoritative coordinate is required.")
    world_coordinate = SkyCoord(
        propagated.ra_deg * u.deg, propagated.dec_deg * u.deg, frame="icrs"
    )
    try:
        x, y = wcs.world_to_pixel(world_coordinate)
    except Exception as exc:
        raise AstrometryPropagationError("The supplied archived TPF WCS could not project the coordinate.") from exc
    x_value, y_value = float(np.asarray(x)), float(np.asarray(y))
    if not math.isfinite(x_value) or not math.isfinite(y_value):
        raise AstrometryPropagationError("Archived TPF WCS returned a non-finite coordinate.")
    return WCSProjection(
        x_value, y_value, propagated.ra_deg, propagated.dec_deg,
        "authoritative ICRS state propagated to exact TPF midpoint and projected through exact archived TPF WCS",
    )
