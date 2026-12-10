"""Additive Version 2.1 contamination-result assembly.

This module combines an authoritative target aperture flux, deterministic
Tier A/B neighbor contributions, and an optional coordinate-free Tier C upper
bound.  It performs no catalog querying, astrometry, PRF modeling, source
selection, transit correction, or interpretation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from numbers import Real
from typing import Iterable, Literal

import numpy as np


SceneState = Literal[
    "complete_astrometric_scene",
    "bounded_scene_incompleteness",
    "unsupported_scene_incompleteness",
]


class Version21ResultError(ValueError):
    """Base exception for invalid Version 2.1 result/provenance structures."""


@dataclass(frozen=True)
class AuthoritativeContribution:
    """One finite signed Tier A/B modeled neighbor aperture contribution."""

    source_identifier: str
    authority_tier: Literal["A", "B"]
    scaled_aperture_contribution: float
    provenance: str


@dataclass(frozen=True)
class Version21ContaminationResult:
    """Frozen Version 2.1 interval, authority accounting, and provenance."""

    target_aperture_flux: float
    authoritative_neighbor_flux: float
    tier_c_upper_bound: float | None
    f_known: float | None
    f_lower: float | None
    f_upper: float | None
    interval_width: float | None
    authority_tier_a_count: int
    authority_tier_b_count: int
    tier_c_count: int
    scene_state: SceneState
    authoritative_contributions: tuple[AuthoritativeContribution, ...]
    tier_c_source_identifiers: tuple[str, ...]
    target_authority_supported: bool
    scientific_domain_valid: bool
    state_reason: str
    target_flux_provenance: str
    tier_c_bound_provenance: str
    accumulation_rule: str = "canonical source order followed by math.fsum"
    f_known_semantics: str = "target fraction within the authoritative Tier A/B modeled stellar scene only"
    tier_c_bound_semantics: str = "coordinate-free upper bound for frozen-inventory Tier C stellar aperture contribution"


def _numeric(value: object) -> float | None:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _validate_contribution(item: AuthoritativeContribution) -> AuthoritativeContribution:
    if not isinstance(item, AuthoritativeContribution):
        raise Version21ResultError("Every authoritative contribution must use the frozen dataclass.")
    if not isinstance(item.source_identifier, str) or not item.source_identifier.strip():
        raise Version21ResultError("source_identifier must be nonblank.")
    if item.authority_tier not in ("A", "B"):
        raise Version21ResultError("Authoritative neighbor tier must be A or B.")
    value = _numeric(item.scaled_aperture_contribution)
    if value is None:
        raise Version21ResultError("Authoritative contributions must be finite; finite negatives are preserved.")
    if not isinstance(item.provenance, str) or not item.provenance.strip():
        raise Version21ResultError("Contribution provenance must be nonblank.")
    return AuthoritativeContribution(item.source_identifier.strip(), item.authority_tier, value, item.provenance)


def build_version2_1_result(
    target_aperture_flux: float,
    authoritative_contributions: Iterable[AuthoritativeContribution],
    tier_c_source_identifiers: Iterable[str],
    tier_c_upper_bound: float | None,
    *, target_authority_supported: bool = True,
    target_flux_provenance: str = "caller-supplied authoritative Version 2.1 target aperture flux",
    tier_c_bound_provenance: str = "coordinate-free frozen-inventory Tier C scene bound",
) -> Version21ContaminationResult:
    """Assemble the exact Version 2.1 known-scene fraction and Tier C interval."""

    if not isinstance(target_authority_supported, bool):
        raise Version21ResultError("target_authority_supported must be a Python Boolean.")
    if not isinstance(target_flux_provenance, str) or not target_flux_provenance.strip():
        raise Version21ResultError("target_flux_provenance must be nonblank.")
    if not isinstance(tier_c_bound_provenance, str) or not tier_c_bound_provenance.strip():
        raise Version21ResultError("tier_c_bound_provenance must be nonblank.")
    validated = tuple(_validate_contribution(item) for item in authoritative_contributions)
    identifiers = [item.source_identifier for item in validated]
    if len(set(identifiers)) != len(identifiers):
        raise Version21ResultError("Duplicate authoritative source identifiers are not permitted.")
    ordered = tuple(sorted(validated, key=lambda item: (item.source_identifier, item.authority_tier, item.provenance)))
    supplied_tier_c = tuple(tier_c_source_identifiers)
    if any(not isinstance(item, str) or not item.strip() for item in supplied_tier_c):
        raise Version21ResultError("Tier C source identifiers must be nonblank strings.")
    tier_c = tuple(sorted(item.strip() for item in supplied_tier_c))
    if len(set(tier_c)) != len(tier_c):
        raise Version21ResultError("Duplicate Tier C source identifiers are not permitted.")
    target = _numeric(target_aperture_flux)
    known = math.fsum(item.scaled_aperture_contribution for item in ordered)
    upper = _numeric(tier_c_upper_bound) if tier_c_upper_bound is not None else None
    invalid_reason = None
    if not target_authority_supported:
        invalid_reason = "target authority is unsupported"
    elif target is None or target <= 0.0:
        invalid_reason = "target aperture flux T must be finite and positive"
    elif target + known <= 0.0 or not math.isfinite(target + known):
        invalid_reason = "T + K must be finite and positive"
    elif tier_c and (upper is None or upper < 0.0):
        invalid_reason = "Tier C exists but no scientifically justified finite nonnegative U_total is available"
    elif not tier_c and tier_c_upper_bound is not None and (upper is None or upper != 0.0):
        invalid_reason = "a complete astrometric scene requires U_total = 0 when supplied"
    elif tier_c and (target + known + upper <= 0.0 or not math.isfinite(target + known + upper)):
        invalid_reason = "T + K + U must be finite and positive"

    a_count = sum(item.authority_tier == "A" for item in ordered)
    b_count = sum(item.authority_tier == "B" for item in ordered)
    if invalid_reason is not None:
        return Version21ContaminationResult(
            float(target_aperture_flux) if target is not None else math.nan,
            known, upper, None, None, None, None, a_count, b_count, len(tier_c),
            "unsupported_scene_incompleteness", ordered, tier_c,
            target_authority_supported, False, invalid_reason,
            target_flux_provenance, tier_c_bound_provenance,
        )

    assert target is not None
    f_known = target / (target + known)
    if not math.isfinite(f_known) or not 0.0 <= f_known <= 1.0:
        return Version21ContaminationResult(
            target, known, upper, None, None, None, None, a_count, b_count,
            len(tier_c), "unsupported_scene_incompleteness", ordered, tier_c,
            True, False, "known-scene target fraction lies outside its scientific domain",
            target_flux_provenance, tier_c_bound_provenance,
        )
    if not tier_c:
        return Version21ContaminationResult(
            target, known, 0.0 if upper is None else upper,
            f_known, f_known, f_known, 0.0, a_count, b_count, 0,
            "complete_astrometric_scene", ordered, tier_c, True, True,
            "no Tier C source exists in the frozen inventory",
            target_flux_provenance, tier_c_bound_provenance,
        )
    assert upper is not None
    f_lower = target / (target + known + upper)
    if not (math.isfinite(f_lower) and math.isfinite(f_known) and 0.0 <= f_lower <= f_known <= 1.0):
        return Version21ContaminationResult(
            target, known, upper, None, None, None, None, a_count, b_count,
            len(tier_c), "unsupported_scene_incompleteness", ordered, tier_c,
            True, False, "target-fraction interval lies outside its scientific domain",
            target_flux_provenance, tier_c_bound_provenance,
        )
    return Version21ContaminationResult(
        target, known, upper, f_known, f_lower, f_known, f_known - f_lower,
        a_count, b_count, len(tier_c), "bounded_scene_incompleteness",
        ordered, tier_c, True, True,
        "at least one Tier C source exists and a finite coordinate-free U_total yields a valid interval",
        target_flux_provenance, tier_c_bound_provenance,
    )


def parse_report_boolean(value: object) -> bool:
    """Parse only strict future Version 2.1 report Boolean representations."""

    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.lower()
        if normalized == "true":
            return True
        if normalized == "false":
            return False
    raise Version21ResultError(
        "Future Version 2.1 report Boolean must be Python bool or exact case-insensitive 'true'/'false'."
    )


def canonical_result_json(result: Version21ContaminationResult) -> str:
    """Serialize one immutable result deterministically without NaN output."""

    if not isinstance(result, Version21ContaminationResult):
        raise Version21ResultError("result must be a Version21ContaminationResult.")
    payload = asdict(result)
    if not result.scientific_domain_valid and not math.isfinite(payload["target_aperture_flux"]):
        payload["target_aperture_flux"] = None
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
