"""Combine independently integrated stellar PRFs into scene-flux fractions.

This Version 2 module begins after PRF placement and binary aperture
integration.  It scales each accepted stellar source by its relative TESS
magnitude, adds the scaled aperture contributions linearly, and returns
explicitly denominated modeled stellar-flux quantities.

The module does not query catalogs, select sources, normalize PRFs, model
background, propagate uncertainty, correct light curves or transits, infer
planet properties, or assess habitability.  Its outputs are catalog- and
PRF-model-derived quantities, not measurements or a reproduction of SPOC
``CROWDSAP``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from numbers import Integral, Real
from typing import Literal

import numpy as np

from .aperture_integration import ApertureIntegrationResult


SCIENTIFIC_METHOD_DESCRIPTION = (
    "Catalog-scaled Version 2 modeled stellar aperture-flux accounting"
)
BRIGHTNESS_REFERENCE_RULE = "target_tess_magnitude"
SUMMATION_RULE = "canonical_source_order_math_fsum"
MAGNITUDE_SYSTEM = "TESS"
SCENE_ACCOUNTING_ABSOLUTE_TOLERANCE = 1e-12

SourceRole = Literal["target", "neighbor"]
PRFModelApplicability = Literal["applicable", "inapplicable", "unknown"]


class ContaminationEngineError(ValueError):
    """Base exception for an invalid stellar-scene accounting request."""


class ContaminationInputError(ContaminationEngineError):
    """Raised when the structured request or an upstream result is invalid."""


class SourceIdentityError(ContaminationEngineError):
    """Raised for target/neighbor identity collisions or ambiguous identities."""


class SourceRoleError(ContaminationEngineError):
    """Raised when a target or neighbor carries the wrong scientific role."""


class BrightnessMetadataError(ContaminationEngineError):
    """Raised for invalid TESS-magnitude or catalog brightness provenance."""


class BrightnessScalingError(ContaminationEngineError):
    """Raised when relative TESS-magnitude scaling is not representable."""


class SceneMetadataMismatchError(ContaminationEngineError):
    """Raised when sources do not share one detector/aperture/model context."""


class UnsupportedSourceModelError(ContaminationEngineError):
    """Raised when a source is saturated or its PRF model is inapplicable."""


class SceneFluxAccountingError(ContaminationEngineError):
    """Raised when scene-flux or fraction identities fail validation."""


class UncertaintyPropagationNotImplementedError(ContaminationEngineError):
    """Raised when uncertainty propagation is explicitly requested."""


@dataclass(frozen=True)
class SourceBrightness:
    """TESS-band brightness and complete catalog identity provenance."""

    source_identifier: str
    source_role: SourceRole
    tic_id: int | None
    gaia_source_id: str | None
    catalog_name: str
    catalog_version: str
    catalog_source_identifier: str
    tess_magnitude: float
    tess_magnitude_uncertainty: float | None
    magnitude_system: Literal["TESS"]
    magnitude_field: str
    magnitude_provenance: str
    tess_magnitude_is_estimated: bool


@dataclass(frozen=True)
class IntegratedSource:
    """One source's brightness, aperture result, and PRF applicability."""

    brightness: SourceBrightness
    aperture_result: ApertureIntegrationResult
    saturation_status: bool | None = None
    prf_model_applicability: PRFModelApplicability = "unknown"
    prf_model_applicability_provenance: str = "not supplied"


@dataclass(frozen=True)
class ContaminationEngineInput:
    """Complete request for deterministic stellar scene-flux accounting."""

    target: IntegratedSource
    neighbors: tuple[IntegratedSource, ...]
    camera: int
    ccd: int
    sector: int
    aperture_source: str
    aperture_product_identifier: str | None
    product_type: str | None
    cadence_type: str | None
    exposure_time_seconds: float | None
    pipeline_version: str | None
    data_release: int | None
    catalog_name: str
    catalog_version: str
    scene_selection_provenance: str
    brightness_reference_rule: Literal["target_tess_magnitude"]
    summation_rule: Literal["canonical_source_order_math_fsum"]
    scientific_method_version: str
    request_uncertainty_propagation: bool = False


@dataclass(frozen=True)
class NeighborContribution:
    """One accepted neighbor's scaled aperture contribution and provenance."""

    source_identifier: str
    tic_id: int | None
    gaia_source_id: str | None
    catalog_source_identifier: str
    tess_magnitude: float
    tess_magnitude_uncertainty: float | None
    delta_tess_magnitude_neighbor_minus_target: float
    neighbor_to_target_brightness_ratio: float
    raw_aperture_selected_prf_flux: float
    scaled_neighbor_aperture_flux_in_target_reference_units: float
    modeled_fraction_of_stellar_aperture_flux: float | None
    aperture_result: ApertureIntegrationResult
    geometric_aperture_overlap: bool
    nonzero_scaled_aperture_contribution: bool
    detector_clipped: bool
    output_clipped: bool
    contains_negative_modeled_values: bool
    no_source_aperture_overlap: bool
    saturation_status: bool | None
    prf_model_applicability: PRFModelApplicability
    prf_model_applicability_provenance: str


@dataclass(frozen=True)
class ContaminationEngineResult:
    """Modeled stellar aperture-flux accounting with complete provenance."""

    modeled_target_aperture_flux_in_target_reference_units: float
    modeled_summed_neighbor_aperture_flux_in_target_reference_units: float
    modeled_total_stellar_aperture_flux_in_target_reference_units: float
    modeled_target_fraction_of_stellar_aperture_flux: float | None
    modeled_neighbor_fraction_of_stellar_aperture_flux: float | None
    modeled_neighbor_to_target_aperture_flux_ratio: float | None
    neighbor_contributions: tuple[NeighborContribution, ...]
    neighbor_count_supplied: int
    neighbor_count_with_geometric_aperture_overlap: int
    neighbor_count_with_nonzero_scaled_aperture_contribution: int
    neighbor_count_detector_clipped: int
    neighbor_count_output_clipped: int
    no_neighbors: bool
    zero_neighbor_contribution: bool
    zero_target_aperture_flux: bool
    zero_total_stellar_aperture_flux: bool
    contains_negative_modeled_contributions: bool
    fractions_outside_unit_interval: bool
    source_count_with_unknown_saturation_status: int
    source_count_with_unknown_prf_model_applicability: int
    scene_flux_conservation_residual: float
    fraction_sum_residual: float | None
    complete_input: ContaminationEngineInput
    target_aperture_provenance: ApertureIntegrationResult
    complete_neighbor_aperture_provenance: tuple[
        ApertureIntegrationResult, ...
    ]
    canonical_source_order: tuple[str, ...]
    scientific_method_description: str


def _nonblank_text(value: object, name: str, error_type: type[Exception]) -> str:
    if not isinstance(value, str) or not value.strip():
        raise error_type(f"{name} must be a nonblank string.")
    return value


def _optional_nonblank_text(
    value: object, name: str, error_type: type[Exception]
) -> str | None:
    if value is None:
        return None
    return _nonblank_text(value, name, error_type)


def _positive_integer(
    value: object, name: str, error_type: type[Exception]
) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (Integral, np.integer)
    ):
        raise error_type(f"{name} must be a positive integer; found {value!r}.")
    integer = int(value)
    if integer <= 0:
        raise error_type(f"{name} must be a positive integer; found {value!r}.")
    return integer


def _optional_positive_integer(
    value: object, name: str, error_type: type[Exception]
) -> int | None:
    if value is None:
        return None
    return _positive_integer(value, name, error_type)


def _finite_real(value: object, name: str, error_type: type[Exception]) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise error_type(f"{name} must be a finite real number; found {value!r}.")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise error_type(f"{name} must be a finite real number; found {value!r}.")
    return numeric


def _validate_brightness(brightness: object) -> SourceBrightness:
    if not isinstance(brightness, SourceBrightness):
        raise ContaminationInputError(
            "Every integrated source must contain a SourceBrightness."
        )
    _nonblank_text(
        brightness.source_identifier,
        "source_identifier",
        SourceIdentityError,
    )
    if brightness.source_role not in ("target", "neighbor"):
        raise SourceRoleError(
            "SourceBrightness.source_role must be 'target' or 'neighbor'."
        )
    _optional_positive_integer(brightness.tic_id, "TIC ID", SourceIdentityError)
    _optional_nonblank_text(
        brightness.gaia_source_id, "Gaia source ID", SourceIdentityError
    )
    for name in (
        "catalog_name",
        "catalog_version",
        "catalog_source_identifier",
        "magnitude_field",
        "magnitude_provenance",
    ):
        _nonblank_text(
            getattr(brightness, name), name, BrightnessMetadataError
        )
    _finite_real(
        brightness.tess_magnitude,
        "tess_magnitude",
        BrightnessMetadataError,
    )
    if brightness.tess_magnitude_uncertainty is not None:
        uncertainty = _finite_real(
            brightness.tess_magnitude_uncertainty,
            "tess_magnitude_uncertainty",
            BrightnessMetadataError,
        )
        if uncertainty < 0.0:
            raise BrightnessMetadataError(
                "tess_magnitude_uncertainty must be nonnegative."
            )
    if brightness.magnitude_system != MAGNITUDE_SYSTEM:
        raise BrightnessMetadataError(
            "magnitude_system must be exactly 'TESS'."
        )
    if not isinstance(
        brightness.tess_magnitude_is_estimated, (bool, np.bool_)
    ):
        raise BrightnessMetadataError(
            "tess_magnitude_is_estimated must be boolean."
        )
    return brightness


def _validate_integrated_source(
    source: object, expected_role: SourceRole
) -> IntegratedSource:
    if not isinstance(source, IntegratedSource):
        raise ContaminationInputError(
            f"Every {expected_role} must be an IntegratedSource."
        )
    brightness = _validate_brightness(source.brightness)
    if brightness.source_role != expected_role:
        raise SourceRoleError(
            f"Expected source role {expected_role!r}; found "
            f"{brightness.source_role!r} for "
            f"{brightness.source_identifier!r}."
        )
    if not isinstance(source.aperture_result, ApertureIntegrationResult):
        raise ContaminationInputError(
            f"Source {brightness.source_identifier!r} must carry a complete "
            "ApertureIntegrationResult."
        )
    aperture_role = source.aperture_result.integration_input.source_role
    if aperture_role != expected_role:
        raise SourceRoleError(
            f"Source {brightness.source_identifier!r} has aperture role "
            f"{aperture_role!r}, expected {expected_role!r}."
        )
    aperture_identifier = (
        source.aperture_result.integration_input.source_identifier
    )
    if aperture_identifier != brightness.source_identifier:
        raise SourceIdentityError(
            f"Brightness and aperture source identifiers disagree for "
            f"{brightness.source_identifier!r}."
        )
    aperture_tic_id = source.aperture_result.integration_input.tic_id
    if (
        brightness.tic_id is not None
        and aperture_tic_id is not None
        and brightness.tic_id != aperture_tic_id
    ):
        raise SourceIdentityError(
            f"Brightness and aperture TIC identifiers disagree for "
            f"{brightness.source_identifier!r}."
        )
    if source.saturation_status is not None and not isinstance(
        source.saturation_status, (bool, np.bool_)
    ):
        raise UnsupportedSourceModelError(
            "saturation_status must be boolean or None."
        )
    if bool(source.saturation_status):
        raise UnsupportedSourceModelError(
            f"Source {brightness.source_identifier!r} is explicitly saturated; "
            "the unsaturated PRF model is unsupported."
        )
    if source.prf_model_applicability not in (
        "applicable",
        "inapplicable",
        "unknown",
    ):
        raise UnsupportedSourceModelError(
            "prf_model_applicability must be 'applicable', 'inapplicable', "
            "or 'unknown'."
        )
    _nonblank_text(
        source.prf_model_applicability_provenance,
        "prf_model_applicability_provenance",
        UnsupportedSourceModelError,
    )
    if source.prf_model_applicability == "inapplicable":
        raise UnsupportedSourceModelError(
            f"Source {brightness.source_identifier!r} is explicitly marked "
            "inapplicable to the PRF model."
        )
    aperture_flux = source.aperture_result.aperture_selected_source_flux
    if not math.isfinite(float(aperture_flux)):
        raise SceneFluxAccountingError(
            f"Source {brightness.source_identifier!r} has nonfinite aperture "
            "flux provenance."
        )
    result = source.aperture_result
    flux_values = (
        result.aperture_selected_source_flux,
        result.complete_input_prf_flux,
        result.on_detector_source_flux,
        result.placed_output_source_flux,
        result.placement_omitted_source_flux,
        result.outside_aperture_placed_source_flux,
        result.placed_flux_conservation_residual,
        result.complete_flux_conservation_residual,
        result.placement_complete_omitted_residual,
        result.placement_detector_residual,
    )
    if not all(math.isfinite(float(value)) for value in flux_values):
        raise SceneFluxAccountingError(
            f"Source {brightness.source_identifier!r} has nonfinite upstream "
            "flux-accounting provenance."
        )
    reconstructed_placed_residual = float(
        result.placed_output_source_flux
        - result.aperture_selected_source_flux
        - result.outside_aperture_placed_source_flux
    )
    reconstructed_complete_residual = float(
        result.complete_input_prf_flux
        - result.aperture_selected_source_flux
        - result.outside_aperture_placed_source_flux
        - result.placement_omitted_source_flux
    )
    residuals = (
        result.placed_flux_conservation_residual,
        result.complete_flux_conservation_residual,
        result.placement_complete_omitted_residual,
        result.placement_detector_residual,
        reconstructed_placed_residual,
        reconstructed_complete_residual,
    )
    if any(
        not math.isclose(
            float(residual),
            0.0,
            rel_tol=0.0,
            abs_tol=SCENE_ACCOUNTING_ABSOLUTE_TOLERANCE,
        )
        for residual in residuals
    ):
        raise SceneFluxAccountingError(
            f"Source {brightness.source_identifier!r} has inconsistent "
            "upstream flux-accounting identities."
        )
    return source


def _canonical_key(source: IntegratedSource) -> tuple[object, ...]:
    brightness = source.brightness
    return (
        brightness.source_identifier,
        brightness.tic_id is None,
        0 if brightness.tic_id is None else brightness.tic_id,
        brightness.gaia_source_id is None,
        "" if brightness.gaia_source_id is None else brightness.gaia_source_id,
    )


def _identity_tokens(source: IntegratedSource) -> tuple[tuple[str, object], ...]:
    brightness = source.brightness
    tokens: list[tuple[str, object]] = [
        ("source_identifier", brightness.source_identifier),
    ]
    if brightness.tic_id is not None:
        tokens.append(("tic_id", brightness.tic_id))
    if brightness.gaia_source_id is not None:
        tokens.append(("gaia_source_id", brightness.gaia_source_id))
    return tuple(tokens)


def _validate_unique_identities(
    target: IntegratedSource, neighbors: tuple[IntegratedSource, ...]
) -> None:
    seen: dict[tuple[str, object], str] = {}
    for source in (target, *neighbors):
        source_name = source.brightness.source_identifier
        for token in _identity_tokens(source):
            if token in seen:
                raise SourceIdentityError(
                    f"Duplicate source identity {token[0]}={token[1]!r} "
                    f"appears for {seen[token]!r} and {source_name!r}."
                )
            seen[token] = source_name


def _same_optional(
    expected: object, actual: object, name: str, source_identifier: str
) -> None:
    if expected is not None and actual is not None and expected != actual:
        raise SceneMetadataMismatchError(
            f"{name} differs for source {source_identifier!r}: "
            f"{actual!r} != {expected!r}."
        )


def _same_float_optional(
    expected: object, actual: object, name: str, source_identifier: str
) -> None:
    if expected is None or actual is None:
        return
    expected_float = _finite_real(
        expected, name, SceneMetadataMismatchError
    )
    actual_float = _finite_real(actual, name, SceneMetadataMismatchError)
    if expected_float != actual_float:
        raise SceneMetadataMismatchError(
            f"{name} differs for source {source_identifier!r}: "
            f"{actual_float!r} != {expected_float!r}."
        )


def _validate_aperture_context(
    reference: IntegratedSource,
    source: IntegratedSource,
    request: ContaminationEngineInput,
) -> None:
    reference_result = reference.aperture_result
    result = source.aperture_result
    reference_input = reference_result.integration_input
    integration_input = result.integration_input
    identifier = source.brightness.source_identifier

    exact_pairs = (
        ("camera", request.camera, integration_input.camera),
        ("CCD", request.ccd, integration_input.ccd),
        ("sector", request.sector, integration_input.sector),
        ("aperture_source", request.aperture_source, integration_input.aperture_source),
        (
            "aperture representation",
            reference_input.aperture_representation,
            integration_input.aperture_representation,
        ),
        ("aperture type", reference_input.aperture_type, integration_input.aperture_type),
        (
            "mask selection rule",
            reference_input.mask_selection_rule,
            integration_input.mask_selection_rule,
        ),
        (
            "aperture origin row",
            reference_input.aperture_origin_row,
            integration_input.aperture_origin_row,
        ),
        (
            "aperture origin column",
            reference_input.aperture_origin_column,
            integration_input.aperture_origin_column,
        ),
        ("aperture shape", reference_input.aperture_shape, integration_input.aperture_shape),
        (
            "PRF model start sector",
            reference_result.placement_provenance.placement_input.model_start_sector,
            result.placement_provenance.placement_input.model_start_sector,
        ),
        (
            "PRF version",
            reference_result.placement_provenance.placement_input.version,
            result.placement_provenance.placement_input.version,
        ),
        (
            "NSAMP",
            reference_result.placement_provenance.placement_input.nsamp,
            result.placement_provenance.placement_input.nsamp,
        ),
        (
            "PRF resolution",
            reference_result.placement_provenance.placement_input.prf_resolution,
            result.placement_provenance.placement_input.prf_resolution,
        ),
        (
            "coordinate convention",
            reference_result.placement_provenance.placement_input.coordinate_provenance,
            result.placement_provenance.placement_input.coordinate_provenance,
        ),
    )
    for name, expected, actual in exact_pairs:
        if expected != actual:
            raise SceneMetadataMismatchError(
                f"{name} differs for source {identifier!r}: "
                f"{actual!r} != {expected!r}."
            )

    if (
        reference_result.original_aperture_mask_dtype
        != result.original_aperture_mask_dtype
        or not np.array_equal(
            reference_result.original_aperture_mask,
            result.original_aperture_mask,
        )
    ):
        raise SceneMetadataMismatchError(
            f"Aperture mask values or dtype differ for source {identifier!r}."
        )

    optional_pairs = (
        (
            "aperture product identifier",
            request.aperture_product_identifier,
            integration_input.product_identifier,
        ),
        ("product type", request.product_type, integration_input.product_type),
        ("cadence type", request.cadence_type, integration_input.cadence_type),
        ("pipeline version", request.pipeline_version, integration_input.pipeline_version),
        ("data release", request.data_release, integration_input.data_release),
    )
    for name, expected, actual in optional_pairs:
        _same_optional(expected, actual, name, identifier)
        _same_optional(
            getattr(reference_input, {
                "aperture product identifier": "product_identifier",
                "product type": "product_type",
                "cadence type": "cadence_type",
                "pipeline version": "pipeline_version",
                "data release": "data_release",
            }[name]),
            actual,
            name,
            identifier,
        )
    _same_optional(
        reference_input.file_version,
        integration_input.file_version,
        "file version",
        identifier,
    )
    _same_float_optional(
        request.exposure_time_seconds,
        integration_input.exposure_time_seconds,
        "exposure time",
        identifier,
    )
    _same_float_optional(
        reference_input.exposure_time_seconds,
        integration_input.exposure_time_seconds,
        "exposure time",
        identifier,
    )


def _validate_request(
    request: ContaminationEngineInput,
) -> tuple[IntegratedSource, tuple[IntegratedSource, ...]]:
    if not isinstance(request, ContaminationEngineInput):
        raise TypeError(
            "request must be a ContaminationEngineInput; found "
            f"{type(request).__name__}."
        )
    if not isinstance(request.request_uncertainty_propagation, (bool, np.bool_)):
        raise ContaminationInputError(
            "request_uncertainty_propagation must be boolean."
        )
    if bool(request.request_uncertainty_propagation):
        raise UncertaintyPropagationNotImplementedError(
            "Uncertainty propagation is intentionally unimplemented."
        )

    target = _validate_integrated_source(request.target, "target")
    if not isinstance(request.neighbors, tuple):
        raise ContaminationInputError("neighbors must be an immutable tuple.")
    neighbors = tuple(
        _validate_integrated_source(source, "neighbor")
        for source in request.neighbors
    )

    camera = _positive_integer(request.camera, "camera", ContaminationInputError)
    ccd = _positive_integer(request.ccd, "CCD", ContaminationInputError)
    if camera > 4 or ccd > 4:
        raise ContaminationInputError(
            "camera and CCD must each be integers from 1 through 4."
        )
    _positive_integer(request.sector, "sector", ContaminationInputError)
    for name in (
        "aperture_source",
        "catalog_name",
        "catalog_version",
        "scene_selection_provenance",
        "scientific_method_version",
    ):
        _nonblank_text(
            getattr(request, name), name, ContaminationInputError
        )
    for name in (
        "aperture_product_identifier",
        "product_type",
        "cadence_type",
        "pipeline_version",
    ):
        _optional_nonblank_text(
            getattr(request, name), name, ContaminationInputError
        )
    _optional_positive_integer(
        request.data_release, "data_release", ContaminationInputError
    )
    if request.exposure_time_seconds is not None:
        exposure = _finite_real(
            request.exposure_time_seconds,
            "exposure_time_seconds",
            ContaminationInputError,
        )
        if exposure <= 0.0:
            raise ContaminationInputError(
                "exposure_time_seconds must be positive."
            )
    if request.brightness_reference_rule != BRIGHTNESS_REFERENCE_RULE:
        raise ContaminationInputError(
            "brightness_reference_rule must be exactly "
            f"{BRIGHTNESS_REFERENCE_RULE!r}."
        )
    if request.summation_rule != SUMMATION_RULE:
        raise ContaminationInputError(
            f"summation_rule must be exactly {SUMMATION_RULE!r}."
        )

    all_sources = (target, *neighbors)
    for source in all_sources:
        brightness = source.brightness
        if (
            brightness.catalog_name != request.catalog_name
            or brightness.catalog_version != request.catalog_version
        ):
            raise SceneMetadataMismatchError(
                f"Catalog context differs for source "
                f"{brightness.source_identifier!r}."
            )
        _validate_aperture_context(target, source, request)

    _validate_unique_identities(target, neighbors)
    return target, tuple(sorted(neighbors, key=_canonical_key))


def _relative_brightness(
    neighbor_magnitude: float, target_magnitude: float
) -> tuple[float, float]:
    delta = neighbor_magnitude - target_magnitude
    if not math.isfinite(delta):
        raise BrightnessScalingError(
            "Neighbor-minus-target TESS magnitude is nonfinite."
        )
    try:
        ratio = math.pow(10.0, -0.4 * delta)
    except OverflowError as error:
        raise BrightnessScalingError(
            "Neighbor-to-target brightness ratio overflowed."
        ) from error
    if not math.isfinite(ratio) or ratio == 0.0:
        raise BrightnessScalingError(
            "Neighbor-to-target brightness ratio is not a finite, positive, "
            "representable float."
        )
    return delta, ratio


def _output_clipped(result: ApertureIntegrationResult) -> bool:
    virtual = result.placement_provenance.full_virtual_support_bounds
    output = result.placement_provenance.output_bounds
    return not (
        output[0] <= virtual[0]
        and output[1] >= virtual[1]
        and output[2] <= virtual[2]
        and output[3] >= virtual[3]
    )


def _outside_unit_interval(value: float | None) -> bool:
    return value is not None and (value < 0.0 or value > 1.0)


def combine_stellar_aperture_contributions(
    request: ContaminationEngineInput,
) -> ContaminationEngineResult:
    """Combine one target and accepted neighbors using frozen Version 2 math.

    Neighbor scaling is exactly
    ``10**(-0.4 * (neighbor_tmag - target_tmag))``.  Raw upstream aperture
    fluxes are multiplied and summed without PRF normalization or clipping.
    Fractions whose exact denominator is zero are returned as ``None``.
    """

    target, neighbors = _validate_request(request)
    target_brightness = float(target.brightness.tess_magnitude)
    target_flux = float(
        target.aperture_result.aperture_selected_source_flux
    )

    contribution_values: list[
        tuple[IntegratedSource, float, float, float, float]
    ] = []
    for neighbor in neighbors:
        delta, ratio = _relative_brightness(
            float(neighbor.brightness.tess_magnitude),
            target_brightness,
        )
        raw_flux = float(
            neighbor.aperture_result.aperture_selected_source_flux
        )
        scaled_flux = ratio * raw_flux
        if not math.isfinite(scaled_flux):
            raise BrightnessScalingError(
                f"Scaled aperture contribution is nonfinite for "
                f"{neighbor.brightness.source_identifier!r}."
            )
        contribution_values.append(
            (neighbor, delta, ratio, raw_flux, scaled_flux)
        )

    summed_neighbor_flux = math.fsum(
        item[4] for item in contribution_values
    )
    total_flux = math.fsum((target_flux, summed_neighbor_flux))
    if not math.isfinite(summed_neighbor_flux) or not math.isfinite(total_flux):
        raise SceneFluxAccountingError(
            "Summed neighbor or total modeled stellar aperture flux is nonfinite."
        )

    if total_flux == 0.0:
        target_fraction = None
        neighbor_fraction = None
    else:
        target_fraction = target_flux / total_flux
        neighbor_fraction = summed_neighbor_flux / total_flux
    neighbor_to_target = (
        None if target_flux == 0.0 else summed_neighbor_flux / target_flux
    )

    neighbor_records = tuple(
        NeighborContribution(
            source_identifier=neighbor.brightness.source_identifier,
            tic_id=neighbor.brightness.tic_id,
            gaia_source_id=neighbor.brightness.gaia_source_id,
            catalog_source_identifier=(
                neighbor.brightness.catalog_source_identifier
            ),
            tess_magnitude=float(neighbor.brightness.tess_magnitude),
            tess_magnitude_uncertainty=(
                None
                if neighbor.brightness.tess_magnitude_uncertainty is None
                else float(neighbor.brightness.tess_magnitude_uncertainty)
            ),
            delta_tess_magnitude_neighbor_minus_target=delta,
            neighbor_to_target_brightness_ratio=ratio,
            raw_aperture_selected_prf_flux=raw_flux,
            scaled_neighbor_aperture_flux_in_target_reference_units=scaled_flux,
            modeled_fraction_of_stellar_aperture_flux=(
                None if total_flux == 0.0 else scaled_flux / total_flux
            ),
            aperture_result=neighbor.aperture_result,
            geometric_aperture_overlap=(
                not neighbor.aperture_result.no_source_aperture_overlap
            ),
            nonzero_scaled_aperture_contribution=scaled_flux != 0.0,
            detector_clipped=neighbor.aperture_result.detector_clipped,
            output_clipped=_output_clipped(neighbor.aperture_result),
            contains_negative_modeled_values=(
                neighbor.aperture_result.contains_negative_source_values
                or scaled_flux < 0.0
            ),
            no_source_aperture_overlap=(
                neighbor.aperture_result.no_source_aperture_overlap
            ),
            saturation_status=neighbor.saturation_status,
            prf_model_applicability=neighbor.prf_model_applicability,
            prf_model_applicability_provenance=(
                neighbor.prf_model_applicability_provenance
            ),
        )
        for neighbor, delta, ratio, raw_flux, scaled_flux
        in contribution_values
    )

    scene_residual = float(
        total_flux
        - target_flux
        - math.fsum(
            record.scaled_neighbor_aperture_flux_in_target_reference_units
            for record in neighbor_records
        )
    )
    if not math.isclose(
        scene_residual,
        0.0,
        rel_tol=0.0,
        abs_tol=SCENE_ACCOUNTING_ABSOLUTE_TOLERANCE,
    ):
        raise SceneFluxAccountingError(
            f"Scene flux identity failed; residual={scene_residual:.17g}."
        )
    fraction_residual = (
        None
        if total_flux == 0.0
        else float(target_fraction + neighbor_fraction - 1.0)
    )
    if fraction_residual is not None and not math.isclose(
        fraction_residual,
        0.0,
        rel_tol=0.0,
        abs_tol=SCENE_ACCOUNTING_ABSOLUTE_TOLERANCE,
    ):
        raise SceneFluxAccountingError(
            f"Stellar fraction identity failed; "
            f"residual={fraction_residual:.17g}."
        )

    all_sources = (target, *neighbors)
    contains_negative = (
        target_flux < 0.0
        or any(record.scaled_neighbor_aperture_flux_in_target_reference_units < 0.0
               for record in neighbor_records)
    )
    fractions_outside = (
        _outside_unit_interval(target_fraction)
        or _outside_unit_interval(neighbor_fraction)
        or any(
            _outside_unit_interval(
                record.modeled_fraction_of_stellar_aperture_flux
            )
            for record in neighbor_records
        )
    )

    canonical_input = replace(request, neighbors=neighbors)
    return ContaminationEngineResult(
        modeled_target_aperture_flux_in_target_reference_units=target_flux,
        modeled_summed_neighbor_aperture_flux_in_target_reference_units=(
            summed_neighbor_flux
        ),
        modeled_total_stellar_aperture_flux_in_target_reference_units=total_flux,
        modeled_target_fraction_of_stellar_aperture_flux=target_fraction,
        modeled_neighbor_fraction_of_stellar_aperture_flux=neighbor_fraction,
        modeled_neighbor_to_target_aperture_flux_ratio=neighbor_to_target,
        neighbor_contributions=neighbor_records,
        neighbor_count_supplied=len(neighbors),
        neighbor_count_with_geometric_aperture_overlap=sum(
            record.geometric_aperture_overlap for record in neighbor_records
        ),
        neighbor_count_with_nonzero_scaled_aperture_contribution=sum(
            record.nonzero_scaled_aperture_contribution
            for record in neighbor_records
        ),
        neighbor_count_detector_clipped=sum(
            record.detector_clipped for record in neighbor_records
        ),
        neighbor_count_output_clipped=sum(
            record.output_clipped for record in neighbor_records
        ),
        no_neighbors=len(neighbors) == 0,
        zero_neighbor_contribution=summed_neighbor_flux == 0.0,
        zero_target_aperture_flux=target_flux == 0.0,
        zero_total_stellar_aperture_flux=total_flux == 0.0,
        contains_negative_modeled_contributions=contains_negative,
        fractions_outside_unit_interval=fractions_outside,
        source_count_with_unknown_saturation_status=sum(
            source.saturation_status is None for source in all_sources
        ),
        source_count_with_unknown_prf_model_applicability=sum(
            source.prf_model_applicability == "unknown"
            for source in all_sources
        ),
        scene_flux_conservation_residual=scene_residual,
        fraction_sum_residual=fraction_residual,
        complete_input=canonical_input,
        target_aperture_provenance=target.aperture_result,
        complete_neighbor_aperture_provenance=tuple(
            neighbor.aperture_result for neighbor in neighbors
        ),
        canonical_source_order=tuple(
            source.brightness.source_identifier for source in all_sources
        ),
        scientific_method_description=SCIENTIFIC_METHOD_DESCRIPTION,
    )
