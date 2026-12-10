"""Tests for the frozen Version 2 stellar-contamination engine."""

from dataclasses import replace
import itertools
import math
from pathlib import Path
import pickle
import sys
import unittest

import numpy as np


PROJECT_FOLDER = Path(__file__).resolve().parents[1]
SRC_FOLDER = PROJECT_FOLDER / "src"
if str(SRC_FOLDER) not in sys.path:
    sys.path.insert(0, str(SRC_FOLDER))

from photometric_contamination.aperture_integration import (
    ApertureIntegrationInput,
    integrate_aperture,
)
from photometric_contamination.contamination_engine import (
    BRIGHTNESS_REFERENCE_RULE,
    SUMMATION_RULE,
    BrightnessMetadataError,
    BrightnessScalingError,
    ContaminationEngineInput,
    ContaminationInputError,
    IntegratedSource,
    SceneFluxAccountingError,
    SceneMetadataMismatchError,
    SourceBrightness,
    SourceIdentityError,
    SourceRoleError,
    UncertaintyPropagationNotImplementedError,
    UnsupportedSourceModelError,
    combine_stellar_aperture_contributions,
)
from photometric_contamination.placement import PlacementInput, place_prf


def make_aperture_result(
    source_identifier: str,
    role: str,
    aperture_flux: float,
    *,
    aperture_mask: np.ndarray | None = None,
    aperture_origin: tuple[int, int] = (94, 194),
    source_coordinate: tuple[float, float] = (100.25, 200.75),
    anchor: tuple[int, int] = (100, 200),
    output_origin: tuple[int, int] = (94, 194),
    output_shape: tuple[int, int] = (13, 13),
    destination_domain: str = "output",
    camera: int = 1,
    ccd: int = 2,
    sector: int = 82,
):
    """Build a complete upstream result with a manually controlled aperture sum."""

    array = np.zeros((13, 13), dtype=np.float64)
    array[6, 6] = aperture_flux
    array[0, 0] = 1.0 - aperture_flux
    fractional_row = source_coordinate[0] - anchor[0]
    fractional_column = source_coordinate[1] - anchor[1]
    placement_request = PlacementInput(
        prf_array=array,
        source_detector_row=source_coordinate[0],
        source_detector_column=source_coordinate[1],
        anchor_row=anchor[0],
        anchor_column=anchor[1],
        fractional_row=fractional_row,
        fractional_column=fractional_column,
        coordinate_tolerance=1e-12,
        phase_row_coordinate=8.0 - 9.0 * fractional_row,
        phase_column_coordinate=8.0 - 9.0 * fractional_column,
        phase_interpolation_weights=(0.25, 0.25, 0.25, 0.25),
        phase_contributing_indices=((5, 1), (5, 2), (6, 1), (6, 2)),
        phase_wrapped=False,
        detector_interpolation_weights=(0.25, 0.25, 0.25, 0.25),
        detector_contributing_coordinates=(
            (1.0, 45.0),
            (1.0, 557.0),
            (513.0, 45.0),
            (513.0, 557.0),
        ),
        detector_source_paths=tuple(
            Path(f"/models/grid-{index}.fits") for index in range(4)
        ),
        camera=camera,
        ccd=ccd,
        model_start_sector=4,
        version="UPDATED_2.0",
        nsamp=9,
        prf_resolution=2.35,
        coordinate_provenance="Frozen reversed 9x9 phase convention",
        output_origin_row=output_origin[0],
        output_origin_column=output_origin[1],
        output_shape=output_shape,
        destination_domain=destination_domain,
    )
    placement_result = place_prf(placement_request)
    if aperture_mask is None:
        aperture_mask = np.zeros((13, 13), dtype=bool)
        aperture_mask[6, 6] = True
    integration_request = ApertureIntegrationInput(
        placement_result=placement_result,
        placed_source_array=placement_result.output_array,
        placed_origin_row=output_origin[0],
        placed_origin_column=output_origin[1],
        placed_output_shape=output_shape,
        aperture_mask=aperture_mask,
        aperture_origin_row=aperture_origin[0],
        aperture_origin_column=aperture_origin[1],
        aperture_shape=aperture_mask.shape,
        aperture_representation="boolean",
        aperture_source="synthetic-regression-aperture",
        aperture_type="custom_binary",
        mask_selection_rule="True",
        source_identifier=source_identifier,
        source_role=role,
        camera=camera,
        ccd=ccd,
        sector=sector,
        product_type="SPOC TPF",
        cadence_type="120-second",
        exposure_time_seconds=120.0,
        tic_id=None,
        product_identifier="synthetic-product",
        file_version="test-file-v1",
        pipeline_version="spoc-test",
        data_release=99,
    )
    return integrate_aperture(integration_request)


def make_source(
    identifier: str,
    role: str,
    magnitude: float,
    aperture_flux: float,
    *,
    tic_id: int | None = None,
    gaia_id: str | None = None,
    aperture_result=None,
    saturation_status=None,
    applicability="applicable",
):
    if aperture_result is None:
        aperture_result = make_aperture_result(
            identifier, role, aperture_flux
        )
    brightness = SourceBrightness(
        source_identifier=identifier,
        source_role=role,
        tic_id=tic_id,
        gaia_source_id=gaia_id,
        catalog_name="TIC",
        catalog_version="v8.2",
        catalog_source_identifier=f"catalog-{identifier}",
        tess_magnitude=magnitude,
        tess_magnitude_uncertainty=0.01,
        magnitude_system="TESS",
        magnitude_field="Tmag",
        magnitude_provenance="synthetic test fixture",
        tess_magnitude_is_estimated=False,
    )
    return IntegratedSource(
        brightness=brightness,
        aperture_result=aperture_result,
        saturation_status=saturation_status,
        prf_model_applicability=applicability,
        prf_model_applicability_provenance="synthetic fixture",
    )


def make_request(target=None, neighbors=(), **changes):
    if target is None:
        target = make_source("target", "target", 10.0, 0.8, tic_id=100)
    base = ContaminationEngineInput(
        target=target,
        neighbors=tuple(neighbors),
        camera=1,
        ccd=2,
        sector=82,
        aperture_source="synthetic-regression-aperture",
        aperture_product_identifier="synthetic-product",
        product_type="SPOC TPF",
        cadence_type="120-second",
        exposure_time_seconds=120.0,
        pipeline_version="spoc-test",
        data_release=99,
        catalog_name="TIC",
        catalog_version="v8.2",
        scene_selection_provenance="fixed synthetic neighbor registry",
        brightness_reference_rule=BRIGHTNESS_REFERENCE_RULE,
        summation_rule=SUMMATION_RULE,
        scientific_method_version="v2-frozen-1",
    )
    return replace(base, **changes)


class ContaminationEngineTests(unittest.TestCase):
    def test_one_neighbor_manual_arithmetic(self):
        neighbor = make_source("n1", "neighbor", 12.5, 0.5, tic_id=101)
        result = combine_stellar_aperture_contributions(
            make_request(neighbors=(neighbor,))
        )

        self.assertAlmostEqual(
            result.modeled_target_aperture_flux_in_target_reference_units, 0.8
        )
        self.assertAlmostEqual(
            result.modeled_summed_neighbor_aperture_flux_in_target_reference_units,
            0.05,
        )
        self.assertAlmostEqual(
            result.modeled_total_stellar_aperture_flux_in_target_reference_units,
            0.85,
        )
        self.assertAlmostEqual(
            result.modeled_target_fraction_of_stellar_aperture_flux,
            0.8 / 0.85,
        )
        self.assertAlmostEqual(
            result.modeled_neighbor_fraction_of_stellar_aperture_flux,
            0.05 / 0.85,
        )
        contribution = result.neighbor_contributions[0]
        self.assertEqual(
            contribution.delta_tess_magnitude_neighbor_minus_target, 2.5
        )
        self.assertAlmostEqual(
            contribution.neighbor_to_target_brightness_ratio, 0.1
        )

    def test_multiple_neighbor_manual_regression_fixture(self):
        neighbors = (
            make_source("n1", "neighbor", 10.0, 0.08, tic_id=101),
            make_source("n2", "neighbor", 10.0, 0.04, tic_id=102),
            make_source("n3", "neighbor", 10.0, 0.01, tic_id=103),
        )
        target = make_source("target", "target", 10.0, 0.72, tic_id=100)
        result = combine_stellar_aperture_contributions(
            make_request(target=target, neighbors=neighbors)
        )
        expected = {
            "target": 0.72,
            "neighbors": 0.13,
            "total": 0.85,
            "target_fraction": 0.72 / 0.85,
            "neighbor_fraction": 0.13 / 0.85,
        }
        self.assertAlmostEqual(
            result.modeled_target_aperture_flux_in_target_reference_units,
            expected["target"],
        )
        self.assertAlmostEqual(
            result.modeled_summed_neighbor_aperture_flux_in_target_reference_units,
            expected["neighbors"],
        )
        self.assertAlmostEqual(
            result.modeled_total_stellar_aperture_flux_in_target_reference_units,
            expected["total"],
        )
        self.assertAlmostEqual(
            result.modeled_target_fraction_of_stellar_aperture_flux,
            expected["target_fraction"],
        )
        self.assertAlmostEqual(
            result.modeled_neighbor_fraction_of_stellar_aperture_flux,
            expected["neighbor_fraction"],
        )
        expected_individual_fractions = (
            0.08 / 0.85,
            0.04 / 0.85,
            0.01 / 0.85,
        )
        for contribution, expected_fraction in zip(
            result.neighbor_contributions,
            expected_individual_fractions,
        ):
            self.assertAlmostEqual(
                contribution.modeled_fraction_of_stellar_aperture_flux,
                expected_fraction,
            )

    def test_magnitude_scaling_nodes_and_reciprocal_symmetry(self):
        cases = (
            ("equal", 10.0, 1.0),
            ("faint-2.5", 12.5, 0.1),
            ("bright-2.5", 7.5, 10.0),
            ("faint-5", 15.0, 0.01),
            ("faint-1", 11.0, math.pow(10.0, -0.4)),
            ("bright-1", 9.0, math.pow(10.0, 0.4)),
        )
        ratios = {}
        for index, (identifier, magnitude, expected) in enumerate(cases, 1):
            with self.subTest(identifier=identifier):
                neighbor = make_source(
                    identifier, "neighbor", magnitude, 1.0, tic_id=100 + index
                )
                result = combine_stellar_aperture_contributions(
                    make_request(neighbors=(neighbor,))
                )
                ratio = result.neighbor_contributions[
                    0
                ].neighbor_to_target_brightness_ratio
                ratios[identifier] = ratio
                self.assertAlmostEqual(ratio, expected)
        self.assertAlmostEqual(ratios["faint-1"] * ratios["bright-1"], 1.0)
        self.assertAlmostEqual(
            ratios["faint-2.5"] * ratios["bright-2.5"], 1.0
        )

    def test_no_neighbors_and_zero_neighbor_contribution(self):
        no_neighbors = combine_stellar_aperture_contributions(make_request())
        self.assertTrue(no_neighbors.no_neighbors)
        self.assertTrue(no_neighbors.zero_neighbor_contribution)
        self.assertEqual(no_neighbors.neighbor_contributions, ())
        self.assertEqual(
            no_neighbors.modeled_target_fraction_of_stellar_aperture_flux, 1.0
        )
        self.assertEqual(
            no_neighbors.modeled_neighbor_fraction_of_stellar_aperture_flux, 0.0
        )

        zero = make_source("zero", "neighbor", 5.0, 0.0, tic_id=101)
        zero_result = combine_stellar_aperture_contributions(
            make_request(neighbors=(zero,))
        )
        self.assertFalse(zero_result.no_neighbors)
        self.assertTrue(zero_result.zero_neighbor_contribution)
        self.assertEqual(
            zero_result.neighbor_count_with_nonzero_scaled_aperture_contribution,
            0,
        )

    def test_dominant_neighbor_high_modeled_stellar_contamination(self):
        target = make_source("target", "target", 12.0, 0.8, tic_id=100)
        neighbor = make_source("n1", "neighbor", 9.5, 0.6, tic_id=101)
        result = combine_stellar_aperture_contributions(
            make_request(target=target, neighbors=(neighbor,))
        )
        self.assertAlmostEqual(
            result.modeled_summed_neighbor_aperture_flux_in_target_reference_units,
            6.0,
        )
        self.assertAlmostEqual(
            result.modeled_target_fraction_of_stellar_aperture_flux,
            0.8 / 6.8,
        )

    def test_permutation_determinism_and_canonical_order(self):
        neighbors = (
            make_source("zeta", "neighbor", 11.0, 0.1, tic_id=103),
            make_source("alpha", "neighbor", 12.0, 0.2, tic_id=101),
            make_source("mu", "neighbor", 9.0, 0.05, tic_id=102),
        )
        signatures = []
        for permutation in itertools.permutations(neighbors):
            result = combine_stellar_aperture_contributions(
                make_request(neighbors=permutation)
            )
            signatures.append(
                (
                    result.canonical_source_order,
                    tuple(
                        (
                            item.source_identifier,
                            item.scaled_neighbor_aperture_flux_in_target_reference_units,
                        )
                        for item in result.neighbor_contributions
                    ),
                    result.modeled_summed_neighbor_aperture_flux_in_target_reference_units,
                    result.modeled_total_stellar_aperture_flux_in_target_reference_units,
                    result.modeled_target_fraction_of_stellar_aperture_flux,
                )
            )
        self.assertTrue(all(signature == signatures[0] for signature in signatures))
        self.assertEqual(
            signatures[0][0], ("target", "alpha", "mu", "zeta")
        )
        first = combine_stellar_aperture_contributions(
            make_request(neighbors=neighbors)
        )
        second = combine_stellar_aperture_contributions(
            make_request(neighbors=tuple(reversed(neighbors)))
        )
        self.assertEqual(
            tuple(
                source.brightness.source_identifier
                for source in first.complete_input.neighbors
            ),
            ("alpha", "mu", "zeta"),
        )
        self.assertEqual(
            pickle.dumps(first, protocol=5),
            pickle.dumps(second, protocol=5),
        )

    def test_duplicate_identifiers_tic_gaia_and_target_repetition_raise(self):
        target = make_source(
            "target", "target", 10.0, 0.8, tic_id=100, gaia_id="gaia-t"
        )
        cases = (
            (
                make_source(
                    "target", "neighbor", 11.0, 0.1, tic_id=101,
                    aperture_result=make_aperture_result(
                        "target", "neighbor", 0.1
                    ),
                ),
                "source_identifier",
            ),
            (make_source("n1", "neighbor", 11.0, 0.1, tic_id=100), "tic_id"),
            (
                make_source(
                    "n2", "neighbor", 11.0, 0.1, tic_id=102,
                    gaia_id="gaia-t",
                ),
                "gaia_source_id",
            ),
        )
        for neighbor, token in cases:
            with self.subTest(token=token):
                with self.assertRaisesRegex(SourceIdentityError, token):
                    combine_stellar_aperture_contributions(
                        make_request(target=target, neighbors=(neighbor,))
                    )

        first = make_source("a", "neighbor", 11.0, 0.1, tic_id=201)
        second = make_source("b", "neighbor", 12.0, 0.2, tic_id=201)
        with self.assertRaises(SourceIdentityError):
            combine_stellar_aperture_contributions(
                make_request(neighbors=(first, second))
            )
        gaia_first = make_source(
            "gaia-a", "neighbor", 11.0, 0.1, tic_id=301,
            gaia_id="shared-gaia",
        )
        gaia_second = make_source(
            "gaia-b", "neighbor", 12.0, 0.2, tic_id=302,
            gaia_id="shared-gaia",
        )
        with self.assertRaisesRegex(SourceIdentityError, "gaia_source_id"):
            combine_stellar_aperture_contributions(
                make_request(neighbors=(gaia_first, gaia_second))
            )

    def test_wrong_source_roles_and_identity_provenance_raise(self):
        wrong_target = replace(
            make_source("target", "target", 10.0, 0.8),
            brightness=replace(
                make_source("target", "target", 10.0, 0.8).brightness,
                source_role="neighbor",
            ),
        )
        with self.assertRaises(SourceRoleError):
            combine_stellar_aperture_contributions(
                make_request(target=wrong_target)
            )
        wrong_neighbor = make_source("n1", "target", 11.0, 0.1)
        with self.assertRaises(SourceRoleError):
            combine_stellar_aperture_contributions(
                make_request(neighbors=(wrong_neighbor,))
            )
        source = make_source("n1", "neighbor", 11.0, 0.1)
        mismatched = replace(
            source,
            brightness=replace(source.brightness, source_identifier="other"),
        )
        with self.assertRaises(SourceIdentityError):
            combine_stellar_aperture_contributions(
                make_request(neighbors=(mismatched,))
            )
        tic_aperture_input = replace(
            source.aperture_result.integration_input, tic_id=999
        )
        tic_source = replace(
            source,
            brightness=replace(source.brightness, tic_id=101),
            aperture_result=replace(
                source.aperture_result,
                integration_input=tic_aperture_input,
            ),
        )
        with self.assertRaisesRegex(SourceIdentityError, "TIC"):
            combine_stellar_aperture_contributions(
                make_request(neighbors=(tic_source,))
            )

    def test_brightness_metadata_validation(self):
        source = make_source("n1", "neighbor", 11.0, 0.1, tic_id=101)
        invalid_brightness = (
            {"tess_magnitude": np.nan},
            {"tess_magnitude": np.inf},
            {"magnitude_system": "Gaia G"},
            {"catalog_name": ""},
            {"catalog_version": ""},
            {"catalog_source_identifier": ""},
            {"magnitude_field": ""},
            {"magnitude_provenance": ""},
            {"tess_magnitude_uncertainty": -0.1},
            {"tess_magnitude_uncertainty": np.nan},
            {"tess_magnitude_is_estimated": 1},
            {"tic_id": 0},
            {"gaia_source_id": ""},
        )
        for changes in invalid_brightness:
            with self.subTest(changes=changes):
                altered = replace(
                    source,
                    brightness=replace(source.brightness, **changes),
                )
                with self.assertRaises(
                    (BrightnessMetadataError, SourceIdentityError)
                ):
                    combine_stellar_aperture_contributions(
                        make_request(neighbors=(altered,))
                    )

    def test_unrepresentable_magnitude_scale_raises(self):
        for magnitude in (-1000.0, 1000.0):
            with self.subTest(magnitude=magnitude):
                source = make_source(
                    "n1", "neighbor", magnitude, 0.1, tic_id=101
                )
                with self.assertRaises(BrightnessScalingError):
                    combine_stellar_aperture_contributions(
                        make_request(neighbors=(source,))
                    )

    def test_metadata_validation_for_request(self):
        base = make_request()
        cases = (
            {"camera": 0},
            {"camera": 5},
            {"ccd": 0},
            {"sector": 0},
            {"aperture_source": ""},
            {"catalog_name": ""},
            {"catalog_version": ""},
            {"scene_selection_provenance": ""},
            {"scientific_method_version": ""},
            {"exposure_time_seconds": 0},
            {"data_release": 0},
            {"brightness_reference_rule": "absolute_zero_point"},
            {"summation_rule": "sum"},
            {"neighbors": []},
        )
        for changes in cases:
            with self.subTest(changes=changes):
                with self.assertRaises(ContaminationInputError):
                    combine_stellar_aperture_contributions(
                        replace(base, **changes)
                    )
        with self.assertRaises(TypeError):
            combine_stellar_aperture_contributions("not-a-request")

    def test_cross_source_detector_and_product_metadata_mismatch(self):
        base_neighbor = make_source("n1", "neighbor", 11.0, 0.1, tic_id=101)
        result = base_neighbor.aperture_result
        integration_input = result.integration_input
        mismatches = (
            {"camera": 2},
            {"ccd": 3},
            {"sector": 83},
            {"aperture_source": "other"},
            {"product_identifier": "other"},
            {"product_type": "other"},
            {"cadence_type": "20-second"},
            {"exposure_time_seconds": 20.0},
            {"pipeline_version": "other"},
            {"file_version": "other"},
            {"data_release": 100},
        )
        for changes in mismatches:
            with self.subTest(changes=changes):
                altered_input = replace(integration_input, **changes)
                altered_result = replace(result, integration_input=altered_input)
                altered_source = replace(
                    base_neighbor, aperture_result=altered_result
                )
                with self.assertRaises(SceneMetadataMismatchError):
                    combine_stellar_aperture_contributions(
                        make_request(neighbors=(altered_source,))
                    )

    def test_cross_source_aperture_and_prf_metadata_mismatch(self):
        source = make_source("n1", "neighbor", 11.0, 0.1, tic_id=101)
        result = source.aperture_result
        placement = result.placement_provenance
        placement_input = placement.placement_input
        altered_masks = (
            replace(
                result,
                original_aperture_mask=np.ones((13, 13), dtype=bool),
            ),
            replace(result, original_aperture_mask_dtype="int16"),
        )
        for altered_result in altered_masks:
            with self.subTest(mask=True):
                with self.assertRaises(SceneMetadataMismatchError):
                    combine_stellar_aperture_contributions(
                        make_request(
                            neighbors=(
                                replace(source, aperture_result=altered_result),
                            )
                        )
                    )
        for field, value in (
            ("model_start_sector", 1),
            ("version", "other"),
            ("nsamp", 8),
            ("prf_resolution", 3.0),
            ("coordinate_provenance", "other"),
        ):
            with self.subTest(field=field):
                altered_placement = replace(
                    placement,
                    placement_input=replace(placement_input, **{field: value}),
                )
                altered_result = replace(
                    result, placement_provenance=altered_placement
                )
                with self.assertRaises(SceneMetadataMismatchError):
                    combine_stellar_aperture_contributions(
                        make_request(
                            neighbors=(
                                replace(source, aperture_result=altered_result),
                            )
                        )
                    )

    def test_catalog_context_mismatch_raises(self):
        source = make_source("n1", "neighbor", 11.0, 0.1)
        for changes in (
            {"catalog_name": "Gaia"},
            {"catalog_version": "DR3"},
        ):
            with self.subTest(changes=changes):
                altered = replace(
                    source,
                    brightness=replace(source.brightness, **changes),
                )
                with self.assertRaises(SceneMetadataMismatchError):
                    combine_stellar_aperture_contributions(
                        make_request(neighbors=(altered,))
                    )

    def test_detector_and_output_clipping_are_preserved_without_normalization(self):
        clipped_result = make_aperture_result(
            "clipped",
            "neighbor",
            0.2,
            output_origin=(100, 200),
            output_shape=(7, 7),
        )
        clipped = make_source(
            "clipped",
            "neighbor",
            10.0,
            0.2,
            tic_id=101,
            aperture_result=clipped_result,
        )
        result = combine_stellar_aperture_contributions(
            make_request(neighbors=(clipped,))
        )
        record = result.neighbor_contributions[0]
        self.assertTrue(record.output_clipped)
        self.assertFalse(record.detector_clipped)
        self.assertEqual(
            record.scaled_neighbor_aperture_flux_in_target_reference_units,
            0.2,
        )
        self.assertEqual(result.neighbor_count_output_clipped, 1)

        edge_aperture = np.zeros((13, 13), dtype=bool)
        edge_aperture[6, 6] = True
        target_edge_result = make_aperture_result(
            "target",
            "target",
            0.8,
            aperture_mask=edge_aperture,
            aperture_origin=(-5, 39),
            source_coordinate=(1.25, 45.75),
            anchor=(1, 45),
            output_origin=(-5, 39),
            destination_domain="light_sensitive_detector_and_output",
        )
        neighbor_edge_result = make_aperture_result(
            "edge",
            "neighbor",
            0.1,
            aperture_mask=edge_aperture,
            aperture_origin=(-5, 39),
            source_coordinate=(1.25, 45.75),
            anchor=(1, 45),
            output_origin=(-5, 39),
            destination_domain="light_sensitive_detector_and_output",
        )
        target_edge = make_source(
            "target", "target", 10.0, 0.8, tic_id=100,
            aperture_result=target_edge_result,
        )
        neighbor_edge = make_source(
            "edge", "neighbor", 10.0, 0.1, tic_id=102,
            aperture_result=neighbor_edge_result,
        )
        edge_result = combine_stellar_aperture_contributions(
            make_request(target=target_edge, neighbors=(neighbor_edge,))
        )
        self.assertTrue(edge_result.neighbor_contributions[0].detector_clipped)
        self.assertEqual(edge_result.neighbor_count_detector_clipped, 1)
        self.assertEqual(
            edge_result.modeled_summed_neighbor_aperture_flux_in_target_reference_units,
            0.1,
        )

    def test_all_detector_edges_and_corners_preserve_clipping_diagnostics(self):
        locations = {
            "lower-edge": (1, 200),
            "upper-edge": (2048, 200),
            "left-edge": (100, 45),
            "right-edge": (100, 2092),
            "lower-left": (1, 45),
            "lower-right": (1, 2092),
            "upper-left": (2048, 45),
            "upper-right": (2048, 2092),
        }
        aperture_mask = np.zeros((13, 13), dtype=bool)
        aperture_mask[6, 6] = True
        for index, (name, anchor) in enumerate(locations.items(), 1):
            with self.subTest(name=name):
                source_coordinate = (anchor[0] + 0.25, anchor[1] + 0.25)
                output_origin = (anchor[0] - 6, anchor[1] - 6)
                target_result = make_aperture_result(
                    "target",
                    "target",
                    0.8,
                    aperture_mask=aperture_mask,
                    aperture_origin=output_origin,
                    source_coordinate=source_coordinate,
                    anchor=anchor,
                    output_origin=output_origin,
                    destination_domain="light_sensitive_detector_and_output",
                )
                neighbor_result = make_aperture_result(
                    f"edge-{index}",
                    "neighbor",
                    0.1,
                    aperture_mask=aperture_mask,
                    aperture_origin=output_origin,
                    source_coordinate=source_coordinate,
                    anchor=anchor,
                    output_origin=output_origin,
                    destination_domain="light_sensitive_detector_and_output",
                )
                target = make_source(
                    "target",
                    "target",
                    10.0,
                    0.8,
                    tic_id=100,
                    aperture_result=target_result,
                )
                neighbor = make_source(
                    f"edge-{index}",
                    "neighbor",
                    10.0,
                    0.1,
                    tic_id=100 + index,
                    aperture_result=neighbor_result,
                )
                result = combine_stellar_aperture_contributions(
                    make_request(target=target, neighbors=(neighbor,))
                )
                self.assertTrue(
                    result.neighbor_contributions[0].detector_clipped
                )
                self.assertEqual(result.neighbor_count_detector_clipped, 1)
                self.assertEqual(
                    result.modeled_summed_neighbor_aperture_flux_in_target_reference_units,
                    0.1,
                )

    def test_geometric_no_overlap_neighbor_is_retained(self):
        far_result = make_aperture_result(
            "far",
            "neighbor",
            0.0,
            source_coordinate=(300.25, 300.75),
            anchor=(300, 300),
            output_origin=(294, 294),
        )
        far = make_source(
            "far", "neighbor", 5.0, 0.0, tic_id=101,
            aperture_result=far_result,
        )
        result = combine_stellar_aperture_contributions(
            make_request(neighbors=(far,))
        )
        self.assertEqual(len(result.neighbor_contributions), 1)
        self.assertFalse(
            result.neighbor_contributions[0].geometric_aperture_overlap
        )
        self.assertEqual(result.neighbor_count_with_geometric_aperture_overlap, 0)
        self.assertTrue(result.zero_neighbor_contribution)

    def test_zero_target_and_zero_total_denominator_behavior(self):
        zero_target = make_source("target", "target", 10.0, 0.0, tic_id=100)
        positive_neighbor = make_source(
            "n1", "neighbor", 10.0, 0.2, tic_id=101
        )
        result = combine_stellar_aperture_contributions(
            make_request(target=zero_target, neighbors=(positive_neighbor,))
        )
        self.assertTrue(result.zero_target_aperture_flux)
        self.assertEqual(
            result.modeled_target_fraction_of_stellar_aperture_flux, 0.0
        )
        self.assertEqual(
            result.modeled_neighbor_fraction_of_stellar_aperture_flux, 1.0
        )
        self.assertIsNone(
            result.modeled_neighbor_to_target_aperture_flux_ratio
        )

        target = make_source("target", "target", 10.0, 0.1, tic_id=100)
        negative = make_source("n1", "neighbor", 10.0, -0.1, tic_id=101)
        zero_total = combine_stellar_aperture_contributions(
            make_request(target=target, neighbors=(negative,))
        )
        self.assertTrue(zero_total.zero_total_stellar_aperture_flux)
        self.assertIsNone(
            zero_total.modeled_target_fraction_of_stellar_aperture_flux
        )
        self.assertIsNone(
            zero_total.modeled_neighbor_fraction_of_stellar_aperture_flux
        )
        self.assertIsNone(zero_total.fraction_sum_residual)

    def test_negative_values_are_not_clipped_or_clamped(self):
        neighbor = make_source("n1", "neighbor", 10.0, -0.01, tic_id=101)
        result = combine_stellar_aperture_contributions(
            make_request(neighbors=(neighbor,))
        )
        self.assertEqual(
            result.modeled_summed_neighbor_aperture_flux_in_target_reference_units,
            -0.01,
        )
        self.assertGreater(
            result.modeled_target_fraction_of_stellar_aperture_flux, 1.0
        )
        self.assertLess(
            result.modeled_neighbor_fraction_of_stellar_aperture_flux, 0.0
        )
        self.assertTrue(result.contains_negative_modeled_contributions)
        self.assertTrue(result.fractions_outside_unit_interval)

    def test_negative_target_and_negative_total_are_preserved(self):
        negative_target = make_source(
            "target", "target", 10.0, -0.1, tic_id=100
        )
        positive_neighbor = make_source(
            "n1", "neighbor", 10.0, 0.2, tic_id=101
        )
        target_result = combine_stellar_aperture_contributions(
            make_request(
                target=negative_target, neighbors=(positive_neighbor,)
            )
        )
        self.assertEqual(
            target_result.modeled_target_aperture_flux_in_target_reference_units,
            -0.1,
        )
        self.assertAlmostEqual(
            target_result.modeled_total_stellar_aperture_flux_in_target_reference_units,
            0.1,
        )
        self.assertAlmostEqual(
            target_result.modeled_target_fraction_of_stellar_aperture_flux,
            -1.0,
        )
        self.assertAlmostEqual(
            target_result.modeled_neighbor_fraction_of_stellar_aperture_flux,
            2.0,
        )
        self.assertTrue(target_result.contains_negative_modeled_contributions)
        self.assertTrue(target_result.fractions_outside_unit_interval)

        positive_target = make_source(
            "target", "target", 10.0, 0.1, tic_id=100
        )
        negative_neighbor = make_source(
            "n1", "neighbor", 10.0, -0.2, tic_id=101
        )
        total_result = combine_stellar_aperture_contributions(
            make_request(
                target=positive_target, neighbors=(negative_neighbor,)
            )
        )
        self.assertAlmostEqual(
            total_result.modeled_total_stellar_aperture_flux_in_target_reference_units,
            -0.1,
        )
        self.assertAlmostEqual(
            total_result.modeled_target_fraction_of_stellar_aperture_flux,
            -1.0,
        )
        self.assertAlmostEqual(
            total_result.modeled_neighbor_fraction_of_stellar_aperture_flux,
            2.0,
        )
        self.assertTrue(total_result.contains_negative_modeled_contributions)
        self.assertTrue(total_result.fractions_outside_unit_interval)

    def test_saturation_applicability_and_unknown_diagnostics(self):
        saturated = make_source(
            "n1", "neighbor", 10.0, 0.1, saturation_status=True
        )
        with self.assertRaises(UnsupportedSourceModelError):
            combine_stellar_aperture_contributions(
                make_request(neighbors=(saturated,))
            )
        inapplicable = make_source(
            "n2", "neighbor", 10.0, 0.1, applicability="inapplicable"
        )
        with self.assertRaises(UnsupportedSourceModelError):
            combine_stellar_aperture_contributions(
                make_request(neighbors=(inapplicable,))
            )
        unknown = make_source(
            "n3", "neighbor", 10.0, 0.1, applicability="unknown"
        )
        result = combine_stellar_aperture_contributions(
            make_request(neighbors=(unknown,))
        )
        self.assertEqual(result.source_count_with_unknown_saturation_status, 2)
        self.assertEqual(
            result.source_count_with_unknown_prf_model_applicability, 1
        )

    def test_uncertainty_is_retained_but_propagation_request_raises(self):
        neighbor = make_source("n1", "neighbor", 11.0, 0.1)
        result = combine_stellar_aperture_contributions(
            make_request(neighbors=(neighbor,))
        )
        self.assertEqual(
            result.neighbor_contributions[0].tess_magnitude_uncertainty, 0.01
        )
        with self.assertRaises(UncertaintyPropagationNotImplementedError):
            combine_stellar_aperture_contributions(
                make_request(
                    neighbors=(neighbor,),
                    request_uncertainty_propagation=True,
                )
            )

    def test_upstream_flux_accounting_tampering_raises(self):
        source = make_source("n1", "neighbor", 11.0, 0.1)
        broken_result = replace(
            source.aperture_result,
            outside_aperture_placed_source_flux=0.5,
        )
        with self.assertRaises(SceneFluxAccountingError):
            combine_stellar_aperture_contributions(
                make_request(
                    neighbors=(
                        replace(source, aperture_result=broken_result),
                    )
                )
            )

    def test_complete_provenance_and_conservation_identities(self):
        neighbors = (
            make_source("b", "neighbor", 11.0, 0.2, tic_id=102),
            make_source("a", "neighbor", 12.0, 0.1, tic_id=101),
        )
        engine_input = make_request(neighbors=neighbors)
        result = combine_stellar_aperture_contributions(engine_input)
        self.assertEqual(
            tuple(
                source.brightness.source_identifier
                for source in result.complete_input.neighbors
            ),
            ("a", "b"),
        )
        self.assertEqual(
            replace(result.complete_input, neighbors=engine_input.neighbors),
            engine_input,
        )
        self.assertIs(
            result.target_aperture_provenance,
            engine_input.target.aperture_result,
        )
        self.assertEqual(
            result.complete_neighbor_aperture_provenance,
            (
                neighbors[1].aperture_result,
                neighbors[0].aperture_result,
            ),
        )
        self.assertEqual(result.canonical_source_order, ("target", "a", "b"))
        self.assertAlmostEqual(result.scene_flux_conservation_residual, 0.0)
        self.assertAlmostEqual(result.fraction_sum_residual, 0.0)
        self.assertAlmostEqual(
            result.modeled_target_fraction_of_stellar_aperture_flux
            + result.modeled_neighbor_fraction_of_stellar_aperture_flux,
            1.0,
        )


if __name__ == "__main__":
    unittest.main()
