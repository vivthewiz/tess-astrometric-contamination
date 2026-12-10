"""Tests for frozen Version 2 binary aperture integration."""

from dataclasses import replace
from pathlib import Path
import sys
import unittest

import numpy as np


PROJECT_FOLDER = Path(__file__).resolve().parents[1]
SRC_FOLDER = PROJECT_FOLDER / "src"
if str(SRC_FOLDER) not in sys.path:
    sys.path.insert(0, str(SRC_FOLDER))

from photometric_contamination.aperture_integration import (
    ApertureArrayError,
    ApertureCoordinateError,
    ApertureIntegrationInput,
    ApertureMetadataError,
    FluxAccountingError,
    IncompletePlacedSupportError,
    SelectedPixelNotCollectedError,
    SelectedPixelOutsideDetectorError,
    UnsupportedApertureRepresentationError,
    integrate_aperture,
)
from photometric_contamination.placement import PlacementInput, place_prf


def prf() -> np.ndarray:
    array = np.zeros((13, 13), dtype=np.float64)
    array[0, 0] = 0.02
    array[2, 3] = 0.1
    array[6, 6] = 0.6
    array[8, 4] = 0.08
    array[9, 8] = 0.1
    array[12, 12] = 0.1
    return array


def placement(
    array=None, *, origin=(94, 194), shape=(13, 13),
    source=(100.25, 200.75), anchor=(100, 200),
    destination_domain="output",
):
    fractions = (source[0] - anchor[0], source[1] - anchor[1])
    request = PlacementInput(
        prf_array=prf() if array is None else array,
        source_detector_row=source[0], source_detector_column=source[1],
        anchor_row=anchor[0], anchor_column=anchor[1],
        fractional_row=fractions[0], fractional_column=fractions[1],
        coordinate_tolerance=1e-12,
        phase_row_coordinate=8 - 9 * fractions[0],
        phase_column_coordinate=8 - 9 * fractions[1],
        phase_interpolation_weights=(0.25, 0.25, 0.25, 0.25),
        phase_contributing_indices=((5, 1), (5, 2), (6, 1), (6, 2)),
        phase_wrapped=False,
        detector_interpolation_weights=(0.25, 0.25, 0.25, 0.25),
        detector_contributing_coordinates=((1., 45.), (1., 557.), (513., 45.), (513., 557.)),
        detector_source_paths=tuple(Path(f"/model/{i}.fits") for i in range(4)),
        camera=1, ccd=2, model_start_sector=4, version="2",
        nsamp=9, prf_resolution=2.35, coordinate_provenance="test",
        output_origin_row=origin[0], output_origin_column=origin[1],
        output_shape=shape, destination_domain=destination_domain,
    )
    return place_prf(request)


def request(mask, *, result=None, aperture_origin=(94, 194),
            representation="boolean", aperture_type="custom_binary",
            rule="True", **changes):
    result = placement() if result is None else result
    base = ApertureIntegrationInput(
        placement_result=result,
        placed_source_array=result.output_array,
        placed_origin_row=result.placement_input.output_origin_row,
        placed_origin_column=result.placement_input.output_origin_column,
        placed_output_shape=result.output_array.shape,
        aperture_mask=mask,
        aperture_origin_row=aperture_origin[0],
        aperture_origin_column=aperture_origin[1],
        aperture_shape=mask.shape,
        aperture_representation=representation,
        aperture_source="test-mask",
        aperture_type=aperture_type,
        mask_selection_rule=rule,
        source_identifier="test-source",
        source_role="target", camera=1, ccd=2, sector=82,
    )
    return replace(base, **changes)


class ApertureIntegrationTests(unittest.TestCase):
    def test_full_boolean_aperture_conserves_flux(self):
        result = integrate_aperture(request(np.ones((13, 13), dtype=bool)))
        self.assertAlmostEqual(result.aperture_selected_source_flux, 1.0)
        self.assertAlmostEqual(result.outside_aperture_placed_source_flux, 0.0)
        self.assertAlmostEqual(result.capture_fraction_of_complete_prf, 1.0)
        self.assertAlmostEqual(result.capture_fraction_of_on_detector_flux, 1.0)
        self.assertEqual(result.capture_fraction_of_placed_output_flux, 1.0)
        self.assertEqual(result.placed_flux_conservation_residual, 0.0)
        self.assertEqual(result.complete_flux_conservation_residual, 0.0)

    def test_central_and_asymmetric_manual_sums(self):
        center = np.zeros((13, 13), dtype=bool)
        center[6, 6] = True
        self.assertEqual(integrate_aperture(request(center)).aperture_selected_source_flux, 0.6)
        asymmetric = np.zeros((13, 13), dtype=bool)
        asymmetric[0, 0] = asymmetric[2, 3] = asymmetric[8, 4] = True
        self.assertEqual(
            integrate_aperture(request(asymmetric)).aperture_selected_source_flux,
            0.2,
        )

    def test_origins_align_same_and_different_shapes(self):
        mask = np.ones((2, 2), dtype=bool)
        result = integrate_aperture(request(mask, aperture_origin=(100, 200)))
        self.assertEqual(result.aperture_selected_source_flux, 0.6)
        shifted = np.ones((13, 13), dtype=bool)
        shifted_result = integrate_aperture(
            request(shifted, aperture_origin=(100, 200))
        )
        self.assertAlmostEqual(shifted_result.aperture_selected_source_flux, 0.8)
        self.assertEqual(shifted_result.array_overlap_bounds, (100, 106, 200, 206))

    def test_centroid_outside_aperture_and_overlapping_wing(self):
        mask = np.zeros((13, 13), dtype=bool)
        mask[2, 3] = True
        result = integrate_aperture(request(mask))
        self.assertEqual(result.aperture_selected_source_flux, 0.1)
        self.assertNotIn((100, 200), result.selected_detector_pixel_coordinates)

    def test_empty_and_no_support_overlap_are_valid_zero_results(self):
        empty = integrate_aperture(request(np.zeros((3, 3), dtype=bool)))
        self.assertTrue(empty.empty_aperture)
        self.assertEqual(empty.aperture_selected_source_flux, 0.0)
        far = integrate_aperture(
            request(np.ones((2, 2), dtype=bool), aperture_origin=(300, 300))
        )
        self.assertTrue(far.array_overlap_empty)
        self.assertTrue(far.no_source_aperture_overlap)
        self.assertEqual(far.aperture_selected_source_flux, 0.0)

    def test_selected_outside_support_is_zero_but_omitted_support_raises(self):
        cropped = placement(origin=(100, 200), shape=(7, 7))
        outside = np.zeros((8, 8), dtype=bool)
        outside[7, 7] = True  # detector (107,207), outside 13x13 support
        zero = integrate_aperture(
            request(outside, result=cropped, aperture_origin=(100, 200))
        )
        self.assertEqual(zero.aperture_selected_source_flux, 0.0)
        self.assertEqual(zero.selected_aperture_pixel_count_outside_prf_support, 1)
        omitted = outside.copy()
        omitted[:] = False
        omitted[0, 0] = True  # inside placed
        omitted_request = request(
            np.array([[True]], dtype=bool), result=cropped,
            aperture_origin=(94, 194),
        )
        with self.assertRaises(IncompletePlacedSupportError):
            integrate_aperture(omitted_request)

    def test_detector_edges_and_outside_detector(self):
        edge = placement(
            origin=(-5, 39), shape=(13, 13), source=(1.2, 45.3),
            anchor=(1, 45), destination_domain="light_sensitive_detector_and_output",
        )
        valid = np.zeros((13, 13), dtype=bool)
        valid[6:, 6:] = True
        result = integrate_aperture(request(valid, result=edge, aperture_origin=(-5, 39)))
        self.assertTrue(result.detector_clipped)
        self.assertLess(result.aperture_selected_source_flux, result.complete_input_prf_flux)
        invalid = np.zeros((13, 13), dtype=bool)
        invalid[0, 0] = True
        with self.assertRaises(SelectedPixelOutsideDetectorError):
            integrate_aperture(request(invalid, result=edge, aperture_origin=(-5, 39)))

        upper = placement(
            origin=(2041, 2085), shape=(13, 13), source=(2047.8, 2091.7),
            anchor=(2047, 2091), destination_domain="light_sensitive_detector_and_output",
        )
        upper_mask = np.zeros((13, 13), dtype=bool)
        upper_mask[:8, :8] = True
        self.assertTrue(integrate_aperture(
            request(upper_mask, result=upper, aperture_origin=(2041, 2085))
        ).detector_clipped)

    def test_negative_values_and_zero_denominators_are_preserved(self):
        array = np.zeros((13, 13), dtype=float)
        array[0, 0], array[6, 6], array[12, 12] = -0.2, 0.1, 0.1
        placed = placement(array=array)
        mask = np.zeros((13, 13), dtype=bool)
        mask[0, 0] = mask[6, 6] = True
        result = integrate_aperture(request(mask, result=placed))
        self.assertEqual(result.aperture_selected_source_flux, -0.1)
        self.assertIsNone(result.capture_fraction_of_complete_prf)
        self.assertEqual(result.complete_negative_value_count, 1)
        self.assertEqual(result.selected_negative_value_count, 1)
        self.assertEqual(result.minimum_selected_source_value, -0.2)

    def test_invalid_boolean_and_unsupported_masks(self):
        cases = (
            np.zeros((2, 2), dtype=float),
            np.array([[0.0, 0.5]]),
            np.zeros((2, 2), dtype=complex),
            np.zeros((2, 2), dtype=object),
            np.zeros((2, 2, 2), dtype=bool),
        )
        for mask in cases:
            with self.subTest(dtype=mask.dtype, shape=mask.shape):
                with self.assertRaises((
                    UnsupportedApertureRepresentationError,
                    ApertureArrayError,
                    ApertureCoordinateError,
                )):
                    integrate_aperture(request(mask))
        with self.assertRaises(ApertureArrayError):
            integrate_aperture(request(np.array([[-1, 3]], dtype=int),
                                       representation="spoc_tpf_bitmask",
                                       aperture_type="spoc_optimal",
                                       rule="(mask & 2) != 0"))

    def test_spoc_bits_decode_exactly_and_preserve_provenance(self):
        values = np.array([[0, 1, 3, 4, 8, 11, 16, 19, 32, 35, 255]], dtype=np.int16)
        result = integrate_aperture(request(
            values, representation="spoc_tpf_bitmask",
            aperture_type="spoc_optimal", rule="(mask & 2) != 0",
            npixsap=5, npixmiss=0,
        ))
        np.testing.assert_array_equal(
            result.decoded_selected_mask,
            np.array([[False, False, True, False, False, True, False, True, False, True, True]]),
        )
        self.assertEqual(result.mask_bit_values_present, tuple(int(v) for v in values[0]))
        self.assertIs(result.original_aperture_mask, values)
        self.assertTrue(result.npixsap_matches_decoded_count)
        self.assertTrue(result.npixmiss_matches_decoded_count)

    def test_spoc_uncollected_values_raise(self):
        for value in (2, 10, 18, 34):
            with self.subTest(value=value):
                mask = np.array([[value]], dtype=np.int16)
                with self.assertRaises(SelectedPixelNotCollectedError):
                    integrate_aperture(request(
                        mask, representation="spoc_tpf_bitmask",
                        aperture_type="spoc_optimal", rule="(mask & 2) != 0",
                        npixsap=1, npixmiss=1,
                    ))
        self.assertEqual(
            integrate_aperture(request(
                np.array([[1]], dtype=np.int16),
                representation="spoc_tpf_bitmask", aperture_type="spoc_optimal",
                rule="(mask & 2) != 0", npixsap=0, npixmiss=0,
            )).selected_aperture_pixel_count_total,
            0,
        )

    def test_header_count_disagreements_raise(self):
        mask = np.array([[3]], dtype=np.int16)
        base = request(mask, representation="spoc_tpf_bitmask",
                       aperture_type="spoc_optimal", rule="(mask & 2) != 0")
        with self.assertRaises(ApertureMetadataError):
            integrate_aperture(replace(base, npixsap=0))
        with self.assertRaises(ApertureMetadataError):
            integrate_aperture(replace(base, npixmiss=1))

    def test_request_array_origin_shape_and_flux_mismatches_raise(self):
        base = request(np.zeros((13, 13), dtype=bool))
        cases = (
            (replace(base, placed_source_array=base.placed_source_array.copy() + 1), ApertureArrayError),
            (replace(base, placed_origin_row=95), ApertureCoordinateError),
            (replace(base, placed_output_shape=(12, 13)), ApertureCoordinateError),
            (replace(base, aperture_shape=(12, 13)), ApertureArrayError),
        )
        for altered, error in cases:
            with self.subTest(error=error):
                with self.assertRaises(error):
                    integrate_aperture(altered)
        broken = replace(
            base.placement_result,
            omitted_flux_sum=base.placement_result.omitted_flux_sum + 0.01,
        )
        with self.assertRaises(FluxAccountingError):
            integrate_aperture(replace(base, placement_result=broken))
        self_consistent_but_false = replace(
            base.placement_result,
            complete_flux_sum=2.0,
            omitted_flux_sum=2.0 - base.placement_result.placed_flux_sum,
            light_sensitive_detector_flux_sum=2.0,
            outside_light_sensitive_detector_flux_sum=0.0,
        )
        with self.assertRaises(FluxAccountingError):
            integrate_aperture(
                replace(base, placement_result=self_consistent_but_false)
            )

    def test_invalid_metadata(self):
        base = request(np.zeros((13, 13), dtype=bool))
        for changes in (
            {"camera": 0}, {"camera": 5}, {"ccd": 0}, {"ccd": 5},
            {"sector": 0}, {"source_role": "unknown"},
            {"aperture_type": "spoc_optimal"},
            {"mask_selection_rule": "(mask & 2) != 0"},
            {"tic_id": 0}, {"data_release": -1}, {"exposure_time_seconds": 0},
        ):
            with self.subTest(changes=changes):
                with self.assertRaises(ApertureMetadataError):
                    integrate_aperture(replace(base, **changes))

    def test_provenance_and_coordinate_ordering(self):
        mask = np.zeros((4, 4), dtype=bool)
        mask[3, 0] = mask[0, 3] = mask[1, 1] = True
        integration_request = request(mask, aperture_origin=(98, 198))
        result = integrate_aperture(integration_request)
        self.assertIs(result.integration_input, integration_request)
        self.assertIs(result.placement_provenance, integration_request.placement_result)
        self.assertEqual(
            result.selected_detector_pixel_coordinates,
            ((98, 201), (99, 199), (101, 198)),
        )
        np.testing.assert_array_equal(
            result.aligned_boolean_mask_on_placed_grid[4:8, 4:8], mask
        )


if __name__ == "__main__":
    unittest.main()
