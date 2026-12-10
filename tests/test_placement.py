"""Tests for frozen Version 2 direct PRF placement."""

from dataclasses import replace
from pathlib import Path
import sys
import unittest

import numpy as np


PROJECT_FOLDER = Path(__file__).resolve().parents[1]
SRC_FOLDER = PROJECT_FOLDER / "src"
if str(SRC_FOLDER) not in sys.path:
    sys.path.insert(0, str(SRC_FOLDER))

from photometric_contamination.placement import (
    PlacementArrayError,
    PlacementCoordinateError,
    PlacementInput,
    PlacementMetadataError,
    PRF_CENTER_INDEX,
    WrappedPhaseNotSupportedError,
    place_prf,
)


def sentinel_prf() -> np.ndarray:
    """Return an asymmetric array with a unique value at every cell."""

    rows, columns = np.indices((13, 13))
    return (1000 * rows + columns + 1).astype(np.float64)


def unit_prf() -> np.ndarray:
    """Return an asymmetric nonnegative PRF summing exactly to one."""

    array = np.zeros((13, 13), dtype=np.float64)
    array[2, 3] = 0.1
    array[6, 6] = 0.6
    array[9, 8] = 0.2
    array[12, 12] = 0.1
    return array


def make_request(
    *,
    prf_array: np.ndarray | None = None,
    source_row: float = 100.25,
    source_column: float = 200.75,
    anchor_row: int = 100,
    anchor_column: int = 200,
    fractional_row: float = 0.25,
    fractional_column: float = 0.75,
    output_origin_row: int = 94,
    output_origin_column: int = 194,
    output_shape: tuple[int, int] = (13, 13),
    destination_domain: str = "output",
) -> PlacementInput:
    return PlacementInput(
        prf_array=unit_prf() if prf_array is None else prf_array,
        source_detector_row=source_row,
        source_detector_column=source_column,
        anchor_row=anchor_row,
        anchor_column=anchor_column,
        fractional_row=fractional_row,
        fractional_column=fractional_column,
        coordinate_tolerance=1e-12,
        phase_row_coordinate=8.0 - 9.0 * fractional_row,
        phase_column_coordinate=8.0 - 9.0 * fractional_column,
        phase_interpolation_weights=(0.1875, 0.0625, 0.5625, 0.1875),
        phase_contributing_indices=((5, 1), (5, 2), (6, 1), (6, 2)),
        phase_wrapped=False,
        detector_interpolation_weights=(0.1, 0.2, 0.3, 0.4),
        detector_contributing_coordinates=(
            (1.0, 45.0),
            (1.0, 557.0),
            (513.0, 45.0),
            (513.0, 557.0),
        ),
        detector_source_paths=(
            Path("/models/p00.fits"),
            Path("/models/p10.fits"),
            Path("/models/p01.fits"),
            Path("/models/p11.fits"),
        ),
        camera=1,
        ccd=2,
        model_start_sector=4,
        version="UPDATED_2.0",
        nsamp=9,
        prf_resolution=2.35,
        coordinate_provenance="Converted before placement; PRF physical coordinates.",
        output_origin_row=output_origin_row,
        output_origin_column=output_origin_column,
        output_shape=output_shape,
        destination_domain=destination_domain,
    )


class PlacementTests(unittest.TestCase):
    def test_exact_center_full_support_placement(self):
        prf = sentinel_prf()
        request = make_request(
            prf_array=prf,
            source_row=100.0,
            source_column=200.0,
            fractional_row=0.0,
            fractional_column=0.0,
        )

        result = place_prf(request)

        self.assertTrue(result.overlap)
        self.assertFalse(result.clipping_occurred)
        self.assertEqual(result.full_virtual_support_bounds, (94, 106, 194, 206))
        self.assertEqual(result.overlap_bounds, result.full_virtual_support_bounds)
        self.assertTrue(np.array_equal(result.output_array, prf))
        self.assertEqual(result.output_array.dtype, prf.dtype)

    def test_arbitrary_supported_subpixel_placement_does_not_change_values(self):
        prf = sentinel_prf()
        result = place_prf(make_request(prf_array=prf))

        self.assertTrue(np.array_equal(result.output_array, prf))
        self.assertEqual(result.placement_input.fractional_row, 0.25)
        self.assertEqual(result.placement_input.fractional_column, 0.75)
        self.assertEqual(result.placement_input.phase_row_coordinate, 5.75)
        self.assertEqual(result.placement_input.phase_column_coordinate, 1.25)

    def test_orientation_and_all_four_corner_mappings(self):
        prf = sentinel_prf()
        request = make_request(
            prf_array=prf,
            output_origin_row=90,
            output_origin_column=190,
            output_shape=(21, 21),
        )
        result = place_prf(request)

        mappings = {
            (0, 0): (94, 194),
            (0, 12): (94, 206),
            (12, 0): (106, 194),
            (12, 12): (106, 206),
            (6, 6): (100, 200),
            (5, 7): (99, 201),
            (7, 5): (101, 199),
        }
        for prf_index, detector_coordinate in mappings.items():
            with self.subTest(
                prf_index=prf_index,
                detector_coordinate=detector_coordinate,
            ):
                output_index = (
                    detector_coordinate[0] - request.output_origin_row,
                    detector_coordinate[1] - request.output_origin_column,
                )
                self.assertEqual(
                    result.output_array[output_index], prf[prf_index]
                )

    def test_full_support_with_padding_preserves_flux_and_zero_background(self):
        prf = unit_prf()
        result = place_prf(
            make_request(
                prf_array=prf,
                output_origin_row=90,
                output_origin_column=190,
                output_shape=(21, 21),
            )
        )

        np.testing.assert_array_equal(result.output_array[4:17, 4:17], prf)
        outside = result.output_array.copy()
        outside[4:17, 4:17] = 0.0
        self.assertTrue(np.array_equal(outside, np.zeros_like(outside)))
        self.assertEqual(result.complete_flux_sum, 1.0)
        self.assertEqual(result.placed_flux_sum, 1.0)
        self.assertEqual(result.omitted_flux_sum, 0.0)

    def test_partial_output_clipping_uses_algebraic_slices_without_normalizing(self):
        prf = unit_prf()
        result = place_prf(
            make_request(
                prf_array=prf,
                output_origin_row=100,
                output_origin_column=200,
                output_shape=(7, 7),
            )
        )
        expected = prf[6:13, 6:13]

        np.testing.assert_array_equal(result.output_array, expected)
        self.assertEqual(result.prf_slices, (slice(6, 13), slice(6, 13)))
        self.assertEqual(result.output_slices, (slice(0, 7), slice(0, 7)))
        self.assertTrue(result.clipping_occurred)
        self.assertEqual(result.complete_flux_sum, 1.0)
        self.assertEqual(result.placed_flux_sum, float(np.sum(expected)))
        self.assertEqual(
            result.omitted_flux_sum,
            result.complete_flux_sum - result.placed_flux_sum,
        )
        self.assertLess(result.placed_flux_sum, 1.0)

    def test_lower_left_detector_edge_clipping(self):
        prf = sentinel_prf()
        request = make_request(
            prf_array=prf,
            source_row=1.2,
            source_column=45.3,
            anchor_row=1,
            anchor_column=45,
            fractional_row=0.2,
            fractional_column=0.3,
            output_origin_row=-5,
            output_origin_column=39,
            output_shape=(13, 13),
            destination_domain="light_sensitive_detector_and_output",
        )

        result = place_prf(request)

        expected = np.zeros((13, 13), dtype=prf.dtype)
        expected[6:13, 6:13] = prf[6:13, 6:13]
        np.testing.assert_array_equal(result.output_array, expected)
        self.assertEqual(result.overlap_bounds, (1, 7, 45, 51))
        self.assertTrue(result.detector_clipping_occurred)
        self.assertEqual(
            result.placed_flux_sum,
            result.light_sensitive_detector_flux_sum,
        )

    def test_upper_right_detector_edge_clipping(self):
        prf = sentinel_prf()
        request = make_request(
            prf_array=prf,
            source_row=2047.8,
            source_column=2091.7,
            anchor_row=2047,
            anchor_column=2091,
            fractional_row=0.8,
            fractional_column=0.7,
            output_origin_row=2041,
            output_origin_column=2085,
            output_shape=(13, 13),
            destination_domain="light_sensitive_detector_and_output",
        )

        result = place_prf(request)

        expected = np.zeros((13, 13), dtype=prf.dtype)
        expected[:8, :8] = prf[:8, :8]
        np.testing.assert_array_equal(result.output_array, expected)
        self.assertEqual(result.overlap_bounds, (2041, 2048, 2085, 2092))
        self.assertTrue(result.detector_clipping_occurred)

    def test_output_edge_clipping_without_detector_clipping(self):
        prf = sentinel_prf()
        result = place_prf(
            make_request(
                prf_array=prf,
                output_origin_row=96,
                output_origin_column=196,
                output_shape=(8, 8),
                destination_domain="output",
            )
        )

        np.testing.assert_array_equal(result.output_array, prf[2:10, 2:10])
        self.assertTrue(result.clipping_occurred)
        self.assertFalse(result.detector_clipping_occurred)

    def test_source_outside_output_with_overlapping_wings(self):
        prf = sentinel_prf()
        request = make_request(
            prf_array=prf,
            output_origin_row=106,
            output_origin_column=198,
            output_shape=(4, 5),
        )
        result = place_prf(request)

        self.assertTrue(result.overlap)
        self.assertEqual(result.overlap_bounds, (106, 106, 198, 202))
        np.testing.assert_array_equal(result.output_array[0], prf[12, 4:9])
        self.assertTrue(np.all(result.output_array[1:] == 0))

    def test_source_and_support_completely_outside_output(self):
        result = place_prf(
            make_request(
                output_origin_row=1000,
                output_origin_column=1000,
                output_shape=(5, 5),
            )
        )

        self.assertFalse(result.overlap)
        self.assertIsNone(result.overlap_bounds)
        self.assertIsNone(result.prf_slices)
        self.assertIsNone(result.output_slices)
        self.assertTrue(np.array_equal(result.output_array, np.zeros((5, 5))))
        self.assertEqual(result.placed_flux_sum, 0.0)
        self.assertEqual(result.omitted_flux_sum, result.complete_flux_sum)

    def test_negative_values_are_preserved_exactly(self):
        prf = sentinel_prf()
        prf[2, 9] = -123.5
        prf[8, 1] = -0.25

        result = place_prf(make_request(prf_array=prf))

        self.assertTrue(np.array_equal(result.output_array, prf))
        self.assertEqual(result.output_array[2, 9], -123.5)
        self.assertEqual(result.output_array[8, 1], -0.25)

    def test_invalid_array_shape_type_dtype_and_nonfinite_values(self):
        invalid_arrays = (
            np.zeros((12, 13)),
            [[0.0] * 13 for _ in range(13)],
            np.full((13, 13), "x", dtype="<U1"),
            np.full((13, 13), 1.0 + 2.0j),
            np.full((13, 13), np.nan),
            np.full((13, 13), np.inf),
        )
        for array in invalid_arrays:
            with self.subTest(type=type(array), shape=np.shape(array)):
                with self.assertRaises(PlacementArrayError):
                    place_prf(make_request(prf_array=array))

    def test_invalid_anchors_origins_dimensions_and_coordinates(self):
        cases = (
            {"anchor_row": 99},
            {"anchor_column": 199},
            {"anchor_row": 100.0},
            {"output_origin_row": 94.5},
            {"output_origin_column": 194.5},
            {"output_shape": (0, 13)},
            {"output_shape": (13, -1)},
            {"output_shape": (13.0, 13)},
            {"source_detector_row": np.nan},
            {"source_detector_column": np.inf},
            {"fractional_row": -0.1},
            {"fractional_column": 1.0},
            {"coordinate_tolerance": -1.0},
            {"destination_domain": "unknown"},
        )
        base = make_request()
        for changes in cases:
            with self.subTest(changes=changes):
                with self.assertRaises(PlacementCoordinateError):
                    place_prf(replace(base, **changes))

    def test_inconsistent_fractional_coordinates_raise(self):
        base = make_request()
        for changes in (
            {"fractional_row": 0.251},
            {"fractional_column": 0.751},
            {"source_detector_row": 100.2501},
            {"source_detector_column": 200.7501},
        ):
            with self.subTest(changes=changes):
                with self.assertRaisesRegex(
                    PlacementCoordinateError, "inconsistent"
                ):
                    place_prf(replace(base, **changes))

    def test_explicit_coordinate_tolerance_is_honored_and_preserved(self):
        request = replace(
            make_request(),
            source_detector_row=100.2500000005,
            coordinate_tolerance=1e-9,
        )
        result = place_prf(request)

        self.assertTrue(result.overlap)
        self.assertEqual(result.placement_input.coordinate_tolerance, 1e-9)

    def test_wrapped_phase_provenance_is_rejected(self):
        with self.assertRaisesRegex(
            WrappedPhaseNotSupportedError,
            "Periodic phase wrapping",
        ):
            place_prf(replace(make_request(), phase_wrapped=True))

        wrapped_fraction = 0.95
        with self.assertRaisesRegex(
            WrappedPhaseNotSupportedError,
            "requires periodic phase wrapping",
        ):
            place_prf(
                replace(
                    make_request(),
                    source_detector_row=100.0 + wrapped_fraction,
                    fractional_row=wrapped_fraction,
                    phase_row_coordinate=8.0 - 9.0 * wrapped_fraction,
                )
            )

    def test_phase_coordinate_must_match_fractional_provenance(self):
        for changes in (
            {"phase_row_coordinate": 5.5},
            {"phase_column_coordinate": 1.5},
        ):
            with self.subTest(changes=changes):
                with self.assertRaisesRegex(
                    PlacementCoordinateError, "phase_.*_coordinate"
                ):
                    place_prf(replace(make_request(), **changes))

    def test_invalid_model_and_interpolation_metadata_raise(self):
        base = make_request()
        cases = (
            {"camera": 0},
            {"camera": 5},
            {"ccd": 0},
            {"model_start_sector": 0},
            {"version": ""},
            {"nsamp": 1},
            {"prf_resolution": np.nan},
            {"coordinate_provenance": ""},
            {"phase_interpolation_weights": (1.0, 0.0, 0.0)},
            {"phase_interpolation_weights": (0.4, 0.4, 0.4, -0.2)},
            {"detector_interpolation_weights": (0.1, 0.2, 0.3, 0.3)},
            {"phase_contributing_indices": ((9, 1),) * 4},
            {"detector_contributing_coordinates": ((1.0, 45.0),) * 3},
            {"detector_source_paths": ("not-a-path",) * 4},
        )
        for changes in cases:
            with self.subTest(changes=changes):
                with self.assertRaises(PlacementMetadataError):
                    place_prf(replace(base, **changes))

    def test_complete_provenance_is_returned_unchanged(self):
        request = make_request(prf_array=sentinel_prf())

        result = place_prf(request)

        self.assertIs(result.placement_input, request)
        self.assertEqual(
            result.placement_input.phase_interpolation_weights,
            request.phase_interpolation_weights,
        )
        self.assertEqual(
            result.placement_input.phase_contributing_indices,
            request.phase_contributing_indices,
        )
        self.assertEqual(
            result.placement_input.detector_interpolation_weights,
            request.detector_interpolation_weights,
        )
        self.assertEqual(
            result.placement_input.detector_contributing_coordinates,
            request.detector_contributing_coordinates,
        )
        self.assertEqual(
            result.placement_input.detector_source_paths,
            request.detector_source_paths,
        )
        self.assertEqual(result.placement_input.camera, 1)
        self.assertEqual(result.placement_input.ccd, 2)
        self.assertEqual(result.placement_input.model_start_sector, 4)
        self.assertEqual(result.placement_input.version, "UPDATED_2.0")
        self.assertEqual(result.placement_input.nsamp, 9)
        self.assertEqual(result.placement_input.prf_resolution, 2.35)


if __name__ == "__main__":
    unittest.main()
