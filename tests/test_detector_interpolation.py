"""Validation tests for standard TESS detector-grid interpolation."""

from dataclasses import replace
from pathlib import Path
import sys
import unittest

import numpy as np


PROJECT_FOLDER = Path(__file__).resolve().parents[1]
SRC_FOLDER = PROJECT_FOLDER / "src"
if str(SRC_FOLDER) not in sys.path:
    sys.path.insert(0, str(SRC_FOLDER))

from photometric_contamination.detector_interpolation import (
    DetectorPRFGrid,
    DetectorPRFNode,
    IncompleteDetectorGridError,
    InconsistentDetectorGridError,
    STANDARD_DETECTOR_COLUMNS,
    STANDARD_DETECTOR_ROWS,
    UnsupportedDetectorCoordinateError,
    interpolate_detector_prf,
)


def asymmetric_unit_prf(row_index: int, column_index: int) -> np.ndarray:
    """Create a corner-identifiable, exactly unit-sum synthetic PRF."""

    array = np.zeros((13, 13), dtype=np.float64)
    fraction = (row_index * 5 + column_index + 1) / 30.0
    array[row_index + 1, column_index + 2] = fraction
    array[12 - row_index, 11 - column_index] = 1.0 - fraction
    return array


def make_grid() -> DetectorPRFGrid:
    nodes = []
    for row_index, row in enumerate(STANDARD_DETECTOR_ROWS):
        for column_index, column in enumerate(STANDARD_DETECTOR_COLUMNS):
            nodes.append(
                DetectorPRFNode(
                    prf_array=asymmetric_unit_prf(row_index, column_index),
                    detector_reference_row=row,
                    detector_reference_column=column,
                    camera=1,
                    ccd=2,
                    version="UPDATED_2.0",
                    nsamp=9,
                    prf_resolution=2.35,
                    source_path=Path(
                        f"/synthetic/prf-r{int(row):04d}-"
                        f"c{int(column):04d}.fits"
                    ),
                )
            )
    return DetectorPRFGrid.from_nodes(nodes)


def node_at(
    grid: DetectorPRFGrid, row: float, column: float
) -> DetectorPRFNode:
    return next(
        node
        for node in grid.nodes
        if node.detector_reference_row == row
        and node.detector_reference_column == column
    )


class DetectorInterpolationTests(unittest.TestCase):
    def setUp(self):
        self.grid = make_grid()

    def test_all_exact_nodes_reconstruct_exact_arrays_and_provenance(self):
        for node in self.grid.nodes:
            with self.subTest(
                row=node.detector_reference_row,
                column=node.detector_reference_column,
            ):
                result = interpolate_detector_prf(
                    self.grid,
                    node.detector_reference_row,
                    node.detector_reference_column,
                )
                self.assertTrue(np.array_equal(result.prf_array, node.prf_array))
                self.assertEqual(result.prf_array.dtype, node.prf_array.dtype)
                self.assertEqual(result.weights, (1.0, 0.0, 0.0, 0.0))
                self.assertEqual(
                    result.contributing_detector_coordinates,
                    (
                        (
                            node.detector_reference_row,
                            node.detector_reference_column,
                        ),
                    )
                    * 4,
                )
                self.assertEqual(
                    result.contributing_source_paths, (node.source_path,) * 4
                )

    def test_one_dimensional_column_interpolation_on_exact_row(self):
        left = node_at(self.grid, 1025.0, 1069.0)
        right = node_at(self.grid, 1025.0, 1580.0)
        result = interpolate_detector_prf(self.grid, 1025.0, 1324.5)

        np.testing.assert_array_equal(
            result.prf_array, 0.5 * left.prf_array + 0.5 * right.prf_array
        )
        self.assertEqual(result.weights, (0.5, 0.5, 0.0, 0.0))
        self.assertEqual(
            result.contributing_detector_coordinates,
            (
                (1025.0, 1069.0),
                (1025.0, 1580.0),
                (1025.0, 1069.0),
                (1025.0, 1580.0),
            ),
        )

    def test_one_dimensional_row_interpolation_on_exact_column(self):
        lower = node_at(self.grid, 1025.0, 1069.0)
        upper = node_at(self.grid, 1536.0, 1069.0)
        result = interpolate_detector_prf(self.grid, 1280.5, 1069.0)

        np.testing.assert_array_equal(
            result.prf_array, 0.5 * lower.prf_array + 0.5 * upper.prf_array
        )
        self.assertEqual(result.weights, (0.5, 0.0, 0.5, 0.0))

    def test_center_of_cell_uses_four_equal_weights(self):
        result = interpolate_detector_prf(self.grid, 1280.5, 1324.5)
        coordinates = (
            (1025.0, 1069.0),
            (1025.0, 1580.0),
            (1536.0, 1069.0),
            (1536.0, 1580.0),
        )
        expected = sum(
            0.25 * node_at(self.grid, row, column).prf_array
            for row, column in coordinates
        )

        np.testing.assert_array_equal(result.prf_array, expected)
        self.assertEqual(result.weights, (0.25, 0.25, 0.25, 0.25))
        self.assertEqual(result.contributing_detector_coordinates, coordinates)

    def test_arbitrary_interior_uses_actual_nonuniform_intervals(self):
        row = 1400.0
        column = 1200.0
        tr = (row - 1025.0) / (1536.0 - 1025.0)
        tc = (column - 1069.0) / (1580.0 - 1069.0)
        expected_weights = (
            (1.0 - tc) * (1.0 - tr),
            tc * (1.0 - tr),
            (1.0 - tc) * tr,
            tc * tr,
        )
        coordinates = (
            (1025.0, 1069.0),
            (1025.0, 1580.0),
            (1536.0, 1069.0),
            (1536.0, 1580.0),
        )
        expected = sum(
            weight * node_at(self.grid, *coordinate).prf_array
            for weight, coordinate in zip(
                expected_weights, coordinates, strict=True
            )
        )

        result = interpolate_detector_prf(self.grid, row, column)

        np.testing.assert_allclose(result.prf_array, expected, rtol=0, atol=0)
        np.testing.assert_allclose(result.weights, expected_weights, rtol=0, atol=0)

    def test_weights_are_nonnegative_and_sum_to_one(self):
        coordinates = (
            (1.0, 45.0),
            (1025.0, 1324.5),
            (1280.5, 1324.5),
            (50.0, 100.0),
            (2048.0, 1800.0),
        )
        for row, column in coordinates:
            with self.subTest(row=row, column=column):
                weights = interpolate_detector_prf(
                    self.grid, row, column
                ).weights
                self.assertTrue(all(0.0 <= weight <= 1.0 for weight in weights))
                self.assertAlmostEqual(sum(weights), 1.0, places=15)

    def test_unit_flux_is_conserved_in_every_cell(self):
        for row0, row1 in zip(
            STANDARD_DETECTOR_ROWS[:-1],
            STANDARD_DETECTOR_ROWS[1:],
            strict=True,
        ):
            for column0, column1 in zip(
                STANDARD_DETECTOR_COLUMNS[:-1],
                STANDARD_DETECTOR_COLUMNS[1:],
                strict=True,
            ):
                result = interpolate_detector_prf(
                    self.grid,
                    row0 + 0.37 * (row1 - row0),
                    column0 + 0.61 * (column1 - column0),
                )
                self.assertAlmostEqual(
                    float(np.sum(result.prf_array)), 1.0, places=12
                )

    def test_unequal_flux_is_not_silently_normalized(self):
        nodes = list(self.grid.nodes)
        target_index = next(
            index
            for index, node in enumerate(nodes)
            if (
                node.detector_reference_row,
                node.detector_reference_column,
            )
            == (1025.0, 1069.0)
        )
        nodes[target_index] = replace(
            nodes[target_index], prf_array=2.0 * nodes[target_index].prf_array
        )
        grid = DetectorPRFGrid.from_nodes(nodes)

        result = interpolate_detector_prf(grid, 1280.5, 1324.5)

        self.assertAlmostEqual(float(np.sum(result.prf_array)), 1.25, places=12)

    def test_outer_corners_edges_and_just_inside_are_supported(self):
        for row, column in (
            (1.0, 45.0),
            (1.0, 2092.0),
            (2048.0, 45.0),
            (2048.0, 2092.0),
            (1.0, 1000.0),
            (2048.0, 1000.0),
            (1000.0, 45.0),
            (1000.0, 2092.0),
            (np.nextafter(1.0, 2048.0), 1000.0),
            (np.nextafter(2048.0, 1.0), 1000.0),
        ):
            with self.subTest(row=row, column=column):
                result = interpolate_detector_prf(self.grid, row, column)
                self.assertAlmostEqual(sum(result.weights), 1.0, places=15)

    def test_outside_nonnumeric_and_nonfinite_coordinates_raise(self):
        cases = (
            (np.nextafter(1.0, -np.inf), 1000.0),
            (np.nextafter(2048.0, np.inf), 1000.0),
            (1000.0, np.nextafter(45.0, -np.inf)),
            (1000.0, np.nextafter(2092.0, np.inf)),
            (np.nan, 1000.0),
            (np.inf, 1000.0),
            ("not-a-row", 1000.0),
        )
        for row, column in cases:
            with self.subTest(row=row, column=column):
                with self.assertRaises(UnsupportedDetectorCoordinateError):
                    interpolate_detector_prf(self.grid, row, column)

    def test_incomplete_and_duplicate_grids_raise(self):
        with self.assertRaisesRegex(
            IncompleteDetectorGridError, "exactly 25 nodes"
        ):
            interpolate_detector_prf(
                DetectorPRFGrid.from_nodes(self.grid.nodes[:-1]),
                1000.0,
                1000.0,
            )

        duplicated = self.grid.nodes[:-1] + (self.grid.nodes[0],)
        with self.assertRaisesRegex(
            IncompleteDetectorGridError, "duplicated"
        ):
            interpolate_detector_prf(
                DetectorPRFGrid.from_nodes(duplicated), 1000.0, 1000.0
            )

    def test_nonstandard_coordinate_is_rejected(self):
        nodes = list(self.grid.nodes)
        nodes[0] = replace(nodes[0], detector_reference_row=2.0)
        with self.assertRaisesRegex(
            InconsistentDetectorGridError, "nonstandard detector coordinate"
        ):
            interpolate_detector_prf(
                DetectorPRFGrid.from_nodes(nodes), 1000.0, 1000.0
            )

    def test_inconsistent_metadata_is_rejected(self):
        replacements = (
            {"camera": 2},
            {"ccd": 3},
            {"version": "OTHER"},
            {"nsamp": 8},
            {"prf_resolution": 1.0},
            {"prf_array": np.zeros((12, 13))},
        )
        for changes in replacements:
            with self.subTest(changes=changes):
                nodes = list(self.grid.nodes)
                nodes[7] = replace(nodes[7], **changes)
                with self.assertRaises(InconsistentDetectorGridError):
                    interpolate_detector_prf(
                        DetectorPRFGrid.from_nodes(nodes), 1000.0, 1000.0
                    )

    def test_invalid_array_and_metadata_values_are_rejected(self):
        bad_array = self.grid.nodes[4].prf_array.copy()
        bad_array[0, 0] = np.nan
        replacements = (
            {"nsamp": 9.5},
            {"prf_resolution": np.nan},
            {"source_path": "not-a-path"},
            {"prf_array": bad_array},
        )
        for changes in replacements:
            with self.subTest(changes=changes):
                nodes = list(self.grid.nodes)
                nodes[4] = replace(nodes[4], **changes)
                with self.assertRaises(InconsistentDetectorGridError):
                    interpolate_detector_prf(
                        DetectorPRFGrid.from_nodes(nodes), 1000.0, 1000.0
                    )

    def test_uniformly_invalid_identity_metadata_is_rejected(self):
        for field, value in (
            ("camera", 0),
            ("camera", 1.5),
            ("ccd", 5),
            ("version", ""),
        ):
            with self.subTest(field=field, value=value):
                nodes = [
                    replace(node, **{field: value}) for node in self.grid.nodes
                ]
                with self.assertRaises(InconsistentDetectorGridError):
                    interpolate_detector_prf(
                        DetectorPRFGrid.from_nodes(nodes), 1000.0, 1000.0
                    )


if __name__ == "__main__":
    unittest.main()
