from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from photometric_contamination.phase_selection import (  # noqa: E402
    PhaseSelectionError,
    detector_phase_selection,
    nearest_stored_phase,
    place_policy_m_prf,
    select_phase_array,
)


class PhaseSelectionTests(unittest.TestCase):
    def _place(self, prf, selection, **changes):
        values = dict(
            output_origin_row=selection.effective_anchor_row - 6,
            output_origin_column=selection.effective_anchor_column - 6,
            output_shape=(13, 13), destination_domain="output", camera=1,
            ccd=1, model_start_sector=4, version="test", nsamp=9,
            prf_resolution=1 / 9, detector_interpolation_weights=(1.0,),
            detector_contributing_coordinates=((513.0, 557.0),),
            detector_source_paths=(Path("test.fits"),),
            coordinate_provenance="test authority",
        )
        values.update(changes)
        return place_policy_m_prf(prf, selection, **values)

    def test_all_nine_stored_nodes(self):
        for q in range(9):
            selected = nearest_stored_phase(q / 9.0)
            self.assertEqual(selected.rounded_sample, q)
            self.assertEqual(selected.stored_phase, 8 - q)
            self.assertEqual(selected.anchor_offset, 0)
            self.assertFalse(selected.periodic_completion)

    def test_nearest_even_ties(self):
        for numerator, expected in ((0.5, 0), (1.5, 2), (2.5, 2), (3.5, 4),
                                    (4.5, 4), (5.5, 6), (6.5, 6), (7.5, 8),
                                    (8.5, 8)):
            self.assertEqual(nearest_stored_phase(numerator / 9).rounded_sample, expected)

    def test_final_half_cell_periodic_completion(self):
        selected = nearest_stored_phase(0.99)
        self.assertEqual((selected.rounded_sample, selected.stored_phase), (9, 8))
        self.assertEqual(selected.anchor_offset, 1)
        self.assertTrue(selected.periodic_completion)

    def test_row_column_and_simultaneous_anchor_transitions(self):
        cases = ((10.99, 20.2, (11, 20)), (10.2, 20.99, (10, 21)),
                 (10.99, 20.99, (11, 21)))
        for row, column, anchors in cases:
            selection = detector_phase_selection(row, column)
            self.assertEqual((selection.effective_anchor_row,
                              selection.effective_anchor_column), anchors)

    def test_integer_boundary_and_negative_coordinate_floor(self):
        exact = detector_phase_selection(10.0, 20.0)
        self.assertEqual((exact.base_anchor_row, exact.base_anchor_column), (10, 20))
        negative = detector_phase_selection(-0.2, -1.0)
        self.assertEqual((negative.base_anchor_row, negative.base_anchor_column), (-1, -1))
        self.assertAlmostEqual(negative.row.original_fraction, 0.8)

    def test_asymmetric_array_orientation_and_no_negative_index_leakage(self):
        grid = np.arange(9 * 9 * 13 * 13, dtype=np.float64).reshape(9, 9, 13, 13)
        selection = detector_phase_selection(3.99, 5.3)
        chosen = select_phase_array(grid, selection)
        self.assertTrue(np.array_equal(
            chosen, grid[selection.row.stored_phase, selection.column.stored_phase]
        ))
        self.assertGreaterEqual(selection.row.stored_phase, 0)
        self.assertGreaterEqual(selection.column.stored_phase, 0)

    def test_policy_m_placement_exact_orientation_clipping_and_negatives(self):
        prf = np.arange(169, dtype=np.float64).reshape(13, 13) - 100.0
        selection = detector_phase_selection(100.99, 200.2)
        result = place_policy_m_prf(
            prf, selection, output_origin_row=95, output_origin_column=195,
            output_shape=(8, 8), destination_domain="output", camera=1, ccd=1,
            model_start_sector=4, version="test", nsamp=9,
            prf_resolution=1 / 9, detector_interpolation_weights=(1.0,),
            detector_contributing_coordinates=((513.0, 557.0),),
            detector_source_paths=(Path("test.fits"),),
            coordinate_provenance="test authority",
        )
        self.assertTrue(result.placement.overlap)
        self.assertTrue(result.placement.clipping_occurred)
        self.assertLess(float(result.placement.output_array.min()), 0.0)
        self.assertEqual(result.effective_anchor_row, 101)
        self.assertEqual(result.selection, selection)

    def test_policy_m_exact_full_support_orientation_and_corner_mapping(self):
        prf = np.arange(169, dtype=np.float64).reshape(13, 13)
        selection = detector_phase_selection(100.4, 200.7)
        result = self._place(prf, selection)
        self.assertTrue(np.array_equal(result.placement.output_array, prf))
        self.assertFalse(result.placement.clipping_occurred)
        self.assertEqual(result.placement.full_virtual_support_bounds,
                         (selection.effective_anchor_row - 6,
                          selection.effective_anchor_row + 6,
                          selection.effective_anchor_column - 6,
                          selection.effective_anchor_column + 6))
        self.assertEqual(result.placement.output_array[0, 12], prf[0, 12])
        self.assertEqual(result.placement.output_array[12, 0], prf[12, 0])

    def test_policy_m_detector_boundary_clipping_provenance(self):
        prf = np.ones((13, 13), dtype=np.float64)
        selection = detector_phase_selection(1.0, 45.0)
        result = self._place(
            prf, selection,
            destination_domain="light_sensitive_detector_and_output",
        )
        self.assertTrue(result.placement.detector_clipping_occurred)
        self.assertTrue(result.placement.clipping_occurred)
        self.assertLess(result.placement.placed_flux_sum,
                        result.placement.complete_flux_sum)
        self.assertEqual(
            result.placement.complete_flux_sum,
            result.placement.placed_flux_sum + result.placement.omitted_flux_sum,
        )

    def test_invalid_fraction_is_explicit(self):
        for value in (-0.1, 1.0, math.nan, True):
            with self.subTest(value=value), self.assertRaises(PhaseSelectionError):
                nearest_stored_phase(value)


if __name__ == "__main__":
    unittest.main()
