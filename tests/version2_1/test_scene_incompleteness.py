from __future__ import annotations

import dataclasses
import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from photometric_contamination.scene_incompleteness import (  # noqa: E402
    FluxEnvelopeError,
    PRFFamily,
    PRFNodePhases,
    TierCSourceMagnitude,
    accumulate_aperture_sums,
    build_flux_envelope,
    build_scene_bound,
    build_source_bound,
    detector_weights_are_convex,
    enumerate_aperture_overlapping_anchors,
)


def family(value=1.0):
    nodes = []
    rows = (1.0, 513.0, 1025.0, 1536.0, 2048.0)
    columns = (45.0, 557.0, 1069.0, 1580.0, 2092.0)
    for row in rows:
        for column in columns:
            array = np.full((9, 9, 13, 13), value, dtype=np.float64)
            nodes.append(PRFNodePhases(row, column, array, Path(f"r{row}c{column}.fits")))
    return PRFFamily(camera=1, ccd=1, model_start_sector=4, nodes=tuple(nodes))


class SceneIncompletenessTests(unittest.TestCase):
    def test_source_bound_has_no_coordinate_field_and_exact_magnitude_rule(self):
        names = {field.name for field in dataclasses.fields(TierCSourceMagnitude)}
        self.assertFalse(names & {"ra", "dec", "x", "y", "row", "column"})
        source = TierCSourceMagnitude("TIC 2", 12.5, 10.0, "registry.csv", 7)
        bound = build_source_bound(source, m_signed_max=0.8, m_abs_max=1.2)
        self.assertEqual(bound.brightness_ratio, 0.1)
        self.assertEqual(bound.upper_signed_contribution, 0.08000000000000002)
        self.assertEqual(bound.absolute_contribution_diagnostic, 0.12)

    def test_nonnegative_source_upper_bound_with_signed_negative_envelope(self):
        source = TierCSourceMagnitude("TIC 2", 10.0, 10.0, "r", 1)
        self.assertEqual(build_source_bound(source, -0.5, 0.7).upper_signed_contribution, 0.0)

    def test_scene_total_uses_deterministic_order(self):
        sources = [TierCSourceMagnitude(f"s{i}", 10 + i / 10, 10.0, "r", i)
                   for i in range(10)]
        first = build_scene_bound(sources, 0.9, 1.0)
        second = build_scene_bound(reversed(sources), 0.9, 1.0)
        self.assertEqual(first.total_upper_bound, second.total_upper_bound)
        self.assertEqual(first.source_bounds, second.source_bounds)

    def test_all_nodes_phases_and_complete_anchor_enumeration(self):
        mask = np.zeros((3, 3), dtype=bool)
        mask[1, 1] = True
        anchors = enumerate_aperture_overlapping_anchors(mask, 100, 200)
        self.assertEqual(len(anchors), 169)
        self.assertIn((101, 201), anchors)
        envelope = build_flux_envelope(family(), mask, 100, 200)
        self.assertEqual(envelope.detector_node_count, 25)
        self.assertEqual(envelope.stored_phase_count_per_node, 81)
        self.assertEqual(envelope.permitted_anchor_count, 169)
        self.assertEqual(envelope.enumerated_combination_count, 25 * 81 * 169)

    def test_signed_and_absolute_synthetic_prf(self):
        flat = np.zeros((1, 169), dtype=np.float64)
        flat[0, 84] = -0.25
        flat[0, 85] = 0.75
        signed, absolute = accumulate_aperture_sums(flat, ((100, 100), (100, 101)), ((100, 100),))
        self.assertEqual(signed[0, 0], 0.5)
        self.assertEqual(absolute[0, 0], 1.0)

    def test_detector_convexity_fixture(self):
        for row_fraction, column_fraction in ((0, 0), (0.5, 0), (0, 0.5), (0.3, 0.7), (1, 1)):
            weights = detector_weights_are_convex(row_fraction, column_fraction)
            self.assertTrue(all(weight >= 0 for weight in weights))
            self.assertEqual(math.fsum(weights), 1.0)

    def test_invalid_and_nonfinite_inputs(self):
        with self.assertRaises(FluxEnvelopeError):
            build_flux_envelope(family(), np.zeros((2, 2), dtype=bool), 1, 45)
        broken = list(family().nodes)[:-1]
        with self.assertRaises(FluxEnvelopeError):
            build_flux_envelope(PRFFamily(1, 1, 4, tuple(broken)), np.ones((1, 1), bool), 100, 100)
        with self.assertRaises(FluxEnvelopeError):
            build_source_bound(TierCSourceMagnitude("x", math.nan, 1.0, "r", 1), 1, 1)


if __name__ == "__main__":
    unittest.main()
