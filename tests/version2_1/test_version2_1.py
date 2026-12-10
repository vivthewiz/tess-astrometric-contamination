from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from photometric_contamination.version2_1 import (  # noqa: E402
    AuthoritativeContribution,
    Version21ResultError,
    build_version2_1_result,
    canonical_result_json,
    parse_report_boolean,
)


def contribution(identifier, value, tier="A"):
    return AuthoritativeContribution(identifier, tier, value, "authority")


class Version21ResultTests(unittest.TestCase):
    def test_complete_scene_and_u_zero(self):
        result = build_version2_1_result(2.0, [contribution("b", 1), contribution("a", 1)], (), 0.0)
        self.assertEqual(result.scene_state, "complete_astrometric_scene")
        self.assertEqual(result.authoritative_neighbor_flux, 2.0)
        self.assertEqual(result.f_known, 0.5)
        self.assertEqual(result.f_lower, 0.5)
        self.assertEqual(result.interval_width, 0.0)

    def test_bounded_scene_interval_and_large_u_have_no_cutoff(self):
        for upper in (1.0, 1e100):
            result = build_version2_1_result(2.0, [contribution("a", 1)], ("tier-c",), upper)
            self.assertEqual(result.scene_state, "bounded_scene_incompleteness")
            self.assertLessEqual(result.f_lower, result.f_known)
            self.assertEqual(result.f_upper, result.f_known)

    def test_invalid_scientific_domains_are_unsupported(self):
        cases = ((math.nan, 1, 1), (-1, 2, 1), (1, -1, 1),
                 (1, -2, 1), (1, 1, -1), (0, 0, 0))
        for target, known, upper in cases:
            neighbors = [] if known == 0 else [contribution("a", known)]
            with self.subTest(case=(target, known, upper)):
                result = build_version2_1_result(target, neighbors, ("c",), upper)
                self.assertEqual(result.scene_state, "unsupported_scene_incompleteness")
                self.assertIsNone(result.f_lower)

    def test_target_authority_unsupported(self):
        result = build_version2_1_result(1.0, (), (), 0.0, target_authority_supported=False)
        self.assertEqual(result.scene_state, "unsupported_scene_incompleteness")

    def test_source_order_invariance_and_canonical_serialization(self):
        values = [contribution("z", 0.1, "B"), contribution("a", 0.2), contribution("m", -0.05)]
        first = build_version2_1_result(1.0, values, ("c2", "c1"), 0.3)
        second = build_version2_1_result(1.0, reversed(values), ("c1", "c2"), 0.3)
        self.assertEqual(first, second)
        self.assertEqual(canonical_result_json(first), canonical_result_json(second))
        self.assertEqual(json.loads(canonical_result_json(first))["scene_state"], "bounded_scene_incompleteness")

    def test_duplicate_authoritative_source_rejected(self):
        with self.assertRaises(Version21ResultError):
            build_version2_1_result(1.0, [contribution("x", 1), contribution("x", 2)], (), 0)

    def test_strict_future_report_boolean_parser(self):
        for value, expected in ((True, True), (False, False), ("true", True),
                                ("TRUE", True), ("false", False), ("FaLsE", False)):
            self.assertIs(parse_report_boolean(value), expected)
        for value in (None, "", "yes", 0, 1, 0.0, [], math.nan):
            with self.subTest(value=value), self.assertRaises(Version21ResultError):
                parse_report_boolean(value)


if __name__ == "__main__":
    unittest.main()
