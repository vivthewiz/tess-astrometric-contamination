from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np
from astropy import units as u

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from photometric_contamination.astrometry import (  # noqa: E402
    AstrometryAuthorityError,
    UnsupportedAstrometryError,
    _skycoord,
    build_gaia_dr2_authority,
    gj273_hipparcos2_authority,
    observation_midpoint,
    propagate_astrometry,
    project_astrometry_to_wcs,
    tier_c_authority,
)


def gaia(**changes):
    values = dict(
        source_id="1234567890123456789",
        authority_catalog="gaiadr2.gaia_source",
        astrometric_params_solved=31,
        ra_deg=120.0,
        dec_deg=-30.0,
        parallax_mas=50.0,
        pmra_mas_per_year=100.0,
        pmdec_mas_per_year=-200.0,
        reference_epoch_jyear=2015.5,
        radial_velocity_km_s=None,
    )
    values.update(changes)
    return build_gaia_dr2_authority(**values)


class AstrometryTests(unittest.TestCase):
    def test_positive_parallax_still_constructs_physical_distance(self):
        state = gaia(parallax_mas=50.0)
        coordinate = _skycoord(state)
        self.assertEqual(state.parallax_mas, 50.0)
        self.assertTrue(coordinate.distance.unit.is_equivalent(u.pc))
        self.assertAlmostEqual(coordinate.distance.to_value(u.pc), 20.0, places=12)

    def test_zero_parallax_is_tier_a_without_inferred_distance(self):
        state = gaia(parallax_mas=0.0)
        self.assertEqual(state.authority_tier, "A")
        self.assertEqual(state.parallax_mas, 0.0)
        self.assertEqual(_skycoord(state).distance.unit, u.one)

        first = propagate_astrometry(
            state, "2020-01-01T00:00:00", "2020-01-03T00:00:00"
        )
        second = propagate_astrometry(
            state, "2020-01-01T00:00:00", "2020-01-03T00:00:00"
        )
        self.assertEqual(first, second)

    def test_commissioning_negative_parallax_fixture_is_tier_a_without_distance(self):
        state = build_gaia_dr2_authority(
            source_id="3139845256311078784",
            authority_catalog="gaiadr2.gaia_source",
            astrometric_params_solved=31,
            ra_deg=111.85443311300422,
            dec_deg=5.143245852939828,
            parallax_mas=-0.0871060924690222,
            pmra_mas_per_year=-0.3000247240280773,
            pmdec_mas_per_year=0.058553974743737046,
            reference_epoch_jyear=2015.5,
            radial_velocity_km_s=None,
        )
        self.assertEqual(state.authority_tier, "A")
        self.assertEqual(state.parallax_mas, -0.0871060924690222)
        self.assertEqual(_skycoord(state).distance.unit, u.one)

        first = propagate_astrometry(
            state, "2019-01-08T03:21:26.755", "2019-02-01T14:11:02.329"
        )
        second = propagate_astrometry(
            state, "2019-01-08T03:21:26.755", "2019-02-01T14:11:02.329"
        )
        self.assertEqual(first, second)

    def test_nonpositive_parallax_preserves_proper_motion_without_zero_fallback(self):
        for parallax in (0.0, -0.5):
            with self.subTest(parallax=parallax):
                moving = propagate_astrometry(
                    gaia(
                        parallax_mas=parallax,
                        pmra_mas_per_year=100.0,
                        pmdec_mas_per_year=-200.0,
                    ),
                    "2020-01-01T00:00:00",
                    "2020-01-03T00:00:00",
                )
                stationary = propagate_astrometry(
                    gaia(
                        parallax_mas=parallax,
                        pmra_mas_per_year=0.0,
                        pmdec_mas_per_year=0.0,
                    ),
                    "2020-01-01T00:00:00",
                    "2020-01-03T00:00:00",
                )
                self.assertNotEqual(moving.ra_deg, stationary.ra_deg)
                self.assertNotEqual(moving.dec_deg, stationary.dec_deg)

    def test_nonpositive_parallax_preserves_missing_and_finite_rv_provenance(self):
        for parallax in (0.0, -0.5):
            with self.subTest(parallax=parallax, radial_velocity=None):
                missing = gaia(parallax_mas=parallax, radial_velocity_km_s=None)
                self.assertIsNone(missing.radial_velocity_km_s)
                self.assertFalse(missing.radial_velocity_available)
                self.assertEqual(_skycoord(missing).distance.unit, u.one)
                self.assertEqual(
                    propagate_astrometry(
                        missing, "2020-01-01T00:00:00", "2020-01-03T00:00:00"
                    ).radial_velocity_propagation_policy,
                    missing.radial_velocity_propagation_policy,
                )

            with self.subTest(parallax=parallax, radial_velocity=25.0):
                measured = gaia(parallax_mas=parallax, radial_velocity_km_s=25.0)
                self.assertEqual(measured.radial_velocity_km_s, 25.0)
                self.assertTrue(measured.radial_velocity_available)
                self.assertEqual(_skycoord(measured).distance.unit, u.one)
                result = propagate_astrometry(
                    measured, "2020-01-01T00:00:00", "2020-01-03T00:00:00"
                )
                self.assertTrue(math.isfinite(result.ra_deg))
                self.assertTrue(math.isfinite(result.dec_deg))
                self.assertEqual(
                    result.radial_velocity_propagation_policy,
                    "measured radial velocity preserved",
                )

    def test_nonfinite_parallax_remains_rejected(self):
        for parallax in (math.nan, math.inf, -math.inf):
            with self.subTest(parallax=parallax), self.assertRaises(
                AstrometryAuthorityError
            ):
                gaia(parallax_mas=parallax)

    def test_exact_tier_a_fixture_and_missing_rv_provenance(self):
        state = gaia()
        self.assertEqual(state.authority_tier, "A")
        self.assertEqual(state.authority_catalog, "gaiadr2.gaia_source")
        self.assertEqual(state.astrometric_params_solved, 31)
        self.assertIsNone(state.radial_velocity_km_s)
        self.assertFalse(state.radial_velocity_available)
        self.assertEqual(state.proper_motion_ra_convention, "pm_ra_cosdec")

    def test_exact_frozen_kepler1606_gaia_fixture(self):
        state = build_gaia_dr2_authority(
            source_id="2105554394851020160",
            authority_catalog="gaiadr2.gaia_source",
            astrometric_params_solved=31,
            ra_deg=286.37829872679316,
            dec_deg=43.073228708446095,
            parallax_mas=1.174525602631872,
            pmra_mas_per_year=3.681705903917573,
            pmdec_mas_per_year=0.3726706446205815,
            reference_epoch_jyear=2015.5,
            radial_velocity_km_s=None,
        )
        result = propagate_astrometry(
            state, "2024-08-10T21:27:00.132", "2024-09-05T17:56:09.349"
        )
        self.assertEqual(result.midpoint.utc_isot, "2024-08-23T19:41:34.740")
        self.assertAlmostEqual(result.ra_deg, 286.3783115290539, places=10)
        self.assertAlmostEqual(result.dec_deg, 43.07322965505726, places=10)

    def test_missing_or_invalid_gaia_fields_are_rejected(self):
        invalid = (
            {"source_id": ""},
            {"source_id": "Gaia DR2 123"},
            {"authority_catalog": "I/345/gaia2"},
            {"astrometric_params_solved": 3},
            {"ra_deg": math.nan},
            {"dec_deg": math.nan},
            {"parallax_mas": math.nan},
            {"pmra_mas_per_year": math.nan},
            {"pmdec_mas_per_year": math.nan},
            {"reference_epoch_jyear": math.nan},
        )
        for change in invalid:
            with self.subTest(change=change), self.assertRaises(AstrometryAuthorityError):
                gaia(**change)

    def test_motion_signs_zero_and_both_axes(self):
        for pmra, pmdec in ((100.0, 0.0), (-100.0, 0.0), (0.0, 100.0),
                            (0.0, -100.0), (0.0, 0.0), (100.0, -200.0)):
            with self.subTest(pmra=pmra, pmdec=pmdec):
                result = propagate_astrometry(
                    gaia(pmra_mas_per_year=pmra, pmdec_mas_per_year=pmdec),
                    "2020-01-01T00:00:00", "2020-01-03T00:00:00",
                )
                self.assertTrue(math.isfinite(result.ra_deg))
                self.assertTrue(math.isfinite(result.dec_deg))

    def test_exact_midpoint_and_deterministic_propagation(self):
        midpoint = observation_midpoint(
            "2019-01-19T08:46:14.542", "2019-01-21T08:46:14.542"
        )
        self.assertEqual(midpoint.utc_isot, "2019-01-20T08:46:14.542")
        first = propagate_astrometry(gaia(), midpoint.date_obs, midpoint.date_end)
        second = propagate_astrometry(gaia(), midpoint.date_obs, midpoint.date_end)
        self.assertEqual(first, second)

    def test_frozen_gj273_authority_and_propagation(self):
        state = gj273_hipparcos2_authority()
        self.assertEqual(state.authority_tier, "B")
        self.assertEqual(state.source_id, "HIP 36208")
        result = propagate_astrometry(
            state, "2019-01-08T03:21:26.755", "2019-02-01T14:11:02.329"
        )
        self.assertAlmostEqual(result.midpoint.utc_jd, 2458503.865446088, places=8)
        self.assertAlmostEqual(result.ra_deg, 111.855124696645, places=10)
        self.assertAlmostEqual(result.dec_deg, 5.206239753666, places=10)

    def test_tier_c_is_structured_and_coordinate_use_is_rejected(self):
        state = tier_c_authority(
            source_identifier="TIC 999", reason="no authoritative astrometry"
        )
        self.assertEqual(state.authority_tier, "C")
        self.assertFalse(hasattr(state, "ra_deg"))
        with self.assertRaises(UnsupportedAstrometryError):
            propagate_astrometry(state, "2020-01-01", "2020-01-02")

    def test_projection_uses_only_propagated_world_coordinate(self):
        class Recorder:
            def world_to_pixel(self, coordinate):
                self.values = (coordinate.icrs.ra.deg, coordinate.icrs.dec.deg)
                return 3.25, 4.75

        propagated = propagate_astrometry(
            gaia(pmra_mas_per_year=0.0, pmdec_mas_per_year=0.0),
            "2016-01-01", "2016-01-03",
        )
        wcs = Recorder()
        projected = project_astrometry_to_wcs(propagated, wcs)
        self.assertEqual((projected.local_x, projected.local_y), (3.25, 4.75))
        self.assertEqual(wcs.values, (propagated.ra_deg, propagated.dec_deg))


if __name__ == "__main__":
    unittest.main()
