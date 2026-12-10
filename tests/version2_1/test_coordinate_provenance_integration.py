from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from photometric_contamination.aperture_integration import (  # noqa: E402
    ApertureIntegrationInput,
    integrate_aperture,
)
from photometric_contamination.contamination_engine import (  # noqa: E402
    BRIGHTNESS_REFERENCE_RULE,
    SUMMATION_RULE,
    ContaminationEngineInput,
    IntegratedSource,
    SceneMetadataMismatchError,
    SourceBrightness,
    combine_stellar_aperture_contributions,
)
from photometric_contamination.phase_selection import (  # noqa: E402
    detector_phase_selection,
    place_policy_m_prf,
)
from photometric_contamination.version2_1_integration import (  # noqa: E402
    SHARED_COORDINATE_CONVENTION,
    SourceSpecificPlacementProvenance,
    place_policy_m_scene_source,
)


class CoordinateProvenanceIntegrationTests(unittest.TestCase):
    OUTPUT_ORIGIN = (1855, 1105)
    OUTPUT_SHAPE = (40, 40)

    def provenance(self, identifier, selection, *, tier="A"):
        return SourceSpecificPlacementProvenance(
            source_identifier=identifier,
            authority_tier=tier,
            astrometric_source_identity=f"authority-{identifier}",
            reference_epoch_jyear=2015.5,
            preserved_parallax_mas=-0.0871060924690222,
            physical_distance_used=False,
            reference_ra_deg=111.85,
            reference_dec_deg=5.14,
            propagated_ra_deg=111.86,
            propagated_dec_deg=5.13,
            local_x=selection.source_detector_column - 1000.0,
            local_y=selection.source_detector_row - 1800.0,
            astrometric_displacement_pixels=3.4,
            policy_m_selection=selection,
            detector_interpolation_weights=(1.0, 0.0, 0.0, 0.0),
            detector_contributing_coordinates=(
                (1536.0, 1069.0),
                (1536.0, 1580.0),
                (2048.0, 1069.0),
                (2048.0, 1580.0),
            ),
            detector_source_paths=tuple(
                Path(f"grid-{index}.fits") for index in range(4)
            ),
            astrometric_provenance="synthetic exact authority at observation midpoint",
        )

    def place(self, identifier, coordinate, flux, *, convention=None):
        selection = detector_phase_selection(*coordinate)
        prf = np.zeros((13, 13), dtype=np.float64)
        prf[6, 6] = flux
        values = dict(
            prf_array=prf,
            selection=selection,
            source_provenance=self.provenance(identifier, selection),
            output_origin_row=self.OUTPUT_ORIGIN[0],
            output_origin_column=self.OUTPUT_ORIGIN[1],
            output_shape=self.OUTPUT_SHAPE,
            destination_domain="output",
            camera=1,
            ccd=2,
            model_start_sector=4,
            version="UPDATED_2.0",
            nsamp=9,
            prf_resolution=1 / 9,
            detector_interpolation_weights=(1.0,),
            detector_contributing_coordinates=((2048.0, 1069.0),),
            detector_source_paths=(Path("grid.fits"),),
        )
        if convention is not None:
            values["coordinate_convention"] = convention
        return place_policy_m_scene_source(**values)

    def integrate(self, scene_placement, identifier, role):
        placement = scene_placement.policy_m_placement.placement
        mask = np.ones(self.OUTPUT_SHAPE, dtype=bool)
        return integrate_aperture(ApertureIntegrationInput(
            placement_result=placement,
            placed_source_array=placement.output_array,
            placed_origin_row=self.OUTPUT_ORIGIN[0],
            placed_origin_column=self.OUTPUT_ORIGIN[1],
            placed_output_shape=self.OUTPUT_SHAPE,
            aperture_mask=mask,
            aperture_origin_row=self.OUTPUT_ORIGIN[0],
            aperture_origin_column=self.OUTPUT_ORIGIN[1],
            aperture_shape=self.OUTPUT_SHAPE,
            aperture_representation="boolean",
            aperture_source="synthetic-shared-aperture",
            aperture_type="custom_binary",
            mask_selection_rule="True",
            source_identifier=identifier,
            source_role=role,
            camera=1,
            ccd=2,
            sector=7,
            product_type="SPOC TPF",
            cadence_type="120-second",
            exposure_time_seconds=120.0,
            tic_id=None,
            product_identifier="synthetic-product",
            file_version="synthetic-v1",
            pipeline_version="spoc-synthetic",
            data_release=99,
        ))

    def source(self, scene_placement, identifier, role, magnitude):
        result = self.integrate(scene_placement, identifier, role)
        return IntegratedSource(
            brightness=SourceBrightness(
                source_identifier=identifier,
                source_role=role,
                tic_id=None,
                gaia_source_id=None,
                catalog_name="synthetic-catalog",
                catalog_version="frozen-fixture-1",
                catalog_source_identifier=identifier,
                tess_magnitude=magnitude,
                tess_magnitude_uncertainty=None,
                magnitude_system="TESS",
                magnitude_field="Tmag",
                magnitude_provenance="synthetic fixed magnitude",
                tess_magnitude_is_estimated=False,
            ),
            aperture_result=result,
            saturation_status=False,
            prf_model_applicability="applicable",
            prf_model_applicability_provenance="synthetic supported fixture",
        )

    def request(self, target, neighbors):
        return ContaminationEngineInput(
            target=target,
            neighbors=tuple(neighbors),
            camera=1,
            ccd=2,
            sector=7,
            aperture_source="synthetic-shared-aperture",
            aperture_product_identifier="synthetic-product",
            product_type="SPOC TPF",
            cadence_type="120-second",
            exposure_time_seconds=120.0,
            pipeline_version="spoc-synthetic",
            data_release=99,
            catalog_name="synthetic-catalog",
            catalog_version="frozen-fixture-1",
            scene_selection_provenance="synthetic Version 2.1 integration fixture",
            brightness_reference_rule=BRIGHTNESS_REFERENCE_RULE,
            summation_rule=SUMMATION_RULE,
            scientific_method_version="Version 2.1 integration regression",
        )

    def test_actual_gj273_trigger_shape_accepts_distinct_placements(self):
        target_placement = self.place(
            "GJ 273", (1866.8112424882925, 1124.714177546058), 0.8
        )
        neighbor_placement = self.place(
            "TIC 318686751", (1876.7177702713589, 1118.6019359709521), 0.2
        )
        target = self.source(target_placement, "GJ 273", "target", 10.0)
        neighbor = self.source(
            neighbor_placement, "TIC 318686751", "neighbor", 11.0
        )
        result = combine_stellar_aperture_contributions(
            self.request(target, (neighbor,))
        )
        self.assertGreater(result.modeled_total_stellar_aperture_flux_in_target_reference_units, 0.8)
        self.assertNotEqual(
            target_placement.source_provenance.policy_m_selection.source_detector_row,
            neighbor_placement.source_provenance.policy_m_selection.source_detector_row,
        )
        self.assertEqual(
            target.aperture_result.placement_provenance.placement_input.coordinate_provenance,
            neighbor.aperture_result.placement_provenance.placement_input.coordinate_provenance,
        )

    def test_genuinely_different_shared_conventions_remain_rejected(self):
        target_placement = self.place("target", (1866.2, 1124.3), 0.8)
        neighbor_placement = self.place(
            "neighbor",
            (1876.8, 1118.6),
            0.2,
            convention="deliberately different detector-coordinate convention",
        )
        target = self.source(target_placement, "target", "target", 10.0)
        neighbor = self.source(neighbor_placement, "neighbor", "neighbor", 11.0)
        with self.assertRaises(SceneMetadataMismatchError):
            combine_stellar_aperture_contributions(
                self.request(target, (neighbor,))
            )

    def test_source_specific_provenance_is_retained_structurally(self):
        placement = self.place("source", (1866.99, 1124.61), 0.8)
        source = placement.source_provenance
        selection = source.policy_m_selection
        self.assertEqual(source.source_identifier, "source")
        self.assertEqual(source.authority_tier, "A")
        self.assertEqual(source.astrometric_source_identity, "authority-source")
        self.assertEqual(source.reference_epoch_jyear, 2015.5)
        self.assertEqual(source.preserved_parallax_mas, -0.0871060924690222)
        self.assertFalse(source.physical_distance_used)
        self.assertEqual((source.reference_ra_deg, source.reference_dec_deg), (111.85, 5.14))
        self.assertEqual((source.propagated_ra_deg, source.propagated_dec_deg), (111.86, 5.13))
        self.assertEqual((source.local_x, source.local_y), (124.6099999999999, 66.99000000000001))
        self.assertEqual(source.astrometric_displacement_pixels, 3.4)
        self.assertEqual(source.astrometric_provenance, "synthetic exact authority at observation midpoint")
        self.assertEqual(selection.source_detector_row, 1866.99)
        self.assertEqual(selection.source_detector_column, 1124.61)
        self.assertEqual(selection.base_anchor_row, 1866)
        self.assertEqual(selection.effective_anchor_row, 1867)
        self.assertEqual(selection.row.rounded_sample, 9)
        self.assertTrue(selection.row.periodic_completion)
        self.assertEqual(source.detector_interpolation_weights, (1.0, 0.0, 0.0, 0.0))
        self.assertEqual(len(source.detector_contributing_coordinates), 4)
        self.assertEqual(len(source.detector_source_paths), 4)
        self.assertEqual(
            placement.policy_m_placement.placement.full_virtual_support_bounds,
            (1861, 1873, 1118, 1130),
        )
        self.assertEqual(
            placement.policy_m_placement.placement.placement_input.coordinate_provenance,
            SHARED_COORDINATE_CONVENTION,
        )

    def test_adapter_changes_only_shared_coordinate_metadata(self):
        selection = detector_phase_selection(1866.99, 1124.61)
        prf = np.arange(169, dtype=np.float64).reshape(13, 13) - 20.0
        common = dict(
            prf_array=prf,
            selection=selection,
            output_origin_row=self.OUTPUT_ORIGIN[0],
            output_origin_column=self.OUTPUT_ORIGIN[1],
            output_shape=self.OUTPUT_SHAPE,
            destination_domain="output",
            camera=1,
            ccd=2,
            model_start_sector=4,
            version="UPDATED_2.0",
            nsamp=9,
            prf_resolution=1 / 9,
            detector_interpolation_weights=(1.0,),
            detector_contributing_coordinates=((2048.0, 1069.0),),
            detector_source_paths=(Path("grid.fits"),),
        )
        raw = place_policy_m_prf(
            coordinate_provenance=SHARED_COORDINATE_CONVENTION,
            **common,
        )
        adapted = place_policy_m_scene_source(
            source_provenance=self.provenance("source", selection),
            **common,
        ).policy_m_placement
        self.assertEqual(raw.selection, adapted.selection)
        self.assertTrue(np.array_equal(raw.placement.output_array, adapted.placement.output_array))
        self.assertEqual(raw.placement.complete_flux_sum, adapted.placement.complete_flux_sum)
        self.assertEqual(raw.placement.placed_flux_sum, adapted.placement.placed_flux_sum)
        self.assertEqual(raw.placement.omitted_flux_sum, adapted.placement.omitted_flux_sum)
        self.assertEqual(
            raw.placement.full_virtual_support_bounds,
            adapted.placement.full_virtual_support_bounds,
        )
        self.assertNotEqual(
            raw.placement.placement_input.coordinate_provenance,
            adapted.placement.placement_input.coordinate_provenance,
        )

    def test_three_source_synthetic_pipeline_is_deterministic_and_exact(self):
        placements = (
            self.place("target", (1866.20, 1124.30), 0.8),
            self.place("neighbor-1", (1870.99, 1118.20), 0.2),
            self.place("neighbor-2", (1860.60, 1130.70), 0.1),
        )
        target = self.source(placements[0], "target", "target", 10.0)
        neighbors = (
            self.source(placements[1], "neighbor-1", "neighbor", 11.0),
            self.source(placements[2], "neighbor-2", "neighbor", 12.0),
        )
        first = combine_stellar_aperture_contributions(
            self.request(target, neighbors)
        )
        second = combine_stellar_aperture_contributions(
            self.request(target, tuple(reversed(neighbors)))
        )
        expected_neighbor = math.fsum((
            0.2 * 10.0 ** -0.4,
            0.1 * 10.0 ** -0.8,
        ))
        self.assertEqual(first.modeled_target_aperture_flux_in_target_reference_units, 0.8)
        self.assertEqual(first.modeled_summed_neighbor_aperture_flux_in_target_reference_units, expected_neighbor)
        self.assertEqual(first, second)
        self.assertEqual(
            len({
                item.policy_m_placement.placement.placement_input.coordinate_provenance
                for item in placements
            }),
            1,
        )
        self.assertEqual(
            len({
                (item.source_provenance.policy_m_selection.effective_anchor_row,
                 item.source_provenance.policy_m_selection.effective_anchor_column)
                for item in placements
            }),
            3,
        )

    def test_uncorrected_source_specific_convention_strings_reproduce_failure(self):
        target_selection = detector_phase_selection(1866.2, 1124.3)
        neighbor_selection = detector_phase_selection(1876.8, 1118.6)
        prf = np.zeros((13, 13), dtype=np.float64)
        prf[6, 6] = 0.5
        common = dict(
            prf_array=prf,
            output_origin_row=self.OUTPUT_ORIGIN[0],
            output_origin_column=self.OUTPUT_ORIGIN[1],
            output_shape=self.OUTPUT_SHAPE,
            destination_domain="output",
            camera=1,
            ccd=2,
            model_start_sector=4,
            version="UPDATED_2.0",
            nsamp=9,
            prf_resolution=1 / 9,
            detector_interpolation_weights=(1.0,),
            detector_contributing_coordinates=((2048.0, 1069.0),),
            detector_source_paths=(Path("grid.fits"),),
            coordinate_provenance=SHARED_COORDINATE_CONVENTION,
        )
        raw_target = place_policy_m_prf(selection=target_selection, **common)
        raw_neighbor = place_policy_m_prf(selection=neighbor_selection, **common)
        target_wrapper = type("Wrapper", (), {
            "policy_m_placement": raw_target,
            "source_provenance": self.provenance("target", target_selection),
        })()
        neighbor_wrapper = type("Wrapper", (), {
            "policy_m_placement": raw_neighbor,
            "source_provenance": self.provenance("neighbor", neighbor_selection),
        })()
        target = self.source(target_wrapper, "target", "target", 10.0)
        neighbor = self.source(neighbor_wrapper, "neighbor", "neighbor", 11.0)
        with self.assertRaises(SceneMetadataMismatchError):
            combine_stellar_aperture_contributions(
                self.request(target, (neighbor,))
            )


if __name__ == "__main__":
    unittest.main()
