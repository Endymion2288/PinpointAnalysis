"""Unit tests for Gen5 P0 provenance-gated geometry & physical readout contract."""

from __future__ import annotations

import copy
import unittest

import numpy as np

from analysis.flavour.gen5.geometry_p0 import (
    BC408_TAU_SCINT_NS,
    IN_BORE_R_MAX_MM,
    NON_BORE_R_MIN_MM,
    PINPOINT_SCINT_PANELS,
    PINPOINT_W_BACK_INDICES,
    PROVENANCE_48A9E3D,
    PROVENANCE_DBBDB51,
    S_FRONT,
    S_INTER,
    classify_spectrometer_radial_zone,
    highland_mcs_sigma_rad,
    load_geometry_p0,
    scint_time_walk_1st_pe_ns,
)


class TestGen5GeometryP0(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.geom = load_geometry_p0()

    def test_dbbdb51_provenance_and_exact_physical_z_coordinates(self) -> None:
        g = self.geom
        self.assertEqual(g.provenance, PROVENANCE_DBBDB51)
        # Verified physical Geant4 dbbdb51 positions in Block 0:
        self.assertAlmostEqual(float(g.pixel_z_mm[0]), -2991.995, places=3)
        self.assertAlmostEqual(float(g.tungsten_z_mm[0]), -2984.490, places=3)
        self.assertAlmostEqual(float(g.scint_panel_z_mm[0]), -2979.490, places=3)
        self.assertAlmostEqual(float(g.tungsten_z_mm[1]), -2974.490, places=3)
        # Exported TTree values preserved for auditability
        self.assertAlmostEqual(float(g.pixel_z_exported_mm[0]), -2981.995, places=3)
        self.assertAlmostEqual(float(g.scint_panel_z_exported_mm[0]), -2995.500, places=3)
        # Every one of the 12 PinpointBlocks has Scint_V strictly +12.505 mm downstream of Si
        dz_sc_si = g.scint_panel_z_mm[list(PINPOINT_SCINT_PANELS)] - g.pixel_z_mm[:12]
        np.testing.assert_allclose(dz_sc_si, 12.505, atol=1e-3)
        # Every one of the 12 PinpointBlocks has W_back strictly +7.505 mm downstream of Si
        dz_w_si = g.tungsten_z_mm[list(PINPOINT_W_BACK_INDICES)] - g.pixel_z_mm[:12]
        np.testing.assert_allclose(dz_w_si, 7.505, atol=1e-3)
        # IPT planes [12..14] must remain unchanged
        np.testing.assert_allclose(g.pixel_z_mm[12:15], g.pixel_z_exported_mm[12:15], atol=1e-6)

    def test_causal_54_stations_and_zero_fortune_mispairing(self) -> None:
        g = self.geom
        self.assertEqual(g.n_stations, 54)
        self.assertEqual(g.n_doublets, 42)
        self.assertEqual(tuple(g.pinpoint_scint_stations.tolist()), S_FRONT + S_INTER)
        # All 6 Fortune-end H panels (17, 30, 43, 56, 69, 82) pair with their preceding V partner
        for h_panel in (17, 30, 43, 56, 69, 82):
            v_panel = h_panel - 1
            self.assertEqual(int(g.panel_to_station[h_panel]), int(g.panel_to_station[v_panel]))
            self.assertEqual(int(g.panel_to_view[v_panel]), 0)
            self.assertEqual(int(g.panel_to_view[h_panel]), 1)
            dz = float(g.scint_panel_z_mm[h_panel] - g.scint_panel_z_mm[v_panel])
            self.assertGreater(dz, 0.0)
            self.assertLessEqual(dz, 15.0)
        # Station Z must be strictly monotonically increasing
        self.assertTrue(np.all(np.diff(g.station_z_mm) > 0.0))

    def test_material_budget_and_x0_monotonicity(self) -> None:
        g = self.geom
        self.assertEqual(len(g.tungsten_z_mm), 108)
        self.assertTrue(np.all(np.diff(g.x0_knots_val) >= 0.0))
        # Total X0 ~ 156.45 (108 * 5mm W = 154.11 X0 + Al/Scint/Si)
        self.assertGreater(g.total_x0, 154.0)
        self.assertLess(g.total_x0, 160.0)
        # Single 5 mm W plate = 1.427 X0 -> 1 GeV Highland MCS ~ 16.2 mrad
        theta_1gev = highland_mcs_sigma_rad(1.0, 5.0 / 3.504)
        self.assertAlmostEqual(theta_1gev, 0.01645, delta=0.001)

    def test_first_pe_time_walk_and_spectrometer_radial_zones(self) -> None:
        self.assertAlmostEqual(scint_time_walk_1st_pe_ns(3.0), BC408_TAU_SCINT_NS / 3.0, places=6)
        self.assertAlmostEqual(scint_time_walk_1st_pe_ns(1.0), BC408_TAU_SCINT_NS / 3.0, places=6)
        self.assertAlmostEqual(scint_time_walk_1st_pe_ns(100.0), BC408_TAU_SCINT_NS / 100.0, places=6)

        # Bore center is (0, -10) mm; IN_BORE < 95 mm, guard [95, 100], NON_BORE > 100 mm
        self.assertEqual(classify_spectrometer_radial_zone(0.0, -10.0), 1)
        self.assertEqual(classify_spectrometer_radial_zone(IN_BORE_R_MAX_MM - 0.1, -10.0), 1)
        self.assertEqual(classify_spectrometer_radial_zone(97.5, -10.0), 0)
        self.assertEqual(classify_spectrometer_radial_zone(NON_BORE_R_MIN_MM + 0.1, -10.0), -1)

    def test_true_geometric_region_id_scalar_and_vector(self) -> None:
        g = self.geom
        # Scalar tests across all 4 true regions
        self.assertEqual(g.true_geometric_region_id(0.0, -12.0, -2950.0), 0)  # Front30
        self.assertEqual(g.true_geometric_region_id(0.0, -12.0, -2685.0), 1)  # Interm150_PPBlk
        self.assertEqual(g.true_geometric_region_id(0.0, -12.0, -2750.0), 2)  # Fortune_ScintOnly
        self.assertEqual(g.true_geometric_region_id(200.0, -12.0, -2950.0), 3)  # OuterW_NoSiXY
        # Vectorized test matches scalar results identically
        xs = np.array([0.0, 0.0, 0.0, 200.0])
        ys = np.array([-12.0, -12.0, -12.0, -12.0])
        zs = np.array([-2950.0, -2685.0, -2750.0, -2950.0])
        np.testing.assert_array_equal(g.true_geometric_region_id(xs, ys, zs), np.array([0, 1, 2, 3]))

    def test_48a9e3d_identity_shift_auto_detection(self) -> None:
        # Simulate a future 48a9e3d JSON whose exported Z is already physical (Si[0] < Scint_V[0])
        import json, tempfile
        raw = copy.deepcopy(self.geom.raw_geometry)
        raw["pixel_Zpos"] = self.geom.pixel_z_mm.tolist()
        raw["scint_Zpos"] = self.geom.scint_panel_z_mm.tolist()
        raw["tungsten_Zpos"] = self.geom.tungsten_z_mm.tolist()
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=True) as tf:
            json.dump(raw, tf)
            tf.flush()
            g48 = load_geometry_p0(tf.name, provenance="auto")
            self.assertEqual(g48.provenance, PROVENANCE_48A9E3D)
            np.testing.assert_allclose(g48.pixel_z_mm, self.geom.pixel_z_mm, atol=1e-6)
            np.testing.assert_allclose(g48.scint_panel_z_mm, self.geom.scint_panel_z_mm, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
