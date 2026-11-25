"""Unit tests for Gen5 P0 pure observables, Gate-A truth invariance, i.i.d. routing,
PixDark 1e-5 immunity, and semileptonic charm neutrino subtraction.
"""

from __future__ import annotations

import unittest

import numpy as np
import torch

from analysis.flavour.gen5.geometry_p0 import (
    N_MAX_CLUSTERS_GEN5,
    PIXEL_MIP_MEDIAN_KEV,
    SIPM_NPIX,
    load_geometry_p0,
)
from analysis.flavour.gen5.observable_router import (
    REGIME_FRONT30_OBS,
    REGIME_SCINTONLY_OBS,
    route_observable_regimes,
)
from analysis.flavour.gen5.observables_frontend import (
    digitize_and_cluster_pixels_p0,
    digitize_scint_bars_p0,
    extract_gen5_pure_observables,
    extract_spectrometer_p0,
)
from analysis.flavour.gen5.seal_and_splits import (
    PURE_OBS_KEYS,
    TRUTH_KEYS,
    verify_gen5_truth_invariance,
    verify_single_event_iid_invariance,
)
from analysis.flavour.gen5.truth_kinematics import (
    compute_bg_process_id,
    extract_neutrino_subtracted_kinematics,
)


class TestGen5TruthInvarianceAndFrontend(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.geom = load_geometry_p0()

    def _make_front30_event(self) -> dict[str, np.ndarray]:
        # Two forward tracks passing through Front30 planes 0..3 near (0, -12) mm + Scint[0..3]
        return {
            "pixel_row": np.array([4298, 4298, 4299, 4300, 4298, 4350, 4351, 4352], dtype=np.int32),
            "pixel_col": np.array([6394, 6394, 6395, 6396, 6394, 6450, 6451, 6452], dtype=np.int32),
            "pixel_layer": np.array([0, 1, 2, 3, 1, 0, 1, 2], dtype=np.int32),
            "pixel_edep_mev": np.array([0.0031, 0.0032, 0.0065, 0.0030, 0.0030, 0.0031, 0.0030, 0.0032], dtype=np.float64),  # MeV (double MIP on pl 1,2)
            "scint_panel": np.array([0, 1, 2, 6, 7], dtype=np.int32),
            "scint_is_horiz": np.array([0, 0, 0, 0, 1], dtype=np.int32),
            "scint_row": np.array([0, 0, 0, 0, 20], dtype=np.int32),
            "scint_col": np.array([12, 12, 12, 12, 0], dtype=np.int32),
            "scint_npe": np.array([500.0, 25000.0, 100000.0, 400.0, 350.0], dtype=np.float64),
            "scint_hit_time_ns": np.array([10.5, 10.6, 10.7, 11.2, 11.3], dtype=np.float64),
            # One clean in-bore track (r=20mm < 95mm) + one non-bore hit (r=120mm > 100mm)
            "faser_tracker": np.array([0, 1, 2, 0], dtype=np.int32),
            "faser_x_mm": np.array([10.0, 10.2, 10.4, 120.0], dtype=np.float64),
            "faser_y_mm": np.array([-10.0, -9.0, -10.0, -10.0], dtype=np.float64),
            "faser_z_mm": np.array([47.4, 1237.4, 2427.4, 47.4], dtype=np.float64),
        }

    def test_pure_observables_contract_and_p0_physics(self) -> None:
        raw = self._make_front30_event()
        obs = extract_gen5_pure_observables(**raw, geom=self.geom, event_seed=42)
        self.assertTrue(set(obs.keys()).issubset(PURE_OBS_KEYS))
        self.assertEqual(set(obs.keys()).intersection(TRUTH_KEYS), set())

        # Physical Z coordinate of plane 0 must be -2991.995 mm (not exported -2981.995 mm!)
        m0 = obs["pix_plane"] == 0
        self.assertTrue(np.any(m0))
        self.assertAlmostEqual(float(obs["pix_xyz_mm"][m0, 2][0]), -2991.995, places=2)
        # Double MIP conversion tag fires on >= 1.65 MIP cluster (6.5 / 3.08 = 2.11 MIP)
        self.assertTrue(np.any(obs["pix_is_double_mip"]))
        # SiPM saturation must cap at <= 14,400 PE and flag saturated bars
        self.assertLessEqual(float(np.max(obs["bar_pe_sat"])), SIPM_NPIX)
        self.assertTrue(np.any(obs["bar_is_sat"]))
        # Spectrometer splits clean in-bore track (1) from non-bore hit (1)
        self.assertEqual(obs["n_inbore_tracks"], 1)
        self.assertEqual(obs["n_nonbore_hits"], 1)
        # Front30_obs triggers cleanly
        self.assertTrue(obs["has_front30_obs"])
        self.assertEqual(obs["regime_obs_id"], REGIME_FRONT30_OBS)

    def test_4096_cluster_cap_and_axis_priority(self) -> None:
        rng = np.random.default_rng(7)
        n = 5500
        # Spread hits across planes 0..11; plane 0 hits near center must survive cap
        layers = rng.integers(0, 12, size=n, dtype=np.int32)
        rows = rng.integers(0, self.geom.ny, size=n, dtype=np.int32)
        cols = rng.integers(0, self.geom.nx, size=n, dtype=np.int32)
        edep = np.full(n, PIXEL_MIP_MEDIAN_KEV * 1e-3, dtype=np.float64)
        pix = digitize_and_cluster_pixels_p0(
            rows, cols, layers, edep, self.geom, max_clusters=N_MAX_CLUSTERS_GEN5, event_seed=7
        )
        self.assertGreater(pix["n_raw_clusters"], N_MAX_CLUSTERS_GEN5)
        self.assertEqual(pix["n_kept_clusters"], N_MAX_CLUSTERS_GEN5)
        # Front30 planes (0..5) must be preferentially retained over distant rear hits
        n_front_raw = int(np.sum(layers <= 5))
        n_front_kept = int(np.sum(pix["pix_plane"] <= 5))
        self.assertGreaterEqual(n_front_kept, min(n_front_raw, N_MAX_CLUSTERS_GEN5) - 20)

    def test_scint_zero_npe_timing_filter_and_sub3pe_mask(self) -> None:
        sc = digitize_scint_bars_p0(
            panel_id=np.array([0, 0, 1], dtype=np.int32),
            is_horiz=np.array([0, 0, 0], dtype=np.int32),
            row_id=np.array([0, 0, 0], dtype=np.int32),
            col_id=np.array([5, 6, 7], dtype=np.int32),
            npe_raw=np.array([0.0, 2.0, 10.0], dtype=np.float64),
            hit_time_ns=np.array([1.0, 12.0, 15.0], dtype=np.float64),
            geom=self.geom,
        )
        # Bar with npe_raw=0 must be dropped; bar with 2 PE kept with NaN time; bar with 10 PE gets 1st-PE walk
        self.assertEqual(len(sc["bar_station"]), 2)
        self.assertTrue(np.isnan(sc["bar_time_ns"][0]))
        self.assertAlmostEqual(float(sc["bar_time_ns"][1]), 15.0 - 2.1 / 10.0, places=4)

    def test_gate_a_truth_and_iid_invariance_on_real_chunk000(self) -> None:
        import uproot

        p = "/eos/project-f/fasersim-bonn/public/pinpoint/data/10087/10087_000.root"
        with uproot.open(p) as f:
            ev = f["event"].arrays(["initX", "initY", "initZ", "initE", "tgtZ"], entry_stop=8, library="np")
            ph = f["Hits/pixelHits"].arrays(["edep", "layerID", "rowID", "colID"], entry_stop=8, library="np")
            sh = f["Hits/scintHits"].arrays(["panelID", "isHorizontal", "rowID", "colID", "nPE", "hitTime"], entry_stop=8, library="np")
            fh = f["Hits/faserHits"].arrays(["trackerID", "x", "y", "z"], entry_stop=8, library="np")

        routes = []
        globals_f = []
        for i in range(8):
            obs = extract_gen5_pure_observables(
                pixel_row=ph["rowID"][i],
                pixel_col=ph["colID"][i],
                pixel_layer=ph["layerID"][i],
                pixel_edep_mev=ph["edep"][i],
                scint_panel=sh["panelID"][i],
                scint_is_horiz=sh["isHorizontal"][i],
                scint_row=sh["rowID"][i],
                scint_col=sh["colID"][i],
                scint_npe=sh["nPE"][i],
                scint_hit_time_ns=sh["hitTime"][i],
                faser_tracker=fh["trackerID"][i],
                faser_x_mm=fh["x"][i],
                faser_y_mm=fh["y"][i],
                faser_z_mm=fh["z"][i],
                geom=self.geom,
                event_seed=100 + i,
            )
            routes.append(obs["o_route"])
            globals_f.append(obs["global_obs_feat"])

        batch = {
            "o_route": torch.from_numpy(np.stack(routes, axis=0)),
            "global_obs_feat": torch.from_numpy(np.stack(globals_f, axis=0)),
            "vertex_xyz_mm": torch.from_numpy(
                np.stack([ev["initX"], ev["initY"], ev["initZ"]], axis=1).astype(np.float32)
            ),
            "tgtZ": torch.from_numpy(ev["tgtZ"].astype(np.int64)),
            "energy_nu_GeV": torch.from_numpy(ev["initE"].astype(np.float32)),
        }
        router_fn = lambda b: torch.cat([b["o_route"], b["global_obs_feat"]], dim=-1)
        res_t = verify_gen5_truth_invariance(router_fn, batch, atol=0.0)
        res_i = verify_single_event_iid_invariance(router_fn, batch, atol=1e-6)
        self.assertEqual(res_t["max_abs_diff"], 0.0)
        self.assertTrue(res_i["passed"])

    def test_pixdark_1e5_immunity_on_scintonly_events(self) -> None:
        # Pure Fortune ScintOnly event (activity starts at Fortune station 10 -> zero Front30 scint!)
        sc = digitize_scint_bars_p0(
            panel_id=np.array([10, 11, 12, 13], dtype=np.int32),
            is_horiz=np.array([0, 1, 0, 1], dtype=np.int32),
            row_id=np.array([0, 20, 0, 20], dtype=np.int32),
            col_id=np.array([20, 0, 20, 0], dtype=np.int32),
            npe_raw=np.array([5000.0, 4800.0, 6000.0, 5500.0], dtype=np.float64),
            hit_time_ns=np.array([12.0, 12.1, 12.2, 12.3], dtype=np.float64),
            geom=self.geom,
        )
        sp = extract_spectrometer_p0(
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )
        for seed in range(25):
            pix = digitize_and_cluster_pixels_p0(
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.float64),
                self.geom,
                event_seed=seed,
                inject_dark_rate=1e-5,
            )
            rt = route_observable_regimes(pix, sc, sp, self.geom)
            self.assertFalse(rt["has_front30_obs"])
            self.assertEqual(rt["regime_obs_id"], REGIME_SCINTONLY_OBS)

    def test_semileptonic_charm_neutrino_subtraction_and_bg_proc_ids(self) -> None:
        # Prompt mu- CC + D+ hadron decaying semileptonically (producing a 1.8 GeV pT nu_e!)
        kin_no_sub = extract_neutrino_subtracted_kinematics(
            prim_pdg=np.array([13, 411, 211], dtype=np.int64),
            prim_px=np.array([2.0, -1.5, -0.5], dtype=np.float64),
            prim_py=np.array([0.0, 0.2, -0.2], dtype=np.float64),
            prim_pz=np.array([200.0, 80.0, 40.0], dtype=np.float64),
            prim_e=np.array([200.01, 80.03, 40.01], dtype=np.float64),
            fsl_pdg=13,
        )
        kin_sub = extract_neutrino_subtracted_kinematics(
            prim_pdg=np.array([13, 411, 211], dtype=np.int64),
            prim_px=np.array([2.0, -1.5, -0.5], dtype=np.float64),
            prim_py=np.array([0.0, 0.2, -0.2], dtype=np.float64),
            prim_pz=np.array([200.0, 80.0, 40.0], dtype=np.float64),
            prim_e=np.array([200.01, 80.03, 40.01], dtype=np.float64),
            charm_pdg=np.array([-11, 12, -321], dtype=np.int64),
            charm_px=np.array([-0.3, -1.8, 0.6], dtype=np.float64),
            charm_py=np.array([0.1, 0.0, 0.1], dtype=np.float64),
            charm_pz=np.array([20.0, 35.0, 25.0], dtype=np.float64),
            fsl_pdg=13,
        )
        self.assertAlmostEqual(kin_no_sub["true_pt_miss_gev"], 0.0, places=5)
        self.assertTrue(kin_sub["has_semilep_charm_nu"])
        self.assertAlmostEqual(kin_sub["true_pt_miss_gev"], 1.8, places=4)
        self.assertAlmostEqual(kin_sub["true_pz_vis_gev"], 320.0 - 35.0, places=4)

        # 5 non-empty bg process IDs
        self.assertEqual(compute_bg_process_id(0, False), 0)
        self.assertEqual(compute_bg_process_id(0, True), 1)
        self.assertEqual(compute_bg_process_id(1, False), 2)
        self.assertEqual(compute_bg_process_id(1, True), 3)
        self.assertEqual(compute_bg_process_id(3, False), 4)
        self.assertEqual(compute_bg_process_id(2, False), -1)


if __name__ == "__main__":
    unittest.main()
