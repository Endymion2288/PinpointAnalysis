"""Unit & integration tests for Gen5 C++/ROOT RDataFrame + Polars CSR cache pipeline.

Verifies:
  1. Hard C++ & Python blinding guard (`r <= 15`, `r == 15` holdout lock, `r >= 16` blocked).
  2. Exact P0 `dbbdb51` coordinates (`z_Si[0] == -2991.995`, `z_ScintV[0] == -2979.490`),
     `4096`-cluster cap, `14400 PE` SiPM saturation, `<3 PE` timing mask, and numerical
     consistency with `observables_frontend.py`, `observable_router.py`, and `truth_kinematics.py`.
  3. Zero truth columns in `r == 14` (`pure_ssl_index.parquet`) and `chmod 444` read-only lock
     on `r == 15` (`dev_holdout_index.parquet`).
  4. Consolidated CSR shard shapes, `indptr` integrity, and Horvitz-Thompson weight unbiasedness
     (`< 1e-4` relative error) & Kish `N_eff`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import unittest

import numpy as np
import polars as pl
import uproot

from analysis.flavour.gen5.build_csr_cache_rdf import (
    DEFAULT_LIB_PATH,
    PURE_SSL_OBS_COLS,
    TRUTH_INDEX_COLS,
    build_geom_c,
    compile_or_load_rdf_lib,
    events_struct_to_polars,
    extract_chunk_via_rdf,
    reconstruct_pix_xyz_mm,
)
from analysis.flavour.gen5.geometry_p0 import (
    N_MAX_CLUSTERS_GEN5,
    SIPM_NPIX,
    load_geometry_p0,
)
from analysis.flavour.gen5.observables_frontend import extract_gen5_pure_observables
from analysis.flavour.gen5.seal_and_splits import (
    DEFAULT_MC8588_DATA_ROOT,
    GEN5_CACHE_ROOT,
    Gen5SealAuditGuard,
    SealViolationError,
    TRUTH_KEYS,
    kish_neff,
    validate_ht_unbiasedness,
)
from analysis.flavour.gen5.truth_kinematics import extract_gen5_truth_sidecar


class TestGen5CSRCache(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.geom = load_geometry_p0()
        cls.geom_c = build_geom_c(cls.geom)
        cls.lib = compile_or_load_rdf_lib(DEFAULT_LIB_PATH, n_threads=4)

    def test_01_blinding_guard_blocks_sealed_and_holdout(self) -> None:
        for bad in (
            DEFAULT_MC8588_DATA_ROOT / "10085" / "10085_016.root",
            DEFAULT_MC8588_DATA_ROOT / "10086" / "10086_017.root",
            DEFAULT_MC8588_DATA_ROOT / "10087" / "10087_018.root",
            DEFAULT_MC8588_DATA_ROOT / "10088" / "10088_019.root",
            DEFAULT_MC8588_DATA_ROOT / "10081" / "10081_000.root",
            Path("/eos/home-x/xcheng/sealed_truth_meta/fake.root"),
        ):
            with self.assertRaises(SealViolationError):
                extract_chunk_via_rdf(bad, self.lib, self.geom_c, allow_holdout=True)

        # r == 15 holdout must be blocked unless allow_holdout=True
        ho = DEFAULT_MC8588_DATA_ROOT / "10085" / "10085_015.root"
        with self.assertRaises(SealViolationError):
            extract_chunk_via_rdf(ho, self.lib, self.geom_c, allow_holdout=False)

    def test_02_rdf_matches_python_frontend_router_and_truth(self) -> None:
        sample_eids = list(range(12))
        for ds in ("10085", "10087"):
            root_p = DEFAULT_MC8588_DATA_ROOT / ds / f"{ds}_000.root"
            with Gen5SealAuditGuard(allow_untouched_holdout=False) as guard:
                rdf_out = extract_chunk_via_rdf(
                    root_p,
                    self.lib,
                    self.geom_c,
                    extract_truth=True,
                    store_csr=True,
                    store_csr_truth=True,
                    selected_evt_ids=sample_eids,
                )
                self.assertEqual(len(guard.violations), 0)

            ev = rdf_out["events"]
            self.assertEqual(len(ev), len(sample_eids))

            # Verify P0 coordinates & CSR invariants
            self.assertAlmostEqual(float(self.geom.pixel_z_mm[0]), -2991.995, places=3)
            self.assertAlmostEqual(float(self.geom.scint_panel_z_mm[0]), -2979.490, places=3)
            pix_xyz = reconstruct_pix_xyz_mm(
                rdf_out["pix_plane"], rdf_out["pix_row_q"], rdf_out["pix_col_q"], self.geom
            )
            if len(pix_xyz) > 0:
                m_pl0 = rdf_out["pix_plane"] == 0
                if np.any(m_pl0):
                    np.testing.assert_allclose(pix_xyz[m_pl0, 2], -2991.995, atol=1e-3)
            self.assertTrue(np.all(ev["n_kept_clusters"] <= N_MAX_CLUSTERS_GEN5))
            if len(rdf_out["bar_pe_sat"]) > 0:
                self.assertTrue(np.all(rdf_out["bar_pe_sat"] <= int(SIPM_NPIX)))
                low_pe = rdf_out["bar_pe_sat"] < 3
                if np.any(low_pe):
                    self.assertTrue(np.all(rdf_out["bar_time_ns"][low_pe] < 0.0))

            # Cross-check exact consistency against @det-phys Python contracts on same events
            with uproot.open(root_p) as f:
                ph = f["Hits/pixelHits"].arrays(["rowID", "colID", "layerID", "edep"], entry_stop=12, library="np")
                sh = f["Hits/scintHits"].arrays(
                    ["panelID", "isHorizontal", "rowID", "colID", "nPE", "hitTime"], entry_stop=12, library="np"
                )
                fh = f["Hits/faserHits"].arrays(["trackerID", "x", "y", "z"], entry_stop=12, library="np")
                ev_t = f["event"].arrays(
                    ["evtID", "initE", "initX", "initY", "initZ", "fslPDG", "tgtZ"], entry_stop=12, library="np"
                )
                pr_t = f["primaries"].arrays(["evtID", "PDG", "Px", "Py", "Pz", "E"], cut="evtID < 12", library="np")
                tau_t = f["tau"].arrays(["evtID", "PDG", "Px", "Py", "Pz"], cut="evtID < 12", library="np")
                ch_t = f["charm"].arrays(["evtID", "PDG", "Px", "Py", "Pz"], cut="evtID < 12", library="np")

            for i in sample_eids:
                py_obs = extract_gen5_pure_observables(
                    pixel_row=ph["rowID"][i],
                    pixel_col=ph["colID"][i],
                    pixel_layer=ph["layerID"][i],
                    pixel_edep_mev=np.asarray(ph["edep"][i], dtype=np.float64),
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
                    event_seed=i,
                )
                # Deterministic scintillator, spectrometer, and routing agreement
                self.assertEqual(int(ev["first_scint_station"][i]), int(py_obs["first_scint_station"]))
                self.assertEqual(int(ev["n_inbore_tracks"][i]), int(py_obs["n_inbore_tracks"]))
                self.assertEqual(bool(ev["has_inbore_muon_obs"][i]), bool(py_obs["has_inbore_muon_obs"]))
                self.assertEqual(bool(ev["has_front30_obs"][i]), bool(py_obs["has_front30_obs"]))
                self.assertEqual(int(ev["regime_obs_id"][i]), int(py_obs["regime_obs_id"]))

                # Truth kinematics exact agreement (neutrino-subtracted charm!)
                eid_val = int(ev_t["evtID"][i])
                mp = pr_t["evtID"] == eid_val
                mt = tau_t["evtID"] == eid_val
                mc = ch_t["evtID"] == eid_val
                py_tr = extract_gen5_truth_sidecar(
                    run_id=int(ds),
                    chunk_id=0,
                    evt_id=i,
                    init_x_mm=float(ev_t["initX"][i]),
                    init_y_mm=float(ev_t["initY"][i]),
                    init_z_mm=float(ev_t["initZ"][i]),
                    init_e_gev=float(ev_t["initE"][i]) * 1e-3,
                    tgt_z=int(ev_t["tgtZ"][i]),
                    fsl_pdg=int(ev_t["fslPDG"][i]),
                    prim_pdg=pr_t["PDG"][mp],
                    prim_px=pr_t["Px"][mp] * 1e-3,
                    prim_py=pr_t["Py"][mp] * 1e-3,
                    prim_pz=pr_t["Pz"][mp] * 1e-3,
                    prim_e=pr_t["E"][mp] * 1e-3,
                    geom=self.geom,
                    tau_pdg=tau_t["PDG"][mt] if np.any(mt) else None,
                    tau_px=tau_t["Px"][mt] * 1e-3 if np.any(mt) else None,
                    tau_py=tau_t["Py"][mt] * 1e-3 if np.any(mt) else None,
                    tau_pz=tau_t["Pz"][mt] * 1e-3 if np.any(mt) else None,
                    charm_pdg=ch_t["PDG"][mc] if np.any(mc) else None,
                    charm_px=ch_t["Px"][mc] * 1e-3 if np.any(mc) else None,
                    charm_py=ch_t["Py"][mc] * 1e-3 if np.any(mc) else None,
                    charm_pz=ch_t["Pz"][mc] * 1e-3 if np.any(mc) else None,
                )
                self.assertEqual(int(ev["label_4"][i]), int(py_tr["label_4"]))
                self.assertEqual(int(ev["label_7"][i]), int(py_tr["label_7"]))
                self.assertEqual(int(ev["bg_proc_id"][i]), int(py_tr["bg_proc_id"]))
                self.assertEqual(int(ev["charm_flag"][i]), int(py_tr["charm_flag"]))
                self.assertEqual(int(ev["region_true_id"][i]), int(py_tr["region_true_id"]))
                self.assertEqual(bool(ev["has_semilep_charm_nu"][i]), bool(py_tr["has_semilep_charm_nu"]))
                self.assertAlmostEqual(float(ev["true_pt_miss_gev"][i]), float(py_tr["true_pt_miss_gev"]), places=3)
                self.assertAlmostEqual(float(ev["true_p_vis_z_gev"][i]), float(py_tr["true_pz_vis_gev"]), places=2)

    def test_03_pure_ssl_r14_has_zero_truth_columns(self) -> None:
        ssl_root = DEFAULT_MC8588_DATA_ROOT / "10085" / "10085_014.root"
        out = extract_chunk_via_rdf(
            ssl_root,
            self.lib,
            self.geom_c,
            extract_truth=True,  # Even if caller passes True, r == 14 MUST hard-disable truth!
            store_csr=False,
            selected_evt_ids=[0, 1, 2, 3, 4],
        )
        ev = out["events"]
        # Verify truth fields stayed untouched (zero)
        self.assertTrue(np.all(ev["init_e_gev"] == 0.0))
        self.assertTrue(np.all(ev["true_e_vis_gev"] == 0.0))

        df_ssl = events_struct_to_polars(ev, strip_all_truth=True)
        self.assertEqual(set(df_ssl.columns), set(PURE_SSL_OBS_COLS))
        self.assertEqual(len(set(df_ssl.columns) & set(TRUTH_INDEX_COLS)), 0)
        self.assertEqual(len(set(df_ssl.columns) & set(TRUTH_KEYS)), 0)
        self.assertNotIn("run_id", df_ssl.columns)

    def test_04_consolidated_cache_integrity_if_present(self) -> None:
        manifest_p = GEN5_CACHE_ROOT / "cache_manifest.json"
        if not manifest_p.is_file():
            self.skipTest(f"Consolidated cache not yet built at {manifest_p}")

        manifest = json.loads(manifest_p.read_text())
        self.assertEqual(int(manifest["seal_violations"]), 0)
        self.assertLessEqual(float(manifest["total_cache_gb"]), 10.0)

        # 1. Pure SSL index: strictly 0 truth columns on disk
        ssl_p = GEN5_CACHE_ROOT / "pure_ssl_index.parquet"
        ssl_schema = pl.read_parquet_schema(ssl_p)
        self.assertEqual(set(ssl_schema.keys()), set(PURE_SSL_OBS_COLS))
        self.assertEqual(len(set(ssl_schema.keys()) & set(TRUTH_INDEX_COLS)), 0)
        self.assertNotIn("run_id", ssl_schema)

        # 2. Dev-Holdout (r == 15): verify read-only chmod 444 (without reading contents!)
        ho_p = GEN5_CACHE_ROOT / "dev_holdout_index.parquet"
        self.assertTrue(ho_p.is_file())
        mode = stat.S_IMODE(os.stat(ho_p).st_mode)
        self.assertEqual(mode, 0o444, f"dev_holdout_index.parquet must be chmod 444, got {oct(mode)}")

        # 3. Dev-Val (r == 11): verify is_legacy_s329_val column
        val_p = GEN5_CACHE_ROOT / "dev_val_index.parquet"
        val_df = pl.read_parquet(val_p)
        self.assertIn("is_legacy_s329_val", val_df.columns)
        self.assertEqual(val_df["is_legacy_s329_val"].dtype, pl.Boolean)
        self.assertGreater(int(val_df.filter(pl.col("is_legacy_s329_val") == True).height), 2000)

        # 4. Verify CSR shards shapes, P0 coordinates, and HT weight unbiasedness (< 1e-4)
        for name, min_ev in (
            ("legacy_tune8k_p0_csr.npz", 8000),
            ("train80k_ht_csr.npz", 79000),
            ("dev_screen_csr.npz", 200000),
            ("dev_val_csr.npz", 200000),
        ):
            sp = GEN5_CACHE_ROOT / name
            self.assertTrue(sp.is_file(), f"Missing CSR shard {sp}")
            with np.load(sp, allow_pickle=False) as z:
                n_ev = len(z["run_id"])
                self.assertGreaterEqual(n_ev, min_ev)
                self.assertEqual(len(z["pix_indptr"]), n_ev + 1)
                self.assertEqual(int(z["pix_indptr"][-1]), len(z["pix_plane"]))
                self.assertEqual(len(z["bar_indptr"]), n_ev + 1)
                self.assertEqual(int(z["bar_indptr"][-1]), len(z["bar_station"]))
                self.assertEqual(len(z["spec_indptr"]), n_ev + 1)
                self.assertEqual(int(z["spec_indptr"][-1]), len(z["spec_station"]))
                self.assertAlmostEqual(float(z["pixel_z_mm"][0]), -2991.995, places=3)
                self.assertAlmostEqual(float(z["scint_panel_z_mm"][0]), -2979.490, places=3)

                if name == "train80k_ht_csr.npz":
                    train_df = pl.read_parquet(GEN5_CACHE_ROOT / "dev_train_index.parquet").filter(
                        pl.col("is_empty") == 0
                    )
                    chk = validate_ht_unbiasedness(
                        z["ht_weight"].astype(np.float64),
                        expected_total_weight=float(len(train_df)),
                        rtol=1e-4,
                    )
                    self.assertTrue(chk["passed"], f"Train80k HT unbiasedness failed: {chk}")
                    self.assertGreater(kish_neff(z["ht_weight"].astype(np.float64)), 10_000.0)


if __name__ == "__main__":
    unittest.main()
