"""Training/audit-only truth kinematics & auxiliary targets extractor for Pinpoint-Gen5.

STRICTLY FORBIDDEN AT DEPLOYABLE INFERENCE: every key produced here belongs to `TRUTH_KEYS`
and is stripped/mutated by Gate-A (`verify_gen5_truth_invariance(..., atol=0.0)`).

Key Stage 330/331 remediation implemented here:
  1. **Semileptonic-Charm-Neutrino-Subtracted `true_p_vis_gev`**:
     Legacy `truth_sidecar.py` summed undecayed `D/D_s/Lambda_c` 4-momenta from `primaries`,
     artificially assigning `p_T,miss ~ 0.27 GeV` to `100%` of CC-charm events (including `~20%`
     semileptonic charm decays carrying a real escaping neutrino!). Here we walk the `charm`
     TTree daughters (`|PDG| in {12, 14, 16}`) and subtract every escaping charm-decay neutrino
     4-momentum from `true_p_vis`!
  2. **True Bar Energy Deposition (`true_bar_edep_mev`)**:
     Aggregated strictly from `scintHits.edep` per causal `(station, view, bar)` for auxiliary
     training of the DAMPE halo-desaturation head inside `loss()` ONLY.
  3. **Exact 5 Non-Empty Physical Background Process IDs (`bg_proc_id`)**:
     `0: eCC_light`, `1: eCC_charm`, `2: muCC_light`, `3: muCC_charm`, `4: NC` (`-1` for `nutau_CC`).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from analysis.flavour.gen5.geometry_p0 import Gen5GeometryP0
from analysis.flavour.gen5.seal_and_splits import RUN_TO_CLASS4, TRUTH_KEYS

NEUTRINO_PDGS: frozenset[int] = frozenset({12, 14, 16})
CHARM_HADRON_PDGS: frozenset[int] = frozenset({
    411, 421, 431, 4122, 4132, 4232, 4332, 441, 443,
})


def classify_tau_decay_mode(tau_daughter_pdgs: np.ndarray) -> int:
    """Classify tau decay mode from `tau` TTree daughter PDGs:
      0 = tau_e, 1 = tau_mu, 2 = tau_had, -1 = unknown/non-tau.
    """
    ap = np.abs(np.asarray(tau_daughter_pdgs, dtype=np.int64))
    if len(ap) == 0:
        return -1
    if np.any(ap == 11):
        return 0
    if np.any(ap == 13):
        return 1
    return 2


def compute_bg_process_id(class4: int, has_charm: bool) -> int:
    """Map `(class4, has_charm)` to the 5 non-empty physical background process IDs in MC 10085-10088.

    Returns:
      -1: nutau_CC (signal)
       0: eCC_light
       1: eCC_charm
       2: muCC_light
       3: muCC_charm
       4: NC  (0.00% charm in MC 10088)
    """
    if class4 == 2:
        return -1
    if class4 == 0:
        return 1 if has_charm else 0
    if class4 == 1:
        return 3 if has_charm else 2
    return 4


def compute_class7_label(class4: int, fsl_pdg: int, tau_mode: int) -> int:
    """Map to 7-class taxonomy: `[0:e_CC, 1:mu-_CC, 2:mu+_CC, 3:tau_e, 4:tau_mu, 5:tau_had, 6:NC]`."""
    if class4 == 0:
        return 0
    if class4 == 1:
        return 2 if int(fsl_pdg) == -13 else 1
    if class4 == 2:
        if tau_mode == 0:
            return 3
        if tau_mode == 1:
            return 4
        return 5
    return 6


def extract_neutrino_subtracted_kinematics(
    *,
    prim_pdg: np.ndarray,
    prim_px: np.ndarray,
    prim_py: np.ndarray,
    prim_pz: np.ndarray,
    prim_e: np.ndarray,
    tau_pdg: np.ndarray | None = None,
    tau_px: np.ndarray | None = None,
    tau_py: np.ndarray | None = None,
    tau_pz: np.ndarray | None = None,
    charm_pdg: np.ndarray | None = None,
    charm_px: np.ndarray | None = None,
    charm_py: np.ndarray | None = None,
    charm_pz: np.ndarray | None = None,
    fsl_pdg: int = 0,
) -> dict[str, Any]:
    """Compute exact visible 3-momentum subtracting primary neutrinos, tau-decay neutrinos,
    AND semileptonic charm-decay neutrinos!
    """
    pdg = np.asarray(prim_pdg, dtype=np.int64)
    px = np.asarray(prim_px, dtype=np.float64)
    py = np.asarray(prim_py, dtype=np.float64)
    pz = np.asarray(prim_pz, dtype=np.float64)
    en = np.asarray(prim_e, dtype=np.float64)

    apdg = np.abs(pdg)
    vis_mask = ~np.isin(apdg, list(NEUTRINO_PDGS))

    # Separate primary lepton (e/mu/tau) from hadronic recoil
    lep_mask = np.zeros_like(vis_mask)
    if abs(int(fsl_pdg)) in (11, 13, 15) and len(pdg) > 0:
        cand = np.flatnonzero(pdg == int(fsl_pdg))
        if len(cand) > 0:
            lead = cand[int(np.argmax(en[cand]))]
            lep_mask[lead] = True

    had_mask = vis_mask & (~lep_mask)
    p_had = np.array([np.sum(px[had_mask]), np.sum(py[had_mask]), np.sum(pz[had_mask])], dtype=np.float64)
    e_had = float(np.sum(en[had_mask]))

    # For tau CC, replace undecayed primary tau momentum with visible tau daughters (exclude tau-decay nu)
    if abs(int(fsl_pdg)) == 15 and tau_pdg is not None and len(tau_pdg) > 0:
        t_ap = np.abs(np.asarray(tau_pdg, dtype=np.int64))
        t_vis = ~np.isin(t_ap, list(NEUTRINO_PDGS))
        t_px = np.asarray(tau_px, dtype=np.float64)
        t_py = np.asarray(tau_py, dtype=np.float64)
        t_pz = np.asarray(tau_pz, dtype=np.float64)
        p_lep = np.array([np.sum(t_px[t_vis]), np.sum(t_py[t_vis]), np.sum(t_pz[t_vis])], dtype=np.float64)
        e_lep = float(np.linalg.norm(p_lep))
    elif np.any(lep_mask):
        p_lep = np.array([np.sum(px[lep_mask]), np.sum(py[lep_mask]), np.sum(pz[lep_mask])], dtype=np.float64)
        e_lep = float(np.sum(en[lep_mask]))
    else:
        p_lep = np.zeros(3, dtype=np.float64)
        e_lep = 0.0

    # Subtract semileptonic charm-decay neutrinos (`charm` TTree daughters with |PDG| in {12, 14, 16})
    p_charm_nu = np.zeros(3, dtype=np.float64)
    has_semilep_charm_nu = False
    if charm_pdg is not None and len(charm_pdg) > 0:
        c_ap = np.abs(np.asarray(charm_pdg, dtype=np.int64))
        c_nu = np.isin(c_ap, list(NEUTRINO_PDGS))
        if np.any(c_nu) and charm_px is not None and charm_py is not None and charm_pz is not None:
            has_semilep_charm_nu = True
            p_charm_nu[0] = float(np.sum(np.asarray(charm_px, dtype=np.float64)[c_nu]))
            p_charm_nu[1] = float(np.sum(np.asarray(charm_py, dtype=np.float64)[c_nu]))
            p_charm_nu[2] = float(np.sum(np.asarray(charm_pz, dtype=np.float64)[c_nu]))
            p_had = p_had - p_charm_nu
            e_had = max(0.0, e_had - float(np.linalg.norm(p_charm_nu)))

    p_vis = p_lep + p_had
    pt_vis = float(np.hypot(p_vis[0], p_vis[1]))
    # Beam travels along +z -> true_pt_miss = |-p_T,vis| = pt_vis
    pt_miss = pt_vis

    # True NOMAD azimuthal balance cos(phi_{lH}) between visible lepton and hadronic recoil
    pt_l = float(np.hypot(p_lep[0], p_lep[1]))
    pt_h = float(np.hypot(p_had[0], p_had[1]))
    if pt_l > 1e-4 and pt_h > 1e-4:
        cos_philH = float(np.clip((p_lep[0] * p_had[0] + p_lep[1] * p_had[1]) / (pt_l * pt_h), -1.0, 1.0))
    else:
        cos_philH = 0.0

    return {
        "true_p_vis_gev": p_vis.astype(np.float32),
        "true_pz_vis_gev": float(p_vis[2]),
        "true_pt_vis_gev": float(pt_vis),
        "true_pt_miss_gev": float(pt_miss),
        "true_e_had_gev": float(e_had),
        "true_e_lep_gev": float(e_lep),
        "true_nomad_cos_philH": float(cos_philH),
        "has_semilep_charm_nu": bool(has_semilep_charm_nu),
        "charm_nu_pt_gev": float(np.hypot(p_charm_nu[0], p_charm_nu[1])),
    }


def aggregate_true_bar_edep_mev(
    panel_id: np.ndarray,
    is_horiz: np.ndarray,
    row_id: np.ndarray,
    col_id: np.ndarray,
    edep_mev: np.ndarray,
    geom: Gen5GeometryP0,
) -> tuple[np.ndarray, np.ndarray]:
    """Training-only true bar `edep` (MeV) aligned to sorted `(station, view, bar)` keys for DAMPE loss."""
    pan = np.asarray(panel_id, dtype=np.int32)
    hz = np.asarray(is_horiz, dtype=np.int32)
    r = np.asarray(row_id, dtype=np.int32)
    c = np.asarray(col_id, dtype=np.int32)
    ed = np.asarray(edep_mev, dtype=np.float64)
    if len(ed) == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
    bar = np.where(hz == 1, r, c)
    valid = (pan >= 0) & (pan < len(geom.panel_to_station)) & (bar >= 0) & (bar < geom.n_bars) & (ed > 0.0)
    if not np.any(valid):
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
    st = geom.panel_to_station[pan[valid]].astype(np.int32)
    vw = geom.panel_to_view[pan[valid]].astype(np.int32)
    keys = st * 100 + vw * 50 + bar[valid]
    uniq_keys, inv = np.unique(keys, return_inverse=True)
    sum_ed = np.bincount(inv, weights=ed[valid], minlength=len(uniq_keys)).astype(np.float32)
    return uniq_keys.astype(np.int32), sum_ed


def extract_gen5_truth_sidecar(
    *,
    run_id: int,
    chunk_id: int,
    evt_id: int,
    init_x_mm: float,
    init_y_mm: float,
    init_z_mm: float,
    init_e_gev: float,
    tgt_z: int,
    fsl_pdg: int,
    prim_pdg: np.ndarray,
    prim_px: np.ndarray,
    prim_py: np.ndarray,
    prim_pz: np.ndarray,
    prim_e: np.ndarray,
    geom: Gen5GeometryP0,
    tau_pdg: np.ndarray | None = None,
    tau_px: np.ndarray | None = None,
    tau_py: np.ndarray | None = None,
    tau_pz: np.ndarray | None = None,
    tau_decay_l3d_mm: float = -1.0,
    tau_decay_dz_mm: float = -1.0,
    charm_pdg: np.ndarray | None = None,
    charm_px: np.ndarray | None = None,
    charm_py: np.ndarray | None = None,
    charm_pz: np.ndarray | None = None,
    charm_decay_l3d_mm: float = -1.0,
    scint_panel: np.ndarray | None = None,
    scint_is_horiz: np.ndarray | None = None,
    scint_row: np.ndarray | None = None,
    scint_col: np.ndarray | None = None,
    scint_edep_mev: np.ndarray | None = None,
) -> dict[str, Any]:
    """Assemble complete training-only truth sidecar strictly inside `TRUTH_KEYS`."""
    class4 = RUN_TO_CLASS4[int(run_id)]
    ap_prim = np.abs(np.asarray(prim_pdg, dtype=np.int64))
    has_charm = bool(np.any(np.isin(ap_prim, list(CHARM_HADRON_PDGS)))) or (
        charm_pdg is not None and len(charm_pdg) > 0
    )
    tau_mode = classify_tau_decay_mode(tau_pdg) if (class4 == 2 and tau_pdg is not None) else -1
    class7 = compute_class7_label(class4, fsl_pdg, tau_mode)
    bg_proc = compute_bg_process_id(class4, has_charm)
    region_true = int(geom.true_geometric_region_id(init_x_mm, init_y_mm, init_z_mm))

    kin = extract_neutrino_subtracted_kinematics(
        prim_pdg=prim_pdg,
        prim_px=prim_px,
        prim_py=prim_py,
        prim_pz=prim_pz,
        prim_e=prim_e,
        tau_pdg=tau_pdg,
        tau_px=tau_px,
        tau_py=tau_py,
        tau_pz=tau_pz,
        charm_pdg=charm_pdg,
        charm_px=charm_px,
        charm_py=charm_py,
        charm_pz=charm_pz,
        fsl_pdg=fsl_pdg,
    )

    if scint_edep_mev is not None and scint_panel is not None:
        _, true_bar_edep = aggregate_true_bar_edep_mev(
            scint_panel, scint_is_horiz, scint_row, scint_col, scint_edep_mev, geom
        )
    else:
        true_bar_edep = np.empty(0, dtype=np.float32)

    out: dict[str, Any] = {
        "run_id": int(run_id),
        "chunk_id": int(chunk_id),
        "evt_id": int(evt_id),
        "label_4": int(class4),
        "label_7": int(class7),
        "bg_proc_id": int(bg_proc),
        "tau_branch": int(tau_mode),
        "tau_branch_valid": bool(class4 == 2 and tau_mode >= 0),
        "charm_flag": int(1 if has_charm else 0),
        "has_charm": bool(has_charm),
        "tgtZ": int(tgt_z),
        "is_w184": bool(int(tgt_z) == 74),
        "region_true_id": region_true,
        "vertex_xyz_mm": np.array([init_x_mm, init_y_mm, init_z_mm], dtype=np.float32),
        "energy_nu_GeV": float(init_e_gev),
        "tau_decay_L3d_mm": float(tau_decay_l3d_mm),
        "tau_decay_dz_mm": float(tau_decay_dz_mm),
        "charm_decay_L3d_mm": float(charm_decay_l3d_mm),
        "true_bar_edep_mev": true_bar_edep,
    }
    out.update(kin)

    extra = set(out.keys()) - TRUTH_KEYS
    if extra:
        raise RuntimeError(f"Non-TRUTH_KEYS emitted by truth_kinematics: {sorted(extra)}")
    return out
